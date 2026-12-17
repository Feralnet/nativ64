//! `api-ms-win-core-threadpool`: the work objects of the system thread pool
//! (`CreateThreadpoolWork`, `SubmitThreadpoolWork`, `WaitForThreadpoolWorkCallbacks`,
//! `CloseThreadpoolWork`) and the callback-instance calls a work callback may make
//! (`CallbackMayRunLong`, `DisassociateCurrentThreadFromCallback`).
//!
//! One process-wide pool, made on the first submission: `min(CPUs, cap)` host threads running
//! guest `extern "win64"` callbacks between the thread hooks (as `xasync` does), a FIFO queue,
//! and growth by one thread on `CallbackMayRunLong`, or on submission when every worker is
//! busy, up to the default pool's maximum (500). Nothing creates a thread per item.
//!
//! A `PTP_CALLBACK_ENVIRON` is accepted as NULL or as the all-default object
//! (`InitializeThreadpoolEnvironment`); an environment naming a custom pool, cleanup group,
//! cancel or finalization callback, activation context, `RaceDll`, flags or a priority is
//! refused with `ERROR_INVALID_PARAMETER` and one log line naming the field: none of those is
//! implemented here, so accepting them would be pretending. Only the callback instance, the
//! caller's context and the work object reach a callback.
//!
//! `CloseThreadpoolWork` drops the handle at once; the object itself is released after its last
//! callback returns. Queued runs still run, a running callback finishes, and a waiter inside
//! `WaitForThreadpoolWorkCallbacks` keeps the object alive.
//!
//! Behaviour is taken from the Windows documentation and from the observed behaviour recorded
//! by Wine's conformance test (`dlls/ntdll/tests/threadpool.c`, which runs on real Windows);
//! where the documentation and the observation disagree, the observation is followed and the
//! line says so. Wine's code was read for facts only.
//!
//! A callback is called through an `extern "win64-unwind"` type: the calling convention is the
//! guest's own, and the `-unwind` marker lets a host panic raised in a Rust frame of the
//! callback path unwind into `run_job`, which catches it, decrements the object's count,
//! notifies its waiters, logs once and returns the worker to the pool. A panic that would have
//! to unwind through the guest's own MSVC/SEH frames cannot be caught by the host unwinder at
//! all, and a guest SEH throw is dispatched inside the guest frame (it never unwinds host
//! frames); that case ends in a process abort rather than in a wedged pool.
//!
//! Lock order is `pool.queue` then `work.state`, and nothing takes them the other way round. A
//! run's counted state changes only inside a critical section that holds `pool.queue`: it is
//! queued and pushed together, and dequeued and marked associated together, so a run is never
//! counted as neither queued nor running. A cancelling wait makes its "is this object quiet?"
//! decision while holding `pool.queue` too, so a `SubmitThreadpoolWork` racing the cancel is
//! either seen and dropped or lands after the wait has returned.
//!
//! Lifetime policy, stated rather than implied (`CONTRIBUTING.md`, "Memory discipline"): pool
//! workers live until the process exits. There is no idle retirement and the pool never
//! shrinks. It starts at `min(CPUs, 500)` workers on the first successful submission and grows
//! by one thread on each `CallbackMayRunLong` call while every worker is busy, or on a
//! submission when every worker is busy (so a callback waiting for another queued item is not
//! deadlocked), capped at `MAX_WORKERS` (500). Each worker is a `spawn_guest` thread and
//! therefore reserves a guest stack (`thread_stack_size(0, 0)`: the main image's
//! `SizeOfStackReserve`, at least 1 MiB; committed lazily by the OS), so a growth storm leaves
//! up to 500 stacks reserved until exit. That is the bound this module offers: host threads and
//! guest stacks are capped, not recycled. A title whose callbacks never call
//! `CallbackMayRunLong` and never submit while every worker is busy stays at `min(CPUs, 500)`;
//! a transient failure to spawn the first worker is retried on the next submission instead of
//! being latched away.
#![allow(clippy::not_unsafe_ptr_arg_deref, non_snake_case)]

use crate::api_ms_win_core_errorhandling::set_last_error;
use crate::api_ms_win_core_processthreads::GetCurrentThreadId;
use crate::handles::spawn_guest;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

const ERROR_INVALID_PARAMETER: u32 = 87;
/// `RtlNtStatusToDosError(STATUS_UNSUCCESSFUL)`, which the Win32 wrapper reports when
/// `CallbackMayRunLong` is called from a thread that is not running the callback.
const ERROR_GEN_FAILURE: u32 = 31;
/// `RtlNtStatusToDosError(STATUS_TOO_MANY_THREADS)`, the Win32 wrapper's error when the pool is
/// at its maximum (Wine's wrapper maps the NTSTATUS through `RtlNtStatusToDosError`).
const ERROR_TOO_MANY_THREADS: u32 = 565;

/// The default pool's maximum thread count: Windows' default pool caps at 500 threads.
pub const MAX_WORKERS: usize = 500;

type WorkCallback = extern "win64-unwind" fn(*mut c_void, *mut c_void, *mut c_void);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A log line the first time a given field or handle kind is refused.
fn log_once(key: &'static str, text: &str) {
    static REFUSED: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);
    let first = lock(&REFUSED).get_or_insert_with(HashSet::new).insert(key);
    if first {
        eprintln!("nativ64: {text}");
    }
}

#[derive(Default)]
struct WorkState {
    /// Submissions not yet picked up by a worker.
    queued: usize,
    /// Callbacks running and still associated with the object (a disassociated one stops
    /// counting, which is what releases a waiter: Wine's `test_tp_disassociate`).
    associated: usize,
}

/// The work object itself; the handle the title holds is the address of its `Arc`.
struct Work {
    callback: WorkCallback,
    context: usize,
    state: Mutex<WorkState>,
    wake: Condvar,
}

#[cfg(test)]
static LIVE_WORKS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static DROPPED: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

impl Drop for Work {
    fn drop(&mut self) {
        #[cfg(test)]
        {
            *lock(&DROPPED.0) += 1;
            LIVE_WORKS.fetch_sub(1, SeqCst);
            DROPPED.1.notify_all();
        }
    }
}

struct QueueState {
    jobs: VecDeque<Arc<Work>>,
    workers: usize,
    /// Workers inside a callback right now.
    busy: usize,
    started: bool,
}

struct Pool {
    queue: Mutex<QueueState>,
    ready: Condvar,
    /// Test-visible maximum (`MAX_WORKERS` in a normal build).
    max: AtomicUsize,
}

static POOL: OnceLock<Pool> = OnceLock::new();

fn pool() -> &'static Pool {
    POOL.get_or_init(|| Pool {
        queue: Mutex::new(QueueState {
            jobs: VecDeque::new(),
            workers: 0,
            busy: 0,
            started: false,
        }),
        ready: Condvar::new(),
        max: AtomicUsize::new(MAX_WORKERS),
    })
}

static REGISTRY: OnceLock<Mutex<HashMap<usize, Arc<Work>>>> = OnceLock::new();

fn registry() -> &'static Mutex<HashMap<usize, Arc<Work>>> {
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lookup(handle: *mut c_void) -> Option<Arc<Work>> {
    if handle.is_null() {
        return None;
    }
    lock(registry()).get(&(handle as usize)).cloned()
}

fn workers_target(max: usize) -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(max)
        .max(1)
}

/// Spawns one pool worker. `spawn_guest` gives it the guest TEB and static TLS that a guest
/// callback needs (the same helper `xasync` uses); it panics if the OS refuses the thread,
/// which is caught here so no panic crosses the FFI boundary and the count stays honest.
fn spawn_worker(state: &mut QueueState) -> bool {
    let spawned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        spawn_guest("n64-threadpool", worker);
    }))
    .is_ok();
    if spawned {
        state.workers += 1;
    }
    spawned
}

/// Brings the pool up to its target worker count and claims `started` **only if a worker
/// actually exists**. A transient spawn failure must not latch the pool as started: that would
/// leave an unbounded queue with no consumers, silently, because `SubmitThreadpoolWork` returns
/// `void`. Called with `pool.queue` held.
///
/// The spawn step is a parameter so the start-up decision can be driven in a test without
/// creating an uncounted worker (the pool's own worker count is what every other test computes
/// its expectations from).
fn ensure_started(
    state: &mut QueueState,
    max: usize,
    mut spawn: impl FnMut(&mut QueueState) -> bool,
) {
    let target = workers_target(max);
    while state.workers < target {
        if !spawn(state) {
            break;
        }
    }
    state.started = state.workers > 0;
}

fn worker() {
    let pool = pool();
    loop {
        let work = {
            let mut state = lock(&pool.queue);
            loop {
                if let Some(work) = state.jobs.pop_front() {
                    state.busy += 1;
                    // Dequeue and the transition to "running" are one critical section (order
                    // `pool.queue` then `work.state`): a run counts as queued or as associated
                    // at every instant, so a cancelling wait can never find the object idle
                    // with a callback already dispatched.
                    {
                        let mut counters = lock(&work.state);
                        counters.queued -= 1;
                        counters.associated += 1;
                        work.wake.notify_all();
                    }
                    break work;
                }
                state = pool.ready.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };
        // Test-only: lets a test hold a dispatched run here (after the accounting, before the
        // guest callback) to drive the ordering deterministically.
        #[cfg(test)]
        dispatch_hook::park_before_callback();
        run_job(work);
        lock(&pool.queue).busy -= 1;
    }
}

fn run_job(work: Arc<Work>) {
    let instance = Box::into_raw(Box::new(Instance {
        work: work.clone(),
        // SAFETY: a leaf syscall wrapper.
        thread: unsafe { GetCurrentThreadId() },
        associated: AtomicBool::new(true),
        may_run_long: AtomicBool::new(false),
    }));
    // No lock is held across the guest callback. A host panic inside the callback must not
    // unwind out of a pool worker: the guard below keeps the accounting honest on every exit
    // path, and the panic is caught here so no panic crosses the FFI boundary.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (work.callback)(
            instance.cast(),
            work.context as *mut c_void,
            Arc::as_ptr(&work) as *mut c_void,
        );
    }))
    .is_err();
    // The callback may have disassociated itself, which already decremented the count.
    let instance = unsafe { Box::from_raw(instance) };
    if instance.associated.load(SeqCst) {
        let mut state = lock(&work.state);
        state.associated -= 1;
        work.wake.notify_all();
    }
    if panicked {
        // Visible, once, and in the log rather than across FFI: a callback that unwinds still
        // returns its worker to the pool, and every waiter on this object is released.
        log_once(
            "callback-panicked",
            "threadpool: a work callback panicked; the run was accounted for and the worker \
             returned to the pool",
        );
    }
}

/// A callback instance: private to one run of one callback.
struct Instance {
    work: Arc<Work>,
    thread: u32,
    associated: AtomicBool,
    may_run_long: AtomicBool,
}

fn cancel_and_wait(work: &Arc<Work>) {
    let pool = pool();
    let target = Arc::as_ptr(work) as usize;
    loop {
        // Hold the queue across the whole decision, so a `SubmitThreadpoolWork` racing this
        // cancel is either seen and dropped here or lands after the wait has returned (it
        // needs this lock to count and enqueue a run). Lock order `pool.queue` →
        // `work.state`, as everywhere else.
        let mut queue = lock(&pool.queue);
        let before = queue.jobs.len();
        queue.jobs.retain(|job| Arc::as_ptr(job) as usize != target);
        let removed = before - queue.jobs.len();
        let mut state = lock(&work.state);
        if removed > 0 {
            // Same critical section as the removal: a run cannot be out of the queue while
            // still counted queued.
            state.queued -= removed;
            work.wake.notify_all();
        }
        if state.associated == 0 && state.queued == 0 {
            return;
        }
        // Release the queue before waiting: a worker takes `pool.queue` before `work.state`,
        // so holding it would keep the runs this wait is about from finishing.
        drop(queue);
        while state.associated > 0 && state.queued == 0 {
            state = work.wake.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        drop(state);
    }
}

// Windows x64 `TP_CALLBACK_ENVIRON` fields. A version 1 environment is 56 bytes, a version 3
// one (`TP_CALLBACK_ENVIRON_V3`) 72; both share the fields up to `FinalizationCallback`.
const ENV_VERSION: usize = 0;
const ENV_POOL: usize = 8;
const ENV_CLEANUP_GROUP: usize = 16;
const ENV_CLEANUP_CANCEL: usize = 24;
const ENV_RACE_DLL: usize = 32;
const ENV_ACTIVATION: usize = 40;
const ENV_FINALIZATION: usize = 48;
const ENV_FLAGS: usize = 56;
const ENV_PRIORITY: usize = 60;
const ENV_SIZE: usize = 64;
const ENV_V3_BYTES: usize = 72;
/// `TP_CALLBACK_PRIORITY_NORMAL`: HIGH = 0, NORMAL = 1, LOW = 2.
const TP_CALLBACK_PRIORITY_NORMAL: i32 = 1;

/// The field of a caller's environment this host will not honour, or `None` for the default.
unsafe fn refused_environment(pcbe: *const c_void) -> Option<&'static str> {
    if pcbe.is_null() {
        return None;
    }
    let bytes = pcbe.cast::<u8>();
    let version = bytes.add(ENV_VERSION).cast::<u32>().read_unaligned();
    if !(1..=3).contains(&version) {
        return Some("Version");
    }
    let pointer = |offset: usize| bytes.add(offset).cast::<usize>().read_unaligned();
    for (offset, name) in [
        (ENV_POOL, "Pool"),
        (ENV_CLEANUP_GROUP, "CleanupGroup"),
        (ENV_CLEANUP_CANCEL, "CleanupGroupCancelCallback"),
        (ENV_RACE_DLL, "RaceDll"),
        (ENV_ACTIVATION, "ActivationContext"),
        (ENV_FINALIZATION, "FinalizationCallback"),
    ] {
        if pointer(offset) != 0 {
            return Some(name);
        }
    }
    if version == 3 {
        if bytes.add(ENV_FLAGS).cast::<u32>().read_unaligned() != 0 {
            return Some("Flags");
        }
        // `TP_CALLBACK_PRIORITY` is HIGH = 0, NORMAL = 1, LOW = 2, and the SDK's inline
        // `InitializeThreadpoolEnvironment` sets NORMAL (1). The single FIFO queue matches
        // NORMAL, so an untouched default environment is accepted; HIGH or LOW ask for an
        // ordering this queue does not provide, so they are refused, not ignored.
        if bytes.add(ENV_PRIORITY).cast::<i32>().read_unaligned() != TP_CALLBACK_PRIORITY_NORMAL {
            return Some("CallbackPriority");
        }
    }
    None
}

win32! {
    module "api-ms-win-core-threadpool" => "kernel32";
    Native fn CreateThreadpoolWork(pfnwk: *const c_void, context: *mut c_void, pcbe: *const c_void) -> *mut c_void {
        if pfnwk.is_null() {
            log_once("null-callback", "threadpool: CreateThreadpoolWork refused a NULL callback");
            set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        }
        // SAFETY: the environment is the caller's `TP_CALLBACK_ENVIRON`; a NULL one is checked
        // first, and a non-NULL one must cover the fields its `Version` implies.
        if let Some(field) = unsafe { refused_environment(pcbe) } {
            let text = format!(
                "threadpool: CreateThreadpoolWork refused the callback environment field \
                 {field}: only NULL or InitializeThreadpoolEnvironment's default is implemented"
            );
            let key = match field {
                "Pool" => "env-pool",
                "CleanupGroup" => "env-group",
                "CleanupGroupCancelCallback" => "env-cancel",
                "RaceDll" => "env-racedll",
                "ActivationContext" => "env-activation",
                "FinalizationCallback" => "env-finalization",
                "Flags" => "env-flags",
                "CallbackPriority" => "env-priority",
                _ => "env-version",
            };
            log_once(key, &text);
            set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        }
        let work = Arc::new(Work {
            // SAFETY: a guest callback address, called with the documented work signature.
            callback: unsafe { std::mem::transmute::<*const c_void, WorkCallback>(pfnwk) },
            context: context as usize,
            state: Mutex::new(WorkState::default()),
            wake: Condvar::new(),
        });
        let handle = Arc::as_ptr(&work) as *mut c_void;
        lock(registry()).insert(handle as usize, work);
        #[cfg(test)]
        LIVE_WORKS.fetch_add(1, SeqCst);
        handle
    }
    Native fn SubmitThreadpoolWork(pwk: *mut c_void) {
        let Some(work) = lookup(pwk) else {
            log_once("submit-refused", "threadpool: SubmitThreadpoolWork refused a closed or unknown work object");
            set_last_error(ERROR_INVALID_PARAMETER);
            return;
        };
        let pool = pool();
        let mut state = lock(&pool.queue);
        {
            // Counted and queued in one critical section (order `pool.queue` then
            // `work.state`), so a cancelling wait on another thread cannot observe this run as
            // queued while it is not yet in the queue.
            let mut counters = lock(&work.state);
            counters.queued += 1;
            work.wake.notify_all();
        }
        state.jobs.push_back(work);
        // Only claim to be started once a worker exists, and retry a pool that has none: a
        // failed spawn must not turn this into an unbounded queue with no consumers.
        if !state.started || state.workers == 0 {
            ensure_started(&mut state, pool.max.load(SeqCst), spawn_worker);
        } else {
            let max = pool.max.load(SeqCst);
            // Every worker is inside a callback. Grow by one so a queued run that a running
            // callback is waiting for can still make progress: `CallbackMayRunLong` only
            // covers callbacks that announce themselves as long-running.
            if state.busy >= state.workers && state.workers < max {
                spawn_worker(&mut state);
            }
        }
        drop(state);
        // One submission queues one item, so waking one idle worker is enough; the others
        // keep waiting until the queue actually has something for them.
        pool.ready.notify_one();
    }
    Native fn WaitForThreadpoolWorkCallbacks(pwk: *mut c_void, cancel: i32) {
        let Some(work) = lookup(pwk) else {
            log_once("wait-refused", "threadpool: WaitForThreadpoolWorkCallbacks refused a closed or unknown work object");
            set_last_error(ERROR_INVALID_PARAMETER);
            return;
        };
        if cancel != 0 {
            cancel_and_wait(&work);
            return;
        }
        let mut state = lock(&work.state);
        while state.associated > 0 || state.queued > 0 {
            state = work.wake.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }
    Native fn CloseThreadpoolWork(pwk: *mut c_void) {
        match lock(registry()).remove(&(pwk as usize)) {
            // The last reference here; a queued or running callback holds its own and the
            // object is freed when that one returns.
            Some(work) => drop(work),
            None => {
                log_once("close-refused", "threadpool: CloseThreadpoolWork refused a closed or unknown work object");
                set_last_error(ERROR_INVALID_PARAMETER);
            }
        }
    }
    Native fn CallbackMayRunLong(instance: *mut c_void) -> i32 {
        if instance.is_null() {
            log_once("may-run-long-null", "threadpool: CallbackMayRunLong refused a NULL callback instance");
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: a non-NULL instance is one `run_job` allocated for the callback running on
        // this thread; it outlives the callback.
        let instance = unsafe { &*instance.cast::<Instance>() };
        if instance.thread != GetCurrentThreadId() {
            log_once("may-run-long-thread", "threadpool: CallbackMayRunLong called from a thread that is not running the callback");
            set_last_error(ERROR_GEN_FAILURE);
            return 0;
        }
        if instance.may_run_long.swap(true, SeqCst) {
            // Marked long-running already (the documentation says to call it once).
            return 1;
        }
        let pool = pool();
        let mut state = lock(&pool.queue);
        let max = pool.max.load(SeqCst);
        if state.busy >= state.workers {
            if state.workers < max {
                if spawn_worker(&mut state) {
                    return 1;
                }
                set_last_error(ERROR_GEN_FAILURE);
                return 0;
            }
            // Observed on real Windows: at the maximum this answers FALSE with
            // ERROR_TOO_MANY_THREADS (Wine's conformance test sees STATUS_TOO_MANY_THREADS
            // from the NT entry point).
            set_last_error(ERROR_TOO_MANY_THREADS);
            return 0;
        }
        1
    }
    Native fn DisassociateCurrentThreadFromCallback(instance: *mut c_void) {
        if instance.is_null() {
            log_once("disassociate-null", "threadpool: DisassociateCurrentThreadFromCallback refused a NULL callback instance");
            set_last_error(ERROR_INVALID_PARAMETER);
            return;
        }
        // SAFETY: as `CallbackMayRunLong`.
        let instance = unsafe { &*instance.cast::<Instance>() };
        if instance.thread != GetCurrentThreadId() {
            // Ignored, as the NT implementation does: the instance belongs to another thread.
            log_once("disassociate-thread", "threadpool: DisassociateCurrentThreadFromCallback from a thread that is not running the callback");
            return;
        }
        if !instance.associated.swap(false, SeqCst) {
            return;
        }
        let mut state = lock(&instance.work.state);
        state.associated -= 1;
        instance.work.wake.notify_all();
    }
    Native fn InitializeThreadpoolEnvironment(pcbe: *mut c_void) {
        if pcbe.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return;
        }
        // The default object the SDK header writes: version 3, no pool, cleanup group, cancel
        // or finalization callback, activation context or RaceDll, zero flags, priority
        // NORMAL (1) and its own size (72). Callers compiled against the current headers own a
        // `TP_CALLBACK_ENVIRON_V3`.
        unsafe {
            std::ptr::write_bytes(pcbe.cast::<u8>(), 0, ENV_V3_BYTES);
            pcbe.cast::<u8>().cast::<u32>().write_unaligned(3);
            pcbe.cast::<u8>()
                .add(ENV_PRIORITY)
                .cast::<i32>()
                .write_unaligned(TP_CALLBACK_PRIORITY_NORMAL);
            pcbe.cast::<u8>()
                .add(ENV_SIZE)
                .cast::<u32>()
                .write_unaligned(ENV_V3_BYTES as u32);
        }
    }
    Native fn DestroyThreadpoolEnvironment(pcbe: *mut c_void) {
        if pcbe.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return;
        }
        unsafe {
            pcbe.cast::<u8>().cast::<u32>().write_unaligned(0);
        }
    }
}

/// Test-only park point between the dequeue accounting (which now happens under `pool.queue`)
/// and the guest callback. The B1 regression test holds a dispatched run here so the ordering
/// is driven explicitly instead of being hoped for: on the pre-fix code the run is, at this
/// instant, counted as neither queued nor running, and the test sees it deterministically.
#[cfg(test)]
mod dispatch_hook {
    use super::lock;
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    #[derive(Default)]
    struct Signal {
        parked: bool,
        released: bool,
    }

    static ARMED: AtomicBool = AtomicBool::new(false);
    static SIGNAL: (Mutex<Signal>, Condvar) = (
        Mutex::new(Signal {
            parked: false,
            released: false,
        }),
        Condvar::new(),
    );

    /// Arms the hook for exactly one dispatch, clearing any previous park.
    pub(super) fn arm() {
        let mut signal = lock(&SIGNAL.0);
        signal.parked = false;
        signal.released = false;
        drop(signal);
        ARMED.store(true, SeqCst);
    }

    /// Called by a worker with no lock held, after the run was accounted as associated and
    /// before the callback runs.
    pub(super) fn park_before_callback() {
        if !ARMED.swap(false, SeqCst) {
            return;
        }
        let mut signal = lock(&SIGNAL.0);
        signal.parked = true;
        SIGNAL.1.notify_all();
        while !signal.released {
            let (guard, timed_out) = SIGNAL
                .1
                .wait_timeout(signal, Duration::from_secs(20))
                .unwrap_or_else(|e| e.into_inner());
            signal = guard;
            if timed_out.timed_out() {
                // A worker thread must not panic; give up the park and run the callback.
                return;
            }
        }
    }

    /// Waits until a worker is parked in the hook.
    pub(super) fn wait_parked() {
        let mut signal = lock(&SIGNAL.0);
        while !signal.parked {
            let (guard, timed_out) = SIGNAL
                .1
                .wait_timeout(signal, Duration::from_secs(20))
                .unwrap_or_else(|e| e.into_inner());
            signal = guard;
            assert!(
                !timed_out.timed_out(),
                "no worker reached the dispatch hook"
            );
        }
    }

    /// Lets a parked worker run its callback.
    pub(super) fn release() {
        let mut signal = lock(&SIGNAL.0);
        signal.released = true;
        SIGNAL.1.notify_all();
    }

    /// Releases the hook when dropped, so a failing test cannot leave a worker parked.
    pub(super) struct Release;

    impl Drop for Release {
        fn drop(&mut self) {
            release();
        }
    }
}

#[cfg(test)]
fn live_works() -> usize {
    LIVE_WORKS.load(SeqCst)
}

#[cfg(test)]
fn work_is_live(handle: *mut c_void) -> bool {
    !handle.is_null() && lock(registry()).contains_key(&(handle as usize))
}

#[cfg(test)]
fn worker_count() -> usize {
    lock(&pool().queue).workers
}

#[cfg(test)]
fn max_workers() -> usize {
    pool().max.load(SeqCst)
}

#[cfg(test)]
fn set_max(max: usize) {
    pool().max.store(max, SeqCst);
}

/// Waits until `handle`'s not-yet-started run count is `expected`, on the work object's own
/// condition variable (no polling, no sleep). Returns false when the budget runs out, so a
/// caller can name the failure instead of inheriting a timeout message.
#[cfg(test)]
fn wait_queued_bounded(handle: *mut c_void, expected: usize, budget: std::time::Duration) -> bool {
    let work = lookup(handle).expect("work object not live");
    let mut state = lock(&work.state);
    while state.queued != expected {
        let (guard, timed_out) = work
            .wake
            .wait_timeout(state, budget)
            .unwrap_or_else(|e| e.into_inner());
        state = guard;
        if timed_out.timed_out() {
            return false;
        }
    }
    true
}

/// As `wait_queued_bounded`, for the tests that can only be wrong by never getting there.
#[cfg(test)]
fn wait_queued(handle: *mut c_void, expected: usize) {
    assert!(
        wait_queued_bounded(handle, expected, std::time::Duration::from_secs(20)),
        "queued runs never reached {expected}"
    );
}

/// Waits until `handle` has `expected` callbacks still associated (running) — a bounded variant
/// for test helpers, which must fail with a message rather than hang when the pool is wedged.
#[cfg(test)]
fn wait_associated_bounded(
    handle: *mut c_void,
    expected: usize,
    budget: std::time::Duration,
) -> bool {
    let work = lookup(handle).expect("work object not live");
    let mut state = lock(&work.state);
    while state.associated != expected {
        let (guard, timed_out) = work
            .wake
            .wait_timeout(state, budget)
            .unwrap_or_else(|e| e.into_inner());
        state = guard;
        if timed_out.timed_out() {
            return false;
        }
    }
    true
}

/// Waits until `n` work objects are alive (their last callback has returned).
#[cfg(test)]
fn wait_live(n: usize) {
    use std::time::Duration;
    let mut dropped = lock(&DROPPED.0);
    while LIVE_WORKS.load(SeqCst) != n {
        let (guard, timed_out) = DROPPED
            .1
            .wait_timeout(dropped, Duration::from_secs(20))
            .unwrap_or_else(|e| e.into_inner());
        dropped = guard;
        assert!(
            !timed_out.timed_out(),
            "{} work objects still alive, wanted {}",
            LIVE_WORKS.load(SeqCst),
            n
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_ms_win_core_errorhandling::GetLastError;
    use crate::api_ms_win_core_processthreads::GetCurrentThreadId;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard};
    use std::time::Duration;

    /// One test at a time: the pool is process-wide and some tests configure or observe it.
    static SERIAL: Mutex<()> = Mutex::new(());
    fn serial() -> MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
        m.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Sets the pool's cap for one test and restores the previous value when it goes out of
    /// scope — including on a panic, so a failing test cannot leave the global cap tiny.
    struct MaxGuard(usize);

    impl MaxGuard {
        fn new(max: usize) -> MaxGuard {
            let previous = max_workers();
            set_max(max);
            MaxGuard(previous)
        }
    }

    impl Drop for MaxGuard {
        fn drop(&mut self) {
            set_max(self.0);
        }
    }

    fn tid() -> u32 {
        unsafe { GetCurrentThreadId() }
    }

    fn last_error() -> u32 {
        unsafe { GetLastError() }
    }

    /// A one-way door between a callback and the test. Opened from the start unless the test
    /// wants to hold callbacks inside.
    struct Gate {
        open: Mutex<bool>,
        door: Condvar,
    }

    impl Gate {
        fn closed() -> Gate {
            Gate {
                open: Mutex::new(false),
                door: Condvar::new(),
            }
        }
        fn open() -> Gate {
            Gate {
                open: Mutex::new(true),
                door: Condvar::new(),
            }
        }
        fn wait(&self) {
            let mut open = lock(&self.open);
            while !*open {
                let (guard, timed_out) = self
                    .door
                    .wait_timeout(open, Duration::from_secs(20))
                    .unwrap_or_else(|e| e.into_inner());
                open = guard;
                assert!(!timed_out.timed_out(), "callback gate never opened");
            }
        }
        fn release(&self) {
            *lock(&self.open) = true;
            self.door.notify_all();
        }
    }

    /// Releases a held gate when the test ends, **including when the test panics**, and on a
    /// panic keeps the `Ctx` allocated: the parked callbacks reach it through a raw pointer, so a
    /// failed test must neither leave the pool parked in a closed gate for every later test nor
    /// free the memory those callbacks are about to touch.
    struct GateRelease<'a>(&'a Arc<Ctx>);

    impl Drop for GateRelease<'_> {
        fn drop(&mut self) {
            self.0.gate.release();
            if std::thread::panicking() {
                std::mem::forget(Arc::clone(self.0));
            }
        }
    }

    /// What the test callbacks record.
    struct Ctx {
        entered: Mutex<usize>,
        arrived: Condvar,
        finished: Mutex<usize>,
        done: Condvar,
        gate: Gate,
        instances: Mutex<Vec<usize>>,
        threads: Mutex<Vec<u32>>,
        work: AtomicUsize,
        /// `(CallbackMayRunLong result, last error)` pairs, in callback order.
        results: Mutex<Vec<(i32, u32)>>,
        /// Work object a callback submits from inside itself (see `submitting`).
        nested: AtomicUsize,
        /// When non-zero, a callback waits until this many callbacks have entered before acting,
        /// so a `CallbackMayRunLong` sees the pool truly saturated.
        barrier: AtomicUsize,
    }

    impl Ctx {
        fn new(blocking: bool) -> Arc<Ctx> {
            Arc::new(Ctx {
                entered: Mutex::new(0),
                arrived: Condvar::new(),
                finished: Mutex::new(0),
                done: Condvar::new(),
                gate: if blocking {
                    Gate::closed()
                } else {
                    Gate::open()
                },
                instances: Mutex::new(Vec::new()),
                threads: Mutex::new(Vec::new()),
                work: AtomicUsize::new(0),
                results: Mutex::new(Vec::new()),
                nested: AtomicUsize::new(0),
                barrier: AtomicUsize::new(0),
            })
        }

        fn entered(&self, instance: *mut c_void, work: *mut c_void) {
            self.instances.lock().unwrap().push(instance as usize);
            self.threads.lock().unwrap().push(tid());
            self.work.store(work as usize, SeqCst);
            *lock(&self.entered) += 1;
            self.arrived.notify_all();
        }

        fn finished(&self) {
            *lock(&self.finished) += 1;
            self.done.notify_all();
        }

        fn wait_entered(&self, n: usize) {
            let mut entered = lock(&self.entered);
            while *entered < n {
                let (guard, timed_out) = self
                    .arrived
                    .wait_timeout(entered, Duration::from_secs(20))
                    .unwrap_or_else(|e| e.into_inner());
                entered = guard;
                if timed_out.timed_out() {
                    // Let the pool drain so one failing test cannot starve the next.
                    self.gate.release();
                    panic!("only {entered} callbacks entered, wanted {n}");
                }
            }
        }

        fn wait_finished(&self, n: usize) {
            let mut finished = lock(&self.finished);
            while *finished < n {
                let (guard, timed_out) = self
                    .done
                    .wait_timeout(finished, Duration::from_secs(20))
                    .unwrap_or_else(|e| e.into_inner());
                finished = guard;
                if timed_out.timed_out() {
                    self.gate.release();
                    panic!("only {finished} callbacks finished, wanted {n}");
                }
            }
        }

        fn wait_results(&self, n: usize) {
            let mut results = lock(&self.results);
            while results.len() < n {
                let (guard, timed_out) = self
                    .done
                    .wait_timeout(results, Duration::from_secs(20))
                    .unwrap_or_else(|e| e.into_inner());
                results = guard;
                if timed_out.timed_out() {
                    self.gate.release();
                    panic!("only {} CallbackMayRunLong results", results.len());
                }
            }
        }

        fn record_result(&self, result: i32, error: u32) {
            self.results.lock().unwrap().push((result, error));
            self.done.notify_all();
        }
    }

    type WorkCallback = extern "win64-unwind" fn(*mut c_void, *mut c_void, *mut c_void);

    fn context(ctx: &Arc<Ctx>) -> *mut c_void {
        Arc::as_ptr(ctx) as *mut c_void
    }

    fn create(callback: WorkCallback, ctx: &Arc<Ctx>) -> *mut c_void {
        let work = unsafe {
            CreateThreadpoolWork(
                callback as *const () as *const c_void,
                context(ctx),
                std::ptr::null(),
            )
        };
        assert!(
            !work.is_null(),
            "CreateThreadpoolWork failed, error {}",
            last_error()
        );
        work
    }

    fn submit(work: *mut c_void) {
        unsafe { SubmitThreadpoolWork(work) }
    }

    fn wait(work: *mut c_void, cancel: i32) {
        unsafe { WaitForThreadpoolWorkCallbacks(work, cancel) }
    }

    fn close(work: *mut c_void) {
        unsafe { CloseThreadpoolWork(work) }
    }

    extern "win64-unwind" fn plain(instance: *mut c_void, context: *mut c_void, work: *mut c_void) {
        // SAFETY: the test keeps the `Arc<Ctx>` alive until every callback has finished.
        let ctx = unsafe { &*context.cast::<Ctx>() };
        ctx.entered(instance, work);
        ctx.gate.wait();
        ctx.finished();
    }

    /// Opens its context's gate (releasing every `plain` callback blocked on it) and finishes.
    /// Used to prove that a queued item still runs when every worker is blocked in a callback.
    extern "win64-unwind" fn opening(
        instance: *mut c_void,
        context: *mut c_void,
        work: *mut c_void,
    ) {
        // SAFETY: as `plain`.
        let ctx = unsafe { &*context.cast::<Ctx>() };
        ctx.entered(instance, work);
        ctx.gate.release();
        ctx.finished();
    }

    extern "win64-unwind" fn disassociating(
        instance: *mut c_void,
        context: *mut c_void,
        work: *mut c_void,
    ) {
        // SAFETY: as `plain`.
        let ctx = unsafe { &*context.cast::<Ctx>() };
        ctx.entered(instance, work);
        unsafe { DisassociateCurrentThreadFromCallback(instance) };
        ctx.gate.wait();
        ctx.finished();
    }

    extern "win64-unwind" fn closing_inside(
        instance: *mut c_void,
        context: *mut c_void,
        work: *mut c_void,
    ) {
        // SAFETY: as `plain`.
        let ctx = unsafe { &*context.cast::<Ctx>() };
        ctx.entered(instance, work);
        unsafe { CloseThreadpoolWork(work) };
        ctx.gate.wait();
        ctx.finished();
    }

    extern "win64-unwind" fn may_run_long(
        instance: *mut c_void,
        context: *mut c_void,
        work: *mut c_void,
    ) {
        // SAFETY: as `plain`.
        let ctx = unsafe { &*context.cast::<Ctx>() };
        ctx.entered(instance, work);
        let barrier = ctx.barrier.load(SeqCst);
        if barrier != 0 {
            ctx.wait_entered(barrier);
        }
        let result = unsafe { CallbackMayRunLong(instance) };
        ctx.record_result(result, last_error());
        ctx.gate.wait();
        ctx.finished();
    }

    extern "win64-unwind" fn submitting(
        instance: *mut c_void,
        context: *mut c_void,
        work: *mut c_void,
    ) {
        // SAFETY: as `plain`.
        let ctx = unsafe { &*context.cast::<Ctx>() };
        ctx.entered(instance, work);
        let nested = ctx.nested.load(SeqCst) as *mut c_void;
        // A submit from inside a callback: no lock is held across the callback, so this must
        // not deadlock on the queue.
        unsafe { SubmitThreadpoolWork(nested) };
        ctx.finished();
    }

    /// Panics on its first run and finishes on every later one: one bad callback must not cost
    /// the pool a worker or wedge the work object.
    extern "win64-unwind" fn panicking(
        instance: *mut c_void,
        context: *mut c_void,
        work: *mut c_void,
    ) {
        // SAFETY: as `plain`.
        let ctx = unsafe { &*context.cast::<Ctx>() };
        ctx.entered(instance, work);
        if *lock(&ctx.entered) == 1 {
            panic!("threadpool test callback: deliberate host panic");
        }
        ctx.finished();
    }

    /// A trivial run through the pool so it exists and its worker count is stable. Drains only what
    /// it submitted (an absolute `wait_live(0)` would cascade a leaked object from one failing test
    /// into every later one).
    fn warm_pool() -> usize {
        let base = live_works();
        let ctx = Ctx::new(false);
        let work = create(plain, &ctx);
        submit(work);
        // Bounded, so a pool wedged by an earlier test reports here instead of hanging the suite.
        assert!(
            wait_associated_bounded(work, 0, Duration::from_secs(20)),
            "warm_pool: the probe run never finished (queued or parked runs left behind?)"
        );
        ctx.wait_finished(1);
        close(work);
        wait_live(base);
        worker_count()
    }

    #[test]
    fn exports_are_native() {
        // Status first: nothing unimplemented may claim to be native.
        for name in [
            "CreateThreadpoolWork",
            "SubmitThreadpoolWork",
            "WaitForThreadpoolWorkCallbacks",
            "CloseThreadpoolWork",
            "CallbackMayRunLong",
            "DisassociateCurrentThreadFromCallback",
            "InitializeThreadpoolEnvironment",
            "DestroyThreadpoolEnvironment",
        ] {
            for module in ["api-ms-win-core-threadpool-l1-2-0.dll", "KERNEL32.dll"] {
                let export = crate::lookup(module, name)
                    .unwrap_or_else(|| panic!("{module}!{name} is not exported"));
                assert_eq!(export.status, crate::Status::Native, "{module}!{name}");
            }
        }

        // Then behaviour: the status field alone would pass if every body were `fn ... {}`,
        // so every export is called here and has to do something observable.
        let _serial = serial();
        let base = live_works();

        // Initialize writes the version-3 header, Destroy zeroes it.
        let mut env = [0xffu8; 72];
        unsafe { InitializeThreadpoolEnvironment(env.as_mut_ptr().cast()) };
        assert_eq!(u32::from_ne_bytes(env[0..4].try_into().unwrap()), 3);
        assert_eq!(i32::from_ne_bytes(env[60..64].try_into().unwrap()), 1);
        assert_eq!(u32::from_ne_bytes(env[64..68].try_into().unwrap()), 72);
        unsafe { DestroyThreadpoolEnvironment(env.as_mut_ptr().cast()) };
        assert_eq!(u32::from_ne_bytes(env[0..4].try_into().unwrap()), 0);

        // Create registers, Submit runs the callback, Wait returns after it, Close removes.
        let ctx = Ctx::new(false);
        let work = create(plain, &ctx);
        assert!(
            work_is_live(work),
            "CreateThreadpoolWork registered nothing"
        );
        submit(work);
        wait(work, 0);
        assert_eq!(
            *lock(&ctx.finished),
            1,
            "SubmitThreadpoolWork ran no callback"
        );
        close(work);
        assert!(!work_is_live(work), "CloseThreadpoolWork left the handle");

        // The callback-instance calls: from this (foreign) thread both must refuse the
        // instance, which proves each body ran its thread check instead of doing nothing.
        let holder = Ctx::new(true);
        let _gate = GateRelease(&holder);
        let holder_work = create(plain, &holder);
        submit(holder_work);
        holder.wait_entered(1);
        let foreign = holder.instances.lock().unwrap()[0] as *mut c_void;
        assert_eq!(
            unsafe { CallbackMayRunLong(foreign) },
            0,
            "CallbackMayRunLong accepted another thread's instance"
        );
        assert_eq!(
            last_error(),
            31,
            "CallbackMayRunLong from a foreign thread must set ERROR_GEN_FAILURE"
        );
        unsafe { DisassociateCurrentThreadFromCallback(foreign) };
        let object = lookup(holder_work).expect("the held work object went away");
        assert_eq!(
            lock(&object.state).associated,
            1,
            "a foreign thread disassociated someone else's callback"
        );
        drop(object);
        holder.gate.release();
        holder.wait_finished(1);
        close(holder_work);
        wait_live(base);
    }

    #[test]
    fn submit_wait_close_in_order() {
        let _serial = serial();
        let base = live_works();
        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx); // the callback holds at the gate until the test opens it
        let work = create(plain, &ctx);
        assert_eq!(live_works(), base + 1);

        submit(work);
        ctx.wait_entered(1);

        // The wait must block while the callback is still running: a no-op
        // WaitForThreadpoolWorkCallbacks returns here at once and this fails.
        let finished = ctx.clone();
        let handle = work as usize;
        let (tx, rx) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            wait(handle as *mut c_void, 0);
            // What the callback count was at the instant the wait returned.
            tx.send(*lock(&finished.finished)).unwrap();
        });
        let early = rx.recv_timeout(Duration::from_millis(100));
        assert!(
            early.is_err(),
            "WaitForThreadpoolWorkCallbacks returned while its callback was still running"
        );
        ctx.gate.release();
        let at_return = rx
            .recv_timeout(Duration::from_secs(20))
            .expect("WaitForThreadpoolWorkCallbacks never returned");
        waiter.join().unwrap();
        assert_eq!(
            at_return, 1,
            "the wait returned before the callback it was waiting for finished"
        );

        assert_eq!(
            ctx.work.load(SeqCst),
            work as usize,
            "callback got the work object"
        );
        assert_ne!(
            ctx.instances.lock().unwrap()[0],
            0,
            "callback got an instance"
        );
        assert_ne!(
            ctx.threads.lock().unwrap()[0],
            tid(),
            "callback ran off the caller's thread"
        );

        close(work);
        assert!(!work_is_live(work), "handle still registered after Close");
        wait_live(base);
    }

    #[test]
    fn wait_blocks_until_the_running_callback_returns() {
        let _serial = serial();
        let base = live_works();
        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx);
        let work = create(plain, &ctx);

        submit(work);
        let (tx, rx) = mpsc::channel();
        let handle = work as usize;
        let waiter = std::thread::spawn(move || {
            wait(handle as *mut c_void, 0);
            tx.send(()).unwrap();
        });

        ctx.wait_entered(1);
        let early = rx.recv_timeout(Duration::from_millis(100));
        ctx.gate.release();
        assert!(
            early.is_err(),
            "WaitForThreadpoolWorkCallbacks returned while the callback was running"
        );
        assert!(
            rx.recv_timeout(Duration::from_secs(20)).is_ok(),
            "wait never returned"
        );
        waiter.join().unwrap();
        ctx.wait_finished(1);

        close(work);
        wait_live(base);
    }

    /// One host panic inside a guest callback must leave the object closable, every waiter on it
    /// released, and the pool able to take later submissions. Without the guard in `run_job`
    /// `associated` is never decremented (the wait never returns) and the pool loses the worker.
    #[test]
    fn a_panicking_callback_leaves_the_object_usable() {
        let _serial = serial();
        let base = live_works();
        let workers = warm_pool();
        let ctx = Ctx::new(false);
        let work = create(panicking, &ctx);

        submit(work);
        wait(work, 0); // without the panic guard this wait never returns
        assert_eq!(*lock(&ctx.entered), 1, "the panicking run never started");

        // The same object still takes submissions, and this run completes.
        submit(work);
        wait(work, 0);
        assert_eq!(
            *lock(&ctx.finished),
            1,
            "the second, non-panicking run did not finish"
        );
        assert_eq!(
            worker_count(),
            workers,
            "the panicking run cost the pool a worker"
        );

        close(work);
        assert!(!work_is_live(work), "the handle did not survive Close");
        wait_live(base);

        // And a fresh object on the same pool works normally.
        let later = Ctx::new(false);
        let next = create(plain, &later);
        submit(next);
        wait(next, 0);
        later.wait_finished(1);
        close(next);
        wait_live(base);
    }

    /// Item 3: `started` must not be latched before a worker exists. A transient spawn failure
    /// (`EAGAIN`, `ENOMEM`, the thread limit) would otherwise turn the pool into an unbounded
    /// queue with no consumers, silently, because `SubmitThreadpoolWork` returns `void`.
    ///
    /// The spawn step is simulated so the decision is driven exactly: a real uncounted worker
    /// would falsify every other test here, all of which compute their expectations from the
    /// pool's own worker count. What is under test is the start-up decision, not the OS.
    #[test]
    fn a_failed_first_spawn_does_not_latch_the_pool_as_started() {
        let _serial = serial();
        let fresh = || QueueState {
            jobs: std::collections::VecDeque::new(),
            workers: 0,
            busy: 0,
            started: false,
        };

        // The OS refuses the first thread, then accepts the retry.
        let mut state = fresh();
        let mut refusals = 1;
        ensure_started(&mut state, 8, |state| {
            if refusals > 0 {
                refusals -= 1;
                return false;
            }
            state.workers += 1;
            true
        });
        assert_eq!(state.workers, 0, "a failed spawn must not count a worker");
        assert!(
            !state.started,
            "the pool claimed to be started with no worker to run anything"
        );

        // The next submission retries the spawn instead of trusting the latch.
        ensure_started(&mut state, 8, |state| {
            state.workers += 1;
            true
        });
        assert_eq!(state.workers, workers_target(8), "the retry did not spawn");
        assert!(state.started, "the pool has a worker but did not start");

        // A failure after a good spawn leaves `started` true: the workers that exist still
        // consume the queue.
        let mut state = fresh();
        ensure_started(&mut state, 8, |state| {
            state.workers += 1;
            true
        });
        let running = state.workers;
        assert!(running > 0);
        ensure_started(&mut state, 8, |_| false);
        assert_eq!(state.workers, running, "a failed spawn changed the count");
        assert!(state.started, "a later failure un-started a running pool");
    }

    #[test]
    fn cancel_pending_drops_queued_runs() {
        let _serial = serial();
        let base = live_works();
        let workers = warm_pool();
        // Cap at the current size so these submissions queue instead of growing the pool.
        let _cap = MaxGuard::new(workers);

        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx);
        let work = create(plain, &ctx);
        for _ in 0..workers + 4 {
            submit(work);
        }
        ctx.wait_entered(workers);
        wait_queued(work, 4);

        let (tx, rx) = mpsc::channel();
        let handle = work as usize;
        let waiter = std::thread::spawn(move || {
            wait(handle as *mut c_void, 1);
            tx.send(()).unwrap();
        });
        wait_queued(work, 0);
        ctx.gate.release();
        assert!(
            rx.recv_timeout(Duration::from_secs(20)).is_ok(),
            "wait never returned"
        );
        waiter.join().unwrap();

        ctx.wait_finished(workers);
        assert_eq!(
            *lock(&ctx.finished),
            workers,
            "cancelling the wait must drop the queued runs, not run them"
        );
        assert_eq!(worker_count(), workers, "cancelling created threads");

        close(work);
        wait_live(base);
    }

    #[test]
    fn disassociate_releases_the_waiter() {
        let _serial = serial();
        let base = live_works();
        warm_pool();
        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx);
        let work = create(disassociating, &ctx);

        submit(work);
        let (tx, rx) = mpsc::channel();
        let handle = work as usize;
        let waiter = std::thread::spawn(move || {
            wait(handle as *mut c_void, 0);
            tx.send(()).unwrap();
        });

        ctx.wait_entered(1);
        let released = rx.recv_timeout(Duration::from_secs(20));
        waiter.join().unwrap();
        let finished = *lock(&ctx.finished);
        let live = live_works();
        ctx.gate.release();
        ctx.wait_finished(1);
        assert!(
            released.is_ok(),
            "a disassociated callback still held its waiter"
        );
        assert_eq!(
            finished, 0,
            "the callback was still running when the wait returned"
        );
        assert_eq!(
            live,
            base + 1,
            "the work object must outlive the disassociated callback"
        );
        close(work);
        wait_live(base);
    }

    #[test]
    fn close_from_inside_the_callback() {
        let _serial = serial();
        let base = live_works();
        warm_pool();
        let ctx = Ctx::new(false);
        let work = create(closing_inside, &ctx);

        submit(work);
        // The callback closes the handle itself; the only synchronisation is the callback's own
        // completion signal. (A Wait here would be a lookup miss on the removed handle and
        // would read like synchronisation without being any.)
        ctx.wait_finished(1);
        assert!(
            !work_is_live(work),
            "CloseThreadpoolWork inside the callback left the handle"
        );
        wait_live(base);

        // The handle is gone: a second Close is refused, not a crash.
        close(work);
        assert_eq!(last_error(), 87);
    }

    #[test]
    fn close_while_running_releases_after_the_last_callback() {
        let _serial = serial();
        let base = live_works();
        warm_pool();
        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx);
        let work = create(plain, &ctx);

        submit(work);
        ctx.wait_entered(1);
        close(work);
        let registered = work_is_live(work);
        let live = live_works();
        ctx.gate.release();
        ctx.wait_finished(1);
        assert!(!registered, "the handle survived Close");
        assert_eq!(
            live,
            base + 1,
            "the object was freed while its callback ran"
        );
        wait_live(base);
    }

    /// The pool's real OS threads in this process: `/proc/self/task/<tid>/comm` is what
    /// `spawn_guest("n64-threadpool", …)` names them, so this counts the threads themselves
    /// instead of trusting `state.workers` (and stays exact while other tests start and stop
    /// their own threads, which a plain thread total would not).
    #[cfg(test)]
    fn pool_threads() -> usize {
        std::fs::read_dir("/proc/self/task")
            .map(|dir| {
                dir.filter_map(|entry| entry.ok())
                    .filter(|entry| {
                        std::fs::read_to_string(entry.path().join("comm"))
                            .map(|name| name.trim_end() == "n64-threadpool")
                            .unwrap_or(false)
                    })
                    .count()
            })
            .unwrap_or(0)
    }

    #[test]
    fn many_submissions_keep_the_pool_bounded() {
        let _serial = serial();
        let base = live_works();
        let workers = warm_pool();
        // At the cap the pool cannot grow, so every submission beyond the workers must queue
        // instead of creating a thread per item.
        let _cap = MaxGuard::new(workers);
        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx);
        let work = create(plain, &ctx);

        // All workers are inside their callback and everything else is queued, so nothing below
        // can legitimately start a thread. Compare the pool's own OS threads with its counter —
        // an implementation that spawned a thread per item (or leaked uncounted ones) fails on
        // the threads themselves, which a `worker_count()` assertion alone would not catch.
        for _ in 0..2000 {
            submit(work);
        }
        ctx.wait_entered(workers); // every worker is inside a callback, so every thread is named
        let during = pool_threads();
        assert_eq!(
            during, workers,
            "2000 submissions turned {workers} pool threads into {during}"
        );
        assert_eq!(
            during,
            worker_count(),
            "the pool's OS threads and its own count disagree"
        );
        wait_queued(work, 2000 - workers);

        ctx.gate.release();
        ctx.wait_finished(2000);
        assert_eq!(
            pool_threads(),
            workers,
            "the pool kept host threads it did not count"
        );
        assert_eq!(
            worker_count(),
            workers,
            "2000 submissions changed the pool's thread count"
        );
        assert!(worker_count() <= max_workers(), "pool above its cap");

        close(work);
        wait_live(base);
    }

    #[test]
    fn callback_may_run_long_grows_the_pool_to_its_cap() {
        let _serial = serial();
        let base = live_works();
        let workers = warm_pool();
        let _cap = MaxGuard::new(workers + 1);
        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx);
        ctx.barrier.store(workers, SeqCst);
        let work = create(may_run_long, &ctx);
        for _ in 0..workers {
            submit(work);
        }
        ctx.wait_results(workers);
        ctx.gate.release();
        ctx.wait_finished(workers);
        assert_eq!(
            worker_count(),
            workers + 1,
            "long-running callbacks did not grow the pool"
        );
        for (result, error) in lock(&ctx.results).iter() {
            assert_eq!(
                *result, 1,
                "CallbackMayRunLong refused below the cap, error {error}"
            );
        }
        close(work);
        wait_live(base);

        // At the cap: every call answers FALSE with ERROR_TOO_MANY_THREADS (565).
        let cap = worker_count();
        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx);
        ctx.barrier.store(cap, SeqCst);
        let work = create(may_run_long, &ctx);
        for _ in 0..cap {
            submit(work);
        }
        ctx.wait_results(cap);
        ctx.gate.release();
        ctx.wait_finished(cap);
        assert_eq!(*lock(&ctx.finished), cap);
        for (result, error) in lock(&ctx.results).iter() {
            assert_eq!(*result, 0, "CallbackMayRunLong succeeded at the cap");
            assert_eq!(
                *error, 565,
                "at the cap the last error must be ERROR_TOO_MANY_THREADS"
            );
        }
        assert_eq!(worker_count(), cap, "the pool grew past its maximum");
        close(work);
        wait_live(base);
    }

    /// A pool whose workers are all blocked inside callbacks must still make progress on a
    /// queued item: submitting while every worker is busy grows the pool by one (up to the
    /// maximum), so a callback waiting for another queued item cannot deadlock the pool.
    #[test]
    fn submission_grows_the_pool_when_every_worker_is_busy() {
        let _serial = serial();
        let base = live_works();
        let workers = warm_pool();
        let _cap = MaxGuard::new(workers + 2);

        // Phase 1: every worker is blocked in a `plain` callback, waiting for the gate. The
        // queued `opening` callback is what releases them, so without growth on submission it
        // would never run and the pool would be wedged.
        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx);
        let saturated = create(plain, &ctx);
        for _ in 0..workers {
            submit(saturated);
        }
        ctx.wait_entered(workers);
        assert_eq!(
            worker_count(),
            workers,
            "submitting while some workers were still idle must not grow the pool"
        );

        let opening_work = create(opening, &ctx);
        submit(opening_work);
        assert_eq!(
            worker_count(),
            workers + 1,
            "a submission with every worker busy must grow the pool by one"
        );
        // Only the new worker can run `opening`, which opens the gate; all `plain` runs then
        // finish. `wait_finished` fails loudly if the item stayed queued.
        ctx.wait_finished(workers + 1);
        assert_eq!(*lock(&ctx.finished), workers + 1);
        close(opening_work);
        close(saturated);
        wait_live(base);

        // Phase 2: growth stops at the cap. With the pool at `workers + 1` and one slot left,
        // saturating it and submitting three more runs grows it to `workers + 2` exactly once;
        // the remaining two stay queued.
        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx);
        let saturated = create(plain, &ctx);
        for _ in 0..workers + 1 {
            submit(saturated);
        }
        ctx.wait_entered(workers + 1);
        assert_eq!(
            worker_count(),
            workers + 1,
            "submitting while some workers were still idle must not grow the pool"
        );

        let queued = create(plain, &ctx);
        for _ in 0..3 {
            submit(queued);
        }
        assert_eq!(
            worker_count(),
            workers + 2,
            "the pool must stop growing at its maximum"
        );
        wait_queued(queued, 2);
        assert_eq!(
            worker_count(),
            workers + 2,
            "further submissions grew the pool past its maximum"
        );

        ctx.gate.release();
        ctx.wait_finished(workers + 4);
        close(queued);
        close(saturated);
        wait_live(base);
    }

    #[test]
    fn callback_instance_belongs_to_its_thread() {
        let _serial = serial();
        let base = live_works();
        warm_pool();

        // The holder callback blocks inside the pool while this test thread — never a pool
        // thread — uses its instance. No assumption about how many CPUs the machine has (the
        // old version asserted `workers >= 2`), and the negative is the object's own count
        // rather than a timeout.
        let holder = Ctx::new(true);
        let _gate = GateRelease(&holder);
        let holder_work = create(plain, &holder);
        submit(holder_work);
        holder.wait_entered(1);
        let foreign = holder.instances.lock().unwrap()[0] as *mut c_void;

        let result = unsafe { CallbackMayRunLong(foreign) };
        assert_eq!(
            result, 0,
            "CallbackMayRunLong accepted another thread's instance"
        );
        assert_eq!(
            last_error(),
            31,
            "wrong-thread CallbackMayRunLong must set ERROR_GEN_FAILURE"
        );

        // N2: disassociating someone else's instance from a non-pool thread changes nothing.
        unsafe { DisassociateCurrentThreadFromCallback(foreign) };
        let object = lookup(holder_work).expect("the held work object went away");
        assert_eq!(
            lock(&object.state).associated,
            1,
            "a foreign thread disassociated a callback it does not own"
        );
        drop(object);

        holder.gate.release();
        holder.wait_finished(1);
        close(holder_work);
        wait_live(base);
    }

    #[test]
    fn create_refuses_bad_arguments() {
        let _serial = serial();
        let base = live_works();
        let ctx = Ctx::new(false);
        let callback = plain as *const () as *const c_void;
        let context = context(&ctx);

        unsafe {
            assert!(CreateThreadpoolWork(std::ptr::null(), context, std::ptr::null()).is_null());
            assert_eq!(last_error(), 87, "NULL callback");

            let mut env = [0u8; 72];
            assert!(CreateThreadpoolWork(callback, context, env.as_ptr().cast()).is_null());
            assert_eq!(last_error(), 87, "environment version 0");

            env[0..4].copy_from_slice(&9u32.to_ne_bytes());
            assert!(CreateThreadpoolWork(callback, context, env.as_ptr().cast()).is_null());
            assert_eq!(last_error(), 87, "environment version 9");

            env[0..4].copy_from_slice(&1u32.to_ne_bytes());
            env[8..16].copy_from_slice(&1usize.to_ne_bytes());
            assert!(CreateThreadpoolWork(callback, context, env.as_ptr().cast()).is_null());
            assert_eq!(last_error(), 87, "environment naming a pool");

            let mut env = [0u8; 72];
            env[0..4].copy_from_slice(&3u32.to_ne_bytes());
            env[64..68].copy_from_slice(&72u32.to_ne_bytes());
            for (priority, what) in [(0i32, "HIGH"), (2i32, "LOW"), (3i32, "out of range")] {
                env[60..64].copy_from_slice(&priority.to_ne_bytes());
                assert!(
                    CreateThreadpoolWork(callback, context, env.as_ptr().cast()).is_null(),
                    "environment priority {what} must be refused"
                );
                assert_eq!(last_error(), 87, "environment priority {what}");
            }

            let mut env = [0u8; 72];
            env[0..4].copy_from_slice(&3u32.to_ne_bytes());
            env[64..68].copy_from_slice(&72u32.to_ne_bytes());
            env[60..64].copy_from_slice(&1i32.to_ne_bytes()); // NORMAL, so Flags is the only problem
            env[56..60].copy_from_slice(&1u32.to_ne_bytes());
            assert!(CreateThreadpoolWork(callback, context, env.as_ptr().cast()).is_null());
            assert_eq!(last_error(), 87, "environment flags");
        }
        wait_live(base);
    }

    #[test]
    fn default_environment_is_accepted() {
        let _serial = serial();
        let base = live_works();
        let ctx = Ctx::new(false);

        // The exact bytes the SDK's inline `InitializeThreadpoolEnvironment`
        // (`winbase.h` → `TpInitializeCallbackEnviron`) writes for
        // `TP_CALLBACK_ENVIRON_V3` on Windows x64: Version 3 at offset 0, six NULL
        // pointers at 8..56, `u.Flags` 0 at 56, `CallbackPriority`
        // `TP_CALLBACK_PRIORITY_NORMAL` (1) at 60, `Size` 72 at 64. Bytes 4..8 and
        // 68..72 are struct padding the header does not write, so they are compared only
        // against our zero-fill, not treated as header fields.
        let mut expected = [0u8; 72];
        expected[0..4].copy_from_slice(&3u32.to_ne_bytes());
        expected[60..64].copy_from_slice(&1i32.to_ne_bytes());
        expected[64..68].copy_from_slice(&72u32.to_ne_bytes());

        let mut env = [0xffu8; 72];
        unsafe { InitializeThreadpoolEnvironment(env.as_mut_ptr().cast()) };
        assert_eq!(
            &env[0..4],
            &expected[0..4],
            "Version must be TP_CALLBACK_ENVIRON_VERSION (3)"
        );
        assert_eq!(
            &env[8..68],
            &expected[8..68],
            "default environment bytes must match the header (pointers NULL, Flags 0, \
             CallbackPriority NORMAL, Size 72)"
        );
        assert_eq!(
            env, expected,
            "the default environment is not the header bytes"
        );

        let work = unsafe {
            CreateThreadpoolWork(
                plain as *const () as *const c_void,
                context(&ctx),
                env.as_ptr().cast(),
            )
        };
        assert!(
            !work.is_null(),
            "the default environment was refused, error {}",
            last_error()
        );
        submit(work);
        wait(work, 0);
        ctx.wait_finished(1);
        close(work);

        unsafe { DestroyThreadpoolEnvironment(env.as_mut_ptr().cast()) };
        assert_eq!(u32::from_ne_bytes(env[0..4].try_into().unwrap()), 0);
        wait_live(base);
    }

    #[test]
    fn null_handles_are_refused() {
        let _serial = serial();
        let base = live_works();
        unsafe {
            SubmitThreadpoolWork(std::ptr::null_mut());
            assert_eq!(last_error(), 87, "Submit(NULL)");
            WaitForThreadpoolWorkCallbacks(std::ptr::null_mut(), 0);
            assert_eq!(last_error(), 87, "Wait(NULL)");
            WaitForThreadpoolWorkCallbacks(std::ptr::null_mut(), 1);
            assert_eq!(last_error(), 87, "Wait(NULL, cancel)");
            CloseThreadpoolWork(std::ptr::null_mut());
            assert_eq!(last_error(), 87, "Close(NULL)");
            assert_eq!(CallbackMayRunLong(std::ptr::null_mut()), 0);
            assert_eq!(last_error(), 87, "CallbackMayRunLong(NULL)");
            DisassociateCurrentThreadFromCallback(std::ptr::null_mut());
            assert_eq!(last_error(), 87, "Disassociate(NULL)");
            InitializeThreadpoolEnvironment(std::ptr::null_mut());
            assert_eq!(last_error(), 87, "Initialize(NULL)");
            DestroyThreadpoolEnvironment(std::ptr::null_mut());
            assert_eq!(last_error(), 87, "Destroy(NULL)");
        }
        wait_live(base);
    }

    #[test]
    fn submit_after_close_and_double_close_are_refused() {
        let _serial = serial();
        let base = live_works();
        warm_pool();
        let ctx = Ctx::new(false);
        let work = create(plain, &ctx);
        submit(work);
        wait(work, 0);
        ctx.wait_finished(1);
        close(work);
        wait_live(base);

        submit(work);
        assert_eq!(last_error(), 87, "Submit after Close");
        close(work);
        assert_eq!(last_error(), 87, "second Close");
        assert_eq!(*lock(&ctx.finished), 1, "Submit after Close ran a callback");
    }

    #[test]
    fn submit_from_inside_a_callback() {
        let _serial = serial();
        let base = live_works();
        warm_pool();
        let ctx = Ctx::new(false);
        let nested = create(plain, &ctx);
        ctx.nested.store(nested as usize, SeqCst);
        let outer = create(submitting, &ctx);

        submit(outer);
        wait(outer, 0);
        ctx.wait_finished(2);
        assert_eq!(
            *lock(&ctx.finished),
            2,
            "a submit from inside a callback did not run the nested work"
        );
        assert_eq!(
            ctx.instances.lock().unwrap().len(),
            2,
            "both callbacks should have run"
        );

        close(outer);
        close(nested);
        wait_live(base);
    }

    #[test]
    fn close_with_queued_callbacks_still_runs_them() {
        let _serial = serial();
        let base = live_works();
        let workers = warm_pool();
        let total = workers + 3;
        // Cap at the current size so the extra runs stay queued while every worker is busy.
        let _cap = MaxGuard::new(workers);
        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx);
        let work = create(plain, &ctx);
        for _ in 0..total {
            submit(work);
        }
        // Workers are all inside the gate; the rest is queued.
        ctx.wait_entered(workers);
        wait_queued(work, total - workers);

        close(work);
        assert!(!work_is_live(work), "the handle survived Close");

        // The module documents that queued runs still run after Close: the object outlives its
        // handle until the last callback returns.
        ctx.gate.release();
        ctx.wait_finished(total);
        assert_eq!(
            *lock(&ctx.finished),
            total,
            "Close dropped queued runs instead of letting them run"
        );
        wait_live(base);
    }

    /// B1 regression. A cancelling wait must never return while a run a worker has already
    /// dequeued is still going to call the guest callback. The old code popped the job under
    /// `pool.queue` and only counted it as running in `run_job` under `work.state`, so between
    /// the two locks the object looked idle: `WaitForThreadpoolWorkCallbacks(work, TRUE)`
    /// returned and the caller could free the callback's context before it ran.
    ///
    /// The test parks a worker at exactly that point (after the dequeue, before the callback)
    /// with a condition variable, so the ordering is driven, not hoped for: on the old code the
    /// counters are `(queued 1, associated 0)` at that instant and the wait returns — every run.
    #[test]
    fn a_cancelling_wait_cannot_return_before_a_dispatched_callback_runs() {
        let _serial = serial();
        let base = live_works();
        warm_pool();
        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx);
        let work = create(plain, &ctx);
        let handle = work as usize;

        dispatch_hook::arm();
        submit(work);
        dispatch_hook::wait_parked();
        let hook = dispatch_hook::Release;

        // At this instant the run has left the queue and has not called the callback. It must
        // be counted as an outstanding run, or a cancelling wait can pass it by.
        let object = lookup(work).expect("the dispatched work object went away");
        let (queued, associated) = {
            let state = lock(&object.state);
            (state.queued, state.associated)
        };
        drop(object); // the test's own reference must not keep the object alive
        assert_eq!(
            (queued, associated),
            (0, 1),
            "between dequeue and dispatch the run must already be counted as associated"
        );

        let finished = ctx.clone();
        let (tx, rx) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            wait(handle as *mut c_void, 1);
            // Snapshot at the instant the wait returned: the contract is that no callback of
            // this object runs afterwards, so a callback that has not run yet is a violation.
            tx.send(*lock(&finished.finished)).unwrap();
        });

        // Fixed code: the wait blocks until the parked run finishes, so nothing arrives here
        // and the probe below times out. Old code: it returns at once with nothing finished.
        let early = rx.recv_timeout(Duration::from_millis(500)).ok();
        drop(hook); // let the parked callback through
        ctx.gate.release(); // and let it finish
        let at_return = early.unwrap_or_else(|| {
            rx.recv_timeout(Duration::from_secs(20))
                .expect("the cancelling wait never returned")
        });
        waiter.join().unwrap();
        ctx.wait_finished(1);

        assert_eq!(
            at_return, 1,
            "WaitForThreadpoolWorkCallbacks(work, TRUE) returned before a dispatched callback ran"
        );

        close(work);
        wait_live(base);

        // Phase 2, the other side of the same race: a `SubmitThreadpoolWork` that lands while
        // the cancelling wait is in flight must be seen and dropped, not left queued to run
        // after the waiter has returned. Every worker is held inside a callback here, so a
        // submitted run cannot be dispatched while the wait decides: it is either dropped by
        // the wait or (the old bug) left queued, which is deterministic, not a timeout guess.
        let workers = worker_count();
        // Cap at the current size: this phase is about the submit-vs-cancel race, so the two
        // queued runs must stay queued rather than growing the pool.
        let _cap = MaxGuard::new(workers);
        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx);
        let work = create(plain, &ctx);
        let handle = work as usize;
        for _ in 0..workers {
            submit(work);
        }
        ctx.wait_entered(workers);
        wait_queued(work, 0);
        for _ in 0..2 {
            submit(work);
        }
        wait_queued(work, 2);

        let finished = ctx.clone();
        let (tx, rx) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            wait(handle as *mut c_void, 1);
            tx.send(*lock(&finished.finished)).unwrap();
        });
        // The wait's first drain has happened once the two queued runs are gone.
        wait_queued(work, 0);

        // Submit while the wait is still blocked on the running callbacks. The wait must see
        // this run and drop it: an implementation whose cancelling predicate ignores `queued`
        // never looks at it again, and every worker is parked inside a callback here, so
        // nothing can dispatch it behind the wait's back.
        submit(work);
        // The budget is deliberately shorter than the callback gate's own 20 s: with every
        // worker parked inside a callback nothing can dispatch this run before the gate times
        // out, so a wait that ignores `queued` is caught here rather than after the gate opens.
        assert!(
            wait_queued_bounded(work, 0, Duration::from_secs(5)),
            "a run submitted during the cancelling wait was left queued: it will run after the \
             waiter returned"
        );
        let object = lookup(work).expect("the racing work object went away");
        assert_eq!(
            lock(&object.state).queued,
            0,
            "a run submitted during the cancelling wait was left queued"
        );
        drop(object);

        ctx.gate.release();
        let at_return = rx
            .recv_timeout(Duration::from_secs(20))
            .expect("the cancelling wait never returned");
        waiter.join().unwrap();
        ctx.wait_finished(workers);
        assert_eq!(
            at_return, workers,
            "a run submitted during the cancelling wait ran, or its callback had not finished \
             when the wait returned"
        );
        assert_eq!(
            *lock(&ctx.finished),
            workers,
            "the run submitted during the cancel ran afterwards"
        );
        assert_eq!(worker_count(), workers, "the racing submit created threads");

        close(work);
        wait_live(base);
    }
}
