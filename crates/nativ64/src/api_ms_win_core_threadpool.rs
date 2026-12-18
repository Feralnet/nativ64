//! `api-ms-win-core-threadpool`: the work objects of the system thread pool
//! (`CreateThreadpoolWork`, `SubmitThreadpoolWork`, `WaitForThreadpoolWorkCallbacks`,
//! `CloseThreadpoolWork`), its timer objects (`CreateThreadpoolTimer`, `SetThreadpoolTimer`,
//! `SetThreadpoolTimerEx`, `IsThreadpoolTimerSet`, `WaitForThreadpoolTimerCallbacks`,
//! `CloseThreadpoolTimer`) and the callback-instance calls a callback may make
//! (`CallbackMayRunLong`, `DisassociateCurrentThreadFromCallback`).
//!
//! One process-wide pool, made on the first submission: `min(CPUs, cap)` host threads running
//! guest `extern "win64"` callbacks between the thread hooks (as `xasync` does), a FIFO queue,
//! and growth by one thread on `CallbackMayRunLong`, or on submission when every worker is
//! busy, up to the default pool's maximum (500). Nothing creates a thread per item.
//!
//! A timer is a due time and an optional period. One process-wide scheduler thread, started by
//! the first `SetThreadpoolTimer`, keeps the pending timers in a min-heap, waits until the
//! earliest is due, and queues its callback onto the same pool queue as a work item. The
//! callback itself runs on a pool worker with the same `PTP_CALLBACK_INSTANCE` as a work
//! callback. A relative due time (`negative`, 100 ns units) counts from the call; zero or a
//! positive absolute FILETIME expires immediately or at that time since 1601 (UTC). A NULL
//! due time stops the timer from queueing new callbacks while callbacks already queued still
//! run, as the documentation says. A period of zero fires once; a positive period re-arms
//! for the next period after queueing each callback, skipping missed periods rather than
//! queueing a burst. `msWindowLength` is accepted and has no effect (callbacks fire at the
//! due time, which is within the window the system would otherwise delay them by).
//! `IsThreadpoolTimerSet` reports whether the most recent set passed a non-NULL due time,
//! including after a one-shot has fired, as documented. `SetThreadpoolTimerEx` returns TRUE
//! when the timer's previous state was "set" and no callback is queued or in progress (MSDN's
//! `SetThreadpoolTimerEx` remark, and Wine's `tp_set_timer` returns its `timer_set` flag which
//! stays TRUE after a one-shot fires); it returns FALSE when the timer was not set, or when its
//! previous state was set and a callback is in progress or about to commence. A handle closed
//! concurrently with `SetThreadpoolTimerEx` (or any `SetThreadpoolTimer*` call) is caller misuse:
//! the lookup fails, the call returns FALSE (with `ERROR_INVALID_PARAMETER`), and the closed
//! object is never re-armed.
//!
//! Stale scheduler entries are pruned under the scheduler mutex whenever a timer is replaced or
//! cancelled and when `CloseThreadpoolTimer` closes it, so resetting a long timer repeatedly does
//! not grow the heap without bound. Generations are taken while `timer.schedule` is held, so
//! generation-number order equals commit order; pruning is one-directional on that generation (a
//! call only ever removes entries strictly older than its own), and `schedule_entry` re-checks the
//! timer's current generation under the scheduler mutex *before* pruning or pushing, so a call
//! preempted between committing its generation and reaching the heap cannot delete a newer
//! generation's entry (nor push its own stale one). The scheduler thread is started by the first
//! `SetThreadpoolTimer*` call; a failed spawn is retried on the next call (and that call leaves
//! the timer's `pending` false, so it does not claim a schedule that does not exist), and a host
//! panic in the scheduler loop is caught, logged once, and the loop continues (a timer whose
//! firing was in progress when the panic happened may miss that one firing).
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
//! Lock order is `pool.queue` then `work.state` (or a timer's `schedule` then its `state`), the
//! `timers()` map then a timer's `schedule` (CloseThreadpoolTimer holds the map lock while
//! taking `schedule`), and the scheduler mutex then a timer's `schedule` (schedule_entry
//! re-checks the generation while holding the scheduler mutex); nothing takes them the other way
//! round. The scheduler mutex is never taken while `pool.queue`, `timers()` or `schedule` is
//! held, and is not held while `pool.queue` or `state` is taken. A run's counted state changes only inside a critical section that holds `pool.queue`: it
//! is queued and pushed together, and dequeued and marked associated together, so a run is never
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
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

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

/// A timer object. The handle the title holds is the address of its `Arc`.
struct Timer {
    callback: WorkCallback,
    context: usize,
    state: Mutex<WorkState>,
    wake: Condvar,
    schedule: Mutex<TimerSchedule>,
}

struct TimerSchedule {
    /// Whether the most recent `SetThreadpoolTimer*` passed a non-NULL due time
    /// (`IsThreadpoolTimerSet`).
    set: bool,
    /// Whether the scheduler still has a due time to fire for this timer.
    pending: bool,
    /// Identifies the current schedule entry; old heap entries are ignored.
    generation: u64,
    period_ms: u32,
    /// Set by `CloseThreadpoolTimer`; a racing `SetThreadpoolTimer*` that already resolved the
    /// `Arc` before the close must not re-arm a closed timer.
    closed: bool,
}

impl TimerSchedule {
    const fn new() -> TimerSchedule {
        TimerSchedule {
            set: false,
            pending: false,
            generation: 0,
            period_ms: 0,
            closed: false,
        }
    }
}

#[cfg(test)]
static LIVE_TIMERS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static TIMER_DROPPED: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

impl Drop for Timer {
    fn drop(&mut self) {
        #[cfg(test)]
        {
            *lock(&TIMER_DROPPED.0) += 1;
            LIVE_TIMERS.fetch_sub(1, SeqCst);
            TIMER_DROPPED.1.notify_all();
        }
    }
}

/// One item on the pool queue: either a submitted work run or a timer firing.
enum Job {
    Work(Arc<Work>),
    Timer(Arc<Timer>),
}

impl Job {
    fn counts(&self) -> &Mutex<WorkState> {
        match self {
            Job::Work(work) => &work.state,
            Job::Timer(timer) => &timer.state,
        }
    }

    fn wake(&self) -> &Condvar {
        match self {
            Job::Work(work) => &work.wake,
            Job::Timer(timer) => &timer.wake,
        }
    }
}

struct QueueState {
    jobs: VecDeque<Job>,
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

static TIMERS: OnceLock<Mutex<HashMap<usize, Arc<Timer>>>> = OnceLock::new();

fn timers() -> &'static Mutex<HashMap<usize, Arc<Timer>>> {
    TIMERS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lookup_timer(handle: *mut c_void) -> Option<Arc<Timer>> {
    if handle.is_null() {
        return None;
    }
    lock(timers()).get(&(handle as usize)).cloned()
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
        let job = {
            let mut state = lock(&pool.queue);
            loop {
                if let Some(job) = state.jobs.pop_front() {
                    state.busy += 1;
                    // Dequeue and the transition to "running" are one critical section (order
                    // `pool.queue` then the object's state): a run counts as queued or as
                    // associated at every instant, so a cancelling wait can never find the
                    // object idle with a callback already dispatched.
                    {
                        let mut counters = lock(job.counts());
                        counters.queued -= 1;
                        counters.associated += 1;
                        job.wake().notify_all();
                    }
                    break job;
                }
                state = pool.ready.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };
        // Test-only: lets a test hold a dispatched run here (after the accounting, before the
        // guest callback) to drive the ordering deterministically.
        #[cfg(test)]
        dispatch_hook::park_before_callback();
        run_job(job);
        lock(&pool.queue).busy -= 1;
    }
}

fn run_job(job: Job) {
    let (owner, callback, context, object, kind) = match job {
        Job::Work(work) => {
            let owner = InstanceOwner::Work(work.clone());
            (
                owner,
                work.callback,
                work.context,
                Arc::as_ptr(&work) as *mut c_void,
                "work",
            )
        }
        Job::Timer(timer) => {
            let owner = InstanceOwner::Timer(timer.clone());
            (
                owner,
                timer.callback,
                timer.context,
                Arc::as_ptr(&timer) as *mut c_void,
                "timer",
            )
        }
    };
    let instance = Box::into_raw(Box::new(Instance {
        owner,
        // SAFETY: a leaf syscall wrapper.
        thread: unsafe { GetCurrentThreadId() },
        associated: AtomicBool::new(true),
        may_run_long: AtomicBool::new(false),
    }));
    // No lock is held across the guest callback. A host panic inside the callback must not
    // unwind out of a pool worker: the guard below keeps the accounting honest on every exit
    // path, and the panic is caught here so no panic crosses the FFI boundary.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        callback(instance.cast(), context as *mut c_void, object);
    }))
    .is_err();
    // The callback may have disassociated itself, which already decremented the count.
    let instance = unsafe { Box::from_raw(instance) };
    if instance.associated.load(SeqCst) {
        instance.owner.decrement();
    }
    if panicked {
        // Visible, once, and in the log rather than across FFI: a callback that unwinds still
        // returns its worker to the pool, and every waiter on this object is released.
        if kind == "timer" {
            log_once(
                "timer-callback-panicked",
                "threadpool: a timer callback panicked; the run was accounted for and the \
                 worker returned to the pool",
            );
        } else {
            log_once(
                "callback-panicked",
                "threadpool: a work callback panicked; the run was accounted for and the worker \
                 returned to the pool",
            );
        }
    }
}

/// The object a callback instance belongs to: a work object or a timer.
enum InstanceOwner {
    Work(Arc<Work>),
    Timer(Arc<Timer>),
}

impl InstanceOwner {
    fn decrement(&self) {
        match self {
            InstanceOwner::Work(work) => {
                let mut state = lock(&work.state);
                state.associated -= 1;
                work.wake.notify_all();
            }
            InstanceOwner::Timer(timer) => {
                let mut state = lock(&timer.state);
                state.associated -= 1;
                timer.wake.notify_all();
            }
        }
    }
}

/// A callback instance: private to one run of one callback.
struct Instance {
    owner: InstanceOwner,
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
        queue.jobs.retain(|job| match job {
            Job::Work(queued) => Arc::as_ptr(queued) as usize != target,
            Job::Timer(_) => true,
        });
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

fn cancel_and_wait_timer(timer: &Arc<Timer>) {
    let pool = pool();
    let target = Arc::as_ptr(timer) as usize;
    loop {
        // Same discipline as `cancel_and_wait`: the queue is held across the decision so a
        // scheduler enqueue racing this wait is either removed here or lands after the wait.
        let mut queue = lock(&pool.queue);
        let before = queue.jobs.len();
        queue.jobs.retain(|job| match job {
            Job::Timer(queued) => Arc::as_ptr(queued) as usize != target,
            Job::Work(_) => true,
        });
        let removed = before - queue.jobs.len();
        let mut state = lock(&timer.state);
        if removed > 0 {
            state.queued -= removed;
            timer.wake.notify_all();
        }
        if state.associated == 0 && state.queued == 0 {
            return;
        }
        drop(queue);
        while state.associated > 0 && state.queued == 0 {
            state = timer.wake.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        drop(state);
    }
}

// Windows x64 `TP_CALLBACK_ENVIRON` fields. A version 1 or 2 environment is 64 bytes (with
// `u.Flags` at 56), a version 3 one (`TP_CALLBACK_ENVIRON_V3`) 72 (adding CallbackPriority and
// Size); all versions share the fields up to `FinalizationCallback`.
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
    // `u.Flags` is at offset 56 in every supported version (V1 and V2 are 64 bytes, V3 adds
    // CallbackPriority and Size after it), so a V1/V2 environment with non-zero flags must be
    // refused rather than silently ignored.
    if bytes.add(ENV_FLAGS).cast::<u32>().read_unaligned() != 0 {
        return Some("Flags");
    }
    if version == 3 {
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

// ---- timer scheduler ---------------------------------------------------------------

static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

struct Scheduled {
    due: Instant,
    seq: u64,
    generation: u64,
    timer: Weak<Timer>,
}

impl PartialEq for Scheduled {
    fn eq(&self, other: &Self) -> bool {
        self.due == other.due && self.seq == other.seq
    }
}

impl Eq for Scheduled {}

impl Ord for Scheduled {
    fn cmp(&self, other: &Self) -> Ordering {
        self.due
            .cmp(&other.due)
            .then_with(|| self.seq.cmp(&other.seq))
    }
}

impl PartialOrd for Scheduled {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct Scheduler {
    heap: BinaryHeap<Reverse<Scheduled>>,
    seq: u64,
}

static TIMER_SCHEDULER: OnceLock<(Mutex<Scheduler>, Condvar)> = OnceLock::new();
/// Whether the scheduler thread has really been started; a failed spawn is not latched.
static SCHEDULER_STARTED: Mutex<bool> = Mutex::new(false);
/// Test-only one-shot switch that makes `ensure_scheduler` report a spawn failure.
#[cfg(test)]
static FAIL_SCHEDULER_START_ONCE: AtomicBool = AtomicBool::new(false);

fn timer_scheduler() -> &'static (Mutex<Scheduler>, Condvar) {
    TIMER_SCHEDULER.get_or_init(|| {
        (
            Mutex::new(Scheduler {
                heap: BinaryHeap::new(),
                seq: 0,
            }),
            Condvar::new(),
        )
    })
}

/// Claims `started` only if `spawn` really succeeded, so a transient spawn failure is retried by
/// the next call (`ensure_started`'s rule for the pool, applied to the scheduler thread).
fn try_start(started: &mut bool, mut spawn: impl FnMut() -> bool) -> bool {
    if *started {
        return true;
    }
    if spawn() {
        *started = true;
    }
    *started
}

/// Spawns the scheduler thread if it is not running. Returns false when the OS refused the
/// thread: the caller must not leave a timer marked pending, and a later call retries.
fn ensure_scheduler() -> bool {
    #[cfg(test)]
    if FAIL_SCHEDULER_START_ONCE.swap(false, SeqCst) {
        return false;
    }
    let mut started = lock(&SCHEDULER_STARTED);
    let ok = try_start(&mut started, || {
        std::thread::Builder::new()
            .name("n64-tp-timer".to_string())
            .spawn(scheduler_loop)
            .is_ok()
    });
    if !ok {
        log_once(
            "timer-scheduler-spawn",
            "threadpool: could not start the timer scheduler thread",
        );
    }
    ok
}

/// Drops this timer's heap entries strictly older than `generation`, while holding the scheduler
/// mutex. Pruning is deliberately one-directional: an operation preempted between committing its
/// generation and reaching the heap must never delete the entry a newer generation already
/// pushed. (A bidirectional "keep only my generation" retain let the older, resumed push erase
/// the newer entry, leaving the heap holding only a superseded entry while `schedule.generation`
/// named the newer one: the timer was silently lost and never fired again.)
fn prune_timer_entries(state: &mut Scheduler, timer: &Arc<Timer>, generation: u64) {
    let target = Arc::as_ptr(timer) as usize;
    state.heap.retain(|Reverse(entry)| {
        !(entry.timer.as_ptr() as usize == target && entry.generation < generation)
    });
}

/// Drops this timer's heap entries older than `generation` under the scheduler mutex.
fn prune_scheduler_entries(timer: &Arc<Timer>, generation: u64) {
    let (mutex, _) = timer_scheduler();
    let mut state = lock(mutex);
    prune_timer_entries(&mut state, timer, generation);
}

/// Adds an entry for `timer`'s generation, first pruning only entries older than that generation
/// so replacement cannot grow the heap without bound and a resumed older call cannot erase a
/// newer entry. The generation is re-checked under the scheduler mutex (lock order: scheduler
/// mutex then `timer.schedule`), so a superseded call does not push its stale entry at all.
/// Returns false only if the scheduler thread could not be started (nothing was pushed; the
/// caller leaves `pending` false).
fn schedule_entry(timer: &Arc<Timer>, due: Instant, generation: u64) -> bool {
    if !ensure_scheduler() {
        return false;
    }
    let (mutex, ready) = timer_scheduler();
    let mut state = lock(mutex);
    {
        let sched = lock(&timer.schedule);
        if sched.closed || !sched.pending || sched.generation != generation {
            // A superseded (or cancelled/closed) call must not touch the heap at all:
            // pruning before this check let a stale call with a larger number delete the
            // current generation's entry, then return without pushing its own.
            return true;
        }
    }
    prune_timer_entries(&mut state, timer, generation);
    state.seq += 1;
    let seq = state.seq;
    state.heap.push(Reverse(Scheduled {
        due,
        seq,
        generation,
        timer: Arc::downgrade(timer),
    }));
    ready.notify_all();
    true
}

fn scheduler_loop() {
    loop {
        let panicked =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(scheduler_next)).is_err();
        if panicked {
            log_once(
                "timer-scheduler-panicked",
                "threadpool: the timer scheduler panicked; the loop restarted, though a timer being fired at that moment may have missed that firing",
            );
        }
    }
}

/// One iteration of the scheduler thread: waits for the earliest due timer, pops it and fires it.
/// Kept separate so `scheduler_loop` can catch a host panic around each iteration.
fn scheduler_next() {
    let (mutex, ready) = timer_scheduler();
    let entry = {
        let mut state = lock(mutex);
        loop {
            let now = Instant::now();
            if let Some(Reverse(next)) = state.heap.peek() {
                if next.timer.strong_count() == 0 {
                    // The timer was dropped without Close; reclaim its entry now.
                    state.heap.pop();
                    continue;
                }
                if next.due <= now {
                    let Reverse(entry) = state.heap.pop().expect("peeked heap entry vanished");
                    break entry;
                }
                let wait = next.due.saturating_duration_since(now);
                state = ready
                    .wait_timeout(state, wait)
                    .map(|(guard, _)| guard)
                    .unwrap_or_else(|e| e.into_inner().0);
                continue;
            }
            state = ready.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    };
    fire_scheduled(entry);
}

fn fire_scheduled(entry: Scheduled) {
    let Some(timer) = entry.timer.upgrade() else {
        return;
    };
    let pool = pool();
    let mut queue = lock(&pool.queue);
    let next = {
        // Lock order `pool.queue` -> timer.schedule -> timer.state.
        let mut sched = lock(&timer.schedule);
        if sched.generation != entry.generation || !sched.set || !sched.pending {
            return;
        }
        sched.pending = false;
        let period_ms = sched.period_ms;
        let mut next = None;
        if period_ms > 0 {
            let now = Instant::now();
            let period = Duration::from_millis(period_ms as u64);
            let mut next_due = entry.due.checked_add(period).unwrap_or(now);
            if next_due <= now {
                next_due = now.checked_add(period).unwrap_or(next_due);
            }
            let generation = NEXT_GENERATION.fetch_add(1, SeqCst);
            sched.pending = true;
            sched.generation = generation;
            next = Some((next_due, generation));
        }
        drop(sched);
        let mut counts = lock(&timer.state);
        counts.queued += 1;
        timer.wake.notify_all();
        drop(counts);
        next
    };
    queue.jobs.push_back(Job::Timer(timer.clone()));
    if !queue.started || queue.workers == 0 {
        ensure_started(&mut queue, pool.max.load(SeqCst), spawn_worker);
    } else {
        let max = pool.max.load(SeqCst);
        if queue.busy >= queue.workers && queue.workers < max {
            spawn_worker(&mut queue);
        }
    }
    drop(queue);
    pool.ready.notify_one();
    if let Some((due, generation)) = next {
        if !schedule_entry(&timer, due, generation) {
            let mut sched = lock(&timer.schedule);
            if sched.generation == generation {
                sched.pending = false;
            }
        }
    }
}

fn duration_from_ticks(ticks: u128) -> Duration {
    let secs = ticks / 10_000_000;
    let nanos = ((ticks % 10_000_000) as u32) * 100;
    Duration::new(secs.min(u64::MAX as u128) as u64, nanos)
}

/// Converts a `FILETIME` due-time value (100 ns units) to a monotonic deadline.
/// Negative is relative to now; zero or positive is an absolute time since 1601 (UTC).
fn deadline_from_filetime(value: i64, now: Instant) -> Instant {
    const FAR: Duration = Duration::from_secs(365 * 86_400);
    // Clamp a deadline that would overflow `Instant`: try the requested wait, then one year,
    // then `now`. Every add is checked, so the fallback cannot panic either.
    fn clamped(now: Instant, wait: Duration) -> Instant {
        now.checked_add(wait)
            .or_else(|| now.checked_add(FAR))
            .unwrap_or(now)
    }
    if value == 0 {
        return now;
    }
    if value < 0 {
        let wait = duration_from_ticks((value as i128).unsigned_abs());
        return clamped(now, wait);
    }
    let now_unix_ticks = match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(elapsed) => (elapsed.as_nanos() / 100) as i128,
        Err(_) => 0,
    };
    let now_filetime = 116_444_736_000_000_000i128 + now_unix_ticks;
    let due = value as i128;
    if due <= now_filetime {
        return now;
    }
    let wait = duration_from_ticks((due - now_filetime) as u128);
    clamped(now, wait)
}

/// Reads `pftDueTime`; `None` for a NULL pointer (cancel).
///
/// # Safety
/// `pft_due_time` must be NULL or point to a readable 8-byte `FILETIME`.
unsafe fn due_time_value(pft_due_time: *const c_void) -> Option<i64> {
    if pft_due_time.is_null() {
        None
    } else {
        Some(pft_due_time.cast::<i64>().read_unaligned())
    }
}

/// Applies one `SetThreadpoolTimer*` call; returns whether the timer's previous state was
/// "set" and no callback was queued or running (`SetThreadpoolTimerEx`'s return value, matching
/// MSDN's remark and Wine's `tp_set_timer`, which returns its `timer_set` flag and keeps it true
/// after a one-shot fires).
fn set_timer(timer: &Arc<Timer>, pft_due_time: *const c_void, ms_period: u32) -> bool {
    let due = unsafe { due_time_value(pft_due_time) }
        .map(|value| deadline_from_filetime(value, Instant::now()));
    let pool = pool();
    let queue = lock(&pool.queue);
    let (was_set, schedule, generation) = {
        // Lock order `pool.queue` -> `schedule` -> `state`, as in `fire_scheduled` and the
        // worker: holding `pool.queue` makes the "callback about to commence" observation
        // atomic against a dequeue or a firing.
        let mut sched = lock(&timer.schedule);
        if sched.closed {
            return false;
        }
        // The generation is taken while `timer.schedule` is held, as `fire_scheduled` and
        // `CloseThreadpoolTimer` do, so generation-number order equals commit order. Taking
        // it before the lock let a call that committed last carry a lower number than one
        // that committed earlier, so its prune/check compared against the wrong current.
        let generation = NEXT_GENERATION.fetch_add(1, SeqCst);
        let busy = {
            let state = lock(&timer.state);
            state.queued > 0 || state.associated > 0
        };
        let was_set = sched.set && !busy;
        sched.generation = generation;
        sched.pending = false;
        sched.period_ms = ms_period;
        match due {
            Some(deadline) => {
                sched.set = true;
                sched.pending = true;
                (was_set, Some((deadline, generation)), generation)
            }
            None => {
                sched.set = false;
                (was_set, None, generation)
            }
        }
    };
    drop(queue);
    if let Some((deadline, generation)) = schedule {
        if !schedule_entry(timer, deadline, generation) {
            // The scheduler thread could not be started: do not leave the timer claiming a
            // live schedule. The next SetThreadpoolTimer* retries the spawn.
            let mut sched = lock(&timer.schedule);
            if sched.generation == generation {
                sched.pending = false;
            }
        }
    } else {
        // Cancelled: drop this timer's entries older than this call's generation now instead of
        // at their old due time. Entries carrying a newer generation belong to a later set and
        // are left alone.
        prune_scheduler_entries(timer, generation);
    }
    was_set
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
        state.jobs.push_back(Job::Work(work));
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
        instance.owner.decrement();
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
    Native fn CreateThreadpoolTimer(pfnti: *const c_void, context: *mut c_void, pcbe: *const c_void) -> *mut c_void {
        if pfnti.is_null() {
            log_once("timer-null-callback", "threadpool: CreateThreadpoolTimer refused a NULL callback");
            set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        }
        // SAFETY: the environment is the caller's `TP_CALLBACK_ENVIRON`, checked as for work
        // objects: only NULL or the all-default `InitializeThreadpoolEnvironment` is accepted.
        if let Some(field) = unsafe { refused_environment(pcbe) } {
            let text = format!(
                "threadpool: CreateThreadpoolTimer refused the callback environment field \
                 {field}: only NULL or InitializeThreadpoolEnvironment's default is implemented"
            );
            let key = match field {
                "Pool" => "timer-env-pool",
                "CleanupGroup" => "timer-env-group",
                "CleanupGroupCancelCallback" => "timer-env-cancel",
                "RaceDll" => "timer-env-racedll",
                "ActivationContext" => "timer-env-activation",
                "FinalizationCallback" => "timer-env-finalization",
                "Flags" => "timer-env-flags",
                "CallbackPriority" => "timer-env-priority",
                _ => "timer-env-version",
            };
            log_once(key, &text);
            set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        }
        let timer = Arc::new(Timer {
            // SAFETY: a guest callback address, called with the documented timer signature.
            callback: unsafe { std::mem::transmute::<*const c_void, WorkCallback>(pfnti) },
            context: context as usize,
            state: Mutex::new(WorkState::default()),
            wake: Condvar::new(),
            schedule: Mutex::new(TimerSchedule::new()),
        });
        let handle = Arc::as_ptr(&timer) as *mut c_void;
        lock(timers()).insert(handle as usize, timer);
        #[cfg(test)]
        LIVE_TIMERS.fetch_add(1, SeqCst);
        handle
    }
    Native fn SetThreadpoolTimer(pti: *mut c_void, pft_due_time: *const c_void, ms_period: u32, _ms_window_length: u32) {
        let Some(timer) = lookup_timer(pti) else {
            log_once("timer-set-refused", "threadpool: SetThreadpoolTimer refused a closed or unknown timer object");
            set_last_error(ERROR_INVALID_PARAMETER);
            return;
        };
        set_timer(&timer, pft_due_time, ms_period);
    }
    Native fn SetThreadpoolTimerEx(pti: *mut c_void, pft_due_time: *const c_void, ms_period: u32, _ms_window_length: u32) -> i32 {
        // A handle closed concurrently with this call is caller misuse: the lookup fails and
        // this returns FALSE (with ERROR_INVALID_PARAMETER); a closed timer is never re-armed.
        let Some(timer) = lookup_timer(pti) else {
            log_once("timer-setex-refused", "threadpool: SetThreadpoolTimerEx refused a closed or unknown timer object");
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        set_timer(&timer, pft_due_time, ms_period) as i32
    }
    Native fn IsThreadpoolTimerSet(pti: *mut c_void) -> i32 {
        let Some(timer) = lookup_timer(pti) else {
            log_once("timer-is-set-refused", "threadpool: IsThreadpoolTimerSet refused a closed or unknown timer object");
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let set = lock(&timer.schedule).set;
        set as i32
    }
    Native fn WaitForThreadpoolTimerCallbacks(pti: *mut c_void, cancel: i32) {
        let Some(timer) = lookup_timer(pti) else {
            log_once("timer-wait-refused", "threadpool: WaitForThreadpoolTimerCallbacks refused a closed or unknown timer object");
            set_last_error(ERROR_INVALID_PARAMETER);
            return;
        };
        if cancel != 0 {
            cancel_and_wait_timer(&timer);
            return;
        }
        let mut state = lock(&timer.state);
        while state.associated > 0 || state.queued > 0 {
            state = timer.wake.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }
    Native fn CloseThreadpoolTimer(pti: *mut c_void) {
        // Drop the `timers()` guard before pruning: the scheduler mutex is never taken while
        // `timers()` is held.
        let removed = lock(timers()).remove(&(pti as usize));
        match removed {
            Some(timer) => {
                // Stop any pending schedule or future periodic firing; already queued and
                // running callbacks still hold their own reference and finish.
                let mut sched = lock(&timer.schedule);
                sched.set = false;
                sched.pending = false;
                sched.closed = true;
                let generation = NEXT_GENERATION.fetch_add(1, SeqCst);
                sched.generation = generation;
                drop(sched);
                // Drop this timer's entries older than the closing generation now rather than
                // at their old due time. An entry with a newer generation cannot belong to a
                // closed timer (a set that already resolved the Arc sees `closed` and refuses),
                // so this removes everything this timer had pending.
                prune_scheduler_entries(&timer, generation);
                drop(timer);
            }
            None => {
                log_once("timer-close-refused", "threadpool: CloseThreadpoolTimer refused a closed or unknown timer object");
                set_last_error(ERROR_INVALID_PARAMETER);
            }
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
fn live_timers() -> usize {
    LIVE_TIMERS.load(SeqCst)
}

/// Current number of entries in the scheduler heap (test-only observation for pruning checks).
#[cfg(test)]
fn scheduler_heap_len() -> usize {
    lock(&timer_scheduler().0).heap.len()
}

#[cfg(test)]
fn timer_is_live(handle: *mut c_void) -> bool {
    !handle.is_null() && lock(timers()).contains_key(&(handle as usize))
}

/// Waits until `n` timer objects are alive (their last callback has returned).
#[cfg(test)]
fn wait_live_timers(n: usize) {
    let mut dropped = lock(&TIMER_DROPPED.0);
    while LIVE_TIMERS.load(SeqCst) != n {
        let (guard, timed_out) = TIMER_DROPPED
            .1
            .wait_timeout(dropped, std::time::Duration::from_secs(20))
            .unwrap_or_else(|e| e.into_inner());
        dropped = guard;
        assert!(
            !timed_out.timed_out(),
            "{} timer objects still alive, wanted {}",
            LIVE_TIMERS.load(SeqCst),
            n
        );
    }
}

/// Waits until a timer has at least `expected` callbacks queued and not yet started.
#[cfg(test)]
fn wait_timer_queued_at_least(
    handle: *mut c_void,
    expected: usize,
    budget: std::time::Duration,
) -> bool {
    let timer = lookup_timer(handle).expect("timer object not live");
    let mut state = lock(&timer.state);
    while state.queued < expected {
        let (guard, timed_out) = timer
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
        /// Wall-clock instant each callback entered, in entry order.
        times: Mutex<Vec<Instant>>,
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
                times: Mutex::new(Vec::new()),
                work: AtomicUsize::new(0),
                results: Mutex::new(Vec::new()),
                nested: AtomicUsize::new(0),
                barrier: AtomicUsize::new(0),
            })
        }

        fn entered(&self, instance: *mut c_void, work: *mut c_void) {
            self.instances.lock().unwrap().push(instance as usize);
            self.threads.lock().unwrap().push(tid());
            self.times.lock().unwrap().push(Instant::now());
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

    fn create_timer(callback: WorkCallback, ctx: &Arc<Ctx>) -> *mut c_void {
        let timer = unsafe {
            CreateThreadpoolTimer(
                callback as *const () as *const c_void,
                context(ctx),
                std::ptr::null(),
            )
        };
        assert!(
            !timer.is_null(),
            "CreateThreadpoolTimer failed, error {}",
            last_error()
        );
        timer
    }

    fn set_timer_ptr(timer: *mut c_void, due: *const i64, period: u32, window: u32) {
        unsafe { SetThreadpoolTimer(timer, due.cast(), period, window) }
    }

    /// Relative due time in milliseconds (the FILETIME signed negative convention).
    fn relative_ms(ms: i64) -> i64 {
        -(ms * 10_000)
    }

    /// Absolute FILETIME `ms` milliseconds from now (the 1601 epoch).
    fn absolute_in_ms(ms: i64) -> i64 {
        let since_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos() as i128;
        let ticks = 116_444_736_000_000_000i128 + since_unix / 100 + (ms as i128) * 10_000;
        ticks as i64
    }

    fn set_timer_rel(timer: *mut c_void, ms: i64, period: u32) {
        let due = relative_ms(ms);
        set_timer_ptr(timer, &due, period, 0);
    }

    fn cancel_timer(timer: *mut c_void) {
        set_timer_ptr(timer, std::ptr::null(), 0, 0);
    }

    fn wait_timer(timer: *mut c_void, cancel: i32) {
        unsafe { WaitForThreadpoolTimerCallbacks(timer, cancel) }
    }

    fn timer_is_set(timer: *mut c_void) -> bool {
        unsafe { IsThreadpoolTimerSet(timer) != 0 }
    }

    fn close_timer(timer: *mut c_void) {
        unsafe { CloseThreadpoolTimer(timer) }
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
            "CreateThreadpoolTimer",
            "SetThreadpoolTimer",
            "SetThreadpoolTimerEx",
            "IsThreadpoolTimerSet",
            "WaitForThreadpoolTimerCallbacks",
            "CloseThreadpoolTimer",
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
        let base_timers = live_timers();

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

        // Timer exports: create registers, set arms, the callback runs, wait returns after
        // it, IsThreadpoolTimerSet reports the set, Close removes the handle.
        let timer_ctx = Ctx::new(false);
        let timer = create_timer(plain, &timer_ctx);
        assert!(
            timer_is_live(timer),
            "CreateThreadpoolTimer registered nothing"
        );
        assert!(!timer_is_set(timer), "a fresh timer is already set");
        let due = absolute_in_ms(1);
        let replaced = unsafe { SetThreadpoolTimerEx(timer, (&due as *const i64).cast(), 0, 0) };
        assert_eq!(replaced, 0, "SetThreadpoolTimerEx on a fresh timer");
        assert!(
            timer_is_set(timer),
            "SetThreadpoolTimerEx did not set the timer"
        );
        timer_ctx.wait_finished(1);
        wait_timer(timer, 0);
        assert_eq!(*lock(&timer_ctx.finished), 1, "a timer callback never ran");
        assert_ne!(
            lock(&timer_ctx.threads)[0],
            tid(),
            "the timer callback ran on the caller's thread"
        );
        close_timer(timer);
        assert!(
            !timer_is_live(timer),
            "CloseThreadpoolTimer left the handle"
        );

        wait_live(base);
        wait_live_timers(base_timers);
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

    /// `u.Flags` sits at offset 56 in V1 and V2 as well as V3, so a non-zero flags value must
    /// be refused for every supported version; `CallbackPriority` exists only in V3.
    #[test]
    fn environment_flags_are_checked_for_v1_v2_and_v3() {
        unsafe {
            for version in [1u32, 2, 3] {
                let mut env = [0u8; 72];
                env[0..4].copy_from_slice(&version.to_ne_bytes());
                if version == 3 {
                    env[60..64].copy_from_slice(&1i32.to_ne_bytes()); // NORMAL
                }
                assert_eq!(
                    refused_environment(env.as_ptr().cast()),
                    None,
                    "default V{version} environment must be accepted"
                );
                env[56..60].copy_from_slice(&1u32.to_ne_bytes());
                assert_eq!(
                    refused_environment(env.as_ptr().cast()),
                    Some("Flags"),
                    "V{version} environment flags must be refused"
                );
            }
            // Offset 60 is padding in V1/V2; a zero-filled V1/V2 environment with those bytes
            // set to HIGH (0) is still the default.
            for version in [1u32, 2] {
                let mut env = [0u8; 72];
                env[0..4].copy_from_slice(&version.to_ne_bytes());
                env[60..64].copy_from_slice(&0i32.to_ne_bytes());
                assert_eq!(
                    refused_environment(env.as_ptr().cast()),
                    None,
                    "V{version} must not read CallbackPriority"
                );
            }
            let mut env = [0u8; 72];
            env[0..4].copy_from_slice(&3u32.to_ne_bytes());
            env[60..64].copy_from_slice(&0i32.to_ne_bytes()); // HIGH
            assert_eq!(
                refused_environment(env.as_ptr().cast()),
                Some("CallbackPriority"),
                "V3 priority must still be checked"
            );
        }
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

    #[test]
    fn timer_one_shot_fires_once_on_a_pool_worker() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        warm_pool();
        let ctx = Ctx::new(false);
        let timer = create_timer(plain, &ctx);
        assert!(
            timer_is_live(timer),
            "CreateThreadpoolTimer registered nothing"
        );
        assert!(!timer_is_set(timer), "a fresh timer is already set");

        let armed_at = Instant::now();
        set_timer_rel(timer, 80, 0);
        assert!(timer_is_set(timer), "a set timer is not reported as set");

        ctx.wait_finished(1);
        let elapsed = armed_at.elapsed();
        assert!(
            elapsed >= Duration::from_millis(60),
            "a one-shot timer due in 80 ms fired after only {elapsed:?}"
        );
        wait_timer(timer, 0);
        assert_eq!(
            *lock(&ctx.finished),
            1,
            "a one-shot timer fired more than once"
        );
        assert_eq!(
            ctx.work.load(SeqCst),
            timer as usize,
            "the callback got the wrong timer handle"
        );
        assert_ne!(
            ctx.instances.lock().unwrap()[0],
            0,
            "the timer callback got no instance"
        );
        assert_ne!(
            lock(&ctx.threads)[0],
            tid(),
            "the timer callback ran on the caller's thread"
        );
        // IsThreadpoolTimerSet follows the last set's non-NULL due time, even after firing.
        assert!(timer_is_set(timer));
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(
            *lock(&ctx.finished),
            1,
            "a one-shot timer fired again after its due time"
        );

        cancel_timer(timer);
        assert!(!timer_is_set(timer), "a cancelled timer still reports set");
        wait_timer(timer, 1);
        close_timer(timer);
        assert!(
            !timer_is_live(timer),
            "CloseThreadpoolTimer left the handle"
        );
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    #[test]
    fn timer_periodic_fires_until_cancelled() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        warm_pool();
        let ctx = Ctx::new(false);
        let timer = create_timer(plain, &ctx);
        set_timer_rel(timer, 5, 15);
        ctx.wait_finished(4);

        cancel_timer(timer);
        wait_timer(timer, 1);
        let count = *lock(&ctx.finished);
        assert!(count >= 4, "a periodic timer fired only {count} times");
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(
            *lock(&ctx.finished),
            count,
            "a periodic timer fired after being cancelled"
        );

        close_timer(timer);
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    #[test]
    fn timer_wait_cancel_drops_queued_callbacks() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        let workers = warm_pool();
        // Cap the pool at its current size so every worker stays inside the blocker callback
        // and the timer's firings queue instead of running.
        let _cap = MaxGuard::new(workers);
        let blocker_ctx = Ctx::new(true);
        let _gate = GateRelease(&blocker_ctx);
        let blocker = create(plain, &blocker_ctx);
        for _ in 0..workers {
            submit(blocker);
        }
        blocker_ctx.wait_entered(workers);

        let timer_ctx = Ctx::new(false);
        let timer = create_timer(plain, &timer_ctx);
        set_timer_rel(timer, 0, 3);
        assert!(
            wait_timer_queued_at_least(timer, 2, Duration::from_secs(5)),
            "the timer never queued a second callback while the pool was full"
        );
        cancel_timer(timer);
        wait_timer(timer, 1);

        let object = lookup_timer(timer).expect("the timer object went away");
        assert_eq!(
            lock(&object.state).queued,
            0,
            "WaitForThreadpoolTimerCallbacks(TRUE) left queued callbacks"
        );
        drop(object);

        blocker_ctx.gate.release();
        blocker_ctx.wait_finished(workers);
        wait(blocker, 0);
        close(blocker);
        assert_eq!(
            *lock(&timer_ctx.finished),
            0,
            "a queued timer callback ran after it was cancelled"
        );

        close_timer(timer);
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    #[test]
    fn timer_set_ex_reports_replacing_a_pending_timer() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        warm_pool();
        let ctx = Ctx::new(false);
        let timer = create_timer(plain, &ctx);

        let due = relative_ms(1000);
        assert_eq!(
            unsafe { SetThreadpoolTimerEx(timer, (&due as *const i64).cast(), 0, 0) },
            0,
            "the first set of a fresh timer is not a replacement"
        );
        assert!(timer_is_set(timer));
        let due2 = relative_ms(1500);
        assert_eq!(
            unsafe { SetThreadpoolTimerEx(timer, (&due2 as *const i64).cast(), 0, 0) },
            1,
            "replacing a pending timer must return TRUE"
        );
        assert_eq!(
            unsafe { SetThreadpoolTimerEx(timer, std::ptr::null(), 0, 0) },
            1,
            "cancelling a pending timer must return TRUE"
        );
        assert!(!timer_is_set(timer));
        assert_eq!(
            unsafe { SetThreadpoolTimerEx(timer, std::ptr::null(), 0, 0) },
            0,
            "cancelling an unset timer must return FALSE"
        );
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(
            *lock(&ctx.finished),
            0,
            "a cancelled pending timer fired anyway"
        );

        // After a one-shot has fired, its previous state was "set" and no callback is queued or
        // running, so MSDN's remark says the function returns TRUE (Wine's tp_set_timer also
        // returns its timer_set flag, which stays TRUE after firing).
        set_timer_rel(timer, 2, 0);
        ctx.wait_finished(1);
        wait_timer(timer, 0);
        assert_eq!(
            unsafe { SetThreadpoolTimerEx(timer, (&due as *const i64).cast(), 0, 0) },
            1,
            "a fired one-shot timer was previously set and quiet, so Ex must return TRUE"
        );
        assert_eq!(
            unsafe { SetThreadpoolTimerEx(timer, std::ptr::null(), 0, 0) },
            1,
            "cancelling the new pending timer must return TRUE"
        );
        wait_timer(timer, 1);
        close_timer(timer);
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    /// MSDN: if the timer's previous state was "set" and SetThreadpoolTimerEx returns FALSE, a
    /// callback is in progress or about to commence. While the callback is held running here,
    /// cancelling must return FALSE.
    #[test]
    fn timer_set_ex_returns_false_while_callback_is_running() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        warm_pool();
        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx);
        let timer = create_timer(plain, &ctx);

        set_timer_rel(timer, 1, 0);
        ctx.wait_entered(1);
        assert_eq!(
            unsafe { SetThreadpoolTimerEx(timer, std::ptr::null(), 0, 0) },
            0,
            "a callback is running, so SetThreadpoolTimerEx must return FALSE"
        );
        assert!(
            !timer_is_set(timer),
            "the cancel did not clear the set flag"
        );
        ctx.gate.release();
        ctx.wait_finished(1);
        wait_timer(timer, 1);
        close_timer(timer);
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    #[test]
    fn timer_absolute_due_time_and_zero_due_time() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        warm_pool();

        let ctx = Ctx::new(false);
        let timer = create_timer(plain, &ctx);
        let due = absolute_in_ms(80);
        let armed_at = Instant::now();
        set_timer_ptr(timer, &due, 0, 0);
        ctx.wait_finished(1);
        let elapsed = armed_at.elapsed();
        assert!(
            elapsed >= Duration::from_millis(60),
            "an absolute-due timer fired after only {elapsed:?}, before its time"
        );
        wait_timer(timer, 0);
        close_timer(timer);

        // FILETIME zero expires immediately.
        let zero_ctx = Ctx::new(false);
        let zero_timer = create_timer(plain, &zero_ctx);
        let zero = 0i64;
        set_timer_ptr(zero_timer, &zero, 0, 0);
        zero_ctx.wait_finished(1);
        wait_timer(zero_timer, 0);
        assert_eq!(*lock(&zero_ctx.finished), 1);
        close_timer(zero_timer);
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    #[test]
    fn timer_callback_can_disassociate_itself() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        warm_pool();
        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx);
        let timer = create_timer(disassociating, &ctx);

        set_timer_rel(timer, 1, 0);
        ctx.wait_entered(1);
        let (tx, rx) = mpsc::channel();
        let handle = timer as usize;
        let waiter = std::thread::spawn(move || {
            wait_timer(handle as *mut c_void, 0);
            tx.send(()).unwrap();
        });
        assert!(
            rx.recv_timeout(Duration::from_secs(20)).is_ok(),
            "a disassociated timer callback still held its waiter"
        );
        waiter.join().unwrap();
        assert_eq!(
            *lock(&ctx.finished),
            0,
            "the disassociated callback was already finished when the wait returned"
        );
        ctx.gate.release();
        ctx.wait_finished(1);
        close_timer(timer);
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    #[test]
    fn timer_create_refuses_bad_arguments_and_errors_refuse_bad_handles() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        let ctx = Ctx::new(false);
        let callback = plain as *const () as *const c_void;
        let context_ptr = context(&ctx);
        let due = relative_ms(10);

        unsafe {
            assert!(
                CreateThreadpoolTimer(std::ptr::null(), context_ptr, std::ptr::null()).is_null()
            );
            assert_eq!(last_error(), 87, "NULL callback");

            let mut env = [0u8; 72];
            assert!(CreateThreadpoolTimer(callback, context_ptr, env.as_ptr().cast()).is_null());
            assert_eq!(last_error(), 87, "environment version 0");

            env[0..4].copy_from_slice(&3u32.to_ne_bytes());
            env[64..68].copy_from_slice(&72u32.to_ne_bytes());
            env[8..16].copy_from_slice(&1usize.to_ne_bytes());
            assert!(CreateThreadpoolTimer(callback, context_ptr, env.as_ptr().cast()).is_null());
            assert_eq!(last_error(), 87, "environment naming a pool");

            let mut env = [0u8; 72];
            env[0..4].copy_from_slice(&3u32.to_ne_bytes());
            env[64..68].copy_from_slice(&72u32.to_ne_bytes());
            env[60..64].copy_from_slice(&0i32.to_ne_bytes()); // HIGH
            assert!(CreateThreadpoolTimer(callback, context_ptr, env.as_ptr().cast()).is_null());
            assert_eq!(last_error(), 87, "environment priority HIGH");

            SetThreadpoolTimer(std::ptr::null_mut(), (&due as *const i64).cast(), 0, 0);
            assert_eq!(last_error(), 87, "Set(NULL)");
            assert_eq!(
                SetThreadpoolTimerEx(std::ptr::null_mut(), (&due as *const i64).cast(), 0, 0),
                0
            );
            assert_eq!(last_error(), 87, "SetEx(NULL)");
            assert_eq!(IsThreadpoolTimerSet(std::ptr::null_mut()), 0);
            assert_eq!(last_error(), 87, "IsSet(NULL)");
            WaitForThreadpoolTimerCallbacks(std::ptr::null_mut(), 0);
            assert_eq!(last_error(), 87, "Wait(NULL)");
            WaitForThreadpoolTimerCallbacks(std::ptr::null_mut(), 1);
            assert_eq!(last_error(), 87, "Wait(NULL, cancel)");
            CloseThreadpoolTimer(std::ptr::null_mut());
            assert_eq!(last_error(), 87, "Close(NULL)");
        }

        // The default environment is accepted for timers too.
        let mut env = [0xffu8; 72];
        unsafe { InitializeThreadpoolEnvironment(env.as_mut_ptr().cast()) };
        let timer = unsafe { CreateThreadpoolTimer(callback, context_ptr, env.as_ptr().cast()) };
        assert!(
            !timer.is_null(),
            "the default environment was refused for a timer, error {}",
            last_error()
        );
        set_timer_rel(timer, 1, 0);
        ctx.wait_finished(1);
        wait_timer(timer, 0);
        close_timer(timer);
        unsafe { DestroyThreadpoolEnvironment(env.as_mut_ptr().cast()) };

        // A closed handle is refused by every timer entry point; a second close too.
        let closed = create_timer(plain, &ctx);
        close_timer(closed);
        assert!(!timer_is_live(closed));
        unsafe {
            SetThreadpoolTimer(closed, (&due as *const i64).cast(), 0, 0);
            assert_eq!(last_error(), 87, "Set after Close");
            assert_eq!(
                SetThreadpoolTimerEx(closed, (&due as *const i64).cast(), 0, 0),
                0
            );
            assert_eq!(last_error(), 87, "SetEx after Close");
            assert_eq!(IsThreadpoolTimerSet(closed), 0);
            assert_eq!(last_error(), 87, "IsSet after Close");
            WaitForThreadpoolTimerCallbacks(closed, 0);
            assert_eq!(last_error(), 87, "Wait after Close");
            WaitForThreadpoolTimerCallbacks(closed, 1);
            assert_eq!(last_error(), 87, "Wait(cancel) after Close");
            CloseThreadpoolTimer(closed);
            assert_eq!(last_error(), 87, "second Close");
        }
        assert_eq!(*lock(&ctx.finished), 1, "a closed timer ran a callback");
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    /// Two timers with different relative due times fire in due order. All but one pool worker
    /// is held in a blocker callback so the single free worker drains the FIFO queue serially,
    /// making the recorded entry order deterministic rather than a race between workers.
    #[test]
    fn timer_two_timers_fire_in_due_order() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        let workers = warm_pool();
        let _cap = MaxGuard::new(workers);

        let blocker_ctx = Ctx::new(true);
        let _gate = GateRelease(&blocker_ctx);
        let blocker = create(plain, &blocker_ctx);
        for _ in 0..workers.saturating_sub(1) {
            submit(blocker);
        }
        if workers > 1 {
            blocker_ctx.wait_entered(workers - 1);
        }

        let early_ctx = Ctx::new(false);
        let late_ctx = Ctx::new(false);
        let early = create_timer(plain, &early_ctx);
        let late = create_timer(plain, &late_ctx);
        let started = Instant::now();
        // Arm the later timer first so the ordering is the heap's, not the call order's.
        set_timer_rel(late, 700, 0);
        set_timer_rel(early, 40, 0);

        early_ctx.wait_finished(1);
        late_ctx.wait_finished(1);
        wait_timer(early, 0);
        wait_timer(late, 0);
        let early_at = lock(&early_ctx.times)[0];
        let late_at = lock(&late_ctx.times)[0];
        assert!(
            early_at < late_at,
            "the later-due timer fired before the earlier-due one ({:?} vs {:?} after start)",
            early_at.duration_since(started),
            late_at.duration_since(started)
        );
        assert_eq!(*lock(&early_ctx.finished), 1);
        assert_eq!(*lock(&late_ctx.finished), 1);

        blocker_ctx.gate.release();
        blocker_ctx.wait_finished(workers - 1);
        close(blocker);
        close_timer(early);
        close_timer(late);
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    /// Replacing a pending timer with a later due time must not fire at the old due time: set
    /// due X, reset to Y > X, and assert the single fire happens at Y (measured from the reset).
    #[test]
    fn timer_replacing_pending_timer_does_not_fire_at_old_due() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        warm_pool();
        let ctx = Ctx::new(false);
        let timer = create_timer(plain, &ctx);

        set_timer_rel(timer, 60, 0);
        let reset_at = Instant::now();
        set_timer_rel(timer, 700, 0);

        ctx.wait_finished(1);
        let fired_after = lock(&ctx.times)[0].duration_since(reset_at);
        assert!(
            fired_after >= Duration::from_millis(500),
            "the timer fired {fired_after:?} after being reset to 700 ms: it fired at the replaced due time"
        );
        wait_timer(timer, 0);
        assert_eq!(
            *lock(&ctx.finished),
            1,
            "a one-shot timer fired more than once"
        );
        close_timer(timer);
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    /// Replacement and close prune the timer's stale scheduler entries instead of leaving them
    /// until their old due time (a 1 h timer refreshed every second would otherwise grow the
    /// heap without bound and keep each dead timer allocation alive through its Weak entry).
    #[test]
    fn timer_replacement_and_close_prune_stale_scheduler_entries() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        warm_pool();
        let ctx = Ctx::new(false);
        let base_heap = scheduler_heap_len();
        let timer = create_timer(plain, &ctx);

        set_timer_rel(timer, 3_600_000, 0);
        let one_entry = scheduler_heap_len();
        assert_eq!(
            one_entry,
            base_heap + 1,
            "a set timer did not add exactly one heap entry"
        );
        for _ in 0..100 {
            set_timer_rel(timer, 3_600_000, 0);
        }
        assert_eq!(
            scheduler_heap_len(),
            one_entry,
            "replacing a timer 100 times accumulated stale heap entries"
        );

        cancel_timer(timer);
        assert_eq!(
            scheduler_heap_len(),
            base_heap,
            "cancelling a timer left its heap entry behind"
        );
        set_timer_rel(timer, 3_600_000, 0);
        assert_eq!(scheduler_heap_len(), base_heap + 1);
        close_timer(timer);
        assert_eq!(
            scheduler_heap_len(),
            base_heap,
            "CloseThreadpoolTimer left the timer's heap entry behind"
        );
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    /// A host panic inside a timer callback must be caught and accounted for: the wait on the
    /// timer returns, the worker is returned to the pool, and later timers still fire.
    #[test]
    fn timer_callback_panic_leaves_the_pool_usable() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        let workers = warm_pool();
        let ctx = Ctx::new(false);
        let timer = create_timer(panicking, &ctx);

        set_timer_rel(timer, 1, 0);
        ctx.wait_entered(1);
        wait_timer(timer, 0); // without the panic guard this wait never returns
        assert_eq!(
            *lock(&ctx.entered),
            1,
            "the panicking timer run never started"
        );
        assert_eq!(
            worker_count(),
            workers,
            "the panicking timer callback cost the pool a worker"
        );
        close_timer(timer);

        let later_ctx = Ctx::new(false);
        let later = create_timer(plain, &later_ctx);
        set_timer_rel(later, 1, 0);
        later_ctx.wait_finished(1);
        wait_timer(later, 0);
        assert_eq!(*lock(&later_ctx.finished), 1);
        close_timer(later);
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    /// Generations of the scheduler heap entries that belong to `timer`.
    fn timer_heap_generations(timer: &Arc<Timer>) -> Vec<u64> {
        let target = Arc::as_ptr(timer) as usize;
        lock(&timer_scheduler().0)
            .heap
            .iter()
            .filter(|Reverse(entry)| entry.timer.as_ptr() as usize == target)
            .map(|Reverse(entry)| entry.generation)
            .collect()
    }

    /// `try_start` must claim `started` only after `spawn` really succeeded, so a transient
    /// spawn failure is retried on the next call and a real start is not re-spawned.
    #[test]
    fn try_start_retries_after_a_failed_spawn_and_does_not_respawn() {
        let mut started = false;
        assert!(!try_start(&mut started, || false));
        assert!(!started, "a failed spawn latched started");
        let mut attempts = 0;
        assert!(try_start(&mut started, || {
            attempts += 1;
            true
        }));
        assert!(started);
        assert_eq!(attempts, 1);
        attempts = 0;
        assert!(try_start(&mut started, || {
            attempts += 1;
            false
        }));
        assert_eq!(attempts, 0, "try_start spawned again after it had started");
    }

    /// Regression for the generation race in scheduler-heap pruning: a call preempted after
    /// committing its generation but before pushing must never delete the entry a newer
    /// generation already pushed. Calling `schedule_entry` with the stale generation after the
    /// newer push reproduces that exact ordering; before the fix the retain dropped the newer
    /// entry, the heap held only the superseded one, and the timer never fired.
    #[test]
    fn timer_older_schedule_entry_cannot_erase_a_newer_generation() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        warm_pool();
        let ctx = Ctx::new(false);
        let timer = create_timer(plain, &ctx);
        let timer_arc = lookup_timer(timer).expect("timer live");

        // A commits GA and is preempted before pushing.
        let ga = NEXT_GENERATION.fetch_add(1, SeqCst);
        {
            let mut sched = lock(&timer_arc.schedule);
            sched.set = true;
            sched.pending = true;
            sched.generation = ga;
        }
        // B commits GB and pushes GB.
        let gb = NEXT_GENERATION.fetch_add(1, SeqCst);
        {
            let mut sched = lock(&timer_arc.schedule);
            sched.set = true;
            sched.pending = true;
            sched.generation = gb;
        }
        assert!(schedule_entry(
            &timer_arc,
            Instant::now() + Duration::from_millis(1),
            gb
        ));
        // A resumes and reaches schedule_entry with its superseded generation.
        assert!(schedule_entry(
            &timer_arc,
            Instant::now() + Duration::from_secs(3600),
            ga
        ));
        assert_eq!(
            timer_heap_generations(&timer_arc),
            vec![gb],
            "the superseded push changed the newer generation's heap entry"
        );

        // The timer must actually fire from GB.
        ctx.wait_finished(1);
        wait_timer(timer, 0);
        assert_eq!(*lock(&ctx.finished), 1);
        close_timer(timer);
        drop(timer_arc);
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    /// Zephyr's r2 probe, driven deterministically. A `SetThreadpoolTimer*` that took its
    /// generation before the schedule lock could commit a *lower* number than a call that
    /// committed earlier, so the current generation was numerically smaller than a stale call's
    /// number. Steps 3-4 of that interleaving: A's current generation has a heap entry, then B's
    /// superseded `schedule_entry` (with the larger number) resumes. Before the fix it pruned
    /// A's current entry and then failed its generation check without pushing its own, leaving
    /// `set = true`, `pending = true` and an empty heap: the timer never fired.
    #[test]
    fn timer_stale_larger_schedule_entry_cannot_prune_current_entry() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        warm_pool();
        let ctx = Ctx::new(false);
        let timer = create_timer(plain, &ctx);
        let timer_arc = lookup_timer(timer).expect("timer live");

        // A fetched ga before B fetched gb (gb > ga), but A committed last, so the current
        // generation is the numerically smaller ga.
        let ga = NEXT_GENERATION.fetch_add(1, SeqCst);
        let gb = NEXT_GENERATION.fetch_add(1, SeqCst);
        assert!(gb > ga);
        {
            let mut sched = lock(&timer_arc.schedule);
            sched.set = true;
            sched.pending = true;
            sched.generation = ga;
        }
        assert!(schedule_entry(
            &timer_arc,
            Instant::now() + Duration::from_millis(1),
            ga
        ));
        assert_eq!(timer_heap_generations(&timer_arc), vec![ga]);

        // B resumes with its superseded, numerically larger generation.
        assert!(schedule_entry(
            &timer_arc,
            Instant::now() + Duration::from_secs(3600),
            gb
        ));
        assert_eq!(
            timer_heap_generations(&timer_arc),
            vec![ga],
            "a superseded schedule_entry pruned the current generation's heap entry"
        );
        {
            let sched = lock(&timer_arc.schedule);
            assert!(
                sched.set && sched.pending,
                "timer lost its set/pending state"
            );
            assert_eq!(sched.generation, ga);
        }

        // The surviving entry is the one that fires.
        ctx.wait_finished(1);
        wait_timer(timer, 0);
        assert_eq!(*lock(&ctx.finished), 1);
        close_timer(timer);
        drop(timer_arc);
        wait_live(base_works);
        wait_live(base_timers);
    }

    /// Generation numbers must follow commit order: `set_timer` may only take its generation
    /// while `timer.schedule` is held. Hold the schedule mutex, let a racing set block on it,
    /// and prove no generation was consumed until the lock was released.
    #[test]
    fn timer_generation_is_assigned_under_the_schedule_lock() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        warm_pool();
        let ctx = Ctx::new(false);
        let timer = create_timer(plain, &ctx);
        let timer_arc = lookup_timer(timer).expect("timer live");
        let handle = timer as usize;
        let before = NEXT_GENERATION.load(SeqCst);

        let held = lock(&timer_arc.schedule);
        let setter = std::thread::spawn(move || {
            set_timer_rel(handle as *mut c_void, 3_600_000, 0);
        });
        // `set_timer` takes `pool.queue` before blocking on `timer.schedule`; once the queue
        // lock is held, the racing call is parked at the schedule lock.
        let start = Instant::now();
        loop {
            if pool().queue.try_lock().is_err() {
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "SetThreadpoolTimer never reached timer.schedule"
            );
            std::thread::yield_now();
        }
        assert_eq!(
            NEXT_GENERATION.load(SeqCst),
            before,
            "set_timer took a generation before holding timer.schedule"
        );
        drop(held);
        setter.join().unwrap();

        let after = NEXT_GENERATION.load(SeqCst);
        assert_eq!(
            after,
            before + 1,
            "the set did not commit exactly one generation"
        );
        {
            let sched = lock(&timer_arc.schedule);
            // `fetch_add` returns the pre-increment value: the set committed `before`.
            assert_eq!(sched.generation, before);
            assert!(sched.set && sched.pending);
        }
        assert_eq!(timer_heap_generations(&timer_arc), vec![before]);

        cancel_timer(timer);
        assert!(timer_heap_generations(&timer_arc).is_empty());
        close_timer(timer);
        drop(timer_arc);
        wait_live(base_works);
        wait_live(base_timers);
    }

    /// The cancel variant of the same race: a cancel preempted before its prune must not remove
    /// the entry a later set's generation pushed. The prune carries the cancelling generation and
    /// only removes entries strictly older than it.
    #[test]
    fn timer_older_cancel_prune_cannot_erase_a_newer_generation() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        warm_pool();
        let ctx = Ctx::new(false);
        let timer = create_timer(plain, &ctx);
        let timer_arc = lookup_timer(timer).expect("timer live");

        // A commits a cancel (generation GA) and is preempted before pruning.
        let ga = NEXT_GENERATION.fetch_add(1, SeqCst);
        {
            let mut sched = lock(&timer_arc.schedule);
            sched.set = false;
            sched.pending = false;
            sched.generation = ga;
        }
        // B commits a set GB and pushes its entry.
        let gb = NEXT_GENERATION.fetch_add(1, SeqCst);
        {
            let mut sched = lock(&timer_arc.schedule);
            sched.set = true;
            sched.pending = true;
            sched.generation = gb;
        }
        assert!(schedule_entry(
            &timer_arc,
            Instant::now() + Duration::from_millis(1),
            gb
        ));
        // A resumes and runs its cancel prune.
        prune_scheduler_entries(&timer_arc, ga);
        assert_eq!(
            timer_heap_generations(&timer_arc),
            vec![gb],
            "the stale cancel prune removed the newer generation's entry"
        );

        ctx.wait_finished(1);
        wait_timer(timer, 0);
        assert_eq!(*lock(&ctx.finished), 1);
        close_timer(timer);
        drop(timer_arc);
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    /// A scheduler spawn failure must not leave the timer claiming a live schedule: the call
    /// clears `pending`, pushes nothing, and the next SetThreadpoolTimer* retries and fires.
    #[test]
    fn timer_failed_scheduler_start_clears_pending_and_retries() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        warm_pool();
        let ctx = Ctx::new(false);
        let base_heap = scheduler_heap_len();
        let timer = create_timer(plain, &ctx);
        let timer_arc = lookup_timer(timer).expect("timer live");

        FAIL_SCHEDULER_START_ONCE.store(true, SeqCst);
        set_timer_rel(timer, 3_600_000, 0);
        {
            let sched = lock(&timer_arc.schedule);
            assert!(
                !sched.pending,
                "a failed schedule_entry left the timer pending"
            );
            assert!(sched.set, "the set call should still be recorded as set");
        }
        assert!(
            timer_is_set(timer),
            "IsThreadpoolTimerSet should report the most recent set call"
        );
        assert_eq!(
            scheduler_heap_len(),
            base_heap,
            "a failed schedule_entry pushed an entry"
        );

        // The next set retries the spawn and the timer fires.
        set_timer_rel(timer, 1, 0);
        ctx.wait_finished(1);
        wait_timer(timer, 0);
        assert_eq!(*lock(&ctx.finished), 1);
        close_timer(timer);
        drop(timer_arc);
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    /// A Close racing a Set that already resolved the Arc (as `set_timer` holds it) must not
    /// leave a stale heap entry or re-arm the timer: the closed check refuses the set.
    #[test]
    fn timer_close_racing_a_resolved_set_does_not_rearm() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        warm_pool();
        let ctx = Ctx::new(false);
        let base_heap = scheduler_heap_len();
        let timer = create_timer(plain, &ctx);
        let timer_arc = lookup_timer(timer).expect("timer live");

        close_timer(timer);
        let due = relative_ms(1);
        assert!(
            !set_timer(&timer_arc, (&due as *const i64).cast(), 0),
            "a set that already resolved the Arc re-armed a closed timer"
        );
        assert_eq!(
            scheduler_heap_len(),
            base_heap,
            "the closed timer's set left a stale heap entry"
        );
        drop(timer_arc);
        wait_live(base_works);
        wait_live_timers(base_timers);
    }

    /// WaitForThreadpoolTimerCallbacks(timer, FALSE) must block while the timer's callback is
    /// running (the work-object test covers the same contract for work objects).
    #[test]
    fn timer_wait_without_cancel_blocks_for_the_running_callback() {
        let _serial = serial();
        let base_works = live_works();
        let base_timers = live_timers();
        warm_pool();
        let ctx = Ctx::new(true);
        let _gate = GateRelease(&ctx);
        let timer = create_timer(plain, &ctx);
        let handle = timer as usize;

        set_timer_rel(timer, 1, 0);
        ctx.wait_entered(1);
        let (tx, rx) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            wait_timer(handle as *mut c_void, 0);
            tx.send(()).unwrap();
        });
        let early = rx.recv_timeout(Duration::from_millis(100));
        ctx.gate.release();
        assert!(
            early.is_err(),
            "WaitForThreadpoolTimerCallbacks returned while the callback was still running"
        );
        assert!(
            rx.recv_timeout(Duration::from_secs(20)).is_ok(),
            "wait never returned"
        );
        waiter.join().unwrap();
        ctx.wait_finished(1);
        close_timer(timer);
        wait_live(base_works);
        wait_live_timers(base_timers);
    }
}
