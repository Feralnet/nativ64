//! Suspending a running thread (`SuspendThread` on a started thread, `GetThreadContext`,
//! `SetThreadContext`), which a stop-the-world garbage collector needs.
//!
//! The suspender sends the target a real-time signal ([`SIGNAL_OFFSET`] above `SIGRTMIN`). The
//! handler, running on the target, copies the interrupted registers into the thread's
//! [`Parked`] record as a Windows `CONTEXT`, publishes `PARKED` and sleeps on a futex until
//! `ResumeThread` publishes `GO`; it then loads the (possibly edited) `CONTEXT` back into the
//! signal frame and returns, so the thread continues where it was, or where `SetThreadContext`
//! put it. The suspender returns once the target is parked, so a following `GetThreadContext`
//! sees the registers at the stop.
//!
//! Host locks: a thread must not be stopped while it holds the kernel lock or a per-object lock
//! (the suspender needs them to resume it). Those locks are taken through [`Held`], which counts
//! the thread as "in a host section"; the handler then only records a pending request, and the
//! section's end re-raises the signal to the thread itself, which stops outside any lock.
//!
//! Every other host lock (the memory table, the stacks table, the vectored handlers, the stderr
//! lock, the libc heap...) is covered by position instead: the handler only parks a thread whose
//! interrupted `rip` is outside the host's own code (the executable and the libraries it loaded:
//! [`host_ranges`]), i.e. in guest code. A thread caught inside any host function (an export, libc,
//! a lock slow path) is left alone and the suspender sends the signal again until it is back in
//! guest code. Host code that waits for something without holding a lock is marked with
//! [`blocking`], which allows the stop there; a thread found sitting on a system call for more than
//! [`FORCE_AFTER`] is stopped anyway (a wait nobody marked). The world is therefore never stopped
//! with a host lock held, so the suspender may allocate or take those locks.
//!
//! Limits: a thread inside a system call is interrupted by the signal (the call restarts, or fails with `EINTR` as for any
//! signal); only the integer, control and floating-point (`fxsave` area) parts of the `CONTEXT`
//! are kept.

use crate::seh::{
    CONTEXT_EFLAGS_OFF, CONTEXT_FLAGS_OFF, CONTEXT_MXCSR_OFF, CONTEXT_RAX_OFF, CONTEXT_RIP_OFF,
    CONTEXT_SEGCS_OFF, CONTEXT_SIZE,
};
use std::cell::{Cell, UnsafeCell};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};
use std::sync::{Mutex, Once};
use std::time::{Duration, Instant};

/// The signal is `SIGRTMIN() + SIGNAL_OFFSET` (offset 2 is the GPU fault report, 1 is free).
const SIGNAL_OFFSET: i32 = 3;

const RUNNING: u32 = 0;
const REQUESTED: u32 = 1;
const PARKED: u32 = 2;
const GO: u32 = 3;
/// The thread left the registry (it is ending): nothing will ever park it.
const GONE: u32 = 4;

/// `CONTEXT_AMD64 | CONTROL | INTEGER | FLOATING_POINT`, what a stop records.
const CONTEXT_STOP_FLAGS: u32 = 0x10_000b;
/// `CONTEXT_XSTATE`: never filled, so never reported.
const CONTEXT_XSTATE: u32 = 0x20;
const CONTEXT_FP_OFF: usize = 0x100;
const FXSAVE_SIZE: usize = 512;

#[repr(C, align(16))]
struct Ctx([u8; CONTEXT_SIZE]);

/// Per-thread record of a stop.
pub struct Parked {
    state: AtomicU32,
    /// The suspender gave up waiting for the thread to leave host code: stop it on a system call.
    force: AtomicBool,
    ctx: Box<UnsafeCell<Ctx>>,
}

// SAFETY: `ctx` is written by the target while `state` is REQUESTED/PARKED-entering and by the
// owner of the suspend transition (the thread lock) while PARKED; the state word orders them.
unsafe impl Sync for Parked {}

impl Parked {
    pub fn new() -> Parked {
        Parked {
            state: AtomicU32::new(RUNNING),
            force: AtomicBool::new(false),
            ctx: Box::new(UnsafeCell::new(Ctx([0; CONTEXT_SIZE]))),
        }
    }

    pub fn is_parked(&self) -> bool {
        self.state.load(Acquire) == PARKED
    }

    /// The stack pointer the thread had when it stopped, `None` unless it is parked.
    pub fn parked_rsp(&self) -> Option<usize> {
        // SAFETY: while PARKED the context is only read.
        self.is_parked().then(|| unsafe {
            ((*self.ctx.get()).0.as_ptr().add(CONTEXT_RAX_OFF + 8 * 4) as *const u64).read()
                as usize
        })
    }
}

/// After this long a stop request stops a thread that sits on a system call in host code.
const FORCE_AFTER: Duration = Duration::from_millis(300);
/// How long a stop request waits for the thread before giving up.
const STOP_TIMEOUT: Duration = Duration::from_secs(10);

const MAX_RANGES: usize = 256;
/// Executable ranges of the host (`start`, `end`), published by [`refresh_host_ranges`]; read by
/// the signal handler, so a fixed table without a lock.
static RANGES: [(AtomicUsize, AtomicUsize); MAX_RANGES] =
    [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; MAX_RANGES];
static N_RANGES: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn add_ranges(
    info: *mut libc::dl_phdr_info,
    _size: usize,
    _data: *mut libc::c_void,
) -> i32 {
    let info = &*info;
    for i in 0..info.dlpi_phnum as usize {
        let ph = &*info.dlpi_phdr.add(i);
        if ph.p_type == libc::PT_LOAD && ph.p_flags & libc::PF_X != 0 {
            let start = info.dlpi_addr as usize + ph.p_vaddr as usize;
            add_range(start, start + ph.p_memsz as usize);
        }
    }
    0
}

fn add_range(start: usize, end: usize) {
    let n = N_RANGES.load(Acquire);
    if RANGES[..n]
        .iter()
        .any(|(s, e)| s.load(Relaxed) == start && e.load(Relaxed) == end)
        || n == MAX_RANGES
    {
        return;
    }
    RANGES[n].0.store(start, Relaxed);
    RANGES[n].1.store(end, Relaxed);
    N_RANGES.store(n + 1, Release);
}

/// Records the executable segments of every object the host has loaded so far (the executable,
/// libc, the graphics libraries...). Called before each stop, so a library loaded later counts.
pub fn refresh_host_ranges() {
    static LOCK: Mutex<()> = Mutex::new(());
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the callback only reads the program headers it is given.
    unsafe { libc::dl_iterate_phdr(Some(add_ranges), std::ptr::null_mut()) };
}

/// True when `rip` lies in the host's own code.
fn in_host_code(rip: usize) -> bool {
    let n = N_RANGES.load(Acquire);
    RANGES[..n]
        .iter()
        .any(|(s, e)| (s.load(Relaxed)..e.load(Relaxed)).contains(&rip))
}

/// True when `rip` is at, or just after, a `syscall` instruction (a thread waiting in the kernel:
/// the kernel rewinds `rip` onto the instruction when it restarts the call).
unsafe fn at_syscall(rip: usize) -> bool {
    let w = |a: usize| (a as *const [u8; 2]).read_unaligned() == [0x0f, 0x05];
    w(rip) || (in_host_code(rip - 2) && w(rip - 2))
}

thread_local! {
    /// The record of the calling thread's own object, for the signal handler.
    static MY_PARK: Cell<*const Parked> = const { Cell::new(std::ptr::null()) };
    /// Nesting depth of the host sections (locks) the thread is in.
    static IN_HOST: Cell<u32> = const { Cell::new(0) };
    /// A stop request arrived inside a host section.
    static PENDING: Cell<bool> = const { Cell::new(false) };
    /// The thread waits for something and holds no host lock: it may be stopped here.
    static BLOCKING: Cell<bool> = const { Cell::new(false) };
    /// Test threads whose Rust code stands for guest code.
    #[cfg(test)]
    static GUEST_LIKE: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f`, a wait that holds no host lock (a futex, a sleep), during which the thread may be
/// stopped even though it is in host code.
pub fn blocking<R>(f: impl FnOnce() -> R) -> R {
    let old = BLOCKING.with(|c| c.replace(true));
    let r = f();
    BLOCKING.with(|c| c.set(old));
    r
}

/// Test only: the calling thread's Rust code counts as guest code (it may be stopped anywhere).
#[cfg(test)]
pub fn code_is_guest() {
    GUEST_LIKE.with(|c| c.set(true));
}

/// Makes `p` the record the signal handler of this thread fills in. Null: the thread is
/// ending, so its previous record is published as gone.
pub fn register_current(p: *const Parked) {
    let old = MY_PARK.with(|c| c.replace(p));
    if p.is_null() && !old.is_null() {
        // SAFETY: the record lives as long as the thread's object, which the caller holds.
        let park = unsafe { &*old };
        park.state.store(GONE, Release);
        futex(
            &park.state,
            libc::FUTEX_WAKE,
            i32::MAX as u32,
            std::ptr::null(),
        );
    }
}

/// Marks the thread as inside a host section until dropped; see the module comment.
pub struct Section;

impl Section {
    pub fn enter() -> Section {
        IN_HOST.with(|c| c.set(c.get() + 1));
        Section
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        let left = IN_HOST.with(|c| {
            c.set(c.get() - 1);
            c.get() == 0
        });
        if left && PENDING.with(|c| c.replace(false)) {
            // SAFETY: tgkill of this very thread.
            unsafe {
                libc::syscall(
                    libc::SYS_tgkill,
                    libc::getpid(),
                    libc::syscall(libc::SYS_gettid),
                    libc::SIGRTMIN() + SIGNAL_OFFSET,
                )
            };
        }
    }
}

/// A lock guard that keeps its thread from being stopped while held.
pub struct Held<G> {
    guard: G, // dropped before `_s`: the lock is free when a pending stop is taken
    _s: Section,
}

impl<G> Held<G> {
    /// Opens the section, then takes the lock with `f`, so no stop lands while it is held.
    pub fn new(f: impl FnOnce() -> G) -> Held<G> {
        let s = Section::enter();
        Held { guard: f(), _s: s }
    }
}

impl<G: Deref> Deref for Held<G> {
    type Target = G::Target;
    fn deref(&self) -> &G::Target {
        &self.guard
    }
}

impl<G: DerefMut> DerefMut for Held<G> {
    fn deref_mut(&mut self) -> &mut G::Target {
        &mut self.guard
    }
}

/// x86 encoding order of the general registers in a `CONTEXT`, as `ucontext` indexes.
const GREG: [i32; 16] = [
    libc::REG_RAX,
    libc::REG_RCX,
    libc::REG_RDX,
    libc::REG_RBX,
    libc::REG_RSP,
    libc::REG_RBP,
    libc::REG_RSI,
    libc::REG_RDI,
    libc::REG_R8,
    libc::REG_R9,
    libc::REG_R10,
    libc::REG_R11,
    libc::REG_R12,
    libc::REG_R13,
    libc::REG_R14,
    libc::REG_R15,
];

fn futex(addr: &AtomicU32, op: i32, val: u32, ts: *const libc::timespec) {
    // SAFETY: a plain futex call on a live atomic.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            addr.as_ptr(),
            op | libc::FUTEX_PRIVATE_FLAG,
            val,
            ts,
        )
    };
}

/// Writes the registers of the machine context `uc` into the `CONTEXT` at `c`.
unsafe fn save(c: *mut u8, uc: *mut libc::ucontext_t) {
    let g = &(*uc).uc_mcontext.gregs;
    std::ptr::write_bytes(c, 0, CONTEXT_SIZE);
    (c.add(CONTEXT_FLAGS_OFF) as *mut u32).write(CONTEXT_STOP_FLAGS);
    let fp = (*uc).uc_mcontext.fpregs;
    if !fp.is_null() {
        std::ptr::copy_nonoverlapping(fp as *const u8, c.add(CONTEXT_FP_OFF), FXSAVE_SIZE);
        (c.add(CONTEXT_MXCSR_OFF) as *mut u32).write((*fp).mxcsr);
    }
    (c.add(CONTEXT_SEGCS_OFF) as *mut u16).write(g[libc::REG_CSGSFS as usize] as u16);
    (c.add(CONTEXT_EFLAGS_OFF) as *mut u32).write(g[libc::REG_EFL as usize] as u32);
    for (i, r) in GREG.iter().enumerate() {
        (c.add(CONTEXT_RAX_OFF + 8 * i) as *mut u64).write(g[*r as usize] as u64);
    }
    (c.add(CONTEXT_RIP_OFF) as *mut u64).write(g[libc::REG_RIP as usize] as u64);
}

extern "C" {
    fn getcontext(ucp: *mut libc::ucontext_t) -> i32;
}

/// `SetThreadContext` of a thread that has not run yet: `rip` (control) replaces its start
/// routine and `rcx` (integer) its parameter.
///
/// # Safety
/// `src` must be readable for `CONTEXT_SIZE` bytes.
pub unsafe fn edit_initial(src: *const u8, entry: &mut usize, arg: &mut usize) {
    let flags = (src.add(CONTEXT_FLAGS_OFF) as *const u32).read_unaligned();
    if flags & 0x1 != 0 {
        *entry = (src.add(CONTEXT_RIP_OFF) as *const u64).read_unaligned() as usize;
    }
    if flags & 0x2 != 0 {
        *arg = (src.add(CONTEXT_RAX_OFF + 8) as *const u64).read_unaligned() as usize;
    }
}

/// `GetThreadContext` of the calling thread: its registers as of this call.
///
/// # Safety
/// `out` must be writable for `CONTEXT_SIZE` bytes.
pub unsafe fn get_context_self(out: *mut u8) -> bool {
    let flags = (out.add(CONTEXT_FLAGS_OFF) as *const u32).read_unaligned();
    let mut uc: libc::ucontext_t = std::mem::zeroed();
    if getcontext(&mut uc) != 0 {
        return false;
    }
    save(out, &mut uc);
    (out.add(CONTEXT_FLAGS_OFF) as *mut u32).write_unaligned(flags & !CONTEXT_XSTATE);
    true
}

/// The `CONTEXT` of a thread that was created suspended and has not run: it starts at
/// `entry` with `arg` in `rcx`.
///
/// # Safety
/// `out` must be writable for `CONTEXT_SIZE` bytes.
pub unsafe fn initial_context(out: *mut u8, entry: usize, arg: usize) {
    let flags = (out.add(CONTEXT_FLAGS_OFF) as *const u32).read_unaligned();
    std::ptr::write_bytes(out, 0, CONTEXT_SIZE);
    (out.add(CONTEXT_FLAGS_OFF) as *mut u32).write_unaligned(flags & !CONTEXT_XSTATE);
    (out.add(CONTEXT_SEGCS_OFF) as *mut u16).write_unaligned(0x33);
    (out.add(CONTEXT_EFLAGS_OFF) as *mut u32).write_unaligned(0x200);
    (out.add(CONTEXT_MXCSR_OFF) as *mut u32).write_unaligned(0x1f80);
    (out.add(CONTEXT_RIP_OFF) as *mut u64).write_unaligned(entry as u64);
    (out.add(CONTEXT_RAX_OFF + 8) as *mut u64).write_unaligned(arg as u64);
}

unsafe extern "C" fn on_signal(_sig: i32, _info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    let p = MY_PARK.with(|c| c.get());
    if p.is_null() {
        return;
    }
    let park = &*p;
    if park.state.load(Acquire) != REQUESTED {
        return;
    }
    if IN_HOST.with(|c| c.get()) > 0 {
        // Holding a host lock: stop when the section ends.
        PENDING.with(|c| c.set(true));
        return;
    }
    let uc = uc as *mut libc::ucontext_t;
    let rip = (*uc).uc_mcontext.gregs[libc::REG_RIP as usize] as usize;
    #[cfg(test)]
    let guest_like = GUEST_LIKE.with(|c| c.get());
    #[cfg(not(test))]
    let guest_like = false;
    // A marked wait parks only in its kernel call: the region also re-takes its lock once
    // woken (`Condvar::wait`), and parking there would leave the suspender blocked on it.
    // The forced path (after `FORCE_AFTER`) parks any thread sitting in a host syscall, even
    // one made under a host lock (a write or a sleep inside a section nobody marked): if the
    // suspender then needs that lock, it deadlocks. It is the price of stopping waits nobody
    // marked; such waits should be marked with `blocking` and hold no lock.
    if !guest_like
        && in_host_code(rip)
        && !((BLOCKING.with(|c| c.get()) || park.force.load(Relaxed)) && at_syscall(rip))
    {
        // In a host function that may hold a lock of the host: the suspender asks again.
        return;
    }
    let g = &mut (*uc).uc_mcontext.gregs;
    let c = (*park.ctx.get()).0.as_mut_ptr();
    let fp = (*uc).uc_mcontext.fpregs;
    save(c, uc);
    park.state.store(PARKED, Release);
    futex(
        &park.state,
        libc::FUTEX_WAKE,
        i32::MAX as u32,
        std::ptr::null(),
    );
    while park.state.load(Acquire) == PARKED {
        futex(&park.state, libc::FUTEX_WAIT, PARKED, std::ptr::null());
    }
    // Resumed: continue from the (possibly edited) context.
    for (i, r) in GREG.iter().enumerate() {
        g[*r as usize] = (c.add(CONTEXT_RAX_OFF + 8 * i) as *const u64).read() as i64;
    }
    g[libc::REG_RIP as usize] = (c.add(CONTEXT_RIP_OFF) as *const u64).read() as i64;
    g[libc::REG_EFL as usize] = (c.add(CONTEXT_EFLAGS_OFF) as *const u32).read() as i64;
    if !fp.is_null() {
        std::ptr::copy_nonoverlapping(c.add(CONTEXT_FP_OFF), fp as *mut u8, FXSAVE_SIZE);
        (*fp).mxcsr = (c.add(CONTEXT_MXCSR_OFF) as *const u32).read();
    }
    let _ = park.state.compare_exchange(GO, RUNNING, AcqRel, Acquire);
}

fn install() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_signal as *const () as usize;
        sa.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGRTMIN() + SIGNAL_OFFSET, &sa, std::ptr::null_mut());
    });
}

/// Stops the thread `tid`, whose record is `park`; true once it is parked. The request is sent
/// again until the thread is in a place where it may stop (see the module comment).
pub fn stop(park: &Parked, tid: u32) -> bool {
    install();
    refresh_host_ranges();
    let mut cur = park.state.load(Acquire);
    loop {
        if cur == GONE {
            return false;
        }
        match park.state.compare_exchange(cur, REQUESTED, AcqRel, Acquire) {
            Ok(_) => break,
            Err(c) => cur = c,
        }
    }
    park.force.store(false, Relaxed);
    let t0 = Instant::now();
    let mut nap = Duration::from_micros(100);
    loop {
        // SAFETY: tgkill on a thread of this process.
        let r = unsafe {
            libc::syscall(
                libc::SYS_tgkill,
                libc::getpid(),
                tid as libc::c_long,
                libc::SIGRTMIN() + SIGNAL_OFFSET,
            )
        };
        if r != 0 {
            let _ = park
                .state
                .compare_exchange(REQUESTED, RUNNING, AcqRel, Acquire);
            return false;
        }
        let ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: nap.as_nanos() as _,
        };
        futex(&park.state, libc::FUTEX_WAIT, REQUESTED, &ts);
        match park.state.load(Acquire) {
            PARKED => return true,
            GONE => return false,
            _ => {}
        }
        let waited = t0.elapsed();
        if waited >= FORCE_AFTER {
            park.force.store(true, Relaxed);
        }
        if waited >= STOP_TIMEOUT {
            break;
        }
        nap = (nap * 2).min(Duration::from_millis(5));
    }
    // The thread never answered (blocked signal, exiting): withdraw, unless it just parked.
    match park
        .state
        .compare_exchange(REQUESTED, RUNNING, AcqRel, Acquire)
    {
        Ok(_) => false,
        Err(s) => s == PARKED,
    }
}

/// Lets a parked thread go on; false when it was not parked.
pub fn go(park: &Parked) -> bool {
    if park
        .state
        .compare_exchange(PARKED, GO, AcqRel, Acquire)
        .is_err()
    {
        return false;
    }
    futex(
        &park.state,
        libc::FUTEX_WAKE,
        i32::MAX as u32,
        std::ptr::null(),
    );
    true
}

/// Copies the parked thread's `CONTEXT` into `out` (`CONTEXT_SIZE` bytes), keeping the
/// caller's `ContextFlags`. False when the thread is not parked.
///
/// # Safety
/// `out` must be writable for `CONTEXT_SIZE` bytes.
pub unsafe fn get_context(park: &Parked, out: *mut u8) -> bool {
    if !park.is_parked() {
        return false;
    }
    let flags = (out.add(CONTEXT_FLAGS_OFF) as *const u32).read_unaligned();
    std::ptr::copy_nonoverlapping((*park.ctx.get()).0.as_ptr(), out, CONTEXT_SIZE);
    (out.add(CONTEXT_FLAGS_OFF) as *mut u32).write_unaligned(flags & !CONTEXT_XSTATE);
    true
}

/// Replaces the parts of the parked thread's `CONTEXT` that the `ContextFlags` of `src` name
/// (control: rip, rsp, flags, `cs`; integer; floating point). False when the thread is not
/// parked.
///
/// # Safety
/// `src` must be readable for `CONTEXT_SIZE` bytes.
pub unsafe fn set_context(park: &Parked, src: *const u8) -> bool {
    if !park.is_parked() {
        return false;
    }
    let flags = (src.add(CONTEXT_FLAGS_OFF) as *const u32).read_unaligned();
    let dst = (*park.ctx.get()).0.as_mut_ptr();
    let copy =
        |off: usize, len: usize| std::ptr::copy_nonoverlapping(src.add(off), dst.add(off), len);
    let rsp = CONTEXT_RAX_OFF + 8 * 4;
    if flags & 0x1 != 0 {
        copy(CONTEXT_SEGCS_OFF, 2);
        copy(CONTEXT_EFLAGS_OFF, 4);
        copy(rsp, 8);
        copy(CONTEXT_RIP_OFF, 8);
    }
    if flags & 0x2 != 0 {
        copy(CONTEXT_RAX_OFF, 8 * 4);
        copy(rsp + 8, 8 * 11);
    }
    if flags & 0x8 != 0 {
        copy(CONTEXT_MXCSR_OFF, 4);
        copy(CONTEXT_FP_OFF, FXSAVE_SIZE);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    fn gettid() -> u32 {
        unsafe { libc::syscall(libc::SYS_gettid) as u32 }
    }

    #[test]
    fn a_gone_thread_is_not_waited_for() {
        let p = Parked::new();
        register_current(&p);
        register_current(std::ptr::null());
        let t = Instant::now();
        assert!(!stop(&p, gettid()));
        assert!(t.elapsed() < Duration::from_secs(1));
    }

    #[test]
    #[cfg_attr(
        nativ64_tsan,
        ignore = "parks a thread via a real-time signal and ucontext; TSan interposes on signals"
    )]
    fn a_stop_inside_a_host_section_waits_for_its_end() {
        let park = Arc::new(Parked::new());
        let tid = Arc::new(AtomicUsize::new(0));
        let (p2, t2) = (park.clone(), tid.clone());
        let th = std::thread::spawn(move || {
            register_current(&*p2);
            code_is_guest();
            let s = Section::enter();
            t2.store(gettid() as usize, SeqCst);
            // Wait for the request, which must not park the thread yet.
            while p2.state.load(Acquire) != REQUESTED {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(150));
            assert!(!p2.is_parked(), "stopped inside a host section");
            drop(s);
            register_current(std::ptr::null());
        });
        while tid.load(SeqCst) == 0 {
            std::thread::yield_now();
        }
        assert!(stop(&park, tid.load(SeqCst) as u32));
        assert!(go(&park));
        th.join().unwrap();
    }

    /// An executable page outside the host: `jmp .` at +0, `ret` at +2.
    fn guest_page() -> usize {
        // SAFETY: a fresh private mapping.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        } as usize;
        unsafe {
            std::slice::from_raw_parts_mut(p as *mut u8, 3).copy_from_slice(&[0xeb, 0xfe, 0xc3])
        };
        p
    }

    /// Lets a stopped thread that spins at `page` return.
    fn release(park: &Parked, page: usize) {
        #[repr(align(16))]
        struct C([u8; CONTEXT_SIZE]);
        let mut c = C([0; CONTEXT_SIZE]);
        c.0[CONTEXT_FLAGS_OFF..CONTEXT_FLAGS_OFF + 4].copy_from_slice(&0x10_0001u32.to_le_bytes());
        unsafe {
            assert!(get_context(park, c.0.as_mut_ptr()));
            let rip = u64::from_le_bytes(
                c.0[CONTEXT_RIP_OFF..CONTEXT_RIP_OFF + 8]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(rip as usize, page, "stopped in the guest loop");
            c.0[CONTEXT_RIP_OFF..CONTEXT_RIP_OFF + 8]
                .copy_from_slice(&(page as u64 + 2).to_le_bytes());
            assert!(set_context(park, c.0.as_ptr()));
        }
        assert!(go(park));
    }

    static PLAIN: Mutex<u32> = Mutex::new(0);

    #[test]
    #[cfg_attr(
        nativ64_tsan,
        ignore = "parks a thread via a real-time signal and ucontext; TSan interposes on signals"
    )]
    fn a_thread_in_host_code_is_not_stopped_holding_any_host_lock() {
        let page = guest_page();
        let park = Arc::new(Parked::new());
        let tid = Arc::new(AtomicUsize::new(0));
        let (p2, t2) = (park.clone(), tid.clone());
        let th = std::thread::spawn(move || {
            register_current(&*p2);
            t2.store(gettid() as usize, SeqCst);
            // A host lock the suspender also needs (as the table of VirtualAlloc), no `Held`.
            for _ in 0..200 {
                let mut g = PLAIN.lock().unwrap();
                for _ in 0..200_000 {
                    *g = std::hint::black_box(*g).wrapping_add(1);
                }
            }
            let f: extern "C" fn() = unsafe { std::mem::transmute(page) };
            f();
            register_current(std::ptr::null());
        });
        while tid.load(SeqCst) == 0 {
            std::thread::yield_now();
        }
        assert!(stop(&park, tid.load(SeqCst) as u32));
        // The target is parked in guest code, so it holds nothing: the lock is free and the
        // suspender may allocate.
        assert!(PLAIN.try_lock().is_ok(), "stopped with a host lock held");
        let _v: Vec<u8> = vec![0; 1 << 16];
        release(&park, page);
        th.join().unwrap();
    }

    #[test]
    #[cfg_attr(
        nativ64_tsan,
        ignore = "parks a thread via a real-time signal and ucontext; TSan interposes on signals"
    )]
    fn a_marked_wait_is_stopped_at_once() {
        let park = Arc::new(Parked::new());
        let tid = Arc::new(AtomicUsize::new(0));
        let word = Arc::new(AtomicU32::new(0));
        let (p2, t2, w2) = (park.clone(), tid.clone(), word.clone());
        let th = std::thread::spawn(move || {
            register_current(&*p2);
            t2.store(gettid() as usize, SeqCst);
            blocking(|| {
                while w2.load(SeqCst) == 0 {
                    futex(&w2, libc::FUTEX_WAIT, 0, std::ptr::null());
                }
            });
            register_current(std::ptr::null());
        });
        while tid.load(SeqCst) == 0 {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(50));
        let t = Instant::now();
        assert!(stop(&park, tid.load(SeqCst) as u32));
        assert!(t.elapsed() < FORCE_AFTER, "{:?}", t.elapsed());
        word.store(1, SeqCst);
        futex(&word, libc::FUTEX_WAKE, 1, std::ptr::null());
        assert!(go(&park));
        th.join().unwrap();
    }

    static RETAKEN: Mutex<u32> = Mutex::new(0);

    #[test]
    #[cfg_attr(
        nativ64_tsan,
        ignore = "parks a thread via a real-time signal and ucontext; TSan interposes on signals"
    )]
    fn a_marked_wait_is_not_stopped_while_it_holds_its_lock() {
        let park = Arc::new(Parked::new());
        let tid = Arc::new(AtomicUsize::new(0));
        let word = Arc::new(AtomicU32::new(0));
        let (p2, t2, w2) = (park.clone(), tid.clone(), word.clone());
        let th = std::thread::spawn(move || {
            register_current(&*p2);
            blocking(|| {
                // As after `Condvar::wait`: the lock is held again inside the marked region.
                let mut g = RETAKEN.lock().unwrap();
                t2.store(gettid() as usize, SeqCst);
                for _ in 0..100_000_000u32 {
                    *g = std::hint::black_box(*g).wrapping_add(1);
                }
                drop(g);
                while w2.load(SeqCst) == 0 {
                    futex(&w2, libc::FUTEX_WAIT, 0, std::ptr::null());
                }
            });
            register_current(std::ptr::null());
        });
        while tid.load(SeqCst) == 0 {
            std::thread::yield_now();
        }
        assert!(stop(&park, tid.load(SeqCst) as u32));
        assert!(RETAKEN.try_lock().is_ok(), "stopped with its lock held");
        word.store(1, SeqCst);
        futex(&word, libc::FUTEX_WAKE, 1, std::ptr::null());
        assert!(go(&park));
        th.join().unwrap();
    }

    #[test]
    #[cfg_attr(
        nativ64_tsan,
        ignore = "parks a thread via a real-time signal and ucontext; TSan interposes on signals"
    )]
    fn an_unmarked_wait_is_stopped_after_a_delay() {
        let park = Arc::new(Parked::new());
        let tid = Arc::new(AtomicUsize::new(0));
        let (p2, t2) = (park.clone(), tid.clone());
        let th = std::thread::spawn(move || {
            register_current(&*p2);
            t2.store(gettid() as usize, SeqCst);
            std::thread::sleep(Duration::from_millis(1500));
            register_current(std::ptr::null());
        });
        while tid.load(SeqCst) == 0 {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(50));
        assert!(stop(&park, tid.load(SeqCst) as u32));
        assert!(go(&park));
        th.join().unwrap();
    }
}
