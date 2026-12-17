//! Out-of-process compile helper: a compute module above a word threshold is compiled by a
//! child process on its own `VkDevice`; the child returns its `VkPipelineCache` blob and the
//! parent re-creates the pipeline from the blob (a driver cache hit: no JIT, no host memory
//! growth in the parent — the premise proven by the pcexp experiment). Any helper failure
//! falls back to the in-process compile.
//!
//! Enabled by default on NVIDIA (`NATIV64_COMPILE_HELPER=0` disables it, `=1` forces it on
//! any vendor). The threshold is `NATIV64_COMPILE_HELPER_WORDS` (default 131072 words).
//!
//! The child is the `nativ64-compile-helper` binary next to the current executable (or
//! `NATIV64_COMPILE_HELPER_BIN`), or the current executable itself with
//! `--nativ64-compile-helper` (how `nativ64-run` serves it). Protocol on stdin/stdout:
//! request = magic, version, vendor, required subgroup size, full-subgroups flag, word
//! count, static sampler count, then the static samplers of set 1 (17 bytes each, so that the
//! child builds the parent's pipeline layout) and the SPIR-V words (u32 LE); response = magic, status (0 ok), blob
//! length (u64), then the cache blob.
//!
//! A child dies with its parent, is preferred by the OOM killer and is killed after
//! `NATIV64_COMPILE_HELPER_TIMEOUT_S` (default 1800), or when the memory limit of the cgroup is
//! about to be reached (the child with the largest peak only). One killed for memory while other
//! children ran is tried once more alone; one killed that way is not compiled in process: the
//! parent would pay the memory or the time that the child could not.

use crate::shader::resource::SamplerDesc;
use ash::vk;
use std::io::{Read, Write};
use std::os::fd::FromRawFd;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const MAGIC: u32 = 0x4834_4E43; // "CNH4"
const VERSION: u32 = 2;
const SAMPLER_BYTES: usize = 17;
/// The parent's pid, for a child to tell that its parent is already gone.
const PARENT_ENV: &str = "NATIV64_COMPILE_HELPER_PARENT";

/// One compile request: the module and the stage flags the parent would use.
pub struct Request {
    /// Preferred physical device vendor (0: any).
    pub vendor: u32,
    pub required: u32,
    pub full: bool,
    /// The static samplers of the layout's set 1 (empty: the layout has set 0 only).
    pub samplers: Vec<SamplerDesc>,
    pub words: Vec<u32>,
}

fn encode_sampler(d: &SamplerDesc, b: &mut Vec<u8>) {
    b.extend_from_slice(&d.address);
    b.extend_from_slice(&[
        d.mag_filter,
        d.min_filter,
        d.mip_filter,
        d.aniso_log2,
        d.compare,
        d.reduction,
        d.border,
        u8::from(d.depth),
    ]);
    b.extend_from_slice(&d.lod_bias.to_le_bytes());
    b.extend_from_slice(&d.min_lod.to_le_bytes());
    b.extend_from_slice(&d.max_lod.to_le_bytes());
}

fn decode_sampler(b: &[u8]) -> SamplerDesc {
    SamplerDesc {
        address: [b[0], b[1], b[2]],
        mag_filter: b[3],
        min_filter: b[4],
        mip_filter: b[5],
        aniso_log2: b[6],
        compare: b[7],
        reduction: b[8],
        border: b[9],
        depth: b[10] != 0,
        lod_bias: i16::from_le_bytes([b[11], b[12]]),
        min_lod: u16::from_le_bytes([b[13], b[14]]),
        max_lod: u16::from_le_bytes([b[15], b[16]]),
    }
}

pub fn encode_request(r: &Request) -> Vec<u8> {
    let mut b = Vec::with_capacity(24 + r.words.len() * 4);
    let mut w32 = |v: u32| b.extend_from_slice(&v.to_le_bytes());
    w32(MAGIC);
    w32(VERSION);
    w32(r.vendor);
    w32(r.required);
    w32(r.full as u32);
    w32(r.words.len() as u32);
    w32(r.samplers.len() as u32);
    for s in &r.samplers {
        encode_sampler(s, &mut b);
    }
    for w in &r.words {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b
}

pub fn decode_request(b: &[u8]) -> Result<Request, String> {
    let r32 = |at: usize| -> Result<u32, String> {
        b.get(at..at + 4)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            .ok_or_else(|| "short request".to_string())
    };
    if r32(0)? != MAGIC {
        return Err("bad magic".into());
    }
    if r32(4)? != VERSION {
        return Err("bad version".into());
    }
    let vendor = r32(8)?;
    let required = r32(12)?;
    let full = r32(16)? != 0;
    let n = r32(20)? as usize;
    let ns = r32(24)? as usize;
    let rest = b.get(28..).ok_or_else(|| "short samplers".to_string())?;
    if rest.len() / SAMPLER_BYTES < ns {
        return Err("short samplers".into());
    }
    let (sampler_bytes, body) = rest.split_at(ns * SAMPLER_BYTES);
    let samplers = sampler_bytes
        .as_chunks::<SAMPLER_BYTES>()
        .0
        .iter()
        .map(|c| decode_sampler(c))
        .collect();
    if body.len() / 4 < n {
        return Err("short words".into());
    }
    let words = body[..n * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    Ok(Request {
        vendor,
        required,
        full,
        samplers,
        words,
    })
}

fn encode_response(status: u32, blob: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(16 + blob.len());
    b.extend_from_slice(&MAGIC.to_le_bytes());
    b.extend_from_slice(&status.to_le_bytes());
    b.extend_from_slice(&(blob.len() as u64).to_le_bytes());
    b.extend_from_slice(blob);
    b
}

fn decode_response(b: &[u8]) -> Result<Vec<u8>, String> {
    let r32 = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    if b.len() < 16 || r32(0) != MAGIC {
        return Err("bad response header".into());
    }
    if r32(4) != 0 {
        return Err(format!("helper status {}", r32(4)));
    }
    let n = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
    if b.len() - 16 < n {
        return Err("short blob".into());
    }
    Ok(b[16..16 + n].to_vec())
}

/// Set by a binary whose `main` serves `--nativ64-compile-helper`.
static SERVES_ITSELF: AtomicBool = AtomicBool::new(false);

/// The running executable serves `--nativ64-compile-helper`: it is then its own helper,
/// preferred to a sibling binary that may be left over from an older build.
pub fn serve_from_current_exe() {
    SERVES_ITSELF.store(true, Ordering::Relaxed);
}

/// The `nativ64-compile-helper` binary next to the current executable (walking up a few
/// directories: test binaries live under `target/debug/build/<pkg>/<hash>/`).
pub fn helper_bin_path() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let mut dir = exe.parent()?;
    for _ in 0..6 {
        let c = dir.join("nativ64-compile-helper");
        if c.is_file() {
            return Some(c);
        }
        dir = dir.parent()?;
    }
    None
}

/// The child's command: `NATIV64_COMPILE_HELPER_BIN`, the running executable when it
/// serves the helper, or the sibling binary.
fn command() -> Option<Command> {
    if let Some(p) = std::env::var_os("NATIV64_COMPILE_HELPER_BIN") {
        let p = PathBuf::from(p);
        return p.is_file().then(|| Command::new(p));
    }
    if SERVES_ITSELF.load(Ordering::Relaxed) {
        // the image that runs, even if the file was rebuilt or removed since
        let mut c = Command::new("/proc/self/exe");
        c.arg("--nativ64-compile-helper");
        return Some(c);
    }
    helper_bin_path().map(Command::new)
}

fn timeout() -> Duration {
    Duration::from_secs(
        std::env::var("NATIV64_COMPILE_HELPER_TIMEOUT_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1800),
    )
}

/// Why a child gave no blob.
#[derive(Debug)]
pub enum ChildError {
    /// It could not run or refused the module: the in-process compile may still work.
    Failed(String),
    /// Killed by the OOM killer or at the time limit: the in-process compile would take the
    /// parent down with it.
    Killed(String),
}

/// Waits for `pid` to end without reaping it.
fn wait_exit(pid: libc::pid_t) {
    loop {
        // SAFETY: a plain wait on our own child; `info` is written by the kernel.
        let r = unsafe {
            let mut info: libc::siginfo_t = std::mem::zeroed();
            libc::waitid(
                libc::P_PID,
                pid as libc::id_t,
                &mut info,
                libc::WEXITED | libc::WNOWAIT,
            )
        };
        if r == 0 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            return;
        }
    }
}

/// The peak the child wrote after its blob (KiB; 0: none). A child that answers may end
/// before the parent's first sample.
fn reported_peak_kib(out: &[u8]) -> i64 {
    let Some(n) = out.get(8..16) else { return 0 };
    let n = u64::from_le_bytes(n.try_into().unwrap()) as usize;
    n.checked_add(16)
        .and_then(|at| out.get(at..at.checked_add(8)?))
        .map_or(0, |p| i64::from_le_bytes(p.try_into().unwrap()))
}

/// How often a running child's memory peak is read.
const PEAK_PERIOD: Duration = Duration::from_millis(100);

/// The peak resident size (KiB) of `pid`'s own address space (`VmHWM`; 0: gone or unknown).
/// Not `wait4`'s `ru_maxrss`: a spawned child borrows the parent's memory until its `exec`,
/// and the kernel then counts the parent's peak as the child's.
fn peak_rss_kib(pid: libc::pid_t) -> i64 {
    std::fs::read_to_string(format!("/proc/{pid}/status"))
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("VmHWM:"))
                .and_then(|v| v.split_whitespace().next()?.parse().ok())
        })
        .unwrap_or(0)
}

/// What the cgroup must keep free of a helper child: below it the child is killed before the
/// kernel's OOM killer acts, which may take the parent too and only comes once swap is full.
const CGROUP_MARGIN: u64 = 768 << 20;

/// The memory files of the cgroup whose limit holds the game.
struct Cgroup {
    dir: PathBuf,
    /// `memory.max` plus the swap it may use.
    limit: u64,
}

impl Cgroup {
    /// `None` (said once) when no cgroup up to the root has a memory limit.
    fn current() -> Option<Cgroup> {
        let found = std::fs::read_to_string("/proc/self/cgroup")
            .ok()
            .and_then(|own| {
                let path = own.lines().find_map(|l| l.strip_prefix("0::/"))?;
                Cgroup::nearest(std::path::Path::new("/sys/fs/cgroup"), path, host_swap())
            });
        if found.is_none() {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                eprintln!(
                    "nativ64-gpu: no cgroup memory limit: helper children are not killed before \
                     the kernel's OOM killer"
                );
            });
        }
        found
    }

    /// The nearest of `root/path` and its ancestors with a numeric `memory.max`. A
    /// `memory.swap.max` of "max" sets no swap limit: the host's swap is then the bound.
    fn nearest(root: &std::path::Path, path: &str, host_swap: u64) -> Option<Cgroup> {
        let mut dir = root.join(path);
        while dir.starts_with(root) {
            if let Some(ram) = read_u64(&dir, "memory.max") {
                let swap =
                    read_u64(&dir, "memory.swap.max").map_or(host_swap, |s| s.min(host_swap));
                return Some(Cgroup {
                    limit: ram.saturating_add(swap),
                    dir,
                });
            }
            if !dir.pop() {
                break;
            }
        }
        None
    }

    /// Whether what cannot be reclaimed (all but the files' page cache) has reached the limit
    /// less the margin.
    fn full(&self) -> bool {
        let (Some(ram), Some(stat)) = (
            read_u64(&self.dir, "memory.current"),
            std::fs::read_to_string(self.dir.join("memory.stat")).ok(),
        ) else {
            return false;
        };
        let swap = read_u64(&self.dir, "memory.swap.current").unwrap_or(0);
        over_budget(ram, swap, &stat, self.limit)
    }
}

/// The host's swap in bytes (`SwapTotal`).
fn host_swap() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("SwapTotal:"))?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
        .map_or(0, |kib| kib << 10)
}

fn read_u64(dir: &std::path::Path, file: &str) -> Option<u64> {
    std::fs::read_to_string(dir.join(file))
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// `stat` is `memory.stat`: its `file` counts shared memory, which only swap can take.
fn over_budget(ram: u64, swap: u64, stat: &str, limit: u64) -> bool {
    let field = |name: &str| {
        stat.lines()
            .find_map(|l| l.strip_prefix(name)?.strip_prefix(' ')?.parse::<u64>().ok())
            .unwrap_or(0)
    };
    let reclaimable = field("file").saturating_sub(field("shmem"));
    ram.saturating_sub(reclaimable).saturating_add(swap) > limit.saturating_sub(CGROUP_MARGIN)
}

/// A running child, as the other children's watchdogs see it.
struct Live {
    pid: libc::pid_t,
    peak_kib: i64,
    /// Killed, its memory not yet returned.
    doomed: bool,
    /// Another child ran at some point of its life.
    company: bool,
}

/// Every watchdog reads the same cgroup: the registry makes one child answer for it.
static LIVE: Mutex<Vec<Live>> = Mutex::new(Vec::new());

fn live() -> std::sync::MutexGuard<'static, Vec<Live>> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

fn enlist(all: &mut Vec<Live>, pid: libc::pid_t) {
    let company = !all.is_empty();
    all.iter_mut().for_each(|c| c.company = true);
    all.push(Live {
        pid,
        peak_kib: 0,
        doomed: false,
        company,
    });
}

/// Whether `pid` is the child to kill for a full cgroup: the one with the largest peak, and
/// none while a killed child is still ending.
fn pick_victim(all: &mut [Live], pid: libc::pid_t) -> bool {
    if all.iter().any(|c| c.doomed) {
        return false;
    }
    match all.iter_mut().max_by_key(|c| c.peak_kib) {
        Some(c) if c.pid == pid => {
            c.doomed = true;
            true
        }
        _ => false,
    }
}

/// What a supervised child left.
struct Ended {
    out: Vec<u8>,
    status: libc::c_int,
    /// Sampled peak resident size (KiB).
    peak_kib: i64,
    /// Killed here: at the time limit, or for the cgroup's memory.
    late: bool,
    full: bool,
    /// Another child ran while it did.
    company: bool,
}

impl Ended {
    /// Killed for memory (here or by the kernel) with other children running: alone it may fit.
    fn retry_alone(&self) -> bool {
        self.company
            && !self.late
            && libc::WIFSIGNALED(self.status)
            && libc::WTERMSIG(self.status) == libc::SIGKILL
    }
}

/// Sends the request and reads the whole answer, killing the child at `limit` or when the
/// cgroup is full, then reaps it.
fn supervise(
    mut ch: std::process::Child,
    req: &[u8],
    limit: Duration,
) -> Result<Ended, ChildError> {
    let pid = ch.id() as libc::pid_t;
    let (done, timer) = channel::<()>();
    enlist(&mut live(), pid);
    let watchdog = std::thread::Builder::new()
        .name("n64-helper-watch".into())
        .spawn(move || {
            let start = Instant::now();
            let cgroup = Cgroup::current();
            let mut full = false;
            let mut peak = 0;
            let mut late = false;
            while matches!(
                timer.recv_timeout(PEAK_PERIOD),
                Err(RecvTimeoutError::Timeout)
            ) {
                peak = peak.max(peak_rss_kib(pid));
                late |= start.elapsed() >= limit;
                let over = cgroup.as_ref().is_some_and(Cgroup::full);
                let victim = {
                    let mut all = live();
                    if let Some(c) = all.iter_mut().find(|c| c.pid == pid) {
                        c.peak_kib = peak;
                        c.doomed |= late;
                    }
                    over && pick_victim(&mut all, pid)
                };
                full |= victim;
                if late || full {
                    // SAFETY: our child, not reaped before this thread is joined.
                    unsafe { libc::kill(pid, libc::SIGKILL) };
                }
            }
            (late, full, peak)
        });
    if watchdog.is_err() {
        let _ = ch.kill();
    }
    if let Some(mut stdin) = ch.stdin.take() {
        // a child that died early is reported by its status
        let _ = stdin.write_all(req);
    } // stdin closed: end of request
    let mut out = Vec::new();
    if let Some(mut stdout) = ch.stdout.take() {
        if stdout.read_to_end(&mut out).is_err() {
            let _ = ch.kill();
        }
    }
    wait_exit(pid);
    drop(done);
    let (late, full, peak_kib) = watchdog
        .ok()
        .and_then(|w| w.join().ok())
        .unwrap_or((false, false, 0));
    // ended: its memory is back, another child may be picked
    let company = {
        let mut all = live();
        let company = all.iter().any(|c| c.pid == pid && c.company);
        all.retain(|c| c.pid != pid);
        company
    };
    let mut status: libc::c_int = 0;
    loop {
        // SAFETY: a plain out-parameter of our own child.
        if unsafe { libc::waitpid(pid, &mut status, 0) } == pid {
            return Ok(Ended {
                out,
                status,
                peak_kib,
                late,
                full,
                company,
            });
        }
        let e = std::io::Error::last_os_error();
        if e.kind() != std::io::ErrorKind::Interrupted {
            return Err(ChildError::Failed(format!("waitpid: {e}")));
        }
    }
}

/// How many helper children may run at once (`NATIV64_HELPER_CHILDREN`, default 1): a
/// child's peak RSS measured on nativbox is ~8.7 GB (a 250k-word module's NVVM compile), and
/// the run's memory cap (10G) counts the children too — three at once OOM-killed the run,
/// so under that cap only one child fits next to the parent (~3.3 GB anon).
struct ChildSlots {
    total: usize,
    /// Free slots, and the retries waiting for all of them.
    state: Mutex<(usize, usize)>,
    wake: std::sync::Condvar,
}

impl ChildSlots {
    fn new(total: usize) -> ChildSlots {
        ChildSlots {
            total,
            state: Mutex::new((total, 0)),
            wake: std::sync::Condvar::new(),
        }
    }

    fn shared() -> &'static ChildSlots {
        static S: std::sync::OnceLock<ChildSlots> = std::sync::OnceLock::new();
        S.get_or_init(|| {
            let limit = std::env::var("NATIV64_HELPER_CHILDREN")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(1)
                .max(1);
            ChildSlots::new(limit)
        })
    }

    /// One slot, or with `alone` all of them (and no new child starts while one waits so).
    fn take(&self, alone: bool) -> ChildSlot<'_> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let n = if alone { self.total } else { 1 };
        g.1 += usize::from(alone);
        while g.0 < n || (!alone && g.1 > 0) {
            g = self.wake.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        g.1 -= usize::from(alone);
        g.0 -= n;
        ChildSlot(self, n)
    }
}

struct ChildSlot<'a>(&'a ChildSlots, usize);

impl Drop for ChildSlot<'_> {
    fn drop(&mut self) {
        let mut g = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        g.0 += self.1;
        self.0.wake.notify_all();
    }
}

/// Runs a child in a slot; one killed for memory in company is run once more alone.
fn run_child(
    slots: &ChildSlots,
    mut attempt: impl FnMut() -> Result<Ended, ChildError>,
) -> Result<Ended, ChildError> {
    let first = {
        let _slot = slots.take(false);
        attempt()?
    };
    if !first.retry_alone() {
        return Ok(first);
    }
    eprintln!(
        "nativ64-gpu: helper killed for memory beside other children (peak RSS {} MiB), retrying alone",
        first.peak_kib >> 10
    );
    let _slot = slots.take(true);
    attempt()
}

/// Compiles `words` in a child process and returns its pipeline cache blob with the child's
/// peak resident memory (KiB, sampled `VmHWM`): the child's compiler memory dies
/// with it, and the peak tells how many children the box can run at once.
pub fn compile_blob(
    vendor: u32,
    words: &[u32],
    required: u32,
    full: bool,
    samplers: &[SamplerDesc],
) -> Result<(Vec<u8>, i64), ChildError> {
    let req = encode_request(&Request {
        vendor,
        required,
        full,
        samplers: samplers.to_vec(),
        words: words.to_vec(),
    });
    if let Some(dir) = std::env::var_os("NATIV64_DUMP_MODULES") {
        let name = format!("{}-{}.req", words.len(), req.len());
        if let Err(e) = std::fs::write(PathBuf::from(dir).join(name), &req) {
            eprintln!("nativ64-gpu: NATIV64_DUMP_MODULES: {e}");
        }
    }
    let debug = std::env::var_os("NATIV64_COMPILE_HELPER_DEBUG").is_some();
    let attempt = || {
        let mut cmd = command().ok_or_else(|| ChildError::Failed("no helper binary".into()))?;
        let ch = cmd
            .env(PARENT_ENV, std::process::id().to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(if debug {
                Stdio::inherit()
            } else {
                Stdio::null()
            })
            .spawn()
            .map_err(|e| ChildError::Failed(format!("spawn: {e}")))?;
        supervise(ch, &req, timeout())
    };
    let Ended {
        out,
        status: st,
        peak_kib,
        late,
        full,
        ..
    } = run_child(ChildSlots::shared(), attempt)?;
    if debug {
        eprintln!(
            "nativ64-compile-helper: child status {st}, {} bytes out, peak RSS {} MiB",
            out.len(),
            peak_kib >> 10
        );
    }
    if libc::WIFSIGNALED(st) && libc::WTERMSIG(st) == libc::SIGKILL {
        return Err(ChildError::Killed(if late {
            "helper killed at its time limit".into()
        } else if full {
            format!(
                "helper killed: the module does not fit in the memory limit, peak RSS {} MiB",
                peak_kib >> 10
            )
        } else {
            format!(
                "helper killed (out of memory?), peak RSS {} MiB",
                peak_kib >> 10
            )
        }));
    }
    if !(libc::WIFEXITED(st) && libc::WEXITSTATUS(st) == 0) {
        return Err(ChildError::Failed(format!("helper wait status {st}")));
    }
    let peak_kib = peak_kib.max(reported_peak_kib(&out));
    decode_response(&out)
        .map(|b| (b, peak_kib))
        .map_err(ChildError::Failed)
}

/// Whether the device has `pipelineCreationCacheControl`: without it a cache hit cannot be
/// told from a compile.
static CACHE_CONTROL: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_cache_control(on: bool) {
    CACHE_CONTROL.store(on, Ordering::Relaxed);
}

/// `vkMergePipelineCaches` wants its destination externally synchronised.
static MERGE: Mutex<()> = Mutex::new(());

/// The compute pipeline of a request in the parent: its device, cache, layout and stage.
pub struct Stage<'a> {
    pub device: &'a ash::Device,
    /// The persistent cache (null: the device has none).
    pub cache: vk::PipelineCache,
    pub layout: vk::PipelineLayout,
    pub words: &'a [u32],
    pub required: u32,
    pub full: bool,
}

impl Stage<'_> {
    fn create(
        &self,
        cache: vk::PipelineCache,
        flags: vk::PipelineCreateFlags,
    ) -> Result<vk::Pipeline, vk::Result> {
        // SAFETY: the device, cache and layout are the caller's live ones; the module is
        // destroyed before returning.
        unsafe {
            let module = self.device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(self.words),
                None,
            )?;
            let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(self.required);
            let mut stage_info = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            if self.full {
                stage_info =
                    stage_info.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
            if self.required != 0 {
                stage_info = stage_info.push_next(&mut size);
            }
            let info = vk::ComputePipelineCreateInfo::default()
                .flags(flags)
                .stage(stage_info)
                .layout(self.layout);
            let made = self.device.create_compute_pipelines(cache, &[info], None);
            self.device.destroy_shader_module(module, None);
            made.map(|p| p[0]).map_err(|(_, e)| e)
        }
    }

    /// The pipeline if `cache` holds it: never compiles (`None` on a miss, or when a miss
    /// cannot be told from a hit).
    fn hit(&self, cache: vk::PipelineCache) -> Option<vk::Pipeline> {
        if cache == vk::PipelineCache::null() || !CACHE_CONTROL.load(Ordering::Relaxed) {
            return None;
        }
        self.create(
            cache,
            vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
        )
        .ok()
    }

    /// The pipeline if the persistent cache holds it, without compiling.
    pub fn cached(&self) -> Option<vk::Pipeline> {
        self.hit(self.cache)
    }

    /// Re-creates the pipeline from the child's cache blob. The blob is first merged into the
    /// persistent cache, so that it reaches the cache file and a later run finds the pipeline
    /// there. The flag tells whether the creation was a verified cache hit; otherwise the
    /// driver may have compiled it here.
    pub fn from_blob(&self, blob: &[u8]) -> Result<(vk::Pipeline, bool), String> {
        // SAFETY: a live device; the cache made here is destroyed below.
        let child_cache = unsafe {
            self.device.create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(blob),
                None,
            )
        }
        .map_err(|e| format!("vkCreatePipelineCache: {e}"))?;
        let mut cache = child_cache;
        let mut merged = Ok(());
        if self.cache != vk::PipelineCache::null() {
            let _one = MERGE.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: two caches of this device.
            merged = unsafe {
                self.device
                    .merge_pipeline_caches(self.cache, &[child_cache])
            };
            cache = self.cache;
        }
        let made = match merged {
            Err(e) => Err(format!("vkMergePipelineCaches: {e}")),
            Ok(()) => match self.hit(cache) {
                Some(p) => Ok((p, true)),
                None => self
                    .create(cache, vk::PipelineCreateFlags::empty())
                    .map(|p| (p, false))
                    .map_err(|e| format!("vkCreateComputePipelines: {e}")),
            },
        };
        // SAFETY: made above, no longer used.
        unsafe { self.device.destroy_pipeline_cache(child_cache, None) };
        made
    }
}

/// The child's entry point: read one request from stdin, compile it, write the cache blob.
/// The device is opened exactly like the parent's (`Gpu::open`): same extensions and
/// features, so the module compiles the same way (a bare device segfaults RADV).
pub fn main() -> i32 {
    // die with the parent (an orphan would keep its memory and the run's lock), and be the
    // OOM killer's first choice
    // SAFETY: the calling process's own death signal.
    unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) };
    if let Some(parent) = std::env::var(PARENT_ENV)
        .ok()
        .and_then(|v| v.parse::<libc::pid_t>().ok())
    {
        // SAFETY: a plain query. The parent may have left before the signal was set.
        if unsafe { libc::getppid() } != parent {
            return 2;
        }
    }
    let _ = std::fs::write("/proc/self/oom_score_adj", "1000");
    // the answer goes to a private copy of stdout: what drivers and layers print there must
    // not end up in it
    // SAFETY: dup and dup2 on the standard descriptors; the copy is owned by `out`.
    let mut out = unsafe {
        let fd = libc::dup(1);
        if fd < 0 || libc::dup2(2, 1) < 0 {
            return 2;
        }
        std::fs::File::from_raw_fd(fd)
    };
    let mut req = Vec::new();
    if std::io::stdin().read_to_end(&mut req).is_err() {
        return 2;
    }
    let r = match decode_request(&req) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("nativ64-compile-helper: bad request: {e}");
            return 2;
        }
    };
    let fail = |code: i32, why: &str| -> i32 {
        eprintln!("nativ64-compile-helper: {why}");
        code
    };
    let gpu = match crate::backend::vk::Gpu::open() {
        Ok(g) => g,
        Err(e) => return fail(3, &e.to_string()),
    };
    let dev = gpu.device().clone();
    let blob = unsafe {
        let cache = match dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) {
            Ok(c) => c,
            Err(_) => return fail(4, "vk create"),
        };
        let module = match dev
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&r.words), None)
        {
            Ok(m) => m,
            Err(_) => return fail(4, "vk create"),
        };
        // the parent's layout (set 0, the static samplers' set 1, push bytes): a module that
        // declares descriptors crashes RADV when made with an empty layout, and another
        // layout than the parent's is another cache key
        let mut bindless = match crate::backend::vk::bindless::Bindless::new(&gpu) {
            Ok(b) => b,
            Err(_) => return fail(4, "bindless layout"),
        };
        let mut sampler_cache = crate::backend::vk::sampler::SamplerCache::new(&gpu);
        let layout = match bindless.layouts(&r.samplers, &mut sampler_cache) {
            Ok(l) => l.layout,
            Err(e) => return fail(4, &e),
        };
        let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(r.required);
        let mut stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        if r.full {
            stage_info =
                stage_info.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }
        if r.required != 0 {
            stage_info = stage_info.push_next(&mut size);
        }
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(layout);
        let made = dev.create_compute_pipelines(cache, &[info], None);
        drop(bindless); // owns the layout
        dev.destroy_shader_module(module, None);
        match made {
            Ok(p) => {
                dev.destroy_pipeline(p[0], None);
                let mut n = 0usize;
                let _ = (dev.fp_v1_0().get_pipeline_cache_data)(
                    dev.handle(),
                    cache,
                    &mut n,
                    std::ptr::null_mut(),
                );
                let mut data = vec![0u8; n];
                let _ = (dev.fp_v1_0().get_pipeline_cache_data)(
                    dev.handle(),
                    cache,
                    &mut n,
                    data.as_mut_ptr() as *mut _,
                );
                data.truncate(n);
                dev.destroy_pipeline_cache(cache, None);
                data
            }
            Err(_) => return fail(5, "vkCreateComputePipelines"),
        }
    };
    let mut answer = encode_response(0, &blob);
    // the pid of this process: `peak_rss_kib` reads its own peak
    answer.extend_from_slice(&peak_rss_kib(std::process::id() as libc::pid_t).to_le_bytes());
    if out.write_all(&answer).is_err() {
        return 6;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_request_survives_a_round_trip() {
        let r = Request {
            vendor: 0x10DE,
            required: 64,
            full: true,
            samplers: vec![SamplerDesc {
                address: [1, 2, 6],
                mag_filter: 1,
                min_filter: 3,
                mip_filter: 2,
                aniso_log2: 4,
                compare: 5,
                reduction: 1,
                lod_bias: -300,
                min_lod: 7,
                max_lod: 4095,
                border: 2,
                depth: true,
            }],
            words: vec![0x0723_0203, 42, u32::MAX],
        };
        let back = decode_request(&encode_request(&r)).unwrap();
        assert_eq!(back.vendor, 0x10DE);
        assert_eq!(back.required, 64);
        assert!(back.full);
        assert_eq!(back.words, r.words);
        assert_eq!(back.samplers, r.samplers);
    }

    #[test]
    fn a_bad_request_is_refused() {
        assert!(decode_request(&[]).is_err());
        assert!(decode_request(
            &encode_request(&Request {
                vendor: 0,
                required: 0,
                full: false,
                samplers: Vec::new(),
                words: vec![1],
            })[..20]
        )
        .is_err());
    }

    #[test]
    fn the_response_survives_a_round_trip() {
        let blob = vec![9u8; 1384];
        let back = decode_response(&encode_response(0, &blob)).unwrap();
        assert_eq!(back, blob);
        assert!(decode_response(&encode_response(7, &[])).is_err());
        assert!(decode_response(&[]).is_err());
        let mut with_peak = encode_response(0, &blob);
        with_peak.extend_from_slice(&1234i64.to_le_bytes());
        assert_eq!(reported_peak_kib(&with_peak), 1234);
        assert_eq!(reported_peak_kib(&encode_response(0, &blob)), 0);
    }

    fn sh(script: &str) -> std::process::Child {
        Command::new("sh")
            .args(["-c", script])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("sh")
    }

    #[test]
    fn a_child_past_its_time_limit_is_killed_and_reaped() {
        let Ended {
            status: st, late, ..
        } = supervise(
            sh("exec sleep 30"),
            &vec![0u8; 1 << 20],
            Duration::from_millis(200),
        )
        .unwrap();
        assert!(late);
        assert!(libc::WIFSIGNALED(st) && libc::WTERMSIG(st) == libc::SIGKILL);
    }

    #[test]
    fn a_child_that_ends_in_time_is_not_late() {
        let Ended {
            out,
            status: st,
            late,
            ..
        } = supervise(sh("cat"), b"abc", Duration::from_secs(30)).unwrap();
        assert!(!late);
        assert_eq!(out, b"abc");
        assert!(libc::WIFEXITED(st) && libc::WEXITSTATUS(st) == 0);
    }

    #[test]
    fn only_what_cannot_be_reclaimed_fills_the_cgroup() {
        const G: u64 = 1 << 30;
        let stat = format!("anon {}\nfile {}\nshmem {}\n", 6 * G, 3 * G, G);
        // 10 GiB of RAM of which 2 are clean files, 4 of swap: 12 of 16
        assert!(!over_budget(10 * G, 4 * G, &stat, 16 * G));
        assert!(over_budget(10 * G, 8 * G, &stat, 16 * G));
    }

    #[test]
    fn only_the_largest_child_answers_for_a_full_cgroup() {
        let mut all = Vec::new();
        enlist(&mut all, 1);
        enlist(&mut all, 2);
        assert!(all.iter().all(|c| c.company));
        all[0].peak_kib = 10;
        all[1].peak_kib = 20;
        assert!(!pick_victim(&mut all, 1));
        assert!(pick_victim(&mut all, 2));
        // until it has ended, nobody else is killed
        assert!(!pick_victim(&mut all, 1));
        all.retain(|c| c.pid != 2);
        assert!(pick_victim(&mut all, 1));
    }

    fn killed(company: bool, late: bool) -> Ended {
        Ended {
            out: Vec::new(),
            status: libc::SIGKILL,
            peak_kib: 0,
            late,
            full: !late,
            company,
        }
    }

    #[test]
    fn a_child_killed_in_company_is_run_once_more() {
        let slots = ChildSlots::new(2);
        for (company, late, runs) in [(true, false, 2), (false, false, 1), (true, true, 1)] {
            let mut n = 0;
            run_child(&slots, || {
                n += 1;
                Ok(killed(company, late))
            })
            .unwrap();
            assert_eq!(n, runs, "company {company} late {late}");
        }
    }

    #[test]
    fn a_retry_waits_for_every_slot() {
        let slots = ChildSlots::new(2);
        let one = slots.take(false);
        let (got, alone) = channel();
        std::thread::scope(|s| {
            s.spawn(|| {
                let _all = slots.take(true);
                got.send(()).unwrap();
            });
            assert!(alone.recv_timeout(Duration::from_millis(100)).is_err());
            drop(one);
            alone.recv_timeout(Duration::from_secs(10)).unwrap();
        });
    }

    #[test]
    fn the_limit_is_found_up_the_tree() {
        let root = std::env::temp_dir().join(format!("nativ64-cgroup-{}", std::process::id()));
        let leaf = root.join("a/b");
        std::fs::create_dir_all(&leaf).unwrap();
        let set = |dir: &std::path::Path, f: &str, v: &str| std::fs::write(dir.join(f), v).unwrap();
        set(&leaf, "memory.max", "max\n");
        assert!(Cgroup::nearest(&root, "a/b", 50).is_none());
        set(&root.join("a"), "memory.max", "1000\n");
        set(&root.join("a"), "memory.swap.max", "max\n");
        let c = Cgroup::nearest(&root, "a/b", 50).unwrap();
        assert_eq!((c.dir, c.limit), (root.join("a"), 1050));
        set(&root.join("a"), "memory.swap.max", "20\n");
        assert_eq!(Cgroup::nearest(&root, "a/b", 50).unwrap().limit, 1020);
        std::fs::remove_dir_all(root).unwrap();
    }
}
