//! Optional timing of the replay (`NATIV64_PROFILE=1`): the time spent in each phase of the
//! submissions and a few counters, printed to stderr every 60 presented frames, then reset.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::Instant;

#[derive(Clone, Copy)]
pub(super) enum Phase {
    /// The texture sync passes of the submissions (everything below is part of it).
    Sync,
    /// Write-watch registration and scans.
    Watch,
    /// Hashing of texture memory.
    Hash,
    /// Detiling and staging of the uploads.
    Upload,
    /// Recording and executing the lists (the wait for the GPU included).
    Record,
    /// Frame dumps (PNG).
    Dump,
    /// Making the images of the textures.
    Image,
    /// Writing the descriptors.
    Descr,
    /// The recording of the sync passes (the rest of `Sync` is the submission and its wait).
    SyncRec,
    /// `host_upload` and `placed_upload` as a whole.
    HostUp,
    PlacedUp,
    /// `GpuMemory::sync` and the view invalidation before a submission.
    Begin,
    /// The view table update (records written, memory imported for them).
    Views,
    /// `import_host` calls.
    Import,
    /// The commands of the lists, recorded (the submission and its wait excluded).
    Cmds,
    /// The compute dispatches among them.
    Disp,
    Mesh,
}

#[derive(Clone, Copy)]
pub(super) enum Count {
    /// Textures looked at by the sync, and those the watch let skip.
    Looked,
    Skipped,
    /// Scans that could not tell (taken as written), and scan system calls.
    ScanNone,
    ScanCalls,
    /// Times the write log was dropped, and its largest length.
    LogDrops,
    LogMax,
    /// Bytes hashed, textures uploaded.
    Hashed,
    Uploads,
    /// Submissions.
    Submissions,
    /// Entries of the source lists visited, and descriptors written.
    Visited,
    Written,
    /// Import ranges dropped, view records rewritten, imports made.
    Dropped,
    Rewritten,
    Imports,
    /// Of those, the ones over pool windows and their bytes (MiB in the report).
    ImportsPool,
    ImportsPoolBytes,
    ImportsAnonBytes,
    MeshSeen,
    MeshReplayed,
    MeshPipeline,
    MeshMemory,
    MeshTarget,
    MeshState,
    /// Spans of device-memory pool pages made for the GPU (no driver call).
    PoolSpans,
}

const PHASES: [&str; 17] = [
    "sync", "watch", "hash", "upload", "record", "dump", "image", "descr", "syncrec", "hostup",
    "placedup", "begin", "views", "import", "cmds", "disp", "mesh",
];
const COUNTS: [&str; 24] = [
    "looked",
    "skipped",
    "scan_none",
    "scan_calls",
    "log_drops",
    "log_max",
    "hashed_mb",
    "uploads",
    "submissions",
    "visited",
    "descr_written",
    "dropped",
    "rewritten",
    "imports",
    "imports_pool",
    "imports_pool_mb",
    "imports_anon_mb",
    "mesh_seen",
    "mesh_replayed",
    "mesh_pipeline_skips",
    "mesh_memory_skips",
    "mesh_target_skips",
    "mesh_state_skips",
    "pool_spans",
];

static NANOS: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];
static COUNT: [AtomicU64; 24] = [const { AtomicU64::new(0) }; 24];

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NATIV64_PROFILE").is_some_and(|v| !v.is_empty()))
}

/// The start of a timed phase: None when profiling is off.
pub(super) fn start() -> Option<Instant> {
    enabled().then(Instant::now)
}

/// Adds the time since `since` to `phase`.
pub(super) fn stop(phase: Phase, since: Option<Instant>) {
    if let Some(t) = since {
        NANOS[phase as usize].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
}

pub(super) fn count(c: Count, n: u64) {
    if enabled() {
        COUNT[c as usize].fetch_add(n, Relaxed);
    }
}

pub(super) fn count_max(c: Count, n: u64) {
    if enabled() {
        COUNT[c as usize].fetch_max(n, Relaxed);
    }
}

/// Prints and resets the totals of the last `frames` frames.
pub(super) fn report(frame: u64, frames: u64) {
    if !enabled() {
        return;
    }
    let mut line = format!("nativ64-profile: frame {frame} (last {frames}):");
    for (name, n) in PHASES.iter().zip(&NANOS) {
        line += &format!(" {name}={:.2}s", n.swap(0, Relaxed) as f64 / 1e9);
    }
    for (i, (name, n)) in COUNTS.iter().zip(&COUNT).enumerate() {
        let v = n.swap(0, Relaxed);
        line += &format!(
            " {name}={}",
            if i == Count::Hashed as usize
                || i == Count::ImportsPoolBytes as usize
                || i == Count::ImportsAnonBytes as usize
            {
                v >> 20
            } else {
                v
            }
        );
    }
    let m = crate::xmem::take_map_stats();
    line += &format!(
        " map_calls={} map_pages={} map_runs={} map_consecutive={} map_after={} map_continues={} \
         alloc_1={} alloc_2_15={} alloc_16_255={} alloc_256={}",
        m.calls,
        m.pages,
        m.runs,
        m.consecutive,
        m.after,
        m.continues,
        m.allocs[0],
        m.allocs[1],
        m.allocs[2],
        m.allocs[3]
    );
    eprintln!("{line}");
    // pool ranges the GPU translated: all/contiguous in slot space
    let a = crate::xmem::take_access_stats();
    let mut line = format!("nativ64-profile: frame {frame} pool access:");
    for (name, r) in [("sized", a.sized), ("open", a.open)] {
        line += &format!(
            " {name}={}/{} {name}_kb={}/{} {name}_distinct={}/{}",
            r.accesses,
            r.contiguous,
            r.bytes >> 10,
            r.contiguous_bytes >> 10,
            r.distinct,
            r.distinct_contiguous
        );
    }
    line += &format!(" mixed={}", a.mixed);
    eprintln!("{line}");
}

/// What one `execute` spent, measured whatever `NATIV64_PROFILE` says (a few clock reads per
/// import, upload and fence wait), so that a slow submission can say where its time went.
#[derive(Clone, Copy)]
pub(super) enum Exec {
    /// `import_host` calls and their time.
    Imports,
    ImportNs,
    /// Texture uploads, their staged bytes, and their time (hash, detile and staging).
    Uploads,
    UploadBytes,
    UploadNs,
    /// Time spent waiting on submission fences.
    WaitNs,
    /// Pipelines built (shader translation and Vulkan creation), and their time.
    Pipelines,
    PipelineNs,
    /// Images made (`make_image`) and their time, of which device memory allocation and the
    /// evictions that made room (in `make_image` and `trim`).
    Images,
    ImageNs,
    AllocNs,
    EvictNs,
    /// The write-watch steps of the uploads (commit checks, registration, scans), of which
    /// the alias check (`xmem::is_aliased`, pool lock wait included).
    WatchNs,
    AliasNs,
    /// The overlap check of new placed images against the GPU-written ones.
    OverlapNs,
    /// The sync's preparation: residency scan of the lists and classification of the
    /// changed registry entries.
    PrepNs,
    /// Descriptor writes of the sync (views made included).
    DescrNs,
    /// Uploads by cause: an image's first, a changed hash, the first of an image made again
    /// after its address was evicted (and that one's bytes).
    UploadsNew,
    UploadsChanged,
    UploadsReborn,
    RebornBytes,
    /// Images evicted and their device bytes.
    Evictions,
    EvictBytes,
    /// The start of an execute: reaping, `DrawState::begin` (dropping the changed imports and
    /// their view records), and dropping the placed images over changed memory.
    ReapNs,
    BeginNs,
    PlacedNs,
}

const EXECS: usize = 26;
static EXEC: [AtomicU64; EXECS] = [const { AtomicU64::new(0) }; EXECS];

pub(super) fn exec_add(e: Exec, n: u64) {
    EXEC[e as usize].fetch_add(n, Relaxed);
}

/// Adds the time since `since` to `e`.
pub(super) fn exec_since(e: Exec, since: Instant) {
    exec_add(e, since.elapsed().as_nanos() as u64);
}

/// Adds the time until it drops to `e` (early returns included).
pub(super) struct ExecTimer(Exec, Instant);

pub(super) fn exec_timer(e: Exec) -> ExecTimer {
    ExecTimer(e, Instant::now())
}

impl Drop for ExecTimer {
    fn drop(&mut self) {
        exec_since(self.0, self.1);
    }
}

/// The totals since the last call, reset.
pub(super) fn exec_take() -> [u64; EXECS] {
    std::array::from_fn(|i| EXEC[i].swap(0, Relaxed))
}

/// An execute this long or longer logs where its time went.
pub(super) const SLOW_EXECUTE: std::time::Duration = std::time::Duration::from_secs(1);

/// The line a slow execute logs: `sync` and `record` are wall times of the two halves (fence
/// waits included), `took` the `exec_take` totals.
pub(super) fn slow_line(
    total: std::time::Duration,
    sync: std::time::Duration,
    passes: u32,
    record: std::time::Duration,
    draws: usize,
    took: [u64; EXECS],
) -> String {
    let ms = |ns: u64| ns as f64 / 1e6;
    format!(
        "slow execute {:.0} ms ({draws} draws): sync {:.0} ms in {passes} passes, record {:.0} ms; \
         imports {} in {:.0} ms, uploads {} ({:.1} MB) in {:.0} ms, pipelines {} in {:.0} ms, \
         fence wait {:.0} ms; sync split: prep {:.0} ms, images {} in {:.0} ms (alloc {:.0} ms, \
         evict {:.0} ms), overlap {:.0} ms, watch {:.0} ms (alias {:.0} ms), descr {:.0} ms; \
         uploads split: new {}, changed {}, after eviction {} ({:.1} MB); evicted {} ({:.1} MB); \
         before sync: reap {:.0} ms, begin {:.0} ms, placed {:.0} ms",
        total.as_secs_f64() * 1e3,
        sync.as_secs_f64() * 1e3,
        record.as_secs_f64() * 1e3,
        took[Exec::Imports as usize],
        ms(took[Exec::ImportNs as usize]),
        took[Exec::Uploads as usize],
        took[Exec::UploadBytes as usize] as f64 / 1e6,
        ms(took[Exec::UploadNs as usize]),
        took[Exec::Pipelines as usize],
        ms(took[Exec::PipelineNs as usize]),
        ms(took[Exec::WaitNs as usize]),
        ms(took[Exec::PrepNs as usize]),
        took[Exec::Images as usize],
        ms(took[Exec::ImageNs as usize]),
        ms(took[Exec::AllocNs as usize]),
        ms(took[Exec::EvictNs as usize]),
        ms(took[Exec::OverlapNs as usize]),
        ms(took[Exec::WatchNs as usize]),
        ms(took[Exec::AliasNs as usize]),
        ms(took[Exec::DescrNs as usize]),
        took[Exec::UploadsNew as usize],
        took[Exec::UploadsChanged as usize],
        took[Exec::UploadsReborn as usize],
        took[Exec::RebornBytes as usize] as f64 / 1e6,
        took[Exec::Evictions as usize],
        took[Exec::EvictBytes as usize] as f64 / 1e6,
        ms(took[Exec::ReapNs as usize]),
        ms(took[Exec::BeginNs as usize]),
        ms(took[Exec::PlacedNs as usize]),
    )
}

/// What the frame being built spent (with `NATIV64_PROFILE`): the `exec_take` totals of its
/// executes, their count and wall time, their sync and record halves, and the present calls.
static FRAME: [AtomicU64; EXECS] = [const { AtomicU64::new(0) }; EXECS];
static FRAME_EXECS: AtomicU64 = AtomicU64::new(0);
static FRAME_EXEC_NS: AtomicU64 = AtomicU64::new(0);
static FRAME_SYNC_NS: AtomicU64 = AtomicU64::new(0);
static FRAME_RECORD_NS: AtomicU64 = AtomicU64::new(0);
/// The swapchain steps of the last present: frame fence wait, acquire, queue present.
static PRESENT_FENCE_NS: AtomicU64 = AtomicU64::new(0);
static PRESENT_ACQUIRE_NS: AtomicU64 = AtomicU64::new(0);
static PRESENT_QUEUE_NS: AtomicU64 = AtomicU64::new(0);
/// A present-to-present gap this long or longer logs where its time went.
pub(super) const SLOW_GAP_NS: u64 = 20_000_000;

/// Adds one execute to the frame being built.
pub(super) fn frame_execute(
    took: &[u64; EXECS],
    total: std::time::Duration,
    sync: std::time::Duration,
    record: std::time::Duration,
) {
    if !enabled() {
        return;
    }
    for (f, t) in FRAME.iter().zip(took) {
        f.fetch_add(*t, Relaxed);
    }
    FRAME_EXECS.fetch_add(1, Relaxed);
    FRAME_EXEC_NS.fetch_add(total.as_nanos() as u64, Relaxed);
    FRAME_SYNC_NS.fetch_add(sync.as_nanos() as u64, Relaxed);
    FRAME_RECORD_NS.fetch_add(record.as_nanos() as u64, Relaxed);
}

/// Which swapchain step `present_step` times.
#[derive(Clone, Copy)]
pub(super) enum PresentStep {
    Fence,
    Acquire,
    Queue,
}

pub(super) fn present_step(s: PresentStep, since: Instant) {
    if enabled() {
        let c = match s {
            PresentStep::Fence => &PRESENT_FENCE_NS,
            PresentStep::Acquire => &PRESENT_ACQUIRE_NS,
            PresentStep::Queue => &PRESENT_QUEUE_NS,
        };
        c.store(since.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// Times a present call; at its start, logs the gap since the previous present's start when it
/// is `SLOW_GAP_NS` or more, split into the executes since, the previous present and the rest
/// (the title's own time between its calls).
pub(super) struct PresentTimer(Option<Instant>);

static LAST_PRESENT: std::sync::Mutex<Option<(Instant, u64)>> = std::sync::Mutex::new(None);

pub(super) fn present_timer(frame: u64) -> PresentTimer {
    if !enabled() {
        return PresentTimer(None);
    }
    let now = Instant::now();
    let took: [u64; EXECS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let execs = FRAME_EXECS.swap(0, Relaxed);
    let exec = FRAME_EXEC_NS.swap(0, Relaxed);
    let sync = FRAME_SYNC_NS.swap(0, Relaxed);
    let record = FRAME_RECORD_NS.swap(0, Relaxed);
    let last = *LAST_PRESENT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, present_ns)) = last {
        let gap = now.duration_since(at).as_nanos() as u64;
        if gap >= SLOW_GAP_NS {
            let ms = |ns: u64| ns as f64 / 1e6;
            eprintln!(
                "nativ64-profile: gap frame {frame} {:.1} ms: executes {execs} in {:.1} ms \
                 (reap {:.1}, begin {:.1}, placed {:.1}, sync {:.1}, record {:.1}; pipelines {} in {:.1}, uploads {} ({:.2} MB) in {:.1}, \
                 images {} in {:.1}, imports {} in {:.1}, fence wait {:.1}), present {:.1} ms \
                 (fence {:.1}, acquire {:.1}, queue {:.1}), other {:.1} ms",
                ms(gap),
                ms(exec),
                ms(took[Exec::ReapNs as usize]),
                ms(took[Exec::BeginNs as usize]),
                ms(took[Exec::PlacedNs as usize]),
                ms(sync),
                ms(record),
                took[Exec::Pipelines as usize],
                ms(took[Exec::PipelineNs as usize]),
                took[Exec::Uploads as usize],
                took[Exec::UploadBytes as usize] as f64 / 1e6,
                ms(took[Exec::UploadNs as usize]),
                took[Exec::Images as usize],
                ms(took[Exec::ImageNs as usize]),
                took[Exec::Imports as usize],
                ms(took[Exec::ImportNs as usize]),
                ms(took[Exec::WaitNs as usize]),
                ms(present_ns),
                ms(PRESENT_FENCE_NS.load(Relaxed)),
                ms(PRESENT_ACQUIRE_NS.load(Relaxed)),
                ms(PRESENT_QUEUE_NS.load(Relaxed)),
                ms(gap.saturating_sub(exec + present_ns)),
            );
        }
    }
    PRESENT_FENCE_NS.store(0, Relaxed);
    PRESENT_ACQUIRE_NS.store(0, Relaxed);
    PRESENT_QUEUE_NS.store(0, Relaxed);
    PresentTimer(Some(now))
}

impl Drop for PresentTimer {
    fn drop(&mut self) {
        if let Some(t) = self.0 {
            *LAST_PRESENT.lock().unwrap_or_else(|e| e.into_inner()) =
                Some((t, t.elapsed().as_nanos() as u64));
        }
    }
}

/// Where the call in the backend is, for the in-progress report: set at each boundary by a
/// `Step` guard, which puts the outer step back when it ends.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum Step {
    Idle,
    /// Before the texture sync: reaping, memory sync, view invalidation.
    Begin,
    /// The texture sync passes (uploads excluded).
    Sync,
    /// Hashing, detiling and staging one texture.
    Upload,
    /// Recording the lists (the steps below excluded).
    Record,
    /// The view table update.
    Views,
    /// One `import_host` call.
    Import,
    /// Building a pipeline (shader translation and Vulkan creation).
    Pipeline,
    /// Submitting to the queue.
    Submit,
    /// Waiting on a fence.
    Wait,
    /// A present (the steps above excluded).
    Present,
}

const STEPS: [&str; 11] = [
    "idle", "begin", "sync", "upload", "record", "views", "import", "pipeline", "submit", "wait",
    "present",
];

impl Step {
    fn name(self) -> &'static str {
        STEPS[self as usize]
    }
    fn from(v: u8) -> Self {
        [
            Step::Idle,
            Step::Begin,
            Step::Sync,
            Step::Upload,
            Step::Record,
            Step::Views,
            Step::Import,
            Step::Pipeline,
            Step::Submit,
            Step::Wait,
            Step::Present,
        ]
        .get(v as usize)
        .copied()
        .unwrap_or(Step::Idle)
    }
}

static STEP: AtomicU8 = AtomicU8::new(Step::Idle as u8);
/// When the current call started (ms after `epoch()`, plus one; 0: no call), and which.
static CALL_SINCE: AtomicU64 = AtomicU64::new(0);
static CALL_KIND: AtomicU8 = AtomicU8::new(0);
const CALLS: [&str; 2] = ["execute", "present"];
/// How often the in-progress report looks, and logs while a call lasts.
const REPORT_EVERY: std::time::Duration = std::time::Duration::from_secs(2);

fn epoch() -> Instant {
    static E: OnceLock<Instant> = OnceLock::new();
    *E.get_or_init(Instant::now)
}

/// Sets the current step until the guard drops.
pub(super) fn step(s: Step) -> StepGuard {
    StepGuard(STEP.swap(s as u8, Relaxed))
}

pub(super) struct StepGuard(u8);

impl Drop for StepGuard {
    fn drop(&mut self) {
        STEP.store(self.0, Relaxed);
    }
}

/// Marks an `execute` (`present` false) or a present as in progress until the guard drops,
/// at `first`; a host thread, started at the first call, logs every `REPORT_EVERY` while a call
/// lasts longer than that.
pub(super) fn call(present: bool, first: Step) -> CallGuard {
    static WATCHER: OnceLock<()> = OnceLock::new();
    WATCHER.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("n64-gpu-watch".into())
            .spawn(watch);
    });
    CALL_KIND.store(present as u8, Relaxed);
    CALL_SINCE.store(epoch().elapsed().as_millis() as u64 + 1, Relaxed);
    CallGuard { _step: step(first) }
}

pub(super) struct CallGuard {
    _step: StepGuard,
}

impl Drop for CallGuard {
    fn drop(&mut self) {
        CALL_SINCE.store(0, Relaxed);
    }
}

fn watch() {
    loop {
        std::thread::sleep(REPORT_EVERY);
        let since = CALL_SINCE.load(Relaxed);
        if since == 0 {
            continue;
        }
        let ms = (epoch().elapsed().as_millis() as u64 + 1).saturating_sub(since);
        if ms < REPORT_EVERY.as_millis() as u64 {
            continue;
        }
        let took: [u64; EXECS] = std::array::from_fn(|i| EXEC[i].load(Relaxed));
        eprintln!(
            "nativ64-gpu: {}",
            progress_line(
                CALLS[CALL_KIND.load(Relaxed) as usize & 1],
                ms,
                Step::from(STEP.load(Relaxed)),
                took
            )
        );
    }
}

/// The line of a call in progress for `ms` milliseconds, at `step`, with the execute totals
/// so far.
fn progress_line(call: &str, ms: u64, step: Step, took: [u64; EXECS]) -> String {
    let ms_of = |ns: u64| ns as f64 / 1e6;
    format!(
        "{call} in progress {:.0} s: phase={}, imports {} in {:.0} ms, uploads {} in {:.0} ms, \
         pipelines {} in {:.0} ms, fence wait {:.0} ms",
        ms as f64 / 1e3,
        step.name(),
        took[Exec::Imports as usize],
        ms_of(took[Exec::ImportNs as usize]),
        took[Exec::Uploads as usize],
        ms_of(took[Exec::UploadNs as usize]),
        took[Exec::Pipelines as usize],
        ms_of(took[Exec::PipelineNs as usize]),
        ms_of(took[Exec::WaitNs as usize]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_slow_execute_line_gives_the_split() {
        let mut took = [0u64; EXECS];
        took[Exec::Imports as usize] = 120;
        took[Exec::ImportNs as usize] = 900_000_000;
        took[Exec::Uploads as usize] = 3;
        took[Exec::UploadBytes as usize] = 4_500_000;
        took[Exec::UploadNs as usize] = 50_000_000;
        took[Exec::WaitNs as usize] = 7_000_000;
        took[Exec::Pipelines as usize] = 5;
        took[Exec::PipelineNs as usize] = 300_000_000;
        took[Exec::Images as usize] = 9;
        took[Exec::ImageNs as usize] = 80_000_000;
        took[Exec::AllocNs as usize] = 60_000_000;
        took[Exec::WatchNs as usize] = 20_000_000;
        took[Exec::AliasNs as usize] = 10_000_000;
        let line = slow_line(
            Duration::from_millis(1500),
            Duration::from_millis(400),
            2,
            Duration::from_millis(1100),
            42,
            took,
        );
        assert_eq!(
            line,
            "slow execute 1500 ms (42 draws): sync 400 ms in 2 passes, record 1100 ms; \
             imports 120 in 900 ms, uploads 3 (4.5 MB) in 50 ms, pipelines 5 in 300 ms, \
             fence wait 7 ms; sync split: prep 0 ms, images 9 in 80 ms (alloc 60 ms, evict 0 ms), \
             overlap 0 ms, watch 20 ms (alias 10 ms), descr 0 ms; \
             uploads split: new 0, changed 0, after eviction 0 (0.0 MB); evicted 0 (0.0 MB); \
             before sync: reap 0 ms, begin 0 ms, placed 0 ms"
        );
    }

    #[test]
    fn a_progress_line_names_the_phase() {
        let mut took = [0u64; EXECS];
        took[Exec::Pipelines as usize] = 40;
        took[Exec::PipelineNs as usize] = 6_000_000_000;
        assert_eq!(
            progress_line("execute", 6400, Step::Pipeline, took),
            "execute in progress 6 s: phase=pipeline, imports 0 in 0 ms, uploads 0 in 0 ms, \
             pipelines 40 in 6000 ms, fence wait 0 ms"
        );
    }

    #[test]
    fn step_names_match() {
        for (i, n) in STEPS.iter().enumerate() {
            assert_eq!(Step::from(i as u8).name(), *n);
        }
    }
}
