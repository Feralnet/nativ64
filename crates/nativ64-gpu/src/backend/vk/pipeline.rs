//! Graphics and compute pipelines from the title's pipeline objects (chunk 10a, `docs/shaders.md`,
//! Chunk 10 design): the VS and PS translated as a linked pair (`io::translate_pair`; a missing
//! PS is a depth-only pipeline; the pair's static samplers are the immutable samplers of set 1
//! and pick the pipeline layout, chunk 10b), the fixed state read by `pipeline_state`, the formats from the
//! description, and dynamic rendering (no render pass).
//!
//! A pipeline is built for the first submission that uses it (all of a submission's missing
//! ones together, on several threads, before it is recorded; a variant for another target
//! format at its draw) and cached by its serial with its outcome:
//! `Built`, or `Failed(reason)` logged once, after which its draws are skipped. A pipeline is
//! refused (with the reason) when it has an unsupported stage, reads
//! an address the backend cannot translate, uses a logic op, dual-source blending without
//! `dualSrcBlend` or with multiple targets, conservative
//! rasterization without `VK_EXT_conservative_rasterization` (with it: overestimation),
//! multisampling, a patch or adjacency topology, an instance step rate above 1,
//! or a format with no Vulkan mapping. A rectangle list (list topology 17) uses a second variant
//! of the pipeline with a geometry stage made from the vertex outputs (`spirv::rect`).
//! Set `NATIV64_SHADER_VALIDATE` to have every module run through `spirv-val` (a failure is logged; the pipeline is still built).
//!
//! Dynamic state: viewport, scissor, blend constants, stencil reference, primitive topology,
//! vertex binding strides and primitive restart; everything else (cull, front face, depth
//! test, blend) is the pipeline's own. A vertex input is a VS input matched with the input
//! element of the same semantic name and index (the VS's own location), binding = input slot.
//!
//! A compute pipeline (chunk 10c) is its one CS translated by `io::translate_stage` (pipeline
//! layout as the graphics ones: set 0, the static samplers' set 1, the root block address as
//! push constant); a translator refusal is its `Failed` reason.
//!
//! Mesh pipelines use the same linked translation and fixed state with MESH_EXT and optional
//! TASK_EXT stages, without vertex input, input assembly or their dynamic states. Mesh support
//! is optional on the device; missing features, translator coverage and excessive declared
//! workgroup/output sizes are pipeline refusals. The current translator has no amplification
//! I/O, so an amplification blob is refused before driver pipeline creation.
//!
//! shortcuts: the depth bias clamp and the depth bounds test are ignored; one viewport and one
//! scissor; `FrontCounterClockwise` false is `CLOCKWISE` **[unverified]** (the viewport is
//! flipped, which keeps the D3D screen orientation); an element whose format has no vertex
//! mapping fails the pipeline.

use super::bindless::{Bindless, Layouts};
use super::format::{self, FormatInfo, FLAG_DEPTH_STENCIL, FLAG_RENDER_TARGET};
use super::sampler::SamplerCache;
use super::{log_once, parallel, profile, Gpu};
use crate::compile_helper::ChildError;
use crate::d3d12::pipeline::{GraphicsState, PipelineData};
use crate::d3d12::pipeline_state::{fixed_state, Blend, FixedState, StencilFace};
use crate::fx::{HashMap, HashSet};
use crate::shader::io::{self, StageIo};
use crate::shader::native::RootLayout;
use crate::shader::resource::{RootPointer, SamplerDesc};
use crate::shader::spirv::rect::rectangle_gs;
use crate::shader::{parse, ParsedShader};
use ash::vk;
use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// A built pipeline and what a draw needs to know about it.
#[derive(Clone)]
pub struct Built {
    pub pipeline: vk::Pipeline,
    pub mesh: bool,
    pub task: bool,
    /// The pipeline layout and the set of static samplers to bind at set 1, if any.
    pub layouts: Layouts,
    /// The layout rows of both stages, to fill the root block.
    pub rows: Vec<RootLayout>,
    /// The title pointers in root constants a compute program loads through.
    pub pointers: Vec<RootPointer>,
    /// Per render target slot: its DXGI format (0: no target) and Vulkan format.
    pub color: Vec<(u32, vk::Format)>,
    /// The depth-stencil format, if the pipeline has one.
    pub depth: Option<(u32, FormatInfo)>,
    /// Input slots the vertex input reads, in order.
    pub vertex_slots: Vec<u32>,
    /// The index buffer's strip cut is on.
    pub strip_cut: bool,
    /// The raw topology type the pipeline's description or stream held.
    pub topology_type: u32,
    /// The list topology of the pipeline's class (dynamic topologies must stay in it).
    pub topology: vk::PrimitiveTopology,
    /// SPIR-V words of the pipeline's modules: the residency budget's size proxy.
    pub words: usize,
}

pub enum Outcome {
    Built(Built),
    /// A big compute module the slow compiler is making (its `pipeline` is null until then);
    /// its dispatches are skipped, never waited for.
    Pending(Built),
    Failed(String),
}

/// What `build` makes: a pipeline, or a compute module that is too big to compile on the
/// calling thread (the `Built` without its pipeline, the module and the required subgroup size).
enum Made {
    Ready(Built),
    Deferred(Built, Work),
    /// A giant compute module deferred whole (untranslated): the replay thread did not
    /// translate it, so there is no `Built` yet — the worker returns one.
    DeferredRaw(Vec<u8>, Arc<BuildEnv>),
}

/// What the slow compiler makes the pipeline of.
enum Work {
    Compute {
        words: Vec<u32>,
        required: u32,
        full: bool,
        /// The static samplers of `layout`'s set 1 (the helper child builds the same).
        samplers: Vec<crate::shader::resource::SamplerDesc>,
    },
    /// A giant compute module still untranslated: translating it on the replay thread stalls
    /// the frame for seconds, so the worker translates it too, with the owned `env`, and
    /// returns the whole `Built`.
    ComputeRaw {
        bytes: Vec<u8>,
        env: Arc<BuildEnv>,
    },
    Graphics(Box<Gfx>),
    /// Queued with its modules' words written out (`spool`): `work` has them empty.
    Spooled {
        size: usize,
        parts: Vec<super::spool::Spooled>,
        work: Box<Work>,
    },
}

/// Queued modules below this many words stay in memory.
const SPOOL_WORDS: usize = 16 * 1024;

/// The owned context a worker needs to translate a module and make its layouts, without the
/// replay thread's `Bindless`/`SamplerCache`.
struct BuildEnv {
    subgroups: super::subgroup::Subgroups,
    host: crate::shader::spirv::Host,
    factory: super::bindless::LayoutFactory,
    /// The tests' module standing for the translation (taken on the replay thread).
    injected: Option<Injected>,
}

/// A pipeline's key: its serial, whether it is the rectangle-list variant (it has a geometry
/// stage), the replaced target formats and the subgroup size the stages are translated for.
type Key = (u64, bool, Vec<u32>, u32);

/// A compute module for the slow compiler.
struct Slow {
    /// The worker holds a helper budget permit for it, not an in-process one.
    helper_slot: bool,
    key: Key,
    work: Work,
    layout: vk::PipelineLayout,
    device: ash::Device,
    cache: vk::PipelineCache,
}

/// What the slow compiler made: just the pipeline (merged into the pending placeholder), or
/// the whole `Built` (a giant raw module, whose layouts only the worker knows).
enum DoneMade {
    Pipeline(vk::Pipeline),
    Built(Built),
}

impl DoneMade {
    fn pipeline(&self) -> Option<vk::Pipeline> {
        match self {
            DoneMade::Pipeline(p) => Some(*p),
            DoneMade::Built(b) => (b.pipeline != vk::Pipeline::null()).then_some(b.pipeline),
        }
    }
}

/// The slow compiler's answer: the pipeline or the refusal, and the time it took.
struct Done {
    key: Key,
    made: Result<DoneMade, String>,
    ms: u128,
    /// The job was a compute module deferred raw (see `RAW_DEFERRED`).
    raw: bool,
    /// Words of the module(s) and the process's resident memory growth while it compiled
    /// (KiB; other compiles in flight share it).
    words: usize,
    grown: i64,
}

/// The process's `VmRSS` in KiB (zero where unreadable).
fn resident_kib() -> i64 {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1)?.parse::<i64>().ok())
        .map_or(0, |pages| pages * 4)
}

/// What the compile threads of a lane share: the queue (smallest module first) and the signal.
struct Queue {
    jobs: Mutex<(Vec<Slow>, bool)>,
    wake: Condvar,
}

/// Words and jobs waiting in every queue (not yet taken by a compile thread), for the memory
/// line.
static QUEUED: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

/// Pipelines destroyed on the halt/drain abandon paths (tests).
#[cfg(test)]
static TEST_DESTROYS: AtomicUsize = AtomicUsize::new(0);

/// Map entries visited by eviction scans (tests).
#[cfg(test)]
static TEST_EVICT_SCAN_ITEMS: AtomicUsize = AtomicUsize::new(0);

/// `(jobs, words)` waiting for a compile thread.
pub fn queued() -> (usize, usize) {
    (
        QUEUED[0].load(Ordering::Relaxed),
        QUEUED[1].load(Ordering::Relaxed),
    )
}

/// The threads that make the pipelines, the smallest module first: a 2M-word one takes RADV
/// over ten minutes, and the many of a few hundred thousand words queued behind it would
/// have their draws skipped all that time.
/// A test-only gate that holds a taken job's compile at its start until released.
#[cfg(test)]
type CompileGate = Arc<(Mutex<bool>, Condvar)>;

struct Worker {
    queue: Arc<Queue>,
    done: Receiver<Done>,
    stop: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
    /// Test-only: when armed, the next taken job's compile waits here until released.
    #[cfg(test)]
    gate: Arc<Mutex<Option<CompileGate>>>,
}

impl Worker {
    fn spawn(count: usize) -> Option<Worker> {
        let queue = Arc::new(Queue {
            jobs: Mutex::new((Vec::new(), false)),
            wake: Condvar::new(),
        });
        let (sent, done) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        #[cfg(test)]
        let gate: Arc<Mutex<Option<CompileGate>>> = Arc::new(Mutex::new(None));
        let mut threads = Vec::new();
        for n in 0..count.max(1) {
            let (queue, sent, halt) = (queue.clone(), sent.clone(), stop.clone());
            #[cfg(test)]
            let gate = gate.clone();
            let thread = std::thread::Builder::new()
                .name(format!("nativ64-compile-{n}"))
                .stack_size(16 << 20)
                .spawn(move || {
                    nativ64::handles::unpin_current_thread();
                    // SAFETY: the calling thread's own priority; a refusal leaves it as it was.
                    unsafe {
                        let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
                        libc::setpriority(libc::PRIO_PROCESS, tid, 19);
                    }
                    loop {
                        let mut job = {
                            let mut g = queue.jobs.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                // the owner is leaving: queued jobs are dropped, only those
                                // in flight end
                                if g.1 || halt.load(Ordering::Acquire) {
                                    return;
                                }
                                let at = (0..g.0.len()).min_by_key(|&i| g.0[i].work.size());
                                if let Some(at) = at {
                                    let job = g.0.swap_remove(at);
                                    QUEUED[0].fetch_sub(1, Ordering::Relaxed);
                                    QUEUED[1].fetch_sub(job.work.size(), Ordering::Relaxed);
                                    break job;
                                }
                                g = queue.wake.wait(g).unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        // the permit first: a job waiting for it holds no words in memory
                        let permit = if helper_bound(&job.work) {
                            Slot::Helper(HelperBudget::acquire(job.work.size()))
                        } else if long_graphics(&job.work) {
                            Slot::OwnThread
                        } else {
                            Slot::InProcess(CompileBudget::acquire(job.work.size()))
                        };
                        job.helper_slot = matches!(permit, Slot::Helper(_));
                        // the owner left while this thread waited for the budget
                        if halt.load(Ordering::Acquire) {
                            return;
                        }
                        let loaded = job.work.unspool();
                        // test-only: hold the compile until the test releases the gate
                        #[cfg(test)]
                        {
                            let held = gate.lock().unwrap_or_else(|e| e.into_inner()).clone();
                            if let Some(g) = held {
                                let mut released = g.0.lock().unwrap_or_else(|e| e.into_inner());
                                while !*released {
                                    released =
                                        g.1.wait(released).unwrap_or_else(|e| e.into_inner());
                                }
                            }
                        }
                        log_large_compile(job.key.0, &mut job.work);
                        let t0 = Instant::now();
                        let rss = resident_kib();
                        let made = loaded.and_then(|()| match &job.work {
                            Work::ComputeRaw { bytes, env } => {
                                build_raw_compute(&job, bytes, env).map(DoneMade::Built)
                            }
                            _ => compile_slow(&job).map(DoneMade::Pipeline),
                        });
                        let grown = resident_kib() - rss;
                        drop(permit);
                        let ms = t0.elapsed().as_millis();
                        // the owner left while the driver compiled: nobody takes the pipeline
                        // (the device is kept alive for this, see `Gpu::abandon`)
                        if halt.load(Ordering::Acquire) {
                            if let Ok(m) = &made {
                                if let Some(p) = m.pipeline() {
                                    #[cfg(test)]
                                    {
                                        TEST_DESTROYS.fetch_add(1, Ordering::Relaxed);
                                    }
                                    // SAFETY: made just now on this device, never handed out.
                                    unsafe { job.device.destroy_pipeline(p, None) };
                                }
                            }
                            return;
                        }
                        let _ = sent.send(Done {
                            raw: matches!(job.work, Work::ComputeRaw { .. }),
                            key: job.key,
                            made,
                            ms,
                            words: job.work.size(),
                            grown,
                        });
                    }
                })
                .ok();
            threads.extend(thread);
        }
        if threads.is_empty() {
            return None;
        }
        Some(Worker {
            queue,
            done,
            stop,
            threads,
            #[cfg(test)]
            gate,
        })
    }

    /// Queues a job; false when no thread is left to take it. Never blocks: a giant module
    /// compiling for ten minutes must not stall the replay thread (the stuck detector would
    /// kill the run); the in-flight `CompileBudget` bounds the driver's memory instead.
    fn send(&self, mut job: Slow) -> bool {
        job.work.spool();
        let mut g = self.queue.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let words = job.work.size();
        if g.1 {
            return false;
        }
        QUEUED[0].fetch_add(1, Ordering::Relaxed);
        QUEUED[1].fetch_add(words, Ordering::Relaxed);
        g.0.push(job);
        self.queue.wake.notify_one();
        true
    }
}

/// The most threads a prefetch batch may compile on (`NATIV64_PREFETCH_THREADS`, default 1): each
/// driver compile holds hundreds of MB of host memory, and a batch of the world's first frames
/// on several threads at once took the process past its RAM budget.
fn prefetch_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("NATIV64_PREFETCH_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(1, |n| n.max(1))
    })
}

/// Threads of a batch that only translates (every compile deferred).
const TRANSLATE_THREADS: usize = 4;

/// Words of in-flight budget one prefetch compile takes: a batch's driver compiles then share
/// the `CompileBudget` with the slow lane's instead of adding their memory on top of it.
const PREFETCH_WORDS: usize = 16 * 1024; // the whole budget: a prefetch compile never overlaps another compile

/// Jobs waiting in the non-giant slow lane above which a burst is underway: the lane then gets
/// one thread instead of several, so the driver compiles fewer pipelines at once.
const BURST_BACKLOG: usize = 8;

/// How many threads the giant lane may have (`NATIV64_HELPER_THREADS`, default 3): each takes
/// a helper child while the helper word budget allows, so the giant modules compile in
/// parallel instead of one at a time.
fn helper_threads() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("NATIV64_HELPER_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(3, |n| n.max(1))
    })
}

impl Work {
    /// The translated modules' words, in the order `spool` writes them.
    fn modules(&mut self) -> Vec<&mut Vec<u32>> {
        match self {
            Work::Compute { words, .. } => vec![words],
            Work::Graphics(g) => std::iter::once(&mut g.vs)
                .chain(g.ps.as_mut())
                .chain(g.gs.as_mut())
                .chain(g.task.as_mut())
                .collect(),
            Work::ComputeRaw { .. } | Work::Spooled { .. } => Vec::new(),
        }
    }

    /// Writes a large job's words out; kept in memory when that fails.
    fn spool(&mut self) {
        let size = self.size();
        if size < SPOOL_WORDS {
            return;
        }
        let mut modules = self.modules();
        let parts: Vec<_> = modules.iter().map_while(|m| super::spool::put(m)).collect();
        if parts.is_empty() || parts.len() != modules.len() {
            // dropping what was written releases it
            return;
        }
        modules.iter_mut().for_each(|m| **m = Vec::new());
        let work = Box::new(std::mem::replace(self, Work::empty()));
        *self = Work::Spooled { size, parts, work };
    }

    /// Reads a spooled job's words back; on an error the job stays spooled and is refused.
    fn unspool(&mut self) -> Result<(), String> {
        let Work::Spooled { parts, work, .. } = self else {
            return Ok(());
        };
        let words: Vec<_> = parts.drain(..).map(super::spool::Spooled::take).collect();
        let words = words.into_iter().collect::<Result<Vec<_>, _>>()?;
        let mut work = std::mem::replace(&mut **work, Work::empty());
        for (m, w) in work.modules().into_iter().zip(words) {
            *m = w;
        }
        *self = work;
        Ok(())
    }

    fn empty() -> Work {
        Work::Compute {
            words: Vec::new(),
            required: 0,
            full: false,
            samplers: Vec::new(),
        }
    }

    /// The module's size in words (graphics: all stages).
    fn size(&self) -> usize {
        match self {
            Work::Compute { words, .. } => words.len(),
            Work::ComputeRaw { bytes, .. } => bytes.len() / 4,
            Work::Spooled { size, .. } => *size,
            Work::Graphics(g) => {
                g.vs.len()
                    + g.ps.as_ref().map_or(0, Vec::len)
                    + g.gs.as_ref().map_or(0, Vec::len)
                    + g.task.as_ref().map_or(0, Vec::len)
            }
        }
    }
}

/// Words of modules the driver may compile at the same time, over every compile thread
/// (`NATIV64_COMPILE_WORDS`): the driver's compiler holds many times a module's size in host
/// memory, and the world's first frames queue hundreds of large modules that, on all the
/// threads at once, took the process past its RAM budget. A module bigger than the budget
/// runs alone. Permits are granted in arrival order, so a big module waiting for the others
/// to end is not overtaken by a stream of small ones.
struct CompileBudget {
    /// Words in flight.
    inflight: usize,
    /// The next ticket to hand out and the one served next.
    next: u64,
    serving: u64,
}

struct Permit(usize);

/// The whole in-process budget, as one compile that takes forever holds it.
#[cfg(test)]
pub(super) fn hold_compile_budget() -> impl Drop + Send {
    CompileBudget::acquire(CompileBudget::limit())
}

impl CompileBudget {
    fn state() -> &'static (Mutex<CompileBudget>, Condvar) {
        static S: std::sync::OnceLock<(Mutex<CompileBudget>, Condvar)> = std::sync::OnceLock::new();
        S.get_or_init(|| {
            let budget = CompileBudget {
                inflight: 0,
                next: 0,
                serving: 0,
            };
            (Mutex::new(budget), Condvar::new())
        })
    }

    fn limit() -> usize {
        static L: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *L.get_or_init(|| {
            std::env::var("NATIV64_COMPILE_WORDS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(16 * 1024)
        })
    }

    /// Whether `words` more may start now, `inflight` being in flight (always when none is).
    fn fits(inflight: usize, words: usize, limit: usize) -> bool {
        inflight == 0 || inflight.saturating_add(words) <= limit
    }

    fn acquire(words: usize) -> Permit {
        let (lock, wake) = Self::state();
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        let ticket = g.next;
        g.next += 1;
        while g.serving != ticket || !Self::fits(g.inflight, words, Self::limit()) {
            g = wake.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        g.serving += 1;
        g.inflight += words;
        // the next ticket may fit too
        wake.notify_all();
        Permit(words)
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        let (lock, wake) = CompileBudget::state();
        lock.lock().unwrap_or_else(|e| e.into_inner()).inflight -= self.0;
        wake.notify_all();
    }
}

/// The words of helper children in flight at once (`NATIV64_HELPER_WORDS`, default 6M words,
/// about three giant modules): each child's driver compile holds its host memory in the
/// child, which dies with it, so several children may run at once where the in-process
/// `CompileBudget` lets only one giant through. How many children actually run is capped by
/// `NATIV64_HELPER_CHILDREN` (see `compile_helper`): a child peaks at ~8.7 GB RSS on nativbox
/// and the run's 10G cap counts the children, so the default is one at a time.
struct HelperBudget {
    inflight: usize,
    next: u64,
    serving: u64,
}

struct HelperPermit(usize);

impl HelperBudget {
    fn state() -> &'static (Mutex<HelperBudget>, Condvar) {
        static S: std::sync::OnceLock<(Mutex<HelperBudget>, Condvar)> = std::sync::OnceLock::new();
        S.get_or_init(|| {
            let budget = HelperBudget {
                inflight: 0,
                next: 0,
                serving: 0,
            };
            (Mutex::new(budget), Condvar::new())
        })
    }

    fn limit() -> usize {
        static L: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *L.get_or_init(|| {
            std::env::var("NATIV64_HELPER_WORDS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(6 * 1024 * 1024)
        })
    }

    fn acquire(words: usize) -> HelperPermit {
        let (lock, wake) = Self::state();
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        let ticket = g.next;
        g.next += 1;
        while g.serving != ticket
            || (g.inflight != 0 && g.inflight.saturating_add(words) > Self::limit())
        {
            g = wake.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        g.serving += 1;
        g.inflight += words;
        wake.notify_all();
        HelperPermit(words)
    }
}

impl Drop for HelperPermit {
    fn drop(&mut self) {
        let (lock, wake) = HelperBudget::state();
        lock.lock().unwrap_or_else(|e| e.into_inner()).inflight -= self.0;
        wake.notify_all();
    }
}

/// The compile slot a job holds: helper-bound modules take the helper budget (several
/// children at once), the rest the in-process one. The fields are held for their `Drop`.
#[allow(dead_code)]
enum Slot {
    InProcess(Permit),
    Helper(HelperPermit),
    /// A long graphics compile: its lane's single thread is the only bound.
    OwnThread,
}

/// Graphics pipelines of more words than this get a lane of their own, outside the
/// `CompileBudget`: NVIDIA took half an hour for one of 477k words (a mesh shader with
/// thousands of group barriers) while every other compile waited behind it. Those of 380k
/// words took 40 s.
const LONG_GRAPHICS_WORDS: usize = 400 * 1024;

/// Whether the job, spooled or not, is a graphics pipeline for the lane of its own.
fn long_graphics(job: &Work) -> bool {
    let work = match job {
        Work::Spooled { work, .. } => work,
        work => work,
    };
    lane(matches!(work, Work::Graphics(_)), job.size()) == 2
}

/// The lane of a deferred module: ordinary, giant or long graphics.
fn lane(graphics: bool, words: usize) -> usize {
    if graphics && words > LONG_GRAPHICS_WORDS {
        2
    } else {
        usize::from(words > GIANT_WORDS)
    }
}

/// Whether this job's compute module goes to the out-of-process helper.
fn helper_bound(work: &Work) -> bool {
    helper_enabled() && compute_above(work, helper_words())
}

/// Whether the job, spooled or not, is a compute module of more than `words` words.
fn compute_above(job: &Work, words: usize) -> bool {
    let work = match job {
        Work::Spooled { work, .. } => work,
        work => work,
    };
    // a spooled job's inner `work` has its words written out: only `job` knows the size
    matches!(work, Work::Compute { .. } | Work::ComputeRaw { .. }) && job.size() > words
}

/// FNV-1a over the module's words and their count: the sidecar's key of a helper-compiled
/// module.
fn module_hash(words: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |b: u8| {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for w in words {
        for b in w.to_le_bytes() {
            mix(b);
        }
    }
    for b in (words.len() as u64).to_le_bytes() {
        mix(b);
    }
    h
}

/// The module hashes whose helper blob is in the persistent cache, loaded from the sidecar
/// file beside `pipelines.bin` (`<file>.helpers`, one u64 LE per line entry).
fn helper_sidecar() -> &'static Mutex<(HashSet<u64>, Option<std::path::PathBuf>)> {
    static S: std::sync::OnceLock<Mutex<(HashSet<u64>, Option<std::path::PathBuf>)>> =
        std::sync::OnceLock::new();
    S.get_or_init(|| {
        let file = super::pipecache::helper_module_file();
        let mut set = HashSet::default();
        if let Some(f) = &file {
            if let Ok(data) = std::fs::read(f) {
                for c in data.as_chunks::<8>().0 {
                    set.insert(u64::from_le_bytes(*c));
                }
            }
        }
        Mutex::new((set, file))
    })
}

fn helper_cache_contains(hash: u64) -> bool {
    helper_sidecar()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .0
        .contains(&hash)
}

fn helper_cache_record(hash: u64) {
    let mut g = helper_sidecar().lock().unwrap_or_else(|e| e.into_inner());
    if !g.0.insert(hash) {
        return;
    }
    if let Some(f) = &g.1 {
        let mut data = Vec::with_capacity(g.0.len() * 8);
        for h in &g.0 {
            data.extend_from_slice(&h.to_le_bytes());
        }
        let tmp = f.with_extension(format!("helpers.{}.tmp", std::process::id()));
        if std::fs::write(&tmp, &data)
            .and_then(|_| std::fs::rename(&tmp, f))
            .is_err()
        {
            log_once("the helper module sidecar could not be written".into());
        }
    }
}

/// Jobs at least this many words are named when the driver starts on them: a compile that
/// never ends is then the one with no "compiled in" line.
const LOG_COMPILE_WORDS: usize = 64 * 1024;

/// Names a large job before its compile, and dumps a graphics pipeline's modules where
/// `NATIV64_DUMP_MODULES` says (the helper path dumps its own compute modules).
fn log_large_compile(serial: u64, work: &mut Work) {
    let size = work.size();
    if size < LOG_COMPILE_WORDS {
        return;
    }
    let Work::Graphics(g) = work else {
        eprintln!("nativ64-gpu: compiling compute pipeline {serial} ({size} words)");
        return;
    };
    let dir = std::env::var_os("NATIV64_DUMP_MODULES").map(std::path::PathBuf::from);
    let first = if g.mesh { "mesh" } else { "vertex" };
    let stages = [
        (first, Some(&g.vs)),
        ("pixel", g.ps.as_ref()),
        ("rectangle", g.gs.as_ref()),
        ("amplification", g.task.as_ref()),
    ];
    let mut line = String::new();
    for (name, words) in stages {
        let Some(words) = words else { continue };
        let hash = module_hash(words);
        line += &format!(" {name} {hash:016x} {} words", words.len());
        if let Some(dir) = &dir {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            if let Err(e) = std::fs::write(dir.join(format!("{hash:016x}.spv")), bytes) {
                eprintln!("nativ64-gpu: NATIV64_DUMP_MODULES: {e}");
            }
        }
    }
    eprintln!("nativ64-gpu: compiling graphics pipeline {serial}:{line}");
}

/// The driver's compile of a deferred compute module (the worker thread).
fn compile_slow(job: &Slow) -> Result<vk::Pipeline, String> {
    let d = &job.device;
    let (words, required, full, samplers) = match &job.work {
        Work::Graphics(g) => return compile_graphics(g, d, job.cache),
        Work::Compute {
            words,
            required,
            full,
            samplers,
        } => (words, *required, *full, samplers),
        // translated by the worker just before, in `build_raw_compute`
        Work::ComputeRaw { .. } => unreachable!("a raw module is built by build_raw_compute"),
        Work::Spooled { .. } => unreachable!("a job is read back before it is compiled"),
    };
    compile_compute(
        d,
        job.cache,
        job.layout,
        words,
        required,
        full,
        samplers,
        job.helper_slot,
    )
}

/// The pipeline of a translated compute module, made on `d`: a module above the helper
/// threshold is compiled by the child process, and the pipeline is re-created here from the
/// child's cache blob (a driver cache hit costs no JIT and no host memory); any helper
/// failure falls back to the in-process compile. The static samplers of the layout's set 1
/// are passed to the child so that it builds the same descriptor layout.
// 8 args: the compile inputs are all needed here and grouping them would not read better at the call site.
#[allow(clippy::too_many_arguments)]
fn compile_compute(
    d: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    words: &[u32],
    required: u32,
    full: bool,
    samplers: &[crate::shader::resource::SamplerDesc],
    helper_slot: bool,
) -> Result<vk::Pipeline, String> {
    if words.len() > helper_words() && helper_enabled() {
        let hash = module_hash(words);
        eprintln!(
            "nativ64-gpu: helper module {hash:016x} words {}",
            words.len()
        );
        if let Some(dir) = std::env::var_os("NATIV64_DUMP_MODULES") {
            let p = std::path::Path::new(&dir).join(format!("{hash:016x}.spv"));
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            if let Err(e) = std::fs::write(&p, bytes) {
                eprintln!("nativ64-gpu: NATIV64_DUMP_MODULES: {e}");
            }
        }
        let stage = crate::compile_helper::Stage {
            device: d,
            cache,
            layout,
            words,
            required,
            full,
        };
        // a module whose helper blob reached the persistent cache is re-created from
        // that cache alone, no child process; the sidecar outlives the cache file
        // (a crash, a dropped or oversized cache), so only a real hit counts
        if helper_cache_contains(hash) {
            if let Some(p) = stage.cached() {
                return Ok(p);
            }
        }
        let why = match crate::compile_helper::compile_blob(
            driver_vendor(),
            words,
            required,
            full,
            samplers,
        ) {
            Ok((blob, rss_kib)) => {
                eprintln!(
                    "nativ64-gpu: helper compiled {hash:016x} words {}, child peak RSS {} MiB",
                    words.len(),
                    rss_kib >> 10
                );
                match stage.from_blob(&blob) {
                    Ok((p, hit)) => {
                        if hit {
                            helper_cache_record(hash);
                        } else {
                            log_once("the helper's blob was not a verified cache hit".into());
                        }
                        return Ok(p);
                    }
                    Err(e) => e,
                }
            }
            Err(ChildError::Failed(e)) => e,
            Err(ChildError::Killed(e)) => return Err(e),
        };
        log_once(format!(
            "compile helper failed ({why}); the module is compiled in process"
        ));
        // a worker that holds the helper's budget takes the in-process one too:
        // several giants must not compile in this process at once
        if helper_slot {
            let _fallback_permit = CompileBudget::acquire(words.len());
            return compile_compute_inprocess(d, cache, layout, words, required, full);
        }
    }
    compile_compute_inprocess(d, cache, layout, words, required, full)
}

/// The in-process driver compile of a translated compute module.
fn compile_compute_inprocess(
    d: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    words: &[u32],
    required: u32,
    full: bool,
) -> Result<vk::Pipeline, String> {
    // SAFETY: the module is destroyed before returning; the pipeline goes to its owner. The
    // device outlives the worker (`Pipelines` joins it before its own drop ends).
    unsafe {
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
            .map_err(|e| format!("vkCreateShaderModule: {e}"))?;
        let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(required);
        let mut stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        if full {
            stage_info =
                stage_info.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }
        if required != 0 {
            stage_info = stage_info.push_next(&mut size);
        }
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(layout);
        let made = d.create_compute_pipelines(cache, &[info], None);
        d.destroy_shader_module(module, None);
        match made {
            Ok(p) => Ok(p[0]),
            Err((_, e)) => Err(format!("vkCreateComputePipelines: {e}")),
        }
    }
}

/// A cached outcome and the batch it was last used in (the LRU stamp).
struct Entry {
    outcome: Outcome,
    /// The batch being recorded when the pipeline was last looked up or built.
    last_used: u64,
}

pub struct Pipelines<'g> {
    gpu: &'g Gpu,
    map: HashMap<Key, Entry>,
    /// Made on first use: one for the modules up to `GIANT_WORDS`, one for those above, one
    /// for the long graphics pipelines (`lane`), so
    /// that a module the driver takes ten minutes for holds back none of the others.
    worker: [Option<Worker>; 3],
    /// A compute module above this many words is made by the worker.
    async_words: usize,
    /// Milliseconds the replay thread has waited for the slow compiler so far.
    waited: u128,
    /// Serials evicted by the residency budget (to count their rebuilds).
    evicted: HashSet<u64>,
    /// Resident (built) SPIR-V words and pipeline count, kept up to date on every insert,
    /// drain and eviction, so `evict` skips its full scan when the budgets already fit.
    resident_words: usize,
    resident_count: usize,
    /// `done_through` of the last over-budget scan that found nothing eligible: until it
    /// moves, no entry can have become eligible, so the scan is skipped.
    known_empty_at: Option<u64>,
    /// Translation budget of one execute (`None`: unbounded), and the translation time spent
    /// by `get` since the last `prefetch` started.
    budget: Option<Duration>,
    spent: Duration,
}

impl<'g> Pipelines<'g> {
    /// Selected offline work must wait for its pipelines rather than skip pending builds.
    pub(super) fn synchronous(&mut self) {
        self.async_words = usize::MAX;
        self.budget = None;
    }

    /// Pipelines built or refused so far.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn new(gpu: &'g Gpu) -> Self {
        Pipelines {
            gpu,
            map: HashMap::default(),
            worker: [None, None, None],
            async_words: async_words(),
            waited: 0,
            evicted: HashSet::default(),
            resident_words: 0,
            resident_count: 0,
            known_empty_at: None,
            // `NATIV64_ASYNC_COMPILE=0` compiles everything on the replay thread: nothing
            // is deferred, whatever the translation time
            budget: translate_budget().filter(|_| async_words() != usize::MAX),
            spent: Duration::ZERO,
        }
    }

    /// Takes in what the slow compiler finished: a pending outcome becomes built (or failed).
    fn drain(&mut self) {
        loop {
            let done = self
                .worker
                .iter()
                .flatten()
                .find_map(|w| w.done.try_recv().ok());
            let Some(done) = done else { return };
            let serial = done.key.0;
            if done.ms >= 1000 || done.words >= ASYNC_WORDS {
                eprintln!(
                    "nativ64-gpu: slow pipeline {serial} compiled in {} ms ({} words, resident {:+} MiB)",
                    done.ms,
                    done.words,
                    done.grown >> 10
                );
            }
            if !matches!(
                self.map.get(&done.key).map(|e| &e.outcome),
                Some(Outcome::Pending(_))
            ) {
                // nobody waits for this pipeline: it is ours to destroy
                if let Ok(m) = &done.made {
                    if let Some(p) = m.pipeline() {
                        #[cfg(test)]
                        {
                            TEST_DESTROYS.fetch_add(1, Ordering::Relaxed);
                        }
                        // SAFETY: made by the worker, in no outcome; the queue never used it.
                        unsafe { self.gpu.device.destroy_pipeline(p, None) };
                    }
                }
                continue;
            }
            let Some(slot) = self.map.get_mut(&done.key) else {
                continue;
            };
            let Outcome::Pending(b) = &slot.outcome else {
                continue;
            };
            let b = b.clone();
            slot.last_used = self.gpu.pipeline_use_stamp();
            if done.raw {
                RAW_DEFERRED[usize::from(done.made.is_err())].fetch_add(1, Ordering::Relaxed);
            }
            slot.outcome = match done.made {
                Ok(DoneMade::Built(built)) => {
                    self.gpu.pipeline_added();
                    self.resident_words += built.words;
                    self.resident_count += 1;
                    Outcome::Built(built)
                }
                Ok(DoneMade::Pipeline(pipeline)) => {
                    self.gpu.pipeline_added();
                    self.resident_words += b.words;
                    self.resident_count += 1;
                    Outcome::Built(Built { pipeline, ..b })
                }
                Err(why) => {
                    log_once(format!("pipeline {serial} is not replayed: {why}"));
                    Outcome::Failed(why)
                }
            };
        }
    }

    /// Waits, within `wait_ms` and the run's total, for a pipeline the slow compiler has.
    fn wait_for(&mut self, key: &Key) {
        let each = u128::from(wait_ms());
        if each == 0
            || !matches!(
                self.map.get(key).map(|e| &e.outcome),
                Some(Outcome::Pending(_))
            )
        {
            return;
        }
        let _busy = nativ64::stall::busy();
        let t0 = Instant::now();
        while matches!(
            self.map.get(key).map(|e| &e.outcome),
            Some(Outcome::Pending(_))
        ) && t0.elapsed().as_millis() < each
            && self.waited + t0.elapsed().as_millis() < TOTAL_WAIT_MS
        {
            std::thread::sleep(Duration::from_millis(2));
            self.drain();
        }
        self.waited += t0.elapsed().as_millis();
    }

    /// The outcome of a build; a deferred compute module goes to the worker.
    fn settle(
        &mut self,
        key: &Key,
        pd: &PipelineData,
        rect: bool,
        made: Result<Made, String>,
    ) -> Outcome {
        match made {
            Ok(Made::Ready(b)) => outcome(pd, rect, Ok(b)),
            Ok(Made::DeferredRaw(bytes, env)) => {
                // a giant module deferred whole: no `Built` yet, the worker makes it; the
                // placeholder's fields are never read (a pending draw or dispatch is skipped)
                let b = Built {
                    pipeline: vk::Pipeline::null(),
                    mesh: false,
                    task: false,
                    layouts: Layouts {
                        layout: env.factory.plain_layout(),
                        set1: None,
                    },
                    rows: Vec::new(),
                    pointers: Vec::new(),
                    color: Vec::new(),
                    depth: None,
                    vertex_slots: Vec::new(),
                    strip_cut: false,
                    topology_type: 0,
                    topology: vk::PrimitiveTopology::POINT_LIST,
                    words: bytes.len() / 4,
                };
                let work = Work::ComputeRaw { bytes, env };
                let n = work.size();
                let lane = usize::from(n > GIANT_WORDS);
                if self.worker[lane].is_none() {
                    let threads = if lane == 1 {
                        parallel::workers().min(helper_threads())
                    } else if QUEUED[0].load(Ordering::Relaxed) > BURST_BACKLOG {
                        1
                    } else {
                        parallel::workers().min(4)
                    };
                    self.worker[lane] = Worker::spawn(threads);
                }
                let job = Slow {
                    helper_slot: false,
                    key: key.clone(),
                    work,
                    layout: vk::PipelineLayout::null(),
                    device: self.gpu.device.clone(),
                    cache: self.gpu.pipeline_cache(),
                };
                let sent = self.worker[lane].as_ref().is_some_and(|w| w.send(job));
                if sent {
                    eprintln!(
                        "nativ64-gpu: slow pipeline {} deferred whole to its own thread ({} raw words)",
                        pd.serial,
                        n
                    );
                    Outcome::Pending(b)
                } else {
                    outcome(
                        pd,
                        rect,
                        Err("the slow compile thread is not running".into()),
                    )
                }
            }
            Ok(Made::Deferred(b, work)) => {
                let n = work.size();
                let lane = lane(matches!(work, Work::Graphics(_)), n);
                if self.worker[lane].is_none() {
                    // the giants get several threads: their modules go to helper children
                    // bounded by the helper budget, so they compile in parallel; the rest
                    // share the spare cores, but one while a burst is queuing behind them
                    // (each driver compile holds hundreds of MB of host memory)
                    let threads = if lane == 2 {
                        1
                    } else if lane == 1 {
                        parallel::workers().min(helper_threads())
                    } else if QUEUED[0].load(Ordering::Relaxed) > BURST_BACKLOG {
                        1
                    } else {
                        parallel::workers().min(4)
                    };
                    self.worker[lane] = Worker::spawn(threads);
                }
                let job = Slow {
                    helper_slot: false,
                    key: key.clone(),
                    work,
                    layout: b.layouts.layout,
                    device: self.gpu.device.clone(),
                    cache: self.gpu.pipeline_cache(),
                };
                let sent = self.worker[lane].as_ref().is_some_and(|w| w.send(job));
                if sent {
                    if n >= ASYNC_WORDS {
                        eprintln!(
                            "nativ64-gpu: slow pipeline {} sent to its own thread ({n} words)",
                            pd.serial
                        );
                    }
                    Outcome::Pending(b)
                } else {
                    outcome(
                        pd,
                        rect,
                        Err("the slow compile thread is not running".into()),
                    )
                }
            }
            Err(why) => outcome(pd, rect, Err(why)),
        }
    }

    /// The outcome for `pd`, building it the first time. `rect` asks for the variant that
    /// completes rectangle lists with a geometry stage (`spirv::rect`). `formats` replaces the
    /// description's render target formats (DXGI, per slot, 0: keep) for a pipeline that is
    /// bound to a target of another format of the same family (sRGB against UNORM); empty keeps
    /// the description's.
    pub fn get(
        &mut self,
        bindless: &mut Bindless<'_>,
        samplers: &mut SamplerCache<'_>,
        pd: &PipelineData,
        rect: bool,
        formats: &[u32],
    ) -> &Outcome {
        let gpu = self.gpu;
        self.drain();
        let key = (pd.serial, rect, formats.to_vec(), gpu.subgroups.size);
        let stamp = gpu.pipeline_use_stamp();
        if !self.map.contains_key(&key) {
            // the title waits for this compile (`nativ64::stall`)
            let _busy = nativ64::stall::busy();
            let _step = profile::step(profile::Step::Pipeline);
            let t0 = Instant::now();
            let shared = Mutex::new((bindless, samplers));
            // a giant compute module is deferred whole: translating it here would stall the
            // frame for seconds (the title's pool-exhaustion window), so the worker translates
            // it and this thread only queues it, skipping the draw or dispatch meanwhile
            let built = match defer_compute(self.spent, self.budget, pd) {
                Some(raw) => {
                    let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                    Ok(Made::DeferredRaw(
                        raw.to_vec(),
                        Arc::new(build_env(gpu, g.0, injected(pd.serial))),
                    ))
                }
                None => {
                    let job = Job {
                        pd,
                        rect,
                        injected: injected(pd.serial),
                        async_words: self.async_words,
                    };
                    compile(gpu, &layouts_of(&shared), &job, formats)
                }
            };
            self.spent += t0.elapsed();
            profile::exec_add(profile::Exec::Pipelines, 1);
            profile::exec_since(profile::Exec::PipelineNs, t0);
            if self.evicted.remove(&pd.serial) {
                super::dxrender::stats::add(&super::dxrender::stats::PIPE_REBUILDS, 1);
            }
            let o = self.settle(&key, pd, rect, built);
            if let Outcome::Built(b) = &o {
                self.resident_words += b.words;
                self.resident_count += 1;
            }
            self.map.insert(
                key.clone(),
                Entry {
                    outcome: o,
                    last_used: stamp,
                },
            );
            self.wait_for(&key);
        } else if let Some(e) = self.map.get_mut(&key) {
            e.last_used = stamp;
        }
        // the pipeline just looked up is never evicted by its own lookup
        self.evict(Some(&key));
        &self.map[&key].outcome
    }

    /// Builds together, on several threads, those of `wanted` (pipeline, rectangle variant;
    /// the description's formats) that have no outcome yet, and returns when all have one.
    /// Translation and the driver's compile run side by side; the pipeline layouts, which
    /// the batch shares, are made one at a time.
    pub fn prefetch(
        &mut self,
        bindless: &mut Bindless<'_>,
        samplers: &mut SamplerCache<'_>,
        wanted: &[(&PipelineData, bool)],
    ) {
        let gpu = self.gpu;
        self.drain();
        self.spent = Duration::ZERO;
        let budget = self.budget;
        let budget_deferred = AtomicUsize::new(0);
        let async_words = self.async_words;
        let key = |pd: &PipelineData, rect| (pd.serial, rect, Vec::new(), gpu.subgroups.size);
        let mut seen = HashSet::default();
        let jobs: Vec<Job> = wanted
            .iter()
            .filter(|&&(pd, rect)| {
                !self.map.contains_key(&key(pd, rect)) && seen.insert((pd.serial, rect))
            })
            .map(|&(pd, rect)| Job {
                pd,
                rect,
                injected: injected(pd.serial),
                async_words,
            })
            .collect();
        if jobs.is_empty() {
            return;
        }
        // a cold cache holds the title up for tens of seconds here (`nativ64::stall`)
        let _busy = nativ64::stall::busy();
        let _step = profile::step(profile::Step::Pipeline);
        let t0 = Instant::now();
        // the trace names the one pipeline being built. With every compile deferred the batch
        // only translates, which holds little memory: several threads (a world's first frame
        // held the GPU thread 144 s translating 325 pipelines on one)
        let workers = if trace::enabled() {
            1
        } else if async_words == 0 {
            parallel::workers().min(TRANSLATE_THREADS)
        } else {
            parallel::workers().min(prefetch_cap())
        };
        let shared = Mutex::new((bindless, samplers));
        let layouts = layouts_of(&shared);
        let stamp = gpu.pipeline_use_stamp();
        let take = |job: &Job<'_>| {
            // a giant compute module is deferred whole, not translated here: this batch may
            // run on the replay thread, and translating a million-word module stalls the frame
            // past the batch's translation budget every remaining compute job is deferred too
            if let Some(raw) = defer_compute(t0.elapsed(), budget, job.pd) {
                if giant_raw(job.pd).is_none() {
                    budget_deferred.fetch_add(1, Ordering::Relaxed);
                }
                let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                return Ok(Made::DeferredRaw(
                    raw.to_vec(),
                    Arc::new(build_env(gpu, g.0, job.injected.clone())),
                ));
            }
            // a prefetch compile counts against the same in-flight budget as the slow lane's:
            // the world's first frames queue hundreds of modules and the batch used to add
            // unbounded driver-compiler memory on top of it. With every compile deferred this
            // thread only translates, and must not queue for the budget: a compile thread
            // holds it for as long as the driver takes (over ten minutes for one graphics
            // pipeline), and the replay thread froze behind it
            let _permit = (async_words != 0).then(|| CompileBudget::acquire(PREFETCH_WORDS));
            let began = Instant::now();
            let made = compile(gpu, &layouts, job, &[]);
            log_slow_translation(job.pd, began.elapsed());
            made
        };
        // a few jobs at a time, settled as they finish: their translated modules are freed (or
        // sent to the slow lane) before the next ones, instead of the whole batch's buffers
        // being held until the last one ends
        let chunk = if workers == 1 { 1 } else { workers * 4 };
        for jobs in jobs.chunks(chunk) {
            let built = parallel::map(jobs, workers, |job| take(job));
            for (job, built) in jobs.iter().zip(built) {
                let k = key(job.pd, job.rect);
                if self.evicted.remove(&job.pd.serial) {
                    super::dxrender::stats::add(&super::dxrender::stats::PIPE_REBUILDS, 1);
                }
                let o = self.settle(&k, job.pd, job.rect, built);
                if let Outcome::Built(b) = &o {
                    self.resident_words += b.words;
                    self.resident_count += 1;
                }
                self.map.insert(
                    k,
                    Entry {
                        outcome: o,
                        last_used: stamp,
                    },
                );
            }
        }
        profile::exec_add(profile::Exec::Pipelines, jobs.len() as u64);
        profile::exec_since(profile::Exec::PipelineNs, t0);
        let deferred = budget_deferred.load(Ordering::Relaxed);
        if deferred > 0 {
            eprintln!(
                "nativ64-gpu: translation budget: deferred {deferred} compute pipelines after {} ms \
                 (so far: {} built, {} failed of the deferred)",
                budget.map_or(0, |b| b.as_millis()),
                RAW_DEFERRED[0].load(Ordering::Relaxed),
                RAW_DEFERRED[1].load(Ordering::Relaxed)
            );
        }
        if t0.elapsed() >= profile::SLOW_EXECUTE {
            eprintln!(
                "nativ64-gpu: compiled {} pipelines on up to {workers} threads in {} ms",
                jobs.len(),
                t0.elapsed().as_millis()
            );
        }
        self.evict(None);
    }

    /// How many pipeline variants were successfully built.
    pub fn built(&self) -> usize {
        self.map
            .values()
            .filter(|e| matches!(e.outcome, Outcome::Built(_)))
            .count()
    }

    /// How many pipelines the slow compiler has not finished (tests).
    #[cfg(test)]
    pub fn pending(&self) -> usize {
        self.map
            .values()
            .filter(|e| matches!(e.outcome, Outcome::Pending(_)))
            .count()
    }

    /// Destroys resident pipelines past the budget, least-recently-used first, but only those
    /// whose last submission has finished on the GPU: never one still in flight. A destroyed
    /// pipeline is rebuilt on its next use (the pipeline cache makes that cheap). `protect` is
    /// the key of the lookup being served: it is never evicted by its own call.
    fn evict(&mut self, protect: Option<&Key>) {
        loop {
            let done = self.gpu.done_through();
            let rows = match evict_scan(
                &self.map,
                protect,
                self.resident_words,
                self.resident_count,
                done,
                self.known_empty_at,
            ) {
                Scan::Rows(rows) => rows,
                Scan::Fits | Scan::KnownEmpty => return,
            };
            let resident: Vec<(usize, u64, usize)> = rows
                .iter()
                .enumerate()
                .map(|(i, &(_, last, w))| (i, last, w))
                .collect();
            let picks = lru_evict(
                &resident,
                done,
                resident_words_budget(),
                resident_count_budget(),
            );
            if picks.is_empty() {
                // Nothing eligible at this `done_through`. Stamps only move forward and
                // `done_through` only moves forward, and an entry is eligible exactly when
                // `last_used < done`: so until `done_through` moves, no entry can have become
                // eligible (the protected key was just stamped above `done` by its lookup).
                self.known_empty_at = Some(done);
                return;
            }
            self.known_empty_at = None;
            // only the picked entries pay for a key clone
            let keys: Vec<Key> = picks.iter().map(|&i| rows[i].0.clone()).collect();
            drop(rows);
            for k in keys {
                let Some(e) = self.map.remove(&k) else {
                    continue;
                };
                self.evicted.insert(k.0);
                if let Outcome::Built(b) = e.outcome {
                    self.resident_words = self.resident_words.saturating_sub(b.words);
                    self.resident_count -= 1;
                    // SAFETY: its last submission has finished (`done_through`); it is in no
                    // command buffer still running.
                    unsafe { self.gpu.device.destroy_pipeline(b.pipeline, None) };
                }
                super::dxrender::stats::add(&super::dxrender::stats::PIPE_EVICTS, 1);
            }
        }
    }
}

/// What the eviction scan of the resident map found, or why it did not run.
enum Scan<'a> {
    /// The residency counters fit the budgets: nothing can be evicted, no entry is visited.
    Fits,
    /// A scan at this same `done_through` already found nothing eligible: no entry is
    /// visited again until `done_through` moves.
    KnownEmpty,
    /// The resident rows `(key, last_used, words)`. Keys are borrowed, not cloned: only the
    /// picked ones are cloned, by `evict`.
    Rows(Vec<(&'a Key, u64, usize)>),
}

/// The scan of the resident map `evict` would do. Same rows as before; the keys are only
/// borrowed so that entries that are not picked never pay for a clone.
fn evict_scan<'a>(
    map: &'a HashMap<Key, Entry>,
    protect: Option<&Key>,
    resident_words: usize,
    resident_count: usize,
    done: u64,
    known_empty_at: Option<u64>,
) -> Scan<'a> {
    if resident_words <= resident_words_budget() && resident_count <= resident_count_budget() {
        return Scan::Fits;
    }
    if known_empty_at == Some(done) {
        return Scan::KnownEmpty;
    }
    #[cfg(test)]
    TEST_EVICT_SCAN_ITEMS.fetch_add(map.len(), Ordering::Relaxed);
    let rows = map
        .iter()
        .filter(|(k, _)| Some(*k) != protect)
        .filter_map(|(k, e)| match &e.outcome {
            Outcome::Built(b) => Some((k, e.last_used, b.words)),
            _ => None,
        })
        .collect();
    Scan::Rows(rows)
}

/// Of the resident pipelines `(index, last_used, words)`, the indices to destroy to fit the
/// budgets: least-recently-used first among those whose last submission has finished
/// (`last_used <= done`); never one still in flight. Empty when nothing eligible, whatever
/// the budget.
fn lru_evict(
    resident: &[(usize, u64, usize)],
    done: u64,
    words_budget: usize,
    count_budget: usize,
) -> Vec<usize> {
    let mut words: usize = resident.iter().map(|r| r.2).sum();
    let mut count = resident.len();
    // Eligible: strictly older than the newest finished batch. A pipeline looked up while
    // its batch is being recorded is stamped with the previous batch number, which may
    // already be done; `<` keeps it (it is in the command buffer being filled) until the
    // batch it was bound into has finished.
    let mut eligible: Vec<(u64, usize, usize)> = resident
        .iter()
        .filter(|r| r.1 < done)
        .map(|&(i, last, w)| (last, w, i))
        .collect();
    eligible.sort_by_key(|e| e.0);
    let mut picks = Vec::new();
    for (last, w, i) in eligible {
        let _ = last;
        if words <= words_budget && count <= count_budget {
            break;
        }
        picks.push(i);
        words = words.saturating_sub(w);
        count -= 1;
    }
    picks
}

/// The residency budget in SPIR-V words (`NATIV64_PIPELINE_WORDS`, default 4M): the driver's
/// resident memory for pipelines grows with the modules' size, and 2546 never-released
/// pipelines took it to 7.5G.
fn resident_words_budget() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        std::env::var("NATIV64_PIPELINE_WORDS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4 * 1024 * 1024)
    })
}

/// The residency budget in pipelines (`NATIV64_PIPELINE_COUNT`, default 1024).
fn resident_count_budget() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        std::env::var("NATIV64_PIPELINE_COUNT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1024)
    })
}

impl Drop for Pipelines<'_> {
    fn drop(&mut self) {
        // queued jobs are dropped, the one in flight ends, and what it made is ours to destroy
        for w in self.worker.iter_mut().flatten() {
            w.stop.store(true, Ordering::Release);
            w.queue.jobs.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
            w.queue.wake.notify_all();
        }
        // a driver compile cannot be interrupted (over ten minutes for a giant module): wait a
        // bounded time for all of them, then leave the rest to end alone. They still use the
        // device, the pipeline cache and the layouts, so the `Gpu` and the `Bindless` keep them
        // (`Gpu::abandon`): the process is leaving, the OS reclaims them.
        let limit = join_limit();
        let t0 = Instant::now();
        for w in self.worker.iter_mut().flatten() {
            if !join_within(&mut w.threads, limit.saturating_sub(t0.elapsed())) {
                eprintln!("nativ64-gpu: a slow compile is still running, left to end alone");
                self.gpu.abandon();
            }
        }
        self.drain();
        for e in self.map.values() {
            if let Outcome::Built(b) = &e.outcome {
                // SAFETY: built by us; the queue is idle when the backend drops.
                unsafe { self.gpu.device.destroy_pipeline(b.pipeline, None) };
            }
        }
    }
}

/// How long `Pipelines::drop` waits for the slow compilers (`NATIV64_ASYNC_JOIN_MS`, 3 s).
fn join_limit() -> Duration {
    join_limit_of(std::env::var("NATIV64_ASYNC_JOIN_MS").ok().as_deref())
}

fn join_limit_of(value: Option<&str>) -> Duration {
    let ms = value.and_then(|v| v.trim().parse().ok()).unwrap_or(3000);
    Duration::from_millis(ms)
}

/// Joins the threads that end within `limit`; false when some still run (they stay in `threads`).
fn join_within(threads: &mut Vec<JoinHandle<()>>, limit: Duration) -> bool {
    let t0 = Instant::now();
    loop {
        let (done, running): (Vec<_>, Vec<_>) = threads.drain(..).partition(|t| t.is_finished());
        *threads = running;
        for t in done {
            let _ = t.join();
        }
        if threads.is_empty() {
            return true;
        }
        if t0.elapsed() >= limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// One pipeline to build.
struct Job<'a> {
    pd: &'a PipelineData,
    rect: bool,
    /// A compute module above this many words is deferred to the slow compiler.
    async_words: usize,
    /// Taken on the replay thread: the tests' injected modules are its own.
    injected: Option<Injected>,
}

/// Makes the pipeline layout of a list of static samplers, from any thread of a batch.
type LayoutsOf<'a> = dyn Fn(&[SamplerDesc]) -> Result<Layouts, String> + Sync + 'a;

fn layouts_of<'a, 'b, 'c, 'g, 'h>(
    shared: &'a Mutex<(&'b mut Bindless<'g>, &'c mut SamplerCache<'h>)>,
) -> impl Fn(&[SamplerDesc]) -> Result<Layouts, String> + Sync + use<'a, 'b, 'c, 'g, 'h> {
    move |statics| {
        let mut both = shared.lock().unwrap_or_else(|e| e.into_inner());
        let (bindless, samplers) = &mut *both;
        bindless.layouts(statics, samplers)
    }
}

/// Builds one job, traced and timed (any thread).
fn compile(
    gpu: &Gpu,
    layouts: &LayoutsOf<'_>,
    job: &Job<'_>,
    formats: &[u32],
) -> Result<Made, String> {
    let t0 = Instant::now();
    trace::begin(job.pd, job.rect, formats);
    let built = build(
        gpu,
        layouts,
        job.pd,
        job.rect,
        formats,
        job.injected.as_ref(),
        job.async_words,
    );
    trace::end(job.pd, t0.elapsed());
    built
}

/// What is kept of a build; a refusal is logged.
fn outcome(pd: &PipelineData, rect: bool, built: Result<Built, String>) -> Outcome {
    match built {
        Ok(b) => Outcome::Built(b),
        Err(why) => {
            let kind = if rect { " as a rectangle list" } else { "" };
            let tag = if pd.stages.iter().any(|s| s.name == "amplification") {
                " [amplification+mesh]"
            } else if pd.stages.iter().any(|s| s.name == "mesh") {
                " [mesh]"
            } else {
                ""
            };
            log_once(format!(
                "pipeline {}{tag} is not replayed{kind}: {why}",
                pd.serial
            ));
            Outcome::Failed(why)
        }
    }
}

/// What a pipeline creation is doing, for one that never returns: `NATIV64_PIPELINE_TRACE=<dir>`
/// keeps `<dir>/pending.txt` naming the pipeline being built (serial, stage blob hashes as
/// `NATIV64_DUMP_SHADERS` names them, phase) and writes each module handed to the driver as
/// `<dir>/<serial>-<stage>.spv`. A creation over a second is logged whatever the switch.
mod trace {
    use super::PipelineData;
    use crate::shader::fnv1a64;
    use std::fmt::Write as _;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    pub fn enabled() -> bool {
        dir().is_some()
    }

    fn dir() -> Option<PathBuf> {
        std::env::var_os("NATIV64_PIPELINE_TRACE").map(PathBuf::from)
    }

    fn note(line: &str, append: bool) {
        let Some(dir) = dir() else { return };
        let _ = std::fs::create_dir_all(&dir);
        let file = dir.join("pending.txt");
        let _ = if append {
            use std::io::Write as _;
            std::fs::OpenOptions::new()
                .append(true)
                .open(&file)
                .and_then(|mut f| f.write_all(line.as_bytes()))
        } else {
            std::fs::write(&file, line)
        };
    }

    /// What `CLOCK` holds: when the build began, when its modules reached the driver, their
    /// size in words, and the resident memory it began with (KiB).
    type Clock = (Instant, Option<Instant>, usize, u64);

    thread_local! {
        /// The pipeline being built on this thread: when it began, when its modules were
        /// handed to the driver, their size in words, and the resident memory it began with.
        static CLOCK: std::cell::Cell<Option<Clock>> =
            const { std::cell::Cell::new(None) };
    }

    /// The process's `VmRSS` and `VmHWM` in KiB (zero where unreadable).
    fn memory() -> (u64, u64) {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let field = |name: &str| {
            status
                .lines()
                .find_map(|l| l.strip_prefix(name))
                .and_then(|v| v.trim().trim_end_matches("kB").trim().parse().ok())
                .unwrap_or(0)
        };
        (field("VmRSS:"), field("VmHWM:"))
    }

    pub fn begin(pd: &PipelineData, rect: bool, formats: &[u32]) {
        if dir().is_none() {
            return;
        }
        CLOCK.with(|c| c.set(Some((Instant::now(), None, 0, memory().0))));
        let mut line = format!("pipeline {} rect {rect} formats {formats:?}", pd.serial);
        for s in &pd.stages {
            let _ = write!(line, " {} {:016x}", s.name, fnv1a64(&s.bytes));
        }
        line.push_str("\nphase translate\n");
        note(&line, false);
    }

    /// Writes the modules about to be handed to the driver.
    pub fn driver(pd: &PipelineData, modules: &[(&str, &[u32])]) {
        let Some(dir) = dir() else { return };
        let words_total: usize = modules.iter().map(|(_, w)| w.len()).sum();
        CLOCK.with(|c| {
            if let Some((t0, _, _, rss)) = c.get() {
                c.set(Some((t0, Some(Instant::now()), words_total, rss)));
            }
        });
        for (what, words) in modules {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(dir.join(format!("{}-{what}.spv", pd.serial)), bytes);
        }
        note("phase driver\n", true);
    }

    pub fn end(pd: &PipelineData, took: Duration) {
        note(&format!("phase done in {} ms\n", took.as_millis()), true);
        if let Some((t0, driver, words, rss)) = CLOCK.with(|c| c.take()) {
            let translated = driver.map_or(took, |d| d.duration_since(t0));
            let (now, peak) = memory();
            let mut line = format!(
                "pipeline {} translate {} ms driver {} ms spirv {} words rss {:+} KiB peak {} KiB",
                pd.serial,
                translated.as_millis(),
                took.saturating_sub(translated).as_millis(),
                words,
                now as i64 - rss as i64,
                peak
            );
            for s in &pd.stages {
                let _ = write!(line, " {} {:016x}", s.name, fnv1a64(&s.bytes));
            }
            line.push('\n');
            if let Some(dir) = dir() {
                use std::io::Write as _;
                let _ = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(dir.join("times.txt"))
                    .and_then(|mut f| f.write_all(line.as_bytes()));
            }
        }
        if took >= Duration::from_secs(1) {
            eprintln!(
                "nativ64-gpu: slow pipeline {}: {} ms",
                pd.serial,
                took.as_millis()
            );
        }
    }
}

/// The largest SPIR-V module handed to the driver, in words (8 MiB). The NVIDIA compiler
/// did not finish a 22 MB module (a compute program of 333 KB of native code) in ten
/// minutes, holding its execute (and the title) the whole time; the upscaler's three wave64
/// passes that write and read its flags are 4.9 to 7.6 MiB and take 40 to 70 seconds
/// on their first compilation (subsequent runs use the pipeline cache). RADV is no faster:
/// a 7 MB compute module (1.74M words) took 7 min 14 s on an RX 6950 XT without a cache, and
/// a 9.3 MB one did not finish in 10 minutes (`compile_time_of_a_module`). Bigger compute
/// modules (up to `MAX_ASYNC_MODULE_WORDS`) are compiled off the replay thread.
const MAX_MODULE_WORDS: usize = 2 << 20;

/// The most words RADV is given (AMD vendor id), below `MAX_MODULE_WORDS`: its compiler spent
/// 348 s on a 1.74M-word compute module and then segfaulted compiling the next one (a
/// 1.74M-word module of the capture replay, RX 6950 XT). Every other module of the capture
/// is under 190k words, so the cap only turns away the giants.
const AMD_MODULE_WORDS: usize = GIANT_WORDS;

static DRIVER_MODULE_WORDS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(MAX_MODULE_WORDS);

/// The vendor of the device in use, recorded with the module cap.
static DRIVER_VENDOR: AtomicU32 = AtomicU32::new(0);

/// Records the module cap of the device in use (`vendor_id` from its properties).
/// `NATIV64_MODULE_WORDS` can only lower it: a run that must stay inside a memory cap
/// refuses the giant modules whose driver compile alone would exceed it.
pub(super) fn set_driver_vendor(vendor_id: u32) {
    let lowered = std::env::var("NATIV64_MODULE_WORDS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(usize::MAX);
    DRIVER_MODULE_WORDS.store(
        cap_of_vendor(vendor_id).min(lowered),
        std::sync::atomic::Ordering::Relaxed,
    );
    DRIVER_VENDOR.store(vendor_id, std::sync::atomic::Ordering::Relaxed);
}

/// The vendor of the device in use (0 before one is opened).
fn driver_vendor() -> u32 {
    DRIVER_VENDOR.load(std::sync::atomic::Ordering::Relaxed)
}

/// A compute module above this many words (512 KiB) is compiled by the out-of-process
/// helper when it is enabled: the child process pays the driver compile's host memory, the
/// parent re-creates the pipeline from the child's cache blob. `NATIV64_COMPILE_HELPER_WORDS`.
const HELPER_WORDS: usize = 128 * 1024;

fn helper_words() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("NATIV64_COMPILE_HELPER_WORDS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(HELPER_WORDS)
    })
}

/// On NVIDIA by default; `NATIV64_COMPILE_HELPER=0` disables it, `=1` forces it on any vendor.
fn helper_enabled() -> bool {
    match std::env::var("NATIV64_COMPILE_HELPER").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => driver_vendor() == 0x10DE,
    }
}

fn cap_of_vendor(vendor_id: u32) -> usize {
    if vendor_id == 0x1002 {
        AMD_MODULE_WORDS
    } else {
        MAX_MODULE_WORDS
    }
}

/// `MAX_MODULE_WORDS`, or the lower cap of the driver in use.
fn module_cap() -> usize {
    // Unit tests share the process with GPU tests that record their device's vendor: keep
    // the size tests independent of the machine.
    if cfg!(test) {
        return MAX_MODULE_WORDS;
    }
    DRIVER_MODULE_WORDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// A compute module above this many words (1 MiB) is compiled by the slow compiler thread
/// (`Worker`), its dispatches skipped until it is done.
const ASYNC_WORDS: usize = 256 * 1024;

/// A deferred module above this many words (4 MiB) has a slow compiler thread of its own:
/// RADV took 7 min for one of 1.74M words.
const GIANT_WORDS: usize = 1 << 20;

/// The largest compute module the slow compiler may be given on request, in words (12 MiB).
/// It is not the default: the driver's compiler held about 10 GB of host memory for each
/// module between 2M and 3M words (a replay of the world's frame went from 0.9 to 11.7 GB
/// and the title runs were killed for lack of memory), so by default a deferred module has
/// the cap of a synchronous one (`MAX_MODULE_WORDS`).
const MAX_ASYNC_MODULE_WORDS: usize = 3 << 20;

/// The largest module given to the slow compiler: `MAX_MODULE_WORDS`, or what
/// `NATIV64_ASYNC_MODULE_WORDS` says (up to `MAX_ASYNC_MODULE_WORDS`).
fn max_async_words() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("NATIV64_ASYNC_MODULE_WORDS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(MAX_MODULE_WORDS, |n| n.min(MAX_ASYNC_MODULE_WORDS))
    })
}

/// The cap of a deferred module under a driver cap of `driver`: the opt-in allowance as is,
/// except on a driver capped below `MAX_MODULE_WORDS` (AMD), where it never exceeds that cap.
fn async_cap(driver: usize, allowance: usize) -> usize {
    if driver < MAX_MODULE_WORDS {
        allowance.min(driver)
    } else {
        allowance
    }
}

/// Bound translation too, before a refused module can reach driver compilation.
/// Graphics keep their final combined cap; an opted-in asynchronous compute module
/// may use the larger allowance, so do not abort it at the synchronous threshold.
pub(super) fn max_translation_words() -> usize {
    if async_words() == usize::MAX {
        module_cap()
    } else {
        module_cap().max(async_cap(module_cap(), max_async_words()))
    }
}

#[cfg(test)]
thread_local! {
    /// The threshold of `ASYNC_WORDS` that the `Pipelines` made by this thread start with.
    pub(super) static TEST_ASYNC_WORDS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(ASYNC_WORDS) };
}

#[cfg(test)]
fn async_words() -> usize {
    TEST_ASYNC_WORDS.with(|c| c.get())
}

/// Every pipeline compiles off the replay thread by default (a threshold of 0 words: all
/// modules are deferred, graphics ones included); a draw or dispatch whose pipeline is not
/// ready is skipped. `NATIV64_ASYNC_COMPILE=0` restores the old behaviour: no module is
/// deferred and the compile stays on the replay thread under `MAX_MODULE_WORDS`.
#[cfg(not(test))]
fn async_words() -> usize {
    match std::env::var("NATIV64_ASYNC_COMPILE").as_deref() {
        Ok("0") => usize::MAX,
        Ok("1") | Err(_) => 0,
        Ok(_) => ASYNC_WORDS,
    }
}

/// How long the replay thread may wait for a pipeline it just sent to the slow compiler, in
/// milliseconds (`NATIV64_PIPELINE_WAIT_MS`, 0 by default: never wait), and the total it may
/// wait over the run.
fn wait_ms() -> u64 {
    std::env::var("NATIV64_PIPELINE_WAIT_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

/// The most the replay thread waits for pipelines in all over a run.
const TOTAL_WAIT_MS: u128 = 10_000;

/// Refuses a pipeline whose modules the driver would take too long to compile.
fn fits_the_driver(modules: &[(&str, &[u32])]) -> Result<(), String> {
    fits(modules, module_cap())
}

/// Refuses a module (or modules in all) above `cap` words.
fn fits(modules: &[(&str, &[u32])], cap: usize) -> Result<(), String> {
    match modules.iter().find(|(_, w)| w.len() > cap) {
        Some((what, w)) => Err(format!(
            "the {what} module is {:.1} MiB of SPIR-V, above the {} MiB the driver is given",
            (w.len() * 4) as f64 / f64::from(1 << 20),
            (cap * 4) >> 20
        )),
        None => {
            let total = modules
                .iter()
                .fold(0usize, |n, (_, w)| n.saturating_add(w.len()));
            if total > cap {
                return Err(format!(
                    "the pipeline modules total {:.1} MiB of SPIR-V, above the {} MiB the driver is given",
                    total as f64 * 4.0 / f64::from(1 << 20),
                    (cap * 4) >> 20
                ));
            }
            Ok(())
        }
    }
}

fn stage<'a>(pd: &'a PipelineData, name: &str) -> Option<&'a [u8]> {
    pd.stages
        .iter()
        .find(|s| s.name == name)
        .map(|s| &s.bytes[..])
}

/// What the shaders of a pipeline read through the descriptors of the resource heap.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeapReads {
    /// A stage reads the resource heap directly (a layout row of type 5): any descriptor of the
    /// heap can be read, by an index the shader computes.
    pub whole: bool,
    /// The shader resource and unordered access views read through a root table: root
    /// parameter, slot in the table (the used row's table dword / 8: slots are 32 bytes) and
    /// whether it is an array (a stride), whose length is not known.
    pub views: Vec<(u32, u32, bool)>,
}

/// The `HeapReads` of the stages of `pd`; what a stage that does not parse reads is not listed
/// (the pipeline is not replayed).
pub fn heap_reads(pd: &PipelineData) -> HeapReads {
    let mut out = HeapReads::default();
    for name in ["vertex", "pixel", "compute", "mesh", "amplification"] {
        let Some(r) = stage(pd, name)
            .and_then(|b| parse_stage(b, name).ok())
            .and_then(|s| s.record().cloned())
        else {
            continue;
        };
        out.whole |= r.layout.iter().any(|l| l.root_type == 5);
        // shader resource views (kind 0) and unordered access views (kind 3, compute)
        for u in r
            .used
            .iter()
            .filter(|u| matches!(u.kind, 0 | 3) && u.root_type == 3)
        {
            let v = (u32::from(u.root_slot), u.table_offset / 8, u.stride != 0);
            if !out.views.contains(&v) {
                out.views.push(v);
            }
        }
    }
    out
}

fn blend_factor(f: u32) -> Result<vk::BlendFactor, String> {
    use vk::BlendFactor as B;
    Ok(match f {
        1 => B::ZERO,
        2 => B::ONE,
        3 => B::SRC_COLOR,
        4 => B::ONE_MINUS_SRC_COLOR,
        5 => B::SRC_ALPHA,
        6 => B::ONE_MINUS_SRC_ALPHA,
        7 => B::DST_ALPHA,
        8 => B::ONE_MINUS_DST_ALPHA,
        9 => B::DST_COLOR,
        10 => B::ONE_MINUS_DST_COLOR,
        11 => B::SRC_ALPHA_SATURATE,
        14 => B::CONSTANT_COLOR,
        15 => B::ONE_MINUS_CONSTANT_COLOR,
        // D3D12_BLEND values, not the CB_BLEND hardware encoding (whose SRC1 starts at 15).
        16 => B::SRC1_COLOR,
        17 => B::ONE_MINUS_SRC1_COLOR,
        18 => B::SRC1_ALPHA,
        19 => B::ONE_MINUS_SRC1_ALPHA,
        20 => B::CONSTANT_ALPHA,
        21 => B::ONE_MINUS_CONSTANT_ALPHA,
        _ => return Err(format!("blend factor {f}")),
    })
}

/// Dual-source mode changes the meaning of the PS's MRT1 export. Only effective, enabled
/// blend state counts; D3D12 supports this mode on target 0 alone.
fn dual_source(f: &FixedState, formats: &[u32], supported: bool) -> Result<bool, String> {
    let dual = formats.iter().enumerate().any(|(i, &format)| {
        let b = target_blend(f, i, format);
        b.enable
            && [b.src, b.dst, b.src_alpha, b.dst_alpha]
                .iter()
                .any(|v| (16..=19).contains(v))
    });
    if dual && !supported {
        return Err("dual-source blending needs dualSrcBlend, which this device lacks".into());
    }
    if dual && formats.len() != 1 {
        return Err("dual-source blending needs a single color target at slot 0".into());
    }
    Ok(dual)
}

fn blend_op(o: u32) -> Result<vk::BlendOp, String> {
    Ok(match o {
        1 => vk::BlendOp::ADD,
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => return Err(format!("blend operation {o}")),
    })
}

/// The blend state of an A8_UNORM target (stored as R8): the alpha factors and operation act on
/// the one stored channel, and only the alpha write bit counts (red in the image).
fn a8_blend(b: &Blend) -> Blend {
    let mut a = *b;
    a.src = b.src_alpha;
    a.dst = b.dst_alpha;
    a.op = b.op_alpha;
    a.write_mask = (b.write_mask >> 3) & 1;
    a
}

/// The blend state of a target without alpha held in a format with one (B8G8R8X8, DXGI 88 and
/// 93, and R9G9B9E5): destination alpha is the constant one the title reads
/// back, so its factors become ONE / ZERO.
fn x8_blend(b: &Blend) -> Blend {
    let one = |f: u32| match f {
        7 => 2,
        8 => 1,
        f => f,
    };
    let mut x = *b;
    x.src = one(b.src);
    x.dst = one(b.dst);
    x.src_alpha = one(b.src_alpha);
    x.dst_alpha = one(b.dst_alpha);
    x
}

/// The effective blend state, including formats which cannot blend. Apply this before
/// detecting dual-source mode too: ignored SRC1 factors must not change the PS interface.
fn target_blend(f: &FixedState, slot: usize, format: u32) -> Blend {
    let b = f.targets[if f.independent_blend { slot } else { 0 }];
    if io::dxgi_class(format) != io::Class::Float {
        Blend { enable: false, ..b }
    } else if io::a8_target(format) {
        a8_blend(&b)
    } else if matches!(format, 67 | 88 | 92 | 93) {
        // no alpha in the title's format (67 is held with one, `rgb9e5`)
        x8_blend(&b)
    } else {
        b
    }
}

fn attachment(b: &Blend) -> Result<vk::PipelineColorBlendAttachmentState, String> {
    if b.logic_enable {
        return Err("a blend logic operation".into());
    }
    let mut a = vk::PipelineColorBlendAttachmentState::default().color_write_mask(
        vk::ColorComponentFlags::from_raw(u32::from(b.write_mask & 0xf)),
    );
    if b.enable {
        a = a
            .blend_enable(true)
            .src_color_blend_factor(blend_factor(b.src)?)
            .dst_color_blend_factor(blend_factor(b.dst)?)
            .color_blend_op(blend_op(b.op)?)
            .src_alpha_blend_factor(blend_factor(b.src_alpha)?)
            .dst_alpha_blend_factor(blend_factor(b.dst_alpha)?)
            .alpha_blend_op(blend_op(b.op_alpha)?);
    }
    Ok(a)
}

fn compare(f: u32) -> vk::CompareOp {
    vk::CompareOp::from_raw((f.clamp(1, 8) - 1) as i32)
}

fn stencil_op(f: &StencilFace, read: u8, write: u8) -> vk::StencilOpState {
    let op = |o: u32| vk::StencilOp::from_raw((o.clamp(1, 8) - 1) as i32);
    vk::StencilOpState::default()
        .fail_op(op(f.fail))
        .depth_fail_op(op(f.depth_fail))
        .pass_op(op(f.pass))
        .compare_op(compare(f.func))
        .compare_mask(u32::from(read))
        .write_mask(u32::from(write))
}

/// The Vulkan topology class of `PrimitiveTopologyType`: the list topology of its class.
fn topology(kind: u32) -> Result<vk::PrimitiveTopology, String> {
    match kind {
        1 => Ok(vk::PrimitiveTopology::POINT_LIST),
        2 => Ok(vk::PrimitiveTopology::LINE_LIST),
        3 | 0 => Ok(vk::PrimitiveTopology::TRIANGLE_LIST),
        // The console's rectangle, line loop, quad and quad strip values reach this field in
        // some streams (19 seen): triangle class, the draw decides what its list topology means.
        17..=20 => Ok(vk::PrimitiveTopology::TRIANGLE_LIST),
        _ => Err(format!("topology type {kind} (patches)")),
    }
}

/// The Vulkan topology of a `D3D_PRIMITIVE_TOPOLOGY`, if it has one without a geometry stage.
pub fn dynamic_topology(t: u32) -> Option<vk::PrimitiveTopology> {
    use vk::PrimitiveTopology as T;
    Some(match t {
        1 => T::POINT_LIST,
        2 => T::LINE_LIST,
        3 => T::LINE_STRIP,
        4 => T::TRIANGLE_LIST,
        5 => T::TRIANGLE_STRIP,
        6 => T::TRIANGLE_FAN,
        _ => return None,
    })
}

/// Whether `t` restarts on the index buffer's cut value.
pub fn is_strip(t: vk::PrimitiveTopology) -> bool {
    matches!(
        t,
        vk::PrimitiveTopology::LINE_STRIP
            | vk::PrimitiveTopology::TRIANGLE_STRIP
            | vk::PrimitiveTopology::TRIANGLE_FAN
    )
}

fn parse_stage(bytes: &[u8], what: &str) -> Result<ParsedShader, String> {
    parse(bytes).map_err(|e| format!("the {what} blob: {e}"))
}

/// Whole-heap pixel modules made with early depth tests, and those with the feedback marks but
/// without (a discard, a write, a depth output or `NATIV64_FEEDBACK_EARLY=0`); for the frame line.
pub(super) static FEEDBACK_EARLY: AtomicU64 = AtomicU64::new(0);
pub(super) static FEEDBACK_LATE: AtomicU64 = AtomicU64::new(0);
/// The late ones by reason: a discard, a depth or stencil export, otherwise a memory write.
pub(super) static FEEDBACK_LATE_DISCARD: AtomicU64 = AtomicU64::new(0);
pub(super) static FEEDBACK_LATE_DEPTH: AtomicU64 = AtomicU64::new(0);
pub(super) static FEEDBACK_LATE_WRITE: AtomicU64 = AtomicU64::new(0);

const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_ATOMIC_EXCHANGE: u32 = 229;
const OP_KILL: u32 = 252;
const OP_TERMINATE_INVOCATION: u32 = 4416;
const OP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5380;
const MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
const MODE_DEPTH_REPLACING: u32 = 12;
const MODE_DEPTH_GREATER: u32 = 14;
const MODE_DEPTH_LESS: u32 = 15;
const MODE_DEPTH_UNCHANGED: u32 = 16;
const MODE_STENCIL_REF_REPLACING: u32 = 5027;
const MODEL_FRAGMENT: u32 = 4;

/// `NATIV64_FEEDBACK_EARLY`: unset keeps the modules as made; `0` strips their
/// `EarlyFragmentTests` to time the late depth tests the marks would otherwise force; `all`
/// (debug, timing only: a discarding shader may render wrong) adds `EarlyFragmentTests` to every
/// marked module that can take it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FeedbackEarly {
    On,
    Off,
    All,
}

impl FeedbackEarly {
    fn parse(v: Option<&str>) -> Self {
        match v {
            Some("0") => Self::Off,
            Some("all") => Self::All,
            _ => Self::On,
        }
    }

    fn get() -> Self {
        static MODE: std::sync::OnceLock<FeedbackEarly> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| Self::parse(std::env::var("NATIV64_FEEDBACK_EARLY").ok().as_deref()))
    }
}

/// `words` without every `OpExecutionMode <id> EarlyFragmentTests` (a copy).
fn without_early_tests(words: &[u32]) -> Vec<u32> {
    let mut out = words[..words.len().min(5)].to_vec();
    let mut at = 5;
    while at < words.len() {
        let n = ((words[at] >> 16) as usize).max(1).min(words.len() - at);
        let early = words[at] & 0xffff == OP_EXECUTION_MODE
            && n >= 3
            && words[at + 2] == MODE_EARLY_FRAGMENT_TESTS;
        if !early {
            out.extend_from_slice(&words[at..at + n]);
        }
        at += n;
    }
    out
}

/// What a pixel module's words say about its feedback marks and depth tests.
#[derive(Default)]
struct PixelScan {
    early: bool,
    marked: bool,
    discards: bool,
    /// A depth or stencil reference export, which forbids early tests.
    exports: bool,
    /// The fragment entry point's id and the word index just after the last `OpEntryPoint`.
    entry: Option<u32>,
    after_entries: usize,
}

fn scan_pixel(words: &[u32]) -> PixelScan {
    let mut s = PixelScan::default();
    let mut at = 5;
    while at < words.len() {
        let n = ((words[at] >> 16) as usize).max(1);
        match words[at] & 0xffff {
            OP_ENTRY_POINT => {
                if s.entry.is_none() && words.get(at + 1) == Some(&MODEL_FRAGMENT) {
                    s.entry = words.get(at + 2).copied();
                }
                s.after_entries = (at + n).min(words.len());
            }
            OP_EXECUTION_MODE => match words.get(at + 2).copied() {
                Some(MODE_EARLY_FRAGMENT_TESTS) => s.early = true,
                Some(
                    MODE_DEPTH_REPLACING
                    | MODE_DEPTH_GREATER
                    | MODE_DEPTH_LESS
                    | MODE_DEPTH_UNCHANGED
                    | MODE_STENCIL_REF_REPLACING,
                ) => s.exports = true,
                _ => {}
            },
            OP_ATOMIC_EXCHANGE => s.marked = true,
            OP_KILL | OP_TERMINATE_INVOCATION | OP_DEMOTE_TO_HELPER_INVOCATION => s.discards = true,
            _ => {}
        }
        at += n;
    }
    s
}

/// `words` with `OpExecutionMode <entry> EarlyFragmentTests` right after the entry points.
fn with_early_tests(words: &[u32], entry: u32, at: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(words.len() + 3);
    out.extend_from_slice(&words[..at]);
    out.extend_from_slice(&[
        (3 << 16) | OP_EXECUTION_MODE,
        entry,
        MODE_EARLY_FRAGMENT_TESTS,
    ]);
    out.extend_from_slice(&words[at..]);
    out
}

/// Counts a late marked module by why it cannot test depth early; a discard wins over a depth
/// export, and a module with neither is held back by the memory the program writes.
fn count_late(s: &PixelScan) {
    FEEDBACK_LATE.fetch_add(1, Ordering::Relaxed);
    let reason = if s.discards {
        &FEEDBACK_LATE_DISCARD
    } else if s.exports {
        &FEEDBACK_LATE_DEPTH
    } else {
        &FEEDBACK_LATE_WRITE
    };
    reason.fetch_add(1, Ordering::Relaxed);
}

/// The words of the pixel module to create, counting the whole-heap ones (they have the
/// feedback marks, whose `OpAtomicExchange` is the telltale) by whether they test depth early.
fn pixel_words(words: &[u32]) -> Cow<'_, [u32]> {
    let s = scan_pixel(words);
    if !s.marked {
        return Cow::Borrowed(words);
    }
    let mode = FeedbackEarly::get();
    if s.early && mode == FeedbackEarly::Off {
        count_late(&s);
        return Cow::Owned(without_early_tests(words));
    }
    if !s.early && mode == FeedbackEarly::All && !s.exports {
        if let Some(entry) = s.entry {
            FEEDBACK_EARLY.fetch_add(1, Ordering::Relaxed);
            return Cow::Owned(with_early_tests(words, entry, s.after_entries));
        }
    }
    if s.early {
        FEEDBACK_EARLY.fetch_add(1, Ordering::Relaxed);
    } else {
        count_late(&s);
    }
    Cow::Borrowed(words)
}

/// `NATIV64_SHADER_VALIDATE`: runs the module through `spirv-val` and logs a failure.
fn validate(words: &[u32], what: &str) {
    if std::env::var_os("NATIV64_SHADER_VALIDATE").is_none() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("nativ64-spv-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    // several compiles validate at once: a file of its own each
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let file = dir.join(format!("{what}-{:08x}-{n}.spv", words.len()));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    if std::fs::write(&file, bytes).is_err() {
        return;
    }
    match std::process::Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&file)
        .output()
    {
        Ok(o) if !o.status.success() => log_once(format!(
            "spirv-val rejects the {what} module {}: {}",
            file.display(),
            String::from_utf8_lossy(&o.stderr)
                .lines()
                .next()
                .unwrap_or("")
        )),
        Ok(_) => {}
        Err(e) => log_once(format!(
            "NATIV64_SHADER_VALIDATE: cannot run spirv-val: {e}"
        )),
    }
}

/// The vertex input state: bindings, attributes and the slots used.
struct Input {
    bindings: Vec<vk::VertexInputBindingDescription>,
    attributes: Vec<vk::VertexInputAttributeDescription>,
}

fn vertex_input(g: &GraphicsState, io: &StageIo) -> Result<Input, String> {
    let StageIo::Vertex(v) = io else {
        return Err("the vertex stage has no vertex I/O".into());
    };
    // append offsets (D3D12_APPEND_ALIGNED_ELEMENT) follow the previous element of the slot
    let mut next: HashMap<u32, u32> = HashMap::default();
    let mut offsets = Vec::new();
    for e in &g.input_layout {
        let size = format::vertex(e.format).map_or(0, |f| f.1);
        let at = if e.offset == u32::MAX {
            next.get(&e.slot).copied().unwrap_or(0).next_multiple_of(4)
        } else {
            e.offset
        };
        next.insert(e.slot, at + size);
        offsets.push(at);
    }
    let mut input = Input {
        bindings: Vec::new(),
        attributes: Vec::new(),
    };
    for a in &v.attrs {
        let Some((name, index)) = &a.semantic else {
            log_once(format!(
                "vertex input {} has no semantic: left unfed",
                a.location
            ));
            continue;
        };
        let hit = g
            .input_layout
            .iter()
            .position(|e| e.name.to_ascii_uppercase() == *name && e.index == *index);
        let Some(i) = hit else {
            log_once(format!("no input element for {name}{index}: left unfed"));
            continue;
        };
        let e = &g.input_layout[i];
        let rate = match (e.class, e.step_rate) {
            (0, _) => vk::VertexInputRate::VERTEX,
            (1, 0 | 1) => vk::VertexInputRate::INSTANCE,
            (1, n) => return Err(format!("an instance step rate of {n}")),
            (c, _) => return Err(format!("input classification {c}")),
        };
        let Some((vf, _)) = format::vertex(e.format) else {
            return Err(format!("vertex format {} of {name}{index}", e.format));
        };
        match input.bindings.iter().find(|b| b.binding == e.slot) {
            Some(b) if b.input_rate != rate => {
                return Err(format!(
                    "slot {} mixes per-vertex and per-instance data",
                    e.slot
                ));
            }
            Some(_) => {}
            None => input.bindings.push(vk::VertexInputBindingDescription {
                binding: e.slot,
                stride: 0, // dynamic
                input_rate: rate,
            }),
        }
        input.attributes.push(vk::VertexInputAttributeDescription {
            location: a.location,
            binding: e.slot,
            format: vf,
            offset: offsets[i],
        });
    }
    Ok(input)
}

fn color_formats(g: &GraphicsState) -> Result<Vec<(u32, vk::Format)>, String> {
    g.target_formats
        .iter()
        .map(|&f| {
            if f == 0 {
                Ok((0, vk::Format::UNDEFINED))
            } else {
                format::lookup(f, FLAG_RENDER_TARGET)
                    .map(|i| (f, i.format))
                    .ok_or_else(|| format!("render target format {f}"))
            }
        })
        .collect()
}

/// The Vulkan constant depth bias factor of the D3D12 `bias` on a `depth_format` target. The
/// console's D16S8 (118) is held in D32 float: its unit is 1/65535, the float image's is
/// 2^-24 for depths in [0.5, 1) (closer to 0 the float unit, and so the bias, shrinks).
fn constant_bias(depth_format: u32, bias: i32) -> f32 {
    let scale = if depth_format == 118 {
        (1 << 24) as f32 / 65535.0
    } else {
        1.0
    };
    bias as f32 * scale
}

fn build(
    gpu: &Gpu,
    layouts_of: &LayoutsOf<'_>,
    pd: &PipelineData,
    rect: bool,
    formats: &[u32],
    injected: Option<&Injected>,
    async_words: usize,
) -> Result<Made, String> {
    let async_all = async_words == 0;
    let Some(g) = pd.graphics.as_ref() else {
        return build_compute(gpu, layouts_of, pd, injected, async_words);
    };
    let varied;
    let g = if formats.is_empty() {
        g
    } else {
        let mut v = g.clone();
        for (t, &f) in v.target_formats.iter_mut().zip(formats) {
            if f != 0 {
                *t = f;
            }
        }
        varied = v;
        &varied
    };
    let mesh = stage(pd, "mesh").is_some();
    let producer = if mesh { "mesh" } else { "vertex" };
    let support = if mesh {
        Some(
            &gpu.mesh
                .as_ref()
                .ok_or("VK_EXT_mesh_shader meshShader is unavailable")?
                .1,
        )
    } else {
        None
    };
    if mesh && rect {
        return Err("a mesh pipeline cannot use rectangle expansion".into());
    }
    if let Some(s) = pd
        .stages
        .iter()
        .find(|s| s.name != producer && s.name != "pixel" && !(mesh && s.name == "amplification"))
    {
        return Err(format!("a {} stage (chunk 10c)", s.name));
    }
    let vs_bytes = stage(pd, producer).ok_or("no vertex or mesh stage")?;
    let fixed = fixed_state(g)?;
    check_fixed(&fixed, g, gpu.caps.conservative)?;
    let dual_source = dual_source(&fixed, &g.target_formats, gpu.caps.dual_src_blend)?;
    let vs = parse_stage(vs_bytes, producer)?;
    let vio = io::stage_io(&vs, &[], None).ok_or("the producer stage has no I/O")?;
    match (&vio, support) {
        (StageIo::Mesh(m), Some(s)) => s.check_io(m)?,
        (StageIo::Vertex(_), None) => (),
        _ => return Err("the producer blob does not match its pipeline stage".into()),
    }
    let mut task_size = 0u32;
    let mut mesh_size = 0u32;
    let mut task = match stage(pd, "amplification") {
        Some(bytes) => {
            if !support.is_some_and(|s| s.task) {
                return Err("VK_EXT_mesh_shader taskShader is unavailable".into());
            }
            let shader = parse_stage(bytes, "amplification")?;
            if shader.kind != crate::shader::container::ProgramKind::Amplification {
                return Err(
                    "the amplification blob does not contain an amplification stage".into(),
                );
            }
            // The current translator has no amplification record/I/O. Keep its refusal
            // explicit; never substitute a compute shader for a TaskEXT entry point.
            let host = gpu.subgroups.size;
            let translated = match super::tcache::translate_stage(bytes, &shader, host, gpu.host())
            {
                Err(e)
                    if host != 32
                        && e.contains("a wave32 program")
                        && gpu
                            .subgroups
                            .can_require(vk::ShaderStageFlags::TASK_EXT, 32) =>
                {
                    task_size = 32;
                    super::tcache::translate_stage(bytes, &shader, 32, gpu.host())
                }
                t => t,
            }
            .map_err(|e| format!("amplification translation: {e}"))?;
            Some((shader, translated))
        }
        None => None,
    };
    let ps = stage(pd, "pixel")
        .map(|b| parse_stage(b, "pixel"))
        .transpose()?;
    if rect && !gpu.caps.geometry {
        return Err("a rectangle list needs geometryShader, which this device lacks".into());
    }
    let (mut tv, mut tp) = match &ps {
        Some(ps) => {
            io::link(&vs, ps)
                .check_locations(support.map_or(gpu.caps.varying_locations, |s| {
                    s.varying_locations.min(gpu.caps.varying_locations)
                }))
                .map_err(|e| e.to_string())?;
            let ps_bytes = stage(pd, "pixel").ok_or("no pixel stage")?;
            let host = gpu.subgroups.size;
            let pair = |vs_size| {
                super::tcache::translate_pair(
                    vs_bytes,
                    ps_bytes,
                    &vs,
                    ps,
                    &g.target_formats,
                    vs_size,
                    host,
                    gpu.host(),
                    dual_source,
                )
            };
            let (a, b) = match pair(host) {
                // a wave32 mesh program on a host that defaults to wider subgroups: run it on 32
                Err(e)
                    if mesh
                        && host != 32
                        && e.contains("a wave32 program")
                        && gpu
                            .subgroups
                            .can_require(vk::ShaderStageFlags::MESH_EXT, 32) =>
                {
                    mesh_size = 32;
                    pair(32)
                }
                r => r,
            }?;
            (a, Some(b))
        }
        None => {
            let host = gpu.subgroups.size;
            let t = match super::tcache::translate_stage(vs_bytes, &vs, host, gpu.host()) {
                Err(e)
                    if mesh
                        && host != 32
                        && e.contains("a wave32 program")
                        && gpu
                            .subgroups
                            .can_require(vk::ShaderStageFlags::MESH_EXT, 32) =>
                {
                    mesh_size = 32;
                    super::tcache::translate_stage(vs_bytes, &vs, 32, gpu.host())?
                }
                t => t?,
            };
            (t, None)
        }
    };
    if let Some(s) = support {
        let link = ps.as_ref().map(|p| io::link(&vs, p));
        let Some(StageIo::Mesh(m)) = io::stage_io(&vs, &g.target_formats, link.as_ref()) else {
            return Err("the linked mesh stage has no mesh I/O".into());
        };
        s.check_outputs(&m)?;
    }
    for t in std::iter::once(&tv)
        .chain(tp.iter())
        .chain(task.iter().map(|(_, t)| t))
    {
        // OpCapability instructions begin the module and each occupies two words.
        let float16 = t.words[5..]
            .as_chunks::<2>()
            .0
            .iter()
            .take_while(|i| i[0] == (2 << 16) | spirv::Op::Capability as u32)
            .any(|i| i[1] == spirv::Capability::Float16 as u32);
        if float16 && !gpu.caps.float16 {
            return Err("fp16 interpolation needs shaderFloat16 and shaderRoundingModeRTEFloat16, which this device lacks".into());
        }
        if t.memory_addresses {
            return Err("a stage that reads memory through an address it loaded".into());
        }
    }
    gpu.subgroups.adapt(
        &mut tv.words,
        if mesh {
            vk::ShaderStageFlags::MESH_EXT
        } else {
            vk::ShaderStageFlags::VERTEX
        },
    )?;
    if let Some((_, t)) = &mut task {
        gpu.subgroups
            .adapt(&mut t.words, vk::ShaderStageFlags::TASK_EXT)?;
        if !t.samplers.is_empty() && t.samplers != tv.samplers {
            return Err("amplification static samplers need a shared stage layout".into());
        }
    }
    if let Some(t) = &mut tp {
        gpu.subgroups
            .adapt(&mut t.words, vk::ShaderStageFlags::FRAGMENT)?;
    }
    // the pair's static samplers: both stages carry the whole list
    let layouts = layouts_of(&tv.samplers)?;
    let input = if mesh {
        Input {
            bindings: Vec::new(),
            attributes: Vec::new(),
        }
    } else {
        vertex_input(g, &vio)?
    };
    let color = color_formats(g)?;
    let depth = match g.depth_format {
        0 => None,
        f => Some((
            f,
            format::lookup(f, FLAG_DEPTH_STENCIL).ok_or_else(|| format!("depth format {f}"))?,
        )),
    };
    let topo = topology(g.topology_type)?;
    if rect && topo != vk::PrimitiveTopology::TRIANGLE_LIST {
        return Err(format!(
            "a rectangle list on topology type {}",
            g.topology_type
        ));
    }
    let gs = if rect {
        let iface = io::rect_interface(&vs, ps.as_ref(), &g.target_formats)
            .ok_or("unsupported rectangle-list interface (half-precision inputs need typed geometry outputs)")?;
        Some(rectangle_gs(&iface))
    } else {
        None
    };
    let blends: Vec<_> = g
        .target_formats
        .iter()
        .enumerate()
        .map(|(i, &format)| attachment(&target_blend(&fixed, i, format)))
        .collect::<Result<_, _>>()?;
    let mut rows = vs.record().map(|r| r.layout.clone()).unwrap_or_default();
    for r in ps
        .as_ref()
        .and_then(|p| p.record())
        .map_or(&[][..], |r| &r.layout[..])
    {
        if !rows.contains(r) {
            rows.push(*r);
        }
    }
    if let Some((s, _)) = &task {
        for r in s.record().map_or(&[][..], |r| &r.layout[..]) {
            if !rows.contains(r) {
                rows.push(*r);
            }
        }
    }
    let d = &gpu.device;
    validate(&tv.words, producer);
    if let Some((_, t)) = &task {
        validate(&t.words, "amplification");
    }
    if let Some(t) = &tp {
        validate(&t.words, "pixel");
    }
    if let Some(w) = &gs {
        validate(w, "rectangle");
    }
    {
        let mut modules: Vec<(&str, &[u32])> = vec![(producer, &tv.words)];
        if let Some(t) = &tp {
            modules.push(("pixel", &t.words));
        }
        if let Some(w) = &gs {
            modules.push(("rectangle", w));
        }
        if let Some((_, t)) = &task {
            modules.push(("amplification", &t.words));
        }
        fits_the_driver(&modules)?;
        trace::driver(pd, &modules);
    }
    let gfx = Gfx {
        vs: tv.words,
        ps: tp.map(|t| t.words),
        gs,
        task: task.map(|(_, t)| t.words),
        mesh,
        mesh_size,
        task_size,
        topo,
        input,
        fixed: fixed.clone(),
        depth_format: g.depth_format,
        depth,
        color: color.clone(),
        blends,
        layout: layouts.layout,
    };
    let words = gfx.vs.len()
        + gfx.ps.as_ref().map_or(0, Vec::len)
        + gfx.gs.as_ref().map_or(0, Vec::len)
        + gfx.task.as_ref().map_or(0, Vec::len);
    let built = Built {
        pipeline: vk::Pipeline::null(),
        mesh,
        task: gfx.task.is_some(),
        layouts,
        rows,
        pointers: Vec::new(),
        color,
        depth,
        vertex_slots: gfx.input.bindings.iter().map(|b| b.binding).collect(),
        strip_cut: fixed.strip_cut != 0,
        topology: topo,
        topology_type: g.topology_type,
        words,
    };
    if async_all {
        return Ok(Made::Deferred(built, Work::Graphics(Box::new(gfx))));
    }
    let mut built = built;
    built.pipeline = compile_graphics(&gfx, d, gpu.pipeline_cache())?;
    gpu.pipeline_added();
    Ok(Made::Ready(built))
}

/// A graphics pipeline's translated modules and fixed state, owned so that a worker thread can
/// hand them to the driver.
struct Gfx {
    vs: Vec<u32>,
    ps: Option<Vec<u32>>,
    gs: Option<Vec<u32>>,
    task: Option<Vec<u32>>,
    mesh: bool,
    mesh_size: u32,
    task_size: u32,
    topo: vk::PrimitiveTopology,
    input: Input,
    fixed: FixedState,
    depth_format: u32,
    depth: Option<(u32, FormatInfo)>,
    color: Vec<(u32, vk::Format)>,
    blends: Vec<vk::PipelineColorBlendAttachmentState>,
    layout: vk::PipelineLayout,
}

/// The driver's compile of a graphics pipeline.
fn compile_graphics(
    x: &Gfx,
    d: &ash::Device,
    cache: vk::PipelineCache,
) -> Result<vk::Pipeline, String> {
    // SAFETY: every object made here is destroyed before returning (modules) or owned by the
    // caller.
    unsafe {
        let module = |w: &[u32]| {
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(w), None)
                .map_err(|e| format!("vkCreateShaderModule: {e}"))
        };
        let vm = module(&x.vs)?;
        let pm = match x.ps.as_ref().map(|w| module(&pixel_words(w))).transpose() {
            Ok(m) => m,
            Err(e) => {
                d.destroy_shader_module(vm, None);
                return Err(e);
            }
        };
        let gm = match x.gs.as_ref().map(|w| module(w)).transpose() {
            Ok(m) => m,
            Err(e) => {
                d.destroy_shader_module(vm, None);
                if let Some(pm) = pm {
                    d.destroy_shader_module(pm, None);
                }
                return Err(e);
            }
        };
        let tm = match x.task.as_ref().map(|w| module(w)).transpose() {
            Ok(m) => m,
            Err(e) => {
                for m in [Some(vm), pm, gm].into_iter().flatten() {
                    d.destroy_shader_module(m, None);
                }
                return Err(e);
            }
        };
        let entry = c"main";
        let mut mesh_req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(x.mesh_size);
        let mut task_req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(x.task_size);
        let mut first = vk::PipelineShaderStageCreateInfo::default()
            .stage(if x.mesh {
                vk::ShaderStageFlags::MESH_EXT
            } else {
                vk::ShaderStageFlags::VERTEX
            })
            .module(vm)
            .name(entry);
        if x.mesh_size != 0 {
            first = first.push_next(&mut mesh_req);
        }
        let mut stages = vec![first];
        if let Some(pm) = pm {
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(pm)
                    .name(entry),
            );
        }
        if let Some(gm) = gm {
            stages.insert(
                1,
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::GEOMETRY)
                    .module(gm)
                    .name(entry),
            );
        }
        if let Some(tm) = tm {
            let mut t = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::TASK_EXT)
                .module(tm)
                .name(entry);
            if x.task_size != 0 {
                t = t.push_next(&mut task_req);
            }
            stages.insert(0, t);
        }
        let vi = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&x.input.bindings)
            .vertex_attribute_descriptions(&x.input.attributes);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(x.topo);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let bias = x.fixed.depth_bias != 0 || x.fixed.slope_bias != 0.0;
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(!x.fixed.depth_clip)
            .polygon_mode(if x.fixed.fill == 2 {
                vk::PolygonMode::LINE
            } else {
                vk::PolygonMode::FILL
            })
            .cull_mode(match x.fixed.cull {
                1 => vk::CullModeFlags::NONE,
                2 => vk::CullModeFlags::FRONT,
                _ => vk::CullModeFlags::BACK,
            })
            .front_face(if x.fixed.front_ccw {
                vk::FrontFace::COUNTER_CLOCKWISE
            } else {
                vk::FrontFace::CLOCKWISE
            })
            .depth_bias_enable(bias)
            .depth_bias_constant_factor(constant_bias(x.depth_format, x.fixed.depth_bias))
            .depth_bias_slope_factor(x.fixed.slope_bias)
            .line_width(1.0);
        // D3D12 conservative rasterization (tier 1: a pixel any part of which the primitive
        // covers) is overestimation by the device's own uncertainty, no extra size
        let mut conservative = vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
            .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE);
        let rs = if x.fixed.conservative {
            rs.push_next(&mut conservative)
        } else {
            rs
        };
        let mask = [x.fixed.sample_mask];
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1)
            .sample_mask(&mask)
            .alpha_to_coverage_enable(x.fixed.alpha_to_coverage);
        let ds_state = &x.fixed.depth;
        let has_stencil = x
            .depth
            .is_some_and(|(_, i)| i.aspect.contains(vk::ImageAspectFlags::STENCIL));
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(x.depth.is_some() && ds_state.depth_enable)
            .depth_write_enable(x.depth.is_some() && ds_state.depth_write)
            .depth_compare_op(compare(ds_state.depth_func))
            .stencil_test_enable(has_stencil && ds_state.stencil_enable)
            .front(stencil_op(
                &ds_state.front,
                ds_state.read_mask,
                ds_state.write_mask,
            ))
            .back(stencil_op(
                &ds_state.back,
                ds_state.read_mask,
                ds_state.write_mask,
            ));
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&x.blends);
        let mut dynamic = vec![
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_REFERENCE,
        ];
        if !x.mesh {
            dynamic.extend([
                vk::DynamicState::PRIMITIVE_TOPOLOGY,
                vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
            ]);
        }
        // Strides are bound with the vertex buffers: without a binding there is nothing to bind
        // them to (VUID-vkCmdDraw-pStrides-04913).
        if !x.input.bindings.is_empty() {
            dynamic.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
        }
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let formats: Vec<vk::Format> = x.color.iter().map(|c| c.1).collect();
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        if let Some((_, i)) = x.depth {
            rendering = rendering.depth_attachment_format(i.format);
            if has_stencil {
                rendering = rendering.stencil_attachment_format(i.format);
            }
        }
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(x.layout)
            .push_next(&mut rendering);
        if !x.mesh {
            info = info.vertex_input_state(&vi).input_assembly_state(&ia);
        }
        let made = d.create_graphics_pipelines(cache, &[info], None);
        d.destroy_shader_module(vm, None);
        for m in [pm, gm, tm].into_iter().flatten() {
            d.destroy_shader_module(m, None);
        }
        let pipeline = match made {
            Ok(p) => p[0],
            Err((_, e)) => return Err(format!("vkCreateGraphicsPipelines: {e}")),
        };
        Ok(pipeline)
    }
}

/// A translated module and the layout rows of its program.
type Injected = (Vec<u32>, Vec<RootLayout>);

#[cfg(test)]
thread_local! {
    /// Modules (and layout rows) that stand for the translation of the compute pipelines of
    /// these serials, so that dispatches are tested whatever the translator covers.
    pub(super) static COMPUTE_MODULES: std::cell::RefCell<HashMap<u64, Injected>> =
        Default::default();
}

#[cfg(test)]
fn injected(serial: u64) -> Option<(Vec<u32>, Vec<RootLayout>)> {
    COMPUTE_MODULES.with(|m| m.borrow().get(&serial).cloned())
}

#[cfg(not(test))]
fn injected(_serial: u64) -> Option<(Vec<u32>, Vec<RootLayout>)> {
    None
}

/// A compute pipeline (chunk 10c): the CS translated alone (`io::translate_stage`), the pipeline
/// layout of its static samplers, the push constant being the root block's address.
fn build_compute(
    gpu: &Gpu,
    layouts_of: &LayoutsOf<'_>,
    pd: &PipelineData,
    injected: Option<&Injected>,
    async_words: usize,
) -> Result<Made, String> {
    if let Some(s) = pd.stages.iter().find(|s| s.name != "compute") {
        return Err(format!("a stage {} in a compute pipeline", s.name));
    }
    let mut required = 0u32;
    let mut full_subgroups = false;
    let (mut words, static_samplers, rows, pointers) = match injected {
        Some((words, rows)) => (words.clone(), Vec::new(), rows.clone(), Vec::new()),
        None => {
            let bytes = stage(pd, "compute").ok_or("no compute stage")?;
            let cs = parse_stage(bytes, "compute")?;
            let host = gpu.subgroups.size;
            let t = match super::tcache::translate_stage(bytes, &cs, host, gpu.host()) {
                // a wave32 program on a host that defaults to wider subgroups: run it on 32
                // (the cache key carries the subgroup size, so each choice has its own entry)
                Err(e)
                    if host != 32
                        && e.contains("a wave32 program")
                        && gpu.subgroups.can_require(vk::ShaderStageFlags::COMPUTE, 32) =>
                {
                    required = 32;
                    super::tcache::translate_stage(bytes, &cs, 32, gpu.host())?
                }
                // a wave64 count of EXEC needs full subgroups of 64 when the host defaults narrower
                Err(e)
                    if host != 64
                        && e.contains("a wave64 program with a rank in a mask")
                        && gpu.subgroups.can_require(vk::ShaderStageFlags::COMPUTE, 64) =>
                {
                    required = 64;
                    super::tcache::translate_stage(bytes, &cs, 64, gpu.host())?
                }
                t => t?,
            };
            if t.full_subgroups != 0 {
                required = gpu.subgroups.full_size(t.full_subgroups)?;
                full_subgroups = true;
            }
            if t.memory_addresses {
                return Err("a stage that reads memory through an address it loaded".into());
            }
            let rows = cs.record().map(|r| r.layout.clone()).unwrap_or_default();
            (t.words, t.samplers, rows, t.pointers)
        }
    };
    gpu.subgroups
        .adapt(&mut words, vk::ShaderStageFlags::COMPUTE)?;
    let layouts = layouts_of(&static_samplers)?;
    validate(&words, "compute");
    let deferred = words.len() > async_words;
    fits(
        &[("compute", &words)],
        if deferred {
            async_cap(module_cap(), max_async_words())
        } else {
            module_cap()
        },
    )?;
    trace::driver(pd, &[("compute", &words)]);
    let nwords = words.len();
    let mut built = Built {
        pipeline: vk::Pipeline::null(),
        mesh: false,
        task: false,
        layouts,
        rows,
        pointers,
        color: Vec::new(),
        depth: None,
        vertex_slots: Vec::new(),
        strip_cut: false,
        topology_type: 0,
        topology: vk::PrimitiveTopology::POINT_LIST,
        words: nwords,
    };
    let work = Work::Compute {
        words,
        required,
        full: full_subgroups,
        samplers: static_samplers.clone(),
    };
    if deferred {
        return Ok(Made::Deferred(built, work));
    }
    let job = Slow {
        helper_slot: false,
        key: (pd.serial, false, Vec::new(), 0),
        work,
        layout: built.layouts.layout,
        device: gpu.device.clone(),
        cache: gpu.pipeline_cache(),
    };
    built.pipeline = compile_slow(&job)?;
    gpu.pipeline_added();
    Ok(Made::Ready(built))
}

/// Raw compute-stage words above which a module is giant: translating it on the replay
/// thread takes seconds and stalls the frame (the title's handle-pool window), so it is
/// deferred whole — translation included — to a compile worker.
const GIANT_RAW_WORDS: usize = 256 * 1024;

/// The compute stage of `pd`, when it is a lone compute pipeline whose raw module is giant.
fn giant_raw(pd: &PipelineData) -> Option<&[u8]> {
    if pd.graphics.is_some() {
        return None;
    }
    let bytes = stage(pd, "compute")?;
    (bytes.len() / 4 > GIANT_RAW_WORDS).then_some(bytes)
}

#[cfg(test)]
thread_local! {
    /// The translation budget of the `Pipelines` made by this thread: none by default, so
    /// that a slow test machine defers no module.
    pub(super) static TEST_TRANSLATE_BUDGET: std::cell::Cell<Option<Duration>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn translate_budget() -> Option<Duration> {
    TEST_TRANSLATE_BUDGET.with(|c| c.get())
}

/// Translation time one execute may spend before its compute pipelines are deferred raw:
/// `NATIV64_TRANSLATE_BUDGET_MS` (unset: 100 ms; a number of ms; `off`: no budget).
#[cfg(not(test))]
fn translate_budget() -> Option<Duration> {
    static BUDGET: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *BUDGET
        .get_or_init(|| parse_budget(std::env::var("NATIV64_TRANSLATE_BUDGET_MS").ok().as_deref()))
}

fn parse_budget(value: Option<&str>) -> Option<Duration> {
    const DEFAULT_MS: u64 = 100;
    match value.map(str::trim) {
        None => Some(Duration::from_millis(DEFAULT_MS)),
        Some(v) if v.eq_ignore_ascii_case("off") => None,
        Some(v) => Some(Duration::from_millis(v.parse().unwrap_or(DEFAULT_MS))),
    }
}

/// The compute stage of `pd` when the job must be deferred whole (translated by a worker):
/// its raw module is giant, or the execute's translation `budget` is already `spent`.
/// A cold cache otherwise translates hundreds of modules in one execute and holds the title
/// up past its own timing windows. Graphics pipelines have no raw path: never deferred.
fn defer_compute(spent: Duration, budget: Option<Duration>, pd: &PipelineData) -> Option<&[u8]> {
    if let Some(raw) = giant_raw(pd) {
        return Some(raw);
    }
    if pd.graphics.is_some() {
        return None;
    }
    let over = budget.is_some_and(|b| spent >= b);
    over.then(|| stage(pd, "compute")).flatten()
}

/// Raw-deferred compute jobs the worker answered so far: `[built, failed]`.
static RAW_DEFERRED: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

/// Logs one synchronous translation that took a second or more (the first 200 per process).
fn log_slow_translation(pd: &PipelineData, took: Duration) {
    static LOGGED: AtomicUsize = AtomicUsize::new(0);
    if took < Duration::from_secs(1) || LOGGED.fetch_add(1, Ordering::Relaxed) >= 200 {
        return;
    }
    let words: usize = pd.stages.iter().map(|s| s.bytes.len() / 4).sum();
    let kind = if pd.graphics.is_some() {
        "graphics"
    } else {
        "compute"
    };
    eprintln!(
        "nativ64-gpu: slow translation: {kind} pipeline {} ({words} raw words) took {} ms",
        pd.serial,
        took.as_millis()
    );
}

/// The owned context a worker needs to translate and lay out a module deferred raw.
fn build_env(gpu: &Gpu, bindless: &Bindless<'_>, injected: Option<Injected>) -> BuildEnv {
    BuildEnv {
        subgroups: gpu.subgroups,
        host: gpu.host(),
        factory: bindless.factory(),
        injected,
    }
}

/// Translates a giant raw compute module and makes its pipeline, on a worker thread: the
/// replay thread never touches the module. The helper child compiles it out of process, so
/// a frame is never held up by it; its dispatches are skipped until this returns.
fn build_raw_compute(job: &Slow, bytes: &[u8], env: &BuildEnv) -> Result<Built, String> {
    let mut required = 0u32;
    let mut full_subgroups = false;
    let (mut words, samplers, rows, pointers) = match &env.injected {
        Some((words, rows)) => (words.clone(), Vec::new(), rows.clone(), Vec::new()),
        None => {
            let cs = parse_stage(bytes, "compute")?;
            let host = env.subgroups.size;
            let t = match super::tcache::translate_stage(bytes, &cs, host, env.host) {
                Err(e)
                    if host != 32
                        && e.contains("a wave32 program")
                        && env.subgroups.can_require(vk::ShaderStageFlags::COMPUTE, 32) =>
                {
                    required = 32;
                    super::tcache::translate_stage(bytes, &cs, 32, env.host)?
                }
                Err(e)
                    if host != 64
                        && e.contains("a wave64 program with a rank in a mask")
                        && env.subgroups.can_require(vk::ShaderStageFlags::COMPUTE, 64) =>
                {
                    required = 64;
                    super::tcache::translate_stage(bytes, &cs, 64, env.host)?
                }
                t => t?,
            };
            if t.full_subgroups != 0 {
                required = env.subgroups.full_size(t.full_subgroups)?;
                full_subgroups = true;
            }
            if t.memory_addresses {
                return Err("a stage that reads memory through an address it loaded".into());
            }
            let rows = cs.record().map(|r| r.layout.clone()).unwrap_or_default();
            (t.words, t.samplers, rows, t.pointers)
        }
    };
    env.subgroups
        .adapt(&mut words, vk::ShaderStageFlags::COMPUTE)?;
    let layouts = env.factory.make(&samplers)?;
    validate(&words, "compute");
    fits(
        &[("compute", &words)],
        if words.len() > async_words() {
            async_cap(module_cap(), max_async_words())
        } else {
            module_cap()
        },
    )?;
    let nwords = words.len();
    let mut built = Built {
        pipeline: vk::Pipeline::null(),
        mesh: false,
        task: false,
        layouts,
        rows,
        pointers,
        color: Vec::new(),
        depth: None,
        vertex_slots: Vec::new(),
        strip_cut: false,
        topology_type: 0,
        topology: vk::PrimitiveTopology::POINT_LIST,
        words: nwords,
    };
    built.pipeline = compile_compute(
        &job.device,
        job.cache,
        built.layouts.layout,
        &words,
        required,
        full_subgroups,
        &samplers,
        job.helper_slot,
    )?;
    Ok(built)
}

/// The state the backend refuses rather than approximates.
fn check_fixed(f: &FixedState, g: &GraphicsState, conservative: bool) -> Result<(), String> {
    if f.conservative && !conservative {
        return Err("conservative rasterization without VK_EXT_conservative_rasterization".into());
    }
    if g.sample_count > 1 {
        return Err(format!("{} samples per pixel", g.sample_count));
    }
    Ok(())
}

/// The DXGI format of the other member of an sRGB / UNORM pair of 8-bit formats.
pub fn srgb_twin(dxgi: u32) -> Option<u32> {
    match dxgi {
        28 => Some(29),
        29 => Some(28),
        87 => Some(91),
        91 => Some(87),
        88 => Some(93),
        93 => Some(88),
        _ => None,
    }
}

#[cfg(test)]
mod a8_tests {
    #[test]
    fn a_spooled_compute_job_is_still_helper_bound() {
        let spooled = |work| super::Work::Spooled {
            size: 100,
            parts: Vec::new(),
            work: Box::new(work),
        };
        assert!(super::compute_above(&spooled(super::Work::empty()), 99));
        assert!(!super::compute_above(&spooled(super::Work::empty()), 100));
        assert!(!super::compute_above(&super::Work::empty(), 99));
    }

    use super::*;

    #[test]
    fn integer_targets_ignore_blending_and_src1_factors_per_slot() {
        let mut f = FixedState::default();
        f.targets[0] = Blend {
            enable: true,
            src: 16,
            write_mask: 5,
            ..Blend::default()
        };
        for format in [3, 42] {
            let a = attachment(&target_blend(&f, 0, format)).unwrap();
            assert_eq!(a.blend_enable, vk::FALSE);
            assert_eq!(a.color_write_mask.as_raw(), 5);
            assert_eq!(dual_source(&f, &[format], false), Ok(false));
            // A shared blend state still applies to the float target in a mixed MRT set.
            assert_eq!(
                attachment(&target_blend(&f, 1, 28)).unwrap().blend_enable,
                vk::TRUE
            );
            assert!(dual_source(&f, &[format, 28], true).is_err());
        }
        f.targets[0].logic_enable = true;
        assert!(attachment(&target_blend(&f, 0, 42)).is_err());
    }

    #[test]
    fn dual_source_factors_follow_d3d12_order() {
        for (f, expected) in [
            (16, vk::BlendFactor::SRC1_COLOR),
            (17, vk::BlendFactor::ONE_MINUS_SRC1_COLOR),
            (18, vk::BlendFactor::SRC1_ALPHA),
            (19, vk::BlendFactor::ONE_MINUS_SRC1_ALPHA),
        ] {
            assert_eq!(blend_factor(f).unwrap(), expected);
            for slot in 0..4 {
                let mut b = Blend {
                    enable: true,
                    ..Blend::default()
                };
                match slot {
                    0 => b.src = f,
                    1 => b.dst = f,
                    2 => b.src_alpha = f,
                    _ => b.dst_alpha = f,
                }
                let a = attachment(&b).unwrap();
                assert_eq!(
                    [
                        a.src_color_blend_factor,
                        a.dst_color_blend_factor,
                        a.src_alpha_blend_factor,
                        a.dst_alpha_blend_factor
                    ][slot],
                    expected
                );
                let mut fixed = FixedState::default();
                fixed.targets[0] = b;
                assert_eq!(dual_source(&fixed, &[28], true), Ok(true));
                assert!(dual_source(&fixed, &[28], false)
                    .unwrap_err()
                    .contains("dualSrcBlend"));
                assert!(dual_source(&fixed, &[28, 28], true)
                    .unwrap_err()
                    .contains("single color target"));
                fixed.targets[0].enable = false;
                assert_eq!(dual_source(&fixed, &[28], false), Ok(false));
            }
        }
        assert!(blend_factor(12).is_err());
        assert!(blend_factor(22).is_err());
    }

    #[test]
    fn dual_source_uses_only_effective_blend_targets() {
        let mut f = FixedState::default();
        f.targets[1] = Blend {
            enable: true,
            src: 16,
            ..Blend::default()
        };
        assert_eq!(dual_source(&f, &[28, 28], false), Ok(false));
        f.independent_blend = true;
        assert_eq!(dual_source(&f, &[28], false), Ok(false));
        assert_eq!(dual_source(&f, &[], false), Ok(false));
        assert!(dual_source(&f, &[28, 28], true).is_err());
    }

    #[test]
    fn a8_blend_uses_the_alpha_state_for_the_one_channel() {
        let b = Blend {
            enable: true,
            src: 5,
            dst: 6,
            op: 3,
            src_alpha: 2,
            dst_alpha: 7,
            op_alpha: 1,
            write_mask: 0x8,
            ..Blend::default()
        };
        let a = a8_blend(&b);
        assert_eq!((a.src, a.dst, a.op, a.write_mask), (2, 7, 1, 1));
        assert_eq!(
            a8_blend(&Blend {
                write_mask: 0x7,
                ..b
            })
            .write_mask,
            0
        );
        assert!(io::a8_target(65) && !io::a8_target(28));
    }

    #[test]
    fn x8_blend_reads_destination_alpha_as_one() {
        let b = Blend {
            enable: true,
            src: 7,
            dst: 8,
            src_alpha: 8,
            dst_alpha: 7,
            ..Blend::default()
        };
        let x = x8_blend(&b);
        assert_eq!((x.src, x.dst, x.src_alpha, x.dst_alpha), (2, 1, 1, 2));
        let f = FixedState {
            targets: [b; 8],
            ..FixedState::default()
        };
        let e = target_blend(&f, 0, 67);
        assert_eq!((e.src, e.dst), (2, 1));
        assert_eq!(srgb_twin(88), Some(93));
        assert_eq!(srgb_twin(93), Some(88));
    }
}

#[cfg(test)]
mod size_tests {
    use super::*;

    #[test]
    fn combined_modules_must_fit_the_pipeline_cap() {
        let half = vec![0u32; MAX_MODULE_WORDS / 2];
        let extra = [0u32];
        assert_eq!(
            fits_the_driver(&[("vertex", &half), ("pixel", &half)]),
            Ok(())
        );
        let e = fits_the_driver(&[("vertex", &half), ("pixel", &half), ("geometry", &extra)])
            .unwrap_err();
        assert!(e.starts_with("the pipeline modules total"));
    }

    #[test]
    fn a_module_above_the_cap_is_refused_by_name() {
        let small = vec![0u32; 1000];
        let big = vec![0u32; 2 * MAX_MODULE_WORDS];
        assert_eq!(fits_the_driver(&[("compute", &small)]), Ok(()));
        let at_cap = vec![0u32; MAX_MODULE_WORDS];
        assert_eq!(fits_the_driver(&[("vertex", &at_cap)]), Ok(()));
        let over = vec![0u32; MAX_MODULE_WORDS + 1];
        assert!(fits_the_driver(&[("compute", &over)]).is_err());
        let e = fits_the_driver(&[("vertex", &small), ("pixel", &big)]).unwrap_err();
        assert_eq!(
            e,
            "the pixel module is 16.0 MiB of SPIR-V, above the 8 MiB the driver is given"
        );
    }

    #[test]
    fn a_deferred_compute_module_is_refused_above_its_own_cap() {
        const _: () =
            assert!(ASYNC_WORDS < MAX_MODULE_WORDS && MAX_MODULE_WORDS < MAX_ASYNC_MODULE_WORDS);
        let at_cap = vec![0u32; MAX_ASYNC_MODULE_WORDS];
        assert_eq!(
            fits(&[("compute", &at_cap)], MAX_ASYNC_MODULE_WORDS),
            Ok(())
        );
        assert!(fits_the_driver(&[("compute", &at_cap)]).is_err());
        let over = vec![0u32; MAX_ASYNC_MODULE_WORDS + 1];
        let e = fits(&[("compute", &over)], MAX_ASYNC_MODULE_WORDS).unwrap_err();
        assert!(e.contains("12 MiB"), "{e}");
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_long_graphics_pipeline_has_a_lane_of_its_own() {
        assert_eq!(super::lane(true, 477_367), 2);
        assert_eq!(super::lane(true, 380_000), 0);
        assert_eq!(super::lane(false, 477_367), 0);
        assert_eq!(super::lane(false, super::GIANT_WORDS + 1), 1);
    }

    use super::{join_limit_of, join_within};
    use std::time::{Duration, Instant};

    #[test]
    fn a_queued_module_comes_back_from_the_spool() {
        use super::{Work, SPOOL_WORDS};
        let module: Vec<u32> = (0..SPOOL_WORDS as u32).collect();
        let mut work = Work::Compute {
            words: module.clone(),
            required: 64,
            full: true,
            samplers: Vec::new(),
        };
        work.spool();
        assert!(matches!(work, Work::Spooled { .. }));
        assert_eq!(work.size(), module.len());
        work.unspool().unwrap();
        assert!(matches!(
            work,
            Work::Compute { words, required: 64, full: true, .. } if words == module
        ));
    }

    /// A giant raw compute module is detected from its blob alone, without translating it, so
    /// the replay thread defers it whole instead of stalling the frame on the translation.
    #[test]
    fn a_giant_raw_compute_module_is_deferred_whole_not_translated() {
        let at = crate::d3d12::pipeline::test_compute(1, vec![0u8; 4 * super::GIANT_RAW_WORDS]);
        assert!(
            super::giant_raw(&at).is_none(),
            "at the threshold: translated"
        );
        let giant =
            crate::d3d12::pipeline::test_compute(2, vec![0u8; 4 * (super::GIANT_RAW_WORDS + 1)]);
        let raw = super::giant_raw(&giant).expect("above the threshold: deferred whole");
        assert_eq!(raw.len(), 4 * (super::GIANT_RAW_WORDS + 1));
        let small = crate::d3d12::pipeline::test_compute(3, vec![0u8; 4096]);
        assert!(super::giant_raw(&small).is_none());
    }

    #[test]
    fn the_translation_budget_defers_compute_jobs_once_spent() {
        use std::time::Duration as D;
        let small = crate::d3d12::pipeline::test_compute(1, vec![0u8; 4096]);
        let b = Some(D::from_millis(100));
        assert!(super::defer_compute(D::from_millis(99), b, &small).is_none());
        assert_eq!(
            super::defer_compute(D::from_millis(100), b, &small).map(<[u8]>::len),
            Some(4096)
        );
        // no budget: only giants are deferred
        assert!(super::defer_compute(D::from_secs(999), None, &small).is_none());
        let giant =
            crate::d3d12::pipeline::test_compute(2, vec![0u8; 4 * (super::GIANT_RAW_WORDS + 1)]);
        assert!(super::defer_compute(D::ZERO, None, &giant).is_some());
        // a graphics pipeline has no raw path
        let mut gfx = crate::d3d12::pipeline::test_compute(3, vec![0u8; 4096]);
        gfx.graphics = Some(Default::default());
        assert!(super::defer_compute(D::from_secs(999), b, &gfx).is_none());
    }

    #[test]
    fn the_translation_budget_env_parses_unset_number_and_off() {
        use std::time::Duration as D;
        assert_eq!(super::parse_budget(None), Some(D::from_millis(100)));
        assert_eq!(super::parse_budget(Some("250")), Some(D::from_millis(250)));
        assert_eq!(super::parse_budget(Some("0")), Some(D::ZERO));
        assert_eq!(super::parse_budget(Some("off")), None);
        assert_eq!(super::parse_budget(Some("junk")), Some(D::from_millis(100)));
    }

    #[test]
    fn a_deferred_module_has_the_synchronous_cap_by_default() {
        if std::env::var_os("NATIV64_ASYNC_MODULE_WORDS").is_none() {
            assert_eq!(super::max_async_words(), super::MAX_MODULE_WORDS);
        }
    }

    #[test]
    fn a_module_over_the_budget_runs_alone_and_the_others_fit() {
        assert!(super::CompileBudget::fits(0, 4 << 20, 512 * 1024));
        assert!(super::CompileBudget::fits(100, 1000, 2000));
        assert!(!super::CompileBudget::fits(1500, 1000, 2000));
        assert!(!super::CompileBudget::fits(1, usize::MAX, 2000));
    }

    use super::constant_bias;
    use std::sync::atomic::Ordering;

    #[test]
    fn the_console_depth_bias_counts_in_16_bit_steps() {
        assert_eq!(constant_bias(40, 100), 100.0);
        let step = constant_bias(118, 1) * 2f32.powi(-24);
        assert!((step - 1.0 / 65535.0).abs() < 1e-9);
    }

    #[test]
    fn stripping_the_early_tests_keeps_every_other_instruction() {
        let inst = |op: u32, ops: &[u32]| {
            let mut w = vec![((ops.len() as u32 + 1) << 16) | op];
            w.extend_from_slice(ops);
            w
        };
        let head = [0x0723_0203, 0x10600, 0, 9, 0];
        let keep = [
            inst(17, &[1]),
            inst(16, &[4, 7]),
            inst(229, &[1, 2, 3, 4, 5, 6]),
        ];
        let mut words = head.to_vec();
        words.extend(keep[..2].concat());
        words.extend(inst(16, &[4, 9])); // EarlyFragmentTests
        words.extend(keep[2].clone());
        let mut want = head.to_vec();
        want.extend(keep.concat());
        assert_eq!(super::without_early_tests(&words), want);
    }

    fn inst(op: u32, ops: &[u32]) -> Vec<u32> {
        let mut w = vec![((ops.len() as u32 + 1) << 16) | op];
        w.extend_from_slice(ops);
        w
    }

    fn module(body: &[Vec<u32>]) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x10600, 0, 9, 0];
        w.extend(body.concat());
        w
    }

    #[test]
    fn the_early_tests_are_inserted_for_the_entry_point_only() {
        let entry = inst(15, &[4, 7, 0x6e69_616d, 0]);
        let marked = inst(229, &[1, 2, 3, 4, 5, 6]);
        let words = module(&[inst(17, &[1]), entry.clone(), marked.clone()]);
        let s = super::scan_pixel(&words);
        assert!(s.marked && !s.early && !s.exports);
        assert_eq!(s.entry, Some(7));
        let out = super::with_early_tests(&words, 7, s.after_entries);
        assert_eq!(
            out,
            module(&[inst(17, &[1]), entry, inst(16, &[7, 9]), marked])
        );
        assert!(super::scan_pixel(&out).early);

        let depth = module(&[inst(15, &[4, 7, 0]), inst(16, &[7, 12]), inst(229, &[1])]);
        let s = super::scan_pixel(&depth);
        assert!(s.exports && !s.early);
        let before = super::FEEDBACK_EARLY.load(Ordering::Relaxed);
        // only the pure helper decides: a module with exports never reaches `with_early_tests`
        assert!(!(s.entry.is_some() && !s.early && !s.exports));
        assert_eq!(super::FEEDBACK_EARLY.load(Ordering::Relaxed), before);
    }

    #[test]
    fn the_late_reason_comes_from_the_words() {
        let reason = |ops: &[Vec<u32>]| {
            let mut body = vec![inst(15, &[4, 7, 0]), inst(229, &[1])];
            body.extend_from_slice(ops);
            let s = super::scan_pixel(&module(&body));
            assert!(s.marked);
            (s.discards, s.exports)
        };
        assert_eq!(reason(&[]), (false, false));
        assert_eq!(reason(&[inst(5380, &[])]), (true, false));
        assert_eq!(reason(&[inst(252, &[])]), (true, false));
        assert_eq!(reason(&[inst(4416, &[])]), (true, false));
        for mode in [12, 14, 15, 16, 5027] {
            assert_eq!(reason(&[inst(16, &[7, mode])]), (false, true));
        }
        assert_eq!(reason(&[inst(16, &[7, 12]), inst(252, &[])]), (true, true));
    }

    #[test]
    fn the_feedback_early_env_parses() {
        use super::FeedbackEarly as F;
        assert_eq!(F::parse(None), F::On);
        assert_eq!(F::parse(Some("0")), F::Off);
        assert_eq!(F::parse(Some("all")), F::All);
        assert_eq!(F::parse(Some("1")), F::On);
    }

    #[test]
    fn running_threads_are_left_after_the_limit_and_finished_ones_joined() {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let slow = std::thread::spawn(move || {
            let _ = rx.recv();
        });
        let quick = std::thread::spawn(|| {});
        let t0 = Instant::now();
        let mut all = vec![quick, slow];
        assert!(!join_within(&mut all, Duration::from_millis(50)));
        assert!(t0.elapsed() < Duration::from_secs(2));
        // the finished one was joined, the running one is still ours
        assert_eq!(all.len(), 1);
        tx.send(()).unwrap();
        assert!(join_within(&mut all, Duration::from_secs(5)));
        assert!(all.is_empty());
    }

    #[test]
    fn the_join_limit_env_parses() {
        assert_eq!(join_limit_of(None), Duration::from_millis(3000));
        assert_eq!(join_limit_of(Some(" 250 ")), Duration::from_millis(250));
        assert_eq!(join_limit_of(Some("x")), Duration::from_millis(3000));
    }

    use super::super::tests::{gpu_changes_lock, gpu_or_skip};
    use super::{CompileBudget, Key, Pipelines, Slow, Work, Worker, QUEUED, TEST_DESTROYS};
    use crate::backend::vk::compute::tests::WRITER;
    use ash::vk;

    /// A software driver (the CI's) gives a blob that works but reports no cache hit for it.
    fn reports_cache_hits(gpu: &crate::backend::vk::Gpu) -> bool {
        let props = unsafe { gpu.instance.get_physical_device_properties(gpu.phys) };
        props.device_type != vk::PhysicalDeviceType::CPU
    }

    /// The out-of-process helper's blob round trip: the child process compiles the module on
    /// its own device, the parent re-creates the pipeline from the returned cache blob.
    #[test]
    fn the_helper_blob_round_trips_into_a_pipeline() {
        let _changes = gpu_changes_lock();
        let Some(gpu) = gpu_or_skip() else { return };
        let words = WRITER.to_vec();
        // the test binary has no obvious sibling helper bin: name it explicitly
        let bin = crate::compile_helper::helper_bin_path().expect("the helper bin");
        assert!(bin.is_file(), "{} missing", bin.display());
        std::env::set_var("NATIV64_COMPILE_HELPER_BIN", &bin);
        let (blob, rss) =
            crate::compile_helper::compile_blob(super::driver_vendor(), &words, 0, false, &[])
                .expect("the helper returned a cache blob");
        assert!(!blob.is_empty());
        assert!(rss > 0, "the child peak RSS was measured");
        let bindless = test_bindless(&gpu);
        let persisted = gpu.pipeline_cache();
        let own = unsafe {
            gpu.device
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                .expect("a pipeline cache")
        };
        let cache = if persisted == vk::PipelineCache::null() {
            own
        } else {
            unsafe { gpu.device.destroy_pipeline_cache(own, None) };
            persisted
        };
        let stage = crate::compile_helper::Stage {
            device: &gpu.device,
            cache,
            layout: bindless.layout,
            words: &words,
            required: 0,
            full: false,
        };
        let (p, hit) = stage
            .from_blob(&blob)
            .expect("the pipeline re-created from the blob");
        if reports_cache_hits(&gpu) {
            assert!(hit, "the child's blob is a driver cache hit");
            let again = stage.cached().expect("the merged cache holds the pipeline");
            unsafe { gpu.device.destroy_pipeline(again, None) };
        }
        assert_ne!(p, vk::Pipeline::null());
        unsafe { gpu.device.destroy_pipeline(p, None) };
    }

    /// With static samplers the child must build the same two-set layout, or its blob misses.
    #[test]
    fn the_helper_blob_hits_a_layout_with_static_samplers() {
        let _changes = gpu_changes_lock();
        let Some(gpu) = gpu_or_skip() else { return };
        if gpu.pipeline_cache() != vk::PipelineCache::null() {
            return;
        }
        let bin = crate::compile_helper::helper_bin_path().expect("the helper bin");
        std::env::set_var("NATIV64_COMPILE_HELPER_BIN", &bin);
        let words = WRITER.to_vec();
        let samplers = [crate::shader::resource::SamplerDesc {
            address: [2, 2, 2],
            mag_filter: 1,
            min_filter: 1,
            mip_filter: 2,
            aniso_log2: 0,
            compare: 0,
            reduction: 0,
            lod_bias: 0,
            min_lod: 0,
            max_lod: 4095,
            border: 0,
            depth: false,
        }];
        let (blob, _) = crate::compile_helper::compile_blob(
            super::driver_vendor(),
            &words,
            0,
            false,
            &samplers,
        )
        .expect("the helper returned a cache blob");
        let mut bindless = test_bindless(&gpu);
        let mut sampler_cache = crate::backend::vk::sampler::SamplerCache::new(&gpu);
        let layout = bindless
            .layouts(&samplers, &mut sampler_cache)
            .expect("the layout of the static samplers")
            .layout;
        let cache = unsafe {
            gpu.device
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                .expect("a pipeline cache")
        };
        let stage = crate::compile_helper::Stage {
            device: &gpu.device,
            cache,
            layout,
            words: &words,
            required: 0,
            full: false,
        };
        let (p, hit) = stage.from_blob(&blob).expect("the pipeline");
        assert!(
            hit || !reports_cache_hits(&gpu),
            "the child built the parent's layout"
        );
        unsafe {
            gpu.device.destroy_pipeline(p, None);
            gpu.device.destroy_pipeline_cache(cache, None);
        }
    }

    #[test]
    fn the_helper_threshold_and_switch_parse() {
        assert_eq!(super::HELPER_WORDS, 131072);
        if std::env::var_os("NATIV64_COMPILE_HELPER_WORDS").is_none() {
            assert_eq!(super::helper_words(), 131072);
        }
        // without the env var the helper is on exactly on NVIDIA
        if std::env::var_os("NATIV64_COMPILE_HELPER").is_none() {
            assert_eq!(super::helper_enabled(), super::driver_vendor() == 0x10DE);
        }
    }

    /// Queues one compute job in the worker and wakes it.
    fn enqueue(w: &Worker, job: Slow) {
        QUEUED[0].fetch_add(1, Ordering::Relaxed);
        QUEUED[1].fetch_add(job.work.size(), Ordering::Relaxed);
        w.queue
            .jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .push(job);
        w.queue.wake.notify_all();
    }

    /// Waits until the worker took its job (it is then in flight).
    fn until_taken(w: &Worker) {
        let t0 = Instant::now();
        while !w
            .queue
            .jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .is_empty()
        {
            assert!(t0.elapsed() < Duration::from_secs(10), "never taken");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// The runtime's bindless layout (set 0 and 8 push bytes): `WRITER` uses both, and a driver
    /// may not tolerate a pipeline made with a layout lacking what its module declares (RADV
    /// crashes inside vkCreateComputePipelines).
    fn test_bindless(gpu: &super::Gpu) -> crate::backend::vk::bindless::Bindless<'_> {
        crate::backend::vk::bindless::Bindless::new(gpu).expect("the bindless layout")
    }

    fn compute_job(
        gpu: &super::Gpu,
        layout: vk::PipelineLayout,
        key: Key,
        words: Vec<u32>,
    ) -> Slow {
        Slow {
            helper_slot: false,
            key,
            work: Work::Compute {
                words,
                required: 0,
                full: false,
                samplers: Vec::new(),
            },
            layout,
            device: gpu.device.clone(),
            cache: gpu.pipeline_cache(),
        }
    }

    /// A compile still running when `Pipelines::drop` runs out of join budget leaves the
    /// device `abandoned` (kept, not destroyed) instead of joining the thread.
    #[test]
    fn drop_past_the_join_budget_abandons_the_device() {
        let _changes = gpu_changes_lock();
        let Some(gpu) = gpu_or_skip() else { return };
        let mut p = Pipelines::new(&gpu);
        let w = Worker::spawn(1).expect("a compile thread");
        let key: Key = (0xA8A8, false, Vec::new(), 0);
        enqueue(
            &w,
            compute_job(&gpu, vk::PipelineLayout::null(), key, WRITER.to_vec()),
        );
        // the whole budget is in flight, so the thread that took the job never starts compiling
        let permit = CompileBudget::acquire(CompileBudget::limit());
        until_taken(&w);
        std::thread::sleep(Duration::from_millis(50));
        p.worker[0] = Some(w);
        assert!(!gpu.abandoned());
        drop(p); // joins up to the limit; the thread is still in flight
        assert!(
            gpu.abandoned(),
            "the device must be left abandoned (kept alive), not destroyed"
        );
        drop(permit); // the thread now sees the halt and ends without touching the device
    }

    /// `drain` destroys a built pipeline whose key is no longer `Pending` (nobody waits for it).
    #[test]
    fn drain_destroys_a_built_result_nobody_waits_for() {
        let _changes = gpu_changes_lock();
        let Some(gpu) = gpu_or_skip() else { return };
        let bindless = test_bindless(&gpu);
        let layout = bindless.layout;
        let key: Key = (0xB0B0, false, Vec::new(), 0);
        let w = Worker::spawn(1).expect("a compile thread");
        enqueue(&w, compute_job(&gpu, layout, key.clone(), WRITER.to_vec()));
        let before = TEST_DESTROYS.load(Ordering::Relaxed);
        let mut p = Pipelines::new(&gpu);
        p.worker[0] = Some(w);
        // drain until the worker's answer is taken in (the key is in no outcome: destroyed)
        let t0 = Instant::now();
        while TEST_DESTROYS.load(Ordering::Relaxed) == before {
            assert!(t0.elapsed() < Duration::from_secs(30), "never built");
            p.drain();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            TEST_DESTROYS.load(Ordering::Relaxed),
            before + 1,
            "the orphaned pipeline must be destroyed"
        );
        assert!(
            !p.map.contains_key(&key),
            "nothing is inserted for a key that is not pending"
        );
        drop(p); // stops and joins the idle worker
    }

    /// A compile that finishes after the halt destroys its own pipeline and hands out nothing.
    #[test]
    fn a_compile_finishing_after_the_halt_destroys_its_own_pipeline() {
        let _changes = gpu_changes_lock();
        let Some(gpu) = gpu_or_skip() else { return };
        let bindless = test_bindless(&gpu);
        let layout = bindless.layout;
        let key: Key = (0xC0C0, false, Vec::new(), 0);
        let mut w = Worker::spawn(1).expect("a compile thread");
        // hold the compile at its start until the halt has landed, whatever the load
        let gate: std::sync::Arc<(std::sync::Mutex<bool>, std::sync::Condvar)> =
            std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        *w.gate.lock().unwrap_or_else(|e| e.into_inner()) = Some(gate.clone());
        enqueue(&w, compute_job(&gpu, layout, key, WRITER.to_vec()));
        until_taken(&w);
        let before = TEST_DESTROYS.load(Ordering::Relaxed);
        w.stop.store(true, Ordering::Release);
        // like `Pipelines::drop`: close the queue and wake the worker so it sees the halt
        // even if it already went back to sleep after its compile
        w.queue.jobs.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
        w.queue.wake.notify_all();
        // the halt is set: let the compile run, it will finish after the halt
        *gate.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        gate.1.notify_all();
        let t0 = Instant::now();
        while !w.threads.iter().all(|t| t.is_finished()) {
            assert!(
                t0.elapsed() < Duration::from_secs(60),
                "the thread never ended"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        for t in w.threads.drain(..) {
            t.join().expect("the compile thread panicked");
        }
        assert_eq!(
            TEST_DESTROYS.load(Ordering::Relaxed),
            before + 1,
            "the pipeline made after the halt must be destroyed by its own thread"
        );
        assert!(
            w.done.try_recv().is_err(),
            "nothing is handed out after the halt"
        );
    }
}

#[cfg(test)]
mod driver_cap_tests {
    use super::*;

    #[test]
    fn amd_caps_the_module_words_below_the_default() {
        assert_eq!(cap_of_vendor(0x1002), AMD_MODULE_WORDS);
        const { assert!(AMD_MODULE_WORDS < MAX_MODULE_WORDS) };
        assert_eq!(cap_of_vendor(0x10de), MAX_MODULE_WORDS);
    }

    #[test]
    fn the_async_allowance_is_clamped_only_under_a_lowered_driver_cap() {
        let nv = cap_of_vendor(0x10de);
        assert_eq!(
            async_cap(nv, MAX_ASYNC_MODULE_WORDS),
            MAX_ASYNC_MODULE_WORDS
        );
        assert_eq!(async_cap(nv, MAX_MODULE_WORDS), MAX_MODULE_WORDS);
        let amd = cap_of_vendor(0x1002);
        assert_eq!(async_cap(amd, MAX_ASYNC_MODULE_WORDS), AMD_MODULE_WORDS);
        assert_eq!(async_cap(amd, 1000), 1000);
    }
}

#[cfg(test)]
mod residency_tests {
    use super::*;

    /// `(index, last_used, words)` resident entries.
    fn r(entries: &[(u64, usize)]) -> Vec<(usize, u64, usize)> {
        entries
            .iter()
            .enumerate()
            .map(|(i, &(last, w))| (i, last, w))
            .collect()
    }

    #[test]
    fn an_in_flight_pipeline_is_never_evicted() {
        // over budget, but the only entry is still in flight (last_used > done)
        let e = r(&[(10, 1000)]);
        assert!(lru_evict(&e, 5, 0, 0).is_empty());
        // the finished one is evicted, the in-flight one stays
        let e = r(&[(3, 1000), (10, 1000)]);
        assert_eq!(lru_evict(&e, 5, 0, 0), vec![0]);
        // one stamped with the newest finished batch is in the batch being recorded: stays
        let e = r(&[(5, 1000), (10, 1000)]);
        assert!(lru_evict(&e, 5, 0, 0).is_empty());
        // once a newer batch has finished, the older one is evicted again
        assert_eq!(lru_evict(&e, 6, 0, 0), vec![0]);
    }

    #[test]
    fn eviction_is_least_recently_used_first_until_the_budget_fits() {
        let e = r(&[(7, 100), (2, 100), (5, 100), (1, 100)]);
        // 400 words resident, budget 150: evict stamps 1 and 2 (oldest first), 200 left > 150,
        // so also stamp 5 -> 100 left; stamp 7 stays.
        assert_eq!(lru_evict(&e, 100, 150, 1024), vec![3, 1, 2]);
    }

    #[test]
    fn the_count_budget_alone_evicts_down_to_it() {
        let e = r(&[(1, 10), (2, 10), (3, 10)]);
        assert_eq!(lru_evict(&e, 100, usize::MAX, 1), vec![0, 1]);
        assert!(lru_evict(&e, 100, usize::MAX, 3).is_empty());
    }

    #[test]
    fn nothing_to_evict_when_already_under_budget() {
        let e = r(&[(1, 10), (2, 20)]);
        assert!(lru_evict(&e, 100, 30, 2).is_empty());
        assert!(lru_evict(&[], 100, 0, 0).is_empty());
    }

    fn built_stub(words: usize) -> Built {
        Built {
            pipeline: vk::Pipeline::null(),
            mesh: false,
            task: false,
            layouts: Layouts {
                layout: vk::PipelineLayout::null(),
                set1: None,
            },
            rows: Vec::new(),
            pointers: Vec::new(),
            color: Vec::new(),
            depth: None,
            vertex_slots: Vec::new(),
            strip_cut: false,
            topology_type: 0,
            topology: vk::PrimitiveTopology::POINT_LIST,
            words,
        }
    }

    #[test]
    fn a_steady_state_under_budget_visits_no_entry() {
        // 1000 resident pipelines under both default budgets, looked up again and again:
        // the eviction scan must not visit a single entry.
        let mut map: HashMap<Key, Entry> = HashMap::default();
        for i in 0..1000u64 {
            map.insert(
                (i, false, Vec::new(), 32),
                Entry {
                    outcome: Outcome::Built(built_stub(1000)),
                    last_used: 1,
                },
            );
        }
        let words = 1000 * 1000;
        let before = TEST_EVICT_SCAN_ITEMS.load(Ordering::Relaxed);
        for _ in 0..10_000 {
            assert!(matches!(
                evict_scan(&map, None, words, map.len(), 1, None),
                Scan::Fits
            ));
        }
        assert_eq!(
            TEST_EVICT_SCAN_ITEMS.load(Ordering::Relaxed),
            before,
            "steady state under budget: no map entry visited"
        );
        // over the word budget the scan runs and counts its items, with the same rows as before
        let over = resident_words_budget() + 1;
        let Scan::Rows(rows) = evict_scan(&map, None, over, map.len(), 1, None) else {
            panic!("over the word budget: the scan must run")
        };
        assert_eq!(rows.len(), 1000);
        assert_eq!(
            TEST_EVICT_SCAN_ITEMS.load(Ordering::Relaxed),
            before + 1000
        );
        // the protected key is still excluded from the scan
        let protect = (0u64, false, Vec::new(), 32);
        let Scan::Rows(rows) = evict_scan(&map, Some(&protect), over, map.len(), 1, None) else {
            panic!("over the word budget: the scan must run")
        };
        assert_eq!(rows.len(), 999);
        assert!(!rows.iter().any(|&(k, _, _)| k == &protect));
    }

    #[test]
    fn an_over_budget_map_with_nothing_eligible_is_scanned_once_per_done() {
        // 2500 resident entries over the count budget, none eligible (last_used >= done):
        // 10,000 lookups must trigger at most one scan.
        let mut map: HashMap<Key, Entry> = HashMap::default();
        for i in 0..2500u64 {
            map.insert(
                (i, false, Vec::new(), 32),
                Entry {
                    outcome: Outcome::Built(built_stub(10)),
                    last_used: 10,
                },
            );
        }
        let over_count = map.len(); // 2500 > resident_count_budget()
        let before = TEST_EVICT_SCAN_ITEMS.load(Ordering::Relaxed);
        let mut known_empty_at = None;
        for _ in 0..10_000 {
            match evict_scan(&map, None, 0, over_count, 5, known_empty_at) {
                Scan::Rows(rows) => {
                    let resident: Vec<(usize, u64, usize)> = rows
                        .iter()
                        .enumerate()
                        .map(|(i, &(_, last, w))| (i, last, w))
                        .collect();
                    assert!(lru_evict(&resident, 5, usize::MAX, resident_count_budget()).is_empty());
                    known_empty_at = Some(5);
                }
                Scan::KnownEmpty => {}
                Scan::Fits => panic!("over the count budget: the scan must run"),
            }
        }
        assert!(
            TEST_EVICT_SCAN_ITEMS.load(Ordering::Relaxed) - before <= map.len(),
            "done_through unchanged: at most one scan over 10,000 lookups"
        );
        // when done_through moves past the stamps, the entries become eligible and the scan
        // runs again, evicting down to the count budget
        let before = TEST_EVICT_SCAN_ITEMS.load(Ordering::Relaxed);
        let Scan::Rows(rows) = evict_scan(&map, None, 0, over_count, 11, known_empty_at) else {
            panic!("done moved: the scan must run again")
        };
        let resident: Vec<(usize, u64, usize)> = rows
            .iter()
            .enumerate()
            .map(|(i, &(_, last, w))| (i, last, w))
            .collect();
        let picks = lru_evict(&resident, 11, usize::MAX, resident_count_budget());
        assert_eq!(picks.len(), 2500 - resident_count_budget());
        assert_eq!(
            TEST_EVICT_SCAN_ITEMS.load(Ordering::Relaxed),
            before + map.len()
        );
    }
}
