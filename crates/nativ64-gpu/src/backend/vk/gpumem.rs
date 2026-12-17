//! GPU memory (chunk 10a, `docs/shaders.md`, Chunk 10 design): title addresses are host
//! addresses, so the backend imports the host pages a draw reads and hands the shader (and the
//! vertex and index bindings) device addresses translated **on the CPU**.
//!
//! `GpuMemory` keeps the imports by host range. A miss imports the run of committed pages the
//! memory table reports around the address (`nativ64::api_ms_win_core_memory::committed_run`,
//! carried into the adjacent allocations an access runs into: `committed_span`), or the memory of a descriptor heap that owns its own (`descriptor::heap_ranges`); anything
//! else (an address outside both, a page that is not committed) does not translate, and the
//! caller skips the draw. The ranges the table or a heap records as changed
//! (`take_gpu_changes`) drop the imports overlapping them at the start of each submission:
//! the queue is idle between submissions, so a dropped import is never in use.
//!
//! Imports never overlap: a new range that overlaps imports is imported as their union (see
//! `UNION_CAP`), so that two ranges across a window's end do not evict each other forever.
//! Ranges that only touch stay separate imports. Commits are not recorded as changes: a run that
//! grew after its import (more pages committed next to it) is imported again, bigger, when a
//! translate runs past the old import. A replaced import is kept (`retired`) until the next
//! `sync`, since commands already recorded in the submission in progress name its buffer; that
//! `sync` reports its range as dropped, so the view records pointing into it are written again.
//!
//! One import lies in one host mapping: amdgpu refuses a host pointer range that spans two
//! (anonymous ones included, which a pool view replaced by ordinary memory leaves behind, or the
//! pool's own dma-buf views next to ordinary memory). After a refusal the boundaries of the
//! kernel's mappings inside the range are kept (`cuts`), no window crosses them, and the access
//! is planned again; an access that itself spans one is not translated.
//!
//! shortcuts: a run is imported in windows of `WINDOW` (an access longer than the window gets
//! its own import, so a driver limit on the allocation size surfaces as an import error,
//! logged, and the draw is skipped); the run is shrunk inwards to the import alignment, so a
//! run smaller than it cannot be imported;
//! a pointer stored in memory is not translated (the stage is skipped instead, see
//! `Translated::memory_addresses`).

use super::{log_once, log_once_pattern, profile, Gpu, HostBuffer};
use crate::fx::HashMap;
use ash::vk;
use nativ64::api_ms_win_core_memory as table;
use std::collections::{BTreeMap, BTreeSet};

/// Device addresses must fit a 48-bit base (a built V# keeps 48 bits), which the shader
/// sign-extends from bit 47 as the hardware does: below `2^47`, or in the upper canonical half
/// (RADV places its addresses from `0xffff_8000_0000_0000`).
const ADDRESS_LOWER: u64 = 1 << 47;
const ADDRESS_UPPER: u64 = 0xffff_8000_0000_0000;

/// Whether the device range `address..address + len` is expressible in a 48-bit base.
fn address_fits(address: u64, len: u64) -> bool {
    if address < ADDRESS_LOWER {
        address
            .checked_add(len)
            .is_some_and(|end| end <= ADDRESS_LOWER)
    } else {
        // a range may end exactly at the top (wrapping to 0), never past it
        address >= ADDRESS_UPPER
            && address
                .checked_add(len)
                .map_or(address.wrapping_add(len) == 0, |_| true)
    }
}

/// `NATIV64_VA_LOG=1`: every import or pool span made is noted (sequence, kind, device range,
/// host range); `dump_va_log` prints them when a fence wait runs long, so that an address
/// the kernel reports in a GPU fault can be matched to what we gave the shaders.
static VA_LOG: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

fn va_log_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NATIV64_VA_LOG").as_deref() == Ok("1"))
}

fn note_va(kind: &str, dev: u64, host: (usize, usize)) {
    if !va_log_on() {
        return;
    }
    let mut l = VA_LOG.lock().unwrap();
    let n = l.len();
    l.push(format!(
        "va-log #{n} {kind} device {dev:#x}..{:#x} host {:#x}..{:#x}",
        dev + (host.1 - host.0) as u64,
        host.0,
        host.1
    ));
}

/// Prints the notes of `note_va` and the pool's chunks, once.
pub(super) fn dump_va_log() {
    if !va_log_on() {
        return;
    }
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    for l in VA_LOG.lock().unwrap().iter() {
        eprintln!("nativ64-gpu: {l}");
    }
    for (a, b) in crate::xmem::chunk_ranges() {
        eprintln!("nativ64-gpu: va-log chunk device {a:#x}..{b:#x}");
    }
}

/// The most sparse address space the scattered pool ranges hold at once (the driver's whole
/// sparse space is 4 GiB).
const SPARSE_CAP: usize = 1 << 30;

/// The most a miss imports around the address (more when the access itself is longer): the
/// driver pins the host pages of an import, and a title can commit a multi-gigabyte run (2.2 GB
/// in the first title) of which a draw reads a few megabytes.
const WINDOW: usize = 8 << 20;
/// Window over pool-backed (shared) memory: the driver pins, and so populates, all of an import,
/// and the title commits big pools it touches sparsely, so those imports stay small.
const POOL_WINDOW: usize = 256 << 10;
/// Marks a length asked of `translate_span` as an estimate, not one the title declared: only a
/// declared one carries the import into the next allocations.
pub const ESTIMATE: u64 = 1 << 63;

/// Where a title address lives on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapped {
    pub buffer: vk::Buffer,
    /// Offset of the address in `buffer`.
    pub offset: u64,
    /// The device address of the same byte.
    pub address: vk::DeviceAddress,
}

/// The bytes after a root descriptor's address made reachable in pool memory of the device (cut
/// where the pool's views end): nothing is pinned for them, and a shader that reads past what is
/// reachable hangs the GPU. The first title reads a 2.3 MB buffer through one.
const POOL_ROOT_SPAN: usize = 8 << 20;

/// An import already holding this many bytes after a root descriptor's address in the pool (or
/// the span asked for if bigger, or the whole run if shorter) serves it: asking for the run at
/// every new page would grow a sparse buffer each time.
const POOL_ROOT_HELD: usize = 4 << 20;

/// What `pool_root` asks for, in bytes from the address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ask {
    /// An import that already holds them.
    Held(usize),
    /// Importing them if need be.
    Import(usize),
}

/// The device side of a root descriptor whose address starts a pool run of `run` bytes, of
/// which `span` are asked for: an import already holding enough, else the whole run, else (the
/// run cannot be imported) the span. None leaves the paths outside the pool to try.
fn pool_root<T>(span: usize, run: usize, mut get: impl FnMut(Ask) -> Option<T>) -> Option<T> {
    get(Ask::Held(run.min(span.max(POOL_ROOT_HELD))))
        .or_else(|| get(Ask::Import(run)))
        .or_else(|| (span < run).then(|| get(Ask::Import(span))).flatten())
}

/// The most `prepare` merges into one import: windows that only touch (no overlap) stop
/// merging there. Overlapping windows (an access running past its window) always merge.
const MERGE_CAP: usize = WINDOW;

/// The most the union of a new range with the imports it overlaps may span; past it the new
/// range replaces them alone. Measured on a 900 s run of the first title (unions simulated on
/// its imports, never retiring idle ones, so an upper bound): 681 unions, 678 up to 32 MiB,
/// two up to 64 MiB, the biggest 108 MiB. The cap is above all of them: past it, two ranges
/// would evict each other again.
const UNION_CAP: usize = 128 << 20;

/// What to import for `start..end`, which overlaps the imports `olds`: the union of them all,
/// each old one clipped to `run` (the committed memory they lie in now: an import must only
/// cover mapped memory, and an old one may reach past it until the next `sync` drops it), or
/// `start..end` alone when that spans more than `cap` bytes. The cap does not apply when one of
/// them is longer than it by itself (one view can be): it would be imported again each time the
/// other replaced it. Imports are disjoint, so the union overlaps no import beyond `olds`.
fn union(
    (start, end): (usize, usize),
    olds: &[(usize, usize)],
    run: (usize, usize),
    cap: usize,
) -> (usize, usize) {
    let (lo, hi) = olds.iter().fold((start, end), |(lo, hi), &(a, b)| {
        (lo.min(a.max(run.0)), hi.max(b.min(run.1)))
    });
    let long = end - start > cap || olds.iter().any(|&(a, b)| b - a > cap);
    if hi - lo <= cap || long {
        (lo, hi)
    } else {
        (start, end)
    }
}

/// A window a miss imports, with the aligned run it lies in (an access into the next
/// allocation makes it longer, see `run_around`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Need {
    start: usize,
    end: usize,
    run: (usize, usize),
}

/// `va..va+len` (at least 1 byte) as host addresses.
fn bounds(va: u64, len: u64) -> Option<(usize, usize)> {
    let at = usize::try_from(va).ok()?;
    let end = at.checked_add(usize::try_from(len.max(1)).ok()?)?;
    Some((at, end))
}

/// The imports covering `needs`: windows that overlap merge, and windows of overlapping runs
/// that touch merge while the result stays within `cap` bytes.
fn coalesce(mut needs: Vec<Need>, cap: usize) -> Vec<(usize, usize)> {
    needs.sort_unstable_by_key(|n| (n.start, n.end));
    let mut out: Vec<Need> = Vec::new();
    for n in needs {
        if let Some(last) = out.last_mut() {
            let merged_end = last.end.max(n.end);
            let same_memory = n.run.0 < last.run.1 && last.run.0 < n.run.1;
            if n.start < last.end
                || (n.start == last.end && same_memory && merged_end - last.start <= cap)
            {
                last.end = merged_end;
                last.run = (last.run.0.min(n.run.0), last.run.1.max(n.run.1));
                continue;
            }
        }
        out.push(n);
    }
    out.into_iter().map(|n| (n.start, n.end)).collect()
}

/// The part of the window `lo..hi` an import of the access `at..end` pins: the access, grown
/// on each side while the pages are resident (`mincore`), aligned outwards to `align` within
/// the window. Pinning a page the title never touched makes the kernel give it real memory
/// (anonymous memory reads the shared zero page until then), so the pages past the ones the
/// title wrote stay out until an access reaches them. The whole window when the kernel cannot
/// tell.
fn resident_extent(window: (usize, usize), access: (usize, usize), align: usize) -> (usize, usize) {
    const PAGE: usize = 4096;
    let (lo, hi) = window;
    let base = lo & !(PAGE - 1);
    let mut v = vec![0u8; (hi - base).div_ceil(PAGE)];
    // SAFETY: `v` holds one byte per page of the page-aligned range.
    if unsafe { libc::mincore(base as *mut libc::c_void, hi - base, v.as_mut_ptr()) } != 0 {
        return window;
    }
    let resident: Vec<bool> = v.iter().map(|b| b & 1 != 0).collect();
    let (first, last) = grow_resident(
        &resident,
        (access.0 - base) / PAGE,
        (access.1 - 1 - base) / PAGE,
    );
    let start = (base + first * PAGE) / align * align;
    let end = (base + (last + 1) * PAGE).next_multiple_of(align);
    (start.max(lo), end.min(hi))
}

/// `first..=last` (page indices) grown on each side over the pages `resident` says are.
fn grow_resident(resident: &[bool], mut first: usize, mut last: usize) -> (usize, usize) {
    while first > 0 && resident[first - 1] {
        first -= 1;
    }
    while last + 1 < resident.len() && resident[last + 1] {
        last += 1;
    }
    (first, last)
}

/// What an import's device range is: pages of the host the driver pinned, or (with the xmem pool
/// in device memory) a run of consecutive slots of a pool chunk, which costs no driver call and
/// pins nothing.
enum Source<'g> {
    Host(HostBuffer<'g>),
    Pool {
        buffer: vk::Buffer,
        address: vk::DeviceAddress,
    },
    /// A sparse buffer bound to pool slots that are not consecutive (pins nothing; counts
    /// against `SPARSE_CAP`).
    Sparse(super::pool::SparseBuffer<'g>),
}

impl Source<'_> {
    fn handle(&self) -> vk::Buffer {
        match self {
            Source::Host(h) => h.buffer,
            Source::Pool { buffer, .. } => *buffer,
            Source::Sparse(b) => b.buffer,
        }
    }

    fn address(&self) -> vk::DeviceAddress {
        match self {
            Source::Host(h) => h.address,
            Source::Pool { address, .. } => *address,
            Source::Sparse(b) => b.address,
        }
    }

    /// Bytes of host memory the driver pins for it (what the import cap counts).
    fn pinned(&self) -> usize {
        match self {
            Source::Host(h) => h.len,
            Source::Pool { .. } | Source::Sparse(_) => 0,
        }
    }

    /// Bytes of sparse address space it takes.
    fn sparse_len(&self) -> usize {
        match self {
            Source::Sparse(b) => b.len,
            _ => 0,
        }
    }

    fn is_pool(&self) -> bool {
        matches!(self, Source::Pool { .. })
    }
}

struct Import<'g> {
    end: usize,
    buffer: Source<'g>,
    /// The `epoch` of the last submission that translated an address in it.
    used: u64,
}

/// Imports unused for this many submissions are dropped: the driver pins (and populates) the
/// pages of an import, so an import nobody reads any more only holds host memory.
const IDLE_SUBMISSIONS: u64 = 300;
/// An import used in the submission that just finished or the one before it is never dropped
/// for the cap, and does not count toward it: the next submission translates it again, and
/// dropping it made every frame import (and rewrite the view records of) what the last one
/// had imported. Nor is one used since the previous frame began (`end_frame`): a frame of
/// dozens of submissions has a working set above the cap in heavy scenes, and dropping the
/// part its first submissions used made each frame import thousands of windows again
/// (seconds per frame).
const PROTECTED_SUBMISSIONS: u64 = 1;
/// Most bytes kept imported across submissions beyond the protected imports (see
/// `PROTECTED_SUBMISSIONS`): past it, the least recently used of the others go.
/// An import maps memory the title already has (no copy, no VRAM), but a cap below the working
/// set of the view records made every submission drop dozens of windows and rewrite thousands
/// of view records to import them again (tens of ms per frame). `NATIV64_IMPORT_CAP_MB`
/// overrides it for measurement.
const IMPORT_CAP: usize = 2048 << 20;
/// All imports, protected ones included, stay within this many times the cap: without presents
/// (loading, transitions) the previous frame never ends, and everything imported since would
/// stay protected, so pinned, for good.
const HARD_CAP_FACTOR: usize = 2;

fn import_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("NATIV64_IMPORT_CAP_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(IMPORT_CAP, |mb| mb << 20)
    })
}

/// Where one host mapping ends or begins strictly inside `start..end`, from the text of
/// `/proc/self/maps`.
fn mapping_bounds(maps: &str, start: usize, end: usize) -> Vec<usize> {
    maps.lines()
        .filter_map(|l| l.split(' ').next()?.split_once('-'))
        .flat_map(|(a, b)| [a, b])
        .filter_map(|a| usize::from_str_radix(a, 16).ok())
        .filter(|&a| start < a && a < end)
        .collect()
}

/// `lo..hi`, around `at` (inside it), cut at the nearest of `cuts`.
fn cut_around(cuts: &BTreeSet<usize>, at: usize, (lo, hi): (usize, usize)) -> (usize, usize) {
    let below = cuts.range(..=at).next_back().map_or(lo, |&c| lo.max(c));
    let above = cuts.range(at + 1..).next().map_or(hi, |&c| hi.min(c));
    (below, above)
}

/// Ranges `GpuMemory::drop_changed` handled, for the next `sync` to report.
#[derive(Default)]
struct Carried {
    dropped: Vec<(usize, usize)>,
    changed: Vec<(usize, usize)>,
}

pub struct GpuMemory<'g> {
    gpu: &'g Gpu,
    imports: BTreeMap<usize, Import<'g>>,
    /// The `(start, end)` ranges the driver refused to import: not asked again (a frame would
    /// repeat the failing `vkAllocateMemory` for every draw) until memory there changes.
    refused: BTreeSet<(usize, usize)>,
    /// Boundaries of host mappings learnt from refused imports, until memory there changes: no
    /// import crosses one.
    cuts: BTreeSet<usize>,
    /// The addresses whose estimated span was logged as cut at an allocation border.
    cut_spans: BTreeSet<usize>,
    /// The text of `/proc/self/maps` read for a refusal, kept until the next `sync` so that a
    /// frame of refusals reads it once (it is a long file on a title with many mappings).
    maps: Option<String>,
    /// Imports replaced by a bigger one during the submission in progress, by start.
    retired: Vec<(usize, Import<'g>)>,
    /// Per pool page a span was asked from, the end of what it may reach (the remap gate keeps the
    /// pool's views as they are during a submission).
    pool_runs: HashMap<usize, usize>,
    /// Submissions that synced.
    epoch: u64,
    /// The ranges the last `sync` saw changed (the placed images over them go too).
    changed: Vec<(usize, usize)>,
    /// The `(start, end)` title ranges of the imports the last `sync` dropped.
    dropped: Vec<(usize, usize)>,
    /// What `drop_changed` dropped and saw changed since the last `sync`, which reports it.
    carried: Carried,
    /// The `epoch` the frame in progress began at (`end_frame`).
    frame_start: u64,
    /// The `epoch` the previous frame began at: imports used since are protected from the cap
    /// (None before two frames ended).
    last_frame_start: Option<u64>,
}

impl<'g> GpuMemory<'g> {
    pub fn new(gpu: &'g Gpu) -> Self {
        table::watch_gpu_changes();
        crate::xmem::return_big_blocks_to_the_host();
        GpuMemory {
            gpu,
            imports: BTreeMap::new(),
            refused: BTreeSet::new(),
            cuts: BTreeSet::new(),
            cut_spans: BTreeSet::new(),
            maps: None,
            retired: Vec::new(),
            pool_runs: HashMap::default(),
            epoch: 0,
            changed: Vec::new(),
            dropped: Vec::new(),
            carried: Carried::default(),
            frame_start: 0,
            last_frame_start: None,
        }
    }

    /// A frame was presented: the imports it and the next one use are kept over the cap.
    pub fn end_frame(&mut self) {
        self.last_frame_start = Some(self.frame_start);
        self.frame_start = self.epoch;
    }

    /// The title ranges `(start, end)` of the imports the last `sync` dropped: what was
    /// translated into them has another device address now.
    pub fn dropped(&self) -> &[(usize, usize)] {
        &self.dropped
    }

    /// The ranges the last `sync` saw changed.
    pub fn changed(&self) -> &[(usize, usize)] {
        &self.changed
    }

    /// The device ranges `(start, end)` a submission in progress may use, sorted: the imports
    /// those replaced during it, and the pool's chunks (a span replaced by a bigger one leaves
    /// records into its chunk).
    pub fn device_ranges(&self) -> Vec<(u64, u64)> {
        let live = self.imports.iter().map(|(&s, i)| (s, i));
        let mut out: Vec<(u64, u64)> = live
            .chain(self.retired.iter().map(|(s, i)| (*s, i)))
            .map(|(s, i)| (i.buffer.address(), i.buffer.address() + (i.end - s) as u64))
            .chain(crate::xmem::chunk_ranges())
            .collect();
        out.sort_unstable();
        out
    }

    /// Bytes imported.
    pub fn imported_bytes(&self) -> usize {
        self.imports.values().map(|i| i.buffer.pinned()).sum()
    }

    /// Drops the imports not used for `idle` submissions, then the least recently used while
    /// more than `cap` bytes are imported, not counting (and never dropping) the imports used in
    /// the last `PROTECTED_SUBMISSIONS + 1` submissions or since the previous frame began; then
    /// the least recently used of all while more than `HARD_CAP_FACTOR * cap` bytes are imported.
    /// True when any went.
    fn retire(&mut self, idle: u64, cap: usize) -> bool {
        let epoch = self.epoch;
        let before = self.imports.len();
        let dropped = &mut self.dropped;
        self.imports.retain(|&s, i| {
            // pool spans pin nothing and records may point into them: they go only when the
            // memory they cover changes
            let keep = i.buffer.is_pool() || epoch - i.used <= idle;
            if !keep {
                dropped.push((s, i.end));
            }
            keep
        });
        let since = self.last_frame_start.unwrap_or(u64::MAX);
        let protected = |i: &Import<'_>| epoch - i.used <= PROTECTED_SUBMISSIONS || i.used >= since;
        let mut bytes: usize = self
            .imports
            .values()
            .filter(|i| !protected(i))
            .map(|i| i.buffer.pinned())
            .sum();
        if bytes > cap {
            let mut by_age: Vec<(u64, usize)> = self
                .imports
                .iter()
                .filter(|(_, i)| !protected(i) && !i.buffer.is_pool())
                .map(|(&s, i)| (i.used, s))
                .collect();
            by_age.sort_unstable();
            for (_, s) in by_age {
                if bytes <= cap {
                    break;
                }
                if let Some(i) = self.imports.remove(&s) {
                    bytes -= i.buffer.pinned();
                    self.dropped.push((s, i.end));
                }
            }
        }
        let hard = cap.saturating_mul(HARD_CAP_FACTOR);
        let mut all = self.imported_bytes();
        if all > hard {
            let mut by_age: Vec<(u64, usize)> = self
                .imports
                .iter()
                .filter(|(_, i)| !i.buffer.is_pool())
                .map(|(&s, i)| (i.used, s))
                .collect();
            by_age.sort_unstable();
            for (_, s) in by_age {
                if all <= hard {
                    break;
                }
                if let Some(i) = self.imports.remove(&s) {
                    all -= i.buffer.pinned();
                    self.dropped.push((s, i.end));
                }
            }
        }
        self.imports.len() != before
    }

    /// How many ranges are imported.
    pub fn imports(&self) -> usize {
        self.imports.len()
    }

    /// How many replaced imports are waiting for the submission to finish.
    pub fn retired(&self) -> usize {
        self.retired.len()
    }

    /// Drops the imports overlapping a range the memory table or a heap recorded as changed.
    /// Called with the GPU idle. True when anything changed (device addresses may differ now).
    #[cfg(test)]
    pub fn sync(&mut self) -> bool {
        self.sync_keeping(|_| Vec::new())
    }

    /// `sync`, where `held` gets the `(start, end)` ranges of the imports about to go for being
    /// idle (in address order) and answers, one flag each, whether a record still holds an
    /// address in them: those are used (shaders read them through the view table every
    /// submission without a translate), so they stay.
    pub fn sync_keeping(&mut self, held: impl FnOnce(&[(usize, usize)]) -> Vec<bool>) -> bool {
        // a replaced import goes now: what was translated into it (view records) has another
        // device address, like a dropped one's, or it would keep naming freed memory
        self.dropped.clear();
        self.pool_runs.clear();
        self.maps = None;
        let Carried {
            dropped: carried_drops,
            changed: carried_changes,
        } = std::mem::take(&mut self.carried);
        self.dropped.extend(carried_drops);
        let replaced = std::mem::take(&mut self.retired);
        self.dropped
            .extend(replaced.iter().map(|(s, i)| (*s, i.end)));
        drop(replaced);
        let replaced = !self.dropped.is_empty();
        self.epoch += 1;
        self.changed = table::take_gpu_changes();
        let changed = !self.changed.is_empty() || !carried_changes.is_empty();
        let mut any = changed || replaced;
        if changed {
            let changes = std::mem::take(&mut self.changed);
            self.forget(&changes);
            self.changed = changes;
        }
        self.changed.extend(carried_changes);
        self.keep_held(IDLE_SUBMISSIONS, held);
        any |= self.retire(IDLE_SUBMISSIONS, import_cap());
        // the imports over every range changed before this sync are gone: pool slots left
        // with no view since the previous one can give their zero pages back
        crate::xmem::note_gpu_sync();
        crate::xmem::release_unviewed();
        any
    }

    /// Marks used the imports idle for more than `idle` submissions that `held` says a record
    /// still points into.
    fn keep_held(&mut self, idle: u64, held: impl FnOnce(&[(usize, usize)]) -> Vec<bool>) {
        let epoch = self.epoch;
        let idle: Vec<(usize, usize)> = self
            .imports
            .iter()
            .filter(|(_, i)| epoch - i.used > idle && !i.buffer.is_pool())
            .map(|(&s, i)| (s, i.end))
            .collect();
        if idle.is_empty() {
            return;
        }
        for ((s, _), keep) in idle.iter().zip(held(&idle)) {
            if let Some(i) = self.imports.get_mut(s).filter(|_| keep) {
                i.used = epoch;
            }
        }
    }

    /// Drops now the imports over ranges the title changed since the last `sync`, for a
    /// submission that is not a replay (a present): the driver takes every import into each
    /// submission, and one over pages that became a shared mapping makes it reject them
    /// all. The next `sync` reports what went (`dropped`, `changed`) as if it had done it.
    pub fn drop_changed(&mut self) {
        let changes = table::take_gpu_changes();
        if changes.is_empty() {
            return;
        }
        let before = self.dropped.len();
        self.forget(&changes);
        let gone: Vec<_> = self.dropped.drain(before..).collect();
        self.carried.dropped.extend(gone);
        self.carried.changed.extend(changes);
    }

    pub fn forget(&mut self, changes: &[(usize, usize)]) {
        // what was learnt about the mappings there no longer holds
        let touched = |s: usize, e: usize| {
            changes
                .iter()
                .any(|&(a, n)| a <= e && s <= a.saturating_add(n))
        };
        self.refused.retain(|&(s, e)| !touched(s, e));
        self.cuts.retain(|&c| !touched(c, c));
        let dropped = &mut self.dropped;
        self.imports.retain(|&start, i| {
            let hit = changes
                .iter()
                .any(|&(a, n)| a < i.end && start < a.saturating_add(n));
            if hit {
                dropped.push((start, i.end));
            }
            !hit
        });
        // Pool spans are not kept for good (a bigger one replaces them silently), so a record may
        // point into pool memory no span covers now: every change is reported.
        if crate::xmem::chunked() {
            dropped.extend(changes.iter().map(|&(a, n)| (a, a.saturating_add(n))));
        }
    }

    /// The device side of `len` bytes (at least 1) at title address `va`, importing the memory
    /// on first use; None when the address is not memory we can import, or the range runs out
    /// of what is imported.
    pub fn translate(&mut self, va: u64, len: u64) -> Option<Mapped> {
        let (at, end) = bounds(va, len)?;
        if profile::enabled() {
            crate::xmem::note_gpu_access(at, end - at);
        }
        if let Some(m) = self.hit(at, end) {
            return Some(m);
        }
        if crate::xmem::chunked() {
            if let Some(done) = self.import_pool(at, end) {
                done?;
                return self.hit(at, end);
            }
        }
        let need = self.plan(at, end)?;
        let known = self.cuts.len();
        if self.import(need.start, need.end).is_none() {
            if self.cuts.len() == known {
                return None;
            }
            // the refusal showed where the host mappings end: once more, within them
            let need = self.plan(at, end)?;
            self.import(need.start, need.end)?;
        }
        self.hit(at, end)
    }

    /// The device side of the `span` bytes from title address `va`: as much of them as the
    /// committed memory holds, at least the byte `va` itself. A declared `span` goes on into the
    /// adjacent allocations; one marked `ESTIMATE` (a root descriptor, of unknown extent) stops
    /// at the end of `va`'s own, or it would pin its neighbours and go when one is freed.
    pub fn translate_span(&mut self, va: u64, span: u64) -> Option<Mapped> {
        let estimate = span & ESTIMATE != 0;
        let span = span & !ESTIMATE;
        let (at, end) = bounds(va, span)?;
        if span <= 1 {
            return self.translate(va, 1);
        }
        if crate::xmem::chunked() {
            let page = at & !0xffff;
            let run = match self.pool_runs.get(&page) {
                Some(&e) => Some(e),
                None => crate::xmem::pool_run_end(at, POOL_ROOT_SPAN),
            };
            if let Some(run_end) = run {
                self.pool_runs.insert(page, run_end);
                let span = usize::try_from(span).unwrap_or(usize::MAX);
                let found = pool_root(span, run_end - at, |ask| match ask {
                    Ask::Held(n) => self.hit(at, at + n),
                    Ask::Import(n) => self.translate(va, n as u64),
                });
                if found.is_some() {
                    return found;
                }
            }
        }
        // the common case: an import already holds the span
        if let Some(m) = self.hit(at, end) {
            return Some(m);
        }
        let align = self.gpu.import_alignment().max(1);
        let upto = if estimate { at.saturating_add(1) } else { end };
        let room = self.run_around(at, upto).map_or(1, |(_, run_end)| {
            (run_end / align * align).saturating_sub(at)
        });
        let room = cut_around(&self.cuts, at, (at, at.saturating_add(room))).1 - at;
        let len = span.min(room as u64).max(1);
        let mapped = match (len > 1).then(|| self.translate(va, len)).flatten() {
            Some(m) => Some(m),
            None => self.translate(va, 1),
        };
        if estimate && mapped.is_some() {
            self.note_cut_span(at, span);
        }
        mapped
    }

    /// Logs, once per address, an estimated span from `at` left short at the end of its
    /// allocation while the next one follows it, committed: a shader reading further faults.
    fn note_cut_span(&mut self, at: usize, span: u64) {
        // the cheap test first: nearly every span is whole
        if self.reach(at as u64) >= span || self.cut_spans.contains(&at) {
            return;
        }
        let Some((_, border)) = table::committed_span(at, at.saturating_add(1)) else {
            return;
        };
        let cut = ((border - at) as u64) < span
            && self.reach(at as u64) <= (border - at) as u64
            && table::committed_span(at, border.saturating_add(1)).is_some_and(|(_, e)| e > border);
        if cut {
            self.cut_spans.insert(at);
            eprintln!(
                "nativ64-gpu: GPU memory: root descriptor {at:#x}: estimated span cut at the \
                 allocation border {border:#x}, the next allocation is committed"
            );
        }
    }

    /// Makes `at..end` reachable when it lies in pool pages of device memory: the span of
    /// consecutive slots around it, or when its pages are scattered (buffers over several
    /// allocations or past a chunk) a sparse buffer bound to them, which replace the imports they
    /// overlap. None when it does not start in a pool page; `Some(None)` (logged) when it
    /// cannot be reached.
    fn import_pool(&mut self, at: usize, end: usize) -> Option<Option<()>> {
        // a scattered range grows over the sparse imports it overlaps, or two overlapping ranges
        // would replace each other for good
        let mut query = (at, end);
        let mut span = crate::xmem::pool_span(at, end);
        for _ in 0..4 {
            let crate::xmem::PoolSpan::Scattered { start, end: e, .. } = &span else {
                break;
            };
            let (mut lo, mut hi) = (*start, *e);
            for (s, e) in self.overlapping(lo, hi) {
                if self
                    .imports
                    .get(&s)
                    .is_some_and(|i| i.buffer.sparse_len() > 0)
                {
                    (lo, hi) = (lo.min(s), hi.max(e));
                }
            }
            if (lo, hi) == (*start, *e) || (lo, hi) == query {
                break;
            }
            let grown = crate::xmem::pool_span(lo, hi);
            if matches!(grown, crate::xmem::PoolSpan::Mixed) {
                // pages of those imports changed since: keep the access's own span
                break;
            }
            query = (lo, hi);
            span = grown;
        }
        let (start, span_end, source) = match span {
            crate::xmem::PoolSpan::NotPool => return None,
            crate::xmem::PoolSpan::Mixed => {
                log_once(format!(
                    "GPU memory: {at:#x} (+{:#x}) starts in pool pages and runs into memory \
                     the pool does not hold",
                    end - at
                ));
                return Some(None);
            }
            crate::xmem::PoolSpan::Scattered {
                start,
                end: span_end,
                pieces,
            } => {
                let len = span_end - start;
                let held: usize = self.imports.values().map(|i| i.buffer.sparse_len()).sum();
                if !self.gpu.can_bind_sparse() || pieces.is_empty() {
                    log_once(format!(
                        "GPU memory: {at:#x} (+{:#x}) is in pool pages that are not consecutive \
                         slots of one chunk, and sparse binding is not available",
                        end - at
                    ));
                    return Some(None);
                }
                if held + len > SPARSE_CAP {
                    // the oldest scattered ranges give way (their records are written again)
                    let mut by_age: Vec<(u64, usize)> = self
                        .imports
                        .iter()
                        .filter(|(_, i)| i.buffer.sparse_len() > 0)
                        .map(|(&s, i)| (i.used, s))
                        .collect();
                    by_age.sort_unstable();
                    let mut held = held;
                    for (_, s) in by_age {
                        if held + len <= SPARSE_CAP {
                            break;
                        }
                        if let Some(i) = self.imports.remove(&s) {
                            held -= i.buffer.sparse_len();
                            self.retired.push((s, i));
                        }
                    }
                }
                match self.gpu.sparse_pool_buffer(len, &pieces) {
                    Ok(b) => (start, span_end, Source::Sparse(b)),
                    Err(e) => {
                        log_once(format!(
                            "GPU memory: sparse buffer for the pool range {at:#x} (+{:#x}): {e}",
                            end - at
                        ));
                        return Some(None);
                    }
                }
            }
            crate::xmem::PoolSpan::Span {
                start,
                end: span_end,
                buffer,
                address,
            } => (start, span_end, Source::Pool { buffer, address }),
        };
        if !address_fits(source.address(), (span_end - start) as u64) {
            log_once(format!(
                "GPU memory: the pool address {:#x} of {start:#x}.. is not a 48-bit address",
                source.address()
            ));
            return Some(None);
        }
        for (s, _) in self.overlapping(start, span_end) {
            if let Some(i) = self.imports.remove(&s) {
                if !i.buffer.is_pool() {
                    self.retired.push((s, i));
                }
            }
        }
        note_va(
            if source.is_pool() { "pool" } else { "sparse" },
            source.address(),
            (start, span_end),
        );
        self.imports.insert(
            start,
            Import {
                end: span_end,
                buffer: source,
                used: self.epoch,
            },
        );
        profile::count(profile::Count::PoolSpans, 1);
        Some(Some(()))
    }

    /// The bytes imported from title address `va` on, in the import holding it (0 if none):
    /// how far a shader may read from its device address.
    pub fn reach(&self, va: u64) -> u64 {
        let Ok(at) = usize::try_from(va) else {
            return 0;
        };
        match self.imports.range(..=at).next_back() {
            Some((_, i)) if at < i.end => (i.end - at) as u64,
            _ => 0,
        }
    }

    /// Imports, ahead of the `translate` calls that will follow, what the accesses `(va, len)`
    /// not yet imported need, the windows of a run that touch or overlap merged into one
    /// import of at most `MERGE_CAP` bytes: many small accesses over a pool (one
    /// `POOL_WINDOW` window each) then cost one driver call instead of one each, and only the
    /// windows they read are pinned, as before. What fails to import here is tried again, a
    /// window at a time, by `translate`.
    pub fn prepare(&mut self, accesses: &[(u64, u64)]) {
        let needs: Vec<Need> = accesses
            .iter()
            .filter_map(|&(va, len)| {
                let (at, end) = bounds(va, len)?;
                if self.hit_quiet(at, end) {
                    return None;
                }
                // pool pages of device memory need no import
                if crate::xmem::chunked() && crate::xmem::is_pool_backed(at) {
                    return None;
                }
                self.plan(at, end)
            })
            .collect();
        for (start, end) in coalesce(needs, MERGE_CAP) {
            self.import(start, end);
        }
    }

    /// The import holding `at..end`, marked used.
    fn hit(&mut self, at: usize, end: usize) -> Option<Mapped> {
        let (&start, i) = self.imports.range_mut(..=at).next_back()?;
        if at < i.end && end <= i.end {
            i.used = self.epoch;
            super::capture::note(start as u64, (i.end - start) as u64);
            return Some(Self::mapped(start, i, at));
        }
        None
    }

    /// Whether an import holds `at..end` (not marked used).
    fn hit_quiet(&self, at: usize, end: usize) -> bool {
        self.imports
            .range(..=at)
            .next_back()
            .is_some_and(|(_, i)| at < i.end && end <= i.end)
    }

    /// The window a miss on `at..end` imports; None (logged) when the access does not fit an
    /// import of its run.
    fn plan(&self, at: usize, end: usize) -> Option<Need> {
        let (start, run_end) = self.run_around(at, end)?;
        let align = self.gpu.import_alignment().max(1);
        let (start, run_end) = (start.next_multiple_of(align), run_end / align * align);
        if !(start <= at && end <= run_end) {
            log_once(format!(
                "GPU memory: {at:#x} (+{:#x}) does not fit an import of {start:#x}..{run_end:#x} \
                 (alignment {align:#x})",
                end - at
            ));
            return None;
        }
        // Only a window of the run is imported (see `WINDOW`), aligned to the window and
        // extended to the end of the access when that crosses the window's end.
        let window = if crate::xmem::is_pool_backed(at) {
            POOL_WINDOW
        } else {
            WINDOW
        }
        .next_multiple_of(align);
        let run = (start, run_end);
        let lo = start + (at - start) / window * window;
        let hi = run_end.min((lo + window).max(end.next_multiple_of(align)));
        if crate::xmem::is_pool_backed(at) {
            return Some(Need {
                start: lo,
                end: hi,
                run,
            });
        }
        let (lo, hi) = cut_around(&self.cuts, at, (lo, hi));
        if end > hi {
            log_once_pattern(format!(
                "GPU memory: {at:#x} (+{:#x}) spans two host mappings at {hi:#x}: not imported",
                end - at
            ));
            return None;
        }
        let (start, end) = resident_extent((lo, hi), (at, end), align);
        Some(Need { start, end, run })
    }

    /// The `(start, end)` of the imports overlapping `start..end`, last first.
    fn overlapping(&self, start: usize, end: usize) -> Vec<(usize, usize)> {
        // disjoint: their ends are in the order of their starts
        self.imports
            .range(..end)
            .rev()
            .take_while(|(_, i)| i.end > start)
            .map(|(&s, i)| (s, i.end))
            .collect()
    }

    /// `start..end` grown over the imports it overlaps (see `union`).
    fn widen(&self, start: usize, end: usize) -> (usize, usize) {
        let olds = self.overlapping(start, end);
        if olds.iter().all(|&(a, b)| start <= a && b <= end) {
            return (start, end);
        }
        let upto = olds.iter().fold(end, |m, &(_, b)| m.max(b));
        // the run from the lowest start, so that an import over two allocations is not clipped
        // to the one the new range starts in; the run around `start` when there is a hole
        let low = olds.iter().fold(start, |m, &(a, _)| m.min(a));
        let Some((a, b)) = self
            .run_around(low, upto)
            .filter(|&(_, b)| b >= end)
            .or_else(|| self.run_around(start, upto))
        else {
            return (start, end);
        };
        let align = self.gpu.import_alignment().max(1);
        let run = (a.next_multiple_of(align), b / align * align);
        let run = cut_around(&self.cuts, start, run);
        union((start, end), &olds, run, UNION_CAP)
    }

    /// Imports `start..end`, together with the imports overlapping it (see `union`), which it
    /// replaces.
    fn import(&mut self, start: usize, end: usize) -> Option<()> {
        // a scene's imports add up to a host stall (`nativ64::stall`)
        let _busy = nativ64::stall::busy();
        let (start, end) = self.widen(start, end);
        if self.refused.contains(&(start, end)) {
            return None;
        }
        let old: Vec<usize> = self
            .overlapping(start, end)
            .into_iter()
            .map(|(s, _)| s)
            .collect();
        let ti = profile::start();
        let t0 = std::time::Instant::now();
        let step = profile::step(profile::Step::Import);
        super::replay::ABSENT_IMPORTED.fetch_add(
            super::replay::absent_bytes(start, end - start),
            std::sync::atomic::Ordering::Relaxed,
        );
        let imported = self.gpu.import_host(start as *mut u8, end - start);
        drop(step);
        profile::stop(profile::Phase::Import, ti);
        profile::count(profile::Count::Imports, 1);
        if crate::xmem::is_pool_backed(start) {
            profile::count(profile::Count::ImportsPool, 1);
            profile::count(profile::Count::ImportsPoolBytes, (end - start) as u64);
        } else {
            profile::count(profile::Count::ImportsAnonBytes, (end - start) as u64);
        }
        profile::exec_since(profile::Exec::ImportNs, t0);
        profile::exec_add(profile::Exec::Imports, 1);
        let buffer = match imported {
            Ok(b) => b,
            Err(e) => {
                if crate::xmem::is_pool_backed(start) {
                    log_once(
                        "GPU memory: RADV refuses host-pointer import of shared memfd memory \
                         (driver limit): draws reading pool memory are skipped"
                            .to_string(),
                    );
                } else {
                    let maps = self.maps.get_or_insert_with(|| {
                        std::fs::read_to_string("/proc/self/maps").unwrap_or_default()
                    });
                    let known = self.cuts.len();
                    self.cuts.extend(mapping_bounds(maps, start, end));
                    if self.cuts.len() > known {
                        // not remembered as refused: its parts are importable
                        return None;
                    }
                    log_once(format!(
                        "GPU memory: cannot import {start:#x}..{end:#x} ({:#x} bytes, {} imports \
                         held): {e}",
                        end - start,
                        self.imports.len()
                    ));
                }
                if self.refused.len() >= 4096 {
                    self.refused.clear();
                }
                self.refused.insert((start, end));
                return None;
            }
        };
        if !address_fits(buffer.address, buffer.len as u64) {
            log_once(format!(
                "GPU memory: the device address {:#x} of {start:#x}.. does not fit 48 bits",
                buffer.address
            ));
            return None;
        }
        for s in old {
            if let Some(i) = self.imports.remove(&s) {
                self.retired.push((s, i));
            }
        }
        note_va("host", buffer.address, (start, end));
        self.imports.insert(
            start,
            Import {
                end,
                buffer: Source::Host(buffer),
                used: self.epoch,
            },
        );
        Some(())
    }

    /// The host range around `at` an import may cover: the committed run of the memory table,
    /// continued across adjacent allocations as far as `upto` needs, else the memory of a
    /// descriptor heap.
    fn run_around(&self, at: usize, upto: usize) -> Option<(usize, usize)> {
        table::committed_span(at, upto).or_else(|| {
            crate::d3d12::descriptor::heap_ranges()
                .into_iter()
                .find(|&(a, n)| a <= at && at < a + n)
                .map(|(a, n)| (a, a + n))
        })
    }

    fn mapped(start: usize, i: &Import<'_>, at: usize) -> Mapped {
        let offset = (at - start) as u64;
        Mapped {
            buffer: i.buffer.handle(),
            offset,
            address: i.buffer.address() + offset,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::gpu_or_skip;
    use super::*;

    const RW: u32 = 0x04;
    const COMMIT: u32 = table::MEM_COMMIT;
    const RESERVE: u32 = table::MEM_RESERVE;

    #[test]
    fn mapping_bounds_are_cut_around_an_address() {
        let maps = "1000-3000 rw-p 00000000 00:00 0\n3000-4000 rw-s 00001000 00:0b 7 /dmabuf:\n\
                    4000-8000 rw-p 00000000 00:00 0\n";
        assert_eq!(
            mapping_bounds(maps, 0x2000, 0x6000),
            [0x3000, 0x3000, 0x4000, 0x4000]
        );
        assert!(mapping_bounds(maps, 0x4000, 0x8000).is_empty());
        let cuts: BTreeSet<usize> = mapping_bounds(maps, 0, 0x9000).into_iter().collect();
        assert_eq!(
            cut_around(&cuts, 0x2000, (0x1000, 0x8000)),
            (0x1000, 0x3000)
        );
        assert_eq!(
            cut_around(&cuts, 0x3000, (0x1000, 0x8000)),
            (0x3000, 0x4000)
        );
        assert_eq!(
            cut_around(&cuts, 0x6000, (0x5000, 0x7000)),
            (0x5000, 0x7000)
        );
    }

    #[test]
    fn memory_over_two_host_mappings_is_imported_by_mapping() {
        let Some(g) = gpu_or_skip() else { return };
        const HALF: usize = 0x10000;
        let at = table::alloc(0, 2 * HALF, COMMIT | RESERVE, RW, None).unwrap();
        // SAFETY: the allocation above; the advice splits the kernel's mapping in two.
        unsafe {
            std::ptr::write_bytes(at as *mut u8, 1, 2 * HALF);
            let upper = (at + HALF) as *mut libc::c_void;
            assert_eq!(libc::madvise(upper, HALF, libc::MADV_DONTDUMP), 0);
        }
        let mut m = GpuMemory::new(&g);
        for (n, a) in [at + 0x40, at + HALF + 0x40].into_iter().enumerate() {
            let t = m.translate(a as u64, 16).expect("one mapping");
            g.submit_once(|d, cb| unsafe {
                d.cmd_fill_buffer(cb, t.buffer, t.offset, 16, 0xD000 + n as u32)
            })
            .unwrap();
            // SAFETY: inside the allocation.
            assert_eq!(
                unsafe { (a as *const u32).read_volatile() },
                0xD000 + n as u32
            );
        }
        // across the two: a driver that imports it may, one that refuses must not panic or loop
        let across = m.translate((at + HALF - 8) as u64, 16);
        // a hit is backed by an import; a refusal leaves a cut at the seam and the
        // next translate of the halves still works
        if across.is_some() {
            assert!(m.imports() >= 1);
        } else {
            assert!(m.translate((at + HALF - 16) as u64, 16).is_some());
            assert!(m.translate((at + HALF) as u64, 16).is_some());
        }
        drop(m);
        table::release(at).unwrap();
    }

    #[test]
    fn an_access_over_adjacent_allocations_is_imported_whole() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 0x40000, RESERVE, RW, None).unwrap();
        table::release(a).unwrap();
        let b = a + 0x20000;
        table::alloc(a, 0x20000, RESERVE | COMMIT, RW, None).unwrap();
        table::alloc(b, 0x20000, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 0x20000);
        touch(b, 0x20000);
        let whole = m.translate(a as u64 + 0x100, 0x30000).unwrap();
        // the second allocation is reached through the same import
        let inside = m.translate(b as u64, 16).unwrap();
        assert_eq!(inside.address, whole.address + 0x1ff00);
        // past the last allocation the access still fails
        assert!(m.translate(a as u64, 0x60000).is_none());
        drop(m);
        table::release(a).unwrap();
        table::release(b).unwrap();
    }

    #[test]
    fn an_access_in_the_next_allocation_keeps_the_spanning_import_whole() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 0x40000, RESERVE, RW, None).unwrap();
        table::release(a).unwrap();
        let b = a + 0x20000;
        table::alloc(a, 0x20000, RESERVE | COMMIT, RW, None).unwrap();
        table::alloc(b, 0x20000, RESERVE | COMMIT, RW, None).unwrap();
        // the pages past the spanning access are not resident yet, so it ends the import
        touch(a, 0x20000);
        touch(b, 0x11000);
        m.translate(a as u64 + 0x100, 0x30000).unwrap();
        // past its end, from the second allocation
        m.translate((b + 0x10000) as u64, 0x8000).unwrap();
        assert_eq!(m.imports(), 1);
        assert!(m.reach(a as u64 + 0x100) >= 0x30000);
        drop(m);
        table::release(a).unwrap();
        table::release(b).unwrap();
    }

    #[test]
    fn a_spanning_import_goes_when_either_allocation_is_freed_or_decommitted() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        for second in [false, true] {
            for decommit in [false, true] {
                let mut m = GpuMemory::new(&g);
                let a = table::alloc(0, 0x40000, RESERVE, RW, None).unwrap();
                table::release(a).unwrap();
                let b = a + 0x20000;
                table::alloc(a, 0x20000, RESERVE | COMMIT, RW, None).unwrap();
                table::alloc(b, 0x20000, RESERVE | COMMIT, RW, None).unwrap();
                touch(a, 0x20000);
                touch(b, 0x20000);
                m.sync();
                m.translate(a as u64 + 0x100, 0x30000).unwrap();
                let (gone, kept) = if second { (b, a) } else { (a, b) };
                if decommit {
                    table::free(gone, 0x20000, table::MEM_DECOMMIT).unwrap();
                } else {
                    table::release(gone).unwrap();
                }
                assert!(m.sync());
                assert_eq!(m.imports(), 0, "second {second} decommit {decommit}");
                assert!(m.dropped().iter().any(|&(s, e)| s <= a + 0x100 && b < e));
                // the view over both no longer translates, the half that stays does
                assert!(m.translate(a as u64 + 0x100, 0x30000).is_none());
                assert!(m.translate(kept as u64 + 0x100, 16).is_some());
                drop(m);
                table::release(kept).unwrap();
                if decommit {
                    table::release(gone).unwrap();
                }
            }
        }
    }

    #[test]
    fn a_union_past_the_cap_still_takes_in_a_range_longer_than_the_cap() {
        let run = (0, 1000);
        // an import longer than the cap, overlapped by a window past its end: one import of
        // both, or each access would replace the other's import for good
        assert_eq!(union((180, 220), &[(0, 200)], run, 100), (0, 220));
        // and the long range arriving over a window
        assert_eq!(union((0, 200), &[(180, 220)], run, 100), (0, 220));
        // short ranges are still bounded by the cap
        assert_eq!(union((90, 150), &[(0, 100)], run, 100), (90, 150));
    }

    #[test]
    fn imports_on_demand_reuses_and_forgets_changed_ranges() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 0x40000, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 0x40000);
        let first = m.translate(a as u64 + 0x100, 16).unwrap();
        assert_eq!(m.imports(), 1);
        // the same run again, further in: the same buffer
        let second = m.translate(a as u64 + 0x2100, 4).unwrap();
        assert_eq!(m.imports(), 1);
        assert_eq!(first.buffer, second.buffer);
        assert_eq!(second.address - first.address, 0x2000);
        assert_eq!(first.offset, 0x100);
        // a range running past the import does not translate
        assert!(m.translate(a as u64 + 0x3fff0, 0x20).is_none());
        // a decommitted page is recorded as changed: the import is dropped, and the page no
        // longer translates, while its neighbours import again
        table::free(a + 0x1000, 0x1000, table::MEM_DECOMMIT).unwrap();
        m.sync();
        assert_eq!(m.imports(), 0);
        assert!(m.translate(a as u64 + 0x1000, 4).is_none());
        assert!(m.translate(a as u64 + 0x2000, 4).is_some());
        assert_eq!(m.imports(), 1);
        table::release(a).unwrap();
        m.sync();
        assert_eq!(m.imports(), 0);
    }

    #[test]
    fn a_run_that_grew_is_imported_again_and_the_old_import_outlives_the_submission() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 0x100000, RESERVE, RW, None).unwrap();
        table::alloc(a, 0x40000, COMMIT, RW, None).unwrap();
        touch(a, 0x40000);
        let first = m.translate(a as u64 + 0x100, 16).unwrap();
        // not committed yet
        assert!(m.translate(a as u64 + 0x50000, 4).is_none());
        assert_eq!(m.imports(), 1);
        // more pages are committed next to the run (no change is recorded)
        table::alloc(a + 0x40000, 0x40000, COMMIT, RW, None).unwrap();
        touch(a + 0x40000, 0x40000);
        m.sync();
        assert_eq!(m.imports(), 1);
        let grown = m.translate(a as u64 + 0x50000, 4).unwrap();
        assert_eq!(m.imports(), 1);
        assert_eq!(m.retired(), 1);
        assert_ne!(first.buffer, grown.buffer);
        // the whole run is one buffer now, the earlier addresses included
        let again = m.translate(a as u64 + 0x100, 16).unwrap();
        assert_eq!(again.buffer, grown.buffer);
        assert_eq!(grown.address - again.address, 0x50000 - 0x100);
        // the next submission lets the old import go, reported as dropped: a view record
        // translated into it names freed memory until it is written again
        assert!(m.sync(), "a replaced import is a change");
        assert_eq!(m.retired(), 0);
        let old = (a + 0x100, a + 0x110);
        assert!(
            m.dropped().iter().any(|&(s, e)| s <= old.0 && old.1 <= e),
            "{:x?}",
            m.dropped()
        );
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn a_span_is_imported_even_where_the_title_never_wrote() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let size = 0x40000;
        let a = table::alloc(0, size, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 0x1000);
        // one byte: the written page only
        m.translate(a as u64 + 0x100, 1).unwrap();
        assert!(m.reach(a as u64 + 0x100) < 0x10000);
        // a span of a buffer only the GPU writes: the pages after the address come in
        let span = m.translate_span(a as u64 + 0x100, 0x20000).unwrap();
        assert!(m.reach(a as u64 + 0x100) >= 0x20000);
        assert_eq!(
            span.address,
            m.translate(a as u64 + 0x100, 1).unwrap().address
        );
        // a span running past the committed run is cut at its end
        let near = (a + size - 0x2000) as u64;
        m.translate_span(near, 1 << 20).unwrap();
        assert_eq!(m.reach(near), 0x2000);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn a_root_descriptor_in_the_pool_asks_what_is_held_then_the_run_then_the_span() {
        const M: usize = 1 << 20;
        // what is asked, when `ok` is the only request that succeeds
        let asked = |span: usize, run: usize, ok: Option<Ask>| {
            let mut asked = Vec::new();
            let got = pool_root(span, run, |a| {
                asked.push(a);
                (Some(a) == ok).then_some(a)
            });
            assert_eq!(got, ok);
            asked
        };
        // an import holding enough: nothing grows
        let held = Ask::Held(4 * M);
        assert_eq!(asked(M, 8 * M, Some(held)), [held]);
        // else the run
        let whole = Ask::Import(8 * M);
        assert_eq!(asked(M, 8 * M, Some(whole)), [held, whole]);
        // the run cannot be imported: the span, then the paths outside the pool
        let part = Ask::Import(M);
        assert_eq!(asked(M, 8 * M, Some(part)), [held, whole, part]);
        assert_eq!(asked(M, 8 * M, None), [held, whole, part]);
        // a run shorter than the span is asked as it is, once
        let short = [Ask::Held(M / 2), Ask::Import(M / 2)];
        assert_eq!(asked(M, M / 2, None), short);
    }

    #[test]
    fn a_huge_run_is_imported_in_windows() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let run = 4 * WINDOW;
        let a = table::alloc(0, run, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, run);
        let first = m.translate(a as u64 + 0x100, 16).unwrap();
        assert_eq!(m.imports(), 1);
        // an address in another window imports that window only
        let far = m.translate((a + 3 * WINDOW + 8) as u64, 4).unwrap();
        assert_eq!(m.imports(), 2);
        assert_ne!(first.buffer, far.buffer);
        assert_eq!(far.offset, 8);
        // an access across a window's end gets an import covering it
        let across = m.translate((a + WINDOW - 8) as u64, 16).unwrap();
        assert_eq!(across.offset, WINDOW as u64 - 8);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn overlapping_imports_become_their_union() {
        let run = (0, 1000);
        let u = |new, olds: &[(usize, usize)]| union(new, olds, run, 500);
        assert_eq!(u((100, 200), &[]), (100, 200));
        // shifted partial overlap, either side
        assert_eq!(u((150, 250), &[(100, 200)]), (100, 250));
        assert_eq!(u((50, 150), &[(100, 200)]), (50, 200));
        // an old one enclosed by the new range, and one enclosing it
        assert_eq!(u((100, 400), &[(200, 300)]), (100, 400));
        assert_eq!(u((200, 300), &[(100, 400)]), (100, 400));
        // a chain: the new range bridges several imports
        let chain = [(300, 400), (200, 250), (100, 180)];
        assert_eq!(u((150, 350), &chain), (100, 400));
        // up to the cap, then the new range alone
        assert_eq!(u((400, 600), &[(100, 450)]), (100, 600));
        assert_eq!(u((400, 601), &[(100, 450)]), (400, 601));
        // never past the memory still mapped
        assert_eq!(
            union((300, 400), &[(100, 350), (380, 600)], (200, 500), 500),
            (200, 500)
        );
    }

    #[test]
    fn ranges_across_a_window_end_do_not_evict_each_other() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 4 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 4 * WINDOW);
        let across = (a + WINDOW - 8) as u64;
        let next = (a + WINDOW + 0x20000) as u64;
        // a window that only touches the first stays its own import
        m.translate(a as u64 + 8, 4).unwrap();
        m.translate(next, 4).unwrap();
        assert_eq!(m.imports(), 2);
        // an access across both windows bridges them: one import of the two
        let first = m.translate(across, 16).unwrap();
        assert_eq!(m.imports(), 1);
        assert_eq!(m.imported_bytes(), 2 * WINDOW);
        assert_eq!(m.retired(), 2, "kept for the submission in progress");
        for _ in 0..3 {
            assert_eq!(m.translate(next, 4).unwrap().buffer, first.buffer);
            assert_eq!(m.translate(across, 16).unwrap(), first);
        }
        assert_eq!(m.retired(), 2);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn a_shifted_overlap_is_imported_with_the_old_range() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 4 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 4 * WINDOW);
        let across = (a + WINDOW - 8) as u64;
        let next = (a + WINDOW + 0x20000) as u64;
        // the first window grown past its end, then the second one over that tail
        m.translate(across, 16).unwrap();
        let second = m.translate(next, 4).unwrap();
        assert_eq!(m.imports(), 1);
        assert_eq!(m.imported_bytes(), 2 * WINDOW);
        assert_eq!(m.translate(across, 16).unwrap().buffer, second.buffer);
        assert_eq!(m.retired(), 1);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn a_union_leaves_out_memory_no_longer_committed() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 2 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 2 * WINDOW);
        m.translate((a + WINDOW - 8) as u64, 16).unwrap();
        // decommitted during the submission: the import still covers it until the next sync
        table::free(a, 0x10000, table::MEM_DECOMMIT).unwrap();
        // the run starts further now, and so do its windows: this one overlaps the import
        m.translate((a + WINDOW + 8) as u64, 0x20000 - 8).unwrap();
        assert_eq!(m.imports(), 1);
        assert_eq!(m.imported_bytes(), WINDOW + 0x10000);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn accesses_across_a_window_end_settle_on_one_import() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let run = 2 * WINDOW;
        let a = table::alloc(0, run, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, run);
        // a frame's accesses: across the first window's end, in the second window, in the first
        let frame = |m: &mut GpuMemory| {
            m.translate((a + WINDOW - 8) as u64, 16).unwrap();
            m.translate((a + WINDOW + 0x2000) as u64, 4).unwrap();
            m.translate(a as u64 + 0x100, 16).unwrap();
        };
        frame(&mut m);
        m.sync();
        let imports = m.imports();
        // the next frames translate the same addresses: no import replaces another
        for _ in 0..3 {
            frame(&mut m);
            assert_eq!(m.retired(), 0, "an import was replaced again");
            assert_eq!(m.imports(), imports);
            assert!(!m.sync(), "the imports changed");
        }
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn a_frame_of_many_submissions_keeps_its_imports_over_the_cap() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 4 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 4 * WINDOW);
        let at = |w: usize| (a + w * WINDOW + 8) as u64;
        // each frame: four submissions, one window each; a cap of two windows (hard cap: four)
        let frame = |m: &mut GpuMemory| {
            for w in 0..4 {
                m.translate(at(w), 4).unwrap();
                m.sync_keeping(|_| Vec::new());
                m.retire(IDLE_SUBMISSIONS, 2 * WINDOW);
            }
            m.end_frame();
        };
        frame(&mut m);
        frame(&mut m);
        let first: Vec<_> = (0..4).map(|w| m.translate(at(w), 4).unwrap()).collect();
        for _ in 0..3 {
            frame(&mut m);
            assert!(m.dropped().is_empty(), "{:x?}", m.dropped());
            for (w, f) in first.iter().enumerate() {
                assert_eq!(m.translate(at(w), 4).unwrap(), *f);
            }
        }
        // frames that only use the first window: the others go once two frames passed
        for _ in 0..3 {
            m.translate(at(0), 4).unwrap();
            m.sync();
            m.retire(IDLE_SUBMISSIONS, WINDOW / 2);
            m.end_frame();
        }
        assert_eq!(m.imports(), 1);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn protected_imports_stay_within_the_hard_cap() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 4 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 4 * WINDOW);
        let at = |w: usize| (a + w * WINDOW + 8) as u64;
        // two frames ended, then none (a loading screen): every import made since stays
        // protected from the soft cap
        m.end_frame();
        m.end_frame();
        for w in 0..4 {
            m.translate(at(w), 4).unwrap();
            m.sync();
            m.retire(IDLE_SUBMISSIONS, WINDOW);
        }
        assert!(
            m.imported_bytes() <= HARD_CAP_FACTOR * WINDOW,
            "{:#x}",
            m.imported_bytes()
        );
        // the least recently used went: the last window is still imported
        assert!(m.hit_quiet(at(3) as usize, at(3) as usize + 4));
        assert!(!m.hit_quiet(at(0) as usize, at(0) as usize + 4));
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn idle_and_surplus_imports_are_retired() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 4 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 4 * WINDOW);
        for w in 0..4 {
            m.translate((a + w * WINDOW + 8) as u64, 4).unwrap();
        }
        assert_eq!(m.imports(), 4);
        // over the cap: the least recently used (first translated) go first, once they are
        // older than the protected submissions
        m.sync();
        assert!(
            !m.retire(u64::MAX, 2 * WINDOW),
            "used last submission: protected"
        );
        assert_eq!(m.imports(), 4);
        m.sync();
        assert!(m.retire(u64::MAX, 2 * WINDOW));
        assert_eq!(m.imports(), 2);
        assert!(m.imported_bytes() <= 2 * WINDOW);
        assert!(m.translate((a + 3 * WINDOW + 8) as u64, 4).is_some());
        assert_eq!(m.imports(), 2, "the newest import was kept");
        // an import read in every submission outlives the idle one
        let busy = (a + 3 * WINDOW + 8) as u64;
        for _ in 0..=IDLE_SUBMISSIONS {
            m.sync();
            m.translate(busy, 4).unwrap();
        }
        assert_eq!(m.imports(), 1);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn an_import_used_in_the_frame_survives_the_cap() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 4 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 4 * WINDOW);
        let at = |w: usize| (a + w * WINDOW + 8) as u64;
        let first: Vec<_> = (0..4).map(|w| m.translate(at(w), 4).unwrap()).collect();
        // a cap of two windows, a working set of four: every submission uses all of them
        for _ in 0..5 {
            m.sync();
            assert!(!m.retire(IDLE_SUBMISSIONS, 2 * WINDOW));
            assert!(m.dropped().is_empty(), "{:x?}", m.dropped());
            for (w, f) in first.iter().enumerate() {
                assert_eq!(m.translate(at(w), 4).unwrap(), *f);
            }
            assert_eq!(m.imports(), 4);
        }
        // the working set shrinks to one window: the others go once older than the protection
        for _ in 0..3 {
            m.sync();
            m.retire(IDLE_SUBMISSIONS, 0);
            m.translate(at(0), 4).unwrap();
        }
        assert_eq!(m.imports(), 1);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn an_idle_import_a_record_points_into_stays() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 2 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 2 * WINDOW);
        let held = (a + 8) as u64;
        let first = m.translate(held, 4).unwrap();
        m.translate((a + WINDOW + 8) as u64, 4).unwrap();
        assert_eq!(m.imports(), 2);
        // neither is translated again; a record holds the first one's address
        let mut asked = Vec::new();
        for _ in 0..=IDLE_SUBMISSIONS + 1 {
            m.sync_keeping(|idle| {
                asked.extend_from_slice(idle);
                idle.iter().map(|&(s, e)| s <= a + 8 && a + 8 < e).collect()
            });
        }
        assert_eq!(m.imports(), 1, "the import nobody points into went");
        assert_eq!(asked.len(), 2, "each idle import was asked about once");
        assert_eq!(
            m.translate(held, 4).unwrap(),
            first,
            "the held one was kept"
        );
        table::release(a).unwrap();
        m.sync();
    }

    /// Writes every page of `a..a + len` (committed title memory): the title used it.
    fn touch(a: usize, len: usize) {
        // SAFETY: committed, writable memory of the table.
        unsafe { std::ptr::write_bytes(a as *mut u8, 1, len) };
    }

    #[test]
    fn an_import_leaves_out_the_pages_the_title_never_touched() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 0x10000);
        m.translate(a as u64 + 0x100, 16).unwrap();
        // (transparent huge pages make the touched part up to 2 MiB: what lies 2 MiB or more
        // away from both ends of the window is never populated by the title)
        let (mid, mid_len) = (a + (2 << 20), 3 << 20);
        let untouched = || super::super::replay::absent_bytes(mid, mid_len);
        assert!(m.imported_bytes() < WINDOW);
        assert_eq!(
            untouched(),
            mid_len as u64,
            "the import populated untouched pages"
        );
        // the title writes further: an access there translates from one import that holds
        // the earlier pages too
        touch(a + 0x10000, 0x10000);
        let further = m.translate(a as u64 + 0x18000, 4).unwrap();
        let again = m.translate(a as u64 + 0x100, 16).unwrap();
        assert_eq!(m.imports(), 1);
        assert_eq!(again.buffer, further.buffer);
        assert_eq!(further.address - again.address, 0x18000 - 0x100);
        // an access to a page never written pins the pages around it only
        m.translate((a + WINDOW - 0x1000) as u64, 4).unwrap();
        assert_eq!(m.imports(), 2);
        assert_eq!(untouched(), mid_len as u64);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn the_resident_pages_around_an_access_are_its_extent() {
        let r = [false, true, true, false, true, true, true, false];
        assert_eq!(grow_resident(&r, 5, 5), (4, 6));
        assert_eq!(grow_resident(&r, 3, 3), (1, 6));
        assert_eq!(grow_resident(&r, 0, 0), (0, 2));
        assert_eq!(grow_resident(&r, 7, 7), (4, 7));
        assert_eq!(grow_resident(&[false], 0, 0), (0, 0));
    }

    #[test]
    fn touching_windows_merge_up_to_the_cap_and_overlapping_ones_always() {
        let w = POOL_WINDOW;
        let run = (0, 64 * w);
        let other = (64 * w, 128 * w);
        let need = |start, end, run| Need { start, end, run };
        let needs = vec![
            need(2 * w, 3 * w, run),
            need(0, w, run),
            need(w, 2 * w, run),
            // the same window twice
            need(w, 2 * w, run),
            // a gap, then a window and an access running past it into the next
            need(5 * w, 6 * w, run),
            need(6 * w, 7 * w + 8, run),
            need(7 * w, 8 * w, run),
            // touching, but in another run
            need(64 * w, 65 * w, other),
        ];
        assert_eq!(
            coalesce(needs.clone(), 3 * w),
            vec![(0, 3 * w), (5 * w, 8 * w), (64 * w, 65 * w)]
        );
        // a smaller cap stops touching windows, never overlapping ones
        assert_eq!(
            coalesce(needs, 2 * w),
            vec![
                (0, 2 * w),
                (2 * w, 3 * w),
                (5 * w, 6 * w),
                (6 * w, 8 * w),
                (64 * w, 65 * w)
            ]
        );
        assert!(coalesce(Vec::new(), w).is_empty());
    }

    #[test]
    fn an_estimated_root_span_stays_in_its_allocation() {
        use crate::backend::vk::rootblock::ROOT_DESCRIPTOR_SPAN;
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 0x40000, RESERVE, RW, None).unwrap();
        table::release(a).unwrap();
        let b = a + 0x20000;
        table::alloc(a, 0x20000, RESERVE | COMMIT, RW, None).unwrap();
        table::alloc(b, 0x20000, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 0x20000);
        touch(b, 0x20000);
        m.sync();
        let at = a as u64 + 0x100;
        // nobody said the buffer is that long: the neighbour stays out
        m.translate_span(at, ROOT_DESCRIPTOR_SPAN).unwrap();
        assert_eq!(m.reach(at), 0x20000 - 0x100);
        // the cut is noted once, for this address only
        m.translate_span(at, ROOT_DESCRIPTOR_SPAN).unwrap();
        assert_eq!(m.cut_spans, BTreeSet::from([at as usize]));
        // so freeing the neighbour leaves the import
        table::release(b).unwrap();
        m.sync();
        assert_eq!(m.imports(), 1);
        // a declared length (a descriptor heap, a pointer's size) does cross
        table::alloc(b, 0x20000, RESERVE | COMMIT, RW, None).unwrap();
        touch(b, 0x20000);
        m.sync();
        m.translate_span(at, 0x30000).unwrap();
        assert!(m.reach(at) >= 0x30000);
        drop(m);
        table::release(a).unwrap();
        table::release(b).unwrap();
    }

    #[test]
    fn overlapping_windows_of_different_runs_merge() {
        let need = |start, end, run| Need { start, end, run };
        // the second access ran into the next allocation, so its run is longer
        let needs = vec![
            need(0, 100, (0, 1000)),
            need(50, 200, (0, 2000)),
            need(900, 1000, (0, 1000)),
            // touching, in the next allocation alone: apart
            need(1000, 1100, (1000, 2000)),
        ];
        assert_eq!(
            coalesce(needs, 1 << 20),
            vec![(0, 200), (900, 1000), (1000, 1100)]
        );
        // whatever the order of the runs, and past the cap
        let needs = vec![need(0, 100, (0, 2000)), need(50, 200, (0, 1000))];
        assert_eq!(coalesce(needs, 10), vec![(0, 200)]);
    }

    #[test]
    fn device_addresses_fit_a_48_bit_base_in_either_half() {
        assert!(address_fits(0x1000, 0x1000));
        assert!(address_fits((1 << 47) - 0x1000, 0x1000));
        assert!(!address_fits((1 << 47) - 0x10, 0x20));
        assert!(!address_fits(1 << 47, 0x10));
        assert!(!address_fits(1 << 48, 0x10));
        assert!(address_fits(0xffff_8001_0080_0000, 0x1000));
        assert!(address_fits(0xffff_ffff_ffff_f000, 0x1000));
        assert!(!address_fits(0xffff_7fff_ffff_f000, 0x10));
        assert!(!address_fits(0xffff_ffff_ffff_f000, 0x2000));
        assert!(address_fits(0xffff_ffff_ffff_f000, 0));
    }

    #[test]
    fn prepared_pool_windows_are_one_import() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        use crate::xmem::*;
        let Some(g) = gpu_or_skip() else { return };
        if !g.imports_shared_memory() {
            println!("skipped: the driver does not import shared memory (device-memory pool)");
            return;
        }
        let mut m = GpuMemory::new(&g);
        let n = 64; // 4 MiB of pool pages: 16 windows
        let mut count = n;
        let mut pages = vec![0usize; n];
        // SAFETY: the console calls on a fresh reservation and pages of the pool.
        let base = unsafe {
            let base = XMemVirtualAlloc(std::ptr::null_mut(), n << 16, 0x2000, 3, RW);
            assert_eq!(
                XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()),
                1
            );
            assert_eq!(XMemMapPhysicalPages(base, n, pages.as_ptr()), base);
            base as usize
        } as u64;
        if !pool_import_works(&g, base as usize) {
            return;
        }
        let w = POOL_WINDOW as u64;
        // windows 0, 1, 2 (touching), then 5: two imports
        let accesses = [
            (base + 8, 16),
            (base + w + 8, 16),
            (base + 2 * w, 4),
            (base + 5 * w, 4),
        ];
        m.prepare(&accesses);
        assert_eq!(m.imports(), 2);
        let first = m.translate(base + 8, 16).unwrap();
        let third = m.translate(base + 2 * w, 4).unwrap();
        assert_eq!(first.buffer, third.buffer);
        assert_eq!(third.address - first.address, 2 * w - 8);
        assert!(m.translate(base + 5 * w, 4).is_some());
        // what is imported already is not imported again
        m.prepare(&accesses);
        assert_eq!(m.imports(), 2);
        assert_eq!(m.retired(), 0);
    }

    #[test]
    fn memory_outside_the_table_does_not_translate() {
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let v = vec![0u8; 8192];
        assert!(m.translate(v.as_ptr() as u64, 4).is_none());
        assert!(m.translate(0, 4).is_none());
        assert_eq!(m.imports(), 0);
    }

    #[test]
    fn descriptor_heap_memory_translates() {
        use crate::d3d12::descriptor::{create_descriptor_heap, heap_ranges};
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        // kind 0 (views), 4 descriptors; the zero words after the description are no placement
        let desc = [0u32, 4, 0, 0, 0, 0, 0, 0];
        let mut out = std::ptr::null_mut();
        // SAFETY: a description with room after it, and a valid out pointer.
        let hr = unsafe {
            create_descriptor_heap(
                std::ptr::null_mut(),
                desc.as_ptr().cast(),
                &crate::d3d12::descriptor::DESCRIPTOR_HEAP_IIDS[0],
                &mut out,
            )
        };
        assert_eq!(hr, 0);
        let (a, n) = *heap_ranges().last().unwrap();
        assert!(m.translate(a as u64 + 8, 8).is_some());
        assert!(m.translate((a + n) as u64, 4).is_none());
    }

    /// Whether the driver imports pool memory (a shared mapping of a memfd). RADV does not: the
    /// kernel's userptr import is anonymous memory only, so `vkAllocateMemory` fails and a draw
    /// that reads pool memory is skipped (a real limitation, see `docs/gpu.md`); a test that
    /// needs such an import skips there instead of failing on the driver.
    /// A skip line the test harness does not capture (a green skipped test must be seen).
    fn skip_visible(why: &str) {
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), "SKIPPED (not tested here): {why}");
    }

    fn pool_import_works(g: &Gpu, base: usize) -> bool {
        match g.import_host(base as *mut u8, 0x10000) {
            Ok(_) => true,
            Err(e) => {
                skip_visible(&format!(
                    "the driver cannot import pool (shared) memory ({e}); see docs/gpu.md"
                ));
                false
            }
        }
    }

    fn rss_shmem_kb() -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .unwrap()
            .lines()
            .find_map(|l| l.strip_prefix("RssShmem:"))
            .map(|v| v.trim().trim_end_matches("kB").trim().parse().unwrap())
            .unwrap()
    }

    #[test]
    fn importing_pool_memory_does_not_populate_it() {
        // The measure is process-wide: the tests that import memory must not run beside it.
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        use crate::xmem::*;
        let Some(g) = gpu_or_skip() else { return };
        if !g.imports_shared_memory() {
            println!("skipped: the driver does not import shared memory (device-memory pool)");
            return;
        }
        let mut m = GpuMemory::new(&g);
        let n = 128; // 8 MiB of pool pages
        let mut count = n;
        let mut pages = vec![0usize; n];
        let base = unsafe {
            let base = XMemVirtualAlloc(std::ptr::null_mut(), n << 16, 0x2000, 3, RW);
            assert_eq!(
                XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()),
                1
            );
            assert_eq!(XMemMapPhysicalPages(base, n, pages.as_ptr()), base);
            base as usize
        };
        if !pool_import_works(&g, base) {
            return;
        }
        assert!(is_pool_backed(base + 0x1000));
        assert!(!is_pool_backed(base + (n << 16)));
        let before = rss_shmem_kb();
        m.translate(base as u64 + 0x100, 16).unwrap();
        let after = rss_shmem_kb();
        eprintln!("RssShmem import: before {before} kB after {after} kB");
        assert!(
            after - before < 512,
            "import populated {} kB",
            after - before
        );
    }

    /// Runs `chunked_pool_child` in a process of its own with the pool forced into device
    /// memory (the choice is made once per process).
    #[test]
    fn chunked_pool_end_to_end() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "backend::vk::gpumem::tests::chunked_pool_child",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("NATIV64_XMEM_POOL", "vulkan")
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout).to_string()
            + &String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "child failed:\n{text}");
        println!("{text}");
    }

    /// The device-memory pool through `GpuMemory`: consecutive slots, scattered slots (a sparse
    /// buffer), a free and its reuse, the growth cap and the return of idle chunks.
    #[test]
    #[ignore = "run by chunked_pool_end_to_end in a process of its own"]
    fn chunked_pool_child() {
        use crate::xmem::*;
        const P: usize = 1 << 16;
        // a driver whose dma-bufs cannot be mapped at an offset (NVIDIA) cannot run this
        macro_rules! mapped {
            ($e:expr) => {
                if !$e {
                    println!("skipped: the dma-buf cannot be mapped at a slot's offset");
                    return;
                }
            };
        }
        let Some(g) = crate::backend::shared_gpu() else {
            println!("skipped: no Vulkan device");
            return;
        };
        if !g.can_export_pool() {
            println!("skipped: no dma-buf export of a cached host type");
            return;
        }
        let mut m = GpuMemory::new(g);
        let alloc = |n: usize| -> Option<Vec<usize>> {
            let mut count = n;
            let mut pages = vec![0usize; n];
            // SAFETY: the out buffer holds `n` page numbers.
            let ok = unsafe { XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()) };
            (ok == 1 && count == n).then_some(pages)
        };
        let free = |pages: &[usize]| unsafe {
            assert_eq!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
        };
        let reserve = |n: usize| unsafe {
            XMemVirtualAlloc(std::ptr::null_mut(), n * P, 0x2000, 3, RW) as usize
        };
        let map = |at: usize, pages: &[usize]| unsafe {
            !XMemMapPhysicalPages(at as *mut _, pages.len(), pages.as_ptr()).is_null()
        };
        let fill = |g: &Gpu, at: usize, len: u64, value: u32, m: &mut GpuMemory| {
            let t = m.translate(at as u64, len).expect("translated");
            g.submit_once(|d, cb| unsafe { d.cmd_fill_buffer(cb, t.buffer, t.offset, len, value) })
                .unwrap();
        };
        let word = |at: usize| unsafe { (at as *const u32).read_volatile() };

        // consecutive slots: one device range, the GPU's write shows in the guest view
        let pages = alloc(16).expect("16 pages");
        let base = reserve(16);
        if !map(base, &pages) || !chunked() {
            println!("skipped: the pool is not in device memory or its dma-buf cannot be mapped");
            return;
        }
        fill(g, base + 5 * P + 0x40, 16, 0xA5A5_0001, &mut m);
        assert_eq!(word(base + 5 * P + 0x40), 0xA5A5_0001);
        assert_eq!(word(base + 5 * P + 0x4c), 0xA5A5_0001);
        let spans = m.imports();
        assert_eq!(spans, 1);

        // scattered slots (mapped in reverse order): one sparse range
        let four = alloc(4).expect("4 pages");
        let base2 = reserve(4);
        for (i, &page) in four.iter().rev().enumerate() {
            mapped!(map(base2 + i * P, &[page]));
        }
        let t = m
            .translate(base2 as u64 + 0x40, (4 * P - 0x80) as u64)
            .expect("sparse range");
        assert_eq!(t.offset, 0x40);
        assert_eq!(m.imports(), 2, "the scattered range is one import");
        for i in 0..4usize {
            fill(g, base2 + i * P + 0x40, 16, 0xB000 + i as u32, &mut m);
            assert_eq!(word(base2 + i * P + 0x40), 0xB000 + i as u32, "page {i}");
            assert_eq!(word(base2 + i * P + 0x4c), 0xB000 + i as u32, "page {i}");
        }
        assert_eq!(m.imports(), 2, "the pages hit the sparse import");
        // a span of unknown length reaches the last page that views the pool, not past it, and
        // is the whole run even when it is longer than the pages left
        let at = base2 as u64 + 0x40;
        m.translate_span(at, 1 << 20)
            .expect("a span cut at the end of the run");
        assert_eq!(m.reach(at), (4 * P - 0x40) as u64);
        // a range that runs from the pool into a page it does not hold is refused, not a hole
        let three = alloc(3).expect("3 pages");
        let base3 = reserve(3);
        for (i, &page) in three.iter().enumerate() {
            if i != 1 {
                mapped!(map(base3 + i * P, &[page]));
            }
        }
        assert!(
            m.translate(base3 as u64, (3 * P) as u64).is_none(),
            "a hole is not translated"
        );
        // the same slot viewed through the first range sees the write of the second
        let slot_of_page0 = slot_of(four[3]);
        assert!(slot_of_page0 < 1 << 20);

        // a freed slot waits for the GPU before it is handed out again, zeroed
        let one = alloc(1).expect("a page");
        let at = reserve(1);
        mapped!(map(at, &one));
        unsafe { (at as *mut u32).write_volatile(0x1234_5678) };
        free(&one);
        let again = alloc(1).expect("a page");
        assert_ne!(again[0], one[0], "reused before any GPU sync");
        free(&again);
        for _ in 0..3 {
            m.sync();
        }
        let mut found = false;
        let mut taken = Vec::new();
        for _ in 0..4096 {
            let q = alloc(1).expect("a page");
            if q[0] == one[0] {
                found = true;
                let at = reserve(1);
                mapped!(map(at, &q));
                assert_eq!(word(at), 0, "a reused slot starts zeroed");
            }
            taken.push(q[0]);
            if found {
                break;
            }
        }
        assert!(found, "the freed slot was never handed out again");
        free(&taken);
        for _ in 0..3 {
            m.sync();
        }

        // fragmented free slots: the pool does not grow without bound looking for runs
        let (chunks0, _, _) = chunk_stats();
        let singles: Vec<Vec<usize>> = (0..8192).map(|_| alloc(1).expect("a page")).collect();
        let mut kept = Vec::new();
        for (i, p) in singles.into_iter().enumerate() {
            if i % 2 == 0 {
                free(&p);
            } else {
                kept.push(p[0]);
            }
        }
        for _ in 0..3 {
            m.sync();
        }
        let mut blocks = Vec::new();
        for _ in 0..192 {
            blocks.push(alloc(32).expect("32 pages"));
        }
        let (chunks1, in_use, _) = chunk_stats();
        println!("chunks {chunks0} -> {chunks1} with {in_use} slots held");
        assert!(
            chunks1 * TEST_CHUNK_SLOTS <= in_use + 2 * TEST_CHUNK_SLOTS + 32,
            "{chunks1} chunks for {in_use} slots"
        );

        // everything freed: idle chunks go back to the system, one stays
        free(&kept);
        for b in &blocks {
            free(b);
        }
        for p in [&pages[..], &four[..], &three[..]] {
            free(p);
        }
        for _ in 0..(2 + 64) {
            m.sync();
        }
        let (chunks2, in_use2, _) = chunk_stats();
        println!("after the frees: {chunks2} chunks, {in_use2} slots held");
        assert_eq!(in_use2, 0);
        assert_eq!(chunks2, 1, "idle chunks stay");
        let again = alloc(64).expect("the pool works after its chunks went");
        let at = reserve(64);
        mapped!(map(at, &again));
        fill(g, at + 3 * P, 16, 7, &mut m);
        assert_eq!(word(at + 3 * P), 7);
    }
}
