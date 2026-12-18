//! `xmem.dll`: the console's memory manager. Graphics memory is ordinary host memory here (GPU
//! addresses are CPU addresses), so XMem flags only steer where an allocation lands.
//!
//! Physical pages (`XMemAllocatePhysicalPages`, as the title calls it: `(attributes, SIZE_T
//! *count, ULONG_PTR *pages) -> BOOL`, `count` in and out, 64 KiB pages) are slots of one
//! `memfd` pool: the page "frame number" handed out is the slot index in the file, which later
//! mapping calls can `mmap` over any address. The file is sparse and grows on demand; freed
//! slots are reused. At most `MAX_PHYSICAL_PAGES` pages are outstanding. The attributes are
//! recorded by no one: all pages are the same ordinary host memory.

use crate::backend::vk::pool::{PoolChunk, PoolPiece};
use nativ64::api_ms_win_core_memory::Placement;
// Keep memory queries consistent with the console profile the title is told about.
use nativ64::output::console;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
/// 2 MiB pages (alignment); with `PAGES_64K_BIT`, 64 KiB pages.
const PAGES_2M: u32 = 0x2000_0000;
const PAGES_64K_BIT: u32 = 0x40_0000;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// `XMemAlloc` attributes: alignment as log2 (5 bits at 24), bit 33 asks for a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
const MIB: usize = 1 << 20;
/// Host protection constants (the console adds GPU bits above 0x1ff, dropped here).
const HOST_PROTECTION: u32 = 0x1ff;
/// Our block header: the raw pointer and the size, just below the pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for 32-bit memory; else from
/// 4 GiB (kept for 32-bit requests) up to 46 down to 40 bits from the field at bit 12, or 40 bits
/// without one: the console keeps title memory there, and ray-tracing structures must be.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field as usize,
        _ => return (0x1000_0000, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

fn virtual_alloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    let (lo, hi) = address_range(flags);
    let align = if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
        2 * MIB
    } else {
        64 << 10
    };
    // The allocation table lives in `nativ64` so `VirtualFree`/`VirtualQuery` see these blocks.
    let protect = match protect & HOST_PROTECTION {
        0 => 0x01,
        p => p,
    };
    let result = if kind & MEM_REPLACE_PLACEHOLDER != 0 {
        // Replaces a placeholder `VirtualFree(.., MEM_PRESERVE_PLACEHOLDER)` made (the memory is
        // mapped later by physical page, so the range stays reserved).
        nativ64::api_ms_win_core_memory::replace_placeholder(base as usize, size, protect)
    } else {
        nativ64::api_ms_win_core_memory::alloc(
            base as usize,
            size,
            kind & (MEM_COMMIT | MEM_RESERVE),
            protect,
            Some(Placement { lo, hi, align }),
        )
    };
    match result {
        Ok(a) => a as *mut c_void,
        Err(e) => {
            nativ64::api_ms_win_core_errorhandling::set_last_error(e);
            std::ptr::null_mut()
        }
    }
}

/// `XMEM_WORKING_SET_STATISTICS`, the layout the title reads its leading fields from.
#[repr(C)]
#[derive(Default)]
pub struct WorkingSet {
    title_limit: usize,
    title_used: usize,
    tools_limit: usize,
    tools_used: usize,
    stack_used: u32,
    physical_pages: u32,
    gpu_optimal_limit: usize,
    gpu_optimal_used: usize,
    tools_gpu_optimal_limit: usize,
    tools_gpu_optimal_used: usize,
    kernel_pool_used: u32,
    kernel_pool_limit: u32,
}

const PAGE_SIZE: usize = 4096;
/// Bytes handed back to the system by `XMemTransferMemory`.
static TRANSFERRED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Size of a physical page of the console's allocator.
pub const PHYSICAL_PAGE: usize = 64 << 10;
/// Most pages outstanding at once (16 GiB of address space in the pool file, sparse).
const MAX_PHYSICAL_PAGES: usize = 1 << 18;

#[derive(Default)]
struct PhysicalPool {
    /// The memfd, created on first use (None when the pool lives in Vulkan device memory).
    fd: Option<libc::c_int>,
    /// Device memory the slots live in instead of the memfd (`backend::vk::pool`): chunk `c`
    /// holds slots `c * CHUNK_SLOTS ..`. Empty with a memfd pool.
    /// A chunk given back to the system leaves `None` (its index is reused by the next).
    chunks: Vec<Option<PoolChunk>>,
    /// Free slots of the chunks, as runs (a run never crosses a chunk).
    free_runs: FreeRuns,
    /// Slots the title freed, `(slot, GPU_SYNCS then)`: they go to `free_runs`, zeroed, once two
    /// syncs passed, since commands recorded before the free may still read or write them.
    quarantine: Vec<(usize, u64)>,
    /// Chunks wholly free, and the `GPU_SYNCS` count they first were seen so.
    idle_chunks: crate::fx::HashMap<usize, u64>,

    /// Pages the file spans (slots ever handed out).
    spanned: usize,
    free: Vec<usize>,
    in_use: usize,
    /// Slots handed out and not freed.
    live: crate::fx::HashSet<usize>,
    /// Reverse table: host address of each 64 KiB page that views a pool slot (filled by the map
    /// calls and `alias_pages`, cleared on remap, unmap and free).
    views: crate::fx::HashMap<usize, usize>,
    /// The addresses viewing each slot now (entries only when not empty: one address per
    /// entry of `views`).
    mapped: crate::fx::HashMap<usize, Vec<usize>>,
    /// Held slots no address views any more: how the last view went, the `GPU_SYNCS` count
    /// then, and whether `release_unviewed` has punched their zero pages since.
    unviewed: crate::fx::HashMap<usize, Unviewed>,
}

/// How a held slot lost its last view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unview {
    /// `XMemMapPhysicalPages*` with no page (the title unmapped it).
    Unmap = 0,
    /// Another page mapped over its address.
    Remap = 1,
    /// A tile mapping (`UpdateTileMappings`) unmapped or re-aliased its address.
    Tile = 2,
    /// `VirtualFree` (decommit or release) of the address it was mapped at.
    Freed = 3,
}

#[derive(Clone, Copy, Debug)]
struct Unviewed {
    why: Unview,
    since: u64,
    punched: bool,
}

/// Submissions the GPU backend synced (`note_gpu_sync`): each drops the imports over ranges
/// changed before it, with the queue idle.
static GPU_SYNCS: AtomicU64 = AtomicU64::new(0);

fn pool() -> &'static Mutex<PhysicalPool> {
    static P: OnceLock<Mutex<PhysicalPool>> = OnceLock::new();
    P.get_or_init(Default::default)
}

/// The page number the title sees for a pool slot: a count of 4 KiB frames, so a multiple of 16
/// (titles keep it shifted right by 4), and never 0 (0 means "unmap" to the scatter call).
fn page_number(slot: usize) -> usize {
    (slot + 1) * (PHYSICAL_PAGE >> 12)
}

/// The pool slot of a page number, if that page is allocated.
fn live_slot(p: &PhysicalPool, number: usize) -> Option<usize> {
    let frames = PHYSICAL_PAGE >> 12;
    (number.is_multiple_of(frames) && number >= frames)
        .then(|| number / frames - 1)
        .filter(|s| p.live.contains(s))
}

/// Counters of `XMemMapPhysicalPages*` for the profile report (`NATIV64_PROFILE`): calls that
/// map pages, pages mapped, runs of consecutive slots, and calls whose pages form one run.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct MapStats {
    pub calls: u64,
    pub pages: u64,
    pub runs: u64,
    pub consecutive: u64,
    /// Calls whose address follows a page that views the pool, and those among them whose
    /// first slot follows that page's slot inside one chunk (contiguity across calls).
    pub after: u64,
    pub continues: u64,
    /// `XMemAllocatePhysicalPages` calls by page count: 1, 2 to 15, 16 to 255, more.
    pub allocs: [u64; 4],
}

/// Slots of one chunk of device memory (256 MiB, below the allocation limit of every driver
/// seen): a device range cannot cross it.
const CHUNK_SLOTS: usize = 4096;

/// Whether the pool lives in Vulkan device memory (set once, when the backing is chosen).
static CHUNKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the pool slots live in device memory: GPU addresses of pool pages are then
/// `pool_span`s, not host imports.
pub fn chunked() -> bool {
    CHUNKED.load(Ordering::Acquire)
}

/// Free slots as runs of consecutive slots, `start -> length`. Runs never merge across a chunk
/// boundary, so a run is always one device range. Allocation is best fit (the smallest run that
/// holds the request, from its start): the slots of a request are consecutive when any run can
/// hold them, which keeps a buffer the title lays over several pages one device range.
#[derive(Default, Debug)]
struct FreeRuns {
    runs: std::collections::BTreeMap<usize, usize>,
}

impl FreeRuns {
    /// All slots of chunk `c` are free.
    fn add_chunk(&mut self, c: usize) {
        self.runs.insert(c * CHUNK_SLOTS, CHUNK_SLOTS);
    }

    /// `n` consecutive free slots (best fit); None when no run holds `n`.
    fn take(&mut self, n: usize) -> Option<usize> {
        let (&start, &len) = self
            .runs
            .iter()
            .filter(|&(_, &l)| l >= n)
            .min_by_key(|&(&s, &l)| (l, s))?;
        self.runs.remove(&start);
        if len > n {
            self.runs.insert(start + n, len - n);
        }
        Some(start)
    }

    /// The start and length of the longest run, at most `max` slots of it taken.
    fn take_longest(&mut self, max: usize) -> Option<(usize, usize)> {
        let (&start, &len) = self.runs.iter().max_by_key(|&(&s, &l)| (l.min(max), !s))?;
        let n = len.min(max);
        self.take_at(start, n).map(|s| (s, n))
    }

    fn take_at(&mut self, start: usize, n: usize) -> Option<usize> {
        let len = self.runs.remove(&start)?;
        if len > n {
            self.runs.insert(start + n, len - n);
        }
        Some(start)
    }

    /// Gives `slot` back, merging with the free neighbours of its chunk.
    fn free(&mut self, slot: usize) {
        let (mut start, mut len) = (slot, 1);
        if !slot.is_multiple_of(CHUNK_SLOTS) {
            if let Some((&ps, &pl)) = self.runs.range(..slot).next_back() {
                if ps + pl == slot {
                    self.runs.remove(&ps);
                    start = ps;
                    len += pl;
                }
            }
        }
        if !(slot + 1).is_multiple_of(CHUNK_SLOTS) {
            if let Some(nl) = self.runs.remove(&(slot + 1)) {
                len += nl;
            }
        }
        self.runs.insert(start, len);
    }

    fn total(&self) -> usize {
        self.runs.values().sum()
    }
}

/// The device range of consecutive pool pages (see `pool_span`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PoolSpan {
    /// The address is not in a page of a device-memory pool.
    NotPool,
    /// The range starts in the pool but runs into pages that do not view it (ordinary memory,
    /// or unmapped): no device range can cover it, and a hole would read zero and lose writes.
    Mixed,
    /// Pool pages that are not consecutive slots of one chunk: the pieces to bind, in a sparse
    /// buffer of `end - start` bytes over host addresses `start..end` (page aligned), make it
    /// one device range. Every page of the range has a piece.
    Scattered {
        start: usize,
        end: usize,
        pieces: Vec<PoolPiece>,
    },
    /// The longest run of pages around the range that view consecutive slots of one chunk (at
    /// most one `SPAN_BAND` each side of the range's own band): its host addresses, the buffer,
    /// and the device address of `start`.
    Span {
        start: usize,
        end: usize,
        buffer: ash::vk::Buffer,
        address: u64,
    },
}

/// The device ranges `(start, end)` of the pool's chunks, sorted: valid addresses whatever views them.
pub fn chunk_ranges() -> Vec<(u64, u64)> {
    let p = pool().lock().unwrap_or_else(|e| e.into_inner());
    let chunks = p.chunks.iter().flatten();
    let mut out: Vec<(u64, u64)> = chunks
        .map(|c| (c.address, c.address + c.size as u64))
        .collect();
    out.sort_unstable();
    out
}

/// Spans are cut at multiples of this (host addresses), unless the range itself crosses.
const SPAN_BAND: usize = 64 << 20;

/// Where `at..end` lies on the device when the pool is in device memory.
pub fn pool_span(at: usize, end: usize) -> PoolSpan {
    let p = pool().lock().unwrap_or_else(|e| e.into_inner());
    span_in(&p, at, end)
}

fn span_in(p: &PhysicalPool, at: usize, end: usize) -> PoolSpan {
    if p.chunks.is_empty() {
        return PoolSpan::NotPool;
    }
    let first = at & !(PHYSICAL_PAGE - 1);
    let Some(&base) = p.views.get(&first) else {
        return PoolSpan::NotPool;
    };
    let chunk = base / CHUNK_SLOTS;
    let next = |a: usize, s: usize| p.views.get(&a).is_some_and(|&v| v == s);
    // the access itself
    let mut last = first;
    let mut a = first;
    while a + PHYSICAL_PAGE < end {
        let s = base + (a - first) / PHYSICAL_PAGE + 1;
        if !next(a + PHYSICAL_PAGE, s) || s / CHUNK_SLOTS != chunk {
            return scattered(p, first, end);
        }
        a += PHYSICAL_PAGE;
        last = a;
    }
    // grown over the neighbours inside its band
    let band_lo = at & !(SPAN_BAND - 1);
    let band_hi = band_lo + SPAN_BAND;
    let (mut lo, mut lo_slot) = (first, base);
    while lo > band_lo
        && !lo_slot.is_multiple_of(CHUNK_SLOTS)
        && next(lo - PHYSICAL_PAGE, lo_slot - 1)
    {
        lo -= PHYSICAL_PAGE;
        lo_slot -= 1;
    }
    let (mut hi, mut hi_slot) = (last, base + (last - first) / PHYSICAL_PAGE);
    while hi + PHYSICAL_PAGE < band_hi
        && (hi_slot + 1) % CHUNK_SLOTS != 0
        && next(hi + PHYSICAL_PAGE, hi_slot + 1)
    {
        hi += PHYSICAL_PAGE;
        hi_slot += 1;
    }
    let Some(Some(c)) = p.chunks.get(chunk) else {
        return PoolSpan::NotPool;
    };
    PoolSpan::Span {
        start: lo,
        end: hi + PHYSICAL_PAGE,
        buffer: c.buffer,
        address: c.address + ((lo_slot % CHUNK_SLOTS) * PHYSICAL_PAGE) as u64,
    }
}

/// The pieces of `first..end` (page aligned down and up): runs of pages that view consecutive
/// slots of one chunk, each a bind of that chunk's memory. A page that views no pool slot makes
/// the range `Mixed` (never a hole).
fn scattered(p: &PhysicalPool, first: usize, end: usize) -> PoolSpan {
    let end = end.next_multiple_of(PHYSICAL_PAGE);
    let mut pieces: Vec<PoolPiece> = Vec::new();
    let mut a = first;
    while a < end {
        let Some((slot, c)) = p.views.get(&a).and_then(|&slot| {
            let c = p.chunks.get(slot / CHUNK_SLOTS)?.as_ref()?;
            Some((slot, c))
        }) else {
            return PoolSpan::Mixed;
        };
        let offset = ((slot % CHUNK_SLOTS) * PHYSICAL_PAGE) as u64;
        let at = (a - first) as u64;
        match pieces.last_mut() {
            Some(l)
                if l.memory == c.memory
                    && l.offset + l.len == at
                    && l.memory_offset + l.len == offset =>
            {
                l.len += PHYSICAL_PAGE as u64;
            }
            _ => pieces.push(PoolPiece {
                offset: at,
                len: PHYSICAL_PAGE as u64,
                memory: c.memory,
                memory_offset: offset,
            }),
        }
        a += PHYSICAL_PAGE;
    }
    PoolSpan::Scattered {
        start: first,
        end,
        pieces,
    }
}

/// Picks where the pool lives: device memory when the run can use a Vulkan device whose driver
/// refuses to import shared memory but exports device memory as dma-bufs; else the memfd.
/// `NATIV64_XMEM_POOL` = `memfd` or `vulkan` forces one. Decided once, at the first page
/// allocation, which may come before the window exists: the device is opened for it unless the
/// null backend is forced (the backend then reuses it). The choice is logged.
fn choose_vulkan_pool() -> Option<&'static crate::backend::vk::Gpu> {
    let mode = std::env::var("NATIV64_XMEM_POOL").unwrap_or_default();
    let forced = mode == "vulkan";
    let choice: Result<&'static crate::backend::vk::Gpu, &str> = (|| {
        if mode == "memfd" {
            return Err("forced by NATIV64_XMEM_POOL");
        }
        // unit tests keep the memfd unless a test forces the device pool
        if !forced && cfg!(test) {
            return Err("test process");
        }
        if !forced && !crate::backend::vulkan_possible() {
            return Err("the null GPU backend is forced");
        }
        let gpu = crate::backend::shared_gpu().ok_or("no Vulkan device")?;
        if !forced && gpu.imports_shared_memory() {
            return Err("the driver imports shared memory");
        }
        if !gpu.can_export_pool() {
            return Err("no dma-buf export of host memory");
        }
        Ok(gpu)
    })();
    match choice {
        Ok(gpu) => {
            eprintln!(
                "nativ64-gpu: xmem pool in Vulkan device memory ({} MiB chunks, sparse binding {}){}",
                (CHUNK_SLOTS * PHYSICAL_PAGE) >> 20,
                if gpu.can_bind_sparse() { "on" } else { "off" },
                if forced { ": forced" } else { "" }
            );
            Some(gpu)
        }
        Err(why) => {
            eprintln!("nativ64-gpu: xmem pool in a memfd ({why})");
            None
        }
    }
}

/// The most chunks the pool holds whatever the RAM (all the pages a title may hold), and the
/// fewest it may always reach (2 GiB).
const MAX_CHUNKS: usize = MAX_PHYSICAL_PAGES.div_ceil(CHUNK_SLOTS);
const MIN_CHUNKS: usize = 8;
/// RAM left to the rest of the system when the pool grows.
const RAM_RESERVE: u64 = 2 << 30;

/// How many chunks the pool may hold given `held` of them now and `available` bytes of RAM
/// free: what is free beyond the reserve is the room to grow.
fn chunk_cap(held: usize, available: u64) -> usize {
    let room = available.saturating_sub(RAM_RESERVE) / (CHUNK_SLOTS * PHYSICAL_PAGE) as u64;
    (held + room as usize).clamp(MIN_CHUNKS, MAX_CHUNKS)
}

/// `MemAvailable` in bytes (all of it when unreadable: the fixed cap then rules).
fn available_ram() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            let l = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
            Some(l.split_whitespace().nth(1)?.parse::<u64>().ok()? << 10)
        })
        .unwrap_or(u64::MAX)
}
/// Free slots the pool lets pile up (slots of chunks beyond what is held, a request included)
/// before it stops adding chunks to find a consecutive run: the slots of a request are then
/// taken from what runs there are, and the GPU reaches the pieces through a sparse buffer.
const GROW_SLACK_SLOTS: usize = CHUNK_SLOTS;
/// GPU syncs a chunk stays wholly free before it goes back to the system.
const CHUNK_IDLE_SYNCS: u64 = 32;

fn live_chunks(p: &PhysicalPool) -> usize {
    p.chunks.iter().flatten().count()
}

/// Takes `n` slots from the device-memory pool: consecutive when a free run holds them (or a
/// new chunk may be added), else the longest runs available. A chunk is added only when the
/// free slots cannot hold the request, or the slots chunks hold beyond those in use (a title's
/// buffers want consecutive slots, but slots cannot move: their numbers are the title's
/// handles) stay under `GROW_SLACK_SLOTS`; so the pool stays within the peak of slots held
/// plus the slack and fragmentation never grows it without bound.
fn take_chunk_slots(p: &mut PhysicalPool, n: usize) -> Option<Vec<usize>> {
    let gpu = choose_vulkan_pool_gpu()?;
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let remaining = n - out.len();
        let want = remaining.min(CHUNK_SLOTS);
        let grow_ok = live_chunks(p) < MAX_CHUNKS
            && (p.free_runs.total() < remaining
                || live_chunks(p) * CHUNK_SLOTS
                    <= p.in_use + p.quarantine.len() + out.len() + remaining + GROW_SLACK_SLOTS);
        let start = match p.free_runs.take(want) {
            Some(s) => Some((s, want)),
            None if grow_ok && live_chunks(p) >= chunk_cap(live_chunks(p), available_ram()) => {
                // no RAM to grow: the free runs there are, the allocation fails only without
                static LOGGED: std::sync::Once = std::sync::Once::new();
                LOGGED.call_once(|| {
                    eprintln!(
                        "nativ64-gpu: xmem pool: no RAM for another chunk ({} held)",
                        live_chunks(p)
                    )
                });
                p.free_runs.take_longest(want)
            }
            None if grow_ok => match gpu.pool_chunk(CHUNK_SLOTS * PHYSICAL_PAGE) {
                Ok(c) => {
                    let i = match p.chunks.iter().position(Option::is_none) {
                        Some(i) => {
                            p.chunks[i] = Some(c);
                            i
                        }
                        None => {
                            p.chunks.push(Some(c));
                            p.chunks.len() - 1
                        }
                    };
                    p.spanned = p.chunks.len() * CHUNK_SLOTS;
                    eprintln!(
                        "nativ64-gpu: xmem pool: chunk {i} added ({} held, {} in use)",
                        live_chunks(p),
                        p.in_use
                    );
                    p.free_runs.add_chunk(i);
                    p.free_runs.take(want).map(|s| (s, want))
                }
                Err(e) => {
                    eprintln!("nativ64-gpu: xmem pool chunk: {e}");
                    p.free_runs.take_longest(want)
                }
            },
            None => p.free_runs.take_longest(want),
        };
        let Some((s, k)) = start else {
            for &s in &out {
                p.free_runs.free(s);
            }
            return None;
        };
        out.extend(s..s + k);
    }
    Some(out)
}

/// Frees the quarantined slots two syncs old (zeroed: reused slots start zeroed, and a chunk is
/// never punched), then gives wholly free chunks back to the system after `CHUNK_IDLE_SYNCS`
/// syncs, keeping one spare.
fn flush_quarantine(p: &mut PhysicalPool, now: u64) {
    if p.chunks.is_empty() {
        return;
    }
    let due = p
        .quarantine
        .iter()
        .take_while(|&&(_, t)| now >= t + 2)
        .count();
    let freed: Vec<usize> = p.quarantine.drain(..due).map(|(s, _)| s).collect();
    for slot in freed {
        if let Some(Some(c)) = p.chunks.get(slot / CHUNK_SLOTS) {
            // SAFETY: the slot is inside the chunk's host mapping and no view maps it.
            unsafe {
                std::ptr::write_bytes(
                    c.ptr.add((slot % CHUNK_SLOTS) * PHYSICAL_PAGE),
                    0,
                    PHYSICAL_PAGE,
                );
            }
            p.free_runs.free(slot);
        }
    }
    let idle: Vec<usize> = (0..p.chunks.len())
        .filter(|&c| {
            p.chunks[c].is_some() && p.free_runs.runs.get(&(c * CHUNK_SLOTS)) == Some(&CHUNK_SLOTS)
        })
        .collect();
    p.idle_chunks.retain(|c, _| idle.contains(c));
    for &c in &idle {
        p.idle_chunks.entry(c).or_insert(now);
    }
    if idle.len() > 1 {
        let spare = idle.len() - 1;
        let gone: Vec<usize> = idle
            .into_iter()
            .filter(|c| now >= p.idle_chunks[c] + CHUNK_IDLE_SYNCS)
            .take(spare)
            .collect();
        for c in gone {
            if let (Some(gpu), Some(chunk)) = (choose_vulkan_pool_gpu(), p.chunks[c].take()) {
                p.free_runs.runs.remove(&(c * CHUNK_SLOTS));
                p.idle_chunks.remove(&c);
                eprintln!("nativ64-gpu: xmem pool: chunk {c} given back at sync {now}");
                gpu.free_pool_chunk(chunk);
            }
        }
        p.spanned = p.chunks.len() * CHUNK_SLOTS;
    }
}

fn choose_vulkan_pool_gpu() -> Option<&'static crate::backend::vk::Gpu> {
    static G: OnceLock<Option<&'static crate::backend::vk::Gpu>> = OnceLock::new();
    *G.get_or_init(choose_vulkan_pool)
}

/// What the GPU asked of pool memory since the last `take_access_stats`: ranges, and those
/// whose pages view consecutive slots of one chunk.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct AccessStats {
    /// Ranges of a known length (view records, vertex and index buffers).
    pub sized: RangeStats,
    /// Pointers of unknown length (root block): judged over the mapped pool pages from the
    /// address to the end of its 256 KiB window, what an import covers today.
    pub open: RangeStats,
    /// Ranges starting in the pool with a page that does not view it.
    pub mixed: u64,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct RangeStats {
    pub accesses: u64,
    pub contiguous: u64,
    pub bytes: u64,
    pub contiguous_bytes: u64,
    /// Distinct `(address, length)` ranges, and the contiguous ones among them.
    pub distinct: u64,
    pub distinct_contiguous: u64,
}

#[derive(Default)]
struct Accesses {
    stats: AccessStats,
    seen: crate::fx::HashSet<(usize, usize)>,
}

fn accesses() -> &'static Mutex<Accesses> {
    static A: OnceLock<Mutex<Accesses>> = OnceLock::new();
    A.get_or_init(Default::default)
}

/// Whether the pool pages of `at..end` view consecutive slots of one chunk; None when one of
/// them does not view the pool.
fn slot_contiguous(
    views: &crate::fx::HashMap<usize, usize>,
    at: usize,
    end: usize,
) -> Option<bool> {
    let first = at & !(PHYSICAL_PAGE - 1);
    let base = *views.get(&first)?;
    let mut contiguous = true;
    for (i, a) in (first..end).step_by(PHYSICAL_PAGE).enumerate() {
        let s = *views.get(&a)?;
        contiguous &= s == base + i && s / CHUNK_SLOTS == base / CHUNK_SLOTS;
    }
    Some(contiguous)
}

/// The end of the consecutive pages from `at`'s on that view the pool, at most `max` bytes after
/// its page (rounded up to a page); None when `at` is not in a pool page of device memory.
pub fn pool_run_end(at: usize, max: usize) -> Option<usize> {
    let p = pool().lock().unwrap_or_else(|e| e.into_inner());
    if p.chunks.is_empty() {
        return None;
    }
    run_end_in(&p.views, at, max)
}

fn run_end_in(views: &crate::fx::HashMap<usize, usize>, at: usize, max: usize) -> Option<usize> {
    let first = at & !(PHYSICAL_PAGE - 1);
    let pages = (first..first + max)
        .step_by(PHYSICAL_PAGE)
        .take_while(|a| views.contains_key(a))
        .count();
    (pages > 0).then_some(first + pages * PHYSICAL_PAGE)
}

/// Profile counter (`NATIV64_PROFILE`): the GPU translates `len` bytes at `at`; a `len` of 1
/// is a pointer of unknown length. Ranges that do not start in the pool are ignored.
pub fn note_gpu_access(at: usize, len: usize) {
    const WINDOW: usize = 256 << 10;
    let open = len <= 1;
    let (end, found) = {
        let p = pool().lock().unwrap_or_else(|e| e.into_inner());
        let first = at & !(PHYSICAL_PAGE - 1);
        if !p.views.contains_key(&first) {
            return;
        }
        let end = if open {
            let window_end = (at & !(WINDOW - 1)) + WINDOW;
            (first..window_end)
                .step_by(PHYSICAL_PAGE)
                .find(|a| !p.views.contains_key(a))
                .unwrap_or(window_end)
        } else {
            at.saturating_add(len)
        };
        (end, slot_contiguous(&p.views, at, end))
    };
    let mut a = accesses().lock().unwrap_or_else(|e| e.into_inner());
    let Some(contiguous) = found else {
        a.stats.mixed += 1;
        return;
    };
    let new = a.seen.insert((at, if open { 1 } else { len }));
    let r = if open {
        &mut a.stats.open
    } else {
        &mut a.stats.sized
    };
    let bytes = (end - at) as u64;
    r.accesses += 1;
    r.bytes += bytes;
    r.distinct += u64::from(new);
    if contiguous {
        r.contiguous += 1;
        r.contiguous_bytes += bytes;
        r.distinct_contiguous += u64::from(new);
    }
}

/// The access counters since the last call, reset.
pub fn take_access_stats() -> AccessStats {
    let mut a = accesses().lock().unwrap_or_else(|e| e.into_inner());
    a.seen.clear();
    std::mem::take(&mut a.stats)
}

static MAP_CALLS: AtomicU64 = AtomicU64::new(0);
static MAP_PAGES: AtomicU64 = AtomicU64::new(0);
static MAP_RUNS: AtomicU64 = AtomicU64::new(0);
static MAP_CONSECUTIVE: AtomicU64 = AtomicU64::new(0);
static MAP_AFTER: AtomicU64 = AtomicU64::new(0);
static MAP_CONTINUES: AtomicU64 = AtomicU64::new(0);
static ALLOCS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The bucket of `MapStats::allocs` for an allocation of `n` pages.
fn alloc_bucket(n: usize) -> usize {
    match n {
        0..=1 => 0,
        2..=15 => 1,
        16..=255 => 2,
        _ => 3,
    }
}

/// The counters since the last call, reset.
pub fn take_map_stats() -> MapStats {
    MapStats {
        calls: MAP_CALLS.swap(0, Ordering::Relaxed),
        pages: MAP_PAGES.swap(0, Ordering::Relaxed),
        runs: MAP_RUNS.swap(0, Ordering::Relaxed),
        consecutive: MAP_CONSECUTIVE.swap(0, Ordering::Relaxed),
        after: MAP_AFTER.swap(0, Ordering::Relaxed),
        continues: MAP_CONTINUES.swap(0, Ordering::Relaxed),
        allocs: std::array::from_fn(|i| ALLOCS[i].swap(0, Ordering::Relaxed)),
    }
}

/// How many runs of consecutive ascending slots `slots` is made of.
fn slot_runs(slots: &[usize]) -> usize {
    1 + slots.windows(2).filter(|w| w[1] != w[0] + 1).count()
}

/// The gate between GPU submissions (readers) and the calls that replace pages of the title's
/// memory with views of the pool (writers). With the pool in device memory only: a userptr
/// import of pages that became a shared mapping makes the kernel reject every later
/// submission (`EPERM`, the device is lost), and a change noted for the next submission does
/// not help the one that imported the pages before the remap, so the remaps wait for the
/// submission. Writer-preferring: a waiting remap blocks new submissions, so back-to-back
/// submissions cannot starve it.
struct Gate {
    state: std::sync::Mutex<GateState>,
    cv: std::sync::Condvar,
}

#[derive(Default)]
struct GateState {
    readers: usize,
    writer: bool,
    writers_waiting: usize,
}

static REMAP_GATE: Gate = Gate::new();

impl Gate {
    const fn new() -> Gate {
        Gate {
            state: std::sync::Mutex::new(GateState {
                readers: 0,
                writer: false,
                writers_waiting: 0,
            }),
            cv: std::sync::Condvar::new(),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, GateState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn enter(&self) -> Submission<'_> {
        let mut g = self.state();
        while g.writer || g.writers_waiting > 0 {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        g.readers += 1;
        Submission(Some(self))
    }

    /// Waits up to `wait` for the submissions to end; after that goes ahead unprotected (a stall
    /// must not become a deadlock), logged: it means a stuck GPU (EPERM or device lost on RADV).
    fn remap(&self, wait: std::time::Duration) -> RemapGate<'_> {
        let end = std::time::Instant::now() + wait;
        let mut g = self.state();
        g.writers_waiting += 1;
        while g.writer || g.readers > 0 {
            let left = end.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                g.writers_waiting -= 1;
                self.cv.notify_all();
                eprintln!(
                    "nativ64-gpu: a remap of title pages did not wait out a submission \
                     (stuck GPU or lost device)"
                );
                return RemapGate(None);
            }
            g = self
                .cv
                .wait_timeout(g, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        g.writers_waiting -= 1;
        g.writer = true;
        RemapGate(Some(self))
    }
}

/// A submission in progress: remaps of the title's pages wait until it is dropped (no gate
/// when the pool is not in device memory).
pub struct Submission<'a>(Option<&'a Gate>);

impl Drop for Submission<'_> {
    fn drop(&mut self) {
        if let Some(gate) = self.0 {
            let mut g = gate.state();
            g.readers -= 1;
            if g.readers == 0 {
                gate.cv.notify_all();
            }
        }
    }
}

/// Enters a GPU submission. Drop it right after the work that imports the title's pages is
/// submitted (not across acquire or vsync waits).
pub fn gpu_submission() -> Submission<'static> {
    if !chunked() {
        return Submission(None);
    }
    REMAP_GATE.enter()
}

/// The write side of the gate for a remap, taken before the pool lock.
pub struct RemapGate<'a>(Option<&'a Gate>);

impl Drop for RemapGate<'_> {
    fn drop(&mut self) {
        if let Some(gate) = self.0 {
            gate.state().writer = false;
            gate.cv.notify_all();
        }
    }
}

/// How long a remap waits for submissions before going ahead unprotected.
const REMAP_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

fn remap_gate() -> RemapGate<'static> {
    if !chunked() {
        return RemapGate(None);
    }
    REMAP_GATE.remap(REMAP_WAIT)
}

/// Maps `pages` (numbers) consecutively from `address` over what is there; no pages unmaps `n`
/// pages. `address` must lie in one VirtualAlloc/XMem reservation.
fn map_physical(address: *mut c_void, n: usize, pages: *const usize) -> bool {
    let base = address as usize;
    let Some(len) = n.checked_mul(PHYSICAL_PAGE) else {
        return false;
    };
    if n == 0 || !base.is_multiple_of(PHYSICAL_PAGE) {
        return false;
    }
    let _gate = remap_gate();
    let api = nativ64::api_ms_win_core_memory::free;
    if pages.is_null() {
        let mut p = pool().lock().unwrap_or_else(|e| e.into_inner());
        forget_views(&mut p, base, n, Unview::Unmap);
        drop(p);
        return api(base, len, 0x4000).is_ok();
    }
    // SAFETY: the title passes `n` page numbers.
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) };
    let mut p = pool().lock().unwrap_or_else(|e| e.into_inner());
    let mut slots = Vec::with_capacity(n);
    for &number in numbers {
        match live_slot(&p, number) {
            Some(s) => slots.push(s),
            None => return false,
        }
    }
    if p.fd.is_none() && p.chunks.is_empty() {
        return false;
    }
    // Inside one reservation, and reported committed from now on.
    let protect = view_protect(base);
    if nativ64::api_ms_win_core_memory::mark_mapped(base, len, protect).is_err() {
        return false;
    }
    let _noted = NoteChange(base, len);
    forget_views(&mut p, base, n, Unview::Remap);
    let runs = slot_runs(&slots) as u64;
    MAP_CALLS.fetch_add(1, Ordering::Relaxed);
    MAP_PAGES.fetch_add(n as u64, Ordering::Relaxed);
    MAP_RUNS.fetch_add(runs, Ordering::Relaxed);
    if runs == 1 {
        MAP_CONSECUTIVE.fetch_add(1, Ordering::Relaxed);
    }
    if let Some(&before) = p.views.get(&base.wrapping_sub(PHYSICAL_PAGE)) {
        MAP_AFTER.fetch_add(1, Ordering::Relaxed);
        if slots[0] == before + 1 && slots[0] / CHUNK_SLOTS == before / CHUNK_SLOTS {
            MAP_CONTINUES.fetch_add(1, Ordering::Relaxed);
        }
    }
    for (i, &s) in slots.iter().enumerate() {
        add_view(&mut p, base + i * PHYSICAL_PAGE, s);
    }
    let mut i = 0;
    while i < n {
        let run = 1 + slots[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(s, k)| *s == slots[i] + k && slots_follow(&p, *s - 1))
            .count();
        let Some((fd, offset)) = slot_file(&p, slots[i]) else {
            return false;
        };
        // SAFETY: replaces pages of a reservation the table owns with a view of the pool file.
        let m = unsafe {
            libc::mmap(
                (base + i * PHYSICAL_PAGE) as *mut c_void,
                run * PHYSICAL_PAGE,
                host_prot(protect),
                libc::MAP_SHARED | libc::MAP_FIXED,
                fd,
                offset as libc::off_t,
            )
        };
        if m == libc::MAP_FAILED {
            return false;
        }
        i += run;
    }
    true
}

/// Records a change of a range on drop: `mark_mapped` records it before the pages are
/// replaced, and the GPU thread may drop and import the range again in between (as
/// anonymous memory), so the change is recorded once more when the replacing `mmap`s are
/// done. A userptr import left over a range that became a shared mapping makes the kernel
/// reject the next submission.
struct NoteChange(usize, usize);

impl Drop for NoteChange {
    fn drop(&mut self) {
        nativ64::api_ms_win_core_memory::note_change(self.0, self.1);
    }
}

/// The file and offset a view of `slot` maps: the memfd, or the dma-buf of the slot's chunk.
fn slot_file(p: &PhysicalPool, slot: usize) -> Option<(libc::c_int, usize)> {
    match p.fd {
        Some(fd) => Some((fd, slot * PHYSICAL_PAGE)),
        None => p
            .chunks
            .get(slot / CHUNK_SLOTS)
            .and_then(Option::as_ref)
            .map(|c| (c.fd, (slot % CHUNK_SLOTS) * PHYSICAL_PAGE)),
    }
}

/// Whether slots `a` and `a + 1` follow each other in their file (never across a chunk).
fn slots_follow(p: &PhysicalPool, a: usize) -> bool {
    p.fd.is_some() || !(a + 1).is_multiple_of(CHUNK_SLOTS)
}

/// Protection a new view at `base` takes: the reservation's, or read/write.
fn view_protect(base: usize) -> u32 {
    // not `query`: it also measures the run of equal pages, a walk over the rest of the pool
    // for every page mapped, with the pool lock held
    match nativ64::api_ms_win_core_memory::allocation_protect(base) {
        Some(p) if p != 0x01 && p != 0 => p,
        _ => 0x04,
    }
}

/// Drops the reverse-table entries of `n` pages from `base`.
fn forget_views(p: &mut PhysicalPool, base: usize, n: usize, why: Unview) {
    for i in 0..n {
        let a = base + i * PHYSICAL_PAGE;
        if let Some(s) = p.views.remove(&a) {
            drop_view(p, s, a, why);
        }
    }
}

/// Removes `address` from the views of `slot`.
fn drop_view(p: &mut PhysicalPool, slot: usize, address: usize, why: Unview) {
    if let Some(v) = p.mapped.get_mut(&slot) {
        v.retain(|&x| x != address);
        if v.is_empty() {
            p.mapped.remove(&slot);
            if p.live.contains(&slot) {
                let since = GPU_SYNCS.load(Ordering::Acquire);
                p.unviewed.insert(
                    slot,
                    Unviewed {
                        why,
                        since,
                        punched: false,
                    },
                );
            }
        }
    }
}

/// Records that the page at `address` views `slot`.
fn add_view(p: &mut PhysicalPool, address: usize, slot: usize) {
    // a view replaced without `forget_views` first: drop the old slot's count
    if let Some(old) = p.views.insert(address, slot) {
        drop_view(p, old, address, Unview::Remap);
    }
    p.unviewed.remove(&slot);
    p.mapped.entry(slot).or_default().push(address);
}

/// Writes `data` into the physical pages numbered `numbers`, from byte `offset` of the first
/// (a DirectStorage read to a page destination). A page is written through an address the
/// title views it at with write access, as the title's own writes are (the write watch sees
/// them), or else through a mapping of its slot made for the copy (a later map of the page
/// records the change). False, with nothing written, when a number is not a live page or
/// `numbers` is too short.
pub fn write_physical(numbers: &[usize], offset: usize, data: &[u8]) -> bool {
    enum To {
        View(usize),
        File(libc::c_int, usize),
    }
    let end = offset + data.len();
    let Some(numbers) = numbers.get(..end.div_ceil(PHYSICAL_PAGE)) else {
        return false;
    };
    let writable = |a: usize| {
        matches!(
            nativ64::api_ms_win_core_memory::allocation_protect(a).map(|p| p & HOST_PROTECTION),
            Some(0x04 | 0x08 | 0x40 | 0x80)
        )
    };
    // The pool lock stays held across the copies: a map, unmap or free of a view waits for it,
    // so the address picked for a page cannot be unmapped or mapped over mid-copy. The write
    // watch cannot deadlock against it: its faults are handled by the kernel (userfaultfd
    // WP_ASYNC, never a userspace handler), and its scans take this same lock after their own.
    let p = pool().lock().unwrap_or_else(|e| e.into_inner());
    let mut targets = Vec::with_capacity(numbers.len());
    for &number in numbers {
        let Some(slot) = live_slot(&p, number) else {
            return false;
        };
        let view = p
            .mapped
            .get(&slot)
            .and_then(|v| v.iter().copied().find(|&a| writable(a)));
        match (view, slot_file(&p, slot)) {
            (Some(a), _) => targets.push(To::View(a)),
            (None, Some((fd, at))) => targets.push(To::File(fd, at)),
            (None, None) => return false,
        }
    }
    for (i, to) in targets.iter().enumerate() {
        let (lo, hi) = (
            offset.max(i * PHYSICAL_PAGE),
            end.min((i + 1) * PHYSICAL_PAGE),
        );
        if lo >= hi {
            continue;
        }
        let src = &data[lo - offset..hi - offset];
        let within = lo - i * PHYSICAL_PAGE;
        match *to {
            // SAFETY: a page of the pool the title maps there; its other uses of the bytes race
            // as on the console.
            To::View(a) => unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), (a + within) as *mut u8, src.len())
            },
            To::File(fd, at) => {
                // SAFETY: a fresh shared mapping of one slot of the pool file, unmapped below.
                let m = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        PHYSICAL_PAGE,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED,
                        fd,
                        at as libc::off_t,
                    )
                };
                if m == libc::MAP_FAILED {
                    return false;
                }
                // SAFETY: `m` maps `PHYSICAL_PAGE` bytes and `within + src.len()` fits in them.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        (m as *mut u8).add(within),
                        src.len(),
                    );
                    libc::munmap(m, PHYSICAL_PAGE);
                }
            }
        }
    }
    true
}

/// Whether a physical page viewed in `start..end` is also viewed at another address (an
/// alias made by `alias_pages` or a second map): writes through the other address do not
/// show in a per-mapping write watch of this one.
pub fn is_aliased(start: usize, end: usize) -> bool {
    let p = pool().lock().unwrap_or_else(|e| e.into_inner());
    if p.mapped.is_empty() {
        return false;
    }
    let first = start & !(PHYSICAL_PAGE - 1);
    (first..end).step_by(PHYSICAL_PAGE).any(|a| {
        p.views
            .get(&a)
            .is_some_and(|s| p.mapped.get(s).is_some_and(|v| v.len() > 1))
    })
}

/// The other 64 KiB pages that view the slots `start..end` views (outside the range), sorted:
/// where writes to the range's memory can come from without touching its own mapping.
pub fn alias_views(start: usize, end: usize) -> Vec<usize> {
    let p = pool().lock().unwrap_or_else(|e| e.into_inner());
    let first = start & !(PHYSICAL_PAGE - 1);
    let mut out: Vec<usize> = (first..end)
        .step_by(PHYSICAL_PAGE)
        .filter_map(|a| p.views.get(&a).and_then(|s| p.mapped.get(s)))
        .filter(|v| v.len() > 1)
        .flatten()
        .copied()
        .filter(|&b| !(first..end).contains(&b))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Makes the `pages` pages at `dst` a second view of the physical pages that `src` views, so
/// writes through either show in both. All or nothing: false when `dst` is misaligned, or a
/// source page is not one of our physical pages (or `dst` lies outside a reservation).
pub fn alias_pages(dst: usize, src: &[usize]) -> bool {
    let n = src.len();
    let Some(len) = n.checked_mul(PHYSICAL_PAGE) else {
        return false;
    };
    if n == 0 || !dst.is_multiple_of(PHYSICAL_PAGE) {
        return false;
    }
    let _gate = remap_gate();
    let mut p = pool().lock().unwrap_or_else(|e| e.into_inner());
    if p.fd.is_none() && p.chunks.is_empty() {
        return false;
    }
    let mut slots = Vec::with_capacity(n);
    for &a in src {
        match p.views.get(&a) {
            Some(&s) if p.live.contains(&s) => slots.push(s),
            _ => return false,
        }
    }
    let protect = view_protect(dst);
    if nativ64::api_ms_win_core_memory::mark_mapped(dst, len, protect).is_err() {
        return false;
    }
    let _noted = NoteChange(dst, len);
    forget_views(&mut p, dst, n, Unview::Tile);
    for (i, &s) in slots.iter().enumerate() {
        let Some((fd, offset)) = slot_file(&p, s) else {
            return false;
        };
        // SAFETY: replaces pages of a reservation the table owns with a view of the pool file.
        let m = unsafe {
            libc::mmap(
                (dst + i * PHYSICAL_PAGE) as *mut c_void,
                PHYSICAL_PAGE,
                host_prot(protect),
                libc::MAP_SHARED | libc::MAP_FIXED,
                fd,
                offset as libc::off_t,
            )
        };
        if m == libc::MAP_FAILED {
            return false;
        }
        add_view(&mut p, dst + i * PHYSICAL_PAGE, s);
    }
    true
}

/// Gives `pages` pages from `dst` fresh zero memory (an unmapped tile reads zero).
pub fn unmap_pages(dst: usize, pages: usize) -> bool {
    let Some(len) = pages.checked_mul(PHYSICAL_PAGE) else {
        return false;
    };
    if pages == 0 || !dst.is_multiple_of(PHYSICAL_PAGE) {
        return false;
    }
    let protect = view_protect(dst);
    if nativ64::api_ms_win_core_memory::mark_mapped(dst, len, protect).is_err() {
        return false;
    }
    let _noted = NoteChange(dst, len);
    let mut p = pool().lock().unwrap_or_else(|e| e.into_inner());
    forget_views(&mut p, dst, pages, Unview::Tile);
    // SAFETY: replaces pages of a reservation the table owns with fresh anonymous memory.
    let m = unsafe {
        libc::mmap(
            dst as *mut c_void,
            len,
            host_prot(protect),
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
            -1,
            0,
        )
    };
    m != libc::MAP_FAILED
}

/// Windows protection to host protection bits (the console's extra bits dropped).
fn host_prot(protect: u32) -> libc::c_int {
    match protect & 0xff {
        0x02 => libc::PROT_READ,
        0x04 | 0x08 => libc::PROT_READ | libc::PROT_WRITE,
        0x10 => libc::PROT_EXEC,
        0x20 => libc::PROT_READ | libc::PROT_EXEC,
        0x40 | 0x80 => libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
        _ => libc::PROT_NONE,
    }
}

/// Whether `address` lies in a 64 KiB page that views the pool file (shared memory: a host
/// access, or a driver pinning it for a host-pointer import, populates every page it touches).
pub fn is_pool_backed(address: usize) -> bool {
    let p = pool().lock().unwrap_or_else(|e| e.into_inner());
    p.views.contains_key(&(address & !(PHYSICAL_PAGE - 1)))
}

/// For each 64 KiB page of `at..end`: whether it views a pool slot with no data (`SEEK_DATA`).
/// Pages that view consecutive slots take one `lseek` for the run. None without a pool.
fn hole_pages(at: usize, end: usize) -> Option<Vec<bool>> {
    let p = pool().lock().unwrap_or_else(|e| e.into_inner());
    let fd = p.fd?;
    if p.views.is_empty() || end <= at {
        return None;
    }
    let first = at & !(PHYSICAL_PAGE - 1);
    let slots: Vec<Option<usize>> = (first..end)
        .step_by(PHYSICAL_PAGE)
        .map(|a| p.views.get(&a).copied())
        .collect();
    let mut holes = vec![false; slots.len()];
    let mut i = 0;
    while i < slots.len() {
        let Some(slot) = slots[i] else {
            i += 1;
            continue;
        };
        // the run of pages viewing slot, slot + 1, ...
        let mut n = 1;
        while slots.get(i + n) == Some(&Some(slot + n)) {
            n += 1;
        }
        let to = ((slot + n) * PHYSICAL_PAGE) as libc::off_t;
        // each data page found is not a hole; the search goes on after it
        let mut j = 0;
        while j < n {
            let from = ((slot + j) * PHYSICAL_PAGE) as libc::off_t;
            // SAFETY: plain lseek on the pool's own descriptor (only mapped, never read or
            // written through its offset).
            let data = unsafe { libc::lseek(fd, from, libc::SEEK_DATA) };
            let stop = if data < 0 || data >= to {
                n
            } else {
                data as usize / PHYSICAL_PAGE - slot
            };
            holes[i + j..i + stop].fill(true);
            j = stop + 1;
        }
        i += n;
    }
    Some(holes)
}

/// For each 64 KiB page of `at..at + len`: whether it views a pool slot the title never wrote
/// (a hole). None when the range is not in pool pages.
pub fn holes_of(at: usize, len: usize) -> Option<Vec<bool>> {
    at.checked_add(len).and_then(|end| hole_pages(at, end))
}

/// True when every 64 KiB page of `at..at + len` views a pool slot the title never wrote: the
/// range reads as zeros, and stays so until a write fills a slot (no page is read here).
pub fn all_holes(at: usize, len: usize) -> bool {
    at.checked_add(len)
        .and_then(|end| hole_pages(at, end))
        .is_some_and(|h| h.iter().all(|&x| x))
}

/// Bytes `copy_skipping_holes` gave as zeros instead of reading them (since the start).
pub static HOLES_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A copy of `at..at + len` in which the 64 KiB pages that view a pool slot with no data yet
/// (`SEEK_DATA`: the title never wrote it) are zeros, not read; None when no page of the range
/// is such a hole (read the memory itself). A read fault on a shared mapping fills the file, so
/// reading a hole through its view would allocate pool memory that only ever holds zeros.
///
/// # Safety
/// The pages of `at..at + len` that are not holes are readable.
pub unsafe fn copy_skipping_holes(at: usize, len: usize) -> Option<Vec<u8>> {
    let end = at.checked_add(len)?;
    let holes = hole_pages(at, end)?;
    if !holes.contains(&true) {
        return None;
    }
    // zeroed by the kernel: the hole pages of the copy are not touched either
    let mut out = vec![0u8; len];
    let first = at & !(PHYSICAL_PAGE - 1);
    for (i, &hole) in holes.iter().enumerate() {
        let page = first + i * PHYSICAL_PAGE;
        let (from, to) = (page.max(at), (page + PHYSICAL_PAGE).min(end));
        if hole {
            HOLES_SKIPPED.fetch_add((to - from) as u64, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        // SAFETY: a page of the range that is not a hole (caller).
        unsafe {
            std::ptr::copy_nonoverlapping(
                from as *const u8,
                out.as_mut_ptr().add(from - at),
                to - from,
            )
        };
    }
    Some(out)
}

/// The pool: bytes of the pages the title holds, and bytes the memfd really holds (`st_blocks`,
/// holes excluded). The second stays above the first only while freed pages are not punched.
pub fn pool_usage() -> (u64, u64) {
    let p = pool().lock().unwrap_or_else(|e| e.into_inner());
    let held = (p.in_use * PHYSICAL_PAGE) as u64;
    if !p.chunks.is_empty() {
        return (held, (live_chunks(&p) * CHUNK_SLOTS * PHYSICAL_PAGE) as u64);
    }
    let Some(fd) = p.fd else { return (held, 0) };
    // SAFETY: fstat on the pool's own descriptor into a zeroed struct.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let ok = unsafe { libc::fstat(fd, &mut st) } == 0;
    (held, if ok { st.st_blocks as u64 * 512 } else { 0 })
}

/// Bytes of device memory the pool's chunks hold in use (0 when the pool is a memfd, not
/// device memory): the VRAM the title's pool takes.
pub fn pool_device_bytes() -> u64 {
    if !chunked() {
        return 0;
    }
    let p = pool().lock().unwrap_or_else(|e| e.into_inner());
    (p.in_use * PHYSICAL_PAGE) as u64
}

/// The GPU backend synced a submission with the queue idle: the imports over the ranges
/// changed before that sync are gone.
pub fn note_gpu_sync() {
    let now = GPU_SYNCS.fetch_add(1, Ordering::AcqRel) + 1;
    let mut p = pool().lock().unwrap_or_else(|e| e.into_inner());
    flush_quarantine(&mut p, now);
}

/// Most slots `release_unviewed` reads in one call (4 MiB).
const RELEASE_BATCH: usize = 64;

/// Bytes `release_unviewed` punched since the start, by `Unview`.
static RELEASED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Bytes of data (`SEEK_DATA`, 4 KiB pages) the pool file holds in `from..to`.
fn data_bytes(fd: libc::c_int, from: usize, to: usize) -> u64 {
    let mut bytes = 0;
    let mut at = from as libc::off_t;
    let to = to as libc::off_t;
    while at < to {
        // SAFETY: plain lseeks on the pool's own descriptor.
        let d = unsafe { libc::lseek(fd, at, libc::SEEK_DATA) };
        if d < 0 || d >= to {
            break;
        }
        let h = unsafe { libc::lseek(fd, d, libc::SEEK_HOLE) }.min(to);
        if h <= d {
            break;
        }
        bytes += (h - d) as u64;
        at = h;
    }
    bytes
}

/// Punches the 4 KiB pages of `slot` that hold only zeros out of the file; bytes of data
/// that left it.
fn punch_zero_pages(fd: libc::c_int, slot: usize, buf: &mut [u8]) -> u64 {
    let (from, to) = (slot * PHYSICAL_PAGE, (slot + 1) * PHYSICAL_PAGE);
    let before = data_bytes(fd, from, to);
    if before == 0 {
        return 0;
    }
    // SAFETY: reads the slot into a buffer of its size (a hole reads zeros, filling nothing).
    let n = unsafe {
        libc::pread(
            fd,
            buf.as_mut_ptr().cast(),
            PHYSICAL_PAGE,
            from as libc::off_t,
        )
    };
    if n != PHYSICAL_PAGE as isize {
        return 0;
    }
    let zero: Vec<bool> = buf
        .chunks(PAGE_SIZE)
        .map(|c| c.iter().all(|&b| b == 0))
        .collect();
    let mut i = 0;
    while i < zero.len() {
        if !zero[i] {
            i += 1;
            continue;
        }
        let j = i + zero[i..].iter().take_while(|&&z| z).count();
        // SAFETY: frees file pages of a slot nothing can write now (caller holds the lock).
        unsafe {
            libc::fallocate(
                fd,
                libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                (from + i * PAGE_SIZE) as libc::off_t,
                ((j - i) * PAGE_SIZE) as libc::off_t,
            );
        }
        i = j;
    }
    before.saturating_sub(data_bytes(fd, from, to))
}

/// Forgets the views at addresses `VirtualFree` decommitted or released (the memory table has
/// no committed page there any more): their slots are no longer reachable through them.
fn forget_freed_views(p: &mut PhysicalPool) {
    let gone: Vec<usize> = p
        .views
        .keys()
        .copied()
        .filter(|&a| nativ64::api_ms_win_core_memory::is_decommitted(a))
        .collect();
    for a in gone {
        forget_views(p, a, 1, Unview::Freed);
    }
}

/// Gives back the pages of held slots no address views that hold only zeros, once two GPU
/// syncs passed since their last view went: the first drops any import over that address
/// (every unview records a change), so no device write can land in the slot, and nothing else
/// reaches a slot without a view. Their other data stays: the console keeps a physical page's
/// contents while it is unmapped and shows them when it is mapped again; a punched page reads
/// zeros, the bytes it held. At most `RELEASE_BATCH` slots a call, each under the pool lock (a
/// map waits). Returns the bytes given back.
pub fn release_unviewed() -> u64 {
    let now = GPU_SYNCS.load(Ordering::Acquire);
    let due: Vec<usize> = {
        let mut p = pool().lock().unwrap_or_else(|e| e.into_inner());
        if p.fd.is_none() || p.unviewed.is_empty() && p.views.is_empty() {
            return 0;
        }
        if now.is_multiple_of(512) {
            forget_freed_views(&mut p);
        }
        p.unviewed
            .iter()
            .filter(|(_, u)| !u.punched && now >= u.since + 2)
            .map(|(&s, _)| s)
            .take(RELEASE_BATCH)
            .collect()
    };
    let mut buf = vec![0u8; PHYSICAL_PAGE];
    let mut total = 0;
    for slot in due {
        let mut p = pool().lock().unwrap_or_else(|e| e.into_inner());
        let Some(fd) = p.fd else { break };
        // mapped again or freed since
        let Some(u) = p.unviewed.get_mut(&slot) else {
            continue;
        };
        u.punched = true;
        let why = u.why;
        let n = punch_zero_pages(fd, slot, &mut buf);
        RELEASED[why as usize].fetch_add(n, Ordering::Relaxed);
        total += n;
    }
    total
}

/// The pool file's data by what its slots are, for the memory line: viewed now; held with no
/// view, by how the last one went (unmap, remap, tile, freed), with what `release_unviewed`
/// punched out of them so far; held and never mapped; free (punched at free, so 0).
pub fn pool_breakdown() -> String {
    // 0 viewed, 1..=4 unviewed by `Unview`, 5 never mapped, 6 free
    let (fd, kind, slots) = {
        let mut p = pool().lock().unwrap_or_else(|e| e.into_inner());
        if !p.chunks.is_empty() {
            return format!(
                "pool in device memory: {} chunks of {} MiB, {} slots held, {} free",
                live_chunks(&p),
                (CHUNK_SLOTS * PHYSICAL_PAGE) >> 20,
                p.live.len(),
                p.free_runs.total()
            );
        }
        let Some(fd) = p.fd else {
            return String::from("pool empty");
        };
        forget_freed_views(&mut p);
        let mut kind = vec![6u8; p.spanned];
        let mut slots = [0usize; 7];
        for &s in &p.live {
            kind[s] = match p.unviewed.get(&s) {
                Some(u) => 1 + u.why as u8,
                None if p.mapped.contains_key(&s) => 0,
                None => 5,
            };
        }
        for &k in &kind {
            slots[k as usize] += 1;
        }
        (fd, kind, slots)
    };
    let mut bytes = [0u64; 7];
    let end = kind.len() * PHYSICAL_PAGE;
    let mut at = 0usize;
    while at < end {
        // SAFETY: plain lseeks on the pool's descriptor (stats only: the pool may change).
        let d = unsafe { libc::lseek(fd, at as libc::off_t, libc::SEEK_DATA) };
        if d < 0 || d as usize >= end {
            break;
        }
        let h = (unsafe { libc::lseek(fd, d, libc::SEEK_HOLE) } as usize).min(end);
        let mut x = d as usize;
        while x < h {
            let next = ((x / PHYSICAL_PAGE + 1) * PHYSICAL_PAGE).min(h);
            bytes[kind[x / PHYSICAL_PAGE] as usize] += (next - x) as u64;
            x = next;
        }
        at = h.max(d as usize + 1);
    }
    let mib = |b: u64| b >> 20;
    let r: Vec<u64> = RELEASED.iter().map(|r| r.load(Ordering::Relaxed)).collect();
    format!(
        "pool data: viewed {} MiB ({} slots); unviewed unmap/remap/tile/freed {}/{}/{}/{} MiB \
         ({}/{}/{}/{} slots), zero pages punched {}/{}/{}/{} MiB; never mapped {} MiB ({} \
         slots); free {} MiB",
        mib(bytes[0]),
        slots[0],
        mib(bytes[1]),
        mib(bytes[2]),
        mib(bytes[3]),
        mib(bytes[4]),
        slots[1],
        slots[2],
        slots[3],
        slots[4],
        mib(r[0]),
        mib(r[1]),
        mib(r[2]),
        mib(r[3]),
        mib(bytes[5]),
        slots[5],
        mib(bytes[6]),
    )
}

/// Chunks held, slots held and slots free in the device-memory pool (tests).
#[cfg(test)]
pub(crate) fn chunk_stats() -> (usize, usize, usize) {
    let p = pool().lock().unwrap_or_else(|e| e.into_inner());
    (live_chunks(&p), p.in_use, p.free_runs.total())
}

/// The slot of a page number (tests).
#[cfg(test)]
pub(crate) fn slot_of(number: usize) -> usize {
    number / (PHYSICAL_PAGE >> 12) - 1
}

/// Chunk size in slots (tests).
#[cfg(test)]
pub(crate) const TEST_CHUNK_SLOTS: usize = CHUNK_SLOTS;

/// Takes `n` page frame numbers from the pool (all or none); `None` when there is no room or the
/// file cannot grow.
fn take_physical_pages(n: usize) -> Option<Vec<usize>> {
    let mut p = pool().lock().unwrap_or_else(|e| e.into_inner());
    if n == 0 || n > MAX_PHYSICAL_PAGES - p.in_use {
        return None;
    }
    if p.fd.is_none() && p.chunks.is_empty() && choose_vulkan_pool_gpu().is_some() {
        CHUNKED.store(true, Ordering::Release);
    }
    if chunked() {
        let pages = take_chunk_slots(&mut p, n)?;
        p.in_use += n;
        ALLOCS[alloc_bucket(n)].fetch_add(1, Ordering::Relaxed);
        p.live.extend(pages.iter().copied());
        return Some(pages);
    }
    if p.fd.is_none() {
        // SAFETY: plain syscall with a NUL-terminated name.
        let fd = unsafe { libc::memfd_create(c"nativ64-xmem".as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 {
            return None;
        }
        p.fd = Some(fd);
    }
    let fresh = n.saturating_sub(p.free.len());
    if fresh > 0 {
        let end = (p.spanned + fresh) * PHYSICAL_PAGE;
        // SAFETY: grows the pool file; the new tail reads as zeros.
        if unsafe { libc::ftruncate(p.fd.unwrap(), end as libc::off_t) } != 0 {
            return None;
        }
    }
    let mut pages = Vec::with_capacity(n);
    for _ in 0..n {
        pages.push(match p.free.pop() {
            Some(f) => f,
            None => {
                p.spanned += 1;
                p.spanned - 1
            }
        });
    }
    p.in_use += n;
    ALLOCS[alloc_bucket(n)].fetch_add(1, Ordering::Relaxed);
    p.live.extend(pages.iter().copied());
    Some(pages)
}

/// Attribute bits `XMemAlloc` callers pass: bits 14-15 are the allocation class (2 is the
/// fixed-size class of GPU memory), bits 16-23 the allocator id the title's hooks are keyed on.
const CLASS_MASK: u64 = 0xc000;
const CLASS_GPU: u64 = 0x8000;
/// Attributes of the memory the D3D device takes for committed resources, as the title's hooks
/// see them (allocator id 0x80, GPU class).
pub const GPU_ALLOC_ATTRIBUTES: u64 = 0x0080_0000 | CLASS_GPU;

/// The title's `__XMemAllocationHooks__` export: `{ alloc(size, attributes) -> ptr,
/// free(ptr, attributes), .. }`. Zero until the base registers it.
static HOOKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The title's heap (`malloc`, and the default `XMemAlloc`) is glibc's, whose mmap threshold
/// grows to 32 MiB as big blocks are freed: later big blocks then come from the arenas and a
/// free leaves them in the process. Fixed thresholds (which also stop the growth) make every
/// block of 1 MiB or more its own mapping, `munmap`ped by `free`, and the arenas' free tops
/// trimmed from 8 MiB.
pub fn return_big_blocks_to_the_host() {
    const M_TRIM_THRESHOLD: libc::c_int = -1;
    const M_MMAP_THRESHOLD: libc::c_int = -3;
    // SAFETY: plain glibc tunables.
    unsafe {
        libc::mallopt(M_MMAP_THRESHOLD, 1 << 20);
        libc::mallopt(M_TRIM_THRESHOLD, 8 << 20);
    }
}

/// Registers the address of the title's `__XMemAllocationHooks__` table; `XMemAlloc` and
/// `XMemFree` go through its functions from then on.
pub fn set_allocation_hooks(table: usize) {
    HOOKS.store(table, Ordering::Release);
    return_big_blocks_to_the_host();
}

/// `XMemAlloc`: through the title's allocation hook when it has one, else the default allocator.
pub fn alloc(size: usize, attributes: u64) -> *mut c_void {
    alloc_with(
        HOOKS.load(Ordering::Acquire) as *const usize,
        size,
        attributes,
    )
}

fn alloc_with(table: *const usize, size: usize, attributes: u64) -> *mut c_void {
    // SAFETY: the base registered the address of the export table of the mapped title.
    let hook = (!table.is_null())
        .then(|| unsafe { table.read() })
        .filter(|&f| f != 0);
    match hook {
        Some(f) => {
            // SAFETY: the table's first entry is the title's `void *(size, attributes)`.
            let f: unsafe extern "win64" fn(usize, u64) -> *mut c_void =
                unsafe { std::mem::transmute(f) };
            unsafe { f(size, attributes) }
        }
        None => default_alloc(size, attributes),
    }
}

/// `XMemFree`: through the title's free hook when it has one, else the default allocator.
pub fn free(address: *mut c_void, attributes: u64) {
    free_with(
        HOOKS.load(Ordering::Acquire) as *const usize,
        address,
        attributes,
    )
}

fn free_with(table: *const usize, address: *mut c_void, attributes: u64) {
    // SAFETY: as in `alloc`.
    let hook = (!table.is_null())
        .then(|| unsafe { table.add(1).read() })
        .filter(|&f| f != 0);
    match hook {
        Some(f) => {
            // SAFETY: the table's second entry is the title's `void (ptr, attributes)`.
            let f: unsafe extern "win64" fn(*mut c_void, u64) = unsafe { std::mem::transmute(f) };
            unsafe { f(address, attributes) }
        }
        None => default_free(address, attributes),
    }
}

/// Graphics-class memory: 64 KiB (or 2 MiB) aligned, where GPU addresses can reach it.
fn gpu_alloc(size: usize, attributes: u64) -> *mut c_void {
    let align_log2 = attributes >> ALIGNMENT_SHIFT & 0x1f;
    let kind = MEM_RESERVE | MEM_COMMIT | if align_log2 >= 21 { PAGES_2M } else { 0 };
    virtual_alloc(std::ptr::null_mut(), size, kind, 3, 0x04)
}

fn default_alloc(size: usize, attributes: u64) -> *mut c_void {
    if attributes & CLASS_MASK == CLASS_GPU {
        return gpu_alloc(size, attributes);
    }
    if attributes & ALLOC_32BIT != 0 {
        return virtual_alloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            3 | ADDRESS_32BIT,
            0x04,
        );
    }
    let align = (1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f)).max(16);
    let mut raw = std::ptr::null_mut();
    let Some(total) = size.checked_add(HEADER) else {
        return std::ptr::null_mut();
    };
    // SAFETY: the alignment is a power of two and a multiple of a pointer's size.
    if unsafe { libc::posix_memalign(&mut raw, align, total + align) } != 0 {
        return std::ptr::null_mut();
    }
    // SAFETY: `raw` holds `total + align` bytes; the user pointer, `align` bytes in, keeps
    // the header below it inside the block.
    unsafe {
        let user = (raw as *mut u8).add(align);
        (user.sub(HEADER) as *mut [usize; 2]).write([raw as usize, size]);
        user as *mut c_void
    }
}

fn default_free(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    if attributes & (CLASS_MASK) == CLASS_GPU || attributes & ALLOC_32BIT != 0 {
        let _ = nativ64::api_ms_win_core_memory::release(address as usize);
        return;
    }
    // SAFETY: the address came from `default_alloc`, which wrote the header.
    unsafe {
        let [raw, _] = (address as *const u8)
            .sub(HEADER)
            .cast::<[usize; 2]>()
            .read();
        libc::free(raw as *mut c_void);
    }
}

nativ64::win32! {
    module "xmem";

    // `*count` pages are allocated into `pages` (all or none); on failure `*count` is 0.
    Native fn XMemAllocatePhysicalPages(_attributes: u64, count: *mut usize, pages: *mut usize) -> i32 {
        if count.is_null() || pages.is_null() || *count == 0 {
            nativ64::api_ms_win_core_errorhandling::set_last_error(87); // ERROR_INVALID_PARAMETER
            return 0;
        }
        match take_physical_pages(*count) {
            Some(v) => {
                for (i, slot) in v.iter().enumerate() {
                    pages.add(i).write(page_number(*slot));
                }
                1
            }
            None => {
                *count = 0;
                nativ64::api_ms_win_core_errorhandling::set_last_error(8); // ERROR_NOT_ENOUGH_MEMORY
                0
            }
        }
    }

    // Frees pages by number: the file range is punched out (the memory goes back to the host)
    // and the views still mapped become fresh zero memory of their own, which no longer
    // reaches the file; the GPU backend is told, to drop what it imported over them.
    Native fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> i32 {
        if pages.is_null() {
            return 0;
        }
        let mut p = pool().lock().unwrap_or_else(|e| e.into_inner());
        for &number in std::slice::from_raw_parts(pages, n) {
            let Some(slot) = live_slot(&p, number) else { continue };
            p.live.remove(&slot);
            if !chunked() {
                p.free.push(slot);
            }
            p.in_use -= 1;
            p.unviewed.remove(&slot);
            let views = p.mapped.remove(&slot).unwrap_or_default();
            for a in views {
                p.views.remove(&a);
                let protect = view_protect(a);
                libc::mmap(
                    a as *mut c_void,
                    PHYSICAL_PAGE,
                    host_prot(protect),
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                    -1,
                    0,
                );
                nativ64::api_ms_win_core_memory::note_change(a, PHYSICAL_PAGE);
            }
            if !p.chunks.is_empty() {
                // the GPU may still read or write the slot (commands recorded before this
                // free): it waits two syncs, then comes back zeroed (`flush_quarantine`)
                let since = GPU_SYNCS.load(Ordering::Acquire);
                p.quarantine.push((slot, since));
            } else if let Some(fd) = p.fd {
                // Reused slots start zeroed.
                libc::fallocate(
                    fd,
                    libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                    (slot * PHYSICAL_PAGE) as libc::off_t,
                    PHYSICAL_PAGE as libc::off_t,
                );
            }
        }
        1
    }

    // Maps `n` consecutive pages at `address`, in place of what is there; null `pages` unmaps.
    // Returns `address`, or null (unknown page, address outside a reservation).
    Native fn XMemMapPhysicalPages(address: *mut c_void, n: usize, pages: *const usize) -> *mut c_void {
        if map_physical(address, n, pages) {
            address
        } else {
            nativ64::api_ms_win_core_errorhandling::set_last_error(87); // ERROR_INVALID_PARAMETER
            std::ptr::null_mut()
        }
    }

    // One page at each address; null `pages` or a page number 0 unmaps that address.
    Native fn XMemMapPhysicalPagesScatter(addresses: *const *mut c_void, n: usize, pages: *const usize) -> i32 {
        if addresses.is_null() {
            return 0;
        }
        for i in 0..n {
            let address = addresses.add(i).read();
            let page = if pages.is_null() || pages.add(i).read() == 0 {
                std::ptr::null()
            } else {
                pages.add(i)
            };
            if !map_physical(address, 1, page) {
                return 0;
            }
        }
        1
    }

    // shortcut: every field is filled whatever `which` asks for; use is not split by bandwidth
    // class (GPU-optimal use reads 0).
    Native fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> i32 {
        if out.is_null() {
            return 0;
        }
        let resident = std::fs::read_to_string("/proc/self/statm")
            .ok()
            .and_then(|s| s.split_whitespace().nth(1)?.parse::<usize>().ok())
            .unwrap_or(0)
            * PAGE_SIZE;
        out.write(WorkingSet {
            title_limit: console().title_memory - TRANSFERRED.load(Ordering::Relaxed),
            title_used: resident,
            gpu_optimal_limit: console().gpu_optimal_memory,
            ..Default::default()
        });
        1
    }

    // Hands title memory (standard, in 2 MiB pages) to the system; kind 0 is the only transfer a
    // retail console has (the others involve tools memory).
    Native fn XMemTransferMemory(kind: u32, size: usize) -> i32 {
        if size == 0 {
            return 1;
        }
        let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
            return 0;
        };
        let standard = console().title_memory - console().gpu_optimal_memory;
        (kind == 0
            && TRANSFERRED
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                    t.checked_add(size).filter(|&t| t <= standard)
                })
                .is_ok()) as i32
    }

    Native fn XMemVirtualAlloc(base: *mut c_void, size: usize, kind: u32, flags: u64, protect: u32) -> *mut c_void {
        virtual_alloc(base, size, kind, flags, protect)
    }

    Native fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
        default_alloc(size, attributes)
    }

    Native fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
        default_free(address, attributes)
    }

    // The title's `__XMemAllocationHooks__` export is consulted (see `set_allocation_hooks`).
    Native fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
        alloc(size, attributes)
    }

    Native fn XMemFree(address: *mut c_void, attributes: u64) {
        free(address, attributes)
    }

    // A retail console has no tools memory.
    Native fn XMemIsToolsMemAvailable() -> i32 {
        0
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn chunk_cap_follows_the_free_ram() {
        let gib = 1u64 << 30;
        assert_eq!(chunk_cap(4, 100 * gib), MAX_CHUNKS);
        assert_eq!(chunk_cap(4, 4 * gib), 4 + 8);
        assert_eq!(chunk_cap(20, 2 * gib), 20);
        assert_eq!(chunk_cap(2, gib), MIN_CHUNKS);
    }

    #[test]
    fn a_waiting_remap_is_not_starved_by_back_to_back_submissions() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        use std::time::{Duration, Instant};
        static GATE: Gate = Gate::new();
        static STOP: AtomicBool = AtomicBool::new(false);
        let readers: Vec<_> = (0..3)
            .map(|_| {
                std::thread::spawn(|| {
                    while !STOP.load(SeqCst) {
                        let _s = GATE.enter();
                        std::thread::sleep(Duration::from_millis(2));
                    }
                })
            })
            .collect();
        std::thread::sleep(Duration::from_millis(20));
        let t = Instant::now();
        let g = GATE.remap(Duration::from_secs(10));
        let waited = t.elapsed();
        assert!(g.0.is_some(), "the remap took the gate");
        assert!(waited < Duration::from_millis(500), "waited {waited:?}");
        drop(g);
        STOP.store(true, SeqCst);
        for r in readers {
            r.join().unwrap();
        }
    }

    #[test]
    fn a_remap_gives_up_after_the_wait_and_submissions_go_on() {
        use std::time::Duration;
        let gate = Gate::new();
        let s = gate.enter();
        let g = gate.remap(Duration::from_millis(30));
        assert!(g.0.is_none(), "went ahead unprotected");
        drop(g);
        drop(s);
        // the gate is free again for both sides
        drop(gate.enter());
        assert!(gate.remap(Duration::from_millis(30)).0.is_some());
    }

    use super::*;

    const RW: u32 = 0x04;

    /// The pool, the hook table and the transfer counter are process-wide: tests run on parallel
    /// threads, so each one holds this lock for its whole body.
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static L: Mutex<()> = Mutex::new(());
        L.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn free_runs_best_fit_and_merge_within_a_chunk() {
        let mut f = FreeRuns::default();
        f.add_chunk(0);
        f.add_chunk(1);
        // from the start of the smallest run that holds the request
        assert_eq!(f.take(10), Some(0));
        assert_eq!(f.take(10), Some(10));
        // a fragment is filled before a whole chunk is split
        f.free(10);
        f.free(11);
        assert_eq!(f.take(2), Some(10));
        assert_eq!(f.take(CHUNK_SLOTS), Some(CHUNK_SLOTS));
        // the last slot of chunk 0 and the first of chunk 1 never merge
        f.free(CHUNK_SLOTS - 1);
        f.free(CHUNK_SLOTS);
        assert_eq!(f.runs.get(&(CHUNK_SLOTS - 1)), Some(&1));
        assert_eq!(f.runs.get(&CHUNK_SLOTS), Some(&1));
        // too long for any run: nothing, then the longest available
        assert_eq!(f.take(CHUNK_SLOTS), None);
        assert_eq!(f.take_longest(3), Some((20, 3)));
        assert_eq!(f.total(), CHUNK_SLOTS - 23 + 2);
    }

    #[test]
    fn a_pool_run_ends_at_the_first_page_without_a_view() {
        const P: usize = PHYSICAL_PAGE;
        let base = 0x7000_0000_0000usize;
        // scattered slots are one run; page 3 views nothing
        let views: crate::fx::HashMap<usize, usize> = [(0, 9), (1, 4), (2, 70), (4, 5)]
            .map(|(i, s)| (base + i * P, s))
            .into_iter()
            .collect();
        assert_eq!(run_end_in(&views, base + 0x40, 8 * P), Some(base + 3 * P));
        assert_eq!(run_end_in(&views, base + 0x40, 2 * P), Some(base + 2 * P));
        assert_eq!(run_end_in(&views, base + 3 * P, 8 * P), None);
    }

    #[test]
    fn spans_follow_consecutive_slots_of_one_chunk() {
        const P: usize = PHYSICAL_PAGE;
        let base = 0x7000_0000_0000usize;
        // pages 0..4 view slots 100..104, page 4 slot 200, pages 5 and 6 the slots around a
        // chunk end
        let mut p = PhysicalPool {
            chunks: vec![Some(PoolChunk::fake(0)), Some(PoolChunk::fake(1))],
            ..Default::default()
        };
        for i in 0..4 {
            p.views.insert(base + i * P, 100 + i);
        }
        p.views.insert(base + 4 * P, 200);
        p.views.insert(base + 5 * P, CHUNK_SLOTS - 1);
        p.views.insert(base + 6 * P, CHUNK_SLOTS);
        let addr = |slot: usize| {
            PoolChunk::fake(slot / CHUNK_SLOTS).address + ((slot % CHUNK_SLOTS) * P) as u64
        };
        let span = |a, b| match span_in(&p, a, b) {
            PoolSpan::Span {
                start,
                end,
                address,
                ..
            } => Some((start, end, address)),
            _ => None,
        };
        // inside the run: the whole run, at the device address of its first page
        assert_eq!(
            span(base + 2 * P + 8, base + 2 * P + 16),
            Some((base, base + 4 * P, addr(100)))
        );
        let mem = |c: usize| PoolChunk::fake(c).memory;
        let piece = |offset, len, c, slot: usize| PoolPiece {
            offset,
            len,
            memory: mem(c),
            memory_offset: ((slot % CHUNK_SLOTS) * P) as u64,
        };
        // another slot's page is not consecutive: the pieces to bind make one range
        assert_eq!(
            span_in(&p, base + 3 * P, base + 4 * P + 1),
            PoolSpan::Scattered {
                start: base + 3 * P,
                end: base + 5 * P,
                pieces: vec![
                    piece(0, P as u64, 0, 103),
                    piece(P as u64, P as u64, 0, 200)
                ],
            }
        );
        // so are consecutive slot numbers across a chunk end
        assert_eq!(
            span_in(&p, base + 5 * P, base + 6 * P + 1),
            PoolSpan::Scattered {
                start: base + 5 * P,
                end: base + 7 * P,
                pieces: vec![
                    piece(0, P as u64, 0, CHUNK_SLOTS - 1),
                    piece(P as u64, P as u64, 1, CHUNK_SLOTS)
                ],
            }
        );
        let PoolSpan::Scattered { pieces, .. } = span_in(&p, base + 2 * P, base + 7 * P) else {
            panic!("scattered");
        };
        assert_eq!(pieces.len(), 4, "a run of slots is one piece: {pieces:?}");
        assert_eq!(pieces[0], piece(0, 2 * P as u64, 0, 102));
        // a range running into a page that is not the pool's is refused, never a hole
        assert_eq!(span_in(&p, base + 2 * P, base + 8 * P), PoolSpan::Mixed);
        // a lone page is its own span, and an unmapped page is not pool
        assert_eq!(
            span(base + 4 * P, base + 4 * P + 4),
            Some((base + 4 * P, base + 5 * P, addr(200)))
        );
        assert_eq!(
            span_in(&p, base + 9 * P, base + 9 * P + 4),
            PoolSpan::NotPool
        );
    }

    #[test]
    fn graphics_memory_lands_at_or_above_4gib() {
        let _serial = serial();
        let p = unsafe {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * MIB,
                MEM_RESERVE | MEM_COMMIT,
                3,
                RW,
            )
        };
        assert!(!p.is_null());
        assert!(p as usize >= 1 << 32 && (p as usize) < 1 << 40);
        unsafe { (p as *mut u8).add(3 * MIB - 1).write(7) };
    }

    #[test]
    fn two_mib_pages_are_aligned() {
        let _serial = serial();
        let p = unsafe {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                MIB,
                MEM_RESERVE | MEM_COMMIT | PAGES_2M,
                3,
                RW,
            )
        };
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
    }

    #[test]
    fn reserve_then_commit() {
        let _serial = serial();
        let p = unsafe { XMemVirtualAlloc(std::ptr::null_mut(), 1 << 20, MEM_RESERVE, 3, RW) };
        assert!(!p.is_null());
        let q = unsafe { XMemVirtualAlloc(p, 4096, MEM_COMMIT, 3, RW) };
        assert_eq!(q, p);
        unsafe { (p as *mut u8).write(1) };
        assert!(unsafe { XMemVirtualAlloc(std::ptr::null_mut(), 0, MEM_RESERVE, 3, RW) }.is_null());
    }

    #[test]
    fn alloc_32bit_below_4gib_and_free() {
        let _serial = serial();
        let p = unsafe { XMemAllocDefault(64 << 10, ALLOC_32BIT) };
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        unsafe { (p as *mut u8).write(1) };
        unsafe { XMemFreeDefault(p, ALLOC_32BIT) };
    }

    #[test]
    fn physical_pages_are_distinct_slots() {
        let _serial = serial();
        let mut n = 5usize;
        let mut pages = [0usize; 5];
        assert_eq!(
            unsafe { XMemAllocatePhysicalPages(0x380, &mut n, pages.as_mut_ptr()) },
            1
        );
        assert_eq!(n, 5);
        let mut sorted = pages.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 5);
        let mut m = 2usize;
        let mut more = [0usize; 2];
        assert_eq!(
            unsafe { XMemAllocatePhysicalPages(0, &mut m, more.as_mut_ptr()) },
            1
        );
        assert!(more.iter().all(|p| !pages.contains(p)));
    }

    #[test]
    fn physical_pages_errors() {
        let _serial = serial();
        let mut pages = [0usize; 1];
        let mut n = 1usize;
        assert_eq!(
            unsafe { XMemAllocatePhysicalPages(0, std::ptr::null_mut(), pages.as_mut_ptr()) },
            0
        );
        assert_eq!(
            unsafe { XMemAllocatePhysicalPages(0, &mut n, std::ptr::null_mut()) },
            0
        );
        let mut zero = 0usize;
        assert_eq!(
            unsafe { XMemAllocatePhysicalPages(0, &mut zero, pages.as_mut_ptr()) },
            0
        );
        // more than the pool allows: refused, count reset, nothing taken
        let mut huge = MAX_PHYSICAL_PAGES + 1;
        assert_eq!(
            unsafe { XMemAllocatePhysicalPages(0, &mut huge, pages.as_mut_ptr()) },
            0
        );
        assert_eq!(huge, 0);
    }

    #[test]
    fn a_page_destination_read_lands_in_its_physical_pages() {
        use crate::xcrdapi::{execute, Request};
        let _serial = serial();
        unsafe {
            // three pages: the first two viewed at a reservation, the third not viewed at all
            let base =
                XMemVirtualAlloc(std::ptr::null_mut(), 2 * PHYSICAL_PAGE, MEM_RESERVE, 3, RW);
            assert!(!base.is_null());
            let mut n = 3usize;
            let mut pages = [0usize; 3];
            assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
            assert_eq!(XMemMapPhysicalPages(base, 2, pages.as_ptr()), base);
            let data: Vec<u8> = (0..PHYSICAL_PAGE as u32 * 2)
                .map(|i| (i * 7 / 3) as u8)
                .collect();
            let packed = miniz_oxide::deflate::compress_to_vec_zlib(&data, 6);
            let offset = 0x8000;
            let r = Request {
                options: 1 | 1 << 21 | 1 << 22, // zlib, page destination, memory source
                destination: pages.as_mut_ptr().cast(),
                page_offset: offset as u64,
                destination_size: data.len() as u32,
                source: packed.as_ptr().cast(),
                offset: 0,
                source_size: packed.len() as u32,
                intermediate_size: 0,
                tag: 0,
                name: std::ptr::null(),
            };
            assert_eq!(execute(&r), Ok(()));
            let seen = std::slice::from_raw_parts(base as *const u8, 2 * PHYSICAL_PAGE);
            assert_eq!(&seen[offset..], &data[..2 * PHYSICAL_PAGE - offset]);
            // the unviewed page got the rest once mapped
            let third = (base as usize + PHYSICAL_PAGE) as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(third, 1, pages.as_ptr().add(2)), third);
            let tail = std::slice::from_raw_parts(third as *const u8, offset);
            assert_eq!(tail, &data[2 * PHYSICAL_PAGE - offset..]);
            // a page number that is not allocated: refused
            let mut bad = [pages[0], 0x1230, pages[2]];
            let r = Request {
                destination: bad.as_mut_ptr().cast(),
                ..r
            };
            assert!(execute(&r).is_err());
            XMemFreePhysicalPages(3, pages.as_ptr());
        }
    }

    #[test]
    fn a_write_racing_a_remap_of_its_view_lands_in_its_own_page() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        let _serial = serial();
        unsafe {
            const VIEWED: usize = 256;
            let base = XMemVirtualAlloc(
                std::ptr::null_mut(),
                VIEWED * PHYSICAL_PAGE,
                MEM_RESERVE,
                3,
                RW,
            );
            assert!(!base.is_null());
            let b = base as usize;
            let mut n = VIEWED + 1;
            let mut pages = vec![0usize; VIEWED + 1];
            assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
            // the viewed pages at the reservation, the last one remapped over the first page's
            // address while the write runs
            assert_eq!(XMemMapPhysicalPages(base, VIEWED, pages.as_ptr()), base);
            let data = vec![0xA5u8; VIEWED * PHYSICAL_PAGE];
            static STOP: AtomicBool = AtomicBool::new(false);
            // the racer remaps the last page's address: the window is the whole copy
            let other = pages[VIEWED];
            let last = pages[VIEWED - 1];
            let at = b + (VIEWED - 1) * PHYSICAL_PAGE;
            let mut racer = std::thread::spawn(move || {
                let mut p = [other];
                let mut q = [last];
                while !STOP.load(SeqCst) {
                    let _ = XMemMapPhysicalPages(at as *mut c_void, 1, p.as_ptr());
                    let _ = XMemMapPhysicalPages(at as *mut c_void, 1, q.as_mut_ptr());
                }
            });
            // many rounds: before the write held the pool lock across the copy, a remap landing
            // mid-copy sent part of the bytes into the other page's slot
            for _ in 0..50 {
                assert!(write_physical(&pages[..VIEWED], 0, &data));
                STOP.store(true, SeqCst);
                racer.join().unwrap();
                // read the last page's slot back through its own address
                let one = [pages[VIEWED - 1]];
                assert_eq!(
                    XMemMapPhysicalPages(
                        (b + (VIEWED - 1) * PHYSICAL_PAGE) as *mut c_void,
                        1,
                        one.as_ptr()
                    ),
                    (b + (VIEWED - 1) * PHYSICAL_PAGE) as *mut c_void
                );
                let seen = std::slice::from_raw_parts(
                    (b + (VIEWED - 1) * PHYSICAL_PAGE) as *const u8,
                    PHYSICAL_PAGE,
                );
                assert!(
                    seen.iter().all(|&x| x == 0xA5),
                    "part of the write landed in the page remapped over the view"
                );
                // and the page remapped over it kept its own (zero) contents
                let probe =
                    XMemVirtualAlloc(std::ptr::null_mut(), PHYSICAL_PAGE, MEM_RESERVE, 3, RW);
                assert!(!probe.is_null());
                assert_eq!(
                    XMemMapPhysicalPages(probe, 1, pages.as_ptr().add(VIEWED)),
                    probe
                );
                let other_seen = std::slice::from_raw_parts(probe as *const u8, PHYSICAL_PAGE);
                assert!(
                    other_seen.iter().all(|&x| x == 0),
                    "the write landed in the page remapped over the view"
                );
                let _ =
                    nativ64::api_ms_win_core_memory::free(probe as usize, PHYSICAL_PAGE, 0x4000);
                let racer2 = std::thread::spawn(move || {
                    let mut p = [other];
                    let mut q = [last];
                    while !STOP.load(SeqCst) {
                        let _ = XMemMapPhysicalPages(at as *mut c_void, 1, p.as_ptr());
                        let _ = XMemMapPhysicalPages(at as *mut c_void, 1, q.as_mut_ptr());
                    }
                });
                STOP.store(false, SeqCst);
                racer = racer2;
            }
            STOP.store(true, SeqCst);
            racer.join().unwrap();
            XMemFreePhysicalPages(VIEWED + 1, pages.as_ptr());
        }
    }

    #[test]
    fn placeholders_split_then_map_physical_pages() {
        let _serial = serial();
        unsafe {
            let base =
                XMemVirtualAlloc(std::ptr::null_mut(), 4 * PHYSICAL_PAGE, MEM_RESERVE, 3, RW);
            assert!(!base.is_null());
            let b = base as usize;
            // split into placeholders, then replace the first one as the title does
            let kind = MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | PAGES_2M | 0x40_0000;
            assert_eq!(
                nativ64::api_ms_win_core_memory::free(b, PHYSICAL_PAGE, 0x8002),
                Ok(())
            );
            assert_eq!(XMemVirtualAlloc(base, PHYSICAL_PAGE, kind, 3, RW), base);
            // a range that is not exactly one placeholder cannot be replaced
            assert!(XMemVirtualAlloc(base, 2 * PHYSICAL_PAGE, kind, 3, RW).is_null());
            let mut n = 2usize;
            let mut pages = [0usize; 2];
            assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
            assert!(pages.iter().all(|p| p % 16 == 0 && *p != 0));
            assert_eq!(XMemMapPhysicalPages(base, 1, pages.as_ptr()), base);
            let next = (b + PHYSICAL_PAGE) as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(next, 1, pages.as_ptr().add(1)), next);
            // a run spanning two allocations is refused
            assert!(XMemMapPhysicalPages(base, 2, pages.as_ptr()).is_null());
            (b as *mut u8).write(5);
            ((b + PHYSICAL_PAGE) as *mut u8).write(6);
            // the same pages seen at a second address alias
            let second = XMemVirtualAlloc(std::ptr::null_mut(), PHYSICAL_PAGE, MEM_RESERVE, 3, RW);
            assert_eq!(
                XMemMapPhysicalPages(second, 1, pages.as_ptr().add(1)),
                second
            );
            assert_eq!((second as *const u8).read(), 6);
            // errors: unknown page, address outside any reservation, unmapped address
            assert!(XMemMapPhysicalPages(base, 1, [0x1230usize].as_ptr()).is_null());
            assert!(
                XMemMapPhysicalPages(0x7000_0000_0000 as *mut c_void, 1, pages.as_ptr()).is_null()
            );
            assert!(XMemMapPhysicalPages(null_mut_misaligned(), 1, pages.as_ptr()).is_null());
            // scatter, with a 0 page unmapping
            let at = [base, (b + PHYSICAL_PAGE) as *mut c_void];
            assert_eq!(
                XMemMapPhysicalPagesScatter(at.as_ptr(), 2, [pages[1], 0].as_ptr()),
                1
            );
            assert_eq!((b as *const u8).read(), 6);
            assert_eq!(
                XMemMapPhysicalPagesScatter(std::ptr::null(), 1, pages.as_ptr()),
                0
            );
            assert_eq!(XMemMapPhysicalPages(base, 1, std::ptr::null()), base);
            // free: twice is harmless, null fails
            assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
            assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
            assert_eq!(XMemFreePhysicalPages(1, std::ptr::null()), 0);
            assert!(XMemMapPhysicalPages(base, 1, pages.as_ptr()).is_null());
        }
    }

    /// A reserved region of `n` pages, and `m` physical pages mapped at its start.
    unsafe fn region_with_pages(n: usize, m: usize) -> (usize, Vec<usize>) {
        let base = XMemVirtualAlloc(std::ptr::null_mut(), n * PHYSICAL_PAGE, MEM_RESERVE, 3, RW);
        assert!(!base.is_null());
        let mut count = m;
        let mut pages = vec![0usize; m];
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()),
            1
        );
        assert_eq!(XMemMapPhysicalPages(base, m, pages.as_ptr()), base);
        (base as usize, pages)
    }

    /// True when the pool file holds data in the slot's range (`SEEK_DATA`), whatever other
    /// tests do with other slots.
    fn slot_has_data(number: usize) -> bool {
        let p = pool().lock().unwrap_or_else(|e| e.into_inner());
        let slot = live_slot(&p, number).expect("live slot");
        let at = (slot * PHYSICAL_PAGE) as libc::off_t;
        // SAFETY: plain lseek on the pool's own descriptor.
        let data = unsafe { libc::lseek(p.fd.unwrap(), at, libc::SEEK_DATA) };
        data >= 0 && data < at + PHYSICAL_PAGE as libc::off_t
    }

    /// Bytes of data the pool file holds in the slot of page `number`.
    fn slot_data(number: usize) -> u64 {
        let p = pool().lock().unwrap_or_else(|e| e.into_inner());
        let slot = live_slot(&p, number).expect("live slot");
        data_bytes(
            p.fd.unwrap(),
            slot * PHYSICAL_PAGE,
            (slot + 1) * PHYSICAL_PAGE,
        )
    }

    #[test]
    fn an_unmapped_held_page_gives_back_its_zero_pages_and_keeps_its_data() {
        let _serial = serial();
        unsafe {
            let (base, pages) = region_with_pages(2, 2);
            // both slots fully written: the first holds data in its first 4 KiB only
            std::ptr::write_bytes(base as *mut u8, 0, 2 * PHYSICAL_PAGE);
            std::ptr::write_bytes(base as *mut u8, 0xab, PAGE_SIZE);
            assert_eq!(slot_data(pages[0]), PHYSICAL_PAGE as u64);
            assert_eq!(
                XMemMapPhysicalPages(base as *mut c_void, 1, std::ptr::null()),
                base as *mut c_void
            );
            let slot = live_slot(&pool().lock().unwrap(), pages[0]).unwrap();
            let entry = |s| pool().lock().unwrap().unviewed.get(&s).copied();
            let u = entry(slot).expect("recorded as unviewed");
            assert_eq!(u.why, Unview::Unmap);
            assert!(!u.punched);
            // the GPU syncs twice (the first drops the imports over the address); other
            // tests' slots may fill a batch, so release until this one is done
            note_gpu_sync();
            note_gpu_sync();
            for _ in 0..1000 {
                if entry(slot).is_some_and(|u| u.punched) {
                    break;
                }
                release_unviewed();
            }
            assert!(entry(slot).unwrap().punched);
            assert_eq!(
                slot_data(pages[0]),
                PAGE_SIZE as u64,
                "only the written page stays"
            );
            assert_eq!(
                slot_data(pages[1]),
                PHYSICAL_PAGE as u64,
                "a viewed slot is never punched"
            );
            // mapped again: the data is back, the rest reads zero
            assert_eq!(
                XMemMapPhysicalPages(base as *mut c_void, 1, pages.as_ptr()),
                base as *mut c_void
            );
            assert!(entry(slot).is_none());
            assert_eq!((base as *const u8).add(PAGE_SIZE - 1).read(), 0xab);
            assert_eq!((base as *const u8).add(PAGE_SIZE).read(), 0);
            XMemFreePhysicalPages(2, pages.as_ptr());
        }
    }

    #[test]
    fn a_decommitted_view_no_longer_views_its_slot() {
        let _serial = serial();
        unsafe {
            let (base, pages) = region_with_pages(2, 1);
            assert!(is_pool_backed(base));
            nativ64::api_ms_win_core_memory::free(base, PHYSICAL_PAGE, 0x4000).unwrap();
            forget_freed_views(&mut pool().lock().unwrap());
            assert!(!is_pool_backed(base));
            let slot = live_slot(&pool().lock().unwrap(), pages[0]).unwrap();
            let why = pool().lock().unwrap().unviewed.get(&slot).map(|u| u.why);
            assert_eq!(why, Some(Unview::Freed));
            XMemFreePhysicalPages(1, pages.as_ptr());
        }
    }

    #[test]
    fn freed_physical_pages_leave_the_file_and_their_views_become_private_zeros() {
        let _serial = serial();
        unsafe {
            let (base, pages) = region_with_pages(4, 4);
            std::ptr::write_bytes(base as *mut u8, 0xab, 4 * PHYSICAL_PAGE);
            assert!(pages.iter().all(|&n| slot_has_data(n)));
            assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
            assert!(!is_pool_backed(base) && !is_pool_backed(base + PHYSICAL_PAGE));
            assert!(is_pool_backed(base + 2 * PHYSICAL_PAGE));
            assert_eq!((base as *const u8).read(), 0, "a freed view reads zero");
            assert_eq!(((base + 2 * PHYSICAL_PAGE) as *const u8).read(), 0xab);
            assert!(slot_has_data(pages[2]) && slot_has_data(pages[3]));
            // a write through a freed view stays private: it never reaches the file, and a
            // slot taken again starts empty
            std::ptr::write_bytes(base as *mut u8, 0xcd, 2 * PHYSICAL_PAGE);
            let mut again = 2usize;
            let mut more = [0usize; 2];
            assert_eq!(
                XMemAllocatePhysicalPages(0, &mut again, more.as_mut_ptr()),
                1
            );
            assert!(
                more.iter().all(|&n| !slot_has_data(n)),
                "reused slots start empty"
            );
            XMemFreePhysicalPages(2, more.as_ptr());
            XMemFreePhysicalPages(2, pages[2..].as_ptr());
        }
    }

    #[test]
    fn a_copy_gives_zeros_for_pages_never_written_without_filling_them() {
        let _serial = serial();
        unsafe {
            let (base, pages) = region_with_pages(3, 3);
            std::ptr::write_bytes((base + PHYSICAL_PAGE) as *mut u8, 0x5a, PHYSICAL_PAGE);
            assert!(!slot_has_data(pages[0]) && slot_has_data(pages[1]));
            // from the middle of page 0 to the middle of page 2
            let (at, len) = (base + 100, 2 * PHYSICAL_PAGE);
            let copy = copy_skipping_holes(at, len).expect("holes in the range");
            assert_eq!(copy.len(), len);
            let split = PHYSICAL_PAGE - 100;
            assert!(copy[..split].iter().all(|&b| b == 0));
            assert!(copy[split..split + PHYSICAL_PAGE]
                .iter()
                .all(|&b| b == 0x5a));
            assert!(copy[split + PHYSICAL_PAGE..].iter().all(|&b| b == 0));
            assert!(
                !slot_has_data(pages[0]) && !slot_has_data(pages[2]),
                "the holes were not read"
            );
            // no hole: the memory is read as it is
            assert!(copy_skipping_holes(base + PHYSICAL_PAGE, PHYSICAL_PAGE).is_none());
            XMemFreePhysicalPages(3, pages.as_ptr());
        }
    }

    #[test]
    fn all_holes_tells_ranges_of_unwritten_slots_with_one_seek_per_run() {
        let _serial = serial();
        unsafe {
            let (base, pages) = region_with_pages(4, 4);
            assert!(all_holes(base, 4 * PHYSICAL_PAGE));
            assert!(all_holes(base + 100, 10));
            // data in the third page of the run: the pages after it are still holes
            std::ptr::write_bytes((base + 2 * PHYSICAL_PAGE + 8) as *mut u8, 1, 1);
            let end = base + 4 * PHYSICAL_PAGE;
            assert_eq!(hole_pages(base, end).unwrap(), [true, true, false, true]);
            assert!(!all_holes(base, 4 * PHYSICAL_PAGE));
            assert!(all_holes(base, 2 * PHYSICAL_PAGE));
            assert!(all_holes(base + 3 * PHYSICAL_PAGE, PHYSICAL_PAGE));
            XMemFreePhysicalPages(4, pages.as_ptr());
            // memory that is not the pool is never "holes"
            let plain = [0u8; 16];
            assert!(!all_holes(plain.as_ptr() as usize, plain.len()));
        }
    }

    #[test]
    fn slot_runs_counts_breaks() {
        let _serial = serial();
        assert_eq!(slot_runs(&[5]), 1);
        assert_eq!(slot_runs(&[5, 6, 7]), 1);
        assert_eq!(slot_runs(&[5, 7, 8, 3]), 3);
        assert_eq!(slot_runs(&[6, 5]), 2);
    }

    #[test]
    fn slot_contiguity_needs_consecutive_slots_of_one_chunk() {
        let _serial = serial();
        let page = PHYSICAL_PAGE;
        let views: crate::fx::HashMap<usize, usize> = [
            (0, 7),
            (1, 8),
            (2, 3),
            (3, CHUNK_SLOTS - 1),
            (4, CHUNK_SLOTS),
        ]
        .map(|(i, s)| (i * page, s))
        .into_iter()
        .collect();
        assert_eq!(slot_contiguous(&views, 4, 2 * page), Some(true));
        assert_eq!(slot_contiguous(&views, 0, 2 * page + 1), Some(false));
        // consecutive slots, but in two chunks
        assert_eq!(slot_contiguous(&views, 3 * page, 5 * page), Some(false));
        assert_eq!(slot_contiguous(&views, 4 * page, 6 * page), None);
        assert_eq!([1, 2, 16, 256].map(alloc_bucket), [0, 1, 2, 3]);
    }

    #[test]
    fn alias_pages_share_memory_and_unmap_reads_zero() {
        let _serial = serial();
        unsafe {
            let (pool, _pages) = region_with_pages(2, 2);
            let dst = XMemVirtualAlloc(std::ptr::null_mut(), 6 * PHYSICAL_PAGE, MEM_RESERVE, 3, RW)
                as usize;
            // write through the pool, read at the destination and back
            (pool as *mut u8).write(11);
            ((pool + PHYSICAL_PAGE) as *mut u8).write(22);
            assert!(alias_pages(dst, &[pool, pool + PHYSICAL_PAGE]));
            assert_eq!((dst as *const u8).read(), 11);
            assert_eq!(((dst + PHYSICAL_PAGE) as *const u8).read(), 22);
            (dst as *mut u8).add(1).write(33);
            assert_eq!((pool as *const u8).add(1).read(), 33);
            // one page repeated
            let rep = dst + 2 * PHYSICAL_PAGE;
            assert!(alias_pages(rep, &[pool; 3]));
            for i in 0..3 {
                assert_eq!(((rep + i * PHYSICAL_PAGE) as *const u8).read(), 11);
            }
            ((rep + PHYSICAL_PAGE) as *mut u8).write(44);
            assert_eq!((pool as *const u8).read(), 44);
            assert_eq!((dst as *const u8).read(), 44);
            // unmapped reads zero, and no longer writes through
            assert!(unmap_pages(dst, 1));
            assert_eq!((dst as *const u8).read(), 0);
            (dst as *mut u8).write(9);
            assert_eq!((pool as *const u8).read(), 44);
            // not physical memory, misaligned, empty: nothing changes
            let plain =
                XMemVirtualAlloc(std::ptr::null_mut(), PHYSICAL_PAGE, MEM_RESERVE, 3, RW) as usize;
            assert!(!alias_pages(dst, &[plain]));
            assert!(!alias_pages(dst, &[pool, plain]));
            assert_eq!((dst as *const u8).read(), 9);
            assert!(!alias_pages(dst + 1, &[pool]));
            assert!(!alias_pages(dst, &[]));
        }
    }

    #[test]
    fn remapping_the_pool_updates_the_reverse_table() {
        let _serial = serial();
        unsafe {
            let (pool, pages) = region_with_pages(2, 2);
            let dst =
                XMemVirtualAlloc(std::ptr::null_mut(), PHYSICAL_PAGE, MEM_RESERVE, 3, RW) as usize;
            (pool as *mut u8).write(1);
            // the pool address now views the second physical page
            assert_eq!(
                XMemMapPhysicalPages(pool as *mut c_void, 1, pages.as_ptr().add(1)),
                pool as *mut c_void
            );
            (pool as *mut u8).write(2);
            assert!(alias_pages(dst, &[pool]));
            assert_eq!((dst as *const u8).read(), 2);
            // unmapped, then freed: no longer a source
            assert_eq!(
                XMemMapPhysicalPages(pool as *mut c_void, 1, std::ptr::null()),
                pool as *mut c_void
            );
            assert!(!alias_pages(dst, &[pool]));
            let (pool2, pages2) = region_with_pages(1, 1);
            assert!(alias_pages(dst, &[pool2]));
            assert_eq!(XMemFreePhysicalPages(1, pages2.as_ptr()), 1);
            assert!(!alias_pages(dst, &[pool2]));
        }
    }

    #[test]
    fn a_map_records_its_change_after_the_pages_are_replaced() {
        unsafe {
            nativ64::api_ms_win_core_memory::watch_gpu_changes();
            let (pool, pages) = region_with_pages(2, 2);
            nativ64::api_ms_win_core_memory::take_gpu_changes();
            assert_eq!(
                XMemMapPhysicalPages(pool as *mut c_void, 1, pages.as_ptr().add(1)),
                pool as *mut c_void
            );
            // once before the mmap (the table) and once after it: an import made in between
            // is dropped again, or a driver rejects the submissions that name it
            let mine = nativ64::api_ms_win_core_memory::take_gpu_changes()
                .into_iter()
                .filter(|&(a, n)| a == pool && n == PHYSICAL_PAGE)
                .count();
            assert!(mine >= 2, "{mine} change records");
        }
    }

    fn null_mut_misaligned() -> *mut c_void {
        0x1234 as *mut c_void
    }

    #[test]
    fn working_set_and_transfer() {
        let _serial = serial();
        unsafe {
            assert_eq!(XMemGetWorkingSetStatistics(0, std::ptr::null_mut()), 0);
            let mut w = WorkingSet::default();
            assert_eq!(XMemGetWorkingSetStatistics(0, &mut w), 1);
            assert!(w.title_limit > w.gpu_optimal_limit && w.title_used > 0);
            assert_eq!(w.title_limit, 7776 << 20);
            assert_eq!(w.gpu_optimal_limit, 0);
            assert_eq!(XMemTransferMemory(0, 0), 1);
            assert_eq!(XMemTransferMemory(1, 4096), 0);
            assert_eq!(XMemTransferMemory(0, usize::MAX), 0);
            assert_eq!(XMemTransferMemory(0, 4096), 1);
            assert_eq!(XMemGetWorkingSetStatistics(0, &mut w), 1);
            assert_eq!(w.title_limit, (7776 << 20) - 2 * MIB);
            assert_eq!(XMemTransferMemory(0, 16 << 30), 0);
        }
    }

    unsafe extern "win64" fn test_alloc(size: usize, attributes: u64) -> *mut c_void {
        // marks the call: the size and the attributes end up in the returned "address"
        (size ^ attributes as usize) as *mut c_void
    }

    unsafe extern "win64" fn test_free(address: *mut c_void, _attributes: u64) {
        FREED.store(address as usize, Ordering::SeqCst);
    }

    static FREED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    #[test]
    fn title_hooks_see_alloc_and_free() {
        let _serial = serial();
        let table = [
            test_alloc as *const () as usize,
            test_free as *const () as usize,
        ];
        let attrs = GPU_ALLOC_ATTRIBUTES | 16 << ALIGNMENT_SHIFT;
        let p = alloc_with(table.as_ptr(), 0x1000, attrs);
        assert_eq!(p as usize, 0x1000 ^ attrs as usize);
        free_with(table.as_ptr(), 0x1234 as *mut c_void, attrs);
        assert_eq!(FREED.load(Ordering::SeqCst), 0x1234);
    }

    #[test]
    fn gpu_class_memory_is_graphics_memory_without_hooks() {
        let _serial = serial();
        let attrs = GPU_ALLOC_ATTRIBUTES | 16 << ALIGNMENT_SHIFT;
        let p = alloc_with(std::ptr::null(), 3 * MIB, attrs);
        assert!(!p.is_null());
        assert!(p as usize >= 1 << 32 && (p as usize) < 1 << 40);
        assert_eq!(p as usize % (64 << 10), 0);
        unsafe { (p as *mut u8).add(3 * MIB - 1).write(7) };
        free_with(std::ptr::null(), p, attrs);
    }

    #[test]
    fn alloc_honours_alignment() {
        let _serial = serial();
        let attrs = 12u64 << ALIGNMENT_SHIFT;
        let p = unsafe { XMemAlloc(100, attrs) };
        assert!(!p.is_null());
        assert_eq!(p as usize % 4096, 0);
        unsafe { XMemFree(p, attrs) };
        assert_eq!(unsafe { XMemIsToolsMemAvailable() }, 0);
    }
}
