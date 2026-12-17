//! `api-ms-win-core-memory`: `VirtualAlloc`/`VirtualFree`/`VirtualProtect`/`VirtualQuery` on
//! `mmap`/`mprotect`/`munmap`, with a table of every allocation the title (and `xmem.dll`, which
//! allocates through [`alloc`]) made.
//!
//! * An allocation is a reservation: one anonymous `PROT_NONE` mapping placed at a 64 KiB
//!   boundary. The table keeps, per 4 KiB page, `0` (reserved) or the committed Windows
//!   protection. Committing is `mprotect`; decommitting maps fresh `PROT_NONE` pages over the
//!   range (so a later commit reads zeros); releasing unmaps the whole allocation.
//! * Errors follow Windows: `ERROR_INVALID_PARAMETER` (87) for a bad size, type or protection,
//!   `ERROR_INVALID_ADDRESS` (487) for an address outside the allocation it names, or free /
//!   uncommitted memory where committed memory is required, `ERROR_NOT_ENOUGH_MEMORY` (8) when no
//!   address range is left, `ERROR_BAD_LENGTH` (24) for a short `MEMORY_BASIC_INFORMATION`,
//!   `ERROR_INVALID_HANDLE` (6) for a process other than the current one (`-1`).
//! * Memory the table does not know (the loaded images, the host's own mappings) is read from
//!   `/proc/self/maps` by `VirtualQuery`/`VirtualProtect`: reported committed and private, its
//!   protection taken from the mapping's permissions.
//!
//! shortcut: `PAGE_GUARD` is recorded and reported but not enforced; `MEM_RESET`,
//! `MEM_WRITE_WATCH`, `MEM_PHYSICAL`, large pages and placeholders are refused as invalid types;
//! `MEM_TOP_DOWN` is accepted and ignored; `VirtualAlloc` addresses start at 1 TiB, out of the way
//! of graphics memory (4 GiB to 1 TiB).

use crate::api_ms_win_core_errorhandling::set_last_error;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Condvar, Mutex, MutexGuard};

pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_RESERVE: u32 = 0x2000;
pub const MEM_DECOMMIT: u32 = 0x4000;
pub const MEM_RELEASE: u32 = 0x8000;
pub const MEM_FREE: u32 = 0x1_0000;
pub const MEM_PRIVATE: u32 = 0x2_0000;
pub const MEM_MAPPED: u32 = 0x4_0000;
pub const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
const MEM_TOP_DOWN: u32 = 0x10_0000;
/// With `MEM_RELEASE` and a size: gives the pages back but keeps the range reserved.
pub const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;

const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
const ERROR_BAD_LENGTH: u32 = 24;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_NOACCESS: u32 = 998;
const ERROR_INVALID_ADDRESS: u32 = 487;

const PAGE: usize = 4096;
const GRANULARITY: usize = 64 << 10;
/// Highest user-mode address.
const MAX_ADDRESS: usize = 0x7FFF_FFFE_FFFF;
const PAGE_NOACCESS: u32 = 0x01;
const PAGE_GUARD: u32 = 0x100;
const PAGE_NOCACHE: u32 = 0x200;
const PAGE_WRITECOMBINE: u32 = 0x400;
/// `sizeof(MEMORY_BASIC_INFORMATION)` on x64.
const MBI_SIZE: usize = 48;
/// The process handle meaning "this process".
const CURRENT_PROCESS: usize = usize::MAX;

/// Where an allocation without an address may land: the first free aligned spot in `lo..=hi`.
#[derive(Clone, Copy)]
pub struct Placement {
    pub lo: usize,
    pub hi: usize,
    pub align: usize,
}

/// Default range of `VirtualAlloc` without an address.
const DEFAULT_PLACEMENT: Placement = Placement {
    lo: 1 << 40,
    hi: MAX_ADDRESS,
    align: GRANULARITY,
};

struct Region {
    size: usize,
    alloc_protect: u32,
    /// Per page: 0 reserved, else the committed Windows protection. Changed only through
    /// [`Region::set`], which keeps `runs` in step.
    pages: Vec<u16>,
    /// The maximal runs of usable pages ([`usable`]): first page -> page past the last. Finds
    /// the run around a page in O(log runs) instead of scanning the page states of the whole
    /// allocation (a pool is hundreds of thousands of pages, looked up per GPU access).
    runs: BTreeMap<usize, usize>,
}

/// Whether a page state is committed and accessible.
fn usable(p: u16) -> bool {
    p != 0 && p & 0xff != PAGE_NOACCESS as u16
}

impl Region {
    /// An allocation of `size` bytes whose pages all hold `state`.
    fn new(size: usize, alloc_protect: u32, state: u16) -> Region {
        let mut r = Region {
            size,
            alloc_protect,
            pages: vec![0; size / PAGE],
            runs: BTreeMap::new(),
        };
        r.set(0, size / PAGE, state);
        r
    }

    /// An allocation made of these page states (a split of another one).
    fn from_pages(alloc_protect: u32, pages: Vec<u16>) -> Region {
        let mut runs = BTreeMap::new();
        let mut i = 0;
        while i < pages.len() {
            if usable(pages[i]) {
                let n = pages[i..].iter().take_while(|&&p| usable(p)).count();
                runs.insert(i, i + n);
                i += n;
            } else {
                i += 1;
            }
        }
        Region {
            size: pages.len() * PAGE,
            alloc_protect,
            pages,
            runs,
        }
    }

    /// Sets pages `first..last` to `state` and updates the runs they touch.
    fn set(&mut self, first: usize, last: usize, state: u16) {
        if first >= last {
            return;
        }
        self.pages[first..last].fill(state);
        // The runs overlapping or adjacent to first..last (disjoint and sorted, so their ends
        // fall as their starts do).
        let touched: Vec<(usize, usize)> = self
            .runs
            .range(..=last)
            .rev()
            .take_while(|&(_, &e)| e >= first)
            .map(|(&s, &e)| (s, e))
            .collect();
        let (mut lo, mut hi) = (first, last);
        for &(s, e) in &touched {
            self.runs.remove(&s);
            if usable(state) {
                (lo, hi) = (lo.min(s), hi.max(e));
            } else {
                if s < first {
                    self.runs.insert(s, first);
                }
                if e > last {
                    self.runs.insert(last, e);
                }
            }
        }
        if usable(state) {
            self.runs.insert(lo, hi);
        }
    }

    /// The run of usable pages holding page `i`.
    fn run_of(&self, i: usize) -> Option<(usize, usize)> {
        let (&s, &e) = self.runs.range(..=i).next_back()?;
        (i < e).then_some((s, e))
    }
}

struct Table {
    regions: BTreeMap<usize, Region>,
    /// Where the next address search of each `Placement::lo` starts.
    cursors: BTreeMap<usize, usize>,
    /// Ranges a host thread is accessing ([`pin_committed`], [`pin_copy`]): one entry per pin.
    pins: Vec<Pin>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pin {
    start: usize,
    end: usize,
    /// The pages must stay writable too.
    write: bool,
}

static TABLE: Mutex<Table> = Mutex::new(Table {
    regions: BTreeMap::new(),
    cursors: BTreeMap::new(),
    pins: Vec::new(),
});
/// Signalled when a pin goes.
static UNPINNED: Condvar = Condvar::new();

fn table() -> MutexGuard<'static, Table> {
    TABLE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Waits, the table unlocked meanwhile, until no pin overlaps `start..end`: what makes pages
/// unreadable (decommit, release, a placeholder, a protection without read) waits for the
/// threads that pinned them.
fn unpinned(t: MutexGuard<'static, Table>, start: usize, end: usize) -> MutexGuard<'static, Table> {
    wait_for_pins(t, start, end, false)
}

/// [`unpinned`] for a change of protection to `new`: one that keeps the pages readable waits
/// only for the writers, and only if it takes write access away.
fn reprotectable(
    t: MutexGuard<'static, Table>,
    start: usize,
    end: usize,
    new: u32,
) -> MutexGuard<'static, Table> {
    let host = host_prot(new);
    if host & libc::PROT_READ == 0 {
        unpinned(t, start, end)
    } else if host & libc::PROT_WRITE == 0 {
        wait_for_pins(t, start, end, true)
    } else {
        t
    }
}

fn wait_for_pins(
    mut t: MutexGuard<'static, Table>,
    start: usize,
    end: usize,
    writers_only: bool,
) -> MutexGuard<'static, Table> {
    while t
        .pins
        .iter()
        .any(|p| p.start < end && start < p.end && (p.write || !writers_only))
    {
        t = crate::handles::suspend::blocking(|| UNPINNED.wait(t))
            .unwrap_or_else(|e| e.into_inner());
    }
    t
}

/// A range whose pages of the table stay accessible while this lives (see [`pin_committed`]
/// and [`pin_copy`]).
#[derive(Debug)]
pub struct Pinned(Pin);

impl Drop for Pinned {
    fn drop(&mut self) {
        let mut t = table();
        if let Some(i) = t.pins.iter().position(|&p| p == self.0) {
            t.pins.swap_remove(i);
        }
        drop(t);
        UNPINNED.notify_all();
    }
}

/// When every page of `addr..addr + size` is committed and accessible (as [`is_committed`]):
/// a pin that keeps them so until it is dropped. A `VirtualFree`, a placeholder split or a
/// `VirtualProtect` that would take read access away from a pinned page waits for the pin, so
/// a host thread (the GPU backend hashing or detiling a texture) can read title memory that
/// another title thread is freeing. The pinning thread must not free or protect the range
/// itself while it holds the pin, and must hold it briefly: such calls of the title block.
pub fn pin_committed(addr: usize, size: usize) -> Option<Pinned> {
    let end = addr.checked_add(size)?;
    let mut t = table();
    if !committed_in(&t, addr, end) {
        return None;
    }
    Some(pin(&mut t, addr, end, false))
}

fn pin(t: &mut Table, start: usize, end: usize, write: bool) -> Pinned {
    let p = Pin { start, end, write };
    t.pins.push(p);
    Pinned(p)
}

/// For a host copy from (or, with `write`, into) memory the title names: None when a byte of
/// `addr..addr + size` cannot be accessed that way, else a pin that keeps the title's pages of
/// it so until dropped (same rules as [`pin_committed`]). The range may cross adjacent
/// allocations. Parts outside the table (the host's heap, for one) are checked against the
/// host's mappings but nothing holds them: only the table's pages are pinned.
pub fn pin_copy(addr: usize, size: usize, write: bool) -> Option<Pinned> {
    let end = addr.checked_add(size)?;
    let need = if write {
        libc::PROT_WRITE
    } else {
        libc::PROT_READ
    };
    let mut outside = Vec::new();
    let mut t = table();
    let mut at = addr;
    while at < end {
        if let Some(b) = find(&t, at) {
            let r = &t.regions[&b];
            let stop = end.min(b + r.size);
            let pages = &r.pages[(at - b) / PAGE..(stop - b).div_ceil(PAGE)];
            if !pages
                .iter()
                .all(|&p| usable(p) && host_prot(u32::from(p)) & need != 0)
            {
                return None;
            }
            at = stop;
        } else {
            let next = t.regions.range(at..).next();
            let stop = next.map_or(end, |(&b, _)| b.min(end));
            outside.push((at, stop));
            at = stop;
        }
    }
    let pinned = pin(&mut t, addr, end, write);
    drop(t);
    outside
        .into_iter()
        .all(|(a, b)| host_accessible(a, b, write))
        .then_some(pinned)
}

/// Whether the host's own mappings let `start..end` be read (or written). Faults the pages in.
fn host_accessible(start: usize, end: usize, write: bool) -> bool {
    let first = start & !(PAGE - 1);
    let advice = if write {
        libc::MADV_POPULATE_WRITE
    } else {
        libc::MADV_POPULATE_READ
    };
    // SAFETY: populating changes no content; an unmapped or protected range is an error.
    if unsafe { libc::madvise(first as *mut c_void, end - first, advice) } == 0 {
        return true;
    }
    // EINVAL also stands for mappings that cannot be populated (device memory): ask the maps.
    if std::io::Error::last_os_error().raw_os_error() != Some(libc::EINVAL) {
        return false;
    }
    let mut at = start;
    while at < end {
        match host_mapping(at) {
            Some((_, e, r, w, _)) if (write && w) || (!write && r) => at = e,
            _ => return false,
        }
    }
    true
}

/// Ranges the GPU backend must forget (see [`take_gpu_changes`]).
static CHANGES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
/// Whether anything watches [`CHANGES`]: nothing is recorded before the first `watch`.
static WATCHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Starts recording the ranges that are decommitted, released, remapped or replaced, for
/// [`take_gpu_changes`]. Idempotent; the GPU backend calls it when it is made.
pub fn watch_gpu_changes() {
    WATCHED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Records that the memory at `addr..addr + len` changed under whatever the GPU imported
/// (a no-op until [`watch_gpu_changes`]). Also used by owners of memory outside the table.
pub fn note_change(addr: usize, len: usize) {
    if len != 0 && WATCHED.load(std::sync::atomic::Ordering::Relaxed) {
        CHANGES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((addr, len));
    }
}

/// The `(address, length)` ranges recorded since the last call; empty (and cheap) mostly.
pub fn take_gpu_changes() -> Vec<(usize, usize)> {
    if !WATCHED.load(std::sync::atomic::Ordering::Relaxed) {
        return Vec::new();
    }
    std::mem::take(&mut *CHANGES.lock().unwrap_or_else(|e| e.into_inner()))
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

/// Windows protection to host protection bits.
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

/// Windows protection from host permissions (`rwx`).
fn win_prot(r: bool, w: bool, x: bool) -> u32 {
    match (r, w, x) {
        (false, false, false) => PAGE_NOACCESS,
        (true, false, false) => 0x02,
        (_, true, false) => 0x04,
        (false, false, true) => 0x10,
        (true, false, true) => 0x20,
        (_, true, true) => 0x40,
    }
}

/// A protection constant: one base value, plus at most the guard/no-cache/write-combine modifiers
/// (not on `PAGE_NOACCESS`, and not several at once).
fn valid_protect(p: u32) -> bool {
    let base = p & 0xff;
    let modifiers = p & !0xff;
    if !matches!(base, 0x01 | 0x02 | 0x04 | 0x08 | 0x10 | 0x20 | 0x40 | 0x80) {
        return false;
    }
    if modifiers & !(PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE) != 0
        || modifiers.count_ones() > 1
    {
        return false;
    }
    !(base == PAGE_NOACCESS && modifiers != 0)
}

fn mmap_fixed_reserve(at: usize, size: usize, flags: libc::c_int) -> bool {
    // SAFETY: an anonymous mapping; MAP_FIXED_NOREPLACE never replaces an existing one, and the
    // plain MAP_FIXED callers own the range through the table.
    let p = unsafe {
        libc::mmap(
            at as *mut c_void,
            size,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | flags,
            -1,
            0,
        )
    };
    if p as usize == at {
        return true;
    }
    if p != libc::MAP_FAILED {
        // SAFETY: undoes the mapping a kernel without MAP_FIXED_NOREPLACE put elsewhere.
        unsafe { libc::munmap(p, size) };
    }
    false
}

/// Maps `size` inaccessible bytes at the first free aligned spot of `pl` after the range cursor.
fn place(t: &mut Table, size: usize, pl: Placement) -> Option<usize> {
    let align = pl.align.max(GRANULARITY);
    let step = align;
    let mut at = align_up(
        t.cursors.get(&pl.lo).copied().unwrap_or(0).max(pl.lo),
        align,
    );
    while at.checked_add(size).is_some_and(|e| e - 1 <= pl.hi) {
        if mmap_fixed_reserve(at, size, libc::MAP_FIXED_NOREPLACE) {
            t.cursors.insert(pl.lo, align_up(at + size, GRANULARITY));
            return Some(at);
        }
        at = align_up(at + step, align);
    }
    None
}

/// The allocation containing `addr`: its base.
fn find(t: &Table, addr: usize) -> Option<usize> {
    let (&base, r) = t.regions.range(..=addr).next_back()?;
    (addr < base + r.size).then_some(base)
}

/// Allocation core shared by `VirtualAlloc` and `XMemVirtualAlloc`. `kind` holds `MEM_RESERVE`
/// and/or `MEM_COMMIT` (`MEM_TOP_DOWN` is ignored); `placement` steers an allocation without an
/// address. Returns the address, or the Windows error code.
pub fn alloc(
    base: usize,
    size: usize,
    kind: u32,
    protect: u32,
    placement: Option<Placement>,
) -> Result<usize, u32> {
    let kind = kind & !MEM_TOP_DOWN;
    if kind & !(MEM_COMMIT | MEM_RESERVE) != 0 || kind == 0 || size == 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if size > MAX_ADDRESS || base > MAX_ADDRESS || base.checked_add(size).is_none() {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let protect = if protect == 0 && kind & MEM_COMMIT == 0 {
        PAGE_NOACCESS
    } else {
        protect
    };
    if !valid_protect(protect) {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let mut t = table();
    if base != 0 && kind & MEM_RESERVE == 0 {
        // Commit inside an existing reservation.
        let start = base & !(PAGE - 1);
        let end = align_up(base + size, PAGE);
        t = reprotectable(t, start, end, protect);
        let r = find(&t, start).ok_or(ERROR_INVALID_ADDRESS)?;
        let region = t.regions.get_mut(&r).unwrap();
        if end > r + region.size {
            return Err(ERROR_INVALID_ADDRESS);
        }
        // SAFETY: the range lies in a mapping the table owns.
        if unsafe { libc::mprotect(start as *mut c_void, end - start, host_prot(protect)) } != 0 {
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }
        region.set((start - r) / PAGE, (end - r) / PAGE, protect as u16);
        return Ok(start);
    }
    let (at, len) = if base != 0 {
        let at = base & !(GRANULARITY - 1);
        (at, align_up(base + size, PAGE) - at)
    } else {
        let len = align_up(size, PAGE);
        let at = place(&mut t, len, placement.unwrap_or(DEFAULT_PLACEMENT))
            .ok_or(ERROR_NOT_ENOUGH_MEMORY)?;
        (at, len)
    };
    if base != 0 {
        let overlaps = t
            .regions
            .range(..at + len)
            .next_back()
            .is_some_and(|(&b, r)| b + r.size > at);
        if overlaps || !mmap_fixed_reserve(at, len, libc::MAP_FIXED_NOREPLACE) {
            return Err(ERROR_INVALID_ADDRESS);
        }
    }
    let mut state = 0;
    if kind & MEM_COMMIT != 0 {
        // SAFETY: the mapping was just made.
        if unsafe { libc::mprotect(at as *mut c_void, len, host_prot(protect)) } != 0 {
            unsafe { libc::munmap(at as *mut c_void, len) };
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }
        state = protect as u16;
    }
    t.regions.insert(at, Region::new(len, protect, state));
    forget_stacks_in(
        &mut STACKS.lock().unwrap_or_else(|e| e.into_inner()),
        at,
        at + len,
    );
    Ok(at)
}

/// `MEM_RESERVE | MEM_REPLACE_PLACEHOLDER`: turns the placeholder `base..base+size` (an
/// allocation of exactly that size, all pages reserved) into an ordinary reservation.
pub fn replace_placeholder(base: usize, size: usize, protect: u32) -> Result<usize, u32> {
    let mut t = table();
    let r = t.regions.get_mut(&base).ok_or(ERROR_INVALID_ADDRESS)?;
    if r.size != align_up(size, PAGE) || r.pages.iter().any(|&p| p != 0) {
        return Err(ERROR_INVALID_ADDRESS);
    }
    r.alloc_protect = if valid_protect(protect) {
        protect
    } else {
        PAGE_NOACCESS
    };
    drop(t);
    note_change(base, size);
    Ok(base)
}

/// Records that `addr..addr+len` (inside one allocation) now holds memory mapped over it by the
/// caller (`protect` pages, as `MEM_COMMIT` would), so `VirtualQuery` reports it committed.
pub fn mark_mapped(addr: usize, len: usize, protect: u32) -> Result<(), u32> {
    let mut t = table();
    let b = find(&t, addr).ok_or(ERROR_INVALID_ADDRESS)?;
    let region = t.regions.get_mut(&b).unwrap();
    let end = addr + len;
    if !addr.is_multiple_of(PAGE) || !len.is_multiple_of(PAGE) || end > b + region.size {
        return Err(ERROR_INVALID_ADDRESS);
    }
    region.set((addr - b) / PAGE, (end - b) / PAGE, protect as u16);
    drop(t);
    note_change(addr, len);
    Ok(())
}

/// `MEM_RELEASE`: unmaps the allocation that starts exactly at `base`.
pub fn release(base: usize) -> Result<(), u32> {
    let mut t = table();
    loop {
        let size = t.regions.get(&base).ok_or(ERROR_INVALID_ADDRESS)?.size;
        t = unpinned(t, base, base + size);
        if t.regions.get(&base).is_some_and(|r| r.size == size) {
            break;
        }
    }
    let r = t.regions.remove(&base).ok_or(ERROR_INVALID_ADDRESS)?;
    // SAFETY: the whole mapping `alloc` made.
    unsafe { libc::munmap(base as *mut c_void, r.size) };
    drop(t);
    crate::file_mapping::forget_view(base);
    note_change(base, r.size);
    Ok(())
}

/// `VirtualFree` core.
pub fn free(addr: usize, size: usize, kind: u32) -> Result<(), u32> {
    match kind {
        MEM_RELEASE => {
            if size != 0 {
                return Err(ERROR_INVALID_PARAMETER);
            }
            release(addr)
        }
        _ if kind == MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER && size != 0 => placeholder(addr, size),
        MEM_DECOMMIT => {
            let mut t = table();
            if size != 0 {
                let end = addr.checked_add(size).ok_or(ERROR_INVALID_PARAMETER)?;
                t = unpinned(t, addr & !(PAGE - 1), align_up(end, PAGE));
            } else if let Some(r) = t.regions.get(&addr) {
                let end = addr + r.size;
                t = unpinned(t, addr, end);
            }
            let b = find(&t, addr).ok_or(ERROR_INVALID_ADDRESS)?;
            let (start, end) = if size == 0 {
                if addr != b {
                    return Err(ERROR_INVALID_PARAMETER);
                }
                (b, b + t.regions[&b].size)
            } else {
                let end = addr.checked_add(size).ok_or(ERROR_INVALID_PARAMETER)?;
                (addr & !(PAGE - 1), align_up(end, PAGE))
            };
            let region = t.regions.get_mut(&b).unwrap();
            if end > b + region.size {
                return Err(ERROR_INVALID_ADDRESS);
            }
            if !mmap_fixed_reserve(start, end - start, libc::MAP_FIXED) {
                return Err(ERROR_NOT_ENOUGH_MEMORY);
            }
            region.set((start - b) / PAGE, (end - b) / PAGE, 0);
            drop(t);
            note_change(start, end - start);
            Ok(())
        }
        _ => Err(ERROR_INVALID_PARAMETER),
    }
}

/// `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER`: the range becomes an allocation of its own (a
/// placeholder: reserved pages, released later by its base) and the rest of the allocation it
/// was in is split around it.
fn placeholder(addr: usize, size: usize) -> Result<(), u32> {
    let end = addr.checked_add(size).ok_or(ERROR_INVALID_PARAMETER)?;
    let mut t = unpinned(table(), addr, end);
    let b = find(&t, addr).ok_or(ERROR_INVALID_ADDRESS)?;
    if !addr.is_multiple_of(PAGE) || !end.is_multiple_of(PAGE) {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if end > b + t.regions[&b].size {
        return Err(ERROR_INVALID_ADDRESS);
    }
    if !mmap_fixed_reserve(addr, size, libc::MAP_FIXED) {
        return Err(ERROR_NOT_ENOUGH_MEMORY);
    }
    let Region {
        mut pages,
        alloc_protect,
        ..
    } = t.regions.remove(&b).unwrap();
    let tail = pages.split_off((end - b) / PAGE);
    pages.truncate((addr - b) / PAGE);
    if !pages.is_empty() {
        t.regions
            .insert(b, Region::from_pages(alloc_protect, pages));
    }
    t.regions.insert(addr, Region::new(size, alloc_protect, 0));
    if !tail.is_empty() {
        t.regions
            .insert(end, Region::from_pages(alloc_protect, tail));
    }
    drop(t);
    note_change(addr, size);
    Ok(())
}

/// The run of committed, accessible pages of an allocation of the table around `addr`:
/// `start..end` (page aligned). None when `addr` is not in an allocation of the table or its
/// page is reserved or `PAGE_NOACCESS`. What the GPU backend imports.
pub fn committed_run(addr: usize) -> Option<(usize, usize)> {
    let t = table();
    let b = find(&t, addr & !(PAGE - 1))?;
    let (first, last) = t.regions[&b].run_of((addr - b) / PAGE)?;
    Some((b + first * PAGE, b + last * PAGE))
}

/// [`committed_run`] around `addr`, carried on into the allocations that follow it in the
/// address space while it ends before `upto` and the next one starts committed right there:
/// the console's address space is flat, and a title may declare one GPU view over memory it
/// allocated in several pieces.
pub fn committed_span(addr: usize, upto: usize) -> Option<(usize, usize)> {
    let (start, mut end) = committed_run(addr)?;
    while end < upto {
        match committed_run(end) {
            Some((s, e)) if s == end => end = e,
            _ => break,
        }
    }
    Some((start, end))
}

/// Whether every page of `addr..addr + size` is committed and accessible, in one allocation of
/// the table.
pub fn is_committed(addr: usize, size: usize) -> bool {
    let Some(end) = addr.checked_add(size) else {
        return false;
    };
    committed_in(&table(), addr, end)
}

/// Whether the page at `addr` is no committed memory: outside every allocation, or reserved
/// only (decommitted or released). A `PAGE_NOACCESS` page is still committed.
pub fn is_decommitted(addr: usize) -> bool {
    let t = table();
    find(&t, addr & !(PAGE - 1)).is_none_or(|b| {
        t.regions[&b]
            .pages
            .get((addr - b) / PAGE)
            .is_none_or(|&p| p == 0)
    })
}

fn committed_in(t: &Table, addr: usize, end: usize) -> bool {
    let Some(b) = find(t, addr & !(PAGE - 1)) else {
        return false;
    };
    let r = &t.regions[&b];
    let (first, last) = ((addr - b) / PAGE, (end - b).div_ceil(PAGE));
    last <= r.pages.len() && (first == last || r.run_of(first).is_some_and(|(_, e)| last <= e))
}

/// The protection the allocation of the table holding `addr` was made with. Unlike [`query`]
/// it reads no page state, so its cost does not follow the size of the allocation.
pub fn allocation_protect(addr: usize) -> Option<u32> {
    let t = table();
    find(&t, addr & !(PAGE - 1)).map(|b| t.regions[&b].alloc_protect)
}

/// One host mapping from `/proc/self/maps`: start, end, readable, writable, executable.
fn host_mapping(addr: usize) -> Option<(usize, usize, bool, bool, bool)> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    maps.lines().find_map(|l| {
        let mut f = l.split_whitespace();
        let (s, e) = f.next()?.split_once('-')?;
        let (s, e) = (
            usize::from_str_radix(s, 16).ok()?,
            usize::from_str_radix(e, 16).ok()?,
        );
        let p = f.next()?.as_bytes();
        (s <= addr && addr < e).then(|| (s, e, p[0] == b'r', p[1] == b'w', p[2] == b'x'))
    })
}

/// The start of the next host mapping above `addr`, if any.
fn next_host_mapping(addr: usize) -> Option<usize> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    maps.lines()
        .filter_map(|l| usize::from_str_radix(l.split('-').next()?, 16).ok())
        .filter(|&s| s > addr)
        .min()
}

/// `VirtualProtect` core: the previous protection of the first page.
pub fn protect(addr: usize, size: usize, new: u32) -> Result<u32, u32> {
    if size == 0 || !valid_protect(new) {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let start = addr & !(PAGE - 1);
    let end = addr
        .checked_add(size)
        .map(|e| align_up(e, PAGE))
        .ok_or(ERROR_INVALID_PARAMETER)?;
    let mut t = reprotectable(table(), start, end, new);
    if let Some(b) = find(&t, start) {
        let region = t.regions.get_mut(&b).unwrap();
        if end > b + region.size {
            return Err(ERROR_INVALID_ADDRESS);
        }
        let (first, last) = ((start - b) / PAGE, (end - b) / PAGE);
        if region.pages[first..last].contains(&0) {
            return Err(ERROR_INVALID_ADDRESS);
        }
        // SAFETY: the range lies in a mapping the table owns.
        if unsafe { libc::mprotect(start as *mut c_void, end - start, host_prot(new)) } != 0 {
            return Err(ERROR_INVALID_ADDRESS);
        }
        let old = region.pages[first] as u32;
        region.set(first, last, new as u16);
        return Ok(old);
    }
    let (_, e, r, w, x) = host_mapping(start).ok_or(ERROR_INVALID_ADDRESS)?;
    if end > e {
        return Err(ERROR_INVALID_ADDRESS);
    }
    // SAFETY: a mapping of this process; the caller asked for the change.
    if unsafe { libc::mprotect(start as *mut c_void, end - start, host_prot(new)) } != 0 {
        return Err(ERROR_INVALID_ADDRESS);
    }
    Ok(win_prot(r, w, x))
}

/// What `VirtualQuery` reports about an address (the fields of `MEMORY_BASIC_INFORMATION`).
#[derive(Debug, PartialEq, Eq)]
pub struct Info {
    pub base: usize,
    pub allocation_base: usize,
    pub allocation_protect: u32,
    pub size: usize,
    pub state: u32,
    pub protect: u32,
    pub kind: u32,
}

/// Guest thread stacks (`lo..hi`, keyed by `lo`) with the id of their thread, which
/// `VirtualQuery` reports as Windows lays a stack out rather than as the one big host mapping
/// they are.
static STACKS: Mutex<BTreeMap<usize, (usize, u32)>> = Mutex::new(BTreeMap::new());

/// Records the calling thread's stack so `VirtualQuery` can describe it; see [`stack_info`].
pub fn register_stack(lo: usize, hi: usize) {
    // SAFETY: gettid has no preconditions.
    let tid = unsafe { libc::syscall(libc::SYS_gettid) } as u32;
    let mut stacks = STACKS.lock().unwrap_or_else(|e| e.into_inner());
    forget_stacks_in(&mut stacks, lo, hi);
    stacks.insert(lo, (hi, tid));
}

/// Drops the stacks overlapping `lo..hi`: their memory was reused (a thread that ended without
/// unregistering, its mapping since given to a new stack or an allocation), and `VirtualQuery`
/// must not describe the new owner as a stack.
fn forget_stacks_in(stacks: &mut BTreeMap<usize, (usize, u32)>, lo: usize, hi: usize) {
    let stale: Vec<usize> = stacks
        .range(..hi)
        .filter(|&(_, &(end, _))| end > lo)
        .map(|(&s, _)| s)
        .collect();
    for s in stale {
        stacks.remove(&s);
    }
}

/// Forgets the stack that starts at `lo` (the thread is gone).
pub fn unregister_stack(lo: usize) {
    STACKS.lock().unwrap_or_else(|e| e.into_inner()).remove(&lo);
}

/// The lowest page of `lo..hi` that is resident (the thread has touched it and it is in memory);
/// the top page when none is, `None` when the kernel cannot tell. No allocation: a collector
/// calls this with the world stopped.
fn lowest_touched(lo: usize, hi: usize) -> Option<usize> {
    const CHUNK: usize = 4096;
    let mut v = [0u8; CHUNK];
    let mut at = lo;
    while at < hi {
        let len = (hi - at).min(CHUNK * PAGE);
        // SAFETY: `at..at + len` is inside the stack mapping of a live thread and `v` holds one
        // byte per page.
        if unsafe { libc::mincore(at as *mut c_void, len, v.as_mut_ptr()) } != 0 {
            return None;
        }
        if let Some(i) = v[..len / PAGE].iter().position(|&b| b & 1 != 0) {
            return Some(at + i * PAGE);
        }
        at += len;
    }
    Some(hi - PAGE)
}

/// The stack pointer of the thread that owns the stack `lo..hi`: the caller's own when the
/// stack is its own, the one saved at the stop of a thread `SuspendThread` stopped, else unknown.
fn stack_rsp(lo: usize, hi: usize, tid: u32) -> Option<usize> {
    let here = 0u8;
    let here = std::ptr::addr_of!(here) as usize;
    if (lo..hi).contains(&here) {
        return Some(here);
    }
    crate::handles::parked_rsp(tid)
}

/// A stack as Windows reports it: the pages the thread has touched are committed read-write, the
/// page below them is its `PAGE_GUARD` page and everything under that is reserved. (A Boehm
/// collector finds the bottom of a stack by walking pages down while they stay read-write, so a
/// 64 MiB stack shown as one committed block costs it 16384 queries per thread per collection.)
///
/// The committed part reaches down to the stack pointer when it is known, whatever the residency
/// says: pages that were swapped out or compressed are not resident but may hold live frames.
fn stack_info(lo: usize, hi: usize, page: usize, rsp: Option<usize>) -> Info {
    // The red zone below the stack pointer is live too.
    let sp_page = rsp.map(|r| (r.saturating_sub(128) & !(PAGE - 1)).clamp(lo, hi - PAGE));
    let top = match (lowest_touched(lo, hi), sp_page) {
        (Some(t), Some(s)) => t.min(s),
        (Some(t), None) => t,
        (None, Some(s)) => s,
        // Unknown residency and stack pointer: all of it is committed.
        (None, None) => lo,
    };
    let guard = top.saturating_sub(PAGE).max(lo);
    let (end, state, protect) = if page >= top {
        (hi, MEM_COMMIT, 0x04)
    } else if page >= guard {
        (top, MEM_COMMIT, 0x04 | PAGE_GUARD)
    } else {
        (guard, MEM_RESERVE, 0)
    };
    Info {
        base: page,
        allocation_base: lo,
        allocation_protect: 0x04,
        size: end - page,
        state,
        protect,
        kind: MEM_PRIVATE,
    }
}

pub fn query(addr: usize) -> Result<Info, u32> {
    if addr > MAX_ADDRESS {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let page = addr & !(PAGE - 1);
    let stack = STACKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range(..=page)
        .next_back()
        .map(|(&lo, &(hi, tid))| (lo, hi, tid));
    if let Some((lo, hi, tid)) = stack.filter(|&(_, hi, _)| page < hi) {
        return Ok(stack_info(lo, hi, page, stack_rsp(lo, hi, tid)));
    }
    let t = table();
    if let Some(b) = find(&t, page) {
        let r = &t.regions[&b];
        let i = (page - b) / PAGE;
        let first = r.pages[i];
        let run = r.pages[i..].iter().take_while(|&&p| p == first).count();
        return Ok(Info {
            base: page,
            allocation_base: b,
            allocation_protect: r.alloc_protect,
            size: run * PAGE,
            state: if first == 0 { MEM_RESERVE } else { MEM_COMMIT },
            protect: first as u32,
            kind: if crate::file_mapping::is_view(b) {
                MEM_MAPPED
            } else {
                MEM_PRIVATE
            },
        });
    }
    // Free as far as the next allocation of the table or mapping of the host.
    let next_table = t.regions.range(page..).next().map(|(&b, _)| b);
    let next_host = next_host_mapping(page);
    drop(t);
    if let Some((s, e, r, w, x)) = host_mapping(page) {
        return Ok(Info {
            base: page,
            allocation_base: s,
            allocation_protect: win_prot(r, w, x),
            size: e - page,
            state: MEM_COMMIT,
            protect: win_prot(r, w, x),
            kind: MEM_PRIVATE,
        });
    }
    let end = [next_table, next_host, Some(MAX_ADDRESS + 1)]
        .into_iter()
        .flatten()
        .min()
        .unwrap();
    Ok(Info {
        base: page,
        allocation_base: 0,
        allocation_protect: 0,
        size: end - page,
        state: MEM_FREE,
        protect: PAGE_NOACCESS,
        kind: 0,
    })
}

fn current(process: usize) -> bool {
    if process == CURRENT_PROCESS {
        true
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        false
    }
}

fn fail(e: u32) -> i32 {
    set_last_error(e);
    0
}

unsafe fn virtual_alloc(addr: usize, size: usize, kind: u32, protect: u32) -> *mut c_void {
    match alloc(addr, size, kind, protect, None) {
        Ok(a) => a as *mut c_void,
        Err(e) => {
            set_last_error(e);
            std::ptr::null_mut()
        }
    }
}

unsafe fn virtual_free(addr: usize, size: usize, kind: u32) -> i32 {
    match free(addr, size, kind) {
        Ok(()) => 1,
        Err(e) => fail(e),
    }
}

unsafe fn virtual_protect(addr: usize, size: usize, new: u32, old: *mut u32) -> i32 {
    if old.is_null() {
        return fail(ERROR_NOACCESS);
    }
    match protect(addr, size, new) {
        Ok(o) => {
            old.write_unaligned(o);
            1
        }
        Err(e) => fail(e),
    }
}

unsafe fn virtual_query(addr: usize, out: *mut u8, length: usize) -> usize {
    if length < MBI_SIZE {
        set_last_error(ERROR_BAD_LENGTH);
        return 0;
    }
    match query(addr) {
        Ok(i) => {
            let mut b = [0u8; MBI_SIZE];
            b[0..8].copy_from_slice(&i.base.to_le_bytes());
            b[8..16].copy_from_slice(&i.allocation_base.to_le_bytes());
            b[16..20].copy_from_slice(&i.allocation_protect.to_le_bytes());
            b[24..32].copy_from_slice(&i.size.to_le_bytes());
            b[32..36].copy_from_slice(&i.state.to_le_bytes());
            b[36..40].copy_from_slice(&i.protect.to_le_bytes());
            b[40..44].copy_from_slice(&i.kind.to_le_bytes());
            std::ptr::copy_nonoverlapping(b.as_ptr(), out, MBI_SIZE);
            MBI_SIZE
        }
        Err(e) => {
            set_last_error(e);
            0
        }
    }
}

crate::win32! {
    module "api-ms-win-core-memory" => "kernel32";
    Native fn VirtualAlloc(addr: usize, size: usize, kind: u32, protect: u32) -> *mut c_void {
        virtual_alloc(addr, size, kind, protect)
    }
    Native fn VirtualAllocEx(process: usize, addr: usize, size: usize, kind: u32, protect: u32) -> *mut c_void {
        if !current(process) {
            return std::ptr::null_mut();
        }
        virtual_alloc(addr, size, kind, protect)
    }
    Native fn VirtualFree(addr: usize, size: usize, kind: u32) -> i32 {
        virtual_free(addr, size, kind)
    }
    Native fn VirtualFreeEx(process: usize, addr: usize, size: usize, kind: u32) -> i32 {
        if !current(process) {
            return 0;
        }
        virtual_free(addr, size, kind)
    }
    Native fn VirtualProtect(addr: usize, size: usize, new: u32, old: *mut u32) -> i32 {
        virtual_protect(addr, size, new, old)
    }
    Native fn VirtualProtectEx(process: usize, addr: usize, size: usize, new: u32, old: *mut u32) -> i32 {
        if !current(process) {
            return 0;
        }
        virtual_protect(addr, size, new, old)
    }
    Native fn VirtualQuery(addr: usize, out: *mut u8, length: usize) -> usize {
        virtual_query(addr, out, length)
    }
    Native fn VirtualQueryEx(process: usize, addr: usize, out: *mut u8, length: usize) -> usize {
        if !current(process) {
            return 0;
        }
        virtual_query(addr, out, length)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_ms_win_core_errorhandling::GetLastError;

    const RW: u32 = 0x04;
    const RO: u32 = 0x02;

    fn err() -> u32 {
        unsafe { GetLastError() }
    }

    #[test]
    fn registered_stack_reads_committed_guard_reserved() {
        const SIZE: usize = 1 << 20;
        // SAFETY: a private anonymous mapping, unmapped below.
        let lo = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        } as usize;
        let hi = lo + SIZE;
        register_stack(lo, hi);
        // Touch the top 3 pages only.
        for p in 1..=3 {
            unsafe { ((hi - p * PAGE) as *mut u8).write_volatile(1) };
        }
        let top = query(hi - 1).unwrap();
        assert_eq!(
            (top.state, top.protect, top.allocation_base),
            (MEM_COMMIT, RW, lo)
        );
        assert_eq!(top.size, PAGE);
        let touched = query(hi - 3 * PAGE).unwrap();
        assert_eq!(
            (touched.state, touched.protect, touched.size),
            (MEM_COMMIT, RW, 3 * PAGE)
        );
        let guard = query(hi - 4 * PAGE).unwrap();
        assert_eq!(
            (guard.state, guard.protect, guard.size),
            (MEM_COMMIT, RW | PAGE_GUARD, PAGE)
        );
        let below = query(lo + 5 * PAGE).unwrap();
        assert_eq!((below.state, below.protect), (MEM_RESERVE, 0));
        assert_eq!(below.size, SIZE - 5 * PAGE - 4 * PAGE);
        // A walk down page by page, as a collector does, stops at the guard page.
        let (mut p, mut steps) = (hi, 0);
        loop {
            let i = query(p - 1).unwrap();
            steps += 1;
            if i.protect & PAGE_GUARD != 0 {
                break;
            }
            p = i.base;
        }
        assert_eq!(steps, 4);
        unregister_stack(lo);
        unsafe { libc::munmap(lo as *mut c_void, SIZE) };
    }

    #[test]
    fn an_allocation_over_a_stale_stack_is_not_a_stack() {
        const SIZE: usize = 1 << 20;
        // Another test's thread may map the freed range first: try again elsewhere.
        let (lo, p) = (0..100)
            .find_map(|_| {
                // SAFETY: a private anonymous mapping, unmapped below.
                let m = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        SIZE,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                        -1,
                        0,
                    )
                } as usize;
                let lo = align_up(m, GRANULARITY);
                // A thread that ended without unregistering its stack, whose memory is then
                // reused.
                register_stack(lo, lo + 4 * GRANULARITY);
                unsafe { libc::munmap(m as *mut c_void, SIZE) };
                let p = unsafe { VirtualAlloc(lo, GRANULARITY, MEM_RESERVE | MEM_COMMIT, RW) };
                if p.is_null() {
                    unregister_stack(lo);
                }
                (!p.is_null()).then_some((lo, p as usize))
            })
            .expect("the freed range was taken every time");
        assert_eq!(p, lo);
        let i = query(lo).unwrap();
        assert_eq!((i.state, i.protect, i.size), (MEM_COMMIT, RW, GRANULARITY));
        assert!(!STACKS.lock().unwrap().contains_key(&lo));
        assert_eq!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 1);
    }

    #[test]
    #[cfg_attr(
        nativ64_tsan,
        ignore = "mincore on an unmapped address is intercepted by TSan and no longer fails"
    )]
    fn a_stack_is_committed_down_to_its_stack_pointer() {
        const SIZE: usize = 1 << 20;
        // SAFETY: a private anonymous mapping, unmapped below.
        let lo = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        } as usize;
        let hi = lo + SIZE;
        // Only the top page is resident (the others were swapped out, say) but the thread's
        // stack pointer is 10 pages down: those pages hold live frames.
        unsafe { ((hi - 1) as *mut u8).write_volatile(1) };
        let sp = hi - 10 * PAGE - 40;
        let at = |p| stack_info(lo, hi, p, Some(sp));
        assert_eq!(at(hi - 11 * PAGE).size, 11 * PAGE);
        assert_eq!(at(hi - 11 * PAGE).protect, RW);
        assert_eq!(at(hi - 12 * PAGE).protect, RW | PAGE_GUARD);
        // Never above the real stack pointer: a resident page deeper than it still counts.
        assert_eq!(stack_info(lo, hi, hi - PAGE, Some(hi - 8)).size, PAGE);
        // Residency unknown (the kernel refuses): down to the stack pointer, or all of it.
        let unmapped = 1usize << 46;
        assert_eq!(lowest_touched(unmapped, unmapped + 4 * PAGE), None);
        assert_eq!(
            stack_info(unmapped, unmapped + 4 * PAGE, unmapped, None).protect,
            RW
        );
        unsafe { libc::munmap(lo as *mut c_void, SIZE) };
    }

    fn mbi(addr: usize) -> [u8; MBI_SIZE] {
        let mut b = [0u8; MBI_SIZE];
        assert_eq!(
            unsafe { VirtualQuery(addr, b.as_mut_ptr(), MBI_SIZE) },
            MBI_SIZE
        );
        b
    }

    fn u32_at(b: &[u8], o: usize) -> u32 {
        u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
    }

    fn usize_at(b: &[u8], o: usize) -> usize {
        usize::from_le_bytes(b[o..o + 8].try_into().unwrap())
    }

    #[test]
    fn reserve_commit_decommit_release() {
        unsafe {
            let p = VirtualAlloc(0, 0x10000, MEM_RESERVE, RW) as usize;
            assert_ne!(p, 0);
            assert_eq!(p % GRANULARITY, 0);
            let b = mbi(p);
            assert_eq!(usize_at(&b, 8), p);
            assert_eq!(usize_at(&b, 24), 0x10000);
            assert_eq!(u32_at(&b, 32), MEM_RESERVE);
            assert_eq!(u32_at(&b, 36), 0);
            assert_eq!(u32_at(&b, 40), MEM_PRIVATE);
            assert_eq!(VirtualAlloc(p, 0x1000, MEM_COMMIT, RW) as usize, p);
            (p as *mut u8).write(9);
            let b = mbi(p);
            assert_eq!(
                (usize_at(&b, 24), u32_at(&b, 32), u32_at(&b, 36)),
                (0x1000, MEM_COMMIT, RW)
            );
            let b = mbi(p + 0x1000);
            assert_eq!((usize_at(&b, 24), u32_at(&b, 32)), (0xf000, MEM_RESERVE));
            // decommit forgets the contents
            assert_eq!(VirtualFree(p, 0x1000, MEM_DECOMMIT), 1);
            assert_eq!(u32_at(&mbi(p), 32), MEM_RESERVE);
            assert_eq!(VirtualAlloc(p, 0x1000, MEM_COMMIT, RW) as usize, p);
            assert_eq!((p as *const u8).read(), 0);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
            assert_eq!(u32_at(&mbi(p), 32), MEM_FREE);
        }
    }

    #[test]
    fn a_pinned_range_is_freed_or_hidden_only_once_unpinned() {
        use std::sync::mpsc;
        use std::time::Duration;
        let p = alloc(0, 0x10000, MEM_RESERVE | MEM_COMMIT, RW, None).unwrap();
        assert!(pin_committed(p + 0xf800, 0x1000).is_none());
        // a decommit, a protection without read and a release each wait for the reader
        let changes: [fn(usize) -> bool; 3] = [
            |p| free(p, 0x1000, MEM_DECOMMIT).is_ok(),
            |p| protect(p + 0x1000, 0x1000, PAGE_NOACCESS).is_ok(),
            |p| release(p).is_ok(),
        ];
        for change in changes {
            let p = alloc(0, 0x10000, MEM_RESERVE | MEM_COMMIT, RW, None).unwrap();
            let pin = pin_committed(p + 0x800, 0x1000).unwrap();
            let (tx, rx) = mpsc::channel();
            let t = std::thread::spawn(move || tx.send(change(p)).unwrap());
            assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
            // SAFETY: pinned, so still committed and readable.
            assert_eq!(unsafe { ((p + 0x1700) as *const u8).read_volatile() }, 0);
            drop(pin);
            assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap());
            t.join().unwrap();
        }
        // other ranges are not held up
        let q = alloc(0, 0x10000, MEM_RESERVE | MEM_COMMIT, RW, None).unwrap();
        let _pin = pin_committed(q, 0x1000).unwrap();
        assert!(protect(q + 0x1000, 0x1000, RO).is_ok());
        assert!(free(q + 0x2000, 0x1000, MEM_DECOMMIT).is_ok());
        assert!(pin_committed(q + 0x2000, 1).is_none());
    }

    #[test]
    fn copy_pins_check_every_page_and_the_access_asked_for() {
        use std::sync::mpsc;
        use std::time::Duration;
        let a = alloc(0, 0x20000, MEM_RESERVE, RW, None).unwrap();
        alloc(a, 0x2000, MEM_COMMIT, RW, None).unwrap();
        assert!(pin_copy(a, 0x2000, true).is_some());
        assert!(pin_copy(a + 0x1000, 0x1001, false).is_none());
        alloc(a, 0x20000, MEM_COMMIT, RW, None).unwrap();
        assert!(pin_copy(a, 0x20000, false).is_some());
        protect(a + 0x1000, 0x1000, RO).unwrap();
        assert!(pin_copy(a, 0x2000, false).is_some());
        assert!(pin_copy(a, 0x2000, true).is_none());
        // memory of the host
        let mut own = vec![0u8; 0x3000];
        assert!(pin_copy(own.as_mut_ptr() as usize, own.len(), true).is_some());
        assert!(pin_copy(1, 8, false).is_none());
        release(a).unwrap();
        assert!(pin_copy(a, 0x1000, false).is_none());

        // taking write access away waits for a writer, not for a reader
        let changes: [fn(usize) -> bool; 2] = [
            |p| protect(p, 0x1000, RO).is_ok(),
            |p| alloc(p, 0x1000, MEM_COMMIT, RO, None).is_ok(),
        ];
        for change in changes {
            let p = alloc(0, 0x10000, MEM_RESERVE | MEM_COMMIT, RW, None).unwrap();
            let read = pin_copy(p, 0x1000, false).unwrap();
            assert!(change(p));
            protect(p, 0x1000, RW).unwrap();
            drop(read);
            let write = pin_copy(p, 0x1000, true).unwrap();
            let (tx, rx) = mpsc::channel();
            let t = std::thread::spawn(move || tx.send(change(p)).unwrap());
            assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
            // SAFETY: pinned for writing.
            unsafe { (p as *mut u8).write_volatile(1) };
            drop(write);
            assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap());
            t.join().unwrap();
            release(p).unwrap();
        }
    }

    #[test]
    fn alloc_errors() {
        unsafe {
            assert!(VirtualAlloc(0, 0, MEM_COMMIT, RW).is_null());
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert!(VirtualAlloc(0, 0x1000, 0, RW).is_null());
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert!(VirtualAlloc(0, 0x1000, MEM_COMMIT | 0x4, RW).is_null());
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert!(VirtualAlloc(0, 0x1000, MEM_COMMIT, 0).is_null());
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert!(VirtualAlloc(0, 0x1000, MEM_COMMIT, RW | RO).is_null());
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert!(VirtualAlloc(0, 0x1000, MEM_COMMIT, PAGE_GUARD).is_null());
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert!(VirtualAlloc(0, usize::MAX / 2, MEM_COMMIT, RW).is_null());
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            // commit outside any reservation
            assert!(VirtualAlloc(0x7000_0000_0000, 0x1000, MEM_COMMIT, RW).is_null());
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            // commit past the end of the reservation
            let p = VirtualAlloc(0, 0x10000, MEM_RESERVE, RW) as usize;
            assert!(VirtualAlloc(p + 0xf000, 0x2000, MEM_COMMIT, RW).is_null());
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            // reserving over an existing reservation
            assert!(VirtualAlloc(p, 0x1000, MEM_RESERVE, RW).is_null());
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            // reserve at an address: rounded down to the granularity
            // The spot comes from a throwaway reservation: a hard-coded one can sit inside
            // what a sanitizer reserves for itself (ThreadSanitizer's shadow), where it fails.
            let spot = VirtualAlloc(0, 0x2_0000, MEM_RESERVE, RW) as usize;
            assert_eq!(VirtualFree(spot, 0, MEM_RELEASE), 1);
            let q = VirtualAlloc(spot + 0x3000, 0x1000, MEM_RESERVE | MEM_COMMIT, RW) as usize;
            assert_eq!(q, spot);
            assert_eq!(VirtualFree(q, 0, MEM_RELEASE), 1);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
        }
    }

    #[test]
    fn free_errors() {
        unsafe {
            let p = VirtualAlloc(0, 0x10000, MEM_RESERVE | MEM_COMMIT, RW) as usize;
            assert_eq!(VirtualFree(p, 0x10000, 0), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert_eq!(VirtualFree(p, 0, MEM_FREE), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE | MEM_DECOMMIT), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert_eq!(VirtualFree(p, 1, MEM_RELEASE), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            // release needs the allocation base
            assert_eq!(VirtualFree(p + 0x1000, 0, MEM_RELEASE), 0);
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            // decommit with size 0 needs the base too
            assert_eq!(VirtualFree(p + 0x1000, 0, MEM_DECOMMIT), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert_eq!(VirtualFree(p + 0xf000, 0x2000, MEM_DECOMMIT), 0);
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            assert_eq!(VirtualFree(p, 0x10000, MEM_DECOMMIT), 1);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
            // double release, unknown address
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 0);
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            // wrong process
            assert_eq!(VirtualFreeEx(0, p, 0, MEM_RELEASE), 0);
            assert_eq!(err(), ERROR_INVALID_HANDLE);
        }
    }

    #[test]
    fn a_committed_span_crosses_adjacent_allocations_only() {
        let a = alloc(0, 0x50000, MEM_RESERVE, 0x04, None).unwrap();
        release(a).unwrap();
        alloc(a, 0x10000, MEM_RESERVE | MEM_COMMIT, 0x04, None).unwrap();
        alloc(a + 0x10000, 0x20000, MEM_RESERVE | MEM_COMMIT, 0x04, None).unwrap();
        alloc(a + 0x40000, 0x10000, MEM_RESERVE | MEM_COMMIT, 0x04, None).unwrap();
        assert_eq!(committed_run(a), Some((a, a + 0x10000)));
        // no further than asked
        assert_eq!(committed_span(a, a + 0x1000), Some((a, a + 0x10000)));
        assert_eq!(committed_span(a, a + 0x10001), Some((a, a + 0x30000)));
        // a hole ends it
        assert_eq!(committed_span(a, a + 0x50000), Some((a, a + 0x30000)));
        assert_eq!(committed_span(a + 0x30000, a + 0x50000), None);
        for at in [a, a + 0x10000, a + 0x40000] {
            release(at).unwrap();
        }
    }

    #[test]
    fn committed_runs_and_recorded_changes() {
        watch_gpu_changes();
        let a = alloc(0, 0x10000, MEM_RESERVE, 0x04, None).unwrap();
        assert_eq!(committed_run(a), None);
        alloc(a + 0x1000, 0x3000, MEM_COMMIT, 0x04, None).unwrap();
        assert_eq!(committed_run(a + 0x2000), Some((a + 0x1000, a + 0x4000)));
        assert_eq!(committed_run(a), None);
        assert_eq!(committed_run(a + 0x4000), None);
        assert!(is_committed(a + 0x1800, 0x2000));
        assert!(!is_committed(a + 0x1800, 0x2900));
        assert!(!is_committed(a, 0x1000));
        free(a + 0x2000, 0x1000, MEM_DECOMMIT).unwrap();
        assert_eq!(committed_run(a + 0x1000), Some((a + 0x1000, a + 0x2000)));
        let ch = take_gpu_changes();
        assert!(ch.contains(&(a + 0x2000, 0x1000)), "{ch:x?}");
        release(a).unwrap();
        assert!(take_gpu_changes().contains(&(a, 0x10000)));
    }

    /// The runs as a scan of the page states finds them.
    fn scanned_runs(pages: &[u16]) -> BTreeMap<usize, usize> {
        Region::from_pages(RW, pages.to_vec()).runs
    }

    #[test]
    fn runs_follow_every_change_of_page_states() {
        const N: usize = 9;
        let (rw, none) = (RW as u16, PAGE_NOACCESS as u16);
        let mut r = Region::new(N * PAGE, RW, 0);
        assert!(r.runs.is_empty());
        // every sub-range set to every kind of state, over the result of the previous ones
        for round in 0..4 {
            for first in 0..=N {
                for last in first..=N {
                    let state = [rw, 0, RO as u16, none][(first * 3 + last + round) % 4];
                    r.set(first, last, state);
                    assert_eq!(r.runs, scanned_runs(&r.pages), "{:?}", r.pages);
                    for i in 0..N {
                        let usable_run = r.run_of(i);
                        assert_eq!(usable_run.is_some(), usable(r.pages[i]));
                        if let Some((a, b)) = usable_run {
                            assert!(a <= i && i < b);
                            assert!(r.pages[a..b].iter().all(|&p| usable(p)));
                            assert!(a == 0 || !usable(r.pages[a - 1]));
                            assert!(b == N || !usable(r.pages[b]));
                        }
                    }
                }
            }
        }
        assert_eq!(
            scanned_runs(&[rw, rw, 0, none, RO as u16, 0, rw]),
            BTreeMap::from([(0, 2), (4, 5), (6, 7)])
        );
    }

    #[test]
    fn run_lookups_at_edges_after_splits_and_frees() {
        let a = alloc(0, 0x20000, MEM_RESERVE | MEM_COMMIT, RW, None).unwrap();
        let whole = Some((a, a + 0x20000));
        assert_eq!(committed_run(a), whole);
        assert_eq!(committed_run(a + 0x1ffff), whole);
        assert!(is_committed(a, 0x20000));
        assert!(!is_committed(a, 0x20001));
        assert_eq!(allocation_protect(a + 0x1ffff), Some(RW));
        // decommit in the middle: two runs, then one again
        free(a + 0x8000, 0x1000, MEM_DECOMMIT).unwrap();
        assert_eq!(committed_run(a + 0x7fff), Some((a, a + 0x8000)));
        assert_eq!(committed_run(a + 0x8000), None);
        assert_eq!(committed_run(a + 0x9000), Some((a + 0x9000, a + 0x20000)));
        assert!(!is_committed(a + 0x7000, 0x3000));
        alloc(a + 0x8000, 0x1000, MEM_COMMIT, RO, None).unwrap();
        assert_eq!(committed_run(a + 0x8000), whole);
        // PAGE_NOACCESS ends a run
        protect(a + 0x10000, 0x1000, PAGE_NOACCESS).unwrap();
        assert_eq!(committed_run(a + 0xffff), Some((a, a + 0x10000)));
        assert_eq!(committed_run(a + 0x10000), None);
        protect(a + 0x10000, 0x1000, RW).unwrap();
        assert_eq!(committed_run(a), whole);
        // a placeholder splits the allocation, and its neighbours keep their runs
        let hole = MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER;
        free(a + 0x10000, 0x8000, hole).unwrap();
        assert_eq!(committed_run(a), Some((a, a + 0x10000)));
        assert_eq!(committed_run(a + 0x10000), None);
        let tail = Some((a + 0x18000, a + 0x20000));
        assert_eq!(committed_run(a + 0x18000), tail);
        release(a).unwrap();
        assert_eq!(committed_run(a), None);
        assert_eq!(committed_run(a + 0x1ffff), tail);
        release(a + 0x10000).unwrap();
        release(a + 0x18000).unwrap();
        assert_eq!(committed_run(a + 0x18000), None);
        assert_eq!(allocation_protect(1), None);
    }

    #[test]
    fn protect_and_errors() {
        unsafe {
            let p = VirtualAlloc(0, 0x10000, MEM_RESERVE, RW) as usize;
            let mut old = 0u32;
            // not committed
            assert_eq!(VirtualProtect(p, 0x1000, RO, &mut old), 0);
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            assert_eq!(
                VirtualAlloc(p, 0x1000, MEM_COMMIT, PAGE_NOACCESS) as usize,
                p
            );
            assert_eq!(VirtualProtect(p, 0xfffc, RO, &mut old), 0);
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            assert_eq!(VirtualProtect(p, 0x1000, RO, &mut old), 1);
            assert_eq!(old, PAGE_NOACCESS);
            assert_eq!(VirtualProtect(p, 0x1000, RW, &mut old), 1);
            assert_eq!(old, RO);
            (p as *mut u8).write(1);
            assert_eq!(u32_at(&mbi(p), 36), RW);
            assert_eq!(VirtualProtect(p, 0x1000, RW, std::ptr::null_mut()), 0);
            assert_eq!(err(), ERROR_NOACCESS);
            assert_eq!(VirtualProtect(p, 0, RW, &mut old), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert_eq!(VirtualProtect(p, 0x1000, 0, &mut old), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert_eq!(VirtualProtect(0x10000, 0x1000, RW, &mut old), 0);
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            assert_eq!(VirtualProtectEx(5, p, 0x1000, RW, &mut old), 0);
            assert_eq!(err(), ERROR_INVALID_HANDLE);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
        }
    }

    #[test]
    fn query_errors_and_host_memory() {
        unsafe {
            let mut b = [0u8; MBI_SIZE];
            assert_eq!(VirtualQuery(0x1000, b.as_mut_ptr(), MBI_SIZE - 1), 0);
            assert_eq!(err(), ERROR_BAD_LENGTH);
            assert_eq!(VirtualQuery(usize::MAX, b.as_mut_ptr(), MBI_SIZE), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert_eq!(VirtualQueryEx(0, 0x1000, b.as_mut_ptr(), MBI_SIZE), 0);
            assert_eq!(err(), ERROR_INVALID_HANDLE);
            // page zero is free, with its extent
            let f = mbi(0);
            assert_eq!(u32_at(&f, 32), MEM_FREE);
            assert_eq!(u32_at(&f, 36), PAGE_NOACCESS);
            // a host mapping (this test's stack) reads as committed read-write
            let x = 5u8;
            let h = mbi(&x as *const u8 as usize);
            assert_eq!(u32_at(&h, 32), MEM_COMMIT);
            assert_eq!(u32_at(&h, 36), RW);
        }
    }

    #[test]
    fn placement_and_sharing_with_xmem_style_callers() {
        let pl = Placement {
            lo: 1 << 33,
            hi: (1 << 36) - 1,
            align: 2 << 20,
        };
        let p = alloc(0, 3 << 20, MEM_RESERVE | MEM_COMMIT, RW, Some(pl)).unwrap();
        assert!((1 << 33..1 << 36).contains(&p));
        assert_eq!(p % (2 << 20), 0);
        assert_eq!(query(p).unwrap().size, 3 << 20);
        // the generic API frees it
        assert_eq!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 1);
        assert!(release(p).is_err());
    }
}
