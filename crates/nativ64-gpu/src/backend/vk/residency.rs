//! Which registry views the draws of a submission can read (lazy residency, `textures.rs`).
//!
//! `scan` follows the state commands of each list as the replay will (`RootArgs`: the root
//! signature, its tables, the bound heaps) without recording anything, and at every draw reads
//! the descriptor slots the bound tables reach: a range of views (not samplers) of the signature gives
//! `count` slots from `handle + offset * 32`, an unbounded range or an "append" offset goes on
//! to the end of the heap holding the handle. A slot holding the registry tag names a view
//! index, which goes into the result. A shader with a resource heap row (it indexes the heap
//! with numbers it computes) can read any slot of the bound resource heaps: which one is not
//! known, so those heaps are listed apart (`Scan::whole`) and their textures only take the
//! room the others leave (`textures.rs`). The signature's "directly indexed" flag alone marks
//! nothing: title signatures set it for shaders that have no heap row.
//!
//! A dispatch is read as a draw, from the compute root signature's tables (`RootArgs::compute`);
//! the unordered access views of its ranges are marked like the others (chunk 10c).
//!
//! An `ExecuteIndirect` the replay runs (`indirect.rs`) is read as a draw or a dispatch by its
//! signature's kind.
//!
//! shortcuts: with no root signature set (nothing a title does) a table is read as 32-byte
//! slots from its handle to the end of its committed pages, at most `FALLBACK_SLOTS`; the slots
//! read in one submission stop at `SCAN_CAP`.

use super::log_once;
use super::pipeline::HeapReads;
use super::rootblock::RootArgs;
use crate::d3d12::command::Command;
use crate::d3d12::descriptor::{registry_index_at, DescriptorHeapData};
use crate::d3d12::rootobj::RootSignatureData;
use crate::d3d12::rootsig::{Binding, Range, RootSignature};
use crate::fx::{HashMap, HashSet};
use crate::xobj::XObject;
use nativ64::api_ms_win_core_memory as table;
use std::ffi::c_void;

/// Size of a view slot (`GetDescriptorHandleIncrementSize` of the view heaps).
const VIEW_SLOT: u64 = 32;
/// Descriptor range type of samplers.
const RANGE_SAMPLER: u32 = 3;
/// The most slots read in one submission.
const SCAN_CAP: u64 = 1 << 23;
/// The slots read for a shader array of views, whose length is not known.
const ARRAY_SLOTS: u64 = 256;
/// The most slots of a table read when the list set no root signature.
const FALLBACK_SLOTS: u64 = 4096;

/// A bound descriptor heap of views: `start..end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Heap {
    start: u64,
    end: u64,
}

#[cfg(test)]
impl Heap {
    /// A heap of `count` view slots at `start`.
    pub(super) fn new(start: u64, count: u64) -> Self {
        Heap {
            start,
            end: start + count * VIEW_SLOT,
        }
    }
}

#[derive(Default)]
pub(super) struct Scanner {
    /// Validated ranges, half open. Tables of different pipelines often overlap.
    ranges: Vec<(u64, u64)>,
    /// The (pipeline, signature, slot, handle) tables already read: pipelines differ in the
    /// slots their shaders read.
    seen: HashSet<(usize, usize, u32, u64)>,
    /// The heaps a shader of the submission can index anywhere.
    whole: Vec<Heap>,
    read: u64,
    capped: bool,
}

/// Registry indices are dense. A bit per index avoids a hash lookup for every
/// occurrence in a large table. Keep the list in first-seen order for extras,
/// and use a sparse fallback so a stray tag cannot allocate 512 MiB.
#[derive(Default)]
pub(super) struct Wanted {
    pub(super) indices: Vec<u32>,
    bits: Vec<u64>,
    high: HashSet<u32>,
}

impl Wanted {
    const LIMIT: u32 = 1 << 20;

    pub(super) fn clear(&mut self) {
        self.indices.clear();
        self.bits.fill(0);
        self.high.clear();
    }

    pub(super) fn contains(&self, &i: &u32) -> bool {
        if i >= Self::LIMIT {
            return self.high.contains(&i);
        }
        self.bits
            .get(i as usize / 64)
            .is_some_and(|b| b & (1 << (i % 64)) != 0)
    }

    pub(super) fn insert(&mut self, i: u32) {
        if i >= Self::LIMIT {
            if !self.high.insert(i) {
                return;
            }
        } else {
            let at = i as usize / 64;
            if at >= self.bits.len() {
                self.bits.resize(at + 1, 0);
            }
            let mask = 1 << (i % 64);
            if self.bits[at] & mask != 0 {
                return;
            }
            self.bits[at] |= mask;
        }
        self.indices.push(i);
    }
}

/// What the draws of a submission can read of the descriptor heaps.
pub(super) struct Scan {
    /// The registry indices the root tables reach.
    pub(super) wanted: Wanted,
    /// The heaps a shader can index anywhere (`heap_indices`).
    pub(super) whole: Vec<Heap>,
}

/// What the draws of `lists` can read.
pub(super) fn scan(
    lists: &[Vec<Command>],
    reads: &mut HashMap<u64, HeapReads>,
    wanted: Wanted,
) -> Scan {
    let mut s = Scanner::default();
    for list in lists {
        let mut args = RootArgs::default();
        let mut cargs = RootArgs::compute();
        let (mut signature, mut csignature) = (0usize, 0usize);
        let mut pipeline = 0usize;
        let mut heaps: Vec<Heap> = Vec::new();
        for c in list {
            match c {
                Command::Draw { .. }
                | Command::DrawIndexed { .. }
                | Command::DispatchMesh { .. }
                | Command::DispatchMeshX { .. } => {
                    let r = reads_of(pipeline, reads);
                    s.draw(&args, pipeline, signature, &heaps, &r)
                }
                Command::Dispatch { .. } => {
                    let r = reads_of(pipeline, reads);
                    s.draw(&cargs, pipeline, csignature, &heaps, &r)
                }
                Command::ExecuteIndirect { signature: sig, .. } => {
                    let r = reads_of(pipeline, reads);
                    match super::indirect::signature_kind(*sig) {
                        Some(super::indirect::Kind::Dispatch) => {
                            s.draw(&cargs, pipeline, csignature, &heaps, &r)
                        }
                        Some(_) => s.draw(&args, pipeline, signature, &heaps, &r),
                        None => {}
                    }
                }
                Command::SetPipeline { pipeline: p } => pipeline = *p,
                Command::ClearState { pipeline: p } => {
                    pipeline = *p;
                    args.apply(c);
                    cargs.apply(c);
                }
                Command::RootSignature {
                    compute,
                    signature: sig,
                } => {
                    if *compute {
                        csignature = *sig;
                    } else {
                        signature = *sig;
                    }
                    args.apply(c);
                    cargs.apply(c);
                }
                Command::Heaps(h) => {
                    heaps = heaps_of(h);
                    args.apply(c);
                    cargs.apply(c);
                }
                _ => {
                    args.apply(c);
                    cargs.apply(c);
                }
            }
        }
    }
    s.finish(wanted)
}

/// Check the descriptor bytes before reusing a whole-heap snapshot *within* a
/// staging loop. Only uploads to device images run between passes, never title
/// commands. Arm before reading slots so a concurrent CPU write dirties the next
/// look. Missing watches and lost history always force a full read.
pub(super) fn heaps_unchanged(heaps: &[Heap], cursors: &mut Vec<super::watch::Cursor>) -> bool {
    use super::watch;
    cursors.resize(heaps.len(), Default::default());
    let mut clean = true;
    for (h, cursor) in heaps.iter().zip(cursors) {
        let range = (h.start as usize, h.end as usize);
        let watched = watch::is_watched(range)
            || table::committed_run(range.0)
                .is_some_and(|run| run.1 >= range.1 && watch::watch(run));
        if !watched || watch::written(range, cursor) != Some(false) {
            clean = false;
        }
    }
    clean
}

/// The registry indices the slots of `heaps` hold, in slot order, once each.
pub(super) fn heap_indices(heaps: &[Heap]) -> Vec<u32> {
    let mut seen = Wanted::default();
    for h in heaps {
        for at in (h.start..h.end).step_by(VIEW_SLOT as usize) {
            // SAFETY: inside the heap.
            if let Some(index) = unsafe { registry_index_at(at) } {
                seen.insert(index);
            }
        }
    }
    seen.indices
}

/// What the pipeline object `ptr` reads, by its serial.
fn reads_of(ptr: usize, cache: &mut HashMap<u64, HeapReads>) -> HeapReads {
    if ptr == 0 {
        return HeapReads::default();
    }
    // SAFETY: a pipeline object the list recorded.
    let Some(pd) = (unsafe { super::draw::pipeline_data(ptr) }) else {
        return HeapReads::default();
    };
    cache
        .entry(pd.serial)
        .or_insert_with(|| super::pipeline::heap_reads(pd))
        .clone()
}

/// The view heaps among `heaps` (objects the list recorded).
pub(super) fn heaps_of(heaps: &[usize]) -> Vec<Heap> {
    let mut v = Vec::new();
    for &h in heaps {
        if h == 0 {
            continue;
        }
        // SAFETY: a heap object the list recorded; its data outlives the list.
        let d = unsafe { XObject::<DescriptorHeapData>::data(h as *mut c_void) };
        if d.desc.kind == 0 && d.start != 0 {
            v.push(Heap {
                start: d.start,
                end: d.start + d.size(),
            });
        }
    }
    v
}

impl Scanner {
    pub(super) fn draw(
        &mut self,
        args: &RootArgs,
        pipeline: usize,
        signature: usize,
        heaps: &[Heap],
        reads: &HeapReads,
    ) {
        let model = (signature != 0).then(|| {
            // SAFETY: a root signature object the list recorded; its model is never mutated.
            let d = unsafe { XObject::<RootSignatureData>::data(signature as *mut c_void) };
            &d.model
        });
        if reads.whole {
            for &h in heaps {
                if !self.whole.contains(&h) {
                    self.whole.push(h);
                }
            }
        }
        for (&slot, &handle) in &args.tables {
            if handle == 0 || !self.seen.insert((pipeline, signature, slot, handle)) {
                continue;
            }
            let heap = heaps.iter().find(|h| (h.start..h.end).contains(&handle));
            for &(_, at, array) in reads.views.iter().filter(|v| v.0 == slot) {
                let first = handle + u64::from(at) * VIEW_SLOT;
                let n = if array { ARRAY_SLOTS } else { 1 };
                self.slots(first, n, heap.copied());
            }
            match model {
                Some(m) => self.table(m, slot, handle, heap),
                None => self.fallback(handle, heap),
            }
        }
    }

    /// The slots of the shader resource ranges of root parameter `slot`.
    pub(super) fn table(&mut self, m: &RootSignature, slot: u32, handle: u64, heap: Option<&Heap>) {
        let Some(Binding::Table(ranges)) = m.parameters.get(slot as usize).map(|p| &p.binding)
        else {
            return;
        };
        let mut next = 0u32;
        for r @ Range { count, offset, .. } in ranges {
            let at = if *offset == u32::MAX { next } else { *offset };
            next = at.saturating_add(*count);
            if r.kind == RANGE_SAMPLER {
                continue;
            }
            let first = handle.saturating_add(u64::from(at) * VIEW_SLOT);
            let n = if *count == u32::MAX || *offset == u32::MAX && *count == 0 {
                match heap {
                    Some(h) => h.end.saturating_sub(first) / VIEW_SLOT,
                    None => FALLBACK_SLOTS,
                }
            } else {
                u64::from(*count)
            };
            self.slots(first, n, heap.copied());
        }
    }

    fn fallback(&mut self, handle: u64, heap: Option<&Heap>) {
        let end = match heap {
            Some(h) => h.end,
            None => match table::committed_run(handle as usize) {
                Some((_, end)) => end as u64,
                None => {
                    log_once(format!("a root table at {handle:#x} is not readable"));
                    return;
                }
            },
        };
        let n = (end.saturating_sub(handle) / VIEW_SLOT).min(FALLBACK_SLOTS);
        self.slots(handle, n, heap.copied());
    }

    /// Reads `n` view slots from `first`; inside `heap` when it is known, else only where the
    /// pages are committed.
    fn slots(&mut self, first: u64, n: u64, heap: Option<Heap>) {
        let n = match heap {
            Some(h) if first < h.start || first >= h.end => {
                log_once(format!(
                    "a descriptor range at {first:#x} is outside its heap"
                ));
                return;
            }
            Some(h) => n.min((h.end - first) / VIEW_SLOT),
            None => match table::committed_run(first as usize) {
                Some((_, end)) => n.min((end as u64).saturating_sub(first) / VIEW_SLOT),
                None => {
                    log_once(format!("a descriptor range at {first:#x} is not readable"));
                    return;
                }
            },
        };
        let n = n.min(SCAN_CAP.saturating_sub(self.read));
        if self.read >= SCAN_CAP && !self.capped {
            self.capped = true;
            log_once("the descriptor scan reached its cap: the rest is not made resident".into());
        }
        self.read += n;
        if n != 0 {
            self.ranges.push((first, first + n * VIEW_SLOT));
        }
    }

    /// Keep the original cap and validation order. Only merge slots on the same
    /// 32-byte grid: the fallback also accepts unaligned handles. No coverage
    /// survives the execute, since the title can copy slots without registering
    /// any new views, and GPU writes need not pass through the CPU.
    fn visit(&mut self, mut slot: impl FnMut(u64)) {
        self.ranges
            .sort_unstable_by_key(|&(a, _)| (a % VIEW_SLOT, a));
        let mut until = 0;
        for &(mut first, end) in &self.ranges {
            if first % VIEW_SLOT == until % VIEW_SLOT {
                first = first.max(until);
            }
            until = first.max(end);
            for at in (first..end).step_by(VIEW_SLOT as usize) {
                slot(at);
            }
        }
    }

    pub(super) fn finish(mut self, mut wanted: Wanted) -> Scan {
        wanted.clear();
        self.visit(|at| {
            // SAFETY: slots validated above in the same scan, before recording.
            if let Some(index) = unsafe { registry_index_at(at) } {
                wanted.insert(index);
            }
        });
        Scan {
            wanted,
            whole: self.whole,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3d12::descriptor::VIEW_TAG;

    #[test]
    fn steady_scans_reuse_storage_and_forget_old_indices() {
        let mut wanted = Wanted::default();
        for _ in 0..2 {
            for i in 0..357_000 {
                wanted.insert(i);
            }
        }
        assert_eq!(wanted.indices.len(), 357_000);
        assert!(wanted.high.is_empty());
        let storage = (wanted.bits.as_ptr(), wanted.indices.as_ptr());
        wanted.clear();
        for i in 1..357_000 {
            wanted.insert(i);
        }
        assert_eq!(storage, (wanted.bits.as_ptr(), wanted.indices.as_ptr()));
        assert!(!wanted.contains(&0));
        for _ in 0..2 {
            wanted.insert(u32::MAX);
        }
        assert_eq!(wanted.high.len(), 1);
        assert_eq!(wanted.indices.len(), 357_000);
        wanted.clear();
        assert!(!wanted.contains(&u32::MAX));
    }

    #[test]
    fn overlapping_tables_cost_one_read_per_slot() {
        let heap = Heap::new(0x1000, 4096);
        let mut scan = Scanner::default();
        for i in 0..128 {
            scan.slots(heap.start + i * VIEW_SLOT, 4096, Some(heap));
        }
        // A contained range must not move the frontier back. A shifted grid
        // inside the same bytes names different slots.
        scan.slots(heap.start + VIEW_SLOT, 1, Some(heap));
        scan.slots(heap.start + 4, 2, Some(heap));
        let mut visits = 0;
        scan.visit(|_| visits += 1);
        assert_eq!(visits, 4098);
    }

    #[test]
    fn a_raw_slot_copy_changes_the_next_scan() {
        let mut words = [0u32; 16];
        words[..2].copy_from_slice(&[VIEW_TAG, 17]);
        let wanted = |words: &[u32; 16]| {
            let heap = Heap::new(words.as_ptr() as u64, 2);
            let mut s = Scanner::default();
            s.slots(heap.start, 2, Some(heap));
            s.finish(Wanted::default()).wanted.indices
        };
        assert_eq!(wanted(&words), [17]);
        words[..2].copy_from_slice(&[VIEW_TAG, 42]);
        assert_eq!(wanted(&words), [42]);
    }
}
