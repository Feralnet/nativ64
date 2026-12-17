//! Where a console wave that runs as several host subgroups must meet to keep the order of its
//! shared memory accesses.
use super::{workgroup_flow, Structured};
use crate::fx::HashSet;
use crate::shader::gfx10::Enc;
use crate::shader::ir::{BlockId, Func, Inst};

/// What an instruction does to shared memory: (reads, writes).
fn access(i: &Inst) -> (bool, bool) {
    let n = i.instr.name();
    // swizzles and permutes only move registers
    if i.instr.enc != Enc::Ds
        || ["ds_swizzle", "ds_permute", "ds_bpermute"]
            .iter()
            .any(|p| n.starts_with(p))
    {
        (false, false)
    } else if n.starts_with("ds_read") {
        (true, false)
    } else if n.starts_with("ds_write") {
        (false, true)
    } else {
        (true, true)
    }
}

/// The shared memory accesses (block, instruction) the whole workgroup must meet before.
///
/// A workgroup of one console wave needs no `s_barrier`: its lanes run each instruction
/// together, so the compiler drops it. On narrower subgroups nothing orders the parts of the
/// wave, and a lane may read a cell before the other part wrote it. An access needs a meeting
/// when one it conflicts with (either of them a write) may have run since the last one. Only
/// blocks every invocation reaches can hold a meeting: an access elsewhere stays unordered.
pub fn lds_meetings(f: &Func, s: &Structured) -> HashSet<(BlockId, usize)> {
    let flow = workgroup_flow(f, s);
    // The accesses pending at the end of each block, grown to a fixpoint: more pending accesses
    // only add meetings.
    let mut ends = vec![(false, false); f.blocks.len()];
    loop {
        let mut meetings = HashSet::default();
        let mut changed = false;
        for (b, block) in f.blocks.iter().enumerate() {
            let (mut read, mut written) = block.preds.iter().fold((false, false), |(r, w), &p| {
                (r || ends[p].0, w || ends[p].1)
            });
            for (k, i) in block.insts.iter().enumerate() {
                if i.instr.name() == "s_barrier" {
                    (read, written) = (false, false);
                }
                let (r, w) = access(i);
                if flow[b] && ((r && written) || (w && (read || written))) {
                    meetings.insert((b, k));
                    (read, written) = (false, false);
                }
                read |= r;
                written |= w;
            }
            let end = (ends[b].0 || read, ends[b].1 || written);
            changed |= end != ends[b];
            ends[b] = end;
        }
        if !changed {
            return meetings;
        }
    }
}
