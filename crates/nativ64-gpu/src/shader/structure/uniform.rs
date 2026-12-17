//! Chunk 7b (`docs/shaders.md`, Chunk 7 design, items 1-4): which values are the same in every
//! active lane, the VGPRs that only spill SGPRs into lanes, the waterfall `v_readfirstlane`,
//! and the console lane index. Every use this module vets leaves the cross-lane list and gets a
//! `LaneUse` the emitter reads.

use crate::fx::{HashMap, HashSet};
use std::cell::OnceCell;
use std::collections::BTreeSet;

use super::wave::{Scan, WaveOp};
use super::{classify_branch, is_exec, post_idoms, takes_lane_mask, BranchKind, Masks};
use crate::shader::gfx10::Enc;
use crate::shader::ir::{BlockId, Func, Inst, Reg, Src, Term, Val, ValDef};

/// What the emitter does with a wave instruction the structurer accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneUse {
    /// A mask uniform over every bit of its dword, read by `v_mov_b32` as 0 or -1.
    MaskDword,
    /// Reassemble a nonuniform mask dword before a VGPR move.
    MaskWord { half: u8 },
    /// A full-mask DPP16 right shift within each row of 16, under whole-wave EXEC.
    RowShift { amount: u8, zero: bool },
    /// A full-mask DPP16 left shift within each row of 16, under whole-wave EXEC.
    RowShl { amount: u8, zero: bool },
    /// A full-mask DPP16 mirror within each row of 16, under whole-wave EXEC.
    RowMirror,
    /// `v_readfirstlane` / `v_readlane` of a value every lane holds: a copy.
    Copy,
    /// `v_readfirstlane` of a value the lanes may disagree on, in no waterfall: the value of
    /// the first lane EXEC lets run. A host subgroup narrower than the wave has its own first
    /// lane (`dependence.rs`).
    FirstLane,
    /// `v_readfirstlane` in a waterfall loop: the lane's own value (the compare it feeds is
    /// then true, so the loop body runs once per lane). The resource index it feeds is
    /// `NonUniform`.
    Waterfall,
    /// `v_writelane v, s, lane` on a spill slot: a store to the scalar variable of
    /// `(vgpr, lane)`.
    SlotWrite { vgpr: u16, lane: u8 },
    /// `v_writelane v, s, lane` on a VGPR that is not a spill slot (some read of it is not at
    /// a constant lane): the invocation at that console lane takes the scalar, the others
    /// keep the old value. EXEC does not gate it.
    WriteLane { lane: u8 },
    /// `v_writelane v, s, idx` at a console lane a scalar names: the invocation whose `idx`
    /// equals this lane's takes the value, the others keep the old value. As `WriteLane`,
    /// with the target lane read per invocation.
    WriteLaneDyn,
    /// `v_readlane s, v, lane` on a spill slot.
    SlotRead { vgpr: u16, lane: u8 },
    /// `v_mbcnt` of a numeric word (or a proved all-zero/all-one abstract mask).
    /// Lane-local arithmetic using the console lane index; -1 is the usual
    /// two-instruction lane-index idiom.
    LaneIndex { hi: bool },
    /// `ds_swizzle_b32` in quad mode, or a DPP `quad_perm` / `dpp8` that stays in the quad of
    /// 4 lanes: lane `k` of each quad reads the source of lane `sel[k]`.
    Quad { sel: [u8; 4] },
    /// A DS swizzle within each group of 32 (bitmask, rotate or FFT mode).
    Swizzle { offset: u16 },
    /// `s_bcnt1_i32` of a lane mask: the number of invocations (of the host's active set)
    /// whose bit is set.
    BallotCount,
    /// `s_ff1_i32` of a lane mask: the host lane of the first invocation whose bit is set. A
    /// host lane number, so it is only ever read as the lane of a `ReadHostLane`. A program
    /// that also observes console lane indices elects the lowest of those instead.
    FirstSet,
    /// The exact console index of the first set bit, including an empty mask (-1).
    MaskFirst,
    /// `s_ff1_i32` of a lane mask bounded by the current EXEC, under lane-wise flow: the lowest
    /// console lane whose bit is set (-1 for none). Every set lane runs the instruction, so
    /// the invocations that do decide it among themselves.
    ExecFirst,
    /// `s_bcnt1_i32_b32` under lane-wise flow of a mask an `s_and` with EXEC made: the count is
    /// taken where the mask is made, by every lane that can be in it; the lanes that reach the
    /// count may be fewer.
    EarlyCount,
    /// A mask word (of console half `half`) read as data under lane-wise flow that holds no
    /// lane the current EXEC lacks: the invocations that run the instruction each set their
    /// own console bit.
    ExecMaskWord { half: u8 },
    /// `v_mbcnt` of such a mask word (of console half `half`) onto a number.
    ExecMbcnt { half: u8 },
    /// `ds_bpermute_b32`: every invocation reads the data of the console lane its address
    /// names (the console reads the lane whatever EXEC holds; the host reads it among the
    /// invocations that run the instruction, 0 when the lane is not one).
    Gather,
    /// `v_readlane` of the lane a `FirstSet` found: that invocation's value, in every one.
    ReadHostLane,
    /// `v_readlane` of a value the lanes may disagree on, at a constant console lane: that
    /// invocation's value, in every one. The console reads the lane whatever EXEC holds; the
    /// host reads it among the invocations that run the instruction (0 when it is not one).
    ReadLane { lane: u8 },
    /// `v_readlane` of a value the lanes may disagree on, at a console lane a scalar names (a
    /// loop counter walking per-lane data kept in a VGPR): the lane number is the scalar's
    /// low 5 (wave32) or 6 (wave64) bits, and what reads is as `ReadLane`'s.
    ReadLaneDyn,
    /// Reconstruct abstract mask operands, then run `v_mbcnt` locally. Each half
    /// describes its operand's provenance, independently of the opcode's lo/hi;
    /// `None` is a numeric word or a proved all-zero/all-one mask.
    MbcntMask { halves: [Option<u8>; 2] },
    /// Exact wave32 rank of the current EXEC. Compute stages using this fallback assign
    /// logical invocation IDs in subgroup order and require full subgroups of 32 lanes.
    /// No arbitrary mask can use it: bits outside the current EXEC would be lost.
    Rank,
    /// `s_cmp_eq/lg` of a lane mask with zero: SCC is "no invocation has its bit set"
    /// (`eq`) or "some invocation does".
    MaskZero { eq: bool },
    /// `s_cmp_eq/lg` of two lane masks: SCC is "every invocation has the same two bits" or
    /// its negation.
    MasksEqual { eq: bool },
    /// An instruction of a whole-wave section that only feeds other instructions of it: the
    /// emitter drops it (the section's result is a `WaveOut`).
    WaveSkip,
    /// The instruction of a whole-wave section that defines a value the program reads
    /// afterwards: the reduction or prefix (`scan`) by `op` of `leaf` over the lanes.
    WaveOut { op: WaveOp, scan: Scan, leaf: Val },
    /// `v_cmp(x)_eq` of `s_ff1(EXEC)` and the console lane index (`v_mbcnt_lo(-1, 0)` in wave32,
    /// `v_mbcnt_hi(-1, v_mbcnt_lo(-1, 0))` in wave64), EXEC the compare's own: "this lane is
    /// the first EXEC lets run" (HLSL `WaveIsFirstLane`): the lowest console lane index among
    /// the wave's invocations whose EXEC bit is set (`first_active_compares`).
    FirstActive,
    /// The `s_ff1` of `FirstActive` compares, read by nothing else: no value.
    Unused,
}

/// How many times each value is read, and how many of those reads are the lane operand of a
/// `v_readlane`.
#[derive(Default)]
struct Reads {
    all: HashMap<Val, usize>,
    as_lane: HashMap<Val, usize>,
}

fn count_reads(f: &Func) -> Reads {
    let mut r = Reads::default();
    let mut add = |s: &Src| {
        if let Src::Val(v) = s {
            *r.all.entry(*v).or_default() += 1;
        }
    };
    for blk in &f.blocks {
        for p in &blk.phis {
            p.args.iter().for_each(|(_, s)| add(s));
        }
        for inst in &blk.insts {
            inst.srcs.iter().flatten().for_each(&mut add);
            inst.imps.iter().for_each(|(_, s)| add(s));
        }
        if let Term::Branch { cond, .. } = &blk.term {
            cond.iter().for_each(|(_, s)| add(s));
        }
    }
    for blk in &f.blocks {
        for inst in &blk.insts {
            if inst.instr.name() == "v_readlane_b32" {
                if let Some(Src::Val(v)) = inst.srcs.get(1).and_then(|s| s.first()) {
                    *r.as_lane.entry(*v).or_default() += 1;
                }
            }
        }
    }
    r
}

/// Operand `k` of `inst` is made of lane mask dwords (and zeros): what the ballot reads.
fn mask_operand(m: &Masks, inst: &Inst, k: usize) -> bool {
    let Some(d) = inst.srcs.get(k) else {
        return false;
    };
    let is_mask = |s: &Src| matches!(s, Src::Val(x) if m.masks.contains(x));
    d.iter().any(is_mask)
        && d.iter()
            .all(|s| is_mask(s) || matches!(s, Src::Const(0) | Src::Undef))
}

/// The value `v` copies, through plain mask copies (`s_mov_b64 s[18:19], exec`): each
/// destination dword takes the same-position dword of the source.
fn copy_root(f: &Func, m: &Masks, mut v: Val) -> Val {
    for _ in 0..f.vals.len() {
        let ValDef::Inst { block, index } = f.vals[v.0 as usize].def else {
            break;
        };
        let i = &f.blocks[block].insts[index];
        let Some(k) = i.dsts.iter().position(|&(_, x)| x == v) else {
            break;
        };
        let moved = super::mask_op_of(i).is_some_and(|op| op.copy) || i.instr.name() == "s_mov_b64";
        if !moved || i.instr.enc != Enc::Sop1 {
            break;
        }
        match i.srcs.first().and_then(|d| d.get(k)) {
            Some(Src::Val(x)) if m.is_mask(*x) => v = *x,
            _ => break,
        }
    }
    v
}

/// A subgroup ballot represents the current EXEC only. The stage gate supplies a logical
/// invocation layout in which every console wave is a full subgroup in console lane order.
/// A wave32 count reads EXEC (or a copy) in `v_mbcnt_lo`; a wave64 count reads its low dword
/// in `v_mbcnt_lo` and its high dword in `v_mbcnt_hi`, each with a numeric accumulator.
pub(super) fn rank_use(f: &Func, m: &Masks, inst: &Inst) -> Option<LaneUse> {
    let i = &inst.instr;
    let name = i.name();
    let hi = name == "v_mbcnt_hi_u32_b32";
    if !(name == "v_mbcnt_lo_u32_b32" || (hi && !f.wave32))
        || i.sdwa.is_some()
        || i.dpp.is_some()
        || i.mods != Default::default()
    {
        return None;
    }
    let exec = inst
        .imps
        .iter()
        .find(|(r, _)| *r == if hi { Reg::ExecHi } else { Reg::ExecLo })?
        .1;
    let (Some([Src::Val(word)]), Src::Val(exec)) = (inst.srcs.first().map(Vec::as_slice), exec)
    else {
        return None;
    };
    (m.is_mask(exec)
        && m.is_mask(*word)
        && copy_root(f, m, *word) == exec
        && !mask_operand(m, inst, 1))
    .then_some(LaneUse::Rank)
}

/// Prove a word's console half by checking every definition reachable through its
/// copies, bitwise operations and phis. Each query is conjunctive: revisiting a value
/// closes a loop, while every external input and every operation must still preserve
/// the same half. Keep successful visits too, bounding shared phi graphs to one visit.
fn mask_half(f: &Func, m: &Masks, v: Val, seen: &mut HashSet<Val>) -> Option<u8> {
    mask_half_with_scc(f, m, v, seen, false)
}

fn mask_half_with_scc(
    f: &Func,
    m: &Masks,
    v: Val,
    seen: &mut HashSet<Val>,
    scalar_scc: bool,
) -> Option<u8> {
    fn proves(
        f: &Func,
        m: &Masks,
        v: Val,
        want: u8,
        seen: &mut HashSet<Val>,
        grounded: &mut bool,
        scalar_scc: bool,
    ) -> bool {
        if !seen.insert(v) {
            return true;
        }
        // A wave32 program has one dword per mask: a plain number that meets a mask (a phi
        // arm, an operand of a bitwise operation) is that dword, and lane n's bit of it is
        // bit n (`bit_src_ok`). There is no other half it could stand for.
        if f.wave32 && !m.is_mask(v) {
            *grounded = true;
            return true;
        }
        let value = &f.vals[v.0 as usize];
        match value.def {
            ValDef::Arg => {
                let valid = matches!((value.reg, want), (Reg::ExecLo, 0) | (Reg::ExecHi, 1));
                *grounded |= valid;
                valid
            }
            ValDef::Phi { block, index } => {
                let args = &f.blocks[block].phis[index].args;
                !args.is_empty()
                    && args.iter().all(|(_, src)| match src {
                        Src::Val(x) => proves(f, m, *x, want, seen, grounded, scalar_scc),
                        _ => false,
                    })
            }
            ValDef::Inst { block, index } => {
                let i = &f.blocks[block].insts[index];
                let Some(k) = i.dsts.iter().position(|&(_, x)| x == v) else {
                    return false;
                };
                let half = (k % if f.wave32 { 1 } else { 2 }) as u8;
                if i.instr.name().starts_with("v_cmp") {
                    let valid = half == want;
                    *grounded |= valid;
                    return valid;
                }
                let Some(op) = super::mask_op_of(i) else {
                    return false;
                };
                if op.copy {
                    return match i.srcs.first().and_then(|d| d.first()) {
                        Some(Src::Val(x)) if m.is_mask(*x) => {
                            proves(f, m, *x, want, seen, grounded, scalar_scc)
                        }
                        _ => false,
                    };
                }
                // `s_wqm` fills quads, which never cross a dword, and the emitter copies it
                // lane by lane: exact only for a source that already holds whole quads,
                // here the entry EXEC (`wqm_off_entry`). `prepare_stage_wave` rejects
                // compute launches whose size is not divisible by four before emission.
                let widens = i.instr.name().starts_with("s_wqm")
                    && !i.srcs.iter().flatten().all(|s| match s {
                        Src::Val(x) => {
                            let x = &f.vals[x.0 as usize];
                            matches!(x.def, ValDef::Arg) && is_exec(x.reg)
                        }
                        Src::Const(c) => *c == 0 || *c == u32::MAX,
                        _ => false,
                    });
                if half != want
                    || widens
                    || (!scalar_scc
                        && i.imps.iter().any(|(r, src)| {
                            *r == Reg::Scc && matches!(src, Src::Val(x) if m.scc_of.contains_key(x))
                        }))
                {
                    return false;
                }
                for src in i.srcs.iter().filter_map(|d| d.get(half as usize)) {
                    let valid = match src {
                        Src::Const(c) if *c == 0 || *c == u32::MAX => {
                            *grounded = true;
                            true
                        }
                        Src::Val(x) if f.wave32 && !m.is_mask(*x) => {
                            *grounded = true;
                            true
                        }
                        Src::Val(x) if m.is_mask(*x) => {
                            if m.uniform.get(x) == Some(&None) {
                                *grounded = true;
                                true
                            } else {
                                proves(f, m, *x, want, seen, grounded, scalar_scc)
                            }
                        }
                        _ => false,
                    };
                    if !valid {
                        return false;
                    }
                }
                // The scalar ALU repeats numeric low words; unequal constants cannot
                // describe the original two-word mask through that representation.
                if i.srcs.iter().any(|words| {
                    words.len() == 2
                        && words.iter().any(|s| matches!(s, Src::Const(_)))
                        && words[0] != words[1]
                }) {
                    return false;
                }
                for (_, src) in i
                    .imps
                    .iter()
                    .filter(|(r, _)| *r == if half == 0 { Reg::ExecLo } else { Reg::ExecHi })
                {
                    let valid = match src {
                        Src::Val(x) => proves(f, m, *x, want, seen, grounded, scalar_scc),
                        Src::Const(c) if *c == 0 || *c == u32::MAX => {
                            *grounded = true;
                            true
                        }
                        _ => false,
                    };
                    if !valid {
                        return false;
                    }
                }
                true
            }
        }
    }
    for half in 0..2 {
        seen.clear();
        let mut grounded = false;
        if proves(f, m, v, half, seen, &mut grounded, scalar_scc) && grounded {
            return Some(half);
        }
    }
    None
}

/// Recover an exact stored scalar from an already-proved spill slot. A phi is
/// usable only if every edge supplies the same SSA source; cycles stay unproved.
fn mask_slot_source(
    f: &Func,
    m: &Masks,
    from: Val,
    lane: u8,
    seen: &mut HashSet<Val>,
) -> Option<Src> {
    if !seen.insert(from) {
        return None;
    }
    let source = match f.vals[from.0 as usize].def {
        ValDef::Inst { block, index } => {
            let i = &f.blocks[block].insts[index];
            match m.lanes.get(&i.instr.at) {
                Some(LaneUse::SlotWrite { lane: written, .. }) if *written == lane => {
                    i.srcs.first()?.first().copied()
                }
                Some(LaneUse::SlotWrite { .. }) => {
                    let reg = f.vals[from.0 as usize].reg;
                    let (_, Src::Val(old)) = i.imps.iter().find(|(r, _)| *r == reg)? else {
                        return None;
                    };
                    mask_slot_source(f, m, *old, lane, seen)
                }
                _ => None,
            }
        }
        ValDef::Phi { block, index } => {
            let mut common = None;
            for (_, s) in &f.blocks[block].phis[index].args {
                let Src::Val(v) = s else { return None };
                let source = mask_slot_source(f, m, *v, lane, seen)?;
                if common.is_some_and(|s| s != source) {
                    return None;
                }
                common = Some(source);
            }
            common
        }
        ValDef::Arg => None,
    };
    seen.remove(&from);
    source
}

/// A wave64 mask is one lane bit stored twice by the emitter. Copies may relocate
/// either word, but a full-mask read needs the ordered halves of the same definition.
/// Paired phis are checked on every incoming edge; revisiting a pair closes a loop,
/// whose external inputs must still be grounded masks.
fn mask_pair(f: &Func, m: &Masks, lo: Src, hi: Src, seen: &mut HashSet<(Src, Src)>) -> bool {
    if let (Src::Const(a), Src::Const(b)) = (lo, hi) {
        return a == b && (a == 0 || a == u32::MAX);
    }
    if !seen.insert((lo, hi)) {
        return true;
    }
    // Every obligation is conjunctive: a failure aborts the entire query. Keep
    // successful pairs as well as cycle assumptions, so shared phi subgraphs are
    // visited once per query rather than expanded along exponentially many paths.
    (|| {
        // Strip moves one word at a time, including b64 moves and saved old EXEC.
        let source = |s: Src| -> Option<Src> {
            let Src::Val(v) = s else { return None };
            let ValDef::Inst { block, index } = f.vals[v.0 as usize].def else {
                return None;
            };
            let i = &f.blocks[block].insts[index];
            if let Some(LaneUse::SlotRead { lane, .. }) = m.lanes.get(&i.instr.at) {
                let Src::Val(from) = i.srcs.first()?.first()? else {
                    return None;
                };
                return mask_slot_source(f, m, *from, *lane, &mut HashSet::default());
            }
            let op = super::mask_op_of(i)?;
            let k = i.dsts.iter().position(|&(_, x)| x == v)?;
            if op.save && !op.wr && k < 2 {
                return i
                    .imps
                    .iter()
                    .find(|(r, _)| *r == if k == 0 { Reg::ExecLo } else { Reg::ExecHi })
                    .map(|(_, s)| *s);
            }
            if op.bit == super::Bit::Mov {
                return i.srcs.first()?.get(k).copied();
            }
            None
        };
        if let Some(s) = source(lo) {
            return mask_pair(f, m, s, hi, seen);
        }
        if let Some(s) = source(hi) {
            return mask_pair(f, m, lo, s, seen);
        }
        let (Src::Val(a), Src::Val(b)) = (lo, hi) else {
            return false;
        };
        if !m.is_mask(a) || !m.is_mask(b) {
            return false;
        }
        let (a, b) = (&f.vals[a.0 as usize], &f.vals[b.0 as usize]);
        match (a.def, b.def) {
            (ValDef::Arg, ValDef::Arg) => a.reg == Reg::ExecLo && b.reg == Reg::ExecHi,
            (
                ValDef::Inst {
                    block: ab,
                    index: ai,
                },
                ValDef::Inst {
                    block: bb,
                    index: bi,
                },
            ) => {
                if (ab, ai) != (bb, bi) {
                    return false;
                }
                let i = &f.blocks[ab].insts[ai];
                let mask_words: Vec<Val> = i
                    .dsts
                    .iter()
                    .filter(|(r, _)| !matches!(r, Reg::V(_) | Reg::Scc))
                    .map(|(_, v)| *v)
                    .collect();
                let ak = mask_words.iter().position(|&v| lo == Src::Val(v)).unwrap();
                let bk = mask_words.iter().position(|&v| hi == Src::Val(v)).unwrap();
                ak % 2 == 0 && bk == ak + 1
            }
            (
                ValDef::Phi {
                    block: ab,
                    index: ai,
                },
                ValDef::Phi {
                    block: bb,
                    index: bi,
                },
            ) => {
                let (a, b) = (&f.blocks[ab].phis[ai], &f.blocks[bb].phis[bi]);
                ab == bb
                    && a.args.len() == b.args.len()
                    && a.args.iter().all(|(edge, lo)| {
                        b.args
                            .iter()
                            .find(|(e, _)| e == edge)
                            .is_some_and(|(_, hi)| mask_pair(f, m, *lo, *hi, seen))
                    })
            }
            _ => false,
        }
    })()
}

/// Refuse full-mask reads whose two boolean representations need different lane bits.
/// This covers selectors, scalar operations and implicit EXEC/VCC reads, before any
/// branch classification or uniformity proof can assume the words are interchangeable.
pub(super) fn incoherent_mask_read(f: &Func, m: &Masks, i: &Inst) -> bool {
    let bad = |words: &[Src]| {
        words.len() == 2
            && words.iter().any(|s| m.is_mask_src(s))
            && !mask_pair(f, m, words[0], words[1], &mut HashSet::default())
    };
    // A bitwise mask result repeats the low scalar word for both halves. Ordinary
    // scalar inputs therefore need a proved all-zero/all-one pair too, even though
    // neither word was grounded as a mask by the typing fixpoint.
    if super::mask_op_of(i).is_some_and(|op| !op.copy)
        && super::mask_dsts(i).any(|v| m.is_mask(v))
        && i.srcs.iter().any(|words| !coherent_mask_words(f, m, words))
    {
        return true;
    }
    let reconstructs_words = matches!(
        m.lanes.get(&i.instr.at),
        Some(LaneUse::MaskFirst | LaneUse::MaskWord { .. } | LaneUse::ExecMaskWord { .. })
    );
    (!reconstructs_words && i.srcs.iter().any(|words| bad(words)))
        || [(Reg::ExecLo, Reg::ExecHi), (Reg::VccLo, Reg::VccHi)]
            .iter()
            .any(|&(lo, hi)| {
                match (
                    i.imps.iter().find(|(r, _)| *r == lo),
                    i.imps.iter().find(|(r, _)| *r == hi),
                ) {
                    (Some((_, lo)), Some((_, hi))) => bad(&[*lo, *hi]),
                    _ => false,
                }
            })
}

pub(super) fn coherent_mask_words(f: &Func, m: &Masks, words: &[Src]) -> bool {
    words.len() == 2 && mask_pair(f, m, words[0], words[1], &mut HashSet::default())
}

/// Every mask dword still denotes its original console half; zero dwords are allowed.
fn canonical_mask(f: &Func, m: &Masks, inst: &Inst) -> bool {
    canonical_mask_at(f, m, inst, 0)
}

pub(super) fn canonical_mask_at(f: &Func, m: &Masks, inst: &Inst, operand: usize) -> bool {
    canonical_mask_at_with_scc(f, m, inst, operand, false)
}

pub(super) fn canonical_mask_at_with_scc(
    f: &Func,
    m: &Masks,
    inst: &Inst,
    operand: usize,
    scalar_scc: bool,
) -> bool {
    mask_operand(m, inst, operand)
        && inst.srcs[operand]
            .iter()
            .enumerate()
            .all(|(k, src)| match src {
                Src::Const(0) => true,
                Src::Val(v) => {
                    m.uniform.get(v) == Some(&None)
                        || mask_half_with_scc(f, m, *v, &mut HashSet::default(), scalar_scc)
                            == Some(k as u8)
                }
                _ => false,
            })
}

/// A wave64 B32 population count consumes one console word, even if it was
/// copied to another SGPR. A uniform zero/ones word has the same numeric value
/// in either half, including bits belonging to unlaunched lanes.
pub fn mask_count_half(f: &Func, m: &Masks, inst: &Inst, scalar_scc: bool) -> Option<u8> {
    if f.wave32 || m.lanes.get(&inst.instr.at) != Some(&LaneUse::BallotCount) {
        return None;
    }
    let [Src::Val(v)] = inst.srcs.first()?.as_slice() else {
        return None;
    };
    if m.uniform.get(v) == Some(&None) {
        Some(0)
    } else {
        mask_half_with_scc(f, m, *v, &mut HashSet::default(), scalar_scc)
    }
}

/// Explain why a mask-data consumer was not accepted, without weakening the proof.
pub(super) fn mask_use_refusal(f: &Func, m: &Masks, i: &Inst) -> Option<String> {
    let name = i.instr.name();
    if name == "v_writelane_b32"
        && !matches!(i.srcs.get(1).and_then(|s| s.first()), Some(Src::Const(_)))
    {
        return Some(format!(
            "{name} (dynamic console-lane writes are not modeled; preserving the other VGPR lanes is not proved)"
        ));
    }
    if name.starts_with("v_mbcnt") && i.instr.dpp.is_none() {
        let reason = if i.instr.sdwa.is_some() || i.instr.mods != Default::default() {
            "modifiers are not supported"
        } else if i.srcs.iter().flatten().any(|s| m.is_mask_src(s)) {
            if i.srcs.iter().flatten().any(|s| {
                matches!(s, Src::Val(v)
                if m.is_mask(*v) && m.uniform.get(v) != Some(&None)
                    && mask_half(f, m, *v, &mut HashSet::default()).is_none())
            }) {
                "mask dword provenance is not proved"
            } else {
                "mask reconstruction under per-lane control flow is not proved"
            }
        } else {
            "mask word or accumulator is not a proved numeric dword"
        };
        return Some(format!("{name} ({reason})"));
    }
    if name == "ds_swizzle_b32" {
        let reason = if i.instr.mem.gds {
            "GDS mode is not supported"
        } else {
            "source lanes under per-lane control flow are not proved"
        };
        return Some(format!("{name} ({reason})"));
    }
    if i.instr.dpp.is_some() || !i.srcs.iter().flatten().any(|s| m.is_mask_src(s)) {
        return None;
    }
    let reason = if name == "v_mov_b32" {
        if i.instr.sdwa.is_some() || i.instr.mods != Default::default() {
            "masked move modifiers are not supported"
        } else if matches!(i.srcs[0][0], Src::Val(v)
            if mask_half(f, m, v, &mut HashSet::default()).is_none())
        {
            "mask dword provenance is not proved"
        } else {
            "mask reconstruction under per-lane control flow is not proved"
        }
    } else if mask_bitwise(name).is_some() {
        let halves: Vec<Option<u8>> = i
            .srcs
            .iter()
            .flatten()
            .filter_map(|s| match s {
                Src::Val(v) if m.masks.contains(v) => {
                    Some(mask_half(f, m, *v, &mut HashSet::default()))
                }
                _ => None,
            })
            .collect();
        if i.instr.sdwa.is_some() || i.instr.mods != Default::default() {
            "masked bitwise modifiers are not supported"
        } else if halves.iter().any(Option::is_none) {
            "mask dword provenance is not proved"
        } else if halves.windows(2).any(|w| w[0] != w[1]) {
            "masks of different console halves in one bitwise operation"
        } else {
            "mask reconstruction under per-lane control flow is not proved"
        }
    } else if name.starts_with("s_ff1_i32_b") {
        if !canonical_mask(f, m, i) {
            "mask dword provenance is not proved"
        } else {
            "mask reconstruction under per-lane control flow is not proved"
        }
    } else {
        return None;
    };
    Some(format!("{name} ({reason})"))
}

/// The quad permutation of a `ds_swizzle_b32` or a DPP instruction, when it stays inside the
/// quad (the same on every quad, whatever the console lane of the quad).
fn quad_sel(i: &crate::shader::gfx10::Instr) -> Option<[u8; 4]> {
    use crate::shader::gfx10::DppKind;
    let pick = |ctrl: u32| [0, 1, 2, 3].map(|k| (ctrl >> (2 * k) & 3) as u8);
    if i.name() == "ds_swizzle_b32" {
        let off = i.mem.offset as u32 & 0xffff;
        if i.mem.gds || off >= 0xc000 {
            return None;
        }
        if off & 0x8000 != 0 {
            return Some(pick(off));
        }
        // bitmask mode within groups of 32: quad-local when the bits above the quad pass
        // through untouched
        let (and, or, xor) = (off & 31, off >> 5 & 31, off >> 10 & 31);
        if and & 0x1c != 0x1c || (or | xor) & 0x1c != 0 {
            return None;
        }
        return Some([0, 1, 2, 3].map(|k| (((k & and) | or) ^ xor) as u8 & 3));
    }
    let d = i.dpp.as_ref()?;
    if !matches!(i.enc, Enc::Vop1 | Enc::Vop2) {
        return None;
    }
    match d.kind {
        DppKind::Dpp16 => {
            // no per-row / per-bank disabling, no source modifiers
            let plain = d.row_mask == 0xf
                && d.bank_mask == 0xf
                && !(d.src0_neg || d.src0_abs || d.src1_neg || d.src1_abs);
            (plain && d.ctrl < 0x100).then(|| pick(u32::from(d.ctrl)))
        }
        DppKind::Dpp8 | DppKind::Dpp8Fi => {
            // each quad of the group of 8 reads inside itself, the same way
            let q = |h: usize| [0, 1, 2, 3].map(|k| d.sel[4 * h + k].wrapping_sub(4 * h as u8));
            (q(0) == q(1) && q(0).iter().all(|&s| s < 4)).then(|| q(0))
        }
    }
}

/// `a` is `b` or narrows it (`Masks::within`).
pub(super) fn narrows(m: &Masks, mut a: Val, b: Val) -> bool {
    loop {
        if a == b {
            return true;
        }
        match m.within.get(&a) {
            Some(&n) => a = n,
            None => return false,
        }
    }
}

/// The blocks whose phis may merge values the lanes of a lane-wise branch chose differently
/// (`.0`: the region of the branch up to and including its join), and the blocks whose
/// instructions may hold different values per lane when read after the region (`.1`: the
/// region of a branch inside a loop, whose lanes leave at different iterations), and the
/// blocks strictly inside a branch's region, without its join (`.2`).
fn divergent_blocks(f: &Func, m: &Masks) -> Divergent {
    let (mut phis, mut all, mut inside) =
        (HashSet::default(), HashSet::default(), HashSet::default());
    let mut loops = Vec::new();
    let pdom = post_idoms(f);
    for (d, blk) in f.blocks.iter().enumerate() {
        let Term::Branch { op, cond, .. } = &blk.term else {
            continue;
        };
        let BranchKind::Lane(t) = classify_branch(m, op, cond) else {
            continue;
        };
        let exec_val = |v: &Val| matches!(f.vals[v.0 as usize].reg, Reg::ExecLo | Reg::ExecHi);
        if t.vals
            .iter()
            .all(|v| m.uniform.contains_key(v) && !exec_val(v))
        {
            continue;
        }
        let join = pdom[d].filter(|&j| j < f.blocks.len());
        let mut seen = HashSet::default();
        let mut stack = blk.succs();
        while let Some(b) = stack.pop() {
            if Some(b) == join || !seen.insert(b) {
                continue;
            }
            stack.extend(f.blocks[b].succs());
        }
        let cyclic = seen.contains(&d);
        phis.extend(seen.iter().copied());
        inside.extend(seen.iter().copied());
        phis.extend(join);
        if cyclic {
            let mut region = seen.clone();
            region.insert(d);
            // the natural loop: the blocks of the region that reach the branch again. The
            // rest (exit blocks, code up to the join, or everything reachable without a
            // join) is after the loop.
            let mut cycle = HashSet::default();
            cycle.insert(d);
            let mut stack = vec![d];
            while let Some(b) = stack.pop() {
                for &p in &f.blocks[b].preds {
                    if region.contains(&p) && !cycle.contains(&p) {
                        cycle.insert(p);
                        stack.push(p);
                    }
                }
            }
            let mut with_join = region;
            with_join.extend(join);
            all.extend(with_join.iter().copied());
            loops.push((cycle, with_join));
        }
    }
    (phis, all, inside, loops)
}

/// What `divergent_blocks` finds: see its doc, and for each lane-wise branch inside a loop the
/// blocks of the loop (`.0`) and those plus the join (`.1`).
type Divergent = (HashSet<BlockId>, HashSet<BlockId>, HashSet<BlockId>, Loops);

/// The blocks of a loop with a lane-wise branch, and those plus the join after it.
type LoopBlocks = (HashSet<BlockId>, HashSet<BlockId>);
type Loops = Vec<LoopBlocks>;

fn is_store(inst: &Inst) -> bool {
    let n = inst.instr.name();
    matches!(
        inst.instr.enc,
        Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Ds
    ) && (n.contains("store") || n.contains("atomic") || n.starts_with("image_store"))
}

/// The workgroup-memory reads that no write of the program can reach, between the last
/// `s_barrier` (or the entry) and the read, nor between the read and the next barrier, on any
/// path: a console wave reads all its lanes in one instruction, so a read of one address gives
/// every lane one value. On a host that splits the wave, the halves read separately; nothing
/// may write the address in between, neither before the read (a half that ran earlier) nor
/// after it in program order (a half that runs later reads what the first wrote). A program
/// that is free of races between barriers has no such write unless one shares the barrier
/// interval with the read, which the walks treat as dirtying it. A write whose dwords are
/// proved apart from the read's (`lds::LdsRanges`, the thread ids bounded by `thread_ids`)
/// does not reach it.
pub(super) fn clean_lds_reads(f: &Func, thread_ids: &[(u16, u32)]) -> HashSet<(BlockId, usize)> {
    let is_read = |i: &Inst| i.instr.enc == Enc::Ds && i.instr.name().starts_with("ds_read");
    // other DS instructions neither touch the memory (swizzles and permutes move registers)
    let writes = |i: &Inst| {
        let n = i.instr.name();
        i.instr.enc == Enc::Ds
            && !is_read(i)
            && !n.starts_with("ds_swizzle")
            && !n.starts_with("ds_permute")
            && !n.starts_with("ds_bpermute")
    };
    let barrier = |i: &Inst| i.instr.name() == "s_barrier";
    let mut ranges = super::lds::LdsRanges::new(f, thread_ids);
    let mut written = HashMap::default();
    for (b, blk) in f.blocks.iter().enumerate() {
        for (k, i) in blk.insts.iter().enumerate() {
            if writes(i) {
                written.insert((b, k), ranges.dwords(i));
            }
        }
    }
    let mut clean = HashSet::default();
    for (b, blk) in f.blocks.iter().enumerate() {
        for (k, i) in blk.insts.iter().enumerate() {
            if !is_read(i) {
                continue;
            }
            let read = ranges.dwords(i);
            // Scans `insts` of block `x` (indices `range`, in `order`): `Some(true)` at a
            // write that may reach the read, `Some(false)` at a barrier, `None` past the end.
            let scan = |x: BlockId, ks: &mut dyn Iterator<Item = usize>| {
                for j in ks {
                    let inst = &f.blocks[x].insts[j];
                    if barrier(inst) {
                        return Some(false);
                    }
                    if written
                        .get(&(x, j))
                        .is_some_and(|w| super::lds::may_overlap(w, &read))
                    {
                        return Some(true);
                    }
                }
                None
            };
            let mut dirty = false;
            // backward to the barriers before the read
            let mut seen = vec![false; f.blocks.len()];
            let mut todo = Vec::new();
            match scan(b, &mut (0..k).rev()) {
                Some(d) => dirty |= d,
                None => todo.extend(blk.preds.iter().copied()),
            }
            while let Some(x) = todo.pop() {
                if dirty || std::mem::replace(&mut seen[x], true) {
                    continue;
                }
                let n = f.blocks[x].insts.len();
                match scan(x, &mut (0..n).rev()) {
                    Some(d) => dirty |= d,
                    None => todo.extend(f.blocks[x].preds.iter().copied()),
                }
            }
            // forward to the barriers after it
            let mut seen = vec![false; f.blocks.len()];
            let n = blk.insts.len();
            match scan(b, &mut (k + 1..n)) {
                Some(d) => dirty |= d,
                None => todo.extend(blk.succs()),
            }
            while let Some(x) = todo.pop() {
                if dirty || std::mem::replace(&mut seen[x], true) {
                    continue;
                }
                let n = f.blocks[x].insts.len();
                match scan(x, &mut (0..n)) {
                    Some(d) => dirty |= d,
                    None => todo.extend(f.blocks[x].succs()),
                }
            }
            if !dirty {
                clean.insert((b, k));
            }
        }
    }
    clean
}

/// A derivative-free sample or gather of a sampled image: a sample is derivative-free with an
/// explicit level (`_l`, `_lz`) or gradients (`_d`) and no implicit-derivative modifier (`_b`,
/// `_cl`). A sampled image is read-only during a dispatch, unlike a storage image.
pub(super) fn is_sampled_load(inst: &Inst) -> bool {
    let n = inst.instr.name();
    if inst.instr.enc != Enc::Mimg {
        return false;
    }
    let Some(rest) = n
        .strip_prefix("image_sample_")
        .or_else(|| n.strip_prefix("image_gather4_"))
    else {
        return false;
    };
    let toks: Vec<&str> = rest.split('_').collect();
    let explicit = toks.iter().any(|t| matches!(*t, "l" | "lz" | "d"));
    explicit && !toks.iter().any(|t| matches!(*t, "b" | "cl" | "bias"))
}

/// The table slot a buffer descriptor was read from: the four dwords of one `s_load_dwordx4`,
/// named by its base address and offset operands, so two loads of the same slot compare equal.
/// `None` for a descriptor of any other origin.
fn descriptor_slot(f: &Func, rsrc: &[Src]) -> Option<(Vec<Vec<Src>>, i32)> {
    let Some(Src::Val(first)) = rsrc.first() else {
        return None;
    };
    let ValDef::Inst { block, index } = f.vals[first.0 as usize].def else {
        return None;
    };
    let load = &f.blocks[block].insts[index];
    let same = rsrc.len() == 4
        && load.instr.enc == Enc::Smem
        && load.instr.name() == "s_load_dwordx4"
        && load.dsts.len() >= 4
        && rsrc
            .iter()
            .zip(&load.dsts)
            .all(|(r, (_, d))| *r == Src::Val(*d));
    same.then(|| (load.srcs.clone(), load.instr.mem.offset))
}

/// The buffer loads (block, index) of typed or raw buffers that nothing in the program writes:
/// the load's descriptor is a table slot (`descriptor_slot`) that no buffer store or atomic
/// uses, and the program has no scalar, flat or global store or atomic, nor a buffer write
/// through a descriptor of unknown origin. Two descriptors of different slots are taken to
/// name different resources, as the shader compiler itself assumes. The buffer is then
/// read-only during the dispatch, so a load at an address every invocation holds gives every
/// invocation the same value, as a sampled image does (`is_sampled_load`).
pub(super) fn read_only_buffer_loads(f: &Func) -> HashSet<(BlockId, usize)> {
    let mut written = HashSet::default();
    let mut loads = Vec::new();
    for (b, blk) in f.blocks.iter().enumerate() {
        for (k, i) in blk.insts.iter().enumerate() {
            let n = i.instr.name();
            let writes = n.contains("store") || n.contains("atomic");
            match i.instr.enc {
                Enc::Mubuf | Enc::Mtbuf if writes => {
                    // the resource is the operand before the scalar offset
                    let rsrc = i.srcs.len().checked_sub(2).map(|r| &i.srcs[r][..]);
                    match rsrc.and_then(|r| descriptor_slot(f, r)) {
                        Some(slot) => {
                            written.insert(slot);
                        }
                        None => return HashSet::default(),
                    }
                }
                Enc::Mubuf | Enc::Mtbuf => {
                    if n.contains("load") {
                        loads.push((b, k));
                    }
                }
                Enc::Flat | Enc::Smem if writes => return HashSet::default(),
                _ => {}
            }
        }
    }
    loads
        .into_iter()
        .filter(|&(b, k)| {
            let i = &f.blocks[b].insts[k];
            i.srcs
                .len()
                .checked_sub(2)
                .and_then(|r| descriptor_slot(f, &i.srcs[r]))
                .is_some_and(|slot| !written.contains(&slot))
        })
        .collect()
}

/// A vector load whose result is the same for every lane that gives it the same address and
/// resource: buffer and global loads, and image loads and fetches without derivatives.
fn is_pure_load(inst: &Inst) -> bool {
    let n = inst.instr.name();
    match inst.instr.enc {
        Enc::Mubuf => n.starts_with("buffer_load"),
        Enc::Mtbuf => n.starts_with("tbuffer_load"),
        Enc::Flat => n.starts_with("global_load"),
        Enc::Mimg => {
            n.starts_with("image_load") || n == "image_get_resinfo" || is_sampled_load(inst)
        }
        _ => false,
    }
}

/// Where a value is guaranteed the same in every lane: all lanes of the wave, or the lanes an
/// EXEC value holds (what is left of the lanes outside it is an older value).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dom {
    Full,
    Exec(Val),
}

/// The lanes of `e` are all among those of `d`.
pub(super) fn covers(m: &Masks, d: Dom, e: Dom) -> bool {
    match (d, e) {
        (Dom::Full, _) => true,
        (Dom::Exec(s), Dom::Exec(x)) => narrows(m, x, s),
        (Dom::Exec(_), Dom::Full) => false,
    }
}

/// The smaller of two domains when one holds the other.
fn meet(m: &Masks, a: Dom, b: Dom) -> Option<Dom> {
    if covers(m, a, b) {
        Some(b)
    } else if covers(m, b, a) {
        Some(a)
    } else {
        None
    }
}

/// The lanes an instruction runs for: all of them under the entry EXEC or a constant all-ones
/// one, else the lanes of its EXEC value. `None` when it has no EXEC (or a partial constant).
pub(super) fn exec_dom(f: &Func, inst: &Inst) -> Option<Dom> {
    match inst.imps.iter().find(|(r, _)| *r == Reg::ExecLo)?.1 {
        Src::Const(c) => (c == u32::MAX).then_some(Dom::Full),
        Src::Val(x) => Some(match f.vals[x.0 as usize].def {
            ValDef::Arg => Dom::Full,
            _ => Dom::Exec(x),
        }),
        _ => None,
    }
}

/// The lane mask `a` is `b` or holds no lane `b` lacks: `Masks::within`, a copy, a phi of such
/// masks, an `s_and` (or `s_and_saveexec` / `v_cmpx`, with the EXEC before) one of whose
/// operands is such, an `s_andn2` whose first operand is, or a move back of the copy a
/// saveexec kept of such an EXEC.
fn exec_narrows(f: &Func, m: &Masks, a: Val, b: Val) -> bool {
    let mut walk = Walk {
        path: HashSet::default(),
        budget: 4096,
        dead: HashSet::default(),
    };
    narrows_in(f, m, a, b, &mut walk)
}

/// The state of one `exec_narrows` search.
struct Walk {
    /// The values on the way to the current one: reaching one again adds no lane.
    path: HashSet<Val>,
    budget: u32,
    /// The values already found not to narrow to the target. Only a `true` leans on the
    /// path (a cycle is assumed to hold), so a `false` holds on any other path too and a
    /// diamond of masks is walked once, not once per way in.
    dead: HashSet<Val>,
}

fn narrows_in(f: &Func, m: &Masks, a: Val, b: Val, w: &mut Walk) -> bool {
    if a == b {
        return true;
    }
    // a loop phi reaching itself on the way adds no lane
    if w.path.contains(&a) {
        return true;
    }
    if w.dead.contains(&a) {
        return false;
    }
    if w.budget == 0 {
        return false;
    }
    w.budget -= 1;
    w.path.insert(a);
    let ok = narrows_step(f, m, a, b, w);
    w.path.remove(&a);
    // a result cut short by the budget is not a proof of failure
    if !ok && w.budget > 0 {
        w.dead.insert(a);
    }
    ok
}

fn narrows_step(f: &Func, m: &Masks, a: Val, b: Val, w: &mut Walk) -> bool {
    let mut under = |s: Option<&Src>| match s {
        Some(Src::Val(x)) => narrows_in(f, m, *x, b, w),
        _ => false,
    };
    if let Some(n) = m.within.get(&a) {
        if under(Some(&Src::Val(*n))) {
            return true;
        }
    }
    let info = &f.vals[a.0 as usize];
    let ValDef::Inst { block, index } = info.def else {
        if let ValDef::Phi { block, index } = info.def {
            let args = &f.blocks[block].phis[index].args;
            return !args.is_empty() && args.iter().all(|(_, s)| under(Some(s)));
        }
        return false;
    };
    let i = &f.blocks[block].insts[index];
    let n = i.instr.name();
    let Some(k) = i.dsts.iter().position(|(_, v)| *v == a) else {
        return false;
    };
    let r = i.dsts[k].0;
    // the dword of a 64-bit operand this value is
    let hi = usize::from(matches!(r, Reg::ExecHi | Reg::VccHi) || (!is_exec(r) && k % 2 == 1));
    let operand = |o: usize| i.srcs.get(o).and_then(|d| d.get(hi).or(d.first()));
    let old_exec = || {
        let want = if hi == 1 { Reg::ExecHi } else { Reg::ExecLo };
        i.imps.iter().find(|(x, _)| *x == want).map(|(_, s)| s)
    };
    if n.starts_with("s_mov_b") {
        if let Some(Src::Val(x)) = operand(0) {
            // a move back of a saveexec's kept copy is the EXEC before it
            if let ValDef::Inst { block, index } = f.vals[x.0 as usize].def {
                let s = &f.blocks[block].insts[index];
                if s.instr.name().contains("saveexec") {
                    let copy: Vec<Val> = s
                        .dsts
                        .iter()
                        .filter(|(d, _)| !is_exec(*d) && *d != Reg::Scc)
                        .map(|&(_, v)| v)
                        .collect();
                    if copy.iter().position(|v| v == x) == Some(hi) {
                        let want = if hi == 1 { Reg::ExecHi } else { Reg::ExecLo };
                        return under(s.imps.iter().find(|(r, _)| *r == want).map(|(_, s)| s));
                    }
                }
            }
        }
        return under(operand(0));
    }
    if is_exec(r) && (n.starts_with("s_and_saveexec_b") || n.starts_with("v_cmpx_")) {
        return under(old_exec());
    }
    if n.starts_with("s_and_b") {
        return under(operand(0)) || under(operand(1));
    }
    if n.starts_with("s_andn2_b") {
        return under(operand(0));
    }
    false
}

/// Reverse uses for the lane-local copy proofs. Build once per analysis instead of
/// rescanning every instruction for every scalar reached by each first-lane read.
struct Readers(Vec<Vec<Reader>>);

enum Reader {
    Phi(Val),
    Branch(BlockId),
    Inst(BlockId, usize),
}

impl Readers {
    fn new(f: &Func) -> Self {
        let mut readers: Vec<Vec<Reader>> = (0..f.vals.len()).map(|_| Vec::new()).collect();
        let mut add = |s: Src, reader| {
            if let Src::Val(v) = s {
                readers[v.0 as usize].push(reader);
            }
        };
        for (b, blk) in f.blocks.iter().enumerate() {
            for p in &blk.phis {
                for (_, s) in &p.args {
                    add(*s, Reader::Phi(p.dst));
                }
            }
            if let Term::Branch { cond, .. } = &blk.term {
                for (_, s) in cond {
                    add(*s, Reader::Branch(b));
                }
            }
            for (k, i) in blk.insts.iter().enumerate() {
                for s in i.srcs.iter().flatten().chain(i.imps.iter().map(|(_, s)| s)) {
                    add(*s, Reader::Inst(b, k));
                }
            }
        }
        Self(readers)
    }

    /// The scalar `res` and every scalar or phi derived from it are read only
    /// by vector instructions running in lanes of `d`.
    fn within(&self, f: &Func, m: &Masks, res: Val, d: Dom) -> bool {
        self.within_blocks(f, m, res, d, &HashSet::default())
    }

    /// A branch in `branch_ok` runs only in the lanes of `d` too (`Lone::regions`).
    fn within_blocks(
        &self,
        f: &Func,
        m: &Masks,
        res: Val,
        d: Dom,
        branch_ok: &HashSet<BlockId>,
    ) -> bool {
        let mut seen = HashSet::default();
        let mut todo = vec![res];
        while let Some(v) = todo.pop() {
            if !seen.insert(v) {
                continue;
            }
            for reader in &self.0[v.0 as usize] {
                let i = match *reader {
                    Reader::Phi(dst) => {
                        todo.push(dst);
                        continue;
                    }
                    Reader::Branch(b) => {
                        if !branch_ok.contains(&b) {
                            return false;
                        }
                        continue;
                    }
                    Reader::Inst(b, k) => &f.blocks[b].insts[k],
                };
                match i.instr.enc {
                    // scalar code, a scalar load (an address or descriptor) included, gives
                    // per-invocation values to follow in turn
                    Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk => {
                        if i.dsts
                            .iter()
                            .any(|(r, _)| matches!(r, Reg::ExecLo | Reg::ExecHi))
                        {
                            return false;
                        }
                        todo.extend(i.dsts.iter().map(|&(_, x)| x));
                    }
                    Enc::Smem if !i.dsts.is_empty() && !is_store(i) => {
                        todo.extend(i.dsts.iter().map(|&(_, x)| x));
                    }
                    Enc::Vop1
                    | Enc::Vop2
                    | Enc::Vop3
                    | Enc::Vop3p
                    | Enc::Vopc
                    | Enc::Mubuf
                    | Enc::Mtbuf
                    | Enc::Mimg
                    | Enc::Ds
                    | Enc::Flat
                        // a lane outside EXEC writes nothing (a compare's bit there is 0)
                        if ![
                            "v_readlane",
                            "v_readfirstlane",
                            "v_writelane",
                            "v_permlane",
                            "v_cmpx",
                        ]
                        .iter()
                        .any(|p| i.instr.name().starts_with(p))
                            && i.dsts.iter().all(|(r, _)| !is_exec(*r))
                            && exec_dom(f, i).is_some_and(|e| match (d, e) {
                                (Dom::Full, _) => true,
                                (Dom::Exec(b), Dom::Exec(a)) => exec_narrows(f, m, a, b),
                                (Dom::Exec(_), Dom::Full) => false,
                            }) => {}
                    _ => return false,
                }
            }
        }
        true
    }
}

/// A `v_readfirstlane` under an EXEC that holds at most one lane of the wave is a copy when its
/// result is only read by lanes of that EXEC (`Readers::within`): that lane, if any, is the first
/// active one on any host subgroup width, and its own copy is the value it reads. The EXEC is
/// narrowed (`exec_narrows`, every dword in wave64) from a lone one (`under_lone_exec`). `ids`
/// and `group` are the launch's thread-id VGPRs (with their largest value) and workgroup size.
/// A branch may test the copy inside the region of a lane-wise skip on that EXEC: no other
/// invocation runs it, so none tests a first-lane read made with no lane.
pub(super) fn lone_lane_copies(
    f: &Func,
    m: &Masks,
    ids: &[(u16, u32)],
    group: [u32; 3],
    branches: &[Option<BranchKind>],
) -> Vec<usize> {
    let candidates: Vec<&Inst> = first_lane_reads(f, m).collect();
    if candidates.is_empty() {
        return Vec::new();
    }
    let full = super::dependence::full_values(f);
    let readers = Readers::new(f);
    let lone = Lone {
        f,
        m,
        ids,
        group,
        full: &full,
        pdom: OnceCell::new(),
    };
    candidates
        .into_iter()
        .filter_map(|inst| {
            let &(_, res) = inst.dsts.first()?;
            let written = lone.under_lone_exec(inst, LONE_DEPTH)?;
            let &(_, lo) = written.iter().find(|(r, _)| *r == Reg::ExecLo)?;
            readers
                .within_blocks(f, m, res, Dom::Exec(lo), &lone.regions(branches, &written))
                .then_some(inst.instr.at)
        })
        .collect()
}

/// A `v_readfirstlane` of a value every lane of an EXEC `d` holds the same of (`uniform_vals`),
/// run under an EXEC narrowed from `d`, is a copy when its result is only read by lanes of `d`
/// (`Readers::within`) or by branches inside the region of a lane-wise skip on its own EXEC: no
/// invocation outside that EXEC runs the branch, so none tests a first-lane read made with no
/// lane. The first active lane is one of `d`, and its own copy is the value every other active
/// lane holds.
pub(super) fn exec_lane_copies(
    f: &Func,
    m: &Masks,
    ids: &[(u16, u32)],
    group: [u32; 3],
    branches: &[Option<BranchKind>],
) -> Vec<usize> {
    let candidates: Vec<(&Inst, Val, Val)> = first_lane_reads(f, m)
        .filter_map(|inst| {
            let &(_, res) = inst.dsts.first()?;
            let Some(Src::Val(v)) = inst.srcs.first()?.first().copied() else {
                return None;
            };
            let (Some(Dom::Exec(d)), Some(Dom::Exec(e))) =
                (m.uniform_vals[v.0 as usize], exec_dom(f, inst))
            else {
                return None;
            };
            exec_narrows(f, m, e, d).then_some((inst, res, d))
        })
        .collect();
    if candidates.is_empty() {
        return Vec::new();
    }
    let full = super::dependence::full_values(f);
    let readers = Readers::new(f);
    let lone = Lone {
        f,
        m,
        ids,
        group,
        full: &full,
        pdom: OnceCell::new(),
    };
    candidates
        .into_iter()
        .filter_map(|(inst, res, d)| {
            let here = lone.execs(inst);
            (here.len() == if f.wave32 { 1 } else { 2 }
                && readers.within_blocks(f, m, res, Dom::Exec(d), &lone.regions(branches, &here)))
            .then_some(inst.instr.at)
        })
        .collect()
}

/// The `v_readfirstlane`s still taken to read the first active lane.
fn first_lane_reads<'a>(f: &'a Func, m: &'a Masks) -> impl Iterator<Item = &'a Inst> {
    f.blocks.iter().flat_map(|b| &b.insts).filter(|i| {
        m.lanes.get(&i.instr.at) == Some(&LaneUse::FirstLane)
            && i.instr.name() == "v_readfirstlane_b32"
    })
}

/// How many definitions `Lone` follows back from a read.
const LONE_DEPTH: u8 = 6;

/// Proofs that at most one lane of the wave is active (see `lone_lane_copies`).
struct Lone<'a> {
    f: &'a Func,
    m: &'a Masks,
    ids: &'a [(u16, u32)],
    group: [u32; 3],
    full: &'a [bool],
    /// `post_idoms` of `f`, computed once for every region asked.
    pdom: OnceCell<Vec<Option<BlockId>>>,
}

impl Lone<'_> {
    /// The EXEC values `i` runs under (one per dword).
    fn execs(&self, i: &Inst) -> Vec<(Reg, Val)> {
        i.imps
            .iter()
            .filter_map(|&(r, s)| match s {
                Src::Val(v) if is_exec(r) => Some((r, v)),
                _ => None,
            })
            .collect()
    }

    /// When `inst` runs under an EXEC narrowed from one written by `v_cmpx_eq`, or by
    /// `s_and_saveexec` / `s_and` of a `v_cmp_eq`, whose bit is set in one lane of the wave
    /// at most (`lone_compare`): the EXEC dwords written.
    fn under_lone_exec(&self, inst: &Inst, depth: u8) -> Option<Vec<(Reg, Val)>> {
        let f = self.f;
        let words = if f.wave32 { 1 } else { 2 };
        let here = self.execs(inst);
        if here.len() != words || depth == 0 {
            return None;
        }
        // every dword of the operand is written by one such compare
        let from_compare = |o: Option<&Vec<Src>>| {
            let Some(o) = o.filter(|o| o.len() == words) else {
                return false;
            };
            let defs: Vec<_> = o
                .iter()
                .map(|s| match s {
                    Src::Val(v) => match f.vals[v.0 as usize].def {
                        ValDef::Inst { block, index } => Some((block, index)),
                        _ => None,
                    },
                    _ => None,
                })
                .collect();
            match defs[0] {
                Some((b, k)) => {
                    defs.iter().all(|d| *d == Some((b, k)))
                        && self.lone_compare(&f.blocks[b].insts[k], depth - 1)
                }
                None => false,
            }
        };
        f.blocks.iter().flat_map(|b| &b.insts).find_map(|i| {
            let n = i.instr.name();
            if !(n.starts_with("v_cmpx_")
                || n.starts_with("s_and_saveexec_b")
                || n.starts_with("s_and_b"))
            {
                return None;
            }
            let written: Vec<(Reg, Val)> = i
                .dsts
                .iter()
                .copied()
                .filter(|(r, _)| is_exec(*r))
                .collect();
            if written.len() != words
                || !here.iter().all(|&(r, x)| {
                    written
                        .iter()
                        .any(|&(w, o)| w == r && exec_narrows(f, self.m, x, o))
                })
            {
                return None;
            }
            let lone = if n.starts_with("v_cmpx_") {
                self.lone_compare(i, depth - 1)
            } else if n.starts_with("s_and_saveexec_b") {
                from_compare(i.srcs.first())
            } else if n.starts_with("s_and_b") {
                from_compare(i.srcs.first()) || from_compare(i.srcs.get(1))
            } else {
                false
            };
            lone.then_some(written)
        })
    }

    /// An equality compare whose bit is set in one lane of the wave at most: of an id
    /// that tells the invocations apart (`distinct_id`) with a constant or a scalar, or of a
    /// flag only one lane can hold (`lone_flag`) with that constant.
    fn lone_compare(&self, c: &Inst, depth: u8) -> bool {
        let f = self.f;
        let i = &c.instr;
        let same = |s: &Src| match s {
            Src::Const(_) => true,
            Src::Val(v) => !matches!(f.vals[v.0 as usize].reg, Reg::V(_)) && !self.m.is_mask(*v),
            _ => false,
        };
        let ops: Vec<&Src> = c.srcs.iter().flatten().collect();
        let one_way = |a: &Src, b: &Src| {
            (self.distinct_id(a) && same(b))
                || matches!((a, b), (Src::Val(x), Src::Const(k)) if self.lone_flag(*x, *k, depth))
        };
        matches!(
            i.name(),
            "v_cmp_eq_u32" | "v_cmp_eq_i32" | "v_cmpx_eq_u32" | "v_cmpx_eq_i32"
        ) && i.dpp.is_none()
            && i.sdwa.is_none()
            && i.mods == Default::default()
            && ops.len() == 2
            && (one_way(ops[0], ops[1]) || one_way(ops[1], ops[0]))
    }

    /// The thread-id VGPR `s` holds, as it enters the program, with its largest value.
    fn thread_id(&self, s: &Src) -> Option<(u16, u32)> {
        let Src::Val(v) = s else { return None };
        let info = &self.f.vals[v.0 as usize];
        let Reg::V(r) = info.reg else { return None };
        matches!(info.def, ValDef::Arg)
            .then(|| self.ids.iter().copied().find(|&(a, _)| a == r))
            .flatten()
    }

    /// The group varies along no axis but `axes`.
    fn varies_only(&self, axes: &[u16]) -> bool {
        (0..3u16).all(|k| axes.contains(&k) || self.group[usize::from(k)] == 1)
    }

    /// `s` is different in every invocation of the workgroup: the thread id of its only axis
    /// of extent above 1, or `(y << k) + x` (`v_lshl_add_u32`, on every lane) of the thread
    /// ids of its only two such axes with `x` below `2^k` and the sum fitting in u32.
    fn distinct_id(&self, s: &Src) -> bool {
        if let Some((a, _)) = self.thread_id(s) {
            return self.varies_only(&[a]);
        }
        let Some(i) = self.def(s) else {
            return false;
        };
        if i.instr.name() != "v_lshl_add_u32"
            || i.instr.mods != Default::default()
            || !self.on_every_lane(i)
        {
            return false;
        }
        let ops: Vec<&Src> = i.srcs.iter().flatten().collect();
        let [hi, Src::Const(k), lo] = ops[..] else {
            return false;
        };
        match (self.thread_id(hi), self.thread_id(lo)) {
            (Some((y, ymax)), Some((x, xmax))) => {
                x != y
                    && *k < 32
                    && u64::from(xmax) < (1u64 << k)
                    && (u64::from(ymax) << k) + u64::from(xmax) <= u64::from(u32::MAX)
                    && self.varies_only(&[x, y])
            }
            _ => false,
        }
    }

    /// The instruction that writes `s`.
    fn def(&self, s: &Src) -> Option<&Inst> {
        let Src::Val(v) = s else { return None };
        match self.f.vals[v.0 as usize].def {
            ValDef::Inst { block, index } => Some(&self.f.blocks[block].insts[index]),
            _ => None,
        }
    }

    /// A vector instruction that runs on every lane of the wave: no old value survives.
    fn on_every_lane(&self, i: &Inst) -> bool {
        let execs = self.execs(i);
        !execs.is_empty() && execs.iter().all(|&(_, e)| self.full[e.0 as usize])
    }

    /// The VGPR value `v` is never `c` in any lane: a phi of such values, or a write of
    /// another constant on every lane, or under an EXEC whose left-out lanes keep such a value.
    fn never(&self, v: &Src, c: u32, depth: u8) -> bool {
        if depth == 0 {
            return false;
        }
        match v {
            Src::Const(k) => *k != c,
            Src::Val(x) => match self.f.vals[x.0 as usize].def {
                ValDef::Phi { block, index } => self.f.blocks[block].phis[index]
                    .args
                    .iter()
                    .all(|(_, a)| self.never(a, c, depth - 1)),
                ValDef::Inst { block, index } => {
                    let i = &self.f.blocks[block].insts[index];
                    i.instr.name() == "v_mov_b32"
                        && i.instr.mods == Default::default()
                        && matches!(i.srcs.first().and_then(|d| d.first()), Some(Src::Const(k)) if *k != c)
                        && (self.on_every_lane(i) || self.old_values_never(i, c, depth - 1))
                }
                ValDef::Arg => false,
            },
            _ => false,
        }
    }

    /// The old values of the VGPRs `i` writes (what its left-out lanes keep) are never `c`.
    fn old_values_never(&self, i: &Inst, c: u32, depth: u8) -> bool {
        let old: Vec<&Src> = i
            .imps
            .iter()
            .filter(|(r, _)| matches!(r, Reg::V(_)))
            .map(|(_, a)| a)
            .collect();
        !old.is_empty() && old.iter().all(|a| self.never(a, c, depth))
    }

    /// The blocks only lanes of the lone EXEC `written` run: the region of a `Lane` branch
    /// testing an EXEC narrowed from it (every dword), whose other side is the join it skips
    /// to or a block that ends the program.
    fn regions(&self, branches: &[Option<BranchKind>], written: &[(Reg, Val)]) -> HashSet<BlockId> {
        let f = self.f;
        let pdom = self.pdom.get_or_init(|| post_idoms(f));
        let mut out = HashSet::default();
        for (d, blk) in f.blocks.iter().enumerate() {
            let (
                Term::Branch {
                    cond, taken, fall, ..
                },
                Some(Some(BranchKind::Lane(t))),
            ) = (&blk.term, branches.get(d))
            else {
                continue;
            };
            let tests_lone = !t.vals.is_empty()
                && t.vals.len() == written.len()
                && t.vals.iter().all(|&v| {
                    let r = f.vals[v.0 as usize].reg;
                    is_exec(r)
                        && written
                            .iter()
                            .any(|&(w, o)| w == r && exec_narrows(f, self.m, v, o))
                })
                && cond.iter().all(|(r, _)| is_exec(*r));
            let (enter, skip) = if t.taken_when_set {
                (*taken, *fall)
            } else {
                (*fall, *taken)
            };
            // the skipping lanes rejoin after the region, or end there
            let join = pdom[d];
            if !tests_lone || !(join == Some(skip) || matches!(f.blocks[skip].term, Term::End)) {
                continue;
            }
            let mut stack = vec![enter];
            while let Some(b) = stack.pop() {
                if b == skip || Some(b) == join || !out.insert(b) {
                    continue;
                }
                stack.extend(f.blocks[b].succs());
            }
        }
        out
    }

    /// The block `b` can run again: it reaches one of its predecessors.
    fn in_cycle(&self, b: BlockId) -> bool {
        let f = self.f;
        let mut seen = HashSet::default();
        let mut stack = f.blocks[b].succs();
        while let Some(x) = stack.pop() {
            if x == b {
                return true;
            }
            if seen.insert(x) {
                stack.extend(f.blocks[x].succs());
            }
        }
        false
    }

    /// The VGPR value `v` is `c` in one lane of the wave at most: written under a lone
    /// EXEC (`under_lone_exec`) whose left-out lanes keep a value that is never `c`, or a phi,
    /// outside any cycle, of one such value and values never `c`.
    fn lone_flag(&self, v: Val, c: u32, depth: u8) -> bool {
        if depth == 0 || !matches!(self.f.vals[v.0 as usize].reg, Reg::V(_)) {
            return false;
        }
        match self.f.vals[v.0 as usize].def {
            // a phi in a cycle could gather a lane per iteration
            ValDef::Phi { block, .. } if self.in_cycle(block) => false,
            ValDef::Phi { block, index } => {
                let mut flags = 0;
                for (_, a) in &self.f.blocks[block].phis[index].args {
                    if self.never(a, c, depth - 1) {
                        continue;
                    }
                    match a {
                        Src::Val(x) if self.lone_flag(*x, c, depth - 1) => flags += 1,
                        _ => return false,
                    }
                }
                flags <= 1
            }
            ValDef::Inst { block, index } => {
                let i = &self.f.blocks[block].insts[index];
                i.dsts.len() == 1
                    && self.old_values_never(i, c, depth - 1)
                    && self.under_lone_exec(i, depth - 1).is_some()
            }
            ValDef::Arg => false,
        }
    }
}

/// The mask `s` is the same in every lane of `e`.
fn mask_uniform_over(f: &Func, m: &Masks, e: Dom, s: &Src) -> bool {
    match s {
        Src::Const(c) => *c == 0 || *c == u32::MAX,
        Src::Undef => true,
        Src::Val(x) => match m.uniform.get(x) {
            Some(None) => true,
            Some(Some(r)) => {
                let d = match f.vals[r.0 as usize].def {
                    ValDef::Arg => Dom::Full,
                    _ => Dom::Exec(*r),
                };
                covers(m, d, e)
            }
            None => false,
        },
        _ => false,
    }
}

/// Where each VGPR value is the same in every lane (by `Val`; `None`: not uniform): the
/// optimistic fixpoint of the rules of design item 1. A value that is not a VGPR is uniform
/// (scalar code is, once speculation is in) unless it is a mask.
pub(super) fn uniform_vals(
    f: &Func,
    m: &Masks,
    sections: &HashMap<usize, LaneUse>,
) -> Vec<Option<Dom>> {
    uniform_fixpoint(f, m, sections, false).0
}

/// Values that are the same in every lane of the loop that holds their definition, read inside
/// it: a lane-wise branch in a loop lets lanes leave at different iterations, so a value
/// defined there differs per lane for a reader after the loop (`uniform_vals` gives `None`),
/// but the lanes still active inside it are on the same iteration and ran the definition
/// together. A use is covered when it sits in every such loop its operands are defined in.
pub(super) struct LoopUniform {
    vals: Vec<Option<Dom>>,
    loops: Loops,
}

impl LoopUniform {
    pub(super) fn compute(f: &Func, m: &Masks, sections: &HashMap<usize, LaneUse>) -> Self {
        let (vals, loops) = uniform_fixpoint(f, m, sections, true);
        LoopUniform { vals, loops }
    }

    /// `v` read in block `at`, by an instruction running under `e`.
    pub(super) fn holds(&self, f: &Func, m: &Masks, v: Val, at: BlockId, e: Option<Dom>) -> bool {
        let Some(d) = self.vals[v.0 as usize] else {
            return false;
        };
        let ok = match f.vals[v.0 as usize].def {
            ValDef::Inst { block, .. } => def_visible(&self.loops, block, at),
            _ => true,
        };
        ok && match e {
            Some(e) => covers(m, d, e),
            None => d == Dom::Full,
        }
    }
}

/// A value defined in `def` is the same for the active lanes of every loop of a lane-wise
/// branch that holds `def`, read in `at`: `at` is in those loops too, and `def` is not in the
/// join after one of them.
fn def_visible(loops: &[(HashSet<BlockId>, HashSet<BlockId>)], def: BlockId, at: BlockId) -> bool {
    loops.iter().all(|(cycle, with_join)| {
        if !with_join.contains(&def) {
            true
        } else {
            cycle.contains(&def) && cycle.contains(&at)
        }
    })
}

/// `loose`: see `LoopUniform`. The second result is the loops of lane-wise branches.
fn uniform_fixpoint(
    f: &Func,
    m: &Masks,
    sections: &HashMap<usize, LaneUse>,
    loose: bool,
) -> (Vec<Option<Dom>>, Loops) {
    let (div_phis, div_all, _, loops) = divergent_blocks(f, m);
    let mut uni: Vec<Option<Dom>> = f
        .vals
        .iter()
        .enumerate()
        .map(|(n, info)| {
            (!m.masks.contains(&Val(n as u32)) && info.reg != Reg::Null).then_some(Dom::Full)
        })
        .collect();
    // stores before each load, per block
    let mut store_before: HashSet<(BlockId, usize)> = HashSet::default();
    for (b, blk) in f.blocks.iter().enumerate() {
        let mut stored = false;
        for (k, inst) in blk.insts.iter().enumerate() {
            if stored {
                store_before.insert((b, k));
            }
            stored |= is_store(inst);
        }
    }
    let lds_clean = clean_lds_reads(f, &[]);
    loop {
        let mut changed = false;
        for (n, info) in f.vals.iter().enumerate() {
            let Some(cur) = uni[n] else { continue };
            if !matches!(info.reg, Reg::V(_)) {
                continue;
            }
            let new = match info.def {
                ValDef::Arg => f.uniform_args.contains(&info.reg).then_some(Dom::Full),
                ValDef::Phi { block, index } => {
                    if div_phis.contains(&block) || div_all.contains(&block) {
                        None
                    } else {
                        let mut acc = Some(Dom::Full);
                        for (_, s) in &f.blocks[block].phis[index].args {
                            if let Src::Val(x) = s {
                                let seen_here = match f.vals[x.0 as usize].def {
                                    ValDef::Inst { block: bd, .. } if loose => {
                                        def_visible(&loops, bd, block)
                                    }
                                    _ => true,
                                };
                                acc = match (acc, uni[x.0 as usize]) {
                                    (Some(a), Some(d)) if seen_here => meet(m, a, d),
                                    _ => None,
                                };
                            }
                        }
                        acc
                    }
                }
                ValDef::Inst { block, index } => {
                    let inst = &f.blocks[block].insts[index];
                    // a reduction ran on every lane: they all keep the value they start with,
                    // its result
                    if let Some(LaneUse::WaveOut {
                        scan: Scan::Reduce, ..
                    }) = sections.get(&inst.instr.at)
                    {
                        continue;
                    }
                    // loose: a block of a loop is fine, the join after one is not
                    let region_ok = if loose {
                        def_visible(&loops, block, block)
                    } else {
                        !div_all.contains(&block)
                    };
                    inst_uniform(
                        f,
                        m,
                        inst,
                        &uni,
                        region_ok,
                        store_before.contains(&(block, index)),
                        lds_clean.contains(&(block, index)),
                        loose.then_some((&loops[..], block)),
                    )
                }
            };
            let new = new.and_then(|d| meet(m, cur, d));
            if new != Some(cur) {
                uni[n] = new;
                changed = true;
            }
        }
        if !changed {
            return (uni, loops);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn inst_uniform(
    f: &Func,
    m: &Masks,
    inst: &Inst,
    uni: &[Option<Dom>],
    region_ok: bool,
    after_store: bool,
    lds_clean: bool,
    // loose: the loops of lane-wise branches and the block of the instruction
    loose: Option<(&[LoopBlocks], BlockId)>,
) -> Option<Dom> {
    let i = &inst.instr;
    let n = i.name();
    if !region_ok || i.dpp.is_some() {
        return None;
    }
    let alu = matches!(
        i.enc,
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc
    );
    let load = is_pure_load(inst) || lds_clean;
    if (load && after_store)
        || !(alu || load)
        || n.starts_with("v_mbcnt")
        || n.starts_with("v_movrel")
        || n.starts_with("v_permlane")
        || n.starts_with("v_writelane")
        || n.starts_with("v_readlane")
    {
        return None;
    }
    // the result holds on the lanes the instruction runs for, whatever the others keep
    let e = exec_dom(f, inst)?;
    let mask_pos = takes_lane_mask(n).then(|| inst.srcs.len().saturating_sub(1));
    for (k, s) in inst.srcs.iter().enumerate() {
        for d in s {
            let Src::Val(x) = d else { continue };
            if m.masks.contains(x) {
                if mask_pos != Some(k)
                    || !(mask_uniform_over(f, m, e, d)
                        || carry_uniform_over(f, m, uni, e, *x, loose))
                {
                    return None;
                }
            } else if !uni[x.0 as usize].is_some_and(|d| covers(m, d, e)) {
                return None;
            } else if let (Some((loops, at)), ValDef::Inst { block, .. }) =
                (loose, f.vals[x.0 as usize].def)
            {
                if !def_visible(loops, block, at) {
                    return None;
                }
            }
        }
    }
    for (r, s) in &inst.imps {
        if let Src::Val(x) = s {
            if m.masks.contains(x)
                && !is_exec(*r)
                && !(mask_uniform_over(f, m, e, s) || carry_uniform_over(f, m, uni, e, *x, loose))
            {
                return None;
            }
        }
    }
    Some(e)
}

/// The carry (or borrow) mask `x` a vector add or subtract writes is the same in every lane
/// of `e`: each lane's bit comes from the same operands as its sum, so it is when the sum
/// (the VGPR the instruction writes with it, `uni`) is the same over a domain holding `e`.
/// A lane outside that domain writes no carry of its own, but `e` has none. A carry-in is
/// one of those operands: the sum's own check (`inst_uniform`) followed it already.
/// This is a structural operand proof, not an inference from equal sum values:
/// `inst_uniform` has no value-equality shortcuts, and carry-producing ALU instructions
/// cannot be reduction `WaveOut`s (the other uniform-result rule).
fn carry_uniform_over(
    f: &Func,
    m: &Masks,
    uni: &[Option<Dom>],
    e: Dom,
    x: Val,
    loose: Option<(&[LoopBlocks], BlockId)>,
) -> bool {
    let ValDef::Inst { block, index } = f.vals[x.0 as usize].def else {
        return false;
    };
    let p = &f.blocks[block].insts[index];
    let n = p.instr.name();
    let carry = [
        "v_add_co_",
        "v_sub_co_",
        "v_subrev_co_",
        "v_addc_",
        "v_subb_",
        "v_subbrev_",
    ]
    .iter()
    .any(|q| n.starts_with(q));
    if !carry {
        return false;
    }
    let Some(&(_, sum)) = p.dsts.iter().find(|(r, _)| matches!(r, Reg::V(_))) else {
        return false;
    };
    let visible = match loose {
        Some((loops, at)) => def_visible(loops, block, at),
        None => true,
    };
    visible && uni[sum.0 as usize].is_some_and(|d| covers(m, d, e))
}

/// What the writes a `v_readlane` of `lane` can see put in the slot, starting from the VGPR
/// value `from`: (a lane mask, a plain dword).
fn slot_kinds(f: &Func, m: &Masks, from: Val, lane: u8) -> (bool, bool) {
    let (mut mask, mut dword) = (false, false);
    let mut seen = HashSet::default();
    let mut work = vec![from];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        let mut follow = |s: &Src| {
            if let Src::Val(x) = s {
                work.push(*x);
            }
        };
        match f.vals[v.0 as usize].def {
            ValDef::Arg => {}
            ValDef::Phi { block, index } => {
                for (_, s) in &f.blocks[block].phis[index].args {
                    follow(s);
                }
            }
            ValDef::Inst { block, index } => {
                let inst = &f.blocks[block].insts[index];
                if inst.instr.name() != "v_writelane_b32" {
                    // a whole-wave section's temporary: what the read sees is no spilled scalar
                    return (true, true);
                }
                let written = inst.srcs.get(1).and_then(|s| s.first());
                if matches!(written, Some(Src::Const(c)) if lane_index(f, *c) == lane) {
                    let src = inst.srcs[0].first();
                    if matches!(src, Some(Src::Val(x)) if m.masks.contains(x)) {
                        mask = true;
                    } else {
                        dword = true;
                    }
                } else {
                    // another lane: this one keeps what the old value held
                    let reg = f.vals[v.0 as usize].reg;
                    for (r, s) in &inst.imps {
                        if *r == reg {
                            follow(s);
                        }
                    }
                }
            }
        }
    }
    (mask, dword)
}

/// A constant lane operand, as the hardware reads it.
fn lane_index(f: &Func, c: u32) -> u8 {
    (c & if f.wave32 { 31 } else { 63 }) as u8
}

/// The VGPRs that only spill SGPRs: every definition is `v_writelane` at a constant lane and
/// every read is `v_readlane` at a constant lane (and nothing else names them). Also the
/// results of the `v_readlane`s that give a lane mask back (spilled EXEC and VCC dwords): a
/// read that may see a mask or a plain dword depending on the path refuses the VGPR.
pub(super) fn slot_vgprs(
    f: &Func,
    m: &Masks,
    spans: &[(BlockId, usize, usize)],
) -> (HashSet<u16>, HashSet<Val>) {
    let (mut good, mut bad) = (HashSet::default(), HashSet::default());
    // (vgpr, lane, the value read, the result) of each `v_readlane` of a candidate
    let mut reads: Vec<(u16, u8, Val, Val)> = Vec::new();
    // (base, vgpr) of each VGPR a relative read (`v_movrels`) can reach above its base, and
    // the VGPRs that are entry values or written by any instruction
    let mut reached: Vec<(u16, u16)> = Vec::new();
    let mut written: HashSet<u16> = HashSet::default();
    let vgpr = |r: Reg| match r {
        Reg::V(k) => Some(k),
        _ => None,
    };
    let reg_of = |x: &Val| f.vals[x.0 as usize].reg;
    let lane_of = |inst: &Inst, k: usize| match inst.srcs.get(k).and_then(|s| s.first()) {
        Some(Src::Const(c)) => Some(lane_index(f, *c)),
        _ => None,
    };
    for &(r, _) in &f.args {
        bad.extend(vgpr(r));
        written.extend(vgpr(r));
    }
    for (b, blk) in f.blocks.iter().enumerate() {
        for (k, inst) in blk.insts.iter().enumerate() {
            let n = inst.instr.name();
            written.extend(inst.dsts.iter().filter_map(|d| vgpr(d.0)));
            // the temporaries of a whole-wave section: `slot_kinds` refuses a slot read that
            // can see one
            if spans
                .iter()
                .any(|&(sb, a, end)| sb == b && k > a && k < end)
            {
                continue;
            }
            if n == "v_writelane_b32" && lane_of(inst, 1).is_some() && inst.dsts.len() == 1 {
                // the scalar spilled is a plain dword or a lane mask, not a VGPR
                let src = inst.srcs[0].first();
                let is_vgpr = matches!(src, Some(Src::Val(x)) if vgpr(reg_of(x)).is_some());
                let k = vgpr(inst.dsts[0].0);
                match (k, is_vgpr) {
                    (Some(k), false) => {
                        good.insert(k);
                    }
                    _ => bad.extend(k),
                }
                // the old value of the slot is an implicit read of the same register
                for (r, _) in &inst.imps {
                    if vgpr(*r) != k {
                        bad.extend(vgpr(*r));
                    }
                }
                continue;
            }
            if let ("v_readlane_b32", Some(lane)) = (n, lane_of(inst, 1)) {
                if let Some(Src::Val(x)) = inst.srcs[0].first() {
                    if let Some(k) = vgpr(reg_of(x)) {
                        good.insert(k);
                        reads.extend(inst.dsts.first().map(|d| (k, lane, *x, d.1)));
                    }
                }
                bad.extend(inst.imps.iter().filter_map(|(r, _)| vgpr(*r)));
                bad.extend(inst.dsts.iter().filter_map(|d| vgpr(d.0)));
                continue;
            }
            bad.extend(inst.dsts.iter().filter_map(|d| vgpr(d.0)));
            // `v_movrels v, v[base]` reads `v[base + M0]`: the IR lists every VGPR above the
            // base, so whether a slot among them is in the array is decided below.
            let base = (n == "v_movrels_b32")
                .then(|| match inst.srcs.first().and_then(|w| w.first()) {
                    Some(Src::Val(x)) => vgpr(reg_of(x)),
                    _ => None,
                })
                .flatten();
            for k in inst.imps.iter().filter_map(|d| vgpr(d.0)) {
                let old_dst = inst.dsts.iter().any(|d| vgpr(d.0) == Some(k));
                if !old_dst && base.is_some_and(|b| k > b) {
                    reached.extend(base.map(|b| (b, k)));
                } else {
                    bad.insert(k);
                }
            }
            for s in inst.srcs.iter().flatten() {
                if let Src::Val(x) = s {
                    bad.extend(vgpr(reg_of(x)));
                }
            }
        }
    }
    // The array's length is not encoded. A slot above the base is taken to be outside it only
    // if it is read back as a slot (`v_readlane`) and either some VGPR between the two is
    // never written (the array ends there) or it is read at two lanes or more, as a spill
    // VGPR holding several scalars is. Otherwise it may be an element.
    bad.extend(reached.into_iter().filter_map(|(base, k)| {
        let mut lanes = reads.iter().filter(|r| r.0 == k).map(|r| r.1);
        let outside = lanes.next().is_some_and(|first| {
            lanes.any(|l| l != first) || (base + 1..k).any(|j| !written.contains(&j))
        });
        (!outside).then_some(k)
    }));
    let mut masks = Vec::new();
    for (k, lane, from, result) in reads {
        match slot_kinds(f, m, from, lane) {
            (true, true) => {
                bad.insert(k);
            }
            (true, false) => masks.push((k, result)),
            _ => {}
        }
    }
    let slots: HashSet<u16> = good.difference(&bad).copied().collect();
    let masks = masks
        .into_iter()
        .filter(|(k, _)| slots.contains(k))
        .map(|(_, v)| v)
        .collect();
    (slots, masks)
}

/// An EXEC word that is the wave's entry EXEC (or all ones). Save/restore sections remain the
/// responsibility of the reduction analysis.
fn exec_word_whole(f: &Func, s: Src) -> bool {
    match s {
        Src::Const(c) => c == u32::MAX,
        Src::Val(v) => matches!(f.vals[v.0 as usize].def, ValDef::Arg),
        _ => false,
    }
}

/// `v` is the entry value of an EXEC word, possibly saved to and restored from scalar registers
/// by moves and `s_*_saveexec` (the shape of a reconverging lane-wise branch). Phis, loops and
/// every other definition are not followed.
fn restored_entry_exec(f: &Func, v: Val, want: Reg, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    let info = f.vals[v.0 as usize];
    match info.def {
        // the entry value of the very half being restored, not of the other one
        ValDef::Arg => info.reg == want,
        ValDef::Inst { block, index } => {
            let inst = &f.blocks[block].insts[index];
            let n = inst.instr.name();
            let Some(k) = inst.dsts.iter().position(|&(_, d)| d == v) else {
                return false;
            };
            let is_exec = |r: Reg| matches!(r, Reg::ExecLo | Reg::ExecHi);
            if matches!(n, "s_mov_b32" | "s_mov_b64") {
                return match inst.srcs.first().and_then(|w| w.get(k)) {
                    Some(Src::Val(u)) => restored_entry_exec(f, *u, want, depth - 1),
                    _ => false,
                };
            }
            // `s_*_saveexec` writes the EXEC it read to its scalar destination.
            if n.contains("saveexec") && !is_exec(inst.dsts[k].0) {
                let words: Vec<_> = inst.imps.iter().filter(|(r, _)| is_exec(*r)).collect();
                return match words.get(k) {
                    Some((_, Src::Val(u))) => restored_entry_exec(f, *u, want, depth - 1),
                    _ => false,
                };
            }
            false
        }
        ValDef::Phi { .. } => false,
    }
}

/// `inst` runs with the entry EXEC, restored if need be: every lane of the wave is active and
/// reaches it.
fn exec_whole(f: &Func, inst: &Inst) -> bool {
    let exec: Vec<_> = inst
        .imps
        .iter()
        .filter(|(r, _)| matches!(r, Reg::ExecLo | Reg::ExecHi))
        .collect();
    exec.len() == if f.wave32 { 1 } else { 2 }
        && exec.iter().all(|(r, s)| match *s {
            Src::Const(c) => c == u32::MAX,
            Src::Val(v) => restored_entry_exec(f, v, *r, 64),
            _ => false,
        })
}

/// The meaning of a cross-lane-by-nature instruction under items 1-4, when it has one.
fn lane_use(
    f: &Func,
    m: &Masks,
    slots: &HashSet<u16>,
    inst: &Inst,
    eq_cmps: &[Vec<Src>],
    first_set: &HashSet<Val>,
    readers: &Readers,
) -> Option<LaneUse> {
    let i = &inst.instr;
    let n = i.name();
    if let Some(sel) = quad_sel(i) {
        return Some(LaneUse::Quad { sel });
    }
    if n == "ds_bpermute_b32" {
        return (!i.mem.gds && i.dpp.is_none()).then_some(LaneUse::Gather);
    }
    if n == "ds_swizzle_b32" {
        return (!i.mem.gds).then_some(LaneUse::Swizzle {
            offset: i.mem.offset as u16,
        });
    }
    if let Some(d) = i.dpp {
        let exec: Vec<_> = inst
            .imps
            .iter()
            .filter(|(r, _)| matches!(r, Reg::ExecLo | Reg::ExecHi))
            .collect();
        if n == "v_mov_b32"
            && d.kind == crate::shader::gfx10::DppKind::Dpp16
            && d.row_mask == 15
            && d.bank_mask == 15
            && !(d.src0_neg || d.src0_abs || d.src1_neg || d.src1_abs)
            && exec.len() == if f.wave32 { 1 } else { 2 }
            && exec.iter().all(|(_, s)| exec_word_whole(f, *s))
        {
            let row = if (0x100..=0x10f).contains(&d.ctrl) {
                Some(LaneUse::RowShl {
                    amount: (d.ctrl & 15) as u8,
                    zero: d.bound_ctrl,
                })
            } else if (0x110..=0x11f).contains(&d.ctrl) {
                Some(LaneUse::RowShift {
                    amount: (d.ctrl & 15) as u8,
                    zero: d.bound_ctrl,
                })
            } else if d.ctrl == 0x140 {
                Some(LaneUse::RowMirror)
            } else {
                None
            };
            if row.is_some() {
                return row;
            }
        }
        return None;
    }
    let src = |k: usize| inst.srcs.get(k).and_then(|v| v.first()).copied();
    if n == "v_mov_b32"
        && matches!(src(0), Some(Src::Val(v)) if m.masks.contains(&v)
            && m.uniform.get(&v) == Some(&None))
    {
        return Some(LaneUse::MaskDword);
    }
    // lane masks as data of a bitwise operation: the operation on the reassembled words
    if mask_bitwise(n).is_some() {
        if i.sdwa.is_some()
            || i.mods != Default::default()
            || !inst.srcs.iter().all(|s| s.len() == 1)
        {
            return None;
        }
        let mut half = None;
        for k in 0..inst.srcs.len() {
            if let Some(Src::Val(v)) = src(k).filter(|s| m.is_mask_src(s)) {
                let h = mask_half(f, m, v, &mut HashSet::default())?;
                if half.replace(h).is_some_and(|prev| prev != h) {
                    return None;
                }
            }
        }
        return half.map(|half| LaneUse::MaskWord { half });
    }
    if n == "v_mov_b32" && i.sdwa.is_none() && i.mods == Default::default() {
        if let Some(Src::Val(v)) = src(0) {
            if m.masks.contains(&v) {
                return mask_half(f, m, v, &mut HashSet::default())
                    .map(|half| LaneUse::MaskWord { half });
            }
        }
    }
    let lane_of = |s: Option<Src>| match s {
        Some(Src::Const(c)) => Some((c & if f.wave32 { 31 } else { 63 }) as u8),
        _ => None,
    };
    // the value is the same in every lane this instruction runs for
    let uniform = |s: Option<Src>| match s {
        // `v_readlane` has no EXEC: it reads the lane whatever is active, so every lane must
        // hold the value
        Some(Src::Val(v)) => match (m.uniform_vals[v.0 as usize], exec_dom(f, inst)) {
            (Some(d), Some(e)) => covers(m, d, e),
            (Some(Dom::Full), None) => true,
            _ => false,
        },
        Some(_) => true,
        None => false,
    };
    if n == "v_writelane_b32" {
        let k = match inst.dsts.first() {
            Some((Reg::V(k), _)) if slots.contains(k) => *k,
            Some(_)
                if i.sdwa.is_none()
                    && i.mods == Default::default()
                    && !matches!(src(0), Some(s) if m.is_mask_src(&s)) =>
            {
                if let Some(lane) = lane_of(src(1)) {
                    return Some(LaneUse::WriteLane { lane });
                }
                // a dynamic lane index has to come from an SGPR; a vector source is refused
                return match src(1) {
                    Some(Src::Val(v)) if matches!(f.vals[v.0 as usize].reg, Reg::S(_)) => {
                        Some(LaneUse::WriteLaneDyn)
                    }
                    _ => None,
                };
            }
            _ => return None,
        };
        return lane_of(src(1)).map(|lane| LaneUse::SlotWrite { vgpr: k, lane });
    }
    if n == "v_readlane_b32" {
        if let Some(Src::Val(v)) = src(0) {
            if let Reg::V(k) = f.vals[v.0 as usize].reg {
                if slots.contains(&k) {
                    return lane_of(src(1)).map(|lane| LaneUse::SlotRead { vgpr: k, lane });
                }
            }
        }
        if uniform(src(0)) {
            return Some(LaneUse::Copy);
        }
        if matches!(src(1), Some(Src::Val(v)) if first_set.contains(&v)) {
            return Some(LaneUse::ReadHostLane);
        }
        if let Some(lane) = lane_of(src(1)) {
            return Some(LaneUse::ReadLane { lane });
        }
        return matches!(src(1), Some(Src::Val(_))).then_some(LaneUse::ReadLaneDyn);
    }
    if matches!(
        n,
        "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_u64" | "s_cmp_lg_u64"
    ) {
        let eq = n.contains("_eq_");
        let zero = |k: usize| {
            inst.srcs
                .get(k)
                .is_some_and(|d| d.iter().all(|s| matches!(s, Src::Const(0))))
        };
        if mask_operand(m, inst, 0) && mask_operand(m, inst, 1) {
            return Some(LaneUse::MasksEqual { eq });
        }
        if (mask_operand(m, inst, 0) && zero(1)) || (zero(0) && mask_operand(m, inst, 1)) {
            return Some(LaneUse::MaskZero { eq });
        }
        return None;
    }
    if n.starts_with("s_bcnt1_i32_b") && mask_operand(m, inst, 0) {
        return Some(LaneUse::BallotCount);
    }
    if n.starts_with("s_ff1_i32_b") && mask_operand(m, inst, 0) {
        if inst
            .dsts
            .first()
            .is_some_and(|(_, v)| first_set.contains(v))
        {
            return Some(LaneUse::FirstSet);
        }
        return canonical_mask(f, m, inst).then_some(LaneUse::MaskFirst);
    }
    if n == "v_mbcnt_lo_u32_b32" || n == "v_mbcnt_hi_u32_b32" {
        if i.sdwa.is_some() || i.mods != Default::default() {
            return None;
        }
        let mut halves = [None; 2];
        for (k, half) in halves.iter_mut().enumerate() {
            match src(k) {
                Some(Src::Val(v)) if m.is_mask(v) && m.uniform.get(&v) != Some(&None) => {
                    match mask_half(f, m, v, &mut HashSet::default()) {
                        Some(h) => *half = Some(h),
                        None => return rank_use(f, m, inst),
                    }
                }
                Some(Src::Const(_) | Src::Val(_)) => {}
                _ => return None,
            }
        }
        if halves.iter().any(Option::is_some) {
            return Some(LaneUse::MbcntMask { halves });
        }
        // MBCNT reads this invocation's word and accumulator, not another lane's
        // registers. A numeric source (including a load or a varying VGPR) thus
        // needs no convergence proof. Only the boolean mask representation above
        // requires a collective to recover the word before this local operation.
        return Some(LaneUse::LaneIndex {
            hi: n == "v_mbcnt_hi_u32_b32",
        });
    }
    if n.starts_with("v_readfirstlane") {
        // Each lane's copy is its own register: right in every lane when every lane holds
        // the value, else only where the result is read by lanes of the domain that does.
        let held = match src(0) {
            Some(Src::Val(v)) => m.uniform_vals[v.0 as usize],
            _ => Some(Dom::Full),
        };
        if uniform(src(0))
            && match held {
                Some(Dom::Full) => true,
                Some(d) => inst
                    .dsts
                    .first()
                    .is_some_and(|&(_, r)| readers.within(f, m, r, d)),
                None => false,
            }
        {
            return Some(LaneUse::Copy);
        }
        let (Some(Src::Val(v)), Some((_, res))) = (src(0), inst.dsts.first()) else {
            return None;
        };
        let waterfall = eq_cmps
            .iter()
            .any(|s| s.contains(&Src::Val(v)) && s.contains(&Src::Val(*res)));
        return Some(if waterfall {
            LaneUse::Waterfall
        } else {
            LaneUse::FirstLane
        });
    }
    None
}

/// The operand lists of every `v_cmp_eq` / `v_cmpx_eq` (waterfall detection).
pub(super) fn eq_compares(f: &Func) -> Vec<Vec<Src>> {
    f.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|u| {
            let n = u.instr.name();
            n.starts_with("v_cmp_eq") || n.starts_with("v_cmpx_eq")
        })
        .map(|u| u.srcs.iter().flatten().copied().collect())
        .collect()
}

/// The compares that ask whether the lane is the first EXEC lets run, and the `s_ff1`
/// instructions read only by them (byte offsets): `v_cmp(x)_eq_{i32,u32}` of the first set bit
/// of the EXEC the compare runs under and the console lane index. In wave32 programs that is
/// `s_ff1_i32_b32(e)` against `v_mbcnt_lo_u32_b32(-1, 0)`; in wave64 programs
/// `s_ff1_i32_b64(e_lo, e_hi)` (the compare's own halves, in that order) against
/// `v_mbcnt_hi_u32_b32(-1, v_mbcnt_lo_u32_b32(-1, 0))` (`v_mbcnt_lo` alone stops at 32).
fn first_active_compares(f: &Func) -> (Vec<usize>, Vec<usize>) {
    let def = |s: &Src| match s {
        Src::Val(v) => match f.vals[v.0 as usize].def {
            ValDef::Inst { block, index } => Some((*v, &f.blocks[block].insts[index])),
            _ => None,
        },
        _ => None,
    };
    let mbcnt_lo = |mb: &Inst| {
        mb.instr.name() == "v_mbcnt_lo_u32_b32"
            && mb.srcs.len() == 2
            && mb.srcs[0].first() == Some(&Src::Const(u32::MAX))
            && mb.srcs[1].first() == Some(&Src::Const(0))
    };
    // (compare, its s_ff1 value, the s_ff1's offset)
    let mut pairs: Vec<(usize, Val, usize)> = Vec::new();
    for inst in f.blocks.iter().flat_map(|b| &b.insts) {
        let n = inst.instr.name();
        let eq = n.starts_with("v_cmp_eq_") || n.starts_with("v_cmpx_eq_");
        if !eq || !(n.contains("_i32") || n.contains("_u32")) || inst.instr.sdwa.is_some() {
            continue;
        }
        let exec = |r: Reg| inst.imps.iter().find(|(x, _)| *x == r).map(|p| p.1);
        let want: Option<Vec<Src>> = if f.wave32 {
            exec(Reg::ExecLo).map(|lo| vec![lo])
        } else {
            exec(Reg::ExecLo)
                .zip(exec(Reg::ExecHi))
                .map(|(lo, hi)| vec![lo, hi])
        };
        let [Some(a), Some(b)] = [0, 1].map(|k| inst.srcs.get(k).and_then(|d| d.first())) else {
            continue;
        };
        let pick = |x: &Src, y: &Src| {
            let (fv, ff1) = def(x)?;
            let (_, mb) = def(y)?;
            let ff1_ok = ff1.instr.name()
                == if f.wave32 {
                    "s_ff1_i32_b32"
                } else {
                    "s_ff1_i32_b64"
                }
                && ff1.srcs.first().map(Vec::as_slice) == want.as_deref();
            let mb_ok = if f.wave32 {
                mbcnt_lo(mb)
            } else {
                mb.instr.name() == "v_mbcnt_hi_u32_b32"
                    && mb.srcs.len() == 2
                    && mb.srcs[0].first() == Some(&Src::Const(u32::MAX))
                    && mb.srcs[1]
                        .first()
                        .and_then(def)
                        .is_some_and(|(_, lo)| mbcnt_lo(lo))
            };
            (ff1_ok && mb_ok).then_some((fv, ff1.instr.at))
        };
        if let Some((fv, at)) = pick(a, b).or_else(|| pick(b, a)) {
            pairs.push((inst.instr.at, fv, at));
        }
    }
    // a value read by anything else would still carry a host or console lane number: drop
    // such pairs until the rest only feed each other's compares
    loop {
        let ok: HashSet<usize> = pairs.iter().map(|p| p.0).collect();
        let before = pairs.len();
        pairs.retain(|(_, fv, _)| reaches_only(f, *fv, &ok));
        if pairs.len() == before {
            break;
        }
    }
    let unused: BTreeSet<usize> = pairs.iter().map(|p| p.2).collect();
    (
        pairs.iter().map(|p| p.0).collect(),
        unused.into_iter().collect(),
    )
}

/// Whether every read of `v` is an operand of one of the instructions at `ok`, or carries it
/// on without looking at it: the preserved old value of a register an instruction writes
/// (lanes EXEC leaves alone) or a phi, whose own results reach only such reads too.
fn reaches_only(f: &Func, v: Val, ok: &HashSet<usize>) -> bool {
    let mut work = vec![v];
    let mut seen = HashSet::default();
    while let Some(x) = work.pop() {
        if !seen.insert(x) {
            continue;
        }
        let me = Src::Val(x);
        for blk in &f.blocks {
            for p in &blk.phis {
                if p.args.iter().any(|(_, a)| *a == me) {
                    work.push(p.dst);
                }
            }
            for inst in &blk.insts {
                if inst.srcs.iter().flatten().any(|s| *s == me) && !ok.contains(&inst.instr.at) {
                    return false;
                }
                for (r, s) in &inst.imps {
                    if *s != me {
                        continue;
                    }
                    match inst.dsts.iter().find(|(d, _)| d == r) {
                        Some(&(_, d)) => work.push(d),
                        None => return false,
                    }
                }
            }
            if let Term::Branch { cond, .. } = &blk.term {
                if cond.iter().any(|(_, s)| *s == me) {
                    return false;
                }
            }
        }
        if work.len() + seen.len() > 64 {
            return false;
        }
    }
    true
}

/// The one-word mask operand of `inst` is the result of an `s_and_b32` with EXEC.
fn made_with_exec(f: &Func, inst: &Inst) -> bool {
    let Some([Src::Val(v)]) = inst.srcs.first().map(Vec::as_slice) else {
        return false;
    };
    let ValDef::Inst { block, index } = f.vals[v.0 as usize].def else {
        return false;
    };
    let and = &f.blocks[block].insts[index];
    and.instr.name() == "s_and_b32"
        && and
            .srcs
            .iter()
            .flatten()
            .any(|s| matches!(s, Src::Val(x) if f.vals[x.0 as usize].reg == Reg::ExecLo))
}

/// The bitwise operations whose lane-mask operands are read as data words: `and`, `or`, `xor`.
pub fn mask_bitwise(name: &str) -> Option<&'static str> {
    match name {
        "v_and_b32" | "v_and_or_b32" => Some("and"),
        "v_or_b32" | "v_or3_b32" => Some("or"),
        "v_xor_b32" | "v_xor3_b32" => Some("xor"),
        _ => None,
    }
}

/// The value an EXEC register holds after following scalar copies (`s_mov` from a register).
fn through_copies(f: &Func, mut s: Src) -> Src {
    while let Src::Val(v) = s {
        let ValDef::Inst { block, index } = f.vals[v.0 as usize].def else {
            break;
        };
        let i = &f.blocks[block].insts[index];
        match (i.instr.name(), i.srcs.first().map(Vec::as_slice)) {
            ("s_mov_b32" | "s_mov_b64", Some(&[next])) if i.dsts.len() == 1 => s = next,
            _ => break,
        }
    }
    s
}

/// `inst` reads, as its mask, a word `s_and` made (at `index` of `block`) with the value of
/// EXEC that `inst` runs under, however many copies and restores lie between: the same SSA
/// value, so the same lanes.
fn same_exec_value(
    f: &Func,
    inst: &Inst,
    block: BlockId,
    index: usize,
    k: usize,
    half: usize,
) -> bool {
    let and = &f.blocks[block].insts[index];
    if !matches!(and.instr.name(), "s_and_b32" | "s_and_b64") {
        return false;
    }
    let reg = if k == 0 { Reg::ExecLo } else { Reg::ExecHi };
    let now = inst.imps.iter().find(|(r, _)| *r == reg).map(|&(_, s)| s);
    let Some(now) = now.map(|s| through_copies(f, s)) else {
        return false;
    };
    and.srcs.iter().any(|o| {
        o.get(k - half).is_some_and(|s| {
            matches!(s, Src::Val(v) if f.vals[v.0 as usize].reg == reg)
                && through_copies(f, *s) == now
        })
    })
}

/// The mask operand of the instruction at `index` of block `b` holds no lane the current
/// EXEC lacks: each word (the first being of console half `half`) is EXEC itself, zero, or an `s_and` with EXEC made earlier in the
/// block with no EXEC write since.
fn within_current_exec(f: &Func, b: BlockId, index: usize, half: usize) -> bool {
    within_current_exec_at(f, b, index, half, 0)
}

/// `within_current_exec` of operand `operand`.
fn within_current_exec_at(f: &Func, b: BlockId, index: usize, half: usize, operand: usize) -> bool {
    let insts = &f.blocks[b].insts;
    let exec = |s: &Src, k: usize| {
        let want = if k == 0 { Reg::ExecLo } else { Reg::ExecHi };
        matches!(s, Src::Val(v) if f.vals[v.0 as usize].reg == want)
    };
    insts[index].srcs.get(operand).is_some_and(|words| {
        words.iter().enumerate().all(|(k, s)| {
            let k = k + half;
            if exec(s, k) || *s == Src::Const(0) {
                return true;
            }
            let Src::Val(v) = s else { return false };
            let ValDef::Inst { block, index: def } = f.vals[v.0 as usize].def else {
                return false;
            };
            if block != b || def >= index {
                return same_exec_value(f, &insts[index], block, def, k, half);
            }
            bounded_by_exec(f, b, def, index, k, half, 0)
        })
    })
}

/// The `s_and` at `def` of block `b` makes a word no lane the EXEC at `index` lacks is in: one
/// of its operands is EXEC, or is itself such a word made earlier, with no EXEC write since.
fn bounded_by_exec(
    f: &Func,
    b: BlockId,
    def: usize,
    index: usize,
    k: usize,
    half: usize,
    depth: usize,
) -> bool {
    let insts = &f.blocks[b].insts;
    let exec = |s: &Src| {
        let want = if k == 0 { Reg::ExecLo } else { Reg::ExecHi };
        matches!(s, Src::Val(v) if f.vals[v.0 as usize].reg == want)
    };
    let and = &insts[def];
    let no_exec_write = insts[def..index].iter().all(|i| {
        i.dsts
            .iter()
            .all(|(r, _)| !matches!(r, Reg::ExecLo | Reg::ExecHi))
    });
    let bounded = |s: &Src| {
        exec(s)
            || *s == Src::Const(0)
            || (depth < 6
                && matches!(s, Src::Val(v)
                    if matches!(f.vals[v.0 as usize].def,
                        ValDef::Inst { block, index: d } if block == b && d < def
                            && bounded_by_exec(f, b, d, index, k, half, depth + 1))))
    };
    let words = || and.srcs.iter().filter_map(|o| o.get(k - half));
    no_exec_write
        && match and.instr.name() {
            // a lane in the result is in both words, so one inside EXEC is enough
            "s_and_b32" | "s_and_b64" => words().any(bounded),
            // ... in one of the words, so each must be
            "s_or_b32" | "s_or_b64" | "s_xor_b32" | "s_xor_b64" => words().all(bounded),
            _ => false,
        }
}

/// Items 1-4 for every instruction that is cross-lane by nature: the `LaneUse`s found, by the
/// byte offset of the instruction.
pub(super) fn lane_uses(f: &Func, m: &Masks, slots: &HashSet<u16>) -> HashMap<usize, LaneUse> {
    let eq = eq_compares(f);
    let readers = Readers::new(f);
    // `s_ff1` of a mask whose result is only ever the lane of a `v_readlane`
    let reads = count_reads(f);
    let mut first_set = HashSet::default();
    for blk in &f.blocks {
        for inst in &blk.insts {
            if inst.instr.name().starts_with("s_ff1_i32_b") && mask_operand(m, inst, 0) {
                if let Some(&(_, v)) = inst.dsts.first() {
                    let n = reads.all.get(&v).copied().unwrap_or(0);
                    if n == reads.as_lane.get(&v).copied().unwrap_or(0) {
                        first_set.insert(v);
                    }
                }
            }
        }
    }
    let mut out = HashMap::default();
    let mut regions = None;
    let mut loop_uniform: Option<LoopUniform> = None;
    for (b, blk) in f.blocks.iter().enumerate() {
        for (index, inst) in blk.insts.iter().enumerate() {
            if let Some(mut u) = lane_use(f, m, slots, inst, &eq, &first_set, &readers) {
                // a read of a value the lanes of its loop agree on is a copy there
                if matches!(u, LaneUse::FirstLane)
                    && inst.instr.name().starts_with("v_readfirstlane")
                {
                    if let Some(Some(Src::Val(v))) = inst.srcs.first().map(|s| s.first().copied()) {
                        let lu = loop_uniform
                            .get_or_insert_with(|| LoopUniform::compute(f, m, &HashMap::default()));
                        // ... where only lanes that agree read the copy
                        let e = exec_dom(f, inst);
                        if lu.holds(f, m, v, b, e)
                            && (m.uniform_vals[v.0 as usize] == Some(Dom::Full)
                                || e.zip(inst.dsts.first())
                                    .is_some_and(|(e, &(_, r))| readers.within(f, m, r, e)))
                        {
                            u = LaneUse::Copy;
                        }
                    }
                }
                // Keep quad-local operations supported under lane-wise flow. These
                // region sets include the join to reject divergent phis; membership
                // alone does not make a quad source unavailable.
                // In lockstep every invocation is there to rebuild a mask word.
                if !(m.lockstep && matches!(u, LaneUse::MaskWord { .. }))
                    && matches!(
                        u,
                        LaneUse::RowShift { .. }
                            | LaneUse::RowShl { .. }
                            | LaneUse::RowMirror
                            | LaneUse::BallotCount
                            | LaneUse::MaskFirst
                            | LaneUse::MaskWord { .. }
                            | LaneUse::MbcntMask { .. }
                            | LaneUse::Swizzle { .. }
                            | LaneUse::Gather
                    )
                {
                    let (divergent, looping, inside, _) =
                        regions.get_or_insert_with(|| divergent_blocks(f, m));
                    // A swizzle after the join of a lane-wise branch whose EXEC was restored
                    // to the entry value runs on every lane, each with its own register.
                    let rejoined = matches!(u, LaneUse::Swizzle { .. })
                        && !inside.contains(&b)
                        && exec_whole(f, inst);
                    if (divergent.contains(&b) && !rejoined) || looping.contains(&b) {
                        // the exact words need the whole workgroup to converge here; a
                        // current-EXEC wave32 count can use its launch-checked subgroup rank
                        if let LaneUse::MbcntMask { halves } = u {
                            let local = match halves {
                                [Some(half), None]
                                    if within_current_exec(f, b, index, usize::from(half)) =>
                                {
                                    LaneUse::ExecMbcnt { half }
                                }
                                _ => u,
                            };
                            out.insert(inst.instr.at, rank_use(f, m, inst).unwrap_or(local));
                        }
                        if u == LaneUse::BallotCount && f.wave32 && made_with_exec(f, inst) {
                            out.insert(inst.instr.at, LaneUse::EarlyCount);
                            continue;
                        }
                        if let LaneUse::MaskWord { half } = u {
                            let masked: Vec<usize> = (0..inst.srcs.len())
                                .filter(|&j| {
                                    matches!(inst.srcs[j].first(), Some(Src::Val(v)) if m.masks.contains(v))
                                })
                                .collect();
                            let eligible = masked.first() == Some(&0)
                                || (mask_bitwise(inst.instr.name()).is_some()
                                    && !masked.is_empty());
                            if eligible
                                && masked.iter().all(|&j| {
                                    within_current_exec_at(f, b, index, usize::from(half), j)
                                })
                            {
                                out.insert(inst.instr.at, LaneUse::ExecMaskWord { half });
                            }
                        }
                        if u == LaneUse::MaskFirst && within_current_exec(f, b, index, 0) {
                            out.insert(inst.instr.at, LaneUse::ExecFirst);
                        }
                        if matches!(u, LaneUse::BallotCount | LaneUse::Gather) {
                            out.insert(inst.instr.at, u);
                        }
                        continue;
                    }
                }
                out.insert(inst.instr.at, u);
            }
        }
    }
    let (compares, unused) = first_active_compares(f);
    out.extend(compares.into_iter().map(|at| (at, LaneUse::FirstActive)));
    out.extend(unused.into_iter().map(|at| (at, LaneUse::Unused)));
    out
}

/// Where the lanes an EXEC (or a mask built from it) holds come from, in a pixel program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecClass {
    /// Narrower than the entry EXEC: only the live (covered, not demoted) lanes. Host helper
    /// invocations are outside it.
    Exact,
    /// Built by `s_wqm`: every lane of a quad with a live lane, helpers included. The host
    /// helpers (`MaximallyReconvergesKHR`) are those lanes.
    Wqm,
    /// Neither is proved.
    Unknown,
}

fn join(a: Option<ExecClass>, b: Option<ExecClass>) -> Option<ExecClass> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(x), Some(y)) if x == y => Some(x),
        _ => Some(ExecClass::Unknown),
    }
}

/// A mask word negated by NOT or XOR with all ones. This alone proves no EXEC
/// class: its bits outside the original quad domain may now be set.
fn complemented_word(f: &Func, s: Src) -> Option<Src> {
    let Src::Val(v) = s else { return None };
    let ValDef::Inst { block, index } = f.vals[v.0 as usize].def else {
        return None;
    };
    let i = &f.blocks[block].insts[index];
    let word = i.dsts.iter().position(|&(_, dst)| dst == v)?;
    let a = *i.srcs.first()?.get(word)?;
    match i.instr.name() {
        "s_not_b32" | "s_not_b64" => Some(a),
        "s_xor_b32" | "s_xor_b64" => {
            let b = *i.srcs.get(1)?.get(word)?;
            match (a, b) {
                (Src::Const(u32::MAX), s) | (s, Src::Const(u32::MAX)) => Some(s),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The class of every mask dword that is an EXEC value, a copy of one, or a lane compare made
/// under one. Optimistic fixpoint: a value starts unknown to the pass and only moves up.
pub(super) fn exec_classes(f: &Func, m: &Masks) -> HashMap<Val, ExecClass> {
    use ExecClass::*;
    let mut out: HashMap<Val, ExecClass> = HashMap::default();
    for &(r, v) in &f.args {
        out.insert(v, if is_exec(r) { Exact } else { Unknown });
    }
    // `None`: a constant (neutral) or a mask value the pass has not reached yet
    let class = |out: &HashMap<Val, ExecClass>, s: &Src| -> Option<ExecClass> {
        match s {
            Src::Const(_) | Src::Undef => None,
            Src::Val(v) => match out.get(v) {
                Some(c) => Some(*c),
                None if m.masks.contains(v)
                    && matches!(
                        f.vals[v.0 as usize].def,
                        ValDef::Inst { .. } | ValDef::Phi { .. }
                    ) =>
                {
                    None
                }
                None => Some(Unknown),
            },
            _ => Some(Unknown),
        }
    };
    loop {
        let mut changed = false;
        let mut set = |out: &mut HashMap<Val, ExecClass>, v: Val, c: Option<ExecClass>| {
            if let Some(c) = c {
                let n = join(out.get(&v).copied(), Some(c));
                if out.get(&v).copied() != n {
                    out.insert(v, n.unwrap());
                    changed = true;
                }
            }
        };
        for &b in &f.rpo {
            let blk = &f.blocks[b];
            for p in &blk.phis {
                if m.masks.contains(&p.dst) {
                    let c = p
                        .args
                        .iter()
                        .fold(None, |a, (_, s)| join(a, class(&out, s)));
                    set(&mut out, p.dst, c);
                }
            }
            for inst in &blk.insts {
                let exec = inst
                    .imps
                    .iter()
                    .find(|(r, _)| *r == Reg::ExecLo)
                    .map(|(_, s)| class(&out, s))
                    .unwrap_or(Some(Unknown));
                let Some(op) = super::mask_op_of(inst) else {
                    // a lane compare (or carry) under EXEC, and `v_cmpx`'s new EXEC
                    for &(r, v) in &inst.dsts {
                        if !matches!(r, Reg::V(_) | Reg::Scc) && m.masks.contains(&v) {
                            set(&mut out, v, exec);
                        }
                    }
                    continue;
                };
                let srcs: Vec<Option<ExecClass>> = super::mask_srcs(inst, op)
                    .map(|s| class(&out, &s))
                    .collect();
                let any = |c| srcs.contains(&Some(c));
                let all = |c| srcs.iter().all(|x| *x == Some(c) || x.is_none());
                let known = srcs.iter().any(Option::is_some);
                let result = if !known {
                    None
                } else {
                    Some(match op.bit {
                        super::Bit::Wqm => Wqm,
                        super::Bit::Mov => srcs.iter().fold(None, |a, c| join(a, *c)).unwrap(),
                        // Selecting zero adds no lanes. A nonzero constant or an undefined
                        // input cannot inherit the other operand's helper-lane policy.
                        super::Bit::Cselect
                            if inst
                                .srcs
                                .iter()
                                .flatten()
                                .all(|s| matches!(s, Src::Val(_) | Src::Const(0))) =>
                        {
                            srcs.iter().fold(None, |a, c| join(a, *c)).unwrap()
                        }
                        super::Bit::And if any(Exact) => Exact,
                        super::Bit::And if all(Wqm) => Wqm,
                        // The compiler also spells a & !b as AND(a, XOR(b, -1)) or
                        // AND(a, NOT(b)), including AND_SAVEEXEC. Both masks have the
                        // host's helper bits within a's proved quad domain. Intersecting
                        // with a removes every newly set bit outside that domain.
                        super::Bit::And
                            if any(Wqm)
                                && super::mask_srcs(inst, op).all(|s| {
                                    class(&out, &s) == Some(Wqm)
                                        || complemented_word(f, s)
                                            .is_some_and(|x| class(&out, &x) == Some(Wqm))
                                }) =>
                        {
                            Wqm
                        }
                        super::Bit::Or if all(Exact) => Exact,
                        super::Bit::Or if !any(Unknown) => Wqm,
                        // `a & !b` narrows `a`; `!a & b` narrows `b` (EXEC, the last source)
                        super::Bit::Andn2 if srcs[0] == Some(Exact) => Exact,
                        super::Bit::Andn1 if srcs.last() == Some(&Some(Exact)) => Exact,
                        // `a & !b` of two masks built under the same WQM state: the host
                        // computed both on its own helpers, and the result is a subset of lanes
                        // that all exist on both sides. An Exact `b` would not do: its helper
                        // bits are unspecified on the host.
                        super::Bit::Andn2 | super::Bit::Andn1
                            if srcs.iter().all(|c| *c == Some(Wqm)) =>
                        {
                            Wqm
                        }
                        _ => Unknown,
                    })
                };
                for &(r, v) in &inst.dsts {
                    if r == Reg::Scc || !m.masks.contains(&v) {
                        continue;
                    }
                    // `s_*_saveexec`: the SGPR gets the old EXEC, EXEC gets the result
                    if op.save && !op.wr && !is_exec(r) {
                        set(&mut out, v, exec);
                    } else {
                        set(&mut out, v, result);
                    }
                }
            }
        }
        if !changed {
            return out;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::ir::{build, EntryRegs};

    /// Masks that each AND the two before them: the paths to the first values double at every
    /// step. A value that is not among them is refused after one visit of each, not one per path.
    #[test]
    fn a_failed_narrowing_visits_each_mask_once() {
        let mut words = vec![0xbe86_0408u32]; // s_mov_b64 s[6:7], s[8:9]: the target
        for k in 0..40 {
            // s_and_b64 s[2:3], s[2:3], s[4:5] then s_and_b64 s[4:5], s[2:3], s[4:5]
            words.push(if k % 2 == 0 { 0x8702_0402 } else { 0x8704_0402 });
        }
        words.push(0xbf81_0000); // s_endpgm
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let regs = EntryRegs::new().with_sgprs(0..12).with_vgprs(0..4);
        let f = build(&code, 0, false, &regs).unwrap();
        let insts = &f.blocks[0].insts;
        let target = insts[0].dsts[0].1;
        let last = insts[40].dsts[0].1;
        let mut walk = Walk {
            path: HashSet::default(),
            budget: 4096,
            dead: HashSet::default(),
        };
        assert!(!narrows_in(&f, &Masks::default(), last, target, &mut walk));
        let used = 4096 - walk.budget;
        assert!(used <= 100, "{used} steps");
    }
}
