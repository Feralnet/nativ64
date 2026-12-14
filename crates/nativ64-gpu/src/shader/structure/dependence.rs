//! Wave-size dependence (`docs/shaders.md`, Wave64 on narrower subgroups): a subgroup
//! operation covers the invocations of one host subgroup, so on a host whose subgroups are
//! narrower than the program's wave, an operation misses some console lanes. A wider
//! subgroup mixes independent console waves. Wave-dependent operations require equal widths
//! or a proved workgroup-memory exchange between the two halves of a wave64.

use crate::fx::HashSet;

use super::uniform::{Dom, LaneUse};
use super::wave::{Scan, WaveOp};
use super::{post_idoms, takes_lane_mask, BranchKind, Masks, Structured};
use crate::shader::gfx10::Enc;
use crate::shader::ir::{Func, Inst, Reg, Src, Term, Val, ValDef};

/// The first operation whose result requires one host subgroup per console wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaveDependence {
    /// Byte offset of the instruction (of the block, for a branch).
    pub at: usize,
    /// What it does with the other lanes.
    pub what: &'static str,
}

/// The EXEC value `e` holds every lane of the wave: the entry one, or the all-ones one an
/// `s_or_saveexec ..., -1` sets (a whole-wave section).
fn whole_exec(f: &Func, e: Val) -> bool {
    match f.vals[e.0 as usize].def {
        ValDef::Arg => true,
        ValDef::Inst { block, index } => {
            let i = &f.blocks[block].insts[index];
            i.instr.name().starts_with("s_or_saveexec_b")
                && i.srcs
                    .first()
                    .is_some_and(|d| d.iter().all(|s| *s == Src::Const(u32::MAX)))
        }
        ValDef::Phi { .. } => false,
    }
}

/// The mask dword `v` has the same bit in every lane of the wave.
fn mask_wave_uniform(f: &Func, m: &Masks, v: Val) -> bool {
    match m.uniform.get(&v) {
        Some(None) => true,
        // uniform over the lanes of an EXEC value: that has to hold all of them
        Some(Some(e)) => whole_exec(f, *e),
        None => false,
    }
}

fn src_wave_uniform(f: &Func, m: &Masks, s: &Src) -> bool {
    match s {
        Src::Const(c) => *c == 0 || *c == u32::MAX,
        Src::Undef => true,
        Src::Val(v) => mask_wave_uniform(f, m, *v),
        _ => false,
    }
}

/// What `u` does with other lanes, unless its result is the same on every subgroup size.
/// Exhaustive, so that a new meaning has to be classified here.
fn needs_the_wave(f: &Func, m: &Masks, inst: &Inst, u: LaneUse) -> Option<&'static str> {
    match u {
        // the lane's own value, its own variables, its console index, or its quad (four
        // lanes of one subgroup on every host); `Copy` was proved uniform
        LaneUse::MaskDword
        | LaneUse::RowShift { .. }
        | LaneUse::RowShl { .. }
        | LaneUse::RowMirror
        | LaneUse::Copy
        | LaneUse::Waterfall
        | LaneUse::SlotWrite { .. }
        | LaneUse::WriteLane { .. }
        | LaneUse::WriteLaneDyn
        | LaneUse::SlotRead { .. }
        | LaneUse::LaneIndex { .. }
        | LaneUse::Quad { .. }
        | LaneUse::Swizzle { .. }
        // Console-addressed words are checked by `console_exchanges` at every
        // host width, even when it equals the wave width.
        | LaneUse::MbcntMask { .. } => None,
        // only feeds the section's results, which are classified below
        LaneUse::WaveSkip | LaneUse::Unused => None,
        LaneUse::FirstActive => Some("the first active lane"),
        LaneUse::MaskWord { .. } | LaneUse::ExecMaskWord { .. } => {
            Some("a mask dword copied to a VGPR")
        }
        LaneUse::BallotCount | LaneUse::EarlyCount => Some("a lane count of a mask"),
        LaneUse::ExecMbcnt { .. } => Some("a rank in a mask"),
        LaneUse::FirstSet | LaneUse::MaskFirst | LaneUse::ExecFirst => {
            Some("the first lane of a mask")
        }
        LaneUse::FirstLane => Some("the first active lane"),
        LaneUse::Gather => Some("a gather of another lane"),
        LaneUse::ReadHostLane | LaneUse::ReadLane { .. } | LaneUse::ReadLaneDyn => Some("a read of another lane"),
        LaneUse::Rank => Some("a rank in a mask"),
        LaneUse::MaskZero { .. } | LaneUse::MasksEqual { .. } => {
            let uniform = inst
                .srcs
                .iter()
                .flatten()
                .all(|s| src_wave_uniform(f, m, s));
            (!uniform).then_some("a vote on a mask")
        }
        LaneUse::WaveOut { op, scan, leaf } => {
            // a minimum, maximum, and, or of one value every lane holds is that value on any
            // number of lanes (an exclusive scan is not: its first lane gets the identity)
            let same = op.idempotent()
                && scan != Scan::Exclusive
                && match m.uniform_vals[leaf.0 as usize] {
                    Some(Dom::Full) => true,
                    Some(Dom::Exec(e)) => whole_exec(f, e),
                    None => false,
                };
            (!same).then_some(match scan {
                Scan::Reduce => "a reduction over the wave",
                Scan::Inclusive | Scan::Exclusive => "a prefix scan over the wave",
            })
        }
    }
}

/// The EXEC values (and their scalar copies) that hold every lane of the wave: the entry
/// EXEC, a restore or move of one, the saved copy of one, an `s_or_saveexec ..., -1`, a phi of
/// them. Under such an EXEC a vector instruction writes every lane, so the old values of its
/// destination are never read.
pub(super) fn full_values(f: &Func) -> Vec<bool> {
    let mut full = vec![false; f.vals.len()];
    let is_full =
        |full: &[bool], a: Option<&Src>| matches!(a, Some(Src::Val(v)) if full[v.0 as usize]);
    loop {
        let mut changed = false;
        for (n, info) in f.vals.iter().enumerate() {
            if full[n] {
                continue;
            }
            let now = match info.def {
                ValDef::Arg => matches!(info.reg, Reg::ExecLo | Reg::ExecHi),
                ValDef::Phi { block, index } => {
                    let args = &f.blocks[block].phis[index].args;
                    !args.is_empty() && args.iter().all(|(_, a)| is_full(&full, Some(a)))
                }
                ValDef::Inst { block, index } => {
                    let i = &f.blocks[block].insts[index];
                    let name = i.instr.name();
                    let me = Val(n as u32);
                    let k = i.dsts.iter().position(|(_, v)| *v == me).unwrap_or(0);
                    if name.starts_with("s_mov_b") {
                        is_full(&full, i.srcs.first().and_then(|d| d.get(k)))
                    } else if name.contains("saveexec") {
                        if matches!(info.reg, Reg::ExecLo | Reg::ExecHi) {
                            name.starts_with("s_or_saveexec_b")
                                && i.srcs
                                    .first()
                                    .is_some_and(|d| d.iter().all(|s| *s == Src::Const(u32::MAX)))
                        } else {
                            // the saved copy: the old EXEC, dword k of the saved pair
                            let execs: Vec<&Src> = i
                                .imps
                                .iter()
                                .filter(|(r, _)| matches!(r, Reg::ExecLo | Reg::ExecHi))
                                .map(|(_, a)| a)
                                .collect();
                            is_full(&full, execs.get(k).copied())
                        }
                    } else {
                        false
                    }
                }
            };
            if now {
                full[n] = true;
                changed = true;
            }
        }
        if !changed {
            return full;
        }
    }
}

/// Whether an instruction combines lane-mask bits (a bitwise scalar operation, a select
/// between two masks): its result bit n is made of the operands' bit n alone.
fn bitwise_mask_op(i: &Inst) -> bool {
    let n = i.instr.name();
    matches!(i.instr.enc, Enc::Sop1 | Enc::Sop2)
        && [
            "s_mov_b",
            "s_and_",
            "s_or_",
            "s_xor_",
            "s_not_",
            "s_nand_",
            "s_nor_",
            "s_xnor_",
            "s_andn2_",
            "s_orn2_",
            "s_cselect_",
        ]
        .iter()
        .any(|p| n.starts_with(p))
}

/// The values whose every bit is the same in every lane of every wave: the entry EXEC, 0 and
/// -1, and bitwise combinations and phis of them. A uniform SGPR is not one: the 64-bit value
/// is the same in every lane, but its bit n is not. Used as a lane mask (`s_and vcc, exec,
/// s[2:3]`, the mask of a `v_cndmask`) it hands each lane its own bit.
fn lane_equal_values(f: &Func, s: &Structured) -> Vec<bool> {
    let mut le = vec![false; f.vals.len()];
    loop {
        let mut changed = false;
        let ok = |le: &[bool], a: &Src| match a {
            Src::Const(c) => *c == 0 || *c == u32::MAX,
            Src::Val(v) => le[v.0 as usize] || s.masks.is_mask(*v),
            Src::Undef => true,
            _ => false,
        };
        for (n, info) in f.vals.iter().enumerate() {
            if le[n] {
                continue;
            }
            let now = match info.def {
                ValDef::Arg => matches!(info.reg, Reg::ExecLo | Reg::ExecHi),
                ValDef::Phi { block, index } => {
                    let args = &f.blocks[block].phis[index].args;
                    !args.is_empty() && args.iter().all(|(_, a)| ok(&le, a))
                }
                ValDef::Inst { block, index } => {
                    let i = &f.blocks[block].insts[index];
                    bitwise_mask_op(i) && i.srcs.iter().flatten().all(|a| ok(&le, a))
                }
            };
            if now {
                le[n] = true;
                changed = true;
            }
        }
        if !changed {
            return le;
        }
    }
}

/// Blocks reached in workgroup-uniform control flow, including loop iterations. Wave-uniform
/// SGPRs and subgroup votes are insufficient: different console waves can skip a barrier or
/// run it a different number of times. Only constant-derived scalar ALU is proved here.
///
/// Start optimistically so constant-initialized scalar loop counters can be proved by
/// induction. Remove varying values and the regions their branches control to a fixpoint.
pub fn workgroup_flow(f: &Func, s: &Structured) -> Vec<bool> {
    // lockstep: the group is one wave and one subgroup, and it takes every branch together
    if s.masks.lockstep {
        return vec![true; f.blocks.len()];
    }
    workgroup_uniform(f, s).0
}

/// `workgroup_flow`, with the values every invocation of the workgroup holds the same of.
pub fn workgroup_uniform(f: &Func, s: &Structured) -> (Vec<bool>, Vec<bool>) {
    let pdom = post_idoms(f);
    let mut values = vec![true; f.vals.len()];
    let mut blocks = vec![true; f.blocks.len()];
    // An entry backedge has no distinct preheader from which to prove induction.
    blocks[f.entry] = f.blocks[f.entry].preds.is_empty();
    let mut phis = blocks.clone();
    let mut divergent = vec![false; f.blocks.len()];
    let lds_clean = super::uniform::clean_lds_reads(f, &s.thread_ids);
    let read_only = super::uniform::read_only_buffer_loads(f);
    let full = full_values(f);
    let lane_eq = lane_equal_values(f, s);
    loop {
        let mut changed = false;
        // What may feed a lane mask: 0, -1, or a lane mask / lane-equal value (a bit of an
        // arbitrary uniform scalar differs from lane to lane).
        let mask_source = |a: &Src| match a {
            Src::Val(v) => lane_eq[v.0 as usize] || s.masks.is_mask(*v),
            Src::Const(c) => *c == 0 || *c == u32::MAX,
            _ => false,
        };
        let uniform = |src: &Src, values: &[bool]| match src {
            Src::Const(_) => true,
            Src::Val(v) => values[v.0 as usize],
            _ => false,
        };
        for (n, info) in f.vals.iter().enumerate() {
            if !values[n] {
                continue;
            }
            let same = match info.def {
                // Entry EXEC is set for every invocation present. No entry SGPR or VGPR
                // is assumed workgroup-uniform without stage-specific provenance.
                ValDef::Arg => {
                    matches!(info.reg, Reg::ExecLo | Reg::ExecHi)
                        || matches!(info.reg, Reg::S(n) if s.uniform_sgprs.contains(&n))
                }
                ValDef::Phi { block, index } => {
                    phis[block]
                        && f.blocks[block].phis[index].args.iter().all(|(_, a)| {
                            uniform(a, &values)
                                && (!s.masks.is_mask(Val(n as u32)) || mask_source(a))
                        })
                }
                ValDef::Inst { block, index } => {
                    let i = &f.blocks[block].insts[index];
                    let name = i.instr.name();
                    let scalar_alu =
                        matches!(i.instr.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk)
                            && [
                                "s_mov",
                                "s_add",
                                "s_sub",
                                "s_mul",
                                "s_cmp",
                                "s_cselect",
                                "s_and",
                                "s_or",
                                "s_xor",
                                "s_not",
                                "s_lshl",
                                "s_lshr",
                                "s_ashr",
                                "s_min",
                                "s_max",
                                "s_bfe",
                                "s_bfm",
                                "s_abs",
                                "s_sext",
                                "s_nand",
                                "s_nor",
                                "s_xnor",
                                "s_pack",
                            ]
                            .iter()
                            .any(|p| name.starts_with(p));
                    // A scalar load of uniform operands: the console's scalar cache is not
                    // coherent with the program's own writes, so the value does not depend on
                    // which wave reads it.
                    let scalar_load = i.instr.enc == Enc::Smem
                        && (name.starts_with("s_load") || name.starts_with("s_buffer_load"));
                    // A vector operation of uniform operands under a uniform EXEC gives every
                    // invocation the same result: active ones compute it, the others keep an
                    // old value that is the same.
                    let cross_lane = i.instr.dpp.is_some()
                        || [
                            "v_readlane",
                            "v_mbcnt",
                            "v_writelane",
                            "v_permlane",
                            "v_movrel",
                            "v_cmpx",
                        ]
                        .iter()
                        .any(|p| name.starts_with(p));
                    // the mask operand of a select or carry: explicit (last source) or VCC
                    let lane_const = takes_lane_mask(name)
                        && (i.srcs.last().is_some_and(|d| !d.iter().all(&mask_source))
                            || i.imps.iter().any(|(r, a)| {
                                matches!(r, Reg::VccLo | Reg::VccHi) && !mask_source(a)
                            }));
                    let vector_alu = matches!(
                        i.instr.enc,
                        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc
                    ) && !cross_lane
                        && !lane_const;
                    let lds_read = lds_clean.contains(&(block, index))
                        || read_only.contains(&(block, index))
                        || super::uniform::is_sampled_load(i);
                    // A scalar operation writing a lane mask (VCC / EXEC, or a bitwise one on 64
                    // bits, a plain copy excepted: a pair of uniform dwords, a 64-bit address,
                    // stays uniform, and an operation that takes it as a mask checks it itself)
                    // combines its operands' bit n; so does any operation whose result is a
                    // mask, except a compare, whose bit n is that of the lane's own operands.
                    let mask_scalar = scalar_alu
                        && (i.dsts.iter().any(|(r, v)| {
                            s.masks.is_mask(*v)
                                || matches!(r, Reg::VccLo | Reg::VccHi | Reg::ExecLo | Reg::ExecHi)
                        }) || (name.ends_with("_b64")
                            && !name.starts_with("s_mov_")
                            && (bitwise_mask_op(i) || name.starts_with("s_bfm_"))));
                    let mask = mask_scalar || i.dsts.iter().any(|(_, v)| s.masks.is_mask(*v));
                    // the old value of a written VGPR is only read by the lanes EXEC leaves out:
                    // every EXEC dword it is masked by must hold the whole wave
                    let all_lanes = covers_the_wave(i, &full);
                    let old_ok = |r: &Reg, a: &Src, values: &[bool]| {
                        matches!(r, Reg::V(_)) && (all_lanes || matches!(a, Src::Undef))
                            || uniform(a, values)
                    };
                    // a saveexec's saved copy is the old EXEC, whatever the new one was made of
                    let saved_exec_only = name.contains("saveexec")
                        && !matches!(info.reg, Reg::ExecLo | Reg::ExecHi | Reg::Scc);
                    blocks[block]
                        && (scalar_alu || scalar_load || vector_alu || lds_read)
                        // a first-lane read of a value every lane holds is a copy
                        && match s.masks.lanes.get(&i.instr.at) {
                            None => true,
                            Some(LaneUse::Copy) => name == "v_readfirstlane_b32",
                            Some(_) => false,
                        }
                        && if saved_exec_only {
                            i.imps
                                .iter()
                                .filter(|(r, _)| matches!(r, Reg::ExecLo | Reg::ExecHi))
                                .all(|(_, a)| uniform(a, &values))
                        } else {
                            i.srcs.iter().flatten().all(|a| {
                                uniform(a, &values)
                                    // A constant or scalar mask's bits can differ across its lanes.
                                    && if mask_scalar {
                                        mask_source(a)
                                    } else {
                                        !mask
                                            || !matches!(a, Src::Const(c) if *c != 0 && *c != u32::MAX)
                                    }
                            }) && i.imps.iter().all(|(r, a)| {
                                old_ok(r, a, &values)
                                    && (!mask
                                        || !matches!(a, Src::Const(c) if *c != 0 && *c != u32::MAX))
                            })
                        }
                }
            };
            if !same {
                values[n] = false;
                changed = true;
            }
        }
        for (b, blk) in f.blocks.iter().enumerate() {
            let Term::Branch {
                cond, taken, fall, ..
            } = &blk.term
            else {
                continue;
            };
            if taken == fall {
                continue;
            }
            let same = match &s.branches[b] {
                // every invocation of the workgroup enters, or the group is one subgroup that
                // decides together
                Some(BranchKind::Enter(_)) => true,
                Some(BranchKind::Quad(_)) if s.single_group => true,
                Some(BranchKind::Lane(t) | BranchKind::Wave(t) | BranchKind::Quad(t)) => {
                    t.vals.iter().all(|v| values[v.0 as usize])
                }
                _ => cond.iter().all(|(_, a)| uniform(a, &values)),
            };
            // Uniformity only decreases; each varying branch's region needs one walk.
            if same || std::mem::replace(&mut divergent[b], true) {
                continue;
            }
            // The join reconverges execution, but its phis can select different inputs.
            if let Some(j) = pdom[b].filter(|&j| j < f.blocks.len()) {
                changed |= std::mem::replace(&mut phis[j], false);
            }
            let mut seen = vec![false; f.blocks.len()];
            let mut todo = blk.succs();
            while let Some(x) = todo.pop() {
                if Some(x) == pdom[b] || std::mem::replace(&mut seen[x], true) {
                    continue;
                }
                changed |= std::mem::replace(&mut blocks[x], false);
                changed |= std::mem::replace(&mut phis[x], false);
                todo.extend(f.blocks[x].succs());
            }
        }
        if !changed {
            return (blocks, values);
        }
    }
}

/// Whether a vector instruction runs on every lane of the wave: every EXEC dword it is masked
/// by holds the whole wave, so its destination's old value survives in no lane.
fn covers_the_wave(i: &Inst, full: &[bool]) -> bool {
    let mut execs = i
        .imps
        .iter()
        .filter(|(r, _)| matches!(r, Reg::ExecLo | Reg::ExecHi))
        .peekable();
    execs.peek().is_some()
        && execs.all(|(_, a)| match a {
            Src::Val(v) => full[v.0 as usize],
            Src::Const(c) => *c == u32::MAX,
            _ => false,
        })
}

/// The values every lane of a wave holds the same of: `values` (the same in every invocation
/// of the workgroup for the lanes that wrote it) with no VGPR written, on the way, under an
/// EXEC that leaves lanes their old value. A lane EXEC left out keeps that old value (or an
/// undefined one), which a copy in that lane would read instead of the first lane's.
fn same_in_every_lane(f: &Func, values: &[bool]) -> Vec<bool> {
    let full = full_values(f);
    let mut same = values.to_vec();
    let ok = |same: &[bool], a: &Src| match a {
        Src::Val(v) => same[v.0 as usize],
        _ => true,
    };
    loop {
        let mut changed = false;
        for (n, info) in f.vals.iter().enumerate() {
            if !same[n] {
                continue;
            }
            let now = match info.def {
                ValDef::Arg => true,
                ValDef::Phi { block, index } => f.blocks[block].phis[index]
                    .args
                    .iter()
                    .all(|(_, a)| ok(&same, a)),
                ValDef::Inst { block, index } => {
                    let i = &f.blocks[block].insts[index];
                    let vector = matches!(info.reg, Reg::V(_));
                    (!vector || covers_the_wave(i, &full))
                        && i.srcs.iter().flatten().all(|a| ok(&same, a))
                        // the old value of a wave-wide write is never read
                        && i.imps.iter().all(|(r, a)| {
                            matches!(r, Reg::ExecLo | Reg::ExecHi)
                                || (vector && matches!(r, Reg::V(_)))
                                || ok(&same, a)
                        })
                }
            };
            if !now {
                same[n] = false;
                changed = true;
            }
        }
        if !changed {
            return same;
        }
    }
}

/// A `v_readfirstlane` whose source every invocation of the workgroup holds the same value
/// of, in every lane, reads that value whichever lane is first: a copy, which needs no
/// exchange between the halves of a wave. A source written under a partial EXEC is not one:
/// the lanes left out keep their old value, which their copy would read. A copy's result is
/// uniform in turn, and may be what makes its own source uniform (a loop counter whose exit
/// test reads a scalar the first-lane read fed): the promotion starts from every first-lane
/// read taken as a copy and withdraws, to a fixed point, those whose source is then not the
/// same in every lane. What is left holds by induction over the execution: each read's source
/// was computed from earlier copies only. A read under an EXEC that holds at most one lane of
/// the workgroup is a copy too (`uniform::lone_lane_copies`), and one of a value its EXEC agrees
/// on (`uniform::exec_lane_copies`).
pub fn promote_uniform_first_lanes(f: &Func, s: &mut Structured) {
    let lone = super::uniform::lone_lane_copies(f, &s.masks, &s.thread_ids, s.group, &s.branches);
    for at in lone {
        s.masks.lanes.insert(at, LaneUse::Copy);
    }
    let held = super::uniform::exec_lane_copies(f, &s.masks, &s.thread_ids, s.group, &s.branches);
    for at in held {
        s.masks.lanes.insert(at, LaneUse::Copy);
    }
    let mut assumed: Vec<&Inst> = f
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| {
            s.masks.lanes.get(&i.instr.at) == Some(&LaneUse::FirstLane)
                && i.instr.name() == "v_readfirstlane_b32"
        })
        .collect();
    for i in &assumed {
        s.masks.lanes.insert(i.instr.at, LaneUse::Copy);
    }
    loop {
        let (_, values) = workgroup_uniform(f, s);
        let values = same_in_every_lane(f, &values);
        let (keep, withdraw): (Vec<&Inst>, Vec<&Inst>) = assumed.into_iter().partition(|i| {
            matches!(i.srcs.first().and_then(|a| a.first()),
                Some(Src::Val(v)) if values[v.0 as usize])
        });
        if withdraw.is_empty() {
            return;
        }
        for i in withdraw {
            s.masks.lanes.insert(i.instr.at, LaneUse::FirstLane);
        }
        assumed = keep;
    }
}

/// Whether the two 32-lane halves of a wave64 can exchange `inst` (meaning `u`) through
/// workgroup memory, provided every invocation of the workgroup reaches it.
fn exchangeable(f: &Func, s: &Structured, inst: &Inst, u: LaneUse) -> bool {
    let m = &s.masks;
    matches!(
        u,
        LaneUse::FirstLane
            | LaneUse::FirstActive
            | LaneUse::MaskFirst
            | LaneUse::ExecFirst
            | LaneUse::MaskWord { .. }
    ) || (u == LaneUse::BallotCount
        && ((inst.srcs[0].len() == 2 && super::uniform::canonical_mask_at(f, m, inst, 0))
            || super::uniform::mask_count_half(f, m, inst, false).is_some()))
        || matches!(u, LaneUse::WaveOut { op, .. }
            if !matches!(
                op,
                WaveOp::FAdd | WaveOp::FAdd16 | WaveOp::FMin | WaveOp::FMax
            )
                || s.ordered_reductions.contains_key(&inst.instr.at))
}

/// The blocks that hold an exchangeable wave dependence outside workgroup-uniform flow: a
/// region the exchange cannot meet every invocation of, as a barrier it holds could not.
pub fn unconverged_exchange_blocks(f: &Func, s: &Structured, flow: &[bool]) -> Vec<usize> {
    let mut out = Vec::new();
    for (b, blk) in f.blocks.iter().enumerate() {
        if flow[b] {
            continue;
        }
        let waits = blk.insts.iter().any(|inst| {
            s.masks.lanes.get(&inst.instr.at).is_some_and(|&u| {
                needs_the_wave(f, &s.masks, inst, u).is_some() && exchangeable(f, s, inst, u)
            })
        });
        if waits {
            out.push(b);
        }
    }
    out
}

/// The operations of `f` that need the whole wave in one subgroup, in block order, each with
/// whether the two 32-lane halves of a wave64 can exchange it through workgroup memory: a
/// first active lane, mask word/count/index, integer reduction/scan or branch vote in
/// workgroup-uniform control flow, so every invocation meets the same dynamic barriers.
fn dependences<'a>(
    f: &'a Func,
    s: &'a Structured,
    flow: Option<&'a [bool]>,
) -> impl Iterator<Item = (WaveDependence, bool)> + 'a {
    let m = &s.masks;
    f.blocks.iter().enumerate().flat_map(move |(b, blk)| {
        let mut found = Vec::new();
        for inst in &blk.insts {
            let at = inst.instr.at;
            let Some(&u) = m.lanes.get(&at) else {
                continue;
            };
            if let Some(what) = needs_the_wave(f, m, inst, u) {
                let exchangeable = exchangeable(f, s, inst, u);
                let exchange = exchangeable && flow.is_some_and(|flow| flow[b]);
                let what = if matches!(u, LaneUse::MaskFirst | LaneUse::ExecFirst) && !exchange {
                    "the first lane of a mask without proved workgroup convergence"
                } else {
                    what
                };
                found.push((WaveDependence { at, what }, exchange));
            }
        }
        // the 7a vote: the wave enters a region when any of its lanes does
        if let (Term::Branch { .. }, Some(Some(BranchKind::Wave(t)))) =
            (&blk.term, s.branches.get(b))
        {
            if !t.vals.iter().all(|&v| mask_wave_uniform(f, m, v)) {
                let what = "a wave-wide branch";
                found.push((
                    WaveDependence { at: blk.at, what },
                    flow.is_some_and(|flow| flow[b]),
                ));
            }
        }
        found
    })
}

/// The first operation of `f` that needs the whole wave in one subgroup, in block order.
pub fn wave_dependence(f: &Func, s: &Structured) -> Option<WaveDependence> {
    dependences(f, s, None).next().map(|(d, _)| d)
}

/// Every wave dependence has an exact lowering within a 32-lane part of a wider
/// host subgroup. Console-indexed elections still need their workgroup exchange:
/// host lane order is only a console lane order for host-composed graphics waves.
pub fn wave_by_halves(f: &Func, s: &Structured) -> bool {
    let indexed = s
        .masks
        .lanes
        .values()
        .any(|u| matches!(u, LaneUse::LaneIndex { .. }));
    dependences(f, s, None).all(|(d, _)| {
        d.what == "a wave-wide branch"
            || matches!(
                s.masks.lanes.get(&d.at),
                Some(LaneUse::WaveOut { op, scan: Scan::Reduce, .. }) if op.idempotent()
            )
            || matches!(
                s.masks.lanes.get(&d.at),
                Some(
                    LaneUse::FirstLane
                        | LaneUse::MaskFirst
                        | LaneUse::ExecFirst
                        | LaneUse::MaskWord { .. }
                        | LaneUse::BallotCount
                        | LaneUse::EarlyCount
                        | LaneUse::MaskZero { .. }
                        | LaneUse::MasksEqual { .. }
                )
            )
            || (!indexed
                && matches!(
                    s.masks.lanes.get(&d.at),
                    Some(LaneUse::FirstSet | LaneUse::ReadHostLane)
                ))
    })
}

/// Numeric mask words/indices and non-quad DS addressing use console lane order.
/// Even equal subgroup widths do not prove Vulkan's local-index-to-subgroup mapping.
/// Compute and mesh therefore exchange these values in converged workgroup flow.
pub fn console_exchanges(f: &Func, s: &Structured) -> Result<HashSet<usize>, WaveDependence> {
    let flow = workgroup_flow(f, s);
    let mut at = HashSet::default();
    for (b, blk) in f.blocks.iter().enumerate() {
        for i in &blk.insts {
            if matches!(
                s.masks.lanes.get(&i.instr.at),
                Some(
                    LaneUse::MaskFirst
                        | LaneUse::MaskWord { .. }
                        | LaneUse::Swizzle { .. }
                        | LaneUse::MbcntMask { .. }
                )
            ) || super::uniform::mask_count_half(f, &s.masks, i, false).is_some()
            {
                if !flow[b] {
                    return Err(WaveDependence {
                        at: i.instr.at,
                        what: if matches!(
                            s.masks.lanes.get(&i.instr.at),
                            Some(LaneUse::MbcntMask { .. })
                        ) {
                            "mbcnt mask reconstruction without proved workgroup convergence"
                        } else {
                            "console lane addressing without proved workgroup convergence"
                        },
                    });
                }
                at.insert(i.instr.at);
            }
        }
    }
    Ok(at)
}

/// The byte offsets of the wave-dependent operations of `f` when the two halves of its waves
/// can exchange all of them; otherwise the first one they cannot.
pub fn wave_exchanges(f: &Func, s: &Structured) -> Result<HashSet<usize>, WaveDependence> {
    if wave_dependence(f, s).is_none() {
        return Ok(HashSet::default());
    }
    let flow = workgroup_flow(f, s);
    dependences(f, s, Some(&flow))
        .map(|(mut d, exchange)| {
            if exchange {
                Ok(d.at)
            } else {
                d.what = match d.what {
                    "the first active lane" => {
                        "the first active lane without workgroup-uniform exchange control flow"
                    }
                    "a wave-wide branch" => {
                        "a wave-wide branch without workgroup-uniform exchange control flow"
                    }
                    what => what,
                };
                Err(d)
            }
        })
        .collect()
}
