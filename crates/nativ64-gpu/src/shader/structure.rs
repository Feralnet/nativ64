//! Structuring (`docs/shaders.md`, Structuring; chunk 5 of the G4 plan): turns the SSA `Func`
//! of a program, whose divergence lives in EXEC, into what a per-lane structured program
//! needs. Each SPIR-V invocation runs one console lane, so a wave-sized mask becomes one
//! boolean per invocation, and no SPIR-V is written here: this module only computes the
//! facts the emitter reads.
//!
//! 1. `type_masks`: which values are masks, and every use that crosses lanes.
//! 2. `Structured::branches`: a wave-wide test of a mask is a test of the lane's own bit;
//!    any other branch is uniform. A scalar a lane-skipped region leaves different on the two
//!    paths makes that branch a wave-wide one (`BranchKind::Wave`: the region runs when any lane
//!    enters it), unless the region stores, does an atomic or sends a message: then it is a
//!    `DivergentScalar` error.
//! 3. `Structured::guards`: every vector instruction is guarded by `active`; the guards a
//!    path-sensitive pass proves true (after `s_and_saveexec` + `s_cbranch_execz`) are
//!    `Guard::Proved`.
//! 4. `Structured::demotes`: the pixel discard pattern, marked at its `s_andn2 live, live, exec`.
//! 5. `Structured::tree`: the reducible CFG as Ramsey's tree (*Beyond Relooper*, JFP 2022).
//!    `Br` out of several `Block` / `Loop` levels is data (`depth`, and `forwards` on each
//!    construct it leaves): the emitter sets the `target` variable and each merge re-tests it.

use crate::fx::{HashMap, HashSet};
use std::collections::BTreeSet;
use std::fmt;

mod dependence;
mod lds;
mod lds_order;
mod quad_lane;
mod uniform;
mod wave;
pub use dependence::{
    console_exchanges, promote_uniform_first_lanes, unconverged_exchange_blocks, wave_by_halves,
    wave_dependence, wave_exchanges, workgroup_flow, WaveDependence,
};
pub use lds_order::lds_meetings;
pub(crate) use quad_lane::quad_lane_suffices;
use uniform::narrows;
pub use uniform::{mask_bitwise, mask_count_half, Dom, ExecClass, LaneUse};
pub use wave::{ordered_reduction, OrderedNode, OrderedReduction, Scan, WaveOp};

use super::gfx10::{Enc, Instr, Operand};
use super::ir::{dominators, BlockId, Func, Inst, Reg, Src, Term, Val, ValDef};

/// An instruction that reads across lanes (a use of a mask other than the allowed ones, or an
/// instruction that is cross-lane by nature: `v_readlane`, `v_mbcnt`, DPP...).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrossLane {
    /// Byte offset of the instruction.
    pub at: usize,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StructError {
    /// Needs the wave-operations chunk.
    CrossLane(CrossLane),
    /// A scalar the paths of a lane-wise branch define differently, read after their join
    /// (block at byte offset `at`).
    DivergentScalar {
        at: usize,
        reg: Reg,
        /// Byte offset of the first instruction of the block of the lane-wise branch.
        branch: usize,
    },
    /// The CFG has a loop with two entries; `at` is the block a retreating edge goes to.
    Irreducible { at: usize },
    /// The tree builder met a state its invariants rule out.
    Malformed(&'static str),
}

impl fmt::Display for StructError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CrossLane(c) => write!(f, "cross-lane use by {} at +{:#x}", c.name, c.at),
            Self::DivergentScalar { at, reg, branch } => write!(
                f,
                "scalar {reg} differs between the paths of the lane-wise branch of the block at \
                 +{branch:#x}, read at +{at:#x}"
            ),
            Self::Irreducible { at } => write!(f, "irreducible flow at +{at:#x}"),
            Self::Malformed(s) => write!(f, "malformed structure: {s}"),
        }
    }
}

impl std::error::Error for StructError {}

// ---------------------------------------------------------------------------------------
// 1. Mask typing

/// The bitwise operations on masks (and `s_wqm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bit {
    And,
    Or,
    Xor,
    Andn2,
    Andn1,
    Orn2,
    Nand,
    Nor,
    Xnor,
    Not,
    Mov,
    Cselect,
    Wqm,
}

#[derive(Clone, Copy)]
struct MaskOp {
    bit: Bit,
    /// `s_*_saveexec` and `s_*_wrexec`: reads EXEC and writes it.
    save: bool,
    /// `s_*_wrexec`: the destinations are the new EXEC twice (the SGPR, then EXEC), not the
    /// old EXEC then the new one.
    wr: bool,
    /// `s_mov_b32` in wave64: one dword of a mask moved on its own (the compiler shuffles the
    /// halves of a mask through registers). It is a mask only when its source is one; the
    /// dword keeps the console half it had.
    copy: bool,
}

/// The wave-sized scalar operation `i` is, when it is one of the mask operations.
fn mask_op(i: &Instr) -> Option<MaskOp> {
    if !matches!(i.enc, Enc::Sop1 | Enc::Sop2) {
        return None;
    }
    if !i.wave32 && i.name() == "s_mov_b32" && i.enc == Enc::Sop1 {
        return Some(MaskOp {
            bit: Bit::Mov,
            save: false,
            wr: false,
            copy: true,
        });
    }
    let n = i
        .name()
        .strip_suffix(if i.wave32 { "_b32" } else { "_b64" })?;
    let (n, save, wr) = match (n.strip_suffix("_saveexec"), n.strip_suffix("_wrexec")) {
        (Some(b), _) => (b, true, false),
        (_, Some(b)) => (b, true, true),
        _ => (n, false, false),
    };
    let bit = match n {
        "s_and" => Bit::And,
        "s_or" => Bit::Or,
        "s_xor" => Bit::Xor,
        "s_andn2" => Bit::Andn2,
        "s_andn1" if save => Bit::Andn1,
        "s_orn2" => Bit::Orn2,
        "s_nand" => Bit::Nand,
        "s_nor" => Bit::Nor,
        "s_xnor" => Bit::Xnor,
        "s_not" => Bit::Not,
        "s_mov" => Bit::Mov,
        "s_cselect" => Bit::Cselect,
        "s_wqm" => Bit::Wqm,
        _ => return None,
    };
    if save && matches!(bit, Bit::Not | Bit::Mov | Bit::Cselect | Bit::Wqm) {
        return None;
    }
    if wr && !matches!(bit, Bit::Andn1 | Bit::Andn2) {
        return None;
    }
    Some(MaskOp {
        bit,
        save,
        wr,
        copy: false,
    })
}

fn is_exec(r: Reg) -> bool {
    matches!(r, Reg::ExecLo | Reg::ExecHi)
}

pub(crate) fn is_vector(i: &Instr) -> bool {
    !matches!(
        i.enc,
        Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk | Enc::Sopp | Enc::Smem
    )
}

/// `mask_op` of an instruction: a dword move never writes EXEC (half an EXEC is not a mask the
/// typing follows).
fn mask_op_of(inst: &Inst) -> Option<MaskOp> {
    mask_op(&inst.instr).filter(|o| !o.copy || !inst.dsts.iter().any(|(r, _)| is_exec(*r)))
}

/// The destinations a mask operation defines (its SCC is not one of them).
fn mask_dsts(inst: &Inst) -> impl Iterator<Item = Val> + '_ {
    inst.dsts
        .iter()
        .filter(|(r, _)| *r != Reg::Scc)
        .map(|(_, v)| *v)
}

/// The sources a mask operation combines: its operands, and EXEC for `saveexec`.
fn mask_srcs<'a>(inst: &'a Inst, op: MaskOp) -> impl Iterator<Item = Src> + 'a {
    let imps = inst
        .imps
        .iter()
        .filter(move |(r, _)| op.save && is_exec(*r))
        .map(|(_, s)| *s);
    inst.srcs.iter().flatten().copied().chain(imps)
}

/// True for the vector instructions that read a mask per lane in their last source (or VCC).
pub(crate) fn takes_lane_mask(name: &str) -> bool {
    ["v_cndmask", "v_addc", "v_subb", "v_subbrev", "v_div_fmas"]
        .iter()
        .any(|p| name.starts_with(p))
        || (name.contains("_co_ci_"))
}

/// Instructions requiring lane-use classification. MBCNT is local for numeric
/// words, but abstract boolean masks need reconstruction before it can count bits.
pub fn cross_lane_by_nature(i: &Instr) -> bool {
    let n = i.name();
    i.dpp.is_some()
        || n.starts_with("v_readlane")
        || n.starts_with("v_readfirstlane")
        || n.starts_with("v_writelane")
        || n.starts_with("v_mbcnt")
        || n.starts_with("v_permlane")
        || n.starts_with("ds_swizzle")
        || n.starts_with("ds_permute")
        || n.starts_with("ds_bpermute")
}

/// The typing of the wave-sized values.
#[derive(Clone, Debug, Default)]
pub struct Masks {
    /// The mask dwords: each is the lane's own bit (a wave64 pair is two entries).
    pub masks: HashSet<Val>,
    /// An SCC defined by a mask operation holds "the result is not zero", which per lane is
    /// the bit of that result: SCC value -> the result dwords.
    pub scc_of: HashMap<Val, Vec<Val>>,
    /// Masks that are uniform over the lanes an EXEC value holds: the bit is the same in
    /// every lane where that EXEC (the entry here) is set. EXEC values are uniform over
    /// themselves, constants over any (`None`), and bitwise operations (and `s_cselect` on a
    /// scalar condition) of masks uniform over the same EXEC are too. A branch on one that is
    /// not an EXEC value (`vccz` of `exec & !(scc ? exec : 0)`) is wave-wide in the program
    /// and does not split the lanes that run on.
    pub uniform: HashMap<Val, Option<Val>>,
    /// An EXEC value that only narrows an earlier one (`v_cmpx`, `s_and_saveexec`, `and`):
    /// its lanes are among those of the earlier value.
    pub within: HashMap<Val, Val>,
    /// Every use that crosses lanes, in program order.
    pub cross_lane: Vec<CrossLane>,
    /// By `Val`: the lanes the value is the same in (everything that is not a mask or a VGPR
    /// counts as uniform over all of them).
    pub uniform_vals: Vec<Option<Dom>>,
    /// VGPRs that only spill SGPRs into lanes (`v_writelane` / `v_readlane` at constant lanes).
    pub slots: HashSet<u16>,
    /// The results of the `v_readlane`s of those that give a spilled lane mask back.
    pub slot_masks: HashSet<Val>,
    /// The wave instructions items 1-4 of the chunk 7 design give a meaning to, by the byte
    /// offset of the instruction. They are not in `cross_lane`.
    pub lanes: HashMap<usize, LaneUse>,
    /// Pixel programs: the provenance of each EXEC value and of the masks built from one.
    pub exec_class: HashMap<Val, uniform::ExecClass>,
    /// The program has an `s_wqm`: its EXEC may hold helper lanes.
    pub has_wqm: bool,
    /// Every branch is taken by the whole wave (`lockstep_masks`): no lane leaves the others,
    /// so mask words can be rebuilt anywhere.
    pub lockstep: bool,
}

impl Masks {
    /// The class of a mask operand; `Unknown` when it is not an EXEC-derived value.
    pub fn exec_class_of(&self, s: &Src) -> uniform::ExecClass {
        match s {
            Src::Val(v) => self.exec_class.get(v).copied(),
            _ => None,
        }
        .unwrap_or(uniform::ExecClass::Unknown)
    }

    /// The program needs one console wave per host subgroup and whole waves per group.
    pub fn needs_console_wave(&self) -> bool {
        self.lockstep || self.lanes.values().any(|u| *u == LaneUse::Rank)
    }

    pub fn is_mask(&self, v: Val) -> bool {
        self.masks.contains(&v)
    }

    /// The value is the same in every active lane.
    pub fn is_uniform(&self, v: Val) -> bool {
        self.uniform_vals
            .get(v.0 as usize)
            .is_some_and(Option::is_some)
    }

    /// A mask, or one of the constants 0 / -1.
    fn src_ok(&self, s: &Src) -> bool {
        match s {
            Src::Const(c) => *c == 0 || *c == u32::MAX,
            Src::Val(v) => self.masks.contains(v),
            Src::Undef => true,
            _ => false,
        }
    }

    /// What a mask operation may combine: `src_ok`, or a scalar that is not a mask, whose bit
    /// n is the bit of lane n (`s_and_b32 exec_lo, exec_lo, s5`).
    fn bit_src_ok(&self, s: &Src) -> bool {
        matches!(s, Src::Const(_) | Src::Val(_) | Src::Undef)
    }

    fn is_mask_src(&self, s: &Src) -> bool {
        matches!(s, Src::Val(v) if self.masks.contains(v))
    }
}

/// Types the masks of `f` (step 1).
///
/// A value is a mask when it is an entry EXEC, a destination of a vector instruction that is
/// not a VGPR (`v_cmp*`, carry-outs), or the result of a bitwise operation (`and`, `or`, `xor`,
/// `andn2`, `orn2`, `nand`, `nor`, `xnor`, `not`, `mov`, `cselect`, `wqm`, and their
/// `saveexec` forms) whose inputs are masks or the constants 0 / -1, or a phi of such values.
/// Typing starts optimistic and drops what its inputs refute, so loop-carried masks type.
pub fn type_masks(f: &Func) -> Masks {
    // what a mask slot gives back is a mask: typing it can type the operations on it, which
    // can type more spills, so the typing runs again with the new seeds until nothing moves
    let mut seeds = HashSet::default();
    for _ in 0..4 {
        let m = type_masks_numeric(f, &seeds);
        let more = m.slot_masks.clone();
        if more == seeds {
            return lockstep_masks(f, m);
        }
        seeds = more;
    }
    lockstep_masks(f, type_masks_numeric(f, &HashSet::default()))
}

/// A wave32 program whose lane-wise lowering refuses a mask read is typed again as one that
/// runs in lockstep: every branch is wave-wide (`structure`), so every invocation runs every
/// scalar instruction, as the console's one scalar unit does, and the vector instructions keep
/// their EXEC guard. The stage gate then asks for one console wave per host subgroup and group
/// (`Masks::needs_console_wave`). Kept only when nothing is left crossing lanes.
fn lockstep_masks(f: &Func, m: Masks) -> Masks {
    if !f.wave32 || m.cross_lane.is_empty() {
        return m;
    }
    let mut all = m.clone();
    all.lockstep = true;
    all.cross_lane.clear();
    classify_lanes(f, &mut all);
    if all.cross_lane.is_empty() {
        all
    } else {
        m
    }
}

/// `type_masks_with`, then again with the scalar selects of 0 / -1 on a plain scalar compare
/// typed as numbers (`numeric_selects`), when that typing still proves them so.
fn type_masks_numeric(f: &Func, seeds: &HashSet<Val>) -> Masks {
    let m = type_masks_with(f, seeds, &HashSet::default());
    let numeric = numeric_selects(f, &m);
    if numeric.is_empty() {
        return m;
    }
    let again = type_masks_with(f, seeds, &numeric);
    if numeric_selects(f, &again) == numeric {
        again
    } else {
        m
    }
}

/// The byte offsets of the `s_cselect` of the constants 0 and -1 whose condition is the SCC of
/// a scalar instruction that reads no mask (`s_cmp_eq_u32 s6, -1`): the same word in every
/// lane, 0 or all ones, so a number. Typed as a mask it is one bit per lane, and the scalar
/// uses that mean the whole word (`s_cmp_eq_u32 s, -1`; `s_and_b32 s, counter, s` feeding a
/// vector add) would read the bit. It is a number only when every read is of that kind: a
/// scalar compare, an `s_and_b32` with another number, or a value (not the condition) of a
/// `v_cndmask`. Any other read (a vector move, an `s_and` with EXEC) keeps it a mask, which
/// those reads rebuild exactly.
fn numeric_selects(f: &Func, m: &Masks) -> HashSet<usize> {
    // every read of a value: the reading instruction, or None for a phi or a branch
    let mut reads: HashMap<Val, Vec<Option<&Inst>>> = HashMap::default();
    for blk in &f.blocks {
        for p in &blk.phis {
            for (_, s) in &p.args {
                if let Src::Val(v) = s {
                    reads.entry(*v).or_default().push(None);
                }
            }
        }
        for inst in &blk.insts {
            for s in inst
                .srcs
                .iter()
                .flatten()
                .chain(inst.imps.iter().map(|(_, s)| s))
            {
                if let Src::Val(v) = s {
                    reads.entry(*v).or_default().push(Some(inst));
                }
            }
        }
        if let Term::Branch { cond, .. } = &blk.term {
            for (_, s) in cond {
                if let Src::Val(v) = s {
                    reads.entry(*v).or_default().push(None);
                }
            }
        }
    }
    let mut out = HashSet::default();
    for blk in &f.blocks {
        for inst in &blk.insts {
            if !matches!(
                mask_op_of(inst),
                Some(MaskOp {
                    bit: Bit::Cselect,
                    save: false,
                    ..
                })
            ) {
                continue;
            }
            let consts = inst
                .srcs
                .iter()
                .flatten()
                .all(|s| matches!(s, Src::Const(0) | Src::Const(u32::MAX)));
            let Some(&(_, Src::Val(scc))) = inst.imps.iter().find(|(r, _)| *r == Reg::Scc) else {
                continue;
            };
            let ValDef::Inst { block, index } = f.vals[scc.0 as usize].def else {
                continue;
            };
            let def = &f.blocks[block].insts[index];
            let plain = !is_vector(&def.instr)
                && mask_op_of(def).is_none()
                && !def
                    .srcs
                    .iter()
                    .flatten()
                    .chain(def.imps.iter().map(|(_, s)| s))
                    .any(|s| m.is_mask_src(s));
            let dsts: Vec<Val> = mask_dsts(inst).collect();
            let number_reads = dsts.iter().all(|d| {
                !is_exec(f.vals[d.0 as usize].reg)
                    && reads.get(d).is_none_or(|rs| {
                        rs.iter().all(|r| {
                            let Some(r) = r else { return false };
                            if r.instr.enc == Enc::Sopc {
                                return true;
                            }
                            if r.instr.name().starts_with("v_cndmask") {
                                // the third source, or an implicit VCC, is the lane condition
                                let is_d = |s: &Src| matches!(s, Src::Val(v) if v == d);
                                return !r.srcs.iter().skip(2).flatten().any(is_d)
                                    && !r.imps.iter().any(|(_, s)| is_d(s));
                            }
                            matches!(
                                mask_op_of(r),
                                Some(MaskOp {
                                    bit: Bit::And,
                                    save: false,
                                    ..
                                })
                            ) && r.srcs.iter().flatten().all(|s| match s {
                                Src::Val(v) => v == d || !m.masks.contains(v),
                                _ => false,
                            })
                        })
                    })
            });
            if consts && plain && number_reads && !dsts.is_empty() {
                out.insert(inst.instr.at);
            }
        }
    }
    out
}

fn type_masks_with(f: &Func, seeds: &HashSet<Val>, numeric: &HashSet<usize>) -> Masks {
    let mut m = Masks::default();
    m.masks.extend(seeds.iter().copied());
    // the values that are masks by what defines them, not by what they are made of
    let mut ground: HashSet<Val> = seeds.clone();
    for &(r, v) in &f.args {
        if is_exec(r) {
            m.masks.insert(v);
            ground.insert(v);
        }
    }
    enum Cand {
        Op(BlockId, usize, MaskOp),
        Phi(BlockId, usize),
    }
    let mut cands = Vec::new();
    for (b, blk) in f.blocks.iter().enumerate() {
        for (k, p) in blk.phis.iter().enumerate() {
            if !matches!(p.reg, Reg::V(_) | Reg::Scc | Reg::M0) {
                m.masks.insert(p.dst);
                cands.push(Cand::Phi(b, k));
            }
        }
        for (k, inst) in blk.insts.iter().enumerate() {
            if is_vector(&inst.instr) {
                if !cross_lane_by_nature(&inst.instr) {
                    for &(r, v) in &inst.dsts {
                        if !matches!(r, Reg::V(_)) {
                            m.masks.insert(v);
                            ground.insert(v);
                        }
                    }
                }
            } else if let Some(op) = mask_op_of(inst).filter(|_| !numeric.contains(&inst.instr.at))
            {
                m.masks.extend(mask_dsts(inst));
                cands.push(Cand::Op(b, k, op));
            }
        }
    }
    loop {
        let mut changed = false;
        for c in &cands {
            let (ok, dsts): (bool, Vec<Val>) = match *c {
                Cand::Phi(b, k) => {
                    let p = &f.blocks[b].phis[k];
                    let ok = p.args.iter().all(|(_, s)| m.src_ok(s))
                        && p.args.iter().any(|(_, s)| m.is_mask_src(s));
                    (ok, vec![p.dst])
                }
                Cand::Op(b, k, op) => {
                    let inst = &f.blocks[b].insts[k];
                    // a mask operation reads at least one mask; scalar bits are allowed beside it
                    let ok = mask_srcs(inst, op).all(|s| m.bit_src_ok(&s))
                        && (mask_srcs(inst, op).any(|s| m.is_mask_src(&s))
                            || (!op.copy && mask_srcs(inst, op).all(|s| m.src_ok(&s))));
                    (ok, mask_dsts(inst).collect())
                }
            };
            if !ok {
                for d in dsts {
                    changed |= m.masks.remove(&d);
                }
            }
        }
        if !changed {
            break;
        }
    }
    // The fixpoint above is optimistic, so a cycle of copies and phis of plain scalars (a loop
    // counter moved with `s_mov_b64` through a phi) keeps itself typed as a mask: each of them
    // reads "a mask" in the next. Only what is reached from a mask by what defines it, or
    // made of the constants 0 / -1, stays one.
    let optimistic = std::mem::replace(&mut m.masks, ground);
    let is_const = |s: &Src| matches!(s, Src::Const(0) | Src::Const(u32::MAX) | Src::Undef);
    loop {
        let mut changed = false;
        for c in &cands {
            let (ok, dsts): (bool, Vec<Val>) = match *c {
                Cand::Phi(b, k) => {
                    let p = &f.blocks[b].phis[k];
                    // the arguments are what the optimistic typing allows; one of them has to
                    // be grounded already
                    let ok = p.args.iter().all(|(_, s)| {
                        is_const(s) || matches!(s, Src::Val(v) if optimistic.contains(v))
                    }) && p.args.iter().any(|(_, s)| m.is_mask_src(s));
                    (ok, vec![p.dst])
                }
                Cand::Op(b, k, op) => {
                    let inst = &f.blocks[b].insts[k];
                    let ok = mask_srcs(inst, op).any(|s| m.is_mask_src(&s))
                        || (!op.copy && mask_srcs(inst, op).all(|s| is_const(&s)));
                    (ok, mask_dsts(inst).collect())
                }
            };
            if ok && dsts.iter().all(|d| optimistic.contains(d)) {
                for d in dsts {
                    changed |= m.masks.insert(d);
                }
            }
        }
        if !changed {
            break;
        }
    }
    for blk in &f.blocks {
        for inst in &blk.insts {
            if let Some(op) = mask_op_of(inst) {
                let dsts: Vec<Val> = mask_dsts(inst).collect();
                if let Some(&(_, scc)) = inst.dsts.iter().find(|(r, _)| *r == Reg::Scc) {
                    if dsts.iter().all(|d| m.masks.contains(d)) && !dsts.is_empty() {
                        // saveexec: the SCC is about the new EXEC, the dwords after the old one
                        let from = if op.save { dsts.len() / 2 } else { 0 };
                        m.scc_of.insert(scc, dsts[from..].to_vec());
                    }
                }
            }
        }
    }
    uniform_masks(f, &mut m);
    m.has_wqm = f
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| i.instr.name().starts_with("s_wqm_"));
    m.exec_class = uniform::exec_classes(f, &m);
    // a whole-wave section's temporaries may become spill slots afterwards (`slot_vgprs`);
    // the sections' reductions are uniform values (`uniform_vals`)
    let spans = wave::spans(f);
    (m.slots, m.slot_masks) = uniform::slot_vgprs(f, &m, &spans);
    let sections = wave::sections(f, &spans, &m.slots);
    m.uniform_vals = uniform::uniform_vals(f, &m, &sections);
    classify_lanes(f, &mut m);
    m
}

/// Fills `m.lanes` and `m.cross_lane`.
fn classify_lanes(f: &Func, m: &mut Masks) {
    let spans = wave::spans(f);
    let sections = wave::sections(f, &spans, &m.slots);
    m.lanes = uniform::lane_uses(f, m, &m.slots);
    // a whole-wave section the simulation understands replaces what the instructions in it
    // were taken for one by one
    m.lanes.extend(sections);
    for blk in &f.blocks {
        for inst in &blk.insts {
            if !f.wave32 && uniform::incoherent_mask_read(f, m, inst) {
                m.cross_lane.push(CrossLane {
                    at: inst.instr.at,
                    name: format!("{} (incoherent wave64 mask pair)", inst.instr.name()),
                });
            } else if let Some(name) = cross_lane_use(m, inst) {
                m.cross_lane.push(CrossLane {
                    at: inst.instr.at,
                    name: uniform::mask_use_refusal(f, m, inst).unwrap_or(name),
                });
            }
        }
    }
    if !f.wave32 {
        for blk in &f.blocks {
            if let Term::Branch { op, cond, .. } = &blk.term {
                let words: Vec<Src> = cond.iter().map(|(_, s)| *s).collect();
                let tested = if op.contains("scc") {
                    words
                        .first()
                        .and_then(|s| match s {
                            Src::Val(v) => m.scc_of.get(v),
                            _ => None,
                        })
                        .map(|v| v.iter().copied().map(Src::Val).collect())
                        .unwrap_or_default()
                } else {
                    words
                };
                if tested.iter().any(|s| m.is_mask_src(s))
                    && !uniform::coherent_mask_words(f, m, &tested)
                {
                    m.cross_lane.push(CrossLane {
                        at: blk.at,
                        name: format!("{op} (incoherent wave64 mask pair)"),
                    });
                }
            }
        }
    }
}

/// Fills `m.uniform`. Definitions dominate uses, so one pass in reverse post-order suffices;
/// a phi is never uniform (the lanes may reach it by different paths).
fn uniform_masks(f: &Func, m: &mut Masks) {
    for &(r, v) in &f.args {
        if is_exec(r) {
            m.uniform.insert(v, Some(v));
        }
    }
    // scalar copies of an EXEC value: restoring one gives back the same lanes
    let mut copy_of: HashMap<Val, (Reg, Val)> = HashMap::default();
    for &b in &f.rpo {
        for inst in &f.blocks[b].insts {
            let execs: Vec<Src> = inst
                .imps
                .iter()
                .filter(|(r, _)| is_exec(*r))
                .map(|(_, s)| *s)
                .collect();
            let name = inst.instr.name();
            if name.starts_with("s_mov_b") {
                for (k, &(r, v)) in inst.dsts.iter().enumerate() {
                    if is_exec(r) {
                        continue;
                    }
                    if let Some(&Src::Val(o)) = inst.srcs.first().and_then(|d| d.get(k)) {
                        if matches!(m.uniform.get(&o), Some(Some(e)) if *e == o) {
                            copy_of.insert(v, (f.vals[o.0 as usize].reg, o));
                        } else if let Some(&e) = copy_of.get(&o) {
                            copy_of.insert(v, e);
                        }
                    }
                }
            }
            // A wave64 restore needs both matching halves from the same EXEC write.
            // An isolated low-half restore cannot establish the lanes of the full wave.
            let restored = |reg| {
                let k = usize::from(reg == Reg::ExecHi);
                let Src::Val(c) = *inst.srcs.first()?.get(k)? else {
                    return None;
                };
                let &(origin, e) = copy_of.get(&c)?;
                (origin == reg).then_some(e)
            };
            let restore_pair = f.wave32
                || match (restored(Reg::ExecLo), restored(Reg::ExecHi)) {
                    (Some(lo), Some(hi)) => {
                        inst.dsts.iter().any(|(r, _)| *r == Reg::ExecHi)
                            && f.vals[lo.0 as usize].def == f.vals[hi.0 as usize].def
                    }
                    _ => false,
                };
            for &(r, v) in &inst.dsts {
                if is_exec(r) && m.masks.contains(&v) {
                    m.uniform.insert(v, Some(v));
                    let k = usize::from(r == Reg::ExecHi);
                    let old = if name.starts_with("v_cmpx")
                        || (name.contains("saveexec")
                            && (name.starts_with("s_and_") || name.starts_with("s_andn2_")))
                    {
                        execs.get(k).copied()
                    } else if name.starts_with("s_and_") || name.starts_with("s_andn2_") {
                        inst.srcs.first().and_then(|o| o.get(k)).copied()
                    } else if name.starts_with("s_mov_b") {
                        if restore_pair {
                            restored(r).map(Src::Val)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(Src::Val(o)) = old {
                        if matches!(m.uniform.get(&o), Some(Some(r)) if *r == o) {
                            m.within.insert(v, o);
                        }
                    }
                }
            }
            let Some(op) = mask_op_of(inst) else {
                continue;
            };
            let dsts: Vec<Val> = mask_dsts(inst).collect();
            // a select on SCC is uniform only when the SCC is: a scalar compare, not a mask
            let scc_ok = !inst.imps.iter().any(|(r, s)| {
                *r == Reg::Scc && matches!(s, Src::Val(v) if m.scc_of.contains_key(v))
            });
            let n = if op.save { execs.len() } else { dsts.len() };
            // `wrexec`: no destination is the old EXEC; the new one is handled above
            for k in 0..if op.wr { 0 } else { n } {
                let d = dsts[k];
                if !m.masks.contains(&d) || m.uniform.contains_key(&d) || !scc_ok {
                    continue;
                }
                // dword k of the inputs; the EXEC every non-constant one is uniform over
                let ins: Vec<Src> = if op.save {
                    vec![execs[k]]
                } else {
                    inst.srcs.iter().filter_map(|o| o.get(k).copied()).collect()
                };
                let mut over: Option<Val> = None;
                let mut ok = true;
                for s in ins {
                    match s {
                        Src::Const(c) if c == 0 || c == u32::MAX => {}
                        Src::Undef => {}
                        Src::Val(v) => match m.uniform.get(&v) {
                            Some(None) => {}
                            Some(Some(r)) => match over {
                                Some(o) if narrows(m, o, *r) => {}
                                Some(o) if !narrows(m, *r, o) => ok = false,
                                _ => over = Some(*r),
                            },
                            _ => ok = false,
                        },
                        _ => ok = false,
                    }
                }
                if ok {
                    m.uniform.insert(d, over);
                }
            }
        }
    }
}

/// The name under which `inst` crosses lanes, when it does.
pub fn cross_lane_use(m: &Masks, inst: &Inst) -> Option<String> {
    let i = &inst.instr;
    if m.lanes.contains_key(&i.at) {
        return None;
    }
    if i.dpp.is_some() {
        return Some(format!("{} (dpp)", i.name()));
    }
    if cross_lane_by_nature(i) {
        return Some(i.name().to_string());
    }
    let reads_mask = inst.srcs.iter().flatten().any(|s| m.is_mask_src(s));
    if !reads_mask {
        return None;
    }
    if let Some(op) = mask_op_of(inst) {
        // fine when it types: every input is a mask, a constant or a scalar bit
        return if mask_srcs(inst, op).all(|s| m.bit_src_ok(&s)) {
            None
        } else {
            Some(i.name().to_string())
        };
    }
    if is_vector(i) && takes_lane_mask(i.name()) {
        let n = inst.srcs.len();
        let others = inst.srcs[..n.saturating_sub(1)]
            .iter()
            .flatten()
            .any(|s| m.is_mask_src(s));
        if !others {
            return None;
        }
    }
    Some(i.name().to_string())
}

// ---------------------------------------------------------------------------------------
// 2. Branches

/// A wave-wide test of a mask, as a test of the lane's own bit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneTest {
    /// The mask dwords tested (a wave64 pair is one bit).
    pub vals: Vec<Val>,
    /// The branch is taken when the bit is set (`execnz`, `vccnz`, SCC 1) or clear.
    pub taken_when_set: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BranchKind {
    /// Same in every invocation.
    Uniform,
    Lane(LaneTest),
    /// A lane-wise test whose region defines scalars read after its join (a speculated scalar
    /// region): the wave runs the region when any lane enters it, so every invocation takes
    /// the branch on `any(bit)` and the region's scalar instructions run in all of them. Vector
    /// instructions inside stay guarded by `active`.
    Wave(LaneTest),
    /// A lane-wise branch made subgroup-wide so that implicit compute derivatives see complete
    /// quads: every invocation of the host subgroup takes it on `any(bit)` (exactly the
    /// console's EXEC branch semantics), and vector instructions inside stay guarded by
    /// `active`. No scalar differs at its join (it was a `Lane` branch), so each host subgroup
    /// decides alone and no exchange between the halves of a wave64 is needed (unlike `Wave`).
    Quad(LaneTest),
    /// A forward skip over a region (the branch jumps to its join) that every invocation of
    /// the workgroup enters: the branch is never taken, vector instructions inside stay
    /// guarded by `active`. Only where nothing after the join writes memory or waits, so the
    /// console waves that skipped (and just end) differ from the invocations that enter only
    /// by work nobody can see; it lets a barrier inside the region meet every invocation.
    Enter(LaneTest),
}

fn classify_branch(m: &Masks, op: &str, cond: &[(Reg, Src)]) -> BranchKind {
    let set = match op {
        "s_cbranch_execnz" | "s_cbranch_vccnz" | "s_cbranch_scc1" => true,
        "s_cbranch_execz" | "s_cbranch_vccz" | "s_cbranch_scc0" => false,
        _ => return BranchKind::Uniform,
    };
    let vals: Vec<Val> = if op.contains("scc") {
        match cond {
            [(_, Src::Val(v))] => m.scc_of.get(v).cloned().unwrap_or_default(),
            _ => vec![],
        }
    } else {
        let v: Vec<Val> = cond
            .iter()
            .filter_map(|(_, s)| match s {
                Src::Val(v) if m.is_mask(*v) => Some(*v),
                _ => None,
            })
            .collect();
        if v.len() == cond.len() {
            v
        } else {
            vec![]
        }
    };
    if vals.is_empty() {
        BranchKind::Uniform
    } else {
        BranchKind::Lane(LaneTest {
            vals,
            taken_when_set: set,
        })
    }
}

/// Immediate post-dominators (`None` when no path reaches an exit).
fn post_idoms(f: &Func) -> Vec<Option<BlockId>> {
    let n = f.blocks.len();
    let mut rsuccs: Vec<Vec<usize>> = vec![vec![]; n + 1];
    let mut rpreds: Vec<Vec<usize>> = vec![vec![]; n + 1];
    for (b, blk) in f.blocks.iter().enumerate() {
        let s = blk.succs();
        if s.is_empty() {
            rsuccs[n].push(b);
            rpreds[b].push(n);
        }
        for t in s {
            rsuccs[t].push(b);
            rpreds[b].push(t);
        }
    }
    let (_, idom) = dominators(n + 1, n, &rsuccs, &rpreds);
    (0..n).map(|b| idom[b]).collect()
}

/// The error for a scalar that the paths of a lane-wise branch leave different at their join.
///
/// A lane-wise branch whose region only has scalar instructions without side effects is
/// speculated instead (`BranchKind::Wave`).
fn divergent_scalar(
    f: &Func,
    m: &Masks,
    branches: &mut [Option<BranchKind>],
) -> Result<(), StructError> {
    let pdom = post_idoms(f);
    for d in 0..branches.len() {
        let Some(BranchKind::Lane(t)) = &branches[d] else {
            continue;
        };
        let t = t.clone();
        let exec_vals = |v: &Val| matches!(f.vals[v.0 as usize].reg, Reg::ExecLo | Reg::ExecHi);
        if t.vals
            .iter()
            .all(|v| m.uniform.contains_key(v) && !exec_vals(v))
        {
            continue;
        }
        let Some(j) = pdom[d].filter(|&j| j < f.blocks.len()) else {
            continue;
        };
        for p in &f.blocks[j].phis {
            let slot = matches!(p.reg, Reg::V(k) if m.slots.contains(&k));
            if (matches!(p.reg, Reg::V(_)) && !slot) || m.is_mask(p.dst) {
                continue;
            }
            let first = p.args.first().map(|(_, s)| *s);
            let differs = p.args.iter().any(|(_, s)| Some(*s) != first);
            let scc_bit = p.reg == Reg::Scc
                && p.args.iter().all(|(_, s)| match s {
                    Src::Val(v) => m.scc_of.contains_key(v),
                    Src::Const(_) | Src::Undef => true,
                    _ => false,
                });
            if differs && !scc_bit {
                if !region_is_speculable(f, d, j) {
                    return Err(StructError::DivergentScalar {
                        at: f.blocks[j].at,
                        reg: p.reg,
                        branch: f.blocks[d].at,
                    });
                }
                branches[d] = Some(BranchKind::Wave(t));
                break;
            }
        }
    }
    Ok(())
}

/// True when the scalar instructions between the branch of block `d` and its join `j` can run
/// in invocations that did not enter the region: no scalar store, atomic or message.
fn region_is_speculable(f: &Func, d: BlockId, j: BlockId) -> bool {
    let mut seen = HashSet::default();
    let mut stack = f.blocks[d].succs();
    while let Some(b) = stack.pop() {
        if b == j || b == d || !seen.insert(b) {
            continue;
        }
        let effect = f.blocks[b].insts.iter().any(|i| {
            let n = i.instr.name();
            ["s_store", "s_buffer_store", "s_atomic", "s_buffer_atomic"]
                .iter()
                .any(|p| n.starts_with(p))
                || matches!(n, "s_sendmsg" | "s_sendmsghalt" | "s_trap" | "s_dcache_wb")
        });
        if effect {
            return false;
        }
        stack.extend(f.blocks[b].succs());
    }
    true
}

/// True for the image instructions the emitter samples with implicit derivatives (the level
/// comes from the quad): `image_sample`, `image_sample_b` and `image_get_lod`.
pub fn implicit_derivatives(name: &str) -> bool {
    matches!(name, "image_sample" | "image_sample_b" | "image_get_lod")
}

/// The blocks of the region of the branch of block `d`: those reachable from its successors
/// before its join `j` (everything reachable when there is none), `d` excluded.
fn region_blocks(f: &Func, d: BlockId, j: Option<BlockId>) -> Vec<BlockId> {
    let mut seen = HashSet::default();
    let mut out = vec![];
    let mut stack = f.blocks[d].succs();
    while let Some(b) = stack.pop() {
        if Some(b) == j || b == d || !seen.insert(b) {
            continue;
        }
        out.push(b);
        stack.extend(f.blocks[b].succs());
    }
    out
}

/// The first `s_wqm` of `f` whose source is not the entry EXEC, as `name at +offset`.
///
/// The emitter treats `s_wqm` as a lane-wise copy (`spirv::alu`), which is exact only when its
/// source already covers whole quads: `io::prepare_stage_wave` requires a compute group
/// with `s_wqm` to be a multiple of four lanes. After an exact section it would leave out the quad members the console
/// re-enables, whose coordinates an implicit-derivative sample then reads stale.
pub fn wqm_off_entry(f: &Func) -> Option<String> {
    let entry: HashSet<Val> = f
        .args
        .iter()
        .filter(|(r, _)| is_exec(*r))
        .map(|&(_, v)| v)
        .collect();
    f.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.instr.name().starts_with("s_wqm_"))
        .find(|i| {
            !i.srcs.iter().flatten().all(|s| match s {
                Src::Val(v) => entry.contains(v),
                Src::Const(c) => *c == 0 || *c == u32::MAX,
                _ => false,
            })
        })
        .map(|i| format!("{} at +{:#x}", i.instr.name(), i.instr.at))
}

/// What `subgroup_branches` needs to know about the launch.
#[derive(Clone, Copy, Debug)]
pub struct WideLaunch {
    /// The console wave size (32 or 64) and the host subgroup size.
    pub wave: u32,
    pub subgroup: u32,
    /// Invocations of a workgroup (compute and mesh programs).
    pub group_lanes: Option<u32>,
    /// A compute program (`BranchKind::Enter` is for those only).
    pub compute: bool,
    /// The program has an implicit-derivative sample in a compute shader.
    pub derivatives: bool,
}

/// A scalar instruction with an effect the region of a subgroup-wide branch must not repeat
/// in the invocations that are not in the console's EXEC.
fn scalar_effect(n: &str) -> bool {
    ["s_store", "s_buffer_store", "s_atomic", "s_buffer_atomic"]
        .iter()
        .any(|p| n.starts_with(p))
        || matches!(n, "s_sendmsg" | "s_sendmsghalt" | "s_trap" | "s_dcache_wb")
}

/// An instruction that writes memory, exports or sends a message.
fn writes_memory(i: &Inst) -> bool {
    let n = i.instr.name();
    scalar_effect(n)
        || i.instr.enc == Enc::Exp
        || n.contains("store")
        || n.contains("atomic")
        || (i.instr.enc == Enc::Ds
            && !(n.starts_with("ds_read")
                || matches!(n, "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32")))
}

/// The first instruction of `region` that keeps its branch from running in every invocation of
/// the host subgroup, with why. `allow_barrier`: the group is one subgroup or the branch
/// enters everywhere. `cross_ok`: the host subgroup is the console wave, so a first-lane read
/// or a first-set-bit lane sees exactly the console's lanes (`Guard::Active` instructions and
/// `FirstLane` read the console's EXEC bit, not the host's active set). `waterfall_ok`: a
/// waterfall `v_readfirstlane` reads the invocation's own value and never another lane's.
/// `elect_ok`: no host subgroup is wider than the console wave, so an election of the first
/// active lane (`FirstActive`) sees one wave: in a subgroup that is the wave the console's EXEC
/// bits give it, in half a wave it goes through workgroup memory (`wave_exchanges`, which
/// still demands that the whole group gets there). A lane count in a block of `whole` may then
/// count the bits of compares made there too (`compared_in`).
/// A lane count (`BallotCount`) of a mask every word of which is defined outside `region`
/// counts, under `cross_ok`, the bits each invocation fixed before the region.
/// `whole`: the blocks of `region` every invocation of the group reaches (an entered region
/// outside the per-lane branches it nests), where a quad read that fetches inactive lanes is
/// exact (`fetches_inactive_quad`).
#[allow(clippy::too_many_arguments)]
fn wide_blocker(
    f: &Func,
    s: &Structured,
    region: &[BlockId],
    allow_barrier: bool,
    cross_ok: bool,
    elect_ok: bool,
    waterfall_ok: bool,
    whole: &HashSet<BlockId>,
    swizzle_whole: &HashSet<BlockId>,
) -> Option<String> {
    for &b in region {
        for i in &f.blocks[b].insts {
            let n = i.instr.name();
            let why = if scalar_effect(n) {
                Some("side effect".to_string())
            } else if n == "s_barrier" {
                (!allow_barrier).then(|| "barrier outside a single-wave group".to_string())
            } else {
                match s.masks.lanes.get(&i.instr.at) {
                    None => None,
                    Some(u) => {
                        // Uniform or per-lane reads only: a mask word rebuilt from every lane
                        // would now include the inactive invocations of the region. Spill
                        // slots ignore EXEC on the console too (`v_writelane`/`v_readlane`
                        // of a scalar).
                        let ok = matches!(
                            u,
                            LaneUse::MaskDword
                                | LaneUse::Copy
                                | LaneUse::LaneIndex { .. }
                                | LaneUse::SlotWrite { .. }
                                | LaneUse::WriteLane { .. }
                                | LaneUse::WriteLaneDyn
                                | LaneUse::SlotRead { .. }
                        ) || (cross_ok
                            && matches!(
                                u,
                                LaneUse::FirstLane
                                    | LaneUse::FirstSet
                                    | LaneUse::ReadHostLane
                                    | LaneUse::ReadLaneDyn
                            ))
                            || (cross_ok
                                && matches!(u, LaneUse::BallotCount | LaneUse::EarlyCount)
                                && i.srcs[0].iter().all(|w| match w {
                                    Src::Val(v) => own_bit(f, s, region, *v, &mut Vec::new()),
                                    _ => true,
                                }))
                            || (waterfall_ok && *u == LaneUse::Waterfall)
                            || (elect_ok
                                && *u == LaneUse::BallotCount
                                && whole.contains(&b)
                                && i.srcs[0].iter().all(|w| match w {
                                    Src::Val(v) => {
                                        compared_in(f, whole, *v)
                                            || own_bit(f, s, region, *v, &mut Vec::new())
                                    }
                                    _ => true,
                                }))
                            // the first lane of a mask made of the lanes' own bits: the console
                            // wave's mask is exchanged by every invocation of the workgroup
                            || (elect_ok
                                && *u == LaneUse::ExecFirst
                                && i.srcs[0].iter().all(|w| match w {
                                    Src::Val(v) => own_bit(f, s, region, *v, &mut Vec::new()),
                                    _ => true,
                                }))
                            // the `s_ff1` of an election has no value of its own
                            || (elect_ok
                                && matches!(u, LaneUse::FirstActive | LaneUse::Unused))
                            // A whole-wave section sets EXEC to all ones, so every lane of the
                            // console wave takes part in it whatever EXEC the region had, the
                            // ones EXEC left out with the identity as their input. The lane
                            // crossing instructions it drops (`WaveSkip`) change nothing; its
                            // reduction (`WaveOut`) over the host subgroup is the console's
                            // when the subgroup is the wave (`cross_ok`), the extra invocations
                            // of a subgroup-wide region being lanes of that wave.
                            || *u == LaneUse::WaveSkip
                            || (cross_ok && matches!(u, LaneUse::WaveOut { .. }))
                            || (matches!(u, LaneUse::Quad { .. })
                                && whole.contains(&b)
                                && fetches_inactive_quad(&i.instr))
                            // `ds_swizzle_b32` zeroes every source the console's EXEC leaves
                            // out (`ds_swizzle`: the value is selected by `active` before the
                            // shuffle), so the extra invocations of a region all of them reach
                            // give the console's result.
                            || (matches!(u, LaneUse::Quad { .. })
                                && swizzle_whole.contains(&b)
                                && n == "ds_swizzle_b32");
                        (!ok).then(|| format!("{u:?}"))
                    }
                }
            };
            if let Some(why) = why {
                return Some(format!("{n} at +{:#x} ({why})", i.instr.at));
            }
        }
    }
    None
}

/// Whether `v` is the mask a `v_cmp` of a block in `whole` writes: every invocation makes it,
/// 0 where its console EXEC bit is clear, so it holds the console's bit in all of them.
fn compared_in(f: &Func, whole: &HashSet<BlockId>, v: Val) -> bool {
    let ValDef::Inst { block, index } = f.vals[v.0 as usize].def else {
        return false;
    };
    let i = &f.blocks[block].insts[index];
    let n = i.instr.name();
    whole.contains(&block)
        && n.starts_with("v_cmp_")
        && i.dsts.iter().any(|&(r, d)| d == v && !is_exec(r))
}

/// Whether `v` holds, in every invocation, that invocation's own bit as the console had it
/// before the region: a value defined outside `region`, or one a scalar instruction (run by
/// every invocation, never selected by a guard) or a join computes from such values. A vector
/// write in the region keeps the old value in the lanes the guard turns off, so it is not,
/// unless a scalar `and` with a mask bounded by EXEC clears those lanes (`active_exact`). A
/// `v_cmp` writes 0 there instead: its mask is one when no branch of the region lets an
/// invocation skip a compare its console wave runs (a `Lane` branch, or a `Quad` one that
/// part of a wave decides alone).
fn own_bit(f: &Func, s: &Structured, region: &[BlockId], v: Val, seen: &mut Vec<Val>) -> bool {
    if seen.contains(&v) {
        return true;
    }
    seen.push(v);
    match f.vals[v.0 as usize].def {
        ValDef::Arg => true,
        ValDef::Phi { block, index } => {
            !region.contains(&block)
                || f.blocks[block].phis[index]
                    .args
                    .iter()
                    .all(|(_, a)| match a {
                        Src::Val(a) => own_bit(f, s, region, *a, seen),
                        _ => true,
                    })
        }
        ValDef::Inst { block, index } => {
            if !region.contains(&block) {
                return true;
            }
            let i = &f.blocks[block].insts[index];
            if is_vector(&i.instr) {
                // A compare writes the invocation's own bit (0 where EXEC leaves it out, the
                // guard of a vector instruction), so its mask is made of the lanes' own bits
                // once every invocation runs it where the console wave does.
                return i.instr.name().starts_with("v_cmp")
                    && !region.iter().any(|&b| match s.branches.get(b) {
                        Some(Some(BranchKind::Lane(_))) => true,
                        Some(Some(BranchKind::Quad(_))) => !s.subgroup_is_wave,
                        _ => false,
                    });
            }
            let all = i
                .srcs
                .iter()
                .flatten()
                .chain(i.imps.iter().map(|(_, a)| a))
                .all(|a| match a {
                    Src::Val(a) => own_bit(f, s, region, *a, seen),
                    _ => true,
                });
            all || and_bounded(f, s, region, i, v, seen)
        }
    }
}

fn def_inst(f: &Func, v: Val) -> Option<&Inst> {
    match f.vals[v.0 as usize].def {
        ValDef::Inst { block, index } => Some(&f.blocks[block].insts[index]),
        _ => None,
    }
}

fn is_exec_val(f: &Func, a: &Src) -> bool {
    matches!(a, Src::Val(v) if matches!(f.vals[v.0 as usize].reg, Reg::ExecLo | Reg::ExecHi))
}

/// `d = x & m` (a word of `s_and_b32/b64`) with `m` bounded by EXEC: the bits of every
/// invocation EXEC leaves out are zero, so `x` only has to be exact where EXEC is set.
fn and_bounded(
    f: &Func,
    s: &Structured,
    region: &[BlockId],
    i: &Inst,
    v: Val,
    seen: &mut Vec<Val>,
) -> bool {
    let n = i.instr.name();
    let Some(k) = i.dsts.iter().position(|d| d.1 == v) else {
        return false;
    };
    if !(n == "s_and_b64" || n == "s_and_b32") || i.srcs.len() != 2 {
        return false;
    }
    let (Some(&a), Some(&b)) = (i.srcs[0].get(k), i.srcs[1].get(k)) else {
        return false;
    };
    [(a, b), (b, a)].into_iter().any(|(x, m)| {
        let Src::Val(mv) = m else { return false };
        let Some(bound) = def_inst(f, mv) else {
            return false;
        };
        exec_bounded(f, s, region, bound, mv, seen) && active_exact(f, s, region, x, bound, seen)
    })
}

/// A word of `s_and` of EXEC with a value of its own bit: set only in invocations EXEC has.
fn exec_bounded(
    f: &Func,
    s: &Structured,
    region: &[BlockId],
    d: &Inst,
    v: Val,
    seen: &mut Vec<Val>,
) -> bool {
    let n = d.instr.name();
    let Some(k) = d.dsts.iter().position(|x| x.1 == v) else {
        return false;
    };
    if !(n == "s_and_b64" || n == "s_and_b32") || d.srcs.len() != 2 {
        return false;
    }
    let (Some(a), Some(b)) = (d.srcs[0].get(k), d.srcs[1].get(k)) else {
        return false;
    };
    let own = |x: &Src, seen: &mut Vec<Val>| match x {
        Src::Val(y) => own_bit(f, s, region, *y, seen),
        _ => false,
    };
    (is_exec_val(f, a) && own(b, seen)) || (is_exec_val(f, b) && own(a, seen))
}

/// `x` is exact in every invocation EXEC has (what `bound`, a mask bounded by EXEC, keeps):
/// its own bit, or a `v_cmp` of per-lane values, constants, own bits and a `v_readlane` of the
/// first set lane of that same mask (an empty mask clears every bit of the result anyway).
fn active_exact(
    f: &Func,
    s: &Structured,
    region: &[BlockId],
    x: Src,
    bound: &Inst,
    seen: &mut Vec<Val>,
) -> bool {
    let Src::Val(xv) = x else { return true };
    if own_bit(f, s, region, xv, seen) {
        return true;
    }
    let Some(c) = def_inst(f, xv) else {
        return false;
    };
    let n = c.instr.name();
    if !(n.starts_with("v_cmp_") && !n.starts_with("v_cmpx_")) || c.instr.sdwa.is_some() {
        return false;
    }
    c.srcs.iter().flatten().all(|a| match a {
        Src::Const(_) => true,
        Src::Val(y) => {
            matches!(f.vals[y.0 as usize].reg, Reg::V(_))
                || own_bit(f, s, region, *y, seen)
                || host_lane_of(f, s, *y, bound)
        }
        _ => false,
    })
}

/// `y` is a `v_readlane` of the lane `s_ff1` picks in the mask `bound` computes.
fn host_lane_of(f: &Func, s: &Structured, y: Val, bound: &Inst) -> bool {
    let Some(r) = def_inst(f, y) else {
        return false;
    };
    if s.masks.lanes.get(&r.instr.at) != Some(&LaneUse::ReadHostLane) {
        return false;
    }
    let Some(Src::Val(l)) = r.srcs.get(1).and_then(|x| x.first()) else {
        return false;
    };
    let Some(ff1) = def_inst(f, *l).filter(|d| d.instr.name().starts_with("s_ff1_i32_b")) else {
        return false;
    };
    let Some(Src::Val(m)) = ff1.srcs.first().and_then(|x| x.first()) else {
        return false;
    };
    def_inst(f, *m).is_some_and(|d| d.instr.name() == bound.instr.name() && d.srcs == bound.srcs)
}

/// A DPP quad read with `fi:1`: the console reads the partner's register whatever its EXEC
/// bit. In a region every invocation reaches, the host's quad exchange runs in all four
/// members, whose registers hold what the console's do (vector writes stay guarded by
/// `active`), so the exchange is exact. Without `fi` the console reads an inactive partner
/// as 0 (or keeps the old value) and the host would read its register: not exact.
fn fetches_inactive_quad(i: &crate::shader::gfx10::Instr) -> bool {
    use crate::shader::gfx10::DppKind;
    i.dpp.as_ref().is_some_and(|d| match d.kind {
        DppKind::Dpp16 => d.fi,
        DppKind::Dpp8Fi => true,
        DppKind::Dpp8 => false,
    })
}

/// The blocks of `region` (the region of an entered branch) that every invocation reaches:
/// those outside the region of a per-lane branch it nests.
fn whole_blocks(
    f: &Func,
    s: &Structured,
    pdom: &[Option<BlockId>],
    region: &[BlockId],
) -> HashSet<BlockId> {
    let mut out: HashSet<BlockId> = region.iter().copied().collect();
    for &b in region {
        if let Some(BranchKind::Lane(_)) = s.branches.get(b).and_then(|k| k.as_ref()) {
            let j = pdom[b].filter(|&j| j < f.blocks.len());
            for x in region_blocks(f, b, j) {
                out.remove(&x);
            }
        }
    }
    out
}

/// Why the branch of block `d` cannot enter its region in every invocation (`BranchKind::Enter`),
/// beyond what `wide_blocker` says: it must be a forward skip to its join, and nothing from
/// the join to the program end may write memory or meet a barrier, since the console waves
/// that skipped run that code too.
fn enter_blocker(f: &Func, d: BlockId, j: Option<BlockId>) -> Option<String> {
    let Term::Branch { taken, fall, .. } = &f.blocks[d].term else {
        return Some("not a branch".into());
    };
    let Some(j) = j else {
        return Some("the branch has no join".into());
    };
    if *taken != j || fall == taken {
        return Some("the branch is not a skip to its join".into());
    }
    let mut seen = HashSet::default();
    let mut stack = vec![j];
    while let Some(b) = stack.pop() {
        if !seen.insert(b) {
            continue;
        }
        for i in &f.blocks[b].insts {
            if i.instr.name() == "s_barrier" {
                return Some(format!("s_barrier at +{:#x} after the join", i.instr.at));
            }
            if writes_memory(i) {
                return Some(format!(
                    "{} at +{:#x} writes after the join",
                    i.instr.name(),
                    i.instr.at
                ));
            }
        }
        stack.extend(f.blocks[b].succs());
    }
    None
}

/// `v` holds no lane outside the EXEC dwords `tested`: it is one of them, narrows one
/// (`Masks::within`), or is built from them by `s_mov`, `s_and`, `s_andn2` (its first operand),
/// `v_cmpx` or `s_and_saveexec` (the EXEC it saves or the one it writes), as an if/else in the
/// region does, or is a join of such values, as a scalar if or loop around one makes of EXEC.
fn within_tested(
    f: &Func,
    s: &Structured,
    v: Val,
    tested: &[Val],
    depth: u8,
    open: &mut Vec<Val>,
) -> bool {
    if tested.iter().any(|&t| narrows(&s.masks, v, t)) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let mut under = |u: Option<&Src>| matches!(u, Some(Src::Val(u)) if within_tested(f, s, *u, tested, depth - 1, open));
    if let Some(&p) = s.masks.within.get(&v) {
        if under(Some(&Src::Val(p))) {
            return true;
        }
    }
    let (block, index) = match f.vals[v.0 as usize].def {
        ValDef::Inst { block, index } => (block, index),
        // every way in must be empty where the tested mask is. Round a loop, a phi still being
        // proved holds that by induction: what it takes from an earlier turn already does
        ValDef::Phi { block, index } => {
            if open.contains(&v) {
                return true;
            }
            open.push(v);
            let all = f.blocks[block].phis[index]
                .args
                .iter()
                .all(|(_, a)| match a {
                    Src::Const(c) => *c == 0,
                    Src::Val(u) => within_tested(f, s, *u, tested, depth - 1, open),
                    _ => false,
                });
            open.pop();
            return all;
        }
        ValDef::Arg => return false,
    };
    let inst = &f.blocks[block].insts[index];
    let n = inst.instr.name();
    let Some(k) = inst.dsts.iter().position(|&(_, d)| d == v) else {
        return false;
    };
    let word = |o: usize, k: usize| inst.srcs.get(o).and_then(|w| w.get(k));
    match n {
        "s_mov_b32" | "s_mov_b64" | "s_andn2_b32" | "s_andn2_b64" => under(word(0, k)),
        "s_and_b32" | "s_and_b64" => under(word(0, k)) || under(word(1, k)),
        "s_and_saveexec_b32" | "s_and_saveexec_b64" => {
            let old: Vec<&Src> = inst
                .imps
                .iter()
                .filter(|(r, _)| is_exec(*r))
                .map(|(_, s)| s)
                .collect();
            let w = if is_exec(inst.dsts[k].0) {
                k.checked_sub(old.len())
            } else {
                Some(k)
            };
            let Some(w) = w else {
                return false;
            };
            // the saved EXEC is the old one; the new one is its AND with the source
            under(old.get(w).copied()) || (is_exec(inst.dsts[k].0) && under(word(0, w)))
        }
        // the new EXEC keeps only lanes of the old one
        _ if n.starts_with("v_cmpx") && is_exec(inst.dsts[k].0) => {
            let w = inst.dsts[..k].iter().filter(|(r, _)| is_exec(*r)).count();
            under(
                inst.imps
                    .iter()
                    .filter(|(r, _)| is_exec(*r))
                    .map(|(_, s)| s)
                    .nth(w),
            )
        }
        _ => false,
    }
}

/// The first EXEC write of `region` that is not a narrowing of an earlier EXEC (`s_mov exec, -1`,
/// `s_or exec, ...`), as `name at +offset`. `tested`: the EXEC dwords the branch tests, which
/// the region starts with whatever they were built from.
///
/// A `BranchKind::Enter` region also runs in the console waves that skipped it, whose EXEC is
/// empty: only a write derived from the EXEC they hold keeps them idle, a reset from a
/// constant would make them do the work. The tested EXEC is the one they hold (empty), and so
/// is any narrowing of it.
fn exec_reset(f: &Func, s: &Structured, region: &[BlockId], tested: &[Val]) -> Option<String> {
    let entry: HashSet<Val> = f
        .args
        .iter()
        .filter(|(r, _)| is_exec(*r))
        .map(|&(_, v)| v)
        .collect();
    let derived = |v: &Val| {
        entry.contains(v)
            || s.masks.within.contains_key(v)
            || within_tested(f, s, *v, tested, 16, &mut Vec::new())
    };
    region
        .iter()
        .flat_map(|&b| &f.blocks[b].insts)
        .find(|i| {
            // a constant EXEC is folded into the uses that follow its write, so look at both
            i.dsts.iter().any(|&(r, v)| is_exec(r) && !derived(&v))
                || i.imps.iter().any(|(r, src)| {
                    is_exec(*r)
                        && match src {
                            Src::Val(v) => !derived(v),
                            Src::Const(c) => *c != 0,
                            _ => false,
                        }
                })
        })
        .map(|i| format!("{} at +{:#x}", i.instr.name(), i.instr.at))
}

/// Every vector instruction of `region` runs under an EXEC within the mask the branch of
/// block `d` tests (`tested`): a lane whose bit is clear runs no vector work in the region on
/// the console, whether its wave enters it or not.
///
/// A forward must-analysis over the region from its entry (the end of `d`, where the tested
/// registers hold the mask): per register, whether its content is within the tested dword of
/// the same index. `s_mov`, `s_and` (either operand), `s_andn2` (its first), `s_and_saveexec`
/// and `v_cmpx` (the new EXEC narrows the old one) keep it; any other write drops it; paths
/// meet by intersection. Following registers rather than SSA values sorts out the instances
/// of a loop: a loop phi holds the remaining-lanes mask of the later iterations only when
/// every path back to it keeps it within. When the region loops back to `d`, the later
/// iterations run `d` again, so its instructions are checked too.
fn region_exec_within(f: &Func, d: BlockId, region: &[BlockId], tested: &[Val]) -> bool {
    type State = HashMap<Reg, usize>;
    let reg = |v: Val| f.vals[v.0 as usize].reg;
    // the tested dwords must still be in their registers when the block branches
    let blk = &f.blocks[d];
    let mut entry = State::default();
    for (k, &t) in tested.iter().enumerate() {
        let ValDef::Inst { block, index } = f.vals[t.0 as usize].def else {
            return false;
        };
        let r = reg(t);
        if block != d
            || blk.insts[index + 1..]
                .iter()
                .any(|i| i.dsts.iter().any(|&(x, _)| x == r))
        {
            return false;
        }
        entry.insert(r, k);
    }
    let cyclic = region.iter().any(|&b| f.blocks[b].succs().contains(&d));
    let mut blocks = region.to_vec();
    if cyclic {
        blocks.push(d);
    }
    let inr: HashSet<BlockId> = blocks.iter().copied().collect();
    let look = |st: &State, s: Option<&Src>, k: usize| match s {
        Some(Src::Const(0)) => Some(k),
        Some(Src::Val(u)) => st.get(&reg(*u)).copied(),
        _ => None,
    };
    // the state after `inst`
    let step = |st: &mut State, inst: &Inst| {
        let execs: Vec<&Src> = inst
            .imps
            .iter()
            .filter(|(r, _)| is_exec(*r))
            .map(|(_, s)| s)
            .collect();
        let word = |o: usize, k: usize| inst.srcs.get(o).and_then(|w| w.get(k));
        let n = inst.instr.name();
        let mut out: Vec<(Reg, Option<usize>)> = vec![];
        let nexec = inst.dsts.iter().filter(|(r, _)| is_exec(*r)).count();
        for (k, &(r, _)) in inst.dsts.iter().enumerate() {
            let within = match n {
                "s_mov_b32" | "s_mov_b64" | "s_andn2_b32" | "s_andn2_b64" => {
                    look(st, word(0, k), k)
                }
                "s_and_b32" | "s_and_b64" => {
                    look(st, word(0, k), k).or_else(|| look(st, word(1, k), k))
                }
                "s_and_saveexec_b32" | "s_and_saveexec_b64" => {
                    // the saved words first, then the new EXEC
                    let saved = inst.dsts.len() - nexec;
                    if is_exec(r) {
                        let w = k - saved;
                        look(st, execs.get(w).copied(), w).or_else(|| look(st, word(0, w), w))
                    } else {
                        look(st, execs.get(k).copied(), k)
                    }
                }
                _ if n.starts_with("v_cmpx") && is_exec(r) => {
                    let w = inst.dsts[..k].iter().filter(|(x, _)| is_exec(*x)).count();
                    look(st, execs.get(w).copied(), w)
                }
                _ => None,
            };
            out.push((r, within));
        }
        for (r, w) in out {
            match w {
                Some(w) => st.insert(r, w),
                None => st.remove(&r),
            };
        }
    };
    let meet = |a: &State, b: &State| -> State {
        a.iter()
            .filter(|(r, w)| b.get(r) == Some(w))
            .map(|(&r, &w)| (r, w))
            .collect()
    };
    let mut outs: HashMap<BlockId, State> = HashMap::default();
    let state_in = |b: BlockId, outs: &HashMap<BlockId, State>| -> Option<State> {
        let mut acc: Option<State> = None;
        for &p in &f.blocks[b].preds {
            let o = if p == d {
                // the region starts at the end of `d`; a later iteration's `d` meets it
                Some(match outs.get(&d) {
                    Some(o) if cyclic => meet(&entry, o),
                    _ => entry.clone(),
                })
            } else if inr.contains(&p) {
                outs.get(&p).cloned()
            } else {
                None
            };
            if let Some(o) = o {
                acc = Some(match acc {
                    Some(a) => meet(&a, &o),
                    None => o,
                });
            }
        }
        acc
    };
    loop {
        let mut changed = false;
        for &b in &blocks {
            let Some(mut st) = state_in(b, &outs) else {
                continue;
            };
            for inst in &f.blocks[b].insts {
                step(&mut st, inst);
            }
            if outs.get(&b) != Some(&st) {
                outs.insert(b, st);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    blocks.iter().all(|&b| {
        let Some(mut st) = state_in(b, &outs) else {
            // never reached from the region's entry
            return true;
        };
        f.blocks[b].insts.iter().all(|inst| {
            let ok = !is_vector(&inst.instr)
                || inst
                    .imps
                    .iter()
                    .filter(|(r, _)| is_exec(*r))
                    .enumerate()
                    .all(|(w, (_, e))| look(&st, Some(e), w) == Some(w));
            step(&mut st, inst);
            ok
        })
    })
}

/// The mask dword `v` is the same bit in every lane of the EXEC value `e` and holds no lane
/// outside it: `.0` (same bit over `e`), `.1` (zero outside `e`). Built from `e` itself, the
/// constants, `v_cmp` of operands that are the same in every lane (run under an EXEC `e`
/// narrows: VOPC writes 0 in the lanes its EXEC leaves out), copies and `and`.
fn uniform_over(f: &Func, s: &Structured, v: Src, e: Val, depth: u8) -> (bool, bool) {
    let Src::Val(v) = v else {
        return match v {
            Src::Const(0) => (true, true),
            Src::Const(u32::MAX) => (true, false),
            _ => (false, false),
        };
    };
    if v == e {
        return (true, true);
    }
    if depth == 0 {
        return (false, false);
    }
    let Some(inst) = def_inst(f, v) else {
        return (false, false);
    };
    let Some(k) = inst.dsts.iter().position(|&(_, d)| d == v) else {
        return (false, false);
    };
    let word = |o: usize| {
        inst.srcs
            .get(o)
            .and_then(|w| w.get(k))
            .map_or((false, false), |x| uniform_over(f, s, *x, e, depth - 1))
    };
    let n = inst.instr.name();
    match n {
        "s_mov_b32" | "s_mov_b64" => word(0),
        "s_and_b32" | "s_and_b64" => {
            let (a, b) = (word(0), word(1));
            (a.0 && b.0, a.1 || b.1)
        }
        _ if n.starts_with("v_cmp_")
            && is_vector(&inst.instr)
            && inst.instr.dpp.is_none()
            && !is_exec(inst.dsts[k].0) =>
        {
            let same = inst.srcs.iter().flatten().all(|x| match x {
                Src::Const(_) => true,
                Src::Val(u) => {
                    !s.masks.masks.contains(u)
                        && s.masks.uniform_vals.get(u.0 as usize) == Some(&Some(Dom::Full))
                }
                _ => false,
            });
            // the EXEC the comparison ran under, for this dword
            let Some(Src::Val(ex)) = inst
                .imps
                .iter()
                .filter(|(r, _)| is_exec(*r))
                .map(|(_, x)| *x)
                .nth(k)
            else {
                return (false, false);
            };
            (
                same && narrows(&s.masks, e, ex),
                same && narrows(&s.masks, ex, e),
            )
        }
        _ => (false, false),
    }
}

/// The EXEC dwords at the end of block `b` (when an instruction of it reads or writes EXEC).
fn exec_at_end(b: &crate::shader::ir::Block) -> Option<Vec<Val>> {
    let mut cur = None;
    for i in &b.insts {
        let w: Vec<Val> = i
            .dsts
            .iter()
            .filter(|(r, _)| is_exec(*r))
            .map(|&(_, v)| v)
            .collect();
        if !w.is_empty() {
            cur = Some(w);
            continue;
        }
        let r: Vec<Val> = i
            .imps
            .iter()
            .filter(|(r, _)| is_exec(*r))
            .filter_map(|(_, x)| match x {
                Src::Val(v) => Some(*v),
                _ => None,
            })
            .collect();
        if !r.is_empty() {
            cur = Some(r);
        }
    }
    cur
}

/// The mask a branch tests is the same bit in every lane active at the branch and zero in the
/// others: every host subgroup holding an active lane takes the console wave's decision.
fn uniform_test(f: &Func, s: &Structured, d: BlockId, tested: &[Val]) -> bool {
    let Some(execs) = exec_at_end(&f.blocks[d]) else {
        return false;
    };
    // dword by dword: a wave64 test reads both halves of the EXEC pair
    execs.len() == tested.len()
        && tested.iter().zip(&execs).all(|(&t, &e)| {
            let (same, bounded) = uniform_over(f, s, Src::Val(t), e, 8);
            same && bounded
        })
}

/// The first scalar memory read of `region` whose address depends on a cross-lane read
/// (`v_readfirstlane`, a waterfall, a first set bit, a lane read at a scalar index), as `name at +offset`.
///
/// A `BranchKind::Enter` region also runs in the console waves that skipped it, whose EXEC is
/// empty: such a read then takes a stale register, and the scalar load, which runs in every
/// invocation, would read an arbitrary address.
fn cross_lane_address(f: &Func, s: &Structured, region: &[BlockId]) -> Option<String> {
    let mut tainted: HashSet<Val> = HashSet::default();
    fn hit<'a>(mut srcs: impl Iterator<Item = &'a Src>, t: &HashSet<Val>) -> bool {
        srcs.any(|s| matches!(*s, Src::Val(v) if t.contains(&v)))
    }
    loop {
        let before = tainted.len();
        for &b in region {
            let blk = &f.blocks[b];
            for p in &blk.phis {
                if hit(p.args.iter().map(|(_, s)| s), &tainted) {
                    tainted.insert(p.dst);
                }
            }
            for i in &blk.insts {
                let seed = matches!(
                    s.masks.lanes.get(&i.instr.at),
                    Some(
                        LaneUse::FirstLane
                            | LaneUse::Waterfall
                            | LaneUse::FirstSet
                            | LaneUse::ReadHostLane
                            | LaneUse::ReadLaneDyn
                    )
                );
                if i.instr.enc == Enc::Smem && hit(i.srcs.iter().flatten(), &tainted) {
                    return Some(format!("{} at +{:#x}", i.instr.name(), i.instr.at));
                }
                if seed || (!is_vector(&i.instr) && hit(i.srcs.iter().flatten(), &tainted)) {
                    tainted.extend(i.dsts.iter().map(|&(_, v)| v));
                }
            }
        }
        if tainted.len() == before {
            return None;
        }
    }
}

/// Makes lane branches subgroup-wide where the program needs every invocation of a host
/// subgroup (or of the group) to reach their region:
///
/// - `BranchKind::Quad` for a compute program with implicit derivatives (complete quads), and
///   for a region with a barrier no group-uniform flow proves when the group is one console
///   wave and one host subgroup: `any(bit)` over the subgroup is the whole group, so the
///   barrier is in uniform flow.
/// - `BranchKind::Enter` for such a region of a compute program in a group of several
///   subgroups, of any size against the wave, when the branch skips to its join and nothing
///   after the join writes or waits (`enter_blocker`).
///
/// A branch stays `Lane` when its region has a scalar side effect or a cross-lane operation
/// the extra invocations would change (`wide_blocker`); the first reason is kept for the
/// refusals (`Structured::quad_blocker`, `quad_blockers`).
pub fn subgroup_branches(f: &Func, s: &mut Structured, l: &WideLaunch) {
    let barriers: Vec<BlockId> = (0..f.blocks.len())
        .filter(|&b| {
            f.blocks[b]
                .insts
                .iter()
                .any(|i| i.instr.name() == "s_barrier")
        })
        .collect();
    // The halves of a wave64 on a narrower host subgroup exchange a first lane, a mask word or
    // a reduction through workgroup memory, which needs every invocation too: such a region
    // is entered everywhere like one with a barrier.
    let halves = l.compute && l.wave == 64 && l.subgroup < l.wave;
    let flow = if barriers.is_empty() && !halves {
        vec![]
    } else {
        workgroup_flow(f, s)
    };
    let mut unproved: HashSet<BlockId> = barriers.into_iter().filter(|&b| !flow[b]).collect();
    if halves {
        unproved.extend(unconverged_exchange_blocks(f, s, &flow));
    }
    if !l.derivatives && unproved.is_empty() {
        return;
    }
    let single = l.group_lanes.is_some_and(|n| n <= l.wave.min(l.subgroup));
    let exact = l.subgroup == l.wave;
    s.subgroup_is_wave = exact;
    let none = HashSet::default();
    let pdom = post_idoms(f);
    let mut any = false;
    // A widened inner branch is reached by every invocation, which lets an outer one widen
    // in turn: repeat until no branch changes.
    loop {
        let mut progress = false;
        s.quad_blockers.clear();
        s.quad_blocker = None;
        for d in 0..s.branches.len() {
            let Some(BranchKind::Lane(t)) = &s.branches[d] else {
                continue;
            };
            let t = t.clone();
            let j = pdom[d].filter(|&j| j < f.blocks.len());
            let region = region_blocks(f, d, j);
            let barrier = region.iter().any(|b| unproved.contains(b));
            if !l.derivatives && !barrier {
                continue;
            }
            // Only a test of EXEC itself leaves out of the region invocations the console's EXEC
            // leaves out too (they run nothing there). A VCC or SCC test reads `any(bit)` of the
            // console wave: a host subgroup smaller than the wave would decide on part of it.
            let op = match &f.blocks[d].term {
                Term::Branch { op, .. } => *op,
                _ => "",
            };
            let exec_test = matches!(op, "s_cbranch_execz" | "s_cbranch_execnz");
            // A VCC or SCC test on a smaller subgroup still decides as the console wave for
            // every invocation that matters when the mask is the same bit in all active lanes
            // (`uniform_test`), or when a lane without the bit runs no vector work in the region
            // (`region_exec_within`): a subgroup without a set bit then skips only what the
            // console runs with EXEC off in it, as an EXEC test does.
            let wave_decides = exec_test
                || exact
                || uniform_test(f, s, d, &t.vals)
                || region_exec_within(f, d, &region, &t.vals);
            let swizzle_whole = if exact {
                whole_blocks(f, s, &pdom, &region)
            } else {
                none.clone()
            };
            let mut why = if wave_decides {
                wide_blocker(
                    f,
                    s,
                    &region,
                    single,
                    exact,
                    exact,
                    barrier || l.derivatives,
                    &none,
                    &swizzle_whole,
                )
            } else {
                Some(format!(
                    "{op} on a host subgroup that is not the console wave"
                ))
            };
            let mut kind = why.is_none().then(|| BranchKind::Quad(t.clone()));
            // every invocation enters: only those the console's EXEC leaves out may run a region
            // the console wave skipped, which an EXEC test alone guarantees
            if kind.is_none() && barrier && l.compute && exact && !exec_test {
                why = why.map(|w| format!("{w}; cannot enter everywhere: the test is not of EXEC"));
            } else if kind.is_none() && barrier && l.compute && exec_test {
                // Entering decides nothing per console wave, so the subgroup may hold part of
                // a wave or several: only cross-lane reads beyond the quad depend on that, and
                // `wide_blocker` accepts those the size allows (`exact`, `one_wave`).
                let whole = whole_blocks(f, s, &pdom, &region);
                let one_wave = l.subgroup <= l.wave;
                why = wide_blocker(f, s, &region, true, exact, one_wave, true, &whole, &whole)
                .or_else(|| enter_blocker(f, d, j))
                .or_else(|| {
                    exec_reset(f, s, &region, &t.vals).map(|w| {
                        format!("{w} sets EXEC from something other than the entry EXEC")
                    })
                })
                .or_else(|| {
                    cross_lane_address(f, s, &region).map(|w| {
                        format!("{w} reads an address from a cross-lane read a skipped wave would leave stale")
                    })
                });
                if why.is_none() {
                    kind = Some(BranchKind::Enter(t));
                }
            }
            match kind {
                Some(k) => {
                    s.branches[d] = Some(k);
                    s.wide_region.extend(region);
                    any = true;
                    progress = true;
                }
                None => {
                    let why = why.unwrap_or_default();
                    s.quad_blockers.insert(d, why.clone());
                    if s.quad_blocker.is_none() {
                        s.quad_blocker = Some(why);
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }
    s.single_group = single;
    if any {
        s.guards = guards(f, &s.masks, &s.branches);
    }
}

// ---------------------------------------------------------------------------------------
// 3. Guards

/// How the emitter guards one instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Guard {
    /// Not a vector instruction: runs in every invocation.
    Scalar,
    /// A vector instruction EXEC is proved set for in this lane: no guard.
    Proved,
    /// A vector instruction: `if (active)` around its effect (ALU writes select the old value).
    Active,
}

type Facts = HashMap<Val, bool>;

fn truth(f: &Facts, s: &Src) -> Option<bool> {
    match s {
        Src::Const(0) => Some(false),
        Src::Const(u32::MAX) => Some(true),
        Src::Val(v) => f.get(v).copied(),
        _ => None,
    }
}

fn bit_fn(bit: Bit, a: Option<bool>, b: Option<bool>) -> Option<bool> {
    let not = |x: Option<bool>| x.map(|x| !x);
    let and = |a: Option<bool>, b: Option<bool>| match (a, b) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    };
    let or = |a: Option<bool>, b: Option<bool>| not(and(not(a), not(b)));
    match bit {
        Bit::And => and(a, b),
        Bit::Or => or(a, b),
        Bit::Andn2 => and(a, not(b)),
        Bit::Andn1 => and(not(a), b),
        Bit::Orn2 => or(a, not(b)),
        Bit::Nand => not(and(a, b)),
        Bit::Nor => not(or(a, b)),
        Bit::Xor => a.zip(b).map(|(a, b)| a ^ b),
        Bit::Xnor => a.zip(b).map(|(a, b)| !(a ^ b)),
        Bit::Not => not(a),
        Bit::Mov => a,
        Bit::Wqm => a.filter(|x| *x),
        Bit::Cselect => {
            if a == b {
                a
            } else {
                None
            }
        }
    }
}

/// What a mask operation proves about its results, given the facts before it.
fn transfer(inst: &Inst, facts: &mut Facts, m: &Masks) {
    let Some(op) = mask_op_of(inst) else {
        return;
    };
    let dsts: Vec<Val> = mask_dsts(inst).filter(|d| m.is_mask(*d)).collect();
    let src = |o: usize, k: usize| inst.srcs.get(o).and_then(|s| s.get(k));
    let mut out: Vec<(Val, Option<bool>)> = Vec::new();
    if op.save {
        let execs: Vec<Src> = inst
            .imps
            .iter()
            .filter(|(r, _)| is_exec(*r))
            .map(|(_, s)| *s)
            .collect();
        let n = execs.len();
        if dsts.len() != 2 * n {
            return;
        }
        for k in 0..n {
            let old = truth(facts, &execs[k]);
            let new = bit_fn(op.bit, src(0, k).and_then(|s| truth(facts, s)), old);
            if op.wr {
                out.push((dsts[k], new));
            } else {
                out.push((dsts[k], old));
            }
            out.push((dsts[n + k], new));
        }
    } else {
        for (k, d) in dsts.iter().enumerate() {
            let a = src(0, k).and_then(|s| truth(facts, s));
            let b = src(1, k).and_then(|s| truth(facts, s));
            out.push((*d, bit_fn(op.bit, a, b)));
        }
    }
    for (d, t) in out {
        if let Some(t) = t {
            facts.insert(d, t);
        }
    }
}

/// What the branch of `p` tells about the bit it tests on the edge to `to`.
fn edge_facts(
    f: &Func,
    branches: &[Option<BranchKind>],
    p: BlockId,
    to: BlockId,
) -> Vec<(Val, bool)> {
    let (Some(BranchKind::Lane(t)), Term::Branch { taken, fall, .. }) =
        (&branches[p], &f.blocks[p].term)
    else {
        return vec![];
    };
    if taken == fall {
        return vec![];
    }
    let bit = if to == *taken {
        t.taken_when_set
    } else {
        !t.taken_when_set
    };
    t.vals.iter().map(|v| (*v, bit)).collect()
}

fn guards(f: &Func, m: &Masks, branches: &[Option<BranchKind>]) -> Vec<Vec<Guard>> {
    let n = f.blocks.len();
    let mut start = Facts::default();
    for &(r, v) in &f.args {
        if is_exec(r) {
            start.insert(v, true);
        }
    }
    let mut out: Vec<Option<Facts>> = vec![None; n];
    let mut record: Vec<Vec<Guard>> = vec![vec![]; n];
    for _ in 0..1000 {
        let mut changed = false;
        for &b in &f.rpo {
            let blk = &f.blocks[b];
            // the facts on entry: what every computed predecessor edge agrees on
            let mut cur: Option<Facts> = (b == f.entry).then(|| start.clone());
            for &p in &blk.preds {
                let Some(po) = &out[p] else { continue };
                let mut e = po.clone();
                e.extend(edge_facts(f, branches, p, b));
                cur = Some(match cur {
                    None => e,
                    Some(mut c) => {
                        c.retain(|k, v| e.get(k) == Some(v));
                        c
                    }
                });
            }
            let Some(mut facts) = cur else { continue };
            for p in &blk.phis {
                if !m.is_mask(p.dst) {
                    continue;
                }
                let mut agreed: Option<Option<bool>> = None;
                for (pb, s) in &p.args {
                    let Some(po) = &out[*pb] else { continue };
                    let mut e = po.clone();
                    e.extend(edge_facts(f, branches, *pb, b));
                    let t = truth(&e, s);
                    agreed = Some(match agreed {
                        None => t,
                        Some(a) if a == t => a,
                        Some(_) => None,
                    });
                }
                if let Some(Some(t)) = agreed {
                    facts.insert(p.dst, t);
                }
            }
            let mut gs = Vec::with_capacity(blk.insts.len());
            for inst in &blk.insts {
                gs.push(if !is_vector(&inst.instr) {
                    Guard::Scalar
                } else if inst
                    .imps
                    .iter()
                    .filter(|(r, _)| is_exec(*r))
                    .all(|(_, s)| truth(&facts, s) == Some(true))
                {
                    Guard::Proved
                } else {
                    Guard::Active
                });
                transfer(inst, &mut facts, m);
            }
            record[b] = gs;
            if out[b].as_ref() != Some(&facts) {
                out[b] = Some(facts);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    record
}

// ---------------------------------------------------------------------------------------
// 4. Pixel discard

/// A pixel discard: `s_andn2 live, live, exec` whose SCC decides a branch to the exit of the
/// whole wave. The emitter demotes the lane at this instruction (`OpDemoteToHelperInvocation`)
/// and the exit becomes a no-op: the lane keeps running as a helper.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Demote {
    pub block: BlockId,
    /// Index of the `s_andn2` in `block.insts`.
    pub inst: usize,
    /// The block of the branch that tests the SCC.
    pub branch: BlockId,
    /// The successor that leaves the program without doing any work.
    pub exit: BlockId,
}

/// True when entering `b` only runs scalar work and a `done` export to `null`, then ends.
fn kill_exit(f: &Func, mut b: BlockId) -> bool {
    for _ in 0..8 {
        let blk = &f.blocks[b];
        let mut null_done = false;
        for inst in &blk.insts {
            let i = &inst.instr;
            if i.enc == Enc::Exp {
                if i.exp.target == 9 && i.exp.done {
                    null_done = true;
                } else {
                    return false;
                }
            } else if is_vector(i) {
                return false;
            }
        }
        match blk.term {
            Term::End => return null_done,
            Term::Jump(next) if !null_done => b = next,
            _ => return false,
        }
    }
    false
}

fn demotes(f: &Func) -> Vec<Demote> {
    let mut v = Vec::new();
    for (b, blk) in f.blocks.iter().enumerate() {
        let Term::Branch {
            op,
            cond,
            taken,
            fall,
        } = &blk.term
        else {
            continue;
        };
        if !op.starts_with("s_cbranch_scc") {
            continue;
        }
        let [(_, Src::Val(scc))] = &cond[..] else {
            continue;
        };
        let ValDef::Inst { block, index } = f.vals[scc.0 as usize].def else {
            continue;
        };
        let i = &f.blocks[block].insts[index].instr;
        if !matches!(i.name(), "s_andn2_b32" | "s_andn2_b64") {
            continue;
        }
        let ops = &i.operands;
        let same_exec = matches!(
            (ops.first(), ops.get(1), ops.get(2)),
            (
                Some(Operand::Reg { code: d, .. }),
                Some(Operand::Reg { code: s, .. }),
                Some(Operand::Reg { code: e, .. }),
            ) if d == s && (*e == 126 || *e == 127)
        );
        if !same_exec {
            continue;
        }
        let exit = [*taken, *fall].into_iter().find(|&s| kill_exit(f, s));
        if let Some(exit) = exit {
            v.push(Demote {
                block,
                inst: index,
                branch: b,
                exit,
            });
        }
    }
    v
}

// ---------------------------------------------------------------------------------------
// 5. The structured tree

/// Where a `Br` goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Target {
    pub block: BlockId,
    pub kind: BrKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum BrKind {
    /// Leave the `Block` labelled `block`: continue with that block's code.
    Exit,
    /// Go back to the header of the `Loop` labelled `block`.
    Continue,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Node {
    /// The instructions of a block (its terminator is the node that follows).
    Code(BlockId),
    /// Forward merge: `Br` to `label` lands after this node, where `label`'s code follows.
    /// `forwards`: the targets of the multi-level `Br`s that leave through this merge, each
    /// re-tested (`target == t`) right after it.
    Block {
        label: BlockId,
        body: Vec<Node>,
        forwards: Vec<Target>,
    },
    Loop {
        label: BlockId,
        body: Vec<Node>,
        forwards: Vec<Target>,
    },
    /// The branch ending block `head`.
    If {
        head: BlockId,
        taken: Vec<Node>,
        fall: Vec<Node>,
    },
    /// `depth`: how many `Block` / `Loop` constructs the jump leaves before the one it
    /// targets (0: the innermost, a plain branch; k > 0: the emitter sets `target`, breaks
    /// out of the innermost and each of the k constructs re-tests it).
    Br {
        to: Target,
        depth: usize,
    },
    Return,
}

/// The nodes as text, for tests and dumps: `b3` code, `block 5 {..}`, `loop 1 {..}`,
/// `if {taken | fall}`, `br 5` / `continue 1` (`^k` when it leaves k levels), `ret`.
pub fn render(nodes: &[Node]) -> String {
    fn fw(f: &[Target]) -> String {
        if f.is_empty() {
            return String::new();
        }
        let v: Vec<String> = f
            .iter()
            .map(|t| match t.kind {
                BrKind::Exit => format!("br {}", t.block),
                BrKind::Continue => format!("continue {}", t.block),
            })
            .collect();
        format!(" fwd[{}]", v.join(","))
    }
    nodes
        .iter()
        .map(|n| match n {
            Node::Code(b) => format!("b{b}"),
            Node::Block {
                label,
                body,
                forwards,
            } => format!("block {label} {{{}}}{}", render(body), fw(forwards)),
            Node::Loop {
                label,
                body,
                forwards,
            } => format!("loop {label} {{{}}}{}", render(body), fw(forwards)),
            Node::If { taken, fall, .. } => {
                format!("if {{{} | {}}}", render(taken), render(fall))
            }
            Node::Br { to, depth } => {
                let w = match to.kind {
                    BrKind::Exit => "br",
                    BrKind::Continue => "continue",
                };
                if *depth == 0 {
                    format!("{w} {}", to.block)
                } else {
                    format!("{w} {}^{depth}", to.block)
                }
            }
            Node::Return => "ret".to_string(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[derive(Clone, Copy)]
struct Frame {
    id: usize,
    target: Target,
}

struct Tree<'a> {
    f: &'a Func,
    pos: Vec<usize>,
    /// Merge nodes among the children of each node of the dominator tree, outermost first.
    merge_children: Vec<Vec<BlockId>>,
    merge: Vec<bool>,
    header: Vec<bool>,
    ctx: Vec<Frame>,
    next_id: usize,
    forwards: HashMap<usize, BTreeSet<Target>>,
}

impl Tree<'_> {
    fn do_tree(&mut self, x: BlockId) -> Result<Vec<Node>, StructError> {
        let ys = self.merge_children[x].clone();
        if self.header[x] {
            let id = self.fresh();
            self.ctx.push(Frame {
                id,
                target: Target {
                    block: x,
                    kind: BrKind::Continue,
                },
            });
            let body = self.node_within(x, &ys);
            self.ctx.pop();
            let forwards = self.take(id);
            Ok(vec![Node::Loop {
                label: x,
                body: body?,
                forwards,
            }])
        } else {
            self.node_within(x, &ys)
        }
    }

    fn fresh(&mut self) -> usize {
        self.next_id += 1;
        self.next_id
    }

    fn take(&mut self, id: usize) -> Vec<Target> {
        self.forwards
            .remove(&id)
            .map(|s| s.into_iter().collect())
            .unwrap_or_default()
    }

    fn node_within(&mut self, x: BlockId, ys: &[BlockId]) -> Result<Vec<Node>, StructError> {
        let Some((&y, rest)) = ys.split_first() else {
            return self.code(x);
        };
        let id = self.fresh();
        self.ctx.push(Frame {
            id,
            target: Target {
                block: y,
                kind: BrKind::Exit,
            },
        });
        let inner = self.node_within(x, rest);
        self.ctx.pop();
        let forwards = self.take(id);
        let mut out = vec![Node::Block {
            label: y,
            body: inner?,
            forwards,
        }];
        out.extend(self.do_tree(y)?);
        Ok(out)
    }

    fn code(&mut self, x: BlockId) -> Result<Vec<Node>, StructError> {
        let mut out = vec![Node::Code(x)];
        match &self.f.blocks[x].term {
            Term::End => out.push(Node::Return),
            Term::Jump(t) => out.extend(self.do_branch(x, *t)?),
            Term::Branch { taken, fall, .. } => {
                let (taken, fall) = (*taken, *fall);
                if taken == fall {
                    out.extend(self.do_branch(x, taken)?);
                } else {
                    out.push(Node::If {
                        head: x,
                        taken: self.do_branch(x, taken)?,
                        fall: self.do_branch(x, fall)?,
                    });
                }
            }
        }
        Ok(out)
    }

    fn do_branch(&mut self, src: BlockId, tgt: BlockId) -> Result<Vec<Node>, StructError> {
        let kind = if self.pos[tgt] <= self.pos[src] {
            BrKind::Continue
        } else if self.merge[tgt] {
            BrKind::Exit
        } else {
            return self.do_tree(tgt);
        };
        let to = Target { block: tgt, kind };
        let Some(depth) = self.ctx.iter().rev().position(|fr| fr.target == to) else {
            return Err(StructError::Malformed(
                "branch target has no enclosing label",
            ));
        };
        let crossed: Vec<usize> = self.ctx.iter().rev().take(depth).map(|fr| fr.id).collect();
        for id in crossed {
            self.forwards.entry(id).or_default().insert(to);
        }
        Ok(vec![Node::Br { to, depth }])
    }
}

/// Checks that every retreating edge goes to a block that dominates its source.
fn check_reducible(f: &Func, pos: &[usize]) -> Result<(), StructError> {
    for (u, blk) in f.blocks.iter().enumerate() {
        for v in blk.succs() {
            if pos[v] <= pos[u] {
                let mut d = u;
                while d != v {
                    match f.idom[d] {
                        Some(p) => d = p,
                        None => return Err(StructError::Irreducible { at: f.blocks[v].at }),
                    }
                }
            }
        }
    }
    Ok(())
}

fn build_tree(f: &Func) -> Result<Vec<Node>, StructError> {
    let n = f.blocks.len();
    let mut pos = vec![usize::MAX; n];
    for (k, &b) in f.rpo.iter().enumerate() {
        pos[b] = k;
    }
    check_reducible(f, &pos)?;
    let mut forward_preds = vec![0usize; n];
    let mut header = vec![false; n];
    for (u, blk) in f.blocks.iter().enumerate() {
        let mut seen = BTreeSet::new();
        for v in blk.succs() {
            if !seen.insert(v) {
                continue;
            }
            if pos[v] <= pos[u] {
                header[v] = true;
            } else {
                forward_preds[v] += 1;
            }
        }
    }
    let merge: Vec<bool> = forward_preds.iter().map(|&c| c >= 2).collect();
    let mut merge_children = vec![Vec::new(); n];
    for (b, d) in f.idom.iter().enumerate() {
        if let Some(d) = d {
            if merge[b] {
                merge_children[*d].push(b);
            }
        }
    }
    for c in &mut merge_children {
        c.sort_by_key(|&b| std::cmp::Reverse(pos[b]));
    }
    let mut t = Tree {
        f,
        pos,
        merge_children,
        merge,
        header,
        ctx: Vec::new(),
        next_id: 0,
        forwards: HashMap::default(),
    };
    t.do_tree(f.entry)
}

// ---------------------------------------------------------------------------------------

/// The structured form of a program.
#[derive(Clone, Debug)]
pub struct Structured {
    pub masks: Masks,
    /// By block: how its `s_cbranch_*` is tested (`None` for jumps and `s_endpgm`).
    pub branches: Vec<Option<BranchKind>>,
    /// By block, by instruction.
    pub guards: Vec<Vec<Guard>>,
    pub demotes: Vec<Demote>,
    pub tree: Vec<Node>,
    /// Byte offsets of first-active-lane reads and block offsets of wave-wide branches that
    /// go through workgroup memory, the host subgroup being half the wave (`io::refuse_wave`
    /// fills it). All invocations must reach the same dynamic instances of their barriers.
    pub exchange: HashSet<usize>,
    /// Lanes of each console wave for votes, ballots and first-lane reads in a host
    /// subgroup of several whole waves (wave32 graphics on 64 or 128 lanes). Zero
    /// when the subgroup is one console wave:
    /// a wave-wide branch then enters on its own 32-lane half's lanes only (`io::refuse_wave`
    /// fills it).
    pub vote_width: u32,
    /// Original ordered expressions for proved scalar floating reductions.
    pub ordered_reductions: HashMap<usize, OrderedReduction>,
    /// The workgroup is one console wave on several host subgroups: its shared memory accesses
    /// need the meetings of `lds_meetings` (set by `io`).
    pub split_wave: bool,
    /// Execute one console wave at a time with the entire workgroup cooperating.
    pub cooperative: bool,
    /// One host invocation runs console lanes `n` and `n + 32` of a wave64 wave, which is
    /// one full host subgroup of 32 (`pair_waves`).
    pub paired: bool,
    /// Entry SGPRs the stage sets to the same value in every invocation of the workgroup
    /// (a compute program's user data and thread-group ids); `io::prepare_stage_wave` fills it.
    pub uniform_sgprs: HashSet<u16>,
    /// Thread-id VGPRs and their largest value (the group size on their axis, minus one);
    /// `io::prepare_stage_wave` fills it. They bound workgroup-memory addresses.
    pub thread_ids: Vec<(u16, u32)>,
    /// A compute program's workgroup size (x, y, z; zeros for other stages);
    /// `io::prepare_stage_wave` fills it.
    pub group: [u32; 3],
    /// The first instruction that kept a lane branch from becoming `BranchKind::Quad`
    /// (`subgroup_branches`): its name, offset and why, for the refusal.
    pub quad_blocker: Option<String>,
    /// The same by block of the lane branch, for a barrier under it.
    pub quad_blockers: HashMap<BlockId, String>,
    /// The blocks in the region of a `Quad` or `Enter` branch: invocations the console's EXEC
    /// leaves out run them, so a first-lane read takes the console's EXEC bit as its guard.
    pub wide_region: HashSet<BlockId>,
    /// The workgroup is one console wave and one host subgroup: a `Quad` branch is then
    /// taken by the whole group at once.
    pub single_group: bool,
    /// The host subgroup is the console wave, so a `Quad` branch decides as the console does
    /// (`subgroup_branches` fills it).
    pub subgroup_is_wave: bool,
}

/// Structures `f`: the first error is a cross-lane use (until the wave chunk), then a
/// divergent scalar, then irreducible flow.
pub fn structure(f: &Func) -> Result<Structured, StructError> {
    structure_with(f, false)
}

/// Like `structure`; `allow_cross_lane` skips the cross-lane check (to see what else stops a
/// program, for the corpus report). The result is not usable for emission then.
pub fn structure_with(f: &Func, allow_cross_lane: bool) -> Result<Structured, StructError> {
    let masks = type_masks(f);
    if !allow_cross_lane {
        if let Some(c) = masks.cross_lane.first() {
            return Err(StructError::CrossLane(c.clone()));
        }
    }
    let mut branches: Vec<Option<BranchKind>> = f
        .blocks
        .iter()
        .map(|b| match &b.term {
            Term::Branch { op, cond, .. } => Some(classify_branch(&masks, op, cond)),
            _ => None,
        })
        .collect();
    divergent_scalar(f, &masks, &mut branches)?;
    if masks.needs_console_wave() {
        // Lockstep, and Rank needs every EXEC bit, including lanes a scalar VCC branch would otherwise
        // skip in the lane-wise lowering. The launch gate makes one subgroup one wave.
        for branch in &mut branches {
            if let Some(BranchKind::Lane(t)) = branch {
                *branch = Some(BranchKind::Wave(t.clone()));
            }
        }
    }
    let guards = guards(f, &masks, &branches);
    let demotes = demotes(f);
    let tree = build_tree(f)?;
    Ok(Structured {
        masks,
        branches,
        guards,
        demotes,
        tree,
        exchange: HashSet::default(),
        vote_width: 0,
        ordered_reductions: HashMap::default(),
        cooperative: false,
        split_wave: false,
        paired: false,
        uniform_sgprs: HashSet::default(),
        thread_ids: Vec::new(),
        group: [0; 3],
        quad_blocker: None,
        quad_blockers: HashMap::default(),
        wide_region: HashSet::default(),
        single_group: false,
        subgroup_is_wave: false,
    })
}

#[cfg(test)]
mod tests;

/// Restore the ISA's wave-wide scalar control flow. Every invocation participates in
/// exchanges, including the dormant console waves. The stage gate proves that running
/// console waves successively cannot reorder inter-wave communication.
pub fn cooperate_waves(f: &Func, s: &mut Structured) {
    for branch in &mut s.branches {
        if let Some(BranchKind::Lane(t) | BranchKind::Quad(t)) = branch {
            *branch = Some(BranchKind::Wave(t.clone()));
        }
    }
    // Rank was proved to read the current EXEC (or its plain copy), with a
    // numeric accumulator. Scalar wave-wide flow now brings every invocation
    // to the exchange, so reconstruct its console word and run exact MBCNT.
    // No logical subgroup layout or full 64-lane host subgroup is needed.
    if !f.wave32 {
        for i in f.blocks.iter().flat_map(|b| &b.insts) {
            if s.masks.lanes.get(&i.instr.at) == Some(&LaneUse::Rank) {
                let half = u8::from(i.instr.name() == "v_mbcnt_hi_u32_b32");
                s.masks.lanes.insert(
                    i.instr.at,
                    LaneUse::MbcntMask {
                        halves: [Some(half), None],
                    },
                );
            }
        }
    }
    // The converged flow lets the console words be collected exactly.
    for u in s.masks.lanes.values_mut() {
        match *u {
            LaneUse::ExecFirst => *u = LaneUse::MaskFirst,
            LaneUse::ExecMaskWord { half } => *u = LaneUse::MaskWord { half },
            LaneUse::ExecMbcnt { half } => {
                *u = LaneUse::MbcntMask {
                    halves: [Some(half), None],
                }
            }
            _ => {}
        }
    }
    s.guards = guards(f, &s.masks, &s.branches);
    s.cooperative = true;
}

/// The paired form of a wave64 program (`Structured::paired`): each console wave is a host
/// subgroup following its own scalar path, so every lane branch is taken by the whole wave
/// (the vector instructions under it keep their per-half EXEC guard), as in
/// `cooperate_waves`, without a scheduler.
pub fn pair_waves(f: &Func, s: &mut Structured) {
    cooperate_waves(f, s);
    s.cooperative = false;
    s.paired = true;
}

/// Whole-mask scalar consumers must retain the console's low/high dword provenance.
/// A half-word vote or a relocated mask is not interchangeable with a wave-wide vote.
pub fn cooperative_masks_proved(f: &Func, s: &Structured) -> bool {
    cooperative_mask_refusal(f, s).is_none()
}

/// First scalar mask consumer whose console-word provenance the scheduler cannot preserve.
pub fn cooperative_mask_refusal(f: &Func, s: &Structured) -> Option<WaveDependence> {
    f.blocks.iter().flat_map(|b| &b.insts).find_map(|i| {
        if i.dsts.iter().any(|(r, v)| {
            *r == Reg::Scc && s.masks.scc_of.get(v).is_some_and(|words| words.len() != 2)
        }) {
            return Some(WaveDependence {
                at: i.instr.at,
                what: "SCC from a single mask word without console-half reconstruction",
            });
        }
        let proved = match s.masks.lanes.get(&i.instr.at) {
            Some(LaneUse::BallotCount | LaneUse::FirstSet | LaneUse::ExecFirst) => {
                (i.srcs[0].len() == 2
                    && uniform::canonical_mask_at_with_scc(f, &s.masks, i, 0, true))
                    || mask_count_half(f, &s.masks, i, true).is_some()
            }
            Some(LaneUse::MaskZero { .. } | LaneUse::MasksEqual { .. }) => {
                i.srcs.iter().enumerate().all(|(k, words)| {
                    words.len() == 2
                        && (words.iter().all(|x| *x == Src::Const(0))
                            || uniform::canonical_mask_at_with_scc(f, &s.masks, i, k, true))
                })
            }
            _ => true,
        };
        (!proved).then_some(WaveDependence {
            at: i.instr.at,
            what: "a scalar mask consumer without canonical console low/high words",
        })
    })
}
