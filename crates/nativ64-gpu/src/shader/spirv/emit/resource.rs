//! Memory and resources of the vertex and pixel stages (chunk 9a, `docs/shaders.md`,
//! Resources and Chunk 9 design): which SMEM loads read a descriptor table, scalar and buffer
//! loads and stores as bounds-checked device-address accesses, and `image_sample*` on the
//! bindless arrays.
//!
//! A descriptor a table slot holds is never interpreted: the load that reads it writes the
//! slot's registry index into the first dword, reconstructs only proven numeric fields,
//! and leaves other words zero. The
//! operands that use the descriptor find the object by that index. The words of such a
//! descriptor used as numbers require a bit-demand proof and separate view metadata,
//! so nothing can observe the stand-in as native descriptor bytes.

use crate::fx::{HashMap, HashSet};
use std::collections::{BTreeMap, BTreeSet};

use spirv::GlslStd450Op as GL;
use spirv::{Capability, Decoration, Op, StorageClass};

use super::{bad, Gen, Opd, SpirvError, Tr, R};
use crate::shader::gfx10::{ops, Enc};
use crate::shader::io::{Class, StageIo};
use crate::shader::ir::{Func, Inst, Reg, Src, Term, Val, ValDef};
use crate::shader::resource::{legacy_typed, unified_typed, RootPointer, SamplerDesc, PACKED};
use crate::shader::spirv::alu::{Backend, Ctx, Unsupported};
use crate::shader::spirv::builder::inst;
use crate::shader::structure::{BranchKind, Guard, LaneUse};

/// How `ds_atomic32` updates the word.
#[derive(Clone, Copy)]
enum LdsAtomic {
    Native(Op),
    Loop(LdsLoop),
}

#[derive(Clone, Copy)]
enum LdsLoop {
    CmpSwap,
    MaskOr,
    RSub,
    Inc,
    Dec,
}

fn refuse<T>(op: &str) -> R<T> {
    Err(SpirvError::Unsupported(Unsupported {
        chunk: 9,
        op: op.to_string(),
    }))
}

// ---------------------------------------------------------------------------------------
// Tracing

/// What the program's SMEM loads and descriptor operands are, found before emission.
pub(in crate::shader::spirv) struct Analysis {
    /// The SMEM loads that read a descriptor table: `(block, instruction)` → user SGPR.
    table_loads: HashMap<(usize, usize), u16>,
    /// Where each loaded descriptor dword comes from: the table's user SGPR and the byte
    /// offset in the table, when the program loads it at a constant one (chunk 10c: the used
    /// rows say whether such a slot is an SRV or a UAV).
    origin: HashMap<Val, (u16, u32)>,
    /// Values carrying the opaque registry index (only the load's first word), and
    /// copies, agreeing phis and scalar spills of those indices.
    loaded: HashSet<Val>,
    /// Table loads whose proven numeric fields must be fetched from view metadata.
    numeric_loads: HashSet<(usize, usize)>,
    /// The inputs of a phi that joins a table index with a number the code computed and that
    /// only a descriptor operand reads, `(predecessor block, phi value)`: they are stored as 0
    /// (the null view), so no lane indexes a descriptor array with a computed number.
    zero_edges: HashSet<(usize, Val)>,
    /// Sampler operands whose register is also read as a number: the sample takes its index
    /// from the register's shadow (`sampler_shadows`).
    shadow_samplers: HashSet<Val>,
    /// The values on the way to those operands that carry a table index.
    shadow_values: HashSet<Val>,
    /// Their registers, each with a shadow that holds the index the register holds, else 0.
    shadow_registers: HashSet<Reg>,
    /// Four-word table loads of a V# the program uses as numbers, proven by a buffer operand
    /// or an exact four-dword SRV/UAV used row. They yield the whole V# of the view record
    /// (base, stride, `num_records`, selectors, format)
    /// instead of the registry index, so the program's own arithmetic and its use as a built
    /// buffer agree.
    numeric_buffers: HashSet<(usize, usize)>,
    /// The words of those loads.
    device_words: HashSet<Val>,
    /// A raw scalar load or a built buffer has a base that does not trace to user data: an
    /// address the program read from memory or computed from it, which the backend cannot
    /// translate (`Translated::memory_addresses`).
    memory_addresses: bool,
    /// The SMEM loads that read user dwords past the 16 user SGPRs of a compute program
    /// (`user_data::loads`) and their proven root-block ranges.
    spill_loads: HashMap<(usize, usize), super::user_data::Load>,
    /// Scalar loads through a root-constant pointer: the user dword whose `table_base`
    /// slot holds its translation.
    pointer_loads: HashMap<(usize, usize), u8>,
    /// A ray walk's header reads with the title's ray tracing off (`unbuilt_reads`).
    unbuilt: HashSet<(usize, usize)>,
    pub(in crate::shader::spirv) pointers: Vec<RootPointer>,
    /// The values those loads define: user data, like the user SGPRs.
    spilled: HashSet<Val>,
    /// The program has an `image_store*` or `image_atomic*`: in a vertex or pixel program, which
    /// carries no used-resource rows, an image load through a descriptor without an origin
    /// might then read a UAV.
    image_writes: bool,
}

/// Whether `s` is computed from user data and constants only (scalar arithmetic, copies and
/// phis of such): a root descriptor's address, or a flag word of a buffer the code builds.
fn user_derived(f: &Func, device: &HashSet<Val>, s: Src, depth: u32) -> bool {
    user_derived_in(f, device, s, depth, &mut HashSet::default())
}

/// `user_derived`, with the values being examined: a cycle (a loop-carried phi) adds nothing
/// of its own, so it is user data when everything that enters it is.
fn user_derived_in(
    f: &Func,
    device: &HashSet<Val>,
    s: Src,
    depth: u32,
    open: &mut HashSet<Val>,
) -> bool {
    let Src::Val(v) = s else {
        return matches!(s, Src::Const(_));
    };
    if depth > 24 {
        return false;
    }
    // a word of a V# we made from a view record: its base is already a device address
    if device.contains(&v) || open.contains(&v) {
        return true;
    }
    let info = f.vals[v.0 as usize];
    match info.def {
        ValDef::Arg => matches!(info.reg, Reg::S(_)),
        ValDef::Phi { block, index } => {
            open.insert(v);
            let ok = f.blocks[block].phis[index]
                .args
                .iter()
                .all(|(_, a)| user_derived_in(f, device, *a, depth + 1, open));
            open.remove(&v);
            ok
        }
        ValDef::Inst { .. } => {
            let Some(i) = def_inst(f, v) else {
                return false;
            };
            matches!(i.instr.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk)
                && i.srcs
                    .iter()
                    .flatten()
                    .all(|a| user_derived_in(f, device, *a, depth + 1, open))
        }
    }
}

/// Whether the program walks rays while the title's ray tracing is off ([`super::title_rt`]):
/// nothing built what it walks.
fn walks_unbuilt(f: &Func) -> bool {
    !super::title_rt()
        && f.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| i.instr.name().starts_with("image_bvh"))
        })
}

/// The single-dword raw loads of such a walk at addresses that are not user data: the header
/// of a structure, read before walking it. Nothing built it, so they read it as empty (0).
fn unbuilt_reads(f: &Func, a: &Analysis) -> HashSet<(usize, usize)> {
    if !walks_unbuilt(f) {
        return HashSet::default();
    }
    let device: HashSet<Val> = a.device_words.union(&a.spilled).copied().collect();
    let mut out = HashSet::default();
    for (b, blk) in f.blocks.iter().enumerate() {
        for (k, i) in blk.insts.iter().enumerate() {
            let raw = i.instr.name() == "s_load_dword"
                && !a.table_loads.contains_key(&(b, k))
                && !a.spill_loads.contains_key(&(b, k))
                && !a.pointer_loads.contains_key(&(b, k));
            let unproven = |w: &Vec<Src>| !w.iter().all(|s| user_derived(f, &device, *s, 0));
            if raw && i.srcs.first().is_some_and(unproven) {
                out.insert((b, k));
            }
        }
    }
    out
}

/// Whether the program reads memory through an address that is not user data: a raw scalar
/// load, or a buffer the code builds (not loaded from a table), whose words are not
/// user-derived.
fn reads_memory_addresses(f: &Func, a: &Analysis, code: &super::code_data::CodeValues) -> bool {
    let (loaded, table_loads) = (&a.loaded, &a.table_loads);
    // the words of a view's V# and the dwords read from the root block are user data
    let device: HashSet<Val> = a.device_words.union(&a.spilled).copied().collect();
    let device = &device;
    let is_loaded = |s: &Src| matches!(s, Src::Val(v) if loaded.contains(v));
    for (b, blk) in f.blocks.iter().enumerate() {
        for (k, i) in blk.insts.iter().enumerate() {
            let name = i.instr.name();
            let words: Option<&[Src]> = match i.instr.enc {
                Enc::Smem if name.starts_with("s_load_dword") => {
                    if table_loads.contains_key(&(b, k))
                        || a.spill_loads.contains_key(&(b, k))
                        || a.pointer_loads.contains_key(&(b, k))
                        || a.unbuilt.contains(&(b, k))
                        // These loads must pass code_load's complete proof before a
                        // module can be returned. They never issue a device-address read.
                        || i.srcs.first().is_some_and(|s| s.iter().any(|s| code.has(*s)))
                    {
                        None
                    } else {
                        i.srcs.first().map(Vec::as_slice)
                    }
                }
                Enc::Smem if name.starts_with("s_buffer_load") => i.srcs.first().map(Vec::as_slice),
                Enc::Mubuf | Enc::Mtbuf => {
                    i.srcs.len().checked_sub(2).map(|n| i.srcs[n].as_slice())
                }
                _ => None,
            };
            let Some(w) = words else { continue };
            if w.first().is_some_and(is_loaded) {
                continue;
            }
            if !w.iter().all(|s| user_derived(f, device, *s, 0)) {
                return true;
            }
        }
    }
    false
}

/// Whether `s` is computed from user dwords 0 or 1, the address of a spilling program's user data.
fn from_spill_address(f: &Func, s: Src, depth: u32) -> bool {
    let Src::Val(v) = s else {
        return false;
    };
    if depth > 24 {
        return true;
    }
    let info = f.vals[v.0 as usize];
    match info.def {
        ValDef::Arg => matches!(info.reg, Reg::S(0 | 1)),
        ValDef::Phi { block, index } => f.blocks[block].phis[index]
            .args
            .iter()
            .any(|(_, a)| *a != s && from_spill_address(f, *a, depth + 1)),
        ValDef::Inst { .. } => def_inst(f, v).is_some_and(|i| {
            i.srcs
                .iter()
                .flatten()
                .any(|a| from_spill_address(f, *a, depth + 1))
        }),
    }
}

fn def_inst(f: &Func, v: Val) -> Option<&Inst> {
    match f.vals[v.0 as usize].def {
        ValDef::Inst { block, index } => Some(&f.blocks[block].insts[index]),
        _ => None,
    }
}

/// `i`, an `s_load` through a title pointer held in root constants at a constant offset.
fn pointer_load(
    f: &Func,
    io: &StageIo,
    spills: &HashMap<(usize, usize), super::user_data::Load>,
    i: &Inst,
) -> Option<(u8, RootPointer)> {
    let StageIo::Compute(c) = io else {
        return None;
    };
    let &[lo, hi] = i.srcs.first()?.as_slice() else {
        return None;
    };
    let soffset = match i.srcs.get(1).and_then(|s| s.first()) {
        None => 0,
        Some(&Src::Const(k)) => k,
        Some(_) => return None,
    };
    let offset = u32::try_from(i.instr.mem.offset)
        .ok()?
        .checked_add(soffset)?;
    let len = offset.checked_add(4 * i.dsts.len() as u32)?;
    let (n, form) = super::user_data::root_pointer(f, spills, &c.constants, lo, hi)?;
    // only the first 32 user dwords have a `table_base` slot
    let dword = u8::try_from(n).ok().filter(|&d| d < 32)?;
    Some((dword, RootPointer { dword, form, len }))
}

/// The table user SGPR whose value `s` is plus an offset: the SGPR itself, copies, additions
/// of anything to such a value, phis whose inputs all agree.
fn table_of(
    f: &Func,
    tables: &BTreeSet<u16>,
    spills: &HashMap<(usize, usize), super::user_data::Load>,
    s: Src,
    depth: u32,
) -> Option<u16> {
    let Src::Val(v) = s else {
        return None;
    };
    if depth > 24 {
        return None;
    }
    let info = f.vals[v.0 as usize];
    if let ValDef::Inst { block, index } = info.def {
        if let Some(first) = spills.get(&(block, index)).and_then(|load| load.first) {
            let j = f.blocks[block].insts[index]
                .dsts
                .iter()
                .position(|d| d.1 == v)?;
            let n = (first + j as u32) as u16;
            return tables.contains(&n).then_some(n);
        }
    }
    match info.def {
        ValDef::Arg => match info.reg {
            Reg::S(n) if tables.contains(&n) => Some(n),
            _ => None,
        },
        ValDef::Phi { block, index } => {
            let mut found: Option<u16> = None;
            for (_, a) in &f.blocks[block].phis[index].args {
                if *a == s {
                    continue;
                }
                let n = table_of(f, tables, spills, *a, depth + 1)?;
                if found.is_some_and(|x| x != n) {
                    return None;
                }
                found = Some(n);
            }
            found
        }
        ValDef::Inst { .. } => {
            let i = def_inst(f, v)?;
            if i.dsts.first().map(|d| d.1) != Some(v) {
                return None;
            }
            let at = |a: usize| i.srcs.get(a).and_then(|s| s.first()).copied();
            match i.instr.name() {
                "s_mov_b32" => table_of(f, tables, spills, at(0)?, depth + 1),
                "s_add_u32" | "s_add_i32" => table_of(f, tables, spills, at(0)?, depth + 1)
                    .or_else(|| table_of(f, tables, spills, at(1)?, depth + 1)),
                _ => None,
            }
        }
    }
}

/// The table user SGPR whose value `s` is and the constant added to it: `table_of` where
/// every addition is of a constant.
fn table_addend(
    f: &Func,
    tables: &BTreeSet<u16>,
    spills: &HashMap<(usize, usize), super::user_data::Load>,
    s: Src,
    depth: u32,
) -> Option<(u16, u32)> {
    let Src::Val(v) = s else {
        return None;
    };
    if depth > 24 {
        return None;
    }
    let info = f.vals[v.0 as usize];
    if let ValDef::Inst { block, index } = info.def {
        if let Some(first) = spills.get(&(block, index)).and_then(|load| load.first) {
            let j = f.blocks[block].insts[index]
                .dsts
                .iter()
                .position(|d| d.1 == v)?;
            let n = (first + j as u32) as u16;
            return tables.contains(&n).then_some((n, 0));
        }
    }
    match info.def {
        ValDef::Arg => match info.reg {
            Reg::S(n) if tables.contains(&n) => Some((n, 0)),
            _ => None,
        },
        ValDef::Phi { block, index } => {
            let mut found: Option<(u16, u32)> = None;
            for (_, a) in &f.blocks[block].phis[index].args {
                if *a == s {
                    continue;
                }
                let t = table_addend(f, tables, spills, *a, depth + 1)?;
                if found.is_some_and(|x| x != t) {
                    return None;
                }
                found = Some(t);
            }
            found
        }
        ValDef::Inst { .. } => {
            let i = def_inst(f, v)?;
            if i.dsts.first().map(|d| d.1) != Some(v) {
                return None;
            }
            let at = |a: usize| i.srcs.get(a).and_then(|s| s.first()).copied();
            match i.instr.name() {
                "s_mov_b32" => table_addend(f, tables, spills, at(0)?, depth + 1),
                "s_add_u32" | "s_add_i32" => {
                    let (a, b) = (at(0)?, at(1)?);
                    match (a, b) {
                        (x, Src::Const(k)) | (Src::Const(k), x) => {
                            let (n, c) = table_addend(f, tables, spills, x, depth + 1)?;
                            Some((n, c.wrapping_add(k)))
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        }
    }
}

/// The high dword of a table address is 0: the constant, or the carry of an addition that
/// started from 0.
fn high_is_zero(f: &Func, s: Src, depth: u32) -> bool {
    match s {
        Src::Const(0) => true,
        Src::Val(v) if depth <= 24 => {
            let info = f.vals[v.0 as usize];
            match info.def {
                ValDef::Phi { block, index } => f.blocks[block].phis[index]
                    .args
                    .iter()
                    .all(|(_, a)| *a == s || high_is_zero(f, *a, depth + 1)),
                ValDef::Inst { .. } => {
                    let Some(i) = def_inst(f, v) else {
                        return false;
                    };
                    let at = |a: usize| i.srcs.get(a).and_then(|s| s.first()).copied();
                    match i.instr.name() {
                        "s_mov_b32" => at(0).is_some_and(|a| high_is_zero(f, a, depth + 1)),
                        "s_addc_u32" => [at(0), at(1)]
                            .into_iter()
                            .all(|a| a.is_some_and(|a| high_is_zero(f, a, depth + 1))),
                        _ => false,
                    }
                }
                ValDef::Arg => false,
            }
        }
        _ => false,
    }
}

/// `v_readfirstlane` the lane analysis proves a copy, or the lane's own value in a waterfall.
fn lane_copy(i: &Inst, lanes: &HashMap<usize, LaneUse>) -> bool {
    is_copy(i)
        || (i.instr.name() == "v_readfirstlane_b32"
            && matches!(
                lanes.get(&i.instr.at),
                Some(LaneUse::Copy | LaneUse::Waterfall)
            ))
        || (i.instr.name() == "v_mov_b32"
            && i.instr.sdwa.is_none()
            && i.instr.dpp.is_none()
            && i.instr.mods == Default::default())
}

fn is_copy(i: &Inst) -> bool {
    matches!(i.instr.name(), "s_mov_b32" | "s_mov_b64")
}

/// Prove opaque indices through cycles of scalar copies, phis and spill slots. A forward
/// least fixed point alone cannot enter a loop-carried phi. First find values reachable
/// from a table index, then remove every value with any unproved input, including its
/// dependent cycles. Thus neither a rootless cycle nor a mixed numeric phi is an index.
///
/// A `lenient` phi keeps its place with unproved inputs as long as one input is proved: the
/// register joins a table index with a number the code computed (a register the compiler
/// reused), and only the descriptor reads the join.
fn index_closure(
    roots: &HashSet<Val>,
    flow: &HashMap<Val, Vec<Src>>,
    lenient: &HashSet<Val>,
) -> HashSet<Val> {
    let mut users: HashMap<Val, Vec<Val>> = HashMap::default();
    for (&dst, srcs) in flow {
        for src in srcs {
            if let Src::Val(v) = src {
                users.entry(*v).or_default().push(dst);
            }
        }
    }
    let mut indices = roots.clone();
    let mut work: Vec<_> = roots.iter().copied().collect();
    while let Some(v) = work.pop() {
        for &dst in users.get(&v).into_iter().flatten() {
            if indices.insert(dst) {
                work.push(dst);
            }
        }
    }
    work.extend(indices.iter().filter(|v| !roots.contains(*v)).copied());
    while let Some(v) = work.pop() {
        if !indices.contains(&v) || roots.contains(&v) {
            continue;
        }
        // an undefined edge is a register no path before the join wrote (emitted as 0): no value
        // to prove
        let proved = |s: &Src| matches!(s, Src::Val(src) if indices.contains(src));
        let kept = if lenient.contains(&v) {
            flow[&v].iter().any(proved)
        } else {
            flow[&v]
                .iter()
                .all(|s| matches!(s, Src::Undef) || proved(s))
        };
        if !kept {
            indices.remove(&v);
            work.extend(users.get(&v).into_iter().flatten().copied());
        }
    }
    indices
}

/// The sampler operands `index_closure` could not prove because the register is read as a
/// number too: the compiler keeps a sampler of the table in VGPRs that other lanes use for
/// their own numbers, and a waterfall loop reads them. The raw register keeps what the program
/// wrote; a shadow of it holds the table index where the register holds one and 0 elsewhere,
/// and the sample reads the shadow, so no lane indexes the sampler array with a number.
///
/// A number read of the joined register reads the raw register: the computed number in its
/// lanes. In a sampler's lanes it reads the index, where the console has a sampler word; no
/// shader can observe one, so such a read is of a dead value (as for an image's, above).
///
/// Refused still (the operand is left unproved): no waterfall on the way, a number that
/// reaches the operand without joining an index at a phi (a sampler the code builds), a number
/// computed from the words of a sampler (a modified sampler), a way through spill slots.
fn sampler_shadows(
    f: &Func,
    lanes: &HashMap<usize, LaneUse>,
    flow: &HashMap<Val, Vec<Src>>,
    slot_flow: &HashMap<Val, Vec<Src>>,
    seeds: &HashSet<Val>,
    roles: &HashMap<Val, u32>,
    a: &mut Analysis,
) {
    let mut phis: HashMap<Val, Vec<Src>> = HashMap::default();
    for p in f.blocks.iter().flat_map(|b| &b.phis) {
        phis.insert(p.dst, p.args.iter().map(|(_, s)| *s).collect());
    }
    let all: HashSet<Val> = phis.keys().copied().collect();
    let indices = index_closure(seeds, flow, &all);
    // the words the sampler table loads read
    let words: HashSet<Val> = a
        .table_loads
        .keys()
        .map(|&(b, k)| &f.blocks[b].insts[k])
        .filter(|i| roles.get(&i.dsts[0].1) == Some(&4))
        .flat_map(|i| i.dsts.iter().map(|d| d.1))
        .collect();
    let operands = f.blocks.iter().flat_map(|b| &b.insts).filter_map(|i| {
        let sampler = i.instr.enc == Enc::Mimg
            && i.instr
                .info
                .slots
                .contains(&crate::shader::gfx10::Slot::ImgSamp);
        match i.srcs.last()?.first()? {
            Src::Val(v) if sampler => Some(*v),
            _ => None,
        }
    });
    for operand in operands {
        if a.loaded.contains(&operand) || !indices.contains(&operand) {
            continue;
        }
        // (value, whether the way to it crossed a phi)
        let mut work = vec![(operand, false)];
        let mut seen = HashSet::default();
        let (mut waterfall, mut proved) = (false, true);
        while let Some((v, joined)) = work.pop() {
            if !seen.insert((v, joined)) || seeds.contains(&v) {
                continue;
            }
            let number = |v: Val| !indices.contains(&v) && !flow.contains_key(&v);
            if slot_flow.contains_key(&v) {
                proved = false;
            } else if number(v) {
                proved &= joined && !computed_from(f, v, &phis, &words);
            } else {
                waterfall |= def_inst(f, v).is_some_and(|i| {
                    i.instr.name() == "v_readfirstlane_b32"
                        && lanes.get(&i.instr.at) == Some(&LaneUse::Waterfall)
                });
                let joined = joined || phis.contains_key(&v);
                work.extend(flow.get(&v).into_iter().flatten().filter_map(|s| match s {
                    Src::Val(u) => Some((*u, joined)),
                    _ => None,
                }));
            }
        }
        if !proved || !waterfall {
            continue;
        }
        a.shadow_samplers.insert(operand);
        for (v, _) in seen {
            a.shadow_registers.insert(f.vals[v.0 as usize].reg);
            if indices.contains(&v) {
                a.shadow_values.insert(v);
            }
        }
    }
}

/// Whether an instruction on the way to `v` reads one of `words` as a number.
fn computed_from(f: &Func, v: Val, phis: &HashMap<Val, Vec<Src>>, words: &HashSet<Val>) -> bool {
    let mut work = vec![v];
    let mut seen = HashSet::default();
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        let read: Vec<&Src> = match def_inst(f, v) {
            Some(i) => i
                .srcs
                .iter()
                .enumerate()
                .filter(|&(j, _)| !descriptor_operand(i, j, i.srcs.len()))
                .flat_map(|(_, srcs)| srcs)
                .collect(),
            None => phis.get(&v).into_iter().flatten().collect(),
        };
        for s in read {
            if let Src::Val(u) = s {
                if words.contains(u) {
                    return true;
                }
                work.push(*u);
            }
        }
    }
    false
}

/// Whether operand `j` of `i` (of `n`) is a place a descriptor goes.
fn descriptor_operand(i: &Inst, j: usize, n: usize) -> bool {
    match i.instr.enc {
        Enc::Smem => i.instr.name().starts_with("s_buffer_load") && j == 0,
        Enc::Mubuf | Enc::Mtbuf => j + 2 == n,
        Enc::Mimg => {
            let descriptors = 1 + usize::from(
                i.instr
                    .info
                    .slots
                    .contains(&crate::shader::gfx10::Slot::ImgSamp),
            );
            j + descriptors >= n
        }
        _ => false,
    }
}

/// Buffer, image and sampler operand roles, traced back to the load's first word.
/// A four-word load alone does not distinguish a V# from an S#.
fn descriptor_roles(
    f: &Func,
    lanes: &HashMap<usize, LaneUse>,
    slot_flow: &HashMap<Val, Vec<Src>>,
) -> HashMap<Val, u32> {
    let mut roles = HashMap::<Val, u32>::default();
    let mut stack = Vec::new();
    for i in f.blocks.iter().flat_map(|b| &b.insts) {
        for (j, srcs) in i.srcs.iter().enumerate() {
            if !descriptor_operand(i, j, i.srcs.len()) {
                continue;
            }
            let role = if i.instr.enc != Enc::Mimg {
                1
            } else if j + 1 == i.srcs.len()
                && i.instr
                    .info
                    .slots
                    .contains(&crate::shader::gfx10::Slot::ImgSamp)
            {
                4
            } else if !matches!(i.instr.img.dim, 0..=5) {
                16 // The backend has no numeric record for this image dimension.
            } else {
                2 // Numeric metadata is available for both SRV and UAV image views.
            };
            if let Some(Src::Val(v)) = srcs.first() {
                stack.push((*v, role));
            }
        }
    }
    while let Some((v, role)) = stack.pop() {
        let bits = roles.entry(v).or_default();
        if *bits & role == role {
            continue;
        }
        *bits |= role;
        let mut push = |s: Src| {
            if let Src::Val(v) = s {
                stack.push((v, role));
            }
        };
        if let Some(writes) = slot_flow.get(&v) {
            writes.iter().copied().for_each(&mut push);
            continue;
        }
        match f.vals[v.0 as usize].def {
            ValDef::Phi { block, index } => f.blocks[block].phis[index]
                .args
                .iter()
                .for_each(|(_, s)| push(*s)),
            ValDef::Inst { block, index } => {
                let i = &f.blocks[block].insts[index];
                if lane_copy(i, lanes) || matches!(lanes.get(&i.instr.at), Some(LaneUse::Copy)) {
                    if let Some(k) = i.dsts.iter().position(|d| d.1 == v) {
                        if let Some(s) = i.srcs.first().and_then(|srcs| srcs.get(k)) {
                            push(*s);
                        }
                    }
                }
            }
            ValDef::Arg => {}
        }
    }
    roles
}

/// The words of one descriptor in a table load: a sixteen-dword load holds two image
/// descriptors of eight words, every other width is one descriptor.
fn descriptor_width(n: usize) -> usize {
    if n == 16 {
        8
    } else {
        n
    }
}

/// For each spill-slot read (keyed by its destination), the writes of its slot that reach
/// it: walking back from the read through its block and then the predecessors until every
/// path meets a write of the slot. A path that reaches the entry without one cannot be
/// decided, so the read takes every write of the slot, as a flow-insensitive scan would.
fn slot_flow(f: &Func, lanes: &HashMap<usize, LaneUse>) -> HashMap<Val, Vec<Src>> {
    type Slot = (u16, u8);
    // Per block, in order: a write (`Some(src)`) or a read (with its destination) of each slot.
    type Event = (usize, Slot, Option<Src>, Option<Val>);
    let mut events: Vec<Vec<Event>> = vec![Vec::new(); f.blocks.len()];
    let mut all: HashMap<Slot, Vec<Src>> = HashMap::default();
    for (b, blk) in f.blocks.iter().enumerate() {
        for (k, i) in blk.insts.iter().enumerate() {
            match lanes.get(&i.instr.at) {
                Some(&LaneUse::SlotWrite { vgpr, lane }) => {
                    if let Some(&s) = i.srcs.first().and_then(|s| s.first()) {
                        all.entry((vgpr, lane)).or_default().push(s);
                        events[b].push((k, (vgpr, lane), Some(s), None));
                    }
                }
                Some(&LaneUse::SlotRead { vgpr, lane }) => {
                    if let Some(d) = i.dsts.first() {
                        events[b].push((k, (vgpr, lane), None, Some(d.1)));
                    }
                }
                _ => {}
            }
        }
    }
    let last_write = |b: usize, slot: Slot, before: usize| {
        events[b]
            .iter()
            .rev()
            .find(|e| e.0 < before && e.1 == slot && e.2.is_some())
            .and_then(|e| e.2)
    };
    let mut out = HashMap::default();
    for (b, evs) in events.iter().enumerate() {
        for &(k, slot, _, dst) in evs {
            let Some(dst) = dst else { continue };
            let mut found = Vec::new();
            let mut undecided = false;
            if let Some(s) = last_write(b, slot, k) {
                found.push(s);
            } else {
                let mut seen = HashSet::default();
                let mut work: Vec<usize> = f.blocks[b].preds.clone();
                undecided = f.blocks[b].preds.is_empty() || b == f.entry;
                while let Some(p) = work.pop() {
                    if !seen.insert(p) {
                        continue;
                    }
                    if let Some(s) = last_write(p, slot, usize::MAX) {
                        found.push(s);
                    } else {
                        undecided |= p == f.entry || f.blocks[p].preds.is_empty();
                        work.extend(f.blocks[p].preds.iter().copied());
                    }
                }
            }
            if undecided || found.is_empty() {
                found = all.get(&slot).cloned().unwrap_or_default();
            }
            found.dedup();
            out.insert(dst, found);
        }
    }
    out
}

/// Bits backed by the view record, not by the opaque heap tag/index. Layout facts
/// (independent implementations, unverified): the console's 16-bit image dimensions;
/// the V# stride and generic GFX10 T# fields.
/// Eight-word table loads use the T# metadata path even for size-only queries,
/// which need no image operand. The metadata reader checks the view's image kind.
/// Bound-range counts likewise retain their guarded metadata path without a buffer
/// operand. An incompatible operand role still refuses the read. Buffer stride and
/// selectors require a proven buffer use, since a four-word load also fits a sampler.
fn numeric_fields(width: usize, word: usize, role: u32) -> u32 {
    match (width, word, role) {
        (8, 1, 0 | 2) => 0xc000_0000, // WIDTH low two bits
        (8, 2, 0 | 2) => 0x3fff_ffff, // console WIDTH high fourteen bits, HEIGHT
        (8, 3, 0 | 2) => 0xf00f_f000, // BASE_LEVEL, LAST_LEVEL, TYPE
        // DEPTH, BASE_ARRAY. Console code reads the depth as sixteen bits. The view record
        // keeps bits 13-15 of word 4 zero (`depth & 0x1fff | base_array << 16`) and D3D12
        // bounds depth and array size at 2048, so a sixteen-bit read is the exact value.
        (8, 4, 0 | 2) => u32::MAX,
        (4, 1, 1) => 0x3fff_0000,  // STRIDE
        (4, 2, 0 | 1) => u32::MAX, // NUM_RECORDS
        (4, 3, 1) => 0x0000_0fff,  // DST_SEL
        _ => 0,
    }
}

fn numeric_field_name(width: usize, word: usize, mask: u32, role: u32) -> &'static str {
    if role == 4 {
        return match word {
            0 => "sampler clamp/filter/aniso fields",
            1 => "sampler MIN_LOD/MAX_LOD",
            2 => "sampler LOD_BIAS/filter fields",
            _ => "sampler border/metadata fields",
        };
    }
    match (width, word) {
        (_, 0) => "BASE_ADDRESS",
        (8, 1) if mask & 0xff != 0 => "BASE_ADDRESS_HI",
        (8, 1) if mask & 0x1ff0_0000 != 0 => "FORMAT",
        (8, 1) if mask & 0xc000_0000 != 0 => "WIDTH",
        (8, 1) => "MIN_LOD or resource flags",
        (8, 2) if mask & 0x3fff_ffff != 0 => "WIDTH/HEIGHT",
        (8, 2) => "resource flags or reserved bits",
        (8, 3) if mask & 0xfff != 0 => "DST_SEL",
        (8, 3) if mask & 0xf000_0000 != 0 => "TYPE",
        (8, 3) if mask & 0x000f_f000 != 0 => "BASE_LEVEL/LAST_LEVEL",
        (8, 3) => "SW_MODE or resource flags",
        (8, 4) => "DEPTH or BASE_ARRAY",
        (8, 5) => "MAX_MIP or metadata flags",
        (8, _) => "metadata address or compression flags",
        (4, 1) if mask & 0xffff != 0 => "BASE_ADDRESS_HI",
        (4, 1) if mask & 0x3fff_0000 != 0 => "STRIDE",
        (4, 1) => "buffer flags",
        (4, 2) => "NUM_RECORDS",
        (4, 3) if mask & 0xfff != 0 => "DST_SEL",
        (4, 3) if mask & 0x7f000 != 0 => "FORMAT",
        (4, 3) => "buffer flags",
        _ => "unknown descriptor field",
    }
}

/// Transfer the demanded result bits through simple integer operations. Anything else
/// consumes all operand bits. In particular arithmetic, compares and dynamic extracts do
/// not constitute a proof that an opaque address/format bit is irrelevant.
fn bit_inputs(i: &Inst, result: u32) -> Option<Vec<u32>> {
    if i.instr.sdwa.is_some() || i.instr.dpp.is_some() || i.instr.mods != Default::default() {
        return None;
    }
    let at = |n: usize| i.srcs.get(n)?.first().copied();
    let constant = |n: usize| match at(n) {
        Some(Src::Const(k)) => Some(k),
        _ => None,
    };
    let name = i.instr.name();
    if is_copy(i) || name == "v_mov_b32" {
        return Some(vec![result; i.srcs.len()]);
    }
    let pair = match name {
        "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
            // The conversion observes one byte, irrespective of which float result bits
            // are read. In particular bytes 0..2 of T# word 2 never read its opaque flags.
            let byte = u32::from(name.as_bytes()[name.len() - 1] - b'0');
            return Some(vec![if result == 0 { 0 } else { 0xff << (8 * byte) }]);
        }
        "s_and_b32" | "v_and_b32" => [
            result & constant(1).unwrap_or(u32::MAX),
            result & constant(0).unwrap_or(u32::MAX),
        ],
        "s_or_b32" | "v_or_b32" => [
            result & !constant(1).unwrap_or(0),
            result & !constant(0).unwrap_or(0),
        ],
        "s_xor_b32" | "v_xor_b32" => [result; 2],
        "s_lshr_b32" => [result << (constant(1)? & 31), 0],
        "s_lshl_b32" => [result >> (constant(1)? & 31), 0],
        "s_bfe_u32" => {
            let control = constant(1)?;
            let offset = control & 31;
            let width = ((control >> 16) & 0x7f).min(32 - offset);
            let field = u32::MAX.checked_shr(32 - width).unwrap_or(0);
            [(result & field) << offset, 0]
        }
        "v_alignbit_b32" => {
            let shift = constant(2)? & 31;
            return Some(vec![
                result.checked_shr(32 - shift).unwrap_or(0),
                result << shift,
                0,
            ]);
        }
        _ => return None,
    };
    Some(pair.to_vec())
}

/// Follow plain copies (`v_mov_b32`, `s_mov_b32`, `s_mov_b64`) back to the value they hold.
fn copy_root(mut v: Val, defs: &HashMap<Val, (&Inst, usize)>) -> Val {
    for _ in 0..64 {
        let Some(&(d, k)) = defs.get(&v) else {
            break;
        };
        let simple =
            d.instr.sdwa.is_none() && d.instr.dpp.is_none() && d.instr.mods == Default::default();
        let name = d.instr.name();
        let step = match (simple, name, d.srcs.as_slice()) {
            (true, "v_mov_b32" | "s_mov_b32", [s]) => s.first(),
            (true, "s_mov_b64", [s]) => s.get(k),
            _ => None,
        };
        match step {
            Some(Src::Val(n)) => v = *n,
            _ => break,
        }
    }
    v
}

/// Dword `k` of an integer equality compare whose two operands are a value and a
/// `v_readfirstlane` of that same value, in a waterfall or of a value every lane holds. Both
/// sides are then equal in every lane whatever the bits are: the compare reads none of them.
fn self_compared(
    i: &Inst,
    k: usize,
    defs: &HashMap<Val, (&Inst, usize)>,
    lanes: &HashMap<usize, LaneUse>,
) -> bool {
    let name = i.instr.name();
    let eq = ["v_cmp_eq_", "v_cmp_ne_", "v_cmpx_eq_", "v_cmpx_ne_"]
        .iter()
        .any(|p| {
            name.strip_prefix(p)
                .is_some_and(|t| matches!(t, "u32" | "i32" | "u64" | "i64"))
        });
    if !eq
        || i.instr.sdwa.is_some()
        || i.instr.dpp.is_some()
        || i.instr.mods != Default::default()
        || i.srcs.len() != 2
    {
        return false;
    }
    let (Some(Src::Val(a)), Some(Src::Val(b))) = (i.srcs[0].get(k), i.srcs[1].get(k)) else {
        return false;
    };
    let fed_by = |r: Val, x: Val| {
        let Some(&(d, _)) = defs.get(&r) else {
            return false;
        };
        d.instr.name() == "v_readfirstlane_b32"
            && matches!(
                lanes.get(&d.instr.at),
                Some(LaneUse::Copy | LaneUse::Waterfall)
            )
            && matches!(d.srcs.first().and_then(|s| s.first()),
                Some(Src::Val(y)) if copy_root(*y, defs) == copy_root(x, defs))
    };
    // The lane value may itself reach the compare through copies.
    let (ra, rb) = (copy_root(*a, defs), copy_root(*b, defs));
    fed_by(ra, rb) || fed_by(rb, ra)
}

/// A backwards bit-demand fixed point. Only shader-local analysis data is retained, and
/// every value's mask grows monotonically (at most 32 bits). Copies, agreeing or mixed
/// phis, and spills all transfer demand, including cycles; unused joins need no bytes.
/// A vector write whose only use of the old value of its destination is the select of the
/// lanes a guard turns off.
fn plain_write(i: &Inst, lanes: &HashMap<usize, LaneUse>) -> bool {
    (matches!(i.instr.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Ds)
        || (i.instr.enc == Enc::Mimg && !(i.instr.img.d16 || i.instr.img.tfe || i.instr.img.lwe))
        || (i.instr.enc == Enc::Mubuf
            && i.instr.name().starts_with("buffer_load")
            && !(i.instr.mem.tfe || i.instr.mem.lds)))
        && i.instr.sdwa.is_none()
        && i.instr.dpp.is_none()
        && i.instr.mods == Default::default()
        && match lanes.get(&i.instr.at) {
            None => true,
            Some(LaneUse::Quad { .. }) => i.instr.name() == "ds_swizzle_b32",
            _ => false,
        }
        && !["16", "pk"].iter().any(|t| i.instr.name().contains(t))
}

fn exec_words(i: &Inst) -> Vec<(Reg, Src)> {
    i.imps
        .iter()
        .filter(|(r, _)| matches!(r, Reg::ExecLo | Reg::ExecHi))
        .copied()
        .collect()
}

/// `i` reads `s` only in the lanes the write that defined it ran in: both run under the same
/// EXEC value (every word of it), and `i` reads no other lane than its own.
fn same_lanes(
    i: &Inst,
    s: &Src,
    defs: &HashMap<Val, (&Inst, usize)>,
    lanes: &HashMap<usize, LaneUse>,
) -> bool {
    let Src::Val(v) = s else { return false };
    let Some(&(d, _)) = defs.get(v) else {
        return false;
    };
    let e = exec_words(i);
    !e.is_empty()
        && matches!(i.instr.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc)
        && i.instr.dpp.is_none()
        && !lanes.contains_key(&i.instr.at)
        && exec_words(d) == e
}

#[allow(clippy::too_many_arguments)]
fn numeric_demand(
    f: &Func,
    loaded: &HashSet<Val>,
    lanes: &HashMap<usize, LaneUse>,
    guards: &[Vec<Guard>],
    cooperative: bool,
    slot_flow: &HashMap<Val, Vec<Src>>,
    image_words: &HashMap<Val, u32>,
    constants: &HashSet<Val>,
) -> HashMap<Val, u32> {
    let mut demand: HashMap<Val, u32> = HashMap::default();
    // the bits read in lanes the defining write did not run in (`demand` has them all)
    let mut outer: HashMap<Val, u32> = HashMap::default();
    let defs: HashMap<Val, (&Inst, usize)> = f
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .flat_map(|i| i.dsts.iter().enumerate().map(move |(k, d)| (d.1, (i, k))))
        .collect();
    loop {
        let mut changed = false;
        let mut next = Vec::new();
        for (b, blk) in f.blocks.iter().enumerate() {
            for p in &blk.phis {
                let mask = demand.get(&p.dst).copied().unwrap_or(0);
                // A word of a loaded image or sampler descriptor that joins a value the code
                // computed is a register the compiler reused: the number read after the
                // join is the computed one. No shader can observe the base address, the
                // array base or the filter and clamp state of a view, so the opaque bits of
                // the descriptor edge are never read as numbers (the source's value there
                // is undefined); only the bits a view record reconstructs (sizes, mips,
                // type, depth and array base) keep their demand. A constant on the other edge is no computed
                // value: phi(word, 0) tested against zero is a null-descriptor test, which
                // reads the descriptor itself, so such a join keeps its whole demand.
                let mixed = p
                    .args
                    .iter()
                    .any(|(_, s)| matches!(s, Src::Val(v) if image_words.contains_key(v)))
                    && p.args.iter().any(|(_, s)| {
                        matches!(s, Src::Val(v) if !image_words.contains_key(v)
                        && *v != p.dst
                        && !constants.contains(v))
                    });
                next.extend(p.args.iter().map(|(_, s)| match s {
                    Src::Val(v) if mixed => (
                        *s,
                        mask & image_words.get(v).copied().unwrap_or(u32::MAX),
                        false,
                    ),
                    _ => (*s, mask, false),
                }));
            }
            for (k, i) in blk.insts.iter().enumerate() {
                if matches!(
                    lanes.get(&i.instr.at),
                    Some(LaneUse::SlotWrite { .. } | LaneUse::SlotRead { .. })
                ) {
                    continue;
                }
                let result = i.dsts.iter().fold(0, |mask, (reg, v)| {
                    let bits = demand.get(v).copied().unwrap_or(0);
                    // SCC observes whether the entire integer result is zero.
                    mask | if *reg == Reg::Scc && bits != 0 {
                        u32::MAX
                    } else {
                        bits
                    }
                });
                let masks = if matches!(
                    lanes.get(&i.instr.at),
                    Some(LaneUse::Copy | LaneUse::FirstLane | LaneUse::Waterfall)
                ) {
                    Some(vec![result; i.srcs.len()])
                } else {
                    bit_inputs(i, result)
                };
                for (j, srcs) in i.srcs.iter().enumerate() {
                    let symbolic = descriptor_operand(i, j, i.srcs.len())
                        && matches!(srcs.first(), Some(Src::Val(v)) if loaded.contains(v));
                    if symbolic {
                        continue;
                    }
                    if is_copy(i) {
                        // A 64-bit copy has separate demand for its two dwords.
                        for (k, s) in srcs.iter().enumerate() {
                            let mask = i
                                .dsts
                                .get(k)
                                .and_then(|d| demand.get(&d.1))
                                .copied()
                                .unwrap_or(0);
                            next.push((*s, mask, false));
                        }
                    } else {
                        let mask = masks.as_ref().map_or(u32::MAX, |m| m[j]);
                        next.extend(srcs.iter().enumerate().filter_map(|(k, s)| {
                            let same = masks.is_none() && self_compared(i, k, &defs, lanes);
                            let local = same_lanes(i, s, &defs, lanes);
                            (!same).then_some((*s, mask, local))
                        }));
                    }
                }
                // A masked vector write may preserve its old value. Other implicit
                // operands (EXEC, carry, condition) conservatively consume all bits.
                // The emitter selects the old value of a plain vector write only in the lanes
                // an `Active` guard (or a cooperative program) turns off.
                let old_unused =
                    guards[b][k] != Guard::Active && !cooperative && plain_write(i, lanes);
                // An `Active` write replaces the old value in its own lanes: the old value is
                // read only where the result is read outside them.
                let replaced =
                    guards[b][k] == Guard::Active && !cooperative && plain_write(i, lanes);
                for (reg, s) in &i.imps {
                    let is_dst = i.dsts.iter().any(|d| d.0 == *reg);
                    if old_unused && is_dst {
                        continue;
                    }
                    let mask = i
                        .dsts
                        .iter()
                        .find(|d| d.0 == *reg)
                        .map(|d| {
                            let m = if replaced { &outer } else { &demand };
                            m.get(&d.1).copied().unwrap_or(0)
                        })
                        .unwrap_or(u32::MAX);
                    next.push((*s, mask, false));
                }
            }
            if let Term::Branch { cond, .. } = &blk.term {
                next.extend(cond.iter().map(|(_, s)| (*s, u32::MAX, false)));
            }
        }
        for (dst, writes) in slot_flow {
            let mask = demand.get(dst).copied().unwrap_or(0);
            next.extend(writes.iter().map(|s| (*s, mask, false)));
        }
        for (s, mask, local) in next {
            if mask == 0 {
                continue;
            }
            if let Src::Val(v) = s {
                if !local {
                    let o = outer.entry(v).or_default();
                    if mask & !*o != 0 {
                        *o |= mask;
                        changed = true;
                    }
                }
                let bits = demand.entry(v).or_default();
                if mask & !*bits != 0 {
                    *bits |= mask;
                    changed = true;
                }
            }
        }
        if !changed {
            return demand;
        }
    }
}

pub(in crate::shader::spirv) fn analyze(
    f: &Func,
    io: &StageIo,
    lanes: &HashMap<usize, LaneUse>,
    guards: &[Vec<Guard>],
    cooperative: bool,
    code: &super::code_data::CodeValues,
) -> Result<Analysis, SpirvError> {
    let (tables, spill) = (io.tables(), io.spill());
    let used = match io {
        StageIo::Compute(c) => c.used.as_slice(),
        StageIo::Mesh(m) => m.used.as_slice(),
        _ => &[],
    };
    let spill_loads = super::user_data::loads(f, spill)?;
    let spilled = spill_loads
        .keys()
        .flat_map(|&(b, k)| f.blocks[b].insts[k].dsts.iter().map(|d| d.1))
        .collect();
    let mut a = Analysis {
        spill_loads,
        spilled,
        pointer_loads: HashMap::default(),
        unbuilt: HashSet::default(),
        pointers: Vec::new(),
        table_loads: HashMap::default(),
        origin: HashMap::default(),
        loaded: HashSet::default(),
        numeric_loads: HashSet::default(),
        zero_edges: HashSet::default(),
        shadow_samplers: HashSet::default(),
        shadow_values: HashSet::default(),
        shadow_registers: HashSet::default(),
        numeric_buffers: HashSet::default(),
        device_words: HashSet::default(),
        memory_addresses: false,
        image_writes: f.blocks.iter().any(|blk| {
            blk.insts.iter().any(|i| {
                let n = i.instr.name();
                n.starts_with("image_store") || n.starts_with("image_atomic")
            })
        }),
    };
    for (b, blk) in f.blocks.iter().enumerate() {
        for (k, i) in blk.insts.iter().enumerate() {
            let name = i.instr.name();
            if i.instr.enc != Enc::Smem
                || !name.starts_with("s_load_dword")
                || a.spill_loads.contains_key(&(b, k))
            {
                continue;
            }
            let Some(&[lo, hi]) = i.srcs.first().map(Vec::as_slice) else {
                continue;
            };
            let Some(n) = table_of(f, tables, &a.spill_loads, lo, 0) else {
                // the program's own constant data (`code_load` proves or refuses it),
                // however its index was read
                if code.has(lo) || code.has(hi) {
                    continue;
                }
                if spill && (from_spill_address(f, lo, 0) || from_spill_address(f, hi, 0)) {
                    let Some((dword, pointer)) = pointer_load(f, io, &a.spill_loads, i) else {
                        return refuse("a user-data address whose complete load range cannot be proved inside the root block");
                    };
                    if !super::user_data::add_pointer(&mut a.pointers, pointer) {
                        return refuse("a root-constant word used as two kinds of pointer");
                    }
                    a.pointer_loads.insert((b, k), dword);
                }
                continue;
            };
            if !high_is_zero(f, hi, 0) {
                return refuse("a table address with a high dword");
            }
            a.table_loads.insert((b, k), n);
            a.loaded.insert(i.dsts[0].1);
            if i.dsts.len() == 16 {
                // two consecutive image descriptors: the second head is its own table slot
                a.loaded.insert(i.dsts[8].1);
            }
            // the slot's constant offset: what the program added to the table's address,
            // the immediate and a constant SGPR offset
            let soff = match i.srcs.get(1).and_then(|s| s.first()) {
                None => Some(0),
                Some(Src::Const(k)) => Some(*k),
                Some(_) => None,
            };
            if let (Some((t, add)), Some(soff)) =
                (table_addend(f, tables, &a.spill_loads, lo, 0), soff)
            {
                let at = add
                    .wrapping_add(soff)
                    .wrapping_add(i.instr.mem.offset as u32);
                let width = descriptor_width(i.dsts.len());
                a.origin.extend(
                    i.dsts
                        .iter()
                        .enumerate()
                        .map(|(w, d)| (d.1, (t, at.wrapping_add(32 * (w / width) as u32)))),
                );
            }
        }
    }
    if a.loaded.is_empty() {
        a.unbuilt = unbuilt_reads(f, &a);
        a.memory_addresses = reads_memory_addresses(f, &a, code);
        return Ok(a);
    }
    // Spill slots (`LaneUse::SlotWrite` / `SlotRead`, an SGPR spilled to a VGPR lane): a read
    // passes on the writes of its slot that reach it, like a copy.
    let slot_flow = slot_flow(f, lanes);
    let mut flow: HashMap<Val, Vec<Src>> = HashMap::default();
    for blk in &f.blocks {
        for p in &blk.phis {
            if !p.args.is_empty() {
                flow.insert(p.dst, p.args.iter().map(|(_, s)| *s).collect());
            }
        }
        for i in blk.insts.iter().filter(|i| lane_copy(i, lanes)) {
            for (j, (reg, val)) in i.dsts.iter().enumerate() {
                if *reg != Reg::Scc {
                    if let Some(s) = i.srcs.first().and_then(|s| s.get(j)) {
                        flow.insert(*val, vec![*s]);
                    }
                }
            }
        }
    }
    for (dst, writes) in &slot_flow {
        if !writes.is_empty() {
            flow.insert(*dst, writes.clone());
        }
    }
    let roles = descriptor_roles(f, lanes, &slot_flow);
    // The words of the image and sampler descriptors, and the copies and joins of only such
    // words, with the bits a view record gives.
    let mut image_words: HashMap<Val, u32> = HashMap::default();
    for &(b, k) in a.table_loads.keys() {
        let i = &f.blocks[b].insts[k];
        let width = descriptor_width(i.dsts.len());
        for (word, (_, v)) in i.dsts.iter().enumerate() {
            let role = roles
                .get(&i.dsts[word / width * width].1)
                .copied()
                .unwrap_or(0);
            if role == 2 || role == 4 {
                image_words.insert(*v, numeric_fields(width, word % width, role));
            }
        }
    }
    loop {
        let before = image_words.len();
        for (dst, srcs) in &flow {
            if image_words.contains_key(dst) {
                continue;
            }
            let mut keep = u32::MAX;
            let mut any = false;
            // an undefined edge (the register no path before the join wrote) carries no word
            let all = srcs.iter().all(|s| match s {
                Src::Val(v) if v == dst => true,
                Src::Val(v) => image_words.get(v).is_some_and(|m| {
                    keep &= m;
                    any = true;
                    true
                }),
                Src::Undef => true,
                _ => false,
            });
            if all && any {
                image_words.insert(*dst, keep);
            }
        }
        if image_words.len() == before {
            break;
        }
    }
    // Values that are copies and joins of constants only: not a value the code computed.
    let mut constants: HashSet<Val> = HashSet::default();
    loop {
        let before = constants.len();
        for (dst, srcs) in &flow {
            if constants.contains(dst) {
                continue;
            }
            let all = srcs.iter().all(|s| match s {
                Src::Val(v) if v == dst => true,
                Src::Val(v) => constants.contains(v),
                Src::Const(_) => true,
                _ => false,
            });
            if all && srcs.iter().any(|s| !matches!(s, Src::Val(v) if v == dst)) {
                constants.insert(*dst);
            }
        }
        if constants.len() == before {
            break;
        }
    }
    // Numeric demand follows copies, phis and scalar spills even when they also carry
    // ordinary numbers. A dead phi reads no bits; a descriptor operand still needs its
    // symbolic identity, so a mixed phi must not silently become a built descriptor.
    // A V# proven by a buffer operand or an exact four-dword SRV/UAV row, and whose opaque
    // words are read, is not symbolic: its load gives the whole V# of the view record
    // (a device address, not a title one), the
    // loads it joins with go the same way, and the program's arithmetic and its use as a
    // built buffer then agree. Loop until no further load switches.
    let mut seeds = a.loaded.clone();
    // A phi that joins an index with a computed number, in a register a waterfall loop reads,
    // is an index when no number is read from it. The loop compares and samples with the
    // register in every active lane, so the lanes of the computed input iterate on a value the
    // program cannot depend on: the compiler reused the register, and only the lanes of the
    // loaded input have a descriptor. Without a waterfall the computed value is a descriptor
    // the code built, which has no table index.
    let mut lenient: HashSet<Val> = HashSet::default();
    {
        let phis: HashSet<Val> = f
            .blocks
            .iter()
            .flat_map(|b| &b.phis)
            .filter(|p| !p.args.is_empty())
            .map(|p| p.dst)
            .collect();
        let mut work: Vec<Val> = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| {
                i.instr.name() == "v_readfirstlane_b32"
                    && lanes.get(&i.instr.at) == Some(&LaneUse::Waterfall)
            })
            .filter_map(|i| match i.srcs.first().and_then(|s| s.first()) {
                Some(Src::Val(v)) => Some(*v),
                _ => None,
            })
            .collect();
        let mut seen = HashSet::default();
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if phis.contains(&v) {
                lenient.insert(v);
            }
            for s in flow.get(&v).into_iter().flatten() {
                if let Src::Val(u) = s {
                    work.push(*u);
                }
            }
        }
    }
    let demand = loop {
        a.loaded = index_closure(&seeds, &flow, &lenient);
        // The join of an index with a computed number is a descriptor word too: the number
        // read after a further join with computed values is the computed one.
        let mut words = image_words.clone();
        loop {
            let before = words.len();
            for p in lenient.iter().filter(|p| a.loaded.contains(p)) {
                if words.contains_key(p) {
                    continue;
                }
                let masks: Vec<u32> = flow[p]
                    .iter()
                    .filter_map(|s| match s {
                        Src::Val(v) => words.get(v).copied(),
                        _ => None,
                    })
                    .collect();
                if let Some(keep) = masks.into_iter().reduce(|x, y| x & y) {
                    words.insert(*p, keep);
                }
            }
            if words.len() == before {
                break;
            }
        }
        let demand = numeric_demand(
            f,
            &a.loaded,
            lanes,
            guards,
            cooperative,
            &slot_flow,
            &words,
            &constants,
        );
        let mut grew = false;
        let strict = index_closure(&seeds, &flow, &HashSet::default());
        let read = |p: &Val| !strict.contains(p) && demand.get(p).copied().unwrap_or(0) != 0;
        if lenient.iter().any(read) {
            lenient.retain(|p| !read(p));
            grew = true;
        }
        for (b, blk) in f.blocks.iter().enumerate() {
            for (k, i) in blk.insts.iter().enumerate() {
                if !a.table_loads.contains_key(&(b, k))
                    || a.numeric_buffers.contains(&(b, k))
                    || i.dsts.len() != 4
                {
                    continue;
                }
                let role = roles.get(&i.dsts[0].1).copied().unwrap_or(0);
                let view_address = role == 0
                    && a.origin.get(&i.dsts[0].1).is_some_and(|&(sgpr, offset)| {
                        offset % 32 == 0
                            && used.iter().any(|u| {
                                u.sgpr == sgpr
                                    && u.offset == offset
                                    && matches!(u.kind, 0 | 3)
                                    && u.dwords == 4
                            })
                    });
                if role != 1 && !view_address {
                    continue;
                }
                let opaque = i.dsts.iter().enumerate().any(|(word, (_, v))| {
                    demand.get(v).copied().unwrap_or(0) & !numeric_fields(4, word, 1) != 0
                });
                if opaque {
                    a.numeric_buffers.insert((b, k));
                    seeds.remove(&i.dsts[0].1);
                    a.device_words.extend(i.dsts.iter().map(|d| d.1));
                    grew = true;
                }
            }
        }
        if !grew {
            break demand;
        }
    };
    let strict = index_closure(&seeds, &flow, &HashSet::default());
    for blk in &f.blocks {
        for p in blk
            .phis
            .iter()
            .filter(|p| a.loaded.contains(&p.dst) && !strict.contains(&p.dst))
        {
            for (pred, s) in &p.args {
                if !matches!(s, Src::Undef) && !matches!(s, Src::Val(v) if a.loaded.contains(v)) {
                    a.zero_edges.insert((*pred, p.dst));
                }
            }
        }
    }
    sampler_shadows(f, lanes, &flow, &slot_flow, &seeds, &roles, &mut a);
    // A table index may have several origins. Keep an exact table offset only when
    // all inputs agree; a cyclic or disagreeing origin can still use the run-time view.
    loop {
        let before = a.origin.len();
        for (&dst, srcs) in &flow {
            if !a.loaded.contains(&dst) || a.origin.contains_key(&dst) {
                continue;
            }
            let mut from = srcs.iter().filter_map(|s| match s {
                Src::Val(v) if *v != dst => Some(a.origin.get(v).copied()),
                Src::Val(_) => None,
                _ => Some(None),
            });
            if let Some(Some(o)) = from.next() {
                if from.all(|x| x == Some(o)) {
                    a.origin.insert(dst, o);
                }
            }
        }
        if a.origin.len() == before {
            break;
        }
    }
    for (b, blk) in f.blocks.iter().enumerate() {
        for (k, i) in blk.insts.iter().enumerate() {
            if !a.table_loads.contains_key(&(b, k)) || a.numeric_buffers.contains(&(b, k)) {
                continue;
            }
            let width = descriptor_width(i.dsts.len());
            for (word, (_, v)) in i.dsts.iter().enumerate() {
                let role = roles
                    .get(&i.dsts[word / width * width].1)
                    .copied()
                    .unwrap_or(0);
                let mask = demand.get(v).copied().unwrap_or(0);
                let missing = mask & !numeric_fields(width, word % width, role);
                if missing != 0 {
                    let slot = match a.origin.get(v) {
                        Some((sgpr, offset)) => format!("table s{sgpr}+{offset:#x}"),
                        None => "a dynamic or merged table slot".into(),
                    };
                    let kind = match role {
                        1 => "buffer operand",
                        2 => "image operand",
                        4 => "sampler operand",
                        16 => "image dimension has no numeric view record",
                        0 => "descriptor kind not proven",
                        _ => "inconsistent descriptor operand kinds",
                    };
                    return refuse(&format!(
                        "the words of a loaded descriptor used as numbers: word {word} \
                         ({}) bits {missing:#010x}, s_load_dwordx{} at +{:#x}, {slot}; \
                         the requested field is not reconstructed; {kind}",
                        numeric_field_name(width, word % width, missing, role),
                        i.dsts.len(),
                        i.instr.at
                    ));
                }
                if mask != 0 {
                    a.numeric_loads.insert((b, k));
                }
            }
        }
    }
    a.unbuilt = unbuilt_reads(f, &a);
    a.memory_addresses = reads_memory_addresses(f, &a, code);
    Ok(a)
}

// ---------------------------------------------------------------------------------------
// Emission state

/// The resource variables of the entry point, created on first use.
pub(in crate::shader::spirv) struct Res {
    analysis: Analysis,
    /// The root block pointer, computed in the entry block.
    pub(super) root: Option<u32>,
    /// `root` as an integer, for `branchless_load`: only in a translation that may emit one.
    pub(super) root_addr: Option<u32>,
    /// The push constant variable of the root block's address, and the root block type.
    pub(super) root_var: Option<(u32, u32)>,
    /// Sampled-image arrays by image dimension: `(variable, image type)`.
    textures: BTreeMap<u8, (u32, u32)>,
    /// The unsigned integer sampled images (binding 5) by image dimension: the views of
    /// integer formats (a stencil plane among them).
    int_textures: BTreeMap<u8, (u32, u32)>,
    sampler_array: Option<u32>,
    /// The comparison variants (binding 4), read by the depth compares.
    sampler_cmp_array: Option<u32>,
    /// Storage-image arrays by image dimension: `(variable, image type)` (set 0, binding 1).
    images: BTreeMap<u8, (u32, u32)>,
    /// The same binding with an unsigned (`false`) or signed (`true`) integer sampled type, by
    /// image dimension: the views of integer formats.
    int_images: BTreeMap<(u8, bool), (u32, u32)>,
    /// The same binding seen as `R32ui` images for the atomics, by image dimension.
    atomic_images: BTreeMap<u8, (u32, u32)>,
    /// The same, binding 3's `R64ui` views, for the 64-bit atomics.
    atomic64_images: BTreeMap<u8, (u32, u32)>,
    /// The workgroup memory (compute) and its size in dwords.
    lds: Option<u32>,
    /// The entry point needs linear groups of four for implicit compute derivatives.
    pub(super) compute_derivatives: bool,
    /// Static samplers: set 1, binding k = `samplers[k]`.
    pub(super) samplers: Vec<SamplerDesc>,
    static_vars: Vec<u32>,
    /// The constant array of the unified formats' element decodings.
    formats: Option<u32>,
    /// A `Function` variable the guarded loads write their result to.
    tmp: Option<u32>,
    /// The same for the high dword of a 64-bit result.
    tmp_hi: Option<u32>,
    /// One vec4 result shared by image loads with run-time binding selection.
    tmp_image: Option<u32>,
    /// The same for the storage reads chosen by the view's numeric class.
    tmp_storage: Option<u32>,
    /// The shared typed-load decode functions, by `d16`.
    decoders: [Option<u32>; 2],
    /// The shared typed-load site functions, by `d16`.
    sites: [Option<u32>; 2],
}

impl Res {
    /// Whether the entry reads a texture or a sampler of the bindless set, and whether it reads
    /// memory through an address that is not user data.
    pub(in crate::shader::spirv) fn flags(&self) -> (bool, bool, bool) {
        (
            !self.textures.is_empty()
                || !self.int_textures.is_empty()
                || !self.images.is_empty()
                || !self.int_images.is_empty()
                || !self.atomic_images.is_empty()
                || !self.atomic64_images.is_empty()
                || self.sampler_array.is_some()
                || self.sampler_cmp_array.is_some()
                || !self.samplers.is_empty(),
            self.analysis.memory_addresses,
            !self.images.is_empty()
                || !self.int_images.is_empty()
                || !self.atomic_images.is_empty()
                || !self.atomic64_images.is_empty(),
        )
    }

    pub(in crate::shader::spirv) fn pointers(&self) -> Vec<RootPointer> {
        self.analysis.pointers.clone()
    }

    pub(super) fn new(analysis: Analysis) -> Self {
        Self {
            analysis,
            root: None,
            root_addr: None,
            root_var: None,
            textures: BTreeMap::new(),
            int_textures: BTreeMap::new(),
            sampler_array: None,
            sampler_cmp_array: None,
            images: BTreeMap::new(),
            int_images: BTreeMap::new(),
            atomic_images: BTreeMap::new(),
            atomic64_images: BTreeMap::new(),
            lds: None,
            compute_derivatives: false,
            formats: None,
            samplers: Vec::new(),
            static_vars: Vec::new(),
            tmp: None,
            tmp_hi: None,
            tmp_image: None,
            tmp_storage: None,
            decoders: [None; 2],
            sites: [None; 2],
        }
    }
}

/// A shadow variable to store once its instruction has written: the value, or `None` for the
/// index the instruction writes in the register `Val` is in.
pub(super) type ShadowWrite = (u32, Option<u32>, Val);

/// A buffer: base address and size in bytes (both 64-bit), stride (32-bit).
struct Buf {
    base: u32,
    size: u32,
    stride: u32,
}

/// `(set, binding)` of the bindless arrays (`docs/shaders.md`, Resources).
const SET_BINDLESS: u32 = 0;
const BIND_SAMPLED: u32 = 0;
const BIND_STORAGE: u32 = 1;
/// The unsigned integer twins of binding 0: the integer sampled views, the others' indices
/// holding a hole of the same view type (`backend::vk::textures`), as binding 0 does at
/// theirs.
const BIND_SAMPLED_UINT: u32 = 5;
const BIND_SAMPLERS: u32 = 2;
/// The `R64_UINT` views of the 64-bit storage images (atomics only).
const BIND_ATOMIC64: u32 = 3;
/// The comparison variants of the heap samplers (`image_sample_c*`).
const BIND_SAMPLERS_CMP: u32 = 4;
/// The set of the static samplers.
const SET_STATIC: u32 = 1;
/// Byte offset in the view table of the feedback buffer's address (the unused words 6 and 7
/// of record 0), and of the first list word in that buffer (`backend/vk/feedback.rs`).
const FEEDBACK_SLOT: u64 = 24;
const FEEDBACK_HEADER: u64 = 16;

/// The encoded bits of one component of a format store and where they go: `raw` is
/// shifted into its place in the dword, `keep` holds the dword's other bits, `bits` is
/// the component width, `valid` the component's present/in-bounds/lane guard and
/// `aligned` the dword's device address.
struct EncodedStore {
    raw: u32,
    keep: u32,
    bits: u32,
    valid: u32,
    aligned: u32,
}

impl<'a> Tr<'a> {
    fn res(&mut self) -> &mut Res {
        &mut self.st().res
    }

    /// Whether the input of phi `dst` from block `pred` is a computed number the descriptor
    /// that joins it must not index with (`Analysis::zero_edges`).
    pub(super) fn zero_phi_edge(&mut self, pred: usize, dst: Val) -> bool {
        self.stage.is_some() && self.res().analysis.zero_edges.contains(&(pred, dst))
    }

    /// The shadow of `reg` in the half being emitted (`Analysis::shadow_registers`).
    pub(super) fn shadow_var(&mut self, reg: Reg) -> u32 {
        let high = self.half == 1 && matches!(reg, Reg::V(_));
        if let Some(&v) = self.shadows.get(&(reg, high)) {
            return v;
        }
        let tu = self.g.t_u32();
        let p = self.g.t_ptr(StorageClass::Private, tu);
        let zero = self.g.k(0);
        let v = self.g.m.global_var(p, StorageClass::Private, Some(zero));
        self.g
            .m
            .name(v, &format!("{reg}_index{}", if high { "_hi" } else { "" }));
        self.extra_iface.push(v);
        self.shadows.insert((reg, high), v);
        v
    }

    /// A phi's number stored in `reg` on an edge: it is no table index.
    pub(super) fn shadow_clear(&mut self, reg: Reg) {
        if self.stage.is_none() || !self.res().analysis.shadow_registers.contains(&reg) {
            return;
        }
        let zero = self.g.k(0);
        for half in 0..if self.s.paired { 2 } else { 1 } {
            self.half = half;
            let var = self.shadow_var(reg);
            self.g.store(var, zero);
        }
        self.half = 0;
    }

    /// What `i` does to the shadows, computed before it writes. A table load's index is the
    /// register itself once written.
    pub(super) fn shadow_before(&mut self, b: usize, k: usize, i: &Inst) -> R<Vec<ShadowWrite>> {
        let mut out = Vec::new();
        if self.stage.is_none() || self.res().analysis.shadow_registers.is_empty() {
            return Ok(out);
        }
        for (j, &(reg, val)) in i.dsts.iter().enumerate() {
            if !self.res().analysis.shadow_registers.contains(&reg) || self.s.masks.is_mask(val) {
                continue;
            }
            let var = self.shadow_var(reg);
            let load = self.res().analysis.table_loads.contains_key(&(b, k));
            if load && self.res().analysis.shadow_values.contains(&val) {
                out.push((var, None, val));
                continue;
            }
            let from = match i.srcs.first().and_then(|s| s.get(j)) {
                Some(&Src::Val(u)) if lane_copy(i, &self.s.masks.lanes) => {
                    let from = self.f.vals[u.0 as usize].reg;
                    (!self.s.masks.is_mask(u)
                        && self.res().analysis.shadow_registers.contains(&from))
                    .then_some(from)
                }
                _ => None,
            };
            let tu = self.g.t_u32();
            let mut value = match from {
                // a waterfall of a paired or cooperative program reads the first lane
                Some(from) if i.instr.name() == "v_readfirstlane_b32" => {
                    let var = self.shadow_var(from);
                    if self.paired_lane_read(i) {
                        self.paired_first_shadow(b, k, i, from)?
                    } else if self.s.cooperative {
                        let x = self.g.load(tu, var);
                        let pred = self.exec_pred(b, k, i)?;
                        self.cooperative_first(x, pred)?
                    } else {
                        self.g.load(tu, var)
                    }
                }
                Some(from) => {
                    let var = self.shadow_var(from);
                    self.g.load(tu, var)
                }
                None => self.g.k(0),
            };
            if matches!(reg, Reg::V(_)) {
                if let Some(active) = self.exec_pred(b, k, i)? {
                    let old = self.g.load(tu, var);
                    value = self.g.select(active, value, old);
                }
            }
            out.push((var, Some(value), val));
        }
        Ok(out)
    }

    pub(super) fn shadow_after(&mut self, writes: Vec<ShadowWrite>) -> R<()> {
        for (var, value, val) in writes {
            let value = match value {
                Some(v) => v,
                None => {
                    let x = self.read(Src::Val(val))?;
                    self.bits_of(x)
                }
            };
            self.g.store(var, value);
        }
        Ok(())
    }

    pub(super) fn t64(&mut self) -> u32 {
        self.g.m.capability(Capability::Int64);
        self.g.m.global(Op::TypeInt, None, &[64, 0])
    }

    fn k64(&mut self, v: u64) -> u32 {
        let t = self.t64();
        self.g
            .m
            .global(Op::Constant, Some(t), &[v as u32, (v >> 32) as u32])
    }

    pub(super) fn zext(&mut self, x: u32) -> u32 {
        let t = self.t64();
        self.g.op(Op::UConvert, t, &[x])
    }

    pub(super) fn add64(&mut self, a: u32, b: u32) -> u32 {
        let t = self.t64();
        self.g.op(Op::IAdd, t, &[a, b])
    }

    pub(super) fn add_k64(&mut self, a: u32, k: u64) -> u32 {
        let k = self.k64(k);
        self.add64(a, k)
    }

    pub(super) fn root(&self) -> u32 {
        self.stage
            .as_ref()
            .and_then(|s| s.res.root)
            .expect("the root block")
    }

    /// A `u32` at a device address.
    pub(super) fn bda_u32(&mut self, addr: u32) -> u32 {
        let tu = self.g.t_u32();
        let p = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, tu);
        let ptr = self.g.op(Op::ConvertUToPtr, p, &[addr]);
        // MemoryAccess Aligned, 4
        self.g.op(Op::Load, tu, &[ptr, 2, 4])
    }

    fn bda_store_u32(&mut self, addr: u32, v: u32) {
        let tu = self.g.t_u32();
        let p = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, tu);
        let ptr = self.g.op(Op::ConvertUToPtr, p, &[addr]);
        self.g.op0(Op::Store, &[ptr, v, 2, 4]);
    }

    /// A read-modify-write of the `u32` at a device address, at device scope with relaxed
    /// semantics: the old value.
    fn bda_atomic_u32(&mut self, op: Op, addr: u32, data: u32) -> u32 {
        let tu = self.g.t_u32();
        let p = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, tu);
        let ptr = self.g.op(Op::ConvertUToPtr, p, &[addr]);
        let (scope, sem) = (self.g.k(1), self.g.k(0));
        self.g.op(op, tu, &[ptr, scope, sem, data])
    }

    /// `fb + 16 + 4 * (skip + index)`: a word of the feedback buffer's list (`skip` 0) or marks.
    fn feedback_word(&mut self, fb: u32, skip: u32, index: u32) -> u32 {
        let (skip, index) = (self.zext(skip), self.zext(index));
        let t = self.t64();
        let sum = self.g.op(Op::IAdd, t, &[skip, index]);
        let two = self.g.k(2);
        let bytes = self.g.op(Op::ShiftLeftLogical, t, &[sum, two]);
        let at = self.add64(fb, bytes);
        self.add_k64(at, FEEDBACK_HEADER)
    }

    /// Records that the program samples (or reads, or writes) the image of registry index
    /// `index`, for a program that indexes the whole resource heap (`StageIo::whole_heap`):
    /// the CPU cannot tell which textures such a program reaches, so the host reads the list
    /// back after the submission (`backend/vk/feedback.rs`, which has the buffer's layout).
    /// Nothing is emitted for any other program. Word 6 of view record 0 holds the buffer's
    /// address, 0 when there is none; the first invocation to touch an index in a frame (its
    /// mark differs from the frame's stamp) appends it to the list.
    fn mark_sampled(&mut self, index: u32) {
        // Feedback is opt-in (`NATIV64_LAZY_TEX`): without it the SPIR-V carries no marks.
        if !self.io().whole_heap() || !crate::backend::vk::feedback::lazy_tex() {
            return;
        }
        self.st().marked = true;
        let vt = self.view_table();
        let at = self.add_k64(vt, FEEDBACK_SLOT);
        let t = self.t64();
        let p = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, t);
        let ptr = self.g.op(Op::ConvertUToPtr, p, &[at]);
        let fb = self.g.op(Op::Load, t, &[ptr, 2, 8]);
        let (tb, zero) = (self.g.t_bool(), self.k64(0));
        let has = self.g.op(Op::INotEqual, tb, &[fb, zero]);
        let done = self.guarded(Some(has), |t| {
            let at = |t: &mut Self, off: u64| t.add_k64(fb, off);
            let (a_stamp, a_count, a_cap, a_len) = (at(t, 0), at(t, 4), at(t, 8), at(t, 12));
            let stamp = t.bda_u32(a_stamp);
            let cap = t.bda_u32(a_cap);
            let len = t.bda_u32(a_len);
            let inside = t.g.op(Op::ULessThan, tb, &[index, len]);
            t.guarded(Some(inside), |t| {
                let mark = t.feedback_word(fb, cap, index);
                let seen = t.bda_u32(mark);
                let fresh = t.g.op(Op::INotEqual, tb, &[seen, stamp]);
                t.guarded(Some(fresh), |t| {
                    let old = t.bda_atomic_u32(Op::AtomicExchange, mark, stamp);
                    let mine = t.g.op(Op::INotEqual, tb, &[old, stamp]);
                    t.guarded(Some(mine), |t| {
                        let one = t.g.k(1);
                        let n = t.bda_atomic_u32(Op::AtomicIAdd, a_count, one);
                        let room = t.g.op(Op::ULessThan, tb, &[n, cap]);
                        t.guarded(Some(room), |t| {
                            let zero = t.g.k(0);
                            let slot = t.feedback_word(fb, zero, n);
                            t.bda_store_u32(slot, index);
                            Ok(())
                        })
                    })
                })
            })?;
            Ok(())
        });
        done.expect("a feedback mark cannot fail");
    }

    /// Element `index` of an image array (sampled or storage), the access recorded for the
    /// host first (`mark_sampled`).
    fn image_element(&mut self, var: u32, elem: u32, index: u32) -> u32 {
        self.mark_sampled(index);
        self.array_element(var, elem, index)
    }

    /// `table_base[n]` (member 1 of the root block).
    fn table_base(&mut self, n: u16) -> u32 {
        let t = self.t64();
        let p = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, t);
        let root = self.root();
        let (one, k) = (self.g.k(1), self.g.k(u32::from(n)));
        let a = self.g.op(Op::AccessChain, p, &[root, one, k]);
        self.g.op(Op::Load, t, &[a, 2, 8])
    }

    /// The registry index a table slot names. A slot past what is imported from the table base
    /// is past the committed memory of its heap (`rootblock::fill` asks for all of it): it reads as
    /// zeros, and its device address may not be mapped. Our slots hold `"nVEW"` and the
    /// registry index; any other slot (never written, a null descriptor, bytes the title wrote
    /// itself) names the null view, index 0: its index would be any number, and the view
    /// table and descriptor arrays are only as long as the registry.
    fn table_slot_index(&mut self, slot: u32, from: u32, reach: u32) -> R<u32> {
        let end = self.add_k64(from, 8);
        let tb = self.g.t_bool();
        let inside = self.g.op(Op::ULessThanEqual, tb, &[end, reach]);
        let tag = self.guarded_load(slot, inside)?;
        let at = self.add_k64(slot, 4);
        let raw = self.guarded_load(at, inside)?;
        let ours = self.g.k(crate::d3d12::descriptor::VIEW_TAG);
        let tagged = self.g.op(Op::IEqual, tb, &[tag, ours]);
        let null = self.g.k(crate::d3d12::descriptor::NULL_VIEW);
        Ok(self.g.select(tagged, raw, null))
    }

    /// `table_reach[n]` (member 3 of the root block): the bytes imported from `table_base[n]`.
    fn table_reach(&mut self, n: u16) -> u32 {
        let tu = self.g.t_u32();
        let p = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, tu);
        let root = self.root();
        let (three, k) = (self.g.k(3), self.g.k(u32::from(n)));
        let a = self.g.op(Op::AccessChain, p, &[root, three, k]);
        self.g.op(Op::Load, tu, &[a, 2, 4])
    }

    /// `view_table` (member 2 of the root block).
    fn view_table(&mut self) -> u32 {
        let t = self.t64();
        let p = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, t);
        let root = self.root();
        let two = self.g.k(2);
        let a = self.g.op(Op::AccessChain, p, &[root, two]);
        self.g.op(Op::Load, t, &[a, 2, 8])
    }

    /// The `Function` variable a guarded access writes its result to.
    fn tmp_var(&mut self) -> u32 {
        if let Some(v) = self.res().tmp {
            return v;
        }
        let tu = self.g.t_u32();
        let pf = self.g.t_ptr(StorageClass::Function, tu);
        let v = self.g.m.id();
        self.g.local(pf, v, None);
        self.res().tmp = Some(v);
        v
    }

    /// The `Function` variable of the high dword of a 64-bit result.
    fn tmp_hi_var(&mut self) -> u32 {
        if let Some(v) = self.res().tmp_hi {
            return v;
        }
        let tu = self.g.t_u32();
        let pf = self.g.t_ptr(StorageClass::Function, tu);
        let v = self.g.m.id();
        self.g.local(pf, v, None);
        self.res().tmp_hi = Some(v);
        v
    }

    /// The value at `addr` when `valid`, else 0.
    fn guarded_load(&mut self, addr: u32, valid: u32) -> R<u32> {
        self.g.guarded_loads += 1;
        if self.g.guarded_loads > self.g.branched_loads {
            return Ok(self.branchless_load(addr, valid));
        }
        let tmp = self.tmp_var();
        let tu = self.g.t_u32();
        let zero = self.g.k(0);
        self.g.store(tmp, zero);
        self.guarded(Some(valid), |t| {
            let v = t.bda_u32(addr);
            t.g.store(tmp, v);
            Ok(())
        })?;
        Ok(self.g.load(tu, tmp))
    }

    /// `guarded_load` without a branch: an invalid address reads the root block, which is
    /// always mapped, and the value is dropped.
    fn branchless_load(&mut self, addr: u32, valid: u32) -> u32 {
        let (tu, t64) = (self.g.t_u32(), self.t64());
        let mapped = self.res().root_addr.expect("the root block's address");
        let addr = self.g.op(Op::Select, t64, &[valid, addr, mapped]);
        let v = self.bda_u32(addr);
        let zero = self.g.k(0);
        self.g.op(Op::Select, tu, &[valid, v, zero])
    }

    pub(super) fn and(&mut self, a: u32, b: Option<u32>) -> u32 {
        match b {
            Some(b) => {
                let tb = self.g.t_bool();
                self.g.op(Op::LogicalAnd, tb, &[a, b])
            }
            None => a,
        }
    }

    // -----------------------------------------------------------------------------------
    // Buffers

    /// A buffer a registry index names: the view table's record (`{kind, format, address,
    /// size, stride, 0, 0}`, 32 bytes). A record of another kind is an empty buffer.
    fn loaded_buf(&mut self, index: u32) -> Buf {
        let rec = self.record(index);
        self.loaded_buf_at(rec)
    }

    /// [`Self::loaded_buf`] from the address of the record.
    fn loaded_buf_at(&mut self, rec: u32) -> Buf {
        let (tb, t64) = (self.g.t_bool(), self.t64());
        let at = |t: &mut Self, o: u64| {
            let a = t.add_k64(rec, o);
            t.bda_u32(a)
        };
        let kind = at(self, 0);
        let (lo, hi) = (at(self, 8), at(self, 12));
        let (size32, stride) = (at(self, 16), at(self, 20));
        let (lo, hi) = (self.zext(lo), self.zext(hi));
        let thirty_two = self.g.k(32);
        let hi = self.g.op(Op::ShiftLeftLogical, t64, &[hi, thirty_two]);
        let base = self.g.op(Op::BitwiseOr, t64, &[lo, hi]);
        let (all, one) = (self.g.k(u32::MAX), self.g.k(1));
        let unbounded = self.g.op(Op::IEqual, tb, &[size32, all]);
        let (s64, max) = (self.zext(size32), self.k64(u64::MAX));
        let size = self.g.op(Op::Select, t64, &[unbounded, max, s64]);
        let is_buf = self.g.op(Op::IEqual, tb, &[kind, one]);
        let none = self.k64(0);
        let size = self.g.op(Op::Select, t64, &[is_buf, size, none]);
        Buf { base, size, stride }
    }

    /// Proven size/type/mip fields of the image descriptor the registry index names,
    /// from its numeric view record (kind 2 or 3), independent of SRV/UAV image binding.
    fn texture_words(&mut self, index: u32) -> [u32; 4] {
        let rec = self.record(index);
        let tb = self.g.t_bool();
        let tu = self.g.t_u32();
        let kind = self.bda_u32(rec);
        let two = self.g.k(2);
        let three = self.g.k(3);
        let sampled = self.g.op(Op::IEqual, tb, &[kind, two]);
        let storage = self.g.op(Op::IEqual, tb, &[kind, three]);
        let is_texture = self.g.op(Op::LogicalOr, tb, &[sampled, storage]);
        [8, 12, 16, 20].map(|o| {
            let a = self.add_k64(rec, o);
            let w = self.bda_u32(a);
            let zero = self.g.k(0);
            self.g.op(Op::Select, tu, &[is_texture, w, zero])
        })
    }

    /// The four words of the V# of the view the registry index names, as the console would
    /// hold it, for a program that uses them as numbers: the base address
    /// (the device address of the record, which is what a built V# or a root descriptor
    /// holds here), the stride, `num_records`, the component selectors and the element
    /// format. Everything else (swizzling, tid, cache bits) is 0. A record that is not a
    /// buffer gives four zeros, a buffer of no bytes, as the symbolic path does.
    fn numeric_v_sharp(&mut self, index: u32) -> [u32; 4] {
        let rec = self.record(index);
        let kind = self.bda_u32(rec);
        let (tb, tu) = (self.g.t_bool(), self.g.t_u32());
        let one = self.g.k(1);
        let buffer = self.g.op(Op::IEqual, tb, &[kind, one]);
        let zero = self.g.k(0);
        let at = self.add_k64(rec, 8);
        let lo = self.bda_u32(at);
        let w0 = self.g.select(buffer, lo, zero);
        let at = self.add_k64(rec, 12);
        let hi = self.bda_u32(at);
        let mask = self.g.k(0xffff);
        let hi = self.g.op(Op::BitwiseAnd, tu, &[hi, mask]);
        let hi = self.g.select(buffer, hi, zero);
        let stride = self.buffer_field(index, 20, 0x3fff, 16);
        let w1 = self.g.op(Op::BitwiseOr, tu, &[hi, stride]);
        let w2 = self.num_records(index);
        let selectors = self.buffer_field(index, 28, 0xfff, 0);
        let format = self.buffer_field(index, 4, 0x0107_f000, 0);
        let w3 = self.g.op(Op::BitwiseOr, tu, &[selectors, format]);
        [w0, w1, w2, w3]
    }

    /// One exact field of a V# from registered buffer-view metadata. This cannot
    /// expose the host address stored in the same record as a native numeric address.
    fn buffer_field(&mut self, index: u32, offset: u64, mask: u32, shift: u32) -> u32 {
        let rec = self.record(index);
        let kind = self.bda_u32(rec);
        let at = self.add_k64(rec, offset);
        let value = self.bda_u32(at);
        let (tb, tu) = (self.g.t_bool(), self.g.t_u32());
        let one = self.g.k(1);
        let buffer = self.g.op(Op::IEqual, tb, &[kind, one]);
        let mask = self.g.k(mask);
        let value = self.g.op(Op::BitwiseAnd, tu, &[value, mask]);
        let shift = self.g.k(shift);
        let word = self.g.op(Op::ShiftLeftLogical, tu, &[value, shift]);
        let zero = self.g.k(0);
        self.g.select(buffer, word, zero)
    }

    /// Word 2 of the buffer descriptor of the registry index `index` names, from its view
    /// record (kind 1): the console's `num_records`, the size in bytes for a raw view (stride
    /// 0), else in elements of the stride (rounded up: a constant buffer's 16-byte rows);
    /// all ones for an unbounded size, 0 for a record of another kind.
    fn num_records(&mut self, index: u32) -> u32 {
        let rec = self.record(index);
        let (tb, tu) = (self.g.t_bool(), self.g.t_u32());
        let kind = self.bda_u32(rec);
        let at = self.add_k64(rec, 16);
        let size = self.bda_u32(at);
        let at = self.add_k64(rec, 20);
        let stride = self.bda_u32(at);
        let (zero, one, all) = (self.g.k(0), self.g.k(1), self.g.k(u32::MAX));
        // (size + stride - 1) / stride in 64 bits, a stride of 0 dividing by 1
        let raw = self.g.op(Op::IEqual, tb, &[stride, zero]);
        let div = self.g.select(raw, one, stride);
        let (s64, d64) = (self.zext(size), self.zext(div));
        let t64 = self.t64();
        let up = self.g.op(Op::IAdd, t64, &[s64, d64]);
        let k1 = self.k64(1);
        let up = self.g.op(Op::ISub, t64, &[up, k1]);
        let q = self.g.op(Op::UDiv, t64, &[up, d64]);
        let q = self.g.op(Op::UConvert, tu, &[q]);
        let unbounded = self.g.op(Op::IEqual, tb, &[size, all]);
        let q = self.g.select(unbounded, all, q);
        let is_buf = self.g.op(Op::IEqual, tb, &[kind, one]);
        self.g.select(is_buf, q, zero)
    }

    /// The address of view record `index`.
    fn record(&mut self, index: u32) -> u32 {
        let t64 = self.t64();
        let table = self.view_table();
        let i64 = self.zext(index);
        let five = self.g.k(5);
        let off = self.g.op(Op::ShiftLeftLogical, t64, &[i64, five]);
        self.add64(table, off)
    }

    /// The high dword of a 48-bit address held in the low 16 bits of `word`, sign-extended from
    /// bit 47 as the hardware does: a driver may place its device addresses in the upper half
    /// (RADV: `0xffff_8000_0000_0000` and up). Bits above 16 of `word` (a stride) are dropped.
    pub(super) fn sext48_hi(&mut self, word: u32) -> u32 {
        let (tb, tu) = (self.g.t_bool(), self.g.t_u32());
        let (mask16, fifteen, ones) = (self.g.k(0xffff), self.g.k(15), self.g.k(0xffff_0000));
        let hi = self.g.op(Op::BitwiseAnd, tu, &[word, mask16]);
        let neg = self.g.op(Op::ShiftRightLogical, tu, &[hi, fifteen]);
        let one = self.g.k(1);
        let neg = self.g.op(Op::IEqual, tb, &[neg, one]);
        let ext = self.g.op(Op::BitwiseOr, tu, &[hi, ones]);
        self.g.op(Op::Select, tu, &[neg, ext, hi])
    }

    /// A buffer built by the program: its four words are an RDNA2 V# (base in word 0 and
    /// the low 16 bits of word 1, stride in bits 16-29 of word 1, `num_records` in word 2;
    /// a stride scales `num_records`, -1 is unbounded).
    fn built_buf(&mut self, w: [u32; 4]) -> Buf {
        let (tb, tu, t64) = (self.g.t_bool(), self.g.t_u32(), self.t64());
        let (sixteen, mask14) = (self.g.k(16), self.g.k(0x3fff));
        let hi = self.sext48_hi(w[1]);
        let (lo, hi) = (self.zext(w[0]), self.zext(hi));
        let thirty_two = self.g.k(32);
        let hi = self.g.op(Op::ShiftLeftLogical, t64, &[hi, thirty_two]);
        let base = self.g.op(Op::BitwiseOr, t64, &[lo, hi]);
        let sh = self.g.op(Op::ShiftRightLogical, tu, &[w[1], sixteen]);
        let stride = self.g.op(Op::BitwiseAnd, tu, &[sh, mask14]);
        let (all, zero) = (self.g.k(u32::MAX), self.g.k(0));
        let unbounded = self.g.op(Op::IEqual, tb, &[w[2], all]);
        let raw = self.g.op(Op::IEqual, tb, &[stride, zero]);
        let (n64, s64) = (self.zext(w[2]), self.zext(stride));
        let scaled = self.g.op(Op::IMul, t64, &[n64, s64]);
        let bytes = self.g.op(Op::Select, t64, &[raw, n64, scaled]);
        let max = self.k64(u64::MAX);
        let size = self.g.op(Op::Select, t64, &[unbounded, max, bytes]);
        Buf { base, size, stride }
    }

    /// The buffer a descriptor operand names: loaded from a table, or built by the code.
    fn buffer_of(&mut self, rsrc: &[Src], vals: &[Opd<Gen>]) -> R<Buf> {
        let loaded =
            matches!(rsrc.first(), Some(Src::Val(v)) if self.res().analysis.loaded.contains(v));
        if loaded {
            let index = self.bits_of(vals[0]);
            return Ok(self.loaded_buf(index));
        }
        if vals.len() < 4 {
            return bad("a buffer resource of fewer than four dwords");
        }
        let w = [0, 1, 2, 3].map(|k| self.bits_of(vals[k]));
        Ok(self.built_buf(w))
    }

    /// The element decoding (`typed_code`) of the buffer a descriptor operand names: the view
    /// record's for a loaded one, else from the format of the V#'s word 3.
    fn resource_format(&mut self, rsrc: &[Src], vals: &[Opd<Gen>]) -> R<u32> {
        let loaded =
            matches!(rsrc.first(), Some(Src::Val(v)) if self.res().analysis.loaded.contains(v));
        if loaded {
            let index = self.bits_of(vals[0]);
            let rec = self.record(index);
            let at = self.add_k64(rec, 24);
            return Ok(self.bda_u32(at));
        }
        let Some(&w3) = vals.get(3) else {
            return bad("a buffer resource of fewer than four dwords");
        };
        let w3 = self.bits_of(w3);
        let tu = self.g.t_u32();
        let table = self.format_table();
        let (twelve, mask) = (self.g.k(12), self.g.k(0x7f));
        let x = self.g.op(Op::ShiftRightLogical, tu, &[w3, twelve]);
        let format = self.g.op(Op::BitwiseAnd, tu, &[x, mask]);
        let (level_bit, legacy_base) = (self.g.k(1 << 24), self.g.k(128));
        let level = self.g.op(Op::BitwiseAnd, tu, &[w3, level_bit]);
        let tb = self.g.t_bool();
        let zero = self.g.k(0);
        let unified = self.g.op(Op::INotEqual, tb, &[level, zero]);
        let legacy = self.g.op(Op::IAdd, tu, &[format, legacy_base]);
        let format = self.g.select(unified, format, legacy);
        let p = self.g.t_ptr(StorageClass::Private, tu);
        let a = self.g.op(Op::AccessChain, p, &[table, format]);
        Ok(self.g.load(tu, a))
    }

    /// DST_SEL from the original V# or the registered D3D12 view's component mapping.
    fn resource_selectors(&mut self, rsrc: &[Src], vals: &[Opd<Gen>]) -> R<u32> {
        let loaded =
            matches!(rsrc.first(), Some(Src::Val(v)) if self.res().analysis.loaded.contains(v));
        if loaded {
            let index = self.bits_of(vals[0]);
            let rec = self.record(index);
            let at = self.add_k64(rec, 28);
            return Ok(self.bda_u32(at));
        }
        let Some(&w3) = vals.get(3) else {
            return bad("a buffer resource of fewer than four dwords");
        };
        Ok(self.bits_of(w3))
    }

    /// Unified and legacy element decodings, selected by RESOURCE_LEVEL.
    fn format_table(&mut self) -> u32 {
        if let Some(v) = self.res().formats {
            return v;
        }
        let tu = self.g.t_u32();
        let n = self.g.k(256);
        let arr = self.g.m.global(Op::TypeArray, None, &[tu, n]);
        let codes: Vec<u32> = (0..128)
            .map(unified_typed)
            .chain((0..128).map(legacy_typed))
            .map(|code| self.g.k(code))
            .collect();
        let init = self.g.m.global(Op::ConstantComposite, Some(arr), &codes);
        let p = self.g.t_ptr(StorageClass::Private, arr);
        let var = self.g.m.global_var(p, StorageClass::Private, Some(init));
        self.g.m.name(var, "buffer_formats");
        self.st().vars.push(var);
        self.res().formats = Some(var);
        var
    }

    /// Component `j` of the element of decoding `format` at byte `off` of `buf` (address
    /// `at`; `address` is `(off, at)`), as the register's bits: converted from its numeric type; a component the format
    /// has not is 0, or 1 for the fourth; one outside the buffer reads as 0 bytes.
    fn typed_load(
        &mut self,
        buf: &Buf,
        address: (u32, u32),
        format: u32,
        j: u32,
        active: Option<u32>,
        d16: bool,
    ) -> R<u32> {
        let (off, at) = address;
        let (tu, tb, tf, t64) = (self.g.t_u32(), self.g.t_bool(), self.g.t_f32(), self.t64());
        let field = |t: &mut Self, shift: u32, mask: u32| {
            let (s, m) = (t.g.k(shift), t.g.k(mask));
            let x = t.g.op(Op::ShiftRightLogical, tu, &[format, s]);
            t.g.op(Op::BitwiseAnd, tu, &[x, m])
        };
        let count = field(self, 0, 7);
        let log2 = field(self, 3, 3);
        let numeric = field(self, 5, 7);
        let (one, jj) = (self.g.k(1), self.g.k(j));
        let present = self.g.op(Op::ULessThan, tb, &[jj, count]);
        // packed: one dword holds the four, 10, 10, 10 and 2 bits from bit 0
        let packed_log2 = self.g.k(PACKED);
        let packed = self.g.op(Op::IEqual, tb, &[log2, packed_log2]);
        let (four, zero) = (self.g.k(4), self.g.k(0));
        let size = self.g.op(Op::ShiftLeftLogical, tu, &[one, log2]);
        let size = self.g.select(packed, four, size);
        let skip = self.g.op(Op::IMul, tu, &[jj, size]);
        let skip = self.g.select(packed, zero, skip);
        let skip64 = self.zext(skip);
        let from = self.add64(off, skip64);
        let size64 = self.zext(size);
        let end = self.add64(from, size64);
        let inside = self.g.op(Op::ULessThanEqual, tb, &[end, buf.size]);
        let ok = self.g.op(Op::LogicalAnd, tb, &[present, inside]);
        let ok = self.and(ok, active);
        // the aligned dword that holds the component
        let at = self.add64(at, skip64);
        let mask = self.k64(!3);
        let aligned = self.g.op(Op::BitwiseAnd, t64, &[at, mask]);
        let word = self.guarded_load(aligned, ok)?;
        let low = self.g.op(Op::UConvert, tu, &[at]);
        let (three, eight, all) = (self.g.k(3), self.g.k(8), self.g.k(u32::MAX));
        let byte = self.g.op(Op::BitwiseAnd, tu, &[low, three]);
        let shift = self.g.op(Op::IMul, tu, &[byte, eight]);
        let packed_shift = self.g.k(10 * j);
        let shift = self.g.select(packed, packed_shift, shift);
        let x = self.g.op(Op::ShiftRightLogical, tu, &[word, shift]);
        let bits = self.g.op(Op::ShiftLeftLogical, tu, &[eight, log2]);
        let packed_bits = self.g.k(if j == 3 { 2 } else { 10 });
        let bits = self.g.select(packed, packed_bits, bits);
        let word_bits = self.g.k(32);
        let unused = self.g.op(Op::ISub, tu, &[word_bits, bits]);
        let ones = self.g.op(Op::ShiftRightLogical, tu, &[all, unused]);
        let raw = self.g.op(Op::BitwiseAnd, tu, &[x, ones]);
        let signed = self.g.op(Op::BitFieldSExtract, tu, &[raw, zero, bits]);
        // the conversions
        let max = self.g.op(Op::ConvertUToF, tf, &[ones]);
        let f = self.g.op(Op::ConvertUToF, tf, &[raw]);
        let unorm = self.g.op(Op::FDiv, tf, &[f, max]);
        let unorm = self.g.as_bits(unorm);
        let half_max = self.g.op(Op::ShiftRightLogical, tu, &[ones, one]);
        let half_max = self.g.op(Op::ConvertUToF, tf, &[half_max]);
        let f = self.g.op(Op::ConvertSToF, tf, &[signed]);
        let snorm = self.g.op(Op::FDiv, tf, &[f, half_max]);
        let low = self.g.fconst(-1.0);
        let snorm = self.g.ext(tf, GL::FMax, &[snorm, low]);
        let snorm = self.g.as_bits(snorm);
        let half = self.g.unpack_half(raw);
        let is_half = self.g.op(Op::IEqual, tb, &[log2, one]);
        let float = self.g.select(is_half, half, raw);
        let mut value = raw; // uint
        for (kind, v) in [(0, unorm), (1, snorm), (3, signed), (4, float)] {
            let k = self.g.k(kind);
            let is = self.g.op(Op::IEqual, tb, &[numeric, k]);
            value = self.g.select(is, v, value);
        }
        if d16 {
            value = self.typed_half(raw, bits, numeric, value);
        }
        // the default of a component the format has not
        let missing = if j == 3 {
            // uint (2) and sint (3) are the numeric types whose half is 1
            let half = self.g.op(Op::ShiftRightLogical, tu, &[numeric, one]);
            let integer = self.g.op(Op::IEqual, tb, &[half, one]);
            let float_one = self.g.k(if d16 { 0x3c00 } else { 1.0f32.to_bits() });
            let v = self.g.select(integer, one, float_one);
            let any = self.g.op(Op::INotEqual, tb, &[count, zero]);
            self.g.select(any, v, zero)
        } else {
            zero
        };
        Ok(self.g.select(present, value, missing))
    }

    /// The destination registers of a typed load from its swizzled components.
    fn typed_results(&mut self, c: &Ctx<Gen>, values: Vec<u32>, d16: bool) -> Vec<Opd<Gen>> {
        let tu = self.g.t_u32();
        let zero = self.g.k(0);
        let mut out = Vec::new();
        if d16 {
            let sixteen = self.g.k(16);
            let high_mask = self.g.k(0xffff0000);
            for (j, pair) in values.chunks(2).enumerate() {
                let high = match pair.get(1) {
                    Some(&v) => self.g.op(Op::ShiftLeftLogical, tu, &[v, sixteen]),
                    None => {
                        // Odd component counts leave the last VGPR's upper half intact.
                        let reg = c.inst.dsts[j].0;
                        let old = c
                            .imps
                            .iter()
                            .find(|(r, _)| *r == reg)
                            .map(|(_, v)| self.bits_of(*v))
                            .unwrap_or(zero);
                        self.g.op(Op::BitwiseAnd, tu, &[old, high_mask])
                    }
                };
                let packed = self.g.op(Op::BitwiseOr, tu, &[pair[0], high]);
                out.push(self.lane_result(c, j, packed));
            }
        } else {
            for (j, value) in values.into_iter().enumerate() {
                out.push(self.lane_result(c, j, value));
            }
        }
        out
    }

    /// The `n` components of a decoded element `vector` after the DST_SEL `selectors`.
    fn typed_swizzle(
        &mut self,
        vector: u32,
        format: u32,
        selectors: u32,
        d16: bool,
        n: usize,
    ) -> Vec<u32> {
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let (zero, one, three, four, seven) = (
            self.g.k(0),
            self.g.k(1),
            self.g.k(3),
            self.g.k(4),
            self.g.k(7),
        );
        let six = self.g.k(6);
        let numeric = self.g.op(Op::ShiftRightLogical, tu, &[format, six]);
        let integer = self.g.op(Op::IEqual, tb, &[numeric, one]);
        let float_one = self.g.k(if d16 { 0x3c00 } else { 1.0f32.to_bits() });
        let constant_one = self.g.select(integer, one, float_one);
        let mut values = Vec::new();
        for j in 0..n {
            let shift = self.g.k(3 * j as u32);
            let sel = self.g.op(Op::ShiftRightLogical, tu, &[selectors, shift]);
            let sel = self.g.op(Op::BitwiseAnd, tu, &[sel, seven]);
            let index = self.g.op(Op::BitwiseAnd, tu, &[sel, three]);
            let channel = self.g.op(Op::VectorExtractDynamic, tu, &[vector, index]);
            let is_channel = self.g.op(Op::UGreaterThanEqual, tb, &[sel, four]);
            let is_one = self.g.op(Op::IEqual, tb, &[sel, one]);
            let constant = self.g.select(is_one, constant_one, zero);
            let v = self.g.select(is_channel, channel, constant);
            values.push(v);
        }
        values
    }

    /// The function that decodes the four components of a typed element, one per `d16`, built
    /// on first use: `(off, at, size, format, active) -> uvec4`. Sharing it keeps the generic
    /// run-time decode out of every load site.
    fn typed_decoder(&mut self, d16: bool) -> R<u32> {
        if let Some(f) = self.res().decoders[usize::from(d16)] {
            return Ok(f);
        }
        let (tu, tb, t64) = (self.g.t_u32(), self.g.t_bool(), self.t64());
        let tv = self.g.m.global(Op::TypeVector, None, &[tu, 4]);
        let f = self.shared_function(tv, &[t64, t64, t64, tu, tb], |t, ids| {
            let buf = Buf {
                base: 0,
                size: ids[2],
                stride: 0,
            };
            let mut parts = Vec::new();
            for j in 0..4 {
                parts.push(t.typed_load(&buf, (ids[0], ids[1]), ids[3], j, Some(ids[4]), d16)?);
            }
            Ok(t.g.op(Op::CompositeConstruct, tv, &parts))
        })?;
        self.res().decoders[usize::from(d16)] = Some(f);
        Ok(f)
    }

    /// Builds a function `(params) -> ret` whose `build` returns the value, with its own body,
    /// locals and scratch variables, and returns its id. The caller's block is left as it was.
    fn shared_function(
        &mut self,
        ret: u32,
        params: &[u32],
        build: impl FnOnce(&mut Self, &[u32]) -> R<u32>,
    ) -> R<u32> {
        let mut sig = vec![ret];
        sig.extend_from_slice(params);
        let fnty = self.g.m.global(Op::TypeFunction, None, &sig);
        let f = self.g.m.id();
        let ids: Vec<u32> = params.iter().map(|_| self.g.m.id()).collect();
        let body = std::mem::take(&mut self.g.body);
        let locals = std::mem::take(&mut self.g.locals);
        let terminated = self.g.terminated;
        // `branchless_load` needs the root block's address, which the entry block alone defines:
        // the loads of this body keep their branches, and do not count towards the limit
        let branched = std::mem::replace(&mut self.g.branched_loads, usize::MAX);
        let loads = self.g.guarded_loads;
        let tmp = self.res().tmp.take();
        let tmp_hi = self.res().tmp_hi.take();
        let label = self.g.m.id();
        self.g.fwd.clear();
        self.g.label(label);
        let built: R<()> = (|| {
            let v = build(self, &ids)?;
            self.g.term(Op::ReturnValue, &[v]);
            Ok(())
        })();
        let fbody = std::mem::replace(&mut self.g.body, body);
        let flocals = std::mem::replace(&mut self.g.locals, locals);
        self.g.terminated = terminated;
        self.g.branched_loads = branched;
        self.g.guarded_loads = loads;
        self.g.fwd.clear();
        self.res().tmp = tmp;
        self.res().tmp_hi = tmp_hi;
        built?;
        let mut words = inst(Op::Function, &[ret, f, 0, fnty]);
        for (ty, id) in params.iter().zip(&ids) {
            words.extend(inst(Op::FunctionParameter, &[*ty, *id]));
        }
        words.extend(fbody);
        // the local variables go right after the entry label
        let at = 5 + 3 * params.len() + 2;
        words.splice(at..at, flocals);
        words.extend(inst(Op::FunctionEnd, &[]));
        self.g.m.add_function(&words);
        Ok(f)
    }

    /// The function of a whole typed-load site on a run-time registry record, one per `d16`:
    /// `(index, soffset, inst_offset, vindex, voffset, active) -> uvec4` of the swizzled
    /// components (an operand the instruction lacks is passed as 0).
    fn typed_site(&mut self, d16: bool) -> R<u32> {
        if let Some(f) = self.res().sites[usize::from(d16)] {
            return Ok(f);
        }
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let tv = self.g.m.global(Op::TypeVector, None, &[tu, 4]);
        let f = self.shared_function(tv, &[tu, tu, tu, tu, tu, tb], |t, ids| {
            // the entry block's root pointer does not dominate this function: read it again
            let entry_root = t.st().res.root;
            let root = t.root_pointer();
            t.st().res.root = Some(root);
            let built = t.typed_site_body(d16, ids, tv);
            t.st().res.root = entry_root;
            built
        })?;
        self.res().sites[usize::from(d16)] = Some(f);
        Ok(f)
    }

    fn typed_site_body(&mut self, d16: bool, ids: &[u32], tv: u32) -> R<u32> {
        let rec = self.record(ids[0]);
        let buf = self.loaded_buf_at(rec);
        let at = self.add_k64(rec, 24);
        let format = self.bda_u32(at);
        let at = self.add_k64(rec, 28);
        let selectors = self.bda_u32(at);
        let mut off = self.zext(ids[1]);
        let inst_off = self.zext(ids[2]);
        off = self.add64(off, inst_off);
        let (ix, st) = (self.zext(ids[3]), self.zext(buf.stride));
        let t64 = self.t64();
        let scaled = self.g.op(Op::IMul, t64, &[ix, st]);
        off = self.add64(off, scaled);
        let vo = self.zext(ids[4]);
        off = self.add64(off, vo);
        let base = self.add64(buf.base, off);
        let decoder = self.typed_decoder(d16)?;
        let vector = self.g.op(
            Op::FunctionCall,
            tv,
            &[decoder, off, base, buf.size, format, ids[5]],
        );
        let values = self.typed_swizzle(vector, format, selectors, d16, 4);
        Ok(self.g.op(Op::CompositeConstruct, tv, &values))
    }

    /// Convert a decoded channel to the d16 register representation. Normalized integers
    /// round directly to half: an intermediate f32 can double-round a 16-bit UNORM/SNORM.
    fn typed_half(&mut self, raw: u32, bits: u32, numeric: u32, value: u32) -> u32 {
        let (tu, tb, t64) = (self.g.t_u32(), self.g.t_bool(), self.t64());
        let (zero, one) = (self.g.k(0), self.g.k(1));
        let signed = self.g.op(Op::BitFieldSExtract, tu, &[raw, zero, bits]);
        let max_u16 = self.g.k(0xffff);
        let uint = self.g.ext(tu, GL::UMin, &[value, max_u16]);
        let (min_i16, max_i16) = (self.g.k((-32768i32) as u32), self.g.k(32767));
        let sint = self.g.ext(tu, GL::SClamp, &[value, min_i16, max_i16]);
        let sint = self.g.op(Op::BitwiseAnd, tu, &[sint, max_u16]);
        let float = self.g.pack_half(value);
        let is_signed = self.g.op(Op::IEqual, tb, &[numeric, one]);
        let negative = self.g.op(Op::SLessThan, tb, &[signed, zero]);
        let abs = self.g.ext(tu, GL::SAbs, &[signed]);
        let magnitude = self.g.select(is_signed, abs, raw);
        let signed_bits = self.g.op(Op::ISub, tu, &[bits, one]);
        let width = self.g.select(is_signed, signed_bits, bits);
        let sixteen = self.g.k(16);
        let width = self.g.ext(tu, GL::UMin, &[width, sixteen]);
        let max = self.g.op(Op::ShiftLeftLogical, tu, &[one, width]);
        let max = self.g.op(Op::ISub, tu, &[max, one]);
        let magnitude = self.g.ext(tu, GL::UMin, &[magnitude, max]);
        let msb = self.g.ext(tu, GL::FindUMsb, &[magnitude]);
        let shift = self.g.op(Op::ISub, tu, &[width, msb]);
        let ten = self.g.k(10);
        let shift = self.g.op(Op::IAdd, tu, &[shift, ten]);
        let twenty_four = self.g.k(24);
        let shift = self.g.ext(tu, GL::UMin, &[shift, twenty_four]);
        let mag64 = self.zext(magnitude);
        let scaled = self.g.op(Op::ShiftLeftLogical, t64, &[mag64, shift]);
        let max64 = self.zext(max);
        let q = self.g.op(Op::UDiv, t64, &[scaled, max64]);
        let rem = self.g.op(Op::UMod, t64, &[scaled, max64]);
        let twice = self.g.op(Op::ShiftLeftLogical, t64, &[rem, one]);
        let above = self.g.op(Op::UGreaterThan, tb, &[twice, max64]);
        let tie = self.g.op(Op::IEqual, tb, &[twice, max64]);
        let q = self.g.op(Op::UConvert, tu, &[q]);
        let odd = self.g.op(Op::BitwiseAnd, tu, &[q, one]);
        let odd = self.g.op(Op::INotEqual, tb, &[odd, zero]);
        let tie_odd = self.g.op(Op::LogicalAnd, tb, &[tie, odd]);
        let up = self.g.op(Op::LogicalOr, tb, &[above, tie_odd]);
        let up = self.g.select(up, one, zero);
        let q = self.g.op(Op::IAdd, tu, &[q, up]);
        let exponent = self.g.op(Op::ISub, tu, &[twenty_four, shift]);
        let exponent = self.g.op(Op::ShiftLeftLogical, tu, &[exponent, ten]);
        let norm = self.g.op(Op::IAdd, tu, &[exponent, q]);
        let is_zero = self.g.op(Op::IEqual, tb, &[magnitude, zero]);
        let norm = self.g.select(is_zero, zero, norm);
        let sign = self.g.op(Op::LogicalAnd, tb, &[is_signed, negative]);
        let sign_bit = self.g.k(0x8000);
        let sign = self.g.select(sign, sign_bit, zero);
        let norm = self.g.op(Op::BitwiseOr, tu, &[norm, sign]);
        let mut result = norm;
        for (kind, v) in [(2, uint), (3, sint), (4, float)] {
            let k = self.g.k(kind);
            let is = self.g.op(Op::IEqual, tb, &[numeric, k]);
            result = self.g.select(is, v, result);
        }
        // PackHalf2x16 already supplies a zero upper half.
        result
    }

    /// Format-store selection is a component-swap rule, rather than the inverse of a load
    /// swizzle. Facts: RDNA2 hardware measurements published by an
    /// independent project; no implementation code used.
    fn typed_store_channels(&mut self, data: [u32; 4], format: u32, selectors: u32) -> [u32; 4] {
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let (zero, one, four, five, seven) = (
            self.g.k(0),
            self.g.k(1),
            self.g.k(4),
            self.g.k(5),
            self.g.k(7),
        );
        let count = self.g.op(Op::BitwiseAnd, tu, &[format, seven]);
        let six = self.g.k(6);
        let numeric = self.g.op(Op::ShiftRightLogical, tu, &[format, six]);
        let integer = self.g.op(Op::IEqual, tb, &[numeric, one]);
        let float_one = self.g.k(1.0f32.to_bits());
        let constant_one = self.g.select(integer, one, float_one);
        let sels = [0, 1, 2, 3].map(|j| {
            let shift = self.g.k(3 * j);
            let sel = self.g.op(Op::ShiftRightLogical, tu, &[selectors, shift]);
            self.g.op(Op::BitwiseAnd, tu, &[sel, seven])
        });
        let x = self.g.op(Op::IEqual, tb, &[sels[0], four]);
        let forward = self.g.op(Op::IEqual, tb, &[sels[1], five]);
        let y_channel = self.g.op(Op::UGreaterThanEqual, tb, &[sels[1], four]);
        let z_constant = self.g.op(Op::ULessThanEqual, tb, &[sels[2], one]);
        let use_y = self.g.op(Op::LogicalAnd, tb, &[y_channel, z_constant]);
        let z_channel = self.g.op(Op::UGreaterThanEqual, tb, &[sels[2], four]);
        let reversed = self.g.op(Op::LogicalOr, tb, &[use_y, z_channel]);
        let single = self.g.op(Op::IEqual, tb, &[count, one]);
        let two = self.g.k(2);
        let pair = self.g.op(Op::IEqual, tb, &[count, two]);
        let three = self.g.k(3);
        let vector_ty = self.g.m.global(Op::TypeVector, None, &[tu, 4]);
        let vector = self.g.op(Op::CompositeConstruct, vector_ty, &data);
        [0, 1, 2, 3].map(|j| {
            let sel = self.g.select(forward, sels[j], sels[3 - j]);
            let index = self.g.op(Op::BitwiseAnd, tu, &[sel, three]);
            let rev = self.g.op(Op::ISub, tu, &[three, index]);
            let index = self.g.select(forward, index, rev);
            let channel = self.g.op(Op::VectorExtractDynamic, tu, &[vector, index]);
            let is_channel = self.g.op(Op::UGreaterThanEqual, tb, &[sel, four]);
            let is_one = self.g.op(Op::IEqual, tb, &[sel, one]);
            let constant = self.g.select(is_one, constant_one, zero);
            let value = self.g.select(is_channel, channel, constant);
            let single_value = self.g.select(x, data[0], data[3]);
            let other = self.g.select(use_y, data[1], data[3]);
            let pair_value = if j == 0 {
                let rev = self.g.select(reversed, other, data[0]);
                self.g.select(x, data[0], rev)
            } else {
                let rev = self.g.select(reversed, data[0], data[3]);
                self.g.select(x, other, rev)
            };
            let value = self.g.select(pair, pair_value, value);
            self.g.select(single, single_value, value)
        })
    }

    /// Scale an f16 to a normalized integer with one RNE rounding. Multiplying in f32
    /// first can land on a false tie (e.g. 0x3801 * 65535). The half significand times
    /// a 16-bit format's maximum fits in 27 bits, with a binary denominator of 2^10..24.
    fn normalized_half_store(&mut self, half: u32, max: u32, signed: bool) -> u32 {
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let (zero, one, ten) = (self.g.k(0), self.g.k(1), self.g.k(10));
        let (abs_mask, sign_mask) = (self.g.k(0x7fff), self.g.k(0x8000));
        let magnitude = self.g.op(Op::BitwiseAnd, tu, &[half, abs_mask]);
        let infinity = self.g.k(0x7c00);
        let nan = self.g.op(Op::UGreaterThan, tb, &[magnitude, infinity]);
        let magnitude = self.g.select(nan, zero, magnitude);
        let unit = self.g.k(0x3c00);
        let magnitude = self.g.ext(tu, GL::UMin, &[magnitude, unit]);
        let sign = self.g.op(Op::BitwiseAnd, tu, &[half, sign_mask]);
        let negative = self.g.op(Op::INotEqual, tb, &[sign, zero]);
        let magnitude = if signed {
            magnitude
        } else {
            self.g.select(negative, zero, magnitude)
        };
        let exponent = self.g.op(Op::ShiftRightLogical, tu, &[magnitude, ten]);
        let normal = self.g.op(Op::INotEqual, tb, &[exponent, zero]);
        let mantissa_mask = self.g.k(0x3ff);
        let mantissa = self.g.op(Op::BitwiseAnd, tu, &[magnitude, mantissa_mask]);
        let hidden = self.g.k(0x400);
        let hidden = self.g.select(normal, hidden, zero);
        let mantissa = self.g.op(Op::BitwiseOr, tu, &[mantissa, hidden]);
        let exponent = self.g.ext(tu, GL::UMax, &[exponent, one]);
        let twenty_five = self.g.k(25);
        let shift = self.g.op(Op::ISub, tu, &[twenty_five, exponent]);
        let product = self.g.op(Op::IMul, tu, &[mantissa, max]);
        let quotient = self.g.op(Op::ShiftRightLogical, tu, &[product, shift]);
        let denominator = self.g.op(Op::ShiftLeftLogical, tu, &[one, shift]);
        let mask = self.g.op(Op::ISub, tu, &[denominator, one]);
        let remainder = self.g.op(Op::BitwiseAnd, tu, &[product, mask]);
        let midpoint = self.g.op(Op::ShiftRightLogical, tu, &[denominator, one]);
        let above = self.g.op(Op::UGreaterThan, tb, &[remainder, midpoint]);
        let tie = self.g.op(Op::IEqual, tb, &[remainder, midpoint]);
        let odd = self.g.op(Op::BitwiseAnd, tu, &[quotient, one]);
        let odd = self.g.op(Op::INotEqual, tb, &[odd, zero]);
        let tie_odd = self.g.band(tie, odd);
        let up = self.g.bor(above, tie_odd);
        let up = self.g.select(up, one, zero);
        let rounded = self.g.op(Op::IAdd, tu, &[quotient, up]);
        if signed {
            let negated = self.g.op(Op::ISub, tu, &[zero, rounded]);
            self.g.select(negative, negated, rounded)
        } else {
            rounded
        }
    }

    /// Encode one component using the same descriptor formats as typed_load.
    fn typed_encode(
        &mut self,
        buf: &Buf,
        address: (u32, u32),
        format: u32,
        j: u32,
        source: (u32, bool),
        active: Option<u32>,
    ) -> EncodedStore {
        let (value, d16) = source;
        let (off, at) = address;
        let (tu, tb, tf, t64) = (self.g.t_u32(), self.g.t_bool(), self.g.t_f32(), self.t64());
        let field = |t: &mut Self, shift: u32, mask: u32| {
            let (s, m) = (t.g.k(shift), t.g.k(mask));
            let x = t.g.op(Op::ShiftRightLogical, tu, &[format, s]);
            t.g.op(Op::BitwiseAnd, tu, &[x, m])
        };
        let count = field(self, 0, 7);
        let log2 = field(self, 3, 3);
        let numeric = field(self, 5, 7);
        let (zero, one, jj) = (self.g.k(0), self.g.k(1), self.g.k(j));
        let present = self.g.op(Op::ULessThan, tb, &[jj, count]);
        let packed_log2 = self.g.k(PACKED);
        let packed = self.g.op(Op::IEqual, tb, &[log2, packed_log2]);
        let four = self.g.k(4);
        let size = self.g.op(Op::ShiftLeftLogical, tu, &[one, log2]);
        let size = self.g.select(packed, four, size);
        let skip = self.g.op(Op::IMul, tu, &[jj, size]);
        let skip = self.g.select(packed, zero, skip);
        let skip64 = self.zext(skip);
        let from = self.add64(off, skip64);
        let size64 = self.zext(size);
        let end = self.add64(from, size64);
        let inside = self.g.op(Op::ULessThanEqual, tb, &[end, buf.size]);
        let valid = self.g.op(Op::LogicalAnd, tb, &[present, inside]);
        let valid = self.and(valid, active);
        let at = self.add64(at, skip64);
        let align = self.k64(!3);
        let aligned = self.g.op(Op::BitwiseAnd, t64, &[at, align]);
        let low = self.g.op(Op::UConvert, tu, &[at]);
        let (three, eight, all) = (self.g.k(3), self.g.k(8), self.g.k(u32::MAX));
        let byte = self.g.op(Op::BitwiseAnd, tu, &[low, three]);
        let shift = self.g.op(Op::IMul, tu, &[byte, eight]);
        let packed_shift = self.g.k(10 * j);
        let shift = self.g.select(packed, packed_shift, shift);
        let bits = self.g.op(Op::ShiftLeftLogical, tu, &[eight, log2]);
        let packed_bits = self.g.k(if j == 3 { 2 } else { 10 });
        let bits = self.g.select(packed, packed_bits, bits);
        let thirty_two = self.g.k(32);
        let unused = self.g.op(Op::ISub, tu, &[thirty_two, bits]);
        let ones = self.g.op(Op::ShiftRightLogical, tu, &[all, unused]);
        let half_max = self.g.op(Op::ShiftRightLogical, tu, &[ones, one]);
        let min = self.g.op(Op::Not, tu, &[half_max]);
        let sint = self.g.ext(tu, GL::SClamp, &[value, min, half_max]);
        let uint = self.g.ext(tu, GL::UMin, &[value, ones]);
        let half = self.g.pack_half(value);
        let (unorm, snorm) = if d16 {
            (
                self.normalized_half_store(half, ones, false),
                self.normalized_half_store(half, half_max, true),
            )
        } else {
            let f = self.g.as_f32(value);
            let (fzero, fone, flow) = (self.g.fconst(0.0), self.g.fconst(1.0), self.g.fconst(-1.0));
            // NaNs become zero before either normalized conversion.
            let nan = self.g.op(Op::IsNan, tb, &[f]);
            let f = self.g.op(Op::Select, tf, &[nan, fzero, f]);
            let u = self.g.ext(tf, GL::FClamp, &[f, fzero, fone]);
            let maxf = self.g.op(Op::ConvertUToF, tf, &[ones]);
            let u = self.g.op(Op::FMul, tf, &[u, maxf]);
            let u = self.g.ext(tf, GL::RoundEven, &[u]);
            let unorm = self.g.op(Op::ConvertFToU, tu, &[u]);
            let sn = self.g.ext(tf, GL::FClamp, &[f, flow, fone]);
            let maxf = self.g.op(Op::ConvertUToF, tf, &[half_max]);
            let sn = self.g.op(Op::FMul, tf, &[sn, maxf]);
            let sn = self.g.ext(tf, GL::RoundEven, &[sn]);
            let snorm = self.g.op(Op::ConvertFToS, tu, &[sn]);
            (unorm, snorm)
        };
        let is_half = self.g.op(Op::IEqual, tb, &[log2, one]);
        let float = self.g.select(is_half, half, value);
        let mut raw = uint;
        for (kind, v) in [(0, unorm), (1, snorm), (3, sint), (4, float)] {
            let kind = self.g.k(kind);
            let is = self.g.op(Op::IEqual, tb, &[numeric, kind]);
            raw = self.g.select(is, v, raw);
        }
        let raw = self.g.op(Op::BitwiseAnd, tu, &[raw, ones]);
        let raw = self.g.op(Op::ShiftLeftLogical, tu, &[raw, shift]);
        let mask = self.g.op(Op::ShiftLeftLogical, tu, &[ones, shift]);
        let keep = self.g.op(Op::Not, tu, &[mask]);
        EncodedStore {
            raw,
            keep,
            bits,
            valid,
            aligned,
        }
    }

    /// Store one encoded component: a plain dword when the value fills the dword, else a
    /// CAS through `bda_store_bits` so adjacent lanes can write distinct parts of one dword.
    fn typed_store_encoded(&mut self, e: &EncodedStore) -> R<()> {
        let (tb, thirty_two) = (self.g.t_bool(), self.g.k(32));
        self.guarded(Some(e.valid), |t| {
            let full = t.g.op(Op::IEqual, tb, &[e.bits, thirty_two]);
            t.guarded(Some(full), |t| {
                t.bda_store_u32(e.aligned, e.raw);
                Ok(())
            })?;
            let subword = t.g.bnot(full);
            t.guarded(Some(subword), |t| {
                t.bda_store_bits(e.aligned, e.keep, e.raw)
            })
        })
    }

    /// Encode and store one component of a format store (`typed_store_encoded`).
    /// `address` is the byte offset in the buffer and its device address.
    fn typed_store(
        &mut self,
        buf: &Buf,
        address: (u32, u32),
        format: u32,
        j: u32,
        source: (u32, bool),
        active: Option<u32>,
    ) -> R<()> {
        let e = self.typed_encode(buf, address, format, j, source, active);
        self.typed_store_encoded(&e)
    }

    /// The four components of a non-d16 `buffer_store_format_xyzw`, together.
    ///
    /// A plain dword store writes whole dwords with no atomic at all when the runtime
    /// store covers each dword it touches entirely: count 4, component width 8/16/32 bits
    /// (not `PACKED`), the base address 4-aligned, the whole element in bounds, and the
    /// lane active. Then every byte of each touched dword belongs to this invocation, so
    /// no read-modify-write can race a sub-dword writer, and `count * bits` is 32, 64 or
    /// 128 bits (1, 2 or 4 aligned dwords) which the components' already-shifted raw bits
    /// OR together into. Everything else — count < 4, `PACKED`, unaligned address, a
    /// partial dword past the buffer end, sub-dword elements — keeps the per-component
    /// CAS path. A per-lane `active` mask guards the plain stores exactly as it guards the
    /// CAS path: masked-off lanes skip the whole element, active lanes write whole dwords.
    fn typed_store_xyzw(
        &mut self,
        buf: &Buf,
        address: (u32, u32),
        format: u32,
        values: [u32; 4],
        active: Option<u32>,
    ) -> R<()> {
        let enc = [
            self.typed_encode(buf, address, format, 0, (values[0], false), active),
            self.typed_encode(buf, address, format, 1, (values[1], false), active),
            self.typed_encode(buf, address, format, 2, (values[2], false), active),
            self.typed_encode(buf, address, format, 3, (values[3], false), active),
        ];
        if self.typed_store_cas() {
            for e in &enc {
                self.typed_store_encoded(e)?;
            }
            return Ok(());
        }
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let (zero, three, four, seven) = (self.g.k(0), self.g.k(3), self.g.k(4), self.g.k(7));
        let count = self.g.op(Op::BitwiseAnd, tu, &[format, seven]);
        let shift3 = self.g.op(Op::ShiftRightLogical, tu, &[format, three]);
        let log2 = self.g.op(Op::BitwiseAnd, tu, &[shift3, three]);
        let count4 = self.g.op(Op::IEqual, tb, &[count, four]);
        let packed_log2 = self.g.k(PACKED);
        let packed = self.g.op(Op::IEqual, tb, &[log2, packed_log2]);
        let widths = self.g.bnot(packed);
        // The base device address: component 0 is at `base`, and with a 4-aligned base
        // every component starts at its natural offset within a dword.
        let low = self.g.op(Op::UConvert, tu, &[address.1]);
        let byte = self.g.op(Op::BitwiseAnd, tu, &[low, three]);
        let aligned0 = self.g.op(Op::IEqual, tb, &[byte, zero]);
        // enc[3].valid is (3 < count) && (off + 4 * size <= buf.size) && active: with
        // count 4 that end is the whole element's end.
        let ok = self.g.op(Op::LogicalAnd, tb, &[count4, widths]);
        let ok = self.g.op(Op::LogicalAnd, tb, &[ok, aligned0]);
        let ok = self.g.op(Op::LogicalAnd, tb, &[ok, enc[3].valid]);
        self.guarded(Some(ok), |t| {
            let (tu, tb) = (t.g.t_u32(), t.g.t_bool());
            let thirty_two = t.g.k(32);
            let is32 = t.g.op(Op::IEqual, tb, &[enc[0].bits, thirty_two]);
            t.guarded(Some(is32), |t| {
                for e in &enc {
                    t.bda_store_u32(e.aligned, e.raw);
                }
                Ok(())
            })?;
            let two = t.g.k(16);
            let is16 = t.g.op(Op::IEqual, tb, &[enc[0].bits, two]);
            let d0_16 = t.g.op(Op::BitwiseOr, tu, &[enc[0].raw, enc[1].raw]);
            let d1_16 = t.g.op(Op::BitwiseOr, tu, &[enc[2].raw, enc[3].raw]);
            t.guarded(Some(is16), |t| {
                t.bda_store_u32(enc[0].aligned, d0_16);
                t.bda_store_u32(enc[2].aligned, d1_16);
                Ok(())
            })?;
            let eight = t.g.k(8);
            let is8 = t.g.op(Op::IEqual, tb, &[enc[0].bits, eight]);
            let d0_8 = t.g.op(Op::BitwiseOr, tu, &[enc[0].raw, enc[1].raw]);
            let d0_8 = t.g.op(Op::BitwiseOr, tu, &[d0_8, enc[2].raw]);
            let d0_8 = t.g.op(Op::BitwiseOr, tu, &[d0_8, enc[3].raw]);
            t.guarded(Some(is8), |t| {
                t.bda_store_u32(enc[0].aligned, d0_8);
                Ok(())
            })?;
            Ok(())
        })?;
        let fall = self.g.bnot(ok);
        self.guarded(Some(fall), |t| {
            for e in &enc {
                t.typed_store_encoded(e)?;
            }
            Ok(())
        })
    }

    /// `NATIV64_TYPED_STORE_CAS=1` (`Host::typed_store_cas`): force the old per-component
    /// CAS path for format stores, kept for A/B runs.
    fn typed_store_cas(&self) -> bool {
        self.host.typed_store_cas
    }

    /// Atomically replace the selected bits of an aligned dword, with relaxed device scope.
    fn bda_store_bits(&mut self, at: u32, keep: u32, value: u32) -> R<()> {
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let ptr = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, tu);
        let ptr = self.g.op(Op::ConvertUToPtr, ptr, &[at]);
        let (scope, relaxed) = (self.g.k(1), self.g.k(0));
        let tmp = self.tmp_var();
        let old = self.g.op(Op::AtomicLoad, tu, &[ptr, scope, relaxed]);
        self.g.store(tmp, old);
        let (header, body, cont, merge) =
            (self.g.m.id(), self.g.m.id(), self.g.m.id(), self.g.m.id());
        self.g.branch(header);
        self.g.label(header);
        self.g.op0(Op::LoopMerge, &[merge, cont, 0]);
        self.g.term(Op::Branch, &[body]);
        self.g.label(body);
        let old = self.g.load(tu, tmp);
        let new = self.g.op(Op::BitwiseAnd, tu, &[old, keep]);
        let new = self.g.op(Op::BitwiseOr, tu, &[new, value]);
        let seen = self.g.op(
            Op::AtomicCompareExchange,
            tu,
            &[ptr, scope, relaxed, relaxed, new, old],
        );
        self.g.store(tmp, seen);
        let done = self.g.op(Op::IEqual, tb, &[seen, old]);
        self.g.term(Op::BranchConditional, &[done, merge, cont]);
        self.g.label(cont);
        self.g.branch(header);
        self.g.label(merge);
        Ok(())
    }

    /// Whether the dword at byte `off + 4 * k` of `buf` is inside it.
    fn in_range(&mut self, buf: &Buf, off: u32, k: u64) -> u32 {
        let tb = self.g.t_bool();
        let end = self.add_k64(off, 4 * k + 4);
        self.g.op(Op::ULessThanEqual, tb, &[end, buf.size])
    }

    /// The SMEM address operands: the immediate plus the optional SGPR offset, as a `u64`.
    fn smem_offset(&mut self, c: &Ctx<Gen>) -> u32 {
        let imm = i64::from(c.inst.instr.mem.offset) as u64;
        let mut off = self.k64(imm);
        if let Some(&s) = c.srcs.get(1).and_then(|s| s.first()) {
            let s = self.bits_of(s);
            let z = self.zext(s);
            off = self.add64(off, z);
        }
        off
    }

    // -----------------------------------------------------------------------------------
    // Instructions

    /// The memory and resource instructions this chunk translates; `None` leaves the rest to
    /// the table, which refuses them as chunk 9.
    pub(super) fn resource_exec(
        &mut self,
        c: &Ctx<Gen>,
        b: usize,
        k: usize,
    ) -> R<Option<Vec<Opd<Gen>>>> {
        match c.inst.instr.enc {
            Enc::Smem => self.smem(c, b, k),
            Enc::Mubuf | Enc::Mtbuf => self.mubuf(c),
            Enc::Mimg if c.inst.instr.name().starts_with("image_load") => self.image_load(c),
            Enc::Mimg if c.inst.instr.name().starts_with("image_store") => self.image_store(c),
            Enc::Mimg if c.inst.instr.name().starts_with("image_atomic") => self.image_atomic(c),
            Enc::Mimg if c.inst.instr.name() == "image_get_resinfo" => self.image_resinfo(c),
            Enc::Mimg if c.inst.instr.name().starts_with("image_bvh") => self.image_bvh(c),
            Enc::Mimg => self.image_sample(c),
            Enc::Ds => self.ds(c),
            Enc::Flat if c.inst.instr.name().starts_with("global_load_dword") => {
                Ok(self.unreached_global_load(c))
            }
            _ => Ok(None),
        }
    }

    /// `x` of `s_load_dwordx` / `s_buffer_load_dwordx`: the dwords loaded.
    fn dwords(name: &str, prefix: &str) -> Option<usize> {
        match name.strip_prefix(prefix)? {
            "" => Some(1),
            "x2" => Some(2),
            "x4" => Some(4),
            "x8" => Some(8),
            "x16" => Some(16),
            _ => None,
        }
    }

    fn smem(&mut self, c: &Ctx<Gen>, b: usize, k: usize) -> R<Option<Vec<Opd<Gen>>>> {
        let name = c.inst.instr.name();
        let buffer = name.starts_with("s_buffer_load");
        let Some(n) = Self::dwords(
            name,
            if buffer {
                "s_buffer_load_dword"
            } else {
                "s_load_dword"
            },
        ) else {
            return Ok(None);
        };
        if c.inst.dsts.len() != n {
            return bad("an SMEM load whose results do not match its width");
        }
        if self.res().analysis.unbuilt.contains(&(b, k)) {
            return Ok(Some(vec![Opd::V(self.g.k(0))]));
        }
        if let Some(load) = self.res().analysis.spill_loads.get(&(b, k)).copied() {
            return self.user_data_load(c, load, n).map(Some);
        }
        let tu = self.g.t_u32();
        let off = self.smem_offset(c);
        let mut out = Vec::new();
        if buffer {
            let buf = self.buffer_of(&c.inst.srcs[0], &c.srcs[0])?;
            for j in 0..n {
                let valid = self.in_range(&buf, off, j as u64);
                let a = self.add_k64(buf.base, 4 * j as u64);
                let a = self.add64(a, off);
                out.push(Opd::V(self.guarded_load(a, valid)?));
            }
            return Ok(Some(out));
        }
        if let Some(t) = self.res().analysis.table_loads.get(&(b, k)).copied() {
            // the slot: the table's base plus what the program added to its low dword
            let lo = self.bits_of(c.srcs[0][0]);
            let root = self.root();
            let index = self.io().root_index(t);
            let user = self.user_dword(root, u32::from(index));
            let delta = self.g.op(Op::ISub, tu, &[lo, user]);
            let delta = self.zext(delta);
            let base = self.table_base(index);
            let from = self.add64(delta, off);
            let reach = self.table_reach(index);
            let reach = self.zext(reach);
            let numeric = self.res().analysis.numeric_loads.contains(&(b, k));
            let halves = if n == 16 { 2 } else { 1 };
            for half in 0..halves {
                let from = self.add_k64(from, 32 * half);
                let slot = self.add64(base, from);
                let width = descriptor_width(n);
                let start = out.len();
                let index = self.table_slot_index(slot, from, reach)?;
                if self.res().analysis.numeric_buffers.contains(&(b, k)) {
                    return Ok(Some(self.numeric_v_sharp(index).map(Opd::V).to_vec()));
                }
                out.push(Opd::V(index));
                if numeric {
                    if width == 8 {
                        out.extend(self.texture_words(index).map(Opd::V));
                    } else {
                        let stride = self.buffer_field(index, 20, 0x3fff, 16);
                        let records = self.num_records(index);
                        let selectors = self.buffer_field(index, 28, 0xfff, 0);
                        out.extend([Opd::V(stride), Opd::V(records), Opd::V(selectors)]);
                    }
                }
                while out.len() < start + width {
                    out.push(Opd::V(self.g.k(0)));
                }
            }
            while out.len() < n {
                out.push(Opd::V(self.g.k(0)));
            }
            return Ok(Some(out));
        }
        if let Some(dword) = self.res().analysis.pointer_loads.get(&(b, k)).copied() {
            // the backend's translation of the pointer the root constants hold
            let base = self.table_base(u16::from(dword));
            let base = self.add64(base, off);
            for j in 0..n {
                let a = self.add_k64(base, 4 * j as u64);
                out.push(Opd::V(self.bda_u32(a)));
            }
            return Ok(Some(out));
        }
        // a raw load from an address the program has: a root descriptor or computed
        let (lo, hi) = (self.bits_of(c.srcs[0][0]), self.bits_of(c.srcs[0][1]));
        let hi = self.sext48_hi(hi);
        let (lo, hi) = (self.zext(lo), self.zext(hi));
        let t64 = self.t64();
        let thirty_two = self.g.k(32);
        let hi = self.g.op(Op::ShiftLeftLogical, t64, &[hi, thirty_two]);
        let base = self.g.op(Op::BitwiseOr, t64, &[lo, hi]);
        let base = self.add64(base, off);
        for j in 0..n {
            let a = self.add_k64(base, 4 * j as u64);
            out.push(Opd::V(self.bda_u32(a)));
        }
        Ok(Some(out))
    }

    /// `global_load_dword*` of a ray walk with the title's ray tracing off: the walks read their
    /// instances through computed addresses, past a box hit that never happens. Zero, with no
    /// memory read; elsewhere the load stays refused (computed addresses are not translated).
    fn unreached_global_load(&mut self, c: &Ctx<Gen>) -> Option<Vec<Opd<Gen>>> {
        if !walks_unbuilt(self.f) {
            return None;
        }
        let zero = self.g.k(0);
        Some(
            (0..c.inst.dsts.len())
                .map(|j| self.lane_result(c, j, zero))
                .collect(),
        )
    }

    /// The result `new` of a vector instruction: the old value in the lanes that are off.
    pub(super) fn lane_result(&mut self, c: &Ctx<Gen>, j: usize, new: u32) -> Opd<Gen> {
        let Some(act) = c.active else {
            return Opd::V(new);
        };
        let reg = c.inst.dsts[j].0;
        let old = match c.imps.iter().find(|(r, _)| *r == reg) {
            Some((_, Opd::V(v))) => *v,
            _ => new,
        };
        Opd::V(self.g.select(act, new, old))
    }

    fn mubuf(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        let i = &c.inst.instr;
        let name = i.name();
        // d16 counts components, while the IR counts packed VGPR dwords.
        let tail = name.strip_prefix('t').unwrap_or(name);
        let store_format = matches!(
            tail,
            "buffer_store_format_xyzw" | "buffer_store_format_d16_xyzw"
        );
        let typed = tail.strip_prefix("buffer_load_format_").and_then(|tail| {
            let tail = tail.strip_prefix("d16_").unwrap_or(tail);
            ["x", "xy", "xyz", "xyzw"].iter().position(|&x| x == tail)
        });
        let d16 = tail.contains("_format_d16_");
        // the 32-bit read-modify-write atomics with a native SPIR-V operation
        let atomic = match name {
            "buffer_atomic_add" => Some(Op::AtomicIAdd),
            "buffer_atomic_sub" => Some(Op::AtomicISub),
            "buffer_atomic_smin" => Some(Op::AtomicSMin),
            "buffer_atomic_umin" => Some(Op::AtomicUMin),
            "buffer_atomic_smax" => Some(Op::AtomicSMax),
            "buffer_atomic_umax" => Some(Op::AtomicUMax),
            "buffer_atomic_and" => Some(Op::AtomicAnd),
            "buffer_atomic_or" => Some(Op::AtomicOr),
            "buffer_atomic_xor" => Some(Op::AtomicXor),
            "buffer_atomic_cmpswap" if matches!(self.io(), StageIo::Compute(_)) => {
                Some(Op::AtomicCompareExchange)
            }
            _ => None,
        };
        let (load, n) = match name {
            _ if typed.is_some() => (true, typed.unwrap_or(0) + 1),
            _ if store_format => (false, 4),
            "buffer_load_dword" => (true, 1),
            "buffer_load_dwordx2" => (true, 2),
            "buffer_load_dwordx3" => (true, 3),
            "buffer_load_dwordx4" => (true, 4),
            _ if atomic.is_some() => (false, 1),
            "buffer_store_dword" => (false, 1),
            "buffer_store_dwordx2" => (false, 2),
            "buffer_store_dwordx3" => (false, 3),
            "buffer_store_dwordx4" => (false, 4),
            _ => return Ok(None),
        };
        let m = i.mem;
        if m.tfe {
            return refuse(&format!("{name} with tfe"));
        }
        let ns = c.srcs.len();
        let ndst = if d16 { n.div_ceil(2) } else { n };
        if ns < 2 || (load && c.inst.dsts.len() != ndst) {
            return bad("a buffer instruction whose operands do not match its width");
        }
        let loaded = matches!(
            c.inst.srcs[ns - 2].first(),
            Some(Src::Val(v)) if self.res().analysis.loaded.contains(v)
        );
        if typed.is_some() && i.enc != Enc::Mtbuf && loaded {
            // the whole site is one call of a function shared by the loads of a record
            let tu = self.g.t_u32();
            let mut at = c
                .srcs
                .first()
                .filter(|_| m.offen || m.idxen)
                .map(|v| v.iter());
            let zero = self.g.k(0);
            let mut operand = |t: &mut Self, wanted: bool, what: &str| -> R<u32> {
                if !wanted {
                    return Ok(zero);
                }
                let Some(&v) = at.as_mut().and_then(|a| a.next()) else {
                    return bad(what);
                };
                Ok(t.bits_of(v))
            };
            let ix = operand(self, m.idxen, "a buffer index operand is missing")?;
            let vo = operand(self, m.offen, "a buffer offset operand is missing")?;
            let index = self.bits_of(c.srcs[ns - 2][0]);
            let soff = self.bits_of(c.srcs[ns - 1][0]);
            let inst_off = self.g.k(m.offset as u32);
            let active = match c.active {
                Some(a) => a,
                None => self.g.kb(true),
            };
            let site = self.typed_site(d16)?;
            let tv = self.g.m.global(Op::TypeVector, None, &[tu, 4]);
            let vector = self.g.op(
                Op::FunctionCall,
                tv,
                &[site, index, soff, inst_off, ix, vo, active],
            );
            let values: Vec<u32> = (0..n as u32)
                .map(|j| self.g.op(Op::CompositeExtract, tu, &[vector, j]))
                .collect();
            return Ok(Some(self.typed_results(c, values, d16)));
        }
        let buf = self.buffer_of(&c.inst.srcs[ns - 2], &c.srcs[ns - 2])?;
        let t64 = self.t64();
        // offset = soffset + inst_offset + voffset (offen) + index * stride (idxen)
        let soff = self.bits_of(c.srcs[ns - 1][0]);
        let mut off = self.zext(soff);
        off = self.add_k64(off, u64::from(m.offset as u32));
        let addr = if load { 0 } else { 1 };
        let mut at = c
            .srcs
            .get(addr)
            .filter(|_| m.offen || m.idxen)
            .map(|v| v.iter());
        if m.idxen {
            let Some(&ix) = at.as_mut().and_then(|a| a.next()) else {
                return bad("a buffer index operand is missing");
            };
            let ix = self.bits_of(ix);
            let (ix, st) = (self.zext(ix), self.zext(buf.stride));
            let scaled = self.g.op(Op::IMul, t64, &[ix, st]);
            off = self.add64(off, scaled);
        }
        if m.offen {
            let Some(&vo) = at.as_mut().and_then(|a| a.next()) else {
                return bad("a buffer offset operand is missing");
            };
            let vo = self.bits_of(vo);
            let vo = self.zext(vo);
            off = self.add64(off, vo);
        }
        let base = self.add64(buf.base, off);
        let mut out = Vec::new();
        if let Some(op) = atomic {
            let Some(&data) = c.srcs[0].first() else {
                return bad("a buffer atomic without data");
            };
            let data = self.bits_of(data);
            // RDNA2 BUFFER_ATOMIC_CMPSWAP uses VDATA = {replacement, comparison}.
            // Its result (with GLC) replaces only the first VGPR, as lowered by the IR.
            let compare = if op == Op::AtomicCompareExchange {
                if c.srcs[0].len() != 2 || c.inst.dsts.len() != usize::from(m.glc) {
                    return bad("a buffer compare-exchange with the wrong operand width");
                }
                Some(self.bits_of(c.srcs[0][1]))
            } else {
                None
            };
            let tu = self.g.t_u32();
            let tmp = self.tmp_var();
            let zero = self.g.k(0);
            self.g.store(tmp, zero);
            let valid = self.in_range(&buf, off, 0);
            let ok = self.and(valid, c.active);
            self.guarded(Some(ok), |t| {
                let pt = t.g.t_ptr(StorageClass::PhysicalStorageBuffer, tu);
                let ptr = t.g.op(Op::ConvertUToPtr, pt, &[base]);
                // Device scope, relaxed, as for image atomics. glc only controls the result.
                let (scope, sem) = (t.g.k(1), t.g.k(0));
                let old = if let Some(compare) = compare {
                    t.g.op(op, tu, &[ptr, scope, sem, sem, data, compare])
                } else {
                    t.g.op(op, tu, &[ptr, scope, sem, data])
                };
                t.g.store(tmp, old);
                Ok(())
            })?;
            if !c.inst.dsts.is_empty() {
                let old = self.g.load(tu, tmp);
                out.push(self.lane_result(c, 0, old));
            }
            return Ok(Some(out));
        }
        if typed.is_some() || store_format {
            let format = if i.enc == Enc::Mtbuf {
                // the instruction's format overrides the resource's
                let code = unified_typed(m.format);
                if code == 0 {
                    return refuse(&format!("{name} of format {}", m.format));
                }
                self.g.k(code)
            } else {
                self.resource_format(&c.inst.srcs[ns - 2], &c.srcs[ns - 2])?
            };
            if store_format {
                if c.srcs[0].len() != if d16 { 2 } else { 4 } {
                    return bad("a format store whose data does not match its width");
                }
                let selectors = if i.enc == Enc::Mtbuf {
                    self.g.k(0xfac) // MTBUF uses identity selection
                } else {
                    self.resource_selectors(&c.inst.srcs[ns - 2], &c.srcs[ns - 2])?
                };
                let data = if d16 {
                    // RDNA2 8.1.4: x,y in the first VGPR, z,w in the second.
                    // Integer formats interpret the halves as u16/i16; other formats
                    // take f16, widened exactly before the existing store conversion.
                    let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
                    let (five, seven, two, three, sixteen) = (
                        self.g.k(5),
                        self.g.k(7),
                        self.g.k(2),
                        self.g.k(3),
                        self.g.k(16),
                    );
                    let numeric = self.g.op(Op::ShiftRightLogical, tu, &[format, five]);
                    let numeric = self.g.op(Op::BitwiseAnd, tu, &[numeric, seven]);
                    let uint = self.g.op(Op::IEqual, tb, &[numeric, two]);
                    let sint = self.g.op(Op::IEqual, tb, &[numeric, three]);
                    let mask = self.g.k(0xffff);
                    [0, 1, 2, 3].map(|j| {
                        let raw = self.bits_of(c.srcs[0][j / 2]);
                        let raw = if j % 2 == 0 {
                            raw
                        } else {
                            self.g.op(Op::ShiftRightLogical, tu, &[raw, sixteen])
                        };
                        let half = self.g.op(Op::BitwiseAnd, tu, &[raw, mask]);
                        let signed = self.g.op(Op::ShiftLeftLogical, tu, &[half, sixteen]);
                        let signed = self.g.op(Op::ShiftRightArithmetic, tu, &[signed, sixteen]);
                        let float = self.g.unpack_half(half);
                        let value = self.g.select(sint, signed, float);
                        self.g.select(uint, half, value)
                    })
                } else {
                    [0, 1, 2, 3].map(|j| self.bits_of(c.srcs[0][j]))
                };
                let data = if i.enc == Enc::Mtbuf {
                    data
                } else {
                    self.typed_store_channels(data, format, selectors)
                };
                let active = if d16 {
                    // A formatted access is all-or-nothing (RDNA2 8.1.5), unlike a
                    // raw dwordxN store. Check the complete encoded element first.
                    let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
                    let (three, seven, packed, four, one) = (
                        self.g.k(3),
                        self.g.k(7),
                        self.g.k(PACKED),
                        self.g.k(4),
                        self.g.k(1),
                    );
                    let count = self.g.op(Op::BitwiseAnd, tu, &[format, seven]);
                    let log2 = self.g.op(Op::ShiftRightLogical, tu, &[format, three]);
                    let log2 = self.g.op(Op::BitwiseAnd, tu, &[log2, three]);
                    let is_packed = self.g.op(Op::IEqual, tb, &[log2, packed]);
                    let size = self.g.op(Op::ShiftLeftLogical, tu, &[one, log2]);
                    let size = self.g.op(Op::IMul, tu, &[size, count]);
                    let size = self.g.select(is_packed, four, size);
                    let size = self.zext(size);
                    let end = self.add64(off, size);
                    let valid = self.g.op(Op::ULessThanEqual, tb, &[end, buf.size]);
                    Some(self.and(valid, c.active))
                } else {
                    c.active
                };
                if d16 {
                    for (j, value) in data.into_iter().enumerate() {
                        self.typed_store(
                            &buf,
                            (off, base),
                            format,
                            j as u32,
                            (value, true),
                            active,
                        )?;
                    }
                } else {
                    self.typed_store_xyzw(&buf, (off, base), format, data, active)?;
                }
                return Ok(Some(out));
            }
            // Decode before swizzling: even an x-only load can select w or a constant.
            let selectors = if i.enc == Enc::Mtbuf {
                self.g.k(0xfac)
            } else {
                self.resource_selectors(&c.inst.srcs[ns - 2], &c.srcs[ns - 2])?
            };
            let tu = self.g.t_u32();
            let tv = self.g.m.global(Op::TypeVector, None, &[tu, 4]);
            let decoder = self.typed_decoder(d16)?;
            let active = match c.active {
                Some(a) => a,
                None => self.g.kb(true),
            };
            let vector = self.g.op(
                Op::FunctionCall,
                tv,
                &[decoder, off, base, buf.size, format, active],
            );
            let values = self.typed_swizzle(vector, format, selectors, d16, n);
            out = self.typed_results(c, values, d16);
            return Ok(Some(out));
        }
        if !load && matches!(n, 2 | 4) {
            let Some(data) = c.srcs[0].get(..n) else {
                return bad("a buffer store with too few data dwords");
            };
            let data: Vec<u32> = data.iter().map(|&d| self.bits_of(d)).collect();
            self.wide_store(&buf, (off, base), &data, c.active)?;
            return Ok(Some(out));
        }
        for j in 0..n {
            let valid = self.in_range(&buf, off, j as u64);
            let a = self.add_k64(base, 4 * j as u64);
            if load {
                let ok = self.and(valid, c.active);
                let v = self.guarded_load(a, ok)?;
                out.push(self.lane_result(c, j, v));
            } else {
                let Some(&d) = c.srcs[0].get(j) else {
                    return bad("a buffer store with too few data dwords");
                };
                let d = self.bits_of(d);
                let ok = self.and(valid, c.active);
                self.guarded(Some(ok), |t| {
                    t.bda_store_u32(a, d);
                    Ok(())
                })?;
            }
        }
        Ok(Some(out))
    }

    /// Stores `data` (2 or 4 dwords) at byte `off` of `buf` (address `base`): one vector
    /// store when the whole of it is inside the buffer at an address aligned to its size,
    /// else dword by dword, each one checked. Title memory is imported host memory, where the
    /// NVIDIA GPU measured wrote 16 aligned bytes at once tens of times faster than the same
    /// bytes in four stores (loads cost the same either way).
    fn wide_store(
        &mut self,
        buf: &Buf,
        (off, base): (u32, u32),
        data: &[u32],
        active: Option<u32>,
    ) -> R<()> {
        let n = data.len() as u32;
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let last = self.in_range(buf, off, u64::from(n - 1));
        let low = self.g.op(Op::UConvert, tu, &[base]);
        let (mask, zero) = (self.g.k(4 * n - 1), self.g.k(0));
        let low = self.g.op(Op::BitwiseAnd, tu, &[low, mask]);
        let aligned = self.g.op(Op::IEqual, tb, &[low, zero]);
        let whole = self.and(last, Some(aligned));
        let whole = self.and(whole, active);
        let (wide, narrow, merge) = (self.g.m.id(), self.g.m.id(), self.g.m.id());
        self.g.op0(Op::SelectionMerge, &[merge, 0]);
        self.g.term(Op::BranchConditional, &[whole, wide, narrow]);
        self.g.label(wide);
        let tv = self.g.m.global(Op::TypeVector, None, &[tu, n]);
        let p = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, tv);
        let ptr = self.g.op(Op::ConvertUToPtr, p, &[base]);
        let v = self.g.op(Op::CompositeConstruct, tv, data);
        // MemoryAccess Aligned
        self.g.op0(Op::Store, &[ptr, v, 2, 4 * n]);
        self.g.branch(merge);
        self.g.label(narrow);
        for (j, &d) in data.iter().enumerate() {
            let valid = self.in_range(buf, off, j as u64);
            let ok = self.and(valid, active);
            let a = self.add_k64(base, 4 * j as u64);
            self.guarded(Some(ok), |t| {
                t.bda_store_u32(a, d);
                Ok(())
            })?;
        }
        self.g.branch(merge);
        self.g.label(merge);
        Ok(())
    }

    // -----------------------------------------------------------------------------------
    // Images

    /// The `Dim` and arrayed flag of a MIMG dimension, and its coordinate count.
    fn image_dim(dim: u8) -> Option<(u32, u32, u32)> {
        // (SPIR-V Dim, arrayed, coordinates the address holds). The host makes every
        // non-volume texture a 2D Vulkan image, so a 1D view is never a 1D Vulkan view: a 1D
        // access reads row 0 of a 2D image (`pad_1d` gives it y = 0).
        match dim {
            0 => Some((1, 0, 1)),
            1 => Some((1, 0, 2)),
            2 => Some((2, 0, 3)),
            3 => Some((3, 0, 3)),
            5 => Some((1, 1, 3)),
            _ => None,
        }
    }

    /// The components of a 1D access to a texture the host holds as a 2D image of one row:
    /// `zero` added as y, so the coordinate, gradient or offset has the 2D image's two.
    fn pad_1d(dim: u8, comps: &mut Vec<u32>, zero: u32) {
        if dim == 0 {
            comps.push(zero);
        }
    }

    /// The array of sampled images of this dimension (set 0, binding 0).
    fn texture_array(&mut self, dim: u8) -> (u32, u32) {
        self.texture_array_of(dim, false)
    }

    /// `texture_array`, or (`uint`) its unsigned integer twin (binding 5): an integer view (a
    /// stencil plane among them) is fetched only through an integer sampled type (Vulkan's
    /// numeric format match).
    fn texture_array_of(&mut self, dim: u8, uint: bool) -> (u32, u32) {
        let cached = if uint {
            self.res().int_textures.get(&dim).copied()
        } else {
            self.res().textures.get(&dim).copied()
        };
        if let Some(t) = cached {
            return t;
        }
        let (d, arrayed, _) = Self::image_dim(dim).expect("a dimension that was checked");
        self.g.m.capability(Capability::RuntimeDescriptorArray);
        self.g
            .m
            .capability(Capability::SampledImageArrayNonUniformIndexing);
        self.g.m.capability(Capability::ShaderNonUniform);
        let ts = self.scalar(if uint { Class::Uint } else { Class::Float });
        let img = self
            .g
            .m
            .global(Op::TypeImage, None, &[ts, d, 0, arrayed, 0, 1, 0]);
        let arr = self.g.m.global(Op::TypeRuntimeArray, None, &[img]);
        let var = self.global(StorageClass::UniformConstant, arr);
        self.g
            .m
            .decorate(var, Decoration::DescriptorSet, &[SET_BINDLESS]);
        if uint {
            self.g
                .m
                .decorate(var, Decoration::Binding, &[BIND_SAMPLED_UINT]);
            self.g.m.name(var, &format!("utextures_dim{dim}"));
            self.res().int_textures.insert(dim, (var, img));
        } else {
            self.g.m.decorate(var, Decoration::Binding, &[BIND_SAMPLED]);
            self.g.m.name(var, &format!("textures_dim{dim}"));
            self.res().textures.insert(dim, (var, img));
        }
        (var, img)
    }

    fn t_sampler(&mut self) -> u32 {
        self.g.m.global(Op::TypeSampler, None, &[])
    }

    /// The array of samplers (set 0, binding 2), or (`cmp`) of their comparison variants
    /// (binding 4): a depth compare through a plain sampler is undefined.
    fn sampler_array(&mut self, cmp: bool) -> u32 {
        let have = if cmp {
            self.res().sampler_cmp_array
        } else {
            self.res().sampler_array
        };
        if let Some(v) = have {
            return v;
        }
        self.g.m.capability(Capability::RuntimeDescriptorArray);
        self.g
            .m
            .capability(Capability::SampledImageArrayNonUniformIndexing);
        self.g.m.capability(Capability::ShaderNonUniform);
        let s = self.t_sampler();
        let arr = self.g.m.global(Op::TypeRuntimeArray, None, &[s]);
        let var = self.global(StorageClass::UniformConstant, arr);
        self.g
            .m
            .decorate(var, Decoration::DescriptorSet, &[SET_BINDLESS]);
        self.g.m.decorate(
            var,
            Decoration::Binding,
            &[if cmp {
                BIND_SAMPLERS_CMP
            } else {
                BIND_SAMPLERS
            }],
        );
        self.g
            .m
            .name(var, if cmp { "samplers_cmp" } else { "samplers" });
        if cmp {
            self.res().sampler_cmp_array = Some(var);
        } else {
            self.res().sampler_array = Some(var);
        }
        var
    }

    /// The variable of static sampler `k` (set 1, binding k).
    fn static_sampler(&mut self, desc: SamplerDesc) -> u32 {
        let k = match self.res().samplers.iter().position(|d| *d == desc) {
            Some(k) => k,
            None => {
                self.res().samplers.push(desc);
                self.res().samplers.len() - 1
            }
        };
        if let Some(&v) = self.res().static_vars.get(k) {
            return v;
        }
        let s = self.t_sampler();
        let var = self.global(StorageClass::UniformConstant, s);
        self.g
            .m
            .decorate(var, Decoration::DescriptorSet, &[SET_STATIC]);
        self.g.m.decorate(var, Decoration::Binding, &[k as u32]);
        self.g.m.name(var, &format!("static_sampler{k}"));
        self.res().static_vars.push(var);
        var
    }

    fn non_uniform(&mut self, id: u32) -> u32 {
        self.g.m.decorate(id, Decoration::NonUniform, &[]);
        id
    }

    /// Element `index` of a descriptor array, loaded.
    fn array_element(&mut self, var: u32, elem: u32, index: u32) -> u32 {
        let p = self.g.t_ptr(StorageClass::UniformConstant, elem);
        let a = self.g.op(Op::AccessChain, p, &[var, index]);
        self.non_uniform(a);
        let v = self.g.load(elem, a);
        self.non_uniform(v)
    }

    /// The direction a cube face coordinate triple `(s, t, face)` stands for: the hardware's
    /// face coordinates are `sc / |ma| / 2 + 1.5` and `tc / |ma| / 2 + 1.5`, so the face
    /// plane coordinates in [-1, 1] are `2 * (x - 1.5)`; the face order is +X, -X, +Y, -Y,
    /// +Z, -Z with the usual `sc`, `tc` and `ma` of each.
    ///
    /// With `delta` the arguments are a *change* of the face coordinates (a gradient) on `face`
    /// and the result the change of the direction it stands for, with the major axis fixed:
    /// `2 * d` along the face's `sc` and `tc` axes, nothing along `ma`. Vulkan's cube gradients
    /// are direction derivatives and it projects them on the face with `1 / (2 |ma|)` as the
    /// hardware does; the direction above has `|ma| = 1`, so the face derivatives come out
    /// equal to the console's.
    fn cube_direction(&mut self, s: u32, t: u32, face: u32, delta: bool) -> u32 {
        let (tf, tb) = (self.g.t_f32(), self.g.t_bool());
        let (c15, c2) = (self.g.fconst(1.5), self.g.fconst(2.0));
        let one = self.g.fconst(if delta { 0.0 } else { 1.0 });
        let plane = |t: &mut Self, x: u32| {
            let d = if delta {
                x
            } else {
                t.g.op(Op::FSub, tf, &[x, c15])
            };
            t.g.op(Op::FMul, tf, &[d, c2])
        };
        let (a, b) = (plane(self, s), plane(self, t));
        let (na, nb) = (
            self.g.op(Op::FNegate, tf, &[a]),
            self.g.op(Op::FNegate, tf, &[b]),
        );
        let mone = self.g.op(Op::FNegate, tf, &[one]);
        let tu = self.g.t_u32();
        let fi = self.g.op(Op::ConvertFToU, tu, &[face]);
        let pick = |t: &mut Self, vals: [u32; 6]| {
            let mut r = vals[5];
            for f in (0..5).rev() {
                let k = t.g.k(f as u32);
                let is = t.g.op(Op::IEqual, tb, &[fi, k]);
                r = t.g.op(Op::Select, tf, &[is, vals[f], r]);
            }
            r
        };
        // (x, y, z) of each face with |major| = 1 (sc: +X -z, -X +z, +Y +x, -Y +x, +Z +x, -Z -x;
        // tc: +X -y, -X -y, +Y +z, -Y -z, +Z -y, -Z -y)
        let x = pick(self, [one, mone, a, a, a, na]);
        let y = pick(self, [nb, nb, one, mone, nb, nb]);
        let z = pick(self, [na, a, b, nb, one, mone]);
        let v3 = self.g.m.global(Op::TypeVector, None, &[tf, 3]);
        self.g.op(Op::CompositeConstruct, v3, &[x, y, z])
    }

    /// Component `k` of a group of float address components starting at dword `at`: a dword
    /// each, or with `a16` two f16 per dword, the first in the low half.
    fn address_f32(&mut self, addr: &[Opd<Gen>], a16: bool, at: usize, k: usize) -> u32 {
        let tf = self.g.t_f32();
        if !a16 {
            let bits = self.bits_of(addr[at + k]);
            return self.g.as_f32(bits);
        }
        let w = self.bits_of(addr[at + k / 2]);
        let v2 = self.g.m.global(Op::TypeVector, None, &[tf, 2]);
        let pair = self.g.ext(v2, GL::UnpackHalf2x16, &[w]);
        self.g.op(Op::CompositeExtract, tf, &[pair, (k % 2) as u32])
    }

    /// The results of an image read in its destination dwords: one per channel, or with `d16`
    /// two f16 per dword, the first in the low half (the high half of an odd last dword 0).
    fn image_results(
        &mut self,
        c: &Ctx<Gen>,
        vals: Vec<u32>,
        d16: bool,
        what: &str,
    ) -> R<Vec<Opd<Gen>>> {
        let ndst = if d16 {
            vals.len().div_ceil(2)
        } else {
            vals.len()
        };
        if ndst != c.inst.dsts.len() {
            return bad(&format!("{what} whose results do not match its dmask"));
        }
        let mut out = Vec::new();
        if d16 {
            let (tf, tu) = (self.g.t_f32(), self.g.t_u32());
            let v2 = self.g.m.global(Op::TypeVector, None, &[tf, 2]);
            let zero = self.g.fconst(0.0);
            for (j, pair) in vals.chunks(2).enumerate() {
                let hi = pair.get(1).copied().unwrap_or(zero);
                let v = self.g.op(Op::CompositeConstruct, v2, &[pair[0], hi]);
                let packed = self.g.ext(tu, GL::PackHalf2x16, &[v]);
                out.push(self.lane_result(c, j, packed));
            }
        } else {
            for (j, x) in vals.into_iter().enumerate() {
                let bits = self.g.as_bits(x);
                out.push(self.lane_result(c, j, bits));
            }
        }
        Ok(out)
    }

    /// `image_get_resinfo`: the size of the image at the level the address holds, in the
    /// console's layout: width, height, depth (a 3D image's, an array's layers, or a cube's six
    /// faces), then the number of levels; a channel the dimension has no such extent for reads 1
    /// (a 1D image's height and depth, a 2D image's depth).
    ///
    /// shortcuts: a level past the last one reads the last one's size; a cube is six faces
    /// [by extension of the cube array's 6 x cubes, unverified for a plain cube]; a UAV's view
    /// holds one level, which the query reads whatever the address says, and counts 1 level.
    fn image_resinfo(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        let m = c.inst.instr.img;
        if m.tfe || m.lwe || m.d16 {
            return refuse("image_get_resinfo with d16, tfe or lwe");
        }
        let dim = match m.dim {
            0 | 1 | 2 | 3 | 5 => m.dim,
            d => return refuse(&format!("image_get_resinfo on dimension {d}")),
        };
        // a cube's third channel is, on the console, 6 x the number of cubes of a cube array;
        // this translator has no cube arrays, so it cannot tell what the program expects there
        if dim == 3 && m.dmask & 4 != 0 {
            return refuse("image_get_resinfo on a cube reading its third channel (cube array)");
        }
        let ns = c.srcs.len();
        if ns != 2 || c.srcs[0].len() != 1 || c.srcs[1].len() < 8 {
            return bad("an image size query whose operands do not match its form");
        }
        let chans: Vec<u32> = (0..4).filter(|ch| m.dmask >> ch & 1 != 0).collect();
        if chans.len() != c.inst.dsts.len() {
            return bad("an image size query whose results do not match its dmask");
        }
        let (_, kind) = self.image_slot_kind(&c.inst.srcs[1], false)?;
        if kind.is_some_and(|k| !matches!(k, 0 | 3)) {
            return refuse(&format!(
                "image_get_resinfo on a resource of kind {}",
                kind.unwrap_or(0)
            ));
        }
        // an a16 address carries the level in its low half
        let mut mip = self.bits_of(c.srcs[0][0]);
        if m.a16 {
            let mask = self.g.k(0xffff);
            let tu = self.g.t_u32();
            mip = self.g.op(Op::BitwiseAnd, tu, &[mip, mask]);
        }
        let index = self.bits_of(c.srcs[1][0]);
        self.non_uniform(index);
        self.g.m.capability(Capability::ImageQuery);
        let (tf, tu) = (self.g.t_f32(), self.g.t_u32());
        let v4 = self.vec4(Class::Float);
        // the four dwords [width, height, depth, levels] as the bits of a float vector
        let res = if let Some(kind) = kind {
            self.image_size_at(dim, index, mip, kind == 3, c.active)
        } else {
            // a slot the program indexes at run time, or that no row names: the registry's tag
            // says whether it is an SRV (2) or a UAV (3); the other kinds read zero
            let rec = self.record(index);
            let tag = match c.active {
                Some(active) => self.guarded_load(rec, active)?,
                None => self.bda_u32(rec),
            };
            let tmp = if let Some(tmp) = self.res().tmp_image {
                tmp
            } else {
                let ptr = self.g.t_ptr(StorageClass::Function, v4);
                let tmp = self.g.m.id();
                self.g.local(ptr, tmp, None);
                self.res().tmp_image = Some(tmp);
                tmp
            };
            let zero = self.g.m.global(Op::ConstantNull, Some(v4), &[]);
            self.g.store(tmp, zero);
            for (value, storage) in [(2, false), (3, true)] {
                let tb = self.g.t_bool();
                let value = self.g.k(value);
                let matches = self.g.op(Op::IEqual, tb, &[tag, value]);
                let active = self.and(matches, c.active);
                self.guarded(Some(active), |t| {
                    let size = t.image_size_at(dim, index, mip, storage, None);
                    t.g.store(tmp, size);
                    Ok(())
                })?;
            }
            self.g.load(v4, tmp)
        };
        let mut out = Vec::new();
        for (j, &ch) in chans.iter().enumerate() {
            let f = self.g.op(Op::CompositeExtract, tf, &[res, ch]);
            let bits = self.g.op(Op::Bitcast, tu, &[f]);
            out.push(self.lane_result(c, j, bits));
        }
        Ok(Some(out))
    }

    /// The size query of one image of the table: a float vector holding the bits of
    /// `[width, height, depth, levels]`.
    /// A sampled view's is queried in binding 0 and its unsigned integer twin, keeping the one
    /// of the view's class (`sampled_read`; `active` as there).
    fn image_size_at(
        &mut self,
        dim: u8,
        index: u32,
        mip: u32,
        storage: bool,
        active: Option<u32>,
    ) -> u32 {
        if storage {
            let (var, img) = self.storage_array(dim);
            return self.image_size_of(dim, var, img, index, mip, true);
        }
        let is_uint = self.sampled_is_uint(index, active);
        let (var, img) = self.texture_array_of(dim, false);
        let float = self.image_size_of(dim, var, img, index, mip, false);
        let (var, img) = self.texture_array_of(dim, true);
        let uint = self.image_size_of(dim, var, img, index, mip, false);
        self.select4(is_uint, uint, float)
    }

    /// `image_size_at` of the image at `index` of array `var` of image type `img`.
    fn image_size_of(
        &mut self,
        dim: u8,
        var: u32,
        img: u32,
        index: u32,
        mip: u32,
        storage: bool,
    ) -> u32 {
        let tu = self.g.t_u32();
        let ti = self.g.m.global(Op::TypeInt, None, &[32, 1]);
        let image = self.image_element(var, img, index);
        // the extents the query returns: width, then height or layers, then depth or layers
        // (a 1D texture is a 2D image of one row)
        let n = match dim {
            0 | 1 | 3 => 2,
            _ => 3,
        };
        let tiv = if n == 1 {
            ti
        } else {
            self.g.m.global(Op::TypeVector, None, &[ti, n])
        };
        let one = self.g.m.global(Op::Constant, Some(ti), &[1]);
        let (size, levels) = if storage {
            (self.g.op(Op::ImageQuerySize, tiv, &[image]), one)
        } else {
            let levels = self.g.op(Op::ImageQueryLevels, ti, &[image]);
            let last = self.g.op(Op::ISub, ti, &[levels, one]);
            let zero = self.g.m.global(Op::Constant, Some(ti), &[0]);
            let mip = self.g.op(Op::Bitcast, ti, &[mip]);
            let level = self.g.ext(ti, GL::SClamp, &[mip, zero, last]);
            (
                self.g.op(Op::ImageQuerySizeLod, tiv, &[image, level]),
                levels,
            )
        };
        let part = |t: &mut Self, k: u32| {
            if n == 1 {
                size
            } else {
                t.g.op(Op::CompositeExtract, ti, &[size, k])
            }
        };
        let width = part(self, 0);
        let six = self.g.m.global(Op::Constant, Some(ti), &[6]);
        let extents = match dim {
            0 => [width, one, one],
            1 => [width, part(self, 1), one],
            2 | 5 => [width, part(self, 1), part(self, 2)],
            // the cube's third channel is refused by the caller: only width and height are read
            _ => [width, part(self, 1), six],
        };
        let v4 = self.vec4(Class::Float);
        let words: Vec<u32> = extents
            .into_iter()
            .chain([levels])
            .map(|v| {
                let bits = self.g.op(Op::Bitcast, tu, &[v]);
                self.g.as_f32(bits)
            })
            .collect();
        self.g.op(Op::CompositeConstruct, v4, &words)
    }

    fn image_sample(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        let i = &c.inst.instr;
        let name = i.name();
        // Keep coarse-derivative (_cd) and unrelated sample forms refused. The decoder's
        // flags describe the address pieces of these fine-gradient variants, including G16.
        let grad = matches!(
            name.strip_suffix("_g16").unwrap_or(name),
            "image_sample_d"
                | "image_sample_d_cl"
                | "image_sample_d_o"
                | "image_sample_d_cl_o"
                | "image_sample_c_d"
                | "image_sample_c_d_cl"
                | "image_sample_c_d_o"
                | "image_sample_c_d_cl_o"
        );
        let (explicit, zero_lod) = match name {
            "image_sample" | "image_sample_b" => (false, false),
            "image_sample_l" => (true, false),
            "image_sample_lz" => (true, true),
            // depth compare at level 0
            "image_sample_c_lz" => (true, true),
            // base level, whatever the stage: nothing to derive
            "image_gather4_lz" | "image_gather4_lz_o" => (true, true),
            // an explicit level, which a Vulkan gather does not take: four texel fetches
            "image_gather4_l" | "image_gather4_l_o" => (true, false),
            // explicit gradients, no level
            _ if grad => (true, false),
            // the level an implicit sample would take
            "image_get_lod" => (false, false),
            _ => return Ok(None),
        };
        let has = |flag| i.info.flags & flag != 0;
        let g16 = grad && has(ops::FLAG_IMG_G16);
        let clamp = grad && has(ops::FLAG_IMG_CLAMP);
        if clamp && !self.host.resource_min_lod {
            return refuse(&format!("{name} requires shaderResourceMinLod"));
        }
        let bias = name == "image_sample_b";
        let fetch4 = matches!(name, "image_gather4_l" | "image_gather4_l_o");
        let gather = fetch4 || matches!(name, "image_gather4_lz" | "image_gather4_lz_o");
        let offset = (grad && has(ops::FLAG_IMG_OFFSET))
            || matches!(name, "image_gather4_lz_o" | "image_gather4_l_o");
        let cmp = name == "image_sample_c_lz" || (grad && has(ops::FLAG_IMG_COMPARE));
        let query = name == "image_get_lod";
        let m = i.img;
        if m.tfe || m.lwe || m.unorm {
            return refuse(&format!("{name} with tfe, lwe or unorm"));
        }
        let Some((_, _, ncoord)) = Self::image_dim(m.dim) else {
            return refuse(&format!("{name} on dimension {}", m.dim));
        };
        let ncoord = ncoord as usize;
        // a gather reads the four texels of a 2D footprint: not on a 1D or 3D image; SPIR-V has
        // no depth compare on a 3D image
        if (gather && !matches!(m.dim, 1 | 3 | 5)) || (cmp && m.dim == 2) {
            return refuse(&format!("{name} on dimension {}", m.dim));
        }
        if (offset || fetch4) && m.dim == 3 {
            return refuse(&format!("{name} on dimension {}", m.dim));
        }
        let ns = c.srcs.len();
        if ns < 3 || c.srcs[ns - 2].len() < 8 || c.srcs[ns - 1].len() < 4 {
            return bad("an image sample whose operands do not match its form");
        }
        let nlod = usize::from(name == "image_sample_l" || fetch4);
        // the gradients: dx then dy, one component per dimension of the footprint
        let ngrad: usize = match (grad, m.dim) {
            (false, _) => 0,
            (true, 0) => 1,
            (true, 1 | 5) => 2,
            (true, 2) => 3,
            // a cube's gradients are in face space: ds and dt of its face
            (true, 3) => 2,
            (true, d) => return refuse(&format!("{name} on dimension {d}")),
        };
        // RDNA2 8.2.5 / gfx10::img_naddr: offset, bias, compare, dx, dy, coordinates,
        // then level/clamp. A16 packs the coordinate body including the final clamp; G16
        // packs each gradient separately (an odd dx never shares its last word with dy).
        // Offset, bias and compare always retain their own full dwords.
        let at_grad = usize::from(offset) + usize::from(bias) + usize::from(cmp);
        let grad_words = if g16 { ngrad.div_ceil(2) } else { ngrad };
        let at_coord = at_grad + 2 * grad_words;
        let ncl = ncoord + nlod + usize::from(clamp);
        let addr = &c.srcs[ns - 3];
        if addr.len() != at_coord + if m.a16 { ncl.div_ceil(2) } else { ncl } {
            return refuse(&format!("{name} with an address of {} dwords", addr.len()));
        }
        let texel_offset = if offset && !fetch4 {
            let Some(word) = self.constant_vgpr(c.inst.srcs[ns - 3][0], c.inst, 0) else {
                return refuse(&format!("{name} with a nonconstant texel offset"));
            };
            // RDNA packs signed six-bit offsets in successive bytes. ConstOffset needs
            // no optional gather feature; keep to Vulkan's portable [-8, 7] range.
            let n = if gather { 2 } else { ngrad };
            let components: Vec<i32> = (0..n)
                .map(|k| ((word << (26 - 8 * k)) as i32) >> 26)
                .collect();
            if components.iter().any(|&x| !(-8..=7).contains(&x)) {
                return refuse(&format!("{name} with a texel offset outside -8..7"));
            }
            let ti = self.g.m.global(Op::TypeInt, None, &[32, 1]);
            let mut ks: Vec<u32> = components
                .into_iter()
                .map(|x| self.g.m.global(Op::Constant, Some(ti), &[x as u32]))
                .collect();
            let izero = self.g.m.global(Op::Constant, Some(ti), &[0]);
            Self::pad_1d(m.dim, &mut ks, izero);
            Some(if ks.len() == 1 {
                ks[0]
            } else {
                let tv = self
                    .g
                    .m
                    .global(Op::TypeVector, None, &[ti, ks.len() as u32]);
                self.g.m.global(Op::ConstantComposite, Some(tv), &ks)
            })
        } else {
            None
        };
        let is_vertex = matches!(self.io(), StageIo::Vertex(_));
        if is_vertex && !explicit {
            return refuse("image_sample in a vertex stage");
        }
        if !explicit {
            match self.io() {
                StageIo::Compute(cs) => {
                    if self.s.masks.lanes.values().any(|u| *u == LaneUse::Rank) {
                        return refuse(&format!("{name} with implicit compute derivatives and subgroup-ordered logical IDs: derivative quad mapping is not proven"));
                    }
                    // Console compute quads are lanes 4k..4k+3; console lanes here are
                    // LocalInvocationIndex modulo wave size. QuadsKHR instead groups x/y
                    // coordinates, which disagrees for most workgroup shapes.
                    if !cs.group.iter().product::<u32>().is_multiple_of(4) {
                        return refuse(&format!("{name} with implicit compute derivatives requires a workgroup size divisible by four"));
                    }
                    let Some(extension) = self.host.compute_derivatives else {
                        return refuse(&format!("{name} with implicit compute derivatives requires KHR/NV computeDerivativeGroupLinear"));
                    };
                    // Every invocation of a host subgroup must reach the sample: lane branches
                    // were made subgroup-wide (`BranchKind::Quad`) when their region allowed it,
                    // and the result write stays under `active`. Do not invent helper invocations.
                    if self.s.branches.iter().flatten().any(|b| matches!(b, BranchKind::Lane(_))) {
                        return refuse(&format!("{name} with implicit compute derivatives: a lane branch could not be made subgroup-wide (scalar side effect, barrier or cross-lane operation in its region: {})", self.s.quad_blocker.as_deref().unwrap_or("none recorded")));
                    }
                    // `s_wqm` is a lane-wise copy here: exact only on whole quads already
                    if let Some(w) = crate::shader::structure::wqm_off_entry(self.f) {
                        return refuse(&format!("{name} with implicit compute derivatives: {w} re-enables quad members from a mask that is not the entry EXEC (complete lane quads are not proven)"));
                    }
                    self.g.m.extension(extension.spirv_extension());
                    self.g.m.capability(Capability::ComputeDerivativeGroupLinearKHR);
                    self.res().compute_derivatives = true;
                }
                StageIo::Mesh(_) => return refuse(&format!("{name} with implicit mesh derivatives: console lane quad mapping and mesh derivative support are not proven")),
                _ => {}
            }
        }
        let chans: Vec<u32> = (0..4).filter(|ch| m.dmask >> ch & 1 != 0).collect();
        if gather {
            // one channel, four texels
            if chans.len() != 1 {
                return refuse(&format!("{name} with dmask {:#x}", m.dmask));
            }
        } else if cmp && m.dmask != 1 {
            // the comparison result is one value, in the first channel
            return refuse(&format!("{name} with dmask {:#x}", m.dmask));
        }
        // the resource: only a table slot has an image we can name
        let rsrc = &c.inst.srcs[ns - 2];
        let loaded = |t: &mut Self, s: Option<&Src>| matches!(s, Some(Src::Val(v)) if t.res().analysis.loaded.contains(v));
        if !loaded(self, rsrc.first()) {
            return refuse("an image that is not loaded from a table");
        }
        let (tex, img) = self.texture_array(m.dim);
        let index = self.bits_of(c.srcs[ns - 2][0]);
        self.non_uniform(index);
        let image = self.image_element(tex, img, index);
        // the sampler: loaded from a table, or four constant words (a comparison sampler for a
        // depth compare)
        let samp = &c.inst.srcs[ns - 1];
        // the address modes (2 edge, 6 border) and the border colour of a gather with a level
        let mut edge = ([2u8; 2], 0u8);
        let ts = self.t_sampler();
        let shadow = match samp.first() {
            Some(&Src::Val(v)) if self.res().analysis.shadow_samplers.contains(&v) => {
                Some(self.f.vals[v.0 as usize].reg)
            }
            _ => None,
        };
        let sampler = if loaded(self, samp.first()) || shadow.is_some() {
            let arr = self.sampler_array(cmp);
            let si = match shadow {
                Some(reg) => {
                    let (var, tu) = (self.shadow_var(reg), self.g.t_u32());
                    self.g.load(tu, var)
                }
                None => self.bits_of(c.srcs[ns - 1][0]),
            };
            self.non_uniform(si);
            self.array_element(arr, ts, si)
        } else if let [Src::Const(a), Src::Const(b), Src::Const(c2), Src::Const(d)] = &samp[..4] {
            let mut desc = SamplerDesc::from_words([*a, *b, *c2, *d]);
            // the texel fetches of a gather with a level scale normalized coordinates and
            // clamp to the edge or to the border (a depth pyramid's out-of-range texels); a
            // table S# is not known here and stays accepted, assumed to clamp to the edge
            if fetch4 {
                let modes = [desc.address[0], desc.address[1]];
                if modes.iter().any(|m| !matches!(m, 2 | 6))
                    || a >> 15 & 1 != 0
                    || (modes.contains(&6) && desc.border == 3)
                {
                    return refuse(&format!(
                        "{name} with a constant sampler that does not clamp to the edge or the \
                         border or reads unnormalized coordinates"
                    ));
                }
                edge = (modes, desc.border);
            }
            desc.depth = cmp;
            let var = self.static_sampler(desc);
            self.g.load(ts, var)
        } else {
            return refuse("a sampler that is neither constant nor loaded from a table");
        };
        let tsi = self.g.m.global(Op::TypeSampledImage, None, &[img]);
        let si = self.g.op(Op::SampledImage, tsi, &[image, sampler]);
        self.non_uniform(si);
        // the coordinates
        let tf = self.g.t_f32();
        let mut cs = Vec::new();
        for k in 0..ncoord {
            cs.push(self.address_f32(addr, m.a16, at_coord, k));
        }
        let fzero = self.g.fconst(0.0);
        Self::pad_1d(m.dim, &mut cs, fzero);
        // the level of an array's image takes no layer
        if query && m.dim == 5 {
            cs.pop();
        }
        let coord = if m.dim == 3 {
            self.cube_direction(cs[0], cs[1], cs[2], false)
        } else if cs.len() == 1 {
            cs[0]
        } else {
            let tv = self
                .g
                .m
                .global(Op::TypeVector, None, &[tf, cs.len() as u32]);
            self.g.op(Op::CompositeConstruct, tv, &cs)
        };
        let v4 = self.vec4(Class::Float);
        let res = if query {
            // x the level the sampler's clamps give, y the unclamped one (as D3D's
            // CalculateLevelOfDetail and ...Unclamped); z and w read 0
            self.g.m.capability(Capability::ImageQuery);
            let v2 = self.g.m.global(Op::TypeVector, None, &[tf, 2]);
            let q = self.g.op(Op::ImageQueryLod, v2, &[si, coord]);
            let x = self.g.op(Op::CompositeExtract, tf, &[q, 0]);
            let y = self.g.op(Op::CompositeExtract, tf, &[q, 1]);
            let zero = self.g.fconst(0.0);
            self.g.op(Op::CompositeConstruct, v4, &[x, y, zero, zero])
        } else if fetch4 {
            let lod = self.address_f32(addr, m.a16, at_coord, ncoord);
            let word = offset.then(|| self.bits_of(addr[0]));
            self.gather_at_level(image, &cs, lod, word, chans[0], edge)
        } else if gather {
            let comp = self.g.k(chans[0]);
            match texel_offset {
                Some(off) => self.g.op(Op::ImageGather, v4, &[si, coord, comp, 8, off]),
                None => self.g.op(Op::ImageGather, v4, &[si, coord, comp]),
            }
        } else if cmp && !grad {
            let bits = self.bits_of(addr[0]);
            let dref = self.g.as_f32(bits);
            let lod = self.g.fconst(0.0);
            // ImageOperands Lod; the result is the comparison's, one value
            self.g.op(
                Op::ImageSampleDrefExplicitLod,
                tf,
                &[si, coord, dref, 2, lod],
            )
        } else if !explicit {
            if bias {
                let bits = self.bits_of(addr[usize::from(offset)]);
                let bias = self.g.as_f32(bits);
                // ImageOperands Bias: preserve implicit derivatives and sampler clamps.
                self.g
                    .op(Op::ImageSampleImplicitLod, v4, &[si, coord, 1, bias])
            } else {
                self.g.op(Op::ImageSampleImplicitLod, v4, &[si, coord])
            }
        } else if grad {
            let mut d = [0; 2];
            for (j, v) in d.iter_mut().enumerate() {
                let mut comps = Vec::new();
                for k in 0..ngrad {
                    comps.push(self.address_f32(addr, g16, at_grad + j * grad_words, k));
                }
                let fzero = self.g.fconst(0.0);
                Self::pad_1d(m.dim, &mut comps, fzero);
                *v = if m.dim == 3 {
                    self.cube_direction(comps[0], comps[1], cs[2], true)
                } else if comps.len() == 1 {
                    comps[0]
                } else {
                    let tv = self
                        .g
                        .m
                        .global(Op::TypeVector, None, &[tf, comps.len() as u32]);
                    self.g.op(Op::CompositeConstruct, tv, &comps)
                };
            }
            let mut args = vec![si, coord];
            if cmp {
                let bits = self.bits_of(addr[usize::from(offset)]);
                args.push(self.g.as_f32(bits));
            }
            // Image operands are in mask-bit order: Grad, ConstOffset, MinLod.
            let mask = 4 | if texel_offset.is_some() { 8 } else { 0 } | if clamp { 128 } else { 0 };
            args.extend([mask, d[0], d[1]]);
            args.extend(texel_offset);
            if clamp {
                self.g.m.capability(Capability::MinLod);
                args.push(self.address_f32(addr, m.a16, at_coord, ncoord));
            }
            if cmp {
                self.g.op(Op::ImageSampleDrefExplicitLod, tf, &args)
            } else {
                self.g.op(Op::ImageSampleExplicitLod, v4, &args)
            }
        } else {
            let lod = if zero_lod {
                self.g.fconst(0.0)
            } else {
                self.address_f32(addr, m.a16, at_coord, ncoord)
            };
            // ImageOperands Lod
            self.g
                .op(Op::ImageSampleExplicitLod, v4, &[si, coord, 2, lod])
        };
        // a gather returns all four texels, the sample the channels of dmask
        let vals: Vec<u32> = if cmp {
            vec![res]
        } else {
            let picked: Vec<u32> = if gather { (0..4).collect() } else { chans };
            picked
                .into_iter()
                .map(|ch| self.g.op(Op::CompositeExtract, tf, &[res, ch]))
                .collect()
        };
        let what = if gather {
            "an image gather"
        } else {
            "an image sample"
        };
        Ok(Some(self.image_results(c, vals, m.d16, what)?))
    }

    /// `image_gather4_l` and `_l_o`: channel `chan` of the four texels around `coords` (u, v
    /// and, on an array, the layer) at level `lod`, in a gather's order. Vulkan has no gather
    /// with a level (NVIDIA lacks the AMD extension), so the texels are fetched.
    ///
    /// shortcuts: the level is the nearest one the image has; coordinates are normalized and
    /// clamp to the edge, and the sampler's level clamps are not applied. A constant S# that
    /// wraps, mirrors or reads unnormalized coordinates is refused; a table S# is not known
    /// at translation and is assumed to clamp.
    fn gather_at_level(
        &mut self,
        image: u32,
        coords: &[u32],
        lod: u32,
        offset: Option<u32>,
        chan: u32,
        (modes, border): ([u8; 2], u8),
    ) -> u32 {
        self.g.m.capability(Capability::ImageQuery);
        let tf = self.g.t_f32();
        let ti = self.g.m.global(Op::TypeInt, None, &[32, 1]);
        let n = coords.len() as u32;
        let tiv = self.g.m.global(Op::TypeVector, None, &[ti, n]);
        let v4 = self.vec4(Class::Float);
        let [zero, one] = [0u32, 1].map(|k| self.g.m.global(Op::Constant, Some(ti), &[k]));
        let half = self.g.fconst(0.5);
        let fzero = self.g.fconst(0.0);
        let levels = self.g.op(Op::ImageQueryLevels, ti, &[image]);
        let last = self.g.op(Op::ISub, ti, &[levels, one]);
        let flast = self.g.op(Op::ConvertSToF, tf, &[last]);
        let near = self.g.op(Op::FAdd, tf, &[lod, half]);
        let near = self.g.ext(tf, GL::Floor, &[near]);
        let near = self.g.ext(tf, GL::FClamp, &[near, fzero, flast]);
        let level = self.g.op(Op::ConvertFToS, ti, &[near]);
        let size = self.g.op(Op::ImageQuerySizeLod, tiv, &[image, level]);
        let size: Vec<u32> = (0..n)
            .map(|k| self.g.op(Op::CompositeExtract, ti, &[size, k]))
            .collect();
        // the texel offset: signed six-bit fields in the successive bytes of its dword
        let offset: Option<[u32; 2]> = offset.map(|word| {
            let six = self.g.k(6);
            [0, 8].map(|at| {
                let at = self.g.k(at);
                let tu = self.g.t_u32();
                let v = self.g.op(Op::BitFieldSExtract, tu, &[word, at, six]);
                self.g.op(Op::Bitcast, ti, &[v])
            })
        });
        // the lower texel of the footprint per axis; the layer is the nearest one
        let base: Vec<u32> = (0..coords.len())
            .map(|k| {
                let p = if k < 2 {
                    let s = self.g.op(Op::ConvertSToF, tf, &[size[k]]);
                    let p = self.g.op(Op::FMul, tf, &[coords[k], s]);
                    self.g.op(Op::FSub, tf, &[p, half])
                } else {
                    self.g.op(Op::FAdd, tf, &[coords[k], half])
                };
                let p = self.g.ext(tf, GL::Floor, &[p]);
                let x = self.g.op(Op::ConvertFToS, ti, &[p]);
                match offset {
                    Some(o) if k < 2 => self.g.op(Op::IAdd, ti, &[x, o[k]]),
                    _ => x,
                }
            })
            .collect();
        let texels: Vec<u32> = [[0, 1], [1, 1], [1, 0], [0, 0]]
            .iter()
            .map(|step| {
                let mut inside: Option<u32> = None;
                let at: Vec<u32> = (0..coords.len())
                    .map(|k| {
                        let x = if k < 2 && step[k] == 1 {
                            self.g.op(Op::IAdd, ti, &[base[k], one])
                        } else {
                            base[k]
                        };
                        let max = self.g.op(Op::ISub, ti, &[size[k], one]);
                        if k < 2 && modes[k] == 6 {
                            // a texel outside the level reads the border colour
                            let tb = self.g.t_bool();
                            let low = self.g.op(Op::SGreaterThanEqual, tb, &[x, zero]);
                            let high = self.g.op(Op::SLessThanEqual, tb, &[x, max]);
                            let ok = self.g.op(Op::LogicalAnd, tb, &[low, high]);
                            inside = Some(match inside {
                                Some(i) => self.g.op(Op::LogicalAnd, tb, &[i, ok]),
                                None => ok,
                            });
                        }
                        self.g.ext(ti, GL::SClamp, &[x, zero, max])
                    })
                    .collect();
                let at = self.g.op(Op::CompositeConstruct, tiv, &at);
                // ImageOperands Lod
                let t = self.g.op(Op::ImageFetch, v4, &[image, at, 2, level]);
                let v = self.g.op(Op::CompositeExtract, tf, &[t, chan]);
                match inside {
                    Some(ok) => {
                        // transparent black, opaque black (alpha 1) or opaque white
                        let b = match (border, chan) {
                            (0, _) | (1, 0..=2) => 0.0,
                            _ => 1.0,
                        };
                        let b = self.g.fconst(b);
                        self.g.op(Op::Select, tf, &[ok, v, b])
                    }
                    None => v,
                }
            })
            .collect();
        self.g.op(Op::CompositeConstruct, v4, &texels)
    }

    /// A constant word, including a VGPR copy that the consuming lanes all wrote.
    /// A predicated move can keep an old value: only use it when its EXEC is the consumer's,
    /// or the structurer proved its write active on every path through the definition.
    fn constant_vgpr(&self, s: Src, use_inst: &Inst, depth: u32) -> Option<u32> {
        if let Src::Const(k) = s {
            return Some(k);
        }
        let Src::Val(v) = s else { return None };
        if depth >= 24 {
            return None;
        }
        let ValDef::Inst { block, index } = self.f.vals[v.0 as usize].def else {
            return None;
        };
        let i = &self.f.blocks[block].insts[index];
        if i.instr.name() != "v_mov_b32" || i.instr.dpp.is_some() || i.instr.sdwa.is_some() {
            return None;
        }
        let exec = |i: &Inst| {
            i.imps
                .iter()
                .filter(|(r, _)| matches!(r, Reg::ExecLo | Reg::ExecHi))
                .copied()
                .collect::<Vec<_>>()
        };
        if self.s.guards[block][index] != Guard::Proved && exec(i) != exec(use_inst) {
            return None;
        }
        self.constant_vgpr(*i.srcs.first()?.first()?, use_inst, depth + 1)
    }

    // -----------------------------------------------------------------------------------
    // Image loads and stores (chunk 10c)

    /// The array of storage images of this dimension (set 0, binding 1): the sampled type
    /// `f32`, no format (`StorageImageReadWithoutFormat` / `WriteWithoutFormat`).
    fn storage_array(&mut self, dim: u8) -> (u32, u32) {
        self.storage_array_of(dim, Class::Float)
    }

    /// `storage_array` with the sampled type of this numeric class: an integer view is read
    /// and written only through an integer sampled type of its signedness (Vulkan's numeric
    /// format match), the views of all classes sharing binding 1.
    fn storage_array_of(&mut self, dim: u8, class: Class) -> (u32, u32) {
        let signed = match class {
            Class::Float => None,
            Class::Uint => Some(false),
            Class::Sint => Some(true),
        };
        let cached = match signed {
            None => self.res().images.get(&dim).copied(),
            Some(s) => self.res().int_images.get(&(dim, s)).copied(),
        };
        if let Some(t) = cached {
            return t;
        }
        let (d, arrayed, _) = Self::image_dim(dim).expect("a dimension that was checked");
        for cap in [
            Capability::RuntimeDescriptorArray,
            Capability::StorageImageArrayNonUniformIndexing,
            Capability::ShaderNonUniform,
            Capability::StorageImageReadWithoutFormat,
            Capability::StorageImageWriteWithoutFormat,
        ] {
            self.g.m.capability(cap);
        }
        let ts = self.scalar(class);
        // sampled 2 (storage), format Unknown
        let img = self
            .g
            .m
            .global(Op::TypeImage, None, &[ts, d, 0, arrayed, 0, 2, 0]);
        let arr = self.g.m.global(Op::TypeRuntimeArray, None, &[img]);
        let var = self.global(StorageClass::UniformConstant, arr);
        self.g
            .m
            .decorate(var, Decoration::DescriptorSet, &[SET_BINDLESS]);
        self.g.m.decorate(var, Decoration::Binding, &[BIND_STORAGE]);
        match signed {
            None => {
                self.g.m.name(var, &format!("images_dim{dim}"));
                self.res().images.insert(dim, (var, img));
            }
            Some(s) => {
                let n = if s { "iimages" } else { "uimages" };
                self.g.m.name(var, &format!("{n}_dim{dim}"));
                self.res().int_images.insert((dim, s), (var, img));
            }
        }
        (var, img)
    }

    /// The numeric class of the view registry `index` names (word 6 of its record,
    /// `bindless::STORAGE_CLASS_AT`, sampled and storage records alike): 0 float, 1 unsigned,
    /// 2 signed integer. Loaded only when `active` (else 0).
    fn storage_class(&mut self, index: u32, active: Option<u32>) -> R<u32> {
        let rec = self.record(index);
        let off = self.k64(24);
        let at = self.add64(rec, off);
        match active {
            Some(a) => self.guarded_load(at, a),
            None => Ok(self.bda_u32(at)),
        }
    }

    /// The classes a storage access branches on, with their record value.
    const STORAGE_CLASSES: [(u32, Class); 3] =
        [(0, Class::Float), (1, Class::Uint), (2, Class::Sint)];

    /// Write the four dwords `bits` to texel `coord` of the storage view at `index` through
    /// the alias of its numeric class: the dwords are the texel's bits in every class (an
    /// image instruction carries no type, the view's format interprets them).
    fn storage_write(&mut self, dim: u8, index: u32, coord: u32, bits: &[u32]) -> R<()> {
        let class = self.storage_class(index, None)?;
        let tb = self.g.t_bool();
        for (value, cls) in Self::STORAGE_CLASSES {
            let k = self.g.k(value);
            let is = self.g.op(Op::IEqual, tb, &[class, k]);
            self.guarded(Some(is), |t| {
                let chans: Vec<u32> = match cls {
                    Class::Float => bits.iter().map(|&b| t.g.as_f32(b)).collect(),
                    Class::Uint => bits.to_vec(),
                    Class::Sint => {
                        let ti = t.scalar(Class::Sint);
                        bits.iter()
                            .map(|&b| t.g.op(Op::Bitcast, ti, &[b]))
                            .collect()
                    }
                };
                let v4 = t.vec4(cls);
                let texel = t.g.op(Op::CompositeConstruct, v4, &chans);
                let (var, img) = t.storage_array_of(dim, cls);
                let image = t.image_element(var, img, index);
                t.g.op0(Op::ImageWrite, &[image, coord, texel]);
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Read texel `coord` of the storage view at `index` through the alias of its numeric
    /// class, as a float vector holding the texel's bits (an integer read is bit-cast).
    /// `active`: the lanes whose record may be read (None: all).
    fn storage_read(&mut self, dim: u8, index: u32, coord: u32, active: Option<u32>) -> R<u32> {
        let class = self.storage_class(index, active)?;
        let v4 = self.vec4(Class::Float);
        let tmp = if let Some(tmp) = self.res().tmp_storage {
            tmp
        } else {
            let ptr = self.g.t_ptr(StorageClass::Function, v4);
            let tmp = self.g.m.id();
            self.g.local(ptr, tmp, None);
            self.res().tmp_storage = Some(tmp);
            tmp
        };
        let zero = self.g.m.global(Op::ConstantNull, Some(v4), &[]);
        self.g.store(tmp, zero);
        let tb = self.g.t_bool();
        for (value, cls) in Self::STORAGE_CLASSES {
            let k = self.g.k(value);
            let is = self.g.op(Op::IEqual, tb, &[class, k]);
            let is = self.and(is, active);
            self.guarded(Some(is), |t| {
                let (var, img) = t.storage_array_of(dim, cls);
                let image = t.image_element(var, img, index);
                let tv = t.vec4(cls);
                let texel = t.g.op(Op::ImageRead, tv, &[image, coord]);
                let texel = if cls == Class::Float {
                    texel
                } else {
                    t.g.op(Op::Bitcast, v4, &[texel])
                };
                t.g.store(tmp, texel);
                Ok(())
            })?;
        }
        Ok(self.g.load(v4, tmp))
    }

    /// The table slot an image descriptor was loaded from and its kind (0 an SRV, 3 a UAV), when
    /// the program's used-resource rows or its shape say: `None` when they leave it open.
    /// `write` is whether the access writes the image.
    #[allow(clippy::type_complexity)]
    fn image_slot_kind(
        &mut self,
        rsrc: &[Src],
        write: bool,
    ) -> R<(Option<(u16, u32)>, Option<u8>)> {
        // the slot's kind: the used-resource row at the offset the descriptor was loaded from
        let first = match rsrc.first() {
            Some(Src::Val(v)) => Some(*v),
            _ => None,
        };
        let origin = first.and_then(|v| self.res().analysis.origin.get(&v).copied());
        let loaded = first.is_some_and(|v| self.res().analysis.loaded.contains(&v));
        if origin.is_none() && !loaded {
            return refuse("an image that is not loaded from a table slot at a constant offset");
        }
        // Only compute and mesh programs carry used-resource rows. A load in a vertex or pixel
        // program is taken as a read of an SRV (a typed texture fetch) [unverified: a UAV
        // load in a graphics stage would be read through the wrong binding].
        let kind = match origin {
            Some((sgpr, offset)) => self.io().descriptor_kind(sgpr, offset).or_else(|| {
                let graphics = matches!(self.io(), StageIo::Vertex(_) | StageIo::Pixel(_));
                (!write && graphics).then_some(0)
            }),
            // a slot the program indexes at run time: a read is an SRV's when no row of the
            // program is a UAV (the rows do not say which slot is which)
            None => {
                let graphics = matches!(self.io(), StageIo::Vertex(_) | StageIo::Pixel(_));
                // a graphics stage has no rows to say the slot is an SRV: with an image write in
                // the program it may be the UAV that is written, which a fetch would misread
                (!write
                    && !self.io().has_uav_rows()
                    && !(graphics && self.res().analysis.image_writes))
                    .then_some(0)
            }
        };
        Ok((origin, kind))
    }

    /// `image_load*` / `image_store*` on a table slot: an SRV is fetched (`OpImageFetch`) and a
    /// UAV read (`OpImageRead`) or written (`OpImageWrite`), by the registry index in the slot.
    fn image_ls(&mut self, c: &Ctx<Gen>, store: bool) -> R<Option<Vec<Opd<Gen>>>> {
        let i = &c.inst.instr;
        let name = i.name();
        let mip = name.ends_with("_mip");
        let base = if store { "image_store" } else { "image_load" };
        if name.strip_suffix("_mip").unwrap_or(name) != base {
            return Ok(None);
        }
        let m = i.img;
        // d16 loads pack the channels as half pairs; a d16 store and the status dword of tfe
        // and lwe are not translated
        let view = if store && m.dmask == 1 && !m.tfe && !m.lwe {
            self.counter_view(c)
        } else {
            None
        };
        let counter = view.is_some();
        if (m.d16 && store && !counter) || m.tfe || m.lwe {
            return refuse(&format!("{name} with d16, tfe or lwe"));
        }
        let dim = match m.dim {
            0 | 1 | 2 | 5 => m.dim,
            d => return refuse(&format!("{name} on dimension {d}")),
        };
        let (_, _, ncoord) = Self::image_dim(dim).expect("a dimension that was checked");
        if store && m.dmask != 0xf && !counter {
            return refuse(&format!("{name} with dmask {:#x}", m.dmask));
        }
        let ns = c.srcs.len();
        let need = if store { 3 } else { 2 };
        if ns != need || c.srcs[ns - 1].len() < 8 {
            return bad("an image load or store whose operands do not match its form");
        }
        let addr = &c.srcs[ns - 2];
        let ncomp = ncoord as usize + usize::from(mip);
        let words = if m.a16 { ncomp.div_ceil(2) } else { ncomp };
        if addr.len() != words {
            return refuse(&format!("{name} with an address of {} dwords", addr.len()));
        }
        let (origin, kind) = self.image_slot_kind(&c.inst.srcs[ns - 1], store)?;
        // A store of a mip on a slot of unknown kind would take the run-time store path, which
        // has no level: it would write mip 0. Only a *_mip read is chosen by the record's tag.
        if store && mip && kind.is_none() {
            let slot = match origin {
                Some((sgpr, offset)) => format!("table s{sgpr}+{offset:#x}"),
                None => "a dynamic or merged table slot".into(),
            };
            return refuse(&format!(
                "{name} on an image whose table slot no used-resource row names ({slot}): the level cannot be written through the run-time tag"
            ));
        }
        if let Some(kind) = kind {
            if (store && kind != 3) || !matches!(kind, 0 | 3) {
                return refuse(&format!("{name} on a resource of kind {kind}"));
            }
        }
        if counter && kind != Some(3) {
            return refuse(&format!("{name} of one channel on a slot no UAV row names"));
        }
        if kind == Some(3) && mip {
            return refuse(&format!("{name} on a UAV"));
        }
        // the coordinates (and the mip level)
        let tu = self.g.t_u32();
        let mut comps = Vec::new();
        for k in 0..ncomp {
            let w = self.bits_of(addr[if m.a16 { k / 2 } else { k }]);
            comps.push(if m.a16 {
                let sh = self.g.k(16 * (k as u32 % 2));
                let x = self.g.op(Op::ShiftRightLogical, tu, &[w, sh]);
                let mask = self.g.k(0xffff);
                self.g.op(Op::BitwiseAnd, tu, &[x, mask])
            } else {
                w
            });
        }
        let mut cs = comps[..ncoord as usize].to_vec();
        let zero = self.g.k(0);
        Self::pad_1d(dim, &mut cs, zero);
        let coord = if cs.len() == 1 {
            cs[0]
        } else {
            let tv = self
                .g
                .m
                .global(Op::TypeVector, None, &[tu, cs.len() as u32]);
            self.g.op(Op::CompositeConstruct, tv, &cs)
        };
        let index = self.bits_of(c.srcs[ns - 1][0]);
        self.non_uniform(index);
        let tf = self.g.t_f32();
        let v4 = self.vec4(Class::Float);
        // Unknown/merged slots use replay's explicit image tag, never the absence of a
        // used-resource row. Do not dereference an inactive lane's descriptor index.
        let runtime_kind = if kind.is_none() {
            let rec = self.record(index);
            Some(match c.active {
                Some(active) => self.guarded_load(rec, active)?,
                None => self.bda_u32(rec),
            })
        } else {
            None
        };
        if store && counter {
            // One channel into a view the program also takes atomics on: an `R32ui` view, so
            // the datum is the texel's bits. A 16-bit datum is converted by the view's numeric
            // type on the console: an integer one extends it, the same number either way only
            // below 0x8000; a swap may also run on a float view, where the half is widened to
            // a float of other bits (0 excepted).
            if c.srcs[0].len() != 1 {
                return bad("an image store whose data is not one dword");
            }
            let datum = match c.inst.srcs[0].first() {
                Some(&d) if m.d16 => match self.small_constant(d) {
                    Some(0) => Some(0),
                    Some(k) if view == Some(true) => Some(k),
                    Some(_) => {
                        return refuse(&format!(
                            "{name} of a 16-bit datum into a view a swap may take as floats"
                        ))
                    }
                    None => {
                        return refuse(&format!(
                            "{name} of a 16-bit datum not known to be below 0x8000"
                        ))
                    }
                },
                _ => None,
            };
            let x = match datum {
                Some(k) => self.g.k(k),
                None => self.bits_of(c.srcs[0][0]),
            };
            let tv = self.g.m.global(Op::TypeVector, None, &[tu, 4]);
            let texel = self.g.op(Op::CompositeConstruct, tv, &[x; 4]);
            self.guarded(c.active, |t| {
                let (var, img) = t.atomic_array(dim);
                let image = t.array_element(var, img, index);
                t.g.op0(Op::ImageWrite, &[image, coord, texel]);
                Ok(())
            })?;
            return Ok(Some(Vec::new()));
        }
        if store {
            if c.srcs[0].len() != 4 {
                return bad("an image store whose data is not four dwords");
            }
            let mut bits = Vec::new();
            for &d in &c.srcs[0] {
                bits.push(self.bits_of(d));
            }
            let active = if let Some(tag) = runtime_kind {
                let tb = self.g.t_bool();
                let three = self.g.k(3);
                let storage = self.g.op(Op::IEqual, tb, &[tag, three]);
                Some(self.and(storage, c.active))
            } else {
                c.active
            };
            self.guarded(active, |t| t.storage_write(dim, index, coord, &bits))?;
            return Ok(Some(Vec::new()));
        }
        let lod = if mip {
            comps[ncoord as usize]
        } else {
            self.g.k(0)
        };
        let res = if let Some(tag) = runtime_kind {
            let tmp = if let Some(tmp) = self.res().tmp_image {
                tmp
            } else {
                let ptr = self.g.t_ptr(StorageClass::Function, v4);
                let tmp = self.g.m.id();
                self.g.local(ptr, tmp, None);
                self.res().tmp_image = Some(tmp);
                tmp
            };
            let zero = self.g.m.global(Op::ConstantNull, Some(v4), &[]);
            self.g.store(tmp, zero);
            for (value, storage) in [(2, false), (3, true)] {
                let tb = self.g.t_bool();
                let value = self.g.k(value);
                let mut matches = self.g.op(Op::IEqual, tb, &[tag, value]);
                if storage && mip {
                    // a UAV's view holds one level: a *_mip read of it counts only at level 0
                    // [shortcut: any other level reads zero]
                    let tb = self.g.t_bool();
                    let zero = self.g.k(0);
                    let base = self.g.op(Op::IEqual, tb, &[lod, zero]);
                    matches = self.g.op(Op::LogicalAnd, tb, &[matches, base]);
                }
                let active = self.and(matches, c.active);
                self.guarded(Some(active), |t| {
                    let texel = t.image_read_at(dim, index, coord, storage, lod, None)?;
                    t.g.store(tmp, texel);
                    Ok(())
                })?;
            }
            self.g.load(v4, tmp)
        } else {
            self.image_read_at(dim, index, coord, kind == Some(3), lod, c.active)?
        };
        let mut vals = Vec::new();
        for ch in (0..4).filter(|ch| m.dmask >> ch & 1 != 0) {
            vals.push(self.g.op(Op::CompositeExtract, tf, &[res, ch]));
        }
        Ok(Some(self.image_results(c, vals, m.d16, "an image load")?))
    }

    /// Whether the descriptor an image store names is also the operand of an atomic of the
    /// program: its view then holds one 32-bit channel, `Some(true)` when every such atomic is
    /// an integer operation, which proves the console view an integer one (a swap or compare
    /// swap also runs on a float view).
    fn counter_view(&mut self, c: &Ctx<Gen>) -> Option<bool> {
        let Some(Src::Val(v)) = c.inst.srcs.last().and_then(|s| s.first()) else {
            return None;
        };
        let f = self.f;
        let origins = &self.res().analysis.origin;
        let origin = origins.get(v).copied()?;
        let integer = |n: &str| {
            n.strip_prefix("image_atomic_").is_some_and(|op| {
                [
                    "add", "sub", "smin", "umin", "smax", "umax", "and", "or", "xor", "inc", "dec",
                ]
                .contains(&op)
            })
        };
        let mut atomics = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| {
            let n = i.instr.name();
            let one = n == "image_atomic_cmpswap" && i.instr.img.dmask == 3
                || n != "image_atomic_cmpswap" && i.instr.img.dmask == 1;
            one && n.starts_with("image_atomic_")
                && !i.instr.img.d16
                && matches!(i.srcs.last().and_then(|s| s.first()),
                    Some(Src::Val(a)) if origins.get(a) == Some(&origin))
        });
        let first = atomics.next()?;
        Some(integer(first.instr.name()) && atomics.all(|i| integer(i.instr.name())))
    }

    /// The value of `s` when it is a vector move of a constant below 0x8000.
    fn small_constant(&self, s: Src) -> Option<u32> {
        let Src::Val(v) = s else { return None };
        let ValDef::Inst { block, index } = self.f.vals[v.0 as usize].def else {
            return None;
        };
        let i = &self.f.blocks[block].insts[index];
        match (i.instr.name(), i.srcs.first().and_then(|s| s.first())) {
            ("v_mov_b32", Some(&Src::Const(k))) if k < 0x8000 => Some(k),
            _ => None,
        }
    }

    /// Fetch through the sampled binding or read through the storage binding. Keep the
    /// descriptor load inside the selected branch: the other binding may have no image.
    /// `active`: the lanes whose view record a storage read may load (None: all).
    fn image_read_at(
        &mut self,
        dim: u8,
        index: u32,
        coord: u32,
        storage: bool,
        lod: u32,
        active: Option<u32>,
    ) -> R<u32> {
        if storage {
            return self.storage_read(dim, index, coord, active);
        }
        self.sampled_read(dim, index, coord, lod, active)
    }

    /// Fetch texel `coord` of level `lod` of the sampled view at `index`: from binding 0 and
    /// from its unsigned integer twin (binding 5), both of which hold an image there (the
    /// view in the one of its class, a hole in the other), keeping the one of the view's
    /// class (word 6 of its record). An integer view, such as the stencil plane of a
    /// depth-stencil texture, gives its integer bits, which a float type may not read. No
    /// branch: NVIDIA's compiler takes far longer on fetches under per-class branches. The
    /// texel is returned as four dwords of bits in a float vector.
    fn sampled_read(
        &mut self,
        dim: u8,
        index: u32,
        coord: u32,
        lod: u32,
        active: Option<u32>,
    ) -> R<u32> {
        let is_uint = self.sampled_is_uint(index, active);
        let v4 = self.vec4(Class::Float);
        let (var, img) = self.texture_array_of(dim, false);
        let image = self.image_element(var, img, index);
        // ImageOperands Lod
        let float = self.g.op(Op::ImageFetch, v4, &[image, coord, 2, lod]);
        let (var, img) = self.texture_array_of(dim, true);
        let image = self.image_element(var, img, index);
        let vu = self.vec4(Class::Uint);
        let uint = self.g.op(Op::ImageFetch, vu, &[image, coord, 2, lod]);
        let uint = self.g.op(Op::Bitcast, v4, &[uint]);
        Ok(self.select4(is_uint, uint, float))
    }

    /// Whether the sampled view at `index` is held in an unsigned integer format (its record's
    /// class, `bindless::STORAGE_CLASS_AT`, is 1). No branch: an inactive lane (`active`
    /// false) reads record 0, which the table always has, and its answer is not used.
    fn sampled_is_uint(&mut self, index: u32, active: Option<u32>) -> u32 {
        let index = match active {
            Some(a) => {
                let (tu, zero) = (self.g.t_u32(), self.g.k(0));
                self.g.op(Op::Select, tu, &[a, index, zero])
            }
            None => index,
        };
        let rec = self.record(index);
        let off = self.k64(24);
        let at = self.add64(rec, off);
        let class = self.bda_u32(at);
        let (tb, one) = (self.g.t_bool(), self.g.k(1));
        self.g.op(Op::IEqual, tb, &[class, one])
    }

    /// `yes` where `test` holds, else `no`: four-component values chosen by one condition
    /// (a vector condition, which every SPIR-V version takes).
    fn select4(&mut self, test: u32, yes: u32, no: u32) -> u32 {
        let tb = self.g.t_bool();
        let tb4 = self.g.m.global(Op::TypeVector, None, &[tb, 4]);
        let cond = self
            .g
            .op(Op::CompositeConstruct, tb4, &[test, test, test, test]);
        let v4 = self.vec4(Class::Float);
        self.g.op(Op::Select, v4, &[cond, yes, no])
    }

    fn image_load(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        self.image_ls(c, false)
    }

    fn image_store(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        self.image_ls(c, true)
    }

    /// The storage-image array of this dimension seen as `R32ui` images (set 0, binding 1,
    /// aliasing `storage_array`'s): atomics need a 32-bit integer format and sampled type.
    fn atomic_array(&mut self, dim: u8) -> (u32, u32) {
        if let Some(&t) = self.res().atomic_images.get(&dim) {
            return t;
        }
        let (d, arrayed, _) = Self::image_dim(dim).expect("a dimension that was checked");
        for cap in [
            Capability::RuntimeDescriptorArray,
            Capability::StorageImageArrayNonUniformIndexing,
            Capability::ShaderNonUniform,
        ] {
            self.g.m.capability(cap);
        }
        let tu = self.g.t_u32();
        // sampled 2 (storage), format R32ui (33)
        let img = self
            .g
            .m
            .global(Op::TypeImage, None, &[tu, d, 0, arrayed, 0, 2, 33]);
        let arr = self.g.m.global(Op::TypeRuntimeArray, None, &[img]);
        let var = self.global(StorageClass::UniformConstant, arr);
        self.g
            .m
            .decorate(var, Decoration::DescriptorSet, &[SET_BINDLESS]);
        self.g.m.decorate(var, Decoration::Binding, &[BIND_STORAGE]);
        self.g.m.name(var, &format!("atomic_images_dim{dim}"));
        self.res().atomic_images.insert(dim, (var, img));
        (var, img)
    }

    /// The storage views of binding 3 as `R64ui` images: 64-bit atomics take a 64-bit integer
    /// sampled type and format.
    fn atomic64_array(&mut self, dim: u8) -> (u32, u32) {
        if let Some(&t) = self.res().atomic64_images.get(&dim) {
            return t;
        }
        let (d, arrayed, _) = Self::image_dim(dim).expect("a dimension that was checked");
        for cap in [
            Capability::RuntimeDescriptorArray,
            Capability::StorageImageArrayNonUniformIndexing,
            Capability::ShaderNonUniform,
            Capability::Int64Atomics,
            Capability::Int64ImageEXT,
        ] {
            self.g.m.capability(cap);
        }
        self.g.m.extension("SPV_EXT_shader_image_int64");
        let t = self.t64();
        // sampled 2 (storage), format R64ui (40)
        let img = self
            .g
            .m
            .global(Op::TypeImage, None, &[t, d, 0, arrayed, 0, 2, 40]);
        let arr = self.g.m.global(Op::TypeRuntimeArray, None, &[img]);
        let var = self.global(StorageClass::UniformConstant, arr);
        self.g
            .m
            .decorate(var, Decoration::DescriptorSet, &[SET_BINDLESS]);
        self.g
            .m
            .decorate(var, Decoration::Binding, &[BIND_ATOMIC64]);
        self.g.m.name(var, &format!("atomic64_images_dim{dim}"));
        self.res().atomic64_images.insert(dim, (var, img));
        (var, img)
    }

    /// `image_atomic_*` of the unsigned and bitwise operations on a UAV: an atomic on the
    /// texel pointer of the `R32ui` image the registry index in the slot names, its old value
    /// returned with glc. The signed, wrapping and float forms are left to the table.
    fn image_atomic(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        let i = &c.inst.instr;
        let name = i.name();
        let op = match name.strip_prefix("image_atomic_") {
            Some("swap") => Op::AtomicExchange,
            Some("cmpswap") => Op::AtomicCompareExchange,
            Some("add") => Op::AtomicIAdd,
            Some("sub") => Op::AtomicISub,
            Some("umin") => Op::AtomicUMin,
            Some("umax") => Op::AtomicUMax,
            Some("and") => Op::AtomicAnd,
            Some("or") => Op::AtomicOr,
            Some("xor") => Op::AtomicXor,
            _ => return Ok(None),
        };
        let cmp = op == Op::AtomicCompareExchange;
        let m = i.img;
        if m.d16 || m.tfe || m.lwe {
            return refuse(&format!("{name} with d16, tfe or lwe"));
        }
        let ndata = 1 + usize::from(cmp);
        // a dmask of twice the data dwords is a 64-bit atomic (an `R64ui` view of the
        // `R32G32` image, binding 3)
        let wide = u32::from(m.dmask) == (1 << (2 * ndata)) - 1;
        if wide && !self.host.image_int64 {
            return refuse(&format!("a 64-bit {name}"));
        }
        if !wide && u32::from(m.dmask) != (1 << ndata) - 1 {
            return refuse(&format!("{name} with dmask {:#x}", m.dmask));
        }
        let dim = match m.dim {
            0 | 1 | 2 | 5 => m.dim,
            d => return refuse(&format!("{name} on dimension {d}")),
        };
        let (_, _, ncoord) = Self::image_dim(dim).expect("a dimension that was checked");
        if c.srcs.len() != 3 || c.srcs[2].len() < 8 || c.srcs[0].len() != ndata << u32::from(wide) {
            return bad("an image atomic whose operands do not match its form");
        }
        if c.inst.dsts.len() > 1 + usize::from(wide) {
            return bad("an image atomic with more than one result");
        }
        let addr = &c.srcs[1];
        let words = if m.a16 {
            (ncoord as usize).div_ceil(2)
        } else {
            ncoord as usize
        };
        if addr.len() != words {
            return refuse(&format!("{name} with an address of {} dwords", addr.len()));
        }
        // the slot: a UAV, as only a UAV takes an atomic; a used-resource row that says
        // otherwise is refused
        let first = match c.inst.srcs[2].first() {
            Some(Src::Val(v)) => Some(*v),
            _ => None,
        };
        let origin = first.and_then(|v| self.res().analysis.origin.get(&v).copied());
        let loaded = first.is_some_and(|v| self.res().analysis.loaded.contains(&v));
        if origin.is_none() && !loaded {
            return refuse("an image that is not loaded from a table slot at a constant offset");
        }
        if let Some(kind) = origin.and_then(|(sgpr, off)| self.io().descriptor_kind(sgpr, off)) {
            if kind != 3 {
                return refuse(&format!("{name} on a resource of kind {kind}"));
            }
        }
        let tu = self.g.t_u32();
        let mut comps = Vec::new();
        for k in 0..ncoord as usize {
            let w = self.bits_of(addr[if m.a16 { k / 2 } else { k }]);
            comps.push(if m.a16 {
                let sh = self.g.k(16 * (k as u32 % 2));
                let x = self.g.op(Op::ShiftRightLogical, tu, &[w, sh]);
                let mask = self.g.k(0xffff);
                self.g.op(Op::BitwiseAnd, tu, &[x, mask])
            } else {
                w
            });
        }
        let zero = self.g.k(0);
        Self::pad_1d(dim, &mut comps, zero);
        let coord = if comps.len() == 1 {
            comps[0]
        } else {
            let tv = self
                .g
                .m
                .global(Op::TypeVector, None, &[tu, comps.len() as u32]);
            self.g.op(Op::CompositeConstruct, tv, &comps)
        };
        let data: Vec<u32> = c.srcs[0].iter().map(|&d| self.bits_of(d)).collect();
        let index = self.bits_of(c.srcs[2][0]);
        self.non_uniform(index);
        let (var, img) = if wide {
            self.atomic64_array(dim)
        } else {
            self.atomic_array(dim)
        };
        self.mark_sampled(index);
        let pimg = self.g.t_ptr(StorageClass::UniformConstant, img);
        let pimg = self.g.op(Op::AccessChain, pimg, &[var, index]);
        self.non_uniform(pimg);
        // the element type of the texel pointer, and the data as such values
        let te = if wide { self.t64() } else { tu };
        let data: Vec<u32> = if wide {
            let tv2 = self.g.m.global(Op::TypeVector, None, &[tu, 2]);
            data.chunks(2)
                .map(|p| {
                    let pair = self.g.op(Op::CompositeConstruct, tv2, &[p[0], p[1]]);
                    self.g.op(Op::Bitcast, te, &[pair])
                })
                .collect()
        } else {
            data
        };
        let ret = !c.inst.dsts.is_empty();
        let tmp = if ret { Some(self.tmp_var()) } else { None };
        let tmp_hi = if ret && wide {
            Some(self.tmp_hi_var())
        } else {
            None
        };
        if let Some(tmp) = tmp {
            let zero = self.g.k(0);
            self.g.store(tmp, zero);
        }
        if let Some(tmp) = tmp_hi {
            let zero = self.g.k(0);
            self.g.store(tmp, zero);
        }
        self.guarded(c.active, |t| {
            let pt = t.g.t_ptr(StorageClass::Image, te);
            let sample = t.g.k(0);
            let texel = t.g.op(Op::ImageTexelPointer, pt, &[pimg, coord, sample]);
            t.non_uniform(texel);
            // scope Device, relaxed
            let (scope, sem) = (t.g.k(1), t.g.k(0));
            let old = if cmp {
                // the data is {new value, compared value}
                t.g.op(op, te, &[texel, scope, sem, sem, data[0], data[1]])
            } else {
                t.g.op(op, te, &[texel, scope, sem, data[0]])
            };
            if wide {
                let tv2 = t.g.m.global(Op::TypeVector, None, &[tu, 2]);
                let pair = t.g.op(Op::Bitcast, tv2, &[old]);
                let lo = t.g.op(Op::CompositeExtract, tu, &[pair, 0]);
                let hi = t.g.op(Op::CompositeExtract, tu, &[pair, 1]);
                if let (Some(a), Some(b)) = (tmp, tmp_hi) {
                    t.g.store(a, lo);
                    t.g.store(b, hi);
                }
            } else if let Some(tmp) = tmp {
                t.g.store(tmp, old);
            }
            Ok(())
        })?;
        let Some(tmp) = tmp else {
            return Ok(Some(Vec::new()));
        };
        let lo = self.g.load(tu, tmp);
        let mut out = vec![self.lane_result(c, 0, lo)];
        if let (Some(hi), true) = (tmp_hi, c.inst.dsts.len() > 1) {
            let hi = self.g.load(tu, hi);
            out.push(self.lane_result(c, 1, hi));
        }
        Ok(Some(out))
    }

    // -----------------------------------------------------------------------------------
    // Workgroup memory (chunk 10c)

    /// One backing array keeps ordinary dword accesses and qword atomics on the same bytes.
    /// Use qwords only in programs that need them; no pointer cast or second LDS allocation.
    fn wide_lds(&self) -> bool {
        self.f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| Self::ds_atomic_op(i.instr.name()).is_some())
    }

    fn ds_atomic_op(name: &str) -> Option<&str> {
        let rest = name.strip_prefix("ds_")?;
        let rest = rest
            .strip_suffix("_u64")
            .or_else(|| rest.strip_suffix("_i64"))
            .or_else(|| rest.strip_suffix("_b64"))?;
        let op = rest.strip_suffix("_rtn").unwrap_or(rest);
        matches!(
            op,
            "add"
                | "sub"
                | "rsub"
                | "inc"
                | "dec"
                | "min"
                | "max"
                | "and"
                | "or"
                | "xor"
                | "mskor"
                | "cmpst"
                | "wrxchg"
        )
        .then_some(op)
    }

    /// Prove the low three address bits, without assuming an arbitrary VGPR is aligned.
    /// Copies, shifts, masks and additions cover the usual byte address computations.
    fn lds_low_bits(&self, s: Src, use_inst: &Inst, depth: u32) -> Option<u32> {
        if let Src::Const(k) = s {
            return Some(k & 7);
        }
        if depth >= 24 {
            return None;
        }
        let Src::Val(v) = s else {
            return None;
        };
        let ValDef::Inst { block, index } = self.f.vals[v.0 as usize].def else {
            return None;
        };
        let i = &self.f.blocks[block].insts[index];
        if i.instr.dpp.is_some() || i.instr.sdwa.is_some() || i.instr.mods != Default::default() {
            return None;
        }
        let exec = |i: &Inst| {
            i.imps
                .iter()
                .filter(|(r, _)| matches!(r, Reg::ExecLo | Reg::ExecHi))
                .copied()
                .collect::<Vec<_>>()
        };
        if self.s.guards[block][index] != Guard::Proved && exec(i) != exec(use_inst) {
            return None;
        }
        let a = *i.srcs.first()?.first()?;
        let low = |s| self.lds_low_bits(s, i, depth + 1);
        match i.instr.name() {
            "v_mov_b32" => low(a),
            "v_lshlrev_b32" => {
                let Src::Const(shift) = a else {
                    return None;
                };
                let shift = shift & 31;
                if shift >= 3 {
                    Some(0)
                } else {
                    Some((low(i.srcs[1][0])? << shift) & 7)
                }
            }
            "v_and_b32" if a == Src::Const(0xffff_fff8) => Some(0),
            "v_add_nc_u32" => Some(low(a)?.wrapping_add(low(i.srcs[1][0])?) & 7),
            "v_sub_nc_u32" => Some(low(a)?.wrapping_sub(low(i.srcs[1][0])?) & 7),
            _ => None,
        }
    }

    /// Atomic read-modify-write for operations without a native SPIR-V instruction.
    /// Retry from the value returned by compare/exchange, so concurrent updates are kept.
    fn lds_update(&mut self, ptr: u32, update: impl FnOnce(&mut Self, u32) -> u32) -> u32 {
        let ty = if self.wide_lds() {
            self.t64()
        } else {
            self.g.t_u32()
        };
        let pf = self.g.t_ptr(StorageClass::Function, ty);
        let expected = self.g.m.id();
        self.g.local(pf, expected, None);
        let (scope, sem) = (self.g.k(2), self.g.k(0)); // Workgroup, relaxed
        let initial = self.g.op(Op::AtomicLoad, ty, &[ptr, scope, sem]);
        self.g.store(expected, initial);
        let (header, body, cont, merge) =
            (self.g.m.id(), self.g.m.id(), self.g.m.id(), self.g.m.id());
        self.g.branch(header);
        self.g.label(header);
        self.g.op0(Op::LoopMerge, &[merge, cont, 0]);
        self.g.branch(body);
        self.g.label(body);
        let old = self.g.load(ty, expected);
        let new = update(self, old);
        let got = self.g.op(
            Op::AtomicCompareExchange,
            ty,
            &[ptr, scope, sem, sem, new, old],
        );
        self.g.store(expected, got);
        let tb = self.g.t_bool();
        let done = self.g.op(Op::IEqual, tb, &[got, old]);
        self.g.term(Op::BranchConditional, &[done, merge, cont]);
        self.g.label(cont);
        self.g.branch(header);
        self.g.label(merge);
        got
    }

    fn lds_dword_ptr(&mut self, var: u32, idx: u32) -> (u32, u32) {
        let (tu, ty) = (self.g.t_u32(), self.t64());
        let one = self.g.k(1);
        let word = self.g.op(Op::ShiftRightLogical, tu, &[idx, one]);
        let half = self.g.op(Op::BitwiseAnd, tu, &[idx, one]);
        let five = self.g.k(5);
        let shift = self.g.op(Op::ShiftLeftLogical, tu, &[half, five]);
        let pt = self.g.t_ptr(StorageClass::Workgroup, ty);
        (self.g.op(Op::AccessChain, pt, &[var, word]), shift)
    }

    fn lds_load_dword(&mut self, var: u32, idx: u32) -> u32 {
        let tu = self.g.t_u32();
        if !self.wide_lds() {
            let pt = self.g.t_ptr(StorageClass::Workgroup, tu);
            let ptr = self.g.op(Op::AccessChain, pt, &[var, idx]);
            return self.g.load(tu, ptr);
        }
        let (ptr, shift) = self.lds_dword_ptr(var, idx);
        let ty = self.t64();
        let (scope, sem) = (self.g.k(2), self.g.k(0));
        let value = self.g.op(Op::AtomicLoad, ty, &[ptr, scope, sem]);
        let value = self.g.op(Op::ShiftRightLogical, ty, &[value, shift]);
        self.g.op(Op::UConvert, tu, &[value])
    }

    fn lds_store_dword(&mut self, var: u32, idx: u32, value: u32) {
        let tu = self.g.t_u32();
        if !self.wide_lds() {
            let pt = self.g.t_ptr(StorageClass::Workgroup, tu);
            let ptr = self.g.op(Op::AccessChain, pt, &[var, idx]);
            self.g.store(ptr, value);
            return;
        }
        let (ptr, shift) = self.lds_dword_ptr(var, idx);
        let ty = self.t64();
        let mask = self.k64(0xffff_ffff);
        let mask = self.g.op(Op::ShiftLeftLogical, ty, &[mask, shift]);
        let keep = self.g.op(Op::Not, ty, &[mask]);
        let value = self.zext(value);
        let value = self.g.op(Op::ShiftLeftLogical, ty, &[value, shift]);
        self.lds_update(ptr, |t, old| {
            let old = t.g.op(Op::BitwiseAnd, ty, &[old, keep]);
            t.g.op(Op::BitwiseOr, ty, &[old, value])
        });
    }

    // RDNA2 DS integer dword operations with a native SPIR-V atomic. The _rtn
    // forms return the value before the update; both forms only affect EXEC lanes.
    fn ds_atomic32_op(name: &str) -> Option<Op> {
        let rest = name.strip_prefix("ds_")?;
        let signed = rest.ends_with("_i32");
        let rest = rest
            .strip_suffix("_u32")
            .or_else(|| rest.strip_suffix("_i32"))
            .or_else(|| rest.strip_suffix("_b32"))?;
        match rest.strip_suffix("_rtn").unwrap_or(rest) {
            "add" => Some(Op::AtomicIAdd),
            "sub" => Some(Op::AtomicISub),
            "min" if signed => Some(Op::AtomicSMin),
            "max" if signed => Some(Op::AtomicSMax),
            "min" => Some(Op::AtomicUMin),
            "max" => Some(Op::AtomicUMax),
            "and" => Some(Op::AtomicAnd),
            "or" => Some(Op::AtomicOr),
            "xor" => Some(Op::AtomicXor),
            "wrxchg" => Some(Op::AtomicExchange),
            _ => None,
        }
    }

    /// The 32-bit integer operations without one SPIR-V atomic, as a compare/exchange loop.
    /// Only the paired form runs them.
    fn ds_atomic32_loop_op(name: &str) -> Option<LdsLoop> {
        let rest = name.strip_prefix("ds_")?;
        let rest = rest
            .strip_suffix("_u32")
            .or_else(|| rest.strip_suffix("_b32"))?;
        match rest.strip_suffix("_rtn").unwrap_or(rest) {
            "cmpst" => Some(LdsLoop::CmpSwap),
            "mskor" => Some(LdsLoop::MaskOr),
            "rsub" => Some(LdsLoop::RSub),
            "inc" => Some(LdsLoop::Inc),
            "dec" => Some(LdsLoop::Dec),
            _ => None,
        }
    }

    /// The word a `LdsLoop` stores over `old`; `data` are the DATA0 and DATA1 operands
    /// (`ds_cmpst`: the comparand, then the new value).
    fn lds_loop_value(&mut self, op: LdsLoop, old: u32, data: [u32; 2]) -> u32 {
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let [a, b] = data;
        match op {
            LdsLoop::CmpSwap => {
                let same = self.g.op(Op::IEqual, tb, &[old, a]);
                self.g.select(same, b, old)
            }
            LdsLoop::MaskOr => {
                let keep = self.g.op(Op::Not, tu, &[a]);
                let kept = self.g.op(Op::BitwiseAnd, tu, &[old, keep]);
                self.g.op(Op::BitwiseOr, tu, &[kept, b])
            }
            LdsLoop::RSub => self.g.op(Op::ISub, tu, &[a, old]),
            LdsLoop::Inc => {
                let (zero, one) = (self.g.k(0), self.g.k(1));
                let wrap = self.g.op(Op::UGreaterThanEqual, tb, &[old, a]);
                let next = self.g.op(Op::IAdd, tu, &[old, one]);
                self.g.select(wrap, zero, next)
            }
            LdsLoop::Dec => {
                let (zero, one) = (self.g.k(0), self.g.k(1));
                let empty = self.g.op(Op::IEqual, tb, &[old, zero]);
                let over = self.g.op(Op::UGreaterThan, tb, &[old, a]);
                let wrap = self.g.op(Op::LogicalOr, tb, &[empty, over]);
                let next = self.g.op(Op::ISub, tu, &[old, one]);
                self.g.select(wrap, a, next)
            }
        }
    }

    fn ds_atomic32(&mut self, c: &Ctx<Gen>, atomic: LdsAtomic) -> R<Vec<Opd<Gen>>> {
        let i = &c.inst.instr;
        if i.mem.gds {
            return refuse(&format!("{} on GDS", i.name()));
        }
        let operands = match atomic {
            LdsAtomic::Loop(LdsLoop::CmpSwap | LdsLoop::MaskOr) => 3,
            _ => 2,
        };
        if c.srcs.len() != operands || c.srcs.iter().any(|s| s.len() != 1) || c.inst.dsts.len() > 1
        {
            return bad("a 32-bit DS atomic with the wrong operand width");
        }
        let (var, n) = self.lds()?;
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let addr = self.bits_of(c.srcs[0][0]);
        let data = self.bits_of(c.srcs[1][0]);
        let second = match c.srcs.get(2) {
            Some(src) => self.bits_of(src[0]),
            None => data,
        };
        // DS uses a byte address plus the complete 16-bit offset, wrapping at u32.
        let offset = self.g.k(i.mem.offset as u32 & 0xffff);
        let byte = self.g.op(Op::IAdd, tu, &[addr, offset]);
        let two = self.g.k(2);
        let idx = self.g.op(Op::ShiftRightLogical, tu, &[byte, two]);
        let len = self.g.k(n);
        let valid = self.g.op(Op::ULessThan, tb, &[idx, len]);
        let ok = self.and(valid, c.active);
        let tmp = self.tmp_var();
        let zero = self.g.k(0);
        self.g.store(tmp, zero);
        self.guarded(Some(ok), |t| {
            let old = if t.wide_lds() {
                // A qword-backed LDS cannot alias a u32 pointer. Update only this
                // half with the same CAS loop as dword writes, preserving its neighbour.
                let (ptr, shift) = t.lds_dword_ptr(var, idx);
                let ty = t.t64();
                let mask = t.k64(0xffff_ffff);
                let mask = t.g.op(Op::ShiftLeftLogical, ty, &[mask, shift]);
                let keep = t.g.op(Op::Not, ty, &[mask]);
                let old = t.lds_update(ptr, |t, pair| {
                    let old = t.g.op(Op::ShiftRightLogical, ty, &[pair, shift]);
                    let old = t.g.op(Op::UConvert, tu, &[old]);
                    let new = match atomic {
                        LdsAtomic::Loop(op) => t.lds_loop_value(op, old, [data, second]),
                        LdsAtomic::Native(op) => match op {
                            Op::AtomicIAdd => t.g.op(Op::IAdd, tu, &[old, data]),
                            Op::AtomicISub => t.g.op(Op::ISub, tu, &[old, data]),
                            Op::AtomicAnd => t.g.op(Op::BitwiseAnd, tu, &[old, data]),
                            Op::AtomicOr => t.g.op(Op::BitwiseOr, tu, &[old, data]),
                            Op::AtomicXor => t.g.op(Op::BitwiseXor, tu, &[old, data]),
                            Op::AtomicExchange => data,
                            _ => {
                                let (a, b, cmp) = match op {
                                    Op::AtomicSMin | Op::AtomicSMax => {
                                        let ti = t.g.m.global(Op::TypeInt, None, &[32, 1]);
                                        (
                                            t.g.op(Op::Bitcast, ti, &[old]),
                                            t.g.op(Op::Bitcast, ti, &[data]),
                                            Op::SLessThan,
                                        )
                                    }
                                    _ => (old, data, Op::ULessThan),
                                };
                                let less = t.g.op(cmp, tb, &[a, b]);
                                let (a, b) = if matches!(op, Op::AtomicSMax | Op::AtomicUMax) {
                                    (data, old)
                                } else {
                                    (old, data)
                                };
                                t.g.select(less, a, b)
                            }
                        },
                    };
                    let new = t.zext(new);
                    let new = t.g.op(Op::ShiftLeftLogical, ty, &[new, shift]);
                    let pair = t.g.op(Op::BitwiseAnd, ty, &[pair, keep]);
                    t.g.op(Op::BitwiseOr, ty, &[pair, new])
                });
                let old = t.g.op(Op::ShiftRightLogical, ty, &[old, shift]);
                t.g.op(Op::UConvert, tu, &[old])
            } else {
                let pt = t.g.t_ptr(StorageClass::Workgroup, tu);
                let ptr = t.g.op(Op::AccessChain, pt, &[var, idx]);
                match atomic {
                    LdsAtomic::Native(op) => {
                        let (scope, sem) = (t.g.k(2), t.g.k(0)); // Workgroup, relaxed
                        t.g.op(op, tu, &[ptr, scope, sem, data])
                    }
                    LdsAtomic::Loop(op) => {
                        t.lds_update(ptr, |t, old| t.lds_loop_value(op, old, [data, second]))
                    }
                }
            };
            t.g.store(tmp, old);
            Ok(())
        })?;
        if c.inst.dsts.is_empty() {
            Ok(Vec::new())
        } else {
            let old = self.g.load(tu, tmp);
            Ok(vec![self.lane_result(c, 0, old)])
        }
    }

    fn ds_atomic(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        let i = &c.inst.instr;
        let name = i.name();
        if let Some(op) = Self::ds_atomic32_op(name) {
            return self.ds_atomic32(c, LdsAtomic::Native(op)).map(Some);
        }
        if self.s.paired {
            if let Some(op) = Self::ds_atomic32_loop_op(name) {
                return self.ds_atomic32(c, LdsAtomic::Loop(op)).map(Some);
            }
        }
        let Some(op) = Self::ds_atomic_op(name) else {
            if name.starts_with("ds_") && (name.contains("_src2_") || name.contains("condxchg")) {
                return refuse(&format!(
                    "{name}: source2/conditional-exchange LDS semantics are not implemented"
                ));
            }
            return Ok(None);
        };
        if i.mem.gds {
            return refuse(&format!("{name} on GDS"));
        }
        if !self.host.shared_int64 {
            return refuse(&format!("{name} requires shaderSharedInt64Atomics"));
        }
        let offset = i.mem.offset as u32 & 0xffff;
        if self
            .lds_low_bits(c.inst.srcs[0][0], c.inst, 0)
            .is_none_or(|bits| (bits + offset) & 7 != 0)
        {
            return refuse(&format!(
                "{name}: cannot prove an 8-byte-aligned LDS address"
            ));
        }
        let (var, _) = self.lds()?;
        let complete_qwords = match self.io() {
            StageIo::Compute(c) => c.lds_bytes / 8,
            StageIo::Mesh(m) => m.lds_bytes / 8,
            _ => unreachable!("lds checked the stage"),
        };
        let (tu, ty, tb) = (self.g.t_u32(), self.t64(), self.g.t_bool());
        self.g.m.capability(Capability::Int64Atomics);
        let tv = self.g.m.global(Op::TypeVector, None, &[tu, 2]);
        let mut data = Vec::new();
        for src in c.srcs.iter().skip(1) {
            if src.len() != 2 {
                return bad("a 64-bit DS atomic with incomplete data");
            }
            let (lo, hi) = (self.bits_of(src[0]), self.bits_of(src[1]));
            let pair = self.g.op(Op::CompositeConstruct, tv, &[lo, hi]);
            data.push(self.g.op(Op::Bitcast, ty, &[pair]));
        }
        if data.len()
            != if matches!(op, "cmpst" | "mskor") {
                2
            } else {
                1
            }
        {
            return bad("a 64-bit DS atomic with the wrong data count");
        }
        let addr = self.bits_of(c.srcs[0][0]);
        let off = self.g.k(offset);
        let byte = self.g.op(Op::IAdd, tu, &[addr, off]);
        let three = self.g.k(3);
        let idx = self.g.op(Op::ShiftRightLogical, tu, &[byte, three]);
        let len = self.g.k(complete_qwords); // no atomic on a partial final qword
        let valid = self.g.op(Op::ULessThan, tb, &[idx, len]);
        let ok = self.and(valid, c.active);
        let (lo_tmp, hi_tmp) = (self.tmp_var(), self.tmp_hi_var());
        let zero = self.g.k(0);
        self.g.store(lo_tmp, zero);
        self.g.store(hi_tmp, zero);
        self.guarded(Some(ok), |t| {
            let pt = t.g.t_ptr(StorageClass::Workgroup, ty);
            let ptr = t.g.op(Op::AccessChain, pt, &[var, idx]);
            let (scope, sem) = (t.g.k(2), t.g.k(0));
            let native = match op {
                "add" => Some(Op::AtomicIAdd),
                "sub" => Some(Op::AtomicISub),
                "min" if name.ends_with("i64") => Some(Op::AtomicSMin),
                "max" if name.ends_with("i64") => Some(Op::AtomicSMax),
                "min" => Some(Op::AtomicUMin),
                "max" => Some(Op::AtomicUMax),
                "and" => Some(Op::AtomicAnd),
                "or" => Some(Op::AtomicOr),
                "xor" => Some(Op::AtomicXor),
                "wrxchg" => Some(Op::AtomicExchange),
                _ => None,
            };
            let old = if let Some(native) = native {
                t.g.op(native, ty, &[ptr, scope, sem, data[0]])
            } else if op == "cmpst" {
                // DS DATA0 is the comparison; DATA1 is the replacement (unlike MIMG).
                t.g.op(
                    Op::AtomicCompareExchange,
                    ty,
                    &[ptr, scope, sem, sem, data[1], data[0]],
                )
            } else {
                t.lds_update(ptr, |t, old| {
                    let (zero, one) = (t.k64(0), t.k64(1));
                    match op {
                        "rsub" => t.g.op(Op::ISub, ty, &[data[0], old]),
                        "inc" => {
                            let wrap = t.g.op(Op::UGreaterThanEqual, tb, &[old, data[0]]);
                            let inc = t.g.op(Op::IAdd, ty, &[old, one]);
                            t.g.op(Op::Select, ty, &[wrap, zero, inc])
                        }
                        "dec" => {
                            let empty = t.g.op(Op::IEqual, tb, &[old, zero]);
                            let over = t.g.op(Op::UGreaterThan, tb, &[old, data[0]]);
                            let wrap = t.g.op(Op::LogicalOr, tb, &[empty, over]);
                            let dec = t.g.op(Op::ISub, ty, &[old, one]);
                            t.g.op(Op::Select, ty, &[wrap, data[0], dec])
                        }
                        "mskor" => {
                            let keep = t.g.op(Op::Not, ty, &[data[0]]);
                            let masked = t.g.op(Op::BitwiseAnd, ty, &[old, keep]);
                            t.g.op(Op::BitwiseOr, ty, &[masked, data[1]])
                        }
                        _ => unreachable!(),
                    }
                })
            };
            let pair = t.g.op(Op::Bitcast, tv, &[old]);
            let lo = t.g.op(Op::CompositeExtract, tu, &[pair, 0]);
            let hi = t.g.op(Op::CompositeExtract, tu, &[pair, 1]);
            t.g.store(lo_tmp, lo);
            t.g.store(hi_tmp, hi);
            Ok(())
        })?;
        if c.inst.dsts.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if c.inst.dsts.len() != 2 {
            return bad("a 64-bit DS atomic with the wrong result width");
        }
        let lo = self.g.load(tu, lo_tmp);
        let hi = self.g.load(tu, hi_tmp);
        Ok(Some(vec![
            self.lane_result(c, 0, lo),
            self.lane_result(c, 1, hi),
        ]))
    }

    /// The workgroup memory, addressed in dwords, backed by u64 when atomics need it.
    fn lds(&mut self) -> R<(u32, u32)> {
        let bytes = match self.io() {
            StageIo::Compute(c) => c.lds_bytes,
            StageIo::Mesh(m) => m.lds_bytes,
            _ => return refuse("workgroup memory outside a compute or mesh program"),
        };
        let n = bytes.div_ceil(4);
        if n == 0 {
            return refuse("an LDS access in a program with no LDS");
        }
        if let Some(v) = self.res().lds {
            return Ok((v, n));
        }
        let wide = self.wide_lds();
        if wide && !self.host.shared_int64 {
            return refuse("64-bit LDS storage requires shaderSharedInt64Atomics");
        }
        let ty = if wide {
            self.g.m.capability(Capability::Int64Atomics);
            self.t64()
        } else {
            self.g.t_u32()
        };
        let len = self.g.k(if wide { n.div_ceil(2) } else { n });
        let arr = self.g.m.fresh_array(ty, len);
        let var = self.global(StorageClass::Workgroup, arr);
        self.g.m.name(var, "lds");
        self.res().lds = Some(var);
        Ok((var, n))
    }

    /// Even a read of a disjoint byte must be atomic at the backing-word width:
    /// neighbouring byte stores use CAS on that same SPIR-V memory location.
    fn lds_load_subword_dword(&mut self, var: u32, idx: u32) -> u32 {
        if self.wide_lds() {
            return self.lds_load_dword(var, idx);
        }
        let tu = self.g.t_u32();
        let pt = self.g.t_ptr(StorageClass::Workgroup, tu);
        let ptr = self.g.op(Op::AccessChain, pt, &[var, idx]);
        let (scope, sem) = (self.g.k(2), self.g.k(0));
        self.g.op(Op::AtomicLoad, tu, &[ptr, scope, sem])
    }

    /// Merge one sub-dword field in the same allocation used by ordinary LDS
    /// accesses and atomics. CAS retries preserve concurrent disjoint bytes/halves.
    fn lds_store_bits(&mut self, var: u32, idx: u32, shift: u32, mask: u32, value: u32) {
        let tu = self.g.t_u32();
        let wide = self.wide_lds();
        let (ptr, shift, ty, mask, value) = if wide {
            let (ptr, half) = self.lds_dword_ptr(var, idx);
            let shift = self.g.op(Op::IAdd, tu, &[shift, half]);
            (ptr, shift, self.t64(), self.zext(mask), self.zext(value))
        } else {
            let pt = self.g.t_ptr(StorageClass::Workgroup, tu);
            (
                self.g.op(Op::AccessChain, pt, &[var, idx]),
                shift,
                tu,
                mask,
                value,
            )
        };
        let value = self.g.op(Op::BitwiseAnd, ty, &[value, mask]);
        let value = self.g.op(Op::ShiftLeftLogical, ty, &[value, shift]);
        let mask = self.g.op(Op::ShiftLeftLogical, ty, &[mask, shift]);
        let keep = self.g.op(Op::Not, ty, &[mask]);
        self.lds_update(ptr, |t, old| {
            let old = t.g.op(Op::BitwiseAnd, ty, &[old, keep]);
            t.g.op(Op::BitwiseOr, ty, &[old, value])
        });
    }

    /// DS alignment depends on SH_MEM_CONFIG, whose console value is not established.
    /// Refuse known misaligned addresses rather than choosing an alignment mode.
    /// RDNA2 ISA 10.4.3 defines byte addressing; LLVM D100008 documents the mode
    /// dependency and uses 16-byte alignment for b96/b128 in aligned mode.
    fn lds_read_write_alignment(&self, c: &Ctx<Gen>, offset: u32, alignment: u32) -> R<()> {
        if let Some(addr) = self.constant_vgpr(c.inst.srcs[0][0], c.inst, 0) {
            let byte = addr.wrapping_add(offset);
            if byte & (alignment - 1) != 0 {
                return refuse(&format!(
                    "{}: unaligned constant LDS address {byte:#x} ({alignment}-byte alignment); console SH_MEM_CONFIG alignment mode is unknown",
                    c.inst.instr.name()
                ));
            }
        }
        Ok(())
    }

    /// RDNA2 ISA, LDS/GDS instructions: byte/short reads extend to a dword;
    /// D16 reads replace only the selected VGPR half, and D16_HI stores take
    /// DATA[23:16] or DATA[31:16]. Keep the full byte address, even across dwords.
    fn ds_subword(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        let i = &c.inst.instr;
        let name = i.name();
        let (base, d16, hi) = if let Some(base) = name.strip_suffix("_d16_hi") {
            (base, true, true)
        } else if let Some(base) = name.strip_suffix("_d16") {
            (base, true, false)
        } else {
            (name, false, false)
        };
        let (read, bits, signed) = match base {
            "ds_write_b8" => (false, 8, false),
            "ds_write_b16" => (false, 16, false),
            "ds_read_u8" => (true, 8, false),
            "ds_read_i8" => (true, 8, true),
            "ds_read_u16" => (true, 16, false),
            "ds_read_i16" => (true, 16, true),
            _ => return Ok(None),
        };
        if i.mem.gds {
            return refuse(&format!("{name} on GDS"));
        }
        self.lds_read_write_alignment(c, i.mem.offset as u32 & 0xffff, bits / 8)?;
        let (var, _) = self.lds()?;
        let bytes = match self.io() {
            StageIo::Compute(c) => c.lds_bytes,
            StageIo::Mesh(m) => m.lds_bytes,
            _ => unreachable!(),
        };
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let addr = self.bits_of(c.srcs[0][0]);
        let off = self.g.k(i.mem.offset as u32 & 0xffff);
        let byte = self.g.op(Op::IAdd, tu, &[addr, off]);
        let limit = self.g.k(bytes.saturating_sub(bits / 8));
        let inside = self.g.op(Op::ULessThanEqual, tb, &[byte, limit]);
        let inside = if bytes < bits / 8 {
            self.g.kb(false)
        } else {
            inside
        };
        let (zero, one, two, three, eight) = (
            self.g.k(0),
            self.g.k(1),
            self.g.k(2),
            self.g.k(3),
            self.g.k(8),
        );
        let word = self.g.op(Op::ShiftRightLogical, tu, &[byte, two]);
        let low = self.g.op(Op::BitwiseAnd, tu, &[byte, three]);
        let shift = self.g.op(Op::ShiftLeftLogical, tu, &[low, three]);
        let crossing = if bits == 16 {
            self.g.op(Op::IEqual, tb, &[low, three])
        } else {
            self.g.kb(false)
        };
        let next = self.g.op(Op::IAdd, tu, &[word, one]);
        let mask = self.g.k((1 << bits) - 1);
        if read {
            let safe = self.g.select(inside, word, zero);
            let value = self.lds_load_subword_dword(var, safe);
            let mut value = self.g.op(Op::ShiftRightLogical, tu, &[value, shift]);
            if bits == 16 {
                let valid_next = self.g.op(Op::LogicalAnd, tb, &[inside, crossing]);
                let safe = self.g.select(valid_next, next, zero);
                let tail = self.lds_load_subword_dword(var, safe);
                let tail = self.g.op(Op::ShiftLeftLogical, tu, &[tail, eight]);
                let tail = self.g.select(crossing, tail, zero);
                value = self.g.op(Op::BitwiseOr, tu, &[value, tail]);
            }
            value = self.g.op(Op::BitwiseAnd, tu, &[value, mask]);
            if signed {
                let shift = self.g.k(32 - bits);
                value = self.g.op(Op::ShiftLeftLogical, tu, &[value, shift]);
                let ti = self.g.m.global(Op::TypeInt, None, &[32, 1]);
                let signed = self.g.op(Op::Bitcast, ti, &[value]);
                let signed = self.g.op(Op::ShiftRightArithmetic, ti, &[signed, shift]);
                value = self.g.op(Op::Bitcast, tu, &[signed]);
            }
            value = self.g.select(inside, value, zero);
            if d16 {
                let Some(&old) = c.srcs.get(1).and_then(|s| s.first()) else {
                    return bad("a D16 DS read without its old destination");
                };
                let old = self.bits_of(old);
                let sixteen = self.g.k(16);
                let half_mask = self.g.k(0xffff);
                value = self.g.op(Op::BitwiseAnd, tu, &[value, half_mask]);
                if hi {
                    value = self.g.op(Op::ShiftLeftLogical, tu, &[value, sixteen]);
                }
                let keep = self.g.k(if hi { 0x0000_ffff } else { 0xffff_0000 });
                let old = self.g.op(Op::BitwiseAnd, tu, &[old, keep]);
                value = self.g.op(Op::BitwiseOr, tu, &[old, value]);
            }
            Ok(Some(vec![self.lane_result(c, 0, value)]))
        } else {
            let mut value = self.bits_of(c.srcs[1][0]);
            if hi {
                let sixteen = self.g.k(16);
                value = self.g.op(Op::ShiftRightLogical, tu, &[value, sixteen]);
            }
            let byte_mask = self.g.k(0xff);
            let first_mask = self.g.select(crossing, byte_mask, mask);
            let ok = self.and(inside, c.active);
            self.guarded(Some(ok), |t| {
                t.lds_store_bits(var, word, shift, first_mask, value);
                if bits == 16 {
                    t.guarded(Some(crossing), |t| {
                        let tail = t.g.op(Op::ShiftRightLogical, tu, &[value, eight]);
                        t.lds_store_bits(var, next, zero, byte_mask, tail);
                        Ok(())
                    })?;
                }
                Ok(())
            })?;
            Ok(Some(Vec::new()))
        }
    }

    /// `ds_read*` / `ds_write*` (b32 to b128, the `2` and `2st64` pairs): byte address plus
    /// offset, divided by 4; a dword past the LDS reads 0 and its write is dropped.
    fn ds(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        let i = &c.inst.instr;
        let name = i.name();
        let Some(rest) = name.strip_prefix("ds_") else {
            return Ok(None);
        };
        if let Some(out) = self.ds_atomic(c)? {
            return Ok(Some(out));
        }
        let (read, rest) = match (rest.strip_prefix("read"), rest.strip_prefix("write")) {
            (Some(r), _) => (true, r),
            (_, Some(r)) => (false, r),
            _ => return Ok(None),
        };
        if let Some(out) = self.ds_subword(c)? {
            return Ok(Some(out));
        }
        // (elements, scale of the paired offsets in bytes, dwords per element)
        let (elems, scale, w) = match rest {
            "_b32" => (1, 0, 1),
            "_b64" => (1, 0, 2),
            "_b96" => (1, 0, 3),
            "_b128" => (1, 0, 4),
            "2_b32" => (2, 4, 1),
            "2_b64" => (2, 8, 2),
            "2st64_b32" => (2, 256, 1),
            "2st64_b64" => (2, 512, 2),
            _ => return Ok(None),
        };
        if i.mem.gds {
            return refuse(&format!("{name} on GDS"));
        }
        let (var, n) = self.lds()?;
        let tu = self.g.t_u32();
        let tb = self.g.t_bool();
        let Some(&addr) = c.srcs.first().and_then(|s| s.first()) else {
            return bad("a DS access without its address");
        };
        let addr = self.bits_of(addr);
        let offs: Vec<u32> = if elems == 1 {
            vec![i.mem.offset as u32 & 0xffff]
        } else {
            vec![
                (i.mem.offset as u32 & 0xff) * scale,
                u32::from(i.mem.offset1) * scale,
            ]
        };
        let alignment = match w {
            1 => 4,
            2 => 8,
            _ => 16,
        };
        for &off in &offs {
            self.lds_read_write_alignment(c, off, alignment)?;
        }
        let two = self.g.k(2);
        let nn = self.g.k(n);
        let mut out = Vec::new();
        for (e, off) in offs.into_iter().enumerate() {
            let k = self.g.k(off);
            let byte = self.g.op(Op::IAdd, tu, &[addr, k]);
            let word = self.g.op(Op::ShiftRightLogical, tu, &[byte, two]);
            for j in 0..w {
                let kj = self.g.k(j as u32);
                let idx = self.g.op(Op::IAdd, tu, &[word, kj]);
                let inside = self.g.op(Op::ULessThan, tb, &[idx, nn]);
                if read {
                    let zero = self.g.k(0);
                    let safe = self.g.select(inside, idx, zero);
                    let v = self.lds_load_dword(var, safe);
                    let v = self.g.select(inside, v, zero);
                    out.push(self.lane_result(c, e * w + j, v));
                } else {
                    let Some(&d) = c.srcs.get(1 + e).and_then(|s| s.get(j)) else {
                        return bad("a DS write with too few data dwords");
                    };
                    let d = self.bits_of(d);
                    let ok = self.and(inside, c.active);
                    self.guarded(Some(ok), |t| {
                        t.lds_store_dword(var, idx, d);
                        Ok(())
                    })?;
                }
            }
        }
        if read && out.len() != c.inst.dsts.len() {
            return bad("a DS read whose results do not match its width");
        }
        Ok(Some(out))
    }

    /// Whether the program has workgroup memory accesses or memory writes, which a barrier
    /// may order between threads.
    fn shares_memory(&self) -> bool {
        self.f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            let n = i.instr.name();
            i.instr.enc == Enc::Ds || ["_store", "_atomic"].iter().any(|p| n.contains(p))
        })
    }

    /// `s_barrier`: every invocation of the group meets here, so the group's memory is
    /// consistent. Refused outside a compute or mesh program and under a per-lane branch.
    pub(super) fn barrier(&mut self) -> R<()> {
        if !matches!(self.io(), StageIo::Compute(_) | StageIo::Mesh(_)) {
            return refuse("s_barrier outside a compute or mesh program");
        }
        // A mesh program that shares no memory between its threads has barriers only to
        // order its allocation and exports, which the entry point does itself.
        if matches!(self.io(), StageIo::Mesh(_)) && !self.shares_memory() {
            return Ok(());
        }
        // Lane-wise branches whose tests are the same in every invocation of the group (a
        // proved `workgroup_flow` block) leave every invocation at the barrier.
        if self.lane_ifs > 0 {
            let (f, s) = (self.f, self.s);
            let flow = self
                .barrier_flow
                .get_or_insert_with(|| crate::shader::structure::workgroup_flow(f, s));
            if !flow.get(self.cur_block).copied().unwrap_or(false) {
                let branch = self.lane_if_blocks.last().copied();
                let at = branch.map_or(0, |b| self.f.blocks[b].at);
                let why = branch
                    .and_then(|b| s.quad_blockers.get(&b))
                    .or(s.quad_blocker.as_ref())
                    .map_or("none recorded", String::as_str);
                return refuse(&format!(
                    "s_barrier under a per-lane branch (at +{at:#x}) that could not be made group-wide: {why}"
                ));
            }
        }
        // Execution Workgroup, Memory Workgroup, AcquireRelease | WorkgroupMemory
        let (wg, sem) = (self.g.k(2), self.g.k(0x108));
        self.g.op0(Op::ControlBarrier, &[wg, wg, sem]);
        Ok(())
    }
}

#[cfg(test)]
mod index_tests {
    use super::*;

    #[test]
    fn cycles_need_table_roots_and_no_numeric_inputs() {
        let roots = [Val(0), Val(1)].into_iter().collect();
        let flow = [
            (Val(2), vec![Src::Val(Val(0)), Src::Val(Val(3))]),
            (Val(3), vec![Src::Val(Val(2))]),
            (Val(4), vec![Src::Val(Val(4))]), // no table root
            (Val(5), vec![Src::Val(Val(1)), Src::Val(Val(6))]),
            (Val(6), vec![Src::Val(Val(5)), Src::Const(0)]), // poisons the cycle
            (Val(7), vec![Src::Val(Val(2)), Src::Val(Val(1))]),
            // an undefined edge reads 0 in the lanes of the path that never wrote the register
            (Val(8), vec![Src::Val(Val(7)), Src::Undef]),
            (Val(9), vec![Src::Val(Val(8))]),
            (Val(10), vec![Src::Val(Val(0)), Src::Val(Val(11))]), // user argument
        ]
        .into_iter()
        .collect();
        assert_eq!(
            index_closure(&roots, &flow, &HashSet::default()),
            [Val(0), Val(1), Val(2), Val(3), Val(7), Val(8), Val(9)]
                .into_iter()
                .collect()
        );
    }
}
