//! Proven scalar reads of the constant data appended to a native program. Code addresses
//! stay symbolic: they are never substituted with host/device addresses or numeric zeros.

use spirv::{Op, StorageClass};

use super::{LaneUse, SpirvError, Tr, R};
use crate::fx::{HashMap, HashSet};
use crate::shader::gfx10::{Enc, Mods};
use crate::shader::ir::{Func, Inst, Reg, Src, Term, Val, ValDef};
use crate::shader::spirv::alu::{Backend, IBin, Unsupported};

/// Inclusive unsigned bounds. Only simple scalar expressions are understood; a loop
/// recurrence is only bounded as a counter (see `counted`), and other branch-dependent ranges
/// do not establish a proof.
pub(super) fn bounds(f: &Func, s: Src, depth: u32) -> Option<(u32, u32)> {
    if let Src::Const(k) = s {
        return Some((k, k));
    }
    let Src::Val(v) = s else { return None };
    if depth > 24 {
        return None;
    }
    match f.vals[v.0 as usize].def {
        ValDef::Arg => Some((0, u32::MAX)),
        ValDef::Phi { block, index } => {
            // a phi on a cycle never bounds by recursion: it is a counter or nothing
            if let Some(counter) = counted(f, v, depth) {
                return counter.or_else(|| enumerated(f, v, depth).flatten());
            }
            if let Some(counter) = enumerated(f, v, depth) {
                return counter;
            }
            let mut range = None;
            for (_, s) in &f.blocks[block].phis[index].args {
                let (lo, hi) = bounds(f, *s, depth + 1)?;
                range = Some(match range {
                    None => (lo, hi),
                    Some((a, b)) => (lo.min(a), hi.max(b)),
                });
            }
            range
        }
        ValDef::Inst { block, index } => {
            let i = &f.blocks[block].insts[index];
            // SCC and the high half of a result are not the arithmetic result.
            let dst = i.dsts.iter().position(|d| d.1 == v)?;
            if i.instr.name() == "s_mov_b64" {
                return bounds(f, *i.srcs.first()?.get(dst)?, depth + 1);
            }
            // a 64-bit byte offset: a dword index sign-extended (`s_ashr_i32 hi, lo, 31`) and
            // scaled; the halves are bounded apart, the high one only when nothing reaches it
            if i.instr.name() == "s_lshl_b64" && dst < 2 {
                let &[lo, hi] = i.srcs.first()?.as_slice() else {
                    return None;
                };
                let Src::Const(k) = *i.srcs.get(1)?.first()? else {
                    return None;
                };
                let k = k & 63;
                let (a, b) = bounds(f, lo, depth + 1)?;
                if k >= 32 || bounds(f, hi, depth + 1)? != (0, 0) || b.checked_shl(k)? >> k != b {
                    return None;
                }
                return Some(if dst == 0 { (a << k, b << k) } else { (0, 0) });
            }
            if dst != 0 {
                return None;
            }
            let a = *i.srcs.first()?.first()?;
            if i.instr.name() == "s_mov_b32" {
                return bounds(f, a, depth + 1);
            }
            let b = *i.srcs.get(1)?.first()?;
            // a field of constant position: bits [22:16] are its width
            if i.instr.name() == "s_bfe_u32" {
                let Src::Const(k) = b else { return None };
                return field((k >> 16) & 0x7f);
            }
            if i.instr.name() == "s_and_b32" {
                return match (a, b) {
                    (Src::Const(k), _) | (_, Src::Const(k)) => Some((0, k)),
                    _ => None,
                };
            }
            // a product commutes: the constant may come first
            let (a, b) = match (a, b, i.instr.name()) {
                (Src::Const(_), Src::Val(_), "s_mul_i32") => (b, a),
                _ => (a, b),
            };
            let (lo, hi) = bounds(f, a, depth + 1)?;
            let Src::Const(k) = b else { return None };
            match i.instr.name() {
                "s_lshl_b32" => {
                    let scale = 1u32 << (k & 31);
                    Some((lo.checked_mul(scale)?, hi.checked_mul(scale)?))
                }
                "s_lshr_b32" => Some((lo >> (k & 31), hi >> (k & 31))),
                // a non-negative value shifts like an unsigned one
                "s_ashr_i32" if hi < 1 << 31 => Some((lo >> (k & 31), hi >> (k & 31))),
                "s_add_u32" | "s_add_i32" => Some((lo.checked_add(k)?, hi.checked_add(k)?)),
                // the low 32 bits of a product that does not wrap are the product
                "s_mul_i32" => Some((lo.checked_mul(k)?, hi.checked_mul(k)?)),
                _ => None,
            }
        }
    }
}

/// The values of an unsigned field of `width` bits, under the full register's width.
fn field(width: u32) -> Option<(u32, u32)> {
    (width < 32).then(|| (0, (1u32 << width) - 1))
}

/// The bounds of a loop counter, when `v` is a phi on a cycle (`None` when it is on none).
/// The cycle's values are phis, `s_mov_b32` copies and `+d` adds (`s_add_i32`/`s_add_u32`, one
/// constant `d`; for `d > 1` the only outside input is one constant `c` with `n - c` a multiple
/// of `d`);
/// whatever else feeds them is bounded on its own. A copy or phi may read an add only past a
/// `s_cmp_eq_u32`/`s_cmp_lg_u32` of that add against a constant `n`, on the branch side where
/// they differ (a phi on that edge, a copy in a block whose only predecessor branches so), the
/// compare and the add in that predecessor. Then, by induction over the execution, while every
/// outside input lies in `[lo, n - 1]` the copies and phis do too and the adds in `[lo + 1, n]`:
/// an add exceeds the copies by one, and the only value it can exceed `n - 1` with is `n`, which
/// the guard keeps from them.
fn counted(f: &Func, v: Val, depth: u32) -> Option<Option<(u32, u32)>> {
    let add_of = |x: Val| -> Option<(Src, u32)> {
        let ValDef::Inst { block, index } = f.vals[x.0 as usize].def else {
            return None;
        };
        let i = &f.blocks[block].insts[index];
        if !matches!(i.instr.name(), "s_add_i32" | "s_add_u32") || i.dsts.first()?.1 != x {
            return None;
        }
        match (*i.srcs.first()?.first()?, *i.srcs.get(1)?.first()?) {
            (Src::Const(d @ 1..=0xffff), y) | (y, Src::Const(d @ 1..=0xffff)) => Some((y, d)),
            _ => None,
        }
    };
    let copy_of = |x: Val| -> Option<(Src, usize)> {
        let ValDef::Inst { block, index } = f.vals[x.0 as usize].def else {
            return None;
        };
        let i = &f.blocks[block].insts[index];
        if i.instr.name() != "s_mov_b32" || i.dsts.first()?.1 != x {
            return None;
        }
        Some((*i.srcs.first()?.first()?, block))
    };
    let phi_of = |x: Val| match f.vals[x.0 as usize].def {
        ValDef::Phi { block, index } => Some((block, index)),
        _ => None,
    };
    let internal = |x: Val| phi_of(x).is_some() || copy_of(x).is_some() || add_of(x).is_some();
    // the limit `n` when `pred` reaches `succ` only where `add != n`
    let guard = |add: Val, pred: usize, succ: usize| -> Option<u32> {
        let ValDef::Inst { block, .. } = f.vals[add.0 as usize].def else {
            return None;
        };
        let Term::Branch {
            op,
            cond,
            taken,
            fall,
        } = &f.blocks[pred].term
        else {
            return None;
        };
        let &[(Reg::Scc, Src::Val(c))] = cond.as_slice() else {
            return None;
        };
        let ValDef::Inst { block: cb, index } = f.vals[c.0 as usize].def else {
            return None;
        };
        let cmp = &f.blocks[cb].insts[index];
        if block != pred || cb != pred || taken == fall || cmp.dsts.first()?.1 != c {
            return None;
        }
        let n = match (*cmp.srcs.first()?.first()?, *cmp.srcs.get(1)?.first()?) {
            (Src::Val(x), Src::Const(n)) | (Src::Const(n), Src::Val(x)) if x == add => n,
            _ => return None,
        };
        let differ = match (cmp.instr.name(), *op) {
            ("s_cmp_eq_u32", "s_cbranch_scc0") | ("s_cmp_lg_u32", "s_cbranch_scc1") => *taken,
            ("s_cmp_eq_u32", "s_cbranch_scc1") | ("s_cmp_lg_u32", "s_cbranch_scc0") => *fall,
            _ => return None,
        };
        (differ == succ && n > 0).then_some(n)
    };
    let mut nodes = vec![v];
    let mut cyclic = false;
    let mut leaves = Vec::new();
    let mut limit: Option<u32> = None;
    let mut adds = false;
    let mut step: Option<u32> = None;
    let mut k = 0;
    while let Some(&x) = nodes.get(k) {
        k += 1;
        if nodes.len() > 64 {
            return cyclic.then_some(None);
        }
        // (input, the edge it is read on: none for an add)
        let ins: Vec<(Src, Option<(usize, usize)>)> = if let Some((b, i)) = phi_of(x) {
            f.blocks[b].phis[i]
                .args
                .iter()
                .map(|&(p, s)| (s, Some((p, b))))
                .collect()
        } else if let Some((s, b)) = copy_of(x) {
            // in the add's own block the copy may follow the add past no guard
            let edge = match f.blocks[b].preds.as_slice() {
                &[p] if p != b => Some((p, b)),
                _ => None,
            };
            vec![(s, edge)]
        } else {
            adds = true;
            let (src, d) = add_of(x)?;
            if step.is_some_and(|t| t != d) {
                return Some(None);
            }
            step = Some(d);
            vec![(src, None)]
        };
        for (s, edge) in ins {
            let Src::Val(y) = s else {
                leaves.push(s);
                continue;
            };
            if !internal(y) {
                leaves.push(s);
                continue;
            }
            cyclic |= y == v;
            if add_of(y).is_some() {
                // an add reads no add, and a copy or phi reads one only past its guard
                let n = edge.and_then(|(p, b)| guard(y, p, b));
                let Some(n) = n.filter(|n| limit.is_none_or(|l| l == *n)) else {
                    limit = Some(0);
                    continue;
                };
                limit = Some(n);
            }
            if !nodes.contains(&y) {
                nodes.push(y);
            }
        }
    }
    if !cyclic {
        return None;
    }
    if limit == Some(0) {
        return Some(None);
    }
    let mut range: Option<(u32, u32)> = None;
    for s in leaves {
        let Some((lo, hi)) = bounds(f, s, depth + 1) else {
            return Some(None);
        };
        range = Some(range.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
    }
    let Some((lo, hi)) = range else {
        return Some(None);
    };
    Some(match (adds, limit, step) {
        (false, _, _) => Some((lo, hi)),
        (true, Some(n), Some(1)) if hi < n => Some((lo, n - 1)),
        // a larger step cannot skip the guard's `n` when it starts from one constant `c < n` and
        // `n - c` is a multiple of the step: the values are `c + j * d`, below `n` until `n`
        (true, Some(n), Some(d)) if lo == hi && hi < n && (n - lo) % d == 0 => Some((lo, n - d)),
        _ => None,
    })
}

/// An unsigned order `value <rel> n` an edge `pred -> succ` is taken under: `pred` ends on
/// a branch on the SCC of `s_cmp_{gt,ge,lt,le,eq,lg}_u32` of `value` and a constant, in `pred`.
fn ordered_guard(f: &Func, value: Val, pred: usize, succ: usize) -> Option<Order> {
    let Term::Branch {
        op,
        cond,
        taken,
        fall,
    } = &f.blocks[pred].term
    else {
        return None;
    };
    let &[(Reg::Scc, Src::Val(c))] = cond.as_slice() else {
        return None;
    };
    let ValDef::Inst { block, index } = f.vals[c.0 as usize].def else {
        return None;
    };
    let cmp = &f.blocks[block].insts[index];
    if block != pred || taken == fall || cmp.dsts.first()?.1 != c {
        return None;
    }
    // the SCC this edge is taken with
    let scc = match *op {
        "s_cbranch_scc1" => succ == *taken,
        "s_cbranch_scc0" => succ != *taken,
        _ => return None,
    };
    if succ != *taken && succ != *fall {
        return None;
    }
    let rel = cmp
        .instr
        .name()
        .strip_prefix("s_cmp_")?
        .strip_suffix("_u32")?;
    let (n, swapped) = match (*cmp.srcs.first()?.first()?, *cmp.srcs.get(1)?.first()?) {
        (Src::Val(x), Src::Const(n)) if x == value => (n, false),
        (Src::Const(n), Src::Val(x)) if x == value => (n, true),
        _ => return None,
    };
    // `n <rel> x` is `x <mirror rel> n`
    let rel = match (rel, swapped) {
        ("gt", false) | ("lt", true) => 0,
        ("ge", false) | ("le", true) => 1,
        ("lt", false) | ("gt", true) => 2,
        ("le", false) | ("ge", true) => 3,
        ("eq", _) => 4,
        ("lg", _) => 5,
        _ => return None,
    };
    Some(Order { rel, n, scc })
}

/// `value <rel> n` (0: `>`, 1: `>=`, 2: `<`, 3: `<=`, 4: `==`, 5: `!=`) is `scc` on a guarded edge.
#[derive(Clone, Copy)]
struct Order {
    rel: u8,
    n: u32,
    scc: bool,
}

impl Order {
    fn admits(self, x: u32) -> bool {
        let holds = match self.rel {
            0 => x > self.n,
            1 => x >= self.n,
            2 => x < self.n,
            3 => x <= self.n,
            4 => x == self.n,
            _ => x != self.n,
        };
        holds == self.scc
    }
}

/// An input of a counter node and the edge `(pred, succ)` it comes by (none for an add).
type Input = (Src, Option<(usize, usize)>);

/// The bounds of a phi on a cycle of phis, `s_mov_b32` copies and constant `s_add` steps
/// (adds may read adds), from the sets of values each of them can take: the inputs from
/// outside the cycle seed them (each a bounded range of at most `CAP` values), an add adds
/// its step without wrapping, and an edge past an unsigned order guard (`ordered_guard`)
/// keeps only the values that take it. Every value the program computes is in these sets
/// (by induction over the execution: they are closed under every step). `None` when `v` is
/// on no such cycle; `Some(None)` when a set grows past `CAP` (an unbounded counter).
fn enumerated(f: &Func, v: Val, depth: u32) -> Option<Option<(u32, u32)>> {
    const CAP: usize = 1024;
    if depth > 24 {
        return None;
    }
    let add_of = |x: Val| -> Option<(Src, u32)> {
        let ValDef::Inst { block, index } = f.vals[x.0 as usize].def else {
            return None;
        };
        let i = &f.blocks[block].insts[index];
        if !matches!(i.instr.name(), "s_add_i32" | "s_add_u32") || i.dsts.first()?.1 != x {
            return None;
        }
        match (*i.srcs.first()?.first()?, *i.srcs.get(1)?.first()?) {
            (Src::Const(d @ 1..=0xffff), y) | (y, Src::Const(d @ 1..=0xffff)) => Some((y, d)),
            _ => None,
        }
    };
    let copy_of = |x: Val| -> Option<(Src, usize)> {
        let ValDef::Inst { block, index } = f.vals[x.0 as usize].def else {
            return None;
        };
        let i = &f.blocks[block].insts[index];
        if i.instr.name() != "s_mov_b32" || i.dsts.first()?.1 != x {
            return None;
        }
        Some((*i.srcs.first()?.first()?, block))
    };
    let phi_of = |x: Val| match f.vals[x.0 as usize].def {
        ValDef::Phi { block, index } => Some((block, index)),
        _ => None,
    };
    let internal = |x: Val| phi_of(x).is_some() || copy_of(x).is_some() || add_of(x).is_some();
    // per node: its step (0 for a phi or a copy) and its inputs with the edge they come by
    let mut nodes = vec![v];
    let mut steps = Vec::new();
    let mut ins: Vec<Vec<Input>> = Vec::new();
    let mut k = 0;
    while let Some(&x) = nodes.get(k) {
        k += 1;
        if nodes.len() > 64 {
            return None;
        }
        let (step, inputs) = if let Some((b, i)) = phi_of(x) {
            let args = f.blocks[b].phis[i].args.iter();
            (0, args.map(|&(p, s)| (s, Some((p, b)))).collect())
        } else if let Some((s, b)) = copy_of(x) {
            let edge = match f.blocks[b].preds.as_slice() {
                &[p] if p != b => Some((p, b)),
                _ => None,
            };
            (0, vec![(s, edge)])
        } else {
            let (s, d) = add_of(x)?;
            (d, vec![(s, None)])
        };
        for (s, _) in &inputs {
            if let Src::Val(y) = *s {
                if internal(y) && !nodes.contains(&y) {
                    nodes.push(y);
                }
            }
        }
        steps.push(step);
        ins.push(inputs);
    }
    let index = |y: Val| nodes.iter().position(|&n| n == y);
    if !ins.iter().flatten().any(|(s, _)| *s == Src::Val(v)) {
        return None;
    }
    let guard = |s: Src, edge: Option<(usize, usize)>| match (s, edge) {
        (Src::Val(y), Some((p, b))) => ordered_guard(f, y, p, b),
        _ => None,
    };
    let pass = |g: Option<Order>, x: u32| g.is_none_or(|g| g.admits(x));
    let mut sets: Vec<std::collections::BTreeSet<u32>> = vec![Default::default(); nodes.len()];
    let mut work = Vec::new();
    // readers[y]: (reader node, edge) for every internal input
    let mut readers = vec![Vec::new(); nodes.len()];
    for (n, inputs) in ins.iter().enumerate() {
        for &(s, edge) in inputs {
            if let Some(y) = match s {
                Src::Val(y) => index(y),
                _ => None,
            } {
                readers[y].push((n, guard(s, edge)));
                continue;
            }
            let Some((lo, hi)) = bounds(f, s, depth + 1) else {
                return Some(None);
            };
            if hi - lo >= CAP as u32 {
                return Some(None);
            }
            let g = guard(s, edge);
            for x in lo..=hi {
                if pass(g, x) {
                    let Some(out) = x.checked_add(steps[n]) else {
                        return Some(None);
                    };
                    if sets[n].insert(out) {
                        work.push((n, out));
                    }
                }
            }
        }
    }
    while let Some((y, x)) = work.pop() {
        for &(n, g) in &readers[y] {
            if !pass(g, x) {
                continue;
            }
            let Some(out) = x.checked_add(steps[n]) else {
                return Some(None);
            };
            if sets[n].insert(out) {
                if sets[n].len() > CAP {
                    return Some(None);
                }
                work.push((n, out));
            }
        }
    }
    let (Some(&lo), Some(&hi)) = (sets[0].first(), sets[0].last()) else {
        return Some(None);
    };
    Some(Some((lo, hi)))
}

/// How a `v_cmpx` constrains one value for the lanes it leaves set.
#[derive(Clone, Copy, Debug)]
struct Limit {
    val: Val,
    /// The value is `<`, `<=`, `>`, `>=` or `==` the constant.
    rel: Rel,
    k: u32,
    signed: bool,
}

#[derive(Clone, Copy, Debug)]
enum Rel {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

/// Both halves identify an EXEC domain; wave32 uses an all-ones high sentinel.
type Exec = (Src, Src);

fn full_exec(e: Exec) -> bool {
    e == (Src::Const(u32::MAX), Src::Const(u32::MAX))
}

/// The EXEC an instruction runs under, as the chain of `v_cmpx` that produced it: every lane
/// of `anc` values' EXEC is a lane of the later ones, and the lanes of the last one satisfy
/// all of `limits`.
#[derive(Default, Debug)]
pub(super) struct Lineage {
    anc: Vec<Exec>,
    all: bool,
    limits: Vec<Limit>,
}

/// The old value a vector instruction keeps in the lanes EXEC leaves out: not an input.
pub(super) fn old_value(i: &Inst, a: &(Reg, Src)) -> bool {
    matches!(a.0, Reg::V(_)) && i.dsts.iter().any(|d| d.0 == a.0)
}

/// `i` writes all 32 bits of its VGPRs in each active lane and keeps the old value only in the
/// lanes EXEC leaves out: a table read (bytes and words zero-extended), an image read without
/// D16 or a status word, an untyped buffer dword
/// load, a single-precision mixed multiply-add, or another vector ALU operation without 16-bit
/// half, accumulator, lane access or interpolation.
fn whole_write(i: &Inst) -> bool {
    let n = i.instr.name();
    let lanes_whole = i.instr.dpp.is_none() && i.instr.sdwa.is_none();
    is_table_read(i)
        // full dwords (no D16 packing, no status word appended)
        || i.instr.enc == Enc::Mimg
            && !(i.instr.img.d16 || i.instr.img.tfe || i.instr.img.lwe)
            && ["image_sample", "image_load", "image_gather4"]
                .iter()
                .any(|p| n.starts_with(p))
        || i.instr.enc == Enc::Mubuf && n.starts_with("buffer_load_dword")
        // its modifiers only select and shape the sources
        || lanes_whole && n == "v_fma_mix_f32"
        // SDWA with a whole-dword destination writes all of it, whatever its sources select
        || (plain(i)
            || i.instr.dpp.is_none() && i.instr.sdwa.is_some_and(|s| s.dst_sel == 6))
            && matches!(i.instr.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3)
            // a conversion from 16 bits to 32 writes a whole register
            && ![
                "16", "mac", "mix", "dot", "interp", "movrel", "swap", "lane", "pk_",
            ]
            .iter()
            .any(|p| n.replace("v_cvt_f32_f16", "").contains(p))
}

/// The old value of `reg` below `x`, when `x` was written by a vector instruction under an EXEC
/// whose lanes are all lanes of `ei`: the lanes outside `ei` still hold it after that write.
/// Writes that ignore EXEC are no such write.
fn left_out(f: &Func, ei: Exec, reg: Reg, x: Val) -> Option<Src> {
    let ValDef::Inst { block, index } = f.vals[x.0 as usize].def else {
        return None;
    };
    let (ej, old) = masked_old(f, &f.blocks[block].insts[index], reg, x)?;
    (ej == ei || lineage(f, Some(ej)).within(Some(ei))).then_some(old)
}

/// The EXEC the vector instruction `j` wrote `x` to `reg` under, and the value the other lanes
/// keep. `None` for writes that ignore EXEC.
fn masked_old(f: &Func, j: &Inst, reg: Reg, x: Val) -> Option<(Exec, Src)> {
    let masked = !matches!(
        j.instr.enc,
        Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk | Enc::Sopp | Enc::Smem
    ) && !["writelane", "movrel", "swap"]
        .iter()
        .any(|p| j.instr.name().contains(p));
    let ej = exec_src(f, j).filter(|_| masked && j.dsts.contains(&(reg, x)))?;
    let old = j.imps.iter().find(|b| b.0 == reg && old_value(j, b))?.1;
    Some((ej, old))
}

/// The EXEC `ei` cannot be computed again between a write that reaches a phi of `block` and a
/// read past that phi: each of its definitions strictly dominates the block.
fn settled(f: &Func, ei: Exec, block: usize) -> bool {
    [ei.0, ei.1].iter().all(|s| {
        let Src::Val(v) = s else { return true };
        let def = match f.vals[v.0 as usize].def {
            ValDef::Arg => return true,
            ValDef::Phi { block, .. } | ValDef::Inst { block, .. } => block,
        };
        std::iter::successors(f.idom[block], |&d| f.idom[d]).any(|d| d == def)
    })
}

/// The EXEC `e` is the one the instruction `at` (block, index) ran after, until that
/// instruction runs again: each of its definitions dominates it.
fn computed_above(f: &Func, e: Exec, at: (usize, usize)) -> bool {
    [e.0, e.1].iter().all(|&s| {
        let same_block = match s {
            Src::Val(v) => match f.vals[v.0 as usize].def {
                ValDef::Phi { block, .. } => block == at.0,
                ValDef::Inst { block, index } => block == at.0 && index < at.1,
                ValDef::Arg => true,
            },
            _ => true,
        };
        same_block || settled(f, (s, s), at.0)
    })
}

/// Every value the lanes outside `ei` can hold when `reg` is at the phi value `start`: behind
/// phis (while `ei` is settled there) and behind the writes that left those lanes out. `None`
/// when that walk is too large, or meets a constant, which no register variable need hold.
fn joined(f: &Func, may: &[bool], ei: Exec, reg: Reg, start: Src) -> Option<Vec<Src>> {
    let mut seen = vec![start];
    let mut known = HashSet::default();
    known.insert(start);
    let mut ends = Vec::new();
    let mut k = 0;
    while let Some(&s) = seen.get(k) {
        k += 1;
        if seen.len() > 1024 {
            return None;
        }
        let next: Vec<Src> = match s {
            Src::Const(_) => return None,
            // nothing behind a value no code address reaches
            Src::Val(x) if !may[x.0 as usize] => Vec::new(),
            Src::Val(x) => match f.vals[x.0 as usize].def {
                ValDef::Phi { block, index } => {
                    let phi = &f.blocks[block].phis[index];
                    if phi.reg == reg
                        && settled(f, ei, block)
                        && !phi.args.iter().any(|a| matches!(a.1, Src::Const(_)))
                    {
                        phi.args.iter().map(|a| a.1).collect()
                    } else {
                        Vec::new()
                    }
                }
                _ => left_out(f, ei, reg, x).into_iter().collect(),
            },
            _ => Vec::new(),
        };
        if next.is_empty() {
            ends.push(s);
        }
        for n in next {
            if known.insert(n) {
                seen.push(n);
            }
        }
    }
    (!ends.is_empty()).then_some(ends)
}

/// A write that may have put a code address in the lanes of `exec`.
#[derive(Clone, PartialEq)]
struct Site {
    exec: Exec,
    /// The instruction, by block and index.
    at: (usize, usize),
    /// The blocks of the phis its value went through.
    crossed: Vec<usize>,
}

impl Site {
    /// A whole write under `e`, made with the value of this site, took every lane of it. `e`
    /// must be the mask the site's was a part of, not one computed again since.
    fn ended_by(&self, f: &Func, e: Exec) -> bool {
        computed_above(f, e, self.at)
            && self.crossed.iter().all(|&b| settled(f, e, b))
            && lanes_within(f, self.exec, e, &mut Vec::new())
    }
}

/// Where code addresses can be, lane by lane.
struct Holders {
    /// The writes whose code address some lane of the value may hold.
    sites: Vec<Vec<Site>>,
    /// The instruction defining the value may write one, in its own lanes.
    written: Vec<bool>,
    /// Masks under which every lane of the value holds a number, when it has `sites`. Each is
    /// computed above the value, so it is still the same mask wherever the value is read.
    numbers: Vec<Vec<Exec>>,
}

impl Holders {
    fn any(&self, v: Val) -> bool {
        !self.sites[v.0 as usize].is_empty()
    }

    /// A reader under `e` can meet an address in `s`.
    fn seen_by(&self, f: &Func, s: Src, e: Option<Exec>) -> bool {
        match s {
            Src::CodeLo(_) | Src::CodeHi => true,
            Src::Val(v) => {
                self.any(v)
                    && !e.is_some_and(|e| {
                        self.numbers[v.0 as usize]
                            .iter()
                            .any(|&c| lanes_within(f, e, c, &mut Vec::new()))
                    })
            }
            _ => false,
        }
    }

    /// The least solution: `sites` only grow and `numbers` only shrinks from "no address
    /// anywhere". `None` when it takes too many rounds.
    fn new(f: &Func) -> Option<Self> {
        let n = f.vals.len();
        let mut this = Self {
            sites: vec![Vec::new(); n],
            written: vec![false; n],
            numbers: vec![Vec::new(); n],
        };
        for _ in 0..32 {
            let mut changed = false;
            for (b, block) in f.blocks.iter().enumerate() {
                for p in &block.phis {
                    if !p.args.iter().any(|a| this.seen_by(f, a.1, None)) {
                        continue;
                    }
                    let numbers = this.joined_numbers(f, b, &p.args);
                    let mut sites = Vec::new();
                    for (_, s) in &p.args {
                        match s {
                            Src::Val(v) => sites.extend(this.sites[v.0 as usize].iter().cloned()),
                            Src::CodeLo(_) | Src::CodeHi => sites.push(Site {
                                exec: (Src::Const(u32::MAX), Src::Const(u32::MAX)),
                                at: (b, 0),
                                crossed: Vec::new(),
                            }),
                            _ => {}
                        }
                    }
                    for s in &mut sites {
                        if let Err(at) = s.crossed.binary_search(&b) {
                            s.crossed.insert(at, b);
                        }
                    }
                    changed |= this.set(p.dst, true, sites, numbers);
                }
                for (k, i) in block.insts.iter().enumerate() {
                    changed |= this.step(f, (b, k), i);
                }
            }
            if !changed {
                return Some(this);
            }
        }
        None
    }

    fn set(&mut self, v: Val, written: bool, sites: Vec<Site>, numbers: Vec<Exec>) -> bool {
        let v = v.0 as usize;
        let mut changed = self.written[v] != written || self.numbers[v] != numbers;
        self.written[v] = written;
        self.numbers[v] = numbers;
        let own = &mut self.sites[v];
        for s in sites {
            let same = |o: &&mut Site| (o.exec, o.at) == (s.exec, s.at);
            if let Some(o) = own.iter_mut().find(same) {
                for b in s.crossed {
                    if let Err(at) = o.crossed.binary_search(&b) {
                        o.crossed.insert(at, b);
                        changed = true;
                    }
                }
            } else {
                own.push(s);
                changed = true;
            }
        }
        changed
    }

    /// The masks of numbers every input of a phi of `block` has.
    fn joined_numbers(&self, f: &Func, block: usize, args: &[(usize, Src)]) -> Vec<Exec> {
        let mut all: Option<Vec<Exec>> = None;
        for (_, s) in args {
            let own = match s {
                Src::Val(v) if self.any(*v) => &self.numbers[v.0 as usize],
                Src::CodeLo(_) | Src::CodeHi => return Vec::new(),
                _ => continue,
            };
            let within =
                |e: Exec, of: &[Exec]| of.iter().any(|&c| lanes_within(f, e, c, &mut Vec::new()));
            all = Some(match all {
                None => own.clone(),
                Some(all) => {
                    let mut both: Vec<Exec> =
                        all.iter().copied().filter(|&e| within(e, own)).collect();
                    for &e in own {
                        if !both.contains(&e) && within(e, &all) {
                            both.push(e);
                        }
                    }
                    both
                }
            });
        }
        let mut all = all.unwrap_or_default();
        all.retain(|&c| settled(f, c, block));
        all
    }

    fn step(&mut self, f: &Func, at: (usize, usize), i: &Inst) -> bool {
        let exec = exec_src(f, i);
        // a load of constant data consumes the address and returns numbers
        let load = is_table_read(i)
            || i.instr.enc == Enc::Smem && i.instr.name().starts_with("s_load_dword");
        let operands = !load && i.srcs.iter().flatten().any(|s| self.seen_by(f, *s, exec));
        let mut changed = false;
        for &(reg, dst) in &i.dsts {
            let masked = masked_old(f, i, reg, dst);
            let written = operands
                || i.imps.iter().any(|a| {
                    // EXEC picks the lanes, it is no part of what they get
                    if matches!(a.0, Reg::ExecLo | Reg::ExecHi) && masked.is_some() {
                        return false;
                    }
                    let kept = masked.is_some() && old_value(i, a);
                    // the old value of its own lanes goes into what a partial write leaves
                    let used = !kept || a.0 == reg && !whole_write(i);
                    used && self.seen_by(f, a.1, exec)
                });
            let old = masked.and_then(|(e, old)| match old {
                Src::Val(v) => self.any(v).then_some((e, v)),
                _ => None,
            });
            let mut sites = Vec::new();
            if let Some((e, old)) = old {
                sites.clone_from(&self.sites[old.0 as usize]);
                if whole_write(i) {
                    sites.retain(|s| !s.ended_by(f, e));
                }
            }
            if written {
                let all = (Src::Const(u32::MAX), Src::Const(u32::MAX));
                sites.push(Site {
                    exec: masked.map_or(all, |m| m.0),
                    at,
                    crossed: Vec::new(),
                });
            }
            if sites.is_empty() {
                // an address seen in an earlier round stays: the rounds only add
                if !self.any(dst) {
                    continue;
                }
            }
            let mut numbers = Vec::new();
            if let (false, Some((e, old))) = (written, old) {
                numbers.clone_from(&self.numbers[old.0 as usize]);
                if !numbers
                    .iter()
                    .any(|&c| lanes_within(f, e, c, &mut Vec::new()))
                {
                    numbers.retain(|&c| !lanes_within(f, c, e, &mut Vec::new()));
                    numbers.push(e);
                }
            }
            changed |= self.set(dst, written, sites, numbers);
        }
        changed
    }
}

/// Every value behind `start` that lanes of `reg` something reads can hold, none of which may be
/// a code address; `None` without that proof. The lanes of a write that can only be a number
/// hold one; any other write must have lost its lanes to a later whole write, met on the
/// way back or, past the reader of `start`, by `unused`. The lanes a write left out hold the
/// value before it, as the register variable does, since a code value never writes it.
fn still_read(
    f: &Func,
    holders: &Holders,
    reg: Reg,
    start: Val,
    unused: &mut dyn FnMut(&Stale) -> bool,
) -> Option<Vec<Src>> {
    let first = (start, Vec::new());
    let mut known: HashSet<(Val, Vec<Exec>)> = HashSet::default();
    known.insert(first.clone());
    // the values, with the later whole writes whose masks are still the ones computed above
    let mut seen = vec![first];
    let mut crossed = Vec::new();
    let mut overwritten = Vec::new();
    let mut ends = Vec::new();
    let mut k = 0;
    while let Some((x, covers)) = seen.get(k).cloned() {
        k += 1;
        if seen.len() > 1024 {
            return None;
        }
        if !holders.any(x) {
            ends.push(Src::Val(x));
            continue;
        }
        let (next, covers): (Vec<Src>, _) = match f.vals[x.0 as usize].def {
            ValDef::Arg => return None,
            ValDef::Phi { block, index } => {
                let phi = &f.blocks[block].phis[index];
                if phi.reg != reg {
                    return None;
                }
                crossed.push(block);
                let mut kept = covers;
                kept.retain(|&c| settled(f, c, block));
                (phi.args.iter().map(|a| a.1).collect(), kept)
            }
            ValDef::Inst { block, index } => {
                let i = &f.blocks[block].insts[index];
                let (exec, old) = masked_old(f, i, reg, x)?;
                let mut kept = covers;
                if !holders.written[x.0 as usize] {
                    if !kept.contains(&exec) {
                        kept.push(exec);
                    }
                } else if !kept.iter().any(|&c| {
                    computed_above(f, c, (block, index))
                        && lanes_within(f, exec, c, &mut Vec::new())
                }) && !overwritten.contains(&(exec, (block, index)))
                {
                    overwritten.push((exec, (block, index)));
                }
                (vec![old], kept)
            }
        };
        for s in next {
            let Src::Val(v) = s else { return None };
            let node = (v, covers.clone());
            if known.insert(node.clone()) {
                seen.push(node);
            }
        }
    }
    // after the walk: a value can be reached again through phis met later
    let lost = overwritten.iter().all(|&(exec, at)| {
        unused(&Stale {
            exec,
            at,
            crossed: &crossed,
        })
    });
    (lost && !ends.is_empty()).then_some(ends)
}

/// What `old_sources` needs to pass over the writes nothing reads.
struct Unread {
    readers: Vec<Vec<Reader>>,
    holders: Option<Holders>,
    memo: ExecMemo,
}

/// The values the lanes `i` leaves out can hold, for its old-value operand `a`: when `i` writes
/// whole registers and the old value was itself written under an EXEC whose lanes are all
/// lanes of `i`'s, the lanes `i` leaves out are ones that write left out too, so they hold
/// the value before it (followed through such writes, and through the phis joining them). A
/// code address the old value held in the overwritten lanes is then no operand of `i`.
fn old_sources(
    f: &Func,
    may: &[bool],
    i: &Inst,
    a: &(Reg, Src),
    unread_past: &mut Unread,
) -> Vec<Src> {
    let holds = |s: &Src| matches!(s, Src::Val(v) if may[v.0 as usize]);
    let Src::Val(start) = a.1 else {
        return vec![a.1];
    };
    if !holds(&a.1) {
        return vec![a.1];
    }
    let Some(ei) = exec_src(f, i).filter(|_| old_value(i, a) && whole_write(i)) else {
        return vec![a.1];
    };
    let all = joined(f, may, ei, a.0, a.1);
    if all.as_ref().is_none_or(|all| all.iter().any(holds)) {
        let dst = i.dsts.iter().find(|d| d.0 == a.0).unwrap().1;
        let Unread {
            readers,
            holders,
            memo,
        } = unread_past;
        let mut unused = |s: &Stale| unread(f, readers, memo, dst, Some(s));
        if let Some(read) = holders
            .as_ref()
            .and_then(|h| still_read(f, h, a.0, start, &mut unused))
        {
            return read;
        }
    }
    if let Some(all) = all {
        return all;
    }
    // too large a history: the nearest writes alone
    let mut s = a.1;
    for _ in 0..16 {
        let Src::Val(x) = s else { break };
        let Some(old) = left_out(f, ei, a.0, x) else {
            break;
        };
        s = old;
    }
    vec![s]
}

/// The values the lanes `i` leaves out can hold for its operand `a` (see `old_sources`).
fn olds_of<'a>(olds: &'a HashMap<Val, Vec<Src>>, i: &Inst, a: &'a (Reg, Src)) -> &'a [Src] {
    i.dsts
        .iter()
        .find(|d| d.0 == a.0 && old_value(i, a))
        .and_then(|d| olds.get(&d.1))
        .map_or(std::slice::from_ref(&a.1), Vec::as_slice)
}

/// The values a code address may reach through any operand, old values included: a superset of
/// the values that hold one.
fn may_hold_code(f: &Func) -> Vec<bool> {
    let mut users = vec![Vec::new(); f.vals.len()];
    let mut may = vec![false; f.vals.len()];
    let mut work = Vec::new();
    let mut edge = |dst: Val, s: Src| match s {
        Src::Val(v) => users[v.0 as usize].push(dst),
        Src::CodeLo(_) | Src::CodeHi if !may[dst.0 as usize] => {
            may[dst.0 as usize] = true;
            work.push(dst);
        }
        _ => {}
    };
    for b in &f.blocks {
        for p in &b.phis {
            for a in &p.args {
                edge(p.dst, a.1);
            }
        }
        for i in &b.insts {
            for (_, dst) in &i.dsts {
                for s in i.srcs.iter().flatten().chain(i.imps.iter().map(|a| &a.1)) {
                    edge(*dst, *s);
                }
            }
        }
    }
    while let Some(v) = work.pop() {
        for &u in &users[v.0 as usize] {
            if !may[u.0 as usize] {
                may[u.0 as usize] = true;
                work.push(u);
            }
        }
    }
    may
}

/// Every lane of the mask pair `e` is a lane of `of`: `e` is `of` narrowed by compares and
/// mask ANDs, or a union or difference of such masks. A pair met again on the way is assumed to hold: each
/// cycle goes through a loop phi whose other inputs are checked.
fn lanes_within(f: &Func, e: Exec, of: Exec, seen: &mut Vec<Exec>) -> bool {
    if e == of || full_exec(of) || e == (Src::Const(0), Src::Const(0)) || seen.contains(&e) {
        return true;
    }
    if seen.len() >= 64 {
        return false;
    }
    if e == (Src::Const(0), Src::Const(u32::MAX)) && of.1 == e.1 {
        return true;
    }
    if let (Src::Val(lo), Src::Const(u32::MAX)) = e {
        seen.push(e);
        let held = of.1 == e.1 && lanes_within32(f, lo, of, seen);
        seen.pop();
        return held;
    }
    let (Src::Val(lo), Src::Val(hi)) = e else {
        return false;
    };
    seen.push(e);
    let held = match (f.vals[lo.0 as usize].def, f.vals[hi.0 as usize].def) {
        (ValDef::Phi { block, index }, ValDef::Phi { block: b, index: h }) if b == block => {
            let phis = &f.blocks[block].phis;
            // an input of an earlier turn would be a part of an earlier `of`
            settled(f, of, block)
                && phis[index].args.iter().all(|&(pred, lo)| {
                    phis[h].args.iter().any(|&(p, hi)| {
                        p == pred && lanes_within(f, (restored(f, lo), restored(f, hi)), of, seen)
                    })
                })
        }
        (ValDef::Inst { block, index }, ValDef::Inst { block: b, index: h })
            if (b, h) == (block, index) =>
        {
            let i = &f.blocks[block].insts[index];
            let at = |v: Val| i.dsts.iter().position(|d| d.1 == v);
            let name = i.instr.name();
            let pair = |n: usize, seen: &mut Vec<Exec>| {
                i.srcs.get(n).is_some_and(|s| match s[..] {
                    [lo, hi] => lanes_within(f, (restored(f, lo), restored(f, hi)), of, seen),
                    _ => false,
                })
            };
            let exec =
                |seen: &mut Vec<Exec>| exec_src(f, i).is_some_and(|e| lanes_within(f, e, of, seen));
            // the dwords of the new EXEC: the first results of a mask operation, the ones
            // after the saved EXEC of a `*_saveexec`
            let first = if name.contains("_saveexec_") { 2 } else { 0 };
            if i.instr.wave32 {
                false
            } else if name.starts_with("v_cmpx_") {
                exec(seen)
            } else if (at(lo), at(hi)) != (Some(first), Some(first + 1)) {
                false
            } else {
                match name {
                    "s_and_b64" => pair(0, seen) || pair(1, seen),
                    "s_andn2_b64" => pair(0, seen),
                    "s_or_b64" | "s_xor_b64" => pair(0, seen) && pair(1, seen),
                    "s_and_saveexec_b64" => exec(seen) || pair(0, seen),
                    // the source without the old EXEC's lanes
                    "s_andn2_saveexec_b64" => pair(0, seen),
                    _ => false,
                }
            }
        }
        _ => false,
    };
    seen.pop();
    held
}

/// `lanes_within` for a wave32 mask: one dword, the high half of `of` being a constant.
fn lanes_within32(f: &Func, lo: Val, of: Exec, seen: &mut Vec<Exec>) -> bool {
    let mut mask = |s: Src| lanes_within(f, (restored(f, s), Src::Const(u32::MAX)), of, &mut *seen);
    match f.vals[lo.0 as usize].def {
        ValDef::Arg => false,
        // an input of an earlier turn would be a part of an earlier `of`
        ValDef::Phi { block, index } => {
            settled(f, of, block) && f.blocks[block].phis[index].args.iter().all(|a| mask(a.1))
        }
        ValDef::Inst { block, index } => {
            let i = &f.blocks[block].insts[index];
            if !i.instr.wave32 {
                return false;
            }
            let name = i.instr.name();
            let at = i.dsts.iter().position(|d| d.1 == lo);
            if name.starts_with("v_cmpx_") {
                return exec_src(f, i).is_some_and(|e| mask(e.0));
            }
            // the mask itself, not the SCC; a `*_saveexec` saves the old EXEC first
            if at != Some(usize::from(name.contains("_saveexec_"))) {
                return false;
            }
            let mut src = |n: usize| match i.srcs.get(n).map(Vec::as_slice) {
                Some(&[s]) => mask(s),
                _ => false,
            };
            match name {
                "s_and_b32" => src(0) || src(1),
                "s_andn2_b32" | "s_andn2_saveexec_b32" => src(0),
                "s_or_b32" | "s_xor_b32" => src(0) && src(1),
                "s_and_saveexec_b32" => src(0) || exec_src(f, i).is_some_and(|e| mask(e.0)),
                _ => false,
            }
        }
    }
}

/// What `discard_old` computes once per EXEC domain instead of once per value that reaches
/// a reader of it: the same pair, the same answer (`f` does not change meanwhile). The
/// searches of one value start with an empty `seen`, so a result is the same for every
/// value that asks it.
#[derive(Default)]
struct ExecMemo {
    /// The EXEC each instruction runs under, by block and index.
    exec: HashMap<(usize, usize), Option<Exec>>,
    lineage: HashMap<Option<Exec>, Lineage>,
    within: HashMap<(Exec, Exec), bool>,
    /// The EXEC of an instruction that writes whole registers, by block and index.
    whole: HashMap<(usize, usize), Option<Exec>>,
    settled: HashMap<(Exec, usize), bool>,
    /// Lineages and `lanes_within` searches actually run: bounded by the distinct EXECs
    /// read, whatever the number of values.
    lineages_built: usize,
    searches_run: usize,
}

/// A discarded inactive value must never be observed after EXEC widens. Follow phi
/// readers as well: a join can preserve the value until a later vector instruction.
/// A later whole write covers the value in its own lanes: a reader within that write's
/// EXEC sees the new value, not the discarded one. The cover is lost across a phi where
/// its EXEC could be computed again.
fn discard_old_with(f: &Func, memo: &mut ExecMemo) -> Vec<bool> {
    let readers = readers_of(f);
    (0..f.vals.len())
        .map(|n| unread(f, &readers, memo, Val(n as u32), None))
        .collect()
}

enum Reader {
    Inst(usize, usize),
    Phi(usize, Val),
    Old(usize, usize, Val),
    Term,
}

/// Everything that reads each value, by value.
fn readers_of(f: &Func) -> Vec<Vec<Reader>> {
    let mut readers: Vec<Vec<Reader>> = (0..f.vals.len()).map(|_| Vec::new()).collect();
    let mut add = |s: Src, reader| {
        if let Src::Val(v) = s {
            readers[v.0 as usize].push(reader);
        }
    };
    for (b, block) in f.blocks.iter().enumerate() {
        for p in &block.phis {
            for (_, s) in &p.args {
                add(*s, Reader::Phi(b, p.dst));
            }
        }
        for (k, i) in block.insts.iter().enumerate() {
            for s in i.srcs.iter().flatten() {
                add(*s, Reader::Inst(b, k));
            }
            for a in &i.imps {
                if old_value(i, a) {
                    // A preserved lane can travel through more writes before being read.
                    let dst = i.dsts.iter().find(|d| d.0 == a.0).unwrap().1;
                    add(a.1, Reader::Old(b, k, dst));
                } else {
                    add(a.1, Reader::Inst(b, k));
                }
            }
        }
        if let Term::Branch { cond, .. } = &block.term {
            for (_, s) in cond {
                add(*s, Reader::Term);
            }
        }
    }
    readers
}

/// Lanes of a register that hold a value nothing may read: those a vector instruction of
/// `at` (block, index) wrote under `exec`, seen past the phis of the blocks `crossed`.
struct Stale<'a> {
    exec: Exec,
    at: (usize, usize),
    crossed: &'a [usize],
}

/// No instruction reads a lane that the one defining `v` left out (`stale`: that it left out
/// and that is one of the stale ones), through copies of the old value and phis.
fn unread(
    f: &Func,
    readers: &[Vec<Reader>],
    memo: &mut ExecMemo,
    v: Val,
    stale: Option<&Stale>,
) -> bool {
    let inst = |b: usize, k: usize| &f.blocks[b].insts[k];
    let ValDef::Inst { block, index } = f.vals[v.0 as usize].def else {
        return false;
    };
    let produced = *memo
        .exec
        .entry((block, index))
        .or_insert_with(|| exec_src(f, inst(block, index)));
    // the values that may hold a discarded lane, with the writes that covered some
    // its own lanes first: past a phi where its mask can be computed again, they are unknown
    let first = produced.into_iter().collect();
    let mut pending: Vec<(Val, Vec<Exec>)> = vec![(v, first)];
    let mut queued: HashSet<(Val, Vec<Exec>)> = HashSet::default();
    queued.insert(pending[0].clone());
    // the writes that ended every stale lane, and the phis met on the way
    let mut ended: Vec<Exec> = Vec::new();
    let mut joins: Vec<usize> = Vec::new();
    let mut k = 0;
    let mut found = Vec::new();
    loop {
        pending.append(&mut found);
        let Some((v, covers)) = pending.get(k) else {
            break;
        };
        let v = *v;
        k += 1;
        if k > 1024 {
            return false;
        }
        for reader in &readers[v.0 as usize] {
            let next = match *reader {
                Reader::Inst(b, k) => {
                    let read = *memo
                        .exec
                        .entry((b, k))
                        .or_insert_with(|| exec_src(f, inst(b, k)));
                    let ExecMemo {
                        lineage: lineages,
                        within,
                        lineages_built,
                        searches_run,
                        ..
                    } = &mut *memo;
                    let ex = lineages.entry(read).or_insert_with(|| {
                        *lineages_built += 1;
                        lineage(f, read)
                    });
                    if produced.is_some()
                        && !covers.iter().any(|&c| {
                            ex.within(Some(c))
                                || read.is_some_and(|e| {
                                    *within.entry((e, c)).or_insert_with(|| {
                                        *searches_run += 1;
                                        lanes_within(f, e, c, &mut Vec::new())
                                    })
                                })
                        })
                    {
                        return false;
                    }
                    continue;
                }
                Reader::Phi(b, v) => {
                    if !joins.contains(&b) {
                        joins.push(b);
                    }
                    let mut kept = covers.clone();
                    kept.retain(|&c| {
                        *memo
                            .settled
                            .entry((c, b))
                            .or_insert_with(|| settled(f, c, b))
                    });
                    (v, kept)
                }
                Reader::Old(b, k, v) => {
                    let i = inst(b, k);
                    let mut kept = covers.clone();
                    let whole = *memo
                        .whole
                        .entry((b, k))
                        .or_insert_with(|| exec_src(f, i).filter(|_| whole_write(i)));
                    if let Some(e) = whole {
                        if stale.is_some_and(|s| {
                            computed_above(f, e, s.at)
                                && *memo.within.entry((s.exec, e)).or_insert_with(|| {
                                    memo.searches_run += 1;
                                    lanes_within(f, s.exec, e, &mut Vec::new())
                                })
                        }) {
                            ended.push(e);
                            continue;
                        }
                        if !kept.contains(&e) {
                            kept.push(e);
                        }
                    }
                    (v, kept)
                }
                Reader::Term => return false,
            };
            if queued.insert(next.clone()) {
                found.push(next);
            }
        }
    }
    // The mask of a write that ended the stale lanes is still the one they were a part of:
    // it is computed above their write and above every phi between the two.
    let crossed = stale.map_or(&[][..], |s| s.crossed);
    ended
        .iter()
        .all(|&e| joins.iter().chain(crossed).all(|&b| settled(f, e, b)))
}

/// The EXEC `i` runs under, each half named by the value it was saved or restored from.
fn exec_src(f: &Func, i: &Inst) -> Option<Exec> {
    let lo = i.imps.iter().find(|a| a.0 == Reg::ExecLo)?.1;
    let hi = if i.instr.wave32 {
        Src::Const(u32::MAX)
    } else {
        i.imps
            .iter()
            .find(|a| a.0 == Reg::ExecHi)
            .map_or(Src::Undef, |a| a.1)
    };
    Some((restored(f, lo), restored(f, hi)))
}

/// The value a mask dword is equal to by copies: `s_mov`, the dwords a `*_saveexec` saves,
/// and phis whose every input is one value through those. The definition of the result
/// dominates the source's, so it cannot be computed again while the source is live.
fn restored(f: &Func, mut s: Src) -> Src {
    // Copies first, so that a value and its saved copy resolve alike even when the walk
    // below stops at a phi whose inputs differ. The source dominates the copy.
    for _ in 0..64 {
        let Src::Val(v) = s else { break };
        let ValDef::Inst { block, index } = f.vals[v.0 as usize].def else {
            break;
        };
        match copied(&f.blocks[block].insts[index], v) {
            Some(y) => s = y,
            None => break,
        }
    }
    // every value met through copies and phis, each once: they equal the one source behind them
    let mut seen = [s; 64];
    let (mut len, mut k) = (1, 0);
    let mut origin = None;
    while k < len {
        let x = seen[k];
        k += 1;
        let mut follow = |y: Src| {
            if !seen[..len].contains(&y) {
                if len == seen.len() {
                    return false;
                }
                seen[len] = y;
                len += 1;
            }
            true
        };
        let behind = match x {
            Src::Val(v) => match f.vals[v.0 as usize].def {
                ValDef::Arg => false,
                ValDef::Phi { block, index } => {
                    if !f.blocks[block].phis[index].args.iter().all(|a| follow(a.1)) {
                        return s;
                    }
                    true
                }
                ValDef::Inst { block, index } => match copied(&f.blocks[block].insts[index], v) {
                    Some(y) if follow(y) => true,
                    Some(_) => return s,
                    None => false,
                },
            },
            _ => false,
        };
        if !behind && origin.replace(x).is_some() {
            return s;
        }
    }
    origin.unwrap_or(s)
}

/// The value `v`, a result of `i`, is a copy of: an `s_mov`'s source or the mask dword a
/// `*_saveexec` saves.
fn copied(i: &Inst, v: Val) -> Option<Src> {
    let dst = i.dsts.iter().position(|d| d.1 == v)?;
    let name = i.instr.name();
    if matches!(name, "s_mov_b32" | "s_mov_b64") {
        return i.srcs.first()?.get(dst).copied();
    }
    if !name.contains("_saveexec_") || dst >= if i.instr.wave32 { 1 } else { 2 } {
        return None;
    }
    let half = if dst == 0 { Reg::ExecLo } else { Reg::ExecHi };
    i.imps.iter().find(|a| a.0 == half).map(|a| a.1)
}

fn plain(i: &Inst) -> bool {
    i.instr.dpp.is_none() && i.instr.sdwa.is_none() && i.instr.mods == Mods::default()
}

/// The `v_cmpx` limit on one value, when `i` is `v_cmpx_<rel>_<i32|u32>` against a constant.
fn cmpx_limit(i: &Inst) -> Option<Limit> {
    if !plain(i) {
        return None;
    }
    let rest = i.instr.name().strip_prefix("v_cmpx_")?;
    let (rel, ty) = rest.split_once('_')?;
    let signed = match ty {
        "i32" => true,
        "u32" => false,
        _ => return None,
    };
    let rel = match rel {
        "lt" => Rel::Lt,
        "le" => Rel::Le,
        "gt" => Rel::Gt,
        "ge" => Rel::Ge,
        "eq" => Rel::Eq,
        "ne" => Rel::Ne,
        _ => return None,
    };
    let (a, b) = (*i.srcs.first()?.first()?, *i.srcs.get(1)?.first()?);
    let (val, rel, k) = match (a, b) {
        (Src::Val(v), Src::Const(k)) => (v, rel, k),
        // `k < v` is `v > k`
        (Src::Const(k), Src::Val(v)) => (
            v,
            match rel {
                Rel::Lt => Rel::Gt,
                Rel::Le => Rel::Ge,
                Rel::Gt => Rel::Lt,
                Rel::Ge => Rel::Le,
                Rel::Eq => Rel::Eq,
                Rel::Ne => Rel::Ne,
            },
            k,
        ),
        _ => return None,
    };
    Some(Limit {
        val,
        rel,
        k,
        signed,
    })
}

/// The `v_cmpx` chain behind an EXEC pair. A half alone proves neither a shared
/// definition nor a full wave: scalar writes to EXEC_HI must change the domain too.
pub(super) fn lineage(f: &Func, exec: Option<Exec>) -> Lineage {
    let mut l = Lineage::default();
    let mut cur = exec;
    while let Some(e) = cur {
        if full_exec(e) {
            l.all = true;
            break;
        }
        if l.anc.contains(&e) || l.anc.len() >= 16 {
            break;
        }
        l.anc.push(e);
        cur = None;
        let (Src::Val(lo), hi) = e else { break };
        if let ValDef::Inst { block, index } = f.vals[lo.0 as usize].def {
            let i = &f.blocks[block].insts[index];
            // Only matching halves of this compare inherit its limit and input EXEC.
            if i.dsts.contains(&(Reg::ExecLo, lo))
                && (i.instr.wave32
                    || i.dsts
                        .iter()
                        .any(|d| d.0 == Reg::ExecHi && Src::Val(d.1) == hi))
            {
                // any compare only clears lanes; some also bound a value
                if i.instr.name().starts_with("v_cmpx_") {
                    l.limits.extend(cmpx_limit(i));
                    cur = exec_src(f, i);
                } else if i.instr.name().starts_with("s_and_saveexec_") {
                    // the new EXEC is the mask ANDed with the old one
                    cur = exec_src(f, i);
                } else if i.instr.name().starts_with("s_andn2_b") {
                    // lanes are only taken out of the first operand
                    cur = match i.srcs.first().map(Vec::as_slice) {
                        Some(&[lo]) if i.instr.wave32 => {
                            Some((restored(f, lo), Src::Const(u32::MAX)))
                        }
                        Some(&[lo, hi]) => Some((restored(f, lo), restored(f, hi))),
                        _ => None,
                    };
                }
            }
        }
    }
    l
}

impl Lineage {
    /// Every lane of this EXEC is a lane of `producer`'s EXEC (so a value it wrote is the one
    /// these lanes see).
    pub(super) fn within(&self, producer: Option<Exec>) -> bool {
        producer.is_none_or(|e| full_exec(e) || self.anc.contains(&e))
    }
}

/// Inclusive unsigned bounds of a value for the lanes of `ex`: `bounds` plus the vector
/// instructions a lane index or a table offset is built of, narrowed by the `v_cmpx` limits.
pub(super) fn vbounds(f: &Func, s: Src, ex: &Lineage, depth: u32) -> Option<(u32, u32)> {
    if let Src::Const(k) = s {
        return Some((k, k));
    }
    let Src::Val(v) = s else { return None };
    if depth > 16 {
        return None;
    }
    let natural = match f.vals[v.0 as usize].def {
        ValDef::Inst { block, index } => {
            let i = &f.blocks[block].insts[index];
            let produced = exec_src(f, i);
            if i.dsts.iter().all(|d| d.1 != v) {
                return None;
            }
            if produced.is_none() {
                bounds(f, s, 0)
            } else if ex.within(produced) {
                vector_bounds(f, i, v, ex, depth)
            } else {
                None
            }
        }
        _ => bounds(f, s, 0),
    };
    let mut r = natural;
    // a `!=` only trims an end of the range the other limits left, so it goes last
    let of = |l: &&Limit| l.val == v;
    let ne = |l: &&Limit| matches!(l.rel, Rel::Ne);
    for l in (ex.limits.iter().filter(of).filter(|l| !ne(l)))
        .chain(ex.limits.iter().filter(of).filter(ne))
    {
        // a signed compare is an unsigned one only on non-negative values
        let (lo, hi) = r.or(if l.signed { None } else { Some((0, u32::MAX)) })?;
        if l.signed && (hi >= 1 << 31 || l.k >= 1 << 31) {
            return None;
        }
        r = Some(match l.rel {
            Rel::Lt => (lo, hi.min(l.k.checked_sub(1)?)),
            Rel::Le => (lo, hi.min(l.k)),
            Rel::Gt => (lo.max(l.k.checked_add(1)?), hi),
            Rel::Ge => (lo.max(l.k), hi),
            Rel::Eq => (lo.max(l.k), hi.min(l.k)),
            // a range only loses an end it holds
            Rel::Ne if lo == l.k => (lo.checked_add(1)?, hi),
            Rel::Ne if hi == l.k => (lo, hi.checked_sub(1)?),
            Rel::Ne => (lo, hi),
        })
        .filter(|(a, b)| a <= b);
        r?;
    }
    r
}

/// Inclusive bounds of a float value for the lanes of `ex`: constants, the UNORM channels of a
/// `tbuffer_load_format` (0..=1, whatever the loaded texel) and a plain `v_fma_f32` of such
/// values. Interval arithmetic in f64 (a product of two f32 is exact there).
fn fbounds(f: &Func, s: Src, ex: &Lineage, depth: u32) -> Option<(f64, f64)> {
    if depth > 16 {
        return None;
    }
    if let Src::Const(k) = s {
        let x = f64::from(f32::from_bits(k));
        return x.is_finite().then_some((x, x));
    }
    let Src::Val(v) = s else { return None };
    let ValDef::Inst { block, index } = f.vals[v.0 as usize].def else {
        return None;
    };
    let i = &f.blocks[block].insts[index];
    if i.dsts.iter().all(|d| d.1 != v)
        || i.instr.dpp.is_some()
        || i.instr.sdwa.is_some()
        || i.instr.mods != Mods::default()
        || !exec_src(f, i).is_none_or(|e| ex.within(Some(e)))
    {
        return None;
    }
    let name = i.instr.name();
    if name.starts_with("tbuffer_load_format_") && !name.contains("_d16_") {
        // the unified format field, as the lowering reads it (value 1, not printed, is 8 UNORM)
        let unorm = match crate::shader::gfx10::UFMT.get(usize::from(i.instr.mem.format)) {
            Some(&"") => i.instr.mem.format == 1,
            Some(n) => n.ends_with("_UNORM"),
            None => false,
        };
        return unorm.then_some((0.0, 1.0));
    }
    if name == "v_fma_f32" {
        let op = |k: usize| fbounds(f, *i.srcs.get(k)?.first()?, ex, depth + 1);
        let (a, b, c) = (op(0)?, op(1)?, op(2)?);
        let products = [a.0 * b.0, a.0 * b.1, a.1 * b.0, a.1 * b.1];
        let lo = products.iter().copied().fold(f64::INFINITY, f64::min) + c.0;
        let hi = products.iter().copied().fold(f64::NEG_INFINITY, f64::max) + c.1;
        return (lo.is_finite() && hi.is_finite()).then_some((lo, hi));
    }
    None
}

fn vector_bounds(f: &Func, i: &Inst, v: Val, ex: &Lineage, depth: u32) -> Option<(u32, u32)> {
    if i.instr.dpp.is_some() || i.instr.mods != Mods::default() {
        return None;
    }
    let dst = i.dsts.iter().position(|d| d.1 == v)?;
    let name = i.instr.name();
    let src = |a: usize, b: usize| i.srcs.get(a)?.get(b).copied();
    let sub = |s: Src| vbounds(f, s, ex, depth + 1);
    // An SDWA operand is its selected byte or word, zero-extended; only plain 32-bit results
    // of the integer ops below are bounded (a partial destination keeps old bits).
    let sd = i.instr.sdwa;
    if let Some(sd) = sd {
        let plain = matches!(
            name,
            "v_lshlrev_b32" | "v_lshrrev_b32" | "v_and_b32" | "v_add_nc_u32"
        ) && dst == 0
            && sd.dst_sel == 6
            && sd.src0_sel == 6
            && sd.src1_sel <= 6
            && !sd.clamp
            && sd.omod == 0
            && !(sd.src0_sext || sd.src0_neg || sd.src0_abs)
            && !(sd.src1_sext || sd.src1_neg || sd.src1_abs);
        if !plain {
            return None;
        }
    }
    // the second operand's bounds after the SDWA selection (any value's byte is below 256)
    let sub1 = |s: Src| -> Option<(u32, u32)> {
        let sel = sd.map_or(6, |d| d.src1_sel);
        let (pos, mask) = match sel {
            0..=3 => (8 * u32::from(sel), 0xffu32),
            4 | 5 => (16 * u32::from(sel - 4), 0xffff),
            _ => return sub(s),
        };
        Some(match sub(s) {
            Some((lo, hi)) if pos == 0 && hi <= mask => (lo, hi),
            _ => (0, mask),
        })
    };
    if name.starts_with("v_mbcnt_lo_u32") && dst == 0 && src(0, 0) == Some(Src::Const(u32::MAX)) {
        let (a, b) = sub(src(1, 0)?)?;
        return Some((a, b.checked_add(32)?));
    }
    if name.starts_with("v_mbcnt_hi_u32") && dst == 0 && src(0, 0) == Some(Src::Const(u32::MAX)) {
        let (a, b) = sub(src(1, 0)?)?;
        return Some((a, b.checked_add(31)?));
    }
    match name {
        // the median is monotone in each operand; an unbounded unsigned one spans 0..=MAX, and a
        // signed one only matters through two constant limits that are non-negative
        "v_med3_u32" | "v_med3_i32" if dst == 0 => {
            let med = |x: u32, y: u32, z: u32| x.min(y).max(x.max(y).min(z));
            let signed = name == "v_med3_i32";
            let ops = [src(0, 0)?, src(1, 0)?, src(2, 0)?]
                .map(|s| sub(s).filter(|b| !signed || b.1 < 1 << 31));
            if let [Some(a), Some(b), Some(c)] = ops {
                return Some((med(a.0, b.0, c.0), med(a.1, b.1, c.1)));
            }
            return match ops {
                [None, Some(b), Some(c)] if b.0 == b.1 && c.0 == c.1 => {
                    Some((b.0.min(c.0), b.0.max(c.0)))
                }
                _ => None,
            };
        }
        "v_lshl_add_u32" if dst == 0 => {
            let Src::Const(k) = src(1, 0)? else {
                return None;
            };
            let (a, b) = sub(src(0, 0)?)?;
            let (c, d) = sub(src(2, 0)?)?;
            let k = k & 31;
            if b.checked_shl(k)? >> k != b {
                return None;
            }
            return Some(((a << k).checked_add(c)?, (b << k).checked_add(d)?));
        }
        // the width is the low five bits of the third operand
        "v_bfe_u32" if dst == 0 => {
            let Src::Const(width) = src(2, 0)? else {
                return None;
            };
            return field(width & 31);
        }
        // the low 32 bits of the product of both operands' low 24 bits, when it cannot wrap
        "v_mul_u32_u24" if dst == 0 => {
            let (value, k) = match (src(0, 0)?, src(1, 0)?) {
                (v, Src::Const(k)) | (Src::Const(k), v) => (v, k & 0xff_ffff),
                _ => return None,
            };
            let (lo, hi) = sub(value)?;
            let (lo, hi) = if hi > 0xff_ffff {
                (0, 0xff_ffff)
            } else {
                (lo, hi)
            };
            return Some((lo.checked_mul(k)?, hi.checked_mul(k)?));
        }
        // truncation toward zero of a float with a proved range (the margin absorbs the
        // rounding of the interval arithmetic)
        "v_cvt_u32_f32" if dst == 0 => {
            let (a, b) = fbounds(f, src(0, 0)?, ex, depth + 1)?;
            let (a, b) = ((a - 1e-3).max(0.0), (b + 1e-3).max(0.0));
            return (b < 4_294_967_000.0).then_some((a.floor() as u32, b.floor() as u32));
        }
        // `x - d * (x / d)` with the quotient taken by a multiply-high: the remainder
        "v_sub_nc_u32" if dst == 0 => {
            let d = remainder_of(f, i, ex)?;
            return Some((0, d - 1));
        }
        "v_cndmask_b32" if dst == 0 => {
            let (a, b) = sub(src(0, 0)?)?;
            let (c, d) = sub(src(1, 0)?)?;
            return Some((a.min(c), b.max(d)));
        }
        _ => {}
    }
    // v_<op>rev: the shift count is the first operand
    let Src::Const(k) = src(0, 0)? else {
        return match name {
            "v_mov_b32" => sub(src(0, 0)?),
            _ => None,
        };
    };
    match name {
        "v_mov_b32" => Some((k, k)),
        "v_ashrrev_i32" if dst == 0 && k & 31 == 31 => {
            let (_, hi) = sub(src(1, 0)?)?;
            (hi < 1 << 31).then_some((0, 0))
        }
        "v_lshlrev_b32" if dst == 0 => {
            let (a, b) = sub1(src(1, 0)?)?;
            let k = k & 31;
            (b.checked_shl(k)? >> k == b).then_some((a << k, b << k))
        }
        "v_lshrrev_b32" if dst == 0 => {
            let (a, b) = sub1(src(1, 0)?)?;
            Some((a >> (k & 31), b >> (k & 31)))
        }
        // a dword index sign-extended and scaled: the halves are bounded apart
        "v_lshlrev_b64" if dst < 2 && k & 63 < 32 => {
            let k = k & 63;
            let (a, b) = sub(src(1, 0)?)?;
            if sub(src(1, 1)?)? != (0, 0) || b.checked_shl(k)? >> k != b {
                return None;
            }
            Some(if dst == 0 { (a << k, b << k) } else { (0, 0) })
        }
        "v_add_nc_u32" if dst == 0 => {
            let (a, b) = sub1(src(1, 0)?)?;
            Some((a.checked_add(k)?, b.checked_add(k)?))
        }
        "v_and_b32" if dst == 0 => {
            let hi = sub1(src(1, 0)?).map_or(k, |b| b.1.min(k));
            Some((0, hi))
        }
        _ => None,
    }
}

/// The divisor `d` when `i` is `v_sub_nc_u32 x, d * q` and `q = floor(x / d)` for every `x`:
/// `q` is `v_mul_hi_u32(magic, x)` shifted right by `s`, `d * q` a sum of shifts and constant
/// products of `q` alone, and `magic` a reciprocal that is exact over all 32-bit `x`
/// (`d * magic >= 2^(32+s)` and `(d * magic - 2^(32+s)) * (2^32 - 1) < 2^(32+s)`).
/// Every value is read by the lanes of `ex` as the one the instruction used.
fn remainder_of(f: &Func, i: &Inst, ex: &Lineage) -> Option<u32> {
    let x = *i.srcs.first()?.first()?;
    let m = *i.srcs.get(1)?.first()?;
    let Src::Val(_) = x else { return None };
    // a plain vector instruction whose lanes include those of `ex`
    let node = |s: Src| -> Option<&Inst> {
        let (n, k) = def_of(f, s)?;
        (k == 0 && plain(n) && n.dsts.len() == 1 && ex.within(exec_src(f, n))).then_some(n)
    };
    let operand = |n: &Inst, k: usize| n.srcs.get(k)?.first().copied();
    // coefficient of `q` in `s`: how many `q` it sums
    fn coef(
        s: Src,
        q: Src,
        node: &dyn Fn(Src) -> Option<(String, Vec<Option<Src>>)>,
        depth: u32,
    ) -> Option<u64> {
        if s == q {
            return Some(1);
        }
        if s == Src::Const(0) {
            return Some(0);
        }
        if depth > 6 {
            return None;
        }
        let (name, ops) = node(s)?;
        let c = |k: usize| coef((*ops.get(k)?)?, q, node, depth + 1);
        let k = |k: usize| match (*ops.get(k)?)? {
            Src::Const(v) => Some(u64::from(v)),
            _ => None,
        };
        let r = match name.as_str() {
            "v_lshlrev_b32" => c(1)? << (k(0)? & 31),
            "v_lshl_add_u32" => (c(0)? << (k(1)? & 31)) + c(2)?,
            "v_add_nc_u32" => c(0)? + c(1)?,
            "v_mul_lo_u32" => match (k(0), k(1)) {
                (Some(m), None) => c(1)? * m,
                (None, Some(m)) => c(0)? * m,
                _ => return None,
            },
            _ => return None,
        };
        (r <= u64::from(u32::MAX)).then_some(r)
    }
    let view = |s: Src| -> Option<(String, Vec<Option<Src>>)> {
        let n = node(s)?;
        let ops = (0..n.srcs.len()).map(|k| operand(n, k)).collect();
        Some((n.instr.name().to_string(), ops))
    };
    // the quotient is the one leaf of the product that is not a shift or an add
    let mut q = None;
    let mut work = vec![(m, 0u32)];
    while let Some((s, depth)) = work.pop() {
        if s == Src::Const(0) {
            continue;
        }
        let shaped = view(s).filter(|(n, _)| {
            matches!(
                n.as_str(),
                "v_lshlrev_b32" | "v_lshl_add_u32" | "v_add_nc_u32" | "v_mul_lo_u32"
            )
        });
        let Some((name, ops)) = shaped.filter(|_| depth < 6) else {
            if q.is_some_and(|q| q != s) {
                return None;
            }
            q = Some(s);
            continue;
        };
        let pick: &[usize] = match name.as_str() {
            "v_lshlrev_b32" => &[1],
            "v_lshl_add_u32" => &[0, 2],
            "v_add_nc_u32" => &[0, 1],
            _ => &[0, 1],
        };
        for &k in pick {
            if let Some(o) = ops.get(k).copied().flatten() {
                if !matches!(o, Src::Const(_)) || name != "v_mul_lo_u32" {
                    work.push((o, depth + 1));
                }
            }
        }
    }
    let q = q?;
    let d = coef(m, q, &view, 0)?;
    if d == 0 || d > u64::from(u32::MAX) {
        return None;
    }
    // q = (mulhi >> shift)
    let (shift, hi) = match node(q) {
        Some(n) if n.instr.name() == "v_lshrrev_b32" => match operand(n, 0)? {
            Src::Const(k) => (u64::from(k & 31), operand(n, 1)?),
            _ => return None,
        },
        _ => (0, q),
    };
    let mh = node(hi)?;
    if mh.instr.name() != "v_mul_hi_u32" {
        return None;
    }
    let magic = match (operand(mh, 0)?, operand(mh, 1)?) {
        (Src::Const(k), y) | (y, Src::Const(k)) if y == x => u128::from(k),
        _ => return None,
    };
    let total = 1u128 << (32 + shift);
    let e = (magic * u128::from(d)).checked_sub(total)?;
    (e * u128::from(u32::MAX) < total).then_some(d as u32)
}

/// The definition of a scalar value: the instruction, and which of its results it is.
fn def_of(f: &Func, s: Src) -> Option<(&Inst, usize)> {
    let Src::Val(v) = s else { return None };
    let ValDef::Inst { block, index } = f.vals[v.0 as usize].def else {
        return None;
    };
    let i = &f.blocks[block].insts[index];
    Some((i, i.dsts.iter().position(|d| d.1 == v)?))
}

/// `s` is the sign of `lo`: `ashr lo, 31`, scalar or vector.
fn sign_of(f: &Func, s: Src, lo: Src) -> bool {
    def_of(f, s).is_some_and(|(j, d)| {
        let (value, shift) = match j.instr.name() {
            "s_ashr_i32" => (0, 1),
            "v_ashrrev_i32" => (1, 0),
            _ => return false,
        };
        let src = |n: usize| j.srcs.get(n).and_then(|d| d.first()).copied();
        d == 0
            && j.instr.mods == Mods::default()
            && src(value) == Some(lo)
            && src(shift) == Some(Src::Const(31))
    })
}

/// `high` is the sign half of the offset `low`: its `ashr 31`, or the other result of the
/// 64-bit shift of a sign-extended index that produced `low`.
fn sign_half(f: &Func, low: Src, high: Src) -> bool {
    if sign_of(f, high, low) {
        return true;
    }
    let (Some((a, 0)), Some((b, 1))) = (def_of(f, low), def_of(f, high)) else {
        return false;
    };
    let value = match a.instr.name() {
        "s_lshl_b64" => 0,
        "v_lshlrev_b64" => 1,
        _ => return false,
    };
    std::ptr::eq(a, b)
        && a.instr.mods == Mods::default()
        && matches!(a.srcs.get(value).map(Vec::as_slice), Some(&[lo, hi]) if sign_of(f, hi, lo))
}

/// The high addend of the 64-bit address add whose low half is `add` is the sign half of the
/// very offset that low add takes: the two halves of one 64-bit offset, never of two.
fn offset_sign(f: &Func, add: &Inst, s: Src) -> bool {
    add.srcs.iter().take(2).filter_map(|d| d.first()).any(|&o| {
        sign_half(f, o, s)
            || (s == Src::Const(u32::MAX) && matches!(o, Src::Const(k) if k >= 1 << 31))
    })
}

/// The high addend of a scalar 64-bit address add is zero, or its offset's sign half.
fn zero_high(f: &Func, add: &Inst, s: Src) -> bool {
    bounds(f, s, 0) == Some((0, 0)) || offset_sign(f, add, s)
}

/// PC dwords are never ordinary integers. Low halves use a separate register bank
/// containing byte offsets into the program; high halves and carries stay symbolic.
#[derive(Clone, Copy, Debug)]
pub(super) enum CodeKind {
    Low(u32, u32),
    High,
    Carry,
}

pub(super) struct CodeValues {
    tainted: Vec<bool>,
    discard_old: Vec<bool>,
    /// By the destination value of an old operand: the values its left-out lanes can hold,
    /// when they differ from the operand itself.
    olds: HashMap<Val, Vec<Src>>,
    kinds: Vec<Option<CodeKind>>,
    /// The code addresses whose offset has no proof that it stays in the program image: a Low
    /// that only a load clamping its address may use, separate from the exact proofs.
    assumed: Vec<bool>,
    visited: Vec<bool>,
    /// The EXEC a vector instruction proved a value under: only its lanes hold it.
    vexec: Vec<Option<Exec>>,
}

/// A lane mask a vector add's carry goes to: VCC or an SGPR pair.
fn is_vcc(r: Reg) -> bool {
    matches!(r, Reg::VccLo | Reg::VccHi | Reg::S(_))
}

/// The bytes a global load reads and how many dwords it returns.
fn table_width(name: &str) -> Option<(i64, usize)> {
    Some(match name {
        "global_load_ubyte" => (1, 1),
        "global_load_ushort" => (2, 1),
        "global_load_dword" => (4, 1),
        "global_load_dwordx2" => (8, 2),
        "global_load_dwordx3" => (12, 3),
        "global_load_dwordx4" => (16, 4),
        _ => return None,
    })
}

/// A 32 or 16-bit global load: the VMEM read of the constant data (see `code_flat_load`).
fn is_table_read(i: &Inst) -> bool {
    i.instr.enc == Enc::Flat && table_width(i.instr.name()).is_some()
}

fn refusal(name: &str, at: usize, reason: &str) -> SpirvError {
    SpirvError::Unsupported(Unsupported {
        chunk: 9,
        op: format!("PC-relative {name} at +{at:#x}: {reason}"),
    })
}

impl CodeValues {
    pub(super) fn ignores_old(&self, i: &Inst, a: &(Reg, Src)) -> bool {
        old_value(i, a)
            && plain(i)
            && i.dsts.iter().find(|d| d.0 == a.0).is_some_and(|d| {
                self.discard_old
                    .get(d.1 .0 as usize)
                    .copied()
                    .unwrap_or(false)
            })
    }

    /// The operand to read for the old value `a` of `i` in the lanes it leaves out. Every value
    /// they can hold is in the one register variable, which code values never write, so any
    /// numeric one reads it; a code address among them is returned for the read to refuse.
    pub(super) fn old_read(&self, i: &Inst, a: &(Reg, Src)) -> Src {
        let all = self.olds_of(i, a);
        all.iter()
            .find(|s| self.has(**s))
            .or_else(|| all.iter().find(|s| matches!(s, Src::Val(_))))
            .or_else(|| all.first())
            .copied()
            .unwrap_or(a.1)
    }

    fn olds_of<'a>(&'a self, i: &Inst, a: &'a (Reg, Src)) -> &'a [Src] {
        olds_of(&self.olds, i, a)
    }

    pub(super) fn has(&self, s: Src) -> bool {
        match s {
            Src::CodeLo(_) | Src::CodeHi => true,
            Src::Val(v) => self.tainted.get(v.0 as usize).copied().unwrap_or(false),
            _ => false,
        }
    }

    /// An address built with an offset that is not proven in bounds (an index from the draw's
    /// data, a float conversion): a load through it clamps its address to the embedded data
    /// (`clamp_region`), so it reads what the console reads for every index inside it, and
    /// other embedded bytes for an index outside (undefined there).
    pub(super) fn assumed(&self, s: Src) -> bool {
        matches!(s, Src::Val(v) if self.assumed.get(v.0 as usize).copied().unwrap_or(false))
    }

    pub(super) fn kind(&self, s: Src) -> Option<CodeKind> {
        match s {
            Src::CodeLo(o) => Some(CodeKind::Low(o, o)),
            Src::CodeHi => Some(CodeKind::High),
            Src::Val(v) => self.kinds.get(v.0 as usize).copied().flatten(),
            _ => None,
        }
    }

    pub(super) fn new(f: &Func) -> R<Self> {
        let symbolic = |s: &Src| matches!(s, Src::CodeLo(_) | Src::CodeHi);
        if !f.blocks.iter().any(|b| {
            b.phis.iter().any(|p| p.args.iter().any(|a| symbolic(&a.1)))
                || b.insts.iter().any(|i| {
                    i.srcs
                        .iter()
                        .flatten()
                        .chain(i.imps.iter().map(|a| &a.1))
                        .any(symbolic)
                })
                || matches!(&b.term, Term::Branch { cond, .. } if cond.iter().any(|a| symbolic(&a.1)))
        }) {
            return Ok(Self {
                tainted: Vec::new(),
                discard_old: Vec::new(),
                olds: HashMap::default(),
                kinds: Vec::new(),
                assumed: Vec::new(),
                visited: Vec::new(),
                vexec: Vec::new(),
            });
        }
        let mut memo = ExecMemo::default();
        let mut this = Self {
            tainted: vec![false; f.vals.len()],
            discard_old: discard_old_with(f, &mut memo),
            olds: HashMap::default(),
            kinds: vec![None; f.vals.len()],
            assumed: vec![false; f.vals.len()],
            visited: vec![false; f.vals.len()],
            vexec: vec![None; f.vals.len()],
        };
        let may = may_hold_code(f);
        let mut unread_past = Unread {
            readers: readers_of(f),
            holders: Holders::new(f),
            memo,
        };
        let mut olds = HashMap::default();
        for i in f.blocks.iter().flat_map(|b| &b.insts) {
            for a in i.imps.iter().filter(|a| old_value(i, a)) {
                let all = old_sources(f, &may, i, a, &mut unread_past);
                if all != [a.1] {
                    let dst = i.dsts.iter().find(|d| d.0 == a.0).unwrap().1;
                    olds.insert(dst, all);
                }
            }
        }
        // Propagate provenance even through unsupported instructions. Otherwise a copy,
        // phi or SCC use could disguise a code address as an ordinary numeric operand.
        let ignored = |i: &Inst, a: &(Reg, Src)| {
            old_value(i, a)
                && plain(i)
                && i.dsts
                    .iter()
                    .find(|d| d.0 == a.0)
                    .is_some_and(|d| this.discard_old[d.1 .0 as usize])
        };
        let mut users = vec![Vec::new(); f.vals.len()];
        let mut work = Vec::new();
        let mut edges = |dst: Val, srcs: Vec<Src>| {
            for s in srcs {
                match s {
                    Src::Val(v) => users[v.0 as usize].push(dst),
                    Src::CodeLo(_) | Src::CodeHi if !this.tainted[dst.0 as usize] => {
                        this.tainted[dst.0 as usize] = true;
                        work.push(dst);
                    }
                    _ => {}
                }
            }
        };
        for b in &f.blocks {
            for p in &b.phis {
                edges(p.dst, p.args.iter().map(|a| a.1).collect());
            }
            for i in &b.insts {
                // A proven load consumes an address and produces numeric data.
                if i.instr.enc == Enc::Smem && i.instr.name().starts_with("s_load_dword") {
                    continue;
                }
                if is_table_read(i) {
                    // The address is consumed, but inactive destination lanes still survive.
                    for (_, dst) in &i.dsts {
                        edges(
                            *dst,
                            i.imps
                                .iter()
                                .filter(|a| old_value(i, a) && !ignored(i, a))
                                .flat_map(|a| olds_of(&olds, i, a).iter().copied())
                                .collect(),
                        );
                    }
                    continue;
                }
                for (_, dst) in &i.dsts {
                    edges(
                        *dst,
                        i.srcs
                            .iter()
                            .flatten()
                            .copied()
                            .chain(
                                i.imps
                                    .iter()
                                    .filter(|a| !ignored(i, a))
                                    .flat_map(|a| olds_of(&olds, i, a).iter().copied()),
                            )
                            .collect(),
                    );
                }
            }
        }
        this.olds = olds;
        while let Some(v) = work.pop() {
            for &u in &users[v.0 as usize] {
                if !this.tainted[u.0 as usize] {
                    this.tainted[u.0 as usize] = true;
                    work.push(u);
                }
            }
        }
        for n in 0..f.vals.len() {
            if this.tainted[n] {
                this.prove(f, Src::Val(Val(n as u32)), 0);
            }
        }
        let dead = this.dead_phis(f);
        for b in &f.blocks {
            for p in &b.phis {
                if this.has(Src::Val(p.dst))
                    && this.kind(Src::Val(p.dst)).is_none()
                    && !dead[p.dst.0 as usize]
                {
                    return Err(refusal(
                        "phi",
                        b.at,
                        "code address has mixed, cyclic or unproved incoming values",
                    ));
                }
            }
            for i in &b.insts {
                if !i
                    .srcs
                    .iter()
                    .flatten()
                    .copied()
                    .chain(
                        i.imps
                            .iter()
                            .filter(|a| !this.ignores_old(i, a))
                            .flat_map(|a| this.olds_of(i, a).iter().copied()),
                    )
                    .any(|s| this.has(s))
                {
                    continue;
                }
                if is_table_read(i) {
                    // the address is validated in code_load, high half included
                    continue;
                }
                if i.instr.enc == Enc::Smem && i.instr.name().starts_with("s_load_dword") {
                    if i.srcs.iter().skip(1).flatten().any(|s| this.has(*s))
                        || i.imps.iter().any(|a| this.has(a.1))
                    {
                        return Err(refusal(
                            i.instr.name(),
                            i.instr.at,
                            "a symbolic scalar offset has no proven unsigned bounds",
                        ));
                    }
                    // Validate the entire address in code_load, including its high half.
                    continue;
                }
                if i.dsts.is_empty()
                    || i.dsts
                        .iter()
                        .any(|(_, v)| this.has(Src::Val(*v)) && this.kind(Src::Val(*v)).is_none())
                {
                    return Err(refusal(i.instr.name(), i.instr.at,
                        "the program's own address outside a proven PC-relative construction; missing bounded scalar address proof"));
                }
            }
            if let Term::Branch { op, cond, .. } = &b.term {
                if cond.iter().any(|a| this.has(a.1)) {
                    return Err(refusal(
                        op,
                        b.at,
                        "a symbolic code address or carry controls a branch",
                    ));
                }
            }
        }
        Ok(this)
    }

    /// The phis with no proof that nothing reads but the old-value operands of proven vector
    /// instructions (the lanes EXEC leaves out) and other such phis: the translation never
    /// reads those operands of a code value.
    fn dead_phis(&self, f: &Func) -> Vec<bool> {
        let n = f.vals.len();
        let mut dead = vec![false; n];
        for b in &f.blocks {
            for p in &b.phis {
                let v = Src::Val(p.dst);
                dead[p.dst.0 as usize] = self.has(v) && self.kind(v).is_none();
            }
        }
        loop {
            let mut changed = false;
            let mut kill = |s: Src, dead: &mut Vec<bool>| {
                if let Src::Val(v) = s {
                    if dead[v.0 as usize] {
                        dead[v.0 as usize] = false;
                        changed = true;
                    }
                }
            };
            for b in &f.blocks {
                for p in &b.phis {
                    if !dead[p.dst.0 as usize] {
                        for a in &p.args {
                            kill(a.1, &mut dead);
                        }
                    }
                }
                for i in &b.insts {
                    for s in i.srcs.iter().flatten() {
                        kill(*s, &mut dead);
                    }
                    let proven = is_table_read(i)
                        || i.dsts.iter().any(|d| self.kind(Src::Val(d.1)).is_some());
                    for a in &i.imps {
                        if !self.ignores_old(i, a) && (!proven || old_value(i, a)) {
                            for &s in self.olds_of(i, a) {
                                kill(s, &mut dead);
                            }
                        }
                    }
                }
                if let Term::Branch { cond, .. } = &b.term {
                    for a in cond {
                        kill(a.1, &mut dead);
                    }
                }
            }
            if !changed {
                return dead;
            }
        }
    }

    fn check_vector_read(&self, f: &Func, i: &Inst, lo: Src, hi: Src) -> R<()> {
        let ex = lineage(f, exec_src(f, i));
        if !ex.within(self.vexec_of(lo)) || !ex.within(self.vexec_of(hi)) {
            return Err(refusal(
                i.instr.name(),
                i.instr.at,
                "the address was built for other lanes than the load's",
            ));
        }
        Ok(())
    }

    fn vexec_of(&self, s: Src) -> Option<Exec> {
        match s {
            Src::Val(v) => self.vexec[v.0 as usize],
            _ => None,
        }
    }

    /// A vector instruction `i` that reads the code value `src` (itself proved) runs for lanes
    /// `src` holds; it holds `v` for its own lanes only.
    fn vector_over(&mut self, f: &Func, i: &Inst, src: &Src, v: Val) -> Option<()> {
        let ex = lineage(f, exec_src(f, i));
        if let Src::Val(x) = src {
            if !ex.within(self.vexec[x.0 as usize]) {
                return None;
            }
        }
        self.vexec[v.0 as usize] =
            exec_src(f, i).or(Some((Src::Const(u32::MAX), Src::Const(u32::MAX))));
        Some(())
    }

    fn prove(&mut self, f: &Func, s: Src, depth: u32) -> Option<CodeKind> {
        if depth > 24 {
            return None;
        }
        let Src::Val(v) = s else {
            return self.kind(s);
        };
        if !self.has(s) {
            return None;
        }
        if let Some(k) = self.kind(s) {
            return Some(k);
        }
        if self.visited[v.0 as usize] {
            return None;
        }
        self.visited[v.0 as usize] = true;
        let k = match f.vals[v.0 as usize].def {
            ValDef::Arg => return None,
            ValDef::Phi { block, index } => {
                let mut merged = None;
                for (_, a) in &f.blocks[block].phis[index].args {
                    let k = self.prove(f, *a, depth + 1)?;
                    self.assumed[v.0 as usize] |= self.assumed(*a);
                    merged = Some(match (merged, k) {
                        (None, k) => k,
                        (Some(CodeKind::Low(a, b)), CodeKind::Low(c, d)) => {
                            CodeKind::Low(a.min(c), b.max(d))
                        }
                        (Some(CodeKind::High), CodeKind::High) => CodeKind::High,
                        _ => return None,
                    });
                }
                // Vector values only hold for the lanes their producer ran: the phi keeps them
                // when every incoming value was built under the very same EXEC.
                let mut under = f.blocks[block].phis[index]
                    .args
                    .iter()
                    .map(|(_, a)| self.vexec_of(*a));
                let first = under.next().flatten();
                if under.any(|e| e != first) {
                    return None;
                }
                self.vexec[v.0 as usize] = first;
                merged?
            }
            ValDef::Inst { block, index } => {
                let i = &f.blocks[block].insts[index];
                let dst = i.dsts.iter().position(|a| a.1 == v)?;
                // No symbolic address proof models lane permutations, subword writes or
                // source/result modifiers. They must not bypass ordinary ALU validation.
                if i.instr.dpp.is_some()
                    || i.instr.sdwa.is_some()
                    || i.instr.mods != Mods::default()
                {
                    return None;
                }
                match i.instr.name() {
                    "s_mov_b32" | "s_mov_b64" => {
                        let src = *i.srcs.first()?.get(dst)?;
                        let k = self.prove(f, src, depth + 1)?;
                        self.assumed[v.0 as usize] = self.assumed(src);
                        k
                    }
                    "v_mov_b32" if dst == 0 => {
                        let k = self.prove(f, *i.srcs.first()?.first()?, depth + 1)?;
                        self.vector_over(f, i, i.srcs.first()?.first()?, v)?;
                        self.assumed[v.0 as usize] = self.assumed(*i.srcs.first()?.first()?);
                        k
                    }
                    // the lane read is one of the reader's EXEC, which the source holds for:
                    // its bounds or its half hold for the scalar
                    "v_readfirstlane_b32" if dst == 0 => {
                        let src = *i.srcs.first()?.first()?;
                        let k = self.prove(f, src, depth + 1)?;
                        if let Src::Val(x) = src {
                            if !lineage(f, exec_src(f, i)).within(self.vexec[x.0 as usize]) {
                                return None;
                            }
                        }
                        if matches!(k, CodeKind::Carry) {
                            return None;
                        }
                        self.assumed[v.0 as usize] = self.assumed(src);
                        k
                    }
                    "s_add_u32" | "v_add_co_u32" => {
                        let vector = i.instr.name() == "v_add_co_u32";
                        let (a, b) = (*i.srcs.first()?.first()?, *i.srcs.get(1)?.first()?);
                        let (base, offset) = if self.has(a) && !self.has(b) {
                            (a, b)
                        } else if self.has(b) && !self.has(a) {
                            (b, a)
                        } else {
                            return None;
                        };
                        let CodeKind::Low(lo, hi) = self.prove(f, base, depth + 1)? else {
                            return None;
                        };
                        let ex = lineage(f, exec_src(f, i));
                        let data = f.code_data.as_ref()?;
                        let end = u64::from(data.at) + 4 * data.words.len() as u64;
                        let bound = if vector {
                            self.vector_over(f, i, &base, v)?;
                            vbounds(f, offset, &ex, 0)
                        } else {
                            bounds(f, offset, 0)
                        };
                        let exact = bound
                            .and_then(|(a, b)| Some((lo.checked_add(a)?, hi.checked_add(b)?)))
                            .filter(|&(_, hi)| u64::from(hi) < end);
                        // one constant offset is no index: a sum past the data stays refused
                        if exact.is_none()
                            && !self.assumed(base)
                            && bound.is_some_and(|(a, b)| a == b)
                        {
                            return None;
                        }
                        if i.dsts[dst].0 == Reg::Scc || (vector && dst > 0 && is_vcc(i.dsts[dst].0))
                        {
                            CodeKind::Carry
                        } else {
                            match exact {
                                Some((lo, hi)) if !self.assumed(base) => CodeKind::Low(lo, hi),
                                _ => {
                                    let end = u32::try_from(end).ok()?;
                                    self.assumed[v.0 as usize] = true;
                                    CodeKind::Low(lo, end.checked_sub(4)?)
                                }
                            }
                        }
                    }
                    "s_addc_u32" | "v_add_co_ci_u32" => {
                        let vector = i.instr.name() == "v_add_co_ci_u32";
                        let ex = lineage(f, exec_src(f, i));
                        let carries: Vec<Src> = if vector {
                            i.srcs.get(2)?.clone()
                        } else {
                            vec![i.imps.iter().find(|a| a.0 == Reg::Scc)?.1]
                        };
                        if carries.is_empty() {
                            return None;
                        }
                        // the other addend is the high half of an offset proved below 2^32
                        let (high, zero) = high_and_zero(&i.srcs, |s| self.has(s))?;
                        let zero_ok = if vector {
                            vbounds(f, zero, &ex, 0) == Some((0, 0))
                                || def_of(f, carries[0])
                                    .is_some_and(|(add, _)| offset_sign(f, add, zero))
                        } else {
                            def_of(f, carries[0]).is_some_and(|(add, _)| zero_high(f, add, zero))
                        };
                        if !matches!(self.prove(f, high, depth + 1)?, CodeKind::High) || !zero_ok {
                            return None;
                        }
                        for c in carries {
                            if !matches!(self.prove(f, c, depth + 1)?, CodeKind::Carry) {
                                return None;
                            }
                            if vector && !ex.within(self.vexec_of(c)) {
                                return None;
                            }
                        }
                        if vector {
                            self.vector_over(f, i, &high, v)?;
                        }
                        // The high result's SCC is deliberately not a numeric zero.
                        if i.dsts[dst].0 == Reg::Scc || (vector && dst > 0 && is_vcc(i.dsts[dst].0))
                        {
                            CodeKind::Carry
                        } else {
                            CodeKind::High
                        }
                    }
                    _ => return None,
                }
            }
        };
        self.kinds[v.0 as usize] = Some(k);
        Some(k)
    }
}

/// Copies and phis must preserve the matching high half. In particular, a carry
/// from another add, an omitted addc, or independently selected halves are not a pair.
fn paired(f: &Func, low: Src, high: Src) -> bool {
    paired_in(f, low, high, 0, &mut 1024)
}

fn paired_in(f: &Func, low: Src, high: Src, depth: u32, budget: &mut u32) -> bool {
    if depth > 24 || *budget == 0 {
        return false;
    }
    *budget -= 1;
    for (s, other, is_low) in [(low, high, true), (high, low, false)] {
        let Src::Val(v) = s else {
            continue;
        };
        if let ValDef::Inst { block, index } = f.vals[v.0 as usize].def {
            let i = &f.blocks[block].insts[index];
            if matches!(i.instr.name(), "s_mov_b32" | "s_mov_b64" | "v_mov_b32") {
                let Some(dst) = i.dsts.iter().position(|a| a.1 == v) else {
                    return false;
                };
                let src = i.srcs[0][dst];
                return if is_low {
                    paired_in(f, src, other, depth + 1, budget)
                } else {
                    paired_in(f, other, src, depth + 1, budget)
                };
            }
        }
    }
    // Two first-lane reads under the same EXEC read the same lane: they pair when their
    // sources do.
    let first_lane = |s: Src| match s {
        Src::Val(v) => match f.vals[v.0 as usize].def {
            ValDef::Inst { block, index } => {
                let i = &f.blocks[block].insts[index];
                (i.instr.name() == "v_readfirstlane_b32" && plain(i)).then_some(i)
            }
            _ => None,
        },
        _ => None,
    };
    match (first_lane(low), first_lane(high)) {
        (Some(a), Some(b)) => {
            let (Some(&sa), Some(&sb)) = (
                a.srcs.first().and_then(|d| d.first()),
                b.srcs.first().and_then(|d| d.first()),
            ) else {
                return false;
            };
            return exec_src(f, a).is_some()
                && exec_src(f, a) == exec_src(f, b)
                && paired_in(f, sa, sb, depth + 1, budget);
        }
        (None, None) => {}
        _ => return false,
    }
    // Unwrap copies on BOTH halves before matching phis by predecessor. Expanding
    // a low phi before a copied high phi would incorrectly compare unrelated edges.
    for (s, other, is_low) in [(low, high, true), (high, low, false)] {
        let Src::Val(v) = s else {
            continue;
        };
        let ValDef::Phi { block, index } = f.vals[v.0 as usize].def else {
            continue;
        };
        let other_phi = if let Src::Val(v) = other {
            match f.vals[v.0 as usize].def {
                ValDef::Phi { block: b, index } if b == block => Some(&f.blocks[b].phis[index]),
                _ => None,
            }
        } else {
            None
        };
        return f.blocks[block].phis[index].args.iter().all(|(pred, src)| {
            let other = if let Some(p) = other_phi {
                let Some((_, src)) = p.args.iter().find(|a| a.0 == *pred) else {
                    return false;
                };
                *src
            } else {
                other
            };
            if is_low {
                paired_in(f, *src, other, depth + 1, budget)
            } else {
                paired_in(f, other, *src, depth + 1, budget)
            }
        });
    }
    if matches!((low, high), (Src::CodeLo(_), Src::CodeHi)) {
        return true;
    }
    let (Src::Val(lo), Src::Val(hi)) = (low, high) else {
        return false;
    };
    let (
        ValDef::Inst {
            block: lb,
            index: li,
        },
        ValDef::Inst {
            block: hb,
            index: hi_i,
        },
    ) = (f.vals[lo.0 as usize].def, f.vals[hi.0 as usize].def)
    else {
        return false;
    };
    let (add, carry) = (&f.blocks[lb].insts[li], &f.blocks[hb].insts[hi_i]);
    let vector = match (add.instr.name(), carry.instr.name()) {
        ("s_add_u32", "s_addc_u32") => false,
        ("v_add_co_u32", "v_add_co_ci_u32") => true,
        _ => return false,
    };
    // the high addend that is not zero is the one the base's high half pairs with
    let ex = lineage(f, exec_src(f, carry));
    let zero = |s: Src| {
        if vector {
            vbounds(f, s, &ex, 0) == Some((0, 0)) || offset_sign(f, add, s)
        } else {
            zero_high(f, add, s)
        }
    };
    let Some((high, _)) = high_and_zero(&carry.srcs, |s| !zero(s)) else {
        return false;
    };
    if vector {
        // the carry out of the low add, every lane, is the carry into the high one
        let out: Vec<Src> = add
            .dsts
            .iter()
            .filter(|a| is_vcc(a.0))
            .map(|a| Src::Val(a.1))
            .collect();
        if out.is_empty() || carry.srcs.get(2) != Some(&out) {
            return false;
        }
    } else {
        let scc = add
            .dsts
            .iter()
            .find(|a| a.0 == Reg::Scc)
            .map(|a| Src::Val(a.1));
        if scc.is_none() || carry.imps.iter().find(|a| a.0 == Reg::Scc).map(|a| a.1) != scc {
            return false;
        }
    }
    paired_in(f, add.srcs[0][0], high, depth + 1, budget)
        || paired_in(f, add.srcs[1][0], high, depth + 1, budget)
}

/// The two addends of a `s_addc_u32` as (the one `is_high` holds for, the other), when it holds
/// for exactly one of them.
fn high_and_zero(srcs: &[Vec<Src>], is_high: impl Fn(Src) -> bool) -> Option<(Src, Src)> {
    let (a, b) = (*srcs.first()?.first()?, *srcs.get(1)?.first()?);
    match (is_high(a), is_high(b)) {
        (true, false) => Some((a, b)),
        (false, true) => Some((b, a)),
        _ => None,
    }
}

impl Tr<'_> {
    fn code_var(&mut self, reg: Reg) -> u32 {
        if let Some(&v) = self.code_vars.get(&reg) {
            return v;
        }
        let tu = self.g.t_u32();
        let ptr = self.g.t_ptr(StorageClass::Private, tu);
        let v = self.g.m.global_var(ptr, StorageClass::Private, None);
        self.g.m.name(v, &format!("code_offset_{reg}"));
        self.extra_iface.push(v);
        self.code_vars.insert(reg, v);
        v
    }

    fn code_read(&mut self, s: Src) -> R<u32> {
        match s {
            Src::CodeLo(o) => Ok(self.g.k(o)),
            Src::Val(v) if matches!(self.code_values.kind(s), Some(CodeKind::Low(..))) => {
                let var = self.code_var(self.f.vals[v.0 as usize].reg);
                let tu = self.g.t_u32();
                Ok(self.g.load(tu, var))
            }
            _ => super::bad("a code offset without a proof"),
        }
    }

    pub(super) fn code_address(&mut self, i: &Inst, b: usize, k: usize) -> R<bool> {
        if !i.dsts.iter().any(|a| self.code_values.has(Src::Val(a.1))) {
            return Ok(false);
        }
        for (dst, (reg, val)) in i.dsts.iter().enumerate() {
            if self.s.paired && matches!(reg, Reg::V(_)) {
                // the code offsets have one variable per register, not one per half
                return super::bad("a code address in a VGPR of a paired program");
            }
            match self.code_values.kind(Src::Val(*val)) {
                Some(CodeKind::Low(..)) => {
                    let first_lane = i.instr.name() == "v_readfirstlane_b32";
                    let value = if first_lane {
                        let x = self.code_read(i.srcs[0][dst])?;
                        if self.s.cooperative
                            || self.s.exchange.contains(&i.instr.at)
                            || self.s.masks.lanes.get(&i.instr.at) == Some(&LaneUse::FirstLane)
                        {
                            self.first_lane_value(b, k, i, x)?
                        } else {
                            x
                        }
                    } else if matches!(i.instr.name(), "s_add_u32" | "v_add_co_u32") {
                        let (a, b) = (i.srcs[0][0], i.srcs[1][0]);
                        let (base, off) = if self.code_values.has(a) {
                            (a, b)
                        } else {
                            (b, a)
                        };
                        let a = self.code_read(base)?;
                        let b = self.read(off)?;
                        let b = self.bits_of(b);
                        self.g.ibin(IBin::Add, a, b)
                    } else {
                        self.code_read(i.srcs[0][dst])?
                    };
                    let var = self.code_var(*reg);
                    // A first-lane read writes a scalar even in lanes EXEC leaves out.
                    let pred = if first_lane {
                        None
                    } else {
                        self.exec_pred(b, k, i)?
                    };
                    let value = match pred {
                        Some(act) => {
                            let tu = self.g.t_u32();
                            let old = self.g.load(tu, var);
                            self.g.select(act, value, old)
                        }
                        None => value,
                    };
                    self.g.store(var, value);
                }
                Some(CodeKind::High | CodeKind::Carry) => {}
                None => {
                    let value = self.read(i.srcs[0][dst])?;
                    self.write(*reg, *val, value)?;
                }
            }
        }
        Ok(true)
    }

    pub(super) fn code_phi(&mut self, reg: Reg, dst: Val, src: Src) -> R<bool> {
        if !self.code_values.has(Src::Val(dst)) {
            return Ok(false);
        }
        if matches!(
            self.code_values.kind(Src::Val(dst)),
            Some(CodeKind::Low(..))
        ) {
            let value = self.code_read(src)?;
            let var = self.code_var(reg);
            self.g.store(var, value);
        }
        Ok(true)
    }
}

/// Where the table of a clamped load starts: the constant data after the code when the
/// address it was built from points there, else the whole program image.
fn clamp_region(data_at: u32, base: i64) -> u32 {
    if base >= i64::from(data_at) {
        data_at
    } else {
        0
    }
}

impl Tr<'_> {
    /// The constant data words in bytes `start..end` (dword aligned, inside the data) as a
    /// private array.
    fn code_table(&mut self, start: u32, end: u32) -> u32 {
        if let Some(&var) = self.code_arrays.get(&(start, end)) {
            return var;
        }
        let tu = self.g.t_u32();
        let data = self.f.code_data.as_ref().expect("checked by the caller");
        let count = (end - start) / 4;
        let first = (start / 4) as usize;
        // the whole image: the instructions, then the trailing constant data
        let words: Vec<u32> = data
            .head
            .iter()
            .chain(&data.words)
            .skip(first)
            .take(count as usize)
            .copied()
            .collect();
        debug_assert_eq!(words.len(), count as usize);
        let values: Vec<_> = words.iter().map(|&v| self.g.k(v)).collect();
        let size = self.g.k(count);
        let array = self.g.m.fresh_array(tu, size);
        let init = self.g.m.global(Op::ConstantComposite, Some(array), &values);
        let ptr = self.g.t_ptr(StorageClass::Private, array);
        let var = self.g.m.global_var(ptr, StorageClass::Private, Some(init));
        self.g.m.name(var, "native_constants");
        self.extra_iface.push(var);
        self.code_arrays.insert((start, end), var);
        var
    }

    /// `global_load_dword` / `global_load_ushort` of the program's constant data: the address
    /// is a proven code offset (a `s_getpc` plus a bounded scalar or per-lane index) in a
    /// VGPR pair. The byte range the bounds allow must lie in the trailing data.
    pub(super) fn code_flat_load(&mut self, i: &Inst, b: usize, k: usize) -> R<Option<Vec<u32>>> {
        if !is_table_read(i) {
            return Ok(None);
        }
        let name = i.instr.name();
        let Some([lo, hi]) = i.srcs.first().map(Vec::as_slice) else {
            return Ok(None);
        };
        if !self.code_values.has(*lo) && !self.code_values.has(*hi) {
            return Ok(None);
        }
        let refuse = |reason: &str| {
            SpirvError::Unsupported(Unsupported {
                chunk: 9,
                op: format!("PC-relative {name} at +{:#x}: {reason}", i.instr.at),
            })
        };
        let Some((size, ndw)) = table_width(name) else {
            return Ok(None);
        };
        if i.srcs.len() != 1 || i.instr.mem.seg != 2 || i.dsts.len() != ndw {
            return Err(refuse("only a plain 64-bit VGPR address is read"));
        }
        let Some(CodeKind::Low(base_lo, base_hi)) = self.code_values.kind(*lo) else {
            return Err(refuse("the low address has no proven code bounds"));
        };
        if !matches!(self.code_values.kind(*hi), Some(CodeKind::High)) || !paired(self.f, *lo, *hi)
        {
            return Err(refuse(
                "the high address does not match the low address and its carry",
            ));
        }
        self.code_values.check_vector_read(self.f, i, *lo, *hi)?;
        let imm = i64::from(i.instr.mem.offset);
        let (start, end) = (i64::from(base_lo) + imm, i64::from(base_hi) + imm + size);
        let data = self
            .f
            .code_data
            .as_ref()
            .ok_or_else(|| refuse("no trailing constant data was retained"))?;
        let data_end = i64::from(data.at) + 4 * data.words.len() as i64;
        let out = start < i64::from(data.at) || end > data_end;
        // an index not proven in bounds: the address is clamped to the embedded data
        let clamp = self.code_values.assumed(*lo) || (out && base_lo != base_hi);
        let (start, end) = if clamp {
            let from = clamp_region(data.at, i64::from(base_lo) + imm);
            if data_end - i64::from(from) < size {
                return Err(refuse("the program embeds no data to clamp the address to"));
            }
            (i64::from(from), data_end)
        } else if out {
            return Err(refuse(
                "the complete load range is not within the binary's trailing constant data",
            ));
        } else {
            (start, end)
        };
        // the dwords the range touches
        let (first, last) = (start as u32 & !3, (end as u32 - 1) & !3);
        let count = (last - first) / 4 + 1;
        if count > 16384 {
            return Err(refuse("the constant array exceeds 16384 dwords"));
        }
        let tu = self.g.t_u32();
        let var = self.code_table(first, last + 4);
        let addr = self.code_read(*lo)?;
        let imm = self.g.k(imm as u32);
        let addr = self.g.ibin(IBin::Add, addr, imm);
        let from = self.g.k(first);
        let rel = self.g.ibin(IBin::Sub, addr, from);
        let two = self.g.k(2);
        let word = self.g.op(Op::ShiftRightLogical, tu, &[rel, two]);
        // a lane EXEC leaves out may hold anything: keep the index in the array
        let top = self.g.k(count - 1);
        let word = self.g.ibin(IBin::UMin, word, top);
        let ptr = self.g.t_ptr(StorageClass::Private, tu);
        let mut words = Vec::new();
        for j in 0..=ndw as u32 {
            let j = self.g.k(j);
            let at = self.g.ibin(IBin::Add, word, j);
            let at = self.g.ibin(IBin::UMin, at, top);
            let a = self.g.op(Op::AccessChain, ptr, &[var, at]);
            words.push(self.g.load(tu, a));
        }
        // the bytes at an address that is not dword aligned straddle two dwords
        let three = self.g.k(3);
        let low = self.g.op(Op::BitwiseAnd, tu, &[rel, three]);
        let bits = self.g.op(Op::ShiftLeftLogical, tu, &[low, three]);
        let (c31, c1) = (self.g.k(31), self.g.k(1));
        let back = self.g.ibin(IBin::Sub, c31, bits);
        let mut out = Vec::new();
        for j in 0..ndw {
            let lower = self.g.op(Op::ShiftRightLogical, tu, &[words[j], bits]);
            let up = self.g.op(Op::ShiftLeftLogical, tu, &[words[j + 1], c1]);
            let upper = self.g.op(Op::ShiftLeftLogical, tu, &[up, back]);
            let mut value = self.g.op(Op::BitwiseOr, tu, &[lower, upper]);
            if size < 4 {
                let mask = self.g.k((1 << (8 * size)) - 1);
                value = self.g.op(Op::BitwiseAnd, tu, &[value, mask]);
            }
            // the lanes EXEC leaves out keep the destination's old value
            if let Some(act) = self.exec_pred(b, k, i)? {
                let reg = i.dsts[j].0;
                if let Some(&(_, s)) = i.imps.iter().find(|a| a.0 == reg) {
                    let old =
                        if self.code_values.has(s) && self.code_values.ignores_old(i, &(reg, s)) {
                            self.g.k(0)
                        } else {
                            // lanes a code value's own write left out hold the value before it
                            let s = self.code_values.old_read(i, &(reg, s));
                            let o = self.read(s)?;
                            self.bits_of(o)
                        };
                    value = self.g.select(act, value, old);
                }
            }
            out.push(value);
        }
        self.clamped += u32::from(clamp);
        Ok(Some(out))
    }
}

impl Tr<'_> {
    /// Intercept the load before the ordinary operand reader encounters its symbolic PC.
    pub(super) fn code_load(&mut self, i: &Inst) -> R<Option<Vec<u32>>> {
        let name = i.instr.name();
        if i.instr.enc != Enc::Smem || !name.starts_with("s_load_dword") {
            return Ok(None);
        }
        let Some([base, high]) = i.srcs.first().map(Vec::as_slice) else {
            return Ok(None);
        };
        if !self.code_values.has(*base) && !self.code_values.has(*high) {
            return Ok(None);
        }
        let refuse = |reason: &str| {
            super::SpirvError::Unsupported(Unsupported {
                chunk: 9,
                op: format!("PC-relative {name} at +{:#x}: {reason}", i.instr.at),
            })
        };
        let Some(CodeKind::Low(base_lo, base_hi)) = self.code_values.kind(*base) else {
            return Err(refuse("the low address has no proven code bounds"));
        };
        if !paired(self.f, *base, *high) {
            return Err(refuse(
                "the high address does not match the low address and its carry",
            ));
        }
        let n = match name {
            "s_load_dword" => 1,
            "s_load_dwordx2" => 2,
            "s_load_dwordx4" => 4,
            "s_load_dwordx8" => 8,
            "s_load_dwordx16" => 16,
            _ => return Err(refuse("unsupported load width")),
        };
        if i.dsts.len() != n as usize {
            return super::bad("a PC-relative load whose results do not match its width");
        }
        let off = i
            .srcs
            .get(1)
            .and_then(|s| s.first())
            .copied()
            .unwrap_or(Src::Const(0));
        let soffset = bounds(self.f, off, 0);
        // RDNA2 7.2.1 masks EACH component's two low bits. A negative combined
        // immediate/SGPR offset is undefined and cannot establish a constant-data read.
        let imm = i64::from(i.instr.mem.offset & !3);
        let (lo, hi) = soffset.map_or((0, 0), |(lo, hi)| (lo & !3, hi & !3));
        let data = self
            .f
            .code_data
            .as_ref()
            .ok_or_else(|| refuse("no trailing constant data was retained"))?;
        let data_end = i64::from(data.at) + 4 * data.words.len() as i64;
        let start = i64::from(base_lo & !3) + imm + i64::from(lo);
        let end = i64::from(base_hi & !3) + imm + i64::from(hi) + i64::from(4 * n);
        let out = start < i64::from(data.at) || end > data_end;
        // An index not proven in bounds: the address is clamped to the embedded data.
        let clamp = self.code_values.assumed(*base)
            || soffset.is_none()
            || (out && (base_lo != base_hi || lo != hi));
        if !self.code_values.assumed(*base) && soffset.is_some() && imm + i64::from(lo) < 0 {
            return Err(refuse("the combined offset may be negative"));
        }
        let (start, end) = if clamp {
            let from = clamp_region(data.at, i64::from(base_lo & !3) + imm);
            if data_end - i64::from(from) < i64::from(4 * n) {
                return Err(refuse("the program embeds no data to clamp the address to"));
            }
            (i64::from(from), data_end)
        } else if out {
            return Err(refuse(
                "the complete load range is not within the binary's trailing constant data",
            ));
        } else {
            (start, end)
        };
        let (start, end) = (start as u32, end as u32);
        let count = (end - start) / 4;
        // Bound the initializer and its SPIR-V instruction size. Do not build an unbounded
        // selection tree or a runtime allocation for a huge native table.
        if count > 16384 {
            return Err(refuse("the constant array exceeds 16384 dwords"));
        }
        let tu = self.g.t_u32();
        let var = self.code_table(start, end);
        let value = self.read(off)?;
        let value = self.bits_of(value);
        let two = self.g.k(2);
        let offset = self.g.op(Op::ShiftRightLogical, tu, &[value, two]);
        let base = self.code_read(*base)?;
        let base = self.g.op(Op::ShiftRightLogical, tu, &[base, two]);
        let index = self.g.ibin(IBin::Add, base, offset);
        let index = if clamp {
            // `index` already holds the register offset (`off >> 2`); the immediate may be
            // negative (signed 21 bits), so add it as a wrapping dword count. An address
            // outside the table wraps past its end and takes the last entry.
            let shift = self.g.k(((imm >> 2) as u32).wrapping_sub(start / 4));
            self.g.ibin(IBin::Add, index, shift)
        } else {
            let first = self.g.k((base_lo & !3) / 4 + lo / 4);
            self.g.ibin(IBin::Sub, index, first)
        };
        // A first-lane address is bounded only when its EXEC has a source lane.
        // Scalar loads still execute in an empty host half (even for a proved Copy).
        // Keep the entire load inside the table there; proved addresses are unchanged.
        let last = self.g.k(count - n);
        let index = self.g.ibin(IBin::UMin, index, last);
        let ptr = self.g.t_ptr(StorageClass::Private, tu);
        let mut result = Vec::new();
        for j in 0..n {
            let j = self.g.k(j);
            let index = self.g.ibin(IBin::Add, index, j);
            let address = self.g.op(Op::AccessChain, ptr, &[var, index]);
            result.push(self.g.load(tu, address));
        }
        self.clamped += u32::from(clamp);
        Ok(Some(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::spirv::tests::{pc_func, pc_func32, translate, PC_LANE_CARRY};
    use crate::shader::structure::structure;

    /// The address analysis alone, with no address left to a clamp.
    fn bounded(f: &Func) -> R<()> {
        let v = CodeValues::new(f)?;
        if v.assumed.contains(&true) {
            return Err(refusal("load", 0, "not proven in bounds"));
        }
        Ok(())
    }

    fn translates(f: &Func) -> bool {
        structure(f)
            .ok()
            .is_some_and(|st| translate(f, &st).is_ok())
    }

    #[test]
    fn pc_relative_lineage_follows_masks_that_only_take_lanes_out() {
        // a write under `outer` covers a read under a saveexec of it, or under what is left
        // of the saved copy once those lanes are removed
        let lines = [
            "[w64] v_mbcnt_lo_u32_b32 v2, -1, 0",
            "[w64] v_mbcnt_hi_u32_b32 v2, -1, v2",
            "[w64] v_cmpx_gt_i32 9, v2",
            "[w64] v_mov_b32 v1, s8",
            "[w64] v_cmp_ne_u32 vcc, 0, v2",
            "[w64] s_and_saveexec_b64 s[2:3], vcc",
            "[w64] v_mov_b32 v1, s8",
            "[w64] s_andn2_b64 exec, s[2:3], exec",
            "[w64] v_mov_b32 v0, s2",
        ];
        let f = pc_func(&lines, &[], 1);
        let execs: Vec<_> = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.instr.name() == "v_mov_b32")
            .map(|i| exec_src(&f, i))
            .collect();
        for read in &execs[1..] {
            assert!(lineage(&f, *read).within(execs[0]), "{read:?}");
        }
        assert!(!lineage(&f, execs[0]).within(execs[1]));
    }

    #[test]
    fn pc_relative_lineage_wave32_andn2_keeps_a_full_hi_half() {
        // the `Some(&[lo]) if wave32` arm: a wave32 s_andn2 narrows exec_lo only and
        // its lineage keeps hi = Const(u32::MAX), like exec_src of a wave32 reader
        let lines = [
            "v_mbcnt_lo_u32_b32 v2, -1, 0",
            "v_cmp_lt_u32 vcc_lo, v2, v4",
            "v_mov_b32 v1, s8",
            "s_and_saveexec_b32 s10, vcc_lo",
            "v_mov_b32 v1, s8",
            "s_andn2_b32 exec_lo, s10, exec_lo",
            "v_mov_b32 v1, s3",
        ];
        let f = pc_func32(&lines, &[], 1);
        let execs: Vec<_> = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.instr.name() == "v_mov_b32")
            .map(|i| exec_src(&f, i))
            .collect();
        for read in &execs[1..] {
            assert!(lineage(&f, *read).within(execs[0]), "{read:?}");
        }
        assert!(!lineage(&f, execs[0]).within(execs[1]));
    }

    #[test]
    fn pc_relative_wave32_masks_are_parts_of_the_ones_they_narrow() {
        let lines = [
            "v_mbcnt_lo_u32_b32 v2, -1, 0",
            "v_cmp_gt_u32 vcc_lo, 9, v2",
            "s_and_saveexec_b32 s10, vcc_lo",
            "v_mov_b32 v1, s8", // 0: the outer mask
            "s_mov_b32 s11, exec_lo",
            "v_cmpx_gt_i32 4, v2",
            "v_mov_b32 v1, s8", // 1: a compare of it
            "s_and_b32 exec_lo, s12, s11",
            "v_mov_b32 v1, s8", // 2: an AND with its saved copy
            "s_andn2_b32 exec_lo, s11, exec_lo",
            "v_mov_b32 v1, s8", // 3: the rest of it
            "s_or_b32 exec_lo, exec_lo, s12",
            "v_mov_b32 v1, s8", // 4: with lanes of another mask
            "s_andn2_b32 exec_lo, s12, s11",
            "v_mov_b32 v1, s8", // 5: another mask without it
        ];
        let f = pc_func32(&lines, &[], 1);
        let execs: Vec<_> = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.instr.name() == "v_mov_b32")
            .map(|i| exec_src(&f, i).unwrap())
            .collect();
        let within: Vec<_> = execs
            .iter()
            .map(|&e| lanes_within(&f, e, execs[0], &mut Vec::new()))
            .collect();
        assert_eq!(within, [true, true, true, true, false, false]);
        assert!(!lanes_within(&f, execs[0], execs[1], &mut Vec::new()));
    }

    #[test]
    fn pc_relative_masks_of_an_earlier_turn_are_no_part_of_this_one() {
        // s20 holds the mask of the turn before, which is another one than this turn's
        let lines = [
            "s_mov_b32 s20, 0",
            "v_mov_b32 v3, s20",
            "v_cmp_gt_u32 vcc_lo, s10, v2",
            "s_and_saveexec_b32 s13, vcc_lo",
            "s_mov_b32 s20, exec_lo",
            "v_mov_b32 v1, s8",
            "s_mov_b32 exec_lo, s13",
            "s_add_i32 s10, s10, 1",
            "s_cmp_eq_u32 s10, 2",
            "s_cbranch_scc0 -9",
        ];
        let f = pc_func32(&lines, &[], 1);
        let held = f
            .blocks
            .iter()
            .flat_map(|b| &b.phis)
            .find(|p| p.reg == Reg::S(20))
            .expect("a loop phi");
        let turn = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.instr.name() == "v_mov_b32")
            .nth(1)
            .and_then(|i| exec_src(&f, i))
            .unwrap();
        let before = (Src::Val(held.dst), Src::Const(u32::MAX));
        assert!(!lanes_within(&f, before, turn, &mut Vec::new()));
    }

    #[test]
    fn discard_old_refuses_a_read_past_a_mask_the_loop_computes_again() {
        // v1 is written under each turn's mask, and the next turn reads it under its own
        // before the write: lanes the first turn left out are read
        let turn = [
            "v_cmp_gt_u32 vcc_lo, s10, v2",
            "s_and_saveexec_b32 s13, vcc_lo",
            "v_mov_b32 v3, v1",
            "v_mov_b32 v1, s8",
            "s_mov_b32 exec_lo, s13",
            "s_add_i32 s10, s10, 1",
            "s_cmp_eq_u32 s10, 2",
        ];
        let written = |lines: &[&str]| {
            let f = pc_func32(lines, &[], 1);
            let v = f
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| i.instr.name() == "v_mov_b32" && i.dsts[0].0 == Reg::V(1))
                .map(|i| i.dsts[0].1)
                .next()
                .unwrap();
            discard_old_with(&f, &mut ExecMemo::default())[v.0 as usize]
        };
        assert!(written(&turn));
        assert!(!written(&[&turn[..], &["s_cbranch_scc0 -8"]].concat()));
    }

    #[test]
    fn discard_old_runs_each_lineage_and_lane_search_once_per_exec() {
        // many writes of one register under two EXEC domains: the work is the number of
        // distinct EXECs read, not the number of values that reach a reader
        let mut lines = vec![
            "[w64] v_mbcnt_lo_u32_b32 v2, -1, 0".to_string(),
            "[w64] v_mbcnt_hi_u32_b32 v2, -1, v2".to_string(),
            "[w64] v_cmpx_gt_i32 9, v2".to_string(),
            "[w64] v_cmp_ne_u32 vcc, 0, v2".to_string(),
            "[w64] s_and_saveexec_b64 s[2:3], vcc".to_string(),
        ];
        for _ in 0..20 {
            lines.push("[w64] v_mov_b32 v1, s8".to_string());
        }
        lines.push("[w64] s_andn2_b64 exec, exec, s[2:3]".to_string());
        for _ in 0..20 {
            lines.push("[w64] v_mov_b32 v1, s8".to_string());
        }
        let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        let f = pc_func(&refs, &[], 1);
        let mut memo = ExecMemo::default();
        let kept = discard_old_with(&f, &mut memo);
        assert_eq!(kept.len(), f.vals.len());
        assert!(memo.lineages_built <= 6, "{} lineages", memo.lineages_built);
        assert!(memo.searches_run <= 12, "{} searches", memo.searches_run);
    }

    #[test]
    fn pc_relative_lineage_andn2_follows_the_first_operand() {
        // s_andn2_b64 exec, exec, s[2:3]: lanes come out of the current EXEC (srcs[0]),
        // so the narrowed set chains through it; following srcs[1] (the saved mask of
        // the removed lanes) would not reach the EXEC the reader was written under
        let lines = [
            "[w64] v_mbcnt_lo_u32_b32 v2, -1, 0",
            "[w64] v_mbcnt_hi_u32_b32 v2, -1, v2",
            "[w64] v_cmpx_gt_i32 9, v2",
            "[w64] v_cmp_ne_u32 vcc, 0, v2",
            "[w64] s_and_saveexec_b64 s[2:3], vcc",
            "[w64] v_mov_b32 v1, s8",
            "[w64] s_andn2_b64 exec, exec, s[2:3]",
            "[w64] v_mov_b32 v0, s2",
        ];
        let f = pc_func(&lines, &[], 1);
        let execs: Vec<_> = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.instr.name() == "v_mov_b32")
            .map(|i| exec_src(&f, i))
            .collect();
        assert!(lineage(&f, execs[1]).within(execs[0]), "{:?}", execs[1]);
        assert!(!lineage(&f, execs[0]).within(execs[1]));
    }

    #[test]
    fn pc_relative_lineage_refuses_an_unrelated_saved_mask() {
        // a saveexec of a vcc from a fresh compare, under a full EXEC that broke the
        // chain to the covering write, is not within it
        let lines = [
            "[w64] v_mbcnt_lo_u32_b32 v2, -1, 0",
            "[w64] v_mbcnt_hi_u32_b32 v2, -1, v2",
            "[w64] v_cmpx_gt_i32 9, v2",
            "[w64] v_mov_b32 v1, s8",
            "[w64] s_mov_b64 exec, -1",
            "[w64] v_cmp_ne_u32 vcc, 0, v2",
            "[w64] s_and_saveexec_b64 s[2:3], vcc",
            "[w64] v_mov_b32 v0, s2",
        ];
        let f = pc_func(&lines, &[], 1);
        let execs: Vec<_> = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.instr.name() == "v_mov_b32")
            .map(|i| exec_src(&f, i))
            .collect();
        assert!(!lineage(&f, execs[1]).within(execs[0]), "{:?}", execs[1]);
    }

    #[test]
    fn pc_relative_lineage_refuses_an_s_or_restore() {
        // restoring EXEC through s_or_b64 is not a narrowing the lineage follows
        let lines = [
            "[w64] v_mbcnt_lo_u32_b32 v2, -1, 0",
            "[w64] v_mbcnt_hi_u32_b32 v2, -1, v2",
            "[w64] v_cmpx_gt_i32 9, v2",
            "[w64] v_mov_b32 v1, s8",
            "[w64] v_cmp_ne_u32 vcc, 0, v2",
            "[w64] s_and_saveexec_b64 s[2:3], vcc",
            "[w64] s_or_b64 exec, exec, s[2:3]",
            "[w64] v_mov_b32 v0, s2",
        ];
        let f = pc_func(&lines, &[], 1);
        let execs: Vec<_> = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.instr.name() == "v_mov_b32")
            .map(|i| exec_src(&f, i))
            .collect();
        assert!(!lineage(&f, execs[1]).within(execs[0]), "{:?}", execs[1]);
    }

    #[test]
    fn pc_relative_first_lane_refuses_a_reader_outside_the_source_exec() {
        let lines = [
            "[w64] s_mov_b64 exec, 0xffffffff",
            "[w64] v_mov_b32 v3, 4",
            "[w64] v_mov_b32 v4, 0",
            "[w64] v_add_co_u32 v5, vcc, v3, s0",
            PC_LANE_CARRY,
            "[w64] s_mov_b64 exec, -1",
            "[w64] v_readfirstlane_b32 s2, v5",
            "[w64] v_readfirstlane_b32 s3, v6",
        ];
        let f = pc_func(&lines, &["[w64] s_load_dword s4, s[2:3], 0"], 2);
        let e = match bounded(&f) {
            Ok(_) => panic!("a reader in the upper half has no source address"),
            Err(e) => e,
        };
        assert!(e.to_string().contains("PC-relative"), "{e}");
    }

    #[test]
    fn pc_relative_global_loads_refuse_wave64_exec_hi_widening() {
        // Test the production address guard independently of the earlier structural
        // mask-pair check: neither analysis may treat a full low half as a full wave.
        for (narrow, widen) in [
            (
                "[w64] s_mov_b64 exec, 0xffffffff",
                "[w64] s_mov_b64 exec, -1",
            ),
            ("[w64] s_mov_b32 exec_hi, 0", "[w64] s_mov_b32 exec_hi, -1"),
        ] {
            let lines = [
                narrow,
                "[w64] v_mov_b32 v0, s0",
                "[w64] v_mov_b32 v1, s1",
                widen,
            ];
            let f = pc_func(&lines, &["[w64] global_load_dword v2, v[0:1], off"], 2);
            let values = CodeValues::new(&f).unwrap();
            let load = f
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .find(|i| is_table_read(i))
                .unwrap();
            let [lo, hi] = load.srcs[0][..] else {
                panic!("address pair")
            };
            let producer = f
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .find(|i| i.dsts.iter().any(|d| d.0 == Reg::V(0)))
                .unwrap();
            let under = exec_src(&f, producer);
            let ex = lineage(&f, under);
            assert!(!ex.all, "a low all-ones word alone is not full EXEC");
            assert!(
                ex.within(under),
                "the same partial pair is still its own domain"
            );
            let e = values
                .check_vector_read(&f, load, lo, hi)
                .expect_err("REFUSED: upper lanes never built the code address");
            assert!(e.to_string().contains("PC-relative"), "{narrow}: {e}");

            // Numeric bounds must obey the same pair before the symbolic address add.
            let lines = [
                narrow,
                "[w64] v_mov_b32 v3, 4",
                widen,
                "[w64] v_mov_b32 v4, 0",
                "[w64] v_add_co_u32 v5, vcc, v3, s0",
                PC_LANE_CARRY,
            ];
            let f = pc_func(&lines, &["[w64] global_load_dword v7, v[5:6], off"], 2);
            let e = match bounded(&f) {
                Ok(_) => panic!("REFUSED: upper lanes have no proven offset bounds"),
                Err(e) => e,
            };
            assert!(e.to_string().contains("PC-relative"), "{narrow}: {e}");
        }
    }

    #[test]
    fn pc_relative_scalar_loads_assume_a_cbuffer_index_from_any_returned_dword() {
        // the index is the third dword of a constant-buffer load, scaled to a dword offset
        let lines = [
            "[w64] s_buffer_load_dwordx4 s[4:7], s[8:11], 0x10",
            "[w64] s_ashr_i32 s7, s6, 31",
            "[w64] s_lshl_b64 s[6:7], s[6:7], 2",
            "[w64] s_add_u32 s2, s6, s0",
            "[w64] s_addc_u32 s3, s7, s1",
        ];
        let f = pc_func(&lines, &["[w64] s_load_dword s4, s[2:3], 0"], 8);
        let values = CodeValues::new(&f).unwrap();
        let load = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.instr.name() == "s_load_dword")
            .unwrap();
        assert!(
            values.assumed(load.srcs[0][0]),
            "the address is an assumption, not a proof"
        );
    }

    /// A table index scaled from a UNORM texel's last channel: `255 * w + 0.5` truncated is 0..=255.
    fn pc_unorm_index(
        format: &'static str,
        scale: &'static str,
        exclude: bool,
    ) -> Vec<&'static str> {
        let mut lines = vec![
            format,
            "[w64] s_waitcnt vmcnt(0)",
            scale,
            "[w64] v_cvt_u32_f32 v2, v2",
        ];
        if exclude {
            lines.push("[w64] v_cmpx_ne_u32 0xff, v2");
        }
        lines.extend([
            "[w64] v_ashrrev_i32 v3, 31, v2",
            "[w64] v_lshlrev_b64 v[3:4], 2, v[2:3]",
            "[w64] v_add_co_u32 v5, vcc, v3, s0",
            PC_LANE_CARRY,
        ]);
        lines
    }

    #[test]
    fn pc_relative_global_loads_bound_an_index_scaled_from_a_unorm_texel() {
        const UNORM: &str = "[w64] tbuffer_load_format_xyzw v[8:11], off, s[8:11], 0 format:[BUF_FMT_8_8_8_8_UNORM]";
        const UINT: &str =
            "[w64] tbuffer_load_format_xyzw v[8:11], off, s[8:11], 0 format:[BUF_FMT_8_8_8_8_UINT]";
        const X255: &str = "[w64] v_fma_f32 v2, 0x437f0000, v11, 0.5";
        const X256: &str = "[w64] v_fma_f32 v2, 0x43800000, v11, 0.5";
        let load = "[w64] global_load_dword v7, v[5:6], off";
        // 0..=255 without 255: a table of 255 words, and not one word fewer
        let lines = pc_unorm_index(UNORM, X255, true);
        let f = pc_func(&lines, &[load], 255);
        bounded(&f).unwrap();
        assert!(bounded(&pc_func(&lines, &[load], 254)).is_err());
        // 255 is still an index when it is not excluded
        let lines = pc_unorm_index(UNORM, X255, false);
        assert!(bounded(&pc_func(&lines, &[load], 255)).is_err());
        assert!(bounded(&pc_func(&lines, &[load], 256)).is_ok());
        // a scale of 256 reaches index 256; an integer texel has no range
        for lines in [
            pc_unorm_index(UNORM, X256, true),
            pc_unorm_index(UINT, X255, true),
        ] {
            let e = bounded(&pc_func(&lines, &[load], 255)).expect_err("refused");
            assert!(e.to_string().contains("PC-relative"), "{lines:?}: {e}");
        }
    }

    #[test]
    fn pc_relative_scalar_loads_bound_a_scaled_index() {
        let load = "[w64] s_load_dword s4, s[0:1], s6";
        for (mul, count) in [
            ("[w64] s_mul_i32 s6, s6, 3", 10),
            ("[w64] s_mul_i32 s6, 3, s6", 10),
        ] {
            let lines = [
                "[w64] s_and_b32 s6, s8, 3",
                mul,
                "[w64] s_lshl_b32 s6, s6, 2",
            ];
            let run = |count| {
                let f = pc_func(&lines, &[load], count);
                translates(&f)
            };
            assert!(run(count));
            assert!(!run(count - 1));
        }
        // an unbounded factor wraps: nothing is proved
        let lines = ["[w64] s_mul_i32 s6, s8, 3", "[w64] s_lshl_b32 s6, s6, 2"];
        let f = pc_func(&lines, &[load], 64);
        assert!(!translates(&f));
    }

    /// `x - 6 * (x / 6)` with the quotient from a multiply-high: an index in 0..=5.
    fn pc_remainder(
        magic: &'static str,
        shift: &'static str,
        times: &'static str,
    ) -> Vec<&'static str> {
        vec![
            "[w64] v_mov_b32 v2, s8",
            magic,
            shift,
            "[w64] v_lshlrev_b32 v4, 1, v3",
            times,
            "[w64] v_sub_nc_u32 v2, v2, v4",
            "[w64] v_mov_b32 v3, 0",
            "[w64] v_lshlrev_b64 v[3:4], 2, v[2:3]",
            "[w64] v_add_co_u32 v5, vcc, v3, s0",
            PC_LANE_CARRY,
        ]
    }

    #[test]
    fn pc_relative_global_loads_bound_a_remainder_by_a_constant() {
        const MAGIC: &str = "[w64] v_mul_hi_u32 v3, 0xaaaaaaab, v2";
        const SHIFT: &str = "[w64] v_lshrrev_b32 v3, 2, v3";
        const TIMES: &str = "[w64] v_lshl_add_u32 v4, v3, 2, v4";
        let load = "[w64] global_load_dword v7, v[5:6], off";
        let lines = pc_remainder(MAGIC, SHIFT, TIMES);
        bounded(&pc_func(&lines, &[load], 6)).unwrap();
        assert!(bounded(&pc_func(&lines, &[load], 5)).is_err());
        // a reciprocal that is off by one, a wrong shift or a wrong multiple is no remainder
        for lines in [
            pc_remainder("[w64] v_mul_hi_u32 v3, 0xaaaaaaac, v2", SHIFT, TIMES),
            pc_remainder(MAGIC, "[w64] v_lshrrev_b32 v3, 1, v3", TIMES),
            pc_remainder(MAGIC, SHIFT, "[w64] v_lshl_add_u32 v4, v3, 1, v4"),
        ] {
            let e = bounded(&pc_func(&lines, &[load], 64)).expect_err("refused");
            assert!(e.to_string().contains("PC-relative"), "{lines:?}: {e}");
        }
    }
}
