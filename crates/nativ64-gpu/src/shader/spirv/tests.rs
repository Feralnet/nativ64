mod cooperative;
mod crosslane;
mod half;
mod mbcnt;
mod wave32_half;
mod xlane64;

use std::collections::{BTreeMap, HashMap};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use super::alu::{exec, Cpu, Ctx, Opd, Unsupported, Wave};
use super::emit::{translate_wave, Probe, SpirvError};
use super::gpu::{self, Gpu, Run};
use crate::shader::ir::{build, EntryRegs, Func, Reg, Src, Term, Val};
use crate::shader::structure::{structure, BranchKind, Guard, LaneUse, Scan, Structured, WaveOp};

// Test programs are `fixtures.txt`: `hex<TAB>text` pairs, the text being what
// `llvm-mc -arch=amdgcn -mcpu=gfx1013 -mattr=+wavefrontsize32 -show-encoding` assembled to that
// hex (wavefrontsize64 for the lines that start with `[w64] `). A case is a few of these lines
// plus `s_endpgm`; its vectors give registers on entry and the registers expected at the end.
// Fixture sections may specify a different LLVM target and wave size.

const FIXTURES: &str = include_str!("fixtures.txt");

/// The translation of a program whose loads of its own data are all proven in bounds: one the
/// translator clamps at run time instead is an error here. The clamp tests call
/// `emit::translate`.
pub(super) fn translate(f: &Func, s: &Structured) -> Result<Probe, SpirvError> {
    let p = super::emit::translate(f, s)?;
    if p.clamped != 0 {
        return Err(SpirvError::Unsupported(Unsupported {
            chunk: 9,
            op: "PC-relative load not proven in bounds, clamped at run time".into(),
        }));
    }
    Ok(p)
}

fn encoding(text: &str) -> Vec<u8> {
    for l in FIXTURES.lines() {
        if let Some((hex, t)) = l.split_once('\t') {
            if t == text {
                return (0..hex.len() / 2)
                    .map(|k| u8::from_str_radix(&hex[2 * k..2 * k + 2], 16).unwrap())
                    .collect();
            }
        }
    }
    // a backward `s_cbranch_scc0` further than the fixtures go (SOPP 0x84, a 16-bit offset)
    if let Some(n) = text
        .strip_prefix("[w64] s_cbranch_scc0 -")
        .and_then(|n| n.parse::<u16>().ok())
    {
        let imm = 0u16.wrapping_sub(n).to_le_bytes();
        return vec![imm[0], imm[1], 0x84, 0xbf];
    }
    // a backward `s_cbranch_scc1` further than the fixtures go (SOPP 0x85, a 16-bit offset)
    if let Some(n) = text
        .strip_prefix("[w64] s_cbranch_scc1 -")
        .and_then(|n| n.parse::<u16>().ok())
    {
        let imm = 0u16.wrapping_sub(n).to_le_bytes();
        return vec![imm[0], imm[1], 0x85, 0xbf];
    }
    // and a forward `s_cbranch_execz` (SOPP 0x88)
    if let Some(n) = text
        .strip_prefix("[w64] s_cbranch_execz ")
        .and_then(|n| n.parse::<u16>().ok())
    {
        let imm = n.to_le_bytes();
        return vec![imm[0], imm[1], 0x88, 0xbf];
    }
    panic!("no fixture for `{text}`");
}

fn code(lines: &[&str]) -> Vec<u8> {
    let mut c: Vec<u8> = lines.iter().flat_map(|l| encoding(l)).collect();
    c.extend([0x00, 0x00, 0x81, 0xbf]); // s_endpgm
    c
}

fn func(lines: &[&str]) -> Func {
    let wave32 = !lines.iter().any(|l| l.starts_with("[w64]"));
    let regs = EntryRegs::new().with_sgprs(0..16).with_vgprs(0..8);
    build(&code(lines), 0, wave32, &regs).unwrap()
}

fn words(w: &[u32]) -> Func {
    let code: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
    let regs = EntryRegs::new().with_sgprs(8..12).with_vgprs(0..4);
    build(&code, 0, false, &regs).unwrap()
}

// ---------------------------------------------------------------------------------------
// The evaluator: the program on the CPU backend, by its SSA values

/// The last value written to each register variable (a mask as 0 or 1).
type Out = BTreeMap<(Reg, bool), u32>;

const NAN: u32 = 0x7fc0_0000;

fn rd(env: &HashMap<Val, Opd<Cpu>>, s: Src) -> Result<Opd<Cpu>, SpirvError> {
    Ok(match s {
        Src::Val(v) => env[&v],
        Src::Const(c) => Opd::V(c),
        Src::Undef => Opd::V(0),
        _ => {
            return Err(SpirvError::Unsupported(Unsupported {
                chunk: 9,
                op: "code address".into(),
            }))
        }
    })
}

fn as_u32(o: Opd<Cpu>) -> u32 {
    match o {
        Opd::V(v) => v,
        Opd::B(b) => u32::from(b),
    }
}

fn nonzero(o: Opd<Cpu>) -> bool {
    match o {
        Opd::V(v) => v != 0,
        Opd::B(b) => b,
    }
}

fn interp(f: &Func, s: &Structured, ins: &[(Reg, u32)]) -> Result<Out, SpirvError> {
    interp_lane(f, s, ins, 0)
}

/// One console lane of the program, alone: `lane` is its lane index (what `v_mbcnt(-1, .)`
/// counts). Programs without a subgroup operation can run each lane of a wave this way (a lane
/// may then branch its own way); `interp_wave` runs the lanes together.
fn interp_lane(f: &Func, s: &Structured, ins: &[(Reg, u32)], lane: u32) -> Result<Out, SpirvError> {
    Ok(interp_wave(f, s, &[ins.to_vec()], &[lane], 1)?.remove(0))
}

/// The state of one lane of the evaluator.
struct LaneSt {
    env: HashMap<Val, Opd<Cpu>>,
    slots: HashMap<(u16, u8), u32>,
    out: Out,
    lane: u32,
    mode: u32,
}

/// What a subgroup instruction made of one lane's inputs.
#[derive(Clone, Copy)]
enum Swap {
    /// The result of the instruction.
    Result(u32),
    /// The source operand of a DPP instruction, already swapped.
    Source(u32),
    /// The reconstructed numeric operands of MBCNT.
    Mbcnt(u32, u32),
}

fn lane_inst(
    f: &Func,
    s: &Structured,
    (cb, k): (usize, usize),
    st: &mut LaneSt,
    swap: Option<Swap>,
) -> Result<(), SpirvError> {
    let i = &f.blocks[cb].insts[k];
    match s.masks.lanes.get(&i.instr.at) {
        Some(&LaneUse::SlotWrite { vgpr, lane }) => {
            st.slots
                .insert((vgpr, lane), as_u32(rd(&st.env, i.srcs[0][0])?));
            return Ok(());
        }
        Some(&LaneUse::SlotRead { vgpr, lane }) => {
            let x = st.slots.get(&(vgpr, lane)).copied().unwrap_or(0);
            let mask = s.masks.is_mask(i.dsts[0].1);
            st.env.insert(
                i.dsts[0].1,
                if mask { Opd::B(x & 1 != 0) } else { Opd::V(x) },
            );
            st.out.insert((i.dsts[0].0, mask), x);
            return Ok(());
        }
        Some(&LaneUse::WriteLane { lane }) => {
            let (reg, val) = i.dsts[0];
            let old = i.imps.iter().find(|(r, _)| *r == reg).unwrap().1;
            let mine = st.lane % if f.wave32 { 32 } else { 64 } == u32::from(lane);
            let x = as_u32(rd(&st.env, if mine { i.srcs[0][0] } else { old })?);
            st.env.insert(val, Opd::V(x));
            st.out.insert((reg, false), x);
            return Ok(());
        }
        _ => {}
    }
    let mut srcs = i
        .srcs
        .iter()
        .map(|v| {
            v.iter()
                .map(|&d| rd(&st.env, d))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let imps = i
        .imps
        .iter()
        .map(|&(r, d)| Ok((r, rd(&st.env, d)?)))
        .collect::<Result<Vec<_>, SpirvError>>()?;
    let mut wave = Wave::None;
    if s.masks.lanes.get(&i.instr.at) == Some(&LaneUse::MaskDword) {
        let bit = as_u32(srcs[0][0]) != 0;
        wave = Wave::Result(Opd::V(if bit { u32::MAX } else { 0 }));
    }
    if matches!(
        s.masks.lanes.get(&i.instr.at),
        Some(LaneUse::LaneIndex { .. } | LaneUse::MbcntMask { .. })
    ) {
        for src in &mut srcs {
            if let Opd::B(bit) = src[0] {
                src[0] = Opd::V(if bit { u32::MAX } else { 0 });
            }
        }
    }
    match swap {
        Some(Swap::Result(x)) => wave = Wave::Result(Opd::V(x)),
        Some(Swap::Source(x)) => {
            srcs[0][0] = Opd::V(x);
            wave = Wave::Source;
        }
        Some(Swap::Mbcnt(mask, acc)) => {
            srcs[0][0] = Opd::V(mask);
            srcs[1][0] = Opd::V(acc);
        }
        None => {}
    }
    let active = if s.guards[cb][k] == Guard::Active {
        let exec = |r: Reg| i.imps.iter().find(|(x, _)| *x == r).map(|&(_, d)| d);
        exec(Reg::ExecLo).map(|d| match (d, exec(Reg::ExecHi)) {
            // a constant EXEC names console lanes
            (Src::Const(lo), hi) => {
                let hi = match hi {
                    Some(Src::Const(h)) => h,
                    _ => 0,
                };
                let c = u64::from(hi) << 32 | u64::from(lo);
                let lane = if f.wave32 { st.lane % 32 } else { st.lane % 64 };
                c >> lane & 1 != 0
            }
            (Src::Val(v), _) => nonzero(st.env[&v]),
            _ => panic!("EXEC is a value or a constant"),
        })
    } else {
        None
    };
    let ctx = Ctx {
        inst: i,
        srcs,
        imps,
        dst_mask: i.dsts.iter().map(|(_, v)| s.masks.is_mask(*v)).collect(),
        active,
        lane: Some(st.lane % if f.wave32 { 32 } else { 64 }),
        wave,
    };
    let mut cpu = Cpu { mode: st.mode };
    let res = exec(&mut cpu, &ctx)?;
    st.mode = cpu.mode;
    for ((reg, val), o) in i.dsts.iter().zip(res) {
        st.env.insert(*val, o);
        st.out.insert((*reg, s.masks.is_mask(*val)), as_u32(o));
    }
    Ok(())
}

fn identity(op: WaveOp) -> u32 {
    match op {
        WaveOp::IAdd | WaveOp::FAdd | WaveOp::FAdd16 | WaveOp::UMax | WaveOp::Or | WaveOp::Xor => 0,
        WaveOp::UMin | WaveOp::And => u32::MAX,
        WaveOp::SMin => i32::MAX as u32,
        WaveOp::SMax => i32::MIN as u32,
        WaveOp::FMin => f32::INFINITY.to_bits(),
        WaveOp::FMax => f32::NEG_INFINITY.to_bits(),
    }
}

/// One step of a host's group operation.
fn group_step(op: WaveOp, a: u32, b: u32) -> u32 {
    let float = |f: fn(f32, f32) -> f32| f(f32::from_bits(a), f32::from_bits(b)).to_bits();
    match op {
        WaveOp::IAdd => a.wrapping_add(b),
        WaveOp::FAdd => float(|x, y| x + y),
        WaveOp::UMin => a.min(b),
        WaveOp::UMax => a.max(b),
        WaveOp::SMin => (a as i32).min(b as i32) as u32,
        WaveOp::SMax => (a as i32).max(b as i32) as u32,
        WaveOp::FMin => float(f32::min),
        WaveOp::FMax => float(f32::max),
        WaveOp::And => a & b,
        WaveOp::Or => a | b,
        WaveOp::Xor => a ^ b,
        // only the console's tree
        WaveOp::FAdd16 => unreachable!("a half reduction has no group operation"),
    }
}

/// The program on every lane of a wave at once, in lock step (every lane takes the same path:
/// the subgroup instructions need all of them). `lanes` are the console lane indices, `host`
/// the width of the host's subgroups: the lanes are cut in groups of `host` that the subgroup
/// operations (reductions, ballots) work in, quads being 4 lanes on any host.
fn interp_wave(
    f: &Func,
    s: &Structured,
    ins: &[Vec<(Reg, u32)>],
    lanes: &[u32],
    host: usize,
) -> Result<Vec<Out>, SpirvError> {
    let mut sts: Vec<LaneSt> = Vec::new();
    for (n, &physical_lane) in lanes.iter().enumerate() {
        // Rank stages permute invocations into full subgroup32 logical waves.
        let lane = if s.masks.lanes.values().any(|u| *u == LaneUse::Rank) {
            n as u32
        } else {
            physical_lane
        };
        let mut st = LaneSt {
            env: HashMap::new(),
            slots: HashMap::new(),
            out: Out::new(),
            lane,
            mode: f.mode,
        };
        for &(reg, val) in &f.args {
            let o = if s.masks.is_mask(val) {
                Opd::B(true)
            } else {
                Opd::V(ins[n].iter().find(|(r, _)| *r == reg).map_or(0, |x| x.1))
            };
            st.env.insert(val, o);
        }
        sts.push(st);
    }
    let mut cb = f.entry;
    let mut prev: Option<usize> = None;
    for _ in 0..100_000 {
        let blk = &f.blocks[cb];
        for st in &mut sts {
            let mut phis = Vec::new();
            for p in &blk.phis {
                let (_, src) = p.args.iter().find(|(b, _)| Some(*b) == prev).unwrap();
                phis.push((p.reg, p.dst, rd(&st.env, *src)?));
            }
            for (reg, dst, o) in phis {
                st.env.insert(dst, o);
                st.out.insert((reg, s.masks.is_mask(dst)), as_u32(o));
            }
        }
        for (k, i) in blk.insts.iter().enumerate() {
            let at = (cb, k);
            let use_ = s.masks.lanes.get(&i.instr.at).copied();
            match use_ {
                // only the section's results are computed; the rest holds nothing
                Some(LaneUse::WaveSkip) => {
                    for st in &mut sts {
                        for &(_, v) in &i.dsts {
                            st.env.insert(v, Opd::V(0));
                        }
                    }
                }
                Some(LaneUse::WaveOut { op, scan, leaf }) => {
                    let xs: Vec<u32> = sts
                        .iter()
                        .map(|st| rd(&st.env, Src::Val(leaf)).map(as_u32))
                        .collect::<Result<_, _>>()?;
                    let (reg, val) = i.dsts[0];
                    for (n, st) in sts.iter_mut().enumerate() {
                        let exchange = s.exchange.contains(&i.instr.at);
                        let position = if exchange { lanes[n] as usize } else { n };
                        let width = if exchange { 64 } else { host };
                        let mut sources: Vec<_> = xs
                            .iter()
                            .enumerate()
                            .filter_map(|(j, &x)| {
                                let other = if exchange { lanes[j] as usize } else { j };
                                (other / width == position / width
                                    && match scan {
                                        Scan::Reduce => true,
                                        Scan::Inclusive => other <= position,
                                        Scan::Exclusive => other < position,
                                    })
                                .then_some((other, x))
                            })
                            .collect();
                        sources.sort_by_key(|&(lane, _)| lane);
                        let r = if let Some(tree) = s
                            .ordered_reductions
                            .get(&i.instr.at)
                            .filter(|_| exchange || op == WaveOp::FAdd16)
                        {
                            use crate::shader::structure::OrderedNode;
                            let mut values = Vec::new();
                            for node in &tree.nodes {
                                let value = match *node {
                                    OrderedNode::Lane(lane) => {
                                        sources
                                            .iter()
                                            .find(|(pos, _)| pos % 64 == usize::from(lane))
                                            .unwrap()
                                            .1
                                    }
                                    OrderedNode::Constant(c) => c,
                                    OrderedNode::Apply(a, b) => {
                                        if matches!(op, WaveOp::FMin | WaveOp::FMax) {
                                            super::alu::float_minmax(
                                                &mut Cpu::default(),
                                                values[a],
                                                values[b],
                                                op == WaveOp::FMax,
                                            )
                                        } else if op == WaveOp::FAdd16 {
                                            let ctx = super::alu::Ctx::<Cpu> {
                                                inst: i,
                                                srcs: Vec::new(),
                                                imps: Vec::new(),
                                                dst_mask: Vec::new(),
                                                active: None,
                                                lane: None,
                                                wave: super::alu::Wave::None,
                                            };
                                            let mut cpu = Cpu::default();
                                            super::alu::Backend::set_mode(&mut cpu, f.mode);
                                            super::alu::half_add(
                                                &mut cpu, &ctx, values[a], values[b],
                                            )
                                        } else {
                                            group_step(op, values[a], values[b])
                                        }
                                    }
                                };
                                values.push(value);
                            }
                            values[tree.root]
                        } else {
                            sources
                                .iter()
                                .fold(identity(op), |a, &(_, b)| group_step(op, a, b))
                        };
                        st.env.insert(val, Opd::V(r));
                        st.out.insert((reg, false), r);
                    }
                }
                Some(LaneUse::Unused) => {
                    for st in &mut sts {
                        lane_inst(f, s, at, st, Some(Swap::Result(0)))?;
                    }
                }
                // set in the first lane of the host group whose EXEC bit is set
                Some(LaneUse::FirstActive) => {
                    let e = i
                        .imps
                        .iter()
                        .find(|(r, _)| *r == Reg::ExecLo)
                        .map(|p| p.1)
                        .unwrap();
                    let bits: Vec<bool> = sts
                        .iter()
                        .map(|st| rd(&st.env, e).map(nonzero))
                        .collect::<Result<_, _>>()?;
                    let wave = if f.wave32 { 32 } else { 64 };
                    // an exchanged compare covers the console wave whatever the host's width
                    let host = if s.exchange.contains(&i.instr.at) {
                        wave as usize
                    } else {
                        host
                    };
                    for n in 0..sts.len() {
                        let g0 = n / host * host;
                        let end = (g0 + host).min(sts.len());
                        let first = (g0..end)
                            .filter(|&l| bits[l])
                            .map(|l| sts[l].lane % wave)
                            .min();
                        let flag = u32::from(bits[n] && first == Some(sts[n].lane % wave));
                        lane_inst(f, s, at, &mut sts[n], Some(Swap::Result(flag)))?;
                    }
                }
                // First lane allowed by EXEC, or lane zero for an empty EXEC.
                Some(LaneUse::FirstLane) => {
                    let xs: Vec<u32> = sts
                        .iter()
                        .map(|st| rd(&st.env, i.srcs[0][0]).map(as_u32))
                        .collect::<Result<_, _>>()?;
                    let active: Vec<bool> = sts
                        .iter()
                        .map(|st| {
                            if s.guards[cb][k] != Guard::Active {
                                return true;
                            }
                            i.imps
                                .iter()
                                .find(|(r, _)| *r == Reg::ExecLo)
                                .map(|&(_, src)| rd(&st.env, src).map(nonzero))
                                .transpose()
                                .map(|e| e.unwrap_or(true))
                                .unwrap()
                        })
                        .collect();
                    // an exchanged read covers the console wave whatever the host's width
                    let host = if s.exchange.contains(&i.instr.at) {
                        64
                    } else {
                        host
                    };
                    for (n, st) in sts.iter_mut().enumerate() {
                        let start = n / host * host;
                        let end = (start + host).min(xs.len());
                        let first = (start..end).find(|&l| active[l]).unwrap_or(start);
                        // readfirstlane writes a scalar even when this lane's EXEC is clear.
                        let (reg, val) = i.dsts[0];
                        st.env.insert(val, Opd::V(xs[first]));
                        st.out.insert((reg, false), xs[first]);
                    }
                }
                // The invocation of the group at that console lane, whatever its EXEC bit (the
                // console reads the lane regardless; every lane of the simulation runs the block).
                Some(u @ (LaneUse::ReadLane { .. } | LaneUse::ReadLaneDyn)) => {
                    let xs: Vec<u32> = sts
                        .iter()
                        .map(|st| rd(&st.env, i.srcs[0][0]).map(as_u32))
                        .collect::<Result<_, _>>()?;
                    let wave = if f.wave32 { 32 } else { 64 };
                    for n in 0..sts.len() {
                        let g0 = n / host * host;
                        let end = (g0 + host).min(xs.len());
                        let lane = match u {
                            LaneUse::ReadLane { lane } => u32::from(lane),
                            _ => as_u32(rd(&sts[n].env, i.srcs[1][0])?) % wave,
                        };
                        let x = (g0..end)
                            .find(|&l| sts[l].lane % wave == lane)
                            .map_or(0, |l| xs[l]);
                        let (reg, val) = i.dsts[0];
                        sts[n].env.insert(val, Opd::V(x));
                        sts[n].out.insert((reg, false), x);
                    }
                }
                // As on the console, the index and the value are scalars, uniform over the
                // wave: the lane the index names takes the value, every other lane keeps the
                // old one (EXEC does not gate the write).
                Some(LaneUse::WriteLaneDyn) => {
                    let wave = if f.wave32 { 32 } else { 64 };
                    let (reg, val) = i.dsts[0];
                    let old = i.imps.iter().find(|(r, _)| *r == reg).unwrap().1;
                    for st in &mut sts {
                        let idx = as_u32(rd(&st.env, i.srcs[1][0])?);
                        let x = if st.lane % wave == idx % wave {
                            as_u32(rd(&st.env, i.srcs[0][0])?)
                        } else {
                            as_u32(rd(&st.env, old)?)
                        };
                        st.env.insert(val, Opd::V(x));
                        st.out.insert((reg, false), x);
                    }
                }
                Some(LaneUse::MbcntMask { halves }) => {
                    // Reassemble by console index, independently of physical subgroups.
                    // This is also the reference used for shuffled invocation layouts.
                    let width = if f.wave32 { 32 } else { 64 };
                    let mut operands = Vec::new();
                    for st in &sts {
                        let mut words = [0; 2];
                        for (k, half) in halves.iter().enumerate() {
                            let src = i.srcs[k][0];
                            words[k] = match half {
                                Some(half) => {
                                    let mut word = 0;
                                    for other in &sts {
                                        if other.lane / width == st.lane / width
                                            && other.lane % width / 32 == u32::from(*half)
                                            && nonzero(rd(&other.env, src)?)
                                        {
                                            word |= 1 << (other.lane % 32);
                                        }
                                    }
                                    word
                                }
                                None => match rd(&st.env, src)? {
                                    Opd::V(x) => x,
                                    Opd::B(bit) => {
                                        if bit {
                                            u32::MAX
                                        } else {
                                            0
                                        }
                                    }
                                },
                            };
                        }
                        operands.push(words);
                    }
                    for (st, [mask, acc]) in sts.iter_mut().zip(operands) {
                        lane_inst(f, s, at, st, Some(Swap::Mbcnt(mask, acc)))?;
                    }
                }
                Some(
                    u @ (LaneUse::MaskWord { .. } | LaneUse::MaskFirst | LaneUse::BallotCount),
                ) if u != LaneUse::BallotCount || s.exchange.contains(&i.instr.at) => {
                    let exchange = s.exchange.contains(&i.instr.at);
                    let count_half =
                        crate::shader::structure::mask_count_half(f, &s.masks, i, s.cooperative);
                    let width = if exchange {
                        if f.wave32 {
                            32
                        } else {
                            64
                        }
                    } else {
                        host
                    };
                    // the lane mask as data of a bitwise operation is operand 1 or 0
                    let bitwise = matches!(i.instr.name(), "v_and_b32" | "v_or_b32" | "v_xor_b32");
                    let opd = usize::from(
                        bitwise && !matches!(i.srcs[0][0], Src::Val(v) if s.masks.is_mask(v)),
                    );
                    let positions: Vec<usize> = sts
                        .iter()
                        .enumerate()
                        .map(|(n, st)| if exchange { st.lane as usize } else { n })
                        .collect();
                    let mut results = Vec::new();
                    for n in 0..sts.len() {
                        let group = positions[n] / width;
                        let mut words = [0u32; 2];
                        for (j, st) in sts.iter().enumerate() {
                            if positions[j] / width != group {
                                continue;
                            }
                            let lane = positions[j] % width;
                            let half = lane / 32;
                            let src = match u {
                                LaneUse::MaskWord { half: wanted } if half == wanted as usize => {
                                    i.srcs[opd].first()
                                }
                                LaneUse::BallotCount if count_half.is_some() => {
                                    (count_half == Some(half as u8)).then(|| &i.srcs[0][0])
                                }
                                LaneUse::MaskFirst | LaneUse::BallotCount => i.srcs[0].get(half),
                                _ => None,
                            };
                            if src.is_some_and(|src| nonzero(rd(&st.env, *src).unwrap())) {
                                words[half] |= 1 << (lane % 32);
                            }
                        }
                        for (half, src) in i.srcs[opd].iter().enumerate() {
                            if matches!(src, Src::Val(v) if s.masks.uniform.get(v) == Some(&None)) {
                                let half = match u {
                                    LaneUse::MaskWord { half } => half as usize,
                                    LaneUse::BallotCount => count_half.map_or(half, usize::from),
                                    _ => half,
                                };
                                words[half] = if nonzero(rd(&sts[n].env, *src)?) {
                                    u32::MAX
                                } else {
                                    0
                                };
                            }
                        }
                        results.push(match u {
                            LaneUse::MaskWord { half } if bitwise => {
                                let w = words[half as usize];
                                let o = as_u32(rd(&sts[n].env, i.srcs[1 - opd][0])?);
                                match i.instr.name() {
                                    "v_and_b32" => w & o,
                                    "v_or_b32" => w | o,
                                    _ => w ^ o,
                                }
                            }
                            LaneUse::MaskWord { half } => words[half as usize],
                            LaneUse::BallotCount => words[0].count_ones() + words[1].count_ones(),
                            _ => {
                                let bits = u64::from(words[0]) | (u64::from(words[1]) << 32);
                                if bits == 0 {
                                    u32::MAX
                                } else {
                                    bits.trailing_zeros()
                                }
                            }
                        });
                    }
                    for (st, value) in sts.iter_mut().zip(results) {
                        lane_inst(f, s, at, st, Some(Swap::Result(value)))?;
                    }
                }
                Some(LaneUse::Swizzle { offset }) => {
                    let xs: Vec<u32> = sts
                        .iter()
                        .map(|st| rd(&st.env, i.srcs[0][0]).map(as_u32))
                        .collect::<Result<_, _>>()?;
                    let enabled: Vec<bool> = sts
                        .iter()
                        .map(|st| {
                            if s.guards[cb][k] != Guard::Active {
                                return true;
                            }
                            i.imps
                                .iter()
                                .find(|(r, _)| *r == Reg::ExecLo)
                                .map(|(_, src)| nonzero(rd(&st.env, *src).unwrap()))
                                .unwrap_or(true)
                        })
                        .collect();
                    let exchange = s.exchange.contains(&i.instr.at);
                    let positions: Vec<usize> = sts
                        .iter()
                        .enumerate()
                        .map(|(n, st)| if exchange { st.lane as usize } else { n })
                        .collect();
                    for (n, st) in sts.iter_mut().enumerate() {
                        let local = positions[n];
                        let l = (local % 32) as u32;
                        let off = u32::from(offset);
                        let source = if off >= 0xe000 {
                            (l.reverse_bits() >> 27 >> (off & 31).count_ones()) | (l & off & 31)
                        } else if off >= 0xc000 {
                            let amount = (off >> 5) & 31;
                            let rotated = if off & 0x400 != 0 {
                                l.wrapping_sub(amount)
                            } else {
                                l + amount
                            };
                            (l & off & 31) | (rotated & !off & 31)
                        } else {
                            ((l & (off & 31)) | ((off >> 5) & 31)) ^ ((off >> 10) & 31)
                        };
                        let wanted = (local & !31) | source as usize;
                        let j = positions.iter().position(|&p| p == wanted);
                        let x = j.filter(|&j| enabled[j]).map_or(0, |j| xs[j]);
                        lane_inst(f, s, at, st, Some(Swap::Result(x)))?;
                    }
                }
                Some(LaneUse::RowShift { amount, zero }) => {
                    let xs: Vec<_> = sts
                        .iter()
                        .map(|st| rd(&st.env, i.srcs[0][0]).map(as_u32))
                        .collect::<Result<_, _>>()?;
                    let old = i.imps.iter().find(|(r, _)| *r == i.dsts[0].0).unwrap().1;
                    for (n, st) in sts.iter_mut().enumerate() {
                        let x = if n % 16 >= usize::from(amount) {
                            xs[n - usize::from(amount)]
                        } else if zero {
                            0
                        } else {
                            as_u32(rd(&st.env, old)?)
                        };
                        lane_inst(f, s, at, st, Some(Swap::Result(x)))?;
                    }
                }
                Some(LaneUse::RowShl { amount, zero }) => {
                    let xs: Vec<_> = sts
                        .iter()
                        .map(|st| rd(&st.env, i.srcs[0][0]).map(as_u32))
                        .collect::<Result<_, _>>()?;
                    let old = i.imps.iter().find(|(r, _)| *r == i.dsts[0].0).unwrap().1;
                    for (n, st) in sts.iter_mut().enumerate() {
                        let x = if n % 16 + usize::from(amount) < 16 {
                            xs[n + usize::from(amount)]
                        } else if zero {
                            0
                        } else {
                            as_u32(rd(&st.env, old)?)
                        };
                        lane_inst(f, s, at, st, Some(Swap::Result(x)))?;
                    }
                }
                Some(LaneUse::RowMirror) => {
                    let xs: Vec<_> = sts
                        .iter()
                        .map(|st| rd(&st.env, i.srcs[0][0]).map(as_u32))
                        .collect::<Result<_, _>>()?;
                    for (n, st) in sts.iter_mut().enumerate() {
                        let source = (n & !15) | (15 - n % 16);
                        lane_inst(f, s, at, st, Some(Swap::Result(xs[source])))?;
                    }
                }
                Some(LaneUse::Quad { sel }) => {
                    let xs: Vec<u32> = sts
                        .iter()
                        .map(|st| rd(&st.env, i.srcs[0][0]).map(as_u32))
                        .collect::<Result<_, _>>()?;
                    let dpp = i.instr.dpp.is_some();
                    let enabled: Vec<bool> = sts
                        .iter()
                        .map(|st| {
                            i.instr.name() != "ds_swizzle_b32"
                                || s.guards[cb][k] != Guard::Active
                                || i.imps
                                    .iter()
                                    .find(|(r, _)| *r == Reg::ExecLo)
                                    .is_none_or(|(_, src)| nonzero(rd(&st.env, *src).unwrap()))
                        })
                        .collect();
                    for (n, st) in sts.iter_mut().enumerate() {
                        let source = (n & !3) | sel[n & 3] as usize;
                        let x = if source < xs.len() && enabled[source] {
                            xs[source]
                        } else {
                            0
                        };
                        lane_inst(
                            f,
                            s,
                            at,
                            st,
                            Some(if dpp {
                                Swap::Source(x)
                            } else {
                                Swap::Result(x)
                            }),
                        )?;
                    }
                }
                Some(u @ (LaneUse::MaskZero { eq } | LaneUse::MasksEqual { eq })) => {
                    // the two operands' bits per lane, and the group's answer
                    let bit = |st: &LaneSt, k: usize| {
                        i.srcs[k].iter().try_fold(false, |a, &d| {
                            rd(&st.env, d).map(|o| a | (as_u32(o) & 1 != 0))
                        })
                    };
                    let (mut a, mut b) = (Vec::new(), Vec::new());
                    for st in &sts {
                        a.push(bit(st, 0)?);
                        b.push(bit(st, 1)?);
                    }
                    for n in 0..sts.len() {
                        let g0 = n / host * host;
                        let group = g0..(g0 + host).min(sts.len());
                        let same = if matches!(u, LaneUse::MaskZero { .. }) {
                            !group.clone().any(|k| a[k] | b[k])
                        } else {
                            group.clone().all(|k| a[k] == b[k])
                        };
                        let flag = same == eq;
                        lane_inst(f, s, at, &mut sts[n], Some(Swap::Result(u32::from(flag))))?;
                    }
                }
                Some(
                    u @ (LaneUse::BallotCount
                    | LaneUse::FirstSet
                    | LaneUse::Rank
                    | LaneUse::ExecFirst
                    | LaneUse::ReadHostLane),
                ) => {
                    // the lane's bit of the mask operand, and its lane operand / count source
                    let bits: Vec<bool> = sts
                        .iter()
                        .map(|st| {
                            i.srcs[0].iter().try_fold(false, |a, &d| {
                                rd(&st.env, d).map(|o| a | (as_u32(o) & 1 != 0))
                            })
                        })
                        .collect::<Result<_, _>>()?;
                    let src = |st: &LaneSt, k: usize| rd(&st.env, i.srcs[k][0]).map(as_u32);
                    let vals: Vec<u32> = sts
                        .iter()
                        .map(|st| match u {
                            LaneUse::ReadHostLane | LaneUse::Rank => {
                                src(st, if u == LaneUse::ReadHostLane { 0 } else { 1 })
                            }
                            _ => Ok(0),
                        })
                        .collect::<Result<_, _>>()?;
                    let mut res = Vec::new();
                    for n in 0..sts.len() {
                        let g0 = n / host * host;
                        let group = g0..(g0 + host).min(sts.len());
                        res.push(match u {
                            LaneUse::BallotCount => {
                                bits[group].iter().filter(|b| **b).count() as u32
                            }
                            LaneUse::FirstSet | LaneUse::ExecFirst => bits[group]
                                .iter()
                                .position(|b| *b)
                                .map_or(u32::MAX, |p| p as u32),
                            LaneUse::Rank => {
                                // wave64: the low count sees lanes 0..32, the high one 32..64
                                let hi = i.instr.name() == "v_mbcnt_hi_u32_b32";
                                let half = |k: usize| f.wave32 || (k - g0 >= 32) == hi;
                                vals[n].wrapping_add(
                                    (g0..n).filter(|&k| bits[k] && half(k)).count() as u32,
                                )
                            }
                            _ => {
                                // the lane operand is a host lane of the group
                                let lane =
                                    src(&sts[n], 1)? as usize & if f.wave32 { 31 } else { 63 };
                                vals[g0 + lane]
                            }
                        });
                    }
                    for (st, x) in sts.iter_mut().zip(res) {
                        lane_inst(f, s, at, st, Some(Swap::Result(x)))?;
                    }
                }
                _ => {
                    for st in &mut sts {
                        lane_inst(f, s, at, st, None)?;
                    }
                }
            }
            // ISA SCC is a wave scalar even when its producer is a mask operation.
            if s.cooperative {
                for &(reg, val) in &i.dsts {
                    if reg == Reg::Scc && s.masks.scc_of.contains_key(&val) {
                        for group in sts.chunks_mut(64) {
                            let any = group.iter().any(|st| nonzero(st.env[&val]));
                            for st in group {
                                st.env.insert(val, Opd::V(u32::from(any)));
                                st.out.insert((reg, false), u32::from(any));
                            }
                        }
                    }
                }
            }
        }
        let next = match &blk.term {
            Term::End => return Ok(sts.into_iter().map(|st| st.out).collect()),
            Term::Jump(t) => *t,
            Term::Branch {
                op,
                cond,
                taken,
                fall,
            } => {
                let mut gos = Vec::new();
                for st in &sts {
                    let go = match &s.branches[cb] {
                        Some(BranchKind::Lane(t) | BranchKind::Wave(t)) => {
                            let bit = nonzero(st.env[&t.vals[0]]);
                            bit == t.taken_when_set
                        }
                        _ => {
                            let nz = cond
                                .iter()
                                .map(|(_, c)| rd(&st.env, *c).map(nonzero))
                                .collect::<Result<Vec<_>, _>>()?
                                .into_iter()
                                .any(|x| x);
                            let set = matches!(
                                *op,
                                "s_cbranch_scc1" | "s_cbranch_vccnz" | "s_cbranch_execnz"
                            );
                            !cond.is_empty() && nz == set
                        }
                    };
                    gos.push(go);
                }
                if let Some(BranchKind::Wave(t)) = &s.branches[cb] {
                    let width = if s.exchange.contains(&blk.at) {
                        64
                    } else {
                        host
                    };
                    for group in gos.chunks_mut(width) {
                        // Vote on the mask before applying execz/vccz/SCC0's inversion.
                        let any = group.contains(&t.taken_when_set);
                        group.fill(any == t.taken_when_set);
                    }
                }
                assert!(
                    gos.iter().all(|g| *g == gos[0]) || sts.len() == 1,
                    "the lanes of a lock-step wave take different paths"
                );
                if gos[0] {
                    *taken
                } else {
                    *fall
                }
            }
        };
        prev = Some(cb);
        cb = next;
    }
    panic!("the program does not end");
}

fn get(out: &Out, r: Reg) -> u32 {
    out.get(&(r, true))
        .or_else(|| out.get(&(r, false)))
        .copied()
        .unwrap_or_else(|| panic!("{r} was not written: {out:?}"))
}

// ---------------------------------------------------------------------------------------
// Validation

pub(crate) fn validate(words: &[u32]) {
    static N: AtomicUsize = AtomicUsize::new(0);
    if Command::new("spirv-val").arg("--version").output().is_err() {
        eprintln!("spirv-val is not in PATH: validation skipped");
        return;
    }
    let path = std::env::temp_dir().join(format!(
        "nativ64-spirv-{}-{}.spv",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    let r = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.2"])
        .arg(&path)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(
        r.status.success(),
        "spirv-val: {}",
        String::from_utf8_lossy(&r.stderr)
    );
}

fn module_of(f: &Func) -> Result<Vec<u32>, SpirvError> {
    let s = structure(f).unwrap_or_else(|e| panic!("{e}"));
    let p = translate(f, &s)?;
    validate(&p.words);
    Ok(p.words)
}

/// Synthetic appended constants at byte 0x104, addressed from s_getpc at byte 0.
pub(super) fn pc_func(offset: &[&str], loads: &[&str], count: usize) -> Func {
    let mut lines = vec![
        "[w64] s_getpc_b64 s[0:1]",
        "[w64] s_add_u32 s0, s0, 0x100",
        "[w64] s_addc_u32 s1, s1, 0",
    ];
    lines.extend_from_slice(offset);
    lines.extend_from_slice(loads);
    let mut c = code(&lines);
    assert!(c.len() <= 0x104);
    c.resize(0x104, 0);
    for k in 0..count {
        c.extend((0x80000000 | k as u32).to_le_bytes());
    }
    build(&c, 0, false, &EntryRegs::new().with_sgprs(8..12)).unwrap()
}

/// Same as `pc_func`, in a wave32 program (no line carries the `[w64]` prefix).
pub(super) fn pc_func32(offset: &[&str], loads: &[&str], count: usize) -> Func {
    let mut lines = vec![
        "s_getpc_b64 s[6:7]",
        "s_add_u32 s0, s0, 1",
        "s_addc_u32 s1, s1, 0",
    ];
    lines.extend_from_slice(offset);
    lines.extend_from_slice(loads);
    let mut c = code(&lines);
    assert!(c.len() <= 0x104);
    c.resize(0x104, 0);
    for k in 0..count {
        c.extend((0x80000000 | k as u32).to_le_bytes());
    }
    build(
        &c,
        0,
        true,
        &EntryRegs::new().with_sgprs(0..16).with_vgprs(0..8),
    )
    .unwrap()
}

#[test]
fn pc_relative_loads_use_bounded_constant_arrays() {
    let bounded = ["[w64] s_and_b32 s6, s8, 31", "[w64] s_lshl_b32 s6, s6, 2"];
    for (load, n, first) in [
        ("[w64] s_load_dword s4, s[0:1], s6", 1, 4),
        ("[w64] s_load_dwordx2 s[4:5], s[0:1], s6", 2, 4),
        ("[w64] s_load_dwordx4 s[16:19], s[0:1], s6", 4, 16),
        ("[w64] s_load_dwordx8 s[16:23], s[0:1], s6", 8, 16),
        ("[w64] s_load_dwordx16 s[16:31], s[0:1], s6", 16, 16),
    ] {
        let f = pc_func(&bounded, &[load, load], 31 + n);
        let st = structure(&f).unwrap();
        let p = translate(&f, &st).unwrap();
        validate(&p.words);
        // The two loads share one initializer, containing exactly the reachable native
        // constants. Code, padding and spare constant words are not materialized.
        let mut at = 5;
        let mut arrays = 0;
        let mut constants = HashMap::new();
        while at < p.words.len() {
            let len = (p.words[at] >> 16) as usize;
            if p.words[at] & 0xffff == spirv::Op::Constant as u32 && len == 4 {
                constants.insert(p.words[at + 2], p.words[at + 3]);
            }
            if p.words[at] & 0xffff == spirv::Op::ConstantComposite as u32 {
                arrays += 1;
                assert_eq!(len - 3, 31 + n);
                let values: Vec<_> = p.words[at + 3..at + len]
                    .iter()
                    .map(|id| constants[id])
                    .collect();
                assert_eq!(
                    values,
                    (0..31 + n)
                        .map(|k| 0x80000000 | k as u32)
                        .collect::<Vec<_>>()
                );
            }
            at += len;
        }
        assert_eq!(arrays, 1);
        let run = runner(&p);
        for input in [0, 1, 31, 63, u32::MAX] {
            let want = (0..n)
                .map(|j| {
                    (
                        (Reg::S((first + j) as u16), false),
                        0x80000000 | ((input & 31) + j as u32),
                    )
                })
                .collect();
            on_gpu(&run, &p, &[load], &[(Reg::S(8), input)], &want);
        }
        // A real stage must also avoid the backend's arbitrary-memory-address refusal.
        let io = crate::shader::io::StageIo::Compute(crate::shader::io::CsIo {
            user: 8..12,
            tables: Default::default(),
            whole_heap: false,
            group: [64, 1, 1],
            group_ids: Vec::new(),
            thread_ids: 0,
            used: Vec::new(),
            lds_bytes: 0,
            spill: false,
            constants: Default::default(),
        });
        let t = super::emit::translate_io(&f, &st, &io, Default::default()).unwrap();
        validate(&t.words);
        assert!(!t.memory_addresses);
    }
    // An unaligned SGPR offset loses its low bits independently of the immediate.
    let f = pc_func(
        &["[w64] s_and_b32 s6, s8, 31"],
        &["[w64] s_load_dword s4, s[0:1], s6 offset:0x4"],
        9,
    );
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    let run = runner(&p);
    for input in [0, 3, 7, 31] {
        let want = [((Reg::S(4), false), 0x80000000 | ((input & 31) / 4 + 1))].into();
        on_gpu(&run, &p, &[], &[(Reg::S(8), input)], &want);
    }
}

#[test]
fn pc_relative_loads_refuse_unproved_or_external_addresses() {
    let load = "[w64] s_load_dword s4, s[0:1], s6";
    for (offset, loads, size, reason) in [
        (
            vec!["[w64] s_and_b32 s6, s8, 31", "[w64] s_lshl_b32 s6, s6, 12"],
            vec![load],
            31 * 1024 + 1,
            "exceeds 16384 dwords",
        ),
        (
            vec!["[w64] s_and_b32 s6, s8, 31"],
            vec!["[w64] s_load_dword s4, s[0:1], s6 offset:-0x4"],
            32,
            "may be negative",
        ),
        (
            vec![],
            vec!["[w64] s_load_dword s4, s[0:1], 0x100"],
            32,
            "complete load range",
        ),
    ] {
        let f = pc_func(&offset, &loads, size);
        let err = module_of(&f).unwrap_err();
        assert!(
            matches!(err, SpirvError::Unsupported(ref u) if u.op.contains(reason)),
            "{err}"
        );
    }
}

/// An offset with no proof that it stays in the data is clamped to the embedded constants, and
/// counted: an index inside the table reads its entry, any other one reads inside the table.
#[test]
fn pc_relative_loads_clamp_an_unproven_index_to_the_constant_data() {
    let load = ["[w64] s_load_dword s4, s[0:1], s6"];
    for (offset, size, inputs) in [
        // a register offset nothing bounds
        (
            vec!["[w64] s_mov_b32 s6, s8"],
            32,
            [(0, 0), (8, 2), (124, 31), (128, 31), (u32::MAX - 3, 31)],
        ),
        // a proven bound wider than the table
        (
            vec!["[w64] s_and_b32 s6, s8, 31", "[w64] s_lshl_b32 s6, s6, 2"],
            31,
            [(0, 0), (8, 8), (30, 30), (31, 30), (u32::MAX, 30)],
        ),
    ] {
        let f = pc_func(&offset, &load, size);
        let p = super::emit::translate(&f, &structure(&f).unwrap()).unwrap();
        validate(&p.words);
        assert_eq!(p.clamped, 1);
        for (input, entry) in inputs {
            on_gpu(
                &runner(&p),
                &p,
                &[],
                &[(Reg::S(8), input)],
                &[((Reg::S(4), false), 0x80000000 | entry)].into(),
            );
        }
    }
    // a proven load is not clamped
    let f = pc_func(&["[w64] s_and_b32 s6, s8, 31"], &load, 32);
    assert_eq!(
        super::emit::translate(&f, &structure(&f).unwrap())
            .unwrap()
            .clamped,
        0
    );
}

/// A table index converted from a float: no instruction bounds it, the vector address is
/// clamped to the table.
#[test]
fn pc_relative_global_loads_clamp_a_float_derived_index() {
    let lines = [
        "[w64] v_mov_b32 v1, s8",
        "[w64] v_cvt_i32_f32 v2, v1",
        "[w64] v_ashrrev_i32 v3, 31, v2",
        "[w64] v_lshlrev_b64 v[5:6], 2, v[2:3]",
        "[w64] v_add_co_u32 v5, vcc, v5, s0",
        "[w64] v_add_co_ci_u32 v6, vcc, s1, v6, vcc",
    ];
    let load = ["[w64] global_load_dword v7, v[5:6], off"];
    let f = pc_func(&lines, &load, 8);
    let p = super::emit::translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    assert_eq!(p.clamped, 1);
    for (index, entry) in [
        (0.0f32, 0),
        (3.7, 3),
        (7.0, 7),
        (8.0, 7),
        (1.0e6, 7),
        // below the constants, the padding after the code; further below, the last entry
        (-2.0, u32::MAX),
        (-1.0e6, 7),
    ] {
        on_gpu(
            &runner(&p),
            &p,
            &[],
            &[(Reg::S(8), index.to_bits())],
            &[(
                (Reg::V(7), false),
                if entry == u32::MAX {
                    0
                } else {
                    0x80000000 | entry
                },
            )]
            .into(),
        );
    }
}

/// These synthetic programs are a fixture survey, not a frequency claim about the corpus.
fn pc_address_shapes() -> Vec<(&'static str, Func)> {
    let bounded = ["[w64] s_and_b32 s6, s8, 31", "[w64] s_lshl_b32 s6, s6, 2"];
    let add = ["[w64] s_add_u32 s0, s0, s6", "[w64] s_addc_u32 s1, s1, 0"];
    let mut cases = Vec::new();
    for (name, construction, load) in [
        (
            "bounded add/carry",
            add.to_vec(),
            "[w64] s_load_dword s4, s[0:1], 0",
        ),
        (
            "commuted add",
            vec!["[w64] s_add_u32 s0, s6, s0", add[1]],
            "[w64] s_load_dword s4, s[0:1], 0",
        ),
        (
            "pair copy",
            vec![add[0], add[1], "[w64] s_mov_b64 s[2:3], s[0:1]"],
            "[w64] s_load_dword s4, s[2:3], 0",
        ),
        (
            "split copies",
            vec![
                add[0],
                add[1],
                "[w64] s_mov_b32 s2, s0",
                "[w64] s_mov_b32 s3, s1",
            ],
            "[w64] s_load_dword s4, s[2:3], 0",
        ),
    ] {
        let mut lines = bounded.to_vec();
        lines.extend(construction);
        cases.push((name, pc_func(&lines, &[load], 32)));
    }
    let branch = [
        "[w64] s_cmp_eq_u32 s8, 0",
        "[w64] s_cbranch_scc0 3",
        "[w64] s_add_u32 s0, s0, 4",
        "[w64] s_addc_u32 s1, s1, 0",
        "[w64] s_branch 2",
        "[w64] s_add_u32 s0, s0, 8",
        "[w64] s_addc_u32 s1, s1, 0",
    ];
    let mut lines = bounded.to_vec();
    lines.extend(branch);
    cases.push((
        "constant address phi",
        pc_func(&lines, &["[w64] s_load_dword s4, s[0:1], s6"], 34),
    ));
    let mut lines = bounded.to_vec();
    lines.extend(add);
    lines.extend(branch);
    cases.push((
        "paired dynamic address phis",
        pc_func(&lines, &["[w64] s_load_dword s4, s[0:1], 0"], 34),
    ));
    cases
}

#[test]
fn pc_relative_address_shapes() {
    let mut refused = Vec::new();
    for (name, f) in pc_address_shapes() {
        let p = match translate(&f, &structure(&f).unwrap()) {
            Ok(p) => p,
            Err(e) => {
                refused.push(format!("{name}: {e}"));
                continue;
            }
        };
        validate(&p.words);
        assert!(
            !p.outputs.iter().any(|a| matches!(a.0, Reg::S(0..=3))),
            "code addresses must not become numeric probe outputs: {name}"
        );
        let run = runner(&p);
        for input in [0, 1, 3, 31, 63, u32::MAX] {
            let index = (input & 31)
                + if name.contains("phi") {
                    if input == 0 {
                        1
                    } else {
                        2
                    }
                } else {
                    0
                };
            let want = [((Reg::S(4), false), 0x80000000 | index)].into();
            on_gpu(&run, &p, &[], &[(Reg::S(8), input)], &want);
        }
        let io = crate::shader::io::StageIo::Compute(crate::shader::io::CsIo {
            user: 8..12,
            tables: Default::default(),
            whole_heap: false,
            group: [64, 1, 1],
            group_ids: Vec::new(),
            thread_ids: 0,
            used: Vec::new(),
            lds_bytes: 0,
            spill: false,
            constants: Default::default(),
        });
        let t = super::emit::translate_io(&f, &structure(&f).unwrap(), &io, Default::default())
            .unwrap();
        validate(&t.words);
        assert!(!t.memory_addresses, "{name}");
    }
    eprintln!("PC address fixtures: {}/6 refused", refused.len());
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}

#[test]
fn pc_relative_dynamic_bases_preserve_alignment_and_load_widths() {
    let add = [
        "[w64] s_and_b32 s6, s8, 31",
        "[w64] s_lshl_b32 s6, s6, 2",
        "[w64] s_add_u32 s0, s0, s6",
        "[w64] s_addc_u32 s1, s1, 0",
    ];
    for (load, n, first) in [
        ("[w64] s_load_dword s4, s[0:1], 0", 1, 4),
        ("[w64] s_load_dwordx2 s[4:5], s[0:1], 0", 2, 4),
        ("[w64] s_load_dwordx4 s[16:19], s[0:1], 0", 4, 16),
        ("[w64] s_load_dwordx8 s[16:23], s[0:1], 0", 8, 16),
        ("[w64] s_load_dwordx16 s[16:31], s[0:1], 0", 16, 16),
    ] {
        let f = pc_func(&add, &[load], 31 + n);
        let p = translate(&f, &structure(&f).unwrap()).unwrap();
        validate(&p.words);
        let run = runner(&p);
        for input in [0, 1, 31, u32::MAX] {
            let want = (0..n)
                .map(|j| {
                    (
                        (Reg::S((first + j) as u16), false),
                        0x80000000 | ((input & 31) + j as u32),
                    )
                })
                .collect();
            on_gpu(&run, &p, &[], &[(Reg::S(8), input)], &want);
        }
        let f = pc_func(&add, &[load], 30 + n);
        let e = module_of(&f).unwrap_err().to_string();
        assert!(e.contains("not proven in bounds"), "{e}");
    }
    // Low bits of the computed base and the SGPR offset are discarded separately.
    let f = pc_func(
        &[add[0], add[2], add[3]],
        &["[w64] s_load_dword s4, s[0:1], s6 offset:0x4"],
        16,
    );
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    let run = runner(&p);
    for input in [0, 3, 7, 31] {
        let want = [(
            (Reg::S(4), false),
            0x80000000 | (2 * ((input & 31) / 4) + 1),
        )]
        .into();
        on_gpu(&run, &p, &[], &[(Reg::S(8), input)], &want);
    }
}

#[test]
fn pc_relative_address_construction_refusal_edges() {
    let mask = "[w64] s_and_b32 s6, s8, 31";
    let add = "[w64] s_add_u32 s0, s0, s6";
    let carry = "[w64] s_addc_u32 s1, s1, 0";
    let load = "[w64] s_load_dword s4, s[0:1], 0";
    for (lines, loads, reason) in [
        (
            vec!["[w64] s_add_u32 s0, s0, s8", carry],
            vec![load],
            "s_add_u32",
        ),
        (
            vec![mask, "[w64] s_lshl_b32 s6, s6, 31", add, carry],
            vec![load],
            "s_add_u32",
        ),
        (vec![mask, add], vec![load], "high address does not match"),
        (
            vec![mask, add, "[w64] s_addc_u32 s1, s1, 1"],
            vec![load],
            "s_addc_u32",
        ),
        (
            vec![mask, add, "[w64] s_cmp_eq_u32 s8, 0", carry],
            vec![load],
            "s_addc_u32",
        ),
        (
            vec![mask, "[w64] s_sub_u32 s0, s0, s6"],
            vec![load],
            "s_sub_u32",
        ),
        (
            vec![
                mask,
                add,
                carry,
                "[w64] s_mov_b64 s[2:3], s[0:1]",
                "[w64] s_mov_b32 s0, s8",
            ],
            vec![load],
            "low address has no proven",
        ),
        (
            vec![
                mask,
                add,
                carry,
                "[w64] s_mov_b32 s2, s0",
                "[w64] s_mov_b32 s3, s1",
                "[w64] s_add_u32 s2, s0, s6",
            ],
            vec!["[w64] s_load_dword s4, s[2:3], 0"],
            "high address does not match",
        ),
        (
            vec![mask, add, "[w64] s_mov_b32 s6, scc", carry],
            vec!["[w64] s_load_dword s4, s[0:1], s6"],
            "no proven unsigned bounds",
        ),
    ] {
        let f = pc_func(&lines, &loads, 32);
        let e = module_of(&f).unwrap_err();
        assert!(matches!(e, SpirvError::Unsupported(_)), "{e}");
        // an unbounded offset is clamped, any broken address construction is refused
        assert!(
            (e.to_string().contains(reason) && e.to_string().contains(" at +0x"))
                || e.to_string().contains("not proven in bounds"),
            "{e}"
        );
    }
    // A code/numeric phi and a loop-carried code recurrence cannot establish a proof.
    for lines in [
        vec![
            "[w64] s_cmp_eq_u32 s8, 0",
            "[w64] s_cbranch_scc0 3",
            "[w64] s_add_u32 s0, s0, 4",
            carry,
            "[w64] s_branch 2",
            "[w64] s_mov_b32 s0, s8",
            "[w64] s_mov_b32 s1, 0",
        ],
        vec![
            mask,
            add,
            carry,
            "[w64] s_cmp_eq_u32 s8, 0",
            "[w64] s_cbranch_scc1 -4",
        ],
    ] {
        let f = pc_func(&lines, &[load], 32);
        let e = module_of(&f).unwrap_err();
        assert!(e.to_string().contains("PC-relative phi"), "{e}");
    }
}

#[test]
fn pc_relative_copies_after_paired_phis() {
    let f = pc_func(
        &[
            "[w64] s_and_b32 s6, s8, 31",
            "[w64] s_lshl_b32 s6, s6, 2",
            "[w64] s_add_u32 s0, s0, s6",
            "[w64] s_addc_u32 s1, s1, 0",
            "[w64] s_cmp_eq_u32 s8, 0",
            "[w64] s_cbranch_scc0 3",
            "[w64] s_add_u32 s0, s0, 4",
            "[w64] s_addc_u32 s1, s1, 0",
            "[w64] s_branch 2",
            "[w64] s_add_u32 s0, s0, 8",
            "[w64] s_addc_u32 s1, s1, 0",
            "[w64] s_mov_b64 s[2:3], s[0:1]",
        ],
        &["[w64] s_load_dword s4, s[2:3], 0"],
        34,
    );
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    let run = runner(&p);
    for input in [0, 1, 31, u32::MAX] {
        let want = [(
            (Reg::S(4), false),
            0x80000000 | ((input & 31) + if input == 0 { 1 } else { 2 }),
        )]
        .into();
        on_gpu(&run, &p, &[], &[(Reg::S(8), input)], &want);
    }
}

/// A loop that reads a table appended to the program, one dword per iteration: the counter
/// starts at 0 and goes back to the loop while `counter + 1 != 4`, so it indexes words 0 to 3;
/// the byte offset is the counter sign-extended to 64 bits and shifted, its high half added
/// to the address's.
const PC_COUNTED_LOOP: [&str; 13] = [
    "[w64] s_mov_b32 s9, 0",
    "[w64] s_mov_b32 s4, 0",
    "[w64] s_mov_b32 s6, s9",
    "[w64] s_ashr_i32 s7, s9, 31",
    "[w64] s_lshl_b64 s[6:7], s[6:7], 2",
    "[w64] s_add_u32 s2, s6, s0",
    "[w64] s_addc_u32 s3, s7, s1",
    "[w64] s_load_dword s5, s[2:3], 0",
    "[w64] s_add_u32 s4, s4, s5",
    "[w64] s_add_i32 s9, s9, 1",
    "[w64] s_cmp_eq_u32 s9, 4",
    "[w64] s_cbranch_scc0 -11",
    // the console compiler's rotated form: the counter's copy opens the loop, entered past it
    "[w64] s_branch 1",
];

fn edit_step(d: u32) -> Vec<&'static str> {
    let mut lines = PC_COUNTED_LOOP[..12].to_vec();
    lines[9] = Box::leak(format!("[w64] s_add_i32 s9, s9, {d}").into_boxed_str());
    lines
}

#[test]
fn pc_relative_counted_loops_read_their_table() {
    let rotated = [
        &PC_COUNTED_LOOP[..2],
        &[PC_COUNTED_LOOP[12], "[w64] s_mov_b32 s9, s10"],
        &PC_COUNTED_LOOP[2..9],
        &[
            "[w64] s_add_i32 s10, s9, 1",
            "[w64] s_cmp_eq_u32 s10, 4",
            "[w64] s_cbranch_scc0 -12",
        ],
    ]
    .concat();
    for lines in [&PC_COUNTED_LOOP[..12], &rotated[..]] {
        let f = pc_func(lines, &[], 4);
        let p = translate(&f, &structure(&f).unwrap()).unwrap();
        validate(&p.words);
        // words 0x80000000 | k for k in 0..4
        let want = [((Reg::S(4), false), 6)].into();
        on_gpu(&runner(&p), &p, &[], &[(Reg::S(8), 0)], &want);
    }
    // a step of 2 from 0 meets the limit 4 exactly: it reads words 0 and 2
    let f = pc_func(&edit_step(2), &[], 4);
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    on_gpu(
        &runner(&p),
        &p,
        &[],
        &[(Reg::S(8), 0)],
        &[((Reg::S(4), false), 2)].into(),
    );
    let edit = |k: usize, line: &'static str| {
        let mut lines = PC_COUNTED_LOOP[..12].to_vec();
        lines[k] = line;
        lines
    };
    // back to the loop only when the counter reaches the limit: it never does, the first
    // read is the only one (the equality edge keeps no value but 4)
    let f = pc_func(&edit(11, "[w64] s_cbranch_scc1 -11"), &[], 1);
    assert!(module_of(&f).is_ok());
    for (lines, words) in [
        // the last iteration reads past a three-word table
        (PC_COUNTED_LOOP[..12].to_vec(), 3),
        // a step of 3 jumps over the limit
        (edit_step(3), 4),
        // a step of 2 from 1 never meets the limit 4
        (
            {
                let mut l = edit_step(2);
                l[0] = "[w64] s_mov_b32 s9, 1";
                l
            },
            8,
        ),
        // a start at the limit or at an unknown value
        (edit(0, "[w64] s_mov_b32 s9, 4"), 8),
        (edit(0, "[w64] s_mov_b32 s9, s8"), 8),
    ] {
        let f = pc_func(&lines, &[], words);
        let e = module_of(&f).unwrap_err();
        assert!(e.to_string().contains("PC-relative"), "{lines:?}: {e}");
    }
}

/// A table loop unrolled three times: three reads per trip at the counter, `counter + 1` and
/// `counter + 2` (adds chained on adds), then back while `counter + 3 <= 8` (an unsigned
/// `s_cmp_gt_u32` guard). The counter takes 0, 3 and 6, so words 0 to 8 are read.
fn pc_unrolled_loop(guard: &'static str, branch: &'static str) -> Vec<&'static str> {
    let read = |r: &'static str| -> Vec<&'static str> {
        let leak = |l: String| -> &'static str { Box::leak(l.into_boxed_str()) };
        vec![
            leak(format!("[w64] s_mov_b32 s6, {r}")),
            leak(format!("[w64] s_ashr_i32 s7, {r}, 31")),
            "[w64] s_lshl_b64 s[6:7], s[6:7], 2",
            "[w64] s_add_u32 s2, s6, s0",
            "[w64] s_addc_u32 s3, s7, s1",
            "[w64] s_load_dword s5, s[2:3], 0",
            "[w64] s_add_u32 s4, s4, s5",
        ]
    };
    [
        vec!["[w64] s_mov_b32 s9, 0", "[w64] s_mov_b32 s4, 0"],
        read("s9"),
        vec!["[w64] s_add_i32 s10, s9, 1"],
        read("s10"),
        vec!["[w64] s_add_i32 s10, s10, 1"],
        read("s10"),
        vec!["[w64] s_add_i32 s9, s10, 1", guard, branch],
    ]
    .concat()
}

#[test]
fn pc_relative_unrolled_loops_with_ordered_guards_read_their_table() {
    let (gt, back) = ("[w64] s_cmp_gt_u32 s9, 8", "[w64] s_cbranch_scc0 -29");
    let f = pc_func(&pc_unrolled_loop(gt, back), &[], 9);
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    // words 0x80000000 | k for k in 0..9
    let want = [((Reg::S(4), false), 0x80000024)].into();
    on_gpu(&runner(&p), &p, &[], &[], &want);
    // the same guard written `8 < counter`, and `counter >= 9`
    for (guard, branch) in [
        ("[w64] s_cmp_lt_u32 8, s9", back),
        ("[w64] s_cmp_ge_u32 s9, 9", back),
        ("[w64] s_cmp_le_u32 s9, 8", "[w64] s_cbranch_scc1 -29"),
    ] {
        let f = pc_func(&pc_unrolled_loop(guard, branch), &[], 9);
        assert!(module_of(&f).is_ok(), "{guard} {branch}");
    }
    for (guard, branch, words) in [
        // the last trip reads past an eight-word table
        (gt, back, 8),
        // a counter of 9 passes `<= 9`: words 9 to 11 are read too
        ("[w64] s_cmp_gt_u32 s9, 9", back, 9),
        // a signed compare bounds no unsigned counter
        ("[w64] s_cmp_gt_i32 s9, 8", back, 9),
        // an equality the step jumps over bounds nothing
        ("[w64] s_cmp_eq_u32 s9, 8", back, 9),
    ] {
        let f = pc_func(&pc_unrolled_loop(guard, branch), &[], words);
        let e = module_of(&f).unwrap_err();
        assert!(
            e.to_string().contains("PC-relative"),
            "{guard} {branch}: {e}"
        );
    }
    // a start nothing bounds
    let mut lines = pc_unrolled_loop(gt, back);
    lines[0] = "[w64] s_mov_b32 s9, s8";
    let e = module_of(&pc_func(&lines, &[], 9)).unwrap_err();
    assert!(e.to_string().contains("PC-relative"), "{e}");
}

/// A table loop unrolled twice: reads at the counter and at `counter + 1` (two chained adds,
/// `counter += 2`), then back while the counter differs from the exit value `n` of an
/// equality test. Counter starts at `start`.
fn pc_two_add_loop(
    start: &'static str,
    guard: &'static str,
    branch: &'static str,
) -> Vec<&'static str> {
    let read = |r: &'static str| -> Vec<&'static str> {
        let leak = |l: String| -> &'static str { Box::leak(l.into_boxed_str()) };
        vec![
            leak(format!("[w64] s_mov_b32 s6, {r}")),
            leak(format!("[w64] s_ashr_i32 s7, {r}, 31")),
            "[w64] s_lshl_b64 s[6:7], s[6:7], 2",
            "[w64] s_add_u32 s2, s6, s0",
            "[w64] s_addc_u32 s3, s7, s1",
            "[w64] s_load_dword s5, s[2:3], 0",
            "[w64] s_add_u32 s4, s4, s5",
        ]
    };
    [
        vec![start, "[w64] s_mov_b32 s4, 0"],
        read("s9"),
        vec!["[w64] s_add_i32 s10, s9, 1"],
        read("s10"),
        vec!["[w64] s_add_i32 s9, s10, 1", guard, branch],
    ]
    .concat()
}

#[test]
fn pc_relative_two_add_loops_with_equality_exits_read_their_table() {
    let (zero, one) = ("[w64] s_mov_b32 s9, 0", "[w64] s_mov_b32 s9, 1");
    let (eq, back) = ("[w64] s_cmp_eq_u32 s9, 4", "[w64] s_cbranch_scc0 -20");
    // the counter takes 0 and 2 (and 1, 3 in the second read): words 0 to 3
    let f = pc_func(&pc_two_add_loop(zero, eq, back), &[], 4);
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    // words 0x80000000 | k for k in 0..4: the four high bits cancel in the sum (4 * 2^31
    // wraps to 0), so the last word read, left in s5, shows the table's high bit came through
    let want: Out = [
        ((Reg::S(4), false), 0x00000006),
        ((Reg::S(5), false), 0x80000003),
    ]
    .into();
    // `on_gpu` skips a wanted register the module does not output
    assert!(
        want.keys().all(|k| p.outputs.contains(k)),
        "{:?}",
        p.outputs
    );
    on_gpu(&runner(&p), &p, &[], &[], &want);
    // the same exit written as a `!=` loop back
    let f = pc_func(
        &pc_two_add_loop(zero, "[w64] s_cmp_lg_u32 s9, 4", "[w64] s_cbranch_scc1 -20"),
        &[],
        4,
    );
    assert!(module_of(&f).is_ok());
    // a table too short for the last read
    let f = pc_func(&pc_two_add_loop(zero, eq, back), &[], 3);
    let e = module_of(&f).unwrap_err();
    assert!(e.to_string().contains("PC-relative"), "{e}");
    // an odd start never meets the exit value: the counter is unbounded
    let f = pc_func(&pc_two_add_loop(one, eq, back), &[], 4);
    let e = module_of(&f).unwrap_err();
    assert!(e.to_string().contains("PC-relative"), "{e}");
}

/// A per-lane table index, bounded by a `v_cmpx` under EXEC: the lane index (0..=63) kept
/// below 9, scaled to a byte offset in a VGPR pair and added to the program's address.
const PC_LANE_INDEX: [&str; 6] = [
    "[w64] v_mbcnt_lo_u32_b32 v2, -1, 0",
    "[w64] v_mbcnt_hi_u32_b32 v2, -1, v2",
    "[w64] v_cmpx_gt_i32 9, v2",
    "[w64] v_ashrrev_i32 v3, 31, v2",
    "[w64] v_lshlrev_b64 v[3:4], 2, v[2:3]",
    "[w64] v_add_co_u32 v5, vcc, v3, s0",
];
pub(super) const PC_LANE_CARRY: &str = "[w64] v_add_co_ci_u32 v6, vcc, s1, v4, vcc";

#[test]
fn pc_relative_global_loads_read_the_table_under_a_cmpx_bound() {
    for (load, words, want) in [
        ("[w64] global_load_dword v7, v[5:6], off", 9, 0x80000000),
        (
            "[w64] global_load_ushort v7, v[5:6], off offset:2",
            9,
            0x8000,
        ),
        // 16-bit read of the last word of the table
        (
            "[w64] global_load_ushort v7, v[5:6], off offset:2",
            9,
            0x8000,
        ),
    ] {
        let lines = [&PC_LANE_INDEX[..], &[PC_LANE_CARRY]].concat();
        let f = pc_func(&lines, &[load], words);
        let p = translate(&f, &structure(&f).unwrap()).unwrap();
        validate(&p.words);
        on_gpu(
            &runner(&p),
            &p,
            &[],
            &[],
            &[((Reg::V(7), false), want)].into(),
        );
    }
}

#[test]
fn pc_relative_global_loads_trim_an_excluded_end_of_the_bound() {
    let load = "[w64] global_load_dword v7, v[5:6], off";
    // lanes below 9, then not 8: indices 0..=7, in either order of the two compares
    for narrow in [
        ["[w64] v_cmpx_gt_i32 9, v2", "[w64] v_cmpx_ne_u32 8, v2"],
        ["[w64] v_cmpx_ne_u32 8, v2", "[w64] v_cmpx_gt_i32 9, v2"],
    ] {
        let mut lines = [&PC_LANE_INDEX[..], &[PC_LANE_CARRY]].concat();
        lines.splice(2..3, narrow);
        let f = pc_func(&lines, &[load], 8);
        let p = translate(&f, &structure(&f).unwrap()).unwrap();
        validate(&p.words);
        on_gpu(
            &runner(&p),
            &p,
            &[],
            &[],
            &[((Reg::V(7), false), 0x80000000)].into(),
        );
        assert!(module_of(&pc_func(&lines, &[load], 7)).is_err());
    }
    // an excluded value inside the range trims nothing
    let mut lines = [&PC_LANE_INDEX[..], &[PC_LANE_CARRY]].concat();
    lines.splice(
        2..3,
        ["[w64] v_cmpx_gt_i32 9, v2", "[w64] v_cmpx_ne_u32 4, v2"],
    );
    assert!(module_of(&pc_func(&lines, &[load], 8)).is_err());
}

#[test]
fn pc_relative_global_loads_refuse_unproven_bounds() {
    let load = "[w64] global_load_dword v7, v[5:6], off";
    let with = |k: usize, line: &'static str| {
        let mut lines = [&PC_LANE_INDEX[..], &[PC_LANE_CARRY]].concat();
        lines[k] = line;
        lines
    };
    let negative = {
        let mut l = [&PC_LANE_INDEX[..], &[PC_LANE_CARRY]].concat();
        l[0] = "[w64] v_mov_b32 v2, s8";
        l[1] = "[w64] v_mov_b32 v2, s9";
        l
    };
    let without_cmpx = {
        let mut l = [&PC_LANE_INDEX[..], &[PC_LANE_CARRY]].concat();
        l.remove(2);
        l
    };
    for (lines, words, load) in [
        // the lanes reach index 8: a table of 8 words is too short
        (with(5, PC_LANE_INDEX[5]), 8, load),
        // 100 lanes would pass: the compare does not bound the index by the table
        (with(2, "[w64] v_cmpx_gt_i32 100, v2"), 9, load),
        // no compare at all: the lane index reaches 63
        (without_cmpx, 9, load),
        // a signed compare keeps negative indices: an unknown index is not known non-negative
        (negative, 9, load),
        // the offset reaches past the table
        (
            with(5, PC_LANE_INDEX[5]),
            9,
            "[w64] global_load_dword v7, v[5:6], off offset:4",
        ),
        // a store through the address, and a wider read
        (
            with(5, PC_LANE_INDEX[5]),
            9,
            "[w64] global_store_dword v[5:6], v2, off",
        ),
        (
            with(5, PC_LANE_INDEX[5]),
            9,
            "[w64] global_load_dwordx2 v[7:8], v[5:6], off",
        ),
    ] {
        let f = pc_func(&lines, &[load], words);
        let e = module_of(&f).unwrap_err();
        assert!(
            e.to_string().contains("PC-relative") || e.to_string().contains("program's own"),
            "{lines:?} {load}: {e}"
        );
    }
}

#[test]
fn pc_relative_global_loads_refuse_old_code_lanes_after_exec_widens() {
    // No EXEC branch or phi: inactive lanes keep the code address when a numeric
    // pointer overwrites the active lanes, then become readers after EXEC is restored.
    let lines = [
        "[w64] v_mov_b32 v0, s0",
        "[w64] v_mov_b32 v1, s1",
        "[w64] v_mov_b32 v2, s8",
        "[w64] v_cmp_ne_u32 vcc, 0, v2",
        "[w64] s_and_saveexec_b64 s[2:3], vcc",
        "[w64] v_mov_b32 v0, s10",
        "[w64] v_mov_b32 v1, s11",
        "[w64] s_or_b64 exec, exec, s[2:3]",
    ];
    for copies in 1..=2 {
        let mut lines = lines.to_vec();
        if copies == 2 {
            // An intermediate write must not hide the retained lanes from the proof.
            let at = lines.len() - 1;
            lines.splice(
                at..at,
                ["[w64] v_mov_b32 v0, s10", "[w64] v_mov_b32 v1, s11"],
            );
        }
        let f = pc_func(&lines, &["[w64] global_load_dword v2, v[0:1], off"], 1);
        assert!(f.blocks.iter().all(|b| b.phis.is_empty()));
        let e = module_of(&f).expect_err("REFUSED: old code lanes survive the overwrite");
        assert!(e.to_string().contains("PC-relative"), "{e}");
    }
}

/// A per-lane table address whose low half the table read overwrites and whose high half a
/// number overwrites, under the very EXEC it was built under, then read by every lane once
/// EXEC is restored: the lanes that kept their old value never held the address.
fn pc_overwritten_high(extra: &[&'static str], over: &'static str) -> Vec<&'static str> {
    [
        &["[w64] s_mov_b64 s[12:13], exec"][..],
        &PC_LANE_INDEX[..],
        &[PC_LANE_CARRY, "[w64] global_load_dword v5, v[5:6], off"],
        extra,
        &[
            over,
            "[w64] s_mov_b64 exec, s[12:13]",
            "[w64] v_mov_b32 v8, v6",
            "[w64] v_mov_b32 v9, v5",
        ],
    ]
    .concat()
}

#[test]
fn pc_relative_global_loads_overwrite_the_address_under_its_own_exec() {
    let f = pc_func(
        &pc_overwritten_high(&[], "[w64] v_cvt_f32_u32 v6, s8"),
        &[],
        9,
    );
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    on_gpu(
        &runner(&p),
        &p,
        &[],
        &[(Reg::S(8), 3)],
        &[
            ((Reg::V(9), false), 0x80000000),
            ((Reg::V(8), false), 3.0f32.to_bits()),
        ]
        .into(),
    );
    for (extra, over) in [
        // a narrower EXEC leaves lanes 4 to 8 holding the address
        (
            &["[w64] v_cmpx_gt_i32 4, v2"][..],
            "[w64] v_cvt_f32_u32 v6, s8",
        ),
        // a 16-bit write keeps the address's upper half in the active lanes
        (&[][..], "[w64] v_cvt_f16_f32 v6, s8"),
        // an accumulator reads it in the active lanes
        (&[][..], "[w64] v_fmac_f32 v6, s8, v2"),
    ] {
        let f = pc_func(&pc_overwritten_high(extra, over), &[], 9);
        let e = module_of(&f).expect_err(over);
        assert!(e.to_string().contains("PC-relative"), "{over}: {e}");
    }
}

/// A table address built under a narrower EXEC, overwritten by a number under `cover`, then
/// read under `read`: the address is gone from every lane of the later writes' EXEC.
fn pc_covered(narrow: &[&'static str], over: &'static str, read: &[&'static str]) -> Func {
    let lines = [
        &["[w64] s_mov_b64 s[12:13], exec"][..],
        &PC_LANE_INDEX[..2],
        narrow,
        &PC_LANE_INDEX[3..],
        &[PC_LANE_CARRY, "[w64] global_load_dword v5, v[5:6], off"],
        &["[w64] s_mov_b64 exec, s[12:13]", over],
        read,
        &["[w64] v_mov_b32 v8, v6"],
    ]
    .concat();
    pc_func(&lines, &[], 9)
}

#[test]
fn pc_relative_global_loads_drop_old_code_lanes_a_later_write_covers() {
    let narrow = [PC_LANE_INDEX[2]];
    let f = pc_covered(&narrow, "[w64] v_cvt_f32_u32 v6, s8", &[]);
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    on_gpu(
        &runner(&p),
        &p,
        &[],
        &[(Reg::S(8), 3)],
        &[((Reg::V(8), false), 3.0f32.to_bits())].into(),
    );
    // the read under a mask ANDed with the covering EXEC
    let f = pc_covered(
        &narrow,
        "[w64] v_cvt_f32_u32 v6, s8",
        &[
            "[w64] v_cmp_ne_u32 vcc, 0, v2",
            "[w64] s_and_saveexec_b64 s[2:3], vcc",
        ],
    );
    module_of(&f).unwrap();
    // a write narrower than the reader leaves lanes 4 to 8 holding the address
    let f = pc_covered(
        &narrow,
        "[w64] v_cmpx_gt_i32 4, v2",
        &[
            "[w64] v_cvt_f32_u32 v6, s8",
            "[w64] s_mov_b64 exec, s[12:13]",
        ],
    );
    let e = module_of(&f).expect_err("REFUSED: the address is visible");
    assert!(e.to_string().contains("PC-relative"), "{e}");
}

/// A wave32 table address built in lanes 0 to 3 of the lanes `outer` selects. A number then
/// overwrites its high half in some of those lanes only, and another one under `last` before
/// every lane reads the register.
fn pc_ended(outer: &'static str, last: &[&'static str]) -> Func {
    let lines = [
        &[
            "s_add_u32 s6, s6, 0x100",
            "s_addc_u32 s7, s7, 0",
            "v_mbcnt_lo_u32_b32 v2, -1, 0",
            "v_mov_b32 v6, s8",
            "s_mov_b32 s12, exec_lo",
            outer,
            "s_and_saveexec_b32 s13, vcc_lo",
            "s_mov_b32 s14, exec_lo",
            "v_cmpx_gt_u32 4, v2",
            "v_lshlrev_b32 v3, 2, v2",
            "v_add_co_u32 v5, vcc_lo, v3, s6",
            "v_add_co_ci_u32 v6, vcc_lo, s7, 0, vcc_lo",
            "global_load_dword v5, v[5:6], off",
            "s_mov_b32 exec_lo, s14",
            "v_cmpx_lt_u32 1, v2",
            "v_mov_b32 v6, s9",
            "v_mov_b32 v9, v6",
        ][..],
        last,
        &["s_mov_b32 exec_lo, s12", "v_mov_b32 v8, v6"],
    ]
    .concat();
    pc_func32(&lines, &[], 9)
}

#[test]
fn pc_relative_global_loads_end_the_address_where_all_its_lanes_are_written() {
    let last = ["s_mov_b32 exec_lo, s14", "v_mov_b32 v6, s10"];
    // lane 0 held the address, then the last number; or was never in the outer mask
    for (outer, want) in [
        ("v_cmp_gt_u32 vcc_lo, 9, v2", 13),
        ("v_cmp_lt_u32 vcc_lo, 0, v2", 11),
    ] {
        let f = pc_ended(outer, &last);
        let p = translate(&f, &structure(&f).unwrap()).unwrap();
        validate(&p.words);
        on_gpu(
            &runner(&p),
            &p,
            &[],
            &[(Reg::S(8), 11), (Reg::S(9), 12), (Reg::S(10), 13)],
            &[((Reg::V(8), false), want)].into(),
        );
    }
    for last in [
        // lanes 0 and 1 still hold it
        &[][..],
        // lane 0 does
        &[
            "s_mov_b32 exec_lo, s14",
            "v_cmpx_lt_u32 0, v2",
            "v_mov_b32 v6, s10",
        ],
        // the accumulator reads it first
        &["s_mov_b32 exec_lo, s14", "v_fmac_f32 v6, s10, v2"],
        // a reader between the two
        &[
            "s_mov_b32 exec_lo, s14",
            "v_mov_b32 v10, v6",
            "v_mov_b32 v6, s10",
        ],
        // another mask than the one the address was built in
        &[
            "s_mov_b32 exec_lo, s12",
            "v_cmpx_gt_u32 s11, v2",
            "v_mov_b32 v6, s10",
        ],
    ] {
        let f = pc_ended("v_cmp_gt_u32 vcc_lo, 9, v2", last);
        let e = module_of(&f).expect_err("a lane may keep the address");
        assert!(e.to_string().contains("PC-relative"), "{last:?}: {e}");
    }
}

/// A per-lane table address built before a loop and rebuilt at the end of each trip, which the
/// table read at the loop's head overwrites: the lanes EXEC leaves out never held it, on any
/// trip, so the old value of the read reaches back through the address phi to the register's
/// numbers.
fn pc_loop_rebuilt(narrow: &[&'static str], redefine: &[&'static str]) -> Vec<&'static str> {
    let load = "[w64] global_load_dwordx2 v[5:6], v[5:6], off";
    let body = [
        narrow,
        &[load, "[w64] v_mov_b32 v7, v5"],
        redefine,
        &["[w64] v_add_co_u32 v5, vcc, v3, s0", PC_LANE_CARRY],
        &["[w64] s_add_i32 s10, s10, 1", "[w64] s_cmp_eq_u32 s10, 2"],
    ]
    .concat();
    let back = if narrow.is_empty() && redefine.is_empty() {
        "[w64] s_cbranch_scc0 -9"
    } else {
        "[w64] s_cbranch_scc0 -10"
    };
    [
        &[
            "[w64] s_mov_b64 s[12:13], exec",
            "[w64] v_mov_b32 v5, s8",
            "[w64] v_mov_b32 v6, s9",
        ][..],
        &PC_LANE_INDEX[..],
        &[PC_LANE_CARRY, "[w64] s_mov_b32 s10, 0"],
        &body,
        &[
            back,
            load,
            "[w64] s_mov_b64 exec, s[12:13]",
            "[w64] v_mov_b32 v8, v5",
            "[w64] v_mov_b32 v9, v6",
        ],
    ]
    .concat()
}

#[test]
fn pc_relative_global_loads_keep_numbers_in_lanes_a_loop_address_left_out() {
    let lines = pc_loop_rebuilt(&[], &[]);
    let f = pc_func(&lines, &[], 10);
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    on_gpu(
        &runner(&p),
        &p,
        &[],
        &[(Reg::S(8), 7), (Reg::S(9), 11)],
        &[
            ((Reg::V(7), false), 0x80000000),
            ((Reg::V(8), false), 0x80000000),
            ((Reg::V(9), false), 0x80000001),
        ]
        .into(),
    );
    // a lane the table EXEC leaves out (lane 0 here) holds the numbers from before the address
    let mut without_first = lines.clone();
    let at = without_first
        .iter()
        .position(|l| *l == PC_LANE_INDEX[2])
        .unwrap();
    without_first.insert(at, "[w64] v_cmpx_lt_i32 0, v2");
    let f = pc_func(&without_first, &[], 10);
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    on_gpu(
        &runner(&p),
        &p,
        &[],
        &[(Reg::S(8), 7), (Reg::S(9), 11)],
        &[((Reg::V(8), false), 7), ((Reg::V(9), false), 11)].into(),
    );
    // a read under a narrower EXEC than the address leaves lanes holding it
    let narrow = ["[w64] v_cmpx_gt_i32 4, v2"];
    // an EXEC computed again inside the loop is not proved to cover the earlier trip's
    let again = ["[w64] v_cmpx_gt_i32 9, v2"];
    for (narrow, redefine) in [(&narrow[..], &[][..]), (&[][..], &again[..])] {
        let lines = pc_loop_rebuilt(narrow, redefine);
        let f = pc_func(&lines, &[], 10);
        let e = module_of(&f).expect_err("a lane may keep the address");
        assert!(e.to_string().contains("PC-relative"), "{e}");
    }
}

#[test]
fn pc_relative_global_loads_overwrite_the_address_with_whole_mix_and_buffer_results() {
    for over in [
        "[w64] v_fma_mix_f32 v6, s8, 1.0, 0",
        "[w64] buffer_load_dword v6, v2, s[8:11], 0 offen",
    ] {
        let f = pc_func(&pc_overwritten_high(&[], over), &[], 9);
        // the probe module has no buffer: only the address proof must pass there
        match module_of(&f) {
            Ok(_) => {}
            Err(e) => assert!(
                over.contains("buffer_load") && !e.to_string().contains("PC-relative"),
                "{over}: {e}"
            ),
        }
    }
    // the low half of a mixed result keeps the address's upper half
    let f = pc_func(
        &pc_overwritten_high(&[], "[w64] v_cvt_f16_f32 v6, s8"),
        &[],
        9,
    );
    assert!(module_of(&f).is_err());
}

#[test]
fn pc_relative_global_loads_bound_a_byte_field_record_index() {
    let tail = [
        "[w64] v_lshlrev_b32 v3, 2, v3",
        "[w64] v_mov_b32 v4, 0",
        "[w64] v_add_co_u32 v5, vcc, v3, s0",
        PC_LANE_CARRY,
    ];
    let load = "[w64] global_load_dword v7, v[5:6], off";
    // a six-bit field times nine dwords: records 0..=63, the last at dword 567
    for head in [
        [
            "[w64] s_bfe_u32 s6, s8, 0x60018",
            "[w64] v_mul_u32_u24 v3, s6, 9",
        ],
        [
            "[w64] v_bfe_u32 v2, s8, 24, 6",
            "[w64] v_mul_u32_u24 v3, 9, v2",
        ],
    ] {
        let lines = [&head[..], &tail[..]].concat();
        let f = pc_func(&lines, &[load], 568);
        let p = translate(&f, &structure(&f).unwrap()).unwrap();
        validate(&p.words);
        let run = runner(&p);
        for (s8, word) in [(0, 0), (0x02ff_ffff, 18), (0xffff_ffff, 567)] {
            on_gpu(
                &run,
                &p,
                &[],
                &[(Reg::S(8), s8)],
                &[((Reg::V(7), false), 0x8000_0000 | word)].into(),
            );
        }
        assert!(module_of(&pc_func(&lines, &[load], 567)).is_err());
    }
    // an unknown field width, and a 24-bit factor of an unknown value
    for head in [
        &[
            "[w64] v_bfe_u32 v2, s8, 24, s9",
            "[w64] v_mul_u32_u24 v3, 9, v2",
        ][..],
        &["[w64] v_mul_u32_u24 v3, s8, 9"][..],
    ] {
        let lines = [head, &tail[..]].concat();
        let e = module_of(&pc_func(&lines, &[load], 568)).expect_err("unbounded index");
        assert!(e.to_string().contains("PC-relative"), "{e}");
    }
}

#[test]
fn pc_relative_global_loads_use_values_computed_before_any_compare_narrowed_exec() {
    // the field is read under the full EXEC, the address under the lanes a compare that
    // bounds nothing left
    let lines = [
        "[w64] v_bfe_u32 v2, s8, 24, 6",
        "[w64] v_cmpx_ne_u32 0, v2",
        "[w64] v_mul_u32_u24 v3, 9, v2",
        "[w64] v_lshlrev_b32 v3, 2, v3",
        "[w64] v_mov_b32 v4, 0",
        "[w64] v_add_co_u32 v5, vcc, v3, s0",
        PC_LANE_CARRY,
        "[w64] global_load_dword v7, v[5:6], off",
    ];
    let f = pc_func(&lines, &[], 568);
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    on_gpu(
        &runner(&p),
        &p,
        &[],
        &[(Reg::S(8), 0x0300_0000)],
        &[((Reg::V(7), false), 0x8000_001b)].into(),
    );
    assert!(module_of(&pc_func(&lines, &[], 567)).is_err());
}

#[test]
fn pc_relative_global_loads_see_a_restored_exec_as_the_one_it_saved() {
    // the address is built on one side of a scalar branch, which also narrows EXEC and restores
    // it: past the join, EXEC and the register are phis, and numbers overwrite the register
    let lines = [
        &["[w64] s_mov_b64 s[12:13], exec"][..],
        &PC_LANE_INDEX[..5],
        &[
            "[w64] v_mov_b32 v5, s9",
            "[w64] v_mov_b32 v6, s10",
            "[w64] s_cmp_eq_u32 s8, 0",
            "[w64] s_cbranch_scc1 7",
            "[w64] v_add_co_u32 v5, vcc, v3, s0",
            PC_LANE_CARRY,
            "[w64] v_cmp_gt_u32 vcc, 4, v2",
            "[w64] s_and_saveexec_b64 s[2:3], vcc",
            "[w64] v_mov_b32 v8, v2",
            "[w64] s_mov_b64 exec, s[2:3]",
            "[w64] v_cvt_f32_u32 v5, s8",
            "[w64] v_cvt_f32_u32 v6, s8",
            "[w64] s_mov_b64 exec, s[12:13]",
            "[w64] v_mov_b32 v8, v5",
            "[w64] v_mov_b32 v9, v6",
        ],
    ]
    .concat();
    let f = pc_func(&lines, &[], 9);
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    let run = runner(&p);
    for s8 in [0, 3] {
        let want = (s8 as f32).to_bits();
        on_gpu(
            &run,
            &p,
            &[],
            &[(Reg::S(8), s8), (Reg::S(9), 7), (Reg::S(10), 11)],
            &[((Reg::V(8), false), want), ((Reg::V(9), false), want)].into(),
        );
    }
    // a side that leaves EXEC narrowed: the join's EXEC does not cover the address's lanes
    let kept: Vec<_> = lines
        .iter()
        .map(|&l| {
            if l == "[w64] s_mov_b64 exec, s[2:3]" {
                "[w64] v_mov_b32 v8, v2"
            } else {
                l
            }
        })
        .collect();
    let e = module_of(&pc_func(&kept, &[], 9)).expect_err("lanes keep the address");
    assert!(e.to_string().contains("PC-relative"), "{e}");
}

/// An index masked by an unknown SGPR but cut to a byte (or word) by the SDWA select of the
/// shift that scales it.
const PC_SDWA_INDEX: [&str; 7] = [
    "[w64] v_mbcnt_lo_u32_b32 v2, -1, 0",
    "[w64] v_mbcnt_hi_u32_b32 v2, -1, v2",
    "[w64] v_and_b32 v2, s8, v2",
    "[w64] v_lshlrev_b32_sdwa v3, 2, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_0",
    "[w64] v_mov_b32 v4, 0",
    "[w64] v_add_co_u32 v5, vcc, v3, s0",
    PC_LANE_CARRY,
];

#[test]
fn pc_relative_global_loads_bound_an_sdwa_selected_index() {
    let load = "[w64] global_load_dword v7, v[5:6], off";
    let f = pc_func(&PC_SDWA_INDEX, &[load], 256);
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    on_gpu(
        &runner(&p),
        &p,
        &[],
        &[(Reg::S(8), 0xff)],
        &[((Reg::V(7), false), 0x80000000)].into(),
    );
    // a table one word short for the 255 index a byte can reach
    let f = pc_func(&PC_SDWA_INDEX, &[load], 255);
    assert!(module_of(&f).is_err());
    // a word select, a partial destination or the whole dword bound nothing
    for line in [
        "[w64] v_lshlrev_b32_sdwa v3, 2, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0",
        "[w64] v_lshlrev_b32_sdwa v3, 2, v2 dst_sel:BYTE_0 dst_unused:UNUSED_PRESERVE src0_sel:DWORD src1_sel:BYTE_0",
        "[w64] v_lshlrev_b32 v3, 2, v2",
    ] {
        let mut lines = PC_SDWA_INDEX;
        lines[3] = line;
        let f = pc_func(&lines, &[load], 256);
        assert!(module_of(&f).is_err(), "{line}");
    }
}

#[test]
fn pc_relative_global_loads_bound_median_shift_add_and_select_indices() {
    let load = "[w64] global_load_dword v7, v[5:6], off";
    let tail = [
        "[w64] v_lshlrev_b32 v3, 2, v2",
        "[w64] v_mov_b32 v4, 0",
        "[w64] v_add_co_u32 v5, vcc, v3, s0",
        PC_LANE_CARRY,
    ];
    let build = |head: &[&'static str]| [&["[w64] v_mov_b32 v1, s8"][..], head, &tail[..]].concat();
    // 3 clamped to 0..=8, then times 5: index 15
    let exact = build(&[
        "[w64] v_med3_i32 v2, 3, 0, 8",
        "[w64] v_lshl_add_u32 v2, v2, 2, v2",
    ]);
    let f = pc_func(&exact, &[load], 16);
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    on_gpu(
        &runner(&p),
        &p,
        &[],
        &[],
        &[((Reg::V(7), false), 0x8000000f)].into(),
    );
    assert!(module_of(&pc_func(&exact, &[load], 15)).is_err());
    // an unknown value clamped between constant limits, and a select of two constants
    for (head, words) in [
        (&["[w64] v_med3_i32 v2, v1, 0, 8"][..], 9),
        (&["[w64] v_med3_u32 v2, v1, 0, 8"][..], 9),
        (
            &[
                "[w64] v_cmp_gt_u32 vcc, 4, v1",
                "[w64] v_cndmask_b32_e64 v2, 2, 3, vcc",
            ][..],
            4,
        ),
    ] {
        let lines = build(head);
        let f = pc_func(&lines, &[load], words);
        let p =
            translate(&f, &structure(&f).unwrap()).unwrap_or_else(|e| panic!("{head:?}: {e:?}"));
        validate(&p.words);
        assert!(
            module_of(&pc_func(&lines, &[load], words - 1)).is_err(),
            "{head:?}"
        );
    }
    // a signed clamp with a negative limit keeps negative indices
    let f = pc_func(&build(&["[w64] v_med3_i32 v2, v1, -1, 8"]), &[load], 9);
    assert!(module_of(&f).is_err());
}

#[test]
fn pc_relative_global_loads_refuse_unproved_modifiers() {
    use crate::shader::gfx10::{Dpp, DppKind, Mods};

    let copied = [
        &PC_LANE_INDEX[..],
        &[
            PC_LANE_CARRY,
            "[w64] v_mov_b32 v0, v5",
            "[w64] v_mov_b32 v1, v6",
        ],
    ]
    .concat();
    let tail = [
        "[w64] v_lshlrev_b32 v3, 2, v2",
        "[w64] v_mov_b32 v4, 0",
        "[w64] v_add_co_u32 v5, vcc, v3, s0",
        PC_LANE_CARRY,
    ];
    let moved = [&["[w64] v_mov_b32 v2, 3"][..], &tail].concat();
    let selected = [
        &[
            "[w64] v_mov_b32 v1, s8",
            "[w64] v_cmp_gt_u32 vcc, 4, v1",
            "[w64] v_cndmask_b32_e64 v2, 2, 3, vcc",
        ][..],
        &tail,
    ]
    .concat();
    let sdwa = pc_func(&PC_SDWA_INDEX, &[], 256).blocks[0]
        .insts
        .iter()
        .find_map(|i| i.instr.sdwa)
        .unwrap();
    let dpp = Dpp {
        kind: DppKind::Dpp16,
        ctrl: 0x111,
        bound_ctrl: true,
        fi: false,
        src0_neg: false,
        src0_abs: false,
        src1_neg: false,
        src1_abs: false,
        bank_mask: 15,
        row_mask: 15,
        sel: [0; 8],
    };
    for (lines, load, target) in [
        (
            &copied,
            "[w64] global_load_dword v2, v[0:1], off",
            "v_cmpx_gt_i32",
        ),
        (
            &copied,
            "[w64] global_load_dword v2, v[0:1], off",
            "v_mov_b32",
        ),
        (
            &copied,
            "[w64] global_load_dword v2, v[0:1], off",
            "v_add_co_u32",
        ),
        (
            &copied,
            "[w64] global_load_dword v2, v[0:1], off",
            "v_add_co_ci_u32",
        ),
        (
            &moved,
            "[w64] global_load_dword v7, v[5:6], off",
            "v_mov_b32",
        ),
        (
            &selected,
            "[w64] global_load_dword v7, v[5:6], off",
            "v_cndmask_b32",
        ),
    ] {
        let plain = pc_func(lines, &[load], 9);
        module_of(&plain).unwrap();
        // Exercise the address proof directly on the same CFG, independently of
        // earlier structural refusals of these modifiers.
        let st = structure(&plain).unwrap();
        for variant in 0..8 {
            let mut f = plain.clone();
            let i = f
                .blocks
                .iter_mut()
                .flat_map(|b| &mut b.insts)
                .find(|i| i.instr.name() == target)
                .unwrap();
            match variant {
                0 => i.instr.dpp = Some(dpp),
                1 => i.instr.sdwa = Some(sdwa),
                2 => {
                    i.instr.mods = Mods {
                        abs: 1,
                        ..Mods::default()
                    }
                }
                3 => {
                    i.instr.mods = Mods {
                        neg: 1,
                        ..Mods::default()
                    }
                }
                4 => {
                    i.instr.mods = Mods {
                        opsel: 1,
                        ..Mods::default()
                    }
                }
                5 => {
                    i.instr.mods = Mods {
                        clamp: true,
                        ..Mods::default()
                    }
                }
                6 => {
                    i.instr.mods = Mods {
                        omod: 1,
                        ..Mods::default()
                    }
                }
                7 => {
                    i.instr.mods = Mods {
                        opsel_hi: 1,
                        ..Mods::default()
                    }
                }
                _ => unreachable!(),
            }
            let e =
                translate(&f, &st).expect_err("REFUSED: modified operands need their own proof");
            assert!(
                e.to_string().contains("PC-relative") || e.to_string().contains("unsupported: v_"),
                "{target} variant {variant}: {e}"
            );
        }
    }
    // A numeric partial write can keep code bits inside EXEC as well. Its old
    // destination is still a symbolic input, even when EXEC never changes.
    let lines = [
        "[w64] v_mov_b32 v0, s0",
        "[w64] v_mov_b32 v1, s1",
        "[w64] v_mov_b32 v0, s10",
        "[w64] v_mov_b32 v1, s11",
    ];
    let plain = pc_func(&lines, &["[w64] global_load_dword v2, v[0:1], off"], 1);
    let st = structure(&plain).unwrap();
    for sdwa_write in [false, true] {
        let mut f = plain.clone();
        let i = f
            .blocks
            .iter_mut()
            .flat_map(|b| &mut b.insts)
            .filter(|i| i.dsts.iter().any(|d| d.0 == Reg::V(0)))
            .nth(1)
            .unwrap();
        if sdwa_write {
            let mut partial = sdwa;
            partial.dst_sel = 0;
            partial.dst_unused = 2; // UNUSED_PRESERVE
            i.instr.sdwa = Some(partial);
        } else {
            let mut partial = dpp;
            partial.row_mask = 1;
            i.instr.dpp = Some(partial);
        }
        let e = translate(&f, &st).expect_err("REFUSED: a partial numeric write retains code bits");
        assert!(e.to_string().contains("PC-relative"), "{e}");
    }
    // Even the supported SDWA byte select must have plain source/result modifiers.
    for result in [false, true] {
        let mut f = pc_func(
            &PC_SDWA_INDEX,
            &["[w64] global_load_dword v7, v[5:6], off"],
            256,
        );
        let sd = f.blocks[0]
            .insts
            .iter_mut()
            .find_map(|i| i.instr.sdwa.as_mut())
            .unwrap();
        if result {
            sd.clamp = true;
        } else {
            sd.omod = 1;
        }
        // the index is no longer proven; the modified instruction itself does not translate
        let e = module_of(&f).expect_err("REFUSED: SDWA result modifier");
        assert!(
            e.to_string().contains("PC-relative") || e.to_string().contains("unsupported: v_"),
            "{e}"
        );
    }
}

#[test]
fn pc_relative_global_loads_join_addresses_built_under_the_same_exec() {
    // two paths build the address pair, a phi joins them: an index of 1 or 2
    let lines = [
        "[w64] v_mov_b32 v4, 0",
        "[w64] v_mov_b32 v3, 4",
        "[w64] v_add_co_u32 v5, vcc, v3, s0",
        PC_LANE_CARRY,
        "[w64] s_cmp_eq_u32 s8, 0",
        "[w64] s_cbranch_scc1 4",
        "[w64] v_mov_b32 v3, 8",
        "[w64] v_add_co_u32 v5, vcc, v3, s0",
        PC_LANE_CARRY,
    ];
    let load = "[w64] global_load_dword v7, v[5:6], off";
    let f = pc_func(&lines, &[load], 3);
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    for (s8, want) in [(0, 0x80000001), (1, 0x80000002)] {
        on_gpu(
            &runner(&p),
            &p,
            &[],
            &[(Reg::S(8), s8)],
            &[((Reg::V(7), false), want)].into(),
        );
    }
    // the table stops before the larger index
    assert!(module_of(&pc_func(&lines, &[load], 2)).is_err());
    // an unbounded index on one path
    let mut lanes = lines;
    lanes[6] = "[w64] v_mov_b32 v3, s8";
    assert!(module_of(&pc_func(&lanes, &[load], 3)).is_err());
}

#[test]
fn pc_relative_global_loads_follow_a_counted_loop_through_vgprs() {
    // the counted loop of the scalar reads, its load moved through a VGPR pair
    let mut lines = PC_COUNTED_LOOP[..12].to_vec();
    lines.splice(
        7..8,
        [
            "[w64] v_mov_b32 v0, s2",
            "[w64] v_mov_b32 v1, s3",
            "[w64] global_load_dword v2, v[0:1], off",
            "[w64] s_waitcnt vmcnt(0)",
            "[w64] v_readfirstlane_b32 s5, v2",
        ],
    );
    let last = lines.len() - 1;
    lines[last] = "[w64] s_cbranch_scc0 -15";
    let f = pc_func(&lines, &[], 4);
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    on_gpu(
        &runner(&p),
        &p,
        &[],
        &[(Reg::S(8), 0)],
        &[((Reg::S(4), false), 6)].into(),
    );
    // a table one word short: the last iteration reads past it
    let f = pc_func(&lines, &[], 3);
    assert!(module_of(&f).is_err());
}

/// A table index read from the draw's data, with no bound in the instructions, clamps to the
/// constant data.
#[test]
fn pc_relative_loads_clamp_a_cbuffer_index_to_the_data() {
    let index = |first: &'static str, shift: &'static str| {
        vec![
            "[w64] v_mov_b32 v1, s8",
            first,
            "[w64] s_ashr_i32 s7, s6, 31",
            shift,
            "[w64] s_add_u32 s2, s6, s0",
            "[w64] s_addc_u32 s3, s7, s1",
        ]
    };
    let load = ["[w64] s_load_dword s4, s[2:3], 0"];
    let lines = index(
        "[w64] v_readfirstlane_b32 s6, v1",
        "[w64] s_lshl_b64 s[6:7], s[6:7], 2",
    );
    let f = pc_func(&lines, &load, 8);
    let p = super::emit::translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    // inside the data the dword is the console's; outside it (either side) the address clamps
    // to the last dword
    for (v1, want) in [
        (0, 0x80000000),
        (3, 0x80000003),
        (7, 0x80000007),
        (8, 0x80000007),
        (1000, 0x80000007),
        (-1000i32 as u32, 0x80000007),
        (-1i32 as u32, 0),
    ] {
        on_gpu(
            &runner(&p),
            &p,
            &[],
            &[(Reg::S(8), v1)],
            &[((Reg::S(4), false), want)].into(),
        );
    }
    // scaled by a product and an offset
    let lines = [
        "[w64] v_mov_b32 v1, s8",
        "[w64] v_readfirstlane_b32 s6, v1",
        "[w64] s_mul_i32 s6, s6, 3",
        "[w64] s_add_i32 s6, s6, 1",
        "[w64] s_ashr_i32 s7, s6, 31",
        "[w64] s_lshl_b64 s[6:7], s[6:7], 2",
        "[w64] s_add_u32 s2, s6, s0",
        "[w64] s_addc_u32 s3, s7, s1",
    ];
    let f = pc_func(&lines, &load, 8);
    let p = super::emit::translate(&f, &structure(&f).unwrap()).unwrap();
    for (v1, want) in [(0, 0x80000001), (2, 0x80000007), (3, 0x80000007)] {
        on_gpu(
            &runner(&p),
            &p,
            &[],
            &[(Reg::S(8), v1)],
            &[((Reg::S(4), false), want)].into(),
        );
    }
}

/// The assumed address adds the register offset once and the immediate as a signed count.
#[test]
fn pc_relative_cbuffer_index_keeps_register_and_signed_immediate_offsets() {
    let head = [
        "[w64] v_mov_b32 v1, s8",
        "[w64] v_readfirstlane_b32 s6, v1",
        "[w64] s_ashr_i32 s7, s6, 31",
        "[w64] s_lshl_b64 s[6:7], s[6:7], 2",
        "[w64] s_add_u32 s2, s6, s0",
        "[w64] s_addc_u32 s3, s7, s1",
        "[w64] s_mov_b32 s5, 8",
    ];
    for (load, v1, want) in [
        ("[w64] s_load_dword s4, s[2:3], s5", 0, 0x80000002),
        ("[w64] s_load_dword s4, s[2:3], s5", 1, 0x80000003),
        ("[w64] s_load_dword s4, s[2:3], 0x8", 1, 0x80000003),
        (
            "[w64] s_load_dword s4, s[2:3], s5 offset:-0x8",
            1,
            0x80000001,
        ),
    ] {
        let f = pc_func(&head, &[load], 8);
        let p = super::emit::translate(&f, &structure(&f).unwrap()).unwrap();
        on_gpu(
            &runner(&p),
            &p,
            &[],
            &[(Reg::S(8), v1)],
            &[((Reg::S(4), false), want)].into(),
        );
    }
}

/// A negative constant added to a clamped address (with its `-1` high half) stays clamped.
#[test]
fn pc_relative_clamped_addresses_take_negative_constant_offsets() {
    let lines = [
        "[w64] v_mov_b32 v1, s8",
        "[w64] v_readfirstlane_b32 s6, v1",
        "[w64] s_ashr_i32 s7, s6, 31",
        "[w64] s_lshl_b64 s[6:7], s[6:7], 2",
        "[w64] s_add_u32 s2, s6, s0",
        "[w64] s_addc_u32 s3, s7, s1",
        "[w64] s_add_u32 s2, s2, -4",
        "[w64] s_addc_u32 s3, s3, -1",
    ];
    let f = pc_func(&lines, &["[w64] s_load_dword s4, s[2:3], 0"], 8);
    let p = super::emit::translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    assert_eq!(p.clamped, 1);
    for (v1, want) in [(1, 0x80000000), (3, 0x80000002), (100, 0x80000007)] {
        on_gpu(
            &runner(&p),
            &p,
            &[],
            &[(Reg::S(8), v1)],
            &[((Reg::S(4), false), want)].into(),
        );
    }
}

/// The zero high half the assumption admits is the sign half of the low add's own offset.
#[test]
fn pc_relative_cbuffer_index_refuses_an_unrelated_high_half() {
    let load = ["[w64] s_load_dword s4, s[2:3], 0"];
    let shifted = [
        "[w64] v_mov_b32 v1, s8",
        "[w64] v_readfirstlane_b32 s6, v1",
        "[w64] s_ashr_i32 s7, s6, 31",
        "[w64] s_lshl_b64 s[6:7], s[6:7], 2",
    ];
    // a. the low add is bounded; the high half comes from a cbuffer shift
    let mut a = vec![
        "[w64] s_and_b32 s6, s8, 31",
        "[w64] s_lshl_b32 s6, s6, 2",
        "[w64] v_mov_b32 v1, s8",
        "[w64] v_readfirstlane_b32 s10, v1",
        "[w64] s_ashr_i32 s11, s10, 31",
        "[w64] s_lshl_b64 s[10:11], s[10:11], 2",
    ];
    a.extend(["[w64] s_add_u32 s2, s6, s0", "[w64] s_addc_u32 s3, s11, s1"]);
    assert!(module_of(&pc_func(&a, &load, 40)).is_err());
    // b. low from one shift, high from another
    let mut b = vec![
        "[w64] v_mov_b32 v1, s8",
        "[w64] v_readfirstlane_b32 s10, v1",
        "[w64] s_ashr_i32 s11, s10, 31",
        "[w64] s_lshl_b64 s[10:11], s[10:11], 2",
    ];
    b.extend(shifted[1..].iter().copied());
    b.extend(["[w64] s_add_u32 s2, s6, s0", "[w64] s_addc_u32 s3, s11, s1"]);
    assert!(module_of(&pc_func(&b, &load, 8)).is_err());
}

#[test]
fn pc_relative_jumps_keep_constant_targets_only() {
    let lines = [
        "[w64] s_getpc_b64 s[0:1]",
        "[w64] s_add_u32 s0, s0, 16",
        "[w64] s_addc_u32 s1, s1, 0",
        "[w64] s_mov_b64 s[2:3], s[0:1]",
        "[w64] s_setpc_b64 s[2:3]",
        "v_mov_b32 v0, 1.0",
    ];
    let f = func(&lines);
    let Term::Jump(target) = f.blocks[0].term else {
        panic!("{f}");
    };
    assert_eq!(f.blocks[target].at, 20);
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    let want = [((Reg::V(0), false), 1.0f32.to_bits())].into();
    on_gpu(&runner(&p), &p, &lines, &[], &want);

    let dynamic = code(&[
        lines[0],
        "[w64] s_and_b32 s6, s8, 31",
        "[w64] s_add_u32 s0, s0, s6",
        lines[2],
        "[w64] s_setpc_b64 s[0:1]",
    ]);
    let e = build(&dynamic, 0, false, &EntryRegs::new().with_sgprs(8..12)).unwrap_err();
    assert_eq!(e.at, 16);
    assert_eq!(e.kind, crate::shader::ir::IrErrorKind::Indirect);
}

#[test]
fn pc_relative_offsets_cannot_read_instructions_or_control_flow() {
    let c = code(&[
        "[w64] s_getpc_b64 s[0:1]",
        "[w64] s_and_b32 s6, s8, 3",
        "[w64] s_add_u32 s0, s0, s6",
        "[w64] s_addc_u32 s1, s1, 0",
        "[w64] s_load_dword s4, s[0:1], 0",
    ]);
    let f = build(&c, 0, false, &EntryRegs::new().with_sgprs(8..12)).unwrap();
    let e = module_of(&f).unwrap_err();
    assert!(e.to_string().contains("not proven in bounds"), "{e}");
    let f = pc_func(
        &[
            "[w64] s_and_b32 s6, s8, 31",
            "[w64] s_add_u32 s0, s0, s6",
            "[w64] s_cbranch_scc0 1",
            "[w64] s_addc_u32 s1, s1, 0",
        ],
        &[],
        32,
    );
    let e = module_of(&f).unwrap_err();
    assert!(
        e.to_string().contains("s_cbranch_scc0")
            && e.to_string().contains("symbolic code address or carry"),
        "{e}"
    );
}

// ---------------------------------------------------------------------------------------
// Optional: the same vectors on a Vulkan device (`NATIV64_SPIRV_RUN=1`), compared with the
// evaluator register by register

static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn runner(p: &Probe) -> Option<Run<'static>> {
    if !gpu::enabled() {
        return None;
    }
    let g = GPU
        .get_or_init(|| {
            Some(Gpu::new().unwrap_or_else(|e| panic!("NATIV64_SPIRV_RUN is set: {e}")))
        })
        .as_ref()?;
    Some(
        g.load(&p.words, p.inputs.len(), p.outputs.len())
            .unwrap_or_else(|e| panic!("the device refuses the module: {e}")),
    )
}

/// Float results of the transcendental opcodes differ in the last bits between hosts.
fn loose(asm: &[&str]) -> bool {
    asm.iter().any(|a| {
        [
            "v_sin_f32",
            "v_cos_f32",
            "v_exp_f32",
            "v_log_f32",
            "v_rcp_f32",
            "v_rsq_f32",
            "v_sqrt_f32",
        ]
        .iter()
        .any(|n| a.contains(n))
    })
}

/// The f16 trigonometric opcodes too: their result lives in the low half of the
/// destination dword, and the host's `OpSin`/`OpCos` only bound the absolute error
/// (NVIDIA's sin.approx: 2^-20.9 = 2^3.1 ~ 8.6 ulps of the 2^-24 denormal quantum).
/// That bound can move a denormal-range result, never a normal one.
fn loose16(asm: &[&str]) -> bool {
    asm.iter()
        .any(|a| a.contains("v_sin_f16") || a.contains("v_cos_f16"))
}

/// The low half of `x` read as an f16.
fn half_lo(x: u32) -> f32 {
    let h = x & 0xffff;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as f32;
    let v = match exp {
        0 => frac * 2f32.powi(-24),
        31 if frac == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    };
    if h & 0x8000 == 0 {
        v
    } else {
        -v
    }
}

/// Whether the half `h`, read in turns, is an exact quarter turn (a multiple of 0.25):
/// an f16 is exact in f64, and so is 4x of one.
fn is_quarter_turn(h: u32) -> bool {
    (4.0 * f64::from(half_lo(h))).fract() == 0.0
}

/// The register an operand token names (`v0`, `-v1`, `|s2|`), if any.
fn reg_of(token: &str) -> Option<Reg> {
    let t = token.trim_matches(|c: char| !c.is_ascii_alphanumeric());
    let mut chars = t.chars();
    let kind = chars.next()?;
    let n = chars.as_str().parse().ok()?;
    match kind {
        'v' => Some(Reg::V(n)),
        's' => Some(Reg::S(n)),
        _ => None,
    }
}

/// Whether the source of a `v_sin_f16`/`v_cos_f16` line is an exact quarter turn, where
/// the console result is exactly 0 or +-1 and the device must match bit for bit.
fn trig16_quarter(asm: &[&str], ins: &[(Reg, u32)]) -> bool {
    asm.iter().any(|a| {
        let mut t = a.split_whitespace();
        if !matches!(t.next(), Some("v_sin_f16") | Some("v_cos_f16")) {
            return false;
        }
        // operands: destination, source
        let Some(src) = t.nth(1).and_then(reg_of) else {
            return false;
        };
        ins.iter()
            .find(|(r, _)| *r == src)
            .is_some_and(|(_, v)| is_quarter_turn(*v))
    })
}

/// Whether the low halves of `a` (device) and `b` (evaluator) agree while their high
/// halves, preserved from the destination's old value, agree exactly. A normal (or
/// infinite) expected result, or any result at an exact quarter turn, must be equal
/// bit for bit; only a denormal-range result may differ, by at most the host
/// sin/cos absolute error bound 2^-20.9 ~ 5.11e-7 (2^3.1 ~ 8.6 ulps of 2^-24).
fn half_near(a: u32, b: u32, quarter: bool) -> bool {
    if a & 0xffff_0000 != b & 0xffff_0000 {
        return false;
    }
    let (va, vb) = (half_lo(a), half_lo(b));
    if va.is_nan() || vb.is_nan() {
        return va.is_nan() && vb.is_nan();
    }
    if ((b >> 10) & 0x1f) != 0 || quarter {
        return a & 0xffff == b & 0xffff;
    }
    (va - vb).abs() <= (-20.9f32).exp2()
}

fn on_gpu(run: &Option<Run<'static>>, p: &Probe, asm: &[&str], ins: &[(Reg, u32)], want: &Out) {
    let Some(run) = run else {
        return;
    };
    let words: Vec<u32> = p
        .inputs
        .iter()
        .map(|r| ins.iter().find(|(x, _)| x == r).map_or(0, |x| x.1))
        .collect();
    let got = {
        let _l = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        run.go(&words).unwrap_or_else(|e| panic!("{e}"))
    };
    let quarter = trig16_quarter(asm, ins);
    for (k, key) in p.outputs.iter().enumerate() {
        let Some(&w) = want.get(key) else {
            continue;
        };
        let (a, b) = (got[k], w);
        let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
        let ok = a == b
            || (fa.is_nan() && fb.is_nan())
            || (loose(asm) && (fa - fb).abs() <= 1e-5 * fa.abs().max(fb.abs()).max(1e-30))
            || (loose16(asm) && half_near(a, b, quarter));
        assert!(
            ok,
            "{asm:?} {ins:x?}: {} on the device {a:#010x} ({fa}), evaluator {b:#010x} ({fb})",
            key.0
        );
    }
}

// ---------------------------------------------------------------------------------------
// Vectors

type Io<'a> = &'a [(Reg, u32)];

const V0: Reg = Reg::V(0);
const V1: Reg = Reg::V(1);
const V2: Reg = Reg::V(2);
const V3: Reg = Reg::V(3);
const V4: Reg = Reg::V(4);
const S0: Reg = Reg::S(0);
const S1: Reg = Reg::S(1);
const S2: Reg = Reg::S(2);
const S3: Reg = Reg::S(3);
const S4: Reg = Reg::S(4);
const S6: Reg = Reg::S(6);
const S7: Reg = Reg::S(7);
const SCC: Reg = Reg::Scc;
const VCC: Reg = Reg::VccLo;
const EXEC: Reg = Reg::ExecLo;

const fn f(x: f32) -> u32 {
    x.to_bits()
}

const INF: f32 = f32::INFINITY;

/// Runs a case: the program translates and validates, and every vector gives its outputs.
/// A byte dot product is one `OpSDot`/`OpUDot` where the host has them, else one field extract
/// per byte and operand, never a shift pair: the title's four heaviest compute programs were
/// 800k words, a third of it these shifts and multiplies.
#[test]
fn dot4_uses_the_packed_dot_product_or_field_extracts() {
    let count = |asm: &str, host: super::Host, op: u32| {
        let fun = func(&[asm]);
        let s = structure(&fun).unwrap();
        let p = super::emit::translate_on(&fun, &s, host).unwrap();
        validate(&p.words);
        let (mut at, mut n) = (5, 0);
        while at < p.words.len() {
            let w = p.words[at];
            n += usize::from((w & 0xffff) == op);
            at += (w >> 16) as usize;
        }
        n
    };
    let with = super::Host::default();
    let without = super::Host {
        integer_dot: false,
        ..with
    };
    for (asm, dot, ext) in [
        (
            "v_dot4_i32_i8 v3, v0, v1, v2",
            spirv::Op::SDot,
            spirv::Op::BitFieldSExtract,
        ),
        (
            "v_dot4_u32_u8 v3, v0, v1, v2",
            spirv::Op::UDot,
            spirv::Op::BitFieldUExtract,
        ),
    ] {
        assert_eq!(count(asm, with, dot as u32), 1, "{asm}");
        assert_eq!(count(asm, with, ext as u32), 0, "{asm}");
        assert_eq!(count(asm, without, dot as u32), 0, "{asm}");
        assert_eq!(count(asm, without, ext as u32), 8, "{asm}");
        assert_eq!(
            count(asm, without, spirv::Op::ShiftLeftLogical as u32),
            0,
            "{asm}"
        );
    }
    // the products still come out right
    let dot: Io = Box::leak(Box::new([
        (V0, 0x80_03_fe_01),
        (V1, 0xff_f9_06_05),
        (V2, 0x10),
    ]));
    check(&["v_dot4_i32_i8 v3, v0, v1, v2"], &[(dot, &[(V3, 116)])]);
}

fn check(asm: &[&str], vecs: &[(Io, Io)]) {
    let fun = func(asm);
    let s = structure(&fun).unwrap_or_else(|e| panic!("{asm:?}: {e}"));
    let p = translate(&fun, &s).unwrap_or_else(|e| panic!("{asm:?}: {e}"));
    validate(&p.words);
    let run = runner(&p);
    for (k, (ins, outs)) in vecs.iter().enumerate() {
        let out = interp(&fun, &s, ins).unwrap_or_else(|e| panic!("{asm:?}: {e}"));
        on_gpu(&run, &p, asm, ins, &out);
        for &(r, want) in *outs {
            let got = get(&out, r);
            let ok = got == want || (want == NAN && f32::from_bits(got).is_nan());
            assert!(
                ok,
                "{asm:?} vector {k} {ins:x?}: {r} = {got:#010x} ({}), want {want:#010x} ({})",
                f32::from_bits(got),
                f32::from_bits(want)
            );
        }
    }
}

fn near(asm: &[&str], x: u32, want: f32, tol: f32) {
    let fun = func(asm);
    let s = structure(&fun).unwrap();
    let p = translate(&fun, &s).unwrap();
    validate(&p.words);
    let out = interp(&fun, &s, &[(V0, x)]).unwrap();
    on_gpu(&runner(&p), &p, asm, &[(V0, x)], &out);
    let got = f32::from_bits(get(&out, V3));
    assert!(
        got == want || (got - want).abs() <= tol,
        "{asm:?} {}: {got}, want {want}",
        f32::from_bits(x)
    );
}

#[test]
fn float_arithmetic() {
    let (n, z, nz) = (NAN, 0.0f32, -0.0f32);
    let two = |a: f32, b: f32| -> Io { Box::leak(Box::new([(V0, f(a)), (V1, f(b))])) };
    let one = |r: u32| -> Io { Box::leak(Box::new([(V3, r)])) };
    check(
        &["v_add_f32 v3, v0, v1"],
        &[
            (two(1.0, 2.0), one(f(3.0))),
            (two(INF, -INF), one(n)),
            (two(nz, nz), one(f(nz))),
        ],
    );
    check(&["v_sub_f32 v3, v0, v1"], &[(two(3.0, 1.0), one(f(2.0)))]);
    check(
        &["v_subrev_f32 v3, v0, v1"],
        &[(two(3.0, 1.0), one(f(-2.0)))],
    );
    check(
        &["v_mul_f32 v3, v0, v1"],
        &[(two(2.0, 4.0), one(f(8.0))), (two(0.0, INF), one(n))],
    );
    // the legacy multiply: 0 * x = 0, even for infinities and NaNs
    check(
        &["v_mul_legacy_f32 v3, v0, v1"],
        &[
            (two(2.0, 3.0), one(f(6.0))),
            (two(0.0, INF), one(f(0.0))),
            (two(INF, 0.0), one(f(0.0))),
            (&[(V0, n), (V1, f(0.0))], one(f(0.0))),
            (two(INF, 2.0), one(f(INF))),
        ],
    );
    // IEEE-mode min / max: a NaN operand gives the other, -0 is below +0
    let min = [
        (two(1.0, 2.0), one(f(1.0))),
        (&[(V0, n), (V1, f(2.0))] as Io, one(f(2.0))),
        (&[(V0, f(2.0)), (V1, n)], one(f(2.0))),
        (&[(V0, n), (V1, n)], one(n)),
        (two(z, nz), one(f(nz))),
        (two(nz, z), one(f(nz))),
    ];
    check(&["v_min_f32 v3, v0, v1"], &min);
    let max = [
        (two(1.0, 2.0), one(f(2.0))),
        (&[(V0, n), (V1, f(2.0))] as Io, one(f(2.0))),
        (&[(V0, f(2.0)), (V1, n)], one(f(2.0))),
        (two(z, nz), one(f(z))),
        (two(nz, z), one(f(z))),
    ];
    check(&["v_max_f32 v3, v0, v1"], &max);
    let three = |a: f32, b: f32, c: f32| -> Io {
        Box::leak(Box::new([(V0, f(a)), (V1, f(b)), (V2, f(c))]))
    };
    check(
        &["v_fma_f32 v3, v0, v1, v2"],
        &[(three(2.0, 3.0, 4.0), one(f(10.0)))],
    );
    check(
        &["v_mad_f32 v3, v0, v1, v2"],
        &[(three(2.0, 3.0, 4.0), one(f(10.0)))],
    );
    check(
        &["v_mad_legacy_f32 v3, v0, v1, v2"],
        &[
            (three(2.0, 3.0, 4.0), one(f(10.0))),
            (three(0.0, INF, 5.0), one(f(5.0))),
        ],
    );
    // the destination is read: v3 starts at 1.0
    let acc =
        |a: f32, b: f32| -> Io { Box::leak(Box::new([(V0, f(a)), (V1, f(b)), (V3, f(1.0))])) };
    check(&["v_fmac_f32 v3, v0, v1"], &[(acc(2.0, 3.0), one(f(7.0)))]);
    check(&["v_mac_f32 v3, v0, v1"], &[(acc(2.0, 3.0), one(f(7.0)))]);
    // bytes (1, -2, 3, -128) . (5, 6, -7, -1) = 5 - 12 - 21 + 128 = 100, plus v3 = 0x10
    let dot: Io = Box::leak(Box::new([
        (V0, 0x80_03_fe_01),
        (V1, 0xff_f9_06_05),
        (V3, 0x10),
    ]));
    check(&["v_dot4c_i32_i8 v3, v0, v1"], &[(dot, one(116))]);
    // literal forms: 0x40400000 = 3.0
    for t in [
        "v_madak_f32 v3, v0, v1, 0x40400000",
        "v_fmaak_f32 v3, v0, v1, 0x40400000",
    ] {
        check(&[t], &[(two(2.0, 4.0), one(f(11.0)))]);
    }
    for t in [
        "v_madmk_f32 v3, v0, 0x40400000, v1",
        "v_fmamk_f32 v3, v0, 0x40400000, v1",
    ] {
        check(&[t], &[(two(2.0, 4.0), one(f(10.0)))]);
    }
    check(
        &["v_med3_f32 v3, v0, v1, v2"],
        &[
            (three(1.0, 5.0, 3.0), one(f(3.0))),
            (three(5.0, 1.0, 3.0), one(f(3.0))),
            (three(3.0, 3.0, 1.0), one(f(3.0))),
            (three(-2.0, -7.0, 4.0), one(f(-2.0))),
            // a NaN operand: the minimum of the others (the table's reading, unverified)
            (&[(V0, n), (V1, f(1.0)), (V2, f(2.0))], one(f(1.0))),
        ],
    );
    check(
        &["v_min3_f32 v3, v0, v1, v2"],
        &[(three(3.0, 1.0, 2.0), one(f(1.0)))],
    );
    check(
        &["v_max3_f32 v3, v0, v1, v2"],
        &[(three(3.0, 1.0, 2.0), one(f(3.0)))],
    );
}

#[test]
fn float_modifiers() {
    let two = |a: f32, b: f32| -> Io { Box::leak(Box::new([(V0, f(a)), (V1, f(b))])) };
    let one = |r: u32| -> Io { Box::leak(Box::new([(V3, r)])) };
    // -|v0| + v1, clamped to [0, 1], NaN to 0
    check(
        &["v_add_f32_e64 v3, -|v0|, v1 clamp"],
        &[
            (two(-2.0, 3.0), one(f(1.0))),
            (two(1.0, 0.25), one(f(0.0))),
            (two(-0.25, 2.0), one(f(1.0))),
            (two(-0.5, 1.0), one(f(0.5))),
            (&[(V0, NAN), (V1, f(1.0))], one(f(0.0))),
        ],
    );
    check(
        &["v_add_f32_e64 v3, |v0|, -v1"],
        &[(two(-2.0, -3.0), one(f(5.0)))],
    );
    check(
        &["v_mul_f32_e64 v3, v0, v1 mul:4"],
        &[(two(1.5, 2.0), one(f(12.0)))],
    );
    check(
        &["v_mul_f32_e64 v3, v0, v1 div:2"],
        &[(two(3.0, 2.0), one(f(3.0)))],
    );
}

#[test]
fn float_unary_and_conversions() {
    let x = |a: u32| -> Io { Box::leak(Box::new([(V0, a)])) };
    let one = |r: u32| -> Io { Box::leak(Box::new([(V3, r)])) };
    check(
        &["v_floor_f32 v3, v0"],
        &[(x(f(-1.5)), one(f(-2.0))), (x(f(2.5)), one(f(2.0)))],
    );
    check(
        &["v_ceil_f32 v3, v0"],
        &[(x(f(-1.5)), one(f(-1.0))), (x(f(1.25)), one(f(2.0)))],
    );
    check(
        &["v_trunc_f32 v3, v0"],
        &[(x(f(-1.5)), one(f(-1.0))), (x(f(1.75)), one(f(1.0)))],
    );
    check(
        &["v_rndne_f32 v3, v0"],
        &[
            (x(f(2.5)), one(f(2.0))),
            (x(f(3.5)), one(f(4.0))),
            (x(f(-0.5)), one(f(-0.0))),
        ],
    );
    check(
        &["v_fract_f32 v3, v0"],
        &[(x(f(1.25)), one(f(0.25))), (x(f(-0.25)), one(f(0.75)))],
    );
    check(
        &["v_rcp_f32 v3, v0"],
        &[(x(f(4.0)), one(f(0.25))), (x(f(0.0)), one(f(INF)))],
    );
    check(&["v_rsq_f32 v3, v0"], &[(x(f(4.0)), one(f(0.5)))]);
    check(
        &["v_sqrt_f32 v3, v0"],
        &[(x(f(16.0)), one(f(4.0))), (x(f(-1.0)), one(NAN))],
    );
    check(
        &["v_exp_f32 v3, v0"],
        &[(x(f(3.0)), one(f(8.0))), (x(f(-INF)), one(f(0.0)))],
    );
    check(
        &["v_log_f32 v3, v0"],
        &[(x(f(8.0)), one(f(3.0))), (x(f(0.0)), one(f(-INF)))],
    );
    // the sine takes revolutions: host precision accepted
    near(&["v_sin_f32 v3, v0"], f(0.25), 1.0, 1e-6);
    near(&["v_sin_f32 v3, v0"], f(0.0), 0.0, 1e-6);
    near(&["v_cos_f32 v3, v0"], f(0.5), -1.0, 1e-6);
    near(&["v_cos_f32 v3, v0"], f(0.0), 1.0, 1e-6);

    check(
        &["v_cvt_f32_u32 v3, v0"],
        &[
            (x(7), one(f(7.0))),
            (x(0xffff_ffff), one(f(4_294_967_296.0))),
        ],
    );
    check(
        &["v_cvt_f32_i32 v3, v0"],
        &[(x(-3i32 as u32), one(f(-3.0)))],
    );
    check(
        &["v_cvt_u32_f32 v3, v0"],
        &[
            (x(f(-1.0)), one(0)),
            (x(f(3.7)), one(3)),
            (x(NAN), one(0)),
            (x(f(5.0e9)), one(0xffff_ffff)),
            (x(f(4.0e9)), one(4_000_000_000)),
        ],
    );
    check(
        &["v_cvt_i32_f32 v3, v0"],
        &[
            (x(f(-3.7)), one(-3i32 as u32)),
            (x(f(3.0e9)), one(0x7fff_ffff)),
            (x(f(-3.0e9)), one(0x8000_0000)),
            (x(NAN), one(0)),
        ],
    );
    check(
        &["v_cvt_flr_i32_f32 v3, v0"],
        &[(x(f(-1.5)), one(-2i32 as u32))],
    );
    check(
        &["v_cvt_rpi_i32_f32 v3, v0"],
        &[(x(f(-1.5)), one(-1i32 as u32)), (x(f(2.5)), one(3))],
    );
    for (k, t) in [
        "v_cvt_f32_ubyte0 v3, v0",
        "v_cvt_f32_ubyte1 v3, v0",
        "v_cvt_f32_ubyte2 v3, v0",
        "v_cvt_f32_ubyte3 v3, v0",
    ]
    .iter()
    .enumerate()
    {
        check(&[t], &[(x(0x0403_0201), one(f(k as f32 + 1.0)))]);
    }
    check(
        &["v_frexp_exp_i32_f32 v3, v0"],
        &[
            (x(f(8.0)), one(4)),
            (x(f(-12.0)), one(4)),
            (x(f(0.5)), one(0)),
            (x(f(0.0)), one(0)),
            (x(f(INF)), one(0)),
        ],
    );
    check(
        &["v_frexp_mant_f32 v3, v0"],
        &[
            (x(f(8.0)), one(f(0.5))),
            (x(f(-12.0)), one(f(-0.75))),
            (x(f(0.0)), one(f(0.0))),
            (x(f(INF)), one(f(INF))),
        ],
    );
    let two = |a: u32, b: u32| -> Io { Box::leak(Box::new([(V0, a), (V1, b)])) };
    check(
        &["v_ldexp_f32 v3, v0, v1"],
        &[
            (two(f(1.5), 3), one(f(12.0))),
            (two(f(1.0), -2i32 as u32), one(f(0.25))),
            (two(f(1.0), 1000), one(f(INF))),
            (two(f(1.0), -1000i32 as u32), one(f(0.0))),
        ],
    );
}

#[test]
fn packed_half_arithmetic_selects_and_modifies_each_half() {
    let two = |a, b| -> Io { Box::leak(Box::new([(V0, a), (V1, b)])) };
    let one = |r| -> Io { Box::leak(Box::new([(V3, r)])) };
    check(
        &["v_pk_add_f16 v3, v0, v1"],
        &[
            (two(0x4000_3c00, 0xbc00_3800), one(0x3c00_3e00)),
            // Tie to even on both sides of 1, smallest subnormal and overflow.
            (two(0x3c01_3c00, 0x1000_1000), one(0x3c02_3c00)),
            (two(0x7bff_0001, 0x7bff_0001), one(0x7c00_0002)),
        ],
    );
    check(
        &["v_pk_mul_f16 v3, v0, v1"],
        &[
            (two(0xc000_3e00, 0x4200_4000), one(0xc600_4200)),
            (two(0x0003_0001, 0x3800_3800), one(0x0002_0000)),
            (two(0x0000_8000, 0xbc00_bc00), one(0x8000_0000)),
        ],
    );
    check(
        &["v_pk_add_f16 v3, v0, v1 op_sel:[1,0] op_sel_hi:[0,1] neg_lo:[1,0] neg_hi:[0,1]"],
        &[(two(0x4000_3c00, 0x3800_4200), one(0x3800_3c00))],
    );
    check(
        &["v_pk_mul_f16 v3, v0, v1 clamp"],
        &[(two(0xc000_4000, 0x4000_4000), one(0x0000_3c00))],
    );
    // Float inline constants occupy the low half; op_sel_hi can read it twice.
    check(
        &["v_pk_add_f16 v3, 0.15915494, v1"],
        &[(two(0, 0), one(0x0000_3118))],
    );
    check(
        &["v_pk_add_f16 v3, 0.15915494, v1 op_sel_hi:[0,1]"],
        &[(two(0, 0), one(0x3118_3118))],
    );
    check(
        &["v_pk_add_f16 v3, 0x31183118, v1"],
        &[(two(0, 0), one(0x3118_3118))],
    );
    check(
        &["v_pk_mul_f16 v3, v0, 0.5 op_sel_hi:[1,0]"],
        &[(two(0xc000_4000, 0), one(0xbc00_3c00))],
    );
    check(
        &["v_pk_min_f16 v3, v0, v1"],
        &[
            (two(0x0000_7e00, 0x8000_4000), one(0x8000_4000)),
            (two(0xc000_3c00, 0xbc00_4000), one(0xc000_3c00)),
        ],
    );
    check(
        &["v_pk_max_f16 v3, v0, v1"],
        &[
            (two(0x8000_4000, 0x0000_7e00), one(0x0000_4000)),
            (two(0xc000_3c00, 0xbc00_4000), one(0xbc00_4000)),
        ],
    );
    check(
        &[
            "s_mov_b32 exec_lo, 0",
            "v_pk_add_f16 v3, v0, v1",
            "s_mov_b32 exec_lo, -1",
        ],
        &[(
            &[(V0, 0x40003c00), (V1, 0x40003c00), (V3, 0x12345678)],
            one(0x12345678),
        )],
    );
}

#[test]
fn half_precision_conversions() {
    let two = |a: u32, b: u32| -> Io { Box::leak(Box::new([(V0, a), (V1, b)])) };
    let one = |r: u32| -> Io { Box::leak(Box::new([(V3, r)])) };
    // 1 + 3 * 2^-12 is 3/4 of a half-precision step above 1: round-to-zero keeps 0x3c00
    let above = 1.0 + 3.0 / 4096.0;
    check(
        &["v_cvt_pkrtz_f16_f32 v3, v0, v1"],
        &[
            (two(f(1.0), f(-2.0)), one(0xc000_3c00)),
            (two(f(above), f(65520.0)), one(0x7bff_3c00)),
            (two(f(1.0e-8), f(3.0e-6)), one(0x0032_0000)),
            (two(NAN, f(INF)), one(0x7c00_7e00)),
            (two(f(-INF), f(-65536.0)), one(0xfbff_fc00)),
            (two(f(-1.0e-8), f(6.0e-8)), one(0x0001_8000)),
        ],
    );
    // round to nearest even: 0x3c01
    check(
        &["v_cvt_f16_f32 v3, v0"],
        &[
            (&[(V0, f(1.0))], one(0x3c00)),
            (&[(V0, f(above))], one(0x3c01)),
            (&[(V0, f(65520.0))], one(0x7c00)),
            (&[(V0, f(-2.0))], one(0xc000)),
        ],
    );
    check(
        &["v_cvt_f32_f16 v3, v0"],
        &[
            (&[(V0, 0x3c00)], one(f(1.0))),
            (&[(V0, 0xfc00)], one(f(-INF))),
            (&[(V0, 0x0001)], one(0x3380_0000)),
            (&[(V0, 0x7e00)], one(NAN)),
        ],
    );
    check(
        &["v_pack_b32_f16 v3, v0, v1"],
        &[(two(0x1111_aaaa, 0x2222_bbbb), one(0xbbbb_aaaa))],
    );
    check(
        &["v_pack_b32_f16 v3, v0, v1 op_sel:[1,1]"],
        &[(two(0x1111_aaaa, 0x2222_bbbb), one(0x2222_1111))],
    );
    let three = |a: u32, b: u32, c: u32| -> Io { Box::leak(Box::new([(V0, a), (V1, b), (V2, c)])) };
    check(
        &["v_fma_mix_f32 v3, v0, v1, v2"],
        &[(three(f(2.0), f(3.0), f(4.0)), one(f(10.0)))],
    );
    // sources 0 and 2 are the low halves of f16 values: 1.0 * 3.0 + 2.0
    check(
        &["v_fma_mix_f32 v3, v0, v1, v2 op_sel_hi:[1,0,1]"],
        &[(three(0x3c00, f(3.0), 0x4000), one(f(5.0)))],
    );
    // source 0 is the high half
    check(
        &["v_fma_mix_f32 v3, v0, v1, v2 op_sel:[1,0,0] op_sel_hi:[1,0,0]"],
        &[(three(0x4000_3c00, f(3.0), f(4.0)), one(f(10.0)))],
    );
    // an inline float constant read as f16 is the f16 value (0x4000), not the low half of the
    // f32 bits (0), in either half: 3.0 * 2.0 + 1.0
    for text in [
        "v_fma_mix_f32 v3, v0, 2.0, v2 op_sel_hi:[0,1,0]",
        "v_fma_mix_f32 v3, v0, 2.0, v2 op_sel:[0,1,0] op_sel_hi:[0,1,0]",
    ] {
        check(&[text], &[(three(f(3.0), 0, f(1.0)), one(f(7.0)))]);
    }
    // the low or high half of the destination takes the f16 result; the other half stays
    let old = |v: u32| -> Io {
        Box::leak(Box::new([
            (V0, f(2.0)),
            (V1, f(3.0)),
            (V2, f(4.0)),
            (V3, v),
        ]))
    };
    check(
        &["v_fma_mixlo_f16 v3, v0, v1, v2"],
        &[(old(0xabcd_0000), one(0xabcd_4900))],
    );
    check(
        &["v_fma_mixhi_f16 v3, v0, v1, v2"],
        &[(old(0x0000_1234), one(0x4900_1234))],
    );
}

#[test]
fn cube_map_ops() {
    let xyz = |x: f32, y: f32, z: f32| -> Io {
        Box::leak(Box::new([(V0, f(x)), (V1, f(y)), (V2, f(z))]))
    };
    let one = |r: f32| -> Io { Box::leak(Box::new([(V3, f(r))])) };
    // (x, y, z): the major axis and its sign pick the face
    let cases = [
        ((2.0, 1.0, 0.0), 0.0),
        ((-3.0, 1.0, 0.0), 1.0),
        ((0.0, 4.0, 1.0), 2.0),
        ((0.0, -4.0, 1.0), 3.0),
        ((0.5, 1.0, 2.0), 4.0),
        ((0.0, 0.0, -1.0), 5.0),
    ];
    let vecs: Vec<(Io, Io)> = cases
        .iter()
        .map(|&((x, y, z), id)| (xyz(x, y, z), one(id)))
        .collect();
    check(&["v_cubeid_f32 v3, v0, v1, v2"], &vecs);
    check(
        &["v_cubema_f32 v3, v0, v1, v2"],
        &[
            (xyz(2.0, 1.0, 0.0), one(4.0)),
            (xyz(0.0, -4.0, 1.0), one(-8.0)),
            (xyz(0.5, 1.0, 2.0), one(4.0)),
        ],
    );
    check(
        &["v_cubesc_f32 v3, v0, v1, v2"],
        &[
            (xyz(4.0, 1.0, 2.0), one(-2.0)),
            (xyz(-4.0, 1.0, 2.0), one(2.0)),
            (xyz(0.0, -4.0, 1.0), one(0.0)),
            (xyz(0.5, 1.0, 2.0), one(0.5)),
            (xyz(1.0, 0.5, -2.0), one(-1.0)),
        ],
    );
    check(
        &["v_cubetc_f32 v3, v0, v1, v2"],
        &[
            (xyz(4.0, 1.0, 2.0), one(-1.0)),
            (xyz(0.0, -4.0, 1.0), one(-1.0)),
            (xyz(0.0, 4.0, 1.0), one(1.0)),
            (xyz(0.5, 1.0, 2.0), one(-1.0)),
            (xyz(1.0, 0.5, -2.0), one(-0.5)),
        ],
    );
}

const INTS: [u32; 9] = [
    0,
    1,
    2,
    31,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0x1234_5678,
    0xdead_beef,
];

/// Runs `asm` (inputs v0, v1, v2, result v3) over every triple of the interesting values.
fn sweep(asm: &str, want: impl Fn(u32, u32, u32) -> u32) {
    let fun = func(&[asm]);
    let s = structure(&fun).unwrap();
    let p = translate(&fun, &s).unwrap();
    validate(&p.words);
    let run = runner(&p);
    for a in INTS {
        for b in INTS {
            for c in [0, 5, 0x8000_0000, 0xffff_ffff] {
                let out = interp(&fun, &s, &[(V0, a), (V1, b), (V2, c)]).unwrap();
                on_gpu(&run, &p, &[asm], &[(V0, a), (V1, b), (V2, c)], &out);
                assert_eq!(
                    get(&out, V3),
                    want(a, b, c),
                    "{asm}: {a:#x}, {b:#x}, {c:#x}"
                );
            }
        }
    }
}

#[test]
fn v_movrels_reads_the_register_m0_past_its_source() {
    let (v2, v3, v5, v7) = (Reg::V(2), Reg::V(3), Reg::V(5), Reg::V(7));
    let ins = |m0: u32| {
        [
            (Reg::S(0), m0),
            (v2, 20),
            (v3, 30),
            (Reg::V(4), 40),
            (v5, 50),
            (Reg::V(6), 60),
            (v7, 70),
        ]
    };
    let (a, b, c, d) = (ins(0), ins(1), ins(5), ins(9));
    check(
        &["s_mov_b32 m0, s0", "v_movrels_b32 v7, v2"],
        &[
            (&a, &[(v7, 20)]),
            (&b, &[(v7, 30)]),
            (&c, &[(v7, 70)]),
            // past every register the program has: no value (undefined on the console)
            (&d, &[(v7, 0)]),
        ],
    );
}

#[test]
fn v_movrels_in_a_waterfall_loop_reads_each_lanes_own_index() {
    // the compiler's dynamic register indexing: one pass per distinct index
    let asm = [
        "s_mov_b32 s4, exec_lo",
        "v_readfirstlane_b32 s2, v1",
        "v_cmp_eq_u32_e32 vcc_lo, s2, v1",
        "s_and_saveexec_b32 s3, vcc_lo",
        "s_mov_b32 m0, s2",
        "v_movrels_b32 v6, v2",
        "s_xor_b32 exec_lo, exec_lo, s3",
        "s_cbranch_execnz 65529",
        "s_mov_b32 exec_lo, s4",
    ];
    let ins = |k: u32| {
        [
            (Reg::V(1), k),
            (Reg::V(2), 7),
            (Reg::V(3), 8),
            (Reg::V(4), 9),
        ]
    };
    let (a, b, c) = (ins(0), ins(1), ins(2));
    let v6 = Reg::V(6);
    check(
        &asm,
        &[(&a, &[(v6, 7)]), (&b, &[(v6, 8)]), (&c, &[(v6, 9)])],
    );
}

#[test]
fn v_movreld_writes_the_register_m0_past_its_destination() {
    let (v1, v2, v3, v4, v5) = (Reg::V(1), Reg::V(2), Reg::V(3), Reg::V(4), Reg::V(5));
    let ins = |m0: u32| {
        [
            (Reg::S(0), m0),
            (v1, 99),
            (v2, 20),
            (v3, 30),
            (v4, 40),
            (v5, 50),
        ]
    };
    let (a, b, c) = (ins(0), ins(2), ins(300));
    check(
        &["s_mov_b32 m0, s0", "v_movreld_b32 v2, v1"],
        &[
            (&a, &[(v2, 99), (v3, 30), (v4, 40), (v5, 50)]),
            (&b, &[(v2, 20), (v3, 30), (v4, 99), (v5, 50)]),
            // past every register: nothing is written
            (&c, &[(v2, 20), (v3, 30), (v4, 40), (v5, 50)]),
        ],
    );
    // a scalar source
    let d = [(Reg::S(0), 1), (Reg::S(1), 7), (v2, 20), (v3, 30)];
    check(
        &["s_mov_b32 m0, s0", "v_movreld_b32 v2, s1"],
        &[(&d, &[(v2, 20), (v3, 7)])],
    );
}

#[test]
fn v_movreld_writes_only_the_active_lanes() {
    let asm = [
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_and_saveexec_b32 s3, vcc_lo",
        "s_mov_b32 m0, s0",
        "v_movreld_b32 v2, v1",
    ];
    let (v0, v1, v2, v3) = (Reg::V(0), Reg::V(1), Reg::V(2), Reg::V(3));
    let ins = |lane: u32| [(Reg::S(0), 1), (v0, lane), (v1, 5), (v2, 20), (v3, 30)];
    let (on, off) = (ins(9), ins(1));
    check(
        &asm,
        &[(&on, &[(v2, 20), (v3, 5)]), (&off, &[(v2, 20), (v3, 30)])],
    );
}

#[test]
fn a_relative_write_is_read_back_by_a_relative_read() {
    // the compiler's indexed local array: write element m0, read element m0 (and the first)
    let asm = [
        "s_mov_b32 m0, s0",
        "v_movreld_b32 v2, v1",
        "v_movrels_b32 v6, v2",
        "v_mov_b32 v7, v2",
    ];
    let (v1, v2, v3, v6, v7) = (Reg::V(1), Reg::V(2), Reg::V(3), Reg::V(6), Reg::V(7));
    let ins = |m0: u32| [(Reg::S(0), m0), (v1, 99), (v2, 20), (v3, 30)];
    let (a, b) = (ins(0), ins(1));
    check(
        &asm,
        &[(&a, &[(v6, 99), (v7, 99)]), (&b, &[(v6, 99), (v7, 20)])],
    );
}

#[test]
fn v_movrelsd_moves_between_registers_m0_past_both_operands() {
    let (v2, v3, v4, v6, v7) = (Reg::V(2), Reg::V(3), Reg::V(4), Reg::V(6), Reg::V(7));
    let ins = |m0: u32| {
        [
            (Reg::S(0), m0),
            (v2, 20),
            (v3, 30),
            (v4, 40),
            (v6, 60),
            (v7, 70),
        ]
    };
    let (a, b) = (ins(0), ins(1));
    check(
        &["s_mov_b32 m0, s0", "v_movrelsd_b32 v6, v2"],
        &[(&a, &[(v6, 20), (v7, 70)]), (&b, &[(v6, 60), (v7, 30)])],
    );
    // overlapping ranges: the source is read before the destination is written
    check(
        &["s_mov_b32 m0, s0", "v_movrelsd_b32 v3, v2"],
        &[(&b, &[(v3, 30), (v4, 30)])],
    );
}

#[test]
fn v_movrelsd_2_takes_each_index_from_its_half_of_m0() {
    let (v2, v3, v6, v8) = (Reg::V(2), Reg::V(3), Reg::V(6), Reg::V(8));
    let ins = [
        (Reg::S(0), 0x0002_0001),
        (v2, 20),
        (v3, 30),
        (v6, 60),
        (v8, 80),
    ];
    check(
        &["s_mov_b32 m0, s0", "v_movrelsd_2_b32 v6, v2"],
        &[(&ins, &[(v6, 60), (v8, 30)])],
    );
}

#[test]
fn v_swap_exchanges_two_registers_in_the_active_lanes() {
    let asm = [
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_and_saveexec_b32 s3, vcc_lo",
        "v_swap_b32 v1, v2",
    ];
    let (v0, v1, v2) = (Reg::V(0), Reg::V(1), Reg::V(2));
    check(
        &asm,
        &[
            (&[(v0, 9), (v1, 5), (v2, 7)], &[(v1, 7), (v2, 5)]),
            // an inactive lane keeps both
            (&[(v0, 1), (v1, 5), (v2, 7)], &[(v1, 5), (v2, 7)]),
        ],
    );
}

#[test]
fn integer_vector_ops() {
    let sh = |x: u32| x & 31;
    sweep("v_add_nc_u32 v3, v0, v1", |a, b, _| a.wrapping_add(b));
    sweep("v_sub_nc_u32 v3, v0, v1", |a, b, _| a.wrapping_sub(b));
    sweep("v_subrev_nc_u32 v3, v0, v1", |a, b, _| b.wrapping_sub(a));
    sweep("v_and_b32 v3, v0, v1", |a, b, _| a & b);
    sweep("v_or_b32 v3, v0, v1", |a, b, _| a | b);
    sweep("v_xor_b32 v3, v0, v1", |a, b, _| a ^ b);
    sweep("v_xnor_b32 v3, v0, v1", |a, b, _| !(a ^ b));
    sweep("v_not_b32 v3, v0", |a, _, _| !a);
    sweep("v_bfrev_b32 v3, v0", |a, _, _| a.reverse_bits());
    sweep("v_lshlrev_b32 v3, v0, v1", move |a, b, _| b << sh(a));
    sweep("v_lshrrev_b32 v3, v0, v1", move |a, b, _| b >> sh(a));
    sweep("v_ashrrev_i32 v3, v0, v1", move |a, b, _| {
        ((b as i32) >> sh(a)) as u32
    });
    sweep("v_min_i32 v3, v0, v1", |a, b, _| {
        (a as i32).min(b as i32) as u32
    });
    sweep("v_max_i32 v3, v0, v1", |a, b, _| {
        (a as i32).max(b as i32) as u32
    });
    sweep("v_min_u32 v3, v0, v1", |a, b, _| a.min(b));
    sweep("v_max_u32 v3, v0, v1", |a, b, _| a.max(b));
    sweep("v_mul_lo_u32 v3, v0, v1", |a, b, _| a.wrapping_mul(b));
    sweep("v_mul_hi_u32 v3, v0, v1", |a, b, _| {
        ((u64::from(a) * u64::from(b)) >> 32) as u32
    });
    sweep("v_mul_hi_i32 v3, v0, v1", |a, b, _| {
        ((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32
    });
    let u24 = |x: u32| u64::from(x & 0xff_ffff);
    let i24 = |x: u32| i64::from(((x << 8) as i32) >> 8);
    sweep("v_mul_u32_u24 v3, v0, v1", move |a, b, _| {
        (u24(a) * u24(b)) as u32
    });
    sweep("v_mul_hi_u32_u24 v3, v0, v1", move |a, b, _| {
        ((u24(a) * u24(b)) >> 32) as u32
    });
    sweep("v_mul_i32_i24 v3, v0, v1", move |a, b, _| {
        (i24(a) * i24(b)) as u32
    });
    sweep("v_mul_hi_i32_i24 v3, v0, v1", move |a, b, _| {
        ((i24(a) * i24(b)) >> 32) as u32
    });
    sweep("v_mad_u32_u24 v3, v0, v1, v2", move |a, b, c| {
        ((u24(a) * u24(b)) as u32).wrapping_add(c)
    });
    sweep("v_mad_i32_i24 v3, v0, v1, v2", move |a, b, c| {
        ((i24(a) * i24(b)) as u32).wrapping_add(c)
    });
    // packed 16-bit halves: the low result from the low halves, the high one from the high halves
    let pk = |a: u32, b: u32, f: fn(u16, u16) -> u16| {
        u32::from(f(a as u16, b as u16)) | u32::from(f((a >> 16) as u16, (b >> 16) as u16)) << 16
    };
    sweep("v_pk_add_u16 v3, v0, v1", move |a, b, _| {
        pk(a, b, u16::wrapping_add)
    });
    sweep("v_pk_sub_i16 v3, v0, v1", move |a, b, _| {
        pk(a, b, u16::wrapping_sub)
    });
    sweep("v_pk_mul_lo_u16 v3, v0, v1", move |a, b, _| {
        pk(a, b, u16::wrapping_mul)
    });
    sweep("v_pk_lshlrev_b16 v3, v0, v1", move |a, b, _| {
        pk(a, b, |n, x| x << (n & 15))
    });
    sweep("v_pk_lshrrev_b16 v3, v0, v1", move |a, b, _| {
        pk(a, b, |n, x| x >> (n & 15))
    });
    sweep("v_pk_ashrrev_i16 v3, v0, v1", move |a, b, _| {
        pk(a, b, |n, x| ((x as i16) >> (n & 15)) as u16)
    });
    sweep("v_pk_min_i16 v3, v0, v1", move |a, b, _| {
        pk(a, b, |x, y| (x as i16).min(y as i16) as u16)
    });
    sweep("v_pk_max_u16 v3, v0, v1", move |a, b, _| pk(a, b, u16::max));
    // low result: high half of v0 + low half of v1; high result: low half of v0 + high half of v1
    sweep(
        "v_pk_add_u16 v3, v0, v1 op_sel:[1,0] op_sel_hi:[0,1]",
        |a, b, _| {
            let lo = ((a >> 16) as u16).wrapping_add(b as u16);
            let hi = (a as u16).wrapping_add((b >> 16) as u16);
            u32::from(lo) | u32::from(hi) << 16
        },
    );
    let bytes = |x: u32| x.to_le_bytes();
    sweep("v_dot4_i32_i8 v3, v0, v1, v2", move |a, b, c| {
        let p = bytes(a)
            .into_iter()
            .zip(bytes(b))
            .map(|(x, y)| i32::from(x as i8) * i32::from(y as i8));
        p.fold(c, |s, v| s.wrapping_add(v as u32))
    });
    sweep("v_dot4_u32_u8 v3, v0, v1, v2", move |a, b, c| {
        let p = bytes(a)
            .into_iter()
            .zip(bytes(b))
            .map(|(x, y)| u32::from(x) * u32::from(y));
        p.fold(c, u32::wrapping_add)
    });
    sweep("v_bfi_b32 v3, v0, v1, v2", |m, a, b| (m & a) | (!m & b));
    sweep("v_alignbit_b32 v3, v0, v1, v2", move |a, b, c| {
        ((u64::from(a) << 32 | u64::from(b)) >> sh(c)) as u32
    });
    sweep("v_alignbyte_b32 v3, v0, v1, v2", |a, b, c| {
        ((u64::from(a) << 32 | u64::from(b)) >> (8 * (c & 3))) as u32
    });
    sweep("v_med3_i32 v3, v0, v1, v2", |a, b, c| {
        let mut v = [a as i32, b as i32, c as i32];
        v.sort_unstable();
        v[1] as u32
    });
    sweep("v_med3_u32 v3, v0, v1, v2", |a, b, c| {
        let mut v = [a, b, c];
        v.sort_unstable();
        v[1]
    });
    sweep("v_min3_u32 v3, v0, v1, v2", |a, b, c| a.min(b).min(c));
    sweep("v_max3_i32 v3, v0, v1, v2", |a, b, c| {
        (a as i32).max(b as i32).max(c as i32) as u32
    });
    sweep("v_add3_u32 v3, v0, v1, v2", |a, b, c| {
        a.wrapping_add(b).wrapping_add(c)
    });
    sweep("v_lshl_add_u32 v3, v0, v1, v2", move |a, b, c| {
        (a << sh(b)).wrapping_add(c)
    });
    sweep("v_add_lshl_u32 v3, v0, v1, v2", move |a, b, c| {
        a.wrapping_add(b) << sh(c)
    });
    sweep("v_lshl_or_b32 v3, v0, v1, v2", move |a, b, c| {
        (a << sh(b)) | c
    });
    sweep("v_and_or_b32 v3, v0, v1, v2", |a, b, c| (a & b) | c);
    sweep("v_or3_b32 v3, v0, v1, v2", |a, b, c| a | b | c);
    sweep("v_xad_u32 v3, v0, v1, v2", |a, b, c| {
        (a ^ b).wrapping_add(c)
    });
    sweep("v_bcnt_u32_b32 v3, v0, v1", |a, b, _| {
        a.count_ones().wrapping_add(b)
    });
    sweep("v_bfm_b32 v3, v0, v1", move |a, b, _| {
        (((1u64 << sh(a)) - 1) as u32) << sh(b)
    });
    sweep("v_ffbh_u32 v3, v0", |a, _, _| {
        if a == 0 {
            u32::MAX
        } else {
            a.leading_zeros()
        }
    });
    sweep("v_ffbl_b32 v3, v0", |a, _, _| {
        if a == 0 {
            u32::MAX
        } else {
            a.trailing_zeros()
        }
    });
    sweep("v_ffbh_i32 v3, v0", |a, _, _| {
        if a == 0 || a == u32::MAX {
            u32::MAX
        } else if (a as i32) < 0 {
            (!a).leading_zeros()
        } else {
            a.leading_zeros()
        }
    });
    // field extraction: offset and width are 5 bits; width 0 gives 0
    sweep("v_bfe_u32 v3, v0, v1, v2", move |a, b, c| {
        let w = c & 31;
        if w == 0 {
            0
        } else {
            (a >> sh(b)) & (((1u64 << w) - 1) as u32)
        }
    });
    sweep("v_bfe_i32 v3, v0, v1, v2", move |a, b, c| {
        let w = c & 31;
        if w == 0 {
            0
        } else {
            let x = (((a as i32) >> sh(b)) as u32) & (((1u64 << w) - 1) as u32);
            (((x << (32 - w)) as i32) >> (32 - w)) as u32
        }
    });
}

#[test]
fn byte_permute() {
    let abs = |a: u32, b: u32, c: u32| -> Io { Box::leak(Box::new([(V0, a), (V1, b), (V2, c)])) };
    let one = |r: u32| -> Io { Box::leak(Box::new([(V3, r)])) };
    // bytes 0..=3 are the second source, 4..=7 the first
    check(
        &["v_perm_b32 v3, v0, v1, v2"],
        &[
            (abs(0x0f0e_0d0c, 0x0302_0100, 0x0706_0504), one(0x0f0e_0d0c)),
            (abs(0x0f0e_0d0c, 0x0302_0100, 0x0001_0203), one(0x0001_0203)),
            (abs(0x0f0e_0d0c, 0x0302_0100, 0x0c0c_0c0c), one(0)),
            (abs(0, 0, 0xffff_ffff), one(0xffff_ffff)),
            // 8 and 9: 0xff when bit 15 / 31 of the second source is set; 10, 11: the first
            (abs(0, 0x0000_8000, 0x0c0c_0c08), one(0x0000_00ff)),
            (abs(0, 0x8000_0000, 0x0c0c_0c09), one(0x0000_00ff)),
            (abs(0x0000_8000, 0, 0x0c0c_0c0a), one(0x0000_00ff)),
            (abs(0x0000_8000, 0, 0x0c0c_0c0b), one(0)),
        ],
    );
}

#[test]
fn integer_vector_64_bit_shifts() {
    let ins =
        |lo: u32, hi: u32, n: u32| -> Io { Box::leak(Box::new([(V0, n), (V1, lo), (V2, hi)])) };
    let out = |lo: u32, hi: u32| -> Io { Box::leak(Box::new([(V3, lo), (V4, hi)])) };
    check(
        &["v_lshlrev_b64 v[3:4], v0, v[1:2]"],
        &[
            (ins(0xf000_0000, 1, 4), out(0, 0x1f)),
            (ins(1, 0, 36), out(0, 0x10)),
            (ins(0x1234, 0x5678, 0), out(0x1234, 0x5678)),
            (ins(1, 0, 64), out(1, 0)),
        ],
    );
    check(
        &["v_lshrrev_b64 v[3:4], v0, v[1:2]"],
        &[
            (ins(0, 0x1f, 4), out(0xf000_0000, 1)),
            (ins(0, 0x10, 36), out(1, 0)),
            (ins(0x1234, 0x5678, 0), out(0x1234, 0x5678)),
        ],
    );
    check(
        &["v_ashrrev_i64 v[3:4], v0, v[1:2]"],
        &[
            (ins(0, 0x8000_0000, 36), out(0xf800_0000, 0xffff_ffff)),
            (ins(0, 0x8000_0000, 63), out(0xffff_ffff, 0xffff_ffff)),
            (ins(0, 0x4000_0000, 62), out(1, 0)),
        ],
    );
}

#[test]
fn carries_and_selects() {
    let ab = |a: u32, b: u32| -> Io { Box::leak(Box::new([(V0, a), (V1, b)])) };
    let r = |v: u32, c: u32| -> Io { Box::leak(Box::new([(V3, v), (S2, c)])) };
    check(
        &["v_add_co_u32 v3, s2, v0, v1"],
        &[(ab(0xffff_ffff, 1), r(0, 1)), (ab(1, 2), r(3, 0))],
    );
    check(
        &["v_sub_co_u32 v3, s2, v0, v1"],
        &[(ab(1, 2), r(0xffff_ffff, 1)), (ab(2, 1), r(1, 0))],
    );
    check(
        &["v_subrev_co_u32 v3, s2, v0, v1"],
        &[(ab(2, 1), r(0xffff_ffff, 1)), (ab(1, 2), r(1, 0))],
    );
    // the carry in comes out of a compare: v2 < v4
    let cin = |a: u32, b: u32, c: bool| -> Io {
        // v2 < v4 exactly when `c`
        Box::leak(Box::new([(V0, a), (V1, b), (V2, 0), (V4, u32::from(c))]))
    };
    let rv = |v: u32, c: u32| -> Io { Box::leak(Box::new([(V3, v), (VCC, c)])) };
    let lt = "v_cmp_lt_u32 vcc_lo, v2, v4";
    check(
        &[lt, "v_add_co_ci_u32 v3, vcc_lo, v0, v1, vcc_lo"],
        &[
            (cin(0xffff_fffe, 1, true), rv(0, 1)),
            (cin(0xffff_ffff, 0, true), rv(0, 1)),
            (cin(0xffff_ffff, 0, false), rv(0xffff_ffff, 0)),
            (cin(1, 2, true), rv(4, 0)),
        ],
    );
    check(
        &[lt, "v_sub_co_ci_u32 v3, vcc_lo, v0, v1, vcc_lo"],
        &[
            (cin(0, 0, true), rv(0xffff_ffff, 1)),
            (cin(5, 3, true), rv(1, 0)),
            (cin(3, 3, true), rv(0xffff_ffff, 1)),
            (cin(3, 3, false), rv(0, 0)),
        ],
    );
    check(
        &[lt, "v_subrev_co_ci_u32 v3, vcc_lo, v0, v1, vcc_lo"],
        &[
            (cin(3, 5, true), rv(1, 0)),
            (cin(5, 3, true), rv(0xffff_fffd, 1)),
        ],
    );
    // select by a compare, and by a scalar whose bit 0 is the lane's bit
    let sel = |a: u32, b: u32, m: u32| -> Io { Box::leak(Box::new([(V0, a), (V1, b), (S2, m)])) };
    let o = |v: u32| -> Io { Box::leak(Box::new([(V3, v)])) };
    check(
        &["v_cndmask_b32_e64 v3, v0, v1, s2"],
        &[(sel(10, 20, 0), o(10)), (sel(10, 20, 1), o(20))],
    );
    check(
        &[
            "v_cmp_lt_u32 vcc_lo, v0, v1",
            "v_cndmask_b32 v3, v0, v1, vcc_lo",
        ],
        &[
            (sel(10, 20, 0), o(20)),
            (sel(20, 10, 0), o(20)),
            (sel(7, 7, 0), o(7)),
        ],
    );
}

const FPAIRS: [(f32, f32); 5] = [
    (1.0, 2.0),
    (2.0, 1.0),
    (1.0, 1.0),
    (f32::NAN, 1.0),
    (1.0, f32::NAN),
];

#[test]
fn float_compares() {
    // (opcode, truth on each pair of FPAIRS): ordered tests are false on NaN, `n*` true
    let table: [(&str, [u32; 5]); 16] = [
        ("v_cmp_f_f32 vcc_lo, v0, v1", [0, 0, 0, 0, 0]),
        ("v_cmp_lt_f32 vcc_lo, v0, v1", [1, 0, 0, 0, 0]),
        ("v_cmp_eq_f32 vcc_lo, v0, v1", [0, 0, 1, 0, 0]),
        ("v_cmp_le_f32 vcc_lo, v0, v1", [1, 0, 1, 0, 0]),
        ("v_cmp_gt_f32 vcc_lo, v0, v1", [0, 1, 0, 0, 0]),
        ("v_cmp_lg_f32 vcc_lo, v0, v1", [1, 1, 0, 0, 0]),
        ("v_cmp_ge_f32 vcc_lo, v0, v1", [0, 1, 1, 0, 0]),
        ("v_cmp_o_f32 vcc_lo, v0, v1", [1, 1, 1, 0, 0]),
        ("v_cmp_u_f32 vcc_lo, v0, v1", [0, 0, 0, 1, 1]),
        ("v_cmp_nge_f32 vcc_lo, v0, v1", [1, 0, 0, 1, 1]),
        ("v_cmp_nlg_f32 vcc_lo, v0, v1", [0, 0, 1, 1, 1]),
        ("v_cmp_ngt_f32 vcc_lo, v0, v1", [1, 0, 1, 1, 1]),
        ("v_cmp_nle_f32 vcc_lo, v0, v1", [0, 1, 0, 1, 1]),
        ("v_cmp_neq_f32 vcc_lo, v0, v1", [1, 1, 0, 1, 1]),
        ("v_cmp_nlt_f32 vcc_lo, v0, v1", [0, 1, 1, 1, 1]),
        ("v_cmp_tru_f32 vcc_lo, v0, v1", [1, 1, 1, 1, 1]),
    ];
    for (asm, truth) in table {
        let fun = func(&[asm]);
        let s = structure(&fun).unwrap();
        let p = translate(&fun, &s).unwrap();
        validate(&p.words);
        let run = runner(&p);
        for (k, (a, b)) in FPAIRS.iter().enumerate() {
            let out = interp(&fun, &s, &[(V0, f(*a)), (V1, f(*b))]).unwrap();
            on_gpu(&run, &p, &[asm], &[(V0, f(*a)), (V1, f(*b))], &out);
            assert_eq!(get(&out, VCC), truth[k], "{asm}: {a}, {b}");
        }
    }
    // the VOP3 form: source modifiers, the result in an SGPR
    check(
        &["v_cmp_lt_f32_e64 s2, -v0, |v1|"],
        &[
            (&[(V0, f(-2.0)), (V1, f(-3.0))], &[(S2, 1)]),
            (&[(V0, f(2.0)), (V1, f(3.0))], &[(S2, 1)]),
            (&[(V0, f(-2.0)), (V1, f(1.0))], &[(S2, 0)]),
        ],
    );
}

#[test]
fn half_float_compares() {
    let table = [
        ("f", [0, 0, 0, 0, 0]),
        ("lt", [1, 0, 0, 0, 0]),
        ("eq", [0, 0, 1, 0, 0]),
        ("le", [1, 0, 1, 0, 0]),
        ("gt", [0, 1, 0, 0, 0]),
        ("lg", [1, 1, 0, 0, 0]),
        ("ge", [0, 1, 1, 0, 0]),
        ("o", [1, 1, 1, 0, 0]),
        ("u", [0, 0, 0, 1, 1]),
        ("nge", [1, 0, 0, 1, 1]),
        ("nlg", [0, 0, 1, 1, 1]),
        ("ngt", [1, 0, 1, 1, 1]),
        ("nle", [0, 1, 0, 1, 1]),
        ("neq", [1, 1, 0, 1, 1]),
        ("nlt", [0, 1, 1, 1, 1]),
        ("tru", [1, 1, 1, 1, 1]),
    ];
    // 1 < 2, 2 > 1, equality, quiet NaN, signalling NaN. The unused high halves
    // carry contradictory values (NaNs and zero), so a dword/f32 comparison cannot pass.
    let pairs = [
        (0x7e00_3c00, 0x0000_4000),
        (0x0000_4000, 0x7e00_3c00),
        (0x7e00_3c00, 0x0000_3c00),
        (0x0000_7e00, 0x7e00_3c00),
        (0x7e00_3c00, 0x0000_7c01),
    ];
    for (op, truth) in table {
        for (asm, dst) in [
            (format!("v_cmp_{op}_f16 vcc_lo, v0, v1"), VCC),
            (format!("v_cmp_{op}_f16_e64 s2, v0, v1"), S2),
            (format!("v_cmpx_{op}_f16 v0, v1"), EXEC),
            (format!("v_cmpx_{op}_f16_e64 v0, v1"), EXEC),
        ] {
            let fun = func(&[&asm]);
            let s = structure(&fun).unwrap();
            let p = translate(&fun, &s).unwrap();
            validate(&p.words);
            let run = runner(&p);
            for ((a, b), expected) in pairs.into_iter().zip(truth) {
                let ins = [(V0, a), (V1, b)];
                let out = interp(&fun, &s, &ins).unwrap();
                assert_eq!(get(&out, dst), expected, "{asm}: {a:#x}, {b:#x}");
                on_gpu(&run, &p, &[&asm], &ins, &out);
            }
        }
    }
}

#[test]
fn half_float_compare_classes() {
    // Class bits 0..9: sNaN, qNaN, -inf, -normal, -subnormal, -0,
    // +0, +subnormal, +normal, +inf. Widening first would lose the subnormal class.
    let values = [
        0x7c01, 0x7e00, 0xfc00, 0xbc00, 0x8001, 0x8000, 0, 1, 0x3c00, 0x7c00,
    ];
    for (asm, dst) in [
        ("v_cmp_class_f16 vcc_lo, v0, v1", VCC),
        ("v_cmp_class_f16_e64 s2, v0, v1", S2),
        ("v_cmpx_class_f16 v0, v1", EXEC),
        ("v_cmpx_class_f16_e64 v0, v1", EXEC),
    ] {
        let fun = func(&[asm]);
        let s = structure(&fun).unwrap();
        let p = translate(&fun, &s).unwrap();
        validate(&p.words);
        let run = runner(&p);
        for (class, value) in values.into_iter().enumerate() {
            for mask in [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 0x3ff, 0xffff_fc00] {
                let ins = [(V0, 0x7e00_0000 | value), (V1, mask)];
                let out = interp(&fun, &s, &ins).unwrap();
                assert_eq!(
                    get(&out, dst),
                    (mask >> class) & 1,
                    "{asm}: {value:#x}, {mask:#x}"
                );
                on_gpu(&run, &p, &[asm], &ins, &out);
            }
        }
    }
    check(
        &["v_cmp_class_f16_e64 s2, 1.0, v1"],
        &[(&[(V1, 1 << 8)], &[(S2, 1)]), (&[(V1, 1 << 6)], &[(S2, 0)])],
    );
    // The inline 1/(2*pi) selector is 0x3118 as f16; class masks use its bits too.
    check(
        &["v_cmp_class_f16_e64 s2, v0, 0.15915494"],
        &[(&[(V0, 0x8001)], &[(S2, 1)]), (&[(V0, 0x7c01)], &[(S2, 0)])],
    );
}

#[test]
fn half_float_compare_operands_and_exec() {
    check(
        &["v_cmp_lt_f16 vcc_lo, v0, v1"],
        &[
            (&[(V0, 0x8000), (V1, 0)], &[(VCC, 0)]),      // signed zeros
            (&[(V0, 0xfc00), (V1, 0x7c00)], &[(VCC, 1)]), // infinities
            (&[(V0, 0x7c00), (V1, 0x7c00)], &[(VCC, 0)]),
            (&[(V0, 0xc000), (V1, 0xbc00)], &[(VCC, 1)]), // -2 < -1
            (&[(V0, 0x8001), (V1, 0x8000)], &[(VCC, 1)]), // negative subnormal
            (&[(V0, 0), (V1, 1)], &[(VCC, 1)]),           // positive subnormal
        ],
    );
    check(
        &["v_cmp_class_f16_e64 s2, -v0, v1"],
        &[
            (&[(V0, 0x8001), (V1, 1 << 7)], &[(S2, 1)]),
            (&[(V0, 0), (V1, 1 << 5)], &[(S2, 1)]),
        ],
    );
    check(
        &["v_cmp_class_f16_e64 s2, |v0|, v1"],
        &[(&[(V0, 0xfc00), (V1, 1 << 9)], &[(S2, 1)])],
    );
    check(
        &["v_cmp_eq_f16 vcc_lo, v0, v1"],
        &[(&[(V0, 0x8000), (V1, 0)], &[(VCC, 1)])],
    );
    check(
        &["v_cmp_lt_f16_e64 s2, -v0, |v1|"],
        &[
            (&[(V0, 0xc000), (V1, 0xc200)], &[(S2, 1)]), // 2 < 3
            (&[(V0, 0x4000), (V1, 0x4200)], &[(S2, 1)]), // -2 < 3
            (&[(V0, 0xc000), (V1, 0x3c00)], &[(S2, 0)]),
        ],
    );
    check(
        &["v_cmp_eq_f16_sdwa vcc_lo, v0, v1 src0_sel:WORD_1 src1_sel:WORD_0"],
        &[
            (&[(V0, 0x4000_3c00), (V1, 0x7e00_4000)], &[(VCC, 1)]),
            (&[(V0, 0x3c00_4000), (V1, 0x7e00_4000)], &[(VCC, 0)]),
        ],
    );
    check(
        &["v_cmp_lt_f16_sdwa vcc_lo, -|v0|, v1 src0_sel:WORD_1 src1_sel:WORD_1"],
        &[(&[(V0, 0xc200_7e00), (V1, 0xc000_7e00)], &[(VCC, 1)])],
    );
    for asm in [
        "v_cmp_lt_f16 vcc_lo, 1.0, v1",
        "v_cmp_lt_f16_e64 s2, v0, 2.0",
        "v_cmp_lt_f16_sdwa vcc_lo, 1.0, v1 src0_sel:WORD_0 src1_sel:WORD_0",
    ] {
        let dst = if asm.contains("e64") { S2 } else { VCC };
        check(&[asm], &[(&[(V0, 0x3c00), (V1, 0x4000)], &[(dst, 1)])]);
    }
    check(
        &["v_cmp_lt_f16 vcc_lo, 0x3555, v1"],
        &[(&[(V1, 0x3c00)], &[(VCC, 1)])],
    );
    for asm in ["v_cmpx_lt_f16 v0, v1", "v_cmpx_lt_f16_e64 v0, v1"] {
        check(
            &[asm, "v_mov_b32 v3, 1.0"],
            &[
                (
                    &[(V0, 0x3c00), (V1, 0x4000), (V3, 7)],
                    &[(EXEC, 1), (V3, f(1.0))],
                ),
                (
                    &[(V0, 0x4000), (V1, 0x3c00), (V3, 7)],
                    &[(EXEC, 0), (V3, 7)],
                ),
            ],
        );
    }
    check(
        &["[w64] v_cmp_lt_f16 vcc, v0, v1"],
        &[(&[(V0, 0x3c00), (V1, 0x4000)], &[(VCC, 1), (Reg::VccHi, 1)])],
    );
    check(
        &["[w64] v_cmpx_lt_f16_e64 v0, v1"],
        &[(
            &[(V0, 0x4000), (V1, 0x3c00)],
            &[(EXEC, 0), (Reg::ExecHi, 0)],
        )],
    );
}

#[test]
fn integer_compares_and_class() {
    let pairs: [(u32, u32); 5] = [(1, 2), (2, 1), (5, 5), (0xffff_ffff, 1), (1, 0xffff_ffff)];
    type Cmp = fn(u32, u32) -> bool;
    let ops: [(&str, Cmp, Cmp); 6] = [
        ("eq", |a, b| a == b, |a, b| a == b),
        ("ne", |a, b| a != b, |a, b| a != b),
        ("lt", |a, b| (a as i32) < b as i32, |a, b| a < b),
        ("le", |a, b| (a as i32) <= b as i32, |a, b| a <= b),
        ("gt", |a, b| (a as i32) > b as i32, |a, b| a > b),
        ("ge", |a, b| (a as i32) >= b as i32, |a, b| a >= b),
    ];
    for (op, si, un) in ops {
        for (ty, g) in [("i32", si), ("u32", un)] {
            let asm = format!("v_cmp_{op}_{ty} vcc_lo, v0, v1");
            let fun = func(&[asm.as_str()]);
            let s = structure(&fun).unwrap();
            let p = translate(&fun, &s).unwrap();
            validate(&p.words);
            let run = runner(&p);
            for (a, b) in pairs {
                let out = interp(&fun, &s, &[(V0, a), (V1, b)]).unwrap();
                on_gpu(&run, &p, &[asm.as_str()], &[(V0, a), (V1, b)], &out);
                assert_eq!(get(&out, VCC), u32::from(g(a, b)), "{asm}: {a:#x} {b:#x}");
            }
        }
    }
    // 64-bit compares
    let wide = |lo0, hi0, lo1, hi1| -> Io {
        Box::leak(Box::new([(V0, lo0), (V1, hi0), (V2, lo1), (V3, hi1)]))
    };
    let b = |x: u32| -> Io { Box::leak(Box::new([(VCC, x)])) };
    check(
        &["v_cmp_lt_u64 vcc_lo, v[0:1], v[2:3]"],
        &[
            (wide(5, 1, 4, 2), b(1)),
            (wide(5, 2, 4, 1), b(0)),
            (wide(4, 1, 5, 1), b(1)),
            (wide(5, 1, 5, 1), b(0)),
            (wide(0, 0x8000_0000, 0, 1), b(0)),
        ],
    );
    check(
        &["v_cmp_lt_i64 vcc_lo, v[0:1], v[2:3]"],
        &[
            (wide(0, 0x8000_0000, 0, 1), b(1)),
            (wide(0, 1, 0, 0x8000_0000), b(0)),
        ],
    );
    check(
        &["v_cmp_eq_u64 vcc_lo, v[0:1], v[2:3]"],
        &[
            (wide(1, 2, 1, 2), b(1)),
            (wide(1, 2, 1, 3), b(0)),
            (wide(1, 2, 0, 2), b(0)),
        ],
    );
    // class: the mask bits are sNaN, qNaN, -inf, -normal, -denormal, -0, +0, +denormal,
    // +normal, +inf
    let class = |x: u32, mask: u32, want: u32| {
        check(
            &["v_cmp_class_f32 vcc_lo, v0, v1"],
            &[(&[(V0, x), (V1, mask)][..], &[(VCC, want)][..])],
        );
    };
    class(f(1.0), 0x100, 1);
    class(f(1.0), 0x0ff, 0);
    class(f(-1.0), 0x008, 1);
    class(f(-0.0), 0x020, 1);
    class(f(0.0), 0x020, 0);
    class(f(0.0), 0x040, 1);
    class(f(INF), 0x200, 1);
    class(f(-INF), 0x004, 1);
    class(0x7fc0_0000, 0x003, 1);
    class(0x7fc0_0000, 0x001, 0);
    class(0x7fa0_0000, 0x001, 1);
    class(0x7fa0_0000, 0x002, 0);
    class(0x0000_0001, 0x080, 1);
    class(0x8000_0001, 0x010, 1);
    class(0x8000_0001, 0x080, 0);
    // v_cmpx writes EXEC
    check(
        &["v_cmpx_lt_f32 v0, v1"],
        &[
            (&[(V0, f(1.0)), (V1, f(2.0))], &[(EXEC, 1)]),
            (&[(V0, f(2.0)), (V1, f(1.0))], &[(EXEC, 0)]),
        ],
    );
}

#[test]
fn scalar_arithmetic_and_scc() {
    let ab = |a: u32, b: u32| -> Io { Box::leak(Box::new([(S0, a), (S1, b)])) };
    let r = |v: u32, scc: u32| -> Io { Box::leak(Box::new([(S2, v), (SCC, scc)])) };
    let m = 0xffff_ffffu32;
    check(
        &["s_add_u32 s2, s0, s1"],
        &[(ab(m, 1), r(0, 1)), (ab(1, 2), r(3, 0))],
    );
    check(
        &["s_sub_u32 s2, s0, s1"],
        &[(ab(1, 2), r(m, 1)), (ab(2, 1), r(1, 0))],
    );
    // signed overflow
    check(
        &["s_add_i32 s2, s0, s1"],
        &[
            (ab(0x7fff_ffff, 1), r(0x8000_0000, 1)),
            (ab(1, 2), r(3, 0)),
            (ab(m, m), r(m - 1, 0)),
            (ab(0x8000_0000, 0x8000_0000), r(0, 1)),
        ],
    );
    check(
        &["s_sub_i32 s2, s0, s1"],
        &[
            (ab(0x8000_0000, 1), r(0x7fff_ffff, 1)),
            (ab(0, 1), r(m, 0)),
            (ab(0x7fff_ffff, m), r(0x8000_0000, 1)),
        ],
    );
    // the carry in is SCC of an earlier compare: s6 == s7
    let cin = |a: u32, b: u32, c: bool| -> Io {
        Box::leak(Box::new([(S0, a), (S1, b), (S6, 1), (S7, u32::from(c))]))
    };
    let eq = "s_cmp_eq_u32 s6, s7";
    check(
        &[eq, "s_addc_u32 s2, s0, s1"],
        &[
            (cin(m, 0, true), r(0, 1)),
            (cin(1, 1, true), r(3, 0)),
            (cin(m, 0, false), r(m, 0)),
            (cin(m, m, true), r(m, 1)),
        ],
    );
    check(
        &[eq, "s_subb_u32 s2, s0, s1"],
        &[
            (cin(0, 0, true), r(m, 1)),
            (cin(5, 3, true), r(1, 0)),
            (cin(3, 3, true), r(m, 1)),
            (cin(3, 3, false), r(0, 0)),
        ],
    );
    // the selected operand sets SCC
    check(&["s_min_i32 s2, s0, s1"], &[(ab(m, 1), r(m, 1))]);
    check(&["s_min_u32 s2, s0, s1"], &[(ab(m, 1), r(1, 0))]);
    check(&["s_max_i32 s2, s0, s1"], &[(ab(m, 1), r(1, 0))]);
    check(&["s_max_u32 s2, s0, s1"], &[(ab(m, 1), r(m, 1))]);
    check(
        &["s_mul_i32 s2, s0, s1"],
        &[
            (ab(0x10000, 0x10000), &[(S2, 0)][..]),
            (ab(m, 3), &[(S2, m - 2)][..]),
        ],
    );
    check(
        &["s_mul_hi_u32 s2, s0, s1"],
        &[(ab(m, m), &[(S2, m - 1)][..])],
    );
    check(&["s_mul_hi_i32 s2, s0, s1"], &[(ab(m, m), &[(S2, 0)][..])]);
    check(
        &["s_lshl_b32 s2, s0, s1"],
        &[(ab(1, 33), r(2, 1)), (ab(0x8000_0000, 1), r(0, 0))],
    );
    check(
        &["s_lshr_b32 s2, s0, s1"],
        &[(ab(0x8000_0000, 31), r(1, 1))],
    );
    check(
        &["s_ashr_i32 s2, s0, s1"],
        &[(ab(0x8000_0000, 31), r(m, 1))],
    );
    let w = |lo: u32, hi: u32, n: u32| -> Io { Box::leak(Box::new([(S0, lo), (S1, hi), (S4, n)])) };
    let w2 = |lo: u32, hi: u32, scc: u32| -> Io {
        Box::leak(Box::new([(S2, lo), (S3, hi), (SCC, scc)]))
    };
    check(
        &["s_lshl_b64 s[2:3], s[0:1], s4"],
        &[
            (w(0x8000_0000, 0, 1), w2(0, 1, 1)),
            (w(1, 0, 64), w2(1, 0, 1)),
            (w(0, 0, 3), w2(0, 0, 0)),
        ],
    );
    check(
        &["s_lshr_b64 s[2:3], s[0:1], s4"],
        &[
            (w(0, 1, 1), w2(0x8000_0000, 0, 1)),
            (w(0, 1, 32), w2(1, 0, 1)),
        ],
    );
    check(
        &["s_ashr_i64 s[2:3], s[0:1], s4"],
        &[
            (w(0, 0x8000_0000, 63), w2(m, m, 1)),
            (w(0, 0x8000_0000, 32), w2(0x8000_0000, m, 1)),
        ],
    );
    check(
        &["s_bfm_b32 s2, s0, s1"],
        &[
            (ab(4, 8), &[(S2, 0xf00)][..]),
            (ab(0, 8), &[(S2, 0)][..]),
            (ab(32, 8), &[(S2, 0)][..]),
        ],
    );
    // offset in bits 4:0, width in bits 22:16 of the second operand
    check(
        &["s_bfe_u32 s2, s0, s1"],
        &[
            (ab(0xabcd_1234, 8 << 16 | 8), r(0x12, 1)),
            (ab(0xabcd_1234, 8), r(0, 0)),
            (ab(0xabcd_1234, 32 << 16), r(0xabcd_1234, 1)),
        ],
    );
    check(
        &["s_bfe_i32 s2, s0, s1"],
        &[
            (ab(0x80, 8 << 16), r(0xffff_ff80, 1)),
            (ab(0x7f, 8 << 16), r(0x7f, 1)),
        ],
    );
    check(
        &["s_absdiff_i32 s2, s0, s1"],
        &[
            (ab(3, 10), r(7, 1)),
            (ab(10, 3), r(7, 1)),
            (ab(5, 5), r(0, 0)),
        ],
    );
    check(
        &["s_lshl2_add_u32 s2, s0, s1"],
        &[(ab(1, 2), r(6, 0)), (ab(0x8000_0000, 0), r(0, 1))],
    );
    check(
        &["s_pack_ll_b32_b16 s2, s0, s1"],
        &[(ab(0x1234_abcd, 0x5678_ef01), &[(S2, 0xef01_abcd)][..])],
    );
    check(
        &["s_pack_hh_b32_b16 s2, s0, s1"],
        &[(ab(0x1234_abcd, 0x5678_ef01), &[(S2, 0x5678_1234)][..])],
    );
}

#[test]
fn scalar_bit_ops_and_compares() {
    let ab = |a: u32, b: u32| -> Io { Box::leak(Box::new([(S0, a), (S1, b)])) };
    let r = |v: u32, scc: u32| -> Io { Box::leak(Box::new([(S2, v), (SCC, scc)])) };
    let m = 0xffff_ffffu32;
    let nz = |v: u32| u32::from(v != 0);
    let bit = |asm: &str, g: fn(u32, u32) -> u32| {
        let vecs: Vec<(Io, Io)> = [(0xf0f0_f0f0, 0xff00_ff00), (1, 2), (m, m), (0, 5)]
            .iter()
            .map(|&(a, b)| (ab(a, b), r(g(a, b), nz(g(a, b)))))
            .collect();
        check(&[asm], &vecs);
    };
    bit("s_and_b32 s2, s0, s1", |a, b| a & b);
    bit("s_or_b32 s2, s0, s1", |a, b| a | b);
    bit("s_xor_b32 s2, s0, s1", |a, b| a ^ b);
    bit("s_andn2_b32 s2, s0, s1", |a, b| a & !b);
    bit("s_orn2_b32 s2, s0, s1", |a, b| a | !b);
    bit("s_nand_b32 s2, s0, s1", |a, b| !(a & b));
    bit("s_nor_b32 s2, s0, s1", |a, b| !(a | b));
    bit("s_xnor_b32 s2, s0, s1", |a, b| !(a ^ b));
    check(
        &["s_not_b32 s2, s0"],
        &[(ab(0, 0), r(m, 1)), (ab(m, 0), r(0, 0))],
    );
    check(&["s_mov_b32 s2, s0"], &[(ab(7, 0), &[(S2, 7)][..])]);
    check(
        &["s_brev_b32 s2, s0"],
        &[(ab(1, 0), &[(S2, 0x8000_0000)][..])],
    );
    check(
        &["s_bcnt0_i32_b32 s2, s0"],
        &[(ab(0xffff_0000, 0), r(16, 1)), (ab(m, 0), r(0, 0))],
    );
    check(
        &["s_bcnt1_i32_b32 s2, s0"],
        &[(ab(0xffff_0000, 0), r(16, 1)), (ab(0, 0), r(0, 0))],
    );
    check(
        &["s_ff1_i32_b32 s2, s0"],
        &[(ab(8, 0), &[(S2, 3)][..]), (ab(0, 0), &[(S2, m)][..])],
    );
    check(
        &["s_ff0_i32_b32 s2, s0"],
        &[(ab(0xf, 0), &[(S2, 4)][..]), (ab(m, 0), &[(S2, m)][..])],
    );
    check(
        &["s_flbit_i32_b32 s2, s0"],
        &[
            (ab(1, 0), &[(S2, 31)][..]),
            (ab(0, 0), &[(S2, m)][..]),
            (ab(0x8000_0000, 0), &[(S2, 0)][..]),
        ],
    );
    check(
        &["s_flbit_i32 s2, s0"],
        &[
            (ab(m, 0), &[(S2, m)][..]),
            (ab(0xffff_fff0, 0), &[(S2, 28)][..]),
            (ab(1, 0), &[(S2, 31)][..]),
        ],
    );
    check(
        &["s_sext_i32_i8 s2, s0"],
        &[(ab(0x80, 0), &[(S2, 0xffff_ff80)][..])],
    );
    check(
        &["s_sext_i32_i16 s2, s0"],
        &[(ab(0x8000, 0), &[(S2, 0xffff_8000)][..])],
    );
    check(
        &["s_abs_i32 s2, s0"],
        &[
            (ab(-5i32 as u32, 0), r(5, 1)),
            (ab(0, 0), r(0, 0)),
            (ab(0x8000_0000, 0), r(0x8000_0000, 1)),
        ],
    );
    // compares: SCC only
    let c = |asm: &str, want: [(u32, u32, u32); 3]| {
        let vecs: Vec<(Io, Io)> = want
            .iter()
            .map(|&(a, b, s)| {
                (
                    ab(a, b),
                    &*Box::leak(Box::new([(SCC, s)]) as Box<[(Reg, u32); 1]>) as Io,
                )
            })
            .collect();
        check(&[asm], &vecs);
    };
    c("s_cmp_eq_u32 s0, s1", [(1, 1, 1), (1, 2, 0), (m, m, 1)]);
    c("s_cmp_lg_u32 s0, s1", [(1, 1, 0), (1, 2, 1), (m, 0, 1)]);
    c("s_cmp_gt_i32 s0, s1", [(m, 1, 0), (2, 1, 1), (1, 1, 0)]);
    c("s_cmp_lt_u32 s0, s1", [(1, m, 1), (m, 1, 0), (1, 1, 0)]);
    c("s_cmp_ge_i32 s0, s1", [(m, 1, 0), (1, 1, 1), (2, 1, 1)]);
    c("s_cmp_le_u32 s0, s1", [(m, 1, 0), (1, 1, 1), (0, 1, 1)]);
    c(
        "s_bitcmp1_b32 s0, s1",
        [(4, 2, 1), (4, 1, 0), (0x8000_0000, 31, 1)],
    );
    check(
        &["s_cmp_eq_u64 s[0:1], s[2:3]"],
        &[
            (&[(S0, 1), (S1, 2), (S2, 1), (S3, 2)], &[(SCC, 1)][..]),
            (&[(S0, 1), (S1, 2), (S2, 1), (S3, 3)], &[(SCC, 0)][..]),
        ],
    );
    check(
        &["s_cmpk_lt_i32 s0, 0xffff"],
        &[
            (&[(S0, -5i32 as u32)], &[(SCC, 1)][..]),
            (&[(S0, 0)], &[(SCC, 0)][..]),
        ],
    );
    check(
        &["s_cmpk_eq_u32 s0, 0xffff"],
        &[
            (&[(S0, 0xffff)], &[(SCC, 1)][..]),
            (&[(S0, m)], &[(SCC, 0)][..]),
        ],
    );
    // SCC selects
    let sel = |a: u32, b: u32, c: bool| -> Io {
        Box::leak(Box::new([
            (S0, a),
            (S1, b),
            (S2, 9),
            (S6, 1),
            (S7, u32::from(c)),
        ]))
    };
    check(
        &["s_cmp_eq_u32 s6, s7", "s_cselect_b32 s2, s0, s1"],
        &[
            (sel(10, 20, true), &[(S2, 10)][..]),
            (sel(10, 20, false), &[(S2, 20)][..]),
        ],
    );
    check(
        &["s_cmp_eq_u32 s6, s7", "s_cmov_b32 s2, s0"],
        &[
            (sel(10, 20, true), &[(S2, 10)][..]),
            (sel(10, 20, false), &[(S2, 9)][..]),
        ],
    );
    // the 16-bit immediates
    // the constant folds away: only its use is left
    check(
        &["s_movk_i32 s2, 0xfffe", "s_add_u32 s3, s2, s0"],
        &[(&[(S0, 5)], &[(S3, 3)][..])],
    );
    check(
        &["s_addk_i32 s2, 0x7fff"],
        &[
            (&[(S2, 1)], &[(S2, 0x8000), (SCC, 0)][..]),
            (&[(S2, 0x7fff_ffff)], &[(S2, 0x8000_7ffe), (SCC, 1)][..]),
        ],
    );
    check(
        &["s_mulk_i32 s2, 0xfffd"],
        &[(&[(S2, 5)], &[(S2, -15i32 as u32)][..])],
    );
}

#[test]
fn sdwa_selects_and_destination_modes() {
    let o = |v: u32| -> Io { Box::leak(Box::new([(V3, v)])) };
    let ins =
        |a: u32, b: u32, old: u32| -> Io { Box::leak(Box::new([(V0, a), (V1, b), (V3, old)])) };
    // word 1 of v0 plus byte 2 of v1, into byte 1 of v3 (the rest of v3 kept)
    check(
        &["v_add_nc_u32_sdwa v3, v0, v1 dst_sel:BYTE_1 dst_unused:UNUSED_PRESERVE src0_sel:WORD_1 src1_sel:BYTE_2"],
        &[(ins(0x0003_0000, 0x0005_0000, 0xaabb_ccdd), o(0xaabb_08dd))],
    );
    check(
        &["v_cvt_f32_u32_sdwa v3, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1"],
        &[(ins(0x0000_1200, 0, 0), o(f(18.0)))],
    );
    check(
        &["v_add_nc_u32_sdwa v3, sext(v0), v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:DWORD"],
        &[(ins(0xff, 5, 0), o(4)), (ins(0x7f, 5, 0), o(0x84))],
    );
    check(
        &["v_add_nc_u32_sdwa v3, v0, v1 dst_sel:WORD_0 dst_unused:UNUSED_SEXT src0_sel:DWORD src1_sel:DWORD"],
        &[(ins(0x7fff, 1, 0x1234_5678), o(0xffff_8000)), (ins(1, 1, 0x1234_5678), o(2))],
    );
    check(
        &["v_add_nc_u32_sdwa v3, v0, v1 dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD"],
        &[(ins(0x7fff, 1, 0x1234_5678), o(0x8000))],
    );
    check(
        &["v_cmp_eq_u32_sdwa vcc_lo, v0, v1 src0_sel:BYTE_0 src1_sel:BYTE_1"],
        &[
            (ins(0x1234, 0x3400, 0), &[(VCC, 1)][..]),
            (ins(0x1234, 0x3500, 0), &[(VCC, 0)][..]),
        ],
    );
    check(
        &["v_add_f32_sdwa v3, |v0|, -v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD"],
        &[(ins(f(-2.0), f(-3.0), 0), o(f(5.0)))],
    );
}

#[test]
fn sixteen_bit_integer_ops() {
    let ab = |a: u32, b: u32| -> Io { Box::leak(Box::new([(V0, a), (V1, b)])) };
    let o = |v: u32| -> Io { Box::leak(Box::new([(V3, v)])) };
    check(
        &["v_lshrrev_b16 v3, v0, v1"],
        &[(ab(4, 0xabcd_1234), o(0x123))],
    );
    check(
        &["v_lshlrev_b16 v3, v0, v1"],
        &[(ab(4, 0xabcd_1234), o(0x2340))],
    );
    check(&["v_ashrrev_i16 v3, v0, v1"], &[(ab(4, 0x8000), o(0xf800))]);
    check(
        &["v_cmp_lt_i16 vcc_lo, v0, v1"],
        &[
            (ab(0x8000, 1), &[(VCC, 1)][..]),
            (ab(1, 0x8000), &[(VCC, 0)][..]),
        ],
    );
    check(
        &["v_cmp_eq_u16 vcc_lo, v0, v1"],
        &[
            (ab(0x1_0005, 5), &[(VCC, 1)][..]),
            (ab(6, 5), &[(VCC, 0)][..]),
        ],
    );
}

#[test]
fn bit_set_and_clear_read_the_destination() {
    let r = |a: u32, old: u32| -> Io { Box::leak(Box::new([(S0, a), (S2, old)])) };
    check(
        &["s_bitset0_b32 s2, s0"],
        &[
            (r(4, 0xffff_ffff), &[(S2, 0xffff_ffef)][..]),
            (r(36, 0xff), &[(S2, 0xef)][..]),
        ],
    );
    check(
        &["s_bitset1_b32 s2, s0"],
        &[(r(31, 1), &[(S2, 0x8000_0001)][..])],
    );
}

#[test]
fn hardware_register_writes() {
    // the f32 round / denormal bits of MODE are not modelled: refused. Other fields and
    // FLAT_SCRATCH (hidden state) are not ALU state.
    let ok = |asm: &str| {
        let fun = func(&[asm]);
        module_of(&fun).unwrap();
    };
    ok("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2), 3");
    ok("s_setreg_imm32_b32 hwreg(HW_REG_FLAT_SCR_LO), 0");
    let fun = func(&["s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 2), 3"]);
    let s = structure(&fun).unwrap();
    assert!(matches!(
        translate(&fun, &s),
        Err(SpirvError::Unsupported(Unsupported { chunk: 6, .. }))
    ));
}

#[test]
fn mask_ops_in_wave32_and_wave64() {
    let ab = |a: u32, b: u32| -> Io { Box::leak(Box::new([(V0, a), (V1, b)])) };
    let f1 = f(1.0);
    let f2 = f(2.0);
    // v_cmp then s_and_saveexec: s2 gets the old EXEC, EXEC the compare
    check(
        &[
            "v_cmp_lt_f32 vcc_lo, v0, v1",
            "s_and_saveexec_b32 s2, vcc_lo",
        ],
        &[
            (ab(f1, f2), &[(S2, 1), (EXEC, 1), (SCC, 1)][..]),
            (ab(f2, f1), &[(S2, 1), (EXEC, 0), (SCC, 0)][..]),
        ],
    );
    // a wave64 mask is two dwords holding the lane's bit twice
    check(
        &[
            "[w64] v_cmp_lt_f32 vcc, v0, v1",
            "[w64] s_and_saveexec_b64 s[2:3], vcc",
        ],
        &[
            (
                ab(f1, f2),
                &[
                    (VCC, 1),
                    (Reg::VccHi, 1),
                    (S2, 1),
                    (S3, 1),
                    (EXEC, 1),
                    (Reg::ExecHi, 1),
                ][..],
            ),
            (
                ab(f2, f1),
                &[
                    (VCC, 0),
                    (Reg::VccHi, 0),
                    (EXEC, 0),
                    (Reg::ExecHi, 0),
                    (SCC, 0),
                ][..],
            ),
        ],
    );
    // s_andn1_wrexec: exec = sdst = ~src & exec (ISA text); SCC = result != 0
    check(
        &[
            "v_cmp_lt_f32 vcc_lo, v0, v1",
            "s_andn1_wrexec_b32 s2, vcc_lo",
        ],
        &[
            (ab(f1, f2), &[(S2, 0), (EXEC, 0), (SCC, 0)][..]),
            (ab(f2, f1), &[(S2, 1), (EXEC, 1), (SCC, 1)][..]),
        ],
    );
    // s_andn2_wrexec: exec = sdst = src & ~exec
    check(
        &[
            "v_cmp_lt_f32 vcc_lo, v0, v1",
            "s_and_saveexec_b32 s3, vcc_lo",
            "s_andn2_wrexec_b32 s2, s3",
        ],
        &[
            (ab(f1, f2), &[(S2, 0), (EXEC, 0), (SCC, 0)][..]),
            (ab(f2, f1), &[(S2, 1), (EXEC, 1), (SCC, 1)][..]),
        ],
    );
    check(
        &[
            "[w64] v_cmp_lt_f32 vcc, v0, v1",
            "[w64] s_andn1_wrexec_b64 s[2:3], vcc",
        ],
        &[(
            ab(f2, f1),
            &[(S2, 1), (S3, 1), (EXEC, 1), (Reg::ExecHi, 1), (SCC, 1)][..],
        )],
    );
    // a scalar beside a mask: the lane's bit is bit 0 (the probe's lane), in every dword
    let bits = |s0: u32, s1: u32| -> Io { Box::leak(Box::new([(S0, s0), (S1, s1)])) };
    check(
        &["s_and_b32 exec_lo, exec_lo, s0"],
        &[
            (bits(0b101, 0), &[(EXEC, 1), (SCC, 1)][..]),
            (bits(0b110, 0), &[(EXEC, 0), (SCC, 0)][..]),
        ],
    );
    assert!(first_cross_lane(&["[w64] s_and_b64 exec, exec, s[0:1]"])
        .contains("incoherent wave64 mask pair"));
    let cmp = "[w64] v_cmp_lt_f32 vcc, v0, v1";
    check(
        &[cmp, "[w64] s_and_b64 s[2:3], exec, vcc"],
        &[
            (ab(f1, f2), &[(S2, 1), (S3, 1), (SCC, 1)][..]),
            (ab(f2, f1), &[(S2, 0), (S3, 0), (SCC, 0)][..]),
        ],
    );
    check(
        &[cmp, "[w64] s_andn2_b64 s[2:3], exec, vcc"],
        &[
            (ab(f1, f2), &[(S2, 0), (SCC, 0)][..]),
            (ab(f2, f1), &[(S2, 1), (SCC, 1)][..]),
        ],
    );
    check(
        &[cmp, "[w64] s_not_b64 s[2:3], vcc"],
        &[(ab(f1, f2), &[(S2, 0)][..]), (ab(f2, f1), &[(S2, 1)][..])],
    );
    check(
        &[cmp, "[w64] s_mov_b64 s[2:3], vcc"],
        &[(ab(f1, f2), &[(S2, 1), (S3, 1)][..])],
    );
    check(
        &[cmp, "[w64] v_cndmask_b32 v3, v0, v1, vcc"],
        &[(ab(f1, f2), &[(V3, f2)][..]), (ab(f2, f1), &[(V3, f2)][..])],
    );
    check(
        &[
            cmp,
            "[w64] s_cmp_eq_u32 s6, s7",
            "[w64] s_cselect_b64 s[2:3], vcc, exec",
        ],
        &[(
            &[(V0, f1), (V1, f2), (S6, 1), (S7, 1)],
            &[(S2, 1), (S3, 1)][..],
        )],
    );
    check(
        &["[w64] v_add_co_u32 v3, s[2:3], v0, v1"],
        &[
            (ab(m(), 1), &[(V3, 0), (S2, 1), (S3, 1)][..]),
            (ab(1, 1), &[(V3, 2), (S2, 0)][..]),
        ],
    );
    check(
        &[cmp, "[w64] v_add_co_ci_u32 v3, vcc, v0, v1, vcc"],
        &[(ab(f1, f2), &[(V3, f1.wrapping_add(f2).wrapping_add(1))][..])],
    );
    check(
        &["[w64] v_cmpx_lt_f32 v0, v1"],
        &[
            (ab(f1, f2), &[(EXEC, 1), (Reg::ExecHi, 1)][..]),
            (ab(f2, f1), &[(EXEC, 0)][..]),
        ],
    );
    // 64-bit scalar values that are data, not masks
    let w = |lo: u32, hi: u32| -> Io { Box::leak(Box::new([(S0, lo), (S1, hi)])) };
    check(
        &["[w64] s_brev_b64 s[2:3], s[0:1]"],
        &[(w(1, 0), &[(S2, 0), (S3, 0x8000_0000)][..])],
    );
    check(
        &["[w64] s_bcnt1_i32_b64 s2, s[0:1]"],
        &[
            (w(0xff, 0xf), &[(S2, 12), (SCC, 1)][..]),
            (w(0, 0), &[(S2, 0), (SCC, 0)][..]),
        ],
    );
    check(
        &["[w64] s_ff1_i32_b64 s2, s[0:1]"],
        &[
            (w(0, 8), &[(S2, 35)][..]),
            (w(4, 8), &[(S2, 2)][..]),
            (w(0, 0), &[(S2, m())][..]),
        ],
    );
    check(
        &["[w64] s_flbit_i32_b64 s2, s[0:1]"],
        &[
            (w(1, 0), &[(S2, 63)][..]),
            (w(0, 1), &[(S2, 31)][..]),
            (w(0, 0), &[(S2, m())][..]),
        ],
    );
}

fn m() -> u32 {
    u32::MAX
}

// ---------------------------------------------------------------------------------------
// Structured flow

// v_cmp_lt_f32 vcc, v0, v1 ; if (lane) v2 = 1.0 ; v3 = v2 + v2   (wave64)
const IF: [u32; 7] = [
    0x7c020300, 0xbe82246a, 0xbf880001, 0x7e0402f2, 0xbefe0402, 0x06060502, 0xbf810000,
];

// the same with an else that sets v2 = 0
const IF_ELSE: [u32; 11] = [
    0x7c020300, 0xbe82246a, 0x8982027e, 0xbf880001, 0x7e0402f2, 0xbe822702, 0xbf880001, 0x7e040280,
    0x88fe027e, 0x06060502, 0xbf810000,
];

const NESTED: [u32; 13] = [
    0x7c020300, 0xbe82246a, 0xbf880007, 0x7e0402f2, 0x7c080302, 0xbe84246a, 0xbf880001, 0x7e0602f4,
    0x88fe047e, 0x06040503, 0x88fe027e, 0x06060502, 0xbf810000,
];

// s0 = 0 ; LH: s0 += 1 ; if s0 == s8 goto LCONT ; if s0 == s9 goto LEXIT ; v0 += v1 ;
// LCONT: if s0 < 8 goto LH ; LEXIT: v1 = v0 ; s_endpgm
const LOOP: [u32; 11] = [
    0xbe800380, 0x80008100, 0xbf060800, 0xbf850003, 0xbf060900, 0xbf850003, 0x06000300, 0xbf0a8800,
    0xbf85fff8, 0x7e020300, 0xbf810000,
];

// an inner loop exit that leaves two levels
const BREAK2: [u32; 16] = [
    0xbf068009, 0xbf85000c, 0xbe800380, 0x80008100, 0xbe810380, 0x80018101, 0xbf060801, 0xbf850006,
    0x06000300, 0xbf0a8401, 0xbf85fffa, 0x10020301, 0xbf0a8400, 0xbf85fff5, 0x7e040300, 0xbf810000,
];

fn run_words(w: &[u32], ins: &[(Reg, u32)]) -> Out {
    let fun = words(w);
    let s = structure(&fun).unwrap();
    let p = translate(&fun, &s).unwrap_or_else(|e| panic!("{e}"));
    validate(&p.words);
    let out = interp(&fun, &s, ins).unwrap();
    on_gpu(&runner(&p), &p, &["flow"], ins, &out);
    out
}

// s_cmp_eq_u32 s8, 0 ; s_cbranch_scc1 LY ; LX: s9 += 1 ; if s9 < 5 goto LY ; s_endpgm ;
// LY: s10 += 1 ; if s10 < 5 goto LX ; s_endpgm: a loop entered at LX or LY (irreducible)
const TWO_ENTRIES: [u32; 10] = [
    0xbf068008, 0xbf850004, 0x80098109, 0xbf0a8509, 0xbf850001, 0xbf810000, 0x800a810a, 0xbf0a850a,
    0xbf85fff9, 0xbf810000,
];

#[test]
fn a_loop_with_two_entries_runs_from_either() {
    let (s9, s10) = (Reg::S(9), Reg::S(10));
    // s8 == 0 enters at LY: LY LX LY LX LY LX LY LX LY, leaving with s10 = 5
    let o = run_words(&TWO_ENTRIES, &[(Reg::S(8), 0), (s9, 0), (s10, 0)]);
    assert_eq!((get(&o, s9), get(&o, s10)), (4, 5));
    // s8 != 0 enters at LX, leaving from LX with s9 = 5
    let o = run_words(&TWO_ENTRIES, &[(Reg::S(8), 1), (s9, 0), (s10, 0)]);
    assert_eq!((get(&o, s9), get(&o, s10)), (5, 4));
    // a later start: s9 = 7 leaves at once from LX
    let o = run_words(&TWO_ENTRIES, &[(Reg::S(8), 1), (s9, 7), (s10, 0)]);
    assert_eq!((get(&o, s9), get(&o, s10)), (8, 0));
}

// s0 = 0 ; OH: s0 += 1 ; TWO_ENTRIES's loop, leaving to LOUT instead of the end ;
// LOUT: if s0 < 3 goto OH ; s_endpgm: the two-entry loop nested in a reducible one
const NESTED_TWO_ENTRIES: [u32; 14] = [
    0xbe800380, 0x80008100, 0xbf068008, 0xbf850004, 0x80098109, 0xbf0a8509, 0xbf850001, 0xbf820003,
    0x800a810a, 0xbf0a850a, 0xbf85fff9, 0xbf0a8300, 0xbf85fff4, 0xbf810000,
];

#[test]
fn a_two_entry_loop_inside_a_loop_runs() {
    let (s9, s10) = (Reg::S(9), Reg::S(10));
    // three outer trips; the inner loop keeps its counters: (4, 5), then (4, 6), (4, 7)
    let o = run_words(&NESTED_TWO_ENTRIES, &[(Reg::S(8), 0), (s9, 0), (s10, 0)]);
    assert_eq!((get(&o, S0), get(&o, s9), get(&o, s10)), (3, 4, 7));
    let o = run_words(&NESTED_TWO_ENTRIES, &[(Reg::S(8), 1), (s9, 0), (s10, 0)]);
    assert_eq!((get(&o, S0), get(&o, s9), get(&o, s10)), (3, 7, 4));
}

#[test]
fn if_patterns_translate_and_run() {
    let (f1, f2) = (f(1.0), f(2.0));
    // v0 < v1: v2 = 1.0, v3 = 2.0; else v2 keeps its entry value (0 here)
    let o = run_words(&IF, &[(V0, f1), (V1, f2), (V2, f(5.0))]);
    assert_eq!((get(&o, V2), get(&o, V3)), (f1, f2));
    let o = run_words(&IF, &[(V0, f2), (V1, f1), (V2, f(5.0))]);
    assert_eq!((get(&o, V2), get(&o, V3)), (f(5.0), f(10.0)));
    let o = run_words(&IF_ELSE, &[(V0, f1), (V1, f2), (V2, f(5.0))]);
    assert_eq!((get(&o, V2), get(&o, V3)), (f1, f2));
    let o = run_words(&IF_ELSE, &[(V0, f2), (V1, f1), (V2, f(5.0))]);
    assert_eq!((get(&o, V2), get(&o, V3)), (0, 0));
    let o = run_words(&NESTED, &[(V0, f1), (V1, f2)]);
    assert_eq!((get(&o, V2), get(&o, V3)), (f1, f2));
}

// v_cmp_lt_f32 ; s_and_saveexec ; s_cbranch_execz LJ ; s_add_u32 s9, s9, 1 ; LJ: restore EXEC ;
// s_add_u32 s10, s9, 1 ; v_mov_b32 v2, s10: a scalar defined in a region lanes skip (wave64)
const SPECULATED: [u32; 8] = [
    0x7c020300, 0xbe82246a, 0xbf880001, 0x80098109, 0x88fe027e, 0x800a8109, 0x7e04020a, 0xbf810000,
];

#[test]
fn speculated_scalar_region_runs_when_any_lane_enters() {
    let (f1, f2) = (f(1.0), f(2.0));
    let fun = words(&SPECULATED);
    let s = structure(&fun).unwrap();
    assert!(s
        .branches
        .iter()
        .flatten()
        .any(|b| matches!(b, BranchKind::Wave(_))));
    let p = translate(&fun, &s).unwrap();
    // the vote needs its capability
    assert!(p
        .words
        .windows(2)
        .any(|w| w[0] & 0xffff == 17 && w[1] == 62));
    // the lane enters: s9 + 1 is read after the join
    let o = run_words(&SPECULATED, &[(V0, f1), (V1, f2), (Reg::S(9), 10)]);
    assert_eq!(get(&o, V2), 12);
    // no lane enters: the old s9
    let o = run_words(&SPECULATED, &[(V0, f2), (V1, f1), (Reg::S(9), 10)]);
    assert_eq!(get(&o, V2), 11);
}

#[test]
fn loops_with_continue_break_and_deep_exit() {
    // s8 = 3: iteration 3 skips the add, so v0 gains 7 * v1 over the 8 iterations
    let ins = |s9: u32| [(V0, f(1.0)), (V1, f(2.0)), (Reg::S(8), 3), (Reg::S(9), s9)];
    let o = run_words(&LOOP, &ins(100));
    assert_eq!(get(&o, V1), f(1.0 + 7.0 * 2.0));
    // s9 = 5: leaves at iteration 5, after the adds of iterations 1, 2 and 4
    let o = run_words(&LOOP, &ins(5));
    assert_eq!(get(&o, V1), f(1.0 + 3.0 * 2.0));
    // the two-level exit translates and validates
    let fun = words(&BREAK2);
    module_of(&fun).unwrap();
}

// ---------------------------------------------------------------------------------------
// Chunk 7b: uniformity, spill slots, waterfall, console lane index (the wave evaluator)

/// Each console lane of a wave on its own, for the programs whose lanes meet nowhere (a
/// program with a subgroup operation runs in lock step: `lock`).
fn wave(f: &Func, s: &Structured, lanes: u32, ins: impl Fn(u32) -> Vec<(Reg, u32)>) -> Vec<Out> {
    (0..lanes)
        .map(|l| interp_lane(f, s, &ins(l), l).unwrap())
        .collect()
}

fn wave_ok(lines: &[&str]) -> (Func, Structured) {
    let fun = func(lines);
    let s = structure(&fun).unwrap_or_else(|e| panic!("{e}"));
    assert!(s.masks.cross_lane.is_empty(), "{:?}", s.masks.cross_lane);
    (fun, s)
}

/// The wave meanings the structurer gave the instructions of `lines`, in program order.
fn lane_uses(lines: &[&str]) -> Vec<LaneUse> {
    let fun = func(lines);
    let s = structure(&fun).unwrap_or_else(|e| panic!("{e}"));
    let mut at: Vec<_> = s.masks.lanes.iter().collect();
    at.sort_by_key(|(a, _)| **a);
    at.into_iter().map(|(_, u)| *u).collect()
}

fn first_cross_lane(lines: &[&str]) -> String {
    let fun = func(lines);
    let m = crate::shader::structure::type_masks(&fun);
    m.cross_lane
        .first()
        .map(|c| c.name.clone())
        .unwrap_or_default()
}

#[test]
fn spill_slots_are_one_scalar_per_lane_used() {
    let lines = [
        "[w64] v_writelane_b32 v8, s0, 3",
        "[w64] v_writelane_b32 v8, s1, 40",
        "[w64] v_readlane_b32 s2, v8, 40",
        "[w64] v_readlane_b32 s3, v8, 3",
        "[w64] v_readlane_b32 s4, v8, 7",
    ];
    let (fun, s) = wave_ok(&lines);
    assert_eq!(s.masks.slots.iter().copied().collect::<Vec<_>>(), [8]);
    let p = translate(&fun, &s).unwrap();
    validate(&p.words);
    // a slot never written reads 0; every lane sees the same slots
    for o in wave(&fun, &s, 64, |l| vec![(S0, 100 + l), (S1, 200)]) {
        assert_eq!(get(&o, S2), 200);
        assert_eq!(get(&o, S3), o[&(S3, false)]);
        assert_eq!(get(&o, S4), 0);
    }
    let outs = wave(&fun, &s, 4, |l| vec![(S0, 100 + l), (S1, 200)]);
    assert_eq!(
        outs.iter().map(|o| get(o, S3)).collect::<Vec<_>>(),
        [100, 101, 102, 103]
    );
}

#[test]
fn a_vgpr_used_for_more_than_spills_is_not_a_slot() {
    // read as a vector, or at a lane that is not a constant: a per-lane register the constant
    // lane write sets for one console lane only
    for read in ["v_mov_b32 v3, v8", "v_readlane_b32 s4, v8, s5"] {
        let lines = ["[w64] v_writelane_b32 v8, s0, 3", &format!("[w64] {read}")];
        let lines: Vec<&str> = lines.iter().map(|l| &**l).collect();
        let fun = func(&lines);
        let s = structure(&fun).unwrap_or_else(|e| panic!("{read}: {e}"));
        assert!(s.masks.slots.is_empty());
        assert!(s
            .masks
            .lanes
            .values()
            .any(|u| matches!(u, LaneUse::WriteLane { lane: 3 })));
    }
}

#[test]
fn the_console_lane_index_is_not_the_hosts() {
    let lines = [
        "[w64] v_mbcnt_lo_u32_b32 v9, -1, 5",
        "[w64] v_mbcnt_hi_u32_b32 v9, -1, v9",
    ];
    let (fun, s) = wave_ok(&lines);
    let p = translate(&fun, &s).unwrap();
    validate(&p.words);
    // lo = min(lane, 32) + x, hi adds max(lane, 32) - 32: together lane + x
    for (l, o) in wave(&fun, &s, 64, |_| vec![]).iter().enumerate() {
        assert_eq!(get(o, Reg::V(9)), l as u32 + 5, "lane {l}");
    }
    let (fun, s) = wave_ok(&["[w64] v_mbcnt_lo_u32_b32 v9, -1, 0"]);
    let v: Vec<u32> = wave(&fun, &s, 64, |_| vec![])
        .iter()
        .map(|o| get(o, Reg::V(9)))
        .collect();
    assert_eq!(v[31], 31);
    assert_eq!(v[32], 32);
    assert_eq!(v[63], 32);
    // A numeric mask word is local arithmetic too.
    assert_eq!(
        first_cross_lane(&["[w64] v_mbcnt_lo_u32_b32 v9, s0, 0"]),
        ""
    );
}

#[test]
fn a_probe_has_no_lane_index_in_a_vertex_or_pixel_program() {
    // the ALU table asks the stage for the lane: none gives the unsupported error by name
    let fun = func(&["[w64] v_mbcnt_lo_u32_b32 v9, -1, 0"]);
    let i = &fun.blocks[0].insts[0];
    let ctx = Ctx {
        inst: i,
        srcs: vec![vec![Opd::V(u32::MAX)], vec![Opd::V(0)]],
        imps: vec![],
        dst_mask: vec![false],
        active: None,
        lane: None,
        wave: Wave::None,
    };
    match exec(&mut Cpu::default(), &ctx) {
        Err(Unsupported { chunk: 7, op }) => assert!(op.contains("lane index"), "{op}"),
        r => panic!("{:?}", r.map(|_| ())),
    }
}

#[test]
fn a_uniform_mask_copied_to_a_vgpr_keeps_all_its_bits() {
    let lines = [
        "s_cmp_gt_u32 s0, s1",
        "s_cselect_b32 s2, -1, 0",
        "v_mov_b32 v1, s2",
    ];
    let (fun, st) = wave_ok(&lines);
    assert_eq!(lane_uses(&lines), [LaneUse::MaskDword]);
    assert!(crate::shader::structure::wave_dependence(&fun, &st).is_none());
    module_of(&fun).unwrap();
    for (a, b, expected) in [(9, 8, u32::MAX), (8, 9, 0)] {
        for host in [4, 8, 32] {
            for out in lock(&fun, &st, 32, host, |_| {
                vec![(Reg::S(0), a), (Reg::S(1), b)]
            }) {
                assert_eq!(get(&out, Reg::V(1)), expected);
            }
        }
    }
}

/// `s_cselect_b32 s, -1, 0` on a scalar compare is one word, 0 or all ones, in every lane:
/// the program reads it whole (`s_cmp_eq_u32 s, -1`, or `s_and_b32 s, counter, s` into a
/// vector add), which a one-bit lane mask could not give.
#[test]
fn a_uniform_all_ones_word_read_as_a_number_keeps_every_bit() {
    let lines = [
        "s_cmp_gt_u32 s0, s1",
        "s_cselect_b32 s2, -1, 0",
        "s_cmp_eq_u32 s2, -1",
        "s_cselect_b32 s3, 5, 7",
        "v_mov_b32 v1, s3",
    ];
    assert_eq!(first_cross_lane(&lines), "");
    let (fun, st) = wave_ok(&lines);
    module_of(&fun).unwrap();
    for (a, b, expected) in [(9, 8, 5), (8, 9, 7)] {
        for host in [4, 8, 32] {
            for out in lock(&fun, &st, 32, host, |_| {
                vec![(Reg::S(0), a), (Reg::S(1), b)]
            }) {
                assert_eq!(get(&out, Reg::V(1)), expected);
            }
        }
    }
    let lines = [
        "s_cmp_gt_u32 s0, s1",
        "s_cselect_b32 s2, -1, 0",
        "s_and_b32 s3, s4, s2",
        "v_add_nc_u32 v1, s3, v0",
    ];
    assert_eq!(first_cross_lane(&lines), "");
    let (fun, st) = wave_ok(&lines);
    module_of(&fun).unwrap();
    for (a, b, counter) in [(9, 8, 0xfffffff8), (8, 9, 0xfffffff8), (9, 8, 3)] {
        for host in [4, 8, 32] {
            let outs = lock(&fun, &st, 32, host, |l| {
                vec![
                    (Reg::S(0), a),
                    (Reg::S(1), b),
                    (Reg::S(4), counter),
                    (V0, l),
                ]
            });
            for (lane, out) in outs.iter().enumerate() {
                let kept = if a > b { counter } else { 0 };
                assert_eq!(get(out, Reg::V(1)), kept.wrapping_add(lane as u32));
            }
        }
    }
}

/// The same word as a value of `v_cndmask`, the other value picked where the lane's bit of a
/// second select is set: every lane reads the whole word, not its own bit.
#[test]
fn a_uniform_all_ones_word_selected_by_a_vector_keeps_every_bit() {
    let lines = [
        "s_cmp_gt_u32 s0, s1",
        "s_cselect_b32 s2, -1, 0",
        "s_cmp_eq_u32 s6, s7",
        "s_cselect_b32 s10, exec_lo, 0",
        "v_cndmask_b32_e64 v1, s2, 0, s10",
        "v_cndmask_b32_e64 v3, 0, s2, s10",
    ];
    assert_eq!(first_cross_lane(&lines), "");
    let (fun, st) = wave_ok(&lines);
    module_of(&fun).unwrap();
    for (a, b, word) in [(9, 8, u32::MAX), (8, 9, 0)] {
        for picked in [true, false] {
            for host in [4, 8, 32] {
                let s7 = if picked { 1 } else { 2 };
                for out in lock(&fun, &st, 32, host, |_| {
                    vec![
                        (Reg::S(0), a),
                        (Reg::S(1), b),
                        (Reg::S(6), 1),
                        (Reg::S(7), s7),
                    ]
                }) {
                    let (v1, v3) = if picked { (0, word) } else { (word, 0) };
                    assert_eq!(get(&out, Reg::V(1)), v1);
                    assert_eq!(get(&out, Reg::V(3)), v3);
                }
            }
        }
    }
}

#[test]
fn a_lane_mask_move_reassembles_the_word_instead_of_expanding_one_bit() {
    let lines = ["v_cmp_lt_u32_e32 vcc_lo, 3, v0", "v_mov_b32 v1, vcc_lo"];
    let (fun, st) = wave_ok(&lines);
    module_of(&fun).unwrap();
    for out in lock(&fun, &st, 32, 32, |l| vec![(V0, l)]) {
        assert_eq!(get(&out, Reg::V(1)), 0xfffffff0);
    }
    let lines = [
        "s_cmp_gt_u32 s0, s1",
        "s_cselect_b32 s2, -1, 0",
        "s_and_b32 s2, exec_lo, s2",
        "v_mov_b32 v1, s2",
    ];
    let (fun, st) = wave_ok(&lines);
    module_of(&fun).unwrap();
    for out in lock(&fun, &st, 32, 32, |_| vec![(S0, 9), (S1, 8)]) {
        assert_eq!(get(&out, Reg::V(1)), u32::MAX);
    }
    // Partial scalar constants need bit extraction the mask ALU does not yet prove.
    assert_eq!(
        first_cross_lane(&[
            "s_cmp_gt_u32 s0, s1",
            "s_cselect_b32 s2, -1, 0",
            "s_and_b32 s3, s2, 0xffff",
            "v_cndmask_b32 v0, v1, v2, s3",
            "v_mov_b32 v1, s3"
        ]),
        "v_mov_b32 (mask dword provenance is not proved)"
    );
}

#[test]
fn a_lane_mask_as_data_of_a_bitwise_operation_is_the_ballot_word() {
    // the bit of the lane named by a per-lane index, as the console's `1 << k & mask`
    let lines = [
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "v_and_b32 v2, vcc_lo, v1",
        "v_or_b32 v3, vcc_lo, v1",
        "v_xor_b32 v4, vcc_lo, v1",
    ];
    let (fun, st) = wave_ok(&lines);
    module_of(&fun).unwrap();
    for host in [32, 64] {
        for (l, out) in lock(&fun, &st, 32, host, |l| {
            vec![(V0, l), (V1, 0x1234_5678 ^ l)]
        })
        .iter()
        .enumerate()
        {
            let v1 = 0x1234_5678 ^ l as u32;
            assert_eq!(get(out, Reg::V(2)), 0xffff_fff0 & v1);
            assert_eq!(get(out, Reg::V(3)), 0xffff_fff0 | v1);
            assert_eq!(get(out, Reg::V(4)), 0xffff_fff0 ^ v1);
        }
    }
}

#[test]
fn lane_masks_as_data_under_lane_wise_flow_and_a_gather_of_lanes() {
    // the shape of a waterfall over the lanes a mask names: words bounded by EXEC read as data
    // of bitwise operations, and a per-lane gather of another lane's value
    let lines = [
        "s_mov_b32 s25, exec_lo",
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_and_saveexec_b32 s20, vcc_lo",
        "s_cbranch_execz 8",
        "s_and_b32 s16, s25, exec_lo",
        "v_and_b32 v2, s16, v1",
        "ds_bpermute_b32 v3, v4, v1",
        "s_and_b32 s11, s25, s16",
        "s_or_b32 s2, s11, s16",
        "v_or3_b32 v5, s2, s11, v1",
        "s_mov_b32 exec_lo, s20",
    ];
    let (fun, st) = wave_ok(&lines);
    let uses: Vec<LaneUse> = {
        let mut at: Vec<_> = st.masks.lanes.iter().collect();
        at.sort_by_key(|(a, _)| **a);
        at.into_iter().map(|(_, u)| *u).collect()
    };
    assert!(uses.contains(&LaneUse::Gather), "{uses:?}");
    assert_eq!(
        uses.iter()
            .filter(|u| matches!(u, LaneUse::ExecMaskWord { half: 0 }))
            .count(),
        2,
        "{uses:?}"
    );
    validate(&translate(&fun, &st).unwrap().words);
}

#[test]
fn writelane_at_a_constant_lane_of_a_vector_read_at_another_lane() {
    // v8 is no spill slot: the lane that is read is a scalar's
    let lines = [
        "v_mov_b32 v8, v1",
        "v_writelane_b32 v8, s0, 3",
        "v_readlane_b32 s5, v8, s1",
        "v_mov_b32 v6, s5",
    ];
    let (fun, st) = wave_ok(&lines);
    module_of(&fun).unwrap();
    for host in [32, 64] {
        for (l, out) in lock(&fun, &st, 32, host, |l| {
            vec![(S0, 77), (S1, 3), (V0, l), (V1, 100 + l)]
        })
        .iter()
        .enumerate()
        {
            assert_eq!(
                get(out, Reg::V(8)),
                if l == 3 { 77 } else { 100 + l as u32 }
            );
            assert_eq!(get(out, Reg::V(6)), 77);
        }
    }
}

#[test]
fn readfirstlane_and_readlane_of_a_uniform_value_are_copies() {
    let lines = [
        "[w64] v_mov_b32 v9, s0",
        "[w64] v_readfirstlane_b32 s5, v9",
        "[w64] v_readlane_b32 s6, v9, 5",
    ];
    let (fun, s) = wave_ok(&lines);
    for o in wave(&fun, &s, 64, |l| vec![(S0, 77), (V0, l)]) {
        assert_eq!((get(&o, Reg::S(5)), get(&o, S6)), (77, 77));
    }
    // a per-lane value (the thread id) is the first lane's
    assert_eq!(
        lane_uses(&["[w64] v_readfirstlane_b32 s5, v0"]),
        [LaneUse::FirstLane]
    );
    // and a constant lane, that lane's
    assert_eq!(
        lane_uses(&["[w64] v_readlane_b32 s5, v0, 5"]),
        [LaneUse::ReadLane { lane: 5 }]
    );
}

#[test]
fn a_readlane_at_a_scalar_lane_takes_that_lane() {
    // a loop counter walking per-lane data: the lane is the scalar's low five bits (wave32)
    let lines = ["v_readlane_b32 s8, v0, s0", "v_mov_b32_e32 v5, s8"];
    assert_eq!(lane_uses(&lines), [LaneUse::ReadLaneDyn]);
    let (fun, s) = wave_ok(&lines);
    module_of(&fun).unwrap();
    for pick in [0u32, 5, 31, 37, 0xffff_ffe3] {
        let out = lock(&fun, &s, 64, 32, |l| vec![(Reg::V(0), 100 + l), (S0, pick)]);
        for (n, o) in out.iter().enumerate() {
            let want = 100 + (n as u32 / 32 * 32 + pick % 32);
            assert_eq!(get(o, Reg::V(5)), want, "pick {pick} lane {n}");
        }
    }
    let e = narrow(&fun, 16).unwrap();
    assert!(e.contains("read of another lane"), "{e}");
}

#[test]
fn a_constant_lane_read_takes_that_lane_whatever_its_exec_bit() {
    let lines = [
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_and_saveexec_b32 s3, vcc_lo",
        "v_readlane_b32 s8, v0, 31",
        "v_mov_b32_e32 v5, s8",
    ];
    assert_eq!(lane_uses(&lines), [LaneUse::ReadLane { lane: 31 }]);
    let (fun, s) = wave_ok(&lines);
    module_of(&fun).unwrap();
    // lane 31 (of each wave) is inactive: v0 is 2 there
    let v0 = |l: u32| if l % 32 == 31 { 2 + l / 32 } else { 100 + l };
    let out = lock(&fun, &s, 64, 32, |l| vec![(Reg::V(0), v0(l))]);
    for (n, o) in out.iter().enumerate() {
        let n = n as u32;
        let want = if v0(n) > 3 { v0(n / 32 * 32 + 31) } else { 0 };
        assert_eq!(get(o, Reg::V(5)), want, "lane {n}");
    }
    let e = narrow(&fun, 16).unwrap();
    assert!(e.contains("read of another lane"), "{e}");
}

#[test]
fn a_readfirstlane_of_a_per_lane_value_is_the_first_lane_of_the_subgroup() {
    let lines = ["[w64] v_readfirstlane_b32 s5, v0", "[w64] v_mov_b32 v3, s5"];
    let (fun, s) = wave_ok(&lines);
    let p = translate(&fun, &s).unwrap();
    validate(&p.words);
    // 64 console lanes on subgroups of 64 and of 16: each group reads its own first lane
    for host in [64, 16] {
        let out = lock(&fun, &s, 64, host, |l| vec![(V0, 500 + l)]);
        for (n, o) in out.iter().enumerate() {
            assert_eq!(get(o, Reg::S(5)), 500 + (n / host * host) as u32);
        }
    }
    // a narrower subgroup is not the console's first lane
    let wave64 = func(&lines);
    assert!(narrow(&wave64, 16).unwrap().contains("first active lane"));
    assert_eq!(narrow(&wave64, 64), None);
    assert_eq!(narrow(&func(&["v_readfirstlane_b32 s5, v0"]), 32), None);
    assert!(narrow(&func(&["v_readfirstlane_b32 s5, v0"]), 64).is_some());
    // under a narrowed EXEC the first lane that runs, not the first of the subgroup
    let lines = [
        "[w64] v_cmp_lt_u32 vcc, 3, v0",
        "[w64] s_and_saveexec_b64 s[2:3], vcc",
        "[w64] v_readfirstlane_b32 s5, v0",
        "[w64] s_mov_b64 exec, s[2:3]",
    ];
    let fun = func(&lines);
    let s = structure(&fun).unwrap();
    validate(&translate(&fun, &s).unwrap().words);
    assert_eq!(s.guards[0][2], Guard::Active);
    // With EXEC narrowed to lanes > 3, the first source is lane 4's value.
    for o in lock(&fun, &s, 64, 64, |l| vec![(V0, l)]) {
        assert_eq!(get(&o, Reg::S(5)), 4);
    }
    // Every lane fails the compare: EXEC=0 returns lane zero's source (2).
    for o in lock(&fun, &s, 64, 64, |l| vec![(V0, 2 - l % 3)]) {
        assert_eq!(get(&o, Reg::S(5)), 2);
    }
}

#[test]
fn a_restored_exec_narrows_what_its_saved_copy_narrowed() {
    // the lanes after `s_mov exec, s[10:11]` are the lanes saved from EXEC: a mask that was
    // uniform over the entry EXEC is uniform over them, so a branch on it does not split
    let lines = [
        "[w64] v_cmp_lt_u32 vcc, 3, v0",
        "[w64] s_and_saveexec_b64 s[2:3], vcc",
        "[w64] s_mov_b64 s[10:11], exec",
        "[w64] s_mov_b64 exec, s[10:11]",
    ];
    let fun = func(&lines);
    let m = crate::shader::structure::type_masks(&fun);
    let restored = fun.blocks[0]
        .insts
        .iter()
        .find(|i| i.instr.name() == "s_mov_b64" && i.dsts.iter().any(|(r, _)| *r == Reg::ExecLo))
        .map(|i| i.dsts.iter().find(|(r, _)| *r == Reg::ExecLo).unwrap().1)
        .unwrap();
    assert!(m.within.contains_key(&restored));
}

#[test]
fn crossed_partial_and_mixed_exec_restores_do_not_prove_uniformity() {
    let prefix = [
        "[w64] v_cmp_lt_u32 vcc, 3, v0",
        "[w64] s_and_saveexec_b64 s[2:3], vcc",
        "[w64] s_mov_b64 s[10:11], exec",
    ];
    for tail in [
        vec![
            "[w64] s_mov_b32 s10, exec_hi",
            "[w64] s_mov_b32 s11, exec_lo",
            "[w64] s_mov_b64 exec, s[10:11]",
        ],
        vec!["[w64] s_mov_b32 exec_lo, s10"],
        vec![
            "[w64] s_mov_b64 exec, s[2:3]",
            "[w64] s_mov_b32 s11, exec_hi",
            "[w64] s_mov_b64 exec, s[10:11]",
        ],
    ] {
        let lines: Vec<_> = prefix.iter().copied().chain(tail).collect();
        let fun = func(&lines);
        let m = crate::shader::structure::type_masks(&fun);
        let last = fun.blocks[0].insts.last().unwrap();
        let exec = last.dsts.iter().find(|(r, _)| *r == Reg::ExecLo).unwrap().1;
        assert!(!m.within.contains_key(&exec), "{lines:?}");
        let mut uses = prefix.to_vec();
        uses.push("[w64] v_mov_b32 v1, s0");
        uses.extend_from_slice(&lines[prefix.len()..]);
        uses.push("[w64] v_readfirstlane_b32 s5, v1");
        let f = func(&uses);
        let masks = crate::shader::structure::type_masks(&f);
        let read = f.blocks[0].insts.last().unwrap();
        assert_eq!(
            masks.lanes.get(&read.instr.at),
            Some(&LaneUse::FirstLane),
            "{uses:?}"
        );
    }
}

#[test]
fn a_write_under_a_narrowed_exec_keeps_the_old_lanes_values() {
    // v1 holds a per-lane value on entry; the mov under `v_cmp` + `s_and_saveexec` changes only
    // some lanes, so after the restore v1 is not uniform
    let lines = [
        "[w64] v_cmp_lt_u32 vcc, v0, v1",
        "[w64] s_and_saveexec_b64 s[2:3], vcc",
        "[w64] v_mov_b32 v1, s0",
        "[w64] s_mov_b64 exec, s[2:3]",
        "[w64] v_readfirstlane_b32 s5, v1",
    ];
    assert_eq!(lane_uses(&lines).last(), Some(&LaneUse::FirstLane));
    // under the entry EXEC every lane takes the new value
    let (fun, s) = wave_ok(&["[w64] v_mov_b32 v1, s0", "[w64] v_readfirstlane_b32 s5, v1"]);
    for o in wave(&fun, &s, 8, |l| vec![(S0, 9), (V1, l)]) {
        assert_eq!(get(&o, Reg::S(5)), 9);
    }
}

#[test]
fn a_constant_exec_runs_the_lanes_it_names() {
    // EXEC = lane 0 alone (the IR folds the constant into the reads of EXEC)
    let lines = ["s_mov_b32 exec_lo, 1", "v_mov_b32_e32 v5, s8"];
    let (fun, s) = wave_ok(&lines);
    module_of(&fun).unwrap();
    let out = lock(&fun, &s, 32, 32, |_| vec![(Reg::S(8), 7)]);
    let got: Vec<u32> = out.iter().map(|o| get(o, Reg::V(5))).collect();
    assert_eq!(got[0], 7);
    assert!(got[1..].iter().all(|&x| x == 0), "{got:?}");
}

#[test]
fn a_waterfall_readfirstlane_takes_the_lanes_own_value() {
    let lines = [
        "[w64] v_readfirstlane_b32 s5, v2",
        "[w64] v_cmp_eq_u32 vcc, s5, v2",
    ];
    let (fun, s) = wave_ok(&lines);
    assert!(s
        .masks
        .lanes
        .values()
        .any(|u| *u == crate::shader::structure::LaneUse::Waterfall));
    let p = translate(&fun, &s).unwrap();
    validate(&p.words);
    // every lane's compare is true, so the loop body runs once per lane with its own index
    for (l, o) in wave(&fun, &s, 64, |l| vec![(V2, 1000 + l / 3)])
        .iter()
        .enumerate()
    {
        assert_eq!(get(o, Reg::S(5)), 1000 + l as u32 / 3);
        assert_eq!(get(o, VCC), 1);
    }
    // the same readfirstlane without the compare is a lane exchange
    assert_eq!(
        lane_uses(&["[w64] v_readfirstlane_b32 s5, v2"]),
        [LaneUse::FirstLane]
    );
}

/// A loop whose lanes leave at different iterations (`s18:19` loses the lanes that finished),
/// with `body` inside it and `after` once every lane is out.
fn leaving_loop(body: &[&'static str], after: &[&'static str]) -> Vec<&'static str> {
    let mut lines = vec![
        "[w64] s_mov_b64 s[0:1], exec",
        "[w64] s_mov_b64 s[18:19], exec",
        "s_mov_b32 s4, 0",
        "[w64] s_and_b64 exec, s[0:1], s[18:19]",
    ];
    lines.extend_from_slice(body);
    lines.extend([
        "s_add_u32 s4, s4, 1",
        "[w64] v_cmp_lt_u32 vcc, v0, s4",
        "[w64] s_andn2_b64 s[18:19], s[18:19], vcc",
    ]);
    lines.push("s_cbranch_scc1 BACK");
    lines.push("[w64] s_mov_b64 exec, s[0:1]");
    lines.extend_from_slice(after);
    // the back edge: from the branch to the `s_and_b64` after the three set-up lines
    let at = lines
        .iter()
        .position(|l| *l == "s_cbranch_scc1 BACK")
        .unwrap();
    let back: &'static str =
        Box::leak(format!("s_cbranch_scc1 {}", -((at - 3) as i32) - 1).into_boxed_str());
    lines[at] = back;
    lines
}

#[test]
fn readfirstlane_of_a_value_the_loop_computes_from_scalars_is_a_copy() {
    // the lanes still in the loop are on the same iteration, and ran the definition together
    let inside = leaving_loop(
        &["v_mov_b32 v9, s4", "[w64] v_readfirstlane_b32 s5, v9"],
        &[],
    );
    assert_eq!(lane_uses(&inside), [LaneUse::Copy]);
    // a per-lane value is still the first lane's
    let per_lane = leaving_loop(&["[w64] v_readfirstlane_b32 s5, v0"], &[]);
    assert_eq!(lane_uses(&per_lane), [LaneUse::FirstLane]);
    // read after the loop, the lanes left with the values of different iterations
    let after = leaving_loop(&["v_mov_b32 v9, s4"], &["[w64] v_readfirstlane_b32 s5, v9"]);
    assert_eq!(lane_uses(&after), [LaneUse::FirstLane]);
    // so is a value of an earlier such loop read inside a later one
    let mut twice = leaving_loop(&["v_mov_b32 v9, s4"], &[]);
    twice.extend(leaving_loop(
        &[
            "v_add_nc_u32 v10, 1, v9",
            "[w64] v_readfirstlane_b32 s5, v10",
        ],
        &[],
    ));
    assert_eq!(lane_uses(&twice), [LaneUse::FirstLane]);
}

/// `leaving_loop` with a second way out: `s_cbranch_scc0` from the loop to an `s_endpgm` block
/// (two terminal blocks, so the branch has no join). `def` runs in the loop under `exec_def`,
/// `read` inside the loop or after it.
fn leaving_loop_with_exit(
    def: &[&'static str],
    inside: &[&'static str],
    after: &[&'static str],
) -> Vec<&'static str> {
    let mut lines = vec![
        "[w64] s_mov_b64 s[0:1], exec",
        "[w64] s_mov_b64 s[18:19], exec",
        "s_mov_b32 s4, 0",
        "[w64] s_and_b64 exec, s[0:1], s[18:19]",
    ];
    lines.extend_from_slice(def);
    lines.extend(["[w64] s_and_b64 exec, s[0:1], s[18:19]"]);
    lines.extend_from_slice(inside);
    lines.push("s_add_u32 s4, s4, 1");
    let early = lines.len();
    lines.push("s_cbranch_scc0 EARLY");
    lines.extend([
        "[w64] v_cmp_lt_u32 vcc, v0, s4",
        "[w64] s_andn2_b64 s[18:19], s[18:19], vcc",
    ]);
    let back = lines.len();
    lines.push("s_cbranch_scc1 BACK");
    lines.push("[w64] s_mov_b64 exec, s[0:1]");
    lines.extend_from_slice(after);
    lines.push("s_endpgm");
    let end = lines.len();
    lines.push("s_endpgm");
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    lines[early] = leak(format!("s_cbranch_scc0 {}", end - early - 1));
    lines[back] = leak(format!("s_cbranch_scc1 {}", 3 - back as i32 - 1));
    lines
}

#[test]
fn a_loop_with_an_endpgm_exit_is_not_read_as_uniform() {
    let def = ["[w64] s_mov_b64 exec, s[0:1]", "v_mov_b32 v9, s4"];
    // read in the loop: without a join the region is not proven, so the exchange stays
    let inside = leaving_loop_with_exit(&def, &["[w64] v_readfirstlane_b32 s5, v9"], &[]);
    assert_eq!(lane_uses(&inside), [LaneUse::FirstLane]);
    // read after the loop, under the exec the loop started with: the lanes left at
    // different iterations
    let after = leaving_loop_with_exit(&def, &[], &["[w64] v_readfirstlane_b32 s5, v9"]);
    assert_eq!(lane_uses(&after), [LaneUse::FirstLane]);
    // read after the loop under a mask narrower than the one the definition ran under
    let narrower = leaving_loop_with_exit(
        &def,
        &[],
        &[
            "[w64] s_and_b64 exec, s[0:1], s[18:19]",
            "[w64] v_readfirstlane_b32 s5, v9",
        ],
    );
    assert_eq!(lane_uses(&narrower), [LaneUse::FirstLane]);
    // same with a definition under the narrowed exec
    let narrowed = leaving_loop_with_exit(
        &["v_mov_b32 v9, s4"],
        &[],
        &["[w64] v_readfirstlane_b32 s5, v9"],
    );
    assert_eq!(lane_uses(&narrowed), [LaneUse::FirstLane]);
}

#[test]
fn a_value_of_an_inner_loop_read_in_the_outer_loop_is_per_lane() {
    // an inner loop with an `s_endpgm` exit inside an outer loop: no join for the inner branch
    let mut lines: Vec<&'static str> = vec![];
    let inner = leaving_loop_with_exit(&["v_mov_b32 v9, s4"], &[], &[]);
    // drop the inner trailing `s_endpgm` pair: the outer loop continues after the inner one
    let n = inner.len() - 2;
    let mut body: Vec<&'static str> = inner[..n].to_vec();
    body.push("[w64] v_readfirstlane_b32 s5, v9");
    body.push("s_add_u32 s4, s4, 1");
    let outer_at = body.len();
    body.push("s_cbranch_scc1 BACK");
    body.push("s_endpgm");
    let end = body.len();
    body.push("s_endpgm");
    // the early exit targets the last block; the outer back edge goes to line 0
    let early = body
        .iter()
        .position(|l| l.starts_with("s_cbranch_scc0"))
        .unwrap();
    body[early] = Box::leak(format!("s_cbranch_scc0 {}", end - early - 1).into_boxed_str());
    body[outer_at] =
        Box::leak(format!("s_cbranch_scc1 {}", -(outer_at as i32) - 1).into_boxed_str());
    lines.extend(body);
    assert_eq!(lane_uses(&lines), [LaneUse::FirstLane]);
}

#[test]
fn a_load_from_a_uniform_address_is_uniform_until_a_store() {
    let m = |lines: &[&str]| {
        lane_uses(lines)
            .iter()
            .filter(|u| **u == LaneUse::FirstLane)
            .count()
    };
    let load = [
        "[w64] v_mov_b32 v9, s1",
        "[w64] buffer_load_dword v10, v9, s[8:11], 0 offen",
        "[w64] v_readfirstlane_b32 s5, v10",
    ];
    assert_eq!(m(&load), 0);
    // a per-lane address
    assert_eq!(
        m(&[
            "[w64] buffer_load_dword v10, v2, s[8:11], 0 offen",
            "[w64] v_readfirstlane_b32 s5, v10",
        ]),
        1
    );
    // another lane may have stored to the address first
    assert_eq!(
        m(&[
            "[w64] v_mov_b32 v9, s1",
            "[w64] buffer_store_dword v0, v9, s[8:11], 0 offen",
            "[w64] buffer_load_dword v10, v9, s[8:11], 0 offen",
            "[w64] v_readfirstlane_b32 s5, v10",
        ]),
        1
    );
}

#[test]
fn a_cndmask_on_a_per_lane_mask_is_not_uniform() {
    // vcc compares two per-lane values: the select is per lane
    let lanes = [
        "[w64] v_mov_b32 v9, s0",
        "[w64] v_cmp_lt_u32 vcc, v0, v1",
        "[w64] v_cndmask_b32 v10, v9, v1, vcc",
        "[w64] v_readfirstlane_b32 s5, v10",
    ];
    assert_eq!(lane_uses(&lanes), [LaneUse::FirstLane]);
}

#[test]
fn module_size_limit_aborts_before_later_unsupported_instructions() {
    let mut lines = vec!["v_add_f32 v3, v0, v1"; 1024];
    lines.push("s_load_dwordx4 s[0:3], s[4:5], 0x0");
    let f = func(&lines);
    let s = structure(&f).unwrap();
    assert!(matches!(translate(&f, &s), Err(SpirvError::Unsupported(_))));
    let limit = 256;
    let host = super::Host {
        max_module_words: limit,
        ..super::Host::default()
    };
    match super::emit::translate_on(&f, &s, host) {
        Err(SpirvError::TooLarge { words, limit: cap }) => {
            assert_eq!(cap, limit);
            assert!(words > cap && words < cap + 64, "{words}");
        }
        r => panic!("expected a size refusal before the load, got {r:?}"),
    }
}

#[test]
fn module_size_limit_accepts_the_exact_finished_size() {
    let f = func(&["v_add_f32 v3, v0, v1"]);
    let s = structure(&f).unwrap();
    let expected = translate(&f, &s).unwrap().words;
    let host = super::Host {
        max_module_words: expected.len(),
        ..super::Host::default()
    };
    assert_eq!(
        super::emit::translate_on(&f, &s, host).unwrap().words,
        expected
    );
    assert!(matches!(
        super::emit::translate_on(
            &f,
            &s,
            super::Host {
                max_module_words: expected.len() - 1,
                ..host
            }
        ),
        Err(SpirvError::TooLarge { .. })
    ));
}

#[test]
fn non_alu_instructions_are_unsupported_by_chunk() {
    let fun = func(&["s_load_dwordx4 s[0:3], s[4:5], 0x0"]);
    let s = structure(&fun).unwrap();
    match translate(&fun, &s) {
        Err(SpirvError::Unsupported(u)) => {
            assert_eq!((u.chunk, u.op.as_str()), (9, "s_load_dwordx4"))
        }
        r => panic!("{:?}", r.map(|p| p.words.len())),
    }
}

#[test]
fn module_layout_is_declared() {
    let fun = func(&["v_add_f32 v3, v0, v1"]);
    let s = structure(&fun).unwrap();
    let p = translate(&fun, &s).unwrap();
    assert_eq!(p.words[0], 0x0723_0203);
    assert_eq!(p.words[1], 0x0001_0500);
    assert!(p.inputs.contains(&V0) && p.inputs.contains(&V1) && p.inputs.contains(&EXEC));
    assert!(p.outputs.contains(&(V3, false)));
}

#[test]
fn f16_rounding_helpers_agree_with_hardware_values() {
    use super::alu::{f16_to_f32, f32_to_f16_rte};
    for h in 0..=0xffffu32 {
        let x = f16_to_f32(h);
        if f32::from_bits(x).is_nan() {
            assert!(f32::from_bits(f16_to_f32(f32_to_f16_rte(x))).is_nan());
        } else {
            assert_eq!(f32_to_f16_rte(x), h, "{h:#x}");
        }
    }
    // ties go to even
    assert_eq!(f32_to_f16_rte(f(1.0 + 1.0 / 2048.0)), 0x3c00);
    assert_eq!(f32_to_f16_rte(f(1.0 + 3.0 / 2048.0)), 0x3c02);
}

// ---------------------------------------------------------------------------------------
// Stage entry points (chunk 8): synthetic VS and PS blobs, never game bytes

pub(crate) mod stage {
    pub(crate) mod bary;
    mod cooperative;
    mod entered_barrier;
    mod exec_first;
    mod grad_samples;
    mod lds_subword;
    mod loop_exit;
    mod paired;
    mod pixel_wave32;
    mod pixel_wqm;
    mod typed_store;
    mod uniform_barrier;
    mod user_data;
    mod vm;
    mod vsharp;
    mod xlane64;
    use super::super::gpu::StageImage;
    use super::*;
    use crate::shader::container::tests::{container, dxil, sig};
    use crate::shader::container::XDAT_NATIVE;
    use crate::shader::gfx10;
    use crate::shader::io::{self, Link};
    use crate::shader::native::tests::{payload, xbch};
    use crate::shader::native::StageData;
    use crate::shader::resource::{SamplerDesc, Translated};
    use crate::shader::{parse, ParsedShader};
    use ash::vk;

    const VS_AT: usize = 0x300;
    const PS_AT: usize = 0x700;
    /// Where the record's stage data starts, and a free area of the payload for the code.
    const STAGE: usize = 0x54;
    const CODE_AT: usize = 0x1c00;

    fn put32(p: &mut [u8], at: usize, v: u32) {
        p[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    /// The 24 bytes before the entry point (`gfx10::ENTRY`), then the program.
    fn prog(lines: &[&str]) -> Vec<u8> {
        let mut c = vec![0; 24];
        c.extend(code(lines));
        c
    }

    /// A one-stage blob around `code`; `tweak` edits the payload (stage data at `e`).
    fn blob(
        vs: bool,
        code: &[u8],
        isg: Vec<u8>,
        osg: Vec<u8>,
        tweak: impl FnOnce(&mut [u8], usize),
    ) -> ParsedShader {
        parse(&blob_bytes(vs, code, isg, osg, tweak)).unwrap()
    }

    /// The bytes of [`blob`].
    fn blob_bytes(
        vs: bool,
        code: &[u8],
        isg: Vec<u8>,
        osg: Vec<u8>,
        tweak: impl FnOnce(&mut [u8], usize),
    ) -> Vec<u8> {
        let mut p = payload(vs, !vs);
        let at = if vs { VS_AT } else { PS_AT };
        p[CODE_AT..CODE_AT + code.len()].copy_from_slice(code);
        p[at..at + 8].copy_from_slice(&(CODE_AT as u64).to_le_bytes());
        p[at + 8..at + 16].copy_from_slice(&(code.len() as u64).to_le_bytes());
        tweak(&mut p, at + STAGE);
        let entries = [
            (0x12, vec![0; 16]),
            (XDAT_NATIVE, xbch(&p)),
            (0x07, vec![0; 28]),
        ];
        container(&[
            (b"SFI0", vec![0; 8]),
            (b"ISG1", isg),
            (b"OSG1", osg),
            (b"PSV0", vec![0; 20]),
            (b"DXIL", dxil(u16::from(vs), &entries)),
            (b"PRIV", vec![0; 12]),
        ])
    }

    // ---- Blobs for the backend's real draws (chunk 10a) ----

    /// A vertex program with no vertex input that pulls vertex `v0`'s position (a `float4`) from
    /// the buffer the root descriptor at parameter 0 (SGPRs s8, s9) names, as vs e5fcb71c pulls
    /// its vertices: a V# built from the user data, `buffer_load_dwordx4` at `16 * v0`.
    pub(crate) fn draw_vs_pulling_from_a_root_buffer() -> Vec<u8> {
        let lines = [
            "s_mov_b32 s0, s8",
            "s_or_b32 s1, s9, 0x10000",
            "s_mov_b32 s2, -1",
            "s_mov_b32 s3, 0x11014fac",
            "v_lshlrev_b32 v1, 4, v0",
            "buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen",
            "exp pos0, v4, v5, v6, v7 done",
        ];
        blob_bytes(
            true,
            &prog(&lines),
            sig(&[("POSITION", 0, 0, 1, 0xf)]),
            sigs(),
            |p, e| {
                p[0x221] = 0; // the root descriptor is root parameter 0
                put32(p, e + 0xc4, 0); // no vertex input
                put32(p, e + 0x188, 0); // no parameter output
            },
        )
    }

    /// As [`draw_vs_pulling_from_a_root_buffer`], with two parameter outputs: TEXCOORD0 is the
    /// position mapped to 0..1 (x, y, 0, 1) and COLOR0 is the constant (0, 0, 1, 1).
    pub(crate) fn draw_vs_pulling_with_outputs() -> Vec<u8> {
        let lines = [
            "s_mov_b32 s0, s8",
            "s_or_b32 s1, s9, 0x10000",
            "s_mov_b32 s2, -1",
            "s_mov_b32 s3, 0x11014fac",
            "v_lshlrev_b32 v1, 4, v0",
            "buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen",
            "v_mul_f32 v8, 0.5, v4",
            "v_mul_f32 v9, 0.5, v5",
            "v_add_f32 v8, 0.5, v8",
            "v_add_f32 v9, 0.5, v9",
            "v_mov_b32 v10, 1.0",
            "v_mov_b32 v11, 0",
            "exp pos0, v4, v5, v6, v7",
            "exp param0, v8, v9, v11, v10",
            "exp param1, v11, v11, v10, v10 done",
        ];
        blob_bytes(
            true,
            &prog(&lines),
            sig(&[("POSITION", 0, 0, 1, 0xf)]),
            sigs(),
            |p, e| {
                p[0x221] = 0; // the root descriptor is root parameter 0
                put32(p, e + 0xc4, 0); // no vertex input
                for (k, row) in [1u8, 2].into_iter().enumerate() {
                    p[e + 0xc8 + 6 * k..e + 0xc8 + 6 * k + 6]
                        .copy_from_slice(&[6, row, k as u8, 0, 0, 0]);
                }
                put32(p, e + 0x188, 2);
            },
        )
    }

    /// A pixel program that writes (TEXCOORD0.x, TEXCOORD0.y, flat COLOR0.z, 1) to target 0.
    pub(crate) fn draw_ps_reading_the_outputs() -> Vec<u8> {
        let lines = [
            "s_mov_b32 m0, s16", // the parameter offset: right after the four user SGPRs
            "v_interp_p1_f32 v2, v0, attr0.x",
            "v_interp_p2_f32 v2, v1, attr0.x",
            "v_interp_p1_f32 v3, v0, attr0.y",
            "v_interp_p2_f32 v3, v1, attr0.y",
            "v_interp_mov_f32 v4, p0, attr1.z",
            "v_mov_b32 v5, 1.0",
            "exp mrt0, v2, v3, v4, v5 done",
        ];
        blob_bytes(
            false,
            &prog(&lines),
            sigs(),
            sig(&[("SV_Target", 0, 64, 0, 0xf)]),
            |p, e| {
                put32(p, 0x210, 0); // root constants, as in the other draw programs
                put32(p, 0x214, 0);
                put32(p, 0x218, 4);
                p[0x220] = 12;
                p[0x221] = 1;
                let rows = [(1u8, 0u8, 0u8), (2, 1, 1)];
                for (k, (row, attr, flags)) in rows.into_iter().enumerate() {
                    p[e + 0x24 + 8 * k..e + 0x24 + 8 * k + 8]
                        .copy_from_slice(&[6, row, 0xf, attr, 0, 0, 1, flags]);
                }
                put32(p, e + 0x124, 2);
                put32(p, e + 0x134, 0x2);
                put32(p, e + 0x14c, u32::MAX); // no export patch
            },
        )
    }

    /// A vertex program with one input, `POSITION` as a `float4` in v4..v7, exported as is.
    pub(crate) fn draw_vs_with_a_position_input() -> Vec<u8> {
        let lines = [
            "s_swappc_b64 s[4:5], s[4:5]",
            "exp pos0, v4, v5, v6, v7 done",
        ];
        blob_bytes(
            true,
            &prog(&lines),
            sig(&[("POSITION", 0, 0, 1, 0xf)]),
            sigs(),
            |p, e| {
                p[e + 0x24..e + 0x29].copy_from_slice(&[1, 1, 0xf, 4, 3]);
                put32(p, e + 0xc4, 1);
                put32(p, e + 0x188, 0);
            },
        )
    }

    /// A pixel program with no inputs that writes root constants 0..3 (user SGPRs s12..s15, root
    /// parameter 1) to render target 0. (Both stages read the draw's one root block, so their user
    /// SGPRs must not overlap: the vertex programs above use s8 and s9.)
    pub(crate) fn draw_ps_writing_root_constants() -> Vec<u8> {
        let lines = [
            "v_mov_b32 v2, s12",
            "v_mov_b32 v3, s13",
            "v_mov_b32 v4, s14",
            "v_mov_b32 v5, s15",
            "exp mrt0, v2, v3, v4, v5 done",
        ];
        blob_bytes(
            false,
            &prog(&lines),
            sigs(),
            sig(&[("SV_Target", 0, 64, 0, 0xf)]),
            |p, e| {
                put32(p, 0x210, 0); // root constants
                put32(p, 0x214, 0); // from constant 0
                put32(p, 0x218, 4); // four user SGPRs
                p[0x220] = 12;
                p[0x221] = 1; // root parameter 1
                put32(p, e + 0x124, 0); // no inputs
                put32(p, e + 0x134, 0);
                put32(p, e + 0x14c, u32::MAX); // no export patch
            },
        )
    }

    /// The T# from a table in user SGPR 12 (+ 0x20) and the S# as four constants in s16..s19.
    const TABLE_12_TEX_CONST_SAMPLER: [&str; 6] = [
        "s_mov_b32 s13, 0",
        "s_load_dwordx8 s[0:7], s[12:13], 0x20",
        "s_movk_i32 s16, 0x400",
        "s_mov_b32 s17, 0xc00000",
        "s_mov_b32 s18, 0x18f00000",
        "s_mov_b32 s19, 0",
    ];

    /// As above, the S# loaded from the same table (+ 0x40).
    const TABLE_12_TEX_LOADED_SAMPLER: [&str; 3] = [
        "s_mov_b32 s13, 0",
        "s_load_dwordx8 s[0:7], s[12:13], 0x20",
        "s_load_dwordx4 s[16:19], s[12:13], 0x40",
    ];

    const SAMPLE_2D_S16: &str =
        "image_sample v[4:7], v[2:3], s[0:7], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D";

    fn draw_ps_sampling(pre: &[&'static str]) -> Vec<u8> {
        draw_ps_with(pre, SAMPLE_2D_S16)
    }

    fn draw_ps_with(pre: &[&'static str], sample: &'static str) -> Vec<u8> {
        draw_ps_rooted(pre, sample, 3)
    }

    /// A pixel program like [`draw_ps_with`] whose user SGPR 12 holds a layout row of
    /// `root_type`: 3 a descriptor table, 5 the resource heap itself.
    fn draw_ps_rooted(pre: &[&'static str], sample: &'static str, root_type: u32) -> Vec<u8> {
        rooted_blob(&ps_after(pre, &[sample]), root_type)
    }

    /// The pixel program `lines` with the layout row of [`draw_ps_rooted`].
    fn rooted_blob(lines: &[&'static str], root_type: u32) -> Vec<u8> {
        blob_bytes(
            false,
            &prog(lines),
            sigs(),
            sig(&[("SV_Target", 0, 64, 0, 0xf)]),
            |p, e| {
                put32(p, 0x210, root_type);
                put32(p, 0x218, 1);
                p[0x220] = 12; // in user SGPR 12 (the vertex programs above use s8 and s9)
                p[0x221] = 1; // root parameter 1
                put32(p, e + 0x124, 0);
                put32(p, e + 0x134, 0);
                put32(p, e + 0x14c, u32::MAX);
            },
        )
    }

    /// A pixel program that samples a texture at (1.0, 0.5): its T# is at table + 0x20 and its
    /// S# is a constant (trilinear, 4x anisotropic, wrap), as in ps c1d5a4b8. The table is
    /// root parameter 1, user SGPR 12.
    pub(crate) fn draw_ps_sampling_a_texture() -> Vec<u8> {
        draw_ps_sampling(&TABLE_12_TEX_CONST_SAMPLER)
    }

    /// As [`draw_ps_sampling_a_texture`] with the heap bound as the resource heap (layout row of
    /// type 5): the T# is at heap + 0x20. The program is the same, but it is one that can read
    /// any descriptor of the heap, so it reports the textures it samples.
    pub(crate) fn draw_ps_sampling_a_texture_of_the_heap() -> Vec<u8> {
        draw_ps_rooted(&TABLE_12_TEX_CONST_SAMPLER, SAMPLE_2D_S16, 5)
    }

    /// A pixel program sampling the T# at +0x20 of user SGPR 12's row (`root_type`), then
    /// `extra` lines and an export; `tail` replaces the export with raw words (the program's
    /// own `s_endpgm` is dropped for it).
    fn rooted_ps(extra: &[&'static str], tail: &[u32], root_type: u32) -> ParsedShader {
        let mut then = vec![SAMPLE_2D_S16];
        then.extend(extra);
        let lines = if tail.is_empty() {
            ps_after(&TABLE_12_TEX_CONST_SAMPLER, &then)
        } else {
            let mut l = TABLE_12_TEX_CONST_SAMPLER.to_vec();
            l.extend(VREGS);
            l.extend(then);
            l
        };
        let mut bytes = prog(&lines);
        if !tail.is_empty() {
            bytes.truncate(bytes.len() - 4);
            bytes.extend(tail.iter().flat_map(|w| w.to_le_bytes()));
        }
        blob(
            false,
            &bytes,
            sigs(),
            sig(&[("SV_Target", 0, 64, 0, 0xf)]),
            |p, e| {
                put32(p, 0x210, root_type);
                put32(p, 0x218, 1);
                p[0x220] = 12;
                p[0x221] = 1;
                put32(p, e + 0x124, 0);
                put32(p, e + 0x134, 0);
                put32(p, e + 0x14c, u32::MAX);
            },
        )
    }

    /// Whether the module has `OpExecutionMode ... EarlyFragmentTests`.
    fn has_early_tests(w: &[u32]) -> bool {
        insts(w).iter().any(|(op, o)| *op == 16 && o[1] == 9)
    }

    #[test]
    fn a_whole_heap_pixel_program_without_writes_tests_depth_early() {
        let w = translate(&rooted_ps(&[], &[], 5), None);
        // the marks are there: the early tests are what keeps them cheap
        assert!(count_op(&w, 229) > 0); // OpAtomicExchange
        assert!(has_early_tests(&w));
    }

    #[test]
    fn a_pixel_program_that_is_not_whole_heap_keeps_no_early_tests() {
        let w = translate(&rooted_ps(&[], &[], 3), None);
        assert_eq!(count_op(&w, 229), 0);
        assert!(!has_early_tests(&w));
    }

    #[test]
    fn a_whole_heap_pixel_program_with_a_discard_keeps_its_tests_late() {
        // the discard of `pixel_discard_demotes_the_lane`
        let discard = [
            0xbe820a7eu32,
            0x7c220300,
            0x8a827e02,
            0xbf840003,
            0xbefe0a02,
            0x7e0402f2,
            0xbf810000,
            0xf8000890,
            0x00000000,
            0xbf810000,
        ];
        let w = translate(&rooted_ps(&["v_mov_b32 v0, 0"], &discard, 5), None);
        assert!(insts(&w).iter().any(|(op, _)| *op == 5380));
        assert!(count_op(&w, 229) > 0);
        assert!(!has_early_tests(&w));
    }

    #[test]
    fn a_whole_heap_pixel_program_with_a_buffer_store_keeps_its_tests_late() {
        let store = [
            "s_mov_b32 s14, -1",
            "s_mov_b32 s15, 0x11014fac",
            "buffer_store_dword v6, v5, s[12:15], 0 offen",
        ];
        let w = translate(&rooted_ps(&store, &[], 5), None);
        assert!(count_op(&w, 229) > 0);
        assert!(!has_early_tests(&w));
    }

    /// As [`draw_ps_sampling_a_texture`], the S# a heap sampler at table + 0x40.
    pub(crate) fn draw_ps_sampling_a_heap_sampler() -> Vec<u8> {
        draw_ps_sampling(&TABLE_12_TEX_LOADED_SAMPLER)
    }

    /// A pixel program whose sampler words go through VGPRs that hold its own numbers, as a
    /// console mesh program does: v10..v13 hold 0.25, the lanes that pass `0.5 < 1.0` (`taken`,
    /// else none, `2.0 < 1.0`) copy the heap sampler at table + 0x40 there, a waterfall loop
    /// samples through them in every lane and v10 is then read as a number. It writes the
    /// sample's red and green in the taken lanes, else 0, and v10 in blue in the others.
    pub(crate) fn draw_ps_sampling_through_a_reused_register(taken: bool) -> Vec<u8> {
        let test = if taken {
            "[w64] v_cmp_lt_f32 vcc, 0.5, v2"
        } else {
            "[w64] v_cmp_lt_f32 vcc, 2.0, v2"
        };
        let mut lines = vec![
            "s_mov_b32 s13, 0",
            "s_load_dwordx8 s[16:23], s[12:13], 0x20",
            "s_load_dwordx4 s[24:27], s[12:13], 0x40",
            "s_waitcnt lgkmcnt(0)",
        ];
        lines.extend(VREGS);
        lines.extend([
            "v_mul_f32 v10, v3, v3",
            "v_mul_f32 v11, v3, v3",
            "v_mul_f32 v12, v3, v3",
            "v_mul_f32 v13, v3, v3",
            test,
            "[w64] s_and_saveexec_b64 s[46:47], vcc",
            "[w64] s_cbranch_execz 4",
            "v_mov_b32 v10, s24",
            "v_mov_b32 v11, s25",
            "v_mov_b32 v12, s26",
            "v_mov_b32 v13, s27",
            "[w64] s_or_b64 exec, exec, s[46:47]",
            "[w64] s_mov_b64 s[44:45], exec",
        ]);
        let start = lines.len();
        lines.extend([
            "v_readfirstlane_b32 s32, v10",
            "v_readfirstlane_b32 s33, v11",
            "v_readfirstlane_b32 s34, v12",
            "v_readfirstlane_b32 s35, v13",
            "[w64] v_cmp_eq_u64 s[42:43], s[32:33], v[10:11]",
            "[w64] v_cmp_eq_u64 vcc, s[34:35], v[12:13]",
            "[w64] s_and_b64 s[42:43], s[42:43], vcc",
            "[w64] s_and_saveexec_b64 s[40:41], s[42:43]",
            "image_sample v[4:7], v[2:3], s[16:23], s[32:35] dmask:0xf dim:SQ_RSRC_IMG_2D",
            "[w64] s_xor_b64 exec, exec, s[40:41]",
        ]);
        let words: usize = lines[start..].iter().map(|l| encoding(l).len() / 4).sum();
        let back: &'static str = format!("s_cbranch_execnz {}", -(words as i32 + 1)).leak();
        lines.extend([
            back,
            "[w64] s_mov_b64 exec, s[44:45]",
            test,
            "[w64] v_cndmask_b32 v4, v1, v4, vcc",
            "[w64] v_cndmask_b32 v5, v1, v5, vcc",
            "[w64] v_cndmask_b32 v6, v10, v6, vcc",
            "v_mov_b32 v7, 1.0",
            "exp mrt0, v4, v5, v6, v7 done",
        ]);
        rooted_blob(&lines, 3)
    }

    /// As [`draw_ps_sampling_a_heap_sampler`] with a depth compare (`image_sample_c_lz`, the
    /// reference 0 in v1) of the depth texture, the result in red.
    pub(crate) fn draw_ps_comparing_through_a_heap_sampler() -> Vec<u8> {
        draw_ps_with(
            &TABLE_12_TEX_LOADED_SAMPLER,
            "image_sample_c_lz v4, v[1:3], s[0:7], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D",
        )
    }

    const VS_CODE: [&str; 6] = [
        "s_swappc_b64 s[4:5], s[4:5]",
        "v_cvt_f32_u32 v1, v0",
        "v_add_f32 v8, v4, v1",
        "v_add_f32 v9, s8, v5",
        "exp pos0, v8, v9, v8, v9",
        "exp param0, v4, v5, v4, v5 done",
    ];

    const PS_CODE: [&str; 5] = [
        "s_mov_b32 m0, s10",
        "v_interp_p1_f32 v2, v0, attr0.x",
        "v_interp_p2_f32 v2, v1, attr0.x",
        "v_interp_mov_f32 v3, p0, attr1.y",
        "exp mrt0, v2, v3, v2, v3 done",
    ];

    /// TEXCOORD0 at register 1, COLOR0 at 2, NORMAL0 at 3, FOG0 at 4 (all float4).
    fn sigs() -> Vec<u8> {
        sig(&[
            ("SV_Position", 0, 1, 0, 0xf),
            ("TEXCOORD", 0, 0, 1, 0xf),
            ("COLOR", 0, 0, 2, 0xf),
            ("NORMAL", 0, 0, 3, 0xf),
            ("FOG", 0, 0, 4, 0xf),
        ])
    }

    fn vs_blob() -> ParsedShader {
        blob(
            true,
            &prog(&VS_CODE),
            sig(&[("POSITION", 0, 0, 1, 0xf)]),
            sigs(),
            |p, e| {
                // one input (row 1, v4 and v5); params 0, 1 and 2 are rows 2, 1 and 3
                p[e + 0x24..e + 0x29].copy_from_slice(&[1, 1, 3, 4, 1]);
                for (k, row) in [2u8, 1, 3].into_iter().enumerate() {
                    p[e + 0xc8 + 6 * k..e + 0xc8 + 6 * k + 6]
                        .copy_from_slice(&[6, row, k as u8, 0, 0, 0]);
                }
                put32(p, e + 0x188, 3);
            },
        )
    }

    /// A PS whose inputs are attr 0 (TEXCOORD0, row 1), attr 1 (COLOR0, row 2, flat) and
    /// attr 2 (FOG0, row 4); `spi` enables its input VGPRs.
    fn ps_blob(spi: u32, lines: &[&str]) -> ParsedShader {
        ps_blob_with(spi, lines, |_| {})
    }

    fn ps_blob_with(spi: u32, lines: &[&str], extra: impl FnOnce(&mut [u8])) -> ParsedShader {
        ps_blob_attr0(spi, lines, 0, extra)
    }

    /// `ps_blob_with` with the flags byte of attribute 0.
    fn ps_blob_attr0(
        spi: u32,
        lines: &[&str],
        flags0: u8,
        extra: impl FnOnce(&mut [u8]),
    ) -> ParsedShader {
        blob(
            false,
            &prog(lines),
            sigs(),
            sig(&[("SV_Target", 0, 64, 0, 0xf)]),
            |p, e| {
                let rows = [(1u8, 0u8, flags0), (2, 1, 1), (4, 2, 0)];
                for (k, (row, attr, flags)) in rows.into_iter().enumerate() {
                    p[e + 0x24 + 8 * k..e + 0x24 + 8 * k + 8]
                        .copy_from_slice(&[6, row, 0xf, attr, 0, 0, 1, flags]);
                }
                put32(p, e + 0x124, 3);
                put32(p, e + 0x134, spi);
                put32(p, e + 0x14c, u32::MAX); // no export patch: the code is as written
                extra(p);
            },
        )
    }

    /// `(opcode, operands)` of every instruction of a module.
    fn insts(w: &[u32]) -> Vec<(u32, Vec<u32>)> {
        let mut at = 5;
        let mut v = Vec::new();
        while at < w.len() {
            let n = (w[at] >> 16) as usize;
            v.push((w[at] & 0xffff, w[at + 1..at + n].to_vec()));
            at += n;
        }
        v
    }

    /// The `OpDecorate`s: `(target, decoration, operands)`.
    fn decorations(w: &[u32]) -> Vec<(u32, u32, Vec<u32>)> {
        insts(w)
            .into_iter()
            .filter(|(op, _)| *op == 71)
            .map(|(_, o)| (o[0], o[1], o[2..].to_vec()))
            .collect()
    }

    fn count(w: &[u32], deco: u32, args: &[u32]) -> usize {
        decorations(w)
            .iter()
            .filter(|d| d.1 == deco && d.2 == args)
            .count()
    }

    fn entry_model(w: &[u32]) -> u32 {
        insts(w).iter().find(|i| i.0 == 15).unwrap().1[0]
    }

    #[test]
    fn integer_target_exports_store_raw_u32_channels() {
        use spirv::{Decoration, Op, StorageClass};
        let mut lines = VREGS.to_vec();
        lines.extend(["exp mrt0, v2, v3, v4, v5", "exp mrt1, v2, v3, v4, v5 done"]);
        let ps = ps_blob(0, &lines);
        // Both UINT formats, alone and beside a float target. Locate the actual output
        // pointer/vector/scalar chain so an accidentally float-typed export fails here.
        for formats in [&[3, 42][..], &[42, 3], &[3, 28], &[28, 42]] {
            let (_, p) = io::translate_pair(&vs_blob(), &ps, formats, 64).unwrap();
            validate(&p.words);
            let all = insts(&p.words);
            for (loc, &format) in formats.iter().enumerate() {
                let var = decorations(&p.words)
                    .iter()
                    .find(|d| d.1 == Decoration::Location as u32 && d.2 == [loc as u32])
                    .unwrap()
                    .0;
                let pointer = all
                    .iter()
                    .find(|(op, o)| *op == Op::Variable as u32 && o[1] == var)
                    .unwrap()
                    .1[0];
                let vector = all
                    .iter()
                    .find(|(op, o)| *op == Op::TypePointer as u32 && o[0] == pointer)
                    .unwrap();
                assert_eq!(vector.1[1], StorageClass::Output as u32);
                let scalar = all
                    .iter()
                    .find(|(op, o)| *op == Op::TypeVector as u32 && o[0] == vector.1[2])
                    .unwrap()
                    .1[1];
                let ty = all
                    .iter()
                    .find(|(_, o)| o.first() == Some(&scalar))
                    .unwrap();
                if format == 28 {
                    assert_eq!(ty.0, Op::TypeFloat as u32);
                } else {
                    assert_eq!((ty.0, &ty.1[1..]), (Op::TypeInt as u32, &[32, 0][..]));
                }
                // Every store uses a value of the scalar's exact type, with no numerical
                // float-to-integer conversion (registers already contain integer bits).
                for (_, chain) in all
                    .iter()
                    .filter(|(op, o)| *op == Op::AccessChain as u32 && o[2] == var)
                {
                    let store = all
                        .iter()
                        .find(|(op, o)| *op == Op::Store as u32 && o[0] == chain[1])
                        .unwrap();
                    // the instruction defining it (not a decoration or a type declaration
                    // whose literal operand happens to equal the id)
                    let value = all
                        .iter()
                        .filter(|(op, _)| {
                            ![Op::Decorate, Op::MemberDecorate, Op::Name, Op::MemberName]
                                .iter()
                                .any(|d| *op == *d as u32)
                                && !(Op::TypeVoid as u32..=Op::TypeForwardPointer as u32)
                                    .contains(op)
                        })
                        .find(|(_, o)| o.get(1) == Some(&store.1[1]))
                        .unwrap();
                    assert_eq!(value.1[0], scalar);
                }
            }
            assert!(!all.iter().any(|(op, _)| matches!(*op, x if x == Op::ConvertFToU as u32 || x == Op::ConvertFToS as u32)));
        }
    }

    #[test]
    fn unsigned_hdr_targets_hold_colour_exports_and_keep_nan() {
        // inf, a value past the half float range, NaN and a negative value.
        let ps = ps_blob(
            0,
            &[
                "v_mov_b32 v2, 0x7f800000",
                "v_mov_b32 v3, 0x49742400",
                "v_mov_b32 v4, 0x7fc00000",
                "v_mov_b32 v5, -1.0",
                "exp mrt0, v2, v3, v4, v5 done",
            ],
        );
        let inf = f32::INFINITY.to_bits();
        let big = 1.0e6f32.to_bits();
        let minus = (-1.0f32).to_bits();
        for (format, max) in [(67u32, 65408.0f32), (26, 65024.0), (10, 0.0), (28, 0.0)] {
            let (_, p) = io::translate_pair(&vs_blob(), &ps, &[format], 64).unwrap();
            validate(&p.words);
            let out = execute_half_stage(&p.words, &BTreeMap::new());
            let o = &out[&0];
            assert!(
                f32::from_bits(o[2]).is_nan(),
                "format {format}: NaN kept {o:x?}"
            );
            if max > 0.0 {
                // Red, green and blue are held to [0, max]; alpha (no channel) is untouched.
                assert_eq!(o[0], max.to_bits(), "format {format}: {o:x?}");
                assert_eq!(o[1], max.to_bits(), "format {format}: {o:x?}");
                assert_eq!(o[3], minus, "format {format}: {o:x?}");
            } else {
                assert_eq!(
                    [o[0], o[1], o[3]],
                    [inf, big, minus],
                    "format {format}: {o:x?}"
                );
            }
        }
        // A negative red is held at zero.
        let ps = ps_blob(0, &["v_mov_b32 v2, -1.0", "exp mrt0, v2, v2, v2, v2 done"]);
        let (_, p) = io::translate_pair(&vs_blob(), &ps, &[67], 64).unwrap();
        let o = &execute_half_stage(&p.words, &BTreeMap::new())[&0];
        assert_eq!(o[..3], [0; 3], "{o:x?}");
    }

    #[test]
    fn dual_source_exports_share_location_zero_with_distinct_indices() {
        use spirv::Decoration::{Index, Location};
        let mut lines = VREGS.to_vec();
        lines.extend(["exp mrt0, v2, v3, v4, v5", "exp mrt1, v2, v3, v4, v5 done"]);
        let ps = ps_blob(0, &lines);
        // The ordinary MRT path still writes two separate locations without an Index.
        let (_, ordinary) = io::translate_pair(&vs_blob(), &ps, &[28, 28], 64).unwrap();
        validate(&ordinary.words);
        assert_eq!(count(&ordinary.words, Location as u32, &[0]), 1);
        assert_eq!(count(&ordinary.words, Location as u32, &[1]), 1);
        assert!(!decorations(&ordinary.words)
            .iter()
            .any(|d| d.1 == Index as u32));
        // The second source inherits target 0's type and A8 conversion as well.
        for format in [28, 65] {
            let (v, p) = io::translate_pair_on(
                &vs_blob(),
                &ps,
                &[format],
                64,
                super::super::Host::default(),
                true,
            )
            .unwrap();
            validate(&v.words);
            validate(&p.words);
            let d = decorations(&p.words);
            let mut vars = Vec::new();
            for index in [0, 1] {
                let id = d
                    .iter()
                    .find(|d| d.1 == Index as u32 && d.2 == [index])
                    .unwrap()
                    .0;
                assert!(d
                    .iter()
                    .any(|d| d.0 == id && d.1 == Location as u32 && d.2 == [0]));
                vars.push(id);
            }
            assert_ne!(vars[0], vars[1]);
            for var in vars {
                let channels = insts(&p.words)
                    .iter()
                    .filter(|(op, args)| *op == spirv::Op::AccessChain as u32 && args[2] == var)
                    .count();
                assert_eq!(channels, if format == 65 { 2 } else { 4 });
            }
            assert_eq!(count(&p.words, Location as u32, &[1]), 0);
            assert_eq!(count(&v.words, Index as u32, &[1]), 0);
        }
        lines.pop();
        lines.push("exp mrt2, v2, v3, v4, v5 done");
        let refused = io::translate_pair_on(
            &vs_blob(),
            &ps_blob(0, &lines),
            &[28],
            64,
            super::super::Host::default(),
            true,
        );
        assert!(
            matches!(refused, Err(io::StageError::Spirv(SpirvError::Unsupported(u)))
            if u.op.contains("beyond MRT1"))
        );
    }

    fn translate(p: &ParsedShader, link: Option<&Link>) -> Vec<u32> {
        translate_full(p, link).words
    }

    fn translate_full(p: &ParsedShader, link: Option<&Link>) -> Translated {
        let t = io::translate_stage(p, &[], link, 64).unwrap_or_else(|e| panic!("{e}"));
        validate(&t.words);
        t
    }

    #[test]
    fn translating_twice_gives_byte_identical_spirv() {
        let host = super::super::Host::default();
        let vs = vs_blob();
        let ps = ps_blob(0, &["v_mov_b32 v2, 1.0", "exp mrt0, v2, v2, v2, v2 done"]);
        for _ in 0..2 {
            let a = io::translate_stage_on(&vs, &[], None, 64, host).unwrap();
            let b = io::translate_stage_on(&vs, &[], None, 64, host).unwrap();
            assert_eq!(a.words, b.words, "the same blob translated twice differs");
            let (va, pa) = io::translate_pair_on(&vs, &ps, &[28], 64, host, false).unwrap();
            let (vb, pb) = io::translate_pair_on(&vs, &ps, &[28], 64, host, false).unwrap();
            assert_eq!(va.words, vb.words, "the same pair translated twice differs");
            assert_eq!(pa.words, pb.words, "the same pair translated twice differs");
        }
    }

    const LOCATION: u32 = 30;
    const BUILT_IN: u32 = 11;
    const FLAT: u32 = 14;
    const NO_PERSPECTIVE: u32 = 13;
    const CENTROID: u32 = 16;
    const SAMPLE: u32 = 17;

    #[test]
    fn vertex_entry_reads_attributes_and_exports_position_and_parameters() {
        let w = translate(&vs_blob(), None);
        assert_eq!(entry_model(&w), 0); // Vertex
        assert_eq!(count(&w, BUILT_IN, &[0]), 1); // Position
        assert_eq!(count(&w, BUILT_IN, &[42]), 1); // VertexIndex
        assert_eq!(count(&w, BUILT_IN, &[4424]), 1); // BaseVertex
                                                     // the attribute at location 0, and param 0 at location 0 (its own number, unlinked)
        assert_eq!(count(&w, LOCATION, &[0]), 2);
        // the root block is reached through a push constant (storage class 9)
        assert!(insts(&w)
            .iter()
            .any(|(op, o)| *op == 59 && o.get(2) == Some(&9)));
    }

    #[test]
    fn pixel_entry_raises_interpolation_to_inputs() {
        let w = translate(&ps_blob(0x2, &PS_CODE), None);
        assert_eq!(entry_model(&w), 4); // Fragment
                                        // OriginUpperLeft
        assert!(insts(&w).iter().any(|(op, o)| *op == 16 && o[1] == 7));
        // attr 0 perspective (no decoration), attr 1 flat; the target at location 0
        assert_eq!(count(&w, FLAT, &[]), 1);
        assert_eq!(count(&w, NO_PERSPECTIVE, &[]), 0);
        assert_eq!(count(&w, LOCATION, &[0]), 2);
        assert_eq!(count(&w, LOCATION, &[1]), 1);
    }

    #[test]
    fn f16_interpolation_rounds_the_input_into_the_half_it_names() {
        // p1ll starts the sum, p2 ends it: the f16 of the attribute in the low half of v3, or
        // in the high half with `op_sel[3]`, the other half keeping v3 as it was
        for (p2, shl) in [
            ("v_interp_p2_f16 v3, v1, attr0.x, v3", false),
            ("v_interp_p2_f16 v3, v1, attr0.x, v3 op_sel:[0,0,0,1]", true),
        ] {
            let lines = [
                "s_mov_b32 m0, s10",
                "v_interp_p1ll_f16 v3, v0, attr0.x",
                p2,
                "exp mrt0, v3, v3, v3, v3 done",
            ];
            let (vs, _) = half_pair(false, false, false, false);
            let ps = ps_blob_attr0(0x2, &lines, 8, |_| {});
            let w = translate(&ps, Some(&io::link(&vs, &ps)));
            // Explicit OpFConvert under RoundingModeRTE 16, never PackHalf2x16.
            let converts: Vec<_> = insts(&w).into_iter().filter(|(op, _)| *op == 115).collect();
            assert_eq!(converts.len(), 1);
            assert!(insts(&w)
                .iter()
                .any(|(op, o)| *op == 16
                    && o[1..] == [spirv::ExecutionMode::RoundingModeRTE as u32, 16]));
            assert!(!insts(&w).iter().any(|(op, o)| *op == 12 && o[3] == 58));
            // the input is read as an f32 and converted: one input at location 0
            assert_eq!(count(&w, LOCATION, &[0]), 2);
            // OpShiftLeftLogical (196) only for the high half
            assert_eq!(insts(&w).iter().any(|(op, _)| *op == 196), shl);
            // Both unpacked and paired fp16 exports need conversion in the linked VS.
            // Standalone, a half input now derives its transport from its own flags; a plain
            // f32 input read by the f16 path is still refused.
            for flags in [0, 8, 0x18] {
                let p = ps_blob_attr0(0x2, &lines, flags, |_| {});
                match io::translate_stage(&p, &[], None, 64) {
                    Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => {
                        assert_eq!(flags, 0);
                        assert_eq!(u.chunk, 8)
                    }
                    r => {
                        assert!(flags & 8 != 0);
                        validate(&r.unwrap().words);
                    }
                }
            }
        }
    }

    /// Execute one lane of the emitted stage, including its conditional control flow.
    /// This deliberately interprets SPIR-V, rather than repeating the emitter's half path.
    fn execute_half_stage(w: &[u32], inputs: &BTreeMap<u32, Vec<u32>>) -> BTreeMap<u32, Vec<u32>> {
        use super::super::alu::{f16_to_f32, f32_to_f16_rte};
        let code = insts(w);
        let mut locations = HashMap::new();
        let mut storage = HashMap::new();
        let mut values: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut memory: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut pointers: HashMap<u32, (u32, Option<usize>)> = HashMap::new();
        let mut labels = HashMap::new();
        let half_types: Vec<_> = code
            .iter()
            .filter(|(op, o)| *op == 22 && o[1] == 16)
            .map(|(_, o)| o[0])
            .collect();
        let half_pairs: Vec<_> = code
            .iter()
            .filter(|(op, o)| *op == 23 && half_types.contains(&o[1]) && o[2] == 2)
            .map(|(_, o)| o[0])
            .collect();
        for (k, (op, o)) in code.iter().enumerate() {
            match *op {
                71 if o[1] == LOCATION => {
                    locations.insert(o[0], o[2]);
                }
                71 if o[1] == BUILT_IN => {
                    // Synthetic executor input keys reserve the high bit for built-ins.
                    locations.insert(o[0], o[2] | 0x8000_0000);
                }
                248 => {
                    labels.insert(o[0], k);
                }
                _ => {}
            }
        }
        let mut pc = 0;
        let mut steps = 0;
        while pc < code.len() {
            steps += 1;
            assert!(steps < 10000, "stage did not terminate");
            let (op, o) = &code[pc];
            let scalar = |id: u32| values[&id][0];
            match *op {
                41 => {
                    values.insert(o[1], vec![1]);
                }
                42 | 46 => {
                    values.insert(o[1], vec![0]);
                }
                43 => {
                    values.insert(o[1], vec![o[2]]);
                }
                80 if half_pairs.contains(&o[0]) => {
                    values.insert(o[1], vec![scalar(o[2]) | (scalar(o[3]) << 16)]);
                }
                115 => {
                    assert!(code.iter().any(|(op, o)| *op == 16
                        && o[1..] == [spirv::ExecutionMode::RoundingModeRTE as u32, 16]));
                    values.insert(o[1], vec![f32_to_f16_rte(scalar(o[2]))]);
                }
                44 | 80 => {
                    values.insert(
                        o[1],
                        o[2..].iter().flat_map(|id| values[id].clone()).collect(),
                    );
                }
                59 => {
                    storage.insert(o[1], o[2]);
                    pointers.insert(o[1], (o[1], None));
                    let initial = if o[2] == 1 {
                        locations
                            .get(&o[1])
                            .and_then(|l| inputs.get(l))
                            .cloned()
                            .unwrap_or(vec![0; 4])
                    } else {
                        o.get(3).map(|id| values[id].clone()).unwrap_or(vec![0; 16])
                    };
                    memory.insert(o[1], initial);
                }
                65 => {
                    let (root, _) = pointers[&o[2]];
                    let ch = if o.len() == 5 {
                        4 * scalar(o[3]) + scalar(o[4])
                    } else {
                        scalar(*o.last().unwrap())
                    };
                    pointers.insert(o[1], (root, Some(ch as usize)));
                }
                61 => {
                    let (root, ch) = pointers[&o[2]];
                    let v = match ch {
                        Some(ch) => vec![memory[&root][ch]],
                        None => memory[&root].clone(),
                    };
                    values.insert(o[1], v);
                }
                62 => {
                    let (root, ch) = pointers[&o[0]];
                    match ch {
                        Some(ch) => memory.get_mut(&root).unwrap()[ch] = scalar(o[1]),
                        None => {
                            memory.insert(root, values[&o[1]].clone());
                        }
                    }
                }
                81 => {
                    values.insert(o[1], vec![values[&o[2]][o[3] as usize]]);
                }
                124 => {
                    values.insert(o[1], values[&o[2]].clone());
                }
                120 => {
                    pointers.insert(o[1], (o[1], None));
                }
                12 => {
                    let v = match o[3] {
                        50 => vec![f32::from_bits(scalar(o[4]))
                            .mul_add(f32::from_bits(scalar(o[5])), f32::from_bits(scalar(o[6])))
                            .to_bits()],
                        62 => vec![
                            f16_to_f32(scalar(o[4]) & 0xffff),
                            f16_to_f32(scalar(o[4]) >> 16),
                        ],
                        58 => {
                            let v = &values[&o[4]];
                            vec![f32_to_f16_rte(v[0]) | (f32_to_f16_rte(v[1]) << 16)]
                        }
                        43 => {
                            let f = |id: u32| f32::from_bits(scalar(id));
                            vec![f(o[4]).max(f(o[5])).min(f(o[6])).to_bits()]
                        }
                        _ => panic!("unhandled GLSL instruction {}", o[3]),
                    };
                    values.insert(o[1], v);
                }
                129 | 131 | 133 => {
                    let (a, b) = (f32::from_bits(scalar(o[2])), f32::from_bits(scalar(o[3])));
                    let x = match *op {
                        129 => a + b,
                        131 => a - b,
                        133 => a * b,
                        _ => unreachable!(),
                    };
                    values.insert(o[1], vec![x.to_bits()]);
                }
                168 => {
                    values.insert(o[1], vec![u32::from(scalar(o[2]) == 0)]);
                }
                156 => {
                    values.insert(o[1], vec![u32::from(f32::from_bits(scalar(o[2])).is_nan())]);
                }
                128 | 164 | 165 | 166 | 167 | 169 | 170 | 171 | 176 | 194 | 196 | 197 | 199 => {
                    let a = scalar(o[2]);
                    let b = scalar(o[3]);
                    let x = match *op {
                        128 => a.wrapping_add(b),
                        164 | 170 => u32::from(a == b),
                        165 | 171 => u32::from(a != b),
                        166 => u32::from(a != 0 || b != 0),
                        167 => u32::from(a != 0 && b != 0),
                        176 => u32::from(a < b),
                        169 => {
                            if a != 0 {
                                b
                            } else {
                                scalar(o[4])
                            }
                        }
                        194 => a >> b,
                        196 => a << b,
                        197 => a | b,
                        199 => a & b,
                        _ => unreachable!(),
                    };
                    values.insert(o[1], vec![x]);
                }
                249 => {
                    pc = labels[&o[0]];
                    continue;
                }
                250 => {
                    pc = labels[&o[if scalar(o[0]) != 0 { 1 } else { 2 }]];
                    continue;
                }
                253 => break,
                // Declarations, function header, labels and structured merge annotations.
                3..=11 | 14..=33 | 54 | 56 | 71 | 72 | 246..=248 => {}
                _ => panic!("unhandled SPIR-V instruction {op}: {o:?}"),
            }
            pc += 1;
        }
        locations
            .into_iter()
            .filter(|(id, _)| storage.get(id) == Some(&3))
            .map(|(id, loc)| (loc, memory[&id][..4].to_vec()))
            .collect()
    }

    fn half_pair(
        flat: bool,
        paired: bool,
        high: bool,
        destination_high: bool,
    ) -> (ParsedShader, ParsedShader) {
        let vs = blob(
            true,
            &prog(&[
                "s_swappc_b64 s[4:5], s[4:5]",
                "exp param0, v4, v5, v4, v5 done",
            ]),
            sig(&[("POSITION", 0, 0, 1, 0xf)]),
            sigs(),
            |p, e| {
                p[e + 0x24..e + 0x29].copy_from_slice(&[1, 1, 3, 4, 1]);
                // Packed fp16 export of row 1: the record repeats its row, the upper half is
                // the next unnamed signature row (2, COLOR0).
                p[e + 0xc8..e + 0xce].copy_from_slice(&[6, 1, 0, 1, 0, 3]);
                put32(p, e + 0x188, 1);
            },
        );
        let mut lines = vec!["s_mov_b32 m0, s10"];
        if high {
            // Read both halves in one program, so both interpolated locations must coexist.
            lines.extend([
                "v_interp_p1ll_f16 v3, v0, attr0.x",
                "v_interp_p2_f16 v3, v1, attr0.x, v3",
            ]);
        }
        lines.extend([
            "v_interp_p1ll_f16 v3, v0, attr0.x",
            if destination_high {
                "v_interp_p2_f16 v3, v1, attr0.x, v3 op_sel:[0,0,0,1]"
            } else {
                "v_interp_p2_f16 v3, v1, attr0.x, v3"
            },
            "exp mrt0, v3, v3, v3, v3 done",
        ]);
        let ps = ps_blob_attr0(
            2,
            &lines,
            8 | if paired { 16 } else { 0 } | u8::from(flat),
            |p| {
                p[PS_AT + STAGE + 0x24 + 5] = 2; // upper semantic COLOR0
                if high {
                    // VOP3 attribute bit 8 is src0 bit 8 (second instruction dword).
                    for offset in [20 + 4, 20 + 8 + 4] {
                        p[CODE_AT + 24 + offset + 1] |= 1;
                    }
                }
            },
        );
        (vs, ps)
    }

    #[test]
    fn linked_half_inputs_execute_in_lockstep() {
        use super::super::alu::f16_to_f32;
        // Two distinct halves, negative values, signed zero, subnormals and half-way rounding.
        for flat in [false, true] {
            for paired in [false, true] {
                for high in [false, true] {
                    if high && !paired {
                        continue;
                    }
                    for destination_high in [false, true] {
                        let (vs, ps) = half_pair(flat, paired, high, destination_high);
                        let link = io::link(&vs, &ps);
                        let (v, p) = io::translate_pair(&vs, &ps, &[], 64).unwrap();
                        validate(&v.words);
                        validate(&p.words);
                        let mut cases = vec![
                            [0x4000_3c00, 0x4800_4400, 0x4c00_4600],
                            [0x8000_0001, 0xbc00_8000, 0xc000_0400],
                            [0x3c00_3c00, 0x3c00_3c00, 0x3c01_3c01],
                            [0x3c01_3c01, 0x3c01_3c01, 0x3c02_3c02],
                        ];
                        if flat {
                            cases.push([0x7e55_fd23; 3]);
                        }
                        for raw in cases {
                            let vertices: Vec<_> = raw
                                .into_iter()
                                .map(|bits| {
                                    execute_half_stage(
                                        &v.words,
                                        &[(0, vec![bits; 4])].into_iter().collect(),
                                    )
                                })
                                .collect();
                            let mut inputs = BTreeMap::new();
                            for (&loc, val) in &vertices[0] {
                                let value = if flat {
                                    val[0]
                                } else {
                                    (f32::from_bits(val[0]) * 0.25
                                        + f32::from_bits(vertices[1][&loc][0]) * 0.25
                                        + f32::from_bits(vertices[2][&loc][0]) * 0.5)
                                        .to_bits()
                                };
                                inputs.insert(loc, vec![value; 4]);
                            }
                            let output = execute_half_stage(&p.words, &inputs);
                            let reference = if flat {
                                (raw[0] >> if high { 16 } else { 0 }) & 0xffff
                            } else {
                                let half = |bits: u32| {
                                    f32::from_bits(f16_to_f32(
                                        (bits >> if high { 16 } else { 0 }) & 0xffff,
                                    ))
                                };
                                super::super::alu::f32_to_f16_rte(
                                    (half(raw[0]) * 0.25
                                        + half(raw[1]) * 0.25
                                        + half(raw[2]) * 0.5)
                                        .to_bits(),
                                )
                            };
                            // p1 leaves the raw input (flat), or the interpolated f32; p2 must
                            // preserve the destination half it does not replace.
                            let old_loc = if high && !flat {
                                match link.halves[&0] {
                                    io::HalfInput::Interpolated { high: Some(loc) } => loc,
                                    _ => unreachable!(),
                                }
                            } else {
                                0
                            };
                            let old = inputs[&old_loc][0];
                            let expected = if destination_high {
                                (reference << 16) | (old & 0xffff)
                            } else {
                                reference | (old & 0xffff_0000)
                            };
                            assert_eq!(
                                output[&0][0], expected,
                                "{flat} {paired} {high} {destination_high} {link:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn half_inputs_keep_the_interpolation_decorations() {
        for (spi, decoration) in [(1, SAMPLE), (4, CENTROID), (0x20, NO_PERSPECTIVE)] {
            let (vs, mut ps) = half_pair(false, true, true, false);
            let crate::shader::native::StageData::Pixel(data) =
                &mut ps.native.ps.as_mut().unwrap().data
            else {
                unreachable!()
            };
            data.spi_ps_input_addr = spi;
            let (v, p) = io::translate_pair(&vs, &ps, &[], 64).unwrap();
            validate(&v.words);
            validate(&p.words);
            assert_eq!(count(&p.words, decoration, &[]), 2);
        }
    }

    /// The VS half of [`half_pair`], with the export's `compr` bit set in the code: the
    /// code itself proves the export packed fp16.
    fn half_pair_compr_vs() -> ParsedShader {
        let mut code = prog(&[
            "s_swappc_b64 s[4:5], s[4:5]",
            "exp param0, v4, v5, v4, v5 done",
        ]);
        code[24 + 4 + 1] |= 0x04; // compr bit (d0 bit 10) of the exp instruction
        blob(
            true,
            &code,
            sig(&[("POSITION", 0, 0, 1, 0xf)]),
            sigs(),
            |p, e| {
                p[e + 0x24..e + 0x29].copy_from_slice(&[1, 1, 3, 4, 1]);
                p[e + 0xc8..e + 0xce].copy_from_slice(&[6, 1, 0, 1, 0, 3]);
                put32(p, e + 0x188, 1);
            },
        )
    }

    /// The PS half of the shared-signature-row case: two semantics share register 1, so
    /// attr 0's row has no unambiguous half signature element.
    fn shared_row_ps() -> ParsedShader {
        blob(
            false,
            &prog(&[
                "s_mov_b32 m0, s10",
                "v_interp_p1ll_f16 v3, v0, attr0.x",
                "v_interp_p2_f16 v3, v1, attr0.x, v3",
                "exp mrt0, v3, v3, v3, v3 done",
            ]),
            sig(&[
                ("SV_Position", 0, 1, 0, 0xf),
                ("TEXCOORD", 0, 0, 1, 0xf),
                ("COLOR", 0, 0, 1, 0xf),
                ("COLOR", 0, 0, 2, 0xf),
                ("NORMAL", 0, 0, 3, 0xf),
                ("FOG", 0, 0, 4, 0xf),
            ]),
            sig(&[("SV_Target", 0, 64, 0, 0xf)]),
            |p, e| {
                let rows = [(1u8, 0u8, 8u8), (2, 1, 1), (4, 2, 0)];
                for (k, (row, attr, flags)) in rows.into_iter().enumerate() {
                    p[e + 0x24 + 8 * k..e + 0x24 + 8 * k + 8]
                        .copy_from_slice(&[6, row, 0xf, attr, 0, 0, 1, flags]);
                }
                put32(p, e + 0x124, 3);
                put32(p, e + 0x134, 2);
                put32(p, e + 0x14c, u32::MAX); // no export patch: the code is as written
                p[e + 0x24 + 5] = 2; // upper semantic COLOR0
            },
        )
    }

    #[test]
    fn half_input_with_a_shared_signature_row_links_only_a_compr_export() {
        let vs = half_pair_compr_vs();
        let ps = shared_row_ps();
        let link = io::link(&vs, &ps);
        assert!(link.refusal.is_none(), "{:?}", link.refusal);
        assert!(matches!(
            link.halves[&0],
            io::HalfInput::Interpolated { high: None }
        ));
    }

    #[test]
    fn half_input_with_a_shared_signature_row_refuses_a_32bit_export() {
        let (vs, _) = half_pair(false, false, false, false);
        let ps = shared_row_ps();
        let link = io::link(&vs, &ps);
        assert!(link.refusal.is_some(), "a 32-bit export must not link");
    }

    #[test]
    fn flat_half_mov_preserves_the_exported_dword() {
        let (vs, _) = half_pair(true, true, false, false);
        let mut ps = ps_blob(
            2,
            &[
                "s_mov_b32 m0, s10",
                "v_interp_mov_f32 v3, p0, attr1.y",
                "exp mrt0, v3, v3, v3, v3 done",
            ],
        );
        let crate::shader::native::StageData::Pixel(data) =
            &mut ps.native.ps.as_mut().unwrap().data
        else {
            unreachable!()
        };
        data.inputs.retain(|i| i.attr == 1);
        data.inputs[0].row = 1;
        data.inputs[0].row2 = 2;
        data.inputs[0].flags = 0x19;
        let (v, p) = io::translate_pair(&vs, &ps, &[], 64).unwrap();
        validate(&v.words);
        validate(&p.words);
        for bits in [0x8000_0001, 0x7e55_fd23, 0xbc00_3c00] {
            let vertex = execute_half_stage(&v.words, &[(0, vec![bits; 4])].into_iter().collect());
            assert_eq!(execute_half_stage(&p.words, &vertex)[&0], vec![bits; 4]);
        }
    }

    #[test]
    fn half_link_mismatches_are_refused() {
        let (vs, ps) = half_pair(false, true, true, true);
        let mut link = io::link(&vs, &ps);
        link.halves.insert(0, io::HalfInput::Flat);
        assert!(matches!(
            io::translate_stage(&ps, &[], Some(&link), 64),
            Err(io::StageError::Spirv(SpirvError::Unsupported(_)))
        ));
        let mut wrong = vs;
        wrong
            .output_signature
            .as_mut()
            .unwrap()
            .elements
            .iter_mut()
            .find(|e| e.register == 2)
            .unwrap()
            .name = "OTHER".into();
        assert!(matches!(
            io::translate_pair(&wrong, &ps, &[], 64),
            Err(io::StageError::Spirv(SpirvError::Unsupported(_)))
        ));
    }

    #[test]
    fn packed_exports_take_the_next_unnamed_row_as_their_upper_half() {
        // The VS also exports row 2 alone, so its packed row 1 carries row 3 (NORMAL0).
        let (mut vs, mut ps) = half_pair(false, true, true, true);
        let StageData::Vertex(data) = &mut vs.native.vs.as_mut().unwrap().data else {
            unreachable!();
        };
        data.outputs.push(crate::shader::native::VsOutput {
            usage: 6,
            row: 2,
            param: 1,
            row2: 2,
            slot: 0,
            flags: 0,
        });
        let link = io::link(&vs, &ps);
        assert_eq!(
            link.refusal.as_deref(),
            Some("a packed pixel input with mismatched upper-half semantics")
        );
        let StageData::Pixel(data) = &mut ps.native.ps.as_mut().unwrap().data else {
            unreachable!();
        };
        data.inputs[0].row2 = 3;
        let link = io::link(&vs, &ps);
        assert_eq!(link.refusal, None);
        assert!(matches!(
            link.halves[&0],
            io::HalfInput::Interpolated { high: Some(_) }
        ));
        let (v, p) = io::translate_pair(&vs, &ps, &[], 64).unwrap();
        validate(&v.words);
        validate(&p.words);
    }

    #[test]
    fn a_packed_input_repeating_its_row_keeps_both_physical_halves() {
        for (flat, high) in [(false, false), (true, false), (false, true), (true, true)] {
            let (vs, mut ps) = half_pair(flat, true, high, false);
            let StageData::Pixel(data) = &mut ps.native.ps.as_mut().unwrap().data else {
                unreachable!();
            };
            data.inputs[0].row2 = data.inputs[0].row;
            let link = io::link(&vs, &ps);
            assert_eq!(link.refusal, None);
            let (v, p) = io::translate_pair(&vs, &ps, &[], 64).unwrap();
            validate(&v.words);
            validate(&p.words);
            if !flat {
                assert!(matches!(
                    link.halves[&0],
                    io::HalfInput::Interpolated { high: Some(_) }
                ));
            }
        }
    }

    #[test]
    fn unpaired_packed_xyz_inputs_execute_in_lockstep() {
        use super::super::alu::{f16_to_f32, f32_to_f16_rte};
        for flags in [0x18, 0x1a] {
            for export_flags in [0, 3] {
                let (mut vs, _) = half_pair(false, true, false, false);
                let mut ps = ps_blob_attr0(
                    2,
                    &[
                        "s_mov_b32 m0, s10",
                        "v_interp_p1ll_f16 v3, v0, attr0.x",
                        "v_interp_p2_f16 v3, v1, attr0.x, v3",
                        "v_interp_p1ll_f16 v4, v0, attr0.x",
                        "v_interp_p2_f16 v4, v1, attr0.x, v4",
                        "v_interp_p1ll_f16 v5, v0, attr0.y",
                        "v_interp_p2_f16 v5, v1, attr0.y, v5",
                        "exp mrt0, v3, v4, v5, v5 done",
                    ],
                    flags,
                    |p| {
                        // Unpaired: row2 == row.
                        p[PS_AT + STAGE + 0x24 + 5] = 1;
                        // The middle read selects the high half of physical channel x.
                        for offset in [20 + 4, 28 + 4] {
                            p[CODE_AT + gfx10::ENTRY + offset + 1] |= 1;
                        }
                    },
                );
                // Only one xyz semantic: no unnamed signature row can supply its y.
                for sig in [&mut vs.output_signature, &mut ps.input_signature] {
                    let sig = sig.as_mut().unwrap();
                    sig.elements.retain(|e| e.name == "TEXCOORD");
                    sig.elements[0].mask = 7;
                    sig.elements[0].rw_mask = 7;
                }
                let StageData::Vertex(data) = &mut vs.native.vs.as_mut().unwrap().data else {
                    unreachable!();
                };
                data.outputs[0].flags = export_flags;
                let StageData::Pixel(data) = &mut ps.native.ps.as_mut().unwrap().data else {
                    unreachable!();
                };
                data.inputs.truncate(1);
                let (v, p) = io::translate_pair(&vs, &ps, &[], 64).unwrap();
                validate(&v.words);
                validate(&p.words);
                let xyz = [[1.0f32, 2.0, 3.0], [4.0, 6.0, 8.0], [10.0, 12.0, 14.0]];
                let vertices: Vec<_> = xyz
                    .iter()
                    .map(|vtx| {
                        let pack = |a: f32, b: f32| {
                            f32_to_f16_rte(a.to_bits()) | (f32_to_f16_rte(b.to_bits()) << 16)
                        };
                        // The VS exports these raw dwords as (x|y, z|w).
                        let words = vec![pack(vtx[0], vtx[1]), pack(vtx[2], -99.0), 0, 0];
                        execute_half_stage(&v.words, &[(0, words)].into_iter().collect())
                    })
                    .collect();
                let mut inputs = BTreeMap::new();
                for (&loc, channels) in &vertices[0] {
                    inputs.insert(
                        loc,
                        (0..channels.len())
                            .map(|ch| {
                                (f32::from_bits(channels[ch]) * 0.25
                                    + f32::from_bits(vertices[1][&loc][ch]) * 0.25
                                    + f32::from_bits(vertices[2][&loc][ch]) * 0.5)
                                    .to_bits()
                            })
                            .collect(),
                    );
                }
                let output = execute_half_stage(&p.words, &inputs);
                for ch in 0..3 {
                    let expected = xyz[0][ch] * 0.25 + xyz[1][ch] * 0.25 + xyz[2][ch] * 0.5;
                    assert_eq!(
                        f16_to_f32(output[&0][ch] & 0xffff),
                        expected.to_bits(),
                        "flags={flags:#x}, export_flags={export_flags}, channel={ch}"
                    );
                }
            }
        }
    }

    #[test]
    fn half_inputs_refuse_unpacked_high_reads_and_overlapping_locations() {
        for (flags, why) in [
            (
                8,
                "the high half of an fp16 pixel input without the packed bit",
            ),
            (
                0x0a,
                "the high half of an fp16 pixel input without the packed bit",
            ),
            (
                0,
                "f16 interpolation of a raw parameter half without the fp16 input flag",
            ),
            (
                1,
                "f16 interpolation of a raw parameter half without the fp16 input flag",
            ),
            (
                2,
                "f16 interpolation of a raw parameter half without the fp16 input flag",
            ),
        ] {
            let (vs, mut ps) = half_pair(false, false, true, false);
            let StageData::Pixel(data) = &mut ps.native.ps.as_mut().unwrap().data else {
                unreachable!();
            };
            data.inputs[0].flags = flags;
            assert!(matches!(
                io::translate_pair(&vs, &ps, &[], 64),
                Err(io::StageError::Spirv(SpirvError::Unsupported(u)))
                if u.op == why
            ));
        }
        let (vs, ps) = half_pair(false, true, true, false);
        let mut link = io::link(&vs, &ps);
        link.halves
            .insert(0, io::HalfInput::Interpolated { high: Some(0) });
        assert!(matches!(
            io::translate_stage(&vs, &[], Some(&link), 64),
            Err(io::StageError::Spirv(SpirvError::Unsupported(_)))
        ));
        assert!(io::rect_interface(&vs, Some(&ps), &[]).is_none());
    }

    #[test]
    fn unused_half_input_without_export_is_allowed_but_reads_are_refused() {
        let mut vs = vs_blob();
        let StageData::Vertex(data) = &mut vs.native.vs.as_mut().unwrap().data else {
            unreachable!();
        };
        data.outputs.retain(|o| o.usage != 6);
        let ps = ps_blob_attr0(
            2,
            &["v_mov_b32 v3, 0.5", "exp mrt0, v3, v3, v3, v3 done"],
            0x18,
            |_| {},
        );
        assert!(io::link(&vs, &ps).refusal.is_none());
        let (v, p) = io::translate_pair(&vs, &ps, &[], 64).unwrap();
        validate(&v.words);
        validate(&p.words);
        translate(&ps, None);
        let (_, reading) = half_pair(false, true, false, false);
        assert!(matches!(io::translate_pair(&vs, &reading, &[], 64),
            Err(io::StageError::Spirv(SpirvError::Unsupported(u)))
            if u.op.contains("missing or mismatched export link")));
    }

    #[test]
    fn standalone_half_inputs_derive_the_transport_from_their_own_flags() {
        for (flat, paired) in [(false, false), (false, true), (true, false), (true, true)] {
            let (_, ps) = half_pair(flat, paired, paired && !flat, false);
            let t = translate_full(&ps, None);
            // One input variable at the attribute's own location, plus a second one for the
            // packed upper halves when paired and not flat (the first free location); the
            // output also carries location 0.
            let mut locs: Vec<u32> = decorations(&t.words)
                .iter()
                .filter(|d| d.1 == LOCATION)
                .flat_map(|d| d.2.iter().copied())
                .collect();
            locs.sort_unstable();
            let expect: Vec<u32> = if paired && !flat {
                vec![0, 0, 3]
            } else {
                vec![0, 0]
            };
            assert_eq!(locs, expect, "{flat} {paired}");
            let (fed, expected_low) = if flat {
                (0x3c00_4000u32, 0x4000u32)
            } else {
                (
                    0.5f32.to_bits(),
                    super::super::alu::f32_to_f16_rte(0.5f32.to_bits()),
                )
            };
            let mut inputs: BTreeMap<u32, Vec<u32>> = [(0, vec![fed; 4])].into_iter().collect();
            if paired && !flat {
                inputs.insert(3, vec![fed; 4]);
            }
            let output = execute_half_stage(&t.words, &inputs);
            assert_eq!(output[&0][0] & 0xffff, expected_low, "{flat} {paired}");
        }
    }

    #[test]
    fn half_locations_respect_portable_and_device_limits() {
        // Both unpaired and paired packed inputs reserve the high location.
        for row2 in [1, 2] {
            let (vs, mut ps) = half_pair(false, true, false, false);
            let StageData::Pixel(data) = &mut ps.native.ps.as_mut().unwrap().data else {
                unreachable!();
            };
            data.inputs[0].row2 = row2;
            data.inputs.last_mut().unwrap().attr = 30;
            let link = io::link(&vs, &ps);
            assert_eq!(
                link.halves[&0],
                io::HalfInput::Interpolated { high: Some(31) }
            );
            assert!(link.refusal.is_none());
            assert!(link.check_locations(32).is_ok());
            assert!(link.check_locations(31).is_err());
            let StageData::Pixel(data) = &mut ps.native.ps.as_mut().unwrap().data else {
                unreachable!();
            };
            data.inputs.last_mut().unwrap().attr = 31;
            assert!(io::link(&vs, &ps)
                .refusal
                .unwrap()
                .contains("32 vec4 locations"));
            assert!(io::translate_pair(&vs, &ps, &[], 64).is_err());
            // A forged link is checked again at emission.
            let mut link = link;
            link.halves
                .insert(0, io::HalfInput::Interpolated { high: Some(32) });
            assert!(io::translate_stage(&vs, &[], Some(&link), 64).is_err());
        }
    }

    #[test]
    fn pixel_pc_relative_first_lane_reads_keep_the_helper_policy() {
        let program = |policy: &[&str]| {
            let mut lines = vec![
                "[w64] s_getpc_b64 s[0:1]",
                "[w64] s_add_u32 s0, s0, 0x100",
                "[w64] s_addc_u32 s1, s1, 0",
            ];
            lines.extend_from_slice(policy);
            lines.extend([
                "[w64] v_med3_i32 v2, v1, 0, 8",
                "[w64] v_ashrrev_i32 v3, 31, v2",
                "[w64] v_lshlrev_b64 v[3:4], 2, v[2:3]",
                "[w64] v_add_co_u32 v5, vcc, v3, s0",
                super::PC_LANE_CARRY,
                "[w64] v_readfirstlane_b32 s2, v5",
                "[w64] v_readfirstlane_b32 s3, v6",
                "[w64] s_load_dword s4, s[2:3], 0",
            ]);
            let mut code = prog(&lines);
            code.resize(24 + 0x104, 0);
            for k in 0..9u32 {
                code.extend((0x80000000 | k).to_le_bytes());
            }
            blob(false, &code, sigs(), sigs(), |p, e| {
                put32(p, e + 0x124, 0);
                put32(p, e + 0x134, 0x300);
                put32(p, e + 0x14c, u32::MAX);
            })
        };
        let exact = program(&[]);
        let w = translate(&exact, None);
        assert_eq!(count(&w, BUILT_IN, &[23]), 1);
        let wqm = program(&["[w64] s_wqm_b64 exec, exec"]);
        let w = translate(&wqm, None);
        assert_eq!(count(&w, BUILT_IN, &[23]), 0);
        let unknown = program(&["[w64] s_wqm_b64 exec, exec", "[w64] s_not_b64 exec, exec"]);
        let e = io::translate_stage(&unknown, &[], None, 32).unwrap_err();
        assert!(e.to_string().contains("WQM"), "{e}");
    }

    #[test]
    fn pixel_readfirstlane_excludes_helper_invocations() {
        let p = ps_blob(0x100, &["v_readfirstlane_b32 s5, v0"]);
        let w = translate(&p, None);
        assert_eq!(count(&w, BUILT_IN, &[23]), 1); // HelperInvocation
        assert!(insts(&w).iter().any(|(op, _)| *op == 339)); // Ballot
        assert!(insts(&w).iter().any(|(op, _)| *op == 335)); // Any
                                                             // an `s_wqm` after the read does not matter: EXEC is still the entry one there
        let p = ps_blob(
            0x100,
            &["v_readfirstlane_b32 s5, v0", "[w64] s_wqm_b64 exec, exec"],
        );
        let w = translate(&p, None);
        assert_eq!(count(&w, BUILT_IN, &[23]), 1);
    }

    #[test]
    fn wave64_pixel_programs_keep_the_host_composed_partial_wave_model() {
        for (lines, what) in [
            (super::voted("s_cbranch_execz 1"), "a wave-wide branch"),
            (super::voted("s_cbranch_execnz 1"), "a wave-wide branch"),
            (
                vec!["[w64] v_readfirstlane_b32 s5, v0"],
                "the first active lane",
            ),
            (
                vec![
                    "[w64] v_cmp_lt_u32 vcc, 3, v0",
                    "[w64] s_bcnt1_i32_b64 s4, vcc",
                ],
                "a lane count of a mask",
            ),
        ] {
            // These depend on the wave, but graphics stages already model a host
            // subgroup as a partial console wave. They need no workgroup exchange.
            let (fun, s) = super::wave_ok(&lines);
            assert_eq!(
                crate::shader::structure::wave_dependence(&fun, &s)
                    .unwrap()
                    .what,
                what
            );
            let p = ps_blob(0x100, &lines);
            assert!(io::host_composes_waves(p.record().unwrap()));
            let w32 = io::translate_stage(&p, &[], None, 32).unwrap().words;
            let w64 = io::translate_stage(&p, &[], None, 64).unwrap().words;
            validate(&w32);
            validate(&w64);
            assert_eq!(w32, w64);
            // No ControlBarrier: fragment invocations cannot use workgroup exchanges.
            assert!(!insts(&w32).iter().any(|(op, _)| *op == 224));
            // The corpus report uses the same stage policy as pipeline translation.
            assert!(io::refuse_stage_wave(&fun, &s, 32, p.record().unwrap())
                .unwrap()
                .is_empty());
        }
        // A read proved to be a uniform copy needs no wave64 exchange.
        let p = ps_blob(
            0x100,
            &["v_mov_b32 v0, 0", "[w64] v_readfirstlane_b32 s5, v0"],
        );
        validate(&io::translate_stage(&p, &[], None, 32).unwrap().words);
    }

    #[test]
    fn pixel_readfirstlane_under_wqm_keeps_helpers() {
        let p = ps_blob(
            0x100,
            &["[w64] s_wqm_b64 exec, exec", "v_readfirstlane_b32 s5, v0"],
        );
        let w = translate(&p, None);
        assert_eq!(count(&w, BUILT_IN, &[23]), 0); // no HelperInvocation load
    }

    #[test]
    fn pixel_readfirstlane_under_a_narrowed_wqm_exec_keeps_helpers() {
        // `exec = saved & !exec` after a compare, both built under the WQM state: the lanes are
        // among the quad lanes, helpers included, on the host as on the console
        let p = ps_blob(
            0x100,
            &[
                "[w64] s_wqm_b64 exec, exec",
                "[w64] s_mov_b64 s[2:3], exec",
                "[w64] v_cmpx_eq_u32 0, v0",
                "[w64] s_andn2_b64 exec, s[2:3], exec",
                "v_readfirstlane_b32 s5, v0",
            ],
        );
        let w = translate(&p, None);
        assert_eq!(count(&w, BUILT_IN, &[23]), 0); // no HelperInvocation load
    }

    #[test]
    fn pixel_readfirstlane_of_a_loop_local_value_translates_as_a_copy() {
        let mut lines = vec!["[w64] s_wqm_b64 exec, exec"];
        lines.extend(super::leaving_loop(
            &["v_mov_b32 v9, s4", "[w64] v_readfirstlane_b32 s5, v9"],
            &[],
        ));
        let w = translate(&ps_blob(0x100, &lines), None);
        assert_eq!(count(&w, BUILT_IN, &[23]), 0);
        let wave_ops = |w: &[u32]| {
            insts(w)
                .iter()
                .filter(|(op, _)| matches!(*op, 338 | 339))
                .count()
        };
        assert_eq!(wave_ops(&w), 0); // no BroadcastFirst or Ballot: a copy
                                     // a per-lane source in the same loop is still a first-lane read under a proved state
        let mut lines = vec!["[w64] s_wqm_b64 exec, exec"];
        lines.extend(super::leaving_loop(
            &["[w64] v_readfirstlane_b32 s5, v0"],
            &[],
        ));
        let w = translate(&ps_blob(0x100, &lines), None);
        assert!(wave_ops(&w) > 0);
    }

    #[test]
    fn pixel_readfirstlane_after_restoring_exact_exec_excludes_helpers() {
        let p = ps_blob(
            0x100,
            &[
                "[w64] s_mov_b64 s[2:3], exec",
                "[w64] s_wqm_b64 exec, exec",
                "[w64] s_and_b64 exec, exec, s[2:3]",
                "v_readfirstlane_b32 s5, v0",
            ],
        );
        let w = translate(&p, None);
        assert_eq!(count(&w, BUILT_IN, &[23]), 1);
    }

    #[test]
    fn pixel_readfirstlane_with_unproved_wqm_state_is_refused() {
        let p = ps_blob(
            0x100,
            &[
                "[w64] s_wqm_b64 exec, exec",
                "[w64] s_not_b64 exec, exec",
                "v_readfirstlane_b32 s5, v0",
            ],
        );
        match io::translate_stage(&p, &[], None, 64) {
            Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => {
                assert!(u.op.contains("WQM"), "{}", u.op);
            }
            r => panic!("{:?}", r.map(|t| t.words.len())),
        }
    }

    #[test]
    fn barycentric_group_picks_the_decoration() {
        // SPI_PS_INPUT_ADDR bit: 0 persp sample, 1 center, 2 centroid, 4/5/6 linear
        for (spi, deco) in [
            (0x1, vec![(SAMPLE, true)]),
            (0x4, vec![(CENTROID, true)]),
            (0x20, vec![(NO_PERSPECTIVE, true)]),
            (0x40, vec![(NO_PERSPECTIVE, true), (CENTROID, true)]),
            (0x10, vec![(NO_PERSPECTIVE, true), (SAMPLE, true)]),
        ] {
            let w = translate(&ps_blob(spi, &PS_CODE), None);
            for (d, on) in deco {
                assert_eq!(count(&w, d, &[]) == 1, on, "spi {spi:#x} decoration {d}");
            }
        }
    }

    #[test]
    fn barycentrics_used_other_than_by_interp_require_the_feature() {
        let p = ps_blob(0x2, &["v_add_f32 v8, v0, v1"]);
        let host = super::super::Host {
            fragment_barycentric: false,
            ..super::super::Host::default()
        };
        match io::translate_stage_on(&p, &[], None, 64, host) {
            Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => {
                assert_eq!(u.chunk, 8);
                assert!(u.op.contains("fragmentShaderBarycentric"));
            }
            r => panic!("{:?}", r.map(|t| t.words.len())),
        }
        let w = translate(&p, None);
        assert_eq!(
            count(&w, BUILT_IN, &[spirv::BuiltIn::BaryCoordKHR as u32]),
            1
        );
    }

    #[test]
    fn linking_matches_semantics_not_numbers() {
        let (vs, ps) = (vs_blob(), ps_blob(0x2, &PS_CODE));
        let l = io::link(&vs, &ps);
        // the VS's param 0 is COLOR0 (the PS's attr 1), param 1 TEXCOORD0 (attr 0); param 2
        // (NORMAL0) feeds nothing; the PS's attr 2 (FOG0) has no VS output
        assert_eq!(l.params, [(0, 1), (1, 0)].into_iter().collect());
        assert_eq!(
            l.attrs,
            [(0, Some(0)), (1, Some(1)), (2, None)]
                .into_iter()
                .collect()
        );
        let (v, p) = io::translate_pair(&vs, &ps, &[], 64).unwrap();
        let (v, p) = (v.words, p.words);
        validate(&v);
        validate(&p);
        // both stages carry the shared locations: the VS exports param 0 (v4, v5) at 1
        assert_eq!(count(&v, LOCATION, &[1]), 1);
        assert_eq!(count(&p, LOCATION, &[1]), 1);
    }

    #[test]
    fn an_unmatched_pixel_input_reads_its_default() {
        let ps = ps_blob(0x2, &PS_CODE);
        // no vertex output has COLOR0: attr 1 is not an input any more
        let l = Link {
            params: Default::default(),
            attrs: [(0, Some(0)), (1, None)].into_iter().collect(),
            ..Default::default()
        };
        let w = translate(&ps, Some(&l));
        assert_eq!(count(&w, FLAT, &[]), 0);
        assert_eq!(count(&w, LOCATION, &[1]), 0);
        // attr 0 and the target
        assert_eq!(count(&w, LOCATION, &[0]), 2);
    }

    #[test]
    fn export_patch_selects_the_raw_32_bit_variant() {
        // the default payload patches dword 9 with six distinctive dwords in variant 9
        let p = blob(false, &[0; 80], sigs(), sigs(), |_, _| {});
        let rec = p.record().unwrap();
        let c = io::stage_code(&p, rec);
        assert_eq!(c[36..40], 0x100u32.to_le_bytes());
        assert_eq!(c[56..60], 0x105u32.to_le_bytes());
        assert_eq!(c[32..36], [0; 4]);
    }

    // -----------------------------------------------------------------------------------
    // Resources (chunk 9a)

    /// A VS around `lines`, which export position from v8 / v9; `tweak` edits the payload.
    fn vs_with(lines: &[&str], tweak: impl FnOnce(&mut [u8])) -> ParsedShader {
        blob(
            true,
            &prog(lines),
            sig(&[("POSITION", 0, 0, 1, 0xf)]),
            sigs(),
            |p, _| tweak(p),
        )
    }

    /// The layout of the synthetic record: one table in user SGPR s8 (instead of the default
    /// root descriptor pair s8, s9).
    fn one_table(p: &mut [u8]) {
        put32(p, 0x210, 3);
        put32(p, 0x218, 1);
    }

    fn ps_tables(lines: &[&str]) -> ParsedShader {
        ps_blob_with(0, lines, one_table)
    }

    /// The `(chunk, op)` a stage is refused with.
    fn refused(p: &ParsedShader) -> (u8, String) {
        match io::translate_stage(p, &[], None, 64) {
            Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => (u.chunk, u.op),
            r => panic!("{:?}", r.map(|t| t.words.len())),
        }
    }

    /// Instructions `op` of a module.
    pub(super) fn count_op(w: &[u32], op: u32) -> usize {
        insts(w).iter().filter(|i| i.0 == op).count()
    }

    /// `OpLoad`s with `Aligned n`: the 64-bit ones read the root block's addresses.
    fn aligned_loads(w: &[u32], n: u32) -> usize {
        insts(w)
            .iter()
            .filter(|(op, o)| *op == 61 && o.len() == 5 && o[3] == 2 && o[4] == n)
            .count()
    }

    const OP_SAMPLED_IMAGE: u32 = 86;
    const OP_SAMPLE_IMPLICIT: u32 = 87;
    const OP_SAMPLE_EXPLICIT: u32 = 88;
    const OP_IMAGE_GATHER: u32 = 96;
    const OP_STORE: u32 = 62;
    const DESCRIPTOR_SET: u32 = 34;
    const BINDING: u32 = 33;

    const VS_EXPORT: [&str; 3] = [
        "v_mov_b32 v8, 1.0",
        "v_mov_b32 v9, 0.5",
        "exp pos0, v8, v9, v8, v9 done",
    ];

    fn vs_lines(body: &[&'static str]) -> Vec<&'static str> {
        body.iter().chain(VS_EXPORT.iter()).copied().collect()
    }

    #[test]
    fn constant_buffer_from_a_table_is_read_through_the_view_table() {
        let lines = vs_lines(&[
            "s_mov_b32 s9, 0",
            "s_load_dwordx4 s[0:3], s[8:9], 0x0",
            "s_buffer_load_dword s4, s[0:3], 0x10",
            "s_buffer_load_dwordx4 s[4:7], s[0:3], 0x20",
        ]);
        let w = translate(&vs_with(&lines, one_table), None);
        assert_eq!(entry_model(&w), 0);
        // table_base[8] once for the descriptor, view_table once per buffer load
        assert_eq!(aligned_loads(&w, 8), 3);
        // the root block: user_data[32], table_base[32], view_table, table_reach[32],
        // user_high[30]
        assert!(insts(&w).iter().any(|(op, o)| *op == 30 && o.len() == 6));
    }

    #[test]
    fn dynamic_offsets_of_a_table_and_of_a_buffer() {
        // the table address gets a value computed from memory; the buffer offset is an SGPR
        let lines = vs_lines(&[
            "s_mov_b32 s9, 0",
            "s_load_dwordx4 s[0:3], s[8:9], 0x0",
            "s_buffer_load_dword s4, s[0:3], 0x10",
            "s_lshl_b32 s10, s4, 5",
            "s_add_u32 s8, s8, s10",
            "s_load_dwordx4 s[12:15], s[8:9], 0x40",
            "s_buffer_load_dword s5, s[12:15], 0x10",
            "s_buffer_load_dword s5, s[0:3], s10",
        ]);
        let w = translate(&vs_with(&lines, one_table), None);
        // two table slots, three buffer reads
        assert_eq!(aligned_loads(&w, 8), 2 + 3);
    }

    #[test]
    fn buffer_built_from_a_root_descriptor_is_decoded_at_run_time() {
        // `s0 = s8; s1 = s9 | 0x10000; s2 = -1; s3 = flags`: base from s8 / s9, stride 1
        let lines = vs_lines(&[
            "s_mov_b32 s0, s8",
            "s_or_b32 s1, s9, 0x10000",
            "s_mov_b32 s2, -1",
            "s_mov_b32 s3, 0x11014fac",
            "s_mov_b32 s4, 0",
            "v_mov_b32 v1, 0",
            "v_mov_b32 v2, 0",
            "buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen",
            "buffer_load_dword v4, v1, s[0:3], 0 idxen offset:8",
            "buffer_load_dword v4, v[1:2], s[0:3], s4 idxen offen",
            "buffer_store_dword v4, v1, s[0:3], 0 offen",
        ]);
        let w = translate(&vs_with(&lines, |_| {}), None);
        // the root block is only read for the user dwords: no table, no view table
        assert_eq!(aligned_loads(&w, 8), 0);
        // the stores of the guarded loads' result, and the one store the program does
        assert!(count_op(&w, OP_STORE) >= 6);
    }

    #[test]
    fn addresses_read_from_memory_are_flagged() {
        // a root descriptor's address is user data: translated by the backend
        let user = vs_lines(&["s_load_dwordx4 s[0:3], s[8:9], 0x0"]);
        let t = translate_full(&vs_with(&user, |_| {}), None);
        assert!(!t.memory_addresses && !t.images);
        let built = vs_lines(&[
            "s_mov_b32 s0, s8",
            "s_or_b32 s1, s9, 0x10000",
            "s_mov_b32 s2, -1",
            "s_mov_b32 s3, 0x11014fac",
            "v_mov_b32 v1, 0",
            "buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen",
        ]);
        assert!(!translate_full(&vs_with(&built, |_| {}), None).memory_addresses);
        // a pointer stored in a buffer reaches the GPU as it was stored
        let chased = vs_lines(&[
            "s_load_dwordx2 s[4:5], s[8:9], 0x0",
            "s_load_dwordx4 s[12:15], s[4:5], 0x0",
        ]);
        assert!(translate_full(&vs_with(&chased, |_| {}), None).memory_addresses);
    }

    #[test]
    fn raw_scalar_load_reads_a_root_descriptor_address() {
        let lines = vs_lines(&["s_load_dwordx4 s[0:3], s[8:9], 0x0"]);
        let w = translate(&vs_with(&lines, |_| {}), None);
        assert_eq!(aligned_loads(&w, 8), 0);
        // four dwords loaded from the address the two user dwords make, and the root block
        assert_eq!(count_op(&w, 120), 4 + 1); // OpConvertUToPtr
    }

    /// The vector registers a sample reads and the exports read.
    const VREGS: [&str; 7] = [
        "v_mov_b32 v1, 0",
        "v_mov_b32 v2, 1.0",
        "v_mov_b32 v3, 0.5",
        "v_mov_b32 v4, 0",
        "v_mov_b32 v5, 0",
        "v_mov_b32 v6, 0",
        "v_mov_b32 v7, 0",
    ];

    /// The T# from a table slot (s8 + 0x20) and the S# as four constants.
    const TEX_CONST_SAMPLER: [&str; 6] = [
        "s_mov_b32 s9, 0",
        "s_load_dwordx8 s[0:7], s[8:9], 0x20",
        "s_movk_i32 s12, 0x400",
        "s_mov_b32 s13, 0xc00000",
        "s_mov_b32 s14, 0x18f00000",
        "s_mov_b32 s15, 0",
    ];

    const SAMPLE_2D: &str =
        "image_sample v[4:7], v[2:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D";

    /// `pre`, the vector registers, `then`, and a render target export.
    fn ps_after(pre: &[&'static str], then: &[&'static str]) -> Vec<&'static str> {
        let mut l = pre.to_vec();
        l.extend(VREGS);
        l.extend(then);
        l.push("exp mrt0, v4, v5, v6, v7 done");
        l
    }

    #[test]
    fn a_pixel_image_load_without_an_origin_uses_the_record_when_images_are_written() {
        let pre = [
            "v_mov_b32 v0, 0",
            "s_mov_b32 s9, 0",
            "s_lshl_b32 s10, s8, 5",
            "s_add_u32 s8, s8, s10",
            "s_load_dwordx8 s[0:7], s[8:9], 0x0",
        ];
        let load = "image_load v[8:11], v[0:1], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D unorm";
        // no write in the program: the load is an SRV fetch
        let t = translate_full(
            &ps_tables(&ps_after(&[], &[&pre[..], &[load]].concat())),
            None,
        );
        assert_eq!(count_op(&t.words, OP_IMAGE_FETCH), 2); // binding 0 and its unsigned twin
                                                           // a write somewhere: the slot may be the UAV
        let mut with_store = pre.to_vec();
        with_store.extend([
            "s_add_u32 s2, s8, s10",
            "s_mov_b32 s3, 0",
            "s_load_dwordx8 s[16:23], s[2:3], 0x20",
        ]);
        let store =
            "image_store v[8:11], [v0, v1, v6], s[16:23] dmask:0xf dim:SQ_RSRC_IMG_3D unorm";
        let t = translate_full(
            &ps_tables(&ps_after(&[], &[&with_store[..], &[load, store]].concat())),
            None,
        );
        assert_eq!(count_op(&t.words, OP_IMAGE_FETCH), 2); // binding 0 and its unsigned twin
        assert_eq!(count_op(&t.words, OP_IMAGE_READ), 3); // one per numeric class of the view
        assert_eq!(count_op(&t.words, OP_IMAGE_WRITE), 3);
    }

    #[test]
    fn a_descriptor_word_spilled_to_a_vgpr_lane_is_still_the_descriptor() {
        let mut pre = TEX_CONST_SAMPLER.to_vec();
        pre.extend(["v_writelane_b32 v20, s0, 0", "v_readlane_b32 s0, v20, 0"]);
        let t = translate_full(&ps_tables(&ps_after(&pre, &[SAMPLE_2D])), None);
        assert_eq!(count_op(&t.words, OP_SAMPLE_IMPLICIT), 1);
        // a slot that also holds a word of user data on another path: the read joins both
        // and reads the word as a number
        let mut pre = TEX_CONST_SAMPLER.to_vec();
        pre.extend([
            "v_writelane_b32 v20, s0, 0",
            "s_cmp_eq_u32 s8, 0",
            "s_cbranch_scc0 2",
            "v_writelane_b32 v20, s8, 0",
            "v_readlane_b32 s0, v20, 0",
        ]);
        let (chunk, op) = refused(&ps_tables(&ps_after(&pre, &[SAMPLE_2D])));
        assert_eq!(chunk, 9);
        assert!(op.contains("used as numbers"), "{op}");
    }

    #[test]
    fn a_spill_lane_reused_for_a_number_after_the_descriptor_is_read_back_is_no_number_read() {
        // Only the writes that reach a read count: the lane rewritten with a number after
        // the descriptor came back is read as that number, not as the descriptor's word.
        let mut pre = TEX_CONST_SAMPLER.to_vec();
        pre.extend([
            "v_writelane_b32 v20, s0, 0",
            "v_writelane_b32 v20, s1, 1",
            "v_readlane_b32 s0, v20, 0",
            "v_readlane_b32 s1, v20, 1",
        ]);
        let then = [
            SAMPLE_2D,
            "v_writelane_b32 v20, s8, 0",
            "v_readlane_b32 s10, v20, 0",
            "v_mov_b32 v4, s10",
        ];
        let t = translate_full(&ps_tables(&ps_after(&pre, &then)), None);
        assert_eq!(count_op(&t.words, OP_SAMPLE_IMPLICIT), 1);
    }

    #[test]
    fn a_t_sharp_depth_read_as_sixteen_bits_is_the_view_record() {
        let mut pre = TEX_CONST_SAMPLER.to_vec();
        pre.push("s_and_b32 s10, s4, 0xffff");
        let t = translate_full(
            &ps_tables(&ps_after(&pre, &[SAMPLE_2D, "v_mov_b32 v4, s10"])),
            None,
        );
        assert_eq!(count_op(&t.words, OP_SAMPLE_IMPLICIT), 1);
    }

    #[test]
    fn image_get_lod_queries_the_level_of_the_sampled_image() {
        const OP_IMAGE_QUERY_LOD: u32 = 105;
        for sample in [
            "image_get_lod v[4:5], v[2:3], s[0:7], s[12:15] dmask:0x3 dim:SQ_RSRC_IMG_2D",
            "image_get_lod v[4:5], v[1:3], s[0:7], s[12:15] dmask:0x3 dim:SQ_RSRC_IMG_2D_ARRAY",
            "image_get_lod v4, v[2:3], s[0:7], s[12:15] dmask:0x2 dim:SQ_RSRC_IMG_2D",
        ] {
            let t = translate_full(&ps_tables(&ps_after(&TEX_CONST_SAMPLER, &[sample])), None);
            let q = insts(&t.words);
            let q: Vec<_> = q
                .iter()
                .filter(|(op, _)| *op == OP_IMAGE_QUERY_LOD)
                .collect();
            assert_eq!(q.len(), 1, "{sample}");
            // the coordinate is a 2-vector: an array's layer is not part of it
            let coord = q[0].1[3];
            let ty = insts(&t.words)
                .into_iter()
                .find(|(op, o)| *op != 54 && o.get(1) == Some(&coord))
                .map(|(_, o)| o[0])
                .unwrap();
            let vec = insts(&t.words)
                .into_iter()
                .find(|(op, o)| *op == 23 && o[0] == ty)
                .map(|(_, o)| o[2]);
            assert_eq!(vec, Some(2), "{sample}");
        }
        // implicit derivatives: not in a vertex stage
        let mut lines = TEX_CONST_SAMPLER.to_vec();
        lines.extend(VREGS);
        lines.push("image_get_lod v[4:5], v[2:3], s[0:7], s[12:15] dmask:0x3 dim:SQ_RSRC_IMG_2D");
        lines.extend(VS_EXPORT);
        let (chunk, op) = refused(&vs_with(&lines, one_table));
        assert_eq!(chunk, 9);
        assert!(op.contains("vertex stage"), "{op}");
    }

    #[test]
    fn image_get_resinfo_queries_the_size_and_levels_of_the_sampled_image() {
        const OP_SIZE_LOD: u32 = 103;
        const OP_SIZE: u32 = 104;
        const OP_LEVELS: u32 = 106;
        // (form, components the size query returns): the extents past the dimension's own read
        // 1; a 1D texture is a 2D image of one row, whose height is not read
        for (line, comps) in [
            (
                "image_get_resinfo v[4:7], v1, s[0:7] dmask:0xf dim:SQ_RSRC_IMG_1D",
                2,
            ),
            (
                "image_get_resinfo v[4:7], v1, s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D",
                2,
            ),
            (
                "image_get_resinfo v[4:7], v1, s[0:7] dmask:0xf dim:SQ_RSRC_IMG_3D",
                3,
            ),
            (
                "image_get_resinfo v[4:6], v1, s[0:7] dmask:0xb dim:SQ_RSRC_IMG_CUBE",
                2,
            ),
            (
                "image_get_resinfo v[4:7], v1, s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY",
                3,
            ),
            (
                "image_get_resinfo v[4:6], v1, s[0:7] dmask:0xb dim:SQ_RSRC_IMG_2D",
                2,
            ),
            (
                "image_get_resinfo v4, v1, s[0:7] dmask:0x8 dim:SQ_RSRC_IMG_2D",
                2,
            ),
        ] {
            let t = translate_full(
                &ps_tables(&ps_after(&TEX_CONST_SAMPLER[..2], &[line])),
                None,
            );
            let all = insts(&t.words);
            // per sampled binding (0 and its unsigned twin 5), one size at the (clamped)
            // level and one level count; no level-less size
            assert_eq!(count_op(&t.words, OP_SIZE_LOD), 2, "{line}");
            assert_eq!(count_op(&t.words, OP_LEVELS), 2, "{line}");
            assert_eq!(count_op(&t.words, OP_SIZE), 0, "{line}");
            let ty = all.iter().find(|(op, _)| *op == OP_SIZE_LOD).unwrap().1[0];
            let vec = all
                .iter()
                .find(|(op, o)| *op == 23 && o[0] == ty)
                .map(|(_, o)| o[2])
                .unwrap_or(1);
            assert_eq!(vec, comps, "{line}");
            // the level is clamped to the image's last one
            assert!(
                all.iter().any(|(op, o)| *op == 12 && o.get(3) == Some(&45)),
                "{line}: no SClamp"
            );
        }
    }

    #[test]
    fn image_get_resinfo_refuses_a_cube_read_through_its_third_channel() {
        let line = "image_get_resinfo v[4:7], v1, s[0:7] dmask:0xf dim:SQ_RSRC_IMG_CUBE";
        let (_, op) = refused(&ps_tables(&ps_after(&TEX_CONST_SAMPLER[..2], &[line])));
        assert!(op.contains("cube array"), "{op}");
    }

    #[test]
    fn image_get_resinfo_on_a_slot_of_unknown_kind_reads_the_record() {
        const OP_SIZE_LOD: u32 = 103;
        const OP_SIZE: u32 = 104;
        let pre = [
            "v_mov_b32 v0, 0",
            "s_mov_b32 s9, 0",
            "s_lshl_b32 s10, s8, 5",
            "s_add_u32 s8, s8, s10",
            "s_load_dwordx8 s[0:7], s[8:9], 0x0",
        ];
        let load = "image_load v[8:11], v[0:1], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D unorm";
        let query = "image_get_resinfo v[4:5], v1, s[0:7] dmask:0x3 dim:SQ_RSRC_IMG_2D";
        // no write in the program: the slot is an SRV
        let t = translate_full(
            &ps_tables(&ps_after(&[], &[&pre[..], &[query]].concat())),
            None,
        );
        // from binding 0 and its unsigned twin
        assert_eq!(count_op(&t.words, OP_SIZE_LOD), 2);
        assert_eq!(count_op(&t.words, OP_SIZE), 0);
        // a write somewhere: the slot may be the UAV, so both are queried by the record's tag
        let mut with_store = pre.to_vec();
        with_store.extend([
            "s_add_u32 s2, s8, s10",
            "s_mov_b32 s3, 0",
            "s_load_dwordx8 s[16:23], s[2:3], 0x20",
        ]);
        let store =
            "image_store v[8:11], [v0, v1, v6], s[16:23] dmask:0xf dim:SQ_RSRC_IMG_3D unorm";
        let t = translate_full(
            &ps_tables(&ps_after(
                &[],
                &[&with_store[..], &[load, query, store]].concat(),
            )),
            None,
        );
        assert_eq!(count_op(&t.words, OP_SIZE_LOD), 2);
        assert_eq!(count_op(&t.words, OP_SIZE), 1);
    }

    #[test]
    fn image_sample_with_a_loaded_texture_and_a_constant_sampler() {
        let t = translate_full(
            &ps_tables(&ps_after(&TEX_CONST_SAMPLER, &[SAMPLE_2D])),
            None,
        );
        let w = &t.words;
        assert_eq!(count_op(w, OP_SAMPLE_IMPLICIT), 1);
        assert_eq!(count_op(w, OP_SAMPLED_IMAGE), 1);
        // the sampled images at set 0, binding 0; the static sampler at set 1, binding 0
        assert_eq!(count(w, DESCRIPTOR_SET, &[0]), 1);
        assert_eq!(count(w, DESCRIPTOR_SET, &[1]), 1);
        assert_eq!(count(w, BINDING, &[0]), 2);
        assert_eq!(
            t.samplers,
            [SamplerDesc::from_words([0x400, 0xc0_0000, 0x18f0_0000, 0])]
        );
        assert_eq!(t.samplers[0].max_anisotropy(), 4);
    }

    #[test]
    fn sample_forms_and_dimensions() {
        for (sample, explicit) in [
            (
                "image_sample v[4:5], v[2:3], s[0:7], s[12:15] dmask:0x5 dim:SQ_RSRC_IMG_2D",
                false,
            ),
            (
                "image_sample_l v[4:7], v[2:4], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D",
                true,
            ),
            (
                "image_sample_lz v[4:7], v[2:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D",
                true,
            ),
            (
                "image_sample_lz v[4:7], v[1:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_CUBE",
                true,
            ),
            (
                "image_sample v[4:7], v[1:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY",
                false,
            ),
        ] {
            let w = translate(&ps_tables(&ps_after(&TEX_CONST_SAMPLER, &[sample])), None);
            assert_eq!(count_op(&w, OP_SAMPLE_EXPLICIT) == 1, explicit, "{sample}");
            assert_eq!(count_op(&w, OP_SAMPLE_IMPLICIT) == 1, !explicit, "{sample}");
        }
    }

    #[test]
    fn image_gather4_lz_gathers_one_component_of_a_2d_footprint() {
        for (gather, component) in [
            ("image_gather4_lz v[4:7], v[2:3], s[0:7], s[12:15] dmask:0x2 dim:SQ_RSRC_IMG_2D", 1),
            ("image_gather4_lz v[4:7], v[1:3], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY", 0),
            ("image_gather4_lz v[4:7], v[1:3], s[0:7], s[12:15] dmask:0x8 dim:SQ_RSRC_IMG_CUBE", 3),
        ] {
            let w = translate(&ps_tables(&ps_after(&TEX_CONST_SAMPLER, &[gather])), None);
            assert_eq!(count_op(&w, OP_IMAGE_GATHER), 1, "{gather}");
            assert_eq!(count_op(&w, OP_SAMPLE_IMPLICIT), 0, "{gather}");
            assert_eq!(count_op(&w, OP_SAMPLE_EXPLICIT), 0, "{gather}");
            // the component is the last operand, a constant of the dmask bit's index
            let at = insts(&w).into_iter().find(|(op, _)| *op == OP_IMAGE_GATHER).unwrap().1;
            let k = *at.last().unwrap();
            assert!(
                insts(&w).iter().any(|(op, o)| *op == 43 && o[1] == k && o[2] == component),
                "{gather}"
            );
        }
    }

    #[test]
    fn image_gather4_l_fetches_the_footprint_at_the_level() {
        for gather in [
            "image_gather4_l v[4:7], v[1:3], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D",
            "image_gather4_l v[4:7], v[1:4], s[0:7], s[12:15] dmask:0x2 dim:SQ_RSRC_IMG_2D_ARRAY",
            "image_gather4_l v[4:5], v[1:2], s[0:7], s[12:15] dmask:0x8 dim:SQ_RSRC_IMG_2D a16 d16",
            // any offset, a runtime one included: it moves the fetched texels
            "image_gather4_l_o v[4:7], v[1:4], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D",
        ] {
            // spirv-val runs in `translate`
            let w = translate(&ps_tables(&ps_after(&clamped("0x492"), &[gather])), None);
            assert_eq!(count_op(&w, OP_IMAGE_GATHER), 0, "{gather}");
            assert_eq!(count_op(&w, 95), 4, "{gather}"); // OpImageFetch
            assert_eq!(count_op(&w, 103), 1, "{gather}"); // OpImageQuerySizeLod
        }
        let cube =
            "image_gather4_l v[4:7], v[1:4], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_CUBE";
        let (_, op) = refused(&ps_tables(&ps_after(&clamped("0x492"), &[cube])));
        assert!(op.contains("on dimension 3"), "{op}");
        // the fetches clamp to the edge and scale normalized coordinates: a constant S# that
        // wraps (word 0 0x400) or reads unnormalized coordinates (bit 15) is refused
        let gather =
            "image_gather4_l v[4:7], v[1:3], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D";
        for word0 in ["0x400", "0x8492"] {
            let (_, op) = refused(&ps_tables(&ps_after(&clamped(word0), &[gather])));
            assert!(op.contains("does not clamp to the edge"), "{word0}: {op}");
        }
        // a constant S# that clamps to the border (a depth pyramid's out-of-range texels) is
        // accepted: the four fetches clamp to the level and each texel that was outside reads
        // the border colour, which a gather of the edge does not
        let edge = translate(&ps_tables(&ps_after(&clamped("0x492"), &[gather])), None);
        for word0 in ["0x1b6", "0x1b6/white"] {
            let w = translate(&ps_tables(&ps_after(&clamped(word0), &[gather])), None);
            assert_eq!(count_op(&w, 95), 4, "{word0}"); // OpImageFetch
            assert_eq!(count_op(&w, 169) - count_op(&edge, 169), 4, "{word0}"); // OpSelect
        }
        // opaque white reads 1.0 where black reads 0.0
        let consts = |w: &[u32]| {
            insts(w)
                .into_iter()
                .filter(|(op, o)| *op == 43 && o.len() == 3 && f32::from_bits(o[2]) == 1.0)
                .count()
        };
        let white = translate(
            &ps_tables(&ps_after(&clamped("0x1b6/white"), &[gather])),
            None,
        );
        let black = translate(&ps_tables(&ps_after(&clamped("0x1b6"), &[gather])), None);
        assert!(consts(&white) >= consts(&black));
        // a border colour that is a table entry is not known here
        let (_, op) = refused(&ps_tables(&ps_after(&clamped("0x1b6/table"), &[gather])));
        assert!(op.contains("does not clamp to the edge"), "{op}");
        // a table S# is not known at translation: accepted, assumed to clamp
        let table = [
            "s_mov_b32 s9, 0",
            "s_load_dwordx8 s[0:7], s[8:9], 0x20",
            "s_load_dwordx4 s[12:15], s[8:9], 0x40",
        ];
        let w = translate(&ps_tables(&ps_after(&table, &[gather])), None);
        assert_eq!(count_op(&w, 95), 4); // OpImageFetch
    }

    /// The constant sampler of `TEX_CONST_SAMPLER` with word 0 `word0`.
    fn clamped(word0: &'static str) -> [&'static str; 6] {
        let mut l = TEX_CONST_SAMPLER;
        l[2] = match word0 {
            "0x400" => "s_movk_i32 s12, 0x400",
            "0x492" => "s_movk_i32 s12, 0x492",
            // clamp to the border on U and V (6), Z too
            "0x1b6" | "0x1b6/white" | "0x1b6/table" => "s_movk_i32 s12, 0x1b6",
            _ => "s_movk_i32 s12, 0x8492",
        };
        l[5] = match word0 {
            "0x1b6/white" => "s_mov_b32 s15, 0x80000000",
            "0x1b6/table" => "s_mov_b32 s15, 0xc0000000",
            _ => l[5],
        };
        l
    }

    #[test]
    fn image_gather4_lz_o_keeps_signed_offsets_separate_from_coordinates() {
        for gather in [
            "image_gather4_lz_o v[4:7], v[1:3], s[0:7], s[12:15] dmask:0x2 dim:SQ_RSRC_IMG_2D",
            "image_gather4_lz_o v[4:7], [v1, v2, v3], s[0:7], s[12:15] dmask:0x4 dim:SQ_RSRC_IMG_2D",
            "image_gather4_lz_o v[4:7], v[1:4], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY",
            "image_gather4_lz_o v[4:5], v[1:2], s[0:7], s[12:15] dmask:0x8 dim:SQ_RSRC_IMG_2D a16 d16",
        ] {
            for (mov, xy) in [
                ("v_mov_b32 v1, 0x3e01", [1, -2]),
                ("v_mov_b32 v1, 0x738", [-8, 7]),
            ] {
                let words = translate(&ps_tables(&ps_after(&TEX_CONST_SAMPLER, &[mov, gather])), None);
                let insts = insts(&words);
                let g = &insts.iter().find(|(op, _)| *op == OP_IMAGE_GATHER).unwrap().1;
                assert_eq!(g[5], 8); // ConstOffset
                let off = &insts.iter().find(|(op, o)| *op == 44 && o[1] == g[6]).unwrap().1;
                for (id, expected) in off[2..].iter().zip(xy) {
                    let k = &insts.iter().find(|(op, o)| *op == 43 && o[1] == *id).unwrap().1;
                    assert_eq!(k[2], expected as u32);
                    assert!(insts.iter().any(|(op, o)| *op == 21 && *o == [k[0], 32, 1]));
                }
                assert!(!insts.iter().any(|(op, o)| *op == 17 && o[0] == 25));
            }
        }
    }

    #[test]
    fn a_copied_constant_gather_offset_is_followed() {
        let gather =
            "image_gather4_lz_o v[4:7], v[1:3], s[0:7], s[12:15] dmask:0x2 dim:SQ_RSRC_IMG_2D";
        let words = translate(
            &ps_tables(&ps_after(
                &TEX_CONST_SAMPLER,
                &["v_mov_b32 v2, 0x3e01", "v_mov_b32 v1, v2", gather],
            )),
            None,
        );
        assert_eq!(count_op(&words, OP_IMAGE_GATHER), 1);
    }

    #[test]
    fn gather_offsets_that_need_more_support_stay_refused_by_name() {
        let gather =
            "image_gather4_lz_o v[4:7], v[1:3], s[0:7], s[12:15] dmask:0x2 dim:SQ_RSRC_IMG_2D";
        for (body, reason) in [
            (vec!["v_mov_b32 v1, 8", gather], "outside -8..7"),
            (vec!["v_mov_b32 v1, s8", gather], "nonconstant texel offset"),
            (vec!["v_mov_b32 v1, 0x3e01", "image_gather4_lz_o v[4:7], v[1:4], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_CUBE"], "on dimension 3"),
        ] {
            let (_, op) = refused(&ps_tables(&ps_after(&TEX_CONST_SAMPLER, &body)));
            assert!(op.contains("image_gather4_lz_o") && op.contains(reason), "{op}");
        }
    }

    #[test]
    fn a_partial_exec_write_before_a_gather_is_refused() {
        let lines = [
            "s_mov_b32 exec_lo, 0",
            "v_mov_b32 v1, 0x3e01",
            "s_mov_b32 exec_lo, -1",
            "image_gather4_lz_o v[4:7], v[1:3], s[0:7], s[12:15] dmask:0x2 dim:SQ_RSRC_IMG_2D",
        ];
        let p = ps_tables(&ps_after(&TEX_CONST_SAMPLER, &lines));
        let error = io::translate_stage(&p, &[], None, 64)
            .unwrap_err()
            .to_string();
        assert!(error.contains("incoherent wave64 mask pair"), "{error}");
    }

    /// Whether `value` is what the register variable named `name` holds: loaded from it, or
    /// (once loads are forwarded within a block) stored to it.
    pub(super) fn is_register_value(ops: &[(u32, Vec<u32>)], value: u32, name: &str) -> bool {
        let words = super::super::builder::string_words(name);
        let named = |var: u32| {
            ops.iter()
                .any(|(op, a)| *op == 5 && a[0] == var && a[1..] == words)
        };
        ops.iter().any(|(op, a)| match *op {
            61 => a[1] == value && named(a[2]), // OpLoad
            62 => a[1] == value && named(a[0]), // OpStore
            _ => false,
        })
    }

    #[test]
    fn biased_samples_keep_the_f32_bias_before_the_coordinate_body() {
        for sample in [
            "image_sample_b v[4:7], v[1:2], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_1D",
            "image_sample_b v[4:7], v[1:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D",
            "image_sample_b v[4:7], v[1:4], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_3D",
            "image_sample_b v[4:7], v[1:4], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_CUBE",
            "image_sample_b v[4:7], v[1:4], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY",
            "image_sample_b v[4:7], v[1:2], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D a16",
            "image_sample_b v[4:5], v[1:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D d16",
        ] {
            let t = translate_full(&ps_tables(&ps_after(&TEX_CONST_SAMPLER, &[sample])), None);
            let ops = insts(&t.words);
            let samples: Vec<_> = ops
                .iter()
                .filter(|(op, _)| *op == OP_SAMPLE_IMPLICIT)
                .collect();
            assert_eq!(samples.len(), 1, "{sample}");
            let args = &samples[0].1;
            assert_eq!(args.len(), 6, "{sample}");
            assert_eq!(args[4], 1); // ImageOperands Bias
                                    // Bias must be a bitcast of the whole first dword (v1), including with a16.
            let bias = ops
                .iter()
                .find(|(op, a)| *op == 124 && a[1] == args[5])
                .unwrap()
                .1[2];
            assert!(is_register_value(&ops, bias, "v1"), "{sample}");
            assert_eq!(count_op(&t.words, OP_SAMPLE_EXPLICIT), 0);
            assert_eq!(
                glsl_ops(&t.words, 62),
                if sample.ends_with("a16") { 2 } else { 0 }
            );
        }
        let sample = "image_sample_b v[4:7], v[1:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D";
        let mut lines = TEX_CONST_SAMPLER.to_vec();
        lines.extend(VREGS);
        lines.push(sample);
        lines.extend(VS_EXPORT);
        assert!(refused(&vs_with(&lines, one_table))
            .1
            .contains("vertex stage"));
        let sample =
            "image_sample_b v[4:7], v[1:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm";
        assert!(
            refused(&ps_tables(&ps_after(&TEX_CONST_SAMPLER, &[sample])))
                .1
                .contains("unorm")
        );
        let pre = [
            "s_mov_b32 s9, 0",
            "s_load_dwordx8 s[0:7], s[8:9], 0x20",
            "s_load_dwordx4 s[12:15], s[8:9], 0x40",
        ];
        translate_full(
            &ps_tables(&ps_after(
                &pre,
                &["image_sample_b v[4:7], v[2:4], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D"],
            )),
            None,
        );
    }

    #[test]
    fn image_sample_d_samples_with_explicit_gradients() {
        for sample in [
            "image_sample_d v[4:7], v[2:7], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D",
            "image_sample_d v[4:7], v[1:7], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY",
            "image_sample_d v[4:7], v[2:4], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_1D",
        ] {
            let w = translate(&ps_tables(&ps_after(&TEX_CONST_SAMPLER, &[sample])), None);
            assert_eq!(count_op(&w, OP_SAMPLE_IMPLICIT), 0, "{sample}");
            let at = insts(&w)
                .into_iter()
                .filter(|(op, _)| *op == OP_SAMPLE_EXPLICIT)
                .collect::<Vec<_>>();
            assert_eq!(at.len(), 1, "{sample}");
            // result type, result, image, coordinate, ImageOperands Grad, dx, dy
            assert_eq!(at[0].1.len(), 7, "{sample}");
            assert_eq!(at[0].1[4], 4, "{sample}");
        }
    }

    #[test]
    fn image_sample_d_on_a_cube_takes_face_space_gradients() {
        // dsdx, dtdx, dsdy, dtdy, then s, t, face
        for (sample, dref) in [
            (
                "image_sample_d v[4:7], v[1:7], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_CUBE",
                false,
            ),
            (
                "image_sample_c_d v4, v[0:7], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_CUBE",
                true,
            ),
        ] {
            let mut pre = TEX_CONST_SAMPLER.to_vec();
            pre.push("v_mov_b32 v0, 0");
            let w = translate(&ps_tables(&ps_after(&pre, &[sample])), None);
            assert_eq!(count_op(&w, OP_SAMPLE_IMPLICIT), 0, "{sample}");
            let at = insts(&w)
                .into_iter()
                .filter(|(op, _)| *op == if dref { 90 } else { OP_SAMPLE_EXPLICIT })
                .collect::<Vec<_>>();
            assert_eq!(at.len(), 1, "{sample}");
            // result type, result, image, coordinate, [reference,] Grad, dx, dy
            assert_eq!(at[0].1.len(), 7 + usize::from(dref), "{sample}");
            assert_eq!(at[0].1[4 + usize::from(dref)], 4, "{sample}");
        }
        // The values: a cube direction is built from the face coordinates; a gradient's version
        // is built the same way without the 1.5 offset (it is a change, not a position). So
        // against a plain cube sample, the gradient sample adds two directions of 2 FMul each
        // and no FSub (a wrong offset adds some), and mirrors the face selection per direction
        // (a wrong sign or a missing delta changes these counts).
        let ops = |sample: &'static str| {
            let mut pre = TEX_CONST_SAMPLER.to_vec();
            pre.push("v_mov_b32 v0, 0");
            let w = translate(&ps_tables(&ps_after(&pre, &[sample])), None);
            [131, 133, 127, 169, 129].map(|op| count_op(&w, op))
        };
        let plain =
            ops("image_sample_lz v[4:7], v[1:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_CUBE");
        let grad =
            ops("image_sample_d v[4:7], v[1:7], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_CUBE");
        // two delta directions: 2 FMul, 3 FNegate and 15 Select each, no FSub, no FAdd
        assert_eq!(
            grad,
            [
                plain[0],
                plain[1] + 4,
                plain[2] + 6,
                plain[3] + 30,
                plain[4]
            ]
        );
        // an offset needs a 3D image's third component the hardware does not have
        let (_, op) = refused(&ps_tables(&ps_after(
            &[&TEX_CONST_SAMPLER[..], &["v_mov_b32 v0, 0"]].concat(),
            &["image_sample_d_o v[4:7], v[0:7], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_CUBE"],
        )));
        assert!(op.contains("on dimension 3"), "{op}");
    }

    const OP_SAMPLE_DREF_EXPLICIT: u32 = 90;

    /// `OpExtInst`s of GLSL.std.450 instruction `n`.
    fn glsl_ops(w: &[u32], n: u32) -> usize {
        insts(w)
            .iter()
            .filter(|(op, o)| *op == 12 && o[3] == n)
            .count()
    }

    #[test]
    fn image_sample_c_lz_compares_at_level_0() {
        for sample in [
            "image_sample_c_lz v4, v[1:3], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D",
            "image_sample_c_lz v4, v[1:4], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_CUBE",
            "image_sample_c_lz v4, v[1:4], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY",
            "image_sample_c_lz v4, v[1:2], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D a16",
            "image_sample_c_lz v4, v[1:3], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D d16",
        ] {
            let t = translate_full(&ps_tables(&ps_after(&TEX_CONST_SAMPLER, &[sample])), None);
            let at = insts(&t.words)
                .into_iter()
                .filter(|(op, _)| *op == OP_SAMPLE_DREF_EXPLICIT)
                .collect::<Vec<_>>();
            assert_eq!(at.len(), 1, "{sample}");
            // result type, result, image, coordinate, reference, ImageOperands Lod, level
            assert_eq!(at[0].1.len(), 7, "{sample}");
            assert_eq!(at[0].1[5], 2, "{sample}");
            assert_eq!(count_op(&t.words, OP_SAMPLE_EXPLICIT), 0, "{sample}");
            // the constant S# is a comparison sampler
            assert_eq!(t.samplers.len(), 1, "{sample}");
            assert!(t.samplers[0].depth, "{sample}");
            // a16: one dword of two f16 coordinates, each unpacked; d16: the result packed
            let a16 = sample.ends_with("a16");
            assert_eq!(glsl_ops(&t.words, 62), if a16 { 2 } else { 0 }, "{sample}");
            assert_eq!(
                glsl_ops(&t.words, 58) == 1,
                sample.ends_with("d16"),
                "{sample}"
            );
        }
    }

    #[test]
    fn one_s_sharp_for_a_sample_and_a_depth_compare_makes_two_samplers() {
        let both = [
            SAMPLE_2D,
            "image_sample_c_lz v4, v[1:3], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D",
        ];
        let t = translate_full(&ps_tables(&ps_after(&TEX_CONST_SAMPLER, &both)), None);
        assert_eq!(t.samplers.len(), 2);
        assert_eq!(
            t.samplers.iter().map(|d| d.depth).collect::<Vec<_>>(),
            [false, true]
        );
    }

    #[test]
    fn image_sample_c_lz_with_several_channels_or_a_3d_image_is_refused() {
        for (sample, what) in [
            (
                "image_sample_c_lz v[4:5], v[1:3], s[0:7], s[12:15] dmask:0x3 dim:SQ_RSRC_IMG_2D",
                "dmask 0x3",
            ),
            (
                "image_sample_c_lz v4, v[1:4], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_3D",
                "dimension 2",
            ),
        ] {
            let (_, op) = refused(&ps_tables(&ps_after(&TEX_CONST_SAMPLER, &[sample])));
            assert!(op.contains(what), "{sample}: {op}");
        }
    }

    #[test]
    fn a16_coordinates_and_d16_results_of_explicit_samples() {
        // (line, f16 address dwords unpacked, packed result dwords)
        for (sample, unpacks, packs) in [
            ("image_sample_lz v[4:7], v2, s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D a16", 2, 0),
            ("image_sample_lz v[4:7], v[2:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_CUBE a16", 3, 0),
            ("image_sample_lz v[4:5], v[2:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D d16", 0, 2),
            ("image_sample_lz v[4:5], v2, s[0:7], s[12:15] dmask:0x7 dim:SQ_RSRC_IMG_2D a16 d16", 2, 2),
            // x, y | slice, level
            ("image_sample_l v[4:7], v[2:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY a16", 4, 0),
            // the gradients keep a dword each
            ("image_sample_d v[4:7], v[2:6], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D a16", 2, 0),
        ] {
            let w = translate(&ps_tables(&ps_after(&TEX_CONST_SAMPLER, &[sample])), None);
            assert_eq!(count_op(&w, OP_SAMPLE_EXPLICIT), 1, "{sample}");
            assert_eq!(glsl_ops(&w, 62), unpacks, "{sample}");
            assert_eq!(glsl_ops(&w, 58), packs, "{sample}");
        }
    }

    #[test]
    fn a_loaded_sampler_indexes_the_sampler_array() {
        let lines = ps_after(
            &[
                "s_mov_b32 s9, 0",
                "s_load_dwordx8 s[0:7], s[8:9], 0x20",
                "s_load_dwordx4 s[12:15], s[8:9], 0x40",
            ],
            &[SAMPLE_2D],
        );
        let t = translate_full(&ps_tables(&lines), None);
        // no static sampler; the array is at set 0, binding 2
        assert!(t.samplers.is_empty());
        assert_eq!(count(&t.words, BINDING, &[2]), 1);
        assert_eq!(count(&t.words, DESCRIPTOR_SET, &[1]), 0);
    }

    #[test]
    fn a_depth_compare_reads_the_comparison_variants_of_the_heap_samplers() {
        let pre = [
            "s_mov_b32 s9, 0",
            "s_load_dwordx8 s[0:7], s[8:9], 0x20",
            "s_load_dwordx4 s[12:15], s[8:9], 0x40",
        ];
        let c_lz = "image_sample_c_lz v4, v[1:3], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D";
        // a depth compare alone: binding 4 only
        let t = translate_full(&ps_tables(&ps_after(&pre, &[c_lz])), None);
        assert!(t.samplers.is_empty());
        assert_eq!(count(&t.words, BINDING, &[4]), 1);
        assert_eq!(count(&t.words, BINDING, &[2]), 0);
        // both kinds of sample through one heap sampler: one array each
        let t = translate_full(&ps_tables(&ps_after(&pre, &[SAMPLE_2D, c_lz])), None);
        assert_eq!(count(&t.words, BINDING, &[2]), 1);
        assert_eq!(count(&t.words, BINDING, &[4]), 1);
        assert_eq!(count_op(&t.words, OP_SAMPLE_DREF_EXPLICIT), 1);
        assert_eq!(
            count_op(&t.words, OP_SAMPLE_EXPLICIT) + count_op(&t.words, OP_SAMPLE_IMPLICIT),
            1
        );
    }

    #[test]
    fn a_texture_that_is_not_loaded_is_refused() {
        // with the default layout s8 / s9 is a root descriptor: the T# is raw memory
        let mut pre = TEX_CONST_SAMPLER.to_vec();
        pre[0] = "s_mov_b32 s9, 0";
        let p = ps_blob_with(0, &ps_after(&pre, &[SAMPLE_2D]), |_| {});
        let (chunk, op) = refused(&p);
        assert_eq!(chunk, 9);
        assert!(op.contains("not loaded from a table"), "{op}");
    }

    #[test]
    fn a_sampler_word_built_by_a_bit_reversal_is_constant() {
        // the compiler writes a high-bit S# word as the reversal of an inline constant
        let mut pre = TEX_CONST_SAMPLER.to_vec();
        pre[4] = "s_brev_b32 s14, 40";
        let t = translate_full(&ps_tables(&ps_after(&pre, &[SAMPLE_2D])), None);
        assert_eq!(
            t.samplers,
            [SamplerDesc::from_words([0x400, 0xc0_0000, 0x1400_0000, 0])]
        );
        // the 64-bit form reverses the pair: the low word is the reversed high one
        let mut pre = TEX_CONST_SAMPLER.to_vec();
        pre[4] = "s_mov_b32 s15, 0";
        pre[5] = "s_brev_b64 s[14:15], 40";
        let t = translate_full(&ps_tables(&ps_after(&pre, &[SAMPLE_2D])), None);
        assert_eq!(
            t.samplers,
            [SamplerDesc::from_words([0x400, 0xc0_0000, 0, 0x1400_0000])]
        );
    }

    #[test]
    fn a_sampler_neither_constant_nor_loaded_is_refused() {
        let mut pre = TEX_CONST_SAMPLER.to_vec();
        pre[2] = "s_mov_b32 s12, s8"; // a word of user data
        let (chunk, op) = refused(&ps_tables(&ps_after(&pre, &[SAMPLE_2D])));
        assert_eq!(chunk, 9);
        assert!(op.contains("neither constant nor loaded"), "{op}");
    }

    #[test]
    fn a_loop_carried_descriptor_index_stays_symbolic() {
        let lines = vs_lines(&[
            "s_mov_b32 s9, 0",
            "s_load_dwordx4 s[0:3], s[8:9], 0x0",
            "s_mov_b32 s10, s8",
            // s0's loop phi refers back through two copies, not directly to itself.
            "s_mov_b32 s12, s0",
            "s_mov_b32 s0, s12",
            "s_buffer_load_dword s4, s[0:3], 0x10",
            "s_sub_u32 s10, s10, 1",
            "s_cmp_lg_u32 s10, 0",
            "s_cbranch_scc1 65529",
        ]);
        let t = translate_full(&vs_with(&lines, one_table), None);
        // The loop still executes and the buffer is read through the view table.
        assert_eq!(count_op(&t.words, 246), 1); // OpLoopMerge
        assert!(aligned_loads(&t.words, 8) >= 1);
    }

    #[test]
    fn a_loop_carried_spilled_descriptor_index_stays_symbolic() {
        let lines = vs_lines(&[
            "s_mov_b32 s9, 0",
            "s_load_dwordx4 s[0:3], s[8:9], 0x0",
            "s_mov_b32 s10, s8",
            "v_writelane_b32 v20, s0, 0",
            "v_readlane_b32 s0, v20, 0",
            "s_buffer_load_dword s4, s[0:3], 0x10",
            "v_writelane_b32 v20, s0, 0",
            "s_sub_u32 s10, s10, 1",
            "s_cmp_lg_u32 s10, 0",
            "s_cbranch_scc1 65527",
        ]);
        let t = translate_full(&vs_with(&lines, one_table), None);
        assert_eq!(count_op(&t.words, 246), 1); // OpLoopMerge
        assert!(aligned_loads(&t.words, 8) >= 1);
    }

    #[test]
    fn loop_carried_buffer_indices_that_mix_with_numbers_become_numeric_v_sharps() {
        // A V# joined with words the program computed is not an index any more: its load
        // gives the whole V# of the view record, and the join is a buffer built from words.
        for number in ["s_mov_b32 s12, s8", "s_mov_b32 s12, 0"] {
            let lines = vs_lines(&[
                "s_mov_b32 s9, 0",
                "s_load_dwordx4 s[0:3], s[8:9], 0x0",
                "s_mov_b32 s10, s8",
                "s_mov_b32 s12, s0",
                "s_cmp_eq_u32 s10, 0",
                "s_cbranch_scc0 1",
                number,
                "s_mov_b32 s0, s12",
                "s_buffer_load_dword s4, s[0:3], 0x10",
                "s_sub_u32 s10, s10, 1",
                "s_cmp_lg_u32 s10, 0",
                "s_cbranch_scc1 65526",
            ]);
            let t = translate_full(&vs_with(&lines, one_table), None);
            assert!(
                !t.memory_addresses,
                "{number}: the base is a device address"
            );
        }
        // an image descriptor in the same position keeps its opaque words refused
        let (chunk, op) = refused(&ps_tables(&ps_after(
            &TEX_CONST_SAMPLER,
            &[SAMPLE_2D, "s_mov_b32 s10, s0", "v_mov_b32 v4, s10"],
        )));
        assert_eq!(chunk, 9);
        assert!(op.contains("word 0 (BASE_ADDRESS)"), "{op}");
    }

    #[test]
    fn an_image_descriptor_register_reused_for_a_number_is_not_a_number_read_of_the_view() {
        // The descriptor's registers join a value the code computed on the other path, and
        // the number read after the join is that value: the base address of the view is not
        // observable, so its edge needs no reconstruction.
        let join = |other: &'static str, after: &[&'static str]| {
            let mut then = vec![
                SAMPLE_2D,
                "s_mov_b32 s10, s8",
                "s_cmp_eq_u32 s10, 0",
                "s_cbranch_scc0 1",
                other,
            ];
            then.extend_from_slice(after);
            ps_after(&TEX_CONST_SAMPLER, &then)
        };
        let word0 = ["s_mov_b32 s10, s0", "v_mov_b32 v4, s10"];
        let t = translate_full(&ps_tables(&join("s_add_u32 s0, s8, 4", &word0)), None);
        assert!(!t.memory_addresses);
        // the joined register is no index: sampling with it is still refused
        let (chunk, op) = refused(&ps_tables(&join("s_add_u32 s0, s8, 4", &[SAMPLE_2D])));
        assert_eq!(chunk, 9);
        assert!(op.contains("used as numbers"), "{op}");
        // A constant on the other edge is no computed value: phi(word 0, 0) compared with
        // zero is a null-descriptor test of the view, which keeps its whole demand.
        let null_test = [
            "s_cmp_lg_u32 s0, 0",
            "s_cselect_b32 s10, 1, 0",
            "v_mov_b32 v4, s10",
        ];
        for after in [&word0[..], &null_test[..]] {
            let (chunk, op) = refused(&ps_tables(&join("s_mov_b32 s0, 0", after)));
            assert_eq!(chunk, 9);
            assert!(op.contains("word 0 (BASE_ADDRESS)"), "{op}");
        }
        // T# word 4 (DEPTH, BASE_ARRAY) is rebuilt from the view record: its bits keep their
        // demand through the join and the program still translates.
        let depth = ["s_and_b32 s10, s4, 0x1fff", "v_mov_b32 v4, s10"];
        let t = translate_full(&ps_tables(&join("s_add_u32 s4, s8, 4", &depth)), None);
        assert!(!t.memory_addresses);
        let rest = ["s_and_b32 s10, s4, 0xffffe000", "v_mov_b32 v4, s10"];
        let t = translate_full(&ps_tables(&join("s_add_u32 s4, s8, 4", &rest)), None);
        assert!(!t.memory_addresses);
    }

    #[test]
    fn image_descriptor_words_used_as_numbers_are_refused() {
        let (chunk, op) = refused(&ps_tables(&ps_after(
            &TEX_CONST_SAMPLER,
            &[SAMPLE_2D, "s_and_b32 s10, s0, 0x1fff", "v_mov_b32 v4, s10"],
        )));
        assert_eq!(chunk, 9);
        assert!(op.contains("used as numbers"), "{op}");
        assert!(op.contains("word 0 (BASE_ADDRESS)"), "{op}");
        assert!(op.contains("s_load_dwordx8 at +"), "{op}");
        assert!(op.contains("requested field is not reconstructed"), "{op}");
    }

    #[test]
    fn a_buffer_v_sharp_used_as_numbers_comes_whole_from_its_view_record() {
        let program = |used: &'static str| {
            vs_with(
                &vs_lines(&[
                    "s_mov_b32 s9, 0",
                    "s_load_dwordx4 s[0:3], s[8:9], 0x0",
                    "s_buffer_load_dword s4, s[0:3], 0x10",
                    used,
                    "v_mov_b32 v4, s10",
                    "exp pos0, v4, v4, v4, v4 done",
                ]),
                one_table,
            )
        };
        let none = translate_full(&program("s_mov_b32 s10, 0"), None);
        // every opaque field: base low and high, a flag bit, the format, a dynamic mask
        for used in [
            "s_mov_b32 s10, s0",
            "s_and_b32 s10, s1, 0xffff",
            "s_lshr_b32 s10, s1, 30",
            "s_mov_b32 s10, s3",
            "s_and_b32 s10, s3, 0xfff",
            "s_and_b32 s10, s1, s8",
        ] {
            let t = translate_full(&program(used), None);
            assert!(!t.memory_addresses, "{used}");
            // the record's kind, address, stride, size, selectors and format are read
            assert!(
                count_op(&t.words, 61) >= count_op(&none.words, 61) + 6,
                "{used}"
            );
        }
    }

    #[test]
    fn the_record_count_of_a_loaded_buffer_comes_from_its_view_record() {
        let program = |used: &'static str| {
            vs_with(
                &vs_lines(&[
                    "s_mov_b32 s9, 0",
                    "s_load_dwordx4 s[0:3], s[8:9], 0x0",
                    "s_buffer_load_dword s4, s[0:3], 0x10",
                    used,
                    "v_mov_b32 v4, s10",
                    "exp pos0, v4, v4, v4, v4 done",
                ]),
                one_table,
            )
        };
        let t = translate_full(&program("s_lshr_b32 s10, s2, 4"), None);
        let none = translate_full(&program("s_mov_b32 s10, 0"), None);
        // the record's kind, size and stride, and size / stride rounded up
        assert!(count_op(&t.words, 61) >= count_op(&none.words, 61) + 3);
        assert!(count_op(&t.words, 134) >= 1); // OpUDiv
    }

    #[test]
    fn a_size_only_buffer_query_reads_the_guarded_bound_range() {
        // A buffer length query has no memory instruction consuming its V#.
        let program = |used: &[&'static str]| {
            let mut lines = vec!["s_mov_b32 s9, 0", "s_load_dwordx4 s[0:3], s[8:9], 0x0"];
            lines.extend_from_slice(used);
            lines.push("exp pos0, v4, v4, v4, v4 done");
            vs_with(&lines, one_table)
        };
        let query = translate_full(
            &program(&["s_lshr_b32 s10, s2, 4", "v_mov_b32 v4, s10"]),
            None,
        );
        let unused = translate_full(&program(&["v_mov_b32 v4, 0"]), None);
        // num_records reads kind, size and stride, then rounds up size / stride.
        assert!(count_op(&query.words, 61) >= count_op(&unused.words, 61) + 3);
        assert!(count_op(&query.words, 134) >= 1); // OpUDiv
    }

    #[test]
    fn size_words_of_a_loaded_texture_come_from_its_view_record() {
        let program = |used: &[&'static str]| {
            let mut then = vec!["s_mov_b32 s9, 0", "s_load_dwordx8 s[0:7], s[8:9], 0x0"];
            then.extend([
                "s_movk_i32 s12, 0x400",
                "s_mov_b32 s13, 0xc00000",
                "s_mov_b32 s14, 0x18f00000",
                "s_mov_b32 s15, 0",
            ]);
            then.extend(VREGS);
            then.push(
                "image_sample_lz v[4:7], v[2:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D",
            );
            then.extend(used);
            then.extend([
                "v_mov_b32 v4, s10",
                "v_mov_b32 v5, s11",
                "v_mov_b32 v6, s12",
                "exp pos0, v4, v5, v6, v4 done",
            ]);
            vs_with(&vs_lines(&then), one_table)
        };
        let used = [
            "s_lshr_b32 s10, s1, 30",
            "s_lshl_b32 s11, s2, 2",
            "s_bfe_u32 s12, s3, 0x4000c",
        ];
        let loads = |p: &ParsedShader| count_op(&translate_full(p, None).words, 61);
        // the index, then the record's kind and words 1 to 4
        let none = ["s_mov_b32 s10, 0", "s_mov_b32 s11, 0", "s_mov_b32 s12, 0"];
        assert!(loads(&program(&used)) >= loads(&program(&none)) + 4);
        // word 5 of the descriptor is not provided
        let (chunk, op) = refused(&program(&[
            "s_bfe_u32 s10, s5, 0x40004",
            "v_mov_b32 v4, s10",
            "exp pos0, v4, v4, v4, v4 done",
            "s_mov_b32 s11, 0",
            "s_mov_b32 s12, 0",
        ]));
        assert_eq!(chunk, 9);
        assert!(op.contains("used as numbers"), "{op}");
    }

    #[test]
    fn a_size_only_texture_query_reads_guarded_view_metadata() {
        // No image instruction consumes this T#: GetDimensions can stand alone.
        let program = |used: &[&'static str], dynamic: bool| {
            let mut pre = vec!["s_mov_b32 s9, 0"];
            if dynamic {
                pre.extend(["s_lshl_b32 s10, s8, 5", "s_add_u32 s8, s8, s10"]);
            }
            pre.push("s_load_dwordx8 s[0:7], s[8:9], 0x20");
            ps_tables(&ps_after(&pre, used))
        };
        for dynamic in [false, true] {
            let query = translate_full(
                &program(
                    &[
                        "s_lshr_b32 s10, s1, 30",
                        "s_lshl_b32 s11, s2, 2",
                        "s_bfe_u32 s12, s3, 0x4000c",
                        "v_mov_b32 v4, s10",
                        "v_mov_b32 v5, s11",
                        "v_mov_b32 v6, s12",
                    ],
                    dynamic,
                ),
                None,
            );
            let unused = translate_full(&program(&[], dynamic), None);
            // Image-kind guard plus words 1..3; no sampled/storage image binding.
            assert!(count_op(&query.words, 61) >= count_op(&unused.words, 61) + 4);
            assert_eq!(count_op(&query.words, 25), 0); // OpTypeImage
            assert!(count_op(&query.words, 169) >= count_op(&unused.words, 169) + 3);
        }
        for used in [
            "s_mov_b32 s10, s0",
            "s_bfe_u32 s10, s1, 0x90014",
            "s_and_b32 s10, s3, 0xfff",
            "s_bfe_u32 s10, s5, 0x40004",
        ] {
            let (_, op) = refused(&program(&[used, "v_mov_b32 v4, s10"], true));
            assert!(op.contains("used as numbers"), "{op}");
        }
    }

    #[test]
    fn loaded_buffer_fields_survive_copies_joins_and_spills() {
        let cases: &[&[&str]] = &[
            &["s_bfe_u32 s10, s1, 0xe0010"],
            &["s_mov_b32 s5, s1", "s_bfe_u32 s10, s5, 0xe0010"],
            &["s_mov_b64 s[4:5], s[0:1]", "s_bfe_u32 s10, s5, 0xe0010"],
            &["s_lshr_b32 s10, s1, 16", "s_and_b32 s10, s10, 0x3fff"],
            &[
                "v_mov_b32 v6, s1",
                "v_readfirstlane_b32 s5, v6",
                "s_bfe_u32 s10, s5, 0xe0010",
            ],
            &[
                "s_cmp_eq_u32 s8, 0",
                "s_cbranch_scc0 1",
                "s_mov_b32 s1, 0",
                "s_bfe_u32 s10, s1, 0xe0010",
            ],
            &[
                "v_writelane_b32 v20, s1, 0",
                "v_readlane_b32 s5, v20, 0",
                "s_bfe_u32 s10, s5, 0xe0010",
            ],
            &[
                "v_writelane_b32 v20, 0, 0",
                "v_writelane_b32 v20, s1, 0",
                "v_readlane_b32 s5, v20, 0",
                "s_bfe_u32 s10, s5, 0xe0010",
            ],
            &["s_and_b32 s10, s3, 0x100"],
            &[
                "s_cmp_eq_u32 s8, 0",
                "s_cbranch_scc0 1",
                "s_mov_b32 s3, 0",
                "s_and_b32 s10, s3, 0x100",
            ],
            // Every unknown bit is forced to one, so even the entire result is exact.
            &["s_or_b32 s10, s1, 0xc000ffff"],
        ];
        for case in cases {
            let mut lines = vec![
                "s_mov_b32 s9, 0",
                "s_load_dwordx4 s[0:3], s[8:9], 0x0",
                "s_buffer_load_dword s4, s[0:3], 0x10",
            ];
            lines.extend_from_slice(case);
            lines.extend(["v_mov_b32 v4, s10", "exp pos0, v4, v4, v4, v4 done"]);
            let t = io::translate_stage(&vs_with(&lines, one_table), &[], None, 64)
                .unwrap_or_else(|e| panic!("{case:?}: {e}"));
            validate(&t.words);
            assert!(count_op(&t.words, 196) >= 1, "{case:?}"); // OpShiftLeftLogical
        }
    }

    #[test]
    fn unsupported_numeric_fields_name_the_word_and_field() {
        for (used, word, field) in [
            ("s_mov_b32 s10, s0", "word 0", "BASE_ADDRESS"),
            ("s_and_b32 s10, s1, 0xffff", "word 1", "BASE_ADDRESS_HI"),
            ("s_bfe_u32 s10, s1, 0x90014", "word 1", "FORMAT"),
        ] {
            let p = ps_tables(&ps_after(
                &TEX_CONST_SAMPLER,
                &[SAMPLE_2D, used, "v_mov_b32 v4, s10"],
            ));
            let (chunk, op) = refused(&p);
            assert_eq!(chunk, 9);
            for text in [word, field, "table s5+0x0"] {
                if !op.contains(text) {
                    // the sampled image's table SGPR depends on the fixture
                    assert!(text.starts_with("table"), "{op}");
                }
            }
        }
        for (used, word, field) in [
            ("s_bfe_u32 s10, s1, 0x90014", "word 1", "FORMAT"),
            ("s_and_b32 s10, s3, 0xfff", "word 3", "DST_SEL"),
            ("s_and_b32 s10, s0, 0x1fff", "word 0", "BASE_ADDRESS"),
            ("s_bfe_u32 s10, s5, 0x40004", "word 5", "MAX_MIP"),
        ] {
            let p = ps_tables(&ps_after(
                &TEX_CONST_SAMPLER,
                &[SAMPLE_2D, used, "v_mov_b32 v4, s10"],
            ));
            let (_, op) = refused(&p);
            for text in [word, field] {
                assert!(op.contains(text), "{op}");
            }
        }
    }

    #[test]
    fn sampler_words_and_unproven_descriptor_kinds_are_not_buffer_fields() {
        let pre = [
            "s_mov_b32 s9, 0",
            "s_load_dwordx8 s[0:7], s[8:9], 0x20",
            "s_load_dwordx4 s[12:15], s[8:9], 0x40",
        ];
        let (_, op) = refused(&ps_tables(&ps_after(
            &pre,
            &[
                SAMPLE_2D,
                "s_bfe_u32 s10, s14, 0xe0010",
                "v_mov_b32 v4, s10",
            ],
        )));
        assert!(
            op.contains("word 2 (sampler LOD_BIAS/filter fields)"),
            "{op}"
        );
        let (_, op) = refused(&vs_with(
            &[
                "s_mov_b32 s9, 0",
                "s_load_dwordx4 s[0:3], s[8:9], 0x0",
                "s_bfe_u32 s10, s1, 0xe0010",
                "v_mov_b32 v4, s10",
                "exp pos0, v4, v4, v4, v4 done",
            ],
            one_table,
        ));
        assert!(op.contains("word 1 (STRIDE)"), "{op}");
        assert!(op.contains("descriptor kind not proven"), "{op}");
        // A numeric word cannot replace the opaque index of a descriptor operand.
        let (_, op) = refused(&vs_with(
            &[
                "s_mov_b32 s9, 0",
                "s_load_dwordx4 s[0:3], s[8:9], 0x0",
                "s_mov_b32 s0, s1",
                "s_buffer_load_dword s4, s[0:3], 0x10",
            ],
            one_table,
        ));
        assert!(
            op.contains("word 1") && op.contains("BASE_ADDRESS_HI"),
            "{op}"
        );
    }

    #[test]
    fn scalar_conditions_also_demand_opaque_descriptor_bits() {
        // a buffer's condition reads its V# whole, from the view record
        translate_full(
            &vs_with(
                &[
                    "s_mov_b32 s9, 0",
                    "s_load_dwordx4 s[0:3], s[8:9], 0x0",
                    "s_buffer_load_dword s4, s[0:3], 0x10",
                    "s_mov_b32 s10, 1",
                    "s_and_b32 s5, s3, 0x7f000",
                    "s_cbranch_scc0 1",
                    "s_mov_b32 s10, 0",
                    "v_mov_b32 v4, s10",
                    "exp pos0, v4, v4, v4, v4 done",
                ],
                one_table,
            ),
            None,
        );
        // an image's, whose words are not all in its record, is refused
        let (_, op) = refused(&ps_tables(&ps_after(
            &TEX_CONST_SAMPLER,
            &[
                SAMPLE_2D,
                "s_and_b32 s10, s0, 0x1fff",
                "s_cbranch_scc0 1",
                "s_mov_b32 s10, 0",
                "v_mov_b32 v4, s10",
            ],
        )));
        assert!(op.contains("word 0"), "{op}");
        // A wholly unused copy of the native address does not expose the registry index.
        translate_full(
            &vs_with(
                &vs_lines(&[
                    "s_mov_b32 s9, 0",
                    "s_load_dwordx4 s[0:3], s[8:9], 0x0",
                    "s_mov_b32 s10, s0",
                ]),
                one_table,
            ),
            None,
        );
    }

    #[test]
    fn implicit_lod_sampling_is_refused_in_a_vertex_stage() {
        let mut lines = TEX_CONST_SAMPLER.to_vec();
        lines.extend(VREGS);
        lines.push(SAMPLE_2D);
        lines.extend(VS_EXPORT);
        let (chunk, op) = refused(&vs_with(&lines, one_table));
        assert_eq!(chunk, 9);
        assert!(op.contains("vertex stage"), "{op}");
    }

    #[test]
    fn a_pair_shares_one_deduplicated_list_of_static_samplers() {
        let lz = "image_sample_lz v[4:7], v[2:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D";
        let vs_with_sampler = |s12: &'static str| {
            let mut l = TEX_CONST_SAMPLER.to_vec();
            l[2] = s12;
            l.extend(VREGS);
            l.push(lz);
            l.extend(VS_EXPORT);
            vs_with(&l, one_table)
        };
        let ps = ps_tables(&ps_after(&TEX_CONST_SAMPLER, &[SAMPLE_2D]));
        // different samplers: the VS's is binding 0, the PS's is renumbered to 1
        let vs = vs_with_sampler("s_movk_i32 s12, 0x500");
        let (v, p) = io::translate_pair(&vs, &ps, &[], 64).unwrap();
        assert_eq!(v.samplers.len(), 2);
        assert_eq!(p.samplers, v.samplers);
        assert_eq!(
            v.samplers[1],
            SamplerDesc::from_words([0x400, 0xc0_0000, 0x18f0_0000, 0])
        );
        validate(&v.words);
        validate(&p.words);
        assert_eq!(count(&v.words, BINDING, &[0]), 2);
        assert_eq!(count(&p.words, BINDING, &[0]), 1, "only the textures");
        assert_eq!(
            count(&p.words, BINDING, &[1]),
            1,
            "the PS's sampler is renumbered"
        );
        // the same sampler in both: one entry, no renumbering
        let vs = vs_with_sampler("s_movk_i32 s12, 0x400");
        let (v, p) = io::translate_pair(&vs, &ps, &[], 64).unwrap();
        assert_eq!(v.samplers.len(), 1);
        assert_eq!(p.samplers, v.samplers);
        assert_eq!(count(&p.words, BINDING, &[0]), 2);
    }

    #[test]
    fn chunk_9b_operations_stay_unsupported_by_name() {
        for (line, name) in [
            ("global_load_dword v4, v[2:3], off", "global_load_dword"),
            (
                "image_sample v[4:8], v[2:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D tfe",
                "tfe",
            ),
        ] {
            let pre = [
                "s_mov_b32 s9, 0",
                "s_load_dwordx8 s[0:7], s[8:9], 0x20",
                "s_load_dwordx4 s[12:15], s[8:9], 0x40",
            ];
            let lines = ps_after(&pre, &[line]);
            let (chunk, op) = refused(&ps_tables(&lines));
            assert_eq!(chunk, 9, "{line}");
            assert!(op.contains(name), "{line}: {op}");
        }
    }

    /// A pixel stage of either console wave size on either host width, or its refusal.
    fn ps_lane(wave32: bool, body: &[&'static str], host: u32) -> Result<Vec<u32>, String> {
        let lo: &'static str = if wave32 {
            "v_mbcnt_lo_u32_b32 v9, -1, 0"
        } else {
            "[w64] v_mbcnt_lo_u32_b32 v9, -1, 0"
        };
        let mut then = vec![lo];
        then.extend(body);
        let flags = if wave32 { 0xa0020 } else { 0xa0000 };
        let p = ps_blob_with(0, &ps_after(&[], &then), |p| put32(p, PS_AT + 0x14, flags));
        match io::translate_stage(&p, &[], None, host) {
            Ok(t) => {
                validate(&t.words);
                Ok(t.words)
            }
            Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => Err(u.op),
            Err(e) => panic!("{e}"),
        }
    }

    const LANE_HI: &str = "[w64] v_mbcnt_hi_u32_b32 v9, -1, v9";

    #[test]
    fn pixel_lane_index_read_for_its_quad_place_comes_from_the_position() {
        // the 2x2 dither of a filter tap: (constant + lane), then bit 0 and bit 1
        let tap = [
            "v_add_nc_u32 v9, 5, v9",
            "v_and_b32 v4, 1, v9",
            "v_lshrrev_b32 v5, 1, v9",
            "v_and_b32 v5, 1, v5",
            "v_bfe_u32 v6, v9, 1, 1",
        ];
        for wave32 in [true, false] {
            let mut body = if wave32 { vec![] } else { vec![LANE_HI] };
            body.extend(tap);
            for host in [32, 64] {
                let w = ps_lane(wave32, &body, host).unwrap();
                // FragCoord (15) and no host lane number (41)
                assert_eq!(count(&w, BUILT_IN, &[15]), 1);
                assert_eq!(count(&w, BUILT_IN, &[41]), 0);
            }
        }
    }

    #[test]
    fn pixel_lane_index_read_for_more_than_its_quad_place_stays_refused() {
        let wider: [&[&'static str]; 4] = [
            &["v_and_b32 v4, 7, v9"],
            &["v_lshrrev_b32 v5, 2, v9"],
            &["v_bfe_u32 v6, v9, 1, 2"],
            &["v_mov_b32 v7, v9"],
        ];
        for wave32 in [true, false] {
            for read in wider {
                let mut body = if wave32 { vec![] } else { vec![LANE_HI] };
                body.extend(read);
                let op = ps_lane(wave32, &body, 64).unwrap_err();
                assert!(op.contains("lane index"), "{read:?}: {op}");
            }
        }
        // a wave64 low half alone stops at 32
        let op = ps_lane(false, &["v_and_b32 v4, 1, v9"], 64).unwrap_err();
        assert!(op.contains("lane index"), "{op}");
    }

    #[test]
    fn pixel_discard_demotes_the_lane() {
        // the structure test's discard: v_cmpx ; s_andn2 live, live, exec ; branch to an
        // `exp null done` exit; FragCoord.x / .y stand in for v0 / v1
        let words = [
            0xbe820a7eu32,
            0x7c220300,
            0x8a827e02,
            0xbf840003,
            0xbefe0a02,
            0x7e0402f2,
            0xbf810000,
            0xf8000890,
            0x00000000,
            0xbf810000,
        ];
        let mut bytes = vec![0; 24];
        bytes.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        let p = blob(false, &bytes, sigs(), sigs(), |p, e| {
            put32(p, e + 0x124, 0);
            put32(p, e + 0x134, 0x300);
            put32(p, e + 0x14c, u32::MAX);
        });
        let w = translate(&p, None);
        // OpDemoteToHelperInvocation, and no OpKill
        assert!(insts(&w).iter().any(|(op, _)| *op == 5380));
        assert!(!insts(&w).iter().any(|(op, _)| *op == 252));
    }

    // ---- Compute (chunk 10c): synthetic compute blobs, never game bytes ----

    const CS_AT: usize = 0x1500;

    /// A compute record: `rsrc2`, the group size, the LDS size, the used rows (kind, table
    /// dword, user SGPR) and the user SGPR the one descriptor table sits in (`None`: a root
    /// descriptor pair at s0).
    struct CsSpec {
        rsrc2: u32,
        group: [u32; 3],
        lds: u32,
        flags: u32,
        used: Vec<(u8, u32, u8)>,
        table: Option<u8>,
        /// The user dword of the root descriptor row when there is no table.
        root_at: u8,
        /// The one layout row is `n` root constants at `root_at` instead.
        constants: Option<u32>,
    }

    impl CsSpec {
        fn new(rsrc2: u32, group: [u32; 3]) -> Self {
            Self {
                rsrc2,
                group,
                lds: 0,
                flags: 0xa0000,
                used: Vec::new(),
                table: None,
                root_at: 0,
                constants: None,
            }
        }
    }

    fn cs_blob(lines: &[&str], c: &CsSpec) -> ParsedShader {
        cs_program(&prog(lines), c)
    }

    fn cs_program(code: &[u8], c: &CsSpec) -> ParsedShader {
        let mut p = crate::shader::native::tests::payload_all(false, false, true, false);
        p[CODE_AT..CODE_AT + code.len()].copy_from_slice(code);
        p[CS_AT..CS_AT + 8].copy_from_slice(&(CODE_AT as u64).to_le_bytes());
        p[CS_AT + 8..CS_AT + 16].copy_from_slice(&(code.len() as u64).to_le_bytes());
        put32(&mut p, CS_AT + 0x14, c.flags);
        put32(&mut p, CS_AT + 0x4c, c.lds);
        let e = CS_AT + STAGE;
        put32(&mut p, e + 0x24, c.rsrc2);
        for (k, g) in c.group.iter().enumerate() {
            put32(&mut p, e + 0x28 + 4 * k, *g);
        }
        match c.table {
            // a table in user SGPR s (slot 1)
            Some(s) => {
                put32(&mut p, 0x210, 3);
                put32(&mut p, 0x218, 1);
                p[0x220] = s;
                p[0x221] = 1;
            }
            // the root descriptor pair at s0 (or `root_at`)
            None => p[0x220] = c.root_at,
        }
        if let Some(n) = c.constants {
            put32(&mut p, 0x210, 0);
            put32(&mut p, 0x218, n);
        }
        put32(&mut p, CS_AT + 0x3c, c.used.len() as u32);
        for (k, &(kind, dword, sgpr)) in c.used.iter().enumerate() {
            let at = 0x230 + 20 * k;
            p[at..at + 20].fill(0);
            p[at] = kind;
            p[at + 1] = 3;
            put32(&mut p, at + 4, dword);
            p[at + 16] = 8;
            p[at + 17] = sgpr;
            p[at + 18] = 1;
        }
        let entries = [
            (0x12, vec![0; 16]),
            (XDAT_NATIVE, xbch(&p)),
            (0x07, vec![0; 28]),
        ];
        parse(&container(&[
            (b"SFI0", vec![0; 8]),
            (b"ISG1", sig(&[])),
            (b"OSG1", sig(&[])),
            (b"PSV0", vec![0; 20]),
            (b"DXIL", dxil(5, &entries)),
            (b"PRIV", vec![0; 12]),
        ]))
        .unwrap()
    }

    /// The buffer descriptor a program writes through: s[12:15] built from the root descriptor.
    const CS_BUFFER: [&str; 5] = [
        "s_mov_b32 s12, s0",
        // The V# base is 48 bits and the stride sits above it: drop the high bits of the address
        // (canonical on RADV, where the VAs have bits 48 and up set) before setting the stride 1.
        "s_and_b32 s13, s1, 0xffff",
        "s_or_b32 s13, s13, 0x10000",
        "s_mov_b32 s14, -1",
        "s_mov_b32 s15, 0x11014fac",
    ];

    /// A compute program whose root descriptor is user dword 18, past the 16 user SGPRs: it
    /// reads the descriptor and the constants at user dwords 20, 21 and 40 (past the root
    /// block's first 32) through the address in s[0:1] (high dword masked to 40 bits), and
    /// stores the constants through the descriptor.
    fn cs_spilled_user_data(root_at: u8) -> ParsedShader {
        let lines = [
            "s_and_b32 s3, s1, 0xff",
            "s_mov_b32 s2, s0",
            "s_load_dwordx2 s[4:5], s[2:3], 0x8",
            "s_mov_b32 s9, 0x10",
            "s_load_dwordx2 s[8:9], s[2:3], s9",
            "s_waitcnt lgkmcnt(0)",
            "s_bitset1_b32 s5, 16",
            "s_mov_b32 s6, -1",
            "s_mov_b32 s7, 0x11014fac",
            "s_load_dword s10, s[2:3], 0x60",
            "s_waitcnt lgkmcnt(0)",
            "v_mov_b32 v1, s8",
            "v_mov_b32 v2, s9",
            "v_mov_b32 v3, s10",
            "buffer_store_dwordx3 v[1:3], off, s[4:7], 0",
        ];
        let mut c = CsSpec::new(4 << 1, [1, 1, 1]);
        c.root_at = root_at;
        cs_blob(&lines, &c)
    }

    #[test]
    fn compute_user_data_past_16_is_read_from_the_root_block() {
        let t = translate_full(&cs_spilled_user_data(18), None);
        assert!(!t.memory_addresses);
        // the same loads in a program whose layout fits its SGPRs read memory
        let t0 = translate_full(&cs_spilled_user_data(0), None);
        assert!(t0.memory_addresses);
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // user dwords 0-1 point nowhere: the loads must not go through them
        let user = [
            (0, 0xdead_0000),
            (1, 0xffff),
            (20, 0x1234),
            (21, 0x5678),
            (40, 0x9abc),
        ];
        let (out, _) = g
            .run_stage_out_at(&t.words, [1, 1, 1], 18, &user, &[], &[], 3)
            .unwrap();
        assert_eq!(out, [0x1234, 0x5678, 0x9abc]);
    }

    #[test]
    fn a_table_row_past_16_reads_its_user_dword() {
        let lines = [
            "s_and_b32 s3, s1, 0xff",
            "s_mov_b32 s2, s0",
            "s_load_dwordx2 s[4:5], s[2:3], 0x8",
            "s_waitcnt lgkmcnt(0)",
        ];
        let mut c = CsSpec::new(4 << 1, [1, 1, 1]);
        c.table = Some(18);
        let t = translate_full(&cs_blob(&lines, &c), None);
        assert!(!t.memory_addresses);
    }

    #[test]
    fn an_unaligned_base_increment_stays_within_the_first_spilled_dword() {
        let lines = [
            "s_and_b32 s3, s1, 0xff",
            "s_mov_b32 s2, s0",
            "s_add_u32 s0, s2, 1",
            "s_mov_b32 s2, s0",
            "s_load_dword s10, s[2:3], 0x60",
        ];
        let mut c = CsSpec::new(4 << 1, [1, 1, 1]);
        c.root_at = 18;
        let t = translate_full(&cs_blob(&lines, &c), None);
        assert!(!t.memory_addresses);
    }

    /// 8x4 groups with x and y group ids in s4, s5 and two thread-id VGPRs: stores
    /// `x | y << 8` at index `y * 16 + x` of the root buffer.
    fn cs_ids() -> ParsedShader {
        let mut lines: Vec<&str> = CS_BUFFER.to_vec();
        lines.extend([
            "v_lshl_add_u32 v2, s4, 3, v0",
            "v_lshl_add_u32 v3, s5, 2, v1",
            "v_lshl_add_u32 v5, v3, 4, v2",
            "v_lshlrev_b32 v5, 2, v5",
            "v_lshl_or_b32 v6, v3, 8, v2",
            "buffer_store_dword v6, v5, s[12:15], 0 offen",
        ]);
        cs_blob(
            &lines,
            &CsSpec::new(4 << 1 | 1 << 7 | 1 << 8 | 1 << 11, [8, 4, 1]),
        )
    }

    /// The workgroup's lanes write `100 + lane` to LDS, meet at a barrier and read the mirror
    /// lane's: `out[lane] = 100 + 63 - lane`.
    fn cs_lds_mirror() -> ParsedShader {
        let mut lines: Vec<&str> = CS_BUFFER.to_vec();
        lines.extend([
            "v_add_nc_u32 v2, 100, v0",
            "v_sub_nc_u32 v3, 63, v0",
            "v_lshlrev_b32 v1, 2, v0",
            "ds_write_b32 v1, v2",
            "s_waitcnt lgkmcnt(0)",
            "s_barrier",
            "v_lshlrev_b32 v3, 2, v3",
            "ds_read_b32 v4, v3",
            "s_waitcnt lgkmcnt(0)",
            "buffer_store_dword v4, v1, s[12:15], 0 offen",
        ]);
        let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
        c.lds = 256;
        cs_blob(&lines, &c)
    }

    /// 4x4 threads: load texel (1, 1) of the 2D SRV at table dword 0 (an `a16` address) and
    /// store it, as four channels, at (x, y, 0) of the 3D UAV at table dword 8. The table is
    /// in s5.
    fn cs_image_copy(lines_after: &[&'static str]) -> ParsedShader {
        let mut lines = vec![
            "s_mov_b32 s2, s5",
            "s_mov_b32 s3, 0",
            "s_load_dwordx8 s[16:23], s[2:3], 0x20",
            "s_load_dwordx8 s[24:31], s[2:3], null",
            "v_mov_b32 v5, 0x10001",
            "s_waitcnt lgkmcnt(0)",
            "image_load v[8:11], v5, s[24:31] dmask:0xf dim:SQ_RSRC_IMG_2D unorm a16",
            "s_waitcnt vmcnt(0)",
            "v_mov_b32 v6, 0",
            "image_store v[8:11], [v0, v1, v6], s[16:23] dmask:0xf dim:SQ_RSRC_IMG_3D unorm",
        ];
        lines.extend(lines_after);
        let mut c = CsSpec::new(6 << 1 | 1 << 11, [4, 4, 1]);
        c.table = Some(5);
        c.used = vec![(0, 0, 5), (3, 8, 5)];
        cs_blob(&lines, &c)
    }

    fn refused_cs(p: &ParsedShader) -> (u8, String) {
        match io::translate_stage(p, &[], None, 64) {
            Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => (u.chunk, u.op),
            r => panic!("{:?}", r.map(|t| t.words.len())),
        }
    }

    fn cs_implicit_sample(group: [u32; 3], body: &[&str]) -> ParsedShader {
        let mut lines = TEX_CONST_SAMPLER.to_vec();
        lines.extend(["v_cvt_f32_u32 v2, v0", "v_mov_b32 v3, 0"]);
        lines.extend(body);
        let mut c = CsSpec::new(10 << 1, group);
        c.table = Some(8);
        cs_blob(&lines, &c)
    }

    #[test]
    fn biased_compute_samples_require_complete_quads_and_the_derivative_feature() {
        use crate::shader::spirv::{ComputeDerivatives, Host};
        let sample = "image_sample_b v[4:7], v[1:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D";
        for extension in [ComputeDerivatives::Khr, ComputeDerivatives::Nv] {
            let p = cs_implicit_sample([4, 4, 1], &["v_mov_b32 v1, 0", sample]);
            let t = io::translate_stage_on(
                &p,
                &[],
                None,
                64,
                Host {
                    compute_derivatives: Some(extension),
                    ..Default::default()
                },
            )
            .unwrap();
            validate(&t.words);
        }
        for (body, host, reason) in [
            (
                vec![sample],
                Host {
                    compute_derivatives: None,
                    ..Default::default()
                },
                "requires KHR/NV",
            ),
            (
                vec![
                    "v_cmp_eq_u32 vcc, 0, v0",
                    "s_and_saveexec_b64 s[10:11], vcc",
                    "s_cbranch_execz 4",
                    sample,
                    "s_mov_b32 m0, s10",
                    "s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)",
                    "s_mov_b64 exec, s[10:11]",
                ],
                Host::default(),
                "could not be made subgroup-wide",
            ),
        ] {
            let mut lines = vec!["v_mov_b32 v1, 0"];
            lines.extend(body);
            let p = cs_implicit_sample([4, 4, 1], &lines);
            match io::translate_stage_on(&p, &[], None, 64, host) {
                Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => {
                    assert!(u.op.contains(reason), "{}", u.op)
                }
                r => panic!("{:?}", r.map(|t| t.words.len())),
            }
        }
    }

    #[test]
    fn compute_samples_use_linear_lane_quads_on_khr_and_nv_devices() {
        use crate::shader::spirv::{ComputeDerivatives, Host};
        for extension in [ComputeDerivatives::Khr, ComputeDerivatives::Nv] {
            for group in [[4, 1, 1], [2, 2, 1], [8, 8, 1], [1, 4, 1], [3, 2, 2]] {
                let p = cs_implicit_sample(group, &[
                    SAMPLE_2D,
                    "image_get_lod v[4:5], v[2:3], s[0:7], s[12:15] dmask:0x3 dim:SQ_RSRC_IMG_2D",
                ]);
                let host = Host {
                    compute_derivatives: Some(extension),
                    ..Default::default()
                };
                let t = io::translate_stage_on(&p, &[], None, 64, host).unwrap();
                validate(&t.words);
                let ops = insts(&t.words);
                assert!(ops.iter().any(|(op, a)| *op == 10
                    && *a == super::super::builder::string_words(extension.spirv_extension())));
                assert_eq!(
                    ops.iter()
                        .filter(|(op, a)| *op == 16 && a[1] == 5290)
                        .count(),
                    1
                );
                assert!(!ops.iter().any(|(op, a)| *op == 16 && a[1] == 5289));
                assert!(ops.iter().any(|(op, a)| *op == 17 && a == &[5350]));
                assert_eq!(count_op(&t.words, OP_SAMPLE_IMPLICIT), 1);
                // OpImageQueryLod
                assert_eq!(count_op(&t.words, 105), 1);
                // No shuffle approximation, explicit LOD substitution or new gradient math.
                assert_eq!(count_op(&t.words, 366), 0);
                assert_eq!(count_op(&t.words, OP_SAMPLE_EXPLICIT), 0);
            }
        }
    }

    #[test]
    fn a_lane_count_of_an_entry_mask_keeps_a_derivative_branch_subgroup_wide() {
        use crate::shader::spirv::Host;
        let region = |inner: &[&'static str]| {
            let mut lines = vec![
                "[w64] v_cmp_eq_u32 vcc, 0, v0",
                "[w64] s_and_saveexec_b64 s[10:11], vcc",
            ];
            lines.push(if inner.is_empty() {
                "s_cbranch_execz 3"
            } else {
                "s_cbranch_execz 4"
            });
            lines.push(SAMPLE_2D);
            lines.extend(inner);
            lines.push("[w64] s_bcnt1_i32_b64 s20, vcc");
            lines.push("[w64] s_mov_b64 exec, s[10:11]");
            cs_implicit_sample([4, 4, 1], &lines)
        };
        // the mask was fixed before the region: every invocation counts its own bit
        let t = io::translate_stage_on(&region(&[]), &[], None, 64, Host::default()).unwrap();
        validate(&t.words);
        // rebuilt inside the region, each invocation's bit is its own compare under its own
        // EXEC bit: still the console's mask
        let p = region(&["[w64] v_cmp_eq_u32 vcc, 0, v0"]);
        let t = io::translate_stage_on(&p, &[], None, 64, Host::default()).unwrap();
        validate(&t.words);
    }

    #[test]
    fn a_waterfall_or_an_exec_count_keeps_a_derivative_branch_subgroup_wide() {
        use crate::shader::spirv::Host;
        let wide = |inner: &[&'static str], skip: &'static str| {
            let mut lines = vec![
                "v_mov_b32 v18, 0",
                "[w64] v_cmp_eq_u32 vcc, 0, v0",
                "[w64] s_and_saveexec_b64 s[10:11], vcc",
                skip,
                SAMPLE_2D,
            ];
            lines.extend(inner);
            lines.push("[w64] s_mov_b64 exec, s[10:11]");
            let p = cs_implicit_sample([4, 4, 1], &lines);
            let t = io::translate_stage_on(&p, &[], None, 64, Host::default()).unwrap();
            validate(&t.words);
        };
        // each invocation runs the loop body once: its own value is the lane it reads
        wide(
            &[
                "[w64] s_mov_b64 s[12:13], exec",
                "v_readfirstlane_b32 s20, v0",
                "[w64] v_cmpx_eq_u32 s20, v0",
                "v_mov_b32 v9, s20",
                "[w64] s_andn2_wrexec_b64 s[12:13], s[12:13]",
                "s_cbranch_execnz -5",
            ],
            "s_cbranch_execz 8",
        );
        // in a wide region EXEC is the invocation's console bit: the count is exact
        wide(&["[w64] s_bcnt1_i32_b64 s20, exec"], "s_cbranch_execz 3");
    }

    #[test]
    fn a_vote_over_the_first_active_lane_keeps_a_derivative_branch_subgroup_wide() {
        use crate::shader::spirv::Host;
        let vote = |lane: &'static str| {
            let lines = vec![
                "[w64] v_cmp_eq_u32 vcc, 0, v0",
                "[w64] s_and_saveexec_b64 s[10:11], vcc",
                "s_cbranch_execz 10",
                SAMPLE_2D,
                "[w64] s_and_b64 s[0:1], s[10:11], exec",
                "[w64] s_ff1_i32_b64 s2, s[0:1]",
                lane,
                "[w64] v_cmp_eq_u32 vcc, s2, v0",
                "[w64] s_and_b64 s[0:1], s[10:11], exec",
                "[w64] s_and_b64 s[0:1], vcc, s[0:1]",
                "[w64] s_bcnt1_i32_b64 s4, s[0:1]",
                "[w64] s_mov_b64 exec, s[10:11]",
            ];
            io::translate_stage_on(
                &cs_implicit_sample([4, 4, 1], &lines),
                &[],
                None,
                64,
                Host::default(),
            )
        };
        // the lane is the first one the mask sets: an invocation EXEC has, and an empty mask
        // clears every bit of the count
        validate(&vote("v_readlane_b32 s2, v0, s2").unwrap().words);
        // a constant lane may be one EXEC leaves out
        match vote("v_readlane_b32 s2, v0, 5") {
            Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => {
                assert!(u.op.contains("could not be made subgroup-wide"), "{}", u.op)
            }
            r => panic!("{:?}", r.map(|t| t.words.len())),
        }
    }

    /// A wave32 program on 32 lanes: `region` runs under a lane branch with EXEC = lanes
    /// 0..20, the entry EXEC in s20 and `100 + lane` in v6, and leaves its result in v9
    /// (7 elsewhere). A barrier in the region makes the branch subgroup-wide. Returns the
    /// words stored per lane, or `None` without a device.
    fn run_wide_region(region: &[&str]) -> Option<Vec<u32>> {
        let words: usize = region.iter().map(|l| super::encoding(l).len() / 4).sum();
        let branch = format!("[w64] s_cbranch_execz {words}");
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "v_lshlrev_b32 v1, 2, v0",
            "v_add_nc_u32 v6, 100, v0",
            "v_mov_b32 v9, 7",
            "s_mov_b32 s20, exec_lo",
            "v_cmpx_gt_u32 20, v0",
            branch.as_str(),
        ]);
        lines.extend(region);
        lines.extend([
            "s_mov_b32 exec_lo, s20",
            "buffer_store_dword v9, v1, s[12:15], 0 offen",
        ]);
        let mut c = CsSpec::new(4 << 1, [32, 1, 1]);
        c.flags = 0xa0020;
        let t = io::translate_stage(&cs_blob(&lines, &c), &[], None, 32)
            .unwrap_or_else(|e| panic!("{e}"));
        validate(&t.words);
        let g = device()?;
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        g.subgroups.full_size(32).ok()?;
        Some(g.run_stage_full(&t.words, [1, 1, 1], 32, 32).unwrap())
    }

    /// ISA: `v_cmpx` sets EXEC to the lanes of EXEC that pass (5..20 here) and
    /// `s_ff1_i32_b32` gives the lowest set bit (5). Every invocation's compare bit is its
    /// own, so the branch is subgroup-wide.
    #[test]
    fn a_first_lane_of_a_compare_mask_keeps_a_branch_subgroup_wide_on_the_gpu() {
        let Some(out) = run_wide_region(&[
            "v_cmpx_lt_u32 4, v0",
            "s_and_b32 s3, s20, exec_lo",
            "s_ff1_i32_b32 s1, s3",
            "s_barrier",
            "v_mov_b32 v9, s1",
        ]) else {
            return;
        };
        for (lane, got) in out.iter().enumerate() {
            let want = if (5..20).contains(&lane) { 5 } else { 7 };
            assert_eq!(*got, want, "lane {lane}");
        }
    }

    /// ISA: `v_readlane_b32` reads the lane its scalar names (0 + 2) whatever EXEC holds:
    /// lanes 0..20 store 102.
    #[test]
    fn a_dynamic_lane_read_keeps_a_branch_subgroup_wide_on_the_gpu() {
        let Some(out) = run_wide_region(&[
            "s_and_b32 s3, s20, exec_lo",
            "s_ff1_i32_b32 s1, s3",
            "s_add_i32 s1, s1, 2",
            "v_readlane_b32 s4, v6, s1",
            "s_barrier",
            "v_mov_b32 v9, s4",
        ]) else {
            return;
        };
        for (lane, got) in out.iter().enumerate() {
            let want = if lane < 20 { 102 } else { 7 };
            assert_eq!(*got, want, "lane {lane}");
        }
    }

    /// ISA: `v_writelane_b32` keeps a lane mask (lanes 0..8) in lane 0 of v5,
    /// `v_movrels_b32 v7, v2` with M0 = 1 reads v3 (22) and `v_readlane_b32` gives the mask
    /// back: lanes 0..8 store 122, the others 22. The relative read lists v5 among the
    /// VGPRs it may reach, which must not stop v5 from being a spill slot.
    #[test]
    fn a_mask_spill_beside_a_relative_read_runs_on_the_gpu() {
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "v_lshlrev_b32 v1, 2, v0",
            "v_cmp_gt_u32 s2, 8, v0",
            "v_writelane_b32 v5, s2, 0",
            "v_mov_b32 v2, 11",
            "v_mov_b32 v3, 22",
            "s_mov_b32 m0, 1",
            "v_movrels_b32 v7, v2",
            "v_readlane_b32 s4, v5, 0",
            "s_and_saveexec_b32 s20, s4",
            "v_add_nc_u32 v7, 100, v7",
            "s_mov_b32 exec_lo, s20",
            "buffer_store_dword v7, v1, s[12:15], 0 offen",
        ]);
        let mut c = CsSpec::new(4 << 1, [32, 1, 1]);
        c.flags = 0xa0020;
        let t = io::translate_stage(&cs_blob(&lines, &c), &[], None, 32)
            .unwrap_or_else(|e| panic!("{e}"));
        validate(&t.words);
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if g.subgroups.full_size(32).is_err() {
            return;
        }
        let out = g.run_stage_full(&t.words, [1, 1, 1], 32, 32).unwrap();
        for (lane, got) in out.iter().enumerate() {
            let want = if lane < 8 { 122 } else { 22 };
            assert_eq!(*got, want, "lane {lane}");
        }
    }

    /// With v4 written, no VGPR separates the slot v5 from the array the relative read
    /// indexes from v2: v5 may be its element, so it is no slot. Read at a second lane it is
    /// a spill VGPR, and stays one.
    #[test]
    fn a_slot_a_relative_read_may_index_is_refused() {
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "v_lshlrev_b32 v1, 2, v0",
            "v_cmp_gt_u32 s2, 8, v0",
            "v_writelane_b32 v5, s2, 0",
            "v_mov_b32 v2, 11",
            "v_mov_b32 v3, 22",
            "v_mov_b32 v4, 33",
            "s_mov_b32 m0, 1",
            "v_movrels_b32 v7, v2",
            "v_readlane_b32 s4, v5, 0",
            "s_and_saveexec_b32 s20, s4",
            "v_add_nc_u32 v7, 100, v7",
            "s_mov_b32 exec_lo, s20",
            "buffer_store_dword v7, v1, s[12:15], 0 offen",
        ]);
        let mut c = CsSpec::new(4 << 1, [32, 1, 1]);
        c.flags = 0xa0020;
        let mut spill = lines.clone();
        let at = CS_BUFFER.len() + 2;
        spill.insert(at + 1, "v_writelane_b32 v5, s2, 1");
        spill.insert(spill.len() - 1, "v_readlane_b32 s5, v5, 1");
        if let Err(e) = io::translate_stage(&cs_blob(&spill, &c), &[], None, 32) {
            panic!("{e}");
        }
        match io::translate_stage(&cs_blob(&lines, &c), &[], None, 32) {
            Err(e) => assert!(e.to_string().contains("v_writelane"), "{e}"),
            Ok(t) => panic!("accepted ({} words)", t.words.len()),
        }
    }

    /// The compiler's wave32 sum of a 64-bit value whose low dword is `0x2000_0000 + lane`:
    /// pairs of `v_add_co_u32`/`v_add_co_ci_u32` over DPP8, DPP16 and `v_permlanex16`.
    /// `inside` ends the whole-wave section; `read` puts one dword of the total (s2 low, s3
    /// high) in v9.
    fn cs_wave_sum_u64(inside: &[&'static str], read: &str) -> ParsedShader {
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "v_add_nc_u32 v6, 0x20000000, v0",
            "v_mov_b32 v9, 7",
            "s_or_saveexec_b32 s10, -1",
            "v_cndmask_b32_e64 v1, 0, v6, s10",
            "v_cndmask_b32_e64 v2, 0, v9, s10",
        ]);
        for ctrl in [
            "dpp8:[1,0,3,2,5,4,7,6]",
            "dpp8:[2,2,0,0,6,6,4,4]",
            "dpp8:[4,4,4,4,0,0,0,0]",
            "row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1",
        ] {
            for (dst, src) in [("v3", "v1"), ("v4", "v2")] {
                let line = format!("v_mov_b32_dpp {dst}, {src} {ctrl}");
                lines.push(Box::leak(line.into_boxed_str()));
            }
            lines.extend([
                "v_add_co_u32 v1, vcc_lo, v3, v1",
                "v_add_co_ci_u32 v2, vcc_lo, v4, v2, vcc_lo",
            ]);
        }
        lines.extend([
            "v_permlanex16_b32 v3, v1, 0, 0",
            "v_permlanex16_b32 v4, v2, 0, 0",
            "v_add_co_u32 v1, vcc_lo, v3, v1",
            "v_add_co_ci_u32 v2, vcc_lo, v4, v2, vcc_lo",
            "v_readlane_b32 s2, v1, 0",
            "v_readlane_b32 s3, v2, 0",
        ]);
        lines.extend(inside);
        lines.push("s_mov_b32 exec_lo, s10");
        let read: &str = read;
        lines.push(Box::leak(read.to_string().into_boxed_str()));
        lines.extend([
            "v_lshlrev_b32 v1, 2, v0",
            "buffer_store_dword v9, v1, s[12:15], 0 offen",
        ]);
        let mut c = CsSpec::new(4 << 1, [32, 1, 1]);
        c.flags = 0xa0020;
        cs_blob(&lines, &c)
    }

    /// ISA: the low dword of the 64-bit total is the sum of the low dwords modulo 2^32:
    /// `32 * 0x2000_0000 + 496` leaves 496 in every lane.
    #[test]
    fn the_low_dword_of_a_wave_sum_of_64_bits_runs_on_the_gpu() {
        let p = cs_wave_sum_u64(&[], "v_mov_b32 v9, s2");
        let t = io::translate_stage(&p, &[], None, 32).unwrap_or_else(|e| panic!("{e}"));
        validate(&t.words);
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if g.subgroups.full_size(32).is_err() {
            return;
        }
        let out = g.run_stage_full(&t.words, [1, 1, 1], 32, 32).unwrap();
        for (lane, got) in out.iter().enumerate() {
            assert_eq!(*got, 496, "lane {lane}");
        }
    }

    /// The carries are not rebuilt: a program that reads the high dword is refused.
    #[test]
    fn the_high_dword_of_a_wave_sum_of_64_bits_is_refused() {
        let p = cs_wave_sum_u64(&[], "v_mov_b32 v9, s3");
        match io::translate_stage(&p, &[], None, 32) {
            Err(e) => assert!(e.to_string().contains("cross-lane use by"), "{e}"),
            Ok(t) => panic!("accepted ({} words)", t.words.len()),
        }
    }

    /// A carry read inside the section, by an instruction that takes nothing else of it: the
    /// add that makes the carry is dropped, so the program is refused.
    #[test]
    fn a_carry_of_a_wave_sum_read_in_its_section_is_refused() {
        let p = cs_wave_sum_u64(&["v_cndmask_b32_e64 v2, 0, 1, vcc_lo"], "v_mov_b32 v9, v2");
        match io::translate_stage(&p, &[], None, 32) {
            Err(e) => assert!(e.to_string().contains("cross-lane use by"), "{e}"),
            Ok(t) => panic!("accepted ({} words)", t.words.len()),
        }
    }

    /// A group of two waves enters the region everywhere for its barrier: the wave that
    /// skipped it would load from an address read in a lane of a stale register.
    #[test]
    fn a_load_at_a_dynamic_lane_read_is_refused_in_an_entered_region() {
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "v_lshlrev_b32 v1, 2, v0",
            "v_add_nc_u32 v6, 100, v0",
            "s_buffer_load_dword s1, s[12:15], 0",
            "s_mov_b32 s20, exec_lo",
            "v_cmpx_gt_u32 20, v0",
            "s_cbranch_execz 8",
            "v_readlane_b32 s10, v6, s1",
            "s_barrier",
            "s_buffer_load_dword s5, s[12:15], s10",
            "v_mov_b32 v9, s5",
            "buffer_store_dword v9, v1, s[12:15], 0 offen",
            "s_mov_b32 exec_lo, s20",
        ]);
        let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
        c.flags = 0xa0020;
        match io::translate_stage(&cs_blob(&lines, &c), &[], None, 32) {
            Err(e) => assert!(e.to_string().contains("from a cross-lane read"), "{e}"),
            Ok(t) => panic!("accepted ({} words)", t.words.len()),
        }
    }

    /// Half a wave64 with no lane in the inner branch skips its compare and keeps the old
    /// mask, where the console writes 0. The group of two waves enters the outer region for
    /// its barrier, so the count of that mask keeps the region a lane branch. The shared
    /// memory write rules out running the waves one after the other instead.
    #[test]
    fn a_count_of_a_mask_half_a_wave_may_skip_is_refused() {
        let mut lines = TEX_CONST_SAMPLER.to_vec();
        lines.extend([
            "v_cvt_f32_u32 v2, v0",
            "v_mov_b32 v3, 0",
            "v_mov_b32 v1, 0",
            "[w64] v_cmp_lt_u32 vcc, 5, v0",
            "[w64] s_and_saveexec_b64 s[10:11], vcc",
            "[w64] s_cbranch_execz 12",
            "s_barrier",
            "[w64] v_cmp_gt_u32 s[20:21], 8, v0",
            "[w64] s_and_saveexec_b64 s[16:17], s[20:21]",
            "s_cbranch_execz 3",
            SAMPLE_2D,
            "[w64] v_cmp_eq_u32 vcc, 0, v0",
            "[w64] s_mov_b64 exec, s[16:17]",
            "[w64] s_bcnt1_i32_b64 s20, vcc",
            "ds_write_b32 v1, v2",
            "[w64] s_mov_b64 exec, s[10:11]",
        ]);
        let mut c = CsSpec::new(10 << 1, [8, 8, 2]);
        c.table = Some(8);
        c.lds = 1;
        match io::translate_stage(&cs_blob(&lines, &c), &[], None, 32) {
            Err(e) => assert!(e.to_string().contains("a lane count of a mask"), "{e}"),
            Ok(t) => panic!("accepted ({} words)", t.words.len()),
        }
    }

    /// ISA: a compare writes 0 for the lanes outside EXEC, so of the lanes 0..20 that run
    /// the region, the 11 above 8 are counted; lanes 20..32 pass the compare but add nothing.
    #[test]
    fn a_count_of_a_compare_mask_skips_the_lanes_outside_exec_on_the_gpu() {
        let Some(out) = run_wide_region(&[
            "v_cmp_lt_u32 vcc_lo, 8, v0",
            "s_bcnt1_i32_b32 s4, vcc_lo",
            "s_barrier",
            "v_mov_b32 v9, s4",
        ]) else {
            return;
        };
        for (lane, got) in out.iter().enumerate() {
            let want = if lane < 20 { 11 } else { 7 };
            assert_eq!(*got, want, "lane {lane}");
        }
    }

    #[test]
    fn a_quad_swizzle_keeps_a_derivative_branch_subgroup_wide() {
        use crate::shader::spirv::Host;
        // the swizzle selects every source the console's EXEC leaves out as 0 before it
        // shuffles, so the invocations of the wide region give the console's result
        let lines = [
            "[w64] v_cmp_eq_u32 vcc, 0, v0",
            "[w64] s_and_saveexec_b64 s[10:11], vcc",
            "s_cbranch_execz 4",
            SAMPLE_2D,
            "ds_swizzle_b32 v1, v0 offset:swizzle(QUAD_PERM,1,0,3,2)",
            "[w64] s_mov_b64 exec, s[10:11]",
        ];
        let p = cs_implicit_sample([4, 4, 1], &lines);
        let t = io::translate_stage_on(&p, &[], None, 64, Host::default()).unwrap();
        validate(&t.words);
    }

    #[test]
    fn implicit_compute_derivatives_refuse_missing_features_partial_quads_and_divergence() {
        use crate::shader::spirv::Host;
        let why = |p: &ParsedShader, host| match io::translate_stage_on(p, &[], None, 64, host) {
            Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => u.op,
            r => panic!("{:?}", r.map(|t| t.words.len())),
        };
        let host = Host {
            compute_derivatives: None,
            ..Default::default()
        };
        let p = cs_implicit_sample([4, 4, 1], &[SAMPLE_2D]);
        assert!(why(&p, host).contains("requires KHR/NV computeDerivativeGroupLinear"));
        for group in [[1, 1, 1], [3, 2, 1], [2, 3, 1]] {
            let p = cs_implicit_sample(group, &[SAMPLE_2D]);
            assert!(why(&p, Host::default()).contains("workgroup size divisible by four"));
        }
        let p = cs_implicit_sample(
            [4, 4, 1],
            &[
                "v_cmp_eq_u32 vcc, 0, v0",
                "s_and_saveexec_b64 s[10:11], vcc",
                "s_cbranch_execz 4",
                SAMPLE_2D,
                "s_mov_b32 m0, s10",
                "s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)",
                "s_mov_b64 exec, s[10:11]",
            ],
        );
        assert!(why(&p, Host::default()).contains("could not be made subgroup-wide"));
        // Explicit samples need neither the derivative feature nor complete quads.
        let p = cs_implicit_sample(
            [3, 1, 1],
            &["image_sample_lz v[4:7], v[2:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D"],
        );
        let t = io::translate_stage_on(&p, &[], None, 64, host).unwrap();
        validate(&t.words);
        assert!(!insts(&t.words)
            .iter()
            .any(|(op, a)| *op == 16 && a[1] == 5290));
        // A uniform branch keeps all four lanes together and remains exact.
        let p = cs_implicit_sample(
            [4, 4, 1],
            &["s_cmp_eq_u32 s8, 0", "s_cbranch_scc0 2", SAMPLE_2D],
        );
        translate_full(&p, None);
    }

    #[test]
    fn exec_guarded_compute_sample_makes_its_branch_subgroup_wide() {
        let body = [
            "v_cmp_eq_u32 vcc, 0, v0",
            "s_and_saveexec_b64 s[10:11], vcc",
            "s_cbranch_execz 2",
            SAMPLE_2D,
            "s_mov_b64 exec, s[10:11]",
        ];
        for subgroup in [64, 32] {
            let p = cs_implicit_sample([8, 8, 1], &body);
            let t = io::translate_stage(&p, &[], None, subgroup).unwrap();
            validate(&t.words);
            // OpGroupNonUniformAny (335)
            assert!(count_op(&t.words, 335) >= 1);
            assert!(insts(&t.words)
                .iter()
                .any(|(op, a)| *op == 17 && a == &[5350]));
            assert_eq!(count_op(&t.words, OP_SAMPLE_IMPLICIT), 1);
        }
    }

    /// A compute program: a whole-wave reduction in the EXEC-guarded region of an
    /// implicit-derivative sample (the compiler's `WaveActiveBitOr` before a table lookup).
    /// `inner` adds instructions inside the guarded region (the branch offset grows with
    /// them); `wave32` selects the console wave size.
    fn cs_reduction_then_sample(wave32: bool, inner: &[&str]) -> ParsedShader {
        let (save, or_save, cndmask, restore, rearm) = if wave32 {
            (
                "s_and_saveexec_b32 s22, vcc_lo",
                "s_or_saveexec_b32 s20, -1",
                "v_cndmask_b32_e64 v7, 0, v0, s20",
                "s_mov_b32 exec_lo, s20",
                "s_mov_b32 exec_lo, s22",
            )
        } else {
            (
                "s_and_saveexec_b64 s[22:23], vcc",
                "s_or_saveexec_b64 s[20:21], -1",
                "v_cndmask_b32_e64 v7, 0, v0, s[20:21]",
                "s_mov_b64 exec, s[20:21]",
                "s_mov_b64 exec, s[22:23]",
            )
        };
        // The branch skips forward over the guarded region, so each instruction added inside
        // it lengthens the jump by its own size in dwords.
        let skip = 20
            + inner
                .iter()
                .map(|l| super::encoding(l).len() / 4)
                .sum::<usize>();
        let branch = format!("s_cbranch_execz {skip}");
        let mut lines = TEX_CONST_SAMPLER.to_vec();
        lines.extend([
            "v_cvt_f32_u32 v2, v0",
            "v_mov_b32 v3, 0",
            "v_cmp_lt_u32 vcc_lo, 3, v0",
            save,
            branch.as_str(),
            or_save,
            cndmask,
            "v_or_b32_dpp v7, v7, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf fi:1",
            "v_or_b32_dpp v7, v7, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf fi:1",
            "v_or_b32_dpp v7, v7, v7 row_half_mirror row_mask:0xf bank_mask:0xf fi:1",
            "v_or_b32_dpp v7, v7, v7 row_mirror row_mask:0xf bank_mask:0xf fi:1",
            "v_permlanex16_b32 v8, v7, 0, 0",
            "v_or_b32_e32 v7, v8, v7",
            "v_readlane_b32 s21, v7, 0",
        ]);
        lines.extend(inner);
        lines.extend([restore, "v_mov_b32_e32 v3, s21", SAMPLE_2D, rearm]);
        let mut c = CsSpec::new(10 << 1, [8, 8, 1]);
        c.flags = if wave32 { 0xa0020 } else { 0xa0000 };
        c.table = Some(8);
        cs_blob(&lines, &c)
    }

    /// A wave32 compute program: a whole-wave reduction in the EXEC-guarded region of an
    /// implicit-derivative sample (the compiler's `WaveActiveBitOr` before a table lookup).
    fn cs_wave32_reduction_then_sample() -> ParsedShader {
        cs_reduction_then_sample(true, &[])
    }

    #[test]
    fn a_whole_wave_reduction_in_a_subgroup_wide_compute_sample_region_is_accepted() {
        // Every invocation of the wave reaches the section, as every lane of the console wave
        // does (EXEC is all ones in it); the lanes EXEC leaves out hold the identity.
        let p = cs_wave32_reduction_then_sample();
        let t = io::translate_stage(&p, &[], None, 32).unwrap();
        validate(&t.words);
        // OpGroupNonUniformBitwiseOr (360) and OpGroupNonUniformAny (335)
        assert!(count_op(&t.words, 360) >= 1);
        assert!(count_op(&t.words, 335) >= 1);
        assert_eq!(count_op(&t.words, OP_SAMPLE_IMPLICIT), 1);
    }

    #[test]
    fn a_whole_wave_reduction_refuses_a_host_subgroup_that_is_not_the_wave() {
        // subgroup 64 on the wave32 program, subgroup 32 on its wave64 twin: the reduction
        // over the host subgroup is not the console wave's
        for (p, subgroup) in [
            (cs_wave32_reduction_then_sample(), 64),
            (cs_reduction_then_sample(false, &[]), 32),
        ] {
            match io::translate_stage(&p, &[], None, subgroup) {
                Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => assert!(
                    u.op.contains("on subgroups of"),
                    "subgroup {subgroup}: {}",
                    u.op
                ),
                Err(_) => {}
                Ok(t) => panic!("subgroup {subgroup}: accepted ({} words)", t.words.len()),
            }
        }
    }

    #[test]
    fn a_whole_wave_reduction_refuses_a_store_or_a_barrier_in_its_region() {
        for (inner, want) in [
            (vec!["s_barrier"], "s_barrier under a per-lane branch"),
            (
                vec!["s_store_dword s0, s[2:3], 0x0"],
                "words of a loaded descriptor used as numbers",
            ),
        ] {
            let p = cs_reduction_then_sample(true, &inner);
            match io::translate_stage(&p, &[], None, 32) {
                Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => assert!(
                    u.op.contains(want),
                    "{inner:?}: wanted `{want}`, got {}",
                    u.op
                ),
                Err(_) => {}
                Ok(t) => panic!("{inner:?}: accepted ({} words)", t.words.len()),
            }
        }
    }

    #[test]
    fn lane_dependent_loop_around_a_compute_sample_is_accepted() {
        let p = cs_implicit_sample(
            [8, 8, 1],
            &[
                "v_add_nc_u32_e32 v1, v1, v2",
                SAMPLE_2D,
                "v_cmp_eq_u32 vcc, 0, v0",
                "s_cbranch_vccz -5",
            ],
        );
        let t = io::translate_stage(&p, &[], None, 64).unwrap();
        validate(&t.words);
        assert!(count_op(&t.words, 335) >= 1);
    }

    #[test]
    fn pixel_lane_branches_never_become_quad_branches() {
        let lines = [
            "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
            "s_and_saveexec_b32 s4, vcc_lo",
            "s_cbranch_execz 2",
            SAMPLE_2D,
            "s_mov_b32 exec_lo, s4",
        ];
        let f = func(&lines);
        let mut s = crate::shader::structure::structure_with(&f, true).unwrap();
        let p = ps_blob(0, &lines);
        let _ = io::prepare_stage_wave(&f, &mut s, 32, p.record().unwrap(), false);
        assert!(s
            .branches
            .iter()
            .flatten()
            .all(|b| !matches!(b, BranchKind::Quad(_))));
    }

    #[test]
    fn a_vcc_test_becomes_subgroup_wide_only_when_the_subgroup_is_the_wave() {
        use crate::shader::spirv::Host;
        let p = cs_implicit_sample(
            [8, 8, 1],
            &["v_cmp_eq_u32 vcc, 0, v0", "s_cbranch_vccz 2", SAMPLE_2D],
        );
        // any(vcc) over half of a wave64 is not the console wave's decision
        match io::translate_stage_on(&p, &[], None, 32, Host::default()) {
            Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => assert!(
                u.op.contains("s_cbranch_vccz on a host subgroup that is not the console wave"),
                "{}",
                u.op
            ),
            r => panic!("{:?}", r.map(|t| t.words.len())),
        }
        let t = io::translate_stage_on(&p, &[], None, 64, Host::default()).unwrap();
        validate(&t.words);
        assert_eq!(count_op(&t.words, OP_SAMPLE_IMPLICIT), 1);
    }

    /// Translates `body` around a compute sample on a 32-wide subgroup (half the console wave):
    /// `Ok` with its implicit samples counted, or the refusal.
    fn half_wave_sample(body: &[&str]) -> Result<usize, String> {
        let p = cs_implicit_sample([8, 8, 1], body);
        match io::translate_stage_on(&p, &[], None, 32, crate::shader::spirv::Host::default()) {
            Ok(t) => {
                validate(&t.words);
                Ok(count_op(&t.words, OP_SAMPLE_IMPLICIT))
            }
            Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => Err(u.op),
            Err(e) => panic!("{e:?}"),
        }
    }

    #[test]
    fn a_vcc_test_of_a_uniform_comparison_decides_like_the_console_wave() {
        // vcc = exec & (s8 == 0): the bit is the same in every active lane, so any host
        // subgroup holding an active lane decides as the whole console wave
        let uniform = [
            "[w64] v_cmp_eq_u32_e64 s[10:11], s8, 0",
            "[w64] s_and_b64 vcc, exec, s[10:11]",
            "[w64] s_cbranch_vccnz 2",
            SAMPLE_2D,
        ];
        assert_eq!(half_wave_sample(&uniform), Ok(1));
        // compared under a narrower EXEC: the active lanes outside it read 0, so a half
        // holding only those would decide differently from the console wave
        let narrower = [
            "[w64] s_mov_b64 s[20:21], exec",
            "[w64] v_cmpx_gt_u32_e32 8, v0",
            "[w64] v_cmp_eq_u32_e64 s[10:11], s8, 0",
            "[w64] s_mov_b64 exec, s[20:21]",
            "[w64] s_and_b64 vcc, exec, s[10:11]",
            "[w64] s_cbranch_vccnz 2",
            SAMPLE_2D,
        ];
        let why = half_wave_sample(&narrower).unwrap_err();
        assert!(
            why.contains("s_cbranch_vccnz on a host subgroup that is not the console wave"),
            "{why}"
        );
    }

    #[test]
    fn an_scc_loop_exit_whose_lanes_only_leave_becomes_subgroup_wide() {
        // a loop with per-lane breaks: SCC = any lane remains; the loop runs under
        // EXEC = saved & remaining, so a lane that left runs nothing more on the console
        let leave = [
            "[w64] s_mov_b64 s[20:21], exec",
            "[w64] s_mov_b64 s[22:23], exec",
            SAMPLE_2D,
            "[w64] v_add_f32_e32 v2, 1.0, v2",
            "[w64] v_cmpx_lt_f32_e32 4.0, v2",
            // runs under the narrowed EXEC of a loop phi (no `Masks::within` link)
            "[w64] v_add_f32_e32 v2, 1.0, v2",
            "[w64] s_andn2_b64 s[22:23], s[22:23], exec",
            "[w64] s_cbranch_scc0 2",
            "[w64] s_and_b64 exec, s[20:21], s[22:23]",
            "[w64] s_branch -9",
            "[w64] s_mov_b64 exec, s[20:21]",
        ];
        assert_eq!(half_wave_sample(&leave), Ok(1));
        let refused = |body: &[&str]| {
            let why = half_wave_sample(body).unwrap_err();
            assert!(
                why.contains("s_cbranch_scc0 on a host subgroup that is not the console wave"),
                "{why}"
            );
        };
        // the loop goes on under the saved EXEC: lanes that left run again on the console
        let mut reset = leave;
        reset[8] = "[w64] s_mov_b64 exec, s[20:21]";
        refused(&reset);
        // the remaining lanes are rebuilt from the saved EXEC every iteration: a lane that
        // left comes back, so the next iteration's mask is not within the tested one
        refused(&[
            "[w64] s_mov_b64 s[20:21], exec",
            "[w64] s_mov_b64 s[22:23], exec",
            "[w64] s_mov_b64 s[24:25], s[20:21]",
            SAMPLE_2D,
            "[w64] v_add_f32_e32 v2, 1.0, v2",
            "[w64] v_cmpx_lt_f32_e32 4.0, v2",
            "[w64] v_add_f32_e32 v2, 1.0, v2",
            "[w64] s_andn2_b64 s[22:23], s[24:25], exec",
            "[w64] s_cbranch_scc0 2",
            "[w64] s_and_b64 exec, s[20:21], s[22:23]",
            "[w64] s_branch -10",
            "[w64] s_mov_b64 exec, s[20:21]",
        ]);
    }

    #[test]
    fn compute_samples_refuse_an_s_wqm_of_a_mask_that_is_not_the_entry_exec() {
        use crate::shader::spirv::Host;
        let p = cs_implicit_sample([8, 8, 1], &["[w64] s_wqm_b64 exec, exec", SAMPLE_2D]);
        let t = io::translate_stage_on(&p, &[], None, 64, Host::default()).unwrap();
        validate(&t.words);
        let p = cs_implicit_sample(
            [8, 8, 1],
            &[
                "v_cmp_eq_u32 vcc, 0, v0",
                "s_and_saveexec_b64 s[10:11], vcc",
                "[w64] s_wqm_b64 exec, vcc",
                SAMPLE_2D,
            ],
        );
        match io::translate_stage_on(&p, &[], None, 64, Host::default()) {
            Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => {
                assert!(u.op.contains("s_wqm_b64 at +"), "{}", u.op);
                assert!(u.op.contains("not the entry EXEC"), "{}", u.op);
            }
            r => panic!("{:?}", r.map(|t| t.words.len())),
        }
    }

    const OP_IMAGE_FETCH: u32 = 95;
    const OP_IMAGE_READ: u32 = 98;
    const OP_IMAGE_WRITE: u32 = 99;
    const OP_CONTROL_BARRIER: u32 = 224;

    #[test]
    fn compute_entry_has_a_local_size_and_the_group_and_thread_ids() {
        let t = translate_full(&cs_ids(), None);
        let w = &t.words;
        assert_eq!(entry_model(w), 5); // GLCompute
                                       // OpExecutionMode LocalSize 8 4 1
        assert!(insts(w)
            .iter()
            .any(|(op, o)| *op == 16 && o[1] == 17 && o[2..] == [8, 4, 1]));
        assert_eq!(count(w, BUILT_IN, &[26]), 1); // WorkgroupId
        assert_eq!(count(w, BUILT_IN, &[27]), 1); // LocalInvocationId
                                                  // the root block comes from the push constant, as for the other stages
        assert!(insts(w)
            .iter()
            .any(|(op, o)| *op == 59 && o.get(2) == Some(&9)));
        assert!(!t.images && !t.storage_images);
    }

    /// Two console waves per 4x4x4 group. Write global x/y/z and the console lane,
    /// preserving the dispatch's group counts rather than scaling them by the wave size.
    fn cs_wave32_ids() -> ParsedShader {
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "v_lshl_add_u32 v4, s4, 2, v0",
            "v_lshl_add_u32 v5, s5, 2, v1",
            "v_lshl_add_u32 v6, s6, 2, v2",
            "v_mbcnt_lo_u32_b32 v7, -1, 0",
            "v_lshl_add_u32 v8, v6, 3, v5",
            "v_lshl_add_u32 v8, v8, 3, v4",
            "v_lshlrev_b32 v8, 4, v8",
            "buffer_store_dwordx4 v[4:7], v8, s[12:15], 0 offen",
        ]);
        let mut c = CsSpec::new(4 << 1 | 7 << 7 | 2 << 11, [4, 4, 4]);
        c.flags |= 0x20;
        cs_blob(&lines, &c)
    }

    #[test]
    fn wave32_compute_uses_the_existing_ids_and_lane_layout() {
        let p = cs_wave32_ids();
        for size in [8, 32, 64] {
            let t = io::translate_stage(&p, &[], None, size).unwrap();
            validate(&t.words);
            assert_eq!(entry_model(&t.words), 5);
            assert!(insts(&t.words)
                .iter()
                .any(|(op, o)| *op == 16 && o[1] == 17 && o[2..] == [4, 4, 4]));
            for builtin in [26, 27, 29] {
                // WorkgroupId, LocalInvocationId, LocalInvocationIndex
                assert_eq!(count(&t.words, BUILT_IN, &[builtin]), 1);
            }
        }
    }

    #[test]
    fn mbcnt_rank_stage_requires_full_subgroups_and_rebuilds_logical_3d_ids() {
        let lines = [
            "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
            "s_and_saveexec_b32 s2, vcc_lo",
            "s_cbranch_execz 2",
            "v_mbcnt_lo_u32_b32 v1, exec_lo, 0",
            "s_mov_b32 exec_lo, s2",
            "v_add_nc_u32_e32 v2, v1, v2",
        ];
        for group in [[32, 1, 1], [64, 2, 2], [256, 1, 1]] {
            let mut spec = CsSpec::new(2 << 11, group);
            spec.flags |= 0x20;
            let p = cs_blob(&lines, &spec);
            let t = io::translate_stage(&p, &[], None, 32).unwrap();
            validate(&t.words);
            assert_eq!(t.full_subgroups, 32);
            assert_eq!(
                count(&t.words, BUILT_IN, &[spirv::BuiltIn::SubgroupId as u32]),
                1
            );
            assert_eq!(
                count(
                    &t.words,
                    BUILT_IN,
                    &[spirv::BuiltIn::SubgroupLocalInvocationId as u32]
                ),
                1
            );
            for id in [
                spirv::BuiltIn::LocalInvocationId,
                spirv::BuiltIn::LocalInvocationIndex,
            ] {
                assert_eq!(count(&t.words, BUILT_IN, &[id as u32]), 0);
            }
            // Every live thread component is derived from the same logical index.
            assert!(count_op(&t.words, spirv::Op::UDiv as u32) > 0);
            assert!(count_op(&t.words, spirv::Op::UMod as u32) > 0);
            for host in [16, 64] {
                assert!(io::translate_stage(&p, &[], None, host).is_err());
            }
        }
        for group in [[16, 1, 1], [36, 1, 1], [8, 3, 1]] {
            let mut spec = CsSpec::new(2 << 11, group);
            spec.flags |= 0x20;
            assert!(io::translate_stage(&cs_blob(&lines, &spec), &[], None, 32).is_err());
        }
        // X need not divide by the wave: the group is declared flat and the ids rebuilt.
        for group in [[16, 2, 1], [8, 4, 1], [4, 4, 4]] {
            let mut spec = CsSpec::new(2 << 11, group);
            spec.flags |= 0x20;
            let t = io::translate_stage(&cs_blob(&lines, &spec), &[], None, 32).unwrap();
            validate(&t.words);
            assert_eq!(t.full_subgroups, 32);
            let n: u32 = group.iter().product();
            let mut at = 5;
            let mut sizes = Vec::new();
            while at < t.words.len() {
                let (wc, op) = ((t.words[at] >> 16) as usize, t.words[at] & 0xffff);
                if op == spirv::Op::ExecutionMode as u32
                    && t.words[at + 2] == spirv::ExecutionMode::LocalSize as u32
                {
                    sizes.push(t.words[at + 3..at + 6].to_vec());
                }
                at += wc;
            }
            assert_eq!(sizes, [vec![n, 1, 1]]);
        }
        assert_eq!(
            io::translate_stage(&cs_wave32_ids(), &[], None, 32)
                .unwrap()
                .full_subgroups,
            0
        );
    }

    #[test]
    fn mbcnt_graphics_stays_refused_without_a_console_lane_index() {
        for lines in [
            vec!["[w64] v_mbcnt_lo_u32_b32 v9, -1, 0", "v_and_b32 v4, 7, v9"],
            vec![
                "[w64] v_cmp_lt_u32 vcc, 3, v0",
                "[w64] v_mbcnt_hi_u32_b32 v2, vcc_hi, 0",
            ],
        ] {
            let p = ps_blob(0x100, &lines);
            for host in [32, 64] {
                let error = io::translate_stage(&p, &[], None, host)
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.contains("lane index of a vertex or pixel program"),
                    "{error}"
                );
            }
        }
    }

    #[test]
    fn mbcnt_compute_masks_translate_on_both_host_widths() {
        let lines = [
            "[w64] v_cmp_lt_u32 vcc, 3, v0",
            "[w64] v_mbcnt_lo_u32_b32 v1, vcc_lo, 7",
            "[w64] v_mbcnt_hi_u32_b32 v2, vcc_hi, 9",
            "[w64] v_mbcnt_lo_u32_b32 v6, exec_hi, 0",
            "[w64] v_mbcnt_hi_u32_b32 v7, exec_lo, 0",
        ];
        for lanes in [36, 128] {
            let p = cs_blob(&lines, &CsSpec::new(0, [lanes, 1, 1]));
            for host in [32, 64] {
                let t = io::translate_stage(&p, &[], None, host).unwrap();
                validate(&t.words);
                assert!(count_op(&t.words, spirv::Op::AtomicOr as u32) > 0);
                assert_eq!(
                    count_op(&t.words, spirv::Op::GroupNonUniformBallotBitCount as u32),
                    0
                );
            }
        }
    }

    #[test]
    fn wave32_compute_masks_require_matching_subgroups() {
        let lines = [
            "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
            "s_bcnt1_i32_b32 s4, vcc_lo",
            "s_and_saveexec_b32 s3, vcc_lo",
            "v_mov_b32 v8, s4",
            "s_mov_b32 exec_lo, s3",
        ];
        let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
        c.flags |= 0x20;
        let p = cs_blob(&lines, &c);
        let t = io::translate_stage(&p, &[], None, 32).unwrap();
        validate(&t.words);
        assert!(count_op(&t.words, 339) > 0); // GroupNonUniformBallot
        for size in [8, 64] {
            let e = io::translate_stage(&p, &[], None, size)
                .err()
                .unwrap()
                .to_string();
            assert!(e.contains("wave32") && e.contains("lane count"), "{e}");
        }
    }

    #[test]
    fn wave32_dispatch_writes_3d_ids_and_restarts_lanes_after_32() {
        let t = io::translate_stage(&cs_wave32_ids(), &[], None, 32).unwrap();
        validate(&t.words);
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (out, _) = g
            .run_stage(&t.words, [2, 2, 2], &[], &[], &[], 8 * 8 * 8 * 4)
            .unwrap();
        for z in 0..8u32 {
            for y in 0..8u32 {
                for x in 0..8u32 {
                    let at = ((z * 8 + y) * 8 + x) as usize * 4;
                    let local = ((z % 4) * 4 + y % 4) * 4 + x % 4;
                    assert_eq!(&out[at..at + 4], &[x, y, z, local & 31]);
                }
            }
        }
    }

    #[test]
    fn multi_dword_stores_are_whole_when_aligned_and_checked_when_not() {
        let mut lines: Vec<&str> = CS_BUFFER.to_vec();
        lines.extend([
            "s_mov_b32 s14, 128",
            "v_mov_b32 v4, 1",
            "v_mov_b32 v5, 2",
            "v_mov_b32 v6, 3",
            "v_mov_b32 v7, 4",
            // 16-aligned, 8-aligned only, 4-aligned only, and across the end of 128 bytes
            "buffer_store_dwordx4 v[4:7], off, s[12:15], 0",
            "buffer_store_dwordx4 v[4:7], off, s[12:15], 0 offset:24",
            "buffer_store_dwordx2 v[4:5], off, s[12:15], 0 offset:48",
            "buffer_store_dwordx2 v[6:7], off, s[12:15], 0 offset:60",
            "buffer_store_dwordx4 v[4:7], off, s[12:15], 0 offset:120",
        ]);
        let t = translate_full(&cs_blob(&lines, &CsSpec::new(4 << 1, [1, 1, 1])), None);
        let stores: Vec<u32> = insts(&t.words)
            .iter()
            .filter(|(op, o)| *op == 62 && o.len() == 4 && o[2] == 2)
            .map(|(_, o)| o[3])
            .collect();
        let of = |a: u32| stores.iter().filter(|&&s| s == a).count();
        assert_eq!((of(16), of(8)), (3, 2), "{stores:?}");
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (out, _) = g
            .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 128)
            .unwrap();
        let mut want = [0u32; 32];
        want[0..4].copy_from_slice(&[1, 2, 3, 4]);
        want[6..10].copy_from_slice(&[1, 2, 3, 4]);
        want[12..14].copy_from_slice(&[1, 2]);
        want[15..17].copy_from_slice(&[3, 4]);
        want[30..32].copy_from_slice(&[1, 2]);
        assert_eq!(&out[..32], &want);
    }

    #[test]
    fn image_loads_and_stores_use_the_slot_kind() {
        let t = translate_full(&cs_image_copy(&[]), None);
        let w = &t.words;
        assert!(t.images && t.storage_images);
        assert_eq!(count_op(w, OP_IMAGE_FETCH), 2); // the SRV, binding 0 and its unsigned twin
        assert_eq!(count_op(w, OP_IMAGE_WRITE), 3); // the UAV, one per numeric class
        assert_eq!(count_op(w, OP_IMAGE_READ), 0);
        // the sampled arrays are binding 0 and its unsigned twin 5, the storage ones (float,
        // unsigned, signed) binding 1, all in set 0
        assert_eq!(count(w, BINDING, &[0]), 1);
        assert_eq!(count(w, BINDING, &[5]), 1);
        assert_eq!(count(w, BINDING, &[1]), 3);
        assert_eq!(count(w, DESCRIPTOR_SET, &[0]), 5);
        // StorageImageReadWithoutFormat and WriteWithoutFormat
        let caps: Vec<u32> = insts(w)
            .iter()
            .filter(|i| i.0 == 17)
            .map(|i| i.1[0])
            .collect();
        assert!(caps.contains(&55) && caps.contains(&56));
    }

    #[test]
    fn storage_images_are_accessed_with_the_sampled_type_of_their_views_class() {
        // An image instruction carries no number format: the view's numeric class, word 6 of
        // its record, picks the alias of binding 1 an access goes through (float, unsigned or
        // signed integer sampled type), so an integer view is never written as floats.
        let t = translate_full(&cs_uav_rw(), None);
        let w = &t.words;
        validate(w);
        let all = insts(w);
        // OpTypeInt (21): result, width, signedness; OpTypeFloat (22): result, width
        let int = |signed: u32| {
            all.iter()
                .find(|i| i.0 == 21 && i.1[1] == 32 && i.1[2] == signed)
                .map(|i| i.1[0])
                .unwrap()
        };
        let float = all.iter().find(|i| i.0 == 22 && i.1[1] == 32).unwrap().1[0];
        // storage OpTypeImage (25): result, sampled type, dim, depth, arrayed, ms, 2, Unknown
        let mut sampled: Vec<u32> = all
            .iter()
            .filter(|i| i.0 == 25 && i.1[6] == 2 && i.1[7] == 0)
            .map(|i| i.1[1])
            .collect();
        sampled.sort_unstable();
        let mut want = vec![float, int(0), int(1)];
        want.sort_unstable();
        assert_eq!(sampled, want);
        // three arrays at binding 1; the read and the write each branch over the three
        assert_eq!(count(w, BINDING, &[1]), 3);
        assert_eq!(count_op(w, OP_IMAGE_READ), 3);
        assert_eq!(count_op(w, OP_IMAGE_WRITE), 3);
    }

    #[test]
    fn sampled_images_are_fetched_with_the_sampled_type_of_their_views_class() {
        // A fetch from an SRV reads binding 0 (float) and its unsigned twin 5, word 6 of its
        // record picking the texel kept, so an integer view (a stencil plane) is never
        // fetched as floats.
        let t = translate_full(&cs_srv_rw(), None);
        let w = &t.words;
        validate(w);
        let all = insts(w);
        let int = |signed: u32| {
            all.iter()
                .find(|i| i.0 == 21 && i.1[1] == 32 && i.1[2] == signed)
                .map(|i| i.1[0])
                .unwrap()
        };
        let float = all.iter().find(|i| i.0 == 22 && i.1[1] == 32).unwrap().1[0];
        // sampled OpTypeImage (25): result, sampled type, dim, depth, arrayed, ms, 1, Unknown
        let mut sampled: Vec<u32> = all
            .iter()
            .filter(|i| i.0 == 25 && i.1[6] == 1 && i.1[7] == 0)
            .map(|i| i.1[1])
            .collect();
        sampled.sort_unstable();
        let mut want = vec![float, int(0)];
        want.sort_unstable();
        assert_eq!(sampled, want);
        assert_eq!(count(w, BINDING, &[0]), 1);
        assert_eq!(count(w, BINDING, &[5]), 1);
        assert_eq!(count_op(w, OP_IMAGE_FETCH), 2);
    }

    /// `cs_uav_rw` reading the SRV at table dword 0 instead.
    fn cs_srv_rw() -> ParsedShader {
        let lines = [
            "s_mov_b32 s2, s5",
            "s_mov_b32 s3, 0",
            "s_load_dwordx16 s[24:39], s[2:3], null",
            "s_waitcnt lgkmcnt(0)",
            "image_load v[8:11], v[0:1], s[24:31] dmask:0xf dim:SQ_RSRC_IMG_2D unorm",
            "s_waitcnt vmcnt(0)",
            "v_add_nc_u32 v8, v8, v0",
            "image_store v[8:11], v[0:1], s[32:39] dmask:0xf dim:SQ_RSRC_IMG_2D unorm",
        ];
        let mut c = CsSpec::new(6 << 1 | 1 << 11, [4, 4, 1]);
        c.table = Some(5);
        c.used = vec![(0, 0, 5), (3, 8, 5)];
        cs_blob(&lines, &c)
    }

    /// Read texel (x, y) of the UAV at table dword 0 and write it plus x to the UAV at dword 8.
    fn cs_uav_rw() -> ParsedShader {
        let lines = [
            "s_mov_b32 s2, s5",
            "s_mov_b32 s3, 0",
            "s_load_dwordx16 s[24:39], s[2:3], null",
            "s_waitcnt lgkmcnt(0)",
            "image_load v[8:11], v[0:1], s[24:31] dmask:0xf dim:SQ_RSRC_IMG_2D unorm",
            "s_waitcnt vmcnt(0)",
            "v_add_nc_u32 v8, v8, v0",
            "image_store v[8:11], v[0:1], s[32:39] dmask:0xf dim:SQ_RSRC_IMG_2D unorm",
        ];
        let mut c = CsSpec::new(6 << 1 | 1 << 11, [4, 4, 1]);
        c.table = Some(5);
        c.used = vec![(3, 0, 5), (3, 8, 5)];
        cs_blob(&lines, &c)
    }

    #[test]
    fn a_one_dimensional_image_load_fetches_row_0_of_a_2d_image() {
        // the host makes a 1D texture a 2D image of one row: a 1D-typed access to it would read
        // a view of another type (zeros on RADV), so the fetch is 2D at (x, 0)
        let lines = [
            "s_mov_b32 s2, s5",
            "s_mov_b32 s3, 0",
            "s_load_dwordx8 s[16:23], s[2:3], 0x20",
            "s_load_dwordx8 s[24:31], s[2:3], null",
            "v_mov_b32 v5, 0x10001",
            "s_waitcnt lgkmcnt(0)",
            "image_load v[8:11], v5, s[24:31] dmask:0xf dim:SQ_RSRC_IMG_1D unorm",
            "s_waitcnt vmcnt(0)",
            "v_mov_b32 v6, 0",
            "image_store v[8:11], [v0, v1, v6], s[16:23] dmask:0xf dim:SQ_RSRC_IMG_3D unorm",
        ];
        let mut c = CsSpec::new(6 << 1 | 1 << 11, [4, 4, 1]);
        c.table = Some(5);
        c.used = vec![(0, 0, 5), (3, 8, 5)];
        let t = translate_full(&cs_blob(&lines, &c), None);
        validate(&t.words);
        let all = insts(&t.words);
        assert_eq!(count_op(&t.words, OP_IMAGE_FETCH), 2); // binding 0 and its unsigned twin
                                                           // OpTypeImage: result, sampled type, Dim (0 is 1D), ...; no Image1D / Sampled1D
        assert!(all.iter().filter(|i| i.0 == 25).all(|i| i.1[2] != 0));
        assert!(!all.iter().any(|i| i.0 == 17 && matches!(i.1[0], 43 | 44)));
        // the fetch's coordinate is a vector of two
        let fetch = all.iter().find(|i| i.0 == OP_IMAGE_FETCH).unwrap();
        let coord = fetch.1[3];
        let built = all
            .iter()
            .find(|i| i.0 == 80 && i.1[1] == coord)
            .expect("the coordinate is built");
        assert_eq!(built.1.len(), 4);
    }

    /// One sixteen-dword table load holds two image descriptors: the SRV at table dword 0 and
    /// the UAV at dword 8. `extra` follows the load and the copy.
    fn cs_image_pair(extra: &[&'static str]) -> ParsedShader {
        let mut lines = vec![
            "s_mov_b32 s2, s5",
            "s_mov_b32 s3, 0",
            "s_load_dwordx16 s[24:39], s[2:3], null",
            "v_mov_b32 v5, 0x10001",
            "s_waitcnt lgkmcnt(0)",
            "image_load v[8:11], v5, s[24:31] dmask:0xf dim:SQ_RSRC_IMG_2D unorm a16",
            "s_waitcnt vmcnt(0)",
            "v_mov_b32 v6, 0",
            "image_store v[8:11], [v0, v1, v6], s[32:39] dmask:0xf dim:SQ_RSRC_IMG_3D unorm",
        ];
        lines.extend(extra);
        let mut c = CsSpec::new(6 << 1 | 1 << 11, [4, 4, 1]);
        c.table = Some(5);
        c.used = vec![(0, 0, 5), (3, 8, 5)];
        cs_blob(&lines, &c)
    }

    #[test]
    fn a_sixteen_dword_table_load_holds_two_image_descriptors() {
        let t = translate_full(&cs_image_pair(&[]), None);
        validate(&t.words);
        assert!(t.images && t.storage_images);
        assert_eq!(count_op(&t.words, OP_IMAGE_FETCH), 2); // the SRV at +0, both sampled bindings
        assert_eq!(count_op(&t.words, OP_IMAGE_WRITE), 3); // the UAV at +0x20, by class
                                                           // the sizes of both descriptors may be read as numbers, the opaque words may not
        let sizes = ["s_lshr_b32 s10, s25, 30", "s_lshr_b32 s11, s33, 30"];
        validate(&translate_full(&cs_image_pair(&sizes), None).words);
        let (_, why) = refused_cs(&cs_image_pair(&["s_add_u32 s10, s32, 1"]));
        assert!(why.contains("word 8"), "{why}");
        let (_, why) = refused_cs(&cs_image_pair(&["s_add_u32 s10, s24, 1"]));
        assert!(why.contains("word 0"), "{why}");
    }

    /// An atomic and then `store` (one channel, `datum` the move that sets v10) on the UAV at
    /// table dword 0: with the atomic (`image_atomic_<op>`) the view is one 32-bit channel.
    fn cs_counter_store(
        atomic: Option<&str>,
        datum: &'static str,
        store: &'static str,
    ) -> ParsedShader {
        let op = atomic.map(|n| {
            format!("image_atomic_{n} v7, v5, s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm glc a16")
        });
        let mut lines = vec![
            "s_mov_b32 s2, s5",
            "s_mov_b32 s3, 0",
            "s_load_dwordx8 s[24:31], s[2:3], null",
            "v_mov_b32 v5, 0x10001",
            "v_mov_b32 v11, 0",
            "s_waitcnt lgkmcnt(0)",
        ];
        if let Some(op) = &op {
            lines.extend(["v_mov_b32 v7, 1", op]);
        }
        lines.extend([datum, store]);
        let mut c = CsSpec::new(6 << 1 | 1 << 11, [4, 4, 1]);
        c.table = Some(5);
        c.used = vec![(3, 0, 5)];
        cs_blob(&lines, &c)
    }

    #[test]
    fn a_one_channel_store_to_a_view_the_program_takes_atomics_on_writes_its_bits() {
        let d16 = "image_store v10, v5, s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm a16 d16";
        let plain = "image_store v10, v5, s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm a16";
        for (datum, store) in [
            ("v_mov_b32 v10, 0", d16),
            ("v_mov_b32 v10, 0", plain),
            ("v_mov_b32 v10, 0x8000", plain),
            ("v_mov_b32 v10, v0", plain),
        ] {
            let t = translate_full(&cs_counter_store(Some("add"), datum, store), None);
            validate(&t.words);
            assert_eq!(count_op(&t.words, OP_IMAGE_WRITE), 1, "{datum} {store}");
        }
        // a 16-bit datum that may be signed, the same image without the atomic that says
        // it is one integer channel, and a store of two channels stay refused
        let (_, why) = refused_cs(&cs_counter_store(Some("add"), "v_mov_b32 v10, 0x8000", d16));
        assert!(why.contains("below 0x8000"), "{why}");
        let (_, why) = refused_cs(&cs_counter_store(Some("add"), "v_mov_b32 v10, v0", d16));
        assert!(why.contains("below 0x8000"), "{why}");
        let (_, why) = refused_cs(&cs_counter_store(None, "v_mov_b32 v10, 0", plain));
        assert!(why.contains("dmask 0x1"), "{why}");
        let (_, why) = refused_cs(&cs_counter_store(
            Some("add"),
            "v_mov_b32 v10, 0",
            "image_store v[10:11], v5, s[24:31] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm a16",
        ));
        assert!(why.contains("dmask 0x3"), "{why}");
    }

    #[test]
    fn a_16_bit_store_next_to_a_swap_is_only_written_as_zero() {
        // An integer atomic proves an integer view, which extends a small half's bits; a
        // swap also runs on a float view, which would widen it to a float: only 0 is the
        // same texel either way.
        let d16 = "image_store v10, v5, s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm a16 d16";
        for (atomic, datum) in [
            ("add", "v_mov_b32 v10, 5"),
            ("umax", "v_mov_b32 v10, 0x7fff"),
            ("swap", "v_mov_b32 v10, 0"),
        ] {
            let t = translate_full(&cs_counter_store(Some(atomic), datum, d16), None);
            validate(&t.words);
            assert_eq!(count_op(&t.words, OP_IMAGE_WRITE), 1, "{atomic} {datum}");
        }
        let (_, why) = refused_cs(&cs_counter_store(Some("swap"), "v_mov_b32 v10, 5", d16));
        assert!(why.contains("as floats"), "{why}");
    }

    #[test]
    fn a_uav_is_read_and_a_srv_fetched_at_a_mip() {
        let t = translate_full(
            &cs_image_copy(&[
                "v_mov_b32 v7, 0",
                "image_load v[8:11], [v0, v1, v6], s[16:23] dmask:0xf dim:SQ_RSRC_IMG_3D unorm",
                "image_load_mip v[8:11], [v0, v1, v6, v7], s[24:31] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY unorm",
            ]),
            None,
        );
        assert_eq!(count_op(&t.words, OP_IMAGE_READ), 3); // one per numeric class of the view
        assert_eq!(count_op(&t.words, OP_IMAGE_FETCH), 4); // two fetches, each from both sampled bindings
    }

    #[test]
    fn numeric_image_sizes_do_not_choose_srv_or_uav_bindings() {
        let lines = [
            "s_mov_b32 s2, s5",
            "s_mov_b32 s3, 0",
            "s_load_dwordx8 s[24:31], s[2:3], null",
            "image_load v[8:11], v[0:1], s[24:31] dmask:0xf dim:SQ_RSRC_IMG_2D unorm",
            "s_lshr_b32 s10, s25, 30",
            "s_cmp_eq_u32 s10, 0",
        ];
        let mut c = CsSpec::new(6 << 1 | 1 << 11, [4, 4, 1]);
        c.table = Some(5);
        c.used = vec![(0, 0, 5)];
        let srv = translate_full(&cs_blob(&lines, &c), None);
        assert_eq!(count_op(&srv.words, OP_IMAGE_FETCH), 2); // binding 0 and its unsigned twin
        c.used[0].0 = 3;
        let uav = translate_full(&cs_blob(&lines, &c), None);
        assert_eq!(count_op(&uav.words, OP_IMAGE_READ), 3);
    }

    #[test]
    fn an_ambiguous_image_slot_selects_its_binding_from_the_view_record() {
        let lines = [
            "s_lshl_b32 s10, s4, 5",
            "s_add_u32 s2, s5, s10",
            "s_mov_b32 s3, 0",
            "s_load_dwordx8 s[24:31], s[2:3], null",
            "s_waitcnt lgkmcnt(0)",
            "image_load v[8:11], v[0:1], s[24:31] dmask:0xf dim:SQ_RSRC_IMG_2D unorm",
        ];
        let mut c = CsSpec::new(6 << 1 | 1 << 11, [4, 4, 1]);
        c.table = Some(5);
        c.used = vec![(0, 0, 5)];
        let t = translate_full(&cs_blob(&lines, &c), None);
        assert_eq!(count_op(&t.words, OP_IMAGE_FETCH), 2); // binding 0 and its unsigned twin
        assert_eq!(count_op(&t.words, OP_IMAGE_READ), 0);
        // With a UAV row, either binding can be selected at run time.
        c.used = vec![(0, 0, 5), (3, 8, 5)];
        let t = translate_full(&cs_blob(&lines, &c), None);
        assert_eq!(count_op(&t.words, OP_IMAGE_FETCH), 2); // binding 0 and its unsigned twin
        assert_eq!(count_op(&t.words, OP_IMAGE_READ), 3); // one per numeric class of the view
        assert!(t.images && t.storage_images && !t.memory_addresses);
        // Both kinds carry the size metadata, so a numeric size read keeps the selection.
        let mut numeric = lines.to_vec();
        numeric.insert(5, "s_and_b32 s4, s25, 0xc0000000");
        let t = translate_full(&cs_blob(&numeric, &c), None);
        assert_eq!(count_op(&t.words, OP_IMAGE_READ), 3); // one per numeric class
    }

    /// Two constant slots without exact used-resource rows: replay must supply their kind.
    fn cs_runtime_image_copy(inactive: bool) -> ParsedShader {
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "s_mov_b32 s2, s5",
            "s_mov_b32 s3, 0",
            "s_load_dwordx8 s[16:23], s[2:3], 0x20",
            "s_load_dwordx8 s[24:31], s[2:3], null",
            "v_mov_b32 v5, 0x10001",
            "v_mov_b32 v6, 0",
            "v_mov_b32 v8, 1.0",
            "v_mov_b32 v9, 1.0",
            "v_mov_b32 v10, 1.0",
            "v_mov_b32 v11, 1.0",
            "s_mov_b64 s[10:11], exec",
        ]);
        if inactive {
            lines.push("s_mov_b64 exec, 0");
        }
        lines.extend([
            "image_load v[8:11], v5, s[24:31] dmask:0xf dim:SQ_RSRC_IMG_2D unorm a16",
            // Repeat the load to check that one temporary is shared, with a fresh value.
            "image_load v[8:11], v5, s[24:31] dmask:0xf dim:SQ_RSRC_IMG_2D unorm a16",
            "image_store v[8:11], [v0, v1, v6], s[16:23] dmask:0xf dim:SQ_RSRC_IMG_3D unorm",
            "s_mov_b64 exec, s[10:11]",
            "buffer_store_dwordx4 v[8:11], off, s[12:15], 0",
        ]);
        let mut c = CsSpec::new(6 << 1 | 1 << 11, [1, 1, 1]);
        c.table = Some(5);
        c.used = vec![(3, 16, 5)]; // neither offset 0 nor 32 is named
        cs_blob(&lines, &c)
    }

    #[test]
    fn runtime_image_binding_selection_guards_accesses_and_reuses_one_vec4() {
        for inactive in [false, true] {
            let t = translate_full(&cs_runtime_image_copy(inactive), None);
            assert!(!t.memory_addresses);
            let ops = insts(&t.words);
            let v4 = ops.iter().find(|(op, a)| *op == 23 && a[2] == 4).unwrap().1[0];
            let ptr = ops
                .iter()
                .find(|(op, a)| *op == 32 && a[1..] == [7, v4])
                .unwrap()
                .1[0];
            // Two 16-byte Function variables, regardless of the number of image loads: the
            // binding selection's and the storage read's numeric-class selection's.
            assert_eq!(
                ops.iter()
                    .filter(|(op, a)| *op == 59 && a[0] == ptr && a[2] == 7)
                    .count(),
                2
            );
            let guarded: Vec<_> = ops
                .iter()
                .filter(|(op, _)| *op == 250)
                .map(|(_, a)| a[1])
                .collect();
            let mut block = 0;
            let mut loads = HashMap::new();
            for (op, a) in &ops {
                if *op == 248 {
                    block = a[0];
                } // Label
                if *op == 61 {
                    loads.insert(a[1], block);
                } // Load
                let image = match *op {
                    OP_IMAGE_FETCH | OP_IMAGE_READ => Some(a[2]),
                    OP_IMAGE_WRITE => Some(a[0]),
                    _ => None,
                };
                if let Some(image) = image {
                    assert!(guarded.contains(&block), "unguarded image access");
                    assert_eq!(loads[&image], block, "descriptor loaded before its guard");
                }
            }
            // the storage reads and write branch over the view's three numeric classes, the
            // fetches read both sampled bindings
            assert_eq!(count_op(&t.words, OP_IMAGE_FETCH), 4);
            assert_eq!(count_op(&t.words, OP_IMAGE_READ), 6);
            assert_eq!(count_op(&t.words, OP_IMAGE_WRITE), 3);
        }
    }

    #[test]
    fn dispatch_selects_runtime_image_bindings_and_preserves_inactive_results() {
        let gpu = device();
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for inactive in [false, true] {
            let t = translate_full(&cs_runtime_image_copy(inactive), None);
            for source in [None, Some(false), Some(true)] {
                let mut table = vec![0; 16];
                table[0] = u32::from_le_bytes(*b"nVEW");
                table[1] = if source.is_some() {
                    2
                } else if inactive {
                    u32::MAX // even the record must not be dereferenced outside EXEC
                } else {
                    0
                };
                table[8] = table[0];
                let mut images = vec![StageImage {
                    index: 3,
                    storage: true,
                    three_d: true,
                    extent: [1, 1, 1],
                    texels: vec![-1.0; 4],
                    wide: false,
                    format: None,
                }];
                if let Some(storage) = source {
                    images.push(StageImage {
                        index: 2,
                        storage,
                        three_d: false,
                        extent: [2, 2, 1],
                        texels: (0..16).map(|k| k as f32).collect(),
                        wide: false,
                        format: None,
                    });
                }
                for destination in [0, 2, 3] {
                    // A sampled 2D source is deliberately also the destination of a 3D
                    // store: its tag must prevent touching the unbound storage descriptor.
                    if destination == 2 && source != Some(false) {
                        continue;
                    }
                    table[9] = destination;
                    let Some(g) = gpu else { continue };
                    let (out, back) = g
                        .run_stage(&t.words, [1, 1, 1], &[], &[(5, table.clone())], &images, 4)
                        .unwrap();
                    let expected = if inactive {
                        vec![1.0; 4]
                    } else if source.is_none() {
                        vec![0.0; 4]
                    } else {
                        vec![12.0, 13.0, 14.0, 15.0]
                    };
                    assert_eq!(
                        out,
                        expected
                            .iter()
                            .map(|f| f32::to_bits(*f))
                            .collect::<Vec<_>>(),
                        "source {source:?}, inactive {inactive}"
                    );
                    let written = if inactive || destination != 3 {
                        vec![-1.0; 4]
                    } else {
                        expected
                    };
                    assert_eq!(
                        back[0], written,
                        "source {source:?}, destination {destination}, inactive {inactive}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_d16_image_load_packs_its_channels_as_half_pairs() {
        for dmask in ["0xf", "0x7"] {
            let load = format!(
                "image_load v[8:9], v[0:1], s[24:31] dmask:{dmask} dim:SQ_RSRC_IMG_2D unorm d16"
            );
            let lines = [
                "s_mov_b32 s2, s5",
                "s_mov_b32 s3, 0",
                "s_load_dwordx8 s[24:31], s[2:3], null",
                "s_waitcnt lgkmcnt(0)",
                load.as_str(),
            ];
            let mut c = CsSpec::new(6 << 1 | 1 << 11, [4, 4, 1]);
            c.table = Some(5);
            c.used = vec![(0, 0, 5)];
            let t = translate_full(&cs_blob(&lines, &c), None);
            assert_eq!(count_op(&t.words, OP_IMAGE_FETCH), 2); // binding 0 and its unsigned twin
                                                               // two dwords, each a PackHalf2x16
            let packs = insts(&t.words)
                .iter()
                .filter(|(op, o)| *op == 12 && o[3] == 58)
                .count();
            assert_eq!(packs, 2, "dmask {dmask}");
        }
    }

    #[test]
    fn unsupported_image_forms_are_refused_by_name() {
        // a store of two channels
        let (chunk, op) = refused_cs(&cs_image_copy(&[
            "image_store v[8:9], [v0, v1, v6], s[16:23] dmask:0x3 dim:SQ_RSRC_IMG_3D unorm",
        ]));
        assert_eq!(chunk, 9);
        assert!(op.contains("dmask"), "{op}");
        // a store to a slot the used rows call an SRV
        let mut lines = vec![
            "s_mov_b32 s2, s5",
            "s_mov_b32 s3, 0",
            "s_load_dwordx8 s[24:31], s[2:3], null",
            "s_waitcnt lgkmcnt(0)",
            "v_mov_b32 v6, 0",
            "v_mov_b32 v8, 0",
            "v_mov_b32 v9, 0",
            "v_mov_b32 v10, 0",
            "v_mov_b32 v11, 0",
            "image_store v[8:11], [v0, v1, v6], s[24:31] dmask:0xf dim:SQ_RSRC_IMG_3D unorm",
        ];
        let mut c = CsSpec::new(6 << 1 | 1 << 11, [4, 4, 1]);
        c.table = Some(5);
        c.used = vec![(0, 0, 5), (3, 8, 5)];
        let (_, op) = refused_cs(&cs_blob(&lines, &c));
        assert!(op.contains("image_store") && op.contains("kind 0"), "{op}");
        // a slot no used row names
        c.used = vec![(3, 8, 5)];
        lines[9] =
            "image_load_mip v[8:11], [v0, v1, v6], s[24:31] dmask:0xf dim:SQ_RSRC_IMG_2D unorm";
        // a *_mip load of it reads by the record's tag: fetched as an SRV, read as a UAV
        let t = translate_full(&cs_blob(&lines, &c), None);
        assert_eq!(count_op(&t.words, OP_IMAGE_FETCH), 2); // binding 0 and its unsigned twin
        assert_eq!(count_op(&t.words, OP_IMAGE_READ), 3);
        // a *_mip store to it would write level 0: refused
        lines[9] =
            "image_store_mip v[8:11], [v0, v1, v6], s[24:31] dmask:0xf dim:SQ_RSRC_IMG_2D unorm";
        let (_, op) = refused_cs(&cs_blob(&lines, &c));
        assert!(
            op.contains("image_store_mip") && op.contains("no used-resource row"),
            "{op}"
        );
    }

    const OP_IMAGE_TEXEL_POINTER: u32 = 60;
    const OP_ATOMIC_COMPARE_EXCHANGE: u32 = 230;
    const OP_ATOMIC_UMIN: u32 = 237;

    #[test]
    fn image_atomics_go_through_a_texel_pointer_of_an_r32ui_image() {
        let umin = "image_atomic_umin v8, [v0, v1], s[16:23] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm";
        let t = translate_full(&cs_image_copy(&[umin]), None);
        let w = &t.words;
        assert!(t.storage_images);
        assert_eq!(count_op(w, OP_IMAGE_TEXEL_POINTER), 1);
        assert_eq!(count_op(w, OP_ATOMIC_UMIN), 1);
        // OpTypeImage %uint 2D, non-arrayed, storage, R32ui
        assert!(insts(w)
            .iter()
            .any(|(op, o)| *op == 25 && o[2] == 1 && o[3..] == [0, 0, 0, 2, 33]));
        // the store's three arrays (one per numeric class) and the atomic's alias binding 1
        assert_eq!(count(w, BINDING, &[1]), 4);
        // glc: the old value comes back; cmpswap takes {new, compared}
        let t = translate_full(
            &cs_image_copy(&[
                "image_atomic_umin v8, [v0, v1], s[16:23] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm glc",
                "image_atomic_cmpswap v[8:9], [v0, v1], s[16:23] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm glc",
            ]),
            None,
        );
        assert_eq!(count_op(&t.words, OP_ATOMIC_UMIN), 1);
        assert_eq!(count_op(&t.words, OP_ATOMIC_COMPARE_EXCHANGE), 1);
        assert_eq!(count_op(&t.words, OP_IMAGE_TEXEL_POINTER), 2);
    }

    #[test]
    fn a_64_bit_image_atomic_goes_through_the_r64_view_of_binding_3() {
        for (op, regs, dmask) in [
            ("swap", "v[8:9]", 3),
            ("add", "v[8:9]", 3),
            ("sub", "v[8:9]", 3),
            ("umin", "v[8:9]", 3),
            ("umax", "v[8:9]", 3),
            ("and", "v[8:9]", 3),
            ("or", "v[8:9]", 3),
            ("xor", "v[8:9]", 3),
            ("cmpswap", "v[8:11]", 15),
        ] {
            let line = format!(
                "image_atomic_{op} {regs}, [v0, v1], s[16:23] dmask:{dmask:#x} dim:SQ_RSRC_IMG_2D unorm glc"
            );
            let line: &'static str = Box::leak(line.into_boxed_str());
            let t = translate_full(&cs_image_copy(&[line]), None);
            let w = &t.words;
            assert_eq!(count_op(w, OP_IMAGE_TEXEL_POINTER), 1, "{op}");
            // OpTypeImage %ulong 2D, non-arrayed, storage, R64ui; binding 3
            assert!(
                insts(w)
                    .iter()
                    .any(|(o, a)| *o == 25 && a[3..] == [0, 0, 0, 2, 40]),
                "{op}"
            );
            assert_eq!(count(w, BINDING, &[3]), 1, "{op}");
            // Int64ImageEXT (5016) and Int64Atomics (12)
            let caps: Vec<u32> = insts(w)
                .iter()
                .filter(|(o, _)| *o == 17)
                .map(|(_, a)| a[0])
                .collect();
            assert!(caps.contains(&5016) && caps.contains(&12), "{op}: {caps:?}");
        }
    }

    #[test]
    fn unsupported_image_atomics_are_refused_by_name() {
        // 64-bit, on a host without `shaderImageInt64Atomics`
        let p = cs_image_copy(&[
            "image_atomic_umax v[8:9], [v0, v1], s[16:23] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm",
        ]);
        let host = crate::shader::spirv::Host {
            image_int64: false,
            ..Default::default()
        };
        let op = match io::translate_stage_on(&p, &[], None, 64, host) {
            Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => u.op,
            r => panic!("{:?}", r.map(|t| t.words.len())),
        };
        assert!(op.contains("64-bit image_atomic_umax"), "{op}");
        // signed: the table's refusal
        let (chunk, op) = refused_cs(&cs_image_copy(&[
            "image_atomic_smin v8, [v0, v1], s[16:23] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
        ]));
        assert_eq!((chunk, op.as_str()), (9, "image_atomic_smin"));
        // on the slot the rows call an SRV
        let (_, op) = refused_cs(&cs_image_copy(&[
            "image_atomic_umin v8, [v0, v1], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
        ]));
        assert!(
            op.contains("image_atomic_umin on a resource of kind 0"),
            "{op}"
        );
    }

    #[test]
    fn a_pixel_image_atomic_takes_its_slot_as_a_uav() {
        // a pixel program has no used-resource rows: only a UAV takes an atomic
        let lines = [
            "v_mov_b32 v0, 0",
            "v_mov_b32 v8, 0",
            "s_mov_b32 s9, 0",
            "s_load_dwordx8 s[0:7], s[8:9], 0x20",
            "s_waitcnt lgkmcnt(0)",
            "image_atomic_or v8, v[0:1], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
        ];
        let t = translate_full(&ps_tables(&ps_after(&[], &lines)), None);
        assert!(t.storage_images);
        assert_eq!(count_op(&t.words, 241), 1); // OpAtomicOr
    }

    #[test]
    fn dpp_row_shifts_require_complete_rows_in_compute_or_mesh() {
        let row = "v_mov_b32_dpp v2, v1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1";
        for lanes in [16, 32, 64] {
            let p = cs_blob(&["v_mov_b32 v1, 0", row], &CsSpec::new(0, [lanes, 1, 1]));
            let words = translate(&p, None);
            assert_eq!(count_op(&words, 345), 1); // GroupNonUniformShuffle
        }
        let p = cs_blob(&["v_mov_b32 v1, 0", row], &CsSpec::new(0, [8, 1, 1]));
        assert!(refused(&p).1.contains("not divisible by 16"));
        let p = ps_tables(&ps_after(&TEX_CONST_SAMPLER, &[row]));
        assert!(refused(&p).1.contains("outside compute or mesh"));
    }

    #[test]
    fn compute_entries_the_translation_does_not_provide_are_refused() {
        let lines = ["s_mov_b32 s12, s0"];
        let base = 4 << 1 | 1 << 11;
        for (rsrc2, flags, what) in [
            (base | 0x400, 0xa0000, "thread-group info"),
            (base | 1, 0xa0000, "scratch"),
        ] {
            let mut c = CsSpec::new(rsrc2, [8, 8, 1]);
            c.flags = flags;
            let (chunk, op) = refused_cs(&cs_blob(&lines, &c));
            assert_eq!(chunk, 10);
            assert!(op.contains(what), "{op}");
        }
    }

    #[test]
    fn buffer_atomic_or_uses_a_guarded_device_atomic_and_returns_with_glc() {
        for line in [
            "buffer_atomic_or v2, off, s[12:15], 0 offset:16",
            "buffer_atomic_or v2, v1, s[12:15], 0 offen offset:16 glc",
            "buffer_atomic_or v2, v[0:1], s[12:15], 0 idxen offen glc",
        ] {
            let mut lines = CS_BUFFER.to_vec();
            lines.extend(["v_mov_b32 v1, 0", "v_mov_b32 v2, -1", line]);
            lines.push("buffer_store_dword v2, off, s[12:15], 0 offset:256");
            let t = translate_full(&cs_blob(&lines, &CsSpec::new(4 << 1, [64, 1, 1])), None);
            let ops = insts(&t.words);
            let atomics: Vec<_> = ops.iter().filter(|(op, _)| *op == 241).collect();
            assert_eq!(atomics.len(), 1, "{line}");
            // AtomicOr %uint %result %pointer %Device %Relaxed %data
            let a = &atomics[0].1;
            assert!(ops.iter().any(|(op, o)| *op == 43 && o[1..] == [a[3], 1]));
            assert!(ops.iter().any(|(op, o)| *op == 43 && o[1..] == [a[4], 0]));
            assert!(count_op(&t.words, 250) > 0); // guarded by bounds and EXEC
        }
    }

    #[test]
    fn buffer_atomic_add_and_umax_use_their_native_device_atomics() {
        // (instruction, SPIR-V opcode: AtomicIAdd, AtomicUMax)
        for (line, opcode) in [
            ("buffer_atomic_add v2, off, s[12:15], 0 offset:16", 234),
            (
                "buffer_atomic_add v2, v1, s[12:15], 0 offen offset:16 glc",
                234,
            ),
            ("buffer_atomic_umax v2, off, s[12:15], 0 offset:16", 239),
        ] {
            let mut lines = CS_BUFFER.to_vec();
            lines.extend(["v_mov_b32 v1, 0", "v_mov_b32 v2, -1", line]);
            lines.push("buffer_store_dword v2, off, s[12:15], 0 offset:256");
            let t = translate_full(&cs_blob(&lines, &CsSpec::new(4 << 1, [64, 1, 1])), None);
            let ops = insts(&t.words);
            let atomics: Vec<_> = ops.iter().filter(|(op, _)| *op == opcode).collect();
            assert_eq!(atomics.len(), 1, "{line}");
            let a = &atomics[0].1;
            assert!(ops.iter().any(|(op, o)| *op == 43 && o[1..] == [a[3], 1]));
            assert!(ops.iter().any(|(op, o)| *op == 43 && o[1..] == [a[4], 0]));
            assert!(count_op(&t.words, 250) > 0); // guarded by bounds and EXEC
        }
    }

    #[test]
    fn buffer_atomic_umin_uses_the_existing_guarded_unsigned_device_atomic() {
        for line in [
            "buffer_atomic_umin v2, off, s[12:15], 0 offset:16",
            "buffer_atomic_umin v2, v1, s[12:15], 0 offen offset:16 glc",
            "buffer_atomic_umin v2, v[0:1], s[12:15], 0 idxen offen glc",
        ] {
            let mut lines = CS_BUFFER.to_vec();
            lines.extend(["v_mov_b32 v1, 0", "v_mov_b32 v2, -1", line]);
            lines.push("buffer_store_dword v2, off, s[12:15], 0 offset:256");
            let t = translate_full(&cs_blob(&lines, &CsSpec::new(4 << 1, [64, 1, 1])), None);
            let ops = insts(&t.words);
            let atomics: Vec<_> = ops.iter().filter(|(op, _)| *op == 237).collect();
            assert_eq!(atomics.len(), 1, "{line}"); // OpAtomicUMin, not signed min
            let a = &atomics[0].1;
            assert!(ops.iter().any(|(op, o)| *op == 43 && o[1..] == [a[3], 1]));
            assert!(ops.iter().any(|(op, o)| *op == 43 && o[1..] == [a[4], 0]));
            assert!(count_op(&t.words, 250) > 0);
        }
    }

    // (operation, suffix, SPIR-V opcode, initial, data, expected)
    const DS32_VALUES: [(&str, &str, u32, u32, u32, u32); 13] = [
        ("add", "u32", 234, 0xffff_ffff, 2, 1),
        ("sub", "u32", 235, 0, 1, 0xffff_ffff),
        ("min", "i32", 236, 0x8000_0000, 7, 0x8000_0000),
        ("max", "i32", 238, 0xffff_ffff, 7, 7),
        ("min", "u32", 237, 0x8000_0000, 7, 7),
        ("max", "u32", 239, 0xffff_ffff, 7, 0xffff_ffff),
        ("min", "i32", 236, 7, 0xffff_ffff, 0xffff_ffff),
        ("max", "i32", 238, 7, 0x8000_0000, 7),
        ("min", "u32", 237, 7, 0xffff_ffff, 7),
        ("and", "b32", 240, 0xaaff_55ff, 0x1234_5678, 0x0234_5478),
        ("or", "b32", 241, 0xaaff_5500, 0x1234_5678, 0xbaff_5778),
        ("xor", "b32", 242, 0xaaff_5500, 0x1234_5678, 0xb8cb_0378),
        ("wrxchg", "b32", 229, 0xffff_ffff, 7, 7),
    ];

    fn ds32_line(op: &str, suffix: &str, ret: bool, offset: u32) -> String {
        let rtn = if ret { "_rtn" } else { "" };
        let dst = if ret { "v6, " } else { "" };
        format!("ds_{op}{rtn}_{suffix} {dst}v1, v2 offset:{offset}")
    }

    fn ds32_value_program(
        op: &str,
        suffix: &str,
        initial: u32,
        data: u32,
        ret: bool,
        wide: bool,
    ) -> ParsedShader {
        let mut lines: Vec<String> = CS_BUFFER.iter().map(|s| s.to_string()).collect();
        lines.extend([
            "v_lshlrev_b32 v1, 2, v0".into(),
            format!("v_mov_b32 v2, {initial:#x}"),
            "ds_write_b32 v1, v2".into(),
            "s_barrier".into(),
        ]);
        if wide {
            // Force qword storage without touching the values under test. The
            // last four bytes are a valid dword even though not a complete qword.
            lines.extend([
                "v_mov_b32 v3, 0".into(),
                "v_mov_b32 v4, 0".into(),
                "v_mov_b32 v5, 0".into(),
                "ds_add_u64 v3, v[4:5] offset:0".into(),
                "s_barrier".into(),
            ]);
        }
        lines.extend([
            format!("v_mov_b32 v2, {data:#x}"),
            "v_mov_b32 v6, 0x11".into(),
            // offset uses both bytes; lanes 0..63 cover both halves in wide mode.
            ds32_line(op, suffix, ret, 260),
            "s_barrier".into(),
            "ds_read_b32 v8, v1 offset:260".into(),
            "buffer_store_dword v6, v1, s[12:15], 0 offen".into(),
            "buffer_store_dword v8, v1, s[12:15], 0 offen offset:256".into(),
        ]);
        // Initialize the actual target separately, before the atomic.
        lines.insert(CS_BUFFER.len() + 2, "ds_write_b32 v1, v2 offset:260".into());
        let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
        c.lds = 516;
        cs_blob(&lines.iter().map(String::as_str).collect::<Vec<_>>(), &c)
    }

    #[test]
    fn lds_32_bit_atomics_validate_with_dword_and_qword_backing() {
        for &(op, suffix, opcode, initial, data, _) in &DS32_VALUES {
            for ret in [false, true] {
                if op == "wrxchg" && !ret {
                    continue;
                }
                for wide in [false, true] {
                    let p = ds32_value_program(op, suffix, initial, data, ret, wide);
                    let t = translate_full(&p, None);
                    let ops = insts(&t.words);
                    assert_eq!(ops.iter().filter(|(o, a)| *o == 59 && a[2] == 4).count(), 1);
                    if wide {
                        assert!(count_op(&t.words, 230) > 0); // CAS preserves neighbouring half
                    } else {
                        assert_eq!(count_op(&t.words, opcode), 1, "{op}_{suffix}");
                        assert!(!ops.iter().any(|(o, a)| *o == 17 && a == &[12]));
                        let a = &ops.iter().find(|(o, _)| *o == opcode).unwrap().1;
                        assert!(ops.iter().any(|(o, a2)| *o == 43 && a2[1..] == [a[3], 2]));
                        assert!(ops.iter().any(|(o, a2)| *o == 43 && a2[1..] == [a[4], 0]));
                        let host = crate::shader::spirv::Host {
                            shared_int64: false,
                            ..Default::default()
                        };
                        validate(
                            &io::translate_stage_on(&p, &[], None, 64, host)
                                .unwrap()
                                .words,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn lds_32_bit_atomics_refuse_gds_and_absent_lds() {
        let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
        c.lds = 512;
        let lines = [
            "s_mov_b32 m0, -1",
            "v_mov_b32 v1, 0",
            "v_mov_b32 v2, 1",
            "ds_add_u32 v1, v2 offset:0 gds",
        ];
        assert!(refused_cs(&cs_blob(&lines, &c)).1.contains("on GDS"));
        c.lds = 0;
        assert!(refused_cs(&cs_blob(
            &[
                "v_mov_b32 v1, 0",
                "v_mov_b32 v2, 1",
                "ds_add_u32 v1, v2 offset:0"
            ],
            &c
        ))
        .1
        .contains("no LDS"));
    }

    #[test]
    fn dispatch_runs_32_bit_lds_atomics_in_both_backing_widths() {
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for &(op, suffix, _, initial, data, expected) in &DS32_VALUES {
            for ret in [false, true] {
                if op == "wrxchg" && !ret {
                    continue;
                }
                for wide in [false, true] {
                    if wide && !g.shared_int64 {
                        continue;
                    }
                    let t = translate_full(
                        &ds32_value_program(op, suffix, initial, data, ret, wide),
                        None,
                    );
                    let (out, _) = g
                        .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 128)
                        .unwrap();
                    for lane in 0..64 {
                        assert_eq!(
                            out[lane],
                            if ret { initial } else { 0x11 },
                            "{op}_{suffix}, return {ret}, wide {wide}, old lane {lane}"
                        );
                        assert_eq!(
                            out[64 + lane],
                            expected,
                            "{op}_{suffix}, wide {wide}, new lane {lane}"
                        );
                    }
                }
            }
        }
    }

    fn ds32_masked_and_partial(wide: bool) -> ParsedShader {
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "v_lshlrev_b32 v1, 2, v0",
            "v_add_nc_u32 v2, 100, v0",
            "ds_write_b32 v1, v2",
            "s_barrier",
        ]);
        if wide {
            lines.extend([
                "v_mov_b32 v3, 0",
                "v_mov_b32 v4, 0",
                "v_mov_b32 v5, 0",
                "ds_add_u64 v3, v[4:5] offset:0",
                "s_barrier",
            ]);
        }
        lines.extend([
            "v_mov_b32 v2, 1",
            "v_mov_b32 v6, 0x11",
            "v_and_b32 v10, 1, v0",
            "[w64] v_cmp_eq_u32 vcc, 1, v10",
            "s_and_saveexec_b64 s[10:11], vcc",
            "ds_add_rtn_u32 v6, v1, v2 offset:0",
            "s_mov_b64 exec, s[10:11]",
            "s_barrier",
            "ds_read_b32 v8, v1",
            "buffer_store_dword v6, v1, s[12:15], 0 offen",
            "buffer_store_dword v8, v1, s[12:15], 0 offen offset:256",
        ]);
        let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
        c.lds = 252;
        cs_blob(&lines, &c)
    }

    /// A computed `global_load` is refused, unless it belongs to a ray walk whose rays all miss.
    #[test]
    fn global_load_of_a_computed_address_translates_only_in_a_walk_with_ray_tracing_off() {
        let load = "global_load_dword v4, v[2:3], off";
        let walk = "image_bvh64_intersect_ray v[20:23], [v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12], s[4:7]";
        let operands: Vec<String> = (1..13).map(|v| format!("v_mov_b32 v{v}, 0")).collect();
        let mut prelude = CS_BUFFER.to_vec();
        prelude.extend(operands.iter().map(String::as_str));
        // the node test's descriptor
        prelude.extend([
            "s_mov_b32 s4, 0",
            "s_brev_b32 s5, 1",
            "s_mov_b32 s6, -1",
            "s_mov_b32 s7, 0x890003ff",
        ]);
        let refusal = |lines: &[&str], on: bool| {
            let mut all = prelude.clone();
            all.extend(lines);
            let mut c = CsSpec::new(3 << 1, [1, 1, 1]);
            c.constants = Some(3);
            crate::shader::spirv::emit::TEST_TITLE_RT.set(Some(on));
            let r = io::translate_stage(&cs_blob(&all, &c), &[], None, 64);
            crate::shader::spirv::emit::TEST_TITLE_RT.set(None);
            r.map(|t| validate(&t.words)).is_err()
        };
        assert!(refusal(&[load], false), "no walk");
        assert!(!refusal(&[walk, load], false), "walk, off");
        assert!(refusal(&[walk, load], true), "walk, on");

        // the structure's header, read through a pointer that was itself loaded
        let header = [
            walk,
            "s_mov_b32 s3, s1",
            "s_lshr_b64 s[8:9], s[2:3], 3",
            "s_load_dwordx2 s[2:3], s[8:9], 0x0",
            "s_load_dword s4, s[2:3], 0x0",
        ];
        let reads_memory = |lines: &[&str], on: bool| {
            let mut all = prelude.clone();
            all.extend(lines);
            let mut c = CsSpec::new(3 << 1, [1, 1, 1]);
            c.constants = Some(3);
            crate::shader::spirv::emit::TEST_TITLE_RT.set(Some(on));
            let t = translate_full(&cs_blob(&all, &c), None);
            crate::shader::spirv::emit::TEST_TITLE_RT.set(None);
            t.memory_addresses
        };
        assert!(reads_memory(&header[1..], false), "no walk");
        assert!(!reads_memory(&header, false), "walk, off");
        assert!(reads_memory(&header, true), "walk, on");
    }

    /// One ray against hand-built nodes in title memory, addressed with the 64-bit form on a
    /// descriptor of base 0: the four dwords of each test are the hardware's.
    #[test]
    fn dispatch_intersects_rays_with_bvh_box_and_triangle_nodes() {
        const NONE: u32 = u32::MAX;
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "s_mov_b32 s3, s1",
            "s_lshr_b64 s[8:9], s[2:3], 3",
            "s_mov_b32 s4, 0",
            "s_brev_b32 s5, 1",
            "s_mov_b32 s6, -1",
            "s_mov_b32 s7, 0x890003ff",
            "s_mov_b32 s10, s2",
            "s_mov_b32 s11, s3",
            "v_mov_b32 v3, 0x42c80000",
            "v_mov_b32 v4, 0.25",
            "v_mov_b32 v5, 0.25",
            "v_mov_b32 v6, -1.0",
            "v_mov_b32 v7, 0",
            "v_mov_b32 v8, 0",
            "v_mov_b32 v9, 1.0",
            "v_mov_b32 v10, 0x7f800000",
            "v_mov_b32 v11, 0x7f800000",
            "v_mov_b32 v12, 1.0",
            "v_mov_b32 v1, s8",
            "v_add_nc_u32 v1, 5, v1",
            "v_mov_b32 v2, s9",
            "image_bvh64_intersect_ray v[20:23], [v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12], s[4:7]",
            "buffer_store_dwordx4 v[20:23], off, s[12:15], 0",
            "v_mov_b32 v1, s8",
            "v_add_nc_u32 v1, 20, v1",
            "v_mov_b32 v2, s9",
            "image_bvh64_intersect_ray v[20:23], [v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12], s[4:7]",
            "buffer_store_dwordx4 v[20:23], off, s[12:15], 0 offset:16",
            "v_mov_b32 v1, s8",
            "v_add_nc_u32 v1, 24, v1",
            "v_mov_b32 v2, s9",
            "image_bvh64_intersect_ray v[20:23], [v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12], s[4:7]",
            "buffer_store_dwordx4 v[20:23], off, s[12:15], 0 offset:32",
            "v_mov_b32 v1, s8",
            "v_add_nc_u32 v1, 30, v1",
            "v_mov_b32 v2, s9",
            "image_bvh64_intersect_ray v[20:23], [v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12], s[4:7]",
            "buffer_store_dwordx4 v[20:23], off, s[12:15], 0 offset:48",
            "s_mov_b32 s5, 0",
            "v_mov_b32 v1, s8",
            "v_add_nc_u32 v1, 5, v1",
            "v_mov_b32 v2, s9",
            "image_bvh64_intersect_ray v[20:23], [v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12], s[4:7]",
            "buffer_store_dwordx4 v[20:23], off, s[12:15], 0 offset:64",
            "v_mov_b32 v3, 0x40600000",
            "v_mov_b32 v1, s8",
            "v_add_nc_u32 v1, 5, v1",
            "v_mov_b32 v2, s9",
            "image_bvh64_intersect_ray v[20:23], [v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12], s[4:7]",
            "buffer_store_dwordx4 v[20:23], off, s[12:15], 0 offset:80",
            "v_mov_b32 v4, 2.0",
            "v_mov_b32 v5, 2.0",
            "v_mov_b32 v1, s8",
            "v_add_nc_u32 v1, 24, v1",
            "v_mov_b32 v2, s9",
            "image_bvh64_intersect_ray v[20:23], [v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12], s[4:7]",
            "buffer_store_dwordx4 v[20:23], off, s[12:15], 0 offset:96",
        ]);
        let mut c = CsSpec::new(3 << 1, [1, 1, 1]);
        c.constants = Some(3);
        let translate = |on: bool| {
            crate::shader::spirv::emit::TEST_TITLE_RT.set(Some(on));
            let t = translate_full(&cs_blob(&lines, &c), None);
            crate::shader::spirv::emit::TEST_TITLE_RT.set(None);
            t
        };
        let (t, off) = (translate(true), translate(false));
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        // the boxes: z 5..6, z 2..3, one the ray passes, and one with no child
        let boxes: [[f32; 6]; 4] = [
            [0.0, 0.0, 5.0, 1.0, 1.0, 6.0],
            [0.0, 0.0, 2.0, 1.0, 1.0, 3.0],
            [5.0, 0.0, 0.0, 6.0, 1.0, 6.0],
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        ];
        let mut node = vec![0u32; 64];
        for at in [0, 32] {
            node[at..at + 4].copy_from_slice(&[0x10, 0x18, 0x20, NONE]);
        }
        let half = |x: f32| match x as u32 {
            0 => 0u32,
            1 => 0x3c00,
            2 => 0x4000,
            3 => 0x4200,
            5 => 0x4500,
            _ => 0x4600,
        };
        for (n, v) in boxes.iter().flatten().enumerate() {
            node[4 + n] = v.to_bits();
            node[36 + n / 2] |= half(*v) << (16 * (n % 2));
        }
        // triangle node: vertices (0,0,0) (1,0,0) (0,1,0) (1,1,0), I on vertex 1, J on 2
        let vertices: [f32; 12] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        for (n, v) in vertices.iter().enumerate() {
            node[48 + n] = v.to_bits();
        }
        node[63] = 9;

        let (missed, _) = g
            .run_stage(&off.words, [1, 1, 1], &[], &[(2, node.clone())], &[], 64)
            .unwrap();
        let (out, _) = g
            .run_stage(&t.words, [1, 1, 1], &[], &[(2, node)], &[], 64)
            .unwrap();
        let f = f32::to_bits;
        let want: [(&str, [u32; 4]); 7] = [
            ("box32 sorted", [0x18, 0x10, NONE, NONE]),
            ("box16 sorted", [0x18, 0x10, NONE, NONE]),
            ("triangle hit", [f(-1.0), f(-1.0), f(-0.25), f(-0.25)]),
            ("instance", [NONE; 4]),
            ("box32 unsorted", [0x10, 0x18, NONE, NONE]),
            ("short extent", [NONE, 0x18, NONE, NONE]),
            ("triangle miss", [f(f32::INFINITY), f(1.0), 0, 0]),
        ];
        for (k, (what, w)) in want.iter().enumerate() {
            assert_eq!(&out[4 * k..4 * k + 4], w, "{what}");
        }

        // with the title's ray tracing off every ray misses, whatever the nodes hold
        let miss = [f(f32::INFINITY), f(1.0), 0, 0];
        for (k, (what, _)) in want.iter().enumerate() {
            // a box node names no child; a triangle or instance node is the triangle miss
            let w = if what.starts_with("box") || *what == "short extent" {
                [NONE; 4]
            } else {
                miss
            };
            assert_eq!(&missed[4 * k..4 * k + 4], &w, "off: {what}");
        }
    }

    #[test]
    fn lds_32_bit_masked_and_out_of_bounds_atomics_validate() {
        for wide in [false, true] {
            translate_full(&ds32_masked_and_partial(wide), None);
        }
    }

    #[test]
    fn dispatch_preserves_inactive_32_bit_lds_results_and_drops_out_of_bounds_updates() {
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for wide in [false, true] {
            if wide && !g.shared_int64 {
                continue;
            }
            let t = translate_full(&ds32_masked_and_partial(wide), None);
            let (out, _) = g
                .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 128)
                .unwrap();
            for lane in 0..64 {
                let active = lane % 2 == 1;
                let old = if lane == 63 { 0 } else { 100 + lane as u32 };
                assert_eq!(
                    out[lane],
                    if active { old } else { 0x11 },
                    "wide {wide}, old lane {lane}"
                );
                assert_eq!(
                    out[64 + lane],
                    if lane == 63 {
                        0
                    } else {
                        old + u32::from(active)
                    },
                    "wide {wide}, new lane {lane}"
                );
            }
        }
    }

    fn ds32_contended(wide: bool) -> ParsedShader {
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "v_lshlrev_b32 v1, 2, v0",
            "v_mov_b32 v2, 0",
            "ds_write_b32 v1, v2",
            "s_barrier",
            "v_mov_b32 v1, 0",
            "v_mov_b32 v2, 1",
        ]);
        if wide {
            lines.extend([
                "v_mov_b32 v3, 0",
                "ds_add_u64 v1, v[2:3] offset:0",
                "s_barrier",
            ]);
        }
        lines.extend([
            "ds_add_rtn_u32 v6, v1, v2 offset:0",
            "s_barrier",
            "ds_read_b32 v8, v1",
            "ds_read_b32 v9, v1 offset:4",
            "v_lshlrev_b32 v1, 2, v0",
            "buffer_store_dword v6, v1, s[12:15], 0 offen",
            "buffer_store_dword v8, v1, s[12:15], 0 offen offset:256",
            "buffer_store_dword v9, v1, s[12:15], 0 offen offset:512",
        ]);
        let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
        c.lds = 256;
        cs_blob(&lines, &c)
    }

    #[test]
    fn lds_32_bit_contended_fixtures_validate() {
        for wide in [false, true] {
            translate_full(&ds32_contended(wide), None);
        }
    }

    #[test]
    fn dispatch_serializes_32_bit_lds_adds_and_shares_values_with_qword_atomics() {
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for wide in [false, true] {
            if wide && !g.shared_int64 {
                continue;
            }
            let t = translate_full(&ds32_contended(wide), None);
            let (out, _) = g
                .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 192)
                .unwrap();
            let base = if wide { 64 } else { 0 };
            let mut returned = out[..64].to_vec();
            returned.sort_unstable();
            assert_eq!(returned, (base..base + 64).collect::<Vec<_>>());
            for lane in 0..64 {
                assert_eq!(out[64 + lane], base + 64);
                assert_eq!(out[128 + lane], 0); // untouched neighbouring dword
            }
        }
    }

    fn buffer_umin_values(initial: u32, data: u32, ret: bool) -> ParsedShader {
        let mut lines: Vec<String> = CS_BUFFER.iter().map(|s| s.to_string()).collect();
        lines.extend([
            "v_lshlrev_b32 v1, 2, v0".into(),
            format!("v_mov_b32 v2, {initial:#x}"),
            "buffer_store_dword v2, v1, s[12:15], 0 offen".into(),
            "s_waitcnt vmcnt(0)".into(),
            format!("v_mov_b32 v2, {data:#x}"),
            format!(
                "buffer_atomic_umin v2, v1, s[12:15], 0 offen{}",
                if ret { " glc" } else { "" }
            ),
            "s_waitcnt vmcnt(0)".into(),
            "buffer_load_dword v3, v1, s[12:15], 0 offen".into(),
            "s_waitcnt vmcnt(0)".into(),
            "buffer_store_dword v2, v1, s[12:15], 0 offen offset:256".into(),
            "buffer_store_dword v3, v1, s[12:15], 0 offen offset:512".into(),
        ]);
        cs_blob(
            &lines.iter().map(String::as_str).collect::<Vec<_>>(),
            &CsSpec::new(4 << 1, [64, 1, 1]),
        )
    }

    fn buffer_cmpswap_values(compare: u32, ret: bool, bounded: bool) -> ParsedShader {
        let mut lines: Vec<String> = CS_BUFFER.iter().map(|s| s.to_string()).collect();
        lines.extend([
            "v_lshlrev_b32 v1, 2, v0".into(),
            "v_mov_b32 v2, 0xffffffff".into(),
            "buffer_store_dword v2, v1, s[12:15], 0 offen".into(),
            "s_waitcnt vmcnt(0)".into(),
            "v_mov_b32 v2, 0x7".into(),
            format!("v_mov_b32 v3, {compare:#x}"),
            if bounded {
                "s_mov_b32 s14, 128"
            } else {
                "s_mov_b32 s14, -1"
            }
            .into(),
            format!(
                "buffer_atomic_cmpswap v[2:3], v1, s[12:15], 0 offen{}",
                if ret { " glc" } else { "" }
            ),
            "s_waitcnt vmcnt(0)".into(),
            "s_mov_b32 s14, -1".into(),
            "buffer_load_dword v3, v1, s[12:15], 0 offen".into(),
            "s_waitcnt vmcnt(0)".into(),
            "buffer_store_dword v2, v1, s[12:15], 0 offen offset:256".into(),
            "buffer_store_dword v3, v1, s[12:15], 0 offen offset:512".into(),
        ]);
        cs_blob(
            &lines.iter().map(String::as_str).collect::<Vec<_>>(),
            &CsSpec::new(4 << 1, [64, 1, 1]),
        )
    }

    #[test]
    fn buffer_atomic_cmpswap_fixtures_validate() {
        for compare in [0xffff_ffff, 7] {
            for ret in [false, true] {
                let t =
                    io::translate_stage(&buffer_cmpswap_values(compare, ret, false), &[], None, 32)
                        .unwrap_or_else(|e| panic!("{e}"));
                validate(&t.words);
                assert_eq!(count_op(&t.words, 230), 1);
            }
        }
    }

    #[test]
    fn dispatch_buffer_atomic_cmpswap_match_and_mismatch() {
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for compare in [0xffff_ffff, 7] {
            for ret in [false, true] {
                let t =
                    io::translate_stage(&buffer_cmpswap_values(compare, ret, false), &[], None, 32)
                        .unwrap_or_else(|e| panic!("{e}"));
                validate(&t.words);
                let (out, _) = g
                    .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 192)
                    .unwrap();
                for lane in 0..64 {
                    assert_eq!(out[64 + lane], if ret { 0xffff_ffff } else { 7 });
                    assert_eq!(
                        out[128 + lane],
                        if compare == 0xffff_ffff {
                            7
                        } else {
                            0xffff_ffff
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn dispatch_buffer_atomic_cmpswap_out_of_range() {
        let Some(g) = device() else {
            return;
        };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for compare in [0xffff_ffff, 7] {
            for ret in [false, true] {
                let t =
                    io::translate_stage(&buffer_cmpswap_values(compare, ret, true), &[], None, 32)
                        .unwrap_or_else(|e| panic!("{e}"));
                validate(&t.words);
                let (out, _) = g
                    .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 192)
                    .unwrap();
                for lane in 0..64 {
                    let valid = lane < 32;
                    let old = if valid { 0xffff_ffff } else { 0 };
                    let expected = if valid && compare == 0xffff_ffff {
                        7
                    } else {
                        0xffff_ffff
                    };
                    assert_eq!(
                        out[64 + lane],
                        if ret { old } else { 7 },
                        "return lane {lane}"
                    );
                    assert_eq!(out[128 + lane], expected, "memory lane {lane}");
                }
            }
        }
    }

    #[test]
    fn buffer_atomic_umin_numeric_fixtures_validate() {
        for (initial, data) in [(0xffff_ffff, 7), (7, 0xffff_ffff)] {
            for ret in [false, true] {
                translate_full(&buffer_umin_values(initial, data, ret), None);
            }
        }
    }

    #[test]
    fn dispatch_buffer_atomic_umin_compares_unsigned_and_only_returns_with_glc() {
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for (initial, data) in [(0xffff_ffff, 7), (7, 0xffff_ffff)] {
            for ret in [false, true] {
                let t = translate_full(&buffer_umin_values(initial, data, ret), None);
                let (out, _) = g
                    .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 192)
                    .unwrap();
                for lane in 0..64 {
                    assert_eq!(out[64 + lane], if ret { initial } else { data });
                    assert_eq!(out[128 + lane], 7);
                }
            }
        }
    }

    // (operation, suffix, native SPIR-V opcode; CAS loop when zero)
    const DS64_OPS: [(&str, &str, u32); 15] = [
        ("add", "u64", 234),
        ("sub", "u64", 235),
        ("rsub", "u64", 0),
        ("inc", "u64", 0),
        ("dec", "u64", 0),
        ("min", "i64", 236),
        ("max", "i64", 238),
        ("min", "u64", 237),
        ("max", "u64", 239),
        ("and", "b64", 240),
        ("or", "b64", 241),
        ("xor", "b64", 242),
        ("mskor", "b64", 0),
        ("cmpst", "b64", 230),
        ("wrxchg", "b64", 229),
    ];

    fn ds64_line(op: &str, suffix: &str, ret: bool, addr: &str, offset: u32) -> String {
        let ret = if ret { "_rtn" } else { "" };
        let dst = if ret.is_empty() { "" } else { "v[6:7], " };
        let extra = if matches!(op, "mskor" | "cmpst") {
            ", v[4:5]"
        } else {
            ""
        };
        format!("ds_{op}{ret}_{suffix} {dst}{addr}, v[2:3]{extra} offset:{offset}")
    }

    #[test]
    fn lds_64_bit_atomics_share_storage_with_dword_reads_and_writes() {
        let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
        c.lds = 516; // includes a final dword that cannot take a qword atomic
        for &(op, suffix, native) in &DS64_OPS {
            for ret in [false, true] {
                if op == "wrxchg" && !ret {
                    continue;
                }
                let atomic = ds64_line(op, suffix, ret, "v1", 8);
                let mut lines = vec![
                    "v_lshlrev_b32 v1, 3, v0",
                    "v_mov_b32 v2, -1",
                    "v_mov_b32 v3, 1",
                    "v_mov_b32 v4, 0",
                    "v_mov_b32 v5, 2",
                    "ds_write_b64 v1, v[2:3] offset:8",
                    "s_barrier",
                ];
                lines.push(&atomic);
                lines.extend(["s_barrier", "ds_read_b64 v[4:5], v1 offset:8"]);
                let t = translate_full(&cs_blob(&lines, &c), None);
                let w = &t.words;
                assert!(
                    insts(w).iter().any(|(o, a)| *o == 17 && a == &[12]),
                    "{atomic}"
                );
                assert_eq!(
                    insts(w)
                        .iter()
                        .filter(|(o, a)| *o == 59 && a[2] == 4)
                        .count(),
                    1
                );
                // 516 bytes rounds up to 65 qwords, not separate u32 and u64 allocations.
                let qwords = insts(w)
                    .into_iter()
                    .find(|(o, a)| *o == 43 && a[2..] == [65])
                    .unwrap()
                    .1[1];
                assert!(insts(w).iter().any(|(o, a)| *o == 28 && a[2] == qwords));
                assert!(
                    count_op(w, if native == 0 { 230 } else { native }) > 0,
                    "{atomic}"
                );
                assert!(count_op(w, 227) > 0); // atomic loads of both halves of the backing qword
                assert!(count_op(w, 246) >= 2); // two dword writes preserve the other half with CAS
            }
        }
    }

    #[test]
    fn lds_64_bit_atomics_refuse_unproven_alignment_gds_and_missing_features() {
        let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
        c.lds = 512;
        for (addr, off) in [("v0", 0), ("v1", 4)] {
            let atomic = ds64_line("add", "u64", false, addr, off);
            let p = cs_blob(
                &[
                    "v_lshlrev_b32 v1, 3, v0",
                    "v_mov_b32 v2, 0",
                    "v_mov_b32 v3, 1",
                    &atomic,
                ],
                &c,
            );
            let (_, why) = refused_cs(&p);
            assert!(
                why.contains("cannot prove an 8-byte-aligned LDS address"),
                "{why}"
            );
        }
        let lines = [
            "v_lshlrev_b32 v1, 3, v0",
            "v_mov_b32 v2, 0",
            "v_mov_b32 v3, 1",
            "ds_add_u64 v1, v[2:3] offset:0",
        ];
        let p = cs_blob(&lines, &c);
        let host = crate::shader::spirv::Host {
            shared_int64: false,
            ..Default::default()
        };
        match io::translate_stage_on(&p, &[], None, 64, host) {
            Err(io::StageError::Spirv(SpirvError::Unsupported(u))) => {
                assert!(u.op.contains("shaderSharedInt64Atomics"))
            }
            r => panic!("{:?}", r.map(|t| t.words.len())),
        }
        let mut lines = lines;
        lines[3] = "ds_add_u64 v1, v[2:3] gds";
        let mut gds = vec!["s_mov_b32 m0, -1"];
        gds.extend(lines);
        assert!(refused_cs(&cs_blob(&gds, &c)).1.contains("on GDS"));
        lines[3] = "ds_add_src2_u64 v1";
        assert!(refused_cs(&cs_blob(&lines, &c)).1.contains("source2"));
        lines[3] = "ds_add_u64 v1, v[2:3] offset:0";
        c.lds = 0;
        assert!(refused_cs(&cs_blob(&lines, &c)).1.contains("no LDS"));
    }

    #[test]
    fn workgroup_memory_and_the_barrier_translate() {
        let t = translate_full(&cs_lds_mirror(), None);
        assert_eq!(count_op(&t.words, OP_CONTROL_BARRIER), 1);
        // a Workgroup (storage class 4) variable
        assert!(insts(&t.words)
            .iter()
            .any(|(op, o)| *op == 59 && o.get(2) == Some(&4)));
        // the paired and 64-bit forms
        let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
        c.lds = 512;
        let lines = [
            "v_lshlrev_b32 v1, 2, v0",
            "v_add_nc_u32 v2, 100, v0",
            "v_sub_nc_u32 v3, 63, v0",
            "ds_write2_b32 v1, v2, v3 offset0:1 offset1:2",
            "ds_read2_b32 v[4:5], v1 offset0:1 offset1:2",
            "ds_write_b64 v1, v[2:3] offset:8",
            "ds_read_b64 v[4:5], v1 offset:8",
        ];
        translate_full(&cs_blob(&lines, &c), None);
        // no LDS in the record: refused
        c.lds = 0;
        let (_, op) = refused_cs(&cs_blob(&lines, &c));
        assert!(op.contains("no LDS"), "{op}");
    }

    #[test]
    fn a_barrier_outside_compute_or_under_a_lane_branch_is_refused() {
        let vs = vs_with(&["s_barrier"], |_| {});
        let (_, op) = refused_cs(&vs);
        assert!(op.contains("outside a compute or mesh"), "{op}");
        // Several subgroups, and the code after the join writes: the waves that skip the
        // barrier would write too, so the branch cannot be made to enter everywhere.
        let c = CsSpec::new(4 << 1, [256, 1, 1]);
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "v_cmp_eq_u32 vcc, 0, v0",
            "s_and_saveexec_b64 s[10:11], vcc",
            "s_cbranch_execz 1",
            "s_barrier",
            "buffer_store_dword v0, v0, s[12:15], 0 offen",
        ]);
        let (_, op) = refused_cs(&cs_blob(&lines, &c));
        assert!(op.contains("per-lane branch"), "{op}");
        assert!(op.contains("writes after the join"), "{op}");
    }

    /// A wave32 or wave64 compute program that skips to its end unless `v0 < 8`: `body`, a
    /// barrier and `tail` are in the skipped region. `wave32` programs use the `_lo` forms.
    fn cs_checked_barrier(wave32: bool, group: u32, body: &[&str], tail: &[&str]) -> ParsedShader {
        let mut lines = CS_BUFFER.to_vec();
        lines.extend(["v_lshlrev_b32 v1, 1, v0"]);
        let (cmp, save, skip) = if wave32 {
            (
                "v_cmp_gt_u32 vcc_lo, 8, v0",
                "s_and_saveexec_b32 s10, vcc_lo",
                "s_cbranch_execz",
            )
        } else {
            (
                "[w64] v_cmp_gt_u32 vcc, 8, v0",
                "s_and_saveexec_b64 s[10:11], vcc",
                "s_cbranch_execz",
            )
        };
        lines.extend([cmp, save]);
        let dwords = body.iter().chain(tail).map(|l| dwords_of(l)).sum::<u32>() + 1;
        let skip = format!("{skip} {dwords}");
        lines.push(&skip);
        lines.extend(body);
        lines.push("s_barrier");
        lines.extend(tail);
        let mut c = CsSpec::new(4 << 1, [group, 1, 1]);
        if wave32 {
            c.flags |= 0x20;
        }
        cs_blob(&lines, &c)
    }

    /// The size in dwords of one instruction of these programs.
    fn dwords_of(line: &str) -> u32 {
        let line = line.trim_start_matches("[w64] ");
        if ["buffer_", "image_", "v_readlane", "s_load"]
            .iter()
            .any(|p| line.starts_with(p))
            || line.contains("_dpp ")
        {
            2
        } else {
            1
        }
    }

    fn translate_on(p: &ParsedShader, subgroup: u32) -> Result<Translated, String> {
        match io::translate_stage(p, &[], None, subgroup) {
            Ok(t) => {
                validate(&t.words);
                Ok(t)
            }
            Err(e) => Err(e.to_string()),
        }
    }

    const STORE_V1: &str = "buffer_store_dword v1, v0, s[12:15], 0 offen";

    #[test]
    fn a_barrier_under_a_bounds_check_in_a_single_wave_group_is_taken_by_the_group() {
        for (wave32, group, subgroup) in [(true, 32, 32), (false, 64, 64), (true, 16, 64)] {
            let p = cs_checked_barrier(wave32, group, &["v_mov_b32 v1, 1"], &[STORE_V1]);
            let t = translate_on(&p, subgroup).unwrap_or_else(|e| panic!("{wave32} {group}: {e}"));
            assert_eq!(count_op(&t.words, OP_CONTROL_BARRIER), 1);
            // the branch is taken on any(bit) over the subgroup, which is the whole group
            assert!(count_op(&t.words, 335) >= 1, "{wave32} {group}");
        }
    }

    #[test]
    fn a_barrier_under_a_skip_to_end_bounds_check_enters_everywhere() {
        // 256 invocations: several subgroups, nothing after the join
        for (wave32, subgroup) in [(true, 32), (false, 64)] {
            let p = cs_checked_barrier(wave32, 256, &["v_mov_b32 v1, 1"], &[STORE_V1]);
            let t = translate_on(&p, subgroup).unwrap_or_else(|e| panic!("{wave32}: {e}"));
            assert_eq!(count_op(&t.words, OP_CONTROL_BARRIER), 1);
            // never taken: no subgroup vote
            assert_eq!(count_op(&t.words, 335), 0);
        }
        // a store after the join is what the waves that skipped would run too
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "v_mov_b32 v1, 1",
            "v_cmp_gt_u32 vcc_lo, 8, v0",
            "s_and_saveexec_b32 s10, vcc_lo",
            "s_cbranch_execz 1",
            "s_barrier",
            "s_mov_b32 exec_lo, s10",
            STORE_V1,
        ]);
        let mut c = CsSpec::new(4 << 1, [256, 1, 1]);
        c.flags |= 0x20;
        let e = translate_on(&cs_blob(&lines, &c), 32).unwrap_err();
        assert!(
            e.contains("per-lane branch") && e.contains("writes after the join"),
            "{e}"
        );
    }

    #[test]
    fn a_barrier_under_a_vcc_test_never_enters_everywhere() {
        // A wave whose VCC is empty skips with its EXEC set: entering would run its store.
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "v_mov_b32 v1, 1",
            "v_cmp_gt_u32 vcc_lo, 8, v0",
            "s_cbranch_vccz 3",
            "s_barrier",
            STORE_V1,
        ]);
        let mut c = CsSpec::new(4 << 1, [256, 1, 1]);
        c.flags |= 0x20;
        let e = translate_on(&cs_blob(&lines, &c), 32).unwrap_err();
        assert!(
            e.contains("per-lane branch") && e.contains("the test is not of EXEC"),
            "{e}"
        );
    }

    #[test]
    fn an_entered_region_refuses_a_scalar_load_at_a_first_lane_address() {
        let body = [
            "v_readfirstlane_b32 s5, v1",
            "s_add_u32 s2, s2, s5",
            "s_addc_u32 s3, s3, 0",
            "s_load_dword s6, s[2:3], 0x0",
            "v_mov_b32 v1, s6",
        ];
        // a skipped wave's first lane is stale there: the load would read anywhere
        let p = cs_checked_barrier(true, 256, &body, &[STORE_V1]);
        let e = translate_on(&p, 32).unwrap_err();
        assert!(
            e.contains("s_load_dword at +") && e.contains("cross-lane read"),
            "{e}"
        );
        // without the load the region is entered everywhere
        let p = cs_checked_barrier(true, 256, &body[..1], &[STORE_V1]);
        translate_on(&p, 32).unwrap();
    }

    #[test]
    fn an_entered_region_refuses_an_exec_reset_from_a_constant() {
        let reset = ["s_mov_b32 exec_lo, -1", "v_mov_b32 v1, 1"];
        // a skipped wave would get lanes back and run the region's work
        let p = cs_checked_barrier(true, 256, &reset, &[STORE_V1]);
        let e = translate_on(&p, 32).unwrap_err();
        assert!(
            e.contains("v_mov_b32 at +") && e.contains("entry EXEC"),
            "{e}"
        );
        // without it the region is entered everywhere
        let p = cs_checked_barrier(true, 256, &reset[1..], &[STORE_V1]);
        translate_on(&p, 32).unwrap();
    }

    #[test]
    fn an_entered_region_starts_with_the_exec_its_branch_tests() {
        // EXEC rebuilt from a constant before the branch: a wave that skips holds it empty
        // and an if/else inside the region only narrows it
        let if_else = [
            "v_cmp_gt_u32 vcc_lo, 8, v0",
            "s_and_saveexec_b32 s10, vcc_lo",
            "v_mov_b32 v1, 1",
            "s_andn2_b32 exec_lo, s10, exec_lo",
            "v_mov_b32 v1, 1",
            "s_mov_b32 exec_lo, s10",
        ];
        for body in [&if_else[4..5], &if_else[..]] {
            let mut lines = CS_BUFFER.to_vec();
            lines.extend([
                "s_mov_b32 exec_lo, -1",
                "v_cmp_gt_u32 vcc_lo, 8, v0",
                "s_mov_b32 exec_lo, vcc_lo",
            ]);
            let skip = format!("s_cbranch_execz {}", body.len() + 3);
            lines.push(&skip);
            lines.extend(body);
            lines.extend(["s_barrier", STORE_V1]);
            let mut c = CsSpec::new(4 << 1, [256, 1, 1]);
            c.flags |= 0x20;
            let p = cs_blob(&lines, &c);
            for subgroup in [32, 64] {
                let t = translate_on(&p, subgroup).unwrap_or_else(|e| panic!("{subgroup}: {e}"));
                assert_eq!(count_op(&t.words, OP_CONTROL_BARRIER), 1);
            }
        }
    }

    #[test]
    fn first_lane_reads_and_first_set_bits_run_in_subgroup_wide_regions() {
        let body32 = [
            "v_readfirstlane_b32 s5, v1",
            "s_ff1_i32_b32 s6, vcc_lo",
            "v_readlane_b32 s7, v1, s6",
            "v_mov_b32 v1, s5",
            "v_add_nc_u32 v1, s7, v1",
        ];
        let body64 = [
            "[w64] v_readfirstlane_b32 s5, v1",
            "[w64] s_ff1_i32_b64 s6, vcc",
            "[w64] v_readlane_b32 s7, v1, s6",
            "v_mov_b32 v1, s5",
            "v_add_nc_u32 v1, s7, v1",
        ];
        let p = cs_checked_barrier(true, 32, &body32, &[STORE_V1]);
        let t = translate_on(&p, 32).unwrap();
        // Ballot (339), BallotFindLSB (343) and Shuffle (345): the console's EXEC bit gives
        // the first lane, the mask bit the first set one
        assert!(count_op(&t.words, 343) >= 2);
        let p = cs_checked_barrier(false, 64, &body64, &[STORE_V1]);
        translate_on(&p, 64).unwrap();
        // several subgroups: the region is entered everywhere
        let p = cs_checked_barrier(true, 256, &body32, &[STORE_V1]);
        translate_on(&p, 32).unwrap();
        // a wave64 on two subgroups of 32 does not see the whole wave in one of them
        let p = cs_checked_barrier(false, 32, &body64, &[STORE_V1]);
        assert!(translate_on(&p, 32).is_err());
        // an implicit sample in a compute program: the same regions are subgroup-wide
        let sample_region = [
            "v_cmp_eq_u32 vcc, 0, v0",
            "s_and_saveexec_b64 s[10:11], vcc",
            "s_cbranch_execz 7",
            SAMPLE_2D,
            "v_readfirstlane_b32 s5, v0",
            "s_ff1_i32_b64 s6, vcc",
            "v_readlane_b32 s7, v0, s6",
            "v_mov_b32 v6, s5",
            "s_mov_b64 exec, s[10:11]",
        ];
        let p = cs_implicit_sample([8, 8, 1], &sample_region);
        translate_on(&p, 64).unwrap();
        // on subgroups of 32 the lane branch stays `Lane` (the subgroup is not the wave), but
        // the cooperative fallback makes it a wave-wide branch and exchanges the first-lane
        // reads through workgroup memory, so every invocation still reaches the sample
        let t = translate_on(&p, 32).unwrap();
        assert_eq!(count_op(&t.words, OP_SAMPLE_IMPLICIT), 1);
    }

    const QUAD_FI: &str =
        "v_or_b32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf fi:1";

    #[test]
    fn an_entered_region_takes_quad_reads_that_fetch_inactive_lanes() {
        // every invocation runs the exchange; inactive partners keep the console's register
        let p = cs_checked_barrier(true, 256, &[QUAD_FI], &[STORE_V1]);
        for subgroup in [32, 64] {
            translate_on(&p, subgroup).unwrap_or_else(|e| panic!("{subgroup}: {e}"));
        }
        // without fi the console reads an inactive partner as 0
        let no_fi = QUAD_FI.trim_end_matches(" fi:1");
        let p = cs_checked_barrier(true, 256, &[no_fi], &[STORE_V1]);
        let e = translate_on(&p, 32).unwrap_err();
        assert!(e.contains("v_or_b32 at +") && e.contains("Quad"), "{e}");
        // under a per-lane branch the region nests, the quad's members do not all run it
        let nested = [
            "v_cmp_gt_u32 vcc_lo, 8, v0",
            "s_and_saveexec_b32 s10, vcc_lo",
            "s_cbranch_execz 2",
            QUAD_FI,
            "s_mov_b32 exec_lo, s10",
        ];
        let p = cs_checked_barrier(true, 256, &nested, &[STORE_V1]);
        let e = translate_on(&p, 32).unwrap_err();
        assert!(e.contains("v_or_b32 at +") && e.contains("Quad"), "{e}");
    }

    #[test]
    fn a_wave32_region_is_entered_on_a_subgroup_of_whole_waves() {
        // a 64-wide subgroup holds two whole console waves: entering decides nothing per wave
        let p = cs_checked_barrier(true, 256, &["v_mov_b32 v1, 1"], &[STORE_V1]);
        let t = translate_on(&p, 64).unwrap();
        assert_eq!(count_op(&t.words, OP_CONTROL_BARRIER), 1);
        assert_eq!(count_op(&t.words, 335), 0);
        // a first-lane read there would see the other console wave
        let first = ["v_readfirstlane_b32 s5, v1", "v_mov_b32 v1, s5"];
        let p = cs_checked_barrier(true, 256, &first, &[STORE_V1]);
        assert!(translate_on(&p, 64).is_err());
        // a wave64 split across subgroups of 32 enters the same way
        let p = cs_checked_barrier(false, 256, &["v_mov_b32 v1, 1"], &[STORE_V1]);
        let t = translate_on(&p, 32).unwrap();
        assert_eq!(count_op(&t.words, 335), 0);
        // but its first-lane read would see half the wave
        let first = ["[w64] v_readfirstlane_b32 s5, v1", "v_mov_b32 v1, s5"];
        let p = cs_checked_barrier(false, 256, &first, &[STORE_V1]);
        assert!(translate_on(&p, 32).is_err());
    }

    // ---- Typed buffers (chunk 9b) ----

    /// Stores the dword `0x8000ff00` at byte 256 of the root buffer, converts it as 8888 unorm
    /// and 16_16 snorm (MTBUF) and as the format of a V# (8888 unorm), and stores the results
    /// at dwords 0, 4 and 8.
    fn cs_typed_loads() -> ParsedShader {
        let mut lines: Vec<&str> = CS_BUFFER.to_vec();
        lines.extend([
            "v_mov_b32 v2, 0x8000ff00",
            "buffer_store_dword v2, off, s[12:15], 0 offset:256",
            "tbuffer_load_format_xyzw v[4:7], off, s[12:15], 0 format:[BUF_FMT_8_8_8_8_UNORM] offset:256",
            "buffer_store_dwordx4 v[4:7], off, s[12:15], 0",
            "tbuffer_load_format_xy v[8:9], off, s[12:15], 0 format:[BUF_FMT_16_16_SNORM] offset:256",
            "buffer_store_dwordx2 v[8:9], off, s[12:15], 0 offset:16",
            "s_mov_b32 s15, 0x1038fac",
            "buffer_load_format_xyzw v[10:13], off, s[12:15], 0 offset:256",
            "s_mov_b32 s15, 0x11014fac",
            "buffer_store_dwordx4 v[10:13], off, s[12:15], 0 offset:32",
            "tbuffer_load_format_xyzw v[4:7], off, s[12:15], 0 format:[BUF_FMT_2_10_10_10_UNORM] offset:256",
            "buffer_store_dwordx4 v[4:7], off, s[12:15], 0 offset:48",
        ]);
        cs_blob(&lines, &CsSpec::new(4 << 1, [64, 1, 1]))
    }

    #[test]
    fn typed_loads_translate_for_built_and_loaded_buffers() {
        translate_full(&cs_typed_loads(), None);
        // a view of a table slot: the record holds the decoding
        let lines = vs_lines(&[
            "s_mov_b32 s9, 0",
            "s_load_dwordx4 s[4:7], s[8:9], 0x0",
            "buffer_load_format_x v4, v0, s[4:7], 0 idxen",
            "exp pos0, v4, v4, v4, v4 done",
        ]);
        translate_full(&vs_with(&lines, one_table), None);
        let mut lines: Vec<&str> = CS_BUFFER.to_vec();
        lines.push(
            "tbuffer_load_format_x v4, off, s[12:15], 0 format:[BUF_FMT_10_10_10_2_UNORM] offset:256",
        );
        let (chunk, op) = refused_cs(&cs_blob(&lines, &CsSpec::new(4 << 1, [64, 1, 1])));
        assert_eq!(chunk, 9);
        assert!(op.contains("of format"), "{op}");
    }

    #[test]
    fn typed_loads_share_one_decode_function_per_variant() {
        let mut lines: Vec<&str> = CS_BUFFER.to_vec();
        lines.extend([
            "tbuffer_load_format_xyzw v[4:7], off, s[12:15], 0 format:[BUF_FMT_8_8_8_8_UNORM] offset:256",
            "buffer_load_format_d16_x v8, off, s[12:15], 0 offset:256",
            "buffer_load_format_d16_x v0, off, s[12:15], 0",
            "tbuffer_load_format_d16_x v0, off, s[12:15], 0 format:[BUF_FMT_8_8_8_8_UINT]",
        ]);
        let p = cs_blob(&lines, &CsSpec::new(4 << 1, [64, 1, 1]));
        let t = translate_full(&p, None);
        // OpFunction 54, OpFunctionCall 57: main and the two decoders; one call per load
        assert_eq!(count_op(&t.words, 54), 3);
        assert_eq!(count_op(&t.words, 57), 4);
        // past the branch limit the decoders keep their branches: the root block's address, which
        // a load without one reads instead of an invalid address, is defined in main alone.
        // Their loads do not count towards the limit, and main has none: the same words
        let host = crate::shader::spirv::Host {
            branched_loads: 0,
            branchless_below_words: usize::MAX,
            ..crate::shader::spirv::Host::default()
        };
        let past = io::translate_stage_on(&p, &[], None, 64, host).unwrap();
        validate(&past.words);
        assert_eq!(past.words, t.words);
    }

    #[test]
    fn registry_typed_loads_share_one_site_function_per_variant() {
        let lines = vs_lines(&[
            "s_mov_b32 s9, 0",
            "s_load_dwordx4 s[4:7], s[8:9], 0x0",
            "buffer_load_format_x v4, v0, s[4:7], 0 idxen",
            "buffer_load_format_xy v[5:6], v0, s[4:7], 0 idxen offset:16",
            "buffer_load_format_xyzw v[7:10], v[4:5], s[4:7], 0 idxen offen",
            "buffer_load_format_d16_x v11, v0, s[4:7], 0 idxen",
            "buffer_load_format_d16_xyzw v[12:13], v0, s[4:7], 0 idxen",
            "exp pos0, v4, v4, v4, v4 done",
        ]);
        let t = translate_full(&vs_with(&lines, one_table), None);
        // OpFunction 54: main, a site and a decoder per variant; OpFunctionCall 57: one call
        // per load, and each site's call of its decoder
        assert_eq!(count_op(&t.words, 54), 5);
        assert_eq!(count_op(&t.words, 57), 5 + 2);
    }

    #[test]
    fn register_traffic_in_a_block_is_forwarded() {
        let mut lines: Vec<&str> = CS_BUFFER.to_vec();
        lines.push("v_mov_b32 v1, 3");
        for _ in 0..16 {
            lines.extend(["v_add_nc_u32 v2, v1, v1", "v_add_nc_u32 v1, v2, v1"]);
        }
        lines.push("buffer_store_dword v1, off, s[12:15], 0");
        let t = translate_full(&cs_blob(&lines, &CsSpec::new(4 << 1, [64, 1, 1])), None);
        // 32 reads of a register written earlier in the same block need no OpLoad of it
        assert!(count_op(&t.words, 61) < 16, "{}", count_op(&t.words, 61));
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 16).unwrap();
        // v1 = 3; each round: v2 = 2 * v1, v1 = v2 + v1 = 3 * v1
        assert_eq!(out[0], 3u32.pow(17));
    }

    #[test]
    fn dead_pure_values_and_their_names_are_dropped() {
        use super::super::builder::{inst, Module};
        use spirv::{Op, StorageClass};
        let mut m = Module::new();
        let tv = m.global(Op::TypeVoid, None, &[]);
        let tu = m.global(Op::TypeInt, None, &[32, 0]);
        let pf = m.global(Op::TypePointer, None, &[StorageClass::Function as u32, tu]);
        let fnty = m.global(Op::TypeFunction, None, &[tv]);
        let (f, label, var) = (m.id(), m.id(), m.id());
        let k = m.global(Op::Constant, Some(tu), &[7]);
        let (dead_load, dead_add, live_load, volatile_load, kept_store) =
            (m.id(), m.id(), m.id(), m.id(), m.id());
        m.name(dead_load, "dead_load");
        m.name(live_load, "live_load");
        let mut w = inst(Op::Function, &[tv, f, 0, fnty]);
        w.extend(inst(Op::Label, &[label]));
        w.extend(inst(
            Op::Variable,
            &[pf, var, StorageClass::Function as u32],
        ));
        w.extend(inst(Op::Load, &[tu, dead_load, var]));
        w.extend(inst(Op::IAdd, &[tu, dead_add, dead_load, k]));
        w.extend(inst(Op::Load, &[tu, live_load, var]));
        w.extend(inst(Op::Load, &[tu, volatile_load, var, 1]));
        w.extend(inst(Op::IAdd, &[tu, kept_store, live_load, k]));
        w.extend(inst(Op::Store, &[var, kept_store]));
        w.extend(inst(Op::Return, &[]));
        w.extend(inst(Op::FunctionEnd, &[]));
        m.add_function(&w);
        let out = m.finish();
        let ids = |op: u32| -> Vec<u32> {
            insts(&out)
                .iter()
                .filter(|i| i.0 == op)
                .map(|i| i.1[1])
                .collect()
        };
        assert_eq!(ids(61), vec![live_load, volatile_load]);
        assert_eq!(ids(128), vec![kept_store]);
        let named: Vec<u32> = insts(&out)
            .iter()
            .filter(|i| i.0 == Op::Name as u32)
            .map(|i| i.1[0])
            .collect();
        assert_eq!(named, vec![live_load]);
    }

    #[test]
    fn typed_loads_convert_on_a_device() {
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let t = translate_full(&cs_typed_loads(), None);
        let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 80).unwrap();
        let near = |k: usize, want: f32| {
            let got = f32::from_bits(out[k]);
            assert!((got - want).abs() < 1e-5, "dword {k}: {got} != {want}");
        };
        // bytes 00 ff 00 80
        for base in [0, 8] {
            for (k, want) in [0.0, 1.0, 0.0, 128.0 / 255.0].into_iter().enumerate() {
                near(base + k, want);
            }
        }
        // the packed layout: 10, 10, 10 and 2 bits from bit 0
        for (k, want) in [768.0 / 1023.0, 63.0 / 1023.0, 0.0, 2.0 / 3.0]
            .into_iter()
            .enumerate()
        {
            near(12 + k, want);
        }
        // halves -256 and -32768 over 32767, clamped to -1
        near(4, -256.0 / 32767.0);
        near(5, -1.0);
    }

    #[test]
    fn typed_buffer_dst_sel_selects_channels_and_numeric_constants() {
        let gpu = device();
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Unified UNORM, SNORM, UINT, SINT, FLOAT. (w, 1, 0, x), including missing w.
        for (format, raw, expected) in [
            (
                56,
                0x80402010,
                [
                    (128.0f32 / 255.0).to_bits(),
                    1.0f32.to_bits(),
                    0,
                    (16.0f32 / 255.0).to_bits(),
                ],
            ),
            (
                57,
                0x80402010,
                [
                    (-1.0f32).to_bits(),
                    1.0f32.to_bits(),
                    0,
                    (16.0f32 / 127.0).to_bits(),
                ],
            ),
            (60, 0x80402010, [128, 1, 0, 16]),
            (61, 0x80402010, [(-128i32) as u32, 1, 0, 16]),
            (
                22,
                0.25f32.to_bits(),
                [1.0f32.to_bits(), 1.0f32.to_bits(), 0, 0.25f32.to_bits()],
            ),
        ] {
            for field in [
                format | 1 << 12,
                match format {
                    56 => 10 << 3,
                    57 => 10 << 3 | 1,
                    60 => 10 << 3 | 4,
                    61 => 10 << 3 | 5,
                    22 => 4 << 3 | 7,
                    _ => unreachable!(),
                },
            ] {
                let word = field << 12 | 7 | 1 << 3 | 4 << 9;
                let mut lines = CS_BUFFER.to_vec();
                lines.extend([
                    "v_mov_b32 v2, 0x8000ff00",
                    "buffer_store_dword v2, off, s[12:15], 0 offset:256",
                    "s_mov_b32 s15, 0x38fac",
                    "buffer_load_format_xyzw v[10:13], off, s[12:15], 0 offset:256",
                    "s_mov_b32 s15, 0x11014fac",
                    "buffer_store_dwordx4 v[10:13], off, s[12:15], 0 offset:32",
                ]);
                // Change only the literal of two known instruction encodings.
                let mut code = prog(&lines);
                for (instruction, literal) in [
                    ("v_mov_b32 v2, 0x8000ff00", raw),
                    ("s_mov_b32 s15, 0x38fac", word),
                ] {
                    let encoded = encoding(instruction);
                    let at = code
                        .windows(encoded.len())
                        .position(|w| w == encoded)
                        .unwrap();
                    put32(&mut code, at + 4, literal);
                }
                let t = translate_full(&cs_program(&code, &CsSpec::new(4 << 1, [64, 1, 1])), None);
                let Some(g) = gpu else { continue };
                let (out, _) = g
                    .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 272)
                    .unwrap();
                for j in 0..4 {
                    if format == 56 || format == 57 {
                        let want = f32::from_bits(expected[j]);
                        assert!(
                            (f32::from_bits(out[8 + j]) - want).abs() < 1e-6,
                            "format {format}, channel {j}"
                        );
                    } else {
                        assert_eq!(out[8 + j], expected[j], "format {format}, channel {j}");
                    }
                }
            }
        }
    }

    /// Replace a fixture's literal without introducing runtime assembly into the tests.
    fn fixture_literal(code: &mut [u8], instruction: &str, value: u32) {
        let bytes = encoding(instruction);
        let at = code.windows(bytes.len()).position(|w| w == bytes).unwrap();
        put32(code, at + bytes.len() - 4, value);
    }

    /// A single-thread format access to byte 256, with four source values and a run-time V#.
    fn cs_format_access(word3: u32, data: [u32; 4], access: &[&str]) -> ParsedShader {
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "v_mov_b32 v4, 0x12345678",
            "v_mov_b32 v5, 0x12345679",
            "v_mov_b32 v6, 0x1234567a",
            "v_mov_b32 v7, 0x1234567b",
            "buffer_store_dwordx4 v[4:7], off, s[12:15], 0 offset:256",
            "s_mov_b32 s15, 0x1038fac",
        ]);
        lines.extend_from_slice(access);
        let mut code = prog(&lines);
        fixture_literal(&mut code, "s_mov_b32 s15, 0x1038fac", word3);
        for (instruction, value) in [
            "v_mov_b32 v4, 0x12345678",
            "v_mov_b32 v5, 0x12345679",
            "v_mov_b32 v6, 0x1234567a",
            "v_mov_b32 v7, 0x1234567b",
        ]
        .into_iter()
        .zip(data)
        {
            fixture_literal(&mut code, instruction, value);
        }
        cs_program(&code, &CsSpec::new(4 << 1, [1, 1, 1]))
    }

    const FORMAT_STORE: [&str; 4] = [
        "buffer_store_format_xyzw v[4:7], off, s[12:15], 0 offset:256",
        "s_mov_b32 s15, 0x11014fac",
        "buffer_load_dwordx4 v[8:11], off, s[12:15], 0 offset:256",
        "buffer_store_dwordx4 v[8:11], off, s[12:15], 0",
    ];

    #[test]
    fn format_stores_encode_descriptor_formats_and_channel_selection() {
        let gpu = device();
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // UNORM, SNORM, UINT, SINT, f16, f32 and packed 10:10:10:2. Both resource levels.
        for (format, legacy, data, expected) in [
            (
                56,
                10 << 3,
                [
                    0.0f32.to_bits(),
                    1.0f32.to_bits(),
                    0.5f32.to_bits(),
                    2.0f32.to_bits(),
                ],
                vec![0xff80ff00],
            ),
            (
                57,
                10 << 3 | 1,
                [
                    (-2.0f32).to_bits(),
                    (-1.0f32).to_bits(),
                    0.0f32.to_bits(),
                    1.0f32.to_bits(),
                ],
                vec![0x7f008181],
            ),
            (60, 10 << 3 | 4, [17, 34, 256, u32::MAX], vec![0xffff2211]),
            (
                61,
                10 << 3 | 5,
                [(-129i32) as u32, (-1i32) as u32, 127, 128],
                vec![0x7f7fff80],
            ),
            (
                71,
                12 << 3 | 7,
                [1.0f32.to_bits(), (-2.0f32).to_bits(), 0.5f32.to_bits(), 0],
                vec![0xc0003c00, 0x00003800],
            ),
            (
                77,
                14 << 3 | 7,
                [1.0f32.to_bits(), (-2.0f32).to_bits(), 0.5f32.to_bits(), 0],
                vec![0x3f800000, 0xc0000000, 0x3f000000, 0],
            ),
            (
                50,
                9 << 3,
                [0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
                vec![0xc00ffc00],
            ),
        ] {
            for field in [format | 1 << 12, legacy] {
                let p = cs_format_access(field << 12 | 0xfac, data, &FORMAT_STORE);
                let t = translate_full(&p, None);
                // AtomicCompareExchange protects distinct subword writes sharing one word.
                assert_eq!(count_op(&t.words, 230), 4);
                if let Some(g) = gpu {
                    let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 68).unwrap();
                    assert_eq!(
                        &out[..expected.len()],
                        &expected,
                        "format {format}, field {field:#x}"
                    );
                }
            }
        }
        // The two-channel store rule selects x,w for identity DST_SEL; X,Y,0,1 selects x,y.
        for (format, selectors, expected) in [
            (62, 0xfac, vec![17, 68]),
            (62, 0x22c, vec![17, 34]),
            (75, 0x977, vec![68, 51, 34, 17]), // W,Z,Y,X
            (75, 0x204, vec![1, 0, 0, 68]),    // X,0,0,1
            (20, 0xfad, vec![68]),             // a one-channel store whose DST_SEL_X is not X
        ] {
            let t = translate_full(
                &cs_format_access(
                    1 << 24 | format << 12 | selectors,
                    [17, 34, 51, 68],
                    &FORMAT_STORE,
                ),
                None,
            );
            if let Some(g) = gpu {
                let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 68).unwrap();
                assert_eq!(
                    &out[..expected.len()],
                    &expected,
                    "format {format}, selectors {selectors:#x}"
                );
            }
        }
        // Loaded descriptors use the typed decoding stored in the view record.
        let lines = vs_lines(&[
            "s_mov_b32 s9, 0",
            "s_load_dwordx4 s[4:7], s[8:9], 0x0",
            "v_mov_b32 v4, 0",
            "v_mov_b32 v5, 1.0",
            "v_mov_b32 v6, 0.5",
            "v_mov_b32 v7, 0",
            "buffer_store_format_xyzw v[4:7], v0, s[4:7], 0 idxen",
        ]);
        translate_full(&vs_with(&lines, one_table), None);
    }

    #[test]
    fn d16_format_stores_widen_packed_float_and_integer_components() {
        let gpu = device();
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let access = [
            "buffer_store_format_d16_xyzw v[4:5], off, s[12:15], 0 offset:256",
            FORMAT_STORE[1],
            FORMAT_STORE[2],
            FORMAT_STORE[3],
        ];
        for (format, data, expected) in [
            (56, [0x3c000000, 0x40003800, 0, 0], vec![0xff80ff00]),
            (60, [0x00220011, 0xffff0100, 0, 0], vec![0xffff2211]),
            (61, [0xffffff7f, 0x0080007f, 0, 0], vec![0x7f7fff80]),
            // Exact RNE: f32 scaling would round the first four values one unit high.
            (
                65,
                [0x38023801, 0x38043803, 0, 0],
                vec![0x803f801f, 0x807f805f],
            ),
            (
                66,
                [0xb8023801, 0xb8043803, 0, 0],
                vec![0xbfe1400f, 0xbfc1402f],
            ),
            (
                65,
                [0x7c007e00, 0x3c00bc00, 0, 0],
                vec![0xffff0000, 0xffff0000],
            ),
            (
                66,
                [0x7c007e00, 0x3c00bc00, 0, 0],
                vec![0x7fff0000, 0x7fff8001],
            ),
            (
                71,
                [0xc0003c00, 0x00003800, 0, 0],
                vec![0xc0003c00, 0x00003800],
            ),
            (75, [0x0001ffff, 0x80000000, 0, 0], vec![65535, 1, 0, 32768]),
            (
                76,
                [0x7fff8000, 0x0001ffff, 0, 0],
                vec![(-32768i32) as u32, 32767, u32::MAX, 1],
            ),
            (
                77,
                [0xc0003c00, 0x00003800, 0, 0],
                vec![1.0f32.to_bits(), (-2.0f32).to_bits(), 0.5f32.to_bits(), 0],
            ),
        ] {
            let t = translate_full(
                &cs_format_access(1 << 24 | format << 12 | 0xfac, data, &access),
                None,
            );
            if let Some(g) = gpu {
                let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 68).unwrap();
                assert_eq!(&out[..expected.len()], &expected, "format {format}");
            }
        }
        // MUBUF selection happens after widening. MTBUF overrides both V# fields.
        for (instruction, selectors, expected) in [
            (access[0], 0x977, 0x11223344),
            ("tbuffer_store_format_d16_xyzw v[4:5], off, s[12:15], 0 format:[BUF_FMT_8_8_8_8_UINT] offset:256", 0, 0x44332211),
        ] {
            let mut lines = access;
            lines[0] = instruction;
            let t = translate_full(&cs_format_access(1 << 24 | 60 << 12 | selectors, [0x00220011, 0x00440033, 0, 0], &lines), None);
            if let Some(g) = gpu {
                let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 68).unwrap();
                assert_eq!(out[0], expected);
            }
        }
        for guard in ["s_mov_b32 s14, 0x103", "s_mov_b64 exec, 0"] {
            let mut lines = vec![guard, access[0], "s_mov_b64 exec, -1", "s_mov_b32 s14, -1"];
            lines.extend_from_slice(&access[1..]);
            let data = [0x00220011, 0x00440033, 0x1234567a, 0x1234567b];
            let t = translate_full(
                &cs_format_access(1 << 24 | 60 << 12 | 0xfac, data, &lines),
                None,
            );
            if let Some(g) = gpu {
                let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 68).unwrap();
                // A short formatted element writes nothing, including its in-range bytes.
                assert_eq!(&out[..4], &data, "{guard}");
            }
        }
        let lines = vs_lines(&[
            "s_mov_b32 s9, 0",
            "s_load_dwordx4 s[4:7], s[8:9], 0x0",
            "v_mov_b32 v4, 0",
            "v_mov_b32 v5, 0",
            "buffer_store_format_d16_xyzw v[4:5], v0, s[4:7], 0 idxen",
        ]);
        translate_full(&vs_with(&lines, one_table), None);
    }

    #[test]
    fn d16_format_loads_pack_numeric_results_and_preserve_odd_high_halves() {
        let gpu = device();
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let accesses = [
            "buffer_load_format_d16_xyzw v[8:9], off, s[12:15], 0 offset:256",
            "buffer_store_dwordx2 v[8:9], off, s[12:15], 0",
            "v_mov_b32 v8, 0x12345678",
            "buffer_load_format_d16_x v8, off, s[12:15], 0 offset:256",
            "buffer_store_dword v8, off, s[12:15], 0 offset:8",
            "v_mov_b32 v9, 0x12345679",
            "buffer_load_format_d16_xyz v[8:9], off, s[12:15], 0 offset:256",
            "buffer_store_dwordx2 v[8:9], off, s[12:15], 0 offset:12",
        ];
        for (format, data, expected) in [
            (56, [0x8000ff00, 0, 0, 0], [0x3c000000, 0x38040000]),
            (60, [0x80402010, 0, 0, 0], [0x00200010, 0x00800040]),
            (61, [0x80402010, 0, 0, 0], [0x00200010, 0xff800040]),
            (71, [0xc0003c00, 0x00003800, 0, 0], [0xc0003c00, 0x00003800]),
            (75, [65536, u32::MAX, 17, 65535], [0xffffffff, 0xffff0011]),
            (
                76,
                [32768, (-32769i32) as u32, (-1i32) as u32, 0],
                [0x80007fff, 0x0000ffff],
            ),
            (
                77,
                [
                    1.0f32.to_bits(),
                    (-2.0f32).to_bits(),
                    0.5f32.to_bits(),
                    f32::INFINITY.to_bits(),
                ],
                [0xc0003c00, 0x7c003800],
            ),
            // Direct RNE from normalized integers: f32 intermediates double-round these.
            (65, [0xffefffaf, 0x0000ffff, 0, 0], [0x3bff3bfd, 0x00003c00]),
            (66, [0x80097ff7, 0x00008000, 0, 0], [0xbbff3bff, 0x0000bc00]),
        ] {
            let p = cs_format_access(1 << 24 | format << 12 | 0xfac, data, &accesses);
            let t = translate_full(&p, None);
            if let Some(g) = gpu {
                let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 68).unwrap();
                assert_eq!(&out[..2], &expected, "format {format}");
                assert_eq!(
                    out[2],
                    0x12340000 | expected[0] & 0xffff,
                    "d16_x format {format}"
                );
                assert_eq!(out[3], expected[0]);
                assert_eq!(
                    out[4],
                    0x12340000 | expected[1] & 0xffff,
                    "d16_xyz format {format}"
                );
            }
        }
        // The destination selectors are applied before packing; ONE has the numeric type.
        for (format, expected) in [(56, 0x3c003804), (60, 0x00010080)] {
            let access = [
                "buffer_load_format_d16_xy v8, off, s[12:15], 0 offset:256",
                "buffer_store_dword v8, off, s[12:15], 0",
            ];
            let t = translate_full(
                &cs_format_access(
                    1 << 24 | format << 12 | 0x80f,
                    [0x80402010, 0, 0, 0],
                    &access,
                ),
                None,
            );
            if let Some(g) = gpu {
                let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 68).unwrap();
                assert_eq!(out[0], expected);
            }
        }
        let lines = vs_lines(&[
            "s_mov_b32 s9, 0",
            "s_load_dwordx4 s[4:7], s[8:9], 0x0",
            "buffer_load_format_d16_xyzw v[8:9], v0, s[4:7], 0 idxen",
        ]);
        translate_full(&vs_with(&lines, one_table), None);
    }

    #[test]
    fn format_accesses_keep_bounds_and_exec_guards() {
        let gpu = device();
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cases: &[(&[&str], u32)] = &[
            (
                &[
                    "s_mov_b32 s14, 0x103", // only three bytes of the formatted element fit
                    "buffer_store_format_xyzw v[4:7], off, s[12:15], 0 offset:256",
                    "s_mov_b32 s14, -1",
                ],
                0x00332211,
            ),
            (
                &[
                    "s_mov_b64 exec, 0",
                    "buffer_store_format_xyzw v[4:7], off, s[12:15], 0 offset:256",
                    "s_mov_b64 exec, -1",
                ],
                17,
            ),
        ];
        for &(access, expected) in cases {
            let mut lines = access.to_vec();
            lines.extend([
                "buffer_load_dwordx4 v[8:11], off, s[12:15], 0 offset:256",
                "buffer_store_dwordx4 v[8:11], off, s[12:15], 0",
            ]);
            let t = translate_full(
                &cs_format_access(1 << 24 | 60 << 12 | 0xfac, [17, 34, 51, 68], &lines),
                None,
            );
            if let Some(g) = gpu {
                let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 68).unwrap();
                assert_eq!(&out[..4], &[expected, 34, 51, 68]);
            }
        }
        for access in [vec!["s_mov_b32 s14, 0x103"], vec!["s_mov_b64 exec, 0"]] {
            let inactive = access[0].contains("exec");
            let mut lines = access;
            lines.extend([
                "v_mov_b32 v8, 0x12345678",
                "buffer_load_format_d16_xyzw v[8:9], off, s[12:15], 0 offset:256",
                "s_mov_b64 exec, -1",
                "buffer_store_dwordx2 v[8:9], off, s[12:15], 0",
            ]);
            // Initialize both destination words before disabling EXEC.
            if inactive {
                lines.remove(1);
                lines.insert(0, "v_mov_b32 v8, 0x12345678");
                lines.insert(1, "v_mov_b32 v9, 0x12345679");
            }
            let t = translate_full(
                &cs_format_access(1 << 24 | 60 << 12 | 0xfac, [0x44332211, 0, 0, 0], &lines),
                None,
            );
            if let Some(g) = gpu {
                let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 68).unwrap();
                assert_eq!(
                    &out[..2],
                    if inactive {
                        &[0x12345678, 0x12345679]
                    } else {
                        &[0x00220011, 0x00000033]
                    }
                );
            }
        }
    }

    #[test]
    fn mtbuf_format_accesses_override_the_descriptor_format_and_selectors() {
        let accesses = [
            "tbuffer_load_format_d16_xyzw v[8:9], off, s[12:15], 0 format:[BUF_FMT_8_8_8_8_UINT] offset:256",
            "buffer_store_dwordx2 v[8:9], off, s[12:15], 0",
            "tbuffer_store_format_xyzw v[4:7], off, s[12:15], 0 format:[BUF_FMT_8_8_8_8_UINT] offset:256",
            "buffer_load_dword v8, off, s[12:15], 0 offset:256",
            "buffer_store_dword v8, off, s[12:15], 0 offset:8",
        ];
        // A FLOAT V# with all selectors ZERO must not affect either MTBUF instruction.
        let t = translate_full(
            &cs_format_access(1 << 24 | 77 << 12, [17, 34, 51, 68], &accesses),
            None,
        );
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 68).unwrap();
        assert_eq!(&out[..3], &[0x00000011, 0x00000000, 0x44332211]);
    }

    #[test]
    fn typed_subword_stores_from_adjacent_lanes_preserve_the_other_bytes() {
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "s_mov_b32 s15, 0x1038fac",
            "v_mov_b32 v4, v0",
            "v_mov_b32 v5, 0",
            "v_mov_b32 v6, 0",
            "v_mov_b32 v7, 0",
            "buffer_store_format_xyzw v[4:7], v0, s[12:15], 0 idxen offset:256",
        ]);
        let mut code = prog(&lines);
        fixture_literal(
            &mut code,
            "s_mov_b32 s15, 0x1038fac",
            1 << 24 | 5 << 12 | 0xfac,
        );
        let t = translate_full(&cs_program(&code, &CsSpec::new(4 << 1, [64, 1, 1])), None);
        let Some(g) = device() else {
            return;
        };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 80).unwrap();
        for j in 0..16u32 {
            assert_eq!(
                out[64 + j as usize],
                (0x03020100u32).wrapping_add(j * 0x04040404)
            );
        }
    }

    // ---- Mesh (chunk 9b): synthetic mesh blobs, never game bytes ----

    const MESH_AT: usize = 0x1600;

    /// A mesh record: a 128-lane group of 64 vertices and 64 triangles with 11 user SGPRs, a
    /// descriptor table at user dword 9 (s17), params 0 and 1 (rows 1 and 2) and, with
    /// `clip`, a clip distance output. `tweak` edits the payload (stage data at `e`).
    fn mesh_blob(lines: &[&str], clip: bool, tweak: impl FnOnce(&mut [u8], usize)) -> ParsedShader {
        let code = prog(lines);
        let mut p = crate::shader::native::tests::payload_all(false, false, false, true);
        p[CODE_AT..CODE_AT + code.len()].copy_from_slice(&code);
        p[MESH_AT..MESH_AT + 8].copy_from_slice(&(CODE_AT as u64).to_le_bytes());
        p[MESH_AT + 8..MESH_AT + 16].copy_from_slice(&(code.len() as u64).to_le_bytes());
        let e = MESH_AT + STAGE;
        let mut outputs = vec![[6u8, 1, 0, 0, 0, 0], [6, 2, 1, 0, 0, 0]];
        if clip {
            outputs.push([7, 0, 2, 0, 0, 0]);
        }
        for (k, o) in outputs.iter().enumerate() {
            p[e + 0xc8 + 6 * k..e + 0xc8 + 6 * k + 6].copy_from_slice(o);
        }
        put32(&mut p, e + 0x188, outputs.len() as u32);
        p[e + 0x448..e + 0x450].copy_from_slice(&[128, 0, 64, 0, 64, 0, 11, 2]);
        put32(&mut p, 0x210, 3); // a descriptor table
        put32(&mut p, 0x218, 1);
        p[0x220] = 9;
        p[0x221] = 1;
        tweak(&mut p, e);
        let entries = [
            (0x12, vec![0; 16]),
            (XDAT_NATIVE, xbch(&p)),
            (0x07, vec![0; 28]),
        ];
        parse(&container(&[
            (b"SFI0", vec![0; 8]),
            (b"ISG1", sig(&[])),
            (b"OSG1", sigs()),
            (b"PSV0", vec![0; 20]),
            (b"DXIL", dxil(13, &entries)),
            (b"PRIV", vec![0; 12]),
        ]))
        .unwrap()
    }

    /// The shape of a title mesh program: the thread index from the wave info, a buffer read
    /// through the table, the allocation asked by thread 0, a barrier, then the exports.
    const MESH_CODE: [&str; 16] = [
        "s_bfe_u32 s3, s3, 0x40018",
        "v_mbcnt_lo_u32_b32 v0, -1, 0",
        "v_mbcnt_hi_u32_b32 v0, -1, v0",
        "v_lshl_add_u32 v0, s3, 6, v0",
        "v_readfirstlane_b32 s2, v5",
        "s_mov_b32 s19, 0",
        "s_load_dwordx4 s[8:11], s[18:19], 0x20",
        "s_buffer_load_dword s6, s[8:11], null",
        "s_mov_b32 m0, 0x1003",
        "[w64] v_cmpx_eq_u32 0, v0",
        "s_cbranch_execz 1",
        "s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)",
        "s_mov_b64 exec, -1",
        "s_barrier",
        "v_cvt_f32_u32 v1, v0",
        "v_mov_b32 v4, 0x200400",
    ];

    const MESH_EXPORTS: [&str; 4] = [
        "exp prim, v4, off, off, off done",
        "exp pos0, v1, v1, v1, v1 done",
        "exp param0, v3, v2, v1, off",
        "exp param1, v1, v1, v1, v1",
    ];

    fn mesh_lines(extra: &[&'static str]) -> Vec<&'static str> {
        let mut l = MESH_CODE.to_vec();
        l.extend(["v_mov_b32 v3, s6", "v_mov_b32 v2, s2"]);
        l.extend(MESH_EXPORTS);
        l.extend(extra);
        l
    }

    const OP_SET_MESH_OUTPUTS: u32 = 5295;
    const OP_FUNCTION_CALL: u32 = 57;
    const PRIMITIVE_PER_TRIANGLE: u32 = 5296;

    #[test]
    fn half_valu_translates_for_every_stage_without_native_half_features() {
        let init = [
            "v_mov_b32 v0, 0x3c003c00",
            "v_mov_b32 v1, 0x3c003c00",
            "v_mov_b32 v2, 0x3c003c00",
        ];
        for op in [
            "v_mul_f16 v3, v0, v1",
            "v_sub_f16 v3, v0, v1",
            "v_fma_f16 v3, v0, v1, v2",
            "v_pk_fma_f16 v3, v0, v1, v2",
        ] {
            let lines: Vec<_> = init.into_iter().chain([op]).collect();
            let cs = cs_blob(&lines, &CsSpec::new(0x9c, [64, 1, 1]));
            let ps_lines: Vec<_> = lines
                .iter()
                .copied()
                .chain(["exp mrt0, v3, v3, v3, v3 done"])
                .collect();
            let ps = ps_blob(0, &ps_lines);
            let vs_lines: Vec<_> = lines
                .iter()
                .copied()
                .chain(["exp pos0, v3, v3, v3, v3 done"])
                .collect();
            let vs = blob(true, &prog(&vs_lines), sigs(), sigs(), |p, e| {
                put32(p, e + 0xc4, 0);
                put32(p, e + 0x188, 0);
            });
            let mut mesh = mesh_lines(&[]);
            mesh.extend(lines.iter().copied());
            let mesh = mesh_blob(&mesh, false, |_, _| {});
            for p in [cs, ps, vs, mesh] {
                let t = io::translate_stage(&p, &[], None, 32).unwrap();
                validate(&t.words);
                assert!(insts(&t.words)
                    .iter()
                    .all(|(op, operands)| *op != spirv::Op::TypeFloat as u32 || operands[1] == 32));
            }
        }
    }

    #[test]
    fn wave64_exchanges_translate_in_compute_and_mesh_entry_points() {
        let mut lines = vec![
            "v_mbcnt_lo_u32_b32 v0, -1, 0",
            "v_mbcnt_hi_u32_b32 v0, -1, v0",
        ];
        lines.extend_from_slice(&super::LOOP_FIRST);
        lines.extend(super::voted("s_cbranch_execz 1"));
        let cs = cs_blob(&lines, &CsSpec::new(0, [128, 1, 1]));
        lines.extend([
            "s_mov_b32 m0, 0x1003",
            "s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)",
        ]);
        for p in [cs, mesh_blob(&lines, false, |_, _| {})] {
            let mesh = usize::from(matches!(
                p.record().unwrap().data,
                crate::shader::native::StageData::Mesh(_)
            ));
            for host in [32, 64] {
                let t = io::translate_stage(&p, &[], None, host).unwrap();
                validate(&t.words);
                let barriers = insts(&t.words).iter().filter(|(op, _)| *op == 224).count();
                assert_eq!(barriers, mesh + if host == 32 { 8 } else { 0 });
                // Two dwords per console wave; no new buffers or per-pipeline CPU cache.
                let scratch = insts(&t.words)
                    .iter()
                    .filter(|(op, o)| *op == 59 && o[2] == 4)
                    .count();
                assert_eq!(scratch, mesh + if host == 32 { 2 } else { 0 });
            }
        }
    }

    #[test]
    fn crosslane_counts_and_reductions_allow_converged_multiwave_stores() {
        let reduction = super::crosslane::reduction("v_add_nc_u32", "0");
        let reduction: Vec<_> = reduction.iter().map(String::as_str).collect();
        for body in [
            vec![
                "[w64] v_cmp_lt_u32 vcc, 31, v0",
                "[w64] s_bcnt1_i32_b64 s4, vcc",
                "v_mov_b32_e32 v3, s4",
            ],
            reduction.clone(),
        ] {
            let mut lines = CS_BUFFER.to_vec();
            lines.extend(body);
            lines.push("buffer_store_dword v3, v0, s[12:15], 0 offen");
            let p = cs_blob(&lines, &CsSpec::new(4 << 1, [128, 1, 1]));
            let t = io::translate_stage(&p, &[], None, 32).unwrap();
            validate(&t.words);
            // A multi-wave store cannot use the read-only cooperative scheduler.
            assert!(count_op(&t.words, OP_CONTROL_BARRIER) >= 2);
        }
        for lanes in [32, 48, 96] {
            let p = cs_blob(&reduction, &CsSpec::new(4 << 1, [lanes, 1, 1]));
            assert!(matches!(io::translate_stage(&p, &[], None, 32),
                Err(io::StageError::Spirv(SpirvError::Unsupported(u)))
                if u.op.contains("partial console wave")));
        }
    }

    #[test]
    fn crosslane_cooperative_rank_stage_keeps_writes_without_native_wave64() {
        let mut lines = CS_BUFFER.to_vec();
        lines.extend(super::crosslane::RANK_LOOP);
        lines.push("buffer_store_dword v1, v0, s[12:15], 0 offen");
        for group in [[64, 1, 1], [8, 8, 1], [36, 1, 1]] {
            let p = cs_blob(&lines, &CsSpec::new(4 << 1, group));
            let rec = p.record().unwrap();
            let f = build(
                &io::stage_code(&p, rec),
                gfx10::ENTRY,
                false,
                &EntryRegs::from_stage(rec),
            )
            .unwrap();
            let mut s = structure(&f).unwrap();
            io::prepare_stage_wave(&f, &mut s, 32, rec, false).unwrap();
            assert!(s.cooperative);
            assert!(!s.masks.lanes.values().any(|u| *u == LaneUse::Rank));
            validate(&io::translate_stage(&p, &[], None, 32).unwrap().words);
        }
        // Different console waves may communicate through these stores: no serialization.
        let p = cs_blob(&lines, &CsSpec::new(4 << 1, [128, 1, 1]));
        assert!(io::translate_stage(&p, &[], None, 32).is_err());
    }

    #[test]
    fn mesh_entry_allocates_once_and_writes_its_vertex_and_primitive() {
        let p = mesh_blob(&mesh_lines(&[]), false, |_, _| {});
        let t = translate_full(&p, None);
        let w = &t.words;
        assert_eq!(entry_model(w), 5365); // MeshEXT
        let mode = |m: u32, args: &[u32]| {
            insts(w)
                .iter()
                .any(|(op, o)| *op == 16 && o[1] == m && o[2..] == *args)
        };
        assert!(mode(17, &[128, 1, 1])); // LocalSize
        assert!(mode(26, &[3])); // OutputVertices: the 3 vertices m0 requests, below the 64 declared
        assert!(mode(5270, &[64])); // OutputPrimitivesEXT
        assert!(mode(5298, &[])); // OutputTrianglesEXT
        assert_eq!(count_op(w, OP_SET_MESH_OUTPUTS), 1);
        assert_eq!(count_op(w, OP_FUNCTION_CALL), 1);
        // the program's barrier only orders its exports: the one left is before the counts
        // are read
        assert_eq!(count_op(w, OP_CONTROL_BARRIER), 1);
        assert_eq!(count(w, BUILT_IN, &[0]), 1); // Position
        assert_eq!(count(w, BUILT_IN, &[PRIMITIVE_PER_TRIANGLE]), 1);
        assert_eq!(count(w, BUILT_IN, &[24]), 1); // NumWorkgroups
        assert_eq!(count(w, LOCATION, &[0]), 1);
        assert_eq!(count(w, LOCATION, &[1]), 1);
        assert_eq!(count(w, BUILT_IN, &[3]), 0); // no clip distance
    }

    #[test]
    fn mesh_output_counts_are_the_declared_maxima_unless_the_host_asks_for_m0() {
        // m0 asks for 3 vertices and 1 primitive; the record declares 64 and 64, and the vertex maximum drops to the 3 m0 requests
        let p = mesh_blob(&mesh_lines(&[]), false, |_, _| {});
        let counts = |host: super::super::Host| {
            let t = io::translate_stage_on(&p, &[], None, 64, host).unwrap();
            validate(&t.words);
            let all = insts(&t.words);
            let set: Vec<_> = all
                .iter()
                .filter(|(op, _)| *op == OP_SET_MESH_OUTPUTS)
                .collect();
            assert_eq!(set.len(), 1);
            set[0]
                .1
                .iter()
                .map(|&id| {
                    all.iter()
                        .find(|(op, o)| *op == 43 && o[1] == id) // OpConstant
                        .map(|(_, o)| o[2])
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(counts(super::super::Host::default()), [Some(3), Some(64)]); // vertices bounded by the m0 constant
        let m0 = super::super::Host {
            mesh_alloc_counts: true,
            ..super::super::Host::default()
        };
        assert_eq!(counts(m0), [None, None], "counts computed from m0");
    }

    #[test]
    fn mesh_clip_distances_and_the_link_with_a_pixel_shader() {
        let lines = mesh_lines(&["exp pos1, v1, off, off, off"]);
        let p = mesh_blob(&lines, true, |_, _| {});
        let t = translate_full(&p, None);
        assert_eq!(count(&t.words, BUILT_IN, &[3]), 1); // ClipDistance
                                                        // the pixel shader reads TEXCOORD0 (attr 0) and COLOR0 (attr 1): both are the
                                                        // mesh program's rows 1 and 2, so the pair shares locations 0 and 1
        let ps = ps_blob(0x2, &PS_CODE);
        let l = io::link(&p, &ps);
        assert_eq!(l.params, BTreeMap::from([(0, 0), (1, 1)]));
        let (m, f) = io::translate_pair(&p, &ps, &[], 64).unwrap();
        validate(&m.words);
        validate(&f.words);
        assert_eq!(count(&m.words, LOCATION, &[0]), 1);
        assert_eq!(count(&m.words, LOCATION, &[1]), 1);
    }

    #[test]
    fn mesh_half_exports_match_the_pixel_transport() {
        for flat in [false, true] {
            let (_, ps) = half_pair(flat, true, true, true);
            let mesh = mesh_blob(&mesh_lines(&[]), false, |p, e| {
                // Row 1 packed (flags 3) with the unnamed row 2; the second export moves to row 3.
                p[e + 0xcd] = 3;
                p[e + 0xcf] = 3;
            });
            let (m, p) = io::translate_pair(&mesh, &ps, &[], 64).unwrap();
            validate(&m.words);
            validate(&p.words);
            assert_eq!(count(&m.words, FLAT, &[]), usize::from(flat));
            if !flat {
                assert_eq!(count(&m.words, LOCATION, &[3]), 1);
            }
        }
    }

    #[test]
    fn mesh_half_output_links_through_a_shared_signature_row_when_its_record_says_packed() {
        // Two semantics share the pixel input's signature register, so no strict half row names it,
        // and a mesh program has no `exp compr` to prove the export: the output record's packed
        // flag decides.
        for (flags, linked) in [(3u8, true), (1, false)] {
            let ps = shared_row_ps();
            let mesh = mesh_blob(&mesh_lines(&[]), false, |p, e| {
                p[e + 0xcd] = flags;
                p[e + 0xcf] = flags;
            });
            let link = io::link(&mesh, &ps);
            assert_eq!(
                link.refusal.is_none(),
                linked,
                "flags {flags}: {:?}",
                link.refusal
            );
        }
    }

    #[test]
    fn mesh_barriers_stay_only_where_memory_is_shared() {
        let mut lines = mesh_lines(&[]);
        let at = lines.iter().position(|l| *l == "s_barrier").unwrap();
        // the barrier under thread 0's branch, as the dummy allocation path has it
        lines.remove(at);
        let send = lines
            .iter()
            .position(|l| l.starts_with("s_sendmsg"))
            .unwrap();
        lines[send - 1] = "s_cbranch_execz 2";
        lines.insert(send + 1, "s_barrier");
        translate_full(&mesh_blob(&lines, false, |_, _| {}), None);
        lines.push("buffer_store_dword v0, off, s[8:11], 0");
        let (_, op) = refused_cs(&mesh_blob(&lines, false, |_, _| {}));
        assert!(op.contains("per-lane branch"), "{op}");
    }

    #[test]
    fn mesh_programs_the_translation_does_not_provide_are_refused() {
        let refused = |p: ParsedShader| refused_cs(&p).1;
        let lines = mesh_lines(&[]);
        let op = refused(mesh_blob(&lines, false, |p, e| p[e + 0x44f] = 1));
        assert!(op.contains("topology"), "{op}");
        let op = refused(mesh_blob(&lines, false, |p, e| p[e + 0xca] = 0x80));
        assert!(op.contains("per-primitive"), "{op}");
        let op = refused(mesh_blob(&lines, false, |p, e| p[e + 0x448] = 32));
        assert!(op.contains("mesh group"), "{op}");
        let mut other = lines.clone();
        other.insert(0, "s_bfe_u32 s4, s3, 0x70000");
        let op = refused(mesh_blob(&other, false, |_, _| {}));
        assert!(op.contains("wave info"), "{op}");
        let mut other = lines.clone();
        other[11] = "s_sendmsg sendmsg(MSG_INTERRUPT)";
        let op = refused(mesh_blob(&other, false, |_, _| {}));
        assert!(op.contains("s_sendmsg"), "{op}");
        let mut other = lines;
        other.retain(|l| !l.starts_with("s_sendmsg") && !l.starts_with("s_cbranch"));
        let op = refused(mesh_blob(&other, false, |_, _| {}));
        assert!(op.contains("allocates no output"), "{op}");
    }

    // ---- On a device (`NATIV64_SPIRV_RUN=1`) ----

    fn device() -> Option<&'static Gpu> {
        if !gpu::enabled() {
            return None;
        }
        super::GPU
            .get_or_init(|| {
                Some(Gpu::new().unwrap_or_else(|e| panic!("NATIV64_SPIRV_RUN is set: {e}")))
            })
            .as_ref()
    }

    /// A sub-dword format store lowered to the OpAtomicCompareExchange loop, dispatched 64x1x1
    /// into an output buffer on a pool-style cached host-visible type (the xmem chunk type).
    /// Refutes the hang hypothesis: RADV runs the loop over PCIe on host memory, so both the
    /// coherent and the cached host-visible buffer finish well within the bounded wait.
    #[test]
    fn subdword_store_into_cached_host_memory() {
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let field = 60 | (10 << 3) | 4;
        let t = translate_full(
            &cs_format_access(field << 12 | 0xfac, [17, 34, 256, u32::MAX], &FORMAT_STORE),
            None,
        );
        assert_eq!(count_op(&t.words, 230), 4);
        for cached in [false, true] {
            let (out, _) = g
                .run_stage_typed(
                    &t.words,
                    [64, 1, 1],
                    0,
                    &[],
                    &[],
                    &[],
                    68,
                    Some(cached),
                    10_000_000_000,
                )
                .unwrap_or_else(|e| panic!("cached={cached} host buffer: {e}"));
            assert_eq!(&out[..2], &[0x11, 0x22], "cached={cached}");
        }
    }

    /// Times the driver's compile of a module on the device, with no pipeline cache:
    /// `NATIV64_SPIRV_RUN=1 NATIV64_COMPILE_SPV=<module.spv> [NATIV64_COMPILE_SUBGROUP=<32|64>]
    /// cargo test --release -p nativ64-gpu compile_time_of_a_module -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn compile_time_of_a_module() {
        let Some(g) = device() else { return };
        let Some(path) = std::env::var_os("NATIV64_COMPILE_SPV") else {
            return;
        };
        let required = std::env::var("NATIV64_COMPILE_SUBGROUP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let bytes = std::fs::read(&path).unwrap();
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let took = g.compile_time(&words, required).unwrap();
        eprintln!(
            "compile {:?}: {} words, subgroup {required}: {} ms",
            path,
            words.len(),
            took.as_millis()
        );
    }

    #[test]
    fn dispatch_writes_the_group_and_thread_ids() {
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let t = translate_full(&cs_ids(), None);
        let (out, _) = g
            .run_stage(&t.words, [2, 2, 1], &[], &[], &[], 16 * 8)
            .unwrap();
        for y in 0..8u32 {
            for x in 0..16u32 {
                assert_eq!(out[(y * 16 + x) as usize], x | y << 8, "({x}, {y})");
            }
        }
    }

    /// Explicit expected qwords exercise the high half, signed ordering, wrapping counters
    /// and the reversed compare/store operands, independently of SPIR-V instruction counts.
    const DS64_VALUES: [(&str, &str, u64, u64, u64, u64); 19] = [
        ("add", "u64", 0xffff_ffff, 1, 0, 0x1_0000_0000),
        ("sub", "u64", 0x1_0000_0000, 1, 0, 0xffff_ffff),
        ("rsub", "u64", 0x1_0000_0000, 1, 0, 0xffff_ffff_0000_0001),
        ("inc", "u64", 0x1_0000_0000, 0x1_0000_0000, 0, 0),
        ("inc", "u64", 0xffff_ffff, 0x1_0000_0000, 0, 0x1_0000_0000),
        ("dec", "u64", 0, 0x1_0000_0000, 0, 0x1_0000_0000),
        ("dec", "u64", 0x1_0000_0001, 0x1_0000_0000, 0, 0x1_0000_0000),
        ("dec", "u64", 0x1_0000_0000, 0x1_0000_0000, 0, 0xffff_ffff),
        (
            "min",
            "i64",
            0x8000_0000_0000_0000,
            1,
            0,
            0x8000_0000_0000_0000,
        ),
        ("max", "i64", 0x8000_0000_0000_0000, 1, 0, 1),
        ("min", "u64", 0x8000_0000_0000_0000, 1, 0, 1),
        (
            "max",
            "u64",
            0x8000_0000_0000_0000,
            1,
            0,
            0x8000_0000_0000_0000,
        ),
        (
            "and",
            "b64",
            0xf0f0_ffff_ffff_ffff,
            0xffff_0000_f0f0_0000,
            0,
            0xf0f0_0000_f0f0_0000,
        ),
        (
            "or",
            "b64",
            0xf000_0000_0000_0001,
            0x1000_0000_0000_0010,
            0,
            0xf000_0000_0000_0011,
        ),
        (
            "xor",
            "b64",
            0xf000_0000_0000_0001,
            0x1000_0000_0000_0010,
            0,
            0xe000_0000_0000_0011,
        ),
        (
            "mskor",
            "b64",
            0x1234_5678_8765_4321,
            0xffff_0000_ffff_0000,
            0x5555_0000_aaaa_0000,
            0x5555_5678_aaaa_4321,
        ),
        (
            "cmpst",
            "b64",
            0x1_0000_0001,
            0x1_0000_0001,
            0x2_0000_0002,
            0x2_0000_0002,
        ),
        (
            "cmpst",
            "b64",
            0x1_0000_0001,
            0x2_0000_0001,
            0x3_0000_0003,
            0x1_0000_0001,
        ),
        (
            "wrxchg",
            "b64",
            0x1_0000_0001,
            0x2_0000_0002,
            0,
            0x2_0000_0002,
        ),
    ];

    fn ds64_value_program(
        op: &str,
        suffix: &str,
        initial: u64,
        data: u64,
        extra: u64,
    ) -> ParsedShader {
        let mut lines: Vec<String> = CS_BUFFER.iter().map(|s| s.to_string()).collect();
        lines.push("v_lshlrev_b32 v1, 3, v0".into());
        for (reg, value) in [(2, data), (4, extra), (8, initial)] {
            for (r, w) in [(reg, value as u32), (reg + 1, (value >> 32) as u32)] {
                lines.push(format!("v_mov_b32 v{r}, {w:#x}"));
            }
        }
        lines.extend([
            "ds_write_b64 v1, v[8:9] offset:0".into(),
            "s_barrier".into(),
            ds64_line(op, suffix, true, "v1", 0),
            "ds_read_b64 v[8:9], v1 offset:0".into(),
            "buffer_store_dwordx2 v[6:7], v1, s[12:15], 0 offen".into(),
            "buffer_store_dwordx2 v[8:9], v1, s[12:15], 0 offen offset:512".into(),
        ]);
        let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
        c.lds = 512;
        cs_blob(&lines.iter().map(String::as_str).collect::<Vec<_>>(), &c)
    }

    #[test]
    fn lds_64_bit_numeric_fixtures_validate_without_a_device() {
        for &(op, suffix, initial, data, extra, _) in &DS64_VALUES {
            translate_full(&ds64_value_program(op, suffix, initial, data, extra), None);
        }
    }

    fn ds64_masked_and_partial(bytes: u32) -> ParsedShader {
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "v_lshlrev_b32 v1, 3, v0",
            "v_mov_b32 v2, -1",
            "v_mov_b32 v3, 1",
            "ds_write_b64 v1, v[2:3] offset:0",
            "s_barrier",
            "v_mov_b32 v2, 1",
            "v_mov_b32 v3, 0",
            "v_mov_b32 v6, 0x11",
            "v_mov_b32 v7, 0x22",
            "v_and_b32 v10, 1, v0",
            "[w64] v_cmp_eq_u32 vcc, 1, v10",
            "s_and_saveexec_b64 s[10:11], vcc",
            "ds_add_rtn_u64 v[6:7], v1, v[2:3] offset:0",
            "s_mov_b64 exec, s[10:11]",
            "s_barrier",
            "ds_read_b64 v[8:9], v1 offset:0",
            "buffer_store_dwordx2 v[6:7], v1, s[12:15], 0 offen",
            "buffer_store_dwordx2 v[8:9], v1, s[12:15], 0 offen offset:512",
        ]);
        let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
        c.lds = bytes; // lane 63 addresses the last, partial qword
        cs_blob(&lines, &c)
    }

    #[test]
    fn lds_64_bit_masked_and_partial_fixture_validates_without_a_device() {
        for bytes in 508..512 {
            let t = translate_full(&ds64_masked_and_partial(bytes), None);
            let ops = insts(&t.words);
            let len = ops
                .iter()
                .find(|(op, a)| *op == 43 && a[2..] == [63])
                .unwrap()
                .1[1];
            assert!(ops.iter().any(|(op, a)| *op == 176 && a[3] == len)); // ULessThan
        }
    }

    #[test]
    fn dispatch_preserves_inactive_lds_atomic_results_and_rejects_partial_qwords() {
        let Some(g) = device() else { return };
        if !g.shared_int64 {
            eprintln!("skipped: no shaderSharedInt64Atomics");
            return;
        }
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let t = translate_full(&ds64_masked_and_partial(508), None);
        let (out, _) = g
            .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 256)
            .unwrap();
        let pair = |k| u64::from(out[k]) | (u64::from(out[k + 1]) << 32);
        for lane in 0..64 {
            let (old, new) = if lane == 63 {
                (0, 0xffff_ffff)
            } else if lane % 2 == 0 {
                (0x22_0000_0011, 0x1_ffff_ffff)
            } else {
                (0x1_ffff_ffff, 0x2_0000_0000)
            };
            assert_eq!(pair(2 * lane), old, "old lane {lane}");
            assert_eq!(pair(128 + 2 * lane), new, "new lane {lane}");
        }
    }

    fn ds64_contended() -> ParsedShader {
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "v_lshlrev_b32 v1, 2, v0",
            "v_add_nc_u32 v2, 0xfffffff0, v0",
            "ds_write_b32 v1, v2",
            "s_barrier",
            "v_mov_b32 v1, 0",
            "v_mov_b32 v2, 1",
            "v_mov_b32 v3, 0",
            "ds_add_rtn_u64 v[6:7], v1, v[2:3] offset:0",
            "s_barrier",
            "ds_read_b64 v[8:9], v1 offset:0",
            "v_lshlrev_b32 v1, 3, v0",
            "buffer_store_dwordx2 v[6:7], v1, s[12:15], 0 offen",
            "buffer_store_dwordx2 v[8:9], v1, s[12:15], 0 offen offset:512",
        ]);
        let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
        c.lds = 256;
        cs_blob(&lines, &c)
    }

    #[test]
    fn lds_64_bit_contended_fixture_validates_without_a_device() {
        translate_full(&ds64_contended(), None);
    }

    #[test]
    fn dispatch_preserves_concurrent_dword_writes_and_serializes_qword_adds() {
        let Some(g) = device() else { return };
        if !g.shared_int64 {
            eprintln!("skipped: no shaderSharedInt64Atomics");
            return;
        }
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let t = translate_full(&ds64_contended(), None);
        let (out, _) = g
            .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 256)
            .unwrap();
        let pair = |k| u64::from(out[k]) | (u64::from(out[k + 1]) << 32);
        let initial = 0xffff_fff1_ffff_fff0u64;
        let mut old: Vec<u64> = (0..64).map(|lane| pair(2 * lane)).collect();
        old.sort_unstable();
        assert_eq!(old, (initial..initial + 64).collect::<Vec<_>>());
        for lane in 0..64 {
            assert_eq!(pair(128 + 2 * lane), initial + 64, "lane {lane}");
        }
    }

    #[test]
    fn dispatch_runs_64_bit_lds_atomics_and_preserves_the_returned_pair() {
        let Some(g) = device() else { return };
        if !g.shared_int64 {
            eprintln!("skipped: no shaderSharedInt64Atomics");
            return;
        }
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for &(op, suffix, initial, data, extra, expected) in &DS64_VALUES {
            let t = translate_full(&ds64_value_program(op, suffix, initial, data, extra), None);
            let (out, _) = g
                .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 256)
                .unwrap();
            let pair = |k| u64::from(out[k]) | (u64::from(out[k + 1]) << 32);
            for lane in 0..64 {
                assert_eq!(pair(2 * lane), initial, "{op}_{suffix}, old lane {lane}");
                assert_eq!(
                    pair(128 + 2 * lane),
                    expected,
                    "{op}_{suffix}, new lane {lane}"
                );
            }
        }
    }

    #[test]
    fn dispatch_exchanges_values_through_workgroup_memory() {
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let t = translate_full(&cs_lds_mirror(), None);
        let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 64).unwrap();
        for lane in 0..64u32 {
            assert_eq!(out[lane as usize], 100 + 63 - lane, "lane {lane}");
        }
    }

    #[test]
    fn dispatch_loads_a_2d_texel_and_stores_it_to_a_3d_image() {
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let t = translate_full(&cs_image_copy(&[]), None);
        // the table: the SRV (registry index 2) at dword 0, the UAV (index 3) at dword 8
        let magic = u32::from_le_bytes(*b"nVEW");
        let mut table = vec![0u32; 16];
        table[0] = magic;
        table[1] = 2;
        table[8] = magic;
        table[9] = 3;
        let src: Vec<f32> = (0..16).map(|k| k as f32 / 16.0).collect();
        let images = [
            StageImage {
                index: 2,
                storage: false,
                three_d: false,
                extent: [2, 2, 1],
                texels: src.clone(),
                wide: false,
                format: None,
            },
            StageImage {
                index: 3,
                storage: true,
                three_d: true,
                extent: [4, 4, 2],
                texels: vec![-1.0; 4 * 4 * 4 * 2],
                wide: false,
                format: None,
            },
        ];
        let (_, back) = g
            .run_stage(&t.words, [1, 1, 1], &[], &[(5, table)], &images, 1)
            .unwrap();
        // texel (1, 1) of the 2x2 source is its fourth
        let want = &src[12..16];
        for texel in 0..16 {
            assert_eq!(&back[1][4 * texel..4 * texel + 4], want, "texel {texel}");
        }
        // the second slice is untouched
        assert!(back[1][64..].iter().all(|&v| v == -1.0));
    }

    #[test]
    fn dispatch_reads_and_writes_integer_storage_images_as_integers() {
        // `cs_uav_rw` on R8_UINT then R8_SINT views: the texel read is the integer, the one
        // written is that integer plus x. Through a float alias the view would be invalid
        // (and the bits of a small integer a denormal float).
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let t = translate_full(&cs_uav_rw(), None);
        let magic = u32::from_le_bytes(*b"nVEW");
        let mut table = vec![0u32; 16];
        table[0] = magic;
        table[1] = 3;
        table[8] = magic;
        table[9] = 4;
        let pack = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .chunks(4)
                .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect()
        };
        let unpack =
            |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_bits().to_le_bytes()).collect() };
        for (format, src) in [
            (
                vk::Format::R8_UINT,
                (0..16u8).map(|k| 3 * k + 1).collect::<Vec<u8>>(),
            ),
            (
                vk::Format::R8_SINT,
                (0..16i8).map(|k| (k - 12) as u8).collect(),
            ),
        ] {
            let image = |index: u32, bytes: &[u8]| StageImage {
                index,
                storage: true,
                three_d: false,
                extent: [4, 4, 1],
                texels: pack(bytes),
                wide: false,
                format: Some(format),
            };
            let images = [image(3, &src), image(4, &[0xaa; 16])];
            let (_, back) = g
                .run_stage(&t.words, [1, 1, 1], &[], &[(5, table.clone())], &images, 1)
                .unwrap();
            let want: Vec<u8> = src
                .iter()
                .enumerate()
                .map(|(k, &b)| b.wrapping_add((k % 4) as u8))
                .collect();
            assert_eq!(unpack(&back[1]), want, "{format:?}");
            assert_eq!(unpack(&back[0]), src, "{format:?}");
        }
    }

    #[test]
    fn dispatch_fetches_integer_sampled_views_as_integers() {
        // `cs_srv_rw` from an R8_UINT sampled view (as the stencil plane of a depth-stencil
        // texture is read) into an R8_UINT storage view: the fetched texel is the integer.
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let t = translate_full(&cs_srv_rw(), None);
        let magic = u32::from_le_bytes(*b"nVEW");
        let mut table = vec![0u32; 16];
        table[0] = magic;
        table[1] = 3;
        table[8] = magic;
        table[9] = 4;
        let pack = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .chunks(4)
                .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect()
        };
        let unpack =
            |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_bits().to_le_bytes()).collect() };
        let src: Vec<u8> = (0..16u8).map(|k| 5 * k + 1).collect();
        let image = |index: u32, storage: bool, bytes: &[u8]| StageImage {
            index,
            storage,
            three_d: false,
            extent: [4, 4, 1],
            texels: pack(bytes),
            wide: false,
            format: Some(vk::Format::R8_UINT),
        };
        let images = [image(3, false, &src), image(4, true, &[0xaa; 16])];
        let (_, back) = g
            .run_stage(&t.words, [1, 1, 1], &[], &[(5, table)], &images, 1)
            .unwrap();
        let want: Vec<u8> = src
            .iter()
            .enumerate()
            .map(|(k, &b)| b.wrapping_add((k % 4) as u8))
            .collect();
        assert_eq!(unpack(&back[1]), want);
    }

    #[test]
    fn dispatch_runs_64_bit_image_atomics_through_the_r64_view() {
        let Some(g) = device() else { return };
        if !g.image_int64 {
            eprintln!("skipped: no shaderImageInt64Atomics on this device");
            return;
        }
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Each lane (x, y) of the 4x4 group works on texel (x, y) of an R32G32_UINT image:
        // add (a carry from the low dword), umax (decided by the high dword) and cmpswap
        // (matching one lane), each with glc; the old value is swapped into the rows 4.. 15.
        let lines = [
            "s_mov_b32 s2, s5",
            "s_mov_b32 s3, 0",
            "s_load_dwordx8 s[16:23], s[2:3], 0x20",
            "s_waitcnt lgkmcnt(0)",
            "v_add_nc_u32 v2, 4, v1",
            "v_add_nc_u32 v3, 8, v1",
            "v_add_nc_u32 v4, 12, v1",
            "v_mov_b32 v8, 0x120",
            "v_mov_b32 v9, 1",
            "image_atomic_add v[8:9], [v0, v1], s[16:23] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm glc",
            "s_waitcnt vmcnt(0)",
            "image_atomic_swap v[8:9], [v0, v2], s[16:23] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm",
            "v_mov_b32 v8, 0",
            "v_mov_b32 v9, 8",
            "image_atomic_umax v[8:9], [v0, v1], s[16:23] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm glc",
            "s_waitcnt vmcnt(0)",
            "image_atomic_swap v[8:9], [v0, v3], s[16:23] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm",
            "v_mov_b32 v8, 0xcafef00d",
            "v_mov_b32 v9, 0xdeadbeef",
            "v_mov_b32 v10, 0x119",
            "v_mov_b32 v11, 11",
            "image_atomic_cmpswap v[8:11], [v0, v1], s[16:23] dmask:0xf dim:SQ_RSRC_IMG_2D unorm glc",
            "s_waitcnt vmcnt(0)",
            "image_atomic_swap v[8:9], [v0, v4], s[16:23] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm",
        ];
        let mut c = CsSpec::new(6 << 1 | 1 << 11, [4, 4, 1]);
        c.table = Some(5);
        c.used = vec![(3, 8, 5)];
        let t = translate_full(&cs_blob(&lines, &c), None);
        let magic = u32::from_le_bytes(*b"nVEW");
        let mut table = vec![0u32; 16];
        table[8] = magic;
        table[9] = 3;
        // texel k = 4 y + x starts at k * 0x1_0000_0001 + 0xffff_fff0: the add carries
        // texel 5 is the odd one: after the add its low dword matches the cmpswap's compare
        // value (0x119) but its high dword (12, not 11) does not, so a compare of the low
        // dword alone would swap it
        let start = |k: u64| match k {
            5 => 10 << 32 | 0xffff_fff9,
            _ => k * 0x1_0000_0001 + 0xffff_fff0,
        };
        let mut texels = vec![f32::from_bits(0); 4 * 16 * 2];
        for k in 0..16u64 {
            texels[2 * k as usize] = f32::from_bits(start(k) as u32);
            texels[2 * k as usize + 1] = f32::from_bits((start(k) >> 32) as u32);
        }
        let images = [StageImage {
            index: 3,
            storage: true,
            three_d: false,
            extent: [4, 16, 1],
            texels,
            wide: true,
            format: None,
        }];
        let (_, back) = g
            .run_stage(&t.words, [1, 1, 1], &[], &[(5, table)], &images, 1)
            .unwrap();
        let got = |k: usize| {
            u64::from(back[0][2 * k].to_bits()) | u64::from(back[0][2 * k + 1].to_bits()) << 32
        };
        for k in 0..16u64 {
            let x = start(k);
            let added = x.wrapping_add(0x1_0000_0120);
            let maxed = added.max(8 << 32);
            let swapped = if maxed == 0xb_0000_0119 {
                0xdead_beef_cafe_f00d
            } else {
                maxed
            };
            assert_eq!(got(k as usize), swapped, "texel {k}");
            assert_eq!(got(16 + k as usize), x, "old value of the add, texel {k}");
            assert_eq!(
                got(32 + k as usize),
                added,
                "old value of the umax, texel {k}"
            );
            assert_eq!(
                got(48 + k as usize),
                maxed,
                "old value of the cmpswap, texel {k}"
            );
        }
        // the compare matched one texel only; texel 5 matched on the low dword alone
        assert_eq!(got(9), 0xdead_beef_cafe_f00d);
        assert_eq!(got(5), 12 << 32 | 0x119);
    }

    /// A compute program gathering component `dmask` (0x1 or 0x2) at `(u, v)` (`f32` bits as
    /// literals), level 0, from the sampled image of table slot 0 (a constant S# that clamps)
    /// into a 4-float output.
    fn cs_gather_l(u: &str, v: &str, dmask: &str) -> ParsedShader {
        let u = format!("v_mov_b32 v1, {u}");
        let v = format!("v_mov_b32 v2, {v}");
        let gather = format!(
            "image_gather4_l v[4:7], v[1:3], s[24:31], s[32:35] dmask:{dmask} dim:SQ_RSRC_IMG_2D"
        );
        let mut lines = CS_BUFFER.to_vec();
        lines.extend([
            "s_mov_b32 s2, s5",
            "s_mov_b32 s3, 0",
            "s_load_dwordx8 s[24:31], s[2:3], null",
            "s_movk_i32 s32, 0x492",
            "s_mov_b32 s33, 0xc00000",
            "s_mov_b32 s34, 0x18f00000",
            "s_mov_b32 s35, 0",
            "s_waitcnt lgkmcnt(0)",
            u.as_str(),
            v.as_str(),
            "v_mov_b32 v3, 0",
            gather.as_str(),
            "s_waitcnt vmcnt(0)",
            "buffer_store_dwordx4 v[4:7], off, s[12:15], 0",
        ]);
        let mut c = CsSpec::new(6 << 1 | 1 << 11, [1, 1, 1]);
        c.table = Some(5);
        c.used = vec![(0, 0, 5)];
        cs_blob(&lines, &c)
    }

    #[test]
    fn image_gather4_l_returns_the_footprint_in_the_gather_order() {
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // a 4x4 image: red is 1 + 4 y + x, green 100 + red
        let texels: Vec<f32> = (0..16)
            .flat_map(|k| [k as f32 + 1.0, k as f32 + 101.0, 0.0, 1.0])
            .collect();
        let images = [StageImage {
            index: 2,
            storage: false,
            three_d: false,
            extent: [4, 4, 1],
            texels,
            wide: false,
            format: None,
        }];
        let mut table = vec![0u32; 16];
        table[0] = u32::from_le_bytes(*b"nVEW");
        table[1] = 2;
        // the footprint is the texels (0,1), (1,1), (1,0), (0,0) from the lower corner (x, y),
        // as x, y, z and w; the corner is floor(coordinate * 4 - 0.5), and edges clamp
        let cases: [([&str; 2], &str, [f32; 4]); 5] = [
            (["0x3e800000", "0x3e800000"], "0x1", [5.0, 6.0, 2.0, 1.0]),
            (
                ["0x3f200000", "0x3f200000"],
                "0x1",
                [15.0, 16.0, 12.0, 11.0],
            ),
            (["0x3f600000", "0x3f600000"], "0x1", [16.0; 4]),
            (
                ["0x3ec00000", "0x3f200000"],
                "0x2",
                [114.0, 115.0, 111.0, 110.0],
            ),
            (["0", "0"], "0x1", [1.0; 4]),
        ];
        for (uv, dmask, want) in cases {
            let t = translate_full(&cs_gather_l(uv[0], uv[1], dmask), None);
            assert_eq!(count_op(&t.words, OP_IMAGE_GATHER), 0);
            let (out, _) = g
                .run_stage(&t.words, [1, 1, 1], &[], &[(5, table.clone())], &images, 4)
                .unwrap();
            let got: Vec<f32> = out.iter().map(|b| f32::from_bits(*b)).collect();
            assert_eq!(got, want, "{uv:?} dmask {dmask}");
        }
    }

    #[test]
    fn a_slot_without_our_tag_names_the_null_view() {
        let Some(g) = device() else { return };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let t = translate_full(&cs_image_copy(&[]), None);
        // the SRV slot holds no tag and a second word far past every array: index 0 is read
        let magic = u32::from_le_bytes(*b"nVEW");
        let mut table = vec![0u32; 16];
        table[1] = 0x7fff_fff0;
        table[8] = magic;
        table[9] = 3;
        let null: Vec<f32> = (0..16).map(|k| k as f32 / 32.0).collect();
        let images = [
            StageImage {
                index: crate::d3d12::descriptor::NULL_VIEW,
                storage: false,
                three_d: false,
                extent: [2, 2, 1],
                texels: null.clone(),
                wide: false,
                format: None,
            },
            StageImage {
                index: 3,
                storage: true,
                three_d: true,
                extent: [4, 4, 2],
                texels: vec![-1.0; 4 * 4 * 4 * 2],
                wide: false,
                format: None,
            },
        ];
        let (_, back) = g
            .run_stage(&t.words, [1, 1, 1], &[], &[(5, table)], &images, 1)
            .unwrap();
        for texel in 0..16 {
            assert_eq!(
                &back[1][4 * texel..4 * texel + 4],
                &null[12..16],
                "texel {texel}"
            );
        }
    }
}

// ---------------------------------------------------------------------------------------
// Chunk 7c: quad operations

/// The lock-step wave evaluator over `lanes` console lanes; `v0` is the lane's own input.
fn lock(
    f: &Func,
    s: &Structured,
    lanes: u32,
    host: usize,
    ins: impl Fn(u32) -> Vec<(Reg, u32)>,
) -> Vec<Out> {
    let ids: Vec<u32> = (0..lanes).collect();
    let all: Vec<Vec<(Reg, u32)>> = ids.iter().map(|&l| ins(l)).collect();
    interp_wave(f, s, &all, &ids, host).unwrap()
}

fn quad_expect(sel: [usize; 4], lanes: u32, v: impl Fn(u32) -> u32) -> Vec<u32> {
    (0..lanes)
        .map(|n| v((n & !3) + sel[(n & 3) as usize] as u32))
        .collect()
}

#[test]
fn first_active_lane_compare_elects_one_lane_per_wave() {
    // HLSL WaveIsFirstLane: the lane whose console index is the first set bit of EXEC
    let asm = [
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_and_saveexec_b32 s3, vcc_lo",
        "v_mbcnt_lo_u32_b32 v1, -1, 0",
        "s_ff1_i32_b32 s4, exec_lo",
        "v_mov_b32 v2, 0",
        "v_cmp_eq_u32_e32 vcc_lo, s4, v1",
        "v_cndmask_b32_e64 v2, 0, 1, vcc_lo",
        "s_mov_b32 exec_lo, s3",
    ];
    let f = func(&asm);
    let st = structure(&f).unwrap();
    let uses: Vec<LaneUse> = st.masks.lanes.values().copied().collect();
    assert_eq!(
        uses.iter().filter(|u| **u == LaneUse::FirstActive).count(),
        1
    );
    assert_eq!(uses.iter().filter(|u| **u == LaneUse::Unused).count(), 1);
    validate(&translate(&f, &st).unwrap().words);
    // exact when the host subgroup is the console wave; refused on any other width
    assert!(crate::shader::io::refuse_wave(&f, &st, 32, false).is_ok());
    assert!(crate::shader::io::refuse_wave(&f, &st, 64, false).is_err());
    let out = lock(&f, &st, 64, 32, |l| vec![(Reg::V(0), l % 32)]);
    for (l, o) in out.iter().enumerate() {
        assert_eq!(get(o, Reg::V(2)), u32::from(l % 32 == 4), "lane {l}");
    }
    // a first-set index read elsewhere keeps both instructions what they were
    let mut more = asm.to_vec();
    more.push("v_mov_b32 v3, s4");
    let f = func(&more);
    let st = structure(&f);
    assert!(st.map_or(true, |st| !st
        .masks
        .lanes
        .values()
        .any(|u| matches!(u, LaneUse::FirstActive | LaneUse::Unused))));
}

#[test]
fn ds_swizzle_quad_modes_permute_inside_the_quad() {
    let cases: [(&str, [usize; 4]); 7] = [
        (
            "ds_swizzle_b32 v1, v0 offset:swizzle(QUAD_PERM,1,1,1,1)",
            [1; 4],
        ),
        (
            "ds_swizzle_b32 v1, v0 offset:swizzle(QUAD_PERM,1,0,3,2)",
            [1, 0, 3, 2],
        ),
        (
            "ds_swizzle_b32 v1, v0 offset:swizzle(QUAD_PERM,0,1,0,1)",
            [0, 1, 0, 1],
        ),
        (
            "ds_swizzle_b32 v1, v0 offset:swizzle(QUAD_PERM,3,2,1,0)",
            [3, 2, 1, 0],
        ),
        (
            "ds_swizzle_b32 v1, v0 offset:swizzle(QUAD_PERM,0,0,2,2)",
            [0, 0, 2, 2],
        ),
        // bitmask mode that leaves the bits above the quad alone
        (
            "ds_swizzle_b32 v1, v0 offset:swizzle(BITMASK_PERM,\"pppip\")",
            [2, 3, 0, 1],
        ),
        (
            "ds_swizzle_b32 v1, v0 offset:swizzle(BITMASK_PERM,\"ppp01\")",
            [1; 4],
        ),
    ];
    for (asm, sel) in cases {
        let (fun, s) = wave_ok(&[asm]);
        module_of(&fun).unwrap();
        for host in [4, 8, 32] {
            let out = lock(&fun, &s, 32, host, |l| vec![(Reg::V(0), 1000 + l * 7)]);
            let got: Vec<u32> = out.iter().map(|o| get(o, Reg::V(1))).collect();
            assert_eq!(
                got,
                quad_expect(sel, 32, |n| 1000 + n * 7),
                "{asm} host {host}"
            );
        }
    }
}

#[test]
fn dpp_quad_perm_swaps_the_source_then_runs_the_instruction() {
    // v1 = v0[quad lane 3 - k] + v2, floats; the old v1 is not read
    let (fun, s) =
        wave_ok(&["v_add_f32_dpp v1, v0, v2 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0xf"]);
    module_of(&fun).unwrap();
    let x = |n: u32| (n as f32 + 0.5).to_bits();
    let out = lock(&fun, &s, 16, 8, |l| {
        vec![(Reg::V(0), x(l)), (Reg::V(2), 100f32.to_bits())]
    });
    for (n, o) in out.iter().enumerate() {
        let src = (n & !3) + 3 - (n & 3);
        assert_eq!(f32::from_bits(get(o, Reg::V(1))), src as f32 + 0.5 + 100.0);
    }
    let (fun, s) =
        wave_ok(&["v_mov_b32_dpp v1, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"]);
    module_of(&fun).unwrap();
    let out = lock(&fun, &s, 8, 4, |l| vec![(Reg::V(0), 10 + l)]);
    let got: Vec<u32> = out.iter().map(|o| get(o, Reg::V(1))).collect();
    assert_eq!(got, [11, 10, 13, 12, 15, 14, 17, 16]);
    // dpp8 that stays in the quad, the same in both quads of its group of 8
    let (fun, s) = wave_ok(&["v_mov_b32_dpp v1, v0 dpp8:[1,0,3,2,5,4,7,6]"]);
    module_of(&fun).unwrap();
    let out = lock(&fun, &s, 8, 8, |l| vec![(Reg::V(0), 10 + l)]);
    let got: Vec<u32> = out.iter().map(|o| get(o, Reg::V(1))).collect();
    assert_eq!(got, [11, 10, 13, 12, 15, 14, 17, 16]);
}

#[test]
fn full_exec_dpp_right_shifts_keep_their_16_lane_rows() {
    for (asm, amount, zero) in [
        (
            "v_mov_b32_dpp v2, v1 row_shr:1 row_mask:0xf bank_mask:0xf",
            1,
            false,
        ),
        (
            "v_mov_b32_dpp v2, v1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1",
            1,
            true,
        ),
        (
            "v_mov_b32_dpp v2, v1 row_shr:15 row_mask:0xf bank_mask:0xf bound_ctrl:1",
            15,
            true,
        ),
        (
            "[w64] v_mov_b32_dpp v2, v1 row_shr:1 row_mask:0xf bank_mask:0xf",
            1,
            false,
        ),
        (
            "[w64] v_mov_b32_dpp v2, v1 row_shr:15 row_mask:0xf bank_mask:0xf bound_ctrl:1",
            15,
            true,
        ),
    ] {
        let (fun, st) = wave_ok(&[asm]);
        assert_eq!(lane_uses(&[asm]), [LaneUse::RowShift { amount, zero }]);
        module_of(&fun).unwrap();
        for host in [16, 32, 64] {
            assert!(crate::shader::io::refuse_wave(&fun, &st, host, false).is_ok());
            for (n, out) in lock(&fun, &st, 64, host as usize, |l| {
                vec![(Reg::V(1), 100 + l), (Reg::V(2), 900 + l)]
            })
            .iter()
            .enumerate()
            {
                let expected = if n % 16 >= usize::from(amount) {
                    100 + n as u32 - u32::from(amount)
                } else if zero {
                    0
                } else {
                    900 + n as u32
                };
                assert_eq!(
                    get(out, Reg::V(2)),
                    expected,
                    "{asm}, lane {n}, host {host}"
                );
            }
        }
        for host in [4, 8] {
            assert!(crate::shader::io::refuse_wave(&fun, &st, host, false).is_err());
        }
    }
}

#[test]
fn full_exec_dpp_left_shifts_keep_their_16_lane_rows() {
    for (asm, amount, zero) in [
        (
            "v_mov_b32_dpp v2, v1 row_shl:1 row_mask:0xf bank_mask:0xf",
            1,
            false,
        ),
        (
            "v_mov_b32_dpp v2, v1 row_shl:4 row_mask:0xf bank_mask:0xf bound_ctrl:1",
            4,
            true,
        ),
        (
            "v_mov_b32_dpp v2, v1 row_shl:15 row_mask:0xf bank_mask:0xf bound_ctrl:1",
            15,
            true,
        ),
        (
            "[w64] v_mov_b32_dpp v2, v1 row_shl:1 row_mask:0xf bank_mask:0xf",
            1,
            false,
        ),
        (
            "[w64] v_mov_b32_dpp v2, v1 row_shl:15 row_mask:0xf bank_mask:0xf bound_ctrl:1",
            15,
            true,
        ),
    ] {
        let (fun, st) = wave_ok(&[asm]);
        assert_eq!(lane_uses(&[asm]), [LaneUse::RowShl { amount, zero }]);
        module_of(&fun).unwrap();
        validate(&translate(&fun, &st).unwrap().words);
        for host in [16, 32, 64] {
            assert!(crate::shader::io::refuse_wave(&fun, &st, host, false).is_ok());
            for (n, out) in lock(&fun, &st, 64, host as usize, |l| {
                vec![(Reg::V(1), 100 + l), (Reg::V(2), 900 + l)]
            })
            .iter()
            .enumerate()
            {
                let expected = if n % 16 + usize::from(amount) < 16 {
                    100 + n as u32 + u32::from(amount)
                } else if zero {
                    0
                } else {
                    900 + n as u32
                };
                assert_eq!(
                    get(out, Reg::V(2)),
                    expected,
                    "{asm}, lane {n}, host {host}"
                );
            }
        }
        for host in [4, 8] {
            assert!(crate::shader::io::refuse_wave(&fun, &st, host, false).is_err());
        }
    }
}

#[test]
fn full_exec_dpp_row_mirror_flips_each_16_lane_row() {
    for asm in [
        "v_mov_b32_dpp v2, v1 row_mirror row_mask:0xf bank_mask:0xf",
        "[w64] v_mov_b32_dpp v2, v1 row_mirror row_mask:0xf bank_mask:0xf",
    ] {
        let (fun, st) = wave_ok(&[asm]);
        assert_eq!(lane_uses(&[asm]), [LaneUse::RowMirror]);
        module_of(&fun).unwrap();
        validate(&translate(&fun, &st).unwrap().words);
        for host in [16, 32, 64] {
            assert!(crate::shader::io::refuse_wave(&fun, &st, host, false).is_ok());
            for (n, out) in lock(&fun, &st, 64, host as usize, |l| {
                vec![(Reg::V(1), 100 + l), (Reg::V(2), 900 + l)]
            })
            .iter()
            .enumerate()
            {
                let source = (n & !15) | (15 - n % 16);
                assert_eq!(
                    get(out, Reg::V(2)),
                    100 + source as u32,
                    "{asm}, lane {n}, host {host}"
                );
            }
        }
        for host in [4, 8] {
            assert!(crate::shader::io::refuse_wave(&fun, &st, host, false).is_err());
        }
    }
}

#[test]
fn dpp_row_shifts_under_partial_exec_or_partial_row_masks_stay_refused() {
    assert_eq!(
        first_cross_lane(&[
            "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
            "s_and_saveexec_b32 s4, vcc_lo",
            "v_mov_b32_dpp v2, v1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1",
        ]),
        "v_mov_b32 (dpp)"
    );
    assert_eq!(
        first_cross_lane(&["v_mov_b32_dpp v2, v1 row_shr:1 row_mask:0x5 bank_mask:0xf",]),
        "v_mov_b32 (dpp)"
    );
    assert_eq!(
        first_cross_lane(&[
            "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
            "s_and_saveexec_b32 s4, vcc_lo",
            "s_cbranch_execz 3",
            "s_mov_b32 exec_lo, -1",
            "v_mov_b32_dpp v2, v1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1",
        ]),
        "v_mov_b32 (dpp)"
    );
}

#[test]
fn unproved_dpp_modes_stay_refused_by_name() {
    // A half-row mirror and a partial row mask are not translated.
    assert_eq!(
        first_cross_lane(&["v_mov_b32_dpp v1, v0 row_half_mirror row_mask:0xf bank_mask:0xf"]),
        "v_mov_b32 (dpp)"
    );
    assert_eq!(
        first_cross_lane(&["v_mov_b32_dpp v1, v0 row_shl:1 row_mask:0x5 bank_mask:0xf"]),
        "v_mov_b32 (dpp)"
    );
    assert_eq!(
        first_cross_lane(&["v_mov_b32_dpp v1, v0 quad_perm:[1,0,3,2] row_mask:0x5 bank_mask:0xf"]),
        "v_mov_b32 (dpp)"
    );
}

#[test]
fn a_spilled_lane_mask_comes_back_as_the_same_mask() {
    // VCC goes into a lane of a slot, is clobbered, and comes back through `v_readlane` as the
    // lane's own bit: per lane the spill is the identity
    let lines = [
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "v_writelane_b32 v8, vcc_lo, 5",
        "s_mov_b32 vcc_lo, 0",
        "v_readlane_b32 s3, v8, 5",
        "v_cndmask_b32_e64 v1, 0, 1, s3",
    ];
    let (fun, s) = wave_ok(&lines);
    assert_eq!(s.masks.slot_masks.len(), 1);
    module_of(&fun).unwrap();
    let out = lock(&fun, &s, 8, 8, |l| vec![(Reg::V(0), l)]);
    let got: Vec<u32> = out.iter().map(|o| get(o, Reg::V(1))).collect();
    assert_eq!(got, [0, 0, 0, 0, 1, 1, 1, 1]);
}

fn ballot_expect(lanes: u32, host: u32, set: impl Fn(u32) -> bool) -> Vec<(u32, u32, u32)> {
    // per lane: the count of set bits in its group, the first set host lane, the set bits
    // before it
    (0..lanes)
        .map(|n| {
            let g0 = n / host * host;
            let count = (g0..g0 + host).filter(|&k| set(k)).count() as u32;
            let first = (g0..g0 + host)
                .position(&set)
                .map_or(u32::MAX, |p| p as u32);
            let rank = (g0..n).filter(|&k| set(k)).count() as u32;
            (count, first, rank)
        })
        .collect()
}

#[test]
fn ballots_count_find_and_rank_the_set_lanes_of_the_host_group() {
    for (w64, lines) in [
        (
            false,
            vec![
                "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
                "s_bcnt1_i32_b32 s4, vcc_lo",
                "s_ff1_i32_b32 s5, vcc_lo",
                "v_readlane_b32 s6, v2, s5",
                "v_mbcnt_lo_u32_b32 v3, vcc_lo, 0",
                "v_mov_b32_e32 v4, s6",
            ],
        ),
        (
            true,
            vec![
                "[w64] v_cmp_lt_u32_e32 vcc, 3, v0",
                "[w64] s_bcnt1_i32_b64 s4, vcc",
                "[w64] s_ff1_i32_b64 s5, vcc",
                "[w64] v_readlane_b32 s6, v2, s5",
                "[w64] v_mbcnt_lo_u32_b32 v3, vcc_lo, 0",
                "[w64] v_mbcnt_hi_u32_b32 v3, vcc_hi, v3",
                "v_mov_b32_e32 v4, s6",
            ],
        ),
    ] {
        let (fun, s) = wave_ok(&lines);
        module_of(&fun).unwrap();
        for host in [8u32, 16, 32] {
            let out = lock(&fun, &s, 32, host as usize, |l| {
                vec![(Reg::V(0), l), (Reg::V(2), 500 + 3 * l)]
            });
            // the compare is on v0 = the lane: the bits are lane > 3
            let want2 = ballot_expect(32, host, |k| k > 3);
            for (n, o) in out.iter().enumerate() {
                let (count, first, _) = want2[n];
                assert_eq!(get(o, Reg::S(4)), count, "w64 {w64} host {host} lane {n}");
                // MBCNT counts the console mask, independently of host grouping.
                assert_eq!(
                    get(o, Reg::V(3)),
                    (n as u32).saturating_sub(4),
                    "w64 {w64} host {host} lane {n}"
                );
                let g0 = n as u32 / host * host;
                if first != u32::MAX {
                    assert_eq!(
                        get(o, Reg::V(4)),
                        500 + 3 * (g0 + first),
                        "host {host} lane {n}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_first_set_lane_can_feed_scalar_arithmetic() {
    let lines = [
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_ff1_i32_b32 s5, vcc_lo",
        "s_lshl_b32 s6, s5, 1",
    ];
    let (fun, st) = wave_ok(&lines);
    module_of(&fun).unwrap();
    assert!(narrow(&fun, 16).unwrap().contains("first lane"));
    for out in lock(&fun, &st, 32, 32, |l| vec![(V0, l)]) {
        assert_eq!(get(&out, S6), 8);
    }
}

#[test]
fn a_mask_compared_with_zero_or_another_mask_is_a_vote() {
    let flag = |lines: &[&str], lanes: u32, host: usize, f: fn(u32) -> u32| -> Vec<u32> {
        let (fun, s) = wave_ok(lines);
        module_of(&fun).unwrap();
        let out = lock(&fun, &s, lanes, host, |l| vec![(Reg::V(0), f(l))]);
        out.iter().map(|o| get(o, Reg::S(7))).collect()
    };
    let cmp = "v_cmp_lt_u32_e32 vcc_lo, 3, v0";
    // lg: some lane has its bit set; eq: none does
    let lg = [cmp, "s_cmp_lg_u32 vcc_lo, 0", "s_cselect_b32 s7, 1, 0"];
    let eq = [cmp, "s_cmp_eq_u32 vcc_lo, 0", "s_cselect_b32 s7, 1, 0"];
    // 16 lanes, host groups of 8: the first group (lanes 0..8) has bits 4..8 set, a group of
    // lanes below 4 has none
    assert_eq!(flag(&lg, 16, 8, |l| l), vec![1; 16]);
    assert_eq!(flag(&eq, 16, 8, |l| l), vec![0; 16]);
    assert_eq!(flag(&lg, 16, 4, |l| l), [vec![0; 4], vec![1; 12]].concat());
    // vcc against EXEC (all ones): equal when every lane of the group has its bit set
    let same = [
        cmp,
        "s_cmp_eq_u32 vcc_lo, exec_lo",
        "s_cselect_b32 s7, 1, 0",
    ];
    assert_eq!(flag(&same, 8, 4, |_| 9), vec![1; 8]);
    assert_eq!(flag(&same, 8, 4, |l| l), [vec![0; 4], vec![1; 4]].concat());
}

/// A wave32 sum the way a compiler lowers it: set the inactive lanes to 0, prefix inside the
/// rows of 16 by DPP shifts, carry row 0's total into row 1 by `v_permlanex16`, read lane 31.
const SUM_SECTION: [&str; 18] = [
    "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
    "s_and_saveexec_b32 s3, vcc_lo",
    "s_or_saveexec_b32 s4, -1",
    "v_cndmask_b32_e64 v1, 0, v0, s4",
    "v_mov_b32_dpp v2, v1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1",
    "v_add_nc_u32_e32 v1, v1, v2",
    "v_mov_b32_dpp v2, v1 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1",
    "v_add_nc_u32_e32 v1, v1, v2",
    "v_mov_b32_dpp v2, v1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1",
    "v_add_nc_u32_e32 v1, v1, v2",
    "v_mov_b32_dpp v2, v1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1",
    "v_add_nc_u32_e32 v1, v1, v2",
    "v_permlanex16_b32 v2, v1, -1, -1",
    "s_mov_b32 exec_lo, 0xffff0000",
    "v_add_nc_u32_e32 v1, v1, v2",
    "s_mov_b32 exec_lo, -1",
    "v_readlane_b32 s6, v1, 31",
    "s_mov_b32 exec_lo, s4",
];

#[test]
fn a_whole_wave_section_becomes_a_scan_and_a_reduction() {
    let mut lines = SUM_SECTION.to_vec();
    lines.extend(["v_mov_b32_e32 v3, v1", "v_mov_b32_e32 v4, s6"]);
    let (fun, s) = wave_ok(&lines);
    let outs: Vec<Scan> = s
        .masks
        .lanes
        .values()
        .filter_map(|u| match u {
            LaneUse::WaveOut { op, scan, .. } => {
                assert_eq!(*op, WaveOp::IAdd);
                Some(*scan)
            }
            _ => None,
        })
        .collect();
    assert_eq!(outs.len(), 2, "{outs:?}");
    assert!(outs.contains(&Scan::Inclusive) && outs.contains(&Scan::Reduce));
    module_of(&fun).unwrap();
    // the lanes up to 3 are inactive: they add nothing and keep their v3
    let value = |k: u32| if k > 3 { 100 + k } else { 0 };
    for host in [8usize, 16, 32] {
        let out = lock(&fun, &s, 32, host, |l| {
            vec![(Reg::V(0), if l > 3 { 100 + l } else { l })]
        });
        for (n, o) in out.iter().enumerate().skip(4) {
            let n = n as u32;
            let g0 = n / host as u32 * host as u32;
            let prefix: u32 = (g0..=n).map(value).sum();
            let total: u32 = (g0..g0 + host as u32).map(value).sum();
            assert_eq!(get(o, Reg::V(3)), prefix, "host {host} lane {n}");
            assert_eq!(get(o, Reg::V(4)), total, "host {host} lane {n}");
        }
    }
}

#[test]
fn a_whole_wave_section_the_simulation_does_not_model_is_refused() {
    // a product of two lane-crossing values is no reduction the simulation knows
    let mut lines = SUM_SECTION.to_vec();
    lines.insert(13, "v_mul_lo_u32 v2, v1, v2");
    assert_eq!(first_cross_lane(&lines), "v_mov_b32 (dpp)");
}

#[test]
fn a_register_the_next_section_overwrites_in_every_lane_is_not_a_result() {
    // two sums in a row reuse v1 and v2: the old values the second one names are never seen
    let mut lines = SUM_SECTION.to_vec();
    lines.push("v_mov_b32_e32 v4, s6");
    lines.extend_from_slice(&SUM_SECTION[2..]);
    lines.push("v_mov_b32_e32 v3, v1");
    let (fun, s) = wave_ok(&lines);
    module_of(&fun).unwrap();
    let out = lock(&fun, &s, 32, 32, |l| vec![(Reg::V(0), l)]);
    let total: u32 = (4..32).sum();
    assert!(out.iter().skip(4).all(|o| get(o, Reg::V(4)) == total));
}

#[test]
fn a_section_temporary_kept_as_old_value_by_a_partial_exec_write_is_not_a_result() {
    // the allocator reuses v2 after the section: the write under the narrowed EXEC names the
    // section's v2 as the old value of the lanes it skips, which nothing reads as data
    let mut lines = SUM_SECTION.to_vec();
    lines.extend([
        "v_mov_b32_e32 v4, s6",
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_and_saveexec_b32 s5, vcc_lo",
        "s_cbranch_execz 1",
        "v_mov_b32_e32 v2, v0",
        "s_mov_b32 exec_lo, s5",
        "v_mov_b32_e32 v3, v0",
    ]);
    // the branch makes the old v1 a phi at the join; the lock-step interpreter has no
    // divergent branches, so the section is checked to translate and validate
    let (fun, _) = wave_ok(&lines);
    module_of(&fun).unwrap();
}
/// A wave32 bitwise or the way a compiler lowers it: zero the inactive lanes, or the quads,
/// the half rows and the rows by DPP, the two rows by `v_permlanex16`; the result is read at
/// lane 31 once EXEC is back.
const OR_SECTION: [&str; 13] = [
    "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
    "s_and_saveexec_b32 s3, vcc_lo",
    "s_or_saveexec_b32 s4, -1",
    "v_cndmask_b32_e64 v1, 0, v0, s4",
    "v_or_b32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf fi:1",
    "v_or_b32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf fi:1",
    "v_or_b32_dpp v1, v1, v1 row_half_mirror row_mask:0xf bank_mask:0xf fi:1",
    "v_or_b32_dpp v1, v1, v1 row_mirror row_mask:0xf bank_mask:0xf fi:1",
    "v_permlanex16_b32 v9, v1, 0, 0",
    "v_or_b32_e32 v1, v9, v1",
    "s_mov_b32 exec_lo, s4",
    "v_readlane_b32 s6, v1, 31",
    "v_mov_b32_e32 v4, s6",
];

/// Insert a raw cross-lane instruction after a complete reduction, then observe lane 31.
/// The injected instruction runs under a constant EXEC; v1 already holds the reduction,
/// whereas v2 has no known old value. This distinguishes a fetch, a zero and a skipped write.
fn reduction_after_fetch(instruction: [u32; 2], exec: u32, read: u8) -> bool {
    let mut bytes: Vec<u8> = OR_SECTION[..10].iter().flat_map(|l| encoding(l)).collect();
    // s_mov_b32 exec_lo, literal
    bytes.extend([0xbe_fe_03_ff, exec].iter().flat_map(|w| w.to_le_bytes()));
    bytes.extend(instruction.iter().flat_map(|w| w.to_le_bytes()));
    bytes.extend(encoding(OR_SECTION[10]));
    let mut lane_read = encoding(OR_SECTION[11]);
    lane_read[4] = read; // source VGPR of v_readlane_b32
    bytes.extend(lane_read);
    bytes.extend(code(&OR_SECTION[12..]));
    let regs = EntryRegs::new().with_sgprs(0..16).with_vgprs(0..8);
    let fun = build(&bytes, 0, true, &regs).unwrap();
    let masks = crate::shader::structure::type_masks(&fun);
    if masks.cross_lane.is_empty() {
        assert!(masks.lanes.values().any(|u| matches!(
            u,
            LaneUse::WaveOut {
                op: WaveOp::Or,
                scan: Scan::Reduce,
                ..
            }
        )));
        true
    } else {
        false
    }
}

#[test]
fn permlane_fetch_inactive_and_bound_ctrl_preserve_only_real_reductions() {
    for opcode in [0x377, 0x378] {
        for fi in [0, 1] {
            for bc in [0, 1] {
                // v_permlane[x]16_b32 v1, v1, 0, 0; FI and BC occupy op_sel[0:1].
                let inst = [
                    0xd400_0001 | opcode << 16 | fi << 11 | bc << 12,
                    0x0201_0101,
                ];
                // Lane 31 reads inactive lane 16 (permlane) or 0 (permlanex).
                assert_eq!(
                    reduction_after_fetch(inst, 1 << 31, 1),
                    fi != 0 || bc == 0,
                    "opcode {opcode:x}, FI={fi}, BC={bc}"
                );
                assert!(reduction_after_fetch(inst, u32::MAX, 1));
                // FI/BC must never overwrite an inactive destination (lane 31).
                assert!(reduction_after_fetch(inst, 1, 1));
            }
        }
    }
}

#[test]
fn dpp_fetch_inactive_reads_the_source_even_with_bound_ctrl() {
    for fi in [0, 1] {
        for bc in [0, 1] {
            // v_mov_b32_dpp v2, v1 row_share:0; lane 31 reads inactive lane 16.
            let inst = [0x7e04_02fa, 0xff01_5001 | fi << 18 | bc << 19];
            assert_eq!(
                reduction_after_fetch(inst, 1 << 31, 2),
                fi != 0,
                "FI={fi}, BC={bc}"
            );
            assert!(reduction_after_fetch(inst, u32::MAX, 2));
            let keep_old = [0x7e02_02fa, inst[1]]; // destination v1 already has the reduction
            assert_eq!(
                reduction_after_fetch(keep_old, 1 << 31, 1),
                fi != 0 || bc == 0
            );
            assert!(reduction_after_fetch(keep_old, 1, 1));
            // Out-of-range row shifts still obey BC when FI is set.
            let shift = [keep_old[0], 0xff01_0101 | fi << 18 | bc << 19];
            assert_eq!(reduction_after_fetch(shift, 1 << 31, 1), bc == 0);
        }
    }
}

#[test]
fn a_lane_read_of_a_reduction_after_its_section_is_a_copy() {
    let (fun, s) = wave_ok(&OR_SECTION);
    let uses = lane_uses(&OR_SECTION);
    assert!(uses.contains(&LaneUse::Copy), "{uses:?}");
    assert!(uses.iter().any(|u| matches!(
        u,
        LaneUse::WaveOut {
            op: WaveOp::Or,
            scan: Scan::Reduce,
            ..
        }
    )));
    module_of(&fun).unwrap();
    // the lanes up to 3 are inactive: they add nothing
    let v0 = |l: u32| if l > 3 { 100 + l } else { l };
    let out = lock(&fun, &s, 32, 32, |l| vec![(Reg::V(0), v0(l))]);
    let want = (4..32).fold(0, |a, l| a | (100 + l));
    for o in out.iter().skip(4) {
        assert_eq!(get(o, Reg::V(4)), want);
    }
}

#[test]
fn a_section_that_hands_over_to_one_lane_ends_at_its_lane_read() {
    // no restore: EXEC becomes lane 0 alone (for a final atomic, say), then lane 31 is read
    let mut lines = OR_SECTION.to_vec();
    lines[10] = "s_mov_b32 exec_lo, 1";
    let (fun, s) = wave_ok(&lines);
    assert!(lane_uses(&lines).contains(&LaneUse::Copy));
    module_of(&fun).unwrap();
    let v0 = |l: u32| if l > 3 { 100 + l } else { l };
    let out = lock(&fun, &s, 32, 32, |l| vec![(Reg::V(0), v0(l))]);
    let want = (4..32).fold(0, |a, l| a | (100 + l));
    let got: Vec<u32> = out.iter().map(|o| get(o, Reg::V(4))).collect();
    assert_eq!(got[0], want);
    assert!(got[1..].iter().all(|&x| x == 0), "{got:?}");
}

#[test]
fn a_section_temporary_can_become_a_spill_slot() {
    // v9 carries the other row's total, then spills s0 and s1: a slot read sees the spill
    let mut lines = OR_SECTION.to_vec();
    lines.extend([
        "v_writelane_b32 v9, s0, 0",
        "v_writelane_b32 v9, s1, 1",
        "v_readlane_b32 s7, v9, 1",
        "v_mov_b32_e32 v6, s7",
    ]);
    let (fun, s) = wave_ok(&lines);
    assert!(s.masks.slots.contains(&9));
    module_of(&fun).unwrap();
    let v0 = |l: u32| if l > 3 { 100 + l } else { l };
    let out = lock(&fun, &s, 32, 32, |l| {
        vec![(Reg::V(0), v0(l)), (Reg::S(0), 5), (Reg::S(1), 6)]
    });
    let want = (4..32).fold(0, |a, l| a | (100 + l));
    for o in out.iter().skip(4) {
        assert_eq!((get(o, Reg::V(4)), get(o, Reg::V(6))), (want, 6));
    }
}

#[test]
fn a_slot_read_that_can_see_a_section_temporary_is_refused() {
    // lane 1 of v9 was never spilled: the read sees what the section left there
    let mut lines = OR_SECTION.to_vec();
    lines.extend([
        "v_writelane_b32 v9, s0, 0",
        "v_readlane_b32 s7, v9, 1",
        "v_mov_b32_e32 v6, s7",
    ]);
    let fun = func(&lines);
    assert!(!crate::shader::structure::type_masks(&fun)
        .slots
        .contains(&9));
    assert!(!first_cross_lane(&lines).is_empty());
}

#[test]
fn a_spill_lane_reused_for_a_mask_and_a_dword_is_typed_per_read() {
    // lane 5 holds a dword, then VCC: each read has the kind of the write it sees
    let lines = [
        "v_writelane_b32 v8, s0, 5",
        "v_readlane_b32 s6, v8, 5",
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "v_writelane_b32 v8, vcc_lo, 5",
        "v_readlane_b32 s3, v8, 5",
        "v_cndmask_b32_e64 v1, 0, 1, s3",
        "v_mov_b32_e32 v4, s6",
    ];
    let (fun, s) = wave_ok(&lines);
    assert_eq!(s.masks.slot_masks.len(), 1);
    module_of(&fun).unwrap();
    let out = lock(&fun, &s, 8, 8, |l| vec![(Reg::V(0), l), (S0, 77)]);
    let got: Vec<u32> = out.iter().map(|o| get(o, Reg::V(1))).collect();
    assert_eq!(got, [0, 0, 0, 0, 1, 1, 1, 1]);
    assert!(out.iter().all(|o| get(o, Reg::V(4)) == 77));
}

#[test]
fn mbcnt_masks_are_accepted_beside_a_console_lane_index() {
    assert_eq!(
        first_cross_lane(&[
            "v_mbcnt_lo_u32_b32 v5, -1, 0",
            "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
            "v_mbcnt_lo_u32_b32 v3, vcc_lo, 0",
        ]),
        ""
    );
}

// ---------------------------------------------------------------------------------------
// Wave-size dependence: what a host with subgroups narrower than the wave refuses

/// The refusal of `fun` on subgroups of `size`, if any.
fn narrow(fun: &Func, size: u32) -> Option<String> {
    let s = structure(fun).unwrap_or_else(|e| panic!("{e}"));
    crate::shader::io::refuse_wave(fun, &s, size, false)
        .err()
        .map(|e| e.to_string())
}

#[test]
fn a_wave_dependent_program_needs_a_full_wave_or_proved_exchange() {
    let wave64 = func(&[
        "[w64] v_cmp_lt_u32_e32 vcc, 3, v0",
        "[w64] s_bcnt1_i32_b64 s4, vcc",
    ]);
    let e = narrow(&wave64, 16).unwrap();
    assert!(e.contains("wave64") && e.contains("lane count"), "{e}");
    assert_eq!(narrow(&wave64, 32), None);
    assert_eq!(narrow(&wave64, 64), None);

    let sum = func(&[&SUM_SECTION[..], &["v_mov_b32_e32 v3, v1"]].concat());
    assert!(narrow(&sum, 16).unwrap().contains("prefix scan"));
    assert_eq!(narrow(&sum, 32), None);

    for (lines, what) in [
        (
            [
                "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
                "s_ff1_i32_b32 s5, vcc_lo",
                "v_readlane_b32 s6, v0, s5",
            ],
            "first lane",
        ),
        (
            [
                "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
                "s_cmp_lg_u32 vcc_lo, 0",
                "s_cselect_b32 s7, 1, 0",
            ],
            "vote",
        ),
    ] {
        for size in [8, 64] {
            let e = narrow(&func(&lines), size).unwrap();
            assert!(e.contains(what), "{what}: {e}");
        }
    }
    // the speculated region's `Any`
    let speculated = words(&SPECULATED);
    assert!(narrow(&speculated, 8).unwrap().contains("wave-wide branch"));
    assert_eq!(narrow(&speculated, 64), None);
}

#[test]
fn the_host_composed_model_treats_32_lanes_as_a_partial_wave() {
    let lines = [
        "[w64] v_cmp_lt_u32 vcc, 3, v0",
        "[w64] s_bcnt1_i32_b64 s4, vcc",
        "[w64] v_readfirstlane_b32 s5, v0",
    ];
    let (fun, s) = wave_ok(&lines);
    let composed = |fun: &Func, size| crate::shader::io::refuse_wave(fun, &s, size, true).is_ok();
    let full = crate::shader::io::refuse_wave(&fun, &s, 32, false).unwrap();
    assert_eq!(full.len(), 2);
    assert!(crate::shader::io::refuse_wave(&fun, &s, 32, true)
        .unwrap()
        .is_empty());
    assert!(composed(&func(&lines), 32));
    assert!(composed(&func(&lines), 64));
    // other widths stay refused, as does a wave32 program below its wave
    assert!(!composed(&func(&lines), 16));
    assert!(!composed(&func(&lines), 128));
    let wave32 = func(&[
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_bcnt1_i32_b32 s4, vcc_lo",
    ]);
    let s32 = structure(&wave32).unwrap();
    assert!(crate::shader::io::refuse_wave(&wave32, &s32, 16, true).is_err());
    // each half of 64 invocations on subgroups of 32 computes what a console wave of 64
    // computes when only its lanes 0..31 are launched
    let split = lock(&fun, &s, 64, 32, |l| vec![(V0, l)]);
    for (half, out) in split.chunks(32).enumerate() {
        let base = 32 * half as u32;
        let console = lock(&fun, &s, 32, 64, |l| vec![(V0, base + l)]);
        for (a, b) in out.iter().zip(&console) {
            assert_eq!(get(a, Reg::S(4)), get(b, Reg::S(4)));
            assert_eq!(get(a, Reg::S(5)), get(b, Reg::S(5)));
        }
        assert_eq!(get(&out[0], Reg::S(5)), base);
    }
}

/// Two console waves; the second first lane runs under a narrowed EXEC.
const EXCHANGED: [&str; 5] = [
    "[w64] v_readfirstlane_b32 s5, v0",
    "[w64] v_cmp_lt_u32 vcc, 3, v0",
    "[w64] s_and_saveexec_b64 s[2:3], vcc",
    "[w64] v_readfirstlane_b32 s6, v0",
    "[w64] s_mov_b64 exec, s[2:3]",
];

#[test]
fn a_wave64_compute_or_mesh_program_exchanges_first_lanes_between_its_halves() {
    let (fun, mut s) = wave_ok(&EXCHANGED);
    let exchange = crate::shader::io::refuse_wave(&fun, &s, 32, false).unwrap();
    assert_eq!(exchange.len(), 2);
    // other widths stay refused, and a width of 64 needs no exchange
    assert!(narrow(&func(&EXCHANGED), 16).is_some());
    assert!(narrow(&func(&EXCHANGED), 128).is_some());
    let at64 = crate::shader::io::refuse_wave(&fun, &s, 64, false).unwrap();
    assert!(at64.is_empty());
    s.exchange = exchange;
    let p = translate_wave(&fun, &s, 128).unwrap();
    validate(&p.words);
    // 128 invocations on subgroups of 32 read what two console waves of 64 read; the second
    // wave's EXEC lets no lane run when its inputs are small, and then reads lane 0
    for ins in [|l: u32| l, |l: u32| if l < 64 { l + 9 } else { 2 - l % 3 }] {
        let split = lock(&fun, &s, 128, 32, |l| vec![(V0, ins(l))]);
        for (wave, out) in split.chunks(64).enumerate() {
            let base = 64 * wave as u32;
            let console = lock(&fun, &s, 64, 64, |l| vec![(V0, ins(base + l))]);
            for (a, b) in out.iter().zip(&console) {
                assert_eq!(get(a, Reg::S(5)), get(b, Reg::S(5)));
                assert_eq!(get(a, Reg::S(6)), get(b, Reg::S(6)));
            }
            assert_eq!(get(&out[63], Reg::S(5)), ins(base));
        }
    }
    // A converged count shares the exchange path. Unproved branches and loops stay refused.
    let beside = [
        "[w64] v_readfirstlane_b32 s5, v0",
        "[w64] v_cmp_lt_u32 vcc, 3, v0",
        "[w64] s_bcnt1_i32_b64 s4, vcc",
    ];
    assert_eq!(narrow(&func(&beside), 32), None);
    let branch = [
        "s_cmp_eq_u32 s0, 0",
        "s_cbranch_scc1 1",
        "[w64] v_readfirstlane_b32 s5, v0",
    ];
    let repeated = [
        "[w64] v_readfirstlane_b32 s5, v0",
        "s_add_u32 s0, s0, 1",
        "s_cmp_lt_u32 s0, 4",
        "s_cbranch_scc1 -4",
    ];
    for (lines, what) in [
        (&branch[..], "first active lane"),
        (&repeated[..], "first active lane"),
    ] {
        let why = narrow(&func(lines), 32).unwrap_or_else(|| panic!("{lines:?} accepted"));
        assert!(why.contains(what), "{why}");
    }
}

const LOOP_FIRST: [&str; 9] = [
    "s_mov_b32 s0, 0",
    "[w64] v_cmp_lt_u32 vcc, 3, v0",
    "[w64] s_and_saveexec_b64 s[2:3], vcc",
    "[w64] v_readfirstlane_b32 s5, v0",
    "v_add_nc_u32_e32 v0, 1, v0",
    "s_add_u32 s0, s0, 1",
    "s_cmp_lt_u32 s0, 4",
    "s_cbranch_scc1 -5",
    "[w64] s_mov_b64 exec, s[2:3]",
];

#[test]
fn first_lanes_exchange_in_workgroup_uniform_branches_and_loops() {
    for init in ["s_mov_b32 s0, 0", "s_mov_b32 s0, 1"] {
        let lines = [
            init,
            "s_mov_b32 s5, 9",
            "s_cmp_eq_u32 s0, 0",
            "s_cbranch_scc1 1",
            "[w64] v_readfirstlane_b32 s5, v0",
            "v_mov_b32_e32 v4, s5",
        ];
        let (fun, mut s) = wave_ok(&lines);
        s.exchange = crate::shader::io::refuse_wave(&fun, &s, 32, false).unwrap();
        assert_eq!(s.exchange.len(), usize::from(init == "s_mov_b32 s0, 1"));
        validate(&translate_wave(&fun, &s, 128).unwrap().words);
        let exact = structure(&fun).unwrap();
        for host in [32, 64] {
            let out = lock(&fun, &s, 64, host, |l| vec![(V0, 100 + l)]);
            let console = lock(&fun, &exact, 64, 64, |l| vec![(V0, 100 + l)]);
            assert_eq!(out, console);
            let want = if init == "s_mov_b32 s0, 0" { 9 } else { 100 };
            assert!(out.iter().all(|o| get(o, Reg::V(4)) == want));
        }
    }
    let mut conditional = LOOP_FIRST.to_vec();
    conditional.splice(3..3, ["s_cmp_eq_u32 s0, 0", "s_cbranch_scc1 1"]);
    conditional[9] = "s_cbranch_scc1 -7";
    for lines in [&LOOP_FIRST[..], &conditional] {
        let (fun, mut s) = wave_ok(lines);
        s.exchange = crate::shader::io::refuse_wave(&fun, &s, 32, false).unwrap();
        assert_eq!(s.exchange.len(), 1);
        validate(&translate_wave(&fun, &s, 128).unwrap().words);
        let exact = structure(&fun).unwrap();
        // High half only, both halves, and empty EXEC. The winning value changes
        // each iteration; an empty EXEC reads lane zero's original value.
        for first in [0, 17, 32, 63, 64] {
            let input = |l| vec![(V0, if l >= first { 100 + l } else { l % 4 })];
            let console = lock(&fun, &exact, 64, 64, input);
            for host in [32, 64] {
                let out = lock(&fun, &s, 64, host, input);
                assert_eq!(out, console, "host {host}, first {first}");
                let want = if first == 64 { 0 } else { 103 + first };
                assert!(out.iter().all(|o| get(o, Reg::S(5)) == want));
            }
        }
        // Distinct masks in two waves, and a partial final console wave, share no result slot.
        for lanes in [96, 128] {
            let input = |l| vec![(V0, if !(32..96).contains(&l) { 100 + l } else { 0 })];
            for host in [32, 64] {
                let out = lock(&fun, &s, lanes, host, input);
                let console = lock(&fun, &exact, lanes, 64, input);
                assert_eq!(out, console, "{lanes} lanes, host {host}");
            }
            validate(&translate_wave(&fun, &s, lanes).unwrap().words);
        }
    }
}

fn voted(branch: &'static str) -> Vec<&'static str> {
    vec![
        "s_mov_b32 s4, 10",
        "[w64] v_cmp_lt_u32 vcc, 3, v0",
        "[w64] s_and_saveexec_b64 s[2:3], vcc",
        branch,
        "s_add_u32 s4, s4, 1",
        "[w64] s_mov_b64 exec, s[2:3]",
        "v_mov_b32_e32 v1, s4",
    ]
}

#[test]
fn wave64_branch_votes_exchange_before_inverting_the_test() {
    for branch in ["s_cbranch_execz 1", "s_cbranch_execnz 1"] {
        let lines = voted(branch);
        let (fun, mut s) = wave_ok(&lines);
        assert!(s
            .branches
            .iter()
            .any(|b| matches!(b, Some(BranchKind::Wave(_)))));
        s.exchange = crate::shader::io::refuse_wave(&fun, &s, 32, false).unwrap();
        assert_eq!(s.exchange.len(), 1);
        validate(&translate_wave(&fun, &s, 128).unwrap().words);
        let exact = structure(&fun).unwrap();
        // No lane, one lane in either half, or all lanes vote to enter. Every invocation,
        // including an inactive half, must receive the scalar the console wave computes.
        for selected in [None, Some(0), Some(31), Some(32), Some(63), Some(64)] {
            let input = |l| {
                vec![(
                    V0,
                    u32::from(selected == Some(l) || selected == Some(64)) * 7,
                )]
            };
            let console = lock(&fun, &exact, 64, 64, input);
            let entered = selected.is_some() == (branch == "s_cbranch_execz 1");
            for host in [32, 64] {
                let out = lock(&fun, &s, 64, host, input);
                assert_eq!(out, console, "{branch}, {selected:?}, host {host}");
                assert!(out
                    .iter()
                    .all(|o| get(o, Reg::V(1)) == 10 + u32::from(entered)));
            }
        }
    }
}

fn voted_loop() -> Vec<&'static str> {
    let mut lines = vec!["s_mov_b32 s0, 0"];
    let vote = voted("s_cbranch_execz 1");
    lines.extend_from_slice(&vote[..6]);
    lines.extend([
        "s_add_u32 s0, s0, 1",
        "s_cmp_lt_u32 s0, 4",
        "s_cbranch_scc1 -8",
    ]);
    lines.push(vote[6]);
    lines
}

#[test]
fn wave64_branch_votes_exchange_in_a_workgroup_uniform_loop() {
    let mut lines = voted_loop();
    let (fun, mut s) = wave_ok(&lines);
    s.exchange = crate::shader::io::refuse_wave(&fun, &s, 32, false).unwrap();
    assert_eq!(s.exchange.len(), 1);
    validate(&translate_wave(&fun, &s, 128).unwrap().words);
    let exact = structure(&fun).unwrap();
    for selected in [0, 32, 63, 64] {
        let input = |l| vec![(V0, if l == selected { 7 } else { 0 })];
        let console = lock(&fun, &exact, 64, 64, input);
        for host in [32, 64] {
            let out = lock(&fun, &s, 64, host, input);
            assert_eq!(out, console);
            assert!(out
                .iter()
                .all(|o| get(o, Reg::V(1)) == if selected == 64 { 10 } else { 14 }));
        }
    }
    lines[0] = "s_mov_b32 s0, s8";
    assert!(narrow(&func(&lines), 32)
        .unwrap()
        .contains("workgroup-uniform"));
}

#[test]
fn wave64_exchanges_refuse_control_that_can_differ_between_console_waves() {
    // Even a wave-wide vote cannot synchronize different console waves in a workgroup.
    // Both an inner vote and a first-lane read behind an unknown scalar branch stay refused.
    for inner in [
        vec!["[w64] v_readfirstlane_b32 s5, v0"],
        voted("s_cbranch_execz 1"),
    ] {
        let skip = if inner.len() == 1 {
            "s_cbranch_scc1 1"
        } else {
            "s_cbranch_scc1 4"
        };
        let mut lines = vec!["s_cmp_eq_u32 s0, 0", skip];
        if inner.len() > 1 {
            // Skip the vote's header to its join (the restore), making its barrier conditional.
            lines.extend_from_slice(&inner[1..]);
        } else {
            lines.extend(inner);
        }
        let why = narrow(&func(&lines), 32).unwrap();
        assert!(
            why.contains("workgroup-uniform exchange control flow"),
            "{why}"
        );
    }
    // A varying branch chooses the initial loop count through a phi. Constant-valued arms
    // do not prove that every console wave executes the same number of iterations.
    let lines = [
        "s_mov_b32 s0, 0",
        "s_cmp_eq_u32 s1, 0",
        "s_cbranch_scc1 1",
        "s_add_u32 s0, s0, 1",
        "[w64] v_readfirstlane_b32 s5, v0",
        "s_add_u32 s0, s0, 1",
        "s_cmp_lt_u32 s0, 4",
        "s_cbranch_scc1 -4",
    ];
    assert!(narrow(&func(&lines), 32)
        .unwrap()
        .contains("workgroup-uniform"));
    let lines = [
        "[w64] v_cmp_lt_u32 vcc, 3, v0",
        "[w64] s_and_saveexec_b64 s[2:3], vcc",
        "s_cbranch_execz 2",
        "[w64] v_readfirstlane_b32 s5, v0",
        "s_add_u32 s4, s4, 1",
        "[w64] s_mov_b64 exec, s[2:3]",
        "v_mov_b32_e32 v1, s4",
    ];
    assert!(narrow(&func(&lines), 32)
        .unwrap()
        .contains("first active lane without workgroup-uniform"));
}

#[test]
fn quads_own_lanes_and_uniform_values_run_on_any_subgroup_size() {
    // the maximum of one value every lane holds
    let max: Vec<String> = SUM_SECTION
        .iter()
        .map(|l| {
            if l.starts_with("v_cndmask") {
                "v_mov_b32_e32 v1, s0".to_string()
            } else {
                l.replace("v_add_nc_u32_e32", "v_max_u32_e32")
            }
        })
        .chain(["v_mov_b32_e32 v4, s6".to_string()])
        .collect();
    let max: Vec<&str> = max.iter().map(String::as_str).collect();
    let programs: [&[&str]; 4] = [
        &["ds_swizzle_b32 v1, v0 offset:swizzle(QUAD_PERM,1,0,3,2)"],
        &["[w64] v_mov_b32 v9, s0", "[w64] v_readfirstlane_b32 s5, v9"],
        // EXEC at entry holds every lane
        &["s_cmp_lg_u32 exec_lo, 0", "s_cselect_b32 s7, 1, 0"],
        &max,
    ];
    for lines in programs {
        let (fun, _) = wave_ok(lines);
        assert_eq!(narrow(&fun, 4), None, "{lines:?}");
    }
}

// ---------------------------------------------------------------------------------------
// Chunk 7c on a device: one program per subgroup feature, a whole wave in one workgroup

/// Runs on the backend's device (`NATIV64_GPU`, lavapipe in CI; `NATIV64_SPIRV_DEVICE`
/// overrides it): every lane's registers against the wave evaluator with one of the device's
/// subgroup sizes, invocation `n` being console lane `n`.
#[test]
fn subgroup_programs_on_a_device_match_the_wave_evaluator() {
    let want = match std::env::var("NATIV64_SPIRV_DEVICE") {
        Ok(name) => name,
        // opening it also checks that it meets what the backend requires
        Err(_) => match crate::backend::vk::Gpu::open() {
            Ok(g) => g.name().to_string(),
            Err(e) => {
                assert!(
                    std::env::var_os("NATIV64_GPU").is_none(),
                    "NATIV64_GPU is set: {e}"
                );
                println!("skipped: no Vulkan device ({e})");
                return;
            }
        },
    };
    let _lock = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let g = Gpu::named(&want).unwrap_or_else(|e| panic!("{want}: {e}"));
    let (min, max) = g.subgroup_sizes;
    let widths: Vec<usize> = (2..8)
        .map(|k| 1 << k)
        .filter(|&w| w >= min && w <= max)
        .map(|w| w as usize)
        .collect();
    println!("{want}: subgroups of {min} to {max}");
    let mut sum = SUM_SECTION.to_vec();
    sum.extend(["v_mov_b32_e32 v3, v1", "v_mov_b32_e32 v4, s6"]);
    let programs: [(&str, u32, Vec<&str>); 9] = [
        (
            "quad swizzle: broadcast, swap, select",
            32,
            vec![
                "ds_swizzle_b32 v1, v0 offset:swizzle(QUAD_PERM,1,1,1,1)",
                "ds_swizzle_b32 v2, v0 offset:swizzle(QUAD_PERM,1,0,3,2)",
                "ds_swizzle_b32 v3, v0 offset:swizzle(QUAD_PERM,0,0,2,2)",
            ],
        ),
        (
            "DPP quad_perm",
            32,
            vec!["v_add_nc_u32_dpp v1, v0, v0 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0xf"],
        ),
        (
            "ballot, mask as data and shuffle, wave32",
            32,
            vec![
                "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
                "s_bcnt1_i32_b32 s4, vcc_lo",
                "s_ff1_i32_b32 s5, vcc_lo",
                "v_readlane_b32 s6, v0, s5",
                "v_mbcnt_lo_u32_b32 v3, vcc_lo, 0",
                "v_mov_b32_e32 v4, s6",
            ],
        ),
        (
            "ballot, wave64",
            64,
            vec![
                "[w64] v_cmp_lt_u32_e32 vcc, 3, v0",
                "[w64] s_bcnt1_i32_b64 s4, vcc",
                "[w64] v_mbcnt_lo_u32_b32 v3, vcc_lo, 0",
                "[w64] v_mbcnt_hi_u32_b32 v3, vcc_hi, v3",
            ],
        ),
        (
            "votes",
            32,
            vec![
                "v_cmp_lt_u32_e32 vcc_lo, 11, v0",
                "s_cmp_lg_u32 vcc_lo, 0",
                "s_cselect_b32 s7, 1, 0",
                "s_cmp_eq_u32 vcc_lo, exec_lo",
                "s_cselect_b32 s6, 1, 0",
            ],
        ),
        ("whole-wave sum and prefix sum", 32, sum),
        ("first lanes exchanged, wave64", 128, EXCHANGED.to_vec()),
        (
            "first lanes exchanged in a loop, wave64",
            128,
            LOOP_FIRST.to_vec(),
        ),
        (
            "branch votes exchanged in a loop, wave64",
            128,
            voted_loop(),
        ),
    ];
    for (what, lanes, lines) in programs {
        let (fun, mut s) = wave_ok(&lines);
        if lanes == 128 {
            s.exchange = crate::shader::structure::wave_exchanges(&fun, &s).unwrap();
        }
        s.exchange
            .extend(crate::shader::structure::console_exchanges(&fun, &s).unwrap());
        let p = translate_wave(&fun, &s, lanes).unwrap_or_else(|e| panic!("{what}: {e}"));
        validate(&p.words);
        let ins = |l: u32| vec![(V0, l)];
        let mut words = Vec::new();
        for l in 0..lanes {
            let of = ins(l);
            words.extend(
                p.inputs
                    .iter()
                    .map(|r| of.iter().find(|(x, _)| x == r).map_or(0, |x| x.1)),
            );
        }
        let n = p.outputs.len();
        let run = g
            .load(&p.words, words.len(), n * lanes as usize)
            .unwrap_or_else(|e| panic!("{what}: the device refuses the module: {e}"));
        let got = run.go(&words).unwrap_or_else(|e| panic!("{what}: {e}"));
        // the first lane and register that differ from the evaluator at `host`, if any
        let differs = |host: usize| {
            let want = lock(&fun, &s, lanes, host, ins);
            let mut compared = 0;
            for (lane, out) in want.iter().enumerate() {
                for (k, key) in p.outputs.iter().enumerate() {
                    let Some(&w) = out.get(key) else { continue };
                    let a = got[lane * n + k];
                    if a != w {
                        return Some(format!("lane {lane}, {}: {a:#x}, not {w:#x}", key.0));
                    }
                    compared += 1;
                }
            }
            assert!(compared >= lanes, "{what}: nothing compared");
            None
        };
        let bad: Vec<_> = widths.iter().map(|&w| (w, differs(w))).collect();
        match bad.iter().find(|(_, d)| d.is_none()) {
            Some((w, _)) => println!("{what}: as the evaluator with subgroups of {w}"),
            None => panic!("{what}: {bad:?}"),
        }
    }
}

#[test]
fn first_set_mask_indices_can_be_used_as_data() {
    for wave64 in [false, true] {
        let lines = if wave64 {
            vec![
                "[w64] v_cmp_lt_u32 vcc, 3, v0",
                "[w64] s_ff1_i32_b64 s5, vcc",
                "[w64] v_mov_b32 v2, s5",
            ]
        } else {
            vec![
                "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
                "s_ff1_i32_b32 s5, vcc_lo",
                "v_mov_b32 v2, s5",
            ]
        };
        let (fun, mut st) = wave_ok(&lines);
        assert!(st.masks.lanes.values().any(|u| *u == LaneUse::MaskFirst));
        let width = if wave64 { 64 } else { 32 };
        module_of(&fun).unwrap();
        for first in [0, 1, 31, 32, 63, 64] {
            let expected = if first < width { first } else { u32::MAX };
            for out in lock(&fun, &st, width, width as usize, |l| {
                vec![(V0, if l == first { 4 } else { 0 })]
            }) {
                assert_eq!(get(&out, Reg::V(2)), expected);
            }
            if wave64 {
                st.exchange = crate::shader::io::refuse_wave(&fun, &st, 32, false).unwrap();
                validate(&translate_wave(&fun, &st, 128).unwrap().words);
                for (l, out) in lock(&fun, &st, 128, 32, |l| {
                    vec![(V0, if l % 64 == first { 4 } else { 0 })]
                })
                .iter()
                .enumerate()
                {
                    assert_eq!(get(out, Reg::V(2)), expected, "lane {l}");
                }
            }
        }
    }
}

#[test]
fn first_set_mask_exchange_requires_workgroup_convergence() {
    for lines in [
        vec![
            "s_cmp_eq_u32 s0, 0",
            "s_cbranch_scc1 3",
            "[w64] v_cmp_lt_u32 vcc, 3, v0",
            "[w64] s_ff1_i32_b64 s5, vcc",
            "[w64] v_mov_b32 v2, s5",
        ],
        vec![
            "[w64] v_cmp_lt_u32 vcc, 3, v0",
            "[w64] s_ff1_i32_b64 s5, vcc",
            "[w64] v_mov_b32 v2, s5",
            "s_add_u32 s0, s0, 1",
            "s_cmp_lt_u32 s0, 4",
            "s_cbranch_scc1 -6",
        ],
    ] {
        let (fun, st) = wave_ok(&lines);
        module_of(&fun).unwrap();
        let e = crate::shader::io::refuse_wave(&fun, &st, 32, false)
            .unwrap_err()
            .to_string();
        assert!(e.contains("workgroup convergence"), "{e}");
    }
}

#[test]
fn first_set_refuses_unproved_scalar_mask_halves() {
    let lines = [
        "s_mov_b32 s0, 0",
        "s_mov_b32 s1, -1",
        "[w64] v_cmp_lt_u32 vcc, 3, v0",
        "[w64] s_and_b64 s[2:3], vcc, s[0:1]",
        "[w64] s_ff1_i32_b64 s5, s[2:3]",
        "[w64] v_mov_b32 v2, s5",
    ];
    assert_eq!(
        first_cross_lane(&lines),
        "s_and_b64 (incoherent wave64 mask pair)"
    );
}

#[test]
fn mask_word_moves_exchange_both_halves_and_keep_inactive_destinations() {
    for (source, half) in [
        ("[w64] v_mov_b32 v1, vcc_lo", 0),
        ("[w64] v_mov_b32 v1, vcc_hi", 1),
    ] {
        let lines = ["[w64] v_cmp_lt_u32 vcc, 3, v0", source];
        let (fun, mut st) = wave_ok(&lines);
        assert_eq!(lane_uses(&lines), [LaneUse::MaskWord { half }]);
        module_of(&fun).unwrap();
        st.exchange = crate::shader::io::refuse_wave(&fun, &st, 32, false).unwrap();
        validate(&translate_wave(&fun, &st, 128).unwrap().words);
        for (l, out) in lock(&fun, &st, 128, 32, |l| vec![(V0, l % 64)])
            .iter()
            .enumerate()
        {
            assert_eq!(
                get(out, Reg::V(1)),
                if half == 0 { 0xfffffff0 } else { u32::MAX },
                "lane {l}"
            );
        }
    }
    let lines = [
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_and_saveexec_b32 s4, vcc_lo",
        "v_mov_b32 v1, vcc_lo",
    ];
    let (fun, st) = wave_ok(&lines);
    module_of(&fun).unwrap();
    for (l, out) in lock(&fun, &st, 32, 32, |l| vec![(V0, l), (V1, 123)])
        .iter()
        .enumerate()
    {
        assert_eq!(get(out, V1), if l > 3 { 0xfffffff0 } else { 123 });
    }
}

#[test]
fn console_exchange_arrays_do_not_inherit_the_root_layout() {
    use crate::shader::io::{refuse_wave, CsIo, StageIo};

    for (lines, lanes) in [
        (vec!["ds_swizzle_b32 v1, v0 offset:16415"], 32),
        (
            vec!["v_cmp_lt_u32_e32 vcc_lo, 3, v0", "v_mov_b32 v1, vcc_lo"],
            512,
        ),
    ] {
        let regs = EntryRegs::new().with_vgprs(0..1);
        let f = build(&code(&lines), 0, true, &regs).unwrap();
        let mut st = structure(&f).unwrap();
        st.exchange = refuse_wave(&f, &st, 32, false).unwrap();
        assert_eq!(st.exchange.len(), 1);
        let io = StageIo::Compute(CsIo {
            user: 0..0,
            tables: Default::default(),
            whole_heap: false,
            group: [lanes, 1, 1],
            group_ids: Vec::new(),
            thread_ids: 1,
            used: Vec::new(),
            lds_bytes: 0,
            spill: false,
            constants: Default::default(),
        });
        // Both exchanges need 32 uints, like the explicitly laid out root data.
        // Probes lack that root block, so validate a real compute entry point.
        let t = super::emit::translate_io(&f, &st, &io, Default::default()).unwrap();
        validate(&t.words);
    }
}

#[test]
fn ds_swizzles_follow_the_isa_offset_modes_in_each_half() {
    let fft = [
        0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30, 1, 17, 9, 25, 5, 21, 13, 29, 3,
        19, 11, 27, 7, 23, 15, 31,
    ];
    let fft_mask16 = [
        0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15, 16, 24, 20, 28, 18, 26, 22, 30, 17,
        25, 21, 29, 19, 27, 23, 31,
    ];
    // Rotate mask=1 lists follow the ISA pseudocode, as confirmed by the public
    // RDNA2 measurements linked in docs/shaders.md (the ISA's worked lists disagree).
    let cases: Vec<(&str, Vec<u32>)> = vec![
        (
            "ds_swizzle_b32 v1, v0 offset:16415",
            (16..32).chain(0..16).collect(),
        ),
        (
            "ds_swizzle_b32 v1, v0 offset:16",
            [vec![0; 16], vec![16; 16]].concat(),
        ),
        ("ds_swizzle_b32 v1, v0 offset:960", vec![30; 32]),
        (
            "ds_swizzle_b32 v1, v0 offset:49184",
            (1..32).chain([0]).collect(),
        ),
        (
            "ds_swizzle_b32 v1, v0 offset:50208",
            [31].into_iter().chain(0..31).collect(),
        ),
        (
            "ds_swizzle_b32 v1, v0 offset:49185",
            vec![
                0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22,
                25, 24, 27, 26, 29, 28, 31, 30, 1,
            ],
        ),
        (
            "ds_swizzle_b32 v1, v0 offset:50209",
            vec![
                30, 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20,
                23, 22, 25, 24, 27, 26, 29, 28, 31,
            ],
        ),
        (
            "ds_swizzle_b32 v1, v0 offset:55329",
            vec![
                0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22,
                25, 24, 27, 26, 29, 28, 31, 30, 1,
            ],
        ),
        ("ds_swizzle_b32 v1, v0 offset:57344", fft.to_vec()),
        ("ds_swizzle_b32 v1, v0 offset:57360", fft_mask16.to_vec()),
        ("ds_swizzle_b32 v1, v0 offset:57375", (0..32).collect()),
        ("ds_swizzle_b32 v1, v0 offset:65520", fft_mask16.to_vec()),
    ];
    for (asm, expected) in cases {
        for wave64 in [false, true] {
            let line = if wave64 {
                format!("[w64] {asm}")
            } else {
                asm.to_string()
            };
            let (fun, st) = wave_ok(&[&line]);
            assert!(matches!(lane_uses(&[&line])[0], LaneUse::Swizzle { .. }));
            module_of(&fun).unwrap();
            let mut exchanged = st.clone();
            exchanged.exchange = crate::shader::io::refuse_wave(&fun, &st, 32, false).unwrap();
            validate(&translate_wave(&fun, &exchanged, 48).unwrap().words);
            for host in [32, 64] {
                assert!(crate::shader::io::refuse_wave(&fun, &st, host, false).is_ok());
                for (l, out) in lock(&fun, &st, 64, host as usize, |l| vec![(V0, 100 + l)])
                    .iter()
                    .enumerate()
                {
                    assert_eq!(
                        get(out, V1),
                        100 + (l as u32 & !31) + expected[l % 32],
                        "{line}, lane {l}"
                    );
                }
            }
            for host in [4, 8, 16] {
                let e = crate::shader::io::refuse_wave(&fun, &st, host, false)
                    .unwrap_err()
                    .to_string();
                assert!(
                    e.contains("ds_swizzle_b32") && e.contains("at least 32"),
                    "{e}"
                );
            }
        }
    }
}

#[test]
fn ds_swizzle_zeros_disabled_or_absent_sources_and_keeps_disabled_destinations() {
    let lines = [
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_and_saveexec_b32 s4, vcc_lo",
        "ds_swizzle_b32 v1, v0 offset:49184",
    ];
    let (fun, st) = wave_ok(&lines);
    module_of(&fun).unwrap();
    for (l, out) in lock(&fun, &st, 32, 32, |l| vec![(V0, l), (V1, 999)])
        .iter()
        .enumerate()
    {
        let expected = if l < 4 {
            999
        } else if l == 31 {
            0
        } else {
            l as u32 + 1
        };
        assert_eq!(get(out, V1), expected, "lane {l}");
    }
    let (fun, st) = wave_ok(&["ds_swizzle_b32 v1, v0 offset:16415"]);
    module_of(&fun).unwrap();
    for (l, out) in lock(&fun, &st, 48, 32, |l| vec![(V0, 100 + l)])
        .iter()
        .enumerate()
    {
        let expected = if l >= 32 { 0 } else { 100 + (l as u32 ^ 16) };
        assert_eq!(get(out, V1), expected, "lane {l}");
    }
}

#[test]
fn console_addressed_mask_and_ds_operations_require_converged_compute_flow() {
    let lines = [
        "s_cmp_eq_u32 s0, 0",
        "s_cbranch_scc1 2",
        "ds_swizzle_b32 v1, v0 offset:16415",
    ];
    let (fun, st) = wave_ok(&lines);
    for size in [32, 64] {
        let e = crate::shader::io::refuse_wave(&fun, &st, size, false)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("console lane addressing") && e.contains("convergence"),
            "{e}"
        );
    }
    // Graphics stages assign console lane numbers from the host's composed waves.
    assert!(crate::shader::io::refuse_wave(&fun, &st, 32, true)
        .unwrap()
        .is_empty());
}

#[test]
fn ds_quad_swizzle_zeros_disabled_sources() {
    let lines = [
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_and_saveexec_b32 s4, vcc_lo",
        "ds_swizzle_b32 v1, v0 offset:swizzle(QUAD_PERM,1,0,3,2)",
    ];
    let (fun, st) = wave_ok(&lines);
    module_of(&fun).unwrap();
    for (l, out) in lock(&fun, &st, 32, 32, |l| {
        vec![(V0, if l % 2 == 0 { 4 } else { 0 }), (V1, 999)]
    })
    .iter()
    .enumerate()
    {
        assert_eq!(get(out, V1), if l % 2 == 0 { 0 } else { 999 });
    }
}

#[test]
fn ds_quad_swizzles_remain_supported_in_lane_regions_and_their_join() {
    for (swizzle, xor) in [
        ("ds_swizzle_b32 v1, v0 offset:swizzle(QUAD_PERM,1,0,3,2)", 1),
        (
            "ds_swizzle_b32 v1, v0 offset:swizzle(BITMASK_PERM,\"pppip\")",
            2,
        ),
    ] {
        for at_join in [false, true] {
            let lines = if at_join {
                vec![
                    "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
                    "s_and_saveexec_b32 s4, vcc_lo",
                    "s_cbranch_execz 1",
                    "v_mov_b32 v2, 0",
                    "s_mov_b32 exec_lo, s4",
                    swizzle,
                ]
            } else {
                vec![
                    "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
                    "s_and_saveexec_b32 s4, vcc_lo",
                    "s_cbranch_execz 2",
                    swizzle,
                ]
            };
            let (fun, st) = wave_ok(&lines);
            assert!(st
                .branches
                .iter()
                .any(|b| matches!(b, Some(BranchKind::Lane(_)))));
            assert!(st
                .masks
                .lanes
                .values()
                .any(|u| matches!(u, LaneUse::Quad { .. })));
            module_of(&fun).unwrap();
            // Every lane enters, but the analysis must still accept the lane-wise branch.
            for host in [8, 32, 64] {
                for (l, out) in lock(&fun, &st, 64, host, |l| vec![(V0, 100 + l)])
                    .iter()
                    .enumerate()
                {
                    assert_eq!(get(out, V1), 100 + (l as u32 ^ xor));
                }
            }
        }
    }
}

#[test]
fn ds_swizzles_after_the_join_with_the_entry_exec_restored_are_supported() {
    // The shape of a reduction ladder: store from a few lanes under a lane-wise branch, then
    // restore EXEC and swizzle across the whole wave again. V0 is the lane number, so lanes 0-3
    // skip the region; the swizzled data is another register.
    for wave64 in [false, true] {
        for (swizzle, expected) in [
            (
                "ds_swizzle_b32 v1, v3 offset:16415",
                (0..32).map(|l| l ^ 16).collect::<Vec<u32>>(),
            ),
            (
                "ds_swizzle_b32 v1, v3 offset:49184",
                (1..32).chain([0]).collect(),
            ),
            (
                "ds_swizzle_b32 v1, v3 offset:57344",
                vec![
                    0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30, 1, 17, 9, 25, 5, 21,
                    13, 29, 3, 19, 11, 27, 7, 23, 15, 31,
                ],
            ),
        ] {
            let lines: Vec<&str> = if wave64 {
                vec![
                    "v_add_nc_u32 v3, 100, v0",
                    "v_mov_b32 v2, 1",
                    "[w64] v_cmp_lt_u32 vcc, 3, v0",
                    "[w64] s_and_saveexec_b64 s[8:9], vcc",
                    "s_cbranch_execz 2",
                    "v_mov_b32 v2, 0",
                    // a scalar write makes the branch a wave vote the evaluator can run diverged
                    "s_add_u32 s0, s0, 1",
                    "[w64] s_mov_b64 exec, s[8:9]",
                    swizzle,
                    "v_mov_b32 v4, s0",
                ]
            } else {
                vec![
                    "v_add_nc_u32 v3, 100, v0",
                    "v_mov_b32 v2, 1",
                    "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
                    "s_and_saveexec_b32 s4, vcc_lo",
                    "s_cbranch_execz 2",
                    "v_mov_b32 v2, 0",
                    // a scalar write makes the branch a wave vote the evaluator can run diverged
                    "s_add_u32 s0, s0, 1",
                    "s_mov_b32 exec_lo, s4",
                    swizzle,
                    "v_mov_b32 v4, s0",
                ]
            };
            let lanes = if wave64 { 64 } else { 32 };
            let (fun, st) = wave_ok(&lines);
            assert!(matches!(
                lane_uses(&lines).last(),
                Some(LaneUse::Swizzle { .. } | LaneUse::Quad { .. })
            ));
            module_of(&fun).unwrap();
            let mut exchanged = st.clone();
            if wave64 {
                exchanged.exchange = crate::shader::io::refuse_wave(&fun, &st, 32, false).unwrap();
                validate(&translate_wave(&fun, &exchanged, 128).unwrap().words);
            } else {
                exchanged.exchange = crate::shader::io::refuse_wave(&fun, &st, 32, false).unwrap();
                validate(&translate_wave(&fun, &exchanged, 32).unwrap().words);
            }
            for host in [8, 32, 64] {
                for (l, out) in lock(&fun, &st, lanes, host, |l| vec![(V0, l % lanes)])
                    .iter()
                    .enumerate()
                {
                    let l = l as u32;
                    let src = (l & !31) + expected[(l % 32) as usize];
                    assert_eq!(
                        get(out, V1),
                        100 + src,
                        "{swizzle}, wave64 {wave64}, host {host}, lane {l}"
                    );
                    assert_eq!(get(out, Reg::V(2)), u32::from(l % lanes < 4));
                }
            }
        }
    }
}

#[test]
fn ds_swizzles_after_a_long_chain_of_restored_regions_are_supported() {
    // A packing sequence opens and closes many lane-wise regions in a row; each restore reads
    // the EXEC its saveexec saved, so the chain back to the entry EXEC is long but acyclic.
    let mut lines = vec![
        "v_add_nc_u32 v3, 100, v0",
        "v_mov_b32 v2, 1",
        "[w64] v_cmp_lt_u32 vcc, 3, v0",
    ];
    for _ in 0..6 {
        lines.extend([
            "[w64] s_and_saveexec_b64 s[8:9], vcc",
            "s_cbranch_execz 2",
            "v_mov_b32 v2, 0",
            "s_add_u32 s0, s0, 1",
            "[w64] s_mov_b64 exec, s[8:9]",
        ]);
    }
    lines.push("ds_swizzle_b32 v1, v3 offset:8223");
    let (fun, st) = wave_ok(&lines);
    assert!(matches!(
        lane_uses(&lines).last(),
        Some(LaneUse::Swizzle { .. })
    ));
    let mut exchanged = st.clone();
    exchanged.exchange = crate::shader::io::refuse_wave(&fun, &st, 32, false).unwrap();
    validate(&translate_wave(&fun, &exchanged, 128).unwrap().words);
    // a chain broken by an unrelated write is still refused
    let mut broken = lines.clone();
    broken.insert(broken.len() - 1, "[w64] s_mov_b64 s[8:9], 0");
    broken.insert(broken.len() - 1, "[w64] s_mov_b64 exec, s[8:9]");
    assert_eq!(
        first_cross_lane(&broken),
        "ds_swizzle_b32 (source lanes under per-lane control flow are not proved)"
    );
}

#[test]
fn ds_swizzles_after_a_join_with_a_narrowed_exec_stay_refused() {
    let lines = [
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_and_saveexec_b32 s4, vcc_lo",
        "s_cbranch_execz 1",
        "v_mov_b32 v2, 0",
        "ds_swizzle_b32 v1, v0 offset:16415",
    ];
    assert_eq!(
        first_cross_lane(&lines),
        "ds_swizzle_b32 (source lanes under per-lane control flow are not proved)"
    );
}

#[test]
fn ds_swizzles_after_a_join_refuse_a_saved_exec_rewritten_on_one_path() {
    let msg = "ds_swizzle_b32 (source lanes under per-lane control flow are not proved)";
    for lines in [
        vec![
            "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
            "s_and_saveexec_b32 s4, vcc_lo",
            "s_cbranch_execz 2",
            "v_mov_b32 v2, 0",
            "s_mov_b32 s4, 0",
            "s_mov_b32 exec_lo, s4",
            "ds_swizzle_b32 v1, v3 offset:16415",
        ],
        vec![
            "[w64] v_cmp_lt_u32 vcc, 3, v0",
            "[w64] s_and_saveexec_b64 s[8:9], vcc",
            "s_cbranch_execz 2",
            "v_mov_b32 v2, 0",
            "[w64] s_mov_b64 s[8:9], 0",
            "[w64] s_mov_b64 exec, s[8:9]",
            "ds_swizzle_b32 v1, v3 offset:16415",
        ],
    ] {
        assert_eq!(first_cross_lane(&lines), msg, "{lines:?}");
    }
}

#[test]
fn ds_swizzles_in_a_join_inside_an_outer_lane_region_stay_refused() {
    // The inner join restores the outer region's narrowed EXEC, not the entry one.
    let lines = [
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_and_saveexec_b32 s4, vcc_lo",
        "s_cbranch_execz 7",
        "v_cmp_lt_u32_e32 vcc_lo, 5, v0",
        "s_and_saveexec_b32 s5, vcc_lo",
        "s_cbranch_execz 1",
        "v_mov_b32 v2, 0",
        "s_mov_b32 exec_lo, s5",
        "ds_swizzle_b32 v1, v3 offset:16415",
        "s_mov_b32 exec_lo, s4",
    ];
    assert_eq!(
        first_cross_lane(&lines),
        "ds_swizzle_b32 (source lanes under per-lane control flow are not proved)"
    );
}

#[test]
fn ds_swizzles_refuse_unproved_per_lane_flow() {
    let lines = [
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_and_saveexec_b32 s4, vcc_lo",
        "s_cbranch_execz 2",
        "ds_swizzle_b32 v1, v0 offset:16415",
    ];
    assert_eq!(
        first_cross_lane(&lines),
        "ds_swizzle_b32 (source lanes under per-lane control flow are not proved)"
    );
}

#[test]
fn console_exchanges_do_not_assume_a_subgroup_lane_mapping() {
    for lines in [
        vec![
            "[w64] v_cmp_lt_u32 vcc, 3, v0",
            "[w64] s_ff1_i32_b64 s5, vcc",
            "[w64] v_mov_b32 v2, s5",
            "[w64] v_mov_b32 v1, vcc_lo",
            "[w64] v_mov_b32 v3, vcc_hi",
        ],
        vec!["ds_swizzle_b32 v1, v0 offset:16415"],
    ] {
        let masks = lines.len() > 1;
        let (fun, mut st) = wave_ok(&lines);
        st.exchange = crate::shader::io::refuse_wave(&fun, &st, 32, false).unwrap();
        assert_eq!(st.exchange.len(), if masks { 3 } else { 1 });
        validate(&translate_wave(&fun, &st, 128).unwrap().words);
        // Consecutive physical subgroup invocations belong to different console waves.
        let order: Vec<u32> = (0..128).map(|n| n * 37 % 128).collect();
        let inputs: Vec<_> = order
            .iter()
            .map(|&l| {
                vec![(
                    V0,
                    if masks {
                        if l == 63 || l == 68 {
                            4
                        } else {
                            0
                        }
                    } else {
                        100 + l
                    },
                )]
            })
            .collect();
        let out = interp_wave(&fun, &st, &inputs, &order, 32).unwrap();
        for (out, lane) in out.iter().zip(order) {
            if masks {
                assert_eq!(get(out, V1), if lane < 64 { 0 } else { 16 });
                assert_eq!(get(out, Reg::V(2)), if lane < 64 { 63 } else { 4 });
                assert_eq!(get(out, Reg::V(3)), if lane < 64 { 1 << 31 } else { 0 });
            } else {
                assert_eq!(get(out, V1), 100 + (lane ^ 16));
            }
        }
    }
}

#[test]
fn first_set_preserves_uniform_scalar_bits_in_unlaunched_halves() {
    let lines = [
        "s_cmp_eq_u32 s8, s9",
        "[w64] s_cselect_b64 s[2:3], -1, 0",
        "s_mov_b32 s2, 0",
        "[w64] s_ff1_i32_b64 s5, s[2:3]",
        "[w64] v_mov_b32 v2, s5",
    ];
    let (fun, mut st) = wave_ok(&lines);
    module_of(&fun).unwrap();
    for exchange in [false, true] {
        if exchange {
            st.exchange = crate::shader::io::refuse_wave(&fun, &st, 32, false).unwrap();
        }
        validate(&translate_wave(&fun, &st, 32).unwrap().words);
        for (a, b, expected) in [(7, 7, 32), (7, 9, u32::MAX)] {
            for out in lock(&fun, &st, 32, 32, |_| vec![(Reg::S(8), a), (Reg::S(9), b)]) {
                assert_eq!(get(&out, Reg::V(2)), expected);
            }
        }
    }
}

/// A loop whose trip count is a per-lane value, as compilers lower it: a scalar counter,
/// `v_cmpx` keeps the lanes that reached their count, `s_andn2` drops them from the lanes
/// still looping, and the loop goes on while any lane is left.
const PER_LANE_COUNT_LOOP: [&str; 15] = [
    "[w64] v_mov_b32 v4, 0",
    "[w64] s_mov_b64 s[4:5], exec",
    "[w64] v_cmpx_ne_u32 0, v3",
    "[w64] s_cbranch_execz 10",
    "[w64] s_mov_b64 s[18:19], exec",
    "[w64] s_mov_b32 s7, 0",
    "[w64] s_branch 1",
    "[w64] s_and_b64 exec, s[20:21], s[18:19]",
    "[w64] s_mov_b64 s[20:21], exec",
    "[w64] v_add_nc_u32 v4, 1, v4",
    "[w64] s_add_i32 s7, s7, 1",
    "[w64] v_cmpx_eq_u32 s7, v3",
    "[w64] s_andn2_b64 s[18:19], s[18:19], exec",
    "[w64] s_cbranch_scc1 -7",
    "[w64] s_mov_b64 exec, s[4:5]",
];

#[test]
fn a_loop_runs_each_lane_its_own_count() {
    let (fun, s) = wave_ok(&PER_LANE_COUNT_LOOP);
    let p = translate(&fun, &s).unwrap();
    validate(&p.words);
    for (l, o) in wave(&fun, &s, 64, |l| vec![(V3, l % 5)]).iter().enumerate() {
        assert_eq!(get(o, V4), l as u32 % 5, "lane {l}");
    }
    let run = runner(&p);
    for n in [0, 1, 7] {
        let ins = [(V3, n)];
        let out = interp(&fun, &s, &ins).unwrap();
        assert_eq!(get(&out, V4), n);
        on_gpu(&run, &p, &PER_LANE_COUNT_LOOP, &ins, &out);
    }
}

#[test]
fn a_loop_with_a_runaway_count_leaves_at_the_trip_limit() {
    let (fun, s) = wave_ok(&PER_LANE_COUNT_LOOP);
    let p = translate(&fun, &s).unwrap();
    validate(&p.words);
    // the limit is compared in the module (OpConstant %u32 <id> LOOP_LIMIT)
    assert!(
        p.words
            .windows(4)
            .any(|w| w[0] == (4 << 16) | spirv::Op::Constant as u32
                && w[3] == super::emit::LOOP_LIMIT)
    );
    // a count no lane would reach for billions of trips: the device leaves the loop at the
    // limit (the evaluator, which follows the console, would not)
    let Some(run) = runner(&p) else {
        return;
    };
    let words: Vec<u32> = p
        .inputs
        .iter()
        .map(|r| if *r == V3 { u32::MAX } else { 0 })
        .collect();
    let got = {
        let _l = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        run.go(&words).unwrap_or_else(|e| panic!("{e}"))
    };
    let k = p.outputs.iter().position(|k| *k == (V4, false)).unwrap();
    // a trip costs a unit per `LOOP_COST_WORDS` of the body: a small body goes round at most
    // `LOOP_LIMIT` times, and well over the limit's 64th
    assert!(got[k] <= super::emit::LOOP_LIMIT);
    assert!(got[k] > super::emit::LOOP_LIMIT / 64, "{}", got[k]);
}

/// The runaway loop of `PER_LANE_COUNT_LOOP` with `pad` extra instructions in its body (the
/// loop's `s_cbranch_scc1` goes back over them too).
fn padded_count_loop(pad: usize) -> Vec<String> {
    let mut v: Vec<String> = PER_LANE_COUNT_LOOP.iter().map(|s| s.to_string()).collect();
    let at = v
        .iter()
        .position(|l| l.contains("v_add_nc_u32 v4, 1, v4"))
        .unwrap();
    for _ in 0..pad {
        v.insert(at + 1, "[w64] v_add_nc_u32 v4, 1, v4".into());
    }
    let back = v.iter().position(|l| l.contains("s_cbranch_scc1")).unwrap();
    v[back] = format!("[w64] s_cbranch_scc1 -{}", 7 + pad);
    let skip = v
        .iter()
        .position(|l| l.contains("s_cbranch_execz"))
        .unwrap();
    v[skip] = format!("[w64] s_cbranch_execz {}", 10 + pad);
    v
}

#[test]
fn a_runaway_loop_with_a_big_body_leaves_after_far_fewer_trips() {
    let trips = |pad: usize| -> Option<u32> {
        let lines = padded_count_loop(pad);
        let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        let (fun, s) = wave_ok(&refs);
        let p = translate(&fun, &s).unwrap();
        validate(&p.words);
        let run = runner(&p)?;
        let words: Vec<u32> = p
            .inputs
            .iter()
            .map(|r| if *r == V3 { u32::MAX } else { 0 })
            .collect();
        let got = {
            let _l = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            run.go(&words).unwrap_or_else(|e| panic!("{e}"))
        };
        let k = p.outputs.iter().position(|k| *k == (V4, false)).unwrap();
        // v4 counts the body's adds: `1 + pad` a trip
        Some(got[k] / (1 + pad as u32))
    };
    let (Some(small), Some(big)) = (trips(0), trips(3000)) else {
        return;
    };
    // the same runaway count: a body of 3000 more instructions gets a tenth of the trips or less
    assert!(big < small / 10, "small {small}, big {big}");
    assert!(big > 0);
}

/// Two scalar loops, one in the other, each running until its counter equals a count (s5 for
/// the outer, s1 for the inner); s2 counts the inner trips, s4 the outer ones.
const NESTED_COUNT_LOOPS: [&str; 10] = [
    "s_mov_b32 s4, 0",
    "s_mov_b32 s2, 0",
    "s_mov_b32 s0, 0",
    "s_add_u32 s2, s2, 1",
    "s_add_u32 s0, s0, 1",
    "s_cmp_lg_u32 s0, s1",
    "s_cbranch_scc1 -4",
    "s_add_u32 s4, s4, 1",
    "s_cmp_lg_u32 s4, s5",
    "s_cbranch_scc1 -8",
];

#[test]
fn nested_runaway_loops_share_one_trip_limit() {
    let (fun, s) = wave_ok(&NESTED_COUNT_LOOPS);
    let p = translate(&fun, &s).unwrap();
    validate(&p.words);
    // counts that end: every trip runs (the evaluator follows the console)
    let ins = [(Reg::S(5), 3), (Reg::S(1), 4)];
    let out = interp(&fun, &s, &ins).unwrap();
    assert_eq!(get(&out, Reg::S(2)), 12);
    let run = runner(&p);
    on_gpu(&run, &p, &NESTED_COUNT_LOOPS, &ins, &out);
    let Some(run) = run else {
        return;
    };
    // runaway counts in both loops: limited apart, the inner loop would run its limit once per
    // outer trip (2^40 trips, a lost device); shared, the inner one leaves at the limit and the
    // outer one right after, to the program's end, which the console program never reaches (it
    // must end the invocation, not be undefined); the outer count follows the inner loop's own
    // end, which never came
    let words: Vec<u32> = p
        .inputs
        .iter()
        .map(|r| {
            if matches!(r, Reg::S(1) | Reg::S(5)) {
                u32::MAX
            } else {
                0
            }
        })
        .collect();
    let got = {
        let _l = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        run.go(&words).unwrap_or_else(|e| panic!("{e}"))
    };
    let at = |r| p.outputs.iter().position(|k| *k == (r, false)).unwrap();
    // (these loop bodies are a few words each: a trip counts one unit or two)
    let inner = got[at(Reg::S(2))];
    assert!(
        inner <= super::emit::LOOP_LIMIT && inner > super::emit::LOOP_LIMIT / 64,
        "{inner}"
    );
    assert_eq!(got[at(Reg::S(4))], 0);
}

#[test]
fn a_dynamic_writelane_writes_the_lane_the_scalar_names() {
    // v8 is no spill slot (the write is at a dynamic lane): the lane the index names takes
    // the value, the others keep the old one
    let lines = [
        "v_mov_b32 v8, v1",
        "v_writelane_b32 v8, s0, s5",
        "v_readlane_b32 s2, v8, 5",
        "v_mov_b32 v6, s2",
    ];
    assert_eq!(
        lane_uses(&lines),
        [LaneUse::WriteLaneDyn, LaneUse::ReadLane { lane: 5 }]
    );
    let (fun, s) = wave_ok(&lines);
    module_of(&fun).unwrap();
    validate(&translate(&fun, &s).unwrap().words);
    // wave32: two console waves of 32, writing lane 5 and lane 9
    for host in [32, 64] {
        let out = lock(&fun, &s, 64, host, |l| {
            let idx = if l < 32 { 5 } else { 9 };
            vec![(S0, 77), (Reg::S(5), idx), (V1, 100 + l)]
        });
        for (n, o) in out.iter().enumerate() {
            let n = n as u32;
            let idx = if n < 32 { 5 } else { 9 };
            assert_eq!(
                get(o, Reg::V(8)),
                if n % 32 == idx { 77 } else { 100 + n },
                "host {host} lane {n}"
            );
            // lane 5 of the second wave was not written (a wave32 readlane is only
            // modeled per wave on a host subgroup of 32)
            if host == 32 || n < 32 {
                let read = if n < 32 { 77 } else { 137 };
                assert_eq!(get(o, Reg::V(6)), read, "host {host} lane {n}");
            }
        }
    }
    let e = narrow(&fun, 16).unwrap();
    assert!(e.contains("of another lane"), "{e}");
}

#[test]
fn a_dynamic_writelane_wave64_writes_the_lane_the_scalar_names() {
    let lines = [
        "[w64] v_mov_b32 v8, v1",
        "[w64] v_writelane_b32 v8, s0, s5",
        "[w64] v_readlane_b32 s2, v8, 40",
        "[w64] v_mov_b32 v6, s2",
    ];
    assert_eq!(
        lane_uses(&lines),
        [LaneUse::WriteLaneDyn, LaneUse::ReadLane { lane: 40 }]
    );
    let (fun, s) = wave_ok(&lines);
    module_of(&fun).unwrap();
    validate(&translate(&fun, &s).unwrap().words);
    for host in [64, 32] {
        let out = lock(&fun, &s, 64, host, |l| {
            vec![(S0, 77), (Reg::S(5), 7), (V1, 100 + l)]
        });
        for (n, o) in out.iter().enumerate() {
            let n = n as u32;
            assert_eq!(
                get(o, Reg::V(8)),
                if n == 7 { 77 } else { 100 + n },
                "host {host} lane {n}"
            );
            // lane 40 of the wave is not the written one: it kept its old value; on host
            // subgroups of 32 only the subgroup holding lane 40 reads it
            let want = if host == 64 || n >= 32 { 140 } else { 0 };
            assert_eq!(get(o, Reg::V(6)), want, "host {host} lane {n}");
        }
    }
}

#[test]
fn a_dynamic_writelane_reaches_a_lane_its_exec_bit_leaves_out() {
    // EXEC does not gate the write: lanes 0..3 are inactive in the region, lane 1 is written
    let lines = [
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_and_saveexec_b32 s3, vcc_lo",
        "v_mov_b32 v8, v1",
        "v_writelane_b32 v8, s0, s5",
        "s_mov_b32 exec_lo, s3",
        "v_readlane_b32 s2, v8, 1",
        "v_mov_b32 v6, s2",
    ];
    let (fun, s) = wave_ok(&lines);
    module_of(&fun).unwrap();
    validate(&translate(&fun, &s).unwrap().words);
    let out = lock(&fun, &s, 64, 32, |l| {
        vec![
            (S0, 1000 + l / 32),
            (Reg::S(5), 1),
            (V0, l % 32),
            (V1, 100 + l),
        ]
    });
    for (n, o) in out.iter().enumerate() {
        let n = n as u32;
        // lanes 0, 2 and 3 are neither moved into nor written
        if n % 32 == 1 {
            assert_eq!(get(o, Reg::V(8)), 1000 + n / 32, "lane {n}");
        } else if n % 32 > 3 {
            assert_eq!(get(o, Reg::V(8)), 100 + n, "lane {n}");
        }
        assert_eq!(get(o, Reg::V(6)), 1000 + n / 32, "lane {n}");
    }
}

#[test]
fn a_dynamic_writelane_wave32_gives_every_lane_its_exact_value() {
    // two waves with their own index and value; 34 wraps to lane 2 of the second
    let lines = ["v_mov_b32 v8, v1", "v_writelane_b32 v8, s0, s5"];
    assert_eq!(lane_uses(&lines), [LaneUse::WriteLaneDyn]);
    let (fun, s) = wave_ok(&lines);
    module_of(&fun).unwrap();
    validate(&translate(&fun, &s).unwrap().words);
    let out = lock(&fun, &s, 64, 32, |l| {
        let idx = if l < 32 { 17 } else { 34 };
        vec![(S0, 1000 + l / 32), (Reg::S(5), idx), (V1, 100 + l)]
    });
    for (n, o) in out.iter().enumerate() {
        let n = n as u32;
        let want = match n {
            17 => 1000,
            34 => 1001,
            _ => 100 + n,
        };
        assert_eq!(get(o, Reg::V(8)), want, "lane {n}");
    }
}

#[test]
fn a_dynamic_writelane_wave64_gives_every_lane_its_exact_value() {
    // same with two waves of 64, on every host subgroup size
    let lines = ["[w64] v_mov_b32 v8, v1", "[w64] v_writelane_b32 v8, s0, s5"];
    assert_eq!(lane_uses(&lines), [LaneUse::WriteLaneDyn]);
    let (fun, s) = wave_ok(&lines);
    module_of(&fun).unwrap();
    validate(&translate(&fun, &s).unwrap().words);
    for host in [64, 32] {
        let out = lock(&fun, &s, 128, host, |l| {
            let idx = if l < 64 { 40 } else { 7 };
            vec![(S0, 1000 + l / 64), (Reg::S(5), idx), (V1, 100 + l)]
        });
        for (n, o) in out.iter().enumerate() {
            let n = n as u32;
            let want = match n {
                40 => 1000,
                71 => 1001,
                _ => 100 + n,
            };
            assert_eq!(get(o, Reg::V(8)), want, "host {host} lane {n}");
        }
    }
}

#[test]
fn a_dynamic_writelane_to_an_inactive_lane_writes_that_lanes_exact_value() {
    // the written lane (2, then 3) has its EXEC bit clear and keeps the value once EXEC
    // is restored
    let lines = [
        "v_mov_b32 v8, v1",
        "v_cmp_lt_u32_e32 vcc_lo, 3, v0",
        "s_and_saveexec_b32 s3, vcc_lo",
        "v_writelane_b32 v8, s0, s5",
        "s_mov_b32 exec_lo, s3",
    ];
    let (fun, s) = wave_ok(&lines);
    module_of(&fun).unwrap();
    validate(&translate(&fun, &s).unwrap().words);
    let out = lock(&fun, &s, 64, 32, |l| {
        vec![
            (S0, 1000 + l / 32),
            (Reg::S(5), 2 + l / 32),
            (V0, l % 32),
            (V1, 100 + l),
        ]
    });
    for (n, o) in out.iter().enumerate() {
        let n = n as u32;
        let want = match n {
            2 => 1000,
            35 => 1001,
            _ => 100 + n,
        };
        assert_eq!(get(o, Reg::V(8)), want, "lane {n}");
    }
}

#[test]
fn two_dynamic_writelanes_in_a_row_reach_their_own_lanes() {
    // the second write reads the register the first one wrote
    let lines = [
        "v_mov_b32 v8, v1",
        "v_writelane_b32 v8, s0, s5",
        "v_writelane_b32 v8, s1, s6",
    ];
    assert_eq!(
        lane_uses(&lines),
        [LaneUse::WriteLaneDyn, LaneUse::WriteLaneDyn]
    );
    let (fun, s) = wave_ok(&lines);
    module_of(&fun).unwrap();
    validate(&translate(&fun, &s).unwrap().words);
    let out = lock(&fun, &s, 64, 32, |l| {
        let (first, second) = if l < 32 { (3, 20) } else { (9, 31) };
        vec![
            (S0, 1000 + l / 32),
            (S1, 2000 + l / 32),
            (Reg::S(5), first),
            (Reg::S(6), second),
            (V1, 100 + l),
        ]
    });
    for (n, o) in out.iter().enumerate() {
        let n = n as u32;
        let want = match n {
            3 => 1000,
            20 => 2000,
            41 => 1001,
            63 => 2001,
            _ => 100 + n,
        };
        assert_eq!(get(o, Reg::V(8)), want, "lane {n}");
    }
}

#[test]
fn a_writelane_whose_lane_source_is_not_an_sgpr_is_refused() {
    // the dynamic lane index must come from an SGPR; a vector source is not modeled
    for lines in [
        vec!["v_mov_b32 v8, v1", "v_writelane_b32 v8, s0, v1"],
        vec!["[w64] v_mov_b32 v8, v1", "[w64] v_writelane_b32 v8, s0, v1"],
    ] {
        let why = first_cross_lane(&lines);
        assert!(why.starts_with("v_writelane_b32 (dynamic"), "{why}");
        let fun = func(&lines);
        let e = structure(&fun).unwrap_err().to_string();
        assert!(e.contains("v_writelane_b32"), "{e}");
    }
}

#[test]
fn pc_relative_scalar_loads_take_first_lane_reads_of_a_bounded_vector_address() {
    // a clamped index made into a vector address, read back to scalars for s_load
    let lines = |between: &'static str| {
        vec![
            "[w64] v_med3_i32 v2, 3, 0, 8",
            "[w64] v_ashrrev_i32 v3, 31, v2",
            "[w64] v_lshlrev_b64 v[3:4], 2, v[2:3]",
            "[w64] v_add_co_u32 v5, vcc, v3, s0",
            PC_LANE_CARRY,
            "[w64] v_readfirstlane_b32 s2, v5",
            between,
            "[w64] v_readfirstlane_b32 s3, v6",
        ]
    };
    let f = pc_func(
        &lines("[w64] s_nop 0"),
        &["[w64] s_load_dword s4, s[2:3], 0"],
        9,
    );
    let p = translate(&f, &structure(&f).unwrap()).unwrap();
    validate(&p.words);
    // the halves read under different EXECs may come from different lanes
    let f = pc_func(
        &lines("[w64] s_mov_b64 exec, 0xffffffff"),
        &["[w64] s_load_dword s4, s[2:3], 0"],
        9,
    );
    let e = translate(&f, &structure(&f).unwrap()).expect_err("unpaired first-lane reads");
    assert!(e.to_string().contains("PC-relative"), "{e}");
}

#[test]
fn pc_relative_first_lane_addresses_use_the_wave_read_before_scalar_loads() {
    let mut lines = PC_LANE_INDEX.to_vec();
    lines.extend([
        PC_LANE_CARRY,
        "[w64] v_readfirstlane_b32 s2, v5",
        "[w64] v_readfirstlane_b32 s3, v6",
    ]);
    let f = pc_func(&lines, &["[w64] s_load_dword s4, s[2:3], 0"], 9);
    let mut s = structure(&f).unwrap();
    let p = translate(&f, &s).unwrap();
    validate(&p.words);
    assert!(
        stage::count_op(&p.words, spirv::Op::GroupNonUniformShuffle as u32) > 0,
        "a varying symbolic address must read the first lane, even though its high half is symbolic"
    );
    // Only console lanes 0..8 built the address. The upper host half is empty,
    // but its scalar load still executes and must have a bounded array index.
    s.exchange = crate::shader::io::refuse_wave(&f, &s, 32, false).unwrap();
    let p = translate_wave(&f, &s, 64).unwrap();
    validate(&p.words);
    if !gpu::enabled() {
        return;
    }
    let _lock = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let g = Gpu::new().unwrap();
    let run = g
        .load_full_wave32(&p.words, 64 * p.inputs.len(), 64 * p.outputs.len())
        .unwrap();
    let out = run.go(&vec![0; 64 * p.inputs.len()]).unwrap();
    let at = p
        .outputs
        .iter()
        .position(|k| *k == (Reg::S(4), false))
        .unwrap();
    for lane in 0..64 {
        assert_eq!(out[lane * p.outputs.len() + at], 0x80000000, "lane {lane}");
    }
}

#[test]
fn pc_relative_scalar_loads_bound_the_index_in_empty_host_halves() {
    let lines = [
        "[w64] s_mov_b64 exec, 0xffffffff",
        "[w64] v_med3_i32 v2, 3, 0, 8",
        "[w64] v_ashrrev_i32 v3, 31, v2",
        "[w64] v_lshlrev_b64 v[3:4], 2, v[2:3]",
        "[w64] v_add_co_u32 v5, vcc, v3, s0",
        PC_LANE_CARRY,
        "[w64] v_readfirstlane_b32 s2, v5",
        "[w64] v_readfirstlane_b32 s3, v6",
    ];
    let f = pc_func(&lines, &["s_load_dwordx2 s[4:5], s[2:3], 0x8"], 10);
    let s = structure(&f).unwrap();
    assert!(s.masks.lanes.values().any(|u| *u == LaneUse::Copy));
    let p = translate_wave(&f, &s, 64).unwrap();
    validate(&p.words);
    // The address is uniform only under the low-half EXEC. An unconditional scalar
    // load in the empty upper half must stay inside the table, including its last word.
    let mut code = &p.words[5..];
    let mut bounded = false;
    while !code.is_empty() {
        let len = (code[0] >> 16) as usize;
        bounded |= code[0] & 0xffff == spirv::Op::ExtInst as u32
            && code[4] == spirv::GlslStd450Op::UMin as u32;
        code = &code[len..];
    }
    assert!(
        bounded,
        "a scalar table load needs a safe index in empty halves"
    );
    if !gpu::enabled() {
        return;
    }
    let _lock = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let g = Gpu::new().unwrap();
    let run = g
        .load_full_wave32(&p.words, 64 * p.inputs.len(), 64 * p.outputs.len())
        .unwrap();
    let out = run.go(&vec![0; 64 * p.inputs.len()]).unwrap();
    for (reg, expected) in [(Reg::S(4), 0x80000005), (Reg::S(5), 0x80000006)] {
        let at = p.outputs.iter().position(|k| *k == (reg, false)).unwrap();
        for lane in 0..64 {
            assert_eq!(
                out[lane * p.outputs.len() + at],
                expected,
                "{reg:?}, lane {lane}"
            );
        }
    }
}
