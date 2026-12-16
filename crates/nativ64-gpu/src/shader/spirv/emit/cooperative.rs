//! Workgroup cooperation for wave64: all invocations follow the selected console wave's
//! scalar control flow. Only its 64 lanes perform vector writes. Other console waves stay
//! dormant until their turn, so every exchange barrier has workgroup-uniform control flow.
//! Multi-wave callers exclude all memory writes and LDS accesses. Their console barriers
//! carry no communication and are removed; the mesh epilogue still synchronizes outputs.
//! Converged direct reductions also reuse the source exchange, with one base per wave.

use spirv::{BuiltIn, Op, StorageClass};

use super::{bad, Backend, IBin, ICmp, Scan, Tr, WaveOp, R};
use crate::shader::io::StageIo;

impl Tr<'_> {
    /// Evaluate exactly the original scalar expression on the exchanged leaves.
    /// No algebraic identity or reassociation is used, including for signed zero.
    pub(super) fn exchange_ordered(
        &mut self,
        i: &crate::shader::ir::Inst,
        op: WaveOp,
        tree: &crate::shader::structure::OrderedReduction,
        x: u32,
    ) -> R<u32> {
        use crate::shader::structure::OrderedNode;
        if self.group_lanes()? % 64 != 0 {
            return bad("an ordered reduction needs complete console waves");
        }
        let index = self.console_index();
        let (array, ptr) = self.cooperative_sources(x, index)?;
        let base = if self.s.cooperative {
            self.selected_base()
        } else {
            let mask = self.g.k(!63);
            self.g.ibin(IBin::And, index, mask)
        };
        let mut values = Vec::with_capacity(tree.nodes.len());
        for node in &tree.nodes {
            let value = match *node {
                OrderedNode::Lane(lane) => {
                    let lane = self.g.k(u32::from(lane));
                    let target = self.g.ibin(IBin::Add, base, lane);
                    let at = self.g.op(Op::AccessChain, ptr, &[array, target]);
                    let tu = self.g.t_u32();
                    self.g.load(tu, at)
                }
                OrderedNode::Constant(c) => self.g.k(c),
                OrderedNode::Apply(a, b) => match op {
                    WaveOp::FAdd => self.g.precise(super::FBin::Add, values[a], values[b]),
                    WaveOp::FMin | WaveOp::FMax => super::alu::float_minmax(
                        &mut self.g,
                        values[a],
                        values[b],
                        op == WaveOp::FMax,
                    ),
                    WaveOp::FAdd16 => self.half_add(i, values[a], values[b]),
                    _ => return bad("an ordered reduction with an unproved operation"),
                },
            };
            values.push(value);
        }
        self.exchange_barrier();
        Ok(values[tree.root])
    }

    pub(super) fn group_lanes(&self) -> R<u32> {
        match self.stage.as_ref().map(|s| s.io()) {
            Some(StageIo::Compute(c)) => Ok(c.group.iter().product()),
            Some(StageIo::Mesh(m)) => Ok(m.group_lanes),
            Some(_) => bad("workgroup cooperation outside compute or mesh"),
            None => self.wave_lanes.ok_or_else(|| {
                super::SpirvError::Malformed("workgroup cooperation in a single-lane probe".into())
            }),
        }
    }

    pub(super) fn console_index(&mut self) -> u32 {
        if self.s.paired
            || self
                .s
                .masks
                .lanes
                .values()
                .any(|u| *u == super::LaneUse::Rank)
        {
            // A permutation of physical workgroup invocations: every logical wave is a
            // full subgroup, with logical thread IDs derived from exactly the same index.
            if self.s.paired {
                // the built-ins below need it, whether or not an instruction crosses lanes
                self.g.m.capability(spirv::Capability::GroupNonUniform);
            }
            let tu = self.g.t_u32();
            let var = match self.subgroup_number {
                Some(v) => v,
                None => {
                    let ptr = self.g.t_ptr(StorageClass::Input, tu);
                    let v = self.g.m.global_var(ptr, StorageClass::Input, None);
                    self.g
                        .m
                        .decorate(v, spirv::Decoration::BuiltIn, &[BuiltIn::SubgroupId as u32]);
                    self.extra_iface.push(v);
                    self.subgroup_number = Some(v);
                    v
                }
            };
            let wave = self.g.load(tu, var);
            let shift = self.g.k(if self.f.wave32 { 5 } else { 6 });
            let base = self.g.ibin(IBin::Shl, wave, shift);
            let mut lane = self.subgroup_id();
            if self.half == 1 {
                // paired: console lane `n + 32` of the wave
                let thirty_two = self.g.k(32);
                lane = self.g.ibin(IBin::Add, lane, thirty_two);
            }
            return self.g.ibin(IBin::Add, base, lane);
        }
        let tu = self.g.t_u32();
        if self.stage.is_some() {
            self.load_builtin(BuiltIn::LocalInvocationIndex, tu)
        } else {
            self.local_index()
        }
    }

    pub(super) fn selected_base(&mut self) -> u32 {
        let tu = self.g.t_u32();
        let wave = self.g.load(tu, self.cooperative_wave.unwrap());
        let six = self.g.k(6);
        self.g.ibin(IBin::Shl, wave, six)
    }

    pub(super) fn selected_lane(&mut self) -> u32 {
        let index = self.console_index();
        let base = self.selected_base();
        let mask = self.g.k(!63);
        let wave = self.g.ibin(IBin::And, index, mask);
        self.g.icmp(ICmp::Eq, wave, base)
    }

    pub(super) fn cooperative_any(&mut self, bit: u32) -> R<u32> {
        let [lo, hi] = self.exchange_mask([bit; 2])?;
        let word = self.g.ibin(IBin::Or, lo, hi);
        let zero = self.g.k(0);
        Ok(self.g.icmp(ICmp::Ne, word, zero))
    }

    pub(super) fn cooperative_first(&mut self, x: u32, pred: Option<u32>) -> R<u32> {
        let bit = pred.unwrap_or_else(|| self.g.kb(true));
        let words = self.exchange_mask([bit; 2])?;
        let lane = self.first_mask_bit(words);
        let (absent, zero) = (self.g.k(u32::MAX), self.g.k(0));
        let empty = self.g.icmp(ICmp::Eq, lane, absent);
        let lane = self.g.select(empty, zero, lane);
        self.cooperative_read(x, lane)
    }

    /// Read even an EXEC-disabled source lane. The low six lane-address bits are significant
    /// in wave64 (RDNA2 V_READLANE_B32); the stage gate excludes unlaunched sources.
    pub(super) fn cooperative_read(&mut self, x: u32, lane: u32) -> R<u32> {
        let mask = self.g.k(63);
        let lane = self.g.ibin(IBin::And, lane, mask);
        let base = self.selected_base();
        let target = self.g.ibin(IBin::Add, base, lane);
        let index = self.console_index();
        self.exchange_swizzle(x, index, target, None)
    }

    /// Collect each console wave's sources in converged workgroup flow, or just the
    /// scheduler's selected wave. Retire readers before reusing the bounded array.
    pub(super) fn exchange_group(&mut self, op: WaveOp, scan: Scan, x: u32) -> R<u32> {
        if self.group_lanes()? % 64 != 0 {
            return bad("a reduction or scan needs complete console waves");
        }
        let index = self.console_index();
        let (array, ptr) = self.cooperative_sources(x, index)?;
        let base = if self.s.cooperative {
            self.selected_base()
        } else {
            let mask = self.g.k(!63);
            self.g.ibin(IBin::And, index, mask)
        };
        let count = self.g.k(self.group_lanes()?);
        let mask = self.g.k(63);
        let lane = self.g.ibin(IBin::And, index, mask);
        let identity = match op {
            WaveOp::IAdd | WaveOp::UMax | WaveOp::Or | WaveOp::Xor => 0,
            WaveOp::UMin | WaveOp::And => u32::MAX,
            WaveOp::SMin => i32::MAX as u32,
            WaveOp::SMax => i32::MIN as u32,
            _ => return bad("an unproved floating point cooperative reduction"),
        };
        let identity = self.g.k(identity);
        let mut acc = identity;
        for k in 0..64 {
            let kk = self.g.k(k);
            let target = self.g.ibin(IBin::Add, base, kk);
            let mut valid = self.g.icmp(ICmp::ULt, target, count);
            if scan != Scan::Reduce {
                let before = self.g.icmp(
                    if scan == Scan::Inclusive {
                        ICmp::ULe
                    } else {
                        ICmp::ULt
                    },
                    kk,
                    lane,
                );
                valid = self.g.band(valid, before);
            }
            // Never form an out-of-bounds access, even in a partial final wave.
            let safe = self.g.select(valid, target, index);
            let at = self.g.op(Op::AccessChain, ptr, &[array, safe]);
            let tu = self.g.t_u32();
            let value = self.g.load(tu, at);
            let value = self.g.select(valid, value, identity);
            acc = match op {
                WaveOp::IAdd => self.g.ibin(IBin::Add, acc, value),
                WaveOp::And => self.g.ibin(IBin::And, acc, value),
                WaveOp::Or => self.g.ibin(IBin::Or, acc, value),
                WaveOp::Xor => self.g.ibin(IBin::Xor, acc, value),
                WaveOp::UMin | WaveOp::UMax | WaveOp::SMin | WaveOp::SMax => {
                    let cmp = if matches!(op, WaveOp::UMin | WaveOp::UMax) {
                        ICmp::ULt
                    } else {
                        ICmp::SLt
                    };
                    let less = self.g.icmp(cmp, acc, value);
                    if matches!(op, WaveOp::UMin | WaveOp::SMin) {
                        self.g.select(less, acc, value)
                    } else {
                        self.g.select(less, value, acc)
                    }
                }
                _ => unreachable!(),
            };
        }
        self.exchange_barrier();
        Ok(acc)
    }

    fn cooperative_sources(&mut self, x: u32, index: u32) -> R<(u32, u32)> {
        let tu = self.g.t_u32();
        let array = match self.swizzle_exchange {
            Some(v) => v,
            None => {
                let count = self.g.k(self.group_lanes()?);
                let arr = self.g.m.fresh_array(tu, count);
                let ptr = self.g.t_ptr(StorageClass::Workgroup, arr);
                let v = self.g.m.global_var(ptr, StorageClass::Workgroup, None);
                self.g.m.name(v, "console_lane_sources");
                match self.stage.as_mut() {
                    Some(s) => s.vars.push(v),
                    None => self.extra_iface.push(v),
                }
                self.swizzle_exchange = Some(v);
                v
            }
        };
        let ptr = self.g.t_ptr(StorageClass::Workgroup, tu);
        let at = self.g.op(Op::AccessChain, ptr, &[array, index]);
        self.g.store(at, x);
        self.exchange_barrier();
        Ok((array, ptr))
    }

    pub(super) fn exchange_barrier(&mut self) {
        let (wg, sem) = (self.g.k(2), self.g.k(0x108));
        self.g.op0(Op::ControlBarrier, &[wg, wg, sem]);
    }

    pub(super) fn cooperative_quad(&mut self, x: u32, sel: [u8; 4]) -> R<u32> {
        let index = self.console_index();
        let three = self.g.k(3);
        let position = self.g.ibin(IBin::And, index, three);
        let mut source = self.g.k(u32::from(sel[3]));
        for k in (0..3).rev() {
            let kk = self.g.k(k as u32);
            let is = self.g.icmp(ICmp::Eq, position, kk);
            let picked = self.g.k(u32::from(sel[k]));
            source = self.g.select(is, picked, source);
        }
        let mask = self.g.k(60);
        let quad = self.g.ibin(IBin::And, index, mask);
        let target = self.g.ibin(IBin::Or, quad, source);
        self.cooperative_read(x, target)
    }

    pub(super) fn cooperative_row(&mut self, x: u32, old: u32, amount: u8, zero: bool) -> R<u32> {
        let index = self.console_index();
        let (fifteen, mask, shift) = (self.g.k(15), self.g.k(63), self.g.k(u32::from(amount)));
        let row_lane = self.g.ibin(IBin::And, index, fifteen);
        let valid = self.g.icmp(ICmp::UGe, row_lane, shift);
        let lane = self.g.ibin(IBin::And, index, mask);
        let target = self.g.ibin(IBin::Sub, lane, shift);
        let fallback = self.g.k(0);
        let safe = self.g.select(valid, target, fallback);
        let value = self.cooperative_read(x, safe)?;
        let otherwise = if zero { fallback } else { old };
        Ok(self.g.select(valid, value, otherwise))
    }

    pub(super) fn cooperative_row_shl(
        &mut self,
        x: u32,
        old: u32,
        amount: u8,
        zero: bool,
    ) -> R<u32> {
        let index = self.console_index();
        let (fifteen, mask, shift) = (self.g.k(15), self.g.k(63), self.g.k(u32::from(amount)));
        let row_lane = self.g.ibin(IBin::And, index, fifteen);
        let sum = self.g.ibin(IBin::Add, row_lane, shift);
        let sixteen = self.g.k(16);
        let valid = self.g.icmp(ICmp::ULt, sum, sixteen);
        let lane = self.g.ibin(IBin::And, index, mask);
        let target = self.g.ibin(IBin::Add, lane, shift);
        let fallback = self.g.k(0);
        let safe = self.g.select(valid, target, fallback);
        let value = self.cooperative_read(x, safe)?;
        let otherwise = if zero { fallback } else { old };
        Ok(self.g.select(valid, value, otherwise))
    }

    pub(super) fn cooperative_row_mirror(&mut self, x: u32) -> R<u32> {
        let index = self.console_index();
        let fifteen = self.g.k(15);
        let row_lane = self.g.ibin(IBin::And, index, fifteen);
        let flipped = self.g.ibin(IBin::Sub, fifteen, row_lane);
        let not_row = self.g.k(!15u32);
        let row = self.g.ibin(IBin::And, index, not_row);
        let target = self.g.ibin(IBin::Or, row, flipped);
        self.cooperative_read(x, target)
    }

    /// Every invocation executes the same calls, in console-wave order. Calls reinitialize
    /// register arguments; vector outputs of dormant waves are preserved by selected_lane.
    pub(super) fn cooperative_calls(&mut self, code: u32, tv: u32) -> R<()> {
        let wave_var = self.cooperative_wave.unwrap();
        let (tu, zero, one) = (self.g.t_u32(), self.g.k(0), self.g.k(1));
        self.g.store(wave_var, zero);
        let (head, body, next, end) = (self.g.m.id(), self.g.m.id(), self.g.m.id(), self.g.m.id());
        self.g.branch(head);
        self.g.label(head);
        let wave = self.g.load(tu, wave_var);
        let count = self.g.k(self.group_lanes()?.div_ceil(64));
        let more = self.g.icmp(ICmp::ULt, wave, count);
        self.g.op0(Op::LoopMerge, &[end, next, 0]);
        self.g.term(Op::BranchConditional, &[more, body, end]);
        self.g.label(body);
        self.g.op(Op::FunctionCall, tv, &[code]);
        self.g.branch(next);
        self.g.label(next);
        let wave = self.g.ibin(IBin::Add, wave, one);
        self.g.store(wave_var, wave);
        self.g.branch(head);
        self.g.label(end);
        Ok(())
    }
}
