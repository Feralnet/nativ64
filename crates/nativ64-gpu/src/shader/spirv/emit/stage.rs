//! The real entry points of the vertex, pixel, compute and mesh (`mesh.rs`) stages (chunk 8, `docs/shaders.md`, Inputs
//! and outputs): the entry registers from the root block and the built-ins, the vertex fetch
//! call as `Input` variables, `v_interp` raised to `Input` variables, exports written to
//! `Output` variables, and the pixel discard as a demote.

use crate::fx::HashMap;
use std::collections::BTreeMap;

use spirv::{
    BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, GlslStd450Op as GL, Op,
    StorageClass,
};

use super::mesh::MeshState;
use super::resource::{self, Res};
use super::{bad, Gen, Opd, SpirvError, Tr, R};
use crate::shader::gfx10::{Enc, Operand, Slot};
use crate::shader::io::{Class, HalfInput, PsAttr, PsVgpr, StageIo, VsAttr};
use crate::shader::ir::{Reg, Src, ValDef};
use crate::shader::spirv::alu::{Backend, Ctx, IBin, Unsupported};

/// The root block's user dwords past the first 32 (`user_high`, `backend/vk/rootblock.rs`).
pub(super) const USER_HIGH_DWORDS: u32 = 30;

/// How a pixel input is interpolated: `(flat, no perspective, centroid, sample)`.
type Mode = (bool, bool, bool, bool);

/// One location and its typed export channels.
type ParamExport = (u32, Class, Vec<(u32, u32)>);

mod bary;

/// The variables of the entry point, created on first use.
pub(super) struct Stage<'a> {
    io: &'a StageIo,
    /// Every `Input`, `Output` and push constant variable (the entry point's interface).
    pub(super) vars: Vec<u32>,
    builtins: HashMap<u32, u32>,
    attrs: HashMap<u32, u32>,
    outputs: HashMap<(u32, Class), u32>,
    position: Option<u32>,
    clip: Option<u32>,
    depth: Option<u32>,
    stencil: Option<u32>,
    mask_out: Option<u32>,
    /// The program has a memory write of its own (`writes_memory`).
    writes: bool,
    /// A discard was emitted (`demote`).
    discards: bool,
    /// A feedback mark was emitted (`mark_sampled`).
    pub(super) marked: bool,
    interps: BTreeMap<u32, (Mode, u32)>,
    bary: bary::Analysis,
    bary_inputs: BTreeMap<(bool, bool, bool), u32>,
    per_vertex: BTreeMap<u32, u32>,
    /// Memory and resources (chunk 9).
    pub(super) res: Res,
    /// A mesh program's outputs (chunk 9b).
    pub(super) mesh: MeshState,
}

impl<'a> Stage<'a> {
    pub(super) fn new(io: &'a StageIo, analysis: resource::Analysis) -> Self {
        Self {
            io,
            vars: Vec::new(),
            builtins: HashMap::default(),
            attrs: HashMap::default(),
            outputs: HashMap::default(),
            position: None,
            clip: None,
            depth: None,
            stencil: None,
            mask_out: None,
            writes: false,
            discards: false,
            marked: false,
            interps: BTreeMap::new(),
            bary: bary::Analysis::default(),
            bary_inputs: BTreeMap::new(),
            per_vertex: BTreeMap::new(),
            res: Res::new(analysis),
            mesh: MeshState::default(),
        }
    }

    pub(super) fn io(&self) -> &'a StageIo {
        self.io
    }

    /// Notes an instruction of the program for the early-tests decision (`exec_modes`).
    pub(super) fn note(&mut self, i: &crate::shader::gfx10::Instr) {
        self.writes |= writes_memory(i);
    }

    pub(super) fn interface(&self) -> Vec<u32> {
        self.vars.clone()
    }

    pub(super) fn model(&self) -> ExecutionModel {
        match self.io {
            StageIo::Vertex(_) => ExecutionModel::Vertex,
            StageIo::Pixel(_) => ExecutionModel::Fragment,
            StageIo::Compute(_) => ExecutionModel::GLCompute,
            StageIo::Mesh(_) => ExecutionModel::MeshEXT,
        }
    }

    pub(super) fn exec_modes(&self, m: &mut super::Module, main: u32, rank: bool, paired: bool) {
        if let StageIo::Mesh(mesh) = self.io {
            super::mesh::exec_modes(mesh, m, main);
        }
        if let StageIo::Compute(c) = self.io {
            // A rank stage needs full subgroups, which Vulkan grants only when X divides by
            // the subgroup size. Its thread ids come from the console index, so a flat
            // group of the same invocation count is equivalent.
            // paired: one host invocation per two console lanes
            let size = if rank {
                let lanes: u32 = c.group.iter().product();
                [lanes / if paired { 2 } else { 1 }, 1, 1]
            } else {
                c.group
            };
            m.exec_mode(main, ExecutionMode::LocalSize, &size);
            if self.res.compute_derivatives {
                m.exec_mode(main, ExecutionMode::DerivativeGroupLinearKHR, &[]);
            }
        }
        if matches!(self.io, StageIo::Pixel(_)) {
            m.exec_mode(main, ExecutionMode::OriginUpperLeft, &[]);
            if self.depth.is_some() {
                m.exec_mode(main, ExecutionMode::DepthReplacing, &[]);
            }
            if self.stencil.is_some() {
                m.exec_mode(main, ExecutionMode::StencilRefReplacingEXT, &[]);
            }
            // The feedback marks are memory writes: without this mode the driver runs the
            // depth and stencil tests after the shader (late Z), which costs the G-buffer
            // passes their early rejection. With early tests the result is unchanged when
            // the program has no other side effect and keeps every fragment (no discard, no
            // depth, stencil or coverage output): the marks then come only from fragments
            // that pass. Any doubt leaves the tests late.
            if self.marked
                && !self.writes
                && !self.discards
                && self.depth.is_none()
                && self.stencil.is_none()
                && self.mask_out.is_none()
            {
                m.exec_mode(main, ExecutionMode::EarlyFragmentTests, &[]);
            }
        }
    }
}

/// Whether the instruction may write memory other than LDS and scratch. Everything that is
/// not a known read counts, so that a new encoding errs on the side of no early tests.
fn writes_memory(i: &crate::shader::gfx10::Instr) -> bool {
    let name = i.name();
    match i.enc {
        Enc::Mubuf | Enc::Mtbuf => !name.contains("_load"),
        Enc::Flat => {
            !(name.starts_with("scratch_")
                || name.starts_with("flat_load")
                || name.starts_with("global_load"))
        }
        Enc::Mimg => ![
            "image_load",
            "image_sample",
            "image_gather4",
            "image_get_",
            "image_bvh",
        ]
        .iter()
        .any(|p| name.starts_with(p)),
        _ => false,
    }
}

fn unsupported<T>(op: &str) -> R<T> {
    Err(SpirvError::Unsupported(Unsupported {
        chunk: 8,
        op: op.to_string(),
    }))
}

/// The attribute and channel a VINTRP / VOP3 interpolation names.
fn attr_of(i: &crate::shader::gfx10::Instr) -> Option<(u8, u8)> {
    if i.enc == Enc::Vintrp {
        return Some((i.intrp.attr, i.intrp.chan));
    }
    let k = i.info.slots.iter().position(|s| matches!(s, Slot::Attr))?;
    match i.operands.get(k)? {
        Operand::Imm(v) => Some((*v as u8 & 0x3f, (*v >> 6) as u8 & 3)),
        _ => None,
    }
}

/// The VGPR holding the barycentric coordinate of an interpolation.
fn bary_of(i: &crate::shader::gfx10::Instr) -> Option<u16> {
    if i.enc == Enc::Vintrp {
        return Some(u16::from(i.intrp.vsrc));
    }
    let k = i
        .info
        .slots
        .iter()
        .position(|s| matches!(s, Slot::Src1(_)))?;
    match i.operands.get(k)? {
        Operand::Reg { code, .. } if *code >= 256 => Some(code - 256),
        _ => None,
    }
}

impl<'a> Tr<'a> {
    pub(super) fn st(&mut self) -> &mut Stage<'a> {
        self.stage.as_mut().expect("a stage entry")
    }

    pub(super) fn io(&self) -> &'a StageIo {
        self.stage.as_ref().expect("a stage entry").io
    }

    pub(super) fn t_i32(&mut self) -> u32 {
        self.g.m.global(Op::TypeInt, None, &[32, 1])
    }

    pub(super) fn scalar(&mut self, c: Class) -> u32 {
        match c {
            Class::Float => self.g.t_f32(),
            Class::Uint => self.g.t_u32(),
            Class::Sint => self.t_i32(),
        }
    }

    pub(super) fn vec4(&mut self, c: Class) -> u32 {
        let t = self.scalar(c);
        self.g.m.global(Op::TypeVector, None, &[t, 4])
    }

    /// Where the link carries channel `chan` of the interpolated `loc`: `Some((location,
    /// component))` of its own scalar when the link packed the location, `None` for a vec4 at
    /// the location itself; an error for a channel the link left out.
    pub(super) fn packed_slot(&mut self, loc: u32, chan: u8) -> R<Option<(u32, u8)>> {
        let StageIo::Pixel(p) = self.io() else {
            return Ok(None);
        };
        match p.packs.get(&loc) {
            None => Ok(None),
            Some(packed) => match packed.get(usize::from(chan)).copied().flatten() {
                Some(slot) => Ok(Some(slot)),
                None => unsupported("a pixel input channel its link left out"),
            },
        }
    }

    pub(super) fn global(&mut self, class: StorageClass, ty: u32) -> u32 {
        let p = self.g.t_ptr(class, ty);
        let v = self.g.m.global_var(p, class, None);
        self.st().vars.push(v);
        v
    }

    pub(super) fn bits_of(&mut self, o: Opd<Gen>) -> u32 {
        match o {
            Opd::V(v) => v,
            Opd::B(b) => {
                let (one, zero) = (self.g.k(1), self.g.k(0));
                self.g.select(b, one, zero)
            }
        }
    }

    /// The bits of a `class` value, as the register's `u32`.
    fn as_reg_bits(&mut self, c: Class, v: u32) -> u32 {
        match c {
            Class::Uint => v,
            _ => self.g.as_bits(v),
        }
    }

    /// A colour channel for an unsigned HDR target (`io::hdr_max`): held to [0, `max`] as the
    /// console's target holds it, so the host's half float never stores an infinity; a NaN is
    /// written as it is (held at a bound it would bias the title's exposure average).
    fn hdr_clamp(&mut self, bits: u32, max: f32) -> u32 {
        let tf = self.g.t_f32();
        let tb = self.g.t_bool();
        let x = self.g.as_f32(bits);
        let (lo, hi) = (self.g.fconst(0.0), self.g.fconst(max));
        let held = self.g.ext(tf, GL::FClamp, &[x, lo, hi]);
        let nan = self.g.op(Op::IsNan, tb, &[x]);
        self.g.op(Op::Select, tf, &[nan, x, held])
    }

    /// A register's bits as a `class` value.
    fn typed_from_bits(&mut self, c: Class, bits: u32) -> u32 {
        match c {
            Class::Uint => bits,
            Class::Float => self.g.as_f32(bits),
            Class::Sint => {
                let t = self.t_i32();
                self.g.op(Op::Bitcast, t, &[bits])
            }
        }
    }

    fn builtin_in(&mut self, b: BuiltIn, ty: u32) -> u32 {
        if let Some(&v) = self.st().builtins.get(&(b as u32)) {
            return v;
        }
        let v = self.global(StorageClass::Input, ty);
        self.g.m.decorate(v, Decoration::BuiltIn, &[b as u32]);
        if b == BuiltIn::SampleId {
            self.g.m.decorate(v, Decoration::Flat, &[]);
        }
        self.st().builtins.insert(b as u32, v);
        v
    }

    pub(super) fn load_builtin(&mut self, b: BuiltIn, ty: u32) -> u32 {
        let v = self.builtin_in(b, ty);
        self.g.load(ty, v)
    }

    /// The value of an entry register, as a `Src` the program reads.
    /// The console index modulo the wave size: local index normally, logical subgroup-order
    /// index for full-subgroup32 rank stages. Vertex/pixel invocations have no index: `None`.
    pub(super) fn lane_index(&mut self, wave32: bool) -> R<Option<u32>> {
        let tu = self.g.t_u32();
        match self.stage.as_ref().map(|s| s.io) {
            None => match self.wave_lanes {
                None => Ok(Some(self.g.k(0))),
                Some(_) => {
                    let i = self.console_index();
                    let mask = self.g.k(if wave32 { 31 } else { 63 });
                    Ok(Some(self.g.op(Op::BitwiseAnd, tu, &[i, mask])))
                }
            },
            Some(StageIo::Compute(_) | StageIo::Mesh(_)) => {
                let i = self.console_index();
                let mask = self.g.k(if wave32 { 31 } else { 63 });
                Ok(Some(self.g.op(Op::BitwiseAnd, tu, &[i, mask])))
            }
            Some(_) => Ok(None),
        }
    }

    /// A pixel's place in its 2x2 quad, `(x & 1) | (y & 1) << 1`: the low two bits of its console
    /// lane (`quad_lane_suffices`). From `FragCoord`, which helper invocations have too.
    pub(super) fn pixel_quad_lane(&mut self) -> u32 {
        let (tu, tf) = (self.g.t_u32(), self.g.t_f32());
        let v4 = self.vec4(Class::Float);
        let pos = self.load_builtin(BuiltIn::FragCoord, v4);
        let one = self.g.k(1);
        let [x, y] = [0, 1].map(|c| {
            let f = self.g.op(Op::CompositeExtract, tf, &[pos, c]);
            let n = self.g.op(Op::ConvertFToU, tu, &[f]);
            self.g.op(Op::BitwiseAnd, tu, &[n, one])
        });
        let y = self.g.op(Op::ShiftLeftLogical, tu, &[y, one]);
        self.g.op(Op::BitwiseOr, tu, &[x, y])
    }

    /// `LocalInvocationIndex` of a wave probe, which has no stage to hold it.
    pub(super) fn local_index(&mut self) -> u32 {
        let tu = self.g.t_u32();
        let var = match self.local_id {
            Some(v) => v,
            None => {
                let p = self.g.t_ptr(StorageClass::Input, tu);
                let v = self.g.m.global_var(p, StorageClass::Input, None);
                self.g.m.decorate(
                    v,
                    Decoration::BuiltIn,
                    &[BuiltIn::LocalInvocationIndex as u32],
                );
                self.extra_iface.push(v);
                self.local_id = Some(v);
                v
            }
        };
        self.g.load(tu, var)
    }

    /// `SubgroupLocalInvocationId`: the host lane, whose low two bits are the lane of the quad.
    pub(super) fn subgroup_id(&mut self) -> u32 {
        let tu = self.g.t_u32();
        let var = match self.sg_id {
            Some(v) => v,
            None => {
                let p = self.g.t_ptr(StorageClass::Input, tu);
                let v = self.g.m.global_var(p, StorageClass::Input, None);
                self.g.m.decorate(
                    v,
                    Decoration::BuiltIn,
                    &[BuiltIn::SubgroupLocalInvocationId as u32],
                );
                if matches!(self.stage.as_ref().map(|s| s.io), Some(StageIo::Pixel(_))) {
                    self.g.m.decorate(v, Decoration::Flat, &[]);
                }
                self.extra_iface.push(v);
                self.sg_id = Some(v);
                v
            }
        };
        self.g.load(tu, var)
    }

    /// Lane `k` of every quad reads the value of lane `sel[k]` of its quad.
    pub(super) fn quad_perm(&mut self, a: u32, sel: [u8; 4]) -> u32 {
        if sel.iter().all(|&s| s == sel[0]) {
            return self.g.quad_broadcast(a, u32::from(sel[0]));
        }
        for (dir, swap) in [[1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
            .iter()
            .enumerate()
        {
            if sel == *swap {
                return self.g.quad_swap(a, dir as u32);
            }
        }
        let tu = self.g.t_u32();
        let tb = self.g.t_bool();
        let id = self.subgroup_id();
        let three = self.g.k(3);
        let q = self.g.op(Op::BitwiseAnd, tu, &[id, three]);
        let mut cache: HashMap<u8, u32> = HashMap::default();
        let mut pick = |t: &mut Self, j: u8| -> u32 {
            *cache
                .entry(j)
                .or_insert_with(|| t.g.quad_broadcast(a, u32::from(j)))
        };
        let mut r = pick(self, sel[3]);
        for k in (0..3).rev() {
            let b = pick(self, sel[k]);
            let kk = self.g.k(k as u32);
            let is = self.g.op(Op::IEqual, tb, &[q, kk]);
            r = self.g.select(is, b, r);
        }
        r
    }

    /// AMD RDNA2 ISA §12.13.1: all three non-quad modes retain the group of 32.
    /// Run the shuffle in converged flow, zero disabled sources, and preserve disabled
    /// destinations through the normal instruction guard. Never shuffle an absent lane.
    pub(super) fn ds_swizzle(
        &mut self,
        x: u32,
        offset: u16,
        active: Option<u32>,
        exchange: bool,
    ) -> R<u32> {
        let id = if exchange {
            self.console_index()
        } else {
            self.subgroup_id()
        };
        let mask31 = self.g.k(31);
        let lane = self.g.ibin(IBin::And, id, mask31);
        let off = u32::from(offset);
        let source = if off >= 0xe000 {
            let reverse = self.g.iun(super::IUn::BitRev, lane);
            let shift = self.g.k(27 + (off & 31).count_ones());
            // A shift by 32 is undefined in SPIR-V. The all-bits mask is the identity.
            if off & 31 == 31 {
                lane
            } else {
                let reverse = self.g.ibin(IBin::Shr, reverse, shift);
                let mask = self.g.k(off & 31);
                let keep = self.g.ibin(IBin::And, lane, mask);
                self.g.ibin(IBin::Or, reverse, keep)
            }
        } else if off >= 0xc000 {
            let amount = (off >> 5) & 31;
            let amount = if off & 0x400 != 0 {
                32 - amount
            } else {
                amount
            };
            let amount = self.g.k(amount);
            let rotated = self.g.ibin(IBin::Add, lane, amount);
            let keep_mask = self.g.k(off & 31);
            let move_mask = self.g.k(31 & !off);
            let keep = self.g.ibin(IBin::And, lane, keep_mask);
            let moved = self.g.ibin(IBin::And, rotated, move_mask);
            self.g.ibin(IBin::Or, keep, moved)
        } else if off & 0x8000 != 0 {
            let three = self.g.k(3);
            let one = self.g.k(1);
            let quad_lane = self.g.ibin(IBin::And, lane, three);
            let shift = self.g.ibin(IBin::Shl, quad_lane, one);
            let packed = self.g.k(off & 255);
            let selection = self.g.ibin(IBin::Shr, packed, shift);
            let selection = self.g.ibin(IBin::And, selection, three);
            let upper = self.g.k(28);
            let quad = self.g.ibin(IBin::And, lane, upper);
            self.g.ibin(IBin::Or, quad, selection)
        } else {
            let and = self.g.k(off & 31);
            let or = self.g.k((off >> 5) & 31);
            let xor = self.g.k((off >> 10) & 31);
            let v = self.g.ibin(IBin::And, lane, and);
            let v = self.g.ibin(IBin::Or, v, or);
            self.g.ibin(IBin::Xor, v, xor)
        };
        let upper_mask = self.g.k(!31);
        let group = self.g.ibin(IBin::And, id, upper_mask);
        let target = self.g.ibin(IBin::Or, group, source);
        if exchange {
            return self.exchange_swizzle(x, id, target, active);
        }
        let running = self.g.kb(true);
        let present = self.g.ballot(running);
        let tb = self.g.t_bool();
        let scope = self.g.k(3);
        let valid = self.g.op(
            Op::GroupNonUniformBallotBitExtract,
            tb,
            &[scope, present, target],
        );
        let safe = self.g.select(valid, target, id);
        let zero = self.g.k(0);
        let x = match active {
            Some(pred) => self.g.select(pred, x, zero),
            None => x,
        };
        let result = self.g.shuffle(x, safe);
        Ok(self.g.select(valid, result, zero))
    }

    /// One dword per local invocation, bounded by the workgroup size and reused only
    /// after every reader retires. No subgroup lane ordering is assumed.
    pub(super) fn exchange_swizzle(
        &mut self,
        x: u32,
        index: u32,
        target: u32,
        active: Option<u32>,
    ) -> R<u32> {
        let lanes = match self.stage.as_ref().map(|s| s.io) {
            Some(StageIo::Compute(c)) => c.group.iter().product(),
            Some(StageIo::Mesh(m)) => m.group_lanes,
            Some(_) => return bad("a DS console-lane exchange outside compute or mesh"),
            None => self.wave_lanes.ok_or_else(|| {
                SpirvError::Malformed("a DS console-lane exchange in a probe of one lane".into())
            })?,
        };
        let tu = self.g.t_u32();
        let size = self.g.k(lanes);
        let array = match self.swizzle_exchange {
            Some(v) => v,
            None => {
                let arr = self.g.m.fresh_array(tu, size);
                let ptr = self.g.t_ptr(StorageClass::Workgroup, arr);
                let v = self.g.m.global_var(ptr, StorageClass::Workgroup, None);
                self.g.m.name(v, "ds_swizzle_sources");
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
        let zero = self.g.k(0);
        let x = match active {
            Some(pred) => self.g.select(pred, x, zero),
            None => x,
        };
        self.g.store(at, x);
        let (wg, sem) = (self.g.k(2), self.g.k(0x108));
        self.g.op0(Op::ControlBarrier, &[wg, wg, sem]);
        let present = self.g.icmp(super::ICmp::ULt, target, size);
        let safe = self.g.select(present, target, index);
        let source = self.g.op(Op::AccessChain, ptr, &[array, safe]);
        let value = self.g.load(tu, source);
        let value = self.g.select(present, value, zero);
        self.g.op0(Op::ControlBarrier, &[wg, wg, sem]);
        Ok(value)
    }

    fn row_stage_check(&self) -> R<()> {
        if let Some(stage) = &self.stage {
            let group = match stage.io {
                StageIo::Compute(c) => c.group.iter().product::<u32>(),
                StageIo::Mesh(m) => m.group_lanes,
                _ => return unsupported("a DPP row shift outside compute or mesh"),
            };
            if group % 16 != 0 {
                return unsupported("a DPP row shift in a workgroup not divisible by 16");
            }
        }
        Ok(())
    }

    /// DPP16 row_shr reads lane r-N of each row; choose an active in-range shuffle
    /// index even at the boundary, then apply BOUND_CTRL to that destination.
    pub(super) fn row_shift(&mut self, x: u32, old: u32, amount: u8, zero: bool) -> R<u32> {
        self.row_stage_check()?;
        let id = self.subgroup_id();
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let mask = self.g.k(15);
        let lane = self.g.op(Op::BitwiseAnd, tu, &[id, mask]);
        let n = self.g.k(u32::from(amount));
        let inside = self.g.op(Op::UGreaterThanEqual, tb, &[lane, n]);
        let source = self.g.op(Op::ISub, tu, &[id, n]);
        let safe = self.g.select(inside, source, id);
        let shifted = self.g.shuffle(x, safe);
        let outside = if zero { self.g.k(0) } else { old };
        Ok(self.g.select(inside, shifted, outside))
    }

    /// DPP16 row_shl reads lane r+N of each row; out of the row the destination keeps
    /// the old value (0 with BOUND_CTRL).
    pub(super) fn row_shl(&mut self, x: u32, old: u32, amount: u8, zero: bool) -> R<u32> {
        self.row_stage_check()?;
        let id = self.subgroup_id();
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let mask = self.g.k(15);
        let lane = self.g.op(Op::BitwiseAnd, tu, &[id, mask]);
        let n = self.g.k(u32::from(amount));
        let sum = self.g.op(Op::IAdd, tu, &[lane, n]);
        let sixteen = self.g.k(16);
        let inside = self.g.op(Op::ULessThan, tb, &[sum, sixteen]);
        let source = self.g.op(Op::IAdd, tu, &[id, n]);
        let safe = self.g.select(inside, source, id);
        let shifted = self.g.shuffle(x, safe);
        let outside = if zero { self.g.k(0) } else { old };
        Ok(self.g.select(inside, shifted, outside))
    }

    /// DPP16 row_mirror reads lane 15-(r&15) of the lane's own row of 16.
    pub(super) fn row_mirror(&mut self, x: u32) -> u32 {
        let id = self.subgroup_id();
        let tu = self.g.t_u32();
        let mask = self.g.k(15);
        let not_row = self.g.k(!15u32);
        let lane = self.g.op(Op::BitwiseAnd, tu, &[id, mask]);
        let flipped = self.g.op(Op::ISub, tu, &[mask, lane]);
        let row = self.g.op(Op::BitwiseAnd, tu, &[id, not_row]);
        let source = self.g.op(Op::BitwiseOr, tu, &[row, flipped]);
        self.g.shuffle(x, source)
    }

    pub(super) fn begin_stage(&mut self) -> R<()> {
        let io = self.io();
        let tu = self.g.t_u32();
        self.analyze_interpolation()?;
        if let StageIo::Mesh(m) = io {
            self.check_mesh(m)?;
        }
        // the root block's address is read once, in the entry block, where it dominates
        // every use
        let root = self.root_pointer();
        self.st().res.root = Some(root);
        if self.g.branched_loads != usize::MAX {
            let t64 = self.t64();
            let addr = self.g.op(Op::ConvertPtrToU, t64, &[root]);
            self.st().res.root_addr = Some(addr);
        }
        let args = self.f.args.clone();
        for (reg, val) in args {
            let v = match reg {
                Reg::ExecLo | Reg::ExecHi => Opd::B(self.g.kb(true)),
                Reg::VccLo | Reg::VccHi | Reg::M0 | Reg::Scc | Reg::T(_) => Opd::V(self.g.k(0)),
                Reg::S(n) if io.user().contains(&n) => {
                    let k = io.root_index(n);
                    if k >= 32 {
                        return unsupported(&format!("user data s{n}"));
                    }
                    Opd::V(self.user_dword(root, u32::from(k)))
                }
                Reg::S(n) if matches!(io, StageIo::Compute(_)) => {
                    let StageIo::Compute(c) = io else {
                        unreachable!()
                    };
                    let Some(&(_, axis)) = c.group_ids.iter().find(|(s, _)| *s == n) else {
                        return unsupported(&format!("entry {reg}"));
                    };
                    let v3 = self.g.m.global(Op::TypeVector, None, &[tu, 3]);
                    let id = self.load_builtin(BuiltIn::WorkgroupId, v3);
                    Opd::V(self.g.op(Op::CompositeExtract, tu, &[id, u32::from(axis)]))
                }
                Reg::S(3) if matches!(io, StageIo::Mesh(_)) => Opd::V(self.mesh_wave_info()),
                Reg::S(n) => {
                    // below the user SGPRs: the VS fetch routine's address (s4, s5); above:
                    // the PS primitive mask and ordered-section id, only read for m0
                    let ok = match io {
                        StageIo::Vertex(_) => n == 4 || n == 5,
                        StageIo::Pixel(p) => n >= p.user.end && n < p.user.end + 2,
                        StageIo::Compute(_) | StageIo::Mesh(_) => false,
                    };
                    if !ok {
                        return unsupported(&format!("entry {reg}"));
                    }
                    Opd::V(self.g.k(0))
                }
                Reg::V(n) => Opd::V(self.entry_vgpr(n)?),
                Reg::Null => return bad("a null entry register"),
            };
            if self
                .vars_high
                .contains_key(&(reg, self.s.masks.is_mask(val)))
            {
                // paired: the entry value of console lane `n + 32`
                self.write(reg, val, v)?;
                self.half = 1;
                let high = match reg {
                    Reg::V(n) => Opd::V(self.entry_vgpr(n)?),
                    _ => v,
                };
                self.write(reg, val, high)?;
                self.half = 0;
            } else {
                self.write(reg, val, v)?;
            }
        }
        Ok(())
    }

    /// A pointer to the root block, from the push constant that holds its address.
    pub(super) fn root_pointer(&mut self) -> u32 {
        self.g.m.capability(Capability::Int64);
        let t64 = self.g.m.global(Op::TypeInt, None, &[64, 0]);
        let (var, root) = match self.st().res.root_var {
            Some(known) => known,
            None => {
                let made = self.root_variable(t64);
                self.st().res.root_var = Some(made);
                made
            }
        };
        let pp = self.g.t_ptr(StorageClass::PushConstant, t64);
        let zero = self.g.k(0);
        let a = self.g.op(Op::AccessChain, pp, &[var, zero]);
        let addr = self.g.load(t64, a);
        let pr = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, root);
        self.g.op(Op::ConvertUToPtr, pr, &[addr])
    }

    /// The push constant variable that holds the root block's address, and the root block type.
    fn root_variable(&mut self, t64: u32) -> (u32, u32) {
        let pc = self.g.m.global(Op::TypeStruct, None, &[t64]);
        self.g.m.decorate(pc, Decoration::Block, &[]);
        self.g.m.member_decorate(pc, 0, Decoration::Offset, &[0]);
        let var = self.global(StorageClass::PushConstant, pc);
        let tu = self.g.t_u32();
        let n = self.g.k(32);
        let arr = self.g.m.global(Op::TypeArray, None, &[tu, n]);
        self.g.m.decorate(arr, Decoration::ArrayStride, &[4]);
        let arr64 = self.g.m.global(Op::TypeArray, None, &[t64, n]);
        self.g.m.decorate(arr64, Decoration::ArrayStride, &[8]);
        // user_data[32], table_base[32], view_table, table_reach[32], user_high[30]
        // (`backend/vk/rootblock.rs`)
        let n_high = self.g.k(USER_HIGH_DWORDS);
        let arr_high = self.g.m.global(Op::TypeArray, None, &[tu, n_high]);
        self.g.m.decorate(arr_high, Decoration::ArrayStride, &[4]);
        let root = self
            .g
            .m
            .global(Op::TypeStruct, None, &[arr, arr64, t64, arr, arr_high]);
        self.g.m.decorate(root, Decoration::Block, &[]);
        self.g.m.member_decorate(root, 0, Decoration::Offset, &[0]);
        self.g
            .m
            .member_decorate(root, 1, Decoration::Offset, &[128]);
        self.g
            .m
            .member_decorate(root, 2, Decoration::Offset, &[384]);
        self.g
            .m
            .member_decorate(root, 3, Decoration::Offset, &[392]);
        self.g
            .m
            .member_decorate(root, 4, Decoration::Offset, &[520]);
        self.g.m.name(root, "RootBlock");
        (var, root)
    }

    /// `user_data[n]` of the root block.
    pub(super) fn user_dword(&mut self, root: u32, n: u32) -> u32 {
        let tu = self.g.t_u32();
        let p = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, tu);
        let (member, k) = if n < 32 {
            (self.g.k(0), self.g.k(n))
        } else {
            (self.g.k(4), self.g.k(n - 32))
        };
        let a = self.g.op(Op::AccessChain, p, &[root, member, k]);
        // MemoryAccess Aligned, 4
        self.g.op(Op::Load, tu, &[a, 2, 4])
    }

    fn entry_vgpr(&mut self, n: u16) -> R<u32> {
        let tu = self.g.t_u32();
        match self.io() {
            StageIo::Vertex(_) => {
                self.g.m.capability(Capability::DrawParameters);
                let (id, base) = match n {
                    0 => (BuiltIn::VertexIndex, BuiltIn::BaseVertex),
                    3 => (BuiltIn::InstanceIndex, BuiltIn::BaseInstance),
                    // the primitive id is not a vertex-stage value
                    2 => return Ok(self.g.k(0)),
                    _ => return unsupported(&format!("entry v{n}")),
                };
                let (a, b) = (self.load_builtin(id, tu), self.load_builtin(base, tu));
                Ok(self.g.op(Op::ISub, tu, &[a, b]))
            }
            StageIo::Compute(c) => {
                if n >= c.thread_ids {
                    return unsupported(&format!("entry v{n}"));
                }
                if self.s.masks.needs_console_wave() || self.s.paired {
                    let mut index = self.console_index();
                    for axis in 0..n {
                        let size = self.g.k(c.group[axis as usize]);
                        index = self.g.op(Op::UDiv, tu, &[index, size]);
                    }
                    let size = self.g.k(c.group[n as usize]);
                    return Ok(self.g.op(Op::UMod, tu, &[index, size]));
                }
                let v3 = self.g.m.global(Op::TypeVector, None, &[tu, 3]);
                let id = self.load_builtin(BuiltIn::LocalInvocationId, v3);
                Ok(self.g.op(Op::CompositeExtract, tu, &[id, u32::from(n)]))
            }
            StageIo::Mesh(m) => {
                if n != 5 {
                    return unsupported(&format!("entry v{n}"));
                }
                Ok(self.mesh_first_vertex(m))
            }
            StageIo::Pixel(p) => match p.vgprs.get(&n).copied() {
                Some(PsVgpr::Bary {
                    linear,
                    centroid,
                    sample,
                    pair,
                }) => self.entry_bary(n, linear, centroid, sample, pair),
                Some(PsVgpr::Pos(c)) => {
                    let tf = self.g.t_f32();
                    let v4 = self.vec4(Class::Float);
                    let pos = self.load_builtin(BuiltIn::FragCoord, v4);
                    let x = self.g.op(Op::CompositeExtract, tf, &[pos, u32::from(c)]);
                    Ok(self.g.as_bits(x))
                }
                Some(PsVgpr::FrontFace) => {
                    // nonzero when front facing
                    let tb = self.g.t_bool();
                    let ff = self.load_builtin(BuiltIn::FrontFacing, tb);
                    let (all, zero) = (self.g.k(u32::MAX), self.g.k(0));
                    Ok(self.g.select(ff, all, zero))
                }
                Some(PsVgpr::Ancillary) => {
                    // the sample id sits in bits 8-11
                    self.g.m.capability(Capability::SampleRateShading);
                    let id = self.load_builtin(BuiltIn::SampleId, tu);
                    let eight = self.g.k(8);
                    Ok(self.g.op(Op::ShiftLeftLogical, tu, &[id, eight]))
                }
                Some(PsVgpr::Coverage) => {
                    let one = self.g.k(1);
                    let arr = self.g.m.global(Op::TypeArray, None, &[tu, one]);
                    let ptr = self.builtin_in(BuiltIn::SampleMask, arr);
                    let pu = self.g.t_ptr(StorageClass::Input, tu);
                    let zero = self.g.k(0);
                    let a = self.g.op(Op::AccessChain, pu, &[ptr, zero]);
                    Ok(self.g.load(tu, a))
                }
                Some(PsVgpr::Other(what)) => unsupported(&format!("entry v{n} ({what})")),
                None => unsupported(&format!("entry v{n}")),
            },
        }
    }

    /// The VGPR whose entry value `v` is: the entry value itself, or a phi that only merges it.
    fn entry_root(&self, v: crate::shader::ir::Val) -> Option<u16> {
        let mut seen = vec![v];
        let mut at = 0;
        let mut root = None;
        while at < seen.len() {
            let info = &self.f.vals[seen[at].0 as usize];
            at += 1;
            let Reg::V(n) = info.reg else {
                return None;
            };
            match info.def {
                ValDef::Arg => {
                    if root.is_some_and(|r| r != n) {
                        return None;
                    }
                    root = Some(n);
                }
                ValDef::Phi { block, index } => {
                    for (_, s) in &self.f.blocks[block].phis[index].args {
                        match s {
                            Src::Val(u) if !seen.contains(u) => seen.push(*u),
                            Src::Val(_) => {}
                            _ => return None,
                        }
                    }
                }
                ValDef::Inst { .. } => return None,
            }
        }
        root
    }

    /// The branch of a pixel discard no longer leaves: the lane is demoted and runs on.
    pub(super) fn demote_cond(&mut self, b: usize) -> Option<u32> {
        self.stage.as_ref()?;
        let d = self.s.demotes.iter().find(|d| d.branch == b)?;
        let crate::shader::ir::Term::Branch { taken, .. } = self.f.blocks[b].term else {
            return None;
        };
        Some(self.g.kb(d.exit != taken))
    }

    /// The instructions this stage translates itself: `None` leaves them to the ALU table.
    pub(super) fn stage_exec(
        &mut self,
        c: &Ctx<Gen>,
        b: usize,
        k: usize,
    ) -> R<Option<Vec<Opd<Gen>>>> {
        if self.stage.is_none() {
            return Ok(None);
        }
        if self.s.demotes.iter().any(|d| d.block == b && d.inst == k) {
            self.demote(c)?;
        }
        let i = &c.inst.instr;
        let name = i.name();
        if name == "s_barrier" {
            return self.barrier().map(|()| Some(Vec::new()));
        }
        if name.starts_with("s_sendmsg") && matches!(self.io(), StageIo::Mesh(_)) {
            return self.mesh_message(c).map(|()| Some(Vec::new()));
        }
        if name == "s_swappc_b64" {
            return self.fetch(c).map(Some);
        }
        if i.enc == Enc::Exp {
            self.export(c)?;
            return Ok(Some(Vec::new()));
        }
        if name.starts_with("v_interp") {
            return self.interp(c).map(|v| Some(vec![v]));
        }
        self.resource_exec(c, b, k)
    }

    /// `s_andn2 live, live, exec`: the lanes in EXEC are killed. They become helper lanes.
    fn demote(&mut self, c: &Ctx<Gen>) -> R<()> {
        let Some(&e) = c.srcs.get(1).and_then(|s| s.first()) else {
            return bad("a discard without its EXEC operand");
        };
        let tb = self.g.t_bool();
        let kill = match e {
            Opd::B(b) => b,
            Opd::V(v) => {
                let z = self.g.k(0);
                self.g.op(Op::INotEqual, tb, &[v, z])
            }
        };
        self.st().discards = true;
        self.g.m.capability(Capability::DemoteToHelperInvocation);
        self.g.m.extension("SPV_EXT_demote_to_helper_invocation");
        self.guarded(Some(kill), |t| {
            t.g.op0(Op::DemoteToHelperInvocation, &[]);
            Ok(())
        })
    }

    /// Runs `body` in the invocations where `cond` holds (all of them for `None`).
    pub(super) fn guarded(
        &mut self,
        cond: Option<u32>,
        body: impl FnOnce(&mut Self) -> R<()>,
    ) -> R<()> {
        let Some(c) = cond else {
            return body(self);
        };
        let (then, merge) = (self.g.m.id(), self.g.m.id());
        self.g.op0(Op::SelectionMerge, &[merge, 0]);
        self.g.term(Op::BranchConditional, &[c, then, merge]);
        self.g.label(then);
        body(self)?;
        self.g.branch(merge);
        self.g.label(merge);
        Ok(())
    }

    // -----------------------------------------------------------------------------------
    // Vertex input

    fn attr_var(&mut self, a: &VsAttr) -> u32 {
        if let Some(&v) = self.st().attrs.get(&a.location) {
            return v;
        }
        let ty = self.vec4(a.class);
        let v = self.global(StorageClass::Input, ty);
        self.g.m.decorate(v, Decoration::Location, &[a.location]);
        self.st().attrs.insert(a.location, v);
        v
    }

    /// The fetch call: the attribute VGPRs come from the vertex inputs, the return address
    /// registers are written with 0.
    fn fetch(&mut self, c: &Ctx<Gen>) -> R<Vec<Opd<Gen>>> {
        let StageIo::Vertex(vs) = self.io() else {
            return unsupported("s_swappc_b64");
        };
        let mut out = Vec::new();
        for (reg, _) in &c.inst.dsts {
            let Reg::V(n) = *reg else {
                out.push(Opd::V(self.g.k(0)));
                continue;
            };
            let hit = vs.attrs.iter().find_map(|a| {
                (0..4u16)
                    .find(|ch| a.mask >> ch & 1 != 0 && a.first_vgpr + ch == n)
                    .map(|ch| (a, ch))
            });
            let Some((a, ch)) = hit else {
                return bad("a fetched VGPR no vertex input names");
            };
            let var = self.attr_var(a);
            let v4 = self.vec4(a.class);
            let all = self.g.load(v4, var);
            let t = self.scalar(a.class);
            let x = self.g.op(Op::CompositeExtract, t, &[all, u32::from(ch)]);
            let bits = self.as_reg_bits(a.class, x);
            out.push(Opd::V(bits));
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------------------
    // Pixel input

    /// The value of channel `chan` of a pixel input read in `mode`.
    fn attr_value(
        &mut self,
        a: &PsAttr,
        mode: Mode,
        chan: u8,
        high: bool,
        offset: Option<[u32; 2]>,
    ) -> R<u32> {
        let Some(loc) = a.location else {
            // no vertex output feeds it: the stage data's default (0,0,0,0 / 0,0,0,1 /
            // 1,1,1,0 / 1,1,1,1)
            let one = match a.default & 3 {
                0 => false,
                1 => chan == 3,
                2 => chan != 3,
                _ => true,
            };
            return Ok(self.g.k(if one { 0x3f80_0000 } else { 0 }));
        };
        if let Some(HalfInput::Interpolated { high: Some(upper) }) = a.half {
            for location in [loc, upper] {
                if self
                    .st()
                    .interps
                    .get(&location)
                    .is_some_and(|(m, _)| *m != mode)
                {
                    return unsupported("an attribute interpolated in two ways");
                }
            }
        }
        let loc = match a.half {
            Some(HalfInput::Interpolated { high: upper }) if high => upper.ok_or_else(|| {
                SpirvError::Unsupported(Unsupported {
                    chunk: 8,
                    op: "an unpaired high half".into(),
                })
            })?,
            _ => loc,
        };
        let class = if a.half == Some(HalfInput::Flat) {
            Class::Uint
        } else {
            Class::Float
        };
        let slot = self.packed_slot(loc, chan)?;
        let key = if slot.is_some() {
            loc + 0x100 * (u32::from(chan) + 1)
        } else {
            loc
        };
        let var = match self.st().interps.get(&key) {
            Some(&(m, v)) if m == mode => v,
            Some(_) => return unsupported("an attribute interpolated in two ways"),
            None => {
                let ty = if slot.is_some() {
                    self.scalar(class)
                } else {
                    self.vec4(class)
                };
                let v = self.global(StorageClass::Input, ty);
                match slot {
                    Some((at, comp)) => {
                        self.g.m.decorate(v, Decoration::Location, &[at]);
                        self.g
                            .m
                            .decorate(v, Decoration::Component, &[u32::from(comp)]);
                    }
                    None => self.g.m.decorate(v, Decoration::Location, &[loc]),
                }
                let (flat, linear, centroid, sample) = mode;
                if flat {
                    self.g.m.decorate(v, Decoration::Flat, &[]);
                } else {
                    if linear {
                        self.g.m.decorate(v, Decoration::NoPerspective, &[]);
                    }
                    if centroid {
                        self.g.m.decorate(v, Decoration::Centroid, &[]);
                    }
                    if sample {
                        self.g.m.capability(Capability::SampleRateShading);
                        self.g.m.decorate(v, Decoration::Sample, &[]);
                    }
                }
                self.st().interps.insert(key, (mode, v));
                v
            }
        };
        let tf = self.scalar(class);
        let v4 = if slot.is_some() { tf } else { self.vec4(class) };
        let all = if let Some([x, y]) = offset {
            self.g.m.capability(Capability::InterpolationFunction);
            let v2 = self.g.t_v2();
            let (x, y) = (
                self.g.fconst(f32::from_bits(x)),
                self.g.fconst(f32::from_bits(y)),
            );
            let offset = self.g.op(Op::CompositeConstruct, v2, &[x, y]);
            self.g.ext(v4, GL::InterpolateAtOffset, &[var, offset])
        } else {
            self.g.load(v4, var)
        };
        let x = if slot.is_some() {
            all
        } else {
            self.g.op(Op::CompositeExtract, tf, &[all, u32::from(chan)])
        };
        Ok(self.as_reg_bits(class, x))
    }

    /// `v_interp_p1` + `v_interp_p2` of one attribute channel become the channel of an `Input`
    /// variable (p1 holds the value, p2 passes it on); `v_interp_mov p0` reads a flat one.
    fn interp(&mut self, c: &Ctx<Gen>) -> R<Opd<Gen>> {
        let i = &c.inst.instr;
        let name = i.name();
        let StageIo::Pixel(ps) = self.io() else {
            return unsupported(name);
        };
        let dst = c.inst.dsts.first().map(|d| d.0);
        if name.ends_with("_f16")
            && (i.mods.abs != 0
                || i.mods.neg != 0
                || i.mods.opsel & 7 != 0
                || i.mods.clamp
                || i.mods.omod != 0)
        {
            return unsupported("f16 interpolation with source, clamp or output modifiers");
        }
        if !name.ends_with("_f16")
            && (i.mods.abs != 0
                || i.mods.neg != 0
                || i.mods.opsel != 0
                || i.mods.clamp
                || i.mods.omod != 0)
        {
            return unsupported("f32 interpolation with source, clamp or output modifiers");
        }
        let manual =
            attr_of(i).is_some_and(|(a, _)| self.stage.as_ref().unwrap().bary.manual.contains(&a));
        if name == "v_interp_p2_f32" && !manual {
            let old = c.imps.iter().find(|(r, _)| Some(*r) == dst);
            return match old {
                Some(&(_, o)) => Ok(o),
                None => bad("v_interp_p2 without the old value of its destination"),
            };
        }
        let Some((attr, chan)) = attr_of(i) else {
            return bad("an interpolation without its attribute");
        };
        // bit 8 of the attribute field: the upper half of a packed f16 input dword
        let high = i
            .info
            .slots
            .iter()
            .position(|s| matches!(s, Slot::Attr))
            .and_then(|k| match i.operands.get(k)? {
                Operand::Imm(v) => Some(v >> 8 & 1 != 0),
                _ => None,
            });
        let high = if i.enc == Enc::Vintrp {
            false
        } else {
            match high {
                Some(high) => high,
                None => return unsupported("an f16 pixel input without a known half selector"),
            }
        };
        let Some(a) = ps.attrs.get(&attr) else {
            return unsupported("interpolation of an attribute the stage data does not list");
        };
        if a.usage != 6 {
            return unsupported("a pixel input that is not a generic attribute");
        }
        // An fp16 input without the packed bit: the console may leave its high half
        // invalid (unverified). f32 inputs are refused below for any f16 read.
        if high && a.fp16 && !a.pack2 {
            return unsupported("the high half of an fp16 pixel input without the packed bit");
        }
        if a.pack2 && !a.fp16 {
            return unsupported("a packed pixel input without the fp16 flag");
        }
        if a.fp16 {
            // The native fp16 input byte is not an xyzw component mask (0x3
            // declarations in the corpus read z/w too). The instructions select
            // physical parameter channels; signature masks describe logical rows.
            // The linker checks semantic coverage, and transports the raw vec4.
            let agrees = match a.half {
                Some(HalfInput::Flat) => a.flat,
                Some(HalfInput::Interpolated { high }) => !a.flat && high.is_some() == a.pack2,
                None => false,
            };
            if !agrees || a.location.is_none() {
                return unsupported(
                    "a half-precision pixel input with a missing or mismatched export link",
                );
            }
            if !name.ends_with("_f16") && !(a.flat && name == "v_interp_mov_f32") {
                return unsupported("an fp16 pixel input read by f32 interpolation");
            }
        } else if name.ends_with("_f16") {
            return unsupported(
                "f16 interpolation of a raw parameter half without the fp16 input flag",
            );
        } else if high {
            return unsupported("the high half of an f32 pixel input");
        } else if a.half.is_some() {
            return unsupported("an f32 pixel input with a half-precision export link");
        }
        if manual && name == "v_interp_mov_f32" {
            if i.intrp.vsrc != 2 {
                return unsupported("v_interp_mov of p10 / p20");
            }
            return self.vertex_attr(a, chan, high, 0).map(Opd::V);
        }
        let offset = c
            .inst
            .dsts
            .first()
            .and_then(|(_, v)| self.stage.as_ref().unwrap().bary.offsets.get(v).copied());
        let mode = if manual {
            (a.flat, a.linear, false, false)
        } else if offset.is_some() {
            (false, true, false, false)
        } else if name == "v_interp_mov_f32" {
            if i.intrp.vsrc != 2 {
                return unsupported("v_interp_mov of p10 / p20");
            }
            (true, false, false, false)
        } else {
            let from_entry = bary_of(i).and_then(|n| {
                let arg = c
                    .inst
                    .srcs
                    .iter()
                    .flatten()
                    .any(|s| matches!(s, Src::Val(v) if self.entry_root(*v) == Some(n)));
                arg.then(|| ps.vgprs.get(&n).copied()).flatten()
            });
            match from_entry {
                Some(PsVgpr::Bary {
                    linear,
                    centroid,
                    sample,
                    ..
                }) => (a.flat, linear || a.linear, centroid, sample),
                _ => return unsupported("interpolation with computed barycentrics"),
            }
        };
        let bits = if manual && !a.flat && name != "v_interp_mov_f32" {
            self.manual_interp(c, a, chan, high)?
        } else {
            self.attr_value(a, mode, chan, high, offset)?
        };
        if name != "v_interp_p2_f16" {
            // `p1ll` / `p1lv` only start the sum `p2_f16` completes
            return Ok(Opd::V(bits));
        }
        // the sum, as f16, in the half of the destination `op_sel[3]` names; the other half
        // stays as it was
        let m = i.mods;
        if m.clamp || m.omod != 0 {
            return unsupported("v_interp_p2_f16 with a clamp or an output modifier");
        }
        let Some(&(_, old)) = c.imps.iter().find(|(r, _)| Some(*r) == dst) else {
            return bad("v_interp_p2_f16 without the old value of its destination");
        };
        let old = self.bits_of(old);
        let h = if a.half == Some(HalfInput::Flat) {
            let bits = if high {
                let shift = self.g.k(16);
                self.g.ibin(IBin::Shr, bits, shift)
            } else {
                bits
            };
            let mask = self.g.k(0xffff);
            self.g.ibin(IBin::And, bits, mask)
        } else {
            self.g.pack_half_rte(bits)
        };
        let (keep, new) = if m.opsel & 8 != 0 {
            let sixteen = self.g.k(16);
            (0xffff, self.g.ibin(IBin::Shl, h, sixteen))
        } else {
            (0xffff_0000, h)
        };
        let mask = self.g.k(keep);
        let kept = self.g.ibin(IBin::And, old, mask);
        Ok(Opd::V(self.g.ibin(IBin::Or, kept, new)))
    }

    // -----------------------------------------------------------------------------------
    // Exports

    /// The pointer to component `ch` of an output variable and its scalar type.
    fn out_chan(&mut self, var: u32, scalar: u32, ch: u32) -> u32 {
        let p = self.g.t_ptr(StorageClass::Output, scalar);
        let k = self.g.k(ch);
        self.g.op(Op::AccessChain, p, &[var, k])
    }

    fn out_var(&mut self, loc: u32, class: Class) -> u32 {
        if let Some(&v) = self.st().outputs.get(&(loc, class)) {
            return v;
        }
        let ty = self.vec4(class);
        let v = self.global(StorageClass::Output, ty);
        if matches!(self.io(), StageIo::Pixel(ps) if ps.dual_source) {
            // GFX10 MRT1 supplies source 1 of MRT0 in dual-source mode (see docs/shaders.md).
            self.g.m.decorate(v, Decoration::Location, &[0]);
            self.g.m.decorate(v, Decoration::Index, &[loc]);
        } else {
            self.g.m.decorate(v, Decoration::Location, &[loc]);
        }
        self.st().outputs.insert((loc, class), v);
        v
    }

    /// Convert raw export dwords according to the shared link, before rasterization.
    pub(super) fn half_exports(
        &mut self,
        loc: u32,
        half: Option<HalfInput>,
        chans: &[(u32, u32)],
    ) -> Vec<ParamExport> {
        match half {
            Some(HalfInput::Flat) => vec![(loc, Class::Uint, chans.to_vec())],
            Some(HalfInput::Interpolated { high }) => {
                let mut low = Vec::new();
                let mut upper = Vec::new();
                for &(ch, bits) in chans {
                    let v2 = self.g.t_v2();
                    let pair = self.g.ext(v2, GL::UnpackHalf2x16, &[bits]);
                    let tf = self.g.t_f32();
                    let x = self.g.op(Op::CompositeExtract, tf, &[pair, 0]);
                    low.push((ch, self.g.as_bits(x)));
                    if high.is_some() {
                        let y = self.g.op(Op::CompositeExtract, tf, &[pair, 1]);
                        upper.push((ch, self.g.as_bits(y)));
                    }
                }
                let mut out = vec![(loc, Class::Float, low)];
                if let Some(high) = high {
                    out.push((high, Class::Float, upper));
                }
                out
            }
            None => vec![(loc, Class::Float, chans.to_vec())],
        }
    }

    fn export(&mut self, c: &Ctx<Gen>) -> R<()> {
        let e = c.inst.instr.exp;
        if e.compr {
            return unsupported("compressed export");
        }
        // the enabled channels, in order, are the instruction's sources
        let mut chans: Vec<(u32, u32)> = Vec::new();
        let mut srcs = c.srcs.iter();
        for ch in 0..4u32 {
            if e.en >> ch & 1 != 0 {
                let Some(&o) = srcs.next().and_then(|s| s.first()) else {
                    return bad("an export source is missing");
                };
                chans.push((ch, self.bits_of(o)));
            }
        }
        let io = self.io();
        match (e.target, io) {
            (9, _) => Ok(()),
            (_, StageIo::Mesh(m)) => self.mesh_export(c, m, e.target, &chans),
            (12, StageIo::Vertex(_)) => {
                let v4 = self.vec4(Class::Float);
                let var = match self.st().position {
                    Some(v) => v,
                    None => {
                        let v = self.global(StorageClass::Output, v4);
                        self.g
                            .m
                            .decorate(v, Decoration::BuiltIn, &[BuiltIn::Position as u32]);
                        self.st().position = Some(v);
                        v
                    }
                };
                self.guarded(c.active, |t| {
                    let tf = t.g.t_f32();
                    for &(ch, bits) in &chans {
                        let p = t.out_chan(var, tf, ch);
                        let x = t.g.as_f32(bits);
                        t.g.store(p, x);
                    }
                    Ok(())
                })
            }
            (13 | 14, StageIo::Vertex(vs)) if vs.clip => {
                let base = 4 * (e.target as u32 - 13);
                let tf = self.g.t_f32();
                let n = self.g.k(8);
                let arr = self.g.m.global(Op::TypeArray, None, &[tf, n]);
                let var = match self.st().clip {
                    Some(v) => v,
                    None => {
                        self.g.m.capability(Capability::ClipDistance);
                        let v = self.global(StorageClass::Output, arr);
                        self.g
                            .m
                            .decorate(v, Decoration::BuiltIn, &[BuiltIn::ClipDistance as u32]);
                        self.st().clip = Some(v);
                        v
                    }
                };
                self.guarded(c.active, |t| {
                    for &(ch, bits) in &chans {
                        let p = t.out_chan(var, tf, base + ch);
                        let x = t.g.as_f32(bits);
                        t.g.store(p, x);
                    }
                    Ok(())
                })
            }
            (13..=15, StageIo::Vertex(_)) => unsupported("exp pos1..3 other than clip distances"),
            (32..=63, StageIo::Vertex(vs)) => {
                let Some(&loc) = vs.params.get(&(e.target - 32)) else {
                    return Ok(()); // nothing reads this parameter
                };
                let exports = self.half_exports(loc, vs.halves.get(&loc).copied(), &chans);
                for (loc, class, chans) in exports {
                    let existing = self.st().outputs.contains_key(&(loc, class));
                    let var = self.out_var(loc, class);
                    if class == Class::Uint && !existing {
                        self.g.m.decorate(var, Decoration::Flat, &[]);
                    }
                    self.guarded(c.active, |t| {
                        let ty = t.scalar(class);
                        for &(ch, bits) in &chans {
                            let p = t.out_chan(var, ty, ch);
                            let x = t.typed_from_bits(class, bits);
                            t.g.store(p, x);
                        }
                        Ok(())
                    })?;
                }
                Ok(())
            }
            (0..=7, StageIo::Pixel(ps)) => {
                if ps.dual_source && e.target > 1 {
                    return unsupported("dual-source blending with an export beyond MRT1");
                }
                let target = if ps.dual_source { 0 } else { e.target as usize };
                let class = ps.targets.get(target).copied().unwrap_or(Class::Float);
                let a8 = ps.a8.get(target).copied().unwrap_or(false);
                // The second source of a dual-source blend is a blend factor, not a colour.
                let hdr = (!(ps.dual_source && e.target == 1))
                    .then(|| ps.hdr.get(target).copied().flatten())
                    .flatten()
                    .map(f32::from_bits);
                let var = self.out_var(u32::from(e.target), class);
                self.guarded(c.active, |t| {
                    let ty = t.scalar(class);
                    for &(ch, bits) in &chans {
                        if let (Some(max), Class::Float, 0..=2) = (hdr, class, ch) {
                            let p = t.out_chan(var, ty, ch);
                            let x = t.hdr_clamp(bits, max);
                            t.g.store(p, x);
                            continue;
                        }
                        // A8 is stored as R8: the exported alpha is the stored value, in red
                        // (and stays in alpha for the blend factors that read it).
                        let ch = if a8 && ch == 3 {
                            let p = t.out_chan(var, ty, 0);
                            let x = t.typed_from_bits(class, bits);
                            t.g.store(p, x);
                            3
                        } else if a8 {
                            continue;
                        } else {
                            ch
                        };
                        let p = t.out_chan(var, ty, ch);
                        let x = t.typed_from_bits(class, bits);
                        t.g.store(p, x);
                    }
                    Ok(())
                })
            }
            (8, StageIo::Pixel(_)) => self.export_z(c, &chans),
            _ => unsupported(&format!("exp target {}", e.target)),
        }
    }

    /// `exp mrtz`: channel 0 depth, 1 stencil reference, 2 sample mask.
    fn export_z(&mut self, c: &Ctx<Gen>, chans: &[(u32, u32)]) -> R<()> {
        for &(ch, bits) in chans {
            match ch {
                0 => {
                    let tf = self.g.t_f32();
                    let var = match self.st().depth {
                        Some(v) => v,
                        None => {
                            let v = self.global(StorageClass::Output, tf);
                            self.g
                                .m
                                .decorate(v, Decoration::BuiltIn, &[BuiltIn::FragDepth as u32]);
                            self.st().depth = Some(v);
                            v
                        }
                    };
                    self.guarded(c.active, |t| {
                        let x = t.g.as_f32(bits);
                        t.g.store(var, x);
                        Ok(())
                    })?;
                }
                1 => {
                    let ti = self.t_i32();
                    let var = match self.st().stencil {
                        Some(v) => v,
                        None => {
                            self.g.m.capability(Capability::StencilExportEXT);
                            self.g.m.extension("SPV_EXT_shader_stencil_export");
                            let v = self.global(StorageClass::Output, ti);
                            self.g.m.decorate(
                                v,
                                Decoration::BuiltIn,
                                &[BuiltIn::FragStencilRefEXT as u32],
                            );
                            self.st().stencil = Some(v);
                            v
                        }
                    };
                    self.guarded(c.active, |t| {
                        let x = t.typed_from_bits(Class::Sint, bits);
                        t.g.store(var, x);
                        Ok(())
                    })?;
                }
                2 => {
                    let tu = self.g.t_u32();
                    let one = self.g.k(1);
                    let arr = self.g.m.global(Op::TypeArray, None, &[tu, one]);
                    let var = match self.st().mask_out {
                        Some(v) => v,
                        None => {
                            let v = self.global(StorageClass::Output, arr);
                            self.g.m.decorate(
                                v,
                                Decoration::BuiltIn,
                                &[BuiltIn::SampleMask as u32],
                            );
                            self.st().mask_out = Some(v);
                            v
                        }
                    };
                    self.guarded(c.active, |t| {
                        let p = t.out_chan(var, tu, 0);
                        t.g.store(p, bits);
                        Ok(())
                    })?;
                }
                _ => return unsupported("exp mrtz alpha channel"),
            }
        }
        Ok(())
    }
}
