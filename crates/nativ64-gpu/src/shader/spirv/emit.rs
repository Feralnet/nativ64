//! The probe translation of a structured program (chunk 6): the SPIR-V `Backend` over the
//! module builder, and the walk of the `Node` tree that writes one `GLCompute` entry point.
//!
//! The probe runs one invocation = one lane (`LocalSize 1 1 1`, console lane 0). Every register
//! dword is a `Private` variable: a `u32`, or a `bool` for the dwords the mask typing found to
//! be lane masks (a wave64 pair holds the lane's bit in both dwords). Registers that are live
//! on entry are read from a storage buffer (`inputs`, one dword each, EXEC set instead), and
//! every variable is written to a second buffer (`outputs`) at each `s_endpgm`.

use crate::fx::HashMap;
use std::collections::BTreeMap;

mod bvh;
pub(crate) use bvh::title_rt;
#[cfg(test)]
pub(crate) use bvh::TEST_TITLE_RT;
mod code_data;
mod cooperative;
mod mesh;
mod resource;
mod stage;
mod user_data;

use spirv::{
    AddressingModel, Capability, Decoration, ExecutionMode, ExecutionModel, GlslStd450Op as GL,
    MemoryModel, Op, StorageClass,
};

use super::alu::{
    self, Backend, Ctx, Cvt, FBin, FCmp, FUn, IBin, ICmp, IUn, Opd, Unsupported, Wave,
};
use super::builder::{inst, Module};
use crate::shader::io::StageIo;
use crate::shader::ir::{Func, Inst, Reg, Src, Term, Val};
use crate::shader::resource::{RootPointer, SamplerDesc, Translated};
use crate::shader::structure::{
    quad_lane_suffices, BrKind, BranchKind, ExecClass, Guard, LaneUse, Node, OrderedNode,
    OrderedReduction, Scan, Structured, Target, WaveOp,
};

/// Why a program does not translate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpirvError {
    Unsupported(Unsupported),
    /// The host will not accept a module this large.
    TooLarge {
        words: usize,
        limit: usize,
    },
    /// The tree or the IR broke an invariant the emitter relies on.
    Malformed(String),
}

impl std::fmt::Display for SpirvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(u) => write!(f, "unsupported: {u}"),
            Self::TooLarge { words, limit } => write!(
                f,
                "the module has at least {words} words of SPIR-V, above the {limit} words the host accepts"
            ),
            Self::Malformed(s) => write!(f, "malformed: {s}"),
        }
    }
}

impl std::error::Error for SpirvError {}

impl From<Unsupported> for SpirvError {
    fn from(u: Unsupported) -> Self {
        Self::Unsupported(u)
    }
}

type R<T> = Result<T, SpirvError>;

/// The most times one invocation goes round translated loops, all of them together, before
/// each loop it is in leaves as if it had ended. A trip count read from memory the host never
/// wrote, or wrote late, can be billions (a loop that runs until its counter equals such a
/// count): that keeps the GPU in one dispatch until the driver loses the device. The count is
/// the invocation's, not each loop's: two nested runaway loops counted apart make 2^40 trips,
/// which an NVIDIA card ends as a context switch timeout (Xid 109). A loop that ends by itself
/// never comes near.
///
/// A trip is counted by the size of the loop's body, not as one: a trip costs one unit per
/// `LOOP_COST_WORDS` words the body took in the module (at least one), so the limit bounds
/// the work, not the trips. One trip of a loop with a 20000-word body is a few thousand
/// instructions: 2^20 of them kept an RDNA2 card in one dispatch for longer than the kernel's
/// 10 s ring timeout, which reset the GPU and lost its memory.
pub(crate) const LOOP_LIMIT: u32 = 1 << 20;

/// The `OpLoopMerge` loop control that asks the host's compiler not to unroll.
const LOOP_CONTROL_DONT_UNROLL: u32 = 2;

/// The module words of a loop body that one trip counts as one unit of `LOOP_LIMIT` for.
pub(crate) const LOOP_COST_WORDS: usize = 32;

fn bad<T>(s: &str) -> R<T> {
    Err(SpirvError::Malformed(s.to_string()))
}

/// A translated probe module and the layout of its two buffers.
#[derive(Clone, Debug)]
pub struct Probe {
    pub words: Vec<u32>,
    /// Binding 0: one dword per entry register, in this order (EXEC's slot is unused).
    pub inputs: Vec<Reg>,
    /// Binding 1: one dword per variable, in this order; a mask is 0 or 1.
    pub outputs: Vec<(Reg, bool)>,
    /// Loads of the program data clamped at run time.
    pub clamped: u32,
}

/// The code the `target` variable takes for a multi-level `Br` (0 means none).
fn target_code(t: Target) -> u32 {
    t.block as u32 * 2 + u32::from(t.kind == BrKind::Continue) + 1
}

// ---------------------------------------------------------------------------------------
// The backend

pub struct Gen {
    pub m: Module,
    body: Vec<u32>,
    locals: Vec<u32>,
    /// Value last stored to or loaded from each plain (`Private`/`Function`) variable in the
    /// current block; any instruction that may write memory or end the block clears it.
    fwd: HashMap<u32, u32>,
    /// Opcodes without side effects (they leave `fwd` valid).
    pure: Vec<bool>,
    terminated: bool,
    glsl: u32,
    /// The program uses a subgroup operation: it needs maximal reconvergence.
    wave: bool,
    /// An interpolated half is converted under an explicit entry-point RTE mode.
    half_rte: bool,
    /// Private invocation state, updated along the program's actual scalar control flow.
    mode: Option<u32>,
    initial_mode: u32,
    /// The host has `shaderIntegerDotProduct`: packed byte dot products are one instruction.
    dot4: bool,
    /// Raw function words at which to check the retained prefix again.
    size_check_at: usize,
    /// Guarded loads emitted so far in the entry function (not those of `shared_function`).
    guarded_loads: usize,
    /// Guarded loads that take a branch; the following ones have none (`usize::MAX`: all do).
    branched_loads: usize,
}

/// The guarded loads that keep their branch when a module is translated again (`Host`): a
/// 228k-word compute module with about 1200 of them peaked at 6.3 GB in the NVIDIA compiler,
/// whose memory follows the number of blocks. Those past this many have no branch
/// (`guarded_load`). They must not go behind a `DontInline` function: NVIDIA 620.73.04 then
/// sampled a texture with the descriptor index of another one.
const BRANCHED_LOADS: usize = 256;
/// Only modules under this size are translated again: a 1.6M-word one with 4800 guarded loads
/// compiles in 3.7 GB with all its branches.
const BRANCHLESS_BELOW_WORDS: usize = 600_000;

impl Gen {
    fn new() -> Self {
        let mut m = Module::new();
        m.capability(Capability::Shader);
        m.capability(Capability::PhysicalStorageBufferAddresses);
        m.set_model(
            AddressingModel::PhysicalStorageBuffer64,
            MemoryModel::GLSL450,
        );
        let glsl = m.ext_import("GLSL.std.450");
        Self {
            m,
            body: Vec::new(),
            locals: Vec::new(),
            fwd: HashMap::default(),
            pure: super::builder::pure_table(),
            terminated: false,
            glsl,
            wave: false,
            half_rte: false,
            mode: None,
            initial_mode: crate::shader::native::DEFAULT_MODE,
            dot4: false,
            size_check_at: usize::MAX,
            guarded_loads: 0,
            branched_loads: usize::MAX,
        }
    }

    fn check_size(&mut self, limit: usize) -> R<()> {
        let emitted = self.m.function_words() + self.body.len();
        if emitted > self.size_check_at {
            let words = self.m.retained_function_words(&self.body);
            if words > limit {
                return Err(SpirvError::TooLarge { words, limit });
            }
            // Avoid cleaning the prefix after every instruction when most of it is dead.
            self.size_check_at = emitted.saturating_add(limit - words).saturating_add(1);
        }
        Ok(())
    }

    /// Pack one interpolated f32 as f16 bits with an explicit ties-to-even conversion.
    /// A half2 bitcast avoids requiring 16-bit integer arithmetic or storage features.
    fn pack_half_rte(&mut self, bits: u32) -> u32 {
        self.m.capability(Capability::Float16);
        self.m.capability(Capability::RoundingModeRTE);
        self.half_rte = true;
        let half = self.m.global(Op::TypeFloat, None, &[16]);
        let pair = self.m.global(Op::TypeVector, None, &[half, 2]);
        let value = self.as_f32(bits);
        let rounded = self.op(Op::FConvert, half, &[value]);
        let zero = self.m.global(Op::Constant, Some(half), &[0]);
        let packed = self.op(Op::CompositeConstruct, pair, &[rounded, zero]);
        let u = self.t_u32();
        self.op(Op::Bitcast, u, &[packed])
    }

    fn mode_var(&mut self) -> u32 {
        if let Some(var) = self.mode {
            return var;
        }
        let u = self.t_u32();
        let ptr = self.t_ptr(StorageClass::Private, u);
        let initial = self.k(self.initial_mode);
        let var = self.m.global_var(ptr, StorageClass::Private, Some(initial));
        self.m.name(var, "fp_mode");
        self.mode = Some(var);
        var
    }

    fn t_void(&mut self) -> u32 {
        self.m.global(Op::TypeVoid, None, &[])
    }
    fn t_bool(&mut self) -> u32 {
        self.m.global(Op::TypeBool, None, &[])
    }
    fn t_u32(&mut self) -> u32 {
        self.m.global(Op::TypeInt, None, &[32, 0])
    }
    fn t_f32(&mut self) -> u32 {
        self.m.global(Op::TypeFloat, None, &[32])
    }
    fn t_v2(&mut self) -> u32 {
        let f = self.t_f32();
        self.m.global(Op::TypeVector, None, &[f, 2])
    }
    fn t_pair(&mut self) -> u32 {
        let u = self.t_u32();
        self.m.global(Op::TypeStruct, None, &[u, u])
    }
    fn t_ptr(&mut self, class: StorageClass, t: u32) -> u32 {
        self.m.global(Op::TypePointer, None, &[class as u32, t])
    }

    /// `OpGroupNonUniformAny` over the subgroup: true when any invocation has `a` set.
    pub(super) fn any(&mut self, a: u32) -> u32 {
        self.m.capability(Capability::GroupNonUniformVote);
        self.wave = true;
        let t = self.t_bool();
        let scope = self.k(3); // Subgroup
        self.op(Op::GroupNonUniformAny, t, &[scope, a])
    }

    /// The value of the lane `idx` (0..4) of the quad, in every lane of it.
    pub(super) fn quad_broadcast(&mut self, a: u32, idx: u32) -> u32 {
        self.m.capability(Capability::GroupNonUniformQuad);
        self.wave = true;
        let t = self.t_u32();
        let (scope, i) = (self.k(3), self.k(idx));
        self.op(Op::GroupNonUniformQuadBroadcast, t, &[scope, a, i])
    }

    /// The value of the quad lane the direction (0 horizontal, 1 vertical, 2 diagonal) swaps
    /// this one with.
    pub(super) fn quad_swap(&mut self, a: u32, dir: u32) -> u32 {
        self.m.capability(Capability::GroupNonUniformQuad);
        self.wave = true;
        let t = self.t_u32();
        let (scope, d) = (self.k(3), self.k(dir));
        self.op(Op::GroupNonUniformQuadSwap, t, &[scope, a, d])
    }

    /// `OpGroupNonUniformAll` over the subgroup.
    pub(super) fn all(&mut self, a: u32) -> u32 {
        self.m.capability(Capability::GroupNonUniformVote);
        self.wave = true;
        let t = self.t_bool();
        let scope = self.k(3);
        self.op(Op::GroupNonUniformAll, t, &[scope, a])
    }

    /// `OpGroupNonUniformBallot`: the bits of the invocations whose `pred` is set (a `uvec4`
    /// indexed by host lane).
    fn ballot(&mut self, pred: u32) -> u32 {
        self.m.capability(Capability::GroupNonUniformBallot);
        self.wave = true;
        let u = self.t_u32();
        let t = self.m.global(Op::TypeVector, None, &[u, 4]);
        let scope = self.k(3);
        self.op(Op::GroupNonUniformBallot, t, &[scope, pred])
    }

    /// The number of invocations of the subgroup whose `pred` is set.
    pub(super) fn ballot_count(&mut self, pred: u32) -> u32 {
        let b = self.ballot(pred);
        let t = self.t_u32();
        let scope = self.k(3);
        // the group operation is a literal: 0 reduce
        self.op(Op::GroupNonUniformBallotBitCount, t, &[scope, 0, b])
    }

    /// The number of invocations before this one (in host lane order) whose `pred` is set.
    pub(super) fn ballot_rank(&mut self, pred: u32) -> u32 {
        let b = self.ballot(pred);
        let t = self.t_u32();
        let scope = self.k(3);
        // 2 exclusive scan
        self.op(Op::GroupNonUniformBallotBitCount, t, &[scope, 2, b])
    }

    /// The host lane of the first invocation whose `pred` is set.
    pub(super) fn ballot_first(&mut self, pred: u32) -> u32 {
        let b = self.ballot(pred);
        let t = self.t_u32();
        let scope = self.k(3);
        self.op(Op::GroupNonUniformBallotFindLSB, t, &[scope, b])
    }

    /// The value `a` has in the first active invocation of the subgroup.
    pub(super) fn broadcast_first(&mut self, a: u32) -> u32 {
        self.m.capability(Capability::GroupNonUniformBallot);
        self.wave = true;
        let t = self.t_u32();
        let scope = self.k(3);
        self.op(Op::GroupNonUniformBroadcastFirst, t, &[scope, a])
    }

    /// The reduction or scan (`scan`) of `a` by `op` over the invocations of the subgroup.
    pub(super) fn group_op(&mut self, op: WaveOp, scan: Scan, a: u32) -> u32 {
        self.m.capability(Capability::GroupNonUniformArithmetic);
        self.wave = true;
        let (code, float) = match op {
            WaveOp::IAdd => (Op::GroupNonUniformIAdd, false),
            WaveOp::FAdd => (Op::GroupNonUniformFAdd, true),
            // only ever the console's tree (`Tr::half_tree`)
            WaveOp::FAdd16 => unreachable!("a half reduction has no group operation"),
            WaveOp::UMin => (Op::GroupNonUniformUMin, false),
            WaveOp::UMax => (Op::GroupNonUniformUMax, false),
            // the signed operations read their operands as signed whatever the type says
            WaveOp::SMin => (Op::GroupNonUniformSMin, false),
            WaveOp::SMax => (Op::GroupNonUniformSMax, false),
            WaveOp::FMin => (Op::GroupNonUniformFMin, true),
            WaveOp::FMax => (Op::GroupNonUniformFMax, true),
            WaveOp::And => (Op::GroupNonUniformBitwiseAnd, false),
            WaveOp::Or => (Op::GroupNonUniformBitwiseOr, false),
            WaveOp::Xor => (Op::GroupNonUniformBitwiseXor, false),
        };
        // the group operation is a literal
        let group = match scan {
            Scan::Reduce => 0,
            Scan::Inclusive => 1,
            Scan::Exclusive => 2,
        };
        let a = if float { self.as_f32(a) } else { a };
        let t = if float { self.t_f32() } else { self.t_u32() };
        let scope = self.k(3);
        let r = self.op(code, t, &[scope, group, a]);
        if float {
            self.as_bits(r)
        } else {
            r
        }
    }

    /// The value `a` has in the invocation of host lane `lane`.
    pub(super) fn shuffle(&mut self, a: u32, lane: u32) -> u32 {
        self.m.capability(Capability::GroupNonUniformShuffle);
        self.wave = true;
        let t = self.t_u32();
        let scope = self.k(3);
        self.op(Op::GroupNonUniformShuffle, t, &[scope, a, lane])
    }

    /// Starts a new (unreachable) block when the current one already ended.
    fn open(&mut self) {
        if self.terminated {
            let l = self.m.id();
            self.label(l);
        }
    }

    fn label(&mut self, id: u32) {
        self.fwd.clear();
        self.body.extend(inst(Op::Label, &[id]));
        self.terminated = false;
    }

    fn op(&mut self, op: Op, ty: u32, operands: &[u32]) -> u32 {
        self.open();
        if !self.pure.get(op as usize).copied().unwrap_or(false) {
            self.fwd.clear();
        }
        let id = self.m.id();
        let mut ops = vec![ty, id];
        ops.extend_from_slice(operands);
        self.body.extend(inst(op, &ops));
        id
    }

    fn op0(&mut self, op: Op, operands: &[u32]) {
        self.open();
        if op == Op::Store && operands.len() == 2 && self.m.is_plain(operands[0]) {
            self.fwd.insert(operands[0], operands[1]);
        } else {
            self.fwd.clear();
        }
        self.body.extend(inst(op, operands));
    }

    fn term(&mut self, op: Op, operands: &[u32]) {
        self.open();
        self.fwd.clear();
        self.body.extend(inst(op, operands));
        self.terminated = true;
    }

    fn ext(&mut self, ty: u32, what: GL, operands: &[u32]) -> u32 {
        let mut ops = vec![self.glsl, what as u32];
        ops.extend_from_slice(operands);
        self.op(Op::ExtInst, ty, &ops)
    }

    fn as_f32(&mut self, a: u32) -> u32 {
        let t = self.t_f32();
        self.op(Op::Bitcast, t, &[a])
    }

    fn as_bits(&mut self, a: u32) -> u32 {
        let t = self.t_u32();
        self.op(Op::Bitcast, t, &[a])
    }

    fn fconst(&mut self, x: f32) -> u32 {
        let t = self.t_f32();
        self.m.global(Op::Constant, Some(t), &[x.to_bits()])
    }

    fn load(&mut self, ty: u32, ptr: u32) -> u32 {
        if self.m.is_plain(ptr) {
            self.open();
            if let Some(v) = self.fwd.get(&ptr) {
                return *v;
            }
            let v = self.op(Op::Load, ty, &[ptr]);
            self.fwd.insert(ptr, v);
            return v;
        }
        self.op(Op::Load, ty, &[ptr])
    }

    /// Declares a `Function` variable of pointer type `pty`, at the top of the function.
    fn local(&mut self, pty: u32, v: u32, init: Option<u32>) {
        let mut ops = vec![pty, v, StorageClass::Function as u32];
        ops.extend(init);
        self.locals.extend(inst(Op::Variable, &ops));
        self.m.mark_plain(v);
    }

    fn store(&mut self, ptr: u32, v: u32) {
        self.op0(Op::Store, &[ptr, v]);
    }

    fn branch(&mut self, to: u32) {
        self.term(Op::Branch, &[to]);
    }
}

impl Backend for Gen {
    fn mode(&mut self) -> u32 {
        let var = self.mode_var();
        let u = self.t_u32();
        self.load(u, var)
    }
    fn set_mode(&mut self, mode: u32) {
        let var = self.mode_var();
        self.store(var, mode);
    }
    fn dot4_packed(&mut self, signed: bool, a: u32, b: u32) -> Option<u32> {
        if !self.dot4 {
            return None;
        }
        self.m.capability(Capability::DotProduct);
        self.m.capability(Capability::DotProductInput4x8BitPacked);
        self.m.extension("SPV_KHR_integer_dot_product");
        let t = self.t_u32();
        // operand 3: PackedVectorFormat4x8Bit
        Some(self.op(if signed { Op::SDot } else { Op::UDot }, t, &[a, b, 0]))
    }
    fn precise(&mut self, op: FBin, a: u32, b: u32) -> u32 {
        let (a, b) = (self.as_f32(a), self.as_f32(b));
        let f = self.t_f32();
        let op = match op {
            FBin::Add => Op::FAdd,
            FBin::Sub => Op::FSub,
            FBin::Mul => Op::FMul,
        };
        let r = self.op(op, f, &[a, b]);
        self.m.decorate(r, Decoration::NoContraction, &[]);
        self.as_bits(r)
    }

    type V = u32;
    type B = u32;

    fn k(&mut self, x: u32) -> u32 {
        let t = self.t_u32();
        self.m.global(Op::Constant, Some(t), &[x])
    }

    fn kb(&mut self, x: bool) -> u32 {
        let t = self.t_bool();
        self.m.global(
            if x {
                Op::ConstantTrue
            } else {
                Op::ConstantFalse
            },
            Some(t),
            &[],
        )
    }

    fn ibin(&mut self, op: IBin, a: u32, b: u32) -> u32 {
        let t = self.t_u32();
        let simple = |o| Some(o);
        let o = match op {
            IBin::Add => simple(Op::IAdd),
            IBin::Sub => simple(Op::ISub),
            IBin::Mul => simple(Op::IMul),
            IBin::And => simple(Op::BitwiseAnd),
            IBin::Or => simple(Op::BitwiseOr),
            IBin::Xor => simple(Op::BitwiseXor),
            IBin::Shl => simple(Op::ShiftLeftLogical),
            IBin::Shr => simple(Op::ShiftRightLogical),
            IBin::Sar => simple(Op::ShiftRightArithmetic),
            _ => None,
        };
        if let Some(o) = o {
            return self.op(o, t, &[a, b]);
        }
        if let IBin::SByte | IBin::UByte = op {
            let eight = self.k(8);
            let o = if op == IBin::SByte {
                Op::BitFieldSExtract
            } else {
                Op::BitFieldUExtract
            };
            return self.op(o, t, &[a, b, eight]);
        }
        match op {
            IBin::UMin => self.ext(t, GL::UMin, &[a, b]),
            IBin::UMax => self.ext(t, GL::UMax, &[a, b]),
            IBin::SMin => self.ext(t, GL::SMin, &[a, b]),
            IBin::SMax => self.ext(t, GL::SMax, &[a, b]),
            _ => {
                let pair = self.t_pair();
                let o = if op == IBin::UMulHi {
                    Op::UMulExtended
                } else {
                    Op::SMulExtended
                };
                let r = self.op(o, pair, &[a, b]);
                self.op(Op::CompositeExtract, t, &[r, 1])
            }
        }
    }

    fn iun(&mut self, op: IUn, a: u32) -> u32 {
        let t = self.t_u32();
        match op {
            IUn::Not => self.op(Op::Not, t, &[a]),
            IUn::BitCount => self.op(Op::BitCount, t, &[a]),
            IUn::BitRev => self.op(Op::BitReverse, t, &[a]),
            IUn::FindLsb => self.ext(t, GL::FindILsb, &[a]),
            IUn::FindUMsb => self.ext(t, GL::FindUMsb, &[a]),
            IUn::FindSMsb => self.ext(t, GL::FindSMsb, &[a]),
        }
    }

    fn icmp(&mut self, op: ICmp, a: u32, b: u32) -> u32 {
        let t = self.t_bool();
        let o = match op {
            ICmp::Eq => Op::IEqual,
            ICmp::Ne => Op::INotEqual,
            ICmp::ULt => Op::ULessThan,
            ICmp::ULe => Op::ULessThanEqual,
            ICmp::UGt => Op::UGreaterThan,
            ICmp::UGe => Op::UGreaterThanEqual,
            ICmp::SLt => Op::SLessThan,
            ICmp::SLe => Op::SLessThanEqual,
            ICmp::SGt => Op::SGreaterThan,
            ICmp::SGe => Op::SGreaterThanEqual,
        };
        self.op(o, t, &[a, b])
    }

    fn fbin(&mut self, op: FBin, a: u32, b: u32) -> u32 {
        let (fa, fb) = (self.as_f32(a), self.as_f32(b));
        let t = self.t_f32();
        let o = match op {
            FBin::Add => Op::FAdd,
            FBin::Sub => Op::FSub,
            FBin::Mul => Op::FMul,
        };
        let r = self.op(o, t, &[fa, fb]);
        self.as_bits(r)
    }

    fn fma(&mut self, a: u32, b: u32, c: u32) -> u32 {
        let (fa, fb, fc) = (self.as_f32(a), self.as_f32(b), self.as_f32(c));
        let t = self.t_f32();
        let r = self.ext(t, GL::Fma, &[fa, fb, fc]);
        self.as_bits(r)
    }

    fn fun(&mut self, op: FUn, a: u32) -> u32 {
        let fa = self.as_f32(a);
        let t = self.t_f32();
        let r = match op {
            FUn::Sqrt => self.ext(t, GL::Sqrt, &[fa]),
            FUn::Rsq => self.ext(t, GL::InverseSqrt, &[fa]),
            FUn::Rcp => {
                let one = self.fconst(1.0);
                self.op(Op::FDiv, t, &[one, fa])
            }
            FUn::Exp2 => self.ext(t, GL::Exp2, &[fa]),
            FUn::Log2 => self.ext(t, GL::Log2, &[fa]),
            FUn::Sin => self.ext(t, GL::Sin, &[fa]),
            FUn::Cos => self.ext(t, GL::Cos, &[fa]),
            FUn::Floor => self.ext(t, GL::Floor, &[fa]),
            FUn::Ceil => self.ext(t, GL::Ceil, &[fa]),
            FUn::Trunc => self.ext(t, GL::Trunc, &[fa]),
            FUn::RoundEven => self.ext(t, GL::RoundEven, &[fa]),
        };
        self.as_bits(r)
    }

    fn fcmp(&mut self, op: FCmp, a: u32, b: u32) -> u32 {
        let (fa, fb) = (self.as_f32(a), self.as_f32(b));
        let t = self.t_bool();
        let o = match op {
            FCmp::OLt => Op::FOrdLessThan,
            FCmp::OEq => Op::FOrdEqual,
            FCmp::OLe => Op::FOrdLessThanEqual,
            FCmp::OGt => Op::FOrdGreaterThan,
            FCmp::ONe => Op::FOrdNotEqual,
            FCmp::OGe => Op::FOrdGreaterThanEqual,
            FCmp::Ord | FCmp::Uno => {
                // `OpOrdered` / `OpUnordered` need the Kernel capability
                let na = self.op(Op::IsNan, t, &[fa]);
                let nb = self.op(Op::IsNan, t, &[fb]);
                let un = self.op(Op::LogicalOr, t, &[na, nb]);
                return if op == FCmp::Uno {
                    un
                } else {
                    self.op(Op::LogicalNot, t, &[un])
                };
            }
            FCmp::ULt => Op::FUnordLessThan,
            FCmp::UEq => Op::FUnordEqual,
            FCmp::ULe => Op::FUnordLessThanEqual,
            FCmp::UGt => Op::FUnordGreaterThan,
            FCmp::UNe => Op::FUnordNotEqual,
            FCmp::UGe => Op::FUnordGreaterThanEqual,
        };
        self.op(o, t, &[fa, fb])
    }

    fn cvt(&mut self, op: Cvt, a: u32) -> u32 {
        let (u, f) = (self.t_u32(), self.t_f32());
        match op {
            Cvt::FToU | Cvt::FToI => {
                let fa = self.as_f32(a);
                let o = if op == Cvt::FToU {
                    Op::ConvertFToU
                } else {
                    Op::ConvertFToS
                };
                self.op(o, u, &[fa])
            }
            Cvt::UToF | Cvt::IToF => {
                let o = if op == Cvt::UToF {
                    Op::ConvertUToF
                } else {
                    Op::ConvertSToF
                };
                let r = self.op(o, f, &[a]);
                self.as_bits(r)
            }
        }
    }

    fn ldexp(&mut self, a: u32, e: u32) -> u32 {
        let fa = self.as_f32(a);
        let t = self.t_f32();
        // the exponent is a signed 32-bit integer
        let r = self.ext(t, GL::Ldexp, &[fa, e]);
        self.as_bits(r)
    }

    fn pack_half(&mut self, a: u32) -> u32 {
        let fa = self.as_f32(a);
        let v2 = self.t_v2();
        let zero = self.fconst(0.0);
        let v = self.op(Op::CompositeConstruct, v2, &[fa, zero]);
        let u = self.t_u32();
        self.ext(u, GL::PackHalf2x16, &[v])
    }

    fn unpack_half(&mut self, a: u32) -> u32 {
        let v2 = self.t_v2();
        let v = self.ext(v2, GL::UnpackHalf2x16, &[a]);
        let f = self.t_f32();
        let x = self.op(Op::CompositeExtract, f, &[v, 0]);
        self.as_bits(x)
    }

    fn select(&mut self, c: u32, a: u32, b: u32) -> u32 {
        let t = self.t_u32();
        self.op(Op::Select, t, &[c, a, b])
    }

    fn bnot(&mut self, a: u32) -> u32 {
        let t = self.t_bool();
        self.op(Op::LogicalNot, t, &[a])
    }

    fn band(&mut self, a: u32, b: u32) -> u32 {
        let t = self.t_bool();
        self.op(Op::LogicalAnd, t, &[a, b])
    }

    fn bor(&mut self, a: u32, b: u32) -> u32 {
        let t = self.t_bool();
        self.op(Op::LogicalOr, t, &[a, b])
    }

    fn bxor(&mut self, a: u32, b: u32) -> u32 {
        let t = self.t_bool();
        self.op(Op::LogicalNotEqual, t, &[a, b])
    }
}

// ---------------------------------------------------------------------------------------
// The translation

/// One enclosing `Block` / `Loop` of the tree being emitted.
struct Frame {
    target: Target,
    merge: u32,
    cont: u32,
}

struct Tr<'a> {
    f: &'a Func,
    s: &'a Structured,
    g: Gen,
    /// The variable of each register dword and kind (true: a lane mask).
    vars: BTreeMap<(Reg, bool), u32>,
    /// `Structured::paired`: the per-lane registers (VGPRs and masks) of console lane
    /// `n + 32`, and which of the two lanes (0 or 1) the code being emitted runs.
    vars_high: BTreeMap<(Reg, bool), u32>,
    half: u32,
    /// The instruction being emitted runs once per half; its SCC from a mask operation is
    /// the two halves' and the wave's vote, so half 0 keeps its bit here.
    scc_low: Option<u32>,
    per_half: bool,
    target_var: u32,
    /// The invocation's loop trip counter, once a loop needs it (see `LOOP_LIMIT`).
    trips: Option<u32>,
    in_buf: u32,
    out_buf: u32,
    /// The condition of each block ending in a branch, computed at the end of its code.
    conds: HashMap<usize, u32>,
    frames: Vec<Frame>,
    /// What the host offers.
    host: Host,
    /// The stage entry (`translate_io`); `None` for the probe.
    stage: Option<stage::Stage<'a>>,
    /// The `If` arms being emitted whose branch is a per-lane test (a barrier must not be in
    /// one).
    lane_ifs: u32,
    /// The block offsets of those `If`s, innermost last (for the barrier refusal).
    lane_if_blocks: Vec<usize>,
    /// The block being emitted, and `structure::workgroup_flow` once a barrier needs it.
    cur_block: usize,
    barrier_flow: Option<Vec<bool>>,
    /// `structure::lds_meetings` of a `split_wave` program.
    lds_meetings: crate::fx::HashSet<(usize, usize)>,
    /// The scalar variable of each spill slot `(vgpr, lane)` (`LaneUse::Slot*`).
    slots: HashMap<(u16, u8), u32>,
    /// `Structured::paired`: the spill slots of console lane `n + 32` (a spilled mask is a
    /// per-lane bit).
    slots_high: HashMap<(u16, u8), u32>,
    /// The variable keeping each value a whole-wave section reduces (`LaneUse::WaveOut`), as
    /// its definition left it: the section may reuse the register afterwards.
    leaves: HashMap<Val, u32>,
    /// `Structured::paired`: the leaves of console lane `n + 32`.
    leaves_high: HashMap<Val, u32>,
    /// By mask value: the ballot count taken where it is made, for `LaneUse::EarlyCount`.
    early_counts: HashMap<Val, u32>,
    /// The workgroup arrays of `wave_first_lane`, one dword per console wave of the group:
    /// the first lane's key and its value.
    exchange_vars: Option<[u32; 2]>,
    /// Two dwords per console wave, reused after the exchange retirement barrier.
    mask_exchange: Option<u32>,
    /// One source dword per invocation for console-addressed swizzles and reductions.
    swizzle_exchange: Option<u32>,
    /// `SubgroupLocalInvocationId`, created on first use, and the interface variables the
    /// emitter itself adds.
    sg_id: Option<u32>,
    subgroup_number: Option<u32>,
    /// `LocalInvocationIndex` of a wave probe, created on first use.
    local_id: Option<u32>,
    /// The invocations of a wave probe (`translate_wave`); `None` for one lane or a stage.
    wave_lanes: Option<u32>,
    /// Uniform console-wave scheduler, private to each participating invocation.
    cooperative_wave: Option<u32>,
    extra_iface: Vec<u32>,
    /// The index shadows of registers (`Analysis::shadow_registers`), by register and whether
    /// it is the upper half's.
    shadows: HashMap<(Reg, bool), u32>,
    /// Read-only native constant arrays, shared by loads of the same byte range.
    code_arrays: HashMap<(u32, u32), u32>,
    code_values: code_data::CodeValues,
    /// The loads of the program's data whose address is clamped, not proven in bounds.
    clamped: u32,
    code_vars: HashMap<Reg, u32>,
}

/// The enabled compute-derivative extension; NV and KHR use the same linear quad layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeDerivatives {
    Nv,
    Khr,
}

impl ComputeDerivatives {
    pub(crate) fn spirv_extension(self) -> &'static str {
        match self {
            Self::Nv => "SPV_NV_compute_shader_derivatives",
            Self::Khr => "SPV_KHR_compute_shader_derivatives",
        }
    }
}

/// What the host running the module offers, as far as the translator must know: a capability it
/// lacks makes the instructions that need it refused by name, not emitted. The default is a
/// host with everything, for the tools that only translate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Host {
    /// Maximum finished module size in words. Tools default to no limit; a driver
    /// can stop emission once the retained function prefix already exceeds its cap.
    pub max_module_words: usize,
    /// Enabled `VK_KHR_fragment_shader_barycentric::fragmentShaderBarycentric`.
    pub fragment_barycentric: bool,
    /// `sampleRateShading`: sample i/j reads use the invocation's SampleId.
    pub sample_rate_shading: bool,
    /// `VK_EXT_shader_image_atomic_int64` (`Caps::image_int64`): 64-bit image atomics.
    pub image_int64: bool,
    /// `shaderSharedInt64Atomics`: native 64-bit LDS atomics.
    pub shared_int64: bool,
    /// `shaderResourceMinLod`: image samples with a per-instruction minimum LOD.
    pub resource_min_lod: bool,
    /// KHR/NV `computeDerivativeGroupLinear`, enabled on the logical device.
    pub compute_derivatives: Option<ComputeDerivatives>,
    /// Mesh output counts from `m0` of the allocation request instead of the declared maxima
    /// (`NATIV64_MESH_ALLOC_COUNTS=1`, `emit::mesh`): the old path, kept for A/B runs.
    pub mesh_alloc_counts: bool,
    /// Force the old per-component CAS lowering of `buffer_store_format_xyzw`
    /// (`NATIV64_TYPED_STORE_CAS=1`): the old path, kept for A/B runs.
    pub typed_store_cas: bool,
    /// `shaderIntegerDotProduct`: packed 4x8-bit dot products in one instruction.
    pub integer_dot: bool,
    /// A module with more guarded loads than this, and under `branchless_below_words` with a
    /// branch for each, is translated again without a branch for the loads past this many.
    pub branched_loads: usize,
    pub branchless_below_words: usize,
    /// A wave64 compute program the other paths refuse on 32-lane subgroups may run in
    /// the paired form (`structure::pair_waves`): `NATIV64_PAIRWAVE=1` on a device that
    /// can require full subgroups of 32. Off by default.
    pub paired_waves: bool,
    /// The device can require compute subgroups of 64. A wave64 program with a rank in a
    /// mask is then retranslated as native 64 by the pipeline, so it is not paired.
    pub full_waves_64: bool,
}

impl Default for Host {
    fn default() -> Self {
        Self {
            max_module_words: usize::MAX,
            fragment_barycentric: true,
            sample_rate_shading: true,
            image_int64: true,
            shared_int64: true,
            resource_min_lod: true,
            compute_derivatives: Some(ComputeDerivatives::Khr),
            mesh_alloc_counts: false,
            typed_store_cas: false,
            integer_dot: true,
            branched_loads: BRANCHED_LOADS,
            branchless_below_words: BRANCHLESS_BELOW_WORDS,
            paired_waves: false,
            full_waves_64: false,
        }
    }
}

/// `NATIV64_PAIRWAVE=1` (read once): `Host::paired_waves` for the run.
pub fn paired_waves_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NATIV64_PAIRWAVE").as_deref() == Ok("1"))
}

/// `NATIV64_MESH_ALLOC_COUNTS=1` (read once): `Host::mesh_alloc_counts` for the run.
pub fn mesh_alloc_counts_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NATIV64_MESH_ALLOC_COUNTS").as_deref() == Ok("1"))
}

/// `NATIV64_TYPED_STORE_CAS=1` (read once): `Host::typed_store_cas` for the run, the old
/// per-component CAS path for `buffer_store_format_xyzw`.
pub fn typed_store_cas_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NATIV64_TYPED_STORE_CAS").as_deref() == Ok("1"))
}

/// Translates a structured program to the probe module.
pub fn translate(f: &Func, s: &Structured) -> Result<Probe, SpirvError> {
    probe(f, s, None)
}

/// The probe over a whole wave, for the device tests of the subgroup operations: one workgroup
/// of `lanes` invocations, invocation `n` being console lane `n` with the `n`-th run of
/// `inputs.len()` dwords of binding 0 and of `outputs.len()` dwords of binding 1.
#[cfg(test)]
pub(crate) fn translate_wave(f: &Func, s: &Structured, lanes: u32) -> Result<Probe, SpirvError> {
    probe(f, s, Some(lanes))
}

/// The probe for a host that may lack what the default one has.
#[cfg(test)]
pub(crate) fn translate_on(f: &Func, s: &Structured, host: Host) -> Result<Probe, SpirvError> {
    let (words, inputs, outputs, _, _, _, clamped) = build(f, s, None, None, host)?;
    Ok(Probe {
        words,
        inputs,
        outputs,
        clamped,
    })
}

fn probe(f: &Func, s: &Structured, lanes: Option<u32>) -> Result<Probe, SpirvError> {
    let (words, inputs, outputs, _, _, _, clamped) = build(f, s, None, lanes, Host::default())?;
    Ok(Probe {
        words,
        inputs,
        outputs,
        clamped,
    })
}

/// Translates a structured vertex or pixel program to a module with its real entry point:
/// inputs from the root block and the stage's built-ins, outputs to the stage's variables.
pub fn translate_io(
    f: &Func,
    s: &Structured,
    io: &StageIo,
    host: Host,
) -> Result<Translated, SpirvError> {
    let (words, _, _, samplers, flags, pointers, clamped) = build(f, s, Some(io), None, host)?;
    Ok(Translated {
        pointers,
        clamped,
        words,
        samplers,
        images: flags.0,
        storage_images: flags.2,
        memory_addresses: flags.1,
        full_subgroups: rank_width(f, s),
    })
}

type Built = (
    Vec<u32>,
    Vec<Reg>,
    Vec<(Reg, bool)>,
    Vec<SamplerDesc>,
    (bool, bool, bool),
    Vec<RootPointer>,
    u32,
);

/// The full-subgroup width a stage using `LaneUse::Rank` needs (its console wave), else 0.
pub fn rank_width(f: &Func, s: &Structured) -> u32 {
    if s.paired {
        // one host subgroup of 32 per console wave of 64
        32
    } else if !s.masks.needs_console_wave() {
        0
    } else if f.wave32 {
        32
    } else {
        64
    }
}

fn build<'a>(
    f: &'a Func,
    s: &'a Structured,
    io: Option<&'a StageIo>,
    lanes: Option<u32>,
    host: Host,
) -> Result<Built, SpirvError> {
    let mut loads = 0;
    let built = build_once(f, s, io, lanes, host, usize::MAX, &mut loads)?;
    if loads > host.branched_loads && built.0.len() < host.branchless_below_words {
        let limit = host.branched_loads;
        return build_once(f, s, io, lanes, host, limit, &mut loads);
    }
    Ok(built)
}

/// One translation with a branch for the first `branched_loads` guarded loads; `loads` receives
/// the number of guarded loads in the entry function.
fn build_once<'a>(
    f: &'a Func,
    s: &'a Structured,
    io: Option<&'a StageIo>,
    lanes: Option<u32>,
    host: Host,
    branched_loads: usize,
    loads: &mut usize,
) -> Result<Built, SpirvError> {
    if rank_width(f, s) != 0 {
        let width = rank_width(f, s);
        let full = match io {
            Some(StageIo::Compute(c)) => c.group.iter().product::<u32>() % width == 0,
            None => lanes.is_some_and(|n| n % width == 0),
            _ => false,
        };
        if !full {
            return bad("a rank without full compute subgroups");
        }
    }
    super::alu::check_initial_mode(f.mode).map_err(SpirvError::Unsupported)?;
    let mut g = Gen::new();
    g.size_check_at = host.max_module_words;
    g.branched_loads = branched_loads;
    g.initial_mode = f.mode;
    g.dot4 = host.integer_dot;
    let (tu, tb) = (g.t_u32(), g.t_bool());
    let pu = g.t_ptr(StorageClass::Private, tu);
    let pb = g.t_ptr(StorageClass::Private, tb);
    let (zero, fls) = (g.k(0), g.kb(false));
    let code_values = code_data::CodeValues::new(f)?;
    let mut vars = BTreeMap::new();
    // every (register, kind) a value of the program has
    let mut kinds: Vec<(Reg, bool)> = Vec::new();
    for (n, info) in f.vals.iter().enumerate() {
        if info.reg != Reg::Null && !code_values.has(Src::Val(Val(n as u32))) {
            kinds.push((info.reg, s.masks.is_mask(Val(n as u32))));
        }
    }
    kinds.sort();
    kinds.dedup();
    let mut iface = Vec::new();
    for &(reg, mask) in &kinds {
        let v = if mask {
            g.m.global_var(pb, StorageClass::Private, Some(fls))
        } else {
            g.m.global_var(pu, StorageClass::Private, Some(zero))
        };
        g.m.name(v, &format!("{reg}{}", if mask { "_m" } else { "" }));
        vars.insert((reg, mask), v);
        iface.push(v);
    }
    let mut vars_high = BTreeMap::new();
    let mut scc_low = None;
    if s.paired {
        for &(reg, mask) in kinds
            .iter()
            .filter(|&&(reg, mask)| mask || matches!(reg, Reg::V(_)))
        {
            let v = if mask {
                g.m.global_var(pb, StorageClass::Private, Some(fls))
            } else {
                g.m.global_var(pu, StorageClass::Private, Some(zero))
            };
            g.m.name(v, &format!("{reg}{}_hi", if mask { "_m" } else { "" }));
            vars_high.insert((reg, mask), v);
            iface.push(v);
        }
        let v = g.m.global_var(pb, StorageClass::Private, Some(fls));
        iface.push(v);
        scc_low = Some(v);
    }
    // the two buffers of the probe: struct { uint data[]; } at set 0, bindings 0 and 1
    let (mut in_buf, mut out_buf) = (0, 0);
    if io.is_none() {
        let arr = g.m.global(Op::TypeRuntimeArray, None, &[tu]);
        g.m.decorate(arr, Decoration::ArrayStride, &[4]);
        let st = g.m.global(Op::TypeStruct, None, &[arr]);
        g.m.decorate(st, Decoration::Block, &[]);
        g.m.member_decorate(st, 0, Decoration::Offset, &[0]);
        let pst = g.t_ptr(StorageClass::StorageBuffer, st);
        in_buf = g.m.global_var(pst, StorageClass::StorageBuffer, None);
        out_buf = g.m.global_var(pst, StorageClass::StorageBuffer, None);
        for (v, b) in [(in_buf, 0), (out_buf, 1)] {
            g.m.decorate(v, Decoration::DescriptorSet, &[0]);
            g.m.decorate(v, Decoration::Binding, &[b]);
            iface.push(v);
        }
        g.m.name(in_buf, "inputs");
        g.m.name(out_buf, "outputs");
    }
    let pf = g.t_ptr(StorageClass::Function, tu);
    let target_var = g.m.id();
    g.local(pf, target_var, Some(zero));

    let mut inputs: Vec<Reg> = f.args.iter().map(|(r, _)| *r).collect();
    inputs.sort();
    let stage = match io {
        Some(io) => Some(stage::Stage::new(
            io,
            resource::analyze(
                f,
                io,
                &s.masks.lanes,
                &s.guards,
                s.cooperative,
                &code_values,
            )?,
        )),
        None => None,
    };
    let mut slots: HashMap<(u16, u8), u32> = HashMap::default();
    for u in s.masks.lanes.values() {
        if let LaneUse::SlotWrite { vgpr, lane } | LaneUse::SlotRead { vgpr, lane } = *u {
            slots.entry((vgpr, lane)).or_insert_with(|| {
                let v = g.m.global_var(pu, StorageClass::Private, Some(zero));
                g.m.name(v, &format!("slot_v{vgpr}_{lane}"));
                iface.push(v);
                v
            });
        }
    }
    let mut slots_high = HashMap::default();
    if s.paired {
        for &(vgpr, lane) in slots.keys() {
            let v = g.m.global_var(pu, StorageClass::Private, Some(zero));
            g.m.name(v, &format!("slot_v{vgpr}_{lane}_hi"));
            iface.push(v);
            slots_high.insert((vgpr, lane), v);
        }
    }
    let mut leaves: HashMap<Val, u32> = HashMap::default();
    for u in s.masks.lanes.values() {
        if let LaneUse::WaveOut { leaf, .. } = *u {
            leaves.entry(leaf).or_insert_with(|| {
                let v = g.m.global_var(pu, StorageClass::Private, Some(zero));
                g.m.name(v, &format!("leaf_{}", leaf.0));
                iface.push(v);
                v
            });
        }
    }
    let mut leaves_high: HashMap<Val, u32> = HashMap::default();
    if s.paired {
        for &leaf in leaves.keys() {
            let v = g.m.global_var(pu, StorageClass::Private, Some(zero));
            g.m.name(v, &format!("leaf_{}_hi", leaf.0));
            iface.push(v);
            leaves_high.insert(leaf, v);
        }
    }
    let mut early_counts: HashMap<Val, u32> = HashMap::default();
    for i in f.blocks.iter().flat_map(|b| &b.insts) {
        if s.masks.lanes.get(&i.instr.at) != Some(&LaneUse::EarlyCount) {
            continue;
        }
        if let Some(&Src::Val(mask)) = i.srcs.first().and_then(|w| w.first()) {
            early_counts.entry(mask).or_insert_with(|| {
                let v = g.m.global_var(pu, StorageClass::Private, Some(zero));
                g.m.name(v, &format!("count_{}", mask.0));
                iface.push(v);
                v
            });
        }
    }
    let cooperative_wave = s.cooperative.then(|| {
        let v = g.m.global_var(pu, StorageClass::Private, Some(zero));
        iface.push(v);
        v
    });
    let mut t = Tr {
        f,
        s,
        g,
        vars,
        vars_high,
        half: 0,
        scc_low,
        per_half: false,
        target_var,
        trips: None,
        in_buf,
        out_buf,
        conds: HashMap::default(),
        frames: Vec::new(),
        host,
        stage,
        lane_ifs: 0,
        lane_if_blocks: Vec::new(),
        cur_block: 0,
        barrier_flow: None,
        lds_meetings: if s.split_wave {
            crate::shader::structure::lds_meetings(f, s)
        } else {
            crate::fx::HashSet::default()
        },
        slots,
        slots_high,
        leaves,
        leaves_high,
        early_counts,
        exchange_vars: None,
        mask_exchange: None,
        swizzle_exchange: None,
        sg_id: None,
        subgroup_number: None,
        local_id: None,
        wave_lanes: lanes,
        cooperative_wave,
        extra_iface: Vec::new(),
        shadows: HashMap::default(),
        code_arrays: HashMap::default(),
        code_values,
        code_vars: HashMap::default(),
        clamped: 0,
    };
    let entry = t.g.m.id();
    t.g.label(entry);
    if io.is_some() {
        t.begin_stage()?;
    } else {
        t.load_inputs(&inputs)?;
    }
    t.nodes(&s.tree)?;
    if !t.g.terminated {
        // The console program never gets here: it ends at its `s_endpgm`. A loop left at
        // `LOOP_LIMIT` does, and an `OpUnreachable` reached is undefined (an NVIDIA card spins
        // on it until the context switch times out): the invocation ends as at its end.
        t.node(&Node::Return)?;
    }
    let outputs: Vec<(Reg, bool)> = t.vars.keys().copied().collect();
    let tv = t.g.t_void();
    let fnty = t.g.m.global(Op::TypeFunction, None, &[tv]);
    let main = t.g.m.id();
    // a mesh program's own code is a function the entry point calls, so that the outputs are
    // written after every invocation has returned from it (uniform control flow)
    let mesh = matches!(t.stage.as_ref().map(|s| s.io()), Some(StageIo::Mesh(_)));
    let code = if mesh || s.cooperative {
        t.g.m.id()
    } else {
        main
    };
    let mut words = inst(Op::Function, &[tv, code, 0, fnty]);
    words.extend(std::mem::take(&mut t.g.body));
    // the local variables go right after the entry label
    let lab_len = 2;
    let locals = std::mem::take(&mut t.g.locals);
    words.splice(5 + lab_len..5 + lab_len, locals);
    words.extend(inst(Op::FunctionEnd, &[]));
    t.g.m.add_function(&words);
    if mesh || s.cooperative {
        let lab = t.g.m.id();
        t.g.label(lab);
        if s.cooperative {
            t.cooperative_calls(code, tv)?;
        } else {
            let call = t.g.op(Op::FunctionCall, tv, &[code]);
            t.g.m.name(call, "ran");
        }
        if mesh {
            t.mesh_epilogue()?;
        }
        t.g.term(Op::Return, &[]);
        let mut words = inst(Op::Function, &[tv, main, 0, fnty]);
        words.extend(std::mem::take(&mut t.g.body));
        words.extend(inst(Op::FunctionEnd, &[]));
        t.g.m.add_function(&words);
    }
    *loads = t.g.guarded_loads;
    let mut samplers = Vec::new();
    let mut flags = (false, false, false);
    let mut pointers = Vec::new();
    iface.extend(std::mem::take(&mut t.extra_iface));
    if t.g.wave {
        // the host's active set at a subgroup operation is the set of invocations whose
        // structured flow reached it
        t.g.m.extension("SPV_KHR_maximal_reconvergence");
    }
    match t.stage.take() {
        Some(st) => {
            iface.extend(st.interface());
            samplers = st.res.samplers.clone();
            flags = st.res.flags();
            pointers = st.res.pointers();
            let model = st.model();
            if let Some(mode) = t.g.mode {
                iface.push(mode);
            }
            t.g.m.entry_point(model, main, "main", &iface);
            st.exec_modes(&mut t.g.m, main, rank_width(f, s) != 0, s.paired);
        }
        None => {
            if let Some(mode) = t.g.mode {
                iface.push(mode);
            }
            t.g.m
                .entry_point(ExecutionModel::GLCompute, main, "main", &iface);
            let size = [lanes.unwrap_or(1), 1, 1];
            t.g.m.exec_mode(main, ExecutionMode::LocalSize, &size);
        }
    }
    if t.g.half_rte {
        t.g.m.exec_mode(main, ExecutionMode::RoundingModeRTE, &[16]);
    }
    if t.g.wave {
        t.g.m
            .exec_mode(main, ExecutionMode::MaximallyReconvergesKHR, &[]);
    }
    t.g.m.name(main, "main");
    let words = t.g.m.finish();
    if words.len() > host.max_module_words {
        return Err(SpirvError::TooLarge {
            words: words.len(),
            limit: host.max_module_words,
        });
    }
    Ok((words, inputs, outputs, samplers, flags, pointers, t.clamped))
}

impl Tr<'_> {
    fn var(&self, reg: Reg, mask: bool) -> R<u32> {
        let high = (self.half == 1)
            .then(|| self.vars_high.get(&(reg, mask)))
            .flatten();
        match high.or_else(|| self.vars.get(&(reg, mask))) {
            Some(v) => Ok(*v),
            None => bad("a register has no variable"),
        }
    }

    /// Dword `index` of a probe buffer, in this invocation's run of `stride` dwords.
    fn buf_ptr(&mut self, buf: u32, index: u32, stride: usize) -> u32 {
        let tu = self.g.t_u32();
        let p = self.g.t_ptr(StorageClass::StorageBuffer, tu);
        let zero = self.g.k(0);
        let mut i = self.g.k(index);
        if self.wave_lanes.is_some() {
            let lane = self.local_index();
            let n = self.g.k(stride as u32);
            let base = self.g.ibin(IBin::Mul, lane, n);
            i = self.g.ibin(IBin::Add, base, i);
        }
        self.g.op(Op::AccessChain, p, &[buf, zero, i])
    }

    fn load_inputs(&mut self, inputs: &[Reg]) -> R<()> {
        let args: HashMap<Reg, Val> = self.f.args.iter().copied().collect();
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        for (k, reg) in inputs.iter().enumerate() {
            let val = args[reg];
            if self.s.masks.is_mask(val) {
                let t = self.g.kb(true);
                let v = self.var(*reg, true)?;
                self.g.store(v, t);
            } else {
                let p = self.buf_ptr(self.in_buf, k as u32, inputs.len());
                let x = self.g.load(tu, p);
                let v = self.var(*reg, false)?;
                self.g.store(v, x);
            }
        }
        let _ = tb;
        Ok(())
    }

    fn write_outputs(&mut self) -> R<()> {
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let keys: Vec<(Reg, bool)> = self.vars.keys().copied().collect();
        for (k, (reg, mask)) in keys.into_iter().enumerate() {
            let v = self.var(reg, mask)?;
            let x = if mask {
                let b = self.g.load(tb, v);
                let (one, zero) = (self.g.k(1), self.g.k(0));
                self.g.select(b, one, zero)
            } else {
                self.g.load(tu, v)
            };
            let p = self.buf_ptr(self.out_buf, k as u32, self.vars.len());
            self.g.store(p, x);
        }
        Ok(())
    }

    /// The value of a source operand.
    fn read(&mut self, s: Src) -> R<Opd<Gen>> {
        Ok(match s {
            Src::Val(v) => {
                if self.code_values.has(s) {
                    return bad("a symbolic code address escaped its proven use");
                }
                let reg = self.f.vals[v.0 as usize].reg;
                let mask = self.s.masks.is_mask(v);
                let var = self.var(reg, mask)?;
                if mask {
                    let t = self.g.t_bool();
                    Opd::B(self.g.load(t, var))
                } else {
                    let t = self.g.t_u32();
                    Opd::V(self.g.load(t, var))
                }
            }
            Src::Const(c) => Opd::V(self.g.k(c)),
            Src::Undef => Opd::V(self.g.k(0)),
            Src::CodeLo(_) | Src::CodeHi => {
                return Err(SpirvError::Unsupported(Unsupported {
                    chunk: 9,
                    op: "the program's own address outside a proven PC-relative constant load"
                        .to_string(),
                }))
            }
        })
    }

    fn write(&mut self, reg: Reg, val: Val, mut o: Opd<Gen>) -> R<()> {
        // SCC is one scalar bit, including when a mask ALU produced it. Resolve it
        // before any scalar copy or phi can hide its mask provenance.
        if self.s.cooperative && reg == Reg::Scc && self.s.masks.scc_of.contains_key(&val) {
            let bit = self.mask_bit(&[o]);
            o = Opd::B(self.cooperative_any(bit)?);
        }
        if self.per_half && reg == Reg::Scc && self.s.masks.scc_of.contains_key(&val) {
            // half 0 keeps its bit, half 1 votes over both and the wave
            let low = self.scc_low.expect("a paired program");
            let bit = self.mask_bit(&[o]);
            if self.half == 0 {
                self.g.store(low, bit);
                return Ok(());
            }
            let tb = self.g.t_bool();
            let other = self.g.load(tb, low);
            let both = self.g.bor(other, bit);
            o = Opd::B(self.g.any(both));
        }
        let mask = self.s.masks.is_mask(val);
        let var = self.var(reg, mask)?;
        let x = match (o, mask) {
            (Opd::B(b), true) | (Opd::V(b), false) => b,
            (Opd::V(v), true) => {
                let one = self.g.k(1);
                let t = self.g.t_u32();
                let a = self.g.op(Op::BitwiseAnd, t, &[v, one]);
                let z = self.g.k(0);
                let tb = self.g.t_bool();
                self.g.op(Op::INotEqual, tb, &[a, z])
            }
            (Opd::B(b), false) => {
                let (one, zero) = (self.g.k(1), self.g.k(0));
                self.g.select(b, one, zero)
            }
        };
        self.g.store(var, x);
        if let Some(&keep) = self.early_counts.get(&val) {
            let bit = self.mask_bit(&[if mask { Opd::B(x) } else { Opd::V(x) }]);
            let count = self.wave_count(bit);
            self.g.store(keep, count);
        }
        let high = (self.half == 1)
            .then(|| self.leaves_high.get(&val))
            .flatten();
        if let Some(&keep) = high.or_else(|| self.leaves.get(&val)) {
            let x = if mask {
                let (one, zero) = (self.g.k(1), self.g.k(0));
                self.g.select(x, one, zero)
            } else {
                x
            };
            self.g.store(keep, x);
        }
        Ok(())
    }

    /// `Structured::paired`: whether `i` holds per-lane values or effects, so is emitted
    /// once for each of the two console lanes of the invocation. Scalar code runs once.
    fn runs_per_half(&self, i: &Inst) -> bool {
        self.s.paired
            && !self.paired_lane_read(i)
            && (crate::shader::structure::is_vector(&i.instr)
                || i.dsts
                    .iter()
                    .any(|(r, v)| matches!(r, Reg::V(_)) || self.s.masks.is_mask(*v)))
    }

    /// Writes a phi's constant input: to both lanes' variables in a paired program.
    fn write_both(&mut self, reg: Reg, val: Val, o: Opd<Gen>) -> R<()> {
        self.write(reg, val, o)?;
        if self
            .vars_high
            .contains_key(&(reg, self.s.masks.is_mask(val)))
        {
            self.half = 1;
            let done = self.write(reg, val, o);
            self.half = 0;
            done?;
        }
        Ok(())
    }

    fn code(&mut self, b: usize) -> R<()> {
        self.cur_block = b;
        let f = self.f;
        let blk = &f.blocks[b];
        let halves: Vec<u32> = blk
            .insts
            .iter()
            .map(|i| if self.runs_per_half(i) { 2 } else { 1 })
            .collect();
        // the shadow writes of the instruction before, made once it has written
        let mut shadowed = Vec::new();
        for (k, i, half) in blk
            .insts
            .iter()
            .enumerate()
            .flat_map(|(k, i)| (0..halves[k]).map(move |half| (k, i, half)))
        {
            self.shadow_after(std::mem::take(&mut shadowed))?;
            self.half = half;
            self.per_half = halves[k] == 2;
            self.g.check_size(self.host.max_module_words)?;
            if self.stage.as_ref().is_some_and(|s| s.skip_interpolation(i)) {
                continue;
            }
            if let Some(s) = self.stage.as_mut() {
                s.note(&i.instr);
            }
            shadowed = self.shadow_before(b, k, i)?;
            // Multi-wave cooperation excludes all LDS and device-memory writes. These
            // rendezvous carry no observable communication; outputs rendezvous in the
            // mesh wrapper after every console wave has completed.
            if self.s.cooperative && self.group_lanes()? > 64 && i.instr.name() == "s_barrier" {
                continue;
            }
            if self.s.cooperative
                && matches!(
                    i.instr.enc,
                    crate::shader::gfx10::Enc::Smem
                        | crate::shader::gfx10::Enc::Mubuf
                        | crate::shader::gfx10::Enc::Mtbuf
                        | crate::shader::gfx10::Enc::Mimg
                        | crate::shader::gfx10::Enc::Flat
                        | crate::shader::gfx10::Enc::Ds
                )
            {
                // Console lanes issue memory instructions together. A subgroup half must
                // not read before the other half's preceding memory operation retires.
                let (wg, semantics) = (self.g.k(2), self.g.k(0x948));
                self.g.op0(Op::ControlBarrier, &[wg, wg, semantics]);
            }
            if self.lds_meetings.contains(&(b, k)) {
                // the parts of the console wave meet, as if they ran the accesses together
                self.exchange_barrier();
            }
            if self.code_address(i, b, k)? {
                continue;
            }
            if let Some(values) = self.code_flat_load(i, b, k)? {
                for ((reg, val), value) in i.dsts.iter().zip(values) {
                    self.write(*reg, *val, Opd::V(value))?;
                }
                continue;
            }
            if let Some(values) = self.code_load(i)? {
                for ((reg, val), value) in i.dsts.iter().zip(values) {
                    self.write(*reg, *val, Opd::V(value))?;
                }
                continue;
            }
            if i.srcs
                .iter()
                .flatten()
                .any(|s| matches!(s, Src::CodeLo(_) | Src::CodeHi))
            {
                return Err(SpirvError::Unsupported(Unsupported {
                    chunk: 9,
                    op: format!("the program's own address outside a proven PC-relative constant load: {} at +{:#x}", i.instr.name(), i.instr.at),
                }));
            }
            let lane_use = self.s.masks.lanes.get(&i.instr.at).copied();
            if self.paired_lane_read(i) {
                let value = if i.instr.name() == "v_readfirstlane_b32" {
                    let pred = |t: &mut Self| t.exec_pred_as(b, k, i, true);
                    self.paired_first_lane(i.srcs[0][0], pred)?
                } else {
                    self.paired_read_lane(i.srcs[0][0], i.srcs[1][0])?
                };
                let (reg, val) = i.dsts[0];
                self.write(reg, val, Opd::V(value))?;
                continue;
            }
            if self.s.cooperative
                && i.instr.name() == "v_readfirstlane_b32"
                && matches!(
                    lane_use,
                    Some(LaneUse::Copy | LaneUse::Waterfall | LaneUse::FirstLane)
                )
            {
                let x = self.read(i.srcs[0][0])?;
                let x = self.bits_of(x);
                let pred = self.exec_pred(b, k, i)?;
                let value = self.cooperative_first(x, pred)?;
                let (reg, val) = i.dsts[0];
                self.write(reg, val, Opd::V(value))?;
                continue;
            }
            if self.s.cooperative
                && i.instr.name() == "v_readlane_b32"
                && matches!(
                    lane_use,
                    Some(
                        LaneUse::Copy
                            | LaneUse::ReadHostLane
                            | LaneUse::ReadLane { .. }
                            | LaneUse::ReadLaneDyn
                    )
                )
            {
                let x = self.read(i.srcs[0][0])?;
                let x = self.bits_of(x);
                let lane = self.read(i.srcs[1][0])?;
                let lane = self.bits_of(lane);
                let value = self.cooperative_read(x, lane)?;
                let (reg, val) = i.dsts[0];
                self.write(reg, val, Opd::V(value))?;
                continue;
            }
            match lane_use {
                // a spill slot is one scalar variable per lane used; EXEC does not gate it
                Some(LaneUse::SlotWrite { vgpr, lane }) => {
                    let Some(&Src::Const(_) | &Src::Val(_)) = i.srcs[0].first() else {
                        return bad("a spilled scalar that is not a dword");
                    };
                    // a spilled lane mask is the lane's bit, 0 or 1, in the slot
                    let x = self.read(i.srcs[0][0])?;
                    let x = match x {
                        Opd::V(x) => x,
                        Opd::B(b) => {
                            let (one, zero) = (self.g.k(1), self.g.k(0));
                            self.g.select(b, one, zero)
                        }
                    };
                    let var = self.slot(vgpr, lane);
                    self.g.store(var, x);
                    continue;
                }
                Some(LaneUse::SlotRead { vgpr, lane }) => {
                    let tu = self.g.t_u32();
                    let var = self.slot(vgpr, lane);
                    let x = self.g.load(tu, var);
                    let (reg, val) = i.dsts[0];
                    self.write(reg, val, Opd::V(x))?;
                    continue;
                }
                Some(LaneUse::WaveSkip) => continue,
                Some(
                    u @ (LaneUse::MaskFirst
                    | LaneUse::MaskWord { .. }
                    | LaneUse::ExecMaskWord { .. }),
                ) => {
                    let r = match (u, crate::shader::structure::mask_bitwise(i.instr.name())) {
                        // the lane masks as data of a bitwise operation: each is the word
                        // the invocations make (`ExecMaskWord`) or the ballot of the wave
                        (LaneUse::MaskWord { half } | LaneUse::ExecMaskWord { half }, Some(op)) => {
                            let mut xs = Vec::new();
                            for (j, operand) in i.srcs.iter().enumerate() {
                                let masked =
                                    matches!(operand[0], Src::Val(v) if self.s.masks.is_mask(v));
                                xs.push(if !masked {
                                    let x = self.read(operand[0])?;
                                    self.bits_of(x)
                                } else if matches!(u, LaneUse::ExecMaskWord { .. }) {
                                    let Some(me) = self.lane_index(i.instr.wave32)? else {
                                        return bad("a mask word under lane-wise flow in a vertex or pixel program");
                                    };
                                    let x = self.read(operand[0])?;
                                    let bit = self.mask_bit(&[x]);
                                    self.exec_mask_word(me, bit, half)
                                } else {
                                    self.mask_words_at(i, j, Some(half))?[half as usize]
                                });
                            }
                            match (op, &xs[..]) {
                                ("and", &[a, b]) => self.g.ibin(IBin::And, a, b),
                                ("or", &[a, b]) => self.g.ibin(IBin::Or, a, b),
                                ("xor", &[a, b]) => self.g.ibin(IBin::Xor, a, b),
                                ("or", &[a, b, c]) => {
                                    let ab = self.g.ibin(IBin::Or, a, b);
                                    self.g.ibin(IBin::Or, ab, c)
                                }
                                ("xor", &[a, b, c]) => {
                                    let ab = self.g.ibin(IBin::Xor, a, b);
                                    self.g.ibin(IBin::Xor, ab, c)
                                }
                                // v_and_or_b32: (a & b) | c
                                ("and", &[a, b, c]) => {
                                    let ab = self.g.ibin(IBin::And, a, b);
                                    self.g.ibin(IBin::Or, ab, c)
                                }
                                _ => {
                                    return bad("a bitwise operation on masks of an unknown shape")
                                }
                            }
                        }
                        // under lane-wise flow, the invocations that run it make the word
                        (LaneUse::ExecMaskWord { half }, None) => {
                            let Some(me) = self.lane_index(i.instr.wave32)? else {
                                return bad(
                                    "a mask word under lane-wise flow in a vertex or pixel program",
                                );
                            };
                            let x = self.read(i.srcs[0][0])?;
                            let bit = self.mask_bit(&[x]);
                            self.exec_mask_word(me, bit, half)
                        }
                        (LaneUse::MaskWord { half }, None) => self.mask_words(i)?[half as usize],
                        _ => {
                            let words = self.mask_words(i)?;
                            self.first_mask_bit(words)
                        }
                    };
                    let (reg, val) = i.dsts[0];
                    let pred = self.exec_pred(b, k, i)?;
                    self.guarded(pred, |t| t.write(reg, val, Opd::V(r)))?;
                    continue;
                }
                Some(LaneUse::FirstLane) => {
                    let Some(Opd::V(x)) = i.srcs[0].first().map(|&d| self.read(d)).transpose()?
                    else {
                        return bad("a readfirstlane of something that is not a dword");
                    };
                    let r = self.first_lane_value(b, k, i, x)?;
                    let (reg, val) = i.dsts[0];
                    self.write(reg, val, Opd::V(r))?;
                    continue;
                }
                // every invocation that reached the section takes part: EXEC is all ones
                Some(LaneUse::WaveOut { op, scan, leaf }) => {
                    if self.s.paired {
                        let r = self.paired_reduce(op, scan, leaf);
                        let (reg, val) = i.dsts[0];
                        self.write(reg, val, Opd::V(r))?;
                        continue;
                    }
                    let tu = self.g.t_u32();
                    let x = self.g.load(tu, self.leaves[&leaf]);
                    let ordered = self.s.ordered_reductions.get(&i.instr.at).cloned();
                    let r = if op == WaveOp::FAdd16 {
                        self.half_tree(i, ordered.as_ref(), x)?
                    } else if let Some(tree) =
                        ordered.filter(|_| self.s.exchange.contains(&i.instr.at))
                    {
                        self.exchange_ordered(i, op, &tree, x)?
                    } else if self.s.cooperative || self.s.exchange.contains(&i.instr.at) {
                        self.exchange_group(op, scan, x)?
                    } else if self.s.vote_width != 0 && scan == Scan::Reduce && op.idempotent() {
                        self.half_reduce(op, x)
                    } else {
                        self.g.group_op(op, scan, x)
                    };
                    let (reg, val) = i.dsts[0];
                    self.write(reg, val, Opd::V(r))?;
                    continue;
                }
                _ => {}
            }
            let lane = match lane_use {
                Some(LaneUse::LaneIndex { .. }) => match self.lane_index(i.instr.wave32)? {
                    None if self.is_pixel() && quad_lane_suffices(self.f, i) => {
                        Some(self.pixel_quad_lane())
                    }
                    lane => lane,
                },
                Some(LaneUse::MbcntMask { .. } | LaneUse::ExecMbcnt { .. }) => {
                    self.lane_index(i.instr.wave32)?
                }
                _ => None,
            };
            let mut srcs = Vec::new();
            for s in &i.srcs {
                let mut v = Vec::new();
                for &d in s {
                    v.push(self.read(d)?);
                }
                srcs.push(v);
            }
            if matches!(
                lane_use,
                Some(LaneUse::LaneIndex { .. } | LaneUse::MbcntMask { .. })
            ) {
                let halves = match lane_use {
                    Some(LaneUse::MbcntMask { halves }) => halves,
                    _ => [None; 2],
                };
                for (operand, half) in halves.into_iter().enumerate() {
                    if let Some(half) = half {
                        // Console order, including both host subgroups of a wave64.
                        let words = self.mask_words_at(i, operand, Some(half))?;
                        srcs[operand][0] = Opd::V(words[half as usize]);
                    } else if let Opd::B(bit) = srcs[operand][0] {
                        // The classifier proved every bit of this word identical.
                        let (ones, zero) = (self.g.k(u32::MAX), self.g.k(0));
                        srcs[operand][0] = Opd::V(self.g.select(bit, ones, zero));
                    }
                }
            }
            // `v_div_fmas` reads VCC implicitly: its last source is no lane condition
            if self.s.paired
                && !i.instr.name().starts_with("v_div_fmas")
                && crate::shader::structure::takes_lane_mask(i.instr.name())
            {
                self.paired_lane_condition(i, &mut srcs);
            }
            if let Some(LaneUse::ExecMbcnt { half }) = lane_use {
                let Some(me) = lane else {
                    return bad("a rank in a mask in a vertex or pixel program");
                };
                let bit = self.mask_bit(&srcs[0]);
                srcs[0][0] = Opd::V(self.exec_mask_word(me, bit, half));
            }
            let mut wave = Wave::None;
            if let Some(LaneUse::Quad { sel }) = lane_use {
                let Some(&Opd::V(x)) = srcs.first().and_then(|s| s.first()) else {
                    return bad("a quad operation on something that is not a dword");
                };
                let value = if i.instr.name() == "ds_swizzle_b32" {
                    let active = self.exec_pred_as(b, k, i, self.s.paired)?;
                    self.ds_swizzle(x, i.instr.mem.offset as u16, active, self.s.cooperative)?
                } else {
                    if self.s.cooperative {
                        self.cooperative_quad(x, sel)?
                    } else {
                        self.quad_perm(x, sel)
                    }
                };
                let r = Opd::V(value);
                if i.instr.dpp.is_some() {
                    // the table runs the instruction on the permuted source
                    srcs[0][0] = r;
                    wave = Wave::Source;
                } else {
                    wave = Wave::Result(r);
                }
            }
            let dword = |s: &Vec<Vec<Opd<Gen>>>, k: usize| match s.get(k).and_then(|d| d.first()) {
                Some(&Opd::V(x)) => Some(x),
                _ => None,
            };
            match lane_use {
                Some(LaneUse::Swizzle { offset }) => {
                    let Some(x) = dword(&srcs, 0) else {
                        return bad("a DS swizzle of something that is not a dword");
                    };
                    let active = self.exec_pred_as(b, k, i, self.s.paired)?;
                    wave = Wave::Result(Opd::V(self.ds_swizzle(
                        x,
                        offset,
                        active,
                        self.s.exchange.contains(&i.instr.at),
                    )?));
                }
                Some(LaneUse::RowShift { amount, zero }) => {
                    let Some(x) = dword(&srcs, 0) else {
                        return bad("a DPP row shift of something that is not a dword");
                    };
                    let Some(old) = i
                        .imps
                        .iter()
                        .find(|(r, _)| *r == i.dsts[0].0)
                        .map(|(_, s)| *s)
                    else {
                        return bad("a DPP row shift without its old destination");
                    };
                    let old = self.read(old)?;
                    let old = self.bits_of(old);
                    wave = Wave::Result(Opd::V(if self.s.cooperative {
                        self.cooperative_row(x, old, amount, zero)?
                    } else {
                        self.row_shift(x, old, amount, zero)?
                    }));
                }
                Some(LaneUse::RowShl { amount, zero }) => {
                    let Some(x) = dword(&srcs, 0) else {
                        return bad("a DPP row shift of something that is not a dword");
                    };
                    let Some(old) = i
                        .imps
                        .iter()
                        .find(|(r, _)| *r == i.dsts[0].0)
                        .map(|(_, s)| *s)
                    else {
                        return bad("a DPP row shift without its old destination");
                    };
                    let old = self.read(old)?;
                    let old = self.bits_of(old);
                    wave = Wave::Result(Opd::V(if self.s.cooperative {
                        self.cooperative_row_shl(x, old, amount, zero)?
                    } else {
                        self.row_shl(x, old, amount, zero)?
                    }));
                }
                Some(LaneUse::RowMirror) => {
                    let Some(x) = dword(&srcs, 0) else {
                        return bad("a DPP row mirror of something that is not a dword");
                    };
                    wave = Wave::Result(Opd::V(if self.s.cooperative {
                        self.cooperative_row_mirror(x)?
                    } else {
                        self.row_mirror(x)
                    }));
                }
                Some(LaneUse::MaskDword) => {
                    let bit = self.mask_bit(&srcs[0]);
                    let (ones, zero) = (self.g.k(u32::MAX), self.g.k(0));
                    wave = Wave::Result(Opd::V(self.g.select(bit, ones, zero)));
                }
                Some(LaneUse::BallotCount | LaneUse::FirstSet | LaneUse::Rank) => {
                    let bit = self.mask_bit(&srcs[0]);
                    let bit = self.without_helpers(bit, &i.srcs[0]);
                    let r = if self.s.cooperative
                        || self.s.paired
                        || self.s.exchange.contains(&i.instr.at)
                    {
                        let [lo, hi] = self.mask_words(i)?;
                        match lane_use {
                            Some(LaneUse::FirstSet) => self.first_mask_bit([lo, hi]),
                            Some(LaneUse::BallotCount) => {
                                let lo = self.g.iun(IUn::BitCount, lo);
                                let hi = self.g.iun(IUn::BitCount, hi);
                                self.g.ibin(IBin::Add, lo, hi)
                            }
                            _ => return bad("an unproved cooperative mask rank"),
                        }
                    } else {
                        match lane_use {
                            Some(LaneUse::BallotCount) => self.wave_count(bit),
                            Some(LaneUse::FirstSet) if self.observes_console_lanes() => {
                                self.first_console_key(i.instr.wave32, bit)?
                            }
                            Some(LaneUse::FirstSet) => self.wave_first_bit(bit),
                            _ => {
                                // Wave64: the low count sees only the low 32 lanes, the high
                                // count only the high 32 (the host subgroup is the console
                                // wave, so its lane id is the console lane).
                                let bit = if self.f.wave32 {
                                    bit
                                } else {
                                    let (id, k32) = (self.subgroup_id(), self.g.k(32));
                                    let half = if i.instr.name() == "v_mbcnt_hi_u32_b32" {
                                        self.g.icmp(ICmp::UGe, id, k32)
                                    } else {
                                        self.g.icmp(ICmp::ULt, id, k32)
                                    };
                                    self.g.band(bit, half)
                                };
                                let (Some(x), rank) = (dword(&srcs, 1), self.g.ballot_rank(bit))
                                else {
                                    return bad("a mask count that does not start from a dword");
                                };
                                self.g.ibin(IBin::Add, rank, x)
                            }
                        }
                    };
                    wave = Wave::Result(Opd::V(r));
                }
                Some(u @ (LaneUse::MaskZero { eq } | LaneUse::MasksEqual { eq })) => {
                    let (a, b) = (self.mask_bit(&srcs[0]), self.mask_bit(&srcs[1]));
                    let a = self.without_helpers(a, &i.srcs[0]);
                    let b = self.without_helpers(b, &i.srcs[1]);
                    let same = if self.s.paired {
                        let zero = matches!(u, LaneUse::MaskZero { .. });
                        let mut any = self.g.kb(false);
                        for half in 0..2 {
                            let a = self.half_bit(&i.srcs[0], half)?;
                            let b = self.half_bit(&i.srcs[1], half)?;
                            let differs = if zero {
                                self.g.bor(a, b)
                            } else {
                                self.g.bxor(a, b)
                            };
                            any = self.g.bor(any, differs);
                        }
                        let any = self.g.any(any);
                        self.g.bnot(any)
                    } else if matches!(u, LaneUse::MaskZero { .. }) {
                        // the mask against zero: one operand is a mask, the other all zero
                        let bit = self.g.bor(a, b);
                        let any = if self.s.cooperative {
                            self.cooperative_any(bit)?
                        } else {
                            self.wave_any(bit)
                        };
                        self.g.bnot(any)
                    } else {
                        let ne = self.g.bxor(a, b);
                        if self.s.cooperative {
                            let any = self.cooperative_any(ne)?;
                            self.g.bnot(any)
                        } else if self.s.vote_width != 0 {
                            let any = self.wave_any(ne);
                            self.g.bnot(any)
                        } else {
                            let e = self.g.bnot(ne);
                            self.g.all(e)
                        }
                    };
                    let flag = if eq { same } else { self.g.bnot(same) };
                    wave = Wave::Result(Opd::B(flag));
                }
                Some(LaneUse::ReadHostLane) => {
                    let (Some(x), Some(lane)) = (dword(&srcs, 0), dword(&srcs, 1)) else {
                        return bad("a readlane of something that is not a dword");
                    };
                    let value = if self.observes_console_lanes() {
                        self.read_console_key(i.instr.wave32, x, lane)?
                    } else {
                        let lane = self.wave_host_lane(lane);
                        self.g.shuffle(x, lane)
                    };
                    wave = Wave::Result(Opd::V(value));
                }
                Some(LaneUse::ExecFirst) => {
                    let Some(me) = self.lane_index(i.instr.wave32)? else {
                        return bad("a first lane of a mask in a vertex or pixel program");
                    };
                    let bit = self.mask_bit(&srcs[0]);
                    let first = if self.s.exchange.contains(&i.instr.at) {
                        // the console wave's EXEC through workgroup memory, in console order
                        let words = self.exchange_mask([bit; 2])?;
                        self.first_mask_bit(words)
                    } else {
                        let none = self.g.k(u32::MAX);
                        let mine = self.g.select(bit, me, none);
                        self.g.group_op(WaveOp::UMin, Scan::Reduce, mine)
                    };
                    wave = Wave::Result(Opd::V(first));
                }
                Some(LaneUse::EarlyCount) => {
                    let Some(&Src::Val(mask)) = i.srcs.first().and_then(|w| w.first()) else {
                        return bad("a lane count of something that is not a mask");
                    };
                    let tu = self.g.t_u32();
                    let count = self.g.load(tu, self.early_counts[&mask]);
                    wave = Wave::Result(Opd::V(count));
                }
                // no value: what read it is a `FirstActive` compare
                Some(LaneUse::Unused) => {
                    wave = Wave::Result(Opd::V(self.g.k(0)));
                }
                // the lowest console lane index of the subgroup's invocations whose EXEC bit
                // is set is this one's
                Some(LaneUse::FirstActive) => {
                    let Some(&(_, e)) = i.imps.iter().find(|(r, _)| *r == Reg::ExecLo) else {
                        return bad("a first-lane compare without EXEC");
                    };
                    let Some(me) = self.lane_index(i.instr.wave32)? else {
                        return Err(SpirvError::Unsupported(alu::Unsupported {
                            chunk: 7,
                            op: "the first active lane of a vertex or pixel program".into(),
                        }));
                    };
                    let bit = self.read(e)?;
                    let bit = self.mask_bit(&[bit]);
                    let first = if self.s.paired {
                        let words = self.paired_words(&[e])?;
                        self.first_mask_bit(words)
                    } else if self.s.cooperative || self.s.exchange.contains(&i.instr.at) {
                        // the console wave's mask through workgroup memory, in console order
                        let words = self.exchange_mask([bit; 2])?;
                        self.first_mask_bit(words)
                    } else {
                        let none = self.g.k(u32::MAX);
                        let mine = self.g.select(bit, me, none);
                        self.g.group_op(WaveOp::UMin, Scan::Reduce, mine)
                    };
                    let tb = self.g.t_bool();
                    let is = self.g.op(Op::IEqual, tb, &[me, first]);
                    wave = Wave::Result(Opd::B(self.g.band(is, bit)));
                }
                Some(LaneUse::Gather) if self.s.paired => {
                    // GFX10: a wave64 `ds_bpermute` stays in its 32-lane half
                    let (Some(addr), Some(x)) = (dword(&srcs, 0), dword(&srcs, 1)) else {
                        return bad("a lane gather of something that is not a dword");
                    };
                    let (off, two, mask) = (
                        self.g.k(i.instr.mem.offset as u32),
                        self.g.k(2),
                        self.g.k(31),
                    );
                    let target = self.g.ibin(IBin::Add, addr, off);
                    let target = self.g.ibin(IBin::Shr, target, two);
                    let target = self.g.ibin(IBin::And, target, mask);
                    let x = match self.exec_pred_as(b, k, i, true)? {
                        Some(on) => {
                            let zero = self.g.k(0);
                            self.g.select(on, x, zero)
                        }
                        None => x,
                    };
                    wave = Wave::Result(Opd::V(self.g.shuffle(x, target)));
                }
                Some(LaneUse::Gather) => {
                    let Some(me) = self.lane_index(i.instr.wave32)? else {
                        return bad("a lane gather in a vertex or pixel program");
                    };
                    let (Some(addr), Some(x)) = (dword(&srcs, 0), dword(&srcs, 1)) else {
                        return bad("a lane gather of something that is not a dword");
                    };
                    let width = if i.instr.wave32 { 32 } else { 64 };
                    let tu = self.g.t_u32();
                    let (off, two, mask) = (
                        self.g.k(i.instr.mem.offset as u32),
                        self.g.k(2),
                        self.g.k(width - 1),
                    );
                    let target = self.g.ibin(IBin::Add, addr, off);
                    let target = self.g.ibin(IBin::Shr, target, two);
                    let target = self.g.op(Op::BitwiseAnd, tu, &[target, mask]);
                    let (tb, zero) = (self.g.t_bool(), self.g.k(0));
                    // one lane at a time: that lane's value to the invocations that name it
                    let mut r = zero;
                    for lane in 0..width {
                        let want = self.g.k(lane);
                        let is = self.g.op(Op::IEqual, tb, &[me, want]);
                        let mine = self.g.select(is, x, zero);
                        let value = self.g.group_op(WaveOp::Or, Scan::Reduce, mine);
                        let named = self.g.op(Op::IEqual, tb, &[target, want]);
                        r = self.g.select(named, value, r);
                    }
                    wave = Wave::Result(Opd::V(r));
                }
                Some(LaneUse::WriteLane { lane }) => {
                    let Some(me) = self.lane_index(i.instr.wave32)? else {
                        return bad("a lane write in a vertex or pixel program");
                    };
                    let (reg, _) = i.dsts[0];
                    let Some(&(_, old)) = i.imps.iter().find(|(r, _)| *r == reg) else {
                        return bad("a lane write without the old value of the register");
                    };
                    if self.code_values.has(old) {
                        return bad("a lane write into a register holding a code address");
                    }
                    let (x, old) = (self.read(i.srcs[0][0])?, self.read(old)?);
                    let (x, old) = (self.bits_of(x), self.bits_of(old));
                    let (tb, want) = (self.g.t_bool(), self.g.k(u32::from(lane)));
                    let is = self.g.op(Op::IEqual, tb, &[me, want]);
                    let r = self.g.select(is, x, old);
                    wave = Wave::Result(Opd::V(r));
                }
                Some(LaneUse::WriteLaneDyn) => {
                    let Some(me) = self.lane_index(i.instr.wave32)? else {
                        return bad("a lane write in a vertex or pixel program");
                    };
                    let (reg, _) = i.dsts[0];
                    let Some(&(_, old)) = i.imps.iter().find(|(r, _)| *r == reg) else {
                        return bad("a lane write without the old value of the register");
                    };
                    if self.code_values.has(old) {
                        return bad("a lane write into a register holding a code address");
                    }
                    let Some(n) = dword(&srcs, 1) else {
                        return bad("a lane write at something that is not a dword");
                    };
                    let (x, old) = (self.read(i.srcs[0][0])?, self.read(old)?);
                    let (x, old) = (self.bits_of(x), self.bits_of(old));
                    let mask = self.g.k(if i.instr.wave32 { 31 } else { 63 });
                    let tu = self.g.t_u32();
                    let want = self.g.op(Op::BitwiseAnd, tu, &[n, mask]);
                    // only the lane the index names takes the value; every other lane
                    // keeps the old one, whatever the host subgroup size and through EXEC
                    let tb = self.g.t_bool();
                    let is = self.g.op(Op::IEqual, tb, &[want, me]);
                    let r = self.g.select(is, x, old);
                    wave = Wave::Result(Opd::V(r));
                }
                Some(u @ (LaneUse::ReadLane { .. } | LaneUse::ReadLaneDyn)) => {
                    let Some(x) = dword(&srcs, 0) else {
                        return bad("a readlane of something that is not a dword");
                    };
                    let Some(me) = self.lane_index(i.instr.wave32)? else {
                        return bad("a lane read in a vertex or pixel program");
                    };
                    // the one invocation of the subgroup at that console lane gives its value
                    let want = match u {
                        LaneUse::ReadLane { lane } => self.g.k(u32::from(lane)),
                        _ => {
                            let Some(n) = dword(&srcs, 1) else {
                                return bad("a readlane at something that is not a dword");
                            };
                            let mask = self.g.k(if i.instr.wave32 { 31 } else { 63 });
                            let tu = self.g.t_u32();
                            self.g.op(Op::BitwiseAnd, tu, &[n, mask])
                        }
                    };
                    let (tb, zero) = (self.g.t_bool(), self.g.k(0));
                    let is = self.g.op(Op::IEqual, tb, &[me, want]);
                    let mine = self.g.select(is, x, zero);
                    let r = self.g.group_op(WaveOp::Or, Scan::Reduce, mine);
                    wave = Wave::Result(Opd::V(r));
                }
                _ => {}
            }
            let mut imps = Vec::new();
            for a in &i.imps {
                // the lanes EXEC leaves out of a vector write: a code address there is no number
                if self.code_values.ignores_old(i, a) && self.code_values.has(a.1) {
                    imps.push((a.0, Opd::V(self.g.k(0))));
                    continue;
                }
                // or lanes the code value's own write left out too: they hold the value before
                // it, as the register does there (a code value never writes the register)
                let s = if self.code_values.has(a.1) {
                    self.code_values.old_read(i, a)
                } else {
                    a.1
                };
                imps.push((a.0, self.read(s)?));
            }
            let dst_mask: Vec<bool> = i
                .dsts
                .iter()
                .map(|(_, v)| self.s.masks.is_mask(*v))
                .collect();
            let active = self.exec_pred(b, k, i)?;
            let ctx = Ctx {
                inst: i,
                srcs,
                imps,
                dst_mask,
                active,
                lane,
                wave,
            };
            let res = match self.stage_exec(&ctx, b, k)? {
                Some(r) => r,
                None => alu::exec(&mut self.g, &ctx)?,
            };
            if res.len() != i.dsts.len() {
                return bad("an instruction returned the wrong number of results");
            }
            for ((reg, val), mut o) in i.dsts.iter().zip(res) {
                if self.s.paired
                    && i.instr.enc == crate::shader::gfx10::Enc::Smem
                    && i.instr.name().contains("load")
                {
                    // one console scalar load per wave
                    let x = self.bits_of(o);
                    o = Opd::V(self.g.broadcast_first(x));
                }
                if self.s.cooperative
                    && i.instr.enc == crate::shader::gfx10::Enc::Smem
                    && i.instr.name().contains("load")
                {
                    // A console scalar load executes once, even when coherent memory
                    // changes between the host halves' loads. Elect one complete result.
                    let x = self.bits_of(o);
                    let zero = self.g.k(0);
                    o = Opd::V(self.cooperative_read(x, zero)?);
                }
                self.write(*reg, *val, o)?;
            }
        }
        self.shadow_after(shadowed)?;
        self.half = 0;
        self.per_half = false;
        if let Term::Branch { op, cond, .. } = &blk.term {
            let c = match self.demote_cond(b) {
                Some(c) => c,
                None => self.branch_cond(b, op, cond)?,
            };
            self.conds.insert(b, c);
        }
        // phi inputs that are constants are not in any variable: store them on the edge
        for succ in blk.succs() {
            for phi in &f.blocks[succ].phis {
                for (p, s) in &phi.args {
                    if *p != b {
                        continue;
                    }
                    if self.code_phi(phi.reg, phi.dst, *s)? {
                        continue;
                    }
                    if self.zero_phi_edge(b, phi.dst) {
                        let zero = Opd::V(self.g.k(0));
                        self.write_both(phi.reg, phi.dst, zero)?;
                        self.shadow_clear(phi.reg);
                        continue;
                    }
                    if matches!(s, Src::Const(_)) {
                        let o = self.read(*s)?;
                        self.write_both(phi.reg, phi.dst, o)?;
                        self.shadow_clear(phi.reg);
                    }
                }
            }
        }
        Ok(())
    }

    fn is_pixel(&self) -> bool {
        self.stage
            .as_ref()
            .is_some_and(|s| matches!(s.io(), StageIo::Pixel(_)))
    }

    /// `bit`, a lane's bit of the mask `dwords`, without the host helpers when the mask is
    /// built from the exact EXEC of a pixel program: the console's helper lanes are not in it.
    fn without_helpers(&mut self, bit: u32, dwords: &[Src]) -> u32 {
        let exact = dwords
            .iter()
            .any(|s| self.s.masks.exec_class_of(s) == ExecClass::Exact)
            && dwords.iter().all(|s| {
                matches!(s, Src::Const(0)) || self.s.masks.exec_class_of(s) == ExecClass::Exact
            });
        if !exact || !self.is_pixel() {
            return bit;
        }
        let tb = self.g.t_bool();
        let helper = self.load_builtin(spirv::BuiltIn::HelperInvocation, tb);
        let live = self.g.bnot(helper);
        self.g.band(bit, live)
    }

    /// The lanes EXEC lets run vector instruction `k` of block `b`, as a boolean, when the
    /// instruction needs its guard.
    fn exec_pred(&mut self, b: usize, k: usize, i: &Inst) -> R<Option<u32>> {
        self.exec_pred_as(b, k, i, false)
    }

    /// `exec_pred`; `force` takes the console's EXEC bit of the invocation even where the
    /// instruction needs no guard (the first-lane reads of a subgroup-wide region).
    fn exec_pred_as(&mut self, b: usize, k: usize, i: &Inst, force: bool) -> R<Option<u32>> {
        let original = self.original_exec_pred(b, k, i, force)?;
        if self.s.cooperative
            && crate::shader::structure::is_vector(&i.instr)
            && i.imps.iter().any(|(r, _)| *r == Reg::ExecLo)
        {
            let selected = self.selected_lane();
            Ok(Some(match original {
                Some(p) => self.g.band(p, selected),
                None => selected,
            }))
        } else {
            Ok(original)
        }
    }

    fn original_exec_pred(&mut self, b: usize, k: usize, i: &Inst, force: bool) -> R<Option<u32>> {
        if self.s.guards[b][k] != Guard::Active && !force {
            return Ok(None);
        }
        let Some(&(_, s)) = i.imps.iter().find(|(r, _)| *r == Reg::ExecLo) else {
            return Ok(None);
        };
        // a constant EXEC that names some lanes (`s_mov_b32 exec_lo, 1`): the bit of the
        // invocation's console lane
        let hi = i
            .imps
            .iter()
            .find(|(r, _)| *r == Reg::ExecHi)
            .map(|&(_, h)| h);
        let consts = match (s, hi) {
            (Src::Const(lo), None) if i.instr.wave32 => Some(u64::from(lo)),
            (Src::Const(lo), Some(Src::Const(hi))) => Some(u64::from(hi) << 32 | u64::from(lo)),
            _ => None,
        };
        let all = if i.instr.wave32 {
            u64::from(u32::MAX)
        } else {
            u64::MAX
        };
        if let Some(c) = consts.filter(|&c| c != 0 && c != all) {
            let Some(lane) = self.lane_index(i.instr.wave32)? else {
                return Err(SpirvError::Unsupported(Unsupported {
                    chunk: 7,
                    op: "a constant EXEC of some lanes in a vertex or pixel program".into(),
                }));
            };
            let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
            let (k31, one, zero, k32) = (self.g.k(31), self.g.k(1), self.g.k(0), self.g.k(32));
            let bit = |t: &mut Self, word: u32| {
                let w = t.g.k(word);
                let sh = t.g.op(Op::BitwiseAnd, tu, &[lane, k31]);
                let x = t.g.op(Op::ShiftRightLogical, tu, &[w, sh]);
                t.g.op(Op::BitwiseAnd, tu, &[x, one])
            };
            let mut b = bit(self, c as u32);
            if !i.instr.wave32 {
                let high = bit(self, (c >> 32) as u32);
                let upper = self.g.op(Op::UGreaterThanEqual, tb, &[lane, k32]);
                b = self.g.select(upper, high, b);
            }
            return Ok(Some(self.g.op(Op::INotEqual, tb, &[b, zero])));
        }
        Ok(Some(match self.read(s)? {
            Opd::B(c) => c,
            Opd::V(v) => {
                let z = self.g.k(0);
                let tb = self.g.t_bool();
                self.g.op(Op::INotEqual, tb, &[v, z])
            }
        }))
    }

    /// The lane's bit of a lane mask operand (its dwords are all the lane's bit; zeros
    /// stand for the dwords a wave32 value leaves out).
    fn mask_bit(&mut self, dwords: &[Opd<Gen>]) -> u32 {
        let tb = self.g.t_bool();
        let mut acc: Option<u32> = None;
        for &d in dwords {
            let b = match d {
                Opd::B(b) => b,
                Opd::V(v) => {
                    let (one, zero) = (self.g.k(1), self.g.k(0));
                    let t = self.g.t_u32();
                    let a = self.g.op(Op::BitwiseAnd, t, &[v, one]);
                    self.g.op(Op::INotEqual, tb, &[a, zero])
                }
            };
            acc = Some(match acc {
                Some(a) => self.g.bor(a, b),
                None => b,
            });
        }
        acc.unwrap_or_else(|| self.g.kb(false))
    }

    /// Reassemble both dwords independently: the mask IR repeats the invocation's bit in
    /// each half, but an operand can contain a zero half or two different masks.
    fn mask_words(&mut self, i: &Inst) -> R<[u32; 2]> {
        let half = match self.s.masks.lanes[&i.instr.at] {
            LaneUse::MaskWord { half } => Some(half),
            LaneUse::BallotCount => crate::shader::structure::mask_count_half(
                self.f,
                &self.s.masks,
                i,
                self.s.cooperative || self.s.paired,
            ),
            _ => None,
        };
        self.mask_words_at(i, 0, half)
    }

    fn mask_words_at(&mut self, i: &Inst, operand: usize, half: Option<u8>) -> R<[u32; 2]> {
        let mut bits = [self.g.kb(false); 2];
        let mut uniform_words = [None; 2];
        for (k, src) in i.srcs[operand].iter().enumerate() {
            let half = half.map_or(k, usize::from);
            bits[half] = if self.s.paired {
                self.half_bit(std::slice::from_ref(src), half as u32)?
            } else {
                let x = self.read(*src)?;
                self.mask_bit(&[x])
            };
            // A scalar word proved all-zero/all-one also describes absent lanes. A
            // ballot alone would lose those bits in a partial wave.
            if matches!(src, Src::Val(v) if self.s.masks.uniform.get(v) == Some(&None)) {
                let (ones, zero) = (self.g.k(u32::MAX), self.g.k(0));
                uniform_words[half] = Some(self.g.select(bits[half], ones, zero));
            }
        }
        let mut words = if self.s.paired {
            bits.map(|bit| self.subgroup_word(bit))
        } else if self.s.exchange.contains(&i.instr.at) {
            self.exchange_mask(bits)?
        } else if self.s.vote_width != 0 {
            [self.wave_ballot(bits[0]), self.g.k(0)]
        } else {
            let tu = self.g.t_u32();
            let mut words = [self.g.k(0); 2];
            for k in 0..2 {
                let ballot = self.g.ballot(bits[k]);
                words[k] = self.g.op(Op::CompositeExtract, tu, &[ballot, k as u32]);
            }
            words
        };
        for k in 0..2 {
            if let Some(word) = uniform_words[k] {
                words[k] = word;
            }
        }
        // A wave32 half only ever populates its own 32-bit word, whichever half
        // of the host subgroup it is: the high word stays zero.
        if self.s.vote_width != 0 {
            debug_assert_eq!(words[1], self.g.k(0));
        }
        Ok(words)
    }

    /// The variable of a spill slot, for the console lane the code being emitted runs.
    fn slot(&self, vgpr: u16, lane: u8) -> u32 {
        let high = (self.half == 1)
            .then(|| self.slots_high.get(&(vgpr, lane)))
            .flatten();
        *high.unwrap_or_else(|| &self.slots[&(vgpr, lane)])
    }

    /// `Structured::paired`: whether `i` reads another lane of the wave into a scalar. It
    /// runs once per invocation and reads both halves itself.
    fn paired_lane_read(&self, i: &Inst) -> bool {
        self.s.paired
            && matches!(i.instr.name(), "v_readfirstlane_b32" | "v_readlane_b32")
            && matches!(
                self.s.masks.lanes.get(&i.instr.at),
                Some(
                    LaneUse::Copy
                        | LaneUse::Waterfall
                        | LaneUse::FirstLane
                        | LaneUse::ReadHostLane
                        | LaneUse::ReadLane { .. }
                        | LaneUse::ReadLaneDyn
                )
            )
            && !i.dsts.iter().any(|(_, v)| self.s.masks.is_mask(*v))
            && !i
                .dsts
                .iter()
                .any(|(_, v)| self.code_values.has(Src::Val(*v)))
    }

    /// Runs `f` as console lane `n + 32 * half` of the invocation.
    fn on_half<T>(&mut self, half: u32, f: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
        let old = std::mem::replace(&mut self.half, half);
        let r = f(self);
        self.half = old;
        r
    }

    /// The bit of the mask operand `src` of console lane `n + 32 * half`.
    fn half_bit(&mut self, src: &[Src], half: u32) -> R<u32> {
        self.on_half(half, |t| {
            let mut dwords = Vec::with_capacity(src.len());
            for &s in src {
                dwords.push(t.read(s)?);
            }
            Ok(t.mask_bit(&dwords))
        })
    }

    /// The dword `src` holds in console lane `n + 32 * half`.
    fn half_value(&mut self, src: Src, half: u32) -> R<u32> {
        self.on_half(half, |t| {
            let x = t.read(src)?;
            Ok(t.bits_of(x))
        })
    }

    /// `pred` of the 32 invocations as one dword: bit `n` is host subgroup lane `n`, so the
    /// word of half `h` of a console wave is the ballot of its lanes `n + 32 * h`, in order.
    fn subgroup_word(&mut self, pred: u32) -> u32 {
        let ballot = self.g.ballot(pred);
        let tu = self.g.t_u32();
        self.g.op(Op::CompositeExtract, tu, &[ballot, 0])
    }

    /// The console words of a lane mask, from both lanes of every invocation.
    fn paired_words(&mut self, src: &[Src]) -> R<[u32; 2]> {
        let mut words = [0; 2];
        for (half, word) in words.iter_mut().enumerate() {
            let bit = self.half_bit(src, half as u32)?;
            *word = self.subgroup_word(bit);
        }
        Ok(words)
    }

    /// `v_readfirstlane` on the console wave: the first lane EXEC lets run, of the lower half,
    /// else of the upper, else lane 0. `pred` gives the EXEC bit of the current half.
    fn paired_first_lane(
        &mut self,
        src: Src,
        pred: impl Fn(&mut Self) -> R<Option<u32>>,
    ) -> R<u32> {
        self.paired_first(|t, half| t.half_value(src, half), pred)
    }

    /// `paired_first_lane` of the shadow of register `from`.
    fn paired_first_shadow(&mut self, b: usize, k: usize, i: &Inst, from: Reg) -> R<u32> {
        let read = |t: &mut Self, half| {
            t.on_half(half, |t| {
                let (var, tu) = (t.shadow_var(from), t.g.t_u32());
                Ok(t.g.load(tu, var))
            })
        };
        self.paired_first(read, |t| t.exec_pred_as(b, k, i, true))
    }

    fn paired_first(
        &mut self,
        read: impl Fn(&mut Self, u32) -> R<u32>,
        pred: impl Fn(&mut Self) -> R<Option<u32>>,
    ) -> R<u32> {
        let mut lane = [0; 2];
        let mut any = [0; 2];
        let mut value = [0; 2];
        for half in 0..2 {
            let x = read(self, half)?;
            let e = self.on_half(half, &pred)?;
            let e = e.unwrap_or_else(|| self.g.kb(true));
            let word = self.subgroup_word(e);
            let zero = self.g.k(0);
            let h = half as usize;
            any[h] = self.g.icmp(ICmp::Ne, word, zero);
            let first = self.g.iun(IUn::FindLsb, word);
            lane[h] = self.g.select(any[h], first, zero);
            value[h] = self.g.shuffle(x, lane[h]);
        }
        let upper = self.g.select(any[1], value[1], value[0]);
        Ok(self.g.select(any[0], value[0], upper))
    }

    /// The value of console lane `n + 32 * half` in the reduction or scan of the leaf over
    /// both halves of the wave: the upper half continues from the total of the lower one.
    fn paired_reduce(&mut self, op: WaveOp, scan: Scan, leaf: Val) -> u32 {
        let tu = self.g.t_u32();
        let low = self.g.load(tu, self.leaves[&leaf]);
        let high = self.g.load(tu, self.leaves_high[&leaf]);
        if scan != Scan::Reduce && self.half == 0 {
            return self.g.group_op(op, scan, low);
        }
        let low = self.g.group_op(op, Scan::Reduce, low);
        let high = self.g.group_op(op, scan, high);
        let op = match op {
            WaveOp::IAdd => IBin::Add,
            WaveOp::UMin => IBin::UMin,
            WaveOp::UMax => IBin::UMax,
            WaveOp::SMin => IBin::SMin,
            WaveOp::SMax => IBin::SMax,
            WaveOp::And => IBin::And,
            WaveOp::Or => IBin::Or,
            WaveOp::Xor => IBin::Xor,
            WaveOp::FAdd | WaveOp::FAdd16 | WaveOp::FMin | WaveOp::FMax => {
                unreachable!("the paired gate refuses float reductions")
            }
        };
        self.g.ibin(op, low, high)
    }

    /// The lane condition (the last source of `v_cndmask` and of a carry input) of console
    /// lane `n + 32 * half` is in the mask's word `half`: a mask value holds that lane's bit,
    /// a number (`s_mov_b32 s0, 0xffff0000`) holds it at bit `n`.
    fn paired_lane_condition(&mut self, i: &Inst, srcs: &mut [Vec<Opd<Gen>>]) {
        let (Some(words), Some(src)) = (srcs.last_mut(), i.srcs.last()) else {
            return;
        };
        if words.len() != 2 || src.len() != 2 {
            return;
        }
        words[0] = match words[self.half as usize] {
            Opd::B(b) => Opd::B(b),
            Opd::V(word) => {
                let lane = self.subgroup_id();
                let bit = self.g.ibin(IBin::Shr, word, lane);
                let one = self.g.k(1);
                let bit = self.g.ibin(IBin::And, bit, one);
                let zero = self.g.k(0);
                Opd::B(self.g.icmp(ICmp::Ne, bit, zero))
            }
        };
    }

    /// `v_readlane` on the console wave, whatever EXEC holds. The lane (the low six bits) is a
    /// scalar, so the same in every invocation of the subgroup.
    fn paired_read_lane(&mut self, src: Src, lane: Src) -> R<u32> {
        let low = self.half_value(src, 0)?;
        let high = self.half_value(src, 1)?;
        if let Src::Const(c) = lane {
            let (x, at) = (if c & 32 == 0 { low } else { high }, self.g.k(c & 31));
            return Ok(self.g.shuffle(x, at));
        }
        let n = self.half_value(lane, 0)?;
        let (mask, bit5, zero) = (self.g.k(31), self.g.k(32), self.g.k(0));
        let at = self.g.ibin(IBin::And, n, mask);
        let low = self.g.shuffle(low, at);
        let high = self.g.shuffle(high, at);
        let side = self.g.ibin(IBin::And, n, bit5);
        let side = self.g.icmp(ICmp::Ne, side, zero);
        Ok(self.g.select(side, high, low))
    }

    fn first_mask_bit(&mut self, [lo, hi]: [u32; 2]) -> u32 {
        let low = self.g.iun(IUn::FindLsb, lo);
        let high = self.g.iun(IUn::FindLsb, hi);
        let (zero, thirty_two, absent) = (self.g.k(0), self.g.k(32), self.g.k(u32::MAX));
        let upper = self.g.ibin(IBin::Add, high, thirty_two);
        let has_high = self.g.icmp(ICmp::Ne, hi, zero);
        let upper = self.g.select(has_high, upper, absent);
        let has_low = self.g.icmp(ICmp::Ne, lo, zero);
        self.g.select(has_low, low, upper)
    }

    /// The word of console half `half` of a mask no lane outside the current EXEC is in, under
    /// lane-wise flow: the invocations that run the instruction each set their own console bit.
    fn exec_mask_word(&mut self, me: u32, bit: u32, half: u8) -> u32 {
        let (five, low) = (self.g.k(5), self.g.k(31));
        let mine = self.g.ibin(IBin::Shr, me, five);
        let want = self.g.k(u32::from(half));
        let here = self.g.icmp(ICmp::Eq, mine, want);
        let bit = self.g.band(bit, here);
        let at = self.g.ibin(IBin::And, me, low);
        let one = self.g.k(1);
        let flag = self.g.ibin(IBin::Shl, one, at);
        let zero = self.g.k(0);
        let flag = self.g.select(bit, flag, zero);
        self.g.group_op(WaveOp::Or, Scan::Reduce, flag)
    }

    /// A program with `v_mbcnt` can tell console lanes apart, and Vulkan does not map them
    /// to subgroup lanes in order: its `s_ff1` / `v_readlane` pairs must elect the lowest
    /// console lane, not the lowest host lane.
    fn observes_console_lanes(&self) -> bool {
        (self.s.masks.lanes.values()).any(|u| matches!(u, LaneUse::LaneIndex { .. }))
    }

    /// The lowest console index among the subgroup's invocations whose `bit` is set, as a
    /// key only `read_console_key` reads (-1 when none is). The host subgroup is the console
    /// wave here, as for a constant `v_readlane`.
    fn first_console_key(&mut self, wave32: bool, bit: u32) -> R<u32> {
        if self.lane_index(wave32)?.is_none() {
            return bad("a first lane read in a vertex or pixel program");
        }
        let me = self.console_index();
        let none = self.g.k(u32::MAX);
        let mine = self.g.select(bit, me, none);
        Ok(self.g.group_op(WaveOp::UMin, Scan::Reduce, mine))
    }

    /// `x` of the invocation `key` elected. The console reads the wave's last lane after an
    /// empty mask (-1 masked to the lane field).
    fn read_console_key(&mut self, wave32: bool, x: u32, key: u32) -> R<u32> {
        if self.lane_index(wave32)?.is_none() {
            return bad("a first lane read in a vertex or pixel program");
        }
        let me = self.console_index();
        let last = self.g.k(if wave32 { 31 } else { 63 });
        let own_last = self.g.ibin(IBin::Or, me, last);
        let none = self.g.k(u32::MAX);
        let empty = self.g.icmp(ICmp::Eq, key, none);
        let target = self.g.select(empty, own_last, key);
        let is = self.g.icmp(ICmp::Eq, me, target);
        let zero = self.g.k(0);
        let mine = self.g.select(is, x, zero);
        Ok(self.g.group_op(WaveOp::Or, Scan::Reduce, mine))
    }

    /// Collect a console wave mask through workgroup memory. Vulkan gives no mapping from local
    /// indices to subgroup lanes: insert each bit at its console index instead of assuming
    /// two ballots happen to be the low and high halves. The caller proves converged flow.
    fn exchange_mask(&mut self, bits: [u32; 2]) -> R<[u32; 2]> {
        let lanes = match self.stage.as_ref().map(|s| s.io()) {
            Some(StageIo::Compute(c)) => c.group.iter().product(),
            Some(StageIo::Mesh(m)) => m.group_lanes,
            Some(_) => return bad("a mask exchange outside compute or mesh"),
            None => self.wave_lanes.ok_or_else(|| {
                SpirvError::Malformed("a mask exchange in a probe of one lane".into())
            })?,
        };
        let tu = self.g.t_u32();
        let array = match self.mask_exchange {
            Some(v) => v,
            None => {
                let width = if self.f.wave32 { 32 } else { 64 };
                let count = self.g.k(if self.s.cooperative {
                    2
                } else {
                    2 * lanes.div_ceil(width)
                });
                let arr = self.g.m.fresh_array(tu, count);
                let ptr = self.g.t_ptr(StorageClass::Workgroup, arr);
                let v = self.g.m.global_var(ptr, StorageClass::Workgroup, None);
                self.g.m.name(v, "wave_mask");
                match self.stage.as_mut() {
                    Some(s) => s.vars.push(v),
                    None => self.extra_iface.push(v),
                }
                self.mask_exchange = Some(v);
                v
            }
        };
        let index = self.console_index();
        let (zero, one, five, six, mask) = (
            self.g.k(0),
            self.g.k(1),
            self.g.k(5),
            self.g.k(6),
            self.g.k(31),
        );
        let wave_shift = if self.f.wave32 { five } else { six };
        let wave = self.g.ibin(IBin::Shr, index, wave_shift);
        let base = if self.s.cooperative {
            zero
        } else {
            self.g.ibin(IBin::Shl, wave, one)
        };
        let upper = self.g.ibin(IBin::Add, base, one);
        let ptr = self.g.t_ptr(StorageClass::Workgroup, tu);
        let low_at = self.g.op(Op::AccessChain, ptr, &[array, base]);
        let high_at = self.g.op(Op::AccessChain, ptr, &[array, upper]);
        let lane = self.g.ibin(IBin::And, index, mask);
        let half = self.g.ibin(IBin::Shr, index, five);
        let half = self.g.ibin(IBin::And, half, one);
        let low_half = if self.f.wave32 {
            self.g.kb(true)
        } else {
            self.g.icmp(ICmp::Eq, half, zero)
        };
        let high_half = self.g.bnot(low_half);
        let low_bit = self.g.band(low_half, bits[0]);
        let high_bit = self.g.band(high_half, bits[1]);
        let mut bit = self.g.bor(low_bit, high_bit);
        if self.s.cooperative {
            let selected = self.selected_lane();
            bit = self.g.band(bit, selected);
        }
        let value = self.g.ibin(IBin::Shl, one, lane);
        let value = self.g.select(bit, value, zero);
        let slot = self.g.select(low_half, base, upper);
        let at = self.g.op(Op::AccessChain, ptr, &[array, slot]);
        // Lane zero initializes both words, including an unlaunched upper half.
        let mask63 = self.g.k(if self.f.wave32 { 31 } else { 63 });
        let console_lane = self.g.ibin(IBin::And, index, mask63);
        let mut leader = self.g.icmp(ICmp::Eq, console_lane, zero);
        if self.s.cooperative {
            let selected = self.selected_lane();
            leader = self.g.band(leader, selected);
        }
        let (wg, semantics) = (self.g.k(2), self.g.k(0x108));
        self.guarded(Some(leader), |t| {
            t.g.store(low_at, zero);
            t.g.store(high_at, zero);
            Ok(())
        })?;
        self.g.op0(Op::ControlBarrier, &[wg, wg, semantics]);
        self.g.op(Op::AtomicOr, tu, &[at, wg, zero, value]);
        self.g.op0(Op::ControlBarrier, &[wg, wg, semantics]);
        let words = [self.g.load(tu, low_at), self.g.load(tu, high_at)];
        // All readers finish before a later exchange reuses the bounded array.
        self.g.op0(Op::ControlBarrier, &[wg, wg, semantics]);
        Ok(words)
    }

    /// Read numeric values and symbolic code offsets with the same EXEC and pixel
    /// helper policy. The latter must not bypass the ordinary first-lane checks.
    fn first_lane_value(&mut self, b: usize, k: usize, i: &Inst, x: u32) -> R<u32> {
        if self.s.paired {
            // only a code offset comes here, the same in every lane (`code_address`)
            return Ok(x);
        }
        if self.s.cooperative {
            let pred = self.exec_pred(b, k, i)?;
            return self.cooperative_first(x, pred);
        }
        if self.s.exchange.contains(&i.instr.at) {
            let pred = self.exec_pred(b, k, i)?;
            return self.wave_first_lane(x, pred);
        }
        // Inside a subgroup-wide region the host runs invocations the console's
        // EXEC leaves out: the first lane is the first whose EXEC bit is set.
        let wide = self.s.wide_region.contains(&b);
        let mut pred = self.exec_pred_as(b, k, i, wide)?;
        // Exact lanes exclude the host helpers; WQM ones keep them (the host
        // declares MaximallyReconvergesKHR); unproved state is refused.
        let exact = if self.is_pixel() {
            let class = i
                .imps
                .iter()
                .find(|(r, _)| *r == Reg::ExecLo)
                .map_or(ExecClass::Unknown, |(_, s)| self.s.masks.exec_class_of(s));
            if class == ExecClass::Unknown && self.s.masks.has_wqm {
                return Err(SpirvError::Unsupported(Unsupported {
                    chunk: 7,
                    op: format!(
                        "readfirstlane in a pixel program with unproved WQM state \
                         (at +{:#x})",
                        i.instr.at
                    ),
                }));
            }
            class != ExecClass::Wqm
        } else {
            false
        };
        if exact {
            let tb = self.g.t_bool();
            let helper = self.load_builtin(spirv::BuiltIn::HelperInvocation, tb);
            let live = self.g.bnot(helper);
            pred = Some(match pred {
                Some(e) => self.g.band(e, live),
                None => live,
            });
        }
        Ok(self.subgroup_first(x, pred))
    }

    /// Ballot word for this invocation's own 32-lane console wave. Selecting a
    /// word also keeps an empty half empty when the other half has active lanes.
    fn wave_ballot(&mut self, pred: u32) -> u32 {
        let ballot = self.g.ballot(pred);
        let (id, five) = (self.subgroup_id(), self.g.k(5));
        let word = self.g.ibin(IBin::Shr, id, five);
        let tu = self.g.t_u32();
        self.g.op(Op::VectorExtractDynamic, tu, &[ballot, word])
    }

    /// The reduction of `x` over this invocation's own 32-lane console wave, for an
    /// idempotent `op` (`scan` Reduce): five shuffle steps whose xor offset stays inside
    /// the half, so the other half of the host subgroup never contributes. A shuffle
    /// from an inactive lane (a partly filled subgroup, helper lanes) is undefined, so
    /// the partner counts only when its bit is set in the ballot of the active lanes;
    /// otherwise `x` stays, which an idempotent `op` does not mind.
    /// A half-float reduction as the console adds it, lane by lane along `tree`: through
    /// shared memory on a narrower subgroup, else from each console lane of this one.
    fn half_tree(&mut self, i: &Inst, tree: Option<&OrderedReduction>, x: u32) -> R<u32> {
        let Some(tree) = tree else {
            return bad("a half reduction whose tree is not proved");
        };
        if self.s.exchange.contains(&i.instr.at) {
            return self.exchange_ordered(i, WaveOp::FAdd16, tree, x);
        }
        if self.s.cooperative || self.s.vote_width != 0 {
            return bad("a half reduction across two host subgroups");
        }
        let Some(me) = self.lane_index(false)? else {
            return bad("a lane read in a vertex or pixel program");
        };
        let mut values: Vec<u32> = Vec::with_capacity(tree.nodes.len());
        let mut lanes: HashMap<u8, u32> = HashMap::default();
        for node in &tree.nodes {
            let value = match *node {
                OrderedNode::Lane(lane) => match lanes.get(&lane) {
                    Some(&v) => v,
                    None => {
                        let want = self.g.k(u32::from(lane));
                        let (tb, zero) = (self.g.t_bool(), self.g.k(0));
                        let is = self.g.op(Op::IEqual, tb, &[me, want]);
                        let mine = self.g.select(is, x, zero);
                        let v = self.g.group_op(WaveOp::Or, Scan::Reduce, mine);
                        lanes.insert(lane, v);
                        v
                    }
                },
                OrderedNode::Constant(c) => self.g.k(c),
                OrderedNode::Apply(a, b) => self.half_add(i, values[a], values[b]),
            };
            values.push(value);
        }
        Ok(values[tree.root])
    }

    fn half_add(&mut self, i: &Inst, x: u32, y: u32) -> u32 {
        let ctx = Ctx {
            inst: i,
            srcs: Vec::new(),
            imps: Vec::new(),
            dst_mask: Vec::new(),
            active: None,
            lane: None,
            wave: Wave::None,
        };
        alu::half_add(&mut self.g, &ctx, x, y)
    }

    fn half_reduce(&mut self, op: WaveOp, x: u32) -> u32 {
        let id = self.subgroup_id();
        let t = self.g.kb(true);
        let active = self.wave_ballot(t);
        let one = self.g.k(1);
        let mut x = x;
        for k in [1u32, 2, 4, 8, 16] {
            let kk = self.g.k(k);
            let lane = self.g.ibin(IBin::Xor, id, kk);
            let shuffled = self.g.shuffle(x, lane);
            let low = self.g.k(31);
            let bit = self.g.ibin(IBin::And, lane, low);
            let word = self.g.ibin(IBin::Shr, active, bit);
            let word = self.g.ibin(IBin::And, word, one);
            let zero = self.g.k(0);
            let live = self.g.icmp(ICmp::Ne, word, zero);
            let other = self.g.select(live, shuffled, x);
            let g = &mut self.g;
            x = match op {
                WaveOp::UMin => g.ibin(IBin::UMin, x, other),
                WaveOp::UMax => g.ibin(IBin::UMax, x, other),
                WaveOp::SMin => g.ibin(IBin::SMin, x, other),
                WaveOp::SMax => g.ibin(IBin::SMax, x, other),
                WaveOp::And => g.ibin(IBin::And, x, other),
                WaveOp::Or => g.ibin(IBin::Or, x, other),
                WaveOp::FMin => {
                    let t = g.t_f32();
                    let a = g.as_f32(x);
                    let b = g.as_f32(other);
                    let r = g.ext(t, GL::FMin, &[a, b]);
                    g.as_bits(r)
                }
                WaveOp::FMax => {
                    let t = g.t_f32();
                    let a = g.as_f32(x);
                    let b = g.as_f32(other);
                    let r = g.ext(t, GL::FMax, &[a, b]);
                    g.as_bits(r)
                }
                _ => unreachable!("a non-idempotent half reduce"),
            };
        }
        x
    }

    fn wave_any(&mut self, pred: u32) -> u32 {
        if self.s.vote_width == 0 {
            return self.g.any(pred);
        }
        let (word, zero) = (self.wave_ballot(pred), self.g.k(0));
        self.g.icmp(ICmp::Ne, word, zero)
    }

    fn wave_count(&mut self, pred: u32) -> u32 {
        if self.s.vote_width == 0 {
            return self.g.ballot_count(pred);
        }
        let word = self.wave_ballot(pred);
        self.g.iun(IUn::BitCount, word)
    }

    /// A console-relative first bit, including -1 for an empty mask.
    fn wave_first_bit(&mut self, pred: u32) -> u32 {
        if self.s.vote_width == 0 {
            return self.g.ballot_first(pred);
        }
        let word = self.wave_ballot(pred);
        self.g.iun(IUn::FindLsb, word)
    }

    /// Convert a relative lane back to a host lane, without crossing its wave.
    fn wave_host_lane(&mut self, lane: u32) -> u32 {
        if self.s.vote_width == 0 {
            return lane;
        }
        let (id, mask, low) = (self.subgroup_id(), self.g.k(!31), self.g.k(31));
        let base = self.g.ibin(IBin::And, id, mask);
        let lane = self.g.ibin(IBin::And, lane, low);
        self.g.ibin(IBin::Or, base, lane)
    }

    /// A first-lane read within one host subgroup. An empty EXEC uses a valid
    /// shuffle lane; consumers of a bounded address must also bound their load index.
    fn subgroup_first(&mut self, x: u32, pred: Option<u32>) -> u32 {
        if self.s.vote_width != 0 {
            // Even when EXEC is empty, the fallback must be a participating lane
            // of this half. Lane zero (or the other half's first lane) may be absent.
            let active = self.g.kb(true);
            let fallback = self.wave_first_bit(active);
            let relative = match pred {
                Some(e) => {
                    let first = self.wave_first_bit(e);
                    let absent = self.g.k(u32::MAX);
                    let any = self.g.icmp(ICmp::Ne, first, absent);
                    self.g.select(any, first, fallback)
                }
                None => fallback,
            };
            let lane = self.wave_host_lane(relative);
            return self.g.shuffle(x, lane);
        }
        match pred {
            Some(e) => {
                let any = self.g.any(e);
                let lane = self.g.ballot_first(e);
                let zero = self.g.k(0);
                let lane = self.g.select(any, lane, zero);
                let shuffled = self.g.shuffle(x, lane);
                let first = self.g.broadcast_first(x);
                self.g.select(any, shuffled, first)
            }
            None => self.g.broadcast_first(x),
        }
    }

    /// The value `x` has in the first lane of this invocation's console wave64 that `pred`
    /// lets run (lane 0 when none does), through workgroup memory: the lane is
    /// `LocalInvocationIndex % 64`, so nothing depends on how the host forms its subgroups.
    /// The whole workgroup must get here (`structure::wave_exchanges`).
    fn wave_first_lane(&mut self, x: u32, pred: Option<u32>) -> R<u32> {
        if self.s.cooperative {
            return self.cooperative_first(x, pred);
        }
        let lanes = match self.stage.as_ref().map(|s| s.io()) {
            Some(StageIo::Compute(c)) => c.group.iter().product(),
            Some(StageIo::Mesh(m)) => m.group_lanes,
            Some(_) => return bad("a lane exchange outside a compute or mesh program"),
            None => match self.wave_lanes {
                Some(n) => n,
                None => return bad("a lane exchange in a probe of one lane"),
            },
        };
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let [keys, values] = match self.exchange_vars {
            Some(v) => v,
            None => {
                let n = self.g.k(lanes.div_ceil(64));
                let arr = self.g.m.global(Op::TypeArray, None, &[tu, n]);
                let ptr = self.g.t_ptr(StorageClass::Workgroup, arr);
                let v = ["wave_first_key", "wave_first_value"].map(|name| {
                    let v = self.g.m.global_var(ptr, StorageClass::Workgroup, None);
                    self.g.m.name(v, name);
                    match self.stage.as_mut() {
                        Some(s) => s.vars.push(v),
                        None => self.extra_iface.push(v),
                    }
                    v
                });
                self.exchange_vars = Some(v);
                v
            }
        };
        let index = self.console_index();
        let (zero, six, low) = (self.g.k(0), self.g.k(6), self.g.k(63));
        let lane = self.g.op(Op::BitwiseAnd, tu, &[index, low]);
        let wave = self.g.op(Op::ShiftRightLogical, tu, &[index, six]);
        let pw = self.g.t_ptr(StorageClass::Workgroup, tu);
        let key_at = self.g.op(Op::AccessChain, pw, &[keys, wave]);
        let value_at = self.g.op(Op::AccessChain, pw, &[values, wave]);
        // a running lane's key is its number; lane 0, running or not, offers 64 at least, so
        // that it wins when no lane runs
        let is_zero = self.g.op(Op::IEqual, tb, &[lane, zero]);
        let (fallback, never) = (self.g.k(64), self.g.k(u32::MAX));
        let idle = self.g.select(is_zero, fallback, never);
        let key = match pred {
            Some(p) => self.g.select(p, lane, idle),
            None => lane,
        };
        // Execution Workgroup, Memory Workgroup, AcquireRelease | WorkgroupMemory
        let (wg, sem) = (self.g.k(2), self.g.k(0x108));
        self.guarded(Some(is_zero), |t| {
            t.g.store(key_at, key);
            Ok(())
        })?;
        self.g.op0(Op::ControlBarrier, &[wg, wg, sem]);
        let other = self.g.bnot(is_zero);
        self.guarded(Some(other), |t| {
            // Scope Workgroup, relaxed: the barriers order the phases
            let _ = t.g.op(Op::AtomicUMin, tu, &[key_at, wg, zero, key]);
            Ok(())
        })?;
        self.g.op0(Op::ControlBarrier, &[wg, wg, sem]);
        let first = self.g.load(tu, key_at);
        let wins = self.g.op(Op::IEqual, tb, &[first, key]);
        self.guarded(Some(wins), |t| {
            t.g.store(value_at, x);
            Ok(())
        })?;
        self.g.op0(Op::ControlBarrier, &[wg, wg, sem]);
        let value = self.g.load(tu, value_at);
        self.g.op0(Op::ControlBarrier, &[wg, wg, sem]);
        Ok(value)
    }

    /// True when the branch of block `b` is taken.
    fn branch_cond(&mut self, b: usize, op: &str, cond: &[(Reg, Src)]) -> R<u32> {
        let tb = self.g.t_bool();
        // every invocation enters: the branch skips to its join and is never taken
        if let Some(Some(BranchKind::Enter(_))) = self.s.branches.get(b) {
            return Ok(self.g.kb(false));
        }
        if let Some(Some(k @ (BranchKind::Lane(t) | BranchKind::Wave(t) | BranchKind::Quad(t)))) =
            self.s.branches.get(b)
        {
            let o = self.read(Src::Val(t.vals[0]))?;
            let mut bit = match o {
                Opd::B(c) => c,
                Opd::V(v) => {
                    let z = self.g.k(0);
                    self.g.op(Op::INotEqual, tb, &[v, z])
                }
            };
            if self.s.cooperative || self.s.paired {
                for &v in &t.vals[1..] {
                    let operand = self.read(Src::Val(v))?;
                    let next = self.mask_bit(&[operand]);
                    bit = self.g.bor(bit, next);
                }
            }
            if self.s.paired {
                self.half = 1;
                for &v in &t.vals {
                    let operand = self.read(Src::Val(v))?;
                    let next = self.mask_bit(&[operand]);
                    bit = self.g.bor(bit, next);
                }
                self.half = 0;
                // the wave goes in when any lane of either half does
                bit = self.g.any(bit);
            } else if matches!(k, BranchKind::Quad(_)) {
                // the host subgroup goes in when any invocation does
                bit = self.g.any(bit);
            } else if matches!(k, BranchKind::Wave(_)) {
                // the wave goes in when any lane does
                bit = if self.s.exchange.contains(&self.f.blocks[b].at) {
                    // Select the first set bit's 1, or lane zero's 0 for an empty mask.
                    // Unlike a subgroup Any this includes both halves of the console wave.
                    let (one, zero) = (self.g.k(1), self.g.k(0));
                    let x = self.g.select(bit, one, zero);
                    let vote = self.wave_first_lane(x, Some(bit))?;
                    self.g.op(Op::INotEqual, tb, &[vote, zero])
                } else {
                    self.wave_any(bit)
                };
            }
            return Ok(if t.taken_when_set {
                bit
            } else {
                self.g.bnot(bit)
            });
        }
        let mut nz: Option<u32> = None;
        for (_, s) in cond {
            let o = self.read(*s)?;
            let c = match o {
                Opd::B(c) => c,
                Opd::V(v) => {
                    let z = self.g.k(0);
                    self.g.op(Op::INotEqual, tb, &[v, z])
                }
            };
            nz = Some(match nz {
                Some(a) => self.g.bor(a, c),
                None => c,
            });
        }
        let Some(nz) = nz else {
            return Ok(self.g.kb(false));
        };
        let set = matches!(
            op,
            "s_cbranch_scc1" | "s_cbranch_vccnz" | "s_cbranch_execnz"
        );
        Ok(if set { nz } else { self.g.bnot(nz) })
    }

    fn nodes(&mut self, ns: &[Node]) -> R<()> {
        for n in ns {
            self.node(n)?;
        }
        Ok(())
    }

    /// A one-trip (`Block`) or looping (`Loop`) construct: `OpLoopMerge` with a continue block
    /// that goes back to the header; a loop's also leaves after `LOOP_LIMIT` trips.
    fn construct(
        &mut self,
        target: Target,
        body: &[Node],
        forwards: &[Target],
        looping: bool,
    ) -> R<()> {
        let (hdr, body_l, cont, merge) =
            (self.g.m.id(), self.g.m.id(), self.g.m.id(), self.g.m.id());
        // The invocation's trip counter, shared by all its loops (see `LOOP_LIMIT`).
        let trips = looping.then(|| self.trips_var());
        self.g.branch(hdr);
        self.g.label(hdr);
        // A loop is never unrolled: a host's complete unroll of a huge loop can crash its
        // compiler (SIGSEGV in libnvidia-gpucomp on RTX 2070).
        let control = if looping { LOOP_CONTROL_DONT_UNROLL } else { 0 };
        self.g.op0(Op::LoopMerge, &[merge, cont, control]);
        self.g.term(Op::Branch, &[body_l]);
        self.g.label(body_l);
        let body_start = self.g.body.len();
        self.frames.push(Frame {
            target,
            merge,
            cont,
        });
        let r = self.nodes(body);
        self.frames.pop();
        r?;
        if !self.g.terminated {
            // a Block falls to its merge; a Loop never ends without a `Br`
            self.g.branch(if looping { cont } else { merge });
        }
        self.g.label(cont);
        match trips {
            Some(v) => {
                let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
                let n = self.g.load(tu, v);
                let cost = ((self.g.body.len() - body_start) / LOOP_COST_WORDS).max(1);
                let one = self.g.k(u32::try_from(cost).unwrap_or(LOOP_LIMIT));
                let n = self.g.op(Op::IAdd, tu, &[n, one]);
                self.g.store(v, n);
                let limit = self.g.k(LOOP_LIMIT);
                let again = self.g.op(Op::ULessThan, tb, &[n, limit]);
                self.g.term(Op::BranchConditional, &[again, hdr, merge]);
            }
            None => self.g.branch(hdr),
        }
        self.g.label(merge);
        self.forward(forwards)
    }

    /// After a construct's merge: the multi-level `Br`s that left through it go on. The
    /// `target` variable is 0 or the code of one of `forwards` here (structure gives each
    /// crossed construct every `Br` that crosses it), so one test per destination is
    /// enough: the parent's own target is consumed, any other goes on to the parent's
    /// merge. A test per target, repeated at every level, made huge modules.
    fn forward(&mut self, forwards: &[Target]) -> R<()> {
        if forwards.is_empty() {
            return Ok(());
        }
        let Some(parent) = self.frames.last() else {
            return bad("a forwarded branch has no enclosing construct");
        };
        let (pmerge, pcont, ptarget) = (parent.merge, parent.cont, parent.target);
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let cur = self.g.load(tu, self.target_var);
        if forwards.contains(&ptarget) {
            let code = self.g.k(target_code(ptarget));
            let c = self.g.op(Op::IEqual, tb, &[cur, code]);
            let (then, next) = (self.g.m.id(), self.g.m.id());
            self.g.op0(Op::SelectionMerge, &[next, 0]);
            self.g.term(Op::BranchConditional, &[c, then, next]);
            self.g.label(then);
            let z = self.g.k(0);
            self.g.store(self.target_var, z);
            self.g.branch(if ptarget.kind == BrKind::Continue {
                pcont
            } else {
                pmerge
            });
            self.g.label(next);
        }
        if forwards.iter().any(|&t| t != ptarget) {
            let z = self.g.k(0);
            let c = self.g.op(Op::INotEqual, tb, &[cur, z]);
            let (then, next) = (self.g.m.id(), self.g.m.id());
            self.g.op0(Op::SelectionMerge, &[next, 0]);
            self.g.term(Op::BranchConditional, &[c, then, next]);
            self.g.label(then);
            self.g.branch(pmerge);
            self.g.label(next);
        }
        Ok(())
    }

    /// The invocation's trip counter (see `LOOP_LIMIT`): a function variable starting at 0,
    /// made at the first loop.
    fn trips_var(&mut self) -> u32 {
        if let Some(v) = self.trips {
            return v;
        }
        let tu = self.g.t_u32();
        let pf = self.g.t_ptr(StorageClass::Function, tu);
        let z = self.g.k(0);
        let v = self.g.m.id();
        self.g.locals.extend(inst(
            Op::Variable,
            &[pf, v, StorageClass::Function as u32, z],
        ));
        self.trips = Some(v);
        v
    }

    fn node(&mut self, n: &Node) -> R<()> {
        match n {
            Node::Code(b) => self.code(*b),
            Node::Block {
                label,
                body,
                forwards,
            } => self.construct(
                Target {
                    block: *label,
                    kind: BrKind::Exit,
                },
                body,
                forwards,
                false,
            ),
            Node::Loop {
                label,
                body,
                forwards,
            } => self.construct(
                Target {
                    block: *label,
                    kind: BrKind::Continue,
                },
                body,
                forwards,
                true,
            ),
            Node::If { head, taken, fall } => {
                let Some(&c) = self.conds.get(head) else {
                    return bad("an If without the condition of its block");
                };
                let (t, e, merge) = (self.g.m.id(), self.g.m.id(), self.g.m.id());
                self.g.op0(Op::SelectionMerge, &[merge, 0]);
                self.g.term(Op::BranchConditional, &[c, t, e]);
                let lane = matches!(self.s.branches.get(*head), Some(Some(BranchKind::Lane(_))));
                self.lane_ifs += u32::from(lane);
                if lane {
                    self.lane_if_blocks.push(*head);
                }
                for (l, arm) in [(t, taken), (e, fall)] {
                    self.g.label(l);
                    self.nodes(arm)?;
                    if !self.g.terminated {
                        self.g.branch(merge);
                    }
                }
                self.lane_ifs -= u32::from(lane);
                if lane {
                    self.lane_if_blocks.pop();
                }
                self.g.label(merge);
                Ok(())
            }
            Node::Br { to, depth } => {
                let Some(inner) = self.frames.last() else {
                    return bad("a Br outside every construct");
                };
                let (imerge, icont) = (inner.merge, inner.cont);
                if *depth == 0 {
                    if inner.target != *to {
                        return bad("a Br does not match its innermost construct");
                    }
                    self.g.branch(if to.kind == BrKind::Continue {
                        icont
                    } else {
                        imerge
                    });
                } else {
                    let code = self.g.k(target_code(*to));
                    self.g.store(self.target_var, code);
                    self.g.branch(imerge);
                }
                Ok(())
            }
            Node::Return => {
                if self.stage.is_none() {
                    if self.s.cooperative {
                        let selected = self.selected_lane();
                        self.guarded(Some(selected), |t| t.write_outputs())?;
                    } else {
                        self.write_outputs()?;
                    }
                }
                self.g.term(Op::Return, &[]);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod size_tests {
    use super::*;

    #[test]
    fn module_size_limit_does_not_count_dead_prefix_values() {
        let mut g = Gen::new();
        let limit = 32;
        g.size_check_at = limit;
        let t = g.t_u32();
        let mut last = g.k(0);
        for _ in 0..1024 {
            last = g.op(Op::IAdd, t, &[last, last]);
        }
        assert!(g.body.len() > limit);
        assert!(g.check_size(limit).is_ok());
        // A later store makes the previously dead chain live. The next check
        // must count it again, rather than discarding or rewriting the prefix.
        for _ in 0..limit {
            g.op0(Op::Store, &[1, last]);
        }
        assert!(matches!(
            g.check_size(limit),
            Err(SpirvError::TooLarge { .. })
        ));
    }
}
