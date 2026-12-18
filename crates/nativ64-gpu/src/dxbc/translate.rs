//! SM4/SM5 vertex, pixel, compute, hull and domain programs to SPIR-V (Vulkan 1.2), through the module builder
//! of `shader::spirv`.
//!
//! The D3D11 binding model is mapped onto fixed descriptor sets: constant buffers `b#` are
//! uniform buffers in set 0, textures `t#` sampled images in set 1 (raw and structured buffers
//! `t#` are read-only storage buffers there too), samplers `s#` in set 2, unordered access
//! views `u#` in set 3 (typed ones storage images, raw and structured ones storage buffers) and
//! the hidden counter of a UAV in set 3 binding 64 + `u#` (binding = register; pixel programs add
//! `PS_CBUFFER_BASE`, `PS_TEXTURE_BASE` and `PS_SAMPLER_BASE` so both graphics stages share the sets).
//! Thread-group shared memory `g#` is a Workgroup array of words. Registers are `vec4` of float bits in Private variables; integer
//! instructions bitcast around their operation. Inputs and outputs follow the signature (vertex
//! inputs and interstage values are locations = register numbers; system values are built-ins).
//! Outputs are written through shadow registers copied out before every return.
//!
//! Not translated (refused with the first reason): geometry programs, shader model
//! 5.1, subroutines, multisampled sampling other than `ld_ms`, clip/cull distances, indexed
//! inputs and outputs, doubles, and the opcodes not listed in `alu`.

use super::container::{Container, SigElement};
use super::decode::{ty, Index, Inst, Modifier, Operand, Program, ProgramKind, Select};
use crate::fx::{HashMap, HashSet};
use crate::shader::spirv::builder::{inst, Module};
use spirv::{BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, Op, StorageClass};

#[derive(Debug)]
pub struct Unsupported(pub String);

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

type R<T> = Result<T, Unsupported>;

fn un<T>(s: impl Into<String>) -> R<T> {
    Err(Unsupported(s.into()))
}

/// Descriptor sets of the D3D11 binding model.
pub const SET_CBUFFER: u32 = 0;
pub const SET_TEXTURE: u32 = 1;
pub const SET_SAMPLER: u32 = 2;
/// A vertex and a pixel program share the three sets, so the pixel stage's registers sit above
/// the vertex stage's slots (14 constant buffers, 128 resources, 16 samplers).
pub const PS_CBUFFER_BASE: u32 = 14;
pub const PS_TEXTURE_BASE: u32 = 128;
pub const PS_SAMPLER_BASE: u32 = 16;
/// Hull and domain programs sit above the pixel stage: 14 constant buffers, 128 resources and
/// 16 samplers each.
pub const HS_CBUFFER_BASE: u32 = 28;
pub const HS_TEXTURE_BASE: u32 = 256;
pub const HS_SAMPLER_BASE: u32 = 32;
pub const DS_CBUFFER_BASE: u32 = 42;
pub const DS_TEXTURE_BASE: u32 = 384;
pub const DS_SAMPLER_BASE: u32 = 48;
pub const SET_UAV: u32 = 3;
/// Binding of the hidden counter of `u#` in `SET_UAV` is `COUNTER_BASE + #`.
pub const COUNTER_BASE: u32 = 64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum K {
    F,
    I,
    U,
}

enum InKind {
    /// A vec4 input of this component type.
    Vec(K),
    /// A scalar built-in of this type (vertex or instance index).
    Scalar(K),
    FragCoord,
    Front,
    /// A `uvec3` compute built-in.
    Vec3U,
}

/// Inputs of the thread-id operand types are keyed by `SYS_BASE + operand type`.
const SYS_BASE: u32 = 0x1_0000;

struct Input {
    var: u32,
    kind: InKind,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Vertex,
    Pixel,
    Compute,
    Hull,
    Domain,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PhaseKind {
    ControlPoint,
    Fork,
    Join,
}

/// A hull program's phase: a SPIR-V function the entry point calls.
struct Phase {
    kind: PhaseKind,
    fid: u32,
    instances: u32,
}

/// Where a patch constant output goes.
#[derive(Clone, Copy)]
enum PcOut {
    /// `TessLevelOuter[i]` (`false`) or `TessLevelInner[i]` (`true`).
    Level(bool, u32),
    /// A per-patch `Output` variable of this component type.
    Loc(u32, K),
}

/// Tessellation state of a hull or domain program.
#[derive(Default)]
struct Tess {
    in_count: u32,
    out_count: u32,
    /// 1 isoline, 2 triangle, 3 quad.
    domain: u32,
    /// 1 integer, 2 power of two, 3 fractional odd, 4 fractional even.
    partition: u32,
    /// 1 point, 2 line, 3 clockwise triangles, 4 counter-clockwise triangles.
    prim: u32,
    /// Control point arrays by register: inputs and (hull) outputs.
    cp_in: HashMap<u32, (u32, K)>,
    cp_out: HashMap<u32, (u32, K)>,
    /// Patch constant inputs of a domain program by register.
    pc_in: HashMap<u32, (u32, K)>,
    /// Patch constant outputs of the hull's fork and join phases: a Private `vec4[pc_n]` indexed by
    /// register (the phases index outputs dynamically), copied out at the end.
    pc_n: u32,
    pc_arr: Option<u32>,
    pc_outs: HashMap<u32, PcOut>,
    outer: Option<u32>,
    inner: Option<u32>,
    inst_var: Option<u32>,
    invocation: Option<u32>,
    coord: Option<u32>,
    phase: Option<PhaseKind>,
    open: bool,
    phases: Vec<Phase>,
    void: u32,
    fnty: u32,
}

#[derive(Clone, Copy)]
enum OutKind {
    /// An element of a per-control-point output array, at the invocation's index.
    CpArray(K),
    Vec(K),
    Position,
    /// A scalar built-in (layer, viewport index) written from component x.
    Scalar(K),
}

struct Output {
    shadow: u32,
    var: u32,
    kind: OutKind,
}

struct Tex {
    var: u32,
    dim: u32,
    arrayed: bool,
    ret: K,
    ms: bool,
    /// SPIR-V image format of a storage image (0 unknown).
    fmt: u32,
}

/// A raw or structured buffer (`stride` words per element, 0 for raw) or a group-shared array.
struct Buf {
    var: u32,
    stride: u32,
    shared: bool,
}

enum Frame {
    If {
        merge: u32,
        els: u32,
        has_else: bool,
    },
    Loop {
        merge: u32,
        cont: u32,
    },
    Switch {
        merge: u32,
        /// `(case value, label)`; `None` is the default.
        cases: Vec<(Option<u32>, u32)>,
    },
}

const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_TRUNC: u32 = 3;
const GLSL_FABS: u32 = 4;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_FRACT: u32 = 10;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;
const GLSL_RSQRT: u32 = 32;
const GLSL_UMIN: u32 = 38;
const GLSL_SMIN: u32 = 39;
const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;
const GLSL_FCLAMP: u32 = 43;
const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;
const GLSL_NCLAMP: u32 = 81;
const GLSL_SABS: u32 = 5;
const GLSL_UNPACK_HALF: u32 = 62;
const GLSL_FIND_ILSB: u32 = 73;
const GLSL_FIND_SMSB: u32 = 74;
const GLSL_FIND_UMSB: u32 = 75;

struct Tx<'a> {
    m: Module,
    prog: &'a Program,
    sig_in: Vec<SigElement>,
    sig_out: Vec<SigElement>,
    glsl: u32,
    code: Vec<u32>,
    term: bool,
    iface: Vec<u32>,
    temps: HashMap<u32, u32>,
    indexable: HashMap<u32, (u32, u32)>,
    inputs: HashMap<u32, Input>,
    outputs: HashMap<u32, Output>,
    depth_shadow: Option<u32>,
    cbs: HashMap<u32, u32>,
    texs: HashMap<u32, Tex>,
    samplers: HashMap<u32, u32>,
    shadow_tex: HashSet<u32>,
    icb: Option<(u32, u32)>,
    frames: Vec<Frame>,
    loop_heads: Vec<u32>,
    img_types: HashMap<u32, u32>,
    depth_var: Option<u32>,
    pixel: bool,
    compute: bool,
    stage: Stage,
    tess: Tess,
    sig_pc: Vec<SigElement>,
    local_size: [u32; 3],
    /// Instruction being translated.
    cur: usize,
    /// Raw/structured buffers and group-shared arrays by (operand type, register).
    bufs: HashMap<(u32, u32), Buf>,
    /// Typed UAVs by register.
    uimgs: HashMap<u32, Tex>,
    /// UAV registers an atomic touches (their storage image gets a 32-bit integer format).
    atomic_uavs: HashSet<u32>,
    counters: HashMap<u32, u32>,
    /// Struct types of storage buffers: `[words, unused, counter]`.
    ssbo: [Option<u32>; 3],
    /// The standard sample positions table (Private `vec2[31]`).
    sample_pos: Option<u32>,
    flush_denorms: bool,
    rast_samples: Option<u32>,
}

/// Float arithmetic follows the device's default for denormals (the GPUs this runs on
/// preserve them).
pub fn translate(c: &Container, p: &Program) -> Result<Vec<u32>, Unsupported> {
    translate_with(c, p, false)
}

/// With `flush_denorms` the module asks for `DenormFlushToZero` on 32-bit floats, which D3D11
/// arithmetic does; only for a device reporting `shaderDenormFlushToZeroFloat32`.
pub fn translate_with(
    c: &Container,
    p: &Program,
    flush_denorms: bool,
) -> Result<Vec<u32>, Unsupported> {
    let (pixel, compute, stage) = match p.kind {
        ProgramKind::Vertex => (false, false, Stage::Vertex),
        ProgramKind::Pixel => (true, false, Stage::Pixel),
        ProgramKind::Compute => (false, true, Stage::Compute),
        ProgramKind::Hull => (false, false, Stage::Hull),
        ProgramKind::Domain => (false, false, Stage::Domain),
        k => return un(format!("stage {}", k.name())),
    };
    if p.major != 4 && !(p.major == 5 && p.minor == 0) {
        return un(format!("shader model {}_{}", p.major, p.minor));
    }
    let mut m = Module::new();
    m.capability(Capability::Shader);
    let glsl = m.ext_import("GLSL.std.450");
    let mut shadow_tex = HashSet::default();
    for i in &p.insts {
        if matches!(
            i.name(),
            Some("sample_c" | "sample_c_lz" | "gather4_c" | "gather4_po_c")
        ) {
            let at = if i.name() == Some("gather4_po_c") {
                3
            } else {
                2
            };
            if let Some(r) = i.operands.get(at).and_then(|o| o.reg()) {
                shadow_tex.insert(r);
            }
        }
    }
    let mut atomic_uavs = HashSet::default();
    for i in &p.insts {
        let n = i.name().unwrap_or("");
        let d = if n.starts_with("atomic_") {
            i.operands.first()
        } else if n.starts_with("imm_atomic_") {
            i.operands.get(1)
        } else {
            None
        };
        if let Some(r) = d.filter(|o| o.ty == ty::UAV).and_then(|o| o.reg()) {
            atomic_uavs.insert(r);
        }
    }
    let mut t = Tx {
        m,
        prog: p,
        sig_in: c
            .signature(b"ISGN")
            .or_else(|| c.signature(b"ISG1"))
            .unwrap_or_default(),
        sig_out: c
            .signature(b"OSGN")
            .or_else(|| c.signature(b"OSG1"))
            .or_else(|| c.signature(b"OSG5"))
            .unwrap_or_default(),
        glsl,
        code: Vec::new(),
        term: false,
        iface: Vec::new(),
        temps: HashMap::default(),
        indexable: HashMap::default(),
        inputs: HashMap::default(),
        outputs: HashMap::default(),
        depth_shadow: None,
        cbs: HashMap::default(),
        texs: HashMap::default(),
        samplers: HashMap::default(),
        shadow_tex,
        icb: None,
        frames: Vec::new(),
        loop_heads: Vec::new(),
        img_types: HashMap::default(),
        depth_var: None,
        pixel,
        compute,
        stage,
        tess: Tess::default(),
        sig_pc: c
            .signature(b"PCSG")
            .or_else(|| c.signature(b"PSG1"))
            .unwrap_or_default(),
        local_size: [1; 3],
        cur: 0,
        bufs: HashMap::default(),
        uimgs: HashMap::default(),
        atomic_uavs,
        counters: HashMap::default(),
        ssbo: [None; 3],
        sample_pos: None,
        flush_denorms,
        rast_samples: None,
    };
    t.run()
}

impl Tx<'_> {
    // ------------------------------------------------------------------ types and constants

    fn cb_base(&self) -> u32 {
        match self.stage {
            Stage::Pixel => PS_CBUFFER_BASE,
            Stage::Hull => HS_CBUFFER_BASE,
            Stage::Domain => DS_CBUFFER_BASE,
            _ => 0,
        }
    }

    fn tex_base(&self) -> u32 {
        match self.stage {
            Stage::Pixel => PS_TEXTURE_BASE,
            Stage::Hull => HS_TEXTURE_BASE,
            Stage::Domain => DS_TEXTURE_BASE,
            _ => 0,
        }
    }

    fn smp_base(&self) -> u32 {
        match self.stage {
            Stage::Pixel => PS_SAMPLER_BASE,
            Stage::Hull => HS_SAMPLER_BASE,
            Stage::Domain => DS_SAMPLER_BASE,
            _ => 0,
        }
    }

    fn scalar(&mut self, k: K) -> u32 {
        match k {
            K::F => self.m.global(Op::TypeFloat, None, &[32]),
            K::I => self.m.global(Op::TypeInt, None, &[32, 1]),
            K::U => self.m.global(Op::TypeInt, None, &[32, 0]),
        }
    }

    fn vecty(&mut self, k: K, n: u32) -> u32 {
        let s = self.scalar(k);
        if n == 1 {
            s
        } else {
            self.m.global(Op::TypeVector, None, &[s, n])
        }
    }

    fn boolty(&mut self, n: u32) -> u32 {
        let b = self.m.global(Op::TypeBool, None, &[]);
        if n == 1 {
            b
        } else {
            self.m.global(Op::TypeVector, None, &[b, n])
        }
    }

    fn ptr(&mut self, class: StorageClass, pointee: u32) -> u32 {
        self.m
            .global(Op::TypePointer, None, &[class as u32, pointee])
    }

    fn const_bits(&mut self, k: K, bits: u32) -> u32 {
        let t = self.scalar(k);
        self.m.global(Op::Constant, Some(t), &[bits])
    }

    fn cf(&mut self, v: f32) -> u32 {
        self.const_bits(K::F, v.to_bits())
    }

    fn cu(&mut self, v: u32) -> u32 {
        self.const_bits(K::U, v)
    }

    fn splat_const(&mut self, k: K, bits: u32) -> u32 {
        let c = self.const_bits(k, bits);
        let v4 = self.vecty(k, 4);
        self.m.global(Op::ConstantComposite, Some(v4), &[c; 4])
    }

    // ------------------------------------------------------------------ code

    fn push(&mut self, op: Op, ops: &[u32]) {
        if self.term {
            let l = self.m.id();
            self.code.extend(inst(Op::Label, &[l]));
            self.term = false;
        }
        self.code.extend(inst(op, ops));
    }

    fn terminate(&mut self, op: Op, ops: &[u32]) {
        self.push(op, ops);
        self.term = true;
    }

    /// Starts block `id`, branching to it first when the current one is open.
    fn label(&mut self, id: u32) {
        if !self.term {
            self.code.extend(inst(Op::Branch, &[id]));
        }
        self.code.extend(inst(Op::Label, &[id]));
        self.term = false;
    }

    fn def(&mut self, op: Op, ty: u32, ops: &[u32]) -> u32 {
        let id = self.m.id();
        let mut v = vec![ty, id];
        v.extend_from_slice(ops);
        self.push(op, &v);
        id
    }

    fn ext(&mut self, ty: u32, inst_no: u32, args: &[u32]) -> u32 {
        let mut v = vec![self.glsl, inst_no];
        v.extend_from_slice(args);
        self.def(Op::ExtInst, ty, &v)
    }

    fn bitcast(&mut self, id: u32, from: K, to: K, n: u32) -> u32 {
        if from == to {
            return id;
        }
        let t = self.vecty(to, n);
        self.def(Op::Bitcast, t, &[id])
    }

    fn shuffle(&mut self, a: u32, b: u32, k: K, comps: &[u32]) -> u32 {
        let t = self.vecty(k, comps.len() as u32);
        let mut v = vec![a, b];
        v.extend_from_slice(comps);
        self.def(Op::VectorShuffle, t, &v)
    }

    fn extract(&mut self, v: u32, k: K, i: u32) -> u32 {
        let t = self.scalar(k);
        self.def(Op::CompositeExtract, t, &[v, i])
    }

    fn extract3(&mut self, v: u32, i: u32) -> u32 {
        self.extract(v, K::U, i)
    }

    fn construct(&mut self, k: K, parts: &[u32]) -> u32 {
        let t = self.vecty(k, parts.len() as u32);
        self.def(Op::CompositeConstruct, t, parts)
    }

    fn splat(&mut self, s: u32, k: K) -> u32 {
        self.construct(k, &[s; 4])
    }

    // ------------------------------------------------------------------ declarations

    fn sig(list: &[SigElement], reg: u32) -> Option<&SigElement> {
        list.iter().find(|e| e.register == reg)
    }

    fn comp_kind(e: Option<&SigElement>) -> K {
        match e.map(|e| e.component_type) {
            Some(1) => K::U,
            Some(2) => K::I,
            _ => K::F,
        }
    }

    fn declare_input(&mut self, i: &Inst) -> R<()> {
        if matches!(self.stage, Stage::Hull | Stage::Domain) {
            return self.declare_tess_input(i);
        }
        let name = i.name().unwrap_or("");
        let o = &i.operands[0];
        if let (true, ty::THREAD_ID | ty::GROUP_ID | ty::ID_IN_GROUP | ty::ID_IN_GROUP_FLAT) =
            (self.compute, o.ty)
        {
            let (b, kind, flat) = match o.ty {
                ty::THREAD_ID => (BuiltIn::GlobalInvocationId, InKind::Vec3U, false),
                ty::GROUP_ID => (BuiltIn::WorkgroupId, InKind::Vec3U, false),
                ty::ID_IN_GROUP => (BuiltIn::LocalInvocationId, InKind::Vec3U, false),
                _ => (BuiltIn::LocalInvocationIndex, InKind::Scalar(K::U), true),
            };
            let vt = self.vecty(K::U, if flat { 1 } else { 3 });
            let pt = self.ptr(StorageClass::Input, vt);
            let var = self.m.global_var(pt, StorageClass::Input, None);
            self.m.decorate(var, Decoration::BuiltIn, &[b as u32]);
            self.iface.push(var);
            self.inputs.insert(SYS_BASE + o.ty, Input { var, kind });
            return Ok(());
        }
        if o.ty != ty::INPUT {
            // vPrim, vCoverage... are not translated
            return un(format!("input operand type {}", o.type_name()));
        }
        let Some(reg) = o.reg() else {
            return un("indexed input declaration");
        };
        if o.indices.len() != 1 {
            return un("input with control-point index");
        }
        let sv = match name {
            "dcl_input_sgv" | "dcl_input_siv" | "dcl_input_ps_sgv" | "dcl_input_ps_siv" => {
                i.imm.first().copied().unwrap_or(0)
            }
            _ => 0,
        };
        let v4f = self.vecty(K::F, 4);
        let (var, kind) = match sv {
            0 => {
                let e = Self::sig(&self.sig_in, reg).cloned();
                let k = Self::comp_kind(e.as_ref());
                let vt = self.vecty(k, 4);
                let pt = self.ptr(StorageClass::Input, vt);
                let var = self.m.global_var(pt, StorageClass::Input, None);
                self.m.decorate(var, Decoration::Location, &[reg]);
                if self.pixel {
                    // dcl_input_ps carries the interpolation mode in the control bits
                    match i.control & 0xf {
                        1 => self.m.decorate(var, Decoration::Flat, &[]),
                        3 | 5 => {
                            self.m.decorate(var, Decoration::Centroid, &[]);
                            if i.control & 0xf == 5 {
                                self.m.decorate(var, Decoration::NoPerspective, &[]);
                            }
                        }
                        4 | 7 => self.m.decorate(var, Decoration::NoPerspective, &[]),
                        _ => {}
                    }
                    if k != K::F && i.control & 0xf != 1 {
                        self.m.decorate(var, Decoration::Flat, &[]);
                    }
                }
                (var, InKind::Vec(k))
            }
            1 if self.pixel => {
                let pt = self.ptr(StorageClass::Input, v4f);
                let var = self.m.global_var(pt, StorageClass::Input, None);
                self.m
                    .decorate(var, Decoration::BuiltIn, &[BuiltIn::FragCoord as u32]);
                (var, InKind::FragCoord)
            }
            9 if self.pixel => {
                let b = self.boolty(1);
                let pt = self.ptr(StorageClass::Input, b);
                let var = self.m.global_var(pt, StorageClass::Input, None);
                self.m
                    .decorate(var, Decoration::BuiltIn, &[BuiltIn::FrontFacing as u32]);
                (var, InKind::Front)
            }
            // SV_RenderTargetArrayIndex, SV_ViewportArrayIndex: what the vertex side wrote.
            4 | 5 if self.pixel => {
                let (b, cap) = if sv == 4 {
                    (BuiltIn::Layer, Capability::Geometry)
                } else {
                    (BuiltIn::ViewportIndex, Capability::MultiViewport)
                };
                self.m.capability(cap);
                let t = self.scalar(K::I);
                let pt = self.ptr(StorageClass::Input, t);
                let var = self.m.global_var(pt, StorageClass::Input, None);
                self.m.decorate(var, Decoration::BuiltIn, &[b as u32]);
                self.m.decorate(var, Decoration::Flat, &[]);
                (var, InKind::Scalar(K::I))
            }
            6 | 8 if !self.pixel => {
                let t = self.scalar(K::I);
                let pt = self.ptr(StorageClass::Input, t);
                let var = self.m.global_var(pt, StorageClass::Input, None);
                let b = if sv == 6 {
                    BuiltIn::VertexIndex
                } else {
                    BuiltIn::InstanceIndex
                };
                self.m.decorate(var, Decoration::BuiltIn, &[b as u32]);
                (var, InKind::Scalar(K::I))
            }
            n => return un(format!("input system value {n}")),
        };
        self.iface.push(var);
        self.inputs.insert(reg, Input { var, kind });
        Ok(())
    }

    fn private_v4(&mut self) -> u32 {
        let v4f = self.vecty(K::F, 4);
        let pt = self.ptr(StorageClass::Private, v4f);
        let zero = self.splat_const(K::F, 0);
        let v = self.m.global_var(pt, StorageClass::Private, Some(zero));
        self.iface.push(v);
        v
    }

    fn declare_output(&mut self, i: &Inst) -> R<()> {
        if self.stage == Stage::Hull {
            return self.declare_hull_output(i);
        }
        let name = i.name().unwrap_or("");
        let o = &i.operands[0];
        if o.ty == ty::OUTPUT_DEPTH {
            if !self.pixel {
                return un("depth output in a vertex shader");
            }
            let v = self.private_v4();
            self.depth_shadow = Some(v);
            let f = self.scalar(K::F);
            let pt = self.ptr(StorageClass::Output, f);
            let var = self.m.global_var(pt, StorageClass::Output, None);
            self.m
                .decorate(var, Decoration::BuiltIn, &[BuiltIn::FragDepth as u32]);
            self.iface.push(var);
            self.depth_var = Some(var);
            return Ok(());
        }
        if o.ty != ty::OUTPUT {
            return un(format!("output operand type {}", o.type_name()));
        }
        let Some(reg) = o.reg() else {
            return un("indexed output declaration");
        };
        let sv = if name == "dcl_output_siv" || name == "dcl_output_sgv" {
            i.imm.first().copied().unwrap_or(0)
        } else {
            0
        };
        let v4f = self.vecty(K::F, 4);
        let (var, kind) = match sv {
            0 => {
                let e = Self::sig(&self.sig_out, reg).cloned();
                let k = Self::comp_kind(e.as_ref());
                let vt = self.vecty(k, 4);
                let pt = self.ptr(StorageClass::Output, vt);
                let var = self.m.global_var(pt, StorageClass::Output, None);
                self.m.decorate(var, Decoration::Location, &[reg]);
                (var, OutKind::Vec(k))
            }
            1 if !self.pixel => {
                let pt = self.ptr(StorageClass::Output, v4f);
                let var = self.m.global_var(pt, StorageClass::Output, None);
                self.m
                    .decorate(var, Decoration::BuiltIn, &[BuiltIn::Position as u32]);
                (var, OutKind::Position)
            }
            4 | 5 if !self.pixel => {
                let (b, cap) = if sv == 4 {
                    (BuiltIn::Layer, Capability::ShaderLayer)
                } else {
                    (BuiltIn::ViewportIndex, Capability::ShaderViewportIndex)
                };
                self.m.capability(cap);
                let t = self.scalar(K::I);
                let pt = self.ptr(StorageClass::Output, t);
                let var = self.m.global_var(pt, StorageClass::Output, None);
                self.m.decorate(var, Decoration::BuiltIn, &[b as u32]);
                (var, OutKind::Scalar(K::I))
            }
            n => return un(format!("output system value {n}")),
        };
        self.iface.push(var);
        let shadow = self.private_v4();
        self.outputs.insert(reg, Output { shadow, var, kind });
        Ok(())
    }

    fn declare_cbuffer(&mut self, i: &Inst) -> R<()> {
        let o = &i.operands[0];
        if o.indices.len() != 2 {
            return un("constant buffer with a range (sm5.1)");
        }
        let (Some(Index::Imm(slot)), Some(Index::Imm(size))) =
            (o.indices.first(), o.indices.get(1))
        else {
            return un("constant buffer declaration");
        };
        let (slot, size) = (*slot as u32, (*size as u32).clamp(1, 4096));
        let v4f = self.vecty(K::F, 4);
        let n = self.cu(size);
        // the array is fresh, so the struct (keyed by it) is this buffer's own
        let arr = self.m.fresh_array(v4f, n);
        self.m.decorate(arr, Decoration::ArrayStride, &[16]);
        let st = self.m.global(Op::TypeStruct, None, &[arr]);
        self.m.decorate(st, Decoration::Block, &[]);
        self.m.member_decorate(st, 0, Decoration::Offset, &[0]);
        let pt = self.ptr(StorageClass::Uniform, st);
        let var = self.m.global_var(pt, StorageClass::Uniform, None);
        self.m
            .decorate(var, Decoration::DescriptorSet, &[SET_CBUFFER]);
        let base = self.cb_base();
        self.m.decorate(var, Decoration::Binding, &[slot + base]);
        self.iface.push(var);
        self.cbs.insert(slot, var);
        Ok(())
    }

    fn declare_resource(&mut self, i: &Inst) -> R<()> {
        let o = &i.operands[0];
        let Some(reg) = o.reg() else {
            return un("resource declaration");
        };
        if o.indices.len() != 1 {
            return un("resource range (sm5.1)");
        }
        let dim = i.control & 0x1f;
        let ret = match i.imm.first().map(|r| r & 0xf) {
            Some(3) => K::I,
            Some(4) => K::U,
            _ => K::F,
        };
        // spirv Dim, array flag and extra capability
        let (d, arrayed) = match dim {
            1 => {
                self.m.capability(Capability::SampledBuffer);
                (spirv::Dim::DimBuffer, false)
            }
            2 | 7 => {
                self.m.capability(Capability::Sampled1D);
                (spirv::Dim::Dim1D, dim == 7)
            }
            3 | 8 => (spirv::Dim::Dim2D, dim == 8),
            4 | 9 => (spirv::Dim::Dim2D, dim == 9),
            5 => (spirv::Dim::Dim3D, false),
            6 | 10 => {
                if dim == 10 {
                    self.m.capability(Capability::ImageCubeArray);
                }
                (spirv::Dim::DimCube, dim == 10)
            }
            n => return un(format!("resource dimension {n}")),
        };
        let st = self.scalar(ret);
        let depth = self.shadow_tex.contains(&reg) as u32;
        let ms = matches!(dim, 4 | 9);
        let img = self.m.global(
            Op::TypeImage,
            None,
            &[st, d as u32, depth, arrayed as u32, ms as u32, 1, 0],
        );
        let pt = self.ptr(StorageClass::UniformConstant, img);
        let var = self.m.global_var(pt, StorageClass::UniformConstant, None);
        self.m
            .decorate(var, Decoration::DescriptorSet, &[SET_TEXTURE]);
        let base = self.tex_base();
        self.m.decorate(var, Decoration::Binding, &[reg + base]);
        self.iface.push(var);
        self.img_types.insert(var, img);
        self.texs.insert(
            reg,
            Tex {
                var,
                dim,
                arrayed,
                ret,
                ms,
                fmt: 0,
            },
        );
        Ok(())
    }

    /// A storage buffer variable over a runtime array of words in `set` at `binding`.
    fn storage_buffer(&mut self, writable: bool, set: u32, binding: u32) -> u32 {
        let st = match self.ssbo[0] {
            Some(st) => st,
            None => {
                let u = self.scalar(K::U);
                let arr = self.m.global(Op::TypeRuntimeArray, None, &[u]);
                self.m.decorate(arr, Decoration::ArrayStride, &[4]);
                let st = self.m.global(Op::TypeStruct, None, &[arr]);
                self.m.decorate(st, Decoration::Block, &[]);
                self.m.member_decorate(st, 0, Decoration::Offset, &[0]);
                self.ssbo[0] = Some(st);
                st
            }
        };
        let pt = self.ptr(StorageClass::StorageBuffer, st);
        let var = self.m.global_var(pt, StorageClass::StorageBuffer, None);
        self.m.decorate(var, Decoration::DescriptorSet, &[set]);
        self.m.decorate(var, Decoration::Binding, &[binding]);
        if !writable {
            self.m.decorate(var, Decoration::NonWritable, &[]);
        }
        self.iface.push(var);
        var
    }

    /// `dcl_resource_raw/structured`, `dcl_uav_raw/structured`.
    fn declare_buffer(&mut self, i: &Inst) -> R<()> {
        let name = i.name().unwrap_or("");
        let o = &i.operands[0];
        let Some(reg) = o.reg() else {
            return un("buffer declaration");
        };
        if o.indices.len() != 1 {
            return un("buffer range (sm5.1)");
        }
        let stride = if name.ends_with("structured") {
            (i.imm.first().copied().unwrap_or(4) / 4).max(1)
        } else {
            0
        };
        let uav = o.ty == ty::UAV;
        let base = if uav { 0 } else { self.tex_base() };
        let var = self.storage_buffer(uav, if uav { SET_UAV } else { SET_TEXTURE }, reg + base);
        self.bufs.insert(
            (o.ty, reg),
            Buf {
                var,
                stride,
                shared: false,
            },
        );
        Ok(())
    }

    fn declare_tgsm(&mut self, i: &Inst) -> R<()> {
        let o = &i.operands[0];
        let Some(reg) = o.reg() else {
            return un("tgsm declaration");
        };
        let (stride, words) = if i.name() == Some("dcl_tgsm_structured") {
            let s = (i.imm.first().copied().unwrap_or(4) / 4).max(1);
            (s, s * i.imm.get(1).copied().unwrap_or(1))
        } else {
            (0, i.imm.first().copied().unwrap_or(4) / 4)
        };
        let u = self.scalar(K::U);
        let n = self.cu(words.max(1));
        let arr = self.m.fresh_array(u, n);
        let pt = self.ptr(StorageClass::Workgroup, arr);
        let var = self.m.global_var(pt, StorageClass::Workgroup, None);
        self.iface.push(var);
        self.bufs.insert(
            (ty::TGSM, reg),
            Buf {
                var,
                stride,
                shared: true,
            },
        );
        Ok(())
    }

    fn declare_uav_typed(&mut self, i: &Inst) -> R<()> {
        let o = &i.operands[0];
        let Some(reg) = o.reg() else {
            return un("uav declaration");
        };
        if o.indices.len() != 1 {
            return un("uav range (sm5.1)");
        }
        let dim = i.control & 0x1f;
        let mut ret = match i.imm.first().map(|r| r & 0xf) {
            Some(3) => K::I,
            Some(4) => K::U,
            _ => K::F,
        };
        let (d, arrayed) = match dim {
            1 => {
                self.m.capability(Capability::ImageBuffer);
                (spirv::Dim::DimBuffer, false)
            }
            2 | 7 => {
                self.m.capability(Capability::Image1D);
                (spirv::Dim::Dim1D, dim == 7)
            }
            3 | 8 => (spirv::Dim::Dim2D, dim == 8),
            5 => (spirv::Dim::Dim3D, false),
            n => return un(format!("uav dimension {n}")),
        };
        // atomics need a 32-bit integer (or float) format
        let fmt = if self.atomic_uavs.contains(&reg) {
            if ret == K::F {
                ret = K::U;
            }
            if ret == K::I {
                24
            } else {
                33
            }
        } else {
            0
        };
        let st = self.scalar(ret);
        let img = self.m.global(
            Op::TypeImage,
            None,
            &[st, d as u32, 0, arrayed as u32, 0, 2, fmt],
        );
        let pt = self.ptr(StorageClass::UniformConstant, img);
        let var = self.m.global_var(pt, StorageClass::UniformConstant, None);
        self.m.decorate(var, Decoration::DescriptorSet, &[SET_UAV]);
        self.m.decorate(var, Decoration::Binding, &[reg]);
        self.iface.push(var);
        self.img_types.insert(var, img);
        self.uimgs.insert(
            reg,
            Tex {
                var,
                dim,
                arrayed,
                ret,
                ms: false,
                fmt,
            },
        );
        Ok(())
    }

    fn declare_sampler(&mut self, i: &Inst) -> R<()> {
        let Some(reg) = i.operands[0].reg() else {
            return un("sampler declaration");
        };
        let st = self.m.global(Op::TypeSampler, None, &[]);
        let pt = self.ptr(StorageClass::UniformConstant, st);
        let var = self.m.global_var(pt, StorageClass::UniformConstant, None);
        self.m
            .decorate(var, Decoration::DescriptorSet, &[SET_SAMPLER]);
        let base = self.smp_base();
        self.m.decorate(var, Decoration::Binding, &[reg + base]);
        self.iface.push(var);
        self.samplers.insert(reg, var);
        Ok(())
    }

    fn declare_temps(&mut self, n: u32) {
        for r in 0..n {
            let v = self.private_v4();
            self.temps.insert(r, v);
        }
    }

    fn temp(&mut self, r: u32) -> u32 {
        if let Some(&v) = self.temps.get(&r) {
            return v;
        }
        let v = self.private_v4();
        self.temps.insert(r, v);
        v
    }

    fn declare_indexable(&mut self, i: &Inst) -> R<()> {
        let (Some(&reg), Some(&size)) = (i.imm.first(), i.imm.get(1)) else {
            return un("dcl_indexableTemp");
        };
        let v4f = self.vecty(K::F, 4);
        let n = self.cu(size.max(1));
        let arr = self.m.fresh_array(v4f, n);
        let pt = self.ptr(StorageClass::Private, arr);
        let var = self.m.global_var(pt, StorageClass::Private, None);
        self.iface.push(var);
        self.indexable.insert(reg, (var, size));
        Ok(())
    }

    fn declare_icb(&mut self, i: &Inst) -> R<()> {
        // customdata class 3: dcl_immediate_constant_buffer
        let v4f = self.vecty(K::F, 4);
        let n = (i.imm.len() / 4) as u32;
        if n == 0 {
            return Ok(());
        }
        let mut elems = Vec::new();
        for c in i.imm.as_chunks::<4>().0 {
            let comps: Vec<u32> = c.iter().map(|&b| self.const_bits(K::F, b)).collect();
            elems.push(self.m.global(Op::ConstantComposite, Some(v4f), &comps));
        }
        let cn = self.cu(n);
        let arr = self.m.fresh_array(v4f, cn);
        let init = self.m.global(Op::ConstantComposite, Some(arr), &elems);
        let pt = self.ptr(StorageClass::Private, arr);
        let var = self.m.global_var(pt, StorageClass::Private, Some(init));
        self.iface.push(var);
        self.icb = Some((var, n));
        Ok(())
    }

    // ------------------------------------------------------------------ operands

    fn index_value(&mut self, ix: &Index) -> R<u32> {
        Ok(match ix {
            Index::Imm(v) => self.cu(*v as u32),
            Index::Rel(r) => {
                let v = self.src(r, K::U)?;
                self.extract(v, K::U, 0)
            }
            Index::ImmRel(v, r) => {
                let x = self.src(r, K::U)?;
                let x = self.extract(x, K::U, 0);
                let c = self.cu(*v as u32);
                let u = self.scalar(K::U);
                self.def(Op::IAdd, u, &[x, c])
            }
        })
    }

    /// A pointer to the `vec4` a register operand names (`None` for the null register).
    fn reg_ptr(&mut self, o: &Operand) -> R<Option<u32>> {
        let v4f = self.vecty(K::F, 4);
        Ok(Some(match o.ty {
            ty::TEMP => match o.indices.first() {
                Some(Index::Imm(r)) => self.temp(*r as u32),
                _ => return un("indexed temp"),
            },
            ty::OUTPUT
                if self.stage == Stage::Hull
                    && matches!(self.tess.phase, Some(PhaseKind::Fork | PhaseKind::Join)) =>
            {
                let Some(ix) = o.indices.first() else {
                    return un("patch constant output without index");
                };
                self.pc_ptr(ix)?
            }
            ty::OUTPUT => match o.indices.first() {
                Some(Index::Imm(r)) => match self.outputs.get(&(*r as u32)) {
                    Some(out) => out.shadow,
                    None => return un("undeclared output"),
                },
                _ => return un("indexed output"),
            },
            ty::OUTPUT_DEPTH => match self.depth_shadow {
                Some(v) => v,
                None => return un("undeclared depth output"),
            },
            ty::NULL => return Ok(None),
            ty::INDEXABLE_TEMP => {
                let (Some(Index::Imm(r)), Some(e)) = (o.indices.first(), o.indices.get(1)) else {
                    return un("indexable temp operand");
                };
                let Some(&(var, _)) = self.indexable.get(&(*r as u32)) else {
                    return un("undeclared indexable temp");
                };
                let e = self.index_value(e)?;
                let pt = self.ptr(StorageClass::Private, v4f);
                self.def(Op::AccessChain, pt, &[var, e])
            }
            n => return un(format!("destination operand type {n}")),
        }))
    }

    fn load_reg(&mut self, o: &Operand) -> R<u32> {
        let v4f = self.vecty(K::F, 4);
        match o.ty {
            ty::TEMP | ty::OUTPUT | ty::INDEXABLE_TEMP => {
                let p = self
                    .reg_ptr(o)?
                    .ok_or_else(|| Unsupported("null source".into()))?;
                Ok(self.def(Op::Load, v4f, &[p]))
            }
            ty::THREAD_ID | ty::GROUP_ID | ty::ID_IN_GROUP | ty::ID_IN_GROUP_FLAT => {
                let Some(inp) = self.inputs.get(&(SYS_BASE + o.ty)) else {
                    return un("undeclared thread id");
                };
                let (var, flat) = (inp.var, matches!(inp.kind, InKind::Scalar(_)));
                let z = self.cu(0);
                let v = if flat {
                    let u = self.scalar(K::U);
                    let s = self.def(Op::Load, u, &[var]);
                    self.construct(K::U, &[s, z, z, z])
                } else {
                    let t3 = self.vecty(K::U, 3);
                    let v = self.def(Op::Load, t3, &[var]);
                    let (x, y, w) = (
                        self.extract3(v, 0),
                        self.extract3(v, 1),
                        self.extract3(v, 2),
                    );
                    self.construct(K::U, &[x, y, w, z])
                };
                Ok(self.bitcast(v, K::U, K::F, 4))
            }
            ty::OUTPUT_CONTROL_POINT_ID
            | ty::FORK_INSTANCE_ID
            | ty::JOIN_INSTANCE_ID
            | ty::DOMAIN_POINT
            | ty::INPUT_CONTROL_POINT
            | ty::OUTPUT_CONTROL_POINT
            | ty::INPUT_PATCH_CONSTANT => self.load_tess(o),
            ty::INPUT => {
                let Some(Index::Imm(r)) = o.indices.first() else {
                    return un("indexed input");
                };
                if o.indices.len() != 1 {
                    return un("input with control-point index");
                }
                let r = *r as u32;
                let Some(inp) = self.inputs.get(&r) else {
                    return un("undeclared input");
                };
                let (var, kind) = (
                    inp.var,
                    match &inp.kind {
                        InKind::Vec(k) => (0, *k),
                        InKind::Scalar(k) => (1, *k),
                        InKind::FragCoord => (2, K::F),
                        InKind::Front => (3, K::U),
                        InKind::Vec3U => return un("compute input as a register"),
                    },
                );
                match kind {
                    (0, k) => {
                        let vt = self.vecty(k, 4);
                        let v = self.def(Op::Load, vt, &[var]);
                        Ok(self.bitcast(v, k, K::F, 4))
                    }
                    (1, k) => {
                        let st = self.scalar(k);
                        let s = self.def(Op::Load, st, &[var]);
                        let s = self.bitcast(s, k, K::U, 1);
                        let z = self.cu(0);
                        let v = self.construct(K::U, &[s, z, z, z]);
                        Ok(self.bitcast(v, K::U, K::F, 4))
                    }
                    (2, _) => Ok(self.def(Op::Load, v4f, &[var])),
                    _ => {
                        let b = self.boolty(1);
                        let f = self.def(Op::Load, b, &[var]);
                        let (ones, z) = (self.cu(!0), self.cu(0));
                        let u = self.scalar(K::U);
                        let s = self.def(Op::Select, u, &[f, ones, z]);
                        let v = self.construct(K::U, &[s, z, z, z]);
                        Ok(self.bitcast(v, K::U, K::F, 4))
                    }
                }
            }
            ty::CONSTANT_BUFFER => {
                let (Some(Index::Imm(slot)), Some(e)) = (o.indices.first(), o.indices.get(1))
                else {
                    return un("constant buffer operand");
                };
                let Some(&var) = self.cbs.get(&(*slot as u32)) else {
                    return un("undeclared constant buffer");
                };
                let e = self.index_value(e)?;
                let zero = self.cu(0);
                let pt = self.ptr(StorageClass::Uniform, v4f);
                let p = self.def(Op::AccessChain, pt, &[var, zero, e]);
                Ok(self.def(Op::Load, v4f, &[p]))
            }
            ty::IMMEDIATE_CONSTANT_BUFFER => {
                let (Some((var, _)), Some(e)) = (self.icb, o.indices.first()) else {
                    return un("undeclared immediate constant buffer");
                };
                let e = self.index_value(e)?;
                let pt = self.ptr(StorageClass::Private, v4f);
                let p = self.def(Op::AccessChain, pt, &[var, e]);
                Ok(self.def(Op::Load, v4f, &[p]))
            }
            n => un(format!("source operand type {n}")),
        }
    }

    /// A source operand as a `vec4` of `k`, swizzle and modifier applied.
    fn src(&mut self, o: &Operand, k: K) -> R<u32> {
        let mut v = if o.ty == ty::IMMEDIATE32 {
            let w: Vec<u32> = if o.imm.len() == 1 {
                vec![o.imm[0]; 4]
            } else {
                o.imm.clone()
            };
            let comps: Vec<u32> = w.iter().map(|&b| self.const_bits(k, b)).collect();
            let t = self.vecty(k, 4);
            self.m.global(Op::ConstantComposite, Some(t), &comps)
        } else {
            let raw = self.load_reg(o)?;
            let sw = match o.select {
                Select::Swizzle(w) => Some(w),
                Select::Scalar(c) => Some([c; 4]),
                _ => None,
            };
            let raw = match sw {
                Some(w) if w != [0, 1, 2, 3] => {
                    let c: Vec<u32> = w.iter().map(|&x| x as u32).collect();
                    self.shuffle(raw, raw, K::F, &c)
                }
                _ => raw,
            };
            self.bitcast(raw, K::F, k, 4)
        };
        let t = self.vecty(k, 4);
        if matches!(o.modifier, Modifier::Abs | Modifier::AbsNeg) {
            v = match k {
                K::F => self.ext(t, GLSL_FABS, &[v]),
                _ => self.ext(t, GLSL_SABS, &[v]),
            };
        }
        if matches!(o.modifier, Modifier::Neg | Modifier::AbsNeg) {
            v = match k {
                K::F => self.def(Op::FNegate, t, &[v]),
                _ => self.def(Op::SNegate, t, &[v]),
            };
        }
        Ok(v)
    }

    /// The scalar a source selects (component 0 of its swizzled value).
    fn src_scalar(&mut self, o: &Operand, k: K) -> R<u32> {
        let v = self.src(o, k)?;
        Ok(self.extract(v, k, 0))
    }

    /// Writes `val` (a `vec4` of float bits) through the destination's write mask.
    fn write(&mut self, dst: &Operand, val: u32, sat: bool) -> R<()> {
        let Some(p) = self.reg_ptr(dst)? else {
            return Ok(());
        };
        let v4f = self.vecty(K::F, 4);
        let mut val = val;
        if sat {
            let (z, o) = (
                self.splat_const(K::F, 0),
                self.splat_const(K::F, 1f32.to_bits()),
            );
            val = self.ext(v4f, GLSL_FCLAMP, &[val, z, o]);
        }
        let mask = match dst.select {
            Select::Mask(m) => m,
            _ => 0xf,
        };
        if mask == 0xf {
            self.push(Op::Store, &[p, val]);
        } else if mask != 0 {
            let old = self.def(Op::Load, v4f, &[p]);
            let comps: Vec<u32> = (0..4)
                .map(|c| if mask >> c & 1 != 0 { 4 + c } else { c })
                .collect();
            let merged = self.shuffle(old, val, K::F, &comps);
            self.push(Op::Store, &[p, merged]);
        }
        Ok(())
    }

    /// Results of kind `k` are bitcast to float bits and written.
    fn write_k(&mut self, dst: &Operand, val: u32, k: K, sat: bool) -> R<()> {
        let v = self.bitcast(val, k, K::F, 4);
        self.write(dst, v, sat)
    }

    // ------------------------------------------------------------------ instructions

    fn ops(i: &Inst, n: usize) -> R<&[Operand]> {
        if i.operands.len() < n {
            return un(format!("{}: operand count", i.name().unwrap_or("?")));
        }
        Ok(&i.operands)
    }

    fn cond(&mut self, i: &Inst, o: &Operand) -> R<u32> {
        let x = self.src_scalar(o, K::U)?;
        let z = self.cu(0);
        let b = self.boolty(1);
        let nonzero = i.control & (1 << 7) != 0;
        Ok(self.def(if nonzero { Op::INotEqual } else { Op::IEqual }, b, &[x, z]))
    }

    fn mask_select(&mut self, cmp: u32) -> u32 {
        let (ones, z) = (self.splat_const(K::U, !0), self.splat_const(K::U, 0));
        let t = self.vecty(K::U, 4);
        let u = self.def(Op::Select, t, &[cmp, ones, z]);
        self.bitcast(u, K::U, K::F, 4)
    }

    fn alu(&mut self, i: &Inst) -> R<()> {
        let name = i.name().unwrap_or("");
        let sat = i.saturate();
        let o = &i.operands;
        let tf = self.vecty(K::F, 4);
        let tu = self.vecty(K::U, 4);
        let ti = self.vecty(K::I, 4);
        let tb = self.boolty(4);
        match name {
            "mov" => {
                Self::ops(i, 2)?;
                let a = self.src(&o[1], K::F)?;
                self.write(&o[0], a, sat)
            }
            "add" | "mul" | "div" | "min" | "max" => {
                Self::ops(i, 3)?;
                let (a, b) = (self.src(&o[1], K::F)?, self.src(&o[2], K::F)?);
                let r = match name {
                    "add" => self.def(Op::FAdd, tf, &[a, b]),
                    "mul" => self.def(Op::FMul, tf, &[a, b]),
                    "div" => self.def(Op::FDiv, tf, &[a, b]),
                    // Direct3D returns the other operand when one is NaN.
                    "min" => self.ext(tf, GLSL_NMIN, &[a, b]),
                    _ => self.ext(tf, GLSL_NMAX, &[a, b]),
                };
                self.write(&o[0], r, sat)
            }
            "mad" => {
                Self::ops(i, 4)?;
                let (a, b, c) = (
                    self.src(&o[1], K::F)?,
                    self.src(&o[2], K::F)?,
                    self.src(&o[3], K::F)?,
                );
                let m = self.def(Op::FMul, tf, &[a, b]);
                let r = self.def(Op::FAdd, tf, &[m, c]);
                self.write(&o[0], r, sat)
            }
            "dp2" | "dp3" | "dp4" => {
                Self::ops(i, 3)?;
                let n = (name.as_bytes()[2] - b'0') as u32;
                let (a, b) = (self.src(&o[1], K::F)?, self.src(&o[2], K::F)?);
                let comps: Vec<u32> = (0..n).collect();
                let (a, b) = if n < 4 {
                    (
                        self.shuffle(a, a, K::F, &comps),
                        self.shuffle(b, b, K::F, &comps),
                    )
                } else {
                    (a, b)
                };
                let f = self.scalar(K::F);
                let d = self.def(Op::Dot, f, &[a, b]);
                let r = self.splat(d, K::F);
                self.write(&o[0], r, sat)
            }
            "rsq" | "sqrt" | "frc" | "exp" | "log" | "round_ne" | "round_ni" | "round_pi"
            | "round_z" => {
                Self::ops(i, 2)?;
                let a = self.src(&o[1], K::F)?;
                let e = match name {
                    "rsq" => GLSL_RSQRT,
                    "sqrt" => GLSL_SQRT,
                    "frc" => GLSL_FRACT,
                    "exp" => GLSL_EXP2,
                    "log" => GLSL_LOG2,
                    "round_ne" => GLSL_ROUND_EVEN,
                    "round_ni" => GLSL_FLOOR,
                    "round_pi" => GLSL_CEIL,
                    _ => GLSL_TRUNC,
                };
                let r = self.ext(tf, e, &[a]);
                self.write(&o[0], r, sat)
            }
            "rcp" => {
                Self::ops(i, 2)?;
                let a = self.src(&o[1], K::F)?;
                let one = self.splat_const(K::F, 1f32.to_bits());
                let r = self.def(Op::FDiv, tf, &[one, a]);
                self.write(&o[0], r, sat)
            }
            "sincos" => {
                Self::ops(i, 3)?;
                let a = self.src(&o[2], K::F)?;
                if o[0].ty != ty::NULL {
                    let s = self.ext(tf, GLSL_SIN, &[a]);
                    self.write(&o[0], s, false)?;
                }
                if o[1].ty != ty::NULL {
                    let c = self.ext(tf, GLSL_COS, &[a]);
                    self.write(&o[1], c, false)?;
                }
                Ok(())
            }
            "deriv_rtx" | "deriv_rty" | "deriv_rtx_coarse" | "deriv_rty_coarse"
            | "deriv_rtx_fine" | "deriv_rty_fine" => {
                Self::ops(i, 2)?;
                if !self.pixel {
                    return un("derivative outside a pixel shader");
                }
                let a = self.src(&o[1], K::F)?;
                let (op, cap) = match name {
                    "deriv_rtx" => (Op::DPdx, false),
                    "deriv_rty" => (Op::DPdy, false),
                    "deriv_rtx_coarse" => (Op::DPdxCoarse, true),
                    "deriv_rty_coarse" => (Op::DPdyCoarse, true),
                    "deriv_rtx_fine" => (Op::DPdxFine, true),
                    _ => (Op::DPdyFine, true),
                };
                if cap {
                    self.m.capability(Capability::DerivativeControl);
                }
                let r = self.def(op, tf, &[a]);
                self.write(&o[0], r, sat)
            }
            "lt" | "ge" | "eq" | "ne" => {
                Self::ops(i, 3)?;
                let (a, b) = (self.src(&o[1], K::F)?, self.src(&o[2], K::F)?);
                let op = match name {
                    "lt" => Op::FOrdLessThan,
                    "ge" => Op::FOrdGreaterThanEqual,
                    "eq" => Op::FOrdEqual,
                    _ => Op::FUnordNotEqual,
                };
                let c = self.def(op, tb, &[a, b]);
                let r = self.mask_select(c);
                self.write(&o[0], r, false)
            }
            "ieq" | "ine" | "ilt" | "ige" | "ult" | "uge" => {
                Self::ops(i, 3)?;
                let k = if name.starts_with('u') { K::U } else { K::I };
                let (a, b) = (self.src(&o[1], k)?, self.src(&o[2], k)?);
                let op = match name {
                    "ieq" => Op::IEqual,
                    "ine" => Op::INotEqual,
                    "ilt" => Op::SLessThan,
                    "ige" => Op::SGreaterThanEqual,
                    "ult" => Op::ULessThan,
                    _ => Op::UGreaterThanEqual,
                };
                let c = self.def(op, tb, &[a, b]);
                let r = self.mask_select(c);
                self.write(&o[0], r, false)
            }
            "movc" => {
                Self::ops(i, 4)?;
                let c = self.src(&o[1], K::U)?;
                let z = self.splat_const(K::U, 0);
                let cb = self.def(Op::INotEqual, tb, &[c, z]);
                let (a, b) = (self.src(&o[2], K::F)?, self.src(&o[3], K::F)?);
                let r = self.def(Op::Select, tf, &[cb, a, b]);
                self.write(&o[0], r, sat)
            }
            "and" | "or" | "xor" | "iadd" | "imul" | "umul" => {
                // imul/umul with a null high half only
                let (d, a, b) = if matches!(name, "imul" | "umul") {
                    Self::ops(i, 4)?;
                    if o[0].ty != ty::NULL {
                        return self.mul_ext(i, name == "imul");
                    }
                    (&o[1], &o[2], &o[3])
                } else {
                    Self::ops(i, 3)?;
                    (&o[0], &o[1], &o[2])
                };
                let (x, y) = (self.src(a, K::U)?, self.src(b, K::U)?);
                let op = match name {
                    "and" => Op::BitwiseAnd,
                    "or" => Op::BitwiseOr,
                    "xor" => Op::BitwiseXor,
                    "iadd" => Op::IAdd,
                    _ => Op::IMul,
                };
                let r = self.def(op, tu, &[x, y]);
                self.write_k(d, r, K::U, false)
            }
            "not" | "ineg" => {
                Self::ops(i, 2)?;
                let a = self.src(&o[1], K::U)?;
                let r = self.def(if name == "not" { Op::Not } else { Op::SNegate }, tu, &[a]);
                self.write_k(&o[0], r, K::U, false)
            }
            "ishl" | "ishr" | "ushr" => {
                Self::ops(i, 3)?;
                let k = if name == "ishr" { K::I } else { K::U };
                let a = self.src(&o[1], k)?;
                let s = self.src(&o[2], K::U)?;
                let m31 = self.splat_const(K::U, 31);
                let s = self.def(Op::BitwiseAnd, tu, &[s, m31]);
                let (op, t) = match name {
                    "ishl" => (Op::ShiftLeftLogical, tu),
                    "ishr" => (Op::ShiftRightArithmetic, ti),
                    _ => (Op::ShiftRightLogical, tu),
                };
                let r = self.def(op, t, &[a, s]);
                self.write_k(&o[0], r, k, false)
            }
            "imax" | "imin" | "umax" | "umin" => {
                Self::ops(i, 3)?;
                let k = if name.starts_with('u') { K::U } else { K::I };
                let (a, b) = (self.src(&o[1], k)?, self.src(&o[2], k)?);
                let e = match name {
                    "imax" => GLSL_SMAX,
                    "imin" => GLSL_SMIN,
                    "umax" => GLSL_UMAX,
                    _ => GLSL_UMIN,
                };
                let t = self.vecty(k, 4);
                let r = self.ext(t, e, &[a, b]);
                self.write_k(&o[0], r, k, false)
            }
            "imad" | "umad" => {
                Self::ops(i, 4)?;
                let (x, y, z) = (
                    self.src(&o[1], K::U)?,
                    self.src(&o[2], K::U)?,
                    self.src(&o[3], K::U)?,
                );
                let m = self.def(Op::IMul, tu, &[x, y]);
                let r = self.def(Op::IAdd, tu, &[m, z]);
                self.write_k(&o[0], r, K::U, false)
            }
            "itof" | "utof" => {
                Self::ops(i, 2)?;
                let k = if name == "itof" { K::I } else { K::U };
                let a = self.src(&o[1], k)?;
                let r = self.def(
                    if k == K::I {
                        Op::ConvertSToF
                    } else {
                        Op::ConvertUToF
                    },
                    tf,
                    &[a],
                );
                self.write(&o[0], r, false)
            }
            "ftoi" | "ftou" => {
                Self::ops(i, 2)?;
                let a = self.src(&o[1], K::F)?;
                // Direct3D saturates to the integer range and turns NaN into 0 (Vulkan leaves
                // both undefined): clamp to the largest floats that convert exactly, then
                // pick the top value for inputs at or past 2^31 (2^32), and 0 for NaN.
                let (op, k, t, lo, hi, top, max) = if name == "ftoi" {
                    let lo = -2_147_483_648.0f32;
                    (
                        Op::ConvertFToS,
                        K::I,
                        ti,
                        lo,
                        2_147_483_520.0f32,
                        -lo,
                        i32::MAX as u32,
                    )
                } else {
                    (
                        Op::ConvertFToU,
                        K::U,
                        tu,
                        0.0,
                        4_294_967_040.0,
                        4_294_967_296.0,
                        u32::MAX,
                    )
                };
                let (lo, hi) = (
                    self.splat_const(K::F, lo.to_bits()),
                    self.splat_const(K::F, hi.to_bits()),
                );
                let c = self.ext(tf, GLSL_NCLAMP, &[a, lo, hi]);
                let r = self.def(op, t, &[c]);
                let top = self.splat_const(K::F, top.to_bits());
                let big = self.def(Op::FOrdGreaterThanEqual, tb, &[a, top]);
                let max = self.splat_const(k, max);
                let r = self.def(Op::Select, t, &[big, max, r]);
                let nan = self.def(Op::IsNan, tb, &[a]);
                let z = self.splat_const(k, 0);
                let r = self.def(Op::Select, t, &[nan, z, r]);
                self.write_k(&o[0], r, k, false)
            }
            n => self.bitops(i, n),
        }
    }

    // ------------------------------------------------------------------ textures

    fn coord_comps(dim: u32, arrayed: bool) -> u32 {
        (match dim {
            1 | 2 | 7 => 1,
            3 | 4 | 8 | 9 => 2,
            _ => 3,
        }) + arrayed as u32
    }

    /// `ConstOffset` from the sample-controls extended token (`(u, v, w)` signed 4 bits).
    fn offset(&mut self, i: &Inst, comps: u32) -> Option<u32> {
        let e = i.ext.iter().find(|e| *e & 0x3f == 1)?;
        let sx = |v: u32| (((v & 0xf) << 28) as i32 >> 28) as u32;
        let vals = [sx(e >> 9), sx(e >> 13), sx(e >> 17)];
        if vals.iter().all(|v| *v == 0) {
            return None;
        }
        let parts: Vec<u32> = vals[..comps as usize]
            .iter()
            .map(|&v| self.const_bits(K::I, v))
            .collect();
        let t = self.vecty(K::I, comps);
        Some(if comps == 1 {
            parts[0]
        } else {
            self.m.global(Op::ConstantComposite, Some(t), &parts)
        })
    }

    fn sample(&mut self, i: &Inst) -> R<()> {
        let name = i.name().unwrap_or("");
        let o = &i.operands;
        // gather4_po[_c] carries its offset before the texture
        let po = name.starts_with("gather4_po");
        let ti = if po { 3 } else { 2 };
        let extra = match name {
            "sample" | "gather4" | "gather4_po" => 0,
            "sample_d" => 2,
            _ => 1,
        };
        Self::ops(i, 4 + po as usize + extra)?;
        let (Some(treg), Some(sreg)) = (o[ti].reg(), o[ti + 1].reg()) else {
            return un("sample resource");
        };
        let Some(tex) = self.texs.get(&treg) else {
            return un("undeclared texture");
        };
        let (tvar, dim, arrayed, ret) = (tex.var, tex.dim, tex.arrayed, tex.ret);
        let Some(&svar) = self.samplers.get(&sreg) else {
            return un("undeclared sampler");
        };
        if dim == 1 {
            return un("sample of a buffer");
        }
        let n = Self::coord_comps(dim, arrayed);
        let ac = self.src(&o[1], K::F)?;
        let coord = if n == 1 {
            self.extract(ac, K::F, 0)
        } else {
            let c: Vec<u32> = (0..n).collect();
            self.shuffle(ac, ac, K::F, &c)
        };
        let img_ty = match self.m_image_type(tvar) {
            Some(t) => t,
            None => return un("image type"),
        };
        let st = self.m.global(Op::TypeSampledImage, None, &[img_ty]);
        let img = self.def(Op::Load, img_ty, &[tvar]);
        let sty = self.m.global(Op::TypeSampler, None, &[]);
        let samp = self.def(Op::Load, sty, &[svar]);
        let si = self.def(Op::SampledImage, st, &[img, samp]);
        let tf = self.vecty(K::F, 4);
        let tfs = self.scalar(K::F);
        let off_comps = match dim {
            2 | 7 => 1,
            5 => 3,
            6 | 10 => 0,
            _ => 2,
        };
        let off = if off_comps > 0 && !po {
            self.offset(i, off_comps)
        } else {
            None
        };
        let gather = name.starts_with("gather4");
        let mut args = vec![si, coord];
        let mut mask = 0u32;
        let mut tail: Vec<u32> = Vec::new();
        let zero = self.cf(0.0);
        let mut explicit = !self.pixel;
        let mut dref = None;
        match name {
            "sample_l" => {
                tail.push(self.src_scalar(&o[4], K::F)?);
                mask |= 2;
                explicit = true;
            }
            "sample_b" => {
                tail.push(self.src_scalar(&o[4], K::F)?);
                if self.pixel {
                    mask |= 1;
                } else {
                    // no implicit derivatives: the bias becomes the level
                    mask |= 2;
                    explicit = true;
                }
            }
            "sample_d" => {
                let n3 = n - arrayed as u32;
                let (dx, dy) = (self.src(&o[4], K::F)?, self.src(&o[5], K::F)?);
                let cut = |s: &mut Self, v: u32| {
                    if n3 == 1 {
                        s.extract(v, K::F, 0)
                    } else {
                        let c: Vec<u32> = (0..n3).collect();
                        s.shuffle(v, v, K::F, &c)
                    }
                };
                tail.push(cut(self, dx));
                tail.push(cut(self, dy));
                mask |= 4;
                explicit = true;
            }
            "gather4_c" | "gather4_po_c" => {
                dref = Some(self.src_scalar(&o[4 + po as usize], K::F)?);
            }
            "sample_c" | "sample_c_lz" => {
                dref = Some(self.src_scalar(&o[4], K::F)?);
                if name == "sample_c_lz" {
                    explicit = true;
                }
            }
            _ => {}
        }
        if explicit && mask & 6 == 0 && !gather {
            // a vertex shader or `_lz`: base level
            tail.insert(0, zero);
            mask |= 2;
        }
        // image operands in bit order: Bias, Lod, Grad, ConstOffset
        if let Some(c) = off {
            tail.push(c);
            mask |= 8;
        }
        if gather {
            if po {
                // a computed offset: the `Offset` operand follows `ConstOffset`
                self.m.capability(Capability::ImageGatherExtended);
                let oc = self.src(&o[2], K::I)?;
                tail.push(self.shuffle(oc, oc, K::I, &[0, 1]));
                mask |= 0x10;
            }
            let mut v = vec![si, coord];
            let op = if let Some(d) = dref {
                v.push(d);
                Op::ImageDrefGather
            } else {
                // the channel is the sampler operand's component
                let comp = match o[ti + 1].select {
                    Select::Scalar(c) => c as u32,
                    _ => 0,
                };
                v.push(self.cu(comp));
                Op::ImageGather
            };
            if mask != 0 {
                v.push(mask);
                v.extend(tail);
            }
            let r = self.def(op, tf, &v);
            let r = self.swizzle_result(r, &o[ti]);
            return self.write(&o[0], r, i.saturate());
        }
        let r = if let Some(d) = dref {
            let op = if explicit {
                Op::ImageSampleDrefExplicitLod
            } else {
                Op::ImageSampleDrefImplicitLod
            };
            args.push(d);
            if mask != 0 {
                args.push(mask);
                args.extend(tail);
            }
            let s = self.def(op, tfs, &args);
            self.splat(s, K::F)
        } else {
            let op = if explicit {
                Op::ImageSampleExplicitLod
            } else {
                Op::ImageSampleImplicitLod
            };
            if mask != 0 {
                args.push(mask);
                args.extend(tail);
            }
            let rt = self.vec_of(ret);
            let r = self.def(op, rt, &args);
            // integer textures return integer bits
            self.bitcast(r, ret, K::F, 4)
        };
        let r = self.swizzle_result(r, &o[ti]);
        self.write(&o[0], r, i.saturate())
    }

    /// `lod`: `(clamped level, unclamped level, 0, 0)`, picked by the texture's swizzle.
    fn lod(&mut self, i: &Inst) -> R<()> {
        let o = Self::ops(i, 4)?;
        let (Some(treg), Some(sreg)) = (o[2].reg(), o[3].reg()) else {
            return un("lod resource");
        };
        let Some(tex) = self.texs.get(&treg) else {
            return un("undeclared texture");
        };
        let (tvar, dim, arrayed) = (tex.var, tex.dim, tex.arrayed);
        let Some(&svar) = self.samplers.get(&sreg) else {
            return un("undeclared sampler");
        };
        if dim == 1 || !self.pixel {
            return un("lod outside a pixel shader or of a buffer");
        }
        self.m.capability(Capability::ImageQuery);
        let n = Self::coord_comps(dim, arrayed) - arrayed as u32;
        let ac = self.src(&o[1], K::F)?;
        let coord = if n == 1 {
            self.extract(ac, K::F, 0)
        } else {
            let c: Vec<u32> = (0..n).collect();
            self.shuffle(ac, ac, K::F, &c)
        };
        let Some(img_ty) = self.m_image_type(tvar) else {
            return un("image type");
        };
        let st = self.m.global(Op::TypeSampledImage, None, &[img_ty]);
        let img = self.def(Op::Load, img_ty, &[tvar]);
        let sty = self.m.global(Op::TypeSampler, None, &[]);
        let samp = self.def(Op::Load, sty, &[svar]);
        let si = self.def(Op::SampledImage, st, &[img, samp]);
        let v2 = self.vecty(K::F, 2);
        let l = self.def(Op::ImageQueryLod, v2, &[si, coord]);
        let (a, b) = (self.extract(l, K::F, 0), self.extract(l, K::F, 1));
        let z = self.cf(0.0);
        let r = self.construct(K::F, &[a, b, z, z]);
        let r = self.swizzle_result(r, &o[2]);
        self.write(&o[0], r, false)
    }

    /// `sampleinfo`: the sample count of a multisampled texture (0 for another resource), or
    /// of the rasterizer (specialization constant 0, 1 by default).
    fn sampleinfo(&mut self, i: &Inst) -> R<()> {
        let o = Self::ops(i, 2)?;
        let u = self.scalar(K::U);
        let n = if o[1].ty == ty::RASTERIZER {
            match self.rast_samples {
                Some(v) => v,
                None => {
                    let sc = self.m.global(Op::SpecConstant, Some(u), &[1]);
                    self.m.decorate(sc, Decoration::SpecId, &[0]);
                    self.rast_samples = Some(sc);
                    sc
                }
            }
        } else {
            match o[1].reg().and_then(|r| self.texs.get(&r)) {
                Some(t) if t.ms => {
                    let var = t.var;
                    self.m.capability(Capability::ImageQuery);
                    let img_ty = self.img_types[&var];
                    let img = self.def(Op::Load, img_ty, &[var]);
                    self.def(Op::ImageQuerySamples, u, &[img])
                }
                Some(_) => self.cu(0),
                None => return un("undeclared texture"),
            }
        };
        let v = self.splat(n, K::U);
        let r = if i.control & 1 != 0 {
            self.bitcast(v, K::U, K::F, 4)
        } else {
            let tf = self.vecty(K::F, 4);
            self.def(Op::ConvertUToF, tf, &[v])
        };
        let r = self.swizzle_result(r, &o[1]);
        self.write(&o[0], r, false)
    }

    fn vec_of(&mut self, k: K) -> u32 {
        self.vecty(k, 4)
    }

    fn m_image_type(&mut self, var: u32) -> Option<u32> {
        // the image type is the pointee of the variable's pointer; recorded at declaration
        self.img_types.get(&var).copied()
    }

    fn swizzle_result(&mut self, r: u32, res: &Operand) -> u32 {
        match res.select {
            Select::Swizzle(w) if w != [0, 1, 2, 3] => {
                let c: Vec<u32> = w.iter().map(|&x| x as u32).collect();
                self.shuffle(r, r, K::F, &c)
            }
            _ => r,
        }
    }

    fn load_texel(&mut self, i: &Inst) -> R<()> {
        let o = &i.operands;
        Self::ops(i, 3)?;
        let Some(treg) = o[2].reg() else {
            return un("ld resource");
        };
        let Some(tex) = self.texs.get(&treg) else {
            return un("undeclared texture");
        };
        let (tvar, dim, arrayed, ret) = (tex.var, tex.dim, tex.arrayed, tex.ret);
        let img_ty = match self.m_image_type(tvar) {
            Some(t) => t,
            None => return un("image type"),
        };
        let n = Self::coord_comps(dim, arrayed);
        let ac = self.src(&o[1], K::I)?;
        let coord = if n == 1 {
            self.extract(ac, K::I, 0)
        } else {
            let c: Vec<u32> = (0..n).collect();
            self.shuffle(ac, ac, K::I, &c)
        };
        let img = self.def(Op::Load, img_ty, &[tvar]);
        let mut args = vec![img, coord];
        if dim != 1 {
            let lod = self.extract(ac, K::I, n);
            let off_comps = match dim {
                2 | 7 => 1,
                5 => 3,
                _ => 2,
            };
            match self.offset(i, off_comps) {
                Some(off) => {
                    // `Lod`, then `ConstOffset`
                    args.extend([2 | 8, lod, off]);
                }
                None => args.extend([2, lod]),
            }
        }
        let t = self.vecty(ret, 4);
        let r = self.def(Op::ImageFetch, t, &args);
        let r = self.bitcast(r, ret, K::F, 4);
        let r = self.swizzle_result(r, &o[2]);
        self.write(&o[0], r, false)
    }

    // ------------------------------------------------------------------ control flow

    fn epilogue(&mut self) {
        if self.stage == Stage::Hull && self.tess.phase != Some(PhaseKind::ControlPoint) {
            return;
        }
        let v4f = self.vecty(K::F, 4);
        let mut regs: Vec<u32> = self.outputs.keys().copied().collect();
        regs.sort_unstable();
        for r in regs {
            let (shadow, var, kind) = {
                let o = &self.outputs[&r];
                (o.shadow, o.var, o.kind)
            };
            let v = self.def(Op::Load, v4f, &[shadow]);
            let mut var = var;
            let v = match kind {
                OutKind::CpArray(k) => {
                    let inv = self.invocation_id();
                    let vt = self.vec_of(k);
                    let pt = self.ptr(StorageClass::Output, vt);
                    var = self.def(Op::AccessChain, pt, &[var, inv]);
                    self.bitcast(v, K::F, k, 4)
                }
                OutKind::Vec(k) => self.bitcast(v, K::F, k, 4),
                OutKind::Position => v,
                OutKind::Scalar(k) => {
                    let x = self.extract(v, K::F, 0);
                    self.bitcast(x, K::F, k, 1)
                }
            };
            self.push(Op::Store, &[var, v]);
        }
        if let (Some(s), Some(var)) = (self.depth_shadow, self.depth_var) {
            let v = self.def(Op::Load, v4f, &[s]);
            let x = self.extract(v, K::F, 0);
            self.push(Op::Store, &[var, x]);
        }
    }

    fn control(&mut self, i: &Inst) -> R<bool> {
        let name = i.name().unwrap_or("");
        match name {
            "if" => {
                Self::ops(i, 1)?;
                let c = self.cond(i, &i.operands[0])?;
                let (then, els, merge) = (self.m.id(), self.m.id(), self.m.id());
                self.push(Op::SelectionMerge, &[merge, 0]);
                self.terminate(Op::BranchConditional, &[c, then, els]);
                self.label(then);
                self.frames.push(Frame::If {
                    merge,
                    els,
                    has_else: false,
                });
            }
            "else" => {
                let Some(Frame::If {
                    merge,
                    els,
                    has_else,
                }) = self.frames.last_mut()
                else {
                    return un("else without if");
                };
                *has_else = true;
                let (merge, els) = (*merge, *els);
                if !self.term {
                    self.terminate(Op::Branch, &[merge]);
                }
                self.label(els);
            }
            "endif" => {
                let Some(Frame::If {
                    merge,
                    els,
                    has_else,
                }) = self.frames.pop()
                else {
                    return un("endif without if");
                };
                if !self.term {
                    self.terminate(Op::Branch, &[merge]);
                }
                if !has_else {
                    self.label(els);
                    self.terminate(Op::Branch, &[merge]);
                }
                self.label(merge);
            }
            "loop" => {
                let (head, body, cont, merge) =
                    (self.m.id(), self.m.id(), self.m.id(), self.m.id());
                self.terminate(Op::Branch, &[head]);
                self.label(head);
                self.push(Op::LoopMerge, &[merge, cont, 0]);
                self.terminate(Op::Branch, &[body]);
                self.label(body);
                self.frames.push(Frame::Loop { merge, cont });
                self.loop_heads.push(head);
            }
            "endloop" => {
                let Some(Frame::Loop { merge, cont }) = self.frames.pop() else {
                    return un("endloop without loop");
                };
                let head = self.loop_heads.pop().unwrap_or(0);
                if !self.term {
                    self.terminate(Op::Branch, &[cont]);
                }
                self.label(cont);
                self.terminate(Op::Branch, &[head]);
                self.label(merge);
            }
            "break" | "continue" | "breakc" | "continuec" => {
                let is_break = name.starts_with("break");
                let Some(target) = self.frames.iter().rev().find_map(|f| match f {
                    Frame::Loop { merge, cont } => Some(if is_break { *merge } else { *cont }),
                    Frame::Switch { merge, .. } if is_break => Some(*merge),
                    _ => None,
                }) else {
                    return un(format!("{name} outside a loop"));
                };
                if name.ends_with('c') {
                    Self::ops(i, 1)?;
                    let c = self.cond(i, &i.operands[0])?;
                    let (then, after) = (self.m.id(), self.m.id());
                    self.push(Op::SelectionMerge, &[after, 0]);
                    self.terminate(Op::BranchConditional, &[c, then, after]);
                    self.label(then);
                    self.terminate(Op::Branch, &[target]);
                    self.label(after);
                } else {
                    self.terminate(Op::Branch, &[target]);
                }
            }
            "switch" => {
                Self::ops(i, 1)?;
                let sel = self.src_scalar(&i.operands[0], K::U)?;
                let merge = self.m.id();
                let mut cases: Vec<(Option<u32>, u32)> = Vec::new();
                for v in self.scan_switch() {
                    if !cases.iter().any(|c| c.0 == v) {
                        let l = self.m.id();
                        cases.push((v, l));
                    }
                }
                let default = cases.iter().find(|c| c.0.is_none()).map_or(merge, |c| c.1);
                let mut ops = vec![sel, default];
                for (v, l) in &cases {
                    if let Some(v) = v {
                        ops.extend([*v, *l]);
                    }
                }
                self.push(Op::SelectionMerge, &[merge, 0]);
                self.terminate(Op::Switch, &ops);
                self.frames.push(Frame::Switch { merge, cases });
            }
            "case" | "default" => {
                let want = if name == "case" {
                    Self::ops(i, 1)?;
                    Some(i.operands[0].imm.first().copied().unwrap_or(0))
                } else {
                    None
                };
                let Some(Frame::Switch { cases, .. }) = self.frames.last() else {
                    return un(format!("{name} outside a switch"));
                };
                let Some(l) = cases.iter().find(|c| c.0 == want).map(|c| c.1) else {
                    return un("case not scanned");
                };
                self.label(l);
            }
            "endswitch" => {
                let Some(Frame::Switch { merge, .. }) = self.frames.pop() else {
                    return un("endswitch without switch");
                };
                self.label(merge);
            }
            "ret" | "retc" => {
                if name == "retc" {
                    Self::ops(i, 1)?;
                    let c = self.cond(i, &i.operands[0])?;
                    let (then, after) = (self.m.id(), self.m.id());
                    self.push(Op::SelectionMerge, &[after, 0]);
                    self.terminate(Op::BranchConditional, &[c, then, after]);
                    self.label(then);
                    self.epilogue();
                    self.terminate(Op::Return, &[]);
                    self.label(after);
                } else if self.frames.is_empty() {
                    return Ok(true);
                } else {
                    self.epilogue();
                    self.terminate(Op::Return, &[]);
                }
            }
            "discard" => {
                if !self.pixel {
                    return un("discard in a vertex shader");
                }
                Self::ops(i, 1)?;
                let c = self.cond(i, &i.operands[0])?;
                let (then, after) = (self.m.id(), self.m.id());
                self.push(Op::SelectionMerge, &[after, 0]);
                self.terminate(Op::BranchConditional, &[c, then, after]);
                self.label(then);
                self.terminate(Op::Kill, &[]);
                self.label(after);
            }
            n => return un(format!("opcode {n}")),
        }
        Ok(false)
    }

    fn run(&mut self) -> R<Vec<u32>> {
        let void = self.m.global(Op::TypeVoid, None, &[]);
        let fnty = self.m.global(Op::TypeFunction, None, &[void]);
        let fid = self.m.id();
        let entry = self.m.id();
        let hull = self.stage == Stage::Hull;
        if hull {
            self.start_hull(void, fnty);
        } else {
            self.code.extend(inst(Op::Label, &[entry]));
        }
        let prog = self.prog;
        for (idx, i) in prog.insts.iter().enumerate() {
            self.cur = idx;
            if !i.valid {
                return un("undecoded instruction");
            }
            let Some(name) = i.name() else {
                return un(format!("unknown opcode {}", i.opcode));
            };
            if hull
                && !self.tess.open
                && !name.starts_with("dcl_")
                && !name.starts_with("hs_")
                && name != "nop"
                && name != "customdata"
            {
                return un("code outside a hull phase");
            }
            match name {
                "hs_decls" | "dcl_hs_max_tessfactor" => {}
                "hs_control_point_phase" => self.begin_phase(PhaseKind::ControlPoint)?,
                "hs_fork_phase" => self.begin_phase(PhaseKind::Fork)?,
                "hs_join_phase" => self.begin_phase(PhaseKind::Join)?,
                "dcl_input_control_point_count" => self.tess.in_count = i.control & 0x3f,
                "dcl_output_control_point_count" => self.tess.out_count = i.control & 0x3f,
                "dcl_tessellator_domain" => self.tess.domain = i.control & 7,
                "dcl_tessellator_partitioning" => self.tess.partition = i.control & 7,
                "dcl_tessellator_output_primitive" => self.tess.prim = i.control & 7,
                "dcl_hs_fork_phase_instance_count" | "dcl_hs_join_phase_instance_count" => {
                    if let Some(p) = self.tess.phases.last_mut() {
                        p.instances = i.imm.first().copied().unwrap_or(1).clamp(1, 256);
                    }
                }
                "dcl_globalFlags" | "nop" | "dcl_index_range" => {}
                "dcl_temps" => self.declare_temps(i.imm.first().copied().unwrap_or(0)),
                "dcl_indexableTemp" => self.declare_indexable(i)?,
                "customdata" => {
                    if i.control == 3 {
                        self.declare_icb(i)?;
                    }
                }
                "dcl_input" | "dcl_input_ps" | "dcl_input_siv" | "dcl_input_sgv"
                | "dcl_input_ps_siv" | "dcl_input_ps_sgv" => self.declare_input(i)?,
                "dcl_output" | "dcl_output_siv" | "dcl_output_sgv" => self.declare_output(i)?,
                "dcl_constantbuffer" => self.declare_cbuffer(i)?,
                "dcl_resource" => self.declare_resource(i)?,
                "dcl_sampler" => self.declare_sampler(i)?,
                "dcl_thread_group" => {
                    for (d, v) in self.local_size.iter_mut().zip(&i.imm) {
                        *d = (*v).max(1);
                    }
                }
                "dcl_uav_typed" => self.declare_uav_typed(i)?,
                "dcl_uav_raw"
                | "dcl_uav_structured"
                | "dcl_resource_raw"
                | "dcl_resource_structured" => self.declare_buffer(i)?,
                "dcl_tgsm_raw" | "dcl_tgsm_structured" => self.declare_tgsm(i)?,
                "ld_raw" | "ld_structured" => self.mem_load(i, name == "ld_structured")?,
                "store_raw" | "store_structured" => {
                    self.mem_store(i, name == "store_structured")?
                }
                "ld_uav_typed" => self.ld_uav(i)?,
                "store_uav_typed" => self.st_uav(i)?,
                "ld_ms" => self.load_ms(i)?,
                "resinfo" => self.resinfo(i)?,
                "samplepos" => self.samplepos(i)?,
                "bufinfo" => self.bufinfo(i)?,
                "sync" => self.sync(i),
                n if n.starts_with("atomic_") || n.starts_with("imm_atomic_") => self.atomic(i)?,
                "sample" | "sample_l" | "sample_b" | "sample_d" | "sample_c" | "sample_c_lz"
                | "gather4" | "gather4_c" | "gather4_po" | "gather4_po_c" => self.sample(i)?,
                "lod" => self.lod(i)?,
                "sampleinfo" => self.sampleinfo(i)?,
                "ld" => self.load_texel(i)?,
                "if" | "else" | "endif" | "loop" | "endloop" | "break" | "breakc" | "continue"
                | "continuec" | "ret" | "retc" | "discard" | "switch" | "case" | "default"
                | "endswitch" => {
                    if self.control(i)? {
                        if hull {
                            self.end_phase()?;
                        } else {
                            break;
                        }
                    }
                }
                n if n.starts_with("dcl_") => return un(format!("declaration {n}")),
                _ => self.alu(i)?,
            }
        }
        let fid = if hull {
            self.end_phase()?;
            self.hull_main()?
        } else {
            if !self.term {
                self.epilogue();
                self.terminate(Op::Return, &[]);
            }
            if !self.frames.is_empty() {
                return un("unbalanced control flow");
            }
            let mut f = Vec::new();
            f.extend(inst(Op::Function, &[void, fid, 0, fnty]));
            f.extend(std::mem::take(&mut self.code));
            f.extend(inst(Op::FunctionEnd, &[]));
            self.m.add_function(&f);
            fid
        };
        let model = match self.stage {
            Stage::Pixel => ExecutionModel::Fragment,
            Stage::Compute => ExecutionModel::GLCompute,
            Stage::Hull => ExecutionModel::TessellationControl,
            Stage::Domain => ExecutionModel::TessellationEvaluation,
            Stage::Vertex => ExecutionModel::Vertex,
        };
        let iface = self.iface.clone();
        self.m.entry_point(model, fid, "main", &iface);
        if self.flush_denorms {
            // D3D11 flushes the denormal operands and results of float arithmetic
            self.m.capability(Capability::DenormFlushToZero);
            self.m.extension("SPV_KHR_float_controls");
            self.m
                .exec_mode(fid, ExecutionMode::DenormFlushToZero, &[32]);
        }
        if self.compute {
            let ls = self.local_size;
            self.m.exec_mode(fid, ExecutionMode::LocalSize, &ls);
        }
        if matches!(self.stage, Stage::Hull | Stage::Domain) {
            self.tess_modes(fid)?;
        }
        if self.pixel {
            self.m.exec_mode(fid, ExecutionMode::OriginUpperLeft, &[]);
            if self.depth_var.is_some() {
                self.m.exec_mode(fid, ExecutionMode::DepthReplacing, &[]);
            }
        }
        let m = std::mem::take(&mut self.m);
        Ok(m.finish())
    }
}

// ---------------------------------------------------------------------- tessellation

impl Tx<'_> {
    /// An `Input`/`Output` array of `n` `vec4` of `k` at `loc` (per control point).
    fn io_array(&mut self, k: K, n: u32, class: StorageClass, loc: u32) -> u32 {
        let vt = self.vecty(k, 4);
        let nc = self.cu(n.max(1));
        let arr = self.m.global(Op::TypeArray, None, &[vt, nc]);
        let pt = self.ptr(class, arr);
        let var = self.m.global_var(pt, class, None);
        self.m.decorate(var, Decoration::Location, &[loc]);
        self.iface.push(var);
        var
    }

    /// A per-patch `vec4` of `k` at `loc`.
    fn patch_var(&mut self, k: K, class: StorageClass, loc: u32) -> u32 {
        let vt = self.vecty(k, 4);
        let pt = self.ptr(class, vt);
        let var = self.m.global_var(pt, class, None);
        self.m.decorate(var, Decoration::Location, &[loc]);
        self.m.decorate(var, Decoration::Patch, &[]);
        self.iface.push(var);
        var
    }

    fn builtin_input(&mut self, vt: u32, b: BuiltIn) -> u32 {
        let pt = self.ptr(StorageClass::Input, vt);
        let var = self.m.global_var(pt, StorageClass::Input, None);
        self.m.decorate(var, Decoration::BuiltIn, &[b as u32]);
        self.iface.push(var);
        var
    }

    /// The tessellation control invocation index (`gl_InvocationID`), loaded.
    fn invocation_id(&mut self) -> u32 {
        let var = match self.tess.invocation {
            Some(v) => v,
            None => {
                let u = self.scalar(K::U);
                let v = self.builtin_input(u, BuiltIn::InvocationId);
                self.tess.invocation = Some(v);
                v
            }
        };
        let u = self.scalar(K::U);
        self.def(Op::Load, u, &[var])
    }

    fn tess_level_var(&mut self, inner: bool) -> u32 {
        if let Some(v) = if inner {
            self.tess.inner
        } else {
            self.tess.outer
        } {
            return v;
        }
        let f = self.scalar(K::F);
        let n = self.cu(if inner { 2 } else { 4 });
        let arr = self.m.global(Op::TypeArray, None, &[f, n]);
        let pt = self.ptr(StorageClass::Output, arr);
        let var = self.m.global_var(pt, StorageClass::Output, None);
        let b = if inner {
            BuiltIn::TessLevelInner
        } else {
            BuiltIn::TessLevelOuter
        };
        self.m.decorate(var, Decoration::BuiltIn, &[b as u32]);
        self.m.decorate(var, Decoration::Patch, &[]);
        self.iface.push(var);
        if inner {
            self.tess.inner = Some(var);
        } else {
            self.tess.outer = Some(var);
        }
        var
    }

    fn start_hull(&mut self, void: u32, fnty: u32) {
        self.tess.void = void;
        self.tess.fnty = fnty;
        let u = self.scalar(K::U);
        let pt = self.ptr(StorageClass::Private, u);
        let zero = self.cu(0);
        let v = self.m.global_var(pt, StorageClass::Private, Some(zero));
        self.iface.push(v);
        self.tess.inst_var = Some(v);
        // patch constant outputs are the ones the fork and join phases declare
        let mut phase = None;
        let mut n = 0;
        for i in &self.prog.insts {
            match i.name() {
                Some("hs_control_point_phase") => phase = Some(PhaseKind::ControlPoint),
                Some("hs_fork_phase" | "hs_join_phase") => phase = Some(PhaseKind::Fork),
                Some("dcl_output" | "dcl_output_siv" | "dcl_output_sgv")
                    if phase == Some(PhaseKind::Fork) =>
                {
                    if let Some(r) = i.operands.first().and_then(|o| o.reg()) {
                        n = n.max(r + 1);
                    }
                }
                _ => {}
            }
        }
        self.tess.pc_n = n;
    }

    /// The Private `vec4[pc_n]` of the fork and join phases' outputs.
    fn pc_array(&mut self) -> u32 {
        if let Some(a) = self.tess.pc_arr {
            return a;
        }
        let v4f = self.vecty(K::F, 4);
        let n = self.cu(self.tess.pc_n.max(1));
        let arr = self.m.global(Op::TypeArray, None, &[v4f, n]);
        let pt = self.ptr(StorageClass::Private, arr);
        let null = self.m.global(Op::ConstantNull, Some(arr), &[]);
        let var = self.m.global_var(pt, StorageClass::Private, Some(null));
        self.iface.push(var);
        self.tess.pc_arr = Some(var);
        var
    }

    /// A pointer to the patch constant register an index names.
    fn pc_ptr(&mut self, ix: &Index) -> R<u32> {
        let arr = self.pc_array();
        let e = self.index_value(ix)?;
        let v4f = self.vecty(K::F, 4);
        let pt = self.ptr(StorageClass::Private, v4f);
        Ok(self.def(Op::AccessChain, pt, &[arr, e]))
    }

    fn declare_tess_input(&mut self, i: &Inst) -> R<()> {
        let o = &i.operands[0];
        match o.ty {
            ty::INPUT_CONTROL_POINT => {
                let (Some(Index::Imm(n)), Some(Index::Imm(reg))) =
                    (o.indices.first(), o.indices.get(1))
                else {
                    return un("control point input declaration");
                };
                let (n, reg) = (*n as u32, *reg as u32);
                if !self.tess.cp_in.contains_key(&reg) {
                    let k = Self::comp_kind(Self::sig(&self.sig_in, reg));
                    let var = self.io_array(k, n, StorageClass::Input, reg);
                    self.tess.cp_in.insert(reg, (var, k));
                }
            }
            ty::DOMAIN_POINT => {
                let t3 = self.vecty(K::F, 3);
                let v = self.builtin_input(t3, BuiltIn::TessCoord);
                self.tess.coord = Some(v);
            }
            ty::OUTPUT_CONTROL_POINT_ID => {
                self.invocation_id();
            }
            ty::FORK_INSTANCE_ID | ty::JOIN_INSTANCE_ID => {}
            ty::INPUT_PATCH_CONSTANT if self.stage == Stage::Domain => {
                let Some(reg) = o.reg() else {
                    return un("patch constant input declaration");
                };
                if !self.tess.pc_in.contains_key(&reg) {
                    let k = Self::comp_kind(Self::sig(&self.sig_pc, reg));
                    let var = self.patch_var(k, StorageClass::Input, reg);
                    self.tess.pc_in.insert(reg, (var, k));
                }
            }
            ty::INPUT_PATCH_CONSTANT => {}
            n => return un(format!("tessellation input operand type {n}")),
        }
        Ok(())
    }

    fn declare_hull_output(&mut self, i: &Inst) -> R<()> {
        let name = i.name().unwrap_or("");
        let o = &i.operands[0];
        if o.ty != ty::OUTPUT {
            return un(format!("hull output operand type {}", o.type_name()));
        }
        let Some(reg) = o.reg() else {
            return un("indexed output declaration");
        };
        let sv = if name == "dcl_output_siv" || name == "dcl_output_sgv" {
            i.imm.first().copied().unwrap_or(0)
        } else {
            0
        };
        match self.tess.phase {
            Some(PhaseKind::ControlPoint) => {
                if sv != 0 {
                    return un(format!("control point output system value {sv}"));
                }
                let k = Self::comp_kind(Self::sig(&self.sig_out, reg));
                let n = self.tess.out_count;
                let var = self.io_array(k, n, StorageClass::Output, reg);
                self.tess.cp_out.insert(reg, (var, k));
                let shadow = self.private_v4();
                self.outputs.insert(
                    reg,
                    Output {
                        shadow,
                        var,
                        kind: OutKind::CpArray(k),
                    },
                );
            }
            Some(_) => {
                self.pc_array();
                let out = match sv {
                    // quad edges, quad inside, triangle edges, triangle inside, line detail/density
                    11..=14 => PcOut::Level(false, sv - 11),
                    15 | 16 => PcOut::Level(true, sv - 15),
                    17..=19 => PcOut::Level(false, sv - 17),
                    20 => PcOut::Level(true, 0),
                    21 => PcOut::Level(false, 1),
                    22 => PcOut::Level(false, 0),
                    0 => {
                        let k = Self::comp_kind(Self::sig(&self.sig_pc, reg));
                        PcOut::Loc(self.patch_var(k, StorageClass::Output, reg), k)
                    }
                    n => return un(format!("patch constant system value {n}")),
                };
                if let PcOut::Level(inner, _) = out {
                    self.tess_level_var(inner);
                }
                self.tess.pc_outs.insert(reg, out);
            }
            None => return un("output declared outside a hull phase"),
        }
        Ok(())
    }

    /// Control point, patch constant, instance id and domain point operands as a `vec4` of float bits.
    fn load_tess(&mut self, o: &Operand) -> R<u32> {
        let v4f = self.vecty(K::F, 4);
        match o.ty {
            ty::OUTPUT_CONTROL_POINT_ID | ty::FORK_INSTANCE_ID | ty::JOIN_INSTANCE_ID => {
                let x = if o.ty == ty::OUTPUT_CONTROL_POINT_ID {
                    self.invocation_id()
                } else {
                    let Some(var) = self.tess.inst_var else {
                        return un("instance id outside a hull program");
                    };
                    let u = self.scalar(K::U);
                    self.def(Op::Load, u, &[var])
                };
                let z = self.cu(0);
                let v = self.construct(K::U, &[x, z, z, z]);
                Ok(self.bitcast(v, K::U, K::F, 4))
            }
            ty::DOMAIN_POINT => {
                let Some(var) = self.tess.coord else {
                    return un("undeclared domain point");
                };
                let t3 = self.vecty(K::F, 3);
                let v = self.def(Op::Load, t3, &[var]);
                let z = self.cf(0.0);
                let (x, y, w) = (
                    self.extract(v, K::F, 0),
                    self.extract(v, K::F, 1),
                    self.extract(v, K::F, 2),
                );
                Ok(self.construct(K::F, &[x, y, w, z]))
            }
            ty::INPUT_CONTROL_POINT | ty::OUTPUT_CONTROL_POINT => {
                let out = o.ty == ty::OUTPUT_CONTROL_POINT;
                let (Some(cp), Some(Index::Imm(reg))) = (o.indices.first(), o.indices.get(1))
                else {
                    return un("control point operand");
                };
                let reg = *reg as u32;
                let map = if out {
                    &self.tess.cp_out
                } else {
                    &self.tess.cp_in
                };
                let Some(&(var, k)) = map.get(&reg) else {
                    return un("undeclared control point register");
                };
                let ix = self.index_value(cp)?;
                let vt = self.vecty(k, 4);
                let pt = self.ptr(
                    if out {
                        StorageClass::Output
                    } else {
                        StorageClass::Input
                    },
                    vt,
                );
                let p = self.def(Op::AccessChain, pt, &[var, ix]);
                let v = self.def(Op::Load, vt, &[p]);
                Ok(self.bitcast(v, k, K::F, 4))
            }
            _ => {
                // a patch constant input
                if self.stage == Stage::Hull {
                    let Some(ix) = o.indices.first() else {
                        return un("patch constant operand");
                    };
                    let p = self.pc_ptr(ix)?;
                    return Ok(self.def(Op::Load, v4f, &[p]));
                }
                let Some(reg) = o.reg() else {
                    return un("indexed patch constant input");
                };
                let Some(&(var, k)) = self.tess.pc_in.get(&reg) else {
                    return un("undeclared patch constant input");
                };
                let vt = self.vecty(k, 4);
                let v = self.def(Op::Load, vt, &[var]);
                Ok(self.bitcast(v, k, K::F, 4))
            }
        }
    }

    /// Opens a hull phase: its own function, registers fresh.
    fn begin_phase(&mut self, kind: PhaseKind) -> R<()> {
        self.end_phase()?;
        let fid = self.m.id();
        let entry = self.m.id();
        self.code = inst(Op::Label, &[entry]);
        self.term = false;
        self.temps.clear();
        self.indexable.clear();
        self.tess.phase = Some(kind);
        self.tess.open = true;
        self.tess.phases.push(Phase {
            kind,
            fid,
            instances: 1,
        });
        Ok(())
    }

    fn end_phase(&mut self) -> R<()> {
        if !self.tess.open {
            return Ok(());
        }
        if !self.term {
            self.epilogue();
            self.terminate(Op::Return, &[]);
        }
        if !self.frames.is_empty() {
            return un("unbalanced control flow");
        }
        let fid = self.tess.phases.last().map_or(0, |p| p.fid);
        let mut f = Vec::new();
        f.extend(inst(
            Op::Function,
            &[self.tess.void, fid, 0, self.tess.fnty],
        ));
        f.extend(std::mem::take(&mut self.code));
        f.extend(inst(Op::FunctionEnd, &[]));
        self.m.add_function(&f);
        self.tess.open = false;
        self.term = false;
        Ok(())
    }

    /// With no control point phase the hull passes its input control points through.
    fn passthrough(&mut self) {
        let elems = self.sig_out.clone();
        let (n_in, n_out) = (self.tess.in_count, self.tess.out_count);
        let inv = self.invocation_id();
        let last = self.cu(n_in.saturating_sub(1));
        let u = self.scalar(K::U);
        let src = self.ext(u, GLSL_UMIN, &[inv, last]);
        let mut done = HashSet::default();
        for e in elems {
            let reg = e.register;
            if !done.insert(reg) {
                continue;
            }
            let k = Self::comp_kind(Some(&e));
            let vin = match self.tess.cp_in.get(&reg) {
                Some(&(v, _)) => v,
                None => {
                    let v = self.io_array(k, n_in, StorageClass::Input, reg);
                    self.tess.cp_in.insert(reg, (v, k));
                    v
                }
            };
            let vout = self.io_array(k, n_out, StorageClass::Output, reg);
            self.tess.cp_out.insert(reg, (vout, k));
            let vt = self.vecty(k, 4);
            let (pi, po) = (
                self.ptr(StorageClass::Input, vt),
                self.ptr(StorageClass::Output, vt),
            );
            let a = self.def(Op::AccessChain, pi, &[vin, src]);
            let v = self.def(Op::Load, vt, &[a]);
            let b = self.def(Op::AccessChain, po, &[vout, inv]);
            self.push(Op::Store, &[b, v]);
        }
    }

    /// The entry point: the control point phase (or the pass-through), a barrier, then the fork and
    /// join phases and the patch constants by invocation 0.
    fn hull_main(&mut self) -> R<u32> {
        let void = self.tess.void;
        let fid = self.m.id();
        let entry = self.m.id();
        self.code = inst(Op::Label, &[entry]);
        self.term = false;
        let phases: Vec<(PhaseKind, u32, u32)> = self
            .tess
            .phases
            .iter()
            .map(|p| (p.kind, p.fid, p.instances))
            .collect();
        if let Some(&(_, f, _)) = phases.iter().find(|p| p.0 == PhaseKind::ControlPoint) {
            self.def(Op::FunctionCall, void, &[f]);
        } else if self.tess.out_count > 0 {
            self.passthrough();
        }
        let later: Vec<_> = phases
            .iter()
            .filter(|p| p.0 != PhaseKind::ControlPoint)
            .copied()
            .collect();
        if !later.is_empty() {
            let (exec, mem, sem) = (self.cu(2), self.cu(4), self.cu(0));
            self.push(Op::ControlBarrier, &[exec, mem, sem]);
            let inv = self.invocation_id();
            let zero = self.cu(0);
            let b = self.boolty(1);
            let c = self.def(Op::IEqual, b, &[inv, zero]);
            let (then, merge) = (self.m.id(), self.m.id());
            self.push(Op::SelectionMerge, &[merge, 0]);
            self.terminate(Op::BranchConditional, &[c, then, merge]);
            self.label(then);
            let inst_var = self.tess.inst_var.unwrap_or(0);
            for (_, f, n) in &later {
                for k in 0..*n {
                    let kc = self.cu(k);
                    self.push(Op::Store, &[inst_var, kc]);
                    self.def(Op::FunctionCall, void, &[*f]);
                }
            }
            self.copy_patch_constants();
            self.label(merge);
        }
        self.terminate(Op::Return, &[]);
        let mut f = Vec::new();
        f.extend(inst(Op::Function, &[void, fid, 0, self.tess.fnty]));
        f.extend(std::mem::take(&mut self.code));
        f.extend(inst(Op::FunctionEnd, &[]));
        self.m.add_function(&f);
        Ok(fid)
    }

    fn copy_patch_constants(&mut self) {
        let Some(arr) = self.tess.pc_arr else { return };
        let mut regs: Vec<(u32, PcOut)> = self.tess.pc_outs.iter().map(|(r, o)| (*r, *o)).collect();
        regs.sort_unstable_by_key(|r| r.0);
        let v4f = self.vecty(K::F, 4);
        let pp = self.ptr(StorageClass::Private, v4f);
        for (r, out) in regs {
            let idx = self.cu(r);
            let p = self.def(Op::AccessChain, pp, &[arr, idx]);
            let v = self.def(Op::Load, v4f, &[p]);
            match out {
                PcOut::Level(inner, i) => {
                    let var = self.tess_level_var(inner);
                    let x = self.extract(v, K::F, 0);
                    let f = self.scalar(K::F);
                    let pt = self.ptr(StorageClass::Output, f);
                    let ci = self.cu(i);
                    let dst = self.def(Op::AccessChain, pt, &[var, ci]);
                    self.push(Op::Store, &[dst, x]);
                }
                PcOut::Loc(var, k) => {
                    let v = self.bitcast(v, K::F, k, 4);
                    self.push(Op::Store, &[var, v]);
                }
            }
        }
    }

    /// Capability and execution modes of a hull or domain program.
    fn tess_modes(&mut self, fid: u32) -> R<()> {
        self.m.capability(Capability::Tessellation);
        let t = &self.tess;
        let dom = match t.domain {
            1 => ExecutionMode::Isolines,
            2 => ExecutionMode::Triangles,
            3 => ExecutionMode::Quads,
            n => return un(format!("tessellator domain {n}")),
        };
        let mut modes: Vec<(ExecutionMode, Vec<u32>)> = vec![(dom, vec![])];
        if self.stage == Stage::Hull {
            modes.push((ExecutionMode::OutputVertices, vec![t.out_count.max(1)]));
            modes.push((
                match t.partition {
                    1 | 2 => ExecutionMode::SpacingEqual,
                    3 => ExecutionMode::SpacingFractionalOdd,
                    4 => ExecutionMode::SpacingFractionalEven,
                    n => return un(format!("tessellator partitioning {n}")),
                },
                vec![],
            ));
            match t.prim {
                1 => modes.push((ExecutionMode::PointMode, vec![])),
                3 => modes.push((ExecutionMode::VertexOrderCw, vec![])),
                4 => modes.push((ExecutionMode::VertexOrderCcw, vec![])),
                _ => {}
            }
        }
        for (m, a) in modes {
            self.m.exec_mode(fid, m, &a);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------- compute and bit ops

impl Tx<'_> {
    fn u4(&mut self, v: u32) -> u32 {
        self.splat_const(K::U, v)
    }

    fn bin(&mut self, op: Op, t: u32, a: u32, b: u32) -> u32 {
        self.def(op, t, &[a, b])
    }

    fn mul_ext(&mut self, i: &Inst, signed: bool) -> R<()> {
        let o = Self::ops(i, 4)?;
        let k = if signed { K::I } else { K::U };
        let (x, y) = (self.src(&o[2], k)?, self.src(&o[3], k)?);
        let tv = self.vecty(k, 4);
        let st = self.m.global(Op::TypeStruct, None, &[tv, tv]);
        let op = if signed {
            Op::SMulExtended
        } else {
            Op::UMulExtended
        };
        let r = self.def(op, st, &[x, y]);
        let lo = self.def(Op::CompositeExtract, tv, &[r, 0]);
        let hi = self.def(Op::CompositeExtract, tv, &[r, 1]);
        self.write_k(&o[1], lo, k, false)?;
        self.write_k(&o[0], hi, k, false)
    }

    /// Integer and bit-manipulation opcodes, `f16` conversions, `udiv`, `swapc`.
    fn bitops(&mut self, i: &Inst, name: &str) -> R<()> {
        let o = &i.operands;
        let (tu, ti, tf, tb) = (
            self.vecty(K::U, 4),
            self.vecty(K::I, 4),
            self.vecty(K::F, 4),
            self.boolty(4),
        );
        match name {
            "bfi" => {
                Self::ops(i, 5)?;
                let m31 = self.u4(31);
                let one = self.u4(1);
                let w = self.src(&o[1], K::U)?;
                let w = self.bin(Op::BitwiseAnd, tu, w, m31);
                let off = self.src(&o[2], K::U)?;
                let off = self.bin(Op::BitwiseAnd, tu, off, m31);
                let (ins, base) = (self.src(&o[3], K::U)?, self.src(&o[4], K::U)?);
                let sh = self.bin(Op::ShiftLeftLogical, tu, one, w);
                let m = self.bin(Op::ISub, tu, sh, one);
                let mask = self.bin(Op::ShiftLeftLogical, tu, m, off);
                let a = self.bin(Op::ShiftLeftLogical, tu, ins, off);
                let a = self.bin(Op::BitwiseAnd, tu, a, mask);
                let nm = self.def(Op::Not, tu, &[mask]);
                let b = self.bin(Op::BitwiseAnd, tu, base, nm);
                let r = self.bin(Op::BitwiseOr, tu, a, b);
                self.write_k(&o[0], r, K::U, false)
            }
            "ubfe" => {
                Self::ops(i, 4)?;
                let m31 = self.u4(31);
                let one = self.u4(1);
                let w = self.src(&o[1], K::U)?;
                let w = self.bin(Op::BitwiseAnd, tu, w, m31);
                let off = self.src(&o[2], K::U)?;
                let off = self.bin(Op::BitwiseAnd, tu, off, m31);
                let x = self.src(&o[3], K::U)?;
                let sh = self.bin(Op::ShiftRightLogical, tu, x, off);
                let m = self.bin(Op::ShiftLeftLogical, tu, one, w);
                let m = self.bin(Op::ISub, tu, m, one);
                let r = self.bin(Op::BitwiseAnd, tu, sh, m);
                self.write_k(&o[0], r, K::U, false)
            }
            "ibfe" => {
                Self::ops(i, 4)?;
                let m31 = self.u4(31);
                let (z, c32) = (self.u4(0), self.u4(32));
                let w = self.src(&o[1], K::U)?;
                let w = self.bin(Op::BitwiseAnd, tu, w, m31);
                let off = self.src(&o[2], K::U)?;
                let off = self.bin(Op::BitwiseAnd, tu, off, m31);
                let x = self.src(&o[3], K::U)?;
                let end = self.bin(Op::IAdd, tu, w, off);
                let wnz = self.bin(Op::INotEqual, tb, w, z);
                let small = self.bin(Op::ULessThan, tb, end, c32);
                let valid = self.bin(Op::LogicalAnd, tb, wnz, small);
                let l = self.bin(Op::ISub, tu, c32, end);
                let left = self.def(Op::Select, tu, &[valid, l, z]);
                let rr = self.bin(Op::ISub, tu, c32, w);
                let right = self.def(Op::Select, tu, &[valid, rr, off]);
                let shl = self.bin(Op::ShiftLeftLogical, tu, x, left);
                let xi = self.bitcast(shl, K::U, K::I, 4);
                let sar = self.bin(Op::ShiftRightArithmetic, ti, xi, right);
                let sar = self.bitcast(sar, K::I, K::U, 4);
                let r = self.def(Op::Select, tu, &[wnz, sar, z]);
                self.write_k(&o[0], r, K::U, false)
            }
            "bfrev" | "countbits" => {
                Self::ops(i, 2)?;
                let x = self.src(&o[1], K::U)?;
                let op = if name == "bfrev" {
                    Op::BitReverse
                } else {
                    Op::BitCount
                };
                let r = self.def(op, tu, &[x]);
                self.write_k(&o[0], r, K::U, false)
            }
            "firstbit_hi" | "firstbit_shi" | "firstbit_lo" => {
                Self::ops(i, 2)?;
                let signed = name == "firstbit_shi";
                let k = if signed { K::I } else { K::U };
                let x = self.src(&o[1], k)?;
                let (code, t) = match name {
                    "firstbit_hi" => (GLSL_FIND_UMSB, tu),
                    "firstbit_shi" => (GLSL_FIND_SMSB, ti),
                    _ => (GLSL_FIND_ILSB, tu),
                };
                let r = self.ext(t, code, &[x]);
                let r = self.bitcast(r, k, K::U, 4);
                let r = if name == "firstbit_lo" {
                    r
                } else {
                    let (ones, c31) = (self.u4(!0), self.u4(31));
                    let none = self.bin(Op::IEqual, tb, r, ones);
                    let d = self.bin(Op::ISub, tu, c31, r);
                    self.def(Op::Select, tu, &[none, ones, d])
                };
                self.write_k(&o[0], r, K::U, false)
            }
            "f16tof32" => {
                Self::ops(i, 2)?;
                let x = self.src(&o[1], K::U)?;
                let (f, v2) = (self.scalar(K::F), self.vecty(K::F, 2));
                let mut parts = Vec::new();
                for c in 0..4 {
                    let w = self.extract(x, K::U, c);
                    let h = self.ext(v2, GLSL_UNPACK_HALF, &[w]);
                    parts.push(self.def(Op::CompositeExtract, f, &[h, 0]));
                }
                let r = self.construct(K::F, &parts);
                self.write(&o[0], r, false)
            }
            "f32tof16" => {
                // IEEE round-to-nearest-even (`PackHalf2x16` may round toward zero and clamp)
                Self::ops(i, 2)?;
                let x = self.src(&o[1], K::F)?;
                let xu = self.bitcast(x, K::F, K::U, 4);
                let (sgn_m, abs_m) = (self.u4(0x8000_0000), self.u4(0x7fff_ffff));
                let (one, c13, c16) = (self.u4(1), self.u4(13), self.u4(16));
                let sign = self.bin(Op::BitwiseAnd, tu, xu, sgn_m);
                let a = self.bin(Op::BitwiseAnd, tu, xu, abs_m);
                // mid range: re-bias the exponent and round to even in the integer domain
                let odd = self.bin(Op::ShiftRightLogical, tu, a, c13);
                let odd = self.bin(Op::BitwiseAnd, tu, odd, one);
                let bias = self.u4(0xc800_0000u32.wrapping_add(0xfff));
                let t = self.bin(Op::IAdd, tu, a, bias);
                let t = self.bin(Op::IAdd, tu, t, odd);
                let mid = self.bin(Op::ShiftRightLogical, tu, t, c13);
                // below the smallest half normal: a float add aligns the denormal's bits
                let half = self.u4(0x3f00_0000);
                let fa = self.bitcast(a, K::U, K::F, 4);
                let fh = self.bitcast(half, K::U, K::F, 4);
                let fs = self.bin(Op::FAdd, tf, fa, fh);
                let su = self.bitcast(fs, K::F, K::U, 4);
                let small = self.bin(Op::ISub, tu, su, half);
                // overflow, infinity and NaN
                let (inf, nan_h, inf_h) = (self.u4(0x7f80_0000), self.u4(0x7e00), self.u4(0x7c00));
                let is_nan = self.bin(Op::UGreaterThan, tb, a, inf);
                let big = self.def(Op::Select, tu, &[is_nan, nan_h, inf_h]);
                let (min_n, max_n) = (self.u4(0x3880_0000), self.u4(0x4780_0000));
                let is_small = self.bin(Op::ULessThan, tb, a, min_n);
                let is_big = self.bin(Op::UGreaterThanEqual, tb, a, max_n);
                let r = self.def(Op::Select, tu, &[is_small, small, mid]);
                let r = self.def(Op::Select, tu, &[is_big, big, r]);
                let sg = self.bin(Op::ShiftRightLogical, tu, sign, c16);
                let r = self.bin(Op::BitwiseOr, tu, r, sg);
                self.write_k(&o[0], r, K::U, false)
            }
            "udiv" => {
                Self::ops(i, 4)?;
                let (a, b) = (self.src(&o[2], K::U)?, self.src(&o[3], K::U)?);
                let (z, one, ones) = (self.u4(0), self.u4(1), self.u4(!0));
                let bz = self.bin(Op::IEqual, tb, b, z);
                let sb = self.def(Op::Select, tu, &[bz, one, b]);
                let q = self.bin(Op::UDiv, tu, a, sb);
                let q = self.def(Op::Select, tu, &[bz, ones, q]);
                let r = self.bin(Op::UMod, tu, a, sb);
                let r = self.def(Op::Select, tu, &[bz, ones, r]);
                self.write_k(&o[0], q, K::U, false)?;
                self.write_k(&o[1], r, K::U, false)
            }
            "uaddc" | "usubb" => {
                // the second result is the carry (or borrow) out, 0 or 1
                Self::ops(i, 4)?;
                let (a, b) = (self.src(&o[2], K::U)?, self.src(&o[3], K::U)?);
                let st = self.m.global(Op::TypeStruct, None, &[tu, tu]);
                let op = if name == "uaddc" {
                    Op::IAddCarry
                } else {
                    Op::ISubBorrow
                };
                let r = self.def(op, st, &[a, b]);
                let v = self.def(Op::CompositeExtract, tu, &[r, 0]);
                let c = self.def(Op::CompositeExtract, tu, &[r, 1]);
                self.write_k(&o[0], v, K::U, false)?;
                self.write_k(&o[1], c, K::U, false)
            }
            "swapc" => {
                Self::ops(i, 5)?;
                let c = self.src(&o[2], K::U)?;
                let z = self.u4(0);
                let cb = self.bin(Op::INotEqual, tb, c, z);
                let (a, b) = (self.src(&o[3], K::F)?, self.src(&o[4], K::F)?);
                let r0 = self.def(Op::Select, tf, &[cb, b, a]);
                let r1 = self.def(Op::Select, tf, &[cb, a, b]);
                self.write(&o[0], r0, false)?;
                self.write(&o[1], r1, false)
            }
            n => un(format!("opcode {n}")),
        }
    }

    /// The case values of the switch being opened (`None` for `default`), in program order.
    fn scan_switch(&self) -> Vec<Option<u32>> {
        let mut out = Vec::new();
        let mut depth = 0;
        for i in &self.prog.insts[self.cur + 1..] {
            match i.name() {
                Some("switch") => depth += 1,
                Some("endswitch") if depth == 0 => break,
                Some("endswitch") => depth -= 1,
                Some("case") if depth == 0 => {
                    out.push(Some(
                        i.operands
                            .first()
                            .and_then(|o| o.imm.first().copied())
                            .unwrap_or(0),
                    ));
                }
                Some("default") if depth == 0 => out.push(None),
                _ => {}
            }
        }
        out
    }

    // ------------------------------------------------------------------ buffers and UAVs

    fn buf_of(&self, o: &Operand) -> R<(u32, u32, bool)> {
        let Some(r) = o.reg() else {
            return un("buffer operand");
        };
        match self.bufs.get(&(o.ty, r)) {
            Some(b) => Ok((b.var, b.stride, b.shared)),
            None => un(format!("undeclared {} buffer", o.type_name())),
        }
    }

    fn word_ptr(&mut self, var: u32, shared: bool, word: u32) -> u32 {
        let u = self.scalar(K::U);
        if shared {
            let pt = self.ptr(StorageClass::Workgroup, u);
            self.def(Op::AccessChain, pt, &[var, word])
        } else {
            let pt = self.ptr(StorageClass::StorageBuffer, u);
            let z = self.cu(0);
            self.def(Op::AccessChain, pt, &[var, z, word])
        }
    }

    /// Word index of an element: `(idx * stride + off) / 4`, computed in bytes and shifted once
    /// (`idx` for structured buffers only; `stride` is in words). The byte-domain form is exact
    /// (a structured stride is a multiple of 4) and keeps one shift at the end.
    fn word_of(&mut self, stride: u32, idx: Option<u32>, off: u32) -> u32 {
        let u = self.scalar(K::U);
        let two = self.cu(2);
        match idx {
            Some(ix) if stride > 0 => {
                let st = self.cu(stride * 4);
                let m = self.def(Op::IMul, u, &[ix, st]);
                let a = self.def(Op::IAdd, u, &[m, off]);
                self.def(Op::ShiftRightLogical, u, &[a, two])
            }
            _ => self.def(Op::ShiftRightLogical, u, &[off, two]),
        }
    }

    /// `word < length` for a storage buffer (Direct3D 11 reads out-of-range words as zero and
    /// drops their writes and atomics); `None` for group-shared memory.
    fn in_bounds(&mut self, var: u32, shared: bool, word: u32) -> Option<u32> {
        if shared {
            return None;
        }
        let u = self.scalar(K::U);
        let len = self.def(Op::ArrayLength, u, &[var, 0]);
        let b = self.boolty(1);
        Some(self.def(Op::ULessThan, b, &[word, len]))
    }

    /// Opens a conditional block; the returned merge label closes it with `unguard`.
    fn guard(&mut self, ok: Option<u32>) -> Option<u32> {
        let ok = ok?;
        let (then, merge) = (self.m.id(), self.m.id());
        self.push(Op::SelectionMerge, &[merge, 0]);
        self.terminate(Op::BranchConditional, &[ok, then, merge]);
        self.label(then);
        Some(merge)
    }

    fn unguard(&mut self, merge: Option<u32>) {
        if let Some(m) = merge {
            self.label(m);
        }
    }

    fn mask_of(o: &Operand) -> u8 {
        match o.select {
            Select::Mask(m) => m,
            _ => 0xf,
        }
    }

    fn mem_load(&mut self, i: &Inst, structured: bool) -> R<()> {
        let n = if structured { 4 } else { 3 };
        let o = Self::ops(i, n)?;
        let res = &o[n - 1];
        let (var, stride, shared) = self.buf_of(res)?;
        if structured && stride == 0 {
            return un("structured access to a raw buffer");
        }
        let word = if structured {
            let (ix, off) = (self.src_scalar(&o[1], K::U)?, self.src_scalar(&o[2], K::U)?);
            self.word_of(stride, Some(ix), off)
        } else {
            let off = self.src_scalar(&o[1], K::U)?;
            self.word_of(0, None, off)
        };
        let mask = Self::mask_of(&o[0]);
        let (u, z) = (self.scalar(K::U), self.cu(0));
        let mut comps = [z; 4];
        for (c, slot) in comps.iter_mut().enumerate() {
            if mask >> c & 1 == 0 {
                continue;
            }
            let sw = match res.select {
                Select::Swizzle(w) => w[c] as u32,
                Select::Scalar(s) => s as u32,
                _ => c as u32,
            };
            let wi = if sw == 0 {
                word
            } else {
                let k = self.cu(sw);
                self.def(Op::IAdd, u, &[word, k])
            };
            let ok = self.in_bounds(var, shared, wi);
            let at = match ok {
                Some(ok) => self.def(Op::Select, u, &[ok, wi, z]),
                None => wi,
            };
            let p = self.word_ptr(var, shared, at);
            let v = self.def(Op::Load, u, &[p]);
            *slot = match ok {
                Some(ok) => self.def(Op::Select, u, &[ok, v, z]),
                None => v,
            };
        }
        let v = self.construct(K::U, &comps);
        self.write_k(&o[0], v, K::U, false)
    }

    fn mem_store(&mut self, i: &Inst, structured: bool) -> R<()> {
        let n = if structured { 4 } else { 3 };
        let o = Self::ops(i, n)?;
        let (var, stride, shared) = self.buf_of(&o[0])?;
        if structured && stride == 0 {
            return un("structured access to a raw buffer");
        }
        let word = if structured {
            let (ix, off) = (self.src_scalar(&o[1], K::U)?, self.src_scalar(&o[2], K::U)?);
            self.word_of(stride, Some(ix), off)
        } else {
            let off = self.src_scalar(&o[1], K::U)?;
            self.word_of(0, None, off)
        };
        let val = self.src(&o[n - 1], K::U)?;
        let mask = Self::mask_of(&o[0]);
        let u = self.scalar(K::U);
        let mut j = 0;
        for c in 0..4 {
            if mask >> c & 1 == 0 {
                continue;
            }
            let wi = if j == 0 {
                word
            } else {
                let k = self.cu(j);
                self.def(Op::IAdd, u, &[word, k])
            };
            let x = self.extract(val, K::U, c);
            let ok = self.in_bounds(var, shared, wi);
            let g = self.guard(ok);
            let p = self.word_ptr(var, shared, wi);
            self.push(Op::Store, &[p, x]);
            self.unguard(g);
            j += 1;
        }
        Ok(())
    }

    fn int_coord(&mut self, dim: u32, arrayed: bool, o: &Operand) -> R<u32> {
        let n = Self::coord_comps(dim, arrayed);
        let ac = self.src(o, K::I)?;
        Ok(if n == 1 {
            self.extract(ac, K::I, 0)
        } else {
            let c: Vec<u32> = (0..n).collect();
            self.shuffle(ac, ac, K::I, &c)
        })
    }

    fn uav_img(&self, o: &Operand) -> R<(u32, u32, bool, K, u32)> {
        let Some(t) = o.reg().and_then(|r| self.uimgs.get(&r)) else {
            return un("undeclared typed uav");
        };
        Ok((t.var, t.dim, t.arrayed, t.ret, t.fmt))
    }

    fn ld_uav(&mut self, i: &Inst) -> R<()> {
        let o = Self::ops(i, 3)?;
        let (var, dim, arrayed, ret, fmt) = self.uav_img(&o[2])?;
        let coord = self.int_coord(dim, arrayed, &o[1])?;
        if fmt == 0 {
            self.m.capability(Capability::StorageImageReadWithoutFormat);
        }
        let img_ty = self.img_types[&var];
        let img = self.def(Op::Load, img_ty, &[var]);
        let t = self.vecty(ret, 4);
        let r = self.def(Op::ImageRead, t, &[img, coord]);
        let r = self.bitcast(r, ret, K::F, 4);
        let r = self.swizzle_result(r, &o[2]);
        self.write(&o[0], r, false)
    }

    fn st_uav(&mut self, i: &Inst) -> R<()> {
        let o = Self::ops(i, 3)?;
        let (var, dim, arrayed, ret, fmt) = self.uav_img(&o[0])?;
        let coord = self.int_coord(dim, arrayed, &o[1])?;
        if fmt == 0 {
            self.m
                .capability(Capability::StorageImageWriteWithoutFormat);
        }
        let val = self.src(&o[2], ret)?;
        let img_ty = self.img_types[&var];
        let img = self.def(Op::Load, img_ty, &[var]);
        self.push(Op::ImageWrite, &[img, coord, val]);
        Ok(())
    }

    fn load_ms(&mut self, i: &Inst) -> R<()> {
        let o = Self::ops(i, 4)?;
        let Some(tex) = o[2].reg().and_then(|r| self.texs.get(&r)) else {
            return un("undeclared texture");
        };
        let (var, dim, arrayed, ret, ms) = (tex.var, tex.dim, tex.arrayed, tex.ret, tex.ms);
        if !ms {
            return un("ld_ms of a single-sample texture");
        }
        let coord = self.int_coord(dim, arrayed, &o[1])?;
        let sample = self.src_scalar(&o[3], K::U)?;
        let img_ty = self.img_types[&var];
        let img = self.def(Op::Load, img_ty, &[var]);
        let t = self.vecty(ret, 4);
        let r = match self.offset(i, 2) {
            // `ConstOffset`, then `Sample`
            Some(off) => self.def(Op::ImageFetch, t, &[img, coord, 0x48, off, sample]),
            None => self.def(Op::ImageFetch, t, &[img, coord, 0x40, sample]),
        };
        let r = self.bitcast(r, ret, K::F, 4);
        let r = self.swizzle_result(r, &o[2]);
        self.write(&o[0], r, false)
    }

    fn resinfo(&mut self, i: &Inst) -> R<()> {
        let o = Self::ops(i, 3)?;
        let res = &o[2];
        let (var, dim, ms, storage) = if res.ty == ty::UAV {
            let (v, d, ..) = self.uav_img(res)?;
            (v, d, false, true)
        } else {
            let Some(t) = res.reg().and_then(|r| self.texs.get(&r)) else {
                return un("undeclared texture");
            };
            (t.var, t.dim, t.ms, false)
        };
        self.m.capability(Capability::ImageQuery);
        let ncomp = match dim {
            1 | 2 => 1,
            3 | 4 | 6 | 7 => 2,
            _ => 3,
        };
        let img_ty = self.img_types[&var];
        let img = self.def(Op::Load, img_ty, &[var]);
        let t = self.vecty(K::U, ncomp);
        let u = self.scalar(K::U);
        let plain = ms || storage || dim == 1;
        let size = if plain {
            self.def(Op::ImageQuerySize, t, &[img])
        } else {
            let lod = self.src_scalar(&o[1], K::U)?;
            self.def(Op::ImageQuerySizeLod, t, &[img, lod])
        };
        let levels = if plain {
            self.cu(1)
        } else {
            self.def(Op::ImageQueryLevels, u, &[img])
        };
        let z = self.cu(0);
        let e = |s: &mut Self, k: u32| {
            if ncomp == 1 {
                size
            } else {
                s.extract(size, K::U, k)
            }
        };
        let (x, y, zz) = match dim {
            1 | 2 => (e(self, 0), z, z),
            3 | 4 | 6 | 7 => {
                let (a, b) = (e(self, 0), e(self, 1));
                (a, b, z)
            }
            _ => (e(self, 0), e(self, 1), e(self, 2)),
        };
        // a level past the chain has no size
        let (x, y, zz) = if plain {
            (x, y, zz)
        } else {
            let lod = self.src_scalar(&o[1], K::U)?;
            let b = self.boolty(1);
            let ok = self.def(Op::ULessThan, b, &[lod, levels]);
            let sel = |s: &mut Self, v: u32| s.def(Op::Select, u, &[ok, v, z]);
            (sel(self, x), sel(self, y), sel(self, zz))
        };
        let v = self.construct(K::U, &[x, y, zz, levels]);
        let tf = self.vecty(K::F, 4);
        let r = match i.control & 3 {
            2 => self.bitcast(v, K::U, K::F, 4),
            m => {
                let f = self.def(Op::ConvertUToF, tf, &[v]);
                if m == 1 {
                    // the reciprocal is of the sizes; the level count stays as it is
                    let one = self.splat_const(K::F, 1f32.to_bits());
                    let rcp = self.def(Op::FDiv, tf, &[one, f]);
                    self.shuffle(rcp, f, K::F, &[0, 1, 2, 7])
                } else {
                    f
                }
            }
        };
        let r = self.swizzle_result(r, res);
        self.write(&o[0], r, false)
    }

    /// `samplepos`: the standard D3D sample positions, `count - 1 + index` into a 31-entry table.
    fn samplepos(&mut self, i: &Inst) -> R<()> {
        // positions in 1/16 pixel, centered on the pixel, for 1, 2, 4, 8 and 16 samples
        const POS: [(i32, i32); 31] = [
            (0, 0),
            (4, 4),
            (-4, -4),
            (-2, -6),
            (6, -2),
            (-6, 2),
            (2, 6),
            (1, -3),
            (-1, 3),
            (5, 1),
            (-3, -5),
            (-5, 5),
            (-7, -1),
            (3, 7),
            (7, -7),
            (1, 1),
            (-1, -3),
            (-3, 2),
            (4, -1),
            (-5, -2),
            (2, 5),
            (5, 3),
            (3, -5),
            (-2, 6),
            (0, -7),
            (-4, -6),
            (-6, 4),
            (-8, 0),
            (7, -4),
            (6, 7),
            (-7, -8),
        ];
        let o = Self::ops(i, 3)?;
        let Some(tex) = o[1].reg().and_then(|r| self.texs.get(&r)) else {
            return un("undeclared texture");
        };
        let (var, ms) = (tex.var, tex.ms);
        if !ms {
            return un("samplepos of a single-sample texture");
        }
        self.m.capability(Capability::ImageQuery);
        let v2 = self.vecty(K::F, 2);
        let table = match self.sample_pos {
            Some(t) => t,
            None => {
                let elems: Vec<u32> = POS
                    .iter()
                    .map(|&(x, y)| {
                        let (fx, fy) = (self.cf(x as f32 / 16.0), self.cf(y as f32 / 16.0));
                        self.m.global(Op::ConstantComposite, Some(v2), &[fx, fy])
                    })
                    .collect();
                let n = self.cu(POS.len() as u32);
                let arr = self.m.fresh_array(v2, n);
                let init = self.m.global(Op::ConstantComposite, Some(arr), &elems);
                let pt = self.ptr(StorageClass::Private, arr);
                let t = self.m.global_var(pt, StorageClass::Private, Some(init));
                self.iface.push(t);
                self.sample_pos = Some(t);
                t
            }
        };
        let u = self.scalar(K::U);
        let img_ty = self.img_types[&var];
        let img = self.def(Op::Load, img_ty, &[var]);
        let count = self.def(Op::ImageQuerySamples, u, &[img]);
        let idx = self.src_scalar(&o[2], K::U)?;
        let (one, z) = (self.cu(1), self.cu(0));
        let b = self.boolty(1);
        let ok = self.def(Op::ULessThan, b, &[idx, count]);
        let base = self.def(Op::ISub, u, &[count, one]);
        let at = self.def(Op::IAdd, u, &[base, idx]);
        let at = self.def(Op::Select, u, &[ok, at, z]);
        let pt = self.ptr(StorageClass::Private, v2);
        let p = self.def(Op::AccessChain, pt, &[table, at]);
        let xy = self.def(Op::Load, v2, &[p]);
        let zf = self.cf(0.0);
        let (x, y) = (self.extract(xy, K::F, 0), self.extract(xy, K::F, 1));
        let r = self.construct(K::F, &[x, y, zf, zf]);
        let r = self.swizzle_result(r, &o[1]);
        self.write(&o[0], r, false)
    }

    fn bufinfo(&mut self, i: &Inst) -> R<()> {
        let o = Self::ops(i, 2)?;
        let u = self.scalar(K::U);
        let n = if let Some(b) = o[1].reg().and_then(|r| self.bufs.get(&(o[1].ty, r))) {
            let (var, stride) = (b.var, b.stride);
            let words = self.def(Op::ArrayLength, u, &[var, 0]);
            if stride == 0 {
                let two = self.cu(2);
                self.def(Op::ShiftLeftLogical, u, &[words, two])
            } else {
                let s = self.cu(stride);
                self.def(Op::UDiv, u, &[words, s])
            }
        } else {
            let reg = o[1].reg().unwrap_or(!0);
            let t = if o[1].ty == ty::UAV {
                self.uimgs.get(&reg).map(|t| t.var)
            } else {
                self.texs.get(&reg).map(|t| t.var)
            };
            let Some(var) = t else {
                return un("undeclared buffer");
            };
            self.m.capability(Capability::ImageQuery);
            let img_ty = self.img_types[&var];
            let img = self.def(Op::Load, img_ty, &[var]);
            self.def(Op::ImageQuerySize, u, &[img])
        };
        let z = self.cu(0);
        let v = self.construct(K::U, &[n, z, z, z]);
        self.write_k(&o[0], v, K::U, false)
    }

    fn sync(&mut self, i: &Inst) {
        let c = i.control;
        let mut sem = 0x8; // AcquireRelease
        if c & 2 != 0 {
            sem |= 0x100; // WorkgroupMemory
        }
        if c & 0xc != 0 {
            sem |= 0x40 | 0x800; // UniformMemory | ImageMemory
        }
        let scope = self.cu(if c & 8 != 0 { 1 } else { 2 });
        let sem = self.cu(sem);
        if c & 1 != 0 {
            let exec = self.cu(2);
            self.push(Op::ControlBarrier, &[exec, scope, sem]);
        } else {
            self.push(Op::MemoryBarrier, &[scope, sem]);
        }
    }

    fn counter_ptr(&mut self, reg: u32) -> u32 {
        let var = match self.counters.get(&reg) {
            Some(&v) => v,
            None => {
                let st = match self.ssbo[2] {
                    Some(st) => st,
                    None => {
                        let u = self.scalar(K::U);
                        let st = self.m.global(Op::TypeStruct, None, &[u]);
                        self.m.decorate(st, Decoration::Block, &[]);
                        self.m.member_decorate(st, 0, Decoration::Offset, &[0]);
                        self.ssbo[2] = Some(st);
                        st
                    }
                };
                let pt = self.ptr(StorageClass::StorageBuffer, st);
                let v = self.m.global_var(pt, StorageClass::StorageBuffer, None);
                self.m.decorate(v, Decoration::DescriptorSet, &[SET_UAV]);
                self.m
                    .decorate(v, Decoration::Binding, &[COUNTER_BASE + reg]);
                self.iface.push(v);
                self.counters.insert(reg, v);
                v
            }
        };
        let u = self.scalar(K::U);
        let pt = self.ptr(StorageClass::StorageBuffer, u);
        let z = self.cu(0);
        self.def(Op::AccessChain, pt, &[var, z])
    }

    /// The pointer an atomic works on and its memory scope (1 device, 2 workgroup).
    /// The target word of an atomic, its scope and its range check (`None`: always in range).
    fn atomic_ptr(&mut self, dst: &Operand, addr: &Operand) -> R<(u32, u32, Option<u32>)> {
        if dst.ty == ty::UAV && dst.reg().is_some_and(|r| self.uimgs.contains_key(&r)) {
            let (var, dim, arrayed, ret, fmt) = self.uav_img(dst)?;
            if fmt == 0 || ret == K::F {
                return un("atomic on a typed uav without an integer format");
            }
            let coord = self.int_coord(dim, arrayed, addr)?;
            let u = self.scalar(K::U);
            let pt = self.ptr(StorageClass::Image, u);
            let z = self.cu(0);
            return Ok((
                self.def(Op::ImageTexelPointer, pt, &[var, coord, z]),
                1,
                None,
            ));
        }
        if dst.ty != ty::UAV && dst.ty != ty::TGSM {
            return un(format!("atomic on a {} operand", dst.type_name()));
        }
        let (var, stride, shared) = self.buf_of(dst)?;
        let a = self.src(addr, K::U)?;
        let x = self.extract(a, K::U, 0);
        let word = if stride > 0 {
            let y = self.extract(a, K::U, 1);
            self.word_of(stride, Some(x), y)
        } else {
            self.word_of(0, None, x)
        };
        let ok = self.in_bounds(var, shared, word);
        Ok((
            self.word_ptr(var, shared, word),
            if shared { 2 } else { 1 },
            ok,
        ))
    }

    fn atomic(&mut self, i: &Inst) -> R<()> {
        let name = i.name().unwrap_or("");
        let imm = name.starts_with("imm_");
        let base = name
            .trim_start_matches("imm_")
            .trim_start_matches("atomic_");
        let o = &i.operands;
        let u = self.scalar(K::U);
        let (sem, one) = (self.cu(0), self.cu(1));
        if base == "alloc" || base == "consume" {
            let o = Self::ops(i, 2)?;
            let Some(reg) = o[1].reg() else {
                return un("counter operand");
            };
            let p = self.counter_ptr(reg);
            let r = if base == "alloc" {
                self.def(Op::AtomicIAdd, u, &[p, one, sem, one])
            } else {
                let old = self.def(Op::AtomicISub, u, &[p, one, sem, one]);
                self.def(Op::ISub, u, &[old, one])
            };
            let v = self.splat(r, K::U);
            return self.write_k(&o[0], v, K::U, false);
        }
        let rest = if imm {
            Self::ops(i, 1)?;
            &o[1..]
        } else {
            &o[..]
        };
        let cmp = base == "cmp_exch" || base == "cmp_store";
        if rest.len() < if cmp { 4 } else { 3 } {
            return un(format!("{name}: operand count"));
        }
        let (ptr, scope, ok) = self.atomic_ptr(&rest[0], &rest[1])?;
        let sc = self.cu(scope);
        let scratch = if ok.is_some() && imm {
            let zero = self.cu(0);
            let pt = self.ptr(StorageClass::Private, u);
            let v = self.m.global_var(pt, StorageClass::Private, Some(zero));
            self.iface.push(v);
            self.push(Op::Store, &[v, zero]);
            Some(v)
        } else {
            None
        };
        let g = self.guard(ok);
        let r = if cmp {
            let c = self.src_scalar(&rest[2], K::U)?;
            let v = self.src_scalar(&rest[3], K::U)?;
            self.def(Op::AtomicCompareExchange, u, &[ptr, sc, sem, sem, v, c])
        } else {
            let op = match base {
                "iadd" => Op::AtomicIAdd,
                "and" => Op::AtomicAnd,
                "or" => Op::AtomicOr,
                "xor" => Op::AtomicXor,
                "imax" => Op::AtomicSMax,
                "imin" => Op::AtomicSMin,
                "umax" => Op::AtomicUMax,
                "umin" => Op::AtomicUMin,
                "exch" => Op::AtomicExchange,
                n => return un(format!("opcode {n}")),
            };
            let v = self.src_scalar(&rest[2], K::U)?;
            self.def(op, u, &[ptr, sc, sem, v])
        };
        let r = match scratch {
            Some(v) => {
                self.push(Op::Store, &[v, r]);
                self.unguard(g);
                self.def(Op::Load, u, &[v])
            }
            None => {
                self.unguard(g);
                r
            }
        };
        if imm {
            let v = self.splat(r, K::U);
            self.write_k(&o[0], v, K::U, false)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::container::{build, parse};
    use super::super::decode::{build::*, decode};
    use super::*;

    /// Translates a hand-built program; validates it with `spirv-val` when the tool exists.
    fn run(kind: u32, major: u32, insts: &[Vec<u32>]) -> R<Vec<u32>> {
        let blob = build(&[(b"SHEX", shex(kind, major, insts))]);
        let c = parse(&blob).unwrap();
        let p = decode(c.program().unwrap()).unwrap();
        let w = translate(&c, &p)?;
        assert_eq!(w[0], spirv::MAGIC_NUMBER);
        let path = std::env::temp_dir().join(format!(
            "nativ64-dxbc-test-{}-{}.spv",
            std::process::id(),
            w.len()
        ));
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();
        if let Ok(o) = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.2"])
            .arg(&path)
            .output()
        {
            assert!(
                o.status.success(),
                "spirv-val: {}",
                String::from_utf8_lossy(&o.stderr)
            );
        }
        let _ = std::fs::remove_file(&path);
        Ok(w)
    }

    fn vs_head() -> Vec<Vec<u32>> {
        vec![
            op(89, 0, &[&swz(8, [0, 1, 2, 3], &[0, 4])], &[]),
            op(95, 0, &[&mask(1, 0xf, &[0])], &[]),
            op(103, 0, &[&mask(2, 0xf, &[0])], &[1]),
            op(101, 0, &[&mask(2, 0xf, &[1])], &[]),
            op(104, 0, &[], &[2]),
        ]
    }

    #[test]
    fn min_max_ignore_nan_and_float_to_int_saturates() {
        let mut p = vs_head();
        let srcs = || [swz(1, [0, 1, 2, 3], &[0]), swz(8, [0, 1, 2, 3], &[0, 0])];
        let [a, b] = srcs();
        // min, max r0, v0, cb0[0]; ftoi, ftou r0, v0
        p.push(op(51, 0, &[&mask(0, 0xf, &[0]), &a, &b], &[]));
        p.push(op(52, 0, &[&mask(0, 0xf, &[0]), &a, &b], &[]));
        p.push(op(27, 0, &[&mask(0, 0xf, &[0]), &a], &[]));
        p.push(op(28, 0, &[&mask(0, 0xf, &[0]), &a], &[]));
        p.push(op(
            54,
            0,
            &[&mask(2, 0xf, &[0]), &swz(0, [0, 1, 2, 3], &[0])],
            &[],
        ));
        p.push(op(62, 0, &[], &[]));
        let w = run(1, 5, &p).unwrap();
        let mut ext = Vec::new();
        let mut is_nan = 0;
        let mut k = 5;
        while k < w.len() {
            let (n, opc) = ((w[k] >> 16) as usize, w[k] & 0xffff);
            if opc == Op::ExtInst as u32 {
                ext.push(w[k + 4]);
            }
            is_nan += (opc == Op::IsNan as u32) as u32;
            k += n.max(1);
        }
        for e in [GLSL_NMIN, GLSL_NMAX, GLSL_NCLAMP] {
            assert!(ext.contains(&e), "GLSL.std.450 {e} missing from {ext:?}");
        }
        // Not FMin (37) or FMax (40), whose NaN result is undefined.
        assert!(!ext.contains(&37) && !ext.contains(&40));
        // ftoi and ftou each turn NaN into 0.
        assert_eq!(is_nan, 2);
    }

    #[test]
    fn vertex_arithmetic_and_masks() {
        let mut p = vs_head();
        p.extend([
            // mul r0.xyzw, v0.xxxx, cb0[0].xyzw
            op(
                56,
                0,
                &[
                    &mask(0, 0xf, &[0]),
                    &swz(1, [0; 4], &[0]),
                    &swz(8, [0, 1, 2, 3], &[0, 0]),
                ],
                &[],
            ),
            // mad_sat r1.xy, r0.xyzw, cb0[1].xyzw, -cb0[2].xyzw (neg via extended token)
            op(
                50,
                1 << 2,
                &[
                    &mask(0, 0b11, &[1]),
                    &swz(0, [0, 1, 2, 3], &[0]),
                    &swz(8, [0, 1, 2, 3], &[0, 1]),
                    &{
                        let mut v = swz(8, [0, 1, 2, 3], &[0, 2]);
                        v[0] |= 1 << 31;
                        v.insert(1, 1 | 1 << 6);
                        v
                    },
                ],
                &[],
            ),
            // dp3 r0.w, r0.xyzw, r1.xyzw ; rsq r0.x, |r0.w|
            op(
                16,
                0,
                &[
                    &mask(0, 0b1000, &[0]),
                    &swz(0, [0, 1, 2, 3], &[0]),
                    &swz(0, [0, 1, 2, 3], &[1]),
                ],
                &[],
            ),
            op(68, 0, &[&mask(0, 1, &[0]), &swz(0, [3; 4], &[0])], &[]),
            op(
                54,
                0,
                &[&mask(2, 0xf, &[0]), &swz(0, [0, 1, 2, 3], &[0])],
                &[],
            ),
            op(
                54,
                0,
                &[&mask(2, 0xf, &[1]), &swz(0, [0, 1, 2, 3], &[1])],
                &[],
            ),
            op(62, 0, &[], &[]),
        ]);
        run(1, 5, &p).unwrap();
    }

    #[test]
    fn integer_ops_compare_and_movc() {
        let mut p = vs_head();
        p.extend([
            // ftou r0.x, v0.x ; ishl r0.y, r0.x, l(3) ; ult r0.z, r0.y, l(5) ; movc r0.w, r0.z, v0.x, l(2.0)
            op(28, 0, &[&mask(0, 1, &[0]), &swz(1, [0; 4], &[0])], &[]),
            op(
                41,
                0,
                &[&mask(0, 2, &[0]), &swz(0, [0; 4], &[0]), &[1 | 4 << 12, 3]],
                &[],
            ),
            op(
                79,
                0,
                &[&mask(0, 4, &[0]), &swz(0, [1; 4], &[0]), &[1 | 4 << 12, 5]],
                &[],
            ),
            op(
                55,
                0,
                &[
                    &mask(0, 8, &[0]),
                    &swz(0, [2; 4], &[0]),
                    &swz(1, [0; 4], &[0]),
                    &[1 | 4 << 12, 0x4000_0000],
                ],
                &[],
            ),
            op(
                54,
                0,
                &[&mask(2, 0xf, &[0]), &swz(0, [0, 1, 2, 3], &[0])],
                &[],
            ),
            op(62, 0, &[], &[]),
        ]);
        run(1, 4, &p).unwrap();
    }

    #[test]
    fn pixel_sample_and_discard() {
        let p = vec![
            op(98, 2, &[&mask(1, 0xf, &[1])], &[]),
            op(88, 3, &[&mask(7, 0xf, &[0])], &[0x5555]),
            op(90, 0, &[&mask(6, 0, &[0])], &[]),
            op(101, 0, &[&mask(2, 0xf, &[0])], &[]),
            op(104, 0, &[], &[1]),
            // sample r0.xyzw, v1.xyxx, t0.zyxw, s0
            op(
                69,
                0,
                &[
                    &mask(0, 0xf, &[0]),
                    &swz(1, [0, 1, 0, 0], &[1]),
                    &swz(7, [2, 1, 0, 3], &[0]),
                    &swz(6, [0; 4], &[0]),
                ],
                &[],
            ),
            // discard_nz r0.w
            op(13, 1 << 7, &[&swz(0, [3; 4], &[0])], &[]),
            op(
                54,
                0,
                &[&mask(2, 0xf, &[0]), &swz(0, [0, 1, 2, 3], &[0])],
                &[],
            ),
            op(62, 0, &[], &[]),
        ];
        run(0, 5, &p).unwrap();
    }

    #[test]
    fn if_else_loop_break() {
        let mut p = vs_head();
        let s = |r| swz(0, [0; 4], &[r]);
        p.extend([
            op(
                54,
                0,
                &[&mask(0, 0xf, &[0]), &swz(1, [0, 1, 2, 3], &[0])],
                &[],
            ),
            op(31, 1 << 7, &[&s(0)], &[]),
            op(54, 0, &[&mask(0, 1, &[1]), &s(0)], &[]),
            op(18, 0, &[], &[]),
            op(54, 0, &[&mask(0, 1, &[1]), &s(1)], &[]),
            op(21, 0, &[], &[]),
            op(48, 0, &[], &[]),
            op(3, 1 << 7, &[&s(1)], &[]),
            op(0, 0, &[&mask(0, 1, &[1]), &s(1), &s(0)], &[]),
            op(22, 0, &[], &[]),
            op(
                54,
                0,
                &[&mask(2, 0xf, &[0]), &swz(0, [0, 1, 2, 3], &[1])],
                &[],
            ),
            op(
                54,
                0,
                &[&mask(2, 0xf, &[1]), &swz(0, [0, 1, 2, 3], &[0])],
                &[],
            ),
            op(62, 0, &[], &[]),
        ]);
        run(1, 5, &p).unwrap();
    }

    #[test]
    fn layer_output() {
        let p = vec![
            op(95, 0, &[&mask(1, 0xf, &[0])], &[]),
            op(103, 0, &[&mask(2, 0xf, &[0])], &[1]),
            op(103, 0, &[&mask(2, 0x1, &[1])], &[4]),
            op(
                54,
                0,
                &[&mask(2, 0xf, &[0]), &swz(1, [0, 1, 2, 3], &[0])],
                &[],
            ),
            op(54, 0, &[&mask(2, 0x1, &[1]), &swz(1, [0; 4], &[0])], &[]),
            op(62, 0, &[], &[]),
        ];
        run(1, 5, &p).unwrap();
    }

    fn imm(v: u32) -> Vec<u32> {
        vec![1 | 4 << 12, v]
    }

    fn imm4(v: [u32; 4]) -> Vec<u32> {
        vec![2 | 4 << 12, v[0], v[1], v[2], v[3]]
    }

    /// Declarations shared by the compute tests: 8x8x1 threads, ids, one temp.
    fn cs_head() -> Vec<Vec<u32>> {
        vec![
            op(155, 0, &[], &[8, 8, 1]),
            op(95, 0, &[&mask(32, 7, &[])], &[]),
            op(95, 0, &[&mask(33, 3, &[])], &[]),
            op(95, 0, &[&mask(34, 3, &[])], &[]),
            op(95, 0, &[&mask(36, 1, &[])], &[]),
            op(104, 0, &[], &[4]),
        ]
    }

    #[test]
    fn compute_raw_tgsm_barrier_atomics() {
        let mut p = cs_head();
        p.extend([
            op(157, 0, &[&mask(30, 0, &[0])], &[]),
            op(161, 0, &[&mask(7, 0, &[0])], &[]),
            op(159, 0, &[&mask(31, 0, &[0])], &[256]),
            op(160, 0, &[&mask(31, 0, &[1])], &[8, 16]),
            // ld_raw r0.xyz, vThreadID.x, t0.xyzx
            op(
                165,
                0,
                &[
                    &mask(0, 7, &[0]),
                    &swz(32, [0; 4], &[]),
                    &swz(7, [0, 1, 2, 0], &[0]),
                ],
                &[],
            ),
            // store_raw g0.x, vThreadIDInGroupFlattened.x, r0.x
            op(
                166,
                0,
                &[
                    &mask(31, 1, &[0]),
                    &swz(36, [0; 4], &[]),
                    &swz(0, [0; 4], &[0]),
                ],
                &[],
            ),
            // store_structured g1.xy, r0.x, l(4), r0.xyzw
            op(
                168,
                0,
                &[
                    &mask(31, 3, &[1]),
                    &swz(0, [0; 4], &[0]),
                    &imm(4),
                    &swz(0, [0, 1, 2, 3], &[0]),
                ],
                &[],
            ),
            // sync_g_t (threads in group + group shared memory)
            op(190, 3, &[], &[]),
            // atomic_iadd g0, l(0), l(1)
            op(173, 0, &[&mask(31, 0, &[0]), &imm(0), &imm(1)], &[]),
            // atomic_iadd g1, l(1, 8, 0, 0), l(1) : structured group memory
            op(
                173,
                0,
                &[&mask(31, 0, &[1]), &imm4([1, 8, 0, 0]), &imm(1)],
                &[],
            ),
            // imm_atomic_umax r0.y, u0, l(4), r0.x ; imm_atomic_cmp_exch r0.z, u0, l(8), r0.x, r0.y
            op(
                188,
                0,
                &[
                    &mask(0, 2, &[0]),
                    &mask(30, 0, &[0]),
                    &imm(4),
                    &swz(0, [0; 4], &[0]),
                ],
                &[],
            ),
            op(
                185,
                0,
                &[
                    &mask(0, 4, &[0]),
                    &mask(30, 0, &[0]),
                    &imm(8),
                    &swz(0, [0; 4], &[0]),
                    &swz(0, [1; 4], &[0]),
                ],
                &[],
            ),
            // ld_structured r0.w, vThreadID.x, l(4), g1.xxxx ; store_raw u0.xyzw, l(0), r0
            op(
                167,
                0,
                &[
                    &mask(0, 8, &[0]),
                    &swz(32, [0; 4], &[]),
                    &imm(4),
                    &swz(31, [0; 4], &[1]),
                ],
                &[],
            ),
            op(
                166,
                0,
                &[&mask(30, 0xf, &[0]), &imm(0), &swz(0, [0, 1, 2, 3], &[0])],
                &[],
            ),
            // bufinfo r0.x, t0
            op(121, 0, &[&mask(0, 1, &[0]), &swz(7, [0; 4], &[0])], &[]),
            op(62, 0, &[], &[]),
        ]);
        run(5, 5, &p).unwrap();
    }

    #[test]
    fn compute_switch_with_fallthrough_and_loop() {
        let mut p = cs_head();
        let r0x = || swz(0, [0; 4], &[0]);
        p.extend([
            op(157, 0, &[&mask(30, 0, &[0])], &[]),
            op(54, 0, &[&mask(0, 1, &[0]), &imm(0)], &[]),
            op(48, 0, &[], &[]),
            op(76, 0, &[&swz(32, [0; 4], &[])], &[]),
            op(6, 0, &[&imm(1)], &[]),
            op(54, 0, &[&mask(0, 1, &[0]), &imm(10)], &[]),
            op(2, 0, &[], &[]),
            op(6, 0, &[&imm(2)], &[]),
            op(6, 0, &[&imm(3)], &[]),
            op(54, 0, &[&mask(0, 1, &[0]), &imm(20)], &[]),
            // a continue inside the switch targets the loop, a break the switch
            op(7, 0, &[], &[]),
            op(10, 0, &[], &[]),
            op(54, 0, &[&mask(0, 1, &[0]), &imm(30)], &[]),
            op(23, 0, &[], &[]),
            op(3, 1 << 7, &[&r0x()], &[]),
            op(22, 0, &[], &[]),
            op(166, 0, &[&mask(30, 1, &[0]), &imm(0), &r0x()], &[]),
            op(62, 0, &[], &[]),
        ]);
        run(5, 5, &p).unwrap();
    }

    #[test]
    fn compute_bit_operations() {
        let mut p = cs_head();
        let r = |n, c| swz(0, [c; 4], &[n]);
        p.extend([
            op(157, 0, &[&mask(30, 0, &[0])], &[]),
            // ubfe r0.x, l(4), l(8), vThreadID.x ; ibfe r0.y, l(4), l(8), r0.x
            op(
                138,
                0,
                &[&mask(0, 1, &[0]), &imm(4), &imm(8), &swz(32, [0; 4], &[])],
                &[],
            ),
            op(
                139,
                0,
                &[&mask(0, 2, &[0]), &imm(4), &imm(8), &r(0, 0)],
                &[],
            ),
            // bfi r0.z, l(4), l(8), r0.x, r0.y ; bfrev, countbits
            op(
                140,
                0,
                &[&mask(0, 4, &[0]), &imm(4), &imm(8), &r(0, 0), &r(0, 1)],
                &[],
            ),
            op(141, 0, &[&mask(0, 8, &[0]), &r(0, 2)], &[]),
            op(134, 0, &[&mask(0, 1, &[1]), &r(0, 3)], &[]),
            // firstbit_hi / shi / lo
            op(135, 0, &[&mask(0, 2, &[1]), &r(0, 0)], &[]),
            op(137, 0, &[&mask(0, 4, &[1]), &r(0, 1)], &[]),
            op(136, 0, &[&mask(0, 8, &[1]), &r(0, 2)], &[]),
            // f32tof16 / f16tof32
            op(
                130,
                0,
                &[&mask(0, 3, &[2]), &swz(0, [0, 1, 0, 0], &[1])],
                &[],
            ),
            op(
                131,
                0,
                &[&mask(0, 0xc, &[2]), &swz(0, [0, 0, 0, 1], &[2])],
                &[],
            ),
            // udiv r3.x, r3.y, r0.x, r0.y ; imul r3.z, r3.w, r0.x, r0.y (high half kept)
            op(
                78,
                0,
                &[&mask(0, 1, &[3]), &mask(0, 2, &[3]), &r(0, 0), &r(0, 1)],
                &[],
            ),
            op(
                38,
                0,
                &[&mask(0, 4, &[3]), &mask(0, 8, &[3]), &r(0, 0), &r(0, 1)],
                &[],
            ),
            // swapc r2.x, r2.y, r1.x, r0.x, r0.y
            op(
                142,
                0,
                &[
                    &mask(0, 1, &[2]),
                    &mask(0, 2, &[2]),
                    &r(1, 0),
                    &r(0, 0),
                    &r(0, 1),
                ],
                &[],
            ),
            op(
                166,
                0,
                &[&mask(30, 0xf, &[0]), &imm(0), &swz(0, [0, 1, 2, 3], &[3])],
                &[],
            ),
            op(62, 0, &[], &[]),
        ]);
        run(5, 5, &p).unwrap();
    }

    #[test]
    fn compute_typed_uav_resinfo_counter_and_ms() {
        let mut p = cs_head();
        p.extend([
            // typed 2D uav with atomics (r32 integer format), a counter uav, a 2D and a 2DMS texture
            op(156, 3, &[&mask(30, 0, &[1])], &[0x4444]),
            op(156, 3, &[&mask(30, 0, &[2])], &[0x5555]),
            op(158, 0, &[&mask(30, 0, &[3])], &[16]),
            op(88, 3, &[&mask(7, 0, &[0])], &[0x5555]),
            op(88, 4, &[&mask(7, 0, &[1])], &[0x5555, 4]),
            // atomic_iadd u1, vThreadID.xyxx, l(1) ; ld_uav_typed r0, vThreadID.xyzz, u1 ; store u2
            op(
                173,
                0,
                &[&mask(30, 0, &[1]), &swz(32, [0, 1, 0, 0], &[]), &imm(1)],
                &[],
            ),
            op(
                163,
                0,
                &[
                    &mask(0, 0xf, &[0]),
                    &swz(32, [0, 1, 2, 2], &[]),
                    &swz(30, [0, 1, 2, 3], &[1]),
                ],
                &[],
            ),
            op(
                164,
                0,
                &[
                    &mask(30, 0xf, &[2]),
                    &swz(32, [0, 1, 2, 2], &[]),
                    &swz(0, [0, 1, 2, 3], &[0]),
                ],
                &[],
            ),
            // resinfo r1.xy, l(0), t0.xyzw ; resinfo_uint r1.zw, l(0), u2.zwxy ; resinfo_rcpFloat
            op(
                61,
                0,
                &[&mask(0, 3, &[1]), &imm(0), &swz(7, [0, 1, 2, 3], &[0])],
                &[],
            ),
            op(
                61,
                2,
                &[&mask(0, 0xc, &[1]), &imm(0), &swz(30, [2, 3, 0, 1], &[2])],
                &[],
            ),
            op(
                61,
                1,
                &[&mask(0, 3, &[2]), &imm(1), &swz(7, [0, 1, 2, 3], &[0])],
                &[],
            ),
            // ld_ms r2.x, r0.xyzw, t1.xyzw, l(1) ; samplepos r2.zw, t1.xxxy, l(1)
            op(
                46,
                0,
                &[
                    &mask(0, 1, &[2]),
                    &swz(0, [0, 1, 2, 3], &[0]),
                    &swz(7, [0, 1, 2, 3], &[1]),
                    &imm(1),
                ],
                &[],
            ),
            op(
                110,
                0,
                &[&mask(0, 0xc, &[2]), &swz(7, [0, 0, 0, 1], &[1]), &imm(1)],
                &[],
            ),
            // imm_atomic_alloc / consume on a counter
            op(178, 0, &[&mask(0, 1, &[3]), &mask(30, 0, &[3])], &[]),
            op(179, 0, &[&mask(0, 2, &[3]), &mask(30, 0, &[3])], &[]),
            // store_structured u3.x, l(0), l(0), r3.x
            op(
                168,
                0,
                &[&mask(30, 1, &[3]), &imm(0), &imm(0), &swz(0, [0; 4], &[3])],
                &[],
            ),
            op(62, 0, &[], &[]),
        ]);
        run(5, 5, &p).unwrap();
    }

    /// (execution model, execution modes with their operands) of the first entry point.
    fn entry_of(w: &[u32]) -> (u32, Vec<(u32, Vec<u32>)>) {
        let (mut model, mut modes) = (u32::MAX, Vec::new());
        let mut at = 5;
        while at < w.len() {
            let (n, o) = ((w[at] >> 16) as usize, w[at] & 0xffff);
            match o {
                15 => model = w[at + 1],
                16 => modes.push((w[at + 2], w[at + 3..at + n].to_vec())),
                _ => {}
            }
            at += n.max(1);
        }
        (model, modes)
    }

    fn has_capability(w: &[u32], cap: u32) -> bool {
        let mut at = 5;
        while at < w.len() {
            let (n, o) = ((w[at] >> 16) as usize, w[at] & 0xffff);
            if o == 17 && w[at + 1] == cap {
                return true;
            }
            at += n.max(1);
        }
        false
    }

    fn hull_decls(domain: u32, partition: u32, prim: u32) -> Vec<Vec<u32>> {
        vec![
            op(113, 0, &[], &[]),
            op(147, 3, &[], &[]),
            op(148, 3, &[], &[]),
            op(149, domain, &[], &[]),
            op(150, partition, &[], &[]),
            op(151, prim, &[], &[]),
        ]
    }

    #[test]
    fn hull_fork_phase_writes_tessellation_levels() {
        let mut p = hull_decls(2, 3, 4);
        p.extend([
            op(115, 0, &[], &[]),
            op(153, 0, &[], &[3]),
            op(95, 0, &[&mask(23, 1, &[])], &[]),
            op(103, 0, &[&mask(2, 1, &[0])], &[17]),
            op(103, 0, &[&mask(2, 1, &[1])], &[18]),
            op(103, 0, &[&mask(2, 1, &[2])], &[19]),
            op(103, 0, &[&mask(2, 1, &[3])], &[20]),
            op(104, 0, &[], &[1]),
            // mov r0.x, vForkInstanceID.x ; mov o0.x, l(2.0) ; mov o3.x, l(3.0)
            op(54, 0, &[&mask(0, 1, &[0]), &swz(23, [0; 4], &[])], &[]),
            op(54, 0, &[&mask(2, 1, &[0]), &imm4([2f32.to_bits(); 4])], &[]),
            op(54, 0, &[&mask(2, 1, &[3]), &imm4([3f32.to_bits(); 4])], &[]),
            op(62, 0, &[], &[]),
        ]);
        let w = run(3, 5, &p).unwrap();
        assert!(has_capability(&w, 3)); // Tessellation
        let (model, modes) = entry_of(&w);
        assert_eq!(model, 1); // TessellationControl
        let has = |m: u32, a: &[u32]| modes.iter().any(|x| x.0 == m && x.1 == a);
        assert!(has(22, &[])); // Triangles
        assert!(has(26, &[3])); // OutputVertices 3
        assert!(has(3, &[])); // SpacingFractionalOdd
        assert!(has(5, &[])); // VertexOrderCcw
    }

    #[test]
    fn hull_control_point_phase_and_quad_levels() {
        let mut p = hull_decls(3, 1, 3);
        p.extend([
            op(114, 0, &[], &[]),
            op(95, 0, &[&mask(25, 0xf, &[3, 0])], &[]),
            op(101, 0, &[&mask(2, 0xf, &[0])], &[]),
            // mov o0.xyzw, vicp[1][0].xyzw
            op(
                54,
                0,
                &[&mask(2, 0xf, &[0]), &swz(25, [0, 1, 2, 3], &[1, 0])],
                &[],
            ),
            op(62, 0, &[], &[]),
            op(115, 0, &[], &[]),
            op(103, 0, &[&mask(2, 1, &[0])], &[11]),
            op(103, 0, &[&mask(2, 1, &[1])], &[12]),
            op(103, 0, &[&mask(2, 1, &[2])], &[13]),
            op(103, 0, &[&mask(2, 1, &[3])], &[14]),
            op(103, 0, &[&mask(2, 1, &[4])], &[15]),
            op(103, 0, &[&mask(2, 1, &[5])], &[16]),
            // mov o4.x, vocp[0][0].x
            op(54, 0, &[&mask(2, 1, &[4]), &swz(26, [0; 4], &[0, 0])], &[]),
            op(62, 0, &[], &[]),
        ]);
        let w = run(3, 5, &p).unwrap();
        let (model, modes) = entry_of(&w);
        assert_eq!(model, 1);
        assert!(modes.iter().any(|m| m.0 == 24)); // Quads
        assert!(modes.iter().any(|m| m.0 == 1)); // SpacingEqual
        assert!(modes.iter().any(|m| m.0 == 4)); // VertexOrderCw
    }

    #[test]
    fn domain_program_reads_control_points_and_the_domain_point() {
        let p = vec![
            op(149, 3, &[], &[]),
            op(147, 3, &[], &[]),
            op(95, 0, &[&mask(28, 7, &[])], &[]),
            op(95, 0, &[&mask(25, 0xf, &[3, 0])], &[]),
            op(103, 0, &[&mask(2, 0xf, &[0])], &[1]),
            // mov o0.xyzw, vicp[1][0].xyzw ; mov o0.x, vDomain.y
            op(
                54,
                0,
                &[&mask(2, 0xf, &[0]), &swz(25, [0, 1, 2, 3], &[1, 0])],
                &[],
            ),
            op(54, 0, &[&mask(2, 1, &[0]), &swz(28, [1; 4], &[])], &[]),
            op(62, 0, &[], &[]),
        ];
        let w = run(4, 5, &p).unwrap();
        assert!(has_capability(&w, 3));
        let (model, modes) = entry_of(&w);
        assert_eq!(model, 2); // TessellationEvaluation
        assert!(modes.iter().any(|m| m.0 == 24)); // Quads
    }

    #[test]
    fn tessellation_stages_use_their_own_binding_bases() {
        // dcl_constantbuffer cb1[4] in a hull and a domain program: bindings 29 and 43
        let cb = op(89, 0, &[&swz(8, [0, 1, 2, 3], &[1, 4])], &[]);
        let mut hull = hull_decls(2, 1, 3);
        hull.extend([cb.clone(), op(115, 0, &[], &[]), op(62, 0, &[], &[])]);
        let w = run(3, 5, &hull).unwrap();
        assert!(crate::backend::vk::dxrender::scan_bindings(&w)
            .iter()
            .any(|u| u.0 == 0 && u.1 == 29));
        let dom = vec![
            op(149, 2, &[], &[]),
            op(147, 3, &[], &[]),
            cb,
            op(62, 0, &[], &[]),
        ];
        let w = run(4, 5, &dom).unwrap();
        assert!(crate::backend::vk::dxrender::scan_bindings(&w)
            .iter()
            .any(|u| u.0 == 0 && u.1 == 43));
    }

    #[test]
    fn refuses_what_it_cannot_do() {
        let e = run(2, 5, &[op(62, 0, &[], &[])]).unwrap_err();
        assert_eq!(e.0, "stage gs");
        let e = run(1, 5, &[op(191, 0, &[&swz(0, [0; 4], &[0])], &[])]).unwrap_err();
        assert_eq!(e.0, "opcode dadd");
    }
}
