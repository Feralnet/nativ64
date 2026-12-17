//! Stage inputs and outputs of the hardware stages (`docs/shaders.md`, Inputs and outputs;
//! chunks 8, 9b and 10c): what the stage data and the container signatures say about the entry registers,
//! the vertex attributes, the pixel inputs and the render targets, and the linking of a
//! VS+PS pair by semantic. The emitter (`spirv/emit/stage.rs`) turns a `StageIo` into the
//! entry point.

use crate::fx::HashSet;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;

use super::container::{SigElement, Signature};
use super::gfx10;
use super::ir::{self, EntryRegs, IrError, PS_INPUT_DWORDS};
use super::native::{PsInput, Record, StageData, VsInput, VsOutput};
use super::resource::Translated;
use super::spirv::rect::RectInterface;
use super::spirv::{self, Host, SpirvError};
use super::structure::{self, StructError};
use super::ParsedShader;

/// The component class of an input or output: what the Vulkan format is read as.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class {
    Float,
    Uint,
    Sint,
}

/// The class of a DXGI format (`D3D12_GRAPHICS_PIPELINE_STATE_DESC` render target formats):
/// the integer formats, float for the rest (UNORM, SNORM, FLOAT) and for the unknown.
pub fn dxgi_class(format: u32) -> Class {
    match format {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => Class::Uint,
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => Class::Sint,
        _ => Class::Float,
    }
}

/// Whether a render target format is A8_UNORM, which the replay stores as an R8 image: its
/// exports keep only channel 3 (alpha), written to red.
pub fn a8_target(format: u32) -> bool {
    format == 65
}

/// The largest colour a render target of this format holds on the console, for the unsigned
/// HDR formats a host half float would overflow: R9G9B9E5 (67, held in R16G16B16A16_SFLOAT,
/// `docs/gpu.md` Texture and view formats) clamps at 65408, R11G11B10_FLOAT (26) at 65024. A
/// host half float stores a larger value as infinity, which a tonemap turns into black.
pub fn hdr_max(format: u32) -> Option<f32> {
    match format {
        67 => Some(65408.0),
        26 => Some(65024.0),
        _ => None,
    }
}

fn sig_class(e: Option<&SigElement>) -> Class {
    match e.map(|e| e.component_type) {
        Some(1) => Class::Uint,
        Some(2) => Class::Sint,
        _ => Class::Float,
    }
}

/// The signature element a stage-data row names: its register is the row.
fn element(sig: Option<&Signature>, row: u8, mask: u8) -> Option<&SigElement> {
    let sig = sig?;
    let on_row = || sig.elements.iter().filter(|e| e.register == u32::from(row));
    on_row()
        .find(|e| e.mask & mask != 0)
        .or_else(|| on_row().next())
}

/// Half inputs require one complete, unambiguous signature row; do not use the ordinary
/// legacy row fallback to infer which half is exported.
fn half_element(sig: Option<&Signature>, row: u8) -> Option<&SigElement> {
    let mut rows = sig?
        .elements
        .iter()
        .filter(|e| e.register == u32::from(row));
    let e = rows.next()?;
    (rows.next().is_none()
        && e.system_value == 0
        && e.stream == 0
        // Native float16 signatures use FLOAT16 (6), independently of MinPrecision.
        // FLOAT32 (3) also occurs with native half transport after compilation.
        && matches!(e.component_type, 3 | 6)
        && e.mask != 0)
        .then_some(e)
}

/// A semantic: upper-cased name and index.
type Semantic = (String, u32);

fn semantic(e: &SigElement) -> Semantic {
    (e.name.to_ascii_uppercase(), e.index)
}

/// A vertex attribute: the fetch routine's result, from a Vulkan vertex input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VsAttr {
    /// The input's index in the stage data.
    pub location: u32,
    pub first_vgpr: u16,
    /// Channels fetched (bit c: VGPR `first_vgpr + c`).
    pub mask: u8,
    pub class: Class,
    pub semantic: Option<(String, u32)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VsIo {
    pub user: Range<u16>,
    /// The user SGPRs the layout marks as tables or heaps (root types 3, 5, 6).
    pub tables: BTreeSet<u16>,
    /// The layout has a heap row (root type 5): the program indexes the resource heap with
    /// numbers it computes, so which textures it samples is known only to the GPU.
    pub whole_heap: bool,
    pub attrs: Vec<VsAttr>,
    /// `exp param n` → location (an output nothing reads has none and is dropped).
    pub params: BTreeMap<u8, u32>,
    /// Half-float transport at each linked location.
    pub halves: BTreeMap<u32, HalfInput>,
    /// The stage data lists clip distance outputs (usage 7).
    pub clip: bool,
}

/// What a pixel-shader input VGPR holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsVgpr {
    /// A barycentric coordinate (`pair` 0 is i, 1 is j).
    Bary {
        linear: bool,
        centroid: bool,
        sample: bool,
        pair: u8,
    },
    /// Fragment position x, y, z, w (0..3).
    Pos(u8),
    FrontFace,
    Ancillary,
    Coverage,
    /// Anything the translation does not provide (pull model, line stipple, fixed position).
    Other(&'static str),
}

/// The linked representation of an exported dword containing half floats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HalfInput {
    /// Preserve both halves as raw bits; interpolation must be flat.
    Flat,
    /// Unpack before interpolation. A packed input has a second vec4 location.
    Interpolated { high: Option<u32> },
}

/// A pixel input (`v_interp attr n`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PsAttr {
    /// `None`: no vertex output of that semantic, the input reads its default.
    pub location: Option<u32>,
    pub usage: u8,
    pub mask: u8,
    pub default: u8,
    pub flat: bool,
    pub linear: bool,
    pub fp16: bool,
    /// Two 16-bit values per dword (two signature rows share one input).
    pub pack2: bool,
    /// Present only when the exporting stage has agreed to this representation.
    pub half: Option<HalfInput>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PsIo {
    pub user: Range<u16>,
    pub tables: BTreeSet<u16>,
    /// The layout has a heap row (root type 5): the program indexes the resource heap with
    /// numbers it computes, so which textures it samples is known only to the GPU.
    pub whole_heap: bool,
    pub vgprs: BTreeMap<u16, PsVgpr>,
    pub attrs: BTreeMap<u8, PsAttr>,
    /// Packed channels per linked location (`Link::packs`).
    pub packs: BTreeMap<u32, Packed>,
    /// Class of each render target (`Float` past the end).
    pub targets: Vec<Class>,
    /// Targets of format A8_UNORM (stored as R8: the exported alpha lands in red, see `a8_target`).
    pub a8: Vec<bool>,
    /// Per target, the bits of the largest red, green and blue an unsigned HDR target holds
    /// (`hdr_max`): exports are held to [0, it], a NaN written as it is.
    pub hdr: Vec<Option<u32>>,
    /// MRT1 is the second source for target 0, rather than a separate render target.
    pub dual_source: bool,
}

/// A used-resource row of a compute program: a descriptor at a byte offset of the table the
/// user SGPR `sgpr` holds, and what it is (`UsedResource::kind`: 0 SRV, 3 UAV).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsUsed {
    pub sgpr: u16,
    pub offset: u32,
    pub kind: u8,
    /// Descriptor width from the used-resource row.
    pub dwords: u8,
}

/// A compute program's entry (`docs/shaders.md`, chunk 10c): the user SGPRs from s0, the
/// thread-group ids, the thread-id VGPRs and the workgroup size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CsIo {
    pub user: Range<u16>,
    pub tables: BTreeSet<u16>,
    /// The layout has a heap row (root type 5): the program indexes the resource heap with
    /// numbers it computes, so which textures it samples is known only to the GPU.
    pub whole_heap: bool,
    /// Thread-group size (`LocalSize`).
    pub group: [u32; 3],
    /// The SGPR of each enabled thread-group id and its axis (0 x, 1 y, 2 z).
    pub group_ids: Vec<(u16, u8)>,
    /// Thread-id VGPRs v0.. (1 to 3): `LocalInvocationId` x, y, z.
    pub thread_ids: u16,
    /// The descriptor rows the program uses: an image load or store finds its kind here.
    pub used: Vec<CsUsed>,
    /// LDS size in bytes.
    pub lds_bytes: u32,
    /// The layout puts parameters past the 16 user SGPRs: the program reads them through the
    /// address in user dwords 0-1 (`spill_loads` in `spirv/emit/resource.rs`).
    pub spill: bool,
    /// The user dwords the layout fills with root constants (root type 0).
    pub constants: BTreeSet<u16>,
}

/// A mesh program's entry (`docs/shaders.md`, chunk 9b): the user SGPRs from s8, the group and
/// what it outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshIo {
    /// The user SGPRs: s8 is user dword 0 (`MESH_USER_SGPR`).
    pub user: Range<u16>,
    pub tables: BTreeSet<u16>,
    /// The layout has a heap row (root type 5): the program indexes the resource heap with
    /// numbers it computes, so which textures it samples is known only to the GPU.
    pub whole_heap: bool,
    /// Thread-group size in lanes (`LocalSize` x).
    pub group_lanes: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// Output topology of the stage data (2: triangles).
    pub topology: u8,
    /// `exp param n` → location (an output nothing reads has none and is dropped).
    pub params: BTreeMap<u8, u32>,
    /// Half-float transport at each linked location.
    pub halves: BTreeMap<u32, HalfInput>,
    /// Packed channels per linked location (`Link::packs`).
    pub packs: BTreeMap<u32, Packed>,
    /// The stage data lists clip distance outputs (usage 7).
    pub clip: bool,
    /// How many clip distance outputs the stage data lists (each carries up to four distances).
    pub clip_outputs: u32,
    /// The stage data lists a per-primitive output (bit 7 of its parameter byte).
    pub per_primitive: bool,
    pub used: Vec<CsUsed>,
    /// LDS size in bytes.
    pub lds_bytes: u32,
}

/// The first user SGPR of a mesh program: 8 system SGPRs come before the user data.
pub const MESH_USER_SGPR: u16 = 8;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageIo {
    Vertex(VsIo),
    Pixel(PsIo),
    Compute(CsIo),
    Mesh(MeshIo),
}

impl StageIo {
    pub fn user(&self) -> &Range<u16> {
        match self {
            Self::Vertex(v) => &v.user,
            Self::Pixel(p) => &p.user,
            Self::Compute(c) => &c.user,
            Self::Mesh(m) => &m.user,
        }
    }

    /// A compute program that reads its user data past 16 through user dwords 0-1.
    pub fn spill(&self) -> bool {
        matches!(self, Self::Compute(c) if c.spill)
    }

    /// Whether the program can sample any descriptor of the resource heap (`VsIo::whole_heap`).
    pub fn whole_heap(&self) -> bool {
        match self {
            Self::Vertex(v) => v.whole_heap,
            Self::Pixel(p) => p.whole_heap,
            Self::Compute(c) => c.whole_heap,
            Self::Mesh(m) => m.whole_heap,
        }
    }

    pub fn tables(&self) -> &BTreeSet<u16> {
        match self {
            Self::Vertex(v) => &v.tables,
            Self::Pixel(p) => &p.tables,
            Self::Compute(c) => &c.tables,
            Self::Mesh(m) => &m.tables,
        }
    }

    /// The root block's index (`user_data[i]`, `table_base[i]`) of user SGPR `sgpr`: the
    /// layout's user dword, which a mesh program reads 8 SGPRs higher.
    pub fn root_index(&self, sgpr: u16) -> u16 {
        match self {
            Self::Mesh(_) => sgpr.saturating_sub(MESH_USER_SGPR),
            _ => sgpr,
        }
    }

    /// What the descriptor at byte `offset` of the table in user SGPR `sgpr` is (0 SRV, 3 UAV,
    /// ...): only compute and mesh programs know, from their used-resource rows.
    pub fn descriptor_kind(&self, sgpr: u16, offset: u32) -> Option<u8> {
        let used = match self {
            Self::Compute(c) => &c.used,
            Self::Mesh(m) => &m.used,
            _ => return None,
        };
        used.iter()
            .find(|u| u.sgpr == sgpr && u.offset == offset)
            .map(|u| u.kind)
    }

    /// Whether a used-resource row calls some descriptor a UAV (compute and mesh programs;
    /// the other stages carry no rows and have none).
    pub fn has_uav_rows(&self) -> bool {
        match self {
            Self::Compute(c) => &c.used,
            Self::Mesh(m) => &m.used,
            _ => return false,
        }
        .iter()
        .any(|u| u.kind == 3)
    }
}

/// The user SGPRs the layout marks as tables (type 3) or heaps (types 5 and 6): each holds the
/// low 32 bits of an address the root block carries in full.
fn table_sgprs(rec: &Record) -> BTreeSet<u16> {
    rec.layout
        .iter()
        .filter(|l| matches!(l.root_type, 3 | 5 | 6) && l.user_sgprs > 0)
        .map(|l| u16::from(l.first_user_dword))
        .collect()
}

/// Whether the layout has a row of the resource heap itself (type 5).
fn whole_heap(rec: &Record) -> bool {
    rec.layout.iter().any(|l| l.root_type == 5)
}

/// The locations a VS+PS pair shares.
/// Where each of a location's four channels is carried: `(location, component)`, `None` when
/// no pixel input reads the channel.
pub type Packed = [Option<(u32, u8)>; 4];

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Link {
    /// VS `exp param n` → location.
    pub params: BTreeMap<u8, u32>,
    /// Half-float transport at each linked location.
    pub halves: BTreeMap<u32, HalfInput>,
    /// PS `attr n` → location, `None` when no VS output has its semantic.
    pub attrs: BTreeMap<u8, Option<u32>>,
    /// Where a mesh pair carries each channel of a plain location whose pixel inputs read fewer
    /// than four: `(location, component)` of a scalar both stages declare, the read channels of
    /// several such locations packed together. Absent means a full vec4 at the location itself.
    /// The mesh output reservation counts declared components, and both stages declare the same.
    pub packs: BTreeMap<u32, Packed>,
    /// Ambiguous or incompatible links are refused before either stage is emitted.
    pub refusal: Option<String>,
}

impl Link {
    /// Check complete vec4 locations (zero-based, strictly below `limit`). Callers
    /// with device limits can lower the portable 32-location translation ceiling.
    pub fn check_locations(&self, limit: u32) -> Result<(), SpirvError> {
        let mut occupied: BTreeSet<_> = self.params.values().copied().collect();
        for (&loc, half) in &self.halves {
            let valid = occupied.contains(&loc) && self.attrs.values().any(|a| *a == Some(loc));
            let high_valid = match half {
                HalfInput::Interpolated { high: Some(high) } => occupied.insert(*high),
                _ => true,
            };
            if !valid || !high_valid {
                return Err(SpirvError::Unsupported(spirv::Unsupported {
                    chunk: 8,
                    op: "overlapping or unmatched half-precision interface locations".into(),
                }));
            }
        }
        if occupied.iter().any(|&loc| loc >= limit) {
            return Err(SpirvError::Unsupported(spirv::Unsupported {
                chunk: 8,
                op: format!("a linked interface exceeding {limit} vec4 locations"),
            }));
        }
        Ok(())
    }
}

/// The semantic of each vertex or mesh parameter export.
fn vs_params(outputs: &[VsOutput], sig: Option<&Signature>) -> Vec<(u8, Option<Semantic>)> {
    outputs
        .iter()
        .filter(|o| o.usage == 6)
        .map(|o| (o.param, element(sig, o.row, 0xf).map(semantic)))
        .collect()
}

/// The semantic of each PS input.
fn ps_semantics(inputs: &[PsInput], sig: Option<&Signature>) -> Vec<(u8, Option<Semantic>)> {
    inputs
        .iter()
        .map(|i| (i.attr, element(sig, i.row, i.mask).map(semantic)))
        .collect()
}

/// The parameters whose export the program's code proves packed fp16: an `exp paramN ... compr`.
/// The signature alone cannot prove it when a side has no unambiguous half row, and a 32-bit
/// export read as fp16 is silent garbage. `None` when the code cannot be decoded: no proof.
fn packed_export_params(p: &ParsedShader, rec: &Record) -> Option<BTreeSet<u8>> {
    let code = stage_code(p, rec);
    let mut params = BTreeSet::new();
    let mut at = gfx10::ENTRY;
    while at + 4 <= code.len() {
        let i = gfx10::decode_wave(&code, at, rec.wave32()).ok()?;
        if i.enc == gfx10::Enc::Exp && i.exp.compr && (32..=63).contains(&i.exp.target) {
            params.insert(i.exp.target - 32);
        }
        if i.len == 0 {
            break;
        }
        at += i.len;
    }
    Some(params)
}

/// The signature row whose halves ride in the upper half of each packed fp16 export, by the
/// export's own row. Export records do not name it (their second row repeats the first):
/// the compiler gives each packed export, in row order, the next generic signature row that
/// no export record names. This held for every real VS/mesh and PS pair of the corpus.
fn packed_uppers(outputs: &[VsOutput], sig: Option<&Signature>) -> BTreeMap<u8, u8> {
    let Some(sig) = sig else {
        return BTreeMap::new();
    };
    let named: BTreeSet<u8> = outputs
        .iter()
        .filter(|o| o.usage == 6)
        .map(|o| o.row)
        .collect();
    let mut free: BTreeSet<u8> = sig
        .elements
        .iter()
        .filter(|e| e.system_value == 0)
        .filter_map(|e| u8::try_from(e.register).ok())
        .filter(|r| !named.contains(r))
        .collect();
    let packed: BTreeSet<u8> = outputs
        .iter()
        .filter(|o| o.usage == 6 && o.flags & 2 != 0)
        .map(|o| o.row)
        .collect();
    let mut uppers = BTreeMap::new();
    for row in packed {
        if let Some(&upper) = free.range(row + 1..).next() {
            free.remove(&upper);
            uppers.insert(row, upper);
        }
    }
    uppers
}

/// Links a vertex or mesh program and a PS by semantic name and index: the location of a matched pair is the PS
/// input's attribute number, which both sides use. A VS output nothing reads gets none; a PS
/// input no VS output feeds reads its default.
pub fn link(vs: &ParsedShader, ps: &ParsedShader) -> Link {
    let outputs = match vs.record().map(|r| &r.data) {
        Some(StageData::Vertex(v)) => &v.outputs,
        Some(StageData::Mesh(m)) => &m.outputs,
        _ => return Link::default(),
    };
    let Some(StageData::Pixel(p)) = ps.record().map(|r| &r.data) else {
        return Link::default();
    };
    let outs = vs_params(outputs, vs.output_signature.as_ref());
    let uppers = packed_uppers(outputs, vs.output_signature.as_ref());
    let mut packed: Option<BTreeSet<u8>> = None;
    let is_mesh = matches!(vs.record().map(|r| &r.data), Some(StageData::Mesh(_)));
    let mut l = Link::default();
    for (attr, sem) in ps_semantics(&p.inputs, ps.input_signature.as_ref()) {
        let hit = sem.as_ref().and_then(|s| {
            outs.iter()
                .find(|(_, o)| o.as_ref() == Some(s))
                .map(|(n, _)| *n)
        });
        if let Some(n) = hit {
            l.params.insert(n, u32::from(attr));
        }
        l.attrs.insert(attr, hit.map(|_| u32::from(attr)));
    }
    let mut next = p
        .inputs
        .iter()
        .map(|i| u32::from(i.attr) + 1)
        .max()
        .unwrap_or(0);
    for i in &p.inputs {
        if i.flags & 0x18 == 0 {
            continue;
        }
        let refuse = |l: &mut Link, why: &str| l.refusal = Some(why.into());
        if i.flags & 8 == 0 {
            refuse(&mut l, "a packed pixel input without the fp16 flag");
            continue;
        }
        let Some(loc) = l.attrs[&i.attr] else {
            // An unused declaration needs no producer. The interpolation read checks
            // for the missing link, so a used fp16 input still cannot read an f32 default.
            continue;
        };
        let matches: Vec<_> = outputs
            .iter()
            .filter(|o| l.params.get(&o.param) == Some(&loc))
            .collect();
        if matches.len() != 1 || p.inputs.iter().filter(|j| j.attr == i.attr).count() != 1 {
            refuse(&mut l, "an ambiguous half-precision export link");
            continue;
        }
        let o = matches[0];
        let lower_in = half_element(ps.input_signature.as_ref(), i.row);
        let lower_out = half_element(vs.output_signature.as_ref(), o.row);
        // The export link is the unique record-level match above. Strict half rows
        // corroborate it when both signatures name one; when a side has no unambiguous
        // half row (a shared signature row, a missing signature), the vertex code must
        // prove the export packed fp16 (`exp ... compr`), or the pixel input could read
        // 32-bit floats as halves.
        let corroborated = match (lower_in, lower_out) {
            (Some(a), Some(b)) => semantic(a) == semantic(b) && b.mask & a.mask == a.mask,
            // A mesh program writes its outputs through the mesh interface, not `exp`
            // instructions, so no `compr` export can prove them packed: the unique record-level
            // match above, whose output record itself says packed (flag 2), is all it has.
            _ if is_mesh && o.usage == 6 && o.flags & 2 != 0 => true,
            _ => packed
                .get_or_insert_with(|| {
                    vs.record()
                        .and_then(|r| packed_export_params(vs, r))
                        .unwrap_or_default()
                })
                .contains(&o.param),
        };
        let in_sem = element(ps.input_signature.as_ref(), i.row, i.mask).map(semantic);
        if i.usage != 6
            || i.flags & !0x1b != 0
            || !corroborated
            || outs.iter().filter(|(_, sem)| *sem == in_sem).count() != 1
        {
            refuse(
                &mut l,
                "an ambiguous half-precision signature or input mode",
            );
            continue;
        }
        // Only paired inputs name an upper semantic to check. Both physical halves of
        // the producer's raw dwords are available whenever the packed bit is set.
        let paired = i.flags & 0x10 != 0 && i.row2 != i.row;
        if paired {
            let upper_in = half_element(ps.input_signature.as_ref(), i.row2);
            let upper_out = uppers
                .get(&o.row)
                .and_then(|&r| half_element(vs.output_signature.as_ref(), r));
            let agrees = |input: Option<&SigElement>, output: Option<&SigElement>| {
                matches!((input, output), (Some(a), Some(b))
                    if semantic(a) == semantic(b) && b.mask & a.mask == a.mask)
            };
            if !agrees(upper_in, upper_out) || upper_in.map(semantic) == lower_in.map(semantic) {
                refuse(
                    &mut l,
                    "a packed pixel input with mismatched upper-half semantics",
                );
                continue;
            }
        }
        let half = if i.flags & 1 != 0 {
            HalfInput::Flat
        } else {
            let high = (i.flags & 0x10 != 0).then(|| {
                let loc = next;
                next += 1;
                loc
            });
            HalfInput::Interpolated { high }
        };
        l.halves.insert(loc, half);
    }
    if is_mesh {
        l.packs = pack_channels(&l, &p.inputs);
    }
    if let Err(e) = l.check_locations(32) {
        l.refusal = Some(e.to_string());
    }
    l
}

/// The channels each plain linked location needs (those some pixel input of its attribute
/// reads), packed one after another into the locations of the narrowed ones: every channel
/// becomes a scalar at its own `(location, component)`. Four-channel locations stay as they are.
pub fn pack_channels(l: &Link, inputs: &[PsInput]) -> BTreeMap<u32, Packed> {
    let mut masks = BTreeMap::new();
    for (&attr, loc) in &l.attrs {
        let Some(loc) = *loc else { continue };
        if l.halves.contains_key(&loc) {
            continue;
        }
        let mask = inputs
            .iter()
            .filter(|i| i.attr == attr)
            .fold(0u8, |m, i| m | i.mask)
            & 0xf;
        if mask != 0xf {
            *masks.entry(loc).or_insert(0u8) |= mask;
        }
    }
    // the slots are the narrowed locations' own numbers: at most four channels each, so the
    // slots needed are no more numerous than the locations
    let slots: Vec<u32> = masks.keys().copied().collect();
    let mut next = 0usize;
    let mut packs = BTreeMap::new();
    for (&loc, &mask) in &masks {
        let mut packed: Packed = [None; 4];
        for (c, p) in packed.iter_mut().enumerate() {
            if mask >> c & 1 != 0 {
                *p = Some((slots[next / 4], (next % 4) as u8));
                next += 1;
            }
        }
        packs.insert(loc, packed);
    }
    packs
}

/// `exp param n` → location: the link's, or the parameter's own number without one.
fn param_locations(outputs: &[VsOutput], link: Option<&Link>) -> BTreeMap<u8, u32> {
    match link {
        Some(l) => l.params.clone(),
        None => outputs
            .iter()
            .filter(|o| o.usage == 6)
            .map(|o| (o.param, u32::from(o.param)))
            .collect(),
    }
}

fn vs_io(p: &ParsedShader, rec: &Record, link: Option<&Link>) -> Option<VsIo> {
    let StageData::Vertex(d) = &rec.data else {
        return None;
    };
    let attrs = d
        .inputs
        .iter()
        .enumerate()
        .map(|(n, i): (usize, &VsInput)| {
            let e = element(p.input_signature.as_ref(), i.row, i.mask);
            VsAttr {
                location: n as u32,
                first_vgpr: u16::from(i.first_vgpr),
                mask: i.mask,
                class: sig_class(e),
                semantic: e.map(semantic),
            }
        })
        .collect();
    let params = param_locations(&d.outputs, link);
    Some(VsIo {
        user: ir::user_range(rec),
        tables: table_sgprs(rec),
        whole_heap: whole_heap(rec),
        attrs,
        params,
        halves: link.map(|l| l.halves.clone()).unwrap_or_default(),
        clip: d.outputs.iter().any(|o| o.usage == 7),
    })
}

fn ps_io(rec: &Record, targets: &[u32], link: Option<&Link>) -> Option<PsIo> {
    let StageData::Pixel(d) = &rec.data else {
        return None;
    };
    let mut vgprs = BTreeMap::new();
    let mut next = 0u16;
    for (bit, n) in PS_INPUT_DWORDS.iter().enumerate() {
        if d.spi_ps_input_addr >> bit & 1 == 0 {
            continue;
        }
        for k in 0..*n {
            let v = match bit {
                0..=2 | 4..=6 if k < 2 => PsVgpr::Bary {
                    linear: bit >= 4,
                    centroid: bit % 4 == 2,
                    sample: bit % 4 == 0,
                    pair: k as u8,
                },
                3 => PsVgpr::Other("the pull model"),
                0..=6 => PsVgpr::Other("barycentric"),
                7 => PsVgpr::Other("line stipple"),
                8..=11 => PsVgpr::Pos((bit - 8) as u8),
                12 => PsVgpr::FrontFace,
                13 => PsVgpr::Ancillary,
                14 => PsVgpr::Coverage,
                _ => PsVgpr::Other("fixed position"),
            };
            vgprs.insert(next + k, v);
        }
        next += n;
    }
    let mut attrs: BTreeMap<u8, PsAttr> = d
        .inputs
        .iter()
        .map(|i| {
            let location = match link {
                Some(l) => l.attrs.get(&i.attr).copied().flatten(),
                None => Some(u32::from(i.attr)),
            };
            (
                i.attr,
                PsAttr {
                    location,
                    usage: i.usage,
                    mask: i.mask,
                    default: i.default,
                    flat: i.flags & 1 != 0,
                    linear: i.flags & 2 != 0,
                    fp16: i.flags & 8 != 0,
                    pack2: i.flags & 0x10 != 0,
                    half: location.and_then(|loc| link?.halves.get(&loc).copied()),
                },
            )
        })
        .collect();
    if link.is_none() {
        // Standalone translation has no producer to agree with, so the half transport comes
        // from the input's own flags, exactly as an agreeing export link would declare it:
        // flat reads the raw bits, otherwise the halves are unpacked before interpolation,
        // with a second location for the packed upper halves.
        let mut next = attrs
            .values()
            .filter_map(|a| a.location)
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        for i in &d.inputs {
            if i.flags & 8 == 0 {
                continue;
            }
            let Some(a) = attrs.get_mut(&i.attr) else {
                continue;
            };
            a.half = Some(if i.flags & 1 != 0 {
                HalfInput::Flat
            } else {
                let high = (i.flags & 0x10 != 0).then(|| {
                    let loc = next;
                    next += 1;
                    loc
                });
                HalfInput::Interpolated { high }
            });
        }
    }
    Some(PsIo {
        user: ir::user_range(rec),
        tables: table_sgprs(rec),
        whole_heap: whole_heap(rec),
        vgprs,
        attrs,
        packs: link.map(|l| l.packs.clone()).unwrap_or_default(),
        targets: targets.iter().map(|&f| dxgi_class(f)).collect(),
        a8: targets.iter().map(|&f| a8_target(f)).collect(),
        hdr: targets
            .iter()
            .map(|&f| hdr_max(f).map(f32::to_bits))
            .collect(),
        dual_source: false,
    })
}

fn cs_io(rec: &Record) -> Option<CsIo> {
    let StageData::Compute(d) = &rec.data else {
        return None;
    };
    let group_ids = (0..3u8)
        .filter(|&a| d.rsrc2 >> (7 + a) & 1 != 0)
        .zip(d.system_sgprs())
        .map(|(a, s)| (s, a))
        .collect();
    Some(CsIo {
        user: 0..d.user_sgprs(),
        tables: table_sgprs(rec),
        whole_heap: whole_heap(rec),
        group: d.group,
        group_ids,
        thread_ids: d.thread_id_vgprs(),
        used: used_rows(rec, 0),
        lds_bytes: rec.lds_bytes,
        constants: rec
            .layout
            .iter()
            .filter(|l| l.root_type == 0)
            .flat_map(|l| {
                let first = u16::from(l.first_user_dword);
                (0..l.user_sgprs.min(64) as u16).map(move |k| first + k)
            })
            .collect(),
        spill: rec.layout.iter().any(|l| l.first_user_dword >= 16)
            && !rec
                .layout
                .iter()
                .any(|l| l.first_user_dword < 2 && l.user_sgprs > 0),
    })
}

/// The used table rows (SRV, UAV); `first` is the SGPR of user dword 0 where the layout
/// counts from it.
fn used_rows(rec: &Record, first: u16) -> Vec<CsUsed> {
    rec.used
        .iter()
        .filter(|u| u.root_type == 3 && matches!(u.kind, 0 | 3))
        .map(|u| CsUsed {
            sgpr: first + u16::from(u.first_user_dword),
            offset: u.table_offset.wrapping_mul(4),
            kind: u.kind,
            dwords: u.descriptor_dwords,
        })
        .collect()
}

/// The declared vertex maximum, lowered to the most the program can allocate when every write
/// to `m0` in its code is a constant (`s_mov_b32 m0, imm`; the allocation request reads the
/// vertex count from `m0` bits 0..12). A smaller `OutputVertices` shrinks the output memory
/// the driver reserves per group. Any other write to `m0`, an undecodable instruction or a bound
/// of zero keeps the declared maximum.
fn bounded_vertices(p: &ParsedShader, rec: &Record, declared: u32) -> u32 {
    const M0: u16 = 124;
    let code = p.native.code(rec);
    let (mut at, mut most) = (gfx10::ENTRY, 0u32);
    while at < code.len() {
        let Ok(i) = gfx10::decode_wave(code, at, rec.wave32()) else {
            return declared;
        };
        at += i.len.max(4);
        if !matches!(
            i.operands.first(),
            Some(gfx10::Operand::Reg { code: M0, .. })
        ) {
            continue;
        }
        let value = match (i.name(), i.operands.get(1)) {
            ("s_mov_b32", Some(gfx10::Operand::Literal(v))) => *v,
            (
                "s_mov_b32",
                Some(gfx10::Operand::Reg {
                    code: c @ 128..=192,
                    ..
                }),
            ) => u32::from(*c - 128),
            _ => return declared,
        };
        most = most.max(value & 0xfff);
    }
    if most == 0 {
        declared
    } else {
        declared.min(most)
    }
}

fn mesh_io(p: &ParsedShader, rec: &Record, link: Option<&Link>) -> Option<MeshIo> {
    let StageData::Mesh(d) = &rec.data else {
        return None;
    };
    Some(MeshIo {
        user: MESH_USER_SGPR..MESH_USER_SGPR + u16::from(d.user_sgprs),
        tables: table_sgprs(rec)
            .into_iter()
            .map(|n| MESH_USER_SGPR + n)
            .collect(),
        whole_heap: whole_heap(rec),
        group_lanes: u32::from(d.group_lanes),
        max_vertices: bounded_vertices(p, rec, u32::from(d.max_vertices)),
        max_primitives: u32::from(d.max_primitives),
        topology: d.topology,
        params: param_locations(&d.outputs, link),
        halves: link.map(|l| l.halves.clone()).unwrap_or_default(),
        packs: link.map(|l| l.packs.clone()).unwrap_or_default(),
        clip: d.outputs.iter().any(|o| o.usage == 7),
        clip_outputs: d.outputs.iter().filter(|o| o.usage == 7).count() as u32,
        per_primitive: d.outputs.iter().any(|o| o.param & 0x80 != 0),
        used: used_rows(rec, MESH_USER_SGPR),
        lds_bytes: rec.lds_bytes,
    })
}

/// The stage's I/O, or `None` for a stage other than vertex, pixel, compute and mesh. `link` is the
/// pair's linking; without it a stage numbers its own parameters (VS `param n`, PS `attr n`).
pub fn stage_io(p: &ParsedShader, targets: &[u32], link: Option<&Link>) -> Option<StageIo> {
    let rec = p.record()?;
    match &rec.data {
        StageData::Vertex(_) => vs_io(p, rec, link).map(StageIo::Vertex),
        StageData::Pixel(_) => ps_io(rec, targets, link).map(StageIo::Pixel),
        StageData::Compute(_) => cs_io(rec).map(StageIo::Compute),
        StageData::Mesh(_) => mesh_io(p, rec, link).map(StageIo::Mesh),
    }
}

/// Index of the 32_ABGR variant of an export patch (`native::PATCH_VARIANT_NAMES`).
const PATCH_32_ABGR: usize = 9;

/// The program's code, with the pixel shader's export patches in their raw 32-bit form: every
/// target is exported as four 32-bit channels and Vulkan converts to the target's format.
pub fn stage_code(p: &ParsedShader, rec: &Record) -> Vec<u8> {
    let mut code = p.native.code(rec).to_vec();
    if let StageData::Pixel(d) = &rec.data {
        for patch in &d.patches {
            let Some(v) = patch.variants.get(PATCH_32_ABGR) else {
                continue;
            };
            let at = 4 * patch.code_dword as usize;
            for (k, w) in v.iter().take(d.patch_dwords as usize).enumerate() {
                if let Some(dst) = code.get_mut(at + 4 * k..at + 4 * k + 4) {
                    dst.copy_from_slice(&w.to_le_bytes());
                }
            }
        }
    }
    if let Some(spec) = std::env::var_os("NATIV64_CODE_POKE") {
        poke_code(&mut code, &spec.to_string_lossy());
    }
    code
}

/// Debug probe (`NATIV64_CODE_POKE=<byte offset>:<old word>=<new word>,...`, hex): replaces code
/// words before translation, only in a program whose words at every listed offset all equal the
/// old ones (so other shaders stay intact). Run with `NATIV64_TRANSLATE_CACHE=0`.
fn poke_code(code: &mut [u8], spec: &str) {
    let parse = |s: &str| u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    let mut pokes = Vec::new();
    for item in spec.split(',').filter(|s| !s.trim().is_empty()) {
        let Some((at, words)) = item.split_once(':') else {
            return;
        };
        let Some((old, new)) = words.split_once('=') else {
            return;
        };
        let (Some(at), Some(old), Some(new)) = (parse(at), parse(old), parse(new)) else {
            return;
        };
        pokes.push((at as usize, old, new));
    }
    let word = |code: &[u8], at: usize| {
        code.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    };
    if pokes.is_empty()
        || !pokes
            .iter()
            .all(|&(at, old, _)| word(code, at) == Some(old))
    {
        return;
    }
    for &(at, _, new) in &pokes {
        code[at..at + 4].copy_from_slice(&new.to_le_bytes());
    }
    eprintln!("nativ64: NATIV64_CODE_POKE applied {} words", pokes.len());
}

/// Why a stage does not translate.
#[derive(Debug)]
pub enum StageError {
    /// Not a program with a stage record.
    NotAStage,
    Ir(IrError),
    Structure(StructError),
    Spirv(SpirvError),
}

impl fmt::Display for StageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAStage => f.write_str("not a program with a stage record"),
            Self::Ir(e) => write!(f, "IR error: {e}"),
            Self::Structure(e) => write!(f, "structuring: {e}"),
            Self::Spirv(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for StageError {}

/// The entry states of a compute program the translation does not provide, by name: the
/// thread-group info SGPR (RSRC2 bit 10) and the scratch offset (bit 0).
pub fn refuse_entry(rec: &Record) -> Result<(), SpirvError> {
    let StageData::Compute(d) = &rec.data else {
        return Ok(());
    };
    let what = if d.rsrc2 >> 10 & 1 != 0 {
        "a compute entry with the thread-group info SGPR"
    } else if d.rsrc2 & 1 != 0 {
        "a compute entry with a scratch offset"
    } else {
        return Ok(());
    };
    Err(SpirvError::Unsupported(spirv::Unsupported {
        chunk: 10,
        op: what.to_string(),
    }))
}

/// The stage's waves are whatever invocations the host groups: no program can rely on which
/// vertices or pixels share one, nor on every lane being launched.
pub fn host_composes_waves(rec: &Record) -> bool {
    matches!(rec.data, StageData::Vertex(_) | StageData::Pixel(_))
}

/// Refuses wave-dependent operations unless the host subgroup can stand for a console wave:
/// it is as wide, or a wave64 program runs on 32 and either the waves are `host_composed`, each
/// subgroup being a console wave whose lanes 32..63 were not launched, or (compute and mesh)
/// every such operation can be exchanged between the halves; the result is then the offsets to
/// exchange (`Structured::exchange`), empty otherwise. Else a narrower subgroup misses lanes;
/// a wider one mixes independent console waves. Stage entry points use `refuse_stage_wave`.
/// Numeric mask data and non-quad DS addressing additionally require a converged
/// workgroup exchange in compute/mesh, including when subgroup and wave widths match.
pub fn refuse_wave(
    func: &ir::Func,
    st: &structure::Structured,
    subgroup_size: u32,
    host_composed: bool,
) -> Result<HashSet<usize>, SpirvError> {
    if subgroup_size < 16
        && st.masks.lanes.values().any(|u| {
            matches!(
                u,
                structure::LaneUse::RowShift { .. }
                    | structure::LaneUse::RowShl { .. }
                    | structure::LaneUse::RowMirror
            )
        })
    {
        return Err(SpirvError::Unsupported(spirv::Unsupported {
            chunk: 7,
            op: format!(
                "a DPP row shift needs subgroups of at least 16 lanes, got {subgroup_size}"
            ),
        }));
    }
    if subgroup_size < 32
        && st
            .masks
            .lanes
            .values()
            .any(|u| matches!(u, structure::LaneUse::Swizzle { .. }))
    {
        return Err(SpirvError::Unsupported(spirv::Unsupported {
            chunk: 7,
            op: format!("ds_swizzle_b32 across quads needs subgroups of at least 32 lanes, got {subgroup_size}"),
        }));
    }
    if st.masks.needs_console_wave()
        && (host_composed || subgroup_size != if func.wave32 { 32 } else { 64 })
    {
        return Err(SpirvError::Unsupported(spirv::Unsupported {
            chunk: 7,
            op: format!(
                "a wave{} program with a rank in a mask requires full compute subgroups of {0}",
                if func.wave32 { 32 } else { 64 }
            ),
        }));
    }
    let console = if host_composed {
        HashSet::default()
    } else {
        structure::console_exchanges(func, st).map_err(|d| {
            SpirvError::Unsupported(spirv::Unsupported {
                chunk: 7,
                op: format!("{} at +{:#x}", d.what, d.at),
            })
        })?
    };
    let wave = if func.wave32 { 32 } else { 64 };
    let halves = wave == 64 && subgroup_size == 32;
    if subgroup_size == wave || (host_composed && halves) {
        return Ok(console);
    }
    let d = if halves {
        match structure::wave_exchanges(func, st) {
            Ok(mut at) => {
                at.extend(console);
                return Ok(at);
            }
            Err(d) => d,
        }
    } else {
        match structure::wave_dependence(func, st) {
            Some(_) if waves_by_half(func, st, subgroup_size, host_composed) => return Ok(console),
            Some(d) => d,
            None => return Ok(console),
        }
    };
    Err(SpirvError::Unsupported(spirv::Unsupported {
        chunk: 7,
        op: format!(
            "a wave{wave} program with {} (at +{:#x}) on subgroups of {subgroup_size}",
            d.what, d.at
        ),
    }))
}

/// Host-composed graphics waves occupy whole 32-lane parts of a wider subgroup.
/// Votes, mask words and first-lane reads must all select this invocation's part;
/// reductions and console-indexed operations retain their existing restrictions.
fn waves_by_half(
    func: &ir::Func,
    st: &structure::Structured,
    subgroup_size: u32,
    host_composed: bool,
) -> bool {
    host_composed
        && func.wave32
        && matches!(subgroup_size, 64 | 128)
        && structure::wave_by_halves(func, st)
}

/// Applies `refuse_wave` with the stage's launch topology. Vertex and pixel stages keep the
/// host-composed partial-wave model; compute and mesh need exchanges between their halves.
pub fn refuse_stage_wave(
    func: &ir::Func,
    st: &structure::Structured,
    subgroup_size: u32,
    rec: &Record,
) -> Result<HashSet<usize>, SpirvError> {
    // A proved whole-wave section can still read lanes the launch omitted. A
    // workgroup exchange must not invent their register values or identities.
    let partial = match &rec.data {
        StageData::Compute(c) => c.group.iter().product::<u32>() % 64 != 0,
        StageData::Mesh(m) => u32::from(m.group_lanes) % 64 != 0,
        _ => false,
    };
    // lockstep: one wave per group, so that the group's barriers sit in uniform flow
    if st.masks.lockstep
        && !matches!(&rec.data, StageData::Compute(c) if c.group.iter().product::<u32>() == 32)
    {
        return Err(SpirvError::Unsupported(spirv::Unsupported {
            chunk: 7,
            op: "wave-wide control flow needs a compute group of one wave".to_string(),
        }));
    }
    if st.masks.needs_console_wave()
        && !matches!(&rec.data, StageData::Compute(c) if c.group.iter().product::<u32>() % if func.wave32 { 32 } else { 64 } == 0)
    {
        // The stage declares its local size as (X*Y*Z, 1, 1) and rebuilds the logical thread
        // ids from the console index, so only the whole group must fill the console waves.
        return Err(SpirvError::Unsupported(spirv::Unsupported {
            chunk: 7,
            op: format!(
                "a rank needs full compute subgroups with a group size divisible by the wave (group {:?})",
                match &rec.data {
                    StageData::Compute(c) => Some(c.group),
                    _ => None,
                }
            ),
        }));
    }
    let exchange = refuse_wave(func, st, subgroup_size, host_composes_waves(rec))?;
    if partial {
        if let Some(at) = exchange
            .iter()
            .filter(|at| {
                matches!(
                    st.masks.lanes.get(at),
                    Some(structure::LaneUse::WaveOut { .. })
                )
            })
            .min()
        {
            return Err(SpirvError::Unsupported(spirv::Unsupported {
                chunk: 7,
                op: format!("a reduction or scan in a partial console wave at +{at:#x}"),
            }));
        }
    }
    Ok(exchange)
}

/// Prepare a wave stage, retaining the existing cheap path first. A wave64 program then
/// falls back to workgroup cooperation on 32- or 64-lane subgroups: it exchanges every
/// console-indexed value through workgroup memory by local invocation index, so it needs
/// neither half-wave subgroups nor a known invocation-to-subgroup mapping.
/// A multi-wave fallback is read-only and has no LDS communication:
/// no console wave can wait for, or observe a write by, another console wave.
/// Single-wave workgroups need no such scheduling restriction.
pub fn prepare_stage_wave(
    func: &ir::Func,
    st: &mut structure::Structured,
    subgroup_size: u32,
    rec: &Record,
    paired: bool,
) -> Result<(), SpirvError> {
    // `s_wqm` is emitted as a lane-wise copy. Even the entry EXEC can gain lanes
    // on the console when the compute launch ends in a partial quad. Check before
    // either wave path: the cooperative fallback cannot create unlaunched lanes.
    if matches!(&rec.data, StageData::Compute(c) if c.group.iter().product::<u32>() % 4 != 0) {
        if let Some(i) = func
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.instr.name().starts_with("s_wqm"))
        {
            return Err(SpirvError::Unsupported(spirv::Unsupported {
                chunk: 7,
                op: format!(
                    "{} at +{:#x} requires whole quads: compute workgroup size must be divisible by four",
                    i.instr.name(), i.instr.at
                ),
            }));
        }
    }
    st.ordered_reductions.clear();
    // `uniform_sgprs` first: `workgroup_flow` proves barriers from it.
    if let (Some(io), StageData::Compute(_)) = (cs_io(rec), &rec.data) {
        st.uniform_sgprs = io
            .user
            .clone()
            .chain(io.group_ids.iter().map(|&(s, _)| s))
            .collect();
        st.thread_ids = (0..io.thread_ids.min(3))
            .map(|a| (a, io.group[a as usize].saturating_sub(1)))
            .collect();
        st.group = io.group;
        structure::promote_uniform_first_lanes(func, st);
    }
    let group_lanes = match &rec.data {
        StageData::Compute(c) => Some(c.group.iter().product()),
        StageData::Mesh(m) => Some(u32::from(m.group_lanes)),
        _ => None,
    };
    // a float reduction on a narrower host subgroup, and a half one on any (the host has no
    // exact half reduction), keep the console's tree
    let narrow = !func.wave32 && subgroup_size == 32 && group_lanes.is_some_and(|n| n % 64 == 0);
    for i in func.blocks.iter().flat_map(|b| &b.insts) {
        if let Some(structure::LaneUse::WaveOut {
            op:
                op @ (structure::WaveOp::FAdd
                | structure::WaveOp::FAdd16
                | structure::WaveOp::FMin
                | structure::WaveOp::FMax),
            scan: structure::Scan::Reduce,
            leaf,
        }) = st.masks.lanes.get(&i.instr.at)
        {
            if narrow || *op == structure::WaveOp::FAdd16 {
                if let Some(tree) = structure::ordered_reduction(func, i, *op, *leaf) {
                    st.ordered_reductions.insert(i.instr.at, tree);
                }
            }
        }
    }
    if group_lanes.is_some() {
        let compute = matches!(rec.data, StageData::Compute(_));
        structure::subgroup_branches(
            func,
            st,
            &structure::WideLaunch {
                wave: if func.wave32 { 32 } else { 64 },
                subgroup: subgroup_size,
                group_lanes,
                compute,
                derivatives: compute
                    && func
                        .blocks
                        .iter()
                        .flat_map(|b| &b.insts)
                        .any(|i| structure::implicit_derivatives(i.instr.name())),
            },
        );
    }
    let original = match refuse_stage_wave(func, st, subgroup_size, rec) {
        Ok(exchange) => {
            st.exchange = exchange;
            if waves_by_half(func, st, subgroup_size, host_composes_waves(rec))
                && structure::wave_dependence(func, st).is_some()
            {
                st.vote_width = 32;
            }
            st.split_wave = !func.wave32
                && matches!(rec.data, StageData::Compute(_))
                && group_lanes.is_some_and(|n| n > subgroup_size && n <= 64);
            return Ok(());
        }
        Err(e) => e,
    };
    if func.wave32 || !matches!(subgroup_size, 32 | 64) {
        return Err(original);
    }
    let lanes = match &rec.data {
        StageData::Compute(c) => c.group.iter().product(),
        StageData::Mesh(m) => u32::from(m.group_lanes),
        _ => return Err(original),
    };
    let unsafe_schedule = func.blocks.iter().flat_map(|b| &b.insts).find(|i| {
        if lanes <= 64 {
            return false;
        }
        let n = i.instr.name();
        n.contains("store")
            || n.contains("atomic")
            || (i.instr.enc == gfx10::Enc::Ds && n != "ds_swizzle_b32")
    });
    // Floating point reductions do not have a proved reassociation here.
    let float_reduce = func.blocks.iter().flat_map(|b| &b.insts).find(|i| {
        !st.ordered_reductions.contains_key(&i.instr.at)
            && matches!(
                st.masks.lanes.get(&i.instr.at),
                Some(structure::LaneUse::WaveOut {
                    op: structure::WaveOp::FAdd
                        | structure::WaveOp::FAdd16
                        | structure::WaveOp::FMin
                        | structure::WaveOp::FMax,
                    ..
                })
            )
    });
    // Reading a lane that was never launched has no value we can reproduce.
    let absent = func.blocks.iter().flat_map(|b| &b.insts).find(|i| {
        if lanes % 64 == 0 {
            return false;
        }
        match st.masks.lanes.get(&i.instr.at) {
            Some(structure::LaneUse::ReadLane { lane }) => u32::from(*lane) >= lanes % 64,
            Some(
                structure::LaneUse::ReadHostLane
                | structure::LaneUse::ReadLaneDyn
                | structure::LaneUse::WaveOut { .. },
            ) => true,
            Some(structure::LaneUse::Quad { .. }) => lanes % 4 != 0,
            Some(structure::LaneUse::Copy) if i.instr.name() == "v_readlane_b32" => {
                !matches!(i.srcs.get(1).and_then(|s| s.first()), Some(ir::Src::Const(c)) if c & 63 < lanes % 64)
            }
            _ => false,
        }
    });
    let refusal = if let Some(i) = absent {
        Some((
            i.instr.at,
            "a lane read or reduction may require unlaunched console lanes",
        ))
    } else if let Some(i) = float_reduce {
        Some((
            i.instr.at,
            "floating point reduction reassociation is not proved",
        ))
    } else if let Some(i) = unsafe_schedule {
        Some((
            i.instr.at,
            "serializing multiple console waves may reorder memory communication",
        ))
    } else {
        structure::cooperative_mask_refusal(func, st).map(|d| (d.at, d.what))
    };
    if let Some((at, reason)) = refusal {
        let mut refused = match original {
            SpirvError::Unsupported(mut u) => {
                u.op.push_str(&format!(
                    "; cooperative fallback refused: {reason} (at +{at:#x})"
                ));
                SpirvError::Unsupported(u)
            }
            e => e,
        };
        // only where every other path refused: a program translated today keeps its path
        if paired {
            match prepare_paired(func, st, subgroup_size, rec) {
                Ok(()) => return Ok(()),
                Err((at, why)) => {
                    if let SpirvError::Unsupported(u) = &mut refused {
                        u.op.push_str(&format!("; paired form refused: {why} (at +{at:#x})"));
                    }
                }
            }
        }
        return Err(refused);
    }
    structure::cooperate_waves(func, st);
    // All console-indexed operations use workgroup memory in this mode.
    st.exchange.extend(st.masks.lanes.keys().copied());
    st.exchange.extend(
        func.blocks
            .iter()
            .filter(|b| matches!(b.term, ir::Term::Branch { .. }))
            .map(|b| b.at),
    );
    Ok(())
}

/// Whether the pipeline's retry on subgroups of 64 takes a program that 32-lane ones refuse
/// for its rank in a mask: it must keep that path rather than come out paired.
fn native_wave64_takes(
    func: &ir::Func,
    st: &structure::Structured,
    subgroup_size: u32,
    rec: &Record,
) -> bool {
    let on = |size| prepare_stage_wave(func, &mut st.clone(), size, rec, false);
    subgroup_size == 32
        && matches!(on(32), Err(e) if e.to_string().contains("a wave64 program with a rank in a mask"))
        && on(64).is_ok()
}

/// Puts a wave64 compute program in the paired form (`structure::pair_waves`) on a host of
/// 32-lane subgroups, or says why not (the offset of the instruction, 0 for the launch).
/// It runs masks, lane reads, shuffles within a half and integer wave reductions; float
/// reductions are refused.
pub(crate) fn prepare_paired(
    func: &ir::Func,
    st: &mut structure::Structured,
    subgroup_size: u32,
    rec: &Record,
) -> Result<(), (usize, String)> {
    use structure::{LaneUse, Scan, WaveOp};
    let at_launch = |why: &str| Err((0, why.to_string()));
    let StageData::Compute(c) = &rec.data else {
        return at_launch("only compute programs");
    };
    if func.wave32 {
        return at_launch("only wave64 programs");
    }
    if subgroup_size != 32 {
        return at_launch("it needs host subgroups of 32");
    }
    if c.group.iter().product::<u32>() % 64 != 0 {
        return at_launch("the last console wave of the group is partial");
    }
    let mut paired = st.clone();
    structure::pair_waves(func, &mut paired);
    for i in func.blocks.iter().flat_map(|b| &b.insts) {
        let name = i.instr.name();
        let lane = paired.masks.lanes.get(&i.instr.at);
        let why = match lane {
            Some(LaneUse::WaveOut {
                op: WaveOp::FAdd | WaveOp::FAdd16 | WaveOp::FMin | WaveOp::FMax,
                ..
            }) => "a float reduction over the wave",
            // both halves run the instruction, and a scalar can only hold one of them
            Some(LaneUse::WaveOut { scan, .. })
                if *scan != Scan::Reduce
                    && i.dsts.iter().any(|(r, _)| !matches!(r, ir::Reg::V(_))) =>
            {
                "a scalar read of a prefix scan"
            }
            Some(LaneUse::EarlyCount) => "a lane count taken before its instruction",
            // a single mask word has no other half to take the second ballot from
            Some(LaneUse::FirstSet | LaneUse::MaskFirst) if i.srcs[0].len() != 2 => {
                "the first lane of one mask word"
            }
            _ if name.starts_with("scratch_") => "scratch memory",
            _ if i.instr.mem.gds
                || name.starts_with("ds_append")
                || name.starts_with("ds_consume") =>
            {
                "a lane-ordered or global data share operation"
            }
            _ if structure::implicit_derivatives(name) => "implicit derivatives",
            _ if (i.instr.dpp.is_some() || name.starts_with("v_permlane"))
                && !matches!(
                    lane,
                    Some(
                        LaneUse::Quad { .. }
                            | LaneUse::RowShift { .. }
                            | LaneUse::WaveSkip
                            | LaneUse::WaveOut { .. }
                    )
                ) =>
            {
                "a lane permutation"
            }
            None if name == "v_readlane_b32" || name == "v_readfirstlane_b32" => {
                "a lane read without a meaning"
            }
            _ => continue,
        };
        return Err((i.instr.at, format!("{why}: {name}")));
    }
    // The mask words are the ballots of the two halves, as the cooperative mode's are. Both
    // forms are checked: pairing renames `ExecFirst` to `MaskFirst`, which needs no proof.
    if let Some(d) = structure::cooperative_mask_refusal(func, st)
        .or_else(|| structure::cooperative_mask_refusal(func, &paired))
    {
        return Err((d.at, d.what.to_string()));
    }
    // Each subgroup follows its own wave's scalar path: a barrier that waves can skip or
    // repeat differently is undefined in SPIR-V.
    let flow = structure::workgroup_flow(func, &paired);
    for (b, blk) in func.blocks.iter().enumerate() {
        if let Some(i) = blk.insts.iter().find(|i| i.instr.name() == "s_barrier") {
            if !flow[b] {
                return Err((
                    i.instr.at,
                    "a barrier outside workgroup-converged flow".into(),
                ));
            }
        }
    }
    paired.exchange.clear();
    paired.vote_width = 0;
    *st = paired;
    Ok(())
}

/// Translates one vertex, pixel, compute or mesh program to its entry point (`Vertex`,
/// `Fragment`, `GLCompute`, `MeshEXT`). `targets` are the DXGI formats of the render targets (pixel only; float where
/// missing). `subgroup_size` is the host's: see `refuse_wave`.
pub fn translate_stage(
    p: &ParsedShader,
    targets: &[u32],
    link: Option<&Link>,
    subgroup_size: u32,
) -> Result<Translated, StageError> {
    translate_stage_on(p, targets, link, subgroup_size, Host::default())
}

/// `translate_stage` for a host that may lack what the default one has (`Host`).
pub fn translate_stage_on(
    p: &ParsedShader,
    targets: &[u32],
    link: Option<&Link>,
    subgroup_size: u32,
    host: Host,
) -> Result<Translated, StageError> {
    translate_stage_blend_on(p, targets, link, subgroup_size, host, false)
}

fn translate_stage_blend_on(
    p: &ParsedShader,
    targets: &[u32],
    link: Option<&Link>,
    subgroup_size: u32,
    host: Host,
    dual_source: bool,
) -> Result<Translated, StageError> {
    if let Some(why) = link.and_then(|l| l.refusal.as_ref()) {
        return Err(StageError::Spirv(SpirvError::Unsupported(
            spirv::Unsupported {
                chunk: 8,
                op: why.clone(),
            },
        )));
    }
    if let Some(l) = link {
        l.check_locations(32).map_err(StageError::Spirv)?;
    }
    let rec = p.record().ok_or(StageError::NotAStage)?;
    let mut io = stage_io(p, targets, link).ok_or(StageError::NotAStage)?;
    if let StageIo::Pixel(ps) = &mut io {
        ps.dual_source = dual_source;
    }
    refuse_entry(rec).map_err(StageError::Spirv)?;
    let code = stage_code(p, rec);
    let regs = EntryRegs::from_stage(rec);
    let func = ir::build(&code, gfx10::ENTRY, rec.wave32(), &regs).map_err(StageError::Ir)?;
    let mut st = structure::structure(&func).map_err(StageError::Structure)?;
    let paired = host.paired_waves
        && !(host.full_waves_64 && native_wave64_takes(&func, &st, subgroup_size, rec));
    prepare_stage_wave(&func, &mut st, subgroup_size, rec, paired).map_err(StageError::Spirv)?;
    spirv::translate_io(&func, &st, &io, host).map_err(StageError::Spirv)
}

/// Translates a VS+PS (or mesh+PS) pair with the locations they share. The static samplers are one list
/// for the pair (set 1): the VS's keep their bindings, the PS's are deduplicated against them
/// and renumbered after them; both results carry the whole list.
pub fn translate_pair(
    vs: &ParsedShader,
    ps: &ParsedShader,
    targets: &[u32],
    subgroup_size: u32,
) -> Result<(Translated, Translated), StageError> {
    translate_pair_on(vs, ps, targets, subgroup_size, Host::default(), false)
}

/// `translate_pair` for a host that may lack what the default one has (`Host`).
/// `dual_source` maps the PS's MRT1 export to target 0's second blend source.
pub fn translate_pair_on(
    vs: &ParsedShader,
    ps: &ParsedShader,
    targets: &[u32],
    subgroup_size: u32,
    host: Host,
    dual_source: bool,
) -> Result<(Translated, Translated), StageError> {
    translate_pair_sized_on(
        vs,
        ps,
        targets,
        subgroup_size,
        subgroup_size,
        host,
        dual_source,
    )
}

/// `translate_pair_on` with a subgroup size of its own for the first stage (a mesh stage can
/// be asked to run on 32 where the pixel stage cannot).
pub fn translate_pair_sized_on(
    vs: &ParsedShader,
    ps: &ParsedShader,
    targets: &[u32],
    vs_size: u32,
    subgroup_size: u32,
    host: Host,
    dual_source: bool,
) -> Result<(Translated, Translated), StageError> {
    let l = link(vs, ps);
    let mut v = translate_stage_on(vs, targets, Some(&l), vs_size, host)?;
    let mut p = translate_stage_blend_on(ps, targets, Some(&l), subgroup_size, host, dual_source)?;
    let mut shared = v.samplers.clone();
    let renumber: Vec<u32> = p
        .samplers
        .iter()
        .map(|d| {
            let k = shared.iter().position(|s| s == d).unwrap_or_else(|| {
                shared.push(*d);
                shared.len() - 1
            });
            k as u32
        })
        .collect();
    if renumber.iter().enumerate().any(|(i, &k)| k as usize != i) {
        renumber_static_samplers(&mut p.words, &renumber);
    }
    v.samplers = shared.clone();
    p.samplers = shared;
    Ok((v, p))
}

/// The outputs the geometry shader of a rectangle list passes on (`spirv::rect`): the locations
/// the vertex shader writes (as linked to `ps`, or its own parameter numbers without one), flat
/// where the pixel shader reads them flat, and whether it writes clip distances. `None` for a
/// program that is not a vertex shader.
pub fn rect_interface(
    vs: &ParsedShader,
    ps: Option<&ParsedShader>,
    targets: &[u32],
) -> Option<RectInterface> {
    let link = ps.map(|ps| link(vs, ps));
    if link
        .as_ref()
        .is_some_and(|l| !l.halves.is_empty() || l.refusal.is_some())
    {
        return None;
    }
    let StageIo::Vertex(v) = stage_io(vs, &[], link.as_ref())? else {
        return None;
    };
    let flat: BTreeSet<u32> = match ps.and_then(|ps| stage_io(ps, targets, link.as_ref())) {
        Some(StageIo::Pixel(p)) => p
            .attrs
            .values()
            .filter(|a| a.flat)
            .filter_map(|a| a.location)
            .collect(),
        _ => BTreeSet::new(),
    };
    let locations: BTreeSet<u32> = v.params.values().copied().collect();
    Some(RectInterface {
        locations: locations
            .into_iter()
            .map(|l| (l, flat.contains(&l)))
            .collect(),
        clip: v.clip,
    })
}

/// Rewrites the `Binding` of every variable in descriptor set 1 (the static samplers) from `k`
/// to `map[k]`.
fn renumber_static_samplers(words: &mut [u32], map: &[u32]) {
    const OP_DECORATE: u32 = 71;
    const BINDING: u32 = 33;
    const DESCRIPTOR_SET: u32 = 34;
    let instructions = |words: &[u32]| {
        let mut at = 5;
        let mut out = Vec::new();
        while at < words.len() {
            let n = (words[at] >> 16) as usize;
            if n == 0 {
                break;
            }
            out.push((at, words[at] & 0xffff, n));
            at += n;
        }
        out
    };
    let list = instructions(words);
    let in_set1: Vec<u32> = list
        .iter()
        .filter(|&&(at, op, n)| {
            op == OP_DECORATE && n >= 4 && words[at + 2] == DESCRIPTOR_SET && words[at + 3] == 1
        })
        .map(|&(at, _, _)| words[at + 1])
        .collect();
    for (at, op, n) in list {
        if op == OP_DECORATE
            && n >= 4
            && words[at + 2] == BINDING
            && in_set1.contains(&words[at + 1])
        {
            if let Some(&k) = map.get(words[at + 3] as usize) {
                words[at + 3] = k;
            }
        }
    }
}

#[cfg(test)]
mod pack_tests {
    use super::*;

    fn input(attr: u8, mask: u8) -> PsInput {
        PsInput {
            usage: 0,
            row: 0,
            mask,
            attr,
            default: 0,
            row2: 0,
            param_slot: 0,
            flags: 0,
        }
    }

    fn link(n: u8) -> Link {
        let mut l = Link::default();
        for a in 0..n {
            l.attrs.insert(a, Some(u32::from(a)));
        }
        l
    }

    #[test]
    fn disjoint_channels_share_locations_and_full_ones_stay() {
        // 20 attributes: eight read only z, six read xy, four read all four, two read xz
        let masks: Vec<u8> = [vec![4; 8], vec![3; 6], vec![15; 4], vec![5; 2]].concat();
        let inputs: Vec<PsInput> = masks
            .iter()
            .enumerate()
            .map(|(a, &m)| input(a as u8, m))
            .collect();
        let l = link(20);
        let packs = pack_channels(&l, &inputs);
        // full vec4 locations are not packed
        assert!((14..18).all(|a| !packs.contains_key(&a)));
        // 8 + 12 + 4 = 24 channels in six locations, numbers from the narrowed ones
        let mut used = BTreeSet::new();
        let mut channels = 0;
        for (&loc, p) in &packs {
            for (c, slot) in p.iter().enumerate() {
                let want = masks[loc as usize] >> c & 1 != 0;
                assert_eq!(slot.is_some(), want, "location {loc} channel {c}");
                if let Some((at, comp)) = *slot {
                    assert!(comp < 4);
                    assert!(
                        packs.contains_key(&at),
                        "slot numbers are narrowed locations"
                    );
                    assert!(used.insert((at, comp)), "no two channels share a component");
                    channels += 1;
                }
            }
        }
        assert_eq!(channels, 24);
        assert_eq!(
            used.iter().map(|&(l, _)| l).collect::<BTreeSet<_>>().len(),
            6
        );
    }
}
