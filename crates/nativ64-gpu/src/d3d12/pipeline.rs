//! Pipeline state objects (`ID3D12PipelineState`), made by the device's four creation slots:
//! `CreateGraphicsPipelineState` (10), `CreateComputePipelineState` (11), the console's
//! `CreateComputePipelineStateX` (62, `(desc, extension count, extensions, iid, out)`) and
//! `CreatePipelineState` from a stream (86).
//!
//! Nothing is translated or compiled here (milestone G4): a pipeline keeps a copy of each stage's
//! bytecode, in description order, and what fixed-function state is cheap to read. Everything the
//! title points at is copied (shader code, input element names), since it may free it after the
//! call. The root signature is kept as a clone of its parsed model, not a reference to its
//! object: the title may release the object at once, and the model is plain data.
//!
//! The descriptions are the PC ones (graphics 0x290 bytes, compute 0x38); the stream's subobject
//! types are PC's too except that the console numbers amplification and mesh shaders 23 and 24
//! (PC 24 and 25). The extensions of the X variant (console shader settings) are ignored. A
//! stream subobject of a type we do not size is `E_INVALIDARG`, logged, so a new one shows up.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, Weak};

use crate::capture::objects::PipelineCapture;
use crate::d3d12::device::E_INVALIDARG;
use crate::d3d12::object::{guid, hand_out, with_child_methods, PAGEABLE_IIDS};
use crate::d3d12::rootobj::RootSignatureData;
use crate::d3d12::rootsig::RootSignature;
use crate::xobj::{Guid, Iface, SlotTable, XObject, HRESULT};

pub static PIPELINE_IIDS: [Guid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// Size of `D3D12_GRAPHICS_PIPELINE_STATE_DESC`.
const GRAPHICS_DESC_SIZE: usize = 0x290;
/// Bytes of `D3D12_COMPUTE_PIPELINE_STATE_DESC` we read (root signature and shader; the node
/// mask, cached blob and flags follow).
const COMPUTE_DESC_READ: usize = 24;
/// Offsets in the graphics description.
mod gfx {
    pub const STAGES: usize = 8; // five `D3D12_SHADER_BYTECODE`s
    pub const INPUT_LAYOUT: usize = 552; // elements pointer, count
    pub const TOPOLOGY: usize = 572;
    pub const NUM_TARGETS: usize = 576;
    pub const TARGET_FORMATS: usize = 580;
    pub const DEPTH_FORMAT: usize = 612;
    pub const SAMPLES: usize = 616; // count, quality
}
/// Stage names, in graphics description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];
/// Most input elements D3D12 allows.
const MAX_INPUT_ELEMENTS: usize = 32;

/// One stage's bytecode, copied once per distinct bytecode (see `intern`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stage {
    pub name: &'static str,
    pub bytes: Arc<[u8]>,
}

/// The bytecodes alive, by hash: titles make tens of thousands of pipelines out of far fewer
/// shaders (84 000 pipeline objects alive held 646 MiB of copies in the first title).
static INTERNED: Mutex<Interned> = Mutex::new(Interned {
    by_hash: None,
    prune_at: 1024,
});

struct Interned {
    by_hash: Option<HashMap<u64, Vec<Weak<[u8]>>>>,
    /// Entries past which the dead ones are dropped (twice the live ones after a pass).
    prune_at: usize,
}

/// `b` shared with a stage alive that holds the same bytes, else copied.
fn intern(b: &[u8]) -> Arc<[u8]> {
    let mut g = INTERNED.lock().unwrap_or_else(|e| e.into_inner());
    let i = &mut *g;
    let map = i.by_hash.get_or_insert_with(HashMap::new);
    let list = map.entry(crate::shader::fnv1a64(b)).or_default();
    if let Some(a) = list.iter().filter_map(Weak::upgrade).find(|a| **a == *b) {
        return a;
    }
    let a: Arc<[u8]> = b.into();
    list.retain(|w| w.strong_count() > 0);
    list.push(Arc::downgrade(&a));
    if map.len() > i.prune_at {
        map.retain(|_, l| {
            l.retain(|w| w.strong_count() > 0);
            !l.is_empty()
        });
        i.prune_at = (2 * map.len()).max(1024);
    }
    a
}

/// Distinct bytecodes the interning map tracks (live or not yet pruned).
#[cfg(test)]
fn interned_len() -> usize {
    INTERNED
        .lock()
        .unwrap()
        .by_hash
        .as_ref()
        .map_or(0, |m| m.len())
}

/// `D3D12_INPUT_ELEMENT_DESC`, its name copied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputElement {
    pub name: String,
    pub index: u32,
    pub format: u32,
    pub slot: u32,
    pub offset: u32,
    pub class: u32,
    pub step_rate: u32,
}

/// The fixed-function state read from a graphics description or stream. Blend, rasterizer and
/// depth-stencil state stay in `raw` (the description or stream bytes; its pointers are the
/// title's and must not be followed).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphicsState {
    pub target_formats: Vec<u32>,
    pub depth_format: u32,
    /// `D3D12_PRIMITIVE_TOPOLOGY_TYPE`.
    pub topology_type: u32,
    pub sample_count: u32,
    pub sample_quality: u32,
    pub input_layout: Vec<InputElement>,
    /// `raw` is a subobject stream (`CreatePipelineState`), not a graphics description.
    pub stream: bool,
    pub raw: Vec<u8>,
}

/// Console fields from `+0x08`, then the model (ours, not read by the title).
#[repr(C)]
pub struct PipelineData {
    bits: u32,
    console_refs: u32,
    /// `+0x10`: the console's inline command packet, left zero.
    packet: [u32; 8],
    /// `None`: no root signature in the description (the shader's own is used).
    /// Shared with the root signature object: a copy per pipeline held 150 MiB.
    pub root: Option<Arc<RootSignature>>,
    pub stages: Vec<Stage>,
    /// `Some` for graphics pipelines.
    pub graphics: Option<GraphicsState>,
    /// Unique among the pipelines made: a backend caches by it (an object's address can be
    /// reused after a release).
    pub serial: u64,
}
const _: () = assert!(std::mem::offset_of!(PipelineData, packet) == 8);

/// Longer than the eight methods we answer, so that a call to any other one is reported instead
/// of reading past the table.
static TABLE: SlotTable<16> =
    with_child_methods(SlotTable::new(Iface::PipelineState).with_iunknown::<PipelineData>())
        .with(11, get_blob_x as *const ());

/// A console method (slot 11, `+0x58`) the upscaler DLL calls after creating a compute
/// pipeline: two zero arguments and a blob out, whose first word it reads as a memory need in
/// KiB. We have no such blob; the DLL carries on when the call fails. Clears `*out`.
///
/// # Safety
/// `out` is NULL or writable.
unsafe extern "win64" fn get_blob_x(
    _this: *mut c_void,
    _first: u64,
    _second: u64,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
    E_NOTIMPL
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

/// The root signature a description names, if it names one of our objects.
///
/// # Safety
/// `ptr` is NULL or a live console object.
unsafe fn root_of(ptr: u64) -> Option<Arc<RootSignature>> {
    let obj = ptr as *mut c_void;
    if obj.is_null() {
        return None;
    }
    if XObject::<RootSignatureData>::prefix(obj).iface() != Iface::RootSignature {
        eprintln!("nativ64: pipeline description names {obj:p}, which is not a root signature");
        return None;
    }
    Some(XObject::<RootSignatureData>::data(obj).model.clone())
}

/// The stage at `at` in `b` (`D3D12_SHADER_BYTECODE`: pointer, size), copied; `None` if empty.
///
/// # Safety
/// The pointer names `size` readable bytes, or is NULL.
unsafe fn stage(name: &'static str, b: &[u8], at: usize) -> Option<Stage> {
    let (ptr, size) = (u64_at(b, at) as *const u8, u64_at(b, at + 8) as usize);
    if ptr.is_null() || size == 0 {
        return None;
    }
    Some(Stage {
        name,
        bytes: intern(std::slice::from_raw_parts(ptr, size)),
    })
}

/// Input elements, names copied.
///
/// # Safety
/// `ptr` names `count` elements, or is NULL.
unsafe fn input_layout(ptr: u64, count: u32) -> Vec<InputElement> {
    let count = (count as usize).min(MAX_INPUT_ELEMENTS);
    if ptr == 0 {
        return Vec::new();
    }
    let raw = std::slice::from_raw_parts(ptr as *const u8, count * 32);
    raw.as_chunks::<32>()
        .0
        .iter()
        .map(|e| {
            let name = u64_at(e, 0) as *const std::ffi::c_char;
            InputElement {
                name: if name.is_null() {
                    String::new()
                } else {
                    std::ffi::CStr::from_ptr(name)
                        .to_string_lossy()
                        .into_owned()
                },
                index: u32_at(e, 8),
                format: u32_at(e, 12),
                slot: u32_at(e, 16),
                offset: u32_at(e, 20),
                class: u32_at(e, 24),
                step_rate: u32_at(e, 28),
            }
        })
        .collect()
}

/// Parses each stage blob (a failure is logged once per blob, never fatal) and feeds the shader
/// dump (`NATIV64_DUMP_SHADERS`).
fn observe_shaders(data: &PipelineData) -> usize {
    for s in &data.stages {
        crate::shader::observe(s.name, &s.bytes);
    }
    let stages: Vec<(&str, &[u8])> = data.stages.iter().map(|s| (s.name, &s.bytes[..])).collect();
    let targets = data
        .graphics
        .as_ref()
        .map_or(&[][..], |g| &g.target_formats[..]);
    crate::shader::note_pipeline(&stages, targets)
}

/// Logs the raw topology type of a pipeline when it is one of the console's values (17 and up:
/// rectangle list, line loop, quad list, quad strip), the first few times, to tell where such a
/// value comes from.
fn note_console_topology(data: &PipelineData) {
    static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some(g) = data.graphics.as_ref().filter(|g| g.topology_type >= 17) else {
        return;
    };
    if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        eprintln!(
            "nativ64: pipeline {}: {} topology type {} (a console value)",
            data.serial,
            if g.stream { "stream" } else { "description" },
            g.topology_type
        );
    }
}

fn make(data: PipelineData, iid: *const Guid, out: *mut *mut c_void) -> HRESULT {
    note_console_topology(&data);
    let id = observe_shaders(&data);
    // SAFETY: `iid` and `out` are the title's, NULL tolerated.
    let hr = unsafe {
        hand_out(
            &TABLE,
            Iface::PipelineState,
            &PIPELINE_IIDS,
            || data,
            iid,
            out,
        )
    };
    // SAFETY: `out` is NULL or was just written by `hand_out`.
    if let Some(obj) = unsafe { out.as_ref() }.filter(|o| !o.is_null()) {
        crate::shader::bind_pipeline_object(*obj as usize, id);
    }
    hr
}

fn data(
    root: Option<Arc<RootSignature>>,
    stages: Vec<Stage>,
    graphics: Option<GraphicsState>,
) -> PipelineData {
    let d = PipelineData {
        bits: 0,
        console_refs: 0,
        packet: [0; 8],
        root,
        stages,
        graphics,
        serial: NEXT_SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
    };
    LIVE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    LIVE[1].fetch_add(d.copied_bytes(), std::sync::atomic::Ordering::Relaxed);
    d
}

static NEXT_SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The data of the pipeline `obj`, if it is one of ours (and readable).
pub fn snapshot_pipeline(obj: usize) -> Option<PipelineCapture> {
    if !crate::capture::has_vtbl(obj, std::ptr::addr_of!(TABLE) as usize) {
        return None;
    }
    // SAFETY: the vtable word matches, so `obj` is one of our live pipelines.
    let d = unsafe { XObject::<PipelineData>::data(obj as *mut c_void) };
    Some(PipelineCapture {
        obj,
        root: d.root.as_deref().cloned(),
        stages: d.stages.clone(),
        graphics: d.graphics.clone(),
        serial: d.serial,
    })
}

/// The bytes [`restore_pipeline`] writes from `obj - PREFIX_SIZE`: the whole object block.
pub fn restored_block_size() -> usize {
    XObject::<PipelineData>::block_size()
}

/// Recreates a pipeline at its captured address with its captured serial; never released.
/// NULL when the address cannot hold an object. (The shader log is not told of it: that is
/// for the title's own creations.)
///
/// # Safety
/// The memory around `c.obj` is writable and unused ([`XObject::create_at`]).
pub unsafe fn restore_pipeline(c: &PipelineCapture) -> *mut c_void {
    if !XObject::<PipelineData>::placeable(c.obj) {
        return std::ptr::null_mut();
    }
    // New pipelines made after this one never reuse its serial.
    NEXT_SERIAL.fetch_max(c.serial + 1, std::sync::atomic::Ordering::Relaxed);
    let d = PipelineData {
        bits: 0,
        console_refs: 0,
        packet: [0; 8],
        root: c.root.clone().map(Arc::new),
        stages: c.stages.clone(),
        graphics: c.graphics.clone(),
        serial: c.serial,
    };
    LIVE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    LIVE[1].fetch_add(d.copied_bytes(), std::sync::atomic::Ordering::Relaxed);
    XObject::create_at(c.obj, &TABLE, Iface::PipelineState, &PIPELINE_IIDS, d)
}

/// Pipeline objects alive and the bytes of the descriptions they copied, for the memory line
/// (`NATIV64_MEM_REPORT`).
static LIVE: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

impl PipelineData {
    fn copied_bytes(&self) -> u64 {
        self.graphics.as_ref().map_or(0, |g| g.raw.len()) as u64
    }
}

/// A compute-only pipeline description for backend tests.
#[cfg(test)]
pub fn test_compute(serial: u64, bytes: Vec<u8>) -> PipelineData {
    PipelineData {
        bits: 0,
        console_refs: 0,
        packet: [0; 8],
        root: None,
        stages: vec![Stage {
            name: "compute",
            bytes: bytes.into(),
        }],
        graphics: None,
        serial,
    }
}

impl Drop for PipelineData {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        LIVE[0].fetch_sub(1, Relaxed);
        LIVE[1].fetch_sub(self.copied_bytes(), Relaxed);
    }
}

/// `(objects, bytes)` of the pipeline objects alive: their descriptions (see `LIVE`) and the
/// distinct bytecodes they share.
pub fn live() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let shared: usize = INTERNED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .by_hash
        .iter()
        .flat_map(|m| m.values().flatten())
        .filter_map(Weak::upgrade)
        .map(|a| a.len())
        .sum();
    (LIVE[0].load(Relaxed), LIVE[1].load(Relaxed) + shared as u64)
}

/// An error result with `*out` cleared.
unsafe fn fail(out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
    E_INVALIDARG
}

/// `ID3D12Device::CreateGraphicsPipelineState(desc, riid, out)` (device slot 10).
///
/// # Safety
/// `desc` is NULL or a graphics description whose pointers are valid; `iid`, `out` NULL or valid.
pub unsafe extern "win64" fn create_graphics(
    _this: *mut c_void,
    desc: *const u8,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    if desc.is_null() {
        return fail(out);
    }
    let raw = std::slice::from_raw_parts(desc, GRAPHICS_DESC_SIZE);
    let stages = GRAPHICS_STAGES
        .iter()
        .enumerate()
        .filter_map(|(i, name)| stage(name, raw, gfx::STAGES + 16 * i))
        .collect();
    let targets = (u32_at(raw, gfx::NUM_TARGETS) as usize).min(8);
    let state = GraphicsState {
        target_formats: (0..targets)
            .map(|i| u32_at(raw, gfx::TARGET_FORMATS + 4 * i))
            .collect(),
        depth_format: u32_at(raw, gfx::DEPTH_FORMAT),
        topology_type: u32_at(raw, gfx::TOPOLOGY),
        sample_count: u32_at(raw, gfx::SAMPLES),
        sample_quality: u32_at(raw, gfx::SAMPLES + 4),
        input_layout: input_layout(
            u64_at(raw, gfx::INPUT_LAYOUT),
            u32_at(raw, gfx::INPUT_LAYOUT + 8),
        ),
        stream: false,
        raw: raw.to_vec(),
    };
    make(data(root_of(u64_at(raw, 0)), stages, Some(state)), iid, out)
}

/// `ID3D12Device::CreateComputePipelineState(desc, riid, out)` (device slot 11).
///
/// # Safety
/// `desc` is NULL or a compute description whose pointers are valid; `iid`, `out` NULL or valid.
pub unsafe extern "win64" fn create_compute(
    _this: *mut c_void,
    desc: *const u8,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    if desc.is_null() {
        return fail(out);
    }
    let raw = std::slice::from_raw_parts(desc, COMPUTE_DESC_READ);
    let Some(cs) = stage("compute", raw, 8) else {
        eprintln!("nativ64: CreateComputePipelineState: no shader bytecode");
        return fail(out);
    };
    make(data(root_of(u64_at(raw, 0)), vec![cs], None), iid, out)
}

/// The console's `CreateComputePipelineStateX(desc, extension count, extensions, riid, out)`
/// (device slot 62, `+0x1f0`): the plain description plus console shader settings, ignored.
///
/// # Safety
/// As [`create_compute`]; the extensions are not read.
pub unsafe extern "win64" fn create_compute_x(
    this: *mut c_void,
    desc: *const u8,
    _extension_count: u32,
    _extensions: *const c_void,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// `E_NOTIMPL`.
const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
/// `E_ACCESSDENIED`.
const E_ACCESSDENIED: HRESULT = 0x8007_0005_u32 as i32;

/// The console's `Deserialize{Graphics,Compute}PipelineStateX(state, riid, out)` (device slots 57
/// and 67): the cache is the console driver's format, so `*out` is cleared and `E_NOTIMPL` makes
/// the title create the pipeline from its description. Warns once.
///
/// # Safety
/// `out` is NULL or writable.
pub unsafe extern "win64" fn deserialize_x(
    _this: *mut c_void,
    _state: *const u8,
    _iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        eprintln!("nativ64: DeserializePipelineStateX: console pipeline caches are not supported");
    });
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
    E_NOTIMPL
}

/// The console's `SerializePipelineStateX(pso, ...)` (device slots 56 and 66): not available in a
/// release runtime, `E_ACCESSDENIED`.
///
/// # Safety
/// Nothing is read.
pub unsafe extern "win64" fn serialize_x(_this: *mut c_void, _pso: *mut c_void) -> HRESULT {
    E_ACCESSDENIED
}

/// The console's `SetDebugFlagsX(flags)` (device slot 52): accepted and ignored.
///
/// # Safety
/// Nothing is read.
pub unsafe extern "win64" fn set_debug_flags_x(_this: *mut c_void, _flags: u32) -> HRESULT {
    0
}

/// A stream subobject type's size (type included), and the stage it is if it is a shader.
pub(super) fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let shader = |name| Some((24, Some(name)));
    match kind {
        1 => shader("vertex"),
        2 => shader("pixel"),
        3 => shader("domain"),
        4 => shader("hull"),
        5 => shader("geometry"),
        6 => shader("compute"),
        23 => shader("amplification"),
        24 => shader("mesh"),
        0 | 17 => Some((16, None)),  // root signature, sample description
        12 | 19 => Some((24, None)), // input layout, cached blob
        7 | 15 => Some((40, None)),  // stream output, render target formats
        8 => Some((336, None)),      // blend
        10 => Some((48, None)),      // rasterizer
        11 => Some((56, None)),      // depth-stencil
        21 => Some((64, None)),      // depth-stencil 1
        22 => Some((32, None)),      // view instancing
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)), // mask, strip cut, topology, depth format, node mask, flags
        _ => None,
    }
}

/// `ID3D12Device2::CreatePipelineState(desc, riid, out)` with `{ size, stream }` (device slot 86).
///
/// # Safety
/// `desc` is NULL or a stream description naming `size` readable bytes whose pointers are valid;
/// `iid`, `out` NULL or valid.
pub unsafe extern "win64" fn create_stream(
    _this: *mut c_void,
    desc: *const [usize; 2],
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    let Some(&[size, ptr]) = desc.as_ref() else {
        return fail(out);
    };
    if ptr == 0 || size == 0 {
        return fail(out);
    }
    let s = std::slice::from_raw_parts(ptr as *const u8, size);
    let (mut root, mut stages, mut state) = (None, Vec::new(), GraphicsState::default());
    let mut is_graphics = false;
    let mut at = 0;
    while at < s.len() {
        let kind = if at + 4 <= s.len() {
            u32_at(s, at)
        } else {
            u32::MAX
        };
        let Some((len, name)) = subobject(kind) else {
            eprintln!(
                "nativ64: CreatePipelineState: unknown stream subobject type {kind} at {at:#x}"
            );
            return fail(out);
        };
        if at + len > s.len() {
            eprintln!(
                "nativ64: CreatePipelineState: subobject {kind} at {at:#x} runs past the stream"
            );
            return fail(out);
        }
        let o = &s[at..at + len];
        match (kind, name) {
            (_, Some(name)) => {
                stages.extend(stage(name, o, 8));
                is_graphics |= name != "compute";
            }
            (0, _) => root = root_of(u64_at(o, 8)),
            (12, _) => {
                state.input_layout = input_layout(u64_at(o, 8), u32_at(o, 16));
                is_graphics = true;
            }
            (14, _) => state.topology_type = u32_at(o, 4),
            (15, _) => {
                let n = (u32_at(o, 36) as usize).min(8);
                state.target_formats = (0..n).map(|i| u32_at(o, 4 + 4 * i)).collect();
            }
            (16, _) => state.depth_format = u32_at(o, 4),
            (17, _) => {
                state.sample_count = u32_at(o, 4);
                state.sample_quality = u32_at(o, 8);
            }
            _ => {}
        }
        at += len;
    }
    if !is_graphics && stages.is_empty() {
        eprintln!("nativ64: CreatePipelineState: stream without shader");
        return fail(out);
    }
    let graphics = is_graphics.then(|| GraphicsState {
        stream: true,
        raw: s.to_vec(),
        ..state
    });
    make(data(root, stages, graphics), iid, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3d12::object::S_FALSE;
    use crate::xobj::{E_NOINTERFACE, S_OK};

    const N: *mut c_void = std::ptr::null_mut();

    fn put(b: &mut [u8], at: usize, v: u64) {
        b[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    fn put32(b: &mut [u8], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn equal_bytecodes_share_one_copy_and_dead_ones_are_pruned() {
        let a = intern(b"interned bytecode one");
        let b = intern(b"interned bytecode one");
        assert!(Arc::ptr_eq(&a, &b));
        let c = intern(b"interned bytecode two");
        assert!(!Arc::ptr_eq(&a, &c));
        assert_eq!(&*c, b"interned bytecode two");
        // thousands of shaders made and released: the map does not keep them all
        for n in 0..5000u32 {
            drop(intern(&n.to_le_bytes().repeat(3)));
        }
        assert!(interned_len() < 2100, "{}", interned_len());
        // the live ones survived the pruning
        assert!(Arc::ptr_eq(&a, &intern(b"interned bytecode one")));
    }

    unsafe fn pipe<'a>(p: *mut c_void) -> &'a PipelineData {
        XObject::<PipelineData>::data(p)
    }

    fn root() -> (*mut c_void, Vec<u8>) {
        let blob = RootSignature {
            version: 1,
            parameters: vec![],
            samplers: vec![],
            flags: 5,
        }
        .serialize();
        let mut r = N;
        let hr = unsafe {
            crate::d3d12::rootobj::create_root_signature(
                N,
                0,
                blob.as_ptr(),
                blob.len(),
                &crate::d3d12::rootobj::ROOT_SIGNATURE_IIDS[0],
                &mut r,
            )
        };
        assert_eq!(hr, S_OK);
        (r, blob)
    }

    #[test]
    fn console_blob_slot_fails_with_a_null_blob() {
        let mut out = 0x1234 as *mut c_void;
        type Method = unsafe extern "win64" fn(*mut c_void, u64, u64, *mut *mut c_void) -> HRESULT;
        // SAFETY: slot 11 holds a method of this signature.
        let method = unsafe { std::mem::transmute::<*const (), Method>(TABLE.slot(11)) };
        assert_eq!(unsafe { method(N, 0, 0, &mut out) }, E_NOTIMPL);
        assert!(out.is_null());
        assert_eq!(unsafe { method(N, 0, 0, std::ptr::null_mut()) }, E_NOTIMPL);
    }

    #[test]
    fn console_cache_and_debug_slots() {
        let mut out = 0x1234 as *mut c_void;
        unsafe {
            assert_eq!(
                deserialize_x(N, std::ptr::null(), std::ptr::null(), &mut out),
                E_NOTIMPL
            );
            assert!(out.is_null());
            assert_eq!(
                deserialize_x(N, std::ptr::null(), std::ptr::null(), std::ptr::null_mut()),
                E_NOTIMPL
            );
            assert_eq!(serialize_x(N, N), E_ACCESSDENIED);
            assert_eq!(set_debug_flags_x(N, 7), 0);
        }
    }

    #[test]
    fn compute_keeps_code_and_root() {
        let (r, _blob) = root();
        let code = [1u8, 2, 3, 4];
        let mut desc = [0u8; 56];
        put(&mut desc, 0, r as u64);
        put(&mut desc, 8, code.as_ptr() as u64);
        put(&mut desc, 16, code.len() as u64);
        unsafe {
            let mut p = N;
            assert_eq!(
                create_compute(N, desc.as_ptr(), &PIPELINE_IIDS[0], &mut p),
                S_OK
            );
            let d = pipe(p);
            assert_eq!(
                d.stages,
                [Stage {
                    name: "compute",
                    bytes: code.as_slice().into()
                }]
            );
            assert_eq!(d.root.as_ref().unwrap().flags, 5);
            assert!(d.graphics.is_none());
            assert_eq!(
                XObject::<PipelineData>::prefix(p).iface(),
                Iface::PipelineState
            );
            assert_eq!(XObject::<PipelineData>::release(p), 0);
            // The X variant reads the same description and ignores the extensions.
            let mut q = N;
            assert_eq!(
                create_compute_x(
                    N,
                    desc.as_ptr(),
                    3,
                    0x10 as *const _,
                    &PIPELINE_IIDS[1],
                    &mut q
                ),
                S_OK
            );
            assert_eq!(*pipe(q).stages[0].bytes, code);
            // Without a root signature: None.
            put(&mut desc, 0, 0);
            let mut z = N;
            assert_eq!(
                create_compute(N, desc.as_ptr(), &PIPELINE_IIDS[0], &mut z),
                S_OK
            );
            assert!(pipe(z).root.is_none());
        }
    }

    #[test]
    fn creation_errors() {
        unsafe {
            let mut p = std::ptr::dangling_mut();
            assert_eq!(
                create_compute(N, std::ptr::null(), &PIPELINE_IIDS[0], &mut p),
                E_INVALIDARG
            );
            assert!(p.is_null());
            p = std::ptr::dangling_mut();
            assert_eq!(
                create_graphics(N, std::ptr::null(), &PIPELINE_IIDS[0], &mut p),
                E_INVALIDARG
            );
            assert!(p.is_null());
            assert_eq!(
                create_compute_x(
                    N,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    &PIPELINE_IIDS[0],
                    &mut p
                ),
                E_INVALIDARG
            );
            assert_eq!(
                create_stream(N, std::ptr::null(), &PIPELINE_IIDS[0], &mut p),
                E_INVALIDARG
            );
            // A compute description without code.
            let desc = [0u8; 56];
            assert_eq!(
                create_compute(N, desc.as_ptr(), &PIPELINE_IIDS[0], &mut p),
                E_INVALIDARG
            );
            // Unknown interface; no output pointer.
            let code = [1u8];
            let mut d = [0u8; 56];
            put(&mut d, 8, code.as_ptr() as u64);
            put(&mut d, 16, 1);
            let other = guid(1, 2, 3, [4; 8]);
            assert_eq!(create_compute(N, d.as_ptr(), &other, &mut p), E_NOINTERFACE);
            assert_eq!(
                create_compute(N, d.as_ptr(), &PIPELINE_IIDS[0], std::ptr::null_mut()),
                S_FALSE
            );
        }
    }

    #[test]
    fn graphics_keeps_stages_and_state() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let name = c"TEXCOORD";
        let mut el = [0u8; 32];
        put(&mut el, 0, name.as_ptr() as u64);
        for (i, w) in [2u32, 16, 1, 8, 0, 0].iter().enumerate() {
            put32(&mut el, 8 + 4 * i, *w);
        }
        let (r, _blob) = root();
        // Offsets of the standard header (stream output 32 bytes), not our constants.
        let mut desc = vec![0u8; 0x290];
        put(&mut desc, 0, r as u64);
        put(&mut desc, 8, vs.as_ptr() as u64);
        put(&mut desc, 16, 3);
        put(&mut desc, 24, ps.as_ptr() as u64);
        put(&mut desc, 32, 5);
        put(&mut desc, 552, el.as_ptr() as u64);
        put32(&mut desc, 560, 1);
        put32(&mut desc, 572, 3);
        put32(&mut desc, 576, 2);
        put32(&mut desc, 580, 28);
        put32(&mut desc, 584, 87);
        put32(&mut desc, 612, 40);
        put32(&mut desc, 616, 4);
        unsafe {
            let mut p = N;
            assert_eq!(
                create_graphics(N, desc.as_ptr(), &PIPELINE_IIDS[0], &mut p),
                S_OK
            );
            let d = pipe(p);
            assert_eq!(d.stages.len(), 2);
            assert_eq!(
                (d.stages[0].name, &d.stages[0].bytes[..]),
                ("vertex", &vs[..])
            );
            assert_eq!(
                (d.stages[1].name, &d.stages[1].bytes[..]),
                ("pixel", &ps[..])
            );
            let g = d.graphics.as_ref().unwrap();
            assert_eq!(g.target_formats, [28, 87]);
            assert_eq!(
                (g.depth_format, g.topology_type, g.sample_count),
                (40, 3, 4)
            );
            assert_eq!(g.input_layout.len(), 1);
            assert_eq!(g.input_layout[0].name, "TEXCOORD");
            assert_eq!(
                (
                    g.input_layout[0].index,
                    g.input_layout[0].format,
                    g.input_layout[0].slot,
                    g.input_layout[0].offset
                ),
                (2, 16, 1, 8)
            );
            assert_eq!(g.raw.len(), GRAPHICS_DESC_SIZE);
            assert_eq!(d.root.as_ref().unwrap().flags, 5);
        }
    }

    /// The console's stream layout: root signature, five shader slots (the first a mesh shader),
    /// blend, sample mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    fn stream(ms: &[u8], ps: &[u8], name: &std::ffi::CStr, root: u64) -> Vec<u8> {
        let mut s = vec![0u8; 0x2b0];
        for (at, kind) in [
            (0x00, 0),
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put32(&mut s, at, kind);
        }
        put(&mut s, 0x08, root);
        put(&mut s, 0x18, ms.as_ptr() as u64);
        put(&mut s, 0x20, ms.len() as u64);
        put(&mut s, 0x30, ps.as_ptr() as u64);
        put(&mut s, 0x38, ps.len() as u64);
        put32(&mut s, 0x254, 2); // sample count
        put32(&mut s, 0x27c, 3); // topology type
        put32(&mut s, 0x284, 28); // target 0
        put32(&mut s, 0x2a4, 1); // target count
        put32(&mut s, 0x2ac, 40); // depth format
                                  // One input element, "name", at the end of the buffer's heap copy below.
        let el: &'static mut [u8; 32] = Box::leak(Box::new([0u8; 32]));
        put(el, 0, name.as_ptr() as u64);
        put32(el, 8, 7);
        put(&mut s, 0x268, el.as_ptr() as u64);
        put32(&mut s, 0x270, 1);
        s
    }

    #[test]
    fn streams_yield_their_stages_and_state() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let (r, _blob) = root();
        let s = stream(&ms, &ps, c"POSITION", r as u64);
        let desc = [s.len(), s.as_ptr() as usize];
        unsafe {
            let mut p = N;
            assert_eq!(create_stream(N, &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
            let d = pipe(p);
            assert_eq!(d.stages.len(), 2);
            assert_eq!(
                (d.stages[0].name, &d.stages[0].bytes[..]),
                ("mesh", &ms[..])
            );
            assert_eq!(
                (d.stages[1].name, &d.stages[1].bytes[..]),
                ("pixel", &ps[..])
            );
            let g = d.graphics.as_ref().unwrap();
            assert_eq!(g.target_formats, [28]);
            assert_eq!(
                (g.depth_format, g.topology_type, g.sample_count),
                (40, 3, 2)
            );
            assert_eq!(g.input_layout[0].name, "POSITION");
            assert_eq!(g.input_layout[0].index, 7);
            assert_eq!(g.raw, s);
            assert_eq!(d.root.as_ref().unwrap().flags, 5);
        }
    }

    #[test]
    fn compute_stream() {
        let cs = [8u8; 3];
        let mut s = vec![0u8; 24];
        put32(&mut s, 0, 6);
        put(&mut s, 8, cs.as_ptr() as u64);
        put(&mut s, 16, 3);
        let desc = [s.len(), s.as_ptr() as usize];
        unsafe {
            let mut p = N;
            assert_eq!(create_stream(N, &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
            let d = pipe(p);
            assert_eq!(
                d.stages,
                [Stage {
                    name: "compute",
                    bytes: cs.as_slice().into()
                }]
            );
            assert!(d.graphics.is_none());
        }
    }

    #[test]
    fn bad_streams() {
        unsafe {
            let mut p = std::ptr::dangling_mut();
            // Unknown subobject type.
            let s = [99u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            let desc = [s.len(), s.as_ptr() as usize];
            assert_eq!(
                create_stream(N, &desc, &PIPELINE_IIDS[0], &mut p),
                E_INVALIDARG
            );
            assert!(p.is_null());
            // A subobject that runs past the end.
            let s = [2u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            let desc = [s.len(), s.as_ptr() as usize];
            assert_eq!(
                create_stream(N, &desc, &PIPELINE_IIDS[0], &mut p),
                E_INVALIDARG
            );
            // Null stream, zero size, no shader at all.
            let desc = [8usize, 0];
            assert_eq!(
                create_stream(N, &desc, &PIPELINE_IIDS[0], &mut p),
                E_INVALIDARG
            );
            let s = [0u8; 16];
            let desc = [0usize, s.as_ptr() as usize];
            assert_eq!(
                create_stream(N, &desc, &PIPELINE_IIDS[0], &mut p),
                E_INVALIDARG
            );
            let desc = [16usize, s.as_ptr() as usize]; // a root signature subobject only
            assert_eq!(
                create_stream(N, &desc, &PIPELINE_IIDS[0], &mut p),
                E_INVALIDARG
            );
            // No output pointer: S_FALSE.
            let code = [1u8];
            let mut s = vec![0u8; 24];
            put32(&mut s, 0, 6);
            put(&mut s, 8, code.as_ptr() as u64);
            put(&mut s, 16, 1);
            let desc = [s.len(), s.as_ptr() as usize];
            assert_eq!(
                create_stream(N, &desc, &PIPELINE_IIDS[0], std::ptr::null_mut()),
                S_FALSE
            );
        }
    }

    #[test]
    fn snapshot_restore_snapshot() {
        use crate::capture::Region;
        let cs = [8u8; 3];
        let mut s = vec![0u8; 24];
        put32(&mut s, 0, 6);
        put(&mut s, 8, cs.as_ptr() as u64);
        put(&mut s, 16, 3);
        let desc = [s.len(), s.as_ptr() as usize];
        unsafe {
            let mut p = N;
            assert_eq!(create_stream(N, &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
            let a = snapshot_pipeline(p as usize).unwrap();
            assert_eq!(a.serial, pipe(p).serial);
            assert_eq!(a.stages.len(), 1);
            // a graphics state too, whatever the original had
            let c = PipelineCapture {
                graphics: Some(GraphicsState {
                    target_formats: vec![28],
                    input_layout: vec![InputElement {
                        name: "POSITION".into(),
                        index: 0,
                        format: 6,
                        slot: 0,
                        offset: 0,
                        class: 0,
                        step_rate: 0,
                    }],
                    raw: vec![1, 2, 3],
                    ..Default::default()
                }),
                ..a.clone()
            };
            let region = Region::new(4096);
            let at = region.object(0);
            let c = PipelineCapture { obj: at, ..c };
            assert_eq!(restore_pipeline(&c) as usize, at);
            assert_eq!(snapshot_pipeline(at), Some(c));
            assert!(snapshot_pipeline(region.object(1)).is_none());
            assert!(snapshot_pipeline(p as usize + 8).is_none());
            XObject::<PipelineData>::release(p);
        }
    }
}
