//! The Vulkan side of the Direct3D 11 front end (`dx/`): images that mirror the title's
//! textures, draws recorded into one command buffer per batch, and the pipelines they need.
//!
//! The D3D11 layer keeps every resource's bytes in host memory and hands this module plain
//! descriptions (`TexSrc`, `BufSrc`, `PipeKey`, `Draw`), each with an id and a version. What
//! the GPU must read is copied into a per-batch arena (buffers) or into a device image
//! (textures, once per version); what it wrote comes back with `sync_to_host`. Images stay in
//! `GENERAL` layout, so a texture can be an attachment, a source and a copy target without
//! transitions. A batch ends at `flush` (present, read-back, arena or descriptor pool full).

use super::{vk_try, Gpu, Result, VkError};
use crate::fx::HashMap;
use ash::vk;
use std::sync::Mutex;

const ARENA: u64 = 128 << 20;
/// Smaller stable buffers are copied into each batch like the others (cheaper than a copy
/// command and a range of their own).
const STATIC_MIN: usize = 4096;

/// Counters of the renderer's work, summed until `take_stats` (for the profile line).
pub mod stats {
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Batches submitted.
    pub static FLUSHES: AtomicU64 = AtomicU64::new(0);
    /// Time spent waiting for submitted batches, in ns.
    pub static WAIT_NS: AtomicU64 = AtomicU64::new(0);
    pub static DRAWS: AtomicU64 = AtomicU64::new(0);
    pub static DISPATCHES: AtomicU64 = AtomicU64::new(0);
    /// Buffer bytes copied into batch memory (arena, dedicated temporaries, resident updates).
    pub static BUF_BYTES: AtomicU64 = AtomicU64::new(0);
    /// Texture bytes uploaded.
    pub static TEX_BYTES: AtomicU64 = AtomicU64::new(0);
    /// Pipelines created, and the time it took (ns).
    pub static PIPES: AtomicU64 = AtomicU64::new(0);
    pub static PIPE_NS: AtomicU64 = AtomicU64::new(0);
    /// GPU-to-host copies (textures and buffers).
    pub static READBACKS: AtomicU64 = AtomicU64::new(0);
    /// Stable buffers uploaded to video memory.
    pub static STATIC_UPLOADS: AtomicU64 = AtomicU64::new(0);
    /// Part of `WAIT_NS` spent in read-backs (the host waiting for what the GPU wrote).
    pub static READ_WAIT_NS: AtomicU64 = AtomicU64::new(0);
    /// GPU time of the batches that finished, in ns (timestamps; profiling only).
    pub static GPU_NS: AtomicU64 = AtomicU64::new(0);
    /// Render passes begun (each ends with a full barrier).
    pub static PASSES: AtomicU64 = AtomicU64::new(0);
    /// Resident pipelines destroyed by the residency budget (LRU, finished submissions only).
    pub static PIPE_EVICTS: AtomicU64 = AtomicU64::new(0);
    /// Pipelines rebuilt after such an eviction.
    pub static PIPE_REBUILDS: AtomicU64 = AtomicU64::new(0);

    /// Read-backs by call site and resource: count and wait in ns, since `take_sites`.
    static SITES: std::sync::Mutex<Vec<(String, u64, u64)>> = std::sync::Mutex::new(Vec::new());

    /// Counts a read-back from `site` that waited `ns`.
    pub(crate) fn read_back(site: String, ns: u64) {
        let mut v = SITES.lock().unwrap_or_else(|e| e.into_inner());
        match v.iter_mut().find(|e| e.0 == site) {
            Some(e) => {
                e.1 += 1;
                e.2 += ns;
            }
            None => v.push((site, 1, ns)),
        }
    }

    /// The read-backs since the last call, the longest wait first.
    pub fn take_sites() -> Vec<(String, u64, u64)> {
        let mut v = std::mem::take(&mut *SITES.lock().unwrap_or_else(|e| e.into_inner()));
        v.sort_by_key(|e| std::cmp::Reverse(e.2));
        v
    }

    pub(crate) fn add(c: &AtomicU64, n: u64) {
        c.fetch_add(n, Ordering::Relaxed);
    }

    /// Pipelines evicted by the residency budget and rebuilt after an eviction, in all.
    pub fn pipe_residency() -> (u64, u64) {
        (
            PIPE_EVICTS.load(Ordering::Relaxed),
            PIPE_REBUILDS.load(Ordering::Relaxed),
        )
    }

    /// Every counter, in declaration order, reset to zero.
    pub fn take() -> [u64; 13] {
        [
            &FLUSHES,
            &WAIT_NS,
            &DRAWS,
            &DISPATCHES,
            &BUF_BYTES,
            &TEX_BYTES,
            &PIPES,
            &PIPE_NS,
            &READBACKS,
            &STATIC_UPLOADS,
            &READ_WAIT_NS,
            &GPU_NS,
            &PASSES,
        ]
        .map(|c| c.swap(0, Ordering::Relaxed))
    }
}

/// Whether `NATIV64_PROFILE` asks for timing lines.
pub fn profiling() -> bool {
    super::profile::enabled()
}
const MAX_DRAWS: u32 = 2048;
/// Batches the GPU may have queued while the next is recorded.
const IN_FLIGHT: usize = 3;
/// Draws after which a batch is submitted, so the GPU works while the frame is recorded (a
/// read-back later in the frame then waits for the tail of it only).
const SUBMIT_EVERY: u32 = 512;
/// Bindings per set: vertex stage first, pixel stage after (`dxbc::translate::PS_*_BASE`).
const N_CB: u32 = 28;
const N_TEX: u32 = 256;
const N_SMP: u32 = 32;

/// A texture as the title sees it (its host copy included).
#[derive(Clone)]
pub struct TexSrc {
    pub id: usize,
    pub ver: u64,
    pub w: u32,
    pub h: u32,
    /// Depth of a 3D texture (1 otherwise).
    pub depth: u32,
    /// Resource dimension: 1, 2 or 3.
    pub dim: u32,
    pub mips: u32,
    pub layers: u32,
    /// DXGI format of the resource.
    pub format: u32,
    pub bind: u32,
    pub misc: u32,
    /// Host bytes (empty: the content lives on the GPU only) and the offset, row pitch and row
    /// count of each subresource (array slice major, mip minor).
    pub data: *const u8,
    pub len: usize,
    pub subs: std::sync::Arc<[(usize, u32, u32)]>,
}

impl TexSrc {
    /// The mip count (0 in the description: the full chain).
    pub fn mip_count(&self) -> u32 {
        if self.mips == 0 {
            32 - self.w.max(self.h).max(self.depth).max(1).leading_zeros()
        } else {
            self.mips
        }
    }
    /// Array layers of the image (a 3D texture has one).
    fn image_layers(&self) -> u32 {
        if self.dim == 3 {
            1
        } else {
            self.layers.max(1)
        }
    }
    /// Depth slices of mip `m`.
    fn depth_of(&self, m: u32) -> u32 {
        if self.dim == 3 {
            (self.depth >> m).max(1)
        } else {
            1
        }
    }
    fn key(&self) -> ImageKey {
        (
            self.w,
            self.h,
            self.depth,
            self.dim,
            self.mips,
            self.layers,
            self.format,
            self.bind,
            self.misc,
        )
    }
    /// Buffer-image copy regions for every subresource, the host layout starting at `base`.
    fn regions(&self, base: u64, aspect: vk::ImageAspectFlags) -> Option<Vec<vk::BufferImageCopy>> {
        let bw = if is_compressed(self.format) { 4 } else { 1 };
        let &(_, p0, _) = self.subs.first()?;
        // bytes per texel (block) from the first row: pitch / blocks per row
        let texel = (p0 / self.w.div_ceil(bw).max(1)).max(1);
        let mips = self.mip_count();
        let mut regions = Vec::new();
        for (i, &(off, pitch, rows)) in self.subs.iter().enumerate() {
            let (layer, mip) = (i as u32 / mips, i as u32 % mips);
            if layer >= self.image_layers() {
                break;
            }
            let depth = self.depth_of(mip);
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(base + off as u64)
                    .buffer_row_length((pitch / texel) * bw)
                    .buffer_image_height(rows / depth * bw)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(aspect)
                            .mip_level(mip)
                            .base_array_layer(layer)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D {
                        width: (self.w >> mip).max(1),
                        height: (self.h >> mip).max(1),
                        depth,
                    }),
            );
        }
        Some(regions)
    }
}

/// A view of a texture: format (DXGI), kind (1 2D, 2 2D array, 3 cube, 4 cube array, 5 3D,
/// 6 1D, 7 1D array), range. A 2D kind on a 3D texture views its depth slices as layers.
#[derive(Clone)]
pub struct View {
    pub tex: TexSrc,
    pub fmt: u32,
    pub dim: u32,
    pub mip: u32,
    pub mips: u32,
    pub layer: u32,
    pub layers: u32,
}

/// A buffer's host bytes.
#[derive(Clone, Copy)]
pub struct BufSrc {
    pub id: usize,
    pub ver: u64,
    pub data: *const u8,
    pub len: usize,
    /// DXGI format of a typed buffer view (`Buffer<T>`, `RWBuffer<T>`); 0 otherwise.
    pub fmt: u32,
    /// The bytes a view sees: offset and length (length 0: the whole buffer).
    pub view: (u64, u64),
    /// The title fills it once and draws from it many times (`DEFAULT` or `IMMUTABLE` usage,
    /// not a constant, stream-output or unordered-access buffer): it is kept in video memory
    /// and uploaded again only when its version changes.
    pub stable: bool,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct VAttr {
    pub loc: u32,
    pub fmt: u32,
    pub offset: u32,
    pub slot: u32,
    pub instance: bool,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct RasterKey {
    pub fill: u32,
    pub cull: u32,
    pub ccw: bool,
    pub bias: i32,
    pub bias_clamp: u32,
    pub slope: u32,
    pub clip: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BlendRt {
    pub enable: bool,
    pub src: u32,
    pub dst: u32,
    pub op: u32,
    pub src_a: u32,
    pub dst_a: u32,
    pub op_a: u32,
    pub mask: u8,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct BlendKey {
    pub rts: [BlendRt; 8],
}

#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct DepthKey {
    pub enable: bool,
    pub write: bool,
    pub func: u32,
    pub stencil: bool,
    pub read_mask: u8,
    pub write_mask: u8,
    /// Fail, depth fail, pass, compare function.
    pub front: [u32; 4],
    pub back: [u32; 4],
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct PipeKey {
    pub vs: u64,
    pub ps: u64,
    /// Hull and domain programs (0: none); the topology is then a patch list.
    pub hs: u64,
    pub ds: u64,
    pub attrs: Vec<VAttr>,
    pub strides: Vec<(u32, u32)>,
    pub topo: u32,
    pub raster: RasterKey,
    pub blend: BlendKey,
    pub depth: DepthKey,
    /// Vulkan formats (raw) of the colour attachments (0: none in the slot) and of the depth one.
    pub colors: Vec<i32>,
    pub depth_fmt: i32,
}

/// A translated program.
pub struct Spv {
    pub id: u64,
    pub words: Vec<u32>,
    /// (set, binding, image dimension code (spirv Dim; 255: a storage buffer), arrayed) of every
    /// resource it declares.
    pub uses: Vec<(u32, u32, u32, bool)>,
}

#[derive(Clone)]
pub enum Call {
    Draw {
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    Indexed {
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    },
    /// `DrawInstancedIndirect`: the arguments are read by the GPU from `args` at `offset`.
    Indirect { args: BufSrc, offset: u32 },
    /// `DrawIndexedInstancedIndirect`.
    IndexedIndirect { args: BufSrc, offset: u32 },
}

/// What a compute shader's slot holds.
#[derive(Clone)]
pub enum Bind {
    None,
    Tex(View),
    Buf(BufSrc),
}

pub struct Dispatch<'a> {
    pub cs: &'a Spv,
    pub cbs: Vec<(u32, Option<BufSrc>)>,
    pub srvs: Vec<(u32, Bind)>,
    pub smps: Vec<(u32, Option<[u32; 13]>)>,
    pub uavs: Vec<(u32, Bind)>,
    pub groups: [u32; 3],
    /// `DispatchIndirect`: the group counts are read by the GPU from this buffer and offset.
    pub indirect: Option<(BufSrc, u32)>,
}

#[derive(Clone)]
pub struct Draw<'a> {
    pub key: PipeKey,
    pub vs: &'a Spv,
    pub ps: Option<&'a Spv>,
    pub hs: Option<&'a Spv>,
    pub ds: Option<&'a Spv>,
    pub vbs: Vec<(u32, BufSrc, u32)>,
    pub ib: Option<(BufSrc, u32, bool)>,
    /// By Vulkan binding.
    pub cbs: Vec<(u32, Option<BufSrc>)>,
    pub srvs: Vec<(u32, Bind)>,
    /// Sampler descriptions (D3D11_SAMPLER_DESC words).
    pub smps: Vec<(u32, Option<[u32; 13]>)>,
    /// Storage images and buffers of the pixel stage (`u#`), by binding.
    pub uavs: Vec<(u32, Bind)>,
    pub rtvs: Vec<Option<View>>,
    pub dsv: Option<View>,
    /// x, y, w, h, min depth, max depth.
    pub viewport: [f32; 6],
    pub scissor: Option<[i32; 4]>,
    pub blend_factor: [f32; 4],
    pub stencil_ref: u32,
    pub call: Call,
}

/// What a D3D11 pipeline asks of out-of-range accesses when the device lets it choose
/// (`Caps::robust_pipelines`): buffer reads past a view, typed loads, image loads and stores
/// out of range and dynamically indexed constants read 0 and drop writes, as in Direct3D 11.
fn robustness() -> vk::PipelineRobustnessCreateInfoEXT<'static> {
    let buf = vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2;
    vk::PipelineRobustnessCreateInfoEXT::default()
        .storage_buffers(buf)
        .uniform_buffers(buf)
        .vertex_inputs(buf)
        .images(vk::PipelineRobustnessImageBehaviorEXT::ROBUST_IMAGE_ACCESS_2)
}

/// The resource a binding names (a buffer or texture id).
fn bind_id(b: &Bind) -> Option<usize> {
    match b {
        Bind::None => None,
        Bind::Tex(v) => Some(v.tex.id),
        Bind::Buf(s) => Some(s.id),
    }
}

fn general(image_view: vk::ImageView) -> vk::DescriptorImageInfo {
    vk::DescriptorImageInfo {
        sampler: vk::Sampler::null(),
        image_view,
        image_layout: vk::ImageLayout::GENERAL,
    }
}

fn sampler_info_of(sampler: vk::Sampler) -> vk::DescriptorImageInfo {
    vk::DescriptorImageInfo {
        sampler,
        image_view: vk::ImageView::null(),
        image_layout: vk::ImageLayout::UNDEFINED,
    }
}

// ------------------------------------------------------------------------------ formats

/// Vulkan format and bytes per texel (block) of a DXGI format.
pub fn vk_format(f: u32) -> Option<vk::Format> {
    use vk::Format as V;
    Some(match f {
        1..=2 => V::R32G32B32A32_SFLOAT,
        3 => V::R32G32B32A32_UINT,
        4 => V::R32G32B32A32_SINT,
        5..=6 => V::R32G32B32_SFLOAT,
        7 => V::R32G32B32_UINT,
        8 => V::R32G32B32_SINT,
        9..=10 => V::R16G16B16A16_SFLOAT,
        11 => V::R16G16B16A16_UNORM,
        12 => V::R16G16B16A16_UINT,
        13 => V::R16G16B16A16_SNORM,
        14 => V::R16G16B16A16_SINT,
        15..=16 => V::R32G32_SFLOAT,
        17 => V::R32G32_UINT,
        18 => V::R32G32_SINT,
        23..=24 => V::A2B10G10R10_UNORM_PACK32,
        25 => V::A2B10G10R10_UINT_PACK32,
        26 => V::B10G11R11_UFLOAT_PACK32,
        27..=28 => V::R8G8B8A8_UNORM,
        29 => V::R8G8B8A8_SRGB,
        30 => V::R8G8B8A8_UINT,
        31 => V::R8G8B8A8_SNORM,
        32 => V::R8G8B8A8_SINT,
        33..=34 => V::R16G16_SFLOAT,
        35 => V::R16G16_UNORM,
        36 => V::R16G16_UINT,
        37 => V::R16G16_SNORM,
        38 => V::R16G16_SINT,
        39 | 41 => V::R32_SFLOAT,
        42 => V::R32_UINT,
        43 => V::R32_SINT,
        48..=49 => V::R8G8_UNORM,
        50 => V::R8G8_UINT,
        51 => V::R8G8_SNORM,
        52 => V::R8G8_SINT,
        53..=54 => V::R16_SFLOAT,
        56 => V::R16_UNORM,
        57 => V::R16_UINT,
        58 => V::R16_SNORM,
        59 => V::R16_SINT,
        60..=61 | 65 => V::R8_UNORM,
        62 => V::R8_UINT,
        63 => V::R8_SNORM,
        64 => V::R8_SINT,
        67 => V::E5B9G9R9_UFLOAT_PACK32,
        70..=71 => V::BC1_RGBA_UNORM_BLOCK,
        72 => V::BC1_RGBA_SRGB_BLOCK,
        73..=74 => V::BC2_UNORM_BLOCK,
        75 => V::BC2_SRGB_BLOCK,
        76..=77 => V::BC3_UNORM_BLOCK,
        78 => V::BC3_SRGB_BLOCK,
        79..=80 => V::BC4_UNORM_BLOCK,
        81 => V::BC4_SNORM_BLOCK,
        82..=83 => V::BC5_UNORM_BLOCK,
        84 => V::BC5_SNORM_BLOCK,
        85 => V::R5G6B5_UNORM_PACK16,
        86 => V::A1R5G5B5_UNORM_PACK16,
        87..=88 | 90 | 93 => V::B8G8R8A8_UNORM,
        91..=92 => V::B8G8R8A8_SRGB,
        94..=95 => V::BC6H_UFLOAT_BLOCK,
        96 => V::BC6H_SFLOAT_BLOCK,
        97..=98 => V::BC7_UNORM_BLOCK,
        99 => V::BC7_SRGB_BLOCK,
        _ => return None,
    })
}

fn is_depth_format(f: u32) -> bool {
    matches!(f, 19..=22 | 39 | 40 | 44..=47 | 53 | 55)
}

fn is_compressed(f: u32) -> bool {
    matches!(f, 70..=84 | 94..=99)
}

fn aspect_of(fmt: vk::Format) -> vk::ImageAspectFlags {
    match fmt {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT => vk::ImageAspectFlags::DEPTH,
        vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        _ => vk::ImageAspectFlags::COLOR,
    }
}

fn cmp(f: u32) -> vk::CompareOp {
    vk::CompareOp::from_raw(f.clamp(1, 8) as i32 - 1)
}

fn blend_factor(f: u32) -> vk::BlendFactor {
    use vk::BlendFactor as B;
    match f {
        1 => B::ZERO,
        2 => B::ONE,
        3 => B::SRC_COLOR,
        4 => B::ONE_MINUS_SRC_COLOR,
        5 => B::SRC_ALPHA,
        6 => B::ONE_MINUS_SRC_ALPHA,
        7 => B::DST_ALPHA,
        8 => B::ONE_MINUS_DST_ALPHA,
        9 => B::DST_COLOR,
        10 => B::ONE_MINUS_DST_COLOR,
        11 => B::SRC_ALPHA_SATURATE,
        14 => B::CONSTANT_COLOR,
        15 => B::ONE_MINUS_CONSTANT_COLOR,
        16 => B::SRC1_COLOR,
        17 => B::ONE_MINUS_SRC1_COLOR,
        18 => B::SRC1_ALPHA,
        19 => B::ONE_MINUS_SRC1_ALPHA,
        _ => B::ONE,
    }
}

fn blend_op(o: u32) -> vk::BlendOp {
    match o {
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

fn stencil_state(f: &[u32; 4], read: u8, write: u8) -> vk::StencilOpState {
    let op = |v: u32| vk::StencilOp::from_raw(v.clamp(1, 8) as i32 - 1);
    vk::StencilOpState {
        fail_op: op(f[0]),
        depth_fail_op: op(f[1]),
        pass_op: op(f[2]),
        compare_op: cmp(f[3]),
        compare_mask: read as u32,
        write_mask: write as u32,
        reference: 0,
    }
}

fn topology(t: u32) -> Option<vk::PrimitiveTopology> {
    Some(match t {
        1 => vk::PrimitiveTopology::POINT_LIST,
        2 => vk::PrimitiveTopology::LINE_LIST,
        3 => vk::PrimitiveTopology::LINE_STRIP,
        4 => vk::PrimitiveTopology::TRIANGLE_LIST,
        5 => vk::PrimitiveTopology::TRIANGLE_STRIP,
        // D3D11_PRIMITIVE_TOPOLOGY_{1..32}_CONTROL_POINT_PATCHLIST
        33..=64 => vk::PrimitiveTopology::PATCH_LIST,
        _ => return None,
    })
}

fn sampler_info(
    w: &[u32; 13],
    mirror_clamp: bool,
    aniso: Option<f32>,
) -> vk::SamplerCreateInfo<'static> {
    let f32of = |i: usize| f32::from_bits(w[i]);
    let filter = w[0];
    let anisotropic = filter & 0x7f == 0x55;
    let min = if (filter >> 4) & 1 != 0 || anisotropic {
        vk::Filter::LINEAR
    } else {
        vk::Filter::NEAREST
    };
    let mag = if (filter >> 2) & 1 != 0 || anisotropic {
        vk::Filter::LINEAR
    } else {
        vk::Filter::NEAREST
    };
    let mip = if filter & 1 != 0 || anisotropic {
        vk::SamplerMipmapMode::LINEAR
    } else {
        vk::SamplerMipmapMode::NEAREST
    };
    let addr = |m: u32| match m {
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 if mirror_clamp => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        5 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::REPEAT,
    };
    let (bc, bl) = (
        [f32of(7), f32of(8), f32of(9), f32of(10)],
        f32of(7).max(f32of(8)).max(f32of(9)),
    );
    let border = if bc[3] == 0.0 {
        vk::BorderColor::FLOAT_TRANSPARENT_BLACK
    } else if bl > 0.5 {
        vk::BorderColor::FLOAT_OPAQUE_WHITE
    } else {
        vk::BorderColor::FLOAT_OPAQUE_BLACK
    };
    let compare = filter & 0x80 != 0;
    let mut s = vk::SamplerCreateInfo::default()
        .mag_filter(mag)
        .min_filter(min)
        .mipmap_mode(mip)
        .address_mode_u(addr(w[1]))
        .address_mode_v(addr(w[2]))
        .address_mode_w(addr(w[3]))
        .mip_lod_bias(f32of(4))
        .compare_enable(compare)
        .compare_op(if compare {
            cmp(w[6])
        } else {
            vk::CompareOp::ALWAYS
        })
        .min_lod(f32of(11))
        .max_lod(f32of(12).min(1000.0))
        .border_color(border);
    if let (true, Some(max)) = (anisotropic, aniso) {
        s = s
            .anisotropy_enable(true)
            .max_anisotropy((w[5].max(1) as f32).min(max));
    }
    s
}

fn index_type(wide: bool) -> vk::IndexType {
    if wide {
        vk::IndexType::UINT32
    } else {
        vk::IndexType::UINT16
    }
}

/// Buffers that shaders read as storage can also be typed (texel) buffers or indirect arguments.
fn texel_usage(usage: vk::BufferUsageFlags) -> vk::BufferUsageFlags {
    if usage.contains(vk::BufferUsageFlags::STORAGE_BUFFER) {
        vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
    } else {
        vk::BufferUsageFlags::empty()
    }
}

/// Bytes per element of a typed buffer view of DXGI format `f`.
pub fn texel_bytes(f: u32) -> u64 {
    match f {
        1..=4 => 16,
        5..=8 => 12,
        9..=22 => 8,
        48..=58 | 85 | 86 => 2,
        60..=65 => 1,
        _ => 4,
    }
}

// ------------------------------------------------------------------------------ SPIR-V scan

/// (set, binding, Dim, arrayed) of the resources a module declares.
pub fn scan_bindings(words: &[u32]) -> Vec<(u32, u32, u32, bool)> {
    let mut set = HashMap::default();
    let mut bind = HashMap::default();
    let mut images: HashMap<u32, (u32, bool)> = HashMap::default();
    let mut ptrs: HashMap<u32, u32> = HashMap::default();
    let mut vars = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        let op = words[i] & 0xffff;
        if n == 0 || i + n > words.len() {
            break;
        }
        let w = &words[i..i + n];
        match op {
            71 if n >= 4 && w[2] == 34 => {
                set.insert(w[1], w[3]);
            }
            71 if n >= 4 && w[2] == 33 => {
                bind.insert(w[1], w[3]);
            }
            25 if n >= 9 => {
                images.insert(w[1], (if w[7] == 2 { 100 + w[3] } else { w[3] }, w[5] != 0));
            }
            32 if n >= 4 => {
                ptrs.insert(w[1], w[3]);
            }
            59 if n >= 4 && matches!(w[3], 0 | 2 | 12) => vars.push((w[2], w[1], w[3])),
            _ => {}
        }
        i += n;
    }
    let mut out = Vec::new();
    for (var, ty, class) in vars {
        if let (Some(&s), Some(&b)) = (set.get(&var), bind.get(&var)) {
            let (dim, arr) = if class == 12 {
                (255, false)
            } else {
                ptrs.get(&ty)
                    .and_then(|t| images.get(t))
                    .copied()
                    .unwrap_or((1, false))
            };
            out.push((s, b, dim, arr));
        }
    }
    out
}

// ------------------------------------------------------------------------------ renderer

type ImageKey = (u32, u32, u32, u32, u32, u32, u32, u32, u32);

struct GImg {
    key: ImageKey,
    image: vk::Image,
    memory: vk::DeviceMemory,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    uploaded: u64,
    dirty: bool,
    views: HashMap<ViewKey, vk::ImageView>,
    /// A staging texture's host-visible copy (buffer, memory, mapping, size) and the batch
    /// whose last command fills it from the image (None: not filled since the last read).
    host: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, u64)>,
    host_batch: Option<u64>,
}

type RetiredImage = (vk::Image, vk::DeviceMemory, Vec<vk::ImageView>);
type ViewKey = (i32, u32, u32, u32, u32, u32, bool);
type ComputeKey = (u64, Vec<(u32, u32, u8)>);
type ComputePipe = (
    vk::Pipeline,
    [vk::DescriptorSetLayout; 4],
    vk::PipelineLayout,
);
type GraphicsPipe = ComputePipe;
type LayoutKey = (u32, Vec<(u32, u32, u8)>);
type DummyImage = (
    vk::Image,
    vk::DeviceMemory,
    HashMap<(u32, bool), vk::ImageView>,
);

/// A buffer the GPU writes (an unordered access view was bound on it): it lives in its own
/// memory across batches, so later passes and frames read what the shaders wrote. The host copy
/// is brought up to date only when the title touches it (`buffer_to_host`).
struct GBuf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    len: usize,
    /// Host version last copied in.
    uploaded: u64,
    /// Written by the GPU since the host copy was taken.
    dirty: bool,
    /// Referenced by the batch being recorded.
    used: bool,
}

struct Retired {
    images: Vec<RetiredImage>,
}

#[derive(PartialEq, Eq)]
struct RKey {
    colors: Vec<vk::ImageView>,
    depth: vk::ImageView,
    extent: (u32, u32),
    layers: u32,
}

/// The layers an attachment view covers (as `DxRender::view` makes it): its array slices, or
/// the depth slices of a 3D texture's mip.
fn attachment_layers(v: &View) -> u32 {
    if v.dim == 5 {
        return 1;
    }
    let all = if v.tex.dim == 3 && matches!(v.dim, 1 | 2) {
        v.tex.depth_of(v.mip)
    } else {
        v.tex.image_layers()
    }
    .max(1);
    if v.layers == 0 || v.layers == u32::MAX {
        all - v.layer.min(all - 1)
    } else {
        v.layers.max(1)
    }
}

/// What one batch records into and keeps alive until the GPU finished it: two of them
/// alternate, so the CPU records a batch while the GPU runs the one before.
struct Slot {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    arena: vk::Buffer,
    _arena_mem: vk::DeviceMemory,
    arena_ptr: *mut u8,
    dpool: vk::DescriptorPool,
    /// Dedicated buffers of the batch and buffers released while it may use them.
    temps: Vec<(vk::Buffer, vk::DeviceMemory)>,
    /// Texel buffer views of the batch.
    bviews: Vec<vk::BufferView>,
    retired: Retired,
    /// Static buffer ranges released while the batch may read them.
    freed: Vec<super::dxstatic::Range>,
    /// Submitted and not yet waited for.
    pending: bool,
    /// The number of the batch it holds (`DxRender::batch` when submitted).
    no: u64,
    /// Two timestamps around the batch when profiling (null otherwise), ns per tick.
    ts: vk::QueryPool,
    ts_period: f64,
}

impl Slot {
    /// # Safety
    /// `gpu` outlives the slot.
    unsafe fn new(gpu: &Gpu) -> Result<Slot> {
        let d = &gpu.device;
        let pool = vk_try(
            "vkCreateCommandPool",
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.queue_family),
                None,
            ),
        )?;
        let cb = vk_try(
            "vkAllocateCommandBuffers",
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            ),
        )?[0];
        let fence = vk_try(
            "vkCreateFence",
            d.create_fence(&vk::FenceCreateInfo::default(), None),
        )?;
        let (arena, arena_mem, arena_ptr) = DxRender::host_buffer(
            gpu,
            ARENA,
            vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        let dpool = DxRender::make_dpool(gpu)?;
        let (ts_period, ts_bits) = gpu.timestamps();
        let ts = if profiling() && ts_bits > 0 {
            d.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )
            .unwrap_or(vk::QueryPool::null())
        } else {
            vk::QueryPool::null()
        };
        Ok(Slot {
            pool,
            cb,
            fence,
            arena,
            _arena_mem: arena_mem,
            arena_ptr,
            dpool,
            temps: Vec::new(),
            bviews: Vec::new(),
            retired: Retired { images: Vec::new() },
            freed: Vec::new(),
            pending: false,
            no: 0,
            ts,
            ts_period,
        })
    }

    /// Waits for the slot's batch if it is still running, then frees what it kept alive and
    /// makes its command buffer, arena and descriptors reusable.
    ///
    /// # Safety
    /// The slot is not being recorded into.
    unsafe fn recycle(&mut self, d: &ash::Device) {
        if self.pending {
            let t = std::time::Instant::now();
            let _ = super::device::wait_fence(d, self.fence, "a D3D11 batch");
            stats::add(&stats::WAIT_NS, t.elapsed().as_nanos() as u64);
            let _ = d.reset_fences(&[self.fence]);
            self.pending = false;
            if self.ts != vk::QueryPool::null() {
                let mut t = [0u64; 2];
                if d.get_query_pool_results(self.ts, 0, &mut t, vk::QueryResultFlags::TYPE_64)
                    .is_ok()
                {
                    let ns = t[1].saturating_sub(t[0]) as f64 * self.ts_period;
                    stats::add(&stats::GPU_NS, ns as u64);
                }
            }
        }
        let _ = d.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty());
        let _ = d.reset_descriptor_pool(self.dpool, vk::DescriptorPoolResetFlags::empty());
        for v in self.bviews.drain(..) {
            d.destroy_buffer_view(v, None);
        }
        for (b, m) in self.temps.drain(..) {
            d.destroy_buffer(b, None);
            d.free_memory(m, None);
        }
        for (img, mem, views) in self.retired.images.drain(..) {
            for v in views {
                d.destroy_image_view(v, None);
            }
            d.destroy_image(img, None);
            d.free_memory(mem, None);
        }
    }
}

pub struct DxRender {
    gpu: &'static Gpu,
    /// The batch being recorded.
    s: Slot,
    /// Batches submitted and not yet waited for, oldest first (at most `IN_FLIGHT`).
    inflight: std::collections::VecDeque<Slot>,
    /// Slots ready to record into.
    free: Vec<Slot>,
    recording: bool,
    rendering: Option<RKey>,
    /// Resources (buffer or texture ids) the unordered views of draws in the open render pass
    /// wrote: Direct3D 11 makes them visible to the next draw, a Vulkan render pass does not.
    pass_writes: Vec<usize>,
    arena_used: u64,
    placed: HashMap<(usize, u64), (vk::Buffer, u64)>,
    glayouts: HashMap<LayoutKey, ([vk::DescriptorSetLayout; 4], vk::PipelineLayout)>,
    sets_used: u32,
    draws: u32,
    images: HashMap<usize, GImg>,
    gbufs: HashMap<usize, GBuf>,
    /// The texel buffer descriptors of the draw or dispatch being recorded.
    texels: Vec<(u32, u32, vk::DescriptorType, vk::BufferView)>,
    modules: HashMap<u64, vk::ShaderModule>,
    pipes: HashMap<PipeKey, Option<GraphicsPipe>>,
    samplers: HashMap<[u32; 13], vk::Sampler>,
    compute: HashMap<ComputeKey, Option<ComputePipe>>,
    /// Zero images by (class: 0 1D, 1 2D, 2 3D; storage).
    dummies: HashMap<(u32, bool), DummyImage>,
    /// Buffers bound where the title bound nothing: zeros read by unbound views and constants
    /// (index 0) and a sink for unbound unordered views (index 1), kept apart so stray writes
    /// never show up in reads.
    dummy_bufs: [Option<(vk::Buffer, vk::DeviceMemory)>; 2],
    dummy_sampler: vk::Sampler,
    logged: std::collections::HashSet<String>,
    /// Device-local copies of the stable buffers.
    statics: super::dxstatic::Statics,
    /// Device minimum offset alignments of storage buffer and texel buffer views.
    storage_align: u64,
    texel_align: u64,
    /// The number of the batch being recorded (each flush moves to the next).
    batch: u64,
}

// SAFETY: the raw pointers (the arena's mapping) are only used under the renderer's mutex.
unsafe impl Send for DxRender {}

enum Fail {
    Flush,
    Skip(String),
}

/// Whether an allocation from a descriptor pool failed because the pool is full (a fresh
/// batch, with its own reset pool, has room).
fn pool_full(e: vk::Result) -> bool {
    matches!(
        e,
        vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL
    )
}

impl From<VkError> for Fail {
    fn from(e: VkError) -> Fail {
        Fail::Skip(e.to_string())
    }
}

type FR<T> = std::result::Result<T, Fail>;

static RENDER: Mutex<Option<DxRender>> = Mutex::new(None);

/// Runs `f` on the process's renderer (None when no Vulkan device or the renderer cannot start).
pub fn with<R>(gpu: Option<&'static Gpu>, f: impl FnOnce(&mut DxRender) -> R) -> Option<R> {
    let mut g = RENDER.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_none() {
        let gpu = gpu?;
        match DxRender::new(gpu) {
            Ok(r) => *g = Some(r),
            Err(e) => {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| eprintln!("nativ64-gpu: D3D11 renderer: {e}"));
                return None;
            }
        }
    }
    g.as_mut().map(f)
}

/// The renderer if it exists already (no device is opened).
pub fn existing<R>(f: impl FnOnce(&mut DxRender) -> R) -> Option<R> {
    RENDER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .map(f)
}

impl DxRender {
    fn new(gpu: &'static Gpu) -> Result<DxRender> {
        let d = &gpu.device;
        // SAFETY: handles are owned by the renderer, which lives for the process.
        unsafe {
            let slot = Slot::new(gpu)?;
            let free = vec![Slot::new(gpu)?];
            let dummy_sampler = vk_try(
                "vkCreateSampler",
                d.create_sampler(
                    &sampler_info(
                        &[0, 3, 3, 3, 0, 1, 1, 0, 0, 0, 0, 0, 0f32.to_bits()],
                        false,
                        None,
                    ),
                    None,
                ),
            )?;
            // SAFETY: a query on the device's physical device.
            let limits = gpu.instance.get_physical_device_properties(gpu.phys).limits;
            Ok(DxRender {
                gpu,
                s: slot,
                inflight: std::collections::VecDeque::new(),
                free,
                recording: false,
                rendering: None,
                pass_writes: Vec::new(),
                arena_used: 0,
                placed: HashMap::default(),
                glayouts: HashMap::default(),
                sets_used: 0,
                draws: 0,
                images: HashMap::default(),
                gbufs: HashMap::default(),
                texels: Vec::new(),
                modules: HashMap::default(),
                pipes: HashMap::default(),
                samplers: HashMap::default(),
                compute: HashMap::default(),
                dummies: HashMap::default(),
                dummy_bufs: [None, None],
                dummy_sampler,
                logged: Default::default(),
                statics: super::dxstatic::Statics::new(),
                storage_align: limits.min_storage_buffer_offset_alignment.max(1),
                texel_align: limits.min_texel_buffer_offset_alignment.max(1),
                batch: 0,
            })
        }
    }

    unsafe fn make_dpool(gpu: &Gpu) -> Result<vk::DescriptorPool> {
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: MAX_DRAWS * N_CB,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: MAX_DRAWS * N_TEX,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: MAX_DRAWS * N_SMP,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: MAX_DRAWS * 8,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: MAX_DRAWS * 144,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                descriptor_count: MAX_DRAWS * 16,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                descriptor_count: MAX_DRAWS * 8,
            },
        ];
        vk_try(
            "vkCreateDescriptorPool",
            gpu.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(MAX_DRAWS * 4)
                    .pool_sizes(&sizes),
                None,
            ),
        )
    }

    unsafe fn host_buffer(
        gpu: &Gpu,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8)> {
        let d = &gpu.device;
        let buf = vk_try(
            "vkCreateBuffer",
            d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage | vk::BufferUsageFlags::TRANSFER_DST | texel_usage(usage)),
                None,
            ),
        )?;
        let req = d.get_buffer_memory_requirements(buf);
        let flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(ty) = gpu.memory_type(req.memory_type_bits, flags) else {
            d.destroy_buffer(buf, None);
            return Err(VkError::NoMemoryType);
        };
        let mem = match d.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ty),
            None,
        ) {
            Ok(m) => m,
            Err(e) => {
                d.destroy_buffer(buf, None);
                return Err(VkError::Vk("vkAllocateMemory", e));
            }
        };
        let ptr = match d
            .bind_buffer_memory(buf, mem, 0)
            .and_then(|_| d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()))
        {
            Ok(p) => p as *mut u8,
            Err(e) => {
                d.free_memory(mem, None);
                d.destroy_buffer(buf, None);
                return Err(VkError::Vk("vkMapMemory", e));
            }
        };
        Ok((buf, mem, ptr))
    }

    fn note(&mut self, what: String) {
        if self.logged.insert(what.clone()) {
            eprintln!("nativ64-gpu: D3D11 renderer: {what}");
        }
    }

    // -------------------------------------------------------------------------- batch

    fn begin(&mut self) -> Result<()> {
        if self.recording {
            return Ok(());
        }
        let d = &self.gpu.device;
        // SAFETY: the pool's previous work finished (slots are recycled after their fence).
        unsafe {
            vk_try(
                "vkBeginCommandBuffer",
                d.begin_command_buffer(
                    self.s.cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                ),
            )?;
            if self.s.ts != vk::QueryPool::null() {
                d.cmd_reset_query_pool(self.s.cb, self.s.ts, 0, 2);
                d.cmd_write_timestamp(self.s.cb, vk::PipelineStageFlags::TOP_OF_PIPE, self.s.ts, 0);
            }
        }
        self.recording = true;
        Ok(())
    }

    fn barrier(&self) {
        let m = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        // SAFETY: recording.
        unsafe {
            self.gpu.device.cmd_pipeline_barrier2(
                self.s.cb,
                &vk::DependencyInfo::default().memory_barriers(&m),
            );
        }
    }

    fn end_render(&mut self) {
        self.pass_writes.clear();
        if self.rendering.take().is_some() {
            // SAFETY: rendering was begun on this command buffer.
            unsafe { self.gpu.device.cmd_end_rendering(self.s.cb) };
            self.barrier();
        }
    }

    /// Submits the batch without waiting for it, then records the next one into the other
    /// slot (after waiting for the batch that used it before). The GPU runs a batch while the
    /// CPU records the next; `finish` also waits for the last one.
    pub fn flush(&mut self) {
        // Nothing recorded uses a resident buffer past this point.
        for g in self.gbufs.values_mut() {
            g.used = false;
        }
        if !self.recording {
            return;
        }
        self.end_render();
        if std::env::var_os("NATIV64_D3D11_LOG").is_some() {
            eprintln!(
                "nativ64-gpu: D3D11 flush: {} draws, arena {} KiB",
                self.draws,
                self.arena_used >> 10
            );
        }
        let d = &self.gpu.device;
        // SAFETY: the command buffer is recording; the fence is unsignalled.
        unsafe {
            // What the shaders wrote into resident buffers becomes visible to host reads.
            let m = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(
                self.s.cb,
                &vk::DependencyInfo::default().memory_barriers(&m),
            );
            if self.s.ts != vk::QueryPool::null() {
                d.cmd_write_timestamp(
                    self.s.cb,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.s.ts,
                    1,
                );
            }
            if let Err(e) = d.end_command_buffer(self.s.cb) {
                self.note(format!("vkEndCommandBuffer: {e}"));
            } else {
                let cbs = [self.s.cb];
                let sub = [vk::SubmitInfo::default().command_buffers(&cbs)];
                let q = self.gpu.queue.lock().unwrap();
                match d.queue_submit(*q, &sub, self.s.fence) {
                    Ok(()) => {
                        drop(q);
                        stats::add(&stats::FLUSHES, 1);
                        self.s.pending = true;
                        self.s.no = self.batch;
                    }
                    Err(e) => {
                        drop(q);
                        self.note(format!("vkQueueSubmit: {e}"));
                    }
                }
            }
        }
        // The next slot: a free one, a new one while fewer than `IN_FLIGHT` run, else the
        // oldest batch's once it finished.
        let next = match self.free.pop() {
            Some(n) => Some(n),
            // SAFETY: `gpu` lives for the process.
            None if self.inflight.len() < IN_FLIGHT => unsafe { Slot::new(self.gpu) }.ok(),
            None => None,
        };
        let next = match next {
            Some(n) => n,
            None => {
                let mut old = self.inflight.pop_front().unwrap();
                let no = old.no;
                // SAFETY: a submitted slot, not recorded into.
                unsafe { old.recycle(&self.gpu.device) };
                self.gpu.note_done(no);
                for r in old.freed.drain(..) {
                    self.statics.release(self.gpu, r);
                }
                old
            }
        };
        let done = std::mem::replace(&mut self.s, next);
        if done.pending {
            self.inflight.push_back(done);
        } else {
            // SAFETY: not submitted (the submission failed): nothing runs on it.
            let mut done = done;
            unsafe { done.recycle(&self.gpu.device) };
            self.free.push(done);
        }
        self.batch += 1;
        self.gpu.note_recording(self.batch);
        self.recording = false;
        self.arena_used = 0;
        self.placed.clear();
        self.sets_used = 0;
        self.draws = 0;
    }

    /// `flush`, then waits until the GPU finished every batch (before the host reads what
    /// shaders wrote, or writes memory a batch may still read).
    pub fn finish(&mut self) {
        self.flush();
        self.wait_all();
    }

    /// Waits for every submitted batch.
    fn wait_all(&mut self) {
        self.wait_through(u64::MAX);
    }

    /// Waits for the submitted batches numbered `n` or less (the GPU runs them in order).
    fn wait_through(&mut self, n: u64) {
        while self.inflight.front().is_some_and(|f| f.no <= n) {
            let mut f = self.inflight.pop_front().unwrap();
            let no = f.no;
            // SAFETY: a submitted slot, not recorded into.
            unsafe { f.recycle(&self.gpu.device) };
            self.gpu.note_done(no);
            for r in f.freed.drain(..) {
                self.statics.release(self.gpu, r);
            }
            self.free.push(f);
        }
    }

    /// Whether every submitted batch finished.
    fn all_done(&self) -> bool {
        self.inflight.back().is_none_or(|b| {
            // SAFETY: a status query on our fence.
            (unsafe { self.gpu.device.get_fence_status(b.fence) }) == Ok(true)
        })
    }

    /// Makes `b` a resident buffer (it is about to be written by a shader).
    fn make_resident(&mut self, b: &BufSrc) -> FR<()> {
        if b.len == 0 {
            return Ok(());
        }
        if let Some(g) = self.gbufs.get(&b.id) {
            if g.len == b.len {
                return Ok(());
            }
            let g = self.gbufs.remove(&b.id).unwrap();
            self.s.temps.push((g.buffer, g.memory));
        }
        // SAFETY: a host-visible buffer owned by the map entry until `forget_buffer`.
        let (buffer, memory, ptr) = unsafe {
            Self::host_buffer(
                self.gpu,
                b.len.next_multiple_of(16) as u64,
                vk::BufferUsageFlags::VERTEX_BUFFER
                    | vk::BufferUsageFlags::INDEX_BUFFER
                    | vk::BufferUsageFlags::UNIFORM_BUFFER
                    | vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC,
            )?
        };
        // SAFETY: the mapping holds `len` bytes; the source is the title's live storage.
        unsafe {
            if b.data.is_null() {
                std::ptr::write_bytes(ptr, 0, b.len);
            } else {
                std::ptr::copy_nonoverlapping(b.data, ptr, b.len);
            }
        }
        self.gbufs.insert(
            b.id,
            GBuf {
                buffer,
                memory,
                ptr,
                len: b.len,
                uploaded: b.ver,
                dirty: false,
                used: false,
            },
        );
        Ok(())
    }

    /// Copies bytes `src_off..src_off + len` of buffer `src` to `dst_off` in `dst` on the GPU
    /// when shaders wrote `src` since the host last read it (else the host copies serve and
    /// this returns false). `dst` becomes resident; its host copy is read back when the title
    /// reads it, so a `Map` with `DO_NOT_WAIT` can see whether the copy finished
    /// (`buffer_ready`) instead of waiting at the copy.
    pub fn copy_buffer(
        &mut self,
        src: &BufSrc,
        dst: &BufSrc,
        src_off: u64,
        dst_off: u64,
        len: u64,
    ) -> bool {
        if !self.buffer_dirty(src.id) || dst.len == 0 {
            return false;
        }
        let len = len
            .min((src.len as u64).saturating_sub(src_off))
            .min((dst.len as u64).saturating_sub(dst_off));
        if len == 0 {
            return true;
        }
        for _ in 0..3 {
            let r: FR<_> = (|| {
                self.make_resident(dst)?;
                let s = self.place(src, 16)?;
                let d = self.place(dst, 16)?;
                Ok((s, d))
            })();
            match r {
                Ok(((sb, so), (db, d0))) => {
                    if self.begin().is_err() {
                        return false;
                    }
                    self.end_render();
                    self.barrier();
                    // SAFETY: recording outside rendering; both ranges lie in their buffers.
                    unsafe {
                        self.gpu.device.cmd_copy_buffer(
                            self.s.cb,
                            sb,
                            db,
                            &[vk::BufferCopy {
                                src_offset: so + src_off,
                                dst_offset: d0 + dst_off,
                                size: len,
                            }],
                        );
                    }
                    self.barrier();
                    if let Some(g) = self.gbufs.get_mut(&dst.id) {
                        g.dirty = true;
                    }
                    return true;
                }
                Err(Fail::Flush) => self.flush(),
                Err(Fail::Skip(_)) => return false,
            }
        }
        false
    }

    /// Whether the GPU finished writing buffer `id` (a `Map` may read it without waiting).
    /// A batch still being recorded that writes it is submitted.
    pub fn buffer_ready(&mut self, id: usize) -> bool {
        if !self.buffer_dirty(id) {
            return true;
        }
        if self.gbufs.get(&id).is_some_and(|g| g.used) {
            self.flush();
            return false;
        }
        self.all_done()
    }

    /// Marks the resident buffers among `binds` as written by the GPU.
    fn wrote(&mut self, binds: &[(u32, Bind)]) {
        for (_, r) in binds {
            if let Bind::Buf(s) = r {
                if let Some(g) = self.gbufs.get_mut(&s.id) {
                    g.dirty = true;
                }
            }
        }
    }

    /// Whether the GPU wrote the buffer since the host copy was taken.
    pub fn buffer_dirty(&self, id: usize) -> bool {
        self.gbufs.get(&id).is_some_and(|g| g.dirty)
    }

    /// Copies what the GPU wrote into the host copy `dst` (after finishing the batch that wrote
    /// it); the host copy is then current, `ver` its version.
    pub fn buffer_to_host(&mut self, id: usize, ver: u64, dst: &mut [u8], site: &str) {
        if !self.buffer_dirty(id) {
            return;
        }
        let t0 = std::time::Instant::now();
        if self.gbufs.get(&id).is_some_and(|g| g.used) {
            self.flush();
        }
        self.wait_all();
        stats::add(&stats::READBACKS, 1);
        if profiling() {
            let ns = t0.elapsed().as_nanos() as u64;
            stats::add(&stats::READ_WAIT_NS, ns);
            stats::read_back(format!("{site}: {}-byte buffer", dst.len()), ns);
        }
        let g = self.gbufs.get_mut(&id).unwrap();
        let n = g.len.min(dst.len());
        // SAFETY: the batch that wrote it finished (wait_all above); the mapping holds `len` bytes.
        unsafe { std::ptr::copy_nonoverlapping(g.ptr, dst.as_mut_ptr(), n) };
        g.dirty = false;
        g.uploaded = ver;
    }

    /// Forgets a buffer the title released.
    pub fn forget_buffer(&mut self, id: usize) {
        if let Some(e) = self.statics.entries.remove(&id) {
            // Released once the batches that may read it are done.
            self.s.freed.push(e.range);
        }
        if let Some(g) = self.gbufs.remove(&id) {
            if self.recording || !self.inflight.is_empty() {
                self.s.temps.push((g.buffer, g.memory));
            } else {
                // SAFETY: no batch is recorded or in flight.
                unsafe {
                    self.gpu.device.destroy_buffer(g.buffer, None);
                    self.gpu.device.free_memory(g.memory, None);
                }
            }
        }
    }

    /// A stable buffer's device-local copy, uploaded first when the host version changed
    /// since (staged through the batch's arena, copied by the GPU in command order: draws
    /// recorded before still read the old bytes).
    fn place_static(&mut self, b: &BufSrc) -> FR<(vk::Buffer, u64)> {
        let len = b.len as u64;
        let have = self.statics.entries.get(&b.id).copied();
        if let Some(e) = have {
            if e.ver == b.ver && e.range.len >= len {
                return Ok((self.statics.buffer(e.range.block), e.range.offset));
            }
        }
        let (src, src_off) = self.place(
            &BufSrc {
                stable: false,
                ..*b
            },
            16,
        )?;
        let range = match have {
            Some(e) if e.range.len >= len => e.range,
            _ => {
                let r = self
                    .statics
                    .alloc(self.gpu, len)
                    .map_err(|e| Fail::Skip(format!("static buffer: {e}")))?;
                if let Some(e) = have {
                    self.s.freed.push(e.range);
                }
                r
            }
        };
        self.statics
            .entries
            .insert(b.id, super::dxstatic::Entry { range, ver: b.ver });
        let dst = self.statics.buffer(range.block);
        self.begin()?;
        self.end_render();
        self.barrier();
        // SAFETY: recording outside rendering; both ranges hold `len` bytes.
        unsafe {
            self.gpu.device.cmd_copy_buffer(
                self.s.cb,
                src,
                dst,
                &[vk::BufferCopy {
                    src_offset: src_off,
                    dst_offset: range.offset,
                    size: len,
                }],
            );
        }
        self.barrier();
        stats::add(&stats::STATIC_UPLOADS, 1);
        Ok((dst, range.offset))
    }

    /// Where a copy of the buffer's bytes sits for this batch (a resident buffer: itself, after
    /// taking in what the host changed since).
    fn place(&mut self, b: &BufSrc, align: u64) -> FR<(vk::Buffer, u64)> {
        let stale = |g: &GBuf| g.uploaded != b.ver && !b.data.is_null();
        if !self.inflight.is_empty() && self.gbufs.get(&b.id).is_some_and(|g| stale(g) && !g.used) {
            // The host bytes change and the batch submitted last may still read the old ones.
            self.wait_all();
        }
        if let Some(g) = self.gbufs.get_mut(&b.id) {
            if stale(g) {
                if g.used {
                    // Commands recorded earlier must still see the old bytes.
                    return Err(Fail::Flush);
                }
                // SAFETY: no recorded command uses it; both hold at least the copied bytes.
                unsafe { std::ptr::copy_nonoverlapping(b.data, g.ptr, g.len.min(b.len)) };
                stats::add(&stats::BUF_BYTES, g.len.min(b.len) as u64);
                g.uploaded = b.ver;
                g.dirty = false;
            }
            g.used = true;
            return Ok((g.buffer, 0));
        }
        if b.stable && !b.data.is_null() && b.len >= STATIC_MIN {
            return self.place_static(b);
        }
        if let Some(&p) = self.placed.get(&(b.id, b.ver)) {
            return Ok(p);
        }
        let len = b.len.max(16) as u64;
        stats::add(&stats::BUF_BYTES, b.len as u64);
        let loc = if len > ARENA / 4 {
            // SAFETY: a dedicated buffer, freed with the batch.
            let (buf, mem, ptr) = unsafe {
                Self::host_buffer(
                    self.gpu,
                    len,
                    vk::BufferUsageFlags::VERTEX_BUFFER
                        | vk::BufferUsageFlags::INDEX_BUFFER
                        | vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::UNIFORM_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC,
                )?
            };
            // SAFETY: within the new mapping; the source is the title's live storage.
            unsafe { std::ptr::copy_nonoverlapping(b.data, ptr, b.len) };
            self.s.temps.push((buf, mem));
            (buf, 0)
        } else {
            let off = self.arena_used.next_multiple_of(align.max(256));
            if off + len > ARENA {
                return Err(Fail::Flush);
            }
            // SAFETY: within the arena mapping.
            unsafe {
                std::ptr::copy_nonoverlapping(b.data, self.s.arena_ptr.add(off as usize), b.len)
            };
            self.arena_used = off + len;
            (self.s.arena, off)
        };
        self.placed.insert((b.id, b.ver), loc);
        Ok(loc)
    }

    // -------------------------------------------------------------------------- images

    fn pick_depth(&self, f: u32) -> vk::Format {
        let want: &[vk::Format] = match f {
            19..=22 => &[vk::Format::D32_SFLOAT_S8_UINT],
            39..=41 => &[vk::Format::D32_SFLOAT],
            53..=56 => &[vk::Format::D16_UNORM],
            _ => &[
                vk::Format::D24_UNORM_S8_UINT,
                vk::Format::D32_SFLOAT_S8_UINT,
            ],
        };
        for &w in want {
            // SAFETY: plain query.
            let p = unsafe {
                self.gpu
                    .instance
                    .get_physical_device_format_properties(self.gpu.phys, w)
            };
            if p.optimal_tiling_features
                .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
            {
                return w;
            }
        }
        vk::Format::D32_SFLOAT
    }

    pub fn depth_vk_format(&self, f: u32) -> i32 {
        self.pick_depth(f).as_raw()
    }

    fn ensure_image(&mut self, t: &TexSrc) -> FR<()> {
        let depth = t.bind & 0x40 != 0 && is_depth_format(t.format);
        let key = t.key();
        if let Some(g) = self.images.get(&t.id) {
            if g.key == key {
                return Ok(());
            }
            let g = self.images.remove(&t.id).unwrap();
            self.retire(g);
        }
        let format = if depth {
            self.pick_depth(t.format)
        } else {
            vk_format(t.format).ok_or_else(|| Fail::Skip(format!("texture format {}", t.format)))?
        };
        if is_compressed(t.format) && !self.gpu.caps.bc {
            return Err(Fail::Skip("block-compressed textures".into()));
        }
        let aspect = aspect_of(format);
        let mut usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        if t.bind & 0x80 != 0 && !depth && !is_compressed(t.format) {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        if depth {
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else if !is_compressed(t.format) {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        let mut flags = vk::ImageCreateFlags::empty();
        if !depth {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
        }
        let image_type = match t.dim {
            1 => vk::ImageType::TYPE_1D,
            3 => vk::ImageType::TYPE_3D,
            _ => vk::ImageType::TYPE_2D,
        };
        if t.misc & 4 != 0 && t.dim == 2 {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if t.dim == 3 && usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
            // Render target views draw into depth slices as 2D layers.
            flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }
        let mips = t.mip_count();
        let d = &self.gpu.device;
        // SAFETY: the objects are owned by `GImg`, destroyed on every error path here.
        let (image, memory) = unsafe {
            let image = vk_try(
                "vkCreateImage",
                d.create_image(
                    &vk::ImageCreateInfo::default()
                        .flags(flags)
                        .image_type(image_type)
                        .format(format)
                        .extent(vk::Extent3D {
                            width: t.w,
                            height: if t.dim == 1 { 1 } else { t.h },
                            depth: t.depth_of(0),
                        })
                        .mip_levels(mips)
                        .array_layers(t.image_layers())
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(usage)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                ),
            )?;
            let req = d.get_image_memory_requirements(image);
            let Some(ty) = self
                .gpu
                .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            else {
                d.destroy_image(image, None);
                return Err(VkError::NoMemoryType.into());
            };
            let mem = match d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty),
                None,
            ) {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_image(image, None);
                    return Err(VkError::Vk("vkAllocateMemory", e).into());
                }
            };
            if let Err(e) = d.bind_image_memory(image, mem, 0) {
                d.free_memory(mem, None);
                d.destroy_image(image, None);
                return Err(VkError::Vk("vkBindImageMemory", e).into());
            }
            (image, mem)
        };
        self.begin()?;
        self.end_render();
        let b = [vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .level_count(mips)
                    .layer_count(t.image_layers()),
            )];
        // SAFETY: recording.
        unsafe {
            d.cmd_pipeline_barrier2(
                self.s.cb,
                &vk::DependencyInfo::default().image_memory_barriers(&b),
            );
        }
        self.images.insert(
            t.id,
            GImg {
                key,
                image,
                memory,
                format,
                aspect,
                uploaded: u64::MAX,
                dirty: false,
                views: HashMap::default(),
                host: None,
                host_batch: None,
            },
        );
        Ok(())
    }

    /// Copies the host bytes into the image when the title changed them since.
    fn upload(&mut self, t: &TexSrc) -> FR<()> {
        self.ensure_image(t)?;
        let g = self.images.get(&t.id).unwrap();
        if g.uploaded == t.ver
            || t.len == 0
            || t.data.is_null()
            || g.aspect != vk::ImageAspectFlags::COLOR
        {
            return Ok(());
        }
        let Some(first) = t.subs.first() else {
            return Ok(());
        };
        let bw = if is_compressed(t.format) { 4 } else { 1 };
        let texel = (first.1 / t.w.div_ceil(bw).max(1)).max(1);
        let (image, aspect) = (g.image, g.aspect);
        let (buf, base) = self.place(
            &BufSrc {
                id: t.id,
                ver: t.ver,
                data: t.data,
                len: t.len,
                fmt: 0,
                view: (0, 0),
                stable: false,
            },
            texel.max(4) as u64,
        )?;
        self.begin()?;
        self.end_render();
        let regions = t.regions(base, aspect).unwrap_or_default();
        stats::add(&stats::TEX_BYTES, t.len as u64);
        // SAFETY: recording; the regions lie inside the placed copy.
        unsafe {
            self.gpu.device.cmd_copy_buffer_to_image(
                self.s.cb,
                buf,
                image,
                vk::ImageLayout::GENERAL,
                &regions,
            );
        }
        self.barrier();
        let g = self.images.get_mut(&t.id).unwrap();
        g.uploaded = t.ver;
        g.dirty = false;
        Ok(())
    }

    fn view(&mut self, v: &View, attachment: bool) -> FR<(vk::ImageView, vk::Image, u32, u32)> {
        self.upload(&v.tex)?;
        let g = self.images.get_mut(&v.tex.id).unwrap();
        let depth = g.aspect != vk::ImageAspectFlags::COLOR;
        let fmt = if depth {
            g.format
        } else {
            vk_format(v.fmt).ok_or_else(|| Fail::Skip(format!("view format {}", v.fmt)))?
        };
        let mips = v.tex.mip_count();
        let mip_n = if v.mips == 0 || v.mips == u32::MAX {
            mips - v.mip.min(mips - 1)
        } else {
            v.mips
        };
        // A 2D view of a 3D texture (a render target) sees the slices of its mip as layers.
        let slices_as_layers = v.tex.dim == 3 && matches!(v.dim, 1 | 2);
        let all_layers = if slices_as_layers {
            v.tex.depth_of(v.mip)
        } else {
            v.tex.image_layers()
        };
        let mut layer_n = if v.layers == 0 || v.layers == u32::MAX {
            all_layers - v.layer.min(all_layers - 1)
        } else {
            v.layers
        };
        let mut mip_n = mip_n;
        let mut base_layer = v.layer;
        let ty = match v.dim {
            _ if slices_as_layers => {
                mip_n = 1;
                if layer_n > 1 {
                    vk::ImageViewType::TYPE_2D_ARRAY
                } else {
                    vk::ImageViewType::TYPE_2D
                }
            }
            2 => vk::ImageViewType::TYPE_2D_ARRAY,
            3 => vk::ImageViewType::CUBE,
            4 => vk::ImageViewType::CUBE_ARRAY,
            5 => {
                (base_layer, layer_n) = (0, 1);
                vk::ImageViewType::TYPE_3D
            }
            6 => vk::ImageViewType::TYPE_1D,
            7 => vk::ImageViewType::TYPE_1D_ARRAY,
            _ => vk::ImageViewType::TYPE_2D,
        };
        // X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT: the stencil of a depth-stencil texture.
        let stencil = depth && !attachment && matches!(v.fmt, 22 | 47);
        let key = (
            fmt.as_raw()
                + if v.fmt == 65 { 1 << 20 } else { 0 }
                + if stencil { 2 << 20 } else { 0 },
            v.dim,
            v.mip,
            mip_n,
            base_layer,
            layer_n,
            attachment,
        );
        let (w, h) = ((v.tex.w >> v.mip).max(1), (v.tex.h >> v.mip).max(1));
        if let Some(&iv) = g.views.get(&key) {
            return Ok((iv, g.image, w, h));
        }
        let aspect = if stencil && g.aspect.contains(vk::ImageAspectFlags::STENCIL) {
            vk::ImageAspectFlags::STENCIL
        } else if depth && !attachment {
            vk::ImageAspectFlags::DEPTH
        } else {
            g.aspect
        };
        // A8_UNORM samples as (0, 0, 0, a); it is stored as R8.
        let swizzle = if v.fmt == 65 && !attachment {
            vk::ComponentMapping {
                r: vk::ComponentSwizzle::ZERO,
                g: vk::ComponentSwizzle::ZERO,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::R,
            }
        } else if aspect == vk::ImageAspectFlags::STENCIL {
            // Direct3D reads the stencil in G; a Vulkan stencil view gives it in R.
            vk::ComponentMapping {
                r: vk::ComponentSwizzle::ZERO,
                g: vk::ComponentSwizzle::R,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::ONE,
            }
        } else {
            vk::ComponentMapping::default()
        };
        // SAFETY: a view of this image.
        let iv = unsafe {
            vk_try(
                "vkCreateImageView",
                self.gpu.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(g.image)
                        .view_type(ty)
                        .format(fmt)
                        .components(swizzle)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(aspect)
                                .base_mip_level(v.mip)
                                .level_count(mip_n)
                                .base_array_layer(base_layer)
                                .layer_count(layer_n),
                        ),
                    None,
                ),
            )?
        };
        g.views.insert(key, iv);
        Ok((iv, g.image, w, h))
    }

    /// Forgets a texture the title released.
    pub fn forget_texture(&mut self, id: usize) {
        if let Some(g) = self.images.remove(&id) {
            self.retire(g);
        }
    }

    /// Frees an image (and its host copy) once the batches that may use it are done.
    fn retire(&mut self, g: GImg) {
        if let Some((b, m, _, _)) = g.host {
            self.s.temps.push((b, m));
        }
        self.s
            .retired
            .images
            .push((g.image, g.memory, g.views.into_values().collect()));
    }

    /// The batch that holds every command recorded so far (None: none was).
    pub fn work_point(&self) -> Option<u64> {
        if self.recording {
            Some(self.batch)
        } else {
            self.batch.checked_sub(1)
        }
    }

    /// Whether batch `n` finished; `submit`: a batch still being recorded is sent first.
    pub fn point_done(&mut self, n: u64, submit: bool) -> bool {
        if n >= self.batch && submit {
            self.flush();
        }
        self.batch_done(n)
    }

    /// Whether batch `n` finished (a batch still being recorded did not).
    fn batch_done(&mut self, n: u64) -> bool {
        if n >= self.batch {
            return false;
        }
        match self.inflight.iter().find(|s| s.no == n) {
            // SAFETY: a status query on our fence.
            Some(s) => (unsafe { self.gpu.device.get_fence_status(s.fence) }) == Ok(true),
            None => true,
        }
    }

    /// Waits until batch `n` finished (submitting it first if it is being recorded).
    fn wait_batch(&mut self, n: u64) {
        if n >= self.batch {
            self.flush();
        }
        self.wait_through(n);
    }

    /// After a copy into staging texture `t` (bound nowhere): its bytes go on to a host-visible
    /// buffer in the same batch, so the title's `Map` reads them as soon as the batch is done
    /// instead of submitting a read-back of its own.
    fn stage_to_host(&mut self, t: &TexSrc) {
        let Some(g) = self.images.get(&t.id) else {
            return;
        };
        if t.bind != 0 || g.aspect != vk::ImageAspectFlags::COLOR || t.len == 0 {
            return;
        }
        let size = (t.len as u64).max(16);
        let Some(regions) = t.regions(0, g.aspect) else {
            return;
        };
        let image = g.image;
        let host = match g.host {
            Some(h) if h.3 >= size => h,
            old => {
                // SAFETY: a host-visible buffer owned by the image entry from now on.
                let Ok((b, m, ptr)) = (unsafe {
                    Self::host_buffer(self.gpu, size, vk::BufferUsageFlags::TRANSFER_DST)
                }) else {
                    return;
                };
                if let Some((ob, om, _, _)) = old {
                    self.s.temps.push((ob, om));
                }
                (b, m, ptr, size)
            }
        };
        // SAFETY: recording outside rendering (the copy before ended it); the regions lie in
        // the buffer, which holds the whole host layout.
        unsafe {
            self.gpu.device.cmd_copy_image_to_buffer(
                self.s.cb,
                image,
                vk::ImageLayout::GENERAL,
                host.0,
                &regions,
            );
        }
        self.barrier();
        let batch = self.batch;
        let g = self.images.get_mut(&t.id).unwrap();
        g.host = Some(host);
        g.host_batch = Some(batch);
    }

    /// Whether a `Map` of texture `id` can read it without waiting for the GPU. A copy still
    /// being recorded is submitted.
    pub fn texture_ready(&mut self, id: usize) -> bool {
        let Some(g) = self.images.get(&id) else {
            return true;
        };
        if !g.dirty {
            return true;
        }
        match g.host_batch {
            Some(n) => {
                if n >= self.batch {
                    self.flush();
                    return false;
                }
                self.batch_done(n)
            }
            None => true,
        }
    }

    /// `CopyResource` / `CopySubresourceRegion` between two textures, on the GPU, when the
    /// source has a device image (else the host copies serve and this returns false). `region`:
    /// source and destination subresources (array slice major, as D3D11 numbers them), the
    /// destination texel and the source box (`[left, top, front, right, bottom, back]`, clamped);
    /// None copies every subresource. The destination's host copy is then stale (read back
    /// when the title reads it).
    pub fn copy_texture(
        &mut self,
        src: &TexSrc,
        dst: &TexSrc,
        region: Option<(u32, u32, [u32; 3], [u32; 6])>,
    ) -> bool {
        if !self.images.contains_key(&src.id) {
            return false;
        }
        for t in [src, dst] {
            let mut done = false;
            for _ in 0..2 {
                match self.upload(t) {
                    Ok(()) => {
                        done = true;
                        break;
                    }
                    Err(Fail::Flush) => self.flush(),
                    Err(Fail::Skip(_)) => return false,
                }
            }
            if !done {
                return false;
            }
        }
        let (Some(s), Some(d)) = (self.images.get(&src.id), self.images.get(&dst.id)) else {
            return false;
        };
        if s.aspect != d.aspect || is_compressed(src.format) != is_compressed(dst.format) {
            return false;
        }
        let (si, di, aspect) = (s.image, d.image, s.aspect);
        let bw = if is_compressed(src.format) { 4 } else { 1 };
        let layers = |t: &TexSrc, l: u32| {
            vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect)
                .mip_level(l % t.mip_count())
                .base_array_layer(l / t.mip_count())
                .layer_count(1)
        };
        let mut regions = Vec::new();
        match region {
            None => {
                let mips = src.mip_count().min(dst.mip_count());
                let n = src.image_layers().min(dst.image_layers());
                for m in 0..mips {
                    regions.push(
                        vk::ImageCopy::default()
                            .src_subresource(
                                vk::ImageSubresourceLayers::default()
                                    .aspect_mask(aspect)
                                    .mip_level(m)
                                    .layer_count(n),
                            )
                            .dst_subresource(
                                vk::ImageSubresourceLayers::default()
                                    .aspect_mask(aspect)
                                    .mip_level(m)
                                    .layer_count(n),
                            )
                            .extent(vk::Extent3D {
                                width: (src.w >> m).max(1).min((dst.w >> m).max(1)),
                                height: (src.h >> m).max(1).min((dst.h >> m).max(1)),
                                depth: src.depth_of(m).min(dst.depth_of(m)),
                            }),
                    );
                }
            }
            Some((ss, ds, at, b)) => {
                let (sl, dl) = (layers(src, ss), layers(dst, ds));
                if sl.base_array_layer >= src.image_layers()
                    || dl.base_array_layer >= dst.image_layers()
                {
                    return false;
                }
                let (sm, dm) = (sl.mip_level, dl.mip_level);
                let (sw, sh, sd) = ((src.w >> sm).max(1), (src.h >> sm).max(1), src.depth_of(sm));
                let (dw, dh, dd) = ((dst.w >> dm).max(1), (dst.h >> dm).max(1), dst.depth_of(dm));
                let (x0, y0, z0) = (b[0].min(sw), b[1].min(sh), b[2].min(sd));
                let (x1, y1, z1) = (b[3].min(sw), b[4].min(sh), b[5].min(sd));
                let (dx, dy, dz) = (at[0].min(dw), at[1].min(dh), at[2].min(dd));
                let w = (x1.saturating_sub(x0)).min(dw - dx);
                let h = (y1.saturating_sub(y0)).min(dh - dy);
                let dpt = (z1.saturating_sub(z0)).min(dd - dz);
                if w == 0 || h == 0 || dpt == 0 || x0 % bw != 0 || y0 % bw != 0 {
                    return w == 0 || h == 0 || dpt == 0;
                }
                regions.push(
                    vk::ImageCopy::default()
                        .src_subresource(sl)
                        .src_offset(vk::Offset3D {
                            x: x0 as i32,
                            y: y0 as i32,
                            z: z0 as i32,
                        })
                        .dst_subresource(dl)
                        .dst_offset(vk::Offset3D {
                            x: dx as i32,
                            y: dy as i32,
                            z: dz as i32,
                        })
                        .extent(vk::Extent3D {
                            width: w,
                            height: h,
                            depth: dpt,
                        }),
                );
            }
        }
        if self.begin().is_err() {
            return false;
        }
        self.end_render();
        self.barrier();
        // SAFETY: recording outside rendering; both images are in GENERAL layout and the
        // regions lie inside them.
        unsafe {
            self.gpu.device.cmd_copy_image(
                self.s.cb,
                si,
                vk::ImageLayout::GENERAL,
                di,
                vk::ImageLayout::GENERAL,
                &regions,
            );
        }
        self.barrier();
        if let Some(g) = self.images.get_mut(&dst.id) {
            g.dirty = true;
            g.host_batch = None;
        }
        self.stage_to_host(dst);
        true
    }

    /// `GenerateMips`: each mip of the view after its first becomes a linear downscale of the
    /// one before, on the GPU (every layer of the view). False when the texture has no
    /// colour image here.
    pub fn generate_mips(&mut self, v: &View) -> bool {
        for _ in 0..2 {
            match self.upload(&v.tex) {
                Ok(()) => break,
                Err(Fail::Flush) => self.flush(),
                Err(Fail::Skip(_)) => return false,
            }
        }
        let Some(g) = self.images.get(&v.tex.id) else {
            return false;
        };
        let (image, aspect) = (g.image, g.aspect);
        if aspect != vk::ImageAspectFlags::COLOR || self.begin().is_err() {
            return false;
        }
        let t = &v.tex;
        let total = t.mip_count();
        let first = v.mip.min(total);
        let last = first.saturating_add(v.mips).min(total);
        let (layer, layers) = if t.dim == 3 {
            (0, 1)
        } else {
            let n = t.image_layers();
            let l = v.layer.min(n);
            (l, v.layers.min(n - l))
        };
        if last <= first + 1 || layers == 0 {
            return true;
        }
        self.end_render();
        let size = |m: u32| vk::Offset3D {
            x: (t.w >> m).max(1) as i32,
            y: (t.h >> m).max(1) as i32,
            z: if t.dim == 3 { t.depth_of(m) as i32 } else { 1 },
        };
        let sub = |m: u32| {
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .mip_level(m)
                .base_array_layer(layer)
                .layer_count(layers)
        };
        for m in first + 1..last {
            let region = vk::ImageBlit::default()
                .src_subresource(sub(m - 1))
                .src_offsets([vk::Offset3D::default(), size(m - 1)])
                .dst_subresource(sub(m))
                .dst_offsets([vk::Offset3D::default(), size(m)]);
            // SAFETY: recording outside rendering; both levels are in GENERAL layout.
            unsafe {
                self.gpu.device.cmd_blit_image(
                    self.s.cb,
                    image,
                    vk::ImageLayout::GENERAL,
                    image,
                    vk::ImageLayout::GENERAL,
                    &[region],
                    vk::Filter::LINEAR,
                );
            }
            self.barrier();
        }
        if let Some(g) = self.images.get_mut(&t.id) {
            g.dirty = true;
        }
        true
    }

    /// The device image holding `t`'s current content, with its format, once every batch that
    /// draws into it is submitted (the swap chain copies it straight to the screen). None when
    /// it has no device image (the host copy is all there is).
    pub fn present_source(&mut self, t: &TexSrc) -> Option<(vk::Image, vk::Format)> {
        for _ in 0..2 {
            match self.upload(t) {
                Ok(()) => break,
                Err(Fail::Flush) => self.flush(),
                Err(Fail::Skip(_)) => return None,
            }
        }
        let g = self.images.get(&t.id)?;
        if g.aspect != vk::ImageAspectFlags::COLOR || g.uploaded != t.ver && !g.dirty {
            return None;
        }
        let r = (g.image, g.format);
        self.flush();
        Some(r)
    }

    pub fn has_gpu_content(&self, id: usize) -> bool {
        self.images.get(&id).is_some_and(|g| g.dirty)
    }

    /// The GPU's version of the texture into `dst` (laid out like the host copy), when the
    /// GPU wrote it since the host last did. Returns whether `dst` changed.
    pub fn sync_to_host(&mut self, t: &TexSrc, dst: &mut [u8], site: &str) -> bool {
        let Some(g) = self.images.get(&t.id) else {
            return false;
        };
        if !g.dirty || g.aspect != vk::ImageAspectFlags::COLOR || dst.is_empty() || g.key != t.key()
        {
            return false;
        }
        let t0 = std::time::Instant::now();
        let r = self.sync_to_host_now(t, dst);
        if profiling() {
            let ns = t0.elapsed().as_nanos() as u64;
            stats::add(&stats::READ_WAIT_NS, ns);
            stats::read_back(
                format!(
                    "{site}: {}x{} format {} texture (bind {:#x})",
                    t.w, t.h, t.format, t.bind
                ),
                ns,
            );
        }
        r
    }

    fn sync_to_host_now(&mut self, t: &TexSrc, dst: &mut [u8]) -> bool {
        if let Some(g) = self.images.get(&t.id) {
            if let (Some(n), Some(h)) = (g.host_batch, g.host) {
                if h.3 >= dst.len() as u64 {
                    if !self.batch_done(n) {
                        let w = std::time::Instant::now();
                        self.wait_batch(n);
                        stats::add(&stats::WAIT_NS, w.elapsed().as_nanos() as u64);
                    }
                    stats::add(&stats::READBACKS, 1);
                    // SAFETY: the batch that filled the buffer finished; it holds `h.3` bytes.
                    unsafe { std::ptr::copy_nonoverlapping(h.2, dst.as_mut_ptr(), dst.len()) };
                    let g = self.images.get_mut(&t.id).unwrap();
                    g.dirty = false;
                    g.host_batch = None;
                    g.uploaded = t.ver;
                    return true;
                }
            }
        }
        self.finish();
        if std::env::var_os("NATIV64_D3D11_LOG").is_some() {
            eprintln!(
                "nativ64-gpu: D3D11 read-back of texture {:#x} {}x{}",
                t.id, t.w, t.h
            );
        }
        if self.begin().is_err() {
            return false;
        }
        let g = self.images.get(&t.id).unwrap();
        let (image, aspect) = (g.image, g.aspect);
        let Some(regions) = t.regions(0, aspect) else {
            return false;
        };
        let size = dst.len() as u64;
        // SAFETY: a transient host buffer, freed below; the copy completes before the read.
        unsafe {
            let Ok((buf, mem, ptr)) =
                Self::host_buffer(self.gpu, size.max(16), vk::BufferUsageFlags::TRANSFER_DST)
            else {
                return false;
            };
            self.barrier();
            self.gpu.device.cmd_copy_image_to_buffer(
                self.s.cb,
                image,
                vk::ImageLayout::GENERAL,
                buf,
                &regions,
            );
            self.s.temps.push((buf, mem));
            // Flush destroys the temporaries, so read first: submit by hand.
            let d = &self.gpu.device;
            let m = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(
                self.s.cb,
                &vk::DependencyInfo::default().memory_barriers(&m),
            );
            let keep = self.s.temps.pop().unwrap();
            let _ = d.end_command_buffer(self.s.cb);
            let cbs = [self.s.cb];
            let sub = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let ok = {
                let q = self.gpu.queue.lock().unwrap();
                d.queue_submit(*q, &sub, self.s.fence).is_ok()
            };
            if ok {
                stats::add(&stats::READBACKS, 1);
                let t = std::time::Instant::now();
                let _ = super::device::wait_fence(d, self.s.fence, "a D3D11 read-back");
                stats::add(&stats::WAIT_NS, t.elapsed().as_nanos() as u64);
                let _ = d.reset_fences(&[self.s.fence]);
                std::ptr::copy_nonoverlapping(ptr, dst.as_mut_ptr(), dst.len());
            }
            let _ = d.reset_command_pool(self.s.pool, vk::CommandPoolResetFlags::empty());
            self.recording = false;
            // The batch's other state was already flushed above.
            d.destroy_buffer(keep.0, None);
            d.free_memory(keep.1, None);
            if ok {
                if let Some(g) = self.images.get_mut(&t.id) {
                    g.dirty = false;
                    g.uploaded = t.ver;
                }
            }
            ok
        }
    }

    pub fn clear_color(&mut self, v: &View, rgba: [f32; 4]) {
        let r: FR<()> = (|| {
            let (_, image, _, _) = self.view(v, true)?;
            self.begin()?;
            self.end_render();
            let g = self.images.get_mut(&v.tex.id).unwrap();
            g.dirty = true;
            let mips = v.mips.clamp(1, 32);
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(v.mip)
                .level_count(if v.mips == u32::MAX || v.mips == 0 {
                    vk::REMAINING_MIP_LEVELS
                } else {
                    mips
                })
                .base_array_layer(v.layer)
                .layer_count(if v.layers == u32::MAX || v.layers == 0 {
                    vk::REMAINING_ARRAY_LAYERS
                } else {
                    v.layers
                });
            let c = vk::ClearColorValue { float32: rgba };
            // SAFETY: recording; the image is in GENERAL.
            unsafe {
                self.gpu.device.cmd_clear_color_image(
                    self.s.cb,
                    image,
                    vk::ImageLayout::GENERAL,
                    &c,
                    &[range],
                );
            }
            self.barrier();
            Ok(())
        })();
        if let Err(Fail::Skip(e)) = r {
            self.note(format!("clear: {e}"));
        }
    }

    /// `flags`: 1 depth, 2 stencil.
    pub fn clear_depth(&mut self, v: &View, flags: u32, depth: f32, stencil: u8) {
        let r: FR<()> = (|| {
            let (_, image, _, _) = self.view(v, true)?;
            self.begin()?;
            self.end_render();
            let g = self.images.get_mut(&v.tex.id).unwrap();
            let mut aspect = vk::ImageAspectFlags::empty();
            if flags & 1 != 0 {
                aspect |= vk::ImageAspectFlags::DEPTH;
            }
            if flags & 2 != 0 && g.aspect.contains(vk::ImageAspectFlags::STENCIL) {
                aspect |= vk::ImageAspectFlags::STENCIL;
            }
            if aspect.is_empty() {
                return Ok(());
            }
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .base_mip_level(v.mip)
                .level_count(1)
                .base_array_layer(v.layer)
                .layer_count(if v.layers == u32::MAX || v.layers == 0 {
                    vk::REMAINING_ARRAY_LAYERS
                } else {
                    v.layers
                });
            let c = vk::ClearDepthStencilValue {
                depth,
                stencil: stencil as u32,
            };
            // SAFETY: recording; the image is in GENERAL.
            unsafe {
                self.gpu.device.cmd_clear_depth_stencil_image(
                    self.s.cb,
                    image,
                    vk::ImageLayout::GENERAL,
                    &c,
                    &[range],
                );
            }
            self.barrier();
            Ok(())
        })();
        if let Err(Fail::Skip(e)) = r {
            self.note(format!("clear depth: {e}"));
        }
    }

    // -------------------------------------------------------------------------- pipelines

    fn module(&mut self, s: &Spv) -> Result<vk::ShaderModule> {
        if let Some(&m) = self.modules.get(&s.id) {
            return Ok(m);
        }
        // SAFETY: a plain module from validated words.
        let m = unsafe {
            vk_try(
                "vkCreateShaderModule",
                self.gpu.device.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&s.words),
                    None,
                ),
            )?
        };
        self.modules.insert(s.id, m);
        Ok(m)
    }

    fn pipeline(&mut self, d: &Draw) -> Option<GraphicsPipe> {
        if let Some(p) = self.pipes.get(&d.key) {
            return *p;
        }
        let t = std::time::Instant::now();
        let built = self.build_pipeline(d);
        stats::add(&stats::PIPES, 1);
        stats::add(&stats::PIPE_NS, t.elapsed().as_nanos() as u64);
        if built.is_ok() {
            self.gpu.pipeline_added();
        }
        let p = match built {
            Ok(p) => Some(p),
            Err(e) => {
                self.note(format!(
                    "pipeline vs {:#x} ps {:#x}: {e}",
                    d.key.vs, d.key.ps
                ));
                None
            }
        };
        self.pipes.insert(d.key.clone(), p);
        p
    }

    /// Descriptor set layouts and pipeline layout for the resources of `sig` (set, binding, kind),
    /// cached by signature.
    fn layouts_for(
        &mut self,
        sig: &[(u32, u32, u8)],
        stages: vk::ShaderStageFlags,
    ) -> std::result::Result<([vk::DescriptorSetLayout; 4], vk::PipelineLayout), String> {
        let key = (stages.as_raw(), sig.to_vec());
        if let Some(l) = self.glayouts.get(&key) {
            return Ok(*l);
        }
        let d = &self.gpu.device;
        let mut layouts = [vk::DescriptorSetLayout::null(); 4];
        for (set, l) in layouts.iter_mut().enumerate() {
            let b: Vec<_> = sig
                .iter()
                .filter(|s| s.0 == set as u32)
                .map(|s| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(s.1)
                        .descriptor_type(match s.2 {
                            0 => vk::DescriptorType::UNIFORM_BUFFER,
                            1 => vk::DescriptorType::SAMPLED_IMAGE,
                            2 => vk::DescriptorType::STORAGE_IMAGE,
                            3 => vk::DescriptorType::STORAGE_BUFFER,
                            5 => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                            6 => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                            _ => vk::DescriptorType::SAMPLER,
                        })
                        .descriptor_count(1)
                        .stage_flags(stages)
                })
                .collect();
            // SAFETY: plain layouts; kept for the process.
            *l = unsafe {
                d.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&b),
                    None,
                )
            }
            .map_err(|e| format!("vkCreateDescriptorSetLayout: {e}"))?;
        }
        // SAFETY: as above.
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
                None,
            )
        }
        .map_err(|e| format!("vkCreatePipelineLayout: {e}"))?;
        self.glayouts.insert(key, (layouts, layout));
        Ok((layouts, layout))
    }

    fn build_pipeline(&mut self, d: &Draw) -> std::result::Result<GraphicsPipe, String> {
        let k = &d.key;
        let sig = Self::graphics_sig(d);
        let tess = d.hs.is_some() && d.ds.is_some();
        let mut stage_flags = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        if tess {
            stage_flags |= vk::ShaderStageFlags::TESSELLATION_CONTROL
                | vk::ShaderStageFlags::TESSELLATION_EVALUATION;
        }
        let (layouts, playout) = self.layouts_for(&sig, stage_flags)?;
        let topo = topology(k.topo).ok_or("topology")?;
        if (topo == vk::PrimitiveTopology::PATCH_LIST) != tess {
            return Err("patch topology and tessellation shaders disagree".into());
        }
        let vs = self.module(d.vs).map_err(|e| e.to_string())?;
        let ps = match d.ps {
            Some(p) => Some(self.module(p).map_err(|e| e.to_string())?),
            None => None,
        };
        let main = c"main";
        let mut stages = vec![vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs)
            .name(main)];
        if let Some(ps) = ps {
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(ps)
                    .name(main),
            );
        }
        if let (true, Some(hs), Some(ds)) = (tess, d.hs, d.ds) {
            let hs = self.module(hs).map_err(|e| e.to_string())?;
            let ds = self.module(ds).map_err(|e| e.to_string())?;
            stages.insert(
                1,
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::TESSELLATION_CONTROL)
                    .module(hs)
                    .name(main),
            );
            stages.insert(
                2,
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::TESSELLATION_EVALUATION)
                    .module(ds)
                    .name(main),
            );
        }
        let bindings: Vec<_> = k
            .strides
            .iter()
            .map(|&(slot, stride)| {
                let inst = k.attrs.iter().any(|a| a.slot == slot && a.instance);
                vk::VertexInputBindingDescription::default()
                    .binding(slot)
                    .stride(stride)
                    .input_rate(if inst {
                        vk::VertexInputRate::INSTANCE
                    } else {
                        vk::VertexInputRate::VERTEX
                    })
            })
            .collect();
        let attrs: Vec<_> = k
            .attrs
            .iter()
            .filter_map(|a| {
                Some(
                    vk::VertexInputAttributeDescription::default()
                        .location(a.loc)
                        .binding(a.slot)
                        .format(vk_format(a.fmt)?)
                        .offset(a.offset),
                )
            })
            .collect();
        let vi = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attrs);
        let strip = matches!(
            topo,
            vk::PrimitiveTopology::LINE_STRIP | vk::PrimitiveTopology::TRIANGLE_STRIP
        );
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(topo)
            .primitive_restart_enable(strip);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let r = &k.raster;
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(!r.clip)
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(match r.cull {
                2 => vk::CullModeFlags::FRONT,
                3 => vk::CullModeFlags::BACK,
                _ => vk::CullModeFlags::NONE,
            })
            .front_face(if r.ccw {
                vk::FrontFace::COUNTER_CLOCKWISE
            } else {
                vk::FrontFace::CLOCKWISE
            })
            .depth_bias_enable(r.bias != 0 || f32::from_bits(r.slope) != 0.0)
            .depth_bias_constant_factor(r.bias as f32)
            .depth_bias_clamp(f32::from_bits(r.bias_clamp))
            .depth_bias_slope_factor(f32::from_bits(r.slope))
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let dp = &k.depth;
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(dp.enable)
            .depth_write_enable(dp.write)
            .depth_compare_op(cmp(dp.func))
            .stencil_test_enable(dp.stencil)
            .front(stencil_state(&dp.front, dp.read_mask, dp.write_mask))
            .back(stencil_state(&dp.back, dp.read_mask, dp.write_mask));
        let atts: Vec<_> = k
            .colors
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let b = &k.blend.rts[i.min(7)];
                let mut a = vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::from_raw((b.mask & 15) as u32));
                if b.enable {
                    a = a
                        .blend_enable(true)
                        .src_color_blend_factor(blend_factor(b.src))
                        .dst_color_blend_factor(blend_factor(b.dst))
                        .color_blend_op(blend_op(b.op))
                        .src_alpha_blend_factor(blend_factor(b.src_a))
                        .dst_alpha_blend_factor(blend_factor(b.dst_a))
                        .alpha_blend_op(blend_op(b.op_a));
                }
                a
            })
            .collect();
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&atts);
        let dyns = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_REFERENCE,
        ];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        let cfmts: Vec<vk::Format> = k.colors.iter().map(|&c| vk::Format::from_raw(c)).collect();
        let dfmt = vk::Format::from_raw(k.depth_fmt);
        let has_s = aspect_of(dfmt).contains(vk::ImageAspectFlags::STENCIL);
        let mut ri = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&cfmts);
        if k.depth_fmt != 0 {
            ri = ri.depth_attachment_format(dfmt);
            if has_s {
                ri = ri.stencil_attachment_format(dfmt);
            }
        }
        let ts = vk::PipelineTessellationStateCreateInfo::default()
            .patch_control_points(k.topo.saturating_sub(32).max(1));
        let mut robust = robustness();
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(playout)
            .push_next(&mut ri);
        if tess {
            info = info.tessellation_state(&ts);
        }
        if self.gpu.caps.robust_pipelines {
            info = info.push_next(&mut robust);
        }
        // SAFETY: every borrowed array outlives the call.
        unsafe {
            self.gpu
                .device
                .create_graphics_pipelines(self.gpu.pipeline_cache(), &[info], None)
                .map(|v| (v[0], layouts, playout))
                .map_err(|(_, e)| format!("vkCreateGraphicsPipelines: {e}"))
        }
    }

    /// The (set, binding, kind) signature of the resources both stages of a draw declare.
    fn graphics_sig(d: &Draw) -> Vec<(u32, u32, u8)> {
        let mut later: Vec<(u32, u32, u32, bool)> = Vec::new();
        for s in [d.ps, d.hs, d.ds].into_iter().flatten() {
            later.extend(s.uses.iter().copied());
        }
        Self::sig_of(&d.vs.uses, &later)
    }

    fn sig_of(vs: &[(u32, u32, u32, bool)], ps: &[(u32, u32, u32, bool)]) -> Vec<(u32, u32, u8)> {
        let mut sig: Vec<(u32, u32, u8)> = vs
            .iter()
            .chain(ps.iter())
            .map(|u| (u.0, u.1, Self::kind_of(u)))
            .collect();
        sig.sort_unstable();
        sig.dedup_by_key(|u| (u.0, u.1));
        sig
    }

    // -------------------------------------------------------------------------- dummies, samplers

    /// A zero image's view for a binding the title left empty: `dim` is the SPIR-V dimension the
    /// shader declares (100 + it for a storage image), so the view type matches the declaration.
    /// Sampled and storage dummies are distinct images (a shader's writes never reach the reads).
    fn dummy_view(&mut self, dim: u32, arrayed: bool) -> Result<vk::ImageView> {
        let storage = dim >= 100;
        let dim = dim % 100;
        // 0 1D, 1 2D (cube compatible, 6 layers), 2 3D
        let class = match dim {
            0 => 0,
            2 => 2,
            _ => 1,
        };
        let d = &self.gpu.device;
        if !self.dummies.contains_key(&(class, storage)) {
            let (ty, layers, flags) = match class {
                0 => (vk::ImageType::TYPE_1D, 1, vk::ImageCreateFlags::empty()),
                2 => (vk::ImageType::TYPE_3D, 1, vk::ImageCreateFlags::empty()),
                _ => (
                    vk::ImageType::TYPE_2D,
                    6,
                    vk::ImageCreateFlags::CUBE_COMPATIBLE,
                ),
            };
            let usage = vk::ImageUsageFlags::TRANSFER_DST
                | if storage {
                    vk::ImageUsageFlags::STORAGE
                } else {
                    vk::ImageUsageFlags::SAMPLED
                };
            // SAFETY: a 1x1(x1) zero image kept for the process.
            unsafe {
                let image = vk_try(
                    "vkCreateImage",
                    d.create_image(
                        &vk::ImageCreateInfo::default()
                            .flags(flags)
                            .image_type(ty)
                            .format(vk::Format::R8G8B8A8_UNORM)
                            .extent(vk::Extent3D {
                                width: 1,
                                height: 1,
                                depth: 1,
                            })
                            .mip_levels(1)
                            .array_layers(layers)
                            .samples(vk::SampleCountFlags::TYPE_1)
                            .usage(usage),
                        None,
                    ),
                )?;
                let req = d.get_image_memory_requirements(image);
                let ty = self
                    .gpu
                    .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .ok_or(VkError::NoMemoryType)?;
                let mem = vk_try(
                    "vkAllocateMemory",
                    d.allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(ty),
                        None,
                    ),
                )?;
                vk_try("vkBindImageMemory", d.bind_image_memory(image, mem, 0))?;
                self.dummies
                    .insert((class, storage), (image, mem, HashMap::default()));
                // Zero it and move it to GENERAL once.
                self.begin()?;
                self.end_render();
                let range = vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(layers);
                let b = [vk::ImageMemoryBarrier2::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .image(image)
                    .subresource_range(range)];
                d.cmd_pipeline_barrier2(
                    self.s.cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&b),
                );
                d.cmd_clear_color_image(
                    self.s.cb,
                    image,
                    vk::ImageLayout::GENERAL,
                    &vk::ClearColorValue { float32: [0.0; 4] },
                    &[range],
                );
                self.barrier();
            }
        }
        let (image, _, views) = self.dummies.get_mut(&(class, storage)).unwrap();
        let ty = match (dim, arrayed) {
            (0, false) => vk::ImageViewType::TYPE_1D,
            (0, true) => vk::ImageViewType::TYPE_1D_ARRAY,
            (2, _) => vk::ImageViewType::TYPE_3D,
            (3, false) => vk::ImageViewType::CUBE,
            (3, true) => vk::ImageViewType::CUBE_ARRAY,
            (_, true) => vk::ImageViewType::TYPE_2D_ARRAY,
            _ => vk::ImageViewType::TYPE_2D,
        };
        let key = (ty.as_raw() as u32, false);
        if let Some(&v) = views.get(&key) {
            return Ok(v);
        }
        let layers = match ty {
            vk::ImageViewType::CUBE => 6,
            vk::ImageViewType::CUBE_ARRAY => 6,
            _ => 1,
        };
        // SAFETY: a view of the dummy image.
        let v = unsafe {
            vk_try(
                "vkCreateImageView",
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(*image)
                        .view_type(ty)
                        .format(vk::Format::R8G8B8A8_UNORM)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .level_count(1)
                                .layer_count(layers),
                        ),
                    None,
                ),
            )?
        };
        views.insert(key, v);
        Ok(v)
    }

    fn sampler(&mut self, w: &[u32; 13]) -> Result<vk::Sampler> {
        if let Some(&s) = self.samplers.get(w) {
            return Ok(s);
        }
        let info = sampler_info(w, self.gpu.caps.mirror_clamp, self.gpu.caps.max_anisotropy);
        // SAFETY: a plain sampler.
        let s = unsafe {
            vk_try(
                "vkCreateSampler",
                self.gpu.device.create_sampler(&info, None),
            )?
        };
        self.samplers.insert(*w, s);
        Ok(s)
    }

    // -------------------------------------------------------------------------- draw

    /// Records a draw; false when it was dropped (the reason is logged once).
    pub fn draw(&mut self, d: &Draw) -> bool {
        for _ in 0..3 {
            match self.try_draw(d) {
                Ok(()) => {
                    stats::add(&stats::DRAWS, 1);
                    self.debug_probe(d);
                    return true;
                }
                Err(Fail::Flush) => self.flush(),
                Err(Fail::Skip(e)) => {
                    self.note(format!("draw dropped: {e}"));
                    return false;
                }
            }
        }
        self.note("draw dropped: batch does not fit".into());
        false
    }

    /// `NATIV64_D3D11_LOG=probe`: reads the first target back after each of the first draws and
    /// reports how many bytes are not zero.
    fn debug_probe(&mut self, d: &Draw) {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("NATIV64_D3D11_LOG").as_deref() == Ok("probe"));
        if !on || N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 60 {
            return;
        }
        let Some(Some(v)) = d.rtvs.first() else {
            return;
        };
        let total = v
            .tex
            .subs
            .last()
            .map_or(0, |&(o, p, r)| o + p as usize * r as usize);
        let mut px = vec![0u8; total];
        let ok = self.sync_to_host(&v.tex, &mut px, "probe");
        let nz = px.iter().filter(|&&b| b != 0).count();
        eprintln!(
            "nativ64-gpu: D3D11 probe: vs {:016x} ps {:016x} target {:#x} {}x{} read {ok} nonzero {nz}/{total}",
            d.key.vs, d.key.ps, v.tex.id, v.tex.w, v.tex.h
        );
    }

    fn try_draw(&mut self, d: &Draw) -> FR<()> {
        self.texels.clear();
        if self.draws >= MAX_DRAWS.min(SUBMIT_EVERY) || self.sets_used + 4 > MAX_DRAWS * 4 {
            self.flush();
        }
        let gpu: &'static Gpu = self.gpu;
        let dev = &gpu.device;
        // Attachments.
        let mut cviews = Vec::new();
        let mut extent = (u32::MAX, u32::MAX);
        // Layers every attachment has (a shader's SV_RenderTargetArrayIndex picks one).
        let mut layers = u32::MAX;
        let mut touched: Vec<usize> = Vec::new();
        for rt in &d.rtvs {
            match rt {
                Some(v) => {
                    let (iv, _, w, h) = self.view(v, true)?;
                    extent = (extent.0.min(w), extent.1.min(h));
                    layers = layers.min(attachment_layers(v));
                    touched.push(v.tex.id);
                    cviews.push(iv);
                }
                None => cviews.push(vk::ImageView::null()),
            }
        }
        let mut dview = vk::ImageView::null();
        if let Some(v) = &d.dsv {
            let (iv, _, w, h) = self.view(v, true)?;
            extent = (extent.0.min(w), extent.1.min(h));
            layers = layers.min(attachment_layers(v));
            touched.push(v.tex.id);
            dview = iv;
        }
        if layers == u32::MAX {
            layers = 1;
        }
        if extent.0 == u32::MAX {
            // Only storage images: the viewport is the area.
            extent = (d.viewport[2].max(1.0) as u32, d.viewport[3].max(1.0) as u32);
        }
        let (pipe, set_layouts, playout) = self
            .pipeline(d)
            .ok_or_else(|| Fail::Skip("pipeline".into()))?;
        let uses: Vec<(u32, u32, u32, bool)> =
            d.vs.uses
                .iter()
                .chain(d.ps.iter().flat_map(|p| p.uses.iter()))
                .chain(d.hs.iter().flat_map(|p| p.uses.iter()))
                .chain(d.ds.iter().flat_map(|p| p.uses.iter()))
                .copied()
                .collect();
        // Resources.
        let (bufs, imgs, vbufs, ibuf, touched_uav) = self.draw_resources(d, &uses)?;
        touched.extend(touched_uav);
        let indirect = match &d.call {
            Call::Indirect { args, offset } | Call::IndexedIndirect { args, offset } => {
                let (bh, o) = self.place(args, 4)?;
                Some((bh, o + *offset as u64))
            }
            _ => None,
        };
        // Descriptor sets.
        let sets = self.alloc_sets(&set_layouts)?;
        self.sets_used += 4;
        let bi: Vec<[vk::DescriptorBufferInfo; 1]> = bufs.iter().map(|b| [b.2]).collect();
        let ii: Vec<[vk::DescriptorImageInfo; 1]> = imgs.iter().map(|b| [b.3]).collect();
        let tv: Vec<_> = self
            .texels
            .drain(..)
            .map(|t| (t.0, t.1, t.2, [t.3]))
            .collect();
        let mut writes = Self::texel_writes(&sets, &tv);
        for (i, b) in bufs.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[b.0 as usize])
                    .dst_binding(b.1)
                    .descriptor_type(if b.0 == 0 {
                        vk::DescriptorType::UNIFORM_BUFFER
                    } else {
                        vk::DescriptorType::STORAGE_BUFFER
                    })
                    .buffer_info(&bi[i]),
            );
        }
        for (i, b) in imgs.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[b.0 as usize])
                    .dst_binding(b.1)
                    .descriptor_type(b.2)
                    .image_info(&ii[i]),
            );
        }
        self.begin()?;
        if self.reads_pass_writes(d) {
            // A draw of this pass wrote it through an unordered view: end the pass (and its
            // barrier) so this draw sees the writes.
            self.end_render();
        }
        // SAFETY: recording; every handle belongs to this device and lives until the flush.
        unsafe {
            if !writes.is_empty() {
                dev.update_descriptor_sets(&writes, &[]);
            }
            let rk = RKey {
                colors: cviews.clone(),
                depth: dview,
                extent,
                layers,
            };
            if self.rendering.as_ref() != Some(&rk) {
                self.end_render();
                let color: Vec<_> = cviews
                    .iter()
                    .map(|&v| {
                        vk::RenderingAttachmentInfo::default()
                            .image_view(v)
                            .image_layout(vk::ImageLayout::GENERAL)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(vk::AttachmentStoreOp::STORE)
                    })
                    .collect();
                let da = vk::RenderingAttachmentInfo::default()
                    .image_view(dview)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE);
                let mut info = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: extent.0,
                            height: extent.1,
                        },
                    })
                    .layer_count(layers)
                    .color_attachments(&color);
                if dview != vk::ImageView::null() {
                    info = info.depth_attachment(&da);
                    if d.key.depth_fmt != 0
                        && aspect_of(vk::Format::from_raw(d.key.depth_fmt))
                            .contains(vk::ImageAspectFlags::STENCIL)
                    {
                        info = info.stencil_attachment(&da);
                    }
                }
                dev.cmd_begin_rendering(self.s.cb, &info);
                stats::add(&stats::PASSES, 1);
                self.rendering = Some(rk);
            }
            for id in touched {
                if let Some(g) = self.images.get_mut(&id) {
                    g.dirty = true;
                }
            }
            let cb = self.s.cb;
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::GRAPHICS,
                playout,
                0,
                &sets,
                &[],
            );
            let v = d.viewport;
            // Negative height keeps Direct3D's orientation.
            dev.cmd_set_viewport(
                cb,
                0,
                &[vk::Viewport {
                    x: v[0],
                    y: v[1] + v[3],
                    width: v[2],
                    height: -v[3],
                    min_depth: v[4],
                    max_depth: v[5],
                }],
            );
            let sc = d
                .scissor
                .unwrap_or([0, 0, extent.0 as i32, extent.1 as i32]);
            dev.cmd_set_scissor(
                cb,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D {
                        x: sc[0].max(0),
                        y: sc[1].max(0),
                    },
                    extent: vk::Extent2D {
                        width: (sc[2] - sc[0].max(0)).max(0) as u32,
                        height: (sc[3] - sc[1].max(0)).max(0) as u32,
                    },
                }],
            );
            dev.cmd_set_blend_constants(cb, &d.blend_factor);
            dev.cmd_set_stencil_reference(cb, vk::StencilFaceFlags::FRONT_AND_BACK, d.stencil_ref);
            for (slot, buf, off) in &vbufs {
                dev.cmd_bind_vertex_buffers(cb, *slot, &[*buf], &[*off]);
            }
            match d.call {
                Call::Draw {
                    vertices,
                    instances,
                    first_vertex,
                    first_instance,
                } => dev.cmd_draw(cb, vertices, instances, first_vertex, first_instance),
                Call::Indexed {
                    indices,
                    instances,
                    first_index,
                    base_vertex,
                    first_instance,
                } => {
                    let (bh, off, wide) = ibuf.unwrap();
                    dev.cmd_bind_index_buffer(cb, bh, off, index_type(wide));
                    dev.cmd_draw_indexed(
                        cb,
                        indices,
                        instances,
                        first_index,
                        base_vertex,
                        first_instance,
                    );
                }
                Call::Indirect { .. } => {
                    let (bh, off) = indirect.unwrap();
                    dev.cmd_draw_indirect(cb, bh, off, 1, 0);
                }
                Call::IndexedIndirect { .. } => {
                    let (ih, ioff, wide) = ibuf.unwrap();
                    dev.cmd_bind_index_buffer(cb, ih, ioff, index_type(wide));
                    let (bh, off) = indirect.unwrap();
                    dev.cmd_draw_indexed_indirect(cb, bh, off, 1, 0);
                }
            }
        }
        self.wrote(&d.uavs);
        for (_, b) in &d.uavs {
            if let Some(id) = bind_id(b) {
                if !self.pass_writes.contains(&id) {
                    self.pass_writes.push(id);
                }
            }
        }
        self.draws += 1;
        Ok(())
    }

    /// Whether draw `d` reads or writes a resource an earlier draw of the open render pass wrote
    /// through an unordered view.
    fn reads_pass_writes(&self, d: &Draw) -> bool {
        if self.pass_writes.is_empty() {
            return false;
        }
        let hit = |id: usize| self.pass_writes.contains(&id);
        let args = match &d.call {
            Call::Indirect { args, .. } | Call::IndexedIndirect { args, .. } => Some(args.id),
            _ => None,
        };
        d.vbs.iter().any(|v| hit(v.1.id))
            || d.ib.as_ref().is_some_and(|i| hit(i.0.id))
            || args.is_some_and(hit)
            || d.cbs
                .iter()
                .any(|c| c.1.as_ref().is_some_and(|b| hit(b.id)))
            || d.srvs
                .iter()
                .chain(&d.uavs)
                .any(|(_, b)| bind_id(b).is_some_and(hit))
            || d.rtvs.iter().flatten().chain(&d.dsv).any(|v| hit(v.tex.id))
    }

    /// Descriptors of a draw by (set, binding): buffers, images and samplers, then the vertex and
    /// index buffers and the render targets the unordered views write.
    #[allow(clippy::type_complexity)]
    fn draw_resources(
        &mut self,
        d: &Draw,
        uses: &[(u32, u32, u32, bool)],
    ) -> FR<(
        Vec<(u32, u32, vk::DescriptorBufferInfo)>,
        Vec<(u32, u32, vk::DescriptorType, vk::DescriptorImageInfo)>,
        Vec<(u32, vk::Buffer, u64)>,
        Option<(vk::Buffer, u64, bool)>,
        Vec<usize>,
    )> {
        let mut bufs: Vec<(u32, u32, vk::DescriptorBufferInfo)> = Vec::new();
        let mut imgs: Vec<(u32, u32, vk::DescriptorType, vk::DescriptorImageInfo)> = Vec::new();
        let mut touched = Vec::new();
        for (b, buf) in &d.cbs {
            let info = match buf {
                Some(s) if s.len > 0 => {
                    let (bh, off) = self.place(s, 256)?;
                    vk::DescriptorBufferInfo {
                        buffer: bh,
                        offset: off,
                        range: (s.len as u64).min(65536).next_multiple_of(16),
                    }
                }
                _ => {
                    let (bh, off) = self.dummy_buffer(false)?;
                    vk::DescriptorBufferInfo {
                        buffer: bh,
                        offset: off,
                        range: 65536,
                    }
                }
            };
            bufs.push((0, *b, info));
        }
        for (set, list) in [(1u32, &d.srvs), (3u32, &d.uavs)] {
            for (b, r) in list.iter() {
                let Some(u) = uses.iter().find(|u| u.0 == set && u.1 == *b) else {
                    continue;
                };
                match Self::kind_of(u) {
                    k @ (5 | 6) => self.texel_binding(set, *b, r, k == 6)?,
                    3 => {
                        let info = self.storage_buffer_info(r, set == 3)?;
                        bufs.push((set, *b, info));
                    }
                    2 => {
                        let view = match r {
                            Bind::Tex(v) => {
                                let iv = self.view(v, true)?.0;
                                touched.push(v.tex.id);
                                iv
                            }
                            _ => self.dummy_view(u.2, u.3)?,
                        };
                        imgs.push((set, *b, vk::DescriptorType::STORAGE_IMAGE, general(view)));
                    }
                    _ => {
                        let iv = match r {
                            Bind::Tex(v) => self.view(v, false)?.0,
                            _ => self.dummy_view(u.2, u.3)?,
                        };
                        imgs.push((set, *b, vk::DescriptorType::SAMPLED_IMAGE, general(iv)));
                    }
                }
            }
        }
        for (b, s) in &d.smps {
            let sm = match s {
                Some(w) => self.sampler(w)?,
                None => self.dummy_sampler,
            };
            imgs.push((2, *b, vk::DescriptorType::SAMPLER, sampler_info_of(sm)));
        }
        // Resources the shaders declare but the title did not bind (hidden counters, unset slots).
        for u in uses {
            let kind = Self::kind_of(u);
            let (set, b) = (u.0, u.1);
            match kind {
                5 | 6 if !self.texels.iter().any(|x| x.0 == set && x.1 == b) => {
                    self.texel_binding(set, b, &Bind::None, kind == 6)?;
                }
                3 if !bufs.iter().any(|x| x.0 == set && x.1 == b) => {
                    let info = self.storage_buffer_info(&Bind::None, set == 3)?;
                    bufs.push((set, b, info));
                }
                1 | 2 | 4 if !imgs.iter().any(|x| x.0 == set && x.1 == b) => {
                    let (ty, info) = match kind {
                        2 => (
                            vk::DescriptorType::STORAGE_IMAGE,
                            general(self.dummy_view(u.2, u.3)?),
                        ),
                        1 => (
                            vk::DescriptorType::SAMPLED_IMAGE,
                            general(self.dummy_view(u.2, u.3)?),
                        ),
                        _ => (
                            vk::DescriptorType::SAMPLER,
                            sampler_info_of(self.dummy_sampler),
                        ),
                    };
                    imgs.push((set, b, ty, info));
                }
                0 if !bufs.iter().any(|x| x.0 == 0 && x.1 == b) => {
                    let (bh, off) = self.dummy_buffer(false)?;
                    bufs.push((
                        0,
                        b,
                        vk::DescriptorBufferInfo {
                            buffer: bh,
                            offset: off,
                            range: 65536,
                        },
                    ));
                }
                _ => {}
            }
        }
        let mut vbufs = Vec::new();
        for (slot, b, off) in &d.vbs {
            let (bh, o) = self.place(b, 16)?;
            vbufs.push((*slot, bh, o + *off as u64));
        }
        let ibuf = match &d.ib {
            Some((b, off, wide)) => {
                let (bh, o) = self.place(b, 4)?;
                Some((bh, o + *off as u64, *wide))
            }
            None => None,
        };
        if matches!(d.call, Call::Indexed { .. } | Call::IndexedIndirect { .. }) && ibuf.is_none() {
            return Err(Fail::Skip("indexed draw without an index buffer".into()));
        }
        Ok((bufs, imgs, vbufs, ibuf, touched))
    }

    /// A typed buffer binding (`Buffer<T>`; `storage`: `RWBuffer<T>`, which becomes resident),
    /// queued in `texels`.
    fn texel_binding(&mut self, set: u32, b: u32, r: &Bind, storage: bool) -> FR<()> {
        let (buffer, offset, len, fmt) = match r {
            Bind::Buf(s) if s.len > 0 && s.fmt != 0 => {
                if storage {
                    self.make_resident(s)?;
                }
                let (bh, off) = self.place(s, 256)?;
                let (bh, off, len) = self.view_range(s, bh, off, self.texel_align, storage)?;
                (bh, off, len, s.fmt)
            }
            _ => {
                // One texel: the smallest view a typed buffer can have.
                let (bh, off) = self.dummy_buffer(storage)?;
                (bh, off, 4, 42) // R32_UINT
            }
        };
        let format =
            vk_format(fmt).ok_or_else(|| Fail::Skip(format!("typed buffer format {fmt}")))?;
        let unit = texel_bytes(fmt);
        let range = (len / unit).max(1) * unit;
        // SAFETY: a view of a live buffer, destroyed at the flush.
        let view = unsafe {
            vk_try(
                "vkCreateBufferView",
                self.gpu.device.create_buffer_view(
                    &vk::BufferViewCreateInfo::default()
                        .buffer(buffer)
                        .format(format)
                        .offset(offset)
                        .range(range),
                    None,
                ),
            )?
        };
        self.s.bviews.push(view);
        let ty = if storage {
            vk::DescriptorType::STORAGE_TEXEL_BUFFER
        } else {
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER
        };
        self.texels.push((set, b, ty, view));
        Ok(())
    }

    /// Writes for the queued texel buffer descriptors into `sets`.
    fn texel_writes<'a>(
        sets: &[vk::DescriptorSet],
        texels: &'a [(u32, u32, vk::DescriptorType, [vk::BufferView; 1])],
    ) -> Vec<vk::WriteDescriptorSet<'a>> {
        texels
            .iter()
            .map(|t| {
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[t.0 as usize])
                    .dst_binding(t.1)
                    .descriptor_type(t.2)
                    .texel_buffer_view(&t.3)
            })
            .collect()
    }

    /// Where the view of `s` (placed at `bh`, `base`) starts, and how many bytes it sees: the
    /// whole buffer for whole-buffer views and views past the end. A read-only view whose start
    /// the device cannot bind (not a multiple of `align`) gets its bytes copied to an aligned
    /// arena offset; a writable one binds the whole buffer (logged once).
    fn view_range(
        &mut self,
        s: &BufSrc,
        bh: vk::Buffer,
        base: u64,
        align: u64,
        writable: bool,
    ) -> FR<(vk::Buffer, u64, u64)> {
        let (off, len) = s.view;
        let total = s.len as u64;
        if len == 0 || off >= total {
            return Ok((bh, base, total));
        }
        let len = len.min(total - off);
        if (base + off).is_multiple_of(align) {
            return Ok((bh, base + off, len));
        }
        if writable || len > ARENA / 4 {
            self.note(format!(
                "buffer view start not aligned to {align} bytes: whole buffer bound"
            ));
            return Ok((bh, base, total));
        }
        let dst = self.arena_used.next_multiple_of(align.max(256));
        if dst + len > ARENA {
            return Err(Fail::Flush);
        }
        if bh == self.s.arena {
            // SAFETY: both ranges lie inside the arena mapping; `dst` is past every byte placed.
            unsafe {
                let p = self.s.arena_ptr;
                std::ptr::copy_nonoverlapping(
                    p.add((base + off) as usize),
                    p.add(dst as usize),
                    len as usize,
                )
            };
        } else {
            // GPU-side bytes (resident or device-local): copied in command order.
            self.begin()?;
            self.end_render();
            // SAFETY: recording outside a render pass; both ranges lie inside their buffers.
            unsafe {
                self.gpu.device.cmd_copy_buffer(
                    self.s.cb,
                    bh,
                    self.s.arena,
                    &[vk::BufferCopy {
                        src_offset: base + off,
                        dst_offset: dst,
                        size: len,
                    }],
                )
            };
            self.barrier();
        }
        self.arena_used = dst + len;
        stats::add(&stats::BUF_BYTES, len);
        Ok((self.s.arena, dst, len))
    }

    /// A raw/structured buffer binding; `uav`: the shader may write it (it becomes resident).
    fn storage_buffer_info(&mut self, r: &Bind, uav: bool) -> FR<vk::DescriptorBufferInfo> {
        match r {
            Bind::Buf(s) if s.len > 0 => {
                if uav {
                    self.make_resident(s)?;
                }
                let (bh, off) = self.place(s, 256)?;
                let (bh, off, len) = self.view_range(s, bh, off, self.storage_align, uav)?;
                Ok(vk::DescriptorBufferInfo {
                    buffer: bh,
                    offset: off,
                    range: len.next_multiple_of(4),
                })
            }
            _ => {
                // One byte: shorter than any element, so the view reports a length of 0
                // (`bufinfo`, guarded accesses).
                let (bh, off) = self.dummy_buffer(uav)?;
                Ok(vk::DescriptorBufferInfo {
                    buffer: bh,
                    offset: off,
                    range: 1,
                })
            }
        }
    }

    // -------------------------------------------------------------------------- compute

    /// 0 uniform buffer, 1 sampled image, 2 storage image, 3 storage buffer, 4 sampler.
    fn kind_of(u: &(u32, u32, u32, bool)) -> u8 {
        match (u.0, u.2) {
            (0, _) => 0,
            (2, _) => 4,
            (_, 255) => 3,
            (_, 5) => 5,
            (_, 105) => 6,
            (_, d) if d >= 100 => 2,
            _ => 1,
        }
    }

    fn compute_pipeline(
        &mut self,
        cs: &Spv,
    ) -> Option<(
        vk::Pipeline,
        [vk::DescriptorSetLayout; 4],
        vk::PipelineLayout,
    )> {
        let sig: Vec<(u32, u32, u8)> = cs
            .uses
            .iter()
            .map(|u| (u.0, u.1, Self::kind_of(u)))
            .collect();
        let key = (cs.id, sig.clone());
        if let Some(p) = self.compute.get(&key) {
            return *p;
        }
        let t = std::time::Instant::now();
        let built = (|| -> std::result::Result<_, String> {
            let module = self.module(cs).map_err(|e| e.to_string())?;
            let (layouts, layout) = self.layouts_for(&sig, vk::ShaderStageFlags::COMPUTE)?;
            let mut robust = robustness();
            // SAFETY: as above.
            unsafe {
                let mut info = vk::ComputePipelineCreateInfo::default()
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(module)
                            .name(c"main"),
                    )
                    .layout(layout);
                if self.gpu.caps.robust_pipelines {
                    info = info.push_next(&mut robust);
                }
                let p = self
                    .gpu
                    .device
                    .create_compute_pipelines(self.gpu.pipeline_cache(), &[info], None)
                    .map_err(|(_, e)| format!("vkCreateComputePipelines: {e}"))?[0];
                Ok((p, layouts, layout))
            }
        })();
        stats::add(&stats::PIPES, 1);
        stats::add(&stats::PIPE_NS, t.elapsed().as_nanos() as u64);
        if built.is_ok() {
            self.gpu.pipeline_added();
        }
        let r = match built {
            Ok(r) => Some(r),
            Err(e) => {
                self.note(format!("compute pipeline {:#x}: {e}", cs.id));
                None
            }
        };
        self.compute.insert(key, r);
        r
    }

    /// Records a dispatch; false when it was dropped.
    pub fn dispatch(&mut self, d: &Dispatch) -> bool {
        for _ in 0..3 {
            match self.try_dispatch(d) {
                Ok(()) => {
                    stats::add(&stats::DISPATCHES, 1);
                    return true;
                }
                Err(Fail::Flush) => self.flush(),
                Err(Fail::Skip(e)) => {
                    self.note(format!("dispatch dropped: {e}"));
                    return false;
                }
            }
        }
        false
    }

    fn try_dispatch(&mut self, d: &Dispatch) -> FR<()> {
        self.texels.clear();
        if self.draws >= MAX_DRAWS || self.sets_used + 4 > MAX_DRAWS * 4 {
            self.flush();
        }
        let gpu: &'static Gpu = self.gpu;
        let dev = &gpu.device;
        let (pipe, layouts, playout) = self
            .compute_pipeline(d.cs)
            .ok_or_else(|| Fail::Skip("compute pipeline".into()))?;
        let mut bufs: Vec<(u32, u32, vk::DescriptorBufferInfo)> = Vec::new();
        let mut imgs: Vec<(u32, u32, vk::DescriptorType, vk::DescriptorImageInfo)> = Vec::new();
        let mut touched = Vec::new();
        for (b, buf) in &d.cbs {
            let info = match buf {
                Some(s) if s.len > 0 => {
                    let (bh, off) = self.place(s, 256)?;
                    vk::DescriptorBufferInfo {
                        buffer: bh,
                        offset: off,
                        range: (s.len as u64).min(65536).next_multiple_of(16),
                    }
                }
                _ => {
                    let (bh, off) = self.dummy_buffer(false)?;
                    vk::DescriptorBufferInfo {
                        buffer: bh,
                        offset: off,
                        range: 65536,
                    }
                }
            };
            bufs.push((0, *b, info));
        }
        for (set, list) in [(1u32, &d.srvs), (3u32, &d.uavs)] {
            for (b, r) in list.iter() {
                let Some(u) = d.cs.uses.iter().find(|u| u.0 == set && u.1 == *b) else {
                    continue;
                };
                match Self::kind_of(u) {
                    k @ (5 | 6) => self.texel_binding(set, *b, r, k == 6)?,
                    3 => bufs.push((set, *b, self.storage_buffer_info(r, set == 3)?)),
                    2 => {
                        let view = match r {
                            Bind::Tex(v) => {
                                let iv = self.view(v, true)?.0;
                                touched.push(v.tex.id);
                                iv
                            }
                            _ => self.dummy_view(u.2, u.3)?,
                        };
                        imgs.push((
                            set,
                            *b,
                            vk::DescriptorType::STORAGE_IMAGE,
                            vk::DescriptorImageInfo {
                                sampler: vk::Sampler::null(),
                                image_view: view,
                                image_layout: vk::ImageLayout::GENERAL,
                            },
                        ));
                    }
                    _ => {
                        let iv = match r {
                            Bind::Tex(v) => self.view(v, false)?.0,
                            _ => self.dummy_view(u.2, u.3)?,
                        };
                        imgs.push((
                            set,
                            *b,
                            vk::DescriptorType::SAMPLED_IMAGE,
                            vk::DescriptorImageInfo {
                                sampler: vk::Sampler::null(),
                                image_view: iv,
                                image_layout: vk::ImageLayout::GENERAL,
                            },
                        ));
                    }
                }
            }
        }
        // Hidden counters and anything else a storage buffer binding is declared for.
        let declared: Vec<(u32, u32)> =
            d.cs.uses
                .iter()
                .filter(|u| Self::kind_of(u) == 3)
                .map(|u| (u.0, u.1))
                .collect();
        for (set, b) in declared {
            if !bufs.iter().any(|x| x.0 == set && x.1 == b) {
                bufs.push((set, b, self.storage_buffer_info(&Bind::None, set == 3)?));
            }
        }
        let declared_texels: Vec<(u32, u32, u8)> =
            d.cs.uses
                .iter()
                .map(|u| (u.0, u.1, Self::kind_of(u)))
                .filter(|u| matches!(u.2, 5 | 6))
                .collect();
        for (set, b, kind) in declared_texels {
            if !self.texels.iter().any(|x| x.0 == set && x.1 == b) {
                self.texel_binding(set, b, &Bind::None, kind == 6)?;
            }
        }
        for (b, s) in &d.smps {
            let sm = match s {
                Some(w) => self.sampler(w)?,
                None => self.dummy_sampler,
            };
            imgs.push((
                2,
                *b,
                vk::DescriptorType::SAMPLER,
                vk::DescriptorImageInfo {
                    sampler: sm,
                    image_view: vk::ImageView::null(),
                    image_layout: vk::ImageLayout::UNDEFINED,
                },
            ));
        }
        // Samplers and images the shader declares but the title did not bind.
        let declared_img: Vec<(u32, u32, u8, u32, bool)> =
            d.cs.uses
                .iter()
                .map(|u| (u.0, u.1, Self::kind_of(u), u.2, u.3))
                .filter(|u| matches!(u.2, 1 | 2 | 4))
                .collect();
        for (set, b, kind, dim, arrayed) in declared_img {
            if imgs.iter().any(|x| x.0 == set && x.1 == b) {
                continue;
            }
            let info = match kind {
                2 => (
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::DescriptorImageInfo {
                        sampler: vk::Sampler::null(),
                        image_view: self.dummy_view(dim, arrayed)?,
                        image_layout: vk::ImageLayout::GENERAL,
                    },
                ),
                1 => (
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::DescriptorImageInfo {
                        sampler: vk::Sampler::null(),
                        image_view: self.dummy_view(dim, arrayed)?,
                        image_layout: vk::ImageLayout::GENERAL,
                    },
                ),
                _ => (
                    vk::DescriptorType::SAMPLER,
                    vk::DescriptorImageInfo {
                        sampler: self.dummy_sampler,
                        image_view: vk::ImageView::null(),
                        image_layout: vk::ImageLayout::UNDEFINED,
                    },
                ),
            };
            imgs.push((set, b, info.0, info.1));
        }
        let indirect = match &d.indirect {
            Some((args, offset)) => {
                let (bh, o) = self.place(args, 4)?;
                Some((bh, o + *offset as u64))
            }
            None => None,
        };
        let set_handles = self.alloc_sets(&layouts)?;
        self.sets_used += 4;
        let bi: Vec<[vk::DescriptorBufferInfo; 1]> = bufs.iter().map(|b| [b.2]).collect();
        let ii: Vec<[vk::DescriptorImageInfo; 1]> = imgs.iter().map(|b| [b.3]).collect();
        let tv: Vec<_> = self
            .texels
            .drain(..)
            .map(|t| (t.0, t.1, t.2, [t.3]))
            .collect();
        let mut writes = Self::texel_writes(&set_handles, &tv);
        for (i, b) in bufs.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set_handles[b.0 as usize])
                    .dst_binding(b.1)
                    .descriptor_type(if b.0 == 0 {
                        vk::DescriptorType::UNIFORM_BUFFER
                    } else {
                        vk::DescriptorType::STORAGE_BUFFER
                    })
                    .buffer_info(&bi[i]),
            );
        }
        for (i, b) in imgs.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set_handles[b.0 as usize])
                    .dst_binding(b.1)
                    .descriptor_type(b.2)
                    .image_info(&ii[i]),
            );
        }
        self.begin()?;
        self.end_render();
        // SAFETY: recording; the handles live until the flush.
        unsafe {
            dev.update_descriptor_sets(&writes, &[]);
            dev.cmd_bind_pipeline(self.s.cb, vk::PipelineBindPoint::COMPUTE, pipe);
            dev.cmd_bind_descriptor_sets(
                self.s.cb,
                vk::PipelineBindPoint::COMPUTE,
                playout,
                0,
                &set_handles,
                &[],
            );
            match indirect {
                Some((bh, off)) => dev.cmd_dispatch_indirect(self.s.cb, bh, off),
                None => dev.cmd_dispatch(self.s.cb, d.groups[0], d.groups[1], d.groups[2]),
            }
        }
        self.barrier();
        for id in touched {
            if let Some(g) = self.images.get_mut(&id) {
                g.dirty = true;
            }
        }
        self.wrote(&d.uavs);
        self.draws += 1;
        Ok(())
    }

    /// Descriptor sets of `layouts` from the batch's pool; a full pool asks for a flush (the
    /// draw or dispatch is then recorded again into the next batch).
    fn alloc_sets(&self, layouts: &[vk::DescriptorSetLayout]) -> FR<Vec<vk::DescriptorSet>> {
        // SAFETY: the pool belongs to the batch being recorded; the layouts live.
        let r = unsafe {
            self.gpu.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.s.dpool)
                    .set_layouts(layouts),
            )
        };
        match r {
            Err(e) if pool_full(e) => Err(Fail::Flush),
            r => Ok(vk_try("vkAllocateDescriptorSets", r)?),
        }
    }

    /// The zero buffer (`write`: the sink unbound unordered views write into).
    fn dummy_buffer(&mut self, write: bool) -> FR<(vk::Buffer, u64)> {
        let slot = &self.dummy_bufs[write as usize];
        if slot.is_none() {
            // SAFETY: a zeroed host buffer kept for the process.
            let (b, m, p) = unsafe {
                Self::host_buffer(
                    self.gpu,
                    65536,
                    vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER,
                )?
            };
            // SAFETY: the mapping is 65536 bytes.
            unsafe { std::ptr::write_bytes(p, 0, 65536) };
            self.dummy_bufs[write as usize] = Some((b, m));
        }
        Ok((self.dummy_bufs[write as usize].as_ref().unwrap().0, 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::vk::tests::gpu_or_skip;

    fn rt(id: usize, w: u32, h: u32, ver: u64) -> TexSrc {
        TexSrc {
            id,
            ver,
            w,
            h,
            depth: 1,
            dim: 2,
            mips: 1,
            layers: 1,
            format: 28,
            bind: 0x20,
            misc: 0,
            data: std::ptr::null(),
            len: 0,
            subs: vec![(0, w * 4, h)].into(),
        }
    }

    #[test]
    fn attachment_layers_cover_arrays_and_volume_slices() {
        let view = |tex: TexSrc, dim, mip, layer, layers| View {
            tex,
            fmt: 28,
            dim,
            mip,
            mips: 1,
            layer,
            layers,
        };
        let mut arr = rt(1, 8, 8, 1);
        arr.layers = 6;
        assert_eq!(attachment_layers(&view(arr.clone(), 2, 0, 0, u32::MAX)), 6);
        assert_eq!(attachment_layers(&view(arr.clone(), 2, 0, 4, u32::MAX)), 2);
        assert_eq!(attachment_layers(&view(arr, 2, 0, 1, 3)), 3);
        let mut vol = rt(2, 8, 8, 1);
        (vol.dim, vol.depth, vol.mips) = (3, 16, 2);
        assert_eq!(attachment_layers(&view(vol.clone(), 2, 0, 0, u32::MAX)), 16);
        assert_eq!(attachment_layers(&view(vol.clone(), 2, 1, 0, u32::MAX)), 8);
        assert_eq!(attachment_layers(&view(vol, 1, 0, 5, 1)), 1);
        assert_eq!(attachment_layers(&view(rt(3, 4, 4, 1), 1, 0, 0, 1)), 1);
    }

    #[test]
    fn clear_and_read_back() {
        let Some(gpu) = gpu_or_skip() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut r = DxRender::new(gpu).unwrap();
        let t = rt(1, 8, 4, 1);
        let v = View {
            tex: t.clone(),
            fmt: 28,
            dim: 1,
            mip: 0,
            mips: 1,
            layer: 0,
            layers: 1,
        };
        r.clear_color(&v, [1.0, 0.5, 0.0, 1.0]);
        let mut px = vec![0u8; 8 * 4 * 4];
        assert!(r.has_gpu_content(1));
        assert!(r.sync_to_host(&t, &mut px, "test"));
        // 0.5 * 255 = 127.5: Vulkan lets a UNORM conversion round either way (NVIDIA 127, RADV 128)
        for p in [&px[..4], &px[px.len() - 4..]] {
            assert_eq!([p[0], p[2], p[3]], [255, 0, 255]);
            assert!(matches!(p[1], 127 | 128), "green {}", p[1]);
        }
        assert!(!r.has_gpu_content(1));
    }

    /// A pass-through vertex program and a constant red pixel program, through the real
    /// translator, drawn as one oversized triangle.
    #[test]
    fn volume_texture_uploads_and_reads_back() {
        let Some(gpu) = gpu_or_skip() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut r = DxRender::new(gpu).unwrap();
        // 2x2x3 RGBA8: slices one after the other, 8-byte rows.
        let px: Vec<u8> = (0..48).collect();
        let t = TexSrc {
            id: 11,
            ver: 1,
            w: 2,
            h: 2,
            depth: 3,
            dim: 3,
            mips: 1,
            layers: 1,
            format: 28,
            bind: 0x8,
            misc: 0,
            data: px.as_ptr(),
            len: px.len(),
            subs: vec![(0, 8, 6)].into(),
        };
        let v = View {
            tex: t.clone(),
            fmt: 28,
            dim: 5,
            mip: 0,
            mips: 1,
            layer: 0,
            layers: 1,
        };
        assert!(r.view(&v, false).is_ok());
        r.images.get_mut(&11).unwrap().dirty = true;
        let mut back = vec![0u8; 48];
        assert!(r.sync_to_host(&t, &mut back, "test"));
        assert_eq!(back, px);
        r.forget_texture(11);
        r.flush();
    }

    #[test]
    fn buffer_views_see_their_range() {
        let Some(gpu) = gpu_or_skip() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut r = DxRender::new(gpu).unwrap();
        let host = vec![0u8; 1024];
        let mut s = BufSrc {
            id: 1,
            ver: 1,
            data: host.as_ptr(),
            len: host.len(),
            fmt: 0,
            view: (0, 0),
            stable: false,
        };
        let b = vk::Buffer::null();
        let range = |r: &mut DxRender, s: &BufSrc, base, align, w| {
            r.view_range(s, b, base, align, w).ok().unwrap()
        };
        assert_eq!(range(&mut r, &s, 512, 16, false), (b, 512, 1024));
        s.view = (256, 128);
        assert_eq!(range(&mut r, &s, 512, 16, false), (b, 768, 128));
        s.view = (1000, 100);
        assert_eq!(range(&mut r, &s, 0, 8, false), (b, 1000, 24));
        // A writable view the device cannot bind where it starts: the whole buffer.
        s.view = (12, 4);
        assert_eq!(range(&mut r, &s, 0, 16, true), (b, 0, 1024));
        // A read-only one: its bytes copied to an aligned arena offset.
        let host: Vec<u8> = (0..=255).cycle().take(1024).collect();
        let s = BufSrc {
            data: host.as_ptr(),
            view: (12, 8),
            ..s
        };
        let (bh, base) = r.place(&s, 256).ok().unwrap();
        let (vb, off, len) = r.view_range(&s, bh, base, 16, false).ok().unwrap();
        assert_eq!((vb, len), (r.s.arena, 8));
        assert!(off.is_multiple_of(16));
        // SAFETY: inside the arena mapping.
        let got = unsafe { std::slice::from_raw_parts(r.s.arena_ptr.add(off as usize), 8) };
        assert_eq!(got, &host[12..20]);
    }

    /// A constant buffer filled by a GPU copy from a ring is bound in place: a draw
    /// recorded after the copy (same submission, or a later one on the same queue) reads
    /// the copied bytes, not a snapshot taken when the command list was recorded.
    #[test]
    fn gpu_copied_constant_buffer_binds_in_place() {
        let Some(gpu) = gpu_or_skip() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut r = DxRender::new(gpu).unwrap();
        let ring: Vec<u8> = (0..208u8).collect();
        let zeros = vec![0u8; 208];
        let ring_src = BufSrc {
            id: 1,
            ver: 1,
            data: ring.as_ptr(),
            len: 208,
            fmt: 0,
            view: (0, 0),
            stable: false,
        };
        let cb_src = BufSrc {
            id: 2,
            ver: 1,
            data: zeros.as_ptr(),
            len: 208,
            fmt: 0,
            view: (0, 0),
            stable: false,
        };
        // The ring's last writer was the GPU: the ring->CB copy goes on the GPU.
        r.make_resident(&ring_src).ok().unwrap();
        r.gbufs.get_mut(&1).unwrap().dirty = true;
        // (a) copy and the draw that reads the CB, recorded into the same submission.
        assert!(r.copy_buffer(&ring_src, &cb_src, 0, 0, 208));
        let (bh, off) = r.place(&cb_src, 256).ok().unwrap();
        assert_eq!((bh, off), (r.gbufs.get(&2).unwrap().buffer, 0));
        let mut back = vec![0u8; 208];
        r.buffer_to_host(2, 2, &mut back, "test");
        assert_eq!(back, ring);
        // (b) the copy in an earlier submission on the same queue.
        r.flush();
        assert!(r.copy_buffer(&ring_src, &cb_src, 0, 0, 208));
        let (bh, off) = r.place(&cb_src, 256).ok().unwrap();
        assert_eq!((bh, off), (r.gbufs.get(&2).unwrap().buffer, 0));
        let mut back = vec![0u8; 208];
        r.buffer_to_host(2, 3, &mut back, "test");
        assert_eq!(back, ring);
        r.forget_buffer(1);
        r.forget_buffer(2);
        r.flush();
    }

    #[test]
    fn unbound_views_read_zeros_apart_from_unbound_writes() {
        let Some(gpu) = gpu_or_skip() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut r = DxRender::new(gpu).unwrap();
        let read = r.storage_buffer_info(&Bind::None, false).ok().unwrap();
        let write = r.storage_buffer_info(&Bind::None, true).ok().unwrap();
        // Writes through an unbound unordered view never land where unbound reads look.
        assert_ne!(read.buffer, write.buffer);
        // Shorter than any element: the view's length reads as 0.
        assert_eq!((read.range, write.range), (1, 1));
        assert_eq!(r.dummy_buffer(false).ok().unwrap().0, read.buffer);
    }

    #[test]
    fn full_descriptor_pool_asks_for_a_flush() {
        assert!(pool_full(vk::Result::ERROR_OUT_OF_POOL_MEMORY));
        assert!(pool_full(vk::Result::ERROR_FRAGMENTED_POOL));
        assert!(!pool_full(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY));
        let Some(gpu) = gpu_or_skip() else { return };
        // lavapipe segfaults inside vkAllocateDescriptorSets on an exhausted pool instead of
        // returning ERROR_OUT_OF_POOL_MEMORY, so the exhaustion cannot run on a CPU driver.
        if gpu.name().to_lowercase().contains("llvmpipe") {
            return;
        }
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut r = DxRender::new(gpu).unwrap();
        // Exhaust the batch's pool with a one-binding layout, then expect a flush request;
        // the next batch's pool serves again.
        let (layouts, _) = r
            .layouts_for(&[(1, 0, 3)], vk::ShaderStageFlags::COMPUTE)
            .unwrap();
        let mut full = false;
        for _ in 0..1_000_000 {
            match r.alloc_sets(&layouts) {
                Ok(_) => {}
                Err(Fail::Flush) => {
                    full = true;
                    break;
                }
                Err(Fail::Skip(e)) => panic!("{e}"),
            }
        }
        assert!(full);
        r.begin().unwrap();
        r.flush();
        assert!(r.alloc_sets(&layouts).is_ok());
    }

    #[test]
    fn d3d11_pipelines_ask_for_robust_access() {
        let r = robustness();
        let buf = vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2;
        assert_eq!(
            (r.storage_buffers, r.uniform_buffers, r.vertex_inputs),
            (buf, buf, buf)
        );
        assert_eq!(
            r.images,
            vk::PipelineRobustnessImageBehaviorEXT::ROBUST_IMAGE_ACCESS_2
        );
        // The test boxes offer it (NVIDIA 620, RADV): the GPU tests' pipelines are built with it.
        let Some(gpu) = gpu_or_skip() else { return };
        eprintln!("robust D3D11 pipelines: {}", gpu.caps.robust_pipelines);
    }

    #[test]
    fn textures_copy_on_the_gpu() {
        let Some(gpu) = gpu_or_skip() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut r = DxRender::new(gpu).unwrap();
        // 4x4 RGBA8 source with distinct texels, an empty destination of the same shape.
        let px: Vec<u8> = (0..64).collect();
        let tex = |id, data: &[u8]| TexSrc {
            id,
            ver: 1,
            w: 4,
            h: 4,
            depth: 1,
            dim: 2,
            mips: 1,
            layers: 1,
            format: 28,
            bind: 0x8,
            misc: 0,
            data: data.as_ptr(),
            len: data.len(),
            subs: vec![(0, 16, 4)].into(),
        };
        let src = tex(21, &px);
        let zero = vec![0u8; 64];
        let dst = tex(22, &zero);
        // Without a device image the host copy is the copy.
        assert!(!r.copy_texture(&src, &dst, None));
        assert!(r
            .view(
                &View {
                    tex: src.clone(),
                    fmt: 28,
                    dim: 1,
                    mip: 0,
                    mips: 1,
                    layer: 0,
                    layers: 1
                },
                false
            )
            .is_ok());
        assert!(r.copy_texture(&src, &dst, None));
        let mut back = vec![0u8; 64];
        assert!(r.sync_to_host(&dst, &mut back, "test"));
        assert_eq!(back, px);
        // Texel (1, 1) of the source into texel (3, 0) of the destination.
        assert!(r.copy_texture(&src, &dst, Some((0, 0, [3, 0, 0], [1, 1, 0, 2, 2, 1]))));
        assert!(r.sync_to_host(&dst, &mut back, "test"));
        assert_eq!(&back[12..16], &px[20..24]);
        r.forget_texture(21);
        r.forget_texture(22);
        r.flush();
    }

    #[test]
    fn staging_copies_reach_the_host_with_their_batch() {
        let Some(gpu) = gpu_or_skip() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut r = DxRender::new(gpu).unwrap();
        let px: Vec<u8> = (0..64).collect();
        let tex = |id, bind, data: &[u8]| TexSrc {
            id,
            ver: 1,
            w: 4,
            h: 4,
            depth: 1,
            dim: 2,
            mips: 1,
            layers: 1,
            format: 28,
            bind,
            misc: 0,
            data: data.as_ptr(),
            len: data.len(),
            subs: vec![(0, 16, 4)].into(),
        };
        let src = tex(31, 0x28, &px);
        let zero = vec![0u8; 64];
        let staging = tex(32, 0, &zero);
        let v = View {
            tex: src.clone(),
            fmt: 28,
            dim: 1,
            mip: 0,
            mips: 1,
            layer: 0,
            layers: 1,
        };
        assert!(r.view(&v, false).is_ok());
        assert!(r.copy_texture(&src, &staging, None));
        // The copy is still being recorded: a DO_NOT_WAIT map is refused and submits it.
        assert!(!r.texture_ready(32));
        assert!(!r.recording);
        let mut back = vec![0u8; 64];
        let reads = stats::READBACKS.load(std::sync::atomic::Ordering::Relaxed);
        assert!(r.sync_to_host(&staging, &mut back, "test"));
        assert_eq!(back, px);
        assert!(stats::READBACKS.load(std::sync::atomic::Ordering::Relaxed) > reads);
        assert!(r.texture_ready(32));
        r.forget_texture(31);
        r.forget_texture(32);
        r.flush();
    }

    #[test]
    fn generate_mips_fills_the_chain() {
        let Some(gpu) = gpu_or_skip() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut r = DxRender::new(gpu).unwrap();
        // 4x4 RGBA8, 3 mips: the top one a flat colour, the others zero.
        let mut px = [0u8; 64 + 16 + 4];
        for p in px[..64].chunks_mut(4) {
            p.copy_from_slice(&[200, 100, 50, 255]);
        }
        let t = TexSrc {
            id: 12,
            ver: 1,
            w: 4,
            h: 4,
            depth: 1,
            dim: 2,
            mips: 3,
            layers: 1,
            format: 28,
            bind: 0x28,
            misc: 1,
            data: px.as_ptr(),
            len: px.len(),
            subs: vec![(0, 16, 4), (64, 8, 2), (80, 4, 1)].into(),
        };
        let v = View {
            tex: t.clone(),
            fmt: 28,
            dim: 1,
            mip: 0,
            mips: u32::MAX,
            layer: 0,
            layers: u32::MAX,
        };
        assert!(r.generate_mips(&v));
        assert!(r.has_gpu_content(12));
        let mut back = vec![0u8; px.len()];
        assert!(r.sync_to_host(&t, &mut back, "test"));
        assert_eq!(&back[64..68], &[200, 100, 50, 255]);
        assert_eq!(&back[80..84], &[200, 100, 50, 255]);
        r.forget_texture(12);
        r.flush();
    }

    #[test]
    fn resident_buffers_keep_gpu_writes() {
        let Some(gpu) = gpu_or_skip() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut r = DxRender::new(gpu).unwrap();
        let mut host = vec![1u8; 64];
        let src = |host: &Vec<u8>, ver| BufSrc {
            id: 21,
            ver,
            data: host.as_ptr(),
            len: host.len(),
            fmt: 0,
            view: (0, 0),
            stable: false,
        };
        let b = src(&host, 1);
        let info = r.storage_buffer_info(&Bind::Buf(b), true).ok().unwrap();
        assert_eq!(info.offset, 0);
        // A shader write (the mapping stands for it), then the batch ends.
        let g = r.gbufs.get(&21).unwrap();
        unsafe { std::ptr::write_bytes(g.ptr, 7, 64) };
        r.wrote(&[(0, Bind::Buf(b))]);
        assert!(r.buffer_dirty(21));
        r.flush();
        // A later batch reads the GPU's bytes, not the stale host copy.
        assert_eq!(r.place(&b, 16).ok().unwrap().0, info.buffer);
        let g = r.gbufs.get(&21).unwrap();
        assert_eq!(unsafe { *g.ptr }, 7);
        // The host copy catches up on demand.
        r.buffer_to_host(21, 1, &mut host, "test");
        assert!(host.iter().all(|&x| x == 7));
        assert!(!r.buffer_dirty(21));
        // A host change while the batch uses the buffer asks for a flush first.
        assert!(r.place(&src(&host, 1), 16).is_ok());
        host[0] = 9;
        assert!(matches!(r.place(&src(&host, 2), 16), Err(Fail::Flush)));
        r.flush();
        assert!(r.place(&src(&host, 2), 16).is_ok());
        assert_eq!(unsafe { *r.gbufs.get(&21).unwrap().ptr }, 9);
        r.forget_buffer(21);
        r.flush();
    }

    #[test]
    fn gpu_written_buffers_copy_on_the_gpu() {
        let Some(gpu) = gpu_or_skip() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut r = DxRender::new(gpu).unwrap();
        let (a, mut b) = (vec![1u8; 64], vec![0u8; 32]);
        let src = BufSrc {
            id: 31,
            ver: 1,
            data: a.as_ptr(),
            len: 64,
            fmt: 0,
            view: (0, 0),
            stable: false,
        };
        let dst = BufSrc {
            id: 32,
            data: b.as_ptr(),
            len: 32,
            ..src
        };
        // Host-only bytes: the host copies serve.
        assert!(!r.copy_buffer(&src, &dst, 0, 0, u64::MAX));
        assert!(r.storage_buffer_info(&Bind::Buf(src), true).is_ok());
        unsafe { std::ptr::write_bytes(r.gbufs.get(&31).unwrap().ptr, 5, 64) };
        r.wrote(&[(0, Bind::Buf(src))]);
        assert!(r.copy_buffer(&src, &dst, 8, 4, 16));
        // Recorded, not submitted: not ready, and asking submits it.
        assert!(!r.buffer_ready(32));
        r.finish();
        assert!(r.buffer_ready(32));
        r.buffer_to_host(32, 1, &mut b, "test");
        assert_eq!(&b[..4], &[0; 4]);
        assert!(b[4..20].iter().all(|&x| x == 5));
        assert_eq!(&b[20..], &[0; 12]);
        r.forget_buffer(31);
        r.forget_buffer(32);
        r.flush();
    }

    #[test]
    fn draws_a_triangle() {
        use crate::dxbc::container::{build, parse};
        use crate::dxbc::decode::{build::*, decode};
        let spv = |kind: u32, insts: &[Vec<u32>], id: u64| {
            let blob = build(&[(b"SHEX", shex(kind, 4, insts))]);
            let c = parse(&blob).unwrap();
            let p = decode(c.program().unwrap()).unwrap();
            let words = crate::dxbc::translate::translate(&c, &p).unwrap();
            let uses = scan_bindings(&words);
            Spv { id, words, uses }
        };
        let vs = spv(
            1,
            &[
                op(95, 0, &[&mask(1, 0xf, &[0])], &[]),
                op(103, 0, &[&mask(2, 0xf, &[0])], &[1]),
                op(104, 0, &[], &[1]),
                op(
                    54,
                    0,
                    &[&mask(2, 0xf, &[0]), &swz(1, [0, 1, 2, 3], &[0])],
                    &[],
                ),
                op(62, 0, &[], &[]),
            ],
            1,
        );
        let imm = |v: [f32; 4]| {
            let mut t = vec![2 | (4 << 12)];
            t.extend(v.iter().map(|f| f.to_bits()));
            t
        };
        let ps = spv(
            0,
            &[
                op(101, 0, &[&mask(2, 0xf, &[0])], &[]),
                op(
                    54,
                    0,
                    &[&mask(2, 0xf, &[0]), &imm([1.0, 0.0, 0.0, 1.0])],
                    &[],
                ),
                op(62, 0, &[], &[]),
            ],
            2,
        );
        let Some(gpu) = gpu_or_skip() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut r = DxRender::new(gpu).unwrap();
        let t = rt(7, 8, 8, 1);
        let view = View {
            tex: t.clone(),
            fmt: 28,
            dim: 1,
            mip: 0,
            mips: 1,
            layer: 0,
            layers: 1,
        };
        r.clear_color(&view, [0.0, 1.0, 0.0, 1.0]);
        let verts: [f32; 12] = [
            -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
        ];
        let draw = Draw {
            key: PipeKey {
                vs: 1,
                ps: 2,
                hs: 0,
                ds: 0,
                attrs: vec![VAttr {
                    loc: 0,
                    fmt: 2,
                    offset: 0,
                    slot: 0,
                    instance: false,
                }],
                strides: vec![(0, 16)],
                topo: 4,
                raster: RasterKey {
                    fill: 3,
                    cull: 1,
                    ccw: false,
                    bias: 0,
                    bias_clamp: 0,
                    slope: 0,
                    clip: true,
                },
                blend: BlendKey {
                    rts: [BlendRt {
                        mask: 15,
                        ..Default::default()
                    }; 8],
                },
                depth: DepthKey::default(),
                colors: vec![vk::Format::R8G8B8A8_UNORM.as_raw()],
                depth_fmt: 0,
            },
            vs: &vs,
            ps: Some(&ps),
            hs: None,
            ds: None,
            vbs: vec![(
                0,
                BufSrc {
                    id: 9,
                    ver: 1,
                    data: verts.as_ptr() as *const u8,
                    len: 48,
                    fmt: 0,
                    view: (0, 0),
                    stable: false,
                },
                0,
            )],
            ib: None,
            cbs: vec![],
            srvs: vec![],
            smps: vec![],
            uavs: vec![],
            rtvs: vec![Some(view)],
            dsv: None,
            viewport: [0.0, 0.0, 8.0, 8.0, 0.0, 1.0],
            scissor: None,
            blend_factor: [1.0; 4],
            stencil_ref: 0,
            call: Call::Draw {
                vertices: 3,
                instances: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        };
        assert!(r.draw(&draw));
        // A draw writing the vertex buffer through an unordered view, then draws reading it:
        // the first reader starts a new pass (behind a barrier), the next one stays in it.
        let writer = Draw {
            uavs: vec![(0, Bind::Buf(draw.vbs[0].1))],
            ..draw.clone()
        };
        assert!(r.draw(&writer));
        assert_eq!(r.pass_writes, vec![9]);
        assert!(r.reads_pass_writes(&draw));
        assert!(r.draw(&draw));
        assert!(r.pass_writes.is_empty() && r.rendering.is_some());
        assert!(!r.reads_pass_writes(&draw));
        let mut px = vec![0u8; 8 * 8 * 4];
        assert!(r.sync_to_host(&t, &mut px, "test"));
        assert_eq!(
            &px[(4 * 8 + 4) * 4..][..4],
            &[255, 0, 0, 255],
            "pixel at the centre"
        );
    }

    #[test]
    fn draws_a_tessellated_triangle() {
        use crate::dxbc::container::{build, parse};
        use crate::dxbc::decode::{build::*, decode};
        let spv = |kind: u32, insts: &[Vec<u32>], id: u64| {
            let blob = build(&[(b"SHEX", shex(kind, 5, insts))]);
            let c = parse(&blob).unwrap();
            let p = decode(c.program().unwrap()).unwrap();
            let words = crate::dxbc::translate::translate(&c, &p).unwrap();
            let uses = scan_bindings(&words);
            Spv { id, words, uses }
        };
        // vs: o0 = v0 (a plain location output, not a position)
        let vs = spv(
            1,
            &[
                op(95, 0, &[&mask(1, 0xf, &[0])], &[]),
                op(101, 0, &[&mask(2, 0xf, &[0])], &[]),
                op(
                    54,
                    0,
                    &[&mask(2, 0xf, &[0]), &swz(1, [0, 1, 2, 3], &[0])],
                    &[],
                ),
                op(62, 0, &[], &[]),
            ],
            1,
        );
        let imm4 = |v: [f32; 4]| {
            let mut t = vec![2 | (4 << 12)];
            t.extend(v.iter().map(|f| f.to_bits()));
            t
        };
        // hull: a control point phase copying vicp[vOutputControlPointID][0], one fork phase per
        // edge and inside level (all 1.0: the patch itself)
        let by_invocation = {
            let s = 1u32 << 2 | 2 << 4 | 3 << 6;
            // 4-component swizzle operand of vicp, first index relative, second the register
            vec![
                2 | 1 << 2 | s << 4 | 25 << 12 | 2 << 20 | 2 << 22,
                1 | 22 << 12,
                0,
            ]
        };
        let mut hs = vec![
            op(113, 0, &[], &[]),
            op(147, 3, &[], &[]),
            op(148, 3, &[], &[]),
            op(149, 2, &[], &[]),
            op(150, 1, &[], &[]),
            op(151, 4, &[], &[]),
            op(114, 0, &[], &[]),
            op(95, 0, &[&mask(25, 0xf, &[3, 0])], &[]),
            op(101, 0, &[&mask(2, 0xf, &[0])], &[]),
            op(54, 0, &[&mask(2, 0xf, &[0]), &by_invocation], &[]),
            op(62, 0, &[], &[]),
            op(115, 0, &[], &[]),
        ];
        for (reg, sv) in [(0, 17), (1, 18), (2, 19), (3, 20)] {
            hs.push(op(103, 0, &[&mask(2, 1, &[reg])], &[sv]));
        }
        for reg in 0..4 {
            hs.push(op(54, 0, &[&mask(2, 1, &[reg]), &imm4([1.0; 4])], &[]));
        }
        hs.push(op(62, 0, &[], &[]));
        let hs = spv(3, &hs, 3);
        // domain: o0 = sum of the control points weighted by the barycentric coordinates
        let cp = |k: u32| swz(25, [0, 1, 2, 3], &[k, 0]);
        let ds = spv(
            4,
            &[
                op(149, 2, &[], &[]),
                op(147, 3, &[], &[]),
                op(95, 0, &[&mask(28, 7, &[])], &[]),
                op(95, 0, &[&mask(25, 0xf, &[3, 0])], &[]),
                op(103, 0, &[&mask(2, 0xf, &[0])], &[1]),
                op(104, 0, &[], &[1]),
                op(
                    56,
                    0,
                    &[&mask(0, 0xf, &[0]), &cp(1), &swz(28, [1; 4], &[])],
                    &[],
                ),
                op(
                    50,
                    0,
                    &[
                        &mask(0, 0xf, &[0]),
                        &cp(0),
                        &swz(28, [0; 4], &[]),
                        &swz(0, [0, 1, 2, 3], &[0]),
                    ],
                    &[],
                ),
                op(
                    50,
                    0,
                    &[
                        &mask(2, 0xf, &[0]),
                        &cp(2),
                        &swz(28, [2; 4], &[]),
                        &swz(0, [0, 1, 2, 3], &[0]),
                    ],
                    &[],
                ),
                op(62, 0, &[], &[]),
            ],
            4,
        );
        let ps = spv(
            0,
            &[
                op(101, 0, &[&mask(2, 0xf, &[0])], &[]),
                op(
                    54,
                    0,
                    &[&mask(2, 0xf, &[0]), &imm4([1.0, 0.0, 0.0, 1.0])],
                    &[],
                ),
                op(62, 0, &[], &[]),
            ],
            2,
        );
        let Some(gpu) = gpu_or_skip() else { return };
        let gpu: &'static Gpu = Box::leak(Box::new(gpu));
        let mut r = DxRender::new(gpu).unwrap();
        let t = rt(8, 8, 8, 1);
        let view = View {
            tex: t.clone(),
            fmt: 28,
            dim: 1,
            mip: 0,
            mips: 1,
            layer: 0,
            layers: 1,
        };
        r.clear_color(&view, [0.0, 1.0, 0.0, 1.0]);
        let verts: [f32; 12] = [
            -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
        ];
        let draw = Draw {
            key: PipeKey {
                vs: 1,
                ps: 2,
                hs: 3,
                ds: 4,
                attrs: vec![VAttr {
                    loc: 0,
                    fmt: 2,
                    offset: 0,
                    slot: 0,
                    instance: false,
                }],
                strides: vec![(0, 16)],
                // a patch list of three control points
                topo: 35,
                raster: RasterKey {
                    fill: 3,
                    cull: 1,
                    ccw: false,
                    bias: 0,
                    bias_clamp: 0,
                    slope: 0,
                    clip: true,
                },
                blend: BlendKey {
                    rts: [BlendRt {
                        mask: 15,
                        ..Default::default()
                    }; 8],
                },
                depth: DepthKey::default(),
                colors: vec![vk::Format::R8G8B8A8_UNORM.as_raw()],
                depth_fmt: 0,
            },
            vs: &vs,
            ps: Some(&ps),
            hs: Some(&hs),
            ds: Some(&ds),
            vbs: vec![(
                0,
                BufSrc {
                    id: 9,
                    ver: 1,
                    data: verts.as_ptr() as *const u8,
                    len: 48,
                    fmt: 0,
                    view: (0, 0),
                    stable: false,
                },
                0,
            )],
            ib: None,
            cbs: vec![],
            srvs: vec![],
            smps: vec![],
            uavs: vec![],
            rtvs: vec![Some(view)],
            dsv: None,
            viewport: [0.0, 0.0, 8.0, 8.0, 0.0, 1.0],
            scissor: None,
            blend_factor: [1.0; 4],
            stencil_ref: 0,
            call: Call::Draw {
                vertices: 3,
                instances: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        };
        assert!(r.draw(&draw));
        let mut px = vec![0u8; 8 * 8 * 4];
        assert!(r.sync_to_host(&t, &mut px, "test"));
        assert_eq!(
            &px[(4 * 8 + 4) * 4..][..4],
            &[255, 0, 0, 255],
            "pixel at the centre"
        );
    }

    #[test]
    fn graphics_signature_merges_stages_and_kinds() {
        // set 1: pixel structured buffer (255), vertex texture; set 3: storage image.
        let vs = [(0, 0, 1, false), (1, 3, 1, false), (1, 3, 1, false)];
        let ps = [
            (0, 14, 1, false),
            (1, 134, 255, false),
            (2, 16, 1, false),
            (3, 0, 102, false),
        ];
        let sig = DxRender::sig_of(&vs, &ps);
        assert_eq!(
            sig,
            [
                (0, 0, 0),
                (0, 14, 0),
                (1, 3, 1),
                (1, 134, 3),
                (2, 16, 4),
                (3, 0, 2)
            ]
        );
    }

    #[test]
    fn binding_scan_finds_sets() {
        // OpDecorate %1 DescriptorSet 1, OpDecorate %1 Binding 129, OpVariable %9 %1 UniformConstant
        let w = [
            0x0723_0203,
            0,
            0,
            10,
            0, // header
            (4 << 16) | 71,
            1,
            34,
            1,
            (4 << 16) | 71,
            1,
            33,
            129,
            (4 << 16) | 59,
            9,
            1,
            0,
        ];
        assert_eq!(scan_bindings(&w), vec![(1, 129, 1, false)]);
    }
}
