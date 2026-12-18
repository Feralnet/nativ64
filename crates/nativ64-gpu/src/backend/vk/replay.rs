//! Replay of the title's recorded command streams (G3): render targets and textures as
//! device-local images made on first use, clears, copies and barriers executed, draws replayed
//! when they can be (`draw.rs`, chunk 10a), compute dispatches likewise (`compute.rs`, chunk
//! 10c), mesh dispatches likewise (`draw.rs`); `ExecuteIndirect` through both (`indirect.rs`).
//! Images are always in `GENERAL` layout, so a title barrier is one conservative global memory barrier, never a layout change.
//!
//! Buffers are the title's own memory. Buffer copies and fills run on the GPU, in stream order
//! between global barriers, through the title memory imports, so they see what earlier
//! dispatches and bottom-of-pipe writes of the same submission wrote and are seen by later
//! ones; a range that cannot be imported falls back to a CPU copy at record time.
//! Every submission waits for the GPU to be idle, after a barrier that makes the GPU's writes
//! to title memory visible to the host.
//!
//! Chunk 10b: an image is owned by the host (its content is the title's memory, uploaded by
//! `textures.rs` when it is sampled or copied from) until it has been a render or depth target,
//! a clear or copy destination (then the GPU's: its host memory is stale and never read again).

use super::bindless::buffer_view;
use super::draw::ClearValue;
use super::format::{self, FormatInfo};
use super::imgheap::{ImageHeap, ImageMem};
use super::readback::Written;
use super::rgb9e5;
use super::textures::TexState;
use super::{log_once, log_once_pattern, vk_try, Gpu, Result, VkError};
use crate::d3d12::command::{Command, CopyLocation, Rect};
use crate::d3d12::descriptor::{view, View};
use crate::d3d12::resource::{info_of, ResourceDesc};
use crate::fx::{HashMap, HashSet};
use crate::texture::Layout;
use ash::{vk, Device};
use std::mem::Discriminant;

/// `NATIV64_WAIT_TRACE` probe: a `Wait{32,64}BitValueX` met at record time (the GPU thread),
/// with the value its address holds then (first 60, then every 2000th).
fn trace_wait_value(address: u64, comparison: u32, reference: u64, mask: u64, wide: bool) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("NATIV64_WAIT_TRACE").is_some()) {
        return;
    }
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n > 60 && !n.is_multiple_of(2000) {
        return;
    }
    let len = if wide { 8 } else { 4 };
    let now = if address != 0 && committed(address as usize, len) {
        // SAFETY: committed title memory, read once as plain bytes
        let v = unsafe {
            if wide {
                (address as *const u64).read_volatile()
            } else {
                u64::from((address as *const u32).read_volatile())
            }
        };
        format!("{v:#x}")
    } else {
        "not committed".into()
    };
    eprintln!(
        "nativ64-gpu: wait value #{n}: address {address:#x} comparison {comparison} reference \
         {reference:#x} mask {mask:#x} wide {wide} now {now}"
    );
}

/// Whether `size` bytes at `at` are committed pages of the title's memory.
pub(super) fn committed(at: usize, size: usize) -> bool {
    let ok = size == 0 || nativ64::api_ms_win_core_memory::is_committed(at, size);
    if ok {
        super::capture::note(at as u64, size as u64);
    }
    ok
}

/// `D3D12_RESOURCE_DIMENSION_BUFFER` and `..._TEXTURE2D`.
const BUFFER: u32 = 1;
const TEXTURE1D: u32 = 2;
const TEXTURE2D: u32 = 3;
const TEXTURE3D: u32 = 4;

/// Check the depth/array field before any image allocation. A volume has one array
/// layer; its depth is limited independently of maxImageArrayLayers.
fn image_depth(desc: &ResourceDesc, limits: &vk::PhysicalDeviceLimits) -> Result<u32> {
    let n = u32::from(desc.depth_or_array_size).max(1);
    let (dimension, device_max) = if desc.dimension == TEXTURE3D {
        ("3D depth", limits.max_image_dimension3_d)
    } else {
        ("array layers", limits.max_image_array_layers)
    };
    // D3D12 bounds both array size and 3D depth at 2048.
    let max = device_max.min(2048);
    if n > max {
        return Err(VkError::ImageLimit {
            dimension,
            requested: n,
            max,
        });
    }
    Ok(n)
}

/// The most evicted addresses `VkBackend::evicted_at` remembers.
const EVICTED_CAP: usize = 1 << 16;
/// How long a submission's recording runs before it counts as holding the title up.
const LONG_RECORD: std::time::Duration = std::time::Duration::from_millis(500);
/// `TitleImage::frame` of an image no draw used.
pub(super) const NEVER: u64 = u64::MAX;
/// The resource flags of what the GPU writes: render target, depth stencil, unordered access.
pub(super) const GPU_WRITABLE: u32 = 0x7;

/// The part of the image budget the textures only a whole-heap shader could read may fill: the
/// rest stays free for what the draws' tables name next.
pub(super) fn extra_budget(budget: u64) -> u64 {
    budget - budget / 8
}

/// A device-local image standing for one title resource.
pub(super) struct TitleImage {
    pub(super) image: vk::Image,
    pub(super) memory: ImageMem,
    pub(super) desc: ResourceDesc,
    pub(super) info: FormatInfo,
    /// The title memory the resource covers (its GPU address).
    pub(super) address: u64,
    /// The console layout of the host memory; None when `texture/` does not handle it.
    pub(super) layout: Option<Layout>,
    /// The GPU wrote the image: the host memory is stale and never read again.
    pub(super) gpu_owned: bool,
    /// Hash of the host memory at the last upload.
    pub(super) uploaded: Option<u64>,
    /// How many times it was uploaded.
    pub(super) uploads: u32,
    /// The submission whose host memory was last looked at (hashed).
    pub(super) seen: u64,
    /// The submission that last used the image (eviction spares the current one's).
    pub(super) touched: u64,
    /// The presented frame count when a draw last used the image (eviction spares the current
    /// frame's); `NEVER` for one only a whole-heap shader could read.
    pub(super) frame: u64,
    /// Bytes of device memory (`vkGetImageMemoryRequirements`).
    pub(super) size: u64,
    /// What the write watch told this image's pages last.
    pub(super) watched: super::watch::Cursor,
    /// The sampled views made of the image, by description (storage views too, with the
    /// top bit of the first word set).
    pub(super) views: HashMap<super::textures::TexKey, vk::ImageView>,
    /// The image has `STORAGE` usage (unordered access, chunk 10c).
    pub(super) storage: bool,
    /// The colour image that stands for a depth plane in unordered access (`twin.rs`).
    pub(super) twin: Option<super::twin::Twin>,
    /// An image at the same address was evicted before this one was made (upload counters).
    pub(super) reborn: bool,
}

/// The copyable part of a `TitleImage`, used while recording.
#[derive(Clone, Copy)]
pub(super) struct Img {
    pub(super) image: vk::Image,
    pub(super) info: FormatInfo,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) mips: u32,
    /// Array layers (1 for a 3D image).
    pub(super) layers: u32,
    /// Depth of a 3D image, 1 otherwise.
    pub(super) depth: u32,
}

/// Mip levels of a texture description (0 means the whole chain).
pub(super) fn mip_count(desc: &ResourceDesc) -> u32 {
    match u32::from(desc.mip_levels) {
        0 => {
            let mut biggest = (desc.width as u32).max(desc.height);
            if desc.dimension == TEXTURE3D {
                biggest = biggest.max(u32::from(desc.depth_or_array_size));
            }
            32 - biggest.max(1).leading_zeros()
        }
        n => n,
    }
}

impl TitleImage {
    pub(super) fn img(&self) -> Img {
        let n = u32::from(self.desc.depth_or_array_size).max(1);
        let volume = self.desc.dimension == TEXTURE3D;
        Img {
            image: self.image,
            info: self.info,
            width: self.desc.width as u32,
            height: self.desc.height,
            mips: mip_count(&self.desc),
            layers: if volume { 1 } else { n },
            depth: if volume { n } else { 1 },
        }
    }
}

/// A host-visible buffer that lives until the submission using it is done.
pub(super) struct Staging {
    buffer: vk::Buffer,
    pub(super) memory: vk::DeviceMemory,
}

fn status_mib(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|t| {
            t.lines().find_map(|l| {
                l.strip_prefix(key)?
                    .trim()
                    .trim_end_matches("kB")
                    .trim()
                    .parse::<u64>()
                    .ok()
            })
        })
        .unwrap_or(0)
        >> 10
}

/// The host memory of the process, for the memory line: anonymous and shared (memfd) resident
/// sizes, the pool's pages held by the title against what its file really holds, and what
/// returning the allocator's free pages to the system gave back (`malloc_trim`).
fn host_memory_note() -> String {
    let before = status_mib("RssAnon:");
    // SAFETY: plain glibc call; nothing else reads the arenas' free memory.
    unsafe { libc::malloc_trim(0) };
    let after = status_mib("RssAnon:");
    let (held, file) = crate::xmem::pool_usage();
    // malloc's share of the anon (ours, the driver's and the title's CRT heap all use it): in
    // use (of which mmapped chunks), and held free in the arenas
    // SAFETY: plain glibc call.
    let m = unsafe { libc::mallinfo2() };
    format!(
        "host: anon {after} MiB (trim freed {} MiB; malloc in use {} MiB, of it mmapped {} MiB, \
         free {} MiB), shmem {} MiB, xmem pages {} MiB, xmem file {} MiB, pipeline objects {} \
         ({} MiB copied); {}",
        before.saturating_sub(after),
        m.uordblks.saturating_add(m.hblkhd) >> 20,
        m.hblkhd >> 20,
        m.fordblks >> 20,
        status_mib("RssShmem:"),
        held >> 20,
        file >> 20,
        crate::d3d12::pipeline::live().0,
        crate::d3d12::pipeline::live().1 >> 20,
        crate::xmem::pool_breakdown()
    )
}

/// Bytes of title memory that were not resident when a texture hash or a GPU import first
/// read them (`absent_bytes`): over the title's shared pool, pages our reads or the import's
/// pinning brought in (an anonymous page read is the zero page and costs nothing).
pub(super) static ABSENT_HASHED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(super) static ABSENT_IMPORTED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// How many bytes of the pages over `at..at + len` are not resident (`mincore`); 0 when the
/// kernel cannot tell.
pub(super) fn absent_bytes(at: usize, len: usize) -> u64 {
    const PAGE: usize = 4096;
    if len == 0 {
        return 0;
    }
    let start = at & !(PAGE - 1);
    let span = (at + len).next_multiple_of(PAGE) - start;
    let mut v = vec![0u8; span / PAGE];
    // SAFETY: `v` holds one byte per page of the page-aligned range.
    if unsafe { libc::mincore(start as *mut libc::c_void, span, v.as_mut_ptr()) } != 0 {
        return 0;
    }
    v.iter().filter(|&&b| b & 1 == 0).count() as u64 * PAGE as u64
}

/// Frees staging buffers whose submission has completed (or failed before using them).
fn free_staging(gpu: &Gpu, staging: Vec<Staging>) {
    for s in staging {
        // SAFETY: see above.
        unsafe {
            gpu.device.destroy_buffer(s.buffer, None);
            gpu.device.free_memory(s.memory, None);
        }
    }
}

/// What a replay has seen so far (for logs and tests).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplayStats {
    pub lists: u64,
    pub commands: u64,
    pub clears: u64,
    pub copies: u64,
    /// `Draw`, `DrawIndexed` and `ExecuteIndirect` commands seen.
    pub draws: u64,
    /// Draws recorded into Vulkan (the rest are in `draw_skips`, or indirect).
    pub drawn: u64,
    pub draw_skips: super::draw::DrawSkips,
    /// `Dispatch`, `DispatchMesh` and `DispatchMeshX` commands seen.
    pub dispatches: u64,
    /// Compute dispatches recorded into Vulkan (the rest are in `dispatch_skips`, or mesh).
    pub dispatched: u64,
    /// Candidate records passed through GPU sanitization; actual modifications stay on GPU.
    pub indirect_sanitized: u64,
    /// Peak scratch bytes allocated within a submission, without mapping or readback.
    pub indirect_scratch_peak: u64,
    pub dispatch_skips: super::compute::DispatchSkips,
    /// Mesh commands seen (also included in `dispatches`), replayed and skipped.
    pub mesh_dispatches: u64,
    pub mesh_replayed: u64,
    pub mesh_skips: super::draw::DrawSkips,
    pub skipped: u64,
    /// Bytes of host texture memory hashed, and textures uploaded because the hash changed.
    pub hashed: u64,
    /// Textures not hashed because the write watch saw none of their pages written.
    pub watch_skips: u64,
    /// Looks skipped because the texture's range is still only pool holes (zeros).
    pub hole_skips: u64,
    pub uploads: u64,
    /// Images and bytes of device memory alive for resources, and for placed views.
    pub images: u64,
    pub image_bytes: u64,
    pub placed: u64,
    pub placed_bytes: u64,
    /// Released resources drained, and host-owned images freed to make room.
    pub released: u64,
    pub evictions: u64,
    /// Registry indices the whole-heap shaders reported sampling (`feedback.rs`): all
    /// submissions, and the last one.
    pub feedback_reported: u64,
    pub feedback_last: u64,
    /// Textures that got a view because the feedback reported them, not a root table.
    pub lazy_made: u64,
    /// Draw submissions (record and GPU wait, texture sync excluded) and their time.
    pub draw_submits: u64,
    pub draw_submit_ns: u64,
}

/// A read-back image: `bytes` are rows of `width * bytes_per_texel`, top row first.
pub struct Readback {
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    pub bytes: Vec<u8>,
}

/// The Vulkan replay of recorded streams, owning the images of the title's resources.
pub struct VkBackend<'g> {
    /// The texture to buffer copies of the submission the CPU finishes after it.
    pub(super) readbacks: Vec<super::readback::Pending>,
    pub(super) gpu: &'g Gpu,
    pub(super) images: HashMap<usize, Option<TitleImage>>,
    /// Images of placed views (memory with a description, no resource), by address and
    /// description words.
    pub(super) placed: HashMap<super::textures::PlacedKey, Option<TitleImage>>,
    /// The title memory the GPU wrote in the submission (copies, fills, value writes): the
    /// write watch does not see it, so the textures over it are looked at again afterwards.
    pub(super) gpu_written: Vec<Written>,
    /// Tests: every staging buffer request fails.
    #[cfg(test)]
    no_staging: bool,
    /// The device memory of `images` and `placed`.
    heap: ImageHeap,
    pub(super) twins: super::twin::Twins,
    pub(super) tex: TexState,
    pub(super) draw: super::draw::DrawState<'g>,
    pub stats: ReplayStats,
    logged: HashSet<Discriminant<Command>>,
    pub(super) swapchains: HashMap<usize, Option<super::Swapchain<'g>>>,
    pub(super) dump: Option<std::path::PathBuf>,
    /// The background thread writing the dumps (a queue of two), made at the first dump.
    pub(super) dump_writer: Option<super::present::DumpWriter>,
    pub(super) frames: u64,
    /// `NATIV64_GPU_TIMES`: the timestamps of the dispatches.
    pub(super) times: Option<super::gputime::GpuTimes>,
    /// `NATIV64_OVERLAY=1`: the performance panel drawn on the swapchain at present.
    pub(super) overlay: Option<super::overlay::Overlay>,
    /// `NATIV64_DUMP_DRAWS`: the snapshots of the frame being recorded.
    pub(super) dd: super::inspect::DrawDump,
    /// `NATIV64_DEBUG_VIEW`: the images shown in place of the title's; None when unset.
    pub(super) view: Option<Box<super::debugview::DebugView>>,
    /// `NATIV64_PASS_MAP`: the map of the frame being recorded.
    pub(super) pm: super::passmap::PassMap,
    pub(super) replay_selection: Option<super::replay_select::ReplaySelection>,
    /// The addresses of evicted images not made again since (upload counters): at most one
    /// per address a texture was made at.
    pub(super) evicted_at: HashSet<u64>,
    /// When the last `NATIV64_MEM_REPORT` line was printed.
    mem_report: Option<std::time::Instant>,
    /// When the last memory line was made, the frame, draw submissions and their time then.
    line_prev: Option<(std::time::Instant, u64, u64, u64)>,
    /// Device bytes of the images alive (`images` and `placed`), kept up to date.
    pub(super) image_live: u64,
    /// Successful allocations of title images still alive, including placed ones.
    image_count: u64,
    /// The most live image and indirect scratch bytes may reach, read at each execute
    /// (`Gpu::image_budget`).
    alloc_budget: u64,
    /// The most live image and scratch bytes may reach for an image the GPU writes, when
    /// nothing is left to evict under `alloc_budget` (`Gpu::device_budget`).
    hard_budget: u64,
    /// While the textures only a whole-heap shader could read are made: they take the room
    /// under `extra_budget` and evict nothing.
    pub(super) extra: bool,
    /// The compositor of multi-plane presents: None before the first, Some(None) if it
    /// could not be made.
    pub(super) compositor: Option<Option<super::composite::Compositor>>,
    pub(super) sanitizer: Option<std::result::Result<super::sanitize::Sanitizer<'g>, String>>,
    /// An image found no room in this round of extras.
    pub(super) extra_full: bool,
    /// The submission in which an image found no room (nothing left to evict): no other image
    /// is made in it, so that a wanted set larger than the budget costs one failure, not one
    /// eviction scan per image.
    pub(super) full_at: Option<u64>,
    /// Tests: the most device memory the images may hold (a failing allocation beyond it).
    #[cfg(test)]
    pub(super) budget: Option<u64>,
    /// In tests: the bytes of images kept alive after a sync, in place of the device's.
    #[cfg(test)]
    pub(super) trim_budget: Option<u64>,
}

fn range(
    aspect: vk::ImageAspectFlags,
    mip: u32,
    mips: u32,
    layer: u32,
    layers: u32,
) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: aspect,
        base_mip_level: mip,
        level_count: mips,
        base_array_layer: layer,
        layer_count: layers,
    }
}

/// One memory barrier between everything before and after (all stages and accesses).
pub(super) fn global_barrier(d: &Device, cb: vk::CommandBuffer) {
    let access = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
    let b = [vk::MemoryBarrier::default()
        .src_access_mask(access)
        .dst_access_mask(access)];
    // SAFETY: `cb` is recording.
    unsafe {
        d.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &b,
            &[],
            &[],
        )
    };
}

/// Makes every earlier write visible to the host (before the submission's fence, which the
/// CPU waits for before it reads title memory).
pub(super) fn host_barrier(d: &Device, cb: vk::CommandBuffer) {
    let b = [vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::HOST_WRITE)];
    // SAFETY: `cb` is recording.
    unsafe {
        d.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &b,
            &[],
            &[],
        )
    };
}

pub(super) fn mip_size(v: u32, mip: u32) -> u32 {
    (v >> mip).max(1)
}

/// Whether one of `rects` (or the absence of any) covers the whole `w` x `h` area.
fn covers(rects: &[Rect], w: u32, h: u32) -> bool {
    rects.is_empty()
        || rects
            .iter()
            .any(|r| r[0] <= 0 && r[1] <= 0 && r[2] >= w as i32 && r[3] >= h as i32)
}

/// The dword a buffer UAV clear fills with: all values zero, or a view whose elements are one
/// 32-bit channel (raw, `R32_*`), or one whose 32-bit channels all get the same value. A float
/// clear of an integer view converts the value; anything else gets None.
pub(super) fn fill_word(format: u32, float: bool, values: [u32; 4]) -> Option<u32> {
    if values == [0; 4] {
        return Some(0);
    }
    // DXGI: R32G32B32A32 (1-4), R32G32B32 (5-8), R32G32 (15-18), R32 (39-43).
    let (channels, integer) = match format {
        0 | 39 | 41 => (1, false),
        42 | 43 => (1, true),
        1 | 2 | 5 | 6 | 15 | 16 => (4, false),
        3 | 4 | 7 | 8 | 17 | 18 => (4, true),
        _ => return None,
    };
    if channels > 1 && values.iter().any(|&v| v != values[0]) {
        return None;
    }
    let v = values[0];
    Some(match (float, integer, format) {
        (true, true, 43 | 4 | 8 | 18) => f32::from_bits(v) as i32 as u32,
        (true, true, _) => f32::from_bits(v) as u32,
        _ => v,
    })
}

/// The mip, first layer and layer count a texture UAV description names (`{format, dimension,
/// mip, ...}`: 1D and 2D arrays add the first layer and count); a 3D view clears every slice.
pub(super) fn uav_range(img: Img, desc: Option<[u32; 10]>) -> (u32, u32, u32) {
    let Some(w) = desc else {
        return (0, 0, img.layers);
    };
    let mip = w[2].min(img.mips - 1);
    match w[1] {
        3 | 5 => {
            let first = w[3].min(img.layers - 1);
            (mip, first, w[4].min(img.layers - first).max(1))
        }
        2 | 4 | 8 => (mip, 0, 1),
        _ => (0, 0, img.layers),
    }
}

/// The mips and layers a render or depth view names, from its description words
/// (`dimension_at` is where `ViewDimension` sits, `tex2d` and `array` the dimension values).
pub(super) fn view_range(img: Img, desc: Option<[u32; 6]>, depth: bool) -> (u32, u32, u32) {
    let Some(w) = desc else {
        return (0, 0, img.layers);
    };
    let (tex2d, array, base) = if depth { (3, 4, 3) } else { (4, 5, 2) };
    let v = w[1];
    if v == tex2d {
        (w[base].min(img.mips - 1), 0, 1)
    } else if v == array {
        let first = w[base + 1].min(img.layers - 1);
        let n = w[base + 2].min(img.layers - first).max(1);
        (w[base].min(img.mips - 1), first, n)
    } else {
        (0, 0, img.layers)
    }
}

/// A host-visible staging buffer holding `data`, kept in `staging` until the submission is done.
pub(super) fn stage_bytes(g: &Gpu, data: &[u8], staging: &mut Vec<Staging>) -> Result<vk::Buffer> {
    let d = &g.device;
    // SAFETY: handles are destroyed in `execute` or right here on failure.
    unsafe {
        let buffer = vk_try(
            "vkCreateBuffer",
            d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(data.len().max(1) as u64)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST),
                None,
            ),
        )?;
        let req = d.get_buffer_memory_requirements(buffer);
        let flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(ty) = g.memory_type(req.memory_type_bits, flags) else {
            d.destroy_buffer(buffer, None);
            return Err(VkError::NoMemoryType);
        };
        let memory = match d.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ty),
            None,
        ) {
            Ok(m) => m,
            Err(e) => {
                d.destroy_buffer(buffer, None);
                return Err(VkError::Vk("vkAllocateMemory", e));
            }
        };
        let filled = d
            .bind_buffer_memory(buffer, memory, 0)
            .and_then(|_| d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()))
            .map(|p| {
                std::ptr::copy_nonoverlapping(data.as_ptr(), p.cast::<u8>(), data.len());
                d.unmap_memory(memory);
            });
        if let Err(e) = filled {
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
            return Err(VkError::Vk("staging", e));
        }
        staging.push(Staging { buffer, memory });
        Ok(buffer)
    }
}

impl<'g> VkBackend<'g> {
    pub fn new(gpu: &'g Gpu) -> Self {
        VkBackend {
            gpu,
            readbacks: Vec::new(),
            images: HashMap::default(),
            placed: HashMap::default(),
            gpu_written: Vec::new(),
            #[cfg(test)]
            no_staging: false,
            tex: TexState::default(),
            draw: super::draw::DrawState::new(gpu),
            stats: ReplayStats::default(),
            logged: HashSet::default(),
            swapchains: HashMap::default(),
            dump: None,
            dump_writer: None,
            frames: 0,
            line_prev: None,
            times: super::gputime::GpuTimes::from_env(gpu),
            overlay: super::overlay::enabled().then(|| {
                let mut o = super::overlay::Overlay::new();
                o.attach_probe(gpu);
                o
            }),
            dd: Default::default(),
            view: super::debugview::DebugView::from_env(),
            pm: Default::default(),
            replay_selection: None,
            evicted_at: HashSet::default(),
            mem_report: None,
            image_live: 0,
            image_count: 0,
            alloc_budget: u64::MAX,
            hard_budget: u64::MAX,
            extra: false,
            compositor: None,
            sanitizer: None,
            extra_full: false,
            full_at: None,
            #[cfg(test)]
            budget: None,
            heap: ImageHeap::default(),
            twins: Default::default(),
            #[cfg(test)]
            trim_budget: None,
        }
    }

    /// Replay `lists` in order and wait for the GPU to be idle.
    pub fn execute(&mut self, lists: &[Vec<Command>]) {
        let gpu = self.gpu;
        // no remap of the title's pages between the imports and the submissions that use them
        let _remaps = crate::xmem::gpu_submission();
        let t0 = std::time::Instant::now();
        // what this call costs the render thread, for the overlay's cpu line (panel on only)
        let cpu0 = self.overlay.is_some().then(std::time::Instant::now);
        super::device::reset_submit_wait_ns();
        super::capture::execute_begin(lists);
        // a record translated before keeps its device address: nothing else reads that memory
        // through `GpuMemory` again (records written in this execute note it as they translate)
        super::capture::note_all(self.draw.view_spans());
        super::profile::exec_take();
        let _call = super::profile::call(false, super::profile::Step::Begin);
        let mut staging = Vec::new();
        let t = super::profile::exec_timer(super::profile::Exec::ReapNs);
        self.reap();
        // SAFETY: the GPU is idle between submissions.
        unsafe { self.twins.reap(&self.gpu.device) };
        drop(t);
        // draws and dispatches: each needs a root block, and the resources they read
        let draws = lists
            .iter()
            .flatten()
            .filter(|c| {
                matches!(
                    c,
                    Command::Draw { .. }
                        | Command::DrawIndexed { .. }
                        | Command::Dispatch { .. }
                        | Command::DispatchMesh { .. }
                        | Command::DispatchMeshX { .. }
                        | Command::ExecuteIndirect { .. }
                )
            })
            .count();
        let t = super::profile::exec_timer(super::profile::Exec::BeginNs);
        self.draw.begin(draws);
        drop(t);
        let t = super::profile::exec_timer(super::profile::Exec::PlacedNs);
        let changed = self.draw.mem.changed().to_vec();
        self.drop_placed_over(&changed);
        super::watch::gpu_writes(&self.gpu_written);
        self.gpu_written.clear();
        drop(t);
        self.tex.submission += 1;
        #[cfg(test)]
        {
            self.alloc_budget = self.budget.unwrap_or(u64::MAX);
            self.hard_budget = self.alloc_budget;
        }
        #[cfg(not(test))]
        {
            self.alloc_budget = gpu.image_budget();
            self.hard_budget = gpu.device_budget();
        }
        super::profile::count(super::profile::Count::Submissions, 1);
        let ts = super::profile::start();
        let t_sync = std::time::Instant::now();
        let mut passes = 0u32;
        let step = super::profile::step(super::profile::Step::Sync);
        if draws > 0 {
            // what the draws can read gets an image; the rest stays out of device memory
            let prep = super::profile::exec_timer(super::profile::Exec::PrepNs);
            let scan = super::residency::scan(
                lists,
                &mut self.tex.reads,
                std::mem::take(&mut self.tex.wanted),
            );
            self.tex.wanted = scan.wanted;
            self.tex.whole = scan.whole;
            let lazy = if self.tex.whole.is_empty() {
                Vec::new()
            } else {
                self.want_sampled()
            };
            drop(prep);
            // The textures are synced in passes of at most `UPLOAD_CAP` staged bytes, each
            // submitted and waited for, so that the staging of a scene change's textures
            // does not pile up (pinned host memory) before the draws.
            self.tex.capped = true;
            loop {
                passes += 1;
                self.tex.staged = 0;
                self.tex.more = false;
                self.tex.recorded = false;
                let r = gpu.submit_if(|d, cb| {
                    // the overlay's probe stamps a start/end pair around each submission
                    if let Some(o) = self.overlay.as_mut() {
                        o.probe_begin(cb);
                    }
                    let t = super::profile::start();
                    self.sync_textures(d, cb);
                    super::profile::stop(super::profile::Phase::SyncRec, t);
                    if let Some(o) = self.overlay.as_mut() {
                        if self.tex.recorded {
                            o.probe_end(cb);
                        } else {
                            o.probe_discard();
                        }
                    }
                    self.tex.recorded
                });
                self.tex.ring.end_submission(gpu);
                if let Err(e) = &r {
                    log_once(format!("texture sync failed: {e}"));
                    if let Some(o) = self.overlay.as_mut() {
                        o.probe_abort();
                    }
                }
                if !self.tex.more || r.is_err() {
                    break;
                }
            }
            self.tex.capped = false;
            self.stats.lazy_made += self.viewed(&lazy) as u64;
        }
        super::profile::stop(super::profile::Phase::Sync, ts);
        let sync = t_sync.elapsed();
        drop(step);
        let _step = super::profile::step(super::profile::Step::Record);
        let t_record = std::time::Instant::now();
        let tr = super::profile::start();
        if self.replay_selection.is_none() {
            self.draw.prefetch_pipelines(lists);
        }
        // the buffer the whole-heap shaders report in, made before the recording starts (it
        // submits once to clear itself); not for a submission with nothing to sample
        let feedback = draws > 0 && self.draw.feedback().is_some();
        let stamp = (self.frames as u32).wrapping_add(1).max(1);
        let patience = &super::device::PATIENCE_RAN_OUT;
        let waited = patience.load(std::sync::atomic::Ordering::Relaxed);
        let t_submit = std::time::Instant::now();
        let r = gpu.submit_once(|d, cb| {
            // Recording that goes on for seconds is host work the title waits for, as a compile
            // is (`nativ64::stall`); the wait for the GPU after it is not marked.
            let mut long = nativ64::stall::busy_after(LONG_RECORD);
            if let Some(o) = self.overlay.as_mut() {
                o.probe_begin(cb);
            }
            if let Some(t) = self.times.as_mut() {
                t.begin(d, cb);
            }
            if let Some(f) = self
                .draw
                .feedback
                .as_ref()
                .and_then(Option::as_ref)
                .filter(|_| feedback)
            {
                f.begin(d, cb, stamp);
            }
            for list in lists {
                self.stats.lists += 1;
                self.draw.reset_list();
                for c in list {
                    long.check();
                    self.stats.commands += 1;
                    if self.inspecting() {
                        self.inspect_command(c);
                    }
                    let tc = super::profile::start();
                    self.view_before(d, cb, c);
                    self.pass_map_before(d, cb, c);
                    let selected = self
                        .replay_selection
                        .as_mut()
                        .is_none_or(|s| s.includes(c, &self.draw.list));
                    if selected {
                        self.record(d, cb, c, &mut staging);
                    } else {
                        self.pm.note_skip("outside replay pass selection");
                    }
                    super::profile::stop(super::profile::Phase::Cmds, tc);
                    self.snap_after(d, cb, c);
                    self.pass_map_after(d, cb, c);
                    self.view_after(d, cb, c);
                    if matches!(c, Command::Dispatch { .. }) {
                        super::profile::stop(super::profile::Phase::Disp, tc);
                    }
                    if matches!(
                        c,
                        Command::DispatchMesh { .. } | Command::DispatchMeshX { .. }
                    ) {
                        super::profile::stop(super::profile::Phase::Mesh, tc);
                    }
                    if matches!(
                        c,
                        Command::ClearRenderTarget { .. }
                            | Command::ClearDepthStencil { .. }
                            | Command::CopyTextureRegion { .. }
                            | Command::CopyResource { .. }
                    ) {
                        global_barrier(d, cb);
                    }
                }
                self.view_flush(d, cb);
                self.pass_map_flush(d, cb);
                self.end_rendering(d, cb);
                if let Some(s) = &mut self.replay_selection {
                    s.end_list();
                }
            }
            if let Some(f) = self
                .draw
                .feedback
                .as_ref()
                .and_then(Option::as_ref)
                .filter(|_| feedback)
            {
                f.end(d, cb);
            }
            host_barrier(d, cb);
            if let Some(o) = self.overlay.as_mut() {
                o.probe_end(cb);
            }
            if let Some(t) = self.times.as_ref() {
                t.end(d, cb);
            }
        });
        let done = r.is_ok();
        if draws > 0 {
            self.stats.draw_submits += 1;
            self.stats.draw_submit_ns += t_submit.elapsed().as_nanos() as u64;
        }
        // RADV ends the wait of the submission that faulted as a success, after its reset of
        // the GPU (about 10 s): only the next one fails
        let waited = patience.load(std::sync::atomic::Ordering::Relaxed) - waited;
        if !done || waited >= 3 {
            static LOST: std::sync::Once = std::sync::Once::new();
            LOST.call_once(|| self.draw.log_lost());
        }
        match r {
            Err(e) => {
                log_once(format!("replay submission failed: {e}"));
                if let Some(o) = self.overlay.as_mut() {
                    o.probe_abort();
                }
            }
            Ok(()) => {
                if let Some(t) = self.times.as_mut() {
                    t.collect(&gpu.device);
                }
                if feedback {
                    let reported = self
                        .draw
                        .feedback
                        .as_ref()
                        .and_then(Option::as_ref)
                        .map(|f| f.collect());
                    if let Some((indices, overflow)) = reported {
                        self.stats.feedback_reported += indices.len() as u64;
                        self.stats.feedback_last = indices.len() as u64;
                        if overflow {
                            log_once(format!(
                                "the feedback list overflowed ({} indices kept)",
                                super::feedback::LIST_CAP
                            ));
                        }
                        self.note_sampled(&indices);
                    }
                }
            }
        }
        self.finish_readbacks(done);
        self.finish_draw_dump();
        self.pass_map_resolve();
        self.draw.end();
        if let Some(Ok(s)) = self.sanitizer.as_mut().filter(|_| done) {
            s.reset();
        }
        free_staging(gpu, staging);
        self.tex.ring.end_submission(gpu);
        self.refresh_stats();
        self.mem_report();
        super::profile::stop(super::profile::Phase::Record, tr);
        let total = t0.elapsed();
        let record = t_record.elapsed();
        let took = super::profile::exec_take();
        super::profile::frame_execute(&took, total, sync, record);
        if total >= super::profile::SLOW_EXECUTE {
            eprintln!(
                "nativ64-gpu: {}",
                super::profile::slow_line(total, sync, passes, record, draws, took)
            );
        }
        super::capture::execute_end(lists);
        if let (Some(o), Some(c0)) = (self.overlay.as_mut(), cpu0) {
            // cpu is what our thread really worked: the fence waits of the submissions are
            // the GPU's time, not ours
            let waited = super::device::submit_wait_ns();
            o.note_work(super::overlay::worked_ms(c0, waited));
        }
    }

    /// Image of `res`, made (and moved to `GENERAL`) at first use; None when the resource is
    /// not ours, not a 2D texture, or in a format without a mapping.
    /// The colour image of `res` when a replay already made one: image, width, height.
    pub(super) fn colour_image(&self, res: usize) -> Option<(vk::Image, u32, u32)> {
        let t = self.images.get(&res)?.as_ref()?;
        (t.info.aspect == vk::ImageAspectFlags::COLOR).then_some((
            t.image,
            t.desc.width as u32,
            t.desc.height,
        ))
    }

    pub(super) fn image(&mut self, d: &Device, cb: vk::CommandBuffer, res: usize) -> Option<Img> {
        // SAFETY: `res` was recorded by a list method from a live resource of ours.
        let (desc, address) = unsafe { info_of(res as *mut _) }?;
        let submission = self.tex.submission;
        let frames = self.frames;
        if let Some(Some(t)) = self.images.get_mut(&res) {
            if t.desc == desc {
                (t.touched, t.frame) = (submission, frames);
                let img = t.img();
                if t.twin.is_some() {
                    self.take_depth(d, cb, res);
                }
                return Some(img);
            }
        }
        if let Some(Some(old)) = self.images.remove(&res) {
            self.draw.forget_image(res);
            // the descriptors that held its views are written again
            self.tex.rewrite_res(res);
            // SAFETY: the GPU is idle between submissions; this one has not used it yet.
            unsafe { self.destroy(old) };
        }
        let made = self.make_image(d, cb, desc, address);
        let out = made.as_ref().map(TitleImage::img);
        self.images.insert(res, made);
        out
    }

    /// Marks the image of `res` as written by the GPU (a target, a clear or copy destination).
    pub(super) fn own(&mut self, res: usize) {
        if let Some(Some(t)) = self.images.get_mut(&res) {
            t.gpu_owned = true;
            self.tex.note_written(t.address, res);
        }
    }

    /// The description of the image made for `res`, if there is one.
    pub(super) fn image_desc(&self, res: usize) -> Option<ResourceDesc> {
        self.images.get(&res)?.as_ref().map(|t| t.desc)
    }

    pub(super) fn make_image(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        desc: ResourceDesc,
        address: u64,
    ) -> Option<TitleImage> {
        let _t = super::profile::exec_timer(super::profile::Exec::ImageNs);
        super::profile::exec_add(super::profile::Exec::Images, 1);
        if !matches!(desc.dimension, TEXTURE1D | TEXTURE2D | TEXTURE3D) {
            log_once(format!(
                "no image for resource dimension {}: {desc:?}",
                desc.dimension
            ));
            return None;
        }
        let Some(info) = format::lookup(desc.format, desc.flags) else {
            log_once(format!(
                "no Vulkan format for DXGI format {}: {desc:?}",
                desc.format
            ));
            return None;
        };
        if info.compressed && !self.gpu.caps.bc {
            log_once(format!(
                "no image in a BC format (the device lacks textureCompressionBC): {desc:?}"
            ));
            return None;
        }
        if desc.sample_count > 1 {
            log_once(format!(
                "no image for a multisampled texture ({} samples): {desc:?}",
                desc.sample_count
            ));
            return None;
        }
        let (Ok(w), h) = (u32::try_from(desc.width), desc.height) else {
            log_once(format!("no image for a texture too wide: {desc:?}"));
            return None;
        };
        if w == 0 || h == 0 {
            log_once(format!("no image for an empty texture: {desc:?}"));
            return None;
        }
        let mut usage = vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED;
        if desc.flags & format::FLAG_DEPTH_STENCIL != 0 {
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else if desc.flags & format::FLAG_RENDER_TARGET != 0 {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        // A typeless resource may have a storage-capable typed view even when the
        // resource's default interpretation lacks STORAGE_IMAGE (e.g. R16_UNORM vs float).
        let mut flags = vk::ImageCreateFlags::MUTABLE_FORMAT;
        let candidate =
            format::storage_candidate(desc.format, desc.flags, |f| self.gpu.storage_format(f));
        let mut storage = candidate.is_some();
        if candidate.is_some_and(|f| f != info.format) {
            flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
        }
        let volume = desc.dimension == TEXTURE3D;
        let line = desc.dimension == TEXTURE1D;
        if line && desc.height != 1 {
            log_once(format!(
                "no image for a 1D texture taller than one row: {desc:?}"
            ));
            return None;
        }
        if line {
            // SAFETY: a query on a physical device of this instance.
            let max = unsafe {
                self.gpu
                    .instance
                    .get_physical_device_properties(self.gpu.phys)
            }
            .limits
            .max_image_dimension1_d;
            if w > max {
                log_once(format!(
                    "no image for a 1D texture wider than {max}: {desc:?}"
                ));
                return None;
            }
        }
        let image_type = if volume {
            vk::ImageType::TYPE_3D
        } else {
            // a 1D texture is a 2D image of one row: the shaders declare 2D images for it
            // (`image_dim`), and a 1D view in a 2D descriptor slot is invalid
            vk::ImageType::TYPE_2D
        };
        // SAFETY: a query on a physical device of this instance.
        let limits = unsafe {
            self.gpu
                .instance
                .get_physical_device_properties(self.gpu.phys)
        }
        .limits;
        let n = match image_depth(&desc, &limits) {
            Ok(n) => n,
            Err(e) => {
                log_once(format!("no image: {e}: {desc:?}"));
                return None;
            }
        };
        // Keep the query and creation flags identical, including cube compatibility.
        if !volume && !line && n % 6 == 0 && u64::from(h) == desc.width {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        // The device may not offer every usage the title asks for with this format: a usage
        // that Vulkan would reject is dropped (storage) or the image is skipped (attachments,
        // which the draws need).
        let usable = |usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags| {
            // SAFETY: a query on a physical device of this instance.
            unsafe {
                self.gpu
                    .instance
                    .get_physical_device_image_format_properties(
                        self.gpu.phys,
                        info.format,
                        image_type,
                        vk::ImageTiling::OPTIMAL,
                        usage,
                        flags,
                    )
            }
            .is_ok()
        };
        if storage {
            if usable(usage | vk::ImageUsageFlags::STORAGE, flags) {
                usage |= vk::ImageUsageFlags::STORAGE;
            } else {
                log_once(format!(
                    "{:?} images cannot be storage images on this device",
                    info.format
                ));
                storage = false;
                flags &= !vk::ImageCreateFlags::EXTENDED_USAGE;
            }
        }
        if !usable(usage, flags) {
            log_once(format!(
                "no image in {:?} with usage {usage:?} on this device: {desc:?}",
                info.format
            ));
            return None;
        }
        // No format list: retain all compatible views, including the R64_UINT atomic view.
        let ci = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(image_type)
            .format(info.format)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: if volume { n } else { 1 },
            })
            .mip_levels(mip_count(&desc))
            .array_layers(if volume { 1 } else { n })
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: objects are destroyed on each failure path.
        unsafe {
            let image = match d.create_image(&ci, None) {
                Ok(i) => i,
                Err(e) => {
                    log_once(format!("vkCreateImage for {desc:?}: {e}"));
                    return None;
                }
            };
            let req = d.get_image_memory_requirements(image);
            let full = self.full_at == Some(self.tex.submission);
            let written = desc.flags & GPU_WRITABLE != 0;
            if full && !written {
                log_once(format!(
                    "no image, the memory is full this submission: {desc:?}"
                ));
                d.destroy_image(image, None);
                return None;
            }
            // tests set the budget between two submissions, without an execute
            #[cfg(test)]
            if let Some(b) = self.budget {
                (self.alloc_budget, self.hard_budget) = (b, b);
            }
            #[cfg(test)]
            if self.budget.is_none() {
                (self.alloc_budget, self.hard_budget) = (u64::MAX, u64::MAX);
            }
            let limit = if self.extra && super::restore::replay_mode() {
                // a replay has all its textures in its first round: the device is the limit
                self.hard_budget
            } else if self.extra {
                extra_budget(self.alloc_budget)
            } else {
                self.alloc_budget
            };
            let mut mem = self.allocate_image_memory(d, &req, limit);
            if mem.is_none() && !self.extra && !full {
                let _t = super::profile::exec_timer(super::profile::Exec::EvictNs);
                // out of device memory: host-owned images not used by this submission are
                // freed (they upload again when next made), oldest first
                for victim in self.eviction_order() {
                    self.evict(victim);
                    mem = self.allocate_image_memory(d, &req, limit);
                    if mem.is_some() {
                        break;
                    }
                }
            }
            // a draw or dispatch cannot do without what it writes: over the budget of the
            // textures, while the device has room
            if mem.is_none() && !self.extra && written && self.hard_budget > limit {
                mem = self.allocate_image_memory(d, &req, self.hard_budget);
            }
            let Some(memory) = mem else {
                if self.extra {
                    log_once(format!("no room for an extra image: {desc:?}"));
                    self.extra_full = true;
                    d.destroy_image(image, None);
                    return None;
                }
                log_once(format!("no memory for an image of {desc:?}"));
                self.full_at = Some(self.tex.submission);
                d.destroy_image(image, None);
                return None;
            };
            if d.bind_image_memory(image, memory.memory, memory.offset)
                .is_err()
            {
                log_once(format!("vkBindImageMemory failed for {desc:?}"));
                d.destroy_image(image, None);
                self.heap.free(d, memory);
                return None;
            }
            let b = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range(
                    info.aspect,
                    0,
                    vk::REMAINING_MIP_LEVELS,
                    0,
                    vk::REMAINING_ARRAY_LAYERS,
                ))];
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &b,
            );
            let layout = match Layout::new(&desc) {
                Ok(l) => Some(l),
                Err(e) => {
                    log_once(format!("no host layout for {desc:?}: {e}"));
                    None
                }
            };
            self.tex.recorded = true;
            self.image_live += req.size;
            self.image_count += 1;
            Some(TitleImage {
                image,
                memory,
                desc,
                info,
                address,
                layout,
                gpu_owned: false,
                uploaded: None,
                uploads: 0,
                seen: 0,
                touched: if self.extra { 0 } else { self.tex.submission },
                frame: if self.extra { NEVER } else { self.frames },
                size: req.size,
                watched: Default::default(),
                views: HashMap::default(),
                storage,
                twin: None,
                reborn: self.evicted_at.remove(&address),
            })
        }
    }

    pub(super) fn scratch_bytes(&self) -> u64 {
        self.twins.bytes()
            + self
                .sanitizer
                .as_ref()
                .and_then(|s| s.as_ref().ok())
                .map_or(0, |s| s.bytes())
    }

    /// Memory for an image the GPU writes: within the device budget.
    pub(super) fn allocate_written_memory(
        &mut self,
        d: &Device,
        req: &vk::MemoryRequirements,
    ) -> Option<ImageMem> {
        self.allocate_image_memory(d, req, self.hard_budget)
    }

    /// # Safety
    /// No image bound to `m` is in use.
    pub(super) unsafe fn free_image_memory(&mut self, d: &Device, m: ImageMem) {
        self.heap.free(d, m);
    }

    pub(super) fn scratch_budget(&self) -> u64 {
        self.hard_budget.saturating_sub(self.image_live)
    }

    /// Device-local memory for an image, None when the device has none or images and scratch
    /// would pass `budget` bytes.
    fn allocate_image_memory(
        &mut self,
        d: &Device,
        req: &vk::MemoryRequirements,
        budget: u64,
    ) -> Option<ImageMem> {
        let _t = super::profile::exec_timer(super::profile::Exec::AllocNs);
        if self
            .image_live
            .saturating_add(self.scratch_bytes())
            .saturating_add(req.size)
            > budget
        {
            return None;
        }
        let Some(ty) = self
            .gpu
            .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        else {
            log_once(format!(
                "no device-local memory type in {:#x} for an image of {} bytes",
                req.memory_type_bits, req.size
            ));
            return None;
        };
        match self.heap.alloc(d, ty, req) {
            Ok(m) => Some(m),
            Err(e) => {
                log_once(format!(
                    "vkAllocateMemory of {} bytes failed: {e}",
                    req.size
                ));
                None
            }
        }
    }

    /// The counters of the `NATIV64_OVERLAY` panel, without the frame times (the overlay
    /// fills those at present): the existing counters only, no second bookkeeping.
    pub(super) fn overlay_sample(&mut self) -> super::overlay::Sample {
        let mut s = super::overlay::Sample::skeleton(env!("CARGO_PKG_VERSION"));
        s.gpu_ms = self.times.as_mut().and_then(|t| t.take_frame_ms());
        s.ram_mib = std::fs::read_to_string("/proc/self/statm")
            .ok()
            .and_then(|t| t.split_whitespace().nth(1)?.parse::<usize>().ok())
            .map(|pages| ((pages * 4096) >> 20) as u64);
        let pool = crate::xmem::pool_device_bytes();
        s.vram_images = self.image_live;
        s.vram_scratch = self.scratch_bytes();
        s.vram_pool = pool;
        s.vram_used = self.image_live + s.vram_scratch + pool;
        s.vram_budget = (self.alloc_budget != u64::MAX).then_some(self.alloc_budget);
        s.pipelines = self.draw.pipelines.len();
        s.building = super::pipeline::queued().0;
        s
    }

    /// Placed images are counted separately at insertion/removal. Twins increase the
    /// size of their parent and image_live together, without adding another image.
    pub(super) fn refresh_stats(&mut self) {
        self.stats.images = self.image_count - self.stats.placed;
        self.stats.image_bytes = self.image_live - self.stats.placed_bytes;
    }

    /// Remembers that an image at `address` was evicted (upload counters); the set is
    /// emptied past `EVICTED_CAP` addresses so that it stays bounded.
    pub(super) fn note_evicted(&mut self, address: u64) {
        if self.evicted_at.len() >= EVICTED_CAP {
            self.evicted_at.clear();
        }
        self.evicted_at.insert(address);
    }

    /// `NATIV64_MEM_REPORT=<seconds>`: the memory line at most once in that period, from
    /// `execute` (scene loads present nothing for minutes).
    fn mem_report(&mut self) {
        static PERIOD: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let Some(period) = *PERIOD.get_or_init(|| {
            std::env::var("NATIV64_MEM_REPORT")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&s| s > 0)
        }) else {
            return;
        };
        let now = std::time::Instant::now();
        if self
            .mem_report
            .is_some_and(|t| now.duration_since(t).as_secs() < period)
        {
            return;
        }
        self.mem_report = Some(now);
        let line = self.memory_line();
        eprintln!("{line}");
    }

    /// A line of memory counters (every 600 frames, and with `NATIV64_PROFILE`).
    pub(super) fn memory_line(&mut self) -> String {
        self.refresh_stats();
        let host = host_memory_note();
        let (blocks, block_bytes) = self.heap.held();
        let ours = format!(
            "heap blocks {blocks} ({} MiB), staging {} MiB, imports {} ({} MiB, retired {}), \
             view registry {} (~{} MiB), tex entries {}, bound {}+{}, evicted addresses {}, \
             pipelines {}, queued compiles {} ({} MiB), image views {}",
            block_bytes >> 20,
            self.tex.ring.cap() >> 20,
            self.draw.mem.imports(),
            self.draw.mem.imported_bytes() >> 20,
            self.draw.mem.retired(),
            crate::d3d12::descriptor::view_capacity(),
            (crate::d3d12::descriptor::view_capacity()
                * (size_of::<Option<crate::d3d12::descriptor::View>>() + 12))
                >> 20,
            self.tex.entries_len(),
            self.tex.bound_len().0,
            self.tex.bound_len().1,
            self.evicted_at.len(),
            self.draw.pipelines.len(),
            super::pipeline::queued().0,
            super::pipeline::queued().1 >> 18,
            self.draw.image_view_count(),
        );
        let absent = format!(
            "absent before hash {} MiB, before import {} MiB, pool holes not read {} MiB, \
             hashed {} MiB, hole skips {}, watch skips {}",
            ABSENT_HASHED.load(std::sync::atomic::Ordering::Relaxed) >> 20,
            ABSENT_IMPORTED.load(std::sync::atomic::Ordering::Relaxed) >> 20,
            crate::xmem::HOLES_SKIPPED.load(std::sync::atomic::Ordering::Relaxed) >> 20,
            self.stats.hashed >> 20,
            self.stats.hole_skips,
            self.stats.watch_skips
        );
        let keys = self.tex.placed_keys();
        let addresses = keys.iter().map(|k| k.0).collect::<HashSet<_>>().len();
        let s = &self.stats;
        let now = std::time::Instant::now();
        let (fps, avg_ms) = match self.line_prev {
            Some((t, f, n, ns)) => {
                let secs = now.duration_since(t).as_secs_f64().max(1e-6);
                let n = s.draw_submits.saturating_sub(n).max(1);
                let ns = s.draw_submit_ns.saturating_sub(ns);
                (
                    self.frames.saturating_sub(f) as f64 / secs,
                    ns as f64 / n as f64 / 1e6,
                )
            }
            None => (0.0, 0.0),
        };
        self.line_prev = Some((now, self.frames, s.draw_submits, s.draw_submit_ns));
        let feedback = format!(
            "feedback reported {} (last {}), recent {}, lazily made {}, pixel modules with \
             marks early {} late {} (discard {} depth {} write {}); {fps:.1} fps, draw submission {avg_ms:.2} ms since the \
             last line",
            s.feedback_reported,
            s.feedback_last,
            self.tex.sampled.len(),
            s.lazy_made,
            super::pipeline::FEEDBACK_EARLY.load(std::sync::atomic::Ordering::Relaxed),
            super::pipeline::FEEDBACK_LATE.load(std::sync::atomic::Ordering::Relaxed),
            super::pipeline::FEEDBACK_LATE_DISCARD.load(std::sync::atomic::Ordering::Relaxed),
            super::pipeline::FEEDBACK_LATE_DEPTH.load(std::sync::atomic::Ordering::Relaxed),
            super::pipeline::FEEDBACK_LATE_WRITE.load(std::sync::atomic::Ordering::Relaxed),
        );
        format!(
            "nativ64-gpu: frame {}: images {} ({} MiB), placed {} ({} MiB), arena {} KiB, \
             released {}, evictions {}, wanted {}, placed keys {} over {} addresses; \
             mesh seen {} replayed {} skipped {} (pipeline {} memory {} target {} state {}); \
             {feedback}; \
             indirect sanitized {} candidates, scratch peak {} KiB; {ours}; {absent}; {host}",
            self.frames,
            s.images,
            s.image_bytes >> 20,
            s.placed,
            s.placed_bytes >> 20,
            self.draw.arena_bytes() >> 10,
            s.released,
            s.evictions,
            self.tex.wanted.indices.len(),
            keys.len(),
            addresses,
            s.mesh_dispatches,
            s.mesh_replayed,
            s.mesh_skips.total(),
            s.mesh_skips.pipeline,
            s.mesh_skips.memory,
            s.mesh_skips.target,
            s.mesh_skips.state,
            s.indirect_sanitized,
            s.indirect_scratch_peak >> 10,
        )
    }

    /// # Safety
    /// The GPU no longer uses the image.
    pub(super) unsafe fn destroy(&mut self, t: TitleImage) {
        for v in t.views.values() {
            self.gpu.device.destroy_image_view(*v, None);
        }
        if let Some(twin) = t.twin {
            self.gpu.device.destroy_image(twin.image, None);
            self.heap.free(&self.gpu.device, twin.memory);
            self.twins.live = self.twins.live.saturating_sub(1);
        }
        self.gpu.device.destroy_image(t.image, None);
        self.image_count -= 1;
        self.image_live = self.image_live.saturating_sub(t.size);
        self.heap.free(&self.gpu.device, t.memory);
    }

    /// Log (once per kind of command) that a command is not replayed, and count it.
    pub(super) fn skip(&mut self, c: &Command, why: &str) {
        self.stats.skipped += 1;
        self.pm.note_skip(why);
        if self.logged.insert(std::mem::discriminant(c)) {
            let text = format!("{c:?}");
            let name = text.split([' ', '(', '{']).next().unwrap_or("?");
            log_once(format!("replay skips {name}: {why}"));
        }
    }

    fn staging(&self, data: &[u8], staging: &mut Vec<Staging>) -> Result<vk::Buffer> {
        #[cfg(test)]
        if self.no_staging {
            return Err(super::VkError::NoMemoryType);
        }
        stage_bytes(self.gpu, data, staging)
    }

    fn record(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        c: &Command,
        staging: &mut Vec<Staging>,
    ) {
        use Command as C;
        self.draw.track(c);
        // Rendering stays open over draws and state changes; anything else ends it.
        if !matches!(
            c,
            C::Draw { .. }
                | C::DispatchMesh { .. }
                | C::DispatchMeshX { .. }
                | C::DrawIndexed { .. }
                | C::SetPipeline { .. }
                | C::ClearState { .. }
                | C::Topology(_)
                | C::Viewports(_)
                | C::Scissors(_)
                | C::BlendFactor(_)
                | C::StencilRef(_)
                | C::DepthBounds { .. }
                | C::IndexBuffer(_)
                | C::VertexBuffers { .. }
                | C::StreamOutput { .. }
                | C::RenderTargets { .. }
                | C::Predication { .. }
                | C::Heaps(_)
                | C::RootSignature { .. }
                | C::RootTable { .. }
                | C::RootConstants { .. }
                | C::RootView { .. }
        ) && !matches!(c, C::ExecuteIndirect { signature, .. }
            if super::indirect::signature_kind(*signature)
                .is_some_and(|k| k != super::indirect::Kind::Dispatch))
        {
            self.end_rendering(d, cb);
        }
        match c {
            C::Draw { .. } | C::DrawIndexed { .. } => {
                self.stats.draws += 1;
                self.draw_command(d, cb, c);
            }
            C::Dispatch { .. } => {
                self.stats.dispatches += 1;
                self.dispatch_command(d, cb, c);
            }
            C::DispatchMesh { .. } | C::DispatchMeshX { .. } => {
                self.stats.dispatches += 1;
                self.stats.mesh_dispatches += 1;
                self.mesh_command(d, cb, c);
            }
            C::ExecuteIndirect { .. } => self.indirect_command(d, cb, c),
            C::Barriers(_) | C::BarrierGroups(_) | C::Sync { .. } => global_barrier(d, cb),
            C::ClearRenderTarget {
                view, color, rects, ..
            } => {
                let Some(v) = *view else {
                    return self.skip(c, "no render target view at the handle");
                };
                let Some(img) = self.image(d, cb, v.resource) else {
                    return self.skip(c, "the resource has no image");
                };
                self.own(v.resource);
                // a 9e5 target keeps what its precision holds (alpha is not stored)
                let color = &if self
                    .image_desc(v.resource)
                    .is_some_and(|d| format::emulates_rgb9e5(d.format, d.flags))
                {
                    let [r, g, b] = rgb9e5::quantize([color[0], color[1], color[2]]);
                    [r, g, b, color[3]]
                } else {
                    *color
                };
                let desc = (v.described != 0).then_some(v.desc);
                let (mip, layer, n) = view_range(img, desc, false);
                if !covers(rects, mip_size(img.width, mip), mip_size(img.height, mip)) {
                    for l in layer..layer + n {
                        if !self.clear_rects(
                            d,
                            cb,
                            v.resource,
                            img,
                            (mip, l),
                            rects,
                            ClearValue::Color(*color),
                        ) {
                            return self.skip(c, "no view for a partial clear");
                        }
                    }
                    self.stats.clears += 1;
                    return;
                }
                // SAFETY: `cb` is recording; the image is in GENERAL.
                unsafe {
                    d.cmd_clear_color_image(
                        cb,
                        img.image,
                        vk::ImageLayout::GENERAL,
                        &format::clear_color(img.info.format, *color),
                        &[range(vk::ImageAspectFlags::COLOR, mip, 1, layer, n)],
                    )
                };
                self.stats.clears += 1;
            }
            C::ClearUav {
                float,
                gpu_handle,
                cpu_handle,
                resource,
                values,
                rects,
            } => {
                let found = [*cpu_handle, *gpu_handle]
                    .into_iter()
                    .find_map(|h| match view(h) {
                        Some(View::Unordered(r, _, w)) => Some((r, w)),
                        _ => None,
                    });
                let res = match (*resource, found) {
                    (0, Some((r, _))) => r,
                    (r, _) => r,
                };
                let desc = found.and_then(|(_, w)| w);
                self.clear_uav(d, cb, c, res, desc, (*float, *values), rects);
            }
            C::ClearDepthStencil {
                view,
                flags,
                depth,
                stencil,
                rects,
                ..
            } => {
                let Some(v) = *view else {
                    return self.skip(c, "no depth view at the handle");
                };
                let Some(img) = self.image(d, cb, v.resource) else {
                    return self.skip(c, "the resource has no image");
                };
                self.own(v.resource);
                let mut aspect = vk::ImageAspectFlags::empty();
                if flags & 1 != 0 {
                    aspect |= vk::ImageAspectFlags::DEPTH;
                }
                if flags & 2 != 0 {
                    aspect |= vk::ImageAspectFlags::STENCIL;
                }
                aspect &= img.info.aspect;
                if aspect.is_empty() {
                    return self.skip(c, "the image has none of the cleared aspects");
                }
                let desc = (v.described != 0).then_some(v.desc);
                let (mip, layer, n) = view_range(img, desc, true);
                if !covers(rects, mip_size(img.width, mip), mip_size(img.height, mip)) {
                    for l in layer..layer + n {
                        if !self.clear_rects(
                            d,
                            cb,
                            v.resource,
                            img,
                            (mip, l),
                            rects,
                            ClearValue::Depth {
                                depth: *depth,
                                stencil: *stencil,
                                do_depth: aspect.contains(vk::ImageAspectFlags::DEPTH),
                                do_stencil: aspect.contains(vk::ImageAspectFlags::STENCIL),
                            },
                        ) {
                            return self.skip(c, "no view for a partial clear");
                        }
                    }
                    self.stats.clears += 1;
                    return;
                }
                // SAFETY: as above.
                unsafe {
                    d.cmd_clear_depth_stencil_image(
                        cb,
                        img.image,
                        vk::ImageLayout::GENERAL,
                        &vk::ClearDepthStencilValue {
                            depth: *depth,
                            stencil: u32::from(*stencil),
                        },
                        &[range(aspect, mip, 1, layer, n)],
                    )
                };
                self.stats.clears += 1;
            }
            C::CopyBufferRegion {
                dst,
                dst_offset,
                src,
                src_offset,
                len,
            } => {
                // SAFETY: resources recorded from live objects of ours.
                let (a, b) = unsafe { (info_of(*dst as *mut _), info_of(*src as *mut _)) };
                let (Some((da, pa)), Some((db, pb))) = (a, b) else {
                    return self.skip(c, "not our resources");
                };
                let fits = |d: &ResourceDesc, off: u64| {
                    d.dimension == BUFFER && off.checked_add(*len).is_some_and(|e| e <= d.width)
                };
                if !fits(&da, *dst_offset) || !fits(&db, *src_offset) {
                    return self.skip(c, "outside the buffers");
                }
                self.copy_memory(d, cb, (pa + dst_offset, pb + src_offset, *len), staging);
            }
            C::CopyResource { dst, src, .. } => self.copy_resource(d, cb, c, *dst, *src),
            C::CopyTextureRegion {
                dst,
                x,
                y,
                z,
                src,
                source_box,
                ..
            } => self.copy_texture(d, cb, staging, c, (*dst, *src), (*x, *y, *z), *source_box),
            // State only: nothing to replay without draws.
            C::SetPipeline { .. }
            | C::ClearState { .. }
            | C::Discard { .. }
            | C::Topology(_)
            | C::Viewports(_)
            | C::Scissors(_)
            | C::BlendFactor(_)
            | C::StencilRef(_)
            | C::DepthBounds { .. }
            | C::IndexBuffer(_)
            | C::VertexBuffers { .. }
            | C::StreamOutput { .. }
            | C::RenderTargets { .. }
            | C::Predication { .. }
            | C::Heaps(_)
            | C::RootSignature { .. }
            | C::RootTable { .. }
            | C::RootConstants { .. }
            | C::RootView { .. } => {}
            C::CopyMemory { dst, src, len, .. } => {
                let (Ok(da), Ok(sa), Ok(n)) = (
                    usize::try_from(*dst),
                    usize::try_from(*src),
                    usize::try_from(*len),
                ) else {
                    return self.skip(c, "an address out of range");
                };
                if !committed(da, n) || !committed(sa, n) {
                    return self.skip(c, "memory that is not committed");
                }
                self.copy_memory(d, cb, (*dst, *src, *len), staging);
            }
            C::FillMemory {
                address,
                size,
                pattern,
                width,
            } => {
                let (Ok(a), Ok(n)) = (usize::try_from(*address), usize::try_from(*size)) else {
                    return self.skip(c, "an address out of range");
                };
                let w = usize::from(*width).clamp(1, 16);
                if !committed(a, n) {
                    return self.skip(c, "memory that is not committed");
                }
                self.fill_memory(d, cb, (*address, n), &pattern[..w], staging);
            }
            C::WriteBottom {
                address,
                value,
                wide,
                flags,
                ..
            } => self.write_bottom(d, cb, c, *address, *value, *wide, *flags),
            C::WaitValue {
                address,
                comparison,
                reference,
                mask,
                wide,
            } => {
                // the GPU thread held the list until it was reached (`backend::worker`)
                trace_wait_value(*address, *comparison, *reference, *mask, *wide);
            }
            C::ResolveSubresource { .. }
            | C::BeginQuery { .. }
            | C::EndQuery { .. }
            | C::ResolveQueries { .. } => self.skip(c, "not replayed yet"),
        }
    }

    /// Copies `len` bytes of title memory from `src` to `dst` (memmove semantics) on the GPU,
    /// in stream order: after everything before, before everything after. Overlapping ranges
    /// go through a staging buffer. Ranges that cannot be imported are copied by the CPU now,
    /// at record time (out of GPU order, logged once).
    pub(super) fn copy_memory(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        (dst, src, len): (u64, u64, u64),
        staging: &mut Vec<Staging>,
    ) {
        if len == 0 {
            self.stats.copies += 1;
            return;
        }
        if self.readbacks.iter().any(|p| p.overlaps(src, len)) {
            // the CPU finishes that texture copy after the submission: this one, on the GPU or the
            // CPU fallback, reads old bytes
            log_once(
                "a buffer copy reads bytes a CPU-finished texture copy has yet to write".into(),
            );
        }
        // the second import may retire the first's buffer: translate the source again (a hit)
        let m = self.draw.mem.translate(src, len).and_then(|_| {
            let t = self.draw.mem.translate(dst, len)?;
            Some((self.draw.mem.translate(src, len)?, t))
        });
        let Some((s, t)) = m else {
            log_once("a buffer copy outside importable memory runs on the CPU".into());
            // SAFETY: the caller checked both ranges lie in committed title memory.
            unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
            self.gpu_written
                .push(Written::range(dst as usize, len as usize));
            self.stats.copies += 1;
            return;
        };
        let overlap = src < dst + len && dst < src + len;
        let via = match overlap {
            false => None,
            true => match self.staging(&vec![0; len as usize], staging) {
                Ok(b) => Some(b),
                Err(e) => {
                    // the CPU does the memmove now (out of GPU order, like the other
                    // fallback): dropping the copy would leave the destination stale
                    log_once(format!(
                        "no staging for an overlapping copy, on the CPU: {e}"
                    ));
                    // SAFETY: the caller checked both ranges lie in committed title memory.
                    unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
                    self.gpu_written
                        .push(Written::range(dst as usize, len as usize));
                    self.stats.copies += 1;
                    return;
                }
            },
        };
        self.gpu_written
            .push(Written::range(dst as usize, len as usize));
        global_barrier(d, cb);
        let region = |from: u64, to: u64| {
            [vk::BufferCopy::default()
                .src_offset(from)
                .dst_offset(to)
                .size(len)]
        };
        // SAFETY: `cb` is recording outside a rendering instance (`record` ended it); the
        // ranges lie in live imports (and the staging buffer of `len` bytes).
        unsafe {
            match via {
                None => d.cmd_copy_buffer(cb, s.buffer, t.buffer, &region(s.offset, t.offset)),
                Some(v) => {
                    d.cmd_copy_buffer(cb, s.buffer, v, &region(s.offset, 0));
                    global_barrier(d, cb);
                    d.cmd_copy_buffer(cb, v, t.buffer, &region(0, t.offset));
                }
            }
        }
        global_barrier(d, cb);
        self.stats.copies += 1;
    }

    /// Fills `n` bytes of title memory at `address` with `pattern` repeated, on the GPU in
    /// stream order (`vkCmdFillBuffer` for a dword pattern over whole dwords, else a staged
    /// copy); the CPU fills ranges that cannot be imported, at record time.
    fn fill_memory(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        (address, n): (u64, usize),
        pattern: &[u8],
        staging: &mut Vec<Staging>,
    ) {
        let bytes = || -> Vec<u8> { pattern.iter().copied().cycle().take(n).collect() };
        if n == 0 {
            self.stats.copies += 1;
            return;
        }
        let Some(m) = self.draw.mem.translate(address, n as u64) else {
            log_once("a memory fill outside importable memory runs on the CPU".into());
            // SAFETY: the caller checked the range lies in committed title memory.
            let dst = unsafe { std::slice::from_raw_parts_mut(address as *mut u8, n) };
            dst.copy_from_slice(&bytes());
            self.stats.copies += 1;
            return;
        };
        let dword = match pattern.len() {
            1 => Some([pattern[0]; 4]),
            2 => Some([pattern[0], pattern[1], pattern[0], pattern[1]]),
            4 => Some([pattern[0], pattern[1], pattern[2], pattern[3]]),
            _ => None,
        };
        let whole = m.offset.is_multiple_of(4) && n.is_multiple_of(4);
        let staged = match (dword, whole) {
            (Some(_), true) => None,
            _ => match self.staging(&bytes(), staging) {
                Ok(b) => Some(b),
                Err(e) => {
                    log_once(format!("no staging for a memory fill: {e}"));
                    self.stats.skipped += 1;
                    return;
                }
            },
        };
        self.gpu_written.push(Written::range(address as usize, n));
        global_barrier(d, cb);
        // SAFETY: `cb` is recording outside a rendering instance; the range lies in the
        // import `translate` returned (and the staging buffer holds `n` bytes).
        unsafe {
            match (staged, dword) {
                (Some(v), _) => d.cmd_copy_buffer(
                    cb,
                    v,
                    m.buffer,
                    &[vk::BufferCopy::default()
                        .dst_offset(m.offset)
                        .size(n as u64)],
                ),
                (None, Some(w)) => {
                    d.cmd_fill_buffer(cb, m.buffer, m.offset, n as u64, u32::from_le_bytes(w))
                }
                (None, None) => {}
            }
        }
        global_barrier(d, cb);
        self.stats.copies += 1;
    }

    /// `Write{32,64}BitValueBottomOfPipeX`: the value lands in title memory once every earlier
    /// command of the stream has completed (a global barrier, then a buffer update), as the
    /// title's cross-queue barriers and progress markers expect; the CPU reads them back.
    /// Timestamp writes (flags 1 and 2) are skipped.
    #[allow(clippy::too_many_arguments)]
    fn write_bottom(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        c: &Command,
        address: u64,
        value: u64,
        wide: bool,
        flags: u32,
    ) {
        if flags & 3 != 0 {
            return self.skip(c, "a timestamp write");
        }
        let len = if wide { 8 } else { 4 };
        if !address.is_multiple_of(4) {
            return self.skip(c, "an address not aligned to a dword");
        }
        let Some(m) = self.draw.mem.translate(address, len) else {
            return self.skip(c, "memory we cannot import");
        };
        let bytes = value.to_le_bytes();
        self.gpu_written
            .push(Written::range(address as usize, len as usize));
        global_barrier(d, cb);
        // SAFETY: `cb` is recording outside a rendering instance (`record` ended it); the
        // dword-aligned range lies in the import `translate` returned.
        unsafe { d.cmd_update_buffer(cb, m.buffer, m.offset, &bytes[..len as usize]) };
        self.stats.copies += 1;
    }

    /// `ClearUnorderedAccessView{Uint,Float}`: a buffer view's range is filled with one dword
    /// (`fill_word`), a texture view's subresources cleared whole (a partial clear is skipped).
    #[allow(clippy::too_many_arguments)]
    fn clear_uav(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        c: &Command,
        res: usize,
        desc: Option<[u32; 10]>,
        (float, values): (bool, [u32; 4]),
        rects: &[Rect],
    ) {
        // SAFETY: `res` was recorded by a list method from a resource of ours (or is 0).
        let Some((rd, _)) = (res != 0)
            .then(|| unsafe { info_of(res as *mut _) })
            .flatten()
        else {
            return self.skip(c, "no resource of ours");
        };
        if rd.dimension == 1 {
            let Some((format, address, size, _)) = buffer_view(&View::Unordered(res, 0, desc))
            else {
                return self.skip(c, "a buffer view we cannot read");
            };
            let Some(word) = fill_word(format, float, values) else {
                return self.skip(c, "a buffer clear of a pattern wider than a dword");
            };
            let size = size & !3;
            if size == 0 {
                return;
            }
            let Some(m) = self.draw.mem.translate(address, size) else {
                return self.skip(c, "buffer memory we cannot import");
            };
            if m.offset % 4 != 0 {
                return self.skip(c, "a buffer view not aligned to a dword");
            }
            // SAFETY: `cb` is recording; the range lies in the import `translate` returned.
            unsafe { d.cmd_fill_buffer(cb, m.buffer, m.offset, size, word) };
            self.stats.clears += 1;
            return;
        }
        let Some(img) = self.image(d, cb, res) else {
            return self.skip(c, "the resource has no image");
        };
        if img.info.aspect != vk::ImageAspectFlags::COLOR {
            return self.skip(c, "a UAV clear of a depth image");
        }
        self.own(res);
        let (mip, layer, n) = uav_range(img, desc);
        if !covers(rects, mip_size(img.width, mip), mip_size(img.height, mip)) {
            return self.skip(c, "a partial UAV clear");
        }
        // an integer clear of R9G9B9E5 gives the packed texel
        let emulated = self
            .image_desc(res)
            .is_some_and(|d| format::emulates_rgb9e5(d.format, d.flags));
        let color = if float {
            format::clear_color(img.info.format, values.map(f32::from_bits))
        } else if emulated {
            let [r, g, b] = rgb9e5::unpack(values[0]);
            vk::ClearColorValue {
                float32: [r, g, b, 1.0],
            }
        } else {
            vk::ClearColorValue { uint32: values }
        };
        // SAFETY: `cb` is recording; the image is in GENERAL.
        unsafe {
            d.cmd_clear_color_image(
                cb,
                img.image,
                vk::ImageLayout::GENERAL,
                &color,
                &[range(vk::ImageAspectFlags::COLOR, mip, 1, layer, n)],
            )
        };
        self.stats.clears += 1;
    }

    fn copy_resource(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        c: &Command,
        dst: usize,
        src: usize,
    ) {
        // SAFETY: resources recorded from live objects of ours.
        let (a, b) = unsafe { (info_of(dst as *mut _), info_of(src as *mut _)) };
        let (Some((da, pa)), Some((db, pb))) = (a, b) else {
            return self.skip(c, "not our resources");
        };
        if da.dimension == BUFFER && db.dimension == BUFFER {
            let n = da.width.min(db.width) as usize;
            // SAFETY: both buffers are title memory of at least `n` bytes.
            unsafe { std::ptr::copy(pb as *const u8, pa as *mut u8, n) };
            self.stats.copies += 1;
            return;
        }
        let same = (
            da.dimension,
            da.width,
            da.height,
            da.mip_levels,
            da.depth_or_array_size,
        ) == (
            db.dimension,
            db.width,
            db.height,
            db.mip_levels,
            db.depth_or_array_size,
        ) && format::lookup(da.format, da.flags).map(|f| f.bytes)
            == format::lookup(db.format, db.flags).map(|f| f.bytes)
            && format::emulates_rgb9e5(da.format, da.flags)
                == format::emulates_rgb9e5(db.format, db.flags);
        if !same {
            return self.skip(c, "different textures");
        }
        let (Some(di), Some(si)) = (self.image(d, cb, dst), self.image(d, cb, src)) else {
            return self.skip(c, "the resource has no image");
        };
        if di.depth > 1 || si.depth > 1 {
            return self.skip(c, "a 3D texture copy");
        }
        self.host_to_image(d, cb, src);
        self.own(dst);
        let regions: Vec<vk::ImageCopy> = (0..si.mips)
            .map(|m| {
                let layers = vk::ImageSubresourceLayers {
                    aspect_mask: si.info.aspect & di.info.aspect,
                    mip_level: m,
                    base_array_layer: 0,
                    layer_count: si.layers,
                };
                vk::ImageCopy {
                    src_subresource: layers,
                    dst_subresource: layers,
                    extent: vk::Extent3D {
                        width: mip_size(si.width, m),
                        height: mip_size(si.height, m),
                        depth: 1,
                    },
                    ..Default::default()
                }
            })
            .collect();
        // SAFETY: `cb` is recording; both images are in GENERAL.
        unsafe {
            d.cmd_copy_image(
                cb,
                si.image,
                vk::ImageLayout::GENERAL,
                di.image,
                vk::ImageLayout::GENERAL,
                &regions,
            )
        };
        self.stats.copies += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_texture(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        staging: &mut Vec<Staging>,
        c: &Command,
        (dst, src): (CopyLocation, CopyLocation),
        (x, y, z): (u32, u32, u32),
        source_box: Option<[u32; 6]>,
    ) {
        let CopyLocation::Subresource {
            resource: dres,
            index: dsub,
        } = dst
        else {
            let CopyLocation::Subresource { resource, index } = src else {
                return self.skip(c, "buffer to buffer through footprints");
            };
            let from = (resource, index);
            return self.copy_to_buffer(d, cb, staging, c, dst, (x, y, z), from, source_box);
        };
        let Some(di) = self.image(d, cb, dres) else {
            return self.skip(c, "the destination has no image");
        };
        if di.depth > 1 {
            return self.skip(c, "a 3D texture copy");
        }
        self.own(dres);
        let (dmip, dlayer) = (dsub % di.mips, dsub / di.mips);
        if dlayer >= di.layers {
            return self.skip(c, "subresource out of range");
        }
        let layers = |mip, layer| vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: mip,
            base_array_layer: layer,
            layer_count: 1,
        };
        let offset = vk::Offset3D {
            x: x as i32,
            y: y as i32,
            z: z as i32,
        };
        match src {
            CopyLocation::Footprint {
                resource,
                offset: boff,
                width,
                height,
                depth,
                row_pitch,
                ..
            } => {
                if di.info.aspect != vk::ImageAspectFlags::COLOR
                    || di.info.compressed
                    || source_box.is_some_and(|b| b[0] != 0 || b[1] != 0 || b[2] != 0)
                {
                    return self.skip(c, "depth upload or offset source box");
                }
                // SAFETY: a resource recorded from a live object of ours.
                let Some((bd, base)) = (unsafe { info_of(resource as *mut _) }) else {
                    return self.skip(c, "the source is not ours");
                };
                // the bytes of a texel in the buffer: half the image's when emulated
                let emulated = self
                    .image_desc(dres)
                    .is_some_and(|d| format::emulates_rgb9e5(d.format, d.flags));
                let bpp = if emulated { 4 } else { di.info.bytes };
                let (w, h) = source_box.map_or((width, height), |b| (b[3], b[4]));
                let fits = x + w <= mip_size(di.width, dmip) && y + h <= mip_size(di.height, dmip);
                if bd.dimension != BUFFER
                    || row_pitch == 0
                    || row_pitch % bpp != 0
                    || w == 0
                    || h == 0
                    || !fits
                    || depth != 1
                {
                    return self.skip(c, "unsupported footprint");
                }
                let len =
                    (u64::from(row_pitch) * u64::from(height)).min(bd.width.saturating_sub(boff));
                if len < u64::from(row_pitch) * u64::from(h - 1) + u64::from(w * bpp) {
                    return self.skip(c, "footprint outside the buffer");
                }
                super::capture::note(base + boff, len);
                // SAFETY: the range is inside a buffer backed by title memory.
                let bytes =
                    unsafe { std::slice::from_raw_parts((base + boff) as *const u8, len as usize) };
                let expanded = emulated.then(|| {
                    let (from, to) = (w as usize * 4, w as usize * 8);
                    let mut out = vec![0u8; to * h as usize];
                    for (y, row) in out.chunks_exact_mut(to).enumerate() {
                        rgb9e5::expand(&bytes[y * row_pitch as usize..][..from], row);
                    }
                    out
                });
                let (row_length, image_height) = match expanded {
                    Some(_) => (0, 0),
                    None => (row_pitch / bpp, height),
                };
                let bytes = expanded.as_deref().unwrap_or(bytes);
                let buffer = match self.staging(bytes, staging) {
                    Ok(b) => b,
                    Err(e) => return log_once(format!("staging failed: {e}")),
                };
                let region = [vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: row_length,
                    buffer_image_height: image_height,
                    image_subresource: layers(dmip, dlayer),
                    image_offset: offset,
                    image_extent: vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                }];
                // SAFETY: `cb` is recording; the staging buffer lives until the submit ends.
                unsafe {
                    d.cmd_copy_buffer_to_image(
                        cb,
                        buffer,
                        di.image,
                        vk::ImageLayout::GENERAL,
                        &region,
                    )
                };
                self.stats.copies += 1;
            }
            CopyLocation::Subresource {
                resource: sres,
                index: ssub,
            } => {
                let Some(si) = self.image(d, cb, sres) else {
                    return self.skip(c, "the source has no image");
                };
                self.host_to_image(d, cb, sres);
                let (smip, slayer) = (ssub % si.mips, ssub / si.mips);
                let (sw, sh) = (mip_size(si.width, smip), mip_size(si.height, smip));
                let b = source_box.unwrap_or([0, 0, 0, sw, sh, 1]);
                let (w, h) = (b[3].saturating_sub(b[0]), b[4].saturating_sub(b[1]));
                let fits = b[3] <= sw
                    && b[4] <= sh
                    && x + w <= mip_size(di.width, dmip)
                    && y + h <= mip_size(di.height, dmip);
                let blocks = [x, y, b[0], b[1]].iter().any(|v| v % 4 != 0);
                let emulated = |r| {
                    self.image_desc(r)
                        .is_some_and(|d| format::emulates_rgb9e5(d.format, d.flags))
                };
                if emulated(sres) != emulated(dres) {
                    return self.skip(c, "a copy between packed and half float R9G9B9E5 texels");
                }
                if slayer >= si.layers
                    || si.depth > 1
                    || (di.info.compressed && blocks)
                    || si.info.bytes != di.info.bytes
                    || si.info.aspect != di.info.aspect
                    || w == 0
                    || h == 0
                    || !fits
                {
                    return self.skip(c, "unsupported texture copy");
                }
                let aspect = di.info.aspect;
                let sub = |mip, layer| vk::ImageSubresourceLayers {
                    aspect_mask: aspect,
                    ..layers(mip, layer)
                };
                let region = [vk::ImageCopy {
                    src_subresource: sub(smip, slayer),
                    src_offset: vk::Offset3D {
                        x: b[0] as i32,
                        y: b[1] as i32,
                        z: 0,
                    },
                    dst_subresource: sub(dmip, dlayer),
                    dst_offset: offset,
                    extent: vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                }];
                // SAFETY: `cb` is recording; both images are in GENERAL.
                unsafe {
                    d.cmd_copy_image(
                        cb,
                        si.image,
                        vk::ImageLayout::GENERAL,
                        di.image,
                        vk::ImageLayout::GENERAL,
                        &region,
                    )
                };
                self.stats.copies += 1;
            }
            CopyLocation::Other { .. } => self.skip(c, "unknown source location"),
        }
    }

    /// Mip 0, layer 0 of the colour image made for `resource`, read back to the CPU. None when
    /// the resource has no colour image yet.
    pub fn read_back(&mut self, resource: usize) -> Option<Readback> {
        let Some(t) = self.images.get(&resource).and_then(Option::as_ref) else {
            log_once_pattern(format!(
                "frame {}: no dump, resource {resource} has no image",
                self.frames
            ));
            return None;
        };
        if t.info.aspect != vk::ImageAspectFlags::COLOR {
            log_once_pattern(format!(
                "frame {}: no dump, resource {resource} is not a colour image ({:?})",
                self.frames, t.info.aspect
            ));
            return None;
        }
        let (w, h, bytes) = (t.desc.width as u32, t.desc.height, t.info.bytes);
        self.read_back_image(t.image, w, h, bytes, t.info.format)
    }

    /// The bytes of colour `image` (`w` x `h`, `bytes` per pixel, in GENERAL, idle).
    pub(super) fn read_back_image(
        &self,
        image: vk::Image,
        w: u32,
        h: u32,
        bytes: u32,
        format: vk::Format,
    ) -> Option<Readback> {
        let g = self.gpu;
        let size = u64::from(w) * u64::from(h) * u64::from(bytes);
        let d = &g.device;
        let frame = self.frames;
        let fail = |why: &str| {
            log_once_pattern(format!("frame {frame}: no dump of a {w}x{h} image: {why}"));
        };
        // SAFETY: the buffer and its memory are destroyed before returning; the copy has
        // completed when `submit_once` returns.
        unsafe {
            let buffer = match d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST),
                None,
            ) {
                Ok(b) => b,
                Err(e) => {
                    fail(&format!("the readback buffer: {e}"));
                    return None;
                }
            };
            let req = d.get_buffer_memory_requirements(buffer);
            let flags =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let memory = g.memory_type(req.memory_type_bits, flags).and_then(|ty| {
                d.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty),
                    None,
                )
                .ok()
            });
            let Some(memory) = memory else {
                fail("no host-visible memory for the readback buffer");
                d.destroy_buffer(buffer, None);
                return None;
            };
            let mut out = None;
            if d.bind_buffer_memory(buffer, memory, 0).is_ok() {
                let region = [vk::BufferImageCopy {
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_extent: vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                    ..Default::default()
                }];
                let done = g.submit_once(|d, cb| {
                    d.cmd_copy_image_to_buffer(cb, image, vk::ImageLayout::GENERAL, buffer, &region)
                });
                match done {
                    Ok(()) => match d.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) {
                        Ok(p) => {
                            let mut v = vec![0u8; size as usize];
                            std::ptr::copy_nonoverlapping(p.cast::<u8>(), v.as_mut_ptr(), v.len());
                            d.unmap_memory(memory);
                            out = Some(Readback {
                                width: w,
                                height: h,
                                format,
                                bytes: v,
                            });
                        }
                        Err(e) => fail(&format!("mapping the readback buffer: {e}")),
                    },
                    Err(e) => fail(&format!("the copy submission: {e}")),
                }
            } else {
                fail("binding the readback buffer memory");
            }
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
            out
        }
    }
}

impl Drop for VkBackend<'_> {
    fn drop(&mut self) {
        // SAFETY: the GPU is idle after the wait; images are ours.
        unsafe {
            let _ = self.gpu.device.device_wait_idle();
            self.swapchains.clear();
            if let Some(Some(c)) = self.compositor.take() {
                c.destroy(&self.gpu.device);
            }
            self.sanitizer.take();
            if let Some(mut v) = self.view.take() {
                v.destroy(&self.gpu.device);
            }
            for (_, t) in std::mem::take(&mut self.images) {
                if let Some(t) = t {
                    self.destroy(t);
                }
            }
            for (_, t) in std::mem::take(&mut self.placed) {
                if let Some(t) = t {
                    self.destroy(t);
                }
            }
            self.twins.destroy(&self.gpu.device);
            self.heap.destroy(&self.gpu.device);
            if let Some(mut t) = self.times.take() {
                // The frames since the last report (a replayed capture presents a few).
                t.report();
                t.destroy(&self.gpu.device);
            }
            self.tex.ring.destroy(self.gpu);
            self.tex.destroy(&self.gpu.device);
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::tests::gpu_or_skip;
    use super::*;
    use crate::d3d12::descriptor::{create_depth_stencil_view, create_render_target_view};
    use crate::d3d12::resource::create_at_address;
    use crate::xobj::IID_IUNKNOWN;
    use std::ffi::c_void;

    /// A texture resource over `mem` (the address is never read for textures).
    pub(in crate::backend::vk) fn texture(w: u64, h: u32, format: u32, flags: u32) -> usize {
        let desc = ResourceDesc {
            dimension: TEXTURE2D,
            alignment: 0,
            width: w,
            height: h,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags,
        };
        resource_at(0x1000, desc)
    }

    /// A resource of description `desc` over the memory at `address`.
    pub(in crate::backend::vk) fn resource_at(address: u64, desc: ResourceDesc) -> usize {
        let mut out: *mut c_void = std::ptr::null_mut();
        // SAFETY: `desc` and `out` are valid for the call.
        let hr = unsafe {
            create_at_address(
                std::ptr::null_mut(),
                address,
                &desc,
                0,
                std::ptr::null(),
                &IID_IUNKNOWN,
                &mut out,
            )
        };
        assert_eq!(hr, 0);
        out as usize
    }

    pub(in crate::backend::vk) fn buffer(mem: &mut [u8]) -> usize {
        let desc = ResourceDesc {
            dimension: BUFFER,
            width: mem.len() as u64,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            ..Default::default()
        };
        let mut out: *mut c_void = std::ptr::null_mut();
        // SAFETY: as above.
        let hr = unsafe {
            create_at_address(
                std::ptr::null_mut(),
                mem.as_mut_ptr() as u64,
                &desc,
                0,
                std::ptr::null(),
                &IID_IUNKNOWN,
                &mut out,
            )
        };
        assert_eq!(hr, 0);
        out as usize
    }

    /// An RTV slot for `res`; the slot's memory is leaked with the test.
    pub(in crate::backend::vk) fn rtv(res: usize) -> u64 {
        let slot = Box::leak(Box::new([0u8; 128])).as_mut_ptr() as u64;
        // SAFETY: a live resource and a 128-byte slot.
        unsafe {
            create_render_target_view(std::ptr::null_mut(), res as *mut _, std::ptr::null(), slot)
        };
        slot
    }

    pub(in crate::backend::vk) fn dsv(res: usize) -> u64 {
        let slot = Box::leak(Box::new([0u8; 128])).as_mut_ptr() as u64;
        // SAFETY: as above.
        unsafe {
            create_depth_stencil_view(std::ptr::null_mut(), res as *mut _, std::ptr::null(), slot)
        };
        slot
    }

    #[test]
    fn clear_then_read_back() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let res = texture(16, 8, 28, 1);
        let handle = rtv(res);
        let clear = |color| Command::ClearRenderTarget {
            handle,
            view: crate::d3d12::descriptor::render_target_view(handle),
            color,
            rects: vec![],
        };
        b.execute(&[vec![
            Command::Draw {
                vertices: 3,
                instances: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            clear([1.0, 0.0, 0.2, 1.0]),
            Command::Barriers(vec![]),
        ]]);
        assert_eq!(b.stats.clears, 1);
        assert_eq!(b.stats.draws, 1);
        let r = b.read_back(res).unwrap();
        assert_eq!((r.width, r.height), (16, 8));
        assert!(r.bytes.chunks(4).all(|p| p == [255, 0, 51, 255]));
        // A second clear on the same image replaces the contents.
        b.execute(&[vec![clear([0.0, 1.0, 0.0, 1.0])]]);
        let r = b.read_back(res).unwrap();
        assert!(r.bytes.chunks(4).all(|p| p == [0, 255, 0, 255]));
    }

    #[test]
    fn fill_words_of_buffer_uav_clears() {
        let one = 1.0f32.to_bits();
        assert_eq!(fill_word(28, false, [0; 4]), Some(0));
        assert_eq!(fill_word(0, false, [7, 0, 0, 0]), Some(7));
        assert_eq!(fill_word(41, true, [one, 0, 0, 0]), Some(one));
        // A float clear of an integer view converts the value.
        assert_eq!(fill_word(42, true, [3.0f32.to_bits(), 0, 0, 0]), Some(3));
        assert_eq!(
            fill_word(43, true, [(-2.0f32).to_bits(), 0, 0, 0]),
            Some(-2i32 as u32)
        );
        assert_eq!(fill_word(3, false, [5; 4]), Some(5));
        assert_eq!(fill_word(3, false, [5, 6, 5, 5]), None);
        // RGBA8: four values cannot be one dword pattern.
        assert_eq!(fill_word(28, false, [1, 1, 1, 1]), None);
    }

    #[test]
    fn uav_ranges_follow_the_view_description() {
        let img = Img {
            image: vk::Image::null(),
            info: format::lookup(28, 0).unwrap(),
            width: 64,
            height: 32,
            mips: 4,
            layers: 6,
            depth: 1,
        };
        assert_eq!(uav_range(img, None), (0, 0, 6));
        let w = |dim, a, b, c| Some([28, dim, a, b, c, 0, 0, 0, 0, 0]);
        assert_eq!(uav_range(img, w(4, 2, 0, 0)), (2, 0, 1));
        assert_eq!(uav_range(img, w(5, 1, 2, 3)), (1, 2, 3));
        // Clamped to the image.
        assert_eq!(uav_range(img, w(5, 9, 5, 9)), (3, 5, 1));
    }

    #[test]
    fn uav_clears_fill_textures_and_buffers() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let tex = texture(8, 4, 28, 4);
        let base = super::super::draw::tests::title_memory(&[0xffu8; 4096]);
        // SAFETY: committed title memory of 4096 bytes.
        let buf = buffer(unsafe { std::slice::from_raw_parts_mut(base as *mut u8, 4096) });
        let slot = Box::leak(Box::new([0u8; 64])).as_mut_ptr() as u64;
        // A raw view of dwords 4..12 (first element 4, 8 elements, raw flag).
        let desc = [1u32, 1, 4, 0, 8, 0, 0, 0, 1, 0];
        // SAFETY: a live resource, a valid description, a 64-byte slot.
        unsafe {
            crate::d3d12::descriptor::create_unordered_access_view(
                std::ptr::null_mut(),
                buf as *mut _,
                std::ptr::null_mut(),
                desc.as_ptr().cast(),
                slot,
            )
        };
        let f = |x: f32| x.to_bits();
        b.execute(&[vec![
            Command::ClearUav {
                float: true,
                gpu_handle: 0,
                cpu_handle: 0,
                resource: tex,
                values: [f(1.0), f(0.0), f(0.2), f(1.0)],
                rects: vec![],
            },
            Command::ClearUav {
                float: false,
                gpu_handle: slot,
                cpu_handle: slot,
                resource: buf,
                values: [0x1234_5678; 4],
                rects: vec![],
            },
            Command::Barriers(vec![]),
        ]]);
        assert_eq!(b.stats.clears, 2);
        let r = b.read_back(tex).unwrap();
        assert!(r.bytes.chunks(4).all(|p| p == [255, 0, 51, 255]));
        // SAFETY: the title memory made above.
        let words = unsafe { std::slice::from_raw_parts(base as *const u32, 16) };
        assert!(words[..4]
            .iter()
            .chain(&words[12..])
            .all(|&w| w == u32::MAX));
        assert!(words[4..12].iter().all(|&w| w == 0x1234_5678), "{words:x?}");
        // A partial clear of a texture is skipped.
        b.execute(&[vec![Command::ClearUav {
            float: false,
            gpu_handle: 0,
            cpu_handle: 0,
            resource: tex,
            values: [0; 4],
            rects: vec![[0, 0, 2, 2]],
        }]]);
        assert_eq!(b.stats.clears, 2);
    }

    #[test]
    fn absent_bytes_counts_the_pages_never_touched() {
        let len = 16 * 4096;
        // SAFETY: a fresh private anonymous mapping, unmapped below.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(p, libc::MAP_FAILED);
        let at = p as usize;
        assert_eq!(absent_bytes(at, len), len as u64);
        // SAFETY: inside the mapping.
        unsafe { std::ptr::write_bytes((at + 4096) as *mut u8, 1, 2 * 4096) };
        assert_eq!(absent_bytes(at, len), (len - 2 * 4096) as u64);
        // an unaligned range counts the pages it touches
        assert_eq!(absent_bytes(at + 4096 + 100, 4096), 0);
        assert_eq!(absent_bytes(at + 100, 10), 4096);
        // SAFETY: the mapping made above.
        unsafe { libc::munmap(p, len) };
    }

    #[test]
    fn memory_copies_and_fills_run_on_committed_memory() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        use nativ64::api_ms_win_core_memory as table;
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let a = table::alloc(
            0,
            0x1000,
            table::MEM_RESERVE | table::MEM_COMMIT,
            0x04,
            None,
        )
        .unwrap();
        // SAFETY: the page was just committed read-write.
        let page = unsafe { std::slice::from_raw_parts_mut(a as *mut u8, 0x1000) };
        page[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let mut p = [0u8; 16];
        p[..4].copy_from_slice(&[9, 8, 7, 6]);
        b.execute(&[vec![
            Command::CopyMemory {
                dst: a as u64 + 0x100,
                src: a as u64,
                len: 8,
                flags: 0,
            },
            Command::FillMemory {
                address: a as u64 + 0x200,
                size: 10,
                pattern: p,
                width: 4,
            },
            // not committed: skipped, not a crash
            Command::CopyMemory {
                dst: 0x1000,
                src: a as u64,
                len: 8,
                flags: 0,
            },
        ]]);
        assert_eq!(&page[0x100..0x108], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&page[0x200..0x20a], &[9, 8, 7, 6, 9, 8, 7, 6, 9, 8]);
        assert_eq!(b.stats.copies, 2);
        assert_eq!(b.stats.skipped, 1);
    }

    #[test]
    fn an_overlapping_copy_without_staging_runs_on_the_cpu() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        b.no_staging = true;
        let a = super::super::draw::tests::title_memory(&[1, 2, 3, 4, 5, 6, 7, 8]);
        b.execute(&[vec![Command::CopyMemory {
            dst: a + 4,
            src: a,
            len: 8,
            flags: 0,
        }]]);
        // SAFETY: the page is committed.
        let page = unsafe { std::slice::from_raw_parts(a as *const u8, 12) };
        assert_eq!(page, &[1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!((b.stats.copies, b.stats.skipped), (1, 0));
    }

    #[test]
    fn bottom_of_pipe_writes_land_in_title_memory() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let a = super::super::draw::tests::title_memory(&[0u8; 64]);
        let write = |at: u64, value: u64, wide: bool, flags: u32| Command::WriteBottom {
            address: a + at,
            value,
            wide,
            flush: 0,
            flags,
        };
        b.execute(&[vec![
            write(4, 0x1122_3344_5566_7788, false, 0),
            write(16, 0x1122_3344_5566_7788, true, 0),
            // a timestamp: skipped, the bytes stay as they were
            write(32, 7, false, 1),
        ]]);
        // SAFETY: `title_memory` committed at least 64 bytes at `a`.
        let page = unsafe { std::slice::from_raw_parts(a as *const u8, 64) };
        assert_eq!(
            &page[0..12],
            &[0, 0, 0, 0, 0x88, 0x77, 0x66, 0x55, 0, 0, 0, 0]
        );
        assert_eq!(&page[16..24], &0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(&page[32..36], &[0; 4]);
        assert_eq!((b.stats.copies, b.stats.skipped), (2, 1));
    }

    #[test]
    fn buffer_copies_and_fills_run_in_gpu_order() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let mut init = [0u8; 256];
        for (k, v) in init[128..140].iter_mut().enumerate() {
            *v = k as u8 + 1;
        }
        let a = super::super::draw::tests::title_memory(&init);
        // SAFETY: `title_memory` committed at least 256 bytes at `a`.
        let res = buffer(unsafe { std::slice::from_raw_parts_mut(a as *mut u8, 256) });
        let value = 0x1122_3344_5566_7788u64;
        let write = |at: u64, value: u64| Command::WriteBottom {
            address: a + at,
            value,
            wide: true,
            flush: 0,
            flags: 0,
        };
        b.execute(&[vec![
            // a GPU write, then copies of it: they read the written value, not the old bytes
            write(0, value),
            Command::CopyMemory {
                dst: a + 64,
                src: a,
                len: 8,
                flags: 0,
            },
            Command::CopyBufferRegion {
                dst: res,
                dst_offset: 96,
                src: res,
                src_offset: 64,
                len: 8,
            },
            // overlapping ranges: memmove
            Command::CopyMemory {
                dst: a + 132,
                src: a + 128,
                len: 8,
                flags: 0,
            },
            // a fill after a GPU write to the same bytes wins, a copy before one loses
            write(200, value),
            Command::FillMemory {
                address: a + 200,
                size: 8,
                pattern: [0xab; 16],
                width: 1,
            },
            Command::CopyMemory {
                dst: a + 224,
                src: a + 128,
                len: 4,
                flags: 0,
            },
            write(224, value),
        ]]);
        // SAFETY: as above.
        let page = unsafe { std::slice::from_raw_parts(a as *const u8, 256) };
        let v = value.to_le_bytes();
        assert_eq!(&page[64..72], &v);
        assert_eq!(&page[96..104], &v);
        assert_eq!(&page[128..140], &[1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&page[200..208], &[0xab; 8]);
        assert_eq!(&page[224..232], &v);
        assert_eq!((b.stats.copies, b.stats.skipped), (8, 0), "{:?}", b.stats);
    }

    #[test]
    fn partial_rectangles_clear_only_inside() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let res = texture(16, 8, 28, 1);
        b.execute(&[vec![
            Command::ClearRenderTarget {
                handle: rtv(res),
                view: crate::d3d12::descriptor::render_target_view(rtv(res)),
                color: [0.0; 4],
                rects: vec![],
            },
            Command::ClearRenderTarget {
                handle: rtv(res),
                view: crate::d3d12::descriptor::render_target_view(rtv(res)),
                color: [1.0; 4],
                rects: vec![[0, 0, 4, 4], [8, 6, 100, 100]],
            },
        ]]);
        assert_eq!((b.stats.clears, b.stats.skipped), (2, 0));
        let px = b.read_back(res).unwrap().bytes;
        let at = |x: usize, y: usize| px[(y * 16 + x) * 4];
        assert_eq!((at(0, 0), at(3, 3), at(4, 0), at(0, 4)), (255, 255, 0, 0));
        assert_eq!((at(8, 6), at(15, 7), at(7, 6), at(8, 5)), (255, 255, 0, 0));
    }

    #[test]
    fn integer_targets_and_16_bit_depth_with_stencil_get_images() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let wide = texture(8, 4, 17, 1);
        let depth = texture(8, 4, 118, 2);
        let (bytes, shorts) = (texture(8, 4, 30, 1), texture(8, 4, 36, 1));
        b.execute(&[vec![
            Command::ClearRenderTarget {
                handle: rtv(wide),
                view: crate::d3d12::descriptor::render_target_view(rtv(wide)),
                color: [3.0, 7.0, 0.0, 0.0],
                rects: vec![],
            },
            Command::ClearDepthStencil {
                handle: dsv(depth),
                view: crate::d3d12::descriptor::depth_stencil_view(dsv(depth)),
                flags: 3,
                depth: 0.5,
                stencil: 1,
                rects: vec![],
            },
            Command::ClearRenderTarget {
                handle: rtv(bytes),
                view: crate::d3d12::descriptor::render_target_view(rtv(bytes)),
                color: [1.0, 2.0, 200.0, 255.0],
                rects: vec![],
            },
            Command::ClearRenderTarget {
                handle: rtv(shorts),
                view: crate::d3d12::descriptor::render_target_view(rtv(shorts)),
                color: [300.0, 65535.0, 0.0, 0.0],
                rects: vec![],
            },
        ]]);
        assert_eq!((b.stats.clears, b.stats.skipped), (4, 0));
        let r = b.read_back(wide).unwrap();
        assert!(r.bytes.chunks(8).all(|p| p == [3, 0, 0, 0, 7, 0, 0, 0]));
        let r = b.read_back(bytes).unwrap();
        assert!(r.bytes.chunks(4).all(|p| p == [1, 2, 200, 255]));
        let r = b.read_back(shorts).unwrap();
        assert!(r.bytes.chunks(4).all(|p| p == [44, 1, 255, 255]));
    }

    #[test]
    fn a_written_rgb9e5_texture_is_cleared_uploaded_and_converted() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (target, uploaded) = (texture(8, 4, 67, 5), texture(8, 4, 67, 4));
        let packed = rgb9e5::pack([1.0, 2.0, 0.5]);
        let mut mem = vec![0u8; 256 * 4];
        for row in mem.chunks_mut(256) {
            row[..32].copy_from_slice(&packed.to_le_bytes().repeat(8));
        }
        let src = buffer(&mut mem);
        b.execute(&[vec![
            Command::ClearRenderTarget {
                handle: rtv(target),
                view: crate::d3d12::descriptor::render_target_view(rtv(target)),
                color: [4.0, 0.25, 8.0, 1.0],
                rects: vec![],
            },
            Command::CopyTextureRegion {
                dst: CopyLocation::Subresource {
                    resource: uploaded,
                    index: 0,
                },
                x: 0,
                y: 0,
                z: 0,
                src: CopyLocation::Footprint {
                    resource: src,
                    offset: 0,
                    format: 67,
                    width: 8,
                    height: 4,
                    depth: 1,
                    row_pitch: 256,
                },
                source_box: None,
                flags: 0,
            },
        ]]);
        assert_eq!((b.stats.clears, b.stats.copies, b.stats.skipped), (1, 1, 0));
        let packed_of = |r: super::Readback| {
            let mut out = vec![0u8; r.bytes.len() / 2];
            rgb9e5::compress(&r.bytes, &mut out);
            out
        };
        let cleared = rgb9e5::pack([4.0, 0.25, 8.0]).to_le_bytes();
        let r = packed_of(b.read_back(target).unwrap());
        assert!(r.chunks(4).all(|p| p == cleared));
        let r = packed_of(b.read_back(uploaded).unwrap());
        assert_eq!(r, packed.to_le_bytes().repeat(32));

        // a clear writes the value 9e5 precision holds, not the half float of the request
        b.execute(&[vec![Command::ClearRenderTarget {
            handle: rtv(target),
            view: crate::d3d12::descriptor::render_target_view(rtv(target)),
            color: [1.0, 0.1, 0.0, 1.0],
            rects: vec![],
        }]]);
        let mut expected = vec![0u8; 8];
        rgb9e5::expand(&rgb9e5::pack([1.0, 0.1, 0.0]).to_le_bytes(), &mut expected);
        let r = b.read_back(target).unwrap();
        assert!(r.bytes.chunks(8).all(|t| t[..6] == expected[..6]));
    }

    #[test]
    fn textures_are_copied_to_buffer_footprints() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let colour = texture(8, 4, 28, 1);
        let shared = texture(8, 4, 67, 5);
        let depth = texture(8, 4, 40, 2);
        let size = 3 * 1024;
        // title memory (imported: the GPU writes it) and plain memory (written by the CPU)
        let title = crate::backend::vk::draw::tests::title_memory(&vec![0xcd; size]);
        let imported = resource_at(
            title,
            ResourceDesc {
                dimension: BUFFER,
                width: size as u64,
                height: 1,
                format: 0,
                flags: 0,
                alignment: 0,
                depth_or_array_size: 1,
                mip_levels: 1,
                sample_count: 1,
                sample_quality: 0,
                layout: 1,
            },
        );
        let mut plain = vec![0xcdu8; size];
        let host = buffer(&mut plain);
        let copy =
            |dst, offset, format, src, (x, y): (u32, u32), source_box| Command::CopyTextureRegion {
                dst: CopyLocation::Footprint {
                    resource: dst,
                    offset,
                    format,
                    width: 8,
                    height: 4,
                    depth: 1,
                    row_pitch: 256,
                },
                x,
                y,
                z: 0,
                src: CopyLocation::Subresource {
                    resource: src,
                    index: 0,
                },
                source_box,
                flags: 0,
            };
        let clear = |res, color| Command::ClearRenderTarget {
            handle: rtv(res),
            view: crate::d3d12::descriptor::render_target_view(rtv(res)),
            color,
            rects: vec![],
        };
        let lists = [vec![
            clear(colour, [1.0, 0.0, 1.0, 0.0]),
            clear(shared, [1.0, 2.0, 0.5, 1.0]),
            Command::ClearDepthStencil {
                handle: dsv(depth),
                view: crate::d3d12::descriptor::depth_stencil_view(dsv(depth)),
                flags: 1,
                depth: 0.25,
                stencil: 0,
                rects: vec![],
            },
            copy(imported, 0, 28, colour, (1, 1), Some([2, 0, 0, 5, 2, 1])),
            copy(imported, 1024, 39, depth, (0, 0), None),
            copy(host, 0, 67, shared, (0, 0), None),
            copy(host, 1024, 28, colour, (0, 0), None),
            // in order: the buffer keeps what the image held at the copy
            clear(colour, [0.0, 1.0, 0.0, 1.0]),
        ]];
        b.execute(&lists);
        assert_eq!(b.stats.skipped, 0, "{:?}", b.stats);
        assert!(b.readbacks.is_empty());
        // the colour and depth copies into title memory were the GPU's
        assert!(b.draw.mem.translate(title, size as u64).is_some());
        // SAFETY: the committed title memory made above.
        let out = unsafe { std::slice::from_raw_parts(title as *const u8, size) };
        for (i, &byte) in out[..1024].iter().enumerate() {
            let (row, col) = (i / 256, i % 256);
            let inside = (1..3).contains(&row) && (4..16).contains(&col);
            let want = if inside {
                [255, 0, 255, 0][col % 4]
            } else {
                0xcd
            };
            assert_eq!(byte, want, "row {row} byte {col}");
        }
        for row in out[1024..2048].chunks(256) {
            assert_eq!(row[..32], 0.25f32.to_le_bytes().repeat(8));
            assert!(row[32..].iter().all(|&b| b == 0xcd));
        }
        let packed = rgb9e5::pack([1.0, 2.0, 0.5]).to_le_bytes();
        for row in plain[..1024].chunks(256) {
            assert_eq!(row[..32], packed.repeat(8));
            assert!(row[32..].iter().all(|&b| b == 0xcd));
        }
        for row in plain[1024..2048].chunks(256) {
            assert_eq!(row[..32], [255, 0, 255, 0].repeat(8));
        }
        // outside the buffer: refused
        b.execute(&[vec![copy(
            host,
            size as u64 - 256,
            28,
            colour,
            (0, 0),
            None,
        )]]);
        assert_eq!(b.stats.skipped, 1);
    }

    /// A texture copy into title memory, then a `CopyBufferRegion` of the same range: the GPU
    /// copies read the new bytes (stream order). A texture copy the CPU finishes (plain memory)
    /// does not overwrite a later buffer copy to the same range.
    #[test]
    fn texture_copies_and_buffer_copies_keep_stream_order() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let colour = texture(8, 4, 28, 1);
        let size = 3 * 1024;
        let title = crate::backend::vk::draw::tests::title_memory(&vec![0xcd; size]);
        let desc = ResourceDesc {
            dimension: BUFFER,
            width: size as u64,
            height: 1,
            format: 0,
            flags: 0,
            alignment: 0,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
        };
        let imported = resource_at(title, desc);
        let mut plain = vec![0xcdu8; size];
        let host = buffer(&mut plain);
        let copy = |dst| Command::CopyTextureRegion {
            dst: CopyLocation::Footprint {
                resource: dst,
                offset: 0,
                format: 28,
                width: 8,
                height: 4,
                depth: 1,
                row_pitch: 256,
            },
            x: 0,
            y: 0,
            z: 0,
            src: CopyLocation::Subresource {
                resource: colour,
                index: 0,
            },
            source_box: Some([0, 0, 0, 8, 1, 1]),
            flags: 0,
        };
        let buffers = |dst, dst_offset, src, src_offset| Command::CopyBufferRegion {
            dst,
            dst_offset,
            src,
            src_offset,
            len: 32,
        };
        b.execute(&[vec![
            Command::ClearRenderTarget {
                handle: rtv(colour),
                view: crate::d3d12::descriptor::render_target_view(rtv(colour)),
                color: [1.0, 0.0, 1.0, 0.0],
                rects: vec![],
            },
            // GPU to title memory, then read by a buffer copy of the same submission
            copy(imported),
            buffers(imported, 1024, imported, 0),
            // finished by the CPU, then overwritten by a later buffer copy
            copy(host),
            buffers(host, 0, imported, 2048),
        ]]);
        assert_eq!(b.stats.skipped, 0, "{:?}", b.stats);
        // SAFETY: the committed title memory made above.
        let out = unsafe { std::slice::from_raw_parts(title as *const u8, size) };
        assert_eq!(out[..32], [255, 0, 255, 0].repeat(8));
        assert_eq!(out[1024..1056], [255, 0, 255, 0].repeat(8));
        assert!(plain[..32].iter().all(|&v| v == 0xcd), "{:?}", &plain[..32]);
    }

    /// A texture copy the CPU finishes, then a buffer copy over the middle of its row: the
    /// row keeps the later bytes there and gets the texture's on both sides.
    #[test]
    fn a_later_write_over_part_of_a_readback_row_keeps_the_rest() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let colour = texture(8, 4, 28, 1);
        let mut plain = vec![0xcdu8; 1024];
        let host = buffer(&mut plain);
        let mut other = vec![0x11u8; 64];
        let source = buffer(&mut other);
        b.execute(&[vec![
            Command::ClearRenderTarget {
                handle: rtv(colour),
                view: crate::d3d12::descriptor::render_target_view(rtv(colour)),
                color: [1.0, 0.0, 1.0, 0.0],
                rects: vec![],
            },
            Command::CopyTextureRegion {
                dst: CopyLocation::Footprint {
                    resource: host,
                    offset: 0,
                    format: 28,
                    width: 8,
                    height: 4,
                    depth: 1,
                    row_pitch: 256,
                },
                x: 0,
                y: 0,
                z: 0,
                src: CopyLocation::Subresource {
                    resource: colour,
                    index: 0,
                },
                source_box: Some([0, 0, 0, 8, 1, 1]),
                flags: 0,
            },
            Command::CopyBufferRegion {
                dst: host,
                dst_offset: 8,
                src: source,
                src_offset: 0,
                len: 16,
            },
        ]]);
        assert_eq!(b.stats.skipped, 0, "{:?}", b.stats);
        let texels = [255, 0, 255, 0].repeat(2);
        assert_eq!(plain[..8], texels);
        assert!(
            plain[8..24].iter().all(|&v| v == 0x11),
            "{:?}",
            &plain[..32]
        );
        assert_eq!(plain[24..32], texels);
        assert!(plain[32..].iter().all(|&v| v == 0xcd));
    }

    /// Two textures copied side by side into one footprint of title memory: the GPU copies the
    /// colour one, the CPU finishes the R9G9B9E5 one after the submission. The GPU copy writes
    /// its rows only, so every row of the other is written out.
    #[test]
    fn side_by_side_atlas_copies_keep_both_halves() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (colour, shared) = (texture(8, 4, 28, 1), texture(8, 4, 67, 5));
        let size = 1024;
        let title = crate::backend::vk::draw::tests::title_memory(&vec![0xcd; size]);
        let imported = resource_at(
            title,
            ResourceDesc {
                dimension: BUFFER,
                width: size as u64,
                height: 1,
                format: 0,
                flags: 0,
                alignment: 0,
                depth_or_array_size: 1,
                mip_levels: 1,
                sample_count: 1,
                sample_quality: 0,
                layout: 1,
            },
        );
        let copy = |format, src, x| Command::CopyTextureRegion {
            dst: CopyLocation::Footprint {
                resource: imported,
                offset: 0,
                format,
                width: 16,
                height: 4,
                depth: 1,
                row_pitch: 256,
            },
            x,
            y: 0,
            z: 0,
            src: CopyLocation::Subresource {
                resource: src,
                index: 0,
            },
            source_box: None,
            flags: 0,
        };
        let clear = |res, color| Command::ClearRenderTarget {
            handle: rtv(res),
            view: crate::d3d12::descriptor::render_target_view(rtv(res)),
            color,
            rects: vec![],
        };
        b.execute(&[vec![
            clear(colour, [1.0, 0.0, 1.0, 0.0]),
            clear(shared, [1.0, 2.0, 0.5, 1.0]),
            copy(67, shared, 0),
            copy(28, colour, 8),
        ]]);
        assert_eq!(b.stats.skipped, 0, "{:?}", b.stats);
        // SAFETY: the committed title memory made above.
        let out = unsafe { std::slice::from_raw_parts(title as *const u8, size) };
        let packed = rgb9e5::pack([1.0, 2.0, 0.5]).to_le_bytes();
        for (i, row) in out.chunks(256).enumerate() {
            assert_eq!(row[..32], packed.repeat(8), "row {i}");
            assert_eq!(row[32..64], [255, 0, 255, 0].repeat(8), "row {i}");
            assert!(row[64..].iter().all(|&v| v == 0xcd), "row {i}");
        }
    }

    #[test]
    fn depth_clear_and_unknown_view() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let res = texture(8, 8, 40, 2);
        b.execute(&[vec![
            Command::ClearDepthStencil {
                handle: dsv(res),
                view: crate::d3d12::descriptor::depth_stencil_view(dsv(res)),
                flags: 1,
                depth: 0.5,
                stencil: 0,
                rects: vec![],
            },
            Command::ClearRenderTarget {
                handle: Box::leak(Box::new([0u8; 128])).as_mut_ptr() as u64,
                view: None,
                color: [0.0; 4],
                rects: vec![],
            },
        ]]);
        assert_eq!((b.stats.clears, b.stats.skipped), (1, 1));
    }

    #[test]
    fn buffer_upload_copy_and_texture_copy() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        // 4x2 texels, row pitch 32 bytes (8 texels) in the buffer.
        let mut mem = vec![0u8; 64];
        for r in 0..2usize {
            for t in 0..4usize {
                mem[r * 32 + t * 4..][..4].copy_from_slice(&[r as u8 + 1, t as u8, 7, 255]);
            }
        }
        let src_buf = buffer(&mut mem);
        let mut mem2 = vec![0u8; 64];
        let dst_buf = buffer(&mut mem2);
        let tex = texture(4, 2, 28, 0);
        let copy = tex_copy(tex, src_buf);
        let tex2 = texture(4, 2, 28, 0);
        b.execute(&[vec![
            Command::CopyBufferRegion {
                dst: dst_buf,
                dst_offset: 0,
                src: src_buf,
                src_offset: 0,
                len: 64,
            },
            copy,
            Command::CopyResource {
                dst: tex2,
                src: tex,
                flags: 0,
            },
        ]]);
        assert_eq!(mem2, mem);
        assert_eq!(b.stats.copies, 3);
        for t in [tex, tex2] {
            let r = b.read_back(t).unwrap();
            assert_eq!(r.bytes.len(), 32);
            assert_eq!(&r.bytes[0..4], &[1, 0, 7, 255]);
            assert_eq!(&r.bytes[16..20], &[2, 0, 7, 255]);
            assert_eq!(&r.bytes[28..32], &[2, 3, 7, 255]);
        }
    }

    #[test]
    fn present_dumps_a_png() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let dir = std::env::temp_dir().join(format!("nativ64-dump-{}", std::process::id()));
        b.set_dump_dir(dir.clone());
        let res = texture(6, 4, 28, 1);
        b.execute(&[vec![Command::ClearRenderTarget {
            handle: rtv(res),
            view: crate::d3d12::descriptor::render_target_view(rtv(res)),
            color: [0.0, 0.0, 1.0, 1.0],
            rects: vec![],
        }]]);
        b.present(res, None, None);
        b.present(res, Some([0, 0, 2, 2]), None);
        b.flush_dumps();
        assert_eq!(b.frames(), 2);
        let file = std::fs::File::open(dir.join("frame_00001.png")).unwrap();
        let mut reader = png::Decoder::new(std::io::BufReader::new(file))
            .read_info()
            .unwrap();
        let mut buf = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        assert_eq!((info.width, info.height), (6, 4));
        assert!(buf[..96].chunks(4).all(|p| p == [0, 0, 255, 255]));
        assert!(dir.join("frame_00002.png").exists());
        std::fs::remove_dir_all(dir).unwrap();
        // A resource nothing rendered to presents nothing and dumps nothing.
        let n = b.frames();
        b.present(texture(4, 4, 28, 1), None, None);
        assert_eq!(b.frames(), n + 1);
    }

    fn rss_kb() -> u64 {
        let s = std::fs::read_to_string("/proc/self/statm").unwrap();
        s.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() * 4
    }

    /// Frames of a title: clear a 4K back buffer, present it. The resident size must not grow
    /// with the frame count (images are reused, per-frame buffers freed).
    #[test]
    fn long_run_keeps_a_stable_footprint() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let dir = std::env::temp_dir().join(format!("nativ64-rss-{}", std::process::id()));
        b.set_dump_dir(dir.clone());
        let back = [texture(3840, 2160, 28, 1), texture(3840, 2160, 28, 1)];
        let views = back.map(rtv);
        let mut frame = |i: usize| {
            b.execute(&[vec![Command::ClearRenderTarget {
                handle: views[i % 2],
                view: crate::d3d12::descriptor::render_target_view(views[i % 2]),
                color: [0.0; 4],
                rects: vec![],
            }]]);
            b.present(back[i % 2], None, None);
        };
        for i in 0..8 {
            frame(i);
        }
        let before = rss_kb();
        for i in 8..136 {
            frame(i);
        }
        let grown = rss_kb().saturating_sub(before);
        let _ = std::fs::remove_dir_all(dir);
        assert!(
            grown < 200_000,
            "resident size grew by {grown} kB over 128 frames"
        );
    }

    fn tex_copy(tex: usize, buf: usize) -> Command {
        Command::CopyTextureRegion {
            dst: CopyLocation::Subresource {
                resource: tex,
                index: 0,
            },
            x: 0,
            y: 0,
            z: 0,
            src: CopyLocation::Footprint {
                resource: buf,
                offset: 0,
                format: 28,
                width: 4,
                height: 2,
                depth: 1,
                row_pitch: 32,
            },
            source_box: None,
            flags: 0,
        }
    }
}

#[cfg(test)]
mod image_limit_tests {
    use super::*;

    #[test]
    fn image_depth_checks_d3d12_and_device_limits() {
        for dimension in [TEXTURE1D, TEXTURE2D, TEXTURE3D] {
            for device_max in [16, 2048, 4096] {
                let limits = vk::PhysicalDeviceLimits {
                    max_image_array_layers: if dimension == TEXTURE3D {
                        1
                    } else {
                        device_max
                    },
                    max_image_dimension3_d: if dimension == TEXTURE3D {
                        device_max
                    } else {
                        1
                    },
                    ..Default::default()
                };
                let max = device_max.min(2048);
                let mut desc = ResourceDesc {
                    dimension,
                    depth_or_array_size: max as u16,
                    ..Default::default()
                };
                assert_eq!(image_depth(&desc, &limits).unwrap(), max);
                desc.depth_or_array_size += 1;
                let error = image_depth(&desc, &limits).unwrap_err();
                let expected_dimension = if dimension == TEXTURE3D {
                    "3D depth"
                } else {
                    "array layers"
                };
                assert!(matches!(error, VkError::ImageLimit {
                    dimension: d, requested, max: m
                } if d == expected_dimension && requested == max + 1 && m == max));
                assert_eq!(
                    error.to_string(),
                    format!(
                        "image {expected_dimension} {} exceeds the limit {max}",
                        max + 1
                    )
                );
            }
        }
    }
}
