//! Physical device choice and the `Gpu` (device + one graphics/compute queue).
//!
//! Order: discrete, integrated, virtual, CPU (llvmpipe). `NATIV64_GPU` is an index into the
//! enumeration or a case-insensitive part of the device name. A device must offer Vulkan 1.3
//! (dynamic rendering, the extended dynamic state of 1.3, demote to helper invocation),
//! `VK_EXT_external_memory_host`, buffer device address, timeline semaphores, 64-bit integers,
//! draw parameters, formatless storage image reads and writes (compute, chunk 10c)
//! and the descriptor indexing the bindless set needs (update after bind,
//! partially bound, runtime arrays, non-uniform indexing of sampled and storage images); the
//! refusal names the first missing feature (chunk 10). What the shaders need of subgroups
//! (chunk 7c) is listed in `subgroup`.

use super::pipecache::PipelineCache;
use super::subgroup::Subgroups;
use super::{instance, log_once, vk_try, Result, VkError};
use ash::{
    ext::conservative_rasterization, ext::external_memory_host, ext::memory_budget,
    ext::mesh_shader, khr, vk, Device, Entry, Instance,
};
use std::cell::Cell;
use std::sync::Mutex;

thread_local! {
    /// Nanoseconds this thread's `submit_once` calls spent waiting for their fence, so a
    /// caller can leave the waits out of its own CPU time (the overlay's cpu line).
    static SUBMIT_WAIT_NS: Cell<u64> = const { Cell::new(0) };
    #[cfg(test)]
    pub(super) static SUBMITS: Cell<u64> = const { Cell::new(0) };
}

/// Zeroes the fence-wait counter of this thread.
pub fn reset_submit_wait_ns() {
    SUBMIT_WAIT_NS.with(|c| c.set(0));
}

/// The nanoseconds this thread's `submit_once` calls waited for their fences since the last
/// `reset_submit_wait_ns`.
pub fn submit_wait_ns() -> u64 {
    SUBMIT_WAIT_NS.with(|c| c.get())
}

/// Whether pipelines can ask for robust buffer and image access on their own
/// (`VK_EXT_pipeline_robustness`, with `robustBufferAccess2` and `robustImageAccess2` of
/// `VK_EXT_robustness2`). The D3D11 renderer does, so out-of-range accesses read 0 and drop
/// writes as Direct3D 11 defines them; every other pipeline keeps the device default (the
/// robustness2 features themselves stay off).
fn pipeline_robustness(
    instance: &Instance,
    phys: vk::PhysicalDevice,
    have: &[vk::ExtensionProperties],
) -> bool {
    let has = |n: &std::ffi::CStr| have.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
    if !has(vk::EXT_PIPELINE_ROBUSTNESS_NAME) || !has(vk::EXT_ROBUSTNESS2_NAME) {
        return false;
    }
    let mut pr = vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default();
    let mut r2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut pr)
        .push_next(&mut r2);
    // SAFETY: a query on a physical device of this instance.
    unsafe { instance.get_physical_device_features2(phys, &mut f2) };
    pr.pipeline_robustness != 0 && r2.robust_buffer_access2 != 0 && r2.robust_image_access2 != 0
}

fn fragment_barycentric(
    instance: &Instance,
    phys: vk::PhysicalDevice,
    have: &[vk::ExtensionProperties],
) -> bool {
    if !have
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(khr::fragment_shader_barycentric::NAME))
    {
        return false;
    }
    let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut bary);
    // SAFETY: the physical device belongs to this instance and offers the extension.
    unsafe { instance.get_physical_device_features2(phys, &mut f2) };
    bary.fragment_shader_barycentric != 0
}

/// Whether `VK_EXT_shader_image_atomic_int64` is offered with `shaderImageInt64Atomics` and
/// `R64_UINT` takes storage and atomics (the 64-bit image atomics of D3D12 run on
/// `R32G32_UINT` resources, seen through `R64_UINT` views).
fn image_int64(
    instance: &Instance,
    phys: vk::PhysicalDevice,
    have: &[vk::ExtensionProperties],
) -> bool {
    if !have
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(vk::EXT_SHADER_IMAGE_ATOMIC_INT64_NAME))
    {
        return false;
    }
    let mut f = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
    // SAFETY: a query on a physical device of this instance.
    let fmt = unsafe {
        instance.get_physical_device_features2(phys, &mut f2);
        instance.get_physical_device_format_properties(phys, vk::Format::R64_UINT)
    };
    f.shader_image_int64_atomics != 0
        && fmt.optimal_tiling_features.contains(
            vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE_ATOMIC,
        )
}

// ash 0.38 predates the KHR spelling. The NV feature structure is an ABI alias of
// VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR (including its sType).
const COMPUTE_DERIVATIVES_KHR: &std::ffi::CStr = c"VK_KHR_compute_shader_derivatives";

fn derivative_extension(kind: crate::shader::spirv::ComputeDerivatives) -> &'static std::ffi::CStr {
    match kind {
        crate::shader::spirv::ComputeDerivatives::Khr => COMPUTE_DERIVATIVES_KHR,
        crate::shader::spirv::ComputeDerivatives::Nv => vk::NV_COMPUTE_SHADER_DERIVATIVES_NAME,
    }
}

fn compute_derivatives(
    instance: &Instance,
    phys: vk::PhysicalDevice,
    have: &[vk::ExtensionProperties],
) -> Option<crate::shader::spirv::ComputeDerivatives> {
    use crate::shader::spirv::ComputeDerivatives;
    let kind = [ComputeDerivatives::Khr, ComputeDerivatives::Nv]
        .into_iter()
        .find(|&kind| {
            have.iter()
                .any(|e| e.extension_name_as_c_str() == Ok(derivative_extension(kind)))
        })?;
    let mut derivatives = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut derivatives);
    // SAFETY: the device offers the extension; its KHR and NV feature structures are aliases.
    unsafe { instance.get_physical_device_features2(phys, &mut f2) };
    (derivatives.compute_derivative_group_linear != 0).then_some(kind)
}

/// What `Gpu::adapter_info` reports.
#[derive(Clone, Copy, Debug)]
pub struct AdapterInfo {
    pub vendor_id: u32,
    pub device_id: u32,
    pub vram: u64,
}

pub struct Gpu {
    pub(super) device: Device,
    pub(super) ext_host: external_memory_host::Device,
    /// Enabled EXT entry points and the limits used before pipeline creation and dispatch.
    pub(super) mesh: Option<(mesh_shader::Device, super::mesh::Support)>,
    pub(super) queue: Mutex<vk::Queue>,
    pub(super) queue_family: u32,
    pub(super) mem_props: vk::PhysicalDeviceMemoryProperties,
    pub(super) import_align: usize,
    pub(super) phys: vk::PhysicalDevice,
    /// `VK_KHR_surface` and `VK_KHR_wayland_surface` are enabled on the instance.
    pub(super) wsi_instance: bool,
    /// `VK_KHR_swapchain` is enabled on the device.
    pub(super) wsi_device: bool,
    pub(super) entry: Entry,
    name: String,
    pub(super) instance: Instance,
    /// Sampler and texture features optional in Vulkan (chunk 10b).
    pub(super) caps: Caps,
    /// The subgroup properties, which translated modules are fitted to (chunk 7c).
    pub(super) subgroups: Subgroups,
    /// `VK_EXT_memory_budget` is enabled on the device.
    memory_budget: bool,
    /// Mesh programs take their output counts from the allocation request
    /// (`Host::mesh_alloc_counts`); tests set it, runs read `NATIV64_MESH_ALLOC_COUNTS`.
    pub(super) mesh_alloc_counts: bool,
    /// `VK_KHR_external_memory_fd` and `VK_EXT_external_memory_dma_buf` are enabled: device
    /// memory can be exported as a dma-buf (the xmem pool on drivers that refuse host imports
    /// of shared memory, see `pool`).
    pub(super) dma_buf: Option<khr::external_memory_fd::Device>,
    /// Sparse buffers can be bound on the queue (`sparseBinding`, `sparseResidencyBuffer`, the
    /// queue family flag): a pool range over scattered slots is then one device range.
    pub(super) sparse: bool,
    /// The queue sparse binds go to when the main family cannot bind (its own family).
    pub(super) sparse_queue: Option<Mutex<vk::Queue>>,
    /// The chunk memory type sparse buffers bind to (None: they cannot), found on first use.
    pub(super) sparse_ty: std::sync::OnceLock<Option<u32>>,
    /// The persistent pipeline cache (`persist_pipelines`), if the run keeps one.
    cache: Option<PipelineCache>,
    /// A thread still uses the device (slow compile): `Drop` keeps it and its cache.
    abandoned: std::sync::atomic::AtomicBool,
    /// Command pool, buffer and fence `submit_once` reuses (created on first use).
    submit: Mutex<Option<SubmitState>>,
    /// The batch being recorded (`DxRender::batch`): the stamp of a pipeline's last use.
    pub(super) submit_no: std::sync::atomic::AtomicU64,
    /// Watermark: every submitted batch numbered up to this one has finished on the GPU
    /// (batches run in queue order, so a recycled slot's number clears all below it).
    pub(super) done_no: std::sync::atomic::AtomicU64,
}

struct SubmitState {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
}

/// Optional features the images and samplers of the replay use when they are there.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Caps {
    pub fragment_barycentric: bool,
    pub sample_rate_shading: bool,
    /// `samplerAnisotropy`: the largest ratio the device filters with (None: off).
    pub max_anisotropy: Option<f32>,
    /// `samplerMirrorClampToEdge` (core 1.2).
    pub mirror_clamp: bool,
    /// `textureCompressionBC`.
    pub bc: bool,
    /// `geometryShader`: the rectangle lists need it (chunk 10b).
    pub geometry: bool,
    /// `dualSrcBlend`: MRT1 can supply the second blend source for target 0.
    pub dual_src_blend: bool,
    /// `shaderFloat16` and `shaderRoundingModeRTEFloat16`: explicit RTE conversion.
    pub float16: bool,
    /// Shared vec4 varying locations, capped at the translator's portable ceiling.
    pub varying_locations: u32,
    /// `VK_EXT_conservative_rasterization` is enabled: D3D12's conservative rasterization
    /// becomes overestimation.
    pub conservative: bool,
    /// `VK_EXT_pipeline_robustness` with robust buffer and image access 2 is enabled: a
    /// pipeline may ask for them (`pipeline_robustness`).
    pub robust_pipelines: bool,
    /// `VK_EXT_shader_image_atomic_int64` is enabled and `R64_UINT` is an atomic storage
    /// image: 64-bit image atomics go through binding 3 of the bindless set.
    pub image_int64: bool,
    /// `shaderSharedInt64Atomics` is enabled for LDS atomics.
    pub shared_int64: bool,
    /// `shaderIntegerDotProduct`: packed byte dot products in one instruction.
    pub integer_dot: bool,
    /// `shaderResourceMinLod`: per-instruction LOD clamps on image samples.
    pub resource_min_lod: bool,
    /// `multiDrawIndirect`: one indirect call runs several records (else one call each).
    pub multi_draw_indirect: bool,
    /// Maximum records in one Vulkan indirect draw call.
    pub max_draw_indirect_count: u32,
    /// `drawIndirectCount` (core 1.2): indirect draws whose count a buffer holds.
    pub draw_indirect_count: bool,
    /// `shaderOutputLayer` and `shaderOutputViewportIndex` (core 1.2): a vertex or domain
    /// shader picks the target layer and viewport (D3D11 `VPAndRTArrayIndexFromAnyShader...`).
    pub layer_from_vertex: bool,
    pub compute_derivatives: Option<crate::shader::spirv::ComputeDerivatives>,
}

/// The features of a device we look at, as the 1.0 struct and the 1.1 to 1.3 ones.
#[derive(Default)]
struct Features {
    core: vk::PhysicalDeviceFeatures,
    f11: vk::PhysicalDeviceVulkan11Features<'static>,
    f12: vk::PhysicalDeviceVulkan12Features<'static>,
    f13: vk::PhysicalDeviceVulkan13Features<'static>,
}

impl Features {
    fn query(instance: &Instance, phys: vk::PhysicalDevice) -> Features {
        let mut f = Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f.f11)
            .push_next(&mut f.f12)
            .push_next(&mut f.f13);
        // SAFETY: query on a physical device of this instance.
        unsafe { instance.get_physical_device_features2(phys, &mut f2) };
        f.core = f2.features;
        f
    }

    /// The name of the first feature we need that is missing.
    fn missing(&self) -> Option<&'static str> {
        let need = [
            (self.core.shader_int64, "shaderInt64"),
            (
                self.core.shader_storage_image_read_without_format,
                "shaderStorageImageReadWithoutFormat",
            ),
            (
                self.core.shader_storage_image_write_without_format,
                "shaderStorageImageWriteWithoutFormat",
            ),
            (self.core.depth_clamp, "depthClamp"),
            (self.core.independent_blend, "independentBlend"),
            (self.f11.shader_draw_parameters, "shaderDrawParameters"),
            (self.f12.buffer_device_address, "buffer device address"),
            (self.f12.timeline_semaphore, "timeline semaphores"),
            (self.f12.descriptor_indexing, "descriptorIndexing"),
            (self.f12.runtime_descriptor_array, "runtimeDescriptorArray"),
            (
                self.f12.descriptor_binding_partially_bound,
                "descriptorBindingPartiallyBound",
            ),
            (
                self.f12.descriptor_binding_sampled_image_update_after_bind,
                "descriptorBindingSampledImageUpdateAfterBind",
            ),
            (
                self.f12.descriptor_binding_storage_image_update_after_bind,
                "descriptorBindingStorageImageUpdateAfterBind",
            ),
            (
                self.f12.shader_sampled_image_array_non_uniform_indexing,
                "shaderSampledImageArrayNonUniformIndexing",
            ),
            (
                self.f12.shader_storage_image_array_non_uniform_indexing,
                "shaderStorageImageArrayNonUniformIndexing",
            ),
            (self.f13.dynamic_rendering, "dynamicRendering"),
            (self.f13.synchronization2, "synchronization2"),
            (
                self.f13.shader_demote_to_helper_invocation,
                "shaderDemoteToHelperInvocation",
            ),
        ];
        need.into_iter().find(|(v, _)| *v == 0).map(|(_, n)| n)
    }
}

/// The queue family to use on `phys`, or why the device cannot be used.
fn check(instance: &Instance, phys: vk::PhysicalDevice) -> std::result::Result<u32, String> {
    // SAFETY: queries on a physical device of this instance.
    unsafe {
        let p = instance.get_physical_device_properties(phys);
        if p.api_version < vk::API_VERSION_1_3 {
            return Err("Vulkan 1.3 missing".into());
        }
        let exts = instance
            .enumerate_device_extension_properties(phys)
            .unwrap_or_default();
        if !exts
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(external_memory_host::NAME))
        {
            return Err("VK_EXT_external_memory_host missing".into());
        }
        if let Some(name) = Features::query(instance, phys).missing() {
            return Err(format!("feature {name} missing"));
        }
        if let Some(what) = Subgroups::query(instance, phys).missing() {
            return Err(format!("{what} missing"));
        }
        instance
            .get_physical_device_queue_family_properties(phys)
            .iter()
            .position(|q| {
                q.queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .map(|i| i as u32)
            .ok_or_else(|| "no graphics+compute queue".into())
    }
}

/// `VK_EXT_shader_stencil_export`, which a pixel stage that writes the stencil reference needs.
fn ext_shader_stencil_export_name() -> &'static std::ffi::CStr {
    c"VK_EXT_shader_stencil_export"
}

fn type_rank(t: vk::PhysicalDeviceType) -> u32 {
    match t {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        _ => 3, // CPU (llvmpipe) and others
    }
}

impl Gpu {
    /// What this device offers the shader translator.
    pub fn host(&self) -> crate::shader::spirv::Host {
        // The module cap depends on the driver: record it before anything is translated.
        let vendor = unsafe { self.instance.get_physical_device_properties(self.phys) }.vendor_id;
        super::pipeline::set_driver_vendor(vendor);
        crate::shader::spirv::Host {
            max_module_words: super::pipeline::max_translation_words(),
            fragment_barycentric: self.caps.fragment_barycentric,
            sample_rate_shading: self.caps.sample_rate_shading,
            image_int64: self.caps.image_int64,
            shared_int64: self.caps.shared_int64,
            integer_dot: self.caps.integer_dot,
            resource_min_lod: self.caps.resource_min_lod,
            compute_derivatives: self.caps.compute_derivatives,
            mesh_alloc_counts: self.mesh_alloc_counts,
            typed_store_cas: crate::shader::spirv::emit::typed_store_cas_env(),
            paired_waves: self.paired_waves(),
            full_waves_64: self
                .subgroups
                .can_require(vk::ShaderStageFlags::COMPUTE, 64),
            ..Default::default()
        }
    }

    /// `NATIV64_PAIRWAVE=1` on a device that can run the paired form (`Subgroups::can_pair`):
    /// it is never emitted otherwise.
    fn paired_waves(&self) -> bool {
        if !crate::shader::spirv::emit::paired_waves_env() {
            return false;
        }
        let able = self.subgroups.can_pair();
        if !able {
            static TOLD: std::sync::Once = std::sync::Once::new();
            TOLD.call_once(|| {
                eprintln!(
                    "nativ64-gpu: NATIV64_PAIRWAVE ignored: it needs compute subgroups of 32 by default that can be required full"
                );
            });
        }
        able
    }

    /// Keeps the pipelines built on this device in the run's cache file
    /// (`pipecache`), starting from what the file holds.
    pub fn persist_pipelines(&mut self) {
        let exe = nativ64::process::main_module().and_then(|m| {
            std::path::Path::new(&m.path)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
        });
        let Some(file) = super::pipecache::file_for(
            std::env::var_os("NATIV64_APP_ID"),
            exe.as_deref(),
            std::env::var_os("XDG_CACHE_HOME"),
            std::env::var_os("HOME"),
        ) else {
            log_once("no pipeline cache: neither XDG_CACHE_HOME nor HOME".into());
            return;
        };
        if let Some(dir) = super::tcache::dir_for(&file) {
            super::tcache::open(dir);
        }
        // SAFETY: a query on our physical device.
        let props = unsafe { self.instance.get_physical_device_properties(self.phys) };
        match PipelineCache::open(&self.device, &props, file) {
            Ok(c) => self.cache = Some(c),
            Err(e) => log_once(format!("no pipeline cache: vkCreatePipelineCache: {e}")),
        }
    }

    /// The process is leaving: stops the cache's saver and writes its file now.
    pub fn save_pipeline_cache(&self) {
        super::tcache::flush();
        if let Some(c) = &self.cache {
            c.save_and_stop();
        }
    }

    /// The logical device (the out-of-process compile helper builds its pipelines on it).
    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    /// The cache to hand to pipeline creations (null: none).
    pub(super) fn pipeline_cache(&self) -> vk::PipelineCache {
        self.cache
            .as_ref()
            .map_or(vk::PipelineCache::null(), PipelineCache::handle)
    }

    /// A thread outlives the backend and still uses the device, its cache and layouts: none of
    /// them is destroyed (the process is leaving).
    pub(super) fn abandon(&self) {
        self.abandoned
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// `abandon` was called.
    pub(super) fn abandoned(&self) -> bool {
        self.abandoned.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Counts a pipeline created with `pipeline_cache`.
    pub(super) fn pipeline_added(&self) {
        if let Some(c) = &self.cache {
            c.added();
        }
    }

    /// The stamp of the batch being recorded: a pipeline used now belongs to it.
    pub(super) fn pipeline_use_stamp(&self) -> u64 {
        self.submit_no.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Records that the batch being recorded is number `n` (`DxRender::batch`).
    pub(super) fn note_recording(&self, n: u64) {
        self.submit_no
            .store(n, std::sync::atomic::Ordering::Release);
    }

    /// Records that every batch numbered up to `n` has finished (its slot was recycled after
    /// its fence). Batches run in queue order, so this only ever moves forward.
    pub(super) fn note_done(&self, n: u64) {
        use std::sync::atomic::Ordering;
        let mut cur = self.done_no.load(Ordering::Relaxed);
        while n > cur {
            match self
                .done_no
                .compare_exchange_weak(cur, n, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(c) => cur = c,
            }
        }
    }

    /// Every batch numbered up to this one has finished on the GPU.
    pub(super) fn done_through(&self) -> u64 {
        self.done_no.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Open the best device, honouring the `NATIV64_GPU` environment variable.
    pub fn open() -> Result<Gpu> {
        Gpu::open_with(std::env::var("NATIV64_GPU").ok().as_deref())
    }

    /// Like `open`, with the override given explicitly (an index or a name part).
    pub fn open_with(over: Option<&str>) -> Result<Gpu> {
        let _loader = loader_lock();
        let entry = entry()?;
        let (instance, wsi_instance) = instance::create(&entry)?;
        match Self::pick_and_create(&instance, over) {
            Ok((device, queue_family, phys, name, wsi_device)) => {
                // SAFETY: valid handles of this instance.
                let (mem_props, import_align, ext_host, queue, float16_rte) = unsafe {
                    let mut hp = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
                    let mut fp = vk::PhysicalDeviceFloatControlsProperties::default();
                    let mut p2 = vk::PhysicalDeviceProperties2::default()
                        .push_next(&mut hp)
                        .push_next(&mut fp);
                    instance.get_physical_device_properties2(phys, &mut p2);
                    (
                        instance.get_physical_device_memory_properties(phys),
                        hp.min_imported_host_pointer_alignment as usize,
                        external_memory_host::Device::new(&instance, &device),
                        device.get_device_queue(queue_family, 0),
                        fp.shader_rounding_mode_rte_float16 != 0,
                    )
                };
                // SAFETY: valid handles of this instance.
                let (have, limits) = unsafe {
                    (
                        Features::query(&instance, phys),
                        instance.get_physical_device_properties(phys).limits,
                    )
                };
                let mut caps = Caps {
                    fragment_barycentric: false,
                    sample_rate_shading: have.core.sample_rate_shading != 0,
                    max_anisotropy: (have.core.sampler_anisotropy != 0)
                        .then_some(limits.max_sampler_anisotropy),
                    mirror_clamp: have.f12.sampler_mirror_clamp_to_edge != 0,
                    bc: have.core.texture_compression_bc != 0,
                    geometry: have.core.geometry_shader != 0,
                    dual_src_blend: have.core.dual_src_blend != 0,
                    float16: have.f12.shader_float16 != 0 && float16_rte,
                    varying_locations: (limits.max_vertex_output_components / 4)
                        .min(limits.max_fragment_input_components / 4)
                        .min(32),
                    conservative: false,
                    image_int64: false,
                    shared_int64: have.f12.shader_shared_int64_atomics != 0,
                    integer_dot: have.f13.shader_integer_dot_product != 0,
                    resource_min_lod: have.core.shader_resource_min_lod != 0,
                    multi_draw_indirect: have.core.multi_draw_indirect != 0,
                    max_draw_indirect_count: limits.max_draw_indirect_count,
                    draw_indirect_count: have.f12.draw_indirect_count != 0,
                    layer_from_vertex: have.f12.shader_output_layer != 0
                        && have.f12.shader_output_viewport_index != 0,
                    compute_derivatives: None,
                    robust_pipelines: false,
                };
                // SAFETY: a valid device of this instance.
                let have_exts = unsafe { instance.enumerate_device_extension_properties(phys) }
                    .unwrap_or_default();
                let memory_budget = have_exts
                    .iter()
                    .any(|e| e.extension_name_as_c_str() == Ok(memory_budget::NAME));
                let sparse_family = Self::sparse_family(&instance, phys, queue_family);
                let sparse = have.core.sparse_binding != 0
                    && have.core.sparse_residency_buffer != 0
                    && sparse_family.is_some();
                // SAFETY: the family was asked for at device creation.
                let sparse_queue = sparse_family
                    .filter(|&f| sparse && f != queue_family)
                    .map(|f| Mutex::new(unsafe { device.get_device_queue(f, 0) }));
                let dma_buf = super::pool::dma_buf_offered(&have_exts)
                    .then(|| khr::external_memory_fd::Device::new(&instance, &device));
                caps.conservative = have_exts
                    .iter()
                    .any(|e| e.extension_name_as_c_str() == Ok(conservative_rasterization::NAME));
                caps.image_int64 = image_int64(&instance, phys, &have_exts);
                caps.fragment_barycentric = fragment_barycentric(&instance, phys, &have_exts);
                caps.compute_derivatives = compute_derivatives(&instance, phys, &have_exts);
                caps.robust_pipelines = pipeline_robustness(&instance, phys, &have_exts);
                let subgroups = Subgroups::query(&instance, phys);
                let mesh = super::mesh::Support::query(&instance, phys)
                    .map(|support| (mesh_shader::Device::new(&instance, &device), support));
                Ok(Gpu {
                    mesh,
                    mesh_alloc_counts: crate::shader::spirv::emit::mesh_alloc_counts_env(),
                    caps,
                    subgroups,
                    memory_budget,
                    dma_buf,
                    sparse,
                    sparse_queue,
                    sparse_ty: std::sync::OnceLock::new(),
                    device,
                    ext_host,
                    queue: Mutex::new(queue),
                    queue_family,
                    cache: None,
                    abandoned: std::sync::atomic::AtomicBool::new(false),
                    submit: Mutex::new(None),
                    submit_no: std::sync::atomic::AtomicU64::new(0),
                    done_no: std::sync::atomic::AtomicU64::new(0),
                    mem_props,
                    import_align,
                    phys,
                    wsi_instance,
                    wsi_device,
                    entry,
                    name,
                    instance,
                })
            }
            Err(e) => {
                // SAFETY: nothing was created from the instance.
                unsafe { instance.destroy_instance(None) };
                Err(e)
            }
        }
    }

    fn pick_and_create(
        instance: &Instance,
        over: Option<&str>,
    ) -> Result<(Device, u32, vk::PhysicalDevice, String, bool)> {
        // SAFETY: plain enumeration.
        let devs = vk_try("vkEnumeratePhysicalDevices", unsafe {
            instance.enumerate_physical_devices()
        })?;
        // (enumeration index, device, name, type)
        let mut cands = Vec::new();
        for (i, &d) in devs.iter().enumerate() {
            // SAFETY: valid device.
            let p = unsafe { instance.get_physical_device_properties(d) };
            let name = p
                .device_name_as_c_str()
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_default();
            cands.push((i, d, name, p.device_type));
        }
        if let Some(o) = over {
            let lo = o.to_lowercase();
            let idx = o.parse::<usize>().ok();
            cands.retain(|(i, _, n, _)| match idx {
                Some(k) => *i == k,
                None => n.to_lowercase().contains(&lo),
            });
            if cands.is_empty() {
                return Err(VkError::NoDevice(format!(
                    "NATIV64_GPU={o} matches no device"
                )));
            }
        }
        cands.sort_by_key(|c| (type_rank(c.3), c.0));
        let mut reasons = Vec::new();
        for (_, d, name, _) in cands {
            match check(instance, d) {
                Ok(family) => {
                    let (device, wsi) = Self::create_device(instance, d, family)?;
                    return Ok((device, family, d, name, wsi));
                }
                Err(why) => {
                    log_once(format!("skipping {name}: {why}"));
                    reasons.push(format!("{name}: {why}"));
                }
            }
        }
        Err(VkError::NoDevice(if reasons.is_empty() {
            "no Vulkan device present".into()
        } else {
            reasons.join("; ")
        }))
    }

    /// The device and whether `VK_KHR_swapchain` was enabled on it.
    /// A queue family that binds sparse memory: `family` when it does, else one of its own.
    fn sparse_family(instance: &Instance, phys: vk::PhysicalDevice, family: u32) -> Option<u32> {
        // SAFETY: a query on a physical device of this instance.
        let qs = unsafe { instance.get_physical_device_queue_family_properties(phys) };
        let can = |i: usize| {
            qs.get(i)
                .is_some_and(|q| q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING))
        };
        if can(family as usize) {
            Some(family)
        } else {
            (0..qs.len()).find(|&i| can(i)).map(|i| i as u32)
        }
    }

    fn create_device(
        instance: &Instance,
        phys: vk::PhysicalDevice,
        family: u32,
    ) -> Result<(Device, bool)> {
        let prio = [1.0f32];
        let mut qi = vec![vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&prio)];
        // a family of its own for sparse binding (RADV): one queue of it to bind on
        if let Some(sf) = Self::sparse_family(instance, phys, family).filter(|&f| f != family) {
            qi.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(sf)
                    .queue_priorities(&prio),
            );
        }
        // Everything `missing` checked, plus the optional features the pipelines use when they
        // are there (clip distances, sample shading, wireframe, depth bounds, anisotropy,
        // geometry shaders, vertex and fragment stores and atomics).
        let have_f = Features::query(instance, phys);
        let core = vk::PhysicalDeviceFeatures::default()
            .shader_int64(true)
            .shader_resource_min_lod(have_f.core.shader_resource_min_lod != 0)
            .shader_storage_image_read_without_format(true)
            .shader_storage_image_write_without_format(true)
            .depth_clamp(true)
            .independent_blend(true)
            .dual_src_blend(have_f.core.dual_src_blend != 0)
            .shader_clip_distance(have_f.core.shader_clip_distance != 0)
            .sample_rate_shading(have_f.core.sample_rate_shading != 0)
            .fill_mode_non_solid(have_f.core.fill_mode_non_solid != 0)
            .depth_bounds(have_f.core.depth_bounds != 0)
            .sampler_anisotropy(have_f.core.sampler_anisotropy != 0)
            .texture_compression_bc(have_f.core.texture_compression_bc != 0)
            .geometry_shader(have_f.core.geometry_shader != 0)
            .tessellation_shader(have_f.core.tessellation_shader != 0)
            .multi_draw_indirect(have_f.core.multi_draw_indirect != 0)
            .draw_indirect_first_instance(have_f.core.draw_indirect_first_instance != 0);
        let sparse_ok = have_f.core.sparse_binding != 0 && have_f.core.sparse_residency_buffer != 0;
        let core = core
            .sparse_binding(sparse_ok)
            .sparse_residency_buffer(sparse_ok)
            .vertex_pipeline_stores_and_atomics(have_f.core.vertex_pipeline_stores_and_atomics != 0)
            .fragment_stores_and_atomics(have_f.core.fragment_stores_and_atomics != 0);
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_float16(have_f.f12.shader_float16 != 0)
            .shader_shared_int64_atomics(have_f.f12.shader_shared_int64_atomics != 0)
            .buffer_device_address(true)
            .timeline_semaphore(true)
            .descriptor_indexing(true)
            .runtime_descriptor_array(true)
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_sampled_image_update_after_bind(true)
            .descriptor_binding_storage_image_update_after_bind(true)
            .shader_sampled_image_array_non_uniform_indexing(true)
            .shader_storage_image_array_non_uniform_indexing(true)
            .sampler_mirror_clamp_to_edge(have_f.f12.sampler_mirror_clamp_to_edge != 0)
            .draw_indirect_count(have_f.f12.draw_indirect_count != 0)
            .shader_output_layer(have_f.f12.shader_output_layer != 0)
            .shader_output_viewport_index(have_f.f12.shader_output_viewport_index != 0);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true)
            .shader_demote_to_helper_invocation(true)
            .shader_integer_dot_product(have_f.f13.shader_integer_dot_product != 0)
            .subgroup_size_control(have_f.f13.subgroup_size_control != 0)
            .compute_full_subgroups(have_f.f13.compute_full_subgroups != 0)
            // lets the compile helper tell a driver cache hit from a compile
            .pipeline_creation_cache_control(have_f.f13.pipeline_creation_cache_control != 0);
        let mut f2 = vk::PhysicalDeviceFeatures2::default().features(core);
        // SAFETY: query on a physical device of this instance.
        let have =
            unsafe { instance.enumerate_device_extension_properties(phys) }.unwrap_or_default();
        let swapchain = have
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(khr::swapchain::NAME));
        let mut exts: Vec<*const std::ffi::c_char> = vec![external_memory_host::NAME.as_ptr()];
        let mesh = super::mesh::Support::query(instance, phys);
        let mut mesh_features = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
            .mesh_shader(mesh.is_some())
            .task_shader(mesh.is_some_and(|m| m.task));
        if mesh.is_some() {
            exts.push(mesh_shader::NAME.as_ptr());
        }
        if swapchain {
            exts.push(khr::swapchain::NAME.as_ptr());
        }
        if have
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ext_shader_stencil_export_name()))
        {
            exts.push(ext_shader_stencil_export_name().as_ptr());
        }
        if have
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(memory_budget::NAME))
        {
            exts.push(memory_budget::NAME.as_ptr());
        }
        if have
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(conservative_rasterization::NAME))
        {
            exts.push(conservative_rasterization::NAME.as_ptr());
        }
        if super::pool::dma_buf_offered(&have) {
            exts.push(khr::external_memory_fd::NAME.as_ptr());
            exts.push(ash::ext::external_memory_dma_buf::NAME.as_ptr());
        }
        let reconverge = Subgroups::query(instance, phys).max_reconvergence;
        if reconverge {
            exts.push(khr::shader_maximal_reconvergence::NAME.as_ptr());
        }
        let mut mr = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default()
            .shader_maximal_reconvergence(true);
        let (fault_exts, device_fault) = super::fault::extensions(&have);
        exts.extend(fault_exts.iter().map(|n| n.as_ptr()));
        let int64 = image_int64(instance, phys, &have);
        if int64 {
            exts.push(vk::EXT_SHADER_IMAGE_ATOMIC_INT64_NAME.as_ptr());
        }
        let mut ia64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default()
            .shader_image_int64_atomics(true);
        let barycentric = fragment_barycentric(instance, phys, &have);
        let mut bary_features = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default()
            .fragment_shader_barycentric(true);
        if barycentric {
            exts.push(khr::fragment_shader_barycentric::NAME.as_ptr());
        }
        let derivatives = compute_derivatives(instance, phys, &have);
        if let Some(kind) = derivatives {
            exts.push(derivative_extension(kind).as_ptr());
        }
        let mut derivative_features =
            vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default()
                .compute_derivative_group_linear(true);
        let mut df = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
        let robust = pipeline_robustness(instance, phys, &have);
        if robust {
            exts.push(vk::EXT_PIPELINE_ROBUSTNESS_NAME.as_ptr());
            exts.push(vk::EXT_ROBUSTNESS2_NAME.as_ptr());
        }
        let mut prf =
            vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default().pipeline_robustness(true);
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qi)
            .enabled_extension_names(&exts)
            .push_next(&mut f2)
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        if reconverge {
            info = info.push_next(&mut mr);
        }
        if mesh.is_some() {
            info = info.push_next(&mut mesh_features);
        }
        if device_fault {
            info = info.push_next(&mut df);
        }
        if int64 {
            info = info.push_next(&mut ia64);
        }
        if barycentric {
            info = info.push_next(&mut bary_features);
        }
        if derivatives.is_some() {
            info = info.push_next(&mut derivative_features);
        }
        if robust {
            info = info.push_next(&mut prf);
        }
        // SAFETY: `info` and its pointees outlive the call.
        let device = vk_try("vkCreateDevice", unsafe {
            instance.create_device(phys, &info, None)
        })?;
        crate::compile_helper::set_cache_control(have_f.f13.pipeline_creation_cache_control != 0);
        if !fault_exts.is_empty() {
            super::fault::install(instance, &device, family, device_fault);
        }
        Ok((device, swapchain))
    }

    /// Vendor and device ids, and the bytes of the largest device-local heap (what a DXGI
    /// adapter reports).
    pub fn adapter_info(&self) -> AdapterInfo {
        // SAFETY: `phys` belongs to the live instance.
        let props = unsafe { self.instance.get_physical_device_properties(self.phys) };
        let m = &self.mem_props;
        let vram = m.memory_heaps[..m.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0);
        AdapterInfo {
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            vram,
        }
    }

    /// Name of the chosen physical device.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Every update covers the whole shared push range, including enabled mesh/task stages.
    pub(super) fn push_stages(&self) -> vk::ShaderStageFlags {
        let mut stages = super::bindless::PUSH_STAGES;
        if let Some((_, support)) = &self.mesh {
            stages |= vk::ShaderStageFlags::MESH_EXT;
            if support.task {
                stages |= vk::ShaderStageFlags::TASK_EXT;
            }
        }
        stages
    }

    /// Whether a vertex or domain shader may choose the render target layer and viewport.
    pub fn layer_from_vertex(&self) -> bool {
        self.caps.layer_from_vertex
    }

    /// `minImportedHostPointerAlignment`: required alignment of imported pointers and lengths.
    pub fn import_alignment(&self) -> usize {
        self.import_align
    }

    /// Nanoseconds per timestamp tick, and the valid bits of the queue's timestamps (0:
    /// none).
    pub(super) fn timestamps(&self) -> (f64, u32) {
        // SAFETY: `phys` belongs to the live instance.
        unsafe {
            let limits = self
                .instance
                .get_physical_device_properties(self.phys)
                .limits;
            let queues = self
                .instance
                .get_physical_device_queue_family_properties(self.phys);
            (
                limits.timestamp_period.into(),
                queues
                    .get(self.queue_family as usize)
                    .map_or(0, |q| q.timestamp_valid_bits),
            )
        }
    }

    /// Record one command buffer with `record`, submit it on the queue and wait on a fence.
    ///
    /// One pool, one command buffer and one fence are created on first use and reset for each
    /// call; the `submit` mutex is held for the whole call, so threads take turns.
    pub fn submit_once<F: FnOnce(&Device, vk::CommandBuffer)>(&self, record: F) -> Result<()> {
        self.submit_if(|d, cb| {
            record(d, cb);
            true
        })
    }

    /// As submit_once, but discard an empty recording when the caller returns false.
    /// No fence was armed in that case. The next call resets the pool as usual.
    pub(super) fn submit_if(
        &self,
        record: impl FnOnce(&Device, vk::CommandBuffer) -> bool,
    ) -> Result<()> {
        let d = &self.device;
        let mut slot = self.submit.lock().unwrap();
        // SAFETY: the objects are owned by `self.submit` (destroyed in `Drop`), used only under
        // its mutex; the previous command buffer has finished (every call waits on the fence).
        unsafe {
            if slot.is_none() {
                let pool = vk_try(
                    "vkCreateCommandPool",
                    d.create_command_pool(
                        &vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family),
                        None,
                    ),
                )?;
                let made = (|| {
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
                    Ok::<_, VkError>((cb, fence))
                })();
                match made {
                    Ok((cb, fence)) => *slot = Some(SubmitState { pool, cb, fence }),
                    Err(e) => {
                        d.destroy_command_pool(pool, None);
                        return Err(e);
                    }
                }
            }
            let st = slot.as_ref().unwrap();
            let (cb, fence) = (st.cb, st.fence);
            vk_try(
                "vkResetCommandPool",
                d.reset_command_pool(st.pool, vk::CommandPoolResetFlags::empty()),
            )?;
            vk_try(
                "vkBeginCommandBuffer",
                d.begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                ),
            )?;
            let needed = record(d, cb);
            vk_try("vkEndCommandBuffer", d.end_command_buffer(cb))?;
            if !needed {
                return Ok(());
            }
            #[cfg(test)]
            SUBMITS.with(|n| n.set(n.get() + 1));
            let cbs = [cb];
            let sub = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let submitted = {
                let _step = super::profile::step(super::profile::Step::Submit);
                let q = self.queue.lock().unwrap();
                vk_try("vkQueueSubmit", d.queue_submit(*q, &sub, fence))
            };
            submitted?;
            let w0 = std::time::Instant::now();
            let waited = vk_try("vkWaitForFences", wait_fence(d, fence, "a submission"));
            SUBMIT_WAIT_NS.with(|c| c.set(c.get() + w0.elapsed().as_nanos() as u64));
            // The fence is unsignalled again for the next call, even after a failed wait.
            vk_try("vkResetFences", d.reset_fences(&[fence]))?;
            waited
        }
    }

    /// Handles of the reused submit objects (None before the first `submit_once`).
    #[cfg(test)]
    fn submit_handles(&self) -> Option<(vk::CommandPool, vk::CommandBuffer, vk::Fence)> {
        let s = self.submit.lock().unwrap();
        s.as_ref().map(|s| (s.pool, s.cb, s.fence))
    }

    /// How many bytes images and indirect scratch may fill: `IMAGE_BUDGET`, or what
    /// `NATIV64_VRAM_BUDGET=<MiB>` says, never more than `device_budget`.
    pub(super) fn image_budget(&self) -> u64 {
        static ASKED: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked =
            *ASKED.get_or_init(|| budget_of(std::env::var("NATIV64_VRAM_BUDGET").ok().as_deref()));
        asked.unwrap_or(IMAGE_BUDGET).min(self.device_budget())
    }

    /// How many bytes images and indirect scratch may hold: 80% of the device-local heap budget
    /// `VK_EXT_memory_budget` reports when the device has it, else 60% of the largest
    /// device-local heap.
    pub(super) fn device_budget(&self) -> u64 {
        let p = &self.mem_props;
        let heaps = &p.memory_heaps[..p.memory_heap_count as usize];
        let local = |h: &vk::MemoryHeap| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let Some((at, largest)) = heaps
            .iter()
            .enumerate()
            .filter(|(_, h)| local(h))
            .max_by_key(|(_, h)| h.size)
        else {
            return u64::MAX;
        };
        if self.memory_budget {
            let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
            // SAFETY: a valid physical device of this instance, the extension is enabled.
            unsafe {
                self.instance
                    .get_physical_device_memory_properties2(self.phys, &mut p2)
            };
            let budget = b.heap_budget[at];
            if budget > 0 {
                return budget / 5 * 4;
            }
        }
        largest.size / 5 * 3
    }

    /// Whether images of `format` can be storage images (optimal tiling).
    pub(super) fn storage_format(&self, format: vk::Format) -> bool {
        // SAFETY: a query on a physical device of this instance.
        let p = unsafe {
            self.instance
                .get_physical_device_format_properties(self.phys, format)
        };
        p.optimal_tiling_features
            .contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
    }

    /// Whether images of `format` can be sampled with linear filtering (optimal tiling).
    pub(super) fn linear_filter(&self, format: vk::Format) -> bool {
        // SAFETY: a query on a physical device of this instance.
        let p = unsafe {
            self.instance
                .get_physical_device_format_properties(self.phys, format)
        };
        p.optimal_tiling_features
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
    }

    /// First memory type allowed by `bits` with all of `flags`.
    pub(super) fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem_props.memory_type_count).find(|&i| {
            bits & (1 << i) != 0
                && self.mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(flags)
        })
    }
}

/// The image budget when the environment sets none: with the pipelines, buffers and
/// swapchain beside it, a 1080p run is meant to stay under 4 GiB of device memory.
const IMAGE_BUDGET: u64 = 3 << 30;

/// The budget a `NATIV64_VRAM_BUDGET` value (MiB) asks for; None when empty or not a number.
fn budget_of(value: Option<&str>) -> Option<u64> {
    let mib: u64 = value?.trim().parse().ok()?;
    (mib > 0).then(|| mib.saturating_mul(1 << 20))
}

impl Drop for Gpu {
    fn drop(&mut self) {
        if self.abandoned() {
            std::mem::forget(self.cache.take());
            return;
        }
        // saves and destroys the cache while the device lives
        self.cache = None;
        // SAFETY: objects borrowing the Gpu are gone (lifetimes); device before instance.
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(st) = self.submit.get_mut().unwrap().take() {
                self.device.destroy_fence(st.fence, None);
                self.device.destroy_command_pool(st.pool, None);
            }
            let _loader = loader_lock();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Held while an instance and its device are created or destroyed. The Vulkan loader loads
/// and unloads the drivers and implicit layers there, and doing so on two threads at once
/// (parallel tests opening and dropping `Gpu`s) made one call a null entry point.
pub(crate) fn loader_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The process's libvulkan.so.1, loaded once and never unloaded: a `Gpu` dropped on one
/// thread no longer unloads the loader under another thread that is opening one.
pub(crate) fn entry() -> Result<Entry> {
    static ENTRY: std::sync::OnceLock<std::result::Result<Entry, String>> =
        std::sync::OnceLock::new();
    // SAFETY: loads libvulkan.so.1; the static keeps it loaded for the whole process.
    ENTRY
        .get_or_init(|| unsafe { Entry::load() }.map_err(|e| e.to_string()))
        .clone()
        .map_err(VkError::Load)
}

/// How long a fence wait lasts before it logs that the fence is still unsignalled.
const FENCE_PATIENCE_NS: u64 = 2_000_000_000;

/// Steps of `wait_fence` that ended with the fence unsignalled, in all.
pub(super) static PATIENCE_RAN_OUT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Waits for `fence` as `wait_for_fences(u64::MAX)` would, but in steps of
/// `FENCE_PATIENCE_NS`, logging each step the fence is still unsignalled (a hung GPU or a
/// deadlock shows in the log instead of a silent stall); the time goes to the execute totals.
///
/// # Safety
/// `fence` belongs to `d` and is not destroyed during the call.
pub(super) unsafe fn wait_fence(
    d: &Device,
    fence: vk::Fence,
    what: &str,
) -> ash::prelude::VkResult<()> {
    let t0 = std::time::Instant::now();
    let _step = super::profile::step(super::profile::Step::Wait);
    let r = loop {
        match d.wait_for_fences(&[fence], true, FENCE_PATIENCE_NS) {
            Err(vk::Result::TIMEOUT) => {
                PATIENCE_RAN_OUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if t0.elapsed().as_secs() >= 4 {
                    super::gpumem::dump_va_log();
                }
                eprintln!(
                    "nativ64-gpu: still waiting for the fence of {what} after {:.1} s",
                    t0.elapsed().as_secs_f64()
                )
            }
            r => break r,
        }
    };
    if let Err(e) = r {
        super::fault::report(e);
    }
    super::profile::exec_since(super::profile::Exec::WaitNs, t0);
    r
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_budget_variable_is_a_count_of_mib() {
        assert_eq!(super::budget_of(Some("2048")), Some(2 << 30));
        for v in [None, Some(""), Some("0"), Some("2g")] {
            assert_eq!(super::budget_of(v), None);
        }
    }

    use super::super::tests::gpu_or_skip;
    use super::*;

    #[test]
    fn open_reports_a_name() {
        let Some(g) = gpu_or_skip() else { return };
        println!("device: {}", g.name());
        assert!(!g.name().is_empty());
        assert!(g.import_alignment().is_power_of_two());
    }

    #[test]
    fn gpus_open_and_drop_on_several_threads() {
        let Some(g) = gpu_or_skip() else { return };
        drop(g);
        let threads: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| {
                    for _ in 0..8 {
                        drop(Gpu::open().unwrap());
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
    }

    #[test]
    fn override_by_index_and_name() {
        let Some(g) = gpu_or_skip() else { return };
        let name = g.name().to_string();
        drop(g);
        // By name part, in another case.
        let part = name.split_whitespace().next().unwrap().to_uppercase();
        let g2 = Gpu::open_with(Some(&part)).unwrap();
        assert!(g2.name().to_lowercase().contains(&part.to_lowercase()));
        drop(g2);
        // By index: some index works.
        let by_index = (0..8).find_map(|i| Gpu::open_with(Some(&i.to_string())).ok());
        assert!(by_index.is_some());
        // An override matching nothing is an error, not a fallback.
        assert!(matches!(
            Gpu::open_with(Some("no-such-gpu-xyz")),
            Err(VkError::NoDevice(_))
        ));
    }

    #[test]
    fn submit_once_runs_the_recorder() {
        let Some(g) = gpu_or_skip() else { return };
        let mut ran = false;
        g.submit_once(|_, _| ran = true).unwrap();
        assert!(ran);
    }

    #[test]
    fn submit_once_reuses_its_objects() {
        let Some(g) = gpu_or_skip() else { return };
        let mut n = 0;
        g.submit_once(|_, _| n += 1).unwrap();
        let first = g.submit_handles().unwrap();
        g.submit_once(|_, _| n += 1).unwrap();
        assert_eq!(n, 2);
        assert_eq!(g.submit_handles().unwrap(), first);
    }

    #[test]
    fn submit_once_counts_its_fence_wait() {
        let Some(g) = gpu_or_skip() else { return };
        reset_submit_wait_ns();
        g.submit_once(|_, _| {}).unwrap();
        assert!(
            submit_wait_ns() > 0,
            "the wait for the fence was counted, so callers can leave it out of their CPU time"
        );
    }
}
