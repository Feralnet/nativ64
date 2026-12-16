//! The bindless descriptor set, the view table and the per-submission arena of root blocks
//! (chunk 10a, `docs/shaders.md`, Chunk 10 design).
//!
//! * `Bindless`: one set layout (set 0: binding 0 sampled images, 1 storage images, 2 samplers,
//!   each `UPDATE_AFTER_BIND | PARTIALLY_BOUND` and sized by what the device allows, at most
//!   `1 << 20`), one pool, one set and the pipeline layout (that set and an 8-byte push constant,
//!   the device address of the draw's root block). Chunk 10b writes bindings 0 and 2 (`textures.rs`)
//!   and adds, per list of static samplers a pipeline pair uses, a set 1 of immutable samplers
//!   and the pipeline layout with it (`Bindless::layouts`).
//! * `ViewTable`: one 32-byte record per descriptor-registry index (`descriptor::VIEWS`),
//!   `{u32 kind, u32 dxgi format, u64 address, u32 size, u32 stride, u32 element, u32 dst_sel}`
//!   (`dst_sel`: the four RDNA component selectors; `element`: the typed decoding of the format, `shader::resource::typed_code`), in a
//!   host-visible, device-addressable buffer that grows by doubling. Kind 1 is a buffer (the
//!   address already translated to the device). Kind 2 is a sampled texture, `{2, dxgi format,
//!   u32 word1, u32 word2, u32 word3, u32 word4, 0, 0}`: words 1 to 4 of the image descriptor the
//!   console would hold (size, mip range, type, array range or depth), for programs that compute with them. Kind 3
//!   is an unordered texture (`{3, dxgi format, 0, ...}`); kind 0 is anything else.
//! * `HostBuf`: a persistently mapped, device-addressable buffer (the table and the arena).
//!
//! shortcuts: the view table is host-visible memory only (no staging into device-local
//! memory); a record whose memory does not translate stays kind 0 and is tried again at the
//! next submission.

use super::gpumem::GpuMemory;
use super::replay::mip_count;
use super::sampler::{SamplerCache, Spec};
use super::textures::placed_desc;
use super::{log_once, vk_try, Gpu, Result, VkError};
use crate::d3d12::descriptor::View;
use crate::d3d12::resource::info_of_checked;
use crate::fx::HashMap;
use crate::shader::resource::{
    buffer_selectors, dxgi_typed, typed_bytes, unified_word3, SamplerDesc,
};
use ash::vk;

/// Descriptors per binding the bindless set is sized for, at most.
const MAX_BINDLESS: u32 = 1 << 20;
/// Bytes of one view record.
pub const RECORD: usize = 32;
/// Where record 0 keeps the address of the feedback buffer (`ViewTable::set_feedback`).
const FEEDBACK_AT: usize = 24;

/// A host-visible buffer with a device address, mapped for its whole life.
pub struct HostBuf<'g> {
    gpu: &'g Gpu,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    pub size: usize,
    pub address: vk::DeviceAddress,
}

impl<'g> HostBuf<'g> {
    pub fn new(gpu: &'g Gpu, size: usize) -> Result<HostBuf<'g>> {
        let d = &gpu.device;
        let size = size.max(RECORD);
        // SAFETY: each object is destroyed on the error paths and by `Drop`.
        unsafe {
            let buffer = vk_try(
                "vkCreateBuffer",
                d.create_buffer(
                    &vk::BufferCreateInfo::default().size(size as u64).usage(
                        vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                            | vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::INDEX_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_DST,
                    ),
                    None,
                ),
            )?;
            let req = d.get_buffer_memory_requirements(buffer);
            let host =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            // Device-local and host-visible when there is such memory (resizable BAR, integrated
            // GPUs), else plain host memory.
            let ty = gpu
                .memory_type(
                    req.memory_type_bits,
                    host | vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )
                .or_else(|| gpu.memory_type(req.memory_type_bits, host));
            let Some(ty) = ty else {
                d.destroy_buffer(buffer, None);
                return Err(VkError::NoMemoryType);
            };
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let memory = match d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty)
                    .push_next(&mut flags),
                None,
            ) {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_buffer(buffer, None);
                    return Err(VkError::Vk("vkAllocateMemory", e));
                }
            };
            let mapped = d
                .bind_buffer_memory(buffer, memory, 0)
                .and_then(|_| d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()));
            let ptr = match mapped {
                Ok(p) => p.cast::<u8>(),
                Err(e) => {
                    d.free_memory(memory, None);
                    d.destroy_buffer(buffer, None);
                    return Err(VkError::Vk("vkMapMemory", e));
                }
            };
            std::ptr::write_bytes(ptr, 0, size);
            let address =
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            super::va_log(true, "hostbuf", address, size, "");
            Ok(HostBuf {
                gpu,
                buffer,
                memory,
                ptr,
                size,
                address,
            })
        }
    }

    /// Copies `bytes` to `at` (inside the buffer).
    pub fn write(&mut self, at: usize, bytes: &[u8]) {
        assert!(at + bytes.len() <= self.size);
        // SAFETY: inside the mapping, which lives as long as the buffer.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(at), bytes.len()) };
    }

    /// `n` bytes at `at`, read back.
    pub fn read(&self, at: usize, n: usize) -> Vec<u8> {
        assert!(at + n <= self.size);
        // SAFETY: inside the mapping.
        unsafe { std::slice::from_raw_parts(self.ptr.add(at), n) }.to_vec()
    }
}

impl Drop for HostBuf<'_> {
    fn drop(&mut self) {
        // SAFETY: created by `new`; the queue is idle when a backend drops or replaces it.
        super::va_log(false, "hostbuf", self.address, self.size, "");
        unsafe {
            self.gpu.device.destroy_buffer(self.buffer, None);
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}

/// The stages that read the push constant (the root block's address).
pub const PUSH_STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw()
        | vk::ShaderStageFlags::FRAGMENT.as_raw()
        | vk::ShaderStageFlags::COMPUTE.as_raw(),
);

/// Sets of immutable samplers a pool holds room for.
const STATIC_SETS: u32 = 512;
/// Samplers in one such set, at most.
const STATIC_SAMPLERS: u32 = 16;

/// The pipeline layout of one list of static samplers: set 0, set 1 (when the list is not
/// empty) and the push constant.
#[derive(Clone, Copy)]
pub struct Layouts {
    pub layout: vk::PipelineLayout,
    pub set1: Option<vk::DescriptorSet>,
}

struct StaticSet {
    set_layout: vk::DescriptorSetLayout,
    layouts: Layouts,
}

/// The owned pieces to make a `Layouts` off the replay thread: a compile worker translating a
/// giant module has no `Bindless`, so it gets one of these (from `Bindless::factory`) and makes
/// the layout itself, on the same device. Structurally equal to what `Bindless::layouts`
/// makes, so the pipeline made with it binds the same sets.
pub struct LayoutFactory {
    device: ash::Device,
    set_layout: vk::DescriptorSetLayout,
    plain_layout: vk::PipelineLayout,
    push_stages: vk::ShaderStageFlags,
    mirror_clamp: bool,
    max_anisotropy: Option<f32>,
    /// What the factories of one `Bindless` made, per list of static samplers: the budget
    /// defers hundreds of compute modules, and their rebuilds after an eviction, to the
    /// workers, and one sampler, set layout and pipeline layout each per module would pass
    /// the device's sampler limit (4000 on NVIDIA).
    made: FactoryMade,
}

/// Layouts a `LayoutFactory` made, shared by the factories of one `Bindless` (kept for the
/// device's life: a slow compile may still use them).
type FactoryMade = std::sync::Arc<std::sync::Mutex<HashMap<Vec<SamplerDesc>, Layouts>>>;

/// Pools of the sets `LayoutFactory` allocated (a descriptor pool must outlive its sets;
/// one per list of static samplers, see `LayoutFactory::made`).
static FACTORY_POOLS: std::sync::Mutex<Vec<vk::DescriptorPool>> = std::sync::Mutex::new(Vec::new());

impl LayoutFactory {
    /// The layout without static samplers.
    pub fn plain_layout(&self) -> vk::PipelineLayout {
        self.plain_layout
    }

    /// `Bindless::layouts` for `samplers`, made once per list by the factories of one
    /// `Bindless`.
    pub fn make(&self, samplers: &[SamplerDesc]) -> std::result::Result<Layouts, String> {
        if samplers.is_empty() {
            return Ok(Layouts {
                layout: self.plain_layout,
                set1: None,
            });
        }
        if samplers.len() > STATIC_SAMPLERS as usize {
            return Err(format!("{} static samplers", samplers.len()));
        }
        // held while making: two workers wanting the same list make it once
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&l) = made.get(samplers) {
            return Ok(l);
        }
        let l = self.make_new(samplers)?;
        made.insert(samplers.to_vec(), l);
        Ok(l)
    }

    /// Layouts made with new objects (samplers, set layout, pipeline layout and the set).
    fn make_new(&self, samplers: &[SamplerDesc]) -> std::result::Result<Layouts, String> {
        let d = &self.device;
        let handles = samplers
            .iter()
            .map(|desc| {
                super::sampler::make_on(
                    d,
                    self.mirror_clamp,
                    self.max_anisotropy,
                    &Spec::from_static(desc),
                )
                .ok_or("a static sampler")
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        // SAFETY: objects made here are owned by the kept pool or destroyed on the error paths.
        unsafe {
            let size = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(STATIC_SAMPLERS)];
            let pool = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&size),
                    None,
                )
                .map_err(|e| format!("vkCreateDescriptorPool: {e}"))?;
            let each: Vec<[vk::Sampler; 1]> = handles.iter().map(|&h| [h]).collect();
            let bindings: Vec<_> = each
                .iter()
                .enumerate()
                .map(|(k, h)| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(k as u32)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .stage_flags(vk::ShaderStageFlags::ALL)
                        .immutable_samplers(h)
                })
                .collect();
            let set_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(|e| format!("vkCreateDescriptorSetLayout: {e}"))?;
            let both = [self.set_layout, set_layout];
            let set = match d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&both[1..]),
            ) {
                Ok(s) => s[0],
                Err(e) => {
                    d.destroy_descriptor_set_layout(set_layout, None);
                    d.destroy_descriptor_pool(pool, None);
                    return Err(format!("vkAllocateDescriptorSets (static samplers): {e}"));
                }
            };
            let push = [vk::PushConstantRange::default()
                .stage_flags(self.push_stages)
                .offset(0)
                .size(8)];
            let layout = match d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&both)
                    .push_constant_ranges(&push),
                None,
            ) {
                Ok(l) => l,
                Err(e) => {
                    d.destroy_descriptor_set_layout(set_layout, None);
                    d.destroy_descriptor_pool(pool, None);
                    return Err(format!("vkCreatePipelineLayout: {e}"));
                }
            };
            FACTORY_POOLS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(pool);
            Ok(Layouts {
                layout,
                set1: Some(set),
            })
        }
    }
}

/// The bindless set and the pipeline layouts draws use.
pub struct Bindless<'g> {
    gpu: &'g Gpu,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    /// Pool of the sets of static samplers (made at the first one).
    pool1: vk::DescriptorPool,
    pub set: vk::DescriptorSet,
    /// The layout without static samplers.
    pub layout: vk::PipelineLayout,
    /// Descriptors per binding: registry indices from here on cannot be written.
    pub count: u32,
    statics: HashMap<Vec<SamplerDesc>, StaticSet>,
    /// What this `Bindless`'s factories made (`LayoutFactory::made`).
    factory_made: FactoryMade,
}

impl<'g> Bindless<'g> {
    pub fn new(gpu: &'g Gpu) -> Result<Bindless<'g>> {
        let d = &gpu.device;
        // SAFETY: a query on our device; the objects are destroyed by `Drop` (or here on error).
        unsafe {
            let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p12);
            gpu.instance
                .get_physical_device_properties2(gpu.phys, &mut p2);
            // Two storage bindings (1: the views, 3: their `R64_UINT` twins for the 64-bit
            // atomics), two sampler ones (2: plain, 4: the comparison variants for the depth
            // compares) and two sampled ones (0, and 5: its unsigned integer twin) count
            // against one limit each: those limits are halved.
            let shared = [
                p12.max_per_stage_descriptor_update_after_bind_storage_images,
                p12.max_per_stage_descriptor_update_after_bind_samplers,
                p12.max_descriptor_set_update_after_bind_storage_images,
                p12.max_descriptor_set_update_after_bind_samplers,
                p12.max_per_stage_descriptor_update_after_bind_sampled_images,
                p12.max_descriptor_set_update_after_bind_sampled_images,
            ]
            .into_iter()
            .map(|l| l / 2)
            .min()
            .unwrap_or(0);
            let n = [
                // the four image bindings (0, 1, 3, 5) all count against the per-stage
                // resources
                p12.max_per_stage_update_after_bind_resources / 4,
                shared,
            ]
            .into_iter()
            .min()
            .unwrap_or(0)
            // room for the static samplers of a pipeline's own set, which count against the
            // same per-stage and per-set limits (validation: 1048577 > 1048576)
            .saturating_sub(STATIC_SAMPLERS)
            .min(MAX_BINDLESS);
            if n == 0 {
                return Err(VkError::Invalid("no update-after-bind descriptors"));
            }
            let stages = vk::ShaderStageFlags::ALL;
            let kinds = [
                vk::DescriptorType::SAMPLED_IMAGE,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::SAMPLER,
                // the `R64_UINT` views of the storage images (64-bit atomics)
                vk::DescriptorType::STORAGE_IMAGE,
                // the comparison variants of the heap samplers (depth compares)
                vk::DescriptorType::SAMPLER,
                // the unsigned integer sampled views (binding 0's twin)
                vk::DescriptorType::SAMPLED_IMAGE,
            ];
            let bindings: Vec<_> = kinds
                .iter()
                .enumerate()
                .map(|(i, &t)| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i as u32)
                        .descriptor_type(t)
                        .descriptor_count(n)
                        .stage_flags(stages)
                })
                .collect();
            let flags = [vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
                | vk::DescriptorBindingFlags::PARTIALLY_BOUND; 6];
            let mut bf =
                vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let set_layout = vk_try(
                "vkCreateDescriptorSetLayout",
                d.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                        .bindings(&bindings)
                        .push_next(&mut bf),
                    None,
                ),
            )?;
            // `this` owns what exists so far: an error returns it and `Drop` cleans up.
            let mut this = Bindless {
                gpu,
                set_layout,
                pool: vk::DescriptorPool::null(),
                pool1: vk::DescriptorPool::null(),
                set: vk::DescriptorSet::null(),
                layout: vk::PipelineLayout::null(),
                count: n,
                statics: HashMap::default(),
                factory_made: FactoryMade::default(),
            };
            let sizes: Vec<_> = kinds
                .iter()
                .map(|&t| vk::DescriptorPoolSize::default().ty(t).descriptor_count(n))
                .collect();
            this.pool = vk_try(
                "vkCreateDescriptorPool",
                d.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                ),
            )?;
            let layouts = [set_layout];
            this.set = vk_try(
                "vkAllocateDescriptorSets",
                d.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(this.pool)
                        .set_layouts(&layouts),
                ),
            )?[0];
            let push = [vk::PushConstantRange::default()
                .stage_flags(gpu.push_stages())
                .offset(0)
                .size(8)];
            this.layout = vk_try(
                "vkCreatePipelineLayout",
                d.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&push),
                    None,
                ),
            )?;
            Ok(this)
        }
    }

    /// The owned pieces a compile worker needs to make a `Layouts` without this `Bindless`.
    pub fn factory(&self) -> LayoutFactory {
        LayoutFactory {
            device: self.gpu.device.clone(),
            set_layout: self.set_layout,
            plain_layout: self.layout,
            push_stages: self.gpu.push_stages(),
            mirror_clamp: self.gpu.caps.mirror_clamp,
            max_anisotropy: self.gpu.caps.max_anisotropy,
            made: self.factory_made.clone(),
        }
    }

    /// The pipeline layout for `samplers` (the pair's static samplers, set 1 binding k being
    /// `samplers[k]`) and the set to bind at set 1, made on first use.
    pub fn layouts(
        &mut self,
        samplers: &[SamplerDesc],
        cache: &mut SamplerCache<'_>,
    ) -> std::result::Result<Layouts, String> {
        if samplers.is_empty() {
            return Ok(Layouts {
                layout: self.layout,
                set1: None,
            });
        }
        if let Some(s) = self.statics.get(samplers) {
            return Ok(s.layouts);
        }
        if samplers.len() > STATIC_SAMPLERS as usize {
            return Err(format!("{} static samplers", samplers.len()));
        }
        let handles = samplers
            .iter()
            .map(|d| cache.get(Spec::from_static(d)).ok_or("a static sampler"))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let d = &self.gpu.device;
        // SAFETY: objects made here are destroyed on each error path or owned by `statics`.
        unsafe {
            if self.pool1 == vk::DescriptorPool::null() {
                let size = [vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::SAMPLER)
                    .descriptor_count(STATIC_SETS * STATIC_SAMPLERS)];
                self.pool1 = d
                    .create_descriptor_pool(
                        &vk::DescriptorPoolCreateInfo::default()
                            .max_sets(STATIC_SETS)
                            .pool_sizes(&size),
                        None,
                    )
                    .map_err(|e| format!("vkCreateDescriptorPool: {e}"))?;
            }
            let each: Vec<[vk::Sampler; 1]> = handles.iter().map(|&h| [h]).collect();
            let bindings: Vec<_> = each
                .iter()
                .enumerate()
                .map(|(k, h)| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(k as u32)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .stage_flags(vk::ShaderStageFlags::ALL)
                        .immutable_samplers(h)
                })
                .collect();
            let set_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(|e| format!("vkCreateDescriptorSetLayout: {e}"))?;
            let both = [self.set_layout, set_layout];
            let set = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool1)
                    .set_layouts(&both[1..]),
            );
            let set = match set {
                Ok(s) => s[0],
                Err(e) => {
                    d.destroy_descriptor_set_layout(set_layout, None);
                    return Err(format!("vkAllocateDescriptorSets (static samplers): {e}"));
                }
            };
            let push = [vk::PushConstantRange::default()
                .stage_flags(self.gpu.push_stages())
                .offset(0)
                .size(8)];
            let layout = match d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&both)
                    .push_constant_ranges(&push),
                None,
            ) {
                Ok(l) => l,
                Err(e) => {
                    d.destroy_descriptor_set_layout(set_layout, None);
                    return Err(format!("vkCreatePipelineLayout: {e}"));
                }
            };
            let layouts = Layouts {
                layout,
                set1: Some(set),
            };
            self.statics.insert(
                samplers.to_vec(),
                StaticSet {
                    set_layout,
                    layouts,
                },
            );
            Ok(layouts)
        }
    }
}

impl Drop for Bindless<'_> {
    fn drop(&mut self) {
        if self.gpu.abandoned() {
            // a slow compile still uses these layouts
            return;
        }
        let d = &self.gpu.device;
        // SAFETY: created by `new` on this device, the queue idle; null handles are no-ops.
        unsafe {
            for s in self.statics.values() {
                d.destroy_pipeline_layout(s.layouts.layout, None);
                d.destroy_descriptor_set_layout(s.set_layout, None);
            }
            d.destroy_descriptor_pool(self.pool1, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// What a registry view comes to in the table.
enum Rec {
    /// A buffer view whose memory translated: the record.
    /// With the title address span it points into.
    Buffer([u8; RECORD], (u64, u64)),
    /// A sampled or unordered texture view: the numeric metadata record.
    Texture([u8; RECORD]),
    /// Kind 0: neither (samplers or unsupported views).
    None,
    /// A buffer view whose memory does not translate (yet).
    Retry,
}

/// The record of one registry view: a buffer view of memory that translates is kind 1.
fn record_of(view: &View, mem: &mut GpuMemory<'_>) -> Rec {
    match buffer_view(view) {
        None => image_record(view).map_or(Rec::None, Rec::Texture),
        Some((format, address, size, stride)) => match mem.translate(address, size.max(1)) {
            None => Rec::Retry,
            Some(m) => {
                let mut r = [0u8; RECORD];
                r[0..4].copy_from_slice(&1u32.to_le_bytes());
                // the DXGI format (low byte), and V# word 3's format bits (12-18, 24) of the
                // element decoding, for a program that loads this view's V# as numbers
                let word3 = unified_word3(dxgi_typed(format));
                r[4..8].copy_from_slice(&(format & 0xff | word3).to_le_bytes());
                r[8..16].copy_from_slice(&m.address.to_le_bytes());
                let len = size.max(1);
                let size = u32::try_from(size).unwrap_or(u32::MAX);
                r[16..20].copy_from_slice(&size.to_le_bytes());
                r[20..24].copy_from_slice(&stride.to_le_bytes());
                r[24..28].copy_from_slice(&dxgi_typed(format).to_le_bytes());
                let mapping = match view {
                    View::Shader(_, Some(w)) => w[2],
                    View::Placed(false, _, w) => w[2],
                    _ => 0x1688,
                };
                // a mapping without the "explicit" tag (bits 12 and up = 1) is the identity
                let mapping = if mapping >> 12 != 1 { 0x1688 } else { mapping };
                r[28..32].copy_from_slice(&buffer_selectors(mapping).to_le_bytes());
                Rec::Buffer(r, (address, address.saturating_add(len)))
            }
        },
    }
}

/// Image binding provenance and numeric metadata in the record: kind 3 for an unordered view
/// (UAV, placed or not), kind 2 for a sampled one, then `texture_words` (which filters the
/// dimensions) for both.
fn image_record(view: &View) -> Option<[u8; RECORD]> {
    let kind = if matches!(view, View::Unordered(..) | View::Placed(true, ..)) {
        3
    } else {
        2
    };
    let (format, words) = texture_words(view)?;
    let mut r = [0u8; RECORD];
    for (k, w) in [kind, format].into_iter().chain(words).enumerate() {
        r[4 * k..4 * k + 4].copy_from_slice(&w.to_le_bytes());
    }
    // the numeric class of the view, which picks the sampled type programs read (and write)
    // it with (an image instruction carries no number format: the view does): a storage
    // view's from its DXGI format, a sampled one's from the format it is held in (a stencil
    // plane's unsigned)
    let class = if kind == 2 {
        sampled_class(view)?
    } else {
        match crate::shader::io::dxgi_class(view_format(view)?) {
            crate::shader::io::Class::Float => 0u32,
            crate::shader::io::Class::Uint => 1,
            crate::shader::io::Class::Sint => 2,
        }
    };
    r[STORAGE_CLASS_AT..STORAGE_CLASS_AT + 4].copy_from_slice(&class.to_le_bytes());
    Some(r)
}

/// Where an image record (kind 2 or 3) keeps the numeric class of its view: 0 float (also
/// UNORM, SNORM), 1 unsigned integer, 2 signed integer (`shader::spirv` `storage_class`).
pub const STORAGE_CLASS_AT: usize = 24;

/// The numeric class of a sampled view (`textures::sampled_class`).
fn sampled_class(view: &View) -> Option<u32> {
    Some(match view {
        View::Shader(res, desc) => {
            let rd = info_of_checked(*res as *mut _)?.0;
            super::textures::sampled_class(rd.format, rd.flags, desc.as_ref())
        }
        View::Placed(false, rd, vd) => {
            let rd = placed_desc(rd);
            let mut w = [0u32; 10];
            w.copy_from_slice(&vd[..10]);
            super::textures::sampled_class(rd.format, rd.flags, (w[1] != 0).then_some(&w))
        }
        _ => 0,
    })
}

/// The DXGI format of a texture view: its own, or its resource's when the view gives none.
fn view_format(view: &View) -> Option<u32> {
    let (rd, format) = match view {
        View::Shader(res, desc) | View::Unordered(res, _, desc) => {
            (info_of_checked(*res as *mut _)?.0, desc.map_or(0, |w| w[0]))
        }
        View::Placed(_, rd, vd) => (placed_desc(rd), if vd[1] != 0 { vd[0] } else { 0 }),
        _ => return None,
    };
    Some(if format != 0 { format } else { rd.format })
}

/// `(dxgi format, image descriptor words 1 to 4)` of a 1D, 2D, 3D or cube
/// texture view: word 1 bits 30-31 and word 2 bits 0-13 are the width - 1, word 2 bits 14-29 the
/// height - 1, word 3 bits 12-15 the base level, 16-19 the last one, 28-31 the type (8 1D, 9 2D,
/// 10 3D, 11 cube, 12 1D array, 13 2D array). Console dimension widths are layout facts reported by an
/// independent implementation [unverified], matching the corpus's 16-bit extracts;
/// another one has the narrower generic GFX10 dimension fields. Other bits
/// (native address, format, swizzle, tiling) are opaque and numeric reads are refused.
fn texture_words(view: &View) -> Option<(u32, [u32; 4])> {
    let (rd, desc, unordered) = match view {
        View::Shader(res, desc) => (info_of_checked(*res as *mut _)?.0, *desc, false),
        View::Unordered(res, _, desc) => (info_of_checked(*res as *mut _)?.0, *desc, true),
        View::Placed(unordered, rd, vd) => {
            let mut w = [0u32; 10];
            w.copy_from_slice(&vd[..10]);
            (placed_desc(rd), (w[1] != 0).then_some(w), *unordered)
        }
        _ => return None,
    };
    if !matches!(rd.dimension, TEXTURE1D | TEXTURE2D | TEXTURE3D) {
        return None;
    }
    let mips = mip_count(&rd).max(1);
    let (format, ty, base, levels) = match desc {
        None => {
            let ty = match (rd.dimension, rd.depth_or_array_size) {
                (TEXTURE3D, _) => 10,
                (TEXTURE1D, 0 | 1) => 8,
                (TEXTURE1D, _) => 12,
                (_, 0 | 1) => 9,
                _ => 13,
            };
            (rd.format, ty, 0, if unordered { 1 } else { mips })
        }
        // `{format, view dimension, mapping, padding, most detailed mip, mip levels, ...}`
        Some(w) => {
            let ty = match w[1] {
                2 => 8,
                3 => 12,
                4 => 9,
                5 => 13,
                7 if !unordered => 15,
                8 => 10,
                9 | 10 if !unordered => 11,
                _ => return None,
            };
            if unordered {
                // UAV: format, dimension, mip slice, then any array/depth range.
                (w[0], ty, w[2].min(mips - 1), 1)
            } else if w[1] == 7 {
                // TEXTURE2DMSARRAY has no mip range. LAST_LEVEL holds log2(samples).
                (w[0], ty, 0, rd.sample_count.max(1).ilog2() + 1)
            } else {
                let (base, levels) = super::textures::srv_mips(&w);
                (w[0], ty, base.min(mips - 1), levels)
            }
        }
    };
    let last = if ty == 15 {
        levels - 1
    } else {
        base.saturating_add(levels.max(1) - 1).min(mips - 1)
    };
    // Word 4: DEPTH (bits 12:0) is the last array slice of an array or cube view, depth - 1 at
    // the base mip of a volume, else 0; BASE_ARRAY (bits 31:16) the first slice. The slice
    // range is clamped to the resource as `textures.rs` clamps the Vulkan view.
    let all_layers = if rd.dimension == TEXTURE3D {
        1
    } else {
        u32::from(rd.depth_or_array_size).max(1)
    };
    let (first, count) = match desc {
        None if matches!(ty, 12 | 13) => (0, all_layers),
        Some(w) => match (w[1], unordered) {
            (3 | 5, false) => (w[6], w[7]),
            (7, false) => (w[4], w[5]),
            (3 | 5, true) => (w[3], w[4]),
            (10, false) => (w[6], w[7].saturating_mul(6)),
            (9, false) => (0, 6),
            _ => (0, 1),
        },
        None => (0, 1),
    };
    let first = first.min(all_layers - 1);
    let count = count.min(all_layers - first).max(1);
    let (depth, base_array) = match ty {
        // A sampled volume keeps the depth of mip 0 like WIDTH and HEIGHT (BASE_LEVEL carries the
        // mip); a storage view is one mip, so its depth is the depth at that mip
        10 if unordered => (
            (u32::from(rd.depth_or_array_size) >> base.min(31)).max(1) - 1,
            0,
        ),
        10 => (u32::from(rd.depth_or_array_size).max(1) - 1, 0),
        11..=13 | 15 => (first + count - 1, first),
        _ => (0, 0),
    };
    let width = (rd.width.max(1) - 1) as u32;
    let height = rd.height.max(1) - 1;
    Some((
        format,
        [
            (width & 3) << 30,
            (width >> 2 & 0x3fff) | (height & 0xffff) << 14,
            (base & 0xf) << 12 | (last & 0xf) << 16 | ty << 28,
            depth & 0x1fff | (base_array & 0xffff) << 16,
        ],
    ))
}

const TEXTURE1D: u32 = 2;
const TEXTURE2D: u32 = 3;
const TEXTURE3D: u32 = 4;

/// `(element size in bytes, stride the record carries)` of a buffer view: raw views count
/// dwords, structured ones their stride, typed ones their format's size.
fn element(format: u32, stride: u32, raw: bool) -> (u64, u32) {
    if raw {
        return (4, 0);
    }
    let stride = match stride {
        0 => typed_bytes(dxgi_typed(format)),
        s => s,
    };
    (u64::from(stride.max(1)), stride)
}

/// `(dxgi format, title address, size in bytes, stride)` of a view of a buffer.
pub(super) fn buffer_view(view: &View) -> Option<(u32, u64, u64, u32)> {
    Some(match view {
        // a constant buffer is read by vec4 index (`idxen`): the console runtime gives its V# a
        // stride of 16
        View::Constant(address, size) => (0, *address, u64::from(*size), 16),
        View::Shader(res, desc) => {
            // the registry keeps resource pointers the title created views of, released or not
            let (rd, base) = info_of_checked(*res as *mut _)?;
            if rd.dimension != 1 {
                return None;
            }
            match desc {
                // `{format, dimension (1: buffer), mapping, padding, first element (u64), count,
                // stride, flags (1: raw)}`: the union starts 8-aligned, at word 4
                Some(w) if w[1] == 1 => {
                    let (first, count, stride, raw) = srv_buffer_words(w);
                    let (elem, stride) = element(w[0], stride, raw);
                    (w[0], base + first * elem, u64::from(count) * elem, stride)
                }
                Some(_) => return None,
                None => (0, base, rd.width, 0),
            }
        }
        View::Unordered(res, _, desc) => {
            let (rd, base) = info_of_checked(*res as *mut _)?;
            if rd.dimension != 1 {
                return None;
            }
            match desc {
                // `{format, dimension, first element (u64), count, stride, counter offset, flags}`
                Some(w) if w[1] == 1 => {
                    let (first, count, stride, raw) = (
                        u64::from(w[2]) | u64::from(w[3]) << 32,
                        w[4],
                        w[5],
                        w[8] & 1 != 0,
                    );
                    let (elem, stride) = element(w[0], stride, raw);
                    (w[0], base + first * elem, u64::from(count) * elem, stride)
                }
                Some(_) => return None,
                None => (0, base, rd.width, 0),
            }
        }
        // A buffer SRV of memory without a resource object (device slot 70): the resource
        // description's width is its size, the view description's words 10 and 11 its address
        // (as `textures::classify` reads them for images).
        View::Placed(false, rd, vd) if rd[0] == BUFFER_DIMENSION => {
            let address = u64::from(vd[10]) | u64::from(vd[11]) << 32;
            if address == 0 {
                return None;
            }
            let width = u64::from(rd[4]) | u64::from(rd[5]) << 32;
            let mut w = [0u32; 10];
            w.copy_from_slice(&vd[..10]);
            let (first, _, stride, raw) = srv_buffer_words(&w);
            let (elem, stride) = element(vd[0], stride, raw);
            let skip = first.saturating_mul(elem).min(width);
            (vd[0], address + skip, width - skip, stride)
        }
        // A buffer UAV of memory without a resource object (device slot 71): the view words
        // follow the unordered description (first element 2-3, count 4, stride 5, flags 8),
        // the address in words 10 and 11. Without a record, the console programs' stores
        // through it were dropped and their loads read 0 (the culling's dispatch arguments).
        View::Placed(true, rd, vd) if rd[0] == BUFFER_DIMENSION => {
            let address = u64::from(vd[10]) | u64::from(vd[11]) << 32;
            if address == 0 {
                return None;
            }
            let width = u64::from(rd[4]) | u64::from(rd[5]) << 32;
            let (first, count, stride, raw) = (
                u64::from(vd[2]) | u64::from(vd[3]) << 32,
                u64::from(vd[4]),
                vd[5],
                vd[8] & 1 != 0,
            );
            let (elem, stride) = element(vd[0], stride, raw);
            let skip = first.saturating_mul(elem).min(width);
            let size = match count.saturating_mul(elem) {
                0 => width - skip,
                n => n.min(width - skip),
            };
            (vd[0], address + skip, size, stride)
        }
        _ => return None,
    })
}

/// `(first element, count, stride, raw)` of a buffer SRV description. Its union is 8-aligned
/// (the first element is a u64), so the buffer fields start at word 4, after a padding word:
/// the title's views have the count in word 6 and the stride in word 7 (count × stride, or
/// count × 4 for raw views, is the resource's width).
fn srv_buffer_words(w: &[u32; 10]) -> (u64, u32, u32, bool) {
    (
        u64::from(w[4]) | u64::from(w[5]) << 32,
        w[6],
        w[7],
        w[8] & 1 != 0,
    )
}

/// `D3D12_RESOURCE_DIMENSION_BUFFER`.
const BUFFER_DIMENSION: u32 = 1;

/// The view records in a buffer, indexed like the descriptor registry.
pub struct ViewTable<'g> {
    gpu: &'g Gpu,
    buf: HostBuf<'g>,
    /// Records the buffer holds room for.
    capacity: usize,
    /// Its cursor in the registry's change log.
    changes: crate::d3d12::descriptor::Consumer,
    /// Indices of buffer views whose memory did not translate: tried again.
    retry: Vec<usize>,
    /// Per index, the title address span its record points into (empty when it has none).
    spans: Vec<(u64, u64)>,
    /// The device address of the feedback buffer, kept in bytes 24..32 of record 0 (kind 0,
    /// whose words 6 and 7 no reader looks at): 0 when there is none.
    feedback: u64,
}

impl<'g> ViewTable<'g> {
    pub fn new(gpu: &'g Gpu) -> Result<ViewTable<'g>> {
        let capacity = 1024;
        Ok(ViewTable {
            gpu,
            buf: HostBuf::new(gpu, capacity * RECORD)?,
            capacity,
            changes: crate::d3d12::descriptor::Consumer::new(),
            retry: Vec::new(),
            spans: vec![(0, 0); capacity],
            feedback: 0,
        })
    }

    /// Publishes the feedback buffer to the shaders (`feedback.rs`), 0 to withdraw it.
    pub fn set_feedback(&mut self, address: u64) {
        self.feedback = address;
        self.buf.write(FEEDBACK_AT, &address.to_le_bytes());
    }

    /// The title memory the buffer records point into, as `(address, length)`: what a shader
    /// can reach through a record without the memory being translated again.
    pub fn buffer_spans(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        let spans = self.spans.iter().filter(|s| s.0 < s.1);
        spans.map(|&(a, b)| (a, b - a))
    }

    /// The device address of record 0.
    pub fn address(&self) -> vk::DeviceAddress {
        self.buf.address
    }

    /// The records pointing into a dropped import (title ranges `(start, end)`) are written
    /// again at the next `update`: their addresses changed.
    pub fn invalidate(&mut self, dropped: &[(usize, usize)]) {
        if dropped.is_empty() {
            return;
        }
        let mut sorted: Vec<(u64, u64)> =
            dropped.iter().map(|&(a, b)| (a as u64, b as u64)).collect();
        sorted.sort_unstable();
        for index in 0..self.spans.len() {
            let (a, b) = self.spans[index];
            if a >= b {
                continue;
            }
            // the ranges starting before `b`; one of them reaching past `a` overlaps
            let n = sorted.partition_point(|&(s, _)| s < b);
            if sorted[..n].iter().any(|&(_, e)| e > a) {
                self.retry.push(index);
                super::profile::count(super::profile::Count::Rewritten, 1);
            }
        }
    }

    /// The buffer records `(index, device address, bytes, title address)` whose memory no range
    /// of `ranges` (device `(start, end)`, sorted) holds: with all a submission may use, those
    /// that name freed memory.
    pub fn stale(&self, ranges: &[(u64, u64)]) -> Vec<(usize, u64, u64, u64)> {
        let mut out = Vec::new();
        for (index, &(a, b)) in self.spans.iter().enumerate().filter(|(_, s)| s.0 < s.1) {
            let r = self.buf.read(index * RECORD + 8, 8);
            let at = u64::from_le_bytes(r[..8].try_into().expect("8 bytes"));
            // pool spans overlap on the device, so any range before `at` may hold it
            let n = ranges.partition_point(|&(s, _)| s <= at);
            if !ranges[..n].iter().rev().any(|&(_, e)| at + (b - a) <= e) {
                out.push((index, at, b - a, a));
            }
        }
        out
    }

    /// Per title range `(start, end)` (in address order, not overlapping), whether a record
    /// points into it.
    pub fn points_into(&self, ranges: &[(usize, usize)]) -> Vec<bool> {
        spans_point_into(&self.spans, ranges)
    }

    fn grow(&mut self, need: usize) -> Result<()> {
        if need <= self.capacity {
            return Ok(());
        }
        let mut capacity = self.capacity;
        while capacity < need {
            capacity *= 2;
        }
        let mut new = HostBuf::new(self.gpu, capacity * RECORD)?;
        let old = self.buf.read(0, self.capacity * RECORD);
        new.write(0, &old);
        new.write(FEEDBACK_AT, &self.feedback.to_le_bytes());
        self.buf = new;
        self.capacity = capacity;
        self.spans.resize(capacity, (0, 0));
        Ok(())
    }

    /// Stores the record of `index`; a record that went (None, memory lost) is zeroed: kind 0.
    fn put(&mut self, index: usize, rec: Rec) {
        self.put_record(index, rec);
        if index == 0 {
            self.buf.write(FEEDBACK_AT, &self.feedback.to_le_bytes());
        }
    }

    fn put_record(&mut self, index: usize, rec: Rec) {
        self.spans[index] = (0, 0);
        match rec {
            Rec::Buffer(r, span) => {
                self.buf.write(index * RECORD, &r);
                self.spans[index] = span;
            }
            Rec::Texture(r) => self.buf.write(index * RECORD, &r),
            Rec::Retry => {
                self.retry.push(index);
                self.buf.write(index * RECORD, &[0u8; RECORD]);
            }
            Rec::None => self.buf.write(index * RECORD, &[0u8; RECORD]),
        }
    }

    /// Writes the records of the registry indices that changed since the last call (a new or
    /// reused index gets its view's record, a freed one a zeroed record), and retries the ones
    /// whose memory did not translate. The queue is idle.
    pub fn update(&mut self, mem: &mut GpuMemory<'_>) {
        let changed = self.changes.changes();
        let need = changed
            .last()
            .map(|c| c.0 as usize)
            .into_iter()
            .chain(self.retry.iter().copied())
            .max()
            .map_or(0, |i| i + 1);
        if self.grow(need).is_err() {
            log_once("view table: cannot grow the buffer".into());
            // looked at again (as they are then) by the next call
            self.retry.extend(changed.iter().map(|c| c.0 as usize));
            return;
        }
        // views tried before and not translated, then the new ones
        let mut again = std::mem::take(&mut self.retry);
        again.sort_unstable();
        again.dedup();
        let views: Vec<(usize, Option<View>)> = again
            .into_iter()
            .map(|index| (index, crate::d3d12::descriptor::view_at(index)))
            .chain(changed.into_iter().map(|(index, v)| (index as usize, v)))
            .collect();
        // their memory imported first, in as few imports as it allows
        let accesses: Vec<(u64, u64)> = views
            .iter()
            .filter_map(|(_, v)| buffer_view(v.as_ref()?))
            .map(|(_, address, size, _)| (address, size.max(1)))
            .collect();
        mem.prepare(&accesses);
        for (index, v) in views {
            let rec = v.as_ref().map_or(Rec::None, |v| record_of(v, mem));
            self.put(index, rec);
        }
    }
}

/// Per range of `ranges` (in address order, not overlapping), whether a span of `spans`
/// (`a >= b`: none) overlaps it.
fn spans_point_into(spans: &[(u64, u64)], ranges: &[(usize, usize)]) -> Vec<bool> {
    let mut hit = vec![false; ranges.len()];
    // the extent of all the ranges: most records point elsewhere, which one comparison
    // pair tells before the search
    let (Some(&(first, _)), Some(&(_, last))) = (ranges.first(), ranges.last()) else {
        return hit;
    };
    let (lo, hi) = (first as u64, last as u64);
    for &(a, b) in spans {
        if a >= b || b <= lo || a >= hi {
            continue;
        }
        // the ranges starting before `b`; those ending past `a` overlap (ends are in
        // order too, the ranges not overlapping)
        let n = ranges.partition_point(|&(s, _)| (s as u64) < b);
        for (h, _) in hit[..n]
            .iter_mut()
            .zip(&ranges[..n])
            .rev()
            .take_while(|(_, &(_, e))| e as u64 > a)
        {
            *h = true;
        }
    }
    hit
}

#[cfg(test)]
mod tests {
    #[test]
    fn spans_pointing_into_ranges() {
        let ranges = [(100, 200), (300, 400), (500, 600)];
        let spans = [(0, 0), (150, 160), (50, 90), (390, 520), (700, 800)];
        assert_eq!(spans_point_into(&spans, &ranges), [true, true, true]);
        assert_eq!(spans_point_into(&spans[..3], &ranges), [true, false, false]);
        assert_eq!(
            spans_point_into(&[(200, 300), (0, 100)], &ranges),
            [false; 3]
        );
        assert_eq!(spans_point_into(&spans, &[]), Vec::<bool>::new());
    }

    use super::super::draw::tests::title_memory;
    use super::super::replay::tests::{buffer, resource_at, texture};
    use super::super::tests::gpu_or_skip;
    use super::*;
    use crate::d3d12::descriptor::{create_constant_buffer_view, create_shader_resource_view};

    /// The registry index a view slot holds (its second word).
    fn index_of(slot: &[u8; 64]) -> usize {
        u32::from_le_bytes(slot[4..8].try_into().unwrap()) as usize
    }

    fn u32_at(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }

    fn u64_at(b: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
    }

    #[test]
    fn a_placed_buffer_view_is_a_buffer_record() {
        // From the title's trace: a raw view of 32 dwords (128 bytes) at 0x10b7de20.
        let rd = [1, 0, 0, 0, 128, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
        let vd = [
            39,
            1,
            0x1688,
            0,
            0,
            0,
            32,
            0,
            1,
            21974,
            0x10b7_de20,
            0,
            22,
            0,
            0,
            0,
        ];
        assert_eq!(
            buffer_view(&View::Placed(false, rd, vd)),
            Some((39, 0x10b7_de20, 128, 0))
        );
        // first element 8 (word 4) of 4 bytes
        let mut skip = vd;
        skip[4] = 8;
        assert_eq!(
            buffer_view(&View::Placed(false, rd, skip)),
            Some((39, 0x10b7_de40, 96, 0))
        );
        // a structured view: 6 elements (word 6) of 32 bytes (word 7)
        let small = [1, 0, 0, 0, 192, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
        let mut structured = [0u32; 16];
        (structured[1], structured[2], structured[6], structured[7]) = (1, 0x1688, 6, 32);
        (structured[10], structured[11]) = (0xd71d_5ec0, 9);
        assert_eq!(
            buffer_view(&View::Placed(false, small, structured)),
            Some((0, 0x9_d71d_5ec0, 192, 32))
        );
        // a texture and an address of 0 are not buffer records
        let mut tex = rd;
        tex[0] = 3;
        assert_eq!(buffer_view(&View::Placed(false, tex, vd)), None);
        let mut none = vd;
        (none[10], none[11]) = (0, 0);
        assert_eq!(buffer_view(&View::Placed(false, rd, none)), None);
    }

    #[test]
    fn srv_buffer_fields_start_after_a_padding_word() {
        // The title's descriptions, with the width of their buffer: structured 4092 × 48,
        // raw 5261440 dwords, typed R16G16B16A16_FLOAT 496 × 8.
        for (w, width) in [
            ([0, 1, 0x1688, 0, 0, 0, 4092, 48, 0, 0], 196_416),
            ([39, 1, 0x1688, 0, 0, 0, 5_261_440, 0, 1, 0], 21_045_760),
            ([10, 1, 0x1688, 0, 0, 0, 496, 0, 0, 0], 3968),
        ] {
            let (first, count, stride, raw) = srv_buffer_words(&w);
            let (elem, _) = element(w[0], stride, raw);
            assert_eq!((first, u64::from(count) * elem), (0, width), "{w:?}");
        }
        let (first, ..) = srv_buffer_words(&[0, 1, 0x1688, 0, 5, 1, 0, 0, 0, 0]);
        assert_eq!(first, 5 | 1 << 32);
    }

    #[test]
    fn a_placed_unordered_buffer_view_is_a_buffer_record() {
        // From the title's trace: the culling's dispatch arguments, one 32-byte element at
        // 0x134fdc80, and its list of 679 R32_UINT at 0x134fdd00.
        let args_rd = [1, 0, 0, 0, 32, 0, 1, 0x10001, 0, 1, 0, 1, 0x20004, 0];
        let mut args = [0u32; 16];
        (args[1], args[4], args[5], args[10]) = (1, 1, 32, 0x134f_dc80);
        assert_eq!(
            buffer_view(&View::Placed(true, args_rd, args)),
            Some((0, 0x134f_dc80, 32, 32))
        );
        let list_rd = [1, 0, 0, 0, 2716, 0, 1, 0x10001, 0, 1, 0, 1, 0x20004, 0];
        let mut list = [0u32; 16];
        (list[0], list[1], list[4], list[10], list[15]) = (42, 1, 679, 0x134f_dd00, 9);
        assert_eq!(
            buffer_view(&View::Placed(true, list_rd, list)),
            Some((42, 0x134f_dd00, 2716, 4))
        );
        // first element 600 of the list: 79 left; a count past the resource is cut at its end
        let mut tail = list;
        (tail[2], tail[4]) = (600, 1000);
        assert_eq!(
            buffer_view(&View::Placed(true, list_rd, tail)),
            Some((42, 0x134f_dd00 + 2400, 316, 4))
        );
        // a raw view counts 4-byte words
        let mut raw = list;
        (raw[0], raw[4], raw[8]) = (1, 10, 1);
        assert_eq!(
            buffer_view(&View::Placed(true, list_rd, raw)),
            Some((1, 0x134f_dd00, 40, 0))
        );
        let mut none = args;
        none[10] = 0;
        assert_eq!(buffer_view(&View::Placed(true, args_rd, none)), None);
    }

    #[test]
    fn a_texture_view_gives_the_size_words_of_its_image_descriptor() {
        // a 1920x1080 2D texture of 11 mips, viewed from mip 2 on
        let res = texture_with(1920, 1080, 11);
        let view = View::Shader(res, Some([28, 4, 0x1688, 0, 2, u32::MAX, 0, 0, 0, 0]));
        let (format, w) = texture_words(&view).unwrap();
        assert_eq!(format, 28);
        let width = (w[0] >> 30 | (w[1] & 0x3fff) << 2) + 1;
        let height = (w[1] >> 14 & 0xffff) + 1;
        assert_eq!((width, height), (1920, 1080));
        assert_eq!((w[2] >> 12 & 0xf, w[2] >> 16 & 0xf, w[2] >> 28), (2, 10, 9));
        // a buffer is not a texture
        assert_eq!(texture_words(&View::Constant(0x1000, 16)), None);
    }

    #[test]
    fn srv_texture_mips_start_after_a_padding_word() {
        // The title's views of a 640x360 R16_FLOAT chain of 5 mips: one per mip 1 to 4
        // (`{0, mip, 1}` in words 3-5) and the whole chain (`{0, 0, 5}`).
        let res = texture_with(640, 360, 5);
        let levels = |w: [u32; 10]| {
            let (_, words) = texture_words(&View::Shader(res, Some(w))).unwrap();
            (words[2] >> 12 & 0xf, words[2] >> 16 & 0xf)
        };
        for mip in 1..5 {
            assert_eq!(levels([26, 4, 0x1688, 0, mip, 1, 0, 0, 0, 0]), (mip, mip));
        }
        assert_eq!(levels([26, 4, 0x1688, 0, 0, 5, 0, 0, 0, 0]), (0, 4));
        assert_eq!(
            super::super::textures::srv_mips(&[26, 4, 0x1688, 0, 3, 1, 0, 0, 0, 0]),
            (3, 1)
        );
    }

    #[test]
    fn console_texture_dimensions_keep_all_sixteen_bits() {
        // Metadata encoding only: this does not create an image beyond device limits.
        for (width, height) in [(1, 1), (16384, 16384), (65536, 65536)] {
            let res = texture_with(width, height, 1);
            let (_, w) = texture_words(&View::Shader(res, None)).unwrap();
            assert_eq!(u64::from(((w[1] & 0x3fff) << 2 | w[0] >> 30) + 1), width);
            assert_eq!(((w[1] >> 14) & 0xffff) + 1, height);
            if width == 65536 {
                assert_eq!(w[1], 0x3fff_ffff);
            }
        }
    }

    #[test]
    fn one_dimensional_texture_views_have_numeric_size_records() {
        let rd = crate::d3d12::resource::ResourceDesc {
            dimension: TEXTURE1D,
            alignment: 0,
            width: 513,
            height: 1,
            depth_or_array_size: 4,
            mip_levels: 10,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        let res = resource_at(0x1000, rd);
        for (desc, kind) in [
            (None, 12),
            (Some([28, 2, 0x1688, 0, 2, 3, 0, 0, 0, 0]), 8),
            (Some([28, 3, 0x1688, 0, 2, 3, 1, 2, 0, 0]), 12),
        ] {
            let (_, w) = texture_words(&View::Shader(res, desc)).unwrap();
            assert_eq!(((w[1] & 0x3fff) << 2 | w[0] >> 30) + 1, 513);
            assert_eq!(w[1] >> 14 & 0xffff, 0);
            assert_eq!(w[2] >> 28, kind);
            if desc.is_some() {
                assert_eq!(w[2] & 0xff000, 0x42000);
            }
        }
    }

    #[test]
    fn unordered_texture_size_records_keep_the_selected_mip() {
        let res = texture_with(1024, 256, 11);
        for (desc, levels) in [(None, 0), (Some([28, 4, 3, 0, 0, 0, 0, 0, 0, 0]), 0x33000)] {
            let (_, w) = texture_words(&View::Unordered(res, 0, desc)).unwrap();
            assert_eq!(w[0], 3 << 30);
            assert_eq!(w[1], 255 | 255 << 14);
            assert_eq!(w[2], 9 << 28 | levels);
        }
        // Placed views use the same plain UAV description and do not need a resource object.
        let mut rd = [0; 14];
        rd[0] = TEXTURE2D;
        rd[4] = 1024;
        rd[6] = 256;
        rd[7] = 1 | 11 << 16;
        rd[8] = 28;
        rd[9] = 1;
        let mut vd = [0; 16];
        vd[..3].copy_from_slice(&[28, 4, 3]);
        let (_, words) = texture_words(&View::Placed(true, rd, vd)).unwrap();
        assert_eq!(words[2], 9 << 28 | 0x33000);
        // a placed UAV is a storage record (kind 3), not a sampled one
        let placed = image_record(&View::Placed(true, rd, vd)).unwrap();
        assert_eq!(u32_at(&placed, 0), 3);
        assert_eq!(u32_at(&placed, 8), words[0]);
    }

    #[test]
    fn a_one_dimensional_unordered_view_keeps_its_numeric_words() {
        let rd = crate::d3d12::resource::ResourceDesc {
            dimension: TEXTURE1D,
            alignment: 0,
            width: 513,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        let res = resource_at(0x1000, rd);
        let (_, words) = texture_words(&View::Unordered(res, 0, None)).unwrap();
        let rec = image_record(&View::Unordered(res, 0, None)).unwrap();
        assert_eq!(u32_at(&rec, 0), 3);
        assert_eq!(u32_at(&rec, 8), words[0]);
        assert_eq!(u32_at(&rec, 12), words[1]);
        assert_eq!(u32_at(&rec, 16), words[2]);
        assert_ne!(&rec[8..20], &[0; 12]);
    }

    #[test]
    fn image_records_distinguish_sampled_storage_and_non_image_views() {
        let res = texture_with(8, 4, 1);
        let sampled = image_record(&View::Shader(res, None)).unwrap();
        let storage = image_record(&View::Unordered(res, 0, None)).unwrap();
        assert_eq!(sampled.len(), 32);
        assert_eq!(storage.len(), sampled.len());
        assert_eq!((u32_at(&sampled, 0), u32_at(&sampled, 4)), (2, 28));
        assert_eq!((u32_at(&storage, 0), u32_at(&storage, 4)), (3, 28));
        // A storage record carries the same numeric metadata as `texture_words`.
        assert_eq!(&storage[8..16], &sampled[8..16]);
        assert_ne!(&storage[8..16], &[0; 8]);
        let mut desc = [0; 10];
        desc[0] = 41;
        desc[1] = 4;
        let storage = image_record(&View::Unordered(res, 0, Some(desc))).unwrap();
        assert_eq!(u32_at(&storage, 4), 41);
        for view in [
            View::Constant(0x1000, 16),
            View::Sampler([0; 13]),
            View::ConsoleSampler([0; 27]),
            View::Unordered(0, 0, None),
        ] {
            assert_eq!(image_record(&view), None);
        }
    }

    #[test]
    fn storage_records_carry_the_numeric_class_of_their_view() {
        // R8G8B8A8_UNORM (28): a float view unless the view names an integer format
        let res = texture_with(8, 4, 1);
        let class = |desc: Option<[u32; 10]>| {
            u32_at(
                &image_record(&View::Unordered(res, 0, desc)).unwrap(),
                STORAGE_CLASS_AT,
            )
        };
        let uav = |format: u32| Some([format, 4, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(class(None), 0);
        assert_eq!(class(uav(0)), 0); // format 0: the resource's
        assert_eq!(class(uav(30)), 1); // R8G8B8A8_UINT
        assert_eq!(class(uav(62)), 1); // R8_UINT
        assert_eq!(class(uav(64)), 2); // R8_SINT
        assert_eq!(class(uav(41)), 0); // R32_FLOAT
                                       // a sampled record carries the class its image is held in
        let sampled = |desc| {
            u32_at(
                &image_record(&View::Shader(res, desc)).unwrap(),
                STORAGE_CLASS_AT,
            )
        };
        assert_eq!(sampled(None), 0);
        assert_eq!(sampled(uav(30)), 0); // an integer view of an UNORM image
    }

    fn layered(dimension: u32, depth_or_array_size: u16, mips: u16) -> usize {
        resource_at(
            0x1000,
            crate::d3d12::resource::ResourceDesc {
                dimension,
                alignment: 0,
                width: 256,
                height: 256,
                depth_or_array_size,
                mip_levels: mips,
                format: 28,
                sample_count: 1,
                sample_quality: 0,
                layout: 0,
                flags: 0,
            },
        )
    }

    #[test]
    fn word_four_of_a_view_is_its_depth_and_array_base() {
        let word4 = |view: View| texture_words(&view).unwrap().1[3];
        let d = |first: u32, last: u32| last & 0x1fff | first << 16;
        let arr = layered(TEXTURE2D, 10, 4);
        // the whole resource: an array of 10, a plain texture, a volume of 16 slices
        assert_eq!(word4(View::Shader(arr, None)), d(0, 9));
        assert_eq!(word4(View::Shader(layered(TEXTURE2D, 1, 4), None)), 0);
        assert_eq!(word4(View::Shader(layered(TEXTURE3D, 16, 5), None)), 15);
        // 2D array views: slices 3..3+4, an unbounded size clamped to the resource
        let view =
            |dim: u32, first: u32, size: u32| Some([28, dim, 0x1688, 0, 0, 4, first, size, 0, 0]);
        assert_eq!(word4(View::Shader(arr, view(5, 3, 4))), d(3, 6));
        assert_eq!(word4(View::Shader(arr, view(5, 3, u32::MAX))), d(3, 9));
        assert_eq!(word4(View::Shader(arr, view(5, 40, 2))), d(9, 9));
        // a plain 2D view of an array is one slice: depth 0, base 0
        assert_eq!(word4(View::Shader(arr, view(4, 3, 4))), 0);
        // a cube is six faces, a cube array six per cube
        let cubes = layered(TEXTURE2D, 18, 4);
        assert_eq!(word4(View::Shader(cubes, view(9, 0, 0))), d(0, 5));
        assert_eq!(word4(View::Shader(cubes, view(10, 1, 2))), d(1, 12));
        // a sampled volume view of mip 2 keeps the depth of mip 0, less one
        let vol = layered(TEXTURE3D, 16, 5);
        assert_eq!(
            word4(View::Shader(
                vol,
                Some([28, 8, 0x1688, 0, 2, 3, 0, 0, 0, 0])
            )),
            15
        );
        // unordered views: the array range sits three words earlier in the description
        let uav = |dim: u32, mip: u32, first: u32, size: u32| {
            Some([28, dim, mip, first, size, 0, 0, 0, 0, 0])
        };
        assert_eq!(word4(View::Unordered(arr, 0, uav(5, 1, 2, 3))), d(2, 4));
        assert_eq!(word4(View::Unordered(vol, 0, uav(8, 1, 0, 0))), 7);
        assert_eq!(word4(View::Unordered(arr, 0, None)), d(0, 9));
        // the record carries it at byte 20, for kinds 2 and 3
        let rec = image_record(&View::Shader(arr, view(5, 3, 4))).unwrap();
        assert_eq!(u32_at(&rec, 20), d(3, 6));
        let rec = image_record(&View::Unordered(arr, 0, uav(5, 1, 2, 3))).unwrap();
        assert_eq!((u32_at(&rec, 0), u32_at(&rec, 20)), (3, d(2, 4)));
    }

    #[test]
    fn multisampled_array_srv_words_keep_the_selected_slices() {
        // Numeric descriptor metadata only: MSAA images are not created by this backend.
        let rd = crate::d3d12::resource::ResourceDesc {
            dimension: TEXTURE2D,
            alignment: 0,
            width: 256,
            height: 128,
            depth_or_array_size: 10,
            mip_levels: 1,
            format: 28,
            sample_count: 4,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        let res = resource_at(0x1000, rd);
        for (first, count, base, last) in [
            (3, 4, 3, 6),
            (3, u32::MAX, 3, 9),
            (40, 2, 9, 9),
            (2, 0, 2, 2),
            (0, 1, 0, 0),
        ] {
            // MSAA array range is in words 4-5, unlike the ordinary array's words 5-6.
            // Poison words 3 and 6 so neither can silently substitute for a range or mip.
            let desc = [28, 7, 0x1688, 99, first, count, 88, 0, 0, 0];
            let view = View::Shader(res, Some(desc));
            let (format, words) = texture_words(&view).unwrap();
            assert_eq!(format, 28);
            assert_eq!(words[2], 15 << 28 | 2 << 16);
            assert_eq!(words[3], last | base << 16);
            let record = image_record(&view).unwrap();
            assert_eq!(u32_at(&record, 20), last | base << 16);

            // Placed SRVs take the same reader and description layout.
            let mut placed_rd = [0; 14];
            placed_rd[0] = TEXTURE2D;
            placed_rd[4] = 256;
            placed_rd[6] = 128;
            placed_rd[7] = 10 | 1 << 16;
            placed_rd[8] = 28;
            placed_rd[9] = 4;
            let mut placed_desc = [0; 16];
            placed_desc[..10].copy_from_slice(&desc);
            assert_eq!(
                texture_words(&View::Placed(false, placed_rd, placed_desc)),
                Some((format, words))
            );
            // Dimension 7 is not a UAV dimension.
            assert_eq!(texture_words(&View::Unordered(res, 0, Some(desc))), None);
        }
    }

    fn texture_with(width: u64, height: u32, mips: u16) -> usize {
        resource_at(
            0x1000,
            crate::d3d12::resource::ResourceDesc {
                dimension: TEXTURE2D,
                alignment: 0,
                width,
                height,
                depth_or_array_size: 1,
                mip_levels: mips,
                format: 28,
                sample_count: 1,
                sample_quality: 0,
                layout: 0,
                flags: 0,
            },
        )
    }

    #[test]
    fn typed_buffer_views_count_elements_of_their_format() {
        assert_eq!(element(57, 0, false), (2, 2)); // r16 uint
        assert_eq!(element(42, 0, false), (4, 4)); // r32 uint
        assert_eq!(element(0, 48, false), (48, 48)); // structured
        assert_eq!(element(39, 0, true), (4, 0)); // raw
        assert_eq!(element(26, 0, false), (1, 0)); // no decoding
    }

    #[test]
    fn a_constant_buffer_view_is_indexed_by_vec4() {
        assert_eq!(
            buffer_view(&View::Constant(0x1000, 1536)),
            Some((0, 0x1000, 1536, 16))
        );
    }

    #[test]
    fn buffer_views_get_records_with_translated_addresses() {
        let Some(g) = gpu_or_skip() else { return };
        let mut mem = GpuMemory::new(&g);
        let mut table = ViewTable::new(&g).unwrap();
        let base = title_memory(&[0u8; 4096]);
        // SAFETY: committed title memory of 4096 bytes.
        let res = buffer(unsafe { std::slice::from_raw_parts_mut(base as *mut u8, 4096) });
        let (srv, cbv, lost, tex) = (
            Box::leak(Box::new([0u8; 64])),
            Box::leak(Box::new([0u8; 64])),
            Box::leak(Box::new([0u8; 64])),
            Box::leak(Box::new([0u8; 64])),
        );
        let outside = [0u8; 64];
        // SAFETY: valid descriptions and 64-byte slots.
        unsafe {
            // structured: first element 2, 8 elements of 16 bytes
            let desc = [0u32, 1, 0x1688, 0, 2, 0, 8, 16, 0, 0];
            create_shader_resource_view(
                std::ptr::null_mut(),
                res as *mut _,
                desc.as_ptr().cast(),
                srv.as_mut_ptr() as u64,
            );
            let words = |a: u64, size: u32| [a as u32, (a >> 32) as u32, size, 0];
            create_constant_buffer_view(
                std::ptr::null_mut(),
                words(base + 256, 64).as_ptr().cast(),
                cbv.as_mut_ptr() as u64,
            );
            create_constant_buffer_view(
                std::ptr::null_mut(),
                words(outside.as_ptr() as u64, 64).as_ptr().cast(),
                lost.as_mut_ptr() as u64,
            );
            let t = texture(4, 4, 28, 0);
            create_shader_resource_view(
                std::ptr::null_mut(),
                t as *mut _,
                std::ptr::null(),
                tex.as_mut_ptr() as u64,
            );
        }
        table.update(&mut mem);
        let first = mem.translate(base, 1).unwrap().address;
        let r = table.buf.read(index_of(srv) * RECORD, RECORD);
        assert_eq!(u32_at(&r, 0), 1, "a buffer view is kind 1");
        assert_eq!(u64_at(&r, 8), first + 32);
        assert_eq!(u32_at(&r, 28), 0xfac);
        assert_eq!((u32_at(&r, 16), u32_at(&r, 20)), (128, 16));
        let r = table.buf.read(index_of(cbv) * RECORD, RECORD);
        assert_eq!(
            (u32_at(&r, 0), u64_at(&r, 8), u32_at(&r, 16)),
            (1, first + 256, 64)
        );
        // read by vec4 index (`idxen`): the record's stride is 16
        assert_eq!(u32_at(&r, 20), 16);
        // a texture: its size words (4x4, one mip, 2D)
        let r = table.buf.read(index_of(tex) * RECORD, RECORD);
        assert_eq!((u32_at(&r, 0), u32_at(&r, 4)), (2, 28));
        assert_eq!(
            [u32_at(&r, 8), u32_at(&r, 12), u32_at(&r, 16)],
            [3 << 30, 3 << 14, 9 << 28]
        );
        // memory that is not GPU memory stays kind 0 and is retried
        let r = table.buf.read(index_of(lost) * RECORD, RECORD);
        assert_eq!(u32_at(&r, 0), 0);
        // (the registry is global: other tests' views may be in the list too)
        assert!(table.retry.contains(&index_of(lost)));
        assert!(!table.retry.contains(&index_of(tex)));
        // a dropped import rewrites the records into it (the addresses may have changed)
        mem.forget(&[(base as usize, 1)]);
        assert!(!mem.dropped().is_empty());
        table.invalidate(mem.dropped());
        assert!(table.retry.contains(&index_of(srv)));
        assert!(table.retry.contains(&index_of(cbv)));
        assert!(!table.retry.contains(&index_of(tex)));
        table.update(&mut mem);
        assert!(table.retry.contains(&index_of(lost)));
        let r = table.buf.read(index_of(srv) * RECORD, RECORD);
        let again = mem.translate(base, 1).unwrap().address;
        assert_eq!(u64_at(&r, 8), again + 32);
    }

    #[test]
    fn only_records_into_a_dropped_import_are_rewritten() {
        let Some(g) = gpu_or_skip() else { return };
        let mut mem = GpuMemory::new(&g);
        let mut table = ViewTable::new(&g).unwrap();
        let (a, b) = (title_memory(&[0u8; 4096]), title_memory(&[0u8; 4096]));
        let (sa, sb) = (
            Box::leak(Box::new([0u8; 64])),
            Box::leak(Box::new([0u8; 64])),
        );
        let words = |a: u64, size: u32| [a as u32, (a >> 32) as u32, size, 0];
        // SAFETY: valid descriptions and 64-byte slots.
        unsafe {
            create_constant_buffer_view(
                std::ptr::null_mut(),
                words(a, 64).as_ptr().cast(),
                sa.as_mut_ptr() as u64,
            );
            create_constant_buffer_view(
                std::ptr::null_mut(),
                words(b, 64).as_ptr().cast(),
                sb.as_mut_ptr() as u64,
            );
        }
        table.update(&mut mem);
        assert_eq!(table.stale(&mem.device_ranges()), []);
        mem.forget(&[(a as usize, 1)]);
        let stale = table.stale(&mem.device_ranges());
        assert_eq!((stale.len(), stale[0].0), (1, index_of(sa)));
        table.invalidate(mem.dropped());
        assert!(table.retry.contains(&index_of(sa)));
        assert!(!table.retry.contains(&index_of(sb)));
        // a record whose memory is not translated any more is zeroed, not left stale
        table.update(&mut mem);
        let r = table.buf.read(index_of(sa) * RECORD, RECORD);
        assert_eq!(u64_at(&r, 8), mem.translate(a, 1).unwrap().address);
    }

    #[test]
    fn layouts_of_static_samplers_are_cached_by_list() {
        let Some(g) = gpu_or_skip() else { return };
        let mut bl = Bindless::new(&g).unwrap();
        let mut cache = SamplerCache::new(&g);
        let a = SamplerDesc::from_words([0x400, 0x00c0_0000, 0x18f0_0000, 0]);
        let b = SamplerDesc::from_words([0x401, 0x00c0_0000, 0x0, 0]);
        let none = bl.layouts(&[], &mut cache).unwrap();
        assert_eq!((none.layout, none.set1), (bl.layout, None));
        let one = bl.layouts(&[a], &mut cache).unwrap();
        assert!(one.set1.is_some());
        assert_ne!(one.layout, bl.layout);
        let again = bl.layouts(&[a], &mut cache).unwrap();
        assert_eq!((again.layout, again.set1), (one.layout, one.set1));
        let two = bl.layouts(&[a, b], &mut cache).unwrap();
        assert_ne!(two.layout, one.layout);
        assert!(bl.layouts(&[a; 17], &mut cache).is_err());
    }

    /// The workers' factories make one layout per list of static samplers, shared by every
    /// factory of a `Bindless`: hundreds of deferred modules must not pass the device's
    /// sampler limit.
    #[test]
    fn factory_layouts_are_made_once_per_list_across_factories() {
        let Some(g) = gpu_or_skip() else { return };
        let bl = Bindless::new(&g).unwrap();
        let a = SamplerDesc::from_words([0x400, 0x00c0_0000, 0x18f0_0000, 0]);
        let b = SamplerDesc::from_words([0x401, 0x00c0_0000, 0x0, 0]);
        let (f1, f2) = (bl.factory(), bl.factory());
        let none = f1.make(&[]).unwrap();
        assert_eq!((none.layout, none.set1), (bl.layout, None));
        let one = f1.make(&[a]).unwrap();
        assert!(one.set1.is_some());
        let again = f2.make(&[a]).unwrap();
        assert_eq!((again.layout, again.set1), (one.layout, one.set1));
        let two = f2.make(&[a, b]).unwrap();
        assert_ne!(two.layout, one.layout);
        assert_eq!(bl.factory_made.lock().unwrap().len(), 2);
        assert!(f1.make(&[a; 17]).is_err());
        // another `Bindless` has its own
        let other = Bindless::new(&g).unwrap();
        assert!(other.factory_made.lock().unwrap().is_empty());
    }
}
