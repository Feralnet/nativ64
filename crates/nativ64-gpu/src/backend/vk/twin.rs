//! Colour twins of depth textures the title also writes as unordered access.
//!
//! The console allows depth-stencil and unordered access on one texture; a Vulkan depth image
//! is no storage image. Such a resource gets a second, colour image of the size of its depth
//! plane (`R32_SFLOAT` for a 32-bit float plane, `R16_UNORM` for a 16-bit one), made when a
//! submission can first read one of its unordered access views; the storage descriptors name
//! that twin. Everything else (depth target, clears, copies, shader resource views) keeps
//! using the depth image. The two are brought up to date on demand, through a buffer both
//! ways (the only copy Vulkan has between a depth and a colour format):
//!
//! * before a draw or dispatch whose shaders reach an unordered access view of it, the twin
//!   takes what the depth plane holds; afterwards the depth plane is behind;
//! * before anything takes the depth image (`VkBackend::image`: depth target, clear, copy),
//!   or a shader reads it through a shader resource view, the depth plane takes what the twin
//!   holds; `VkBackend::image` also leaves the twin behind, its caller being free to write.
//!
//! What a shader reaches is read as the residency scan reads it (`residency::Scanner`: the
//! ranges of the root signature and the reflected views): more than it does touch only costs
//! copies.
//!
//! shortcuts: whole planes are copied, every mip and layer. The stencil plane has no twin (an
//! unordered access view of it stays refused). A shader that indexes the whole heap is not
//! followed: only the views its tables name are. A depth value written through the view
//! outside 0..1 reaches the depth plane only as far as the driver keeps it
//! (`VK_EXT_depth_range_unrestricted` is not asked for).

use super::replay::{global_barrier, mip_count, VkBackend};
use super::residency::Scanner;
use super::{log_once, Gpu};
use crate::d3d12::pipeline::PipelineData;
use crate::d3d12::resource::info_of_checked;
use crate::fx::HashMap;
use ash::{vk, Device};

/// A pipeline (serial), its root signature and the tables bound for it.
type Reach = (u64, usize, Vec<(u32, u64)>);

/// Which of the two images lacks what the other was written last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Behind {
    Neither,
    Depth,
    Colour,
}

/// The colour image standing for the depth plane of a `TitleImage` in unordered access.
pub(super) struct Twin {
    pub(super) image: vk::Image,
    pub(super) memory: super::imgheap::ImageMem,
    pub(super) format: vk::Format,
    pub(super) behind: Behind,
}

/// The device-local buffer the planes are copied through.
pub(super) struct Via {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
}

impl Via {
    fn new(gpu: &Gpu, size: u64) -> Option<Via> {
        let d = &gpu.device;
        // SAFETY: a plain buffer and its memory, destroyed on each failure path.
        unsafe {
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(
                        vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                    ),
                    None,
                )
                .ok()?;
            let req = d.get_buffer_memory_requirements(buffer);
            let memory = gpu
                .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .and_then(|ty| {
                    d.allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(ty),
                        None,
                    )
                    .ok()
                });
            let Some(memory) = memory else {
                d.destroy_buffer(buffer, None);
                return None;
            };
            if d.bind_buffer_memory(buffer, memory, 0).is_err() {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
                return None;
            }
            Some(Via {
                buffer,
                memory,
                size,
            })
        }
    }

    /// # Safety
    /// No submission that uses the buffer is pending.
    pub(super) unsafe fn destroy(self, d: &Device) {
        d.destroy_buffer(self.buffer, None);
        d.free_memory(self.memory, None);
    }
}

/// What the backend keeps for all twins.
#[derive(Default)]
pub(super) struct Twins {
    /// Twins alive: while there is none, draws and dispatches are not looked at.
    pub(super) live: u32,
    via: Option<Via>,
    /// Smaller buffers a recording may still name; freed before the next one.
    retired: Vec<Via>,
    /// What `VkBackend::reached` found in this submission.
    reached: HashMap<Reach, (Vec<usize>, Vec<usize>)>,
}

impl Twins {
    pub(super) fn bytes(&self) -> u64 {
        self.via.as_ref().map_or(0, |v| v.size)
    }

    /// # Safety
    /// No submission is pending.
    pub(super) unsafe fn reap(&mut self, d: &Device) {
        self.reached.clear();
        for v in self.retired.drain(..) {
            v.destroy(d);
        }
    }

    /// # Safety
    /// No submission is pending.
    pub(super) unsafe fn destroy(&mut self, d: &Device) {
        self.reap(d);
        if let Some(v) = self.via.take() {
            v.destroy(d);
        }
    }
}

/// The twin format of a depth format and the bytes of a texel of its depth plane in a buffer.
fn colour_of(depth: vk::Format) -> Option<(vk::Format, u64)> {
    match depth {
        vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => {
            Some((vk::Format::R32_SFLOAT, 4))
        }
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => Some((vk::Format::R16_UNORM, 2)),
        _ => None,
    }
}

/// Whether the resource asks for both depth-stencil and unordered access.
pub(super) fn wants_twin(aspect: vk::ImageAspectFlags, flags: u32) -> bool {
    aspect.contains(vk::ImageAspectFlags::DEPTH) && flags & super::format::FLAG_UNORDERED != 0
}

impl VkBackend<'_> {
    /// Makes the colour twin of the image of `res` when it needs one and has none.
    pub(super) fn ensure_twin(&mut self, d: &Device, cb: vk::CommandBuffer, res: usize) {
        let Some(Some(t)) = self.images.get(&res) else {
            return;
        };
        if t.twin.is_some() || !wants_twin(t.info.aspect, t.desc.flags) {
            return;
        }
        let (desc, depth) = (t.desc, t.info.format);
        let img = t.img();
        let Some((format, _)) = colour_of(depth).filter(|&(f, _)| self.gpu.storage_format(f))
        else {
            log_once(format!(
                "no colour twin for the unordered access of a {depth:?} image: {desc:?}"
            ));
            return;
        };
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: img.width,
                height: img.height,
                depth: 1,
            })
            .mip_levels(mip_count(&desc))
            .array_layers(img.layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: the image is destroyed on each failure path; `cb` is recording outside a
        // rendering instance.
        unsafe {
            let image = match d.create_image(&ci, None) {
                Ok(i) => i,
                Err(e) => {
                    log_once(format!("vkCreateImage for the twin of {desc:?}: {e}"));
                    return;
                }
            };
            let req = d.get_image_memory_requirements(image);
            let Some(memory) = self.allocate_written_memory(d, &req) else {
                log_once(format!("no memory for the colour twin of {desc:?}"));
                d.destroy_image(image, None);
                return;
            };
            if d.bind_image_memory(image, memory.memory, memory.offset)
                .is_err()
            {
                log_once(format!("vkBindImageMemory failed for the twin of {desc:?}"));
                d.destroy_image(image, None);
                self.free_image_memory(d, memory);
                return;
            }
            let b = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: vk::REMAINING_MIP_LEVELS,
                    base_array_layer: 0,
                    layer_count: vk::REMAINING_ARRAY_LAYERS,
                })];
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &b,
            );
            self.tex.recorded = true;
            self.image_live += req.size;
            if let Some(Some(t)) = self.images.get_mut(&res) {
                t.size += req.size;
                t.twin = Some(Twin {
                    image,
                    memory,
                    format,
                    behind: Behind::Colour,
                });
                self.twins.live += 1;
            }
        }
    }

    /// Whether the image of the live resource `res` has a twin.
    pub(super) fn has_twin(&self, res: usize) -> bool {
        self.twins.live != 0
            && info_of_checked(res as *mut _)
                .is_some_and(|(desc, _)| self.image_desc(res) == Some(desc))
            && self.behind(res).is_some()
    }

    fn behind(&self, res: usize) -> Option<Behind> {
        Some(self.images.get(&res)?.as_ref()?.twin.as_ref()?.behind)
    }

    pub(super) fn set_behind(&mut self, res: usize, behind: Behind) {
        if let Some(Some(t)) = self.images.get_mut(&res) {
            if let Some(twin) = t.twin.as_mut() {
                twin.behind = behind;
            }
        }
    }

    /// Whether the depth image of `res` lacks what its twin was written.
    pub(super) fn depth_behind(&self, res: usize) -> bool {
        self.behind(res) == Some(Behind::Depth)
    }

    /// Gives the depth plane of `res` what its twin was written. Outside a rendering instance
    /// when `depth_behind`.
    pub(super) fn update_depth(&mut self, d: &Device, cb: vk::CommandBuffer, res: usize) {
        if self.depth_behind(res) && self.copy_planes(d, cb, res, true) {
            self.set_behind(res, Behind::Neither);
        }
    }

    /// The depth image of `res` is handed to a command that may write it.
    pub(super) fn take_depth(&mut self, d: &Device, cb: vk::CommandBuffer, res: usize) {
        self.update_depth(d, cb, res);
        // a failed copy leaves the twin newer: do not call the depth plane the newest
        if !self.depth_behind(res) {
            self.set_behind(res, Behind::Colour);
        }
    }

    /// Brings up to date what the shaders of `pd` reach through the tables of `args` before a
    /// draw or dispatch: the depth planes they sample, the twins they have unordered access
    /// to (whose depth planes are behind from then on). `target`: the resource of the depth
    /// target of a draw, which it cannot have unordered access to.
    pub(super) fn twins_for_shaders(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        pd: &PipelineData,
        graphics: bool,
        target: Option<usize>,
    ) {
        if self.twins.live == 0 {
            return;
        }
        let (sampled, mut unordered) = self.reached(pd, graphics);
        unordered.retain(|&r| Some(r) != target);
        let stale = sampled.iter().any(|&r| self.depth_behind(r))
            || unordered
                .iter()
                .any(|&r| self.behind(r) == Some(Behind::Colour));
        if stale {
            self.end_rendering(d, cb);
        }
        for res in sampled {
            self.update_depth(d, cb, res);
        }
        for res in unordered {
            match self.behind(res) {
                Some(Behind::Colour) if !self.copy_planes(d, cb, res, false) => {}
                Some(_) => self.set_behind(res, Behind::Depth),
                None => {}
            }
        }
    }

    /// The resources with a twin that the root tables bound for `pd` reach, by shader resource
    /// view and by unordered access view. The descriptors are those of the submission's sync,
    /// so a set of tables is read once in it.
    fn reached(&mut self, pd: &PipelineData, graphics: bool) -> (Vec<usize>, Vec<usize>) {
        let list = &self.draw.list;
        let args = if graphics { &list.root } else { &list.croot };
        let signature = list.signatures[usize::from(!graphics)];
        let tables: Vec<(u32, u64)> = args.tables.iter().map(|(&s, &h)| (s, h)).collect();
        let key = (pd.serial, signature, tables);
        if let Some(found) = self.twins.reached.get(&key) {
            return found.clone();
        }
        let reads = self
            .tex
            .reads
            .entry(pd.serial)
            .or_insert_with(|| super::pipeline::heap_reads(pd));
        let mut scan = Scanner::default();
        scan.draw(args, pd.serial as usize, signature, &list.heaps, reads);
        let (mut sampled, mut unordered) = self
            .tex
            .views_of_resources(&scan.finish(Default::default()).wanted.indices);
        sampled.retain(|&r| self.behind(r).is_some());
        unordered.retain(|&r| self.behind(r).is_some());
        self.twins
            .reached
            .insert(key, (sampled.clone(), unordered.clone()));
        (sampled, unordered)
    }

    /// Copies every mip and layer of the depth plane of `res` into its twin, or back when
    /// `to_depth`. False when there is no buffer to copy through.
    fn copy_planes(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        res: usize,
        to_depth: bool,
    ) -> bool {
        let Some(Some(t)) = self.images.get(&res) else {
            return false;
        };
        let (Some(twin), Some((_, bytes))) = (t.twin.as_ref(), colour_of(t.info.format)) else {
            return false;
        };
        let (img, depth, colour) = (t.img(), t.image, twin.image);
        debug_assert_eq!(img.mips, mip_count(&t.desc), "mips of the depth image");
        let mut size = 0u64;
        let mut regions = Vec::new();
        for mip in 0..img.mips {
            let (w, h) = ((img.width >> mip).max(1), (img.height >> mip).max(1));
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(size)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: mip,
                        base_array_layer: 0,
                        layer_count: img.layers,
                    })
                    .image_extent(vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    }),
            );
            size +=
                (u64::from(w) * u64::from(h) * u64::from(img.layers) * bytes).next_multiple_of(4);
        }
        if self.twins.bytes() < size {
            let Some(via) = Via::new(self.gpu, size) else {
                log_once(format!(
                    "no buffer of {size} bytes to copy a depth plane through"
                ));
                return false;
            };
            if let Some(old) = self.twins.via.replace(via) {
                self.twins.retired.push(old);
            }
        }
        let Some(via) = self.twins.via.as_ref().map(|v| v.buffer) else {
            return false;
        };
        let planes: Vec<_> = regions
            .iter()
            .map(|r| {
                let mut r = *r;
                r.image_subresource.aspect_mask = vk::ImageAspectFlags::DEPTH;
                r
            })
            .collect();
        let (from, from_regions, to, to_regions) = if to_depth {
            (colour, &regions, depth, &planes)
        } else {
            (depth, &planes, colour, &regions)
        };
        global_barrier(d, cb);
        // SAFETY: `cb` is recording outside a rendering instance; both images are in GENERAL
        // and the buffer holds every region.
        unsafe {
            d.cmd_copy_image_to_buffer(cb, from, vk::ImageLayout::GENERAL, via, from_regions);
        }
        global_barrier(d, cb);
        // SAFETY: as above.
        unsafe {
            d.cmd_copy_buffer_to_image(cb, via, to, vk::ImageLayout::GENERAL, to_regions);
        }
        global_barrier(d, cb);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::compute::tests::{compute_pipeline, dispatch, WRITER};
    use super::super::draw::tests::{
        clear, constants, draw, floats, pipeline_depth, title_memory, TRIANGLE,
    };
    use super::super::replay::tests::{dsv, rtv, texture};
    use super::super::replay::VkBackend;
    use super::super::tests::gpu_or_skip;
    use super::super::textures::tests::{sampling_pipeline, srv, textured_draw};
    use crate::d3d12::command::{Command, RootView};
    use crate::d3d12::descriptor::{
        create_unordered_access_view, depth_stencil_view, registry_index_at,
    };
    use crate::d3d12::resource::info_of_checked;
    use crate::shader::spirv::tests::stage;

    const RED: [u8; 4] = [255, 0, 0, 255];
    const GREEN: [u8; 4] = [0, 255, 0, 255];
    const EQUAL: u32 = 3;

    /// A UAV of `res` in DXGI `format` in a table of its own: the table and the view's index.
    fn depth_uav(res: usize, format: u32) -> (u64, u32) {
        let table = title_memory(&[0u8; 256]);
        let vd = [format, 4, 0, 0, 0, 0, 0, 0, 0, 0];
        // SAFETY: a live resource, a valid UAV description and a slot in title memory.
        let index = unsafe {
            create_unordered_access_view(
                std::ptr::null_mut(),
                res as *mut _,
                std::ptr::null_mut(),
                &vd,
                table,
            );
            registry_index_at(table)
        };
        (table, index.expect("a registered view"))
    }

    fn clear_depth(handle: u64, depth: f32) -> Command {
        Command::ClearDepthStencil {
            handle,
            view: depth_stencil_view(handle),
            flags: 3,
            depth,
            stencil: 7,
            rects: vec![],
        }
    }

    /// Full-screen draws with the depth test "equal": red at `a`, then green at `b`.
    fn equal_draws(pipe: usize, target: u64, depth: u64, a: f32, b: f32) -> Vec<Command> {
        let at = |z: f32| {
            let mut t = TRIANGLE;
            for v in 0..3 {
                t[4 * v + 2] = z;
            }
            title_memory(&floats(&t))
        };
        let root = |address| Command::RootView {
            compute: false,
            slot: 0,
            view: RootView::Srv,
            address,
        };
        let mut list = clear(target, [0.0, 0.0, 1.0, 1.0]);
        list.extend([
            Command::SetPipeline { pipeline: pipe },
            crate::d3d12::list_state::render_targets_command(1, vec![target], false, Some(depth)),
            Command::Topology(4),
            root(at(a)),
            constants(1, [1.0, 0.0, 0.0, 1.0]),
            draw(3),
            root(at(b)),
            constants(1, [0.0, 1.0, 0.0, 1.0]),
            draw(3),
        ]);
        list
    }

    fn equal_pipeline() -> usize {
        pipeline_depth(
            stage::draw_vs_pulling_from_a_root_buffer(),
            stage::draw_ps_writing_root_constants(),
            EQUAL,
            20, // D32_FLOAT_S8X24_UINT
        )
    }

    /// The dispatch writes 1.0 over the left 8 of 16 columns of a depth texture cleared to
    /// 0.25, through an `R32_FLOAT` unordered access view; the draws then test "equal".
    #[test]
    fn depth_written_through_an_unordered_access_view_passes_an_equal_test() {
        // D32 with stencil through R32_FLOAT, the console's D16 with stencil through R16_UNORM
        for (resource, view) in [(19, 41), (118, 56)] {
            equal_test_after_unordered_writes(resource, view);
        }
    }

    fn equal_test_after_unordered_writes(resource: u32, view: u32) {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let depth = texture(16, 2, resource, 6);
        let target = texture(16, 2, 28, 1);
        let (handle, dhandle) = (rtv(target), dsv(depth));
        let (table, index) = depth_uav(depth, view);
        let writer = compute_pipeline(Some(WRITER));
        let out = title_memory(&[0u8; 64]);
        let pipe = equal_pipeline();
        let check = |b: &mut VkBackend, left: [u8; 4], right: [u8; 4], what: &str| {
            let r = b.read_back(target).unwrap();
            for (i, p) in r.bytes.chunks(4).enumerate() {
                let want = if i % 16 < 8 { left } else { right };
                assert_eq!(p, want, "{what}: pixel {i}");
            }
        };
        // one list: clear, write through the view, test
        let mut list = vec![clear_depth(dhandle, 0.25)];
        list.extend(dispatch(writer, out, index, table));
        list.extend(equal_draws(pipe, handle, dhandle, 1.0, 0.25));
        b.execute(&[list]);
        assert_eq!((b.stats.dispatched, b.stats.drawn), (1, 2), "{:?}", b.stats);
        check(&mut b, RED, GREEN, "one submission");
        // the write and the test in submissions of their own, another write between them
        b.execute(&[vec![clear_depth(dhandle, 0.25)]]);
        b.execute(&[dispatch(writer, out, index, table)]);
        b.execute(&[dispatch(writer, out, index, table)]);
        b.execute(&[equal_draws(pipe, handle, dhandle, 1.0, 0.25)]);
        check(&mut b, RED, GREEN, "separate submissions");
        // depth writes after the views' last use reach the next dispatch: cleared to 0.5,
        // written again on the left, so the right half is 0.5 and no longer 0.25
        b.execute(&[vec![clear_depth(dhandle, 0.5)]]);
        let mut list = dispatch(writer, out, index, table);
        list.extend(equal_draws(pipe, handle, dhandle, 1.0, 0.5));
        b.execute(&[list]);
        check(&mut b, RED, GREEN, "a later submission");
        // and back and forth within one list, ending with a clear over the dispatch's writes
        let mut list = dispatch(writer, out, index, table);
        list.extend(equal_draws(pipe, handle, dhandle, 1.0, 0.5));
        list.push(clear_depth(dhandle, 0.75));
        list.extend(equal_draws(pipe, handle, dhandle, 1.0, 0.75));
        b.execute(&[list]);
        check(&mut b, GREEN, GREEN, "a clear after the dispatch");
    }

    #[test]
    fn colour_twin_formats() {
        use ash::vk::Format as F;
        assert_eq!(super::colour_of(F::D16_UNORM), Some((F::R16_UNORM, 2)));
        assert_eq!(
            super::colour_of(F::D16_UNORM_S8_UINT),
            Some((F::R16_UNORM, 2))
        );
        assert_eq!(super::colour_of(F::D32_SFLOAT), Some((F::R32_SFLOAT, 4)));
        assert_eq!(super::colour_of(F::D24_UNORM_S8_UINT), None);
    }

    /// A restored depth plane is the newest data: the twin, newer before, must not overwrite
    /// it at the next `update_depth`.
    #[test]
    fn restored_depth_is_not_overwritten_by_a_newer_twin() {
        use crate::capture::file::{ImageCapture, ImageHeader, ImageSub};
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let depth = texture(16, 2, 19, 6);
        let dhandle = dsv(depth);
        let (table, index) = depth_uav(depth, 41);
        let writer = compute_pipeline(Some(WRITER));
        let out = title_memory(&[0u8; 64]);
        let mut list = vec![clear_depth(dhandle, 0.25)];
        list.extend(dispatch(writer, out, index, table));
        b.execute(&[list]);
        assert!(
            b.depth_behind(depth),
            "the dispatch left the depth plane behind"
        );
        let (desc, address) = info_of_checked(depth as *mut _).expect("live resource");
        let format = b.images[&depth].as_ref().unwrap().info.format.as_raw();
        let cap = ImageCapture {
            header: ImageHeader {
                obj: depth,
                address,
                desc,
                format,
            },
            subs: vec![
                ImageSub {
                    aspect: 2,
                    mip: 0,
                    layer: 0,
                    data: vec![0; 16 * 2 * 4],
                },
                ImageSub {
                    aspect: 4,
                    mip: 0,
                    layer: 0,
                    data: vec![0; 16 * 2],
                },
            ],
        };
        b.restore_image(&cap).unwrap();
        assert!(
            !b.depth_behind(depth),
            "the restored plane must not be overwritten"
        );
    }

    /// A draw samples the depth texture (a shader resource view of its depth plane) after a
    /// dispatch wrote it, no draw having had it as its depth target in between.
    #[test]
    fn depth_written_through_an_unordered_access_view_is_sampled() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        // the dispatch covers all of it
        let depth = texture(8, 2, 19, 6);
        let target = texture(8, 2, 28, 1);
        let (handle, dhandle) = (rtv(target), dsv(depth));
        let (table, index) = depth_uav(depth, 41);
        let read = title_memory(&[0u8; 256]);
        srv(
            depth,
            Some([41, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0]),
            read + 0x20,
        );
        let writer = compute_pipeline(Some(WRITER));
        let out = title_memory(&[0u8; 64]);
        let mut list = vec![clear_depth(dhandle, 0.0)];
        list.extend(dispatch(writer, out, index, table));
        list.extend(clear(handle, [0.0, 0.0, 1.0, 1.0]));
        list.extend(textured_draw(
            sampling_pipeline(stage::draw_ps_sampling_a_texture()),
            handle,
            read,
        ));
        b.execute(&[list]);
        assert_eq!((b.stats.dispatched, b.stats.drawn), (1, 1), "{:?}", b.stats);
        let r = b.read_back(target).unwrap();
        assert!(r.bytes.chunks(4).all(|p| p == RED), "{:?}", &r.bytes[..16]);
    }

    /// A twin made only after the depth image already served as a depth target starts from
    /// that content: the dispatch below writes the left half to 1.0, the right half must
    /// still equal the 0.5 the earlier submission left.
    #[test]
    fn a_twin_made_after_a_depth_target_use_keeps_the_earlier_depth() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let depth = texture(16, 2, 19, 6);
        let target = texture(16, 2, 28, 1);
        let (handle, dhandle) = (rtv(target), dsv(depth));
        let pipe = equal_pipeline();
        // the depth image is a depth target in a submission of its own: no view, no twin yet
        let mut first = vec![clear_depth(dhandle, 0.5)];
        first.extend(equal_draws(pipe, handle, dhandle, 0.5, 0.5));
        b.execute(&[first]);
        // the first unordered access view is in the next submission: the twin is made now
        let (table, index) = depth_uav(depth, 41);
        let writer = compute_pipeline(Some(WRITER));
        let out = title_memory(&[0u8; 64]);
        let mut list = dispatch(writer, out, index, table);
        list.extend(equal_draws(pipe, handle, dhandle, 1.0, 0.5));
        b.execute(&[list]);
        // two draws in the first submission (depth target only), two in the second
        assert_eq!((b.stats.dispatched, b.stats.drawn), (1, 4), "{:?}", b.stats);
        let r = b.read_back(target).unwrap();
        for (i, p) in r.bytes.chunks(4).enumerate() {
            let want = if i % 16 < 8 { RED } else { GREEN };
            assert_eq!(p, want, "pixel {i}");
        }
    }

    /// A dispatch writes the depth through the unordered access view in one submission; a
    /// draw sampling that depth in the next submission sees the written values.
    #[test]
    fn depth_written_through_a_uav_in_one_submission_is_sampled_in_the_next() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let depth = texture(8, 2, 19, 6);
        let target = texture(8, 2, 28, 1);
        let (handle, dhandle) = (rtv(target), dsv(depth));
        let (table, index) = depth_uav(depth, 41);
        let read = title_memory(&[0u8; 256]);
        srv(
            depth,
            Some([41, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0]),
            read + 0x20,
        );
        let writer = compute_pipeline(Some(WRITER));
        let out = title_memory(&[0u8; 64]);
        let mut first = vec![clear_depth(dhandle, 0.0)];
        first.extend(dispatch(writer, out, index, table));
        b.execute(&[first]);
        let mut second = clear(handle, [0.0, 0.0, 1.0, 1.0]);
        second.extend(textured_draw(
            sampling_pipeline(stage::draw_ps_sampling_a_texture()),
            handle,
            read,
        ));
        b.execute(&[second]);
        assert_eq!((b.stats.dispatched, b.stats.drawn), (1, 1), "{:?}", b.stats);
        let r = b.read_back(target).unwrap();
        assert!(r.bytes.chunks(4).all(|p| p == RED), "{:?}", &r.bytes[..16]);
    }
}
