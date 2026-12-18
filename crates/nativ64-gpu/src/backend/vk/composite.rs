//! Several `PresentX` planes shown as one image (`docs/gpu.md`, G3): plane 1 over plane 0 with
//! premultiplied alpha, by the compute shader of `shader::spirv::composite`, into an `rgba8`
//! image the size of the largest source window, which the present then shows and dumps.

use ash::{vk, Device};

use super::replay::VkBackend;
use super::{log_once, Gpu};
use crate::d3d12::command::Rect;
use crate::shader::spirv::composite::{plane_composite_cs, COMPOSITE_GROUP, COMPOSITE_PUSH_BYTES};

/// The format of the composed image.
pub(super) const COMPOSED_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

/// The pipeline and the composed image, made at the first multi-plane present.
pub(super) struct Compositor {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    sampler: vk::Sampler,
    nearest: vk::Sampler,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    out: Option<Composed>,
}

struct Composed {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    width: u32,
    height: u32,
}

/// The source window of a plane: `rect` clamped to the `w` x `h` image (all of it when absent
/// or empty), in pixels.
pub(super) fn source_window(rect: Option<Rect>, w: u32, h: u32) -> [i32; 4] {
    rect.map(|r| {
        [
            r[0].clamp(0, w as i32),
            r[1].clamp(0, h as i32),
            r[2].clamp(0, w as i32),
            r[3].clamp(0, h as i32),
        ]
    })
    .filter(|r| r[2] > r[0] && r[3] > r[1])
    .unwrap_or([0, 0, w as i32, h as i32])
}

/// A plane's window in the shader's terms: normalized offset (x, y) and scale (z, w).
pub(super) fn normalized_window(r: [i32; 4], w: u32, h: u32) -> [f32; 4] {
    let (w, h) = (w as f32, h as f32);
    [
        r[0] as f32 / w,
        r[1] as f32 / h,
        (r[2] - r[0]) as f32 / w,
        (r[3] - r[1]) as f32 / h,
    ]
}

/// The view format that reads the stored bytes as they are: plane blending happens on the
/// encoded values, as the display does.
fn stored_format(f: vk::Format) -> vk::Format {
    match f {
        vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
        vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
        vk::Format::A8B8G8R8_SRGB_PACK32 => vk::Format::A8B8G8R8_UNORM_PACK32,
        f => f,
    }
}

fn sampler_info(filter: vk::Filter) -> vk::SamplerCreateInfo<'static> {
    vk::SamplerCreateInfo::default()
        .mag_filter(filter)
        .min_filter(filter)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
}

/// The filter to sample with: linear when the format supports it, else nearest.
fn filter_for(linear_supported: bool) -> vk::Filter {
    if linear_supported {
        vk::Filter::LINEAR
    } else {
        vk::Filter::NEAREST
    }
}

impl Compositor {
    /// # Safety
    /// `d` is the device of `gpu`.
    unsafe fn new(gpu: &Gpu) -> Result<Self, vk::Result> {
        let d = &gpu.device;
        let binding = |i: u32, ty: vk::DescriptorType| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let bindings = [
            binding(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            binding(1, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            binding(2, vk::DescriptorType::STORAGE_IMAGE),
        ];
        let set_layout = d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
            None,
        )?;
        let range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(COMPOSITE_PUSH_BYTES)];
        let layouts = [set_layout];
        let layout = d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&layouts)
                .push_constant_ranges(&range),
            None,
        )?;
        let words = plane_composite_cs();
        let module =
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let made = d.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)],
            None,
        );
        d.destroy_shader_module(module, None);
        let pipeline = made.map_err(|(_, e)| e)?[0];
        let sampler = d.create_sampler(&sampler_info(vk::Filter::LINEAR), None)?;
        let nearest = d.create_sampler(&sampler_info(vk::Filter::NEAREST), None)?;
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 2,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 1,
            },
        ];
        let pool = d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&sizes),
            None,
        )?;
        let set = d.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts),
        )?[0];
        Ok(Compositor {
            set_layout,
            layout,
            pipeline,
            sampler,
            nearest,
            pool,
            set,
            out: None,
        })
    }

    /// The composed image at `width` x `height` (made again on a size change), and whether it
    /// is new (undefined layout).
    unsafe fn output(
        &mut self,
        gpu: &Gpu,
        width: u32,
        height: u32,
    ) -> Result<(&Composed, bool), vk::Result> {
        if self
            .out
            .as_ref()
            .is_some_and(|o| (o.width, o.height) != (width, height))
        {
            if let Some(o) = self.out.take() {
                // The previous present's blit may still read it (rare path: a size change).
                let _ = gpu.device.device_wait_idle();
                o.destroy(&gpu.device);
            }
        }
        let new = self.out.is_none();
        if new {
            self.out = Some(Composed::new(gpu, width, height)?);
        }
        Ok((self.out.as_ref().expect("made above"), new))
    }

    pub(super) unsafe fn destroy(self, d: &Device) {
        if let Some(o) = self.out {
            o.destroy(d);
        }
        d.destroy_descriptor_pool(self.pool, None);
        d.destroy_sampler(self.sampler, None);
        d.destroy_sampler(self.nearest, None);
        d.destroy_pipeline(self.pipeline, None);
        d.destroy_pipeline_layout(self.layout, None);
        d.destroy_descriptor_set_layout(self.set_layout, None);
    }
}

impl Composed {
    unsafe fn new(gpu: &Gpu, width: u32, height: u32) -> Result<Self, vk::Result> {
        let d = &gpu.device;
        let image = d.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(COMPOSED_FORMAT)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(
                    vk::ImageUsageFlags::STORAGE
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                ),
            None,
        )?;
        let req = d.get_image_memory_requirements(image);
        let Some(ty) = gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        else {
            d.destroy_image(image, None);
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        };
        let memory = match d.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ty),
            None,
        ) {
            Ok(m) => m,
            Err(e) => {
                d.destroy_image(image, None);
                return Err(e);
            }
        };
        let view = d
            .bind_image_memory(image, memory, 0)
            .and_then(|()| d.create_image_view(&colour_view(image, COMPOSED_FORMAT), None));
        match view {
            Ok(view) => Ok(Composed {
                image,
                memory,
                view,
                width,
                height,
            }),
            Err(e) => {
                d.destroy_image(image, None);
                d.free_memory(memory, None);
                Err(e)
            }
        }
    }

    unsafe fn destroy(self, d: &Device) {
        d.destroy_image_view(self.view, None);
        d.destroy_image(self.image, None);
        d.free_memory(self.memory, None);
    }
}

fn colour_view(image: vk::Image, format: vk::Format) -> vk::ImageViewCreateInfo<'static> {
    vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
}

impl VkBackend<'_> {
    /// Plane 1 over plane 0 (the first two planes with an image) in the composed image, after
    /// the earlier submissions (which have completed): the image and its size, or None when
    /// fewer than two planes have one or the composition fails (logged once).
    pub(super) fn compose_planes(
        &mut self,
        planes: &[(usize, Option<Rect>)],
    ) -> Option<(vk::Image, u32, u32)> {
        let mut sources = planes.iter().filter_map(|&(res, rect)| {
            let t = self.images.get(&res)?.as_ref()?;
            let (image, w, h) = self.colour_image(res)?;
            Some((image, stored_format(t.info.format), w, h, rect))
        });
        let (under, over) = (sources.next()?, sources.next()?);
        let gpu = self.gpu;
        if self.compositor.is_none() {
            // SAFETY: objects of this device, destroyed in `Drop`.
            self.compositor = Some(
                unsafe { Compositor::new(gpu) }
                    .map_err(|e| {
                        log_once(format!("no plane compositor: {e}"));
                    })
                    .ok(),
            );
        }
        let comp = self.compositor.as_mut()?.as_mut()?;
        let win = [under, over].map(|(_, _, w, h, rect)| (source_window(rect, w, h), w, h));
        let width = win.iter().map(|(r, ..)| (r[2] - r[0]) as u32).max()?;
        let height = win.iter().map(|(r, ..)| (r[3] - r[1]) as u32).max()?;
        let mut push = [0f32; 12];
        for (i, &(r, w, h)) in win.iter().enumerate() {
            push[i * 4..i * 4 + 4].copy_from_slice(&normalized_window(r, w, h));
        }
        push[8] = width as f32;
        push[9] = height as f32;
        let d = &gpu.device;
        // SAFETY: the plane images are colour images of ours in GENERAL, idle (the earlier
        // submissions completed); the views live until `submit_once` has waited; the set is
        // only used by this submission, which completes before it is written again.
        unsafe {
            let (out, new) = match comp.output(gpu, width, height) {
                Ok(o) => o,
                Err(e) => {
                    log_once(format!("no composed image of {width}x{height}: {e}"));
                    return None;
                }
            };
            let (out_image, out_view) = (out.image, out.view);
            let mut views = Vec::new();
            for (image, format, ..) in [under, over] {
                match d.create_image_view(&colour_view(image, format), None) {
                    Ok(v) => views.push(v),
                    Err(e) => log_once(format!("no view of a presented plane: {e}")),
                }
            }
            let done = if views.len() == 2 {
                let samplers = [under, over].map(|(_, format, ..)| {
                    match filter_for(gpu.linear_filter(format)) {
                        vk::Filter::LINEAR => comp.sampler,
                        _ => comp.nearest,
                    }
                });
                let sampled = [0, 1].map(|i| {
                    vk::DescriptorImageInfo::default()
                        .sampler(samplers[i])
                        .image_view(views[i])
                        .image_layout(vk::ImageLayout::GENERAL)
                });
                let storage = [vk::DescriptorImageInfo::default()
                    .image_view(out_view)
                    .image_layout(vk::ImageLayout::GENERAL)];
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(comp.set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&sampled[0..1]),
                    vk::WriteDescriptorSet::default()
                        .dst_set(comp.set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&sampled[1..2]),
                    vk::WriteDescriptorSet::default()
                        .dst_set(comp.set)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&storage),
                ];
                d.update_descriptor_sets(&writes, &[]);
                let bytes: Vec<u8> = push.iter().flat_map(|v| v.to_le_bytes()).collect();
                let (pipeline, layout, set) = (comp.pipeline, comp.layout, comp.set);
                gpu.submit_once(|d, cb| {
                    let to_general = [vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_READ)
                        .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .old_layout(if new {
                            vk::ImageLayout::UNDEFINED
                        } else {
                            vk::ImageLayout::GENERAL
                        })
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(out_image)
                        .subresource_range(
                            colour_view(out_image, COMPOSED_FORMAT).subresource_range,
                        )];
                    d.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_general,
                    );
                    d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                    d.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        layout,
                        0,
                        &[set],
                        &[],
                    );
                    d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                    d.cmd_dispatch(
                        cb,
                        width.div_ceil(COMPOSITE_GROUP),
                        height.div_ceil(COMPOSITE_GROUP),
                        1,
                    );
                    let written = [vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::MEMORY_READ)];
                    d.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::DependencyFlags::empty(),
                        &written,
                        &[],
                        &[],
                    );
                })
                .map_err(|e| log_once(format!("plane composition failed: {e}")))
                .is_ok()
            } else {
                false
            };
            for v in views {
                d.destroy_image_view(v, None);
            }
            done.then_some((out_image, width, height))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::replay::tests::{rtv, texture};
    use super::super::tests::{gpu_changes_lock, gpu_or_skip};
    use super::*;
    use crate::d3d12::command::Command;

    #[test]
    fn filter_follows_the_format_support() {
        assert_eq!(filter_for(true), vk::Filter::LINEAR);
        assert_eq!(filter_for(false), vk::Filter::NEAREST);
    }

    #[test]
    fn source_windows_are_clamped_and_normalized() {
        assert_eq!(source_window(None, 8, 4), [0, 0, 8, 4]);
        assert_eq!(source_window(Some([-2, 1, 20, 3]), 8, 4), [0, 1, 8, 3]);
        assert_eq!(source_window(Some([5, 5, 5, 9]), 8, 4), [0, 0, 8, 4]);
        assert_eq!(
            normalized_window([2, 1, 6, 3], 8, 4),
            [0.25, 0.25, 0.5, 0.5]
        );
        assert_eq!(
            stored_format(vk::Format::R8G8B8A8_SRGB),
            vk::Format::R8G8B8A8_UNORM
        );
    }

    /// A scene plane and a bigger interface plane half covered: the dump is their blend at the
    /// interface plane's size; one plane alone presents as before.
    #[test]
    fn the_second_plane_is_blended_over_the_first() {
        let _changes = gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let dir = std::env::temp_dir().join(format!("nativ64-planes-{}", std::process::id()));
        b.set_dump_dir(dir.clone());
        let (scene, ui) = (texture(4, 4, 28, 1), texture(8, 8, 28, 1));
        b.execute(&[vec![
            Command::ClearRenderTarget {
                handle: rtv(scene),
                view: crate::d3d12::descriptor::render_target_view(rtv(scene)),
                color: [1.0, 0.0, 0.0, 1.0],
                rects: vec![],
            },
            Command::ClearRenderTarget {
                handle: rtv(ui),
                view: crate::d3d12::descriptor::render_target_view(rtv(ui)),
                color: [0.0, 0.0, 0.5, 0.5],
                rects: vec![],
            },
        ]]);
        b.present_planes(&[(scene, None), (ui, None)], None);
        b.present_planes(&[(scene, None)], None);
        b.flush_dumps();
        let read = |n: u32| {
            let path = dir.join(format!("frame_{n:05}.png"));
            let file = std::fs::File::open(path).unwrap();
            let mut reader = png::Decoder::new(std::io::BufReader::new(file))
                .read_info()
                .unwrap();
            let mut buf = vec![0; reader.output_buffer_size().unwrap()];
            let info = reader.next_frame(&mut buf).unwrap();
            ((info.width, info.height), buf)
        };
        let (size, px) = read(1);
        assert_eq!(size, (8, 8));
        for p in px.chunks(4) {
            assert!(
                p[0].abs_diff(128) <= 1 && p[1] == 0 && p[2].abs_diff(128) <= 1,
                "{p:?}"
            );
            assert_eq!(p[3], 255);
        }
        let (size, px) = read(2);
        assert_eq!(size, (4, 4));
        assert!(px.chunks(4).all(|p| p == [255, 0, 0, 255]));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
