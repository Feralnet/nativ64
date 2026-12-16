//! Dispatches (chunk 10c, `docs/shaders.md`, Chunk 10c design, part 2): `Dispatch` recorded as
//! a compute pipeline bound with the bindless set, the root block's address pushed (the block
//! is filled from the list's compute root arguments and the CS's layout rows, as for a draw)
//! and `vkCmdDispatch`, followed by the global barrier (simple and correct; finer if a profile
//! asks).
//!
//! A dispatch is skipped, counted by reason in `ReplayStats::dispatch_skips` and logged once,
//! when no compute pipeline is bound, the pipeline did not build (the translator refuses
//! most compute programs until chunk 10c part 1 covers them; the reason is its error), an
//! address of the root block is not GPU memory, or the state is otherwise unusable (no
//! bindless set or arena room, a group count above 65535). A big module is compiled by a
//! worker thread (`pipeline.rs`): its dispatches are skipped, counted apart as compiling, until
//! it is done. Mesh dispatches use the
//! graphics replay path. `ExecuteIndirect` dispatches (`indirect.rs`) take the same path, one
//! `vkCmdDispatchIndirect` per record.
//!
//! Unordered access views (`View::Unordered` of a texture) reach the shader through binding 1
//! of the bindless set, written by `textures.rs` at the view's registry index; buffers written
//! by a CS need nothing here: title memory is imported host memory.

use super::draw::{pipeline_data, Skip};
use super::indirect::Indirect;
use super::log_once;
use super::pipeline::Outcome;
use super::replay::{global_barrier, VkBackend};
use super::rootblock::{self, RootArgs};
use crate::d3d12::command::Command;
use crate::d3d12::pipeline::PipelineData;
use ash::{vk, Device};

/// Dispatches skipped, by reason.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DispatchSkips {
    /// No pipeline, not a compute pipeline, or one that did not build.
    pub pipeline: u64,
    /// An address of the root block is not GPU memory.
    pub memory: u64,
    /// Anything else (bindless set, arena, group counts).
    pub state: u64,
    /// The pipeline is being compiled by the slow compiler thread (not a refusal).
    pub compiling: u64,
}

impl DispatchSkips {
    pub fn total(&self) -> u64 {
        self.pipeline + self.memory + self.state + self.compiling
    }
}

/// Where a dispatch's group counts come from.
#[derive(Clone, Copy, Debug)]
pub(super) enum Groups {
    Direct([u32; 3]),
    /// A dispatch signature's records (`indirect.rs`; never with a count buffer).
    Indirect(Indirect),
}

/// The most groups of one dimension (the Vulkan minimum for `maxComputeWorkGroupCount`).
const MAX_GROUPS: u32 = 65535;

/// The compute side of a list's state: a fresh `RootArgs` for the compute root signature.
pub(super) fn new_args() -> RootArgs {
    RootArgs::compute()
}

/// The compute stage as the shader dump names it (its blob's hash), its size, and whether it
/// is one of the `ACCC` programs.
fn program_name(pd: &PipelineData) -> String {
    pd.stages.first().map_or_else(String::new, |s| {
        let kind = if s.bytes.windows(4).any(|w| w == b"ACCC") {
            " ACCC"
        } else {
            ""
        };
        format!(
            "compute={:016x} ({} bytes{kind})",
            crate::shader::fnv1a64(&s.bytes),
            s.bytes.len()
        )
    })
}

impl VkBackend<'_> {
    /// Records a `Dispatch`.
    pub(super) fn dispatch_command(&mut self, d: &Device, cb: vk::CommandBuffer, c: &Command) {
        let Command::Dispatch { x, y, z, .. } = c else {
            return;
        };
        self.dispatch_with(d, cb, Groups::Direct([*x, *y, *z]));
    }

    /// Records a dispatch whose group counts come from the command or from an indirect
    /// argument buffer (`ExecuteIndirect`).
    pub(super) fn dispatch_with(&mut self, d: &Device, cb: vk::CommandBuffer, groups: Groups) {
        match self.try_dispatch(d, cb, groups) {
            Ok(()) => self.stats.dispatched += 1,
            Err(s) => {
                let (n, why) = match s {
                    Skip::Pipeline(w) => (&mut self.stats.dispatch_skips.pipeline, w),
                    Skip::Memory(w) => (&mut self.stats.dispatch_skips.memory, w),
                    Skip::Target(w) | Skip::State(w) => (&mut self.stats.dispatch_skips.state, w),
                    Skip::Compiling(w) => (&mut self.stats.dispatch_skips.compiling, w),
                };
                *n += 1;
                self.pm.note_skip(&why);
                super::skiptally::note("dispatch", || self.describe_bound_pipeline(), &why);
                log_once(format!("dispatch skipped: {why}"));
            }
        }
    }

    fn try_dispatch(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        groups: Groups,
    ) -> Result<(), Skip> {
        let ptr = self.draw.list.pipeline;
        if ptr == 0 {
            return Err(Skip::Pipeline("no pipeline bound".into()));
        }
        // SAFETY: the pointer was recorded from a live pipeline object of ours.
        let Some(pd) = (unsafe { pipeline_data(ptr) }) else {
            return Err(Skip::Pipeline("the bound object is not a pipeline".into()));
        };
        if pd.graphics.is_some() {
            return Err(Skip::Pipeline(
                "a graphics pipeline is bound at a dispatch".into(),
            ));
        }
        if self.draw.bindless().is_none() {
            return Err(Skip::State("no bindless descriptor set".into()));
        }
        let draw = &mut self.draw;
        let Some(Some(bl)) = draw.bindless.as_mut() else {
            return Err(Skip::State("no bindless descriptor set".into()));
        };
        let set = bl.set;
        let built = match draw.pipelines.get(bl, &mut draw.samplers, pd, false, &[]) {
            Outcome::Built(b) => b.clone(),
            Outcome::Pending(_) => {
                return Err(Skip::Compiling(
                    "the pipeline is still being compiled".into(),
                ))
            }
            Outcome::Failed(w) => return Err(Skip::Pipeline(w.clone())),
        };
        if matches!(groups, Groups::Direct(g) if g.iter().any(|&g| g > MAX_GROUPS)) {
            return Err(Skip::State(format!(
                "group counts {groups:?} above {MAX_GROUPS}"
            )));
        }
        let Some(view_table) = self.draw.view_table() else {
            return Err(Skip::State("no view table".into()));
        };
        let mem = &mut self.draw.mem;
        let roots = &mut self.draw.roots;
        let mut translate = |a, span| {
            let m = mem.translate_span(a, span)?;
            let reach = mem.reach(a);
            if super::va_logging() {
                roots.push((pd.serial, a, m.address, reach));
            }
            Some((m.address, reach))
        };
        let block = rootblock::fill(
            &built.rows,
            &self.draw.list.croot,
            view_table,
            &mut translate,
        )
        .and_then(|mut b| {
            rootblock::fill_pointers(&mut b, &built.pointers, &mut translate)?;
            Ok(b)
        })
        .map_err(|e| match e {
            rootblock::FillError::Memory(w) => Skip::Memory(w),
            rootblock::FillError::Layout(w) => Skip::State(w),
        })?;
        let Some((arena, at)) = self.draw.arena_slot() else {
            return Err(Skip::State("no room for the root block".into()));
        };
        arena.write(at, &block);
        let root_address = arena.address + at as u64;
        if matches!(groups, Groups::Direct(g) if g.contains(&0)) {
            return Ok(());
        }
        self.twins_for_shaders(d, cb, pd, false, None);
        let bind = vk::PipelineBindPoint::COMPUTE;
        let layout = built.layouts.layout;
        // SAFETY: `cb` is recording outside a rendering instance (`record` ended it); every
        // handle is live until the submission completes.
        unsafe {
            d.cmd_bind_pipeline(cb, bind, built.pipeline);
            let sets: Vec<vk::DescriptorSet> = [Some(set), built.layouts.set1]
                .into_iter()
                .flatten()
                .collect();
            d.cmd_bind_descriptor_sets(cb, bind, layout, 0, &sets, &[]);
            d.cmd_push_constants(
                cb,
                layout,
                self.gpu.push_stages(),
                0,
                &root_address.to_le_bytes(),
            );
            super::fault::mark(cb, || {
                format!(
                    "frame {} dispatch {groups:?} pipeline {} root {:?} block {}",
                    self.frames,
                    self.describe_bound_pipeline(),
                    self.draw.list.croot,
                    super::fault::block_note(&block)
                )
            });
            match groups {
                Groups::Direct(g) => {
                    let timed = self
                        .times
                        .as_mut()
                        .is_some_and(|t| t.before(d, cb, pd.serial, "cs", g, || program_name(pd)));
                    d.cmd_dispatch(cb, g[0], g[1], g[2]);
                    if let Some(t) = self.times.as_ref().filter(|_| timed) {
                        t.after(d, cb);
                    }
                }
                // D3D12 puts no barrier between the records of one execution; an indirect
                // execution is timed as a whole (its group counts live in GPU memory).
                Groups::Indirect(i) => {
                    let timed = self.times.as_mut().is_some_and(|t| {
                        t.before(d, cb, pd.serial, "cs-indirect", [0; 3], || program_name(pd))
                    });
                    for k in 0..u64::from(i.max) {
                        d.cmd_dispatch_indirect(cb, i.buffer, i.offset + k * u64::from(i.stride));
                    }
                    if let Some(t) = self.times.as_ref().filter(|_| timed) {
                        t.after(d, cb);
                    }
                }
            }
        }
        global_barrier(d, cb);
        Ok(())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::draw::tests::title_memory;
    use super::super::indirect::tests::{arguments, signature};
    use super::super::pipeline::{COMPUTE_MODULES, TEST_ASYNC_WORDS, TEST_TRANSLATE_BUDGET};
    use super::super::replay::tests::texture;
    use super::super::tests::gpu_or_skip;
    use super::*;
    use crate::d3d12::command::RootView;
    use crate::d3d12::descriptor::{create_unordered_access_view, registry_index_at};
    use crate::d3d12::pipeline::{create_compute, PIPELINE_IIDS};
    use crate::shader::native::RootLayout;

    /// `glslc --target-env=vulkan1.3` of this (a test fixture standing for what the translator
    /// makes of a compute program): 4x2 groups, the root block through the push constant,
    /// user dwords 0 and 1 a buffer address, dword 2 the index of a storage image.
    ///
    /// ```glsl
    /// layout(local_size_x = 4, local_size_y = 2, local_size_z = 1) in;
    /// layout(buffer_reference, std430) buffer Words { uint w[]; };
    /// layout(buffer_reference, std430) readonly buffer Root { uint user[32]; };
    /// layout(push_constant) uniform P { Root root; } pc;
    /// layout(set = 0, binding = 1) uniform writeonly image2D images[];
    /// void main() {
    ///     uint x = gl_GlobalInvocationID.x, y = gl_GlobalInvocationID.y;
    ///     // the address is the 48-bit console form: sign-extended from bit 47, as a shader does
    ///     uint hi = pc.root.user[1] & 0xffffu;
    ///     if ((hi & 0x8000u) != 0u) hi |= 0xffff0000u;
    ///     Words out_ = Words(uvec2(pc.root.user[0], hi));
    ///     uint lin = y * 8 + x;
    ///     out_.w[lin] = 0xCAFE0000u | lin;
    ///     imageStore(images[nonuniformEXT(pc.root.user[2])], ivec2(x, y),
    ///                vec4(1.0, 0.5, 0.0, 1.0));
    /// }
    /// ```
    pub(in crate::backend::vk) const WRITER: &[u32] = &[
        0x07230203, 0x00010500, 0x0008000b, 0x00000066, 0x00000000, 0x00020011, 0x00000001,
        0x00020011, 0x00000038, 0x00020011, 0x000014b5, 0x00020011, 0x000014b6, 0x00020011,
        0x000014bd, 0x00020011, 0x000014e3, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e,
        0x3035342e, 0x00000000, 0x0003000e, 0x000014e4, 0x00000001, 0x0008000f, 0x00000005,
        0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x0000001b, 0x0000004e, 0x00060010,
        0x00000004, 0x00000011, 0x00000004, 0x00000002, 0x00000001, 0x00030003, 0x00000002,
        0x000001c2, 0x00070004, 0x455f4c47, 0x625f5458, 0x65666675, 0x65725f72, 0x65726566,
        0x0065636e, 0x00090004, 0x455f4c47, 0x625f5458, 0x65666675, 0x65725f72, 0x65726566,
        0x5f65636e, 0x63657675, 0x00000032, 0x00080004, 0x455f4c47, 0x6e5f5458, 0x6e756e6f,
        0x726f6669, 0x75715f6d, 0x66696c61, 0x00726569, 0x00040005, 0x00000004, 0x6e69616d,
        0x00000000, 0x00030005, 0x00000008, 0x00000078, 0x00080005, 0x0000000b, 0x475f6c67,
        0x61626f6c, 0x766e496c, 0x7461636f, 0x496e6f69, 0x00000044, 0x00030005, 0x00000010,
        0x00000079, 0x00030005, 0x00000014, 0x00006968, 0x00030005, 0x00000016, 0x00000050,
        0x00050006, 0x00000016, 0x00000000, 0x746f6f72, 0x00000000, 0x00040005, 0x00000019,
        0x746f6f52, 0x00000000, 0x00050006, 0x00000019, 0x00000000, 0x72657375, 0x00000000,
        0x00030005, 0x0000001b, 0x00006370, 0x00040005, 0x00000033, 0x64726f57, 0x00000073,
        0x00040006, 0x00000033, 0x00000000, 0x00000077, 0x00040005, 0x00000035, 0x5f74756f,
        0x00000000, 0x00030005, 0x0000003e, 0x006e696c, 0x00040005, 0x0000004e, 0x67616d69,
        0x00007365, 0x00040047, 0x0000000b, 0x0000000b, 0x0000001c, 0x00030047, 0x00000016,
        0x00000002, 0x00050048, 0x00000016, 0x00000000, 0x00000023, 0x00000000, 0x00040047,
        0x00000018, 0x00000006, 0x00000004, 0x00030047, 0x00000019, 0x00000002, 0x00040048,
        0x00000019, 0x00000000, 0x00000018, 0x00050048, 0x00000019, 0x00000000, 0x00000023,
        0x00000000, 0x00040047, 0x00000032, 0x00000006, 0x00000004, 0x00030047, 0x00000033,
        0x00000002, 0x00050048, 0x00000033, 0x00000000, 0x00000023, 0x00000000, 0x00030047,
        0x00000035, 0x000014ec, 0x00030047, 0x0000004e, 0x00000019, 0x00040047, 0x0000004e,
        0x00000021, 0x00000001, 0x00040047, 0x0000004e, 0x00000022, 0x00000000, 0x00030047,
        0x00000054, 0x000014b4, 0x00030047, 0x00000056, 0x000014b4, 0x00030047, 0x00000057,
        0x000014b4, 0x00040047, 0x00000065, 0x0000000b, 0x00000019, 0x00020013, 0x00000002,
        0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
        0x00040020, 0x00000007, 0x00000007, 0x00000006, 0x00040017, 0x00000009, 0x00000006,
        0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b, 0x0000000a,
        0x0000000b, 0x00000001, 0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020,
        0x0000000d, 0x00000001, 0x00000006, 0x0004002b, 0x00000006, 0x00000011, 0x00000001,
        0x00030027, 0x00000015, 0x000014e5, 0x0003001e, 0x00000016, 0x00000015, 0x0004002b,
        0x00000006, 0x00000017, 0x00000020, 0x0004001c, 0x00000018, 0x00000006, 0x00000017,
        0x0003001e, 0x00000019, 0x00000018, 0x00040020, 0x00000015, 0x000014e5, 0x00000019,
        0x00040020, 0x0000001a, 0x00000009, 0x00000016, 0x0004003b, 0x0000001a, 0x0000001b,
        0x00000009, 0x00040015, 0x0000001c, 0x00000020, 0x00000001, 0x0004002b, 0x0000001c,
        0x0000001d, 0x00000000, 0x00040020, 0x0000001e, 0x00000009, 0x00000015, 0x0004002b,
        0x0000001c, 0x00000021, 0x00000001, 0x00040020, 0x00000022, 0x000014e5, 0x00000006,
        0x0004002b, 0x00000006, 0x00000025, 0x0000ffff, 0x0004002b, 0x00000006, 0x00000028,
        0x00008000, 0x00020014, 0x0000002a, 0x0004002b, 0x00000006, 0x0000002e, 0xffff0000,
        0x00030027, 0x00000031, 0x000014e5, 0x0003001d, 0x00000032, 0x00000006, 0x0003001e,
        0x00000033, 0x00000032, 0x00040020, 0x00000031, 0x000014e5, 0x00000033, 0x00040020,
        0x00000034, 0x00000007, 0x00000031, 0x00040017, 0x0000003b, 0x00000006, 0x00000002,
        0x0004002b, 0x00000006, 0x00000040, 0x00000008, 0x0004002b, 0x00000006, 0x00000046,
        0xcafe0000, 0x00030016, 0x0000004a, 0x00000020, 0x00090019, 0x0000004b, 0x0000004a,
        0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000002, 0x00000000, 0x0003001d,
        0x0000004c, 0x0000004b, 0x00040020, 0x0000004d, 0x00000000, 0x0000004c, 0x0004003b,
        0x0000004d, 0x0000004e, 0x00000000, 0x0004002b, 0x0000001c, 0x00000051, 0x00000002,
        0x00040020, 0x00000055, 0x00000000, 0x0000004b, 0x00040017, 0x0000005c, 0x0000001c,
        0x00000002, 0x00040017, 0x0000005e, 0x0000004a, 0x00000004, 0x0004002b, 0x0000004a,
        0x0000005f, 0x3f800000, 0x0004002b, 0x0000004a, 0x00000060, 0x3f000000, 0x0004002b,
        0x0000004a, 0x00000061, 0x00000000, 0x0007002c, 0x0000005e, 0x00000062, 0x0000005f,
        0x00000060, 0x00000061, 0x0000005f, 0x0004002b, 0x00000006, 0x00000063, 0x00000004,
        0x0004002b, 0x00000006, 0x00000064, 0x00000002, 0x0006002c, 0x00000009, 0x00000065,
        0x00000063, 0x00000064, 0x00000011, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
        0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000007, 0x00000008, 0x00000007,
        0x0004003b, 0x00000007, 0x00000010, 0x00000007, 0x0004003b, 0x00000007, 0x00000014,
        0x00000007, 0x0004003b, 0x00000034, 0x00000035, 0x00000007, 0x0004003b, 0x00000007,
        0x0000003e, 0x00000007, 0x00050041, 0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c,
        0x0004003d, 0x00000006, 0x0000000f, 0x0000000e, 0x0003003e, 0x00000008, 0x0000000f,
        0x00050041, 0x0000000d, 0x00000012, 0x0000000b, 0x00000011, 0x0004003d, 0x00000006,
        0x00000013, 0x00000012, 0x0003003e, 0x00000010, 0x00000013, 0x00050041, 0x0000001e,
        0x0000001f, 0x0000001b, 0x0000001d, 0x0004003d, 0x00000015, 0x00000020, 0x0000001f,
        0x00060041, 0x00000022, 0x00000023, 0x00000020, 0x0000001d, 0x00000021, 0x0006003d,
        0x00000006, 0x00000024, 0x00000023, 0x00000002, 0x00000004, 0x000500c7, 0x00000006,
        0x00000026, 0x00000024, 0x00000025, 0x0003003e, 0x00000014, 0x00000026, 0x0004003d,
        0x00000006, 0x00000027, 0x00000014, 0x000500c7, 0x00000006, 0x00000029, 0x00000027,
        0x00000028, 0x000500ab, 0x0000002a, 0x0000002b, 0x00000029, 0x0000000c, 0x000300f7,
        0x0000002d, 0x00000000, 0x000400fa, 0x0000002b, 0x0000002c, 0x0000002d, 0x000200f8,
        0x0000002c, 0x0004003d, 0x00000006, 0x0000002f, 0x00000014, 0x000500c5, 0x00000006,
        0x00000030, 0x0000002f, 0x0000002e, 0x0003003e, 0x00000014, 0x00000030, 0x000200f9,
        0x0000002d, 0x000200f8, 0x0000002d, 0x00050041, 0x0000001e, 0x00000036, 0x0000001b,
        0x0000001d, 0x0004003d, 0x00000015, 0x00000037, 0x00000036, 0x00060041, 0x00000022,
        0x00000038, 0x00000037, 0x0000001d, 0x0000001d, 0x0006003d, 0x00000006, 0x00000039,
        0x00000038, 0x00000002, 0x00000004, 0x0004003d, 0x00000006, 0x0000003a, 0x00000014,
        0x00050050, 0x0000003b, 0x0000003c, 0x00000039, 0x0000003a, 0x0004007c, 0x00000031,
        0x0000003d, 0x0000003c, 0x0003003e, 0x00000035, 0x0000003d, 0x0004003d, 0x00000006,
        0x0000003f, 0x00000010, 0x00050084, 0x00000006, 0x00000041, 0x0000003f, 0x00000040,
        0x0004003d, 0x00000006, 0x00000042, 0x00000008, 0x00050080, 0x00000006, 0x00000043,
        0x00000041, 0x00000042, 0x0003003e, 0x0000003e, 0x00000043, 0x0004003d, 0x00000031,
        0x00000044, 0x00000035, 0x0004003d, 0x00000006, 0x00000045, 0x0000003e, 0x0004003d,
        0x00000006, 0x00000047, 0x0000003e, 0x000500c5, 0x00000006, 0x00000048, 0x00000046,
        0x00000047, 0x00060041, 0x00000022, 0x00000049, 0x00000044, 0x0000001d, 0x00000045,
        0x0005003e, 0x00000049, 0x00000048, 0x00000002, 0x00000004, 0x00050041, 0x0000001e,
        0x0000004f, 0x0000001b, 0x0000001d, 0x0004003d, 0x00000015, 0x00000050, 0x0000004f,
        0x00060041, 0x00000022, 0x00000052, 0x00000050, 0x0000001d, 0x00000051, 0x0006003d,
        0x00000006, 0x00000053, 0x00000052, 0x00000002, 0x00000004, 0x00040053, 0x00000006,
        0x00000054, 0x00000053, 0x00050041, 0x00000055, 0x00000056, 0x0000004e, 0x00000054,
        0x0004003d, 0x0000004b, 0x00000057, 0x00000056, 0x0004003d, 0x00000006, 0x00000058,
        0x00000008, 0x0004007c, 0x0000001c, 0x00000059, 0x00000058, 0x0004003d, 0x00000006,
        0x0000005a, 0x00000010, 0x0004007c, 0x0000001c, 0x0000005b, 0x0000005a, 0x00050050,
        0x0000005c, 0x0000005d, 0x00000059, 0x0000005b, 0x00040063, 0x00000057, 0x0000005d,
        0x00000062, 0x000100fd, 0x00010038,
    ];

    /// `WRITER` with the production address handling (not the fixtures' plain 64-bit pointer):
    /// the buffer address is user dwords 0 and 1 with bits 63:48 ignored and bit 47 extended.
    /// `glslc --target-env=vulkan1.3` of the same GLSL with
    /// `uint64_t a = uint64_t(pc.root.user[0]) | (uint64_t(pc.root.user[1] & 0xffffu) << 32);`
    /// `a = uint64_t(int64_t(a << 16) >> 16); Words out_ = Words(a);`
    const SIGN_EXTENDED: &[u32] = &[
        0x07230203, 0x00010600, 0x000d000b, 0x00000068, 0x00000000, 0x00020011, 0x00000001,
        0x00020011, 0x0000000b, 0x00020011, 0x00000038, 0x00020011, 0x000014b5, 0x00020011,
        0x000014b6, 0x00020011, 0x000014bd, 0x00020011, 0x000014e3, 0x0006000b, 0x00000001,
        0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x000014e4, 0x00000001,
        0x0008000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x0000001d,
        0x00000050, 0x00060010, 0x00000004, 0x00000011, 0x00000004, 0x00000002, 0x00000001,
        0x00030003, 0x00000002, 0x000001c2, 0x00070004, 0x455f4c47, 0x625f5458, 0x65666675,
        0x65725f72, 0x65726566, 0x0065636e, 0x00080004, 0x455f4c47, 0x6e5f5458, 0x6e756e6f,
        0x726f6669, 0x75715f6d, 0x66696c61, 0x00726569, 0x000d0004, 0x455f4c47, 0x735f5458,
        0x65646168, 0x78655f72, 0x63696c70, 0x615f7469, 0x68746972, 0x6974656d, 0x79745f63,
        0x5f736570, 0x36746e69, 0x00000034, 0x000a0004, 0x475f4c47, 0x4c474f4f, 0x70635f45,
        0x74735f70, 0x5f656c79, 0x656e696c, 0x7269645f, 0x69746365, 0x00006576, 0x00080004,
        0x475f4c47, 0x4c474f4f, 0x6e695f45, 0x64756c63, 0x69645f65, 0x74636572, 0x00657669,
        0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000008, 0x00000078,
        0x00080005, 0x0000000b, 0x475f6c67, 0x61626f6c, 0x766e496c, 0x7461636f, 0x496e6f69,
        0x00000044, 0x00030005, 0x00000010, 0x00000079, 0x00030005, 0x00000016, 0x00000061,
        0x00030005, 0x00000018, 0x00000050, 0x00050006, 0x00000018, 0x00000000, 0x746f6f72,
        0x00000000, 0x00040005, 0x0000001b, 0x746f6f52, 0x00000000, 0x00050006, 0x0000001b,
        0x00000000, 0x72657375, 0x00000000, 0x00030005, 0x0000001d, 0x00006370, 0x00040005,
        0x0000003b, 0x64726f57, 0x00000073, 0x00040006, 0x0000003b, 0x00000000, 0x00000077,
        0x00040005, 0x0000003d, 0x5f74756f, 0x00000000, 0x00030005, 0x00000040, 0x006e696c,
        0x00040005, 0x00000050, 0x67616d69, 0x00007365, 0x00040047, 0x0000000b, 0x0000000b,
        0x0000001c, 0x00030047, 0x00000018, 0x00000002, 0x00050048, 0x00000018, 0x00000000,
        0x00000023, 0x00000000, 0x00040047, 0x0000001a, 0x00000006, 0x00000004, 0x00030047,
        0x0000001b, 0x00000002, 0x00040048, 0x0000001b, 0x00000000, 0x00000018, 0x00050048,
        0x0000001b, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x0000003a, 0x00000006,
        0x00000004, 0x00030047, 0x0000003b, 0x00000002, 0x00050048, 0x0000003b, 0x00000000,
        0x00000023, 0x00000000, 0x00030047, 0x0000003d, 0x000014ec, 0x00030047, 0x00000050,
        0x00000019, 0x00040047, 0x00000050, 0x00000021, 0x00000001, 0x00040047, 0x00000050,
        0x00000022, 0x00000000, 0x00030047, 0x00000056, 0x000014b4, 0x00030047, 0x00000058,
        0x000014b4, 0x00030047, 0x00000059, 0x000014b4, 0x00020013, 0x00000002, 0x00030021,
        0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040020,
        0x00000007, 0x00000007, 0x00000006, 0x00040017, 0x00000009, 0x00000006, 0x00000003,
        0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b, 0x0000000a, 0x0000000b,
        0x00000001, 0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020, 0x0000000d,
        0x00000001, 0x00000006, 0x0004002b, 0x00000006, 0x00000011, 0x00000001, 0x00040015,
        0x00000014, 0x00000040, 0x00000000, 0x00040020, 0x00000015, 0x00000007, 0x00000014,
        0x00030027, 0x00000017, 0x000014e5, 0x0003001e, 0x00000018, 0x00000017, 0x0004002b,
        0x00000006, 0x00000019, 0x00000020, 0x0004001c, 0x0000001a, 0x00000006, 0x00000019,
        0x0003001e, 0x0000001b, 0x0000001a, 0x00040020, 0x00000017, 0x000014e5, 0x0000001b,
        0x00040020, 0x0000001c, 0x00000009, 0x00000018, 0x0004003b, 0x0000001c, 0x0000001d,
        0x00000009, 0x00040015, 0x0000001e, 0x00000020, 0x00000001, 0x0004002b, 0x0000001e,
        0x0000001f, 0x00000000, 0x00040020, 0x00000020, 0x00000009, 0x00000017, 0x00040020,
        0x00000023, 0x000014e5, 0x00000006, 0x0004002b, 0x0000001e, 0x00000029, 0x00000001,
        0x0004002b, 0x00000006, 0x0000002c, 0x0000ffff, 0x0004002b, 0x0000001e, 0x0000002f,
        0x00000020, 0x0004002b, 0x0000001e, 0x00000033, 0x00000010, 0x00040015, 0x00000035,
        0x00000040, 0x00000001, 0x00030027, 0x00000039, 0x000014e5, 0x0003001d, 0x0000003a,
        0x00000006, 0x0003001e, 0x0000003b, 0x0000003a, 0x00040020, 0x00000039, 0x000014e5,
        0x0000003b, 0x00040020, 0x0000003c, 0x00000007, 0x00000039, 0x0004002b, 0x00000006,
        0x00000042, 0x00000008, 0x0004002b, 0x00000006, 0x00000048, 0xcafe0000, 0x00030016,
        0x0000004c, 0x00000020, 0x00090019, 0x0000004d, 0x0000004c, 0x00000001, 0x00000000,
        0x00000000, 0x00000000, 0x00000002, 0x00000000, 0x0003001d, 0x0000004e, 0x0000004d,
        0x00040020, 0x0000004f, 0x00000000, 0x0000004e, 0x0004003b, 0x0000004f, 0x00000050,
        0x00000000, 0x0004002b, 0x0000001e, 0x00000053, 0x00000002, 0x00040020, 0x00000057,
        0x00000000, 0x0000004d, 0x00040017, 0x0000005e, 0x0000001e, 0x00000002, 0x00040017,
        0x00000060, 0x0000004c, 0x00000004, 0x0004002b, 0x0000004c, 0x00000061, 0x3f800000,
        0x0004002b, 0x0000004c, 0x00000062, 0x3f000000, 0x0004002b, 0x0000004c, 0x00000063,
        0x00000000, 0x0007002c, 0x00000060, 0x00000064, 0x00000061, 0x00000062, 0x00000063,
        0x00000061, 0x0004002b, 0x00000006, 0x00000065, 0x00000004, 0x0004002b, 0x00000006,
        0x00000066, 0x00000002, 0x0006002c, 0x00000009, 0x00000067, 0x00000065, 0x00000066,
        0x00000011, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
        0x00000005, 0x0004003b, 0x00000007, 0x00000008, 0x00000007, 0x0004003b, 0x00000007,
        0x00000010, 0x00000007, 0x0004003b, 0x00000015, 0x00000016, 0x00000007, 0x0004003b,
        0x0000003c, 0x0000003d, 0x00000007, 0x0004003b, 0x00000007, 0x00000040, 0x00000007,
        0x00050041, 0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d, 0x00000006,
        0x0000000f, 0x0000000e, 0x0003003e, 0x00000008, 0x0000000f, 0x00050041, 0x0000000d,
        0x00000012, 0x0000000b, 0x00000011, 0x0004003d, 0x00000006, 0x00000013, 0x00000012,
        0x0003003e, 0x00000010, 0x00000013, 0x00050041, 0x00000020, 0x00000021, 0x0000001d,
        0x0000001f, 0x0004003d, 0x00000017, 0x00000022, 0x00000021, 0x00060041, 0x00000023,
        0x00000024, 0x00000022, 0x0000001f, 0x0000001f, 0x0006003d, 0x00000006, 0x00000025,
        0x00000024, 0x00000002, 0x00000004, 0x00040071, 0x00000014, 0x00000026, 0x00000025,
        0x00050041, 0x00000020, 0x00000027, 0x0000001d, 0x0000001f, 0x0004003d, 0x00000017,
        0x00000028, 0x00000027, 0x00060041, 0x00000023, 0x0000002a, 0x00000028, 0x0000001f,
        0x00000029, 0x0006003d, 0x00000006, 0x0000002b, 0x0000002a, 0x00000002, 0x00000004,
        0x000500c7, 0x00000006, 0x0000002d, 0x0000002b, 0x0000002c, 0x00040071, 0x00000014,
        0x0000002e, 0x0000002d, 0x000500c4, 0x00000014, 0x00000030, 0x0000002e, 0x0000002f,
        0x000500c5, 0x00000014, 0x00000031, 0x00000026, 0x00000030, 0x0003003e, 0x00000016,
        0x00000031, 0x0004003d, 0x00000014, 0x00000032, 0x00000016, 0x000500c4, 0x00000014,
        0x00000034, 0x00000032, 0x00000033, 0x0004007c, 0x00000035, 0x00000036, 0x00000034,
        0x000500c3, 0x00000035, 0x00000037, 0x00000036, 0x00000033, 0x0004007c, 0x00000014,
        0x00000038, 0x00000037, 0x0003003e, 0x00000016, 0x00000038, 0x0004003d, 0x00000014,
        0x0000003e, 0x00000016, 0x00040078, 0x00000039, 0x0000003f, 0x0000003e, 0x0003003e,
        0x0000003d, 0x0000003f, 0x0004003d, 0x00000006, 0x00000041, 0x00000010, 0x00050084,
        0x00000006, 0x00000043, 0x00000041, 0x00000042, 0x0004003d, 0x00000006, 0x00000044,
        0x00000008, 0x00050080, 0x00000006, 0x00000045, 0x00000043, 0x00000044, 0x0003003e,
        0x00000040, 0x00000045, 0x0004003d, 0x00000039, 0x00000046, 0x0000003d, 0x0004003d,
        0x00000006, 0x00000047, 0x00000040, 0x0004003d, 0x00000006, 0x00000049, 0x00000040,
        0x000500c5, 0x00000006, 0x0000004a, 0x00000048, 0x00000049, 0x00060041, 0x00000023,
        0x0000004b, 0x00000046, 0x0000001f, 0x00000047, 0x0005003e, 0x0000004b, 0x0000004a,
        0x00000002, 0x00000004, 0x00050041, 0x00000020, 0x00000051, 0x0000001d, 0x0000001f,
        0x0004003d, 0x00000017, 0x00000052, 0x00000051, 0x00060041, 0x00000023, 0x00000054,
        0x00000052, 0x0000001f, 0x00000053, 0x0006003d, 0x00000006, 0x00000055, 0x00000054,
        0x00000002, 0x00000004, 0x00040053, 0x00000006, 0x00000056, 0x00000055, 0x00050041,
        0x00000057, 0x00000058, 0x00000050, 0x00000056, 0x0004003d, 0x0000004d, 0x00000059,
        0x00000058, 0x0004003d, 0x00000006, 0x0000005a, 0x00000008, 0x0004007c, 0x0000001e,
        0x0000005b, 0x0000005a, 0x0004003d, 0x00000006, 0x0000005c, 0x00000010, 0x0004007c,
        0x0000001e, 0x0000005d, 0x0000005c, 0x00050050, 0x0000005e, 0x0000005f, 0x0000005b,
        0x0000005d, 0x00040063, 0x00000059, 0x0000005f, 0x00000064, 0x000100fd, 0x00010038,
    ];

    fn row(root_type: u32, count: u32, first: u8, slot: u8) -> RootLayout {
        RootLayout {
            root_type,
            table_offset: 0,
            user_sgprs: count,
            base_register: 0,
            first_user_dword: first,
            root_slot: slot,
        }
    }

    /// A compute pipeline object whose translation is `module` (None: the blob is garbage and
    /// the real translator decides).
    pub(in crate::backend::vk) fn compute_pipeline(module: Option<&[u32]>) -> usize {
        let blob: &'static [u8] = Vec::leak(vec![0u8; 16]);
        let mut desc = [0u8; 24];
        desc[8..16].copy_from_slice(&(blob.as_ptr() as u64).to_le_bytes());
        desc[16..24].copy_from_slice(&(blob.len() as u64).to_le_bytes());
        let mut out = std::ptr::null_mut();
        // SAFETY: a valid description and out pointer.
        let hr = unsafe {
            create_compute(
                std::ptr::null_mut(),
                desc.as_ptr(),
                &PIPELINE_IIDS[0],
                &mut out,
            )
        };
        assert_eq!(hr, 0);
        let ptr = out as usize;
        if let Some(words) = module {
            // SAFETY: the object was just made.
            let serial = unsafe { pipeline_data(ptr) }.expect("a pipeline").serial;
            let rows = vec![row(1, 2, 0, 0), row(0, 1, 2, 1)];
            COMPUTE_MODULES.with(|m| m.borrow_mut().insert(serial, (words.to_vec(), rows)));
        }
        ptr
    }

    /// The commands of a dispatch of two groups: the output buffer `out` (root parameter 0),
    /// the registry index of the storage image (parameter 1), the table that holds its view.
    pub(in crate::backend::vk) fn dispatch(
        pipe: usize,
        out: u64,
        index: u32,
        table: u64,
    ) -> Vec<Command> {
        vec![
            Command::SetPipeline { pipeline: pipe },
            Command::RootView {
                compute: true,
                slot: 0,
                view: RootView::Uav,
                address: out,
            },
            Command::RootConstants {
                compute: true,
                slot: 1,
                offset: 0,
                values: vec![index],
            },
            Command::RootTable {
                compute: true,
                slot: 2,
                handle: table,
            },
            Command::Dispatch {
                x: 2,
                y: 1,
                z: 1,
                flags: 0,
            },
        ]
    }

    /// An 8x2 RGBA8 texture (with `flags`), a UAV of it in a table, and the index of the view.
    fn unordered(flags: u32) -> (usize, u64, u32) {
        let tex = texture(8, 2, 28, flags);
        let table = title_memory(&[0u8; 256]);
        // SAFETY: a live resource, no description, a slot in title memory.
        let index = unsafe {
            create_unordered_access_view(
                std::ptr::null_mut(),
                tex as *mut _,
                std::ptr::null_mut(),
                std::ptr::null(),
                table,
            );
            registry_index_at(table)
        };
        (tex, table, index.expect("a registered view"))
    }

    fn words_at(address: u64, n: usize) -> Vec<u32> {
        // SAFETY: title memory of at least `n` words that the test made.
        unsafe { std::slice::from_raw_parts(address as *const u32, n) }.to_vec()
    }

    #[test]
    fn a_dispatch_writes_a_buffer_and_a_storage_image_and_owns_the_image() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (tex, table, index) = unordered(4);
        let out = title_memory(&[0u8; 64]);
        let pipe = compute_pipeline(Some(WRITER));
        b.execute(&[dispatch(pipe, out, index, table)]);
        assert_eq!(
            (
                b.stats.dispatches,
                b.stats.dispatched,
                b.stats.dispatch_skips.total()
            ),
            (1, 1, 0),
            "{:?}",
            b.stats
        );
        let want: Vec<u32> = (0..16).map(|i| 0xCAFE_0000 | i).collect();
        assert_eq!(words_at(out, 16), want, "the root buffer");
        let r = b.read_back(tex).expect("the image");
        assert_eq!((r.width, r.height), (8, 2));
        for p in r.bytes.chunks(4) {
            assert_eq!((p[0], p[2], p[3]), (255, 0, 255), "{:?}", r.bytes);
            assert!((127..=128).contains(&p[1]), "{:?}", r.bytes);
        }
        let t = b.images[&tex].as_ref().unwrap();
        assert!(
            t.storage && t.gpu_owned,
            "STORAGE usage, and the GPU's from now on"
        );
        // a second submission keeps working (the descriptor and the views are reused)
        b.execute(&[dispatch(pipe, out, index, table)]);
        assert_eq!((b.stats.dispatched, b.stats.dispatch_skips.total()), (2, 0));
    }

    /// A module above the threshold is made by the slow compiler: its dispatches are skipped
    /// (counted as compiling, not as a refusal) until it is built, then run.
    #[test]
    fn a_dispatch_is_skipped_while_its_big_module_compiles_then_runs() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        TEST_ASYNC_WORDS.with(|c| c.set(0));
        let mut b = VkBackend::new(&g);
        TEST_ASYNC_WORDS.with(|c| c.set(usize::MAX));
        let (_, table, index) = unordered(4);
        let out = title_memory(&[0u8; 64]);
        let pipe = compute_pipeline(Some(WRITER));
        b.execute(&[dispatch(pipe, out, index, table)]);
        let s = b.stats.dispatch_skips;
        let first = (b.stats.dispatched, s.compiling, s.total() - s.compiling);
        // a fast driver may already have finished: the skip is then not counted
        assert!(
            first == (0, 1, 0) && b.draw.pipelines.len() == 1 || first == (1, 0, 0),
            "{:?}",
            b.stats
        );
        let start = std::time::Instant::now();
        while b.stats.dispatched == 0 {
            assert!(start.elapsed().as_secs() < 30, "never built: {:?}", b.stats);
            std::thread::sleep(std::time::Duration::from_millis(20));
            b.execute(&[dispatch(pipe, out, index, table)]);
        }
        assert_eq!(b.draw.pipelines.built(), 1);
        assert_eq!(b.draw.pipelines.pending(), 0);
        assert_eq!(b.stats.dispatch_skips.pipeline, 0, "{:?}", b.stats);
        let want: Vec<u32> = (0..16).map(|i| 0xCAFE_0000 | i).collect();
        assert_eq!(words_at(out, 16), want, "the root buffer");
    }

    /// Dropping the backend with a compile in flight and another queued neither crashes nor
    /// leaves a pipeline behind (the validation layers, when on, report a leak at the device's
    /// destruction).
    #[test]
    fn dropping_with_big_modules_in_flight_is_clean() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        TEST_ASYNC_WORDS.with(|c| c.set(0));
        let mut b = VkBackend::new(&g);
        TEST_ASYNC_WORDS.with(|c| c.set(usize::MAX));
        let (_, table, index) = unordered(4);
        let out = title_memory(&[0u8; 64]);
        let (p1, p2) = (
            compute_pipeline(Some(WRITER)),
            compute_pipeline(Some(WRITER)),
        );
        b.execute(&[
            dispatch(p1, out, index, table),
            dispatch(p2, out, index, table),
        ]);
        assert_eq!(b.draw.pipelines.len(), 2);
        drop(b);
    }

    #[test]
    fn a_dispatch_reaches_a_buffer_through_the_truncated_root_address() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        // the production root block: bits 63:48 of the address stay clear, the shader extends
        // bit 47 (RADV device addresses are 0xffff8...)
        super::super::rootblock::FULL_ROOT_ADDRESS.set(false);
        let mut b = VkBackend::new(&g);
        let (_, table, index) = unordered(4);
        let out = title_memory(&[0u8; 64]);
        b.execute(&[dispatch(
            compute_pipeline(Some(SIGN_EXTENDED)),
            out,
            index,
            table,
        )]);
        assert_eq!((b.stats.dispatched, b.stats.dispatch_skips.total()), (1, 0));
        let want: Vec<u32> = (0..16).map(|i| 0xCAFE_0000 | i).collect();
        assert_eq!(words_at(out, 16), want, "the buffer behind the address");
    }

    #[test]
    fn an_indirect_dispatch_reads_its_groups_from_the_argument_buffer() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (_, table, index) = unordered(4);
        let out = title_memory(&[0u8; 64]);
        let pipe = compute_pipeline(Some(WRITER));
        // One padding record, then the console's DispatchX record of two groups at offset 16.
        let args = arguments(&[9, 9, 9, 9, 2, 1, 1, 0]);
        let indirect = |signature, count| Command::ExecuteIndirect {
            signature,
            max: 1,
            arguments: args,
            offset: 16,
            count,
            count_offset: 0,
        };
        let mut list = dispatch(pipe, out, index, table);
        *list.last_mut().unwrap() = indirect(signature(&[[105, 0, 0, 0]], 12), 0);
        b.execute(&[list.clone()]);
        assert_eq!(
            (b.stats.dispatches, b.stats.dispatched, b.stats.draws),
            (1, 1, 0),
            "{:?}",
            b.stats
        );
        let want: Vec<u32> = (0..16).map(|i| 0xCAFE_0000 | i).collect();
        assert_eq!(words_at(out, 16), want, "two groups ran");
        // Several arguments, or a count buffer on a dispatch: not replayed, a draw state skip.
        for c in [
            indirect(signature(&[[5, 0, 0, 1], [2, 0, 0, 0]], 16), 0),
            indirect(signature(&[[2, 0, 0, 0]], 12), args),
        ] {
            *list.last_mut().unwrap() = c;
            b.execute(&[list.clone()]);
        }
        assert_eq!(
            (b.stats.dispatches, b.stats.draws, b.stats.draw_skips.state),
            (1, 2, 2),
            "{:?}",
            b.stats
        );
    }

    #[test]
    fn an_image_without_unordered_access_reads_the_storage_hole() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (tex, table, index) = unordered(0);
        let out = title_memory(&[0u8; 64]);
        b.execute(&[dispatch(compute_pipeline(Some(WRITER)), out, index, table)]);
        assert_eq!(b.stats.dispatched, 1, "{:?}", b.stats);
        assert_eq!(
            words_at(out, 2),
            [0xCAFE_0000, 0xCAFE_0001],
            "the buffer is written"
        );
        assert!(!b.images[&tex].as_ref().unwrap().storage);
    }

    #[test]
    fn a_dispatch_writes_through_a_typed_r16_uav() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        for (view_dxgi, expected) in [(54, 0x3c00u16), (56, 0xffff)] {
            let format = super::super::format::lookup(view_dxgi, 0).unwrap().format;
            if !g.storage_format(format) {
                println!("skipped: {format:?} has no storage support");
                continue;
            }
            let tex = texture(8, 2, 53, 4);
            let table = title_memory(&[0u8; 256]);
            let vd = [view_dxgi, 4, 0, 0, 0, 0, 0, 0, 0, 0];
            // SAFETY: a live resource, valid UAV description and a slot in title memory.
            let index = unsafe {
                create_unordered_access_view(
                    std::ptr::null_mut(),
                    tex as *mut _,
                    std::ptr::null_mut(),
                    &vd,
                    table,
                );
                registry_index_at(table).expect("a registered UAV")
            };
            let out = title_memory(&[0u8; 64]);
            b.execute(&[dispatch(compute_pipeline(Some(WRITER)), out, index, table)]);
            let r = b.read_back(tex).expect("the R16 image");
            assert_eq!(r.bytes.len(), 8 * 2 * 2);
            for pixel in r.bytes.as_chunks::<2>().0 {
                assert_eq!(u16::from_le_bytes(*pixel), expected);
            }
            assert!(b.images[&tex].as_ref().unwrap().storage);
        }
    }

    #[test]
    fn dispatches_that_cannot_be_replayed_are_counted_by_reason() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (_, table, index) = unordered(4);
        let go = Command::Dispatch {
            x: 1,
            y: 1,
            z: 1,
            flags: 0,
        };
        // no pipeline
        b.execute(&[vec![go]]);
        // a pipeline the translator does not make a module of (a garbage blob)
        b.execute(&[dispatch(compute_pipeline(None), 0, index, table)]);
        // a root buffer that is not GPU memory
        let ok = compute_pipeline(Some(WRITER));
        b.execute(&[dispatch(ok, 0x10, index, table)]);
        // too many groups
        let mut huge = dispatch(ok, title_memory(&[0u8; 64]), index, table);
        huge.pop();
        huge.push(Command::Dispatch {
            x: 70000,
            y: 1,
            z: 1,
            flags: 0,
        });
        b.execute(&[huge]);
        let s = b.stats.dispatch_skips;
        assert_eq!(
            (
                b.stats.dispatches,
                b.stats.dispatched,
                s.pipeline,
                s.memory,
                s.state
            ),
            (4, 0, 2, 1, 1),
            "{:?}",
            b.stats
        );
    }

    #[test]
    fn selected_replay_compiles_only_used_pipelines_at_first_use() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (_, table, index) = unordered(4);
        let out = title_memory(&[0u8; 64]);
        let unused = compute_pipeline(Some(WRITER));
        let selected = compute_pipeline(Some(WRITER));
        let refused = compute_pipeline(None);
        b.select_replay_passes(&super::super::ReplayPasses::parse("1-2,4").unwrap());

        // Merely binding a pipeline must not build it; selected uses share the cache.
        b.execute(&[dispatch(unused, out, index, table)]); // pass 0
        assert_eq!(b.replay_pipeline_counts(), (0, 0));
        b.execute(&[dispatch(selected, out, index, table)]); // pass 1
        assert_eq!(b.replay_pipeline_counts(), (1, 1));
        let mut list = dispatch(selected, out, index, table); // pass 2: reused
        list.extend(dispatch(refused, out, index, table)); // pass 3: never attempted
        list.extend(dispatch(selected, out, index, table)); // pass 4: reused
        list.push(Command::SetPipeline { pipeline: unused }); // bind only
        b.execute(&[list]);
        assert_eq!(b.replay_pipeline_counts(), (1, 1));
        assert_eq!(b.stats.dispatched, 3);
        assert_eq!(b.stats.dispatch_skips.pipeline, 0);
        assert_eq!(words_at(out, 2), [0xCAFE_0000, 0xCAFE_0001]);
    }

    #[test]
    fn the_pipelines_a_submission_misses_are_built_before_it_is_recorded() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (_, table, index) = unordered(4);
        let out = title_memory(&[0u8; 64]);
        let pipes: Vec<_> = (0..24).map(|_| compute_pipeline(Some(WRITER))).collect();
        let bad = compute_pipeline(None);
        // two lists, each pipeline twice, one that cannot be built
        let list: Vec<_> = pipes
            .iter()
            .chain([&bad])
            .flat_map(|&p| dispatch(p, out, index, table))
            .collect();
        let lists = [list.clone(), list];
        b.draw.prefetch_pipelines(&lists);
        assert_eq!(
            (b.draw.pipelines.len(), b.draw.pipelines.built()),
            (25, 24),
            "the injected modules reach the worker threads"
        );
        b.execute(&lists);
        assert_eq!(
            (b.stats.dispatched, b.stats.dispatch_skips.pipeline),
            (48, 2),
            "{:?}",
            b.stats
        );
        assert_eq!(b.draw.pipelines.len(), 25);
        assert_eq!(words_at(out, 2), [0xCAFE_0000, 0xCAFE_0001]);
    }

    /// Past the translation budget a prefetched compute pipeline is deferred raw: pending, its
    /// dispatches skipped as compiling, then built by a worker and its dispatches replayed.
    #[test]
    fn a_compute_pipeline_past_the_translation_budget_is_built_later_then_dispatched() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        TEST_TRANSLATE_BUDGET.with(|c| c.set(Some(std::time::Duration::ZERO)));
        let mut b = VkBackend::new(&g);
        TEST_TRANSLATE_BUDGET.with(|c| c.set(None));
        let (_, table, index) = unordered(4);
        let out = title_memory(&[0u8; 64]);
        let pipe = compute_pipeline(Some(WRITER));
        let lists = [dispatch(pipe, out, index, table)];
        b.draw.prefetch_pipelines(&lists);
        assert_eq!(b.draw.pipelines.len(), 1);
        // a fast worker may already have finished
        assert!(
            b.draw.pipelines.pending() == 1 || b.draw.pipelines.built() == 1,
            "deferred, not refused"
        );
        let start = std::time::Instant::now();
        b.execute(&lists);
        while b.stats.dispatched == 0 {
            assert!(start.elapsed().as_secs() < 30, "never built: {:?}", b.stats);
            std::thread::sleep(std::time::Duration::from_millis(20));
            b.execute(&lists);
        }
        assert_eq!(
            (b.draw.pipelines.built(), b.draw.pipelines.pending()),
            (1, 0)
        );
        let s = b.stats.dispatch_skips;
        assert_eq!(
            s.total(),
            s.compiling,
            "only skipped while compiling: {:?}",
            b.stats
        );
        let want: Vec<u32> = (0..16).map(|i| 0xCAFE_0000 | i).collect();
        assert_eq!(words_at(out, 16), want, "the root buffer");
    }

    /// `NATIV64_ASYNC_COMPILE=0` (every module compiled on the replay thread) has no
    /// translation budget: nothing is deferred, the first dispatch runs.
    #[test]
    fn synchronous_compiles_have_no_translation_budget() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        TEST_ASYNC_WORDS.with(|c| c.set(usize::MAX));
        TEST_TRANSLATE_BUDGET.with(|c| c.set(Some(std::time::Duration::ZERO)));
        let mut b = VkBackend::new(&g);
        TEST_TRANSLATE_BUDGET.with(|c| c.set(None));
        let (_, table, index) = unordered(4);
        let out = title_memory(&[0u8; 64]);
        let pipes: Vec<_> = (0..3).map(|_| compute_pipeline(Some(WRITER))).collect();
        let lists = [pipes
            .iter()
            .flat_map(|&p| dispatch(p, out, index, table))
            .collect::<Vec<_>>()];
        b.execute(&lists);
        assert_eq!(
            (b.stats.dispatched, b.stats.dispatch_skips.total()),
            (3, 0),
            "{:?}",
            b.stats
        );
    }

    #[test]
    fn compute_and_graphics_root_arguments_are_apart() {
        let mut gfx = RootArgs::default();
        let mut cs = RootArgs::compute();
        for compute in [false, true] {
            let c = Command::RootTable {
                compute,
                slot: 1,
                handle: if compute { 0xc0 } else { 0x90 },
            };
            assert!(gfx.apply(&c) && cs.apply(&c));
        }
        assert_eq!((gfx.tables[&1], cs.tables[&1]), (0x90, 0xc0));
        let sig = |compute| Command::RootSignature {
            compute,
            signature: 7,
        };
        cs.apply(&sig(false));
        assert_eq!(
            cs.tables.len(),
            1,
            "a graphics signature leaves the compute arguments"
        );
        cs.apply(&sig(true));
        assert!(cs.tables.is_empty() && gfx.tables.len() == 1);
    }
}
