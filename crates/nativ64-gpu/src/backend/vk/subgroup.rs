//! What the translated shaders need of the host's subgroups (`docs/shaders.md`, As built (7c)):
//! the one list of it, which the device choice checks, and what happens to a module on a device
//! that offers less than the whole.
//!
//! * Required of every device: [`OPERATIONS`] in the [`STAGES`], and [`MIN_SIZE`] invocations
//!   per subgroup (quads).
//! * Per pipeline: a stage outside [`STAGES`] (vertex) may use subgroup operations only where
//!   the device supports them there (lavapipe does not).
//! * Optional: `VK_KHR_shader_maximal_reconvergence`. It is enabled when present; without it
//!   the declaration is removed from the modules, whose subgroup operations then act on
//!   whatever invocations the driver's own reconvergence leaves together in divergent flow.
//!
//! Ordinary subgroup operations retain their existing width policy. A wave32 EXEC rank
//! additionally requires full subgroups of 32 and maximal reconvergence: its logical thread
//! IDs follow subgroup order. Size control selects 32 where available; missing launch
//! capabilities are explicit pipeline refusals. Wave64 exchanges retain their own policy.

use super::log_once;
use ash::{khr, vk, Instance};
use spirv::{Capability, ExecutionMode, Op};

/// The `VkSubgroupFeatureFlagBits` the emitter's capabilities stand for.
const OPERATIONS: [(vk::SubgroupFeatureFlags, &str); 6] = [
    (vk::SubgroupFeatureFlags::BASIC, "basic"),
    (vk::SubgroupFeatureFlags::VOTE, "vote"),
    (vk::SubgroupFeatureFlags::ARITHMETIC, "arithmetic"),
    (vk::SubgroupFeatureFlags::BALLOT, "ballot"),
    (vk::SubgroupFeatureFlags::SHUFFLE, "shuffle"),
    (vk::SubgroupFeatureFlags::QUAD, "quad"),
];

/// The stages every device must run them in.
const STAGES: [(vk::ShaderStageFlags, &str); 2] = [
    (vk::ShaderStageFlags::COMPUTE, "compute"),
    (vk::ShaderStageFlags::FRAGMENT, "fragment"),
];

/// A quad is four invocations of one subgroup.
const MIN_SIZE: u32 = 4;

const MAX_RECONVERGENCE: &[u8] = b"SPV_KHR_maximal_reconvergence";

/// The subgroup properties of a physical device.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Subgroups {
    pub size: u32,
    pub full_compute: bool,
    stages: vk::ShaderStageFlags,
    operations: vk::SubgroupFeatureFlags,
    quad_in_all_stages: bool,
    /// `VK_KHR_shader_maximal_reconvergence` and its feature are there.
    pub max_reconvergence: bool,
    /// The sizes a stage of `sized_stages` may be made to run at (`VK_EXT_subgroup_size_control`,
    /// core in Vulkan 1.3): `(min, max)`.
    sizes: (u32, u32),
    /// The stages whose size can be asked (empty without the feature).
    sized_stages: vk::ShaderStageFlags,
}

impl Subgroups {
    /// `phys` must be a Vulkan 1.3 device or later.
    pub(crate) fn query(instance: &Instance, phys: vk::PhysicalDevice) -> Subgroups {
        let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut p11)
            .push_next(&mut p13);
        let mut mr = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        // SAFETY: queries on a physical device of this instance; the feature struct is only
        // chained when the device has its extension.
        unsafe {
            instance.get_physical_device_properties2(phys, &mut p2);
            let ext = instance
                .enumerate_device_extension_properties(phys)
                .unwrap_or_default()
                .iter()
                .any(|e| {
                    e.extension_name_as_c_str() == Ok(khr::shader_maximal_reconvergence::NAME)
                });
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f13);
            if ext {
                f2 = f2.push_next(&mut mr);
            }
            instance.get_physical_device_features2(phys, &mut f2);
        }
        Subgroups {
            size: p11.subgroup_size,
            full_compute: f13.compute_full_subgroups != 0,
            stages: p11.subgroup_supported_stages,
            operations: p11.subgroup_supported_operations,
            quad_in_all_stages: p11.subgroup_quad_operations_in_all_stages != 0,
            max_reconvergence: mr.shader_maximal_reconvergence != 0,
            sizes: (p13.min_subgroup_size, p13.max_subgroup_size),
            sized_stages: if f13.subgroup_size_control != 0 {
                p13.required_subgroup_size_stages
            } else {
                vk::ShaderStageFlags::empty()
            },
        }
    }

    /// Whether a `stage` can be made to run at exactly `size` invocations per subgroup (a
    /// wave32 program on a host whose default is 64: AMD RDNA runs both).
    pub(crate) fn can_require(&self, stage: vk::ShaderStageFlags, size: u32) -> bool {
        let (min, max) = self.sizes;
        self.sized_stages.contains(stage)
            && min != 0
            && (min..=max).contains(&size)
            && size.is_power_of_two()
    }

    /// Whether the paired form of wave64 compute can run: programs are translated for the
    /// default size, which must be 32, and its pipelines require full subgroups of 32.
    pub(crate) fn can_pair(&self) -> bool {
        self.size == 32
            && self.full_size(32).is_ok()
            && self.can_require(vk::ShaderStageFlags::COMPUTE, 32)
    }

    /// Full subgroups of `width` (the console wave) are a shader contract, never an
    /// assumption about the default size. The size to request, 0 for the default.
    pub(crate) fn full_size(&self, width: u32) -> Result<u32, String> {
        if !self.max_reconvergence {
            return Err(format!(
                "wave{width} rank requires shaderMaximalReconvergence"
            ));
        }
        if !self.full_compute {
            return Err(format!("wave{width} rank requires computeFullSubgroups"));
        }
        if self.can_require(vk::ShaderStageFlags::COMPUTE, width) {
            return Ok(width);
        }
        if self.size == width {
            return Ok(0);
        }
        Err(format!(
            "wave{width} rank requires full subgroups of {width}"
        ))
    }

    /// The first requirement the device does not meet.
    pub(crate) fn missing(&self) -> Option<String> {
        if let Some((_, n)) = OPERATIONS
            .iter()
            .find(|(f, _)| !self.operations.contains(*f))
        {
            return Some(format!("subgroup {n} operations"));
        }
        if let Some((_, n)) = STAGES.iter().find(|(f, _)| !self.stages.contains(*f)) {
            return Some(format!("subgroup operations in {n} shaders"));
        }
        (self.size < MIN_SIZE).then(|| {
            format!(
                "subgroups of {MIN_SIZE} invocations or more (subgroupSize {})",
                self.size
            )
        })
    }

    /// Makes a translated module of `stage` fit the device, or says why it cannot run there.
    pub(crate) fn adapt(
        &self,
        words: &mut Vec<u32>,
        stage: vk::ShaderStageFlags,
    ) -> Result<(), String> {
        let (mut uses, mut quad) = (false, false);
        for i in instructions(words) {
            if i[0] & 0xffff == Op::Capability as u32 {
                let c = i[1];
                uses |= (Capability::GroupNonUniform as u32
                    ..=Capability::GroupNonUniformQuad as u32)
                    .contains(&c);
                quad |= c == Capability::GroupNonUniformQuad as u32;
            }
        }
        if !uses {
            return Ok(());
        }
        let always = vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT;
        if !self.stages.contains(stage) {
            return Err(format!(
                "subgroup operations in a {stage:?} shader, which this device lacks"
            ));
        }
        if quad && !always.contains(stage) && !self.quad_in_all_stages {
            return Err(format!(
                "quad operations in a {stage:?} shader, which this device lacks \
                 (quadOperationsInAllStages)"
            ));
        }
        if !self.max_reconvergence {
            log_once(
                "no VK_KHR_shader_maximal_reconvergence: subgroup operations in divergent \
                 flow rely on the driver's reconvergence"
                    .into(),
            );
            strip_max_reconvergence(words);
        }
        Ok(())
    }
}

/// The instructions of a module, after its five header words.
fn instructions(words: &[u32]) -> impl Iterator<Item = &[u32]> {
    let mut rest = words.get(5..).unwrap_or_default();
    std::iter::from_fn(move || {
        let len = (*rest.first()? >> 16) as usize;
        if len == 0 || len > rest.len() {
            return None;
        }
        let (i, tail) = rest.split_at(len);
        rest = tail;
        Some(i)
    })
}

/// Removes the `OpExtension` and the execution mode of maximal reconvergence.
fn strip_max_reconvergence(words: &mut Vec<u32>) {
    let is_name = |w: &[u32]| {
        let bytes = w.iter().flat_map(|w| w.to_le_bytes());
        bytes
            .take_while(|&b| b != 0)
            .eq(MAX_RECONVERGENCE.iter().copied())
    };
    let mut out = words[..5.min(words.len())].to_vec();
    for i in instructions(words) {
        let op = i[0] & 0xffff;
        let declares = (op == Op::Extension as u32 && is_name(&i[1..]))
            || (op == Op::ExecutionMode as u32
                && i.get(2) == Some(&(ExecutionMode::MaximallyReconvergesKHR as u32)));
        if !declares {
            out.extend_from_slice(i);
        }
    }
    *words = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> Subgroups {
        Subgroups {
            size: 32,
            full_compute: true,
            stages: vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT,
            operations: OPERATIONS.iter().fold(Default::default(), |a, o| a | o.0),
            quad_in_all_stages: false,
            max_reconvergence: true,
            sizes: (0, 0),
            sized_stages: vk::ShaderStageFlags::empty(),
        }
    }

    #[test]
    fn full_wave32_contract_requires_the_enabled_feature_and_exact_width() {
        let mut s = all();
        assert_eq!(s.full_size(32).unwrap(), 0);
        s.full_compute = false;
        assert!(s.full_size(32).is_err());
        s.full_compute = true;
        s.max_reconvergence = false;
        assert!(s.full_size(32).is_err());
        s.max_reconvergence = true;
        s.size = 64;
        assert!(s.full_size(32).is_err());
        s.sizes = (32, 64);
        s.sized_stages = vk::ShaderStageFlags::COMPUTE;
        assert_eq!(s.full_size(32).unwrap(), 32);
    }

    #[test]
    fn a_compute_size_can_be_required_only_inside_the_device_range() {
        let mut s = all();
        let c = vk::ShaderStageFlags::COMPUTE;
        assert!(!s.can_require(c, 32), "no range: cannot be asked");
        s.sizes = (32, 64);
        s.sized_stages = c | vk::ShaderStageFlags::MESH_EXT;
        assert!(s.can_require(c, 32));
        assert!(s.can_require(c, 64));
        assert!(s.can_require(vk::ShaderStageFlags::MESH_EXT, 32));
        assert!(!s.can_require(vk::ShaderStageFlags::TASK_EXT, 32));
        assert!(!s.can_require(c, 16));
        assert!(!s.can_require(c, 128));
        s.sizes = (64, 64);
        assert!(!s.can_require(c, 32));
    }

    #[test]
    fn pairing_needs_a_default_size_of_32() {
        let mut s = all();
        s.sizes = (32, 64);
        s.sized_stages = vk::ShaderStageFlags::COMPUTE;
        assert!(s.can_pair());
        s.size = 64;
        assert!(!s.can_pair(), "programs are translated for 64");
        s.size = 32;
        s.full_compute = false;
        assert!(!s.can_pair());
    }

    fn inst(op: Op, operands: &[u32]) -> Vec<u32> {
        let mut v = vec![((operands.len() as u32 + 1) << 16) | op as u32];
        v.extend_from_slice(operands);
        v
    }

    /// A header, the quad capability, the extension and the execution mode.
    fn module() -> Vec<u32> {
        let mut name = MAX_RECONVERGENCE.to_vec();
        name.resize((name.len() / 4 + 1) * 4, 0);
        let name: Vec<u32> = name
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut m = vec![spirv::MAGIC_NUMBER, 0x0001_0500, 0, 9, 0];
        m.extend(inst(
            Op::Capability,
            &[Capability::GroupNonUniformQuad as u32],
        ));
        m.extend(inst(Op::Extension, &name));
        m.extend(inst(
            Op::ExecutionMode,
            &[1, ExecutionMode::MaximallyReconvergesKHR as u32],
        ));
        m
    }

    #[test]
    fn the_first_missing_requirement_is_named() {
        assert_eq!(all().missing(), None);
        let mut s = all();
        s.operations = vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::VOTE;
        assert_eq!(s.missing().unwrap(), "subgroup arithmetic operations");
        let mut s = all();
        s.stages = vk::ShaderStageFlags::COMPUTE;
        assert_eq!(
            s.missing().unwrap(),
            "subgroup operations in fragment shaders"
        );
        let mut s = all();
        s.size = 1;
        assert!(s.missing().unwrap().contains("subgroupSize 1"));
    }

    #[test]
    fn a_module_is_refused_or_stripped_to_fit_the_device() {
        let mut m = module();
        all().adapt(&mut m, vk::ShaderStageFlags::COMPUTE).unwrap();
        assert_eq!(m, module());
        let e = all()
            .adapt(&mut m, vk::ShaderStageFlags::VERTEX)
            .unwrap_err();
        assert!(e.contains("VERTEX"), "{e}");
        let mut s = all();
        s.stages |= vk::ShaderStageFlags::VERTEX;
        let e = s.adapt(&mut m, vk::ShaderStageFlags::VERTEX).unwrap_err();
        assert!(e.contains("quadOperationsInAllStages"), "{e}");
        let mut s = all();
        s.max_reconvergence = false;
        s.adapt(&mut m, vk::ShaderStageFlags::COMPUTE).unwrap();
        assert_eq!(m, module()[..7]);
        // a module without subgroup operations fits any stage
        let mut plain = module()[..5].to_vec();
        Subgroups::default()
            .adapt(&mut plain, vk::ShaderStageFlags::VERTEX)
            .unwrap();
    }
}
