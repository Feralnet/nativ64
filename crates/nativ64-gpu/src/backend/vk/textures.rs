//! Textures and samplers of the bindless set (chunk 10b, `docs/shaders.md`): what a shader
//! reads through `textures[index]` (set 0, binding 0) and `samplers[index]` (binding 2), the
//! index being the registry index of the descriptor the title wrote (`descriptor::VIEWS`).
//!
//! At the start of a submission that has draws (`VkBackend::sync_textures`), after
//! `residency::scan` has listed the registry indices the draws can read (`TexState::wanted`:
//! the descriptors their root tables reach):
//!
//! * the registry indices that got a view or lost theirs since the last time (the change log,
//!   `descriptor::Consumer`) are classified again (`Entry`): a shader
//!   resource view of a texture, a placed view (memory with a resource description), a heap
//!   sampler, or anything else (a hole);
//! * only the textures a wanted index names get their image (`VkBackend::image`, marked
//!   `touched` by this submission) and, when the image is still the host's (no GPU write has
//!   touched it), its host memory is hashed and, if the hash differs from the last upload,
//!   detiled (`texture::detile`, every mip and array slice of the one colour plane) into a
//!   staging buffer and copied in. A registered texture that no draw reads has no image;
//! * the host images that neither this submission nor an earlier one of the frame reads are
//!   freed, least recently used first, while the images exceed the budget
//!   (`Gpu::image_budget`, `VkBackend::trim`);
//! * a shader that indexes the whole heap (a layout row of type 5) reads its texture index from
//!   a buffer the GPU wrote, so the scan cannot name its textures. Live, it records the
//!   registry indices it samples in a feedback buffer (`feedback.rs`); the host reads them after
//!   the submission (`VkBackend::note_sampled`) and those sampled in the last `KEEP` frames join
//!   `wanted` (`VkBackend::want_sampled`), so that they are made, uploaded and evicted like the
//!   rest. A texture that is not resident the first time a shader samples it reads as the
//!   neutral grey hole in that frame and is there in the next. In a replay (one frame, no
//!   feedback loop), once a frame, what such a shader could read gets the room left
//!   (`VkBackend::fill_extras`): it evicts nothing and goes first;
//! * the descriptors of the changed entries are written once: a `VkImageView` per resident
//!   texture (cached on the image by description), a 1x1 neutral grey RGBA8 view for every index that
//!   is not a usable texture or whose image is not resident, a `VkSampler` per heap sampler, a
//!   default sampler elsewhere, so that no shader reads an unwritten descriptor. After that
//!   only the image descriptor of an index is written again: when its image was replaced,
//!   evicted or released (`TexState::rewrite`), or when a wanted index holds another view than
//!   the one it names now (an image that became resident). The table is never written whole.
//!
//! Unordered access views (chunk 10c, compute): a `View::Unordered` of a texture is an
//! `Entry::Storage`; its descriptor is in binding 1 (`images[index]`, storage images), written
//! with the same rules as binding 0 (a 1x1 storage hole for every other index, rewritten when
//! the image changes). Binding 0 holds the hole at such an index. The resource of a storage
//! entry a dispatch can read is made resident like a texture, then marked GPU-owned: its host
//! memory is never uploaded again. A storage view is one mip of the image, in the view's
//! format (an sRGB one takes its UNORM twin), when that format supports storage images. A
//! depth image has no storage view of its own: those of its depth plane name its colour twin
//! (`twin.rs`).
//!
//! Copies from a host-owned image upload it first (`host_to_image`).
//!
//! Only the textures whose pages were written since their last look are hashed
//! (`watch.rs`: Linux write watches on the committed run, so that a texture that nobody
//! touched costs one `ioctl`); where the kernel gives no watch every texture is hashed in every
//! submission with draws that read them.
//!
//! shortcuts: a depth image is viewed as its depth aspect with its own format; planar and
//! multisampled textures have no image; a view type that the shader's variable
//! does not match (a cube read through the 2D variable) cannot be detected here; the address
//! of a placed view is read from words 10 and 11 of its description **[unverified]**.

use super::format::FormatInfo;
use super::profile::{self, Count, Exec, Phase};
use super::replay::{global_barrier, mip_count, TitleImage, VkBackend, NEVER};
use super::sampler::Spec;
use super::{log_once, Gpu};
use crate::d3d12::descriptor::{view_at, Consumer, View};
use crate::d3d12::resource::{info_of_checked, take_released, ResourceDesc};
use crate::fx::{HashMap, HashSet};
use crate::texture::{detile, detile_slice};
use ash::{vk, Device};
use nativ64::api_ms_win_core_memory as table;
use std::collections::BTreeMap;

const TEXTURE1D: u32 = 2;
const TEXTURE2D: u32 = 3;
const TEXTURE3D: u32 = 4;
/// The console's 16-bit depth with stencil.
const CONSOLE_D16_S8: u32 = 118;

/// Key of a sampled view of an image: view type, format, first mip, mips, first layer, layers
/// and the four swizzles (raw `VkComponentSwizzle`).
pub(super) type TexKey = [u32; 10];

/// A placed view's image: the address and the resource description words.
pub(super) type PlacedKey = (u64, [u32; 14]);

/// By start address, with the exclusive end of the host layout. The high water mark
/// bounds how far before a changed range an overlapping image could start. Removing
/// the largest image may leave a wider search but never hides an overlap.
#[derive(Default)]
struct PlacedSpans {
    ends: BTreeMap<PlacedKey, u64>,
    longest: u64,
}

impl PlacedSpans {
    fn insert(&mut self, key: PlacedKey, size: u64) {
        self.longest = self.longest.max(size);
        self.ends.insert(key, key.0.saturating_add(size));
    }

    fn candidates(&self, at: usize, len: usize) -> impl Iterator<Item = (&PlacedKey, &u64)> {
        let start = at as u64;
        let first = start.saturating_sub(self.longest);
        let end = at.saturating_add(len) as u64;
        self.ends.range((first, [0; 14])..(end, [0; 14]))
    }

    fn over(&self, at: usize, len: usize) -> impl Iterator<Item = PlacedKey> + '_ {
        self.candidates(at, len)
            .filter_map(move |(&key, &to)| ((at as u64) < to).then_some(key))
    }
}

/// What a registry index holds, for the descriptor sets.
#[derive(Clone)]
enum Entry {
    /// Not a usable texture or sampler.
    Hole,
    Texture {
        res: usize,
        desc: Option<[u32; 10]>,
    },
    Placed {
        key: PlacedKey,
        desc: Option<[u32; 10]>,
    },
    /// An unordered access view of a texture (binding 1).
    Storage {
        res: usize,
        desc: Option<[u32; 10]>,
    },
    Sampler(Spec),
}

/// An image that can be freed to make room (`VkBackend::eviction_order`).
pub(super) enum Victim {
    Image(usize),
    Placed(PlacedKey),
}

struct Hole {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

/// The unprocessed suffix of one whole-heap round. The registry log invalidates
/// classifications, while comparing the actual heap indices catches raw slot copies.
struct PendingExtras {
    submission: u64,
    indices: Vec<u32>,
    order: Vec<(u64, u32)>,
    next: usize,
}

/// What `sync_textures` keeps between submissions.
#[derive(Default)]
pub(super) struct TexState {
    /// By registry index.
    entries: Vec<Entry>,
    /// Its cursor in the registry's change log (made at the first sync).
    changes: Option<Consumer>,
    /// Registry indices that got a view or lost theirs: their descriptors (image and sampler)
    /// are written at the next sync.
    fresh: HashSet<u32>,
    /// Registry indices whose image descriptor is written again at the next sync: an image
    /// was replaced, evicted or released, or an entry was classified again.
    rewrite: HashSet<u32>,
    /// The registry indices the draws of the submission can read (`residency::scan`).
    pub(super) wanted: super::residency::Wanted,
    /// The heaps a shader of the submission can index anywhere (`residency::Scan::whole`).
    pub(super) whole: Vec<super::residency::Heap>,
    /// By registry index, the last frame whose submission had a shader sample it, as the GPU
    /// reported (`feedback.rs`): what the whole-heap shaders reached, joined to `wanted` while
    /// recent (`VkBackend::want_sampled`).
    pub(super) sampled: HashMap<u32, u64>,
    /// The frame and submission of the last round of `fill_extras`.
    extras_at: Option<(u64, u64)>,
    /// The staging cap stopped an upload of the last round: the next sync pass resumes it.
    extras_left: bool,
    pending_extras: Option<PendingExtras>,
    heap_cursors: Vec<super::watch::Cursor>,
    #[cfg(test)]
    heaps_scanned: usize,
    #[cfg(test)]
    extras_sorted: usize,
    /// Every extra still marked NEVER has the same last whole-heap use.
    extras_held: u64,
    /// By pipeline serial: what its shaders read of the resource heap.
    pub(super) reads: HashMap<u64, super::pipeline::HeapReads>,
    /// By registry index: the view its descriptor holds (null: the hole).
    bound: Vec<vk::ImageView>,
    /// The same for binding 1 (storage images).
    bound1: Vec<vk::ImageView>,
    /// The same for binding 3 (the `R64_UINT` views of the 64-bit atomics).
    bound3: Vec<vk::ImageView>,
    /// The resources and placed images with a view.
    sources: Vec<usize>,
    source_set: HashSet<usize>,
    /// The registry indices whose entry is a texture of the resource.
    by_res: HashMap<usize, Vec<u32>>,
    /// The registry indices whose entry is the placed image.
    by_placed: BTreeMap<PlacedKey, Vec<u32>>,
    /// Resident placed images can outlive their registry entries.
    placed_spans: PlacedSpans,
    /// Per address, the resource whose image the GPU took last: what a placed view there
    /// reads instead of title memory, which GPU writes never reach.
    written_at: HashMap<u64, usize>,
    /// Submissions that synced, to hash a texture once in each.
    pub(super) submission: u64,
    hole: Option<Hole>,
    /// Set at every command source in sync_textures: copies, new image layouts
    /// (including twins) and hole initialization. Descriptor updates alone run on
    /// the host and need no queue submission.
    pub(super) recorded: bool,
    /// The staging memory of the uploads, reset after each submission.
    pub(super) ring: super::staging::StagingRing,
    /// The storage image of binding 1's holes.
    hole_storage: Option<Hole>,
    /// The `R64_UINT` storage image of binding 3's holes (made when the device takes 64-bit
    /// image atomics).
    hole_atomic64: Option<Hole>,
    /// The sampled holes other than `hole`, by (unsigned integer, view type): an index holds
    /// one of the view's type in the sampled binding of the other class (0 float, 5 unsigned
    /// integer), since programs fetch both (`shader::spirv` `sampled_read`).
    sampled_holes: HashMap<(bool, i32), Hole>,
    /// While the textures are synced in passes: an upload stops once `staged` reaches the cap
    /// (`UPLOAD_CAP`, or `cap` when set), leaves the rest for the next pass and sets `more`.
    pub(super) capped: bool,
    pub(super) staged: u64,
    pub(super) more: bool,
    pub(super) cap: Option<u64>,
}

/// The most a pass of texture uploads stages before it is submitted and the staging freed: the
/// staging buffers are host memory the driver pins, and a scene change can upload gigabytes
/// of textures at once.
pub(super) const UPLOAD_CAP: u64 = 64 << 20;

/// A round of `fill_extras` makes no further image once it staged this much: what only a
/// whole-heap shader could read comes in over several frames instead of stalling one.
const EXTRA_UPLOAD: u64 = 32 << 20;
/// Frames a texture a whole-heap shader sampled stays wanted after the last frame that
/// sampled it: the shader may skip it for a few frames (a cut, a fade) and the texture would
/// otherwise be made and uploaded again each time it comes back.
pub(super) const KEEP: u64 = 4;
/// What a sampled hole reads: neutral grey, opaque.
const NEUTRAL: [f32; 4] = [128.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0, 1.0];

/// Submissions after which an image of the current frame may be evicted, and after which a new
/// round of `fill_extras` runs, when nothing is presented (scene loads).
const FRAME_SUBMISSIONS: u64 = 256;

impl TexState {
    /// The resources that the views of registry `indices` read (shader resource views) and
    /// have unordered access to, once each.
    pub(super) fn views_of_resources(&self, indices: &[u32]) -> (Vec<usize>, Vec<usize>) {
        let (mut sampled, mut unordered) = (Vec::new(), Vec::new());
        for &i in indices {
            match self.entries.get(i as usize) {
                Some(Entry::Texture { res, .. }) => sampled.push(*res),
                Some(Entry::Storage { res, .. }) => unordered.push(*res),
                _ => {}
            }
        }
        for v in [&mut sampled, &mut unordered] {
            v.sort_unstable();
            v.dedup();
        }
        (sampled, unordered)
    }

    /// Entries classified so far (one per registry index seen).
    pub(super) fn entries_len(&self) -> usize {
        self.entries.len()
    }

    /// Lengths of the bound view tables of bindings 0 and 1.
    pub(super) fn bound_len(&self) -> (usize, usize) {
        (self.bound.len(), self.bound1.len())
    }

    /// The keys of the placed views registered so far.
    pub(super) fn placed_keys(&self) -> Vec<PlacedKey> {
        self.by_placed.keys().copied().collect()
    }

    /// Drops what was built for the view registry index `i` held (its place in `by_res` or
    /// `by_placed`); the descriptors are written again.
    fn forget(&mut self, i: u32) {
        let Some(entry) = self.entries.get(i as usize) else {
            return;
        };
        match entry {
            Entry::Texture { res, .. } | Entry::Storage { res, .. } => {
                if let Some(v) = self.by_res.get_mut(res) {
                    v.retain(|&k| k != i);
                    if v.is_empty() {
                        self.by_res.remove(res);
                    }
                }
            }
            Entry::Placed { key, .. } => {
                if let Some(v) = self.by_placed.get_mut(key) {
                    v.retain(|&k| k != i);
                    if v.is_empty() {
                        self.by_placed.remove(key);
                    }
                }
            }
            _ => {}
        }
        self.fresh.insert(i);
    }

    /// The descriptors of the texture views of `res` are written again.
    pub(super) fn rewrite_res(&mut self, res: usize) {
        if let Some(v) = self.by_res.get(&res) {
            self.rewrite.extend(v.iter().copied());
        }
        for (&address, &writer) in &self.written_at {
            if writer == res {
                rewrite_placed_at(&self.by_placed, &mut self.rewrite, address);
            }
        }
    }

    /// The GPU took the image of `res` at `address`.
    pub(super) fn note_written(&mut self, address: u64, res: usize) {
        if self.written_at.insert(address, res) != Some(res) {
            rewrite_placed_at(&self.by_placed, &mut self.rewrite, address);
        }
    }

    /// The title wrote `address`: the placed views there read their own images again.
    fn forget_written_at(&mut self, address: u64) {
        if self.written_at.remove(&address).is_some() {
            rewrite_placed_at(&self.by_placed, &mut self.rewrite, address);
        }
    }

    /// `res` is released: the placed views it stood for read their own images again.
    fn forget_written(&mut self, res: usize) {
        let (by_placed, rewrite) = (&self.by_placed, &mut self.rewrite);
        self.written_at.retain(|&address, &mut writer| {
            if writer == res {
                rewrite_placed_at(by_placed, rewrite, address);
            }
            writer != res
        });
    }

    /// Destroys the hole image; the queue is idle.
    pub(super) fn destroy(&mut self, d: &Device) {
        for h in [
            self.hole.take(),
            self.hole_storage.take(),
            self.hole_atomic64.take(),
        ]
        .into_iter()
        .flatten()
        .chain(std::mem::take(&mut self.sampled_holes).into_values())
        {
            // SAFETY: made by `hole`; the queue is idle when the backend drops.
            unsafe {
                d.destroy_image_view(h.view, None);
                d.destroy_image(h.image, None);
                d.free_memory(h.memory, None);
            }
        }
    }
}

/// The hash recorded for a range made only of pool holes (`len` zero bytes, never read): a
/// marker, not `hash64` of the zeros, so that telling it costs nothing.
fn holes_hash(len: usize) -> u64 {
    0x6e61_7469_7636_3448 ^ (len as u64).rotate_left(17)
}

/// The streaming form of [`hash64`]: the same 64-bit hash (four multiplicative lanes, 32 bytes a
/// round, the length folded at the end), fed slice by slice.
struct Hasher64 {
    lane: [u64; 4],
    tail: [u8; 32],
    tail_len: usize,
    len: u64,
}

impl Hasher64 {
    fn new() -> Self {
        Hasher64 {
            lane: [0x243f_6a88_85a3_08d3, 1, 2, 3],
            tail: [0; 32],
            tail_len: 0,
            len: 0,
        }
    }

    fn update(&mut self, mut b: &[u8]) {
        const K: [u64; 4] = [
            0x9e37_79b1_85eb_ca87,
            0xc2b2_ae3d_27d4_eb4f,
            0x1656_67b1_9e37_79f9,
            0x27d4_eb2f_1656_67c5,
        ];
        self.len += b.len() as u64;
        if self.tail_len > 0 {
            let need = 32 - self.tail_len;
            let take = need.min(b.len());
            self.tail[self.tail_len..self.tail_len + take].copy_from_slice(&b[..take]);
            self.tail_len += take;
            b = &b[take..];
            if self.tail_len == 32 {
                for (i, l) in self.lane.iter_mut().enumerate() {
                    let w = u64::from_le_bytes(self.tail[8 * i..8 * i + 8].try_into().unwrap());
                    *l = (*l ^ w).wrapping_mul(K[i]).rotate_left(31);
                }
                self.tail_len = 0;
            } else {
                return;
            }
        }
        let (chunks, rest) = b.as_chunks::<32>();
        for c in chunks {
            for (i, l) in self.lane.iter_mut().enumerate() {
                let w = u64::from_le_bytes(c[8 * i..8 * i + 8].try_into().unwrap());
                *l = (*l ^ w).wrapping_mul(K[i]).rotate_left(31);
            }
        }
        self.tail[..rest.len()].copy_from_slice(rest);
        self.tail_len = rest.len();
    }

    fn finish(self) -> u64 {
        const K: [u64; 4] = [
            0x9e37_79b1_85eb_ca87,
            0xc2b2_ae3d_27d4_eb4f,
            0x1656_67b1_9e37_79f9,
            0x27d4_eb2f_1656_67c5,
        ];
        let mut h = self.lane[0].rotate_left(1)
            ^ self.lane[1].rotate_left(7)
            ^ self.lane[2].rotate_left(12)
            ^ self.lane[3].rotate_left(18);
        for &x in &self.tail[..self.tail_len] {
            h = (h ^ u64::from(x)).wrapping_mul(K[0]).rotate_left(11);
        }
        h ^ (self.len).wrapping_mul(K[3])
    }
}

/// A 64-bit hash of `b` (four multiplicative lanes, 32 bytes a round).
fn hash64(b: &[u8]) -> u64 {
    let mut h = Hasher64::new();
    h.update(b);
    h.finish()
}

/// The streaming hash fed slice by slice is the one-shot hash.
#[cfg(test)]
#[test]
fn the_streaming_hash_matches_the_one_shot_hash() {
    for len in [0usize, 1, 31, 32, 33, 64, 100, 4096, 65537] {
        let b: Vec<u8> = (0..len)
            .map(|i| (i.wrapping_mul(31).wrapping_add(7)) as u8)
            .collect();
        let mut h = Hasher64::new();
        let mut i = 0;
        while i < len {
            let n = ((i * 7) % 37 + 1).min(len - i);
            h.update(&b[i..i + n]);
            i += n;
        }
        assert_eq!(h.finish(), hash64(&b), "len {len}");
    }
}

fn components(mapping: u32) -> vk::ComponentMapping {
    let one = |at: u32| match mapping >> at & 7 {
        0 => vk::ComponentSwizzle::R,
        1 => vk::ComponentSwizzle::G,
        2 => vk::ComponentSwizzle::B,
        3 => vk::ComponentSwizzle::A,
        4 => vk::ComponentSwizzle::ZERO,
        5 => vk::ComponentSwizzle::ONE,
        _ => vk::ComponentSwizzle::IDENTITY,
    };
    vk::ComponentMapping {
        r: one(0),
        g: one(3),
        b: one(6),
        a: one(9),
    }
}

/// `D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING`.
const DEFAULT_MAPPING: u32 = 0x1688;

/// Whether a sampled view of a resource of DXGI format `resource` described by `desc` (as in
/// `texture_view`) reads its stencil plane: a depth-stencil resource (19, 20, 44, 45 or the
/// console's 118) viewed in a stencil format (22 X32_TYPELESS_G8X24_UINT, 47
/// X24_TYPELESS_G8_UINT, the console's 120 X16_TYPELESS_G8_UINT) or through plane slice 1
/// (word 6 of a 2D view, 8 of a 2D array's). Direct3D reads the stencil as an unsigned
/// integer in G.
pub(super) fn reads_stencil(resource: u32, desc: Option<&[u32; 10]>) -> bool {
    let Some(w) = desc else { return false };
    if !matches!(resource, 19 | 20 | 44 | 45 | CONSOLE_D16_S8) {
        return false;
    }
    matches!(w[0], 22 | 47 | 120)
        || match w[1] {
            4 => w[6] == 1,
            5 => w[8] == 1,
            _ => false,
        }
}

/// The numeric class a sampled view is held in (`texture_view`), which its record carries
/// (`bindless::STORAGE_CLASS_AT`) so that programs fetch it through an image type of that
/// class: 1 (unsigned integer) for a stencil view or an integer Vulkan format, else 0 (float).
/// An integer view of a resource whose image is not integer is sampled in the resource's
/// format, a float one. `resource`, `flags`: the resource's DXGI format and flags.
pub(super) fn sampled_class(resource: u32, flags: u32, desc: Option<&[u32; 10]>) -> u32 {
    if reads_stencil(resource, desc) {
        return 1;
    }
    let Some(own) = super::format::lookup(resource, flags) else {
        return 0;
    };
    if own.aspect != vk::ImageAspectFlags::COLOR || super::format::emulates_rgb9e5(resource, flags)
    {
        return 0;
    }
    let format = match desc.map_or(0, |w| w[0]) {
        0 => own.format,
        dxgi => super::format::lookup(dxgi, 0)
            .filter(|f| f.format == own.format || !super::format::is_integer(f.format))
            .map_or(own.format, |f| f.format),
    };
    u32::from(super::format::is_integer(format))
}

/// The swizzle of a stencil view: a Vulkan stencil view gives the stencil in R, Direct3D's in
/// G (its other channels 0, alpha 1), then `mapping` (a `D3D12_SHADER_COMPONENT_MAPPING`
/// selecting among those four channels, 0 or 1) applies.
fn stencil_components(mapping: u32) -> vk::ComponentMapping {
    use vk::ComponentSwizzle as S;
    let one = |at: u32| match mapping >> at & 7 {
        1 => S::R,
        3 | 5 => S::ONE,
        _ => S::ZERO,
    };
    vk::ComponentMapping {
        r: one(0),
        g: one(3),
        b: one(6),
        a: one(9),
    }
}

/// A one-texel image of `format` seen through a view of type `ty` (a cube's six faces, a
/// volume's one slice), made general and, given `clear`, cleared in `cb`.
fn make_hole(
    d: &Device,
    g: &Gpu,
    cb: vk::CommandBuffer,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    ty: vk::ImageViewType,
    clear: Option<vk::ClearColorValue>,
) -> Option<Hole> {
    let cube = matches!(ty, vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY);
    let layers = if cube { 6 } else { 1 };
    let ci = vk::ImageCreateInfo::default()
        .flags(if cube {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
        })
        .image_type(if ty == vk::ImageViewType::TYPE_3D {
            vk::ImageType::TYPE_3D
        } else {
            vk::ImageType::TYPE_2D
        })
        .format(format)
        .extent(vk::Extent3D {
            width: 1,
            height: 1,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(layers)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let sub = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: layers,
    };
    // SAFETY: objects are destroyed on each failure path or owned by `TexState`.
    unsafe {
        let image = d.create_image(&ci, None).ok()?;
        let req = d.get_image_memory_requirements(image);
        let memory = g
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
            d.destroy_image(image, None);
            return None;
        };
        let view = d.bind_image_memory(image, memory, 0).ok().and_then(|_| {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(ty)
                    .format(format)
                    .subresource_range(sub),
                None,
            )
            .ok()
        });
        let Some(view) = view else {
            d.free_memory(memory, None);
            d.destroy_image(image, None);
            return None;
        };
        let to_general = [vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(sub)];
        d.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &to_general,
        );
        if let Some(clear) = clear {
            d.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &clear, &[sub]);
        }
        Some(Hole {
            image,
            memory,
            view,
        })
    }
}

/// Set in the first word of the key of a sampled view of the stencil plane.
const STENCIL_KEY: u32 = 1 << 30;

/// `(most detailed mip, mip levels)` of a texture SRV description. Its union is 8-aligned (a
/// buffer view's first element is a u64), so the texture fields start at word 4 after a padding
/// word, each array's slice range (or a cube array's first face and cube count) in words 6-7:
/// the title's per-mip views of a 5-mip image are `{.., 0, mip, 1}` in words 3-5.
pub(super) fn srv_mips(w: &[u32; 10]) -> (u32, u32) {
    (w[4], w[5])
}

/// A sampled view with what picks its binding and the holes beside it.
#[derive(Clone, Copy)]
struct Sampled {
    view: vk::ImageView,
    ty: vk::ImageViewType,
    /// Held in an unsigned integer format (`sampled_class` 1): binding 5, else 0.
    uint: bool,
}

/// The sampled view of `t` that `desc` (a `D3D12_SHADER_RESOURCE_VIEW_DESC` as words; none: the
/// resource's own) describes, made on first use and cached on the image, with its type and
/// class.
fn texture_view(gpu: &Gpu, t: &mut TitleImage, desc: Option<[u32; 10]>) -> Option<Sampled> {
    let volume = t.desc.dimension == TEXTURE3D;
    let line = t.desc.dimension == TEXTURE1D;
    let all_mips = mip_count(&t.desc);
    let all_layers = if volume {
        1
    } else {
        u32::from(t.desc.depth_or_array_size).max(1)
    };
    let cube_ok =
        !volume && !line && all_layers % 6 == 0 && u64::from(t.desc.height) == t.desc.width;
    // (type, dxgi format, mapping, first mip, mips, first layer, layers)
    let (ty, dxgi, mapping, mip, mips, first, layers) = match desc {
        None => (
            if volume {
                vk::ImageViewType::TYPE_3D
            } else if all_layers > 1 {
                vk::ImageViewType::TYPE_2D_ARRAY
            } else {
                vk::ImageViewType::TYPE_2D
            },
            0,
            DEFAULT_MAPPING,
            0,
            u32::MAX,
            0,
            all_layers,
        ),
        Some(w) => {
            let (ty, first, layers) = match w[1] {
                // 1D views are 2D views of the one-row image (`image_dim`)
                2 => (vk::ImageViewType::TYPE_2D, 0, 1),
                3 => (vk::ImageViewType::TYPE_2D_ARRAY, w[6], w[7]),
                4 => (vk::ImageViewType::TYPE_2D, 0, 1),
                5 => (vk::ImageViewType::TYPE_2D_ARRAY, w[6], w[7]),
                8 => (vk::ImageViewType::TYPE_3D, 0, 1),
                9 => (vk::ImageViewType::CUBE, 0, 6),
                10 => (vk::ImageViewType::CUBE_ARRAY, w[6], w[7].saturating_mul(6)),
                d => {
                    log_once(format!("no texture view for view dimension {d}"));
                    return None;
                }
            };
            let is_line = matches!(w[1], 2 | 3);
            if (ty == vk::ImageViewType::TYPE_3D) != volume || is_line != line {
                log_once(format!("a view of dimension {} of {:?}", w[1], t.desc));
                return None;
            }
            if matches!(ty, vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY) && !cube_ok {
                log_once(format!("a cube view of {:?}", t.desc));
                return None;
            }
            let (mip, mips) = srv_mips(&w);
            (ty, w[0], w[2], mip, mips, first, layers)
        }
    };
    let mip = mip.min(all_mips - 1);
    let mips = if mips == 0 { u32::MAX } else { mips }.min(all_mips - mip);
    let first = first.min(all_layers - 1);
    let layers = layers.min(all_layers - first).max(1);
    let depth = t.info.aspect.contains(vk::ImageAspectFlags::DEPTH);
    // a view of the stencil plane reads it as unsigned integers (programs fetch it through an
    // integer image type, `bindless::STORAGE_CLASS_AT`)
    let stencil = t.info.aspect.contains(vk::ImageAspectFlags::STENCIL)
        && reads_stencil(t.desc.format, desc.as_ref());
    let emulated = super::format::emulates_rgb9e5(t.desc.format, t.desc.flags);
    if emulated && !matches!(dxgi, 0 | super::rgb9e5::DXGI) {
        log_once(format!(
            "no view in DXGI format {dxgi} of an R9G9B9E5 image held in half floats"
        ));
        return None;
    }
    let format = if depth || dxgi == 0 || emulated {
        t.info.format
    } else {
        match super::format::lookup(dxgi, 0)
            .filter(|f| f.format == t.info.format || !super::format::is_integer(f.format))
        {
            Some(FormatInfo { format, .. }) => format,
            // UINT/SINT views are not handled yet: sample as the resource's own format when
            // the texel sizes agree.
            None => {
                let same_size = crate::texture::format::format_info(dxgi)
                    .zip(crate::texture::format::format_info(t.desc.format))
                    .is_some_and(|(v, r)| v.element_bytes == r.element_bytes && v.block == r.block);
                if !same_size {
                    log_once(format!("no Vulkan format for a view in DXGI format {dxgi}"));
                    return None;
                }
                log_once(format!(
                    "no Vulkan format for a view in DXGI format {dxgi}: sampling it as the \
                     resource's format {}",
                    t.desc.format
                ));
                t.info.format
            }
        }
    };
    // an integer view is fetched through an integer image type (`sampled_class`)
    let uint = stencil || super::format::is_integer(format);
    let sampled = |view| Sampled { view, ty, uint };
    let mut swizzle = if stencil {
        stencil_components(mapping)
    } else {
        components(mapping)
    };
    if dxgi == 65 || (dxgi == 0 && t.desc.format == 65) {
        swizzle = super::format::a8_swizzle(swizzle);
    }
    if emulated || matches!(if dxgi == 0 { t.desc.format } else { dxgi }, 88 | 92 | 93) {
        swizzle = super::format::x8_swizzle(swizzle);
    }
    let key: TexKey = [
        ty.as_raw() as u32 | if stencil { STENCIL_KEY } else { 0 },
        format.as_raw() as u32,
        mip,
        mips,
        first,
        layers,
        swizzle.r.as_raw() as u32,
        swizzle.g.as_raw() as u32,
        swizzle.b.as_raw() as u32,
        swizzle.a.as_raw() as u32,
    ];
    if let Some(&v) = t.views.get(&key) {
        return Some(sampled(v));
    }
    // EXTENDED_USAGE images can include STORAGE unsupported by this sampled format.
    let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
    let ci = vk::ImageViewCreateInfo::default()
        .push_next(&mut usage)
        .image(t.image)
        .view_type(ty)
        .format(format)
        .components(swizzle)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: if stencil {
                vk::ImageAspectFlags::STENCIL
            } else if depth {
                vk::ImageAspectFlags::DEPTH
            } else {
                t.info.aspect
            },
            base_mip_level: mip,
            level_count: mips,
            base_array_layer: first,
            layer_count: layers,
        });
    // SAFETY: a valid image of ours; destroyed with it (`VkBackend::destroy`).
    match unsafe { gpu.device.create_image_view(&ci, None) } {
        Ok(v) => {
            t.views.insert(key, v);
            Some(sampled(v))
        }
        Err(e) => {
            log_once(format!("vkCreateImageView (sampled) for {:?}: {e}", t.desc));
            None
        }
    }
}

/// Set in the first word of the key of a storage view (a sampled one never has it).
const STORAGE_KEY: u32 = 1 << 31;

/// The storage view of `t` that `desc` (a `D3D12_UNORDERED_ACCESS_VIEW_DESC` as words: format,
/// dimension, then the mip slice, and the first slice and count of an array or of a 3D
/// image's depth; none: the resource's own) describes, made on first use and cached on the
/// image. One mip; a 3D view is the whole mip (a range of depth slices is not applied:
/// logged). None when the image has no storage usage or the format has no storage view.
fn storage_view(gpu: &Gpu, t: &mut TitleImage, desc: Option<[u32; 10]>) -> Option<vk::ImageView> {
    storage_view_of_format(gpu, t, desc, false)
}

/// The `R64_UINT` twin of the storage view of `t` that `desc` describes, for the 64-bit image
/// atomics (binding 3): only of an `R32G32_UINT` or `R32G32_SINT` view, the 64-bit typed
/// atomics of D3D12 running on those. Its usage is narrowed to `STORAGE` (the image's other
/// usages are not supported by `R64_UINT`). None for any other format.
fn atomic64_view(gpu: &Gpu, t: &mut TitleImage, desc: Option<[u32; 10]>) -> Option<vk::ImageView> {
    if !gpu.caps.image_int64 {
        return None;
    }
    storage_view_of_format(gpu, t, desc, true)
}

fn storage_view_of_format(
    gpu: &Gpu,
    t: &mut TitleImage,
    desc: Option<[u32; 10]>,
    wide: bool,
) -> Option<vk::ImageView> {
    let twin = t.twin.as_ref().map(|w| (w.image, w.format));
    if twin.is_none() && super::twin::wants_twin(t.info.aspect, t.desc.flags) {
        // made once a submission can read the view (`VkBackend::ensure_twin`)
        return None;
    }
    if !t.storage && twin.is_none() {
        let reason = if t.desc.flags & super::format::FLAG_UNORDERED == 0 {
            "the resource does not allow unordered access"
        } else if t.info.aspect != vk::ImageAspectFlags::COLOR {
            "depth/stencil images cannot have colour storage views"
        } else {
            "no supported storage format or image usage on this device"
        };
        log_once(format!(
            "no unordered access to {:?}: {reason} (image format {:?}, view DXGI {})",
            t.desc,
            t.info.format,
            desc.map_or(0, |w| w[0])
        ));
        return None;
    }
    let volume = t.desc.dimension == TEXTURE3D;
    let all_mips = mip_count(&t.desc);
    let all_layers = if volume {
        1
    } else {
        u32::from(t.desc.depth_or_array_size).max(1)
    };
    // (type, dxgi format, mip, first layer, layers)
    let (ty, dxgi, mip, first, layers) = match desc {
        None if volume => (vk::ImageViewType::TYPE_3D, 0, 0, 0, 1),
        None if all_layers > 1 => (vk::ImageViewType::TYPE_2D_ARRAY, 0, 0, 0, all_layers),
        None => (vk::ImageViewType::TYPE_2D, 0, 0, 0, 1),
        Some(w) => match w[1] {
            4 => (vk::ImageViewType::TYPE_2D, w[0], w[2], 0, 1),
            5 => (vk::ImageViewType::TYPE_2D_ARRAY, w[0], w[2], w[3], w[4]),
            8 => {
                let depth = (u32::from(t.desc.depth_or_array_size) >> w[2].min(31)).max(1);
                if w[3] != 0 || (w[4] != u32::MAX && w[4] < depth) {
                    log_once(format!(
                        "a 3D unordered access view of slices {}..+{} is the whole mip",
                        w[3], w[4]
                    ));
                }
                (vk::ImageViewType::TYPE_3D, w[0], w[2], 0, 1)
            }
            d => {
                log_once(format!("no unordered access view for view dimension {d}"));
                return None;
            }
        },
    };
    if (ty == vk::ImageViewType::TYPE_3D) != volume {
        log_once(format!(
            "an unordered access view of dimension {ty:?} of {:?}",
            t.desc
        ));
        return None;
    }
    if t.info.aspect != vk::ImageAspectFlags::COLOR && twin.is_none() {
        return None;
    }
    // the twin stands for the depth plane alone
    let plane = match desc {
        Some(w) if w[1] == 4 => w[3],
        Some(w) if w[1] == 5 => w[5],
        _ => 0,
    };
    if twin.is_some() && plane != 0 {
        log_once(format!(
            "no unordered access to plane {plane} of {:?}",
            t.desc
        ));
        return None;
    }
    let dxgi = match dxgi {
        d if !super::format::emulates_rgb9e5(t.desc.format, t.desc.flags) => d,
        0 | super::rgb9e5::DXGI => 0,
        d => {
            log_once(format!(
                "no storage view in DXGI format {d} of an R9G9B9E5 image held in half floats"
            ));
            return None;
        }
    };
    // images are MUTABLE_FORMAT: an sRGB view takes its UNORM twin (no storage in sRGB)
    let format = match dxgi {
        0 if twin.is_some() => twin.map_or(t.info.format, |w| w.1),
        0 => match super::pipeline::srgb_twin(t.desc.format).filter(|_| {
            matches!(
                t.info.format,
                vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
            )
        }) {
            Some(twin) => super::format::lookup(twin, 0)?.format,
            None => t.info.format,
        },
        d => {
            let d = match d {
                29 => 28,
                91 => 87,
                93 => 88,
                d => d,
            };
            match super::format::lookup(d, 0) {
                Some(f) => f.format,
                None => {
                    log_once(format!("no storage view in DXGI format {d}"));
                    return None;
                }
            }
        }
    };
    // an integer view is read and written through the integer-typed alias of binding 1 that
    // the numeric class in its record selects (`bindless::STORAGE_CLASS_AT`)
    if twin.is_some() && wide {
        return None;
    }
    // The console's 16-bit depth plane is held in 32-bit floats (`format::lookup`), and so is
    // its twin: the shaders declare float images without a format, so its `R16_UNORM` views
    // read and write the same values there.
    let format = match twin {
        Some((_, held)) if t.desc.format == CONSOLE_D16_S8 && format == vk::Format::R16_UNORM => {
            held
        }
        _ => format,
    };
    if twin.is_some_and(|w| w.1 != format) {
        log_once(format!(
            "no {format:?} unordered access view of the depth plane of {:?}",
            t.desc
        ));
        return None;
    }
    let format = if wide {
        if !matches!(format, vk::Format::R32G32_UINT | vk::Format::R32G32_SINT) {
            return None;
        }
        vk::Format::R64_UINT
    } else {
        format
    };
    if !wide && !gpu.storage_format(format) {
        log_once(format!("{format:?} cannot be a storage image"));
        return None;
    }
    let mip = mip.min(all_mips - 1);
    let first = first.min(all_layers - 1);
    let layers = layers.min(all_layers - first).max(1);
    let key: TexKey = [
        ty.as_raw() as u32 | STORAGE_KEY,
        format.as_raw() as u32,
        mip,
        1,
        first,
        layers,
        0,
        0,
        0,
        0,
    ];
    if let Some(&v) = t.views.get(&key) {
        return Some(v);
    }
    let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
    let ci = vk::ImageViewCreateInfo::default()
        .push_next(&mut usage)
        .image(twin.map_or(t.image, |w| w.0))
        .view_type(ty)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: mip,
            level_count: 1,
            base_array_layer: first,
            layer_count: layers,
        });
    // SAFETY: a valid image of ours; destroyed with it (`VkBackend::destroy`).
    match unsafe { gpu.device.create_image_view(&ci, None) } {
        Ok(v) => {
            t.views.insert(key, v);
            Some(v)
        }
        Err(e) => {
            log_once(format!(
                "vkCreateImageView (storage{}) for {:?}: {e}",
                if wide { ", 64-bit" } else { "" },
                t.desc
            ));
            None
        }
    }
}

/// Uploads the host memory of `t` when it is the host's and its hash changed (once in each
/// submission): true when a copy was recorded.
fn upload(
    gpu: &Gpu,
    d: &Device,
    cb: vk::CommandBuffer,
    t: &mut TitleImage,
    stats: &mut super::ReplayStats,
    tex: &mut TexState,
) -> bool {
    let submission = tex.submission;
    if t.gpu_owned || t.seen == submission {
        return false;
    }
    if tex.capped && tex.staged >= tex.cap.unwrap_or(UPLOAD_CAP) {
        tex.more = true;
        return false;
    }
    t.seen = submission;
    profile::count(Count::Looked, 1);
    let Some(layout) = &t.layout else {
        return false;
    };
    if layout.planes.len() != 1 || t.info.aspect != vk::ImageAspectFlags::COLOR {
        log_once(format!(
            "no upload of a planar or depth texture ({:?})",
            t.desc
        ));
        return false;
    }
    let (at, size) = (t.address as usize, layout.size as usize);
    let tw = profile::exec_timer(Exec::WatchNs);
    // Held until the bytes are hashed and detiled: a title thread freeing or decommitting them
    // meanwhile waits for it instead of pulling the pages from under the read.
    let Some(_pinned) = table::pin_committed(at, size) else {
        log_once(format!(
            "texture memory {at:#x} (+{size:#x}) is not committed: not uploaded"
        ));
        return false;
    };
    super::capture::note(at as u64, size as u64);
    // pages not written since the last look: the hash would be the same
    let watched = super::watch::is_watched((at, at + size))
        || table::committed_run(at).is_some_and(super::watch::watch);
    if watched
        && super::watch::written((at, at + size), &mut t.watched) == Some(false)
        && t.uploaded.is_some()
    {
        drop(tw);
        stats.watch_skips += 1;
        profile::count(Count::Skipped, 1);
        return false;
    }
    // Only pool pages the title never wrote: the range reads as zeros, and stays zeros until
    // a write gives one of its slots data (aliased pool pages are never "unchanged" for the
    // watch, so this is the check that spares hashing them at each submission).
    let holes = crate::xmem::all_holes(at, size);
    if holes && t.uploaded == Some(holes_hash(size)) {
        drop(tw);
        stats.hole_skips += 1;
        profile::count(Count::Skipped, 1);
        return false;
    }
    drop(tw);
    let _step = profile::step(profile::Step::Upload);
    let th = profile::start();
    let t0 = std::time::Instant::now();
    // Hashed without copying: a hole page hashes as the zeros it reads as, fed page by page, so
    // telling whether the range changed never allocates its size. The copy is made only when
    // the hash differs and the range is uploaded.
    let pages = crate::xmem::holes_of(at, size);
    let any_holes = pages.as_ref().is_some_and(|p| p.iter().any(|&h| h));
    let hash = if holes {
        holes_hash(size)
    } else {
        super::replay::ABSENT_HASHED.fetch_add(
            super::replay::absent_bytes(at, size),
            std::sync::atomic::Ordering::Relaxed,
        );
        match &pages {
            // SAFETY: the range lies in committed, readable pages of the memory table, pinned so.
            Some(p) if any_holes => {
                let mut h = Hasher64::new();
                let zeros = [0u8; crate::xmem::PHYSICAL_PAGE];
                let first = at & !(crate::xmem::PHYSICAL_PAGE - 1);
                for (i, &hole) in p.iter().enumerate() {
                    let page = first + i * crate::xmem::PHYSICAL_PAGE;
                    let (from, to) = (
                        page.max(at),
                        (page + crate::xmem::PHYSICAL_PAGE).min(at + size),
                    );
                    if hole {
                        h.update(&zeros[..to - from]);
                    } else {
                        // SAFETY: a page of the range that is not a hole.
                        h.update(unsafe {
                            std::slice::from_raw_parts(from as *const u8, to - from)
                        });
                    }
                }
                h.finish()
            }
            // SAFETY: as above.
            _ => hash64(unsafe { std::slice::from_raw_parts(at as *const u8, size) }),
        }
    };
    stats.hashed += size as u64;
    profile::count(Count::Hashed, size as u64);
    profile::stop(Phase::Hash, th);
    if t.uploaded == Some(hash) {
        profile::exec_since(Exec::UploadNs, t0);
        return false;
    }
    // The range changed and is uploaded: a hole page must read as zeros without being read (a
    // read would make the pool allocate it), so the copy is made only now, and only when a page
    // of the range is a hole.
    // SAFETY: as above.
    let gathered = if any_holes && !holes {
        Some(unsafe { crate::xmem::copy_skipping_holes(at, size) }.expect("a hole in the range"))
    } else {
        None
    };
    // SAFETY: as above.
    let data = gathered
        .as_deref()
        .unwrap_or_else(|| unsafe { std::slice::from_raw_parts(at as *const u8, size) });
    let tu = profile::start();
    let volume = t.desc.dimension == TEXTURE3D;
    let layers = if volume {
        1
    } else {
        u32::from(t.desc.depth_or_array_size).max(1)
    };
    let plane = &layout.planes[0];
    let e = plane.element_bytes as usize;
    // R9G9B9E5 held in half floats: each texel takes twice its bytes in the image
    let emulated = super::format::emulates_rgb9e5(t.desc.format, t.desc.flags);
    let grow = if emulated { 2 } else { 1 };
    // where each subresource goes in the staging memory
    let mut parts = Vec::new();
    let mut total = 0usize;
    for layer in 0..layers {
        for mip in 0..layout.mip_levels {
            let m = &plane.mips[mip as usize];
            let (row, rows) = (m.width as usize * e, m.height as usize);
            let depth = if volume {
                (u32::from(t.desc.depth_or_array_size) >> mip).max(1)
            } else {
                1
            };
            let slice = row * rows;
            let offset = total.next_multiple_of(16);
            total = offset + slice * depth as usize * grow;
            parts.push((layer, mip, offset, row, slice, depth));
        }
    }
    // detiled straight into the mapped staging buffer
    let (buffer, base, dst) = match tex.ring.alloc(gpu, total, UPLOAD_CAP) {
        Ok(x) => x,
        Err(err) => {
            log_once(format!("staging of a texture upload failed: {err}"));
            return false;
        }
    };
    let mut regions = Vec::new();
    for (layer, mip, offset, row, slice, depth) in parts {
        let sub = mip + layer * layout.mip_levels;
        let len = slice * depth as usize;
        let out = &mut dst[offset..offset + len * grow];
        // an all-holes range reads as zeros and is not read (a read would allocate pool pages):
        // the staging is zeroed straight, no copy of the range is made
        if holes {
            out.fill(0);
        } else if emulated {
            // the packed texels go through the heap one depth slice at a time, not as a full
            // copy of the subresource: the mapped staging memory is not read back
            let mut packed = vec![0u8; slice];
            for z in 0..depth {
                if let Err(err) = detile_slice(layout, 0, sub, t.address, data, &mut packed, row, z)
                {
                    log_once(format!("cannot detile {:?}: {err}", t.desc));
                    tex.ring.rollback(total);
                    return false;
                }
                super::rgb9e5::expand(&packed, &mut out[z as usize * slice * 2..]);
            }
        } else if let Err(err) = detile(layout, 0, sub, t.address, data, out, (row, slice)) {
            log_once(format!("cannot detile {:?}: {err}", t.desc));
            tex.ring.rollback(total);
            return false;
        }
        regions.push(vk::BufferImageCopy {
            buffer_offset: base + offset as u64,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: mip,
                base_array_layer: layer,
                layer_count: 1,
            },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D {
                width: super::replay::mip_size(t.desc.width as u32, mip),
                height: super::replay::mip_size(t.desc.height, mip),
                depth,
            },
        });
    }
    tex.staged += total as u64;
    let cause = match (t.uploaded.is_some(), t.reborn) {
        (true, _) => Exec::UploadsChanged,
        (false, true) => {
            profile::exec_add(Exec::RebornBytes, total as u64);
            Exec::UploadsReborn
        }
        (false, false) => Exec::UploadsNew,
    };
    profile::exec_add(cause, 1);
    // SAFETY: `cb` is recording outside a rendering instance; the staging buffer lives until
    // the submission is done; the image is in GENERAL.
    unsafe { d.cmd_copy_buffer_to_image(cb, buffer, t.image, vk::ImageLayout::GENERAL, &regions) };
    tex.recorded = true;
    t.uploaded = Some(hash);
    t.uploads += 1;
    stats.uploads += 1;
    profile::count(Count::Uploads, 1);
    profile::stop(Phase::Upload, tu);
    profile::exec_add(Exec::Uploads, 1);
    profile::exec_add(Exec::UploadBytes, total as u64);
    profile::exec_since(Exec::UploadNs, t0);
    true
}

pub(super) fn placed_desc(words: &[u32; 14]) -> ResourceDesc {
    // SAFETY: `ResourceDesc` is 56 bytes of integers (the words are its console form).
    unsafe { std::ptr::read_unaligned(words.as_ptr().cast::<ResourceDesc>()) }
}

/// Queues the descriptors of every placed view at `address` to be written again.
fn rewrite_placed_at(
    by_placed: &BTreeMap<PlacedKey, Vec<u32>>,
    rewrite: &mut HashSet<u32>,
    address: u64,
) {
    for (_, indices) in by_placed.range((address, [0; 14])..=(address, [u32::MAX; 14])) {
        rewrite.extend(indices.iter().copied());
    }
}

/// Whether a placed view of `placed` can read the image of `written`: the same shape and
/// texel size. The view's own flags say nothing about who writes the memory.
fn same_texels(placed: &ResourceDesc, written: &ResourceDesc) -> bool {
    let shape = |d: &ResourceDesc| {
        (
            d.dimension,
            d.width,
            d.height,
            d.depth_or_array_size,
            mip_count(d),
        )
    };
    let texel = |d: &ResourceDesc| {
        crate::texture::format::format_info(d.format).map(|f| (f.element_bytes, f.block))
    };
    shape(placed) == shape(written) && texel(placed).is_some() && texel(placed) == texel(written)
}

impl<'g> VkBackend<'g> {
    /// Ensures the image of `res` exists and holds the host memory's current content when the
    /// host owns it; records no barrier. True when a copy was recorded.
    fn host_upload(&mut self, d: &Device, cb: vk::CommandBuffer, res: usize) -> bool {
        // a view of a resource the title released stays in the registry
        profile::count(Count::Visited, 1);
        // a depth image with a twin is the GPU's: nothing to upload, and taking it here would
        // copy its planes in every submission
        if self.has_twin(res) {
            return false;
        }
        let ti = profile::start();
        let ready = info_of_checked(res as *mut _).is_some() && self.image(d, cb, res).is_some();
        profile::stop(Phase::Image, ti);
        if !ready {
            return false;
        }
        let Some(Some(mut t)) = self.images.remove(&res) else {
            return false;
        };
        let did = upload(self.gpu, d, cb, &mut t, &mut self.stats, &mut self.tex);
        self.images.insert(res, Some(t));
        did
    }

    /// As `host_upload`, then a barrier: for the source of a copy.
    pub(super) fn host_to_image(&mut self, d: &Device, cb: vk::CommandBuffer, res: usize) {
        if self.host_upload(d, cb, res) {
            global_barrier(d, cb);
        }
    }

    fn add_placed(&mut self, key: PlacedKey, t: &TitleImage) {
        debug_assert!(!self.placed.contains_key(&key));
        self.tex
            .placed_spans
            .insert(key, t.layout.as_ref().map_or(1, |l| l.size));
        self.stats.placed += 1;
        self.stats.placed_bytes += t.size;
    }

    fn remove_placed(&mut self, key: PlacedKey) -> Option<TitleImage> {
        let t = self.placed.remove(&key)??;
        self.tex.placed_spans.ends.remove(&key);
        self.stats.placed -= 1;
        self.stats.placed_bytes -= t.size;
        Some(t)
    }

    /// The image of a placed view, made at its first use; None when it has none.
    fn placed_image(&mut self, d: &Device, cb: vk::CommandBuffer, key: PlacedKey) -> bool {
        let (submission, frames) = (self.tex.submission, self.frames);
        if let Some(t) = self.placed.get_mut(&key) {
            if let Some(t) = t {
                (t.touched, t.frame) = (submission, frames);
            }
            return t.is_some();
        }
        let desc = placed_desc(&key.1);
        let made = self.make_image(d, cb, desc, key.0);
        if let Some(t) = &made {
            self.add_placed(key, t);
            let _t = profile::exec_timer(Exec::OverlapNs);
            let size = t.layout.as_ref().map_or(1, |l| l.size);
            let (a, b) = (key.0, key.0.saturating_add(size));
            let overlaps = self.images.values().flatten().any(|g| {
                let end = g
                    .address
                    .saturating_add(g.layout.as_ref().map_or(1, |l| l.size));
                g.gpu_owned && g.address < b && a < end
            });
            if overlaps {
                log_once(format!(
                    "a placed view at {a:#x} overlaps an image the GPU wrote: not merged"
                ));
            }
        }
        let ok = made.is_some();
        // no room in this submission: made again when a later one reads it
        if ok || self.full_at != Some(submission) {
            self.placed.insert(key, made);
        }
        ok
    }

    fn placed_upload(&mut self, d: &Device, cb: vk::CommandBuffer, key: PlacedKey) -> bool {
        if !self.placed_image(d, cb, key) {
            return false;
        }
        let Some(Some(t)) = self.placed.get_mut(&key) else {
            return false;
        };
        let did = upload(self.gpu, d, cb, t, &mut self.stats, &mut self.tex);
        // title memory that changed since the first upload is newer than what the GPU wrote
        if did && t.uploads > 1 {
            self.tex.forget_written_at(key.0);
        }
        did
    }

    /// Start of a submission: frees what was made for the resources the title released since
    /// the last one. Their images and views go, and the entries that named them are classified
    /// again from the registry (a hole now, or a texture when a new resource sits at the same
    /// address); their descriptors are written again.
    pub(super) fn reap(&mut self) {
        let released = take_released();
        if released.is_empty() {
            return;
        }
        self.stats.released += released.len() as u64;
        let gone: HashSet<usize> = released.iter().copied().collect();
        let mut dropped = false;
        for &res in &released {
            self.tex.forget_written(res);
            if let Some(Some(t)) = self.images.remove(&res) {
                self.draw.forget_image(res);
                // SAFETY: the GPU is idle between submissions.
                unsafe { self.destroy(t) };
            } else {
                self.images.remove(&res);
            }
            dropped |= self.tex.source_set.remove(&res);
        }
        if dropped {
            self.tex.sources.retain(|r| !gone.contains(r));
        }
        for &res in &released {
            let Some(indices) = self.tex.by_res.remove(&res) else {
                continue;
            };
            let mut kept = Vec::new();
            for i in indices {
                let entry = view_at(i as usize).map_or(Entry::Hole, |v| self.classify(&v));
                if let Entry::Texture { res: r, .. } | Entry::Storage { res: r, .. } = &entry {
                    // a live resource at the same address
                    if self.tex.source_set.insert(*r) {
                        self.tex.sources.push(*r);
                    }
                    kept.push(i);
                }
                self.tex.entries[i as usize] = entry;
                self.tex.rewrite.insert(i);
            }
            if !kept.is_empty() {
                self.tex.by_res.insert(res, kept);
            }
        }
    }

    /// A whole-heap shader of this submission can sample any image in its descriptors: the
    /// extras are marked used by it, so that none is destroyed while its draws are recorded.
    pub(super) fn hold_extras(&mut self) {
        self.tex.extras_held = self.tex.submission;
    }

    /// The host-owned images used neither by the current submission nor by an earlier one of
    /// the current frame (they would be made again before it ends): what can be freed to make
    /// room, those no table named first, then the least recently used.
    pub(super) fn eviction_order(&self) -> Vec<Victim> {
        let (now, frame) = (self.tex.submission, self.frames);
        // An extra becomes an ordinary image as soon as a table touches it and sets
        // both frame and touched. Only consult the shared stamp while it is an extra.
        let touched = |t: &TitleImage| {
            if t.frame == NEVER {
                self.tex.extras_held
            } else {
                t.touched
            }
        };
        let free = |t: &TitleImage| {
            !t.gpu_owned
                && touched(t) < now
                && (t.frame != frame || now - touched(t) > FRAME_SUBMISSIONS)
        };
        let mut v: Vec<((bool, u64), Victim)> = Vec::new();
        for (res, t) in &self.images {
            if let Some(t) = t.as_ref().filter(|t| free(t)) {
                v.push(((t.frame != NEVER, touched(t)), Victim::Image(*res)));
            }
        }
        for (key, t) in &self.placed {
            if let Some(t) = t.as_ref().filter(|t| free(t)) {
                v.push(((t.frame != NEVER, touched(t)), Victim::Placed(*key)));
            }
        }
        v.sort_by_key(|(order, _)| *order);
        v.into_iter().map(|(_, victim)| victim).collect()
    }

    /// Frees an image of the host's: it is made again, and uploaded again, when next used, and
    /// the descriptors that held its views are written again (holes until then).
    pub(super) fn evict(&mut self, victim: Victim) {
        self.stats.evictions += 1;
        profile::exec_add(Exec::Evictions, 1);
        match victim {
            Victim::Image(res) => {
                if let Some(Some(t)) = self.images.remove(&res) {
                    profile::exec_add(Exec::EvictBytes, t.size);
                    self.note_evicted(t.address);
                    self.draw.forget_image(res);
                    // SAFETY: the GPU is idle between submissions, and the image was not used
                    // by the recording one (`eviction_order`).
                    unsafe { self.destroy(t) };
                }
                self.tex.rewrite_res(res);
            }
            Victim::Placed(key) => {
                if let Some(t) = self.remove_placed(key) {
                    profile::exec_add(Exec::EvictBytes, t.size);
                    self.note_evicted(t.address);
                    // SAFETY: as above.
                    unsafe { self.destroy(t) };
                }
                if let Some(v) = self.tex.by_placed.get(&key) {
                    self.tex.rewrite.extend(v.iter().copied());
                }
            }
        }
    }

    /// Frees the host-owned placed images whose memory the title decommitted, released, freed
    /// or mapped anew since the last submission (`changed`): their pages are gone or hold
    /// other data, and the image would keep device memory for nothing. Made and uploaded again
    /// when a view names them again. Images the GPU wrote stay.
    pub(super) fn drop_placed_over(&mut self, changed: &[(usize, usize)]) {
        if changed.is_empty() || self.placed.is_empty() {
            return;
        }
        let mut gone = HashSet::default();
        for &(at, len) in changed {
            gone.extend(self.tex.placed_spans.over(at, len));
        }
        for key in gone {
            if matches!(self.placed.get(&key), Some(Some(t)) if t.gpu_owned) {
                continue;
            }
            if let Some(t) = self.remove_placed(key) {
                // SAFETY: the GPU is idle between submissions.
                unsafe { self.destroy(t) };
            }
            self.stats.released += 1;
            if let Some(v) = self.tex.by_placed.get(&key) {
                self.tex.rewrite.extend(v.iter().copied());
            }
        }
    }

    /// The 1x1 neutral grey RGBA8 view every index that is not a texture holds (`storage`: the one of
    /// binding 1, a storage image of its own, since shaders may write to it).
    fn hole(&mut self, d: &Device, cb: vk::CommandBuffer, storage: bool) -> Option<vk::ImageView> {
        self.hole_of(d, cb, storage, false)
    }

    /// `hole`, or (`wide`) the 1x1 `R64_UINT` storage image of binding 3's holes, never the
    /// RGBA8 one (None when the device takes no 64-bit image atomics).
    fn hole_of(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        storage: bool,
        wide: bool,
    ) -> Option<vk::ImageView> {
        if wide && !self.gpu.caps.image_int64 {
            return None;
        }
        if let Some(h) = if wide {
            &self.tex.hole_atomic64
        } else if storage {
            &self.tex.hole_storage
        } else {
            &self.tex.hole
        } {
            return Some(h.view);
        }
        let (format, usage) = if wide {
            (vk::Format::R64_UINT, vk::ImageUsageFlags::STORAGE)
        } else if storage {
            (
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST,
            )
        } else {
            (
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            )
        };
        // a sampled hole is neutral grey, opaque: a material read from an absent texture
        // keeps its alpha and its colour range; storage holes stay zero
        let clear = (!wide).then_some(vk::ClearColorValue {
            float32: if storage { [0.0; 4] } else { NEUTRAL },
        });
        let made = make_hole(
            d,
            self.gpu,
            cb,
            format,
            usage,
            vk::ImageViewType::TYPE_2D,
            clear,
        )?;
        self.tex.recorded = true;
        let view = made.view;
        if wide {
            self.tex.hole_atomic64 = Some(made);
        } else if storage {
            self.tex.hole_storage = Some(made);
        } else {
            self.tex.hole = Some(made);
        }
        Some(view)
    }

    /// The sampled hole of view type `ty` and class `uint` (unsigned integer, else float):
    /// zero texels, or `hole`'s neutral grey (2D: `hole` itself).
    fn sampled_hole(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        uint: bool,
        ty: vk::ImageViewType,
    ) -> Option<vk::ImageView> {
        if !uint && ty == vk::ImageViewType::TYPE_2D {
            return self.hole(d, cb, false);
        }
        let key = (uint, ty.as_raw());
        if let Some(h) = self.tex.sampled_holes.get(&key) {
            return Some(h.view);
        }
        let (format, clear) = if uint {
            (
                vk::Format::R8_UINT,
                vk::ClearColorValue {
                    uint32: [0, 0, 0, 1],
                },
            )
        } else {
            (
                vk::Format::R8G8B8A8_UNORM,
                vk::ClearColorValue { float32: NEUTRAL },
            )
        };
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let made = make_hole(d, self.gpu, cb, format, usage, ty, Some(clear))?;
        self.tex.recorded = true;
        let view = made.view;
        self.tex.sampled_holes.insert(key, made);
        Some(view)
    }

    /// The entry a registry view comes to.
    fn classify(&self, v: &View) -> Entry {
        match v {
            View::Shader(res, desc) => match info_of_checked(*res as *mut _) {
                Some((rd, _)) if matches!(rd.dimension, TEXTURE1D | TEXTURE2D | TEXTURE3D) => {
                    Entry::Texture {
                        res: *res,
                        desc: *desc,
                    }
                }
                _ => Entry::Hole,
            },
            View::Unordered(res, _, desc) => match info_of_checked(*res as *mut _) {
                Some((rd, _)) if rd.dimension == TEXTURE2D || rd.dimension == TEXTURE3D => {
                    Entry::Storage {
                        res: *res,
                        desc: *desc,
                    }
                }
                _ => Entry::Hole,
            },
            View::Placed(false, rd, vd) => {
                let desc = placed_desc(rd);
                let address = u64::from(vd[10]) | u64::from(vd[11]) << 32;
                if address == 0 || !matches!(desc.dimension, TEXTURE1D | TEXTURE2D | TEXTURE3D) {
                    return Entry::Hole;
                }
                let mut w = [0u32; 10];
                w.copy_from_slice(&vd[..10]);
                Entry::Placed {
                    key: (address, *rd),
                    desc: (w[1] != 0).then_some(w),
                }
            }
            View::Sampler(_) | View::ConsoleSampler(_) => {
                Spec::of_view(v).map_or(Entry::Hole, Entry::Sampler)
            }
            _ => Entry::Hole,
        }
    }

    /// The view of the texture or placed image registry index `i` names, when its image is
    /// resident.
    fn view_of(&mut self, i: usize) -> Option<vk::ImageView> {
        self.sampled_of(i).map(|s| s.view)
    }

    /// `view_of` with the view's type and class.
    fn sampled_of(&mut self, i: usize) -> Option<Sampled> {
        match self.tex.entries.get(i)?.clone() {
            Entry::Texture { res, desc } => match self.images.get_mut(&res) {
                Some(Some(t)) => texture_view(self.gpu, t, desc),
                _ => None,
            },
            Entry::Placed { key, desc } => {
                if let Some(s) = self.written_view(key, desc) {
                    return Some(s);
                }
                match self.placed.get_mut(&key) {
                    Some(Some(t)) => texture_view(self.gpu, t, desc),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The view `desc` of placed view `key` on the image the GPU wrote at its address, when
    /// both describe the same texels (heaps alias memory between resources; the title also
    /// writes a texture as integers and reads it in a packed format).
    fn written_view(&mut self, key: PlacedKey, desc: Option<[u32; 10]>) -> Option<Sampled> {
        let res = *self.tex.written_at.get(&key.0)?;
        let placed = placed_desc(&key.1);
        let mut words = desc?;
        if words[0] == 0 {
            words[0] = placed.format;
        }
        let t = self.images.get_mut(&res)?.as_mut()?;
        if !t.gpu_owned || t.address != key.0 || !same_texels(&placed, &t.desc) {
            return None;
        }
        texture_view(self.gpu, t, Some(words))
    }

    /// The storage view registry index `i` names, when it is an unordered access view of a
    /// resident texture.
    fn storage_view_of(&mut self, i: usize) -> Option<vk::ImageView> {
        match self.tex.entries.get(i)?.clone() {
            Entry::Storage { res, desc } => match self.images.get_mut(&res) {
                Some(Some(t)) => storage_view(self.gpu, t, desc),
                _ => None,
            },
            _ => None,
        }
    }

    /// The `R64_UINT` twin of `storage_view_of` (binding 3).
    fn atomic64_view_of(&mut self, i: usize) -> Option<vk::ImageView> {
        match self.tex.entries.get(i)?.clone() {
            Entry::Storage { res, desc } => match self.images.get_mut(&res) {
                Some(Some(t)) => atomic64_view(self.gpu, t, desc),
                _ => None,
            },
            _ => None,
        }
    }

    /// Frees the least recently used host images that this submission does not read until
    /// images and pooled indirect scratch fit the budget (`Gpu::image_budget`).
    fn trim(&mut self) {
        #[cfg(test)]
        let budget = self.trim_budget.unwrap_or_else(|| self.gpu.image_budget());
        #[cfg(not(test))]
        let budget = self.gpu.image_budget();
        let mut live = self.image_live.saturating_add(self.scratch_bytes());
        if live <= budget {
            return;
        }
        for victim in self.eviction_order() {
            let freed = match &victim {
                Victim::Image(r) => self.images.get(r),
                Victim::Placed(k) => self.placed.get(k),
            }
            .and_then(|t| t.as_ref())
            .map_or(0, |t| t.size);
            self.evict(victim);
            live = live.saturating_sub(freed);
            if live <= budget {
                break;
            }
        }
    }

    /// The rank of registry index `i` among the extras: the textures the GPU does not write
    /// first, each class by its texel count, the others (holes, samplers) last.
    fn extra_order(&self, i: u32) -> u64 {
        let rank = |d: &ResourceDesc| {
            let texels = d.width * u64::from(d.height) * u64::from(d.depth_or_array_size.max(1));
            (u64::from(d.flags & super::replay::GPU_WRITABLE != 0) << 62) | (texels & !(3 << 62))
        };
        match self.tex.entries.get(i as usize) {
            Some(Entry::Placed { key, .. }) => rank(&placed_desc(&key.1)),
            Some(&Entry::Texture { res, .. }) => {
                info_of_checked(res as *mut _).map_or(u64::MAX, |(d, _)| rank(&d))
            }
            _ => u64::MAX,
        }
    }

    /// What a whole-heap shader can read among the registry indices `indices`: the resident
    /// textures are uploaded again when the host changed them, and the others get an image
    /// while there is room under `extra_budget`, until `EXTRA_UPLOAD` bytes are staged.
    /// Nothing is evicted for them, none is marked used (they are the first to go when a
    /// table names something else) and what the GPU can write is made too: an unordered or
    /// target view in a heap says nothing about a write. True when a copy was recorded.
    ///
    /// When the staging cap of a sync pass stops an upload, `extras_left` is set and the next
    /// pass `resume`s the round: it uploads what the round made and makes nothing new (an image
    /// made but never uploaded holds no texels of the title).
    pub(super) fn fill_extras(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        indices: &[u32],
        resume: bool,
    ) -> bool {
        let start = self.tex.staged;
        let mut uploaded = false;
        let mut done = HashSet::default();
        let mut done_placed = HashSet::default();
        let more = std::mem::take(&mut self.tex.more);
        self.extra = true;
        self.extra_full = false;
        // The room is the device's, not the heap's: what the title writes the least and what is
        // smallest comes first, so that the most textures a shader may name are in before it
        // is full (`extra_order`).
        let saved = self
            .tex
            .pending_extras
            .take()
            .filter(|p| resume && p.submission == self.tex.submission && p.indices == indices);
        let (order, start_at) = if let Some(p) = saved {
            (p.order, p.next)
        } else {
            #[cfg(test)]
            {
                self.tex.extras_sorted += indices.len();
            }
            let mut order: Vec<(u64, u32)> =
                indices.iter().map(|&i| (self.extra_order(i), i)).collect();
            order.sort_by_key(|&(k, _)| k);
            (order, 0)
        };
        let mut next = None;
        for (at, &(_, i)) in order.iter().enumerate().skip(start_at) {
            if self.tex.wanted.contains(&i) {
                continue;
            }
            let room = !resume
                && !self.extra_full
                && (super::restore::replay_mode() || self.tex.staged - start < EXTRA_UPLOAD);
            match self.tex.entries.get(i as usize) {
                Some(&Entry::Texture { res, .. }) if done.insert(res) => {
                    let Some((desc, address)) = info_of_checked(res as *mut _) else {
                        continue;
                    };
                    let mut t = match self.images.remove(&res) {
                        Some(Some(t)) if t.desc == desc => t,
                        // a stale image is left to `image`, which replaces it
                        Some(Some(old)) => {
                            self.images.insert(res, Some(old));
                            continue;
                        }
                        _ => {
                            let made = room
                                .then(|| self.make_image(d, cb, desc, address))
                                .flatten();
                            let Some(t) = made else {
                                continue;
                            };
                            self.tex.rewrite_res(res);
                            if self.tex.source_set.insert(res) {
                                self.tex.sources.push(res);
                            }
                            t
                        }
                    };
                    uploaded |= upload(self.gpu, d, cb, &mut t, &mut self.stats, &mut self.tex);
                    self.images.insert(res, Some(t));
                }
                Some(&Entry::Placed { key, .. }) if done_placed.insert(key) => {
                    let mut t = match self.placed.remove(&key) {
                        Some(Some(t)) => t,
                        // no image can be made of it
                        Some(None) => {
                            self.placed.insert(key, None);
                            continue;
                        }
                        None => {
                            let desc = placed_desc(&key.1);
                            let made = room.then(|| self.make_image(d, cb, desc, key.0)).flatten();
                            let Some(t) = made else {
                                continue;
                            };
                            self.add_placed(key, &t);
                            if let Some(v) = self.tex.by_placed.get(&key) {
                                self.tex.rewrite.extend(v.iter().copied());
                            }
                            t
                        }
                    };
                    uploaded |= upload(self.gpu, d, cb, &mut t, &mut self.stats, &mut self.tex);
                    self.placed.insert(key, Some(t));
                }
                _ => {}
            }
            if self.tex.more {
                // Initial pass still creates every image that fits. A resumed pass
                // only uploads, so it can stop at the first deferred texture.
                next.get_or_insert(at);
                if resume {
                    break;
                }
            }
        }
        if let Some(next) = next {
            self.tex.pending_extras = Some(PendingExtras {
                submission: self.tex.submission,
                indices: indices.to_vec(),
                order,
                next,
            });
        }
        self.extra = false;
        self.tex.extras_left = self.tex.more;
        self.tex.more |= more;
        uploaded
    }

    /// The `fill_extras` round of a sync pass when `guess` (what the whole-heap shaders may
    /// read is made without their report): once a frame, and in the next passes of the same
    /// sync while the staging cap leaves some of its uploads for later.
    fn extras_round(&mut self, d: &Device, cb: vk::CommandBuffer, guess: bool) {
        if !guess || self.tex.whole.is_empty() {
            return;
        }
        let due = self
            .tex
            .extras_at
            .is_none_or(|(f, s)| f != self.frames || self.tex.submission - s >= FRAME_SUBMISSIONS);
        let resume = !due && self.tex.extras_left;
        if due || resume {
            if due {
                self.tex.extras_at = Some((self.frames, self.tex.submission));
            }
            let cached = self
                .tex
                .pending_extras
                .as_ref()
                .filter(|p| resume && p.submission == self.tex.submission);
            if cached.is_none() {
                self.tex.heap_cursors.clear();
            }
            let clean =
                super::residency::heaps_unchanged(&self.tex.whole, &mut self.tex.heap_cursors);
            let indices = if let Some(p) = cached.filter(|_| clean) {
                p.indices.clone()
            } else {
                #[cfg(test)]
                {
                    self.tex.heaps_scanned += 1;
                }
                super::residency::heap_indices(&self.tex.whole)
            };
            if self.fill_extras(d, cb, &indices, resume) {
                global_barrier(d, cb);
            }
        }
        self.hold_extras();
    }

    /// Records the registry indices the whole-heap shaders of the last submission sampled
    /// (`indices`, from the feedback buffer) as sampled in this frame.
    pub(super) fn note_sampled(&mut self, indices: &[u32]) {
        let frames = self.frames;
        self.tex
            .sampled
            .extend(indices.iter().map(|&i| (i, frames)));
        self.tex.sampled.retain(|_, f| *f + KEEP >= frames);
    }

    /// With whole-heap shaders in the submission, the textures they sampled in the last `KEEP`
    /// frames join `wanted`: they get their image like those a root table names, within the
    /// budget, and the others are evicted for them in least recently used order. Returns the
    /// indices only the feedback wants that have no view yet (for `viewed`).
    pub(super) fn want_sampled(&mut self) -> Vec<u32> {
        let frames = self.frames;
        self.tex.sampled.retain(|_, f| *f + KEEP >= frames);
        let lazy = self
            .tex
            .sampled
            .keys()
            .copied()
            .filter(|i| !self.tex.wanted.contains(i) && !self.has_view(*i))
            .collect();
        for &i in self.tex.sampled.keys() {
            self.tex.wanted.insert(i);
        }
        lazy
    }

    /// Whether the descriptor of registry index `i` holds a view (sampled or storage).
    fn has_view(&self, i: u32) -> bool {
        let i = i as usize;
        [&self.tex.bound, &self.tex.bound1]
            .iter()
            .any(|b| b.get(i).is_some_and(|v| *v != vk::ImageView::null()))
    }

    /// How many of `indices` have a view now.
    pub(super) fn viewed(&self, indices: &[u32]) -> usize {
        indices.iter().filter(|&&i| self.has_view(i)).count()
    }

    /// The first step of a submission with draws: see the module documentation.
    pub(super) fn sync_textures(&mut self, d: &Device, cb: vk::CommandBuffer) {
        let Some(count) = self.draw.bindless().map(|b| b.count as usize) else {
            return;
        };
        let prep = profile::exec_timer(Exec::PrepNs);
        // 1. the registry indices that got a view or lost theirs since the last time
        let changed = self.tex.changes.get_or_insert_with(Consumer::new).changes();
        if let Some(&(last, _)) = changed.last() {
            self.tex.pending_extras = None;
            let n = last as usize + 1;
            if self.tex.entries.len() < n {
                self.tex.entries.resize(n, Entry::Hole);
                self.tex.bound.resize(n, vk::ImageView::null());
                self.tex.bound1.resize(n, vk::ImageView::null());
                self.tex.bound3.resize(n, vk::ImageView::null());
            }
        }
        for (index, v) in changed {
            self.tex.forget(index);
            let entry = v.as_ref().map_or(Entry::Hole, |v| self.classify(v));
            match &entry {
                Entry::Texture { res, .. } | Entry::Storage { res, .. } => {
                    if self.tex.source_set.insert(*res) {
                        self.tex.sources.push(*res);
                    }
                    self.tex.by_res.entry(*res).or_default().push(index);
                }
                Entry::Placed { key, .. } => {
                    self.tex.by_placed.entry(*key).or_default().push(index);
                }
                _ => {}
            }
            self.tex.entries[index as usize] = entry;
        }
        // 2. images and uploads: of what the draws can read
        let mut uploaded = false;
        let (mut resources, mut placed, mut storage) = (Vec::new(), Vec::new(), Vec::new());
        for &i in &self.tex.wanted.indices {
            match self.tex.entries.get(i as usize) {
                Some(Entry::Texture { res, .. }) => resources.push(*res),
                Some(Entry::Storage { res, .. }) => {
                    resources.push(*res);
                    storage.push(*res);
                }
                Some(Entry::Placed { key, .. }) => placed.push(*key),
                _ => {}
            }
        }
        resources.sort_unstable();
        resources.dedup();
        placed.sort_unstable();
        placed.dedup();
        // The images this submission reads are not evicted to make room for one another: a
        // set larger than the budget would evict, make and upload again the same textures in
        // every pass (least recently used order over a cycle). What finds no room has no image
        // (the hole) this time.
        let (now, frame) = (self.tex.submission, self.frames);
        for r in &resources {
            if let Some(Some(t)) = self.images.get_mut(r) {
                (t.touched, t.frame) = (now, frame);
            }
        }
        for k in &placed {
            if let Some(Some(t)) = self.placed.get_mut(k) {
                (t.touched, t.frame) = (now, frame);
            }
        }
        drop(prep);
        let th = profile::start();
        for res in resources {
            uploaded |= self.host_upload(d, cb, res);
        }
        profile::stop(Phase::HostUp, th);
        let tp = profile::start();
        for key in placed {
            uploaded |= self.placed_upload(d, cb, key);
        }
        profile::stop(Phase::PlacedUp, tp);
        if uploaded {
            global_barrier(d, cb);
        }
        if self.tex.more {
            // the rest is uploaded by the next pass, which also writes the descriptors
            return;
        }
        // what a dispatch can write is the GPU's from now on (after its last upload)
        storage.sort_unstable();
        storage.dedup();
        for res in storage {
            self.own(res);
            self.ensure_twin(d, cb, res);
        }
        {
            let _t = profile::exec_timer(Exec::EvictNs);
            self.trim();
        }
        // Live, the GPU reports what the whole-heap shaders sample (`want_sampled`); a replay
        // sees one frame and has no later frame to report into, so it makes what they may read.
        let guess = super::restore::replay_mode() || !super::feedback::lazy_tex();
        self.extras_round(d, cb, guess);
        let _descr = profile::exec_timer(Exec::DescrNs);
        // 3. descriptors: the changed entries (image and sampler), then the image of the
        // indices whose image changed, and of those the draws read whose view is not the one
        // written
        let total = self.tex.entries.len();
        if total > count {
            log_once(format!(
                "{total} descriptors registered, the bindless set holds {count}"
            ));
        }
        let end = total.min(count);
        let fresh = std::mem::take(&mut self.tex.fresh);
        let mut again: HashSet<usize> = std::mem::take(&mut self.tex.rewrite)
            .into_iter()
            .chain(fresh.iter().copied())
            .map(|i| i as usize)
            .collect();
        for at in 0..self.tex.wanted.indices.len() {
            let i = self.tex.wanted.indices[at] as usize;
            if i < end && !again.contains(&i) {
                let view = self.view_of(i);
                let storage = matches!(self.tex.entries[i], Entry::Storage { .. })
                    && (self.storage_view_of(i).unwrap_or_default() != self.tex.bound1[i]
                        || self.atomic64_view_of(i).unwrap_or_default() != self.tex.bound3[i]);
                if storage || view.unwrap_or_default() != self.tex.bound[i] {
                    again.insert(i);
                }
            }
        }
        again.retain(|&i| i < end);
        if again.is_empty() {
            return;
        }
        let td = profile::start();
        profile::count(Count::Written, again.len() as u64);
        let hole = self.hole(d, cb, false);
        let hole1 = self.hole(d, cb, true);
        let hole3 = self.hole_of(d, cb, true, true);
        let default = self.draw.samplers.get(Spec::default_sampler());
        let default_cmp = self.draw.samplers.get(Spec::default_comparison());
        let mut images = Vec::new();
        let mut uints = Vec::new();
        let mut storages = Vec::new();
        let mut wides = Vec::new();
        let mut samplers = Vec::new();
        let mut cmp_samplers = Vec::new();
        let uint_hole = self.sampled_hole(d, cb, true, vk::ImageViewType::TYPE_2D);
        for i in again {
            // binding 0 holds a float view and binding 5 an unsigned integer one, the other
            // binding a hole of the view's type (programs fetch both and keep the one of the
            // view's class)
            let sampled = self.sampled_of(i);
            self.tex.bound[i] = sampled.map_or(vk::ImageView::null(), |s| s.view);
            let (float, uint) = match sampled {
                Some(s) if s.uint => (self.sampled_hole(d, cb, false, s.ty), Some(s.view)),
                Some(s) => (Some(s.view), self.sampled_hole(d, cb, true, s.ty)),
                None => (None, None),
            };
            if let Some(v) = float.or(hole) {
                images.push((i, v));
            }
            if let Some(v) = uint.or(uint_hole) {
                uints.push((i, v));
            }
            let sview = self.storage_view_of(i);
            self.tex.bound1[i] = sview.unwrap_or_default();
            if let Some(v) = sview.or(hole1) {
                storages.push((i, v));
            }
            let wview = self.atomic64_view_of(i);
            self.tex.bound3[i] = wview.unwrap_or_default();
            if let Some(v) = wview.or(hole3) {
                wides.push((i, v));
            }
            if fresh.contains(&(i as u32)) {
                // binding 2 holds the plain variant, binding 4 the comparison one (the Dref
                // instructions read it)
                let (plain, cmp) = match &self.tex.entries[i] {
                    Entry::Sampler(s) => (
                        self.draw.samplers.get(s.without_compare()).or(default),
                        self.draw.samplers.get(*s).or(default_cmp),
                    ),
                    _ => (default, default_cmp),
                };
                if let Some(s) = plain {
                    samplers.push((i, s));
                }
                if let Some(s) = cmp {
                    cmp_samplers.push((i, s));
                }
            }
        }
        let Some(Some(bl)) = self.draw.bindless.as_ref() else {
            return;
        };
        let set = bl.set;
        let image_infos: Vec<vk::DescriptorImageInfo> = images
            .iter()
            .map(|&(_, v)| {
                vk::DescriptorImageInfo::default()
                    .image_view(v)
                    .image_layout(vk::ImageLayout::GENERAL)
            })
            .collect();
        let uint_infos: Vec<vk::DescriptorImageInfo> = uints
            .iter()
            .map(|&(_, v)| {
                vk::DescriptorImageInfo::default()
                    .image_view(v)
                    .image_layout(vk::ImageLayout::GENERAL)
            })
            .collect();
        let storage_infos: Vec<vk::DescriptorImageInfo> = storages
            .iter()
            .map(|&(_, v)| {
                vk::DescriptorImageInfo::default()
                    .image_view(v)
                    .image_layout(vk::ImageLayout::GENERAL)
            })
            .collect();
        let wide_infos: Vec<vk::DescriptorImageInfo> = wides
            .iter()
            .map(|&(_, v)| {
                vk::DescriptorImageInfo::default()
                    .image_view(v)
                    .image_layout(vk::ImageLayout::GENERAL)
            })
            .collect();
        let sampler_infos: Vec<vk::DescriptorImageInfo> = samplers
            .iter()
            .map(|&(_, s)| vk::DescriptorImageInfo::default().sampler(s))
            .collect();
        let cmp_infos: Vec<vk::DescriptorImageInfo> = cmp_samplers
            .iter()
            .map(|&(_, s)| vk::DescriptorImageInfo::default().sampler(s))
            .collect();
        let mut writes = Vec::with_capacity(
            images.len()
                + uints.len()
                + storages.len()
                + wides.len()
                + samplers.len()
                + cmp_samplers.len(),
        );
        for (k, &(i, _)) in images.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .dst_array_element(i as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&image_infos[k..=k]),
            );
        }
        for (k, &(i, _)) in uints.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(5)
                    .dst_array_element(i as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&uint_infos[k..=k]),
            );
        }
        for (k, &(i, _)) in storages.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .dst_array_element(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&storage_infos[k..=k]),
            );
        }
        for (k, &(i, _)) in wides.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(3)
                    .dst_array_element(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&wide_infos[k..=k]),
            );
        }
        for (k, &(i, _)) in samplers.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(2)
                    .dst_array_element(i as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&sampler_infos[k..=k]),
            );
        }
        for (k, &(i, _)) in cmp_samplers.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(4)
                    .dst_array_element(i as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&cmp_infos[k..=k]),
            );
        }
        // SAFETY: the set is update-after-bind and not in use (the queue is idle); the infos
        // outlive the call; the views and samplers are alive.
        unsafe { d.update_descriptor_sets(&writes, &[]) };
        profile::stop(Phase::Descr, td);
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::draw::tests::{
        clear, draw, floats, pipeline, pixel, state, title_memory, TRIANGLE,
    };
    use super::super::replay::extra_budget;
    use super::super::replay::tests::{resource_at, rtv, texture};
    use super::super::tests::gpu_or_skip;
    use super::*;
    use crate::d3d12::command::{Command, CopyLocation, RootView};
    use crate::d3d12::descriptor::{
        create_placed_shader_resource_view, create_sampler, create_shader_resource_view,
    };
    use crate::d3d12::rootsig::{Binding, RootSignature};
    use crate::shader::spirv::tests::stage;
    use crate::texture::{tile, Layout};

    #[test]
    fn stencil_views_are_told_by_their_format_or_plane_slice() {
        let srv = |format: u32, dim: u32, plane_at: usize, plane: u32| {
            let mut w = [format, dim, DEFAULT_MAPPING, 0, 0, 1, 0, 0, 0, 0];
            w[plane_at] = plane;
            w
        };
        // X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT, the console's X16_TYPELESS_G8_UINT
        for (res, view) in [
            (20, 22),
            (19, 22),
            (45, 47),
            (44, 47),
            (CONSOLE_D16_S8, 120),
        ] {
            assert!(
                reads_stencil(res, Some(&srv(view, 4, 6, 0))),
                "{res} {view}"
            );
        }
        // plane slice 1 of a 2D view (word 6) or a 2D array's (word 8), in any format
        assert!(reads_stencil(44, Some(&srv(62, 4, 6, 1))));
        assert!(reads_stencil(19, Some(&srv(62, 5, 8, 1))));
        // the depth plane, the resource's own view, a colour resource
        assert!(!reads_stencil(20, Some(&srv(21, 4, 6, 0))));
        assert!(!reads_stencil(44, Some(&srv(46, 4, 6, 0))));
        assert!(!reads_stencil(20, None));
        assert!(!reads_stencil(28, Some(&srv(22, 4, 6, 1))));
        // a 2D array's first slice (word 6) is not its plane
        assert!(!reads_stencil(44, Some(&srv(41, 5, 6, 1))));
    }

    #[test]
    fn sampled_views_carry_the_numeric_class_of_their_vulkan_format() {
        let view = |format: u32| Some([format, 4, DEFAULT_MAPPING, 0, 0, 1, 0, 0, 0, 0]);
        assert_eq!(sampled_class(62, 0, None), 1); // R8_UINT
        assert_eq!(sampled_class(42, 0, view(42).as_ref()), 1); // R32_UINT
        assert_eq!(sampled_class(28, 0, None), 0);
        // an integer view of an R8G8B8A8_UNORM image is sampled as the resource's format
        assert_eq!(sampled_class(28, 0, view(30).as_ref()), 0);
        // depth reads float, the stencil plane unsigned
        assert_eq!(sampled_class(20, 2, view(21).as_ref()), 0);
        assert_eq!(sampled_class(20, 2, view(22).as_ref()), 1);
        assert_eq!(sampled_class(45, 2, None), 0);
    }

    #[test]
    fn a_stencil_view_reads_the_stencil_in_g() {
        use vk::ComponentSwizzle as S;
        let m = stencil_components(DEFAULT_MAPPING);
        assert_eq!((m.r, m.g, m.b, m.a), (S::ZERO, S::R, S::ZERO, S::ONE));
        // a mapping that moves G to R (1 in bits 0-2), forces 0 and 1 and reads A
        let m = stencil_components(1 | 4 << 3 | 5 << 6 | 3 << 9);
        assert_eq!((m.r, m.g, m.b, m.a), (S::R, S::ZERO, S::ONE, S::ONE));
    }

    #[test]
    fn the_hash_sees_every_byte() {
        let mut v = vec![7u8; 100];
        let h = hash64(&v);
        assert_eq!(h, hash64(&v.clone()));
        for at in [0, 31, 32, 63, 99] {
            v[at] ^= 1;
            assert_ne!(hash64(&v), h, "byte {at}");
            v[at] ^= 1;
        }
        assert_ne!(hash64(&v[..99]), h);
    }

    #[test]
    fn mappings_follow_d3d12() {
        let m = components(DEFAULT_MAPPING);
        assert_eq!(
            (m.r, m.g, m.b, m.a),
            (
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::B,
                vk::ComponentSwizzle::A
            )
        );
        // forced zero in red, forced one in alpha, blue from red
        let m = components(4 | 1 << 3 | 5 << 9);
        assert_eq!(
            (m.r, m.g, m.b, m.a),
            (
                vk::ComponentSwizzle::ZERO,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::ONE
            )
        );
    }

    fn desc(w: u64, h: u32, mips: u16, format: u32, flags: u32, layout: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: TEXTURE2D,
            width: w,
            height: h,
            depth_or_array_size: 1,
            mip_levels: mips,
            format,
            sample_count: 1,
            layout,
            flags,
            ..Default::default()
        }
    }

    #[test]
    fn mutable_storage_images_keep_sampled_and_array_views() {
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        for (dxgi, view_dxgi) in [(53, 54), (53, 56), (29, 28), (93, 88)] {
            let view_format = super::super::format::lookup(view_dxgi, 0).unwrap().format;
            if !g.storage_format(view_format) {
                println!("skipped: {view_format:?} has no storage support");
                continue;
            }
            for layers in [1, 3, 6] {
                let mut rd = desc(8, 8, 2, dxgi, 4, 0);
                rd.depth_or_array_size = layers;
                g.submit_once(|d, cb| {
                    let mut t = b.make_image(d, cb, rd, 0).expect("a mutable storage image");
                    assert!(t.storage, "DXGI {dxgi}, {layers} layers");
                    assert!(texture_view(&g, &mut t, None).is_some());
                    let vd = [view_dxgi, 5, 1, u32::from(layers - 1), 1, 0, 0, 0, 0, 0];
                    let view = storage_view(&g, &mut t, Some(vd)).expect("a typed array UAV");
                    assert_eq!(storage_view(&g, &mut t, Some(vd)), Some(view));
                    assert!(t.views.keys().any(|k| {
                        k[0] & STORAGE_KEY != 0
                            && k[1] == view_format.as_raw() as u32
                            && k[2..6] == [1, 1, u32::from(layers - 1), 1]
                    }));
                    // Keep the image alive until the recorded initial barrier completes.
                    let key = 1 + b.images.len();
                    b.images.insert(key, Some(t));
                })
                .unwrap();
            }
        }
    }

    #[test]
    fn depth_uav_flags_do_not_turn_depth_images_into_colour() {
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        for (dxgi, flags) in [(53, 0x8030_0006), (19, 0x0180_0006)] {
            g.submit_once(|d, cb| {
                let rd = desc(8, 8, 1, dxgi, flags, 0);
                let mut t = b.make_image(d, cb, rd, 0).expect("a depth image");
                assert!(!t.storage);
                assert!(t.info.aspect.contains(vk::ImageAspectFlags::DEPTH));
                assert!(storage_view(&g, &mut t, None).is_none());
                let key = 1 + b.images.len();
                b.images.insert(key, Some(t));
            })
            .unwrap();
        }
    }

    /// Title memory holding the texture `d` in the console layout, each element given by
    /// `texel(mip, layer, x, y)` (`x` and `y` in elements).
    fn tiled_memory(d: &ResourceDesc, texel: impl Fn(u32, u32, u32, u32) -> Vec<u8>) -> u64 {
        let layout = Layout::new(d).unwrap();
        let addr = title_memory(&vec![0u8; layout.size as usize]);
        // SAFETY: committed, writable title memory of `layout.size` bytes.
        let mem = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, layout.size as usize) };
        let p = &layout.planes[0];
        for layer in 0..u32::from(d.depth_or_array_size) {
            for mip in 0..layout.mip_levels {
                let m = &p.mips[mip as usize];
                let e = p.element_bytes as usize;
                let (row, rows) = (m.width as usize * e, m.height as usize);
                let mut linear = vec![0u8; row * rows];
                for y in 0..m.height {
                    for x in 0..m.width {
                        let at = y as usize * row + x as usize * e;
                        linear[at..at + e].copy_from_slice(&texel(mip, layer, x, y));
                    }
                }
                let sub = mip + layer * layout.mip_levels;
                tile(&layout, 0, sub, addr, mem, &linear, (row, row * rows)).unwrap();
            }
        }
        addr
    }

    /// Registers a view at `slot`.
    pub(in crate::backend::vk) fn srv(res: usize, view: Option<[u32; 10]>, slot: u64) {
        let p = view.as_ref().map_or(std::ptr::null(), |v| v.as_ptr());
        // SAFETY: a live resource, a valid description or NULL, and a slot in title memory.
        unsafe { create_shader_resource_view(std::ptr::null_mut(), res as *mut _, p.cast(), slot) };
    }

    /// A heap sampler at `slot`: point filtering, `address` mode U and V, every mip.
    fn sampler(address: u32, slot: u64) {
        let mut w = [0u32; 13];
        w[1..4].copy_from_slice(&[address; 3]);
        w[5] = 1;
        w[6] = 8;
        w[12] = 1000.0f32.to_bits();
        // SAFETY: a valid description and a slot in title memory.
        unsafe { create_sampler(std::ptr::null_mut(), w.as_ptr().cast(), slot) };
    }

    const TARGET: u32 = 1; // allow render target

    /// How many times the image of `res` was uploaded (the registry is global: other tests'
    /// textures are uploaded by this backend too, so the totals in the stats are not ours).
    fn uploads_of(b: &VkBackend, res: usize) -> u32 {
        b.images[&res].as_ref().unwrap().uploads
    }

    /// A table of 256 bytes: the T# at +0x20, the S# at +0x40.
    fn table() -> u64 {
        title_memory(&[0u8; 256])
    }

    /// The commands of one draw of the full-screen triangle with `table` as root parameter 1.
    pub(in crate::backend::vk) fn textured_draw(
        pipe: usize,
        target: u64,
        table: u64,
    ) -> Vec<Command> {
        let verts = title_memory(&floats(&TRIANGLE));
        let mut l = state(pipe, target);
        l.extend([
            Command::RootView {
                compute: false,
                slot: 0,
                view: RootView::Srv,
                address: verts,
            },
            Command::RootTable {
                compute: false,
                slot: 1,
                handle: table,
            },
            draw(3),
        ]);
        l
    }

    const SAMPLING: fn() -> Vec<u8> = stage::draw_ps_sampling_a_texture;

    pub(in crate::backend::vk) fn sampling_pipeline(ps: Vec<u8>) -> usize {
        pipeline(stage::draw_vs_pulling_from_a_root_buffer(), ps, None)
    }

    fn all_pixels(r: &super::super::replay::Readback, want: [u8; 4]) -> bool {
        r.bytes.chunks(4).all(|p| p == want)
    }

    #[test]
    fn a_tiled_texture_with_two_mips_is_detiled_exactly_and_uploaded_when_it_changes() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let d = desc(16, 8, 2, 28, 0, 0);
        let texel = |mip: u32, _: u32, x: u32, y: u32| {
            vec![
                (x * 9 + 1) as u8,
                (y * 17 + 2) as u8,
                (mip * 100 + 3) as u8,
                255,
            ]
        };
        let addr = tiled_memory(&d, texel);
        let tex = resource_at(addr, d);
        let (t0, t1) = (texture(16, 8, 28, TARGET), texture(8, 4, 28, TARGET));
        let copy = |dst, index| Command::CopyTextureRegion {
            dst: CopyLocation::Subresource {
                resource: dst,
                index: 0,
            },
            x: 0,
            y: 0,
            z: 0,
            src: CopyLocation::Subresource {
                resource: tex,
                index,
            },
            source_box: None,
            flags: 0,
        };
        let list = vec![copy(t0, 0), copy(t1, 1)];
        b.execute(std::slice::from_ref(&list));
        assert_eq!(
            (b.stats.copies, uploads_of(&b, tex)),
            (2, 1),
            "{:?}",
            b.stats
        );
        for (res, mip, w, h) in [(t0, 0, 16, 8), (t1, 1, 8, 4)] {
            let r = b.read_back(res).unwrap();
            for y in 0..h {
                for x in 0..w {
                    assert_eq!(
                        pixel(&r, x, y).to_vec(),
                        texel(mip, 0, x as u32, y as u32),
                        "mip {mip} ({x}, {y})"
                    );
                }
            }
        }
        // the same memory again: not written (or hashed without a watch), not uploaded
        let (hashed, skips) = (b.stats.hashed, b.stats.watch_skips);
        b.execute(std::slice::from_ref(&list));
        assert_eq!(uploads_of(&b, tex), 1);
        assert!(b.stats.hashed > hashed || b.stats.watch_skips > skips);
        // changed bytes: uploaded again, and seen
        // SAFETY: committed, writable title memory of the texture.
        unsafe {
            std::ptr::write_bytes(
                addr as *mut u8,
                0xee,
                Layout::new(&d).unwrap().size as usize,
            )
        };
        b.execute(&[list]);
        assert_eq!(uploads_of(&b, tex), 2);
        assert!(b.read_back(t0).unwrap().bytes.contains(&0xee));
    }

    #[test]
    fn a_texture_over_unwritten_pool_pages_is_not_hashed_again_until_written() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        use crate::xmem::*;
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let d = desc(64, 64, 1, 28, 0, 0);
        let size = Layout::new(&d).unwrap().size as usize;
        let n = size.div_ceil(1 << 16);
        let mut count = n;
        let mut pages = vec![0usize; n];
        // SAFETY: the console calls on a fresh reservation and pages of the pool.
        let addr = unsafe {
            let base = XMemVirtualAlloc(std::ptr::null_mut(), n << 16, 0x2000, 3, 0x04);
            assert_eq!(
                XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()),
                1
            );
            assert_eq!(XMemMapPhysicalPages(base, n, pages.as_ptr()), base);
            base as u64
        };
        // a second view of the pages: the write watch cannot answer for them
        // SAFETY: a fresh reservation.
        let alias =
            unsafe { XMemVirtualAlloc(std::ptr::null_mut(), n << 16, 0x2000, 3, 0x04) } as usize;
        let src: Vec<usize> = (0..n).map(|i| addr as usize + (i << 16)).collect();
        assert!(alias_pages(alias, &src));
        let tex = resource_at(addr, d);
        let target = texture(64, 64, 28, TARGET);
        let copy = Command::CopyTextureRegion {
            dst: CopyLocation::Subresource {
                resource: target,
                index: 0,
            },
            x: 0,
            y: 0,
            z: 0,
            src: CopyLocation::Subresource {
                resource: tex,
                index: 0,
            },
            source_box: None,
            flags: 0,
        };
        let list = vec![copy];
        b.execute(std::slice::from_ref(&list));
        assert_eq!(uploads_of(&b, tex), 1);
        assert!(all_pixels(&b.read_back(target).unwrap(), [0, 0, 0, 0]));
        assert!(all_holes(addr as usize, size), "the upload read no page");
        // still holes: neither hashed nor uploaded (the write watch may answer first)
        let skips = |b: &VkBackend| b.stats.hole_skips + b.stats.watch_skips;
        let (hashed, before) = (b.stats.hashed, skips(&b));
        b.execute(std::slice::from_ref(&list));
        assert_eq!(uploads_of(&b, tex), 1);
        assert_eq!((b.stats.hashed, skips(&b)), (hashed, before + 1));
        // written through the other view: hashed and uploaded again
        // SAFETY: committed, writable pool memory of the texture.
        unsafe { std::ptr::write_bytes(alias as *mut u8, 0xee, size) };
        b.execute(&[list]);
        assert_eq!(uploads_of(&b, tex), 2);
        assert!(all_pixels(&b.read_back(target).unwrap(), [0xee; 4]));
        // SAFETY: the pages mapped above.
        unsafe { XMemFreePhysicalPages(n, pages.as_ptr()) };
    }

    #[test]
    fn a_texture_is_uploaded_again_after_a_gpu_copy_into_its_memory() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let d = desc(16, 8, 1, 28, 0, 0);
        let size = Layout::new(&d).unwrap().size as usize;
        let addr = tiled_memory(&d, |_, _, x, y| vec![x as u8, y as u8, 7, 255]);
        let tex = resource_at(addr, d);
        let target = texture(16, 8, 28, TARGET);
        let list = vec![Command::CopyTextureRegion {
            dst: CopyLocation::Subresource {
                resource: target,
                index: 0,
            },
            x: 0,
            y: 0,
            z: 0,
            src: CopyLocation::Subresource {
                resource: tex,
                index: 0,
            },
            source_box: None,
            flags: 0,
        }];
        b.execute(std::slice::from_ref(&list));
        b.execute(std::slice::from_ref(&list));
        assert_eq!(uploads_of(&b, tex), 1, "unchanged memory is not uploaded");
        // The GPU (a buffer copy) overwrites the memory: no CPU write, so no watch event. The
        // first copy imports the memory (which the kernel counts as a write); the second finds
        // it imported and the watch armed again, which is the case that was missed.
        let copy = |byte: u8| {
            let src = super::super::draw::tests::title_memory(&vec![byte; size]);
            vec![Command::CopyMemory {
                dst: addr,
                src,
                len: size as u64,
                flags: 0,
            }]
        };
        b.execute(&[copy(0x11)]);
        b.execute(std::slice::from_ref(&list));
        b.execute(std::slice::from_ref(&list));
        let before = uploads_of(&b, tex);
        assert!(all_pixels(&b.read_back(target).unwrap(), [0x11; 4]));
        b.execute(&[copy(0xee)]);
        b.execute(&[list]);
        assert_eq!(uploads_of(&b, tex), before + 1, "{:?}", b.stats);
        assert!(all_pixels(&b.read_back(target).unwrap(), [0xee; 4]));
    }

    #[test]
    fn textures_are_uploaded_in_passes_when_the_staging_cap_is_reached() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        // every pass stages one texture at most
        b.tex.cap = Some(1);
        let d = desc(8, 8, 1, 28, 0, 0);
        let (red, blue) = (vec![255, 0, 0, 255], vec![0, 0, 255, 255]);
        let a = resource_at(tiled_memory(&d, |_, _, _, _| red.clone()), d);
        let c = resource_at(tiled_memory(&d, |_, _, _, _| blue.clone()), d);
        let pipe = sampling_pipeline(SAMPLING());
        let target = texture(16, 8, 28, TARGET);
        let handle = rtv(target);
        let (t1, t2) = (table(), table());
        srv(a, None, t1 + 0x20);
        srv(c, None, t2 + 0x20);
        // both are read by the first submission (the blue one first, the red one on top)
        let mut first = clear(handle, [0.0, 1.0, 0.0, 1.0]);
        first.extend(textured_draw(pipe, handle, t2));
        first.extend(textured_draw(pipe, handle, t1));
        let mut second = clear(handle, [0.0, 1.0, 0.0, 1.0]);
        second.extend(textured_draw(pipe, handle, t2));
        b.execute(&[first]);
        assert_eq!((uploads_of(&b, a), uploads_of(&b, c)), (1, 1));
        assert!(all_pixels(&b.read_back(target).unwrap(), [255, 0, 0, 255]));
        b.execute(&[second]);
        assert_eq!((uploads_of(&b, a), uploads_of(&b, c)), (1, 1));
        assert!(all_pixels(&b.read_back(target).unwrap(), [0, 0, 255, 255]));
        assert!(!b.tex.capped && !b.tex.more);
    }

    #[test]
    fn a_submission_of_indirect_draws_alone_syncs_the_textures_they_sample() {
        use super::super::indirect::tests::{arguments, signature};
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let d = desc(8, 8, 1, 28, 0, 0);
        let (red, blue) = (vec![255, 0, 0, 255], vec![0, 0, 255, 255]);
        let a = resource_at(tiled_memory(&d, |_, _, _, _| red.clone()), d);
        let c = resource_at(tiled_memory(&d, |_, _, _, _| blue.clone()), d);
        let pipe = sampling_pipeline(SAMPLING());
        let target = texture(16, 8, 28, TARGET);
        let handle = rtv(target);
        let (t1, t2) = (table(), table());
        srv(a, None, t1 + 0x20);
        srv(c, None, t2 + 0x20);
        // one record of three vertices, one instance
        let indirect = || Command::ExecuteIndirect {
            signature: signature(&[[0, 0, 0, 0]], 16),
            max: 1,
            arguments: arguments(&[3, 1, 0, 0]),
            offset: 0,
            count: 0,
            count_offset: 0,
        };
        let as_indirect = |mut l: Vec<Command>| {
            assert!(matches!(l.pop(), Some(Command::Draw { .. })));
            l.push(indirect());
            l
        };
        // no direct draw in the submission: the blue texture, then the red one on top
        b.execute(&[clear(handle, [0.0, 1.0, 0.0, 1.0])]);
        let mut list = as_indirect(textured_draw(pipe, handle, t2));
        list.extend(as_indirect(textured_draw(pipe, handle, t1)));
        b.execute(&[list]);
        assert_eq!((b.stats.draws, b.stats.drawn), (2, 2), "{:?}", b.stats);
        assert_eq!((uploads_of(&b, a), uploads_of(&b, c)), (1, 1));
        assert!(all_pixels(&b.read_back(target).unwrap(), [255, 0, 0, 255]));
    }

    #[test]
    fn consecutive_upload_passes_reuse_the_staging_buffer() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let d = desc(8, 8, 1, 28, 0, 0);
        let (red, blue) = (vec![255, 0, 0, 255], vec![0, 0, 255, 255]);
        let a = resource_at(tiled_memory(&d, |_, _, _, _| red.clone()), d);
        let c = resource_at(tiled_memory(&d, |_, _, _, _| blue.clone()), d);
        let pipe = sampling_pipeline(SAMPLING());
        let target = texture(16, 8, 28, TARGET);
        let handle = rtv(target);
        let (t1, t2) = (table(), table());
        srv(a, None, t1 + 0x20);
        srv(c, None, t2 + 0x20);
        let mut first = clear(handle, [0.0, 1.0, 0.0, 1.0]);
        first.extend(textured_draw(pipe, handle, t1));
        let mut second = clear(handle, [0.0, 1.0, 0.0, 1.0]);
        second.extend(textured_draw(pipe, handle, t2));
        b.execute(&[first]);
        assert_eq!(uploads_of(&b, a), 1);
        assert!(all_pixels(&b.read_back(target).unwrap(), [255, 0, 0, 255]));
        let made = b.tex.ring.made;
        assert!(made >= 1);
        b.execute(&[second]);
        assert_eq!(uploads_of(&b, c), 1);
        assert!(all_pixels(&b.read_back(target).unwrap(), [0, 0, 255, 255]));
        assert_eq!(b.tex.ring.made, made, "no new staging buffer");
    }

    #[test]
    fn a_one_dimensional_texture_is_a_linear_image_with_one_dimensional_views() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let mut d = desc(16, 1, 1, 28, 0, 0);
        d.dimension = TEXTURE1D;
        // layout 0 of a 1D texture is linear: texel x holds x
        let bytes: Vec<u8> = (0..16u8).flat_map(|x| [x, 0, 0, 255]).collect();
        let tex = resource_at(title_memory(&bytes), d);
        let pipe = sampling_pipeline(SAMPLING());
        let target = texture(16, 8, 28, TARGET);
        let handle = rtv(target);
        let t1 = table();
        // a 1D view: dimension 2, mip 0, one mip
        srv(tex, Some([28, 2, 0x1688, 0, 0, 1, 0, 0, 0, 0]), t1 + 0x20);
        let mut l = clear(handle, [0.0, 0.0, 1.0, 1.0]);
        l.extend(textured_draw(pipe, handle, t1));
        b.execute(&[l]);
        let img = b.images[&tex].as_ref().expect("a 1D texture has an image");
        assert_eq!(img.uploads, 1);
        assert!(img
            .views
            .keys()
            .any(|k| k[0] == vk::ImageViewType::TYPE_2D.as_raw() as u32));
        // the shader samples at (0.5, 0.5), the edge between texels 7 and 8 of 16, where drivers
        // round either way (lavapipe 26.2 reads 8) — a 1D view reads its own linear texels, not
        // a null view's zeros
        let r = b.read_back(target).unwrap();
        assert!(
            all_pixels(&r, [7, 0, 0, 255]) || all_pixels(&r, [8, 0, 0, 255]),
            "a 1D view samples its own texels: {:?}",
            pixel(&r, 3, 3)
        );
    }

    #[test]
    fn a_one_dimensional_array_view_uses_the_array_view_type() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let mut d = desc(16, 1, 1, 28, 0, 0);
        d.dimension = TEXTURE1D;
        d.depth_or_array_size = 2;
        let bytes: Vec<u8> = (0..32u8).flat_map(|x| [x, 0, 0, 255]).collect();
        let tex = resource_at(title_memory(&bytes), d);
        let pipe = sampling_pipeline(SAMPLING());
        let target = texture(16, 8, 28, TARGET);
        let handle = rtv(target);
        let t1 = table();
        // a 1D array view: dimension 3, mip 0, one mip, first layer 0, two layers
        srv(tex, Some([28, 3, 0x1688, 0, 0, 1, 0, 2, 0, 0]), t1 + 0x20);
        let mut l = clear(handle, [0.0, 0.0, 1.0, 1.0]);
        l.extend(textured_draw(pipe, handle, t1));
        b.execute(&[l]);
        let img = b.images[&tex].as_ref().expect("a 1D array has an image");
        assert!(img
            .views
            .keys()
            .any(|k| k[0] == vk::ImageViewType::TYPE_2D_ARRAY.as_raw() as u32));
    }

    #[test]
    fn a_one_dimensional_texture_taller_than_one_row_gets_no_image() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let mut d = desc(16, 4, 1, 28, 0, 0);
        d.dimension = TEXTURE1D;
        let bytes = vec![0u8; 16 * 4 * 4];
        let tex = resource_at(title_memory(&bytes), d);
        let pipe = sampling_pipeline(SAMPLING());
        let target = texture(16, 8, 28, TARGET);
        let handle = rtv(target);
        let t1 = table();
        srv(tex, Some([28, 2, 0x1688, 0, 0, 1, 0, 0, 0, 0]), t1 + 0x20);
        let mut l = clear(handle, [0.0, 0.0, 1.0, 1.0]);
        l.extend(textured_draw(pipe, handle, t1));
        b.execute(&[l]);
        assert!(b.images.get(&tex).is_none_or(Option::is_none));
    }

    #[test]
    fn a_texture_view_is_sampled_with_its_mapping_and_a_hole_reads_grey() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let d = desc(8, 8, 2, 28, 0, 0);
        let color = |mip: u32| {
            if mip == 0 {
                vec![200, 100, 50, 10]
            } else {
                vec![0, 0, 255, 255]
            }
        };
        let tex = resource_at(tiled_memory(&d, |m, _, _, _| color(m)), d);
        let pipe = sampling_pipeline(SAMPLING());
        let target = texture(16, 8, 28, TARGET);
        let handle = rtv(target);
        let (t1, t2, t3, t4) = (table(), table(), table(), table());
        // the resource's own view, a swizzled one (red from blue, alpha forced to one), a view
        // that is a sampler (not a texture), and a view of mip 1 only
        srv(tex, None, t1 + 0x20);
        let swizzled = [28, 4, 2 | 1 << 3 | 5 << 9, 0, 0, 1, 0, 0, 0, 0];
        srv(tex, Some(swizzled), t2 + 0x20);
        sampler(1, t3 + 0x20);
        let mip1 = [28, 4, 0x1688, 0, 1, 1, 0, 0, 0, 0];
        srv(tex, Some(mip1), t4 + 0x20);
        let mut list = clear(handle, [0.0, 0.0, 1.0, 1.0]);
        let run = |b: &mut VkBackend, table: u64| {
            let mut l = list.clone();
            l.extend(textured_draw(pipe, handle, table));
            b.execute(&[l]);
            b.read_back(target).unwrap()
        };
        assert_eq!(b.stats.drawn, 0);
        let r = run(&mut b, t1);
        assert_eq!(b.stats.drawn, 1, "{:?}", b.stats);
        assert!(all_pixels(&r, [200, 100, 50, 10]), "{:?}", pixel(&r, 3, 3));
        assert!(all_pixels(&run(&mut b, t2), [50, 100, 200, 255]));
        assert!(
            all_pixels(&run(&mut b, t3), [128, 128, 128, 255]),
            "a hole reads neutral grey: {:?}",
            pixel(&run(&mut b, t3), 3, 3)
        );
        assert!(all_pixels(&run(&mut b, t4), [0, 0, 255, 255]), "mip 1 only");
        assert_eq!(uploads_of(&b, tex), 1, "uploaded once, used four times");
        list.clear();
    }

    #[test]
    fn x8_and_srgb_views_sample_with_their_declared_interpretation() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let pipe = sampling_pipeline(SAMPLING());
        let target = texture(16, 8, 28, TARGET);
        let handle = rtv(target);
        let base = vec![255u8, 0, 128, 0];
        // Stored BGRA bytes have X=0; sRGB 128 decodes to linear 55/255. Packed 16-bit
        // pixels are little-endian words in Vulkan's MSB-first layout (see `format.rs`).
        for (resource_format, view_format, mapping, bytes, expected) in [
            (88, 0, DEFAULT_MAPPING, &base, [128, 0, 255, 255]),
            (92, 93, DEFAULT_MAPPING, &base, [55, 0, 255, 255]),
            (
                88,
                88,
                3 | 1 << 3 | 2 << 6 | 5 << 9,
                &base,
                [255, 0, 255, 255],
            ),
            (28, 29, DEFAULT_MAPPING, &base, [255, 0, 55, 0]),
            (29, 28, DEFAULT_MAPPING, &base, [255, 0, 128, 0]),
            // 0x20 is positive in SNORM (32/127, 64.25 in UNORM8): a real value, not a hole.
            // Not 0x40: 128.504 sits on a rounding boundary, where drivers disagree.
            (
                28,
                31,
                DEFAULT_MAPPING,
                &vec![0x20, 0, 0x20, 0],
                [64, 0, 64, 0],
            ),
            // an unsupported integer view of the same texel size reads the resource's format
            (28, 30, DEFAULT_MAPPING, &base, [255, 0, 128, 0]),
            (85, 0, DEFAULT_MAPPING, &vec![0x00, 0xf8], [255, 0, 0, 255]),
            (85, 0, DEFAULT_MAPPING, &vec![0x1f, 0x00], [0, 0, 255, 255]),
            (86, 0, DEFAULT_MAPPING, &vec![0x00, 0xfc], [255, 0, 0, 255]),
            (86, 0, DEFAULT_MAPPING, &vec![0x1f, 0x00], [0, 0, 255, 0]),
            (115, 0, DEFAULT_MAPPING, &vec![0x00, 0xff], [255, 0, 0, 255]),
            (115, 0, DEFAULT_MAPPING, &vec![0x0f, 0x00], [0, 0, 255, 0]),
        ] {
            let d = desc(8, 8, 1, resource_format, 0, 0);
            let tex = resource_at(tiled_memory(&d, |_, _, _, _| bytes.clone()), d);
            let t = table();
            let vd = (view_format != 0).then_some([view_format, 4, mapping, 0, 1, 0, 0, 0, 0, 0]);
            srv(tex, vd, t + 0x20);
            b.execute(&[textured_draw(pipe, handle, t)]);
            let r = b.read_back(target).unwrap();
            assert!(
                all_pixels(&r, expected),
                "resource {resource_format}, view {view_format}, bytes {bytes:?}: {:?}",
                pixel(&r, 3, 3)
            );
        }
    }

    #[test]
    fn a_render_target_drawn_in_one_list_is_sampled_in_the_next_not_overwritten_from_host() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let d = desc(16, 8, 1, 28, TARGET, 0);
        // host memory that holds something else than what the GPU draws
        let size = Layout::new(&d).unwrap().size as usize;
        let x = resource_at(title_memory(&vec![0x55u8; size]), d);
        let (xh, target) = (rtv(x), texture(16, 8, 28, TARGET));
        let handle = rtv(target);
        let pipe = sampling_pipeline(SAMPLING());
        let t = table();
        srv(x, None, t + 0x20);
        let mut first = clear(xh, [1.0, 0.0, 0.0, 1.0]);
        first.extend(textured_draw(pipe, handle, t));
        b.execute(&[first]);
        // (the host memory was uploaded at the start, then the GPU's clear replaced it)
        assert_eq!(uploads_of(&b, x), 1);
        assert!(all_pixels(&b.read_back(target).unwrap(), [255, 0, 0, 255]));
        let mut second = clear(handle, [0.0, 0.0, 1.0, 1.0]);
        second.extend(textured_draw(pipe, handle, t));
        b.execute(&[second]);
        assert_eq!(
            uploads_of(&b, x),
            1,
            "a GPU-owned image is never uploaded again"
        );
        let r = b.read_back(target).unwrap();
        assert!(all_pixels(&r, [255, 0, 0, 255]), "{:?}", pixel(&r, 2, 2));
    }

    /// A heap sampler of a plain (not comparison) filter whose ComparisonFunc is `func`.
    fn plain_sampler_with_func(func: u32, slot: u64) {
        let mut w = [0u32; 13];
        w[1..4].copy_from_slice(&[3; 3]);
        w[5] = 1;
        w[6] = func;
        w[12] = 1000.0f32.to_bits();
        // SAFETY: a valid description and a slot in title memory.
        unsafe { create_sampler(std::ptr::null_mut(), w.as_ptr().cast(), slot) };
    }

    #[test]
    fn a_depth_compare_through_a_heap_sampler_uses_its_comparison_function() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        // a depth image holding 0.5; the program compares the reference 0 with it
        let depth = texture(16, 8, 40, 2);
        let mut list = vec![Command::ClearDepthStencil {
            handle: super::super::replay::tests::dsv(depth),
            view: crate::d3d12::descriptor::depth_stencil_view(super::super::replay::tests::dsv(
                depth,
            )),
            flags: 1,
            depth: 0.5,
            stencil: 0,
            rects: vec![],
        }];
        b.execute(&[std::mem::take(&mut list)]);
        let pipe = sampling_pipeline(stage::draw_ps_comparing_through_a_heap_sampler());
        let target = texture(16, 8, 28, TARGET);
        // ComparisonFunc 2 is less (0 < 0.5 holds: red), 5 greater (it does not: black)
        for (func, want) in [(2, [255, 0, 0, 0]), (5, [0, 0, 0, 0])] {
            let t = table();
            srv(depth, None, t + 0x20);
            plain_sampler_with_func(func, t + 0x40);
            b.execute(&[textured_draw(pipe, rtv(target), t)]);
            assert!(
                all_pixels(&b.read_back(target).unwrap(), want),
                "ComparisonFunc {func}"
            );
        }
    }

    #[test]
    fn heap_samplers_clamp_and_wrap() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        // red on the left half, green on the right: (1.0, 0.5) is texel 0 when wrapped and
        // texel 7 when clamped
        let d = desc(8, 8, 1, 28, 0, 0);
        let tex = resource_at(
            tiled_memory(&d, |_, _, x, _| {
                if x < 4 {
                    vec![255, 0, 0, 255]
                } else {
                    vec![0, 255, 0, 255]
                }
            }),
            d,
        );
        let pipe = sampling_pipeline(stage::draw_ps_sampling_a_heap_sampler());
        let (wrap, clamp) = (table(), table());
        for (t, mode) in [(wrap, 1), (clamp, 3)] {
            srv(tex, None, t + 0x20);
            sampler(mode, t + 0x40);
        }
        let target = texture(16, 8, 28, TARGET);
        let mut list = textured_draw(pipe, rtv(target), wrap);
        b.execute(&[std::mem::take(&mut list)]);
        assert!(
            all_pixels(&b.read_back(target).unwrap(), [255, 0, 0, 255]),
            "wrap"
        );
        b.execute(&[textured_draw(pipe, rtv(target), clamp)]);
        assert!(
            all_pixels(&b.read_back(target).unwrap(), [0, 255, 0, 255]),
            "clamp"
        );
    }

    #[test]
    fn a_sampler_in_a_register_read_as_a_number_samples_and_keeps_the_number() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        // as `heap_samplers_clamp_and_wrap`: (1.0, 0.5) is red wrapped, green clamped
        let d = desc(8, 8, 1, 28, 0, 0);
        let tex = resource_at(
            tiled_memory(&d, |_, _, x, _| {
                if x < 4 {
                    vec![255, 0, 0, 255]
                } else {
                    vec![0, 255, 0, 255]
                }
            }),
            d,
        );
        let target = texture(16, 8, 28, TARGET);
        let taken = sampling_pipeline(stage::draw_ps_sampling_through_a_reused_register(true));
        for (mode, want) in [(1, [255, 0, 0, 255]), (3, [0, 255, 0, 255])] {
            let t = table();
            srv(tex, None, t + 0x20);
            sampler(mode, t + 0x40);
            b.execute(&[textured_draw(taken, rtv(target), t)]);
            assert!(
                all_pixels(&b.read_back(target).unwrap(), want),
                "mode {mode}"
            );
        }
        // no lane holds the sampler: every lane keeps its number, and the sample of the loop
        // (its result unused) indexes no number
        let none = sampling_pipeline(stage::draw_ps_sampling_through_a_reused_register(false));
        let t = table();
        srv(tex, None, t + 0x20);
        sampler(1, t + 0x40);
        b.execute(&[textured_draw(none, rtv(target), t)]);
        assert!(all_pixels(&b.read_back(target).unwrap(), [0, 0, 64, 255]));
    }

    #[test]
    fn a_bc1_texture_and_a_placed_view_are_uploaded_and_sampled() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        if !g.caps.bc {
            return;
        }
        let mut b = VkBackend::new(&g);
        // 16 x 8 texels: 4 x 2 blocks; the block holding texel (0, 4) is blue, the rest red
        let d = desc(16, 8, 1, 71, 0, 0);
        let block = |color: u16| {
            let mut v = color.to_le_bytes().to_vec();
            v.extend([0, 0, 0, 0, 0, 0]);
            v
        };
        let tex = resource_at(
            tiled_memory(&d, |_, _, x, y| {
                if (x, y) == (0, 1) {
                    block(0x001f)
                } else {
                    block(0xf800)
                }
            }),
            d,
        );
        let pipe = sampling_pipeline(stage::draw_ps_sampling_a_heap_sampler());
        let t = table();
        srv(tex, None, t + 0x20);
        sampler(1, t + 0x40);
        let target = texture(16, 8, 28, TARGET);
        b.execute(&[textured_draw(pipe, rtv(target), t)]);
        assert_eq!(uploads_of(&b, tex), 1, "{:?}", b.stats);
        assert!(all_pixels(&b.read_back(target).unwrap(), [0, 0, 255, 255]));

        // the same memory through a placed view of an RGBA8 texture
        let pd = desc(4, 4, 1, 28, 0, 0);
        let green = tiled_memory(&pd, |_, _, _, _| vec![0, 255, 0, 255]);
        // SAFETY: `ResourceDesc` is 56 bytes of integers.
        let rd: [u32; 14] = unsafe { std::mem::transmute(pd) };
        let mut vd = [0u32; 16];
        vd[0] = 28;
        vd[1] = 4;
        vd[2] = 0x1688;
        vd[5] = 1;
        vd[10] = green as u32;
        vd[11] = (green >> 32) as u32;
        let t2 = table();
        // SAFETY: valid descriptions and a slot in title memory.
        unsafe {
            create_placed_shader_resource_view(
                std::ptr::null_mut(),
                rd.as_ptr().cast(),
                vd.as_ptr().cast(),
                t2 + 0x20,
            )
        };
        sampler(1, t2 + 0x40);
        b.execute(&[textured_draw(pipe, rtv(target), t2)]);
        assert!(all_pixels(&b.read_back(target).unwrap(), [0, 255, 0, 255]));
        let placed = b.placed.values().flatten().find(|t| t.address == green);
        assert_eq!(placed.map(|t| t.uploads), Some(1));
    }

    #[test]
    fn a_placed_view_reads_what_the_gpu_wrote_at_its_address() {
        use super::super::rgb9e5::pack;
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let pipe = sampling_pipeline(stage::draw_ps_sampling_a_heap_sampler());
        let target = texture(16, 8, 28, TARGET);
        // a shared exponent texture the title loads red, at the address of a R32_UINT one
        let pd = desc(4, 4, 1, 67, 0, 0);
        let red = pack([1.0, 0.0, 0.0]).to_le_bytes();
        let memory = tiled_memory(&pd, |_, _, _, _| red.to_vec());
        let writer = resource_at(memory, desc(4, 4, 1, 42, 4, 0));
        // SAFETY: `ResourceDesc` is 56 bytes of integers.
        let rd: [u32; 14] = unsafe { std::mem::transmute(pd) };
        let mut vd = [0u32; 16];
        vd[0] = 67;
        vd[1] = 4;
        vd[2] = 0x1688;
        vd[5] = 1;
        vd[10] = memory as u32;
        vd[11] = (memory >> 32) as u32;
        let t = table();
        // SAFETY: valid descriptions and a slot in title memory.
        unsafe {
            create_placed_shader_resource_view(
                std::ptr::null_mut(),
                rd.as_ptr().cast(),
                vd.as_ptr().cast(),
                t + 0x20,
            )
        };
        sampler(1, t + 0x40);
        b.execute(&[textured_draw(pipe, rtv(target), t)]);
        assert!(all_pixels(&b.read_back(target).unwrap(), [255, 0, 0, 255]));
        // the GPU writes green through the integer resource: the placed view reads it
        b.execute(&[vec![Command::ClearUav {
            float: false,
            gpu_handle: 0,
            cpu_handle: 0,
            resource: writer,
            values: [pack([0.0, 1.0, 0.0]); 4],
            rects: vec![],
        }]]);
        b.execute(&[textured_draw(pipe, rtv(target), t)]);
        assert!(all_pixels(&b.read_back(target).unwrap(), [0, 255, 0, 255]));
        // the title loads blue there afterwards: the newer write wins
        let blue = pack([0.0, 0.0, 1.0]);
        let size = Layout::new(&pd).unwrap().size as usize;
        // SAFETY: the committed title memory made above, of the layout's size.
        unsafe { std::slice::from_raw_parts_mut(memory as *mut u32, size / 4) }.fill(blue);
        b.execute(&[textured_draw(pipe, rtv(target), t)]);
        assert!(all_pixels(&b.read_back(target).unwrap(), [0, 0, 255, 255]));
        // released: the view reads the title's memory
        b.execute(&[vec![Command::ClearUav {
            float: false,
            gpu_handle: 0,
            cpu_handle: 0,
            resource: writer,
            values: [pack([0.0, 1.0, 0.0]); 4],
            rects: vec![],
        }]]);
        release(writer);
        b.execute(&[textured_draw(pipe, rtv(target), t)]);
        assert!(all_pixels(&b.read_back(target).unwrap(), [0, 0, 255, 255]));
    }

    #[test]
    fn placed_changes_probe_only_nearby_addresses() {
        let mut spans = PlacedSpans::default();
        for i in 0..25000 {
            spans.insert((i * 4096, [0; 14]), 128);
        }
        let gap = spans.candidates(1 << 30, 4096);
        assert_eq!(gap.count(), 0);
        let at = 15000 * 4096;
        assert_eq!(spans.candidates(at as usize, 4096).count(), 1);
        spans.insert((at, [1; 14]), 8192);
        // A write straddling a boundary reaches both layouts, even at the same address.
        assert_eq!(spans.over(at as usize + 127, 2).count(), 2);
        assert_eq!(
            spans.over(at as usize + 128, 1).collect::<Vec<_>>(),
            [(at, [1; 14])]
        );
        assert_eq!(spans.over(at as usize + 8192, 1).count(), 1);
    }

    #[test]
    fn a_placed_image_over_changed_memory_is_freed() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let pipe = sampling_pipeline(stage::draw_ps_sampling_a_heap_sampler());
        let target = texture(16, 8, 28, TARGET);
        let pd = desc(4, 4, 1, 28, 0, 0);
        let green = tiled_memory(&pd, |_, _, _, _| vec![0, 255, 0, 255]);
        // SAFETY: `ResourceDesc` is 56 bytes of integers.
        let rd: [u32; 14] = unsafe { std::mem::transmute(pd) };
        let mut vd = [0u32; 16];
        vd[0] = 28;
        vd[1] = 4;
        vd[2] = 0x1688;
        vd[5] = 1;
        vd[10] = green as u32;
        vd[11] = (green >> 32) as u32;
        let t = table();
        // SAFETY: valid descriptions and a slot in title memory.
        unsafe {
            create_placed_shader_resource_view(
                std::ptr::null_mut(),
                rd.as_ptr().cast(),
                vd.as_ptr().cast(),
                t + 0x20,
            )
        };
        sampler(1, t + 0x40);
        b.execute(&[textured_draw(pipe, rtv(target), t)]);
        assert_eq!(b.placed.values().flatten().count(), 1);
        assert_eq!(b.stats.placed, 1);
        assert_eq!(
            b.stats.placed_bytes,
            b.placed.values().flatten().next().unwrap().size
        );
        // a range elsewhere leaves it
        b.drop_placed_over(&[(green as usize + (1 << 30), 4096)]);
        assert_eq!(b.placed.values().flatten().count(), 1);
        // memory under it changed: the image goes, and the descriptor is written again
        b.drop_placed_over(&[(green as usize + 16, 16)]);
        assert_eq!(b.placed.values().flatten().count(), 0);
        assert!(b.tex.placed_spans.ends.is_empty());
        b.refresh_stats();
        assert_eq!((b.stats.placed, b.stats.placed_bytes), (0, 0));
        assert_eq!(
            b.stats.image_bytes,
            b.images.values().flatten().map(|t| t.size).sum::<u64>()
        );
        assert!(!b.tex.rewrite.is_empty());
    }

    /// Releases the resource object `res` as the title does.
    fn release(res: usize) {
        // SAFETY: a live resource of ours, released once.
        let left = unsafe {
            crate::xobj::XObject::<crate::d3d12::resource::ResourceData>::release(res as *mut _)
        };
        assert_eq!(left, 0);
    }

    #[test]
    fn a_released_resource_frees_its_image_and_its_descriptor_becomes_the_hole() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let d = desc(8, 8, 1, 28, 0, 0);
        let tex = resource_at(tiled_memory(&d, |_, _, _, _| vec![200, 100, 50, 10]), d);
        let pipe = sampling_pipeline(SAMPLING());
        let target = texture(16, 8, 28, TARGET);
        let handle = rtv(target);
        let t1 = table();
        srv(tex, None, t1 + 0x20);
        let mut list = clear(handle, [0.0, 0.0, 1.0, 1.0]);
        list.extend(textured_draw(pipe, handle, t1));
        b.execute(&[list.clone()]);
        assert!(all_pixels(
            &b.read_back(target).unwrap(),
            [200, 100, 50, 10]
        ));
        assert!(b.images.contains_key(&tex));
        release(tex);
        b.execute(&[list]);
        assert_eq!(b.stats.released, 1);
        assert!(
            !b.images.contains_key(&tex),
            "the image went with the resource"
        );
        assert!(!b.tex.sources.contains(&tex) && !b.tex.by_res.contains_key(&tex));
        assert!(
            all_pixels(&b.read_back(target).unwrap(), [128, 128, 128, 255]),
            "the descriptor reads the hole"
        );
    }

    #[test]
    fn host_images_are_evicted_when_the_device_has_no_memory_left() {
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (old, written, recent, new) = (
            texture(8, 8, 28, 0),
            texture(8, 8, 28, TARGET),
            texture(8, 8, 28, 0),
            texture(8, 8, 28, 0),
        );
        let r = g.submit_once(|d, cb| {
            b.tex.submission = 1;
            assert!(b.image(d, cb, old).is_some());
            assert!(b.image(d, cb, written).is_some());
            b.own(written);
            b.tex.submission = 2;
            assert!(b.image(d, cb, recent).is_some());
            // no memory for one more image: the least recently used host image goes, not the
            // one the GPU wrote, and not an image of this submission
            b.frames = 1;
            b.tex.submission = 3;
            assert!(b.image(d, cb, recent).is_some());
            b.refresh_stats();
            b.budget = Some(b.stats.image_bytes);
            assert!(b.image(d, cb, new).is_some());
            assert_eq!(b.stats.evictions, 1);
            assert!(!b.images.contains_key(&old));
            assert!(b.images.contains_key(&written) && b.images.contains_key(&recent));
            // everything left is protected: the next one gets no image
            assert!(b.image(d, cb, texture(8, 8, 28, 0)).is_none());
            assert_eq!(b.stats.evictions, 1);
            // the evicted resource is made again once the budget allows (a later submission:
            // this one ran out of room)
            b.budget = None;
            b.frames = 2;
            b.tex.submission = 4;
            assert!(b.image(d, cb, old).is_some());
        });
        r.unwrap();
        assert_eq!(b.images[&old].as_ref().unwrap().uploads, 0);
    }

    #[test]
    fn an_image_of_the_current_frame_is_not_evicted() {
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (a, c) = (texture(8, 8, 28, 0), texture(8, 8, 28, 0));
        g.submit_once(|d, cb| {
            b.frames = 7;
            b.tex.submission = 1;
            assert!(b.image(d, cb, a).is_some());
            b.refresh_stats();
            b.budget = Some(b.stats.image_bytes);
            // a later submission of the same frame: `a` would be made again before it ends
            b.tex.submission = 2;
            assert!(b.image(d, cb, c).is_none());
            assert_eq!(b.stats.evictions, 0);
            // long without a present (a scene load): it goes
            b.tex.submission = 2 + FRAME_SUBMISSIONS;
            assert!(b.image(d, cb, c).is_some());
            assert_eq!(b.stats.evictions, 1);
        })
        .unwrap();
    }

    #[test]
    fn what_only_the_whole_heap_reaches_takes_free_room_and_goes_first() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let all: Vec<usize> = (0..9).map(|i| flat([i, 0, 0, 255])).collect();
        let written = texture(8, 8, 28, TARGET);
        let t = table();
        for (k, &res) in all.iter().chain([&written]).enumerate() {
            srv(res, None, t + 0x20 * k as u64);
        }
        let indices: Vec<u32> = (0..10)
            .map(|k| {
                // SAFETY: a slot of the table above.
                unsafe { crate::d3d12::descriptor::registry_index_at(t + 0x20 * k) }.unwrap()
            })
            .collect();
        // an empty submission classifies the entries
        let pipe = sampling_pipeline(SAMPLING());
        let target = texture(16, 8, 28, TARGET);
        b.execute(&[textured_draw(pipe, rtv(target), table())]);
        let size = {
            g.submit_once(|d, cb| {
                b.tex.submission += 1;
                assert!(b.image(d, cb, all[0]).is_some());
            })
            .unwrap();
            b.images[&all[0]].as_ref().unwrap().size
        };
        // room for eight of them, of which the extras take seven
        b.budget = Some(b.image_live + 7 * size);
        let one = b.image_live;
        g.submit_once(|d, cb| {
            b.tex.submission += 1;
            b.frames += 1;
            b.tex.wanted.clear();
            b.fill_extras(d, cb, &indices, false);
        })
        .unwrap();
        b.tex.ring.end_submission(&g);
        assert!(b.image_live > one && b.image_live <= extra_budget(b.budget.unwrap()));
        assert_eq!(b.stats.evictions, 0);
        let extras = |b: &VkBackend| {
            b.images
                .values()
                .flatten()
                .filter(|t| t.frame == NEVER)
                .count()
        };
        let made = extras(&b);
        assert!((1..8).contains(&made));
        // while a whole-heap shader's draws are recorded, none of them goes
        b.tex.submission += 1;
        b.hold_extras();
        let remarked = b
            .images
            .values()
            .flatten()
            .filter(|t| t.frame == NEVER && t.touched == b.tex.submission)
            .count();
        assert_eq!(
            remarked, 0,
            "holding the heap should touch no individual image"
        );
        assert!(b.eviction_order().iter().all(|v| match v {
            Victim::Image(r) => b.images[r].as_ref().unwrap().frame != NEVER,
            Victim::Placed(_) => true,
        }));
        // a table names one that found no room: an extra goes for it
        let missing = *all.iter().find(|r| !b.images.contains_key(r)).unwrap();
        b.budget = Some(b.image_live);
        g.submit_once(|d, cb| {
            b.tex.submission += 1;
            assert!(b.image(d, cb, missing).is_some());
            // and the next round does not take the room back
            b.fill_extras(d, cb, &indices, false);
        })
        .unwrap();
        b.tex.ring.end_submission(&g);
        assert_eq!(b.stats.evictions, 1);
        assert_eq!(extras(&b), made - 1);
        assert!(b.images[&missing].is_some() && b.images[&all[0]].is_some());
    }

    #[test]
    fn a_round_of_extras_cut_by_the_staging_cap_is_uploaded_in_the_next_passes() {
        staged_extras(false);
    }

    #[test]
    fn copying_slots_during_staging_restarts_the_extra_order() {
        staged_extras(true);
    }

    fn staged_extras(swap: bool) {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let all: Vec<usize> = (0..3).map(|i| flat([i, 0, 0, 255])).collect();
        let t = table();
        for (k, &res) in all.iter().enumerate() {
            srv(res, None, t + 0x20 * k as u64);
        }
        // an empty submission classifies the entries
        let target = texture(16, 8, 28, TARGET);
        b.execute(&[textured_draw(
            sampling_pipeline(SAMPLING()),
            rtv(target),
            table(),
        )]);
        // the next submission's whole-heap shaders may read all three, synced as `execute`
        // does: passes of one staged texture each, until none is left for later
        b.tex.whole = vec![super::super::residency::Heap::new(t, 3)];
        b.tex.wanted.clear();
        b.tex.submission += 1;
        b.frames += 1;
        b.tex.cap = Some(1);
        b.tex.capped = true;
        let mut passes = 0;
        loop {
            passes += 1;
            b.tex.staged = 0;
            b.tex.more = false;
            g.submit_once(|d, cb| b.extras_round(d, cb, true)).unwrap();
            b.tex.ring.end_submission(&g);
            if swap && passes == 1 {
                // SAFETY: disjoint 32-byte slots of our table. Move the last
                // deferred texture before the saved cursor without a registry edit.
                unsafe { std::ptr::swap_nonoverlapping(t as *mut u8, (t + 64) as *mut u8, 32) };
            }
            if !b.tex.more || passes == 10 {
                break;
            }
        }
        b.tex.capped = false;
        // every image made holds its texels: none is left as it was allocated
        for &res in &all {
            assert_eq!(uploads_of(&b, res), 1, "after {passes} passes");
        }
        assert_eq!(passes, 3);
        assert_eq!(b.tex.extras_sorted, if swap { 6 } else { 3 });
        if super::super::watch::is_watched((t as usize, t as usize + 96)) {
            assert_eq!(b.tex.heaps_scanned, if swap { 2 } else { 1 });
        }
        assert!(b.tex.pending_extras.is_none());
        assert!(!b.tex.extras_left);
    }

    #[test]
    fn a_whole_heap_shader_can_sample_a_texture_the_gpu_can_write() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        // a view in a heap says nothing about a write: such a texture is sampled like any
        let written = texture(8, 8, 28, TARGET);
        let t = table();
        srv(written, None, t);
        // SAFETY: the slot of the table above.
        let index = unsafe { crate::d3d12::descriptor::registry_index_at(t) }.unwrap();
        let pipe = sampling_pipeline(SAMPLING());
        let target = texture(16, 8, 28, TARGET);
        b.execute(&[textured_draw(pipe, rtv(target), table())]);
        g.submit_once(|d, cb| {
            b.tex.submission += 1;
            b.frames += 1;
            b.tex.wanted.clear();
            b.fill_extras(d, cb, &[index], false);
        })
        .unwrap();
        b.tex.ring.end_submission(&g);
        assert!(b.images.get(&written).is_some_and(|t| t.is_some()));
    }

    #[test]
    fn a_whole_heap_shader_wants_no_slot_but_lists_the_heap() {
        use super::super::pipeline::HeapReads;
        use super::super::residency::{heap_indices, Scanner};
        let t = table();
        srv(flat([1, 1, 1, 1]), None, t);
        let heap = super::super::residency::Heap::new(t, 4);
        let mut s = Scanner::default();
        let reads = HeapReads {
            whole: true,
            views: vec![],
        };
        s.draw(&Default::default(), 1, 0, &[heap], &reads);
        assert!(s.finish(Default::default()).wanted.indices.is_empty());
        // SAFETY: a slot of the table above.
        let index = unsafe { crate::d3d12::descriptor::registry_index_at(t) }.unwrap();
        assert_eq!(heap_indices(&[heap]), vec![index]);
    }

    /// A resource heap of `slots` view slots placed at `start` (title memory).
    fn heap_at(start: u64, slots: u32) -> usize {
        #[repr(C)]
        struct Placed(crate::d3d12::descriptor::HeapDesc, u64, u64);
        let p = Placed(
            crate::d3d12::descriptor::HeapDesc {
                kind: 0,
                count: slots,
                flags: 1,
                node_mask: 0,
            },
            start,
            32 * u64::from(slots),
        );
        let mut out = std::ptr::null_mut();
        // SAFETY: a plain description followed by the placement, as titles pass it.
        let hr = unsafe {
            crate::d3d12::descriptor::create_descriptor_heap(
                std::ptr::null_mut(),
                (&p as *const Placed).cast(),
                &crate::d3d12::descriptor::DESCRIPTOR_HEAP_IIDS[0],
                &mut out,
            )
        };
        assert_eq!(hr, 0);
        out as usize
    }

    /// A draw of the full-screen triangle whose pixel program indexes the whole resource heap
    /// `heap` (its T# is the slot at +0x20).
    fn heap_draw(pipe: usize, target: u64, heap: usize) -> Vec<Command> {
        let verts = title_memory(&floats(&TRIANGLE));
        let mut l = state(pipe, target);
        l.extend([
            Command::Heaps(vec![heap]),
            Command::RootView {
                compute: false,
                slot: 0,
                view: RootView::Srv,
                address: verts,
            },
            draw(3),
        ]);
        l
    }

    fn heap_pipeline() -> usize {
        pipeline(
            stage::draw_vs_pulling_from_a_root_buffer(),
            stage::draw_ps_sampling_a_texture_of_the_heap(),
            None,
        )
    }

    fn registry_index(slot: u64) -> u32 {
        // SAFETY: a slot of a table made by the test.
        unsafe { crate::d3d12::descriptor::registry_index_at(slot) }.unwrap()
    }

    /// Whether every pixel is the neutral grey of a hole (to a rounding step).
    fn all_grey(r: &super::super::replay::Readback) -> bool {
        r.bytes
            .chunks(4)
            .all(|p| p[..3].iter().all(|&c| (127..=129).contains(&c)) && p[3] == 255)
    }

    #[test]
    fn a_whole_heap_shader_reports_the_textures_it_samples() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let t = table();
        // the program samples the slot at +0x20; its neighbours are in the heap and unread
        for (k, rgba) in [[9, 9, 9, 255], [10, 200, 30, 255], [250, 0, 0, 255]]
            .into_iter()
            .enumerate()
        {
            srv(flat(rgba), None, t + 0x20 * k as u64);
        }
        let heap = heap_at(t, 8);
        let target = texture(16, 8, 28, TARGET);
        b.execute(&[heap_draw(heap_pipeline(), rtv(target), heap)]);
        assert!(b.draw.feedback.as_ref().is_some_and(Option::is_some));
        let got: HashMap<u32, u64> = b.tex.sampled.clone();
        assert_eq!(got, HashMap::from_iter([(registry_index(t + 0x20), 0)]));
        // reported once per frame, and again in the next
        b.frames += 1;
        b.execute(&[heap_draw(heap_pipeline(), rtv(target), heap)]);
        assert_eq!(b.tex.sampled[&registry_index(t + 0x20)], 1);
        assert_eq!(b.tex.sampled.len(), 1);
    }

    #[test]
    fn a_texture_only_the_whole_heap_reaches_is_grey_once_then_its_own() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let t = table();
        let tex = flat([10, 200, 30, 255]);
        srv(tex, None, t + 0x20);
        let heap = heap_at(t, 8);
        let target = texture(16, 8, 28, TARGET);
        let list = [heap_draw(heap_pipeline(), rtv(target), heap)];
        b.execute(&list);
        assert!(all_grey(&b.read_back(target).unwrap()), "not resident yet");
        assert!(!b.images.contains_key(&tex), "no guess, no image");
        b.frames += 1;
        b.execute(&list);
        assert!(all_pixels(
            &b.read_back(target).unwrap(),
            [10, 200, 30, 255]
        ));
        assert_eq!(uploads_of(&b, tex), 1);
    }

    #[test]
    fn a_whole_heap_texture_not_sampled_for_a_while_gives_its_room_to_a_new_one() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (t1, t2) = (table(), table());
        let (a, c) = (flat([0, 0, 255, 255]), flat([255, 255, 0, 255]));
        srv(a, None, t1 + 0x20);
        srv(c, None, t2 + 0x20);
        let (h1, h2) = (heap_at(t1, 8), heap_at(t2, 8));
        let pipe = heap_pipeline();
        let target = texture(16, 8, 28, TARGET);
        let handle = rtv(target);
        b.execute(&[heap_draw(pipe, handle, h1)]);
        b.frames += 1;
        b.execute(&[heap_draw(pipe, handle, h1)]);
        assert!(all_pixels(&b.read_back(target).unwrap(), [0, 0, 255, 255]));
        // room for one of them
        b.budget = Some(b.image_live);
        // the shader reads the other one from now on: `a` was sampled last in frame 1
        for frame in 2..=1 + KEEP {
            b.frames = frame;
            b.execute(&[heap_draw(pipe, handle, h2)]);
            assert!(b.images[&a].is_some(), "frame {frame}: still wanted");
            assert!(
                !matches!(b.images.get(&c), Some(Some(_))),
                "frame {frame}: no room"
            );
        }
        assert!(all_grey(&b.read_back(target).unwrap()));
        assert_eq!(b.stats.evictions, 0);
        b.frames = 2 + KEEP;
        b.execute(&[heap_draw(pipe, handle, h2)]);
        assert!(all_pixels(
            &b.read_back(target).unwrap(),
            [255, 255, 0, 255]
        ));
        assert!(!matches!(b.images.get(&a), Some(Some(_))), "evicted");
        assert_eq!(b.stats.evictions, 1);
    }

    #[test]
    fn the_arena_is_kept_across_submissions_and_grows_by_doubling() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let pipe = sampling_pipeline(SAMPLING());
        let target = texture(16, 8, 28, TARGET);
        let handle = rtv(target);
        let t = table();
        let lists = |n: usize| -> Vec<Vec<Command>> {
            (0..n).map(|_| textured_draw(pipe, handle, t)).collect()
        };
        let stride = super::super::rootblock::STRIDE;
        b.execute(&lists(2));
        assert_eq!(b.draw.arena_bytes(), 2 * stride);
        b.execute(&lists(1));
        assert_eq!(b.draw.arena_bytes(), 2 * stride, "kept, not shrunk");
        b.execute(&lists(3));
        assert_eq!(b.draw.arena_bytes(), 4 * stride, "doubled");
        b.execute(&lists(9));
        assert_eq!(
            b.draw.arena_bytes(),
            9 * stride,
            "the need when larger than double"
        );
        assert_eq!(b.stats.drawn, 15);
    }

    /// The texture of `rgba` on 8 x 8 texels.
    fn flat(rgba: [u8; 4]) -> usize {
        let d = desc(8, 8, 1, 28, 0, 0);
        resource_at(tiled_memory(&d, |_, _, _, _| rgba.to_vec()), d)
    }

    #[test]
    fn unchanged_draws_submit_only_the_draw_until_the_texture_changes() {
        use super::super::device::SUBMITS;
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let d = desc(8, 8, 1, 28, 0, 0);
        let at = tiled_memory(&d, |_, _, _, _| vec![0, 0, 0, 255]);
        let res = resource_at(at, d);
        let target = texture(16, 8, 28, TARGET);
        let t = table();
        srv(res, None, t + 0x20);
        let draw = [textured_draw(sampling_pipeline(SAMPLING()), rtv(target), t)];
        b.execute(&draw);
        let before = SUBMITS.with(|n| n.get());
        b.execute(&draw);
        assert_eq!(SUBMITS.with(|n| n.get()) - before, 1);
        // SAFETY: committed writable bytes of our texture.
        unsafe {
            std::ptr::write_bytes(at as *mut u8, 0xee, Layout::new(&d).unwrap().size as usize)
        };
        b.execute(&draw);
        assert_eq!(SUBMITS.with(|n| n.get()) - before, 3);
        assert!(all_pixels(&b.read_back(target).unwrap(), [0xee; 4]));
    }

    #[test]
    fn only_the_textures_a_draw_reads_get_an_image() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (read, unread) = (flat([10, 200, 30, 255]), flat([250, 0, 0, 255]));
        let pipe = sampling_pipeline(SAMPLING());
        let (t1, t2) = (table(), table());
        srv(read, None, t1 + 0x20);
        srv(unread, None, t2 + 0x20);
        let target = texture(16, 8, 28, TARGET);
        b.execute(&[textured_draw(pipe, rtv(target), t1)]);
        assert!(all_pixels(
            &b.read_back(target).unwrap(),
            [10, 200, 30, 255]
        ));
        assert!(b.images.contains_key(&read));
        assert!(!b.images.contains_key(&unread), "no draw reads it");
        // a draw that reads it makes it resident, and its descriptor is written
        b.execute(&[textured_draw(pipe, rtv(target), t2)]);
        assert!(all_pixels(&b.read_back(target).unwrap(), [250, 0, 0, 255]));
        assert_eq!(uploads_of(&b, unread), 1);
    }

    #[test]
    fn an_evicted_texture_comes_back_when_read_again() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (a, c) = (flat([0, 0, 255, 255]), flat([255, 255, 0, 255]));
        let pipe = sampling_pipeline(SAMPLING());
        let (ta, tc) = (table(), table());
        srv(a, None, ta + 0x20);
        srv(c, None, tc + 0x20);
        let target = texture(16, 8, 28, TARGET);
        b.trim_budget = Some(0);
        b.execute(&[textured_draw(pipe, rtv(target), ta)]);
        assert!(all_pixels(&b.read_back(target).unwrap(), [0, 0, 255, 255]));
        // `a` is not read by the next frame: over the budget, it goes
        b.frames += 1;
        b.execute(&[textured_draw(pipe, rtv(target), tc)]);
        assert!(all_pixels(
            &b.read_back(target).unwrap(),
            [255, 255, 0, 255]
        ));
        assert!(!b.images.contains_key(&a), "evicted");
        assert!(b.images.contains_key(&c), "read by this submission");
        assert!(b.stats.evictions >= 1);
        b.frames += 1;
        b.execute(&[textured_draw(pipe, rtv(target), ta)]);
        assert!(all_pixels(&b.read_back(target).unwrap(), [0, 0, 255, 255]));
        assert!(b.images.contains_key(&a) && !b.images.contains_key(&c));
    }

    #[test]
    fn textures_read_together_beyond_the_budget_do_not_evict_one_another() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (x, y) = (flat([0, 0, 255, 255]), flat([255, 255, 0, 255]));
        // the sync visits resources in address order: `late` is visited after `early`, so
        // without protection `early` would evict it, then be evicted for it in turn
        let (early, late) = (x.min(y), x.max(y));
        let pipe = sampling_pipeline(SAMPLING());
        let (te, tl) = (table(), table());
        srv(early, None, te + 0x20);
        srv(late, None, tl + 0x20);
        let target = texture(16, 8, 28, TARGET);
        let handle = rtv(target);
        b.execute(&[textured_draw(pipe, handle, tl)]);
        let live = |b: &VkBackend| -> u64 {
            b.images
                .values()
                .chain(b.placed.values())
                .flatten()
                .map(|t| t.size)
                .sum()
        };
        assert_eq!(b.image_live, live(&b));
        // room for what is there, not for one more texture
        b.budget = Some(b.image_live);
        let both = [
            textured_draw(pipe, handle, te),
            textured_draw(pipe, handle, tl),
        ];
        for _ in 0..3 {
            b.execute(&both);
            assert_eq!(
                b.stats.evictions, 0,
                "a texture read by the submission stays"
            );
            assert!(b.images[&late].is_some());
            assert!(
                !matches!(b.images.get(&early), Some(Some(_))),
                "no room: the hole"
            );
            assert_eq!(uploads_of(&b, late), 1);
        }
        assert_eq!(b.image_live, live(&b));
        // read alone in the same frame, the other one still finds no room
        b.execute(&[textured_draw(pipe, handle, te)]);
        assert_eq!(b.stats.evictions, 0, "read earlier in the frame");
        // read alone in the next one, `late` is evicted for it
        b.frames += 1;
        b.execute(&[textured_draw(pipe, handle, te)]);
        let colour = if early == x {
            [0, 0, 255, 255]
        } else {
            [255, 255, 0, 255]
        };
        assert!(all_pixels(&b.read_back(target).unwrap(), colour));
        assert_eq!(b.stats.evictions, 1);
        assert_eq!(b.image_live, live(&b));
    }

    #[test]
    fn the_scan_follows_the_ranges_of_a_table() {
        use crate::d3d12::rootsig::{Parameter, Range};
        let t = table();
        let (r0, r1, r2) = (flat([1, 1, 1, 1]), flat([2, 2, 2, 2]), flat([3, 3, 3, 3]));
        for (res, at) in [(r0, 0), (r1, 0x20), (r2, 0x40)] {
            srv(res, None, t + at);
        }
        let index = |at: u64| {
            // SAFETY: a slot of the table above.
            unsafe { crate::d3d12::descriptor::registry_index_at(t + at) }.unwrap()
        };
        let range = |kind, count, offset| Range {
            kind,
            count,
            base_register: 0,
            space: 0,
            flags: 0,
            offset,
        };
        let sig = |ranges| RootSignature {
            version: 1,
            parameters: vec![Parameter {
                visibility: 0,
                binding: Binding::Table(ranges),
            }],
            samplers: vec![],
            flags: 0,
        };
        let wanted = |ranges| {
            let mut s = super::super::residency::Scanner::default();
            s.table(&sig(ranges), 0, t, None);
            HashSet::from_iter(s.finish(Default::default()).wanted.indices)
        };
        // one SRV at slot 1: neither its neighbours nor a sampler range
        let w = wanted(vec![range(0, 1, 1), range(3, 1, 2)]);
        assert_eq!(w, HashSet::from_iter([index(0x20)]));
        // two appended SRVs from the start
        let w = wanted(vec![range(0, 2, u32::MAX)]);
        assert_eq!(w, HashSet::from_iter([index(0), index(0x20)]));
        // an unbounded range runs to the end of the pages
        assert!(
            wanted(vec![range(0, u32::MAX, 0)]).is_superset(&HashSet::from_iter([
                index(0),
                index(0x20),
                index(0x40)
            ]))
        );
    }
}
