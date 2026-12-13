//! `NATIV64_PASS_MAP=<dir>`: a map of one frame, pass by pass, to find where a picture is lost.
//! Off by default. While the variable is set, creating the file `<dir>/arm` maps the next whole
//! frame (the file is removed) into `<dir>/frame_NNNNN_passes.txt`.
//!
//! A pass is a dispatch, an indirect execution, a clear, a copy, or a run of draws on the same
//! attachments. Each lists its pipelines, how many of its commands were replayed or skipped (and
//! why), the views its root tables declare (`in`: shader resources, `out`: attachments and
//! unordered access) and what they hold: images are sampled by whole rows (about [`ROWS`] of
//! them), outputs right after the pass, inputs before the first pass of the frame that reads
//! them when nothing sampled them earlier; buffers are read from title memory after the
//! submission (so a buffer's line shows its end state). Bounded by [`MAX_PASSES`] and
//! [`MAX_BYTES`] per submission.
//!
//! The arm file may hold pass numbers (`12,40`): those passes keep every row and also write
//! each of their images as a PNG (values clamped to 0..1, alpha ignored). `all` does it for
//! every pass.

use ash::{vk, Device};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::draw::pipeline_data;
use super::log_once;
use super::present::write_png;
use super::replay::{
    committed, global_barrier, mip_size, uav_range, view_range, TitleImage, VkBackend,
};
use super::textures::{placed_desc, PlacedKey};
use crate::d3d12::command::{Command, Rect};
use crate::d3d12::descriptor::{view, View};
use crate::d3d12::pipeline::PipelineData;
use crate::d3d12::resource::info_of_checked;
use crate::d3d12::rootsig::Binding;

/// Rows an image is sampled at (images with fewer rows are read whole).
pub(super) const ROWS: u32 = 32;
/// Most passes one frame's map describes.
const MAX_PASSES: u32 = 40_000;
/// Most bytes of image samples one submission holds.
const MAX_BYTES: u64 = 768 << 20;
/// Most descriptors read of one range, and of an unbounded one.
const RANGE_CAP: u32 = 16;
const UNBOUNDED_CAP: u32 = 4;
/// Bytes of a buffer looked at.
const BUFFER_CAP: u64 = 1 << 20;
/// Bytes of one host buffer the samples share (a larger sample gets its own): one allocation
/// per sample would pass the device's allocation limit.
const CHUNK: u64 = 32 << 20;
const DIMENSION_BUFFER: u32 = 1;

fn dir() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        std::env::var_os("NATIV64_PASS_MAP")
            .filter(|d| !d.is_empty())
            .map(PathBuf::from)
    })
    .as_ref()
}

/// The pass numbers the arm file asks to keep whole.
fn parse_full(text: &str) -> HashSet<u32> {
    if let Ok(passes) = super::ReplayPasses::parse(text) {
        return (0..MAX_PASSES).filter(|&p| passes.contains(p)).collect();
    }
    text.split(|c: char| !c.is_ascii_digit())
        .filter_map(|w| w.parse().ok())
        .collect()
}

/// The rows sampled of an image `h` rows high: all of a small one, else evenly spread.
fn sample_rows(h: u32, full: bool) -> Vec<u32> {
    if full || h <= ROWS {
        return (0..h).collect();
    }
    (0..ROWS)
        .map(|i| ((u64::from(i) * 2 + 1) * u64::from(h) / (u64::from(ROWS) * 2)) as u32)
        .collect()
}

/// A mip `w` x `h` texels in blocks of 4x4 (the edge ones included).
fn block_dims(w: u32, h: u32) -> (u32, u32) {
    (w.div_ceil(4), h.div_ceil(4))
}

/// What a sampled block-compressed image holds, byte-wise, like a buffer line.
fn block_summary(data: &[u8]) -> String {
    let n = data.len();
    match data.iter().filter(|&&x| x != 0).count() {
        0 => format!("ALL ZERO ({n} bytes looked at)"),
        z => {
            let hex: String = data.iter().take(8).map(|x| format!("{x:02x}")).collect();
            format!("nonzero bytes {z}/{n}, first {hex}")
        }
    }
}

/// Which channels of one texel are not zero (bit 0 is the first in memory order).
fn channels(format: vk::Format, t: &[u8]) -> (u32, u32) {
    use vk::Format as F;
    let split = |size: usize| {
        let mut m = 0;
        for (i, c) in t.chunks(size).enumerate() {
            if c.iter().any(|&b| b != 0) {
                m |= 1 << i;
            }
        }
        (m, (t.len() / size.max(1)) as u32)
    };
    match format {
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::R8G8B8A8_UINT
        | F::R8G8B8A8_SNORM
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::R8G8_UNORM => split(1),
        F::R16G16B16A16_SFLOAT
        | F::R16G16B16A16_UNORM
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SNORM
        | F::R16G16_SFLOAT
        | F::R16G16_UNORM
        | F::R16G16_UINT => split(2),
        F::R32G32B32A32_SFLOAT | F::R32G32B32A32_UINT | F::R32G32_SFLOAT | F::R32G32_UINT => {
            split(4)
        }
        F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32 if t.len() == 4 => {
            let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
            let parts = [v & 0x3ff, v >> 10 & 0x3ff, v >> 20 & 0x3ff, v >> 30];
            let m = (0..4).fold(0, |m, i| m | u32::from(parts[i] != 0) << i);
            (m, 4)
        }
        _ => (u32::from(t.iter().any(|&b| b != 0)), 1),
    }
}

/// What a sampled image holds: texels not zero, per channel too, and the first one found.
fn summary(format: vk::Format, bytes: u32, data: &[u8], texels: u64) -> String {
    let b = bytes.max(1) as usize;
    let mut nonzero = 0u64;
    let mut per = [0u64; 4];
    let mut count = 1;
    let mut first = None;
    for t in data.chunks_exact(b).take(texels as usize) {
        let (m, n) = channels(format, t);
        count = n.clamp(1, 4);
        if m != 0 {
            nonzero += 1;
            first.get_or_insert(t);
            for (i, p) in per.iter_mut().enumerate() {
                *p += u64::from(m >> i & 1);
            }
        }
    }
    if nonzero == 0 {
        return format!("ALL ZERO ({texels} texels)");
    }
    let hex: String = first
        .unwrap_or_default()
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect();
    format!(
        "nonzero {nonzero}/{texels}, per channel {:?}, first {hex}",
        &per[..count as usize]
    )
}

pub(super) fn half(v: u16) -> f32 {
    let (s, e, m) = (v >> 15, i32::from(v >> 10 & 31), f32::from(v & 1023));
    let x = match e {
        0 => m * 2f32.powi(-24),
        31 => f32::MAX,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    };
    if s == 0 {
        x
    } else {
        -x
    }
}

/// An unsigned small float of `bits` bits with a 5 bit exponent (the 11/11/10 formats).
pub(super) fn small_float(v: u32, bits: u32) -> f32 {
    let mbits = bits - 5;
    let (e, m) = (v >> mbits, (v & ((1 << mbits) - 1)) as f32);
    let scale = (1u32 << mbits) as f32;
    match e {
        0 => m / scale * 2f32.powi(-14),
        _ => (1.0 + m / scale) * 2f32.powi(e as i32 - 15),
    }
}

/// An opaque 8 bit picture of one texel (colours clamped; a single channel shows as grey).
fn to_rgb8(format: vk::Format, t: &[u8]) -> [u8; 4] {
    use vk::Format as F;
    let u = |x: f32| (x.clamp(0.0, 1.0) * 255.0) as u8;
    let w = |i: usize| u32::from_le_bytes([t[i], t[i + 1], t[i + 2], t[i + 3]]);
    let h = |i: usize| half(u16::from_le_bytes([t[i], t[i + 1]]));
    match format {
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB if t.len() == 4 => [t[0], t[1], t[2], 255],
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB if t.len() == 4 => [t[2], t[1], t[0], 255],
        F::R16G16B16A16_SFLOAT if t.len() == 8 => [u(h(0)), u(h(2)), u(h(4)), 255],
        F::B10G11R11_UFLOAT_PACK32 if t.len() == 4 => {
            let v = w(0);
            [
                u(small_float(v & 0x7ff, 11)),
                u(small_float(v >> 11 & 0x7ff, 11)),
                u(small_float(v >> 22, 10)),
                255,
            ]
        }
        F::A2B10G10R10_UNORM_PACK32 if t.len() == 4 => {
            let v = w(0);
            let c = |s: u32| (v >> s >> 2) as u8;
            [c(0), c(10), c(20), 255]
        }
        F::R32_SFLOAT | F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT if t.len() == 4 => {
            let g = u(f32::from_bits(w(0)));
            [g, g, g, 255]
        }
        _ => {
            let g = t.iter().copied().max().unwrap_or(0);
            [g, g, g, 255]
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum ImageKey {
    Resource(usize),
    Placed(PlacedKey),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Place {
    Image { key: ImageKey, mip: u32, layer: u32 },
    Buffer { address: u64, size: u64 },
}

/// One view a pass declares.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct Operand {
    pub(super) out: bool,
    pub(super) slot: String,
    pub(super) place: Place,
}

/// A line of the map: text, or a sample whose content is known after the submission.
enum Line {
    Text(String),
    Image(String, Sample),
    Buffer(String, u64, u64),
}

/// A host-visible buffer holding the samples of a submission.
struct Chunk {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    used: u64,
}

/// Rows of an image copied to a host buffer.
struct Sample {
    chunk: usize,
    offset: u64,
    size: u64,
    format: vk::Format,
    bytes: u32,
    width: u32,
    rows: u32,
    stride: u64,
    png: Option<PathBuf>,
    /// Block-compressed: `width` and `rows` count blocks and `bytes` is one block.
    compressed: bool,
}

/// A run of draws on the same attachments.
struct Group {
    number: u32,
    key: Vec<u64>,
    outputs: Vec<Operand>,
    /// Every shader resource of the run's draws, listed at its end.
    inputs: Vec<Operand>,
    pipelines: BTreeMap<String, u32>,
    results: BTreeMap<String, u32>,
}

/// The state of the map (empty, and nothing allocated, unless a frame is armed).
#[derive(Default)]
pub(super) struct PassMap {
    active: bool,
    full: HashSet<u32>,
    /// Every pass keeps every row and writes its images (the arm file says `all`).
    full_all: bool,
    next: u32,
    lines: Vec<Line>,
    group: Option<Group>,
    /// Images sampled in this frame.
    seen: HashSet<Place>,
    held: u64,
    chunks: Vec<Chunk>,
    /// Descriptor pages already looked up: whether they are mapped (a frame reads hundreds of
    /// thousands of descriptors).
    pages: HashMap<u64, bool>,
    /// Why the command being recorded was skipped.
    skipped: Option<String>,
    /// Why a root table found no view: descriptors on unreadable pages, not views, views
    /// without a place.
    probe: std::cell::Cell<[u32; 3]>,
    /// Resources named so far, so each keeps one short name in the file.
    names: HashMap<ImageKey, usize>,
}

impl PassMap {
    /// The replay skipped the command it is recording.
    pub(super) fn note_skip(&mut self, why: &str) {
        if self.active {
            self.skipped = Some(super::number_pattern(why));
        }
    }

    fn text(&mut self, t: String) {
        self.lines.push(Line::Text(t));
    }

    fn place_name(&mut self, place: Place) -> String {
        match place {
            Place::Image { key, mip, .. } => format!("{} mip {mip}", self.name(key)),
            Place::Buffer { address, .. } => format!("buffer {address:#x}"),
        }
    }

    fn name(&mut self, key: ImageKey) -> String {
        let n = self.names.len();
        let n = *self.names.entry(key).or_insert(n);
        match key {
            ImageKey::Resource(r) => format!("img{n} (res {r:#x})"),
            ImageKey::Placed((a, _)) => format!("img{n} (placed {a:#x})"),
        }
    }
}

/// Whether the page at `page` can be read. A descriptor heap is not always title memory, so
/// the memory table of the title cannot tell, and a reserved page is mapped without access:
/// the kernel copies one byte and fails instead of faulting.
fn readable(page: u64) -> bool {
    let mut byte = 0u8;
    let local = libc::iovec {
        iov_base: (&raw mut byte).cast(),
        iov_len: 1,
    };
    let remote = libc::iovec {
        iov_base: page as *mut libc::c_void,
        iov_len: 1,
    };
    // SAFETY: the kernel writes at most the one byte of `byte` and only checks `remote`.
    unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) == 1 }
}

pub(super) fn is_work(c: &Command) -> bool {
    matches!(
        c,
        Command::Draw { .. }
            | Command::DrawIndexed { .. }
            | Command::Dispatch { .. }
            | Command::DispatchMesh { .. }
            | Command::DispatchMeshX { .. }
            | Command::ExecuteIndirect { .. }
            | Command::ClearRenderTarget { .. }
            | Command::ClearDepthStencil { .. }
            | Command::ClearUav { .. }
            | Command::CopyBufferRegion { .. }
            | Command::CopyResource { .. }
            | Command::CopyTextureRegion { .. }
            | Command::CopyMemory { .. }
            | Command::FillMemory { .. }
            | Command::ResolveSubresource { .. }
    )
}

pub(super) fn is_draw(c: &Command) -> bool {
    matches!(
        c,
        Command::Draw { .. }
            | Command::DrawIndexed { .. }
            | Command::DispatchMesh { .. }
            | Command::DispatchMeshX { .. }
    )
}

impl VkBackend<'_> {
    pub(super) fn bound_pipeline(&self) -> Option<&'static PipelineData> {
        let p = self.draw.list.pipeline;
        // SAFETY: the pointer was recorded from a live pipeline object of ours.
        (p != 0).then(|| unsafe { pipeline_data(p) }).flatten()
    }

    /// The place a view names, for an output (`out`) or an input.
    fn place_of(&self, v: &View, out: bool) -> Option<Place> {
        match v {
            View::Shader(res, _) | View::Unordered(res, _, _) => {
                let res = *res;
                let (rd, address) = info_of_checked(res as *mut _)?;
                if rd.dimension == DIMENSION_BUFFER {
                    return Some(Place::Buffer {
                        address,
                        size: rd.width,
                    });
                }
                let (mip, layer) = match (v, self.images.get(&res).and_then(Option::as_ref)) {
                    (View::Unordered(_, _, w), Some(t)) => {
                        let r = uav_range(t.img(), *w);
                        (r.0, r.1)
                    }
                    _ => (0, 0),
                };
                Some(Place::Image {
                    key: ImageKey::Resource(res),
                    mip,
                    layer,
                })
            }
            View::Placed(_, rd, vd) => {
                let desc = placed_desc(rd);
                let address = u64::from(vd[10]) | u64::from(vd[11]) << 32;
                if address == 0 {
                    return None;
                }
                if desc.dimension == DIMENSION_BUFFER {
                    return Some(Place::Buffer {
                        address,
                        size: desc.width,
                    });
                }
                let key = (address, *rd);
                let (mip, layer) = match self.placed.get(&key).and_then(Option::as_ref) {
                    Some(t) if out => {
                        let mut w = [0u32; 10];
                        w.copy_from_slice(&vd[..10]);
                        let r = uav_range(t.img(), (w[1] != 0).then_some(w));
                        (r.0, r.1)
                    }
                    _ => (0, 0),
                };
                Some(Place::Image {
                    key: ImageKey::Placed(key),
                    mip,
                    layer,
                })
            }
            _ => None,
        }
    }

    /// The shader resources and unordered access views the bound pipeline's root arguments
    /// declare.
    fn root_operands(&self, pd: &PipelineData, pages: &mut HashMap<u64, bool>) -> Vec<Operand> {
        let args = if pd.graphics.is_some() {
            &self.draw.list.root
        } else {
            &self.draw.list.croot
        };
        let mut found: Vec<Operand> = Vec::new();
        let mut add = |out: bool, slot: String, place: Option<Place>| {
            if place.is_none() {
                self.pm.probe.set({
                    let mut p = self.pm.probe.get();
                    p[2] += 1;
                    p
                });
            }
            if let Some(place) = place {
                if !found.iter().any(|o| o.out == out && o.place == place) {
                    found.push(Operand { out, slot, place });
                }
            }
        };
        // Descriptors are 32 bytes at a 32 byte alignment: none straddles a page.
        let probe = &self.pm.probe;
        let bump = |i: usize| {
            let mut p = probe.get();
            p[i] += 1;
            probe.set(p);
        };
        let mut read = |at: u64| {
            let page = at & !4095;
            let ok = *pages.entry(page).or_insert_with(|| readable(page));
            if !ok {
                bump(0);
                return None;
            }
            let v = view(at);
            if v.is_none() {
                bump(1);
            }
            v
        };
        match &pd.root {
            Some(rs) => {
                for (i, p) in rs.parameters.iter().enumerate() {
                    let i = i as u32;
                    match &p.binding {
                        Binding::Table(ranges) => {
                            let Some(&base) = args.tables.get(&i) else {
                                continue;
                            };
                            let mut next = 0u32;
                            for r in ranges {
                                let first = if r.offset == u32::MAX { next } else { r.offset };
                                next = first.saturating_add(r.count);
                                // D3D12 range types: 0 SRV, 1 UAV, 2 CBV, 3 sampler.
                                if r.kind > 1 {
                                    continue;
                                }
                                let n = if r.count == u32::MAX {
                                    UNBOUNDED_CAP
                                } else {
                                    r.count.min(RANGE_CAP)
                                };
                                for k in 0..n {
                                    let at = base + 32 * u64::from(first.saturating_add(k));
                                    let Some(v) = read(at) else { continue };
                                    let out = r.kind == 1;
                                    let reg = r.base_register + k;
                                    let c = if out { 'u' } else { 't' };
                                    let byte = at.wrapping_sub(base);
                                    add(
                                        out,
                                        // the byte offset is what the shader's loads show
                                        format!("table {i} {c}{reg} space {} @{byte:#x}", r.space),
                                        self.place_of(&v, out),
                                    );
                                }
                            }
                        }
                        Binding::Descriptor { kind, register, .. } if *kind >= 3 => {
                            let Some(&address) = args.views.get(&i) else {
                                continue;
                            };
                            add(
                                *kind == 4,
                                format!("root {i} register {register}"),
                                Some(Place::Buffer {
                                    address,
                                    size: BUFFER_CAP.min(65536),
                                }),
                            );
                        }
                        _ => {}
                    }
                }
            }
            None => {
                for (&i, &base) in &args.tables {
                    for k in 0..u64::from(RANGE_CAP) {
                        let Some(v) = read(base + 32 * k) else {
                            continue;
                        };
                        let out = matches!(v, View::Unordered(..) | View::Placed(true, ..));
                        add(out, format!("table {i} +{k}"), self.place_of(&v, out));
                    }
                }
            }
        }
        found
    }

    fn operands_of(&mut self, pd: Option<&PipelineData>) -> Vec<Operand> {
        let Some(pd) = pd else { return Vec::new() };
        let mut pages = std::mem::take(&mut self.pm.pages);
        self.pm.probe.set([0; 3]);
        let found = self.root_operands(pd, &mut pages);
        self.pm.pages = pages;
        found
    }

    /// The views a dispatch, indirect execution, clear, copy or resolve declares, for the
    /// debug view outside a mapped frame.
    pub(super) fn written_by(&mut self, c: &Command) -> Vec<Operand> {
        let v = match c {
            Command::Dispatch { .. } | Command::ExecuteIndirect { .. } => {
                let pd = self.bound_pipeline();
                let mut v = self.operands_of(pd);
                if pd.is_some_and(|pd| pd.graphics.is_some()) {
                    v.extend(self.attachments());
                }
                v
            }
            _ => self.transfer_operands(c),
        };
        // the page cache only holds for a submission: a mapped frame clears it itself
        if !self.pm.active {
            self.pm.pages.clear();
        }
        v
    }

    /// The image behind a view's key, if the replay holds one.
    pub(super) fn title_image(&self, key: ImageKey) -> Option<&TitleImage> {
        match key {
            ImageKey::Resource(r) => self.images.get(&r),
            ImageKey::Placed(k) => self.placed.get(&k),
        }
        .and_then(Option::as_ref)
    }

    /// The attachments bound for draws.
    pub(super) fn attachments(&self) -> Vec<Operand> {
        let mut v = Vec::new();
        for (i, t) in self.draw.list.targets().iter().enumerate() {
            if let Some(t) = *t {
                let desc = (t.described != 0).then_some(t.desc);
                let (mip, layer) = match self.images.get(&t.resource).and_then(Option::as_ref) {
                    Some(im) => {
                        let r = view_range(im.img(), desc, false);
                        (r.0, r.1)
                    }
                    None => (0, 0),
                };
                v.push(Operand {
                    out: true,
                    slot: format!("rt{i}"),
                    place: Place::Image {
                        key: ImageKey::Resource(t.resource),
                        mip,
                        layer,
                    },
                });
            }
        }
        if let Some(t) = self.draw.list.depth() {
            v.push(Operand {
                out: true,
                slot: "depth".into(),
                place: Place::Image {
                    key: ImageKey::Resource(t.resource),
                    mip: 0,
                    layer: 0,
                },
            });
        }
        v
    }

    /// What a clear, copy or resolve writes and reads.
    fn transfer_operands(&self, c: &Command) -> Vec<Operand> {
        use crate::d3d12::command::CopyLocation as L;
        let whole = |res: usize, sub: u32| -> Option<Place> {
            let (rd, address) = info_of_checked(res as *mut _)?;
            if rd.dimension == DIMENSION_BUFFER {
                return Some(Place::Buffer {
                    address,
                    size: rd.width,
                });
            }
            let mips = super::replay::mip_count(&rd).max(1);
            Some(Place::Image {
                key: ImageKey::Resource(res),
                mip: sub % mips,
                layer: sub / mips,
            })
        };
        let range = |res: usize, offset: u64, len: u64| {
            info_of_checked(res as *mut _).map(|(_, a)| Place::Buffer {
                address: a + offset,
                size: len,
            })
        };
        let location = |l: &L| match l {
            L::Subresource { resource, index } => whole(*resource, *index),
            _ => None,
        };
        let mut pairs: Vec<(bool, Option<Place>)> = Vec::new();
        match c {
            Command::ClearRenderTarget { view, .. } | Command::ClearDepthStencil { view, .. } => {
                pairs.push((true, view.and_then(|t| whole(t.resource, 0))))
            }
            Command::ClearUav {
                cpu_handle,
                gpu_handle,
                resource,
                ..
            } => {
                let v = [*cpu_handle, *gpu_handle].into_iter().find_map(view);
                let place = v
                    .and_then(|v| self.place_of(&v, true))
                    .or_else(|| whole(*resource, 0));
                pairs.push((true, place));
            }
            Command::CopyBufferRegion {
                dst,
                dst_offset,
                src,
                src_offset,
                len,
            } => {
                pairs.push((false, range(*src, *src_offset, *len)));
                pairs.push((true, range(*dst, *dst_offset, *len)));
            }
            Command::CopyResource { dst, src, .. } => {
                pairs.push((false, whole(*src, 0)));
                pairs.push((true, whole(*dst, 0)));
            }
            Command::CopyTextureRegion { dst, src, .. } => {
                pairs.push((false, location(src)));
                pairs.push((true, location(dst)));
            }
            Command::ResolveSubresource {
                dst,
                dst_sub,
                src,
                src_sub,
                ..
            } => {
                pairs.push((false, whole(*src, *src_sub)));
                pairs.push((true, whole(*dst, *dst_sub)));
            }
            Command::CopyMemory { dst, src, len, .. } => {
                for (out, address) in [(false, *src), (true, *dst)] {
                    pairs.push((
                        out,
                        Some(Place::Buffer {
                            address,
                            size: *len,
                        }),
                    ));
                }
            }
            Command::FillMemory { address, size, .. } => pairs.push((
                true,
                Some(Place::Buffer {
                    address: *address,
                    size: *size,
                }),
            )),
            _ => {}
        }
        pairs
            .into_iter()
            .filter_map(|(out, p)| {
                p.map(|place| Operand {
                    out,
                    slot: if out { "dst" } else { "src" }.into(),
                    place,
                })
            })
            .collect()
    }

    /// Adds the line of `o`, sampling its content (an image: now, into the submission).
    fn sample(&mut self, d: &Device, cb: vk::CommandBuffer, pass: u32, k: usize, o: &Operand) {
        let way = if o.out { "out" } else { "in " };
        let (key, mip, layer) = match o.place {
            Place::Buffer { address, size } => {
                let head = format!("  {way} {}: buffer {address:#x} +{size}", o.slot);
                self.pm.lines.push(Line::Buffer(head, address, size));
                return;
            }
            Place::Image { key, mip, layer } => (key, mip, layer),
        };
        let name = self.pm.name(key);
        if let ImageKey::Resource(r) = key {
            // what was written through an unordered access view of a depth plane
            if self.depth_behind(r) {
                self.end_rendering(d, cb);
                self.update_depth(d, cb, r);
            }
        }
        let found = match key {
            ImageKey::Resource(r) => self.images.get(&r),
            ImageKey::Placed(k) => self.placed.get(&k),
        };
        let Some(t) = found.and_then(Option::as_ref) else {
            let desc = match key {
                ImageKey::Resource(r) => info_of_checked(r as *mut _).map(|i| i.0),
                ImageKey::Placed((_, words)) => Some(placed_desc(&words)),
            };
            let desc = desc.map_or_else(String::new, |d| {
                format!(
                    " ({}x{}x{} format {} flags {:#x} mips {})",
                    d.width, d.height, d.depth_or_array_size, d.format, d.flags, d.mip_levels
                )
            });
            self.pm
                .text(format!("  {way} {}: {name} has no image{desc}", o.slot));
            return;
        };
        let (img, gpu_owned) = (t.img(), t.gpu_owned);
        let (mip, layer) = (mip.min(img.mips - 1), layer.min(img.layers - 1));
        let (w, h) = (mip_size(img.width, mip), mip_size(img.height, mip));
        let head = format!(
            "  {way} {}: {name} {w}x{h}x{} {:?} mip {mip} layer {layer} ({})",
            o.slot,
            img.depth,
            img.info.format,
            if gpu_owned { "gpu" } else { "host" }
        );
        if img.info.compressed {
            let full = self.pm.full_all || self.pm.full.contains(&pass);
            let (bw, bh) = block_dims(w, h);
            let block = img.info.bytes;
            let rows = sample_rows(bh, full);
            let stride = u64::from(bw) * u64::from(block);
            let size = stride * rows.len() as u64;
            if size == 0 || self.pm.held + size > MAX_BYTES {
                self.pm.text(format!("{head}: not sampled (byte cap)"));
                return;
            }
            let Some((chunk, offset, buffer)) = self.sample_space(size) else {
                self.pm.text(format!("{head}: no buffer"));
                return;
            };
            let z = (mip_size(img.depth, mip) / 2) as i32;
            // One row of blocks per region; the last one may be cut by the image edge.
            let regions: Vec<vk::BufferImageCopy> = rows
                .iter()
                .enumerate()
                .map(|(i, &by)| vk::BufferImageCopy {
                    buffer_offset: offset + stride * i as u64,
                    buffer_row_length: bw * 4,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: mip,
                        base_array_layer: layer,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D {
                        x: 0,
                        y: (by * 4) as i32,
                        z,
                    },
                    image_extent: vk::Extent3D {
                        width: w,
                        height: (h - by * 4).min(4),
                        depth: 1,
                    },
                })
                .collect();
            self.end_rendering(d, cb);
            global_barrier(d, cb);
            // SAFETY: as for an uncompressed image below; the buffer holds `size` bytes.
            unsafe {
                d.cmd_copy_image_to_buffer(
                    cb,
                    img.image,
                    vk::ImageLayout::GENERAL,
                    buffer,
                    &regions,
                )
            };
            global_barrier(d, cb);
            self.pm.held += size;
            self.pm.lines.push(Line::Image(
                head,
                Sample {
                    chunk,
                    offset,
                    size,
                    format: img.info.format,
                    bytes: block,
                    width: bw,
                    rows: rows.len() as u32,
                    stride,
                    png: None,
                    compressed: true,
                },
            ));
            return;
        }
        let depth = img.info.aspect.contains(vk::ImageAspectFlags::DEPTH);
        let bytes = if !depth {
            img.info.bytes
        } else if matches!(
            img.info.format,
            vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT
        ) {
            2
        } else {
            4
        };
        let full = self.pm.full_all || self.pm.full.contains(&pass);
        let rows = sample_rows(h, full);
        let stride = (u64::from(w) * u64::from(bytes)).next_multiple_of(u64::from(bytes) * 4);
        let size = stride * rows.len() as u64;
        if size == 0 || self.pm.held + size > MAX_BYTES {
            self.pm.text(format!("{head}: not sampled (byte cap)"));
            return;
        }
        let Some((chunk, offset, buffer)) = self.sample_space(size) else {
            self.pm.text(format!("{head}: no buffer"));
            return;
        };
        // A volume is looked at in its middle slice.
        let z = (mip_size(img.depth, mip) / 2) as i32;
        let regions: Vec<vk::BufferImageCopy> = rows
            .iter()
            .enumerate()
            .map(|(i, &y)| vk::BufferImageCopy {
                buffer_offset: offset + stride * i as u64,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: if depth {
                        vk::ImageAspectFlags::DEPTH
                    } else {
                        vk::ImageAspectFlags::COLOR
                    },
                    mip_level: mip,
                    base_array_layer: layer,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D {
                    x: 0,
                    y: y as i32,
                    z,
                },
                image_extent: vk::Extent3D {
                    width: w,
                    height: 1,
                    depth: 1,
                },
                ..Default::default()
            })
            .collect();
        self.end_rendering(d, cb);
        global_barrier(d, cb);
        // SAFETY: `cb` is recording outside rendering; the image is in GENERAL and the buffer
        // holds `size` bytes, freed after the submission.
        unsafe {
            d.cmd_copy_image_to_buffer(cb, img.image, vk::ImageLayout::GENERAL, buffer, &regions)
        };
        global_barrier(d, cb);
        self.pm.held += size;
        let png = full.then(dir).flatten().map(|dir| {
            dir.join(format!(
                "frame_{:05}_pass_{pass:04}_{k}.png",
                self.frames + 1
            ))
        });
        self.pm.lines.push(Line::Image(
            head,
            Sample {
                chunk,
                offset,
                size,
                format: img.info.format,
                bytes,
                width: w,
                rows: rows.len() as u32,
                stride,
                png,
                compressed: false,
            },
        ));
    }

    /// Room for `size` bytes in the shared buffers: chunk, offset and its buffer.
    fn sample_space(&mut self, size: u64) -> Option<(usize, u64, vk::Buffer)> {
        // A multiple of every texel size (1, 2, 4, 8, 12, 16) and of 4.
        const ALIGN: u64 = 48;
        if let Some((i, c)) = self.pm.chunks.iter_mut().enumerate().next_back() {
            let at = c.used.next_multiple_of(ALIGN);
            if at + size <= c.size {
                c.used = at + size;
                return Some((i, at, c.buffer));
            }
        }
        let n = size.max(CHUNK);
        let (buffer, memory) = self.host_buffer(n)?;
        self.pm.chunks.push(Chunk {
            buffer,
            memory,
            size: n,
            used: size,
        });
        Some((self.pm.chunks.len() - 1, 0, buffer))
    }

    fn host_buffer(&self, size: u64) -> Option<(vk::Buffer, vk::DeviceMemory)> {
        let g = self.gpu;
        let d = &g.device;
        // SAFETY: created, bound and returned whole; destroyed on every failure.
        unsafe {
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(vk::BufferUsageFlags::TRANSFER_DST),
                    None,
                )
                .ok()?;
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
                d.destroy_buffer(buffer, None);
                return None;
            };
            if d.bind_buffer_memory(buffer, memory, 0).is_err() {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
                return None;
            }
            Some((buffer, memory))
        }
    }

    /// Samples the inputs among `operands` that nothing sampled in this frame yet.
    fn sample_inputs(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        pass: u32,
        operands: &[Operand],
    ) {
        for (k, o) in operands.iter().enumerate().filter(|(_, o)| !o.out) {
            if self.pm.seen.insert(o.place) {
                self.sample(d, cb, pass, 100 + k, o);
            } else {
                let what = self.pm.place_name(o.place);
                self.pm
                    .text(format!("  in  {}: {what} (shown above)", o.slot));
            }
        }
    }

    fn sample_outputs(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        pass: u32,
        operands: &[Operand],
    ) {
        for (k, o) in operands.iter().enumerate().filter(|(_, o)| o.out) {
            self.pm.seen.insert(o.place);
            self.sample(d, cb, pass, k, o);
        }
    }

    /// Ends the run of draws: its summary, then its attachments and unordered outputs.
    pub(super) fn pass_map_flush(&mut self, d: &Device, cb: vk::CommandBuffer) {
        let Some(g) = self.pm.group.take() else {
            return;
        };
        let mut t = format!("  end of pass {}: {:?}", g.number, g.results);
        for (p, n) in &g.pipelines {
            let _ = write!(t, "\n  pipeline {p} x{n}");
        }
        self.pm.text(t);
        for o in &g.inputs {
            let what = self.pm.place_name(o.place);
            self.pm.text(format!("  in  {}: {what} (read)", o.slot));
        }
        self.sample_outputs(d, cb, g.number, &g.outputs);
    }

    /// Before `c` is recorded (its list state is already folded in).
    pub(super) fn pass_map_before(&mut self, d: &Device, cb: vk::CommandBuffer, c: &Command) {
        if !self.pm.active || !is_work(c) {
            return;
        }
        self.pm.skipped = None;
        if self.pm.next >= MAX_PASSES {
            return;
        }
        let pd = self.bound_pipeline();
        if is_draw(c) {
            let mut outputs = self.attachments();
            let operands = self.operands_of(pd);
            // The attachments decide the run; unordered outputs add up inside it.
            let key = self.draw.list.target_key();
            if self.pm.group.as_ref().is_none_or(|g| g.key != key) {
                self.pass_map_flush(d, cb);
                let number = self.pm.next;
                self.pm.next += 1;
                self.pm.text(format!("pass {number} draws"));
                self.pm.group = Some(Group {
                    number,
                    key,
                    outputs: Vec::new(),
                    inputs: Vec::new(),
                    pipelines: BTreeMap::new(),
                    results: BTreeMap::new(),
                });
            }
            // An input is sampled before the first draw that reads it.
            let number = self.pm.group.as_ref().map_or(0, |g| g.number);
            for (k, o) in operands.iter().enumerate().filter(|(_, o)| !o.out) {
                if self.pm.seen.insert(o.place) {
                    self.sample(d, cb, number, 100 + k, o);
                }
                if let Some(g) = self.pm.group.as_mut() {
                    if !g.inputs.iter().any(|x| x.place == o.place) {
                        g.inputs.push(o.clone());
                    }
                }
            }
            outputs.extend(operands.into_iter().filter(|o| o.out));
            let name = self.describe_bound_pipeline();
            if let Some(g) = self.pm.group.as_mut() {
                *g.pipelines.entry(name).or_default() += 1;
                for o in outputs {
                    if !g.outputs.iter().any(|x| x.place == o.place) {
                        g.outputs.push(o);
                    }
                }
            }
            return;
        }
        self.pass_map_flush(d, cb);
        let number = self.pm.next;
        let operands = match c {
            Command::Dispatch { .. } | Command::ExecuteIndirect { .. } => {
                let mut v = self.operands_of(pd);
                if let Command::ExecuteIndirect {
                    arguments,
                    offset,
                    count,
                    count_offset,
                    ..
                } = c
                {
                    for (slot, res, at) in [
                        ("indirect arguments", *arguments, *offset),
                        ("indirect count", *count, *count_offset),
                    ] {
                        if res != 0 {
                            if let Some((_, a)) = info_of_checked(res as *mut _) {
                                v.push(Operand {
                                    out: false,
                                    slot: slot.into(),
                                    place: Place::Buffer {
                                        address: a + at,
                                        size: 256,
                                    },
                                });
                            }
                        }
                    }
                }
                if pd.is_some_and(|pd| pd.graphics.is_some()) {
                    v.extend(self.attachments());
                }
                v
            }
            _ => self.transfer_operands(c),
        };
        let mut head: String = format!("{c:?}").chars().take(200).collect();
        if matches!(
            c,
            Command::Dispatch { .. } | Command::ExecuteIndirect { .. }
        ) {
            let _ = write!(head, " pipeline {}", self.describe_bound_pipeline());
        }
        self.pm.text(format!("pass {number} {head}"));
        if let (Command::Dispatch { .. }, Some(pd), true) = (c, pd, operands.is_empty()) {
            let parameters = pd.root.as_ref().map(|r| &r.parameters);
            let t = format!(
                "  no declared view: root signature {parameters:?}\n  arguments {:?}\n  descriptors: {} on unreadable pages, {} not views, {} views without a place",
                self.draw.list.croot,
                self.pm.probe.get()[0],
                self.pm.probe.get()[1],
                self.pm.probe.get()[2]
            );
            self.pm.text(t);
        }
        self.sample_inputs(d, cb, number, &operands);
    }

    /// After `c` is recorded.
    pub(super) fn pass_map_after(&mut self, d: &Device, cb: vk::CommandBuffer, c: &Command) {
        if !self.pm.active || !is_work(c) || self.pm.next >= MAX_PASSES {
            return;
        }
        let result = match self.pm.skipped.take() {
            Some(why) => format!("skipped: {why}"),
            None => "replayed".into(),
        };
        if is_draw(c) {
            if let Some(g) = self.pm.group.as_mut() {
                *g.results.entry(result).or_default() += 1;
            }
            return;
        }
        let number = self.pm.next;
        self.pm.next += 1;
        // The views are read again: an image may only exist since the command was recorded.
        let operands = match c {
            Command::Dispatch { .. } | Command::ExecuteIndirect { .. } => {
                let pd = self.bound_pipeline();
                let mut v = self.operands_of(pd);
                if pd.is_some_and(|pd| pd.graphics.is_some()) {
                    v.extend(self.attachments());
                }
                v
            }
            _ => self.transfer_operands(c),
        };
        self.pm.text(format!("  {result}"));
        self.sample_outputs(d, cb, number, &operands);
    }

    /// After a submission completed: reads the samples and the buffers into text.
    pub(super) fn pass_map_resolve(&mut self) {
        if !self.pm.active {
            return;
        }
        // host work on the GPU thread: a stall only while a title thread waits for it
        let _busy = nativ64::stall::busy();
        let d = self.gpu.device.clone();
        let pm = &mut self.pm;
        for line in &mut pm.lines {
            let text = match line {
                Line::Text(_) => continue,
                Line::Buffer(head, address, size) => {
                    let n = (*size).min(BUFFER_CAP) as usize;
                    if n == 0 || !committed(*address as usize, n) {
                        format!("{head}: not readable")
                    } else {
                        // SAFETY: committed, readable memory.
                        let b = unsafe { std::slice::from_raw_parts(*address as *const u8, n) };
                        match b.iter().filter(|&&x| x != 0).count() {
                            0 => format!("{head}: ALL ZERO ({n} bytes looked at)"),
                            z => {
                                // NATIV64_PASS_MAP_HEX=1 (diagnostic): the first 48 bytes as hex.
                                let hex: String =
                                    if std::env::var_os("NATIV64_PASS_MAP_HEX").is_some() {
                                        let h: String =
                                            b.iter().take(48).map(|x| format!("{x:02x}")).collect();
                                        format!(", first {h}")
                                    } else {
                                        String::new()
                                    };
                                format!("{head}: nonzero bytes {z}/{n}{hex}")
                            }
                        }
                    }
                }
                Line::Image(head, s) => {
                    let mut text = format!("{head}: not read");
                    if let Some(c) = pm.chunks.get(s.chunk) {
                        // SAFETY: the submission completed; the memory is host visible and
                        // holds the sample at `offset`; it is unmapped before the next map.
                        unsafe {
                            if let Ok(p) = d.map_memory(
                                c.memory,
                                s.offset,
                                s.size,
                                vk::MemoryMapFlags::empty(),
                            ) {
                                let all =
                                    std::slice::from_raw_parts(p.cast::<u8>(), s.size as usize);
                                let used = (u64::from(s.width) * u64::from(s.bytes)) as usize;
                                let tight: Vec<u8> = all
                                    .chunks(s.stride as usize)
                                    .flat_map(|r| &r[..used])
                                    .copied()
                                    .collect();
                                d.unmap_memory(c.memory);
                                let texels = u64::from(s.width) * u64::from(s.rows);
                                text = if s.compressed {
                                    format!("{head}: {}", block_summary(&tight))
                                } else {
                                    format!(
                                        "{head}: {}",
                                        summary(s.format, s.bytes, &tight, texels)
                                    )
                                };
                                if let Some(path) = &s.png {
                                    png_of(path, s, &tight);
                                }
                            }
                        }
                    }
                    text
                }
            };
            *line = Line::Text(text);
        }
        for c in pm.chunks.drain(..) {
            // SAFETY: the submission completed and every sample was read.
            unsafe {
                d.destroy_buffer(c.buffer, None);
                d.free_memory(c.memory, None);
            }
        }
        pm.held = 0;
        pm.pages.clear();
    }

    /// A frame was presented: writes the map in progress, and starts one if armed.
    pub(super) fn pass_map_present(&mut self, planes: &[(usize, Option<Rect>)]) {
        let Some(dir) = dir() else { return };
        if self.pm.active {
            // the sample submission and the map file: a stall only while a title waits
            let _busy = nativ64::stall::busy();
            let shown: Vec<Operand> = planes
                .iter()
                .enumerate()
                .map(|(i, &(r, _))| Operand {
                    out: true,
                    slot: format!("plane {i}"),
                    place: Place::Image {
                        key: ImageKey::Resource(r),
                        mip: 0,
                        layer: 0,
                    },
                })
                .collect();
            if self.pm.next >= MAX_PASSES {
                self.pm.text("cut: the pass cap was reached".into());
            }
            self.pm.text("present".into());
            let gpu = self.gpu;
            if let Err(e) =
                gpu.submit_once(|d, cb| self.sample_outputs(d, cb, self.pm.next, &shown))
            {
                log_once(format!("pass map: the present sample failed: {e}"));
            }
            self.pass_map_resolve();
            let mut out = String::new();
            for l in &self.pm.lines {
                if let Line::Text(t) = l {
                    out.push_str(t);
                    out.push('\n');
                }
            }
            let path = dir.join(format!("frame_{:05}_passes.txt", self.frames));
            match std::fs::write(&path, out) {
                Ok(()) => eprintln!(
                    "nativ64-gpu: pass map of frame {} ({} passes) in {}",
                    self.frames,
                    self.pm.next,
                    path.display()
                ),
                Err(e) => log_once(format!("cannot write {}: {e}", path.display())),
            }
            self.pm = PassMap::default();
        }
        let arm = dir.join("arm");
        if let Ok(text) = std::fs::read_to_string(&arm) {
            if std::fs::remove_file(&arm).is_ok() {
                self.pass_map_arm_now(&text);
            }
        }
    }

    /// Maps the next frame whole, as an arm file holding `text` would: pass numbers, or `all`.
    /// Does nothing without `NATIV64_PASS_MAP`.
    pub(super) fn pass_map_arm_now(&mut self, text: &str) {
        let Some(dir) = dir() else { return };
        let _ = std::fs::create_dir_all(dir);
        self.pm.active = true;
        self.pm.full = parse_full(text);
        self.pm.full_all = text.contains("all");
    }

    #[cfg(test)]
    pub(super) fn pass_map_arm(&mut self) {
        self.pm.active = true;
    }

    #[cfg(test)]
    pub(super) fn pass_map_text(&self) -> String {
        self.pm
            .lines
            .iter()
            .filter_map(|l| match l {
                Line::Text(t) => Some(t.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn png_of(path: &Path, s: &Sample, data: &[u8]) {
    let rgba: Vec<u8> = data
        .chunks_exact(s.bytes as usize)
        .flat_map(|t| to_rgb8(s.format, t))
        .collect();
    if let Err(e) = write_png(path, s.width, s.rows, &rgba) {
        log_once(format!("cannot write {}: {e}", path.display()));
    }
}

#[cfg(test)]
mod tests {
    use super::super::replay::tests::{rtv, texture};
    use super::super::tests::gpu_or_skip;
    use super::*;

    #[test]
    fn full_passes_parsing() {
        assert!(parse_full("").is_empty());
        let f = parse_full("12, 40\n7");
        assert_eq!(f, HashSet::from([7, 12, 40]));
        assert_eq!(parse_full("1-3,7"), HashSet::from([1, 2, 3, 7]));
    }

    #[test]
    fn block_geometry() {
        assert_eq!(block_dims(1, 1), (1, 1));
        assert_eq!(block_dims(4, 8), (1, 2));
        assert_eq!(block_dims(2049, 5), (513, 2));
        assert_eq!(block_summary(&[0; 16]), "ALL ZERO (16 bytes looked at)");
        let mut b = [0u8; 16];
        b[1] = 0xab;
        b[9] = 1;
        assert_eq!(
            block_summary(&b),
            "nonzero bytes 2/16, first 00ab000000000000"
        );
    }

    #[test]
    fn rows_sampled() {
        assert_eq!(sample_rows(4, false), [0, 1, 2, 3]);
        let r = sample_rows(1080, false);
        assert_eq!(r.len(), ROWS as usize);
        assert!(r.windows(2).all(|w| w[0] < w[1]) && r[0] < 34 && r[31] < 1080);
        assert_eq!(sample_rows(1080, true).len(), 1080);
    }

    #[test]
    fn summaries_name_channels() {
        let f = vk::Format::R8G8B8A8_UNORM;
        assert_eq!(summary(f, 4, &[0; 8], 2), "ALL ZERO (2 texels)");
        let s = summary(f, 4, &[0, 0, 0, 0, 1, 0, 0, 255], 2);
        assert_eq!(s, "nonzero 1/2, per channel [1, 0, 0, 1], first 010000ff");
        let packed = (3u32 << 30).to_le_bytes();
        assert_eq!(
            channels(vk::Format::A2B10G10R10_UNORM_PACK32, &packed),
            (8, 4)
        );
    }

    #[test]
    fn picture_values() {
        assert_eq!(half(0x3c00), 1.0);
        assert_eq!(small_float(15 << 6, 11), 1.0);
        let t = [0x00, 0x3c, 0, 0, 0x00, 0x38, 0, 0];
        assert_eq!(
            to_rgb8(vk::Format::R16G16B16A16_SFLOAT, &t),
            [255, 0, 127, 255]
        );
    }

    #[test]
    fn only_readable_pages_are_read() {
        let b = Box::new([0u8; 32]);
        assert!(readable(b.as_ptr() as u64 & !4095));
        assert!(!readable(0x1000));
        // SAFETY: a new anonymous page without access, unmapped before the end.
        unsafe {
            let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
            let p = libc::mmap(std::ptr::null_mut(), 4096, libc::PROT_NONE, flags, -1, 0);
            assert_ne!(p, libc::MAP_FAILED);
            assert!(!readable(p as u64));
            libc::munmap(p, 4096);
        }
    }

    #[test]
    fn a_clear_is_mapped_with_its_content() {
        let Some(gpu) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&gpu);
        let tex = texture(8, 4, 28, 1);
        let handle = rtv(tex);
        b.pass_map_arm();
        let clear = |color| Command::ClearRenderTarget {
            handle,
            view: crate::d3d12::descriptor::render_target_view(handle),
            color,
            rects: Vec::new(),
        };
        b.execute(&[vec![clear([0.0; 4]), clear([1.0, 0.0, 0.0, 0.0])]]);
        let text = b.pass_map_text();
        assert!(text.contains("pass 0 ClearRenderTarget"), "{text}");
        assert!(text.contains("ALL ZERO (32 texels)"), "{text}");
        assert!(
            text.contains("nonzero 32/32, per channel [32, 0, 0, 0]"),
            "{text}"
        );
    }
}
