//! The live frame capture (the writing side; the format is `crate::capture::file`).
//!
//! `NATIV64_CAPTURE_FRAME=<n>` arms it: the window opens right after the present that brings
//! the presented-frame count to `n` or more, and closes after the next present, which writes
//! the objects and ends the capture (one per run). `NATIV64_CAPTURE_DIR` names the directory
//! (default `<cache>/nativ64/capture-<n>`, outside any checkout). Unset, the cost is one thread-local
//! flag read at each execute and note site.
//!
//! In the window every read of title memory the backend makes is *noted* (`note(addr, len)`);
//! the first note of a 64 KiB granule within an execute copies it at once (only committed
//! pages), deduplicated against the last copy of that granule, compressed and appended to the
//! file, so a capture never holds more than a granule in memory. The GPU thread records before
//! it submits and the title does not touch memory the GPU reads until a fence says the work is
//! done, so a copy made while recording is the memory as the execute started.
//!
//! The state lives on the GPU thread (a thread-local): every execute, present and note comes
//! from it, and tests that capture do not meet each other.

use super::draw::DrawSkips;
use super::log_once;
use super::replay::{TitleImage, VkBackend};
use crate::capture::file::{
    bitmap, CaptureWriter, Event, Header, ImageHeader, LiveStats, Objects, GRANULE, PAGE,
};
use crate::capture::objects::{
    CommandSignatureCapture, PipelineCapture, QueryHeapCapture, RootSignatureCapture,
};
use crate::d3d12::command::{Command, Rect};
use ash::vk;
use nativ64::api_ms_win_core_memory as table;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// The most one note covers (bigger is a mistake of the caller, not memory worth copying).
const NOTE_CAP: u64 = 1 << 32;
/// The most device memory one image readback may take.
const IMAGE_CAP: u64 = 1 << 30;

enum Phase {
    /// The environment has not been read.
    Unset,
    Off,
    Armed {
        dir: PathBuf,
        frame: u64,
    },
    Open(Box<Live>),
    /// The capture was written (or failed): nothing more.
    Done,
}

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static PHASE: RefCell<Phase> = const { RefCell::new(Phase::Unset) };
}

/// One capture per run when the environment arms it.
static TAKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Arms a capture of the frame after the present that reaches `frame` presented frames, on
/// this thread, into `dir` (tests; the environment does the same at the first present).
#[cfg(test)]
pub(super) fn arm(dir: PathBuf, frame: u64) {
    PHASE.with(|p| *p.borrow_mut() = Phase::Armed { dir, frame });
}

fn env_arm() -> Phase {
    let Some(n) = std::env::var("NATIV64_CAPTURE_FRAME")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
    else {
        return Phase::Off;
    };
    if TAKEN.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return Phase::Off;
    }
    let dir = std::env::var_os("NATIV64_CAPTURE_DIR")
        .filter(|d| !d.is_empty())
        .map_or_else(|| default_dir(n), PathBuf::from);
    Phase::Armed { dir, frame: n }
}

/// The default capture directory: outside any checkout, so that the title's memory it holds can
/// never be committed (`$XDG_CACHE_HOME`, else `$HOME/.cache`, else the temporary directory).
fn default_dir(n: u64) -> PathBuf {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|d| !d.is_empty())
                .map(|h| PathBuf::from(h).join(".cache"))
        })
        .unwrap_or_else(std::env::temp_dir);
    base.join("nativ64").join(format!("capture-{n}"))
}

/// Notes a read of `len` bytes of title memory at `addr`.
#[inline]
pub(super) fn note(addr: u64, len: u64) {
    if ACTIVE.with(Cell::get) {
        note_slow(addr, len);
    }
}

/// [`note`] for each `(address, length)` of `spans`; the spans are not walked while no window
/// is open.
pub(super) fn note_all(spans: impl Iterator<Item = (u64, u64)>) {
    if ACTIVE.with(Cell::get) {
        for (addr, len) in spans {
            note_slow(addr, len);
        }
    }
}

#[cold]
fn note_slow(addr: u64, len: u64) {
    PHASE.with(|p| {
        if let Ok(mut p) = p.try_borrow_mut() {
            if let Phase::Open(live) = &mut *p {
                live.note_range(addr, len);
            }
        }
    });
}

/// An execute is about to be recorded.
#[inline]
pub(super) fn execute_begin(lists: &[Vec<Command>]) {
    if ACTIVE.with(Cell::get) {
        with_live(|l| l.begin_execute(lists));
    }
}

/// The execute has been recorded and has run.
#[inline]
pub(super) fn execute_end(lists: &[Vec<Command>]) {
    if ACTIVE.with(Cell::get) {
        with_live(|l| l.end_execute(lists));
    }
}

fn with_live(f: impl FnOnce(&mut Live)) {
    PHASE.with(|p| {
        let mut p = p.borrow_mut();
        let failed = if let Phase::Open(l) = &mut *p {
            f(l);
            l.failed.take()
        } else {
            None
        };
        if let Some(e) = failed {
            eprintln!("nativ64-gpu: capture failed: {e}");
            *p = Phase::Done;
            ACTIVE.with(|a| a.set(false));
        }
    });
}

/// The objects the commands name that are not in a live set, snapshotted the first time a
/// command names them: the title may free one before the window closes, and its vtable word
/// outlives the free, so a read at close could not tell it from a live object. `None` is an
/// address that is not one of ours. (An address freed and reused inside the window keeps its
/// first snapshot: shortcut.)
#[derive(Default)]
struct Named {
    pipelines: BTreeMap<usize, Option<PipelineCapture>>,
    root_signatures: BTreeMap<usize, Option<RootSignatureCapture>>,
    command_signatures: BTreeMap<usize, Option<CommandSignatureCapture>>,
    query_heaps: BTreeMap<usize, Option<QueryHeapCapture>>,
}

impl Named {
    fn scan(&mut self, lists: &[Vec<Command>]) {
        use crate::d3d12::{pipeline, query, rootobj, signature};
        for c in lists.iter().flatten() {
            match c {
                Command::SetPipeline { pipeline } | Command::ClearState { pipeline } => {
                    self.pipelines
                        .entry(*pipeline)
                        .or_insert_with(|| pipeline::snapshot_pipeline(*pipeline));
                }
                Command::RootSignature { signature, .. } => {
                    self.root_signatures
                        .entry(*signature)
                        .or_insert_with(|| rootobj::snapshot_root_signature(*signature));
                }
                Command::ExecuteIndirect { signature, .. } => {
                    self.command_signatures
                        .entry(*signature)
                        .or_insert_with(|| signature::snapshot_command_signature(*signature));
                }
                Command::BeginQuery { heap, .. }
                | Command::EndQuery { heap, .. }
                | Command::ResolveQueries { heap, .. } => {
                    self.query_heaps
                        .entry(*heap)
                        .or_insert_with(|| query::snapshot_query_heap(*heap));
                }
                _ => {}
            }
        }
    }
}

/// An open capture window.
struct Live {
    w: CaptureWriter,
    started: std::time::Instant,
    frame: u64,
    stats: super::ReplayStats,
    named: Named,
    /// `(addr, len)` notes already handled in this execute.
    seen: crate::fx::HashSet<(u64, u64)>,
    /// Granule addresses copied in this execute.
    copied: crate::fx::HashSet<u64>,
    /// The ids of the granules valid at the start of this execute.
    refs: Vec<u32>,
    /// The window-start notes belong to the first execute.
    preamble: bool,
    /// Memory the descriptor heaps own (not in the title's table): `(start, len)`.
    owned: Vec<(usize, usize)>,
    buf: Vec<u8>,
    executes: u32,
    failed: Option<String>,
}

impl Live {
    fn note_range(&mut self, addr: u64, len: u64) {
        if len == 0 || !self.seen.insert((addr, len)) {
            return;
        }
        let len = len.min(NOTE_CAP);
        let end = addr.saturating_add(len);
        let mut g = addr & !(GRANULE as u64 - 1);
        while g < end {
            if self.copied.insert(g) {
                self.copy_granule(g);
            }
            let Some(next) = g.checked_add(GRANULE as u64) else {
                break;
            };
            g = next;
        }
    }

    fn readable(&self, page: usize) -> bool {
        table::is_committed(page, PAGE)
            || self
                .owned
                .iter()
                .any(|&(s, n)| s <= page && page + PAGE <= s + n)
    }

    fn copy_granule(&mut self, g: u64) {
        if self.failed.is_some() {
            return;
        }
        let base = g as usize;
        let map = if table::is_committed(base, GRANULE) {
            0xffff
        } else {
            bitmap(|i| self.readable(base + i * PAGE))
        };
        if map == 0 {
            return;
        }
        self.buf.fill(0);
        let mut i = 0;
        while i < GRANULE / PAGE {
            if map >> i & 1 == 0 {
                i += 1;
                continue;
            }
            let first = i;
            while i < GRANULE / PAGE && map >> i & 1 == 1 {
                i += 1;
            }
            let (at, len) = (base + first * PAGE, (i - first) * PAGE);
            // Held while the bytes are copied: a title thread freeing them waits.
            let _pin = table::pin_committed(at, len);
            // SAFETY: every page of the run is committed (or a heap's own memory), as the
            // bitmap says; pool pages the title never wrote are taken as zeros.
            unsafe {
                match crate::xmem::copy_skipping_holes(at, len) {
                    Some(v) => self.buf[first * PAGE..][..len].copy_from_slice(&v),
                    None => std::ptr::copy_nonoverlapping(
                        at as *const u8,
                        self.buf.as_mut_ptr().add(first * PAGE),
                        len,
                    ),
                }
            }
        }
        match self.w.add_granule(g, map, &self.buf) {
            Ok(id) => self.refs.push(id),
            Err(e) => self.failed = Some(e.to_string()),
        }
    }

    fn begin_execute(&mut self, lists: &[Vec<Command>]) {
        let _busy = nativ64::stall::busy();
        if self.preamble {
            self.preamble = false;
        } else {
            self.seen.clear();
            self.copied.clear();
            self.refs.clear();
        }
        self.owned = crate::d3d12::descriptor::heap_ranges();
        self.named.scan(lists);
        for h in crate::capture::live_heaps() {
            if let Some(c) = crate::d3d12::descriptor::snapshot_heap(h) {
                self.note_range(c.memory.0, c.memory.1);
            }
        }
    }

    fn end_execute(&mut self, lists: &[Vec<Command>]) {
        let e = Event::Execute {
            lists: lists.to_vec(),
            granules: std::mem::take(&mut self.refs),
        };
        self.executes += 1;
        if let Err(err) = self.w.push_event(&e) {
            self.failed = Some(err.to_string());
        }
        // the next execute starts clean (a present in between notes nothing)
        self.seen.clear();
        self.copied.clear();
    }

    fn objects(&self) -> Objects {
        use crate::d3d12::{descriptor, resource};
        Objects {
            resources: crate::capture::live_resources()
                .into_iter()
                .filter_map(resource::snapshot_resource)
                .collect(),
            heaps: crate::capture::live_heaps()
                .into_iter()
                .filter_map(descriptor::snapshot_heap)
                .collect(),
            pipelines: self.named.pipelines.values().flatten().cloned().collect(),
            root_signatures: self
                .named
                .root_signatures
                .values()
                .flatten()
                .cloned()
                .collect(),
            command_signatures: self
                .named
                .command_signatures
                .values()
                .flatten()
                .cloned()
                .collect(),
            query_heaps: self.named.query_heaps.values().flatten().cloned().collect(),
            views: descriptor::snapshot_views(),
        }
    }
}

/// Bytes of a `w` x `h` x `d` subresource as `vkCmdCopyImageToBuffer` packs it: `bytes` per
/// texel, or per 4 x 4 block (partial blocks at the edge count whole) when `compressed`.
pub(super) fn sub_len(compressed: bool, w: u32, h: u32, d: u32, bytes: u32) -> u64 {
    let (w, h) = if compressed {
        (w.div_ceil(4), h.div_ceil(4))
    } else {
        (w, h)
    };
    u64::from(w) * u64::from(h) * u64::from(d) * u64::from(bytes)
}

/// Bytes of one texel of the depth aspect of a depth format.
pub(super) fn depth_bytes(f: vk::Format) -> u32 {
    match f {
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => 2,
        _ => 4,
    }
}

fn mib(b: u64) -> f64 {
    b as f64 / f64::from(1 << 20)
}

impl VkBackend<'_> {
    /// The end of `present_planes` (which counted the frame): opens the window when the armed
    /// frame is reached, closes it on the present after.
    pub(super) fn capture_present_end(&mut self, planes: &[(usize, Option<Rect>)]) {
        let taken = PHASE.with(|p| {
            let mut p = p.borrow_mut();
            if matches!(*p, Phase::Unset) {
                *p = env_arm();
            }
            match &*p {
                Phase::Armed { frame, .. } if self.frames >= *frame => {
                    Some(std::mem::replace(&mut *p, Phase::Off))
                }
                Phase::Open(_) => Some(std::mem::replace(&mut *p, Phase::Off)),
                _ => None,
            }
        });
        let next = match taken {
            Some(Phase::Armed { dir, .. }) => {
                let _busy = nativ64::stall::busy();
                self.capture_open(dir)
            }
            Some(Phase::Open(live)) => {
                let _busy = nativ64::stall::busy();
                ACTIVE.with(|a| a.set(false));
                self.capture_close(*live, planes);
                Phase::Done
            }
            _ => return,
        };
        let open = matches!(next, Phase::Open(_));
        PHASE.with(|p| *p.borrow_mut() = next);
        ACTIVE.with(|a| a.set(open));
    }

    fn capture_open(&mut self, dir: PathBuf) -> Phase {
        let started = std::time::Instant::now();
        let header = Header {
            frame: self.frames,
            device: self.gpu.name().to_string(),
        };
        let w = match CaptureWriter::create(&dir, &header) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("nativ64-gpu: capture: cannot create {}: {e}", dir.display());
                return Phase::Done;
            }
        };
        let mut live = Box::new(Live {
            w,
            started,
            frame: self.frames,
            stats: self.stats,
            named: Named::default(),
            seen: Default::default(),
            copied: Default::default(),
            refs: Vec::new(),
            preamble: true,
            owned: crate::d3d12::descriptor::heap_ranges(),
            buf: vec![0; GRANULE],
            executes: 0,
            failed: None,
        });
        if let Err(e) = self.capture_images(&mut live) {
            eprintln!("nativ64-gpu: capture failed: {e}");
            return Phase::Done;
        }
        // the textures the first frame of the window may upload from, whichever draws name them
        let (now, mut notes) = (self.frames, Vec::new());
        for t in self.images.values().chain(self.placed.values()).flatten() {
            let recent =
                t.frame == super::replay::NEVER || t.frame == now || t.frame.wrapping_add(1) == now;
            if let (false, true, Some(l)) = (t.gpu_owned, recent, &t.layout) {
                notes.push((t.address, l.size));
            }
        }
        for (a, n) in notes {
            live.note_range(a, n);
        }
        match live.failed.take() {
            Some(e) => {
                eprintln!("nativ64-gpu: capture failed: {e}");
                Phase::Done
            }
            None => Phase::Open(live),
        }
    }

    /// Streams every GPU-owned image to `images.bin`, one at a time.
    fn capture_images(&self, live: &mut Live) -> crate::capture::file::FileResult<()> {
        let mut keys: Vec<usize> = self
            .images
            .iter()
            .filter(|(_, t)| t.as_ref().is_some_and(|t| t.gpu_owned))
            .map(|(&k, _)| k)
            .collect();
        keys.sort_unstable();
        for res in keys {
            let Some(Some(t)) = self.images.get(&res) else {
                continue;
            };
            if t.desc.sample_count > 1 {
                log_once(format!(
                    "capture: a multisampled image ({:#x}) is not captured",
                    res
                ));
                continue;
            }
            let Some((regions, bytes)) = self.read_image(t) else {
                log_once(format!("capture: image {res:#x} could not be read back"));
                continue;
            };
            live.w.begin_image(&ImageHeader {
                obj: res,
                address: t.address,
                desc: t.desc,
                format: t.info.format.as_raw(),
            })?;
            for (aspect, mip, layer, at, len) in regions {
                live.w
                    .add_image_sub(aspect.as_raw(), mip, layer, &bytes[at..at + len])?;
            }
            live.w.end_image()?;
        }
        Ok(())
    }

    /// Every subresource of `t` raw as `vkCmdCopyImageToBuffer` gives it: the regions
    /// `(aspect, mip, layer, offset, length)` and the bytes.
    #[allow(clippy::type_complexity)]
    fn read_image(
        &self,
        t: &TitleImage,
    ) -> Option<(Vec<(vk::ImageAspectFlags, u32, u32, usize, usize)>, Vec<u8>)> {
        let img = t.img();
        let mut aspects = Vec::new();
        if t.info.aspect.contains(vk::ImageAspectFlags::COLOR) {
            aspects.push((vk::ImageAspectFlags::COLOR, t.info.bytes));
        } else {
            if t.info.aspect.contains(vk::ImageAspectFlags::DEPTH) {
                aspects.push((vk::ImageAspectFlags::DEPTH, depth_bytes(t.info.format)));
            }
            if t.info.aspect.contains(vk::ImageAspectFlags::STENCIL) {
                aspects.push((vk::ImageAspectFlags::STENCIL, 1));
            }
        }
        let mut regions = Vec::new();
        let mut copies = Vec::new();
        let mut total = 0u64;
        for (aspect, bytes) in aspects {
            for layer in 0..img.layers {
                for mip in 0..img.mips {
                    let (w, h, d) = (
                        super::replay::mip_size(img.width, mip),
                        super::replay::mip_size(img.height, mip),
                        super::replay::mip_size(img.depth, mip),
                    );
                    let len = sub_len(t.info.compressed, w, h, d, bytes);
                    copies.push(vk::BufferImageCopy {
                        buffer_offset: total,
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: aspect,
                            mip_level: mip,
                            base_array_layer: layer,
                            layer_count: 1,
                        },
                        image_extent: vk::Extent3D {
                            width: w,
                            height: h,
                            depth: d,
                        },
                        ..Default::default()
                    });
                    regions.push((aspect, mip, layer, total as usize, len as usize));
                    total += len.next_multiple_of(16);
                }
            }
        }
        if total == 0 || total > IMAGE_CAP {
            return None;
        }
        let g = self.gpu;
        let d = &g.device;
        // SAFETY: the buffer and its memory are destroyed before returning; the copy has
        // completed when `submit_once` returns.
        unsafe {
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(total)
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
            let mut out = None;
            if d.bind_buffer_memory(buffer, memory, 0).is_ok() {
                let done = g.submit_once(|d, cb| {
                    d.cmd_copy_image_to_buffer(
                        cb,
                        t.image,
                        vk::ImageLayout::GENERAL,
                        buffer,
                        &copies,
                    )
                });
                if done.is_ok() {
                    if let Ok(p) = d.map_memory(memory, 0, total, vk::MemoryMapFlags::empty()) {
                        let mut v = vec![0u8; total as usize];
                        std::ptr::copy_nonoverlapping(p.cast::<u8>(), v.as_mut_ptr(), v.len());
                        d.unmap_memory(memory);
                        out = Some((regions, v));
                    }
                }
            }
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
            out
        }
    }

    /// The window's present: the last event, the live plane dumps, the objects, the files.
    fn capture_close(&mut self, mut live: Live, planes: &[(usize, Option<Rect>)]) {
        let (now, before) = (self.stats, live.stats);
        let (a, b): (DrawSkips, DrawSkips) = (now.draw_skips, before.draw_skips);
        let stats = LiveStats {
            drawn: now.drawn - before.drawn,
            skip_pipeline: a.pipeline - b.pipeline,
            skip_memory: a.memory - b.memory,
            skip_target: a.target - b.target,
            skip_state: a.state - b.state,
            dispatched: now.dispatched - before.dispatched,
        };
        let present = Event::Present {
            planes: planes.to_vec(),
            stats,
        };
        if let Err(e) = live.w.push_event(&present) {
            eprintln!("nativ64-gpu: capture failed: {e}");
            return;
        }
        // the live plane hashes, to compare a replay with
        let dir = live.w.dir().to_path_buf();
        let live_dir = dir.join("live");
        let mut text = format!("frame {}\n", self.frames);
        match std::fs::create_dir_all(&live_dir) {
            Err(e) => eprintln!(
                "nativ64-gpu: capture: cannot create {}: {e}",
                live_dir.display()
            ),
            Ok(()) => {
                let mut items = Vec::new();
                for (i, &(res, rect)) in planes.iter().enumerate() {
                    match self.read_back(res) {
                        Some(rb) => {
                            text.push_str(&format!(
                                "plane {i} res {res:#x} rect {rect:?} {:?} {}x{} hash {:016x}\n",
                                rb.format,
                                rb.width,
                                rb.height,
                                super::present::hash64(&rb.bytes)
                            ));
                            items.push((rb, format!("_p{i}")));
                        }
                        None => text.push_str(&format!(
                            "plane {i} res {res:#x} rect {rect:?}: no colour image\n"
                        )),
                    }
                }
                // A capture's dumps are complete before the caller goes on, and an explicit
                // dump is never dropped: drain the queue first so the submit cannot find it full.
                if !items.is_empty() {
                    self.flush_dumps();
                    self.submit_dump(&live_dir, items);
                }
                self.flush_dumps();
            }
        }
        text.push_str(&format!(
            "drawn={} skips=pipe:{},mem:{},target:{},state:{}\n",
            stats.drawn,
            stats.skip_pipeline,
            stats.skip_memory,
            stats.skip_target,
            stats.skip_state
        ));
        if let Err(e) = std::fs::write(dir.join("live.txt"), text) {
            eprintln!("nativ64-gpu: capture: cannot write live.txt: {e}");
        }
        let objects = live.objects();
        let n_objects = objects.resources.len()
            + objects.heaps.len()
            + objects.pipelines.len()
            + objects.root_signatures.len()
            + objects.command_signatures.len()
            + objects.query_heaps.len();
        let views = objects.views.len();
        let (executes, frame, started) = (live.executes, live.frame, live.started);
        let (granules, raw, written) = (live.w.granules, live.w.memory_raw, live.w.memory_written);
        let (images, image_bytes) = (live.w.images_written, live.w.image_bytes);
        if let Err(e) = live.w.finish(&objects) {
            eprintln!("nativ64-gpu: capture failed: {e}");
            return;
        }
        eprintln!(
            "nativ64-gpu: capture frame {frame} -> {}: {executes} executes, {granules} granules \
             ({:.1} MiB raw / {:.1} MiB written), {images} images ({:.1} MiB), {n_objects} \
             objects, {views} views, {:.1} s",
            dir.display(),
            mib(raw),
            mib(written),
            mib(image_bytes),
            started.elapsed().as_secs_f64()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::draw::tests::title_memory;
    use super::super::replay::tests::{buffer, rtv, texture};
    use super::super::tests::{gpu_changes_lock, gpu_or_skip};
    use super::super::VkBackend;
    use super::*;
    use crate::capture::file::CaptureReader;
    use crate::d3d12::descriptor::create_shader_resource_view;
    use crate::d3d12::resource::ResourceDesc;

    fn title_page(fill: impl Fn(usize) -> u8) -> u64 {
        let a = table::alloc(
            0,
            GRANULE * 2,
            table::MEM_RESERVE | table::MEM_COMMIT,
            0x04,
            None,
        )
        .unwrap();
        // SAFETY: just committed, `GRANULE * 2` bytes.
        let s = unsafe { std::slice::from_raw_parts_mut(a as *mut u8, GRANULE * 2) };
        for (i, b) in s.iter_mut().enumerate() {
            *b = fill(i);
        }
        a as u64
    }

    #[test]
    fn a_frame_is_captured_and_read_back() {
        let _changes = gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let dir = std::env::temp_dir().join(format!("nativ64-livecap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut b = VkBackend::new(&g);
        let pattern = |i: usize| (i * 7 + (i >> 12)) as u8;
        let src = title_page(pattern);
        let dst = title_page(|_| 0);
        // SAFETY: the pages were committed above.
        let (src_mem, dst_mem) = unsafe {
            (
                std::slice::from_raw_parts_mut(src as *mut u8, 256),
                std::slice::from_raw_parts_mut(dst as *mut u8, 256),
            )
        };
        let (src_res, dst_res) = (buffer(src_mem), buffer(dst_mem));
        let target = texture(16, 8, 28, 1);
        let handle = rtv(target);
        let clear = |color| Command::ClearRenderTarget {
            handle,
            view: crate::d3d12::descriptor::render_target_view(handle),
            color,
            rects: vec![],
        };
        // frame 1 makes the render target GPU-owned; the capture opens after its present
        b.execute(&[vec![clear([1.0, 0.0, 0.0, 1.0])]]);
        arm(dir.clone(), 1);
        b.present(target, None, None);
        assert!(ACTIVE.with(Cell::get), "the window is open");
        let copy = Command::CopyBufferRegion {
            dst: dst_res,
            dst_offset: 0,
            src: src_res,
            src_offset: 0,
            len: 256,
        };
        let lists = vec![vec![
            copy,
            Command::Barriers(vec![]),
            clear([0.0, 1.0, 0.0, 1.0]),
        ]];
        b.execute(&lists);
        b.present(target, None, None);
        assert!(!ACTIVE.with(Cell::get), "the window is closed");
        // SAFETY: committed memory.
        assert_eq!(dst_mem, src_mem, "the copy ran");

        let r = CaptureReader::open(&dir).unwrap();
        assert_eq!(r.header().frame, 1);
        let events: Vec<Event> = r.events().unwrap().map(|e| e.unwrap()).collect();
        assert_eq!(events.len(), 2);
        let Event::Execute {
            lists: got,
            granules,
        } = &events[0]
        else {
            panic!("an execute first: {events:?}");
        };
        assert_eq!(got, &lists);
        let find = |addr: u64, ids: &[u32]| {
            ids.iter()
                .map(|&id| r.granule(id).unwrap())
                .find(|g| g.addr == addr)
        };
        let g = find(src & !(GRANULE as u64 - 1), granules).expect("the source granule");
        assert_eq!(g.committed, 0xffff);
        let off = (src as usize) & (GRANULE - 1);
        let live = unsafe {
            std::slice::from_raw_parts((src & !(GRANULE as u64 - 1)) as *const u8, GRANULE)
        };
        assert_eq!(&g.data[off..off + 256], &live[off..off + 256]);
        let Event::Present { planes, .. } = &events[1] else {
            panic!("a present last");
        };
        assert_eq!(planes, &[(target, None)]);
        let objects = r.objects().unwrap();
        let res = objects
            .resources
            .iter()
            .find(|c| c.obj == target)
            .expect("the target resource");
        let want: ResourceDesc = resource_at_desc(target);
        assert_eq!(res.desc, want);
        assert!(objects.resources.iter().any(|c| c.obj == src_res));
        let images: Vec<_> = r.images().unwrap().map(|i| i.unwrap()).collect();
        let img = images
            .iter()
            .find(|i| i.header.obj == target)
            .expect("the GPU-owned target");
        assert_eq!(img.subs.len(), 1);
        assert_eq!(img.subs[0].data.len(), 16 * 8 * 4);
        // the first frame's clear: red
        assert!(img.subs[0].data.chunks(4).all(|p| p == [255, 0, 0, 255]));
        let text = std::fs::read_to_string(dir.join("live.txt")).unwrap();
        assert!(text.contains("plane 0") && text.contains("hash "), "{text}");
        assert!(dir.join("live").read_dir().unwrap().count() >= 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A buffer a shader reaches only through a view record translated before the window
    /// (a table view: no command of the window translates its memory).
    #[test]
    fn memory_behind_older_view_records_is_captured() {
        let _changes = gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let dir =
            std::env::temp_dir().join(format!("nativ64-capture-views-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let base = title_memory(&[0x5a; 2 * GRANULE]);
        let behind = base.next_multiple_of(GRANULE as u64);
        // SAFETY: committed title memory, at least a granule long from `behind`.
        let res = buffer(unsafe { std::slice::from_raw_parts_mut(behind as *mut u8, 4096) });
        let slot = Box::leak(Box::new([0u8; 64]));
        // structured: 16 elements of 16 bytes
        let desc = [0u32, 1, 0x1688, 0, 0, 0, 16, 16, 0, 0];
        // SAFETY: a live buffer resource, a valid description and a 64-byte slot.
        unsafe {
            create_shader_resource_view(
                std::ptr::null_mut(),
                res as *mut _,
                desc.as_ptr().cast(),
                slot.as_mut_ptr() as u64,
            )
        };
        let target = texture(16, 8, 28, 1);
        b.execute(&[vec![]]);
        assert!(b.draw.view_table().is_some());
        assert!(b.draw.view_spans().any(|(a, _)| a == behind));
        arm(dir.clone(), 1);
        b.present(target, None, None);
        b.execute(&[vec![]]);
        b.present(target, None, None);
        assert!(!ACTIVE.with(Cell::get), "the window is closed");

        let r = CaptureReader::open(&dir).unwrap();
        let Event::Execute { granules, .. } = r.events().unwrap().next().unwrap().unwrap() else {
            panic!("an execute first");
        };
        let g = granules
            .iter()
            .map(|&id| r.granule(id).unwrap())
            .find(|g| g.addr == behind)
            .expect("the memory behind the view");
        assert!(g.data[..256].iter().all(|&v| v == 0x5a));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn resource_at_desc(res: usize) -> ResourceDesc {
        // SAFETY: a live resource of ours.
        unsafe { crate::d3d12::resource::info_of(res as *mut _) }
            .expect("a resource")
            .0
    }

    #[test]
    fn block_compressed_subresources_are_counted_in_blocks() {
        assert_eq!(sub_len(false, 6, 5, 1, 4), 120);
        assert_eq!(sub_len(true, 16, 8, 1, 16), 4 * 2 * 16);
        // a mip smaller than a block, and a partial block at the edge
        assert_eq!(sub_len(true, 2, 1, 1, 8), 8);
        assert_eq!(sub_len(true, 6, 5, 1, 8), 2 * 2 * 8);
    }

    #[test]
    fn unarmed_costs_nothing_and_writes_nothing() {
        let _changes = gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        PHASE.with(|p| *p.borrow_mut() = Phase::Off);
        let target = texture(16, 8, 28, 1);
        b.present(target, None, None);
        assert!(!ACTIVE.with(Cell::get));
    }
}
