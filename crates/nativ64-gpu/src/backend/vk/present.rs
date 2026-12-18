//! `PresentX` on Vulkan: the first resource of plane 0 is blitted to the title's window and,
//! with a dump directory, written as a PNG (`frame_00001.png`, ...).

use super::log_once;
use super::replay::{Readback, VkBackend};
use crate::d3d12::command::Rect;
use ash::vk;
use nativ64::windowing::RawSurface;
use std::path::Path;

/// The window a frame goes to: its handle, host surface and client size.
#[derive(Clone, Copy)]
pub struct Window {
    pub hwnd: usize,
    pub surface: RawSurface,
    pub size: (u32, u32),
}

/// RGBA8 bytes of a read-back image, or None for formats the dump does not convert.
pub fn rgba8(rb: &Readback) -> Option<Vec<u8>> {
    match rb.format {
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => Some(rb.bytes.clone()),
        // Single-channel planes (video luma/chroma) show as grey.
        vk::Format::R8_UNORM => Some(rb.bytes.iter().flat_map(|&v| [v, v, v, 255]).collect()),
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => {
            let mut v = rb.bytes.clone();
            v.as_chunks_mut::<4>()
                .0
                .iter_mut()
                .for_each(|p| p.swap(0, 2));
            Some(v)
        }
        vk::Format::A2B10G10R10_UNORM_PACK32 => Some(
            rb.bytes
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| {
                    let v = u32::from_le_bytes(*p);
                    let c = |s: u32| (((v >> s) & 0x3ff) >> 2) as u8;
                    [c(0), c(10), c(20), 255]
                })
                .collect(),
        ),
        vk::Format::R16G16B16A16_SFLOAT => Some(
            rb.bytes
                .as_chunks::<8>()
                .0
                .iter()
                .flat_map(|p| {
                    let c = |i: usize| {
                        let v = f16_to_f32(u16::from_le_bytes([p[i * 2], p[i * 2 + 1]]));
                        (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
                    };
                    [c(0), c(1), c(2), 255]
                })
                .collect(),
        ),
        _ => None,
    }
}

/// Make a dumped picture opaque unless it is an overlay (`_p1` and up, whose alpha blends it
/// over the plane below). The display ignores the alpha of plane 0 and of the composed frame
/// (opaque swapchain), but titles leave per-pixel data there: a viewer that honours it shows
/// black shapes that are not on screen.
fn force_opaque(rgba: &mut [u8], suffix: &str) {
    if matches!(suffix, "" | "_p0") {
        rgba.as_chunks_mut::<4>()
            .0
            .iter_mut()
            .for_each(|p| p[3] = 255);
    }
}

/// An IEEE half as an f32.
fn f16_to_f32(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as f32);
    let v = match exp {
        0 => man * 2f32.powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    };
    if sign == 1 {
        -v
    } else {
        v
    }
}

/// `rgba` (`w` x `h`) reduced by an integer box factor until it is at most `max_h` rows high
/// (a 4K frame dumps as 1080p at most): the pixels, width and height.
pub fn downscale(rgba: Vec<u8>, w: u32, h: u32, max_h: u32) -> (Vec<u8>, u32, u32) {
    let f = h.div_ceil(max_h.max(1)).max(1);
    if f == 1 {
        return (rgba, w, h);
    }
    let (nw, nh) = (w / f, h / f);
    let mut out = Vec::with_capacity(nw as usize * nh as usize * 4);
    for y in 0..nh {
        for x in 0..nw {
            for c in 0..4usize {
                let mut sum = 0u32;
                for dy in 0..f {
                    for dx in 0..f {
                        let i = ((y * f + dy) as usize * w as usize + (x * f + dx) as usize) * 4;
                        sum += u32::from(rgba[i + c]);
                    }
                }
                out.push((sum / (f * f)) as u8);
            }
        }
    }
    (out, nw, nh)
}

/// FNV-1a of `bytes`, to tell two dumps apart in the log.
pub fn hash64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Write `rgba` (`w` x `h`, 4 bytes per pixel) as a PNG file.
pub fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut enc = png::Encoder::new(file, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header().map_err(std::io::Error::other)?;
    writer.write_image_data(rgba).map_err(std::io::Error::other)
}

/// One queued dump: the frame number (taken at the dump, not at the writing), the directory and
/// the images to write (`frame_N.png`, `frame_N_pI.png`), in order.
struct DumpJob {
    frame: u64,
    dir: std::path::PathBuf,
    items: Vec<(Readback, String)>,
}

enum DumpMsg {
    Job(DumpJob),
    /// Answered once every job queued before it is on disk.
    Flush(std::sync::mpsc::Sender<()>),
}

/// Convert, downscale, hash, log and write one dumped image (the old `write_dump`, on the dump
/// thread): same log line, same file name, same hash of the read-back bytes.
fn write_dump_image(frame: u64, dir: &Path, suffix: &str, rb: &Readback) {
    let Some(mut rgba) = rgba8(rb) else {
        log_once(format!("the dump does not convert {:?}", rb.format));
        return;
    };
    force_opaque(&mut rgba, suffix);
    let (rgba, w, h) = downscale(rgba, rb.width, rb.height, 1080);
    eprintln!(
        "dump frame {frame}{suffix}: {:?} {}x{} hash {:016x}",
        rb.format,
        rb.width,
        rb.height,
        hash64(&rb.bytes)
    );
    let path = dir.join(format!("frame_{frame:05}{suffix}.png"));
    if let Err(e) = write_png(&path, w, h, &rgba) {
        log_once(format!("cannot write {}: {e}", path.display()));
    }
}

/// One background thread writing the dumps: a bounded queue of `capacity` dumps. A periodic
/// dump is fed without blocking (a full queue skips it and counts it); an explicit one (a
/// replay, a frame asked for by number) blocks until the queue has room. Flushed where a dump
/// must be complete before the caller goes on.
#[derive(Clone)]
pub struct DumpWriter {
    tx: std::sync::mpsc::SyncSender<DumpMsg>,
    skipped: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

/// The writer the exit flush reaches without the backend lock (which the render thread may hold,
/// or have died holding): its own static handle, registered when the backend spawns it.
static EXIT_WRITER: std::sync::Mutex<Option<DumpWriter>> = std::sync::Mutex::new(None);

/// Register `w` as the writer the exit flush drains.
pub fn set_exit_writer(w: DumpWriter) {
    *EXIT_WRITER.lock().unwrap_or_else(|e| e.into_inner()) = Some(w);
}

/// The end of a run without the backend lock: drain the registered dump writer, giving up after
/// `limit` so a GPU that hangs (or a render thread that died holding the lock) cannot keep the
/// process from exiting.
pub fn flush_dumps_at_exit() {
    const LIMIT: std::time::Duration = std::time::Duration::from_secs(5);
    let w = EXIT_WRITER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if let Some(w) = w {
        if !w.flush_timeout(LIMIT) {
            eprintln!(
                "nativ64-gpu: the exit dump flush did not finish in 5 s; going on without it"
            );
        }
    }
}

impl DumpWriter {
    /// A writer with its own thread and a queue of `capacity` dumps.
    pub fn spawn(capacity: usize) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel(capacity);
        let skipped = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        std::thread::Builder::new()
            .name("nativ64-dump".into())
            .spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        DumpMsg::Job(job) => {
                            for (rb, suffix) in &job.items {
                                write_dump_image(job.frame, &job.dir, suffix, rb);
                            }
                        }
                        DumpMsg::Flush(reply) => {
                            let _ = reply.send(());
                        }
                    }
                }
            })
            .expect("the dump thread");
        Self { tx, skipped }
    }

    /// A writer whose queue nobody ever drains (tests): the flush can only time out.
    #[cfg(test)]
    pub(crate) fn stuck_for_test() -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::mem::forget(rx);
        let w = Self::from_sender(tx);
        // the queue is full as well: handing over the flush must not block either
        let full = w.tx.try_send(DumpMsg::Job(DumpJob {
            frame: 0,
            dir: std::path::PathBuf::new(),
            items: Vec::new(),
        }));
        assert!(full.is_ok());
        w
    }

    /// A writer over an existing channel (tests).
    #[cfg(test)]
    fn from_sender(tx: std::sync::mpsc::SyncSender<DumpMsg>) -> Self {
        Self {
            tx,
            skipped: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
        }
    }

    /// Queue one dump; false (and counted) when the queue already holds its capacity.
    pub fn submit(
        &self,
        frame: u64,
        dir: std::path::PathBuf,
        items: Vec<(Readback, String)>,
    ) -> bool {
        match self
            .tx
            .try_send(DumpMsg::Job(DumpJob { frame, dir, items }))
        {
            Ok(()) => true,
            Err(std::sync::mpsc::TrySendError::Full(_)) => {
                let n = self
                    .skipped
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    + 1;
                eprintln!("dump frame {frame} skipped: the dump queue is full ({n} skipped)");
                false
            }
            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => false,
        }
    }

    /// Queue one dump, waiting while the queue holds its capacity: an explicit dump (a replay, a
    /// frame asked for by number) is never dropped.
    pub fn submit_blocking(
        &self,
        frame: u64,
        dir: std::path::PathBuf,
        items: Vec<(Readback, String)>,
    ) {
        let _ = self.tx.send(DumpMsg::Job(DumpJob { frame, dir, items }));
    }

    /// Wait until every queued dump is written.
    pub fn flush(&self) {
        let (tx, rx) = std::sync::mpsc::channel();
        if self.tx.send(DumpMsg::Flush(tx)).is_ok() {
            let _ = rx.recv();
        }
    }

    /// Wait until every queued dump is written, at most `limit`; false when it did not finish.
    pub fn flush_timeout(&self, limit: std::time::Duration) -> bool {
        use std::sync::mpsc::TrySendError;
        let end = std::time::Instant::now() + limit;
        let (tx, rx) = std::sync::mpsc::channel();
        let mut msg = DumpMsg::Flush(tx);
        // a full queue behind a stuck writer must not block past the limit either
        loop {
            match self.tx.try_send(msg) {
                Ok(()) => break,
                Err(TrySendError::Disconnected(_)) => return true,
                Err(TrySendError::Full(_)) if std::time::Instant::now() >= end => return false,
                Err(TrySendError::Full(m)) => msg = m,
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        rx.recv_timeout(end.saturating_duration_since(std::time::Instant::now()))
            .is_ok()
    }

    /// The dumps skipped because the queue was full.
    #[cfg(test)]
    fn skipped(&self) -> u64 {
        self.skipped.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Set once a present came more than `NATIV64_DUMP_AFTER_SLOW=<ms>` after the previous one: from
/// then on every frame is dumped (frame numbers drift between runs, a stall marks a scene load).
static SLOW_SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The presented frame that came after the stall (0 until then).
pub static SLOW_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Note a present for `NATIV64_DUMP_AFTER_SLOW`.
fn note_present_time(frame: u64) {
    static THRESHOLD: std::sync::OnceLock<Option<u128>> = std::sync::OnceLock::new();
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let Some(ms) = *THRESHOLD.get_or_init(|| {
        std::env::var("NATIV64_DUMP_AFTER_SLOW")
            .ok()
            .and_then(|v| v.parse().ok())
    }) else {
        return;
    };
    let now = std::time::Instant::now();
    let mut last = LAST.lock().unwrap();
    let from: u64 = std::env::var("NATIV64_DUMP_FROM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if frame >= from
        && last.is_some_and(|t| now.duration_since(t).as_millis() > ms)
        && !SLOW_SEEN.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        SLOW_FRAME.store(frame, std::sync::atomic::Ordering::Relaxed);
    }
    *last = Some(now);
}

/// The presented frame `NATIV64_DUMP_EVERY_S` picked for a dump (0 until the first).
static TIMED_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `NATIV64_DUMP_EVERY_S=<s>` (seconds, may be fractional): the seconds between two timed dumps.
fn timed_period() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("NATIV64_DUMP_EVERY_S")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|s| s.is_finite() && *s > 0.0)
            .map(std::time::Duration::from_secs_f64)
    })
}

/// Whether a timed dump is due at `now`, the last one having been at `last` (None: none yet,
/// so the first present gets one).
fn timed_due(
    now: std::time::Instant,
    last: Option<std::time::Instant>,
    period: std::time::Duration,
) -> bool {
    last.is_none_or(|t| now.duration_since(t) >= period)
}

/// Picks the frame `frame` for a timed dump when the period has passed since the last one.
pub fn note_timed_dump(frame: u64) {
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let Some(period) = timed_period() else { return };
    let now = std::time::Instant::now();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if timed_due(now, *last, period) {
        *last = Some(now);
        TIMED_FRAME.store(frame, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Which presented frames are dumped: 1, 2, 4, 8, ... and every 60th, so a long run does not
/// fill the disk with 4K PNGs. `NATIV64_DUMP_FROM=<n>` skips the frames before `n` (a late frame
/// is then reached without paying for the dumps of the early ones). `NATIV64_DUMP_EVERY=<n>`
/// also keeps every `n`th frame (dense dumps around a moment of interest). With
/// `NATIV64_DUMP_EVERY_S=<s>` the 1, 2, 4, ... and every 60th frame schedule gives way to one
/// frame every `s` seconds of wall time (runs on a hidden workspace still get pictures).
pub fn dump_wanted(frame: u64) -> bool {
    if super::restore::replay_mode() {
        return true;
    }
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("NATIV64_DUMP_EVERY")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    });
    static FROM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let from = *FROM.get_or_init(|| {
        std::env::var("NATIV64_DUMP_FROM")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    });
    if std::env::var_os("NATIV64_DUMP_AFTER_SLOW").is_some() {
        // Waiting for the stall: no periodic dumps (each costs seconds and shifts the run); then
        // the dense dump, or only the frame `NATIV64_DUMP_DRAWS` names.
        return frame >= from
            && (super::inspect::is_draws_frame(frame)
                || (SLOW_SEEN.load(std::sync::atomic::Ordering::Relaxed)
                    && std::env::var_os("NATIV64_DUMP_DRAWS").is_none()));
    }
    if timed_period().is_some() {
        return frame >= from
            && (frame == TIMED_FRAME.load(std::sync::atomic::Ordering::Relaxed)
                || (every > 0 && frame.is_multiple_of(every)));
    }
    frame >= from
        && ((SLOW_SEEN.load(std::sync::atomic::Ordering::Relaxed)
            && std::env::var_os("NATIV64_DUMP_DRAWS").is_none())
            || frame.is_power_of_two()
            || frame.is_multiple_of(60)
            || (every > 0 && frame.is_multiple_of(every)))
}

/// The first of `planes` that `drawn` accepts, else the first plane (`planes` is not empty).
fn first_drawn(
    planes: &[(usize, Option<Rect>)],
    drawn: impl Fn(usize) -> bool,
) -> (usize, Option<Rect>) {
    planes
        .iter()
        .copied()
        .find(|&(r, _)| drawn(r))
        .unwrap_or(planes[0])
}

impl<'g> VkBackend<'g> {
    /// Dump presented images (see `dump_wanted`) as PNGs in `dir` (created when missing).
    pub fn set_dump_dir(&mut self, dir: std::path::PathBuf) {
        if let Err(e) = std::fs::create_dir_all(&dir) {
            log_once(format!("cannot create {}: {e}", dir.display()));
        }
        self.dump = Some(dir);
    }

    /// Frames presented so far.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Present `resource` (after the earlier submissions, which have completed): dump it, and
    /// blit `rect` of it (all when None) to `window`.
    pub fn present(&mut self, resource: usize, rect: Option<Rect>, window: Option<Window>) {
        self.present_planes(&[(resource, rect)], window);
    }

    /// Present `planes` (resource and source rectangle each): plane 0 alone, or plane 1 over
    /// plane 0 when both have an image (`composite.rs`), dumped and blitted to `window`.
    pub fn present_planes(&mut self, planes: &[(usize, Option<Rect>)], window: Option<Window>) {
        if planes.is_empty() {
            return;
        }
        let timed = self.overlay.is_some().then(std::time::Instant::now);
        self.present_counted(planes, window);
        self.capture_present_end(planes);
        if let (Some(o), Some(t0)) = (self.overlay.as_mut(), timed) {
            o.note_present(t0.elapsed().as_secs_f64() * 1e3);
        }
    }

    fn present_counted(&mut self, planes: &[(usize, Option<Rect>)], window: Option<Window>) {
        let _call = super::profile::call(true, super::profile::Step::Present);
        let remaps = crate::xmem::gpu_submission();
        self.draw.mem.drop_changed();
        self.frames += 1;
        self.draw.mem.end_frame();
        note_present_time(self.frames);
        note_timed_dump(self.frames);
        let _timer = super::profile::present_timer(self.frames);
        if let Some(t) = self.times.as_mut() {
            t.presented();
        }
        if self.frames.is_multiple_of(60) {
            super::profile::report(self.frames, 60);
            if let Some(t) = self.times.as_mut() {
                t.report();
            }
        }
        if self.frames.is_multiple_of(600)
            || (super::profile::enabled() && self.frames.is_multiple_of(60))
        {
            let line = self.memory_line();
            eprintln!("{line}");
        }
        self.pass_map_present(planes);
        let composed = self.compose_planes(planes);
        // Alone, the first plane that has an image (not always plane 0) and its rectangle.
        let (resource, rect) = first_drawn(planes, |r| self.colour_image(r).is_some());
        let Some((image, w, h)) = composed.or_else(|| self.colour_image(resource)) else {
            drop(remaps);
            if !self.debug_view_present(window) {
                log_once("PresentX of a resource nothing rendered to: nothing shown".into());
            }
            return;
        };
        let source_format = match composed {
            Some(_) => super::composite::COMPOSED_FORMAT,
            None => {
                self.images[&resource]
                    .as_ref()
                    .expect("a colour image")
                    .info
                    .format
            }
        };
        if let Some(dir) = self.dump.clone().filter(|_| dump_wanted(self.frames)) {
            let t = super::profile::start();
            // The readbacks stay here (they wait for the GPU); the converting, hashing and
            // PNG writing go to the dump thread as one job, skipped when its queue is full.
            let mut items: Vec<(Readback, String)> = Vec::new();
            match composed {
                Some(_) => {
                    if let Some(rb) = self.read_back_image(image, w, h, 4, source_format) {
                        items.push((rb, String::new()));
                    }
                }
                None => {
                    if let Some(rb) = self.read_back(resource) {
                        items.push((rb, String::new()));
                    }
                }
            }
            // Every plane on its own too (`frame_N_p0.png` is the 3D scene, `_p1` the UI).
            for (i, &(res, rect)) in planes.iter().enumerate() {
                if let Some(rb) = self.read_back(res) {
                    eprintln!(
                        "dump frame {} plane {i} res {res:#x} rect {rect:?}",
                        self.frames
                    );
                    items.push((rb, format!("_p{i}")));
                } else {
                    eprintln!(
                        "dump frame {} plane {i} res {res:#x}: no colour image",
                        self.frames
                    );
                }
            }
            if !items.is_empty() {
                self.submit_dump(&dir, items);
            }
            super::profile::stop(super::profile::Phase::Dump, t);
        }
        if self.inspecting_at_present() {
            self.dump_targets();
        }
        // the blit's own submission takes the gate again (`present_with`), not acquire or vsync
        drop(remaps);
        if self.debug_view_present(window) {
            return;
        }
        let Some(win) = window else { return };
        // The `NATIV64_OVERLAY` panel is drawn on the swapchain image here, at present only.
        let gpu = self.gpu;
        let mut overlay = self.overlay.take();
        let sample = overlay.as_mut().map(|o| {
            o.poll_gpu();
            let mut s = self.overlay_sample();
            o.fill_times(&mut s);
            o.drawn = (w, h);
            s.drawn = o.drawn;
            s.shown = win.size;
            s
        });
        let Some(sc) = self.window_swapchain(win, source_format) else {
            self.overlay = overlay;
            return;
        };
        // The source region: the rectangle clamped to the image, or all of it (the composed
        // image is already the planes' windows).
        let rect = if composed.is_some() { None } else { rect };
        let r = super::composite::source_window(rect, w, h);
        let mut shown = (0, 0);
        let result = sc.present_with(|d, cb, dst, _, extent| {
            shown = (extent.width, extent.height);
            let layer = vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            };
            // A 2D blit spans depth 0..1: a zero-thickness Z range breaks the blit VUIDs.
            let off = |x: i32, y: i32, z: i32| vk::Offset3D { x, y, z };
            let region = [vk::ImageBlit {
                src_subresource: layer,
                src_offsets: [off(r[0], r[1], 0), off(r[2], r[3], 1)],
                dst_subresource: layer,
                dst_offsets: [
                    off(0, 0, 0),
                    off(extent.width as i32, extent.height as i32, 1),
                ],
            }];
            // SAFETY: `cb` is recording; the source is in GENERAL, the target in
            // TRANSFER_DST_OPTIMAL; the source image outlives the submission.
            unsafe {
                d.cmd_blit_image(
                    cb,
                    image,
                    vk::ImageLayout::GENERAL,
                    dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                    vk::Filter::LINEAR,
                )
            };
            if let (Some(o), Some(s)) = (overlay.as_mut(), sample.as_ref()) {
                let panel = o
                    .panel(s, extent.height)
                    .map(|(rgba, pw, ph)| (rgba.clone(), *pw, *ph));
                if let Some((rgba, pw, ph)) = panel {
                    if let Some(up) = o.upload(gpu, (pw * ph * 4) as usize) {
                        super::overlay::record_panel(cb, d, dst, extent, up, &rgba, pw, ph);
                    }
                }
            }
        });
        if let Some(o) = overlay.as_mut() {
            o.shown = shown;
        }
        self.overlay = overlay;
        if let Err(e) = result {
            log_once(format!("present failed: {e}"));
        }
    }

    /// `NATIV64_DEBUG_VIEW`: its grid in place of the title's image. False without it, without
    /// a window, or when the frame had nothing it asks for.
    fn debug_view_present(&mut self, window: Option<Window>) -> bool {
        if self.view.is_none() {
            return false;
        }
        let dir = self.dump.clone().filter(|_| dump_wanted(self.frames));
        self.view_present(window, dir.as_deref())
    }

    /// The swapchain of `win` (made on first use), set up for images of `format`.
    pub(super) fn window_swapchain(
        &mut self,
        win: Window,
        format: vk::Format,
    ) -> Option<&mut super::Swapchain<'g>> {
        if !self.swapchains.contains_key(&win.hwnd) {
            let sc = match self
                .gpu
                .create_swapchain_for_format(win.surface, win.size, format)
            {
                Ok(sc) => Some(sc),
                Err(e) => {
                    log_once(format!("no swapchain for the window: {e}"));
                    None
                }
            };
            self.swapchains.insert(win.hwnd, sc);
        }
        let sc = self.swapchains.get_mut(&win.hwnd)?.as_mut()?;
        sc.set_source_format(format);
        sc.resize(win.size.0, win.size.1);
        Some(sc)
    }

    /// Queue a whole dump (the frame and its planes) for the background writer, numbered at the
    /// dump. A periodic dump is skipped and counted when the queue is full, never blocking the
    /// present; an explicit one (a replay, or the frame `NATIV64_DUMP_DRAWS` names) blocks
    /// until the queue has room, so it is always written.
    pub(super) fn submit_dump(&mut self, dir: &Path, items: Vec<(Readback, String)>) {
        let explicit = super::restore::replay_mode() || super::inspect::is_draws_frame(self.frames);
        let w = self.dump_writer.get_or_insert_with(|| {
            let w = DumpWriter::spawn(2);
            set_exit_writer(w.clone());
            w
        });
        if explicit {
            w.submit_blocking(self.frames, dir.to_path_buf(), items);
        } else {
            w.submit(self.frames, dir.to_path_buf(), items);
        }
    }

    /// Wait until every queued dump is on disk (a capture, a replay, the end of a run).
    pub fn flush_dumps(&mut self) {
        if let Some(w) = &self.dump_writer {
            w.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downscale_halves_a_4k_frame_to_1080p() {
        let (w, h) = (8, 4);
        let rgba: Vec<u8> = (0..w * h).flat_map(|i| [i as u8, 0, 0, 255]).collect();
        let (out, nw, nh) = downscale(rgba.clone(), w, h, 2);
        assert_eq!((nw, nh, out.len()), (4, 2, 32));
        assert_eq!(downscale(rgba.clone(), w, h, 4).1, w);
        // The first output pixel averages indices 0, 1, 8, 9.
        assert_eq!(out[0], 4);
    }

    #[test]
    fn frame_and_base_plane_dumps_are_opaque_overlays_keep_alpha() {
        for suffix in ["", "_p0"] {
            let mut px = [10, 20, 30, 0, 40, 50, 60, 85];
            force_opaque(&mut px, suffix);
            assert_eq!(px, [10, 20, 30, 255, 40, 50, 60, 255], "{suffix:?}");
        }
        let mut px = [10, 20, 30, 0];
        force_opaque(&mut px, "_p1");
        assert_eq!(px, [10, 20, 30, 0]);
    }

    #[test]
    fn halves_and_hashes_convert() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_ne!(hash64(&[1, 2]), hash64(&[2, 1]));
        let rb = Readback {
            width: 1,
            height: 1,
            format: vk::Format::R16G16B16A16_SFLOAT,
            bytes: vec![0, 0x3c, 0, 0, 0, 0x38, 0, 0],
        };
        assert_eq!(rgba8(&rb).unwrap(), vec![255, 0, 128, 255]);
    }

    #[test]
    fn alone_falls_back_to_the_first_drawn_plane() {
        let r: Rect = [0, 0, 4, 4];
        let planes = [(1, None), (2, Some(r))];
        assert_eq!(first_drawn(&planes, |x| x == 2), (2, Some(r)));
        assert_eq!(first_drawn(&planes, |_| true), (1, None));
        assert_eq!(first_drawn(&planes, |_| false), (1, None));
    }

    #[test]
    fn timed_dumps_follow_the_period() {
        use std::time::{Duration, Instant};
        let t = Instant::now();
        let p = Duration::from_secs(60);
        assert!(timed_due(t, None, p));
        assert!(!timed_due(t + Duration::from_secs(59), Some(t), p));
        assert!(timed_due(t + Duration::from_secs(60), Some(t), p));
    }

    #[test]
    fn dump_subset() {
        let picked: Vec<u64> = (1..=130).filter(|&f| dump_wanted(f)).collect();
        assert_eq!(picked, [1, 2, 4, 8, 16, 32, 60, 64, 120, 128]);
    }

    #[test]
    fn single_channel_plane_is_grey() {
        let rb = Readback {
            width: 2,
            height: 1,
            format: vk::Format::R8_UNORM,
            bytes: vec![7, 9],
        };
        assert_eq!(rgba8(&rb).unwrap(), [7, 7, 7, 255, 9, 9, 9, 255]);
    }

    fn rgba_rb() -> Readback {
        Readback {
            width: 2,
            height: 1,
            format: vk::Format::R8G8B8A8_UNORM,
            bytes: vec![1, 2, 3, 4, 5, 6, 7, 8],
        }
    }

    #[test]
    fn a_full_queue_skips_the_dump_and_counts_it_without_blocking() {
        let (tx, _rx) = std::sync::mpsc::sync_channel(2);
        let w = DumpWriter::from_sender(tx);
        let dir = std::env::temp_dir();
        assert!(w.submit(1, dir.clone(), vec![(rgba_rb(), String::new())]));
        assert!(w.submit(2, dir.clone(), vec![(rgba_rb(), "_p0".into())]));
        let t = std::time::Instant::now();
        assert!(!w.submit(3, dir, vec![(rgba_rb(), String::new())]));
        assert!(t.elapsed() < std::time::Duration::from_secs(1));
        assert_eq!(w.skipped(), 1);
    }

    #[test]
    fn a_slow_writer_does_not_delay_the_submitter() {
        let (tx, rx) = std::sync::mpsc::sync_channel::<DumpMsg>(2);
        let w = DumpWriter::from_sender(tx);
        std::thread::spawn(move || {
            while let Ok(msg) = rx.recv() {
                std::thread::sleep(std::time::Duration::from_millis(300));
                if let DumpMsg::Flush(reply) = msg {
                    let _ = reply.send(());
                }
            }
        });
        let dir = std::env::temp_dir();
        let t = std::time::Instant::now();
        assert!(w.submit(1, dir.clone(), vec![(rgba_rb(), String::new())]));
        assert!(w.submit(2, dir.clone(), vec![(rgba_rb(), String::new())]));
        assert!(!w.submit(3, dir, vec![(rgba_rb(), String::new())]));
        assert!(
            t.elapsed() < std::time::Duration::from_millis(250),
            "submitting blocked on the slow writer"
        );
    }

    #[test]
    fn three_explicit_dumps_in_a_row_with_a_slow_writer_are_all_on_disk() {
        let (tx, rx) = std::sync::mpsc::sync_channel::<DumpMsg>(1);
        let w = DumpWriter::from_sender(tx);
        std::thread::spawn(move || {
            while let Ok(msg) = rx.recv() {
                match msg {
                    DumpMsg::Job(job) => {
                        // A slow writer: the PNG work, then a pause.
                        for (rb, suffix) in &job.items {
                            write_dump_image(job.frame, &job.dir, suffix, rb);
                        }
                        std::thread::sleep(std::time::Duration::from_millis(200));
                    }
                    DumpMsg::Flush(reply) => {
                        let _ = reply.send(());
                    }
                }
            }
        });
        let dir =
            std::env::temp_dir().join(format!("nativ64-dump-explicit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in [11, 12, 13] {
            w.submit_blocking(f, dir.clone(), vec![(rgba_rb(), String::new())]);
        }
        w.flush();
        for f in [11, 12, 13] {
            assert!(
                dir.join(format!("frame_{f:05}.png")).exists(),
                "frame {f} was dropped"
            );
        }
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn flush_writes_every_queued_dump_under_its_name() {
        let w = DumpWriter::spawn(2);
        let dir = std::env::temp_dir().join(format!("nativ64-dump-writer-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(w.submit(7, dir.clone(), vec![(rgba_rb(), String::new())]));
        assert!(w.submit(8, dir.clone(), vec![(rgba_rb(), "_p1".into())]));
        w.flush();
        assert!(dir.join("frame_00007.png").exists());
        assert!(dir.join("frame_00008_p1.png").exists());
        assert_eq!(w.skipped(), 0);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn the_dump_name_and_hash_are_unchanged() {
        let dir = std::env::temp_dir().join(format!("nativ64-dump-name-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rb = Readback {
            format: vk::Format::B8G8R8A8_UNORM,
            ..rgba_rb()
        };
        write_dump_image(42, &dir, "_p0", &rb);
        assert!(dir.join("frame_00042_p0.png").exists());
        // The hash is of the read-back bytes, not of the converted pixels.
        assert_ne!(hash64(&rb.bytes), hash64(&rgba8(&rb).unwrap()));
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn bgra_is_swapped_to_rgba() {
        let rb = Readback {
            width: 1,
            height: 1,
            format: vk::Format::B8G8R8A8_UNORM,
            bytes: vec![1, 2, 3, 4],
        };
        assert_eq!(rgba8(&rb).unwrap(), [3, 2, 1, 4]);
        let rb = Readback {
            format: vk::Format::R16_UNORM,
            ..rb
        };
        assert!(rgba8(&rb).is_none());
    }
}
