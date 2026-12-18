//! `NATIV64_OVERLAY=1`: a small performance panel in the top left corner of the window,
//! off by default. The panel is drawn on the CPU into a small RGBA image (at most four times
//! a second, with the bitmap font below: ASCII in the source, no font file, no dependency)
//! and copied onto the swapchain image at present only — frame dumps, captures, replays
//! and hashes never see it. When the variable is unset there is no allocation and no pass:
//! the overlay is `None` and every hook is a single branch.
//!
//! The numbers reuse the existing counters: presented frames and the GPU timestamps
//! (`gputime.rs`), device memory of images and scratch (`replay.rs`, `xmem.rs`), pipelines
//! (`pipeline.rs`), the process RSS (`/proc/self/statm`, as `XMemGetWorkingSetStatistics`).
//! A number we do not have is shown as `-`.

use std::collections::VecDeque;
use std::sync::OnceLock;

/// `NATIV64_OVERLAY=1` turns the panel on.
fn enabled_for(value: Option<&str>) -> bool {
    value == Some("1")
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_for(std::env::var("NATIV64_OVERLAY").ok().as_deref()))
}

/// The frame times of the last `GRAPH` presents, and those of the last ten seconds.
const GRAPH: usize = 120;
const WINDOW: std::time::Duration = std::time::Duration::from_secs(10);
/// The panel image is redrawn at most this often.
const REDRAW: std::time::Duration = std::time::Duration::from_millis(250);

/// What limits the frame, from the measured CPU and GPU times.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Limit {
    Gpu,
    Cpu,
    Unknown,
}

/// One reading of every counter the panel shows. `None` where nothing was measured.
pub(super) struct Sample {
    pub fps: Option<f64>,
    pub frame_ms: Option<f64>,
    pub low1: Option<f64>,
    pub low01: Option<f64>,
    pub max10: Option<f64>,
    pub limit: Limit,
    pub cpu_ms: Option<f64>,
    pub gpu_ms: Option<f64>,
    pub ram_mib: Option<u64>,
    pub vram_used: u64,
    pub vram_budget: Option<u64>,
    /// The split of the used VRAM by use.
    pub vram_images: u64,
    pub vram_scratch: u64,
    pub vram_pool: u64,
    pub pipelines: usize,
    pub building: usize,
    pub drawn: (u32, u32),
    pub shown: (u32, u32),
    pub version: &'static str,
    /// The short git revision, when the build stamped it.
    pub rev: Option<&'static str>,
    /// The last ~120 frame times in ms, oldest first (the graph).
    pub graph: Vec<f64>,
}

impl Sample {
    /// Every number we do not have yet: shown as `-`.
    pub(super) fn skeleton(version: &'static str) -> Self {
        Sample {
            fps: None,
            frame_ms: None,
            low1: None,
            low01: None,
            max10: None,
            limit: Limit::Unknown,
            cpu_ms: None,
            gpu_ms: None,
            ram_mib: None,
            vram_used: 0,
            vram_budget: None,
            vram_images: 0,
            vram_scratch: 0,
            vram_pool: 0,
            pipelines: 0,
            building: 0,
            drawn: (0, 0),
            shown: (0, 0),
            version,
            rev: option_env!("NATIV64_GIT_REVISION"),
            graph: Vec::new(),
        }
    }
}

/// The overlay of one backend: presented-frame times and the last panel image.
pub(super) struct Overlay {
    /// `(present instant, frame time in ms)` of the last ten seconds, oldest first.
    frames: VecDeque<(std::time::Instant, f64)>,
    last: Option<std::time::Instant>,
    next_redraw: std::time::Instant,
    panel: Option<(Vec<u8>, u32, u32)>,
    /// The resolution drawn, and the one shown, of the last present.
    pub drawn: (u32, u32),
    pub shown: (u32, u32),
    /// The CPU ms our render thread worked on the frame in progress (its `execute` calls,
    /// without the fence waits of the submissions).
    work_ms: f64,
    /// The CPU ms of the last frame: what our render thread really worked on it — its
    /// `execute` calls minus the time the submissions waited for their GPU fences, plus the
    /// present call.
    cpu_ms: f64,
    /// The per-frame GPU timestamp probe; None when the queue has no timestamps.
    probe: Option<GpuProbe>,
    /// The GPU ms of the last frame whose timestamps were read back.
    gpu_ms: Option<f64>,
    /// The staging buffer the panel image is uploaded through.
    upload: Option<Upload>,
}

impl Overlay {
    pub(super) fn new() -> Self {
        Overlay {
            frames: VecDeque::new(),
            last: None,
            next_redraw: std::time::Instant::now(),
            panel: None,
            drawn: (0, 0),
            shown: (0, 0),
            work_ms: 0.0,
            cpu_ms: 0.0,
            probe: None,
            gpu_ms: None,
            upload: None,
        }
    }

    /// Arms the per-frame GPU timestamp probe (a no-op when the queue has no timestamps).
    pub(super) fn attach_probe(&mut self, gpu: &super::Gpu) {
        self.probe = GpuProbe::new(gpu);
    }

    /// At the start of a submission of the frame: stamp the start of its pair.
    pub(super) fn probe_begin(&mut self, cb: ash::vk::CommandBuffer) {
        if let Some(p) = self.probe.as_mut() {
            p.begin(cb);
        }
    }

    /// At the end of a submission of the frame: stamp the end of its pair.
    pub(super) fn probe_end(&mut self, cb: ash::vk::CommandBuffer) {
        if let Some(p) = self.probe.as_mut() {
            p.end(cb);
        }
    }

    /// The command buffer holding the start timestamp was empty and discarded.
    /// If this was the first pair, its query reset was discarded too.
    pub(super) fn probe_discard(&mut self) {
        if let Some(p) = self.probe.as_mut().filter(|p| p.open) {
            p.open = false;
            p.pairs -= 1;
            if p.pairs == 0 {
                p.pending.pop_back();
                p.cur = None;
            } else if let Some(last) = p.pending.back_mut() {
                last.pairs = p.pairs;
            }
        }
    }

    /// A submission of the frame failed after its start stamp: drop the frame's probe.
    pub(super) fn probe_abort(&mut self) {
        if let Some(p) = self.probe.as_mut() {
            p.abort();
        }
    }

    /// The frame was presented.
    pub(super) fn probe_frame_done(&mut self) {
        if let Some(p) = self.probe.as_mut() {
            p.frame_done();
        }
    }

    /// Reads back the frames whose timestamps are ready, without waiting for the GPU, and
    /// keeps their GPU ms as the last measurement.
    pub(super) fn poll_gpu(&mut self) {
        if let Some(p) = self.probe.as_mut() {
            p.poll();
            if let Some(ms) = p.take_frame_ms() {
                self.gpu_ms = Some(ms);
            }
        }
    }

    /// The CPU ms the render thread worked on the frame in progress (`execute` calls, without
    /// the fence waits of the submissions — see `worked_ms`).
    pub(super) fn note_work(&mut self, ms: f64) {
        self.work_ms += ms;
    }

    /// The staging buffer of at least `need` bytes, re-made when the panel grew.
    pub(super) fn upload(&mut self, gpu: &super::Gpu, need: usize) -> Option<&mut Upload> {
        if self.upload.as_ref().is_none_or(|u| u.cap < need) {
            self.upload = Upload::ensure(gpu, need);
        }
        self.upload.as_mut()
    }

    /// A frame was presented; `present_ms` is what the present call took on the CPU. The
    /// frame's CPU time is that plus the render thread's work since the last present.
    pub(super) fn note_present(&mut self, present_ms: f64) {
        // a frame is everything executed between two presents, for the GPU time as well
        self.probe_frame_done();
        self.cpu_ms = self.work_ms + present_ms;
        self.work_ms = 0.0;
        let now = std::time::Instant::now();
        let ms = self
            .last
            .map(|t| now.duration_since(t).as_secs_f64() * 1e3)
            .unwrap_or(0.0);
        self.last = Some(now);
        if self.frames.len() >= 4096 {
            self.frames.clear();
        }
        self.frames.push_back((now, ms));
        while self
            .frames
            .front()
            .is_some_and(|(t, _)| now.duration_since(*t) > WINDOW)
        {
            self.frames.pop_front();
        }
    }

    /// Fills `sample`'s frame-time fields and graph from the recorded presents.
    pub(super) fn fill_times(&self, sample: &mut Sample) {
        let times: Vec<f64> = self.frames.iter().map(|(_, ms)| *ms).collect();
        sample.graph = self.graph();
        sample.frame_ms = times.last().copied();
        sample.fps = if times.is_empty() {
            None
        } else {
            Some(1000.0 / (times.iter().sum::<f64>() / times.len() as f64))
        };
        sample.low1 = low_avg(&times, 0.01);
        sample.low01 = low_avg(&times, 0.001);
        sample.max10 = times
            .iter()
            .copied()
            .fold(None, |m, t| Some(m.map_or(t, |m: f64| m.max(t))));
        if let Some(g) = self.gpu_ms {
            sample.gpu_ms = Some(g);
        }
        sample.cpu_ms = Some(self.cpu_ms);
        sample.limit = limit_of(sample.gpu_ms, sample.frame_ms, sample.cpu_ms);
    }

    /// The panel image, redrawn from `sample` when `REDRAW` has passed; `(rgba, w, h)`.
    pub(super) fn panel(&mut self, sample: &Sample, window_h: u32) -> Option<&(Vec<u8>, u32, u32)> {
        let now = std::time::Instant::now();
        if now >= self.next_redraw {
            self.next_redraw = now + REDRAW;
            let scale = (window_h.max(540) / 540).max(1);
            self.panel = Some(render(sample, scale));
        }
        self.panel.as_ref()
    }

    /// The frame times of the last `GRAPH` presents, in ms, oldest first.
    fn graph(&self) -> Vec<f64> {
        self.frames
            .iter()
            .map(|(_, ms)| *ms)
            .rev()
            .take(GRAPH)
            .rev()
            .collect()
    }
}

/// The average of the worst `pct` of `times` (a "1% low"): None when empty.
pub(super) fn low_avg(times: &[f64], pct: f64) -> Option<f64> {
    if times.is_empty() {
        return None;
    }
    let mut sorted: Vec<f64> = times.to_vec();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let n = ((times.len() as f64 * pct).ceil() as usize).clamp(1, sorted.len());
    Some(sorted[..n].iter().sum::<f64>() / n as f64)
}

/// What limits the frame: the GPU when it was busy most of the frame (`gpu_ms` at least half
/// of `frame_ms`), else the CPU. `-` only when nothing was measured.
pub(super) fn limit_of(gpu_ms: Option<f64>, frame_ms: Option<f64>, cpu_ms: Option<f64>) -> Limit {
    match (gpu_ms, frame_ms) {
        (Some(g), Some(f)) if f > 0.0 => {
            if g * 2.0 >= f {
                Limit::Gpu
            } else {
                Limit::Cpu
            }
        }
        _ => {
            if cpu_ms.is_some() {
                Limit::Cpu
            } else {
                Limit::Unknown
            }
        }
    }
}

/// The ticks between two timestamps, masked to the queue's valid bits.
pub(super) fn span_ticks(t0: u64, t1: u64, mask: u64) -> u64 {
    t1.wrapping_sub(t0) & mask
}

/// The CPU ms the render thread worked since `start`, without the `waited_ns` its
/// `submit_once` calls spent waiting for their GPU fences: waiting for the GPU is not our
/// thread's work, it is the GPU's time.
pub(super) fn worked_ms(start: std::time::Instant, waited_ns: u64) -> f64 {
    start.elapsed().as_nanos().saturating_sub(waited_ns as u128) as f64 / 1e6
}

/// How many probe slots (in-flight frames) the ring holds.
const PROBE_SLOTS: usize = 8;
/// Start/end timestamp pairs per slot: one per submission of the frame (a frame submits its
/// texture sync in passes, then its draws, in each of its `execute` calls). A frame past the
/// cap is not measured.
const MAX_PAIRS: u32 = 1024;

/// A frame whose submissions were recorded, not read back yet.
struct Pending {
    slot: usize,
    /// The pairs stamped in the slot so far (one per submission of the frame).
    pairs: u32,
}

/// Per-frame GPU timestamps for the panel, only when the panel is on: a ring of query pools,
/// each holding a start/end pair per submission of a frame. The GPU time of a frame is the sum
/// of the spans of its submissions, so a wait of the CPU between two submissions (the GPU
/// idle) is not counted. The results are read back without waiting for the GPU; a frame not
/// finished yet is read at a later present. A slot is never reused while it is pending: when
/// the ring is full, `begin` polls first, and if it is still full the frame is not measured.
pub(super) struct GpuProbe {
    d: ash::Device,
    /// Nanoseconds per timestamp tick, and the valid bits of a timestamp.
    period: f64,
    mask: u64,
    slots: Vec<ash::vk::QueryPool>,
    /// The next slot of the ring.
    next: usize,
    /// The frames submitted, oldest first, not read back yet; a slot appears at most once.
    pending: VecDeque<Pending>,
    /// The slot of the frame in progress, None between frames.
    cur: Option<usize>,
    /// The pairs stamped in `cur` so far, and whether the last one has its end stamp.
    pairs: u32,
    open: bool,
    /// The frame in progress was skipped (ring full): no stamp, not measured.
    skipped: bool,
    /// The GPU ms of the frames read back since the last `take_frame_ms`, oldest first; a
    /// None entry is a frame that was not measured.
    accum: VecDeque<Option<f64>>,
}

impl GpuProbe {
    /// None when the queue has no timestamps.
    pub(super) fn new(gpu: &super::Gpu) -> Option<Self> {
        let (period, bits) = gpu.timestamps();
        if bits == 0 {
            return None;
        }
        let mut slots = Vec::with_capacity(PROBE_SLOTS);
        for _ in 0..PROBE_SLOTS {
            // SAFETY: a valid description; the pool is destroyed by `Drop`.
            let p = unsafe {
                gpu.device.create_query_pool(
                    &ash::vk::QueryPoolCreateInfo::default()
                        .query_type(ash::vk::QueryType::TIMESTAMP)
                        .query_count(2 * MAX_PAIRS),
                    None,
                )
            }
            .ok()?;
            slots.push(p);
        }
        Some(GpuProbe {
            d: gpu.device.clone(),
            period,
            mask: u64::MAX >> (64 - bits.min(64)),
            slots,
            next: 0,
            pending: VecDeque::new(),
            cur: None,
            pairs: 0,
            open: false,
            skipped: false,
            accum: VecDeque::new(),
        })
    }

    /// A free slot of the ring: one that is neither in progress nor pending. When none is
    /// free the pending frames are polled (without waiting); None when the ring is still full.
    fn acquire(&mut self) -> Option<usize> {
        for _ in 0..2 {
            for _ in 0..self.slots.len() {
                let s = self.next;
                self.next = (self.next + 1) % self.slots.len();
                if self.cur != Some(s) && !self.pending.iter().any(|p| p.slot == s) {
                    return Some(s);
                }
            }
            self.poll();
        }
        None
    }

    /// At the start of a submission of the frame: stamp the start of its pair, opening a slot
    /// for the frame at its first submission.
    pub(super) fn begin(&mut self, cb: ash::vk::CommandBuffer) {
        if self.cur.is_none() {
            if self.skipped {
                return;
            }
            let Some(slot) = self.acquire() else {
                // the ring is full of frames still on the GPU: this frame is not measured
                self.skipped = true;
                self.accum.push_back(None);
                return;
            };
            // SAFETY: `cb` is recording; the slot is not pending, so its previous frame was
            // read back (every submission of the replay is waited for before the next starts).
            unsafe {
                self.d
                    .cmd_reset_query_pool(cb, self.slots[slot], 0, 2 * MAX_PAIRS);
            }
            self.cur = Some(slot);
            self.pairs = 0;
            self.pending.push_back(Pending { slot, pairs: 0 });
        }
        if self.pairs >= MAX_PAIRS {
            // part of a frame would read as a whole one
            self.abort();
            return;
        }
        let slot = self.cur.unwrap();
        let q = 2 * self.pairs;
        // SAFETY: `cb` is recording, the query was reset at the start of the frame.
        unsafe {
            self.d.cmd_write_timestamp(
                cb,
                ash::vk::PipelineStageFlags::TOP_OF_PIPE,
                self.slots[slot],
                q,
            );
        }
        self.pairs += 1;
        self.open = true;
        if let Some(p) = self.pending.back_mut() {
            p.pairs = self.pairs;
        }
    }

    /// At the end of a submission of the frame: stamp the end of its pair.
    pub(super) fn end(&mut self, cb: ash::vk::CommandBuffer) {
        let (Some(slot), true) = (self.cur, self.open) else {
            return;
        };
        // SAFETY: `cb` is recording; the start stamp of this pair was written.
        unsafe {
            self.d.cmd_write_timestamp(
                cb,
                ash::vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.slots[slot],
                2 * self.pairs - 1,
            );
        }
        self.open = false;
    }

    /// A submission whose recording began failed (or left `execute` before its end): its
    /// queries were never written, so the frame is dropped instead of blocking the queue, and
    /// marked as not measured.
    pub(super) fn abort(&mut self) {
        if let Some(slot) = self.cur.take() {
            if self.pending.back().is_some_and(|p| p.slot == slot) {
                self.pending.pop_back();
            }
            self.accum.push_back(None);
        }
        self.pairs = 0;
        self.open = false;
        self.skipped = true;
    }

    /// The frame was presented: the next submission opens a new slot.
    pub(super) fn frame_done(&mut self) {
        self.cur = None;
        self.pairs = 0;
        self.open = false;
        self.skipped = false;
    }

    /// Reads back the frames whose timestamps are ready, oldest first, without waiting; each
    /// frame's GPU time is the sum of the spans of its submissions.
    pub(super) fn poll(&mut self) {
        while let Some(&Pending { slot, pairs }) = self.pending.front() {
            let n = pairs as usize;
            if n == 0 {
                self.accum.push_back(None);
                self.pending.pop_front();
                continue;
            }
            let mut t = vec![0u64; 2 * n];
            // SAFETY: the queries of the slot were written by its frame's submissions.
            let r = unsafe {
                self.d.get_query_pool_results(
                    self.slots[slot],
                    0,
                    &mut t,
                    ash::vk::QueryResultFlags::TYPE_64,
                )
            };
            if r.is_err() {
                break;
            }
            let mut ticks = 0u64;
            for i in 0..n {
                ticks += span_ticks(t[2 * i], t[2 * i + 1], self.mask);
            }
            self.accum.push_back(Some(ticks as f64 * self.period / 1e6));
            self.pending.pop_front();
        }
    }

    /// The GPU ms of the last frame read back since the last call: of one frame, comparable to
    /// `frame_ms`; None when that frame was not measured.
    pub(super) fn take_frame_ms(&mut self) -> Option<f64> {
        let last = self.accum.pop_back();
        self.accum.clear();
        last.flatten()
    }
}

impl Drop for GpuProbe {
    fn drop(&mut self) {
        // SAFETY: the device is alive (the backend outlives the overlay), nothing is in use.
        for p in &self.slots {
            unsafe { self.d.destroy_query_pool(*p, None) };
        }
    }
}

/// The bitmap font: ASCII 32..=126 in a 6x10 cell, one byte per row, bit 5 the
/// leftmost pixel. Capitals and digits use rows 0..=7, lower case rows 2..=7,
/// descenders reach row 9.
const FONT: [[u8; 10]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], //
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04, 0x00, 0x00], // !
    [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // "
    [0x0A, 0x0A, 0x3E, 0x0A, 0x3E, 0x0A, 0x0A, 0x00, 0x00, 0x00], // #
    [0x08, 0x3E, 0x28, 0x1C, 0x0A, 0x3E, 0x08, 0x00, 0x00, 0x00], // $
    [0x32, 0x32, 0x04, 0x08, 0x10, 0x26, 0x26, 0x00, 0x00, 0x00], // %
    [0x1C, 0x22, 0x24, 0x18, 0x26, 0x22, 0x1E, 0x00, 0x00, 0x00], // &
    [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // '
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x02, 0x00, 0x00], // (
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x02, 0x04, 0x08, 0x00, 0x00], // )
    [0x00, 0x04, 0x2A, 0x1C, 0x2A, 0x04, 0x00, 0x00, 0x00, 0x00], // *
    [0x00, 0x00, 0x04, 0x04, 0x1E, 0x04, 0x04, 0x00, 0x00, 0x00], // +
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C, 0x08, 0x00], // ,
    [0x00, 0x00, 0x00, 0x1E, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // -
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x00, 0x00], // .
    [0x02, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10, 0x20, 0x00, 0x00], // /
    [0x1E, 0x22, 0x22, 0x26, 0x2A, 0x32, 0x22, 0x1E, 0x00, 0x00], // 0
    [0x0C, 0x14, 0x04, 0x04, 0x04, 0x04, 0x04, 0x1E, 0x00, 0x00], // 1
    [0x1E, 0x22, 0x02, 0x02, 0x04, 0x08, 0x10, 0x3E, 0x00, 0x00], // 2
    [0x1E, 0x22, 0x02, 0x0E, 0x02, 0x02, 0x22, 0x1E, 0x00, 0x00], // 3
    [0x02, 0x06, 0x0A, 0x12, 0x3E, 0x04, 0x04, 0x04, 0x00, 0x00], // 4
    [0x3E, 0x20, 0x3E, 0x02, 0x02, 0x02, 0x22, 0x1E, 0x00, 0x00], // 5
    [0x0C, 0x10, 0x20, 0x3E, 0x22, 0x22, 0x22, 0x1E, 0x00, 0x00], // 6
    [0x3E, 0x02, 0x02, 0x04, 0x08, 0x08, 0x08, 0x08, 0x00, 0x00], // 7
    [0x1E, 0x22, 0x22, 0x1E, 0x22, 0x22, 0x22, 0x1E, 0x00, 0x00], // 8
    [0x1E, 0x22, 0x22, 0x22, 0x1E, 0x02, 0x02, 0x1C, 0x00, 0x00], // 9
    [0x00, 0x00, 0x0C, 0x00, 0x00, 0x0C, 0x00, 0x00, 0x00, 0x00], // :
    [0x00, 0x00, 0x0C, 0x00, 0x00, 0x0C, 0x0C, 0x08, 0x00, 0x00], // ;
    [0x02, 0x02, 0x04, 0x08, 0x08, 0x04, 0x02, 0x02, 0x00, 0x00], // <
    [0x00, 0x00, 0x1E, 0x00, 0x1E, 0x00, 0x00, 0x00, 0x00, 0x00], // =
    [0x20, 0x10, 0x08, 0x04, 0x04, 0x08, 0x10, 0x20, 0x00, 0x00], // >
    [0x1E, 0x22, 0x02, 0x06, 0x04, 0x00, 0x04, 0x00, 0x00, 0x00], // ?
    [0x1E, 0x22, 0x2E, 0x26, 0x26, 0x20, 0x22, 0x1E, 0x00, 0x00], // @
    [0x0C, 0x12, 0x22, 0x22, 0x3E, 0x22, 0x22, 0x22, 0x00, 0x00], // A
    [0x3E, 0x22, 0x22, 0x3E, 0x22, 0x22, 0x22, 0x3E, 0x00, 0x00], // B
    [0x1E, 0x22, 0x20, 0x20, 0x20, 0x20, 0x22, 0x1E, 0x00, 0x00], // C
    [0x3E, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x3E, 0x00, 0x00], // D
    [0x3E, 0x20, 0x20, 0x3E, 0x20, 0x20, 0x20, 0x3E, 0x00, 0x00], // E
    [0x3E, 0x20, 0x20, 0x3E, 0x20, 0x20, 0x20, 0x20, 0x00, 0x00], // F
    [0x1E, 0x22, 0x20, 0x2E, 0x22, 0x22, 0x22, 0x1E, 0x00, 0x00], // G
    [0x22, 0x22, 0x22, 0x3E, 0x22, 0x22, 0x22, 0x22, 0x00, 0x00], // H
    [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E, 0x00, 0x00], // I
    [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x22, 0x1C, 0x00, 0x00], // J
    [0x22, 0x22, 0x24, 0x38, 0x24, 0x22, 0x22, 0x22, 0x00, 0x00], // K
    [0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x3E, 0x00, 0x00], // L
    [0x22, 0x36, 0x2A, 0x2A, 0x22, 0x22, 0x22, 0x22, 0x00, 0x00], // M
    [0x22, 0x32, 0x2A, 0x26, 0x22, 0x22, 0x22, 0x22, 0x00, 0x00], // N
    [0x1E, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x1E, 0x00, 0x00], // O
    [0x3E, 0x22, 0x22, 0x3E, 0x20, 0x20, 0x20, 0x20, 0x00, 0x00], // P
    [0x1E, 0x22, 0x22, 0x22, 0x26, 0x22, 0x1E, 0x00, 0x00, 0x00], // Q
    [0x3E, 0x22, 0x22, 0x3E, 0x24, 0x22, 0x22, 0x22, 0x00, 0x00], // R
    [0x1E, 0x20, 0x20, 0x1E, 0x02, 0x02, 0x22, 0x1E, 0x00, 0x00], // S
    [0x3E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x00], // T
    [0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x1E, 0x00, 0x00], // U
    [0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x12, 0x0C, 0x00, 0x00], // V
    [0x22, 0x22, 0x22, 0x2A, 0x2A, 0x2A, 0x14, 0x14, 0x00, 0x00], // W
    [0x22, 0x22, 0x12, 0x0C, 0x0C, 0x12, 0x22, 0x22, 0x00, 0x00], // X
    [0x22, 0x22, 0x12, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x00, 0x00], // Y
    [0x3E, 0x02, 0x02, 0x04, 0x08, 0x10, 0x10, 0x3E, 0x00, 0x00], // Z
    [0x1E, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1E, 0x00, 0x00], // [
    [0x20, 0x10, 0x10, 0x08, 0x04, 0x04, 0x02, 0x02, 0x00, 0x00], // backslash
    [0x1E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x1E, 0x00, 0x00], // ]
    [0x04, 0x0A, 0x12, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // ^
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3E], // _
    [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // `
    [0x00, 0x00, 0x1E, 0x02, 0x1E, 0x22, 0x22, 0x1E, 0x00, 0x00], // a
    [0x20, 0x20, 0x3E, 0x22, 0x22, 0x22, 0x22, 0x3E, 0x00, 0x00], // b
    [0x00, 0x00, 0x1E, 0x22, 0x20, 0x20, 0x22, 0x1E, 0x00, 0x00], // c
    [0x02, 0x02, 0x1E, 0x22, 0x22, 0x22, 0x22, 0x1E, 0x00, 0x00], // d
    [0x00, 0x00, 0x1E, 0x22, 0x3E, 0x20, 0x22, 0x1E, 0x00, 0x00], // e
    [0x0C, 0x12, 0x10, 0x3E, 0x10, 0x10, 0x10, 0x10, 0x00, 0x00], // f
    [0x00, 0x00, 0x1E, 0x22, 0x22, 0x22, 0x1E, 0x02, 0x02, 0x1E], // g
    [0x20, 0x20, 0x3E, 0x22, 0x22, 0x22, 0x22, 0x22, 0x00, 0x00], // h
    [0x08, 0x00, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0C, 0x00, 0x00], // i
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x02, 0x02, 0x22, 0x22, 0x1C], // j
    [0x20, 0x20, 0x22, 0x24, 0x38, 0x24, 0x22, 0x22, 0x00, 0x00], // k
    [0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0C, 0x00, 0x00], // l
    [0x00, 0x00, 0x36, 0x2A, 0x2A, 0x2A, 0x2A, 0x2A, 0x00, 0x00], // m
    [0x00, 0x00, 0x3E, 0x22, 0x22, 0x22, 0x22, 0x22, 0x00, 0x00], // n
    [0x00, 0x00, 0x1E, 0x22, 0x22, 0x22, 0x22, 0x1E, 0x00, 0x00], // o
    [0x00, 0x00, 0x3E, 0x22, 0x22, 0x22, 0x3E, 0x20, 0x20, 0x20], // p
    [0x00, 0x00, 0x1E, 0x22, 0x22, 0x22, 0x1E, 0x02, 0x02, 0x02], // q
    [0x00, 0x00, 0x2E, 0x30, 0x20, 0x20, 0x20, 0x20, 0x00, 0x00], // r
    [0x00, 0x00, 0x1E, 0x20, 0x1E, 0x02, 0x22, 0x1E, 0x00, 0x00], // s
    [0x00, 0x08, 0x08, 0x3E, 0x08, 0x08, 0x08, 0x0C, 0x00, 0x00], // t
    [0x00, 0x00, 0x22, 0x22, 0x22, 0x22, 0x22, 0x1E, 0x00, 0x00], // u
    [0x00, 0x00, 0x22, 0x22, 0x22, 0x22, 0x12, 0x0C, 0x00, 0x00], // v
    [0x00, 0x00, 0x22, 0x22, 0x22, 0x2A, 0x2A, 0x14, 0x00, 0x00], // w
    [0x00, 0x00, 0x22, 0x12, 0x0C, 0x0C, 0x12, 0x22, 0x00, 0x00], // x
    [0x00, 0x00, 0x22, 0x22, 0x22, 0x22, 0x1E, 0x02, 0x02, 0x1E], // y
    [0x00, 0x00, 0x3E, 0x02, 0x04, 0x08, 0x10, 0x3E, 0x00, 0x00], // z
    [0x00, 0x08, 0x08, 0x10, 0x08, 0x08, 0x04, 0x00, 0x00, 0x00], // {
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x00], // |
    [0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x00, 0x00, 0x00], // }
    [0x00, 0x00, 0x00, 0x10, 0x16, 0x04, 0x00, 0x00, 0x00, 0x00], // ~
];

/// The glyph of `c`, or None outside printable ASCII.
fn glyph(c: u8) -> Option<&'static [u8; 10]> {
    (32..=126).contains(&c).then(|| &FONT[(c - 32) as usize])
}

/// Blends one pixel of `buf` (`w` wide, RGBA) at (`x`, `y`) with `src`.
fn blend(buf: &mut [u8], w: u32, h: u32, x: u32, y: u32, src: [u8; 4]) {
    if x >= w || y >= h {
        return;
    }
    let i = ((y * w + x) * 4) as usize;
    let a = src[3] as u32;
    for k in 0..3 {
        buf[i + k] = ((src[k] as u32 * a + buf[i + k] as u32 * (255 - a)) / 255) as u8;
    }
    buf[i + 3] = 255;
}

/// The width of `s` drawn at `scale`: one 6x10 cell per byte.
fn text_w(s: &str, scale: u32) -> u32 {
    s.len() as u32 * 6 * scale
}

/// Draws `text` at (`x`, `y`) at `scale` (1 = one unit per font pixel).
#[allow(clippy::too_many_arguments)]
fn text(buf: &mut [u8], w: u32, h: u32, mut x: u32, y: u32, scale: u32, s: &str, col: [u8; 4]) {
    for ch in s.bytes() {
        if let Some(g) = glyph(ch) {
            for (row, bits) in g.iter().enumerate() {
                for col_i in 0..6 {
                    if bits & (0x20 >> col_i) != 0 {
                        for dy in 0..scale {
                            for dx in 0..scale {
                                blend(
                                    buf,
                                    w,
                                    h,
                                    x + col_i as u32 * scale + dx,
                                    y + row as u32 * scale + dy,
                                    col,
                                );
                            }
                        }
                    }
                }
            }
        }
        x += 6 * scale;
    }
}

/// A filled rectangle.
#[allow(clippy::too_many_arguments)]
fn rect(buf: &mut [u8], w: u32, h: u32, x: u32, y: u32, rw: u32, rh: u32, col: [u8; 4]) {
    for yy in y..(y + rh).min(h) {
        for xx in x..(x + rw).min(w) {
            blend(buf, w, h, xx, yy, col);
        }
    }
}

/// Formats an optional number, `-` when we do not have it.
fn num(v: Option<f64>, digits: usize) -> String {
    v.map_or_else(|| "-".to_string(), |v| format!("{v:.digits$}"))
}

/// A byte count as `MB` under 1 GB, else `GB` with one decimal.
fn mem_str(bytes: u64) -> String {
    let mib = bytes >> 20;
    if mib < 1024 {
        format!("{mib} MB")
    } else {
        format!("{:.1} GB", mib as f64 / 1024.0)
    }
}

/// A MiB count in the same units.
fn mib_str(mib: u64) -> String {
    mem_str(mib << 20)
}

/// The panel image for `sample` at `scale` (1 unit = `scale` px): `(rgba, width, height)`.
/// Portrait, about 190x230 units; the height is whatever the drawn lines need.
pub(super) fn render(sample: &Sample, scale: u32) -> (Vec<u8>, u32, u32) {
    // The palette.
    let bg = [8, 10, 14, 199]; // near black, ~78% opaque
    let border = [64, 70, 84, 255];
    let fg = [235, 238, 245, 255]; // values, white
    let dim = [172, 180, 194, 255]; // labels, grey
    let accent = [255, 176, 64, 255]; // amber
    let orange = [255, 140, 40, 255];
    let red = [255, 64, 48, 255];
    // The layout, in units.
    let pad = 8 * scale;
    let gap = 4 * scale;
    let ch = 10 * scale; // one text line
    let header_h = 30 * scale; // the big fps number
    let graph_h = 24 * scale;
    let bar_h = 4 * scale;
    let w = 190 * scale;
    // An upper bound; the real height is where the cursor ends, plus the padding.
    let h_max = 2 * pad + header_h + graph_h + bar_h + 5 * gap + 15 * ch + 2 * scale;
    let mut buf = vec![0u8; (w * h_max * 4) as usize];
    rect(&mut buf, w, h_max, 0, 0, w, h_max, bg);
    // The 1 px border.
    rect(&mut buf, w, h_max, 0, 0, w, scale, border);
    rect(&mut buf, w, h_max, 0, h_max - scale, w, scale, border);
    rect(&mut buf, w, h_max, 0, 0, scale, h_max, border);
    rect(&mut buf, w, h_max, w - scale, 0, scale, h_max, border);
    // One row: a grey label on the left, a value right aligned.
    #[allow(clippy::too_many_arguments)]
    fn row(
        buf: &mut [u8],
        w: u32,
        h: u32,
        pad: u32,
        y: u32,
        scale: u32,
        label: &str,
        value: &str,
        vcol: [u8; 4],
        dim: [u8; 4],
    ) {
        text(buf, w, h, pad, y, scale, label, dim);
        let x = w - pad - text_w(value, scale);
        text(buf, w, h, x, y, scale, value, vcol);
    }
    let mut y = pad;
    // First row: the fps as a big amber number, "fps" beside it, the frame time right aligned.
    let fps_s = num(sample.fps, 1);
    let big = 3 * scale;
    text(&mut buf, w, h_max, pad, y, big, &fps_s, accent);
    text(
        &mut buf,
        w,
        h_max,
        pad + text_w(&fps_s, big) + 2 * scale,
        y + header_h - ch,
        scale,
        "fps",
        dim,
    );
    let ms_s = format!("{} ms", num(sample.frame_ms, 2));
    text(
        &mut buf,
        w,
        h_max,
        w - pad - text_w(&ms_s, scale),
        y + header_h - ch,
        scale,
        &ms_s,
        fg,
    );
    y += header_h + gap;
    // The graph over the full width, one thin column per frame, scaled to the longest.
    let times = &sample.graph;
    let max_ms = times.iter().copied().fold(16.7, f64::max);
    let gx = pad;
    let gw = w - 2 * pad;
    let n = times.len().max(1) as u32;
    for (i, ms) in times.iter().enumerate() {
        let x0 = gx + gw * i as u32 / n;
        let x1 = gx + gw * (i as u32 + 1) / n;
        let bh = ((ms / max_ms) * graph_h as f64) as u32;
        let col = if *ms > 50.0 {
            red
        } else if *ms > 33.0 {
            orange
        } else {
            accent
        };
        rect(
            &mut buf,
            w,
            h_max,
            x0,
            y + graph_h - bh.max(scale),
            (x1 - x0).max(scale),
            bh.max(scale),
            col,
        );
    }
    // A faint line at 16.7 ms.
    let ly = y + graph_h - ((16.7 / max_ms) * graph_h as f64) as u32;
    rect(&mut buf, w, h_max, gx, ly, gw, scale, [255, 255, 255, 40]);
    y += graph_h + gap;
    // The stat rows.
    let limit = match sample.limit {
        Limit::Gpu => "gpu",
        Limit::Cpu => "cpu",
        Limit::Unknown => "-",
    };
    let vram_v = format!(
        "{} / {}",
        mem_str(sample.vram_used),
        sample.vram_budget.map_or("-".into(), mem_str)
    );
    let rows = [
        ("1% low", format!("{} ms", num(sample.low1, 1)), fg),
        ("0.1% low", format!("{} ms", num(sample.low01, 1)), fg),
        ("longest", format!("{} ms", num(sample.max10, 1)), fg),
        ("limit", limit.to_string(), accent),
        ("cpu", format!("{} ms", num(sample.cpu_ms, 2)), fg),
        ("gpu", format!("{} ms", num(sample.gpu_ms, 2)), fg),
        ("ram", sample.ram_mib.map_or("-".into(), mib_str), fg),
        ("vram", vram_v, fg),
    ];
    for (label, value, vcol) in &rows {
        row(&mut buf, w, h_max, pad, y, scale, label, value, *vcol, dim);
        y += ch;
    }
    y += gap;
    // The stacked VRAM bar, then one row per category.
    let total = sample.vram_used.max(1);
    let mut x = pad;
    let cats = [
        ("images", sample.vram_images, [90, 160, 250, 255]),
        ("scratch", sample.vram_scratch, [250, 180, 80, 255]),
        ("pool", sample.vram_pool, [150, 220, 120, 255]),
    ];
    for (_, bytes, col) in &cats {
        let bw = (gw as u64 * bytes / total) as u32;
        rect(&mut buf, w, h_max, x, y, bw.max(scale), bar_h, *col);
        x += bw;
    }
    y += bar_h + scale;
    for (name, bytes, col) in &cats {
        let sq = ch - 2 * scale;
        rect(&mut buf, w, h_max, pad, y + scale, sq, sq, *col);
        let nx = pad + ch + scale;
        let value = mem_str(*bytes);
        text(&mut buf, w, h_max, nx, y, scale, name, dim);
        text(
            &mut buf,
            w,
            h_max,
            w - pad - text_w(&value, scale),
            y,
            scale,
            &value,
            fg,
        );
        y += ch;
    }
    y += gap;
    // Pipelines, resolution, version.
    row(
        &mut buf,
        w,
        h_max,
        pad,
        y,
        scale,
        "pipes",
        &format!("{} built, {} building", sample.pipelines, sample.building),
        fg,
        dim,
    );
    y += ch;
    // The resolution only when both sizes are known (never a made-up 0x0).
    if sample.drawn != (0, 0) && sample.shown != (0, 0) {
        row(
            &mut buf,
            w,
            h_max,
            pad,
            y,
            scale,
            "res",
            &format!(
                "{}x{} -> {}x{}",
                sample.drawn.0, sample.drawn.1, sample.shown.0, sample.shown.1
            ),
            fg,
            dim,
        );
        y += ch;
    }
    let ver = match sample.rev {
        Some(r) => format!("nativ64 v{} ({r})", sample.version),
        None => format!("nativ64 v{}", sample.version),
    };
    text(&mut buf, w, h_max, pad, y, scale, &ver, dim);
    y += ch;
    // The height comes from the lines drawn.
    let h = (y + pad).min(h_max);
    buf.truncate((w * h * 4) as usize);
    (buf, w, h)
}

/// A host-visible staging buffer the panel image is uploaded through, made on first use.
pub(super) struct Upload {
    d: ash::Device,
    buffer: ash::vk::Buffer,
    memory: ash::vk::DeviceMemory,
    ptr: *mut u8,
    cap: usize,
}

impl Upload {
    /// A staging buffer of at least `need` bytes.
    pub(super) fn ensure(gpu: &super::Gpu, need: usize) -> Option<Upload> {
        let d = gpu.device.clone();
        // SAFETY: a valid description.
        let buffer = unsafe {
            d.create_buffer(
                &ash::vk::BufferCreateInfo::default()
                    .size(need as u64)
                    .usage(ash::vk::BufferUsageFlags::TRANSFER_SRC),
                None,
            )
        }
        .ok()?;
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let flags = ash::vk::MemoryPropertyFlags::HOST_VISIBLE
            | ash::vk::MemoryPropertyFlags::HOST_COHERENT;
        let ty = gpu.memory_type(req.memory_type_bits, flags)?;
        let memory = unsafe {
            d.allocate_memory(
                &ash::vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty),
                None,
            )
        }
        .ok()?;
        // SAFETY: a valid buffer and allocation just made, nothing bound to them yet.
        let mapped = unsafe {
            d.bind_buffer_memory(buffer, memory, 0).and_then(|_| {
                d.map_memory(
                    memory,
                    0,
                    ash::vk::WHOLE_SIZE,
                    ash::vk::MemoryMapFlags::empty(),
                )
            })
        };
        let Ok(ptr) = mapped else {
            // SAFETY: the handles are valid and nothing is bound.
            unsafe {
                d.free_memory(memory, None);
                d.destroy_buffer(buffer, None);
            }
            return None;
        };
        let ptr = ptr as *mut u8;
        Some(Upload {
            d,
            buffer,
            memory,
            ptr,
            cap: need,
        })
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        // SAFETY: the device is alive (the backend outlives the overlay), nothing is in use.
        unsafe {
            self.d.destroy_buffer(self.buffer, None);
            self.d.free_memory(self.memory, None);
        }
    }
}

/// Copies the panel `rgba` (`w` x `h`) over the top left of the swapchain image `dst` (in
/// `TRANSFER_DST_OPTIMAL`, recording on `cb`): the only place the panel is drawn, so
/// dumps, captures, replays and hashes never contain it.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_panel(
    cb: ash::vk::CommandBuffer,
    d: &ash::Device,
    dst: ash::vk::Image,
    extent: ash::vk::Extent2D,
    up: &mut Upload,
    rgba: &[u8],
    w: u32,
    h: u32,
) {
    let need = (w * h * 4) as usize;
    if need > up.cap || w == 0 || h == 0 || w > extent.width || h > extent.height {
        return;
    }
    // SAFETY: the mapping holds `cap >= need` bytes and the fence of the frame guards it.
    unsafe {
        std::ptr::copy_nonoverlapping(rgba.as_ptr(), up.ptr, need);
        let region = ash::vk::BufferImageCopy::default()
            .image_subresource(
                ash::vk::ImageSubresourceLayers::default()
                    .aspect_mask(ash::vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(ash::vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })
            .buffer_row_length(w)
            .buffer_image_height(h);
        d.cmd_copy_buffer_to_image(
            cb,
            up.buffer,
            dst,
            ash::vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
    }
}

/// Writes `rgba` (`w` x `h`) as a PNG (no dependency: stored deflate blocks, own CRC32).
#[cfg(test)]
pub(super) fn write_png(
    path: &std::path::Path,
    rgba: &[u8],
    w: u32,
    h: u32,
) -> std::io::Result<()> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
            }
        }
        !crc
    }
    fn chunk(out: &mut Vec<u8>, name: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(name);
        out.extend_from_slice(data);
        let mut c = name.to_vec();
        c.extend_from_slice(data);
        out.extend_from_slice(&crc32(&c).to_be_bytes());
    }
    let mut raw = Vec::with_capacity((w * 4 + 1) as usize * h as usize);
    for y in 0..h as usize {
        raw.push(0);
        for x in 0..w as usize {
            let i = (y * w as usize + x) * 4;
            raw.extend_from_slice(&[rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]);
        }
    }
    // zlib: stored (uncompressed) deflate blocks, then the adler32 of `raw`.
    let mut z = Vec::new();
    z.extend_from_slice(&[0x78, 0x01]);
    let mut pos = 0;
    while pos < raw.len() || (raw.is_empty() && pos == 0) {
        let n = (raw.len() - pos).min(65535);
        let last = pos + n >= raw.len();
        z.push(last as u8);
        z.extend_from_slice(&(n as u16).to_le_bytes());
        z.extend_from_slice(&(!(n as u16)).to_le_bytes());
        z.extend_from_slice(&raw[pos..pos + n]);
        pos += n;
        if raw.is_empty() {
            break;
        }
    }
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in &raw {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut png = Vec::new();
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(&mut png, b"IHDR", &ihdr);
    chunk(&mut png, b"IDAT", &z);
    chunk(&mut png, b"IEND", &[]);
    std::fs::write(path, png)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Sample {
        Sample {
            fps: Some(59.9),
            frame_ms: Some(16.69),
            low1: Some(21.0),
            low01: Some(30.5),
            max10: Some(41.2),
            limit: Limit::Gpu,
            cpu_ms: Some(3.1),
            gpu_ms: Some(12.4),
            ram_mib: Some(1500),
            vram_used: 2048 << 20,
            vram_budget: Some(3072 << 20),
            vram_images: 1600 << 20,
            vram_scratch: 300 << 20,
            vram_pool: 148 << 20,
            pipelines: 321,
            building: 2,
            drawn: (1920, 1080),
            shown: (2560, 1440),
            version: env!("CARGO_PKG_VERSION"),
            rev: option_env!("NATIV64_GIT_REVISION"),
            graph: (0..120).map(|i| 16.0 + (i % 7) as f64).collect(),
        }
    }

    #[test]
    fn lows_on_a_known_series() {
        let mut t: Vec<f64> = vec![10.0; 99];
        t.push(100.0);
        assert_eq!(low_avg(&t, 0.01), Some(100.0), "worst 1 of 100");
        assert_eq!(low_avg(&t, 0.001), Some(100.0));
        let t2: Vec<f64> = (1..=100).map(|i| i as f64).collect();
        // worst 1%: frame 100; worst 10%: 91..=100, average 95.5
        assert_eq!(low_avg(&t2, 0.01), Some(100.0));
        assert_eq!(low_avg(&t2, 0.10), Some(95.5));
        assert_eq!(low_avg(&[], 0.01), None);
    }

    #[test]
    fn layout_at_two_sizes() {
        let (b1, w1, h1) = render(&sample(), 1);
        let (b4, w4, h4) = render(&sample(), 4);
        assert_eq!(b1.len(), (w1 * h1 * 4) as usize);
        assert_eq!(b4.len(), (w4 * h4 * 4) as usize);
        assert_eq!(w4, w1 * 4, "4K scales with the window height");
        assert_eq!(h4, h1 * 4);
        assert!(w1 < h1, "a portrait panel");
        assert!(
            (150..=230).contains(&w1) && (200..=260).contains(&h1),
            "about 190x230 units, got {w1}x{h1}"
        );
    }

    #[test]
    fn glyphs_are_not_mirrored() {
        // F and 4 are asymmetric: their pixels must land on the correct side.
        let (w, h) = (20u32, 12u32);
        let mut buf = vec![0u8; (w * h * 4) as usize];
        text(&mut buf, w, h, 0, 0, 1, "F4", [255, 255, 255, 255]);
        let on = |x: u32, y: u32| buf[((y * w + x) * 4) as usize] == 255;
        // F: full top bar, middle bar stops before the left edge, stem on the left.
        assert!(on(0, 0) && on(4, 0), "F top bar");
        assert!(on(0, 3) && !on(5, 3), "F middle bar starts at the stem");
        assert!(on(0, 1) && !on(5, 5), "F stem on the left only");
        // 4, one cell to the right (x = 6): the diagonal leaves the top left empty.
        assert!(!on(6, 0) && on(10, 0), "4 top right");
        assert!(on(6, 4) && on(10, 4), "4 crossbar");
    }

    #[test]
    fn every_glyph_leaves_its_last_column_empty() {
        for (i, g) in FONT.iter().enumerate() {
            for (row, &bits) in g.iter().enumerate() {
                assert_eq!(
                    bits & 1,
                    0,
                    "glyph {:#x} row {row} touches the cell's last column",
                    32 + i
                );
            }
        }
    }

    #[test]
    fn the_height_fits_every_line_drawn() {
        let (buf, w, h) = render(&sample(), 1);
        let px = |x: u32, y: u32| {
            let i = ((y * w + x) * 4) as usize;
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        };
        let pad = 8u32;
        let ch = 10u32;
        // The last line (the version) is fully drawn, not cut at the bottom.
        let mut has_text = false;
        for yy in (h - pad - ch)..(h - pad) {
            for xx in 0..w {
                let p = px(xx, yy);
                if p[0] > 100 && p != [64, 70, 84, 255] {
                    has_text = true;
                }
            }
        }
        assert!(has_text, "the version line is inside the image");
        // Below the padding there is only background or border, no glyph.
        for yy in (h - pad)..h {
            for xx in 0..w {
                let p = px(xx, yy);
                assert!(
                    p == [6, 7, 10, 255] || p == [64, 70, 84, 255],
                    "stray pixel at ({xx},{yy}): {p:?}"
                );
            }
        }
    }

    #[test]
    fn the_font_covers_every_character_used() {
        let s = sample();
        let mut used = String::new();
        used.push_str(&format!(
            "nativ64 v{} {} fps {} ms 1% low 0.1% longest limit cpu gpu ram vram / images scratch \
             pool pipes built, building res -> - . , : MB GB %",
            s.version,
            num(s.fps, 1),
            num(s.frame_ms, 2),
        ));
        used.push_str(&format!(
            "{}x{} -> {}x{}",
            s.drawn.0, s.drawn.1, s.shown.0, s.shown.1
        ));
        for ch in used.bytes() {
            let g = glyph(ch).expect("printable");
            assert!(ch == b' ' || g.iter().any(|&r| r != 0), "glyph of {ch:#x}");
        }
        for c in 33..=126u8 {
            assert!(glyph(c).unwrap().iter().any(|&r| r != 0), "glyph {c:#x}");
        }
        assert!(glyph(31).is_none() && glyph(127).is_none());
    }

    #[test]
    fn the_limit_is_the_gpu_only_when_it_is_busy_most_of_the_frame() {
        // busy at least half of the frame: gpu
        assert_eq!(limit_of(Some(20.0), Some(30.0), Some(1.0)), Limit::Gpu);
        assert_eq!(limit_of(Some(15.0), Some(30.0), Some(1.0)), Limit::Gpu);
        // busy less than half: cpu
        assert_eq!(limit_of(Some(14.9), Some(30.0), Some(1.0)), Limit::Cpu);
        assert_eq!(limit_of(Some(0.5), Some(2262.0), Some(0.9)), Limit::Cpu);
        // no frame time yet, but the cpu was measured: cpu
        assert_eq!(limit_of(Some(5.0), None, Some(1.0)), Limit::Cpu);
        assert_eq!(limit_of(None, Some(16.0), Some(1.0)), Limit::Cpu);
        // nothing measured: -
        assert_eq!(limit_of(None, None, None), Limit::Unknown);
    }

    #[test]
    fn the_span_is_masked_to_the_valid_bits() {
        assert_eq!(span_ticks(10, 25, u64::MAX), 15);
        assert_eq!(span_ticks(25, 10, u64::MAX), u64::MAX - 14);
        // 32 valid bits: the difference wraps in 32 bits
        assert_eq!(span_ticks(0, u32::MAX as u64 + 5, 0xffff_ffff), 4);
        assert_eq!(span_ticks(0, 0, 0xffff_ffff), 0);
    }

    #[test]
    fn the_frame_timestamps_are_read_back_without_waiting() {
        let Some(g) = super::super::tests::gpu_or_skip() else {
            return;
        };
        let Some(mut p) = GpuProbe::new(&g) else {
            return;
        };
        assert_eq!(p.take_frame_ms(), None, "nothing read yet");
        for _ in 0..2 {
            g.submit_once(|_d, cb| {
                p.begin(cb);
                p.end(cb);
            })
            .unwrap();
            p.frame_done();
            p.poll();
        }
        let ms = p
            .take_frame_ms()
            .expect("two frames were submitted and waited");
        assert!(ms >= 0.0);
        assert_eq!(p.take_frame_ms(), None, "taken");
        // a slot reused after the ring turned is still readable
        for _ in 0..PROBE_SLOTS {
            g.submit_once(|_d, cb| {
                p.begin(cb);
                p.end(cb);
            })
            .unwrap();
            p.frame_done();
        }
        p.poll();
        assert!(p.take_frame_ms().is_some());
    }

    #[test]
    fn a_cpu_sleep_between_two_submissions_is_not_gpu_time() {
        let Some(g) = super::super::tests::gpu_or_skip() else {
            return;
        };
        let Some(mut p) = GpuProbe::new(&g) else {
            return;
        };
        // one frame, two submissions (a texture sync pass, then the draws), 60 ms of CPU
        // between them with the GPU idle
        g.submit_once(|_d, cb| {
            p.begin(cb);
            p.end(cb);
        })
        .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(60));
        g.submit_once(|_d, cb| {
            p.begin(cb);
            p.end(cb);
        })
        .unwrap();
        p.frame_done();
        p.poll();
        let ms = p.take_frame_ms().expect("the frame was measured");
        assert!(
            ms < 60.0,
            "the 60 ms CPU sleep leaked into the {ms} ms of GPU time"
        );
    }

    #[test]
    fn more_pairs_than_ring_slots_in_one_frame_add_up() {
        let Some(g) = super::super::tests::gpu_or_skip() else {
            return;
        };
        let Some(mut p) = GpuProbe::new(&g) else {
            return;
        };
        let n = PROBE_SLOTS + 2;
        for _ in 0..n {
            g.submit_once(|_d, cb| {
                p.begin(cb);
                p.end(cb);
            })
            .unwrap();
        }
        p.frame_done();
        assert_eq!(p.pending.len(), 1, "one frame holds one slot");
        assert_eq!(
            p.pending[0].pairs as usize, n,
            "every submission stamped its pair in the slot"
        );
        p.poll();
        assert!(p.pending.is_empty(), "the frame was read back");
        assert!(p.take_frame_ms().is_some(), "and measured");
    }

    #[test]
    fn more_frames_than_slots_between_polls_are_all_read() {
        let Some(g) = super::super::tests::gpu_or_skip() else {
            return;
        };
        let Some(mut p) = GpuProbe::new(&g) else {
            return;
        };
        for _ in 0..PROBE_SLOTS + 2 {
            g.submit_once(|_d, cb| {
                p.begin(cb);
                p.end(cb);
            })
            .unwrap();
            p.frame_done();
        }
        // no poll in between: the ring filled up, `begin` polled on its own
        p.poll();
        assert!(
            p.pending.is_empty(),
            "no slot was reused while pending: all frames were read"
        );
        assert!(p.take_frame_ms().is_some());
    }

    #[test]
    fn a_begin_without_an_end_does_not_block_later_frames() {
        let Some(g) = super::super::tests::gpu_or_skip() else {
            return;
        };
        let Some(mut p) = GpuProbe::new(&g) else {
            return;
        };
        // a submission whose start was recorded but that failed: its end query was never
        // written, so the frame is aborted instead of blocking the front of the queue
        g.submit_once(|_d, cb| {
            p.begin(cb);
        })
        .unwrap();
        p.abort();
        p.frame_done();
        for _ in 0..2 {
            g.submit_once(|_d, cb| {
                p.begin(cb);
                p.end(cb);
            })
            .unwrap();
            p.frame_done();
        }
        p.poll();
        assert!(
            p.pending.is_empty(),
            "the aborted frame did not block the queue"
        );
        assert!(
            p.take_frame_ms().is_some(),
            "the later frames were measured"
        );
    }

    #[test]
    fn a_fence_wait_is_not_cpu_time() {
        let t0 = std::time::Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(30));
        let total_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(total_ms >= 30.0);
        // half of the elapsed was a fence wait: cpu is only the other half
        let waited_ns = (t0.elapsed().as_nanos() / 2) as u64;
        let w = worked_ms(t0, waited_ns);
        assert!(
            w < total_ms - 5.0,
            "{w} ms still counts the fence wait ({total_ms} ms elapsed)"
        );
        assert!(w > total_ms / 2.0 - 10.0, "{w} ms lost real work too");
    }

    #[test]
    fn every_execute_of_a_frame_counts_until_its_present() {
        let Some(g) = super::super::tests::gpu_or_skip() else {
            return;
        };
        let mut o = Overlay::new();
        o.attach_probe(&g);
        if o.probe.is_none() {
            return;
        }
        for _ in 0..3 {
            g.submit_if(|_d, cb| {
                o.probe_begin(cb);
                o.probe_discard();
                false
            })
            .unwrap();
            g.submit_once(|_d, cb| {
                o.probe_begin(cb);
                o.probe_end(cb);
            })
            .unwrap();
        }
        let p = o.probe.as_ref().unwrap();
        assert_eq!((p.pending.len(), p.pending[0].pairs), (1, 3), "one frame");
        o.note_present(0.0);
        g.submit_once(|_d, cb| {
            o.probe_begin(cb);
            o.probe_end(cb);
        })
        .unwrap();
        let p = o.probe.as_ref().unwrap();
        assert_eq!(
            (p.pending.len(), p.pending[1].pairs),
            (2, 1),
            "the next one"
        );
    }

    #[test]
    fn off_records_nothing() {
        assert!(!enabled_for(None));
        assert!(!enabled_for(Some("0")));
        assert!(enabled_for(Some("1")));
        let mut o = Overlay::new();
        assert!(o.frames.is_empty());
        assert!(o.panel.is_none());
        o.note_present(1.0);
        assert_eq!(o.frames.len(), 1, "the first present has no time yet");
        o.note_present(1.0);
        assert_eq!(o.frames.len(), 2);
    }

    #[test]
    fn the_panel_is_written_to_png_when_asked() {
        let Ok(path) = std::env::var("NATIV64_OVERLAY_PNG") else {
            return;
        };
        // panel.png at scale 2, panel-4k.png at scale 4.
        let p = std::path::PathBuf::from(&path);
        let (rgba, w, h) = render(&sample(), 2);
        write_png(&p, &rgba, w, h).unwrap();
        let meta = std::fs::metadata(&p).unwrap();
        assert!(meta.len() > 100);
        let head = std::fs::read(&p).unwrap();
        assert_eq!(&head[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        let p4 = p.with_file_name(format!(
            "{}-4k.png",
            p.file_stem().unwrap().to_str().unwrap()
        ));
        let (rgba4, w4, h4) = render(&sample(), 4);
        write_png(&p4, &rgba4, w4, h4).unwrap();
        assert!(std::fs::metadata(&p4).unwrap().len() > 100);
    }
}
