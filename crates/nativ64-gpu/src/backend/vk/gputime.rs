//! Optional GPU timing of the replayed commands (`NATIV64_GPU_TIMES=<n>`): a timestamp before
//! and after each compute dispatch, indirect execution, draw and mesh dispatch of a replayed
//! submission, and one at each end of the command buffer. Every 60 presented frames, and when
//! the backend ends (a replayed capture presents only a few), the `n` programs with the most
//! GPU time are printed to stderr (per frame: milliseconds, commands, groups), by pipeline and
//! kind of command, with the total of the timed commands and of the submissions, then reset. A submission times at most `MAX_TIMED` commands; the rest are
//! counted as untimed. Draws of one rendering instance overlap on the GPU: their times are the
//! span between two bottom-of-pipe stamps, so they share the overlap rather than add up.

use super::Gpu;
use crate::fx::HashMap;
use ash::{vk, Device};
use std::sync::OnceLock;

/// The commands timed in one submission.
const MAX_TIMED: u32 = 16384;
/// Two per command, and the two of the command buffer.
const QUERIES: u32 = 2 * MAX_TIMED + 2;

/// How many programs a report lists: None when timing is off.
fn listed() -> Option<usize> {
    static N: OnceLock<Option<usize>> = OnceLock::new();
    *N.get_or_init(|| {
        let v = std::env::var("NATIV64_GPU_TIMES").ok()?;
        match v.parse() {
            Ok(0) => None,
            Ok(n) => Some(n),
            Err(_) => (!v.is_empty()).then_some(20),
        }
    })
}

#[derive(Default)]
struct Program {
    ticks: u64,
    dispatches: u64,
    /// The group counts of the longest dispatch, and its ticks.
    longest: ([u32; 3], u64),
}

/// The sums since the last report.
#[derive(Default)]
struct Totals {
    /// By pipeline serial and kind of command (`cs`, `cs-indirect`, `draw`, `mesh`, ...).
    programs: HashMap<(u64, &'static str), Program>,
    submissions: u64,
    submission_ticks: u64,
    untimed: u64,
}

impl Totals {
    fn add(&mut self, key: (u64, &'static str), groups: [u32; 3], ticks: u64) {
        let p = self.programs.entry(key).or_default();
        p.ticks += ticks;
        p.dispatches += 1;
        if ticks >= p.longest.1 {
            p.longest = (groups, ticks);
        }
    }

    /// The report of `frames` frames, `period` nanoseconds per tick.
    fn lines(
        &self,
        frames: u64,
        period: f64,
        n: usize,
        names: &HashMap<u64, String>,
    ) -> Vec<String> {
        let ms = |ticks: u64| ticks as f64 * period / 1e6 / frames.max(1) as f64;
        let mut all: Vec<_> = self.programs.iter().collect();
        all.sort_by(|a, b| b.1.ticks.cmp(&a.1.ticks).then(a.0.cmp(b.0)));
        let dispatch: u64 = all.iter().map(|p| p.1.ticks).sum();
        let count: u64 = all.iter().map(|p| p.1.dispatches).sum();
        let mut out = vec![format!(
            "nativ64-gputime: per frame over {frames}: submissions {:.2} ms ({:.1}), \
             commands {:.2} ms ({:.1}), programs {}, untimed {}",
            ms(self.submission_ticks),
            self.submissions as f64 / frames.max(1) as f64,
            ms(dispatch),
            count as f64 / frames.max(1) as f64,
            all.len(),
            self.untimed,
        )];
        for ((serial, kind), p) in all.into_iter().take(n) {
            out.push(format!(
                "nativ64-gputime:   {:9.3} ms {:7.2}x longest {:?} {:.3} ms pipeline {serial} {kind} {}",
                ms(p.ticks),
                p.dispatches as f64 / frames.max(1) as f64,
                p.longest.0,
                p.longest.1 as f64 * period / 1e6,
                names.get(serial).map_or("", String::as_str),
            ));
        }
        out
    }
}

pub(super) struct GpuTimes {
    pool: vk::QueryPool,
    /// Nanoseconds per tick, and the valid bits of a timestamp.
    period: f64,
    mask: u64,
    listed: usize,
    /// The commands of the submission being recorded: pipeline serial, kind and groups (zero
    /// when unknown on the CPU).
    pending: Vec<((u64, &'static str), [u32; 3])>,
    /// What each pipeline serial timed so far is.
    names: HashMap<u64, String>,
    totals: Totals,
    /// Frames presented since the last report.
    frames: u64,
    /// The submission ticks and frames already read by `take_frame_ms`.
    taken_ticks: u64,
    taken_frames: u64,
}

impl GpuTimes {
    /// None when timing is off, or the queue has no timestamps.
    pub(super) fn from_env(gpu: &Gpu) -> Option<Self> {
        Self::new(gpu, listed()?)
    }

    fn new(gpu: &Gpu, listed: usize) -> Option<Self> {
        let (period, bits) = gpu.timestamps();
        if bits == 0 {
            eprintln!("nativ64-gputime: the queue has no timestamps");
            return None;
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(QUERIES);
        // SAFETY: a valid description; the pool is destroyed by `destroy`.
        let pool = unsafe { gpu.device.create_query_pool(&info, None) }.ok()?;
        Some(GpuTimes {
            pool,
            period,
            mask: u64::MAX >> (64 - bits.min(64)),
            listed,
            pending: Vec::new(),
            names: HashMap::default(),
            totals: Totals::default(),
            frames: 0,
            taken_ticks: 0,
            taken_frames: 0,
        })
    }

    fn stamp(&self, d: &Device, cb: vk::CommandBuffer, query: u32) {
        // SAFETY: `cb` is recording, the query was reset at the start of the submission and
        // is written once in it.
        unsafe {
            d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.pool, query)
        }
    }

    /// At the start of a submission's command buffer.
    pub(super) fn begin(&mut self, d: &Device, cb: vk::CommandBuffer) {
        self.pending.clear();
        // SAFETY: `cb` is recording outside a rendering instance; the last submission that
        // used the pool was waited for.
        unsafe { d.cmd_reset_query_pool(cb, self.pool, 0, QUERIES) };
        self.stamp(d, cb, 0);
    }

    /// At the end of it.
    pub(super) fn end(&self, d: &Device, cb: vk::CommandBuffer) {
        self.stamp(d, cb, 1);
    }

    /// Before a command of the pipeline `serial` (`kind`: `cs`, `draw`, `mesh`, ...); true when
    /// `after` must follow it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn before(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        serial: u64,
        kind: &'static str,
        groups: [u32; 3],
        name: impl FnOnce() -> String,
    ) -> bool {
        let i = self.pending.len() as u32;
        if i >= MAX_TIMED {
            self.totals.untimed += 1;
            return false;
        }
        self.names.entry(serial).or_insert_with(name);
        self.pending.push(((serial, kind), groups));
        self.stamp(d, cb, 2 + 2 * i);
        true
    }

    pub(super) fn after(&self, d: &Device, cb: vk::CommandBuffer) {
        let i = self.pending.len() as u32 - 1;
        self.stamp(d, cb, 3 + 2 * i);
    }

    /// Adds the times of the submission that was waited for.
    pub(super) fn collect(&mut self, d: &Device) {
        let mut times = vec![0u64; 2 + 2 * self.pending.len()];
        // SAFETY: the first `times.len()` queries were all written by the finished submission.
        let read = unsafe {
            d.get_query_pool_results(
                self.pool,
                0,
                &mut times,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        };
        if read.is_err() {
            return;
        }
        let span = |a: usize| times[a + 1].wrapping_sub(times[a]) & self.mask;
        self.totals.submissions += 1;
        self.totals.submission_ticks += span(0);
        for (i, (key, groups)) in self.pending.drain(..).enumerate() {
            self.totals.add(key, groups, span(2 + 2 * i));
        }
    }

    /// At each present.
    pub(super) fn presented(&mut self) {
        self.frames += 1;
    }

    /// The mean GPU milliseconds of the submissions per presented frame since the last call,
    /// from the counters `report` also uses: None when nothing was timed.
    pub(super) fn take_frame_ms(&mut self) -> Option<f64> {
        let ticks = self.totals.submission_ticks;
        let frames = self.frames;
        let dt = ticks.saturating_sub(self.taken_ticks);
        let df = frames.saturating_sub(self.taken_frames);
        self.taken_ticks = ticks;
        self.taken_frames = frames;
        (df > 0).then(|| dt as f64 * self.period / 1e6 / df as f64)
    }

    /// Prints the times of the frames presented since the last report, if any was timed.
    pub(super) fn report(&mut self) {
        let totals = std::mem::take(&mut self.totals);
        let frames = std::mem::take(&mut self.frames);
        if totals.submissions == 0 {
            return;
        }
        for l in totals.lines(frames, self.period, self.listed, &self.names) {
            eprintln!("{l}");
        }
    }

    pub(super) fn destroy(&self, d: &Device) {
        // SAFETY: the device is idle.
        unsafe { d.destroy_query_pool(self.pool, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::gpu_or_skip;
    use super::*;

    #[test]
    fn the_report_ranks_the_programs_by_their_time_per_frame() {
        let mut t = Totals::default();
        t.add((1, "cs"), [1, 1, 1], 1_000_000);
        t.add((2, "draw"), [8, 8, 1], 4_000_000);
        t.add((2, "draw"), [16, 8, 1], 6_000_000);
        t.submissions = 4;
        t.submission_ticks = 20_000_000;
        let names = [(2, "cs b".to_string())].into_iter().collect();
        let l = t.lines(2, 1.0, 1, &names);
        assert_eq!(l.len(), 2, "{l:?}");
        assert!(
            l[0].contains("submissions 10.00 ms (2.0), commands 5.50 ms (1.5)"),
            "{}",
            l[0]
        );
        assert!(
            l[1].contains("5.000 ms    1.00x longest [16, 8, 1] 6.000 ms pipeline 2 draw cs b"),
            "{}",
            l[1]
        );
    }

    #[test]
    fn the_timestamps_of_a_submission_are_collected() {
        let Some(g) = gpu_or_skip() else { return };
        let Some(mut t) = GpuTimes::new(&g, 4) else {
            return;
        };
        for _ in 0..2 {
            g.submit_once(|d, cb| {
                t.begin(d, cb);
                assert!(t.before(d, cb, 7, "cs", [1, 2, 3], || "cs".into()));
                t.after(d, cb);
                t.end(d, cb);
            })
            .unwrap();
            t.collect(&g.device);
        }
        let p = &t.totals.programs[&(7, "cs")];
        assert_eq!((t.totals.submissions, p.dispatches), (2, 2));
        assert_eq!(t.names[&7], "cs");
        t.presented();
        t.report();
        assert!(t.totals.programs.is_empty());
        t.destroy(&g.device);
    }
}
