//! The offline replay of a capture directory (`nativ64-replay`): the logic of the binary.
//!
//! ```text
//! nativ64-replay <capture dir> [--out <dir>] [--passes all|<n,n,..>] [--draws] [--repeat <k>]
//! ```
//!
//! Steps, in this order (the order matters: the captured addresses are ours to take only before
//! anything else maps memory):
//!
//! 1. Read the header and the index of the granules; [`plan`] the address ranges the capture
//!    needs (granules, descriptor heap memory, the blocks of the objects) and [`reserve`] them
//!    in the memory table. A range somebody else already holds is a [`Collision`]: the process
//!    runs itself again (a new address-space layout), at most [`MAX_TRIES`] times.
//! 2. Restore the view registry, then every object at its captured address.
//! 3. Open Vulkan headless, put the GPU-owned images back.
//! 4. For each event: an execute writes its granules into memory (then re-stamps the object
//!    blocks they cover) and runs; a present shows the planes and compares what it drew with
//!    what the live run measured (`live.txt` of the capture directory).

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use crate::backend::vk::{self, ReplayPasses, ReplayStats};
use crate::capture::file::{CaptureReader, Event, Granule, LiveStats, Objects, GRANULE, PAGE};
use crate::d3d12::{descriptor, pipeline, query, resource, rootobj, signature};
use crate::xobj::PREFIX_SIZE;
use nativ64::api_ms_win_core_memory as table;

/// Runs of the process, the first included, before a collision is final.
pub const MAX_TRIES: u32 = 8;
/// The environment variable that counts the runs.
const TRY_VAR: &str = "NATIV64_REPLAY_TRY";

/// What the command line asked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub dir: PathBuf,
    pub out: PathBuf,
    /// The pass map selection (`all` or pass numbers), when asked.
    pub passes: Option<String>,
    pub draws: bool,
    pub repeat: u32,
}

const USAGE: &str =
    "usage: nativ64-replay <capture dir> [--out <dir>] [--passes all|<n,n,..>] [--draws] [--repeat <k>]";

/// Parses the arguments after the program name.
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut dir = None;
    let mut out = None;
    let mut passes = None;
    let mut draws = false;
    let mut repeat = 1u32;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |what: &str| {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{what} needs a value\n{USAGE}"))
        };
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--passes" => {
                let v = value("--passes")?;
                if v != "all" {
                    ReplayPasses::parse(&v)?;
                }
                passes = Some(v);
            }
            "--draws" => draws = true,
            "--repeat" => {
                repeat = value("--repeat")?
                    .parse()
                    .ok()
                    .filter(|&k| k >= 1)
                    .ok_or("--repeat takes a number of at least 1")?;
            }
            "-h" | "--help" => return Err(USAGE.into()),
            s if s.starts_with("--") => return Err(format!("unknown option {s}\n{USAGE}")),
            s => {
                if dir.replace(PathBuf::from(s)).is_some() {
                    return Err(format!("one capture directory only\n{USAGE}"));
                }
            }
        }
    }
    let dir = dir.ok_or_else(|| USAGE.to_string())?;
    let out = out.unwrap_or_else(|| dir.join("replay"));
    Ok(Options {
        dir,
        out,
        passes,
        draws,
        repeat,
    })
}

/// The address ranges a replay takes, as `(start, length)` sorted and without overlap.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// Reserved, in whole granules.
    pub reserve: Vec<(usize, usize)>,
    /// Committed (readable and writable), in whole pages: a subset of `reserve`.
    pub commit: Vec<(usize, usize)>,
}

/// Merges `(start, end)` intervals that overlap or touch.
fn merge(mut v: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    v.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(v.len());
    for (s, e) in v {
        match out.last_mut() {
            Some(l) if s <= l.1 => l.1 = l.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

fn as_len(v: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    v.into_iter().map(|(s, e)| (s, e - s)).collect()
}

/// The block (`obj - PREFIX_SIZE`, length) of every object of a capture.
pub fn object_blocks(o: &Objects) -> Vec<(usize, usize)> {
    let block = |obj: usize, size: usize| (obj.saturating_sub(PREFIX_SIZE), size);
    let mut v = Vec::new();
    let size = resource::restored_block_size();
    v.extend(o.resources.iter().map(|c| block(c.obj, size)));
    let size = descriptor::restored_block_size();
    v.extend(o.heaps.iter().map(|c| block(c.obj, size)));
    let size = pipeline::restored_block_size();
    v.extend(o.pipelines.iter().map(|c| block(c.obj, size)));
    let size = rootobj::restored_block_size();
    v.extend(o.root_signatures.iter().map(|c| block(c.obj, size)));
    let size = signature::restored_block_size();
    v.extend(o.command_signatures.iter().map(|c| block(c.obj, size)));
    let size = query::restored_block_size();
    v.extend(o.query_heaps.iter().map(|c| block(c.obj, size)));
    v
}

/// `D3D12_RESOURCE_DIMENSION_BUFFER`.
const BUFFER: u32 = 1;
/// The widest buffer a replay takes whole (a wider one is a description we misread).
const BUFFER_SPAN_CAP: u64 = 1 << 28;
/// The address space all the buffers a replay takes whole may add up to; a buffer past it is
/// refused (and named on stderr). It is not a RAM budget: committing is an `mprotect` of a
/// `MAP_NORESERVE` mapping, so a page costs nothing until a granule is written to it or the GPU
/// imports it (imports have their own cap).
const BUFFER_TOTAL_CAP: u64 = 1 << 36;

/// The ranges `(start, length)` of the buffers of a capture that hold a captured granule: its
/// buffer resources and the buffer views of memory without a resource object.
///
/// A capture copies committed pages only, and a title's buffer may have none behind parts of it
/// (pages it never mapped). The live backend binds such a buffer sparsely; a replay imports a
/// view from one committed run, so it takes these buffers whole, the missing pages zero.
/// Without that the whole view is refused and every load through it reads 0.
pub fn buffer_spans(
    objects: &Objects,
    granules: impl IntoIterator<Item = u64>,
) -> Vec<(usize, usize)> {
    let held: std::collections::BTreeSet<u64> = granules.into_iter().collect();
    let resources = objects
        .resources
        .iter()
        .filter(|r| r.desc.dimension == BUFFER)
        .map(|r| (r.address, r.desc.width));
    let placed = objects.views.iter().filter_map(|(_, v)| match v {
        descriptor::View::Placed(_, rd, vd) if rd[0] == BUFFER => Some((
            u64::from(vd[10]) | u64::from(vd[11]) << 32,
            u64::from(rd[4]) | u64::from(rd[5]) << 32,
        )),
        _ => None,
    });
    let mut v: Vec<(usize, usize)> = resources
        .chain(placed)
        .filter(|&(a, n)| a != 0 && n != 0 && n <= BUFFER_SPAN_CAP && a.checked_add(n).is_some())
        .filter(|&(a, n)| {
            let first = a & !(GRANULE as u64 - 1);
            held.range(first..a + n).next().is_some()
        })
        .map(|(a, n)| (a as usize, n as usize))
        .collect();
    v.sort_unstable();
    v.dedup();
    let mut total = 0u64;
    v.retain(|&(a, n)| {
        if total + n as u64 > BUFFER_TOTAL_CAP {
            eprintln!(
                "replay: buffer {a:#x} ({n} bytes) refused: the buffers taken whole would pass {BUFFER_TOTAL_CAP} bytes"
            );
            return false;
        }
        total += n as u64;
        true
    });
    eprintln!(
        "replay: {} buffers taken whole ({total} bytes of address space)",
        v.len()
    );
    v
}

/// What to take for granules `(address, committed-page bitmap)`, heap ranges `(address,
/// length)` and `blocks` (the objects', and the buffers of [`buffer_spans`]).
pub fn plan_ranges(
    granules: impl IntoIterator<Item = (u64, u16)>,
    heaps: &[(u64, u64)],
    blocks: &[(usize, usize)],
) -> Plan {
    let gran = GRANULE;
    let mut reserve = Vec::new();
    let mut commit = Vec::new();
    for (addr, bitmap) in granules {
        let a = addr as usize;
        reserve.push((a, a + gran));
        for i in 0..gran / PAGE {
            if bitmap >> i & 1 == 1 {
                commit.push((a + i * PAGE, a + (i + 1) * PAGE));
            }
        }
    }
    let spans = heaps
        .iter()
        .map(|&(a, n)| (a as usize, (a + n) as usize))
        .chain(blocks.iter().map(|&(a, n)| (a, a + n)));
    for (s, e) in spans {
        if e <= s {
            continue;
        }
        let (ps, pe) = (s & !(PAGE - 1), (e + PAGE - 1) & !(PAGE - 1));
        commit.push((ps, pe));
        reserve.push((ps & !(gran - 1), (pe + gran - 1) & !(gran - 1)));
    }
    Plan {
        reserve: as_len(merge(reserve)),
        commit: as_len(merge(commit)),
    }
}

/// A range somebody else already holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Collision {
    pub start: usize,
    pub len: usize,
}

impl std::fmt::Display for Collision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the range {:#x}..{:#x} is already mapped",
            self.start,
            self.start + self.len
        )
    }
}

/// Takes the ranges of `plan` in the memory table: reserved with `MAP_FIXED_NOREPLACE` (an
/// existing mapping is a [`Collision`], nothing is replaced), then committed read-write.
pub fn reserve(plan: &Plan) -> Result<(), Collision> {
    for &(start, len) in &plan.reserve {
        table::alloc(start, len, table::MEM_RESERVE, 0x01, None)
            .map_err(|_| Collision { start, len })?;
    }
    for &(start, len) in &plan.commit {
        table::alloc(start, len, table::MEM_COMMIT, 0x04, None)
            .map_err(|_| Collision { start, len })?;
    }
    Ok(())
}

/// What to do about a collision in run number `run` (1-based).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AfterCollision {
    /// Run again as run number `n`.
    Again(u32),
    GiveUp,
}

pub fn after_collision(run: u32) -> AfterCollision {
    if run < MAX_TRIES {
        AfterCollision::Again(run + 1)
    } else {
        AfterCollision::GiveUp
    }
}

/// The run this process is, from the environment (1 when unset).
fn current_run() -> u32 {
    std::env::var(TRY_VAR)
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(1)
}

/// Runs this program again with the same arguments as run `next`; only returns on failure.
fn reexec(next: u32) -> std::io::Error {
    use std::os::unix::process::CommandExt;
    std::process::Command::new("/proc/self/exe")
        .args(std::env::args_os().skip(1))
        .env(TRY_VAR, next.to_string())
        .exec()
}

/// The object blocks as they stand after the objects were restored, to put back when a
/// granule written over them replaced the bytes.
struct Stamps {
    /// Block start to its bytes.
    blocks: BTreeMap<usize, Vec<u8>>,
    /// The longest block.
    longest: usize,
}

impl Stamps {
    /// Reads `blocks` (restored, in mapped memory).
    fn take(blocks: &[(usize, usize)]) -> Stamps {
        let mut map = BTreeMap::new();
        for &(start, len) in blocks {
            // SAFETY: the block pages were committed by `reserve` and the object was
            // written there.
            let bytes = unsafe { std::slice::from_raw_parts(start as *const u8, len) }.to_vec();
            map.insert(start, bytes);
        }
        Stamps {
            longest: blocks.iter().map(|b| b.1).max().unwrap_or(0),
            blocks: map,
        }
    }

    /// Writes back the blocks that overlap `start..end`.
    fn restamp(&self, start: usize, end: usize) -> usize {
        let mut n = 0;
        // a block that starts more than the longest block before `start` ends before it
        let from = start.saturating_sub(self.longest);
        for (&s, b) in self.blocks.range(from..end) {
            if s + b.len() > start {
                // SAFETY: a restored block, in committed memory.
                unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), s as *mut u8, b.len()) };
                n += 1;
            }
        }
        n
    }
}

/// The last captured bytes of every granule written so far: what the next copy of the same
/// granule is compared with, so that only what the game changed in between is written (the bytes
/// the replayed GPU wrote in the meantime are not the capture's to take back).
#[derive(Default)]
struct Seen {
    last: std::collections::HashMap<u64, Vec<u8>>,
}

impl Seen {
    /// Writes `g` into memory: all of it the first time, afterwards the bytes that differ from
    /// the previous capture of the granule. Returns the number of bytes written.
    fn write(&mut self, g: &Granule) -> usize {
        let Some(prev) = self.last.get_mut(&g.addr) else {
            write_granule(g);
            self.last.insert(g.addr, g.data.clone());
            return GRANULE;
        };
        let base = g.addr as usize;
        let mut n = 0;
        let mut i = 0;
        while i < GRANULE {
            if g.data[i] == prev[i] {
                i += 1;
                continue;
            }
            let first = i;
            while i < GRANULE && g.data[i] != prev[i] {
                i += 1;
            }
            // SAFETY: `reserve` committed the pages of every captured granule, read-write; a
            // page that differs from the previous copy was captured, so it is in the bitmap
            // of one of the copies.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    g.data[first..].as_ptr(),
                    (base + first) as *mut u8,
                    i - first,
                );
            }
            n += i - first;
        }
        prev.copy_from_slice(&g.data);
        n
    }
}

/// Writes the committed pages of `g` into memory.
fn write_granule(g: &Granule) {
    let base = g.addr as usize;
    let mut i = 0;
    while i < GRANULE / PAGE {
        if g.committed >> i & 1 == 0 {
            i += 1;
            continue;
        }
        let first = i;
        while i < GRANULE / PAGE && g.committed >> i & 1 == 1 {
            i += 1;
        }
        let (at, len) = (first * PAGE, (i - first) * PAGE);
        // SAFETY: `reserve` committed every page of the bitmap, read-write.
        unsafe {
            std::ptr::copy_nonoverlapping(g.data[at..].as_ptr(), (base + at) as *mut u8, len);
        }
    }
}

/// The plane hashes `live.txt` of a capture holds: plane index to hash.
pub fn parse_live(text: &str) -> Vec<(usize, u64)> {
    text.lines()
        .filter_map(|l| {
            let mut w = l.split_whitespace();
            (w.next()? == "plane").then_some(())?;
            let k: usize = w.next()?.parse().ok()?;
            let words: Vec<&str> = l.split_whitespace().collect();
            let at = words.iter().rposition(|&x| x == "hash")?;
            let h = u64::from_str_radix(words.get(at + 1)?, 16).ok()?;
            Some((k, h))
        })
        .collect()
}

fn delta(now: ReplayStats, before: ReplayStats) -> LiveStats {
    let (a, b) = (now.draw_skips, before.draw_skips);
    LiveStats {
        drawn: now.drawn - before.drawn,
        skip_pipeline: a.pipeline - b.pipeline,
        skip_memory: a.memory - b.memory,
        skip_target: a.target - b.target,
        skip_state: a.state - b.state,
        dispatched: now.dispatched - before.dispatched,
    }
}

fn live_line(s: &LiveStats) -> String {
    format!(
        "drawn={} skips=pipe:{},mem:{},target:{},state:{}",
        s.drawn, s.skip_pipeline, s.skip_memory, s.skip_target, s.skip_state
    )
}

/// What a replay did.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// Events of one repetition.
    pub events: u32,
    /// Draws recorded into Vulkan by one repetition.
    pub drawn: u64,
    /// The plane hashes of each present of each repetition, in order.
    pub planes: Vec<Vec<Vec<Option<vk::PlaneHash>>>>,
    /// Planes that matched the live hashes, and that differed.
    pub matched: u32,
    pub differed: u32,
}

impl Report {
    /// Whether every repetition gave the hashes the first gave.
    pub fn repeatable(&self) -> bool {
        self.planes
            .first()
            .is_none_or(|f| self.planes.iter().all(|r| r == f))
    }
}

/// Recreates every object at its captured address. The failures are returned as texts.
fn restore_objects(o: &Objects) -> Vec<String> {
    let mut bad = Vec::new();
    let mut check = |what: &str, obj: usize, p: *mut std::ffi::c_void| {
        if p as usize != obj {
            bad.push(format!("{what} at {obj:#x} was not restored"));
        }
    };
    descriptor::set_sweep_enabled(false);
    descriptor::restore_views(o.views.clone());
    // SAFETY: `reserve` made every object's block writable memory nothing else uses.
    unsafe {
        for c in &o.resources {
            check("resource", c.obj, resource::restore_resource(c));
        }
        for c in &o.heaps {
            check("descriptor heap", c.obj, descriptor::restore_heap(c));
        }
        for c in &o.root_signatures {
            check("root signature", c.obj, rootobj::restore_root_signature(c));
        }
        for c in &o.command_signatures {
            check(
                "command signature",
                c.obj,
                signature::restore_command_signature(c),
            );
        }
        for c in &o.query_heaps {
            check("query heap", c.obj, query::restore_query_heap(c));
        }
        for c in &o.pipelines {
            check("pipeline", c.obj, pipeline::restore_pipeline(c));
        }
    }
    bad
}

/// What stops a replay.
#[derive(Debug)]
pub enum ReplayError {
    Capture(crate::capture::file::CaptureError),
    Collision(Collision),
    Other(String),
}

impl std::fmt::Display for ReplayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReplayError::Capture(e) => write!(f, "{e}"),
            ReplayError::Collision(c) => write!(f, "{c}"),
            ReplayError::Other(e) => write!(f, "{e}"),
        }
    }
}

impl From<crate::capture::file::CaptureError> for ReplayError {
    fn from(e: crate::capture::file::CaptureError) -> Self {
        ReplayError::Capture(e)
    }
}

/// Reads the capture and takes its memory: step 1, which has to come before anything heavy.
pub fn prepare(dir: &Path) -> Result<(CaptureReader, Objects, Plan), ReplayError> {
    let reader = CaptureReader::open(dir)?;
    let objects = reader.objects()?;
    let granules = (0..reader.granule_count()).filter_map(|id| reader.granule_at(id));
    let heaps: Vec<(u64, u64)> = objects.heaps.iter().map(|h| h.memory).collect();
    let granules: Vec<(u64, u16)> = granules.collect();
    let mut blocks = object_blocks(&objects);
    blocks.extend(buffer_spans(&objects, granules.iter().map(|g| g.0)));
    let plan = plan_ranges(granules, &heaps, &blocks);
    reserve(&plan).map_err(ReplayError::Collision)?;
    Ok((reader, objects, plan))
}

/// Steps 2 to 4 on a capture whose memory `prepare` took.
pub fn replay(
    opts: &Options,
    reader: &CaptureReader,
    objects: &Objects,
) -> Result<Report, ReplayError> {
    let other = |e: String| ReplayError::Other(e);
    let selection = opts
        .passes
        .as_deref()
        .filter(|&p| p != "all")
        .map(ReplayPasses::parse)
        .transpose()
        .map_err(other)?;
    let blocks = object_blocks(objects);
    let bad = restore_objects(objects);
    if !bad.is_empty() {
        return Err(other(bad.join("; ")));
    }
    let stamps = Stamps::take(&blocks);
    let header = reader.header().clone();

    vk::enter_replay_mode();
    let mut gpu = vk::Gpu::open().map_err(|e| other(format!("no Vulkan device: {e}")))?;
    eprintln!(
        "nativ64-replay: Vulkan on {} (the capture was made on {})",
        gpu.name(),
        header.device
    );
    gpu.persist_pipelines();
    let gpu: &'static vk::Gpu = Box::leak(Box::new(gpu));
    crate::backend::save_at_exit(gpu);
    let mut b = vk::VkBackend::new(gpu);
    let frames_dir = opts.out.join("frames");
    b.set_dump_dir(frames_dir);
    b.set_frames(header.frame);

    let live = std::fs::read_to_string(opts.dir.join("live.txt"))
        .map(|t| parse_live(&t))
        .unwrap_or_default();
    let mut report = Report::default();
    for rep in 0..opts.repeat {
        let mut seen = Seen::default();
        if let Some(passes) = &selection {
            b.select_replay_passes(passes);
        }
        if opts.repeat > 1 {
            println!("repetition {} of {}", rep + 1, opts.repeat);
        }
        let mut images = 0;
        for img in reader.images()? {
            let img = img?;
            b.restore_image(&img).map_err(other)?;
            images += 1;
        }
        eprintln!("nativ64-replay: {images} GPU-owned images restored");
        if rep == 0 {
            if let Some(p) = &opts.passes {
                b.arm_pass_map(p);
            }
        }
        let mut presents = Vec::new();
        let (mut events, mut drawn) = (0u32, 0u64);
        let mut before = b.stats;
        for ev in reader.events()? {
            events += 1;
            match ev? {
                Event::Execute { lists, granules } => {
                    for id in granules {
                        let g = reader.granule(id)?;
                        seen.write(&g);
                        stamps.restamp(g.addr as usize, g.addr as usize + GRANULE);
                    }
                    b.execute(&lists);
                }
                Event::Present { planes, stats } => {
                    b.present_planes(&planes, None);
                    if let Some(passes) = &selection {
                        b.select_replay_passes(passes);
                    }
                    let mine = delta(b.stats, before);
                    before = b.stats;
                    drawn += mine.drawn;
                    println!(
                        "present: live {} / replay {}",
                        live_line(&stats),
                        live_line(&mine)
                    );
                    let hashes = b.plane_hashes(&planes);
                    for (k, h) in hashes.iter().enumerate() {
                        let Some(h) = h else {
                            println!("plane {k}: no colour image");
                            continue;
                        };
                        let want = live.iter().find(|&&(i, _)| i == k).map(|&(_, x)| x);
                        match want {
                            Some(w) => {
                                let same = w == h.hash;
                                if same {
                                    report.matched += 1;
                                } else {
                                    report.differed += 1;
                                }
                                println!(
                                    "plane {k}: live {w:016x} replay {:016x} {}",
                                    h.hash,
                                    if same { "MATCH" } else { "DIFFER" }
                                );
                            }
                            None => println!(
                                "plane {k}: replay {:016x} ({:?} {}x{}; no live hash)",
                                h.hash, h.format, h.width, h.height
                            ),
                        }
                    }
                    presents.push(hashes);
                }
            }
        }
        report.events = events;
        report.drawn = drawn;
        report.planes.push(presents);
        let _ = std::io::stdout().flush();
    }
    // The replay's dumps are complete before the run ends.
    b.flush_dumps();
    // saved here, not at exit, so that the summary `main` prints is the last output
    gpu.save_pipeline_cache();
    if selection.is_some() {
        let (attempted, compiled) = b.replay_pipeline_counts();
        eprintln!(
            "nativ64-replay: selected passes compiled {compiled} pipeline variants ({attempted} attempted, {} refused)",
            attempted - compiled
        );
    }
    Ok(report)
}

/// The text after `planes:` in the summary line: `p0=<hash> p1=<hash>` of the last present.
fn planes_text(report: &Report) -> String {
    let last = report.planes.last().and_then(|r| r.last());
    match last {
        None => "none".into(),
        Some(p) => p
            .iter()
            .enumerate()
            .map(|(k, h)| match h {
                Some(h) => format!("p{k}={:016x}", h.hash),
                None => format!("p{k}=none"),
            })
            .collect::<Vec<_>>()
            .join(" "),
    }
}

/// The program: the arguments after its name; the exit code.
pub fn main(args: &[String]) -> i32 {
    let opts = match parse_args(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    // a replay never captures: with the live run's variables inherited it would overwrite
    // the very directory it reads
    std::env::remove_var("NATIV64_CAPTURE_FRAME");
    std::env::remove_var("NATIV64_CAPTURE_DIR");
    if let Err(e) = std::fs::create_dir_all(&opts.out) {
        eprintln!("nativ64-replay: cannot create {}: {e}", opts.out.display());
        return 1;
    }
    // the debugging aids read their environment once, at their first use: set before any
    if opts.passes.is_some() {
        std::env::set_var("NATIV64_PASS_MAP", opts.out.join("passes"));
    }
    let (reader, objects, plan) = match prepare(&opts.dir) {
        Ok(x) => x,
        Err(ReplayError::Collision(c)) => {
            let run = current_run();
            return match after_collision(run) {
                AfterCollision::Again(n) => {
                    eprintln!("nativ64-replay: {c} (run {run}): trying again");
                    let e = reexec(n);
                    eprintln!("nativ64-replay: cannot run again: {e}");
                    1
                }
                AfterCollision::GiveUp => {
                    eprintln!("nativ64-replay: {c} in all {MAX_TRIES} runs: giving up");
                    1
                }
            };
        }
        Err(e) => {
            eprintln!("nativ64-replay: {e}");
            return 1;
        }
    };
    if opts.draws {
        // the frame the capture window brings to the backend: the one after its header's
        let frame = reader.header().frame + 1;
        std::env::set_var("NATIV64_DUMP_DRAWS", frame.to_string());
        std::env::set_var("NATIV64_DUMP_TARGETS", opts.out.join("draws"));
    }
    eprintln!(
        "nativ64-replay: {} ranges reserved, {} committed (run {})",
        plan.reserve.len(),
        plan.commit.len(),
        current_run()
    );
    match replay(&opts, &reader, &objects) {
        Ok(r) => {
            println!(
                "replay: {} events, {} drawn, planes: {}",
                r.events,
                r.drawn,
                planes_text(&r)
            );
            if r.matched + r.differed > 0 {
                println!(
                    "live hashes: {} matched, {} differed",
                    r.matched, r.differed
                );
            }
            if opts.repeat > 1 {
                println!(
                    "repeat: {} runs, {}",
                    opts.repeat,
                    if r.repeatable() {
                        "every hash identical"
                    } else {
                        "hashes DIFFER between runs"
                    }
                );
            }
            0
        }
        Err(e) => {
            eprintln!("nativ64-replay: {e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::objects::ResourceCapture;
    use crate::d3d12::resource::ResourceDesc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    /// The tests take ranges of the process-wide memory table: one at a time.
    static TABLE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn arguments_are_parsed() {
        let o = parse_args(&args("cap --passes 3,12 --draws --repeat 4 --out o")).unwrap();
        assert_eq!(o.dir, PathBuf::from("cap"));
        assert_eq!(o.out, PathBuf::from("o"));
        assert_eq!(o.passes.as_deref(), Some("3,12"));
        assert!(o.draws);
        assert_eq!(o.repeat, 4);
        let o = parse_args(&args("cap")).unwrap();
        assert_eq!((o.out, o.repeat, o.draws), ("cap/replay".into(), 1, false));
        assert!(parse_args(&args("")).is_err());
        assert!(parse_args(&args("cap --repeat 0")).is_err());
        assert!(parse_args(&args("cap --passes x")).is_err());
        assert_eq!(
            parse_args(&args("cap --passes 5951-6170,6714"))
                .unwrap()
                .passes
                .as_deref(),
            Some("5951-6170,6714")
        );
        assert!(parse_args(&args("cap --passes 6170-5951")).is_err());
        assert!(parse_args(&args("cap --passes all")).is_ok());
        assert!(parse_args(&args("cap --nope")).is_err());
        assert!(parse_args(&args("a b")).is_err());
        assert!(parse_args(&args("cap --out")).is_err());
    }

    #[test]
    fn the_plan_merges_granules_heaps_and_blocks() {
        let g = GRANULE;
        let base = 0x10_0000_0000usize;
        let plan = plan_ranges(
            [
                (base as u64, 0xffff),
                ((base + g) as u64, 0x0003),
                ((base + 5 * g) as u64, 0),
            ],
            &[((base + 8 * g + 100) as u64, 50)],
            &[(base + 2 * g + 8, 200), (base + 2 * g + 300, 8)],
        );
        // granules 0 and 1 touch, 2 is a block's, 5 has nothing committed but is taken,
        // 8 holds the heap
        assert_eq!(
            plan.reserve,
            vec![(base, 3 * g), (base + 5 * g, g), (base + 8 * g, g)]
        );
        assert_eq!(
            plan.commit,
            vec![
                (base, g + 2 * PAGE),
                (base + 2 * g, PAGE),
                (base + 8 * g, PAGE)
            ]
        );
    }

    #[test]
    fn a_buffer_with_pages_the_capture_lacks_is_taken_whole() {
        let g = GRANULE as u64;
        let base = 0x10_0000_0000u64;
        let resource = |address, dimension, width| ResourceCapture {
            obj: 0,
            address,
            desc: ResourceDesc {
                dimension,
                width,
                ..Default::default()
            },
            layout: 0,
        };
        let placed = |address: u64, width: u32| {
            let (mut rd, mut vd) = ([0u32; 14], [0u32; 16]);
            (rd[0], rd[4]) = (1, width);
            (vd[10], vd[11]) = (address as u32, (address >> 32) as u32);
            (1, descriptor::View::Placed(false, rd, vd))
        };
        let objects = Objects {
            resources: vec![
                // holds the granules at 0 and 3: taken
                resource(base + 0x100, 1, 4 * g),
                // no captured granule, and a texture: left alone
                resource(base + 16 * g, 1, g),
                resource(base, 3, 64 * g),
            ],
            views: vec![
                placed(base + 8 * g, 2 * g as u32),
                placed(base + 32 * g, 16),
            ],
            ..Default::default()
        };
        let held = [base, base + 3 * g, base + 9 * g];
        let spans = buffer_spans(&objects, held);
        assert_eq!(
            spans,
            vec![
                (base as usize + 0x100, 4 * GRANULE),
                ((base + 8 * g) as usize, 2 * GRANULE)
            ]
        );
        let plan = plan_ranges([(base, 0xffff), (base + 3 * g, 0xffff)], &[], &spans[..1]);
        assert_eq!(plan.commit, vec![(base as usize, 4 * GRANULE + PAGE)]);
        assert_eq!(plan.reserve, vec![(base as usize, 5 * GRANULE)]);
    }

    #[test]
    fn buffers_taken_whole_are_capped_in_total() {
        let g = GRANULE as u64;
        let base = 0x4000_0000_0000u64;
        let one = BUFFER_SPAN_CAP;
        let resource = |address: u64, width: u64| ResourceCapture {
            obj: 0,
            address,
            desc: ResourceDesc {
                dimension: 1,
                width,
                ..Default::default()
            },
            layout: 0,
        };
        let n = BUFFER_TOTAL_CAP / one + 2;
        // descriptions only: nothing is mapped
        let objects = Objects {
            resources: (0..n).map(|i| resource(base + i * one, one)).collect(),
            ..Default::default()
        };
        let held: Vec<u64> = (0..n).map(|i| base + i * one).collect();
        let spans = buffer_spans(&objects, held);
        assert_eq!(spans.len() as u64, BUFFER_TOTAL_CAP / one);
        assert!(buffer_spans(
            &Objects {
                resources: vec![resource(base, one + g)],
                ..Default::default()
            },
            [base]
        )
        .is_empty());
    }

    #[test]
    fn gigabytes_of_buffers_are_taken_without_becoming_resident() {
        let _t = TABLE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let one = BUFFER_SPAN_CAP as usize;
        // 2 GiB, past what an eager commit or the former 1 GiB cap allowed
        let n = 8;
        let base = free_range(n * one);
        let objects = Objects {
            resources: (0..n)
                .map(|i| ResourceCapture {
                    obj: 0,
                    address: (base + i * one) as u64,
                    desc: ResourceDesc {
                        dimension: BUFFER,
                        width: one as u64,
                        ..Default::default()
                    },
                    layout: 0,
                })
                .collect(),
            ..Default::default()
        };
        // one captured granule in each buffer
        let held: Vec<u64> = (0..n).map(|i| (base + i * one) as u64).collect();
        let spans = buffer_spans(&objects, held.iter().copied());
        assert_eq!(spans.len(), n);
        let plan = plan_ranges(held.iter().map(|&a| (a, 0xffff)), &[], &spans);
        assert_eq!(plan.commit, vec![(base, n * one)]);
        reserve(&plan).unwrap();
        for &a in &held {
            write_granule(&Granule {
                addr: a,
                committed: 0xffff,
                data: vec![1; GRANULE],
            });
        }
        let mut pages = vec![0u8; n * one / PAGE];
        // SAFETY: one byte per page of a mapped, page-aligned range.
        let r = unsafe { libc::mincore(base as *mut _, n * one, pages.as_mut_ptr()) };
        assert_eq!(r, 0);
        let resident = pages.iter().filter(|&&p| p & 1 != 0).count() * PAGE;
        // the written granules, rounded up to huge pages at most
        assert!(resident <= n * (2 << 20), "{resident} bytes resident");
        // a page nothing wrote reads zero
        // SAFETY: committed by `reserve`.
        assert_eq!(unsafe { *((base + one / 2) as *const u8) }, 0);
        // the other tests look for free ranges in the same process
        for &(start, _) in &plan.reserve {
            table::release(start).unwrap();
        }
    }

    /// An address range nothing holds, `len` bytes at a 64 KiB boundary: one per call, far
    /// below where the kernel places mappings (which a range it just released would go back to,
    /// for the stack of the next test thread), and in the application memory of the sanitizers.
    fn free_range(len: usize) -> usize {
        static NEXT: AtomicUsize = AtomicUsize::new(0x7d00_0000_0000);
        NEXT.fetch_add((len + GRANULE).next_multiple_of(1 << 32), Ordering::Relaxed)
    }

    #[test]
    fn a_range_somebody_holds_is_a_collision() {
        let _t = TABLE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let g = GRANULE;
        let a = free_range(8 * g);
        // somebody holds the third granule
        // SAFETY: a fixed anonymous mapping inside the free range found above.
        let held = unsafe {
            libc::mmap(
                (a + 2 * g) as *mut _,
                g,
                libc::PROT_READ,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        assert_eq!(held as usize, a + 2 * g);
        let plan = plan_ranges([(a as u64, 0xffff), ((a + g) as u64, 1)], &[], &[]);
        assert_eq!(reserve(&plan), Ok(()));
        // the held granule is not replaced: its range is the collision
        let plan = plan_ranges([((a + 2 * g) as u64, 0xffff)], &[], &[]);
        assert_eq!(
            reserve(&plan),
            Err(Collision {
                start: a + 2 * g,
                len: g
            })
        );
        // and what was taken is ours to write
        let p = (a + 4) as *mut u32;
        // SAFETY: the first page of the first granule was committed read-write.
        unsafe {
            p.write(7);
            assert_eq!(p.read(), 7);
        }
        // SAFETY: the mapping made above.
        unsafe { libc::munmap(held, g) };
    }

    #[test]
    fn a_collision_runs_again_up_to_the_limit() {
        assert_eq!(after_collision(1), AfterCollision::Again(2));
        assert_eq!(
            after_collision(MAX_TRIES - 1),
            AfterCollision::Again(MAX_TRIES)
        );
        assert_eq!(after_collision(MAX_TRIES), AfterCollision::GiveUp);
    }

    #[test]
    fn blocks_are_put_back_over_written_granules() {
        let _t = TABLE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let g = GRANULE;
        let a = free_range(2 * g);
        let plan = plan_ranges([(a as u64, 0xffff)], &[], &[]);
        reserve(&plan).unwrap();
        let block = a + 64;
        // SAFETY: committed read-write by `reserve`.
        unsafe { std::slice::from_raw_parts_mut(block as *mut u8, 16).fill(0xab) };
        let stamps = Stamps::take(&[(block, 16)]);
        write_granule(&Granule {
            addr: a as u64,
            committed: 0xffff,
            data: vec![1; g],
        });
        // SAFETY: as above.
        let now = unsafe { std::slice::from_raw_parts(block as *const u8, 18) };
        assert!(now[..16].iter().all(|&b| b == 1));
        assert_eq!(stamps.restamp(a, a + g), 1);
        // SAFETY: as above.
        let now = unsafe { std::slice::from_raw_parts(block as *const u8, 18) };
        assert!(now[..16].iter().all(|&b| b == 0xab));
        assert_eq!(now[16], 1);
        // a granule elsewhere leaves it alone
        assert_eq!(stamps.restamp(a + g, a + 2 * g), 0);
    }

    #[test]
    fn a_later_copy_of_a_granule_leaves_what_the_gpu_wrote() {
        let _t = TABLE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let g = GRANULE;
        // past the ranges the other tests keep reserved
        let a = free_range(16 * g) + 8 * g;
        reserve(&plan_ranges([(a as u64, 0xffff)], &[], &[])).unwrap();
        let mut first = vec![0u8; g];
        first[10] = 7;
        let mut seen = Seen::default();
        let gr = |data: Vec<u8>| Granule {
            addr: a as u64,
            committed: 0xffff,
            data,
        };
        assert_eq!(seen.write(&gr(first.clone())), g);
        // the replayed GPU writes a byte the live run never had
        // SAFETY: committed read-write by `reserve`.
        unsafe { *((a + 100) as *mut u8) = 9 };
        // the game changed byte 20 only
        let mut second = first.clone();
        second[20] = 5;
        assert_eq!(seen.write(&gr(second)), 1);
        // SAFETY: as above.
        let now = unsafe { std::slice::from_raw_parts(a as *const u8, 128) };
        assert_eq!((now[10], now[20], now[100]), (7, 5, 9));
        // a copy equal to the previous one writes nothing
        let mut third = first.clone();
        third[20] = 5;
        assert_eq!(seen.write(&gr(third)), 0);
    }

    #[test]
    fn live_hashes_are_read() {
        let t = "frame 5\nplane 0 res 0x7f00 rect None R8G8B8A8Unorm 16x8 hash 00000000000000ff\n\
                 plane 1 res 0x7f10 rect None: no colour image\ndrawn=0 skips=pipe:0\n";
        assert_eq!(parse_live(t), vec![(0, 0xff)]);
    }
}
