//! The persistent cache of shader translations: what `io::translate_stage_on` and
//! `io::translate_pair_on` returned for a set of inputs, refusals included, kept on disk so that a
//! later run of the same title does not translate the same console shaders again (the driver's
//! own compile is cached by `pipecache`).
//!
//! The key is a 128-bit hash of everything the translation reads: the translator's version (a
//! hash of the crate's translation sources, stamped by `build.rs`, plus the cache format), the
//! entry point, the blobs of every stage (their records carry the user-data and root layout, the
//! registers and the code), the render target formats, the subgroup size, the host's features
//! and the dual-source flag. An input missing from the key would be a wrong rendering from a
//! hit: when unsure, it goes in.
//!
//! One file per entry in `translations/` beside `pipelines.bin`, written beside itself and
//! renamed over, by a thread of its own (never the render thread). Nothing is indexed in memory:
//! a lookup opens the file named by the key. The directory is trimmed to `MAX_BYTES` when it is
//! opened: past 3/4 of it, the oldest files go (a hit refreshes the file's time) down to 1/2, so
//! that a run always has room to write; nothing is written once the run has filled it. A file that does not parse, is truncated or fails its checksum is a miss.
//! `NATIV64_TRANSLATE_CACHE=0` turns the cache off.

use super::log_once;
use crate::shader::io;
use crate::shader::resource::{PointerForm, RootPointer, SamplerDesc, Translated};
use crate::shader::spirv::Host;
use crate::shader::ParsedShader;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, sync_channel, RecvTimeoutError, Sender, SyncSender};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// The most the directory holds (disk only: nothing is held in memory). One run of a title into
/// its 3D scene writes up to ~1.8 GiB (~750 KiB an entry); a cap whose trim floor (half of it)
/// is below that deletes entries the next run needs, and it translates them again, for minutes.
/// The floor holds two such sets, so runs of another translator version do not evict them.
const MAX_BYTES: u64 = 8 << 30;
/// The bytes of entries waiting for the writer; a full queue drops the entry (translated again
/// next run).
const QUEUE_BYTES: u64 = 32 << 20;
/// How often the writer reports its counters.
const REPORT: Duration = Duration::from_secs(30);
const MAGIC: &[u8; 4] = b"N64T";
/// Bumped when the file layout changes.
const FORMAT: u32 = 4;
const TRANSLATOR: &str = env!("NATIV64_TRANSLATOR_HASH");

type Key = [u8; 16];

/// What a translation returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Entry {
    Stages(Vec<Translated>),
    Refused(String),
}

#[derive(Default)]
struct Stats {
    hits: AtomicU64,
    refused_hits: AtomicU64,
    misses: AtomicU64,
    translate_ns: AtomicU64,
    read_ns: AtomicU64,
    written: AtomicU64,
    written_bytes: AtomicU64,
    dropped: AtomicU64,
    /// Bytes queued for the writer, not yet handled.
    queued: AtomicU64,
}

enum Job {
    Put(Key, Vec<u8>),
    Flush(SyncSender<()>),
}

struct Cache {
    dir: PathBuf,
    tx: Sender<Job>,
    stats: Arc<Stats>,
}

static CACHE: OnceLock<Cache> = OnceLock::new();

/// The directory of a run's translations, beside its `pipelines.bin`.
pub(super) fn dir_for(pipelines_bin: &Path) -> Option<PathBuf> {
    Some(pipelines_bin.parent()?.join("translations"))
}

/// Starts the cache of this process in `dir` (once; later calls do nothing).
pub(super) fn open(dir: PathBuf) {
    if std::env::var_os("NATIV64_TRANSLATE_CACHE").is_some_and(|v| v == "0") {
        log_once("translation cache off (NATIV64_TRANSLATE_CACHE=0)".into());
        return;
    }
    let _ = CACHE.get_or_init(|| start(dir, MAX_BYTES));
}

fn start(dir: PathBuf, cap: u64) -> Cache {
    let _ = std::fs::create_dir_all(&dir);
    let used = trim(&dir, cap / 4 * 3, cap / 2);
    let stats = Arc::new(Stats::default());
    let (tx, rx) = channel::<Job>();
    let (d, s) = (dir.clone(), stats.clone());
    let spawned = std::thread::Builder::new()
        .name("translation-cache".into())
        .spawn(move || {
            let mut used = used;
            let mut last = Instant::now();
            loop {
                match rx.recv_timeout(REPORT) {
                    Ok(Job::Put(key, bytes)) => {
                        s.queued.fetch_sub(bytes.len() as u64, Ordering::Relaxed);
                        if used + bytes.len() as u64 <= cap && write_entry(&d, &key, &bytes) {
                            used += bytes.len() as u64;
                            s.written.fetch_add(1, Ordering::Relaxed);
                            s.written_bytes
                                .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                        }
                    }
                    Ok(Job::Flush(ack)) => {
                        report(&s);
                        let _ = ack.send(());
                    }
                    Err(RecvTimeoutError::Timeout) => (),
                    Err(RecvTimeoutError::Disconnected) => return,
                }
                if last.elapsed() >= REPORT {
                    last = Instant::now();
                    report(&s);
                }
            }
        });
    if let Err(e) = spawned {
        log_once(format!("translation cache: no writer thread: {e}"));
    }
    Cache { dir, tx, stats }
}

fn report(s: &Stats) {
    let ms = |a: &AtomicU64| a.load(Ordering::Relaxed) / 1_000_000;
    eprintln!(
        "nativ64-gpu: translation cache: {} hits ({} refusals), {} misses, translating {} ms, reading {} ms, {} entries ({} KiB) written, {} dropped",
        s.hits.load(Ordering::Relaxed),
        s.refused_hits.load(Ordering::Relaxed),
        s.misses.load(Ordering::Relaxed),
        ms(&s.translate_ns),
        ms(&s.read_ns),
        s.written.load(Ordering::Relaxed),
        s.written_bytes.load(Ordering::Relaxed) >> 10,
        s.dropped.load(Ordering::Relaxed),
    );
}

/// The process is leaving: waits (a few seconds at most) for the queued entries to be written
/// and prints the counters.
pub(super) fn flush() {
    let Some(c) = CACHE.get() else { return };
    let (ack, done) = sync_channel(1);
    if c.tx.send(Job::Flush(ack)).is_ok() {
        let _ = done.recv_timeout(Duration::from_secs(5));
    }
}

fn path_of(dir: &Path, key: &Key) -> PathBuf {
    let mut name = String::with_capacity(34);
    for b in key {
        name.push_str(&format!("{b:02x}"));
    }
    name.push_str(".t");
    dir.join(name)
}

/// Queues an entry for the writer; false (and counted) when the queue already holds
/// `QUEUE_BYTES`.
fn enqueue(c: &Cache, key: Key, bytes: Vec<u8>) -> bool {
    let n = bytes.len() as u64;
    if c.stats.queued.fetch_add(n, Ordering::Relaxed) + n > QUEUE_BYTES
        || c.tx.send(Job::Put(key, bytes)).is_err()
    {
        c.stats.queued.fetch_sub(n, Ordering::Relaxed);
        c.stats.dropped.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    true
}

/// Deletes stray temporaries, and when `dir` holds more than `high` bytes the oldest entries
/// until it holds at most `low`; returns what remains.
fn trim(dir: &Path, high: u64, low: u64) -> u64 {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut files = Vec::new();
    for e in rd.flatten() {
        let (Ok(md), name) = (e.metadata(), e.file_name().to_string_lossy().into_owned()) else {
            continue;
        };
        if name.ends_with(".tmp") {
            let _ = std::fs::remove_file(e.path());
        } else if name.ends_with(".t") && md.is_file() {
            files.push((
                md.modified().unwrap_or(std::time::UNIX_EPOCH),
                md.len(),
                e.path(),
            ));
        }
    }
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    if total > high {
        files.sort();
        for (_, len, p) in files {
            if total <= low {
                break;
            }
            if std::fs::remove_file(p).is_ok() {
                total -= len;
            }
        }
    }
    total
}

fn write_entry(dir: &Path, key: &Key, bytes: &[u8]) -> bool {
    let file = path_of(dir, key);
    let tmp = file.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::write(&tmp, bytes)
        .and_then(|()| std::fs::rename(&tmp, &file))
        .map_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
        .is_ok()
}

// ---- key ----

/// Collects the inputs of a translation and hashes them.
struct KeyBuilder(Vec<u8>);

impl KeyBuilder {
    fn new(entry: &str) -> Self {
        let mut k = Self(Vec::new());
        k.bytes(TRANSLATOR.as_bytes());
        k.bytes(entry.as_bytes());
        k.0.extend(FORMAT.to_le_bytes());
        k.num(u64::from(crate::shader::spirv::emit::title_rt()));
        k
    }
    fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.0.extend((b.len() as u64).to_le_bytes());
        self.0.extend(b);
        self
    }
    fn num(&mut self, n: u64) -> &mut Self {
        self.0.extend(n.to_le_bytes());
        self
    }
    /// Subgroup size, host features and render target formats: the options of every entry.
    fn options(&mut self, targets: &[u32], subgroup: u32, host: Host) -> &mut Self {
        self.num(u64::from(subgroup));
        self.bytes(format!("{host:?}").as_bytes());
        self.num(targets.len() as u64);
        for t in targets {
            self.num(u64::from(*t));
        }
        self
    }
    fn finish(&self) -> Key {
        let (mut a, mut b) = (0xcbf2_9ce4_8422_2325u64, 0x8422_2325_cbf2_9ce4u64);
        for &x in &self.0 {
            a = (a ^ u64::from(x)).wrapping_mul(0x0000_0100_0000_01b3);
            b = (b.rotate_left(5) ^ u64::from(x)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        let mut k = [0; 16];
        k[..8].copy_from_slice(&a.to_le_bytes());
        k[8..].copy_from_slice(&b.to_le_bytes());
        k
    }
}

pub(super) fn stage_key(blob: &[u8], subgroup: u32, host: Host) -> Key {
    let mut k = KeyBuilder::new("stage");
    k.options(&[], subgroup, host).bytes(blob);
    k.finish()
}

pub(super) fn pair_key(
    vs: &[u8],
    ps: &[u8],
    targets: &[u32],
    vs_size: u32,
    subgroup: u32,
    host: Host,
    dual_source: bool,
) -> Key {
    let mut k = KeyBuilder::new("pair");
    k.options(targets, subgroup, host)
        .num(u64::from(vs_size))
        .num(u64::from(dual_source))
        .bytes(vs)
        .bytes(ps);
    k.finish()
}

// ---- file format ----

fn checksum(bytes: &[u8]) -> u64 {
    crate::shader::fnv1a64(bytes)
}

fn put_translated(out: &mut Vec<u8>, t: &Translated) {
    // exhaustive: a new field must be stored (or this stops compiling)
    let Translated {
        words,
        samplers,
        images,
        storage_images,
        memory_addresses,
        pointers,
        full_subgroups,
        // a figure of the translation, only the corpus measure reads it
        clamped: _,
    } = t;
    out.extend((words.len() as u32).to_le_bytes());
    for w in words {
        out.extend(w.to_le_bytes());
    }
    out.extend((samplers.len() as u32).to_le_bytes());
    for s in samplers {
        let SamplerDesc {
            address,
            mag_filter,
            min_filter,
            mip_filter,
            aniso_log2,
            compare,
            reduction,
            lod_bias,
            min_lod,
            max_lod,
            border,
            depth,
        } = *s;
        out.extend(address);
        out.extend([
            mag_filter,
            min_filter,
            mip_filter,
            aniso_log2,
            compare,
            reduction,
            border,
            u8::from(depth),
        ]);
        out.extend(lod_bias.to_le_bytes());
        out.extend(min_lod.to_le_bytes());
        out.extend(max_lod.to_le_bytes());
    }
    out.extend([
        u8::from(*images),
        u8::from(*storage_images),
        u8::from(*memory_addresses),
        *full_subgroups as u8,
    ]);
    out.extend((pointers.len() as u32).to_le_bytes());
    for p in pointers {
        let RootPointer { dword, form, len } = *p;
        let (kind, low) = match form {
            PointerForm::Pair => (0, 0),
            PointerForm::Page(low) => (1, low),
        };
        out.extend([dword, kind, low]);
        out.extend(len.to_le_bytes());
    }
}

pub(super) fn encode(key: &Key, entry: &Entry) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend(MAGIC);
    out.extend(FORMAT.to_le_bytes());
    out.extend(key);
    match entry {
        Entry::Refused(why) => {
            out.push(1);
            out.extend((why.len() as u32).to_le_bytes());
            out.extend(why.as_bytes());
        }
        Entry::Stages(list) => {
            out.push(0);
            out.push(list.len() as u8);
            for t in list {
                put_translated(&mut out, t);
            }
        }
    }
    let sum = checksum(&out);
    out.extend(sum.to_le_bytes());
    out
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n)?;
        self.0 = b;
        Some(a)
    }
    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }
    fn u16(&mut self) -> Option<u16> {
        self.take(2).map(|b| u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Option<u32> {
        self.take(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn flag(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
}

fn get_translated(r: &mut Reader) -> Option<Translated> {
    let n = r.u32()? as usize;
    let raw = r.take(n.checked_mul(4)?)?;
    let words = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let count = r.u32()? as usize;
    let mut samplers = Vec::new();
    for _ in 0..count {
        let a = r.take(3)?;
        let address = [a[0], a[1], a[2]];
        let (mag_filter, min_filter, mip_filter) = (r.u8()?, r.u8()?, r.u8()?);
        let (aniso_log2, compare, reduction, border) = (r.u8()?, r.u8()?, r.u8()?, r.u8()?);
        let depth = r.flag()?;
        let lod_bias = r.u16()? as i16;
        let (min_lod, max_lod) = (r.u16()?, r.u16()?);
        samplers.push(SamplerDesc {
            address,
            mag_filter,
            min_filter,
            mip_filter,
            aniso_log2,
            compare,
            reduction,
            lod_bias,
            min_lod,
            max_lod,
            border,
            depth,
        });
    }
    let (images, storage_images, memory_addresses) = (r.flag()?, r.flag()?, r.flag()?);
    let full_subgroups = u32::from(r.u8()?);
    let mut pointers = Vec::new();
    for _ in 0..r.u32()? {
        let (dword, kind, low) = (r.u8()?, r.u8()?, r.u8()?);
        let form = match kind {
            0 => PointerForm::Pair,
            1 => PointerForm::Page(low),
            _ => return None,
        };
        let len = r.u32()?;
        pointers.push(RootPointer { dword, form, len });
    }
    Some(Translated {
        words,
        samplers,
        images,
        storage_images,
        memory_addresses,
        pointers,
        full_subgroups,
        clamped: 0,
    })
}

/// The entry a file holds for `key`, `None` when it is not a whole, valid file of this key.
pub(super) fn decode(key: &Key, bytes: &[u8]) -> Option<Entry> {
    let (body, sum) = bytes.split_at_checked(bytes.len().checked_sub(8)?)?;
    if u64::from_le_bytes(sum.try_into().ok()?) != checksum(body) {
        return None;
    }
    let mut r = Reader(body);
    if r.take(4)? != MAGIC || r.u32()? != FORMAT || r.take(16)? != key {
        return None;
    }
    let entry = match r.u8()? {
        1 => {
            let n = r.u32()? as usize;
            Entry::Refused(String::from_utf8(r.take(n)?.to_vec()).ok()?)
        }
        0 => {
            let n = r.u8()?;
            Entry::Stages(
                (0..n)
                    .map(|_| get_translated(&mut r))
                    .collect::<Option<_>>()?,
            )
        }
        _ => return None,
    };
    r.0.is_empty().then_some(entry)
}

fn lookup(c: &Cache, key: &Key) -> Option<Entry> {
    let t = Instant::now();
    let file = path_of(&c.dir, key);
    let bytes = std::fs::read(&file).ok()?;
    let entry = decode(key, &bytes);
    c.stats
        .read_ns
        .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    if entry.is_some() {
        // refresh the file's age so that `trim` drops what is not used
        if let Ok(f) = std::fs::File::options().write(true).open(&file) {
            let _ = f.set_modified(std::time::SystemTime::now());
        }
    } else {
        // not a valid entry (corrupt, truncated, other format): the translation will replace it
        let _ = std::fs::remove_file(&file);
    }
    entry
}

/// `translate` unless the cache holds the answer for `key`; what it returns is stored.
fn through(key: Key, translate: impl FnOnce() -> Entry) -> Entry {
    let Some(c) = CACHE.get() else {
        return translate();
    };
    if let Some(e) = lookup(c, &key) {
        c.stats.hits.fetch_add(1, Ordering::Relaxed);
        if matches!(e, Entry::Refused(_)) {
            c.stats.refused_hits.fetch_add(1, Ordering::Relaxed);
        }
        return e;
    }
    let t = Instant::now();
    let e = translate();
    c.stats.misses.fetch_add(1, Ordering::Relaxed);
    c.stats
        .translate_ns
        .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    enqueue(c, key, encode(&key, &e));
    e
}

// ---- the translations ----

/// `io::translate_stage_on` of `parsed` (the parse of `blob`), without a link or targets.
pub(super) fn translate_stage(
    blob: &[u8],
    parsed: &ParsedShader,
    subgroup: u32,
    host: Host,
) -> Result<Translated, String> {
    let key = stage_key(blob, subgroup, host);
    match through(key, || {
        match io::translate_stage_on(parsed, &[], None, subgroup, host) {
            Ok(t) => Entry::Stages(vec![t]),
            Err(e) => Entry::Refused(e.to_string()),
        }
    }) {
        Entry::Stages(mut v) if v.len() == 1 => Ok(v.remove(0)),
        Entry::Refused(why) => Err(why),
        // the key said one stage: anything else is a file of another shape, translate afresh
        Entry::Stages(_) => {
            io::translate_stage_on(parsed, &[], None, subgroup, host).map_err(|e| e.to_string())
        }
    }
}

/// `io::translate_pair_on` of `vs` and `ps` (the parses of the blobs `vs_blob` and `ps_blob`).
#[allow(clippy::too_many_arguments)]
pub(super) fn translate_pair(
    vs_blob: &[u8],
    ps_blob: &[u8],
    vs: &ParsedShader,
    ps: &ParsedShader,
    targets: &[u32],
    vs_size: u32,
    subgroup: u32,
    host: Host,
    dual_source: bool,
) -> Result<(Translated, Translated), String> {
    let key = pair_key(
        vs_blob,
        ps_blob,
        targets,
        vs_size,
        subgroup,
        host,
        dual_source,
    );
    let fresh = || {
        io::translate_pair_sized_on(vs, ps, targets, vs_size, subgroup, host, dual_source)
            .map_err(|e| e.to_string())
    };
    match through(key, || match fresh() {
        Ok((a, b)) => Entry::Stages(vec![a, b]),
        Err(why) => Entry::Refused(why),
    }) {
        Entry::Stages(mut v) if v.len() == 2 => {
            let b = v.pop().unwrap();
            Ok((v.pop().unwrap(), b))
        }
        Entry::Refused(why) => Err(why),
        Entry::Stages(_) => fresh(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tr(seed: u32) -> Translated {
        Translated {
            clamped: 0,
            words: vec![0x0723_0203, seed, 3, 4],
            samplers: vec![SamplerDesc {
                address: [1, 2, 3],
                mag_filter: 1,
                min_filter: 2,
                mip_filter: 1,
                aniso_log2: 3,
                compare: 4,
                reduction: 1,
                lod_bias: -5,
                min_lod: 7,
                max_lod: 4000,
                border: 2,
                depth: true,
            }],
            images: true,
            storage_images: false,
            memory_addresses: true,
            pointers: vec![
                RootPointer {
                    dword: 30,
                    form: PointerForm::Pair,
                    len: 16,
                },
                RootPointer {
                    dword: 17,
                    form: PointerForm::Page(12),
                    len: 4,
                },
            ],
            full_subgroups: 32,
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("nativ64-tcache-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn an_entry_round_trips() {
        let key = stage_key(b"blob", 64, Host::default());
        for e in [
            Entry::Stages(vec![tr(1), tr(2)]),
            Entry::Stages(vec![tr(9)]),
            Entry::Refused("a stage that does something".into()),
        ] {
            assert_eq!(decode(&key, &encode(&key, &e)), Some(e));
        }
    }

    #[test]
    fn a_refusal_is_cached_as_a_refusal() {
        let key = stage_key(b"refused", 32, Host::default());
        let bytes = encode(&key, &Entry::Refused("no".into()));
        assert_eq!(decode(&key, &bytes), Some(Entry::Refused("no".into())));
    }

    #[test]
    fn any_input_change_is_a_miss() {
        let h = Host::default();
        let base = stage_key(b"blob", 64, h);
        assert_ne!(base, stage_key(b"blob2", 64, h));
        assert_ne!(base, stage_key(b"blob", 32, h));
        let mut other = h;
        other.sample_rate_shading = !h.sample_rate_shading;
        assert_ne!(base, stage_key(b"blob", 64, other));
        let pair = pair_key(b"vs", b"ps", &[28], 64, 64, h, false);
        assert_ne!(pair, pair_key(b"vs", b"ps", &[28], 64, 64, h, true));
        assert_ne!(pair, pair_key(b"vs", b"ps", &[29], 64, 64, h, false));
        assert_ne!(pair, pair_key(b"vs", b"ps", &[], 64, 64, h, false));
        assert_ne!(pair, pair_key(b"vs", b"pt", &[28], 64, 64, h, false));
        assert_ne!(pair, pair_key(b"vs", b"ps", &[28], 32, 32, h, false));
        // a mesh stage on 32 with the pixel stage on 64 is another translation than 64/64 or 32/32
        let mixed = pair_key(b"vs", b"ps", &[28], 32, 64, h, false);
        assert_ne!(pair, mixed);
        assert_ne!(mixed, pair_key(b"vs", b"ps", &[28], 64, 32, h, false));
        assert_ne!(mixed, pair_key(b"vs", b"ps", &[28], 32, 32, h, false));
        assert_ne!(pair, pair_key(b"vsp", b"s", &[28], 64, 64, h, false));
        assert_ne!(pair, pair_key(b"ps", b"vs", &[28], 64, 64, h, false));
        assert_ne!(base, pair_key(b"blob", b"", &[], 64, 64, h, false));
        // the same inputs hash the same
        assert_eq!(pair, pair_key(b"vs", b"ps", &[28], 64, 64, h, false));
    }

    #[test]
    fn an_entry_of_another_key_is_ignored() {
        let (a, b) = (
            stage_key(b"a", 64, Host::default()),
            stage_key(b"b", 64, Host::default()),
        );
        assert_eq!(decode(&b, &encode(&a, &Entry::Stages(vec![tr(1)]))), None);
    }

    #[test]
    fn corrupt_or_truncated_files_are_ignored() {
        let key = stage_key(b"blob", 64, Host::default());
        let good = encode(&key, &Entry::Stages(vec![tr(1)]));
        for n in 0..good.len() {
            assert_eq!(decode(&key, &good[..n]), None, "cut at {n}");
        }
        for at in [0, 5, 20, 25, good.len() / 2, good.len() - 1] {
            let mut bad = good.clone();
            bad[at] ^= 0x40;
            assert_eq!(decode(&key, &bad), None, "flip at {at}");
        }
        assert_eq!(decode(&key, b""), None);
    }

    #[test]
    fn the_files_hit_after_a_write_and_a_bad_one_is_removed() {
        let dir = scratch("files");
        let c = start(dir.clone(), 1 << 20);
        let key = stage_key(b"blob", 64, Host::default());
        assert_eq!(lookup(&c, &key), None);
        let e = Entry::Stages(vec![tr(1)]);
        assert!(enqueue(&c, key, encode(&key, &e)));
        let (ack, done) = sync_channel(1);
        c.tx.send(Job::Flush(ack)).unwrap();
        done.recv().unwrap();
        assert_eq!(lookup(&c, &key), Some(e));
        std::fs::write(path_of(&dir, &key), b"N64T garbage").unwrap();
        assert_eq!(lookup(&c, &key), None);
        assert!(!path_of(&dir, &key).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_directory_is_kept_under_its_cap() {
        let dir = scratch("cap");
        let mut keys = Vec::new();
        for i in 0..6u8 {
            let key = stage_key(&[i], 64, Host::default());
            let bytes = encode(&key, &Entry::Stages(vec![tr(u32::from(i))]));
            assert!(write_entry(&dir, &key, &bytes));
            let f = std::fs::File::options()
                .write(true)
                .open(path_of(&dir, &key))
                .unwrap();
            f.set_modified(std::time::UNIX_EPOCH + Duration::from_secs(1000 + u64::from(i)))
                .unwrap();
            keys.push((key, bytes.len() as u64));
        }
        std::fs::write(dir.join("x.123.tmp"), b"stale").unwrap();
        let one = keys[0].1;
        let left = trim(&dir, one * 3 + 1, one * 3 + 1);
        assert_eq!(left, one * 3);
        assert!(!dir.join("x.123.tmp").exists());
        // the three newest stay
        for (i, (k, _)) in keys.iter().enumerate() {
            assert_eq!(path_of(&dir, k).exists(), i >= 3, "entry {i}");
        }
        // under 3/4 of the cap nothing goes
        assert_eq!(trim(&dir, one * 3, one), one * 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_title_runs_translations_survive_the_next_open() {
        let dir = scratch("title-set");
        // 1.75 GiB in sparse files: what one run of a title wrote, no disk used
        let (entries, len) = (56u8, 32u64 << 20);
        for i in 0..entries {
            let key = stage_key(&[i], 64, Host::default());
            std::fs::File::create(path_of(&dir, &key))
                .unwrap()
                .set_len(len)
                .unwrap();
        }
        let _c = start(dir.clone(), MAX_BYTES);
        let left = std::fs::read_dir(&dir).unwrap().count();
        assert_eq!(left, usize::from(entries));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn flush_writer(c: &Cache) {
        let (ack, done) = sync_channel(1);
        c.tx.send(Job::Flush(ack)).unwrap();
        done.recv().unwrap();
    }

    #[test]
    fn a_full_directory_is_trimmed_at_open_so_new_entries_are_written() {
        let dir = scratch("reopen");
        let bytes_of = |i: u8| {
            let key = stage_key(&[i], 64, Host::default());
            (key, encode(&key, &Entry::Stages(vec![tr(u32::from(i))])))
        };
        let age = |key: &Key, secs: u64| {
            std::fs::File::options()
                .write(true)
                .open(path_of(&dir, key))
                .unwrap()
                .set_modified(std::time::UNIX_EPOCH + Duration::from_secs(secs))
                .unwrap();
        };
        // ten stale entries fill the directory past 3/4 of a cap of 11 of them
        let mut keys = Vec::new();
        for i in 0..10u8 {
            let (key, bytes) = bytes_of(i);
            assert!(write_entry(&dir, &key, &bytes));
            age(&key, 1000 + u64::from(i));
            keys.push((key, bytes.len() as u64));
        }
        let one = keys[0].1;
        let cap = one * 11;
        // the oldest entry is read again: a hit refreshes it
        {
            let c = Cache {
                dir: dir.clone(),
                tx: channel().0,
                stats: Arc::new(Stats::default()),
            };
            assert!(lookup(&c, &keys[0].0).is_some());
        }
        let c = start(dir.clone(), cap);
        // 10 entries > 3/4 of 11: trimmed down to 1/2 (5 entries), the freshly read one stays
        let left = keys
            .iter()
            .filter(|(k, _)| path_of(&dir, k).exists())
            .count();
        assert_eq!(left, 5);
        assert!(path_of(&dir, &keys[0].0).exists());
        assert!(!path_of(&dir, &keys[1].0).exists());
        // and new writes go through
        let (key, bytes) = bytes_of(200);
        assert!(enqueue(&c, key, bytes));
        flush_writer(&c);
        assert!(path_of(&dir, &key).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_writer_queue_is_bounded_in_bytes() {
        let dir = scratch("queue");
        let c = start(dir.clone(), 1 << 20);
        // hold the counter at the limit as a backlog would
        c.stats.queued.store(QUEUE_BYTES, Ordering::Relaxed);
        let key = stage_key(b"q", 64, Host::default());
        assert!(!enqueue(&c, key, encode(&key, &Entry::Refused("x".into()))));
        assert_eq!(c.stats.dropped.load(Ordering::Relaxed), 1);
        assert_eq!(c.stats.queued.load(Ordering::Relaxed), QUEUE_BYTES);
        // once drained, entries are accepted again
        c.stats.queued.store(0, Ordering::Relaxed);
        assert!(enqueue(&c, key, encode(&key, &Entry::Refused("x".into()))));
        flush_writer(&c);
        assert!(path_of(&dir, &key).exists());
        assert_eq!(c.stats.queued.load(Ordering::Relaxed), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
