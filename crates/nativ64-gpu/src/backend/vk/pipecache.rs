//! The persistent `VkPipelineCache` of a device: loaded from a file when the title's backend
//! opens, passed to every pipeline creation, and written back by its own thread.
//!
//! A save happens off the render thread, once no new pipeline appeared for `SAVE_QUIET`, or
//! while pipelines are still pending but the last save (or the start) is `SAVE_PENDING` old —
//! a cold cache compiles for many minutes without a quiet gap — and, for a large file,
//! `SPACING_BYTES` apart from the previous one (drivers lock the cache while they serialise
//! it, so a save briefly blocks pipeline creation), and
//! again when the process leaves through `exit` or the cache is dropped. A run ended by `_exit`
//! or a crash loses what was built since the last save. The driver's data is opaque, so no entry
//! can be evicted: a cache grown past `MAX_BYTES` is not written and the previous file (under the
//! limit) stays, so later runs still find what it held; a file over the limit is not loaded.
//! The size is asked of the driver before its data, so an oversized cache is never copied. The
//! file is written beside itself and renamed over. The driver reads and writes the cache
//! straight through a file-backed mapping of the file: the copy is page cache (reclaimable
//! under pressure), never anonymous memory, so a multi-GiB world cache does not push the
//! run over its RAM cap.
//!
//! Where: `$XDG_CACHE_HOME` (default `~/.cache`) `/nativ64/<name>/pipelines.bin`, the name
//! being `NATIV64_APP_ID` or the title's executable stem.

use super::log_once;
use ash::{vk, Device};
use std::ffi::OsString;
use std::io;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long no pipeline must have been created before the cache is saved.
const SAVE_QUIET: Duration = Duration::from_secs(5);
/// With pipelines still pending, the cache is saved anyway once the last save (or the start)
/// is this old: a cold cache compiles for many minutes without a quiet gap, and a crash would
/// lose everything since the last save. The driver holds the cache's lock while it serialises
/// it, so a save blocks pipeline creation for the write (11 s for a 1.3 GiB file); at this
/// bound that is a small fraction of the time.
const SAVE_PENDING: Duration = Duration::from_secs(180);
/// The largest cache file read or written (a title's world needs more than 1 GiB; the copy is
/// held once and freed at once, under the < 10 GB RAM budget at 1080p). A bigger cache is not
/// written, the previous file stays.
const MAX_BYTES: u64 = 2 << 30;
/// A save rewrites the whole file while the driver holds the cache's lock, so creations wait for
/// it: saves are spaced by one second per this many bytes of the file (a 1 GiB cache: about four
/// minutes), a small cache by `SAVE_QUIET` alone. The save at exit is not spaced.
const SPACING_BYTES: u64 = 4 << 20;
/// How often the saver looks.
const POLL: Duration = Duration::from_secs(1);

/// The cache file of the run, from the environment's values (see the module).
pub(crate) fn file_for(
    app_id: Option<OsString>,
    exe: Option<&str>,
    xdg_cache: Option<OsString>,
    home: Option<OsString>,
) -> Option<PathBuf> {
    let base = xdg_cache
        .map(PathBuf::from)
        // the XDG specification ignores relative values
        .filter(|p| p.is_absolute())
        .or_else(|| {
            home.filter(|h| !h.is_empty())
                .map(|h| PathBuf::from(h).join(".cache"))
        })?;
    let name = app_id
        .map(|a| a.to_string_lossy().into_owned())
        .filter(|a| !a.is_empty())
        .or_else(|| exe.map(str::to_owned))
        .unwrap_or_default()
        .replace(['/', '\0'], "_");
    let name = match name.as_str() {
        "" | "." | ".." => "title",
        n => n,
    };
    Some(base.join("nativ64").join(name).join("pipelines.bin"))
}

/// The sidecar of the cache file listing (one u64 LE per entry) the module hashes whose
/// out-of-process helper blob was merged into it: a later run re-creates those pipelines
/// straight from the cache file, without spawning a child.
pub(crate) fn helper_module_file() -> Option<PathBuf> {
    let exe = nativ64::process::main_module().and_then(|m| {
        Path::new(&m.path)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
    });
    let file = file_for(
        std::env::var_os("NATIV64_APP_ID"),
        exe.as_deref(),
        std::env::var_os("XDG_CACHE_HOME"),
        std::env::var_os("HOME"),
    )?;
    let mut os = file.into_os_string();
    os.push(".helpers");
    Some(PathBuf::from(os))
}

/// Whether `data` starts with the header of a cache made by this driver for this device
/// (`VkPipelineCacheHeaderVersionOne`). A driver given anything else starts empty without
/// saying so.
fn accepted(data: &[u8], props: &vk::PhysicalDeviceProperties) -> bool {
    let word = |at: usize| {
        data.get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    word(0).is_some_and(|n| n >= 32 && n as usize <= data.len())
        && word(4) == Some(vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32)
        && word(8) == Some(props.vendor_id)
        && word(12) == Some(props.device_id)
        && data.get(16..32) == Some(&props.pipeline_cache_uuid[..])
}

/// Whether the saver should write now: pipelines wait, and either none was created for
/// `SAVE_QUIET` or the last save (or the start) is `SAVE_PENDING` old, and the last save of a
/// file of `size` bytes is far enough behind.
fn quiet_enough(new: usize, since_last_new: Duration, since_save: Duration, size: u64) -> bool {
    new > 0
        && (since_last_new >= SAVE_QUIET || since_save >= SAVE_PENDING)
        && since_save >= Duration::from_secs(size / SPACING_BYTES)
}

/// A read-only mapping of a file: the driver reads the cache straight from the page cache,
/// so loading it costs no anonymous memory.
struct MappedFile {
    ptr: *mut libc::c_void,
    len: usize,
}

impl MappedFile {
    /// Maps `file` unless it is empty or larger than `cap` bytes, in which case `None` (the
    /// cache starts empty; the file stays until a save replaces it).
    fn open(file: &Path, cap: u64) -> io::Result<Option<MappedFile>> {
        let len = std::fs::metadata(file)?.len();
        if len == 0 {
            return Ok(None);
        }
        if len > cap {
            log_once(format!(
                "the pipeline cache {} is {} MiB, over the {} MiB limit: not loaded",
                file.display(),
                len >> 20,
                cap >> 20
            ));
            return Ok(None);
        }
        let f = std::fs::File::open(file)?;
        // SAFETY: a valid fd, a length the file has.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len as usize,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                f.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Some(MappedFile {
            ptr,
            len: len as usize,
        }))
    }

    /// The first bytes of the mapping, for the header check.
    fn header(&self) -> &[u8] {
        let n = self.len.min(32);
        // SAFETY: the mapping is len bytes, n <= len.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, n) }
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        // SAFETY: the mapping is ours.
        unsafe { libc::munmap(self.ptr, self.len) };
    }
}

/// Writes the driver's data over `file` when its `size` (asked first) and the length `fill`
/// returns fit in `cap` bytes; otherwise `file` is left as it is and nothing is written. The
/// data is serialized by `fill` straight into a shared mapping of the temporary file, so
/// the copy is page cache, not anonymous memory. Returns the bytes written, `None` if over
/// `cap`.
fn write_capped_mapped(
    file: &Path,
    size: usize,
    cap: u64,
    fill: impl FnOnce(*mut u8, usize) -> Result<usize, String>,
) -> Result<Option<usize>, String> {
    let over = |len: usize| {
        let over = len as u64 > cap;
        if over {
            log_once(format!(
                "the pipeline cache is {} MiB, over the {} MiB limit: not written, {} kept",
                len >> 20,
                cap >> 20,
                file.display()
            ));
        }
        over
    };
    if size == 0 || over(size) {
        return Ok(None);
    }
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let mut tmp = file.as_os_str().to_owned();
    tmp.push(format!(".{}.tmp", std::process::id()));
    let tmp = PathBuf::from(tmp);
    let result = (|| -> Result<Option<usize>, String> {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)
            .map_err(|e| e.to_string())?;
        f.set_len(size as u64).map_err(|e| e.to_string())?;
        // SAFETY: a valid fd, a length the file was just given.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                f.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error().to_string());
        }
        let unmap = || {
            // SAFETY: the mapping is size bytes.
            unsafe { libc::munmap(ptr, size) };
        };
        // the cache may have grown since its size was asked
        match fill(ptr as *mut u8, size) {
            Ok(n) if !over(n) => {
                // SAFETY: the mapping is size bytes.
                unsafe { libc::msync(ptr, size, libc::MS_SYNC) };
                unmap();
                drop(f);
                std::fs::rename(&tmp, file).map_err(|e| e.to_string())?;
                Ok(Some(n))
            }
            Ok(n) => {
                over(n);
                unmap();
                Ok(None)
            }
            Err(e) => {
                unmap();
                Err(e)
            }
        }
    })();
    if !matches!(result, Ok(Some(_))) {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Removes the `<file name>.*.tmp` files a run ended by `_exit` or a crash left beside `file`.
fn remove_stale_tmp(file: &Path) {
    let (Some(dir), Some(name)) = (file.parent(), file.file_name()) else {
        return;
    };
    let prefix = format!("{}.", name.to_string_lossy());
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        if n.starts_with(&prefix) && n.ends_with(".tmp") {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the saver thread and the owner share.
struct Shared {
    device: Device,
    handle: vk::PipelineCache,
    file: PathBuf,
    /// Pipelines created since the last save.
    new: AtomicUsize,
    /// Start of the clock `last_new_ms` counts on.
    epoch: Instant,
    /// When the last pipeline was created, in ms since `epoch`.
    last_new_ms: AtomicU64,
    /// Size of the file as loaded or last written, and when (ms since `epoch`).
    saved_size: AtomicU64,
    saved_ms: AtomicU64,
    /// The process is leaving: the saver must not call into the driver any more.
    leaving: AtomicBool,
    stop: Mutex<bool>,
    wake: Condvar,
    /// Held while the file is written.
    writing: Mutex<()>,
}

impl Shared {
    /// Writes the file if pipelines were created since the last time.
    fn save(&self) {
        let _writing = lock(&self.writing);
        let new = self.new.swap(0, Ordering::Relaxed);
        if new == 0 {
            return;
        }
        let t0 = Instant::now();
        let mut size = 0usize;
        // SAFETY: the cache lives until the saver is joined; it is not externally
        // synchronised, so creations may use it meanwhile. A null pointer asks the size only.
        let asked = unsafe {
            (self.device.fp_v1_0().get_pipeline_cache_data)(
                self.device.handle(),
                self.handle,
                &mut size,
                std::ptr::null_mut(),
            )
        };
        let result = if asked != vk::Result::SUCCESS {
            Err(format!("vkGetPipelineCacheData: {asked}"))
        } else {
            let device = self.device.handle();
            let cache = self.handle;
            write_capped_mapped(&self.file, size, MAX_BYTES, |ptr, len| {
                let mut n = len;
                // SAFETY: as above; the mapping is len bytes, readable and writable.
                let r = unsafe {
                    (self.device.fp_v1_0().get_pipeline_cache_data)(
                        device,
                        cache,
                        &mut n,
                        ptr as *mut libc::c_void,
                    )
                };
                match r {
                    vk::Result::SUCCESS => Ok(n),
                    _ => Err(format!("vkGetPipelineCacheData: {r}")),
                }
            })
        };
        match result {
            Ok(None) => {}
            Ok(Some(size)) => {
                self.saved_size.store(size as u64, Ordering::Relaxed);
                self.saved_ms
                    .store(self.epoch.elapsed().as_millis() as u64, Ordering::Relaxed);
                eprintln!(
                    "nativ64-gpu: pipeline cache saved: {} KiB, {new} new pipelines, {} ms",
                    size >> 10,
                    t0.elapsed().as_millis()
                )
            }
            Err(e) => log_once(format!(
                "the pipeline cache {} is not saved: {e}",
                self.file.display()
            )),
        }
    }

    /// The time since the clock `epoch` read `ms`.
    fn since(&self, ms: &AtomicU64) -> Duration {
        let now = self.epoch.elapsed().as_millis() as u64;
        Duration::from_millis(now.saturating_sub(ms.load(Ordering::Relaxed)))
    }

    fn run(&self) {
        let mut stop = lock(&self.stop);
        while !*stop {
            stop = self
                .wake
                .wait_timeout(stop, POLL)
                .unwrap_or_else(|e| e.into_inner())
                .0;
            let new = self.new.load(Ordering::Relaxed);
            let due = quiet_enough(
                new,
                self.since(&self.last_new_ms),
                self.since(&self.saved_ms),
                self.saved_size.load(Ordering::Relaxed),
            );
            if !*stop && due {
                drop(stop);
                self.save();
                stop = lock(&self.stop);
            }
        }
        drop(stop);
        if !self.leaving.load(Ordering::Acquire) {
            self.save();
        }
    }
}

/// A device's pipeline cache and its saver. Dropped before the device.
pub(crate) struct PipelineCache {
    shared: Arc<Shared>,
    saver: Option<JoinHandle<()>>,
    /// Bytes the file gave the driver (0: started empty).
    #[cfg(test)]
    loaded: usize,
}

impl PipelineCache {
    /// The cache of `file`: its data if this driver wrote it, else empty (a rejected file is
    /// removed).
    pub fn open(
        device: &Device,
        props: &vk::PhysicalDeviceProperties,
        file: PathBuf,
    ) -> Result<PipelineCache, vk::Result> {
        remove_stale_tmp(&file);
        let mut mapped = match MappedFile::open(&file, MAX_BYTES) {
            Ok(m) => m,
            Err(e) => {
                if e.kind() != io::ErrorKind::NotFound {
                    log_once(format!("the pipeline cache {}: {e}", file.display()));
                }
                None
            }
        };
        fn reject(file: &Path, mapped: &mut Option<MappedFile>, why: &str) {
            eprintln!(
                "nativ64-gpu: pipeline cache {} dropped: {why}",
                file.display()
            );
            *mapped = None;
            let _ = std::fs::remove_file(file);
        }
        if mapped
            .as_ref()
            .is_some_and(|m| !accepted(m.header(), props))
        {
            reject(
                &file,
                &mut mapped,
                "made by another driver or device, or damaged",
            );
        }
        let create = |m: Option<&MappedFile>| {
            let mut info = vk::PipelineCacheCreateInfo::default();
            if let Some(m) = m {
                info.initial_data_size = m.len;
                info.p_initial_data = m.ptr as *const libc::c_void;
            }
            // SAFETY: a valid device; the mapping outlives the call.
            unsafe { device.create_pipeline_cache(&info, None) }
        };
        let handle = match create(mapped.as_ref()) {
            Ok(h) => h,
            Err(e) if mapped.is_some() => {
                let why = format!("vkCreatePipelineCache: {e}");
                reject(&file, &mut mapped, &why);
                create(None)?
            }
            Err(e) => return Err(e),
        };
        let loaded = mapped.as_ref().map_or(0, |m| m.len);
        eprintln!(
            "nativ64-gpu: pipeline cache {}: loaded {} KiB",
            file.display(),
            loaded >> 10
        );
        let shared = Arc::new(Shared {
            device: device.clone(),
            handle,
            file,
            new: AtomicUsize::new(0),
            epoch: Instant::now(),
            last_new_ms: AtomicU64::new(0),
            saved_size: AtomicU64::new(loaded as u64),
            saved_ms: AtomicU64::new(0),
            leaving: AtomicBool::new(false),
            stop: Mutex::new(false),
            wake: Condvar::new(),
            writing: Mutex::new(()),
        });
        let theirs = shared.clone();
        let saver = std::thread::Builder::new()
            .name("n64-pipecache".into())
            .spawn(move || theirs.run())
            .map_err(|e| log_once(format!("no pipeline cache saver thread: {e}")))
            .ok();
        Ok(PipelineCache {
            shared,
            saver,
            #[cfg(test)]
            loaded,
        })
    }

    pub fn handle(&self) -> vk::PipelineCache {
        self.shared.handle
    }

    /// Counts a pipeline created with the cache.
    pub fn added(&self) {
        let now = self.shared.epoch.elapsed().as_millis() as u64;
        self.shared.last_new_ms.store(now, Ordering::Relaxed);
        self.shared.new.fetch_add(1, Ordering::Relaxed);
    }

    /// The process is leaving: stops the saver for good, then writes the file on the calling
    /// thread.
    pub fn save_and_stop(&self) {
        self.shared.leaving.store(true, Ordering::Release);
        *lock(&self.shared.stop) = true;
        self.shared.wake.notify_one();
        self.shared.save();
    }

    /// Writes the file now, on the calling thread.
    #[cfg(test)]
    pub fn save(&self) {
        self.shared.save();
    }

    #[cfg(test)]
    pub fn loaded(&self) -> usize {
        self.loaded
    }
}

impl Drop for PipelineCache {
    fn drop(&mut self) {
        *lock(&self.shared.stop) = true;
        self.shared.wake.notify_one();
        match self.saver.take() {
            Some(t) => {
                let _ = t.join();
            }
            None => self.shared.save(),
        }
        // SAFETY: the saver is gone and the owner drops this before its device.
        unsafe {
            self.shared
                .device
                .destroy_pipeline_cache(self.shared.handle, None)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::gpu_or_skip;
    use super::*;

    fn dir(what: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("nativ64-pipecache-{what}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn the_file_follows_xdg_and_the_app_id() {
        let os = |s: &str| Some(OsString::from(s));
        let path = |a, e, x, h| file_for(a, e, x, h).map(|p| p.display().to_string());
        assert_eq!(
            path(os("app"), Some("exe"), os("/c"), os("/h")).as_deref(),
            Some("/c/nativ64/app/pipelines.bin")
        );
        assert_eq!(
            path(None, Some("exe"), os("relative"), os("/h")).as_deref(),
            Some("/h/.cache/nativ64/exe/pipelines.bin")
        );
        assert_eq!(
            path(os("a/b"), None, None, os("/h")).as_deref(),
            Some("/h/.cache/nativ64/a_b/pipelines.bin")
        );
        assert_eq!(
            path(os(".."), None, os("/c"), None).as_deref(),
            Some("/c/nativ64/title/pipelines.bin")
        );
        assert_eq!(path(None, None, None, None), None);
    }

    #[test]
    fn a_save_waits_for_a_quiet_period() {
        let hour = Duration::from_secs(3600);
        assert!(!quiet_enough(0, Duration::from_secs(60), hour, 0));
        assert!(!quiet_enough(
            100,
            SAVE_QUIET - Duration::from_millis(1),
            Duration::from_secs(60),
            0
        ));
        assert!(quiet_enough(1, SAVE_QUIET, Duration::ZERO, 0));
        // a 1 GiB file is not rewritten again for a few new pipelines a moment later
        let gib = 1 << 30;
        assert!(!quiet_enough(9, SAVE_QUIET, Duration::from_secs(60), gib));
        assert!(quiet_enough(9, SAVE_QUIET, Duration::from_secs(256), gib));
    }

    #[test]
    fn a_long_busy_stretch_saves_even_without_a_quiet_gap() {
        // pipelines keep coming (no SAVE_QUIET gap) but the last save is old: save
        assert!(quiet_enough(5, Duration::from_millis(1), SAVE_PENDING, 0));
        assert!(quiet_enough(
            5,
            Duration::ZERO,
            SAVE_PENDING + Duration::from_secs(60),
            0
        ));
        // busy for a short time only: no save yet
        assert!(!quiet_enough(
            5,
            Duration::from_millis(1),
            SAVE_PENDING - Duration::from_millis(1),
            0
        ));
        // nothing new never saves, however old the last save is
        assert!(!quiet_enough(0, Duration::from_secs(60), SAVE_PENDING, 0));
        assert!(!quiet_enough(
            0,
            Duration::ZERO,
            Duration::from_secs(3600),
            0
        ));
        // the spacing of a big file still wins over the pending bound
        let gib = 1 << 30;
        assert!(!quiet_enough(
            5,
            Duration::from_millis(1),
            SAVE_PENDING,
            gib
        ));
        assert!(quiet_enough(
            5,
            Duration::from_millis(1),
            Duration::from_secs(256),
            gib
        ));
    }

    #[test]
    fn an_oversized_cache_is_not_loaded_or_written_and_the_file_stays() {
        let dir = dir("cap");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("pipelines.bin");
        std::fs::write(&file, [1u8; 10]).unwrap();
        let m = MappedFile::open(&file, 10).unwrap().unwrap();
        assert_eq!(m.len, 10);
        drop(m);
        assert!(MappedFile::open(&file, 9).unwrap().is_none());
        assert!(
            file.exists(),
            "an oversized file is not loaded, not deleted"
        );

        let fill = |ret: usize, b: u8| {
            move |ptr: *mut u8, len: usize| -> Result<usize, String> {
                // SAFETY: the mapping is len bytes in the test too.
                unsafe { std::ptr::write_bytes(ptr, b, len) };
                Ok(ret)
            }
        };
        assert_eq!(
            write_capped_mapped(&file, 10, 10, fill(10, 2)),
            Ok(Some(10))
        );
        assert_eq!(std::fs::read(&file).unwrap(), [2u8; 10]);
        // over the cap by its size: the data is never written, the last file stays
        let never =
            |_: *mut u8, _: usize| -> Result<usize, String> { panic!("wrote an oversized cache") };
        assert_eq!(write_capped_mapped(&file, 11, 10, never), Ok(None));
        assert_eq!(std::fs::read(&file).unwrap(), [2u8; 10]);
        // grown past the cap between the size and the data
        assert_eq!(write_capped_mapped(&file, 10, 10, fill(11, 3)), Ok(None));
        assert_eq!(std::fs::read(&file).unwrap(), [2u8; 10]);
        assert_eq!(
            write_capped_mapped(&file, 1, 10, |_, _| Err("lost".into())),
            Err("lost".into())
        );
        assert_eq!(std::fs::read(&file).unwrap(), [2u8; 10]);
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            1,
            "no temporary file is left behind"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_tmp_files_are_removed() {
        let dir = dir("tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("pipelines.bin");
        for n in [
            "pipelines.bin",
            "pipelines.bin.123.tmp",
            "pipelines.bin.9.tmp",
            "other.tmp",
        ] {
            std::fs::write(dir.join(n), b"x").unwrap();
        }
        remove_stale_tmp(&file);
        let mut left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        assert_eq!(left, ["other.tmp", "pipelines.bin"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_header_of_another_device_is_not_accepted() {
        let props = vk::PhysicalDeviceProperties {
            vendor_id: 7,
            device_id: 9,
            pipeline_cache_uuid: [3; 16],
            ..Default::default()
        };
        let mut good = Vec::new();
        for w in [32u32, 1, 7, 9] {
            good.extend(w.to_le_bytes());
        }
        good.extend([3; 16]);
        assert!(accepted(&good, &props));
        assert!(!accepted(&good[..31], &props));
        for at in [0, 4, 8, 12, 20] {
            let mut bad = good.clone();
            bad[at] ^= 0x40;
            assert!(!accepted(&bad, &props), "byte {at}");
        }
    }

    #[test]
    fn a_saved_cache_loads_and_a_foreign_file_is_dropped() {
        let Some(gpu) = gpu_or_skip() else { return };
        let dir = dir("load");
        let file = dir.join("sub").join("pipelines.bin");
        // SAFETY: a query on the device's own physical device.
        let props = unsafe { gpu.instance.get_physical_device_properties(gpu.phys) };
        let open = || PipelineCache::open(&gpu.device, &props, file.clone()).unwrap();

        let c = open();
        assert_eq!(c.loaded(), 0);
        drop(c);
        assert!(!file.exists(), "nothing new, nothing written");

        let c = open();
        c.added();
        c.save();
        let size = std::fs::metadata(&file).unwrap().len() as usize;
        assert!(size >= 32);
        drop(c);

        let c = open();
        assert_eq!(c.loaded(), size);
        // the drop saves what no save took
        std::fs::remove_file(&file).unwrap();
        c.added();
        drop(c);
        assert!(file.exists());
        assert_eq!(std::fs::read_dir(dir.join("sub")).unwrap().count(), 1);

        std::fs::write(&file, b"not a pipeline cache, and long enough for one").unwrap();
        let c = open();
        assert_eq!(c.loaded(), 0);
        assert!(!file.exists());
        drop(c);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
