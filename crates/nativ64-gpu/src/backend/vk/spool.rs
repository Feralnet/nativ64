//! SPIR-V of the modules waiting for a compile thread, kept on disk instead of in memory: a
//! cold run queues hundreds of translated modules (1.3 GB) faster than the driver compiles
//! them. The file is unlinked at once; its page cache is reclaimable, unlike the heap.

use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

/// Each module starts on a page of its own, so that releasing one can return its blocks.
const PAGE: u64 = 4096;

/// A module written out. Dropping it, read back or not, returns its disk and page cache.
pub(super) struct Spooled {
    at: u64,
    len: usize,
    spool: Arc<Mutex<Spool>>,
}

struct Spool {
    file: File,
    end: u64,
    /// Modules written and not released; the file is emptied at none.
    live: usize,
}

impl Spool {
    fn open(dir: &Path) -> std::io::Result<Arc<Mutex<Spool>>> {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        std::fs::create_dir_all(dir)?;
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = dir.join(format!("queued.{}.{n}.spool", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&path)?;
        std::fs::remove_file(&path)?;
        Ok(Arc::new(Mutex::new(Spool {
            file,
            end: 0,
            live: 0,
        })))
    }

    /// The end of the pages a module at `at` of `len` words takes.
    fn next(at: u64, len: usize) -> u64 {
        (at + len as u64 * 4).next_multiple_of(PAGE)
    }

    fn release(&mut self, at: u64, len: usize) {
        self.live -= 1;
        if self.live == 0 {
            self.end = 0;
            let _ = self.file.set_len(0);
            return;
        }
        // SAFETY: a plain call on our own open file. A file system without holes keeps the
        // blocks until the file empties.
        unsafe {
            libc::fallocate(
                self.file.as_raw_fd(),
                libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                at as libc::off_t,
                (Self::next(at, len) - at) as libc::off_t,
            );
        }
    }
}

fn lock(spool: &Mutex<Spool>) -> MutexGuard<'_, Spool> {
    spool.lock().unwrap_or_else(|e| e.into_inner())
}

fn put_in(spool: &Arc<Mutex<Spool>>, words: &[u32]) -> std::io::Result<Spooled> {
    let mut s = lock(spool);
    // SAFETY: the words' own bytes, read back by this process.
    let bytes = unsafe {
        std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words))
    };
    s.file.write_all_at(bytes, s.end)?;
    let at = s.end;
    s.end = Spool::next(at, words.len());
    s.live += 1;
    Ok(Spooled {
        at,
        len: words.len(),
        spool: spool.clone(),
    })
}

impl Spooled {
    /// Reads the module back and releases it.
    pub(super) fn take(self) -> Result<Vec<u32>, String> {
        let mut words = vec![0u32; self.len];
        // SAFETY: the vector's own bytes; any bytes make a u32.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), self.len * 4)
        };
        lock(&self.spool)
            .file
            .read_exact_at(bytes, self.at)
            .map_err(|e| format!("reading a queued module back: {e}"))?;
        Ok(words)
    }
}

impl Drop for Spooled {
    fn drop(&mut self) {
        lock(&self.spool).release(self.at, self.len);
    }
}

/// The process's file, next to the pipeline cache (none: the words stay in memory).
fn shared() -> Option<&'static Arc<Mutex<Spool>>> {
    static S: OnceLock<Option<Arc<Mutex<Spool>>>> = OnceLock::new();
    S.get_or_init(|| {
        let file = super::pipecache::helper_module_file()?;
        Spool::open(file.parent()?).ok()
    })
    .as_ref()
}

/// Writes `words` out; `None` (no file, disk full) leaves them to the caller.
pub(super) fn put(words: &[u32]) -> Option<Spooled> {
    put_in(shared()?, words).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::MetadataExt;

    fn temp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("nativ64-spool-{name}-{}", std::process::id()))
    }

    #[test]
    fn modules_come_back_and_the_file_empties() {
        let dir = temp("back");
        let s = Spool::open(&dir).unwrap();
        let a = put_in(&s, &[1, 2, 3]).unwrap();
        let b = put_in(&s, &[4, u32::MAX]).unwrap();
        assert_eq!(b.take().unwrap(), [4, u32::MAX]);
        assert_eq!(a.take().unwrap(), [1, 2, 3]);
        assert_eq!(lock(&s).end, 0);
        assert_eq!(lock(&s).file.metadata().unwrap().len(), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn an_abandoned_module_gives_its_blocks_back() {
        let dir = temp("abandon");
        let s = Spool::open(&dir).unwrap();
        let big = vec![7u32; 1 << 20];
        let a = put_in(&s, &big).unwrap();
        let b = put_in(&s, &[5, 6]).unwrap();
        let blocks = || lock(&s).file.metadata().unwrap().blocks();
        let before = blocks();
        drop(a); // never read back
        assert!(blocks() + 7000 < before, "{} {before}", blocks());
        assert_eq!(lock(&s).live, 1);
        assert_eq!(b.take().unwrap(), [5, 6]);
        assert_eq!(lock(&s).live, 0);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
