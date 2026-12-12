//! SPIR-V of the modules waiting for a compile thread, kept on disk instead of in memory: a
//! cold run queues hundreds of translated modules (1.3 GB) faster than the driver compiles
//! them. The file is unlinked at once; its page cache is reclaimable, unlike the heap.

use std::fs::File;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

/// Where a module's words are in the file.
#[derive(Clone, Copy, Debug)]
pub(super) struct Spooled {
    at: u64,
    len: usize,
}

struct Spool {
    file: File,
    end: u64,
    /// Modules written and not read back; the file is emptied at none.
    live: usize,
}

impl Spool {
    fn open(dir: &Path) -> std::io::Result<Spool> {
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
        Ok(Spool {
            file,
            end: 0,
            live: 0,
        })
    }

    fn put(&mut self, words: &[u32]) -> std::io::Result<Spooled> {
        // SAFETY: the words' own bytes, read back by this process.
        let bytes = unsafe {
            std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words))
        };
        self.file.write_all_at(bytes, self.end)?;
        let s = Spooled {
            at: self.end,
            len: words.len(),
        };
        self.end += bytes.len() as u64;
        self.live += 1;
        Ok(s)
    }

    fn take(&mut self, s: Spooled) -> std::io::Result<Vec<u32>> {
        let mut words = vec![0u32; s.len];
        // SAFETY: the vector's own bytes; any bytes make a u32.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), s.len * 4) };
        let read = self.file.read_exact_at(bytes, s.at);
        self.live -= 1;
        if self.live == 0 {
            self.end = 0;
            let _ = self.file.set_len(0);
        }
        read.map(|()| words)
    }
}

/// The process's file, next to the pipeline cache (none: the words stay in memory).
fn shared() -> Option<&'static Mutex<Spool>> {
    static S: OnceLock<Option<Mutex<Spool>>> = OnceLock::new();
    S.get_or_init(|| {
        let file = super::pipecache::helper_module_file()?;
        Spool::open(file.parent()?).ok().map(Mutex::new)
    })
    .as_ref()
}

/// Writes `words` out; `None` (no file, disk full) leaves them to the caller.
pub(super) fn put(words: &[u32]) -> Option<Spooled> {
    let mut s = shared()?.lock().unwrap_or_else(|e| e.into_inner());
    s.put(words).ok()
}

/// Reads a module back.
pub(super) fn take(at: Spooled) -> Result<Vec<u32>, String> {
    let s = shared().ok_or("no spool file")?;
    let mut s = s.lock().unwrap_or_else(|e| e.into_inner());
    s.take(at)
        .map_err(|e| format!("reading a queued module back: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modules_come_back_and_the_file_empties() {
        let dir = std::env::temp_dir().join(format!("nativ64-spool-{}", std::process::id()));
        let mut s = Spool::open(&dir).unwrap();
        let a = s.put(&[1, 2, 3]).unwrap();
        let b = s.put(&[4, u32::MAX]).unwrap();
        assert_eq!(s.take(b).unwrap(), [4, u32::MAX]);
        assert_eq!(s.take(a).unwrap(), [1, 2, 3]);
        assert_eq!(s.end, 0);
        assert_eq!(s.file.metadata().unwrap().len(), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
