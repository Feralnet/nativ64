//! `api-ms-win-core-heap` and the legacy `GlobalAlloc` / `LocalAlloc` family.
//!
//! The process heap and every heap made by `HeapCreate` allocate with libc `malloc`, as the
//! CRT's `malloc` does (`api_ms_win_crt_heap`), so a block can be released by `HeapFree` or
//! `free` alike, as with the UCRT, which sits on the process heap. A heap handle is an
//! address of a small host record. Blocks of a created heap are tracked so that `HeapDestroy`
//! frees what the title left in it; the process heap tracks nothing.
//!
//! Differences from Windows: `HeapSize` reports the usable size of the block (at least the
//! requested size, `malloc_usable_size`); `HeapReAlloc` always moves when libc does;
//! `HEAP_NO_SERIALIZE` is ignored (every heap is serialized); `HEAP_GENERATE_EXCEPTIONS` is
//! ignored (failure returns NULL); `HeapQueryInformation` and
//! `HeapSetInformation` accept the low-fragmentation and terminate-on-corruption classes only
//! (the former reports `0` = standard heap).
//!
//! `GlobalAlloc` / `LocalAlloc`: a fixed block is the pointer; a moveable block is also the
//! pointer, so `GlobalLock` / `LocalLock` return their argument and the lock count stays 0
//! (`GMEM_MOVEABLE` handles are only ever passed back to the same family).

use crate::api_ms_win_core_errorhandling::set_last_error;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::Mutex;

const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INVALID_PARAMETER: u32 = 87;
const HEAP_ZERO_MEMORY: u32 = 0x8;
const HEAP_REALLOC_IN_PLACE_ONLY: u32 = 0x10;
const GMEM_ZEROINIT: u32 = 0x40;
/// `GMEM_MODIFY` / `LMEM_MODIFY`: `GlobalReAlloc` / `LocalReAlloc` change the flags only.
const GMEM_MODIFY: u32 = 0x80;
const LMEM_INVALID_HANDLE: usize = 0;

/// Record behind the process heap's handle.
static PROCESS_HEAP: [u64; 4] = [0x5052_4f43_4845_4150, 0, 0, 0];

/// Live created heaps and the blocks each one holds.
static HEAPS: Mutex<Option<HashMap<usize, HashSet<usize>>>> = Mutex::new(None);

/// `HEAP_ZERO_MEMORY` when the `GMEM_ZEROINIT` / `LMEM_ZEROINIT` bit is set.
fn zero_flag(flags: u32) -> u32 {
    if flags & GMEM_ZEROINIT != 0 {
        HEAP_ZERO_MEMORY
    } else {
        0
    }
}

fn process_heap() -> usize {
    PROCESS_HEAP.as_ptr() as usize
}

/// Runs `f` on the block set of `heap` (`None` for the process heap); `false` for an unknown heap.
fn with_heap(heap: usize, f: impl FnOnce(Option<&mut HashSet<usize>>)) -> bool {
    if heap == process_heap() {
        f(None);
        return true;
    }
    let mut g = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    match g.as_mut().and_then(|m| m.get_mut(&heap)) {
        Some(set) => {
            f(Some(set));
            true
        }
        None => false,
    }
}

/// Zeroes the bytes between the requested `size` and the usable size of `p`, so a later
/// `HEAP_ZERO_MEMORY` growth (which zeroes from the old usable size) leaves zeros from the old
/// requested size, as Windows does.
unsafe fn zero_slack(p: *mut c_void, size: usize) {
    let usable = libc::malloc_usable_size(p);
    if usable > size {
        std::ptr::write_bytes((p as *mut u8).add(size), 0, usable - size);
    }
}

unsafe fn alloc_in(heap: usize, flags: u32, size: usize) -> *mut c_void {
    let mut out = std::ptr::null_mut();
    let known = with_heap(heap, |set| {
        // malloc(0) may return NULL; a zero-size HeapAlloc still returns a valid block.
        let p = if flags & HEAP_ZERO_MEMORY != 0 {
            libc::calloc(1, size.max(1))
        } else {
            libc::malloc(size.max(1))
        };
        if !p.is_null() {
            zero_slack(p, size);
            if let Some(set) = set {
                set.insert(p as usize);
            }
        }
        out = p;
    });
    if !known {
        set_last_error(ERROR_INVALID_HANDLE);
        return std::ptr::null_mut();
    }
    if out.is_null() {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
    }
    out
}

unsafe fn free_in(heap: usize, p: *mut c_void) -> i32 {
    if p.is_null() {
        return 1;
    }
    let known = with_heap(heap, |set| {
        if let Some(set) = set {
            set.remove(&(p as usize));
        }
    });
    if !known {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    libc::free(p);
    1
}

unsafe fn realloc_in(heap: usize, flags: u32, p: *mut c_void, size: usize) -> *mut c_void {
    if p.is_null() {
        // Windows fails HeapReAlloc(NULL): no block to resize.
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    }
    let old = libc::malloc_usable_size(p);
    if flags & HEAP_REALLOC_IN_PLACE_ONLY != 0 && size > old {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return std::ptr::null_mut();
    }
    let mut out = std::ptr::null_mut();
    let known = with_heap(heap, |set| {
        let q = libc::realloc(p, size.max(1));
        if !q.is_null() {
            if flags & HEAP_ZERO_MEMORY != 0 && size > old {
                std::ptr::write_bytes((q as *mut u8).add(old), 0, size - old);
            }
            zero_slack(q, size);
            if let Some(set) = set {
                set.remove(&(p as usize));
                set.insert(q as usize);
            }
        }
        out = q;
    });
    if !known {
        set_last_error(ERROR_INVALID_HANDLE);
        return std::ptr::null_mut();
    }
    if out.is_null() {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
    }
    out
}

win32! {
    module "api-ms-win-core-heap" => "kernel32";
    Native fn GetProcessHeap() -> usize { process_heap() }
    // `initial` / `maximum` are hints: this heap grows on demand without bound.
    Native fn HeapCreate(_options: u32, _initial: usize, _maximum: usize) -> usize {
        let record = Box::into_raw(Box::new([0u64; 4])) as usize;
        HEAPS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(record, HashSet::new());
        record
    }
    // Frees the blocks still in the heap. The process heap cannot be destroyed.
    Native fn HeapDestroy(heap: usize) -> i32 {
        let removed = HEAPS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .and_then(|m| m.remove(&heap));
        match removed {
            Some(set) => {
                for p in set {
                    libc::free(p as *mut c_void);
                }
                drop(Box::from_raw(heap as *mut [u64; 4]));
                1
            }
            None => {
                set_last_error(ERROR_INVALID_HANDLE);
                0
            }
        }
    }
    Native fn HeapAlloc(heap: usize, flags: u32, size: usize) -> *mut c_void {
        alloc_in(heap, flags, size)
    }
    Native fn HeapReAlloc(heap: usize, flags: u32, p: *mut c_void, size: usize) -> *mut c_void {
        realloc_in(heap, flags, p, size)
    }
    Native fn HeapFree(heap: usize, _flags: u32, p: *mut c_void) -> i32 {
        free_in(heap, p)
    }
    // (SIZE_T)-1 for NULL.
    Native fn HeapSize(_heap: usize, _flags: u32, p: *const c_void) -> usize {
        if p.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return usize::MAX;
        }
        libc::malloc_usable_size(p as *mut c_void)
    }
    Native fn HeapValidate(heap: usize, _flags: u32, _p: *const c_void) -> i32 {
        with_heap(heap, |_| {}) as i32
    }
    // Class 1 = HeapCompatibilityInformation (a standard heap, 0); class 9 = terminate on
    // corruption is accepted and ignored.
    Native fn HeapSetInformation(heap: usize, class: i32, _info: *const c_void, _len: usize) -> i32 {
        if heap != 0 && !with_heap(heap, |_| {}) {
            set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        match class {
            0 | 1 | 9 => 1,
            _ => {
                set_last_error(ERROR_INVALID_PARAMETER);
                0
            }
        }
    }
    Native fn HeapQueryInformation(heap: usize, class: i32, info: *mut u32, len: usize, ret: *mut usize) -> i32 {
        if !with_heap(heap, |_| {}) {
            set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if class != 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if !ret.is_null() {
            *ret = 4;
        }
        if len < 4 || info.is_null() {
            set_last_error(122);
            return 0;
        }
        *info = 0;
        1
    }
    // The process heap is the only one; HeapLock/Unlock are no-ops that succeed.
    Native fn HeapLock(heap: usize) -> i32 { with_heap(heap, |_| {}) as i32 }
    Native fn HeapUnlock(heap: usize) -> i32 { with_heap(heap, |_| {}) as i32 }
}

pub mod l2 {
    use super::*;

    win32! {
        // The L2 module carries the `LocalFree` some titles import from it.
        module "api-ms-win-core-heap";
        Native fn LocalFree(p: *mut c_void) -> *mut c_void {
            if (p as usize) == LMEM_INVALID_HANDLE || free_in(process_heap(), p) != 0 {
                std::ptr::null_mut()
            } else {
                p
            }
        }
    }
}

pub mod obsolete {
    use super::*;

    win32! {
        module "api-ms-win-core-heap-obsolete" => "kernel32";
        // flags: GMEM_FIXED 0, GMEM_MOVEABLE 2, GMEM_ZEROINIT 0x40.
        Native fn GlobalAlloc(flags: u32, size: usize) -> *mut c_void {
            alloc_in(process_heap(), zero_flag(flags), size)
        }
        Native fn GlobalReAlloc(p: *mut c_void, size: usize, flags: u32) -> *mut c_void {
            if flags & GMEM_MODIFY != 0 {
                // Only the flags (moveable, discardable) change; the block stays as it is.
                return p;
            }
            realloc_in(process_heap(), zero_flag(flags), p, size)
        }
        Native fn GlobalFree(p: *mut c_void) -> *mut c_void {
            free_in(process_heap(), p);
            std::ptr::null_mut()
        }
        Native fn GlobalSize(p: *const c_void) -> usize {
            if p.is_null() { 0 } else { libc::malloc_usable_size(p as *mut c_void) }
        }
        Native fn GlobalLock(p: *mut c_void) -> *mut c_void { p }
        Native fn GlobalUnlock(_p: *mut c_void) -> i32 { 0 }
        // flags: LMEM_FIXED 0, LMEM_MOVEABLE 2, LMEM_ZEROINIT 0x40.
        Native fn LocalAlloc(flags: u32, size: usize) -> *mut c_void {
            alloc_in(process_heap(), zero_flag(flags), size)
        }
        Native fn LocalReAlloc(p: *mut c_void, size: usize, flags: u32) -> *mut c_void {
            if flags & GMEM_MODIFY != 0 {
                return p;
            }
            realloc_in(process_heap(), zero_flag(flags), p, size)
        }
        // NULL on success, the argument on failure.
        Native fn LocalFree(p: *mut c_void) -> *mut c_void {
            if (p as usize) == LMEM_INVALID_HANDLE || free_in(process_heap(), p) != 0 {
                std::ptr::null_mut()
            } else {
                p
            }
        }
        Native fn LocalSize(p: *const c_void) -> usize {
            if p.is_null() { 0 } else { libc::malloc_usable_size(p as *mut c_void) }
        }
        Native fn LocalLock(p: *mut c_void) -> *mut c_void { p }
        Native fn LocalUnlock(_p: *mut c_void) -> i32 { 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::obsolete::*;
    use super::*;
    use crate::api_ms_win_core_errorhandling::GetLastError;

    #[test]
    fn process_heap_alloc_zero_realloc_free() {
        unsafe {
            let h = GetProcessHeap();
            assert_ne!(h, 0);
            assert_eq!(h, GetProcessHeap());
            let p = HeapAlloc(h, HEAP_ZERO_MEMORY, 64) as *mut u8;
            assert!(!p.is_null());
            assert!((0..64).all(|i| *p.add(i) == 0));
            assert!(HeapSize(h, 0, p.cast()) >= 64);
            *p = 7;
            let q = HeapReAlloc(h, HEAP_ZERO_MEMORY, p.cast(), 4096) as *mut u8;
            assert_eq!(*q, 7);
            assert!((64..4096).all(|i| *q.add(i) == 0));
            assert_eq!(HeapFree(h, 0, q.cast()), 1);
            // Freeing NULL succeeds; HeapSize(NULL) and HeapReAlloc(NULL) fail.
            assert_eq!(HeapFree(h, 0, std::ptr::null_mut()), 1);
            assert_eq!(HeapSize(h, 0, std::ptr::null()), usize::MAX);
            assert!(HeapReAlloc(h, 0, std::ptr::null_mut(), 8).is_null());
            assert_eq!(GetLastError(), ERROR_INVALID_PARAMETER);
            // HEAP_ZERO_MEMORY growth zeroes from the old requested size, even over dirty slack.
            let dirty = libc::malloc(24) as *mut u8;
            std::ptr::write_bytes(dirty, 0xAA, 24);
            libc::free(dirty.cast());
            let a = HeapAlloc(h, 0, 10) as *mut u8;
            std::ptr::write_bytes(a, 0x55, 10);
            let a = HeapReAlloc(h, HEAP_ZERO_MEMORY, a.cast(), 64) as *mut u8;
            assert!((0..10).all(|i| *a.add(i) == 0x55));
            assert!((10..64).all(|i| *a.add(i) == 0));
            HeapFree(h, 0, a.cast());
            // GMEM_MODIFY changes flags only: same block, same size.
            let g = GlobalAlloc(0, 32);
            assert_eq!(GlobalReAlloc(g, 4096, GMEM_MODIFY | 2), g);
            assert!(GlobalSize(g) < 4096);
            assert_eq!(LocalReAlloc(g, 4096, GMEM_MODIFY), g);
            GlobalFree(g);
            // A zero-size allocation is still a block.
            let z = HeapAlloc(h, 0, 0);
            assert!(!z.is_null());
            HeapFree(h, 0, z);
        }
    }

    #[test]
    fn created_heap_frees_its_blocks_and_rejects_other_handles() {
        unsafe {
            let h = HeapCreate(0, 0, 0);
            assert_ne!(h, 0);
            assert_ne!(h, GetProcessHeap());
            let p = HeapAlloc(h, 0, 100);
            assert!(!p.is_null());
            assert_eq!(
                HeapQueryInformation(h, 0, &mut 5u32, 4, std::ptr::null_mut()),
                1
            );
            assert_eq!(HeapDestroy(h), 1);
            assert_eq!(HeapDestroy(h), 0);
            assert_eq!(GetLastError(), ERROR_INVALID_HANDLE);
            assert!(HeapAlloc(h, 0, 8).is_null());
            assert_eq!(HeapDestroy(GetProcessHeap()), 0);
        }
    }

    #[test]
    fn heap_realloc_in_place_only_refuses_growth() {
        unsafe {
            let h = GetProcessHeap();
            let p = HeapAlloc(h, 0, 16);
            let big = HeapReAlloc(h, HEAP_REALLOC_IN_PLACE_ONLY, p, 1 << 20);
            assert!(big.is_null());
            assert_eq!(GetLastError(), ERROR_NOT_ENOUGH_MEMORY);
            HeapFree(h, 0, p);
        }
    }

    #[test]
    fn global_and_local_blocks() {
        unsafe {
            // Dirty a block and give it back, so a recycled block would show.
            let d = GlobalAlloc(0, 32) as *mut u8;
            std::ptr::write_bytes(d, 0xaa, 32);
            GlobalFree(d.cast());
            let g = GlobalAlloc(GMEM_ZEROINIT | 2, 32) as *mut u8;
            assert!(!g.is_null());
            assert_eq!(GlobalLock(g.cast()), g.cast());
            assert!((0..32).all(|i| *g.add(i) == 0));
            assert!(GlobalSize(g.cast()) >= 32);
            assert!(GlobalFree(g.cast()).is_null());
            let l = LocalAlloc(0, 8);
            let l = LocalReAlloc(l, 128, 0);
            assert!(!l.is_null());
            assert!(LocalFree(l).is_null());
            assert!(LocalFree(std::ptr::null_mut()).is_null());
        }
    }

    #[test]
    fn local_free_is_registered_for_the_l2_heap_module() {
        assert!(crate::lookup("api-ms-win-core-heap-l2-1-0.dll", "LocalFree").is_some());
    }
}
