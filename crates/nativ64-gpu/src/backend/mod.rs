//! Execution backends for the recorded D3D12 streams: the Vulkan one, and a null one that
//! only counts (tests, headless runs without a dump directory, `NATIV64_GPU_BACKEND=null`).
//!
//! The backend is chosen at the first submission or present: Vulkan when a device opens and
//! there is something to show it on (the title's window, or `NATIV64_DUMP_FRAMES`) or
//! `NATIV64_GPU_BACKEND=vulkan` forces it, else null.
//! While the only missing piece is a window, the choice is retried at the next call.

mod trace;
pub mod vk;
pub mod worker;

use crate::d3d12::command::{Command, Rect};
use nativ64::windowing::{main_window, window_client_size, window_surface};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

/// What the GPU thread (`worker.rs`) asks of a backend. Every `execute` completes before it
/// returns.
pub trait Backend: Send {
    fn name(&self) -> &'static str;
    /// Replay `lists` in order.
    fn execute(&mut self, lists: &[Vec<Command>]);
    /// Show the `PresentX` planes (a resource of ours, as a pointer, and the source rectangle
    /// when given, each) after the earlier submissions: plane 1 over plane 0.
    fn present(&mut self, planes: &[(usize, Option<Rect>)]);
    /// Wait until every queued frame dump is on disk (the end of a run).
    fn flush_dumps(&mut self) {}
}

/// Counts and completes at once.
#[derive(Default)]
pub struct NullBackend {
    pub lists: u64,
    pub commands: u64,
    pub presents: u64,
}

impl Backend for NullBackend {
    fn name(&self) -> &'static str {
        "null"
    }
    fn execute(&mut self, lists: &[Vec<Command>]) {
        self.lists += lists.len() as u64;
        self.commands += lists.iter().map(|l| l.len() as u64).sum::<u64>();
        trace::execute(lists);
    }
    fn present(&mut self, _: &[(usize, Option<Rect>)]) {
        self.presents += 1;
        trace::present(None);
    }
}

/// The Vulkan replay on a device that lives for the whole run, presenting to the title's window.
struct VulkanBackend(vk::VkBackend<'static>, vk::ReplayStats);

// SAFETY: the replay is only used under the `CURRENT` mutex; its Vulkan handles are plain ids
// and function tables, and the queue is behind its own mutex.
unsafe impl Send for VulkanBackend {}

impl Backend for VulkanBackend {
    fn name(&self) -> &'static str {
        "vulkan"
    }
    fn execute(&mut self, lists: &[Vec<Command>]) {
        trace::execute(lists);
        self.0.execute(lists);
    }
    fn present(&mut self, planes: &[(usize, Option<Rect>)]) {
        let window = main_window().and_then(|hwnd| {
            let surface = window_surface(hwnd)?;
            let size = window_client_size(hwnd)
                .map_or((0, 0), |(w, h)| (w.max(0) as u32, h.max(0) as u32));
            Some(vk::Window {
                hwnd,
                surface,
                size,
            })
        });
        let (now, before) = (self.0.stats, self.1);
        self.1 = now;
        let (a, b) = (now.draw_skips, before.draw_skips);
        trace::present(Some(format!(
            "drawn={} skips=pipe:{},mem:{},target:{},state:{},compiling:{}",
            now.drawn - before.drawn,
            a.pipeline - b.pipeline,
            a.memory - b.memory,
            a.target - b.target,
            a.state - b.state,
            a.compiling - b.compiling
        )));
        vk::skiptally::present();
        self.0.present_planes(planes, window);
    }
    fn flush_dumps(&mut self) {
        self.0.flush_dumps();
    }
}

/// The chosen backend, with whether the choice may still change (null only for lack of a
/// window or a dump directory).
static CURRENT: Mutex<Option<(Box<dyn Backend>, bool)>> = Mutex::new(None);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn dump_dir() -> Option<PathBuf> {
    std::env::var_os("NATIV64_DUMP_FRAMES")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
}

/// The device is never dropped: a title that leaves through `exit`, `ExitProcess` or
/// `TerminateProcess` writes its pipeline cache from here (crashes keep the saver's last write).
pub(crate) fn save_at_exit(gpu: &'static vk::Gpu) {
    static GPU: OnceLock<&vk::Gpu> = OnceLock::new();
    fn save_once() {
        static DONE: std::sync::Once = std::sync::Once::new();
        DONE.call_once(|| {
            // The end of a run: the queued dumps are on disk before the process exits. Without
            // the backend lock: the render thread may hold it (a long execute, a hung GPU), or
            // the exit may come from that very thread — the dump writer has its own handle, and
            // the flush gives up after 5 s.
            vk::flush_dumps_at_exit();
            if let Some(gpu) = GPU.get() {
                gpu.save_pipeline_cache();
            }
        });
    }
    extern "C" fn save() {
        save_once();
    }
    if GPU.set(gpu).is_ok() {
        // `ExitProcess` / `TerminateProcess` use `_exit`: they run the exit hooks instead.
        nativ64::api_ms_win_core_processthreads::add_exit_hook(save_once);
        // SAFETY: `save` is a plain function of this library, which is never unloaded.
        unsafe { libc::atexit(save) };
    }
}

/// Whether this run may use the Vulkan backend: only the null backend, forced, rules it out
/// (a window may not exist yet, and the backend is chosen again when it does).
pub(crate) fn vulkan_possible() -> bool {
    std::env::var("NATIV64_GPU_BACKEND").as_deref() != Ok("null")
}

/// The run's Vulkan device, opened on first use (by the backend or by the xmem pool, which
/// needs it before the backend does) and never dropped.
pub(crate) fn shared_gpu() -> Option<&'static vk::Gpu> {
    static GPU: OnceLock<Option<&'static vk::Gpu>> = OnceLock::new();
    *GPU.get_or_init(|| match vk::Gpu::open() {
        Ok(mut gpu) => {
            gpu.persist_pipelines();
            let gpu: &'static vk::Gpu = Box::leak(Box::new(gpu));
            save_at_exit(gpu);
            Some(gpu)
        }
        Err(e) => {
            eprintln!("nativ64-gpu: no Vulkan ({e})");
            None
        }
    })
}

/// The backend for this run, and whether to choose again at the next call.
fn select() -> (Box<dyn Backend>, bool) {
    let null = |retry| (Box::new(NullBackend::default()) as Box<dyn Backend>, retry);
    if std::env::var("NATIV64_GPU_BACKEND").as_deref() == Ok("null") {
        return null(false);
    }
    // `vulkan` forces Vulkan with neither window nor dump directory (memory measurements).
    let forced = std::env::var("NATIV64_GPU_BACKEND").as_deref() == Ok("vulkan");
    let dump = dump_dir();
    let has_window = main_window().and_then(window_surface).is_some();
    if !has_window && dump.is_none() && !forced {
        return null(true);
    }
    match shared_gpu() {
        Some(gpu) => {
            eprintln!(
                "nativ64-gpu: Vulkan backend on {} ({})",
                gpu.name(),
                if has_window {
                    "window"
                } else if dump.is_some() {
                    "dump only"
                } else {
                    "headless"
                }
            );
            let mut b = vk::VkBackend::new(gpu);
            if let Some(d) = dump {
                b.set_dump_dir(d);
            }
            (Box::new(VulkanBackend(b, Default::default())), false)
        }
        None => {
            eprintln!("nativ64-gpu: null backend");
            null(false)
        }
    }
}

/// Run `f` on the run's backend, choosing it first when needed.
pub fn with<R>(f: impl FnOnce(&mut dyn Backend) -> R) -> R {
    let mut cur = lock(&CURRENT);
    if cur.as_ref().is_none_or(|(_, retry)| *retry) {
        *cur = Some(select());
    }
    f(cur.as_mut().unwrap().0.as_mut())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_flush_returns_within_its_limit_while_the_backend_lock_is_held() {
        // The render thread holds the backend lock for the whole call (a long execute, or it died
        // holding it): the exit flush must not wait on it, and must give up on a stuck writer
        // within its limit.
        let _held = lock(&CURRENT);
        // Nobody ever drains the queue: the flush cannot complete, only time out.
        vk::set_exit_writer_for_test(vk::DumpWriter::stuck_for_test());
        let t = std::time::Instant::now();
        vk::flush_dumps_at_exit();
        let elapsed = t.elapsed();
        assert!(
            elapsed >= std::time::Duration::from_secs(5)
                && elapsed < std::time::Duration::from_secs(8),
            "the exit flush returned after {elapsed:?}, not within its 5 s limit"
        );
    }

    #[test]
    fn null_backend_counts() {
        let mut n = NullBackend::default();
        n.execute(&[vec![Command::Topology(4)], vec![]]);
        n.present(&[(0, None)]);
        assert_eq!((n.lists, n.commands, n.presents), (2, 1, 1));
    }
}
