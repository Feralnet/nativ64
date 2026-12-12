//! Out-of-process compile helper: a compute module above a word threshold is compiled by a
//! child process on its own `VkDevice`; the child returns its `VkPipelineCache` blob and the
//! parent re-creates the pipeline from the blob (a driver cache hit: no JIT, no host memory
//! growth in the parent — the premise proven by the pcexp experiment). Any helper failure
//! falls back to the in-process compile.
//!
//! Enabled by default on NVIDIA (`NATIV64_COMPILE_HELPER=0` disables it, `=1` forces it on
//! any vendor). The threshold is `NATIV64_COMPILE_HELPER_WORDS` (default 131072 words).
//!
//! The child is the `nativ64-compile-helper` binary next to the current executable (or
//! `NATIV64_COMPILE_HELPER_BIN`), or the current executable itself with
//! `--nativ64-compile-helper` (how `nativ64-run` serves it). Protocol on stdin/stdout:
//! request = magic, version, vendor, required subgroup size, full-subgroups flag, word
//! count, static sampler count, then the static samplers of set 1 (17 bytes each, so that the
//! child builds the parent's pipeline layout) and the SPIR-V words (u32 LE); response = magic, status (0 ok), blob
//! length (u64), then the cache blob.

use crate::shader::resource::SamplerDesc;
use ash::vk;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

const MAGIC: u32 = 0x4834_4E43; // "CNH4"
const VERSION: u32 = 2;
const SAMPLER_BYTES: usize = 17;

/// One compile request: the module and the stage flags the parent would use.
pub struct Request {
    /// Preferred physical device vendor (0: any).
    pub vendor: u32,
    pub required: u32,
    pub full: bool,
    /// The static samplers of the layout's set 1 (empty: the layout has set 0 only).
    pub samplers: Vec<SamplerDesc>,
    pub words: Vec<u32>,
}

fn encode_sampler(d: &SamplerDesc, b: &mut Vec<u8>) {
    b.extend_from_slice(&d.address);
    b.extend_from_slice(&[
        d.mag_filter,
        d.min_filter,
        d.mip_filter,
        d.aniso_log2,
        d.compare,
        d.reduction,
        d.border,
        u8::from(d.depth),
    ]);
    b.extend_from_slice(&d.lod_bias.to_le_bytes());
    b.extend_from_slice(&d.min_lod.to_le_bytes());
    b.extend_from_slice(&d.max_lod.to_le_bytes());
}

fn decode_sampler(b: &[u8]) -> SamplerDesc {
    SamplerDesc {
        address: [b[0], b[1], b[2]],
        mag_filter: b[3],
        min_filter: b[4],
        mip_filter: b[5],
        aniso_log2: b[6],
        compare: b[7],
        reduction: b[8],
        border: b[9],
        depth: b[10] != 0,
        lod_bias: i16::from_le_bytes([b[11], b[12]]),
        min_lod: u16::from_le_bytes([b[13], b[14]]),
        max_lod: u16::from_le_bytes([b[15], b[16]]),
    }
}

pub fn encode_request(r: &Request) -> Vec<u8> {
    let mut b = Vec::with_capacity(24 + r.words.len() * 4);
    let mut w32 = |v: u32| b.extend_from_slice(&v.to_le_bytes());
    w32(MAGIC);
    w32(VERSION);
    w32(r.vendor);
    w32(r.required);
    w32(r.full as u32);
    w32(r.words.len() as u32);
    w32(r.samplers.len() as u32);
    for s in &r.samplers {
        encode_sampler(s, &mut b);
    }
    for w in &r.words {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b
}

pub fn decode_request(b: &[u8]) -> Result<Request, String> {
    let r32 = |at: usize| -> Result<u32, String> {
        b.get(at..at + 4)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            .ok_or_else(|| "short request".to_string())
    };
    if r32(0)? != MAGIC {
        return Err("bad magic".into());
    }
    if r32(4)? != VERSION {
        return Err("bad version".into());
    }
    let vendor = r32(8)?;
    let required = r32(12)?;
    let full = r32(16)? != 0;
    let n = r32(20)? as usize;
    let ns = r32(24)? as usize;
    let rest = b.get(28..).ok_or_else(|| "short samplers".to_string())?;
    if rest.len() / SAMPLER_BYTES < ns {
        return Err("short samplers".into());
    }
    let (sampler_bytes, body) = rest.split_at(ns * SAMPLER_BYTES);
    let samplers = sampler_bytes
        .chunks_exact(SAMPLER_BYTES)
        .map(decode_sampler)
        .collect();
    if body.len() / 4 < n {
        return Err("short words".into());
    }
    let words = body[..n * 4]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(Request {
        vendor,
        required,
        full,
        samplers,
        words,
    })
}

fn encode_response(status: u32, blob: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(16 + blob.len());
    b.extend_from_slice(&MAGIC.to_le_bytes());
    b.extend_from_slice(&status.to_le_bytes());
    b.extend_from_slice(&(blob.len() as u64).to_le_bytes());
    b.extend_from_slice(blob);
    b
}

fn decode_response(b: &[u8]) -> Result<Vec<u8>, String> {
    let r32 = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    if b.len() < 16 || r32(0) != MAGIC {
        return Err("bad response header".into());
    }
    if r32(4) != 0 {
        return Err(format!("helper status {}", r32(4)));
    }
    let n = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
    if b.len() - 16 < n {
        return Err("short blob".into());
    }
    Ok(b[16..16 + n].to_vec())
}

/// How the child is reached: an explicit binary, the sibling `nativ64-compile-helper`, or
/// the current executable in `--nativ64-compile-helper` mode.
enum Child {
    Bin(PathBuf),
    SameExe,
}

/// The `nativ64-compile-helper` binary next to the current executable (walking up a few
/// directories: test binaries live under `target/debug/build/<pkg>/<hash>/`).
pub fn helper_bin_path() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let mut dir = exe.parent()?;
    for _ in 0..6 {
        let c = dir.join("nativ64-compile-helper");
        if c.is_file() {
            return Some(c);
        }
        dir = dir.parent()?;
    }
    None
}

fn child() -> Option<Child> {
    if let Some(p) = std::env::var_os("NATIV64_COMPILE_HELPER_BIN") {
        let p = PathBuf::from(p);
        return p.is_file().then_some(Child::Bin(p));
    }
    if let Some(c) = helper_bin_path() {
        return Some(Child::Bin(c));
    }
    Some(Child::SameExe)
}

/// How many helper children may run at once (`NATIV64_HELPER_CHILDREN`, default 1): a
/// child's peak RSS measured on nativbox is ~8.7 GB (a 250k-word module's NVVM compile), and
/// the run's memory cap (10G) counts the children too — three at once OOM-killed the run,
/// so under that cap only one child fits next to the parent (~3.3 GB anon).
fn child_slots() -> &'static (std::sync::Mutex<usize>, std::sync::Condvar) {
    static S: std::sync::OnceLock<(std::sync::Mutex<usize>, std::sync::Condvar)> =
        std::sync::OnceLock::new();
    S.get_or_init(|| {
        let limit = std::env::var("NATIV64_HELPER_CHILDREN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1)
            .max(1);
        (std::sync::Mutex::new(limit), std::sync::Condvar::new())
    })
}

struct ChildSlot;

impl ChildSlot {
    fn take() -> ChildSlot {
        let (lock, wake) = child_slots();
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *g == 0 {
            g = wake.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        *g -= 1;
        ChildSlot
    }
}

impl Drop for ChildSlot {
    fn drop(&mut self) {
        let (lock, wake) = child_slots();
        *lock.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        wake.notify_one();
    }
}

/// Compiles `words` in a child process and returns its pipeline cache blob with the child's
/// peak resident memory (KiB, from `wait4`'s `ru_maxrss`): the child's compiler memory dies
/// with it, and the peak tells how many children the box can run at once.
pub fn compile_blob(
    vendor: u32,
    words: &[u32],
    required: u32,
    full: bool,
    samplers: &[SamplerDesc],
) -> Option<(Vec<u8>, i64)> {
    let _slot = ChildSlot::take();
    let req = encode_request(&Request {
        vendor,
        required,
        full,
        samplers: samplers.to_vec(),
        words: words.to_vec(),
    });
    let mut cmd = match child()? {
        Child::Bin(p) => Command::new(p),
        Child::SameExe => {
            let exe = std::env::current_exe().ok()?;
            let mut c = Command::new(exe);
            c.arg("--nativ64-compile-helper");
            c
        }
    };
    let debug = std::env::var_os("NATIV64_COMPILE_HELPER_DEBUG").is_some();
    let mut ch = match cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(if debug { Stdio::inherit() } else { Stdio::null() })
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            if debug {
                eprintln!("nativ64-compile-helper: spawn: {e}");
            }
            return None;
        }
    };
    {
        let mut stdin = ch.stdin.take()?;
        let _ = stdin.write_all(&req);
    } // stdin closed: end of request
    let mut out = Vec::new();
    ch.stdout.take()?.read_to_end(&mut out).ok()?;
    // reaped by hand for the rusage: the child's peak RSS
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    let mut st: libc::c_int = 0;
    let pid = ch.id() as i32;
    if unsafe { libc::wait4(pid, &mut st, 0, &mut ru) } != pid {
        return None;
    }
    let ok = libc::WIFEXITED(st) && libc::WEXITSTATUS(st) == 0;
    if debug {
        eprintln!(
            "nativ64-compile-helper: child status {st}, {} bytes out, peak RSS {} MiB",
            out.len(),
            ru.ru_maxrss >> 10
        );
    }
    if !ok {
        return None;
    }
    decode_response(&out).ok().map(|b| (b, ru.ru_maxrss))
}

/// Whether the device has `pipelineCreationCacheControl`: without it a cache hit cannot be
/// told from a compile.
static CACHE_CONTROL: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_cache_control(on: bool) {
    CACHE_CONTROL.store(on, Ordering::Relaxed);
}

/// `vkMergePipelineCaches` wants its destination externally synchronised.
static MERGE: Mutex<()> = Mutex::new(());

/// The compute pipeline of a request in the parent: its device, cache, layout and stage.
pub struct Stage<'a> {
    pub device: &'a ash::Device,
    /// The persistent cache (null: the device has none).
    pub cache: vk::PipelineCache,
    pub layout: vk::PipelineLayout,
    pub words: &'a [u32],
    pub required: u32,
    pub full: bool,
}

impl Stage<'_> {
    fn create(
        &self,
        cache: vk::PipelineCache,
        flags: vk::PipelineCreateFlags,
    ) -> Result<vk::Pipeline, vk::Result> {
        // SAFETY: the device, cache and layout are the caller's live ones; the module is
        // destroyed before returning.
        unsafe {
            let module = self.device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(self.words),
                None,
            )?;
            let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(self.required);
            let mut stage_info = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            if self.full {
                stage_info =
                    stage_info.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
            if self.required != 0 {
                stage_info = stage_info.push_next(&mut size);
            }
            let info = vk::ComputePipelineCreateInfo::default()
                .flags(flags)
                .stage(stage_info)
                .layout(self.layout);
            let made = self.device.create_compute_pipelines(cache, &[info], None);
            self.device.destroy_shader_module(module, None);
            made.map(|p| p[0]).map_err(|(_, e)| e)
        }
    }

    /// The pipeline if `cache` holds it: never compiles (`None` on a miss, or when a miss
    /// cannot be told from a hit).
    fn hit(&self, cache: vk::PipelineCache) -> Option<vk::Pipeline> {
        if cache == vk::PipelineCache::null() || !CACHE_CONTROL.load(Ordering::Relaxed) {
            return None;
        }
        self.create(
            cache,
            vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
        )
        .ok()
    }

    /// The pipeline if the persistent cache holds it, without compiling.
    pub fn cached(&self) -> Option<vk::Pipeline> {
        self.hit(self.cache)
    }

    /// Re-creates the pipeline from the child's cache blob. The blob is first merged into the
    /// persistent cache, so that it reaches the cache file and a later run finds the pipeline
    /// there. The flag tells whether the creation was a verified cache hit; otherwise the
    /// driver may have compiled it here.
    pub fn from_blob(&self, blob: &[u8]) -> Result<(vk::Pipeline, bool), String> {
        // SAFETY: a live device; the cache made here is destroyed below.
        let child_cache = unsafe {
            self.device.create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(blob),
                None,
            )
        }
        .map_err(|e| format!("vkCreatePipelineCache: {e}"))?;
        let mut cache = child_cache;
        let mut merged = Ok(());
        if self.cache != vk::PipelineCache::null() {
            let _one = MERGE.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: two caches of this device.
            merged = unsafe {
                self.device
                    .merge_pipeline_caches(self.cache, &[child_cache])
            };
            cache = self.cache;
        }
        let made = match merged {
            Err(e) => Err(format!("vkMergePipelineCaches: {e}")),
            Ok(()) => match self.hit(cache) {
                Some(p) => Ok((p, true)),
                None => self
                    .create(cache, vk::PipelineCreateFlags::empty())
                    .map(|p| (p, false))
                    .map_err(|e| format!("vkCreateComputePipelines: {e}")),
            },
        };
        // SAFETY: made above, no longer used.
        unsafe { self.device.destroy_pipeline_cache(child_cache, None) };
        made
    }
}

/// The child's entry point: read one request from stdin, compile it, write the cache blob.
/// The device is opened exactly like the parent's (`Gpu::open`): same extensions and
/// features, so the module compiles the same way (a bare device segfaults RADV).
pub fn main() -> i32 {
    let mut req = Vec::new();
    if std::io::stdin().read_to_end(&mut req).is_err() {
        return 2;
    }
    let r = match decode_request(&req) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("nativ64-compile-helper: bad request: {e}");
            return 2;
        }
    };
    let fail = |code: i32, why: &str| -> i32 {
        eprintln!("nativ64-compile-helper: {why}");
        let _ = std::io::stdout().write_all(&encode_response(1, &[]));
        code
    };
    let gpu = match crate::backend::vk::Gpu::open() {
        Ok(g) => g,
        Err(e) => return fail(3, &e.to_string()),
    };
    let dev = gpu.device().clone();
    let blob = unsafe {
        let cache = match dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) {
            Ok(c) => c,
            Err(_) => return fail(4, "vk create"),
        };
        let module = match dev.create_shader_module(
            &vk::ShaderModuleCreateInfo::default().code(&r.words),
            None,
        ) {
            Ok(m) => m,
            Err(_) => return fail(4, "vk create"),
        };
        // the parent's layout (set 0, the static samplers' set 1, push bytes): a module that
        // declares descriptors crashes RADV when made with an empty layout, and another
        // layout than the parent's is another cache key
        let mut bindless = match crate::backend::vk::bindless::Bindless::new(&gpu) {
            Ok(b) => b,
            Err(_) => return fail(4, "bindless layout"),
        };
        let mut sampler_cache = crate::backend::vk::sampler::SamplerCache::new(&gpu);
        let layout = match bindless.layouts(&r.samplers, &mut sampler_cache) {
            Ok(l) => l.layout,
            Err(e) => return fail(4, &e),
        };
        let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(r.required);
        let mut stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        if r.full {
            stage_info =
                stage_info.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }
        if r.required != 0 {
            stage_info = stage_info.push_next(&mut size);
        }
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(layout);
        let made = dev.create_compute_pipelines(cache, &[info], None);
        drop(bindless); // owns the layout
        dev.destroy_shader_module(module, None);
        match made {
            Ok(p) => {
                dev.destroy_pipeline(p[0], None);
                let mut n = 0usize;
                let _ = (dev.fp_v1_0().get_pipeline_cache_data)(
                    dev.handle(),
                    cache,
                    &mut n,
                    std::ptr::null_mut(),
                );
                let mut data = vec![0u8; n];
                let _ = (dev.fp_v1_0().get_pipeline_cache_data)(
                    dev.handle(),
                    cache,
                    &mut n,
                    data.as_mut_ptr() as *mut _,
                );
                data.truncate(n);
                dev.destroy_pipeline_cache(cache, None);
                data
            }
            Err(_) => return fail(5, "vkCreateComputePipelines"),
        }
    };
    let _ = std::io::stdout().write_all(&encode_response(0, &blob));
    let _ = std::io::stdout().flush();
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_request_survives_a_round_trip() {
        let r = Request {
            vendor: 0x10DE,
            required: 64,
            full: true,
            samplers: vec![SamplerDesc {
                address: [1, 2, 6],
                mag_filter: 1,
                min_filter: 3,
                mip_filter: 2,
                aniso_log2: 4,
                compare: 5,
                reduction: 1,
                lod_bias: -300,
                min_lod: 7,
                max_lod: 4095,
                border: 2,
                depth: true,
            }],
            words: vec![0x0723_0203, 42, u32::MAX],
        };
        let back = decode_request(&encode_request(&r)).unwrap();
        assert_eq!(back.vendor, 0x10DE);
        assert_eq!(back.required, 64);
        assert!(back.full);
        assert_eq!(back.words, r.words);
        assert_eq!(back.samplers, r.samplers);
    }

    #[test]
    fn a_bad_request_is_refused() {
        assert!(decode_request(&[]).is_err());
        assert!(decode_request(&encode_request(&Request {
            vendor: 0,
            required: 0,
            full: false,
            samplers: Vec::new(),
            words: vec![1],
        })[..20])
            .is_err());
    }

    #[test]
    fn the_response_survives_a_round_trip() {
        let blob = vec![9u8; 1384];
        let back = decode_response(&encode_response(0, &blob)).unwrap();
        assert_eq!(back, blob);
        assert!(decode_response(&encode_response(7, &[])).is_err());
        assert!(decode_response(&[]).is_err());
    }
}
