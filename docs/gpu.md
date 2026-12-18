# nativ64-gpu: the graphics side

`crates/nativ64-gpu` holds the graphics modules a title imports (Xbox Direct3D 12, XMem
graphics memory, DirectStorage, later `xg_xs`), apart from `crates/nativ64`, which stays host
APIs only (libc as its only dependency).

## Reported run status

Not playable yet. On an RTX 2070 the run boots and reaches its first 3D frames, whose final
image is not correct yet. A crash ends long runs: the title's own hang watchdog
fires when its main thread stalls for 30 s (under investigation). Speed is a blocker.
`spirv-val` validity of the shaders is not proof of correct rendering.

At 1080p, the goal is under 10 GB RAM and 4 GB VRAM; runs are capped at 10 GB of RAM. The
virtual console memory allowance and the backend's image/import caps described below are
separate limits, not total process or device memory measurements.

## Role

- Same registry type as the library: exports are `nativ64::Export` values declared with
  `nativ64::win32!` (one `module "name";` per file), listed in `TABLES`, found with
  `nativ64_gpu::lookup(module, name)`.
- The loader binds each import through `nativ64::lookup` first, then `nativ64_gpu::lookup`;
  what neither knows gets a trap stub.

## What exists

- `d3d12/object.rs`: private data is stored by object address and GUID, then removed on the
  last `Release`, before the object's data destructor runs. Objects that never stored private
  data skip the map lock on release; clearing reused addresses remains a safety net.
- `d3d12_xs`: `D3D12ConfigureVirtualMemoryX` (E_INVALIDARG on null, else the out range is all
  of user space, `0x10000..0x7fff_fffe_ffff`: GPU addresses are CPU addresses).
- `d3d12_xs`: `D3D12XboxCreateDevice` (`d3d12/device.rs`): version 0x00020004 only
  (else DXGI_ERROR_UNSUPPORTED), IID of ID3D12Device or any level, E_NOINTERFACE otherwise. One
  device per process (later calls AddRef the same one). Object 0x58 bytes with the out-of-line
  flag at +0x18 = 1; table of 160 slots, only IUnknown filled, every other slot a trap.
- `d3d12/rootsig.rs`, `d3d12/blob.rs`: `D3D12SerializeVersionedRootSignature` (1.0, 1.1, 1.2) and
  `D3D12SerializeRootSignature` (1.0 desc, serialized as 1.0 or 1.1) return an `ID3DBlob`
  (plain COM object) holding a DXBC container with one `RTS0` chunk; `deserialize` reads it back
  to a `RootSignature` model for `CreateRootSignature`. The DXBC checksum is written (modified
  MD5), not verified on read. Null desc is E_INVALIDARG, null blob out E_POINTER, bad version or
  parameter type E_INVALIDARG plus a text error blob.
- `d3d12/rootobj.rs`: `CreateRootSignature` (device slot 16): the blob is parsed with `deserialize`
  (DXBC with an `RTS0` chunk, other chunks skipped); the model is kept in the object (`+0x10`) for
  later `Set*RootSignature`. Null or empty blob and non-DXBC garbage are E_INVALIDARG; no methods
  of its own beyond `ID3D12DeviceChild`'s.
- `d3d12/pipeline.rs`: `CreateGraphicsPipelineState` (10), `CreateComputePipelineState` (11),
  `CreateComputePipelineStateX` (62, extensions ignored) and `CreatePipelineState` from a stream (86;
  console numbering, mesh 24 and amplification 23). The object keeps copies of each stage's
  bytecode, a clone of the root signature model, and for graphics the target/depth formats,
  topology type, sample description, deep-copied input layout and the raw description or stream.
  Nothing is compiled (G4). Null description, compute without code, unknown or overrunning stream
  subobject (logged) are E_INVALIDARG; null `out` is S_FALSE.
- `d3d12/pipeline.rs` (console extras): `DeserializeGraphicsPipelineStateX` / `DeserializeComputePipelineStateX` (57, 67: `*out` cleared, E_NOTIMPL, warns once), `SerializePipelineStateX` (56, 66: E_ACCESSDENIED), `SetDebugFlagsX` (52: S_OK). On the pipeline object, slot 11 (a blob the upscaler DLL reads a memory need from): `*out` cleared, E_NOTIMPL, which the DLL accepts.
- `d3d12/query.rs`: `CreateQueryHeap` (slot 39): keeps the description only; no results yet.
- `d3d12/descriptor.rs`: `CreateSamplerX` (slot 61, `+0x1e8`) records the console's 27-word sampler as
  `View::ConsoleSampler`.
- `d3d12/deserializer.rs`: `D3D12CreateRootSignatureDeserializer` (`d3d12_xs` export): the
  version 1.0 description of a blob, for the upscaler DLL.
- `d3d12/footprint.rs`: `GetCopyableFootprints` (slot 38) with the PC rules (row pitch 256,
  placement 512, last row unpadded; depth and stencil planes copy as typeless colour).
- `d3d12/resource.rs`: `RegisterPagePoolX` / `UnregisterPagePoolX` (slots 74, 75): pools kept as
  `(address, pages)` behind a handle (index + 1); unaligned address, zero pages or null out are
  E_INVALIDARG; nothing reads them yet.
- `xg_xs.rs`, `texture/tile.rs`: `XGSuggestSwizzleMode` and `XGCreateTextureComputer` with the
  computer object (slots 0-12, no QI; 7, 11, 12 answer E_NOTIMPL), plus `tile`/`detile` of one
  subresource (round-trip tested over all modes); next stop: device slot 67
  (`DeserializeComputePipelineStateX`).
- `d3d12/signature.rs`: `CreateCommandSignature` (slot 41): stride and argument descriptions copied;
  the root signature is not kept.
- `d3d12/resource.rs`: `CreateCommittedResource` (slot 27; also slot 76, `+0x260`,
  `CreateCommittedResourceX`, which the AMD upscaler DLL calls: same arguments, the console options
  after the description are not read) and `CreateCommittedResource3` (slot 127,
  `+0x3f8`): zeroed memory sized and aligned by the console layout, taken from the host
  reservation table (2^32..2^40) so its address is the GPU address; freed with the resource.
  Heap properties and clear value are not kept; a size error is E_INVALIDARG.
- `backend/vk` (no D3D12 yet): `Gpu::open()` loads Vulkan at run time (ash, no link-time
  dependency), picks discrete > integrated > CPU (`NATIV64_GPU=<index|name part>` overrides;
  needs 1.2, `VK_EXT_external_memory_host`, device address, timeline semaphores), one queue
  behind a mutex, `submit_once`. `import_host(ptr, len)` binds a buffer to caller pages (zero
  copy, alignment checked); `clear_and_read` proves the read-back. `NATIV64_VK_VALIDATION=1`
  enables the validation layer. Tests skip without a device.
- `wsi/wayland.rs`: `WaylandBackend` (a `WindowBackend`): one `xdg_toplevel` per HWND, connected
  at `new()` (an error without a compositor), globals bound at the first `on_create`.
  `poll_events` is non-blocking and maps configure to `WM_SIZE`, close to `WM_CLOSE`, the
  activated state to `WM_ACTIVATE`; no input yet. `nativ64::windowing` gains `RawSurface`,
  `WindowBackend::surface` / `client_size` and `window_surface` / `window_client_size`.
  `nativ64-run` installs it when `WAYLAND_DISPLAY` is set (`NATIV64_WINDOW=headless` opts out).
  Its Wayland app_id is `nativ64`, or `NATIV64_APP_ID` (a rule per parallel run).
- `backend/vk/swapchain.rs`: `Gpu::create_swapchain(RawSurface, size)` (instance gets
  `VK_KHR_surface` + `VK_KHR_wayland_surface`, device `VK_KHR_swapchain`, when offered; headless
  `Gpu::open` is unchanged). FIFO, two frames in flight, rebuilt on resize / out-of-date /
  suboptimal; `present_clear(rgba)`. `nativ64-vkdemo [--frames N]` runs it through the windowing
  API with a cycling colour.
- `xmem`: `XMemVirtualAlloc` (placement by XMem flags: 32-bit below 4 GiB, else 4 GiB up to
  2^40..2^46; 2 MiB alignment; reserve then commit), `XMemAllocDefault`, `XMemFreeDefault`,
  `XMemAlloc`, `XMemFree` (call the title's `__XMemAllocationHooks__` export when it has one;
  the default allocator puts the GPU class 0x8000 in graphics memory, 64 KiB aligned; committed
  resources allocate through it, as on console, so the title's GPU pools see them),
  `XMemIsToolsMemAvailable`, `XMemAllocatePhysicalPages` (`(attributes, SIZE_T *count, ULONG_PTR
  *pages) -> BOOL`, 64 KiB pages: page numbers are slots of a sparse memfd pool, all or none,
  `count` reset to 0 on failure; mapping them into an address is not done yet). Model in the
  module header.
- `xcrdapi`: DirectStorage (`DStorageGetFactory`; factory, file, queue, status array as COM
  objects). Uncompressed memory/file to memory requests, run synchronously at `Submit`; errors
  in the queue's error record and event. TODO: zlib/BCPack, page and GPU destinations, fence
  signalling (recorded only). Details in the module header.
- Free paths to the host (what returns memory, what keeps it): `XMemFreePhysicalPages` punches the
  memfd range out (`FALLOC_FL_PUNCH_HOLE`), remaps the freed slot's views as private anonymous zeros
  (a view left on the file would fault the page back in) and records a change; unmapping or
  `MEM_RELEASE` of a view never frees the slot (only the title's `XMemFreePhysicalPages` does, as on
  the console). `MEM_DECOMMIT`/`MEM_RELEASE` are `mmap(PROT_NONE)`/`munmap`. The CRT heap and the
  default `XMemAlloc` are glibc: thresholds are fixed (`xmem::return_big_blocks_to_the_host`) so
  blocks of 1 MiB or more are `munmap`ped by `free`. The GPU keeps host-pointer imports
  (`gpumem.rs`: dropped on a recorded change, after 300 idle submissions, or LRU past `IMPORT_CAP`, 2 GiB, counting only imports not used in the last two submissions: a lower cap churned dozens of imports and view records per frame) and
  placed images (dropped when memory under them changes). **RADV limit**: it refuses host-pointer
  import (`vkAllocateMemory`) of shared memfd memory, which is what pool memory (`XMemMapPhysicalPages`)
  is: the import fails, is logged once (`RADV refuses host-pointer import of shared memfd memory`) and
  remembered per range until memory there changes, and a draw reading pool memory is skipped. NVIDIA
  imports it. The two pool import tests (`gpumem.rs`) print `SKIPPED` there; a fallback is not
  designed here. Device addresses on RADV are canonical upper-half (`0xffff_8000_0000_0000` and up):
  `address_fits` accepts them, shaders sign-extend 48-bit bases (`docs/shaders.md`). A host-pointer
  import must also lie in one kernel mapping: a range over two (ordinary memory next to the
  pool's dma-buf views, or two anonymous mappings) is refused with `ERROR_UNKNOWN`; the
  boundaries in a refused range are learnt from `/proc/self/maps` and windows stop at them
  (`gpumem.rs`, `cuts`). An access that itself spans two mappings is still not translated. The memory line (every 600 frames) ends
  with `host: anon .. (trim freed ..), shmem .., xmem pages .., xmem file ..`: `xmem file` above
  `xmem pages` means freed pages stayed in the file.
- Placed views over GPU-written memory: a GPU write stays in its resource's image and never reaches title
  memory. A placed view therefore reads the image the GPU took last at its address when shape and texel size agree
  (the title writes a texture as `R32_UINT` and reads it as `R9G9B9E5`), through a view in its own format;
  no copy. Title memory that changes afterwards wins. Partial overlaps and other shapes are not merged.
- Lifetime of images (`d3d12/resource.rs`, `backend/vk/textures.rs`, `draw.rs`): releasing a
  resource clears its vtable word (`desc_of` / `info_of` refuse it) and queues its address
  (`take_released`). Each `execute` drains the queue first: the image and its cached views go,
  the registry entries that named it are classified again (a hole, or a texture when a new
  resource sits at the same address; `TexState::by_res` gives the indices) and their descriptors
  are written again.
- Image memory budget (`Gpu::image_budget`): 3 GiB, or `NATIV64_VRAM_BUDGET=<MiB>`, never more
  than 80% of the device-local heap (`device_budget`). Only the textures a draw's or
  dispatch's root tables reach are wanted: they get an image, and when there is no room,
  host-owned images (not GPU written) used neither by the current submission nor earlier in
  the current frame (or not for 256 submissions, when nothing is presented) are destroyed,
  least recently used first (placed images included); they are made and uploaded again at next
  use. A texture that still finds no room reads zero; an image the GPU writes may pass the
  budget up to `device_budget`. With [lazy residency enabled](#texture-residency-opt-in), what
  a shader that indexes the whole heap samples is reported by the GPU (`feedback.rs`: the
  shader records the registry indices it samples, the host reads them after the submission);
  those sampled in the last `KEEP` (4) frames are wanted
  like the textures of a root table, so they are made within the budget and evicted least
  recently used. A texture not resident when first sampled reads the grey hole for that frame.
  A replay, which sees one frame, or a live run without the opt-in makes what such a shader
  could read once a frame in the room left under 7/8 of the budget, 32 MiB of uploads a round
  (`fill_extras`); it
  evicts nothing and is the first to go. The root block arena is kept across submissions, made in `DrawState::begin`
  before any image, and doubled (or sized to the need if larger) when a submission has more draws.
  `ReplayStats` counts images and placed images alive with their bytes, released and evictions,
  printed every 600 frames and with `NATIV64_PROFILE`.
  `NATIV64_GPU_BACKEND=vulkan` runs Vulkan headless with no dump directory, to measure memory
  without the dump readbacks.

  **Pool in device memory (RADV).** A driver that pins anonymous memory only (RADV) refuses to
  import the `MAP_SHARED` views of the memfd pool, so there the pool is made of 256 MiB chunks
  of host-visible, cached device memory (`backend/vk/pool.rs`), each exported as a dma-buf: a
  view of a slot is `mmap(MAP_SHARED | MAP_FIXED)` of that fd at the slot's offset, and the GPU
  reaches it at `chunk address + slot offset` with no import (`GpuMemory::import_pool`, a "span"
  of consecutive slots of one chunk; `xmem::pool_span`). Chosen once, at the first physical page
  allocation, which may come before the window exists (so the device is opened then, unless
  `NATIV64_GPU_BACKEND=null`): when the device refuses shared imports
  (`Gpu::imports_shared_memory`), or `NATIV64_XMEM_POOL=vulkan`; `memfd` forces the file. The
  choice and its reason are logged once. The chunks are system memory (not VRAM) and count in
  the RAM budget. Slots are handed out best fit in runs so that a buffer over several pages is
  one device range. A freed slot is quarantined for two GPU syncs (commands recorded before the
  free may still touch it), then zeroed and reusable. Slot numbers are the title's page handles,
  so slots cannot be moved to defragment: the pool adds a chunk only when no free run holds a
  request and the chunks hold less than the slots in use plus one chunk of slack (at most 32
  chunks), else it takes the longest free runs; chunks wholly free for 32 syncs go back to the
  system (one spare stays).

  A range whose pages are not consecutive slots of one chunk (buffers over several allocations,
  past 256 MiB, or with an unmapped page inside) is reached through a **sparse buffer** of its
  own (`Gpu::sparse_pool_buffer`, `SparseBuffer`), its 64 KiB pages bound to the chunk memory
  (`vkQueueBindSparse` on a sparse-capable queue, a separate family on RADV, waited on): one
  device range, no copy and no extra memory, and a write by the GPU lands in the guest views.
  Unmapped pages inside read as zeros. Sparse buffers share the driver's 4 GiB of sparse address
  space: `SPARSE_CAP` (1 GiB) of them are kept, the oldest give way. Without sparse support the
  range does not translate (logged, the draw is skipped; `NATIV64_XMEM_SPARSE=0` forces that). Limits: the write watch cannot
  register a dma-buf mapping (`EINVAL`), so pool surfaces are hashed; there are no holes to skip.
  `gpumem` test `chunked_pool_end_to_end` covers it in a process of its own with
  `NATIV64_XMEM_POOL=vulkan` (skips where the dma-buf cannot be mapped at an offset: NVIDIA).

## What the title expects (facts reported by an independent implementation, to confirm on our run)

The executable imports from `d3d12_xs` only `D3D12XboxCreateDevice` and
`D3D12SerializeVersionedRootSignature` (plus `D3D12ConfigureVirtualMemoryX`); from `xg_xs`
`XGCreateTextureComputer` and `XGSuggestSwizzleMode`; `XboxBvhBuilder.dll` imports one more
`d3d12_xs` function. Everything else goes through objects.

- **The runtime is mostly inlined in the title.** The Xbox D3D12 headers compile most methods
  into the title: they write GPU packets straight into the command list's memory while its
  write pointer is below a limit, and read fields of the device object at fixed offsets. A
  device whose "out of line" flag is set, and command lists whose write pointer and limits are
  0, make every method fall back to a vtable call. That is how we see each command without
  parsing packets.
- **Objects are not plain COM.** Each is a `#[repr(C)]` struct whose first field is the vtable,
  followed by fields the inlined code reads (device: 0x58 bytes, with the out-of-line flags).
  The vtables are long (160 slots for the device and the command list) and follow the PC
  interfaces (IUnknown, ID3D12Object, ID3D12Device..Device8), then console-only slots: queue
  `PresentX` and `ExecuteCommandListsX`, device `CreateCommandQueueX`/`CreateCommandListX`,
  placed views from a GPU address, page pools, frame pacing (`SetFrameIntervalX`,
  `ScheduleFrameEventX`, `WaitFrameEventX`, statistics).
- **Slot layouts depend on the title's SDK.** One independent implementation carries two queue and two list layouts
  (one shifted by 2 slots). We only trust slot numbers that our own run confirms. Confirmed
  on our title: the device follows that implementation's layout (slot 48 = `CreateCommandQueueX`); the
  command list uses the "newer" layout (every slot from 59 on shifted by +2; syncs at +0x418
  and +0x420); the queue uses the same "newer" layout (every slot from 14 on is two later than the older SDK's; confirmed by slot 18 = `GetTimestampFrequency`, which only fits there).
- **Methods returning a struct take the hidden return pointer first** (`rcx`), `this` second
  (`rdx`), unlike MSVC on PC: seen with gdb on `GetCustomHeapProperties`. Check every other
  struct-returning method (`GetCPUDescriptorHandleForHeapStart`, `GetDesc`...) at a call site
  before writing it. `ID3D12Resource::GetDesc` is the exception seen so far: `this` first (`rcx`),
  buffer second (`rdx`), as its call site loads them.
- **`D3D12XboxCreateDevice(adapter, params, iid, out)`**: `params[0]` is the interface version
  (0x00020004 for the title that implementation follows), the rest (ring sizes, opt-outs) can be ignored at
  first; `iid` is one of ID3D12Device, Device1..Device8, Device11.
- **Memory is unified.** A resource's GPU address is its CPU address in memory the title got
  from `XMemAlloc`; descriptor heaps are title memory holding raw RDNA2 descriptors (32-byte
  views, 16-byte samplers) that the title may write or copy by itself; descriptor handles are
  addresses.
- **Shaders are DXBC containers** whose DXIL part carries Xbox additions: an `XDAT` table,
  options, and a zlib-compressed GFX10 (RDNA2 ISA) program. The DXIL bitcode may use
  console-only intrinsics, so the ISA is the input to translate. AMD publishes the RDNA2 ISA
  reference; it is our specification for the decoder.
- **Presentation** is `PresentX(planes, Plane *, params)` on a queue: a frame token and a list
  of resources per plane. Pacing is the title's frame-interval calls, the token being the frame
  number.

## Design

### Virtual console and output

`nativ64::output` owns the virtual display size (`NATIV64_OUTPUT=WxH`, default `1920x1080`)
and the console profile (`NATIV64_CONSOLE=x|s`, default `s`; the table of what each reports is
in [library.md](library.md)). Both profiles stay within the GFX10 console generation; reporting
Xbox One would select a different hardware/asset family. The
[public GDK device-type enum](https://learn.microsoft.com/en-us/gaming/gdk/docs/reference/system/xsystem/enums/xsystemdevicetype)
defines Lockhart as `6` and Anaconda as `7`. Device type can select assets/settings, as described in
[Intelligent Delivery](https://learn.microsoft.com/en-us/gaming/gdk/docs/features/common/packaging/intelligentdelivery-device).

Audit of the library, graphics device and loader (including `stubs.rs`):

| Path | Behaviour |
|---|---|
| Linked GDK `XSystemGetDeviceType` | Reads OEM `ConsoleMode` through registry imports. Previously the key was absent (PC according to the references); now returns REG_DWORD `0x60` (Series S) or `0x64` (Series X). |
| Direct `xgameruntime!XSystemGetDeviceType` | Returns `6` or `7` by profile, independently of initialization and output size. System provider slots 5-12 remain traps; console/sandbox IDs are not model selectors. |
| Runtime feature probe | `XGameRuntimeFeature::XDisplay` (4) remains true in the existing generic feature list. This advertises a runtime feature, not a display mode, GPU tier or HDR capability; its provider is still refused by `QueryApiImpl`. |
| D3D12 QI -> `IDXGIDevice` / 1 / 2 -> `GetAdapter` -> `EnumOutputs(0)` | One virtual adapter/output; other output indices return `DXGI_ERROR_NOT_FOUND`. Previously DXGI QI was refused. Objects are refcounted; the DXGI device retains its D3D12 device. |
| `IDXGIOutput::GetDisplayModeList` (8), `GetDisplayModeListX` (21) | One mode at the configured size, 60/1 Hz, progressive, unspecified scaling; X flags 0 (no VRR). SDR RGBA8/BGRA8 UNORM formats 28/87 only; unsupported formats have no modes. NULL descriptions query the count; short arrays return `DXGI_ERROR_MORE_DATA`. |
| `IDXGIOutput::GetDesc` | Desktop rectangle `(0, 0, W, H)` from the same configuration, attached, identity rotation. |
| `IDXGIAdapter::GetDesc`, `XMemGetWorkingSetStatistics` | The profile's memory split. Series S: one standard pool of 7776 MiB, no GPU-optimal pool. Series X: 10240 MiB GPU-optimal plus 3584 MiB standard. XMem reports process RSS as usage and subtracts transferred memory from its title limit. DXGI reports the GPU-optimal pool as dedicated video memory and the standard pool as shared memory. |
| Host system information | `GlobalMemoryStatusEx` caps physical/available RAM to the profile's title memory and host capacity; swap and virtual address space retain their host meaning. `GetSystemInfo` / `GetNativeSystemInfo` and processor-topology queries expose host CPU/affinity/page sizes, not a console model or screen size. |
| GPU capabilities | No successful `CheckFeatureSupport` / GPU-CU / shader-tier query exists: device slot 13 remains a trap. Heap properties report coherent unified L0 memory; descriptor sizes and frame pacing do not select a resolution. Vulkan capabilities describe the host internally and are not forwarded as a console tier. |
| Other display/system APIs | No `XDisplay*`, video-output enumeration, `QueryDisplayConfig`, `EnumDisplaySettings*`, `GetSystemMetrics` or DXGI factory/swapchain exports exist. Unresolved imports still abort in the loader, never silently claim 4K. |
| `PresentX` / Vulkan swapchain | Present planes and resource descriptions are inputs chosen by the title. The logged size is the source resource's real size; no resource, viewport or source rectangle is resized by this policy. Vulkan blits it to the compositor's client size, constrained by surface capabilities. Downscaling here alone would not reduce internal target allocations. |
| Texture addressing | XOR modes use the profile's equations (Series S: 8 pipes, 4 packers; Series X: 32 and 8), consistent with the reported device type, independently of output size. |

Resolution choices therefore start with the console identity and, for titles that query the
display, the output modes. The title retains control of its resources and internal scaling;
a mode list is not an allocation cap. This change does not establish measured RAM/VRAM use.
The manager's title run must check the registry import trace, actual `PresentX` dimensions,
internal targets and RSS/pins/VRAM against the 10 GB / 4 GB limits. Use
`NATIV64_TRACE_FILTER=RegOpenKey,RegQueryValue,RegGetValue` with `nativ64-run --trace-imports`
to identify the linked-thunk path; trace output is local only and must be sanitized before sharing.

Facts only, no reference code copied; they come from independent implementations and are
unverified. One documents the linked registry thunk (`0x60` Series S, `0x64` Series X, absent
PC), the console mode layout/slot (fixed 4K60 advertised), the Series X 10 GiB + 3.5 GiB split
and the conservative 7776 MiB Series S allowance. A second agrees on the model mapping and
offers Series S/X, and exposes the host adapter. A third supports the same registry mapping
when overridden, while its direct runtime query defaults to PC. None proves which path this particular
title takes without a run. Microsoft's
[Simple120Hz sample](https://github.com/microsoft/Xbox-GDK-Samples/blob/main/Samples/Graphics/Simple120Hz/Simple120Hz.cpp)
shows the device-to-output query chain and `DXGIXBOX_MODE_DESC`; the
[DXGI mode-list contract](https://learn.microsoft.com/en-us/windows/win32/api/dxgi/nf-dxgi-idxgioutput-getdisplaymodelist),
[output description](https://learn.microsoft.com/en-us/windows/win32/api/dxgi/ns-dxgi-dxgi_output_desc)
and [adapter description](https://learn.microsoft.com/en-us/windows/win32/api/dxgi/ns-dxgi-dxgi_adapter_desc)
define the other layouts and buffer protocol. The
[runtime feature enum](https://learn.microsoft.com/en-us/gaming/gdk/docs/reference/system/xgameruntimefeature/enums/xgameruntimefeature)
distinguishes the generic XDisplay availability flag from output modes.

### Principles

- Own code, clean licences: Vulkan through `ash` (MIT/Apache, bindings only), Wayland through
  `wayland-client` + `wayland-protocols` (MIT), zlib through `miniz_oxide`. No vkd3d,
  dxil-spirv, DXVK, Mesa code. Independent implementations are read for facts (offsets, slot meanings, formats),
  never copied.
- **Unknown slot = stop, like an unresolved import.** Every slot of every table starts as a
  trap that prints `nativ64: unimplemented ID3D12Device slot 12 (+0x60)` and aborts. The loop
  stays run → implement the slot that stopped → rerun, one Sonnet agent per round.
- **Record, then replay.** Object methods record into our own command stream (a Rust enum per
  command, with resolved resources); a backend replays it at `ExecuteCommandLists[X]`. The
  object model is then testable without a GPU, and the Vulkan part is a consumer of plain data.

### Layers and modules (in `crates/nativ64-gpu/src`)

| Module | Content |
|---|---|
| `xobj.rs` | Object header (vtable pointer, refcount, then the fields the inlined code reads), `SlotTable<N>` built at compile time with one trap per slot (each knows its interface name and index), `QueryInterface` against an IID list. Not `nativ64::com::ComObject`, whose layout is ours, not the console's. |
| `d3d12/device.rs` | `D3D12XboxCreateDevice` (version check, IID check, one device per process), the device table. |
| `d3d12/queue.rs`, `list.rs`, `allocator.rs` | Queues, command lists (write pointer and limits 0, methods push `Command`s), allocators. |
| `d3d12/resource.rs`, `heap.rs` | Committed/placed resources: description, GPU address (title memory), state. |
| `d3d12/descriptor.rs` | Descriptor heaps in title memory; RTV/DSV in our own 128-byte format; RDNA2 view and sampler descriptors decoded at replay into `ViewKey`s. |
| `d3d12/fence.rs` | Fences: value in title-visible memory if the inlined code reads it (to check), else in the object; events signalled by the backend. |
| `d3d12/pipeline.rs`, `signature.rs` | Pipelines and root signatures keep their blobs; translation happens at first use. `D3D12SerializeVersionedRootSignature` is our own serializer (format is the public D3D12 one). |
| `d3d12/present.rs` | `PresentX` and frame pacing (software clock on the frame interval). |
| `backend/mod.rs` | `trait Backend`: `execute(&[CommandStream])`, `present(resource, hwnd)`, `signal(fence, value)`. `NullBackend` (records, completes at once) is the default until Vulkan works, and stays for tests. |
| `backend/vk/` | Vulkan backend: instance and device choice, memory, images, replay, swapchain. |
| `wsi/wayland.rs` | `WindowBackend` (from `nativ64::windowing`) over Wayland: `xdg_toplevel` per HWND, input/resize/close turned into `Msg`s in `poll_events`. |

`nativ64::windowing::WindowBackend` gains one method, `surface(hwnd) -> Option<RawSurface>`
(`RawSurface::Wayland { display, surface }`, raw pointers), so the Vulkan backend can create a
`VkSurfaceKHR` without `nativ64` knowing Wayland. The loader installs the Wayland backend when
`WAYLAND_DISPLAY` is set, headless otherwise (`NATIV64_WINDOW=headless` forces it).

### Choices made

- **Window: Wayland directly** (`wayland-client` with the `client_system` feature, which gives
  the raw `wl_display *` Vulkan needs). The session here is Wayland and all three GPUs offer
  `VK_KHR_wayland_surface`. Our window model already pumps events on the title's thread inside
  `PeekMessage`, which suits a non-blocking `dispatch_pending` + `prepare_read`. winit is ruled
  out: it wants to own the event loop. X11 (`x11rb`) only if someone needs it. No server-side
  decorations are required; the window can be borderless or fullscreen.
- **GPU choice:** the discrete GPU first (here an RTX 3060 Laptop, besides an Intel UHD and
  llvmpipe), `NATIV64_GPU=<index or name part>` to override. CI runs the Vulkan tests on
  lavapipe (Mesa's CPU driver).
- **Buffers without copies.** All three drivers here have `VK_EXT_external_memory_host` and
  `VK_KHR_buffer_device_address`: title memory is imported as `VkDeviceMemory`, buffers are
  bound to it, and a GPU address stays the title's address. No shadow copies and no page
  watching, unlike an independent implementation that needs them on D3D12. Cost: on the discrete GPU these
  buffers live in system memory over PCIe; acceptable until measured.
- **Textures and render targets are device-local `VkImage`s.** The title lays textures out with
  RDNA swizzle modes (`xg_xs`); uploads detile on the CPU first (compute shader later). A
  texture the title writes with the CPU after creation is re-uploaded when its pages change
  (checked at submit by a cheap hash first, write-protect later if needed).
- **Descriptors:** at replay, RDNA2 descriptors read from title memory are decoded to
  `ViewKey`s (address, format, dimensions, swizzle) and cached as `VkImageView`/samplers in a
  bindless array (`VK_EXT_descriptor_indexing`, core in 1.2). Translated shaders look
  descriptors up by index in that array (see Shaders).
- **Synchronisation:** first, every `ExecuteCommandLists` waited for idle (CPU and GPU never
  overlapped, as in one independent implementation); now the replay runs on one GPU thread (see "Asynchronous queue"),
  each item still waiting for idle there. Later D3D12 fences map to Vulkan timeline semaphores (core 1.2), one
  per fence, and queue `Wait`/`Signal` become semaphore waits/signals. One mutex per `VkQueue`.
- **Shaders: GFX10 ISA → our IR → SPIR-V.** Steps: unpack the container (DXBC parts, `XDAT`,
  zlib) → decode GFX10 (from the AMD RDNA2 ISA reference) → SSA IR → structurise (EXEC masks
  become per-lane booleans; SPIR-V needs structured control flow) → resource tracing (which
  descriptor a load comes from: root parameter, heap index) → SPIR-V emitter (own code over the
  `spirv` enums crate, Apache-2.0) → validate with `spirv-val` in tests when present. Cached on
  disk by content hash under `$XDG_CACHE_HOME/nativ64/shaders`. One independent implementation's version of this is
  about 23k lines (decoder 3.6k, IR + structuring 3.3k, resources 3.6k, DXIL emitter 19k): it
  is the long part, with its own spec before any code.

### Texture and view formats

`backend/vk/format.rs` maps DXGI resource and view formats; `texture/format.rs` describes
storage sizes and planes, not colour conversion. Packed DXGI fields start at the least
significant bit, whereas Vulkan packed names start at the most significant bit:

| DXGI | Vulkan | Storage |
| --- | --- | --- |
| 3 R32G32B32A32_UINT | R32G32B32A32_UINT | 16 bytes |
| 42 R32_UINT | R32_UINT | 4 bytes |
| 85 B5G6R5_UNORM | R5G6B5_UNORM_PACK16 | 2 bytes |
| 86 B5G5R5A1_UNORM | A1R5G5B5_UNORM_PACK16 | 2 bytes |
| 115 B4G4R4A4_UNORM | A4R4G4B4_UNORM_PACK16 | 2 bytes |
| 88/92 B8G8R8X8_UNORM/TYPELESS | B8G8R8A8_UNORM, implicit alpha one | 4 bytes |
| 93 B8G8R8X8_UNORM_SRGB | B8G8R8A8_SRGB, implicit alpha one | 4 bytes |

DXGI 3 and 42 colour attachments use raw `u32` pixel exports (`io::dxgi_class`),
with blending disabled per attachment before SRC1 detection. Write masks remain active;
logic operations remain refused. Full and rectangular RTV clears convert numeric float
arguments to the UINT clear union. These mappings do not enable integer sampled/storage
images: the corresponding views are refused until the translator supplies integer image
types. No new upload or persistent CPU image copy is introduced; allocations retain the
existing image budget and lifetime. Memory usage has not been measured on a device.

A4R4G4B4 is an optional core Vulkan 1.3 format; image creation can fail when the
device lacks support. There is no expanded RGBA fallback for unsupported packed formats. X8 alpha
references become one **before** the requested component mapping, including alpha broadcast
to RGB. No additional console R8G8B8X8-like format number is established here.

Signed-normalized DXGI views (13/31/37/51/58/63) retain SNORM instead of falling back
to the resource interpretation. An unsupported sampled view format is refused.
An sRGB sampled view applies Vulkan's RGB decoding once; alpha stays UNORM. The resource
and view may have different encodings through `MUTABLE_FORMAT`. Presentation uses the
**resource image's** format, not its last sampled/target view. Its blit pairs UNORM with
UNORM or sRGB with sRGB in `SRGB_NONLINEAR` surface colour space, preserving encoded pixel
values (apart from filtering/quantisation). A mismatched-only surface is refused; changing
the source encoding rebuilds the swapchain. This does not establish console scanout gamma,
HDR, colour LUTs or the interpretation of still-undecoded PresentX plane parameters.

`shader/resource.rs` handles unified GFX10 **buffer** formats, where numeric type is part
of FORMAT, rather than an independent NUM_FORMAT field. UNORM, SNORM, UINT, SINT and FLOAT
loads select unified FORMAT or legacy DFMT/NFMT using RESOURCE_LEVEL (word 3 bit 24),
then convert before V# DST_SEL selects channels or constants (integer one for UINT/SINT,
float one otherwise). Registered buffer SRVs carry their component mapping in the view
record too. Scaled and other unsupported packed buffer formats remain unsupported.
Raw T# descriptors are not decoded by this backend: registered texture SRVs supply the
DXGI format and component mapping. GFX10 image format 130 denotes RGBA8 sRGB, but there is
no raw T# path here to apply it. Integer texture sampling also needs integer SPIR-V image
types; the current sampled image arrays are float. These are known coverage gaps, not
proven causes of the reported colours, and no guessed decoder or numeric conversion is added.

**R9G9B9E5 (DXGI 67).** The title renders to and writes textures of this format, which
`VK_FORMAT_E5B9G9R9_UFLOAT_PACK32` does not offer here (neither attachment nor storage). A
resource with the render target or unordered access flag is therefore an
R16G16B16A16_SFLOAT image (8 bytes a texel, `backend/vk/rgb9e5.rs`); its attachment, sampled
and storage views take that format, and sampled views read alpha as one. Other views of it are
refused. Sampled-only resources stay packed. The packed form is converted on the CPU where
title memory meets the image: the upload of the host's memory and copies from a buffer
(decode) and copies to a buffer (encode). Half floats hold every 9e5 value exactly.
A render target clear is rounded to 9e5 precision first (negative values to 0, the shared
exponent picked by the largest component), so it writes what the console's texel holds.
A pixel program's red, green and blue exports to an R9G9B9E5 target are held to [0, 65408], the
console's range, and to [0, 65024] for an R11G11B10_FLOAT target (`io::hdr_max`): the half float would
store a larger value as infinity, which the title's tonemap turns into black; a NaN is written as it is
(held at a bound, it would bias the exposure average). Deviations: storage writes and blends keep negative
values and values past the half range, and every write keeps finer precision than 9e5 would (only a copy
to a buffer or a readback rounds them); blend factors that read
destination alpha become ONE / ZERO, but a storage load returns the alpha last written. A
shader that reads the resource's memory as a buffer or through another resource at the same
address sees the title's bytes, not the GPU's, as for every written image. Copies between a
packed and a half float resource, or from a 32-bit integer resource, are skipped.

**Texture to buffer copies** (`backend/vk/readback.rs`). `CopyTextureRegion` into a placed
footprint is recorded on the GPU into the imported title memory, in stream order: colour,
block-compressed and depth or stencil planes, whose footprint texel size must match what the
image holds (the 2-byte console depth held in 32-bit float is refused). Packed R9G9B9E5 from
a half float image, and ranges that cannot be imported at Vulkan's alignment, go through a
staging buffer the CPU writes out after the submission: later commands of that submission
still read the old bytes (a `CopyBufferRegion` reading that range logs it once), but a later
GPU or CPU write to the same bytes (buffer copy, fill, value write) wins: the bytes it covers
are not written out, the rest of their rows is. A copy to a footprint counts as written row
by row, its pitch gaps left to what lies beside it. The GPU writes go to `gpu_written`, so
textures over them are looked at again. The pass map, which runs on the GPU thread, counts as
a stall only while a title waits.

The console's 16-bit depth with stencil (format 118) is held in D32 float with stencil. Its
constant depth bias counts in steps of 1/65535, so it is scaled by 2^24/65535 for the float
image; the result is exact for depths in [0.5, 1) and shrinks closer to 0.

UAV image creation checks `ALLOW_UNORDERED_ACCESS` (`0x4`) independently of render-target
(`0x1`), depth-stencil (`0x2`) and higher resource flags. It queries the device's optimal
tiling `STORAGE_IMAGE` feature for the mapped format and the implemented typed colour
views of a typeless family. If only a view supports storage (for example R16_FLOAT when
the default R16_UNORM does not), the image keeps its original format and gains `STORAGE`
with `MUTABLE_FORMAT | EXTENDED_USAGE`. No format list restricts the compatible views.
The complete image usage and create flags are checked against the physical device before
creation. Sampled, storage and attachment views each restrict their inherited image usage
to their own purpose; otherwise an sRGB sampled view would incorrectly require storage.
Support is queried at runtime, not inferred from the NVIDIA or RADV driver name.

Three flag combinations illustrate different failure cases (higher bits are not decoded):

| DXGI resource | Flags | Selected Vulkan format | UAV consequence |
| --- | --- | --- | --- |
| 53 R16_TYPELESS | `0x80300006` | D16_UNORM | Depth + UAV flags; no colour storage view of a depth image |
| 86 B5G5R5A1_UNORM | `0x00300005` | A1R5G5B5_UNORM_PACK16 | Render target + UAV; requires storage support for this packed format |
| 19 R32G8X24_TYPELESS | `0x01800006` | D32_SFLOAT_S8_UINT | Depth + UAV flags; no colour storage view of a depth/stencil image |

The other set bits are respectively 20/21/31, 20/21 and 23/24; their console meanings
are not inferred from the public PC flag enum.

The depth/UAV combination is forbidden by public PC D3D12 rules. Its presence here does
not establish console semantics. Neither `MUTABLE_FORMAT` nor equal texel sizes makes a
depth format compatible with a colour format. Likewise replacing packed 5551 with R16_FLOAT
would change the pixel interpretation. These cases remain explicitly unsupported rather
than allocating a second, unsynchronised representation. The typeless colour fix therefore
does not establish working UAVs for those depth resources or for unsupported packed storage.
The [D3D12 resource flags](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_resource_flags),
[DXGI formats](https://learn.microsoft.com/en-us/windows/win32/api/dxgiformat/ne-dxgiformat-dxgi_format),
[Vulkan image creation flags](https://docs.vulkan.org/refpages/latest/refpages/source/VkImageCreateInfo.html)
and [view usage restrictions](https://docs.vulkan.org/refpages/latest/refpages/source/VkImageViewUsageCreateInfo.html)
define the rules used here. Tests simulate differing storage format support and exercise
typed R16 writes, sRGB/UNORM views, array layers and depth refusal when Vulkan is available.
No extra image or staging allocation is introduced; RAM/VRAM changes still need a title run.

Fact checks (read-only; no reference implementation copied; independent implementations,
unverified): one establishes unified image codes, packed order, sRGB and DST_SEL; another
establishes buffer selectors, the constant types and RESOURCE_LEVEL selection; two more agree
on ordinary packed/X8 sizes. Console 118-120 layouts differ between reference
summaries and one implementation's flag-dependent plane handling; keep the current
layout pending independent evidence. Sizes for other console-only formats remain unknown.
The [DXGI format specification](https://learn.microsoft.com/en-us/windows/win32/api/dxgiformat/ne-dxgiformat-dxgi_format),
[X-channel interpretation](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/interpretation-of-x-channel),
[Vulkan packed formats](https://docs.vulkan.org/spec/latest/chapters/formats.html) and
[Vulkan blit conversions](https://docs.vulkan.org/spec/latest/chapters/copies.html#copies-blits)
supply the API bit-order and transfer-function rules. Unit tests cover known packed pixels,
X8 mappings, transfer-function selection, sampled sRGB views and numeric V# swizzles.

### Deviations decided during G1

- **View descriptors are ours, not RDNA2.** A CBV/SRV/UAV/sampler written through the device
  holds a tag and an index into our view registry (32 or 16 bytes, RTV/DSV in 128), so the
  title's byte copies of descriptors keep working. RDNA2 decoding is only needed if the
  title writes raw descriptors itself: the inline CBV path does, but our device's flag at
  +0x18 turns it off. Translated shaders (G4) will read the index.
- **Texture sizes need the real GFX10 layout.** Texture data in the archives is stored in
  the console's swizzled layout, so `GetResourceAllocationInfo`, `xg_xs` and the upload
  detiler must agree with the hardware's addressing (swizzle modes, mip tail, pitch). Own
  spec: `docs/textures.md`.

### PresentX (end of G1, input of G3)

- **Call:** queue slot 32 (+0x100), `HRESULT PresentX(this, u32 plane_count, const Plane *planes,
  const u8 *params)`. Confirmed on our title: it is the first call after the first frame's
  lists (clear RTV, timestamps, 64-bit wait).
- **Plane** (`D3D12XBOX_PRESENT_PLANE_PARAMETERS`): `+0x00 u64 token` (the frame token
  `WaitFrameEventX` handed out), `+0x08 u32 resource_count`, `+0x10 ID3D12Resource **resources`,
  `+0x18 const RECT *source_rect` (may be NULL), rest unread (destination, flags, colour space:
  to identify from the logged words). Stride 0x48: an independent implementation's reading of another title, unverified
  on ours (only matters with two planes or more). `params` is unread.
- **Now (null backend), `d3d12/present.rs`:** never fails for the title (S_OK, as on the
  console and in both references), also for 0 planes or NULL pointers (logged once).
  1. On the first call and whenever the plane count changes, log the raw words of every
     plane (`0x48 / 8` u64 each) and the first 0x40 bytes of `params` when not NULL.
  2. Count the frame; keep the last 16 flips `(token, Instant)` in a ring, for
     `GetFrameStatisticsX` when the title shows it needs them (unchanged for now: count 0).
  3. Plane 0, resource 0: when it is one of our resources (vtable pointer is the resource
     table), read its description. Log frame 1 and every power of two: frame number, token,
     width x height, format, and the lists and commands submitted since the last line.
     A resource that is not ours is logged once with its address.
  4. Return S_OK. All earlier work is complete (null backend), so the flip is immediate.
- **G3:** `PresentX` becomes a queue operation after the submissions before it: the backend
  copies (or blits, with `source_rect`) plane 0's first resource to the swapchain image of
  the title's window and, with `NATIV64_DUMP_FRAMES=<dir>`, writes it as a PNG.
- **Two planes** (seen since the title is told it runs on the lower-tier console: a 1920x1080
  scene plane 0 and a 3840x2160 interface plane 1, the stride 0x48 confirmed): plane 0 alone
  left every boot, setup and legal screen black, as they are drawn only in plane 1. Each
  plane with a resource of ours is passed on (`shown_planes`); with two, the compute shader of
  `shader/spirv/composite.rs` (`backend/vk/composite.rs`) writes `over + under * (1 - over.a)`
  (premultiplied alpha, as the display and an independent compositor blend), each sampled
  linearly in its source window, into an `rgba8` image the size of the largest window; the
  swapchain blit and the frame dump take that image. Planes past the second are ignored.
  The swapchain is opaque, so the alpha of plane 0 and of the composed image is not on screen;
  titles leave per-pixel data there (a radial two-bit mask was seen), so the dumps of the frame
  and of plane 0 are written opaque. Overlay planes (`_p1`) keep their alpha.

### CopyPageMappingsBatchX (queue slot 31, +0xf8)

- **Call** (independent implementation, older layout slot 29; ours reached it after 64 frames):
  `HRESULT CopyPageMappingsBatchX(this, u32 count, const Batch *batches, u64 pool, u32
  pool_pages, u32 flags)`. `Batch { u64 destination; u32 count; const Range *ranges }` (16+8
  bytes, pointer at +0x10), `Range { u32 kind; u32 start; u32 count }`, pages of 64 KiB. From
  `destination` on, each range covers `count` pages, then the next range follows:
  kind 0 = pool pages `start..start+count` one to one; kind 1 = pool page `start` repeated
  `count` times; kind 2 = unmap; kind 3 = leave as is. Any other kind or a range past
  `pool_pages` fails that range (logged once), the call still returns S_OK.
- **`pool`**: that implementation reads it as the pool's address. Our `RegisterPagePoolX` hands out
  index + 1 handles: on the first call, log the raw arguments and accept both (a value that
  is a live handle maps to its pool's address; otherwise it is an address).
- **Mapping = aliasing, never a copy**: the title keeps writing the pool and expects the
  destination to see it. A pool page whose memory is one of our physical pages (memfd slots
  mapped by `XMemMapPhysicalPages[Scatter]`) is `mmap`ped `MAP_SHARED | MAP_FIXED` from that
  slot at the destination page. xmem keeps a reverse table (host page address → slot) filled
  by its map calls and cleared on remap/free, and exposes `alias_pages(dst, src, pages) ->
  bool` and `unmap_pages(dst, pages)` (unmap = fresh zero anonymous pages, as unmapped tiles
  read zero). A pool page that is not physical memory fails (logged once with the address).
- Done at once (null backend: nothing in flight). In G3, after the queue's earlier work.

### Residency of guest memory (target design)

Measured on a heavy scene (frame ~7800): one frame took 24 s with the GPU 1 % busy; 14.7 s of
its 15.5 s record time were ~38 900 host-pointer imports (~0.38 ms each), 5.3 s of begin were
the view-record rewrites each dropped import causes, 3.2 s of sync were image LRU churn
(4 800 evictions, 318 MB re-uploaded). Three causes, one pattern: an LRU whose working set is
larger than its cap evicts in a cycle.

Model: every piece of guest memory the GPU reads has at most one device copy, kept while
recently used, dropped least recently used first under a budget, never while the submission in
progress uses it. "Used" comes from the GPU for bindless reads, from the command stream for
bounded ones. Steps, each measured on a title run before the next:

1. **Imports protected by frame (built).** `GpuMemory::retire` never drops an import used in
   the last two submissions (`PROTECTED_SUBMISSIONS`) and the cap counts only the others, so a
   working set above the cap no longer re-imports and invalidates view records every frame.
   Target: < 100 imports per frame in a steady scene. Pinned memory can now exceed
   `NATIV64_IMPORT_CAP_MB` by the working set (watch the RSS). Not done yet: imports as aligned
   windows keyed by window index, so a run that grows imports one new window.
2. **Surfaces and the LRU.** One surface per (address, shape) with a view per format, in a slab
   replacing `images` and `placed`; eviction by per-frame buckets down to a low-water mark
   (`high * 7/8`), counting every device byte of ours; never a surface of the submission in
   progress; GPU-written surfaces never freed.
3. **Dirty pages.** One `PAGEMAP_SCAN` per submission over resident host-owned surfaces, an
   interval index from written page runs to surfaces, per-subresource dirty bits; hashing only
   for ranges the kernel refuses to watch.
4. **Feedback.** Each bindless `textures[i]`/`images[i]` access stores 1 to byte `i` of a
   host-visible feedback buffer; after the fence the bytes set stamp their surfaces. Unbounded
   table ranges stop marking every index as wanted (199 k today). Costs one frame of pop-in.
5. **Budget refresh and mip fallback.** Budget read each frame from `VK_EXT_memory_budget`;
   a set that does not fit drops top mips, largest first.

Success at ~7800 (1080p, RTX 2070): VRAM <= 4 GiB, RAM (RSS + pins) <= 10 GB, no eviction of
a surface used in the last 2 frames, < 50 evictions and < 32 MB re-uploaded per frame, < 100
imports per frame, frame < 33 ms.

### Reclaiming view registry indices

Measured during loading: ~57k new registry entries a second (constant and placed buffer views
at fresh ring addresses), 3.4M entries at 450 s, never freed. Past `1 << 20` entries an index no
longer fits the bindless arrays either. Indices are written into descriptor slots that the
title copies as bytes, so an index cannot be refcounted; it is reclaimed by a **sweep** that
finds which indices some slot still holds.

- **Roots.** Every live descriptor heap of kind 0 (32-byte slots) and 1 (16-byte slots),
  placed heaps in title memory included: `create_descriptor_heap` adds `(start, end, kind)` to a
  sorted list, the heap's drop removes it. `record` also notes, in a set, any handle that lies
  in no heap ("outside slots"; tests and the compute path write such slots); a sweep reads them
  as roots after checking the page is committed (`table::committed_run`), and drops from the set
  a slot that no longer holds the tag.
- **Sweep** (`descriptor::sweep`, called at the start of each submission under the backend's
  lock, before it replays, queue idle, whatever the backend: the null one of headless runs too;
  due when the entries added since the last sweep reach `max(65_536, held / 2)`, `held` = the
  indices the last sweep found in a slot or touched, quarantined ones not counted: counting
  them made each interval grow by the last one and the registry grow without bound):
  1. under the lock: `sweeping = true`, clear a `touched` bitset sized to the registry;
     `len0 = len`.
  2. without the lock: read every root slot (`read_unaligned`, racy reads are fine), set
     `marked[index]` for each tagged index below `len0`.
  3. under the lock, taken again for each batch of 8192 indices (record waits at most one
     batch; `sweeping` stays set until the last): for each index below `len0` that is in use
     (an `in_use` bitset, not a walk of the views), live = `marked || touched`. Each entry
     keeps its hash (`Vec<u64>`) so freeing does not hash the view again. Dead and in quarantine: freed (removed from its hash chain, the view
     dropped, index pushed on the free list, logged as changed). Dead and not in quarantine:
     quarantined (it stays findable and reusable by dedup). Live and quarantined:
     un-quarantined. `sweeping = false`.
  While `sweeping`, `record` sets `touched` for the index it returns, and `copy_descriptors*`
  set it for every tagged source slot they copy. The quarantine (an index must be absent from
  two consecutive sweeps) covers the race left: a title thread moving an index from an
  unscanned slot to a scanned one by its own memcpy during step 2.
- **Reuse.** A new view takes the lowest free index (min-heap), else a new one, so the live
  range stays compact and under the bindless size.
- **Change log for the backend** (replaces the append-only `views_from(first)`): every index
  that got a view (new or reused) or was freed is appended to a log with a sequence number.
  Each consumer (`ViewTable`, `TexState`) has a fixed cursor id; `changes(consumer)` returns
  the indices changed since its cursor, each with its current `Option<View>` (one entry per
  index), and advances it; the log is trimmed below the smallest cursor. A consumer handles a
  changed index like the released-resource path: drop what it built for the old view (texture
  entry, `by_res` / `by_placed` lists, bound image views, record), classify the new one or
  write a hole. Buffers sized by `view_capacity()` (the registry length).
- **Stats** (`NATIV64_VIEW_STATS=1`): one line per sweep with live, free, quarantined, freed,
  roots read (bytes, outside slots) and the time of steps 2 and 3.

### Mesh replay

`backend/vk/mesh.rs`, `pipeline.rs` and `draw.rs` replay `DispatchMesh(x, y, z)` and
zero-flags `DispatchMeshX(x, 0, 0, 0)` with `vkCmdDrawMeshTasksEXT` (the X form uses
`x, 1, 1`). Graphics roots, texture residency, static samplers, target format variants,
dynamic rendering, viewport and scissor follow the ordinary draw path. Mesh pipelines omit
vertex input, input assembly and the associated dynamic states. The optional extension and
`meshShader`/`taskShader` features are queried before enablement; absent mesh support refuses
mesh pipelines while ordinary graphics remains usable. Workgroup counts (each dimension and
the total), local size, output vertex/primitive counts and LDS are checked against device
limits. The linked output reservation includes allocation granularity, split half transports
and conservatively reserves eight components when clip distances are declared; excessive
output components or memory refuse the pipeline. Subgroup capabilities are checked for the mesh/task stages too.

The translator already emits linked mesh/pixel modules and depth-only mesh modules. It has
no amplification record or task entry point yet: those PSOs fail with an amplification
translation reason. Task stage plumbing does not make those programs executable. X flags,
indirect argument addresses and payload addresses are explicitly refused until their
semantics are covered.

### Indirect execution

`backend/vk/indirect.rs` replays `ExecuteIndirect` whose command signature holds one
argument: draw (type 0, records of at least 16 bytes), indexed draw (1, 20), dispatch (2, 12),
mesh dispatch (10, 12) and the console's `DispatchX` (105, 12 bytes: three group counts, run
as a plain dispatch). The title's signatures are exactly these five, none with a count buffer.
The argument buffer (and the count buffer, if any) is translated (`GpuMemory::translate`) over
the span the records reach; the arguments are never read on the CPU, so what earlier
dispatches wrote is what runs. Draws and mesh dispatches take the ordinary draw path and end
with `vkCmdDraw(Indexed)Indirect(Count)` or `vkCmdDrawMeshTasksIndirect(Count)EXT`, one call
for all records with `multiDrawIndirect` (else one per record); dispatches take the dispatch
path with one `vkCmdDispatchIndirect` per record, no barrier between records (D3D12 puts
none), the global barrier after. Sanitization ends rendering before its compute pass; the
ordinary draw path reopens rendering and restores its pipeline and bindings. The residency
scan reads an indirect execution as a draw or dispatch by its signature. Buffers of title
memory carry `INDIRECT_BUFFER` usage; `drawIndirectFirstInstance`, `multiDrawIndirect` and
`drawIndirectCount` are enabled when present.

Refused (tally `indirect`): signatures with several arguments (root constants or views,
vertex or index buffer changes), counted dispatches (Vulkan has no counted indirect
dispatch), counted draws without `drawIndirectCount`, indirect quad lists (the quad index
buffer is built from the count), argument spans outside their buffer.

By default, an internal compute pass (`backend/vk/sanitize.rs`,
`shader/spirv/indirect.rs`, built with the compositor's SPIR-V builder) copies active records
to tightly packed device-local scratch. It also copies the optional GPU count, clamped to
`max_count`. Replay never maps scratch or reads back records/counts. One global barrier makes
earlier GPU writes visible to the sanitizer (and covers attachment dependencies when ending
rendering); one compute-write to indirect-read barrier makes the copy visible to the indirect
consumer. The source records and padding stay untouched.

- Dispatch and mesh axes are clamped to the device's `maxComputeWorkGroupCount` and
  `maxMeshWorkGroupCount`; a pipeline with a task stage uses `maxTaskWorkGroupCount` instead.
  Mesh totals use the matching `maxMeshWorkGroupTotalCount` / `maxTaskWorkGroupTotalCount`.
  Vulkan has no total compute group limit: replay uses a conservative `UINT32_MAX` ceiling.
  X, then Y, then Z are reduced to fit the total. If the **original** nonzero product exceeds
  `UINT32_MAX`, the entire record is zeroed before any axis clamping can disguise the
  overflow. A zero axis stays a no-op, even when the other axes would overflow.
- Mesh records are one-dimensional: a record whose first count is nonzero runs as `(x, 1, 1)`
  whatever its other two words hold, before the clamping above. The console's indirect mesh
  record is a count followed by reserved words, so titles write `(n, 0, 0)`; multiplied out,
  those draws ran nothing (empty G-buffer). `(0, y, z)` stays empty. The raw path
  (`NATIV64_INDIRECT_RAW=1`, sanitizer refusals) passes records through unchanged.
- Indexed draws are zeroed when `first_index + index_count` exceeds the bound index view's
  element count (view size divided by 2 or 4, passed in push constants). Subtraction checks
  also reject a wrapped sum. Non-indexed vertex ranges and both draw forms' instance
  ranges are zeroed only when `first + count` overflows 32 bits. Large offsets, counts
  and vertex/index count times instance count are preserved without workload budgets.
  This does not inspect index values/base vertices or validate accesses through shader
  pointers; it is not a general buffer-access validator.
- Scratch grows on demand in 1 MiB blocks (larger for a single large execution), up to a
  **64 MiB total allocation cap**, including Vulkan padding. Blocks stay at their high-water
  mark across submissions; only slice offsets reset after a successful submission fence wait.
  Slices remain unique until that wait. Live scratch, including idle pooled blocks, is charged
  alongside images against `Gpu::device_budget` and the image allocation/eviction budgets.
  Growth is refused before allocating device memory if the cap or remaining device budget
  cannot fit the actual Vulkan memory requirement. A refusal records no sanitizer work and
  replays the original arguments through the raw path; later calls can still use any room
  remaining in the pool. Without `multiDrawIndirect`, uncounted draws issue one call per
  record. With it, uncounted raw draws split at `maxDrawIndirectCount`, advancing by the
  original stride (VUID-vkCmdDrawIndirect-drawCount-02719). Counted draws retain one GPU count.

`NATIV64_INDIRECT_RAW=1` bypasses sanitization for A/B runs. `ReplayStats::indirect_sanitized`
counts candidate records submitted to the pass (the CPU maximum, including inactive counted
records), not records modified: determining that number would require readback.
`indirect_scratch_peak` reports allocated bytes; the existing memory report includes both
counters, and enabling the sanitizer is logged once per pipeline/kind, without per-frame
messages. Scratch growth, reuse and budget accounting are checked in device tests. The tests
were run with validation on llvmpipe (software Vulkan); physical GPU residency and performance
have not been measured in this sandbox.

Arithmetic tests execute the same expression graph the shader builder emits; `spirv-val`
checks all three shader variants when installed. The ignored device test
`backend::vk::sanitize::tests::gpu_written_records_and_counts_match_the_arithmetic` uses GPU
transfer writes earlier in the same submission, padded strides, multiple executions, zero,
oversized and partial counts, overflow and out-of-range records, and scratch reuse.
`scratch_grows_past_16_mib_for_large_maxima_and_later_calls` checks a large counted maximum
with one GPU-active record followed by another execution. Only device tests copy scratch
back for assertions. Memory is measured using Vulkan memory requirements and live allocated
bytes: tests fill the 64 MiB cap, verify identical buffer/memory handles after the fence,
reject allocation padding beyond the budget, and check that images and scratch each prevent
new allocations by the other at the shared limit. The refusal test checks rendered pixels
from two raw calls after cap exhaustion, device budget exhaustion, unsupported dispatch
limits or setup failure. `draws_advance_records_without_mdi_and_on_raw_limit_fallback`
checks rendering of a later record when `maxDrawIndirectCount` is one, with and without MDI,
then repeats the submission to verify pool reuse. Run the sanitizer device tests with:

```bash
NATIV64_VK_VALIDATION=1 cargo test -p nativ64-gpu -j 4 \
  backend::vk::sanitize::tests -- --include-ignored --nocapture
```

The device count limits follow the [Vulkan limits specification](https://docs.vulkan.org/spec/latest/chapters/limits.html).
`NATIV64_INDIRECT_SKIP=<kinds>` (comma-separated `Draw`, `DrawIndexed`, `Dispatch`, `Mesh`)
skips those kinds, to tell which one a behaviour depends on. `NATIV64_INDIRECT_PIPES=<hashes>`
logs each indirect dispatch pipeline with its first record's group counts as the CPU sees them
(at its 1st, 2nd, 4th... execution) and skips the pipelines whose stage hashes contain one of the
comma-separated `hashes` (`log` skips none). The title's stop on its own `int3` at scene entry (a
fixed pool of map entities, 22500 of 0xe0 bytes, runs full while the load before the scene
instantiates map data) also happens with indirect dispatches skipped: it does not come from them.

`ReplayStats` keeps `mesh_dispatches`, `mesh_replayed` and `mesh_skips` (pipeline, memory,
target, state). `NATIV64_PROFILE` prints interval counts and mesh recording time; the memory
report also prints cumulative counts. Synthetic backend tests check translated mesh rendering,
the direct X form, graphics roots, scissor, cached pipelines, depth without a PS and named
refusals. Mesh rendering tests print a skip when the device has no mesh support.

Console facts (`dispatch_mesh_x`, graphics roots) were reported by an independent
implementation [unverified], without copying code. The Vulkan contract is
[EXT mesh shader](https://docs.vulkan.org/features/latest/features/proposals/VK_EXT_mesh_shader.html)
and [draw group limits](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdDrawMeshTasksEXT.html).

### Pipeline compiles

A pipeline is first needed when a submission draws or dispatches with it, and the title waits
for that submission: compiling its misses one after the other can hold it for tens of seconds.

- **Together** (`draw.rs` `prefetch_pipelines`, `pipeline.rs` `Pipelines::prefetch`): before
  recording, the lists are scanned for the (pipeline, rectangle variant) pairs with no outcome,
  which are translated and compiled on all the process's processors but two, at most
  `NATIV64_PREFETCH_THREADS` (`parallel.rs`,
  whose threads undo the affinity the title gave the replay thread; one thread under
  `NATIV64_PIPELINE_TRACE`). Only the pipeline layouts are made under a lock. A variant for
  another target format is only known at its draw and is built there. The longest single
  pipeline of a batch still bounds the wait.
- **Slow compiles** (`pipeline.rs` `Worker`): by default every pipeline, graphics ones
  included, is compiled off the replay thread: the replay thread only translates.
  `NATIV64_ASYNC_COMPILE=0` keeps the compile on the replay thread under the 8 MiB cap
  (`MAX_MODULE_WORDS`); any value other than `0` and `1` defers only the modules of more than
  1 MiB of SPIR-V (`ASYNC_WORDS`). The pipeline is `Outcome::Pending`; two lanes of threads
  (`nativ64-compile-<n>`, unpinned, lowest priority), one thread for the modules above 4 MiB
  (`GIANT_WORDS`) and up to four for the others, make the queued ones, the smallest module
  first, and `get` / `prefetch` take in what they finished. A draw or dispatch of a pending
  pipeline is skipped and counted as `compiling`, not as a refusal.
  At shutdown `Pipelines::drop` waits `NATIV64_ASYNC_JOIN_MS` (default 3000) in total for the
  compile threads: a driver compile cannot be interrupted and can last over ten minutes. Past
  the limit the threads are left to end alone and the device, its cache and the layouts are not
  destroyed (the process is leaving); the thread destroys what it made.
  `NATIV64_PIPELINE_WAIT_MS=<ms>` (default 0: never) lets the replay thread wait that long for
  a pipeline it just sent, 10 s at most over the run (counted as stalled time). Deferred
  modules have the cap of the synchronous ones (8 MiB): the driver's compiler held about
  10 GB of host memory for each module of 8 to 12 MiB (the world's frame, replayed, went from
  0.9 to 11.7 GB of heap with them), which killed title runs near frame 3500.
  `NATIV64_ASYNC_MODULE_WORDS` raises the cap up to 12 MiB. The memory line counts the
  queued compiles. Leaving drops the
  queue and waits only for the compiles in flight.
- **Translation budget** (`pipeline.rs` `defer_compute`): driver compiles are asynchronous but
  translation runs on the replay thread, and a cold translation cache held single executes up to
  minutes, long enough for a title's streaming threads (running in wall time) to overflow
  structures sized for its own frame pace. An execute therefore spends at most
  `NATIV64_TRANSLATE_BUDGET_MS` (default 100; `off`: no budget) translating: past it, every
  remaining compute pipeline of the batch (`prefetch`) or lookup (`get`, counted since the last
  `prefetch` began) is deferred raw to the compile worker like a giant module, and its
  dispatches are skipped while pending. Graphics pipelines have no raw path and still translate
  synchronously; the budget is off for selected offline work and with
  `NATIV64_ASYNC_COMPILE=0`. One log line per batch gives the count deferred and how many of the
  deferred the worker built or refused so far, and a translation of one second or more is
  logged (first 200 per process). The workers make the layouts of static samplers once per
  sampler list (`LayoutFactory::made`), so hundreds of deferred modules stay far below the
  device's sampler limit.
- **Compile memory budget**: the driver's compiler holds many times a module's size in host
  memory, so every compile thread first takes a permit from one budget of SPIR-V words in
  flight, `NATIV64_COMPILE_WORDS` (default 524288, i.e. 2 MiB). A module bigger than the
  budget runs alone; permits are granted in arrival order, so a big module is not overtaken
  by a stream of small ones. A prefetch batch (above) uses at most
  `NATIV64_PREFETCH_THREADS` threads (default 2). Without both, title runs were killed by the
  10 GB cap around frame 3400; with them a run passed frame 4094 at a 9.8 GB peak. Measured on
  NVIDIA (RTX 2070, no cache, title run of 2026-12-03, before graphics pipelines were
  deferred): 26 of 27 deferred modules ready within the run, 3 to 56 s each up to 1M words, 35
  to 96 s for
  1.2M to 1.8M words; the 2.3M-word one was still compiling after 4 min. The title kept
  presenting meanwhile.
- **Kept** (`pipecache.rs`): one `VkPipelineCache` per device, in
  `$XDG_CACHE_HOME/nativ64/<NATIV64_APP_ID or exe stem>/pipelines.bin` (default `~/.cache`).
  A file whose header names another device or driver is removed. A thread saves it (beside,
  then renamed) after 64 new pipelines or 5 s with any, `exit` saves it too; `_exit` and
  crashes lose what came after the last save. Each load and save logs the size.
- **Hang detector** (`nativ64/src/stall.rs`): even so, a cold cache holds the title up for 30 s
  across a few submissions, and our title then stops itself on purpose (a write to address 0):
  its watchdog thread counts 30 `Sleep(1000)` calls without a heartbeat, and restarts the count
  when one of them took more than 2 s (the process was held up as a whole). Pipeline compiles
  (`Pipelines::get`, `prefetch`) and memory imports (`GpuMemory::import`) are marked busy,
  and nothing else; a `Sleep(1000)` overlapping marked work that lasts 500 ms or more returns
  after 2.1 s. So does one during which shorter pieces of it took 500 ms in all (their time
  inside the sleep, calls that overlap counted once; the first 5 and then every 30th such
  stretch are logged as `stall shim`). The wait for the GPU is not marked: a title bound by
  it would have every such sleep doubled, and a real stall of a watched thread forgiven for
  as long as it renders. Frames that hold the title up by other means therefore still count
  towards its detector. Time and every other wait are unchanged; `NATIV64_STALL_SHIM=0` turns
  the stretching off, `=force` (diagnostics) stretches every sleep so no detector fires.
  Compiles and imports now run on the GPU thread (see below): they are marked there, and count
  as a stall only while a title thread is blocked on that thread (a full queue, the frame
  limit, a drain, a wait on an event a fence's `SetEventOnCompletion` will set: the queue
  signal that sets it runs on the GPU thread, or a `Sleep` shorter than a second: our title's
  main thread waits for its renderer's frame by polling between `Sleep(1)` calls, with no
  object to wait on), since the title otherwise runs on and keeps its sleeps. `NATIV64_STALL_TRACE=1` logs each one-second sleep (`watchdog sleep`: title
  held, GPU thread busy, title threads waiting on it, stretched or kept).

### Texture residency opt-in

`NATIV64_LAZY_TEX=1` enables lazy texture residency for shaders that index the whole resource
heap (`backend/vk/feedback.rs`, `textures.rs`): shaders report the texture indices they sample,
and later submissions make those textures resident. This feedback path is experimental;
its pixel-shader writes have not been validated on screen. Unset or `=0`, live runs keep
the once-per-frame fill of textures those shaders may read, with no shader feedback marks
or buffer. Any other value enables the option. Frame replay keeps the eager fill.

### Asynchronous queue

Problem: `ExecuteCommandLists` replayed on the title's thread and returned once the GPU was idle,
so the title's render thread waited for our pipeline compiles (up to tens of seconds on a cold
cache), its main loop waited for that thread, and its streaming, which runs on real time,
filled the scene's entity pool (22 500 places) before the once-per-frame release ran. Skipping
the draws whose pipeline is still compiling drops work (an init dispatch, a culling compute
that fills indirect arguments) while the fences report it done: rejected.

Design (`backend/worker.rs`): one GPU thread owns the backend and runs, in submission order, a
FIFO of work items handed over by the title's threads, which return at once:

- `Execute(lists)`: the recorded commands (copied at submission, as before), replayed exactly
  as before (descriptor sweep, texture sync, pipeline compiles, record, submit, wait for idle).
  Nothing is skipped or reordered: the GPU thread is the only one that records and submits.
- `Signal(fence, value)` (queue `Signal`/`SignalX`): the fence moves (and its events fire) when
  the GPU thread reaches it, i.e. after every earlier item has completed on the GPU. The fence
  object is referenced while queued.
- `Present(planes)`: shown after the earlier submissions, as before.
- Bottom-of-pipe writes land in title memory from the GPU (they are part of `Execute`), after a
  host barrier at the end of each submission.

Why it is sound: the title may only read what the GPU wrote, or reuse or release what the GPU
reads (memory, descriptors, objects), once a fence or a bottom-of-pipe marker says the GPU is
done, as on its console, where the GPU runs behind the CPU; fences are now signalled only when
the work before them is complete, so every such observation stays correct. The CPU reads we do
at replay time (shader descriptors, root arguments, texture contents) happen when the GPU would
read them. Render target and depth views are the exception: D3D12 consumes them at
`OMSetRenderTargets` / `Clear*View`, and a title may overwrite those descriptors right after, so
the recorder reads them then and stores the records in the command (`views`, `depth_view`,
`view`). What the title cannot observe through a fence is ordered by draining the queue first:
`CopyPageMappingsBatchX` (queue-ordered page remaps) waits until the items its queue submitted
before it have run, and the item the GPU thread is running (sequence numbers, not an empty queue,
which the render thread keeps filling: waiting for an empty queue starved the title in its first
run), then maps. It does not wait for other queues' waiting items: a held one would block the
title thread until the valve, every frame.

Holds: items carry their queue, and the GPU thread serves the oldest item that is the oldest of
its queue (per-queue order never changes) and ready. The title's lists contain
`Wait{32,64}BitValueX` (a compute list that starts by waiting for a frame counter that a graphics
list on another queue writes at its end), which the recorder keeps as `WaitValue`. A submission
is cut at submission so that every wait comes before a segment's first work (a wait after work
starts a new `Execute` item; state commands are not work; no waits, one item). The second part of
a list cut in the middle starts with the state commands of the first, as the replay starts every
list from the default state. A queue `Wait` is an item too, ready once its fence got there. An `Execute` is ready
when its leading waits hold on the title's memory (uncommitted memory does not hold; an unknown
comparison does). With nothing runnable the thread re-reads every 1 ms (the title's CPU writes
do not wake it). Safety valve: an item blocked 2 s with nothing else runnable runs anyway
(`held work forced after 2 s: queue .. waits [(address, comparison, reference, value)]`, once per
100 forcings); `hold #n: queue .. waits [..], ran after N ms, released by ..` logs the first 20
holds that resolved, then every 1000th (`NATIV64_WAIT_TRACE` logs them all, and every forcing).
The releaser is the item that completed since the last check (named only with
`NATIV64_WAIT_TRACE`), or the CPU when none did. A hold
only delays a submission: no semaphore waits on the GPU, so a hold cannot hang it. A drain waits by
sequence number, since items no longer run in push order.

Back-pressure: a `Present` blocks the title while `NATIV64_GPU_FRAMES` (default 2) presents are
already queued, and any item blocks while 256 are queued, so the CPU never runs unboundedly
ahead (a swap chain's depth). `NATIV64_GPU_SYNC=1` replays on the calling thread as before
(diagnosis; unit tests do too).

What it changes for compiles: the title's threads no longer wait inside `ExecuteCommandLists`;
they wait only where they wait for the GPU on the console (a frame fence). Whether that frees
the main loop from a long compile depends on how far ahead the title lets its CPU run: measured
in the title run (pool peak, frame time).

### Validation

- Unit tests per object (slots, refcounts, recorded commands) with the null backend; Vulkan
  tests (clear + readback, host-pointer import, present to a headless surface) on lavapipe.
- `NATIV64_DUMP_FRAMES=<dir>` writes each presented image as a PNG: the real check of each
  milestone is the title's own frames, compared with what the title shows on a console
  (captures from the user or public footage of the same screen). With several planes each one
  is also written alone as `frame_N_pK.png` (plane 0 is the 3D scene, plane 1 the UI), at 1080p
  at most, and the log prints each dump's format, size and a hash of its raw bytes.
  The number in `frame_NNNNN.png` counts Vulkan presents. A trace using
  `d3d12::frame::current_frame()` counts frame tokens issued by `WaitFrameEventX`. The next
  token can arrive before the previous frame's readbacks finish, so two consecutive readbacks
  can report the same token. To compare exposure with a PNG, group the measurements by the
  present that follows them. For sparse dumps, check the sequence against the `dump frame`
  lines before assuming a fixed offset. Compare plane 0 separately when the UI adds black bars.
- `NATIV64_DUMP_TARGETS=<dir>` (with `NATIV64_DUMP_FRAMES`, same frames: 1, 2, 4, 8, ... and every
  60th) describes what the replay did in those frames: one `inspect: cmd` line per command, one
  `inspect: frame N draw` line per replayed draw (pipeline, targets, viewport, scissor, cull,
  depth and blend state, raw pipeline description, root arguments, the first descriptors of each
  table, the bytes of constant buffers, vertex buffers and root views), and after the present
  every image the replay holds as `<dir>/frame_NNNNN_res<id>_<w>x<h>.png` with its owner (gpu or
  host) and its count of non-zero bytes (formats the PNG dump does not convert are named only).
  It reads every image back, so a run is slow (use `--timeout` of 60 or more); pipeline serials
  are not stable from one run to the next (threads), read them within one run.
- `NATIV64_DUMP_EVERY=<n>` also keeps every `n`th frame (dense dumps around a moment of interest).
- `NATIV64_DUMP_EVERY_S=<s>` (seconds, fractions allowed) replaces the 1, 2, 4, ... and every 60th
  schedule by one presented frame every `s` seconds of wall time (the first present included), so
  unattended runs on a hidden workspace, where a screen capture fails, still leave pictures. It
  combines with `NATIV64_DUMP_FROM` and `NATIV64_DUMP_EVERY`; files keep the `frame_NNNNN.png` names.
- `NATIV64_DUMP_FROM=<n>` skips the kept frames before `n` (to reach a late frame with
  `NATIV64_DUMP_TARGETS` in reasonable time); `NATIV64_DRAW_ONLY=<a>-<b>` records only draws `a`
  to `b` of each described frame (bisect which draw produces or breaks a pixel).
- `NATIV64_DUMP_DRAWS=<frame>` (with `NATIV64_DUMP_TARGETS`): for that one presented frame only, prints the
  draw `inspect:` lines and writes the colour target bound by each draw and dispatch, right after
  it, as `<dir>/frame_NNNNN_draw_DDD_{draw|disp}_p<pipeline serial>_i<index or vertex count>.png`
  (a draw the replay skipped prints `not drawn`). The copies stay in host buffers until the
  frame's submission ends (at most 96 and 2 GiB), then are written and freed. Combine with
  `NATIV64_DUMP_FROM` to reach the frame sooner.
- `NATIV64_PASS_MAP=<dir>`: a map of one frame, pass by pass (`backend/vk/passmap.rs`), to find
  where a picture is lost. Creating `<dir>/arm` maps the next whole frame into
  `<dir>/frame_NNNNN_passes.txt`: each dispatch, indirect execution, clear, copy and run of draws
  on the same attachments, with its pipelines, what was replayed or skipped (and why), and the
  views its root tables declare. Images are sampled by 32 evenly spread rows (outputs after the
  pass, inputs before their first read of the frame) and reported as `ALL ZERO` or with the count
  of non-zero texels per channel; buffers (first MiB) show their state after the submission. The
  present line lists the planes. Pass numbers written in the arm file keep every row of those
  passes and write their images as PNGs. At most 40000 passes and 768 MiB of samples a submission.
- Debug view: `NATIV64_DEBUG_VIEW=<selectors>` shows chosen render targets instead of the title's
  final image (`backend/vk/debugview.rs`), to find the pass at which a picture dies. Unset, nothing
  is allocated or recorded; set, it only copies images out between passes (every pass still
  runs). Selectors, comma separated, shown as a grid read row by row (at most 16 images):
  - `gbuffer`: every attachment of the G-buffer pass, found as the consecutive draws and
    graphics indirect executions with a depth target and the most colour attachments (3 at
    least; the larger, then the later, on a tie), copied at their end.
    `gbuffer:<n>` is colour attachment `n` alone, `depth` its depth target. Which plane is albedo
    or normals is the title's choice: the format printed for each tile tells them apart.
  - `pass:<k>` (every image the pass writes) or `pass:<k>:<o>` (its image output `o`): pass `k`
    as numbered in the `NATIV64_PASS_MAP` file of a frame, for the lighting, tonemap or upscaler
    outputs. Numbers can move from one frame to the next of a live run.
  - `pipe:<text>` or `pipe:<text>:<o>`: the same for the last pass using a pipeline whose pass map
    name (`#serial [CS=hash ...]`) contains `text`; a stage hash holds across runs and frames.
    A run of draws gives its attachments only, not its unordered outputs.

  `@<file>` as the value reads the selectors from that file again after every present, to change
  what is shown without restarting a run. The image is copied right after the pass (later passes
  may reuse its memory). Unorm formats show as stored; floats and depth are stretched from their
  smallest to their largest value with a 1/2.2 curve; infinities and NaN are magenta; alpha is
  ignored; images are scaled to their tile by nearest texel. A `debug view:` line per tile (when
  the tiles change and every 60th frame) gives its pass, size, format, zero and non-finite texel
  counts and value range, over the texels shown. A frame in which nothing matched shows the
  title's own image. With `NATIV64_DUMP_FRAMES` (and in `nativ64-replay`) dumped frames also write
  the grid as `frame_NNNNN_view.png`. It reads the images on the CPU at each present: slower.
- Subgroup size: a wave32 compute, task or mesh program the host would refuse on its default
  subgroups (RADV: 64) is translated for 32 and its pipeline asks for that size
  (`VK_EXT_subgroup_size_control`, `backend/vk/subgroup.rs`); the pass map lists each indirect
  execution's argument buffer and says why a dispatch's tables declared no view.
- `NATIV64_SKIP_TALLY=<frames>` counts the draws, mesh dispatches and dispatches the replay
  skipped, per (kind, pipeline serial and stage hashes, reason with its numbers folded), and every
  `<frames>` presented frames prints the 25 biggest (`skip tally` lines), then starts over: which
  refused pipeline costs a scene most (`backend/vk/skiptally.rs`).
- `NATIV64_DUMP_AFTER_SLOW=<ms>` (with `NATIV64_DUMP_FROM`): once a present comes more than `<ms>`
  after the previous one (a scene load stalls the replay), every later frame is dumped, and
  `NATIV64_DUMP_DRAWS=slow+<n>` names the `n`th frame after that stall. Frame numbers drift by
  hundreds between runs, so a fixed number misses the moment of interest. With it set, the
  periodic dumps (1, 2, 4, ... and every 60th frame) stop, so they do not shift the run.
- `NATIV64_VK_FAULT=1` (NVIDIA: `VK_NV_device_diagnostic_checkpoints`, `VK_EXT_device_fault`)
  sets a checkpoint before each draw and dispatch, noted with the frame, the pipeline and the
  root block; when a fence wait fails (a GPU fault, NVIDIA Xid 13) it prints the checkpoints the
  queue reached, the draws between them and the faulting device addresses (`backend/vk/fault.rs`).
  An MMU fault that keeps the device: `kill -s RTMIN+2 <pid>` prints the draws before the last
  marker set and their pipelines (a later lost device still prints its own report).
- `NATIV64_VA_LOG=1` (or a path) appends every host import, host buffer, pool chunk and sparse buffer with its GPU address and
  length to `/tmp/nativ64-va.log`: maps a faulting GPU address back to its object.
  RADV reports bits 47:0 of the address (`0x8002..` is `0xffff8002..` in the log). When a
  submission is lost or the GPU hangs on it for 6 s, `?` lines give the root descriptors it
  used, the view records that name freed memory and those outside the pool's chunks.
- `NATIV64_IMPORT_CAP_MB=<n>` overrides the host-pointer import cap (default 2048; all imports,
  those of the last two frames included, stay within twice it).
- `NATIV64_PROFILE=1` prints, every 60 presented frames, the seconds spent in each phase of a
  submission (texture sync, write watch, hashing, uploads, recording, dump) and their counters.
- `NATIV64_OVERLAY=1` draws a performance panel in the top left corner of the window: fps and
  frame time of the presented frames, a graph of the last ~120 frame times, the 1% and 0.1% lows
  and the longest frame of the last 10 s, what limits (GPU or CPU, `?` when not measured), CPU and
  GPU ms per frame, the process RAM, VRAM used / budget with its split by use, pipelines built and
  being built, the resolution drawn -> shown, and the version. It is drawn on the CPU into a small
  RGBA image (at most 4 times a second, bitmap font in `backend/vk/overlay.rs`) and copied onto
  the swapchain image at present only, so dumps, captures, replays and hashes never contain it.
  Unset: no allocation, no pass. `NATIV64_OVERLAY_PNG=<path>` (in a test) writes the panel with
  sample numbers as a PNG.
- `NATIV64_MEM_REPORT=<seconds>` prints the memory line (heap blocks, staging, imports, view
  registry, texture entries, pipelines, image views, host memory) at most once in that period,
  from each submission rather than from presents: scene loads present nothing for minutes.
- `NATIV64_GPU_TIMES=<n>` writes a GPU timestamp before and after each compute dispatch, indirect
  execution (dispatch, draw or mesh, timed as a whole), draw and mesh dispatch (at most 16384 per
  submission) and at each end of the replay's command buffer, and prints every 60 presented
  frames and when the backend ends (a replayed capture), per frame of that period: the time of
  the submissions, of all timed commands, and of the `n` programs with the most, by pipeline
  and kind (`cs`, `cs-indirect`, `draw`, `mesh`, `draw-indirect`, `mesh-indirect`; serial,
  blob hashes, group counts of the longest). Draws of one rendering instance overlap on the
  GPU, so each one's time is only the span between its stamps.
- `NATIV64_VIEW_STATS=1` prints, at most every 30 s (on the next view the title creates), the size
  of the view registry (`descriptor.rs`), the records and new entries per second, and the time
  spent recording views (lock wait and whole call, total and max over the period), then the
  new entries by kind (constant, shader, unordered, sampler, placed shader, placed unordered)
  (new: an index given a view, fresh or reused). And one `nativ64: view stats sweep` line per
  sweep: live, free and quarantined indices after it, indices freed, heap bytes and outside
  slots read (and outside slots dropped from the set), time of the mark (step 2) and of the
  settle (step 3, under the lock).

#### Frame capture

`NATIV64_CAPTURE_FRAME=<n>` records one frame at the backend boundary (`backend/vk/capture.rs`,
format in `capture/file.rs`) so that a replay tool can run it again without the title. The window
opens right after the present that brings the presented-frame count to `n` or more and closes
after the next present; one capture per run, written then. `NATIV64_CAPTURE_DIR=<dir>` names the
directory (default `nativ64/capture-<n>` under `$XDG_CACHE_HOME`, else `~/.cache`, outside any checkout). Unset, the cost is a
thread-local flag read per execute and per read of title memory (the live-object sets, `LIVE` for resources and `LIVE_HEAPS`, are a mutex-guarded hash set updated at each creation and release, with or without a capture). A capture is derived from the
title's memory: keep it out of the repository.

- `capture.bin`: header (magic, format version, frame, device), then each `execute` (its command
  lists and the ids of the memory granules valid at its start) and the closing `present` (planes
  and the live `drawn`/skip counters of the window).
- `memory.bin`: 64 KiB granules of title memory, each with a 16-bit committed-page bitmap (one
  bit per 4 KiB page; an uncommitted page is never read), deflated; a granule of zeros has no
  bytes, and one equal to the last copy of the same address is not stored again.
- `objects.bin`: every live resource and descriptor heap, the pipelines, root signatures, command
  signatures and query heaps the commands name, each with its address, and the whole view
  registry.
- `images.bin`: the GPU-owned images at the start of the window, raw per subresource as
  `vkCmdCopyImageToBuffer` gives it (depth and stencil apart). Multisampled render images are
  skipped and logged; block-compressed ones are captured (GPU-written ones too).
- `live/frame_NNNNN_pK.png` and `live.txt`: the live planes of the closing present and their
  hashes, to compare a replay with.

What is copied: every read of title memory the backend makes is noted while the window is open,
and the first note of a granule in an execute copies it then: the whole import range at each
`GpuMemory` hit, the memory of each texture the sync looks at, the CPU read sites (index
buffers, buffer to texture copies, indirect arguments), every `committed()` that holds, and the
whole memory of every live descriptor heap and the memory behind every buffer record of the view
table at the start of each execute (a record keeps the device address it was translated to, so
nothing else reads that memory again: without it a replay reads zeros from such buffers). Shortcuts: the copy is
made while the execute is recorded, so memory the title changes between two reads in one
execute is seen at its first read; whole import ranges are copied although a draw reads less (a
larger file, never a missing byte); at the window start the host-owned images last used in the
previous or current frame, or by no draw (read only by whole-heap shaders), are noted as extra
textures with the first execute. The capture work is marked busy for the title's watchdog.

##### Replay

```
nativ64-replay <capture dir> [--out <dir>] [--passes all|<n,n,..>] [--draws] [--repeat <k>]
```

Runs the captured frame again without the title (`bin/nativ64-replay.rs`, logic in
`capture/replay.rs`, backend side in `backend/vk/restore.rs`). `--out` defaults to
`<capture dir>/replay`; the replay never captures (it clears `NATIV64_CAPTURE_*`).

1. Before Vulkan or anything heavy, it reads the header and the granule index and takes the
   addresses the capture used: every granule, every descriptor heap range and the block of every
   object, reserved in the memory table (`MAP_FIXED_NOREPLACE`, so nothing is replaced) and the
   committed pages made read-write. A range that is already mapped is a collision: the process
   runs itself again (`/proc/self/exe`, the same arguments, `NATIV64_REPLAY_TRY` counting) for a
   new address-space layout, at most 8 runs in all, then fails naming the range.
   A buffer (resource, or buffer view of memory without one) that holds a captured granule is
   taken whole, the pages the capture lacks committed and zero: the title may have none behind
   parts of it, which the live backend binds sparsely, while a replay imports a view from one
   committed run and would otherwise refuse it, so every load through it would read 0.
2. It restores the view registry (the registry sweep off) and every object in place with the
   `restore_*` functions, then opens Vulkan headless (the pipeline cache as a title run has it),
   and puts the GPU-owned images of `images.bin` back.
3. Each captured execute writes its granules into memory (only the committed pages), puts back
   the object blocks those granules cover, and runs. The present shows the planes, every frame
   being dumped under `<out>/frames` (`frame_N_pK.png`, and the `dump frame ... hash` lines on
   stderr). The frame keeps its live number (the backend counts from the capture's frame).

It prints, per present, the live counters next to the replay's, each plane's hash against
`live.txt`, then a summary:

```
present: live drawn=812 skips=pipe:0,mem:3,target:0,state:0 / replay drawn=812 skips=pipe:0,mem:3,target:0,state:0
plane 0: live 25b39ab65378b225 replay 25b39ab65378b225 MATCH
replay: 14 events, 812 drawn, planes: p0=25b39ab65378b225 p1=...
```

The exit code is 0 when everything replayed (a plane that DIFFERs is reported, not an error);
2 for bad arguments, 1 for an unreadable capture, a collision after all runs, an object or
image that could not be restored, or no Vulkan device.

Shortcuts and aids:

- `--passes all|12,40|5951-6170`: the pass map of the replayed frame
  (`NATIV64_PASS_MAP=<out>/passes`, armed before the first execute). An explicit list of
  numbers or inclusive ranges also restricts execution to those passes, while keeping state
  commands and barriers. Only their pipelines compile, synchronously at first use; other
  pipelines are neither prefetched nor compiled. There is no dependency analysis: include
  prerequisite passes explicitly when their GPU writes are needed. Unselected passes are
  marked skipped in the map, and final planes may differ from a full replay. `all` executes
  every pass with the usual pipeline prefetch and keeps every row and image. Without
  `--passes`, execution and pipeline compilation are unchanged.
  On a world frame (18 executes, 444 draws) the map alone takes 190 s (585 000 lines) and `all`
  did not finish in 500 s (2 500 PNGs): read `frame_N_passes.txt` from a run with one pass, then
  name the passes wanted.
- `--draws`: `NATIV64_DUMP_TARGETS=<out>/draws` and `NATIV64_DUMP_DRAWS=<frame>` for the replayed
  frame: one PNG per draw and dispatch (see the dump variables above).
- `--repeat <k>`: the frame runs `k` times in the same process (granules and GPU-owned images
  put back each time) and the last line says whether every plane hash was the same each time.
  Images the GPU first wrote inside the window stay as the previous run left them.
- Replay mode makes every texture that only a whole-heap shader could read in the first round
  instead of 32 MiB a frame, under the device budget instead of 7/8 of the texture budget
  (all of a world frame's textures are 8.6 GB), GPU-writable ones included, so the first
  replayed frame has them all; the live run may have
  had fewer (a difference in draws is then visible in the `drawn=` lines).
- Not captured, so not restored: multisampled render images, memory the
  backend never noted, anything the title changes between two reads in one execute.
- Pipelines compile at their first use, so a first replay on a new cache takes the compile time.

Measured on a world frame of the first title (frame 4400, NVIDIA): capture 20 s in the title
(18 executes, 22 000 granules, 4.2 GiB noted, 250 MiB written, 907 GPU-owned images in 29 MiB,
305 MiB on disk); replay 320 s on a cold pipeline cache, 28 s after; both replays gave the live
hashes of both planes and the live `drawn=444 skips=pipe:46,mem:0,target:3,state:0`.

## Milestones and chunks

Each chunk is one Sonnet agent with this spec and tests; Opus reviews after each.

**G1 — object model on the null backend (no Vulkan).** Goal: the title runs past device
creation up to its first `PresentX`, every call recorded.
1. `xobj.rs`: header, `SlotTable` with per-slot traps, refcount, `QueryInterface`. Tests:
   trap message names interface and slot, QI on listed/unlisted IIDs, release frees.
2. `D3D12XboxCreateDevice` + device table (version and IID checks, out-of-line flags at the
   offsets the inlined code reads: confirm them with `objdump -d` around the import's call
   site before writing them). `D3D12SerializeVersionedRootSignature`.
3. Then the trap loop: each round implements the slot that stopped (queues, allocators,
   lists, resources, heaps, views, fences, pipelines stored as blobs, frame pacing, `PresentX`
   recorded) until the title presents frames. `xg_xs` exports as they come.
4. Remaining `xmem`: Free/Map/MapScatter of physical pages (mmap of the memfd slots over a
   reserved range), GetWorkingSetStatistics, TransferMemory.

**G2 — Vulkan and the window (no title).**
1. `backend/vk`: instance, device choice, queue, host-pointer import, a clear replayed from a
   `CommandStream` and read back. Tests on lavapipe; CI installs Mesa's Vulkan drivers.
2. `wsi/wayland.rs` + `RawSurface` + swapchain; a small `nativ64-vkdemo` binary that opens a
   window and presents a changing clear colour (checked by running it).

**G3 — first image.** The Vulkan backend replays the title's real streams: render targets as
images, clears, copies, barriers, `PresentX` to the window, `NATIV64_DUMP_FRAMES`. Draws are
counted and skipped. Done when the title's cleared frames reach the window.

**G4 — shaders.** Spec first (`docs/shaders.md`), then decoder, IR, structuring, SPIR-V,
descriptor tracing, pipelines; draws, mesh draws and dispatches start replaying (compute and
mesh are half the title's programs). First target: the title's first splash/loading screen.
Design and chunk plan: [`docs/shaders.md`](shaders.md).

Later: queries, tiled resources (page pools), compressed
DirectStorage, the BVH builder, async overlap of CPU and GPU.
