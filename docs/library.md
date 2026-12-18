# nativ64: the host API library

`crates/nativ64` reimplements, natively on Linux x86_64, the Windows host APIs the title's
binaries import (kernel32, `api-ms-win-core-*`, `api-ms-win-crt-*`, ...). It does not depend on
the compatibility layer ("base") that loads the game: one today, possibly others later.

## Layout

- One Rust module per Windows module, named like `tools/import_map.py` normalizes it
  (lowercase, no `.dll`, API-set version suffix dropped, `-` becomes `_`):
  `api-ms-win-core-synch` -> `src/api_ms_win_core_synch.rs`.
- `src/handles.rs` (not a Windows module): the process-wide handle table and the kernel objects
  in it (events, mutexes, semaphores), the wait engine and the named-object namespace; the
  exports that use it are declared in `api_ms_win_core_synch.rs` and `api_ms_win_core_handle.rs`.
- `src/registry.rs`: `Export { module, name, addr, status }`, `Status::{Native, Stub}`,
  `lookup(module, name)`, `normalize_module`, and the C function `nativ64_lookup`.
- `src/lib.rs`: `TABLES` lists each module's `EXPORTS`; `exports()` iterates them all.
- `src/bin/nativ64-status.rs`: prints the status file for the import map
  (see "Library view" in `import-map.md`).

## Adding a function

Declare it in the module file with the `win32!` macro; the declaration is also the
registration. The macro registers each function under the API-set name and under its
`kernel32` forwarder.

```rust
win32! {
    module "api-ms-win-core-synch" => "kernel32";
    Native fn Sleep(milliseconds: u32) { /* ... */ }
}
```

Use `Stub` for a function that exists but does nothing useful yet. For a new module, create
the file and add its `EXPORTS` to `TABLES`. Write a unit test that calls through the win64
function. Then check the new tab of the map.

## COM objects (`src/com.rs`)

Host objects the title calls through vtables (GameInput, the game runtime, D3D12) share one
toolkit. `Guid` is the Windows layout; `ComObject<V, T>` is `#[repr(C)]`: vtable pointer first,
then an atomic reference count, the IIDs it answers to and the payload `T`
(`ComObject::create(&VTBL, &IIDS, data)` returns a raw pointer with count 1). `IUnknownVtbl<V, T>`
provides `QueryInterface` (IUnknown and the listed IIDs; `E_NOINTERFACE`, `E_POINTER` for NULL
`out` or IID, `out` always cleared), `AddRef`, and `Release` (frees the object at zero).
To declare an interface: a `#[repr(C)]` vtable struct whose first field is `IUnknownVtbl<V, T>`
(initialised with `IUnknownVtbl::new()`), then one `unsafe extern "win64" fn(*mut ComObject<V, T>, ..)`
per method in published order; fill a `static`. Tests call through the vtable
(`gameinput.rs` is the model). Interfaces that inherit another's methods repeat them first in
their own vtable struct.

The game runtime (`xgameruntime.rs`) serves its APIs from `QueryApiImpl(api, iid)`: the system
API, the user provider (`xuser.rs`: one offline local user "Player", signed in, every privilege)
and the task queue / async provider (`xasync.rs`: queues with manual, thread-pool, serialized and
immediate ports, async blocks completed through the block's queue; the minimum the user path
needs), plus the local game save provider (`xgamesave.rs`). Their objects are `Table<N>`s of untyped slots built with `table!`; a slot with no method
is `slot_trap::<AREA, SLOT>` which logs the area and slot once and answers `E_NOTIMPL`. Every
other API is refused and logged.

XGameSave implements slots 3-29 (initialization, quota, container metadata/deletion,
blob metadata/reads and transactional updates, including async results). The GUIDs and
slot order were inspected as ABI facts in the reference loader's `xgamesave.rs`;
[Microsoft's reference](https://learn.microsoft.com/gaming/gdk/docs/reference/system/xgamesave/xgamesave_members)
defines the public signatures, structures and errors. Trailing unknown slots log once
and return `E_NOTIMPL`. `--trace-imports` also prints one method name per save provider
call, without any save names, paths or payloads.

Local saves live at `$XDG_DATA_HOME/nativ64/saves/<key>` (default base
`$HOME/.local/share`). This revision has no manifest identity reader: `<key>` is a
stable hash of the registered package executable path and the API's SCID. Moving the
package changes that key. Each `c-<container key>` directory holds the original `name`,
`display`, `names/<blob key>` and `blobs/<blob key>` files. Original names are checked
on lookup to refuse hash collisions and never become path components. Unsubmitted
writes stay in leased `.update-*` directories, with a 16 MiB payload limit per update.
Commit builds and syncs a `.pending-*` directory, then publishes it with atomic rename
(or Linux `renameat2(RENAME_EXCHANGE)` for replacement). Reopening removes interrupted
pending versions and abandoned updates while retaining live leases and committed saves.
The file system must support atomic directory exchange. A process-shared file lock
serializes commits; callbacks run after it is released. Quota is the minimum of
256 MiB minus committed blob usage and available disk space. Reads hold file snapshots
and copy directly into the caller's buffer; the provider keeps no payload cache.

Diagnostics on stderr are off unless `NATIV64_LOG` lists channels (comma separated, read once):
`debug` echoes the strings passed to `OutputDebugString*` and the `LoadLibrary*` calls that fail, `seh` prints each exception as its
dispatch starts (software ones too) with its callers (return addresses as `module+offset`; in
`gameassembly.dll` also the nearest IL2CPP method, named through the runtime's own C API), `crt` prints each
invalid parameter the C runtime rejects with the nativ64 function that raised it, `file` prints each
`CreateDirectoryW` call and each failed `CreateFileW` with its path and error, `life` prints `PostQuitMessage`, `DestroyWindow`, host activation changes and the process end code, `all` turns on every channel.
`NATIV64_KEY_SCRIPT` also takes `focus:0|1@s` (the window loses / gains the focus) and `size:min|restore@s`.

`ntdll` (`src/ntdll.rs`) has `NtQueryDirectoryFile`, which a .NET runtime's directory enumeration P/Invokes: it
lists the directory a `CreateFileW` handle opened (host entries of that directory, `.` and `..` first, the rest sorted),
for information classes 1-3, synchronously (event and APC ignored), with the optional wildcard pattern of the first call.

`api-ms-win-core-threadpool` (`src/api_ms_win_core_threadpool.rs`) serves the system thread pool's
work objects and timer objects: `CreateThreadpoolWork`, `SubmitThreadpoolWork`,
`WaitForThreadpoolWorkCallbacks`, `CloseThreadpoolWork`, `CreateThreadpoolTimer`,
`SetThreadpoolTimer`, `SetThreadpoolTimerEx`, `IsThreadpoolTimerSet`,
`WaitForThreadpoolTimerCallbacks`, `CloseThreadpoolTimer`, `CallbackMayRunLong`,
`DisassociateCurrentThreadFromCallback` and the default environment's
`Initialize`/`DestroyThreadpoolEnvironment`. One process-wide pool is made on the first submission
or timer firing with `min(CPUs, 500)` host threads running guest callbacks between the thread hooks,
a FIFO queue, and one extra thread per `CallbackMayRunLong` call while every worker is busy; nothing
creates a thread per item. An environment naming a custom pool, cleanup group, cancel or finalization
callback, activation context, flags or a priority is refused with `ERROR_INVALID_PARAMETER` and one
log line naming the field. `CloseThreadpoolWork` drops the handle at once and the object after its
last callback returns. A timer is driven by one process-wide scheduler thread that queues its
callback onto the same pool: a negative FILETIME is relative in 100 ns units, zero or a positive
FILETIME is absolute since 1601 (UTC), a zero period fires once and a positive period repeats until
the timer is cancelled (`SetThreadpoolTimer` with a NULL due time); a NULL due time stops new
callbacks while callbacks already queued still run, and `WaitForThreadpoolTimerCallbacks` with
cancel drops queued callbacks but does not itself cancel the timer. `IsThreadpoolTimerSet` follows
whether the most recent set passed a non-NULL due time; `SetThreadpoolTimerEx` returns TRUE when
the timer's previous state was "set" and no callback is queued or running (MSDN's remark, and
Wine's `tp_set_timer` returns its `timer_set` flag, which stays TRUE after a one-shot fires), and
FALSE when the timer was never set or its callback is in progress or about to commence.
`msWindowLength` is accepted and has no effect (callbacks fire at the due time). The scheduler
thread is one per process, started by the first successful `SetThreadpoolTimer*` call and never
retired; a failed start is retried on the next call and leaves that timer's pending state clear,
and the scheduler catches a host panic, logs it once and keeps running (a firing in progress at
that moment may be missed). Generations are assigned while the timer's `schedule` mutex is held,
so generation-number order equals commit order. Replacing, cancelling or closing a timer prunes
its stale scheduler-heap entries at once, one-directionally by generation: a call preempted before
its push only ever removes entries older than its own generation, and re-checks the current
generation before pruning or pushing, so it cannot erase the current or a newer generation's
entry. `CloseThreadpoolTimer` drops the
handle at once and stops future firings; queued callbacks may still run, a running callback
finishes, and the object is released after its last callback returns. A host panic inside a
callback is caught at the worker, accounted for, logged once, and the worker returns to the pool.
Workers live until the process exits: there is no idle retirement and the pool never shrinks, so
a `CallbackMayRunLong` storm leaves up to 500 guest stacks reserved for the process's lifetime; a
title that never calls it stays at `min(CPUs, 500)` threads. Waits and I/O completion ports are
not implemented.

`steam_api64` (`src/steam_api64.rs`) is an offline Steamworks client: `SteamAPI_Init` succeeds, the title is
reported as started by Steam, interface getters return a zeroed object, `GetSteamID` returns one fixed local account,
name/language/country getters return text, and any other `Steam*` function `GetProcAddress` asks for is a no-op
returning 0 (no result, false, empty). Callbacks never fire. A shipped `steam_api64.dll` is not mapped unless
`NATIV64_PRELOAD_DLLS` names it.

`NATIV64_OUTPUT=WxH` selects the virtual output size (default `1920x1080`), read once on
the first display query. Both dimensions must be decimal integers in `1..=16384`, separated
by a lowercase `x`, with no spaces; missing means the default, invalid (including empty or
non-UTF-8) warns once and uses the default. For example, `NATIV64_OUTPUT=1280x720` advertises
720p. The virtual output exposes one progressive 60 Hz SDR mode at that size, independently
of the host monitor. See [the display query audit](gpu.md#virtual-console-and-output).

`NATIV64_SLOW_FRAME_STEP_MS=<ms>` (default `33`, `0` turns it off, at most `1000`; read once)
paces the performance counter while frames are very slow, so that a title does not move its
simulation much further per frame than it was made to. It only acts after a frame longer than
100 ms: the next one sees at most the step, then a counter 256 times slower than real time, and
real time again if it lasts more than 10 s. Frames are the frame clock's origin waits
(`WaitFrameEventX`), so a title without them is not affected. `QueryPerformanceCounter`,
`_Query_perf_counter` (`std::chrono::steady_clock`), DXGI frame statistics and the audio
clock's counter position follow; tick counts, `timeGetTime`, the system time, wait timeouts and
audio playback stay in real time, so the counter falls further behind them for as long as frames
stay slow. A title thread that waits on the counter can be late by up to 10 s.

`NATIV64_CONSOLE=x|s` selects the console profile the title is told it runs on, read once on
the first query. The default is `s`; any other value warns once and uses `s`. A larger output
override does not change it, and the profile does not change the output. Every report follows
the one profile (`nativ64::output::console`):

| Report | `s` (Series S, Lockhart) | `x` (Series X, Anaconda) |
|---|---|---|
| Registry `ConsoleMode` (below) | `0x60` | `0x64` |
| `xgameruntime!XSystemGetDeviceType` | `6` | `7` |
| `GlobalMemoryStatusEx` cap | 7776 MiB | 13824 MiB |
| `XMemGetWorkingSetStatistics` title / GPU-optimal limit | 7776 / 0 MiB | 13824 / 10240 MiB |
| `XMemTransferMemory` ceiling (standard pool) | 7776 MiB | 3584 MiB |
| DXGI adapter dedicated video / shared memory | 0 / 7776 MiB | 10240 / 3584 MiB |
| Texture XOR addressing (pipes / packers) | 8 / 4 | 32 / 8 |

The linked GDK device-type thunk reads HKLM's
`Software\Microsoft\Windows NT\CurrentVersion\OEM`, DWORD `ConsoleMode`.
The registry is in memory (create, open, set, query, enumerate and delete keys and values, `W` and `A`
forms); HKLM's OEM key is the only seeded content. Changes under HKCU are written to
`$XDG_DATA_HOME/nativ64/registry-hkcu.txt` so a title's preferences survive a restart. Direct `xgameruntime!XSystemGetDeviceType` imports answer
the same model; no guessed COM slot is installed in the system provider.
`GlobalMemoryStatusEx` caps physical RAM and available RAM to the profile's title allowance
(and to the host's capacity). These are reported capacities, not allocation or residency
enforcement: Series X reports more memory than the 10 GB the project allows itself. The title
chooses its internal rendering resolution and which packages it loads.

`GameInput.dll` is imported by ordinal: `src/gameinput.rs` has an `ORDINALS` table like
`ws2_32`, wired in `lookup_ordinal`. It exposes an `IGameInput` with one virtual gamepad (always
connected; device callbacks enumerate it, readings answer `GetGamepadState`). Buttons come from
`NATIV64_INPUT_SCRIPT` (`<mask hex>@<seconds>[+<duration>]`, comma separated, seconds from the
first reading query, default hold 0.3 s: `4@25,4@35` presses A twice) and from
`gameinput::set_keyboard_buttons`, which the Wayland window backend calls from its keyboard
events (OR-ed with the script and physical gamepad).
Keyboard and mouse (`src/keyboard.rs`): the Wayland backend turns `wl_keyboard` and `wl_pointer` events into
`WM_KEYDOWN`/`WM_KEYUP` (repeats included), `WM_MOUSEMOVE`, the button and wheel messages, with the key table
behind `GetKeyState`/`GetAsyncKeyState`, `GetCursorPos`, `MapVirtualKey*` and `ToUnicode` (US layout, evdev codes;
the window sits at the screen origin). `TranslateMessage` posts `WM_CHAR`. A raw input registration
(`RegisterRawInputDevices`, mouse and keyboard classes) also gets `WM_INPUT`, answered by `GetRawInputData`
(`RIDEV_NOLEGACY` drops the legacy message); `GetRawInputDeviceList` reports one mouse and one keyboard.
`NATIV64_KEY_SCRIPT` drives the same path unattended: comma-separated `<vk hex>@<seconds>[+<duration>]`,
`click:<x>:<y>@<seconds>` and `move:<x>:<y>@<seconds>` entries, seconds from the first poll after the window
exists (`0d@40`: Enter at 40 s).
`NATIV64_INPUT_FIFO=<path>` injects presses live for unattended runs: the named pipe is created at
startup if missing and read by a background thread. Each line is `<mask hex>[+<seconds>]` (the
script syntax without `@time`, default hold 0.3 s); several events per line, space or comma
separated, are pressed in sequence with 0.3 s gaps, after any press still queued. Bad lines are
logged once and ignored. Presses are OR-ed like the others and logged with a `(fifo)` suffix.
Usage: `echo 8 > $NATIV64_INPUT_FIFO` (B), `echo "4 4" > $FIFO`, `echo 20+1 > $FIFO`.
Masks: Menu 0x1, View 0x2, A 0x4, B 0x8, X 0x10, Y 0x20, dpad up 0x40 / down 0x80 / left 0x100 /
right 0x200, left / right shoulder 0x400 / 0x800. Keys are raw evdev codes, i.e. physical
positions of a QWERTY layout (the keymap is ignored); key repeat is ignored and focus loss
releases keyboard buttons.
Enter / Space = A; Escape / Backspace = B; X = X; Y = Y; arrows = dpad; Tab = View; M = Menu;
Q / E = left / right shoulder (0x400 / 0x800). Sticks and triggers have no keyboard bindings.
Reading callbacks are stored and never fire; history includes changes to buttons, sticks and triggers.

On first GameInput use, a background thread opens the first accessible `/dev/input/event*`
device advertising `BTN_SOUTH` and `ABS_X`, in numeric event-node order (`event2` before
`event10`). Set `NATIV64_GAMEPAD=0` before first use to disable physical input (keyboard
and script still work). The reader uses a 64 KiB stack and one
nonblocking input fd, polling it together with an inotify watch on `/dev/input`
(`IN_CREATE | IN_ATTRIB`). It scans at startup and on directory notifications when no pad
is selected, with no periodic rescans. Unplugging clears its state; discovery waits for
the next notification. If the watch cannot be installed, the reader logs the error and exits.
The virtual device remains connected throughout.
Steam Input may expose a virtual pad that is selected first: set `NATIV64_GAMEPAD=0` or
close Steam if this is unwanted. Tests/CI calling `GameInputCreate` should set
`NATIV64_GAMEPAD=0`; crate unit tests and processes with `RUST_TEST_THREADS` set also skip
the reader. `cfg(test)` alone does not cover external integration tests.
The user must be in the `input` group or have a uaccess rule granting read access to the
device; inaccessible devices are skipped.

| Linux evdev input | GameInput output |
|---|---|
| `BTN_SOUTH` / `BTN_EAST` / `BTN_WEST` / `BTN_NORTH` | A / B / X / Y |
| `BTN_TL` / `BTN_TR` | Left / right shoulder (LB / RB) |
| `BTN_SELECT` / `BTN_START` | View / Menu |
| `BTN_THUMBL` / `BTN_THUMBR` | Left / right stick button (0x1000 / 0x2000) |
| `ABS_HAT0X/Y` or `BTN_DPAD_*` | D-pad (both sources are OR-ed) |
| `ABS_Z` / `ABS_RZ` (fallback: `ABS_BRAKE` / `ABS_GAS`) | Left / right trigger, 0..1 |
| `ABS_X/Y` / `ABS_RX/RY` | Left / right stick, -1..1; Y up is positive |

Axes use the `EVIOCGABS` minimum and maximum, clamp to the output range, and apply no
deadzone. Stick zero is the integer midpoint; each half is scaled to its endpoint.
Physical buttons are OR-ed with keyboard and script buttons; sticks and triggers come from
the physical pad and return to zero on disconnect. Missing axes stay at zero; trigger
fallbacks are used only when the corresponding Z/RZ axis is absent, except on generic HID
pads with neither RX nor RY and with both Z/RZ axes: Z/RZ then drive the right stick,
and BRAKE/GAS drive the left/right triggers (e.g. Xbox Bluetooth hid-generic, DirectInput,
and 8BitDo D mode).

## Windowing (`src/windowing.rs`)

`ext-ms-win-rtcore-ntuser-{window,window-ansi,message,message-ansi}` (also exported under
`user32`) share `windowing.rs`: class registry (atoms from `0xC000`, case-insensitive names,
`ERROR_CLASS_ALREADY_EXISTS` / `ERROR_INVALID_PARAMETER`), window table (HWNDs from `0x10000`,
distinct from kernel handles) and one message queue per thread. `CreateWindowExA` calls the
class procedure synchronously: `WM_NCCREATE` (FALSE aborts, NULL), `WM_CREATE` (-1 aborts), then
`WM_SIZE`, `WM_MOVE`, and `ShowWindow` for `WS_VISIBLE`. `ShowWindow` sends `WM_SHOWWINDOW`,
`WM_SIZE`, `WM_ACTIVATE`. `PeekMessageA` never blocks (hwnd / range filters, `PM_REMOVE`).
`DefWindowProcA`: `WM_NCCREATE` -> TRUE, `WM_CLOSE` -> destroy (`WM_DESTROY`, `WM_NCDESTROY`).
Skipped: `WM_GETMINMAXINFO`, `WM_NCCALCSIZE`, `WM_WINDOWPOSCHANGING/CHANGED`, non-client area,
focus chains, paint/timer, sent messages, `W` variants, `WM_CHAR` from `TranslateMessage`.
The host seam is the `WindowBackend` trait (`on_create`, `on_show`, `on_destroy`,
`poll_events`); only `HeadlessBackend` exists, the Wayland/X11 Vulkan surface comes later.

## File paths (rule for the file APIs)

A Win32 namespace prefix before a drive (`\\?\C:\`, `\??\C:\`, `\\.\C:\`) is dropped first (devices and UNC
paths keep theirs). `\` maps to `/`; a drive prefix (`G:`) is dropped. Reads search a list of directories: the package
root (the exe's directory) first, then the extra directories set with
`nativ64::paths::set_extra_package_dirs` (`nativ64-run --data DIR`, repeatable), then those of the
environment variable `NATIV64_PACKAGE_DIRS` (colon-separated, empty entries ignored). The first
directory where the path exists wins (each component is matched ignoring case when the exact name
is missing); when none has it, the package-root mapping is returned. A path starting with `/` as
written is a host path. The package directories are never written: writes go to
`$XDG_DATA_HOME/nativ64/<exe stem>` (default `~/.local/share`). `nativ64::paths` implements the
read side (`map_read_path`, `package_dirs`), plus `package_root` and `write_dir`.

Guest DLLs the base mapped are registered with `nativ64::process::register_module` (name, base,
export lookup): `GetModuleHandle*` returns their real base and `GetProcAddress` resolves their
exports.

## ABI rules

- Every export is `unsafe extern "win64"`: the Windows x64 convention, whatever the host's.
- Use Windows sizes: `DWORD` = `u32`, `BOOL` = `i32`, `LONG` = `i32` (never `i64`; Linux
  `long` is 64-bit), `LONGLONG` = `i64`, `HANDLE` = pointer-sized.
- Strings are UTF-16 (`u16`) for `W` functions; `A` functions take the ANSI code page.
- Failures return the documented value and set the error with `set_last_error` (read back by
  `GetLastError`, thread-local), e.g. `ERROR_NOACCESS` (998) for a bad pointer.
- Never unwind across the boundary: no panics in exports.

## Base adapters

A base plugs in through a thin adapter. It must:

1. For each import `module!function` (or ordinal) of the loaded binaries, call
   `nativ64_lookup(module, name)` (C) or `nativ64::lookup` (Rust). Module names may be given
   as in the import table; the library normalizes them.
2. Patch the returned address into the import thunk. NULL means "not implemented here":
   the base falls back to its own implementation or traps.
3. Call the functions with the win64 convention (on Linux, the base's thunk or JIT must
   handle the switch from System V).
4. Own what the library does not: loading PE images, TLS setup, and anything outside the
   Windows host APIs (Direct3D, GPU).

### Main module

A base that loads the main image tells the library where it is, once, after mapping and before
running the entry point: Rust `nativ64::process::set_main_module(base, path)` (`path` is UTF-8,
the file's path as the base knows it). `GetModuleHandle(NULL)`, `GetModuleFileName(NULL, ...)`
and `GetModuleHandle(<exe name>)` read it. Without it they fail with `ERROR_MOD_NOT_FOUND`.
The library gives host modules (kernel32, `api-ms-win-*`, ...) synthetic handles for
`LoadLibraryEx`/`GetProcAddress`; other DLLs are not found.
