//! `dxgi.dll`: the factory, one adapter (the Vulkan device), one 1920x1080@60 output, the
//! `IDXGIDevice` view of a Direct3D 11 device and the swapchain.
//!
//! One vtable serves every revision of an interface (`IDXGIFactory` .. `IDXGIFactory7`): the
//! table is the longest one, and the object answers all the ids. Methods not written here log
//! once and return `E_NOTIMPL` (see `com`).

use super::com::*;
use super::names::*;
use super::show;
use nativ64::windowing::window_client_size;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;

type Pv = *mut c_void;

const fn g(a: u32, b: u16, c: u16, d: [u8; 8]) -> Guid {
    Guid::new(a, b, c, d)
}

pub const IID_FACTORY: Guid = g(
    0x7b7166ec,
    0x21c7,
    0x44ae,
    [0xb2, 0x1a, 0xc9, 0xae, 0x32, 0x1a, 0xe3, 0x69],
);
pub const IID_DXGI_DEVICE: Guid = g(
    0x54ec77fa,
    0x1377,
    0x44e6,
    [0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c],
);
pub const IID_ADAPTER: Guid = g(
    0x2411e7e1,
    0x12ac,
    0x4ccf,
    [0xbd, 0x14, 0x97, 0x98, 0xe8, 0x53, 0x4d, 0xc0],
);

const IID_OBJECT: Guid = g(
    0xaec22fb8,
    0x76f3,
    0x4639,
    [0x9b, 0xe0, 0x28, 0xeb, 0x43, 0xa6, 0x7a, 0x2e],
);
const IID_SUBOBJECT: Guid = g(
    0x3d3e0379,
    0xf9de,
    0x4d58,
    [0xbb, 0x6c, 0x18, 0xd6, 0x29, 0x92, 0xf1, 0xa6],
);

/// The ids of the factory interfaces, `IDXGIFactory` to `IDXGIFactory7`.
pub static FACTORY_IIDS: [Guid; 9] = [
    IID_OBJECT,
    IID_FACTORY,
    g(
        0x770aae78,
        0xf26f,
        0x4dba,
        [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    ),
    g(
        0x50c83a1c,
        0xe072,
        0x4c48,
        [0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0],
    ),
    g(
        0x25483823,
        0xcd46,
        0x4c7d,
        [0x86, 0xca, 0x47, 0xaa, 0x95, 0xb8, 0x37, 0xbd],
    ),
    g(
        0x1bc6ea02,
        0xef36,
        0x464f,
        [0xbf, 0x0c, 0x21, 0xca, 0x39, 0xe5, 0x16, 0x8a],
    ),
    g(
        0x7632e1f5,
        0xee65,
        0x4dca,
        [0x87, 0xfd, 0x84, 0xcd, 0x75, 0xf8, 0x83, 0x8d],
    ),
    g(
        0xc1b6694f,
        0xff09,
        0x44a9,
        [0xb0, 0x3c, 0x77, 0x90, 0x0a, 0x0a, 0x1d, 0x17],
    ),
    g(
        0xa4966eed,
        0x76db,
        0x44da,
        [0x84, 0xc1, 0xee, 0x9a, 0x7a, 0xfb, 0x20, 0xa8],
    ),
];

/// `IDXGIAdapter` .. `IDXGIAdapter4`.
static ADAPTER_IIDS: [Guid; 6] = [
    IID_OBJECT,
    IID_ADAPTER,
    g(
        0x29038f61,
        0x3839,
        0x4626,
        [0x91, 0xfd, 0x08, 0x68, 0x79, 0x01, 0x1a, 0x05],
    ),
    g(
        0x0aa1ae0a,
        0xfa0e,
        0x4b84,
        [0x86, 0x44, 0xe0, 0x5f, 0xf8, 0xe5, 0xac, 0xb5],
    ),
    g(
        0x645967a4,
        0x1392,
        0x4310,
        [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
    ),
    g(
        0x3c8d99d1,
        0x4fbf,
        0x4181,
        [0xa8, 0x2c, 0xaf, 0x66, 0xbf, 0x7b, 0xd2, 0x4e],
    ),
];

/// `IDXGIOutput` .. `IDXGIOutput6`.
static OUTPUT_IIDS: [Guid; 7] = [
    IID_OBJECT,
    g(
        0xae02eedb,
        0xc735,
        0x4690,
        [0x8d, 0x52, 0x5a, 0x8d, 0xc2, 0x02, 0x13, 0xaa],
    ),
    g(
        0x00cddea8,
        0x939b,
        0x4b83,
        [0xa3, 0x40, 0xa6, 0x85, 0x22, 0x66, 0x66, 0xcc],
    ),
    g(
        0x595e39d1,
        0x2724,
        0x4663,
        [0x99, 0xb1, 0xda, 0x96, 0x9d, 0xe2, 0x83, 0x64],
    ),
    g(
        0x8a6bb301,
        0x7e7e,
        0x41f4,
        [0xa8, 0xe0, 0x5b, 0x32, 0xf7, 0xf9, 0x9b, 0x18],
    ),
    g(
        0xdc7dca35,
        0x2196,
        0x414d,
        [0x9f, 0x53, 0x61, 0x78, 0x84, 0x03, 0x2a, 0x60],
    ),
    g(
        0x068346e8,
        0xaaec,
        0x4b84,
        [0xad, 0xd7, 0x13, 0x7f, 0x51, 0x3f, 0x77, 0xa1],
    ),
];

/// `IDXGIDevice` .. `IDXGIDevice4`.
pub static DEVICE_IIDS: [Guid; 6] = [
    IID_OBJECT,
    IID_DXGI_DEVICE,
    g(
        0x77db970f,
        0x6276,
        0x48ba,
        [0xba, 0x28, 0x07, 0x01, 0x43, 0xb4, 0x39, 0x2c],
    ),
    g(
        0x05008617,
        0xfbfd,
        0x4051,
        [0xa7, 0x90, 0x14, 0x48, 0x84, 0xb4, 0xf6, 0xa9],
    ),
    g(
        0x6007896c,
        0x3244,
        0x4afd,
        [0xbf, 0x18, 0xa6, 0xd3, 0xbe, 0xda, 0x50, 0x23],
    ),
    g(
        0x95b4f95f,
        0xd8da,
        0x4ca4,
        [0x9e, 0xe6, 0x3b, 0x76, 0xd5, 0x96, 0x8a, 0x10],
    ),
];

/// `IDXGISwapChain` .. `IDXGISwapChain4`.
static SWAPCHAIN_IIDS: [Guid; 7] = [
    IID_OBJECT,
    IID_SUBOBJECT,
    g(
        0x310d36a0,
        0xd2e7,
        0x4c0a,
        [0xaa, 0x04, 0x6a, 0x9d, 0x23, 0xb8, 0x88, 0x6a],
    ),
    g(
        0x790a45f7,
        0x0d42,
        0x4876,
        [0x98, 0x3a, 0x0a, 0x55, 0xcf, 0xe6, 0xf4, 0xaa],
    ),
    g(
        0xa8be2ac4,
        0x199f,
        0x4946,
        [0xb3, 0x31, 0x79, 0x59, 0x9f, 0xb9, 0x8d, 0xe7],
    ),
    g(
        0x94d99bdb,
        0xf1f8,
        0x4ab0,
        [0xb2, 0x36, 0x7d, 0xa0, 0x17, 0x0e, 0xda, 0xb1],
    ),
    g(
        0x3d585d5a,
        0xbd4a,
        0x489e,
        [0xb1, 0xf4, 0x3d, 0xbc, 0xb6, 0x45, 0x2f, 0xfb],
    ),
];

/// The only display mode set: width, height, refresh numerator.
const MODES: [(u32, u32, u32); 3] = [(1920, 1080, 60), (1600, 900, 60), (1280, 720, 60)];

// ----------------------------------------------------------------------------- helpers

unsafe fn put_str(dst: *mut u16, cap: usize, s: &str) {
    let mut n = 0;
    for u in s.encode_utf16().take(cap - 1) {
        *dst.add(n) = u;
        n += 1;
    }
    *dst.add(n) = 0;
}

unsafe fn w32(base: *mut u8, off: usize, v: u32) {
    (base.add(off) as *mut u32).write_unaligned(v)
}
unsafe fn w64(base: *mut u8, off: usize, v: u64) {
    (base.add(off) as *mut u64).write_unaligned(v)
}
unsafe fn r32(base: *const u8, off: usize) -> u32 {
    (base.add(off) as *const u32).read_unaligned()
}
unsafe fn r64(base: *const u8, off: usize) -> u64 {
    (base.add(off) as *const u64).read_unaligned()
}

unsafe fn give(obj: Pv, iid: *const Guid, out: *mut Pv) -> HRESULT {
    // `obj` carries the creator's reference; `query_into` adds one for the title.
    let hr = query_into(obj, iid, out);
    release(obj);
    hr
}

// SetPrivateData(guid, size, data), SetPrivateDataInterface(guid, iface), GetPrivateData.
unsafe extern "win64" fn set_private(
    _t: Pv,
    _g: *const Guid,
    _n: u32,
    _d: *const c_void,
) -> HRESULT {
    S_OK
}
unsafe extern "win64" fn set_private_if(_t: Pv, _g: *const Guid, _o: Pv) -> HRESULT {
    S_OK
}
unsafe extern "win64" fn get_private(
    _t: Pv,
    _g: *const Guid,
    n: *mut u32,
    _d: *mut c_void,
) -> HRESULT {
    if !n.is_null() {
        *n = 0;
    }
    DXGI_ERROR_NOT_FOUND
}
unsafe extern "win64" fn ok0(_t: Pv) -> HRESULT {
    S_OK
}
unsafe extern "win64" fn ret_true(_t: Pv) -> u32 {
    1
}
unsafe extern "win64" fn ret_false(_t: Pv) -> u32 {
    0
}

fn common() -> [(&'static str, usize); 3] {
    [
        ("SetPrivateData", set_private as *const () as usize),
        (
            "SetPrivateDataInterface",
            set_private_if as *const () as usize,
        ),
        ("GetPrivateData", get_private as *const () as usize),
    ]
}

// ----------------------------------------------------------------------------- factory

pub struct Factory {
    flags: u32,
}

static FACTORY_VT: Table = Table::new();

fn factory_vt() -> &'static [usize] {
    FACTORY_VT.get(|| {
        let mut o = common().to_vec();
        o.extend_from_slice(&[
            ("GetParent", get_parent_none as *const () as usize),
            ("EnumAdapters", f_enum_adapters as *const () as usize),
            ("MakeWindowAssociation", f_make_assoc as *const () as usize),
            ("GetWindowAssociation", f_get_assoc as *const () as usize),
            ("CreateSwapChain", f_create_swapchain as *const () as usize),
            ("EnumAdapters1", f_enum_adapters as *const () as usize),
            ("IsCurrent", ret_true as *const () as usize),
            ("IsWindowedStereoEnabled", ret_false as *const () as usize),
            (
                "CreateSwapChainForHwnd",
                f_create_for_hwnd as *const () as usize,
            ),
            ("GetCreationFlags", f_flags as *const () as usize),
            ("EnumAdapterByLuid", f_by_luid as *const () as usize),
            ("CheckFeatureSupport", f_check_feature as *const () as usize),
            (
                "EnumAdapterByGpuPreference",
                f_by_pref as *const () as usize,
            ),
        ]);
        vtable(DXGI_FACTORY, &o)
    })
}

/// A new factory with one reference.
pub fn new_factory(flags: u32) -> Pv {
    Obj::new(DXGI_FACTORY, factory_vt(), &FACTORY_IIDS, Factory { flags }) as Pv
}

unsafe extern "win64" fn get_parent_none(_t: Pv, _iid: *const Guid, out: *mut Pv) -> HRESULT {
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "win64" fn f_enum_adapters(_t: Pv, i: u32, out: *mut Pv) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if i != 0 {
        return DXGI_ERROR_NOT_FOUND;
    }
    *out = new_adapter();
    S_OK
}
unsafe extern "win64" fn f_by_luid(_t: Pv, _luid: u64, iid: *const Guid, out: *mut Pv) -> HRESULT {
    give(new_adapter(), iid, out)
}
unsafe extern "win64" fn f_by_pref(
    _t: Pv,
    i: u32,
    _pref: u32,
    iid: *const Guid,
    out: *mut Pv,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if i != 0 {
        return DXGI_ERROR_NOT_FOUND;
    }
    give(new_adapter(), iid, out)
}
unsafe extern "win64" fn f_make_assoc(_t: Pv, _hwnd: usize, _flags: u32) -> HRESULT {
    S_OK
}
unsafe extern "win64" fn f_get_assoc(_t: Pv, hwnd: *mut usize) -> HRESULT {
    if !hwnd.is_null() {
        *hwnd = 0;
    }
    S_OK
}
unsafe extern "win64" fn f_flags(t: Pv) -> u32 {
    data_of::<Factory>(t, DXGI_FACTORY).map_or(0, |f| f.flags)
}
unsafe extern "win64" fn f_check_feature(
    _t: Pv,
    feature: u32,
    data: *mut u32,
    size: u32,
) -> HRESULT {
    // DXGI_FEATURE_PRESENT_ALLOW_TEARING = 0: not supported (a windowed, vsynced path).
    if feature == 0 && size >= 4 && !data.is_null() {
        *data = 0;
        return S_OK;
    }
    E_INVALIDARG
}

unsafe extern "win64" fn f_create_swapchain(
    _t: Pv,
    device: Pv,
    desc: *const u8,
    out: *mut Pv,
) -> HRESULT {
    if desc.is_null() || out.is_null() {
        return E_POINTER;
    }
    // DXGI_SWAP_CHAIN_DESC
    let d = SwapDesc {
        width: r32(desc, 0),
        height: r32(desc, 4),
        format: r32(desc, 16),
        usage: r32(desc, 36),
        buffers: r32(desc, 40),
        hwnd: r64(desc, 48) as usize,
        effect: r32(desc, 60),
        flags: r32(desc, 64),
        windowed: r32(desc, 56) != 0,
    };
    create_swapchain(device, d, out)
}

unsafe extern "win64" fn f_create_for_hwnd(
    _t: Pv,
    device: Pv,
    hwnd: usize,
    desc: *const u8,
    full: *const u8,
    _restrict: Pv,
    out: *mut Pv,
) -> HRESULT {
    if desc.is_null() || out.is_null() {
        return E_POINTER;
    }
    // DXGI_SWAP_CHAIN_DESC1
    let d = SwapDesc {
        width: r32(desc, 0),
        height: r32(desc, 4),
        format: r32(desc, 8),
        usage: r32(desc, 24),
        buffers: r32(desc, 28),
        hwnd,
        effect: r32(desc, 36),
        flags: r32(desc, 44),
        windowed: full.is_null() || r32(full, 16) != 0,
    };
    create_swapchain(device, d, out)
}

// ----------------------------------------------------------------------------- adapter

static ADAPTER_VT: Table = Table::new();

fn adapter_vt() -> &'static [usize] {
    ADAPTER_VT.get(|| {
        let mut o = common().to_vec();
        o.extend_from_slice(&[
            ("GetParent", child_get_factory as *const () as usize),
            ("EnumOutputs", a_enum_outputs as *const () as usize),
            ("GetDesc", a_get_desc as *const () as usize),
            (
                "CheckInterfaceSupport",
                a_check_support as *const () as usize,
            ),
            ("GetDesc1", a_get_desc1 as *const () as usize),
            ("GetDesc2", a_get_desc2 as *const () as usize),
            ("QueryVideoMemoryInfo", a_query_memory as *const () as usize),
            ("SetVideoMemoryReservation", a_reserve as *const () as usize),
        ]);
        vtable(DXGI_ADAPTER, &o)
    })
}

pub fn new_adapter() -> Pv {
    Obj::new(DXGI_ADAPTER, adapter_vt(), &ADAPTER_IIDS, ()) as Pv
}

/// `GetParent` of an adapter, an output, a swapchain: a factory.
unsafe extern "win64" fn child_get_factory(_t: Pv, iid: *const Guid, out: *mut Pv) -> HRESULT {
    if out.is_null() || iid.is_null() {
        return E_POINTER;
    }
    give(new_factory(0), iid, out)
}

unsafe extern "win64" fn a_enum_outputs(_t: Pv, i: u32, out: *mut Pv) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if i != 0 {
        return DXGI_ERROR_NOT_FOUND;
    }
    *out = new_output();
    S_OK
}

/// Fills a `DXGI_ADAPTER_DESC` (304 bytes) and returns the address after it.
unsafe fn fill_adapter_desc(p: *mut u8) {
    let a = show::adapter();
    std::ptr::write_bytes(p, 0, 304);
    put_str(p as *mut u16, 128, &a.name);
    w32(p, 256, a.vendor_id);
    w32(p, 260, a.device_id);
    w32(p, 264, 0); // SubSysId
    w32(p, 268, 0); // Revision
    w64(p, 272, a.vram); // DedicatedVideoMemory
    w64(p, 280, 0); // DedicatedSystemMemory
    w64(p, 288, 4 << 30); // SharedSystemMemory
    w32(p, 296, 1); // LUID low
    w32(p, 300, 0);
}

unsafe extern "win64" fn a_get_desc(_t: Pv, p: *mut u8) -> HRESULT {
    if p.is_null() {
        return E_POINTER;
    }
    fill_adapter_desc(p);
    S_OK
}
unsafe extern "win64" fn a_get_desc1(_t: Pv, p: *mut u8) -> HRESULT {
    if p.is_null() {
        return E_POINTER;
    }
    fill_adapter_desc(p);
    w32(p, 304, 0); // Flags: hardware
    S_OK
}
unsafe extern "win64" fn a_get_desc2(_t: Pv, p: *mut u8) -> HRESULT {
    if p.is_null() {
        return E_POINTER;
    }
    fill_adapter_desc(p);
    w32(p, 304, 0);
    w32(p, 308, 0);
    w32(p, 312, 0);
    S_OK
}
unsafe extern "win64" fn a_check_support(_t: Pv, _iid: *const Guid, umd: *mut u64) -> HRESULT {
    if !umd.is_null() {
        *umd = 0x0001_0000_0000_0001; // a driver version
    }
    S_OK
}
unsafe extern "win64" fn a_query_memory(_t: Pv, _node: u32, group: u32, p: *mut u64) -> HRESULT {
    if p.is_null() || group > 1 {
        return E_INVALIDARG;
    }
    let budget = show::adapter().vram;
    *p = budget; // Budget
    *p.add(1) = 0; // CurrentUsage
    *p.add(2) = budget / 2; // AvailableForReservation
    *p.add(3) = 0; // CurrentReservation
    S_OK
}
unsafe extern "win64" fn a_reserve(_t: Pv, _node: u32, _group: u32, _bytes: u64) -> HRESULT {
    S_OK
}

// ----------------------------------------------------------------------------- output

static OUTPUT_VT: Table = Table::new();

fn output_vt() -> &'static [usize] {
    OUTPUT_VT.get(|| {
        let mut o = common().to_vec();
        o.extend_from_slice(&[
            ("GetParent", o_get_adapter as *const () as usize),
            ("GetDesc", o_get_desc as *const () as usize),
            ("GetDisplayModeList", o_mode_list as *const () as usize),
            ("FindClosestMatchingMode", o_find_mode as *const () as usize),
            (
                "FindClosestMatchingMode1",
                o_find_mode1 as *const () as usize,
            ),
            ("GetDesc1", o_get_desc1 as *const () as usize),
            ("WaitForVBlank", ok0 as *const () as usize),
            ("TakeOwnership", o_take as *const () as usize),
            (
                "ReleaseOwnership",
                o_release_ownership as *const () as usize,
            ),
        ]);
        vtable(DXGI_OUTPUT, &o)
    })
}

pub fn new_output() -> Pv {
    Obj::new(DXGI_OUTPUT, output_vt(), &OUTPUT_IIDS, ()) as Pv
}

unsafe extern "win64" fn o_get_adapter(_t: Pv, iid: *const Guid, out: *mut Pv) -> HRESULT {
    if out.is_null() || iid.is_null() {
        return E_POINTER;
    }
    give(new_adapter(), iid, out)
}
unsafe extern "win64" fn o_get_desc(_t: Pv, p: *mut u8) -> HRESULT {
    if p.is_null() {
        return E_POINTER;
    }
    std::ptr::write_bytes(p, 0, 96);
    put_str(p as *mut u16, 32, "\\\\.\\DISPLAY1");
    w32(p, 64, 0); // DesktopCoordinates left, top, right, bottom
    w32(p, 68, 0);
    w32(p, 72, 1920);
    w32(p, 76, 1080);
    w32(p, 80, 1); // AttachedToDesktop
    w32(p, 84, 1); // DXGI_MODE_ROTATION_IDENTITY
    w64(p, 88, 0x10001); // HMONITOR
    S_OK
}

/// `IDXGIOutput6::GetDesc1`: the same output, SDR in sRGB primaries.
unsafe extern "win64" fn o_get_desc1(t: Pv, p: *mut u8) -> HRESULT {
    if p.is_null() {
        return E_POINTER;
    }
    let hr = o_get_desc(t, p);
    std::ptr::write_bytes(p.add(96), 0, 52);
    w32(p, 96, 8); // BitsPerColor
    w32(p, 100, 0); // DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
    let f = |off: usize, v: f32| w32(p, off, v.to_bits());
    f(104, 0.64);
    f(108, 0.33);
    f(112, 0.30);
    f(116, 0.60);
    f(120, 0.15);
    f(124, 0.06);
    f(128, 0.3127);
    f(132, 0.3290);
    f(136, 0.5); // MinLuminance
    f(140, 270.0); // MaxLuminance
    f(144, 270.0); // MaxFullFrameLuminance
    hr
}

unsafe fn fill_mode(p: *mut u8, w: u32, h: u32, hz: u32, format: u32) {
    w32(p, 0, w);
    w32(p, 4, h);
    w32(p, 8, hz); // RefreshRate numerator
    w32(p, 12, 1); // denominator
    w32(p, 16, format);
    w32(p, 20, 0); // ScanlineOrdering unspecified
    w32(p, 24, 0); // Scaling unspecified
}

/// `GetDisplayModeList(format, flags, UINT *count, DXGI_MODE_DESC *out)`
unsafe extern "win64" fn o_mode_list(
    _t: Pv,
    format: u32,
    _flags: u32,
    n: *mut u32,
    out: *mut u8,
) -> HRESULT {
    if n.is_null() {
        return E_POINTER;
    }
    if out.is_null() {
        *n = MODES.len() as u32;
        return S_OK;
    }
    let room = *n as usize;
    for (i, &(w, h, hz)) in MODES.iter().take(room).enumerate() {
        fill_mode(out.add(i * 28), w, h, hz, format);
    }
    let wrote = room.min(MODES.len());
    *n = wrote as u32;
    if wrote < MODES.len() {
        DXGI_ERROR_MORE_DATA
    } else {
        S_OK
    }
}

unsafe extern "win64" fn o_find_mode(
    _t: Pv,
    want: *const u8,
    out: *mut u8,
    _device: Pv,
) -> HRESULT {
    if want.is_null() || out.is_null() {
        return E_POINTER;
    }
    let (w, h) = (r32(want, 0), r32(want, 4));
    let best = MODES
        .iter()
        .min_by_key(|m| (m.0 as i64 - w as i64).abs() + (m.1 as i64 - h as i64).abs())
        .copied()
        .unwrap_or(MODES[0]);
    fill_mode(out, best.0, best.1, best.2, r32(want, 16));
    S_OK
}
/// `IDXGIOutput1::FindClosestMatchingMode1`: as `FindClosestMatchingMode` over
/// `DXGI_MODE_DESC1` (the mode followed by `Stereo`, never set).
unsafe extern "win64" fn o_find_mode1(t: Pv, want: *const u8, out: *mut u8, device: Pv) -> HRESULT {
    let hr = o_find_mode(t, want, out, device);
    if hr == S_OK {
        w32(out, 28, 0);
    }
    hr
}
unsafe extern "win64" fn o_take(_t: Pv, _dev: Pv, _excl: u32) -> HRESULT {
    S_OK
}
unsafe extern "win64" fn o_release_ownership(_t: Pv) {}

// ----------------------------------------------------------------------------- IDXGIDevice

/// The `IDXGIDevice` of a Direct3D 11 device: holds a reference to it.
pub struct DxgiDevice {
    d3d: usize,
}
impl Drop for DxgiDevice {
    fn drop(&mut self) {
        // SAFETY: `d3d` is the reference `new_device` took.
        unsafe { release(self.d3d as Pv) };
    }
}

static DEVICE_VT: Table = Table::new();

fn device_vt() -> &'static [usize] {
    DEVICE_VT.get(|| {
        let mut o = common().to_vec();
        o.extend_from_slice(&[
            ("GetParent", d_get_adapter_parent as *const () as usize),
            ("GetAdapter", d_get_adapter as *const () as usize),
            ("SetGPUThreadPriority", d_set_priority as *const () as usize),
            ("GetGPUThreadPriority", d_get_priority as *const () as usize),
            (
                "SetMaximumFrameLatency",
                d_set_latency as *const () as usize,
            ),
            (
                "GetMaximumFrameLatency",
                d_get_latency as *const () as usize,
            ),
        ]);
        vtable(DXGI_DEVICE, &o)
    })
}

/// The `IDXGIDevice` view of the Direct3D 11 device `d3d` (a reference is added).
pub unsafe fn new_device(d3d: Pv) -> *mut Hdr {
    add_ref(d3d);
    let o = Obj::new(
        DXGI_DEVICE,
        device_vt(),
        &DEVICE_IIDS,
        DxgiDevice { d3d: d3d as usize },
    );
    (*o).hdr.set_hook(device_hook);
    o as *mut Hdr
}

unsafe fn device_hook(h: *mut Hdr, iid: &Guid) -> Option<*mut Hdr> {
    // Anything else the device answers (`ID3D11Device`...) comes from the device itself.
    let d3d = data_of::<DxgiDevice>(h as Pv, DXGI_DEVICE)?.d3d as Pv;
    let mut out = std::ptr::null_mut();
    (query_interface(d3d, iid, &mut out) == S_OK).then_some(out as *mut Hdr)
}

unsafe extern "win64" fn d_get_adapter(_t: Pv, out: *mut Pv) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = new_adapter();
    S_OK
}
unsafe extern "win64" fn d_get_adapter_parent(_t: Pv, iid: *const Guid, out: *mut Pv) -> HRESULT {
    if out.is_null() || iid.is_null() {
        return E_POINTER;
    }
    give(new_adapter(), iid, out)
}
unsafe extern "win64" fn d_set_priority(_t: Pv, _p: i32) -> HRESULT {
    S_OK
}
unsafe extern "win64" fn d_get_priority(_t: Pv, p: *mut i32) -> HRESULT {
    if !p.is_null() {
        *p = 0;
    }
    S_OK
}
unsafe extern "win64" fn d_set_latency(_t: Pv, _n: u32) -> HRESULT {
    S_OK
}
unsafe extern "win64" fn d_get_latency(_t: Pv, n: *mut u32) -> HRESULT {
    if !n.is_null() {
        *n = 3;
    }
    S_OK
}

// ----------------------------------------------------------------------------- swapchain

/// What a swapchain was created with (both description layouts reduce to this).
#[derive(Clone, Copy, Debug)]
pub struct SwapDesc {
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub usage: u32,
    pub buffers: u32,
    pub hwnd: usize,
    pub effect: u32,
    pub flags: u32,
    pub windowed: bool,
}

pub struct SwapChain {
    device: usize,
    desc: Mutex<SwapDesc>,
    buffer: usize,
    presents: AtomicU32,
    /// Performance-counter time (100 ns ticks) of the last present.
    presented_at: AtomicU64,
    latency: AtomicU32,
    waitable: Mutex<usize>,
}
impl Drop for SwapChain {
    fn drop(&mut self) {
        // SAFETY: the references `create_swapchain` took.
        unsafe {
            release(self.buffer as Pv);
            release(self.device as Pv);
        }
        show::forget(self.desc.lock().map(|d| d.hwnd).unwrap_or(0));
    }
}

static SWAP_VT: Table = Table::new();

fn swap_vt() -> &'static [usize] {
    SWAP_VT.get(|| {
        let mut o = common().to_vec();
        o.extend_from_slice(&[
            ("GetParent", child_get_factory as *const () as usize),
            ("GetDevice", s_get_device as *const () as usize),
            ("Present", s_present as *const () as usize),
            ("GetBuffer", s_get_buffer as *const () as usize),
            ("SetFullscreenState", s_set_fullscreen as *const () as usize),
            ("GetFullscreenState", s_get_fullscreen as *const () as usize),
            ("GetDesc", s_get_desc as *const () as usize),
            ("ResizeBuffers", s_resize as *const () as usize),
            ("ResizeTarget", s_resize_target as *const () as usize),
            ("GetContainingOutput", s_output as *const () as usize),
            ("GetFrameStatistics", s_frame_stats as *const () as usize),
            ("GetLastPresentCount", s_last_present as *const () as usize),
            ("GetDesc1", s_get_desc1 as *const () as usize),
            ("GetFullscreenDesc", s_get_full_desc as *const () as usize),
            ("GetHwnd", s_get_hwnd as *const () as usize),
            ("Present1", s_present1 as *const () as usize),
            ("IsTemporaryMonoSupported", ret_false as *const () as usize),
            ("SetBackgroundColor", s_ok2 as *const () as usize),
            ("SetRotation", s_ok2 as *const () as usize),
            ("SetSourceSize", s_set_source as *const () as usize),
            (
                "SetMaximumFrameLatency",
                s_set_latency as *const () as usize,
            ),
            (
                "GetMaximumFrameLatency",
                s_get_latency as *const () as usize,
            ),
            (
                "GetFrameLatencyWaitableObject",
                s_waitable as *const () as usize,
            ),
            ("GetCurrentBackBufferIndex", ret_false as *const () as usize),
            (
                "CheckColorSpaceSupport",
                s_color_support as *const () as usize,
            ),
            ("SetColorSpace1", s_ok2 as *const () as usize),
            ("ResizeBuffers1", s_resize1 as *const () as usize),
            ("SetHDRMetaData", s_hdr as *const () as usize),
        ]);
        vtable(DXGI_SWAPCHAIN, &o)
    })
}

unsafe fn chain<'a>(t: Pv) -> Option<&'a SwapChain> {
    data_of::<SwapChain>(t, DXGI_SWAPCHAIN)
}

/// Creates the swapchain of `device` (a `ID3D11Device` or its `IDXGIDevice`).
pub unsafe fn create_swapchain(device: Pv, mut d: SwapDesc, out: *mut Pv) -> HRESULT {
    *out = std::ptr::null_mut();
    if device.is_null() {
        return E_POINTER;
    }
    if d.hwnd == 0 {
        return E_INVALIDARG;
    }
    // The device the swapchain draws with: ask for the Direct3D 11 one.
    let mut dev = std::ptr::null_mut();
    if query_interface(device, &super::d3d11::IID_DEVICE, &mut dev) != S_OK {
        return E_INVALIDARG;
    }
    if d.width == 0 || d.height == 0 {
        let (w, h) = window_client_size(d.hwnd).unwrap_or((1920, 1080));
        d.width = w.max(1) as u32;
        d.height = h.max(1) as u32;
    }
    if d.format == 0 {
        d.format = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
    }
    d.buffers = d.buffers.max(1);
    let Some(buffer) = super::d3d11::new_backbuffer(dev, d.width, d.height, d.format, d.usage)
    else {
        release(dev);
        return E_FAIL;
    };
    eprintln!(
        "nativ64-gpu: DXGI swapchain {}x{} format {} buffers {} effect {} window {:#x}",
        d.width, d.height, d.format, d.buffers, d.effect, d.hwnd
    );
    let o = Obj::new(
        DXGI_SWAPCHAIN,
        swap_vt(),
        &SWAPCHAIN_IIDS,
        SwapChain {
            device: dev as usize,
            desc: Mutex::new(d),
            buffer: buffer as usize,
            presents: AtomicU32::new(0),
            presented_at: AtomicU64::new(0),
            latency: AtomicU32::new(1),
            waitable: Mutex::new(0),
        },
    );
    *out = o as Pv;
    S_OK
}

unsafe extern "win64" fn s_get_device(t: Pv, iid: *const Guid, out: *mut Pv) -> HRESULT {
    match chain(t) {
        Some(c) => query_into(c.device as Pv, iid, out),
        None => E_POINTER,
    }
}

unsafe fn do_present(t: Pv, flags: u32) -> HRESULT {
    let Some(c) = chain(t) else { return E_POINTER };
    // DXGI_PRESENT_TEST
    if flags & 1 != 0 {
        return S_OK;
    }
    c.presents.fetch_add(1, Ordering::Relaxed);
    c.presented_at.store(qpc_now(), Ordering::Relaxed);
    let d = *c.desc.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var_os("NATIV64_D3D11_LOG").is_some() && c.presents.load(Ordering::Relaxed) <= 2 {
        eprintln!("nativ64-gpu: DXGI present of back buffer {:#x}", c.buffer);
    }
    // NATIV64_D3D11_HOST_PRESENT: every frame through host memory (the slower path, kept to
    // compare and to rule the direct copy out).
    if !show::next_frame_dumped() && std::env::var_os("NATIV64_D3D11_HOST_PRESENT").is_none() {
        if let Some((w, h, image, format)) = super::d3d11::backbuffer_image(c.buffer as Pv) {
            show::present_image(d.hwnd, w, h, image, format);
            return S_OK;
        }
    }
    if let Some((w, h, rgba)) = super::d3d11::backbuffer_rgba(c.buffer as Pv) {
        show::present(d.hwnd, w, h, &rgba);
    }
    S_OK
}
unsafe extern "win64" fn s_present(t: Pv, _interval: u32, flags: u32) -> HRESULT {
    do_present(t, flags)
}
unsafe extern "win64" fn s_present1(
    t: Pv,
    _interval: u32,
    flags: u32,
    _params: *const c_void,
) -> HRESULT {
    do_present(t, flags)
}

unsafe extern "win64" fn s_get_buffer(t: Pv, i: u32, iid: *const Guid, out: *mut Pv) -> HRESULT {
    if out.is_null() || iid.is_null() {
        return E_POINTER;
    }
    let Some(c) = chain(t) else { return E_POINTER };
    let n = c.desc.lock().map(|d| d.buffers).unwrap_or(1);
    if i >= n {
        *out = std::ptr::null_mut();
        return E_INVALIDARG;
    }
    // One image stands for every buffer of the chain (they are only shown through `Present`).
    if std::env::var_os("NATIV64_D3D11_LOG").is_some() {
        eprintln!("nativ64-gpu: DXGI GetBuffer {i} -> {:#x}", c.buffer);
    }
    query_into(c.buffer as Pv, iid, out)
}

unsafe extern "win64" fn s_set_fullscreen(_t: Pv, _full: u32, _out: Pv) -> HRESULT {
    S_OK
}
unsafe extern "win64" fn s_get_fullscreen(_t: Pv, full: *mut u32, out: *mut Pv) -> HRESULT {
    if !full.is_null() {
        *full = 0;
    }
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
    S_OK
}

unsafe fn desc_of(t: Pv) -> Option<SwapDesc> {
    chain(t).map(|c| *c.desc.lock().unwrap_or_else(|e| e.into_inner()))
}

unsafe extern "win64" fn s_get_desc(t: Pv, p: *mut u8) -> HRESULT {
    let Some(d) = desc_of(t) else {
        return E_POINTER;
    };
    if p.is_null() {
        return E_POINTER;
    }
    std::ptr::write_bytes(p, 0, 72);
    fill_mode(p, d.width, d.height, 60, d.format);
    w32(p, 28, 1); // SampleDesc.Count
    w32(p, 36, d.usage);
    w32(p, 40, d.buffers);
    w64(p, 48, d.hwnd as u64);
    w32(p, 56, d.windowed as u32);
    w32(p, 60, d.effect);
    w32(p, 64, d.flags);
    S_OK
}
unsafe extern "win64" fn s_get_desc1(t: Pv, p: *mut u8) -> HRESULT {
    let Some(d) = desc_of(t) else {
        return E_POINTER;
    };
    if p.is_null() {
        return E_POINTER;
    }
    std::ptr::write_bytes(p, 0, 48);
    w32(p, 0, d.width);
    w32(p, 4, d.height);
    w32(p, 8, d.format);
    w32(p, 16, 1);
    w32(p, 24, d.usage);
    w32(p, 28, d.buffers);
    w32(p, 36, d.effect);
    w32(p, 44, d.flags);
    S_OK
}
unsafe extern "win64" fn s_get_full_desc(t: Pv, p: *mut u8) -> HRESULT {
    let Some(d) = desc_of(t) else {
        return E_POINTER;
    };
    if p.is_null() {
        return E_POINTER;
    }
    std::ptr::write_bytes(p, 0, 20);
    w32(p, 16, d.windowed as u32);
    S_OK
}
unsafe extern "win64" fn s_get_hwnd(t: Pv, p: *mut u64) -> HRESULT {
    let Some(d) = desc_of(t) else {
        return E_POINTER;
    };
    if p.is_null() {
        return E_POINTER;
    }
    *p = d.hwnd as u64;
    S_OK
}

unsafe fn do_resize(t: Pv, count: u32, w: u32, h: u32, format: u32, flags: u32) -> HRESULT {
    let Some(c) = chain(t) else { return E_POINTER };
    let (mut w, mut h) = (w, h);
    let mut d = c.desc.lock().unwrap_or_else(|e| e.into_inner());
    if w == 0 || h == 0 {
        let (cw, ch) = window_client_size(d.hwnd).unwrap_or((d.width as i32, d.height as i32));
        w = cw.max(1) as u32;
        h = ch.max(1) as u32;
    }
    // DXGI_FORMAT_UNKNOWN keeps the format.
    let format = if format == 0 { d.format } else { format };
    if !super::d3d11::resize_backbuffer(c.buffer as Pv, w, h, format) {
        return E_FAIL;
    }
    d.width = w;
    d.height = h;
    d.format = format;
    if count != 0 {
        d.buffers = count;
    }
    d.flags = flags;
    S_OK
}
unsafe extern "win64" fn s_resize(
    t: Pv,
    count: u32,
    w: u32,
    h: u32,
    format: u32,
    flags: u32,
) -> HRESULT {
    do_resize(t, count, w, h, format, flags)
}
unsafe extern "win64" fn s_resize1(
    t: Pv,
    count: u32,
    w: u32,
    h: u32,
    format: u32,
    flags: u32,
) -> HRESULT {
    // (…, creation node masks, queues): the extra arguments are ignored
    do_resize(t, count, w, h, format, flags)
}
unsafe extern "win64" fn s_resize_target(_t: Pv, _mode: *const u8) -> HRESULT {
    S_OK
}
unsafe extern "win64" fn s_output(_t: Pv, out: *mut Pv) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = new_output();
    S_OK
}
/// The performance counter as `QueryPerformanceCounter` gives it (monotonic, 10 MHz).
fn qpc_now() -> u64 {
    nativ64::api_ms_win_core_profile::title_ns() / 100
}

/// `GetFrameStatistics(DXGI_FRAME_STATISTICS *)`: every present is taken as shown at the next
/// refresh, so the present, refresh and sync counts are the number of presents; the sync time is
/// when the last present happened (no GPU time).
unsafe extern "win64" fn s_frame_stats(t: Pv, out: *mut u8) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let Some(c) = chain(t) else { return E_POINTER };
    let n = c.presents.load(Ordering::Relaxed);
    std::ptr::write_bytes(out, 0, 32);
    for i in 0..3 {
        (out.add(i * 4) as *mut u32).write_unaligned(n);
    }
    (out.add(16) as *mut u64).write_unaligned(c.presented_at.load(Ordering::Relaxed));
    S_OK
}

unsafe extern "win64" fn s_last_present(t: Pv, n: *mut u32) -> HRESULT {
    if n.is_null() {
        return E_POINTER;
    }
    *n = chain(t).map_or(0, |c| c.presents.load(Ordering::Relaxed));
    S_OK
}
unsafe extern "win64" fn s_ok2(_t: Pv, _a: usize) -> HRESULT {
    S_OK
}
unsafe extern "win64" fn s_set_source(_t: Pv, _w: u32, _h: u32) -> HRESULT {
    S_OK
}
unsafe extern "win64" fn s_set_latency(t: Pv, n: u32) -> HRESULT {
    if let Some(c) = chain(t) {
        c.latency.store(n, Ordering::Relaxed);
    }
    S_OK
}
unsafe extern "win64" fn s_get_latency(t: Pv, n: *mut u32) -> HRESULT {
    if n.is_null() {
        return E_POINTER;
    }
    *n = chain(t).map_or(1, |c| c.latency.load(Ordering::Relaxed));
    S_OK
}
/// The waitable object is always signalled: presents never block.
unsafe extern "win64" fn s_waitable(t: Pv) -> usize {
    let Some(c) = chain(t) else { return 0 };
    let mut w = c.waitable.lock().unwrap_or_else(|e| e.into_inner());
    if *w == 0 {
        *w = nativ64::handles::create_event(None, true, true) as usize;
    }
    *w
}
unsafe extern "win64" fn s_color_support(_t: Pv, space: u32, support: *mut u32) -> HRESULT {
    if support.is_null() {
        return E_POINTER;
    }
    // DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709 (0) presents; HDR spaces do not.
    *support = (space == 0) as u32;
    S_OK
}
unsafe extern "win64" fn s_hdr(_t: Pv, _kind: u32, _size: u32, _data: *const c_void) -> HRESULT {
    S_OK
}

// ----------------------------------------------------------------------------- exports

nativ64::win32! {
    module "dxgi";
    Native fn CreateDXGIFactory(iid: *const Guid, out: *mut Pv) -> HRESULT {
        CreateDXGIFactory2(0, iid, out)
    }
    Native fn CreateDXGIFactory1(iid: *const Guid, out: *mut Pv) -> HRESULT {
        CreateDXGIFactory2(0, iid, out)
    }
    Native fn CreateDXGIFactory2(flags: u32, iid: *const Guid, out: *mut Pv) -> HRESULT {
        if out.is_null() || iid.is_null() {
            return E_POINTER;
        }
        *out = std::ptr::null_mut();
        show::gpu();
        give(new_factory(flags), iid, out)
    }
    Native fn DXGIDeclareAdapterRemovalSupport() -> HRESULT {
        S_OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe fn slot(obj: Pv, i: usize) -> usize {
        *(*(obj as *const *const usize)).add(i)
    }

    #[test]
    fn closest_mode1_fills_a_mode_desc1() {
        let mut want = [0u8; 32];
        want[..4].copy_from_slice(&1910u32.to_le_bytes());
        want[4..8].copy_from_slice(&1075u32.to_le_bytes());
        want[16..20].copy_from_slice(&28u32.to_le_bytes());
        let mut out = [0xffu8; 32];
        // SAFETY: both records are 32 bytes; the output object is not used.
        let hr = unsafe {
            o_find_mode1(
                std::ptr::null_mut(),
                want.as_ptr(),
                out.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(hr, S_OK);
        assert_eq!(u32::from_le_bytes(out[..4].try_into().unwrap()), 1920);
        assert_eq!(u32::from_le_bytes(out[4..8].try_into().unwrap()), 1080);
        assert_eq!(u32::from_le_bytes(out[16..20].try_into().unwrap()), 28);
        assert_eq!(&out[28..32], &[0; 4]);
    }

    #[test]
    fn factory_chain_and_refcounts() {
        unsafe {
            let mut f = std::ptr::null_mut();
            assert_eq!(CreateDXGIFactory1(&IID_FACTORY, &mut f), S_OK);
            let h = hdr(f);
            assert_eq!(h.ref_count(), 1);
            // every factory revision is answered
            for iid in FACTORY_IIDS.iter() {
                let mut o = std::ptr::null_mut();
                assert_eq!(query_interface(f, iid, &mut o), S_OK);
                release(o);
            }
            assert_eq!(h.ref_count(), 1);
            // EnumAdapters1 (slot 12): one adapter
            let enum1: unsafe extern "win64" fn(Pv, u32, *mut Pv) -> HRESULT =
                std::mem::transmute(slot(f, 12));
            let mut a = std::ptr::null_mut();
            assert_eq!(enum1(f, 0, &mut a), S_OK);
            assert_eq!(enum1(f, 1, &mut a), DXGI_ERROR_NOT_FOUND);
            assert_eq!(release(f), 0);
        }
    }

    #[test]
    fn adapter_desc_and_output_modes() {
        unsafe {
            let a = new_adapter();
            let get_desc1: unsafe extern "win64" fn(Pv, *mut u8) -> HRESULT =
                std::mem::transmute(slot(a, 10));
            let mut d = [0u8; 312];
            assert_eq!(get_desc1(a, d.as_mut_ptr()), S_OK);
            assert_ne!(r32(d.as_ptr(), 256), 0, "vendor id");
            let o = new_output();
            let list: unsafe extern "win64" fn(Pv, u32, u32, *mut u32, *mut u8) -> HRESULT =
                std::mem::transmute(slot(o, 8));
            let mut n = 0u32;
            assert_eq!(list(o, 28, 0, &mut n, std::ptr::null_mut()), S_OK);
            assert_eq!(n, 3);
            let mut modes = [0u8; 28 * 3];
            assert_eq!(list(o, 28, 0, &mut n, modes.as_mut_ptr()), S_OK);
            assert_eq!(
                (r32(modes.as_ptr(), 0), r32(modes.as_ptr(), 4)),
                (1920, 1080)
            );
            release(a);
            release(o);
        }
    }

    #[test]
    fn frame_statistics_count_presents() {
        unsafe {
            let sc = Obj::new(
                DXGI_SWAPCHAIN,
                swap_vt(),
                &SWAPCHAIN_IIDS,
                SwapChain {
                    device: 0,
                    desc: Mutex::new(SwapDesc {
                        width: 8,
                        height: 8,
                        format: 28,
                        usage: 0,
                        buffers: 2,
                        hwnd: 0,
                        effect: 0,
                        flags: 0,
                        windowed: true,
                    }),
                    buffer: 0,
                    presents: AtomicU32::new(3),
                    presented_at: AtomicU64::new(1234),
                    latency: AtomicU32::new(1),
                    waitable: Mutex::new(0),
                },
            ) as Pv;
            // IDXGISwapChain::GetFrameStatistics is slot 16.
            let stats: unsafe extern "win64" fn(Pv, *mut u8) -> HRESULT =
                std::mem::transmute(slot(sc, 16));
            let mut st = [0xffu8; 32];
            assert_eq!(stats(sc, st.as_mut_ptr()), S_OK);
            assert_eq!(
                (
                    r32(st.as_ptr(), 0),
                    r32(st.as_ptr(), 4),
                    r32(st.as_ptr(), 8)
                ),
                (3, 3, 3)
            );
            assert_eq!(u64::from_le_bytes(st[16..24].try_into().unwrap()), 1234);
            assert_eq!(&st[24..32], &[0; 8]);
            assert_eq!(stats(sc, std::ptr::null_mut()), E_POINTER);
            // No device or buffer to release: leak the object.
        }
    }

    #[test]
    fn slots_follow_the_published_order() {
        // IDXGIFactory2::CreateSwapChainForHwnd is slot 15, IDXGISwapChain::Present slot 8,
        // IDXGISwapChain1::Present1 slot 22, IDXGIAdapter::GetDesc slot 8.
        let pos = |i: usize, n: &str| {
            IFACES[i]
                .slots
                .split_ascii_whitespace()
                .position(|s| s == n)
        };
        assert_eq!(pos(DXGI_FACTORY, "CreateSwapChainForHwnd"), Some(15));
        assert_eq!(pos(DXGI_SWAPCHAIN, "Present"), Some(8));
        assert_eq!(pos(DXGI_SWAPCHAIN, "Present1"), Some(22));
        assert_eq!(pos(DXGI_ADAPTER, "GetDesc"), Some(8));
        assert_eq!(pos(DXGI_OUTPUT, "GetDisplayModeList"), Some(8));
        assert_eq!(pos(DXGI_OUTPUT, "GetDesc1"), Some(27));
    }
}
