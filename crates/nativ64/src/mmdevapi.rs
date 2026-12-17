//! `mmdevapi` / audioclient / spatial audio: a null audio endpoint reachable through COM.
//!
//! The title creates `MMDeviceEnumerator`, takes the default render device and asks it for
//! `IAudioClient` and `ISpatialAudioClient`. Here one fake device exists; nothing is ever played.
//! Every vtable slot that is not implemented is a named trap (`unimplemented IMMDevice slot N
//! (+0xOFF)`, then abort), so the next missing call names itself.
//!
//! Objects share one layout ([`Obj`]: vtable pointer, count, kind) and one `QueryInterface`;
//! the kind decides the IIDs it answers to and its vtable. Slot numbers are the published
//! interface orders (IUnknown takes 0-2).
//!
//! Choices: the device reports `PKEY_AudioEndpoint_FormFactor` (`{1DA5D803-D492-4EDD-8C23-
//! E0C0FFEE7F0E}`, pid 0, as read from the title's key table) as `Speakers` (1, a VT_UI4); the
//! title compares it with 3 and 5 (headphones, headset) to pick a downmix. Other property keys
//! answer `VT_EMPTY` with `S_OK`. The mix format is float32, 48 kHz, stereo (mask 3).

use crate::com::{
    Guid, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, HRESULT, IID_IUNKNOWN, S_OK,
};
use std::ffi::c_void;
use std::sync::atomic::{fence, AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub const CLSID_MMDEVICE_ENUMERATOR: Guid = Guid::new(
    0xBCDE0395,
    0xE52F,
    0x467C,
    [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
);
const IID_IMMDEVICE_ENUMERATOR: Guid = Guid::new(
    0xA95664D2,
    0x9614,
    0x4F35,
    [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
);
const IID_IMMDEVICE_COLLECTION: Guid = Guid::new(
    0x0BD7A1BE,
    0x7A1A,
    0x44DB,
    [0x83, 0x97, 0xCC, 0x53, 0x92, 0x38, 0x7B, 0x5E],
);
const IID_IMMDEVICE: Guid = Guid::new(
    0xD666063F,
    0x1587,
    0x4E43,
    [0x81, 0xF1, 0xB9, 0x48, 0xE8, 0x07, 0x36, 0x3F],
);
const IID_IMMENDPOINT: Guid = Guid::new(
    0x1BE09788,
    0x6894,
    0x4089,
    [0x85, 0x86, 0x9A, 0x2A, 0x6C, 0x26, 0x5A, 0xC5],
);
const IID_IAUDIO_RENDER_CLIENT: Guid = Guid::new(
    0xF294ACFC,
    0x3146,
    0x4483,
    [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
);
const IID_IAUDIO_CLOCK: Guid = Guid::new(
    0xCD63314F,
    0x3FBA,
    0x4A1B,
    [0x81, 0x2C, 0xEF, 0x96, 0x35, 0x87, 0x28, 0xE7],
);
const IID_ISIMPLE_AUDIO_VOLUME: Guid = Guid::new(
    0x87CE5498,
    0x68D6,
    0x44E5,
    [0x92, 0x15, 0x6D, 0xA4, 0x7E, 0xF8, 0x83, 0xD8],
);
const IID_IAUDIO_STREAM_VOLUME: Guid = Guid::new(
    0x93014887,
    0x242D,
    0x4068,
    [0x8A, 0x15, 0xCF, 0x5E, 0x93, 0xB9, 0x0F, 0xE3],
);
const IID_IAUDIO_SESSION_CONTROL: Guid = Guid::new(
    0xF4B1A599,
    0x7266,
    0x4319,
    [0xA8, 0xCA, 0xE7, 0x0A, 0xCB, 0x11, 0xE8, 0xCD],
);
/// `PKEY_Device_FriendlyName` / `PKEY_Device_DeviceDesc` (pids 14 and 2).
const PKEY_DEVICE: Guid = Guid::new(
    0xA45C254E,
    0xDF1C,
    0x4EFD,
    [0x80, 0x20, 0x67, 0xD1, 0x46, 0xA8, 0x50, 0xE0],
);
/// `PKEY_DeviceInterface_FriendlyName` (pid 2).
const PKEY_DEVICE_INTERFACE: Guid = Guid::new(
    0x026E516E,
    0xB814,
    0x414B,
    [0x83, 0xCD, 0x85, 0x6D, 0x6F, 0xEF, 0x48, 0x22],
);
/// `PKEY_AudioEngine_DeviceFormat` (pid 0) / `PKEY_AudioEngine_OEMFormat` (pid 3).
const PKEY_AUDIO_ENGINE: Guid = Guid::new(
    0xF19F064D,
    0x082C,
    0x4E27,
    [0xBC, 0x73, 0x68, 0x82, 0xA1, 0xBB, 0x8E, 0x4C],
);
const IID_IPROPERTY_STORE: Guid = Guid::new(
    0x886D8EEB,
    0x8CF2,
    0x4446,
    [0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99],
);
pub const IID_IAUDIO_CLIENT: Guid = Guid::new(
    0x1CB9AD4C,
    0xDBFA,
    0x4C32,
    [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
);
pub const IID_ISPATIAL_AUDIO_CLIENT: Guid = Guid::new(
    0xBBF8E066,
    0xAAAA,
    0x49BE,
    [0x9A, 0x4D, 0xFD, 0x2A, 0x85, 0x8E, 0xA2, 0x7F],
);
const IID_IAUDIO_FORMAT_ENUMERATOR: Guid = Guid::new(
    0xDCDAA3E4,
    0xB8F6,
    0x4D3F,
    [0x97, 0x0C, 0x3A, 0x1F, 0x64, 0x8A, 0xA3, 0x50],
);
/// `PKEY_AudioEndpoint_FormFactor` = {1DA5D803-D492-4EDD-8C23-E0C0FFEE7F0E}, 0.
const PKEY_FORM_FACTOR: Guid = Guid::new(
    0x1DA5D803,
    0xD492,
    0x4EDD,
    [0x8C, 0x23, 0xE0, 0xC0, 0xFF, 0xEE, 0x7F, 0x0E],
);
const IID_ISPATIAL_RENDER_STREAM: Guid = Guid::new(
    0xBAB5F473,
    0xB423,
    0x477B,
    [0x85, 0xF5, 0xB5, 0xA3, 0x32, 0xA0, 0x41, 0x53],
);
const IID_ISPATIAL_RENDER_STREAM_BASE: Guid = Guid::new(
    0xFEAAF403,
    0xC1D8,
    0x450D,
    [0xAA, 0x05, 0xE0, 0xCC, 0xEE, 0x75, 0x02, 0xA8],
);
const IID_ISPATIAL_AUDIO_OBJECT: Guid = Guid::new(
    0xDDE28967,
    0x521B,
    0x46E5,
    [0x8F, 0x00, 0xBD, 0x68, 0x68, 0xB1, 0xA6, 0x45],
);
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = Guid::new(
    3,
    0,
    0x0010,
    [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
);

pub const E_NOAGGREGATION: HRESULT = 0x8004_0110u32 as i32;
pub const AUDCLNT_E_UNSUPPORTED_FORMAT: HRESULT = 0x8889_0008u32 as i32;
const DEVICE_STATE_ACTIVE: u32 = 1;
const ENDPOINT_FORM_FACTOR_SPEAKERS: u32 = 1;
const VT_UI4: u16 = 19;
const VT_BLOB: u16 = 65;
const VT_LPWSTR: u16 = 31;
const DEVICE_NAME: &str = "Speakers (nativ64)";
pub const SAMPLE_RATE: u32 = 48_000;

/// The mix format: WAVEFORMATEXTENSIBLE, float32, 48 kHz, stereo.
const MIX_FORMAT_SIZE: usize = 40;
/// Channels of the mix format: stereo, or 5.1 / 7.1 with `NATIV64_AUDIO_CHANNELS=6|8`.
fn mix_channels() -> u16 {
    match std::env::var("NATIV64_AUDIO_CHANNELS").as_deref() {
        Ok("6") => 6,
        Ok("8") => 8,
        _ => 2,
    }
}
fn mix_format_bytes() -> [u8; MIX_FORMAT_SIZE] {
    mix_format_for(mix_channels())
}
fn mix_format_for(channels: u16) -> [u8; MIX_FORMAT_SIZE] {
    let mask: u32 = match channels {
        6 => 0x3F,
        8 => 0x63F,
        _ => 3,
    };
    let mut b = [0u8; MIX_FORMAT_SIZE];
    b[0..2].copy_from_slice(&0xFFFEu16.to_le_bytes());
    b[2..4].copy_from_slice(&channels.to_le_bytes());
    b[4..8].copy_from_slice(&SAMPLE_RATE.to_le_bytes());
    b[8..12].copy_from_slice(&(SAMPLE_RATE * 4 * channels as u32).to_le_bytes());
    b[12..14].copy_from_slice(&(4 * channels).to_le_bytes());
    b[14..16].copy_from_slice(&32u16.to_le_bytes());
    b[16..18].copy_from_slice(&22u16.to_le_bytes());
    b[18..20].copy_from_slice(&32u16.to_le_bytes());
    b[20..24].copy_from_slice(&mask.to_le_bytes());
    let g = KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
    b[24..28].copy_from_slice(&g.data1.to_le_bytes());
    b[28..30].copy_from_slice(&g.data2.to_le_bytes());
    b[30..32].copy_from_slice(&g.data3.to_le_bytes());
    b[32..40].copy_from_slice(&g.data4);
    b
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
enum Kind {
    Enumerator,
    Collection,
    Device,
    PropertyStore,
    AudioClient,
    SpatialClient,
    FormatEnumerator,
    Stream,
    SpatialObject,
    Endpoint,
    RenderClient,
    AudioClock,
    SimpleVolume,
    StreamVolume,
    SessionControl,
}

const NAMES: [&str; 15] = [
    "IMMDeviceEnumerator",
    "IMMDeviceCollection",
    "IMMDevice",
    "IPropertyStore",
    "IAudioClient",
    "ISpatialAudioClient",
    "IAudioFormatEnumerator",
    "ISpatialAudioObjectRenderStream",
    "ISpatialAudioObject",
    "IMMEndpoint",
    "IAudioRenderClient",
    "IAudioClock",
    "ISimpleAudioVolume",
    "IAudioStreamVolume",
    "IAudioSessionControl",
];

impl Kind {
    fn answers(self, iid: &Guid) -> bool {
        *iid == self.iid() || (self == Kind::Stream && *iid == IID_ISPATIAL_RENDER_STREAM_BASE)
    }
    fn iid(self) -> Guid {
        match self {
            Kind::Enumerator => IID_IMMDEVICE_ENUMERATOR,
            Kind::Collection => IID_IMMDEVICE_COLLECTION,
            Kind::Device => IID_IMMDEVICE,
            Kind::PropertyStore => IID_IPROPERTY_STORE,
            Kind::AudioClient => IID_IAUDIO_CLIENT,
            Kind::SpatialClient => IID_ISPATIAL_AUDIO_CLIENT,
            Kind::FormatEnumerator => IID_IAUDIO_FORMAT_ENUMERATOR,
            Kind::Stream => IID_ISPATIAL_RENDER_STREAM,
            Kind::SpatialObject => IID_ISPATIAL_AUDIO_OBJECT,
            Kind::Endpoint => IID_IMMENDPOINT,
            Kind::RenderClient => IID_IAUDIO_RENDER_CLIENT,
            Kind::AudioClock => IID_IAUDIO_CLOCK,
            Kind::SimpleVolume => IID_ISIMPLE_AUDIO_VOLUME,
            Kind::StreamVolume => IID_IAUDIO_STREAM_VOLUME,
            Kind::SessionControl => IID_IAUDIO_SESSION_CONTROL,
        }
    }
}

/// Every object: vtable pointer first (what the title sees), then count and kind.
#[repr(C)]
struct Obj {
    vtbl: &'static Table,
    refs: AtomicU32,
    kind: Kind,
    extra: Extra,
}

const SLOTS: usize = 32;
#[repr(C)]
struct Table([*const (); SLOTS]);
// SAFETY: immutable code addresses.
unsafe impl Sync for Table {}

extern "win64" fn trap<const IFACE: usize, const SLOT: usize>() -> ! {
    eprintln!(
        "nativ64: unimplemented {} slot {} (+{:#x})",
        NAMES[IFACE],
        SLOT,
        SLOT * 8
    );
    // SAFETY: abort never returns.
    unsafe { libc::abort() }
}

macro_rules! row {
    ($i:literal, $b:literal) => {
        [
            trap::<$i, { $b }> as *const (),
            trap::<$i, { $b + 1 }> as *const (),
            trap::<$i, { $b + 2 }> as *const (),
            trap::<$i, { $b + 3 }> as *const (),
            trap::<$i, { $b + 4 }> as *const (),
            trap::<$i, { $b + 5 }> as *const (),
            trap::<$i, { $b + 6 }> as *const (),
            trap::<$i, { $b + 7 }> as *const (),
            trap::<$i, { $b + 8 }> as *const (),
            trap::<$i, { $b + 9 }> as *const (),
            trap::<$i, { $b + 10 }> as *const (),
            trap::<$i, { $b + 11 }> as *const (),
            trap::<$i, { $b + 12 }> as *const (),
            trap::<$i, { $b + 13 }> as *const (),
            trap::<$i, { $b + 14 }> as *const (),
            trap::<$i, { $b + 15 }> as *const (),
        ]
    };
}

/// A vtable of traps for interface `$i`, with `slot => function` overrides.
macro_rules! vtable {
    ($i:literal; $($slot:literal => $f:expr),* $(,)?) => {{
        let r0 = row!($i, 0);
        let r1 = row!($i, 16);
        let mut t = [std::ptr::null::<()>(); SLOTS];
        let mut k = 0;
        while k < 16 {
            t[k] = r0[k];
            t[16 + k] = r1[k];
            k += 1;
        }
        t[0] = query_interface as *const ();
        t[1] = add_ref as *const ();
        t[2] = release as *const ();
        $(t[$slot] = $f as *const ();)*
        Table(t)
    }};
}

type Out = *mut *mut c_void;

/// State a stream shares with its clock thread.
struct StreamShared {
    started: AtomicBool,
    stop: AtomicBool,
    event: usize,
    max_objects: u32,
}

/// Per-object payload.
enum Extra {
    None,
    Stream {
        shared: Arc<StreamShared>,
        clock_running: bool,
    },
    /// An audio object's buffer (mono float32, one stream period); its bytes are never read.
    Buffer(Box<[f32]>),
    /// A shared-mode client (and the render client and clock it hands out): a silent sink.
    Client(Arc<ClientShared>),
}

impl Drop for Obj {
    fn drop(&mut self) {
        if let Extra::Stream { shared, .. } = &self.extra {
            shared.stop.store(true, Ordering::Release);
        }
        if let (Extra::Client(c), Kind::AudioClient) = (&self.extra, self.kind) {
            c.stop.store(true, Ordering::Release);
            c.started.store(false, Ordering::Release);
        }
    }
}

/// Frames per stream period: 10 ms at 48 kHz.
const PERIOD_FRAMES: u32 = SAMPLE_RATE / 100;

unsafe fn new_obj(kind: Kind) -> *mut c_void {
    new_obj_with(kind, Extra::None)
}

unsafe fn new_obj_with(kind: Kind, extra: Extra) -> *mut c_void {
    let vtbl: &'static Table = match kind {
        Kind::Enumerator => &ENUMERATOR,
        Kind::Collection => &COLLECTION,
        Kind::Device => &DEVICE,
        Kind::PropertyStore => &PROPERTY_STORE,
        Kind::AudioClient => &AUDIO_CLIENT,
        Kind::SpatialClient => &SPATIAL_CLIENT,
        Kind::FormatEnumerator => &FORMAT_ENUMERATOR,
        Kind::Stream => &STREAM,
        Kind::SpatialObject => &SPATIAL_OBJECT,
        Kind::Endpoint => &ENDPOINT,
        Kind::RenderClient => &RENDER_CLIENT,
        Kind::AudioClock => &AUDIO_CLOCK,
        Kind::SimpleVolume => &SIMPLE_VOLUME,
        Kind::StreamVolume => &STREAM_VOLUME,
        Kind::SessionControl => &SESSION_CONTROL,
    };
    Box::into_raw(Box::new(Obj {
        vtbl,
        refs: AtomicU32::new(1),
        kind,
        extra,
    }))
    .cast()
}

/// Stores a new object of `kind` in `*out` (non-NULL).
unsafe fn give(out: Out, kind: Kind) -> HRESULT {
    *out = new_obj(kind);
    S_OK
}

unsafe extern "win64" fn query_interface(this: *mut Obj, iid: *const Guid, out: Out) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if iid.is_null() {
        return E_POINTER;
    }
    let iid = *iid;
    if iid == IID_IUNKNOWN || (*this).kind.answers(&iid) {
        add_ref(this);
        *out = this.cast();
        S_OK
    } else if (*this).kind == Kind::Device && iid == IID_IMMENDPOINT {
        // a device is also an endpoint
        give(out, Kind::Endpoint)
    } else if (*this).kind == Kind::Endpoint && iid == IID_IMMDEVICE {
        give(out, Kind::Device)
    } else {
        E_NOINTERFACE
    }
}

unsafe extern "win64" fn add_ref(this: *mut Obj) -> u32 {
    (*this).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "win64" fn release(this: *mut Obj) -> u32 {
    let left = (*this).refs.fetch_sub(1, Ordering::Release) - 1;
    if left == 0 {
        fence(Ordering::Acquire);
        drop(Box::from_raw(this));
    }
    left
}

/// A CoTaskMem copy of `bytes`.
unsafe fn task_mem(bytes: &[u8]) -> *mut u8 {
    let p: *mut u8 = libc::malloc(bytes.len().max(1)).cast();
    if !p.is_null() {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
    }
    p
}

// ---- IMMDeviceEnumerator ----

/// `EnumAudioEndpoints(dataflow, state mask, &collection)`: one device when the mask has ACTIVE.
unsafe extern "win64" fn enum_endpoints(
    _this: *mut Obj,
    flow: u32,
    mask: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if flow > 2 || mask == 0 || mask & !0xF != 0 {
        return E_INVALIDARG;
    }
    give(out, Kind::Collection)
}

/// `GetDefaultAudioEndpoint(dataflow, role, &device)`: render and capture flows only.
unsafe extern "win64" fn default_endpoint(
    _this: *mut Obj,
    flow: u32,
    role: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if flow >= 2 || role >= 3 {
        return E_INVALIDARG;
    }
    give(out, Kind::Device)
}

/// `GetDevice(id, &device)`: the one device has an id that starts with `{` (see `device_get_id`).
unsafe extern "win64" fn get_device_by_id(
    _this: *mut Obj,
    id: *const u16,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() || id.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if *id != b'{' as u16 {
        return 0x8007_0490_u32 as i32; // HRESULT_FROM_WIN32(ERROR_NOT_FOUND)
    }
    give(out, Kind::Device)
}

unsafe extern "win64" fn register_notification(_this: *mut Obj, client: *mut c_void) -> HRESULT {
    // Shortcut: the callback is never stored, no endpoint ever changes.
    if client.is_null() {
        E_POINTER
    } else {
        S_OK
    }
}

// ---- IMMDeviceCollection ----

unsafe extern "win64" fn collection_count(_this: *mut Obj, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = 1;
    S_OK
}

unsafe extern "win64" fn collection_item(_this: *mut Obj, index: u32, out: Out) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if index != 0 {
        return E_INVALIDARG;
    }
    give(out, Kind::Device)
}

// ---- IMMDevice ----

/// `Activate(iid, clsctx, params, &interface)`.
unsafe extern "win64" fn device_activate(
    _this: *mut Obj,
    iid: *const Guid,
    _clsctx: u32,
    _params: *mut c_void,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if iid.is_null() {
        return E_POINTER;
    }
    let iid = *iid;
    if iid == IID_IAUDIO_CLIENT {
        *out = new_obj_with(
            Kind::AudioClient,
            Extra::Client(Arc::new(ClientShared::new())),
        );
        S_OK
    } else if iid == IID_ISPATIAL_AUDIO_CLIENT {
        give(out, Kind::SpatialClient)
    } else {
        E_NOINTERFACE
    }
}

unsafe extern "win64" fn device_open_property_store(
    _this: *mut Obj,
    _access: u32,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    give(out, Kind::PropertyStore)
}

const DEVICE_ID: &str = "{0.0.0.00000000}.{00000000-0000-0000-0000-000000000001}";

unsafe extern "win64" fn device_get_id(_this: *mut Obj, out: *mut *mut u16) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let mut bytes = Vec::new();
    for u in DEVICE_ID.encode_utf16().chain(std::iter::once(0)) {
        bytes.extend_from_slice(&u.to_le_bytes());
    }
    let p = task_mem(&bytes);
    *out = p.cast();
    if p.is_null() {
        E_FAIL
    } else {
        S_OK
    }
}

unsafe extern "win64" fn device_get_state(_this: *mut Obj, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = DEVICE_STATE_ACTIVE;
    S_OK
}

/// `IMMEndpoint::GetDataFlow(EDataFlow *)`: the device renders (eRender, 0).
unsafe extern "win64" fn endpoint_get_data_flow(_this: *mut Obj, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = 0;
    S_OK
}

// ---- IPropertyStore ----

unsafe extern "win64" fn store_get_count(_this: *mut Obj, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = 0; // only keys asked by name have values
    S_OK
}

/// A PROPERTYKEY as stored in memory: the GUID, then the pid.
fn key_bytes(g: Guid, pid: u32) -> [u8; 20] {
    let mut k = [0u8; 20];
    k[0..4].copy_from_slice(&g.data1.to_le_bytes());
    k[4..6].copy_from_slice(&g.data2.to_le_bytes());
    k[6..8].copy_from_slice(&g.data3.to_le_bytes());
    k[8..16].copy_from_slice(&g.data4);
    k[16..20].copy_from_slice(&pid.to_le_bytes());
    k
}

/// `GetValue(&PROPERTYKEY, &PROPVARIANT)`: form factor (VT_UI4), the friendly names (VT_LPWSTR)
/// and the engine format (VT_BLOB, the mix format); any other key is VT_EMPTY.
unsafe extern "win64" fn store_get_value(
    _this: *mut Obj,
    key: *const [u8; 20],
    value: *mut u8,
) -> HRESULT {
    if key.is_null() || value.is_null() {
        return E_POINTER;
    }
    std::ptr::write_bytes(value, 0, 24);
    let key = *key;
    if key == key_bytes(PKEY_FORM_FACTOR, 0) {
        value.cast::<u16>().write_unaligned(VT_UI4);
        value
            .add(8)
            .cast::<u32>()
            .write_unaligned(ENDPOINT_FORM_FACTOR_SPEAKERS);
    } else if key == key_bytes(PKEY_DEVICE, 14)
        || key == key_bytes(PKEY_DEVICE, 2)
        || key == key_bytes(PKEY_DEVICE_INTERFACE, 2)
    {
        let mut bytes = Vec::new();
        for u in DEVICE_NAME.encode_utf16().chain(std::iter::once(0)) {
            bytes.extend_from_slice(&u.to_le_bytes());
        }
        let p = task_mem(&bytes);
        if p.is_null() {
            return E_FAIL;
        }
        value.cast::<u16>().write_unaligned(VT_LPWSTR);
        value.add(8).cast::<*mut u8>().write_unaligned(p);
    } else if key == key_bytes(PKEY_AUDIO_ENGINE, 0) || key == key_bytes(PKEY_AUDIO_ENGINE, 3) {
        let f = mix_format_bytes();
        let p = task_mem(&f);
        if p.is_null() {
            return E_FAIL;
        }
        value.cast::<u16>().write_unaligned(VT_BLOB);
        value.add(8).cast::<u32>().write_unaligned(f.len() as u32);
        value.add(16).cast::<*mut u8>().write_unaligned(p);
    }
    S_OK
}

// ---- IAudioClient ----

unsafe extern "win64" fn client_get_mix_format(_this: *mut Obj, out: *mut *mut u8) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let p = task_mem(&mix_format_bytes());
    *out = p;
    if p.is_null() {
        E_FAIL
    } else {
        S_OK
    }
}

// ---- IAudioClient (shared mode: a mixing thread plays the ring on the host sound server) ----

use crate::audio_sink::{Ring, Sink, WaveFormat};
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::Mutex;

const AUDCLNT_E_NOT_INITIALIZED: HRESULT = 0x8889_0001_u32 as i32;
const AUDCLNT_E_ALREADY_INITIALIZED: HRESULT = 0x8889_0002_u32 as i32;
const AUDCLNT_E_NOT_STOPPED: HRESULT = 0x8889_0005_u32 as i32;
const AUDCLNT_E_BUFFER_TOO_LARGE: HRESULT = 0x8889_0006_u32 as i32;
const AUDCLNT_E_OUT_OF_ORDER: HRESULT = 0x8889_0007_u32 as i32;
const AUDCLNT_E_INVALID_SIZE: HRESULT = 0x8889_0009_u32 as i32;
const AUDCLNT_E_BUFFER_OPERATION_PENDING: HRESULT = 0x8889_000B_u32 as i32;
const AUDCLNT_E_EXCLUSIVE_MODE_NOT_ALLOWED: HRESULT = 0x8889_000E_u32 as i32;
const AUDCLNT_E_EVENTHANDLE_NOT_EXPECTED: HRESULT = 0x8889_0011_u32 as i32;
const AUDCLNT_E_EVENTHANDLE_NOT_SET: HRESULT = 0x8889_0014_u32 as i32;
const S_FALSE: HRESULT = 1;
const AUDCLNT_STREAMFLAGS_EVENTCALLBACK: u32 = 0x4_0000;
const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 2;
/// Mixing period: 10 ms.
const PERIOD_MS: u32 = 10;
/// Longest ring a shared client gets, in 100 ns units (two seconds).
const MAX_BUFFER_DURATION: i64 = 20_000_000;

/// The state of a shared-mode client, shared with its render client, clock, volume and session
/// objects and with the mixing thread.
struct ClientShared {
    fmt: Mutex<Option<WaveFormat>>,
    ring: Mutex<Ring>,
    started: AtomicBool,
    stop: AtomicBool,
    thread: AtomicBool,
    flush: AtomicBool,
    event_mode: AtomicBool,
    event: AtomicUsize,
    /// Frames of the buffer handed out by `GetBuffer` (valid while `held`).
    held: AtomicBool,
    held_frames: AtomicU32,
    scratch: Mutex<Vec<u8>>,
    /// Frames the mixing thread has taken from the ring (silence included), the latest
    /// reported clock position and the host latency in frames.
    consumed: AtomicU64,
    reported: AtomicU64,
    latency: AtomicU64,
    underruns: AtomicU64,
    primed: AtomicBool,
    /// Session volume: master (f32 bits), mute and per-channel.
    master: AtomicU32,
    mute: AtomicBool,
    channel: [AtomicU32; 8],
}

fn one_bits() -> AtomicU32 {
    AtomicU32::new(1.0f32.to_bits())
}

impl ClientShared {
    fn new() -> ClientShared {
        ClientShared {
            fmt: Mutex::new(None),
            ring: Mutex::new(Ring::new(1, 1)),
            started: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            thread: AtomicBool::new(false),
            flush: AtomicBool::new(false),
            event_mode: AtomicBool::new(false),
            event: AtomicUsize::new(0),
            held: AtomicBool::new(false),
            held_frames: AtomicU32::new(0),
            scratch: Mutex::new(Vec::new()),
            consumed: AtomicU64::new(0),
            reported: AtomicU64::new(0),
            latency: AtomicU64::new(0),
            underruns: AtomicU64::new(0),
            primed: AtomicBool::new(false),
            master: one_bits(),
            mute: AtomicBool::new(false),
            channel: std::array::from_fn(|_| one_bits()),
        }
    }
    fn format(&self) -> Option<WaveFormat> {
        *self.fmt.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn ring(&self) -> std::sync::MutexGuard<'_, Ring> {
        self.ring.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Gain per channel: session master and mute times the channel volume.
    fn gains(&self) -> [f32; 8] {
        let m = if self.mute.load(Ordering::Relaxed) {
            0.0
        } else {
            f32::from_bits(self.master.load(Ordering::Relaxed))
        };
        std::array::from_fn(|i| m * f32::from_bits(self.channel[i].load(Ordering::Relaxed)))
    }
    /// The clock position in frames: what was consumed minus what the host still holds,
    /// never going backwards.
    fn position(&self) -> u64 {
        let p = self
            .consumed
            .load(Ordering::Acquire)
            .saturating_sub(self.latency.load(Ordering::Acquire));
        self.reported.fetch_max(p, Ordering::AcqRel).max(p)
    }
}

/// The mixing thread: every period takes a period of frames from the ring (silence when it
/// runs dry), applies the session volume, plays it and signals the event. With a live sink the
/// blocking write paces it; without one it follows a deadline.
fn mixer(c: Arc<ClientShared>) {
    let Some(fmt) = c.format() else { return };
    let period = fmt.rate / 1000 * PERIOD_MS;
    let mut sink = Sink::open(&fmt, 40);
    let live = sink.is_live();
    let log = std::env::var_os("NATIV64_AUDIO_LOG").is_some();
    let step = Duration::from_millis(PERIOD_MS as u64);
    let mut next = std::time::Instant::now();
    let mut out = Vec::new();
    let mut last_report = std::time::Instant::now();
    let mut peak = 0f32;
    while !c.stop.load(Ordering::Acquire) {
        if c.flush.swap(false, Ordering::AcqRel) {
            sink.flush();
        }
        if !c.started.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(5));
            next = std::time::Instant::now();
            continue;
        }
        if !live {
            next += step;
            let now = std::time::Instant::now();
            if next > now {
                std::thread::sleep(next - now);
            } else if now - next > step * 10 {
                next = now; // far behind (suspended): do not burst
            }
            if !c.started.load(Ordering::Acquire) {
                continue;
            }
        }
        let real = c.ring().pop(period, &mut out);
        if real > 0 {
            c.primed.store(true, Ordering::Release);
        } else if c.primed.load(Ordering::Acquire) {
            c.underruns.fetch_add(1, Ordering::Relaxed);
        }
        fmt.apply_gain(&mut out, &c.gains());
        if log {
            peak = peak.max(fmt.peak(&out));
        }
        if live {
            sink.write(&out);
            c.latency.store(sink.latency_frames(), Ordering::Release);
        }
        c.consumed.fetch_add(period as u64, Ordering::AcqRel);
        let ev = c.event.load(Ordering::Acquire);
        if ev != 0 {
            crate::handles::set_event(ev);
        }
        if log && last_report.elapsed() >= Duration::from_secs(5) {
            last_report = std::time::Instant::now();
            eprintln!(
                "nativ64: audio: {} Hz x{} live={} played={} underruns={} padding={} peak={:.3}",
                fmt.rate,
                fmt.channels,
                live,
                c.consumed.load(Ordering::Relaxed),
                c.underruns.load(Ordering::Relaxed),
                c.ring().padding(),
                std::mem::take(&mut peak)
            );
        }
    }
}

unsafe fn client<'a>(this: *mut Obj) -> &'a Arc<ClientShared> {
    match &(*this).extra {
        Extra::Client(c) => c,
        _ => unreachable!("not a client"),
    }
}

/// `Initialize(mode, flags, bufferDuration, period, format, session)`: shared mode only (the
/// host mixes), any format the host sound server can convert.
unsafe extern "win64" fn client_initialize(
    this: *mut Obj,
    mode: u32,
    flags: u32,
    duration: i64,
    _period: i64,
    fmt: *const u8,
    _session: *const Guid,
) -> HRESULT {
    if fmt.is_null() {
        return E_POINTER;
    }
    let c = client(this);
    if c.format().is_some() {
        return AUDCLNT_E_ALREADY_INITIALIZED;
    }
    if mode != 0 {
        return AUDCLNT_E_EXCLUSIVE_MODE_NOT_ALLOWED;
    }
    let Some(f) = WaveFormat::parse(fmt) else {
        return AUDCLNT_E_UNSUPPORTED_FORMAT;
    };
    let period = f.rate / 1000 * PERIOD_MS;
    // Shared mode: the guest's duration is a wish; a huge one would size the ring from guest
    // input alone (and overflow), so it is capped at two seconds.
    let duration = duration.clamp(0, MAX_BUFFER_DURATION) as u64;
    let frames = (duration * f.rate as u64 / 10_000_000) as u32;
    *c.ring() = Ring::new(frames.max(period * 2), f.block);
    c.event_mode.store(
        flags & AUDCLNT_STREAMFLAGS_EVENTCALLBACK != 0,
        Ordering::Release,
    );
    *c.fmt.lock().unwrap_or_else(|e| e.into_inner()) = Some(f);
    S_OK
}

unsafe extern "win64" fn client_buffer_size(this: *mut Obj, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let c = client(this);
    if c.format().is_none() {
        return AUDCLNT_E_NOT_INITIALIZED;
    }
    *out = c.ring().capacity();
    S_OK
}

/// `GetStreamLatency`: one period plus what the host holds.
unsafe extern "win64" fn client_latency(this: *mut Obj, out: *mut i64) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let c = client(this);
    let Some(f) = c.format() else {
        return AUDCLNT_E_NOT_INITIALIZED;
    };
    let host = c.latency.load(Ordering::Acquire) * 10_000_000 / f.rate as u64;
    *out = 100_000 + host as i64;
    S_OK
}

/// `GetCurrentPadding`: frames written and not yet played.
unsafe extern "win64" fn client_padding(this: *mut Obj, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let c = client(this);
    if c.format().is_none() {
        return AUDCLNT_E_NOT_INITIALIZED;
    }
    *out = c.ring().padding();
    S_OK
}

/// `IsFormatSupported(mode, format, &closest)`: shared mode takes what the host converts; else
/// the mix format is offered as the closest match.
unsafe extern "win64" fn client_is_format_supported(
    _this: *mut Obj,
    mode: u32,
    fmt: *const u8,
    closest: *mut *mut u8,
) -> HRESULT {
    if fmt.is_null() {
        return E_POINTER;
    }
    if !closest.is_null() {
        *closest = std::ptr::null_mut();
    }
    if mode == 0 && WaveFormat::parse(fmt).is_some() {
        return S_OK;
    }
    if mode == 0 && !closest.is_null() {
        *closest = task_mem(&mix_format_bytes());
        return S_FALSE;
    }
    AUDCLNT_E_UNSUPPORTED_FORMAT
}

unsafe extern "win64" fn client_device_period(
    _this: *mut Obj,
    default: *mut i64,
    minimum: *mut i64,
) -> HRESULT {
    if !default.is_null() {
        *default = 100_000;
    }
    if !minimum.is_null() {
        *minimum = 30_000;
    }
    S_OK
}

unsafe extern "win64" fn client_start(this: *mut Obj) -> HRESULT {
    let c = client(this).clone();
    if c.format().is_none() {
        return AUDCLNT_E_NOT_INITIALIZED;
    }
    if c.event_mode.load(Ordering::Acquire) && c.event.load(Ordering::Acquire) == 0 {
        return AUDCLNT_E_EVENTHANDLE_NOT_SET;
    }
    if c.started.swap(true, Ordering::AcqRel) {
        return AUDCLNT_E_NOT_STOPPED;
    }
    if !c.thread.swap(true, Ordering::AcqRel) {
        let _ = std::thread::Builder::new()
            .name("n64-audio".into())
            .spawn(move || mixer(c));
    }
    S_OK
}

unsafe extern "win64" fn client_stop(this: *mut Obj) -> HRESULT {
    let c = client(this);
    if c.format().is_none() {
        return AUDCLNT_E_NOT_INITIALIZED;
    }
    if c.started.swap(false, Ordering::AcqRel) {
        S_OK
    } else {
        S_FALSE
    }
}

/// `Reset`: only while stopped and with no buffer out; empties the ring and rewinds the clock.
unsafe extern "win64" fn client_reset(this: *mut Obj) -> HRESULT {
    let c = client(this);
    if c.format().is_none() {
        return AUDCLNT_E_NOT_INITIALIZED;
    }
    if c.started.load(Ordering::Acquire) {
        return AUDCLNT_E_NOT_STOPPED;
    }
    if c.held.load(Ordering::Acquire) {
        return AUDCLNT_E_BUFFER_OPERATION_PENDING;
    }
    c.ring().clear();
    c.flush.store(true, Ordering::Release);
    c.consumed.store(0, Ordering::Release);
    c.reported.store(0, Ordering::Release);
    c.latency.store(0, Ordering::Release);
    S_OK
}

unsafe extern "win64" fn client_set_event(this: *mut Obj, event: usize) -> HRESULT {
    let c = client(this);
    if c.format().is_none() {
        return AUDCLNT_E_NOT_INITIALIZED;
    }
    if !c.event_mode.load(Ordering::Acquire) {
        return AUDCLNT_E_EVENTHANDLE_NOT_EXPECTED;
    }
    c.event.store(event, Ordering::Release);
    S_OK
}

/// `GetService(iid, &service)`: the render client, the stream clock, the session volume
/// (`ISimpleAudioVolume`, `IAudioStreamVolume`) and the session control.
unsafe extern "win64" fn client_get_service(this: *mut Obj, iid: *const Guid, out: Out) -> HRESULT {
    if out.is_null() || iid.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    let kind = if *iid == IID_IAUDIO_RENDER_CLIENT {
        Kind::RenderClient
    } else if *iid == IID_IAUDIO_CLOCK {
        Kind::AudioClock
    } else if *iid == IID_ISIMPLE_AUDIO_VOLUME {
        Kind::SimpleVolume
    } else if *iid == IID_IAUDIO_STREAM_VOLUME {
        Kind::StreamVolume
    } else if *iid == IID_IAUDIO_SESSION_CONTROL {
        Kind::SessionControl
    } else {
        return E_NOINTERFACE;
    };
    if client(this).format().is_none() {
        return AUDCLNT_E_NOT_INITIALIZED;
    }
    *out = new_obj_with(kind, Extra::Client(client(this).clone()));
    S_OK
}

/// `IAudioRenderClient::GetBuffer(frames, &data)`: room for `frames` frames in the endpoint
/// buffer, one outstanding buffer at a time; its bytes are queued at `ReleaseBuffer`.
unsafe extern "win64" fn render_get_buffer(
    this: *mut Obj,
    frames: u32,
    out: *mut *mut u8,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    let c = client(this);
    let Some(f) = c.format() else {
        return AUDCLNT_E_NOT_INITIALIZED;
    };
    if c.held.load(Ordering::Acquire) {
        return AUDCLNT_E_OUT_OF_ORDER;
    }
    if frames > c.ring().free() {
        return AUDCLNT_E_BUFFER_TOO_LARGE;
    }
    let mut b = c.scratch.lock().unwrap_or_else(|e| e.into_inner());
    b.clear();
    b.resize((frames as usize * f.block as usize).max(1), 0);
    *out = b.as_mut_ptr();
    c.held_frames.store(frames, Ordering::Release);
    c.held.store(true, Ordering::Release);
    S_OK
}

/// `ReleaseBuffer(frames, flags)`: queues the first `frames` frames of the buffer (silence with
/// `AUDCLNT_BUFFERFLAGS_SILENT`).
unsafe extern "win64" fn render_release_buffer(this: *mut Obj, frames: u32, flags: u32) -> HRESULT {
    let c = client(this);
    if !c.held.load(Ordering::Acquire) {
        return AUDCLNT_E_OUT_OF_ORDER;
    }
    if frames > c.held_frames.load(Ordering::Acquire) {
        return AUDCLNT_E_INVALID_SIZE;
    }
    let b = c.scratch.lock().unwrap_or_else(|e| e.into_inner());
    let data = (flags & AUDCLNT_BUFFERFLAGS_SILENT == 0).then_some(&b[..]);
    c.ring().push(frames, data);
    c.held.store(false, Ordering::Release);
    S_OK
}

unsafe extern "win64" fn clock_frequency(this: *mut Obj, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = client(this).format().map_or(SAMPLE_RATE, |f| f.rate) as u64;
    S_OK
}

/// `GetPosition(&position, &qpc)`: frames played (the clock is in frames).
unsafe extern "win64" fn clock_position(this: *mut Obj, pos: *mut u64, qpc: *mut u64) -> HRESULT {
    let c = client(this);
    if pos.is_null() {
        return E_POINTER;
    }
    *pos = c.position();
    if !qpc.is_null() {
        *qpc = crate::api_ms_win_core_profile::title_ns() / 100;
    }
    S_OK
}

unsafe extern "win64" fn clock_characteristics(_this: *mut Obj, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = 1; // AUDIOCLOCK_CHARACTERISTIC_FIXED_FREQ
    S_OK
}

// ---- ISimpleAudioVolume, IAudioStreamVolume, IAudioSessionControl ----

unsafe extern "win64" fn volume_set_master(
    this: *mut Obj,
    level: f32,
    _ctx: *const Guid,
) -> HRESULT {
    if !(0.0..=1.0).contains(&level) {
        return E_INVALIDARG;
    }
    client(this)
        .master
        .store(level.to_bits(), Ordering::Relaxed);
    S_OK
}

unsafe extern "win64" fn volume_get_master(this: *mut Obj, out: *mut f32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = f32::from_bits(client(this).master.load(Ordering::Relaxed));
    S_OK
}

unsafe extern "win64" fn volume_set_mute(this: *mut Obj, mute: i32, _ctx: *const Guid) -> HRESULT {
    client(this).mute.store(mute != 0, Ordering::Relaxed);
    S_OK
}

unsafe extern "win64" fn volume_get_mute(this: *mut Obj, out: *mut i32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = client(this).mute.load(Ordering::Relaxed) as i32;
    S_OK
}

fn channel_count(c: &ClientShared) -> u32 {
    c.format().map_or(0, |f| f.channels as u32)
}

unsafe extern "win64" fn stream_volume_count(this: *mut Obj, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = channel_count(client(this));
    S_OK
}

unsafe extern "win64" fn stream_volume_set(this: *mut Obj, index: u32, level: f32) -> HRESULT {
    let c = client(this);
    if index >= channel_count(c) || !(0.0..=1.0).contains(&level) {
        return E_INVALIDARG;
    }
    c.channel[index as usize].store(level.to_bits(), Ordering::Relaxed);
    S_OK
}

unsafe extern "win64" fn stream_volume_get(this: *mut Obj, index: u32, out: *mut f32) -> HRESULT {
    let c = client(this);
    if out.is_null() {
        return E_POINTER;
    }
    if index >= channel_count(c) {
        return E_INVALIDARG;
    }
    *out = f32::from_bits(c.channel[index as usize].load(Ordering::Relaxed));
    S_OK
}

unsafe extern "win64" fn stream_volume_set_all(
    this: *mut Obj,
    count: u32,
    levels: *const f32,
) -> HRESULT {
    let c = client(this);
    if levels.is_null() {
        return E_POINTER;
    }
    if count != channel_count(c) {
        return E_INVALIDARG;
    }
    for (i, slot) in c.channel.iter().take(count as usize).enumerate() {
        let v = levels.add(i).read_unaligned();
        if !(0.0..=1.0).contains(&v) {
            return E_INVALIDARG;
        }
        slot.store(v.to_bits(), Ordering::Relaxed);
    }
    S_OK
}

unsafe extern "win64" fn stream_volume_get_all(
    this: *mut Obj,
    count: u32,
    out: *mut f32,
) -> HRESULT {
    let c = client(this);
    if out.is_null() {
        return E_POINTER;
    }
    if count != channel_count(c) {
        return E_INVALIDARG;
    }
    for (i, slot) in c.channel.iter().take(count as usize).enumerate() {
        out.add(i)
            .write_unaligned(f32::from_bits(slot.load(Ordering::Relaxed)));
    }
    S_OK
}

/// `IAudioSessionControl::GetState`: 0 inactive, 1 active.
unsafe extern "win64" fn session_get_state(this: *mut Obj, out: *mut i32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = client(this).started.load(Ordering::Acquire) as i32;
    S_OK
}

/// An empty CoTaskMem string (display name, icon path).
unsafe extern "win64" fn session_empty_string(_this: *mut Obj, out: *mut *mut u16) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = task_mem(&[0, 0]).cast();
    S_OK
}

/// `SetDisplayName`, `SetIconPath`, `SetGroupingParam`, notification (un)registration: accepted
/// and forgotten.
unsafe extern "win64" fn session_ignore(
    _this: *mut Obj,
    _a: *const c_void,
    _b: *const c_void,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn session_get_grouping(_this: *mut Obj, out: *mut Guid) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = Guid::new(0, 0, 0, [0; 8]);
    S_OK
}

// ---- ISpatialAudioClient ----

/// Float, 48 kHz, mono or stereo-or-more channels as WAVEFORMATEX(EXTENSIBLE).
unsafe fn format_supported(fmt: *const u8) -> bool {
    let tag = fmt.cast::<u16>().read_unaligned();
    let rate = fmt.add(4).cast::<u32>().read_unaligned();
    let bits = fmt.add(14).cast::<u16>().read_unaligned();
    let float = match tag {
        3 => true,
        0xFFFE => {
            let sub = fmt.add(24).cast::<u32>().read_unaligned();
            sub == 3
        }
        _ => false,
    };
    float && bits == 32 && rate == SAMPLE_RATE
}

/// Dynamic objects a stream may ask for. Windows Sonic offers 15 plus the static ones; the number
/// only has to be positive for a title that checks it.
const MAX_DYNAMIC_OBJECTS: u32 = 16;
/// Static speaker mask: front left and right, as the mix format.
const STATIC_MASK: u32 = 3;

/// `GetStaticObjectPosition(type, &x, &y, &z)`: unit-sphere guesses per speaker bit (unverified;
/// x right, y up, z towards the listener, so front is -1).
unsafe extern "win64" fn spatial_static_position(
    _this: *mut Obj,
    ty: u32,
    x: *mut f32,
    y: *mut f32,
    z: *mut f32,
) -> HRESULT {
    if x.is_null() || y.is_null() || z.is_null() {
        return E_POINTER;
    }
    if ty.count_ones() != 1 || ty & 0x3_FFFF == 0 {
        return E_INVALIDARG;
    }
    let (px, py, pz) = match ty {
        0x1 => (-1.0, 0.0, -1.0),
        0x2 => (1.0, 0.0, -1.0),
        0x4 => (0.0, 0.0, -1.0),
        0x8 => (0.0, -1.0, 0.0),
        0x10 => (-1.0, 0.0, 1.0),
        0x20 => (1.0, 0.0, 1.0),
        _ => (0.0, 0.0, 0.0),
    };
    *x = px;
    *y = py;
    *z = pz;
    S_OK
}

unsafe extern "win64" fn spatial_static_mask(_this: *mut Obj, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = STATIC_MASK;
    S_OK
}

unsafe extern "win64" fn spatial_max_dynamic(_this: *mut Obj, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = MAX_DYNAMIC_OBJECTS;
    S_OK
}

/// `GetMaxFrameCount(format, &frames)`: one 10 ms period.
unsafe extern "win64" fn spatial_max_frames(
    _this: *mut Obj,
    fmt: *const u8,
    out: *mut u32,
) -> HRESULT {
    if fmt.is_null() || out.is_null() {
        return E_POINTER;
    }
    if !format_supported(fmt) {
        return AUDCLNT_E_UNSUPPORTED_FORMAT;
    }
    *out = PERIOD_FRAMES;
    S_OK
}

unsafe extern "win64" fn spatial_stream_available(
    _this: *mut Obj,
    iid: *const Guid,
    _params: *const u8,
) -> HRESULT {
    if iid.is_null() {
        return E_POINTER;
    }
    S_OK
}

unsafe extern "win64" fn spatial_get_format_enumerator(_this: *mut Obj, out: Out) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    give(out, Kind::FormatEnumerator)
}

unsafe extern "win64" fn spatial_is_format_supported(_this: *mut Obj, fmt: *const u8) -> HRESULT {
    if fmt.is_null() {
        return E_POINTER;
    }
    if format_supported(fmt) {
        S_OK
    } else {
        AUDCLNT_E_UNSUPPORTED_FORMAT
    }
}

/// `ActivateSpatialAudioStream(&PROPVARIANT params, iid, &stream)`. The PROPVARIANT is a VT_BLOB
/// holding `SpatialAudioObjectRenderStreamActivationParams`: format pointer, static type mask,
/// min / max dynamic objects (+12, +16), category, event handle (+24), notify object.
unsafe extern "win64" fn spatial_activate_stream(
    _this: *mut Obj,
    params: *const u8,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if params.is_null() || iid.is_null() {
        return E_POINTER;
    }
    let iid = *iid;
    if iid != IID_ISPATIAL_RENDER_STREAM && iid != IID_ISPATIAL_RENDER_STREAM_BASE {
        return E_NOINTERFACE;
    }
    let vt = params.cast::<u16>().read_unaligned();
    let blob = params.add(16).cast::<*const u8>().read_unaligned();
    if vt != VT_BLOB || blob.is_null() {
        return E_INVALIDARG;
    }
    let max_objects = blob.add(16).cast::<u32>().read_unaligned();
    let event = blob.add(24).cast::<usize>().read_unaligned();
    let shared = Arc::new(StreamShared {
        started: AtomicBool::new(false),
        stop: AtomicBool::new(false),
        event,
        max_objects,
    });
    *out = new_obj_with(
        Kind::Stream,
        Extra::Stream {
            shared,
            clock_running: false,
        },
    );
    S_OK
}

// ---- ISpatialAudioObjectRenderStream (null device: a clock thread signals the event) ----

unsafe fn stream_shared<'a>(this: *mut Obj) -> &'a Arc<StreamShared> {
    match &(*this).extra {
        Extra::Stream { shared, .. } => shared,
        _ => unreachable!("not a stream"),
    }
}

unsafe extern "win64" fn stream_available_objects(this: *mut Obj, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = stream_shared(this).max_objects;
    S_OK
}

unsafe extern "win64" fn stream_start(this: *mut Obj) -> HRESULT {
    let shared = stream_shared(this).clone();
    shared.started.store(true, Ordering::Release);
    if let Extra::Stream { clock_running, .. } = &mut (*this).extra {
        if !*clock_running {
            *clock_running = true;
            std::thread::spawn(move || {
                while !shared.stop.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(10));
                    if shared.started.load(Ordering::Acquire) && shared.event != 0 {
                        crate::handles::set_event(shared.event);
                    }
                }
            });
        }
    }
    S_OK
}

unsafe extern "win64" fn stream_stop(this: *mut Obj) -> HRESULT {
    stream_shared(this).started.store(false, Ordering::Release);
    S_OK
}

unsafe extern "win64" fn stream_reset(_this: *mut Obj) -> HRESULT {
    S_OK
}

/// `BeginUpdatingAudioObjects(&available, &frames)`.
unsafe extern "win64" fn stream_begin(
    this: *mut Obj,
    avail: *mut u32,
    frames: *mut u32,
) -> HRESULT {
    if avail.is_null() || frames.is_null() {
        return E_POINTER;
    }
    *avail = stream_shared(this).max_objects;
    *frames = PERIOD_FRAMES;
    S_OK
}

unsafe extern "win64" fn stream_end(_this: *mut Obj) -> HRESULT {
    S_OK
}

/// `ActivateSpatialAudioObject(type, &object)`.
unsafe extern "win64" fn stream_activate_object(_this: *mut Obj, _ty: u32, out: Out) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = new_obj_with(
        Kind::SpatialObject,
        Extra::Buffer(vec![0f32; PERIOD_FRAMES as usize].into_boxed_slice()),
    );
    S_OK
}

// ---- ISpatialAudioObject ----

/// `GetBuffer(&bytes_ptr, &byte_count)`: a scratch period that is discarded.
unsafe extern "win64" fn object_get_buffer(
    this: *mut Obj,
    buf: *mut *mut u8,
    bytes: *mut u32,
) -> HRESULT {
    if buf.is_null() || bytes.is_null() {
        return E_POINTER;
    }
    match &mut (*this).extra {
        Extra::Buffer(b) => {
            *buf = b.as_mut_ptr().cast();
            *bytes = (b.len() * 4) as u32;
            S_OK
        }
        _ => E_FAIL,
    }
}

unsafe extern "win64" fn object_set_end_of_stream(_this: *mut Obj, _frames: u32) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn object_is_active(_this: *mut Obj, out: *mut i32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = 1;
    S_OK
}

unsafe extern "win64" fn object_get_type(_this: *mut Obj, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = 0; // AudioObjectType_Dynamic
    S_OK
}

unsafe extern "win64" fn object_set_position(
    _this: *mut Obj,
    _x: f32,
    _y: f32,
    _z: f32,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn object_set_volume(_this: *mut Obj, _volume: f32) -> HRESULT {
    S_OK
}

// ---- IAudioFormatEnumerator ----

unsafe extern "win64" fn formats_count(_this: *mut Obj, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = 1;
    S_OK
}

/// The enumerator's own copy of the format; the title only reads it.
static MIX_FORMAT_STATIC: std::sync::OnceLock<[u8; MIX_FORMAT_SIZE]> = std::sync::OnceLock::new();

unsafe extern "win64" fn formats_get(_this: *mut Obj, index: u32, out: *mut *const u8) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null();
    if index != 0 {
        return E_INVALIDARG;
    }
    *out = MIX_FORMAT_STATIC.get_or_init(mix_format_bytes).as_ptr();
    S_OK
}

static ENUMERATOR: Table = vtable!(0;
    3 => enum_endpoints, 4 => default_endpoint, 5 => get_device_by_id,
    6 => register_notification, 7 => register_notification);
static COLLECTION: Table = vtable!(1; 3 => collection_count, 4 => collection_item);
static DEVICE: Table = vtable!(2;
    3 => device_activate, 4 => device_open_property_store,
    5 => device_get_id, 6 => device_get_state);
static ENDPOINT: Table = vtable!(9; 3 => endpoint_get_data_flow);
static PROPERTY_STORE: Table = vtable!(3; 3 => store_get_count, 5 => store_get_value);
static AUDIO_CLIENT: Table = vtable!(4;
    3 => client_initialize, 4 => client_buffer_size, 5 => client_latency,
    6 => client_padding, 7 => client_is_format_supported, 8 => client_get_mix_format,
    9 => client_device_period, 10 => client_start, 11 => client_stop, 12 => client_reset,
    13 => client_set_event, 14 => client_get_service);
static RENDER_CLIENT: Table = vtable!(10; 3 => render_get_buffer, 4 => render_release_buffer);
static AUDIO_CLOCK: Table = vtable!(11;
    3 => clock_frequency, 4 => clock_position, 5 => clock_characteristics);
static SIMPLE_VOLUME: Table = vtable!(12;
    3 => volume_set_master, 4 => volume_get_master, 5 => volume_set_mute, 6 => volume_get_mute);
static STREAM_VOLUME: Table = vtable!(13;
    3 => stream_volume_count, 4 => stream_volume_set, 5 => stream_volume_get,
    6 => stream_volume_set_all, 7 => stream_volume_get_all);
static SESSION_CONTROL: Table = vtable!(14;
    3 => session_get_state, 4 => session_empty_string, 5 => session_ignore,
    6 => session_empty_string, 7 => session_ignore, 8 => session_get_grouping,
    9 => session_ignore, 10 => session_ignore, 11 => session_ignore);
static SPATIAL_CLIENT: Table = vtable!(5;
    3 => spatial_static_position, 4 => spatial_static_mask, 5 => spatial_max_dynamic,
    6 => spatial_get_format_enumerator, 7 => spatial_max_frames,
    8 => spatial_is_format_supported, 9 => spatial_stream_available,
    10 => spatial_activate_stream);
static STREAM: Table = vtable!(7;
    3 => stream_available_objects, 5 => stream_start, 6 => stream_stop, 7 => stream_reset,
    8 => stream_begin, 9 => stream_end, 10 => stream_activate_object);
static SPATIAL_OBJECT: Table = vtable!(8;
    3 => object_get_buffer, 4 => object_set_end_of_stream, 5 => object_is_active,
    6 => object_get_type, 7 => object_set_position, 8 => object_set_volume);
static FORMAT_ENUMERATOR: Table = vtable!(6; 3 => formats_count, 4 => formats_get);

/// `CoCreateInstance` for `MMDeviceEnumerator`: `Ok` with the object (already queried for
/// `iid`), or the failing HRESULT with `*out` NULL.
///
/// # Safety
/// `iid` and `out` are valid, non-NULL pointers.
pub unsafe fn create_enumerator(outer: *mut u8, iid: *const Guid, out: Out) -> HRESULT {
    *out = std::ptr::null_mut();
    if !outer.is_null() {
        return E_NOAGGREGATION;
    }
    if iid.is_null() {
        return E_POINTER;
    }
    let obj = new_obj(Kind::Enumerator).cast::<Obj>();
    let hr = query_interface(obj, iid, out);
    release(obj);
    hr
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    unsafe fn slot<F: Copy>(o: *mut c_void, n: usize) -> F {
        let vt = *(o as *const *const *const ());
        std::mem::transmute_copy(&*vt.add(n))
    }
    unsafe fn rel(o: *mut c_void) {
        let f: unsafe extern "win64" fn(*mut c_void) -> u32 = slot(o, 2);
        f(o);
    }

    unsafe fn enumerator() -> *mut c_void {
        let mut e = null_mut();
        assert_eq!(
            create_enumerator(null_mut(), &IID_IMMDEVICE_ENUMERATOR, &mut e),
            S_OK
        );
        e
    }

    unsafe fn default_device(e: *mut c_void) -> *mut c_void {
        let f: unsafe extern "win64" fn(*mut c_void, u32, u32, Out) -> HRESULT = slot(e, 4);
        let mut d = null_mut();
        assert_eq!(f(e, 0, 0, &mut d), S_OK);
        d
    }

    unsafe fn activate(d: *mut c_void, iid: &Guid, out: Out) -> HRESULT {
        let f: unsafe extern "win64" fn(
            *mut c_void,
            *const Guid,
            u32,
            *mut c_void,
            Out,
        ) -> HRESULT = slot(d, 3);
        f(d, iid, 1, null_mut(), out)
    }

    #[test]
    fn enumerator_to_mix_format() {
        unsafe {
            let e = enumerator();
            let d = default_device(e);
            let mut c = null_mut();
            assert_eq!(activate(d, &IID_IAUDIO_CLIENT, &mut c), S_OK);
            let f: unsafe extern "win64" fn(*mut c_void, *mut *mut u8) -> HRESULT = slot(c, 8);
            let mut fmt = null_mut();
            assert_eq!(f(c, &mut fmt), S_OK);
            assert!(format_supported(fmt));
            assert_eq!(fmt.add(2).cast::<u16>().read_unaligned(), 2);
            libc::free(fmt.cast());
            rel(c);
            rel(d);
            rel(e);
        }
    }

    #[test]
    fn collection_has_one_device() {
        unsafe {
            let e = enumerator();
            let f: unsafe extern "win64" fn(*mut c_void, u32, u32, Out) -> HRESULT = slot(e, 3);
            let mut coll = null_mut();
            assert_eq!(f(e, 0, DEVICE_STATE_ACTIVE, &mut coll), S_OK);
            let count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HRESULT = slot(coll, 3);
            let mut n = 0;
            assert_eq!(count(coll, &mut n), S_OK);
            assert_eq!(n, 1);
            let item: unsafe extern "win64" fn(*mut c_void, u32, Out) -> HRESULT = slot(coll, 4);
            let mut d = null_mut();
            assert_eq!(item(coll, 1, &mut d), E_INVALIDARG);
            assert!(d.is_null());
            assert_eq!(item(coll, 0, &mut d), S_OK);
            let state: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HRESULT = slot(d, 6);
            let mut s = 0;
            assert_eq!(state(d, &mut s), S_OK);
            assert_eq!(s, DEVICE_STATE_ACTIVE);
            rel(d);
            rel(coll);
            rel(e);
        }
    }

    #[test]
    fn a_huge_buffer_duration_is_capped() {
        unsafe {
            let e = enumerator();
            let d = default_device(e);
            let mut c = null_mut();
            assert_eq!(activate(d, &IID_IAUDIO_CLIENT, &mut c), S_OK);
            let fmt = mix_format_bytes();
            let init: unsafe extern "win64" fn(
                *mut c_void,
                u32,
                u32,
                i64,
                i64,
                *const u8,
                *const Guid,
            ) -> HRESULT = slot(c, 3);
            assert_eq!(init(c, 0, 0, i64::MAX, 0, fmt.as_ptr(), null()), S_OK);
            let size: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HRESULT = slot(c, 4);
            let mut n = 0;
            assert_eq!(size(c, &mut n), S_OK);
            assert_eq!(n, 96_000); // 2 s at 48 kHz
            rel(c);
            rel(d);
            rel(e);
        }
    }

    #[test]
    fn shared_client_is_a_silent_paced_sink() {
        unsafe {
            let e = enumerator();
            let d = default_device(e);
            let mut c = null_mut();
            assert_eq!(activate(d, &IID_IAUDIO_CLIENT, &mut c), S_OK);
            let fmt = mix_format_bytes();
            let init: unsafe extern "win64" fn(
                *mut c_void,
                u32,
                u32,
                i64,
                i64,
                *const u8,
                *const Guid,
            ) -> HRESULT = slot(c, 3);
            assert_eq!(init(c, 0, 0x4_0000, 200_000, 0, fmt.as_ptr(), null()), S_OK);
            let size: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HRESULT = slot(c, 4);
            let mut n = 0;
            assert_eq!(size(c, &mut n), S_OK);
            assert_eq!(n, 960); // 20 ms at 48 kHz
            let ev = crate::handles::create_event(None, false, false);
            let set_event: unsafe extern "win64" fn(*mut c_void, usize) -> HRESULT = slot(c, 13);
            assert_eq!(set_event(c, ev as usize), S_OK);
            let service: unsafe extern "win64" fn(*mut c_void, *const Guid, Out) -> HRESULT =
                slot(c, 14);
            let (mut rc, mut clock) = (null_mut(), null_mut());
            assert_eq!(service(c, &IID_IAUDIO_RENDER_CLIENT, &mut rc), S_OK);
            assert_eq!(service(c, &IID_IAUDIO_CLOCK, &mut clock), S_OK);
            let start: unsafe extern "win64" fn(*mut c_void) -> HRESULT = slot(c, 10);
            assert_eq!(start(c), S_OK);
            assert_eq!(crate::handles::wait(&[ev], false, 500), 0);
            let getb: unsafe extern "win64" fn(*mut c_void, u32, *mut *mut u8) -> HRESULT =
                slot(rc, 3);
            let mut p = null_mut();
            assert_eq!(getb(rc, 480, &mut p), S_OK);
            assert!(!p.is_null());
            *p.add(480 * 8 - 1) = 1; // the whole buffer is writable
            let pos: unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> HRESULT =
                slot(clock, 4);
            let (mut a, mut q) = (0u64, 0u64);
            assert_eq!(pos(clock, &mut a, &mut q), S_OK);
            assert!(a > 0 && q > 0);
            let stop: unsafe extern "win64" fn(*mut c_void) -> HRESULT = slot(c, 11);
            assert_eq!(stop(c), S_OK);
            std::thread::sleep(Duration::from_millis(30)); // a tick in flight lands
            let frozen = {
                assert_eq!(pos(clock, &mut a, &mut q), S_OK);
                a
            };
            std::thread::sleep(Duration::from_millis(30));
            assert_eq!(pos(clock, &mut a, &mut q), S_OK);
            assert_eq!(a, frozen);
            rel(clock);
            rel(rc);
            rel(c);
            rel(d);
            rel(e);
        }
    }

    #[test]
    fn render_client_buffer_and_padding_semantics() {
        unsafe {
            let e = enumerator();
            let d = default_device(e);
            let mut c = null_mut();
            assert_eq!(activate(d, &IID_IAUDIO_CLIENT, &mut c), S_OK);
            let init: unsafe extern "win64" fn(
                *mut c_void,
                u32,
                u32,
                i64,
                i64,
                *const u8,
                *const Guid,
            ) -> HRESULT = slot(c, 3);
            let size: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HRESULT = slot(c, 4);
            let padding: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HRESULT = slot(c, 6);
            let service: unsafe extern "win64" fn(*mut c_void, *const Guid, Out) -> HRESULT =
                slot(c, 14);
            let mut n = 0;
            assert_eq!(size(c, &mut n), AUDCLNT_E_NOT_INITIALIZED);
            let mut rc = null_mut();
            assert_eq!(
                service(c, &IID_IAUDIO_RENDER_CLIENT, &mut rc),
                AUDCLNT_E_NOT_INITIALIZED
            );
            let fmt = mix_format_for(6);
            // exclusive mode is refused, an odd format too
            assert_eq!(
                init(c, 1, 0, 200_000, 0, fmt.as_ptr(), null()),
                AUDCLNT_E_EXCLUSIVE_MODE_NOT_ALLOWED
            );
            let mut bad = fmt;
            bad[14..16].copy_from_slice(&8u16.to_le_bytes());
            assert_eq!(
                init(c, 0, 0, 200_000, 0, bad.as_ptr(), null()),
                AUDCLNT_E_UNSUPPORTED_FORMAT
            );
            // a 5.1 float buffer of 100 ms, polled (no event)
            assert_eq!(init(c, 0, 0, 1_000_000, 0, fmt.as_ptr(), null()), S_OK);
            assert_eq!(
                init(c, 0, 0, 1_000_000, 0, fmt.as_ptr(), null()),
                AUDCLNT_E_ALREADY_INITIALIZED
            );
            assert_eq!(size(c, &mut n), S_OK);
            assert_eq!(n, 4800);
            let set_event: unsafe extern "win64" fn(*mut c_void, usize) -> HRESULT = slot(c, 13);
            assert_eq!(set_event(c, 1), AUDCLNT_E_EVENTHANDLE_NOT_EXPECTED);
            assert_eq!(service(c, &IID_IAUDIO_RENDER_CLIENT, &mut rc), S_OK);
            let getb: unsafe extern "win64" fn(*mut c_void, u32, *mut *mut u8) -> HRESULT =
                slot(rc, 3);
            let relb: unsafe extern "win64" fn(*mut c_void, u32, u32) -> HRESULT = slot(rc, 4);
            let mut p = null_mut();
            assert_eq!(relb(rc, 0, 0), AUDCLNT_E_OUT_OF_ORDER);
            assert_eq!(getb(rc, 4801, &mut p), AUDCLNT_E_BUFFER_TOO_LARGE);
            assert_eq!(getb(rc, 4000, &mut p), S_OK);
            assert_eq!(getb(rc, 10, &mut p), AUDCLNT_E_OUT_OF_ORDER);
            assert_eq!(relb(rc, 4001, 0), AUDCLNT_E_INVALID_SIZE);
            assert_eq!(relb(rc, 3000, 0), S_OK);
            assert_eq!(padding(c, &mut n), S_OK);
            assert_eq!(n, 3000);
            assert_eq!(getb(rc, 1801, &mut p), AUDCLNT_E_BUFFER_TOO_LARGE); // only 1800 left
            assert_eq!(getb(rc, 1800, &mut p), S_OK);
            assert_eq!(relb(rc, 1800, AUDCLNT_BUFFERFLAGS_SILENT), S_OK);
            assert_eq!(padding(c, &mut n), S_OK);
            assert_eq!(n, 4800);
            // played at 48 kHz in real time: padding drains
            let start: unsafe extern "win64" fn(*mut c_void) -> HRESULT = slot(c, 10);
            let stop: unsafe extern "win64" fn(*mut c_void) -> HRESULT = slot(c, 11);
            let reset: unsafe extern "win64" fn(*mut c_void) -> HRESULT = slot(c, 12);
            assert_eq!(start(c), S_OK);
            assert_eq!(start(c), AUDCLNT_E_NOT_STOPPED);
            assert_eq!(reset(c), AUDCLNT_E_NOT_STOPPED);
            std::thread::sleep(Duration::from_millis(250));
            assert_eq!(padding(c, &mut n), S_OK);
            assert!(n < 4800 - 480 * 3 && n > 0 || n == 0, "padding {n}");
            assert_eq!(stop(c), S_OK);
            assert_eq!(stop(c), S_FALSE);
            assert_eq!(reset(c), S_OK);
            assert_eq!(padding(c, &mut n), S_OK);
            assert_eq!(n, 0);
            rel(rc);
            rel(c);
            rel(d);
            rel(e);
        }
    }

    #[test]
    fn session_volume_and_names() {
        unsafe {
            let e = enumerator();
            let d = default_device(e);
            let mut c = null_mut();
            assert_eq!(activate(d, &IID_IAUDIO_CLIENT, &mut c), S_OK);
            let fmt = mix_format_for(2);
            let init: unsafe extern "win64" fn(
                *mut c_void,
                u32,
                u32,
                i64,
                i64,
                *const u8,
                *const Guid,
            ) -> HRESULT = slot(c, 3);
            assert_eq!(init(c, 0, 0, 200_000, 0, fmt.as_ptr(), null()), S_OK);
            let service: unsafe extern "win64" fn(*mut c_void, *const Guid, Out) -> HRESULT =
                slot(c, 14);
            let mut v = null_mut();
            assert_eq!(service(c, &IID_ISIMPLE_AUDIO_VOLUME, &mut v), S_OK);
            let set: unsafe extern "win64" fn(*mut c_void, f32, *const Guid) -> HRESULT =
                slot(v, 3);
            let get: unsafe extern "win64" fn(*mut c_void, *mut f32) -> HRESULT = slot(v, 4);
            let mute: unsafe extern "win64" fn(*mut c_void, i32, *const Guid) -> HRESULT =
                slot(v, 5);
            let get_mute: unsafe extern "win64" fn(*mut c_void, *mut i32) -> HRESULT = slot(v, 6);
            let mut x = 0.0f32;
            assert_eq!(set(v, 1.5, null()), E_INVALIDARG);
            assert_eq!(set(v, 0.25, null()), S_OK);
            assert_eq!(get(v, &mut x), S_OK);
            assert_eq!(x, 0.25);
            let mut m = 9;
            assert_eq!(mute(v, 1, null()), S_OK);
            assert_eq!(get_mute(v, &mut m), S_OK);
            assert_eq!(m, 1);
            assert_eq!(client(c.cast()).gains()[0], 0.0);
            assert_eq!(mute(v, 0, null()), S_OK);
            assert_eq!(client(c.cast()).gains()[1], 0.25);
            let mut sv = null_mut();
            assert_eq!(service(c, &IID_IAUDIO_STREAM_VOLUME, &mut sv), S_OK);
            let count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HRESULT = slot(sv, 3);
            let setc: unsafe extern "win64" fn(*mut c_void, u32, f32) -> HRESULT = slot(sv, 4);
            let mut n = 0;
            assert_eq!(count(sv, &mut n), S_OK);
            assert_eq!(n, 2);
            assert_eq!(setc(sv, 1, 0.5), S_OK);
            assert_eq!(setc(sv, 2, 0.5), E_INVALIDARG);
            assert_eq!(client(c.cast()).gains()[1], 0.125);
            let mut sc = null_mut();
            assert_eq!(service(c, &IID_IAUDIO_SESSION_CONTROL, &mut sc), S_OK);
            let state: unsafe extern "win64" fn(*mut c_void, *mut i32) -> HRESULT = slot(sc, 3);
            let mut st = 5;
            assert_eq!(state(sc, &mut st), S_OK);
            assert_eq!(st, 0);
            // friendly name through the property store
            let mut ps = null_mut();
            let open: unsafe extern "win64" fn(*mut c_void, u32, Out) -> HRESULT = slot(d, 4);
            assert_eq!(open(d, 0, &mut ps), S_OK);
            let getv: unsafe extern "win64" fn(*mut c_void, *const [u8; 20], *mut u8) -> HRESULT =
                slot(ps, 5);
            let mut pv = [0u8; 24];
            let key = key_bytes(PKEY_DEVICE, 14);
            assert_eq!(getv(ps, &key, pv.as_mut_ptr()), S_OK);
            assert_eq!(u16::from_le_bytes([pv[0], pv[1]]), VT_LPWSTR);
            let p = pv.as_ptr().add(8).cast::<*const u16>().read_unaligned();
            assert_eq!(*p, b'S' as u16);
            libc::free(p as *mut c_void);
            let key = key_bytes(PKEY_AUDIO_ENGINE, 0);
            assert_eq!(getv(ps, &key, pv.as_mut_ptr()), S_OK);
            assert_eq!(u16::from_le_bytes([pv[0], pv[1]]), VT_BLOB);
            assert_eq!(u32::from_le_bytes([pv[8], pv[9], pv[10], pv[11]]), 40);
            libc::free(pv.as_ptr().add(16).cast::<*mut c_void>().read_unaligned());
            for o in [ps, sc, sv, v, c, d, e] {
                rel(o);
            }
        }
    }

    #[test]
    fn enumerator_finds_the_device_by_id() {
        unsafe {
            let e = enumerator();
            let d = default_device(e);
            let mut id = null_mut::<u16>();
            let get_id: unsafe extern "win64" fn(*mut c_void, *mut *mut u16) -> HRESULT =
                slot(d, 5);
            assert_eq!(get_id(d, &mut id), S_OK);
            let by_id: unsafe extern "win64" fn(*mut c_void, *const u16, Out) -> HRESULT =
                slot(e, 5);
            let mut found = null_mut();
            assert_eq!(by_id(e, id, &mut found), S_OK);
            assert!(!found.is_null());
            rel(found);
            let other = [b'x' as u16, 0];
            assert_eq!(by_id(e, other.as_ptr(), &mut found), 0x8007_0490_u32 as i32);
            assert_eq!(by_id(e, null(), &mut found), E_POINTER);
            libc::free(id.cast());
            rel(d);
            rel(e);
        }
    }

    #[test]
    fn device_is_a_render_endpoint() {
        unsafe {
            let e = enumerator();
            let d = default_device(e);
            let qi: unsafe extern "win64" fn(*mut c_void, *const Guid, Out) -> HRESULT = slot(d, 0);
            let mut ep = null_mut();
            assert_eq!(qi(d, &IID_IMMENDPOINT, &mut ep), S_OK);
            let flow: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HRESULT = slot(ep, 3);
            let mut f = 9u32;
            assert_eq!(flow(ep, &mut f), S_OK);
            assert_eq!(f, 0);
            assert_eq!(flow(ep, null_mut()), E_POINTER);
            rel(ep);
            rel(d);
            rel(e);
        }
    }

    #[test]
    fn unknown_iid_and_null_outs() {
        unsafe {
            let e = enumerator();
            let d = default_device(e);
            let other = Guid::new(9, 9, 9, [9; 8]);
            let mut out = 8 as *mut c_void;
            assert_eq!(activate(d, &other, &mut out), E_NOINTERFACE);
            assert!(out.is_null());
            assert_eq!(activate(d, &IID_IAUDIO_CLIENT, null_mut()), E_POINTER);
            let qi: unsafe extern "win64" fn(*mut c_void, *const Guid, Out) -> HRESULT = slot(d, 0);
            out = 8 as *mut c_void;
            assert_eq!(qi(d, &other, &mut out), E_NOINTERFACE);
            assert!(out.is_null());
            assert_eq!(qi(d, &IID_IMMDEVICE, null_mut()), E_POINTER);
            let def: unsafe extern "win64" fn(*mut c_void, u32, u32, Out) -> HRESULT = slot(e, 4);
            assert_eq!(def(e, 0, 0, null_mut()), E_POINTER);
            assert_eq!(
                create_enumerator(null_mut(), &other, &mut out),
                E_NOINTERFACE
            );
            assert!(out.is_null());
            let mut id = null_mut::<u16>();
            let get_id: unsafe extern "win64" fn(*mut c_void, *mut *mut u16) -> HRESULT =
                slot(d, 5);
            assert_eq!(get_id(d, null_mut()), E_POINTER);
            assert_eq!(get_id(d, &mut id), S_OK);
            assert_eq!(*id, b'{' as u16);
            libc::free(id.cast());
            let _ = null::<u8>();
            rel(d);
            rel(e);
        }
    }

    #[test]
    fn form_factor_is_speakers_and_spatial_formats() {
        unsafe {
            let e = enumerator();
            let d = default_device(e);
            let open: unsafe extern "win64" fn(*mut c_void, u32, Out) -> HRESULT = slot(d, 4);
            let mut ps = null_mut();
            assert_eq!(open(d, 0, &mut ps), S_OK);
            let get: unsafe extern "win64" fn(*mut c_void, *const [u8; 20], *mut u8) -> HRESULT =
                slot(ps, 5);
            let g = PKEY_FORM_FACTOR;
            let mut key = [0u8; 20];
            key[0..4].copy_from_slice(&g.data1.to_le_bytes());
            key[4..6].copy_from_slice(&g.data2.to_le_bytes());
            key[6..8].copy_from_slice(&g.data3.to_le_bytes());
            key[8..16].copy_from_slice(&g.data4);
            let mut pv = [0xFFu8; 24];
            assert_eq!(get(ps, &key, pv.as_mut_ptr()), S_OK);
            assert_eq!(u16::from_le_bytes([pv[0], pv[1]]), VT_UI4);
            assert_eq!(pv[8], 1);
            key[16] = 7;
            assert_eq!(get(ps, &key, pv.as_mut_ptr()), S_OK);
            assert_eq!(u16::from_le_bytes([pv[0], pv[1]]), 0);
            rel(ps);

            let mut sc = null_mut();
            assert_eq!(activate(d, &IID_ISPATIAL_AUDIO_CLIENT, &mut sc), S_OK);
            let en: unsafe extern "win64" fn(*mut c_void, Out) -> HRESULT = slot(sc, 6);
            let mut fe = null_mut();
            assert_eq!(en(sc, &mut fe), S_OK);
            let count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HRESULT = slot(fe, 3);
            let mut n = 0;
            assert_eq!(count(fe, &mut n), S_OK);
            assert!(n >= 1);
            let getf: unsafe extern "win64" fn(*mut c_void, u32, *mut *const u8) -> HRESULT =
                slot(fe, 4);
            let mut f = null();
            assert_eq!(getf(fe, 0, &mut f), S_OK);
            let sup: unsafe extern "win64" fn(*mut c_void, *const u8) -> HRESULT = slot(sc, 8);
            assert_eq!(sup(sc, f), S_OK);
            let mut bad = mix_format_bytes();
            bad[4] = 0;
            assert_eq!(sup(sc, bad.as_ptr()), AUDCLNT_E_UNSUPPORTED_FORMAT);
            rel(fe);
            rel(sc);
            rel(d);
            rel(e);
        }
    }

    #[test]
    fn stream_clock_signals_the_event() {
        unsafe {
            let e = enumerator();
            let d = default_device(e);
            let mut sc = null_mut();
            assert_eq!(activate(d, &IID_ISPATIAL_AUDIO_CLIENT, &mut sc), S_OK);
            let ev = crate::handles::create_event(None, false, false);
            let mut blob = [0u8; 48];
            blob[16..20].copy_from_slice(&4u32.to_le_bytes());
            blob[24..32].copy_from_slice(&ev.to_le_bytes());
            let mut pv = [0u8; 24];
            pv[0..2].copy_from_slice(&VT_BLOB.to_le_bytes());
            pv[8..12].copy_from_slice(&48u32.to_le_bytes());
            pv[16..24].copy_from_slice(&(blob.as_ptr() as usize).to_le_bytes());
            let act: unsafe extern "win64" fn(*mut c_void, *const u8, *const Guid, Out) -> HRESULT =
                slot(sc, 10);
            let mut st = null_mut();
            let other = Guid::new(9, 9, 9, [9; 8]);
            assert_eq!(act(sc, pv.as_ptr(), &other, &mut st), E_NOINTERFACE);
            assert!(st.is_null());
            assert_eq!(
                act(sc, pv.as_ptr(), &IID_ISPATIAL_RENDER_STREAM, &mut st),
                S_OK
            );
            let start: unsafe extern "win64" fn(*mut c_void) -> HRESULT = slot(st, 5);
            assert_eq!(crate::handles::wait(&[ev], false, 0), 0x102);
            assert_eq!(start(st), S_OK);
            assert_eq!(crate::handles::wait(&[ev], false, 500), 0);
            let begin: unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> HRESULT =
                slot(st, 8);
            let (mut n, mut frames) = (0, 0);
            assert_eq!(begin(st, &mut n, &mut frames), S_OK);
            assert_eq!((n, frames), (4, 480));
            let mk: unsafe extern "win64" fn(*mut c_void, u32, Out) -> HRESULT = slot(st, 10);
            let mut obj = null_mut();
            assert_eq!(mk(st, 0, &mut obj), S_OK);
            let getb: unsafe extern "win64" fn(*mut c_void, *mut *mut u8, *mut u32) -> HRESULT =
                slot(obj, 3);
            let (mut p, mut bytes) = (null_mut(), 0);
            assert_eq!(getb(obj, &mut p, &mut bytes), S_OK);
            assert_eq!(bytes, 480 * 4);
            rel(obj);
            rel(st);
            rel(sc);
            rel(d);
            rel(e);
        }
    }
}
