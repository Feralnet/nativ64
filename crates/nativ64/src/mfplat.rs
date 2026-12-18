//! `mfplat`: the Media Foundation core — starting the platform, the clock, and attribute stores.
//!
//! What a title must have before it can touch any Media Foundation object is here: `MFStartup`
//! (a reference count, `MF_VERSION` accepted as on the console) and `MFShutdown`; `MFGetSystemTime`
//! in 100 ns ticks on `CLOCK_MONOTONIC`, monotonic across the process; `MFCreateAttributes` and
//! `MFCreateMediaType`, which make real `IMFAttributes` stores with the published slot order —
//! UINT32/UINT64/double/GUID/STRING/BLOB items, generic `PROPVARIANT` get/set for those types,
//! item-by-index and copy. A media type is the same store plus `GetMajorType` and `IsEqual`
//! (`IsCompressedFormat` answers `E_NOTIMPL`: the deciding attribute is not modelled yet).
//!
//! Not here, deliberately: `MFCreateSourceResolver` and `MFCreateSourceReaderFromMediaSource` need
//! a byte-stream / media-source model (a resolver that opens URLs, a reader that pulls samples),
//! which does not exist yet. They stay trap imports rather than being stubbed to answer success:
//! a resolver that cannot resolve would be worse than one that is absent. `GetUnknown`/`SetUnknown`
//! answer `E_NOTIMPL` for the same reason (the store holds no COM references), and `GetRepresentation`
//! / `FreeRepresentation` need the media-type serialization (an external library on Windows).
//!
//! The slot numbers and the attribute GUIDs are ABI facts from the public `mfidl.h`/`mfapi.h`
//! headers; no code is shared.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::api_ms_win_core_com::CoTaskMemAlloc;
use crate::com::{ComObject, Guid, E_INVALIDARG, E_NOTIMPL, E_POINTER, S_FALSE, S_OK};
use crate::xgameruntime::{table, Table};
use std::ffi::c_void;
use std::sync::Mutex;

pub type HRESULT = i32;

/// The platform version a title passes to `MFStartup` (`MF_VERSION`).
pub const MF_VERSION: u32 = 0x0002_0070;
/// `MFSTARTUP_FULL`: initialize the whole platform. The other flags only trim it.
pub const MFSTARTUP_FULL: u32 = 0;

/// `MF_ATTRIBUTE_TYPE` (mfobjects.h): these are the `VT_*` values, not indices.
pub const MF_ATTRIBUTE_UINT32: u32 = 19; // VT_UI4
pub const MF_ATTRIBUTE_UINT64: u32 = 21; // VT_UI8
pub const MF_ATTRIBUTE_DOUBLE: u32 = 5; // VT_R8
pub const MF_ATTRIBUTE_GUID: u32 = 72; // VT_CLSID
pub const MF_ATTRIBUTE_STRING: u32 = 31; // VT_LPWSTR
pub const MF_ATTRIBUTE_BLOB: u32 = 0x1011; // VT_VECTOR | VT_UI1

pub const MF_E_ATTRIBUTENOTFOUND: i32 = 0xC00D_36E6u32 as i32;
pub const MF_E_INVALIDTYPE: i32 = 0xC00D_36BDu32 as i32;
pub const MF_E_BUFFERTOOSMALL: i32 = 0xC00D_36B1u32 as i32;
pub const MF_E_INVALIDMEDIATYPE: i32 = 0xC00D_36B4u32 as i32;
pub const MF_E_NO_MORE_TYPES: i32 = 0xC00D_36B9u32 as i32;
/// `STRSAFE_E_INSUFFICIENT_BUFFER`, what `GetString` returns when the caller's buffer cannot
/// hold the string and its terminator (verified against Wine's Windows conformance test).
const STRSAFE_E_INSUFFICIENT_BUFFER: i32 = 0x8007_007Au32 as i32;

/// `{2CD2D921-C447-44A7-A13C-4ADABFC247E3}`
pub const IID_IMFATTRIBUTES: Guid = Guid::new(
    0x2cd2_d921,
    0xc447,
    0x44a7,
    [0xa1, 0x3c, 0x4a, 0xda, 0xbf, 0xc2, 0x47, 0xe3],
);
/// `{44AE0FA8-EA31-4109-8D2E-4CAE4997C555}`
pub const IID_IMFMEDIATYPE: Guid = Guid::new(
    0x44ae_0fa8,
    0xea31,
    0x4109,
    [0x8d, 0x2e, 0x4c, 0xae, 0x49, 0x97, 0xc5, 0x55],
);
/// `MF_MT_MAJOR_TYPE`
pub const MF_MT_MAJOR_TYPE: Guid = Guid::new(
    0x48eb_a18e,
    0xf8c9,
    0x4687,
    [0xbf, 0x11, 0x0a, 0x74, 0xc9, 0xf9, 0x6a, 0x8f],
);
/// `MF_MT_SUBTYPE`
pub const MF_MT_SUBTYPE: Guid = Guid::new(
    0xf7e3_4c9a,
    0x42e8,
    0x4714,
    [0xb7, 0x4b, 0xcb, 0x29, 0xd7, 0x2c, 0x35, 0xe5],
);
/// `MF_MT_USER_DATA`
pub const MF_MT_USER_DATA: Guid = Guid::new(
    0xb6bc_765f,
    0x4c3b,
    0x40a4,
    [0xbd, 0x51, 0x25, 0x35, 0xb6, 0x6f, 0xe0, 0x9d],
);
/// `MF_MT_FRAME_RATE_RANGE_MIN`
const MF_MT_FRAME_RATE_RANGE_MIN: Guid = Guid::new(
    0xd2e7_558c,
    0xdc1f,
    0x403f,
    [0x9a, 0x72, 0xd2, 0x8b, 0xb1, 0xeb, 0x3b, 0x5e],
);
/// `MF_MT_FRAME_RATE_RANGE_MAX`
const MF_MT_FRAME_RATE_RANGE_MAX: Guid = Guid::new(
    0xe337_1d41,
    0xb4cf,
    0x4a05,
    [0xbd, 0x4e, 0x20, 0xb8, 0x8b, 0xb2, 0xc4, 0xd6],
);
/// `MFMediaType_Video`
pub const MFMEDIATYPE_VIDEO: Guid = Guid::new(
    0x7364_6976,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);
/// `MFMediaType_Audio`
pub const MFMEDIATYPE_AUDIO: Guid = Guid::new(
    0x7364_7561,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

static ATTRIBUTES_IIDS: [Guid; 2] = [IID_IMFATTRIBUTES, IID_IMFMEDIATYPE];
static MEDIATYPE_IIDS: [Guid; 2] = [IID_IMFMEDIATYPE, IID_IMFATTRIBUTES];

/// One attribute's value. Unknown COM references are not stored ([`get_unknown`] answers
/// `E_NOTIMPL`), so every value is plain data.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U32(u32),
    U64(u64),
    Double(f64),
    Guid(Guid),
    String(Vec<u16>),
    Blob(Vec<u8>),
}

impl Value {
    fn type_id(&self) -> u32 {
        match self {
            Value::U32(_) => MF_ATTRIBUTE_UINT32,
            Value::U64(_) => MF_ATTRIBUTE_UINT64,
            Value::Double(_) => MF_ATTRIBUTE_DOUBLE,
            Value::Guid(_) => MF_ATTRIBUTE_GUID,
            Value::String(_) => MF_ATTRIBUTE_STRING,
            Value::Blob(_) => MF_ATTRIBUTE_BLOB,
        }
    }
}

/// The store: items in insertion order (`GetItemByIndex` walks it, `CopyAllItems` copies it).
type Store = Mutex<Vec<(Guid, Value)>>;

const SLOTS: usize = 37;
type Obj = ComObject<Table<SLOTS>, Store>;

unsafe fn with<T>(this: *mut Obj, f: impl FnOnce(&mut Vec<(Guid, Value)>) -> T) -> T {
    f(&mut (*this).data.lock().unwrap_or_else(|e| e.into_inner()))
}

fn find(items: &[(Guid, Value)], key: &Guid) -> Option<Value> {
    items
        .iter()
        .find(|(k, _)| *k == *key)
        .map(|(_, v)| v.clone())
}

/// [`find`] with the key the title passes: a raw pointer, NULL meaning "no key".
unsafe fn find_ptr(items: &[(Guid, Value)], key: *const Guid) -> Option<Value> {
    if key.is_null() {
        None
    } else {
        find(items, &*key)
    }
}

/// Sets `key`: an existing item keeps its position, a new one is appended.
fn put(items: &mut Vec<(Guid, Value)>, key: Guid, value: Value) {
    match items.iter_mut().find(|(k, _)| *k == key) {
        Some(item) => item.1 = value,
        None => items.push((key, value)),
    }
}

fn out_pointer<T>(out: *mut T) -> bool {
    !out.is_null()
}

// ---------------------------------------------------------------------------------------------
// PROPVARIANT: the generic GetItem/SetItem/CompareItem/GetItemByIndex form. Only the variants
// the store itself holds are accepted.

const PROPVARIANT_SIZE: usize = 24;
const VT_UI4: u16 = 19;
const VT_UI8: u16 = 21;
const VT_R8: u16 = 5;
const VT_CLSID: u16 = 72;
const VT_LPWSTR: u16 = 31;
const VT_VECTOR_UI1: u16 = 0x1000 | 17;

unsafe fn propvariant_read(v: *const u8) -> Option<Value> {
    if v.is_null() {
        return None;
    }
    let vt = u16::from_le_bytes([*v, *v.add(1)]);
    let data = v.add(8);
    match vt {
        VT_UI4 => Some(Value::U32(u32::from_le_bytes([
            *data,
            *data.add(1),
            *data.add(2),
            *data.add(3),
        ]))),
        VT_UI8 => {
            let bytes = std::ptr::read_unaligned(data as *const [u8; 8]);
            Some(Value::U64(u64::from_le_bytes(bytes)))
        }
        VT_R8 => {
            let bytes = std::ptr::read_unaligned(data as *const [u8; 8]);
            Some(Value::Double(f64::from_le_bytes(bytes)))
        }
        VT_CLSID => {
            let p = std::ptr::read_unaligned(data as *const *const Guid);
            if p.is_null() {
                None
            } else {
                Some(Value::Guid(*p))
            }
        }
        VT_LPWSTR => {
            let p = std::ptr::read_unaligned(data as *const *const u16);
            if p.is_null() {
                Some(Value::String(Vec::new()))
            } else {
                Some(Value::String(wide_len(p)))
            }
        }
        VT_VECTOR_UI1 => {
            let count = std::ptr::read_unaligned(data as *const u32);
            let p = std::ptr::read_unaligned(data.add(8) as *const *const u8);
            if p.is_null() || count == 0 {
                Some(Value::Blob(Vec::new()))
            } else if count as usize > isize::MAX as usize {
                None
            } else {
                Some(Value::Blob(
                    std::slice::from_raw_parts(p, count as usize).to_vec(),
                ))
            }
        }
        _ => None,
    }
}

/// A copy of the wide string at `s` (without its terminator).
unsafe fn wide_len(s: *const u16) -> Vec<u16> {
    let mut n = 0usize;
    while *s.add(n) != 0 {
        n += 1;
    }
    std::slice::from_raw_parts(s, n).to_vec()
}

/// Writes `value` as a `PROPVARIANT` into `out` (24 bytes, zeroed first). Copies of strings,
/// GUIDs and blobs are `CoTaskMemAlloc` blocks, as the interface documents: the caller frees them
/// with `CoTaskMemFree`.
unsafe fn propvariant_write(out: *mut u8, value: &Value) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    std::ptr::write_bytes(out, 0, PROPVARIANT_SIZE);
    let data = out.add(8);
    match value {
        Value::U32(v) => {
            out.write(VT_UI4 as u8);
            out.add(1).write((VT_UI4 >> 8) as u8);
            data.copy_from_nonoverlapping(v.to_le_bytes().as_ptr(), 4);
        }
        Value::U64(v) => {
            out.write(VT_UI8 as u8);
            out.add(1).write((VT_UI8 >> 8) as u8);
            data.copy_from_nonoverlapping(v.to_le_bytes().as_ptr(), 8);
        }
        Value::Double(v) => {
            out.write(VT_R8 as u8);
            out.add(1).write((VT_R8 >> 8) as u8);
            data.copy_from_nonoverlapping(v.to_le_bytes().as_ptr(), 8);
        }
        Value::Guid(g) => {
            let p = CoTaskMemAlloc(size_of::<Guid>());
            if p.is_null() {
                return E_NOTIMPL;
            }
            out.write(VT_CLSID as u8);
            out.add(1).write((VT_CLSID >> 8) as u8);
            std::ptr::write_unaligned(p as *mut Guid, *g);
            data.copy_from_nonoverlapping((p as usize).to_le_bytes().as_ptr(), 8);
        }
        Value::String(s) => {
            let p = CoTaskMemAlloc((s.len() + 1) * 2);
            if p.is_null() {
                return E_NOTIMPL;
            }
            out.write(VT_LPWSTR as u8);
            out.add(1).write((VT_LPWSTR >> 8) as u8);
            let w = p as *mut u16;
            for (i, c) in s.iter().enumerate() {
                w.add(i).write(*c);
            }
            w.add(s.len()).write(0);
            data.copy_from_nonoverlapping((p as usize).to_le_bytes().as_ptr(), 8);
        }
        Value::Blob(b) => {
            let p = if b.is_empty() {
                std::ptr::null_mut()
            } else {
                CoTaskMemAlloc(b.len())
            };
            if p.is_null() && !b.is_empty() {
                return E_NOTIMPL;
            }
            out.write(VT_VECTOR_UI1 as u8);
            out.add(1).write((VT_VECTOR_UI1 >> 8) as u8);
            data.copy_from_nonoverlapping((b.len() as u32).to_le_bytes().as_ptr(), 4);
            if !b.is_empty() {
                p.copy_from_nonoverlapping(b.as_ptr(), b.len());
            }
            data.add(8)
                .copy_from_nonoverlapping((p as usize).to_le_bytes().as_ptr(), 8);
        }
    }
    S_OK
}

// ---------------------------------------------------------------------------------------------
// IMFAttributes, slots 3-31. IMFMediaType's extra methods follow at 32-36, so one vtable holds
// both interfaces in their published order (a media type's attribute slots are its base's).

unsafe extern "win64" fn get_item(this: *mut Obj, key: *const Guid, out: *mut u8) -> HRESULT {
    if key.is_null() || out.is_null() {
        return E_POINTER;
    }
    match with(this, |items| find_ptr(items, key)) {
        Some(v) => propvariant_write(out, &v),
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_item_type(this: *mut Obj, key: *const Guid, out: *mut u32) -> HRESULT {
    if key.is_null() || !out_pointer(out) {
        return E_POINTER;
    }
    match with(this, |items| find_ptr(items, key)) {
        Some(v) => {
            out.write(v.type_id());
            S_OK
        }
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn compare_item(
    this: *mut Obj,
    key: *const Guid,
    value: *const u8,
    out: *mut i32,
) -> HRESULT {
    if key.is_null() || value.is_null() || !out_pointer(out) {
        return E_POINTER;
    }
    let theirs = propvariant_read(value);
    let ours = with(this, |items| find_ptr(items, key));
    match (ours, theirs) {
        (Some(a), Some(b)) => {
            // `pbResult` is TRUE when the item matches.
            out.write(i32::from(a == b));
            S_OK
        }
        (Some(_), None) => MF_E_INVALIDTYPE,
        _ => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn compare(
    this: *mut Obj,
    theirs: *mut Obj,
    match_type: u32,
    out: *mut i32,
) -> HRESULT {
    if theirs.is_null() || !out_pointer(out) {
        return E_POINTER;
    }
    let a = with(this, |items| items.clone());
    let b = with(theirs, |items| items.clone());
    let all_in = |from: &[(Guid, Value)], to: &[(Guid, Value)]| {
        from.iter().all(|(k, v)| find(to, k) == Some(v.clone()))
    };
    let equal = match match_type {
        // 0 MF_ATTRIBUTES_MATCH_OUR_ITEMS: every item of this object matches theirs.
        0 => all_in(&a, &b),
        // 1 MF_ATTRIBUTES_MATCH_THEIR_ITEMS: every item of theirs matches this object.
        1 => all_in(&b, &a),
        // 2 MF_ATTRIBUTES_MATCH_ALL_ITEMS: the same item set and values.
        2 => a.len() == b.len() && all_in(&a, &b),
        // 3 MF_ATTRIBUTES_MATCH_INTERSECTION: every key in both has the same value.
        3 => a
            .iter()
            .filter(|(k, _)| find(&b, k).is_some())
            .all(|(k, v)| find(&b, k) == Some(v.clone())),
        // 4 MF_ATTRIBUTES_MATCH_SMALLER: every item of the smaller store is in the larger.
        4 => {
            let (small, large) = if a.len() <= b.len() {
                (&a, &b)
            } else {
                (&b, &a)
            };
            all_in(small, large)
        }
        _ => return E_INVALIDARG,
    };
    // `pbResult` is TRUE when the stores match under `MatchType`.
    out.write(i32::from(equal));
    S_OK
}

unsafe extern "win64" fn get_u32(this: *mut Obj, key: *const Guid, out: *mut u32) -> HRESULT {
    if key.is_null() || !out_pointer(out) {
        return E_POINTER;
    }
    match with(this, |items| find_ptr(items, key)) {
        Some(Value::U32(v)) => {
            out.write(v);
            S_OK
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_u64(this: *mut Obj, key: *const Guid, out: *mut u64) -> HRESULT {
    if key.is_null() || !out_pointer(out) {
        return E_POINTER;
    }
    match with(this, |items| find_ptr(items, key)) {
        Some(Value::U64(v)) => {
            out.write(v);
            S_OK
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_double(this: *mut Obj, key: *const Guid, out: *mut f64) -> HRESULT {
    if key.is_null() || !out_pointer(out) {
        return E_POINTER;
    }
    match with(this, |items| find_ptr(items, key)) {
        Some(Value::Double(v)) => {
            out.write(v);
            S_OK
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_guid(this: *mut Obj, key: *const Guid, out: *mut Guid) -> HRESULT {
    if key.is_null() || !out_pointer(out) {
        return E_POINTER;
    }
    match with(this, |items| find_ptr(items, key)) {
        Some(Value::Guid(v)) => {
            out.write(v);
            S_OK
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_string_length(
    this: *mut Obj,
    key: *const Guid,
    out: *mut u32,
) -> HRESULT {
    if key.is_null() || !out_pointer(out) {
        return E_POINTER;
    }
    match with(this, |items| find_ptr(items, key)) {
        Some(Value::String(s)) => {
            out.write(s.len() as u32);
            S_OK
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_string(
    this: *mut Obj,
    key: *const Guid,
    buf: *mut u16,
    cch: u32,
    out: *mut u32,
) -> HRESULT {
    if key.is_null() || buf.is_null() {
        return E_POINTER;
    }
    match with(this, |items| find_ptr(items, key)) {
        Some(Value::String(s)) => {
            // `pcchLength` is optional and receives the full string length, excluding the
            // terminator, whether or not the buffer fits. A buffer that cannot hold the
            // string plus its terminator fails with STRSAFE_E_INSUFFICIENT_BUFFER and is
            // left untouched (Windows behavior, matching Wine's conformance test).
            if out_pointer(out) {
                out.write(s.len() as u32);
            }
            if s.len() >= cch as usize {
                return STRSAFE_E_INSUFFICIENT_BUFFER;
            }
            for (i, c) in s.iter().enumerate() {
                buf.add(i).write(*c);
            }
            buf.add(s.len()).write(0);
            S_OK
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_allocated_string(
    this: *mut Obj,
    key: *const Guid,
    out: *mut *mut u16,
    len: *mut u32,
) -> HRESULT {
    if key.is_null() || !out_pointer(out) {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    match with(this, |items| find_ptr(items, key)) {
        Some(Value::String(s)) => {
            let p = CoTaskMemAlloc((s.len() + 1) * 2) as *mut u16;
            if p.is_null() {
                return E_NOTIMPL;
            }
            for (i, c) in s.iter().enumerate() {
                p.add(i).write(*c);
            }
            p.add(s.len()).write(0);
            *out = p;
            if out_pointer(len) {
                len.write(s.len() as u32);
            }
            S_OK
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_blob_size(this: *mut Obj, key: *const Guid, out: *mut u32) -> HRESULT {
    if key.is_null() || !out_pointer(out) {
        return E_POINTER;
    }
    match with(this, |items| find_ptr(items, key)) {
        Some(Value::Blob(b)) => {
            out.write(b.len() as u32);
            S_OK
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_blob(
    this: *mut Obj,
    key: *const Guid,
    buf: *mut u8,
    cb: u32,
    out: *mut u32,
) -> HRESULT {
    if key.is_null() || buf.is_null() {
        return E_POINTER;
    }
    match with(this, |items| find_ptr(items, key)) {
        Some(Value::Blob(b)) => {
            let n = b.len().min(cb as usize);
            buf.copy_from_nonoverlapping(b.as_ptr(), n);
            if out_pointer(out) {
                out.write(n as u32);
            }
            if n < b.len() {
                MF_E_BUFFERTOOSMALL
            } else {
                S_OK
            }
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_allocated_blob(
    this: *mut Obj,
    key: *const Guid,
    out: *mut *mut u8,
    size: *mut u32,
) -> HRESULT {
    if key.is_null() || !out_pointer(out) {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    match with(this, |items| find_ptr(items, key)) {
        Some(Value::Blob(b)) => {
            let p = CoTaskMemAlloc(b.len().max(1));
            if p.is_null() {
                return E_NOTIMPL;
            }
            p.copy_from_nonoverlapping(b.as_ptr(), b.len());
            *out = p;
            if out_pointer(size) {
                size.write(b.len() as u32);
            }
            S_OK
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_unknown(
    _this: *mut Obj,
    key: *const Guid,
    _iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    if key.is_null() || !out_pointer(out) {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    MF_E_INVALIDTYPE
}

unsafe extern "win64" fn set_item(this: *mut Obj, key: *const Guid, value: *const u8) -> HRESULT {
    if key.is_null() || value.is_null() {
        return E_POINTER;
    }
    match propvariant_read(value) {
        Some(v) => {
            let key = *key;
            with(this, |items| put(items, key, v));
            S_OK
        }
        None => E_INVALIDARG,
    }
}

unsafe extern "win64" fn delete_item(this: *mut Obj, key: *const Guid) -> HRESULT {
    if key.is_null() {
        return E_POINTER;
    }
    let key = *key;
    with(this, |items| {
        let before = items.len();
        items.retain(|(k, _)| *k != key);
        if items.len() == before {
            MF_E_ATTRIBUTENOTFOUND
        } else {
            S_OK
        }
    })
}

macro_rules! set_scalar {
    ($name:ident, $ty:ty, $variant:ident) => {
        unsafe extern "win64" fn $name(this: *mut Obj, key: *const Guid, value: $ty) -> HRESULT {
            if key.is_null() {
                return E_POINTER;
            }
            let key = *key;
            with(this, |items| put(items, key, Value::$variant(value)));
            S_OK
        }
    };
}

set_scalar!(set_u32, u32, U32);
set_scalar!(set_u64, u64, U64);
set_scalar!(set_double, f64, Double);

unsafe extern "win64" fn set_guid(this: *mut Obj, key: *const Guid, value: *const Guid) -> HRESULT {
    if key.is_null() || value.is_null() {
        return E_POINTER;
    }
    let key = *key;
    with(this, |items| put(items, key, Value::Guid(*value)));
    S_OK
}

unsafe extern "win64" fn set_string(
    this: *mut Obj,
    key: *const Guid,
    value: *const u16,
) -> HRESULT {
    if key.is_null() || value.is_null() {
        return E_POINTER;
    }
    let key = *key;
    with(this, |items| {
        put(items, key, Value::String(wide_len(value)))
    });
    S_OK
}

unsafe extern "win64" fn set_blob(
    this: *mut Obj,
    key: *const Guid,
    buf: *const u8,
    size: u32,
) -> HRESULT {
    if key.is_null() || (buf.is_null() && size != 0) {
        return E_POINTER;
    }
    let bytes = if size == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(buf, size as usize).to_vec()
    };
    let key = *key;
    with(this, |items| put(items, key, Value::Blob(bytes)));
    S_OK
}

unsafe extern "win64" fn set_unknown(
    _this: *mut Obj,
    key: *const Guid,
    _value: *mut c_void,
) -> HRESULT {
    if key.is_null() {
        return E_POINTER;
    }
    E_NOTIMPL
}

unsafe extern "win64" fn lock_store(_this: *mut Obj) -> HRESULT {
    // The store is a mutex: there is nothing for the title to lock out.
    S_OK
}

unsafe extern "win64" fn unlock_store(_this: *mut Obj) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn get_count(this: *mut Obj, out: *mut u32) -> HRESULT {
    if !out_pointer(out) {
        return E_POINTER;
    }
    out.write(with(this, |items| items.len() as u32));
    S_OK
}

unsafe extern "win64" fn get_item_by_index(
    this: *mut Obj,
    index: u32,
    key: *mut Guid,
    out: *mut u8,
) -> HRESULT {
    if !out_pointer(key) || out.is_null() {
        return E_POINTER;
    }
    let item = with(this, |items| items.get(index as usize).cloned());
    match item {
        Some((k, v)) => {
            key.write(k);
            propvariant_write(out, &v)
        }
        None => MF_E_NO_MORE_TYPES,
    }
}

unsafe extern "win64" fn copy_all_items(this: *mut Obj, dest: *mut Obj) -> HRESULT {
    if dest.is_null() {
        return E_POINTER;
    }
    let items = with(this, |items| items.clone());
    with(dest, |d| {
        for (k, v) in items {
            put(d, k, v);
        }
    });
    S_OK
}

// ---------------------------------------------------------------------------------------------
// IMFMediaType, slots 32-36.

unsafe extern "win64" fn get_major_type(this: *mut Obj, out: *mut Guid) -> HRESULT {
    if !out_pointer(out) {
        return E_POINTER;
    }
    match with(this, |items| find(items, &MF_MT_MAJOR_TYPE)) {
        Some(Value::Guid(g)) => {
            out.write(g);
            S_OK
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn is_compressed_format(_this: *mut Obj, out: *mut i32) -> HRESULT {
    if !out_pointer(out) {
        return E_POINTER;
    }
    // Deciding this needs `MF_MT_ALL_SAMPLES_INDEPENDENT`, which this store does not model yet.
    // Answering "not compressed" would be a guess the caller could act on, so say so instead.
    out.write(0);
    E_NOTIMPL
}

unsafe extern "win64" fn is_equal(this: *mut Obj, other: *mut Obj, flags: *mut u32) -> HRESULT {
    if other.is_null() || !out_pointer(flags) {
        return E_POINTER;
    }
    let a = with(this, |items| items.clone());
    let b = with(other, |items| items.clone());
    // Both media types must have a major type (Windows returns E_INVALIDARG otherwise).
    let (Some(Value::Guid(major_a)), Some(Value::Guid(major_b))) =
        (find(&a, &MF_MT_MAJOR_TYPE), find(&b, &MF_MT_MAJOR_TYPE))
    else {
        return E_INVALIDARG;
    };
    let major = major_a == major_b;
    // MF_MEDIATYPE_EQUAL_MAJOR_TYPES 0x1, FORMAT_TYPES 0x2, FORMAT_DATA 0x4,
    // FORMAT_USER_DATA 0x8.
    let format_types = match (find(&a, &MF_MT_SUBTYPE), find(&b, &MF_MT_SUBTYPE)) {
        (None, None) => true,
        (Some(x), Some(y)) => x == y,
        _ => false,
    };
    // FORMAT_DATA: every attribute of the store with fewer items is present with the same
    // value in the other, excluding the user data and frame-rate-range attributes.
    let excluded = [
        MF_MT_USER_DATA,
        MF_MT_FRAME_RATE_RANGE_MIN,
        MF_MT_FRAME_RATE_RANGE_MAX,
    ];
    let data_only = |items: &[(Guid, Value)]| -> Vec<(Guid, Value)> {
        items
            .iter()
            .filter(|(k, _)| !excluded.contains(k))
            .cloned()
            .collect()
    };
    let (da, db) = (data_only(&a), data_only(&b));
    let (small, large) = if da.len() <= db.len() {
        (&da, &db)
    } else {
        (&db, &da)
    };
    let format_data = small.iter().all(|(k, v)| find(large, k) == Some(v.clone()));
    let user_data = match (find(&a, &MF_MT_USER_DATA), find(&b, &MF_MT_USER_DATA)) {
        (None, None) => true,
        (Some(x), Some(y)) => x == y,
        _ => false,
    };
    let mut result = 0u32;
    if major {
        result |= 0x1;
    }
    if format_types {
        result |= 0x2;
    }
    if format_data {
        result |= 0x4;
    }
    if user_data {
        result |= 0x8;
    }
    flags.write(result);
    if result == 0xF {
        S_OK
    } else {
        S_FALSE
    }
}

unsafe extern "win64" fn get_representation(
    _this: *mut Obj,
    _guid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out_pointer(out) {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    E_NOTIMPL
}

unsafe extern "win64" fn free_representation(
    _this: *mut Obj,
    _guid: *const Guid,
    _p: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}

// ---------------------------------------------------------------------------------------------
// The platform.

static VTBL: Table<SLOTS> = table!(
    SLOTS,
    Store;
    get_item,
    get_item_type,
    compare_item,
    compare,
    get_u32,
    get_u64,
    get_double,
    get_guid,
    get_string_length,
    get_string,
    get_allocated_string,
    get_blob_size,
    get_blob,
    get_allocated_blob,
    get_unknown,
    set_item,
    delete_item,
    set_u32,
    set_u64,
    set_double,
    set_guid,
    set_string,
    set_blob,
    set_unknown,
    lock_store,
    unlock_store,
    get_count,
    get_item_by_index,
    copy_all_items,
    get_major_type,
    is_compressed_format,
    is_equal,
    get_representation,
    free_representation
);

/// Active `MFStartup` calls not yet balanced by `MFShutdown` (diagnostics and tests).
static STARTS: Mutex<u32> = Mutex::new(0);

pub fn started() -> u32 {
    *STARTS.lock().unwrap_or_else(|e| e.into_inner())
}

win32! {
    module "mfplat";
    // Starts the platform for `version`. Any version is accepted: the console rejects a
    // mismatched one, but the caller is the title, and the objects here have one behavior.
    Native fn MFStartup(_version: u32, _flags: u32) -> HRESULT {
        *STARTS.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        S_OK
    }
    Native fn MFShutdown() -> HRESULT {
        let mut g = STARTS.lock().unwrap_or_else(|e| e.into_inner());
        if *g == 0 {
            return S_FALSE;
        }
        *g -= 1;
        S_OK
    }
    // 100 ns ticks on `CLOCK_MONOTONIC`, the counter Media Foundation time stamps are in.
    Native fn MFGetSystemTime() -> u64 {
        let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        if libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) != 0 {
            return 0;
        }
        (t.tv_sec as u64) * 10_000_000 + (t.tv_nsec as u64) / 100
    }
    // A store with `_initial` slots reserved (the count is a hint; the store grows anyway).
    Native fn MFCreateAttributes(out: *mut *mut Obj, _initial: u32) -> HRESULT {
        if out.is_null() {
            return E_POINTER;
        }
        *out = Obj::create(&VTBL, &ATTRIBUTES_IIDS, Mutex::new(Vec::new()));
        S_OK
    }
    // The same store, answering `IMFMediaType` (and its base `IMFAttributes`).
    Native fn MFCreateMediaType(out: *mut *mut Obj) -> HRESULT {
        if out.is_null() {
            return E_POINTER;
        }
        *out = Obj::create(&VTBL, &MEDIATYPE_IIDS, Mutex::new(Vec::new()));
        S_OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::com::E_NOINTERFACE;

    /// The vtable's first three slots, for the tests to reach `QueryInterface`/`Release` the
    /// same way a title does.
    #[repr(C)]
    struct VtblMarker {
        query_interface: unsafe extern "win64" fn(*mut Obj, *const Guid, *mut *mut Obj) -> HRESULT,
        add_ref: unsafe extern "win64" fn(*mut Obj) -> u32,
        release: unsafe extern "win64" fn(*mut Obj) -> u32,
    }

    fn attributes() -> *mut Obj {
        unsafe {
            let mut o = std::ptr::null_mut();
            assert_eq!(MFCreateAttributes(&mut o, 0), S_OK);
            o
        }
    }

    fn media_type() -> *mut Obj {
        unsafe {
            let mut o = std::ptr::null_mut();
            assert_eq!(MFCreateMediaType(&mut o), S_OK);
            o
        }
    }

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    unsafe fn release(o: *mut Obj) {
        let v = *(o as *const *const VtblMarker);
        ((*v).release)(o);
    }

    // Literal values from /usr/include/wine/windows/{mfobjects,mfapi,mferror}.h: tests use
    // these, not the crate's own constants, so a wrong constant cannot pass by itself.
    const LITERAL_IID_IMFATTRIBUTES: Guid = Guid::new(
        0x2cd2_d921,
        0xc447,
        0x44a7,
        [0xa1, 0x3c, 0x4a, 0xda, 0xbf, 0xc2, 0x47, 0xe3],
    );
    const LITERAL_IID_IMFMEDIATYPE: Guid = Guid::new(
        0x44ae_0fa8,
        0xea31,
        0x4109,
        [0x8d, 0x2e, 0x4c, 0xae, 0x49, 0x97, 0xc5, 0x55],
    );
    const LITERAL_MT_MAJOR_TYPE: Guid = Guid::new(
        0x48eb_a18e,
        0xf8c9,
        0x4687,
        [0xbf, 0x11, 0x0a, 0x74, 0xc9, 0xf9, 0x6a, 0x8f],
    );
    const LITERAL_MT_SUBTYPE: Guid = Guid::new(
        0xf7e3_4c9a,
        0x42e8,
        0x4714,
        [0xb7, 0x4b, 0xcb, 0x29, 0xd7, 0x2c, 0x35, 0xe5],
    );
    const LITERAL_MT_USER_DATA: Guid = Guid::new(
        0xb6bc_765f,
        0x4c3b,
        0x40a4,
        [0xbd, 0x51, 0x25, 0x35, 0xb6, 0x6f, 0xe0, 0x9d],
    );
    const LITERAL_MEDIATYPE_VIDEO: Guid = Guid::new(
        0x7364_6976,
        0x0000,
        0x0010,
        [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
    );
    const LITERAL_MEDIATYPE_AUDIO: Guid = Guid::new(
        0x7364_7561,
        0x0000,
        0x0010,
        [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
    );

    fn prop_u32(v: u32) -> [u8; PROPVARIANT_SIZE] {
        let mut p = [0u8; PROPVARIANT_SIZE];
        p[0] = 19; // VT_UI4
        p[8..12].copy_from_slice(&v.to_le_bytes());
        p
    }

    #[test]
    fn the_abi_constants_are_the_header_values() {
        assert_eq!(IID_IMFATTRIBUTES, LITERAL_IID_IMFATTRIBUTES);
        assert_eq!(IID_IMFMEDIATYPE, LITERAL_IID_IMFMEDIATYPE);
        assert_eq!(MF_MT_MAJOR_TYPE, LITERAL_MT_MAJOR_TYPE);
        assert_eq!(MF_MT_SUBTYPE, LITERAL_MT_SUBTYPE);
        assert_eq!(MF_MT_USER_DATA, LITERAL_MT_USER_DATA);
        assert_eq!(MFMEDIATYPE_VIDEO, LITERAL_MEDIATYPE_VIDEO);
        assert_eq!(MFMEDIATYPE_AUDIO, LITERAL_MEDIATYPE_AUDIO);
        // MF_ATTRIBUTE_TYPE values are the VT_* numbers (mfobjects.h:242-248).
        assert_eq!(MF_ATTRIBUTE_UINT32, 19); // VT_UI4
        assert_eq!(MF_ATTRIBUTE_UINT64, 21); // VT_UI8
        assert_eq!(MF_ATTRIBUTE_DOUBLE, 5); // VT_R8
        assert_eq!(MF_ATTRIBUTE_GUID, 72); // VT_CLSID
        assert_eq!(MF_ATTRIBUTE_STRING, 31); // VT_LPWSTR
        assert_eq!(MF_ATTRIBUTE_BLOB, 0x1011); // VT_VECTOR | VT_UI1
                                               // mferror.h:28,36 and the surrounding codes.
        assert_eq!(MF_E_INVALIDTYPE, 0xC00D_36BDu32 as i32);
        assert_eq!(MF_E_INVALIDMEDIATYPE, 0xC00D_36B4u32 as i32);
        assert_eq!(MF_E_BUFFERTOOSMALL, 0xC00D_36B1u32 as i32);
        assert_eq!(MF_E_NO_MORE_TYPES, 0xC00D_36B9u32 as i32);
        assert_eq!(MF_E_ATTRIBUTENOTFOUND, 0xC00D_36E6u32 as i32);
    }

    #[test]
    fn registered_imports() {
        for n in [
            "MFStartup",
            "MFShutdown",
            "MFGetSystemTime",
            "MFCreateAttributes",
            "MFCreateMediaType",
        ] {
            assert!(crate::lookup("MFPlat.DLL", n).is_some(), "{n}");
        }
        assert!(crate::lookup("mfplat.dll", "MFStartup").is_some());
    }

    #[test]
    fn a_media_type_object_answers_the_media_type_iid() {
        unsafe {
            let mt = media_type();
            let v = *(mt as *const *const VtblMarker);
            let mut q = std::ptr::null_mut();
            assert_eq!(
                ((*v).query_interface)(mt, &LITERAL_IID_IMFMEDIATYPE, &mut q),
                S_OK
            );
            assert!(!q.is_null());
            release(q);
            assert_eq!(
                ((*v).query_interface)(mt, &LITERAL_IID_IMFATTRIBUTES, &mut q),
                S_OK
            );
            release(q);
            let wrong = Guid::new(
                0x44ae_0fa8,
                0xea31,
                0x4109,
                [0x8d, 0x2e, 0x4c, 0xae, 0x49, 0x97, 0xb8, 0xd8],
            );
            assert_eq!(((*v).query_interface)(mt, &wrong, &mut q), E_NOINTERFACE);
            release(mt);
        }
    }

    #[test]
    fn startup_is_a_reference_count() {
        assert_eq!(unsafe { MFShutdown() }, S_FALSE);
        assert_eq!(unsafe { MFStartup(MF_VERSION, MFSTARTUP_FULL) }, S_OK);
        assert_eq!(unsafe { MFStartup(MF_VERSION, MFSTARTUP_FULL) }, S_OK);
        assert_eq!(started(), 2);
        assert_eq!(unsafe { MFShutdown() }, S_OK);
        assert_eq!(started(), 1);
        assert_eq!(unsafe { MFShutdown() }, S_OK);
        assert_eq!(started(), 0);
        assert_eq!(unsafe { MFShutdown() }, S_FALSE);
    }

    #[test]
    fn system_time_advances_in_100ns_ticks() {
        let a = unsafe { MFGetSystemTime() };
        std::thread::sleep(std::time::Duration::from_millis(2));
        let b = unsafe { MFGetSystemTime() };
        assert!(b > a);
        // Two milliseconds is twenty thousand ticks.
        assert!(b - a >= 15_000);
    }

    #[test]
    fn an_attribute_store_round_trips_each_type() {
        unsafe {
            let o = attributes();
            let k = Guid::new(1, 2, 3, [4; 8]);
            assert_eq!(set_u32(o, &k, 7), S_OK);
            let mut v = 0u32;
            assert_eq!(get_u32(o, &k, &mut v), S_OK);
            assert_eq!(v, 7);
            assert_eq!(set_u32(o, &k, 9), S_OK);
            assert_eq!(get_u32(o, &k, &mut v), S_OK);
            assert_eq!(v, 9);

            // A type mismatch is refused, an absent key is not found.
            let mut d = 0.0f64;
            assert_eq!(get_double(o, &k, &mut d), MF_E_INVALIDTYPE);
            assert_eq!(
                get_u32(o, &Guid::new(9, 9, 9, [9; 8]), &mut v),
                MF_E_ATTRIBUTENOTFOUND
            );

            let mut ty = 0u32;
            assert_eq!(get_item_type(o, &k, &mut ty), S_OK);
            assert_eq!(ty, 19, "GetItemType reported a non-VT type id");
            let ku = Guid::new(1, 1, 1, [1; 8]);
            assert_eq!(set_u64(o, &ku, 4), S_OK);
            assert_eq!(get_item_type(o, &ku, &mut ty), S_OK);
            assert_eq!(ty, 21);
            let kd = Guid::new(2, 2, 2, [2; 8]);
            assert_eq!(set_double(o, &kd, 1.5), S_OK);
            assert_eq!(get_item_type(o, &kd, &mut ty), S_OK);
            assert_eq!(ty, 5);

            assert_eq!(
                set_guid(o, &LITERAL_MT_MAJOR_TYPE, &MFMEDIATYPE_VIDEO),
                S_OK
            );
            let mut g = Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(get_guid(o, &LITERAL_MT_MAJOR_TYPE, &mut g), S_OK);
            assert_eq!(get_item_type(o, &LITERAL_MT_MAJOR_TYPE, &mut ty), S_OK);
            assert_eq!(ty, 72);
            assert_eq!(g, LITERAL_MEDIATYPE_VIDEO);

            let s = w("hello");
            assert_eq!(set_string(o, &LITERAL_MT_MAJOR_TYPE, s.as_ptr()), S_OK);
            assert_eq!(get_item_type(o, &LITERAL_MT_MAJOR_TYPE, &mut ty), S_OK);
            assert_eq!(ty, 31);
            let mut len = 0u32;
            assert_eq!(get_string_length(o, &LITERAL_MT_MAJOR_TYPE, &mut len), S_OK);
            assert_eq!(len, 5);
            let mut buf = [0u16; 8];
            assert_eq!(
                get_string(o, &LITERAL_MT_MAJOR_TYPE, buf.as_mut_ptr(), 8, &mut len),
                S_OK
            );
            assert_eq!(&buf[..5], &s[..]);
            assert_eq!(buf[5], 0);
            assert_eq!(len, 5);
            // pcchLength is optional.
            let mut buf2 = [0u16; 8];
            assert_eq!(
                get_string(
                    o,
                    &LITERAL_MT_MAJOR_TYPE,
                    buf2.as_mut_ptr(),
                    8,
                    std::ptr::null_mut()
                ),
                S_OK
            );
            assert_eq!(&buf2[..5], &s[..]);
            // A 4-character buffer cannot hold "hello" + NUL: STRSAFE_E_INSUFFICIENT_BUFFER,
            // the full required length reported, the buffer left untouched (Wine conformance
            // test against Windows).
            let mut small = [0u16; 4];
            let mut short_len = 0u32;
            assert_eq!(
                get_string(
                    o,
                    &LITERAL_MT_MAJOR_TYPE,
                    small.as_mut_ptr(),
                    4,
                    &mut short_len
                ),
                STRSAFE_E_INSUFFICIENT_BUFFER
            );
            assert_eq!(short_len, 5);
            assert!(small.iter().all(|&c| c == 0));
            assert_eq!(
                get_string(
                    o,
                    &LITERAL_MT_MAJOR_TYPE,
                    small.as_mut_ptr(),
                    0,
                    &mut short_len
                ),
                STRSAFE_E_INSUFFICIENT_BUFFER
            );
            assert_eq!(short_len, 5);

            let blob = [1u8, 2, 3];
            let kb = Guid::new(5, 5, 5, [5; 8]);
            assert_eq!(set_blob(o, &kb, blob.as_ptr(), 3), S_OK);
            assert_eq!(get_item_type(o, &kb, &mut ty), S_OK);
            assert_eq!(ty, 0x1011);
            let mut n = 0u32;
            assert_eq!(get_blob_size(o, &kb, &mut n), S_OK);
            assert_eq!(n, 3);
            let mut got = [0u8; 3];
            assert_eq!(get_blob(o, &kb, got.as_mut_ptr(), 3, &mut n), S_OK);
            assert_eq!(got, [1, 2, 3]);

            let mut count = 0u32;
            assert_eq!(get_count(o, &mut count), S_OK);
            assert_eq!(count, 5);
            assert_eq!(delete_item(o, &kb), S_OK);
            assert_eq!(delete_item(o, &kb), MF_E_ATTRIBUTENOTFOUND);
            assert_eq!(get_count(o, &mut count), S_OK);
            assert_eq!(count, 4);

            let v = *(o as *const *const VtblMarker);
            assert_eq!(((*v).release)(o), 0);
        }
    }

    #[test]
    fn a_media_type_reports_its_major_type() {
        unsafe {
            let mt = media_type();
            let mut major = Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(get_major_type(mt, &mut major), MF_E_ATTRIBUTENOTFOUND);
            // A non-GUID value under the major-type key is an invalid type, not an invalid
            // media type (mfobjects.h documents MF_E_INVALIDTYPE for a wrong attribute type).
            assert_eq!(set_u32(mt, &LITERAL_MT_MAJOR_TYPE, 1), S_OK);
            assert_eq!(get_major_type(mt, &mut major), MF_E_INVALIDTYPE);
            assert_eq!(delete_item(mt, &LITERAL_MT_MAJOR_TYPE), S_OK);
            assert_eq!(
                set_guid(mt, &LITERAL_MT_MAJOR_TYPE, &LITERAL_MEDIATYPE_VIDEO),
                S_OK
            );
            assert_eq!(get_major_type(mt, &mut major), S_OK);
            assert_eq!(major, LITERAL_MEDIATYPE_VIDEO);
            let mut compressed = 0i32;
            assert_eq!(is_compressed_format(mt, &mut compressed), E_NOTIMPL);
            assert_eq!(compressed, 0);

            // Identical media types set every comparison flag and return S_OK.
            let other = media_type();
            assert_eq!(
                set_guid(other, &LITERAL_MT_MAJOR_TYPE, &LITERAL_MEDIATYPE_VIDEO),
                S_OK
            );
            assert_eq!(
                set_guid(other, &LITERAL_MT_SUBTYPE, &LITERAL_MEDIATYPE_AUDIO),
                S_OK
            );
            assert_eq!(
                set_guid(mt, &LITERAL_MT_SUBTYPE, &LITERAL_MEDIATYPE_AUDIO),
                S_OK
            );
            let mut flags = 0u32;
            assert_eq!(is_equal(mt, other, &mut flags), S_OK);
            assert_eq!(flags, 0xF);
            // A differing user-data attribute leaves FORMAT_DATA (and the others) set.
            assert_eq!(set_u32(other, &LITERAL_MT_USER_DATA, 5), S_OK);
            assert_eq!(is_equal(mt, other, &mut flags), S_FALSE);
            assert_eq!(flags, 0x7);
            assert_eq!(delete_item(other, &LITERAL_MT_USER_DATA), S_OK);
            // A differing subtype clears FORMAT_TYPES and FORMAT_DATA; user data (absent in
            // both) still counts as equal.
            assert_eq!(
                set_guid(other, &LITERAL_MT_SUBTYPE, &LITERAL_MEDIATYPE_VIDEO),
                S_OK
            );
            assert_eq!(is_equal(mt, other, &mut flags), S_FALSE);
            assert_eq!(flags, 0x9);
            // A differing major type clears MAJOR_TYPES, FORMAT_TYPES and FORMAT_DATA.
            assert_eq!(
                set_guid(other, &LITERAL_MT_MAJOR_TYPE, &LITERAL_MEDIATYPE_AUDIO),
                S_OK
            );
            assert_eq!(is_equal(mt, other, &mut flags), S_FALSE);
            assert_eq!(flags, 0x8);
            // Both must carry a major type.
            let bare_a = media_type();
            let bare_b = media_type();
            assert_eq!(is_equal(bare_a, bare_b, &mut flags), E_INVALIDARG);
            release(bare_a);
            release(bare_b);

            let mut rep = std::ptr::null_mut();
            assert_eq!(
                get_representation(mt, &LITERAL_MT_MAJOR_TYPE, &mut rep),
                E_NOTIMPL
            );
            assert!(rep.is_null());
            release(mt);
            release(other);
        }
    }

    #[test]
    fn compare_item_and_compare_set_true_on_a_match() {
        unsafe {
            let a = attributes();
            let k1 = Guid::new(1, 1, 1, [1; 8]);
            let k2 = Guid::new(2, 2, 2, [2; 8]);
            let k3 = Guid::new(3, 3, 3, [3; 8]);
            assert_eq!(set_u32(a, &k1, 7), S_OK);
            assert_eq!(set_u32(a, &k2, 8), S_OK);

            // CompareItem: pbResult is TRUE when the values are equal.
            let mut r = 99i32;
            let same = prop_u32(7);
            assert_eq!(compare_item(a, &k1, same.as_ptr(), &mut r), S_OK);
            assert_eq!(r, 1, "equal item must set TRUE");
            let different = prop_u32(8);
            assert_eq!(compare_item(a, &k1, different.as_ptr(), &mut r), S_OK);
            assert_eq!(r, 0, "unequal item must set FALSE");
            assert_eq!(
                compare_item(a, &k3, same.as_ptr(), &mut r),
                MF_E_ATTRIBUTENOTFOUND
            );
            let mut bogus = [0u8; PROPVARIANT_SIZE];
            bogus[0] = 0xff;
            assert_eq!(
                compare_item(a, &k1, bogus.as_ptr(), &mut r),
                MF_E_INVALIDTYPE
            );

            // Compare: every MF_ATTRIBUTES_MATCH_TYPE value.
            let b = attributes(); // k1 = 7 only
            assert_eq!(set_u32(b, &k1, 7), S_OK);
            let c = attributes(); // k1 = 7, k2 = 8, k3 = 9
            assert_eq!(set_u32(c, &k1, 7), S_OK);
            assert_eq!(set_u32(c, &k2, 8), S_OK);
            assert_eq!(set_u32(c, &k3, 9), S_OK);
            let d = attributes(); // k1 = 7, k2 = 99
            assert_eq!(set_u32(d, &k1, 7), S_OK);
            assert_eq!(set_u32(d, &k2, 99), S_OK);

            let check = |this: *mut Obj, theirs: *mut Obj, mt: u32, want: i32| {
                let mut r = 99i32;
                assert_eq!(compare(this, theirs, mt, &mut r), S_OK, "match type {mt}");
                assert_eq!(r, want, "match type {mt}");
            };
            // OUR_ITEMS (0): every item of this object is in theirs.
            check(a, b, 0, 0);
            check(a, c, 0, 1);
            check(a, d, 0, 0);
            // THEIR_ITEMS (1): every item of theirs is in this object.
            check(a, b, 1, 1);
            check(a, c, 1, 0);
            check(a, d, 1, 0);
            // ALL_ITEMS (2): identical key/value sets.
            check(a, a, 2, 1);
            check(a, b, 2, 0);
            check(a, c, 2, 0);
            // INTERSECTION (3): keys in both carry the same values.
            check(a, b, 3, 1);
            check(a, c, 3, 1);
            check(a, d, 3, 0);
            // SMALLER (4): every item of the smaller store is in the larger.
            check(a, b, 4, 1);
            check(a, c, 4, 1);
            check(a, d, 4, 0);
            for mt in 0..=4 {
                check(a, a, mt, 1);
            }
            let mut r = 0i32;
            assert_eq!(compare(a, b, 5, &mut r), E_INVALIDARG);
            assert_eq!(compare(a, std::ptr::null_mut(), 0, &mut r), E_POINTER);
            assert_eq!(compare(a, b, 0, std::ptr::null_mut()), E_POINTER);

            release(a);
            release(b);
            release(c);
            release(d);
        }
    }

    #[test]
    fn the_generic_propvariant_form_and_copy() {
        unsafe {
            let a = attributes();
            let key = Guid::new(7, 7, 7, [7; 8]);
            // VT_UI4 = 19 in the two leading bytes, the value at offset 8.
            let mut variant = [0u8; PROPVARIANT_SIZE];
            variant[0] = 19;
            variant[8..12].copy_from_slice(&42u32.to_le_bytes());
            assert_eq!(set_item(a, &key, variant.as_ptr()), S_OK);
            let mut got = [0u8; PROPVARIANT_SIZE];
            assert_eq!(get_item(a, &key, got.as_mut_ptr()), S_OK);
            assert_eq!(got[0], 19);
            assert_eq!(u32::from_le_bytes(got[8..12].try_into().unwrap()), 42);
            let mut type_id = 0u32;
            assert_eq!(get_item_type(a, &key, &mut type_id), S_OK);
            assert_eq!(type_id, 19, "GetItemType must return VT_UI4");

            let s = w("copied");
            assert_eq!(set_string(a, &LITERAL_MT_MAJOR_TYPE, s.as_ptr()), S_OK);
            let b = attributes();
            assert_eq!(copy_all_items(a, b), S_OK);
            let mut count = 0u32;
            assert_eq!(get_count(b, &mut count), S_OK);
            assert_eq!(count, 2);
            let mut out_key = Guid::new(0, 0, 0, [0; 8]);
            let mut out = [0u8; PROPVARIANT_SIZE];
            assert_eq!(
                get_item_by_index(b, 0, &mut out_key, out.as_mut_ptr()),
                S_OK
            );
            assert_eq!(out_key, key);
            assert_eq!(
                get_item_by_index(b, 2, &mut out_key, out.as_mut_ptr()),
                MF_E_NO_MORE_TYPES
            );

            release(a);
            release(b);
        }
    }

    #[test]
    fn an_empty_store_and_bad_arguments() {
        unsafe {
            let o = attributes();
            assert_eq!(MFCreateAttributes(std::ptr::null_mut(), 0), E_POINTER);
            assert_eq!(MFCreateMediaType(std::ptr::null_mut()), E_POINTER);
            let mut count = 0u32;
            assert_eq!(get_count(o, &mut count), S_OK);
            assert_eq!(count, 0);
            assert_eq!(get_count(o, std::ptr::null_mut()), E_POINTER);
            let k = Guid::new(1, 1, 1, [1; 8]);
            let mut v = 0u32;
            assert_eq!(get_u32(o, std::ptr::null(), &mut v), E_POINTER);
            assert_eq!(get_u32(o, &k, std::ptr::null_mut()), E_POINTER);
            assert_eq!(set_u32(o, std::ptr::null(), 1), E_POINTER);
            let mut unknown = std::ptr::null_mut();
            assert_eq!(get_unknown(o, &k, &k, &mut unknown), MF_E_INVALIDTYPE);
            assert_eq!(set_unknown(o, &k, std::ptr::null_mut()), E_NOTIMPL);
            let mut buf = [0u16; 4];
            let mut len = 0u32;
            let s = w("x");
            assert_eq!(set_string(o, &k, s.as_ptr()), S_OK);
            assert_eq!(
                get_string(o, std::ptr::null(), buf.as_mut_ptr(), 4, &mut len),
                E_POINTER
            );
            assert_eq!(
                get_string(o, &k, std::ptr::null_mut(), 4, &mut len),
                E_POINTER
            );
            release(o);
        }
    }
}
