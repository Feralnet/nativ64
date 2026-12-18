//! `winhttp`: the HTTP client of a machine with no network and no proxy.
//!
//! Sessions, connections and requests are real handles (opened, validated and closed as on
//! Windows, `WinHttpConnect` and `WinHttpOpenRequest` do not touch the network), but sending a
//! request fails at once with `ERROR_WINHTTP_NAME_NOT_RESOLVED`, the answer of a resolver that
//! knows no host (the same as the `ws2_32` resolver gives). Everything that needs a response
//! then fails with `ERROR_WINHTTP_INCORRECT_HANDLE_STATE`. The proxy settings say "no proxy,
//! no auto-detection".

use crate::api_ms_win_core_errorhandling::set_last_error;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

type Bool = i32;

const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_WINHTTP_INVALID_OPTION: u32 = 12009;
const ERROR_WINHTTP_NAME_NOT_RESOLVED: u32 = 12007;
const ERROR_WINHTTP_INCORRECT_HANDLE_TYPE: u32 = 12018;
const ERROR_WINHTTP_INCORRECT_HANDLE_STATE: u32 = 12019;
const ERROR_WINHTTP_AUTODETECTION_FAILED: u32 = 12180;
const WINHTTP_ACCESS_TYPE_NO_PROXY: u32 = 1;
const WINHTTP_INVALID_STATUS_CALLBACK: usize = usize::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Session,
    Connection,
    Request,
}

struct Handle {
    kind: Kind,
    parent: usize,
    callback: usize,
}

static NEXT: AtomicUsize = AtomicUsize::new(0x4854_0000);
static HANDLES: Mutex<Option<HashMap<usize, Handle>>> = Mutex::new(None);

fn handles<R>(f: impl FnOnce(&mut HashMap<usize, Handle>) -> R) -> R {
    f(HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new))
}

fn open(kind: Kind, parent: usize) -> usize {
    let h = NEXT.fetch_add(0x10, Ordering::Relaxed);
    handles(|t| {
        t.insert(
            h,
            Handle {
                kind,
                parent,
                callback: 0,
            },
        )
    });
    h
}

/// Checks that `h` is a handle of one of `kinds`: otherwise sets the error
/// (`ERROR_INVALID_HANDLE` for an unknown handle, `ERROR_WINHTTP_INCORRECT_HANDLE_TYPE` for a
/// handle of another kind).
fn check(h: usize, kinds: &[Kind]) -> bool {
    match handles(|t| t.get(&h).map(|x| x.kind)) {
        None => {
            set_last_error(ERROR_INVALID_HANDLE);
            false
        }
        Some(k) if !kinds.contains(&k) => {
            set_last_error(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
            false
        }
        Some(_) => true,
    }
}

/// A call that is valid on any handle and only has to be accepted.
fn accept(h: usize) -> Bool {
    if handles(|t| t.contains_key(&h)) {
        1
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

/// A call that needs a response, which a request never gets here.
fn no_response(h: usize) -> Bool {
    if check(h, &[Kind::Request]) {
        set_last_error(ERROR_WINHTTP_INCORRECT_HANDLE_STATE);
    }
    0
}

fn close(h: usize) -> Bool {
    let known = handles(|t| {
        if t.remove(&h).is_none() {
            return false;
        }
        // The children of a closed handle go with it.
        loop {
            let orphans: Vec<usize> = t
                .iter()
                .filter(|(_, x)| x.parent != 0 && !t.contains_key(&x.parent))
                .map(|(k, _)| *k)
                .collect();
            if orphans.is_empty() {
                break;
            }
            for o in orphans {
                t.remove(&o);
            }
        }
        true
    });
    if !known {
        set_last_error(ERROR_INVALID_HANDLE);
    }
    known as Bool
}

/// `WINHTTP_CURRENT_USER_IE_PROXY_CONFIG` and `WINHTTP_PROXY_INFO`: no proxy configured.
unsafe fn clear(out: *mut u8, len: usize) -> Bool {
    if out.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    std::ptr::write_bytes(out, 0, len);
    1
}

/// `URL_COMPONENTS` (64-bit): the constituent parts of a URL, as `WinHttpCrackUrl` fills it.
#[repr(C)]
pub struct UrlComponents {
    pub struct_size: u32,
    pub scheme: *mut u16,
    pub scheme_len: u32,
    pub scheme_kind: i32,
    pub host: *mut u16,
    pub host_len: u32,
    pub port: u16,
    pub user: *mut u16,
    pub user_len: u32,
    pub password: *mut u16,
    pub password_len: u32,
    pub path: *mut u16,
    pub path_len: u32,
    pub extra: *mut u16,
    pub extra_len: u32,
}

/// `INTERNET_SCHEME_HTTP` / `HTTPS` (winhttp.h: 1 and 2, unlike wininet.h).
const INTERNET_SCHEME_HTTP: i32 = 1;
const INTERNET_SCHEME_HTTPS: i32 = 2;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_WINHTTP_INVALID_URL: u32 = 12005;
const ERROR_WINHTTP_UNRECOGNIZED_SCHEME: u32 = 12006;
const INTERNET_DEFAULT_HTTP_PORT: u16 = 80;
const INTERNET_DEFAULT_HTTPS_PORT: u16 = 443;

/// Fills one component of `url[start..start + count]` as `URL_COMPONENTS` documents: both
/// pointer and length zero skips the component, a NULL pointer with a non-zero length points
/// into `url`, and a non-NULL pointer is a caller buffer whose length is its capacity (a small
/// buffer fails the whole call). Returns `false` on a short buffer.
unsafe fn component(
    field: *mut *mut u16,
    len: *mut u32,
    url: *const u16,
    start: usize,
    count: usize,
) -> bool {
    let capacity = *len;
    let buffer = *field;
    if buffer.is_null() {
        if capacity == 0 {
            return true;
        }
        *field = url.add(start) as *mut u16;
        *len = count as u32;
        return true;
    }
    if (capacity as usize) < count + 1 {
        return false;
    }
    for i in 0..count {
        buffer.add(i).write(*url.add(start + i));
    }
    buffer.add(count).write(0);
    *len = count as u32;
    true
}

/// Whether `url[a..b]` is one of the schemes WinHTTP accepts (`http`, `https`).
unsafe fn scheme_kind(url: *const u16, a: usize, b: usize) -> Option<i32> {
    let mut text = String::new();
    for i in a..b {
        let c = *url.add(i);
        if c > 0x7f {
            return None;
        }
        text.push(char::from(c as u8).to_ascii_lowercase());
    }
    match text.as_str() {
        "http" => Some(INTERNET_SCHEME_HTTP),
        "https" => Some(INTERNET_SCHEME_HTTPS),
        _ => None,
    }
}

/// The character ranges of a parsed URL, in `URL_COMPONENTS` order.
#[derive(Clone, Copy, Debug)]
pub struct Ranges {
    pub scheme: (usize, usize),
    pub user: (usize, usize),
    pub password: (usize, usize),
    pub host: (usize, usize),
    pub path: (usize, usize),
    pub extra: (usize, usize),
}

/// `WinHttpCrackUrl`: separates an http/https URL, writing the requested components (see
/// [`UrlComponents`]). `len` bounds every read to the caller's `dwUrlLength` / terminator; the
/// URL must carry an `http` or `https` scheme (a scheme-less string is `ERROR_WINHTTP_INVALID_URL`,
/// as on Windows). Escapes (`ICU_ESCAPE`) are not decoded and `ICU_REJECT_USERPWD` is not
/// enforced: the title's URLs carry no escapes here.
unsafe fn crack_url(url: *const u16, len: usize) -> Result<(UrlComponents, Ranges), u32> {
    if len == 0 {
        return Err(ERROR_WINHTTP_INVALID_URL);
    }
    // scheme:// — a ':' before any of '/', '?', '#'. A URL without "://" is invalid.
    let mut scheme = (0usize, 0usize, INTERNET_SCHEME_HTTP);
    let mut start = 0usize;
    let mut found = false;
    for i in 0..len {
        let c = *url.add(i);
        if c == '/' as u16 || c == '?' as u16 || c == '#' as u16 {
            break;
        }
        if c == ':' as u16
            && i + 2 < len
            && *url.add(i + 1) == '/' as u16
            && *url.add(i + 2) == '/' as u16
        {
            let kind = match scheme_kind(url, 0, i) {
                Some(k) => k,
                None => return Err(ERROR_WINHTTP_UNRECOGNIZED_SCHEME),
            };
            scheme = (0, i, kind);
            start = i + 3;
            found = true;
            break;
        }
    }
    if !found || scheme.0 == scheme.1 {
        return Err(ERROR_WINHTTP_INVALID_URL);
    }
    // Authority: up to the path, query or fragment.
    let mut end = start;
    while end < len {
        let c = *url.add(end);
        if c == '/' as u16 || c == '?' as u16 || c == '#' as u16 {
            break;
        }
        end += 1;
    }
    // userinfo@host, then user:password.
    let mut host_start = start;
    let mut user = (0usize, 0usize);
    let mut password = (0usize, 0usize);
    let mut at = None;
    for i in start..end {
        if *url.add(i) == '@' as u16 {
            at = Some(i);
        }
    }
    if let Some(i) = at {
        user = (start, i);
        for j in start..i {
            if *url.add(j) == ':' as u16 {
                user = (start, j);
                password = (j + 1, i);
                break;
            }
        }
        host_start = i + 1;
    }
    // host[:port], with [v6]:port accepted.
    let mut host = (host_start, end);
    let mut port = if scheme.2 == INTERNET_SCHEME_HTTPS {
        INTERNET_DEFAULT_HTTPS_PORT
    } else {
        INTERNET_DEFAULT_HTTP_PORT
    };
    let mut colon = None;
    for i in host_start..end {
        if *url.add(i) == ':' as u16 {
            colon = Some(i);
        }
    }
    if let Some(i) = colon {
        let digits = end > i + 1
            && (i + 1..end).all(|j| {
                let c = *url.add(j);
                c >= '0' as u16 && c <= '9' as u16
            });
        if digits {
            let mut v: u32 = 0;
            for j in i + 1..end {
                let d = *url.add(j) as u32 - '0' as u32;
                v = match v.checked_mul(10).and_then(|x| x.checked_add(d)) {
                    Some(x) if x <= u16::MAX as u32 => x,
                    _ => return Err(ERROR_WINHTTP_INVALID_URL),
                };
            }
            port = v as u16;
            host = (host_start, i);
        }
    }
    // Path, then the query or fragment.
    let mut path = (end, end);
    if end < len && *url.add(end) == '/' as u16 {
        let mut p = end;
        while p < len {
            let c = *url.add(p);
            if c == '?' as u16 || c == '#' as u16 {
                break;
            }
            p += 1;
        }
        path = (end, p);
    }
    let mut extra = (len, len);
    let mut e = path.1;
    while e < len {
        let c = *url.add(e);
        if c == '?' as u16 || c == '#' as u16 {
            extra = (e, len);
            break;
        }
        e += 1;
    }
    Ok((
        UrlComponents {
            struct_size: size_of::<UrlComponents>() as u32,
            scheme: std::ptr::null_mut(),
            scheme_len: (scheme.1 - scheme.0) as u32,
            scheme_kind: scheme.2,
            host: std::ptr::null_mut(),
            host_len: (host.1 - host.0) as u32,
            port,
            user: std::ptr::null_mut(),
            user_len: (user.1 - user.0) as u32,
            password: std::ptr::null_mut(),
            password_len: (password.1 - password.0) as u32,
            path: std::ptr::null_mut(),
            path_len: (path.1 - path.0) as u32,
            extra: std::ptr::null_mut(),
            extra_len: (extra.1 - extra.0) as u32,
        },
        Ranges {
            scheme: (scheme.0, scheme.1),
            user,
            password,
            host,
            path,
            extra,
        },
    ))
}

win32! {
    module "winhttp";
    // (url, length in characters or 0 for the terminator, flags, components)
    Native fn WinHttpCrackUrl(url: *const u16, length: u32, _flags: u32,
                              out: *mut UrlComponents) -> Bool {
        if url.is_null() || out.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if (*out).struct_size != size_of::<UrlComponents>() as u32 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // `dwUrlLength` bounds the string: when zero the URL is NUL-terminated, otherwise it
        // ends at `length` characters or at a NUL inside that span, whichever comes first.
        let mut url_len = 0usize;
        if length == 0 {
            while *url.add(url_len) != 0 {
                url_len += 1;
            }
        } else {
            let limit = length as usize;
            while url_len < limit && *url.add(url_len) != 0 {
                url_len += 1;
            }
        }
        if url_len == 0 {
            set_last_error(ERROR_WINHTTP_INVALID_URL);
            return 0;
        }
        let (parts, ranges) = match crack_url(url, url_len) {
            Ok(p) => p,
            Err(e) => {
                set_last_error(e);
                return 0;
            }
        };
        for (field, len, (a, b)) in [
            (&mut (*out).scheme, &mut (*out).scheme_len, ranges.scheme),
            (&mut (*out).user, &mut (*out).user_len, ranges.user),
            (&mut (*out).password, &mut (*out).password_len, ranges.password),
            (&mut (*out).host, &mut (*out).host_len, ranges.host),
            (&mut (*out).path, &mut (*out).path_len, ranges.path),
            (&mut (*out).extra, &mut (*out).extra_len, ranges.extra),
        ] {
            if !component(field, len, url, a, b - a) {
                set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
        }
        (*out).scheme_kind = parts.scheme_kind;
        (*out).port = parts.port;
        set_last_error(0);
        1
    }
    // (agent, access type, proxy, bypass, flags)
    Native fn WinHttpOpen(_agent: *const u16, _access: u32, _proxy: *const u16, _bypass: *const u16, _flags: u32) -> usize {
        set_last_error(0);
        open(Kind::Session, 0)
    }
    // (session, server, port, reserved): nothing is contacted until a request is sent.
    Native fn WinHttpConnect(session: usize, server: *const u16, _port: u16, _reserved: u32) -> usize {
        if !check(session, &[Kind::Session]) {
            return 0;
        }
        if server.is_null() || *server == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        set_last_error(0);
        open(Kind::Connection, session)
    }
    // (connection, verb, object, version, referrer, accept types, flags)
    Native fn WinHttpOpenRequest(conn: usize, _verb: *const u16, _object: *const u16, _version: *const u16,
                                 _referrer: *const u16, _accept: *const usize, _flags: u32) -> usize {
        if !check(conn, &[Kind::Connection]) {
            return 0;
        }
        set_last_error(0);
        open(Kind::Request, conn)
    }
    Native fn WinHttpCloseHandle(h: usize) -> Bool { close(h) }
    // (request, headers, length, modifiers)
    Native fn WinHttpAddRequestHeaders(req: usize, headers: *const u16, _len: u32, _modifiers: u32) -> Bool {
        if !check(req, &[Kind::Request]) {
            return 0;
        }
        if headers.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        1
    }
    // (request, headers, length, optional data, length, total length, context)
    Native fn WinHttpSendRequest(req: usize, _h: *const u16, _hl: u32, _data: *const u8, _dl: u32, _total: u32, _ctx: usize) -> Bool {
        if check(req, &[Kind::Request]) {
            set_last_error(ERROR_WINHTTP_NAME_NOT_RESOLVED);
        }
        0
    }
    Native fn WinHttpReceiveResponse(req: usize, _reserved: usize) -> Bool { no_response(req) }
    Native fn WinHttpQueryDataAvailable(req: usize, _n: *mut u32) -> Bool { no_response(req) }
    Native fn WinHttpReadData(req: usize, _buf: *mut u8, _n: u32, _read: *mut u32) -> Bool { no_response(req) }
    Native fn WinHttpWriteData(req: usize, _buf: *const u8, _n: u32, _written: *mut u32) -> Bool { no_response(req) }
    // (request, info level, name, buffer, length, index)
    Native fn WinHttpQueryHeaders(req: usize, _level: u32, _name: *const u16, _buf: *mut u8, _len: *mut u32, _index: *mut u32) -> Bool {
        no_response(req)
    }
    Native fn WinHttpSetOption(h: usize, _option: u32, _buf: *const u8, _len: u32) -> Bool { accept(h) }
    Native fn WinHttpQueryOption(h: usize, _option: u32, _buf: *mut u8, _len: *mut u32) -> Bool {
        if accept(h) == 1 {
            set_last_error(ERROR_WINHTTP_INVALID_OPTION);
        }
        0
    }
    // (handle, resolve, connect, send, receive)
    Native fn WinHttpSetTimeouts(h: usize, _resolve: i32, _connect: i32, _send: i32, _receive: i32) -> Bool { accept(h) }
    // Returns the previous callback (never called: nothing is asynchronous here).
    Native fn WinHttpSetStatusCallback(h: usize, callback: usize, _flags: u32, _reserved: usize) -> usize {
        match handles(|t| t.get_mut(&h).map(|x| std::mem::replace(&mut x.callback, callback))) {
            Some(prev) => prev,
            None => {
                set_last_error(ERROR_INVALID_HANDLE);
                WINHTTP_INVALID_STATUS_CALLBACK
            }
        }
    }
    // `WINHTTP_CURRENT_USER_IE_PROXY_CONFIG`: no auto-detect, no script, no proxy.
    Native fn WinHttpGetIEProxyConfigForCurrentUser(cfg: *mut u8) -> Bool { clear(cfg, 32) }
    // `WINHTTP_PROXY_INFO`: direct access.
    Native fn WinHttpGetDefaultProxyConfiguration(info: *mut u8) -> Bool {
        if clear(info, 24) == 1 {
            *(info as *mut u32) = WINHTTP_ACCESS_TYPE_NO_PROXY;
            1
        } else {
            0
        }
    }
    // (session, url, auto-proxy options, proxy info): no script can be found or downloaded.
    Native fn WinHttpGetProxyForUrl(session: usize, url: *const u16, _opts: *const u8, _info: *mut u8) -> Bool {
        if !check(session, &[Kind::Session]) {
            return 0;
        }
        set_last_error(if url.is_null() { ERROR_INVALID_PARAMETER } else { ERROR_WINHTTP_AUTODETECTION_FAILED });
        0
    }
    // WebSockets: an upgrade never happens, so there is no socket to use. The three calls that
    // return an error code (not a BOOL) give `ERROR_INVALID_HANDLE`.
    Native fn WinHttpWebSocketCompleteUpgrade(req: usize, _ctx: usize) -> usize {
        no_response(req);
        0
    }
    Native fn WinHttpWebSocketSend(_s: usize, _ty: u32, _buf: *const u8, _n: u32) -> u32 { ERROR_INVALID_HANDLE }
    Native fn WinHttpWebSocketReceive(_s: usize, _buf: *mut u8, _n: u32, _read: *mut u32, _ty: *mut u32) -> u32 { ERROR_INVALID_HANDLE }
    Native fn WinHttpWebSocketShutdown(_s: usize, _status: u16, _reason: *const u8, _n: u32) -> u32 { ERROR_INVALID_HANDLE }
    Native fn WinHttpWebSocketClose(_s: usize, _status: u16, _reason: *const u8, _n: u32) -> u32 { ERROR_INVALID_HANDLE }
    Native fn WinHttpWebSocketQueryCloseStatus(_s: usize, _status: *mut u16, _reason: *mut u8, _n: u32, _len: *mut u32) -> u32 {
        ERROR_INVALID_HANDLE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_ms_win_core_errorhandling::GetLastError;
    use std::ptr::{null, null_mut};

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    #[test]
    fn registered() {
        assert!(crate::lookup("winhttp.dll", "WinHttpSendRequest").is_some());
    }

    #[test]
    fn a_request_goes_through_the_handle_chain_and_fails_to_resolve() {
        unsafe {
            let s = WinHttpOpen(null(), 0, null(), null(), 0);
            assert_ne!(s, 0);
            // A connection needs a session and a server name.
            assert_eq!(WinHttpConnect(0x1234, w("h").as_ptr(), 443, 0), 0);
            assert_eq!(GetLastError(), ERROR_INVALID_HANDLE);
            assert_eq!(WinHttpConnect(s, null(), 443, 0), 0);
            assert_eq!(GetLastError(), ERROR_INVALID_PARAMETER);
            let c = WinHttpConnect(s, w("example.invalid").as_ptr(), 443, 0);
            assert_ne!(c, 0);
            // A request is opened on a connection, not on a session.
            assert_eq!(
                WinHttpOpenRequest(s, null(), null(), null(), null(), null(), 0),
                0
            );
            assert_eq!(GetLastError(), ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
            let r = WinHttpOpenRequest(c, null(), null(), null(), null(), null(), 0);
            assert_ne!(r, 0);

            assert_eq!(
                WinHttpAddRequestHeaders(r, w("A: b").as_ptr(), u32::MAX, 0),
                1
            );
            assert_eq!(WinHttpSetTimeouts(r, 1, 2, 3, 4), 1);
            assert_eq!(WinHttpSendRequest(r, null(), 0, null(), 0, 0, 0), 0);
            assert_eq!(GetLastError(), ERROR_WINHTTP_NAME_NOT_RESOLVED);
            let mut n = 0u32;
            assert_eq!(WinHttpReceiveResponse(r, 0), 0);
            assert_eq!(GetLastError(), ERROR_WINHTTP_INCORRECT_HANDLE_STATE);
            assert_eq!(WinHttpQueryDataAvailable(r, &mut n), 0);
            assert_eq!(WinHttpReadData(r, null_mut(), 0, &mut n), 0);
            assert_eq!(WinHttpQueryOption(r, 1, null_mut(), &mut n), 0);
            assert_eq!(GetLastError(), ERROR_WINHTTP_INVALID_OPTION);

            // Closing the session closes what hangs from it.
            assert_eq!(WinHttpCloseHandle(s), 1);
            assert_eq!(WinHttpCloseHandle(r), 0);
            assert_eq!(GetLastError(), ERROR_INVALID_HANDLE);
            assert_eq!(WinHttpSendRequest(c, null(), 0, null(), 0, 0, 0), 0);
            assert_eq!(GetLastError(), ERROR_INVALID_HANDLE);
        }
    }

    #[test]
    fn the_status_callback_is_remembered() {
        unsafe {
            let s = WinHttpOpen(null(), 1, null(), null(), 0);
            assert_eq!(WinHttpSetStatusCallback(s, 0x55, 0, 0), 0);
            assert_eq!(WinHttpSetStatusCallback(s, 0, 0, 0), 0x55);
            assert_eq!(
                WinHttpSetStatusCallback(0x99, 1, 0, 0),
                WINHTTP_INVALID_STATUS_CALLBACK
            );
            WinHttpCloseHandle(s);
        }
    }

    #[test]
    fn the_proxy_settings_say_no_proxy() {
        unsafe {
            let mut cfg = [0xffu8; 32];
            assert_eq!(WinHttpGetIEProxyConfigForCurrentUser(cfg.as_mut_ptr()), 1);
            assert_eq!(cfg, [0u8; 32]);
            assert_eq!(WinHttpGetIEProxyConfigForCurrentUser(null_mut()), 0);
            assert_eq!(GetLastError(), ERROR_INVALID_PARAMETER);

            let mut info = [0xffu8; 24];
            assert_eq!(WinHttpGetDefaultProxyConfiguration(info.as_mut_ptr()), 1);
            assert_eq!(u32::from_le_bytes(info[..4].try_into().unwrap()), 1);
            assert!(info[8..].iter().all(|&b| b == 0));

            let s = WinHttpOpen(null(), 0, null(), null(), 0);
            let mut out = [0u8; 24];
            let url = w("http://example.invalid/");
            assert_eq!(
                WinHttpGetProxyForUrl(s, url.as_ptr(), null(), out.as_mut_ptr()),
                0
            );
            assert_eq!(GetLastError(), ERROR_WINHTTP_AUTODETECTION_FAILED);
            WinHttpCloseHandle(s);
        }
    }

    #[test]
    fn websocket_calls_report_an_invalid_handle() {
        unsafe {
            assert_eq!(WinHttpWebSocketSend(1, 0, null(), 0), ERROR_INVALID_HANDLE);
            assert_eq!(WinHttpWebSocketCompleteUpgrade(0x77, 0), 0);
            assert_eq!(GetLastError(), ERROR_INVALID_HANDLE);
        }
    }

    #[test]
    fn crack_url_points_into_the_source_and_fills_the_ports() {
        unsafe {
            let url = w("https://user:pass@example.invalid:8443/a/b?q=1");
            let mut c = UrlComponents {
                struct_size: size_of::<UrlComponents>() as u32,
                scheme: null_mut(),
                scheme_len: u32::MAX,
                scheme_kind: 0,
                host: null_mut(),
                host_len: u32::MAX,
                port: 0,
                user: null_mut(),
                user_len: u32::MAX,
                password: null_mut(),
                password_len: u32::MAX,
                path: null_mut(),
                path_len: u32::MAX,
                extra: null_mut(),
                extra_len: u32::MAX,
            };
            assert_eq!(WinHttpCrackUrl(url.as_ptr(), 0, 0, &mut c), 1);
            let text = |p: *mut u16, n: u32| {
                String::from_utf16_lossy(std::slice::from_raw_parts(p, n as usize))
            };
            assert_eq!(text(c.scheme, c.scheme_len), "https");
            assert_eq!(c.scheme_kind, INTERNET_SCHEME_HTTPS);
            assert_eq!(text(c.user, c.user_len), "user");
            assert_eq!(text(c.password, c.password_len), "pass");
            assert_eq!(text(c.host, c.host_len), "example.invalid");
            assert_eq!(c.port, 8443);
            assert_eq!(text(c.path, c.path_len), "/a/b");
            assert_eq!(text(c.extra, c.extra_len), "?q=1");

            // Default ports, and a URL with no path or extra information.
            let plain = w("http://example.invalid");
            let mut d = UrlComponents {
                struct_size: size_of::<UrlComponents>() as u32,
                scheme: null_mut(),
                scheme_len: u32::MAX,
                scheme_kind: 0,
                host: null_mut(),
                host_len: u32::MAX,
                port: 0,
                user: null_mut(),
                user_len: u32::MAX,
                password: null_mut(),
                password_len: u32::MAX,
                path: null_mut(),
                path_len: u32::MAX,
                extra: null_mut(),
                extra_len: u32::MAX,
            };
            assert_eq!(WinHttpCrackUrl(plain.as_ptr(), 0, 0, &mut d), 1);
            assert_eq!(d.scheme_kind, INTERNET_SCHEME_HTTP);
            assert_eq!(d.port, INTERNET_DEFAULT_HTTP_PORT);
            assert_eq!(text(d.host, d.host_len), "example.invalid");
            assert_eq!(d.path_len, 0);
            assert_eq!(d.extra_len, 0);
        }
    }

    #[test]
    fn crack_url_into_caller_buffers_and_its_errors() {
        unsafe {
            let url = w("https://example.invalid/x");
            let mut host = [0u16; 32];
            let mut path = [0u16; 8];
            let mut c = UrlComponents {
                struct_size: size_of::<UrlComponents>() as u32,
                scheme: null_mut(),
                scheme_len: 0, // both zero: this component is not returned
                scheme_kind: 0,
                host: host.as_mut_ptr(),
                host_len: host.len() as u32,
                port: 0,
                user: null_mut(),
                user_len: 0,
                password: null_mut(),
                password_len: 0,
                path: path.as_mut_ptr(),
                path_len: path.len() as u32,
                extra: null_mut(),
                extra_len: 0,
            };
            assert_eq!(WinHttpCrackUrl(url.as_ptr(), 0, 0, &mut c), 1);
            assert_eq!(
                String::from_utf16_lossy(&host[..c.host_len as usize]),
                "example.invalid"
            );
            assert_eq!(String::from_utf16_lossy(&path[..c.path_len as usize]), "/x");
            assert!(c.scheme.is_null());

            // A buffer of one character cannot hold "example.invalid".
            let mut small = [0u16; 4];
            let mut d = UrlComponents {
                struct_size: size_of::<UrlComponents>() as u32,
                scheme: null_mut(),
                scheme_len: 0,
                scheme_kind: 0,
                host: small.as_mut_ptr(),
                host_len: small.len() as u32,
                port: 0,
                user: null_mut(),
                user_len: 0,
                password: null_mut(),
                password_len: 0,
                path: null_mut(),
                path_len: 0,
                extra: null_mut(),
                extra_len: 0,
            };
            assert_eq!(WinHttpCrackUrl(url.as_ptr(), 0, 0, &mut d), 0);
            assert_eq!(GetLastError(), ERROR_INSUFFICIENT_BUFFER);

            // Only http and https are cracked.
            let ftp = w("ftp://example.invalid/");
            let mut e = d;
            e.host = null_mut();
            e.host_len = 0;
            assert_eq!(WinHttpCrackUrl(ftp.as_ptr(), 0, 0, &mut e), 0);
            assert_eq!(GetLastError(), ERROR_WINHTTP_UNRECOGNIZED_SCHEME);

            // The structure size is a version check; a NULL URL is a bad argument.
            assert_eq!(WinHttpCrackUrl(null(), 0, 0, &mut e), 0);
            assert_eq!(GetLastError(), ERROR_INVALID_PARAMETER);
            let mut bad = e;
            bad.struct_size = 4;
            assert_eq!(WinHttpCrackUrl(url.as_ptr(), 0, 0, &mut bad), 0);
            assert_eq!(GetLastError(), ERROR_INVALID_PARAMETER);
        }
    }

    #[test]
    fn crack_url_is_length_bounded_rejects_bad_ports_and_needs_a_scheme() {
        unsafe {
            let empty = || UrlComponents {
                struct_size: size_of::<UrlComponents>() as u32,
                scheme: null_mut(),
                scheme_len: u32::MAX,
                scheme_kind: 0,
                host: null_mut(),
                host_len: u32::MAX,
                port: 0,
                user: null_mut(),
                user_len: u32::MAX,
                password: null_mut(),
                password_len: u32::MAX,
                path: null_mut(),
                path_len: u32::MAX,
                extra: null_mut(),
                extra_len: u32::MAX,
            };
            let text = |p: *mut u16, n: u32| {
                if p.is_null() || n == 0 {
                    String::new()
                } else {
                    String::from_utf16_lossy(std::slice::from_raw_parts(p, n as usize))
                }
            };

            // dwUrlLength shorter than the string: parsing stops at the given length.
            let full = w("https://example.invalid:8443/a/b?q=1");
            let cut = "https://example.invalid:8443/a".encode_utf16().count();
            let mut c = empty();
            assert_eq!(WinHttpCrackUrl(full.as_ptr(), cut as u32, 0, &mut c), 1);
            assert_eq!(text(c.host, c.host_len), "example.invalid");
            assert_eq!(c.port, 8443);
            assert_eq!(text(c.path, c.path_len), "/a");
            assert_eq!(c.extra_len, 0);

            // A non-NUL-terminated buffer with an explicit length is parsed to that length only
            // (the "ZZ" past the length is not part of the URL).
            let mut raw = w("http://example.invalid:81/x");
            let raw_len = raw.len();
            raw.extend("ZZ".encode_utf16());
            let mut d = empty();
            assert_eq!(WinHttpCrackUrl(raw.as_ptr(), raw_len as u32, 0, &mut d), 1);
            assert_eq!(text(d.host, d.host_len), "example.invalid");
            assert_eq!(d.port, 81);
            assert_eq!(text(d.path, d.path_len), "/x");

            // A length longer than a NUL-terminated string still ends at the NUL.
            let mut e = empty();
            assert_eq!(
                WinHttpCrackUrl(full.as_ptr(), full.len() as u32 + 10, 0, &mut e),
                1
            );
            assert_eq!(text(e.host, e.host_len), "example.invalid");
            assert_eq!(text(e.extra, e.extra_len), "?q=1");

            // Port accumulation cannot overflow: any port above 65535 is an invalid URL.
            for bad_port in ["65536", "99999999999", "4294967296"] {
                let u = w(&format!("http://example.invalid:{bad_port}/"));
                let mut f = empty();
                assert_eq!(
                    WinHttpCrackUrl(u.as_ptr(), 0, 0, &mut f),
                    0,
                    "port {bad_port}"
                );
                assert_eq!(GetLastError(), ERROR_WINHTTP_INVALID_URL, "port {bad_port}");
            }
            let max_port = w("http://example.invalid:65535/");
            let mut g = empty();
            assert_eq!(WinHttpCrackUrl(max_port.as_ptr(), 0, 0, &mut g), 1);
            assert_eq!(g.port, 65535);

            // A URL with no http/https scheme is invalid, as on Windows.
            for no_scheme in [
                "example.invalid/path",
                "example.invalid",
                "//example.invalid/x",
                "http:example.invalid/",
            ] {
                let u = w(no_scheme);
                let mut h = empty();
                assert_eq!(WinHttpCrackUrl(u.as_ptr(), 0, 0, &mut h), 0, "{no_scheme}");
                assert_eq!(GetLastError(), ERROR_WINHTTP_INVALID_URL, "{no_scheme}");
            }
        }
    }
}
