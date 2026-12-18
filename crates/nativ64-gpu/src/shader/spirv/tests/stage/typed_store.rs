//! F1: `buffer_store_format_xyzw` whole-dword plain stores vs the per-component CAS
//! lowering (`typed_store_xyzw` in `spirv/emit/resource.rs`).
//!
//! Each case translates one shader twice — the new lowering and the old per-component
//! CAS path (`Host::typed_store_cas`) — and runs both through the SPIR-V interpreter on a
//! synthetic buffer. For a qualifying runtime format (count 4, width 8/16/32 bits, 4-aligned
//! base, whole element in bounds) the new path must write the same bytes as the CAS path
//! with zero atomics; every non-qualifying case (unaligned base, partial dword past the
//! buffer end, `PACKED`, count < 4, out of bounds) must match the CAS path and execute the
//! CAS path (atomics > 0 unless no component is in bounds).

use super::vm::Vm;
use super::*;
use crate::shader::spirv::Host;

const BUF: u64 = 0x5_0000_0000;
/// A fill pattern for the dwords around the store, so a partial write shows.
const FILL: u32 = 0xa5a5_5a5a;

/// The legacy V# word 3 for a DFMT/NFMT field (`f << 3 | numeric`), identity selectors.
fn word3(field: u32) -> u32 {
    field << 12 | 0xfac
}

fn legacy(n: u32, log2: u32, numeric: u32) -> u32 {
    let code = match (n, log2) {
        (1, 0) => 1,
        (1, 1) => 2,
        (2, 0) => 3,
        (1, 2) => 4,
        (2, 1) => 5,
        (4, 3) => 9,
        (4, 0) => 10,
        (2, 2) => 11,
        (4, 1) => 12,
        (3, 2) => 13,
        (4, 2) => 14,
        _ => unreachable!(),
    };
    let numeric = match numeric {
        0 => 0,
        1 => 1,
        2 => 4,
        3 => 5,
        4 => 7,
        _ => unreachable!(),
    };
    word3(code << 3 | numeric)
}
// The `legacy` helper's `numeric` is the typed_code numeric (0 unorm, 1 snorm, 2 uint,
// 3 sint, 4 float); the DFMT field numbering is remapped above.

/// A one-invocation compute program: `buffer_store_format_xyzw v[4:7]` at byte 256 of a
/// raw V# whose base is user dwords 0/1, size (bytes) is user dword 2 (via s14), and word
/// 3 (format + selectors) is `format_word3` (via s15). `data` fills v4..v7.
fn program(format_word3: u32, size: u32, data: [u32; 4]) -> ParsedShader {
    program_with(format_word3, size, data, &[])
}

fn program_with(format_word3: u32, size: u32, data: [u32; 4], exec: &[&str]) -> ParsedShader {
    let mut lines: Vec<&str> = CS_BUFFER.to_vec();
    lines.extend([
        "v_mov_b32 v4, 0x12345678",
        "v_mov_b32 v5, 0x12345679",
        "v_mov_b32 v6, 0x1234567a",
        "v_mov_b32 v7, 0x1234567b",
        "s_mov_b32 s14, 0x18f00000",
    ]);
    lines.extend_from_slice(exec);
    lines.push("buffer_store_format_xyzw v[4:7], off, s[12:15], 0 offset:256");
    let mut code = prog(&lines);
    fixture_literal(&mut code, "s_mov_b32 s15, 0x11014fac", format_word3);
    fixture_literal(&mut code, "s_mov_b32 s14, 0x18f00000", size);
    for (k, &v) in data.iter().enumerate() {
        let lit = ["0x12345678", "0x12345679", "0x1234567a", "0x1234567b"][k];
        let text = format!("v_mov_b32 v{}, {lit}", 4 + k);
        fixture_literal(&mut code, &text, v);
    }
    cs_program(&code, &CsSpec::new(4 << 1, [1, 1, 1]))
}

fn translate_with(p: &ParsedShader, cas: bool) -> Translated {
    let host = Host {
        typed_store_cas: cas,
        ..Default::default()
    };
    let t = io::translate_stage_on(p, &[], None, 64, host).unwrap_or_else(|e| panic!("{e}"));
    validate(&t.words);
    t
}

/// Run on the synthetic buffer at `BUF`; returns the eight dwords from `BUF + 256` and
/// the atomics executed.
fn run(t: &Translated, base: u64, bytes: usize) -> ([u32; 8], usize) {
    let mut vm = Vm::default();
    vm.root.insert((0, 0), base & 0xffff_ffff);
    vm.root.insert((0, 1), base >> 32);
    for k in 0..bytes {
        vm.mem.insert(BUF + 256 + 4 * k as u64, FILL);
    }
    vm.run(&t.words);
    let out = std::array::from_fn(|k| vm.mem[&(BUF + 256 + 4 * k as u64)]);
    (out, vm.atomics)
}

#[test]
fn qualifying_whole_dword_formats_take_the_plain_store_path() {
    for (name, f, size, base, data, want, atomics0) in [
        (
            "8-bit x4 uint",
            legacy(4, 0, 2),
            256 + 4,
            BUF,
            [0x11, 0x22, 0x33, 0x44],
            [0x4433_2211, FILL, FILL, FILL, FILL, FILL, FILL, FILL],
            true,
        ),
        (
            "8-bit x4 unorm",
            legacy(4, 0, 0),
            256 + 4,
            BUF,
            [
                1.0f32.to_bits(),
                0.5f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
            ],
            [0xff00_80ff, FILL, FILL, FILL, FILL, FILL, FILL, FILL],
            true,
        ),
        (
            "16-bit x4 uint",
            legacy(4, 1, 2),
            256 + 8,
            BUF,
            [1, 2, 3, 4],
            [0x0002_0001, 0x0004_0003, FILL, FILL, FILL, FILL, FILL, FILL],
            true,
        ),
        (
            "16-bit x4 float",
            legacy(4, 1, 4),
            256 + 8,
            BUF,
            [
                1.0f32.to_bits(),
                (-2.0f32).to_bits(),
                0.5f32.to_bits(),
                0.0f32.to_bits(),
            ],
            [0xc000_3c00, 0x0000_3800, FILL, FILL, FILL, FILL, FILL, FILL],
            true,
        ),
        (
            "32-bit x4 uint",
            legacy(4, 2, 2),
            256 + 16,
            BUF,
            [0xdead_beef, 0x1234_5678, 0xabcd_ef01, 0xfedc_ba98],
            [
                0xdead_beef,
                0x1234_5678,
                0xabcd_ef01,
                0xfedc_ba98,
                FILL,
                FILL,
                FILL,
                FILL,
            ],
            true,
        ),
    ] {
        let p = program(f, size, data);
        let fast = translate_with(&p, false);
        let cas = translate_with(&p, true);
        let (got, atomics) = run(&fast, base, 8);
        let (want_cas, atomics_cas) = run(&cas, base, 8);
        assert_eq!(
            got, want_cas,
            "{name}: the plain store differs from the CAS path"
        );
        assert_eq!(got, want, "{name}: unexpected buffer bytes");
        if atomics0 {
            assert_eq!(
                atomics, 0,
                "{name}: a plain whole-dword store used an atomic"
            );
            if size < 256 + 16 {
                // sub-dword widths take the CAS path in the old lowering (32-bit ones
                // already used a plain dword store, so no atomic there either)
                assert!(atomics_cas > 0, "{name}: the forced CAS path ran no atomic");
            }
        }
    }
}

#[test]
fn non_qualifying_formats_and_addresses_keep_the_cas_path() {
    for (name, f, size, base, data, atomics_min) in [
        (
            "8-bit x4 unaligned base",
            legacy(4, 0, 2),
            256 + 4,
            BUF + 2,
            [1, 2, 3, 4],
            4,
        ),
        (
            "16-bit x4 unaligned base",
            legacy(4, 1, 2),
            256 + 8,
            BUF + 2,
            [1, 2, 3, 4],
            8,
        ),
        (
            "8-bit x4 partial dword at end",
            legacy(4, 0, 2),
            256 + 3,
            BUF,
            [1, 2, 3, 4],
            3,
        ),
        (
            "PACKED 10_10_10_2",
            legacy(4, 3, 2),
            256 + 4,
            BUF,
            [1, 2, 3, 4],
            4,
        ),
        (
            "count 2 (8-bit)",
            legacy(2, 0, 2),
            256 + 2,
            BUF,
            [1, 2, 0, 0],
            2,
        ),
    ] {
        let p = program(f, size, data);
        let fast = translate_with(&p, false);
        let cas = translate_with(&p, true);
        let (got, atomics) = run(&fast, base, 8);
        let (want, atomics_cas) = run(&cas, base, 8);
        assert_eq!(
            got, want,
            "{name}: the lowering differs from the forced CAS path"
        );
        assert!(atomics >= atomics_min, "{name}: only {atomics} atomics ran");
        assert_eq!(
            atomics, atomics_cas,
            "{name}: atomics differ from the forced CAS path"
        );
    }
    // Wholly out of bounds: no path stores and nothing reads memory.
    let p = program(legacy(4, 0, 2), 256, [1, 2, 3, 4]);
    let fast = translate_with(&p, false);
    let cas = translate_with(&p, true);
    let (got, atomics) = run(&fast, BUF, 8);
    let (want, atomics_cas) = run(&cas, BUF, 8);
    assert_eq!(got, want);
    assert_eq!(got, [FILL; 8], "out of bounds store wrote memory");
    assert_eq!(atomics, 0);
    assert_eq!(atomics_cas, 0);
}

#[test]
fn an_inactive_lane_skips_the_store_on_both_paths() {
    // Lane 0 is masked off: only bits 16..31 are set in EXEC.
    let p = program_with(
        legacy(4, 0, 2),
        256 + 4,
        [1, 2, 3, 4],
        &[
            "s_mov_b32 exec_lo, 0xffff0000",
            "s_mov_b32 exec_hi, 0xffff0000",
        ],
    );
    let fast = translate_with(&p, false);
    let cas = translate_with(&p, true);
    let (got, atomics) = run(&fast, BUF, 8);
    let (want, atomics_cas) = run(&cas, BUF, 8);
    assert_eq!(
        got, [FILL; 8],
        "a masked-off lane wrote the plain-store path"
    );
    assert_eq!(got, want);
    assert_eq!(atomics, 0, "a masked-off lane ran an atomic");
    assert_eq!(atomics_cas, 0);
}
