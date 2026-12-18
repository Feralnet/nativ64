//! Bit-exact tests of the numeric V# (a buffer descriptor read as numbers is rebuilt from its
//! view record) and of its joins. The module is run by a small interpreter of the SPIR-V
//! subset the stage emits, against a synthetic memory: the interpreter panics on a read of
//! memory the test did not map, so a wrong address fails instead of reading zero.
use super::vm::Vm;
use super::*;
use crate::shader::spirv::Host;

/// The tag the table entry carries in its first dword (`s_load` of a descriptor).
const TAG: u32 = 1_464_161_902;
const TABLE: u64 = 0x2_0000_0000;
const VIEWS: u64 = 0x3_0000_0000;

/// A buffer view record (32 bytes at `VIEWS + index * 32`).
#[derive(Clone)]
struct Record {
    kind: u32,
    format: u32,
    lo: u32,
    hi: u32,
    size: u32,
    stride: u32,
    selectors: u32,
}

impl Record {
    fn buffer(lo: u32, hi: u32, size: u32, stride: u32) -> Record {
        Record {
            kind: 1,
            format: 0,
            lo,
            hi,
            size,
            stride,
            selectors: 0,
        }
    }
}

/// A machine whose table entry at slot offset `entry` holds registry index `index`.
fn machine(s8: u32, entries: &[(u64, u32)], records: &[(u32, Record)]) -> Vm {
    let mut vm = Vm::default();
    vm.root.insert((0, 8), u64::from(s8));
    vm.root.insert((1, 8), TABLE);
    vm.root.insert((2, 0), VIEWS);
    vm.root.insert((3, 8), 0x100);
    for &(at, index) in entries {
        vm.mem.insert(TABLE + at, TAG);
        vm.mem.insert(TABLE + at + 4, index);
    }
    for (index, r) in records {
        let at = VIEWS + u64::from(*index) * 32;
        for (o, v) in [
            (0, r.kind),
            (4, r.format),
            (8, r.lo),
            (12, r.hi),
            (16, r.size),
            (20, r.stride),
            (28, r.selectors),
        ] {
            vm.mem.insert(at + o, v);
        }
        if r.kind != 1 {
            continue;
        }
        // the dword a `s_buffer_load` at offset 0x10 of a buffer view reads
        // (from the record's address, or from the V# built from its words: 48 bits)
        // a base with bit 47 set is sign-extended
        let extended = if r.hi & 0x8000 != 0 {
            r.hi | 0xffff_0000
        } else {
            r.hi
        };
        for hi in [r.hi, r.hi & 0xffff, extended] {
            vm.mem
                .insert((u64::from(r.lo) | u64::from(hi) << 32) + 0x10, 0);
        }
    }
    vm
}

fn translate_words(lines: &[&str]) -> Vec<u32> {
    translate_full(&vs_with(lines, one_table), None).words
}

/// A compute program that uses a table descriptor only for its address. The output buffer
/// is built separately from user dwords 0/1, before the table load overwrites them.
fn address_only(kind: u8, dwords: u8, dynamic: bool) -> ParsedShader {
    let mut bytes = vec![0; 24];
    bytes.extend(CS_BUFFER.iter().flat_map(|line| encoding(line)));
    bytes.extend(encoding("s_mov_b32 s9, 0"));
    if dynamic {
        bytes.extend(encoding("s_lshl_b32 s10, s4, 5"));
    }
    let mut load = encoding("s_load_dwordx4 s[0:3], s[8:9], 0x0");
    // Keep the fixture's registers and width; read entry 0x20, with an optional SGPR offset.
    let offset = 0x20u32 | ((if dynamic { 10 } else { 125 }) << 25);
    load[4..8].copy_from_slice(&offset.to_le_bytes());
    bytes.extend(load);
    bytes.extend(code(&[
        "[w64] s_add_u32 s0, s0, 16",
        "[w64] s_addc_u32 s1, s1, 0",
        "[w64] s_load_dword s4, s[0:1], 0",
        "v_mov_b32 v8, s4",
        "buffer_store_dword v8, off, s[12:15], 0",
    ]));
    let mut spec = CsSpec::new(10 << 1, [1, 1, 1]);
    spec.table = Some(8);
    spec.used = vec![(kind, 8, 8)];
    let mut p = cs_program(&bytes, &spec);
    p.native.cs.as_mut().unwrap().used[0].descriptor_dwords = dwords;
    p
}

#[test]
fn a_four_dword_used_view_supplies_a_numeric_base_without_a_buffer_operand() {
    const OUTPUT: u64 = 0x4_0000_0000;
    for kind in [0, 3] {
        let t = translate_full(&address_only(kind, 4, false), None);
        assert!(!t.memory_addresses);
        for (lo, hi, data) in [
            (0x1234_5678, 0x12, 0x7fc0_1234),
            // Carry into the high half, and a canonical upper-half device address.
            (0xffff_fff8, 0x8001, 0xdead_beef),
        ] {
            let record = Record::buffer(lo, hi, 0x400, 16);
            let mut vm = machine(0, &[(0x20, 3)], &[(3, record)]);
            vm.out_base = Some(OUTPUT);
            vm.root.insert((0, 0), OUTPUT as u32 as u64);
            vm.root.insert((0, 1), OUTPUT >> 32);
            let high = if hi & 0x8000 != 0 {
                hi | 0xffff_0000
            } else {
                hi
            };
            let base = u64::from(lo) | (u64::from(high) << 32);
            vm.mem.insert(base + 0x10, data);
            assert_eq!(vm.run(&t.words), [data, 0, 0, 0], "kind {kind}, {base:#x}");
        }
    }
}

#[test]
fn an_eight_dword_used_view_does_not_supply_a_numeric_base() {
    for kind in [0, 3] {
        let p = address_only(kind, 8, false);
        let (chunk, op) = refused(&p);
        assert_eq!(chunk, 9);
        for text in [
            "word 0 (BASE_ADDRESS)",
            "table s8+0x20",
            "descriptor kind not proven",
        ] {
            assert!(op.contains(text), "{op}");
        }
        let mut without_row = p;
        without_row.native.cs.as_mut().unwrap().used.clear();
        assert_eq!(refused(&without_row), (chunk, op));
    }
}

#[test]
fn a_dynamic_table_index_does_not_supply_a_numeric_base() {
    for kind in [0, 3] {
        let p = address_only(kind, 4, true);
        let (chunk, op) = refused(&p);
        assert_eq!(chunk, 9);
        for text in [
            "word 0 (BASE_ADDRESS)",
            "a dynamic or merged table slot",
            "descriptor kind not proven",
        ] {
            assert!(op.contains(text), "{op}");
        }
        let mut without_row = p;
        without_row.native.cs.as_mut().unwrap().used.clear();
        assert_eq!(refused(&without_row), (chunk, op));
    }
}

#[test]
fn the_numeric_v_sharp_words_are_the_console_words_of_the_record() {
    let words: Vec<Vec<u32>> = [
        "s_mov_b32 s10, s0",
        "s_mov_b32 s10, s1",
        "s_mov_b32 s10, s2",
        "s_mov_b32 s10, s3",
    ]
    .iter()
    .map(|read| {
        translate_words(&[
            "s_mov_b32 s9, 0",
            "s_load_dwordx4 s[0:3], s[8:9], 0x0",
            "s_buffer_load_dword s4, s[0:3], 0x10",
            read,
            "v_mov_b32 v4, s10",
            "exp pos0, v4, v4, v4, v4 done",
        ])
    })
    .collect();
    let mut records = vec![
        // raw view: stride 0, num_records is the byte size
        (
            3,
            Record {
                format: 0x0107_f000 | 0xfff,
                selectors: 0x0000_0a53,
                ..Record::buffer(0x1234_5678, 0x0000_00ab, 0x2000, 0)
            },
        ),
        // structured views: the size in elements of the stride, rounded up
        (4, Record::buffer(0x10, 0, 0x100, 16)),
        (5, Record::buffer(0x20, 0, 100, 12)),
        // the whole range of the buffer: unbounded
        (6, Record::buffer(0x30, 0, u32::MAX, 16)),
        // bits above the 16 of the base's high half and above the 14 of the stride are not the V#'s
        (
            7,
            Record {
                format: 0xffff_ffff,
                selectors: 0xffff_ffff,
                ..Record::buffer(0xffff_ffff, 0xabcd_1234, 0xffff, 0xc010)
            },
        ),
        // stride of the maximum 14 bits
        (8, Record::buffer(0, 0xffff, 0x7fff_ffff, 0x3fff)),
        // a view of another kind is a buffer of no bytes
        (
            9,
            Record {
                kind: 2,
                ..Record::buffer(0xdead_beef, 0xffff, 0x100, 16)
            },
        ),
    ];
    records.push((10, Record::buffer(0, 0, 0, 16)));
    let expect = |r: &Record| -> [u32; 4] {
        if r.kind != 1 {
            return [0; 4];
        }
        let rows = if r.stride == 0 {
            r.size
        } else if r.size == u32::MAX {
            u32::MAX
        } else {
            (u64::from(r.size).div_ceil(u64::from(r.stride))) as u32
        };
        [
            r.lo,
            (r.hi & 0xffff) | ((r.stride & 0x3fff) << 16),
            rows,
            (r.selectors & 0xfff) | (r.format & 0x0107_f000),
        ]
    };
    for (index, r) in &records {
        let mut vm = machine(0, &[(0, *index)], &records);
        let want = expect(r);
        for (word, w) in words.iter().enumerate() {
            assert_eq!(
                vm.run(w)[0],
                want[word],
                "view {index}, word {word}: {want:08x?}"
            );
        }
    }
}

#[test]
fn two_loads_joined_by_a_phi_switch_together_or_not_at_all() {
    // A (s[0:3]) is read as numbers; B (s[4:7]) never is, but replaces A under a branch, and
    // the join is read as a buffer. Both loads must give the same representation: whichever
    // path runs, the buffer read goes to the address of the descriptor that reached it, and
    // the number read before the join is A's word.
    let words = translate_words(&[
        "s_mov_b32 s9, 0",
        "s_load_dwordx4 s[0:3], s[8:9], 0x0",
        "s_load_dwordx4 s[4:7], s[8:9], 0x10",
        "s_mov_b32 s10, s1",
        "s_cmp_eq_u32 s8, s9",
        "s_cbranch_scc0 4",
        "s_mov_b32 s0, s4",
        "s_mov_b32 s1, s5",
        "s_mov_b32 s2, s6",
        "s_mov_b32 s3, s7",
        "s_buffer_load_dword s12, s[0:3], 0x10",
        "v_mov_b32 v4, s12",
        "v_mov_b32 v5, s10",
        "exp pos0, v4, v5, v4, v5 done",
    ]);
    let a = Record::buffer(0x1000, 0x0001, 0x400, 16);
    let b = Record::buffer(0x5000, 0x0002, 0x400, 16);
    for (s8, base, hi) in [(0u32, 0x5000u64, 2u64), (1, 0x1000, 1)] {
        let mut vm = machine(s8, &[(0, 1), (0x10, 2)], &[(1, a.clone()), (2, b.clone())]);
        let addr = (hi << 32) | base;
        vm.mem.insert(addr + 0x10, 0xfeed_0000 | s8);
        let out = vm.run(&words);
        assert_eq!(out[0], 0xfeed_0000 | s8, "s8 = {s8}: the buffer read");
        assert_eq!(
            out[1],
            0x0001 | (16 << 16),
            "s8 = {s8}: A's word 1 as a number"
        );
    }
}

#[test]
fn the_numeric_t_sharp_words_one_to_four_are_the_words_of_the_record() {
    // the bits of each word the view record rebuilds (`numeric_fields`)
    let masks = [0xc000_0000u32, 0x3fff_ffff, 0xf00f_f000, u32::MAX];
    let words: Vec<Vec<u32>> = masks
        .iter()
        .enumerate()
        .map(|(k, mask)| {
            let read = format!("s_and_b32 s10, s{}, 0x{mask:x}", k + 1);
            translate_words(&[
                "s_mov_b32 s9, 0",
                "s_load_dwordx8 s[0:7], s[8:9], 0x0",
                &read,
                "v_mov_b32 v4, s10",
                "exp pos0, v4, v4, v4, v4 done",
            ])
        })
        .collect();
    let texture = |kind, w: [u32; 4]| Record {
        kind,
        format: 28,
        lo: w[0],
        hi: w[1],
        size: w[2],
        stride: w[3],
        selectors: 0,
    };
    let records = [
        (
            1,
            texture(2, [0xc000_0000, 0x1234_5678, 0x9abc_f000, 0x0003_0005]),
        ),
        (2, texture(3, [1, 2, 3, 0x0001_0000])),
        (3, texture(2, [0xffff_ffff; 4])),
        // a buffer record is no texture: zeros, not its stride
        (4, Record::buffer(0x10, 0, 0x100, 16)),
        // neither is a record of another kind
        (5, texture(0, [9, 9, 9, 9])),
    ];
    for (index, r) in &records {
        let mut vm = machine(0, &[(0, *index)], &records);
        let is_texture = r.kind == 2 || r.kind == 3;
        let rec = [r.lo, r.hi, r.size, r.stride];
        for (k, w) in words.iter().enumerate() {
            let want = if is_texture { rec[k] & masks[k] } else { 0 };
            assert_eq!(vm.run(w)[0], want, "view {index}, word {}", k + 1);
        }
    }
}

#[test]
fn numeric_descriptor_byte_conversions_only_observe_the_selected_byte() {
    // A scalar register is reused for a packed color on one edge and still holds an
    // image descriptor word on the other. The conversion reads no byte outside its own.
    for (byte, convert) in [
        "v_cvt_f32_ubyte0 v4, s2",
        "v_cvt_f32_ubyte1 v4, s2",
        "v_cvt_f32_ubyte2 v4, s2",
    ]
    .iter()
    .enumerate()
    {
        let w = translate_words(&[
            "s_mov_b32 s9, 0",
            "s_load_dwordx8 s[0:7], s[8:9], 0x0",
            "s_cmp_eq_u32 s8, 0",
            "s_cbranch_scc0 2",
            "s_mov_b32 s2, 0xff",
            convert,
            "exp pos0, v4, v4, v4, v4 done",
        ]);
        for kind in [2, 3] {
            for value in [0, 0x1234_5678, 0x3fff_ffff] {
                let record = Record {
                    kind,
                    format: 28,
                    lo: 0,
                    hi: value,
                    size: 0,
                    stride: 0,
                    selectors: 0,
                };
                for s8 in [0, 1] {
                    let mut vm = machine(s8, &[(0, 1)], &[(1, record.clone())]);
                    let packed: u32 = if s8 == 0 { 0xff } else { value };
                    let want = f32::from(packed.to_le_bytes()[byte]).to_bits();
                    assert_eq!(vm.run(&w)[0], want, "byte {byte}, kind {kind}, s8 {s8}");
                }
            }
        }
    }
}

#[test]
fn numeric_byte_conversions_still_refuse_opaque_image_fields() {
    for (convert, field, bits) in [
        (
            "v_cvt_f32_ubyte3 v4, s2",
            "word 2 (resource flags or reserved bits)",
            "bits 0xc0000000",
        ),
        (
            "v_cvt_f32_ubyte0 v4, s0",
            "word 0 (BASE_ADDRESS)",
            "bits 0x000000ff",
        ),
    ] {
        let p = vs_with(
            &[
                "s_mov_b32 s9, 0",
                "s_load_dwordx8 s[0:7], s[8:9], 0x0",
                convert,
                "exp pos0, v4, v4, v4, v4 done",
            ],
            one_table,
        );
        let (chunk, op) = refused(&p);
        assert_eq!(chunk, 9);
        for text in [field, bits, "table s8+0x0", "s_load_dwordx8 at +"] {
            assert!(op.contains(text), "{op}");
        }
    }
}

#[test]
fn a_raw_scalar_load_sign_extends_its_48_bit_base() {
    // RADV addresses are canonical upper-half ones (0xffff_8001_...): the pair holds the
    // 48-bit form (high dword 0x8001), and the load goes to the sign-extended address.
    // The high dword of the pair is s8 (not a constant, and the low one is no table's).
    let words = translate_words(&[
        "s_mov_b32 s2, 0x1000",
        "s_mov_b32 s3, s8",
        "s_load_dword s4, s[2:3], 0x0",
        "v_mov_b32 v4, s4",
        "exp pos0, v4, v4, v4, v4 done",
    ]);
    for (s8, addr) in [
        (0x8001u32, 0xffff_8001_0000_1000u64),
        (0x7fff, 0x7fff_0000_1000),
        // a stride ORed above the 16 bits is not the address's
        (0x3fff_8001, 0xffff_8001_0000_1000),
    ] {
        let mut vm = machine(s8, &[], &[]);
        vm.mem.insert(addr, 0xbeef_0001);
        assert_eq!(vm.run(&words)[0], 0xbeef_0001, "{s8:#x}: {addr:#x}");
    }
}

/// A waterfall over a whole loaded 8-dword image descriptor: the descriptor is copied to
/// VGPRs, read back by `v_readfirstlane`, and compared with `v_cmp_eq_u64` to pick the lanes
/// that share it. `other` names the VGPR the first pair is compared against.
fn waterfall_image(other: &str) -> ParsedShader {
    let mut lines: Vec<String> = [
        "s_mov_b32 s9, 0",
        "s_load_dwordx8 s[16:23], s[8:9], 0x20",
        "s_movk_i32 s24, 0x400",
        "s_mov_b32 s25, 0xc00000",
        "s_mov_b32 s26, 0x18f00000",
        "s_mov_b32 s27, 0",
        "s_waitcnt lgkmcnt(0)",
    ]
    .iter()
    .chain(&VREGS)
    .map(|l| l.to_string())
    .collect();
    lines.extend(["v_mov_b32 v18, 0", "v_mov_b32 v19, 0"].map(String::from));
    for k in 0..8 {
        lines.push(format!("v_mov_b32 v{}, s{}", 10 + k, 16 + k));
    }
    lines.push("[w64] s_mov_b64 s[44:45], exec".into());
    let start = lines.len();
    for k in 0..8 {
        lines.push(format!("v_readfirstlane_b32 s{}, v{}", 32 + k, 10 + k));
    }
    lines.push(format!("[w64] v_cmp_eq_u64 s[42:43], s[32:33], {other}"));
    for k in 1..4 {
        lines.push(format!(
            "[w64] v_cmp_eq_u64 vcc, s[{}:{}], v[{}:{}]",
            32 + 2 * k,
            33 + 2 * k,
            10 + 2 * k,
            11 + 2 * k
        ));
        lines.push("[w64] s_and_b64 s[42:43], s[42:43], vcc".into());
    }
    lines.push("[w64] s_and_saveexec_b64 s[40:41], s[42:43]".into());
    lines.push(
        "image_sample v[4:7], v[2:3], s[32:39], s[24:27] dmask:0xf dim:SQ_RSRC_IMG_2D".into(),
    );
    lines.push("[w64] s_xor_b64 exec, exec, s[40:41]".into());
    let words: usize = lines[start..].iter().map(|l| encoding(l).len() / 4).sum();
    lines.push(format!("s_cbranch_execnz {}", -(words as i32 + 1)));
    lines.push("[w64] s_mov_b64 exec, s[44:45]".into());
    lines.push("exp mrt0, v4, v5, v6, v7 done".into());
    let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
    ps_tables(&refs)
}

#[test]
fn a_waterfall_over_a_loaded_image_descriptor_reads_none_of_its_bits() {
    let t = translate_full(&waterfall_image("v[10:11]"), None);
    assert!(!t.words.is_empty());
}

#[test]
fn a_compare_with_another_value_still_reads_the_descriptor_bits() {
    let (chunk, op) = refused(&waterfall_image("v[18:19]"));
    assert_eq!(chunk, 9);
    assert!(op.contains("word 0 (BASE_ADDRESS)"), "{op}");
    assert!(op.contains("image operand"), "{op}");
}

/// A waterfall over a loaded 4-dword sampler: its words are copied to VGPRs, read back by
/// `v_readfirstlane` and compared with `v_cmp_eq_u64`. `guarded` copies the words only in a
/// lane branch, so the registers join the copy with an undefined value.
fn waterfall_sampler(guarded: bool) -> ParsedShader {
    waterfall_sampler_with(guarded, false, false)
}

/// `computed` writes numbers in the registers first (so the join has a computed input);
/// `read` reads one of them as a number after the join.
fn waterfall_sampler_with(guarded: bool, computed: bool, read: bool) -> ParsedShader {
    waterfall_sampler_after(guarded, computed, read, &[])
}

/// The copy of the sampler in a lane branch, then another lane branch that builds a new word 0
/// from the sampler's, read as a number after the loop.
fn waterfall_sampler_modified() -> ParsedShader {
    waterfall_sampler_after(
        true,
        true,
        true,
        &[
            "[w64] v_cmp_lt_f32 vcc, 0.5, v2",
            "[w64] s_and_saveexec_b64 s[46:47], vcc",
            "[w64] s_cbranch_execz 1",
            "v_add_f32 v10, v2, v10",
            "[w64] s_or_b64 exec, exec, s[46:47]",
        ],
    )
}

/// `waterfall_sampler_with`, `after` run between the copy and the loop.
fn waterfall_sampler_after(
    guarded: bool,
    computed: bool,
    read: bool,
    after: &[&str],
) -> ParsedShader {
    let mut lines: Vec<String> = [
        "s_mov_b32 s9, 0",
        "s_load_dwordx8 s[16:23], s[8:9], 0x20",
        "s_load_dwordx4 s[24:27], s[8:9], 0x40",
        "s_waitcnt lgkmcnt(0)",
    ]
    .iter()
    .chain(&VREGS)
    .map(|l| l.to_string())
    .collect();
    if computed {
        for k in 0..4 {
            lines.push(format!("v_add_f32 v{}, v2, v3", 10 + k));
        }
    }
    if guarded {
        lines.extend(
            [
                "[w64] v_cmp_lt_f32 vcc, 0.5, v2",
                "[w64] s_and_saveexec_b64 s[46:47], vcc",
                "[w64] s_cbranch_execz 4",
            ]
            .map(String::from),
        );
    }
    for k in 0..4 {
        lines.push(format!("v_mov_b32 v{}, s{}", 10 + k, 24 + k));
    }
    if guarded {
        lines.push("[w64] s_or_b64 exec, exec, s[46:47]".into());
    }
    lines.extend(after.iter().map(|l| l.to_string()));
    lines.push("[w64] s_mov_b64 s[44:45], exec".into());
    let start = lines.len();
    for k in 0..4 {
        lines.push(format!("v_readfirstlane_b32 s{}, v{}", 32 + k, 10 + k));
    }
    lines.push("[w64] v_cmp_eq_u64 s[42:43], s[32:33], v[10:11]".into());
    lines.push("[w64] v_cmp_eq_u64 vcc, s[34:35], v[12:13]".into());
    lines.push("[w64] s_and_b64 s[42:43], s[42:43], vcc".into());
    lines.push("[w64] s_and_saveexec_b64 s[40:41], s[42:43]".into());
    lines.push(
        "image_sample v[4:7], v[2:3], s[16:23], s[32:35] dmask:0xf dim:SQ_RSRC_IMG_2D".into(),
    );
    lines.push("[w64] s_xor_b64 exec, exec, s[40:41]".into());
    let words: usize = lines[start..].iter().map(|l| encoding(l).len() / 4).sum();
    lines.push(format!("s_cbranch_execnz {}", -(words as i32 + 1)));
    lines.push("[w64] s_mov_b64 exec, s[44:45]".into());
    if read {
        lines.push("v_add_f32 v7, v7, v10".into());
    }
    lines.push("exp mrt0, v4, v5, v6, v7 done".into());
    let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
    ps_tables(&refs)
}

#[test]
fn a_waterfall_over_a_loaded_sampler_descriptor_reads_none_of_its_bits() {
    let t = translate_full(&waterfall_sampler(false), None);
    assert!(!t.words.is_empty());
}

#[test]
fn a_waterfall_over_a_sampler_copied_in_a_lane_branch_reads_none_of_its_bits() {
    // the registers join the copy with an undefined value: the sampler is still only compared
    // with its own first-lane read
    let t = translate_full(&waterfall_sampler(true), None);
    assert!(!t.words.is_empty());
}

#[test]
fn a_sampler_joined_with_computed_numbers_indexes_the_null_view_in_their_lanes() {
    // v10..v13 hold numbers, a lane branch replaces them with the sampler's words, and the
    // waterfall after the join only compares them with their own first-lane read
    let t = translate_full(&waterfall_sampler_with(true, true, false), None);
    assert!(!t.words.is_empty());
}

/// Whether the module has the index variable of v10 (an `OpName`).
fn has_shadow(words: &[u32]) -> bool {
    let mut name = b"v10_index".to_vec();
    name.resize((name.len() / 4 + 1) * 4, 0);
    let name: Vec<u32> = name
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    insts(words)
        .iter()
        .any(|(op, o)| *op == 5 && o.get(1..) == Some(name.as_slice()))
}

#[test]
fn a_sampler_joined_with_computed_numbers_that_are_read_as_numbers_has_its_own_index() {
    // v10 keeps the number for the read after the join; the sample takes its index from a
    // variable beside it
    let t = translate_full(&waterfall_sampler_with(true, true, true), None);
    assert!(has_shadow(&t.words));
    // a sampler no number is read from needs none
    let t = translate_full(&waterfall_sampler_with(true, true, false), None);
    assert!(!has_shadow(&t.words));
}

#[test]
fn a_sampler_built_from_a_loaded_one_is_refused() {
    let (chunk, op) = refused(&waterfall_sampler_modified());
    assert_eq!(chunk, 9);
    assert!(op.contains("neither constant nor loaded"), "{op}");
}

/// A vector write whose old value is the copy of a loaded descriptor word. `lane_branch`
/// runs the write under a lane-dependent EXEC (the old value survives in the off lanes).
fn old_descriptor_word(lane_branch: bool) -> ParsedShader {
    let mut lines = TEX_CONST_SAMPLER.to_vec();
    lines.extend(VREGS);
    lines.push("v_mov_b32 v10, s0");
    if lane_branch {
        lines.extend([
            "[w64] v_cmp_lt_f32 vcc, 0.5, v2",
            "[w64] s_and_saveexec_b64 s[40:41], vcc",
        ]);
    }
    lines.push("v_add_f32 v10, v2, v3");
    if lane_branch {
        lines.push("[w64] s_mov_b64 exec, s[40:41]");
    }
    lines.extend([SAMPLE_2D, "exp mrt0, v4, v5, v6, v10 done"]);
    ps_tables(&lines)
}

/// `old_descriptor_word` with a buffer load as the write.
fn old_descriptor_word_buffer_load(lane_branch: bool) -> ParsedShader {
    let mut lines = TEX_CONST_SAMPLER.to_vec();
    lines.push("s_load_dwordx4 s[16:19], s[8:9], 0x40");
    lines.extend(VREGS);
    lines.push("v_mov_b32 v10, s0");
    if lane_branch {
        lines.extend([
            "[w64] v_cmp_lt_f32 vcc, 0.5, v2",
            "[w64] s_and_saveexec_b64 s[40:41], vcc",
        ]);
    }
    lines.push("buffer_load_dword v10, v1, s[16:19], 0 idxen");
    if lane_branch {
        lines.push("[w64] s_mov_b64 exec, s[40:41]");
    }
    lines.extend([SAMPLE_2D, "exp mrt0, v4, v5, v6, v10 done"]);
    ps_tables(&lines)
}

/// Past the limit, a small module's guarded loads take no branch, and no function is called for
/// them (the NVIDIA compiler mixes up the values around such calls); under the limit, or past the
/// size where every branch stays, it is the same as without a limit.
#[test]
fn guarded_loads_past_the_limit_take_no_branch_and_no_call() {
    let p = old_descriptor_word_buffer_load(false);
    let words = |limit: usize, below: usize| {
        let host = Host {
            branched_loads: limit,
            branchless_below_words: below,
            ..Host::default()
        };
        let t = io::translate_stage_on(&p, &[], None, 64, host).unwrap();
        validate(&t.words);
        t.words
    };
    let count = |w: &[u32], op: spirv::Op| {
        let (mut at, mut n) = (5, 0);
        while at < w.len() {
            n += usize::from((w[at] & 0xffff) == op as u32);
            at += (w[at] >> 16) as usize;
        }
        n
    };
    let all = usize::MAX;
    let branched = words(all, all);
    assert_eq!(words(Host::default().branched_loads, all), branched);
    assert_eq!(words(0, branched.len()), branched);
    let out = words(0, all);
    assert!(
        count(&out, spirv::Op::BranchConditional) < count(&branched, spirv::Op::BranchConditional)
    );
    for op in [spirv::Op::Function, spirv::Op::FunctionCall] {
        assert_eq!(count(&out, op), count(&branched, op));
    }
}

#[test]
fn a_buffer_load_replaces_the_old_descriptor_word_in_every_lane() {
    let t = translate_full(&old_descriptor_word_buffer_load(false), None);
    assert!(!t.words.is_empty());
}

#[test]
fn a_buffer_load_a_lane_branch_guards_keeps_the_old_descriptor_word_in_the_off_lanes() {
    let (chunk, op) = refused(&old_descriptor_word_buffer_load(true));
    assert_eq!(chunk, 9);
    assert!(op.contains("word 0 (BASE_ADDRESS)"), "{op}");
}

#[test]
fn an_old_value_no_lane_keeps_does_not_read_a_descriptor_word() {
    let t = translate_full(&old_descriptor_word(false), None);
    assert!(!t.words.is_empty());
}

#[test]
fn an_old_value_a_lane_branch_keeps_still_reads_a_descriptor_word() {
    let (chunk, op) = refused(&old_descriptor_word(true));
    assert_eq!(chunk, 9);
    assert!(op.contains("word 0 (BASE_ADDRESS)"), "{op}");
}

#[test]
fn an_old_value_read_only_in_the_lanes_of_its_write_is_not_numeric() {
    // v10 holds a descriptor word, a guarded write replaces it in its lanes, and the one reader
    // runs under the same EXEC: the word is never read, in any lane.
    let mut lines = TEX_CONST_SAMPLER.to_vec();
    lines.extend(VREGS);
    lines.extend([
        "v_mov_b32 v11, 0",
        "v_mov_b32 v10, s0",
        "[w64] v_cmp_lt_f32 vcc, 0.5, v2",
        "[w64] s_and_saveexec_b64 s[40:41], vcc",
        "v_add_f32 v10, v2, v3",
        "v_mul_f32 v11, v10, v10",
        "[w64] s_mov_b64 exec, s[40:41]",
        SAMPLE_2D,
        "exp mrt0, v4, v5, v6, v11 done",
    ]);
    let t = translate_full(&ps_tables(&lines), None);
    assert!(!t.words.is_empty());
}
