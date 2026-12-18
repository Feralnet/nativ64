//! Execute spilled-user-data loads against a root block with deliberately unmapped
//! metadata: accessing the contiguous logical array as physical memory must fail.
use super::vm::{Vm, PUSH};
use super::*;
use crate::shader::resource::{PointerForm, RootPointer};

const OUTPUT: u64 = 0x4_0000_0000;

fn machine(input: u32, base: u32) -> (Vm, [u32; 62]) {
    let mut vm = Vm {
        out_base: Some(OUTPUT),
        ..Default::default()
    };
    let mut user = std::array::from_fn(|n| 0xa500_0000 | n as u32);
    user[0] = base;
    user[1] = 0x12;
    user[8] = input;
    user[18] = OUTPUT as u32;
    user[19] = (OUTPUT >> 32) as u32;
    for (n, &word) in user.iter().enumerate() {
        let (member, index, at) = if n < 32 {
            (0, n, 4 * n)
        } else {
            (4, n - 32, 520 + 4 * (n - 32))
        };
        vm.root.insert((member, index as u32), u64::from(word));
        vm.mem.insert(PUSH + at as u64, word);
    }
    (vm, user)
}

fn load_name(n: usize) -> &'static str {
    match n {
        1 => "s_load_dword s16, s[0:1], s6",
        2 => "s_load_dwordx2 s[16:17], s[0:1], s6",
        4 => "s_load_dwordx4 s[16:19], s[0:1], s6",
        8 => "s_load_dwordx8 s[16:23], s[0:1], s6",
        16 => "s_load_dwordx16 s[16:31], s[0:1], s6",
        _ => unreachable!(),
    }
}

/// Keep the fixture's opcode and register fields, varying only the signed immediate
/// and whether the SGPR offset is present (125 encodes no SGPR offset).
fn load(n: usize, imm: i32, dynamic: bool) -> Vec<u8> {
    let mut bytes = encoding(load_name(n));
    let second = ((imm as u32) & 0x1f_ffff) | (if dynamic { 6 } else { 125 } << 25);
    bytes[4..8].copy_from_slice(&second.to_le_bytes());
    bytes
}

fn spec() -> CsSpec {
    let mut c = CsSpec::new(16 << 1, [1, 1, 1]);
    c.root_at = 18;
    c
}

fn picks(n: usize) -> [usize; 4] {
    [0, (n - 1).min(1), n / 2, n - 1]
}

fn program(prefix: &[&str], load: &[u8], n: usize) -> ParsedShader {
    program_spec(prefix, load, n, &spec())
}

fn program_spec(prefix: &[&str], load: &[u8], n: usize, spec: &CsSpec) -> ParsedShader {
    let mut bytes = vec![0; 24];
    for line in [
        "s_load_dwordx2 s[12:13], s[0:1], 0x8",
        "s_bitset1_b32 s13, 16",
        "s_mov_b32 s14, -1",
        "s_mov_b32 s15, 0x11014fac",
    ] {
        bytes.extend(encoding(line));
    }
    for line in prefix {
        bytes.extend(encoding(line));
    }
    bytes.extend(load);
    for (k, j) in picks(n).into_iter().enumerate() {
        // VOP1's scalar source and vector destination fields of the fixture.
        let mut mov = encoding("v_mov_b32_e32 v1, s16");
        mov[0] = (16 + j) as u8;
        mov[2] = (2 * (k + 1)) as u8;
        bytes.extend(mov);
    }
    bytes.extend(code(&["buffer_store_dwordx4 v[1:4], off, s[12:15], 0"]));
    cs_program(&bytes, spec)
}

fn check(t: &Translated, input: u32, base: u32, first: usize, n: usize) {
    assert!(!t.memory_addresses);
    let (mut vm, user) = machine(input, base);
    assert_eq!(vm.run(&t.words), picks(n).map(|j| user[first + j]));
}

#[test]
fn constant_offsets_cover_every_spilled_dword_and_all_load_widths() {
    for n in [1, 2, 4, 8, 16] {
        for first in 16..=62 - n {
            let t = translate_full(
                &program(&[], &load(n, 4 * (first - 16) as i32, false), n),
                None,
            );
            check(&t, 0, 0xdead_0000, first, n);
        }
    }
}

#[test]
fn computed_offsets_cross_the_split_and_reach_the_last_dword() {
    for n in [1, 2, 4, 8, 16] {
        let mask = if n == 16 { 15 } else { 31 };
        let prefix = [
            if mask == 15 {
                "s_and_b32 s6, s8, 15"
            } else {
                "s_and_b32 s6, s8, 31"
            },
            "s_lshl_b32 s6, s6, 2",
        ];
        let t = translate_full(&program(&prefix, &load(n, 0, true), n), None);
        for input in [0, 1, 15, 16, 31, 63, u32::MAX] {
            check(&t, input, 0xdead_0000, 16 + (input & mask) as usize, n);
        }
        let imm = 4 * (62 - 16 - n - 3) as i32;
        let t = translate_full(
            &program(
                &["s_and_b32 s6, s8, 3", "s_lshl_b32 s6, s6, 2"],
                &load(n, imm, true),
                n,
            ),
            None,
        );
        for input in 0..4 {
            check(&t, input, 0xdead_0000, 62 - n - 3 + input as usize, n);
        }
    }
}

#[test]
fn each_address_component_discards_its_own_alignment_bits() {
    let t = translate_full(
        &program(
            &["s_add_u32 s0, s0, 1", "s_and_b32 s6, s8, 31"],
            &load(1, 7, true),
            1,
        ),
        None,
    );
    for input in [0, 1, 2, 3, 7, 31, u32::MAX] {
        check(&t, input, 0xffff_fffc, 17 + ((input & 31) / 4) as usize, 1);
    }
    let t = translate_full(
        &program(
            &["s_mov_b64 s[2:3], s[0:1]", "s_and_b32 s3, s1, 0xff"],
            &encoding("s_load_dword s16, s[2:3], 0xb4"),
            1,
        ),
        None,
    );
    check(&t, 0, 0xdead_0000, 61, 1);
    let t = translate_full(
        &program(&["s_and_b32 s0, s0, -4"], &load(1, 180, false), 1),
        None,
    );
    check(&t, 0, 0xdead_0000, 61, 1);
    let t = translate_full(
        &program(
            &["s_and_b32 s6, s8, 31", "s_add_u32 s6, s6, 4"],
            &load(4, -4, true),
            4,
        ),
        None,
    );
    for input in [0, 1, 3, 7, 31, u32::MAX] {
        check(&t, input, 0xdead_0000, 16 + ((input & 31) / 4) as usize, 4);
    }
}

#[test]
fn derived_addresses_preserve_the_low_half_carry() {
    let t = translate_full(
        &program(
            &[
                "s_and_b32 s6, s8, 31",
                "s_lshl_b32 s6, s6, 2",
                "s_add_u32 s0, s0, s6",
                "s_addc_u32 s1, s1, 0",
            ],
            &load(4, 0, false),
            4,
        ),
        None,
    );
    for base in [0x1000, 0xffff_fffc] {
        for input in [0, 1, 15, 16, 31, u32::MAX] {
            check(&t, input, base, 16 + (input & 31) as usize, 4);
        }
    }
}

#[test]
fn a_fixed_spilled_table_word_preserves_its_descriptor_provenance() {
    let mut c = spec();
    c.table = Some(20);
    let mut read = encoding("s_load_dwordx2 s[8:9], s[2:3], s9");
    // Load the table's user dwords 20/21 through the spill address s[0:1].
    read[0] = 0;
    read[4..8].copy_from_slice(&(16u32 | (125 << 25)).to_le_bytes());
    read.extend(encoding("s_mov_b32 s9, 0"));
    read.extend(encoding("s_load_dwordx4 s[4:7], s[8:9], 0x0"));
    read.extend(encoding("s_buffer_load_dword s16, s[4:7], 0x10"));
    let t = translate_full(&program_spec(&[], &read, 1, &c), None);
    assert!(!t.memory_addresses);
    let (mut vm, _) = machine(0, 0xdead_0000);
    let (table, views, data) = (0x2_0000_0000u64, 0x3_0000_0000u64, 0x5_0000_0000u64);
    vm.root.insert((0, 20), 0x1234);
    vm.root.insert((0, 21), 0);
    vm.root.insert((1, 20), table);
    vm.root.insert((2, 0), views);
    vm.root.insert((3, 20), 0x100);
    vm.mem.insert(table, crate::d3d12::descriptor::VIEW_TAG);
    vm.mem.insert(table + 4, 3);
    for (j, word) in [1, 0, data as u32, (data >> 32) as u32, 64, 0, 0, 0]
        .into_iter()
        .enumerate()
    {
        vm.mem.insert(views + 3 * 32 + 4 * j as u64, word);
    }
    vm.mem.insert(data + 16, 0x1234_5678);
    assert_eq!(vm.run(&t.words), [0x1234_5678; 4]);
}

#[test]
fn spilled_table_words_also_have_their_exact_numeric_value() {
    let mut c = spec();
    c.table = Some(20);
    let t = translate_full(&program_spec(&[], &load(1, 16, false), 1, &c), None);
    check(&t, 0, 0xdead_0000, 20, 1);
    let t = translate_full(
        &program_spec(
            &["s_and_b32 s6, s8, 3", "s_lshl_b32 s6, s6, 2"],
            &load(4, 16, true),
            4,
            &c,
        ),
        None,
    );
    for input in 0..4 {
        check(&t, input, 0xdead_0000, 20 + input as usize, 4);
    }
}

#[test]
fn only_proven_complete_ranges_are_read_from_the_root_block() {
    for (prefix, n, imm, dynamic) in [
        (vec![], 1, 184, false),
        (vec![], 2, 180, false),
        (vec![], 4, 172, false),
        (vec![], 8, 156, false),
        (vec![], 16, 124, false),
        (vec!["s_mov_b32 s6, s8"], 1, 0, true),
        (
            vec!["s_and_b32 s6, s8, 31", "s_lshl_b32 s6, s6, 2"],
            16,
            0,
            true,
        ),
        (vec!["s_and_b32 s6, s8, 31"], 1, -4, true),
        (
            vec!["s_add_u32 s0, s0, 4", "s_addc_u32 s1, s1, 0"],
            1,
            -4,
            false,
        ),
        // This SGPR offset is unsigned, not -4.
        (vec!["s_mov_b32 s6, -4"], 1, 4, true),
        // A missing carry may wrap the low half far outside the root block.
        (vec!["s_add_u32 s0, s0, 4"], 1, 0, false),
        (vec!["s_and_b32 s1, s1, 0"], 1, 0, false),
    ] {
        let p = program(&prefix, &load(n, imm, dynamic), n);
        let (_, reason) = refused(&p);
        assert!(reason.contains("root block"), "{reason}");
    }
}

/// Where the backend puts the translation of a title pointer held in root constants.
const POINTEE: u64 = 0x6_0000_0000;

/// Eight root constants at user dword 16.
fn constants() -> CsSpec {
    let mut c = spec();
    c.root_at = 16;
    c.constants = Some(8);
    c
}

fn pointer_program(prefix: &[&str], load: &str, n: usize) -> ParsedShader {
    let mut c = Vec::new();
    // a one-dword load leaves s17..s19: give the store something to read
    let fill: &[&str] = if n == 1 {
        &["s_mov_b32 s17, 7", "s_mov_b32 s18, 8", "s_mov_b32 s19, 9"]
    } else {
        &[]
    };
    c.extend(fill);
    c.extend(prefix);
    program_spec(&c, &encoding(load), 4, &constants())
}

/// Runs with the pointee mapped only at its device address: reading through the title
/// address the constants hold would hit unmapped memory.
fn run_pointer(t: &Translated, dword: u32, title: &[(usize, u32)], at: u64) -> [u32; 4] {
    let (mut vm, _) = machine(0, 0xdead_0000);
    for &(n, v) in title {
        vm.root.insert((0, n as u32), u64::from(v));
        vm.mem.insert(PUSH + 4 * n as u64, v);
    }
    vm.root.insert((1, dword), POINTEE);
    for j in 0..4 {
        vm.mem.insert(POINTEE + at + 4 * j, 0x1000 + j as u32);
    }
    vm.run(&t.words)
}

#[test]
fn a_pointer_pair_in_root_constants_is_read_through_its_translation() {
    let t = translate_full(
        &pointer_program(
            &["s_load_dwordx2 s[6:7], s[0:1], 0x10"],
            "s_load_dwordx4 s[16:19], s[6:7], 0x10",
            4,
        ),
        None,
    );
    assert!(!t.memory_addresses);
    assert_eq!(
        t.pointers,
        [RootPointer {
            dword: 20,
            form: PointerForm::Pair,
            len: 0x20,
        }]
    );
    assert_eq!(
        run_pointer(&t, 20, &[(20, 0x4567_8000), (21, 0x12)], 0x10),
        [0x1000, 0x1001, 0x1002, 0x1003]
    );
}

#[test]
fn a_page_number_in_a_root_constant_is_read_through_its_translation() {
    let t = translate_full(
        &pointer_program(
            &[
                "s_load_dword s7, s[0:1], 0x4",
                "s_mov_b32 s8, s7",
                "s_mov_b32 s9, 0",
                "s_lshl_b64 s[8:9], s[8:9], 8",
                "s_or_b32 s8, s8, 12",
            ],
            "s_load_dword s16, s[8:9], null",
            1,
        ),
        None,
    );
    assert!(!t.memory_addresses);
    assert_eq!(
        t.pointers,
        [RootPointer {
            dword: 17,
            form: PointerForm::Page(12),
            len: 4,
        }]
    );
    assert_eq!(
        run_pointer(&t, 17, &[(17, 0x0012_3456)], 0),
        [0x1000, 7, 8, 9]
    );
}

#[test]
fn other_addresses_made_from_spilled_words_stay_refused() {
    let pair = "s_load_dwordx2 s[6:7], s[0:1], 0x10";
    for (prefix, load) in [
        // the pointer was changed after it was read
        (
            vec![pair, "s_add_u32 s6, s6, 4"],
            "s_load_dwordx4 s[16:19], s[6:7], 0x10",
        ),
        // the halves are not neighbours
        (
            vec![
                "s_load_dword s6, s[0:1], 0x10",
                "s_load_dword s7, s[0:1], 0x18",
            ],
            "s_load_dwordx4 s[16:19], s[6:7], 0x10",
        ),
        // user dword 32 has no table base slot
        (
            vec!["s_load_dwordx2 s[6:7], s[0:1], 0x40"],
            "s_load_dwordx4 s[16:19], s[6:7], 0x10",
        ),
        // a run-time offset leaves the extent unknown
        (vec![pair], "s_load_dwordx4 s[16:19], s[6:7], s9"),
        // not the 256-byte page form
        (
            vec![
                "s_load_dword s7, s[0:1], 0x4",
                "s_mov_b32 s8, s7",
                "s_mov_b32 s9, 0",
                "s_lshl_b64 s[8:9], s[8:9], 4",
                "s_or_b32 s8, s8, 12",
            ],
            "s_load_dword s16, s[8:9], null",
        ),
        (
            vec![
                "s_load_dword s7, s[0:1], 0x4",
                "s_mov_b32 s8, s7",
                "s_mov_b32 s9, 0",
                "s_lshl_b64 s[8:9], s[8:9], 8",
                "s_or_b32 s8, s8, 0x100",
            ],
            "s_load_dword s16, s[8:9], null",
        ),
    ] {
        let n = if load.starts_with("s_load_dword s16") {
            1
        } else {
            4
        };
        let (_, reason) = refused(&pointer_program(&prefix, load, n));
        assert!(reason.contains("root block"), "{reason}");
    }
    // the same pair outside a constants row: a root descriptor there is not a title pointer
    let mut c = spec();
    c.root_at = 20;
    let p = program_spec(
        &[pair],
        &encoding("s_load_dwordx4 s[16:19], s[6:7], 0x10"),
        4,
        &c,
    );
    let (_, reason) = refused(&p);
    assert!(reason.contains("root block"), "{reason}");
}

/// A program address indexed by a spilled word is the program's own constant data, not an
/// address in the user data.
#[test]
fn constant_data_indexed_by_a_spilled_word_is_not_a_user_data_address() {
    let mut bytes = vec![0; 24];
    for line in [
        "s_load_dwordx2 s[12:13], s[0:1], 0x8",
        "s_bitset1_b32 s13, 16",
        "s_mov_b32 s14, -1",
        "s_mov_b32 s15, 0x11014fac",
        "s_load_dword s9, s[0:1], 0x10",
        "s_and_b32 s9, s9, 12",
    ] {
        bytes.extend(encoding(line));
    }
    bytes.extend(encoding("s_getpc_b64 s[6:7]"));
    let base = bytes.len();
    for line in [
        "s_add_u32 s6, s6, 0x100",
        "s_addc_u32 s7, s7, 0",
        "s_add_u32 s6, s6, s9",
        "s_addc_u32 s7, s7, 0",
        "s_load_dword s16, s[6:7], null",
        "s_mov_b32 s17, 7",
        "s_mov_b32 s18, 8",
        "s_mov_b32 s19, 9",
    ] {
        bytes.extend(encoding(line));
    }
    for (k, j) in picks(4).into_iter().enumerate() {
        let mut mov = encoding("v_mov_b32_e32 v1, s16");
        mov[0] = (16 + j) as u8;
        mov[2] = (2 * (k + 1)) as u8;
        bytes.extend(mov);
    }
    bytes.extend(code(&["buffer_store_dwordx4 v[1:4], off, s[12:15], 0"]));
    assert!(bytes.len() <= base + 0x100);
    bytes.resize(base + 0x100, 0);
    for k in 0..4u32 {
        bytes.extend((0x8000_0000 | k).to_le_bytes());
    }
    // the values read are the `pc_relative_*` tests' subject: here the translation must exist
    let t = translate_full(&cs_program(&bytes, &spec()), None);
    assert!(!t.memory_addresses && t.pointers.is_empty());
}
