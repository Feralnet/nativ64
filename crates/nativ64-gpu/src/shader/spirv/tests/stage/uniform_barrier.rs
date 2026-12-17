use super::*;

/// A wave64 program of 128 lanes (two console waves, four host subgroups of 32): every lane
/// writes `100 + lane` to its LDS slot, waits at a barrier, then reads slot 0 at an address all
/// lanes share and stores `v_readfirstlane` of it. `dirty` writes LDS dword `lane` after the
/// barrier (lane 0's write reaches the read), which the read can no longer be proved free of;
/// `partial` runs the read for lanes 6.. only, in a branch that skips it when no lane is left.
fn lds_first_lane(dirty: bool, partial: bool) -> ParsedShader {
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "v_lshlrev_b32 v1, 2, v0",
        "v_add_nc_u32 v2, 100, v0",
        "ds_write_b32 v1, v2",
        "s_waitcnt lgkmcnt(0)",
        "s_barrier",
    ]);
    if dirty {
        lines.push("ds_write_b32 v1, v2");
    }
    lines.push("v_mov_b32 v4, 0x11");
    if partial {
        lines.extend([
            "[w64] v_cmp_lt_u32 vcc, 5, v0",
            "[w64] s_and_saveexec_b64 s[10:11], vcc",
            // a real branch: the read sits in divergent control flow, where nothing can exchange
            "s_cbranch_execz 6",
        ]);
    }
    lines.extend([
        "v_mov_b32 v6, 0",
        "ds_read_b32 v3, v6",
        "s_waitcnt lgkmcnt(0)",
        "[w64] v_readfirstlane_b32 s5, v3",
        "v_mov_b32 v4, s5",
    ]);
    if partial {
        lines.push("[w64] s_mov_b64 exec, s[10:11]");
    }
    lines.push("buffer_store_dword v4, v1, s[12:15], 0 offen");
    let mut c = CsSpec::new(4 << 1, [128, 1, 1]);
    c.lds = 1024;
    cs_blob(&lines, &c)
}

#[test]
fn first_lane_of_a_barrier_ordered_lds_read_is_a_copy_in_every_wave_and_half() {
    // Without a write since the barrier, the read gives all 64 lanes one value, so the first
    // active lane needs no exchange even where EXEC is partial (no exchange is possible
    // there): the lanes left out keep another value, but only the lanes that read do use
    // the copy.
    for (partial, sg) in [(false, 32), (false, 64), (true, 32), (true, 64)] {
        let p = lds_first_lane(false, partial);
        let t = io::translate_stage(&p, &[], None, sg).unwrap();
        validate(&t.words);
        let Some(g) = device() else { continue };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (out, _) = g
            .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 128)
            .unwrap();
        for (lane, v) in out.iter().enumerate() {
            let want = if partial && lane < 6 { 0x11 } else { 100 };
            assert_eq!(*v, want, "partial {partial}, subgroup {sg}, lane {lane}");
        }
    }
}

#[test]
fn first_lane_after_an_lds_write_keeps_its_exchange_or_refusal() {
    // A write since the barrier can race with the halves' reads: the read is not a copy.
    // Under full EXEC the workgroup exchange still gives the console value ...
    let p = lds_first_lane(true, false);
    let t = io::translate_stage(&p, &[], None, 32).unwrap();
    validate(&t.words);
    if let Some(g) = device() {
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (out, _) = g
            .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 128)
            .unwrap();
        assert!(out.iter().all(|&v| v == 100), "{out:?}");
    }
    // ... and under partial EXEC nothing can exchange, so the program is refused.
    let p = lds_first_lane(true, true);
    let e = io::translate_stage(&p, &[], None, 32).unwrap_err();
    assert!(format!("{e:?}").contains("first active lane"), "{e:?}");
}

/// Control barriers of a module: the program's own and those of the half exchanges.
fn control_barriers(words: &[u32]) -> usize {
    insts(words).iter().filter(|(op, _)| *op == 224).count()
}

#[test]
fn first_lane_of_a_workgroup_uniform_lds_read_needs_no_exchange() {
    // The clean read is a copy: the exchange of the halves, which the read after a write
    // would need, adds its barriers to the program's own one.
    let clean = io::translate_stage(&lds_first_lane(false, false), &[], None, 32).unwrap();
    validate(&clean.words);
    let dirty = io::translate_stage(&lds_first_lane(true, false), &[], None, 32).unwrap();
    assert_eq!(control_barriers(&clean.words), 1);
    assert!(control_barriers(&dirty.words) > 1);
}

/// One lane writes LDS dword 0, all meet at a barrier and read it at `addr` (a VGPR setup
/// line), under partial EXEC for lanes 6.. where no exchange is possible; the first lane's
/// value is stored. `after` sets the read's register to 5 beforehand and moves the first
/// lane's value to every lane after EXEC is restored.
fn lds_first_lane_partial(addr: &'static str, after: bool) -> ParsedShader {
    let mut lines = CS_BUFFER.to_vec();
    if after {
        lines.push("v_mov_b32 v3, 5");
    }
    lines.extend([
        "v_lshlrev_b32 v1, 2, v0",
        "v_mov_b32 v7, 0",
        "v_cmp_eq_u32 vcc, 0, v0",
        "s_and_saveexec_b64 s[10:11], vcc",
        "v_mov_b32 v2, 77",
        "ds_write_b32 v7, v2",
        "s_mov_b64 exec, s[10:11]",
        "s_waitcnt lgkmcnt(0)",
        "s_barrier",
        "v_mov_b32 v4, 0x11",
        "[w64] v_cmp_lt_u32 vcc, 5, v0",
        "[w64] s_and_saveexec_b64 s[10:11], vcc",
        if after {
            "s_cbranch_execz 5"
        } else {
            "s_cbranch_execz 6"
        },
        addr,
        "ds_read_b32 v3, v6",
        "s_waitcnt lgkmcnt(0)",
        "[w64] v_readfirstlane_b32 s5, v3",
    ]);
    let tail = ["v_mov_b32 v4, s5", "[w64] s_mov_b64 exec, s[10:11]"];
    if after {
        lines.extend(tail.iter().rev().copied());
    } else {
        lines.extend(tail);
    }
    lines.push("buffer_store_dword v4, v1, s[12:15], 0 offen");
    let mut c = CsSpec::new(4 << 1, [128, 1, 1]);
    c.lds = 1024;
    cs_blob(&lines, &c)
}

#[test]
fn first_lane_of_a_lane_dependent_lds_read_stays_refused_under_partial_exec() {
    let e = io::translate_stage(
        &lds_first_lane_partial("v_lshlrev_b32 v6, 2, v0", false),
        &[],
        None,
        32,
    )
    .unwrap_err();
    assert!(format!("{e:?}").contains("first active lane"), "{e:?}");
    // the same read at one address is a copy that needs no exchange
    let p = lds_first_lane_partial("v_mov_b32 v6, 0", false);
    let t = io::translate_stage(&p, &[], None, 32).unwrap();
    validate(&t.words);
}

#[test]
fn first_lane_of_a_uniform_read_under_partial_exec_is_not_a_copy() {
    // Lanes 0..6 keep v3 = 5 while the others read 77; the console moves the first active
    // lane's 77 to every lane after EXEC is restored, where a copy would give lanes 0..6 their
    // own 5 (or nothing, past the branch's join). Refused on 32-lane subgroups, a first-lane
    // read on 64.
    let p = lds_first_lane_partial("v_mov_b32 v6, 0", true);
    let e = io::translate_stage(&p, &[], None, 32).unwrap_err();
    assert!(format!("{e:?}").contains("first active lane"), "{e:?}");
    let t = io::translate_stage(&p, &[], None, 64).unwrap();
    validate(&t.words);
    let Some(g) = device() else { return };
    let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (out, _) = g
        .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 128)
        .unwrap();
    assert!(out.iter().all(|&v| v == 77), "{out:?}");
}

#[test]
fn a_uniform_address_copied_by_a_64_bit_move_keeps_the_flow_uniform() {
    // A branch on a dword of a pair copied by `s_mov_b64` is workgroup-uniform: the barrier
    // under it is reached by every wave, and the first lane of the clean LDS read after it
    // needs no exchange.
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "s_mov_b64 s[8:9], s[2:3]",
        "v_lshlrev_b32 v1, 2, v0",
        "v_add_nc_u32 v2, 100, v0",
        "ds_write_b32 v1, v2",
        "s_waitcnt lgkmcnt(0)",
        "v_mov_b32 v4, 0x11",
        "s_cmp_eq_u32 s8, 0",
        "[w64] s_cselect_b64 s[10:11], exec, 0",
        "[w64] s_and_b64 vcc, exec, s[10:11]",
        "s_cbranch_vccz 7",
        "s_barrier",
        "v_mov_b32 v6, 0",
        "ds_read_b32 v3, v6",
        "s_waitcnt lgkmcnt(0)",
        "[w64] v_readfirstlane_b32 s5, v3",
        "v_mov_b32 v4, s5",
        "buffer_store_dword v4, v1, s[12:15], 0 offen",
    ]);
    let mut c = CsSpec::new(4 << 1, [128, 1, 1]);
    c.lds = 1024;
    let t = io::translate_stage(&cs_blob(&lines, &c), &[], None, 32).unwrap();
    validate(&t.words);
}

/// A 128-lane program with a barrier inside a branch on `cond` (lines that set VCC); the
/// branch skips the wait and the barrier. Every lane then reads its neighbour's LDS slot.
fn barrier_in_branch(cond: &[&str]) -> ParsedShader {
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "v_lshlrev_b32 v1, 2, v0",
        "ds_write_b32 v1, v0",
        "s_waitcnt lgkmcnt(0)",
    ]);
    lines.extend_from_slice(cond);
    lines.extend([
        "s_cbranch_vccz 2",
        "s_waitcnt lgkmcnt(0)",
        "s_barrier",
        "v_add_nc_u32 v2, 1, v0",
        "v_and_b32 v2, 127, v2",
        "v_lshlrev_b32 v2, 2, v2",
        "ds_read_b32 v3, v2",
        "s_waitcnt lgkmcnt(0)",
        "buffer_store_dword v3, v1, s[12:15], 0 offen",
    ]);
    let mut c = CsSpec::new(4 << 1, [128, 1, 1]);
    c.lds = 512;
    cs_blob(&lines, &c)
}

#[test]
fn barrier_under_a_branch_on_user_data_is_reached_by_every_wave() {
    // The test is a scalar compare of user dword 2, the same in every invocation.
    let p = barrier_in_branch(&[
        "s_cmp_eq_u32 s2, 0",
        "[w64] s_cselect_b64 s[8:9], exec, 0",
        "[w64] s_and_b64 vcc, exec, s[8:9]",
    ]);
    let t = io::translate_stage(&p, &[], None, 32).unwrap();
    validate(&t.words);
    let Some(g) = device() else { return };
    let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (out, _) = g
        .run_stage(&t.words, [1, 1, 1], &[(2, 0)], &[], &[], 128)
        .unwrap();
    for (lane, v) in out.iter().enumerate() {
        assert_eq!(*v, (lane as u32 + 1) % 128, "lane {lane}");
    }
}

#[test]
fn barrier_under_a_branch_on_the_lane_is_refused() {
    // Lanes 0..=31 skip the barrier the others wait at.
    let p = barrier_in_branch(&["[w64] v_cmp_lt_u32 vcc, 31, v0"]);
    let e = io::translate_stage(&p, &[], None, 32).unwrap_err();
    assert!(format!("{e:?}").contains("s_barrier"), "{e:?}");
}

#[test]
fn first_lane_of_an_lds_read_that_a_later_write_can_reach_keeps_its_exchange() {
    // One console wave reads slot 0 and then writes it, in program order: all 64 lanes read the
    // old value. A host half that runs after the other would read the new one, so the read is
    // not a copy and the exchange keeps the console value.
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "v_lshlrev_b32 v1, 2, v0",
        "v_add_nc_u32 v2, 100, v0",
        "ds_write_b32 v1, v2",
        "s_waitcnt lgkmcnt(0)",
        "s_barrier",
        "v_mov_b32 v6, 0",
        "ds_read_b32 v3, v6",
        "s_waitcnt lgkmcnt(0)",
        "v_add_nc_u32 v4, 1, v3",
        "ds_write_b32 v6, v4",
        "[w64] v_readfirstlane_b32 s5, v3",
        "v_mov_b32 v4, s5",
        "buffer_store_dword v4, v1, s[12:15], 0 offen",
    ]);
    let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
    c.lds = 1024;
    let p = cs_blob(&lines, &c);
    let t = io::translate_stage(&p, &[], None, 32).unwrap();
    validate(&t.words);
    let Some(g) = device() else { return };
    let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 64).unwrap();
    assert!(out.iter().all(|&v| v == 100), "{out:?}");
}

#[test]
fn barrier_under_a_branch_on_an_lds_read_a_later_write_can_reach_is_refused() {
    let p = barrier_in_branch(&[
        "s_barrier",
        "v_mov_b32 v6, 0",
        "ds_read_b32 v5, v6",
        "s_waitcnt lgkmcnt(0)",
        "v_add_nc_u32 v7, 1, v5",
        "ds_write_b32 v6, v7",
        "[w64] v_readfirstlane_b32 s5, v5",
        "s_cmp_eq_u32 s5, 0",
        "[w64] s_cselect_b64 s[8:9], exec, 0",
        "[w64] s_and_b64 vcc, exec, s[8:9]",
    ]);
    let e = io::translate_stage(&p, &[], None, 32).unwrap_err();
    assert!(format!("{e:?}").contains("s_barrier"), "{e:?}");
}

/// A 128-lane program that ORs a flag into LDS dword 0, reads it back after a barrier, and
/// branches on the value (a lane-wise compare of a value every lane read at one address).
/// The branch's region writes `12 * lane + offset` and waits at a barrier, as a workgroup
/// reduction does after its early-out test. Every lane stores the flag.
fn barrier_after_an_lds_flag(offset: u32, scale: u32) -> ParsedShader {
    let write = match offset {
        0 => "ds_write_b32 v4, v2".to_string(),
        o => format!("ds_write_b32 v4, v2 offset:{o}"),
    };
    let mul = match scale {
        0..=64 => format!("v_mul_u32_u24 v4, {scale}, v0"),
        s => format!("v_mul_u32_u24 v4, {s:#x}, v0"),
    };
    // the region's dwords: the multiply (with its literal past 64), the write, wait, barrier
    let skip = if scale > 64 {
        "s_cbranch_vccnz 6"
    } else {
        "s_cbranch_vccnz 5"
    };
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "v_mov_b32 v1, 0",
        "v_mov_b32 v2, 1",
        "ds_write_b32 v1, v1",
        "s_waitcnt lgkmcnt(0)",
        "s_barrier",
        "ds_or_b32 v1, v2",
        "s_waitcnt lgkmcnt(0)",
        "s_barrier",
        "ds_read_b32 v3, v1",
        "s_waitcnt lgkmcnt(0)",
        "[w64] v_cmp_eq_u32 vcc, 0, v3",
        skip,
        &mul,
        &write,
        "s_waitcnt lgkmcnt(0)",
        "s_barrier",
        "v_lshlrev_b32 v5, 2, v0",
        "buffer_store_dword v3, v5, s[12:15], 0 offen",
    ]);
    let mut c = CsSpec::new(4 << 1, [128, 1, 1]);
    c.lds = 2048;
    cs_blob(&lines, &c)
}

#[test]
fn barrier_under_a_branch_on_an_lds_flag_no_later_write_reaches_is_reached_by_every_wave() {
    // The region's writes start at dword 1 for every lane (thread ids < 128): the flag's
    // dword is never written between the barriers, so every lane reads one value.
    let p = barrier_after_an_lds_flag(4, 12);
    let t = io::translate_stage(&p, &[], None, 32).unwrap();
    validate(&t.words);
    let Some(g) = device() else { return };
    let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (out, _) = g
        .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 128)
        .unwrap();
    assert!(out.iter().all(|&v| v == 1), "{out:?}");
}

#[test]
fn barrier_under_a_branch_on_an_lds_flag_a_region_write_can_reach_is_refused() {
    // Lane 0 writes the flag's dword (no offset); a 24-bit multiply by an operand past 24
    // bits gives the address no bound: neither write is proved apart from the read.
    for (offset, scale) in [(0, 12), (4, 0x0100_0000)] {
        let p = barrier_after_an_lds_flag(offset, scale);
        let e = io::translate_stage(&p, &[], None, 32).unwrap_err();
        assert!(
            format!("{e:?}").contains("s_barrier"),
            "{offset} {scale}: {e:?}"
        );
    }
}

/// A 128-lane program with a barrier inside a branch on a flag read from the buffer of table
/// slot 0x20 at an address every lane holds. `alias` also writes the flag's slot; the
/// output buffer is another slot.
fn barrier_after_a_buffer_flag(alias: bool) -> ParsedShader {
    let mut lines = vec![
        "s_mov_b32 s5, 0",
        "s_load_dwordx4 s[8:11], s[4:5], 0x20",
        "s_load_dwordx4 s[12:15], s[4:5], 0x0",
        "s_waitcnt lgkmcnt(0)",
        "v_mov_b32 v6, 0",
        "v_lshlrev_b32 v1, 2, v0",
        "ds_write_b32 v1, v0",
        "buffer_load_dword v2, v6, s[8:11], 0 offen",
        "s_waitcnt vmcnt(0) lgkmcnt(0)",
    ];
    if alias {
        lines.push("buffer_store_dword v0, v1, s[8:11], 0 offen");
    }
    lines.extend([
        "[w64] v_cmp_eq_u32 vcc, 0, v2",
        "s_cbranch_vccnz 2",
        "s_waitcnt lgkmcnt(0)",
        "s_barrier",
        "v_add_nc_u32 v3, 1, v0",
        "v_and_b32 v3, 127, v3",
        "v_lshlrev_b32 v3, 2, v3",
        "ds_read_b32 v4, v3",
        "s_waitcnt lgkmcnt(0)",
        "buffer_store_dword v4, v1, s[12:15], 0 offen",
    ]);
    let mut c = CsSpec::new(6 << 1, [128, 1, 1]);
    c.table = Some(4);
    c.lds = 512;
    cs_blob(&lines, &c)
}

#[test]
fn barrier_under_a_branch_on_a_buffer_nothing_writes_is_reached_by_every_wave() {
    // The flag's slot is never stored through: every lane loads one value from it, so no
    // wave skips the barrier alone.
    let t = io::translate_stage(&barrier_after_a_buffer_flag(false), &[], None, 32).unwrap();
    validate(&t.words);
}

#[test]
fn barrier_under_a_branch_on_a_buffer_the_program_writes_is_refused() {
    // The program also stores through the flag's slot: another group's write can land
    // between two waves' loads, so the waves may disagree.
    let e = io::translate_stage(&barrier_after_a_buffer_flag(true), &[], None, 32).unwrap_err();
    assert!(format!("{e:?}").contains("s_barrier"), "{e:?}");
}

/// A 128-lane wave64 program with a first-lane read of a flag loaded from the buffer of table
/// slot 0x20 at one address, under the partial EXEC of lanes below 100, and a scalar branch on
/// the copy inside that region. Lanes in the region store 9 (or 7 when the flag is zero).
/// `alias` first writes the flag's slot.
fn first_lane_of_a_buffer_flag(alias: bool) -> ParsedShader {
    let mut lines = vec![
        "s_mov_b32 s5, 0",
        "s_load_dwordx4 s[8:11], s[4:5], 0x20",
        "s_load_dwordx4 s[12:15], s[4:5], 0x0",
        "s_waitcnt lgkmcnt(0)",
        "v_mov_b32 v6, 0",
        "v_lshlrev_b32 v1, 2, v0",
        "v_mov_b32 v4, 7",
    ];
    lines.extend([
        "[w64] v_cmp_gt_u32 vcc, 100, v0",
        "[w64] s_and_saveexec_b64 s[16:17], vcc",
        "s_cbranch_execz 7",
    ]);
    if alias {
        // a store through the flag's slot ahead of the load, in its block
        let last = lines.len() - 1;
        lines[last] = "s_cbranch_execz 9";
        lines.push("buffer_store_dword v0, v1, s[8:11], 0 offen");
    }
    lines.extend([
        "buffer_load_dword v5, v6, s[8:11], 0 offen",
        "s_waitcnt vmcnt(0)",
        "[w64] v_readfirstlane_b32 s18, v5",
        "s_cmp_eq_u32 s18, 0",
        "s_cbranch_scc1 1",
        "v_mov_b32 v4, 9",
        "[w64] s_mov_b64 exec, s[16:17]",
    ]);
    lines.push("buffer_store_dword v4, v1, s[12:15], 0 offen");
    let mut c = CsSpec::new(6 << 1, [128, 1, 1]);
    c.table = Some(4);
    cs_blob(&lines, &c)
}

#[test]
fn first_lane_of_a_buffer_flag_under_partial_exec_is_a_copy_for_a_branch_in_its_region() {
    // Every lane that loads the flag holds one value, so the first active lane's read is each
    // active lane's own copy; the scalar branch on it runs only for lanes of the region.
    let t = io::translate_stage(&first_lane_of_a_buffer_flag(false), &[], None, 32).unwrap();
    validate(&t.words);
}

#[test]
fn first_lane_of_a_buffer_flag_the_program_writes_stays_refused() {
    let e = io::translate_stage(&first_lane_of_a_buffer_flag(true), &[], None, 32).unwrap_err();
    assert!(format!("{e:?}").contains("first active lane"), "{e:?}");
}

/// One console wave (64 lanes, no `s_barrier`): every lane writes `100 + lane` to its shared
/// memory cell, then reads the cell of lane `63 - lane`. With `nested` the read sits in a
/// branch taken lane by lane, after a first read every lane runs.
fn one_wave_lds_mirror(nested: bool) -> ParsedShader {
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "v_lshlrev_b32 v1, 2, v0",
        "v_add_nc_u32 v2, 100, v0",
        "v_sub_nc_u32 v3, 63, v0",
        "v_lshlrev_b32 v3, 2, v3",
        "ds_write_b32 v1, v2",
        "ds_read_b32 v4, v3",
        "s_waitcnt lgkmcnt(0)",
    ]);
    if nested {
        lines.extend([
            "[w64] v_cmp_lt_u32 vcc, 5, v0",
            "[w64] s_and_saveexec_b64 s[10:11], vcc",
            "s_cbranch_execz 3",
            "ds_read_b32 v4, v3",
            "s_waitcnt lgkmcnt(0)",
            "[w64] s_mov_b64 exec, s[10:11]",
        ]);
    }
    lines.push("buffer_store_dword v4, v1, s[12:15], 0 offen");
    let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
    c.lds = 256;
    cs_blob(&lines, &c)
}

#[test]
fn a_console_wave_split_in_two_meets_between_its_lds_write_and_read() {
    // The console's 64 lanes write before any of them reads. Two subgroups of 32 need a
    // barrier for that, and one only: reads do not conflict with each other. One subgroup of
    // 64 runs the program as it is.
    for nested in [false, true] {
        let p = one_wave_lds_mirror(nested);
        for (sg, want) in [(32, 1), (64, 0)] {
            let t = io::translate_stage(&p, &[], None, sg).unwrap();
            validate(&t.words);
            assert_eq!(
                control_barriers(&t.words),
                want,
                "nested {nested}, subgroup {sg}"
            );
        }
        let t = io::translate_stage(&p, &[], None, 32).unwrap();
        let Some(g) = device() else { continue };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 64).unwrap();
        for (lane, v) in out.iter().enumerate() {
            assert_eq!(*v, 163 - lane as u32, "nested {nested}, lane {lane}");
        }
    }
}

#[test]
fn a_write_after_an_unordered_read_meets_too() {
    // write, read, write: the second write must not reach the other part's read. The program's
    // own barrier already orders what follows it.
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "v_lshlrev_b32 v1, 2, v0",
        "v_add_nc_u32 v2, 100, v0",
        "v_sub_nc_u32 v3, 63, v0",
        "v_lshlrev_b32 v3, 2, v3",
        "ds_write_b32 v1, v2",
        "ds_read_b32 v4, v3",
        "ds_write_b32 v1, v2",
        "s_waitcnt lgkmcnt(0)",
        "s_barrier",
        "ds_read_b32 v4, v3",
        "s_waitcnt lgkmcnt(0)",
        "buffer_store_dword v4, v1, s[12:15], 0 offen",
    ]);
    let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
    c.lds = 256;
    let p = cs_blob(&lines, &c);
    for (sg, want) in [(32, 3), (64, 1)] {
        let t = io::translate_stage(&p, &[], None, sg).unwrap();
        validate(&t.words);
        assert_eq!(control_barriers(&t.words), want, "subgroup {sg}");
    }
}
