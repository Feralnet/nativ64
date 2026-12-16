use super::*;

// Isolated wave64 cross-lane instructions, each run on a full 32-lane host subgroup with
// distinct per-lane inputs: lanes 32-63 sit in the second host subgroup and must see the
// right console lanes. Expected values come from the RDNA ISA semantics, checked by hand
// and against the console evaluator (`lock`) lane by lane.

/// Builds the wave64 probe of `lines`, runs one full wave of 64 lanes on a 32-lane host
/// subgroup with per-lane `input`, and returns the probe and the device's outputs.
fn run64(lines: &[&str], input: impl Fn(u32) -> Vec<(Reg, u32)>) -> Option<(Probe, Vec<u32>)> {
    if !gpu::enabled() {
        return None;
    }
    let (f, mut s) = wave_ok(lines);
    s.exchange = crate::shader::io::refuse_wave(&f, &s, 32, false).unwrap();
    assert!(!s.cooperative);
    let p = translate_wave(&f, &s, 64).unwrap();
    validate(&p.words);
    let _lock = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let g = Gpu::new().unwrap();
    if let Err(e) = g.subgroups.full_size(32) {
        eprintln!("full subgroup32 execution unavailable: {e}");
        return None;
    }
    let run = g
        .load_full_wave32(&p.words, 64 * p.inputs.len(), 64 * p.outputs.len())
        .unwrap();
    let ins: Vec<u32> = (0..64u32)
        .flat_map(|l| {
            let v = input(l);
            p.inputs
                .iter()
                .map(move |r| v.iter().find(|(x, _)| *x == *r).map_or(0, |(_, x)| *x))
        })
        .collect();
    let got = run.go(&ins).unwrap();
    Some((p, got))
}

/// The device's value of `reg` in `lane`, checked against the evaluator's too.
fn check64(
    what: &str,
    lines: &[&str],
    f: &Func,
    s: &Structured,
    input: impl Fn(u32) -> Vec<(Reg, u32)>,
    reg: Reg,
    want: impl Fn(u32) -> u32,
) -> Option<()> {
    let (p, got) = run64(lines, &input)?;
    let at = p.outputs.iter().position(|k| *k == (reg, false)).unwrap();
    // the evaluator must see the same half-exchange offsets the device run was given
    let mut s = s.clone();
    s.exchange = crate::shader::io::refuse_wave(f, &s, 32, false).unwrap();
    let evaluator = lock(f, &s, 64, 32, &input);
    for lane in 0..64u32 {
        let w = want(lane);
        assert_eq!(
            got[lane as usize * p.outputs.len() + at],
            w,
            "{what}: lane {lane}"
        );
        assert_eq!(
            get(&evaluator[lane as usize], reg),
            w,
            "{what}: the evaluator disagrees at lane {lane}"
        );
    }
    Some(())
}

/// Distinct per-lane input: lane `l` carries `0x1000 + l`.
fn lane_input(l: u32) -> Vec<(Reg, u32)> {
    vec![(V0, 0x1000 + l)]
}

#[test]
fn dpp8_wave64_reads_the_same_octet_in_both_host_subgroups() {
    // dpp8:[1,0,3,2,5,4,7,6]: lane l reads lane (l & !7) | perm[l & 7], perm within each group
    // of 8. Lanes 32-39 (second host subgroup) read lanes 33,32,35,34,37,36,39,38.
    let lines = [
        "[w64] s_nop 0",
        "v_mov_b32_dpp v1, v0 dpp8:[1,0,3,2,5,4,7,6]",
    ];
    let (f, s) = wave_ok(&lines);
    let perm = [1u32, 0, 3, 2, 5, 4, 7, 6];
    check64("dpp8", &lines, &f, &s, lane_input, Reg::V(1), |l| {
        0x1000 + (l & !7) + perm[(l & 7) as usize]
    });
}

#[test]
fn permlanex16_wave64_exchanges_the_16_lane_rows_of_both_halves() {
    // The compiler's wave64 reduction: rows of 16 combine by dpp8 and row_mirror, the two
    // rows of each 32-lane half by v_permlanex16 (lane k reads row (k>>4)^1, lane 0 of that
    // row), the upper half's total read at lane 32 joins, and lane 0's value is the wave
    // total. Every lane ends with the sum of all 64 distinct inputs.
    let lines = [
        "[w64] s_or_saveexec_b64 s[4:5], -1",
        "[w64] v_cndmask_b32_e64 v1, 0, v0, s[4:5]",
        "v_add_nc_u32_dpp v1, v1, v1 dpp8:[1,0,3,2,5,4,7,6]",
        "v_add_nc_u32_dpp v1, v1, v1 dpp8:[2,2,0,0,6,6,4,4]",
        "v_add_nc_u32_dpp v1, v1, v1 dpp8:[4,4,4,4,0,0,0,0]",
        "v_add_nc_u32_dpp v1, v1, v1 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1",
        "v_permlanex16_b32 v2, v1, 0, 0",
        "v_add_nc_u32_e32 v1, v2, v1",
        "[w64] v_readlane_b32 s6, v1, 32",
        "v_add_nc_u32_e32 v1, s6, v1",
        "[w64] v_readlane_b32 s7, v1, 0",
        "[w64] s_mov_b64 exec, s[4:5]",
        "v_mov_b32_e32 v3, s7",
    ];
    let (f, s) = wave_ok(&lines);
    let total = 64 * 0x1000 + (0..64u32).sum::<u32>();
    check64("permlanex16", &lines, &f, &s, lane_input, Reg::V(3), |_| {
        total
    });
}

#[test]
#[ignore = "v443: cross-lane read unsupported on 32-lane host subgroups (chunk 7)"]
fn readlane_wave64_reads_lanes_of_both_host_subgroups() {
    let lines = [
        "[w64] s_or_saveexec_b64 s[4:5], -1",
        "[w64] v_cndmask_b32_e64 v1, 0, v0, s[4:5]",
        "[w64] v_readlane_b32 s6, v1, 32",
        "[w64] v_readlane_b32 s7, v1, 0",
        "[w64] s_mov_b64 exec, s[4:5]",
        "v_mov_b32_e32 v4, s6",
        "v_mov_b32_e32 v3, s7",
    ];
    let (f, s) = wave_ok(&lines);
    check64("readlane 32", &lines, &f, &s, lane_input, Reg::V(4), |_| {
        0x1000 + 32
    });
    check64("readlane 0", &lines, &f, &s, lane_input, Reg::V(3), |_| {
        0x1000
    });
}

#[test]
fn mbcnt_wave64_full_exec_ranks_all_64_lanes() {
    let lines = [
        "[w64] v_mbcnt_lo_u32_b32 v2, -1, 0",
        "[w64] v_mbcnt_hi_u32_b32 v2, -1, v2",
    ];
    let (f, s) = wave_ok(&lines);
    check64("mbcnt full", &lines, &f, &s, lane_input, Reg::V(2), |l| l);
}

#[test]
fn mbcnt_wave64_masked_counts_only_set_lanes_of_both_halves() {
    // v0 is the lane index and vcc = (31 < lane): lanes 32..63 are set, all of the high
    // half. mbcnt_lo counts the set bits of the low half below the lane (0), mbcnt_hi those
    // of the high half plus the lo result: lane l gets l - 32 for l >= 32, else 0.
    let lines = [
        "[w64] v_cmp_lt_u32 vcc, 31, v0",
        "[w64] v_mbcnt_lo_u32_b32 v3, vcc_lo, 0",
        "[w64] v_mbcnt_hi_u32_b32 v3, vcc_hi, v3",
    ];
    let (f, s) = wave_ok(&lines);
    let input = |l: u32| vec![(V0, l)];
    check64("mbcnt masked", &lines, &f, &s, input, Reg::V(3), |l| {
        l.saturating_sub(32)
    });
}

// DPP16 rows and dynamic v_writelane, run as emitted SPIR-V on a 32-lane host subgroup.

/// Builds the wave32 probe of `lines`, runs two full waves of 32 lanes on a 32-lane host
/// subgroup with per-lane `input`, and returns the probe and the device's outputs.
fn run32(lines: &[&str], input: impl Fn(u32) -> Vec<(Reg, u32)>) -> Option<(Probe, Vec<u32>)> {
    if !gpu::enabled() {
        return None;
    }
    let (f, mut s) = wave_ok(lines);
    s.exchange = crate::shader::io::refuse_wave(&f, &s, 32, false).unwrap();
    assert!(!s.cooperative);
    let p = translate_wave(&f, &s, 32).unwrap();
    validate(&p.words);
    let _lock = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let g = Gpu::new().unwrap();
    if let Err(e) = g.subgroups.full_size(32) {
        eprintln!("full subgroup32 execution unavailable: {e}");
        return None;
    }
    let run = g
        .load_full_wave32(&p.words, 64 * p.inputs.len(), 64 * p.outputs.len())
        .unwrap();
    let ins: Vec<u32> = (0..64u32)
        .flat_map(|l| {
            let v = input(l);
            p.inputs
                .iter()
                .map(move |r| v.iter().find(|(x, _)| *x == *r).map_or(0, |(_, x)| *x))
        })
        .collect();
    let got = run.go(&ins).unwrap();
    Some((p, got))
}

/// The device's value of `reg` in every lane of two 32-lane waves, checked against `want`
/// and against the evaluator.
fn check32(
    what: &str,
    lines: &[&str],
    f: &Func,
    s: &Structured,
    input: impl Fn(u32) -> Vec<(Reg, u32)>,
    reg: Reg,
    want: impl Fn(u32) -> u32,
) -> Option<()> {
    let (p, got) = run32(lines, &input)?;
    let at = p.outputs.iter().position(|k| *k == (reg, false)).unwrap();
    let mut s = s.clone();
    s.exchange = crate::shader::io::refuse_wave(f, &s, 32, false).unwrap();
    let evaluator = lock(f, &s, 64, 32, &input);
    for lane in 0..64u32 {
        let w = want(lane);
        assert_eq!(
            got[lane as usize * p.outputs.len() + at],
            w,
            "{what}: lane {lane}"
        );
        assert_eq!(
            get(&evaluator[lane as usize], reg),
            w,
            "{what}: the evaluator disagrees at lane {lane}"
        );
    }
    Some(())
}

#[test]
fn dpp_row_shl_1_reads_lane_r_plus_1_of_each_16_lane_row_on_the_gpu() {
    // lane 14 reads lane 15, lane 15 keeps its old value (no bound_ctrl)
    let lines = ["v_mov_b32_dpp v2, v1 row_shl:1 row_mask:0xf bank_mask:0xf"];
    let (f, s) = wave_ok(&lines);
    let input = |l: u32| vec![(V1, 100 + l), (Reg::V(2), 900 + l)];
    check32("row_shl:1", &lines, &f, &s, input, Reg::V(2), |l| {
        if l % 16 < 15 {
            100 + l + 1
        } else {
            900 + l
        }
    });
}

#[test]
fn dpp_row_shl_15_reads_lane_15_of_each_16_lane_row_on_the_gpu() {
    // lane 0 of each row reads lane 15, the other lanes get zero (bound_ctrl)
    let lines = ["v_mov_b32_dpp v2, v1 row_shl:15 row_mask:0xf bank_mask:0xf bound_ctrl:1"];
    let (f, s) = wave_ok(&lines);
    let input = |l: u32| vec![(V1, 100 + l), (Reg::V(2), 900 + l)];
    check32("row_shl:15", &lines, &f, &s, input, Reg::V(2), |l| {
        if l % 16 == 0 {
            100 + (l & !15) + 15
        } else {
            0
        }
    });
}

#[test]
fn dpp_row_mirror_flips_each_16_lane_row_on_the_gpu() {
    let lines = ["v_mov_b32_dpp v2, v1 row_mirror row_mask:0xf bank_mask:0xf"];
    let (f, s) = wave_ok(&lines);
    let input = |l: u32| vec![(V1, 100 + l), (Reg::V(2), 900 + l)];
    check32("row_mirror", &lines, &f, &s, input, Reg::V(2), |l| {
        100 + (l & !15) + (15 - l % 16)
    });
}

#[test]
fn a_dynamic_writelane_with_a_uniform_index_writes_only_that_lane_on_the_gpu() {
    // s5 names lane 5 of each wave: lane 5 gets 77, every other lane keeps its old value
    let lines = ["v_mov_b32 v8, v1", "v_writelane_b32 v8, s0, s5"];
    let (f, s) = wave_ok(&lines);
    let input = |l: u32| vec![(S0, 77), (Reg::S(5), 5), (V1, 100 + l)];
    check32(
        "writelane uniform idx",
        &lines,
        &f,
        &s,
        input,
        Reg::V(8),
        |l| {
            if l % 32 == 5 {
                77
            } else {
                100 + l
            }
        },
    );
}

#[test]
fn a_dynamic_writelane_wave64_with_an_index_above_31_reaches_that_lane_on_a_32_host() {
    // the uniform index names lane 40 of the wave, which sits in the second 32-lane host
    // subgroup: lane 40 gets 77, every other lane keeps its old value
    let lines = ["[w64] v_mov_b32 v8, v1", "[w64] v_writelane_b32 v8, s0, s5"];
    let (f, s) = wave_ok(&lines);
    let input = |l: u32| vec![(S0, 77), (Reg::S(5), 40), (V1, 100 + l)];
    check64(
        "writelane w64 idx 40",
        &lines,
        &f,
        &s,
        input,
        Reg::V(8),
        |l| {
            if l == 40 {
                77
            } else {
                100 + l
            }
        },
    );
}
