use super::*;

#[test]
fn cooperative_wave64_stage_writes_both_halves_and_broadcasts_scalar_reads() {
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "s_buffer_load_dword s6, s[12:15], 0",
        "[w64] v_cmp_lt_u32 vcc, 31, v0",
        "[w64] s_and_saveexec_b64 s[2:3], vcc",
        "[w64] v_readfirstlane_b32 s5, v0",
        "s_cselect_b32 s7, 1, 0",
        "[w64] s_mov_b64 exec, s[2:3]",
        "[w64] s_bcnt1_i32_b64 s4, vcc",
        "v_mov_b32_e32 v4, s4",
        "v_mov_b32_e32 v5, s5",
        "v_lshlrev_b32 v8, 3, v0",
        "buffer_store_dwordx2 v[4:5], v8, s[12:15], 0 offen",
    ]);
    let p = cs_blob(&lines, &CsSpec::new(4 << 1, [64, 1, 1]));
    let t = io::translate_stage(&p, &[], None, 32).unwrap();
    validate(&t.words);
    let Some(g) = device() else { return };
    let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (out, _) = g
        .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 128)
        .unwrap();
    for (lane, pair) in out.as_chunks::<2>().0.iter().enumerate() {
        assert_eq!(pair, &[32, 32], "lane {lane}");
    }
}

#[test]
fn cooperative_wave64_keeps_unproved_reductions_and_absent_lanes_refused() {
    let lines = super::super::cooperative::cooperative_sum_section();
    let (f, mut s) = super::wave_ok(&lines);
    let p = cs_blob(&lines, &CsSpec::new(0, [36, 1, 1]));
    let e = io::prepare_stage_wave(&f, &mut s, 32, p.record().unwrap(), false).unwrap_err();
    assert!(e.to_string().contains("unlaunched console lanes"), "{e}");
    let p = cs_blob(&lines, &CsSpec::new(0, [64, 1, 1]));
    for use_ in s.masks.lanes.values_mut() {
        if let LaneUse::WaveOut { op, .. } = use_ {
            *op = WaveOp::FAdd;
        }
    }
    let e = io::prepare_stage_wave(&f, &mut s, 32, p.record().unwrap(), false).unwrap_err();
    assert!(
        e.to_string()
            .contains("floating point reduction reassociation"),
        "{e}"
    );
    assert!(!s.cooperative);
}

#[test]
fn cooperative_wave64_stage_policy_gates_divergent_communication() {
    let count = [
        "[w64] v_cmp_lt_u32 vcc, 3, v0",
        "[w64] s_bcnt1_i32_b64 s4, vcc",
    ];
    for lanes in [36, 64, 128] {
        let p = cs_blob(&count, &CsSpec::new(0, [lanes, 1, 1]));
        validate(&io::translate_stage(&p, &[], None, 32).unwrap().words);
        validate(&io::translate_stage(&p, &[], None, 64).unwrap().words);
        assert!(io::translate_stage(&p, &[], None, 16).is_err());
    }
    // Converged counts need no serialization, even beside writes or atomics.
    // The same exchange in divergent flow cannot serialize inter-wave communication.
    for side_effect in [
        "ds_write_b32 v0, v1",
        "buffer_atomic_add v0, v1, s[0:3], 0 offen",
    ] {
        let mut lines = count.to_vec();
        lines.push(side_effect);
        let p = cs_blob(&lines, &CsSpec::new(0, [128, 1, 1]));
        let rec = p.record().unwrap();
        let f = build(
            &io::stage_code(&p, rec),
            gfx10::ENTRY,
            false,
            &EntryRegs::new().with_sgprs(0..16).with_vgprs(0..8),
        )
        .unwrap();
        let mut s = structure(&f).unwrap();
        io::prepare_stage_wave(&f, &mut s, 32, rec, false).unwrap();
        assert!(!s.cooperative);
        assert!(!s.exchange.is_empty());

        lines.splice(1..1, ["s_cmp_eq_u32 s0, 0", "s_cbranch_scc1 1"]);
        let p = cs_blob(&lines, &CsSpec::new(0, [128, 1, 1]));
        let rec = p.record().unwrap();
        let f = build(
            &io::stage_code(&p, rec),
            gfx10::ENTRY,
            false,
            &EntryRegs::new().with_sgprs(0..16).with_vgprs(0..8),
        )
        .unwrap();
        let mut s = structure(&f).unwrap();
        let e = io::prepare_stage_wave(&f, &mut s, 32, rec, false).unwrap_err();
        assert!(
            e.to_string().contains("reorder memory communication"),
            "{e}"
        );
        assert!(!s.cooperative);
    }
}

#[test]
fn crosslane_cooperative_word_count_reads_disabled_lanes_of_both_halves() {
    for (half, count) in [
        (0u32, "s_bcnt1_i32_b32 s4, vcc_lo"),
        (1, "s_bcnt1_i32_b32 s4, vcc_hi"),
    ] {
        let lines = [
            "s_mov_b32 s4, 0",
            "[w64] v_cmp_lt_u32 vcc, 31, v0",
            "[w64] s_and_saveexec_b64 s[2:3], vcc",
            "s_cbranch_execz 1",
            count,
            "[w64] s_mov_b64 exec, s[2:3]",
            "v_mov_b32_e32 v3, s4",
        ];
        let (f, mut s) = wave_ok(&lines);
        assert!(io::refuse_wave(&f, &s, 32, false).is_err());
        let p = cs_blob(&lines, &CsSpec::new(0, [128, 1, 1]));
        io::prepare_stage_wave(&f, &mut s, 32, p.record().unwrap(), false).unwrap();
        assert!(s.cooperative);
        validate(&translate_wave(&f, &s, 128).unwrap().words);
        for first in [0u32, 17, 31, 32, 63, 64] {
            let active = |l: u32| l % 64 >= if l < 64 { first } else { (first + 17) % 65 };
            // The waves may take different sides of the branch: the scheduler runs them
            // one after the other, the evaluator one wave per run.
            let outs: Vec<_> = [0u32, 64]
                .into_iter()
                .flat_map(|base| {
                    lock(&f, &s, 64, 32, |l| {
                        vec![(V0, if active(base + l) { 100 } else { 0 })]
                    })
                })
                .collect();
            for (lane, out) in outs.iter().enumerate() {
                let base = lane as u32 / 64 * 64 + half * 32;
                let want = (base..base + 32).filter(|&l| active(l)).count() as u32;
                assert_eq!(
                    get(out, Reg::V(3)),
                    want,
                    "half={half}, first={first}, lane={lane}"
                );
            }
        }
    }
}

fn original_float_step(op: WaveOp, a: u32, b: u32) -> u32 {
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    if op == WaveOp::FAdd {
        return (x + y).to_bits();
    }
    if x.is_nan() {
        return b;
    }
    if y.is_nan() {
        return a;
    }
    if x == 0.0 && y == 0.0 {
        return if op == WaveOp::FMin {
            (a | b) & 0x80000000
        } else {
            (a & b) & 0x80000000
        };
    }
    if (op == WaveOp::FMin && x < y) || (op == WaveOp::FMax && x > y) {
        a
    } else {
        b
    }
}

/// Independent simulation of the synthetic instruction sequence, preserving every
/// source operand and permutation; it does not read the proof's ordered graph.
fn original_float_section(op: WaveOp, mut values: [u32; 64]) -> u32 {
    for xor in [1, 2, 7, 15] {
        let old = values;
        for l in 0..64 {
            values[l] = original_float_step(op, old[l ^ xor], old[l]);
        }
    }
    let old = values;
    for l in 0..64 {
        values[l] = original_float_step(op, old[l], old[((l / 16) ^ 1) * 16]);
    }
    let first = values[0];
    for x in &mut values {
        *x = original_float_step(op, first, *x);
    }
    values[63]
}

#[test]
fn ordered_scalar_float_reductions_preserve_original_numeric_results_on_subgroup32() {
    let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = if gpu::enabled() {
        Some(Gpu::new().unwrap())
    } else {
        None
    };
    for cooperative in [false, true] {
        for (name, identity, op) in [
            ("v_add_f32", "0", WaveOp::FAdd),
            ("v_min_f32", "0x7f800000", WaveOp::FMin),
            ("v_max_f32", "0xff800000", WaveOp::FMax),
        ] {
            let mut lines = super::super::crosslane::reduction(name, identity);
            // Observe the scalar result inside the whole-wave section. A vector result
            // whose operand order differs by lane deliberately has no ordered proof.
            lines.swap(10, 11);
            if cooperative {
                // The loop goes first: a partial-EXEC write of v1 after the section would
                // keep the section's values in the inactive lanes.
                lines.splice(
                    0..0,
                    super::super::crosslane::RANK_LOOP
                        .iter()
                        .map(|s| s.to_string()),
                );
            }
            let lines: Vec<_> = lines.iter().map(String::as_str).collect();
            let (f, mut s) = wave_ok(&lines);
            let p = cs_blob(&lines, &CsSpec::new(0, [128, 1, 1]));
            io::prepare_stage_wave(&f, &mut s, 32, p.record().unwrap(), false).unwrap();
            assert_eq!(s.cooperative, cooperative);
            assert!(!s.ordered_reductions.is_empty(), "{name}");
            let probe = translate_wave(&f, &s, 128).unwrap();
            validate(&probe.words);
            for op in [
                spirv::Op::GroupNonUniformFAdd,
                spirv::Op::GroupNonUniformFMin,
                spirv::Op::GroupNonUniformFMax,
            ] {
                assert_eq!(count_op(&probe.words, op as u32), 0);
            }
            if op == WaveOp::FAdd {
                let mut code = &probe.words[5..];
                let mut precise = 0;
                while !code.is_empty() {
                    let len = (code[0] >> 16) as usize;
                    if code[0] & 0xffff == spirv::Op::Decorate as u32
                        && code[2] == spirv::Decoration::NoContraction as u32
                    {
                        precise += 1;
                    }
                    code = &code[len..];
                }
                assert!(precise >= 63);
            }
            let run = gpu.as_ref().map(|g| {
                g.load_full_wave32(
                    &probe.words,
                    128 * probe.inputs.len(),
                    128 * probe.outputs.len(),
                )
                .unwrap()
            });
            let result = probe
                .outputs
                .iter()
                .position(|key| *key == (Reg::V(3), false))
                .unwrap();
            for case in 0..4 {
                let input = |l: u32| -> u32 {
                    let lane = l % 64;
                    if op == WaveOp::FAdd {
                        match case {
                            0 => (1.0f32 + (l / 64) as f32).to_bits(),
                            1 => match lane {
                                0 => 33554432.0f32.to_bits(),
                                1 | 63 => 1.0f32.to_bits(),
                                32 => (-33554432.0f32).to_bits(),
                                _ => 0,
                            },
                            2 => {
                                if lane == 31 {
                                    (-0.0f32).to_bits()
                                } else {
                                    0
                                }
                            }
                            _ => {
                                ((lane as f32 - 31.0) * if l < 64 { 0.25 } else { -0.5 }).to_bits()
                            }
                        }
                    } else {
                        match case {
                            0 => [0, 0x80000000][(l % 2) as usize],
                            1 => [0x7fc01234, 0x7fc05678][(l % 2) as usize],
                            2 => [0x7f800000, 0xff800000, 0x7fc01234, 0x3f800000][(l % 4) as usize],
                            _ => (lane as f32 - if l < 64 { 40.0 } else { 20.0 }).to_bits(),
                        }
                    }
                };
                let expected: Vec<_> = [0u32, 64]
                    .into_iter()
                    .map(|base| {
                        original_float_section(op, std::array::from_fn(|l| input(base + l as u32)))
                    })
                    .collect();
                if op == WaveOp::FAdd && case == 1 {
                    assert_eq!(expected[0], 0);
                    let linear = (0..64).fold(0.0f32, |a, l| a + f32::from_bits(input(l)));
                    assert_eq!(linear, 1.0);
                }
                for (lane, out) in lock(&f, &s, 128, 32, |l| vec![(V0, input(l))])
                    .iter()
                    .enumerate()
                {
                    assert_eq!(
                        get(out, Reg::V(3)),
                        expected[lane / 64],
                        "{name}, case={case}, lane={lane}"
                    );
                }
                if let Some(run) = &run {
                    let ins: Vec<_> = (0..128)
                        .flat_map(|l| {
                            probe
                                .inputs
                                .iter()
                                .map(move |reg| if *reg == V0 { input(l) } else { 0 })
                        })
                        .collect();
                    let got = run.go(&ins).unwrap();
                    for lane in 0..128 {
                        assert_eq!(
                            got[lane * probe.outputs.len() + result],
                            expected[lane / 64],
                            "GPU {name}, case={case}, lane={lane}"
                        );
                    }
                }
            }
            let mut partial = structure(&f).unwrap();
            let p = cs_blob(&lines, &CsSpec::new(0, [48, 1, 1]));
            assert!(
                io::prepare_stage_wave(&f, &mut partial, 32, p.record().unwrap(), false).is_err()
            );
        }
    }
}

#[test]
fn ordered_float_proof_does_not_promote_vector_reduction_results() {
    let lines = super::super::crosslane::reduction("v_add_f32", "0");
    let lines: Vec<_> = lines.iter().map(String::as_str).collect();
    let (f, mut s) = wave_ok(&lines);
    let p = cs_blob(&lines, &CsSpec::new(0, [128, 1, 1]));
    let err = io::prepare_stage_wave(&f, &mut s, 32, p.record().unwrap(), false).unwrap_err();
    assert!(
        err.to_string()
            .contains("floating point reduction reassociation"),
        "{err}"
    );
    assert!(s.ordered_reductions.is_empty());
}

#[test]
fn cooperative_wqm_entry_exec_refuses_partial_compute_quads() {
    let lines = super::super::cooperative::wqm_masked_count("[w64] s_wqm_b64 exec, exec");
    let p = cs_blob(&lines, &CsSpec::new(0, [3, 1, 1]));
    for host in [32, 64] {
        let (f, mut s) = wave_ok(&lines);
        let e = io::prepare_stage_wave(&f, &mut s, host, p.record().unwrap(), false)
            .expect_err("s_wqm adds a fourth console lane to the three launched lanes");
        assert!(e.to_string().contains("whole quads"), "{e}");
        assert!(!s.cooperative);
    }
}

#[test]
fn cooperative_wqm_entry_exec_accepts_complete_compute_quads() {
    let lines = super::super::cooperative::wqm_masked_count("[w64] s_wqm_b64 exec, exec");
    for group in [[4, 1, 1], [3, 4, 1], [36, 1, 1], [64, 1, 1]] {
        let p = cs_blob(&lines, &CsSpec::new(0, group));
        for host in [32, 64] {
            validate(&io::translate_stage(&p, &[], None, host).unwrap().words);
        }
    }
}

#[test]
fn cooperative_wave64_compaction_rank_runs_on_64_lane_subgroups() {
    // An append compaction under a per-lane bounds check: lanes take their rank in a
    // per-lane mask, the first active lane elects itself and writes a base, then every
    // active lane reads that base from it. A 64-lane host subgroup proves no workgroup
    // convergence for the console mask either.
    let lines = [
        "[w64] v_cmp_lt_u32 vcc, 3, v0",
        "[w64] s_and_saveexec_b64 s[0:1], vcc",
        "s_cbranch_execz 19",
        "[w64] s_ff1_i32_b64 s2, exec",
        "[w64] s_mov_b64 s[6:7], exec",
        "[w64] v_cmp_lt_u32 vcc, 9, v0",
        "[w64] v_mbcnt_lo_u32_b32 v5, -1, 0",
        "[w64] s_and_b64 s[0:1], vcc, exec",
        "[w64] v_mbcnt_hi_u32_b32 v7, -1, v5",
        "[w64] v_mbcnt_lo_u32_b32 v6, s0, 0",
        "[w64] v_mbcnt_hi_u32_b32 v5, s1, v6",
        "v_mov_b32 v6, 0",
        "[w64] v_cmpx_eq_i32 s2, v7",
        "s_cbranch_execz 1",
        "v_mov_b32 v6, 7",
        "[w64] s_mov_b64 exec, s[6:7]",
        "[w64] v_readfirstlane_b32 s6, v6",
        "v_add_nc_u32 v5, s6, v5",
        "[w64] s_mov_b64 exec, s[0:1]",
    ];
    let p = cs_blob(&lines, &CsSpec::new(0, [64, 1, 1]));
    let (f, mut s) = wave_ok(&lines);
    assert!(io::refuse_wave(&f, &s, 64, false)
        .unwrap_err()
        .to_string()
        .contains("mbcnt mask reconstruction"));
    io::prepare_stage_wave(&f, &mut s, 64, p.record().unwrap(), false).unwrap();
    assert!(s.cooperative);
    validate(&translate_wave(&f, &s, 64).unwrap().words);
    validate(&io::translate_stage(&p, &[], None, 64).unwrap().words);
    let outs = lock(&f, &s, 64, 64, |l| vec![(V0, l)]);
    for (lane, out) in outs.iter().enumerate().skip(4) {
        let lane = lane as u32;
        assert_eq!(
            get(out, Reg::V(5)),
            lane.saturating_sub(10) + 7,
            "lane {lane}"
        );
    }
}

/// A wave sum of halves as the console compiler lowers it (DPP8 and DPP16 steps, the two
/// rows by `v_permlanex16`, the two halves of the wave by `v_readlane`).
fn half_sum_section() -> Vec<String> {
    let step = |ctrl: &str| format!("[w64] v_add_f16_dpp v1, v1, v1 {ctrl}");
    vec![
        "[w64] s_or_saveexec_b64 s[4:5], -1".into(),
        "[w64] v_cndmask_b32_e64 v1, 0, v0, s[4:5]".into(),
        step("dpp8:[1,0,3,2,5,4,7,6]"),
        step("dpp8:[2,2,0,0,6,6,4,4]"),
        step("dpp8:[4,4,4,4,0,0,0,0]"),
        step("row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1"),
        "[w64] v_permlanex16_b32 v2, v1, 0, 0".into(),
        "[w64] v_add_f16_e32 v1, v2, v1".into(),
        "[w64] v_readlane_b32 s7, v1, 32".into(),
        "[w64] v_add_f16_e32 v1, s7, v1".into(),
        "[w64] v_readlane_b32 s7, v1, 0".into(),
        "[w64] s_mov_b64 exec, s[4:5]".into(),
        "[w64] v_add_f16_e32 v3, s7, v3".into(),
    ]
}

/// A positive normal f32 rounded to the nearest half (ties to even), as f16 bits.
fn half_of(x: f32) -> u32 {
    let b = x.to_bits();
    let b = (b + 0x0fff + (b >> 13 & 1)) & !0x1fff;
    ((b >> 23) - 112) << 10 | (b >> 13 & 0x3ff)
}

#[test]
fn half_wave_sums_round_at_every_console_step() {
    // 2048 + 1 is not a half: the order of the additions shows in the result
    let value = |l: u32| if l.is_multiple_of(64) { 2048.0f32 } else { 1.0 };
    let lines = half_sum_section();
    let lines: Vec<_> = lines.iter().map(String::as_str).collect();
    let (f, mut s) = wave_ok(&lines);
    let p = cs_blob(&lines, &CsSpec::new(0, [128, 1, 1]));
    crate::shader::io::prepare_stage_wave(&f, &mut s, 32, p.record().unwrap(), false).unwrap();
    assert!(!s.ordered_reductions.is_empty());
    let probe = translate_wave(&f, &s, 128).unwrap();
    validate(&probe.words);
    let get16 = |h: u32| {
        let (e, m) = (h >> 10 & 31, h & 0x3ff);
        f32::from_bits((e + 112) << 23 | m << 13)
    };
    let add = |a: f32, b: f32| get16(half_of(a + b));
    // the wave as the section adds it: groups of 8, rows of 16, halves of 32, then both
    let mut x: Vec<f32> = (0..64).map(value).collect();
    for sel in [
        [1, 0, 3, 2, 5, 4, 7, 6],
        [2, 2, 0, 0, 6, 6, 4, 4],
        [4, 4, 4, 4, 0, 0, 0, 0],
    ] {
        x = (0..64)
            .map(|l| add(x[(l & !7) + sel[l & 7]], x[l]))
            .collect();
    }
    x = (0..64)
        .map(|l| add(x[(l & !15) + 15 - (l & 15)], x[l]))
        .collect();
    x = (0..64).map(|l| add(x[(l >> 4 ^ 1) << 4], x[l])).collect();
    x = (0..64).map(|l| add(x[32], x[l])).collect();
    let want = half_of(x[0]);
    assert_ne!(x[0], 2048.0 + 63.0, "the sum must depend on the order");
    let input = |l: u32| half_of(value(l));
    for out in lock(&f, &s, 128, 32, |l| vec![(V0, input(l)), (V3, 0)]) {
        assert_eq!(get(&out, Reg::V(3)) & 0xffff, want);
    }
    // on a subgroup as wide as the wave the tree reads the lanes of the subgroup itself
    let mut wide = structure(&f).unwrap();
    crate::shader::io::prepare_stage_wave(&f, &mut wide, 64, p.record().unwrap(), false).unwrap();
    assert!(wide.exchange.is_empty() && !wide.ordered_reductions.is_empty());
    let native = translate_wave(&f, &wide, 128).unwrap();
    validate(&native.words);
    for out in lock(&f, &wide, 128, 64, |l| vec![(V0, input(l)), (V3, 0)]) {
        assert_eq!(get(&out, Reg::V(3)) & 0xffff, want);
    }
    if !gpu::enabled() {
        return;
    }
    let _lock = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new().unwrap();
    if let Err(e) = gpu.subgroups.full_size(32) {
        eprintln!("full subgroup32 execution unavailable: {e}");
        return;
    }
    let run = gpu
        .load_full_wave32(
            &probe.words,
            128 * probe.inputs.len(),
            128 * probe.outputs.len(),
        )
        .unwrap();
    let ins: Vec<_> = (0..128)
        .flat_map(|l| {
            probe
                .inputs
                .iter()
                .map(move |reg| if *reg == V0 { input(l) } else { 0 })
        })
        .collect();
    let out = run.go(&ins).unwrap();
    let at = probe
        .outputs
        .iter()
        .position(|key| *key == (Reg::V(3), false))
        .unwrap();
    for lane in 0..128 {
        assert_eq!(
            out[lane * probe.outputs.len() + at] & 0xffff,
            want,
            "{lane}"
        );
    }
    let at64 = native
        .outputs
        .iter()
        .position(|key| *key == (Reg::V(3), false))
        .unwrap();
    if gpu.subgroups.full_size(64).is_ok() {
        let run = gpu
            .load_full_wave64(
                &native.words,
                128 * native.inputs.len(),
                128 * native.outputs.len(),
            )
            .unwrap();
        let ins: Vec<_> = (0..128)
            .flat_map(|l| {
                native
                    .inputs
                    .iter()
                    .map(move |reg| if *reg == V0 { input(l) } else { 0 })
            })
            .collect();
        let out = run.go(&ins).unwrap();
        for lane in 0..128 {
            assert_eq!(out[lane * native.outputs.len() + at64] & 0xffff, want);
        }
    } else {
        eprintln!("full subgroup64 execution unavailable");
    }
}
