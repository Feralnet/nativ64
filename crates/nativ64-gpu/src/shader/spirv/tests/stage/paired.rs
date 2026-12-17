use super::*;
use crate::shader::structure::{pair_waves, LaneUse};

/// A console wave per value of `v2`; lane `n` loops `(n & 63) / 8 + wave` more times than
/// it has to, so the waves run different numbers of trips and the halves of a wave leave at
/// different ones. Then a branch only the upper half takes, and a select. Everything is per
/// lane, so the wave evaluator runs it.
const ALU: [&str; 20] = [
    "v_lshrrev_b32 v2, 6, v0",
    "v_and_b32 v3, 63, v0",
    "v_lshrrev_b32 v6, 3, v3",
    "v_add_nc_u32 v6, v6, v2",
    "v_mov_b32 v4, 0",
    "v_mov_b32 v5, v0",
    "[w64] s_mov_b64 s[6:7], exec",
    "[w64] v_cmp_lt_u32 vcc, v4, v6",
    "[w64] s_and_b64 exec, exec, vcc",
    "v_add_nc_u32 v4, 1, v4",
    "v_add_nc_u32 v5, v5, v3",
    "[w64] s_cbranch_execnz -5",
    "[w64] s_mov_b64 exec, s[6:7]",
    "[w64] v_cmp_lt_u32 vcc, 31, v3",
    "[w64] s_and_saveexec_b64 s[4:5], vcc",
    "[w64] s_cbranch_execz 2",
    "v_add_nc_u32 v5, 100, v5",
    "[w64] s_mov_b64 exec, s[4:5]",
    "[w64] v_cmp_lt_u32 vcc, 40, v3",
    "[w64] v_cndmask_b32 v7, v5, v3, vcc",
];

/// The program above, then each lane's `v5` through LDS to the lane 33 further on in the
/// group (another half, another wave) across a barrier: the buffer holds `v5`, `v7` and the
/// partner's `v5`, at `lane`, `256 + lane` and `512 + lane`.
fn program(lanes: u32) -> ParsedShader {
    let mask = match lanes {
        64 => "v_and_b32 v9, 63, v9",
        128 => "v_and_b32 v9, 127, v9",
        _ => "v_and_b32 v9, 255, v9",
    };
    let mut lines = CS_BUFFER.to_vec();
    lines.extend(ALU);
    lines.extend([
        "v_lshlrev_b32 v8, 2, v0",
        "ds_write_b32 v8, v5",
        "s_barrier",
        "v_add_nc_u32 v9, 33, v0",
        mask,
        "v_lshlrev_b32 v9, 2, v9",
        "ds_read_b32 v10, v9",
        "buffer_store_dword v5, v8, s[12:15], 0 offen",
        "buffer_store_dword v7, v8, s[12:15], 0 offen offset:1024",
        "buffer_store_dword v10, v8, s[12:15], 0 offen offset:2048",
    ]);
    let mut c = CsSpec::new(4 << 1, [lanes, 1, 1]);
    c.lds = 1024;
    cs_blob(&lines, &c)
}

fn built(p: &ParsedShader) -> (Func, Structured) {
    let rec = p.record().unwrap();
    let regs = EntryRegs::from_stage(rec);
    let code = io::stage_code(p, rec);
    let f =
        crate::shader::ir::build(&code, crate::shader::gfx10::ENTRY, rec.wave32(), &regs).unwrap();
    let s = structure(&f).unwrap();
    (f, s)
}

/// The paired translation: no corpus program of the first slice is refused by the other
/// paths, so the gate is called directly.
fn paired(p: &ParsedShader) -> Result<Translated, String> {
    let (f, mut s) = built(p);
    io::prepare_paired(&f, &mut s, 32, p.record().unwrap())
        .map_err(|(at, why)| format!("{why} (at +{at:#x})"))?;
    let host = crate::shader::spirv::Host {
        paired_waves: true,
        ..Default::default()
    };
    let io = io::stage_io(p, &[], None).unwrap();
    let t = crate::shader::spirv::translate_io(&f, &s, &io, host).map_err(|e| e.to_string())?;
    validate(&t.words);
    Ok(t)
}

fn local_size(words: &[u32]) -> Vec<Vec<u32>> {
    let mut at = 5;
    let mut sizes = Vec::new();
    while at < words.len() {
        let (wc, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if op == spirv::Op::ExecutionMode as u32
            && words[at + 2] == spirv::ExecutionMode::LocalSize as u32
        {
            sizes.push(words[at + 3..at + 6].to_vec());
        }
        at += wc;
    }
    sizes
}

/// `v5` and `v7` of every lane by the wave evaluator, one console wave at a time.
fn expected(lanes: u32) -> Vec<(u32, u32)> {
    let f = super::func(&ALU);
    let mut s = structure(&f).unwrap();
    pair_waves(&f, &mut s);
    s.exchange = f
        .blocks
        .iter()
        .filter(|b| matches!(b.term, Term::Branch { .. }))
        .map(|b| b.at)
        .collect();
    (0..lanes / 64)
        .flat_map(|w| super::lock(&f, &s, 64, 64, |l| vec![(V0, w * 64 + l)]))
        .map(|out| (get(&out, Reg::V(5)), get(&out, Reg::V(7))))
        .collect()
}

#[test]
fn paired_stage_declares_half_the_lanes_and_full_subgroups_of_32() {
    for lanes in [64, 128, 256] {
        let p = program(lanes);
        let t = paired(&p).unwrap();
        assert_eq!(t.full_subgroups, 32);
        assert_eq!(local_size(&t.words), [vec![lanes / 2, 1, 1]]);
        let built_in = |id: spirv::BuiltIn| count(&t.words, BUILT_IN, &[id as u32]);
        assert_eq!(built_in(spirv::BuiltIn::SubgroupId), 1);
        assert_eq!(built_in(spirv::BuiltIn::SubgroupLocalInvocationId), 1);
        assert_eq!(built_in(spirv::BuiltIn::LocalInvocationId), 0);
        assert_eq!(built_in(spirv::BuiltIn::LocalInvocationIndex), 0);
    }
}

#[test]
fn paired_programs_on_a_device_match_the_wave_evaluator() {
    // the evaluator runs without a device
    let want: Vec<_> = [64, 128, 256].map(expected).into();
    let Some(g) = device() else { return };
    if !g
        .subgroups
        .can_require(ash::vk::ShaderStageFlags::COMPUTE, 32)
        || g.subgroups.full_size(32).is_err()
    {
        println!("skipped: this device cannot require full compute subgroups of 32");
        return;
    }
    let _lock = super::super::GPU_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (lanes, want) in [64u32, 128, 256].into_iter().zip(want) {
        let t = paired(&program(lanes)).unwrap();
        let out = g
            .run_stage_full(&t.words, [1, 1, 1], t.full_subgroups, 768)
            .unwrap();
        for n in 0..lanes as usize {
            let partner = (n + 33) % lanes as usize;
            assert_eq!(
                [out[n], out[256 + n], out[512 + n]],
                [want[n].0, want[n].1, want[partner].0],
                "group {lanes}, console lane {n}"
            );
        }
        println!("paired: group {lanes} as the evaluator on every lane");
    }
}

#[test]
fn paired_form_refuses_what_it_cannot_run() {
    // a barrier that the waves reach different numbers of times
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "v_lshrrev_b32 v6, 6, v0",
        "v_mov_b32 v4, 0",
        "v_mov_b32 v5, v0",
        "v_and_b32 v3, 63, v0",
        "[w64] v_cmp_lt_u32 vcc, v4, v6",
        "[w64] s_and_b64 exec, exec, vcc",
        "v_add_nc_u32 v4, 1, v4",
        "s_barrier",
        "v_add_nc_u32 v5, v5, v3",
        "[w64] s_cbranch_execnz -6",
    ]);
    let p = cs_blob(&lines, &CsSpec::new(4 << 1, [128, 1, 1]));
    let e = paired(&p).unwrap_err();
    assert!(
        e.contains("barrier outside workgroup-converged flow"),
        "{e}"
    );
    // float reductions have a console order the two halves do not reproduce
    let section = super::super::crosslane::reduction("v_max_f32", "0xff800000");
    let mut lines = CS_BUFFER.to_vec();
    lines.extend(section.iter().map(String::as_str));
    let e = paired(&cs_blob(&lines, &CsSpec::new(4 << 1, [64, 1, 1]))).unwrap_err();
    assert!(e.contains("a float reduction"), "{e}");
    let p = cs_blob(&CS_BUFFER, &CsSpec::new(4 << 1, [96, 1, 1]));
    let e = paired(&p).unwrap_err();
    assert!(e.contains("partial"), "{e}");
    let (f, mut s) = built(&program(128));
    let p = program(128);
    let e = io::prepare_paired(&f, &mut s, 64, p.record().unwrap()).unwrap_err();
    assert!(e.1.contains("host subgroups of 32"), "{}", e.1);
    assert!(!s.paired);
}

/// Waves of the lane operation programs: group 256, so four of them.
const LANES: u32 = 256;

/// `body` over `v2` (the wave), `v3` (the console lane) and `v4` (1000 + the thread id), then
/// `results` stored one after the other: result `r` of lane `n` at word `r * LANES + n`.
fn lane_program(body: &[&str], results: &[&str]) -> ParsedShader {
    let mut lines: Vec<String> = CS_BUFFER.iter().map(|l| l.to_string()).collect();
    lines.extend(
        [
            "v_lshrrev_b32 v2, 6, v0",
            "v_and_b32 v3, 63, v0",
            "v_add_nc_u32 v4, 1000, v0",
            "[w64] s_mov_b64 s[40:41], exec",
        ]
        .map(String::from),
    );
    lines.extend(body.iter().map(|l| l.to_string()));
    lines.push("v_lshlrev_b32 v8, 2, v0".into());
    for (r, reg) in results.iter().enumerate() {
        lines.push(format!("v_add_nc_u32 v30, {}, v8", r as u32 * LANES * 4));
        lines.push(format!("buffer_store_dword {reg}, v30, s[12:15], 0 offen"));
    }
    let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
    let mut c = CsSpec::new(4 << 1, [LANES, 1, 1]);
    c.lds = 1024;
    cs_blob(&lines, &c)
}

/// The translation by the stage gate with `Host::paired_waves`: the other paths refuse the
/// program (it stores from several waves), so it comes out paired.
fn gated(p: &ParsedShader) -> Translated {
    let (f, mut s) = built(p);
    io::prepare_stage_wave(&f, &mut s, 32, p.record().unwrap(), true)
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(s.paired, "another path took the program");
    let host = crate::shader::spirv::Host {
        paired_waves: true,
        ..Default::default()
    };
    let io = io::stage_io(p, &[], None).unwrap();
    let t = crate::shader::spirv::translate_io(&f, &s, &io, host).unwrap();
    validate(&t.words);
    t
}

/// The first `words` of the buffer after one dispatch, unless no device can run it.
fn run(t: &Translated, words: usize) -> Option<Vec<u32>> {
    let g = device()?;
    if !g
        .subgroups
        .can_require(ash::vk::ShaderStageFlags::COMPUTE, 32)
        || g.subgroups.full_size(32).is_err()
    {
        println!("skipped: this device cannot require full compute subgroups of 32");
        return None;
    }
    let _lock = super::super::GPU_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    Some(
        g.run_stage_full(&t.words, [1, 1, 1], t.full_subgroups, words)
            .unwrap(),
    )
}

/// Runs the program and checks every result of every console lane against `want(wave,
/// lane)`, computed here from the console's rules.
fn check(body: &[&str], results: &[&str], want: impl Fn(u32, u32) -> Vec<u32>) {
    check_lanes(gated(&lane_program(body, results)), results, want)
}

/// `check` for a program another path would take: the paired gate is called directly.
fn check_direct(body: &[&str], results: &[&str], want: impl Fn(u32, u32) -> Vec<u32>) {
    check_lanes(paired(&lane_program(body, results)).unwrap(), results, want)
}

fn check_lanes(t: Translated, results: &[&str], want: impl Fn(u32, u32) -> Vec<u32>) {
    let words = results.len() * LANES as usize;
    let Some(out) = run(&t, words) else { return };
    for n in 0..LANES {
        let want = want(n / 64, n % 64);
        assert_eq!(want.len(), results.len());
        for (r, &w) in want.iter().enumerate() {
            let got = out[r * LANES as usize + n as usize];
            assert_eq!(
                got,
                w,
                "result {r} ({}) wave {} lane {}",
                results[r],
                n / 64,
                n % 64
            );
        }
    }
}

/// `v_readlane` of both halves, `v_readfirstlane` under each shape of EXEC, `v_writelane`
/// and spill slots holding a number and a lane mask.
#[test]
fn paired_lane_reads_and_writes_on_a_device() {
    let body = [
        "v_readlane_b32 s5, v4, 0",
        "v_mov_b32 v10, s5",
        "v_readlane_b32 s5, v4, 31",
        "v_mov_b32 v11, s5",
        "v_readlane_b32 s5, v4, 32",
        "v_mov_b32 v12, s5",
        "v_readlane_b32 s5, v4, 63",
        "v_mov_b32 v13, s5",
        // a lane each wave names differently: 7, 28, 49, 70 & 63
        "v_readfirstlane_b32 s6, v2",
        "s_mul_i32 s7, s6, 21",
        "s_add_u32 s7, s7, 7",
        "v_readlane_b32 s5, v4, s7",
        "v_mov_b32 v14, s5",
        "v_readfirstlane_b32 s5, v4",
        "v_mov_b32 v15, s5",
        // only the upper half runs
        "[w64] v_cmp_lt_u32 vcc, 31, v3",
        "[w64] s_and_saveexec_b64 s[10:11], vcc",
        "v_readfirstlane_b32 s5, v4",
        "[w64] s_mov_b64 exec, s[10:11]",
        "v_mov_b32 v16, s5",
        // lanes 41 up
        "[w64] v_cmp_lt_u32 vcc, 40, v3",
        "[w64] s_and_saveexec_b64 s[10:11], vcc",
        "v_readfirstlane_b32 s5, v4",
        // `v_readlane` reads the lane whatever EXEC holds
        "v_readlane_b32 s9, v4, 3",
        "[w64] s_mov_b64 exec, s[10:11]",
        "v_mov_b32 v17, s5",
        "v_mov_b32 v18, s9",
        // no lane runs: lane 0
        "[w64] v_cmp_lt_u32 vcc, 63, v3",
        "[w64] s_and_saveexec_b64 s[10:11], vcc",
        "v_readfirstlane_b32 s5, v4",
        "s_mov_b32 s22, 9999",
        "v_writelane_b32 v19, s22, 63",
        "[w64] s_mov_b64 exec, s[10:11]",
        "v_mov_b32 v20, s5",
        "v_mov_b32 v21, v4",
        "s_mov_b32 s20, 7777",
        "v_writelane_b32 v21, s20, 5",
        "s_mov_b32 s20, 8888",
        "v_writelane_b32 v21, s20, 40",
        // a spilled number and a spilled lane mask
        "s_add_u32 s23, s6, 500",
        "v_writelane_b32 v22, s23, 2",
        "[w64] v_cmp_lt_u32 vcc, 31, v3",
        "v_writelane_b32 v22, vcc_lo, 0",
        "v_writelane_b32 v22, vcc_hi, 1",
        "[w64] v_cmp_lt_u32 vcc, 63, v3",
        "v_readlane_b32 s24, v22, 0",
        "v_readlane_b32 s25, v22, 1",
        "v_readlane_b32 s26, v22, 2",
        "[w64] v_cndmask_b32_e64 v23, 0, 1, s[24:25]",
        "v_mov_b32 v24, s26",
        // the lane `s_ff1` finds: 32, and 63 after an empty mask
        "[w64] v_cmp_lt_u32 s[32:33], 31, v3",
        "[w64] s_ff1_i32_b64 s44, s[32:33]",
        "v_readlane_b32 s5, v4, s44",
        "v_mov_b32 v25, s5",
        "[w64] v_cmp_lt_u32 s[32:33], 63, v3",
        "[w64] s_ff1_i32_b64 s44, s[32:33]",
        "v_readlane_b32 s5, v4, s44",
        "v_mov_b32 v26, s5",
    ];
    let results = [
        "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v20", "v19", "v21", "v23",
        "v24", "v25", "v26",
    ];
    check(&body, &results, |w, l| {
        let v4 = |lane: u32| 1000 + 64 * w + lane;
        vec![
            v4(0),
            v4(31),
            v4(32),
            v4(63),
            v4((21 * w + 7) & 63),
            v4(0),
            v4(32),
            v4(41),
            v4(3),
            v4(0),
            if l == 63 { 9999 } else { 0 },
            match l {
                5 => 7777,
                40 => 8888,
                _ => v4(l),
            },
            u32::from(l > 31),
            500 + w,
            v4(32),
            v4(63),
        ]
    });
}

/// `v_mbcnt`, `s_bcnt1` and `s_ff1` on the two mask words, masks read as data, votes on
/// masks and `WaveIsFirstLane`.
#[test]
fn paired_mask_counts_on_a_device() {
    let body = [
        // s[30:31]: the even lanes; s[32:33]: the upper half; s[34:35]: none; s[36:37]:
        // lanes past 40 + wave
        "v_and_b32 v5, 1, v3",
        "[w64] v_cmp_eq_u32 s[30:31], 0, v5",
        "[w64] v_cmp_lt_u32 s[32:33], 31, v3",
        "[w64] v_cmp_lt_u32 s[34:35], 63, v3",
        "v_add_nc_u32 v6, 40, v2",
        "[w64] v_cmp_lt_u32 s[36:37], v6, v3",
        "[w64] s_bcnt1_i32_b64 s4, s[30:31]",
        "v_mov_b32 v10, s4",
        "[w64] s_bcnt1_i32_b64 s4, s[32:33]",
        "v_mov_b32 v11, s4",
        "[w64] s_bcnt1_i32_b64 s4, s[34:35]",
        "v_mov_b32 v12, s4",
        "[w64] s_bcnt1_i32_b64 s4, s[36:37]",
        "v_mov_b32 v13, s4",
        "[w64] s_bcnt1_i32_b64 s4, exec",
        "v_mov_b32 v14, s4",
        "[w64] s_ff1_i32_b64 s4, s[30:31]",
        "v_mov_b32 v15, s4",
        "[w64] s_ff1_i32_b64 s4, s[32:33]",
        "v_mov_b32 v16, s4",
        "[w64] s_ff1_i32_b64 s4, s[34:35]",
        "v_mov_b32 v17, s4",
        "[w64] s_ff1_i32_b64 s4, s[36:37]",
        "v_mov_b32 v18, s4",
        // mbcnt over 0, -1, the even lanes and the lanes past 40 + wave
        "v_mbcnt_lo_u32_b32 v19, 0, 5",
        "v_mbcnt_hi_u32_b32 v19, 0, v19",
        "v_mbcnt_lo_u32_b32 v20, -1, 0",
        "v_mbcnt_hi_u32_b32 v20, -1, v20",
        "v_mbcnt_lo_u32_b32 v21, s30, 0",
        "v_mbcnt_hi_u32_b32 v21, s31, v21",
        "v_mbcnt_lo_u32_b32 v22, s36, 0",
        "v_mbcnt_hi_u32_b32 v22, s37, v22",
        "v_mbcnt_lo_u32_b32 v23, s32, 7",
        // the mask words as data
        "v_mov_b32 v24, s36",
        "v_mov_b32 v25, s37",
        "v_and_b32 v26, s37, v4",
        "[w64] v_cndmask_b32_e64 v27, 7, 9, s[30:31]",
        // votes
        "[w64] s_cmp_eq_u64 s[34:35], 0",
        "s_cselect_b32 s5, 1, 0",
        "v_mov_b32 v28, s5",
        "[w64] s_cmp_eq_u64 s[32:33], 0",
        "s_cselect_b32 s5, 1, 0",
        "v_mov_b32 v29, s5",
        "[w64] s_cmp_lg_u64 s[36:37], s[32:33]",
        "s_cselect_b32 s5, 1, 0",
        "v_mov_b32 v31, s5",
        // the first lane EXEC lets run, of the upper half
        "[w64] s_mov_b64 exec, s[32:33]",
        "v_mbcnt_lo_u32_b32 v32, -1, 0",
        "v_mbcnt_hi_u32_b32 v32, -1, v32",
        "[w64] s_ff1_i32_b64 s6, exec",
        "[w64] v_cmp_eq_u32 vcc, s6, v32",
        "[w64] v_cndmask_b32_e32 v33, 0, v4, vcc",
        "[w64] s_mov_b64 exec, s[40:41]",
        // a compare and a rank under the upper half: the other lanes are out of the mask
        // and keep their VGPR
        "v_mov_b32 v34, 3",
        "[w64] s_mov_b64 exec, s[32:33]",
        "[w64] v_cmp_eq_u32 s[38:39], 0, v5",
        "v_mbcnt_lo_u32_b32 v34, -1, 0",
        "[w64] s_mov_b64 exec, s[40:41]",
        "[w64] s_bcnt1_i32_b64 s4, s[38:39]",
        "v_mov_b32 v35, s4",
        "[w64] s_ff1_i32_b64 s4, s[38:39]",
        "v_mov_b32 v36, s4",
    ];
    let results = [
        "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
        "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v31", "v33", "v34", "v35", "v36",
    ];
    check(&body, &results, |w, l| {
        let below = |mask: u64| (mask & ((1u64 << l) - 1)).count_ones();
        let even = 0x5555_5555_5555_5555u64;
        let past = !0u64 << (41 + w);
        let low =
            |a: u32, mask: u64| a + (mask & u64::from(u32::MAX) & ((1u64 << l) - 1)).count_ones();
        vec![
            32,
            32,
            0,
            23 - w,
            64,
            0,
            32,
            u32::MAX,
            41 + w,
            5,
            l,
            below(even),
            below(past),
            // the low word of the upper half is zero
            low(7, !0u64 << 32),
            past as u32,
            (past >> 32) as u32,
            (past >> 32) as u32 & (1000 + 64 * w + l),
            if l % 2 == 0 { 9 } else { 7 },
            1,
            0,
            1,
            if l == 32 { 1000 + 64 * w + l } else { 0 },
            if l >= 32 { 32 } else { 3 },
            16,
            32,
        ]
    });
}

/// Lane branches as wave branches with per-half EXEC, a scalar loop each wave runs a
/// different number of times with a `v_readfirstlane` inside, then an LDS exchange between
/// the waves across a barrier.
#[test]
fn paired_wave_branches_and_loops_on_a_device() {
    let body = [
        "v_mov_b32 v10, 0",
        // the upper half of wave 2 only: the other waves skip the region
        "[w64] v_cmp_eq_u32 s[30:31], 2, v2",
        "[w64] v_cmp_lt_u32 vcc, 31, v3",
        "[w64] s_and_b64 vcc, vcc, s[30:31]",
        "[w64] s_and_saveexec_b64 s[10:11], vcc",
        "[w64] s_cbranch_execz 4",
        "v_readfirstlane_b32 s5, v4",
        "v_add_nc_u32 v10, 100, v10",
        "v_add_nc_u32 v10, s5, v10",
        "[w64] s_mov_b64 exec, s[10:11]",
        // wave w adds 64 w + i for i in 0 ..= w, read from its first lane
        "v_readfirstlane_b32 s7, v2",
        "s_mov_b32 s6, 0",
        "s_mov_b32 s8, 0",
        "v_add_nc_u32 v9, s6, v0",
        "v_readfirstlane_b32 s9, v9",
        "s_add_u32 s8, s8, s9",
        "s_add_u32 s6, s6, 1",
        "s_cmp_le_u32 s6, s7",
        "s_cbranch_scc1 -6",
        "v_mov_b32 v11, s8",
        // lane 63 leaves the total for its wave, every lane reads the next wave's
        "v_lshlrev_b32 v12, 2, v2",
        "[w64] v_cmp_eq_u32 vcc, 63, v3",
        "[w64] s_and_saveexec_b64 s[10:11], vcc",
        "ds_write_b32 v12, v11",
        "[w64] s_mov_b64 exec, s[10:11]",
        "s_barrier",
        "v_add_nc_u32 v13, 1, v2",
        "v_and_b32 v13, 3, v13",
        "v_lshlrev_b32 v13, 2, v13",
        "ds_read_b32 v14, v13",
        // a waterfall: once for each value of `v7`, the lanes that hold it add it
        "v_and_b32 v7, 3, v3",
        "v_add_nc_u32 v7, v7, v2",
        "v_mov_b32 v15, 20",
        "v_readfirstlane_b32 s5, v7",
        "[w64] v_cmp_eq_u32 vcc, s5, v7",
        "[w64] s_and_saveexec_b64 s[44:45], vcc",
        "v_add_nc_u32 v15, s5, v15",
        "[w64] s_xor_b64 exec, exec, s[44:45]",
        "[w64] s_cbranch_execnz -6",
        "[w64] s_mov_b64 exec, s[40:41]",
    ];
    check(&body, &["v10", "v11", "v14", "v15"], |w, l| {
        let total = |w: u32| (0..=w).map(|i| 64 * w + i).sum::<u32>();
        vec![
            // the first lane of the region is lane 32
            if w == 2 && l >= 32 {
                100 + 1000 + 64 * w + 32
            } else {
                0
            },
            total(w),
            total((w + 1) % 4),
            20 + (l & 3) + w,
        ]
    });
}

/// The first lane of a pair with swapped words is refused, although pairing renames the
/// meaning that asks for the proof (`ExecFirst` becomes `MaskFirst`). The structurer
/// already rejects such a pair written in assembly, so the words are swapped in the IR.
#[test]
fn paired_refuses_the_first_lane_of_swapped_exec_words() {
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "v_and_b32 v3, 63, v0",
        "v_lshrrev_b32 v6, 3, v3",
        "v_mov_b32 v4, 0",
        "[w64] s_mov_b64 s[6:7], exec",
        // a loop the lanes leave at different trips
        "[w64] v_cmp_lt_u32 vcc, v4, v6",
        "[w64] s_and_b64 exec, exec, vcc",
        "v_add_nc_u32 v4, 1, v4",
        "[w64] s_ff1_i32_b64 s4, exec",
        "v_mov_b32 v8, s4",
        "[w64] s_cbranch_execnz -6",
        "[w64] s_mov_b64 exec, s[6:7]",
    ]);
    let p = cs_blob(&lines, &CsSpec::new(4 << 1, [64, 1, 1]));
    let (mut f, mut s) = built(&p);
    assert!(
        s.masks.lanes.values().any(|u| *u == LaneUse::ExecFirst),
        "{:?}",
        s.masks.lanes
    );
    for i in f.blocks.iter_mut().flat_map(|b| &mut b.insts) {
        if i.instr.name() == "s_ff1_i32_b64" {
            i.srcs[0].swap(0, 1);
        }
    }
    let e = io::prepare_paired(&f, &mut s, 32, p.record().unwrap()).unwrap_err();
    assert!(e.1.contains("canonical console low/high words"), "{}", e.1);
    assert!(!s.paired);
}

/// The paired form is tried only where every other path refuses.
#[test]
fn paired_form_comes_after_the_other_paths() {
    // one wave of 64: the cooperative path takes it
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "v_readfirstlane_b32 s5, v0",
        "v_mov_b32 v4, s5",
        "v_lshlrev_b32 v8, 2, v0",
        "buffer_store_dword v4, v8, s[12:15], 0 offen",
    ]);
    let p = cs_blob(&lines, &CsSpec::new(4 << 1, [64, 1, 1]));
    let (f, mut s) = built(&p);
    io::prepare_stage_wave(&f, &mut s, 32, p.record().unwrap(), true).unwrap();
    assert!(!s.paired);
}

/// A rank in a mask that 32-lane subgroups refuse keeps the native wave64 path where the
/// device can require 64: it is paired only where it cannot.
#[test]
fn paired_leaves_a_mask_rank_to_native_wave64() {
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "s_mov_b32 s0, 0",
        "[w64] v_cmp_lt_u32 vcc, 3, v0",
        "[w64] s_and_saveexec_b64 s[2:3], vcc",
        "s_cbranch_execz 8",
        "[w64] s_mov_b64 s[18:19], exec",
        "[w64] v_mbcnt_lo_u32_b32 v1, s18, s0",
        "[w64] v_mbcnt_hi_u32_b32 v1, s19, v1",
        "s_add_u32 s0, s0, 1",
        "s_cmp_lt_u32 s0, 4",
        "s_cbranch_scc1 -8",
        "[w64] s_mov_b64 exec, s[2:3]",
        "v_mov_b32 v4, v1",
        "v_lshlrev_b32 v8, 2, v0",
        "buffer_store_dword v4, v8, s[12:15], 0 offen",
    ]);
    let p = cs_blob(&lines, &CsSpec::new(4 << 1, [128, 1, 1]));
    let at = |size, full_waves_64| {
        let host = crate::shader::spirv::Host {
            paired_waves: true,
            full_waves_64,
            ..Default::default()
        };
        io::translate_stage_on(&p, &[], None, size, host).map_err(|e| e.to_string())
    };
    let Err(e) = at(32, true) else {
        panic!("left to the retry on 64");
    };
    assert!(e.contains("a wave64 program with a rank in a mask"), "{e}");
    assert_eq!(at(64, true).unwrap().full_subgroups, 64);
    assert_eq!(at(32, false).unwrap().full_subgroups, 32);
}

/// `ds_swizzle` in every mode, a DPP quad permutation and row shift and `ds_bpermute` all stay
/// inside their 32-lane half; a source EXEC leaves out reads 0.
#[test]
fn paired_shuffles_within_a_half_on_a_device() {
    let body = [
        // broadcast lanes 31 and 5, xor 1, quad reversal, rotate 3 both ways, bit reversal
        "ds_swizzle_b32 v10, v4 offset:0x3e0",
        "ds_swizzle_b32 v11, v4 offset:0xa0",
        "ds_swizzle_b32 v12, v4 offset:0x41f",
        "ds_swizzle_b32 v13, v4 offset:0x801b",
        "ds_swizzle_b32 v14, v4 offset:0xc060",
        "ds_swizzle_b32 v15, v4 offset:0xc460",
        "ds_swizzle_b32 v16, v4 offset:0xe000",
        "v_mov_b32_dpp v17, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
        "v_mov_b32_dpp v18, v4 row_shr:3 row_mask:0xf bank_mask:0xf bound_ctrl:1",
        // the address names a lane of the other half: it wraps inside its own
        "v_sub_nc_u32 v5, 31, v3",
        "v_lshlrev_b32 v5, 2, v5",
        "ds_bpermute_b32 v19, v5, v4",
        "v_add_nc_u32 v6, 32, v3",
        "v_lshlrev_b32 v6, 2, v6",
        "ds_bpermute_b32 v20, v6, v4",
        // lanes 1 mod 4 are out: they keep 7, and reading them gives 0
        "v_mov_b32 v21, 7",
        "v_mov_b32 v22, 7",
        "v_and_b32 v7, 3, v3",
        "[w64] v_cmp_ne_u32 vcc, 1, v7",
        "[w64] s_and_saveexec_b64 s[10:11], vcc",
        "ds_swizzle_b32 v21, v4 offset:0x41f",
        "ds_bpermute_b32 v22, v5, v4",
        "[w64] s_mov_b64 exec, s[10:11]",
    ];
    let results = [
        "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
    ];
    check(&body, &results, |w, l| {
        let (half, i) = (l & 32, l & 31);
        let at = |i: u32| 1000 + 64 * w + half + i;
        let on = |i: u32| (half + i) % 4 != 1;
        let masked = |i: u32| if on(i) { at(i) } else { 0 };
        vec![
            at(31),
            at(5),
            at(i ^ 1),
            at((i & !3) | (3 - (i & 3))),
            at((i + 3) & 31),
            at((i + 29) & 31),
            at(i.reverse_bits() >> 27),
            at(i ^ 1),
            if i % 16 >= 3 { at(i - 3) } else { 0 },
            at(31 - i),
            at(i),
            if on(i) { masked(i ^ 1) } else { 7 },
            if on(i) { masked(31 - i) } else { 7 },
        ]
    });
}

/// Integer reductions over the whole wave, each half's inactive lanes left out, over values
/// that reach the sign bit and wrap.
#[test]
fn paired_integer_reductions_on_a_device() {
    for (name, identity, op) in [
        ("v_add_nc_u32", "0", WaveOp::IAdd),
        ("v_min_u32", "-1", WaveOp::UMin),
        ("v_max_u32", "0", WaveOp::UMax),
        ("v_min_i32", "0x7fffffff", WaveOp::SMin),
        ("v_max_i32", "0x80000000", WaveOp::SMax),
        ("v_and_b32", "-1", WaveOp::And),
        ("v_or_b32", "0", WaveOp::Or),
        ("v_xor_b32", "0", WaveOp::Xor),
    ] {
        let section = super::super::crosslane::reduction(name, identity);
        let mut body = vec![
            "v_mov_b32 v40, v0",
            "v_mul_lo_u32 v0, 0x9e3779b9, v40",
            "v_mov_b32 v11, 7",
            "[w64] v_cmp_lt_u32 vcc, 3, v40",
            "[w64] s_and_saveexec_b64 s[2:3], vcc",
        ];
        body.extend(section.iter().map(String::as_str));
        body.extend([
            "v_mov_b32 v11, v3",
            "[w64] s_mov_b64 exec, s[40:41]",
            "v_mov_b32 v10, s7",
            "v_mov_b32 v0, v40",
        ]);
        check_direct(&body, &["v10", "v11"], |w, l| {
            let want = (64 * w..64 * w + 64)
                .filter(|&t| t > 3)
                .map(|t| t.wrapping_mul(0x9e37_79b9))
                .fold(super::super::identity(op), |a, b| {
                    super::super::group_step(op, a, b)
                });
            vec![want, if 64 * w + l > 3 { want } else { 7 }]
        });
    }
}

/// Inclusive and exclusive prefix sums continue from the lower half into the upper one.
#[test]
fn paired_integer_scans_on_a_device() {
    let value = |t: u32| t.wrapping_mul(0x9e37_79b9);
    let head = [
        "v_mov_b32 v40, v0",
        "v_mul_lo_u32 v0, 0x9e3779b9, v40",
        "v_mov_b32 v10, 0",
        "[w64] v_cmp_lt_u32 vcc, 3, v40",
        "[w64] s_and_saveexec_b64 s[2:3], vcc",
    ];
    let tail = ["[w64] s_mov_b64 exec, s[40:41]", "v_mov_b32 v0, v40"];
    // the lanes before lane `l` of wave `w` that EXEC holds
    let before = move |w: u32, l: u32| {
        (64 * w..64 * w + l)
            .filter(|&t| t > 3)
            .map(value)
            .fold(0u32, u32::wrapping_add)
    };
    let mut body = head.to_vec();
    body.extend(super::super::cooperative::WAVE64_PREFIX_SUM);
    body.push("v_mov_b32 v10, v2");
    body.extend(tail);
    check_direct(&body, &["v10"], |w, l| {
        vec![if 64 * w + l > 3 { before(w, l) } else { 0 }]
    });
    let mut body = head.to_vec();
    body.extend(super::super::cooperative::cooperative_sum_section());
    body.extend(["v_mov_b32 v10, v4", "v_mov_b32 v11, v5"]);
    body.extend(tail);
    body.insert(3, "v_mov_b32 v11, 0");
    check_direct(&body, &["v10", "v11"], |w, l| {
        if 64 * w + l > 3 {
            // this section has no identity for the lanes EXEC leaves out: all count
            let all = |n: u32| {
                (64 * w..64 * w + n)
                    .map(value)
                    .fold(0u32, u32::wrapping_add)
            };
            vec![all(l + 1), all(64)]
        } else {
            vec![0, 0]
        }
    });
}

/// The shape of a wave prefix sum over the group: in each half an inclusive sum by five
/// swizzle broadcasts, the lower total added to the upper half, lane 63 leaving the wave's
/// total in LDS, a barrier, then each wave loops over the totals of the waves before it.
#[test]
fn paired_group_prefix_sum_across_four_waves_on_a_device() {
    let mut body = vec!["v_mov_b32 v6, v4".to_string()];
    // the mask of each step is a number, as the console compiler writes it
    for (word, offset) in [
        (0xaaaa_aaaau32, 30),
        (0xcccc_cccc, 60),
        (0xf0f0_f0f0, 120),
        (0xff00_ff00, 240),
        (0xffff_0000, 480),
    ] {
        body.extend([
            format!("ds_swizzle_b32 v5, v6 offset:{offset}"),
            format!("s_mov_b32 s20, {word:#x}"),
            format!("s_mov_b32 s21, {word:#x}"),
            "[w64] v_cndmask_b32_e64 v5, 0, v5, s[20:21]".into(),
            "v_add_nc_u32 v6, v6, v5".into(),
        ]);
    }
    body.extend(
        [
            "v_readlane_b32 s6, v6, 31",
            "s_mov_b32 s20, 0",
            "s_mov_b32 s21, -1",
            "[w64] v_cndmask_b32_e64 v5, 0, s6, s[20:21]",
            "v_add_nc_u32 v6, v6, v5",
            "v_lshlrev_b32 v12, 2, v2",
            "v_mbcnt_lo_u32_b32 v9, -1, 0",
            "v_mbcnt_hi_u32_b32 v9, -1, v9",
            "[w64] v_cmp_eq_u32 vcc, 63, v9",
            "[w64] s_and_saveexec_b64 s[10:11], vcc",
            "ds_write_b32 v12, v6",
            "[w64] s_mov_b64 exec, s[10:11]",
            "s_barrier",
            "v_readfirstlane_b32 s7, v2",
            "s_mov_b32 s8, 0",
            "s_mov_b32 s6, 0",
            "s_cmp_lt_u32 s6, s7",
            "s_cbranch_scc0 9",
            "v_mov_b32 v13, s6",
            "v_lshlrev_b32 v13, 2, v13",
            "ds_read_b32 v14, v13",
            "v_readfirstlane_b32 s9, v14",
            "s_add_u32 s8, s8, s9",
            "s_add_u32 s6, s6, 1",
            "s_cmp_lt_u32 s6, s7",
            "s_cbranch_scc1 -9",
            "v_add_nc_u32 v10, s8, v6",
        ]
        .map(String::from),
    );
    let body: Vec<&str> = body.iter().map(String::as_str).collect();
    check(&body, &["v6", "v10"], |w, l| {
        let sum = |end: u32| (0..end).map(|t| 1000 + t).sum::<u32>();
        let n = 64 * w + l + 1;
        vec![sum(n) - sum(64 * w), sum(n)]
    });
}

/// The LDS read-modify-writes without a SPIR-V atomic, per lane on its own word, and a
/// compare-and-swap all 64 lanes of a wave race for.
#[test]
fn paired_lds_atomics_on_a_device() {
    let body = [
        "v_lshlrev_b32 v8, 2, v0",
        // lane l starts at l & 7
        "v_and_b32 v5, 7, v3",
        "ds_write_b32 v8, v5",
        "v_mov_b32 v6, 4",
        "ds_inc_rtn_u32 v10, v8, v6",
        "ds_read_b32 v11, v8",
        "ds_write_b32 v8, v5",
        "ds_dec_rtn_u32 v12, v8, v6",
        "ds_read_b32 v13, v8",
        "ds_write_b32 v8, v5",
        "ds_rsub_rtn_u32 v14, v8, v6",
        "ds_read_b32 v15, v8",
        "ds_write_b32 v8, v5",
        "v_mov_b32 v7, 5",
        "ds_mskor_rtn_b32 v16, v8, v7, v6",
        "ds_read_b32 v17, v8",
        "ds_write_b32 v8, v5",
        // lanes whose word is 3 swap in 77
        "v_mov_b32 v6, 3",
        "v_mov_b32 v7, 77",
        "ds_cmpst_rtn_b32 v18, v8, v6, v7",
        "ds_read_b32 v19, v8",
    ];
    let results = [
        "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
    ];
    check_direct(&body, &results, |_, l| {
        let x = l & 7;
        vec![
            x,
            if x >= 4 { 0 } else { x + 1 },
            x,
            if x == 0 || x > 4 { 4 } else { x - 1 },
            x,
            4u32.wrapping_sub(x),
            x,
            (x & !5) | 4,
            x,
            if x == 3 { 77 } else { x },
        ]
    });
}

/// One word per wave: exactly one lane finds it empty, every other one reads the winner.
#[test]
fn paired_lds_compare_swap_elects_one_lane_per_wave_on_a_device() {
    let body = [
        "v_mov_b32 v6, 0",
        "v_lshlrev_b32 v7, 2, v2",
        "v_add_nc_u32 v5, 1000, v0",
        // LDS starts undefined
        "ds_write_b32 v7, v6",
        "s_barrier",
        "ds_cmpst_rtn_b32 v10, v7, v6, v5",
        "s_barrier",
        "ds_read_b32 v11, v7",
    ];
    let t = paired(&lane_program(&body, &["v10", "v11"])).unwrap();
    let Some(out) = run(&t, 2 * LANES as usize) else {
        return;
    };
    for w in 0..LANES / 64 {
        let wave = (w * 64) as usize..(w * 64 + 64) as usize;
        let winner = out[LANES as usize + wave.start];
        assert!((1000 + w * 64..1064 + w * 64).contains(&winner), "{winner}");
        for n in wave {
            let mine = 1000 + n as u32;
            let want = if mine == winner { 0 } else { winner };
            assert_eq!(
                [out[n], out[LANES as usize + n]],
                [want, winner],
                "lane {n}"
            );
        }
    }
}
