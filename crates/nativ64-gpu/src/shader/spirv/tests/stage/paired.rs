use super::*;
use crate::shader::structure::pair_waves;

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
    // shuffles within a half are not lowered yet
    let mut lines = CS_BUFFER.to_vec();
    lines.push("ds_swizzle_b32 v1, v0 offset:0x8000");
    let e = paired(&cs_blob(&lines, &CsSpec::new(4 << 1, [64, 1, 1]))).unwrap_err();
    assert!(e.contains("a shuffle within a half"), "{e}");
    let p = cs_blob(&CS_BUFFER, &CsSpec::new(4 << 1, [96, 1, 1]));
    let e = paired(&p).unwrap_err();
    assert!(e.contains("partial"), "{e}");
    let (f, mut s) = built(&program(128));
    let p = program(128);
    let e = io::prepare_paired(&f, &mut s, 64, p.record().unwrap()).unwrap_err();
    assert!(e.1.contains("host subgroups of 32"), "{}", e.1);
    assert!(!s.paired);
}
