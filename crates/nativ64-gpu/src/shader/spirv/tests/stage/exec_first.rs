use super::*;

/// 256 lanes (four console waves) where only lanes 5 and 40 of each wave pass a per-lane skip.
/// In the region the first lane of EXEC (`s_ff1` of the entry EXEC and the current one) is
/// elected against the console lane index, and the elected lane stores a 1 at its own slot.
/// Lane 5 is in the lower half of its wave and lane 40 in the upper one: a host subgroup of 32
/// that elected on its own half would elect both.
fn elected_after_a_skip() -> ParsedShader {
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "v_lshlrev_b32 v1, 2, v0",
        "[w64] s_mov_b64 s[2:3], exec",
        "v_and_b32 v5, 63, v0",
        "[w64] v_cmp_eq_u32 vcc, 5, v5",
        "[w64] v_cmp_eq_u32 s[6:7], 40, v5",
        "[w64] s_or_b64 vcc, vcc, s[6:7]",
        "[w64] s_and_b64 exec, exec, vcc",
        "s_cbranch_execz 10",
        "[w64] s_and_b64 s[0:1], s[2:3], exec",
        "[w64] s_ff1_i32_b64 s8, s[0:1]",
        "[w64] v_mbcnt_lo_u32_b32 v6, -1, 0",
        "[w64] v_mbcnt_hi_u32_b32 v6, -1, v6",
        "[w64] v_cmpx_eq_i32 s8, v6",
        "v_mov_b32 v7, 1",
        "buffer_store_dword v7, v1, s[12:15], 0 offen",
    ]);
    cs_blob(&lines, &CsSpec::new(4 << 1, [256, 1, 1]))
}

#[test]
fn a_first_lane_after_a_skip_elects_over_both_halves_of_each_wave() {
    for sg in [32, 64] {
        let p = elected_after_a_skip();
        let t = io::translate_stage(&p, &[], None, sg).unwrap_or_else(|e| panic!("{sg}: {e}"));
        validate(&t.words);
        let Some(g) = device() else { continue };
        // Run only at a subgroup size the device may use: a wider translation assumes the
        // host subgroup stands for the whole console wave, which narrower hardware
        // subgroups cannot honour (production always translates at the device's size).
        let (min, max) = g.subgroup_sizes;
        if !(min..=max).contains(&sg) {
            continue;
        }
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (out, _) = g
            .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 256)
            .unwrap();
        for (lane, v) in out.iter().enumerate() {
            let want = u32::from(lane % 64 == 5);
            assert_eq!(*v, want, "subgroup {sg}, lane {lane}");
        }
    }
}
