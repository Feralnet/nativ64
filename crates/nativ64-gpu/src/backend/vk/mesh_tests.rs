//! Synthetic programs only: exercise translation, pipeline creation and pixel readback.
use super::draw::tests::{clear, constants, floats, pixel, state, stream, title_memory, TRIANGLE};
use super::mesh::{groups, Support};
use super::replay::tests::{rtv, texture};
use super::tests::{gpu_changes_lock, gpu_or_skip};
use super::{Gpu, VkBackend};
use crate::d3d12::command::{Command, RootView};
use crate::d3d12::pipeline::{create_stream, PIPELINE_IIDS};
use crate::shader::container::XDAT_NATIVE;
use crate::shader::spirv::tests::stage;

fn put32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// A one-part DXBC container with a native XDAT entry. The production parser reads
/// the complete wire representation; no private translator test helpers are needed.
fn native_blob(kind: u32, payload: &[u8]) -> Vec<u8> {
    let mut unpacked = b"FSSM".to_vec();
    unpacked.extend(0x101u32.to_le_bytes());
    unpacked.extend((payload.len() as u64).to_le_bytes());
    unpacked.extend(payload);
    let packed = miniz_oxide::deflate::compress_to_vec_zlib(&unpacked, 6);
    let mut native = b"XBCH".to_vec();
    native.extend(3u32.to_le_bytes());
    native.extend((packed.len() as u64).to_le_bytes());
    native.extend((unpacked.len() as u64).to_le_bytes());
    native.extend(packed);
    let mut part = vec![0u8; 48];
    put32(&mut part, 0, kind << 16 | 0x66);
    part[8..12].copy_from_slice(b"DXIL");
    put32(&mut part, 12, 0x106);
    part[24..28].copy_from_slice(b"XDAT");
    put32(&mut part, 28, 1);
    put32(&mut part, 32, 36);
    put32(&mut part, 36, XDAT_NATIVE);
    put32(&mut part, 40, 48);
    put32(&mut part, 44, native.len() as u32);
    part.extend(native);
    let words = part.len() as u32 / 4;
    put32(&mut part, 4, words);
    let signature_source = stage::draw_vs_pulling_with_outputs();
    let signature = crate::shader::container::Container::parse(&signature_source)
        .unwrap()
        .part(b"OSG1")
        .unwrap()
        .to_vec();
    let mut blob = vec![0u8; 40];
    blob[..4].copy_from_slice(b"DXBC");
    put32(&mut blob, 20, 1);
    put32(
        &mut blob,
        24,
        56 + part.len() as u32 + signature.len() as u32,
    );
    put32(&mut blob, 28, 2);
    put32(&mut blob, 32, 40);
    put32(&mut blob, 36, 48 + part.len() as u32);
    blob.extend(b"DXIL");
    blob.extend((part.len() as u32).to_le_bytes());
    blob.extend(part);
    blob.extend(b"OSG1");
    blob.extend((signature.len() as u32).to_le_bytes());
    blob.extend(signature);
    blob
}

fn direct(x: u32) -> Command {
    Command::DispatchMesh { x, y: 1, z: 1 }
}

fn extended(x: u32) -> Command {
    Command::DispatchMeshX {
        x,
        flags: 0,
        indirect: 0,
        payload: 0,
    }
}

/// 128 lanes, three vertices and one triangle; positions pulled from graphics root 0.
/// Encodings are the project's LLVM-measured synthetic ISA fixtures.
fn mesh_blob() -> Vec<u8> {
    mesh_blob_with_outputs(false)
}

fn mesh_blob_with_outputs(linked: bool) -> Vec<u8> {
    mesh_blob_shaped(linked, &Shape::default())
}

/// What the synthetic mesh program varies: its record (lanes, declared vertices and
/// primitives), the `m0` of its allocation request, its primitive export and whether only lane
/// 0 exports one.
struct Shape {
    lanes: u8,
    vertices: u8,
    primitives: u8,
    m0: u32,
    prim: u32,
    lane0_prim: bool,
}

impl Default for Shape {
    fn default() -> Self {
        Shape {
            lanes: 128,
            vertices: 3,
            primitives: 1,
            m0: 0x1003,
            prim: 0x200400,
            lane0_prim: false,
        }
    }
}

fn mesh_blob_shaped(linked: bool, shape: &Shape) -> Vec<u8> {
    let mut lines = vec![
        "s_bfe_u32 s3, s3, 0x40018",
        "v_mbcnt_lo_u32_b32 v0, -1, 0",
        "v_mbcnt_hi_u32_b32 v0, -1, v0",
        "v_lshl_add_u32 v0, s3, 6, v0",
        "s_mov_b32 s0, s8",
        "s_or_b32 s1, s9, 0x10000",
        "s_mov_b32 s2, -1",
        "s_mov_b32 s3, 0x11014fac",
        "v_lshlrev_b32 v1, 4, v0",
        "buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen",
        "s_mov_b32 m0, 0x1003",
        "[w64] v_cmpx_eq_u32 0, v0",
        "s_cbranch_execz 1",
        "s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)",
        "s_mov_b64 exec, -1",
        "exp pos0, v4, v5, v6, v7 done",
        "v_mov_b32 v4, 0x200400",
        "exp prim, v4, off, off, off done",
    ];
    if shape.lane0_prim {
        // positions from every lane, then the allocation and a primitive from lane 0 only
        lines.splice(
            10..,
            [
                "s_mov_b32 m0, 0x1003",
                "exp pos0, v4, v5, v6, v7 done",
                "[w64] v_cmpx_eq_u32 0, v0",
                "s_cbranch_execz 1",
                "s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)",
                "v_mov_b32 v4, 0x200400",
                "exp prim, v4, off, off, off done",
            ],
        );
    }
    if linked {
        lines.splice(
            15..15,
            [
                "v_mul_f32 v8, 0.5, v4",
                "v_mul_f32 v9, 0.5, v5",
                "v_add_f32 v8, 0.5, v8",
                "v_add_f32 v9, 0.5, v9",
                "v_mov_b32 v10, 1.0",
                "v_mov_b32 v11, 0",
                "exp param0, v8, v9, v11, v10",
                "exp param1, v11, v11, v10, v10 done",
            ],
        );
    }
    let fixtures = include_str!("../../shader/spirv/fixtures.txt");
    let mut code = vec![0u8; 24];
    for line in lines {
        let hex = fixtures
            .lines()
            .find_map(|l| {
                let (hex, text) = l.split_once('\t')?;
                (text == line).then_some(hex)
            })
            .unwrap_or_else(|| panic!("missing fixture {line}"));
        // the two literals the shape sets (the fixture's last dword)
        let literal = match line {
            "s_mov_b32 m0, 0x1003" => Some(shape.m0),
            "v_mov_b32 v4, 0x200400" => Some(shape.prim),
            _ => None,
        };
        let hex = match literal {
            Some(v) => format!(
                "{}{}",
                &hex[..hex.len() - 8],
                v.to_le_bytes()
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            ),
            None => hex.to_string(),
        };
        code.extend(
            (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()),
        );
    }
    code.extend([0, 0, 0x81, 0xbf]);
    let mut p = vec![0u8; 0x2000];
    p[..8].copy_from_slice(&6u64.to_le_bytes());
    for slot in [8, 16, 24, 32, 40, 48, 72, 96] {
        p[slot..slot + 8].copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());
    }
    p[0x48..0x50].copy_from_slice(&0x1600u64.to_le_bytes());
    p[0x1628..0x1630].copy_from_slice(&0x210u64.to_le_bytes());
    put32(&mut p, 0x210, 1); // root descriptor
    put32(&mut p, 0x218, 2); // two user dwords
    p[0x1c00..0x1c00 + code.len()].copy_from_slice(&code);
    p[0x1600..0x1608].copy_from_slice(&0x1c00u64.to_le_bytes());
    p[0x1608..0x1610].copy_from_slice(&(code.len() as u64).to_le_bytes());
    p[0x1638..0x163c].copy_from_slice(&1u32.to_le_bytes());
    p[0x163c..0x1640].copy_from_slice(&0u32.to_le_bytes()); // no used-resource rows
    p[0x164c..0x1650].copy_from_slice(&0u32.to_le_bytes()); // no LDS
    p[0x220] = 0; // first user dword: mesh s8
    p[0x221] = 0; // graphics root descriptor 0
    let e = 0x1600 + 0x54;
    put32(&mut p, e + 0x188, if linked { 2 } else { 0 });
    if linked {
        p[e + 0xc8..e + 0xd4].copy_from_slice(&[6, 1, 0, 0, 0, 0, 6, 2, 1, 0, 0, 0]);
    }
    p[e + 0x448..e + 0x450].copy_from_slice(&[
        shape.lanes,
        0,
        shape.vertices,
        0,
        shape.primitives,
        0,
        2,
        2,
    ]);
    native_blob(13, &p)
}

fn pipeline(mesh: &[u8], depth: bool, amplification: bool) -> usize {
    let ps = if depth {
        vec![]
    } else {
        stage::draw_ps_writing_root_constants()
    };
    pipeline_with_pixel(mesh, &ps, depth, amplification)
}

fn pipeline_with_pixel(mesh: &[u8], ps: &[u8], depth: bool, amplification: bool) -> usize {
    let mut bytes = stream(mesh, ps, None, depth);
    bytes[..4].copy_from_slice(&24u32.to_le_bytes()); // replace the VS subobject by MS
    let mut empty = vec![0u8; 0x68];
    empty[..8].copy_from_slice(&6u64.to_le_bytes());
    for slot in [8, 16, 24, 32, 40, 48, 72, 96] {
        empty[slot..slot + 8].copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());
    }
    let amplification_blob = native_blob(14, &empty);
    if amplification {
        let at = bytes.len();
        bytes.resize(at + 24, 0);
        bytes[at..at + 4].copy_from_slice(&23u32.to_le_bytes());
        bytes[at + 8..at + 16].copy_from_slice(&(amplification_blob.as_ptr() as u64).to_le_bytes());
        bytes[at + 16..at + 24].copy_from_slice(&(amplification_blob.len() as u64).to_le_bytes());
    }
    let desc = [bytes.len(), bytes.as_ptr() as usize];
    let mut out = std::ptr::null_mut();
    // SAFETY: the stream and stage bytes remain live through creation, which copies them.
    assert_eq!(
        unsafe { create_stream(std::ptr::null_mut(), &desc, &PIPELINE_IIDS[0], &mut out) },
        0
    );
    out as usize
}

fn memory() -> u64 {
    let mut bytes = floats(&TRIANGLE);
    bytes.resize(128 * 16, 0); // every lane may load a position
    title_memory(&bytes)
}

fn args(pipe: usize, target: u64, address: u64) -> Vec<Command> {
    let mut list = state(pipe, target);
    list.retain(|c| !matches!(c, Command::Topology(_))); // mesh needs no IA topology
    list.push(Command::RootView {
        compute: false,
        view: RootView::Srv,
        slot: 0,
        address,
    });
    list.push(constants(1, [1.0, 0.0, 0.0, 1.0]));
    // Wrong compute roots must never feed a mesh dispatch.
    list.push(Command::RootView {
        compute: true,
        view: RootView::Srv,
        slot: 0,
        address: 0x10,
    });
    list
}

fn mesh_or_skip() -> Option<Gpu> {
    let g = gpu_or_skip()?;
    if g.mesh.is_none() {
        eprintln!("SKIPPED mesh render: VK_EXT_mesh_shader meshShader unavailable");
        return None;
    }
    Some(g)
}

#[test]
fn mesh_and_direct_x_render_with_graphics_roots_and_reuse_the_pipeline() {
    let _changes = gpu_changes_lock();
    let Some(g) = mesh_or_skip() else { return };
    let mut b = VkBackend::new(&g);
    let tex = texture(16, 16, 28, 1);
    let target = rtv(tex);
    let pipe = pipeline(&mesh_blob(), false, false);
    let mut list = clear(target, [0.0, 0.0, 1.0, 1.0]);
    list.extend(args(pipe, target, memory()));
    list.push(Command::Scissors(vec![[2, 3, 10, 12]]));
    list.push(direct(1));
    list.push(extended(1));
    b.execute(&[list]);
    assert_eq!(
        (
            b.stats.mesh_dispatches,
            b.stats.mesh_replayed,
            b.stats.mesh_skips.total()
        ),
        (2, 2, 0),
        "{:?}",
        b.stats
    );
    assert_eq!(b.draw.pipelines.built(), 1);
    let image = b.read_back(tex).expect("rendered target");
    assert_eq!(pixel(&image, 5, 5), [255, 0, 0, 255]);
    assert_eq!(pixel(&image, 0, 0), [0, 0, 255, 255]);
    b.execute(&[args(pipe, target, memory())
        .into_iter()
        .chain([direct(1)])
        .collect()]);
    assert_eq!((b.stats.mesh_replayed, b.draw.pipelines.built()), (3, 1));
}

/// Renders `shape`'s program once over a blue 8x8 target (red where it draws) with these
/// positions (per lane, clip space), on a device whose `mesh_alloc_counts` is `m0_counts`.
fn render_shape(
    shape: &Shape,
    positions: &[f32],
    m0_counts: bool,
) -> Option<super::replay::Readback> {
    let _changes = gpu_changes_lock();
    let mut g = mesh_or_skip()?;
    g.mesh_alloc_counts = m0_counts;
    let mut b = VkBackend::new(&g);
    let tex = texture(8, 8, 28, 1);
    let target = rtv(tex);
    let pipe = pipeline(&mesh_blob_shaped(false, shape), false, false);
    let mut bytes = floats(positions);
    bytes.resize(usize::from(shape.lanes) * 16, 0); // every lane may load a position
    let mut list = clear(target, [0.0, 0.0, 1.0, 1.0]);
    list.extend(args(pipe, target, title_memory(&bytes)));
    list.push(direct(1));
    b.execute(&[list]);
    assert_eq!(
        (b.stats.mesh_replayed, b.stats.mesh_skips.total()),
        (1, 0),
        "{:?}",
        b.stats
    );
    Some(b.read_back(tex).expect("rendered target"))
}

const RED: [u8; 4] = [255, 0, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];

#[test]
fn mesh_output_counts_are_the_declared_maxima_not_m0() {
    // the request allocates nothing; lane 0's full-screen triangle still draws
    let shape = Shape {
        m0: 0,
        ..Shape::default()
    };
    let Some(image) = render_shape(&shape, &TRIANGLE, false) else {
        return;
    };
    assert_eq!(pixel(&image, 4, 4), RED);
    // the old path (NATIV64_MESH_ALLOC_COUNTS=1) takes m0's zero counts and draws nothing
    let image = render_shape(&shape, &TRIANGLE, true).unwrap();
    assert_eq!(pixel(&image, 4, 4), BLUE);
}

#[test]
fn mesh_primitives_no_lane_exports_stay_culled() {
    // 64 lanes, six vertices and two primitives declared (and asked); lane 0 exports
    // (0, 1, 2), the left half, lane 1 no primitive although its vertices would cover all
    let shape = Shape {
        lanes: 64,
        vertices: 6,
        primitives: 2,
        m0: 0x2006,
        lane0_prim: true,
        ..Shape::default()
    };
    let mut positions = vec![0.0, -3.0, 0.0, 1.0, 0.0, 3.0, 0.0, 1.0, -3.0, 0.0, 0.0, 1.0];
    positions.extend(TRIANGLE);
    let Some(image) = render_shape(&shape, &positions, false) else {
        return;
    };
    assert_eq!(pixel(&image, 1, 4), RED);
    assert_eq!(pixel(&image, 6, 4), BLUE);
}

#[test]
fn a_mesh_primitive_naming_an_unwritten_vertex_draws_nothing() {
    // corner 0 is vertex 3; three vertices are declared
    let shape = Shape {
        prim: 0x200403,
        ..Shape::default()
    };
    let mut positions = TRIANGLE.to_vec();
    positions.extend([-1.0, 3.0, 0.0, 1.0]); // lane 3 has a position but writes no vertex
    let Some(image) = render_shape(&shape, &positions, false) else {
        return;
    };
    for (x, y) in [(1, 1), (4, 4), (6, 6)] {
        assert_eq!(pixel(&image, x, y), BLUE, "({x}, {y})");
    }
}

#[test]
fn mesh_refusals_are_counted_by_reason() {
    let _changes = gpu_changes_lock();
    let Some(g) = mesh_or_skip() else { return };
    let mut b = VkBackend::new(&g);
    let target = rtv(texture(8, 8, 28, 1));
    let pipe = pipeline(&mesh_blob(), false, false);
    b.execute(&[vec![direct(1)]]); // no pipeline: a state skip
    let bad = pipeline(&[0u8; 16], false, false);
    let mut list = args(bad, target, memory());
    list.push(direct(1));
    b.execute(&[list]); // translator refusal
    for (target, address, command) in [
        (0, memory(), direct(1)),
        (target, 0x10, direct(1)),
        (target, memory(), direct(u32::MAX)),
        (
            target,
            memory(),
            Command::DispatchMeshX {
                x: 1,
                flags: 0,
                indirect: 16,
                payload: 0,
            },
        ),
    ] {
        let mut list = args(pipe, target, address);
        list.push(command);
        b.execute(&[list]);
    }
    let s = b.stats.mesh_skips;
    assert_eq!(
        (
            b.stats.mesh_dispatches,
            b.stats.mesh_replayed,
            s.pipeline,
            s.memory,
            s.target,
            s.state
        ),
        (6, 0, 1, 1, 1, 3),
        "{:?}",
        b.stats
    );
}

#[test]
fn absent_mesh_support_refuses_the_pipeline_cleanly() {
    let _changes = gpu_changes_lock();
    let Some(mut g) = gpu_or_skip() else { return };
    g.mesh = None; // deterministic refusal even on a mesh-capable device
    let mut b = VkBackend::new(&g);
    let mut list = args(
        pipeline(&mesh_blob(), false, false),
        rtv(texture(8, 8, 28, 1)),
        memory(),
    );
    list.push(direct(1));
    b.execute(&[list]);
    assert_eq!((b.stats.mesh_replayed, b.stats.mesh_skips.pipeline), (0, 1));
}

#[test]
fn mesh_dimensions_and_unsupported_x_arguments_are_explicit() {
    assert_eq!(
        groups(&Command::DispatchMesh { x: 2, y: 3, z: 4 }).ok(),
        Some([2, 3, 4])
    );
    assert_eq!(groups(&extended(7)).ok(), Some([7, 1, 1]));
    for (flags, indirect, payload) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
        assert!(groups(&Command::DispatchMeshX {
            x: 7,
            flags,
            indirect,
            payload
        })
        .is_err());
    }
}

#[test]
fn mesh_group_limits_check_each_dimension_and_total_without_overflow() {
    let s = Support {
        task: true,
        mesh_count: [8; 3],
        mesh_total: 32,
        task_count: [2; 3],
        task_total: 4,
        invocations: 128,
        size: [128, 1, 1],
        vertices: 128,
        primitives: 128,
        shared: 32768,
        varying_locations: 32,
        output_bytes: 32768,
        vertex_granularity: 32,
    };
    assert!(s.check_groups([2, 4, 4], false).is_ok());
    assert!(s.check_groups([2, 4, 5], false).is_err());
    assert!(s.check_groups([9, 1, 1], false).is_err());
    assert!(s.check_groups([2, 2, 1], true).is_ok());
    assert!(s.check_groups([2, 2, 2], true).is_err());
    assert!(s.check_groups([u32::MAX; 3], false).is_err());
    assert!(s.check_groups([0, 1, 1], false).is_ok());
}

#[test]
fn declared_vertices_drop_to_the_constant_the_allocation_requests() {
    use crate::shader::{
        io::{self, StageIo},
        parse,
    };
    let vertices = |shape: Shape| {
        let parsed = parse(&mesh_blob_shaped(false, &shape)).unwrap();
        let Some(StageIo::Mesh(io)) = io::stage_io(&parsed, &[], None) else {
            unreachable!()
        };
        io.max_vertices
    };
    // a request for 6 of 100 declared vertices lowers the declaration to 6
    let shape = |m0, vertices| Shape {
        vertices,
        m0,
        ..Shape::default()
    };
    assert_eq!(vertices(shape(0x1006, 100)), 6);
    // a request above the declaration, or none, keeps the declaration
    assert_eq!(vertices(shape(0x1064, 100)), 100);
    assert_eq!(vertices(shape(0x1100, 100)), 100);
    assert_eq!(vertices(shape(0, 100)), 100);
}

#[test]
fn mesh_output_and_workgroup_limits_refuse_unsupported_shapes() {
    use crate::shader::{
        io::{self, StageIo},
        parse,
    };
    let parsed = parse(&mesh_blob()).unwrap();
    let StageIo::Mesh(io) = io::stage_io(&parsed, &[], None).unwrap() else {
        unreachable!()
    };
    let mut s = Support {
        task: false,
        mesh_count: [65535; 3],
        mesh_total: 65535,
        task_count: [0; 3],
        task_total: 0,
        invocations: 128,
        size: [128, 1, 1],
        vertices: 128,
        primitives: 128,
        shared: 32768,
        varying_locations: 32,
        output_bytes: 32768,
        vertex_granularity: 32,
    };
    s.check_io(&io).unwrap();
    s.check_outputs(&io).unwrap();
    s.output_bytes = 511; // three declared vertices reserve 32 slots, Position alone is 512 B
    assert!(s
        .check_outputs(&io)
        .unwrap_err()
        .contains("output reservation"));
    s.output_bytes = 32768;
    s.invocations = 32;
    assert!(s.check_io(&io).unwrap_err().contains("invocations"));
    s.invocations = 128;
    s.vertices = 2;
    assert!(s.check_io(&io).unwrap_err().contains("vertices"));
    s.vertices = 128;
    s.primitives = 0;
    assert!(s.check_io(&io).unwrap_err().contains("primitives"));
    s.primitives = 128;
    s.shared = 0;
    assert!(s.check_io(&io).unwrap_err().contains("shared"));
}

#[test]
fn amplification_without_translator_output_is_a_pipeline_refusal() {
    let _changes = gpu_changes_lock();
    let Some(g) = mesh_or_skip() else { return };
    let mut b = VkBackend::new(&g);
    let mut list = args(
        pipeline(&mesh_blob(), false, true),
        rtv(texture(8, 8, 28, 1)),
        memory(),
    );
    list.push(direct(1));
    b.execute(&[list]);
    assert_eq!((b.stats.mesh_replayed, b.stats.mesh_skips.pipeline), (0, 1));
}

#[test]
fn a_mesh_pipeline_without_a_pixel_stage_writes_depth() {
    use super::replay::tests::dsv;
    let _changes = gpu_changes_lock();
    let Some(g) = mesh_or_skip() else { return };
    let mut b = VkBackend::new(&g);
    let color = texture(8, 8, 28, 1);
    let target = rtv(color);
    let depth = texture(8, 8, 40, 2);
    let view = dsv(depth);
    let mut list = clear(target, [0.0, 0.0, 1.0, 1.0]);
    list.extend(args(pipeline(&mesh_blob(), true, false), target, memory()));
    list.push(Command::ClearDepthStencil {
        handle: view,
        view: crate::d3d12::descriptor::depth_stencil_view(view),
        flags: 1,
        depth: 1.0,
        stencil: 0,
        rects: vec![],
    });
    list.push(crate::d3d12::list_state::render_targets_command(
        1,
        vec![target],
        false,
        Some(view),
    ));
    list.push(direct(1));
    b.execute(&[list]);
    assert_eq!(
        (b.stats.mesh_replayed, b.stats.mesh_skips.total()),
        (1, 0),
        "{:?}",
        b.stats
    );
    let far_pipeline = super::draw::tests::pipeline_with(
        stage::draw_vs_pulling_from_a_root_buffer(),
        stage::draw_ps_writing_root_constants(),
        None,
        true,
    );
    let mut far_positions = TRIANGLE;
    for position in far_positions.chunks_mut(4) {
        position[2] = 0.5;
    }
    let mut far = state(far_pipeline, target);
    far.push(crate::d3d12::list_state::render_targets_command(
        1,
        vec![target],
        false,
        Some(view),
    ));
    far.push(Command::RootView {
        compute: false,
        slot: 0,
        view: RootView::Srv,
        address: title_memory(&floats(&far_positions)),
    });
    far.push(constants(1, [1.0, 0.0, 0.0, 1.0]));
    far.push(super::draw::tests::draw(3));
    b.execute(&[far]);
    assert_eq!(b.stats.drawn, 1, "{:?}", b.stats);
    let image = b.read_back(color).expect("colour target");
    assert_eq!(
        pixel(&image, 4, 4),
        [0, 0, 255, 255],
        "the mesh without a PS wrote depth, occluding the later red triangle"
    );
}

#[test]
fn mesh_residency_scans_graphics_tables_for_both_commands() {
    use crate::d3d12::descriptor::{create_unordered_access_view, registry_index_at};
    let _changes = gpu_changes_lock();
    let make_view = || {
        let tex = texture(4, 4, 28, 4);
        let table = title_memory(&[0u8; 4096]);
        // SAFETY: a live resource and a committed descriptor slot.
        unsafe {
            create_unordered_access_view(
                std::ptr::null_mut(),
                tex as *mut _,
                std::ptr::null_mut(),
                std::ptr::null(),
                table,
            );
            (table, registry_index_at(table).unwrap())
        }
    };
    let (gfx_table, gfx_index) = make_view();
    let (cs_table, cs_index) = make_view();
    for command in [direct(1), extended(1)] {
        let lists = [vec![
            Command::RootTable {
                compute: false,
                slot: 1,
                handle: gfx_table,
            },
            Command::RootTable {
                compute: true,
                slot: 1,
                handle: cs_table,
            },
            command,
        ]];
        let wanted = super::residency::scan(&lists, &mut Default::default(), Default::default());
        assert!(wanted.wanted.contains(&gfx_index));
        assert!(!wanted.wanted.contains(&cs_index));
    }
}

#[test]
fn mesh_outputs_link_to_pixel_inputs() {
    let _changes = gpu_changes_lock();
    let Some(g) = mesh_or_skip() else { return };
    let mut b = VkBackend::new(&g);
    let color = texture(16, 16, 28, 1);
    let target = rtv(color);
    let pipe = pipeline_with_pixel(
        &mesh_blob_with_outputs(true),
        &stage::draw_ps_reading_the_outputs(),
        false,
        false,
    );
    let mut list = args(pipe, target, memory());
    list.push(Command::DispatchMesh { x: 1, y: 2, z: 1 });
    b.execute(&[list]);
    assert_eq!(
        (b.stats.mesh_replayed, b.stats.mesh_skips.total()),
        (1, 0),
        "{:?}",
        b.stats
    );
    let image = b.read_back(color).unwrap();
    assert_eq!(pixel(&image, 4, 4)[2..], [255, 255]);
    assert!(
        pixel(&image, 4, 4)[0] < pixel(&image, 12, 4)[0],
        "the interpolated TEXCOORD.x increases across the target"
    );
}

#[test]
fn mesh_output_reservation_counts_the_packed_channels() {
    use crate::shader::{
        io::{self, StageIo},
        parse,
    };
    let parsed = parse(&mesh_blob()).unwrap();
    let StageIo::Mesh(mut io) = io::stage_io(&parsed, &[], None).unwrap() else {
        unreachable!()
    };
    let s = Support {
        task: false,
        mesh_count: [65535; 3],
        mesh_total: 65535,
        task_count: [0; 3],
        task_total: 0,
        invocations: 128,
        size: [128, 1, 1],
        vertices: 128,
        primitives: 128,
        shared: 32768,
        varying_locations: 32,
        output_bytes: 32768,
        vertex_granularity: 32,
    };
    io.max_vertices = 128;
    // 16 locations: 68 components, 34816 bytes with every location a vec4
    io.params = (0..16u8).map(|n| (n, u32::from(n))).collect();
    let pack = |chans: &[usize]| -> crate::shader::io::Packed {
        let mut p = [None; 4];
        for &c in chans {
            p[c] = Some((0, 0));
        }
        p
    };
    io.packs.clear();
    assert!(s.check_outputs(&io).unwrap_err().contains("68 components"));
    // six three-channel and one two-channel locations: 60 components, 30720 bytes
    io.packs = (8..14)
        .map(|l| (l, pack(&[0, 1, 2])))
        .chain([(14, pack(&[0, 1]))])
        .collect();
    s.check_outputs(&io).unwrap();
    // 18 locations: 76 components, 38912 bytes; twelve three-channel: 64, exactly 32768 bytes
    io.params = (0..18u8).map(|n| (n, u32::from(n))).collect();
    io.packs.clear();
    assert!(s.check_outputs(&io).unwrap_err().contains("76 components"));
    io.packs = (0..12).map(|l| (l, pack(&[0, 1, 2]))).collect();
    s.check_outputs(&io).unwrap();
    // disjoint channels count as the channels alone: twelve single-channel locations
    io.packs = (0..18).map(|l| (l, pack(&[3]))).collect();
    // 4 + 18 = 22 components
    s.check_outputs(&io).unwrap();
    // one clip distance output adds four components, not eight
    io.clip = true;
    io.clip_outputs = 1;
    io.params = (0..14u8).map(|n| (n, u32::from(n))).collect();
    io.packs = (0..12).map(|l| (l, pack(&[0, 1, 2]))).collect();
    // 4 + 36 + 8 + 4 = 52
    s.check_outputs(&io).unwrap();
    io.clip_outputs = 2;
    io.packs.clear();
    // 4 + 56 + 8 = 68
    assert!(s.check_outputs(&io).unwrap_err().contains("68 components"));
}
