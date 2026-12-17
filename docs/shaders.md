# nativ64-gpu: the shader translator (G4)

The title ships its shaders compiled for the console GPU: RDNA2 (GFX10) machine code inside
a DXBC container. nativ64 has no DXIL to hand to a driver and no D3D12 to run it on, so each
program is translated at first use: GFX10 → our SSA IR → structured per-lane form → SPIR-V,
then a Vulkan pipeline. This file is the design; `docs/gpu.md` (Shaders bullet, G1
deviations, G4) places it in the GPU work.

Fact tags: **[seen]** checked on the title's own blobs (how is said once, in Sources);
**[llvm]** checked with `llvm-mc` (LLVM 23.1.5, `-mcpu=gfx1030` and `gfx1013` decode these blobs
identically); **[independent]** reported by an independent implementation (facts only), not checked
here; **[spec]** from AMD/Khronos documents, not checked here; **[unverified]** a guess to
confirm.

## Reported corpus snapshot

Measured at `874ad9bf` with a 32-lane host subgroup: **18,815 of 19,101 programs translated
and validated with `spirv-val`**:

| Stage | Translated and validated | Programs |
|---|---:|---:|
| Compute (`cs`) | 2,598 | 2,734 |
| Mesh (`mesh`) | 6,627 | 6,685 |
| Pixel (`ps`) | 8,430 | 8,520 |
| Vertex (`vs`) | 1,160 | 1,162 |
| **Total** | **18,815** | **19,101** |

The private input corpus is not distributed. `spirv-val` acceptance does not establish
rendering correctness or GPU execution. The chunk-by-chunk figures below document earlier
development checks, not current totals.

## Sources

- **Blobs.** The executable embeds 10 DXBC containers (1 VS, 9 PS); the rest live in
  `shaders.rpf` (an `RPF9` archive, compressed or encrypted: no `DXBC` bytes visible), so they
  are only seen at pipeline creation. `pipeline.rs` keeps each stage's bytes (`Stage.bytes`)
  and the input layout. Chunk 1 adds a dump of every created pipeline's blobs; until then the
  10 embedded blobs are the corpus. Extraction was a throwaway script (scan for `DXBC`, check
  size and part table), never committed; game bytes never enter the repository or tests.
- **ISA.** AMD, *"RDNA 2" Instruction Set Architecture Reference Guide* (2020), public at
  `https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf`
  (the URL answers a plain `curl` with an empty page: read it in a browser). Machine-checkable
  oracle: `llvm-mc -arch=amdgcn -mcpu=gfx1030 -disassemble` (installed here, Apache-2.0 with
  LLVM exception; run as a tool, never linked). LLVM's `AMDGPUAsmGFX1030.rst` lists every form.
  An independent implementation calls the target gfx1013 **[unverified]**. The 10 embedded blobs decode the same
  under both LLVM targets, but a title run's 8634 blobs do not: they use `v_mad_f32`, `v_mac_f32`,
  `v_madak_f32` (gfx10.1 opcodes that gfx1030 lacks), and the same opcode can have another name
  (VOP3 0x140: `v_mad_legacy_f32` on gfx1013, `v_fma_legacy_f32` on gfx1030). **[llvm, seen]**
  The decoder's oracle is therefore `-mcpu=gfx1013`.
- **Independent implementations** (read only, facts only: no code, no module split, no names
  copied; all **[independent]**, unverified). One targets DXIL: container offsets, stage data,
  root layout tables, the per-lane structuring argument. One targets HLSL → DXIL and documents
  running wave64 programs on 32-lane GPUs. One offers instruction-form coverage tables (1968
  forms, generated from LLVM's GFX10 asm docs), HLSL helpers and hardware-measured fixtures.
  Use: its coverage table as our checklist and its measured data as test vectors, only after a
  licence check. Its translator is HLSL-shaped; we keep our own.

## Container

```text
DXBC  +0x00 "DXBC", +0x04 digest[16], +0x14 u16 1, u16 0, +0x18 total size, +0x1c part count,
      +0x20 u32 part offsets; part = fourcc, u32 size, data                       [seen]
parts SFI0 ISG1 OSG1 PSV0 HASH DXIL PRIV, in that order on all 10 blobs            [seen]
DXIL  +0x00 u32 program version: low byte 0x66 (6.6), high half kind (0 PS, 1 VS)  [seen]
      +0x04 u32 size in dwords, +0x08 "DXIL", +0x0c u32 0x106, +0x10 bitcode offset, +0x14 size
      +0x18 "XDAT", u32 entry count (3), u32 0x24, then entries {u32 kind, u32 offset, u32 size}
            (offsets relative to the DXIL part data)                              [seen]
kind 0x12 16 bytes (hash?); kind 0x07 28-byte stub (stripped bitcode)             [seen]
kind 0x0d "XBCH", u32 version 3, u64 packed, u64 unpacked, then a zlib stream     [seen]
unpacked  "FSSM", u32 0x101, u64 payload size, payload                            [seen]
payload   +0x00 u64 6, +0x08..0x38 record offsets LS HS ES GS VS PS (absent:
          0xDEADBEEF_DEADBEEF), mesh at +0x48, compute at +0x60                    [seen VS/PS]
record    +0x00 u64 code offset, +0x08 u64 code size (payload-relative)            [seen]
          +0x14 u32 flags, bit 5 wave32 (clear on all 10: wave64)                  [independent]
          +0x28 u64 root layout table, +0x30 u64 used-resource table, +0x38/+0x3c counts [seen]
          +0x4c u32 LDS bytes, +0x50 u32 bits 0-9 VGPRs, bits 20-27 SGPRs          [seen]
layout    20 B: u32 root type, u32 table offset (dwords), u32 user SGPR count,
          u32 base register, u8 first user-data dword, u8 root slot, u16 0         [seen]
used      20 B: u8 kind (0 SRV, 1 sampler, 2 CBV, 3 UAV), u8 root type, u16 0,
          u32 table offset, u32 lower bound, u32 stride, u8 descriptor dwords,
          u8 first user-data dword, u8 root slot, u8 0                             [seen layout, independent kinds]
root type 0 constants, 1 root descriptor (64-bit address), 3 table (32-bit heap
          address), 4 static sampler, 5 resource heap, 6 sampler heap             [independent; 1 seen]
```

Stage data follows each record (E = record + 0x54):

```text
VS  E+0x24 32 inputs × 5 B {usage, signature row, channel mask, first VGPR, last channel},
    E+0xc4 count; E+0xc8 32 outputs × 6 B {usage, row, param n, row, slot, flags}, E+0x188 count
PS  E+0x24 32 inputs × 8 B {usage, row, mask, attr, default, 2nd row, param slot, flags:
    bit 0 flat, 1 linear, 3 fp16, 4 packed fp16}, E+0x124 count
    E+0x134 SPI_PS_INPUT_ADDR, E+0x138 DB_SHADER_CONTROL, E+0x148 patch size (dwords),
    E+0x14c 8 × {i32 code dword offset (-1 none), 10 variants × 10 dwords}
    variants: ZERO 32_R 32_GR 32_AR FP16 UNORM16 SNORM16 UINT16 SINT16 32_ABGR
```

**[seen]** on the corpus: VS output `{6, row 1, param 0}`; PS input `{6, row 1, mask 0xf,
attr 0, flags flat}`; `SPI_PS_INPUT_ADDR` 0x2; PS patch at dword 9 (size 6) whose 32_ABGR
variant is `s_nop ×4; exp mrt0 v2 done vm` in place of `v_cvt_pkrtz…; exp mrt0 … compr`.
Usage 6 = generic, 7 = clip distance **[independent]**. Merged stages (ES/GS, LS/HS, NGG) and mesh
keep other layouts **[independent: not decoded]**; the corpus has none.

**Chunk 1 check** (`shader/`, run on the 10 embedded blobs: all parse, 1 VS and 9 PS; VS and PS
fields above reproduced, `nativ64-shader` prints them). Precisions and corrections **[seen]**:

- The `u32 0x24` after the XDAT entry count is the offset of the entry table in the `DXIL` part
  (entries at part +0x24); the bitcode offset at `DXIL +0x10` counts from the `DXIL` magic (+8).
  The program version dword is `kind << 16 | major << 4 | minor` (0x66 = 6.6).
- `XBCH` packed size = bytes after the 24-byte header; `FSSM` payload size = unpacked − 16.
- Payload slot table: the first u64 (6) is read as a slot count; the pointers LS..PS sit at
  +0x08..+0x30, and +0x68 holds 2 on all blobs (meaning unknown, ignored).
- PS patch table: 8 entries of 404 bytes (`i32` code dword offset or -1, then 10 variants of
  10 dwords of which `patch size` are used). Only target 0 is patched on the corpus; the patch
  sits at dword 9, 10 or 12 depending on the program (not always 9), with size 6 everywhere.
  The 32_ABGR variant is four `s_nop` plus an `exp mrt0 … done vm` whose enable mask is the
  target's channel mask (0x1 or 0xf): `v2` only on 3 programs, 4 channels on the others.
- Used-resource kind 0 (`SRV`) names the VS's root descriptor (type 1) read as `s8:s9`, so
  `kind` does not separate buffers from views; tracing (Resources) decides.
- `ISG1`/`OSG1` elements are 32 bytes (stream, name offset, index, system value, component
  type, register, mask, read-write mask, min precision); names follow the table.
- VS inputs (stage data) are empty on the corpus: that layout is still unverified. Merged
  stages and compute records are not decoded (present slots are listed only).

**Code.** Starts with two 12-byte VOP3 words of opcode 0x180 (`v_nop` in VOP3 form with junk
operand fields and a literal: a marker or hash) and `s_inst_prefetch 3`; `llvm-mc` rejects the
two (bad operands for `v_nop`) **[seen, llvm]**. The program ends at `s_endpgm`, padded with
`s_code_end`; compilers may append constant data after it **[independent]**. So instructions are
found by following control flow from offset 0, never by a linear sweep, and `v_nop` decodes
whatever its operand bits say.

**`ACCC` instead of `DXIL`** **[independent, seen]**. The compute programs of a vendor upscaler
library (29 in its DLL; the title creates them in the Series S mode only) are containers
`SFI0 ISG1 OSG1 PSV0 RTS0 HASH ACCC` with no `DXIL` part: the `ACCC` data is an `FSPX`
program another compiler made, always compute.

```
+0x00 "FSPX", u32 version (1), u32 entry count (4), u32 size
+0x10 entries of 16 bytes: u32 kind, u32 offset, u32 size, u32 0 (offsets from "FSPX")
kind 0  register packet (0x1c bytes): +0x0c u16 x3 group size, +0x12 u16 flags (bit 4
        wave32), +0x14 COMPUTE_PGM_RSRC1, +0x18 COMPUTE_PGM_RSRC2 (LDS size in bits 15-23,
        512-byte granules)
kind 1  a hash (0x14 bytes); kind 6 the GFX10 code
kind 7  metadata: u32 0x403, u32 size - 0x14, u32 code dwords, u64 0, u8 0x40, u8 first
        user dword, u8 resource records, u8 0; then 32-byte records from +0x18:
  0x41  a resource the code reads: u8 kind (as the used-resource table), u8 root type,
        u16 0, u32 table dword, u32 register, u32 view dimension, u8 descriptor dwords,
        u8 user dword, u8 root slot, u8 0, u32 -1, u32 0
  0x42  a view declaration (class, kind, register): skipped
  0x43  the shader hash: the last record
```

Root types seen: 3 (table, one user SGPR), 1 (root descriptor, two), 4 (static sampler, its
words in the code). `NativeProgram::from_fspx` builds the compute record from it: one layout
row per root slot, the used rows as they are, VGPRs from RSRC1 (granules of 8 in wave32, 4 in
wave64); root constants or an unknown record are refused (no count is given). The code
starts with three 12-byte VOP3 `v_nop` marker words (all 29 programs), one more than the
console compiler's: the record's code range starts after the first, so the instructions sit at
the usual entry (+24, `s_inst_prefetch 3`).

**Decisions.** One `Container` parser (DXBC) and one `NativeProgram` reader (XDAT → XBCH →
`miniz_oxide` inflate → FSSM → records), refusing any unknown version or an unpacked size over 16 MiB. A VS may carry two kind-0x0d
programs, compiled with and without a geometry stage **[independent]**: take the one with a VS
record. The PS export patch is applied with the 32_ABGR
variant (exports carry raw 32-bit values) and the render-target format is handled by Vulkan
(see Outputs). The digest is not checked (our checksum code is unverified).

## Decoding (GFX10)

Encodings, by the top bits of the first dword **[spec, llvm]**:

| Bits | Encoding | Size |
|---|---|---|
| `0` | VOP2 | 4 (+4 literal, +DPP/SDWA 4/8) |
| `0111111` / `0111110` | VOP1 / VOPC | 4 (+…) |
| `10` (not below) | SOP2 | 4 (+4) |
| `1011` | SOPK | 4 |
| `101111101` / `…110` / `…111` | SOP1 / SOPC / SOPP | 4 (+4) |
| `110010` | VINTRP | 4 |
| `110011` | VOP3P | 8 (+4) |
| `110101` | VOP3 (VOP3a/b; VOP1/2/C opcodes at fixed bases) | 8 (+4) |
| `110110` | DS | 8 |
| `110111` | FLAT / GLOBAL / SCRATCH | 8 |
| `111000` / `111010` | MUBUF / MTBUF | 8 |
| `111100` | MIMG (NSA adds dwords) | 8+ |
| `111101` | SMEM | 8 |
| `111110` | EXP | 8 |

Operand fields: SGPR 0-105, VCC 106-107, TTMP 108-123, M0 124, NULL 125, EXEC 126-127, inline
integers 128-208 (0..64, -1..-16), inline floats 240-248 (0.5, -0.5, 1, -1, 2, -2, 4, -4,
1/(2π)), `vccz`/`execz`/`scc` 251-253, literal 255, VGPRs 256-511 **[spec]**. One literal per
instruction, shared by every operand that names 255.

**Design.** A table-driven decoder: per encoding a `[Option<OpInfo>; N]` built at compile time
(`OpInfo` = name, operand kinds and widths, float/int class, side effects). `decode(code, at)
-> Instr { at, len, enc, op, operands, modifiers (abs/neg/clamp/omod/opsel), dpp/sdwa,
mem fields (offset, glc/slc/dlc, idxen/offen, dmask, dim, a16/d16) }`. Unknown opcode = error
`unknown GFX10 VOP3 opcode 0x1a3 at +0x40` (the "unknown slot = stop" rule). `disasm()`
prints LLVM syntax so tests diff it against `llvm-mc` output **[llvm]**. Flow following: from
offset 0, branches (`s_branch`, `s_cbranch_*`: target = next + 4·simm16) and fall-through;
`s_endpgm` stops a path; `s_setpc`/`s_swappc` are recorded as indirect jumps (`s_getpc`
alone is allowed: it addresses constant data). **[seen]** The whole corpus (8634 blobs, 20.25M
instructions) decodes with every encoding above, 0 diff against `llvm-mc` on the instructions
compared. Its indirect jumps are of two kinds only: 13 compute programs use the far jump
(`s_getpc_b64 s[n:n+1]`, `s_add_u32 sn, sn, literal`, carry, `s_setpc_b64 s[n:n+1]`), and 332
vertex programs open with `s_swappc_b64 s[4:5], s[4:5]`, the call to the fetch routine (Inputs
and outputs). No jump table.

**Title ray tracing off (default).** Nothing builds the title's acceleration structures, so the
node test reads no memory and every ray misses: a box node names no child, any other node is the
triangle miss. The ray passes run, end on their first node and write their own "nothing hit"
(unshadowed) values. The instance reads of those walks (`global_load` at computed addresses) are
never reached and give 0 without touching memory, and a single-dword header read of a structure
(`s_load_dword` at a computed address) reads it as empty. `NATIV64_TITLE_RT=1` compiles the node test below instead; the translation
cache keys on it.

**Ray node test.** `image_bvh_intersect_ray` / `image_bvh64_intersect_ray` are computed in
SPIR-V (`spirv/emit/bvh.rs`) on the node the program built in its own memory: box nodes of
16 or 32-bit floats, watertight triangle test, all ones for kinds 6 and 7. A host
acceleration structure cannot be built from that layout, so no ray query is used. Refused:
16-bit operands, box growing, the triangle-id return mode, or a descriptor whose flag words
are not constants.

## IR

SSA over 32-bit register dwords, one function per program:

- **Registers**: `S(n)`, `V(n)`, `VCC_LO/HI`, `EXEC_LO/HI`, `M0`, `SCC`. A 64-bit operand is a
  pair. Every vector instruction reads EXEC; a VGPR write also reads the old value (lanes
  outside EXEC keep it). SCC and carries are explicit results.
- **Blocks** split at branch targets and after branches; `s_nop`, `s_waitcnt*`,
  `s_inst_prefetch`, `s_clause`, `s_dcache_*`, `s_code_end`, `v_nop` vanish.
- **Instructions keep their decoded opcode** (no early raising); semantics live in one place,
  the emitter's per-opcode table. Phis are inserted by the usual dominance-frontier method.
- **Entry values**: every register live at entry is an `Arg(reg)`; I/O raising and resource
  tracing give them meaning (user SGPRs, system SGPRs, input VGPRs). A live-in that nothing
  explains is an error naming the register.
- **As built** (`ir.rs`, chunk 3). Registers are `S(n)`, `T(n)` (ttmp), `V(n)`, `VccLo/Hi`,
  `ExecLo/Hi`, `M0`, `Scc`; wave32 only has the `Lo` halves. An `Inst` keeps its decoded `Instr`
  plus `dsts` (explicit dwords, then EXEC for `*_saveexec` / `v_cmpx`, then SCC), `srcs` (one
  `Vec<Src>` per explicit source operand, one `Src` per dword) and `imps` (implicit reads:
  EXEC for every vector instruction except `v_readlane/writelane`, VCC for `v_div_fmas`, SCC
  for `s_cselect/addc/subb/cmov`, M0 for `v_interp*` / `s_sendmsg`, and the old value of every
  written VGPR, which is `undef` when nothing defined it). `s_cbranch_*` are `Term::Branch`
  with their condition registers as reads. A `Src` is a `Val`, a `Const`, `CodeLo(off)` /
  `CodeHi` (the program's own address: `s_getpc_b64` + offsets; the code is assumed aligned so
  the low add never carries, SCC from it folds to 0) or `Undef` (phi input of a path that never
  defined the register). Folded instructions leave no `Inst`; their SCC folds too. Phis go on
  the iterated dominance frontier of the registers that are read somewhere, then trivial and
  dead phis are removed. `Func` carries `idom` and `rpo` for chunks 4-5. Encodings the decoder
  does not read, and `s_setpc/swappc/rfe/call`, `s_movrel*`, `s_set_gpr_idx*`, scalar atomics,
  MUBUF-to-LDS are typed `IrError`s. The vector relative moves index a register array by M0:
  `v_movrels_b32 vD, vS` (`vD = v[S + M0]`), `v_movreld_b32 vD, src` (`v[D + M0] = src`),
  `v_movrelsd_b32` (both) and `v_movrelsd_2_b32` (source index M0[9:0], destination index
  M0[25:16]). The array's length is not encoded, so a relative read names every VGPR from S, and
  a relative write defines every VGPR from D, up to the count the stage record allocates the
  program (`EntryRegs::allocated_vgprs`; `MOVREL_VGPRS` = 256 without one). The emitter selects
  among them by M0: a register M0 does not pick keeps its value, as does an inactive lane; an
  index past the range reads 0 and writes nothing (the console's behaviour there is
  **[unverified]**); the results are never uniform.
  **Chunk 4b** (`ir.rs`): MIMG, MTBUF, DS, VOP3P and FLAT/GLOBAL/SCRATCH are lowered. Data dwords
  follow the decoder (dmask channels, halved by d16, plus one dword for tfe or lwe, which only
  loads accept); NSA address lists name each register; resource and sampler are SGPR quads
  (8 dwords, 4 for a BVH ray). Stores have no `dsts`; an atomic (MIMG, FLAT) defines its old
  value only with glc, half of the data for compare-and-swap. Every written VGPR keeps its old
  value as an implicit read. DS reads M0 only for the `gds` bit, `ds_ordered_count`,
  `ds_append`/`ds_consume` and `*_addtid` (LLVM: `ldsRequiresM0Init` is generation < 9); GWS
  opcodes, MIMG r128 (outside BVH) and tfe/lwe on a store or atomic, LDS loads (FLAT) are typed
  errors. The flat-scratch base of FLAT/SCRATCH is hidden state, not an IR register.
  **Chunk 4** (`ir.rs`, `native.rs`, `gfx10/flow.rs`): CS and mesh stage data are decoded like
  the VS/PS ones (`CsData`: `RSRC2` and group size, refused when a dimension is 0 or the group
  over 1024 threads; `MeshData`: outputs, lanes, vertex and primitive maxima, user SGPRs,
  topology). `EntryRegs::from_stage(record)` replaces the root-layout guess with the table of
  Inputs and outputs. `s_setpc_b64` of a `CodeLo` / `CodeHi` pair is a direct jump: `build`
  follows the code, folds, and when a `s_setpc_b64` folds to byte `t` follows `t` and builds
  again (`gfx10::follow_with`), so the far-jump targets need no separate analysis. A VS whose
  stage data lists attributes and whose first instruction is `s_swappc_b64 s[4:5], s[4:5]`
  gets that call as an `Inst` reading `s[4:5]` (entry values) and defining the attribute VGPRs
  (first VGPR + channel), then `s4`, `s5`; any other jump through a register, and the same call
  without attributes, is `IrErrorKind::Indirect`. Scalar compares of constants (`s_cmp_*`)
  fold their SCC. After SSA, `prune` turns an `s_cbranch_*` whose condition folded to a
  constant into a jump (a wave64 mask is decided when either half is a non-zero constant),
  drops the blocks only it reached, removes the dead phi inputs (the phis left with one value
  fold, which can decide more branches), recomputes `idom` / `rpo` and drops the arguments
  nothing reads any more. `nativ64-shader --ir --stats` reports, per stage, the programs that
  build and the errors by kind. `nativ64-shader --ir` prints the IR.
- **Analyses on SSA**: constant folding of scalar values (literals, `s_getpc` + offset, loads
  from appended constant data), lane-mask typing, resource tracing, uniform/lane classification.
  Emission does not need phis (below).

## Structuring: EXEC masks → per-lane structured flow

SPIR-V's `Shader` capability requires structured control flow; GFX10 code is a CFG whose
divergence is in EXEC. Each SPIR-V invocation runs one console lane, so EXEC becomes one
boolean per invocation.

1. **Mask typing.** A wave-sized SGPR value (64-bit pair in wave64, 32-bit in wave32) is a
   *mask* when it comes from `v_cmp*`, `v_cmpx*`, carry-outs, EXEC, VCC, `s_*_saveexec`,
   or bitwise ops (`and/or/xor/andn2/orn2/not/mov/cselect`) of masks and of constants 0/-1.
   A mask becomes a `bool` (this lane's bit). Uses allowed: EXEC write, `v_cndmask`, carry-in,
   `s_cbranch_vcc*/exec*`, SCC from a mask op (= the bit, see 2). Any other use (`s_bcnt1`,
   `s_ff1`, shifts, arithmetic, memory, `v_readlane` of a mask) is *cross-lane*: error until
   the wave chunk (7).
2. **Branches.** A wave-wide test of a mask (`s_cbranch_execz`, `vccz`, SCC of a mask op)
   becomes a test of the lane's own bit. Sound because compiled code skips only work the
   lanes outside the mask would not change, so each lane can decide alone **[independent]**. A
   branch on a scalar non-mask value is uniform: same in every invocation. A scalar value
   defined in a region some lanes skip and used after the join would diverge: error.
   **Lockstep.** A wave32 program refused only for reading a mask word under lane-wise flow
   (a traversal that keeps masks on its stack as numbers) takes every branch wave-wide instead:
   every invocation runs every scalar instruction, as the console's scalar unit does. It needs
   a compute group of 32 on a subgroup of 32.
3. **Guards.** Each vector instruction is guarded by `active` (EXEC's bit). A path-sensitive
   pass removes guards it proves true (after `s_and_saveexec` + `s_cbranch_execz`, the usual
   if-pattern). What stays: ALU writes `v = active ? new : old` (`OpSelect`); stores, atomics,
   exports and `image_store` inside `if (active)`.
4. **Pixel discard.** `s_andn2 live, live, exec` then a branch when no lane is live, and
   `s_wqm` keeping helpers, become `OpDemoteToHelperInvocation` at that point: the lane keeps
   running as a helper (derivatives read it), its outputs and stores are dropped **[independent
   for the pattern; spec for demote]**. The final `exp … done` with the lane's bit clear is a
   demote too.
5. **Structured tree.** The CFG must be reducible (else error). A dominator-tree algorithm
   (Ramsey, *Beyond Relooper*, JFP 2022) turns it into a tree of `Block(label)`, `Loop(label)`,
   `If`, `Br(label)`, `Return`. Lowering to SPIR-V: `If` = `OpSelectionMerge`; `Loop` =
   `OpLoopMerge` with a continue block that branches back; `Block` = a one-trip loop (merge =
   label, continue block unreachable). A `Br` to the innermost loop's merge/continue is a
   plain branch; a `Br` out of k levels sets a function variable `target`, breaks, and each
   enclosing merge re-tests `target`. Always valid; `spirv-val` checks it in tests.
6. **Registers in emission** are `Function` `OpVariable`s (one per register dword the program
   touches, `bool` for masks), loaded and stored around each instruction: no phis to place
   after restructuring, and drivers promote them. SSA stays for analysis.

- **As built** (`structure.rs`, chunk 5). `structure(&Func)` returns `Structured`: `masks`
  (typing, `scc_of`, the cross-lane uses), `branches` (per block: `Uniform` or `Lane(LaneTest)`),
  `guards` (per instruction: `Scalar` / `Proved` / `Active`), `demotes` and `tree`. Errors are
  typed: `CrossLane { at, name }` (first in program order), `DivergentScalar`, `Irreducible`.
  Deviations from the steps above:
  1. Typing is per dword and optimistic (loop-carried mask phis type). A mask operation with a
     non-constant, non-mask input (`s_and_b32 s0, exec_lo, s5`) is reported as a cross-lane use
     by that instruction. Cross-lane by nature, whatever the operands: `v_readlane`,
     `v_readfirstlane`, `v_writelane`, `v_mbcnt*`, `v_permlane*`, `ds_swizzle/permute/bpermute`,
     any DPP instruction. Carry-in and `v_cndmask` take a mask in their last source only.
  2. A lane-wise branch whose mask is built only from one EXEC value and scalar selects
     (`vccz` of `exec & ~(scc ? exec : 0)`) and is not an EXEC value is not split-checked: every
     lane that runs on decides alike. `DivergentScalar` looks at the phis of the immediate
     post-dominator of each other lane-wise branch (a differing scalar, `undef` included). It
     is strict: it also stops the usual `v_cmpx` + `s_cbranch_execz` over scalar loads whose
     result is read after the join (corpus: 1321 CS, 683 PS, 50 VS, 8 mesh once cross-lane
     uses are set aside; resolved by speculation, below).
  3. Guards are proved from per-value facts (EXEC of the entry, the bit a branch tests on its
     edges, copies and and/or/andn2 of known values). The join after an if/else (`exec | saved`
     where `saved` came out of an xor) is not proved: it needs bit-set reasoning, so those
     guards stay `Active` (correct, only less sparse).
  4. The discard is marked at the `s_andn2 live, live, exec` (`Demote`) when its SCC branch
     reaches a block that only does scalar work and a `done` export to `null`. The final `exp
     done` with the lane's bit clear is not marked yet.
  5. The tree is Ramsey's, with exits inlined in the `Loop` when a loop exit has one
     predecessor. `Br { to, depth }` carries the number of constructs left; each `Block` /
     `Loop` lists in `forwards` the targets that leave through it (the `target` re-tests).
     Irreducible means a retreating edge whose target does not dominate its source.
     The IR removes the usual case first (`ir/reducible.rs`): a cycle entered at two or more
     blocks (a loop rotated so its first trip starts mid-body) gets an entry dispatch. Every
     edge into an entry goes through an empty edge block that sets one flag per entry (constant
     phi inputs in scalar registers the program never touches), then to `D0`, which branches on
     the first flag to the first entry, else to `D1`, ...; the last falls to the last entry.
     `D0` heads the cycle and the entries' phis move to it, so each invocation runs the same
     path as before. `Irreducible` is left for programs with no free scalar register or more
     than 16 such cycles.
  `nativ64-shader --structure --stats` reports per stage and per error kind, then the same
  ignoring cross-lane uses, and the cross-lane instructions by name.

**Decisions after chunk 5** (corpus of 8610 programs with IR: 2862 structure; cross-lane uses
stop 2023 CS, 1687 PS, all 1569 mesh, 270 VS; a divergent scalar stops the rest; none is
irreducible):

- **Speculated scalar regions.** Scalar instructions with no side effect (SALU, SMEM loads)
  inside a region that lanes skip are run by every invocation, unguarded. The wave runs that
  region when at least one lane enters it, so a scalar phi at the join selects the region's
  value when `OpGroupNonUniformAny(entered)` and the old value otherwise: exact, and it replaces
  the `DivergentScalar` error for these. SMEM loads are safe to speculate because every load is
  bounds-checked (Resources). A scalar store, atomic or `s_sendmsg` in such a region stays an
  error.
- **Scalar bits as lane masks.** A mask operation with a uniform non-mask scalar
  (`s_and_b32 exec_lo, exec_lo, s5`) is not cross-lane: lane n reads bit n of the scalar
  (`n` = the console lane index, below). Only reading a whole mask as data (`v_mov_b32 v, s_mask`,
  `s_bcnt1`, `s_ff1` of a mask) needs a ballot.
- **Wave ops are on the main path** (chunk 7, right after the SPIR-V builder). Revised by the
  wave survey below: no workgroup-memory emulation of the 64-lane wave for now.

**Chunk 7 design (Opus, after the wave survey).** `nativ64-shader --structure --waves` classifies
every cross-lane instruction of the corpus (8610 programs with IR). Programs with a cross-lane
use: cs 2023, ps 1687, vs 270, mesh 1569. With the survey's first, strict uniformity test, the
programs whose uses are all size-agnostic were cs 270, ps 1116, vs 226, mesh 0. What the uses
are:

- **SGPR spills into VGPR lanes**: `v_writelane v, s, k` / `v_readlane s, v, k` with a constant
  `k` on a VGPR that nothing else touches (cs: writelane in 775 programs, readlane at a constant
  lane < 32 in 1047, seen on a sample). Not a lane exchange at all.
- **`v_readfirstlane` of a value that is uniform over the active lanes** (cs 1691 programs, ps
  877, vs 232, mesh 426 by the strict test). The mesh "other" cases seen on a sample are uniform
  too, but the strict test misses them: a system entry VGPR, a `buffer_load` whose address is
  an SGPR, a `v_cndmask` on a mask `scc ? exec : 0`.
- **Waterfall loops** (`v_readfirstlane` → `v_cmp_eq` with the same VGPR; cs 1137, ps 135, vs
  25, mesh 34).
- **Lane index**: `v_mbcnt_lo/hi(-1, ·)` (all 1569 mesh, cs 270).
- **Whole-wave sections** (`s_or_saveexec -1` … restore): cs 923 programs, ps 284. They hold
  the DPP row ops, `v_permlanex16`, DPP8 and the final `v_readlane` of HLSL wave reductions and
  prefix sums: 37.6 k cross-lane instructions in cs, 4.7 k in ps.
- **Quad ops** in pixel shaders: `ds_swizzle` quad mode (916), DPP `quad_perm` (124).
- **Masks as data**: `s_ff1` (cs 787), `s_bcnt1`, a few moves and compares; `mbcnt` of a real
  mask (cs 100); `ds_bpermute` (cs 6). No `row_bcast`, `wave_*` DPP or `v_permlane16` anywhere.

Decision: **keep the per-lane model of chunk 5** (one invocation per console lane, structured
per-lane flow) and give each use a meaning that does not depend on the host's subgroup size.
The split form (two wave32 halves meeting through groupshared, uniform flow per console wave)
would need a second translation model and costs 1.1–4× on its benchmark, while the survey shows
that almost every use has a size-independent reading:

1. **Uniformity** (`structure/uniform.rs`): a value is *uniform* when it is the same in every
   active lane. Constants, SGPRs (scalar code is uniform by construction once speculation, below,
   is in), `v_readfirstlane` results, VALU of uniform operands, `v_cndmask` whose mask is EXEC or
   0 chosen by a uniform condition (and whose values are uniform), vector loads (MUBUF, MTBUF,
   GLOBAL, MIMG without derivatives) whose every address and resource operand is uniform (not
   atomics, not after a store to the same resource in the same block: refused as not uniform),
   and system entry VGPRs that the stage table marks wave-uniform (mesh `v5` and the like, from
   Inputs and outputs; an unknown one is not uniform). `v_readfirstlane` / `v_readlane` of a
   uniform value is a copy: no subgroup op.
2. **Spill slots**: a VGPR whose every definition is `v_writelane` at a constant lane and whose
   every read is `v_readlane` at a constant lane becomes one scalar variable per lane used.
   Exact. A slot read before any write reads `undef`, as on the console.
3. **Waterfall**: `v_readfirstlane` in a waterfall loop takes this lane's own value; the
   compare is then true, the body runs once per lane, and the resource index it feeds is marked
   `NonUniform` (Resources). Exact per lane.
4. **Console lane index**: `v_mbcnt_lo(-1, x)` = `min(lane, 32) + x`, `v_mbcnt_hi(-1, x)` =
   `max(lane - 32, 0) + x`, where `lane` = the console lane index: in compute and mesh
   `LocalInvocationIndex % 64` (wave64; `% 32` in wave32), never the host's subgroup id. In PS
   and VS the console lane is not observable; lane-index uses there are refused by name.
   **First-lane pairs next to a lane index.** `s_ff1` of a mask read only as the lane of a
   `v_readlane` is normally a ballot find-LSB and a shuffle: a host lane number nothing else
   sees. In a program with `v_mbcnt` the order is observable, so both compare console indices
   instead (minimum over the subgroup's set bits, then a broadcast from that invocation; an
   empty mask reads the wave's last lane, 0 when it does not run the read). As for a constant
   `v_readlane`, the host subgroup stands for the console wave; a wave64 on subgroups of 32
   takes the cooperative fallback, where both go through the console mask in workgroup memory.
   **Masks bounded by EXEC under lane-wise flow.** A mask made by an `s_and` with EXEC holds
   only lanes that run the code there, so the invocations can decide among themselves without
   a converged workgroup: `s_ff1` of it is the minimum console lane over the set bits,
   `v_mbcnt` of it counts a word assembled by a subgroup OR at console bit positions (both need
   the `s_and` in the same block with EXEC unchanged since), and a wave32 `s_bcnt1` of it, read
   where fewer lanes run (the elected lane of a wave-aggregated atomic), takes the ballot count
   made where the mask is made. The host subgroup stands for the console wave; the cooperative
   fallback turns the first two back into console words in workgroup memory.
5. **Whole-wave sections** are raised to one subgroup operation (an independent implementation's approach, no code copied): simulate the section on 64 symbolic lanes; a value it
   leaves that turns out to be the reduction, inclusive or exclusive prefix of one associative
   operation over the lanes' masked inputs becomes `OpGroupNonUniform{IAdd,FAdd,UMin,...}`
   `Reduce` / `InclusiveScan` / `ExclusiveScan` over the host's active invocations. That is the
   HLSL meaning (`WaveActiveSum`, `WavePrefixSum`), which a size-agnostic program accepts; any
   step the simulation does not model leaves its values unknown and the program refused by
   name.
6. **Quad ops** (`ds_swizzle` quad mode, DPP `quad_perm`): `OpGroupNonUniformQuadBroadcast` /
   `QuadSwap`, or `Shuffle` to `(id & ~3) | sel` with `subgroupQuadOperationsInAllStages`
   unset. Exact on any host (quads are 4 lanes everywhere). Helper lanes stay active for them.
7. **Masks as data**: the ballot of the lane's bits over the host's active invocations
   (`OpGroupNonUniformBallot`). Allowed where the meaning is size-agnostic: `s_bcnt1` (count),
   `s_ff1` (first active lane, then only fed to `v_readlane`, which becomes `BroadcastFirst`),
   comparing a mask with 0 or with EXEC. `mbcnt` now reconstructs console mask words before
   counting bits (see **Exact MBCNT words and masks** below). Lane
   numbers from a ballot are host lanes: they must never meet a console lane index (item 4)
   in the same program; refused by name if they do. HLSL `WaveIsFirstLane` (`s_ff1(exec)` ==
   console lane index) is recognised in wave32 and wave64 and is exchanged through workgroup
   memory on a narrower host.
8. **The rest is refused by name**: `v_readlane` at a computed lane outside 7, `v_writelane`
   outside 2, `ds_bpermute`, DPP or `v_permlanex16` outside a whole-wave section. If the corpus
   count after items 1–7 shows such programs on the first screen's path, the split form is
   the fallback, for compute and mesh only.

Requirements: SPIR-V `GroupNonUniform`, `…Ballot`, `…Arithmetic`, `…Quad`, `…Shuffle`, and
`SPV_KHR_maximal_reconvergence` (`MaximallyReconvergesKHR`) on every program with a subgroup
op, so the host's active set at the op is the set of lanes whose structured flow reached it
(NVIDIA, ANV and llvmpipe here all have `shaderMaximalReconvergence`). A subgroup op sits
inside `if (active)` where its guard is not `Proved`, so lanes whose EXEC bit is clear do not
take part.

Tests: the probe runs one lane; chunk 7 adds a **wave evaluator** that runs the `Cpu` backend
over 64 lanes (and over a host width of 8, 32 or 64, the subgroup ops computed over that host
width) so a test checks both "console-exact on a 64-wide host" and "same result on narrower
hosts" for size-agnostic programs. On a device (`NATIV64_SPIRV_RUN=1`) the probe gets a
`LocalSize` of 64 and compares per lane (llvmpipe: 8-wide subgroups, so only size-agnostic
cases run there).

Sub-chunks, each with its corpus count (`--structure --waves` and `--structure --stats`):
- **7a — IR and structure, no wave op**: `s_andn1/andn2_wrexec_*` write EXEC in the IR; far
  jumps resolved in one pass; speculated scalar regions (`OpGroupNonUniformAny` select at the
  join) replacing `DivergentScalar`; scalar bits as masks.
- **7b — uniformity, spill slots, waterfall, lane index** (items 1–4), with the wave evaluator.
- **7c — whole-wave sections, quad ops, ballots** (items 5–7), then the refusals of item 8 and
  the corpus count that decides on the split form.
- **Far jumps** resolve in one pass over the code before building (one program chains more than
  16: the per-build loop of chunk 4 is quadratic there).

**As built (7a)** (corpus of 8634 blobs; IR 8611 programs, was 8610):
- **`s_andn1/andn2_wrexec_*`**: the IR lists the SGPR then EXEC as destinations, reads EXEC, sets
  SCC; mask typing and the ALU (CPU and SPIR-V) treat them as the saveexec family. The semantics
  (`exec = sdst = ~src & exec`, `src & ~exec`; SCC = result != 0) are the ISA text, **[unverified]**.
  No corpus program uses them: no number moved. The bit-set facts of `s_andn2_saveexec` now
  combine as `src & ~exec` (they had `exec & ~src`).
- **Far jumps**: `resolve_jumps` runs a forward worklist over the instructions carrying the folded
  scalar values (`fold`), keeping at a join what every path agrees on; the build then runs once
  with every known target resolved. The per-build loop remains as the fallback for a target only
  the SSA form knows. The CS chaining more than 16 jumps now builds (IR 8611/8634; the 23
  refusals left are `v_movrels/movreld` indexed registers).
- **Speculated scalar regions**: deviation from the select at the join. The decision is on the
  branch, not on each phi: `BranchKind::Wave` is a lane-wise branch whose join has a scalar phi
  with differing inputs and whose region has no scalar store, atomic or `s_sendmsg`. Every
  invocation takes it on `OpGroupNonUniformAny(bit)` (capability `GroupNonUniformVote`), the
  region's scalar instructions run in all of them, its vector instructions stay `Active`, and
  no EXEC fact is drawn from its edges. This is the same value as the select (the region's when
  any lane entered, else the old one), with registers staying variables and no phi to place.
  The probe has one lane, so the vote is the lane's bit (the CPU evaluator reads `Wave` as
  `Lane`). Structure 2862 -> 3060 of 8611 (cs 693, ps 1607, vs 760, mesh 0); ignoring cross-lane
  uses 6549 -> 8603 of 8611; `divergent scalar` is gone (984 speculated branches), what is left
  is 8 irreducible cs, which it used to hide.
- **Scalar bits as lane masks**: a mask operation takes a non-mask scalar (or a constant other
  than 0 / -1) beside at least one mask; scalars alone still do not make a mask. The ALU reads
  bit 0 of the scalar's first dword (the probe's lane), for every dword of a wave64 mask. The
  mask operations (`s_and_b32`, `s_andn2_b32`, `s_or_b32`, `s_and_saveexec_*`, ...) leave the
  cross-lane list; the program counts do not move (the same programs still hold a readlane,
  mbcnt or `s_ff1`): cs 2024, ps 1687, mesh 1569, vs 270. ALU coverage 8525/8611 programs
  (3006/3060 structured).

**As built (7b)** (corpus of 19101 blobs; IR 19066 programs; `structure/uniform.rs`, the lane
facts in `Masks`, the table and emitter in `spirv/`):
- **Uniformity** (item 1). `Masks::uniform_vals` gives each value a *domain*: `Full` (every lane
  of the wave) or `Exec(e)` (the lanes of an EXEC value, `e` narrowing through `within`), or none.
  Optimistic fixpoint, lowered until stable. A VGPR instruction result has the domain of its own
  EXEC (`Full` under the entry EXEC or a constant all-ones one): its sources must cover that
  domain, so a write under a narrowed EXEC is uniform for the lanes that wrote, not for the ones
  that keep the old value. Rules: scalars, entry VGPRs the stage marks uniform
  (`EntryRegs::uniform_vgprs`, `Func::uniform_args`; mesh `v5`), VOP/VOP3 of uniform operands,
  `v_cndmask`/`v_addc`... whose mask is a constant or an EXEC-uniform mask (`Masks::uniform`)
  covering the instruction's lanes, pure loads (MUBUF, MTBUF, `global_load`, `image_load`,
  `get_resinfo` and samples with `_l`/`_lz`/`_d`, no `_b`/`_cl`) of uniform operands with no
  store or atomic earlier in the same block. A phi is uniform when its inputs are and its block
  is not in the region of a lane-wise branch (the blocks between the branch and its join, join
  included; every block of the region when the branch is in a loop, since its lanes leave at
  different iterations). **Deviation**: the survey's strict test took any phi of uniform inputs
  and ignored the old value of a written VGPR; both are unsound under lane-wise flow, which is
  why ps/vs structure counts dip slightly (below). `v_readfirstlane` and `v_readlane` of a
  value that covers their lanes are copies (`LaneUse::Copy`; `v_readlane` has no EXEC, so only
  a `Full` value qualifies). The table (`alu::exec`) runs both as a move.
- **Spill slots** (item 2). `slot_vgprs`: a VGPR that is not an entry register, whose every
  definition is `v_writelane` at a constant lane and every read `v_readlane` at a constant
  lane (lane masked to the wave size), nothing else naming it. Each `(vgpr, lane)` is a `Private`
  `u32` variable (zero at entry: a slot read before any write reads 0, the probe's `undef`);
  the emitter handles `LaneUse::SlotWrite/SlotRead` itself, ignoring EXEC (the ISA ignores it
  for both). The phis of a slot VGPR count as scalar phis for `divergent_scalar`, so a write in
  a lane-skipped region is speculated (`BranchKind::Wave`) or an error, like an SGPR.
  **Not supported**: a writelane whose scalar is a lane mask (a spilled EXEC/VCC; 23% of the
  sampled compute programs): the slot is refused and the instructions stay cross-lane (mask as
  data, item 7). The per-lane form would need a mask-typed slot lane and a mask-typed readlane
  result.
- **Waterfall** (item 3). A `v_readfirstlane` of a non-uniform value whose result and source
  meet in a `v_cmp_eq`/`v_cmpx_eq` anywhere in the program is `LaneUse::Waterfall`: the table runs
  it as a move (own lane value); the compare is true and the body runs once per lane.
  Resources need nothing new: every descriptor array element is already `NonUniform`
  (`resource.rs`, `non_uniform`).
- **Lane index** (item 4). `v_mbcnt_lo/hi(-1, x)` is `LaneUse::LaneIndex`; `Ctx::lane` carries
  the lane: the probe 0, compute `LocalInvocationIndex & 63` (`& 31` in wave32), a vertex or
  pixel program `None`, which is `Unsupported { chunk: 7 }` naming "the lane index of a vertex or
  pixel program". `mbcnt_lo = min(lane, 32) + x`, `mbcnt_hi = max(lane, 32) - 32 + x`. `mbcnt`
  of a real mask originally stayed cross-lane (ballot, 7c); the exact MBCNT section below
  supersedes that restriction. Not done: `scalar bits as lane masks` still read
  bit 0 of the scalar (7a) instead of bit `lane`.
- **Wave evaluator** (tests, `spirv/tests.rs`): `wave(f, s, lanes, inputs)` runs the CPU
  evaluator once per console lane with its lane index; lanes meet nowhere because no subgroup
  op is emitted yet, so the host width cannot matter and is not a parameter; 7c adds it with the
  first op that uses it (and a lock-step run for the `Wave` vote, still read as `Lane`). Tests:
  slots over 64 lanes, lane index lo/hi, waterfall own-value, uniform copies, narrowed-EXEC
  writes, loads before/after a store; each validated with `spirv-val`.
- **Corpus** (`--structure --stats`, `--spirv --stats`, release; before = 7a head, after = 7b):

  | | IR | structure before | structure after | SPIR-V valid before | after |
  |---|---|---|---|---|---|
  | all | 19066 | 5124 | **10328** (19058 ignoring cross-lane) | 2838 | **2843** |
  | cs | 2718 | 928 | 1086 | 268 | 275 |
  | mesh | 6681 | 0 | 5158 | 0 | 0 (all stop at `s_load`, chunk 9) |
  | ps | 8517 | 3128 | 2985 | 2026 | 2020 |
  | vs | 1150 | 1068 | 1099 | 544 | 548 |

  ps loses 143 structured programs and 6 valid ones against the unsound strict test (a
  readfirstlane after a lane-wise region, or of a value written under a narrowed EXEC). Cross-lane
  uses left, by programs: ps `ds_swizzle_b32` 4615, `v_readfirstlane` 2652 (cs 1447, mesh 1445:
  non-uniform source, no waterfall), DPP movs 2098, `v_readlane` 1392 (cs 1060: mask spills and
  whole-wave tails), `v_permlanex16` 1151 (cs 923), `s_ff1` cs 787, `v_writelane` cs 709.
  `--structure --stats` now prints the first failing blob of each error kind.

**As built (7c)** (same corpus; `structure/wave.rs`, `structure/uniform.rs`, the subgroup
operations in `spirv/emit.rs` and `spirv/emit/stage.rs`):
- **Whole-wave sections** (item 5). A section is the code of one block from an
  `s_or_saveexec` with all-ones to the `s_mov` that restores the saved EXEC. It is simulated on
  32 or 64 lanes; each lane holds a constant, or the combination by one operation of a set of
  lanes of one value. Modelled: `s_mov exec, const`, DPP16 (quad, row shifts / rotates /
  mirrors / share / xmask) and DPP8, `v_permlane(x)16`, `v_readlane` at a constant lane,
  `v_readfirstlane`, add / min / max (u32, i32, f32) and and / or / xor, and the
  inclusive-minus-own subtraction. A 64-bit add (`v_add_co_u32`, `v_add_co_ci_u32`) is modelled
  for its low dword only, which is the 32-bit sum of the low dwords: a program that reads the
  high dword or a carry after the section is refused. A value read after the section must be a `Reduce`,
  `InclusiveScan` or `ExclusiveScan` of its input over all lanes: it becomes
  `OpGroupNonUniform*` (`LaneUse::WaveOut`) and the rest of the lane-crossing instructions are
  dropped (`WaveSkip`). The input must be defined inside the section, before its use (the
  `v_cndmask` that sets inactive lanes to the identity); the emitter keeps its value in a
  variable of its own. The old value of a VGPR that is written in every lane is not a read, so
  a later section may reuse the temporaries. Anything else refuses the whole section. The DPP
  row rotate direction is **[unverified]** (reductions and scans do not depend on it as far as
  the corpus shows). f32 sums take the host's order.
  A half sum (`v_add_f16`, low halves, no `op_sel`) is never the host's: the console's tree is
  kept and emitted addition by addition, rounded as the console rounds, from the subgroup's
  lanes when it is as wide as the wave, else through shared memory in converged flow. Only a
  full reduction into an SGPR whose readers take its low half is accepted.
- **Quad operations** (item 6). `ds_swizzle_b32` in quad mode (or bitmask mode that leaves the
  bits above the quad alone), DPP `quad_perm` and a `dpp8` that is the same in both quads:
  `QuadBroadcast`, `QuadSwap`, or a select over broadcasts on the host lane's low two bits.
  Helper invocations get no special handling beyond what the host's quad operations give
  **[unverified on a device]**.
- **Uniform mask dwords read as numbers**. `v_mov_b32` may copy a mask proven uniform over
  every bit of its dword (for example `s_cselect_b32 ..., -1, 0` on a scalar condition).
  Materialize `0xffffffff` or zero, rather than the lane's boolean as 1 or zero. An
  EXEC-derived mask or a vector comparison still needs its other bits and stays refused.
- **DPP16 `v_mov_b32 row_shr` outside reductions**. Full row/bank masks, whole-wave EXEC
  and no lane-divergent region permit a shuffle within each row of 16. A missing source
  gives zero with `bound_ctrl`, otherwise the old destination. Only compute/mesh groups
  divisible by 16 and host subgroups of at least 16 lanes are accepted; partial EXEC,
  partial row/bank masks, modifiers and graphics-stage row shifts stay refused.
- **Masks as data** (item 7). `s_bcnt1` = ballot bit count; `s_ff1` read only by `v_readlane` =
  `BallotFindLSB` then `Shuffle`; `v_mbcnt` reconstructs each console mask word and counts
  its bits locally (see **Exact MBCNT words and masks**); `s_cmp_eq/lg`
  of a mask with zero or with a mask = `Any` / `All`. In a program that reads the console lane
  index, the three that number host lanes stay refused. A spill slot may hold a lane mask (the
  lane's bit); each `v_readlane` takes the kind of the writes it can see, so a compiler may
  reuse a lane for both kinds (a read that may see both refuses the VGPR). `v_movrels` lists
  every VGPR above its base as read, and the array's length is not encoded: a slot above the
  base stays a slot only if `v_readlane` reads it back, and either a VGPR between the two is
  never written, which ends the array, or it is read at two lanes or more, as a spill VGPR
  holding several scalars is. This assumes an indexed array has no element that no instruction
  writes, and none that the program reads by lane at two lanes.
- **Reductions read at one lane**. A wave64 reduction ends with the halves combined in the upper
  lanes only (`v_readlane` of lane 0, then `v_or_b32 v, s, v`), and the program reads lane 63 once
  EXEC is back. The section is accepted when every read outside it is a `v_readlane` at a constant
  lane that holds the full reduction; the emitter gives every lane that value.
- **Mask typing is grounded**. A value is a mask only when a vector compare, an EXEC value or a
  chain of mask operations from one defines it (or it is made of 0 / -1). A loop counter moved
  with `s_mov_b64` through a phi is a number, not a mask it merely resembles. In wave64 `s_mov_b32`
  of a mask dword is a mask copy that keeps the console half of its source (never an EXEC write).
- **Refusals** (item 8) are what the structurer already reports as cross-lane, by instruction
  name: `v_readlane` at a computed lane, `v_writelane` outside slots, `ds_bpermute`, DPP and
  `v_permlanex16` outside a modelled section, swizzles that leave the quad.
- Every program with a subgroup operation declares `MaximallyReconvergesKHR`.
- **Wave evaluator**: `interp_wave` runs the lanes in lock step with a host width (subgroup
  results computed per group of that width).
- **Host requirements** (`backend/vk/subgroup.rs`, the one list): basic, vote, arithmetic,
  ballot, shuffle and quad in compute and fragment, `subgroupSize` of 4 or more. Vertex
  support is per pipeline (lavapipe has none: such a vertex program is refused there), as are
  quads outside compute and fragment (`quadOperationsInAllStages`).
  `VK_KHR_shader_maximal_reconvergence` is enabled when present; else its declaration is
  removed from the modules and divergent subgroup operations follow the driver's own
  reconvergence.
- **Device test**: `translate_wave` is the probe over one workgroup of 32 or 64 lanes; one
  program per subgroup feature is compared lane by lane with `interp_wave` on the backend's
  device (in CI, lavapipe). Passes with subgroups of 8 (lavapipe), 32 (NVIDIA) and 16 or
  narrower (Intel, which reports 32; the backend refuses it for another feature).
- Wave64 on a narrower host needs explicit exchanges for console-wide first-lane reads and
  speculated branch votes in compute and mesh. Other wave dependencies and exchanges without
  proved workgroup-uniform control flow stay refused (Wave64 on narrower subgroups, below).
- **Not done**: the lock-step run still requires every lane to take the same path and reads the
  `Wave` vote as `Lane`; scalar bits as masks still read bit 0; no product reductions;
  sections that span blocks.
- **Corpus** (before = 7b head, after = 7c):

  | | IR | structure before | structure after | SPIR-V valid before | after |
  |---|---|---|---|---|---|
  | all | 19066 | 10328 | **13321** (19058 ignoring cross-lane) | 2843 | **3492** |
  | cs | 2718 | 1086 | 1124 | 275 | 279 |
  | mesh | 6681 | 5158 | 5236 | 0 | 0 (all stop at `s_load`, chunk 9) |
  | ps | 8517 | 2985 | 5862 | 2020 | 2665 |
  | vs | 1150 | 1099 | 1099 | 548 | 548 |

  Cross-lane uses left, by programs: `v_readfirstlane` of a value not proved uniform and in no
  waterfall (ps 2652, cs 1447, mesh 1445), `v_mov_b32` reading a mask (cs 666, ps 578; seen:
  a scalar `s_cselect -1, 0` moved to a VGPR), `v_readlane` (ps 221, cs 201), unmodelled
  sections (`v_permlanex16` ps 148, cs 88), `s_ff1` read as data (cs 236, ps 79).
- **Split form**: not decided. The largest blocker is `v_readfirstlane`, which items 1-8 leave
  refused when uniformity is not proved; sampled cases are a loop counter or a scalar copied
  into a VGPR and merged under lane-wise flow, so a sharper uniformity (or a host-wide
  broadcast-first with the `WaveReadLaneFirst` meaning) should be measured before the split
  form.

**As built (7e, first lane)** (`structure/uniform.rs`, `spirv/emit.rs`):
- A `v_readfirstlane` whose source is not proved uniform and feeds no waterfall is
  `LaneUse::FirstLane` instead of a cross-lane refusal. Emission: `OpGroupNonUniformBroadcastFirst`
  where EXEC is proved, else the first lane of the EXEC guard (`BallotFindLSB` + `Shuffle`). It
  is the first lane of the host subgroup, so the wave rule refuses it ("the first active lane")
  unless the subgroup width equals the wave width. Guarded reads use a safe shuffle index
  and fall back to broadcast-first when EXEC is empty. In a pixel program each EXEC value has
  a provenance (`ExecClass`, `structure/uniform.rs`): the entry EXEC and anything that narrows
  it (`and`, `v_cmpx`, `andn2` of it) is Exact, `s_wqm` is Wqm, and the rest is Unknown. An
  Exact read excludes the host helpers (`!HelperInvocation`); a Wqm read keeps them (the
  module declares `MaximallyReconvergesKHR`, so the host helpers are the console's quad
  lanes); an Unknown one is refused when the program has an `s_wqm`. Ballots, counts, ranks
  and mask compares whose mask is Exact also drop the helpers; Wqm and Unknown masks keep
  them (known gap for Unknown). Whole-wave sections set EXEC to all ones and keep helpers.
- Sharper uniformity: `s_mov exec, X` where `X` is a scalar copy of an EXEC value gives the
  lanes of that value back (`within`), so the masks uniform over the saved EXEC stay uniform
  over the restored one. Copies retain their origin dword and EXEC definition; a wave64
  restore must restore both matching dwords from the same write (a save / restore around a
  scalar-uniform branch no longer makes the phis of its region lane-wise).
- **Corpus** (`--subgroup 32` / `64`): structured 13321 -> 17373; valid on 32 6878 -> 6903
  (vs 847 -> 872), valid on 64 7696 (cs 379, mesh 3552, ps 2872, vs 893). Most of the gain is
  refused on 32 by the wave rule: programs read as wave64 depend on the first lane of 64.

**As built (7f, readfirstlane under WQM)** (`structure/uniform.rs`): two sound rules take
the pixel `v_readfirstlane` refusals ("unproved WQM state") away.
- `a & !b` (`s_andn2` / `s_andn1`) of two masks that are both Wqm is Wqm: a narrowing of a
  quad-complete mask by a compare made under the same state, the host's helper lanes being
  the console's on both sides. An Exact `b` is not accepted (its helper bits are unspecified
  on the host), nor is a mask of unknown source.
- Loop-local uniformity (`LoopUniform`): a lane-wise branch inside a loop lets lanes leave at
  different iterations, so a value defined there is not uniform for a reader after the loop.
  Read inside the loop, the lanes still active are on the same iteration and ran the
  definition together; a VALU result of scalar-only operands is therefore the same in every
  active lane there. A read counts as inside when its block is in every loop that holds
  the definition (and its operands' definitions), and no definition is in the join after
  one; phis stay lane-wise. A `v_readfirstlane` of such a value is a `Copy`. The refusal
  now names the offset (`at +0x...`).
- **Corpus** (`--subgroup 32`): translated and validated 13041 -> 13346 (ps 4155 -> 4459,
  cs 1343 -> 1344, mesh and vs unchanged), invalid 0; the 304 refusals of this class are gone
  (274 by the Wqm narrowing, 30 by loop-local uniformity).
- Uniform carries (`carry_uniform_over`): the carry or borrow mask of a vector add or
  subtract (`v_add_co`, `v_sub_co`, `v_subrev_co`, their `_co_ci` forms) is the same in every
  lane of an EXEC its sum is uniform over: each lane's bit comes from the sum's own operands,
  a carry-in included. `inst_uniform` proves each operand uniform; it has no shortcut
  from equal result values, and carry-producing operations cannot be reduction `WaveOut`s.
  A 64-bit address built from uniform halves (`v_add_co` then
  `v_add_co_ci` on VCC) is thus uniform, and its `v_readfirstlane` a `Copy`.
- One-lane EXEC (`lone_lane_copy`, in `promote_uniform_first_lanes`): when a compute launch
  has a single axis of extent above 1, an EXEC narrowed from `v_cmp(x)_eq_{u32,i32}` of that
  axis's thread-id VGPR (as it enters the program) against a constant or scalar holds at most
  one lane of the wave. That lane is the first active one on any host subgroup width, so a
  `v_readfirstlane` under it is a `Copy` when its result is only read by lanes of that EXEC
  (`read_within`). The id may also be `(y << k) + x` (`v_lshl_add_u32` on every lane) of the
  thread ids of the group's only two varying axes, `x` staying below `2^k` and the sum
  fitting in 32 bits (a wrapping shift could name several threads); and the compare
  may test, against a constant `c`, a flag that only such a lane can hold: a VGPR written
  under a one-lane EXEC whose other lanes keep a value never `c` (a `v_mov` of another
  constant, or a phi of those), or a phi outside any cycle of one such write and values
  never `c` (`Lone::lone_flag`; a phi in a loop could gather a lane per iteration). A third
  varying axis, another derived id or a per-lane right side keep the read `FirstLane`.
  A branch may test the copy (or what scalar code makes of it) only inside the region of a
  `Lane` branch on that EXEC whose other side is its join or the end of the program
  (`Lone::regions`): no other invocation runs that test, so none branches on a read made with
  no lane (a host subgroup holding none of the wave's active lanes).
- Self-proving reads (`promote_uniform_first_lanes`): the promotion is a greatest fixed point.
  Every `FirstLane` `v_readfirstlane_b32` starts as a `Copy`; each round recomputes the
  workgroup-uniform values and withdraws the reads whose source is not the same in every
  lane, until none is withdrawn. A loop counter that a first-lane read turns into a scalar
  address, whose loads feed the loop's own exit test, is thus proved: the least fixed point
  never could, the exit branch looking lane-wise until the read was a copy. Sound by
  induction over the execution: a kept read's source only depends on earlier kept reads.

**As built (8, f16 interpolation)** (`io::Link::halves`, `spirv/emit/stage.rs`,
`spirv/emit/mesh.rs`): the shared VS/mesh + PS link chooses the half-float transport from the
PS stage flags. For interpolated fp16 inputs, the producer applies `UnpackHalf2x16` to each
exported dword before rasterization: the low halves occupy an f32 vec4, and packed high
halves a second f32 vec4 at a fresh location, even for an unpaired input. The PS declares
the same locations and interpolation decorations. `v_interp_p1ll_f16` / `p1lv_f16` start the sum;
`v_interp_p2_f16` selects the attribute half (including attribute bit 8), rounds the
interpolated f32 with `OpFConvert` under `OpExecutionMode RoundingModeRTE 16` (requiring
`shaderFloat16` and `shaderRoundingModeRTEFloat16`),
and replaces only the destination half selected by
`op_sel[3]`. Flat fp16 inputs instead share a `uint Flat` vec4: `v_interp_mov p0` reads the
unchanged dword, and f16 interpolation extracts the requested bits without a float roundtrip.
All conversion is shader code and interface metadata; there is no new per-draw allocation.
RTE is set on the entry point with capability `RoundingModeRTE`, rather than the
`FPRoundingMode` decoration: in Shader modules that decoration requires a 16-bit storage
capability and a conversion used by a storage write, not our internal half2 bitcast.
See [SPIR-V floating-point controls](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_float_controls.html)
and [the shader decoration validation rules](https://github.com/KhronosGroup/SPIRV-Tools/blob/main/source/val/validate_decorations.cpp).
**[unverified]** The console may interpolate from f16-rounded P0/P10/P20 deltas rather than
unpacked vertex values. This can differ from this translation by about one f16 ulp, and more
on overflow. **[unverified]** f16 denormals may flush without `shaderDenormPreserveFloat16`;
this translation does not request denormal preservation.

The link requires a unique float signature row (FLOAT32=3 or FLOAT16=6) for the lower
semantic, producer coverage of its declared components, and matching second-row semantics
for a packed pair. The high half is physically bits 16 through 31 of the same parameter
dword the producer exported, regardless of signature rows. This also handles a producer
packing (x|y, z|w): PS reads of channel x low, x high and y low recover xyz.
For the semantic check of a paired input only, a packed export record (flags 3) repeats its
own row; its upper semantic is the next generic signature row, after its own, that no export
record names, assigned to packed exports in row order. Every real VS/mesh and PS pair of
the corpus (11065 packed inputs) follows this semantic rule. A packed PS input whose second
row repeats the first names no upper semantic to check, but still transports both halves.
**[unverified]** Flags bit 4 (0x10) is the hardware's "high half valid" bit.
FLOAT16 is independent of `MinPrecision`: the corpus uses type 6 with
precision 0. The native PS input byte called `mask` is not an xyzw component mask for fp16:
inputs with byte 0x3 read all four physical parameter channels. Signature masks describe
logical semantic rows, not a restriction on native interpolation operands. Missing exports are refused only when read, so unused
fp16 declarations need no producer. Ambiguous signatures, inconsistent
fp16/packed flags, overlapping locations, a transport disagreeing with the PS flags, a
high-half read without the packed bit and standalone fp16 PS reads remain `Unsupported`.
f16 interpolation without the fp16 input flag is refused because it reads raw parameter bits
on the console: either half would need raw P0/P10/P20 words and, when flat, delta terms
the hardware documentation does not pin down (**[unverified]**). A high-half read of an fp16
input without 0x10 is refused separately, since its upper half may be invalid
(**[unverified]**). Neither shape occurs in the shader corpus (every high read is on a 0x1a
input) nor in game runs since unpaired packed inputs transport both halves.
The link caps locations at 32 vec4s (indices 0 through 31); pipeline creation additionally
checks `maxVertexOutputComponents/4` and `maxFragmentInputComponents/4`. Ordinary
f32 interpolation on an fp16 input, source/clamp/output modifiers
and `mov p10/p20` also remain refused. Rectangle lists with half inputs are refused because
their geometry-stage interface still assumes ordinary f32 outputs. Lockstep tests execute
the emitted vertex and pixel SPIR-V on the CPU around reference flat/linear rasterization,
covering paired, unpaired packed and unpacked inputs, both halves and a mismatched link;
SPIR-V validation checks the resulting interfaces.

`nativ64-shader --spirv --stats [--subgroup <n>] <blob.dxbc>...` keeps standalone totals and
also reports fp16/packed PS candidates, standalone validated PS, synthetic pairs translated,
synthetic pairs validated, and newly validated PS. It also counts completed unpaired packed
high-half reads (`v_interp_p2_f16`) in translated synthetic pairs and synthetic links refused
for exceeding the location budget. Each candidate gets a synthetic VS exporting every
declared generic input, with matching lower signature rows and matching upper semantics for
paired inputs, through the same semantic linker and translator as `--pair`.
Both stages must pass `spirv-val`
under Vulkan 1.2 to count as validated; the subgroup restriction is unchanged. Refusals and
validation failures are reported separately. This measures PS coverage with a compatible
exporter, not captured draw-pair coverage; synthetic values are never rendered.
The report prints input rows, flags, signature types/masks and `SPI_PS_INPUT_ADDR` for
the first example of each fp16 mode. It separately indexes real VS/mesh exporters by
semantic, requires all generic inputs and the half link to match, and translates/validates
one real pair per compatible PS (first compatible exporter in argument order). These are
declaration-compatible candidates, not reconstructed draws: the corpus has no draw-to-PSO
association. Different compatible exporters can have different translation failures.

The initial 3506 synthetic refusals were a type check bug: `half_semantic` accepted only
FLOAT32, whereas every half input in this corpus has FLOAT16 signatures. Examples (blob
hash prefixes, native row/row2, signature masks, flags): `0001087dc1ee6f01` 4/5, 0x7/0xf,
0x1a; `0004ad68c705f6a1` 1/2, 0xf/0xf, 0x1a; `000bb96ba80929f6` 3/4, 0x7/0xf, 0x1a.
The observed input flags are 0x1a (linear packed fp16), 0x09 (flat fp16) and 0x0a
(linear unpacked fp16). Multi-element half rows remain conservatively refused: their
component mapping needs support beyond the current one-semantic-per-row link.
Real VS and mesh signatures also declare type 6; matching a semantic alone is insufficient
because their native output rows/packing can differ from the PS. The console driver gets
both compiled stage records and the pipeline association and can configure/patch the
parameter interface; a directory of independently dumped blobs does not preserve that
association. The synthetic exporter explicitly supplies the matching physical interface.

### Wave64 on narrower subgroups

A subgroup operation covers the invocations of one host subgroup. On 32 lanes a 64-lane sum
gives each half its own sum, a prefix restarts at lane 32, `s_bcnt1` counts half the mask, and
the scalars of the two halves can differ. A wider subgroup can mix independent console waves
in a ballot or broadcast. Correctness
comes first: wave-dependent programs require equal widths or a proved exchange below.

**Rule** (`structure/dependence.rs`, `io::refuse_wave`, `io::refuse_stage_wave`). Translation takes the host's
`subgroupSize` (`translate_stage`, `translate_pair`; part of the pipeline cache key). A program
whose wave (32 or 64) differs from the subgroup width is `Unsupported` (the same path as
every other gap, so the
pipeline is not replayed and the log names the reason and the offset) when a stage of it,
outside the exceptions below, has:

| Depends on the wave: refused | Accepted on any size |
|---|---|
| lane count, first lane of a mask (`s_bcnt1`, `s_ff1`) | quad operations (4 lanes of one subgroup everywhere) |
| `mbcnt` of an abstract mask needs console word reconstruction in converged workgroup flow | `mbcnt` of a numeric word, including a loaded value |
| `v_readlane` of the lane a `s_ff1` found | `v_readlane` / `v_readfirstlane` of a value proved uniform (a copy), waterfall |
| a mask compared with zero or a mask, unless both are wave-uniform | spill slots, the console lane index of compute |
| reductions and scans | a min / max / and / or reduction or inclusive scan of a wave-uniform value |
| the wave-wide branch of a speculated region (7a), unless its mask is wave-uniform | such a vote on a mask every lane of the wave agrees on (constants, all-ones EXEC) |

**Vertex and pixel on 32** (`io::host_composes_waves`, `io::refuse_stage_wave`). The existing
partial-wave model treats each subgroup as a console wave whose lanes 32..63 were not launched.
**[unverified]** that no program assumes more than 32 launched lanes. Wave-dependent operations,
including speculated branch votes and first-lane reads, keep this existing translation policy.
The compute/mesh exchange does not apply to these host-composed waves; fragment invocations
cannot synchronize through workgroup memory. The shader report uses the same stage check as
pipeline translation.

**Wave32 vertex and pixel on 64 or 128** (`io::votes_by_half`, `Structured::vote_width`). A host
subgroup then holds two or four console waves, and a graphics stage may group any whole quads
into one, so a speculated branch vote (7a) is taken on the 32 lanes around the invocation: its
word of the ballot, picked by `SubgroupLocalInvocationId / 32`. A subgroup-wide `any` would run
the region's scalar side for a wave in which no lane enters. This only applies when every
wave-dependent operation of the program is such a vote; first-lane reads, lane reads and
reductions stay refused, as do subgroups of 16 or 48 lanes, which cut a wave.

**Compute and mesh on 32: first-lane and branch-vote exchange**
(`structure::wave_exchanges`, `Tr::wave_first_lane`). A wave64 compute or mesh program runs
on subgroups of 32 when every wave-dependent operation is a first active lane
(`v_readfirstlane` of a per-lane value) or a speculated branch vote (7a), and every exchange is
in proved **workgroup-uniform control flow**. The two halves agreeing on a path is insufficient:
other console waves in the workgroup must also meet the same dynamic barrier instances.

The control-flow proof starts with constant-derived scalar ALU, including scalar loop
counters initialized before the loop. It propagates varying inputs through values, branch
regions and join phis to a fixpoint. Values proved the same in every invocation of the group:
a compute program's user SGPRs and thread-group ids (`Structured::uniform_sgprs`, set by
`prepare_stage_wave`; mesh sets none), scalar ALU and `s_load`/`s_buffer_load` of such values,
vector ALU and compares of such values under an EXEC that is itself uniform (the old value of
a destination is read only by lanes EXEC leaves out, so it is ignored under an all-lanes
EXEC: the entry one, its copies, restores and phis; every EXEC dword the instruction reads,
high half included, must be such a value), `v_readfirstlane` already proved a copy,
derivative-free samples/gathers of such operands (a sampled image is read-only during a
dispatch) and *barrier-ordered LDS reads* (below). Subgroup votes and other first-lane results
are not assumed workgroup-uniform. A lane mask is a different matter: the 64-bit value of
a uniform SGPR pair is the same everywhere but its bit n is the bit of lane n, so a mask
built from one (`s_and_b64 vcc, exec, s[2:3]`, `s_bfm_b64 vcc, s2, 0`, the mask operand of a
`v_cndmask`) is not uniform. A scalar operation that writes VCC/EXEC or combines masks, and
the mask operand of a select or carry, accept only 0, -1, EXEC, lane masks proved uniform and
bitwise combinations or phis of those (`lane_equal_values`). Unconditional blocks and
reconverged joins remain eligible; conditional or repeated exchanges require proved uniform decisions. A loop
with a backedge to the program entry has no induction preheader and stays refused. An
unproved exchange names the operation, offset and missing workgroup-uniform control flow.

**Barrier-ordered LDS reads** (`uniform::clean_lds_reads`). A `ds_read*` at an address every
lane holds gives one value per instruction on the console. On subgroups of 32 the halves read
separately, so the value is taken as uniform only when no LDS write or atomic can precede the
read since the last `s_barrier` (or the entry) on any path **and none is reachable after it
before the next barrier**: a console wave reads then writes in program order without a race,
but the half that runs second reads what the first wrote. A write in the same barrier
interval, before or after, keeps the read per-lane. A program free of races between barriers
cannot change the address under the halves otherwise. This turns the `v_readfirstlane` of such a value into a
copy, so it needs no exchange and may sit in divergent flow.

**Barrier under a lane-wise branch.** `s_barrier` was refused under any `Lane` branch, even
one whose test is the same for every lane. It is now emitted when the block is in proved
workgroup-uniform flow (`structure::workgroup_flow`), so every invocation reaches it; a branch
on a lane compare or other unproved value keeps the refusal.

The exchange reuses one key and one value dword per console wave, `8 * ceil(group lanes / 64)`
bytes of workgroup memory shared by all exchange sites, with no new CPU cache or buffers.
Console lane 0 (`LocalInvocationIndex % 64`) stores its key; the others take the minimum with
an atomic. The key is the console lane number when EXEC lets it run; lane 0 offers 64
otherwise, so it wins an empty EXEC. The winner stores its value and all load it, with a
workgroup `ControlBarrier` between the three phases. The console wave is
`LocalInvocationIndex / 64`; partial final waves are supported, without assuming a mapping
between local indices and host subgroup lanes.

For a branch vote, every lane offers its mask bit as 0 or 1 and only set bits participate in
the selection. The result is 1 when any of the console wave's 64 lanes sets its bit, otherwise
lane 0 supplies 0. Only then is an `execz`/`vccz`/SCC0 test inverted. Both halves therefore run
the same scalar region even when only the upper half enters. A vote may itself be exchanged
at a uniform loop header, but its wave-uniform result does not prove a later conditional
exchange safe for a multi-wave workgroup. Other wave dependencies remain refused.

Synthetic instruction-list tests compare these reads and votes against a 64-wide reference
in the wave evaluator with host widths 32 and 64: empty masks, either half, lane boundaries,
repeated exchanges, uniform conditional flow, multiple console waves and partial final waves.
Negative cases cover varying branches, loop counts and join phis. Pixel regression cases
translate branch votes, first-lane reads and mask counts on 32 and 64 without exchanges. The
compute/mesh entry points and probe modules pass `spirv-val`. The device test also includes
repeated first-lane and vote exchanges; GPU execution and full-corpus counts remain unverified here.

**First active lane (`WaveIsFirstLane`).** In a wave32 program, `v_cmp(x)_eq` of
`s_ff1_i32_b32(EXEC)` and `v_mbcnt_lo(-1, 0)`, where the `s_ff1` reads the very EXEC the compare
runs under and its result reaches nothing else (copies through phis and preserved old values
are followed), is `LaneUse::FirstActive`; the `s_ff1` is `Unused` and the `mbcnt` stays the
console lane index. Emission: the lane's EXEC bit and console lane index, `UMin` reduction of
the index over the subgroup's invocations whose bit is set, equal to the own index. That is
the console's first lane in console order whenever the subgroup holds the console wave, which
the wave rule demands (it is "the first active lane": refused on other widths; wave64 needs
`v_mbcnt_hi` and both halves, not done). A pixel or vertex program has no lane index and stays
refused. The pattern guards the atomic of append/reduce code (one lane adds the wave's total).

**Mask first-set indices.** `s_ff1_i32_b32/b64` may also return an index used as data,
not just as a `v_readlane` operand. Each input dword is balloted separately, then the
first nonzero dword supplies `findLSB` (plus 32 for the high half); both zero returns
`0xffffffff` (AMD RDNA2 ISA, §12.3). Mask dwords must retain their original low/high
half, and unproved phis or divergent per-lane flow stay refused. A scalar word proved
all-zero or all-one keeps its bits even in an unlaunched half. Minimal synthetic
reproduction (wave64):

```text
v_cmp_lt_u32 vcc, 3, v0
s_ff1_i32_b64 s5, vcc
v_mov_b32 v2, s5
```

`v_mov_b32 v1, vcc_lo` after a vector comparison is another mask-data consumer:
it copies the complete dword, not just the destination lane's bit. A globally uniform
mask still expands its bit to `0`/`0xffffffff`; other proved mask dwords use the same
ballot reconstruction, with the original low/high half preserved and EXEC gating only
the VGPR write. Partial scalar constants and different non-mask scalar halves remain
refused: the existing mask ALU does not yet establish their per-lane bits. Refusals
identify unproved provenance, per-lane control flow, modifiers, or index mixing.

Compute/mesh exchange numeric mask words and indices only in a block every workgroup
invocation runs once. This applies even at equal subgroup and wave widths: Vulkan does
not promise any mapping of local indices to subgroup lanes, so two host ballots cannot
simply be concatenated or their lane numbers used as console indices.
Each invocation atomically ORs its bit into the appropriate console word, addressed by
`LocalInvocationIndex`. Three workgroup barriers order initialization, collection and
retirement of readers. Storage is bounded at `8 * ceil(workgroup_lanes / wave_width)` bytes,
reused between mask exchanges; there is no CPU allocation or upload. This is a static
storage bound, not a GPU memory measurement. Device execution remains to be checked.

**LDS byte and short accesses.** `ds_write_b8`, `ds_write_b16`,
`ds_read_{u8,i8,u16,i16}` and the RDNA2 D16/D16_HI variants use the full
byte address and 16-bit immediate offset, subject to the constant-address
alignment refusal below. Signed loads extend to 32 bits;
D16 loads replace only the selected 16 bits of the destination VGPR (signed
bytes extend within that half), while D16_HI stores select DATA[23:16] or
DATA[31:16]. Disabled EXEC lanes retain their destination and do not write.
The instruction semantics come from the public
[AMD RDNA2 ISA, LDS/GDS instructions](https://docs.amd.com/v/u/en-US/rdna2-shader-instruction-set-architecture).

**LDS alignment is not established for the console.** RDNA2 ISA (30 November
2020), §10.4.3, pp. 95–96, defines DS addresses in bytes, including the scaled
offsets of paired accesses. It does not specify the console driver's alignment
mode. §8.1.7 describes `SH_MEM_CONFIG.alignment_mode` for vector buffers; its
dword truncation rule is not evidence that LDS always truncates. The public
[LLVM DS alignment change D100008](https://reviews.llvm.org/D100008) documents
that LDS alignment enforcement depends on that register, and uses
16-byte alignment for b96/b128 in aligned mode (the b128 restriction in
unaligned-access mode is a compiler performance choice).
No public source establishing the console driver's setting was found.

Both read/write paths therefore refuse known constant effective addresses
that are not aligned to 2 bytes for shorts, 4 for b32, 8 for b64, or 16 for
b96/b128. Bytes have no alignment restriction. The check follows constant
VGPR copies only when their EXEC covers the consuming lanes, adds the full
16-bit immediate with u32 wrapping, and checks both scaled offsets for paired
accesses. This is a conservative translation policy, not a claimed hardware
alignment rule. Addresses not proved constant retain the existing lowering: subwords
keep all byte bits, while wider accesses select dwords with `byte >> 2`.
Their unaligned console behavior remains unverified; the refusal is limited
to constants until the console mode is established.

Stores merge with a relaxed Workgroup compare/exchange retry loop at the
backing-word width; concurrent writes to disjoint bytes or halves cannot
lose each other's updates. Subword reads use atomic backing-word loads as
well, so reading a neighbouring byte does not race with that merge. A short
crossing a dword boundary uses two masked updates, with no atomicity promised
across the boundary. An access must fit completely within the declared byte
size: invalid reads return zero (only in the selected half for D16), and
invalid stores are dropped. GDS and programs without LDS remain refused.

The existing single LDS allocation is reused: `ceil(bytes / 4)` u32 words,
or `ceil(bytes / 8)` u64 words when 64-bit LDS atomics require that backing.
Ordinary byte/short accesses do not require `shaderSharedInt64Atomics` and
add no shared allocation. Tests use synthetic instruction lists and numeric
byte streams, including same-word contention, both backing widths, offsets,
EXEC, signed limits, D16 preservation, boundary crossings and invalid bounds.
The lane-varying crossing cases test this backend's byte handling, not the
console's alignment mode. Separate translation tests cover aligned constants,
misaligned refusals, offset carry/wrap, all read/write widths and paired forms.
These are static storage bounds; no memory or performance measurement is claimed.

**DS swizzles.** Offsets below `0x8000` apply the encoded five-bit AND, OR and XOR
masks inside each group of 32. `0x8000..0xbfff` permutes quads. `0xc000..0xdfff`
rotates inside each group of 32, preserving the bits selected by offset[4:0]; direction
is bit 10 and amount is bits 9:5. `0xe000..0xffff` is FFT mode. Higher unused bits in
these modes do not select a quad permutation (AMD RDNA2 ISA, §12.13.1). Rotations
follow the pseudocode rather than the contradictory mask=1 worked examples, supported
by published RDNA2 hardware measurements.

New non-quad swizzles require subgroups of at least 32 and converged per-lane flow.
Quad-local swizzles retain their support under per-lane flow, including at a branch's
join: the divergent-phi region alone does not invalidate a quad source. They keep the
disabled/absent-source handling of the new translation.
Graphics use subgroup shuffles; disabled or absent sources yield zero and EXEC-disabled
destinations keep their previous value. Compute/mesh use local-index addressing and
a workgroup exchange in a block every invocation runs once, including at equal widths.
Its reusable array holds one source dword per invocation (`4 * workgroup_lanes` bytes,
at most 4096 bytes), with a barrier after stores and after readers retire. These are
static storage bounds; no GPU memory or performance measurement was made. GDS and
unproved control flow remain specific refusals. Tests use synthetic instruction lists,
ISA examples and numeric offsets assembled by LLVM, never shader data.

A wave32 program is under the same rule on subgroups below 32 (lavapipe 8, some Intel
stages). The probe modules of the tests (`translate`, `translate_wave`) are not subject to it.

**Wave32 compute entries.** The old blanket refusal in `io::refuse_entry` is removed.
GFX10 compute uses the same enabled x/y/z thread-id VGPRs and group-id SGPRs in both
wave modes. `LocalSize` and dispatch counts are unchanged; each invocation remains one
thread. The IR already limits EXEC/VCC masks to their low dwords in wave32, and the console
lane index uses `LocalInvocationIndex & 31`. Wave-dependent operations still pass through
`refuse_wave`: a subgroup of 32 can supply a wave32 ballot, count or reduction, while other
widths retain the existing dependence checks. This keeps the existing wave64-on-32
exchange path separate. Tests validate 3D ids over two waves per group, 32-bit mask save/
restore and counts; the optional device test checks a 2x2x2 dispatch of 4x4x4 groups.
No GPU or corpus run is implied by those translation tests.

**Historical corpus snapshot, before the exchange extension**
(`nativ64-shader --spirv --stats --subgroup <n>`, release, same 19101 blobs; not rerun here):

| | structured | of them depending on the wave on 32 | SPIR-V valid on 64 | valid on 32 | refused |
|---|---|---|---|---|---|
| all | 13321 | 1318 | 3492 | 3429 | 63 |
| cs | 1124 | 101 | 279 | 265 | 14 |
| mesh | 5236 | 216 | 0 | 0 | 0 (all stop at `s_load`, chunk 9) |
| ps | 5862 | 979 | 2665 | 2616 | 49 |
| vs | 1099 | 22 | 548 | 548 | 0 |

First dependence of the 1318 (block order): the wave-wide branch in 1297 (ps 969, mesh 216,
cs 90, vs 22), a lane count in 10 (cs 6, ps 4), the first lane of a mask in 6 (ps), a
reduction in 5 (cs). The 63 refused in that snapshot are a floor: the others of the 1318 stop
at another gap first and will be refused once it closes. The first-lane and branch-vote exchange above
changes compute/mesh coverage while preserving pixel acceptance; current counts need a new
corpus run.

**What the rule does not cover**

- `subgroupSize` is the device's default, not a promise per pipeline. A device that reports 64
  may run a stage at 32 (AMD compiles some stages wave32) and no pipeline asks for a size or
  full subgroups yet: step 1 below closes it.
- Compute lanes are assumed to follow `LocalInvocationIndex` inside a subgroup (they did in
  the device test); the first-lane and branch-vote exchanges do not depend on it.
- Width-independent approximations stay as they were: scalar bits used as lane masks read
  bit 0 (7a).

**Proposed fix (chunk 7d, to be approved)**

1. **Required subgroup size** (`VK_EXT_subgroup_size_control`, core in 1.3): where the stage is
   in `requiredSubgroupSizeStages` and `maxSubgroupSize` is 64 or more, ask for the program's
   wave size, with full subgroups in compute. Little code and the host runs the program as
   translated, for every stage. Only some hosts (AMD); a compute group whose X size is not a
   multiple of 64 must be relinearised (`LocalSize` of the whole group, ids derived from the
   index).
2. **Split form** for compute and mesh the exchanges (above, built) do not
   cover: one invocation carries console lanes `i`
   and `i + 32`, on 32 full host lanes. Registers and masks become pairs; every vector and
   memory instruction is emitted twice, each half under its own `active`; a per-lane branch is
   taken when either half takes it, so flow goes back to predication; reductions combine the
   halves first, prefixes add the low half's total to the high one, ballots give two words,
   `v_readlane k` picks half `k / 32`. Exact, but a second emission mode with its own tests,
   about twice the vector code and registers in each invocation (more VRAM for spills), and
   `Proved` guards lost. Only wave-dependent programs would use it.
3. **Pixel and vertex** cannot use workgroup exchanges. Their partial-wave model remains;
   proving that no program assumes more than 32 launched lanes is separate work.

## Inputs and outputs

**User SGPRs.** A VS/PS/CS receives user-data dword i in `s[i]`; merged stages and mesh have 8
system SGPRs first (`s[i+8]`) **[independent]**. Seen: the VS's root descriptor (layout `user
data 8, 2 SGPRs`) is read as `s8:s9`; the PS gets the primitive mask in `s10`, right after
its user SGPRs (`s_mov_b32 m0, s10` before `v_interp`) **[seen]**.

**Entry SGPRs below s8, per stage** (first reads before any write, whole corpus **[seen]**;
meanings **[independent]** unless said):

| Stage | Reads in s0..s7 | Meaning |
|---|---|---|
| VS | `s[4:5]`, 332 of 1034, only as `s_swappc_b64 s[4:5], s[4:5]` at the entry | fetch routine address: the call is replaced by the attribute values (Vertex input) |
| PS | none | — |
| Mesh | `s3`, all 1569, by `s_bfe_u32` | merged wave info: wave index in the group, bits 24-27 |
| CS | `s4..s7` in most of the 2734 (`s[4:5]` as an SMEM base, `s6`/`s7` multiplied by group sizes), a few `s0..s3` | user SGPRs then group id x/y/z and group info, as `COMPUTE_PGM_RSRC2` (stage data E+0x24) enables them; scratch offset last |

So `EntryRegs` comes from the stage data, not from a guess: CS from `RSRC2` (user SGPR count
bits 5:1, group id x/y/z bits 7-9, group info bit 10, scratch bit 0) and the thread-group size
(E+0x28, 3 × u32); mesh from its record (E+0x448: group size in lanes, maximum vertices and
primitives, user SGPRs, topology; code at E+0x45c) plus `s3` and `v5` (group id × group size,
read through `v_readfirstlane`). A live-in still unexplained is an error naming the register.
That 332 VS read the fetch address while 702 pull their vertices themselves is seen; that the
call appears exactly when the stage data lists attributes is **[unverified]**.

**Root block.** Per draw the backend builds, from the recorded root arguments (`RootTable`,
`RootConstants`, `RootView` in `command.rs`) and the program's layout table, a *root block*:

```text
u32 user_data[32]   the values the console would load into user SGPRs (constants as given,
                    root descriptor = its 64-bit address, table = low 32 bits of its address)
u64 param_base[N]   per root slot: table → address of its first descriptor in heap memory,
                    root descriptor → its address; heaps (types 5, 6) → heap start
u64 view_table      address of the view table (Resources)
u32 table_reach[32] per table user SGPR: the bytes imported from its address on
u32 user_high[30]   user dwords 32..61 (compute parameters past the user SGPRs, below)
```

It reaches the shader as a push constant holding its device address (8 bytes; BDA is already
required by our backend). A user SGPR read is `user_data[i]`.

**Extent of a root descriptor.** A root descriptor is an address with no length: the backend
imports an estimated span from it, which stops at the end of the allocation holding the address,
even when the next allocation is adjacent and committed (an import over both would pin the
neighbour on a guess, and go when it is freed). Known limit: a shader reading past that border,
through a buffer lying on the two allocations and bound by a root descriptor, may fault the GPU
unless another import (a descriptor table, a pointer with a size) covers it. Each such address is
logged once (`estimated span cut at the allocation border`); `NATIV64_VA_LOG=1` names the
address of a fault.

**Compute user data past 16.** When a compute layout puts parameters at user dword 16
or later and has no row at dwords 0-1, `s[0:1]` is the address of the spilled user data:
byte zero names user dword 16, with the address's high dword optionally masked to 40 bits.
`spirv/emit/user_data.rs` recognizes scalar and 64-bit copies, clearing the base's alignment
bits, and low/high additions whose `s_addc_u32` consumes the matching low-half carry.
An addition within the base dword needs no carry. It reads `s_load_dword`, `x2`, `x4`, `x8`
and `x16` from the root block, including computed SGPR offsets with proven unsigned bounds
(masks, shifts, constant additions and bounded joins). RDNA2 discards the low two bits of
the base, immediate and SGPR offset **separately**; the immediate is signed, the SGPR offset
unsigned. The combined immediate/SGPR offset must be nonnegative, and the complete load
must end by user dword 61.
An unbounded offset, a range crossing that end, or an address whose displacement cannot be
proved within the block is refused explicitly; no fallback reads through the original address.

The logical user array is not contiguous physical memory: dwords 0..31 are `user_data` at
byte 0, and 32..61 are `user_high` at byte 520, after the table addresses, view-table address
and table reaches. Each loaded dword maps independently, including vectors straddling 31/32;
metadata is never read as user data. Results retain user-data provenance, so a buffer built
from a root descriptor loaded this way does not require arbitrary-address translation.
Table/heap words are read like the corresponding user SGPRs; fixed indices also retain their
table provenance for later descriptor loads. Tables themselves remain at user dwords 0..31.
Interpreter tests cover every available constant index at all five widths, computed offsets,
31/32 crossings, the last dword, component alignment, pointer copies/additions and refusals;
the emitted modules are checked with `spirv-val`.

**Title pointers in root constants.** A word read through the spill address may itself be a
pointer: the title passes an address as root constants, which reach the root block unchanged,
and a title address means nothing to the device. A scalar load at a constant, nonnegative
offset through exactly two neighbouring constants (`lo`, `lo + 1`), or through
`(constant << 8) | k` (`s_lshl_b64` of the zero-extended constant by 8, `s_or_b32` with
`k < 256`), is listed in `Translated::pointers`; the backend translates that address at each
dispatch (`rootblock::fill_pointers`, 48 address bits) into `table_base[lo]`, a slot constants
never use, and the load adds its offset to it. A null pointer (both words, or the page, zero)
stays 0; any other address that is not that many bytes of GPU memory skips the dispatch.
Still refused: a pointer at user dword 32 or later (no slot), a run-time offset, any other
arithmetic on the words, and a word used in two forms. **Not covered:** the same addresses in
programs that do not spill (their scalar loads still use the constants as they are), and
`global_load` through them.

A load whose address is the program's own constant data is left to the constant-load proof
even when its index came from the user data or from a buffer reached through it.

**Vertex input.** The console prefixes a fetch routine that loads attribute k's channels into
VGPR `first + k` **[independent]**. Ours: each VS input (stage data) → its `ISG1` row → semantic
name and index → the pipeline's `InputElement` with that name and index → a Vulkan vertex
attribute (location = input index, format from the DXGI format, binding = input slot, offset),
strides set at draw (`vkCmdBindVertexBuffers2`). The VGPRs start as those attribute values. The
corpus VS has no inputs and pulls its vertices itself through a raw buffer **[seen]**. System
VGPRs of a hardware VS: v0 vertex id, v3 instance id (v2 primitive id) **[independent]** →
`VertexIndex` / `InstanceIndex` (minus the bases, D3D ids start at 0).

**Pixel input.** `SPI_PS_INPUT_ADDR` enables input VGPR groups in a fixed order (persp sample,
center, centroid i/j pairs; pull model; linear sample/center/centroid; line stipple; pos
x/y/z/w; front face; ancillary; sample coverage; fixed pos) **[spec]**. Raising:
`v_interp_p1` + `v_interp_p2` of `attr n` with one barycentric pair = an `Input` variable at
that attribute's location: perspective center = default, centroid = `Centroid`, sample =
`Sample`, linear = `NoPerspective`; `v_interp_mov p0` = `Flat` (D3D and Vulkan both take the
first vertex as provoking); linked fp16 inputs are unpacked before interpolation and f16
forms read and round the selected half (flat inputs retain their raw bits). Computed i/j
operands use the classification below. Barycentric VGPR reads outside an interpolation
dependency remain refused. Position → `FragCoord`,
front face → `FrontFacing`, ancillary → `SampleId`, coverage → `SampleMask`.

**Computed pixel barycentrics** (`spirv/emit/stage/bary.rs`). Classification follows SSA
definitions of both passes before entry VGPRs are emitted; a computed j must not be hidden
by the ordinary `p2` passthrough. There are two representations:

- A matched **f32** p1/p2 pair using linear **center** i/j plus the same derivative-scaled x/y
  offsets becomes GLSL.std.450 `InterpolateAtOffset` on the linked `NoPerspective` input,
  with `InterpolationFunction` capability. The recognized derivatives are full-mask DPP
  quad broadcasts (1 minus 0 for x, 2 minus 0 for y), followed by multiply/add, FMA, or FMAC chains.
  The offsets are recovered as the original literal bits, never by inverting a derivative
  matrix. Both coordinates must agree. Only multiples of 1/16 in [-0.5, 0.4375] are used,
  within Vulkan's guaranteed offset range and precision. This is limited to one block,
  unchanged EXEC, no phi, matching attribute/channel, and a
  closed coordinate graph whose partial sum has no other observer. Coordinate arithmetic
  is then omitted; this path needs no barycentric device extension.
- Otherwise the attribute uses `PerVertexKHR` `Input` arrays of three vec4s at the **same
  linked locations**. Entry i/j come from components 1/2 of `BaryCoordKHR` or
  `BaryCoordNoPerspKHR`; each used built-in has an input variable for its
  center/centroid/sample mode, with `Centroid` or `Sample` decorations where required. Entry weights
  reaching interpolation through mixed phis stay live on predecessors that skip
  the coordinate write; an undefined incoming coordinate is refused. Ordinary supported ALU,
  copies, selections, implicit accumulators and derivatives keep their original computation. p1 emits
  `fma(i, P1-P0, P0)` and p2 emits `fma(j, P2-P0, partial)`, preserving the partial result
  across instructions. Delta subtractions carry `NoContraction`. Thus different offsets
  for i/j, dynamic or out-of-range offsets, and perspective-weight derivatives use the
  explicit math; perspective weights plus screen-space derivatives do **not** generally
  equal perspective interpolation at an offset.

For linked fp16/pack2 inputs, the existing producer unpacking and low/high location mapping
are reused. `p1ll_f16` produces an f32 partial; `p1lv_f16` instead takes P0 from the selected
half of its explicit VGPR addend. `p2_f16` uses its explicit partial-sum source, applies the
existing RTE conversion, and preserves the other destination half. Even a proven affine
offset uses explicit vertex math for f16: the preserved half contains p1's partial bits,
which cannot be replaced by a complete interpolated value. Flat/raw-half transport
and all existing export-link checks remain in force. The previously documented uncertainty
about hardware-rounded f16 parameter deltas still applies; neither path promises identical
hardware interpolation rounding, denormal handling, or signed-zero behavior.

`backend/vk/device.rs` queries **both** `VK_KHR_fragment_shader_barycentric` and its
`fragmentShaderBarycentric` feature, enables them only together, and passes the enabled
feature through `Caps` / `Host`. Explicit vertex math requires this feature, including
when only j is computed, and otherwise returns a named `Unsupported`. Undefined coordinate
SSA values, interpolation source/clamp/output modifiers, unsupported ALU, and the native
three-dword pull-model entry group are refused with specific reasons; the latter's
reciprocal-weight representation is not inferred from ordinary i/j. Computed reads of flat
or raw-half attributes remain refused because their native parameter deltas are not proven.
Sample-coordinate inputs additionally require the enabled `sampleRateShading` feature.
Reusing an entry i/j VGPR after ordinary interpolation does not require barycentric
inputs when the existing EXEC guard analysis proves the write active in the current
invocation. This is the same proof used to omit the emitter's old-destination select;
loop phis used only by that dead preservation operand do not keep entry weights live.
Entry EXEC includes all translated invocations, including helpers. WQM and restored
EXEC use the same lane-sensitive proof; uniformity over covered pixels alone is not
enough. Partial EXEC, accumulator operands, and preserved destination bits still keep
their old weights live when observed.
Multiple evaluation modes of the same built-in are refused: Vulkan
`VUID-StandaloneSpirv-OpEntryPoint-09658` forbids duplicate `BuiltIn` inputs even
with different qualifiers. Different modes of the two distinct built-ins may coexist.
No interpolation function is applied to a barycentric built-in.

Sources: [KHR barycentric SPIR-V extension](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_fragment_shader_barycentric.html),
[KHR barycentric interpolation qualifiers](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_fragment_shader_barycentric.html),
[Vulkan built-in interface rules](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html#VUID-StandaloneSpirv-OpEntryPoint-09658),
[GLSL interpolation instructions](https://registry.khronos.org/SPIR-V/specs/unified1/GLSL.std.450.html),
and the RDNA2 ISA listed above. Tests use synthetic LLVM `gfx1030` fixtures, translation plus
`spirv-val`, and CPU execution of emitted SPIR-V for both passes, half packing, and
both lane outcomes of conditional coordinate writes. The
destination-half selector also reuses the existing gfx1013 fixture encoding. No private
corpus remeasurement or GPU rendering validation was done for this change; the 163-refusal
figure elsewhere is the earlier snapshot, not a count of shaders fixed here.

**Outputs.** VS `exp pos0` → `Position` (D3D clip space; the backend sets a negative viewport
height so y matches); `exp pos1..` with usage 7 → `ClipDistance`; `exp param n` → `Output` at
the location linked below. PS `exp mrt n` (after the 32_ABGR patch: raw 32-bit channels) →
`Output` location n, typed float/uint/int from the pipeline's `target_formats[n]` (Vulkan does
the UNORM/FP16 conversion); `exp mrtz` → `FragDepth` / stencil (`SPV_EXT_shader_stencil_export`)
/ `SampleMask` per its enable mask; `exp null` → nothing.

**Dual-source blending.** The pipeline's fixed state uses `D3D12_BLEND` values:
16/17 = SRC1_COLOR / INV_SRC1_COLOR, 18/19 = SRC1_ALPHA / INV_SRC1_ALPHA
([Microsoft enum](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_blend)).
These are not the CB_BLEND hardware codes (SRC1 starts at 15 there, per an independent implementation [unverified]). The second source is the MRT1 export (EXP target 1):
AMD RDNA2 section 11.1 identifies targets 0..7 as MRT0..7, an independent implementation
maps MRT1 to SV_Target1, and Microsoft's
[dual-source contract](https://learn.microsoft.com/en-us/windows/win32/direct3d11/d3d10-graphics-programming-guide-output-merger-stage#dual-source-color-blending)
feeds outputs 0 and 1 to the single target at slot 0. Facts only; no reference code copied.
For an enabled SRC1 blend factor, the backend enables the optional `dualSrcBlend` device
feature when supported and requests a PS variant: MRT0/MRT1 become `Location 0` with
`Index 0/1`, both using target 0's type and A8 conversion. Ordinary MRT exports keep their
locations. Missing device support, multiple targets, or an export beyond MRT1 refuse the
pipeline. The [Vulkan dual-source rules](https://docs.vulkan.org/spec/latest/chapters/framebuffer.html#framebuffer-ds-blending)
define the Index binding. Synthetic tests cover the factors, refusals and both export modes.

**Linking.** Pipelines are translated per VS+PS pair, so locations are assigned once: each VS
output row (`OSG1`) is matched by semantic name and index with a PS input row (`ISG1`), both
sides get the same location; an unmatched PS input reads its stage-data default.

## Resources

Our heaps do not hold RDNA2 descriptors: a view or sampler slot holds `"nVEW"` and a registry
index (`descriptor.rs`), slots 32 bytes (views) and 16 (samplers) (`info.rs`). A translated
shader keeps those heap bytes opaque: it finds *which slot* a descriptor operand comes
from and looks the view up by its index. Numeric reads use only fields that can be
reconstructed exactly from that view's metadata.

**Tracing.** Every descriptor operand (SMEM `sbase`, MUBUF/MTBUF `srsrc`, MIMG `srsrc`/`ssamp`)
and every SMEM address is traced through SSA (copies, phis that agree, adds of constants or of
one computed value) to a `Source`:

| Source | Seen as | Translation |
|---|---|---|
| `Loaded { param, offset, dyn }` | `s_load_dwordx4/x8` from a table or heap param | slot address = `param_base + offset + dyn`; index = u32 at slot + 4 (BDA load); view = `view_table[index]` |
| `Built { addr, words }` | code ORs a root descriptor's address into a V# (`s_or_b32 s1, s9, 0x10000`, `s2 = -1`, `s3` constant) **[seen]** | raw buffer at that address, size from `num_records` (−1 = unbounded), stride from dword 1 |
| `Static(slot)` | root type 4 | sampler created at pipeline build from `RootSignature`'s static sampler |
| `Code(offset)` | `s_getpc` + offset | constant data, folded at translation |

**PC-relative constants.** Literal-offset `s_load_dword*` already fold in the IR.
The emitter also proves inclusive unsigned bounds for scalar offsets from constants,
copies, unions of phi ranges, constant masks, non-overflowing left shifts/adds, logical
right shifts and unsigned bit fields of constant width (`s_bfe_u32`, `v_bfe_u32`). A
per-lane offset may also scale such a value with `v_mul_u32_u24` by a constant, when the
product of the 24-bit factors cannot wrap. It accepts these additional address constructions:

| Construction after `s_getpc_b64` | Required proof |
|---|---|
| `s_add_u32 low, low, offset`; `s_addc_u32 high, high, 0` | Bounded unsigned addend, no offset wrap, every resulting offset inside the code slice; reversed low-add operands also work |
| `s_mov_b64` or separate `s_mov_b32` copies of that pair | Preserve symbolic provenance and the matching high half |
| Acyclic phis of constant code addresses | All incoming values are code offsets; union of the load ranges stays in trailing data |
| Acyclic phis of computed code-address pairs | Match low/high operands on each predecessor, including the exact low add's SCC input to `s_addc` |

Per AMD RDNA2 sections 7.2.1 and 12.6, the computed base, immediate and SGPR offset each
ignore their two low bits independently; the combined immediate/SGPR offset must stay
nonnegative. Every possible byte of the complete load must lie after the last reachable
instruction and within the record's code slice. This includes the last dword of every
supported width (`s_load_dword`, x2, x4, x8, x16).

Address provenance propagates through SSA, including implicit SCC operands. Only the
listed constructions consume it: numerical uses of code halves or carries, mixed
code/numeric phis, recurrences, unbounded or wrapping additions, mismatched halves,
missing/overwritten carries and constant out-of-slice reads remain refused (an offset that is
merely not bounded is clamped at run time, below). Diagnostics name the
instruction (or phi), its byte offset and the missing proof. These conservative analyses
have a depth limit of 24; pair matching additionally permits at most 1024 visits per load.
The IR's existing constant, aligned, in-slice `s_setpc_b64` targets remain direct jumps,
including copies and literal add/subtract pairs. Runtime-indexed jump tables and unproved
indirect targets remain refused; this extension does not add dynamic indirect branches.

A counted loop may index the table: a scalar counter with one constant start `c`, a constant
step `d` and an exit test for equality with a constant `n` is accepted when `n - c` is a
multiple of `d` (the counter then meets `n` exactly and every read stays bounded). A step that
skips the limit or a start that never reaches it stays refused.

When that form does not apply, the counter's values are enumerated. The cycle is made of
phis, `s_mov_b32` copies and constant `s_add` steps, and an add may read another add, as in a
loop unrolled into several reads per trip (`i`, `i + 1`, `i + 2`, then `i += 3`). The inputs
from outside the cycle seed it: each is a bounded range of at most 1024 values. An add adds
its step and must not wrap. An edge past an unsigned order test keeps only the values that
take it: `s_cmp_{gt,ge,lt,le,eq,lg}_u32` of the value against a constant, either operand order,
with `s_cbranch_scc0/1` in the same block. An equality edge keeps only `n` and an inequality
edge every value but `n`, so a counter that steps 0, 2 (through an intermediate `+ 1`) and
loops back while it differs from 4 takes 0 and 2; one that starts odd never meets 4 and
grows past the cap. A counter that starts at 0, steps by 3 and loops
back while it is `<= 8` takes 0, 3 and 6, so it reads words 0 to 8. Every value the program
computes is in these sets, by induction over the execution. A set that grows past 1024
values is unbounded and stays refused, and so are signed compares.

An EXEC half is named by the value it equals through copies: `s_mov`, the dwords a
`*_saveexec` saves, and phis whose every input is that one value. So a mask restored on
one side of a branch is still the same EXEC past the join.

A value computed before EXEC was narrowed still holds for the narrowed lanes. The EXEC
chain is followed back through every `v_cmpx`, since a compare only clears lanes; only
the compares of a value against a constant also bound it.

A per-lane table address (`v_add_co_u32` / `v_add_co_ci_u32` under a `v_cmpx` bound) may be
overwritten by a number, or by the table read itself, under an EXEC whose lanes include
every lane the address was written for. The lanes left out then never held the address:
they hold the value the register had before the address was written. The proof and the
emitter read that older value for them, following back through such writes. This only
applies when the overwrite writes whole 32-bit registers in its active lanes: a table read,
an image read without D16 or a status word, an untyped buffer dword load, `v_fma_mix_f32`,
or another vector ALU operation without 16-bit destinations (SDWA only with a dword
destination), accumulators, lane access or interpolation. A narrower EXEC or a partial write stays refused, because lanes that held
the address would keep it.

A lane that keeps the address is harmless when a later whole write covers it before any
read: a reader whose EXEC is within that write's sees the new value. EXEC inclusion follows
`v_cmpx`, `s_and` / `s_andn2` / `s_or` / `s_xor` of masks, `*_saveexec` and phis, in wave64
and wave32 programs. A phi is followed only where the including mask is not computed again (it
strictly dominates the phi). The walk over one value's readers stops after 1024 values. The
cover is dropped across a phi where its EXEC could be computed again. This is the usual
case of a table address in a loop body whose register is reused by the next trip.

The older value may sit behind phis: a loop that reads the table into the address
registers and rebuilds the address at the end of each trip. The walk then follows every
incoming value, as long as each definition of the reading EXEC strictly dominates the phi
(the same EXEC covers every trip's writes) and no incoming value is a constant. An EXEC
computed again inside the loop stays refused. Code values never write the numeric
register variable, so the emitter reads the older value from it. The walk is limited to
1024 values; past that only the 16 nearest writes are followed. It runs once per old
operand and only where a code address can reach.

When that still finds an address among the old lanes, a second proof follows each address with
the EXEC it was written under (`Holders`, `still_read`). A register that held an address in the
lanes of one branch and is joined with its older value needs it: some lanes never held the
address, the others lost it later. A whole write under an EXEC that includes the address's
ends it, whether it comes before the old value is taken or after. That EXEC must be computed
above the address write and above every phi between the two. Every lane read later then
holds a number, which the numeric register variable has. Anything else stays refused: a
narrower last write, a read before it, an accumulator, an unrelated or recomputed EXEC.

**Run-time clamp.** An index no proof bounds (a float converted to an integer, a value read
from a constant buffer or a first lane, a bound wider than the data) is not refused: the load
address is clamped to the embedded data. The table is the constant data after the code when the
base address points there, else the whole program image. An index inside it reads the dword the
console reads; an index outside it, undefined on the console's side of the program, reads other
embedded bytes (the last entry for an address past either end). The address construction is
still checked: a broken carry, a mismatched high half (other than zero or the sign of the
offset) or a constant offset past the data stays refused. Proven loads are not clamped.
`nativ64-shader --spirv --stats` counts the clamped loads and the programs that have one.

Low halves are emitted into a separate bank of Private byte-offset variables. High halves
and carries remain symbolic; none is replaced by a device address or an arbitrary numeric
zero; code-only registers are omitted from numeric probe results. Proven constant-data
reads do not set the stage's external-memory-address flag. Only programs retaining symbolic
code operands (including phi inputs) keep a temporary copy of trailing dwords in the IR. Each
distinct proven read range becomes a read-only Private array with a constant initializer,
capped at 16384 dwords and shared by identical ranges. It has its own undecorated array
type, distinct from buffer arrays with explicit strides. Provenance analysis uses temporary
storage linear in SSA values and dependencies, with at most one Private offset variable
per involved scalar register; programs without symbolic operands allocate no analysis
vectors. No descriptor, buffer upload or persistent CPU cache is added. Temporary analysis
and native data are dropped after translation. The eight PC-relative tests executed with
llvmpipe peaked at 101012 KiB RSS, measured on the test process with Python
`resource.getrusage(RUSAGE_CHILDREN).ru_maxrss`, excluding compilation. This is a test-process
measurement, not per-shader allocation or hardware VRAM use.

**Synthetic comparison against `dee2a7e`.** Six constructed programs cover bounded add/carry,
commuted add, pair copy, split copies, constant-address phis and paired computed-address
phis. Refusals on those same fixtures: **6/6 before, 0/6 after**. Accepted probe and compute
stage modules pass `spirv-val`; llvmpipe execution checks numeric results at the bounds and
with large input values. Further tests cover all five widths, independent component
alignment, reuse, overwritten halves/carries, code-range boundaries, mixed phis and loops.
The supplied fixture files contain synthetic single-instruction encodings, not a private
corpus frequency survey. No private DXBC corpus was available for this change: the real
frequency ranking of these shapes and any reduction of the reported pipeline refusals
still require the remote corpus run. No corpus gain is inferred from this fixture count.
| `Memory` | address loaded from memory or root constants | raw BDA at the computed address |

The layout and used tables say which root slot each user SGPR range is and how many dwords a
descriptor has. A numeric read additionally needs a supported descriptor interpretation and
a proof of which bits it consumes; the registry index is never a native address or number.

**Descriptor provenance and remaining refusals.** These two failures are distinct:

- **No used-resource row names the image slot.** `Analysis::origin` traces a constant
  `(table SGPR, byte offset)` through loads, copies, agreeing phis and scalar spills.
  `io::used_rows` currently retains only root-type-3 SRV/UAV rows, and
  `StageIo::descriptor_kind` matches an exact offset. Heap rows (types 5/6), indexed
  descriptor ranges and disagreeing/dynamic origins therefore need more provenance.
  Matching those ranges still requires preserving the row's root type and establishing
  the meaning/bounds of its lower-bound/stride fields. For non-mip loads/stores whose
  kind is unknown, replay now supplies explicit provenance in the existing view record:
  kind 2 is a sampled texture, kind 3 an unordered texture, and kind 0 a hole or sampler.
  A load branches to `OpImageFetch` at level zero for kind 2 or `OpImageRead` for kind 3;
  a store executes `OpImageWrite` only for kind 3. Other tags return zero/drop the write.
  The descriptor load itself is inside the selected branch, and EXEC guards both the
  metadata read and the image access. Existing statically classified accesses keep
  their binding; a store to a known SRV is still refused. An ambiguous `image_load_mip`
  follows the tag too: a sampled tag fetches at the level, a storage tag reads at level 0 only
  (a storage view exposes one mip), so a level other than 0 on a UAV-tagged slot reads zero
  **[shortcut]**; the level is a run-time value, so this cannot be refused or logged at
  translation. Ambiguous `image_store_mip` stays refused (the run-time store has no level).
  Both tags carry the size metadata words, so numeric size reads stay valid under run-time selection.
  The SPIR-V image types and operations follow the
  [Khronos image instructions](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#_image_instructions).
- **Loaded descriptor words used as numbers.** Our heap slots hold a tag/index, not native
  V#/T#/S# bytes. A backwards bit-demand analysis follows scalar/vector copies, mixed and
  agreeing phis, and scalar spills to the original table load. Constant masks, logical
  shifts, unsigned extracts and `v_alignbit_b32` transfer only the relevant bits; an unknown
  operation or dynamic extract conservatively needs every operand bit. Live SCC and vector
  values preserved outside EXEC also contribute demand. Unused copies/joins need no bytes.
  Modified vector operations conservatively consume every bit. Mixed descriptor operands
  still need their symbolic identity and cannot silently turn into built descriptors.
  **A V# used as numbers is made whole.** A four-word table load whose value only ever
  reaches buffer operands (role 1) and whose opaque words (address, flags, format, an
  unproven mask) are demanded does not stay symbolic: the load returns the V# of the view
  record, `{base lo, base hi | stride << 16, num_records, selectors | format << 12 | 1 << 24}`
  (`numeric_v_sharp`), four zeros for a record that is not a buffer, and the loads it joins
  with by a phi or copy switch the same way (a fixed point). Such a value is a number like a
  root descriptor's address: the consumer builds the buffer from its words (`built_buf`), so the
  program's arithmetic and its use of the descriptor agree whichever path it took, and no
  path-sensitive proof is needed (a V# loaded into the registers a flag-guarded path reuses
  for data, the mixed phi the 761 refusals share). The base is the *device* address of the
  view record, already translated (the same kind as a root descriptor's), so the load does not
  set `memory_addresses` (`user_derived` counts these words, and a phi cycle adds nothing of its
  own). The format bits come from the record (dword 1 holds the DXGI format in its low byte and
  `unified_word3(typed code)` above; `bindless.rs`), so typed loads through such a V# decode as
  through the symbolic one. Swizzle, tid and cache bits are 0. `num_records` rounds a size up to
  the stride like the existing numeric read (a view that is not a whole number of rows reads
  less than a stride past its end). Images (T#, S#) keep their symbolic index: their address
  and tiling are not addresses a shader could use, and their numeric fields stay refused.

**Loop-carried table indices.** A descriptor index copied around a scalar loop, or
spilled to a scalar lane slot and read back in that loop, stays symbolic. The proof first
finds copy/phi/spill values reachable from a table load's first word, then removes values
with any input outside that set and propagates those removals. A cycle without a table
root, a numeric argument or constant mixed into a phi, and an undefined input are rejected.
Exact table offsets are a separate proof: disagreeing or unresolved cyclic origins use
the existing run-time view path. Numeric reads still need the same bit-demand proof;
no native address or descriptor field is invented. Synthetic loop tests reproduce the
old first-word numeric refusal and validate the corrected modules with `spirv-val`.
The graphs live only during one shader's analysis; GPU records and allocations do not grow.

**Full-corpus loop-index check (2026-12-01, base `82e1127`).** All 19,101 local
`.dxbc` files were processed with `nativ64-shader --spirv --stats --subgroup 32`,
before and after this change, in 32 sequential batches of at most 600 files under
`nice -n 19`. These are standalone stage totals; exporter pairs are separate.

| Stage | Validated before | Validated after | Gain |
|---|---:|---:|---:|
| cs | 765 | 766 | +1 |
| mesh | 5877 | 5877 | +0 |
| ps | 4088 | 4088 | +0 |
| vs | 1117 | 1117 | +0 |
| Total | 11847 | 11848 | +1 |

The top five first-refusal categories per stage on the base version are below
(fewer where fewer categories remain). Structuring and subgroup refusals are included;
parser/IR failures are outside this ranking.

- **cs:** implicit compute derivatives without proven complete quads (585); structuring (342); buffer_atomic_umin (274); program's own address outside a proven constant load (216); subgroup/wave incompatibility (109).
- **mesh:** subgroup/wave incompatibility (580); numeric descriptor words (185); barrier under a lane branch (35); structuring (4).
- **ps:** missing or mismatched fp16 export link (3007); numeric descriptor words (489); readfirstlane without proven pixel WQM state (304); structuring (220); computed barycentrics (163).
- **vs:** numeric descriptor words (18); program's own address outside a proven constant load (8); v_sub_f16 (6); exp pos1..3 other than clip distances (1).

Standalone fp16 PS reads still need a proven exporter link. Compatible declarations
and synthetic exporter validation do not recover the missing draw/pipeline association;
no physical interface is guessed. The loop-index fix addresses numeric descriptor
refusals instead, the second-largest category: 789 first refusals become 786 (CS 97
to 94). One program becomes validated; the other two now expose a barrier under a
lane branch and `ds_add_rtn_u32`, respectively.
The full report preserves every previously validated program identity
(blob hash, stage and record offset), and IR/structured counts are unchanged.
Every successful standalone translation and synthetic or real exporter pair passes
`spirv-val --target-env vulkan1.2`; there are no invalid modules. Corpus names and
contents have the same digest before and after. Workspace tests, both formatter checks
and clippy with warnings denied pass. GPU execution was not measured.

Across the 23 paired batches remeasured after resuming (009 through 031), peak
process RSS, including validator children, is 925,072 KiB before and
925,008 KiB after (`wait4` child usage). The extra proof graphs are local
to one shader analysis; no persistent cache, uploaded descriptor copy or GPU allocation
is added. GPU/driver memory was not measured.

**Numeric descriptor fields.** These fields come from the existing 32-byte view record:

| Proven operand kind | Word and bits | Host source |
|---|---|---|
| Buffer, four-word load | 1: 16..29 (`STRIDE`) | bound buffer view stride |
| Buffer, four-word load | 3: 0..11 (`DST_SEL`) | view component mapping already encoded as RDNA selectors |
| Buffer, four-word load | 2: 0..31 (`NUM_RECORDS`) | bound byte range, divided by stride and rounded up; raw stride 0 counts bytes; unbounded stays all ones |
| Image, eight-word load | 1: 30..31 and 2: 0..13 (`WIDTH`), 2: 14..29 (`HEIGHT`) | original resource dimensions minus one |
| Image, eight-word load | 3: 12..15, 16..19, 28..31 | view base/last mip and image type |

Buffer stride and destination-selector reads require a buffer use tracing back to a
four-word load, since four words also fit a sampler. A standalone bound-range query
retains the existing `num_records` path: it checks for a buffer view, computes the count
from its bound size and stride, and returns zero for other view kinds. A known sampler
operand remains incompatible with a buffer count read.
An eight-word table load retains the existing T# metadata path for a size-only query:
extracting dimensions or mip levels does not require an image instruction consuming that
same load. `texture_words` checks the view-record kind at run time, selecting the three
reconstructed words for an image and zero for other kinds as before.
Known incompatible operand roles and unsupported image dimensions still refuse numeric
reads. Kind 2 (sampled) or kind 3 (unordered 2D/3D) in the record classifies the binding.
Image size metadata now covers sampled and unordered views, including placed textures and
1D/array views; UAV base and last mip are both the selected mip slice. The kind tag, not the
metadata, chooses a run-time SRV/UAV binding; row/provenance checks still decide static ones. Samplers,
unresolved stride/selector interpretations and unsupported dimensions remain refused.
Copies and spills transfer operand roles without turning ordinary numeric values into
registry indices.

The console size fields are 16 bits, matching the sampled programs' 16-bit width mask and
height extract and the layout reported by an independent
implementation [unverified]. Another documents the generic GFX10 T#'s
narrower 14-bit dimensions and the V#'s 14-bit stride. These references supplied layout facts
only. The size record preserves resource-level-zero dimensions and the view's absolute mip
range; querying a host view alone would instead give dimensions relative to its base mip.
Native formats, image destination selectors, tiling, sampler fields and addresses remain
opaque. Buffer selectors use the existing exact view component mapping.
In particular buffer device addresses in the view record are host addresses, not native
numeric descriptor contents. Null/untagged slots keep the existing empty-record policy;
this does not establish a general native null-descriptor encoding.

Numeric refusals name the load, word, missing bit mask and field, table origin when known,
and the missing operand-kind proof when applicable. Image-slot refusals still name their
consumer and origin. Synthetic tests validate stride reads through a mixed phi and spills,
masked-out opaque bits, SCC demand, sampler/kind distinctions, unsupported fields, size
packing boundaries, unordered-view mip selection and independent SRV/UAV binding selection
with `spirv-val` for the shader modules.
The bit/role maps are temporary per-program analysis data; record size, GPU allocations and
persistent caches do not grow. Driver execution and memory have not been measured.

**Numeric-read sample (600 files).** Select file `floor(i * N / 600)` for `i = 0..599`
from the sorted `.dxbc` filenames (`N = 19101`); pass those files, never the directory, to
one `nice -n 19 nativ64-shader --spirv --stats` command at a time. Baseline: `3590302`.
Observed size consumers use T# word 1 bits 30..31, word 2's width/height fields and word 3's
mip fields. Buffer consumers include the record count, stride extracts and selector bits
through mixed phis. Address masking/shifting, full-word numeric copies and opaque sampler
contents are not size queries.

| Stage | Files | Translated and validated, before → after | First numeric refusal, before → after |
|---|---:|---:|---:|
| PS | 269 | 105 → 104 | 16 → 19 |
| Mesh | 215 | 198 → 201 | 16 → 13 |
| VS | 42 | 39 → 39 | 2 → 3 |
| CS | 74 | 21 → 21 | 1 → 1 |
| Total | 600 | 363 → 365 | 35 → 36 |

Three mesh programs become valid; one PS previously accepted without a complete bit/kind
proof is now refused. These are first-refusal counts: tightening a proof can expose a
numeric refusal before a program's former failure. The remaining first numeric refusals
read word 0 (19 programs), word 1 (15: eleven address-high reads and four unproven image
kinds) or word 4 (two depth/layer reads). No whole-corpus gain is inferred. All 365 emitted
modules validate with `spirv-val`; the fp16 synthetic-exporter total remains 68 validated
pairs. The final sample process peaks at 62352 KiB RSS (including validator children),
measured with `getrusage(RUSAGE_CHILDREN)`; GPU/driver memory and execution remain unmeasured.
No extra GPU records, persistent cache or uploaded descriptor copy is introduced.

**Standalone size-query compatibility (full corpus).** Comparing program identities on
`9068a30` and `7fc3e9d` finds 20 lost programs (16 PS, one CS, three VS), alongside
15 gains (11 mesh, four VS). The net VS gain of one hid three losses. The lost PS query
T# dimensions/mips without an image operand on the queried load; the CS and three VS
query V# `NUM_RECORDS` without a buffer operand. The baseline already reconstructed
these reads through `texture_words` and `num_records`, guarded by the view-record kind.
Requiring an operand role for these standalone queries unnecessarily removed that path.

Allowing these existing metadata interpretations without an operand role recovers all
20 losses. Bit-demand checks still reject opaque fields, known incompatible roles still
refuse, and buffer stride/selectors still require a buffer operand. Synthetic tests cover
standalone counts, constant/dynamic texture queries, the metadata guards and opaque-field
refusals. There is no allocation or persistent metadata change.

All 19,101 local `.dxbc` files were processed sequentially under `nice -n 19`, at most
600 files per batch, with a 32-lane host subgroup. The three binaries use the same stage
translation pipeline; every successful module passes `spirv-val --target-env vulkan1.2`.
The fixed program set contains every success of both comparison versions:

| Stage | Main `9068a30` | `7fc3e9d` | Fixed |
|---|---:|---:|---:|
| CS | 724 | 723 | 724 |
| Mesh | 5866 | 5877 | 5877 |
| PS | 3847 | 3831 | 3847 |
| VS | 1113 | 1114 | 1117 |
| Total | 11550 | 11545 | 11565 |

These are standalone translation/validation counts; device execution was not run.

Refusals identify the consumer instruction/block and the constant table origin when
known, or say that the slot is dynamic/merged. Synthetic tests cover missing exact rows,
dynamic slots and ambiguous mip refusals. The run-time
image selection modules validate with `spirv-val`; device vectors check sampled/storage
reads, null slots, stores to sampled/null slots, and inactive results, including an
invalid inactive descriptor index. The records stay 32 bytes and use the existing table;
there is no new buffer, staging allocation or persistent cache. Inspection of the emitted
module checks that two dynamic reads share one 16-byte Function temporary. This is a
static allocation measurement; driver allocation and register usage are not measured.

**View table.** At submit the backend appends, for each registry entry not yet materialized,
a 32-byte record `{u32 kind, u32 format, u64 address, u32 size or width/height, u32
depth/layers/mips, u32 image slot, u32 sampler slot}` to a device buffer, and creates the
Vulkan object: `VkImageView` into `textures[]` (sampled) or `images[]` (storage), `VkSampler`
into `samplers[]`. One descriptor set, three `UPDATE_AFTER_BIND | PARTIALLY_BOUND` arrays sized
from device limits, bound once; slot = registry index (one namespace, holes allowed).
Unordered textures (placed or not) carry kind 3, their view format and the same numeric
size/type/mip words as sampled views; they do not claim a synthesized native descriptor.
Buffers (CBV, raw/structured SRV/UAV) never need a descriptor: they are title memory, read by
`PhysicalStorageBuffer` pointers. Typed buffers (`buffer_load_format`, MTBUF) use the format
in the record and convert in the shader (chunk 9).

**Instructions.** SMEM `s_load*`/`s_buffer_load*` → BDA loads (bounds-checked against the
record size: out of range reads 0, as RDNA2 robust buffers do **[spec]**); MUBUF
`buffer_load/store_dword*` (`offen`/`idxen`, `inst_offset`, `soffset`) → BDA with the same
check. A raw store of 2 or 4 dwords is one vector `OpStore` (`Aligned` 8 or 16) when the
whole access is in range at an address aligned to its size, else one checked store per dword
(as 3-dword stores always are). Title memory is imported host memory, and the width decides
the GPU time: on an RTX 2070 (PCIe 3 x8), 518,400 invocations writing 16 bytes each took
85 ms in four 4-byte stores, 40 ms in two 8-byte ones and 1.2 ms in one 16-byte one; a 16-byte
store declared `Aligned` 4 was no better than four. Loads of the same memory cost the same
at either width **[seen]**. MIMG `image_sample*` → `OpImageSample*` on `OpSampledImage(textures[i], samplers[j])`
(`_l`, `_b`, `_d`, `_c`, `_o`, `_lz` variants), `image_load/store` → `OpImageRead/Write` on
`images[i]`, `image_get_resinfo` → `OpImageQuerySize(Lod)`; `dmask`, `dim`, `a16`, `d16`
shape the operands. FLAT/GLOBAL → BDA at the address. DS → a `Workgroup` u32 array of the
record's LDS size (compute later).

## SPIR-V emission

- **Our own builder** over the `spirv` crate (0.4.0+sdk-1.4.341.0, Apache-2.0 **[seen on
  crates.io]**: enums and constants only). A `Module` with sections (capabilities, extensions,
  memory model, entry points, decorations, types/constants deduplicated by key, functions),
  `finish() -> Vec<u32>`.
- **Target**: SPIR-V 1.5 (Vulkan 1.2, our floor), `PhysicalStorageBuffer64` addressing, GLSL450
  memory model; capabilities `Shader`, `PhysicalStorageBufferAddresses`, `RuntimeDescriptorArray`,
  `SampledImageArrayNonUniformIndexing` (`NonUniform` on indices from `dyn`), `Int64`,
  `DemoteToHelperInvocationEXT`, others on use (`Float16`, `ImageQuery`, `StorageImage…`).
- **Values are bits.** Registers are `u32`; each instruction bitcasts to its type (`f32`, `i32`,
  `f16x2`), applies modifiers (abs, neg, clamp, omod, opsel) and bitcasts back.
- **Exact semantics where they differ**: `v_mul_legacy_f32`/`v_mac_legacy` (0·x = 0),
  `v_min/max_f32` (IEEE mode: a NaN operand gives the other), `v_med3`, `v_cvt_pkrtz_f16_f32`
  (round toward zero: integer code), `v_rcp/rsq/sqrt` (host precision accepted), `v_frexp*`,
  `v_ldexp`, `v_bfe`/`v_bfi`/`v_alignbit`, 24-bit multiplies, carries of `v_add_co`/`v_addc`,
  `s_*` SCC rules, denorm/round mode from `s_setreg`/`s_round_mode`/`s_denorm_mode` (fixed
  per program: if it changes mid-program, error). One table entry per opcode, unit-tested on
  vectors (an independent project's measured data where it has some).
- **Stages**: hardware VS → `Vertex`, PS → `Fragment` (`OriginUpperLeft`, `DepthReplacing` if
  it writes depth, `EarlyFragmentTests` from `DB_SHADER_CONTROL`, later), CS → `GLCompute`
  (later). Wave64 and wave32 translate the same; the wave size only sizes masks.

**f16 compares.** `v_cmp_*_f16` and `v_cmpx_*_f16` in VOPC/VOP3 widen the low half
with `UnpackHalf2x16`, then use the f32 ordered/unordered predicates, with abs/neg after
widening. Inline float selectors are narrowed from the IR's f32 constants first; registers
and literals retain raw half bits. SDWA selects the high word when requested. LLVM gfx1013
accepts those SDWA forms but rejects VOP3 `op_sel` on these compares. `class_f16` instead
classifies the half bits directly, retaining subnormal and signalling/quiet NaN classes
(AMD RDNA2 section 12.9). Synthetic fixtures cover every predicate and class in both
encodings, cmpx EXEC, modifiers, inline/literal inputs, zeros, infinities and subnormals.

## Validation and cache

- **Tests**: every translation test runs `spirv-val --target-env vulkan1.2` when it is in
  `PATH` (installed here: SPIRV-Tools v2026.4) and skips that step otherwise; CI installs it.
  Decoder tests diff `disasm()` with `llvm-mc` when present. Test inputs are hand-written GFX10
  sequences (assembled once with `llvm-mc -show-encoding`, checked in as hex with their
  source) and synthetic containers built by a test helper; never game bytes. A corpus test,
  `#[ignore]`, runs over `$NATIV64_SHADER_CORPUS` (the dump directory) and prints a coverage
  report: programs translated, first error per program grouped by message.
- **Runtime check**: `NATIV64_SHADER_VALIDATE=1` runs `spirv-val` on each new module and
  prints the error with the program's hash.
- **Cache**: `$XDG_CACHE_HOME/nativ64/shaders/<hash>.spv` (fallback `~/.cache`). Key = 64-bit
  FNV-1a hash (in-repo, no new crate) of {translator version, each stage blob, linking
  inputs: RT format classes, input layout}. The file starts with a header: magic, translator
  version, total input length and a second 64-bit hash of the same inputs (other seed),
  compared on load; a mismatch or a bad file is a miss, never an error. Bump the version on any
  translator change.
- **Dump**: `NATIV64_DUMP_SHADERS=dir` writes each pipeline's blobs at creation
  (`<hash>.<stage>.dxbc`) plus `pipelines.txt` (pipeline id, stage hashes, root signature,
  formats, `first_frame=N` and `draws=M` (draws and dispatches), rewritten at most twice a
  second and at presents); `NATIV64_TRACE_DRAWS=1` prints one line per presented frame (Vulkan: plus `drawn=` and `skips=` of that frame; frames
  1..120, then every 60th: draws by kind, clears, copies, pipeline ids); `nativ64-shader` (a bin
  of `nativ64-gpu`) prints a blob's parts, stage data, layout and disassembly, and translates it.

Coverage check (2026-11-30, baseline `218d798`): the 19,101-file local DXBC corpus
was read with `nativ64-shader --spirv --stats --subgroup 32`, in 32 sequential batches
of at most 600 files under `nice -n 19`, before and after the image-kind change.
These are standalone stage totals; synthetic and real exporter pairs are separate.

| Stage | Validated before | Validated after | Gain |
|---|---:|---:|---:|
| cs | 745 | 763 | +18 |
| mesh | 5866 | 5866 | +0 |
| ps | 3847 | 4085 | +238 |
| vs | 1113 | 1113 | +0 |
| Total | 11571 | 11827 | +256 |

IR and structured counts are unchanged. No stage's validated count decreases in
any batch, and every counted translation passes `spirv-val --target-env vulkan1.2`;
the reports contain no invalid modules. The corpus contents were checked unchanged.
Workspace tests, stable formatting and clippy with warnings denied pass. The synthetic
image-selection device vectors also pass on llvmpipe.

## Real validation

The milestone check (CLAUDE.md) is the title's first splash/loading screen, compared with what
the title shows on the console (Legal/Terms screens; frames by `NATIV64_DUMP_FRAMES`). The
order below makes the programs that screen draws with work first: chunk 1's dump names them.

## Chunk plan

One Sonnet agent per chunk, each with its tests (filtered output: failures and summary only);
Opus review after each. Module paths are in `crates/nativ64-gpu/src/shader/`. The corpus is
41% pixel, 32% compute, 18% mesh, 12% vertex: compute and mesh are part of the main path, not
later work. The order serves the first screen: each chunk lands for all four stages unless
it says otherwise.

1. **Container and dump** (done; `container.rs`, `native.rs`, `bin/nativ64-shader.rs`,
   `pipeline.rs` hook). `NATIV64_DUMP_SHADERS`.
2. **Decoder** (done; `gfx10/`). Every encoding of the table, flow following, `disasm()` in
   LLVM syntax, `llvm-mc` fixtures per encoding (`tools/gen_gfx10_ext.py` for the vector-memory
   and packed ones). The whole corpus decodes.
3. **IR** (done; `ir.rs`): blocks, SSA dwords, implicit operands, phis, entry `Arg`s, constant
   folding, `s_getpc` data.
4. **Entry and flow cleanup** (`ir.rs`, `native.rs`): CS and mesh stage data (`RSRC2`,
   group size, mesh record), `EntryRegs` from stage data for the four stages (table in Inputs
   and outputs), far jump → direct jump, VS fetch call → fetch point, then **constant-branch
   pruning**: an `s_cbranch_scc*/vcc*/exec*` whose condition folded to a constant becomes a
   jump, unreachable blocks go, phis are recomputed (dominators change). Pruning sits here,
   before structuring, so chunk 5 never sees dead edges (fewer `If`s, fewer irreducible false
   alarms). Acceptance: `--ir` on the corpus, every program builds or stops on a named
   unsupported opcode, none on an unexplained live-in or a register jump; the report gives the
   count per error.
4b. **IR lowering of the memory and packed encodings** (`ir.rs`): MIMG, MTBUF, DS, VOP3P,
   FLAT/GLOBAL/SCRATCH get their `dsts`, `srcs` and implicit reads (EXEC, M0 for DS, the old
   value of written VGPRs; stores and atomics as side effects). After chunk 4 they are the only
   reason 6947 of 8634 programs do not build (MIMG 4035, MTBUF 1881, DS 633, VOP3P 349, FLAT
   47). Acceptance: the corpus report shows only named unsupported opcodes, a handful at most.
5. **Structuring** (`structure.rs`): mask typing, per-lane branches, guards and their
   removal, discard → demote, Ramsey tree, multi-level break lowering plan. Tests: if, if/else,
   nested ifs, loop with break and continue, a 2-level break, an irreducible graph (error), a
   cross-lane use (error); corpus count of programs that structure.
6. **SPIR-V builder + ALU** (done; `spirv/`): module builder, types/constants, registers as
   variables, structured flow from chunk 5, scalar and VOP1/2/3/C ALU for f32/i32/u32 and the
   exact-semantics list, `v_cvt_pkrtz`, `v_fma_mix*` (2179 + 135 uses in the corpus: the only
   VOP3P seen). Tests: `spirv-val` on each test program; opcode vectors through a small CPU
   evaluator of our IR where a GPU is absent.
   Scope decisions (Opus, before chunk 6): I/O and resources come later, so chunk 6 emits a
   **probe entry**: `GLCompute`, `LocalSize 1 1 1`, one invocation = one lane; every entry
   register is a `Private` `u32` variable initialised from a `StorageBuffer` input array (one
   dword per live-in, index in `EntryRegs` order), and every register still live at
   `s_endpgm` is written to an output array, so tests run vectors on a GPU when one exists
   (lavapipe in CI) and on the CPU evaluator otherwise, with the same bytes. EXEC and masks
   are a `bool` per lane (the lane is always active in the probe); SCC/VCC a `bool`/`u32`
   per the mask typing of chunk 5. Memory, export, interpolation, `s_sendmsg` and wave
   instructions are not emitted: the translator stops on the first one with
   `Unsupported { chunk: 7|8|9, op }`. `nativ64-shader --spirv --stats` reports, over the
   structured programs, those that translate and validate, and the others by first
   unsupported op; `--spirv --alu-stats` counts programs whose every **ALU** instruction is
   supported (non-ALU ops ignored): the chunk's acceptance is ALU coverage, not full
   translation. `--spirv <blob> -o x.spv` writes a probe module.
   **As built** (`spirv/`: `builder.rs` module builder over the `spirv` crate, `alu.rs` the
   semantics, `emit.rs` the translation, `gpu.rs` the optional device runner of the tests).
   * One table, two backends. `alu::exec` is the per-opcode table, written once over a
     `Backend` of ~20 primitives on 32-bit bits (`ibin`, `fma`, `fcmp`, `select`, `pack_half`...);
     `Cpu` (the evaluator the unit tests run on) and the SPIR-V `Gen` both implement it, and
     `Dry` asks whether an opcode is supported (`--alu-stats`). Everything else (abs, neg,
     clamp, omod, opsel, SDWA selects, guards `v = active ? new : old`) is in the table.
   * Probe layout (`Probe`): bindings 0 / 1 of set 0, `inputs` = one dword per entry register
     sorted by `Reg` (EXEC's slot unused, EXEC starts true), `outputs` = one dword per
     register variable `(Reg, is_mask)`, written at each `s_endpgm`; a mask is 0 or 1. A wave64
     mask pair holds the lane's bit in both dwords (a pair is one bit, as the branch tests
     read it); the lane is console lane 0, so a scalar read as a mask is its bit 0.
   * Flow: `Block` and `Loop` are `OpLoopMerge` with a continue block that only goes back;
     a `Loop`'s continue block also counts the invocation's trips and leaves through the
     merge after `LOOP_LIMIT` (2^20, `emit.rs`) units, as if the loop had ended; a trip costs one
     unit per `LOOP_COST_WORDS` (32) words of its body (at least one), so a big body gets few
     trips (a 20000-word loop body, run to 2^20 trips, kept an RDNA2 card past the kernel's
     10 s ring timeout: GPU reset, VRAM lost). A trip count read
     from memory the host never wrote, or wrote late, can be billions: one such dispatch
     (`[1, 1, 1]`, a loop until a scalar counter equals a per-lane count) kept the GPU busy
     until the device was lost at the title's first autosave. Two independent implementations (limits 2^20 and 2^16)
     cap their loops the same way. Atomic compare-exchange
     loops are not capped. A multi-level `Br` stores a `target` code (block * 2 + kind + 1) in a function variable,
     breaks, and the `forwards` re-tests after each merge (reset to 0 where it resolves).
     Phi dsts need no copies: they share the register variable with their inputs; only a
     phi input that is a folded constant is stored, at the end of its predecessor, after the
     branch condition is read. Demotes are ignored (the probe only honours EXEC).
   * ALU covered: SOP1/2/C/K (32-bit, `_b64` moves, shifts, mask ops, `saveexec`, SCC rules,
     `s_setreg` of anything but the f32 round / denormal bits of MODE, which is `Unsupported`),
     VOP1/2/3/C for f32 / i32 / u32 (+ i64/u64 compares and shifts, 16-bit shifts / compares /
     add), SDWA (select, sext, abs, neg, `dst_sel`, `dst_unused`), `v_cvt_pkrtz_f16_f32`
     (integer round-toward-zero code), `v_cvt_f16_f32` / `v_cvt_f32_f16` (`PackHalf2x16`),
     `v_pack_b32_f16`, `v_fma_mix*`, `v_cube*`, `v_cmp_class_f32`, `v_perm_b32`, `v_bfe/bfi`,
     `v_alignbit/byte`, carries, 24-bit multiplies. f16 arithmetic, `v_pk_*`, f64 and
     `v_swap_b32` are `Unsupported { chunk: 6 }` (plan item 11).
   * Tests (23 in `spirv/tests.rs`): `fixtures.txt` holds the `llvm-mc` hex of every
     instruction used (`[w64] ` prefix for wavefrontsize64); each case gives vectors, runs
     them on the evaluator, translates and validates with `spirv-val --target-env vulkan1.2`
     (skipped when absent). `NATIV64_SPIRV_RUN=1 NATIV64_SPIRV_DEVICE=llvmpipe cargo test -p
     nativ64-gpu spirv -- --test-threads 1` also runs every vector (and the integer sweeps)
     on the device and compares register by register: all 23 agree on llvmpipe.
   * Corpus (8610 programs with IR, 2862 structure): `--spirv --alu-stats`: **8524** programs
     have every ALU instruction supported (2810 of the 2862 structured ones; cs 2633/2717, ps
     3292/3294, vs 1030/1030, mesh 1569/1569); 2176 of 15.3 M ALU instructions are not (f16
     and `v_pk_*`: 38 programs at most per opcode, `v_swap_b32` 10, f64 5).
     `--spirv --stats`: 5 programs translate and validate (all cs); the other structured
     ones stop on their first non-ALU instruction: `s_load_dwordx4/x8/x16/dword` (chunk 9;
     1973 programs), `s_swappc_b64` (the VS fetch call, chunk 8; 324), `v_interp_*` (261),
     `exp` (295), `ds_write*` (4).
   * Two IR gaps found: `s_bitset0/1_b32` did not read their destination (fixed in `ir.rs`:
     it is now an old-value read like `s_cmov`), and `s_andn1/andn2_wrexec_b32/b64` (52 k uses)
     write EXEC but the IR lists only their SGPR destination: they are `Unsupported` chunk 7
     until `ir.rs` models the EXEC write (`exec = sdst = src & ~exec`, `andn1`: `~src & exec`,
     per the ISA text, unverified).
7. **Wave ops and speculation** (`structure.rs`, `structure/`, `spirv/`): "Chunk 7 design"
   above, in three sub-chunks (7a IR and speculation, 7b uniformity / spill slots / waterfall /
   lane index, 7c whole-wave sections / quad ops / ballots). Acceptance: `--structure --stats`
   near the IR count, the remaining refusals named by `--structure --waves`.
8. **I/O** (`io.rs`): user SGPRs and root block; VS system VGPRs and vertex attributes; PS
   input VGPRs and `v_interp` raising; exports and linking by semantic; CS (`GLCompute`,
   `LocalSize` from the group size, thread id VGPRs, group id SGPRs); mesh (`MeshEXT`, one
   invocation per lane, `exp pos/param` per vertex, `exp prim` → `PrimitiveTriangleIndicesEXT`
   and cull, per-primitive params, `s_sendmsg GS_ALLOC_REQ` → `SetMeshOutputsEXT`).
   Milestone: one program of each stage translates and validates.
   **As built (chunk 8, VS/PS)** (`io.rs` stage I/O and linking, `spirv/emit/stage.rs` the entry
   points; compute and mesh I/O are still to do). `io::translate_stage(&ParsedShader, targets,
   link)` builds the IR from the stage's code, structures it and emits a `Vertex` or `Fragment`
   module (`OriginUpperLeft`, `DepthReplacing` / `StencilRefReplacingEXT` on use); the probe
   entry stays for the ALU tests. `io::translate_pair` links first (`io::link`), then translates
   both.
   * Entry: every `Func.args` register gets a value. `s[n]` in the stage's user range is
     `user_data[n]` of the root block (push constant = its device address as `u64`,
     `OpConvertUToPtr` to a `PhysicalStorageBuffer` struct of 32 dwords, `Aligned 4` loads);
     VS `s4:s5` (fetch address) and PS `s[end]`, `s[end+1]` (primitive mask, ordered-section id,
     only read for `m0`) are 0; any other SGPR is `Unsupported { chunk: 8, "entry sN" }`. VS v0 =
     `VertexIndex - BaseVertex`, v3 = `InstanceIndex - BaseInstance` (capability `DrawParameters`),
     v2 (primitive id) = 0. PS VGPR groups follow `SPI_PS_INPUT_ADDR`: position → `FragCoord`,
     front face → `FrontFacing` as 0xffffffff / 0, ancillary → `SampleId << 8`, coverage →
     `SampleMask[0]`; the pull model, line stipple and fixed position are `Unsupported`.
   * Vertex input: the fetch call defines `first_vgpr + c` for each channel `c` of each stage
     input's mask from an `Input` vec4 at `location = input index`, typed by the `ISG1`
     component type (float, uint, sint). The channel placement (sparse, `first + c`, as
     `EntryRegs::from_stage` already had it) is **[unverified]**: the stage data's `last_channel`
     is not read.
   * Pixel input: a stage-data input is an `Input` vec4 at its location, read by channel.
     `v_interp_p1` (VINTRP and VOP3 forms) computes the whole value and `v_interp_p2` passes its
     old destination through; the decoration comes from the barycentric group of p1's VGPR
     (centroid, sample, linear = `NoPerspective`; the input's flat flag gives `Flat`);
     `v_interp_mov p0` is `Flat`. One mode per attribute (two is `Unsupported`). Linked fp16
     inputs use the transport described in "As built (8, f16 interpolation)" above;
     `mov p10/p20` remains `Unsupported { chunk: 8 }`. A barycentric VGPR read other
     than by `v_interp` is refused; phis that only merge the entry value count as the entry value.
     An input with no vertex output of its semantic reads its default (`default & 3`: 0,0,0,0 /
     0,0,0,1 / 1,1,1,0 / 1,1,1,1, **[unverified]**, from the usual `SPI_PS_INPUT_CNTL` encoding).
   * Outputs: `exp pos0` → `Position`; `pos1/pos2` → `ClipDistance[8]` only when the stage data
     lists usage-7 outputs (other `pos1..3` uses are `Unsupported`); `exp param n` → `Output` at
     its linked location, dropped when no PS input reads it; `exp mrt n` → `Output` vec4 at
     location n, float / uint / sint from `dxgi_class(target_formats[n])` (float when unknown);
     `exp mrtz` channels 0, 1, 2 → `FragDepth`, `FragStencilRefEXT`, `SampleMask[0]` (channel 3
     is `Unsupported`); `exp null` nothing; compressed exports are `Unsupported`; an export under
     a lane guard is wrapped in the lane's condition.
   * Patches: the PS code is `io::stage_code`, with every export patch replaced by its `32_ABGR`
     variant, so every target exports four 32-bit channels (no `compr`).
   * Discard: the `s_andn2 live, live, exec` of a `Demote` becomes `if (exec bit) OpDemoteToHelperInvocation`
     (`SPV_EXT_demote_to_helper_invocation`); the branch to the exit is forced not taken, so the
     lane runs on as a helper.
   * Linking: `io::link` matches each VS parameter (`OSG1` row = register) with the PS input of
     the same upper-cased name and index (`ISG1` row = register); the shared location is the PS
     input's attribute number. A stage translated alone numbers its own (`param n`, `attr n`).
   * Memory and resource instructions (`s_load*`, `s_buffer_load*`, buffer / image ops) stay
     `Unsupported { chunk: 9 }`. `nativ64-shader --spirv --stats` uses the entries for the blob's
     own vs/ps record; `--spirv --pair <vs> <ps> -o out` writes `out.vert.spv` and `out.frag.spv`.
   * Tests (9, `spirv/tests.rs`, `mod stage`): synthetic VS / PS blobs from `fixtures.txt` and
     the container test helpers, each validated with `spirv-val`: fetch + `exp pos0` + `exp
     param`, `v_interp` pairs + `v_interp_mov` + `exp mrt0 done`, one decoration per barycentric
     group, barycentrics read elsewhere, linking by semantic, unmatched input, patch variant,
     chunk 9 still refused, discard.
   * Corpus (`--spirv --stats`): programs that translate and validate 365 of 3060 structured
     (was 5): vs 97 of 760, ps 263 of 1607, cs 5. Every other structured vs/ps stops on a
     chunk-9 op first (ps: `s_load_dwordx4` 707, `s_load_dwordx8` 636; vs: `s_load_dwordx4` 646,
     `s_load_dwordx8` 11, `s_buffer_load_dword` 6) except one ps (barycentrics read outside
     `v_interp`). The first-screen programs stop on `s_load_dwordx4` / `s_load_dwordx8` /
     `s_buffer_load_dword`, or translate (vs d2a2, ps 7ba0 and b40d).
9. **Resources and memory** (`resource.rs`): tracing table, BDA buffer loads with bounds
   (MUBUF, MTBUF typed formats, `global_load`), view table format, MIMG sample/load/resinfo/
   store, static samplers, DS → `Workgroup` LDS (compute, mesh). Tests: synthetic programs for
   each `Source`; one error test per refusal.
   **Chunk 9 design** (Opus, from the five first-screen blobs vs e5fcb71c, ps e2bcc91e, vs
   7fda1be8, ps c1d5a4b8, vs 28d887aa) **[seen]**:
   * A table user SGPR holds only the low 32 bits: the code sets the high SGPR to 0
     (`s_mov_b32 s9, 0`, then `s_load_dwordx4 s[4:7], s[8:9], off`). The layout rows of one
     user SGPR list several tables at `table dword` 0, 8, 16: the SGPR points at one block of
     32-byte slots and the SMEM offset (bytes) = `table dword × 4` picks the row; the used row
     with the same register says what it is (srv/cbv/sampler, 4 or 8 dwords).
   * Scope: **9a** (first screen) = SMEM `s_load*` / `s_buffer_load*`, MUBUF
     `buffer_load/store_dword*`, MIMG `image_sample` (+ `_l`, `_lz`); **9b** = MTBUF and `buffer_load_format` (typed),
     `global_*`, MIMG load/store/resinfo, DS/LDS, heap samplers from type-6 tables if unseen
     in 9a; each stays `Unsupported { chunk: 9 }` by name.
   * Root block grows: `u32 user_data[32]` (as chunk 8), then `u64 table_base[32]` (per user
     SGPR that the layout marks as a table: the full address its low 32 bits stand for, 0
     otherwise; filled by the backend, chunk 10), then `u64 view_table`. This replaces the
     per-root-slot `param_base` of Resources: the shader never needs root parameter numbers.
   * Sources, decided by tracing the descriptor operand's first dword through SSA: **Loaded**
     = SMEM load whose base low dword is a table user SGPR `n` (high dword folded to 0):
     slot address = `table_base[n] + offset (+ one dynamic value)`; registry index = u32 at
     slot + 4 when the slot lies within `table_reach[n]` and its u32 is `"nVEW"`, else
     `NULL_VIEW` (index 0, which the registry never hands out: an empty record, the hole
     image, the default sampler). A slot the title never filled, or filled itself, holds any
     number there, and an index past the view table and the descriptor arrays faults the GPU
     (NVIDIA Xid 13). A slot past the reach is in pages the import of the table left out
     (never written when it was imported, `gpumem.rs` `resident_extent`), whose device
     address may not be mapped; **shortcut**: a slot the title writes there later reads as
     no view until the table is imported again. **Built** = anything else (words computed by the program from user data or
     constants, e.g. a root SRV address ORed into a V#): decoded at run time as an RDNA2 V#
     (base = w0 | (w1 & 0xffff) << 32, **sign-extended from bit 47** as the hardware does, stride = w1 bits 16-29, num_records = w2; RADV places device addresses from `0xffff_8000_0000_0000`, a root descriptor hands the title the 48-bit form `(address >> 32) & 0xffff` so ORing a stride into word 1 stays a valid V#). S# that
     fold to constants (static samplers written by the code: `s_movk_i32 s0, 0x400`...) are
     **Code**: decoded at translation into a sampler description. A T# that is not Loaded, or
     a non-constant non-loaded S#, is `Unsupported`. A raw `s_load*` whose base is a 64-bit
     user SGPR pair (root descriptor) or computed is a BDA load at that address.
   * View table: 32-byte records indexed by registry index `{u32 kind (0 none, 1 buffer, 2
     image, 3 sampler), u32 dxgi format, u64 address, u32 size bytes (0xffffffff unbounded),
     u32 stride, u32 0, u32 0}`; only buffers read it. Images and samplers need no record:
     `textures[index]`, `samplers[index]` (set 0: binding 0 sampled images, binding 1 storage
     images, binding 2 samplers, binding 3 the `R64_UINT` views of the 64-bit image atomics;
     one variable per (dim, sampled type) aliasing the binding).
     Static (Code) samplers: set 1, binding k = k-th distinct description, listed in the
     translation output for the backend to create as immutable samplers.
   * Bounds: `s_buffer_load*` and MUBUF reads past `size` (Loaded) or `num_records` (Built,
     stride 0 → bytes) give 0 per dword; stores past it are dropped.
   **As built (chunk 9a)** (`resource.rs` the data the backend gets, `spirv/emit/resource.rs`
   the tracing and the instructions; the design above stands, with what is said here).
   `io::translate_stage` returns `Translated { words, samplers }` (`translate_pair` two of
   them): `samplers[k]` is the static sampler at set 1, binding k.
   * Root block: `RootBlock { u32 user_data[32]; u64 table_base[32]; u64 view_table;
     u32 table_reach[32] }`, offsets 0, 128, 384, 392, read in the entry block (the pointer dominates every later use).
     `StageIo::tables()` lists the user SGPRs the layout marks as tables or heaps (root types
     3, 5, 6, `first dword`); the layout's `used` rows are **not** cross-checked against the
     loads yet (a row's descriptor size and kind are not compared with what the code does).
   * Tracing (`analyze`, before emission): a `Loaded` descriptor is the result of an
     `s_load_dword*` whose base low dword is a table SGPR plus anything (arg, `s_mov`,
     `s_add_u32` of that and any value, phis that agree) and whose high dword folds to 0
     (constant, or `s_addc_u32` of zeros; another high dword is `Unsupported`). The load writes
     `index = u32 at table_base[n] + (low - user_data[n]) + imm + soffset + 4` to dword 0 of
     its result, keeping that registry index separate from numeric descriptor fields; a
     dynamic offset is whatever the program added to the low dword. Copies and phis retain
     the symbolic descriptor identity. Numeric reads now follow the bit/operand-kind proof
     in Resources above; any missing field is `Unsupported { chunk: 9,
     "the words of a loaded descriptor used as numbers: ..." }`.
   * Buffers: a `Loaded` buffer is `view_table + index * 32` (kind must be 1, else empty;
     size 0xffffffff is unbounded; stride from the record); anything else is `Built`: the four
     words read at run time as a V# (base = w0 | (w1 & 0xffff) << 32 sign-extended from bit 47, stride = w1 bits 16-29,
     size = `num_records` bytes, times the stride when it is not 0; -1 unbounded). Every dword
     read is `OpConvertUToPtr` + `Aligned 4` load under `if (offset + 4k + 4 <= size)`, else 0
     (a `Function` temporary holds the result); a store under the same condition (and the
     lane's EXEC bit) is skipped. Offset = `soffset + inst offset + voffset (offen) + index *
     stride (idxen)`; SMEM: immediate + optional SGPR. A raw `s_load*` (base not a table)
     reads at `lo | hi << 32 + offset`, unbounded; so do root descriptors. The API gives a root
     descriptor no size, so the backend imports `ROOT_DESCRIPTOR_SPAN` (1 MiB, cut at the end of the
     committed run) from its address, written by the title or not (`GpuMemory::translate_span`): a
     buffer only the GPU writes would otherwise be imported for one page and a fill past it fault.
     In a pool in device memory the span is 8 MiB (`POOL_ROOT_SPAN`) cut where the pool's views
     end: the first title reads a 2.3 MB buffer through a root descriptor, and a read past the
     span hangs RADV. A longer buffer still would. An import already holding 4 MiB from the
     address (or the whole run, if shorter) is used as it is, so that new addresses in a buffer do
     not grow a sparse buffer each time; a run that cannot be imported falls back to the 1 MiB
     span, then to the paths outside the pool.
   * Images: `image_sample`, `_l`, `_lz`, dmask any, dims 1D, 2D, 3D, cube, 2D array. The T#
     must be `Loaded`: `textures[index]` (`OpTypeImage` f32 per dimension, `UniformConstant`
     runtime array, set 0 binding 0, one variable per dimension aliasing the binding, `NonUniform`
     on the index and the loaded objects; capabilities `RuntimeDescriptorArray`,
     `SampledImageArrayNonUniformIndexing`, `ShaderNonUniform`). The S# is four constants
     (decoded to a `SamplerDesc`, deduplicated, set 1 binding k) or `Loaded` (`samplers[index]`,
     set 0 binding 2). `OpImageSampleImplicitLod` for `image_sample` (refused in a vertex
     stage), `ExplicitLod` for `_l` (last address dword) and `_lz` (0.0). `image_sample_c_lz`:
     `OpImageSampleDrefExplicitLod` at Lod 0.0, the compare value the first address dword, the
     result one value (dmask 0x1 only; 3D refused, SPIR-V has no Dref on 3D); a constant S# it
     uses has `SamplerDesc::depth` set, which the backend makes a comparison sampler of the S#
     function (`compareOp` = the S# code). Through a heap sampler (`Loaded`) the Dref reads
     `samplers_cmp[index]` (set 0 **binding 4**) instead of binding 2: a depth compare through
     a sampler without `compareEnable` (or a plain sample through one with it) is undefined in
     Vulkan, with no validation error. `a16`: the coordinates and the level are f16 pairs
     (low half first, `UnpackHalf2x16`) after the compare value and the gradients, which keep a
     dword each (llvm-mc: 5 dwords for a 2D `image_sample_d ... a16`); `d16`: results packed as
     half pairs as d16 loads (see below). Refused: tfe, lwe, unorm, MSAA, 1D array, the other
     sample variants (`_b`, `_c`, `_o`) by name; `_d` is translated (see below).
     Cube: the hardware address `(s, t, face)` is turned back into a direction (`2 * (x - 1.5)`
     per face plane, the usual face order and signs) **[unverified]**: the `1.5` and the face
     numbering are from the ISA text, not from a captured cube sample.
   * Still `Unsupported { chunk: 9 }` by name: MTBUF, `buffer_load_format*`, `buffer_atomic*`,
     tfe / lds on MUBUF, `global_*` / `flat_*`, DS, `image_load/store/resinfo/atomic`,
     `s_store`, `s_dcache*`. A loaded S# is read from `slot + 4` like a view (**[unverified]**:
     no type-6 sampler table has been seen in a blob).
   * Guesses **[unverified]**: the S# field layout (words 0-3, as `SQ_IMG_SAMP_WORD0..3`;
     checked against another decoder in the reference mirror for filters, address modes,
     anisotropy, compare, LOD range and bias, border type) and the V# layout come from the
     public tables; a structured V# (stride > 0) is bounded by `num_records * stride` bytes
     instead of the hardware's index and offset checks; the out-of-range rule is applied per
     dword (a dword that straddles the end reads 0); helper invocations are not excluded from
     stores.
   * Tests (synthetic VS/PS from `fixtures.txt`, each validated with `spirv-val`): loaded
     CBV + `s_buffer_load`, dynamic table and buffer offsets, Built V# from a root descriptor
     with offen / idxen loads and a store, raw `s_load`, loaded T# + constant S# (and
     `SamplerDesc` equality), loaded S#, every sample form and dimension; one refusal each for
     a T# not loaded, a non-constant S#, descriptor words used as numbers, implicit LOD in a
     VS and four 9b operations by name; `SamplerDesc` decoding. The out-of-range rule has no
     execution test: the probe harness runs `GLCompute` with no root block, and no stage
     can be run on the CPU evaluator yet (chunk 10's llvmpipe run covers it).
   * First screen (`--spirv --stats`): the five blobs (vs e5fcb71c, ps e2bcc91e, vs 7fda1be8, ps
     c1d5a4b8, vs 28d887aa) all translate and validate; `--pair` on (7fda1be8, c1d5a4b8) and
     (e5fcb71c, 7ba0e3e2) writes valid modules. Corpus: programs that translate and validate
     1368 of 3060 structured (was 365): vs 436 of 760, ps 927 of 1607, cs 5. First unsupported
     op of the rest: cs `s_load_dwordx4` 548 (compute I/O is not built), vs `buffer_load_format_x`
     221, ps a sampler neither constant nor loaded 174, ps `image_gather4_lz` 148, cs
     `s_load_dwordx8` 126, ps `image_load` 112, ps and vs loaded descriptor words used as
     numbers 109 and 84, ps `image_get_lod` 64, ps `image_store` 50.
   **As built (chunk 9b, the mesh stage)** (`io.rs::MeshIo`, `spirv/emit/mesh.rs`).
   * **Shapes seen [seen]** (6685 mesh programs of the corpus): all are groups of 128 lanes
     with at most 128 vertices and 128 triangles, 13 to 17 user SGPRs, no per-primitive
     output; every one reads the wave info only as `s_bfe_u32 s3, s3, 0x40018`, sends one
     `MSG_GS_ALLOC_REQ` and exports `prim`, `pos0`, `param0..17` and, for 1438, `pos1`.
   * **Entry.** User dword `i` of the layout is `s[8+i]` (`MeshIo::user`, `root_index`):
     the root block stays indexed by the layout's user dword, as the backend fills it, and
     tables and used rows are named by SGPR. Confirmed on a program whose layout puts a
     table at user dword 9 and whose code loads through `s17` at the offsets of its used rows
     **[seen]**. `s3` = wave index (`LocalInvocationIndex / 64`) in bits 24-27, nothing else
     (another use is refused); `v5` = flat group index × group size, `x + nx * (y + ny * z)`
     (**[unverified]**: the order for a dispatch of more than one dimension). The console
     lane index is `LocalInvocationIndex % 64`.
   * **Outputs.** Thread `i` exports vertex `i` and primitive `i` (**[unverified]** as a
     statement about the hardware; it is what the programs compute). The program runs as a
     function called by the entry point and exports into `Private` variables; `s_sendmsg
     MSG_GS_ALLOC_REQ` (thread 0) stores `m0` (vertices in bits 0-11, primitives from bit
     12) in a `Workgroup` dword. After the call: workgroup barrier,
     `OpSetMeshOutputsEXT` (counts clamped to the declared maxima), then each thread writes
     vertex `i` (`Position`, linked parameters, `ClipDistance` sized to the highest distance
     exported) if `i < vertices` and triangle `i` if `i < primitives`: indices are the
     9-bit fields at bits 0, 10, 20 of the `exp prim` dword, bit 31 (null primitive) gives
     the degenerate triangle (0, 0, 0).
   * **Resources** as in 9a; also `image_load` (the used rows give the kind) and LDS;
     `image_sample` with implicit derivatives is refused.
   * **Barriers.** A program with no `ds_*`, store or atomic shares nothing between its
     threads: its `s_barrier`s (one sits under thread 0's branch, on the empty-group path)
     only order the allocation and the exports, and are dropped. With shared memory they are
     kept, and refused under a per-lane branch.
   * **Linking.** `translate_pair` accepts mesh + PS: locations by semantic as for VS + PS.
   * Refused by name: topologies other than triangles, per-primitive outputs (none seen;
     they would need `PerPrimitiveEXT` on both stages), more vertices or primitives than
     lanes or than 256, messages other than the allocation, a program without it.
   * Tests: synthetic mesh blobs (`spirv-val`): entry modes and built-ins, clip distances,
     the pair with a PS, one refusal each. Not executed on a device: the backend has no mesh
     pipeline yet (chunk 10d: `DispatchMesh`, `ExecuteIndirect`; device needs
     `VK_EXT_mesh_shader`, 128-invocation mesh groups and subgroup operations in the mesh
     stage).
   **As built (chunk 9b, texture size words)** (`spirv/emit/resource.rs`,
   `backend/vk/bindless.rs`). The design's fallback for descriptor words used as numbers,
   as far as the corpus needs it **[seen]** (a sample of 1 blob in 8: of 267 programs that
   compute with loaded words, 259 read only words 1 to 3 of an `s_load_dwordx8`, the size of
   a texture). A sampled view of a 2D, 3D or cube texture now has a view record of kind 2,
   `{2, format, word1, word2, word3, 0, 0, 0}`: width - 1 (word 1 bits 30-31, word 2 bits
   0-13), height - 1 (word 2 bits 14-29), base and last level (word 3 bits 12-19) and type
   (bits 28-31); format, swizzle, tiling and depth bits are 0 (**[unverified]**: the public
   `SQ_IMG_RSRC_WORD*` layout, matching the shifts the programs apply to words 1 to 3). A
   table load whose words 1 to 3 are computed with reads them from the record (0 for a
   record of another kind); dword 0 stays the registry index. Word 2 of a 4-dword
   descriptor (`num_records`: corpus mesh/ps/vs programs clamp or compare against a buffer's
   size, `s_cselect`, `s_add`, `s_lshr`) is computed from a kind-1 record: the size in bytes
   for a stride of 0, else the size divided by the stride rounded up (a CBV's 16-byte rows,
   a structured or typed view's elements), all ones for an unbounded size, 0 for another
   kind. Numeric buffer reads now require a proven buffer operand and word 1's stride
   field and word 3's selectors are also reconstructed; sampler words are refused. Words
   0 and 4 to 7 of a T#, and the address/flags/format bits of a V#, remain opaque. A spill
   slot (`LaneUse::SlotWrite` / `SlotRead`, an SGPR spilled to a VGPR lane: corpus ps 85
   `v_writelane_b32` of word 0) every write of which is a loaded dword passes it on like a
   copy (origin kept when all writes share it); a slot mixing it with other values is still
   a numeric use subject to the same bit proof. Unordered texture views and 1D views
   now have numeric size records too (Resources above).
   **As built (chunk 9b, typed buffer loads)** (`resource.rs::typed_code`,
   `spirv/emit/resource.rs`). `buffer_load_format_x..xyzw` and `tbuffer_load_format_x..xyzw`
   with the addressing and bounds of MUBUF. The element decoding is one dword (components,
   log2 of their bytes, numeric type): from the instruction's format for MTBUF, from V# word 3
   bits 12-18 (a constant table of the unified formats) for a built buffer, from the view
   record's new dword 6 for a loaded one (the backend decodes the view's DXGI format; a typed
   view's record now has its element size as stride, 0 before). Components are converted at
   run time (unorm, snorm, uint, sint, float of 8, 16, 32 bits, from aligned dwords); a
   missing fourth component is 1, the others 0; a component past the end reads 0 bytes.
   Assumed **[unverified]**: the identity destination swizzle (`DST_SEL` of word 3 is not
   read), components aligned to their size. Of the packed layouts only 10_10_10_2 from bit 0
   (`R10G10B10A2`, hardware name `2_10_10_10`) is decoded. Not decoded (a built or loaded
   buffer reads 0, an MTBUF is refused): the other packed ones (10_11_11, 11_11_10...),
   scaled and BGRA formats.
   `buffer_store_format_xyzw` and its MTBUF counterpart now encode these same formats,
   using the descriptor's unified or legacy data/numeric format for MUBUF and the
   instruction's format for MTBUF. Float, normalized and integer values are converted
   and saturated to the component width; normalized stores round to nearest even.
   MUBUF stores apply the component-swap rules measured on desktop RDNA2 (published
   desktop measurements, not measured here on gfx1013). MTBUF accesses use identity selectors. Aligned dword
   stores use the existing device-address path; subword and 10:10:10:2 writes use a
   relaxed device-scope compare-exchange loop to preserve neighboring components even
   when different invocations update the same dword. Bounds and EXEC guard each write.
   Other format-store widths remain refused. `buffer_store_format_d16_xyzw` and
   its MTBUF form unpack x/y and z/w from two VGPRs before this same conversion:
   zero extension for UINT, sign extension for SINT, exact f16-to-f32 widening
   otherwise. Normalized d16 stores multiply the half significand by the integer
   maximum and round the integer quotient/remainder once. An intermediate f32
   multiply gives incorrect false ties, e.g. half 0x3801 times 65535. Selection
   happens on the widened values. The d16 store checks the
   complete encoded element before writing (RDNA2 8.1.5, formatted accesses are
   all-or-nothing), then reuses the existing EXEC guard and subword CAS path.
   No new view record or GPU allocation is needed.

   `buffer_load_format_d16_x..xyzw` and the MTBUF forms share the existing load conversion
   and selectors, returning two 16-bit components per VGPR, low half first. UINT/SINT
   saturate to 16 bits; floats round to half. UNORM/SNORM use an integer quotient and
   remainder to round directly to half, avoiding an intermediate f32's double rounding.
   Odd component counts preserve the final VGPR's upper half, and inactive lanes keep
   their old destination. The buffer/d16 layout is documented in the
   [RDNA2 ISA, section 8.1.4](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna2-shader-instruction-set-architecture.pdf).
   Tests validate synthetic modules with `spirv-val`; optional device tests
   (`NATIV64_SPIRV_RUN=1`) check raw encoded words, numeric boundaries, selection, bounds,
   EXEC and neighboring-lane byte writes. Loaded descriptors use the existing view
   record; no buffer allocation or cache is added. GPU execution and corpus validation
   remain separate from the local translation tests.
10. **Vulkan pipelines, draws and dispatches** (`backend/vk/pipeline.rs`): bindless set and view
   table upkeep at submit, root block per draw, graphics (VS+PS) and mesh (MS+PS,
   `VK_EXT_mesh_shader`) pipelines from translated stages + `GraphicsState`, compute pipelines,
   cache, `vkCmdDraw*` / `vkCmdDrawMeshTasks*` / `vkCmdDispatch*` replay. Real validation: the
   first screen against the expected frame.
   **Chunk 10 design** (Opus, from the first-screen trace and pipeline 56: vs e5fcb71c + ps
   7ba0e3e2) **[seen]**: vs e5fcb71c has one layout row (root type 1, first dword 8, 2 user
   SGPRs, root slot 0) and one used SRV row; its code builds a V# from `s8`, `s9 | 0x10000`,
   `-1`, `0x11014fac`, reads dwords 0 and 0xc of that buffer (low nibble = a kind, 3 / 4; bits
   7.. = offset, bits 3..8 = stride / 4), then loads position and colour at `offset + stride *
   v0`. No vertex buffer, no texture; the ps reads its interpolated TEXCOORD. So frame 2 needs
   memory, a root block, a graphics pipeline and `Draw`, nothing else.
   * Split: **10a** = GPU memory, root block, bindless set (empty), buffer view records,
     graphics pipelines (VS + PS), `Draw` / `DrawIndexed` into render targets, vertex and
     index buffers; dispatches, mesh, indirect and draws needing an image stay counted and
     skipped. **10b** = textures (title images detiled into `VkImage`s by `texture/`, views
     into `textures[]`, heap samplers into `samplers[]`), re-upload rule, then frame 4 and
     frame 565. **10c** = compute (after the cs I/O of chunk 8), mesh.
   * Vulkan floor becomes **1.3** (all three drivers here are 1.4): `dynamicRendering`,
     `extendedDynamicState` (topology, cull, front face, depth state, vertex strides
     dynamic), `synchronization2` if replay wants it; plus 1.2 `bufferDeviceAddress`,
     `descriptorIndexing` (update-after-bind, partially bound, runtime arrays, non-uniform
     indexing), `shaderDemoteToHelperInvocation` (1.3 core). `Gpu::open` refuses a device
     without them, naming the missing feature.
   * **GPU memory: title addresses are host addresses** (`xmem.rs`: graphics memory 4 GiB -
     1 TiB, `VirtualAlloc` above 1 TiB). Every address the backend hands a shader is
     translated **on the CPU** into a device address, never in the shader: root CBV / SRV /
     UAV pairs written into `user_data`, `table_base[n]`, view record addresses, vertex and
     index buffer bindings. `GpuMemory` (backend) keeps imported `HostBuffer`s by host range;
     `translate(va, len) -> Option<(vk::Buffer, offset, device address)>` finds the import
     holding the access, else imports a window (8 MiB; 256 KiB over pool memory) of the
     committed run around it (`committed_span`: the committed pages of its allocation, carried
     on into the allocations that follow it as far as the access runs, so one import may cover
     several), else fails (logged once; the draw is skipped). Only a **declared** length
     crosses into the next allocation (a view, a descriptor heap, a pointer's size): the 1 MiB
     a root descriptor asks for (`translate_span`) is our estimate and stops at the end of its
     own, so that freeing a neighbour does not drop its import. Memory outside the table that
     a shader reads: our own descriptor heaps, which become page-aligned and page-rounded
     allocations listed by `descriptor.rs` (`heap_ranges()`). Lifetime: the memory table
     and `xmem` (alias / unmap of physical pages) record every range they decommit,
     release or remap (`take_gpu_changes() -> Vec<(usize, usize)>`, cheap when empty); at the
     start of each `execute` the backend drops the imports overlapping a changed range (the
     queue is idle between submits: every `ExecuteCommandLists` waits), the whole import when
     any of its allocations changes. Imports never overlap: a miss whose range overlaps
     imports imports their union (clipped to the committed memory they lie in; at most
     128 MiB, past which the new range replaces them, unless it or one of them is longer than
     that by itself; ranges that only touch stay apart), so that two ranges across a window's
     end do not evict each other; the replaced imports live until the
     submission is done. A device address
     must fit 48 bits (a Built V# keeps 16 high bits): checked at import. The base is sign-extended
     from bit 47 when a V# is built, as the hardware does: RADV places its addresses in the upper
     half (`0xffff_8000_0000_0000` and up).
     Not covered: an address the program reads from memory (a pointer stored in a buffer),
     which reaches the GPU untranslated: `Translated` gains `memory_addresses: bool`, set when
     a raw SMEM load or a Built V# has a base that does not trace to user data; the backend
     skips such pipelines with a log.
   * **Root block per draw**: `{u32 user_data[32]; u64 table_base[32]; u64 view_table;
     u32 table_reach[32]}` (520 bytes, 640 apart, chunk 9a) written into a per-submit host-visible arena (256-byte aligned
     records), its device address in an 8-byte push constant (VS | FS). Filled from the
     list's current root signature and arguments (`RootSignature`, `RootTable`,
     `RootConstants`, `RootView`; graphics and compute kept apart) by the **stage's layout
     rows** (`first dword` = SGPR n, `user sgprs` = count, `slot` = root parameter): a
     constants parameter → its 32-bit values (from `table dword`); a root descriptor → the
     translated address as two dwords; a table → the low 32 bits of the translated handle
     address, the full one in `table_base[n]`. Rows of both stages are merged (same root
     signature). `view_table` = device address of the view buffer.
   * **Bindless and view table**: one descriptor set layout (set 0: binding 0 sampled
     images, 1 storage images, 2 samplers; `UPDATE_AFTER_BIND | PARTIALLY_BOUND`, sized by
     `min(device limit, 1 << 20)`), one pool, one set, bound for every draw; 10a writes no
     image. The view buffer (device-local + host-visible if available, else host-visible) has
     one 32-byte record per registry index (`descriptor.rs` `VIEWS`), grown by doubling;
     at each `execute` records for new indices are written: buffer SRV / UAV / CBV views get
     kind 1, the translated address, size in bytes (`0xffffffff` for none), stride (structured
     buffers; 0 raw); everything else kind 0 (10b fills images and samplers).
   * **Pipelines** (`backend/vk/pipeline.rs`), built at the first draw that uses them, cached
     by pipeline id with its outcome (`Built` or `Failed(reason)`, logged once): stages from
     `io::translate_pair` (VS + PS; a missing PS = depth only, VS alone), modules validated
     by `NATIV64_SHADER_VALIDATE`. Layout = set 0 + set 1 (the pair's static samplers as
     immutable samplers, deduplicated across both stages; the PS's numbering must be
     remapped or the pair shares one list: decide in `translate_pair`) + the push constant.
     Fixed state parsed from `GraphicsState.raw` (description and stream forms, same reader
     as the formats): blend per target (independent or not, logic op refused), write masks,
     alpha-to-coverage, sample mask, rasterizer (fill, cull, front CCW, depth bias / clamp /
     slope, depth clip → `depthClampEnable = !clip`, conservative → overestimation with
     `VK_EXT_conservative_rasterization` (no extra size; refused without the extension;
     **[unverified]** against the console's tier), depth-stencil,
     IB strip cut. Formats → dynamic rendering formats (`format::lookup`). Vertex input from
     `input_layout`: each element matched with the VS input of the same semantic name and
     index (ISG1 row = location), binding = input slot, rate per class / step rate (step
     rate > 1 needs `vertexAttributeInstanceRateDivisor`: refuse for now), stride dynamic.
     Topology: the type's first member, real topology dynamic. Dynamic: viewport, scissor,
     blend constants, stencil reference, depth bounds, topology, vertex strides.
   * **Draws**: replay keeps the list's state (pipeline, render targets, viewports, scissors,
     IB, VBs, root arguments, heaps); at a draw it begins dynamic rendering on the current
     targets (the `TitleImage`s of the RTV / DSV records, views made per record and cached),
     ending it at the next non-draw command or target change. Viewport `y + height, -height`
     (the D3D y-down convention); front face with that flip: `FrontCounterClockwise` false →
     `CLOCKWISE` **[unverified]**. `Draw` → `vkCmdDraw`, `DrawIndexed` → `vkCmdBindIndexBuffer`
     (translated address; R16 / R32) + `vkCmdDrawIndexed`. v0 stays `VertexIndex -
     BaseVertex` (chunk 8): with a non-zero first vertex or base vertex log once, the run says
     whether the title relies on it. A draw whose pipeline failed, whose memory did not
     translate, or with no render target is skipped (counted in `ReplayStats` by reason).
   * Tests (lavapipe): GPU memory (import on demand, reuse, drop after a recorded change,
     refusal outside the table); root block filling from a synthetic root signature + layout
     rows; a real draw: a synthetic VS (vertex id → position read from a root SRV buffer,
     like vs e5fcb71c) + PS (colour from a root constant) into a cleared RGBA8 target, read
     back and compared per pixel; an indexed draw with a vertex buffer; a pipeline that fails
     translation is skipped and counted.
   * Real validation of 10a: the title's frame 2 (`NATIV64_DUMP_FRAMES`) shows pipeline 56's
     draw (not the clear colour), frames 4+ the draws of 50545 / 50546 that need no image;
     compare with the console's first screen.
   **As built (chunk 10a)** (`backend/vk/{gpumem,rootblock,bindless,pipeline,draw}.rs`,
   `d3d12/pipeline_state.rs`; the design above stands, with what is said here). Draws replay:
   `Draw` / `DrawIndexed` into the images of the bound render and depth views, with the VS+PS pair
   of the pipeline object.
   * Floor: `Gpu::open` wants Vulkan 1.3 and names the first missing feature (`shaderInt64`,
     `depthClamp`, `independentBlend`, `shaderDrawParameters`, buffer device address, timeline
     semaphores, descriptor indexing: runtime arrays, partially bound, update-after-bind and
     non-uniform indexing of sampled / storage images, `dynamicRendering`, `synchronization2`,
     demote to helper invocation). Optional ones are enabled when present (clip distance,
     sample shading, wireframe, depth bounds, anisotropy, `VK_EXT_shader_stencil_export`).
   * GPU memory (`gpumem.rs`): as designed. The memory table (`nativ64::api_ms_win_core_memory`)
     records decommitted, released, replaced and remapped ranges (`mark_mapped` covers the
     `xmem` alias / unmap, so `xmem.rs` is unchanged) once `watch_gpu_changes` was called, and
     `take_gpu_changes` hands them out; `committed_run(addr)` is the unit of an import. A run is
     imported whole, shrunk inwards to the import alignment (so a run smaller than it does not
     import), and a descriptor heap that owns its memory (now page-aligned, page-sized, listed
     by `heap_ranges()`, its drop recorded as a change) is imported like title memory. The
     device address plus length must stay below 2^48. A range that runs past its import does not
     translate (no merging of neighbouring imports).
   * `Translated` gained `images` (a texture, sampler or static sampler is read) and
     `memory_addresses` (a raw scalar load or a built V# with a word that is not scalar
     arithmetic on user data and constants, e.g. a pointer loaded from a buffer). Both are
     decided by the tracing pass; a pipeline with either is `Failed` and its draws skipped.
     Decision for the pair's static samplers: none are supported in 10a (they come with images
     in 10b), so the pipeline layout is set 0 and the push constant only; `translate_pair` is
     unchanged and 10b picks between a shared list and a renumbering.
   * Root block (`rootblock.rs`): as designed (392 bytes, 512-byte records in a per-submission
     host-visible arena, its device address pushed for VS | PS). Rows of both stages go into one
     block, so a user SGPR that means two different things in the two stages (different root
     type or parameter) refuses the draw (`state`) instead of letting one overwrite the other;
     real root signatures should not do this **[unverified]**. Heap rows (types 5, 6) are filled
     as tables from the start of the first bound views / samplers heap **[unverified]**: no
     blob with such a row has run. Compute arguments are not tracked.
   * Bindless set and view table (`bindless.rs`): set 0 with three runtime-sized bindings
     (`min(device limits, 1 << 20)`, update-after-bind, partially bound), one pool and set,
     bound at every draw, never written. The view buffer is host-visible (device-local when
     the device has such memory), doubled when the registry outgrows it. Records of new
     registry indices are written at the first draw of a submission; a buffer view whose
     memory does not translate stays kind 0 and is tried again at each submission; all are
     rewritten when a recorded memory change happened. A view's resource is read through
     `resource::info_of_checked` (the registry never forgets a view, so the resource may be
     released or, in tests, fake).
   * Pipelines (`pipeline.rs`), cached by a serial the pipeline object now carries (an object's
     address can be reused), not by `shader::note_pipeline`'s id. Fixed state comes from
     `pipeline_state::fixed_state` (both raw forms; absent subobjects default as in D3D12).
     Refused with a reason (logged once, draws skipped as `pipeline`): stages other than VS and
     PS, compute, a blend logic operation, dual-source factors, conservative rasterization
     (later: only without the extension),
     more than one sample, patch topology types, instance step rates above 1, vertex formats
     without a mapping, a stage that needs images or reads untranslated addresses. Static
     rather than dynamic: cull mode, front face (`FrontCounterClockwise` false is `CLOCKWISE`
     **[unverified]**: the test pipelines cull nothing), depth test, blend, depth bias (the
     clamp and the depth bounds test are ignored). Dynamic: viewport, scissor, blend constants,
     stencil reference, primitive topology (kept in the pipeline's class), vertex strides and
     primitive restart (on only for a strip topology when the pipeline has a strip cut).
     `NATIV64_SHADER_VALIDATE` runs each module through `spirv-val` (a failure is logged and the
     pipeline is still built). A VS attribute without a semantic or without an input element is
     logged and left unfed. Pipeline targets must match the bound images' formats (typeless
     views and sRGB reinterpretation are not handled): a mismatch is a `target` skip.
   * Draws (`draw.rs`): list state is reset per list; rendering stays open over draws and state
     changes on the same attachments and ends at any other command, with a global barrier;
     the viewport is `y + height, -height`; one viewport and scissor (the first); a target view
     of several layers draws into its first. `ReplayStats` gains `drawn` and `draw_skips`
     (`pipeline`, `memory`, `target`, `state`); `ExecuteIndirect` counts as a `state` skip,
     dispatches and mesh dispatches stay counted only. A non-zero first or base vertex is logged
     once.
   * Discrepancy found, not fixed: `d3d12/pipeline.rs` reads the input layout, formats and
     samples of the description form 8 bytes above the standard header layout (it counts the
     stream output as 40 bytes, the header's is 32), while `pipeline_state.rs` uses the standard
     offsets (blend 120, rasterizer 452, depth-stencil 496). Titles seen so far create pipelines
     from streams, so neither was exercised **[unverified]**.
   * Tests (each GPU test also run on lavapipe with `NATIV64_GPU=llvmpipe`): memory table
     records and committed runs; GPU memory (import on demand, reuse, drop after a recorded
     change, refusal outside the table, heap memory); the flags of `Translated`; both raw
     forms of the fixed state; root block filling and its refusals; view records of buffer
     views, constant buffer views, unreachable memory and textures; real draws read back per
     pixel: a VS pulling its position from a root SRV (as vs e5fcb71c) with a PS writing root
     constants, under a top-half viewport and a left-half scissor, then a second draw into the
     bottom half reusing the pipeline; an indexed draw with a vertex buffer and a base vertex; a
     depth-tested pair of draws; skips counted by reason (no pipeline, a PS that samples, a root
     descriptor outside GPU memory, no target, a topology of another class).
   * Skipped (still counted): compute (10c), mesh and amplification, indirect, draws that read
     images (10b), multisampling, stream output, predication, queries.
   * Real validation of the title's frame 2 (pipeline 56) against the console's first screen is
     **not done** in this step (the title was not run); the synthetic draws above are the
     evidence so far.
   **Chunk 10b design** (Opus, 2026-11-26, from the 10a run and the blobs) **[seen]**: the log
   names pipelines by serial, so serial 50546 (refused "topology type 19") and 50547 (refused
   "images") are trace pipelines 50545 and 50546. Trace 50546's ps c1d5a4b8 is a textured,
   vertex-coloured quad: `s_load_dwordx8` of a T# at table SGPR + 0x20 (SRV row: table dword 8,
   register 277), a constant S# (`0x400, 0xc00000, 0x18f00000, 0`), `image_sample` 2D, times
   COLOR0. 19 is not a topology type: it is the console's `D3D_PRIMITIVE_TOPOLOGY` **QUADS**
   (per an independent implementation [unverified]: 17 rectangles, 18 line loop, 19 quads,
   20 quad strip); vs d2a23874 calls a fetch shader (`s_swappc_b64`).
   * **Images of title resources**: `VkBackend::images` stays the one map from resource to
     `TitleImage` (`replay.rs`). Each `TitleImage` gains an owner: **GPU** once it has been a
     render or depth attachment, a clear, copy or resolve destination, or an unordered-access
     target (its host memory is stale from then on and is never read again); **host**
     otherwise. Images get `MUTABLE_FORMAT` (views may reinterpret the format: typeless,
     sRGB) and `CUBE_COMPATIBLE` when 2D with a multiple of 6 layers; 3D resources get 3D
     images (1D refused by name). A host image is uploaded at the first submission that
     samples it, then again at a later one only if its content changed: an FNV/xx-style
     64-bit hash of its whole host memory (the console layout's size) is taken at the first
     sampled use in each submission and compared with the last upload's (counted: bytes
     hashed, uploads, in `ReplayStats`; an independent implementation tracks pages with write guards instead:
     our upgrade path if the hash shows up in a profile). Upload: `texture::Layout`
     from the resource's description, `detile` of every mip and array slice of plane 0 into a
     staging buffer laid out linearly (BC formats by blocks), `vkCmdCopyBufferToImage` per
     subresource, then a global barrier; the image stays in `GENERAL`. A format or layout
     `texture/` does not handle (planar, depth planes, MSAA) is refused with a log and the
     view stays empty.
   * **Unordered access to depth** (`twin.rs`): a depth resource the title also asks
     unordered access for has no storage view of its own in Vulkan. Once a submission can read
     one of its views it gets a colour twin of its depth plane (`R32_SFLOAT` or `R16_UNORM`),
     which the storage descriptors name; the planes are copied through a buffer, into the twin
     before a draw or dispatch that reaches such a view, back before the depth image is used or
     sampled. The stencil plane has no twin.
   * **Texture views into `textures[]`** (set 0 binding 0, `bindless.rs`): at the same point
     as buffer records, an SRV (`View::Shader`) of a texture gets a `VkImageView` written at its
     registry index: view type from the description's dimension (2D, 2D array, cube, cube
     array, 3D; none = the resource's own), format from the description (`format::lookup`),
     mip and layer ranges, `Shader4ComponentMapping` → `VkComponentMapping` (forced 0 / 1
     included). The view record stays kind 0 (shaders do not read records for images). Views
     cached by (image, description) and destroyed with the image. A `View::Placed` SRV
     (memory with a resource description, device slot 70) gets an image of its own keyed by
     (address, description words), host-owned; when its range overlaps a GPU-owned image log
     once (not merged). UAV images (binding 1) stay for 10c. **Holes**: every registry index
     a stage could read through binding 0 that holds no texture (never written, a buffer, a
     failed view) gets a 1x1 zero RGBA8 2D view, so no shader reads an unwritten descriptor
     (written for new indices at each update; an index read through a cube or 3D variable
     still mismatches: log the view type mismatches you can detect, nothing more).
   * **Samplers**: static (Code) samplers are immutable samplers of set 1; `translate_pair`
     keeps one deduplicated list for the pair (the PS's indices renumbered after the VS's) and
     the pipeline layout becomes set 0 + set 1 + push constant (set 1 layout cached by its
     sampler list). Heap samplers: `View::Sampler` (the 13-word D3D12 description) and
     `View::ConsoleSampler` (its first words in the same order, console tuning ignored, log
     the words once) become `VkSampler`s written at their registry index in binding 2, cached
     by description. `SamplerDesc` / D3D12 description → `VkSamplerCreateInfo`: filters, mip
     mode, address modes (mirror once needs 1.2 core `samplerMirrorClampToEdge`: check), LOD
     bias / min / max, anisotropy (only when the feature is on), compare op, border colour
     (transparent black, opaque black, opaque white; another colour → the nearest with a
     log). A heap sampler is two `Spec`s: binding 2 holds it without comparison
     (`without_compare`), binding 4 with the compare function of the D3D12 `ComparisonFunc`
     of word 6 (`w[6] - 1`, for `View::ConsoleSampler` the first 13 words read the same way
     **[unverified]**) whatever its filter; an index that is not a sampler holds the default
     sampler and its `LESS_OR_EQUAL` twin. Samplers are cached by spec: one more descriptor
     an index and at most twice the sampler objects. The `images` flag of `Translated` no longer fails a pipeline; a stage that needs
     what 10b does not build (storage images, a texture or sampler type `translate` refuses)
     still fails by name.
   * **Console topologies**: `topology()` (`backend/vk/pipeline.rs:182`) and the stream's
     topology subobject (`d3d12/pipeline.rs:441`): log the raw value of trace pipeline 50545
     (serial 50546) and the topology its list sets, to find where 19 comes from (a console
     topology *type*, or a `D3D_PRIMITIVE_TOPOLOGY` in that field). QUADS (19) draw as triangle
     lists through index expansion: `Draw(n, first)` → a generated index buffer of `n / 4`
     quads `(0 1 2, 0 2 3)` (host-visible, cached by count, `first` as vertex offset);
     `DrawIndexed` of quads → the indices read from title memory (translated), rewritten into a
     per-submission buffer. Rectangles (17), line loop, quad strip: refused by name (not seen).
   * **Loose ends from 10a**: (1) VUID-vkCmdDraw-pStrides-04913: a pipeline with no vertex
     input binding does not declare the dynamic stride state and binds no vertex buffer;
     (2) the GPU memory miss `0x10b00000 (+0xae00000) does not fit an import of
     0x10b00000..0x12600000`: find whether the run grew by a later commit (commits are not
     recorded as changes) or the range is past the allocation; if growth, a translate that
     runs past its import re-reads the committed run and re-imports it when bigger, the old
     import kept alive until the submission is done; (3) the description form of
     `d3d12/pipeline.rs` reads 8 bytes too far (stream output 32 bytes, not 40): fix and test
     against `pipeline_state.rs`' offsets.
   * Tests (lavapipe, `NATIV64_GPU=llvmpipe` too): detile + upload of a tiled RGBA8 texture
     (non-linear swizzle mode) with 2 mips, sampled by a synthetic PS (loaded T# + constant S#
     like ps c1d5a4b8) into a target, read back per pixel; the same with a BC1 texture; a host
     texture re-uploaded after its memory changes and not re-uploaded when it does not
     (counters); a render target drawn in one list and sampled in the next (GPU-owned, not
     overwritten from host); a heap sampler (`View::Sampler`) with clamp vs wrap seen in the
     read-back; a hole read as zero; a quad `Draw` and an indexed quad draw covering the
     target; the pair's static samplers deduplicated and renumbered.
   * Real validation of 10b: the title's frames 4+ (`NATIV64_DUMP_FRAMES`) should show trace
     pipeline 50546's textured quads; compare with the console's first screen.
   **As built (chunk 10b, part 1)** (`backend/vk/{textures,sampler}.rs`, `replay.rs`,
   `bindless.rs`, `pipeline.rs`, `shader/io.rs`; textures and samplers, not the quad draws nor the
   loose ends, which are part 2; the design above stands, with what is said here).
   * Ownership (`TitleImage`): host until a render or depth target, a clear or a copy destination
     (`VkBackend::own`), then GPU for good. Images are `MUTABLE_FORMAT` (and `CUBE_COMPATIBLE`
     when square with a multiple of 6 layers), 3D resources get 3D images (`Img::depth`; 3D
     copies are skipped), 1D and multisampled ones none (logged). BC1 to BC7 map to Vulkan
     (`textureCompressionBC`, enabled when present; copies into or out of buffers of BC images are
     skipped). `mip_levels` 0 means the whole chain (it was read as 1).
   * `sync_textures` runs at the start of every submission with a draw (not at the first sampled
     use: which texture a draw reads is not known, so every texture that has a view is looked at):
     registry entries since the last time are classified, each texture gets its image and, if
     the host owns it, one hash per submission (`ReplayStats::hashed`, 4-lane multiplicative, over
     `Layout::size` bytes, only when the memory is committed in the memory table) and an upload
     when it changed (`uploads`; per-image counter too): `detile` of every mip and slice of the
     one colour plane into one staging buffer, one copy per subresource, one global barrier.
     Depth and planar formats are not uploaded. A copy from a host image uploads it first
     (not in the design). Descriptors: binding 0 gets the view of each texture SRV (`texture_view`,
     cached on the image: 2D, array, cube, cube array, 3D, the mapping, mip and layer ranges, the
     view's format by `format::lookup`; a depth image is viewed as depth with its own format),
     a 1x1 zero RGBA8 view everywhere else; binding 2 gets a sampler per heap sampler view and a
     default (bilinear, repeat) one everywhere else. All are written again when an image is
     replaced. `View::Placed` SRVs make an image of their own (host-owned, same upload), the
     address read from view words 10 and 11 **[unverified]**; an overlap with a GPU-owned image
     is only logged.
   * Samplers (`sampler.rs`): `Spec` from `SamplerDesc` and from the D3D12 description (the first
     13 words of `View::ConsoleSampler`, logged once), one `VkSampler` per spec. Approximated and
     logged: min / max reduction (average), a border colour not one of three (nearest), the
     hardware's table border colour (transparent); the hardware's half-border and mirror-once
     address modes map to `MIRROR_CLAMP_TO_EDGE` or `CLAMP_TO_BORDER` **[unverified]**
     (mirror-once is clamp-to-edge when the device lacks it); anisotropy only with the feature;
     a comparison sampler only from a D3D12 description.
   * Static samplers: `translate_pair` returns one list for both stages (the PS's renumbered by
     rewriting the `Binding` decorations of set 1); `Bindless::layouts` makes, per list, a set
     layout of immutable samplers, one set from a pool and a pipeline layout (set 0, set 1, push
     constant; at most 16 samplers), cached by list. `Built` carries them and a draw binds set 1.
     The `images` refusal is gone from `pipeline.rs`.
   * Not in the design: a draw whose root signature has a descriptor table or heap argument
     the list never set now fails (`memory` skip) instead of leaving a null table, which the
     shader would read at address 0 (`rootblock::fill`).
   * Unverified: the console sampler's word order beyond the first 13; the sRGB and typeless
     view reinterpretations on real hardware; view type mismatches (a cube read through the 2D
     variable) cannot be detected, so none is logged; the cost of hashing every texture with a
     view in every submission has not been measured on the title.
   * Tests (lavapipe too): detile of a tiled 2-mip texture checked texel by texel through
     copies, upload counters (unchanged: none, changed: one); the view's mapping, mip range and a
     sampler view read as a texture (hole = zero); a render target drawn in one list, sampled in
     the next, not overwritten from host; heap sampler wrap vs clamp; a BC1 texture; a placed
     view; the pair's samplers deduplicated and renumbered (shader level); layouts of static
     samplers cached by list; BC formats; sampler specs. Run: all pass (a real GPU and
     `NATIV64_GPU=llvmpipe`). The real validation of 10b is not done.
   **As built (chunk 10b, part 2)** (`backend/vk/{draw,pipeline,gpumem}.rs`,
   `d3d12/{pipeline,pipeline_state}.rs`; the design above stands, with what is said here).
   * Console topologies: a pipeline topology type of 17 to 20 builds as a triangle list
     (`pipeline.rs::topology`), `Built` keeps the raw type. `d3d12/pipeline.rs` logs the first 8
     pipelines created with a type of 17 or more (stream or description, serial); a draw logs once
     the pipeline's raw type and the list topology when either is 17 or more. List topology 19
     draws as a triangle list through an index buffer: `Draw(n)` uses a buffer of `n / 4` quads
     `(0 1 2, 0 2 3)` as u32 (cached by quad count, `first` as vertex offset); `DrawIndexed` reads
     its indices from title memory on the CPU (u16 or u32, bounds-checked against the view) into a
     per-submission buffer. A leftover of fewer than 4 vertices is dropped; a draw with no whole
     quad does nothing. 17, 18 and 20 are skipped by name (`state` skip). Strip cut does not
     apply to quads. Index and vertex buffer usages were missing from the imported and host
     buffers and are added. Where 19 comes from stays **[unverified]**: read the log of the next
     run.
   * VUID-vkCmdDraw-pStrides-04913: the dynamic stride state is declared only when the vertex
     input has a binding (no binding: no vertex buffer bound either, as before).
   * GPU memory miss: a translate running past an import re-reads the committed run; if it grew
     (commits are not recorded as changes) the run is imported again whole, the old import goes
     to `retired` and is dropped at the next `sync`. The 10a miss (`0x10b00000 (+0xae00000)` in a
     run ending at `0x12600000`) asks for more than 174 MB where 27 MB were committed: if the
     next run still logs it, the range is past the allocation, not growth.
   * Description form: the graphics description is 0x290 bytes and its input layout, topology,
     formats, depth format and samples are read at 552, 572, 580, 612 and 616 (they were 8 bytes
     higher); the test uses the header's offsets as literals.
   * Tests (lavapipe too): a quad `Draw` (leftover vertex, cache reused), an indexed quad draw
     with u16 and u32 indices read from `first_index`, the three console topologies refused by
     name, a run that grew and its retired import, the description offsets. The 04913 fix has no
     test (no validation layer in the tests).

   **Chunk 10b, part 3: rectangle lists** (Opus, 2026-11-26, from the first 10b run)
   **[seen]**: the topology the title draws with is not quads: pipeline serials 50546 / 50547
   (trace 50545 / 50546) have stream topology *type* 19 and list topology **17, rectangles**
   (every frame from 3 on, both skipped as `state`). A rectangle is three corners in any order;
   the hardware adds the fourth opposite the right angle, from the **vertex shader's outputs**.
   Trace 50546's vs reads its vertices from an SRV and 50545's through a fetch shader, so an
   expansion of the vertex inputs on the CPU (an independent implementation's fallback) does not apply: the fourth
   corner is made on the GPU by a generated geometry shader, as an independent implementation does when it can
   (facts, unverified).
   * Device: `geometryShader` becomes required when present and optional otherwise; without it
     rectangle draws are skipped by name (`pipeline`).
   * Pipeline: a pipeline whose type is 19 (or a list topology of 17 at its first draw: build
     both variants lazily, cached by (serial, rectangles)) gets a third stage, `rect_gs`, emitted
     by the shader crate from the VS's output interface (every `Location` output plus
     `Position`, same types, same decorations, flat ones kept flat): input `triangles`.
     Corner c = the right angle, opposite the longest side
     in post-divide x, y (ties or NaN → corner 1); `va` = the corner before c, `vb` the one
     after; emit `(v0, v1, v2)` then `(va, vb, v3)` as two separate triangles (output
     `triangle_strip`, two `EndPrimitive`, `max_vertices 6`) so both turn the same way, with v3 = va + vb
     - vc for every float output and `Position`, and va's value for integer / flat outputs.
     `PrimitiveId` and clip distances: pass as for any output (clip distances interpolated like
     floats).
   * Draws: list topology 17 binds as `TRIANGLE_LIST` (3 vertices per rectangle) and needs the
     rectangle pipeline variant; a rectangle draw on a pipeline without it is a `pipeline`
     skip. The quad path of part 2 stays for 19; 18 and 20 stay refused.
   * Tests: `right_angle` on the corners in all six orders and a degenerate case (CPU twin of
     the GS rule); a lavapipe draw of one rectangle (three corners, the right angle in the
     middle of the list) with a colour output, read back: the full axis-aligned rectangle is
     covered, nothing outside; the same with a flat integer output; the generated GS passes
     `spirv-val`.
   * Real validation: frames 4+ show trace 50545's and 50546's rectangles over pipeline 56's
     result.
   **As built (chunk 10b, part 3)** (`shader/spirv/rect.rs`, `shader/io.rs::rect_interface`,
   `backend/vk/{pipeline,draw,device}.rs`; the design above stands, with what is said here).
   * Device: `geometryShader` is enabled when the device has it (`Caps::geometry`), never
     required; without it a rectangle draw is a `pipeline` skip with the reason logged.
   * `rect::rectangle_gs(&RectInterface)` writes the geometry shader directly with the module
     builder (not through the DXBC-style `Shader` of the independent facts). The interface is the VS's
     `Position`, `ClipDistance` (when the VS exports clip distances) and every linked `Location`
     (always `vec4` of `f32`: the VS outputs are never integer; a location is flat when the
     pixel shader reads it flat, decorated `Flat` on the GS output only). The right angle is
     chosen on x/w, y/w; `right_angle` is its CPU twin. Output is `max_vertices 6`. `PrimitiveId`
     is not passed (no vertex shader writes it).
   * `Pipelines::get(.., rect)` keys by `(serial, rect)`; the variant is built at the first
     rectangle draw (list topology 17), only on a triangle-class pipeline, with the GS stage
     between the vertex and the pixel stage. Draws bind it as `TRIANGLE_LIST`.
   * Tests (lavapipe too): `right_angle` in the six orders and its degenerate cases; the GS
     passes `spirv-val` (with and without clip distances and flat outputs); a rectangle draw
     (right angle in the middle of the list) read back per pixel, the interpolated position
     colour and the flat output included, and the same for the six orders of the corners. The
     refusal test no longer lists 17. Unverified: the flat value of the second triangle is
     `va`'s, the first's is `v0`'s (provoking vertices); blends and culling over the rectangle
     as the hardware does them; the real validation (frames 4+ of the title) is not done.
   **As built (chunk 10b, part 4)** (`backend/vk/watch.rs`, `textures.rs::upload`). A texture
   whose pages were not written since its last look is no longer hashed (`ReplayStats::watch_skips`
   counts them; `hashed` still counts the bytes that are).
   * Mechanism: one process-wide `userfaultfd` (`UFFD_USER_MODE_ONLY`, so unprivileged) with
     `WP_ASYNC | WP_UNPOPULATED`, `UFFDIO_REGISTER_MODE_WP` on the whole committed run holding the
     texture, and `PAGEMAP_SCAN` on `/proc/self/pagemap` (`PM_SCAN_WP_MATCHING |
     PM_SCAN_CHECK_WPASYNC`, `PAGE_IS_WRITTEN`) that reports and re-protects the written pages.
     Nothing faults into the process; writes by the kernel (`read(2)`) are tracked (tested).
   * A scan clears the state of its pages, and textures share pages: the written regions are
     kept in a log with the epoch of the scan, each `TitleImage` holds a `Cursor`, and a look
     answers for the writes since the cursor's own previous look. A trimmed log, or a run
     registered again, makes older cursors answer written.
   * Fallback: any refusal (no `userfaultfd`, no `PAGEMAP_SCAN`, memory unmapped and mapped
     again at the same address: the scan fails, the run is registered again) answers None,
     taken as written, so the texture is hashed as before. The first look of a texture, and a
     texture never uploaded, are hashed. Logged once when the watch is unavailable.
   * Cost of a look: `table::committed_run` walks the page array of the whole allocation (a
     linear scan of up to millions of pages, twice per texture), which at 700 textures per
     submission cost ~40 s per 60 frames from frame 180 on. A look now checks only the pages of
     the texture (`table::is_committed`) and `watch::is_watched` (a map lookup); the committed
     run is computed only to register a run that is not watched yet. The 120 s run then
     passes frame 2300 (about 1 s per 60 frames once the scenes are loaded).
   * `NATIV64_PROFILE=1` prints, every 60 presented frames, the seconds spent per phase of
     the replay (sync, watch, hash, upload, record, dump, image, descr, host/placed uploads) and
     counters (textures looked at and skipped, scan calls and failures, log size, MB hashed,
     uploads, descriptors written) to stderr (`backend/vk/profile.rs`).
   * Tests (no GPU): first look written, second not, one byte dirties only its page, a pipe
     `read` into a watched page is reported, two lookers of one page, unmap and map again.
   * Unverified: the title's real memory (the run size, the cost of the registrations on the
     VMAs of the table); pages Vulkan imports as host pointers (`gpumem`) while watched; the
     interaction with `mprotect` / `VirtualProtect` by the title on a registered run;
     a `fork`ed child (the registration is not inherited as a watch).
11. **Widening, driven by the corpus report**: f16 and `v_pk_*`, remaining VOP3, MIMG
    gather/compare/derivatives, FLAT/SCRATCH stores and atomics, ray queries, merged stages if a
    title uses them (none in this corpus: its stages are VS, PS, CS, mesh only).

   **As built (chunk 10b, part 5)** (`backend/vk/{format,pipeline,draw,replay}.rs`; first setup screens).
   * `A8_UNORM` (DXGI 65, the small-text glyph atlas) is an `R8_UNORM` image whose views read it
     as alpha: the view's own mapping is composed with `(0, 0, 0, r)` (`a8_swizzle`).
   * A pipeline is keyed by its target formats too: when the bound target is the sRGB (or UNORM)
     twin of the format the pipeline was made for, a variant for the bound format is built
     instead of skipping the draw.
   * `CopyMemory` and `FillMemory` are replayed as CPU copies at record time on committed title
     memory (`table::is_committed`), like `CopyBufferRegion`; the title builds glyph data with them.
   * Still without a Vulkan format: DXGI 3, 13, 17, 30, 36, 42, 50, 51, 57, 62, 67, 86, 115, 118
     and a view in format 21 (depth of D32S8). No test yet for the sRGB pipeline variant.

   **Chunk 10c design: compute** (Opus, 2026-11-27, from the first-screen trace and cs
   1e32f251 of pipeline 51456) **[seen]**: from frame 565 the title dispatches cs 1e32f251
   once per frame. It is a 3D colour-grading table: RSRC2 `0x138c` (6 user SGPRs, group id
   x/y/z in s6/s7/s8, no group info, no scratch, 3 thread-id VGPRs), group 8x8x1, LDS 0, one
   table at user dword 5 read as `s[2:3] = (s5, 0)`; used rows: SRV at table dword 0
   (`image_load` 2D, `a16`, two texels), UAV at table dword 8 (`image_store` 3D, NSA address
   `[v0, v1, v6]`, dmask 0xf, at the end), CBVs at table dwords 16 and 24 (`s_buffer_load*`).
   Its first refusal is `s_load_dwordx4 (chunk 9)` only because a compute blob has no
   `StageIo` and falls to the probe entry. Corpus: 2718 cs build IR, 693 structure, all 693
   stop on resources (s_load x4 548, x8 126, other SMEM 9, DS 5). Mesh moves to **10d** (the
   first screen has none).
   * **Part 1, translator** (`io.rs`, `spirv/emit/{stage,resource}.rs`):
     `StageIo::Compute(CsIo)` with `user = 0..user_sgprs()` (from s0: not `ir::user_range`,
     whose floor of s8 is the VS/PS rule), `tables`, `group`, the SGPR of each enabled group
     id and the thread-id VGPR count. Entry `GLCompute`, `LocalSize` = group; user SGPR i =
     `user_data[i]` as for VS/PS; group id x/y/z = `WorkgroupId`; v0..v2 =
     `LocalInvocationId`; the console lane = `LocalInvocationIndex % 64` (wave64; read the 7a
     lane model in "Structuring" before wiring it). Refused by name: group info SGPR (bit
     10), scratch (bit 0), wave32. Resources use the 9a tracing unchanged; the **kind** of a
     `Loaded` image descriptor is the used row whose table dword × 4 equals the load offset
     (srv / uav), none = refusal. `image_load` / `image_load_mip`: SRV → `OpImageFetch` on
     `textures[]` of that dim (Lod 0 or the mip operand), UAV → `OpImageRead` on `images[]`;
     `image_store` / `image_store_mip` on a UAV → `OpImageWrite` on `images[]`, dmask 0xf only
     (other masks refused by name). `images[]` (set 0 binding 1) variables per dim, sampled
     type f32, format `Unknown`, capabilities `StorageImageReadWithoutFormat` /
     `WriteWithoutFormat`. `a16` on load/store: each address dword holds two u16 coordinates
     (low half first), zero-extended; `unorm`, `glc`, `slc`, `dlc` ignored on load/store; a
     `d16` store, `tfe`, `lwe` refused. `d16` loads pack the channels as half pairs
     (`PackHalf2x16`); the high half of an odd last dword is 0 (LLVM treats it as undefined).
     UINT/SINT d16 would need u16 packing, not `PackHalf2x16`: refuse when integer images
     arrive. A load through a descriptor with no constant origin (runtime-indexed, or a phi of
     two slots) is an SRV fetch in a vertex or pixel program, which has no used-resource rows
     **[unverified]**; it is refused when the program also writes images. `image_atomic_*`
     (swap, cmpswap, add, sub, umin, umax, and, or, xor; 1D, 2D, 3D, 2D array, `a16`) →
     `OpImageTexelPointer` + the atomic (scope Device, relaxed) on `atomic_images[]`, a second
     view of binding 1 per dim with sampled type u32 and format `R32ui` (Vulkan requires a
     32-bit integer format for image atomics); cmpswap data = {new, compared}; glc returns the
     old value. The slot is a UAV: a used row of another kind is refused, no row (vertex and
     pixel programs, run-time slots) is taken as one, since only a UAV takes an atomic. 64-bit
     atomics (dmask twice the data dwords; D3D12 has no R64 format, they run on `R32G32_UINT`
     or `R32G32_SINT` resources) → the same ops on `atomic64_images[]`, set 0 **binding 3**: an
     `R64_UINT` view (usage narrowed to `STORAGE`) of the same image, sampled type u64, format
     `R64ui` (`Int64`, `Int64Atomics`, `Int64ImageEXT`, `SPV_EXT_shader_image_int64`); data
     = `OpBitcast` of uvec2(low, high), cmpswap {new, compared} as dword pairs, glc returns
     the old value as two dwords. The low dword is the first data VGPR. It needs
     `VK_EXT_shader_image_atomic_int64` (`Caps::image_int64`, set into the translator by
     `spirv::set_image_int64`, default on for the tools); without it the form stays refused
     (`a 64-bit image_atomic_*`). Binding 3 holds, per registry index, the `R64_UINT` view of an
     unordered view whose Vulkan format is `R32G32_UINT` or `R32G32_SINT` (made at the first
     descriptor write, cached on the image) and a 1x1 `R64_UINT` storage hole everywhere else.
     Binding 3 and the sampler bindings double the descriptor counts of one set: the per-stage
     and per-set storage and sampler limits are halved (`n` = 524272 on the RTX 2070).
     Refused: signed min/max (an `R32i` view), inc/dec (wrapping, no
     SPIR-V op), float, d16/tfe/lwe. **[unverified]**: an `R32_SINT` view under `R32ui` ops
     (add/sub/bitwise), an atomic on the hole of an unbound slot (RGBA8). The device enables
     `fragmentStoresAndAtomics` when offered. `image_gather4_lz`:
     `OpImageGather` on 2D, 2D array and cube, one dmask bit (the component).
     `image_gather4_lz_o`: 2D and 2D array, a signed six-bit offset per byte of the
     first address dword, then coordinates (`a16`/`d16` supported). Constant VGPR copies
     proven written for the sampling lanes become `ConstOffset`, restricted to Vulkan's
     portable [-8, 7] range. Dynamic offsets, larger offsets and cubes remain refused.
     `image_gather4_l` and `_l_o` (any offset, added to the texels): 2D and 2D array; no Vulkan gather takes a level without an AMD
     extension, so the four texels are fetched at the nearest existing level, in gather order,
     normalized coordinates clamped to the edge; a constant S# that does not clamp to the edge
     or reads unnormalized coordinates is refused. **[unverified]**: a table S# is assumed to
     clamp (its address modes are not applied), and the sampler's level clamps are not.
     `image_get_lod`
     (pixel programs: implicit derivatives): `OpImageQueryLod` on the sampled image, channels
     {clamped level, unclamped level, 0, 0} as D3D's `CalculateLevelOfDetail` and
     `...Unclamped`; an array's layer and the cube face are not part of the coordinate (a cube
     takes its direction). **[unverified]**: Vulkan's level is relative to the view's base
     level, the console's may not be. `image_sample_d`:
     explicit gradients on 1D, 2D, 2D array, 3D and cube (a cube's gradients are face-space `ds`, `dt`; they become direction deltas `2 * (ds, dt)` along the face's `sc` / `tc` with the major axis fixed, which Vulkan projects back to the same face derivatives; **[unverified]** on a device; with a texel offset: refused). NSA addresses as given. DS (`ds_read*`, `ds_write*`, `ds_write2*`,
     `ds_read2*` b32/b64) → a `Workgroup` u32 array of the record's LDS size (address in bytes
     + offset, / 4; out of range: write dropped, read 0); `s_barrier` →
     `OpControlBarrier(Workgroup, Workgroup, AcquireRelease | WorkgroupMemory)`, refused by
     name under a per-lane branch. Tests: `spirv-val` and real dispatches on lavapipe (the
     `spirv/gpu.rs` harness): ids written to a root buffer, a 3D `image_store` read back, an
     `a16` `image_load` of a 2D SRV, LDS through a barrier; cs 1e32f251 translates and
     validates; corpus report before and after.
   * **Part 2, backend** (`backend/vk/{pipeline,rootblock,replay,textures,residency}.rs`):
     compute pipelines from the pipeline's CS (layout = set 0 + set 1 of its static samplers +
     push constant; cached like graphics); the compute root arguments (`compute: true`) kept
     apart and turned into the dispatch's root block from the CS's layout table; `Dispatch`
     binds, pushes, `vkCmdDispatch`, then the global barrier (simple and correct; finer later
     if a profile asks); skips counted by reason. **UAV views** (`View::Unordered` of a texture
     resource) → `VkImageView` in binding 1 at the registry index: type from the UAV
     description (2D, 2D array, 3D with its W range), one mip, format from the view if it has
     `STORAGE_IMAGE` (an sRGB view takes its UNORM twin, images are `MUTABLE_FORMAT`), else
     refused with a log; integer-class formats refused too (the shader's variables are f32;
     upgrade: pick the class per pipeline from the bound views). Images whose resource flags
     allow unordered access (D3D12 flag 0x4) get `STORAGE` usage when the format supports it.
     Binding 1 holes: a 1x1 RGBA8 2D storage view. Residency scans dispatches as draws, both
     bindings. A resource with a UAV view in the ranges a dispatch's CS reads becomes
     GPU-owned (never re-uploaded). Buffers written by a CS need nothing: title memory through
     imported host pointers. `Gpu::open` refuses a device without the two formatless storage
     features (all three drivers here have them). Real validation: the windowed scripted run,
     frames 565-700 dumped with targets: the 3D table written (not zero), then the intro
     against what the user saw.
   **As built (chunk 10c, part 1)** **[seen]** for the translation, **[unverified]** where said:
   `io::stage_io` / `translate_stage(&cs, &[], None)` give a `GLCompute` entry (`StageIo::Compute(CsIo)`:
   user SGPRs `0..user_sgprs()`, tables, group, group-id SGPRs, thread-id VGPR count, the used rows,
   LDS size); `LocalSize` = group, the push constant is the root block as for VS/PS, group ids =
   `WorkgroupId`, v0..v2 = `LocalInvocationId`. `io::refuse_entry` refuses by name the group info
   SGPR, scratch and wave32 (126 programs of the corpus are wave32). `image_load[_mip]` /
   `image_store[_mip]` (dims 1D, 2D, 3D, 2D array; `a16` packs two u16 per dword; NSA as given)
   find the slot kind through `Analysis::origin` (the constant byte offset a loaded descriptor
   came from, through copies and agreeing phis) and the used row at that offset: SRV =
   `OpImageFetch` on `textures[]`, UAV = `OpImageRead` / `OpImageWrite` on `images[]`
   (`images[]` is set 0 binding 1, sampled type f32, format `Unknown`, with the two formatless
   capabilities). `Translated::storage_images` says binding 1 is used (`images` is then set too).
   DS: `ds_read` / `ds_write` b32..b128 and the `2` / `2st64` pairs on a `Workgroup` u32 array of
   the record's LDS size (out of range: read 0, write dropped); `s_barrier` = `OpControlBarrier`
   (Workgroup, AcquireRelease | WorkgroupMemory). Refused by name (chunk 9 entries of the report):
   store with a dmask other than 0xf, `_mip` on a UAV, `image_store_mip` on a slot no used row names, cube / MSAA / 1D-array dims, d16 store /
   tfe / lwe, `image_sample_d` with an offset on cube, a slot no used row names or loaded at a non-constant offset, a store to an SRV,
   `s_barrier` outside compute or under a per-lane `If` not proved workgroup-uniform (`workgroup_flow`), LDS access with no LDS, GDS, and
   **`image_sample` with implicit derivatives** outside the proven compute cases described
   below (the original compute emitter refused all such samples). Not wired: the console lane index (`LocalInvocationIndex % 64`)
   for `v_mbcnt` and the other wave ops stay refused as chunk 7. Tests: spirv-val'd synthetic
   blobs, and (with `NATIV64_SPIRV_RUN=1`, lavapipe) real dispatches through `Gpu::run_stage`
   (ids, an LDS mirror through a barrier, a 2D `a16` fetch stored to a 3D image). cs 1e32f251
   translates and `spirv-val`s (114k words). Corpus (2718 cs with IR, 693 structured):
   translated 5 -> 228, all 228 validated (first run: 235 translated, 7 invalid, the implicit
   derivatives above). Left: wave32 126, loaded-descriptor words as numbers 49, typed buffers
   (`buffer_*_format*`, `tbuffer_*`) ~150, own address 38, `image_gather4` 30, DS atomics ~35.
   Lanes of one wave exchanging through LDS without `s_barrier`: a group of one console wave needs
   none, its lanes run each instruction together. When a wave64 compute group runs as two
   subgroups of 32 (`Structured::split_wave`), `structure::lds_meetings` puts a workgroup barrier
   before each LDS access that conflicts with one since the last barrier (write then read, read
   then write, write then write), in the blocks `workgroup_flow` proves every invocation reaches;
   an access in another block stays unordered.
   **[unverified]**: a barrier after a lane-driven
   loop break, f32 sampled/storage image types against integer-format views (backend picks).

   * **As built (chunk 10c, part 2)**: `backend/vk/compute.rs` (new), `pipeline.rs`,
     `rootblock.rs`, `replay.rs`, `textures.rs`, `residency.rs`, `bindless.rs`, `device.rs`.
     * `Gpu::open` refuses a device without `shaderStorageImageReadWithoutFormat` or
       `shaderStorageImageWriteWithoutFormat` (the refusal names the missing one); both are
       enabled. The push constant range is VS | PS | CS.
     * Compute pipelines: `build` falls to `build_compute` for a pipeline with no graphics
       state: its CS through `io::translate_stage(&cs, &[], None)` (the translator's error is the
       `Failed` reason, so until part 1 covers a program its dispatches are skipped as `pipeline`),
       the layout of its static samplers, `vkCreateComputePipelines`; cached by serial like the
       graphics ones. `HeapReads` now includes the UAV rows (kind 3) of the CS.
     * Root arguments: `RootArgs::compute()` folds the `compute: true` commands (a new compute
       root signature drops only them); `ListState.croot` beside `root`. `Dispatch` fills the
       block from the CS's layout rows exactly as a draw does (an unset table or a root address
       that is not GPU memory skips it), writes it in the arena (sized for draws plus
       dispatches), binds set 0 / set 1, pushes the address, `vkCmdDispatch`, then the global
       barrier. A group count of 0 does nothing; above 65535 (the Vulkan minimum limit) skips.
     * Skips are counted in `ReplayStats::dispatch_skips` (`DispatchSkips`: `pipeline` = none
       bound, graphics pipeline, translator or Vulkan refusal; `memory` = root block address;
       `state` = no bindless set, no arena room, too many groups), `dispatched` counts the
       recorded ones, `dispatches` still counts every `Dispatch*` seen. Mesh dispatches stay
       counted only. Each skip is logged once as `dispatch skipped: ...`.
     * UAV views: `View::Unordered` of a 2D or 3D texture is an `Entry::Storage`. Its view goes
       to binding 1 at the registry index (`storage_view`: type from the description, 2D, 2D array
       or 3D, one mip; the format of the view, an sRGB one taking its UNORM twin; refused with a
       log when the format has no storage support or has no Vulkan mapping, which covers the
       integer classes since `format::lookup` only maps float, unorm and snorm); binding 0 holds
       the sampled hole there. Every other index holds a 1x1 RGBA8 storage hole of its own
       (separate from binding 0's, shaders may write to it). Views are cached on the image with
       the top bit of the first key word set and die with it. Images of a resource with the
       unordered flag (0x4) get `STORAGE` usage when the format (or the UNORM twin of an sRGB one,
       with `EXTENDED_USAGE`) supports it (`TitleImage::storage`).
     * Residency: `residency::scan` reads a `Dispatch` like a draw from the compute signature's
       tables, so the UAV entries of its ranges are wanted; `sync_textures` makes their images
       (uploading the host content first) and then marks them GPU-owned, so they are never
       uploaded again nor evicted. A submission with only dispatches syncs textures too.
     * Whole-heap shaders (a resource heap row): which slots they read is not known, and the
       heaps hold far more textures than fit (about 12 GiB in the heaviest scene seen
       **[seen]**), so the scan marks nothing as wanted. They report what they sample: before each
       image access by registry index (sample, size, fetch, storage read, write, atomic) the
       emitted code appends the index to a feedback list (`Tr::mark_sampled`, the buffer's
       address in bytes 24..32 of view record 0, layout in `backend/vk/feedback.rs`), once per
       index per execute, and the host makes those textures wanted from the next execute on
       (`docs/gpu.md`). A texture not resident when first sampled reads the grey hole once.
       A replay still makes what they may read with `VkBackend::fill_extras`.
     * Deviations: a 3D UAV view is the whole mip (its range of W slices is logged, not applied);
       integer UAV formats are refused (no f32 variable would match); a UAV on a 1D texture, a
       placed UAV or a depth image is a hole. Counter resources are ignored.
     * Tests (lavapipe, `NATIV64_GPU=llvmpipe`, `compute::tests`): a fixture module compiled
       with glslc (injected through `pipeline::COMPUTE_MODULES`, test only, since the translator
       does not cover compute yet) writes a root buffer and an 8x2 storage image through the
       push-constant root block; the image is read back (255, 128, 0, 255), is `STORAGE` and
       GPU-owned; an image without the flag reads the hole while the buffer is still written;
       the skip reasons are counted; compute and graphics root arguments are separate.
     * Not verified: the real cs 1e32f251 (needs part 1), real hardware (only llvmpipe), the
       windowed scripted run of frames 565-700.

### Additional integer atomics

`buffer_atomic_or` uses `OpAtomicOr` (and `buffer_atomic_add/sub/smin/umin/smax/umax/and/xor`
their native `OpAtomic*`) on the same physical-storage-buffer address as
raw buffer loads and stores (scalar offset, immediate, optional vector offset and
index times stride). The whole dword must be in bounds and EXEC must enable the
lane. `glc` returns the old dword; without it only memory changes. Scope is Device,
with relaxed memory semantics, as for image atomics. Synthetic fixtures cover the
address forms and returned data; their modules run through `spirv-val`.


The integer `ds_*_u64/i64` atomics and their bitwise `b64` forms use native
`Int64Atomics` on Workgroup memory: add/sub, signed and unsigned min/max, and/or/xor,
exchange and compare/store, with both returning and non-returning forms. Reverse
subtract, bounded increment/decrement and masked OR use a 64-bit compare/exchange
retry loop. DS compare/store takes comparison then replacement, the reverse of
buffer/image compare/exchange. These semantics follow AMD's RDNA2 ISA, section
12.13. GDS, source2 and conditional-exchange forms remain refused; so do addresses
whose eight-byte alignment cannot be proved from their definitions and offset.
`shaderSharedInt64Atomics` is queried, enabled only when supported, and passed to
the translator; a missing feature refuses the instruction.

Programs using these atomics back their LDS with one u64 array. Ordinary dword
reads use atomic loads and dword writes use masked compare/exchange, preserving
concurrent changes to the other half of the same qword. There is no separate
atomic scratch copy. Static allocation inspection in the tests checks 516 bytes
becoming 65 qwords (520 bytes); allocation grows by at most four bytes relative to
the existing dword-rounded LDS. Programs without these atomics keep the u32
storage. Bounds still use the original size; partial final qwords cannot take an
atomic. Out-of-range atomics return zero and do not write; inactive lanes retain
their old destination. Scope is Workgroup, relaxed; `s_barrier` retains its
AcquireRelease ordering. Synthetic modules are validated with `spirv-val`, with
optional device tests for carries, signed ordering, bounded counters, both qword
halves and DS compare/store operand order. Device execution and corpus coverage
must be checked on the GPU machine.


### Implicit derivatives in compute

Console compute derivatives group consecutive wave lanes `4k..4k+3` into the
2x2 arrangement `{0,1;2,3}`. The compute entry already numbers console lanes as
`LocalInvocationIndex % wave_size`; both supported wave sizes are divisible by
four. `DerivativeGroupLinearKHR/NV` therefore selects exactly these neighbours,
independently of Vulkan subgroup packing. `DerivativeGroupQuadsKHR/NV` selects
neighbours by local x/y coordinates and generally differs (for example in an
8x8 group). It must not be substituted merely because x and y are even.

`image_sample` and `image_get_lod` retain their implicit SPIR-V operations when
`VK_KHR_compute_shader_derivatives` or `VK_NV_compute_shader_derivatives` offers
`computeDerivativeGroupLinear`. The backend queries and enables that feature,
preferring KHR; the translator declares the matching SPIR-V extension, capability
and linear execution mode once per entry point. The older ash NV feature struct
is an ABI alias of the KHR struct. The group must contain a multiple of four
invocations. A lane-dependent branch (typically an EXEC test around the
sample) is promoted to `BranchKind::Quad` when its region has no scalar side
effect, no `s_barrier` and no cross-lane operation (`structure::subgroup_branches`,
called for compute programs that contain an implicit-derivative sample): every
invocation of the host subgroup takes it on `any(bit)`, which is exactly the
console's EXEC branch semantics, so every member of a quad reaches the sample
while the result write stays under `active`. Each host subgroup decides alone, so
no exchange between the halves of a wave64 is needed. When a region has such an
instruction, the branch stays a lane branch and the sample is refused. Two
cross-lane uses are accepted: a lane read at a scalar index when the subgroup is
the wave, and a first lane or a count of a mask built by a compare inside the
region, once no branch in it lets an invocation skip a compare its console wave
runs (a lane branch, or a `Quad` one on a subgroup smaller than the wave). An EXEC
test (`s_cbranch_execz/execnz`) is promoted on any host subgroup: the
invocations it leaves out have no console EXEC bit and run nothing in the region.
A VCC or SCC test reads `any(bit)` of the whole console wave, so on a host
subgroup smaller than the wave it is promoted only with one of two proofs
(`s_cbranch_vccz on a host subgroup that is not the console wave` otherwise):

- **The bit is the same in every active lane** (`structure::uniform_test`): each
  dword of the tested mask is, at the branch, built by copies and `and` from the
  branch's EXEC, the constants and `v_cmp` of operands that are the same in every
  lane (`uniform_vals` full), the comparison run under an EXEC the branch's EXEC
  narrows (VOPC writes 0 in the lanes its EXEC leaves out). The mask is then that
  bit in the active lanes and zero elsewhere, so every host subgroup holding an
  active lane takes the console wave's decision; one without an active lane
  follows its own bit, as the lane branch already did (typically `vcc = exec &
  (s7 == 0)` with `s_cbranch_vccnz` over a sample).
- **A lane without the bit runs no vector work in the region**
  (`structure::region_exec_within`): from the end of the branch block, where the
  tested registers hold the mask, a forward must-analysis tracks which registers
  are within the tested dword of the same index (`s_mov`, `s_and` of either
  operand, `s_andn2` of its first, `s_and_saveexec`, `v_cmpx` keep it; any other
  write drops it; paths meet by intersection), and every vector instruction of the
  region must run under an EXEC within it. When the region loops back to the
  branch block (a loop exit), that block is checked too, since later iterations
  run it again. A subgroup with no set bit then skips only work the console runs
  with EXEC off in it, as for an EXEC test. Typical form: a loop with per-lane
  breaks, `s_andn2 remaining, remaining, exec; s_cbranch_scc0 <exit>; s_and exec,
  saved, remaining`. Following registers rather than SSA values keeps loop
  instances apart: a mask recomputed from the saved EXEC at each iteration (lanes
  that left come back) or an EXEC restored from the saved one is not within.

Bounded inexactness: quads
that straddle an EXEC boundary (typically the edge of a bounds test) take the
inactive members' current register values, as the hardware's quad does, while
complete quads are exact; there is no LOD substitution and there are no helper
lanes. `s_wqm` is translated as a lane-wise copy, which is exact only on a mask
that already covers whole quads: compute stages using `s_wqm` require a workgroup
size divisible by four (`io::prepare_stage_wave`), even without a sample. The sample is refused when a program's `s_wqm`
reads anything but the entry EXEC (`structure::wqm_off_entry`; a compute entry
EXEC covers whole quads since the group is a multiple of four), because after an
exact section the console re-enables quad members whose coordinates the host
would leave stale. Measured on base 98e2a94: the corpus had 19 compute programs
with this first refusal (18 wave64, all starting with `s_wqm_b64 exec, exec`;
8x8x1 groups map lane `x+8y`, so a console quad is 4 consecutive x of one row,
which the linear group reproduces). Unsupported devices and partial quads have
separate refusal messages. Implicit mesh derivatives remain refused
because mesh derivative support and the console lane mapping are not established.
Explicit LOD/gradient samples remain independent of this feature.

#### Barriers and first-lane reads under an EXEC branch

The same promotion serves an `s_barrier` that `workgroup_flow` cannot prove in
group-uniform flow (typically `v_cmpx gid < count; s_cbranch_execz <end>`
around a whole compute or mesh program). On the console that branch is an EXEC
branch: a wave enters when one lane is active, and a wave that skips to its end
no longer holds the barrier back. `subgroup_branches` takes, in order:

- `BranchKind::Quad` when the workgroup is one console wave and one host
  subgroup (`group <= min(wave, subgroup)`): `any(bit)` over the subgroup is the
  whole group's decision, so the barrier is in uniform flow (`workgroup_flow`
  counts such a branch as uniform).
- `BranchKind::Enter` for a compute program in a group of several subgroups,
  host subgroup of any size against the wave (entering decides nothing per wave,
  so a wave64 split over two subgroups of 32 enters too), when the branch tests
  EXEC (a wave that skips a VCC or SCC test may have EXEC lanes, which would run
  the region's stores), every EXEC the region writes only narrows the tested one
  (`s_mov`, `s_and`, `s_andn2`, `v_cmpx`, `s_and_saveexec` of it and joins of
  those, scalar loops included, `structure::exec_reset`) and
  is a forward skip to its join
  and nothing from the join to the end writes memory, exports or meets a
  barrier: every invocation enters (the branch is never taken), vector work
  stays under `active`, and an invocation whose whole console wave skipped only
  computes values nobody reads, then meets the barrier like the console's
  finished wave would not hold it.

Either way the region must have no scalar side effect (scalar store or atomic,
`s_sendmsg`, `s_trap`, `s_dcache_wb`); a waterfall `v_readfirstlane` (the
invocation's own value) is accepted. When the host subgroup is the console wave,
first-lane reads are exact too: `v_readfirstlane` of a lane-varying value takes
the first invocation whose console EXEC bit is set (`subgroupBallot` +
`findLSB` over the tracked EXEC predicate, even where the instruction itself
needs no guard), `s_ff1` of a lane mask takes the first set bit of the mask
(VOPC results are written 0 for EXEC-off lanes as on the console), and
`v_readlane` with a uniform lane reads that lane; on any other subgroup these
reads would see only part of the console wave, or another one too, and stay
refused. In an entered region on a subgroup no wider than the wave, two more are
accepted: the election of the first active lane (`v_cmp_eq` of `s_ff1(exec)`
and the console lane index) and, in a block every invocation reaches, a lane
count of masks made by `v_cmp` there (0 in each invocation whose console EXEC
bit is clear). Half a wave per subgroup sends both through workgroup memory
(`structure::wave_exchanges`), which still demands workgroup-uniform flow. In an entered region,
a DPP quad read with `fi:1` (fetch inactive) is exact outside the per-lane
branches the region nests: the console reads the partner's register whatever
its EXEC bit, and on the host all four members run the exchange while their
vector writes stay under `active`, so each register holds the console's value
(`structure::fetches_inactive_quad`). Without `fi` an inactive partner reads as
0 on the console, so the read stays refused. Mask words rebuilt from every
lane (`MaskFirst`, `MaskWord`) stay refused. Otherwise the barrier refusal names
the branch and its blocker: `s_barrier under a per-lane branch (at +0x..) that
could not be made group-wide: <instruction> at +0x.. (<why>)`. Bounded
inexactness: in an invocation of a skipped console wave, a first-lane read with
no EXEC bit set returns the first host invocation's register (its result is
never visible). Since scalar instructions run in every invocation, an `Enter`
region is refused when a scalar memory read takes its address from such a
cross-lane read (first lane, waterfall, first set bit, read lane), directly or
through scalar arithmetic or phis (`structure::cross_lane_address`): the stale
address could read anywhere and lose the device.

Sources: [SPV_KHR_compute_shader_derivatives](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_compute_shader_derivatives.html),
[Vulkan derivative feature aliases](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR.html)
and [GLSL quad layouts and size constraints](https://github.com/KhronosGroup/GLSL/blob/main/extensions/khr/GLSL_KHR_compute_shader_derivatives.txt).
Tests validate KHR and NV modules for several group shapes, including shapes the
x/y quad mode cannot represent, plus precise refusals and explicit-sample regressions.
These are translation and `spirv-val` checks; no GPU execution or corpus result
is inferred from them.

## Refusal selection on base 111380e

All 19,101 `.dxbc` files were processed with `--spirv --stats --subgroup 32`,
in 32 sequential batches of at most 600 under `nice -n 19`. Counts below are
first refusals per program with IR, grouped across stages; structuring and
subgroup refusals are included. Parser/IR failures and exporter-pair statistics
are outside this ranking.

| First refusal category on the base | Programs |
|---|---:|
| Missing/mismatched FP16 export link | 3007 |
| Numeric descriptor words | 789 |
| Subgroup/wave incompatibility | 710 |
| Implicit compute derivatives without proven complete quads | 589 |
| Structuring | 544 |
| Pixel readfirstlane with unproved WQM state (gone since 7f) | 304 |
| PC-relative address outside a proven constant load | 256 |
| SRV/UAV kind unproved | 181 |
| Computed interpolation barycentrics | 163 |
| 32-bit LDS integer atomics (separate series) | 85 |
| image_sample_b | 64 |
| Barrier under a per-lane branch | 44 |
| Packed half add/mul/min/max | 36 |
| v_sub_f16 | 19 |
| buffer_store_format_d16_xyzw | 15 |

The larger proof and interface refusals remain conservative. FP16 exporter
linking is unchanged, and the separate LDS atomic series is not included.
`buffer_store_format_xyzw`, formatted d16 loads and 64-bit unsigned image
atomics were already implemented on this base. The next directly supported
families selected here are biased samples, binary packed-half arithmetic and
the four-component formatted d16 store. On that base, `image_sample_d_cl` remained refused:
the ISA describes an upper LOD clamp, which does not justify replacing it with
the SPIR-V MinLod operand. That series made no such substitution; see the
explicit-gradient clamp support below for the compiler evidence used subsequently.

**Full-corpus result (2026-12-01).** The same ordered 32 batches were run before
and after the series, with every successful standalone and synthetic/real exporter
pair checked by `spirv-val --target-env vulkan1.2`. The separate LDS atomic series
is not included. Standalone totals:

| Stage | Validated before | Validated after | Gain |
|---|---:|---:|---:|
| cs | 1117 | 1146 | +29 |
| mesh | 5877 | 5877 | +0 |
| ps | 4089 | 4143 | +54 |
| vs | 1117 | 1117 | +0 |
| Total | 12200 | 12283 | +83 |

A multiset comparison of (blob hash, stage) preserves every previously validated
program, not just each stage's count. The decoded-record iterator has one record
per stage. IR and structuring counts are unchanged. There are no invalid standalone
or exporter-pair modules. The 19,101 input names and contents have an unchanged
SHA-256 digest; no corpus bytes or per-program diagnostics are committed.
The originally gained loop-index program also validates with the port alone.
Ten pixel programs formerly refused at a biased sample now expose the existing
FP16-link refusal; no FP16 interface was altered.

The five largest remaining first-refusal categories, with the same grouping as
above, are:

- missing/mismatched FP16 export link: 3017.
- numeric descriptor words: 786.
- subgroup/wave incompatibility: 710.
- implicit compute derivatives without proven complete quads: 589.
- structuring: 544.

Top remaining first refusals by stage (up to five, including structuring and subgroup restrictions):

- **cs:** image_sample with implicit compute derivatives: complete lane quads are not proven under
  EXEC or lane branches (chunk 9) (589); structuring refused (320); PC-relative address not proved
  (219); subgroup/wave incompatibility (130); numeric descriptor words (94).
- **mesh:** subgroup/wave incompatibility (580); numeric descriptor words (185); s_barrier under a
  per-lane branch (chunk 9) (35); structuring refused (4).
- **ps:** a half-precision pixel input with a missing or mismatched export link (chunk 8) (3017);
  numeric descriptor words (489); readfirstlane in a pixel program with unproved WQM state (chunk 7)
  (304); structuring refused (220); interpolation with computed barycentrics (chunk 8) (163).
- **vs:** numeric descriptor words (18); PC-relative address not proved (8); v_sub_f16 (chunk 6)
  (6); exp pos1..3 other than clip distances (chunk 8) (1).

Validation: `cargo fmt --all -- --check`, `scripts/fmt.sh --check`,
`cargo clippy --all-targets -- -D warnings`, and `cargo test` pass. The packed-half
and d16-store numerical tests also pass with `NATIV64_SPIRV_RUN=1` on llvmpipe.
Peak child-process RSS during the after corpus run is 924,916 KiB
(`getrusage(RUSAGE_CHILDREN)` after waiting for the sequential translator processes,
including validator descendants). No before-RSS comparison or runtime GPU/driver
memory measurement is claimed.

## Explicit-gradient samples with an LOD clamp

`image_sample_d_cl`, `image_sample_c_d_cl`, `image_sample_d_cl_o` and
`image_sample_c_d_cl_o`, including their decoded `_g16` forms, now use
`OpImageSampleExplicitLod` / `OpImageSampleDrefExplicitLod` with `Grad` and
`MinLod`. The same path handles `_d`, `_c_d`, `_d_o` and `_c_d_o`, with or
without `_g16`, without adding `MinLod` when no clamp is present.

The RDNA2 ISA section 8.2.4 describes `_CL` as an upper clamp. This conflicts
with AMD's compiler mapping: LLPC's
[SPIR-V reader](https://github.com/GPUOpen-Drivers/llpc/blob/dev/llpc/translator/lib/SPIRV/SPIRVReader.cpp)
places `ImageOperandsMinLodMask` in `ImageAddressIdxLodClamp`, and its
[image builder](https://github.com/GPUOpen-Drivers/llpc/blob/dev/lgc/builder/ImageBuilder.cpp)
selects `amdgcn_image_sample_d_cl_*` for coordinates, dx, dy and that clamp.
The translator follows this compiler evidence, not the manual's clamp direction.
No reference implementation was copied and no RDNA2 hardware measurement is claimed.

The address order stays offset (if any), full f32 compare (if any), dx, dy,
coordinates, clamp last. G16 packs each gradient separately into f16 pairs;
A16 independently packs coordinates and the final clamp into f16 pairs.
Odd gradient sizes keep dx's padding separate from dy. NSA addresses retain
their encoded order. Array layers are coordinates, never gradient or offset
components. D16 packs results as on the existing sample path. Comparison
samples select the comparison sampler, including heap binding 4.

The `MinLod` capability is declared once and only when a clamp is emitted.
The runtime enables `shaderResourceMinLod` when available; hosts lacking it
refuse only samples needing that capability. Constant signed six-bit offsets
become `ConstOffset`, using the dimension's scalar/vector shape and the portable
[-8, 7] range. Dynamic sample offsets remain refused: Vulkan 1.2 permits
`Offset` only on gathers (see the
[Vulkan SPIR-V rules](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html)).
Cube gradients, 1D arrays, MSAA, 3D depth comparison, comparison masks other
than 1, tfe/lwe/unorm and coarse-derivative `_cd` forms remain refused.

Synthetic fixtures assembled with LLVM 23.1.5 for gfx1030 test all fine-gradient
variants, 1D/2D/3D/2D-array shapes, A16/G16/D16, noncontiguous NSA operands,
constant and heap samplers, capability selection and refusals. Tests trace each
SPIR-V address component back to its VGPR and half, and validate every accepted
module with `spirv-val --target-env vulkan1.2`. These checks establish translation
and module validity; no GPU execution or corpus gain is claimed. The change
adds no persistent cache or GPU allocation.

## Biased sampling and packed half arithmetic

`image_sample_b` uses `OpImageSampleImplicitLod` with the Bias image operand.
RDNA2 sections 8.2.4-8.2.5 put the full f32 bias before the coordinate body;
`a16` packs only that body. Dimensions, channel mask, d16 results and sampler
selection follow the existing sample path. Pixel derivatives stay implicit;
compute still requires KHR/NV linear derivative groups and proven complete
quads. Vertex implicit samples and unsupported flags remain refused.

`v_pk_add_f16`, `v_pk_mul_f16`, `v_pk_min_f16` and `v_pk_max_f16` implement
RDNA2 sections 6.7 and 12.10 as independent half operations. Each result half
uses its own `op_sel` and negate bits (`neg_lo`, `neg_hi`), with clamp applied
per half. Inputs widen to f32 and results pack with RNE. A half add/product
has sufficient intermediate precision for this path. This was the initial
implementation; the mode-aware, single-rounding extension below also handles
FMA. Float inline selectors carry their half encoding in the low 16 bits
(including 1/(2*pi) = 0x3118), while literals and register words stay raw. The inline-selector layout was checked against
facts reported by an independent implementation [unverified] (packed add selecting halves of
inline constants); no implementation was copied.

Synthetic tests check the separate bias operand, a16/d16 and dimensions;
KHR/NV compute feature and EXEC refusals; packed source halves, both sign
modifiers, RNE ties, subnormals, overflow, signed zeros, NaNs, clamp and inactive
lanes; d16 store formats, selectors, instruction format overrides and complete
bounds. All modules run through `spirv-val`. Numerical packed-ALU and d16-store
tests also ran on llvmpipe with `NATIV64_SPIRV_RUN=1`; these are not measurements
on RDNA2 hardware. The changes add per-translation instructions and temporaries,
with no persistent cache or GPU allocation.

## Half VALU in compute and graphics programs

The ALU whitelist was common to all stages. Commit `647bbed` added only packed
add/multiply/minimum/maximum; packed FMA and scalar half arithmetic still reached
the common chunk-6 refusal. Pixel acceptance of those four operations did not
imply compute support for `v_pk_fma_f16` or `v_mul_f16`.

The shared translation now handles:

- `v_pk_{add,mul,min,max,fma}_f16` and `v_pk_fmac_f16`;
- `v_{add,sub,subrev,mul,fma,fmac,fmamk,fmaak}_f16`;
- `v_{min,max,min3,max3,med3,ldexp}_f16`;
- `v_{rcp,sqrt,rsq,log,exp,sin,cos,floor,ceil,trunc,rndne,fract}_f16` and
  `v_frexp_mant_f16` / `v_frexp_exp_i16_f16`;
- integer-to-half `v_cvt_f16_{u16,i16}` and the existing f32/half conversion pair.

The same table emits CS, mesh, VS and PS, including guarded EXEC writes. Packed
results independently select their three source halves with `op_sel` and
`op_sel_hi`, apply `neg_lo` / `neg_hi`, and clamp each result. Scalar VOP3-only
operations select source halves and the destination with OPSEL; a partial write
merges the other word from the old VGPR. RDNA2 section 6.2.5 makes OPSEL inactive
on VOP1/VOP2 aliases in VOP3: those use their low words, or SDWA's explicit source
and destination selectors. SDWA retains PAD/SEXT/PRESERVE behavior. Float inline
selectors have their exact half encoding in the low word, including source 2;
literals and register dwords retain their raw bits.

`Record::mode` reaches IR and the emitter. FSPX reads FLOAT_MODE (RSRC1 bits
19:12), DX10_CLAMP (bit 21), IEEE (bit 23) and FP16_OVFL (bit 26, MODE bit 23).
FSSM records have no decoded initial
MODE field; their explicit translation contract is the console compiler default
`0x1c0` (RNE, f32 denormals flushed, half/double denormals preserved, DX10 clamp,
IEEE off). This default is not claimed to be a newly discovered FSSM field.
Scalar writes to the half-mode fields, `s_round_mode` and `s_denorm_mode` update
private invocation state along actual control flow, including branches and loops.
The emitted f32 arithmetic is the host's, so f32 mode stays at its default: an
initial MODE with f32 rounding other than to nearest even or f32 denormals kept
(`mode & 0x33 != 0`) is refused at entry, and so is any write of those bits
(`s_round_mode` / `s_denorm_mode` with a nonzero f32 field, `s_setreg` covering
them). FP16_OVFL makes the console clamp overflowing half results to 65504; the
half path rounds them to infinity, so an initial MODE with bit 23 set and any
`s_setreg` whose field covers bit 23 are refused (the written value is not known
at translation time). MODE bits 3:2 select all four half rounding modes; bits 6/7
independently control input/output denormals. Output flushing follows rounding.
Exact cancellation produces negative zero under rounding towards minus infinity.
Clamp observes DX10_CLAMP for NaNs. Output scaling (OMOD `mul:2`, `mul:4`,
`div:2`) on a half result is refused: the ISA ignores it with IEEE mode or output
denormals, but what the console does in its default mode (half denormals kept)
is not established, so the translation does not guess. Exception flags are not
produced.

Arithmetic uses only f32 and u32, with bit-defined half widening and narrowing.
It introduces no `Float16`, `Int16` or 16-bit-storage capability, and runs on
hosts without `shaderFloat16` or storage16 features. Existing interpolated-half
I/O has its existing, separately checked device requirements. No native half
fast path, persistent cache, scratch buffer or GPU allocation is added here.

A finite half product fits exactly in f32 (at most 22 significand bits; nonzero
magnitudes from 2^-48 through less than 2^32). Adding its half addend can still
lose a bit that determines the final half rounding: for example,
`0x3e00 * 0x3c01 + 0x8001` must give `0x3e01`, whereas narrowing an f32 FMA gives
`0x3e02`. The translation orders the sum operands by magnitude, determines the
sign of its residual with noncontracting operations, and makes a round-to-odd
f32 intermediate. The subsequent integer half conversion rounds once in the
requested direction, including subnormals, ties, finite overflow and signed
zeros. Tests also simulate all four host f32 rounding directions; the residual
sign does not depend on host ties-to-even. Elementary transcendental operations
retain the host f32 approximation before half narrowing; exp2 bounds finite
exponents before evaluation so premature f32 overflow/underflow cannot destroy
directed half rounding. Sine/cosine reduce turns around the nearest quarter,
keeping tiny arguments and exact quadrantal values instead of multiplying a
large argument by an approximate f32 2*pi. Arithmetic zero signs and nonfinite
cases are selected by integer bits, including exact cancellation under a host
rounding direction different from the guest's.

`OpQuantizeToF16` alone is **not** an exact half fallback: SPIR-V requires it to
flush half subnormals, and Vulkan leaves its rounding implementation-defined.
Using it for the default preserve-denormals MODE would be incorrect. The
integer conversion implements the quantization explicitly instead of assuming
that opcode or `PackHalf2x16` supplies the requested semantics.

Semantics sources: AMD [RDNA2 ISA](https://docs.amd.com/v/u/en-US/rdna2-shader-instruction-set-architecture),
sections 3.5, 6.2.2, 6.2.5, 6.4, 6.7, 6.8 and the opcode tables;
LLVM [AMDGPU kernel descriptor RSRC1 fields](https://llvm.org/docs/AMDGPUUsage.html#kernel-descriptor);
Khronos [OpQuantizeToF16](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpQuantizeToF16)
and [Vulkan SPIR-V precision rules](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html).
Only selector-layout and default-mode facts were consulted in the local reference
implementation; no implementation was copied.

Known approximations, where the translation is not bit-exact with the console:

- NaN results are canonicalised to `0x7e00`: the payload and sign of a NaN
  operand are lost.
- `v_rcp_f16`, `v_sqrt_f16`, `v_rsq_f16`, `v_log_f16`, `v_exp_f16`, `v_sin_f16`
  and `v_cos_f16` evaluate the Vulkan f32 operation (which has its own error
  bound) before the half rounding; under a directed half rounding mode that error
  can cross a half boundary, e.g. `v_rcp_f16(2.0)` may give `0x37ff` instead of
  `0x3800` when rounding towards zero or minus infinity. The result also depends
  on the driver: on an NVIDIA RTX 2070, `v_sin_f16(2^-24)` gives `0x0003` where
  the evaluator (host `sin`) gives `0x0006`, so the opt-in device run of the trig
  test fails there (it was reported passing on llvmpipe).
- `v_fract_f16(-2^-24)` gives 1.0 (`0x3c00`), like this translation's
  `v_fract_f32` for its smallest negative input: `x - floor(x)` rounds up to one.
  A hardware clamp of the result below 1.0 is not modelled.

Synthetic LLVM gfx1013 fixtures check the packed third source, independent
selectors/signs, inline/literal operands, nonpacked high writes, SDWA, inactive
lanes, mode writes and branch-dependent modes. The FMA oracle is exact: it decodes
the halves from their bits (not with the conversion under test), sums the
product and addend as integers in units of 2^-48 (i128), and rounds that once on
the half lattice. It checks the finite triples among 4096 random FMA candidates
for each simulated host f32 rounding direction and all guest half rounding
modes, plus targeted triples whose exponent gap exceeds f64's 53 bits (a product
of 2^-48 next to 1024 or 65504, where an f64 sum would drop the product). Another
2048 f32 candidates (including boundary vectors) exercise every one of the 16
half-rounding/denormal combinations against a lattice oracle that also decodes
halves from their bits. Real entry-point modules validate in all four stages,
without native half types. The opt-in Vulkan vectors execute on llvmpipe; no
RDNA2 device execution is claimed.

Corpus (`nativ64-shader --spirv --stats --subgroup 32`, all stages): 19066
programs with IR, 18523 structured, 13006 translated and validated by
`spirv-val` (CS 1316, mesh 6412, PS 4155, VS 1123), the same counts before and
after the FP16_OVFL, initial f32 MODE and half OMOD refusals: no corpus program
loses its translation to them.

## Exact MBCNT words and masks

`v_mbcnt_lo_u32_b32(mask, acc)` counts the source word's bits `b` for which
`b < lane`; `v_mbcnt_hi_u32_b32(mask, acc)` counts those for which `32 + b < lane`.
Each adds its own count to `acc`, wrapping at 32 bits. Neither opcode changes the
other half's count: `hi` works alone, after a different mask, or with any numeric
accumulator. In compute and mesh, `lane` is `LocalInvocationIndex % 64` (`% 32`
for wave32). It is independent of host subgroup width and subgroup lane order.

The operand representations determine the lowering:

| Operand shape | Previous behavior | Current behavior on host subgroups of 32 and 64 |
|---|---|---|
| Constant `-1` | Console lane-index arithmetic | Same fast path; other numeric constants use masked popcount |
| Numeric SGPR, VGPR or loaded dword | Cross-lane structuring refusal; the ALU table also refused non-`-1` masks | Lane-local integer arithmetic, even under divergent flow |
| EXEC, VCC/compare mask, bitwise mask or copied mask dword with proved half provenance | Host ballot rank for `lo`, then ignored a following `hi`; mixing with a console lane index was refused | Reconstruct the operand's original console word, then count the opcode's own prefix |
| Abstract mask proved identical in all 32 bit positions | Restricted by the general mask-count path | Expand the boolean to `0` or `0xffffffff` locally, preserving bits of unlaunched lanes |
| Same-half acyclic mask phi | Refused | Reconstruct the proved console word |
| Current EXEC under divergent wave32 flow | Refused by the exact-word path | Exact rank with logical subgroup32 invocation layout and an explicit full-subgroup launch contract |
| Other abstract mask with unproved half provenance or reconstruction flow | Refused | Refused with a provenance or convergence diagnostic |

Both source and accumulator may need reconstruction, independently; a high mask
word can legally feed `lo`, and a low mask word can feed `hi`. Mask words are
collected through the existing bounded workgroup array, inserting each bit at
its console index with `AtomicOr`. This also applies when subgroup and wave
widths match: Vulkan does not promise that console indices equal subgroup lane
indices. The array uses eight bytes per console wave (eight bytes total in
cooperative mode) and is reused after its readers retire. A program that only
uses MBCNT now needs this array for abstract operands; all reconstructed operands
and mask consumers share it. Unlaunched
bits remain zero, except for explicit uniform all-zero/all-one words.

MBCNT itself reads only this invocation's word, accumulator and console index;
it never reads another invocation's registers. `LaneUse::LaneIndex` therefore
accepts numeric words without a cross-lane or convergence restriction.
`LaneUse::MbcntMask` records the half provenance of each abstract operand and
retains the workgroup-convergence requirement for reconstruction. Same-half
phis preserve that proof, including loop phis: every incoming edge and operation
must preserve the same half and the graph must reach a grounded mask definition.
Mixed halves, WQM transforms and ungrounded cycles stay refused. Each half proof
visits shared definitions once, rather than expanding every path through a phi graph.
Divergent wave64 counts retain their exact structuring classification, while the
stage convergence gate refuses an unproved exchange. A high count is never
silently dropped. Modifiers and missing console lane indices also stay refused.

The current-EXEC fallback, `LaneUse::Rank`, uses an exclusive subgroup
ballot count plus the numeric accumulator. Such compute stages assign logical
invocation index `SubgroupId * W + SubgroupLocalInvocationId` (W is the console wave,
32 or 64), deriving all thread x/y/z inputs and console indices from it. This permutes
physical invocations without changing any logical thread's work, and makes console waves
exactly the host subgroups in console order. Scalar mask branches retain wave-wide
votes, so the ballot sees every EXEC bit. Arbitrary predicate masks, saved EXEC
values and mask accumulators cannot use this fallback: their bits may belong to
invocations absent from the branch. Numeric accumulators wrap as usual.
The mask operand is EXEC itself or a plain copy of it taken under the same EXEC value
(`s_mov_b64 s[18:19], exec`, as a waterfall loop does).
A wave32 count is `v_mbcnt_lo`. A wave64 count is the pair: `v_mbcnt_lo` ranks the lane among
the active lanes below it in the low 32 lanes (all of them for a high lane) and
`v_mbcnt_hi` among those in the high 32 (none for a low lane), each by a ballot masked to
its half, so a lone `lo` or `hi` stays exact. A high count of the low dword stays refused.

The launch gate requires a compute local size X divisible by W and a host subgroup
of W. The translated stage carries a `full_subgroups` width (0, 32 or 64) through the
persistent translation cache (format 3). The Vulkan backend enables
`computeFullSubgroups`, requests `REQUIRE_FULL_SUBGROUPS`, and requests size W
where size control is available (a wave64 stage retries on 64 when the host default
is narrower). `shaderMaximalReconvergence` must also be enabled
so every subgroup lane rejoins after predicated vector writes. Missing features
or an unavailable size are explicit pipeline refusals. Vertex/pixel and mesh stages cannot use the fallback.
The layout adds no workgroup array or per-invocation stored copy. This follows the
Vulkan [full-subgroup logical index contract](https://docs.vulkan.org/refpages/latest/refpages/source/SubgroupLocalInvocationId.html);
physical `LocalInvocationIndex` has no specified relation to subgroup lane order.
Vertex/pixel entry points still have no proved console lane index; the
host-composed partial-wave policy does not supply that proof.

The ALU table uses `BitCount(mask & prefix) + acc`. It masks every shift amount
below 32, including expressions whose result a later `Select` discards. Prefixes
of length 0 and 32 are exact. EXEC-disabled destinations retain their old value.

Synthetic LLVM gfx1013 fixtures and unit tests cover zero/full/sparse words,
varying VGPRs, a loaded scalar word, EXEC and compare masks, copied and swapped
halves, mask accumulators, standalone `hi`, changed masks between `lo` and `hi`,
wrapping accumulators, partial waves, inactive destinations and divergent numeric
uses. A separate bit-position oracle checks every lane with simulated host widths
32 and 64; permuted invocations interleave two console waves. Compute entry
points and probe modules are validated with `spirv-val --target-env vulkan1.2`.
An opt-in Vulkan test checks emitted words and masks against the same independent
oracle (`NATIV64_SPIRV_RUN=1`, test filter `mbcnt_emitted`).
The focused remote run passed all 27 MBCNT tests, including emitted SPIR-V
execution on an NVIDIA GeForce RTX 2070. The EXEC-rank execution test explicitly
requires full subgroup32 and checks sparse and empty EXEC, wrapping accumulators,
and logical console indices against an independent count over returned lane IDs.
The 32/64 word coverage also includes translation, validation and CPU simulation.
Loop-mask tests check both half counts, a corrupted phi input and WQM refusal.

The checked-in fixtures remain synthetic. Remote checks of the seven previously
regressed compute programs recover five wave32 translations and both wave64
structuring results. The latter still fail translation at existing limitations;
neither high-word count is approximated or dropped. Corpus translation and
SPIR-V validation are separate from synthetic Vulkan execution: no execution of
private corpus programs is claimed here.

## Open questions

- Unverified ALU semantics (no hardware data, the table follows the ISA text / LLVM): sign of
  the zero of `v_mul_legacy_f32` and `v_mad_legacy_f32` (the product's sign here), `v_med3_f32`
  with a NaN (the minimum of the others), `v_cube*` (LLVM's description), `v_frexp_*` of
  denormals (treated like zero), `v_cvt_pk_u8_f32` (truncates, saturates to 255), `v_perm_b32`
  selectors 8..11 (sign bits 15, 31, 47, 63), `v_bfe_i32` with offset + width past 32 (the
  arithmetic shift fills the field). Half VALU partial writes now preserve the other word
  (see the half VALU section above).
- f32 denormals and rounding: the emitted code uses the host's (SPIR-V has no per-instruction
  mode; `DenormPreserve` / `RoundingModeRTE` need `SPV_KHR_float_controls`, core in 1.4).
  A program that writes the f32 bits of MODE, or whose initial MODE sets them, is refused;
  FSPX initial MODE is decoded, while FSSM uses the explicit default contract documented
  above. `PackHalf2x16` rounds as the host does (llvmpipe: to nearest even);
  `v_mad_f32` / `v_mac_f32` are `OpFMul` + `OpFAdd` without `NoContraction`, so a driver may
  fuse them.
- `s_wqm` is a move in the probe; in a pixel shader it is a quad-wise OR (chunk 8).
- Wave32 bit (record +0x14 bit 5) and the VS system VGPR layout are an independent implementation's readings, not
  confirmed by the corpus (all wave64, VS reads only v0).
- Root-layout and used-resource tables have up to a few hundred entries (the chunk 1 cap of 64
  refused 2486 vertex/pixel blobs; now 512, bounds-checked against the payload).
- VOP3 interpolation (`v_interp_*_e64`) decodes; the f16 forms print `high`, not decoded.
- The VS fetch routine: its address arrives in `s[4:5]`, its code is not in the blob. That it
  only loads attributes into the stage data's VGPRs (and keeps every other register) is
  an independent implementation's reading; chunk 4 checks that the stage data of each of the 332 lists attributes.
- Compute programs reading `s0..s3` (about 50 `s_mov` / `s_and`): user data, or system SGPRs
  before it when `RSRC2` says few user SGPRs? Chunk 4 answers it by decoding `RSRC2`.
- Kind 0x12 XDAT entry, `PRIV` part (12 bytes), program-record bytes not listed: meaning unknown,
  ignored.
- Bindless limits, `VK_EXT_shader_demote_to_helper_invocation` and `VK_EXT_mesh_shader` on
  lavapipe and the Intel driver: to check with `nativ64-vkcheck` before chunk 10 (mesh is 18%
  of the programs: without the extension those pipelines cannot be built at all).

## Converged wave64 mask counts and integer sections on subgroup32

`structure::wave_exchanges` accepts canonical full-mask `s_bcnt1_i32_b64`
consumers and proved integer `WaveOut` reductions/scans in workgroup-uniform
flow. The emitter reconstructs both console mask words for a count; reductions
and scans reuse the cooperative source array with a base belonging to each
invocation's own console wave. Neither operation treats a 32-lane host ballot
as the complete wave64. All participating console waves stay live, allowing
converged programs with buffer stores or LDS operations to retain their normal
execution and barriers. Partial-wave reductions, unproved convergence and
floating point reassociation retain their refusals. See
[`wave64-cooperation.md`](wave64-cooperation.md#converged-counts-and-integer-reductions)
for the storage bound and synthetic fixture coverage.


In the cooperative fallback, proved current-EXEC `Rank` uses become exact
`MbcntMask` word reconstructions. The restored scalar path makes their barriers
converged, so wave64 MBCNT loops can run across two host subgroups of 32 without
the native rank path's full-subgroup layout requirement. The stage's original
thread IDs and numeric accumulators are preserved. The fallback's memory,
floating point and absent-lane restrictions remain in force.

**Interpolation slice and undefined registers.** The backward slice of a computed barycentric
coordinate follows the old contents a masked write leaves in its destination only as
preservation: an undefined entry (a register nothing wrote, merged by a phi) reached solely that
way is skipped, since the lane's stale value is not read as data. Undefined values reached
through data operands, accumulators or preserved f16 halves still refuse.

## Byte reads and pixel mask provenance

`v_cvt_f32_ubyte0/1/2/3` observes only its selected byte. Numeric descriptor
analysis therefore demands that byte, including through copies and phis, instead
of demanding the whole source word. Bytes 0 through 2 of T# word 2 come from the
existing width/height metadata. Byte 3 still demands the opaque flags in bits
30..31 and refuses them precisely; a byte read of an image base address also
stays refused. No native address, format encoding or additional metadata is
invented. Synthetic tests execute the emitted conversion and constant/image
joins against view records, with separate opaque-field refusals.

A scalar mask selection preserves a common Exact or Wqm class when it selects
between masks of that class or literal zero. Nonzero constants, undefined
inputs and mixed Exact/Wqm policies do not inherit that proof. Within a proved
Wqm mask, `AND(a, NOT(b))` and `AND(a, XOR(b, -1))`, including `AND_SAVEEXEC`,
have the existing `ANDN2(a, b)` proof when `b` is Wqm too. The intersection
removes any bits the complement could set outside the proved quad domain.
A bare complement, or a complemented Exact mask under WQM, remains unproved.

PC-relative vector addresses read back by `v_readfirstlane` use the same subgroup or
workgroup first-lane exchange as numeric values. The reader EXEC must be included in the
source's defining EXEC, and the low/high reads must select the same lane. A scalar table
load still executes in an empty host half, including for a proved `Copy`: its index is
clamped so the entire load stays in the private constant array. Nonempty proved reads
keep their exact index. Synthetic tests cover an empty upper half, the first-lane value
and refusal when the reader EXEC widens beyond the source.

These rules keep a varying `readfirstlane` as a subgroup read with the proved
helper policy. Even an operand uniform within the current EXEC cannot always
be copied to every invocation: scalar consumers outside that domain may need
the actual first-lane result. Unknown helper policies remain refusals.
Synthetic wave64 pixel entry points validate on host subgroups of 32 and 64,
wave32 ones on subgroups of 32, 64 and 128;
tests distinguish helper inclusion, Exact filtering and rejected mixed or
unbounded masks. Analysis adds no persistent state or GPU allocation. No GPU
execution of corpus programs is claimed.

## Wave32 graphics inside wider host subgroups

A host-composed vertex or pixel wave32 occupies one 32-lane part of a host
subgroup of 64 or 128 lanes. `Structured::vote_width = 32` selects the ballot
word at `SubgroupLocalInvocationId >> 5` for branches on EXEC, mask comparisons,
counts, mask words and first-set-bit indices. An empty word has no first bit
(`s_ff1` returns `0xffffffff`), even when another part has active lanes.
`v_readlane` rebases its relative index to the caller's own part.
`v_readfirstlane` elects within the same part under its existing EXEC and pixel
helper policy. If EXEC is empty it uses a participating lane in that part as
the bounded fallback, including when host lane zero is absent.

This path retains the host-composed partial-wave model. It does not establish a
mapping between compute/mesh local indices and subgroup lanes. Console-indexed
operations, ranks and nonuniform reductions keep their existing launch and
convergence checks. No workgroup array, persistent storage or GPU allocation is
added. Synthetic LLVM fixtures validate graphics entry points and probe modules;
the opt-in `wave32_half` device test explicitly requests subgroup32 and subgroup64
where supported and compares independent halves with empty, sparse, full and
opposite masks.
