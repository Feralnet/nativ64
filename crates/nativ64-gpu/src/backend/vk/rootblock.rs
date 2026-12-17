//! The root block of a draw (chunk 10a, `docs/shaders.md`, Chunk 10 design): what the console
//! would have put in the user SGPRs, built from the list's current root arguments and the
//! stage's layout rows, with every address translated to the device.
//!
//! ```text
//! u32 user_data[32]   at   0   a stage's `s[n]` in its user range is `user_data[n]`
//! u64 table_base[32]  at 128   per user SGPR the layout marks as a table: the full address
//! u64 view_table      at 384   device address of the view table
//! u32 table_reach[32] at 392   per table: the bytes imported from `table_base[n]` on (a slot
//!                              past them was never written: the shader reads it as no view)
//! u32 user_high[30]   at 520   user dwords 32..61: a compute program reads its parameters
//!                              past the 16 user SGPRs from memory, up to user dword 46 in
//!                              observed layouts (`shader/spirv/emit/user_data.rs`)
//! ```
//!
//! A row of the layout (`first dword` = SGPR n, `user sgprs` = count, `slot` = root parameter)
//! is filled by its root type: 0 constants (the values from `table offset` on), 1 root
//! descriptor (the translated address, two dwords), 3 table (the low 32 bits of the
//! translated handle in `user_data[n]`, the full address in `table_base[n]`), 5 and 6 the
//! resource and sampler heaps (their start, as a table: **[unverified]**, no blob with a heap
//! row has run), 4 static samplers (nothing). Rows of both stages are merged (one root
//! signature). A constant or root descriptor the title never set reads as 0; a table or heap
//! never set fails the draw (`FillError::Memory`: a shader would read at address 0).

use crate::d3d12::command::Command;
use crate::d3d12::descriptor::DescriptorHeapData;
use crate::shader::native::RootLayout;
use crate::shader::resource::{PointerForm, RootPointer};
use crate::xobj::XObject;
use std::collections::BTreeMap;
use std::ffi::c_void;

pub const USER_DWORDS: usize = 32;
const TABLE_BASE: usize = 4 * USER_DWORDS;
const VIEW_TABLE: usize = TABLE_BASE + 8 * USER_DWORDS;
const TABLE_REACH: usize = VIEW_TABLE + 8;
/// The user dwords from `USER_DWORDS` on, after the reaches and up to the stride.
const USER_HIGH: usize = TABLE_REACH + 4 * USER_DWORDS;
/// Every user dword a layout row may name (tables only the first `USER_DWORDS`).
pub const ALL_USER_DWORDS: usize = USER_DWORDS + (STRIDE - USER_HIGH) / 4;
/// Size of the block.
pub const BLOCK: usize = USER_HIGH + 4 * (ALL_USER_DWORDS - USER_DWORDS);
/// Distance between two blocks in the arena (the push constant is any address; this keeps
/// each block on its own cache lines).
pub const STRIDE: usize = 640;

/// The byte offset of user dword `n` in the block.
pub const fn user_offset(n: usize) -> usize {
    if n < USER_DWORDS {
        4 * n
    } else {
        USER_HIGH + 4 * (n - USER_DWORDS)
    }
}

/// The root arguments a list set on its graphics root signature, or (`RootArgs::compute`) on
/// its compute one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RootArgs {
    /// Folds the commands of the compute root signature in (chunk 10c).
    compute: bool,
    pub(super) constants: BTreeMap<u32, Vec<u32>>,
    pub(super) tables: BTreeMap<u32, u64>,
    pub(super) views: BTreeMap<u32, u64>,
    /// Start addresses of the bound resource and sampler heaps.
    resource_heap: u64,
    sampler_heap: u64,
    /// `(start, end)` of the bound heaps.
    heaps: Vec<(u64, u64)>,
}

impl RootArgs {
    /// The arguments of the compute root signature.
    pub fn compute() -> Self {
        RootArgs {
            compute: true,
            ..Default::default()
        }
    }

    /// The bytes from a descriptor handle to the end of the bound heap that holds it, 1 when
    /// none does.
    fn heap_room(&self, from: u64) -> u64 {
        self.heaps
            .iter()
            .find(|&&(a, b)| a <= from && from < b)
            .map_or(1, |&(_, b)| b - from)
    }

    /// Folds a state command in; false when `c` is none of ours.
    pub fn apply(&mut self, c: &Command) -> bool {
        match c {
            Command::RootSignature { compute, .. } if *compute == self.compute => {
                // a new root signature drops the arguments (the heaps stay bound)
                let (r, s) = (self.resource_heap, self.sampler_heap);
                let heaps = std::mem::take(&mut self.heaps);
                *self = RootArgs {
                    compute: self.compute,
                    ..Default::default()
                };
                (self.resource_heap, self.sampler_heap) = (r, s);
                self.heaps = heaps;
            }
            Command::RootTable {
                compute,
                slot,
                handle,
            } if *compute == self.compute => {
                self.tables.insert(*slot, *handle);
            }
            Command::RootConstants {
                compute,
                slot,
                offset,
                values,
            } if *compute == self.compute => {
                let v = self.constants.entry(*slot).or_default();
                let end = *offset as usize + values.len();
                if v.len() < end {
                    v.resize(end, 0);
                }
                v[*offset as usize..end].copy_from_slice(values);
            }
            Command::RootView {
                compute,
                slot,
                address,
                ..
            } if *compute == self.compute => {
                self.views.insert(*slot, *address);
            }
            Command::Heaps(heaps) => {
                (self.resource_heap, self.sampler_heap) = (0, 0);
                self.heaps.clear();
                for &h in heaps {
                    // SAFETY: a heap object the list recorded; its data outlives the list.
                    let d = unsafe { XObject::<DescriptorHeapData>::data(h as *mut c_void) };
                    match d.desc.kind {
                        0 => self.resource_heap = d.start,
                        1 => self.sampler_heap = d.start,
                        _ => continue,
                    }
                    self.heaps.push((d.start, d.start + d.size()));
                }
            }
            Command::RootSignature { .. }
            | Command::RootTable { .. }
            | Command::RootConstants { .. }
            | Command::RootView { .. } => {}
            _ => return false,
        }
        true
    }
}

/// Why a root block cannot be built.
#[derive(Debug, PartialEq, Eq)]
pub enum FillError {
    /// An address is not GPU memory.
    Memory(String),
    /// The layout rows are inconsistent: they overflow the block or give one user SGPR two
    /// meanings (the stages of a pipeline share one block).
    Layout(String),
}

/// The bytes after a root descriptor's address the import behind it must hold. The API gives
/// the address and no size, a shader reaches the buffer through an unbounded V#, and the pages
/// the title never wrote stay out of an import (`gpumem.rs` `resident_extent`): without a span a
/// buffer only the GPU writes would be imported for the one page the address names, and a
/// shader writing past it would fault the GPU. It is an estimate, marked as such: it never
/// carries the import into the next allocation.
pub const ROOT_DESCRIPTOR_SPAN: u64 = super::gpumem::ESTIMATE | 1 << 20;

#[cfg(test)]
thread_local! {
    /// Test fixtures compiled from GLSL read the root block's address as a plain 64-bit pointer.
    pub static FULL_ROOT_ADDRESS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The high dword of a root descriptor's address as the title sees it: bits 63:48 stay clear
/// (the title ORs a stride into the high word to build a V# from the address, and RADV device
/// addresses are `0xffff8...`), and the shader sign-extends bit 47 where it uses the address.
fn root_high_word(address: u64) -> u32 {
    #[cfg(test)]
    if FULL_ROOT_ADDRESS.get() {
        return (address >> 32) as u32;
    }
    ((address >> 32) & 0xffff) as u32
}

/// The root block for `rows`, or why it cannot be built. `translate` maps a title address and
/// the number of bytes wanted from it (at least 1) to a device address and the bytes imported
/// from there on (None: it is not memory we can import).
pub fn fill(
    rows: &[RootLayout],
    args: &RootArgs,
    view_table: u64,
    translate: &mut dyn FnMut(u64, u64) -> Option<(u64, u64)>,
) -> Result<[u8; BLOCK], FillError> {
    let mut b = [0u8; BLOCK];
    // what each user dword was given: (root type, slot)
    let mut owner = [None; ALL_USER_DWORDS];
    let user = |b: &mut [u8; BLOCK], n: usize, v: u32| {
        let at = user_offset(n);
        b[at..at + 4].copy_from_slice(&v.to_le_bytes())
    };
    let mut tr = |a: u64, span: u64, what: &str| -> Result<(u64, u64), FillError> {
        if a == 0 {
            return Ok((0, 0));
        }
        translate(a, span)
            .ok_or_else(|| FillError::Memory(format!("{what} at {a:#x} is not GPU memory")))
    };
    for r in rows {
        let (n, count) = (usize::from(r.first_user_dword), r.user_sgprs as usize);
        let reach = if matches!(r.root_type, 3 | 5 | 6) {
            USER_DWORDS
        } else {
            ALL_USER_DWORDS
        };
        if n + count > reach {
            return Err(FillError::Layout(format!(
                "user SGPRs {n}..{} past the root block",
                n + count
            )));
        }
        let slot = u32::from(r.root_slot);
        if matches!(r.root_type, 0 | 1 | 3 | 5 | 6) {
            let mine = (r.root_type, slot);
            for (k, o) in owner.iter_mut().enumerate().skip(n).take(count.max(1)) {
                if o.is_some_and(|o| o != mine) {
                    return Err(FillError::Layout(format!(
                        "user SGPR {k} is root parameter {slot} (type {}) in one stage and \
                         something else in the other",
                        r.root_type
                    )));
                }
                *o = Some(mine);
            }
        }
        match r.root_type {
            0 => {
                let v = args.constants.get(&slot);
                for k in 0..count {
                    let x = v
                        .and_then(|v| v.get(r.table_offset as usize + k))
                        .copied()
                        .unwrap_or(0);
                    user(&mut b, n + k, x);
                }
            }
            1 => {
                let (a, _) = tr(
                    args.views.get(&slot).copied().unwrap_or(0),
                    ROOT_DESCRIPTOR_SPAN,
                    "a root descriptor",
                )?;
                user(&mut b, n, a as u32);
                if count > 1 {
                    user(&mut b, n + 1, root_high_word(a));
                }
            }
            3 | 5 | 6 => {
                let (from, what) = match r.root_type {
                    3 => (
                        args.tables.get(&slot).copied().unwrap_or(0),
                        "a descriptor table",
                    ),
                    5 => (args.resource_heap, "the resource heap"),
                    _ => (args.sampler_heap, "the sampler heap"),
                };
                // a shader reads through the table: an unset one would be a read at address 0
                if from == 0 {
                    return Err(FillError::Memory(format!("{what} is not set")));
                }
                // The whole rest of the heap: the title writes slots at any time, so an import
                // made earlier for the pages it had written by then may end before them, and
                // the shader would read them as no view.
                let (a, reach) = tr(from, args.heap_room(from), what)?;
                user(&mut b, n, a as u32);
                b[TABLE_BASE + 8 * n..TABLE_BASE + 8 * n + 8].copy_from_slice(&a.to_le_bytes());
                let reach = u32::try_from(reach).unwrap_or(u32::MAX);
                b[TABLE_REACH + 4 * n..TABLE_REACH + 4 * n + 4]
                    .copy_from_slice(&reach.to_le_bytes());
            }
            _ => {}
        }
    }
    b[VIEW_TABLE..VIEW_TABLE + 8].copy_from_slice(&view_table.to_le_bytes());
    Ok(b)
}

/// Translates the title pointers a compute program keeps in root constants (`RootPointer`)
/// into `table_base[dword]` of a filled block, the slot of a table at that user dword, which
/// constants never use. A null pointer stays 0 (the console could not read through it
/// either); any other address that is not memory fails the dispatch. `translate` is
/// `fill`'s, asked for the bytes the program's loads cover.
pub fn fill_pointers(
    b: &mut [u8; BLOCK],
    pointers: &[RootPointer],
    translate: &mut dyn FnMut(u64, u64) -> Option<(u64, u64)>,
) -> Result<(), FillError> {
    for p in pointers {
        let n = usize::from(p.dword);
        let word = |n: usize| {
            let at = user_offset(n);
            u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
        };
        // the pointer as the shader's scalar load takes it: 48 bits, or the page it names
        let (title, null) = match p.form {
            PointerForm::Pair => {
                let a = u64::from(word(n)) | u64::from(word(n + 1) & 0xffff) << 32;
                (a, a == 0)
            }
            PointerForm::Page(low) => {
                let page = u64::from(word(n));
                (page << 8 | u64::from(low), page == 0)
            }
        };
        let device = if null {
            0
        } else {
            match translate(title, u64::from(p.len)) {
                Some((device, reach)) if reach >= u64::from(p.len) => device,
                _ => {
                    return Err(FillError::Memory(format!(
                        "a root-constant pointer at {title:#x} is not {} bytes of GPU memory",
                        p.len
                    )))
                }
            }
        };
        b[TABLE_BASE + 8 * n..TABLE_BASE + 8 * n + 8].copy_from_slice(&device.to_le_bytes());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3d12::command::RootView;

    fn row(root_type: u32, table_offset: u32, count: u32, first: u8, slot: u8) -> RootLayout {
        RootLayout {
            root_type,
            table_offset,
            user_sgprs: count,
            base_register: 0,
            first_user_dword: first,
            root_slot: slot,
        }
    }

    fn u32_at(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }

    fn u64_at(b: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
    }

    #[test]
    fn a_root_descriptor_address_keeps_only_48_bits() {
        let mut args = RootArgs::default();
        assert!(args.apply(&Command::RootView {
            compute: false,
            slot: 0,
            view: RootView::Srv,
            address: 0x1_0000_1000,
        }));
        // RADV device addresses live in the upper half: 0xffff_8000_...
        let mut tr = |_, _| Some((0xffff_8123_4567_9000u64, 0x40));
        let b = fill(&[row(1, 0, 2, 8, 0)], &args, 0, &mut tr).unwrap();
        assert_eq!(u32_at(&b, 4 * 8), 0x4567_9000);
        // the title ORs a stride at bit 16 of the high word: it must read as 1, not 0x3fff
        let hi = u32_at(&b, 4 * 9);
        assert_eq!(hi, 0x8123);
        assert_eq!((hi | 0x10000) >> 16 & 0x3fff, 1);
    }

    #[test]
    fn constants_descriptors_and_tables_fill_their_dwords() {
        let mut args = RootArgs::default();
        let cmds = [
            Command::RootConstants {
                compute: false,
                slot: 1,
                offset: 2,
                values: vec![7, 8],
            },
            Command::RootConstants {
                compute: false,
                slot: 1,
                offset: 0,
                values: vec![5],
            },
            Command::RootView {
                compute: false,
                slot: 0,
                view: RootView::Srv,
                address: 0x1_0000_1000,
            },
            Command::RootTable {
                compute: false,
                slot: 2,
                handle: 0x2_0000_0040,
            },
            // compute arguments are another state
            Command::RootTable {
                compute: true,
                slot: 2,
                handle: 0x9,
            },
        ];
        for c in &cmds[..4] {
            assert!(args.apply(c));
        }
        assert!(!args.apply(&Command::Topology(4)));
        let rows = [
            row(1, 0, 2, 8, 0),
            row(0, 1, 3, 10, 1), // constants 1..4 (4 is unset)
            row(3, 0, 1, 14, 2),
            row(3, 8, 1, 14, 2), // another row of the same SGPR: same values
            row(4, 0, 0, 0, 3),
        ];
        // device = host + 0x100, 0x40 bytes imported from there on
        let spans = std::cell::RefCell::new(Vec::new());
        let mut tr = |a: u64, span: u64| {
            spans.borrow_mut().push((a, span));
            Some((a + 0x100, 0x40))
        };
        let b = fill(&rows, &args, 0xabc0, &mut tr).unwrap();
        spans.borrow_mut().truncate(3);
        assert_eq!(
            spans.borrow().clone(),
            [
                (0x1_0000_1000, ROOT_DESCRIPTOR_SPAN),
                (0x2_0000_0040, 1),
                (0x2_0000_0040, 1)
            ],
            "a root descriptor asks for a span, a table for its first byte"
        );
        assert_eq!((u32_at(&b, 4 * 8), u32_at(&b, 4 * 9)), (0x1000 + 0x100, 1));
        assert_eq!(
            [10, 11, 12].map(|k| u32_at(&b, 4 * k)),
            [0, 7, 8],
            "constants 1, 2, 3: constant 1 was never set"
        );
        assert_eq!(u32_at(&b, 4 * 14), 0x40 + 0x100);
        assert_eq!(u64_at(&b, 128 + 8 * 14), 0x2_0000_0140);
        assert_eq!(u64_at(&b, 384), 0xabc0);
        assert_eq!(u32_at(&b, 392 + 4 * 14), 0x40);
        assert_eq!(u32_at(&b, 392 + 4 * 8), 0, "a root descriptor has no reach");
        assert_eq!((BLOCK, ALL_USER_DWORDS), (640, 62));
        const { assert!(STRIDE >= BLOCK && STRIDE.is_multiple_of(64)) };
        // a new root signature forgets the arguments
        args.apply(&Command::RootSignature {
            compute: false,
            signature: 1,
        });
        // (the descriptor and the constants read as 0, but a table that is not set fails)
        let Err(FillError::Memory(e)) = fill(&rows, &args, 0, &mut tr) else {
            panic!()
        };
        assert!(e.contains("not set"), "{e}");
        let b = fill(&rows[..2], &args, 0, &mut tr).unwrap();
        assert_eq!(u32_at(&b, 4 * 8), 0);
    }

    /// A view heap of `count` descriptors placed at title address `at`.
    fn placed_view_heap(at: usize, count: u32) -> *mut c_void {
        use crate::d3d12::descriptor::{create_descriptor_heap, DESCRIPTOR_HEAP_IIDS};
        // kind 0 (views), then the placement: address and size
        let desc = [
            0u32,
            count,
            0,
            0,
            at as u32,
            (at >> 32) as u32,
            count.max(1) * 32,
            0,
        ];
        let mut heap = std::ptr::null_mut();
        // SAFETY: a description with room after it, and a valid out pointer.
        let hr = unsafe {
            create_descriptor_heap(
                std::ptr::null_mut(),
                desc.as_ptr().cast(),
                &DESCRIPTOR_HEAP_IIDS[0],
                &mut heap,
            )
        };
        assert_eq!(hr, 0);
        // SAFETY: the heap object just made.
        let start = unsafe { XObject::<DescriptorHeapData>::data(heap) }.start;
        assert_eq!(start, at as u64);
        heap
    }

    /// The slots the title writes after the heap was first reached by a draw are read too: the
    /// import made then holds the pages written by then only.
    #[test]
    fn heap_slots_written_after_the_first_draw_are_reached() {
        use super::super::gpumem::GpuMemory;
        use nativ64::api_ms_win_core_memory as table;
        let _changes = super::super::tests::gpu_changes_lock();
        let Some(g) = super::super::tests::gpu_or_skip() else {
            return;
        };
        const COUNT: u32 = 0x8000;
        const SIZE: usize = COUNT as usize * 32;
        // a heap placed in title memory, as the titles make theirs: no page is written yet
        let at = table::alloc(0, SIZE, table::MEM_RESERVE | table::MEM_COMMIT, 0x04, None).unwrap();
        let heap = placed_view_heap(at, COUNT);
        let mut args = RootArgs::default();
        args.apply(&Command::Heaps(vec![heap as usize]));
        let table_at = at as u64 + 0x40;
        args.apply(&Command::RootTable {
            compute: false,
            slot: 1,
            handle: table_at,
        });
        let rows = [row(5, 0, 1, 7, 0), row(3, 0, 1, 4, 1)];
        let mut m = GpuMemory::new(&g);
        let mut draw = || {
            let b = fill(&rows, &args, 0, &mut |a, span| {
                let t = m.translate_span(a, span)?;
                Some((t.address, m.reach(a)))
            })
            .unwrap();
            [7, 4].map(|n| u32_at(&b, TABLE_REACH + 4 * n) as usize)
        };
        // SAFETY: inside the allocation.
        let write = |o: usize| unsafe { ((at + o) as *mut u32).write_volatile(1) };
        write(0);
        draw();
        // a slot far past the written ones, with untouched pages in between
        write(SIZE - 32);
        let [heap_reach, table_reach] = draw();
        assert!(heap_reach >= SIZE, "{heap_reach:#x} of {SIZE:#x}");
        assert!(table_reach >= SIZE - 0x40, "{table_reach:#x}");
        drop(m);
        // SAFETY: the object made above, last reference.
        unsafe { XObject::<DescriptorHeapData>::release(heap) };
        table::release(at).unwrap();
    }

    /// A heap of no descriptor holds one everywhere: the sweep, the root block and residency.
    #[test]
    fn an_empty_heap_has_one_descriptor_everywhere() {
        use nativ64::api_ms_win_core_memory as table;
        let _changes = super::super::tests::gpu_changes_lock();
        let at = table::alloc(
            0,
            0x10000,
            table::MEM_RESERVE | table::MEM_COMMIT,
            0x04,
            None,
        )
        .unwrap();
        let heap = placed_view_heap(at, 0);
        let mut args = RootArgs::default();
        args.apply(&Command::Heaps(vec![heap as usize]));
        let range = (at as u64, at as u64 + 32);
        assert_eq!(args.heaps, [range]);
        assert_eq!(
            super::super::residency::heaps_of(&[heap as usize]),
            [super::super::residency::Heap::new(at as u64, 1)]
        );
        // SAFETY: the object made above, last reference.
        unsafe { XObject::<DescriptorHeapData>::release(heap) };
        table::release(at).unwrap();
    }

    /// A root descriptor's estimate stops at its allocation; the heap holding it, a length the
    /// title declared, is still reached to its end, over the short import made first.
    #[test]
    fn a_heap_keeps_its_reach_past_a_root_descriptor() {
        use super::super::gpumem::GpuMemory;
        use nativ64::api_ms_win_core_memory as table;
        let _changes = super::super::tests::gpu_changes_lock();
        let Some(g) = super::super::tests::gpu_or_skip() else {
            return;
        };
        const HALF: usize = 0x80000;
        const COUNT: u32 = 0x8000;
        const SIZE: usize = COUNT as usize * 32;
        // two adjacent allocations, the heap over both
        let at = table::alloc(0, SIZE, table::MEM_RESERVE, 0x04, None).unwrap();
        table::release(at).unwrap();
        for a in [at, at + HALF] {
            table::alloc(a, HALF, table::MEM_RESERVE | table::MEM_COMMIT, 0x04, None).unwrap();
        }
        let heap = placed_view_heap(at, COUNT);
        let mut args = RootArgs::default();
        args.apply(&Command::Heaps(vec![heap as usize]));
        let near = at as u64 + 0x100;
        args.views.insert(2, near);
        let mut m = GpuMemory::new(&g);
        let mut draw = |rows: &[RootLayout]| {
            fill(rows, &args, 0, &mut |a, span| {
                let t = m.translate_span(a, span)?;
                Some((t.address, m.reach(a)))
            })
            .map(|b| {
                (
                    u32_at(&b, TABLE_REACH + 4 * 7) as usize,
                    m.reach(near) as usize,
                )
            })
            .unwrap()
        };
        let (_, short) = draw(&[row(1, 0, 2, 0, 2)]);
        assert_eq!(short, HALF - 0x100);
        let (heap_reach, long) = draw(&[row(1, 0, 2, 0, 2), row(5, 0, 1, 7, 0)]);
        assert_eq!(heap_reach, SIZE);
        assert_eq!(long, SIZE - 0x100);
        drop(m);
        // SAFETY: the object made above, last reference.
        unsafe { XObject::<DescriptorHeapData>::release(heap) };
        for a in [at, at + HALF] {
            table::release(a).unwrap();
        }
    }

    #[test]
    fn a_root_descriptor_keeps_48_bits_of_an_upper_half_address() {
        let mut args = RootArgs::default();
        assert!(args.apply(&Command::RootView {
            compute: false,
            slot: 0,
            view: RootView::Srv,
            address: 0x1_0000_1000,
        }));
        // the device address a RADV import has: titles OR a stride into the high dword
        let mut tr = |a: u64, _span: u64| Some((a - 0x1_0000_1000 + 0xffff_8001_0000_2000, 0x40));
        let b = fill(&[row(1, 0, 2, 8, 0)], &args, 0, &mut tr).unwrap();
        assert_eq!((u32_at(&b, 4 * 8), u32_at(&b, 4 * 9)), (0x2000, 0x8001));
    }

    #[test]
    fn root_constant_pointers_are_translated_into_their_table_base_slots() {
        let mut b = [0u8; BLOCK];
        for (n, v) in [(20, 0x4567_8000u32), (21, 0xabcd_0012), (17, 0x0012_3456)] {
            let at = user_offset(n);
            b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        let ptr = |dword, form| RootPointer {
            dword,
            form,
            len: 32,
        };
        let mut asked = Vec::new();
        let mut translate = |a: u64, len: u64| {
            asked.push((a, len));
            Some((a + 0x1_0000_0000_0000, 4096))
        };
        fill_pointers(
            &mut b,
            &[
                ptr(20, PointerForm::Pair),
                ptr(17, PointerForm::Page(12)),
                // never set: null, nothing to translate
                ptr(24, PointerForm::Pair),
                ptr(26, PointerForm::Page(12)),
            ],
            &mut translate,
        )
        .unwrap();
        // bits 48.. of the high word are not address bits
        assert_eq!(asked, [(0x12_4567_8000, 32), (0x1234_560c, 32)]);
        let base = |n: usize| {
            let at = TABLE_BASE + 8 * n;
            u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
        };
        assert_eq!(base(20), 0x1_0012_4567_8000);
        assert_eq!(base(17), 0x1_0000_1234_560c);
        assert_eq!((base(24), base(26)), (0, 0));
        // an address that is not memory, or too little of it, fails the dispatch
        for answer in [None, Some((0x1000, 31))] {
            let r = fill_pointers(&mut b, &[ptr(20, PointerForm::Pair)], &mut |_, _| answer);
            assert!(matches!(r, Err(FillError::Memory(_))), "{r:?}");
        }
    }

    #[test]
    fn user_dwords_past_32_follow_the_reaches() {
        let mut args = RootArgs::compute();
        assert!(args.apply(&Command::RootConstants {
            compute: true,
            slot: 2,
            offset: 0,
            values: vec![1, 2, 3, 4],
        }));
        let b = fill(&[row(0, 0, 4, 30, 2)], &args, 0, &mut |_, _| None).unwrap();
        assert_eq!([u32_at(&b, 120), u32_at(&b, 124)], [1, 2]);
        assert_eq!([u32_at(&b, 520), u32_at(&b, 524)], [3, 4]);
        assert_eq!(user_offset(33), 524);
    }

    #[test]
    fn an_address_that_does_not_translate_fails_the_block() {
        let mut args = RootArgs::default();
        args.apply(&Command::RootView {
            compute: false,
            slot: 0,
            view: RootView::Cbv,
            address: 0x5000,
        });
        let Err(FillError::Memory(e)) = fill(&[row(1, 0, 2, 8, 0)], &args, 0, &mut |_, _| None)
        else {
            panic!()
        };
        assert!(e.contains("0x5000"), "{e}");
        let Err(FillError::Layout(e)) = fill(&[row(0, 0, 4, 60, 0)], &args, 0, &mut |_, _| None)
        else {
            panic!()
        };
        assert!(e.contains("past the root block"), "{e}");
        // constants reach user dword 62, tables only 32
        let b = fill(&[row(0, 0, 4, 30, 0)], &args, 0, &mut |_, _| None).unwrap();
        assert_eq!(u32_at(&b, 520 + 4), 0);
        let Err(FillError::Layout(e)) = fill(&[row(3, 0, 1, 32, 0)], &args, 0, &mut |_, _| None)
        else {
            panic!()
        };
        assert!(e.contains("past the root block"), "{e}");
        // two meanings for one user SGPR
        let both = [row(1, 0, 2, 8, 0), row(0, 0, 4, 8, 1)];
        let Err(FillError::Layout(e)) = fill(&both, &args, 0, &mut |a, _| Some((a, 1))) else {
            panic!()
        };
        assert!(e.contains("user SGPR 8"), "{e}");
    }
}
