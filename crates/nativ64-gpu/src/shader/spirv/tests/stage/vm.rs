//! Interpreter shared by stage resource tests. Unmapped reads fail immediately.
use super::*;
use std::collections::HashMap;

pub(super) const PUSH: u64 = 0x1_0000_0000;
#[derive(Clone, Copy, Debug)]
enum Ptr {
    Cell(u32),
    Push,
    Root(u32, u32),
    Arr(u32, u32),
    Mem(u64),
    Out(u32),
    Input,
}

#[derive(Default)]
pub(super) struct Vm {
    pub(super) mem: HashMap<u64, u32>,
    /// `(member, index)` of the root block.
    pub(super) root: HashMap<(u32, u32), u64>,
    pub(super) out_base: Option<u64>,
    /// Atomic loads and compare-exchanges executed (how the CAS path was taken).
    pub(super) atomics: usize,
}

impl Vm {
    /// Runs the entry point; its four exported or output-buffer dwords.
    pub(super) fn run(&mut self, words: &[u32]) -> [u32; 4] {
        let ins = insts(words);
        let mut width: HashMap<u32, u32> = HashMap::new();
        let mut vector_type: HashMap<u32, usize> = HashMap::new();
        let mut vector: HashMap<u32, Vec<u64>> = HashMap::new();
        let mut val: HashMap<u32, u64> = HashMap::new();
        let mut ptr: HashMap<u32, Ptr> = HashMap::new();
        let mut storage: HashMap<u32, u32> = HashMap::new();
        let mut cells: HashMap<u32, u64> = HashMap::new();
        let mut const_array: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut body: Vec<&(u32, Vec<u32>)> = Vec::new();
        let mut in_fn = false;
        for i in &ins {
            let (op, o) = (i.0, &i.1);
            match op {
                20 => {
                    width.insert(o[0], 1);
                }
                21 => {
                    width.insert(o[0], o[1]);
                }
                22 => {
                    width.insert(o[0], o[1]);
                }
                23 => {
                    vector_type.insert(o[0], o[2] as usize);
                }
                41 => {
                    val.insert(o[1], 1);
                }
                42 => {
                    val.insert(o[1], 0);
                }
                43 => {
                    let lo = u64::from(o[2]);
                    let hi = if width[&o[0]] == 64 {
                        u64::from(o[3])
                    } else {
                        0
                    };
                    val.insert(o[1], lo | hi << 32);
                }
                54 => in_fn = true,
                56 => in_fn = false,
                44 => {
                    let comps = o[2..].iter().map(|c| val[c] as u32).collect();
                    const_array.insert(o[1], comps);
                }
                59 => {
                    storage.insert(o[1], o[2]);
                    match o[2] {
                        6 | 7 => {
                            if let Some(init) = o.get(3) {
                                if let Some(arr) = const_array.get(init).cloned() {
                                    const_array.insert(o[1], arr);
                                    cells.insert(o[1], 0);
                                } else {
                                    cells.insert(o[1], val.get(init).copied().unwrap_or(0));
                                }
                            } else {
                                cells.insert(o[1], 0);
                            }
                            ptr.insert(o[1], Ptr::Cell(o[1]));
                        }
                        9 => {
                            ptr.insert(o[1], Ptr::Push);
                        }
                        3 => {
                            ptr.insert(o[1], Ptr::Out(u32::MAX));
                        }
                        1 => {
                            ptr.insert(o[1], Ptr::Input);
                        }
                        c => panic!("storage class {c}"),
                    }
                }
                _ if in_fn => body.push(i),
                _ => {}
            }
        }
        let mut labels = HashMap::new();
        for (k, i) in body.iter().enumerate() {
            if i.0 == 248 {
                labels.insert(i.1[0], k);
            }
        }
        let mut out = [0u32; 4];
        let (mut pc, mut prev, mut here) = (0usize, 0u32, 0u32);
        let mut steps = 0;
        loop {
            steps += 1;
            assert!(steps < 100_000, "the program does not end");
            let (op, o) = (body[pc].0, &body[pc].1);
            pc += 1;
            let w = |t: u32| -> u64 {
                match width[&t] {
                    64 => u64::MAX,
                    n => (1u64 << n) - 1,
                }
            };
            let bin = |f: &dyn Fn(u64, u64) -> u64, val: &mut HashMap<u32, u64>| {
                let r = f(val[&o[2]], val[&o[3]]) & w(o[0]);
                val.insert(o[1], r);
            };
            match op {
                // OpFunction's block parameters and the debug-only ops carry no value
                248 => {
                    prev = here;
                    here = o[0];
                }
                247 | 246 => {}
                249 => {
                    pc = labels[&o[0]];
                }
                250 => {
                    pc = labels[&if val[&o[0]] != 0 { o[1] } else { o[2] }];
                }
                253 => return out,
                245 => {
                    let v = o[2..]
                        .chunks(2)
                        .find(|p| p[1] == prev)
                        .unwrap_or_else(|| panic!("a phi without its predecessor"))[0];
                    val.insert(o[1], val[&v]);
                }
                65 => {
                    let idx: Vec<u32> = o[3..].iter().map(|k| val[k] as u32).collect();
                    let p = match ptr[&o[2]] {
                        Ptr::Push => Ptr::Push,
                        Ptr::Out(_) => Ptr::Out(idx[0]),
                        Ptr::Mem(_) | Ptr::Root(..) => Ptr::Root(idx[0], *idx.get(1).unwrap_or(&0)),
                        Ptr::Cell(c) => Ptr::Arr(c, idx[0]),
                        p => panic!("access chain on {p:?}"),
                    };
                    ptr.insert(o[1], p);
                }
                120 => {
                    let a = val[&o[2]];
                    ptr.insert(
                        o[1],
                        if a == PUSH {
                            Ptr::Root(u32::MAX, 0)
                        } else {
                            Ptr::Mem(a)
                        },
                    );
                }
                117 => {
                    let address = match ptr[&o[2]] {
                        Ptr::Root(u32::MAX, 0) => PUSH,
                        Ptr::Mem(a) => a,
                        p => panic!("pointer conversion on {p:?}"),
                    };
                    val.insert(o[1], address);
                }
                61 => {
                    if let Some(&n) = vector_type.get(&o[0]) {
                        assert!(matches!(ptr[&o[2]], Ptr::Input));
                        vector.insert(o[1], vec![0; n]);
                        continue;
                    }
                    let v = match ptr[&o[2]] {
                        Ptr::Cell(c) => cells[&c],
                        Ptr::Push => PUSH,
                        Ptr::Input => 0,
                        Ptr::Root(m, k) => *self
                            .root
                            .get(&(m, k))
                            .unwrap_or_else(|| panic!("root member {m}[{k}] not set")),
                        Ptr::Arr(c, k) => u64::from(
                            *const_array
                                .get(&c)
                                .and_then(|a| a.get(k as usize))
                                .unwrap_or_else(|| panic!("constant array {c}[{k}]")),
                        ),
                        Ptr::Mem(a) => u64::from(
                            *self
                                .mem
                                .get(&a)
                                .unwrap_or_else(|| panic!("read of unmapped memory {a:#x}")),
                        ),
                        p => panic!("load of {p:?}"),
                    };
                    val.insert(o[1], v & w(o[0]));
                }
                80 => {
                    vector.insert(o[1], o[2..].iter().map(|id| val[id]).collect());
                }
                77 => {
                    let v = &vector[&o[2]][val[&o[3]] as usize];
                    val.insert(o[1], *v);
                }
                81 => {
                    val.insert(o[1], vector[&o[2]][o[3] as usize]);
                }
                62 => match ptr[&o[0]] {
                    Ptr::Cell(c) => {
                        cells.insert(c, val[&o[1]]);
                    }
                    Ptr::Out(k) => out[k as usize] = val[&o[1]] as u32,
                    Ptr::Mem(a) => {
                        let data = vector
                            .get(&o[1])
                            .cloned()
                            .unwrap_or_else(|| vec![val[&o[1]]]);
                        let len = data.len();
                        // With an output window (the pre-existing stage tests), every store
                        // must fall inside its 16-byte dwords, as it always has.
                        if let Some(base) = self.out_base {
                            assert!(
                                a >= base && a + 4 * len as u64 <= base + 16 && a % 4 == 0,
                                "store at {a:#x}"
                            );
                        }
                        for (j, value) in data.into_iter().enumerate() {
                            let at = a + 4 * j as u64;
                            assert!(at.is_multiple_of(4), "unanaligned store at {at:#x}");
                            // Without an output window (the typed-store tests run on a
                            // prefilled synthetic buffer), a store may only land on a dword
                            // that was initialized: an accidental out-of-bounds store still
                            // panics instead of silently extending memory.
                            if self.out_base.is_none() {
                                assert!(
                                    self.mem.contains_key(&at),
                                    "store outside the initialized buffer at {at:#x}"
                                );
                            }
                            self.mem.insert(at, value as u32);
                        }
                        if let Some(base) = self.out_base {
                            if a >= base && a + 4 * len as u64 <= base + 16 {
                                for (j, value) in
                                    (0..len).map(|j| (j, self.mem[&(a + 4 * j as u64)]))
                                {
                                    out[((a - base) / 4) as usize + j] = value;
                                }
                            }
                        }
                    }
                    p => panic!("store to {p:?}"),
                },
                124 | 113 | 114 => {
                    let v = val[&o[2]] & w(o[0]);
                    val.insert(o[1], v);
                }
                112 => {
                    let v = (val[&o[2]] as u32 as f32).to_bits();
                    val.insert(o[1], u64::from(v));
                }
                128 => bin(&|a, b| a.wrapping_add(b), &mut val),
                130 => bin(&|a, b| a.wrapping_sub(b), &mut val),
                132 => bin(&|a, b| a.wrapping_mul(b), &mut val),
                134 => bin(&|a, b| a / b, &mut val),
                166 => bin(&|a, b| u64::from(a != 0 || b != 0), &mut val),
                167 => bin(&|a, b| u64::from(a != 0 && b != 0), &mut val),
                168 => {
                    let v = u64::from(val[&o[2]] == 0);
                    val.insert(o[1], v);
                }
                169 => {
                    let v = if val[&o[2]] != 0 {
                        val[&o[3]]
                    } else {
                        val[&o[4]]
                    };
                    val.insert(o[1], v);
                }
                170 => bin(&|a, b| u64::from(a == b), &mut val),
                171 => bin(&|a, b| u64::from(a != b), &mut val),
                172 => bin(&|a, b| u64::from(a > b), &mut val),
                174 => bin(&|a, b| u64::from(a >= b), &mut val),
                176 => bin(&|a, b| u64::from(a < b), &mut val),
                178 => bin(&|a, b| u64::from(a <= b), &mut val),
                194 => bin(&|a, b| a >> b, &mut val),
                196 => bin(&|a, b| a << b, &mut val),
                197 => bin(&|a, b| a | b, &mut val),
                198 => bin(&|a, b| a ^ b, &mut val),
                199 => bin(&|a, b| a & b, &mut val),
                200 => {
                    let v = !val[&o[2]] & w(o[0]);
                    val.insert(o[1], v);
                }
                12 => {
                    // GLSL.std.450 (the only extended instruction set used here)
                    let opnum = o[3];
                    let arg = |k: usize, val: &HashMap<u32, u64>| val[&o[k]];
                    let f = |v: u64| f32::from_bits(v as u32);
                    let bits = |x: f32| u64::from(x.to_bits());
                    let v = match opnum {
                        2 => bits(f(arg(4, &val)).round_ties_even()),
                        38 => u64::from((arg(4, &val) as u32).min(arg(5, &val) as u32)),
                        43 => {
                            let (x, lo, hi) = (f(arg(4, &val)), f(arg(5, &val)), f(arg(6, &val)));
                            bits(x.max(lo).min(hi))
                        }
                        45 => {
                            let (x, lo, hi) = (
                                arg(4, &val) as u32 as i32,
                                arg(5, &val) as u32 as i32,
                                arg(6, &val) as u32 as i32,
                            );
                            u64::from(x.max(lo).min(hi) as u32)
                        }
                        58 => {
                            // PackHalf2x16: the vector operand holds two f32 bit patterns.
                            let pair = &vector[&o[4]];
                            let lo = f16_bits(f(pair[0]));
                            let hi = f16_bits(f(pair[1]));
                            u64::from(lo) | (u64::from(hi) << 16)
                        }
                        n => panic!("the interpreter has no GLSL.std.450 op {n}"),
                    };
                    val.insert(o[1], v & w(o[0]));
                }
                133 => {
                    let r = f32::from_bits(val[&o[2]] as u32) * f32::from_bits(val[&o[3]] as u32);
                    val.insert(o[1], u64::from(r.to_bits()));
                }
                156 => {
                    let r = f32::from_bits(val[&o[2]] as u32).is_nan();
                    val.insert(o[1], u64::from(r));
                }
                109 => {
                    let r = f32::from_bits(val[&o[2]] as u32) as u32;
                    val.insert(o[1], u64::from(r));
                }
                110 => {
                    let r = f32::from_bits(val[&o[2]] as u32) as i32 as u32;
                    val.insert(o[1], u64::from(r));
                }
                227 => {
                    // OpAtomicLoad: result type, result id, pointer, scope, semantics
                    let a = match ptr[&o[2]] {
                        Ptr::Mem(a) => a,
                        p => panic!("atomic load of {p:?}"),
                    };
                    let v = *self
                        .mem
                        .get(&a)
                        .unwrap_or_else(|| panic!("atomic read of unmapped memory {a:#x}"));
                    self.atomics += 1;
                    val.insert(o[1], u64::from(v));
                }
                230 => {
                    // OpAtomicCompareExchange: result type, result id, pointer, scope,
                    // equal semantics, unequal semantics, value, comparator
                    let a = match ptr[&o[2]] {
                        Ptr::Mem(a) => a,
                        p => panic!("atomic compare-exchange of {p:?}"),
                    };
                    let old = *self
                        .mem
                        .get(&a)
                        .unwrap_or_else(|| panic!("atomic read of unmapped memory {a:#x}"));
                    self.atomics += 1;
                    if old == val[&o[7]] as u32 {
                        self.mem.insert(a, val[&o[6]] as u32);
                    }
                    val.insert(o[1], u64::from(old));
                }
                op => panic!("the interpreter has no OpCode {op}"),
            }
        }
    }
}

/// IEEE 754 binary32 to binary16 (round to nearest even), for `GLSL.std.450 PackHalf2x16`.
fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let mant = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let mid = 1u32 << (shift - 1);
        let up = rem > mid || (rem == mid && half & 1 == 1);
        return sign | (half as u16 + up as u16);
    }
    let half = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    let up = rem > 0x1000 || (rem == 0x1000 && half & 1 == 1);
    let mut out = half + up as u16;
    let mut e = e;
    if out == 0x400 {
        out = 0;
        e += 1;
    }
    if e >= 31 {
        return sign | 0x7c00;
    }
    sign | ((e as u16) << 10) | out
}
