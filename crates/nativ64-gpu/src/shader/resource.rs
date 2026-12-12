//! What a translated stage hands the backend besides its SPIR-V words (`docs/shaders.md`,
//! Resources and chunk 9a): the static samplers the code writes as constant S# words, decoded
//! to a description the backend turns into an immutable sampler.

/// A sampler decoded from four constant RDNA2 S# words (`SQ_IMG_SAMP_WORD0..3`). The fields
/// keep the hardware's integer codes so the description is `Eq` and `Hash`; the helpers give
/// the numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerDesc {
    /// Address modes U, V, W: 0 wrap, 1 mirror, 2 clamp to the last texel, 3 mirror once,
    /// 4 clamp to half the border, 5 mirror once to half the border, 6 clamp to the border,
    /// 7 mirror once to the border.
    pub address: [u8; 3],
    /// Magnification and minification filters: 0 point, 1 bilinear, 2 anisotropic point,
    /// 3 anisotropic bilinear.
    pub mag_filter: u8,
    pub min_filter: u8,
    /// Mip filter: 0 none (base level only), 1 point, 2 linear.
    pub mip_filter: u8,
    /// log2 of the maximum anisotropy (0..4 meaningful).
    pub aniso_log2: u8,
    /// Depth compare function: 0 never, 1 less, 2 equal, 3 less or equal, 4 greater,
    /// 5 not equal, 6 greater or equal, 7 always. Only the `_c` opcodes use it.
    pub compare: u8,
    /// Reduction: 0 weighted average, 1 minimum, 2 maximum.
    pub reduction: u8,
    /// Signed 14-bit LOD bias, in 1/256.
    pub lod_bias: i16,
    /// Minimum and maximum LOD, unsigned 12-bit, in 1/256.
    pub min_lod: u16,
    pub max_lod: u16,
    /// Border colour: 0 transparent black, 1 opaque black, 2 opaque white, 3 a table entry.
    pub border: u8,
    /// Used by a depth compare (`_c` opcodes): a comparison sampler of `compare`. Not in the
    /// words; the translator sets it, so the same words make two samplers when both uses occur.
    pub depth: bool,
}

impl SamplerDesc {
    /// Decodes the four words (field layout: the public `SQ_IMG_SAMP_WORD0..3`).
    pub fn from_words(w: [u32; 4]) -> Self {
        let bits = |word: u32, at: u32, n: u32| (word >> at & ((1 << n) - 1)) as u8;
        let wide = |word: u32, at: u32, n: u32| word >> at & ((1 << n) - 1);
        Self {
            address: [0, 3, 6].map(|at| bits(w[0], at, 3)),
            mag_filter: bits(w[2], 20, 2),
            min_filter: bits(w[2], 22, 2),
            mip_filter: bits(w[2], 26, 2),
            aniso_log2: bits(w[0], 9, 3),
            compare: bits(w[0], 12, 3),
            reduction: bits(w[0], 29, 2),
            lod_bias: ((wide(w[2], 0, 14) << 18) as i32 >> 18) as i16,
            min_lod: wide(w[1], 0, 12) as u16,
            max_lod: wide(w[1], 12, 12) as u16,
            border: bits(w[3], 30, 2),
            depth: false,
        }
    }

    pub fn lod_bias_f32(&self) -> f32 {
        f32::from(self.lod_bias) / 256.0
    }

    pub fn min_lod_f32(&self) -> f32 {
        f32::from(self.min_lod) / 256.0
    }

    pub fn max_lod_f32(&self) -> f32 {
        f32::from(self.max_lod) / 256.0
    }

    /// The maximum anisotropy ratio (1, 2, 4, 8 or 16).
    pub fn max_anisotropy(&self) -> u32 {
        1 << self.aniso_log2.min(4)
    }
}

/// The element of a typed buffer as the shader decodes it (`buffer_load_format`, MTBUF): the
/// number of components in bits 0-2, the log2 of their bytes in bits 3-4 and their numeric
/// type in bits 5-7 (0 unorm, 1 snorm, 2 uint, 3 sint, 4 float). A log2 of [`PACKED`] is one
/// dword of 10, 10, 10 and 2 bits from bit 0. 0: a format with no decoding (other packed
/// layouts, scaled types), which reads as 0.
pub fn typed_code(components: u32, log2_bytes: u32, numeric: u32) -> u32 {
    components | log2_bytes << 3 | numeric << 5
}

/// The log2 field of the packed 10_10_10_2 element (`R10G10B10A2`).
pub const PACKED: u32 = 3;

/// The bytes of an element of [`typed_code`] (0 for none).
pub fn typed_bytes(code: u32) -> u32 {
    match code >> 3 & 3 {
        PACKED => 4,
        log2 => (code & 7) << log2,
    }
}

/// A format name's tail, `<bits>_<bits>..._<NUMERIC>`, as a [`typed_code`]: components of one
/// width (8, 16 or 32 bits).
fn typed_name(name: &str) -> u32 {
    let mut parts: Vec<&str> = name.split('_').collect();
    let numeric = match parts.pop() {
        Some("UNORM") => 0,
        Some("SNORM") => 1,
        Some("UINT") => 2,
        Some("SINT") => 3,
        Some("FLOAT") => 4,
        _ => return 0,
    };
    // LLVM names the layout from the high bits down
    if parts == ["2", "10", "10", "10"] {
        return typed_code(4, PACKED, numeric);
    }
    let log2 = match parts.first() {
        Some(&"8") => 0,
        Some(&"16") => 1,
        Some(&"32") => 2,
        _ => return 0,
    };
    if parts.len() > 4 || parts.iter().any(|p| *p != parts[0]) {
        return 0;
    }
    typed_code(parts.len() as u32, log2, numeric)
}

/// The [`typed_code`] of a unified RDNA2 buffer format (V# word 3 bits 12-18, the MTBUF
/// format field).
pub fn unified_typed(format: u8) -> u32 {
    match super::gfx10::UFMT.get(usize::from(format)) {
        // value 1, which LLVM does not print
        Some(&"") => typed_code(1, 0, 0),
        Some(name) => typed_name(name.strip_prefix("BUF_FMT_").unwrap_or("")),
        None => 0,
    }
}

/// The bits of V# word 3 that say a typed buffer's element: the unified format field (bits
/// 12-18) of the first unified format with this [`typed_code`] and RESOURCE_LEVEL (bit 24); 0
/// when no unified format decodes to it (a raw view), which the legacy path reads as no
/// decoder as well.
pub fn unified_word3(code: u32) -> u32 {
    if code == 0 {
        return 0;
    }
    (0..128u8)
        .find(|&f| unified_typed(f) == code)
        .map_or(0, |f| u32::from(f) << 12 | 1 << 24)
}

/// Legacy V# DFMT/NFMT field when RESOURCE_LEVEL (word 3 bit 24) is zero.
/// Scaled, alternate SNORM and layouts without a typed decoder remain unsupported.
pub fn legacy_typed(field: u8) -> u32 {
    let numeric = match field & 7 {
        0 => 0,
        1 => 1,
        4 => 2,
        5 => 3,
        7 => 4,
        _ => return 0,
    };
    let (n, log2) = match field >> 3 {
        1 => (1, 0),
        2 => (1, 1),
        3 => (2, 0),
        4 => (1, 2),
        5 => (2, 1),
        9 => (4, PACKED),
        10 => (4, 0),
        11 => (2, 2),
        12 => (4, 1),
        13 => (3, 2),
        14 => (4, 2),
        _ => return 0,
    };
    if (numeric == 4 && log2 != 1 && log2 != 2) || (log2 == 2 && numeric < 2) {
        return 0;
    }
    typed_code(n, log2, numeric)
}

/// RDNA DST_SEL fields corresponding to a D3D12 shader component mapping.
/// Selectors 0/1 are constants; 4..7 select the decoded x/y/z/w components.
pub fn buffer_selectors(mapping: u32) -> u32 {
    (0..4).fold(0, |word, j| {
        let sel = match mapping >> (3 * j) & 7 {
            c @ 0..=3 => c + 4,
            4 => 0,
            5 => 1,
            _ => 0, // reserved
        };
        word | sel << (3 * j)
    })
}

/// The [`typed_code`] of a DXGI format (typed buffer views).
pub fn dxgi_typed(format: u32) -> u32 {
    // (first format of a family, components, log2 bytes)
    const FLOAT: u32 = 4;
    let (n, log2, numeric) = match format {
        2 => (4, 2, FLOAT),
        3 => (4, 2, 2),
        4 => (4, 2, 3),
        6 => (3, 2, FLOAT),
        7 => (3, 2, 2),
        8 => (3, 2, 3),
        10 => (4, 1, FLOAT),
        11 => (4, 1, 0),
        12 => (4, 1, 2),
        13 => (4, 1, 1),
        14 => (4, 1, 3),
        16 => (2, 2, FLOAT),
        24 => (4, PACKED, 0),
        25 => (4, PACKED, 2),
        17 => (2, 2, 2),
        18 => (2, 2, 3),
        28 => (4, 0, 0),
        30 => (4, 0, 2),
        31 => (4, 0, 1),
        32 => (4, 0, 3),
        34 => (2, 1, FLOAT),
        35 => (2, 1, 0),
        36 => (2, 1, 2),
        37 => (2, 1, 1),
        38 => (2, 1, 3),
        41 => (1, 2, FLOAT),
        42 => (1, 2, 2),
        43 => (1, 2, 3),
        49 => (2, 0, 0),
        50 => (2, 0, 2),
        51 => (2, 0, 1),
        52 => (2, 0, 3),
        54 => (1, 1, FLOAT),
        56 => (1, 1, 0),
        57 => (1, 1, 2),
        58 => (1, 1, 1),
        59 => (1, 1, 3),
        61 => (1, 0, 0),
        62 => (1, 0, 2),
        63 => (1, 0, 1),
        64 => (1, 0, 3),
        _ => return 0,
    };
    typed_code(n, log2, numeric)
}

/// A title pointer a compute program keeps in its root constants and loads through. The
/// backend translates it at each dispatch into the root block's `table_base[dword]`, a slot
/// no table uses at a constant's user dword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootPointer {
    /// The user dword holding the pointer (below 32).
    pub dword: u8,
    pub form: PointerForm,
    /// Bytes the program's loads cover from the pointer on.
    pub len: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerForm {
    /// A 64-bit address in `dword` (low) and `dword + 1`.
    Pair,
    /// `(dword << 8) | low`: a 256-byte page number and a byte offset in the page.
    Page(u8),
}

/// A translated stage: the module and the static samplers it declares, `samplers[k]` being
/// set 1, binding k.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Translated {
    /// Loads of the program data clamped at run time.
    pub clamped: u32,
    pub words: Vec<u32>,
    pub samplers: Vec<SamplerDesc>,
    /// The entry reads a texture or a sampler of the bindless set (set 0, binding 0 or 2) or a
    /// static sampler: the draw needs images (chunk 10b).
    pub images: bool,
    /// The entry reads or writes a storage image of the bindless set (set 0, binding 1: a UAV
    /// texture, chunk 10c); `images` is set too.
    pub storage_images: bool,
    /// A raw scalar load or a built buffer has a base that does not trace to user data (an
    /// address read from memory): it reaches the GPU untranslated, so the backend skips the
    /// pipeline.
    pub memory_addresses: bool,
    /// The root-constant pointers the backend must translate before each dispatch.
    pub pointers: Vec<RootPointer>,
    /// Compute logical IDs use subgroup order; the pipeline must require full subgroups of
    /// this width (32 or 64), 0 when it does not.
    pub full_subgroups: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_numeric_fields_match_unified_buffer_formats() {
        for (dfmt, nfmt, unified) in [
            (10, 0, 56),
            (10, 1, 57),
            (10, 4, 60),
            (10, 5, 61),
            (4, 7, 22),
            (9, 0, 50),
            (2, 7, 13),
        ] {
            assert_eq!(legacy_typed(dfmt << 3 | nfmt), unified_typed(unified));
        }
        assert_eq!(legacy_typed(10 << 3 | 7), 0, "8-bit float is not supported");
        assert_eq!(legacy_typed(2 << 3 | 2), 0, "scaled is not supported");
    }

    #[test]
    fn buffer_view_selectors_preserve_constants_and_channel_order() {
        assert_eq!(buffer_selectors(0x1688), 0xfac);
        // (w, 0, x, 1), including alpha references and both constants.
        assert_eq!(
            buffer_selectors(0x1000 | 3 | 4 << 3 | 5 << 9),
            7 | 4 << 6 | 1 << 9
        );
    }

    #[test]
    fn decodes_a_console_compiled_sampler() {
        // the words of a trilinear 4x anisotropic wrap sampler
        let d = SamplerDesc::from_words([0x400, 0x00c0_0000, 0x18f0_0000, 0]);
        assert_eq!(d.address, [0, 0, 0]);
        assert_eq!((d.mag_filter, d.min_filter, d.mip_filter), (3, 3, 2));
        assert_eq!((d.aniso_log2, d.max_anisotropy()), (2, 4));
        assert_eq!((d.min_lod, d.max_lod), (0, 0xc00));
        assert_eq!(d.max_lod_f32(), 12.0);
        assert_eq!((d.lod_bias, d.border, d.reduction), (0, 0, 0));
    }

    #[test]
    fn typed_formats_of_both_numberings_agree() {
        // (unified, DXGI): 8888 unorm, 16_16 snorm, r32 uint, rgb32 float, r16 uint
        for (unified, dxgi, bytes) in [(56, 28, 4), (24, 37, 4), (20, 42, 4), (74, 6, 12)] {
            assert_eq!(unified_typed(unified), dxgi_typed(dxgi), "{unified}");
            assert_eq!(typed_bytes(dxgi_typed(dxgi)), bytes);
        }
        assert_eq!(unified_typed(11), dxgi_typed(57));
        assert_eq!(unified_typed(1), dxgi_typed(61)); // the default format, 8 unorm
                                                      // the packed 10_10_10_2 layout
        assert_eq!(unified_typed(50), dxgi_typed(24));
        assert_eq!(typed_bytes(dxgi_typed(24)), 4);
        // the other packed layouts, scaled, invalid
        for unified in [0, 3, 30, 44, 52, 127] {
            assert_eq!(unified_typed(unified), 0, "{unified}");
        }
        assert_eq!(dxgi_typed(26), 0);
    }

    #[test]
    fn lod_bias_is_signed() {
        let d = SamplerDesc::from_words([0, 0, 0x3f00 | 0x00f0_0000, 0xc000_0000]);
        assert_eq!(d.lod_bias, -256);
        assert_eq!(d.lod_bias_f32(), -1.0);
        assert_eq!(d.border, 3);
        assert_eq!((d.mag_filter, d.min_filter), (3, 3));
    }
}
