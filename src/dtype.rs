//! GGML data types as they appear in GGUF tensor infos.
//!
//! The block/type-size table below was extracted by compiling the `static_assert`
//! size formulas of `ggml-common.h` (llama.cpp upstream) into `sizeof(block_*)`
//! values on 2026-12-30 — not transcribed from documentation. The ggml enum in
//! `ggml.h` remains authoritative; extend [`DType::traits`] as new codes appear.

/// A GGML data type code from a GGUF tensor info.
///
/// Unknown or removed codes are preserved (round-trip through [`DType::code`])
/// but have no size traits: [`DType::byte_len`] returns `None` for them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DType {
    /// Raw `ggml_type` enum value as stored in the file.
    pub code: u32,
}

/// (name, block size in elements, type size in bytes per block) — verified against
/// `sizeof(block_*)` compiled from llama.cpp's `ggml-common.h` (see module docs).
fn traits(code: u32) -> Option<(&'static str, u32, u32)> {
    Some(match code {
        0 => ("f32", 1, 4),
        1 => ("f16", 1, 2),
        2 => ("q4_0", 32, 18),
        3 => ("q4_1", 32, 20),
        6 => ("q5_0", 32, 22),
        7 => ("q5_1", 32, 24),
        8 => ("q8_0", 32, 34),
        9 => ("q8_1", 32, 36),
        10 => ("q2_K", 256, 84),
        11 => ("q3_K", 256, 110),
        12 => ("q4_K", 256, 144),
        13 => ("q5_K", 256, 176),
        14 => ("q6_K", 256, 210),
        15 => ("q8_K", 256, 292),
        16 => ("iq2_xxs", 256, 66),
        17 => ("iq2_xs", 256, 74),
        18 => ("iq3_xxs", 256, 98),
        19 => ("iq1_s", 256, 50),
        20 => ("iq4_nl", 32, 18),
        21 => ("iq3_s", 256, 110),
        22 => ("iq2_s", 256, 82),
        23 => ("iq4_xs", 256, 136),
        24 => ("i8", 1, 1),
        25 => ("i16", 1, 2),
        26 => ("i32", 1, 4),
        27 => ("i64", 1, 8),
        28 => ("f64", 1, 8),
        29 => ("iq1_m", 256, 56),
        30 => ("bf16", 1, 2),
        34 => ("tq1_0", 256, 54),
        35 => ("tq2_0", 256, 66),
        39 => ("mxfp4", 32, 17),
        40 => ("nvfp4", 64, 36),
        41 => ("q1_0", 128, 18),
        42 => ("q2_0", 64, 18),
        // 8-bit float: trivially one byte per element.
        43 => ("f8_e4m3", 1, 1),
        // 4, 5 (q4_2/q4_3), 31-33, 36-38: removed from ggml; unknown here.
        _ => return None,
    })
}

impl DType {
    /// Wrap a raw `ggml_type` code.
    pub fn new(code: u32) -> Self {
        DType { code }
    }
    /// Well-known constructors.
    pub const F32: DType = DType { code: 0 };
    /// f16.
    pub const F16: DType = DType { code: 1 };
    /// bf16.
    pub const BF16: DType = DType { code: 30 };
    /// q4_K.
    pub const Q4_K: DType = DType { code: 12 };
    /// q6_K.
    pub const Q6_K: DType = DType { code: 14 };
    /// mxfp4 (E8M0-scaled 4-bit, gpt-oss family).
    pub const MXFP4: DType = DType { code: 39 };
    /// nvfp4.
    pub const NVFP4: DType = DType { code: 40 };
    /// q8_0.
    pub const Q8_0: DType = DType { code: 8 };

    /// `true` when block/type sizes are known for this code.
    pub fn is_known(self) -> bool {
        traits(self.code).is_some()
    }

    /// ggml type name (e.g. `"q4_K"`), or `None` for unknown codes.
    pub fn name(self) -> Option<&'static str> {
        traits(self.code).map(|t| t.0)
    }

    /// Elements per quantization block (1 for plain types), or `None` if unknown.
    pub fn blck_size(self) -> Option<u32> {
        traits(self.code).map(|t| t.1)
    }

    /// Bytes per block, or `None` if unknown.
    pub fn type_size(self) -> Option<u32> {
        traits(self.code).map(|t| t.2)
    }

    /// Total bytes for `n_elems` of this type: `ceil(n/blck) * type_size`.
    ///
    /// Returns `None` for unknown codes. ggml requires `n_elems` to be a multiple
    /// of the block size for quantized types; the ceil mirrors ggml's own
    /// `ggml_nbytes` behavior for the (invalid but tolerated) remainder case.
    pub fn byte_len(self, n_elems: u64) -> Option<u64> {
        let (blk, sz) = (self.blck_size()? as u64, self.type_size()? as u64);
        Some(n_elems.div_ceil(blk) * sz)
    }
}

impl std::fmt::Display for DType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.name() {
            Some(n) => f.write_str(n),
            None => write!(f, "unknown({})", self.code),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sizes_match_compiled_ggml() {
        // values compiled from ggml-common.h static_asserts on 2026-12-30
        assert_eq!(DType::new(15).byte_len(256), Some(292)); // q8_K
        assert_eq!(DType::new(18).byte_len(256), Some(98)); // iq3_xxs
        assert_eq!(DType::new(21).byte_len(256), Some(110)); // iq3_s
        assert_eq!(DType::new(19).byte_len(256), Some(50)); // iq1_s
        assert_eq!(DType::new(29).byte_len(256), Some(56)); // iq1_m
        assert_eq!(DType::new(40).byte_len(64), Some(36)); // nvfp4: 4 UE4M3 + 32 nibbles
        assert_eq!(DType::new(39).byte_len(32), Some(17)); // mxfp4
        assert_eq!(DType::MXFP4.code, 39);
        assert_eq!(DType::NVFP4.code, 40);
        assert_eq!(DType::Q8_0.code, 8);
        assert_eq!(DType::Q6_K.code, 14);
        assert_eq!(DType::Q4_K.byte_len(256), Some(144));
        assert_eq!(DType::Q6_K.byte_len(512), Some(420)); // 2 blocks
        assert_eq!(DType::BF16.byte_len(7), Some(14));
        assert_eq!(DType::new(41).byte_len(128), Some(18)); // q1_0: block 128
        assert_eq!(DType::new(42).byte_len(64), Some(18)); // q2_0: block 64
                                                           // quantized with non-multiple elems uses ceil, like ggml_nbytes
        assert_eq!(DType::Q4_K.byte_len(257), Some(288));
    }
    #[test]
    fn unknown_codes() {
        assert!(!DType::new(4).is_known()); // removed q4_2
        assert!(DType::new(99).byte_len(10).is_none());
        assert_eq!(DType::new(99).to_string(), "unknown(99)");
    }
}
