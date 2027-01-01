//! The GGUF writer: value encoding plus a fixture/document writer.
//!
//! Two public surfaces live here:
//!
//! * [`write_gguf`] — write a complete synthetic GGUF file from a [`GgufSpec`]
//!   (metadata + tensors with their data). This is the family's **fixture
//!   writer**: moe-scan and friends hand-roll GGUF bytes today; they can now
//!   build exact-expectation test files through the same encoder the reader
//!   validates, so writer/reader invariant divergence is impossible by
//!   construction (the reason the writer lives in the reader crate).
//! * [`encode_value`] — the wire encoder for all 13 GGUF metadata value types,
//!   mirroring the reader's typed decoder exactly (arrays: one `elem_type`
//!   header + bare elements; heterogeneous arrays are rejected).
//!
//! Layout written (v2/v3, little-endian): magic, version, tensor_count(u64),
//! kv_count(u64), KV section, tensor-info section, zero padding to
//! `general.alignment` (default 32), tensor data. Each tensor's data offset
//! is itself aligned to the alignment value (zero-padded between tensors) —
//! stricter than llama.cpp's sequential packing, and exactly what
//! [`crate::GgufFile::validate`] wants to see.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::dtype::DType;
use crate::reader::{Error, Result};
use crate::value::Value;

/// One tensor for [`GgufSpec`]: directory entry plus its data bytes.
#[derive(Clone, Debug)]
pub struct SpecTensor {
    /// Tensor name.
    pub name: String,
    /// Dimensions (ggml order, row dim first).
    pub dims: Vec<u64>,
    /// Element data type (must be known — see [`DType::is_known`]).
    pub dtype: DType,
    /// Raw data bytes; length must equal `dtype.byte_len(product(dims))`.
    pub data: Vec<u8>,
}

/// A complete GGUF document to write.
#[derive(Clone, Debug)]
pub struct GgufSpec {
    /// Format version to stamp (2 or 3; default 3).
    pub version: u32,
    /// `general.alignment`: when `Some`, the key is added/overridden in the
    /// metadata and used for padding; when `None`, no key is written and the
    /// spec default 32 is used for padding.
    pub alignment: Option<u64>,
    /// Metadata pairs in file order (keys must be unique).
    pub metadata: Vec<(String, Value)>,
    /// Tensors in file order (names must be unique).
    pub tensors: Vec<SpecTensor>,
}

impl Default for GgufSpec {
    fn default() -> Self {
        GgufSpec {
            version: 3,
            alignment: None,
            metadata: Vec::new(),
            tensors: Vec::new(),
        }
    }
}

/// Encode one metadata value (type prefix + payload) in GGUF wire format.
///
/// Arrays must be homogeneous (all elements share one wire type code); the
/// empty array is written with element type 0 (UINT8) and length 0. Any other
/// shape returns [`Error::HeterogeneousArray`].
pub fn encode_value(v: &Value, out: &mut Vec<u8>) -> Result<()> {
    out.extend_from_slice(&v.type_code().to_le_bytes());
    encode_typed(v, out)
}

fn encode_typed(v: &Value, out: &mut Vec<u8>) -> Result<()> {
    match v {
        Value::U8(x) => out.push(*x),
        Value::I8(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F32(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
        Value::F64(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
        Value::Bool(b) => out.push(if *b { 1 } else { 0 }),
        Value::Str(s) => encode_string(s, out),
        Value::Array(a) => {
            let elem = match a.first() {
                Some(v0) => v0.type_code(),
                None => 0,
            };
            if a.iter().any(|v| v.type_code() != elem) {
                return Err(Error::HeterogeneousArray);
            }
            out.extend_from_slice(&elem.to_le_bytes());
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for v in a {
                encode_typed(v, out)?;
            }
        }
    }
    Ok(())
}

pub(crate) fn encode_string(s: &str, out: &mut Vec<u8>) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Validate a spec and write it to `path` as a complete GGUF file.
///
/// Errors before writing anything when: version is not 2 or 3, alignment is
/// invalid (see the reader's rules: nonzero, <= 1<<20, multiple of 4), keys or
/// tensor names are duplicated, a dtype is unknown, or a tensor's data length
/// does not match its declared dims/dtype.
pub fn write_gguf<P: AsRef<Path>>(path: P, spec: &GgufSpec) -> Result<()> {
    if !(2..=3).contains(&spec.version) {
        return Err(Error::UnsupportedVersion(spec.version));
    }
    let alignment = match spec.alignment {
        Some(a) => {
            if a == 0 || a > (1 << 20) || a % 4 != 0 {
                return Err(Error::InvalidAlignment(a));
            }
            a
        }
        None => 32,
    };
    // metadata with alignment key applied
    let mut meta: Vec<(String, Value)> = spec
        .metadata
        .iter()
        .filter(|(k, _)| !(spec.alignment.is_some() && k == "general.alignment"))
        .cloned()
        .collect();
    if spec.alignment.is_some() {
        meta.push(("general.alignment".into(), Value::U32(alignment as u32)));
    }
    let mut seen_keys = std::collections::BTreeSet::new();
    for (k, _) in &meta {
        if !seen_keys.insert(k.clone()) {
            return Err(Error::DuplicateKey(k.clone()));
        }
    }
    let mut seen_names = std::collections::BTreeSet::new();
    for t in &spec.tensors {
        if !seen_names.insert(t.name.clone()) {
            return Err(Error::DuplicateKey(t.name.clone()));
        }
        let need = t
            .dtype
            .byte_len(t.dims.iter().product())
            .ok_or(Error::DTypeUnknown(t.dtype.code))?;
        if need != t.data.len() as u64 {
            return Err(Error::BadTensorData {
                tensor: t.name.clone(),
                need,
                have: t.data.len() as u64,
            });
        }
    }

    // --- header + KV + tensor-info section into one buffer ---
    let mut head: Vec<u8> = Vec::new();
    head.extend_from_slice(b"GGUF");
    head.extend_from_slice(&spec.version.to_le_bytes());
    head.extend_from_slice(&(spec.tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (k, v) in &meta {
        encode_string(k, &mut head);
        encode_value(v, &mut head)?;
    }
    // tensor infos with aligned offsets
    let mut off = 0u64;
    let mut offsets = Vec::with_capacity(spec.tensors.len());
    for t in &spec.tensors {
        encode_string(&t.name, &mut head);
        head.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&t.dtype.code.to_le_bytes());
        head.extend_from_slice(&off.to_le_bytes());
        offsets.push(off);
        let len = t.data.len() as u64;
        // Keep the manual ceil: `off + len + alignment - 1` overflowing u64 is
        // part of the existing semantics (debug: panic; release: wrap), whereas
        // `(off + len).div_ceil(alignment)` never overflows at the `+ alignment
        // - 1` step. Switching would change behavior at u64 extremes; on the
        // non-overflow domain the two forms are provably equal (round-2 proof
        // harness, scratch).
        #[allow(clippy::manual_div_ceil)]
        {
            off = (off + len + alignment - 1) / alignment * alignment;
        }
    }
    while (head.len() as u64) % alignment != 0 {
        head.push(0);
    }

    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(&head)?;
    for (i, t) in spec.tensors.iter().enumerate() {
        w.write_all(&t.data)?;
        let end = offsets[i] + t.data.len() as u64;
        let pad = end.next_multiple_of(alignment) - end;
        if pad > 0 && i + 1 < spec.tensors.len() {
            w.write_all(&vec![0u8; pad as usize])?;
        }
    }
    w.flush()?;
    w.into_inner()
        .map_err(|e| Error::Io(e.into_error()))?
        .sync_all()?;
    Ok(())
}
