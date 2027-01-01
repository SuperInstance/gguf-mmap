//! The GGUF reader: header, metadata, tensor directory, tensor data.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::dtype::DType;
use crate::tensor::TensorInfo;
use crate::value::Value;

/// Crate-wide result alias.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can go wrong while reading or patching a GGUF file.
#[derive(Debug)]
pub enum Error {
    /// Underlying I/O error.
    Io(std::io::Error),
    /// First four bytes were not `GGUF` (nor the big-endian mirror).
    BadMagic([u8; 4]),
    /// File is big-endian (`FGUG` as stored); this reader is little-endian only.
    BigEndian,
    /// GGUF version this reader does not handle (only 2 and 3).
    UnsupportedVersion(u32),
    /// File ended mid-structure.
    Truncated,
    /// A length/count field exceeds this reader's sanity caps.
    TooLarge(&'static str, u64),
    /// BOOL byte was not 0 or 1.
    InvalidBool(u8),
    /// Metadata value type code outside 0..=12.
    UnknownValueType(u32),
    /// Array nested deeper than [`MAX_ARRAY_DEPTH`].
    ArrayNesting(u32),
    /// A string was not valid UTF-8.
    Utf8,
    /// `general.alignment` was zero, absurd, or not a multiple of 4.
    InvalidAlignment(u64),
    /// Tensor `n_dimensions` exceeded [`MAX_DIMS`].
    BadDims(u32),
    /// Tensor byte length requested for a dtype code with no size table entry.
    DTypeUnknown(u32),
    /// Tensor data would lie outside the file.
    OutOfBounds {
        /// Name of the offending tensor.
        tensor: String,
        /// Bytes the tensor needs at its offset.
        need: u64,
        /// Bytes actually available from that offset to EOF.
        have: u64,
    },
    /// Typed read requested on the wrong dtype.
    WrongDType {
        /// Dtype the reader call requires (e.g. `"f32"`).
        expected: &'static str,
        /// Dtype the tensor actually has.
        found: DType,
    },
    /// Undo/verify found bytes that do not match the journal's recorded digest.
    PatchVerify {
        /// Absolute file offset where verification failed.
        offset: u64,
        /// Digest the journal expected.
        want: String,
        /// Digest actually found.
        got: String,
    },
    /// A metadata array mixes wire types; GGUF arrays are homogeneous, so the
    /// writer refuses to encode one.
    HeterogeneousArray,
    /// A metadata key or tensor name appears twice (writer/repack input).
    DuplicateKey(String),
    /// A tensor's supplied data length does not match its dims/dtype.
    BadTensorData {
        /// Offending tensor name.
        tensor: String,
        /// Bytes required by dims x dtype.
        need: u64,
        /// Bytes actually supplied.
        have: u64,
    },
}

/// Deepest array nesting accepted inside metadata values.
pub const MAX_ARRAY_DEPTH: u32 = 32;
/// Most dimensions accepted per tensor (spec says 4 today; headroom is cheap).
pub const MAX_DIMS: u32 = 8;
/// Longest metadata key accepted (spec: 65535).
const MAX_KEY_LEN: u64 = 65535;
/// Longest string value accepted.
const MAX_STR_LEN: u64 = 16 << 20;
/// Longest tensor name accepted (spec: 64; some ecosystem files exceed it).
const MAX_TENSOR_NAME: u64 = 1024;
/// Most array elements accepted in one metadata array.
const MAX_ARRAY_LEN: u64 = 16 << 20;
/// Most tensors / KV pairs accepted.
const MAX_COUNT: u64 = 4 << 20;

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io: {e}"),
            Error::BadMagic(m) => write!(f, "bad magic {m:02x?} (not GGUF)"),
            Error::BigEndian => write!(f, "big-endian GGUF is not supported by this reader"),
            Error::UnsupportedVersion(v) => write!(
                f,
                "unsupported GGUF version {v} (this reader handles 2 and 3)"
            ),
            Error::Truncated => write!(f, "file ended mid-structure"),
            Error::TooLarge(what, n) => write!(f, "{what} too large: {n}"),
            Error::InvalidBool(b) => write!(f, "invalid bool byte {b:#04x} (must be 0 or 1)"),
            Error::UnknownValueType(t) => write!(f, "unknown metadata value type {t}"),
            Error::ArrayNesting(d) => write!(f, "array nesting deeper than {d}"),
            Error::Utf8 => write!(f, "string is not valid UTF-8"),
            Error::InvalidAlignment(a) => write!(f, "invalid general.alignment {a}"),
            Error::BadDims(n) => write!(f, "tensor has {n} dimensions (max {MAX_DIMS})"),
            Error::DTypeUnknown(c) => write!(f, "no size table entry for ggml_type {c}"),
            Error::OutOfBounds { tensor, need, have } => {
                write!(
                    f,
                    "tensor {tensor}: needs {need} bytes at its offset but file has {have}"
                )
            }
            Error::WrongDType { expected, found } => {
                write!(f, "expected dtype {expected}, found {found}")
            }
            Error::PatchVerify { offset, want, got } => {
                write!(f, "patch verify failed at file offset {offset}: journal says {want}, file is {got}")
            }
            Error::HeterogeneousArray => write!(
                f,
                "cannot encode a heterogeneous GGUF array (wire format requires one element type)"
            ),
            Error::DuplicateKey(k) => write!(f, "duplicate key/name {k}"),
            Error::BadTensorData { tensor, need, have } => {
                write!(
                    f,
                    "tensor {tensor}: data is {have} bytes but dims/dtype require {need}"
                )
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// An open GGUF file: parsed header, metadata and tensor directory, plus random
/// access to tensor data.
///
/// Parsing is streaming and bounded: nothing loads tensor data until you ask for
/// a specific tensor, so opening a 100 GB file costs one pass over the header.
pub struct GgufFile {
    file: File,
    path: Option<std::path::PathBuf>,
    version: u32,
    alignment: u64,
    data_start: u64,
    file_size: u64,
    metadata: Vec<(String, Value)>,
    meta_index: BTreeMap<String, usize>,
    tensors: Vec<TensorInfo>,
}

impl GgufFile {
    /// Open and parse `path` (read-only handle; patching will fail with an I/O
    /// error — use [`GgufFile::open_rw`] when you intend to patch).
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let p = path.as_ref().to_path_buf();
        let file = File::open(&p)?;
        let mut g = Self::from_file(file)?;
        g.path = Some(p);
        Ok(g)
    }

    /// Open and parse `path` with a read-write handle, as required by
    /// [`crate::Journal::patch`] and [`crate::proc::live_patch`].
    pub fn open_rw<P: AsRef<Path>>(path: P) -> Result<Self> {
        let p = path.as_ref().to_path_buf();
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&p)?;
        let mut g = Self::from_file(file)?;
        g.path = Some(p);
        Ok(g)
    }

    /// Parse an already-open file (takes ownership; the file is rewound first).
    pub fn from_file(mut file: File) -> Result<Self> {
        file.seek(SeekFrom::Start(0))?;
        let file_size = file.seek(SeekFrom::End(0))?;
        file.seek(SeekFrom::Start(0))?;
        let mut r = BufReader::new(file);

        // --- magic / version / counts ---
        let mut magic = [0u8; 4];
        read_exact_or_trunc(&mut r, &mut magic)?;
        if &magic == b"FGUG" {
            return Err(Error::BigEndian);
        }
        if &magic != b"GGUF" {
            return Err(Error::BadMagic(magic));
        }
        let version = u32_le(&mut r)?;
        if !(2..=3).contains(&version) {
            return Err(Error::UnsupportedVersion(version));
        }
        let tensor_count = u64_le(&mut r)?;
        let kv_count = u64_le(&mut r)?;
        if tensor_count > MAX_COUNT {
            return Err(Error::TooLarge("tensor_count", tensor_count));
        }
        if kv_count > MAX_COUNT {
            return Err(Error::TooLarge("metadata_kv_count", kv_count));
        }

        // --- metadata ---
        let mut metadata: Vec<(String, Value)> = Vec::with_capacity(kv_count.min(4096) as usize);
        for _ in 0..kv_count {
            let key = read_string(&mut r, MAX_KEY_LEN)?;
            let value = read_value(&mut r, 0)?;
            metadata.push((key, value));
        }
        let mut meta_index = BTreeMap::new();
        for (i, (k, _)) in metadata.iter().enumerate() {
            meta_index.entry(k.clone()).or_insert(i);
        }

        // --- alignment (from metadata, default 32) ---
        let alignment = match meta_index.get("general.alignment") {
            Some(i) => match &metadata[*i].1 {
                v @ (Value::U8(_) | Value::U16(_) | Value::U32(_) | Value::U64(_)) => {
                    v.as_u64().unwrap()
                }
                _ => return Err(Error::InvalidAlignment(0)),
            },
            None => 32,
        };
        if alignment == 0 || alignment > (1 << 20) || alignment % 4 != 0 {
            return Err(Error::InvalidAlignment(alignment));
        }

        // --- tensor infos ---
        let mut tensors = Vec::with_capacity(tensor_count.min(65536) as usize);
        for _ in 0..tensor_count {
            let name = read_string(&mut r, MAX_TENSOR_NAME)?;
            let n_dims = u32_le(&mut r)?;
            if n_dims > MAX_DIMS {
                return Err(Error::BadDims(n_dims));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(u64_le(&mut r)?);
            }
            let dtype = DType::new(u32_le(&mut r)?);
            let offset = u64_le(&mut r)?;
            tensors.push(TensorInfo {
                name,
                dims,
                dtype,
                offset,
            });
        }

        let pos = r.stream_position()?;
        // Keep the manual ceil: `pos + alignment - 1` overflowing u64 is part of
        // the existing semantics (debug: panic; release: wrap), whereas
        // `pos.div_ceil(alignment)` never overflows. Switching would change
        // behavior at u64 extremes; on the non-overflow domain the two forms
        // are provably equal (round-2 proof harness, scratch).
        #[allow(clippy::manual_div_ceil)]
        let data_start = (pos + alignment - 1) / alignment * alignment;
        let file = r.into_inner();
        Ok(GgufFile {
            file,
            path: None,
            version,
            alignment,
            data_start,
            file_size,
            metadata,
            meta_index,
            tensors,
        })
    }

    /// The filesystem path this file was opened from, when it was opened via
    /// [`GgufFile::open`] / [`GgufFile::open_rw`] (`None` for [`GgufFile::from_file`]).
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Format version (2 or 3).
    pub fn version(&self) -> u32 {
        self.version
    }
    /// `general.alignment` in effect (default 32 when absent).
    pub fn alignment(&self) -> u64 {
        self.alignment
    }
    /// Absolute file offset where the tensor-data section begins.
    pub fn data_start(&self) -> u64 {
        self.data_start
    }
    /// Total file size in bytes.
    pub fn file_size(&self) -> u64 {
        self.file_size
    }
    /// Number of tensors in the directory.
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }
    /// The tensor directory.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    /// Look up a tensor by exact name (first match).
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
    /// All metadata pairs, in file order.
    pub fn metadata(&self) -> &[(String, Value)] {
        &self.metadata
    }
    /// Look up one metadata value by key.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta_index.get(key).map(|i| &self.metadata[*i].1)
    }
    /// `general.architecture`, when present.
    pub fn architecture(&self) -> Option<&str> {
        self.get("general.architecture").and_then(Value::as_str)
    }
    /// `general.name`, when present.
    pub fn general_name(&self) -> Option<&str> {
        self.get("general.name").and_then(Value::as_str)
    }
    /// `general.file_type`, when present (quantization label like 15 = Q4_K_M).
    pub fn file_type(&self) -> Option<u64> {
        self.get("general.file_type").and_then(Value::as_u64)
    }

    /// Absolute file offset of a tensor's data.
    pub fn tensor_abs_offset(&self, t: &TensorInfo) -> u64 {
        self.data_start + t.offset
    }

    /// Read a tensor's raw bytes.
    pub fn read_tensor_bytes(&self, t: &TensorInfo) -> Result<Vec<u8>> {
        let len = t.byte_len().ok_or(Error::DTypeUnknown(t.dtype.code))?;
        let abs = self.tensor_abs_offset(t);
        let have = self.file_size.saturating_sub(abs);
        if len > have {
            return Err(Error::OutOfBounds {
                tensor: t.name.clone(),
                need: len,
                have,
            });
        }
        let mut buf = vec![0u8; len as usize];
        self.read_at(abs, &mut buf)?;
        Ok(buf)
    }

    /// Read a chunk of a tensor's raw bytes: `len` bytes starting
    /// `offset_in_tensor` bytes into the tensor data.
    ///
    /// Enables streaming comparison/analysis of tensors far larger than RAM
    /// (a 30B-model embedding tensor is multiple GB). Bounds are checked
    /// against the tensor's own extent and the file size.
    pub fn read_tensor_chunk(
        &self,
        t: &TensorInfo,
        offset_in_tensor: u64,
        len: usize,
    ) -> Result<Vec<u8>> {
        let tlen = t.byte_len().ok_or(Error::DTypeUnknown(t.dtype.code))?;
        if offset_in_tensor.saturating_add(len as u64) > tlen {
            return Err(Error::OutOfBounds {
                tensor: t.name.clone(),
                need: offset_in_tensor + len as u64,
                have: tlen,
            });
        }
        let abs = self.tensor_abs_offset(t) + offset_in_tensor;
        let mut buf = vec![0u8; len];
        self.read_at(abs, &mut buf)?;
        Ok(buf)
    }

    /// Read `len` raw bytes at absolute file offset `abs_offset`.
    ///
    /// Public bounded wrapper over the internal `read_at` (used by
    /// `read_tensor_chunk`/`validate`). Bounds-checked against [`file_size`]:
    /// returns [`Error::OutOfBounds`] when the range would exceed it. Built
    /// for whole-file streaming digests and journal-offset peeks.
    ///
    /// [`file_size`]: GgufFile::file_size
    pub fn read_bytes(&self, abs_offset: u64, len: usize) -> Result<Vec<u8>> {
        let have = self.file_size.saturating_sub(abs_offset);
        if abs_offset > self.file_size || len as u64 > have {
            return Err(Error::OutOfBounds {
                tensor: format!("@{abs_offset}"),
                need: len as u64,
                have,
            });
        }
        let mut buf = vec![0u8; len];
        self.read_at(abs_offset, &mut buf)?;
        Ok(buf)
    }

    /// Read an F32 tensor as `Vec<f32>`.
    pub fn read_tensor_f32(&self, t: &TensorInfo) -> Result<Vec<f32>> {
        if t.dtype != DType::F32 {
            return Err(Error::WrongDType {
                expected: "f32",
                found: t.dtype,
            });
        }
        let b = self.read_tensor_bytes(t)?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Read an F16 tensor, widened to `Vec<f32>`.
    pub fn read_tensor_f16_as_f32(&self, t: &TensorInfo) -> Result<Vec<f32>> {
        if t.dtype != DType::F16 {
            return Err(Error::WrongDType {
                expected: "f16",
                found: t.dtype,
            });
        }
        let b = self.read_tensor_bytes(t)?;
        Ok(b.chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect())
    }

    /// Read a BF16 tensor, widened to `Vec<f32>`.
    pub fn read_tensor_bf16_as_f32(&self, t: &TensorInfo) -> Result<Vec<f32>> {
        if t.dtype != DType::BF16 {
            return Err(Error::WrongDType {
                expected: "bf16",
                found: t.dtype,
            });
        }
        let b = self.read_tensor_bytes(t)?;
        Ok(b.chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect())
    }

    /// Check every tensor's extent against the file size and offset alignment.
    ///
    /// Returns warnings (spec deviations that still read fine, e.g. an offset not
    /// a multiple of the alignment). Hard errors (data outside the file) come
    /// back as `Err`. Cheap: no tensor bytes are read.
    pub fn validate(&self) -> Result<Vec<String>> {
        let mut warns = Vec::new();
        for t in &self.tensors {
            let Some(len) = t.byte_len() else {
                warns.push(format!(
                    "{}: unknown dtype {} (extent unchecked)",
                    t.name, t.dtype.code
                ));
                continue;
            };
            let abs = self.tensor_abs_offset(t);
            let have = self.file_size.saturating_sub(abs);
            if len > have {
                return Err(Error::OutOfBounds {
                    tensor: t.name.clone(),
                    need: len,
                    have,
                });
            }
            if t.offset % self.alignment != 0 {
                warns.push(format!(
                    "{}: offset {} not a multiple of alignment {}",
                    t.name, t.offset, self.alignment
                ));
            }
        }
        Ok(warns)
    }

    /// Borrow the underlying file handle (used by the patch journal).
    pub(crate) fn file(&self) -> &File {
        &self.file
    }

    fn read_at(&self, abs: u64, buf: &mut [u8]) -> Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let mut off = 0usize;
            while off < buf.len() {
                let n = self.file.read_at(&mut buf[off..], abs + off as u64)?;
                if n == 0 {
                    return Err(Error::Truncated);
                }
                off += n;
            }
        }
        #[cfg(not(unix))]
        {
            let mut f = self.file.try_clone()?;
            f.seek(SeekFrom::Start(abs))?;
            f.read_exact(buf).map_err(|_| Error::Truncated)?;
        }
        Ok(())
    }

    pub(crate) fn write_at(&self, abs: u64, buf: &[u8]) -> Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let mut off = 0usize;
            while off < buf.len() {
                let n = self.file.write_at(&buf[off..], abs + off as u64)?;
                if n == 0 {
                    return Err(Error::Io(std::io::Error::new(
                        std::io::ErrorKind::WriteZero,
                        "write_at",
                    )));
                }
                off += n;
            }
        }
        #[cfg(not(unix))]
        {
            let mut f = self.file.try_clone()?;
            f.seek(SeekFrom::Start(abs))?;
            f.write_all(buf)?;
        }
        Ok(())
    }
}

// --- little helpers -------------------------------------------------------

fn read_exact_or_trunc<R: Read>(r: &mut R, b: &mut [u8]) -> Result<()> {
    r.read_exact(b).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::Truncated
        } else {
            Error::Io(e)
        }
    })
}
fn u32_le<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    read_exact_or_trunc(r, &mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn u64_le<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    read_exact_or_trunc(r, &mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_string<R: Read>(r: &mut R, max_len: u64) -> Result<String> {
    let len = u64_le(r)?;
    if len > max_len {
        return Err(Error::TooLarge("string", len));
    }
    let mut b = vec![0u8; len as usize];
    read_exact_or_trunc(r, &mut b)?;
    String::from_utf8(b).map_err(|_| Error::Utf8)
}
/// Read one value whose wire type `t` is already known (no type prefix).
///
/// GGUF array encoding: `type=9, elem_type: u32, len: u64, then len BARE values
/// of elem_type`. Only nested arrays (elem_type = 9) carry their own
/// elem_type+len header per element. This split (typed reader vs value reader)
/// mirrors that exactly — a first version re-read a type per element and real
/// files (Qwen3) rejected it as `UnknownValueType(553648128)`.
fn read_typed<R: Read>(r: &mut R, t: u32, depth: u32) -> Result<Value> {
    if depth > MAX_ARRAY_DEPTH {
        return Err(Error::ArrayNesting(depth));
    }
    Ok(match t {
        0 => Value::U8({
            let mut b = [0u8; 1];
            read_exact_or_trunc(r, &mut b)?;
            b[0]
        }),
        1 => Value::I8({
            let mut b = [0u8; 1];
            read_exact_or_trunc(r, &mut b)?;
            b[0] as i8
        }),
        2 => Value::U16({
            let mut b = [0u8; 2];
            read_exact_or_trunc(r, &mut b)?;
            u16::from_le_bytes(b)
        }),
        3 => Value::I16({
            let mut b = [0u8; 2];
            read_exact_or_trunc(r, &mut b)?;
            i16::from_le_bytes(b)
        }),
        4 => Value::U32(u32_le(r)?),
        5 => Value::I32(u32_le(r)? as i32),
        6 => Value::F32(f32::from_bits(u32_le(r)?)),
        7 => {
            let mut b = [0u8; 1];
            read_exact_or_trunc(r, &mut b)?;
            match b[0] {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                x => return Err(Error::InvalidBool(x)),
            }
        }
        8 => Value::Str(read_string(r, MAX_STR_LEN)?),
        9 => {
            let elem_type = u32_le(r)?;
            let len = u64_le(r)?;
            if len > MAX_ARRAY_LEN {
                return Err(Error::TooLarge("array", len));
            }
            let mut v = Vec::with_capacity(len.min(4096) as usize);
            for _ in 0..len {
                v.push(read_typed(r, elem_type, depth + 1)?);
            }
            Value::Array(v)
        }
        10 => Value::U64(u64_le(r)?),
        11 => Value::I64(u64_le(r)? as i64),
        12 => Value::F64(f64::from_bits(u64_le(r)?)),
        x => return Err(Error::UnknownValueType(x)),
    })
}

fn read_value<R: Read>(r: &mut R, depth: u32) -> Result<Value> {
    let t = u32_le(r)?;
    read_typed(r, t, depth)
}

// --- half/bfloat16 conversions -------------------------------------------

/// Widen an IEEE binary16 (GGUF `f16`) to `f32`. Exact.
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            // subnormal: normalize so the implicit bit lands at 0x400
            let mut e2: i32 = 127 - 15 + 1;
            let mut mm = m;
            while mm & 0x400 == 0 {
                mm <<= 1;
                e2 -= 1;
            }
            (s << 31) | ((e2 as u32) << 23) | ((mm & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xff << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// Widen a bfloat16 (GGUF `bf16`) to `f32`. Exact (bf16 is a truncated f32).
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Narrow an `f32` to IEEE binary16 bits: nearest, ties away from zero,
/// overflow to ±inf, underflow below 2^-25 to ±0 (subnormals supported).
///
/// Convenience for building patch payloads; note the tie rule differs from
/// round-half-even (documented, tested exhaustively against [`f16_to_f32`]).
pub fn f32_to_f16(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7e00;
    }
    let s: u16 = if v.is_sign_negative() { 0x8000 } else { 0 };
    let a = v.abs();
    if a == 0.0 {
        return s; // ±0 preserves sign
    }
    if a.is_infinite() || a >= 65520.0 {
        return s | 0x7c00;
    }
    if a < 2.0f32.powi(-25) {
        return s;
    }
    if a < 2.0f32.powi(-14) {
        let m = (a * 16777216.0).round() as u32; // 2^24
        return s | ((m as u16) & 0x3ff);
    }
    let e = a.log2().floor() as i32;
    let mant = a * 2.0f32.powi(-e); // [1, 2)
    let mut m10 = ((mant - 1.0) * 1024.0).round() as i32;
    let mut ee = e;
    if m10 == 1024 {
        m10 = 0;
        ee += 1;
    }
    if ee > 15 {
        return s | 0x7c00;
    }
    s | ((((ee + 15) as u16) << 10) | (m10 as u16))
}
