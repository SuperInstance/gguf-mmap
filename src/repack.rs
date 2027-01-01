//! GGUF repack: rewrite the container (tensor table, offsets, metadata) into a
//! new valid file, with a mandatory reopen-validate gate.
//!
//! This is the writer primitive the model-surgery lane needs (see the fleet's
//! expert-extractor design): structural operations — remove tensors, replace
//! tensor data, update metadata — all reduce to "rewrite the tensor-info
//! section, restream the data section, keep the metadata consistent". The
//! writer lives **inside the reader crate** on purpose: alignment padding, the
//! dtype size table and the 13 KV value types are invariants the reader already
//! encodes, and reader/writer divergence would be a silent-corruption class.
//!
//! Every repack ends with the **reopen-validate gate**: the output is reopened
//! with [`GgufFile`], the tensor directory is re-parsed and compared to the
//! intended table, every tensor's extent is checked against the file size, and
//! N tensors (default 3, deterministic pseudo-random choice seeded from the
//! output digest; [`RepackOptions::spot_digests`] = `usize::MAX` checks all)
//! are fully re-digested against the [`RepackReport`]. No repack API returns
//! `Ok` without passing this gate — failures come back as
//! [`RepackError::Verification`] carrying the (verified=false) report.

use std::collections::BTreeSet;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::reader::{Error, GgufFile};
use crate::sha256::Sha256;
use crate::tensor::TensorInfo;
use crate::value::Value;
use crate::writer::encode_string;

/// Where a repacked tensor's data comes from.
#[derive(Clone)]
pub enum TensorSource<'a> {
    /// Raw bytes; length must equal the declared tensor's `byte_len()`.
    Bytes(Vec<u8>),
    /// Stream-copied from another open GGUF's tensor (bounded chunk reads;
    /// the source tensor's byte length must equal the target's).
    FromTensor {
        /// Source file to stream from (bounded chunk reads).
        file: &'a GgufFile,
        /// Source tensor within that file.
        tensor: TensorInfo,
    },
}

/// The edit list for [`GgufFile::repack`]. All names refer to the input file's
/// tensor table; unknown names are hard errors, never silent no-ops.
#[derive(Clone, Default)]
pub struct RepackEdits<'a> {
    /// Tensors to drop from the output (data not copied).
    pub remove_tensors: Vec<String>,
    /// Tensors whose data is replaced (directory entry — dims/dtype — kept).
    pub replace_tensors: Vec<(String, TensorSource<'a>)>,
    /// Tensors to rename. Container-level this is trivially safe (name string
    /// in the tensor-info section only; data untouched) and uniqueness is
    /// enforced; note that renaming a tensor llama.cpp recognizes *by name*
    /// will change whether the file loads — semantic safety is the caller's
    /// responsibility.
    pub rename_tensors: Vec<(String, String)>,
    /// Metadata keys to update (existing position kept) or add (appended).
    pub set_metadata: Vec<(String, Value)>,
    /// Metadata keys to drop.
    pub remove_metadata: Vec<String>,
}

impl std::fmt::Debug for TensorSource<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TensorSource::Bytes(b) => write!(f, "Bytes({} B)", b.len()),
            TensorSource::FromTensor { tensor, .. } => write!(f, "FromTensor({})", tensor.name),
        }
    }
}

impl std::fmt::Debug for RepackEdits<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RepackEdits")
            .field("remove_tensors", &self.remove_tensors)
            .field(
                "replace_tensors",
                &self
                    .replace_tensors
                    .iter()
                    .map(|(n, s)| (n, format!("{s:?}")))
                    .collect::<Vec<_>>(),
            )
            .field("rename_tensors", &self.rename_tensors)
            .field(
                "set_metadata",
                &self.set_metadata.iter().map(|(k, _)| k).collect::<Vec<_>>(),
            )
            .field("remove_metadata", &self.remove_metadata)
            .finish()
    }
}

/// Knobs for the verification gate.
#[derive(Clone, Copy, Debug)]
pub struct RepackOptions {
    /// How many output tensors to fully re-digest after writing (deterministic
    /// pseudo-random selection seeded from the output sha256). Default 3;
    /// `usize::MAX` digests every tensor.
    pub spot_digests: usize,
}

impl Default for RepackOptions {
    fn default() -> Self {
        RepackOptions { spot_digests: 3 }
    }
}

/// Per-tensor entry of a [`RepackReport`].
#[derive(Clone, Debug)]
pub struct RepackTensorDigest {
    /// Final tensor name.
    pub name: String,
    /// Dimensions.
    pub dims: Vec<u64>,
    /// Raw ggml type code.
    pub dtype_code: u32,
    /// Data offset relative to the data-section start (aligned).
    pub offset: u64,
    /// Data length in bytes.
    pub byte_len: u64,
    /// SHA-256 of the tensor's data bytes as written.
    pub sha256: String,
}

/// Manifest of one repack operation (JSON: `gguf-repack/v1`).
#[derive(Clone, Debug)]
pub struct RepackReport {
    /// Input file path (None when the input was opened from a handle).
    pub input_path: Option<PathBuf>,
    /// Output file path (final, after the gate renamed the `.part` file).
    pub output_path: PathBuf,
    /// GGUF version stamped into the output (input's version by default).
    pub version: u32,
    /// `general.alignment` honored in the output.
    pub alignment: u64,
    /// Tensor count in the output.
    pub tensor_count: usize,
    /// KV count in the output.
    pub kv_count: usize,
    /// Absolute offset where output tensor data starts.
    pub data_start: u64,
    /// Output file size in bytes.
    pub file_size: u64,
    /// SHA-256 of the whole output file.
    pub output_sha256: String,
    /// Tensor names removed.
    pub removed: Vec<String>,
    /// Tensor names whose data was replaced.
    pub replaced: Vec<String>,
    /// Renames applied (from, to).
    pub renamed: Vec<(String, String)>,
    /// Metadata keys set/added.
    pub metadata_set: Vec<String>,
    /// Metadata keys removed.
    pub metadata_removed: Vec<String>,
    /// Per-tensor digests of the output.
    pub tensors: Vec<RepackTensorDigest>,
    /// Reopen-validate gate outcome.
    pub verified: bool,
    /// How many tensors were spot-digested by the gate.
    pub spot_checked: usize,
    /// `validate()` warnings on the reopened output (empty on success).
    pub validate_warnings: Vec<String>,
    /// Wall time of the whole operation.
    pub elapsed_ms: u128,
}

/// Everything that can go wrong during a repack.
#[derive(Debug)]
pub enum RepackError {
    /// Underlying reader/writer error.
    Gguf(Error),
    /// An edit named a tensor that does not exist in the input.
    UnknownTensor(String),
    /// Conflicting edits on one tensor (e.g. removed *and* replaced), or a
    /// rename target colliding with a final tensor name.
    ConflictingEdits(String),
    /// Replacement data length != declared tensor byte length.
    BadReplaceSize {
        /// Target tensor name.
        tensor: String,
        /// Declared byte length from dims x dtype.
        need: u64,
        /// Supplied replacement byte length.
        have: u64,
    },
    /// Expert-count-shaped metadata contradicts the final tensor table; the
    /// repack refuses to ship an inconsistent model.
    MetadataContradiction {
        /// Offending `*.expert_count` metadata key.
        key: String,
        /// Value the metadata declares.
        metadata: u64,
        /// Tensor whose expert dim disagrees.
        tensor: String,
        /// Expert dim measured on that tensor.
        tensor_dim: u64,
    },
    /// The reopen-validate gate failed; the report (verified=false) is attached
    /// and the `.part` output was removed.
    Verification {
        /// Human-readable gate failure detail.
        detail: String,
        /// The repack report, with `verified=false`.
        report: Box<RepackReport>,
    },
}

impl std::fmt::Display for RepackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RepackError::Gguf(e) => write!(f, "{e}"),
            RepackError::UnknownTensor(n) => write!(f, "edit names unknown tensor {n}"),
            RepackError::ConflictingEdits(n) => write!(f, "conflicting edits on tensor {n}"),
            RepackError::BadReplaceSize { tensor, need, have } => {
                write!(f, "replacement for {tensor} has {have} bytes, tensor declares {need}")
            }
            RepackError::MetadataContradiction { key, metadata, tensor, tensor_dim } => write!(
                f,
                "metadata {key}={metadata} contradicts {tensor} (expert dim = {tensor_dim}); update the metadata in the same repack"
            ),
            RepackError::Verification { detail, .. } => write!(f, "reopen-validate gate failed: {detail}"),
        }
    }
}

impl std::error::Error for RepackError {}

impl From<Error> for RepackError {
    fn from(e: Error) -> Self {
        RepackError::Gguf(e)
    }
}

/// Result alias for repack operations.
pub type RepackResult<T> = std::result::Result<T, RepackError>;

const COPY_CHUNK: usize = 4 << 20;

impl GgufFile {
    /// Repack this file into `output_path` with the given edits, using
    /// [`RepackOptions::default`] (3 spot digests).
    ///
    /// Never returns `Ok` without passing the reopen-validate gate; see the
    /// module docs. The output is written to `<output_path>.part` first and
    /// renamed only after the gate passes, so a failed repack never leaves a
    /// file at `output_path`.
    pub fn repack<P: AsRef<Path>>(
        &self,
        output_path: P,
        edits: &RepackEdits,
    ) -> RepackResult<RepackReport> {
        self.repack_with(output_path, edits, &RepackOptions::default())
    }

    /// [`repack`](Self::repack) with explicit gate options.
    pub fn repack_with<P: AsRef<Path>>(
        &self,
        output_path: P,
        edits: &RepackEdits,
        opts: &RepackOptions,
    ) -> RepackResult<RepackReport> {
        let started = Instant::now();
        let out = output_path.as_ref().to_path_buf();
        let mut part_os = out.clone().into_os_string();
        part_os.push(".part");
        let part = PathBuf::from(part_os);

        // --- resolve final metadata ---
        let remove_meta: BTreeSet<&str> =
            edits.remove_metadata.iter().map(|s| s.as_str()).collect();
        let mut meta: Vec<(String, Value)> = self
            .metadata()
            .iter()
            .filter(|(k, _)| !remove_meta.contains(k.as_str()))
            .cloned()
            .collect();
        for (k, v) in &edits.set_metadata {
            match meta.iter_mut().find(|(mk, _)| mk == k) {
                Some(slot) => slot.1 = v.clone(),
                None => meta.push((k.clone(), v.clone())),
            }
        }
        let alignment = match meta.iter().find(|(k, _)| k == "general.alignment") {
            Some((_, v @ (Value::U8(_) | Value::U16(_) | Value::U32(_) | Value::U64(_)))) => {
                v.as_u64().unwrap()
            }
            Some(_) => return Err(Error::InvalidAlignment(0).into()),
            None => 32,
        };
        if alignment == 0 || alignment > (1 << 20) || alignment % 4 != 0 {
            return Err(Error::InvalidAlignment(alignment).into());
        }

        // --- resolve final tensor table ---
        let remove_set: BTreeSet<&str> = edits.remove_tensors.iter().map(|s| s.as_str()).collect();
        let named: Vec<&str> = edits
            .remove_tensors
            .iter()
            .map(|s| s.as_str())
            .chain(edits.replace_tensors.iter().map(|(n, _)| n.as_str()))
            .chain(edits.rename_tensors.iter().map(|(n, _)| n.as_str()))
            .collect();
        for n in named {
            if self.tensor(n).is_none() {
                return Err(RepackError::UnknownTensor(n.to_string()));
            }
        }
        for (n, _) in &edits.replace_tensors {
            if remove_set.contains(n.as_str()) {
                return Err(RepackError::ConflictingEdits(n.clone()));
            }
        }
        for (n, _) in &edits.rename_tensors {
            if remove_set.contains(n.as_str()) || edits.replace_tensors.iter().any(|(m, _)| m == n)
            {
                return Err(RepackError::ConflictingEdits(n.clone()));
            }
        }
        let rename_of = |name: &str| -> Option<&str> {
            edits
                .rename_tensors
                .iter()
                .find(|(f, _)| f == name)
                .map(|(_, t)| t.as_str())
        };

        struct Plan<'a> {
            fin: TensorInfo,
            src: Option<&'a TensorSource<'a>>,
            keep_abs: u64,
        }
        let mut plans: Vec<Plan> = Vec::new();
        for t in self.tensors() {
            if remove_set.contains(t.name.as_str()) {
                continue;
            }
            let mut ti = t.clone();
            if let Some(new_name) = rename_of(&ti.name) {
                ti.name = new_name.to_string();
            }
            let src = edits
                .replace_tensors
                .iter()
                .find(|(n, _)| n == &t.name)
                .map(|(_, s)| s);
            let need = ti.byte_len().ok_or(Error::DTypeUnknown(ti.dtype.code))?;
            if let Some(src) = src {
                let have = match src {
                    TensorSource::Bytes(b) => b.len() as u64,
                    TensorSource::FromTensor { file, tensor } => tensor
                        .byte_len()
                        .ok_or(Error::DTypeUnknown(tensor.dtype.code))
                        .and_then(|l| {
                            let avail = file
                                .file_size()
                                .saturating_sub(file.tensor_abs_offset(tensor));
                            if l > avail {
                                Err(Error::OutOfBounds {
                                    tensor: tensor.name.clone(),
                                    need: l,
                                    have: avail,
                                })
                            } else {
                                Ok(l)
                            }
                        })?,
                };
                if have != need {
                    return Err(RepackError::BadReplaceSize {
                        tensor: ti.name.clone(),
                        need,
                        have,
                    });
                }
            }
            plans.push(Plan {
                fin: ti,
                src,
                keep_abs: self.tensor_abs_offset(t),
            });
        }
        let mut names = BTreeSet::new();
        for p in &plans {
            if !names.insert(p.fin.name.clone()) {
                return Err(RepackError::ConflictingEdits(p.fin.name.clone()));
            }
        }

        // --- metadata/tensor-table consistency (expert-count shape) ---
        let fins: Vec<TensorInfo> = plans.iter().map(|p| p.fin.clone()).collect();
        check_expert_consistency(&meta, &fins)?;

        // --- layout ---
        let mut off = 0u64;
        let mut offsets = Vec::with_capacity(plans.len());
        for p in &plans {
            offsets.push(off);
            let len = p.fin.byte_len().unwrap();
            off = (off + len).next_multiple_of(alignment);
        }

        // --- encode header + KV + tensor-info section ---
        let mut head: Vec<u8> = Vec::new();
        head.extend_from_slice(b"GGUF");
        head.extend_from_slice(&self.version().to_le_bytes());
        head.extend_from_slice(&(plans.len() as u64).to_le_bytes());
        head.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (k, v) in &meta {
            encode_string(k, &mut head);
            crate::writer::encode_value(v, &mut head)?;
        }
        for (p, o) in plans.iter().zip(&offsets) {
            encode_string(&p.fin.name, &mut head);
            head.extend_from_slice(&(p.fin.dims.len() as u32).to_le_bytes());
            for d in &p.fin.dims {
                head.extend_from_slice(&d.to_le_bytes());
            }
            head.extend_from_slice(&p.fin.dtype.code.to_le_bytes());
            head.extend_from_slice(&o.to_le_bytes());
        }
        while (head.len() as u64) % alignment != 0 {
            head.push(0);
        }
        let data_start = head.len() as u64;

        // --- stream out, hashing whole file + each tensor ---
        let file_hash = Sha256::new();
        let f = fs::File::create(&part).map_err(Error::from)?;
        let mut w = HashWriter {
            w: BufWriter::new(f),
            hash: file_hash,
        };
        w.write_all(&head).map_err(Error::from)?;
        let mut digests: Vec<RepackTensorDigest> = Vec::with_capacity(plans.len());
        let zeros = vec![0u8; alignment as usize];
        for (i, p) in plans.iter().enumerate() {
            let len = p.fin.byte_len().unwrap();
            let mut th = Sha256::new();
            match p.src {
                Some(TensorSource::Bytes(b)) => {
                    w.write_all(b).map_err(Error::from)?;
                    th = th.update(b);
                }
                Some(TensorSource::FromTensor { file, tensor }) => {
                    let mut pos = 0u64;
                    while pos < len {
                        let n = COPY_CHUNK.min((len - pos) as usize);
                        let chunk = file.read_tensor_chunk(tensor, pos, n)?;
                        w.write_all(&chunk).map_err(Error::from)?;
                        th = th.update(&chunk);
                        pos += n as u64;
                    }
                }
                None => {
                    let mut pos = 0u64;
                    while pos < len {
                        let n = COPY_CHUNK.min((len - pos) as usize);
                        let chunk = self.read_bytes(p.keep_abs + pos, n)?;
                        w.write_all(&chunk).map_err(Error::from)?;
                        th = th.update(&chunk);
                        pos += n as u64;
                    }
                }
            }
            let end = offsets[i] + len;
            let pad = end.next_multiple_of(alignment) - end;
            if pad > 0 && i + 1 < plans.len() {
                w.write_all(&zeros[..pad as usize]).map_err(Error::from)?;
            }
            digests.push(RepackTensorDigest {
                name: p.fin.name.clone(),
                dims: p.fin.dims.clone(),
                dtype_code: p.fin.dtype.code,
                offset: offsets[i],
                byte_len: len,
                sha256: th.finish_hex(),
            });
        }
        w.flush().map_err(Error::from)?;
        let inner = w.w.into_inner().map_err(|e| Error::Io(e.into_error()))?;
        inner.sync_all().map_err(Error::from)?;
        let output_sha = w.hash.finish_hex();
        let file_size = fs::metadata(&part).map_err(Error::from)?.len();

        let mut report = RepackReport {
            input_path: self.path().map(|p| p.to_path_buf()),
            output_path: out.clone(),
            version: self.version(),
            alignment,
            tensor_count: plans.len(),
            kv_count: meta.len(),
            data_start,
            file_size,
            output_sha256: output_sha.clone(),
            removed: edits.remove_tensors.clone(),
            replaced: edits
                .replace_tensors
                .iter()
                .map(|(n, _)| n.clone())
                .collect(),
            renamed: edits.rename_tensors.clone(),
            metadata_set: edits.set_metadata.iter().map(|(k, _)| k.clone()).collect(),
            metadata_removed: edits.remove_metadata.clone(),
            tensors: digests,
            verified: false,
            spot_checked: 0,
            validate_warnings: Vec::new(),
            elapsed_ms: 0,
        };

        // --- reopen-validate gate ---
        match verify_gate(&part, &report, opts.spot_digests) {
            Ok((spot, warns)) => {
                report.verified = true;
                report.spot_checked = spot;
                report.validate_warnings = warns;
            }
            Err(detail) => {
                let _ = fs::remove_file(&part);
                report.elapsed_ms = started.elapsed().as_millis();
                return Err(RepackError::Verification {
                    detail,
                    report: Box::new(report),
                });
            }
        }
        fs::rename(&part, &out).map_err(Error::from)?;
        report.elapsed_ms = started.elapsed().as_millis();
        Ok(report)
    }
}

fn verify_gate(
    part: &Path,
    report: &RepackReport,
    spot_digests: usize,
) -> Result<(usize, Vec<String>), String> {
    let g = GgufFile::open(part).map_err(|e| format!("reopen failed: {e}"))?;
    if g.version() != report.version {
        return Err(format!(
            "version {} != expected {}",
            g.version(),
            report.version
        ));
    }
    if g.tensor_count() != report.tensor_count {
        return Err(format!(
            "tensor_count {} != expected {}",
            g.tensor_count(),
            report.tensor_count
        ));
    }
    if g.data_start() != report.data_start || g.alignment() != report.alignment {
        return Err(format!(
            "data_start/alignment {} / {} != expected {} / {}",
            g.data_start(),
            g.alignment(),
            report.data_start,
            report.alignment
        ));
    }
    for (i, td) in report.tensors.iter().enumerate() {
        let got = g
            .tensors()
            .get(i)
            .ok_or_else(|| format!("tensor {i} missing on reopen"))?;
        if got.name != td.name
            || got.dims != td.dims
            || got.dtype.code != td.dtype_code
            || got.offset != td.offset
        {
            return Err(format!(
                "tensor {i} table mismatch: {got:?} vs expected {} dims={:?} dtype={} offset={}",
                td.name, td.dims, td.dtype_code, td.offset
            ));
        }
    }
    // validate(): every tensor's declared extent fits the file + alignment
    let warns = g.validate().map_err(|e| format!("validate: {e}"))?;
    if !warns.is_empty() {
        return Err(format!("validate warnings: {warns:?}"));
    }
    // deterministic pseudo-random spot digests, seeded from the output sha
    let n = spot_digests.min(g.tensor_count());
    let mut seed_bytes = [0u8; 8];
    for (i, slot) in seed_bytes.iter_mut().enumerate() {
        let hex = report.output_sha256.get(i * 2..i * 2 + 2).unwrap_or("00");
        *slot = u8::from_str_radix(hex, 16).unwrap_or(0);
    }
    let mut x = u64::from_be_bytes(seed_bytes) | 1;
    let mut picked: BTreeSet<usize> = BTreeSet::new();
    let mut guard = 0;
    while picked.len() < n && guard < n * 64 + 64 {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        picked.insert(((x >> 11) % g.tensor_count() as u64) as usize);
        guard += 1;
    }
    for idx in &picked {
        let t = &g.tensors()[*idx];
        let bytes = g
            .read_tensor_bytes(t)
            .map_err(|e| format!("spot read {}: {e}", t.name))?;
        let got = crate::sha256::sha256_hex(&bytes);
        let want = &report.tensors[*idx].sha256;
        if got != *want {
            return Err(format!(
                "spot digest mismatch for {}: wrote {want}, reopened {got}",
                t.name
            ));
        }
    }
    Ok((picked.len(), warns))
}

/// Expert-count-shaped metadata must agree with the final tensor table:
/// `<arch>.expert_count` (any key ending in `expert_count`, integer) is checked
/// against packed-3D `blk.N.ffn_{gate,up,down}_exps.weight` dim 2, router
/// `ffn_gate_inp.weight` dim 1 and `ffn_gate_inp.bias` dim 0. A contradiction
/// aborts the repack — we never silently ship an inconsistent MoE model.
fn check_expert_consistency(meta: &[(String, Value)], tensors: &[TensorInfo]) -> RepackResult<()> {
    for (k, v) in meta {
        if !k.ends_with("expert_count") {
            continue;
        }
        let Some(n) = v.as_u64() else { continue };
        for ti in tensors {
            let dim = if ti.n_dims() >= 3
                && (ti.name.ends_with("ffn_gate_exps.weight")
                    || ti.name.ends_with("ffn_up_exps.weight")
                    || ti.name.ends_with("ffn_down_exps.weight"))
            {
                Some(ti.dims[2])
            } else if ti.n_dims() == 2 && ti.name.ends_with("ffn_gate_inp.weight") {
                Some(ti.dims[1])
            } else if ti.n_dims() == 1 && ti.name.ends_with("ffn_gate_inp.bias") {
                Some(ti.dims[0])
            } else {
                None
            };
            if let Some(d) = dim {
                if d != n {
                    return Err(RepackError::MetadataContradiction {
                        key: k.clone(),
                        metadata: n,
                        tensor: ti.name.clone(),
                        tensor_dim: d,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Writer that folds every byte written into a running SHA-256.
struct HashWriter<W: Write> {
    w: W,
    hash: Sha256,
}

impl<W: Write> Write for HashWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.w.write(buf)?;
        self.hash = std::mem::take(&mut self.hash).update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.w.flush()
    }
}

impl RepackReport {
    /// Serialize as the stable `gguf-repack/v1` JSON schema (single object).
    pub fn to_json(&self) -> String {
        let strs = |v: &[String]| v.iter().map(|s| jq(s)).collect::<Vec<_>>().join(",");
        let ren = self
            .renamed
            .iter()
            .map(|(a, b)| format!("{{\"from\":{},\"to\":{}}}", jq(a), jq(b)))
            .collect::<Vec<_>>()
            .join(",");
        let ts = self
            .tensors
            .iter()
            .map(|t| {
                format!(
                    "{{\"name\":{},\"dims\":[{}],\"dtype_code\":{},\"offset\":{},\"byte_len\":{},\"sha256\":{}}}",
                    jq(&t.name),
                    t.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","),
                    t.dtype_code,
                    t.offset,
                    t.byte_len,
                    jq(&t.sha256)
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let warns = strs(&self.validate_warnings);
        format!(
            "{{\"schema\":\"gguf-repack/v1\",\"input_path\":{},\"output_path\":{},\"version\":{},\"alignment\":{},\"tensor_count\":{},\"kv_count\":{},\"data_start\":{},\"file_size\":{},\"output_sha256\":{},\"edits\":{{\"removed\":[{}],\"replaced\":[{}],\"renamed\":[{}],\"metadata_set\":[{}],\"metadata_removed\":[{}]}},\"tensors\":[{}],\"verification\":{{\"verified\":{},\"spot_checked\":{},\"validate_warnings\":[{}]}},\"elapsed_ms\":{}}}",
            self.input_path.as_ref().map(|p| jq(&p.to_string_lossy())).unwrap_or_else(|| "null".into()),
            jq(&self.output_path.to_string_lossy()),
            self.version,
            self.alignment,
            self.tensor_count,
            self.kv_count,
            self.data_start,
            self.file_size,
            jq(&self.output_sha256),
            strs(&self.removed),
            strs(&self.replaced),
            ren,
            strs(&self.metadata_set),
            strs(&self.metadata_removed),
            ts,
            self.verified,
            self.spot_checked,
            warns,
            self.elapsed_ms
        )
    }
}

fn jq(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
