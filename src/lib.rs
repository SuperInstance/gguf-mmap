//! # gguf-mmap
//!
//! Read [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) model files,
//! patch their tensors **in place** with a witnessed undo journal, and locate the same
//! tensors inside the address space of a **running** process (llama.cpp `llama-server`)
//! through `/proc/<pid>/maps` + `/proc/<pid>/mem`.
//!
//! Zero dependencies · `std` only · little-endian (v2 and v3) · no `unsafe` outside the
//! documented `proc` feature's file-descriptor I/O (which uses only safe std APIs).
//!
//! ## Why
//!
//! Weight-space editing tools let you change a running model's tensors and observe the
//! effect with no retraining. This crate is the substrate for doing that with a
//! **paper trail**: every patch records SHA-256 before/after bytes plus a backup, so any
//! edit is verifiable and reversible — a witness tape for weight-space programming.
//!
//! ## Reading a file
//!
//! ```no_run
//! use gguf_mmap::GgufFile;
//!
//! let g = GgufFile::open("model.gguf").unwrap();
//! println!("v{} arch={} tensors={} data starts at {}",
//!     g.version(), g.architecture().unwrap_or("?"), g.tensors().len(), g.data_start());
//! for t in g.tensors() {
//!     println!("{:<48} {:?} {:?} {} bytes", t.name, t.dims, t.dtype,
//!              t.byte_len().map(|n| n.to_string()).unwrap_or("?".into()));
//! }
//! // read one tensor's raw bytes (F32 tensors can be read as &[f32]-equivalent Vec)
//! let bytes = g.read_tensor_bytes(&g.tensors()[0]).unwrap();
//! assert!(!bytes.is_empty());
//! ```
//!
//! ## Patching with a witnessed undo journal
//!
//! ```no_run
//! use gguf_mmap::{GgufFile, Journal};
//!
//! let g = GgufFile::open("model.gguf").unwrap();
//! let t = g.tensors().iter().find(|t| t.name.ends_with("token_embd.weight")).unwrap().clone();
//! let mut journal = Journal::open("./model.gguf.undo").unwrap();
//! // overwrite the first 4 bytes of the tensor; journal records sha256 before/after + backup
//! journal.patch(&g, &t, 0, &[0u8, 0, 0x80, 0x3f]).unwrap();
//! // ... observe the model ...
//! journal.undo_all(&g).unwrap(); // exact byte-for-byte restore, verified by sha256
//! ```
//!
//! ## Live edits of a running llama-server (Linux, `proc` feature)
//!
//! [`proc::find_mapped_gguf`] scans `/proc/<pid>/maps` for file-backed mappings of GGUF
//! files and returns [`proc::MappedRegion`]s; [`proc::live_addr`] maps a tensor file
//! offset to a live virtual address; reads/writes go through `/proc/<pid>/mem`, so the
//! kernel applies them to the very pages the inference engine sees. Patches made this way
//! are journaled exactly like file patches ([`proc::live_patch`]).
//!
//! ## Writing / fixture generation
//!
//! [`crate::writer::write_gguf`] writes a complete synthetic GGUF (metadata +
//! tensors with data) through the same value encoder the reader decodes — the
//! family's fixture writer for exact-expectation tests.
//!
//! ## Repack (container rewrite)
//!
//! [`GgufFile::repack`] rewrites the container — tensor removals, tensor-data
//! replacement, metadata updates/removals, uniqueness-checked renames — into a
//! new valid GGUF with aligned offsets and a sha256 manifest
//! ([`RepackReport`], `gguf-repack/v1`). Every repack ends with a mandatory
//! **reopen-validate gate**: the output is reopened, the tensor table compared,
//! extents checked, and N tensors spot-digested. No success without the gate.
//!
//! ## Scope and honesty
//!
//! * Metadata is parsed fully (all 13 GGUF value types, nested arrays). Metadata and
//!   tensor-table *rewriting* go through [`GgufFile::repack`] (new file, validated);
//!   tensor *data* patching in place is the part live editing needs.
//! * [`DType`] carries a block-size table mirroring `ggml.h`. Types absent from the table
//!   parse as [`DType::Unknown`] — the header and tensor directory still read; only
//!   `byte_len()` of that tensor errors. Readers should extend the table as ggml adds types.
//! * Big-endian files are detected (magic `FGUG`) and rejected with [`Error::BigEndian`]
//!   rather than misread.
//!
//! Provenance: clean-room implementation from the published GGUF specification and Linux
//! `/proc` documentation. See PROVENANCE.md in the repository.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod dtype;
mod patch;
mod reader;
mod repack;
mod sha256;
mod tensor;
mod value;
pub mod writer;

#[cfg(feature = "proc")]
pub mod proc;

pub use dtype::DType;
pub use patch::{Journal, PatchRecord};
pub use reader::{
    bf16_to_f32, f16_to_f32, f32_to_f16, Error, GgufFile, Result, MAX_ARRAY_DEPTH, MAX_DIMS,
};
pub use repack::{
    RepackEdits, RepackError, RepackOptions, RepackReport, RepackResult, RepackTensorDigest,
    TensorSource,
};
pub use sha256::{sha256, sha256_hex, Sha256};
pub use tensor::TensorInfo;
pub use value::Value;
pub use writer::{encode_value, write_gguf, GgufSpec, SpecTensor};
