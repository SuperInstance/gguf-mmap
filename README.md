# gguf-mmap

**Read GGUF model files, patch their tensors in place with a witnessed undo
journal, and live-edit the weights of a running llama.cpp process** — zero
dependencies, `std` only, no `unsafe`, `MIT OR Apache-2.0`.

GGUF is the model format of llama.cpp and the local-LLM ecosystem. This crate
gives you:

1. **A streaming reader** — open a 100 GB file cheaply (one pass over the
   header); all 13 metadata value types with nested arrays; the full tensor
   directory; typed tensor reads (raw bytes, `f32`, `f16`→`f32`, `bf16`→`f32`).
2. **Witnessed patching** — every `Journal::patch` records SHA-256 before and
   after, keeps a backup of the original bytes, and appends a JSON-lines record.
   `undo_all()` restores byte-exactly and verifies each restore by digest;
   `verify()` detects outside interference. Weight-space edits with a paper trail.
3. **Live editing (Linux)** — `proc::find_mapped_gguf(pid)` parses
   `/proc/<pid>/maps` for GGUF-backed mappings, `proc::live_addr` converts a
   tensor's file offset to the virtual address a running `llama-server` is
   actually reading, and `proc::live_patch` writes through `/proc/<pid>/mem` —
   journaled exactly like file patches. No restart, no reload.

## Why

Weight-space programming (edit a running model, observe the effect) is only
trustworthy if every edit is **verifiable and reversible**. This crate is the
substrate for doing that with a witness tape: the same discipline the
[SuperInstance](https://github.com/SuperInstance) fleet applies to measurements
— claim, honest record, replay, undo — applied to model weights.

## Quick start

```rust
use gguf_mmap::{GgufFile, Journal};

let g = GgufFile::open("model.gguf")?;
println!("v{} arch={} tensors={}", g.version(), g.architecture().unwrap_or("?"), g.tensor_count());
for t in g.tensors() {
    println!("{t}"); // name [dims] dtype @offset
}

// witnessed patch + exact undo
let g = GgufFile::open_rw("model.gguf")?;
let t = g.tensor("token_embd.weight").unwrap().clone();
let mut j = Journal::open("model.gguf.undo")?;
j.patch(&g, &t, 0, &[0u8; 8])?;   // records sha256 before/after + backup
assert_eq!(j.verify(&g)?, 0);     // file matches the journal
j.undo_all(&g)?;                  // byte-exact restore, digest-verified
# Ok::<(), gguf_mmap::Error>(())
```

## Dtype table provenance

The block/type-size table in [`DType`] was **not** transcribed from docs: it was
extracted by compiling llama.cpp's own `static_assert(sizeof(block_*) == …)`
formulas from `ggml-common.h` into `sizeof` values (2026-12-30). It covers all
44 `ggml_type` codes current at that date, including `mxfp4`, `nvfp4`, `q1_0`
and `q2_0`. Unknown/removed codes parse as `DType::Unknown(code)` — the header
and tensor directory still read; only that tensor's `byte_len()` errors.

## Validation

- 15 tests: golden in-memory GGUF construction/parsing, exhaustive f16↔f32
  round-trip (all 65 536 codes), error cases (bad magic, big-endian mirror,
  v1, truncation, invalid bool/type, out-of-bounds extents), journal
  patch/undo/verify/tamper-detection, doc-tests.
- Integration-tested against **real multi-GB models**: an 8.2 GB BF16 4B
  (Dory2.0), Q4_K_M 350M and 30B-A3B files, a 0.6B BF16 (skipped gracefully
  when the fixtures are absent).
- The array-element encoding was fixed by a real-file fixture after a
  spec misread — the tests earned their keep on day one.

## Scope (v0.1)

- Metadata *rewriting* is out (variable-length KV section would need a file
  rewrite); tensor *data* patching is the part live editing needs, and it is in.
- Little-endian files only (v2/v3); big-endian is detected and cleanly rejected.
- `live_write` needs ptrace-attach rights over the target process.
- Quantization-aware edits (re-encoding q4_K blocks etc.) are future work;
  v0.1 patches raw bytes, which is exactly what steering vectors and
  single-value edits need.

## Provenance & license

Clean-room implementation from the published GGUF specification and Linux
`/proc(5)` documentation (see PROVENANCE.md). `MIT OR Apache-2.0`.
