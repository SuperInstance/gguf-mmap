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
3. **Validated repack writer (0.3.0)** — `GgufFile::repack` rewrites the
   container (tensor removals/replacements, metadata updates, renames) with
   aligned offsets, expert-count consistency checks, a sha256 manifest, and a
   mandatory reopen-validate gate. Plus `writer::write_gguf`: the fixture
   writer for synthetic GGUFs.
4. **Live editing (Linux)** — `proc::find_mapped_gguf(pid)` parses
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

## Repack (0.3.0): the writer primitive

Structural model surgery — extract an expert layer set, prune cold experts,
glue a tuned block back — all reduce to one primitive: **rewrite the container**
(tensor table, moved data, updated metadata) into a new valid GGUF. It ships
*inside this crate* because the writer must reproduce the reader's exact
invariants (alignment from `general.alignment`, default 32; the dtype size
table; the 13 KV types) — a sibling writer would silently diverge.

```rust
use gguf_mmap::{GgufFile, RepackEdits};

let g = GgufFile::open("model.gguf")?;
let mut edits = RepackEdits::default();
edits.remove_tensors.push("blk.0.attn_norm.weight".into()); // drop a tensor
// edits.replace_tensors: raw bytes or TensorSource::FromTensor{..} stream-copy
// edits.set_metadata:    expert_count/router-dim updates are first-class —
//                        and if they contradict the final tensor table, the
//                        repack ERRORS instead of shipping an inconsistent model
let report = g.repack("model_pruned.gguf", &edits)?;
assert!(report.verified); // mandatory reopen-validate gate: table re-parsed,
                          // extents checked, spot tensors re-digested vs report
println!("{}", report.to_json()); // gguf-repack/v1: output sha256 + per-tensor digests
# Ok::<(), gguf_mmap::RepackError>(())
```

The output is staged as `<output>.part` and only renamed once the gate passes;
there is no API path that reports success on an unvalidated file. For tests,
`gguf_mmap::writer::write_gguf(&GgufSpec{..})` builds synthetic GGUFs through
the same encoder — the family's fixture writer.

## CLI: `gguf-repack` (0.3.0)

```console
$ gguf-repack IN.gguf OUT.gguf --remove blk.2.attn_k_norm.weight \
      --set-meta general.name=repacked --spot-digests 3 --json
RESULT status=ok verified=true tensors=147 … sha256=…
```

Exit codes: 0 = repacked + verified, 1 = reopen-validate gate failed (no output
file), 2 = usage/IO/edit error. Expert-level verbs (extract/prune/glue) live in
the `expert-forge` consumer crate; this bin is the container face.

## CLI: `gguf-inspect` (0.2.0)

The crate ships a zero-dependency binary, `gguf-inspect`, with the fleet
exit-code convention: **0 = ok, 1 = findings** (validation warnings, journal
mismatch), **2 = usage/IO error**. Every subcommand takes `--json`, emitting
the stable **`gguf-inspect/v1`** schema (single object; field set frozen at
0.2.0, additive changes only thereafter — same contract as `weight-diff/v1`).
Human mode prints a `# gguf-inspect v1` header plus grep-friendly `RESULT`
lines. `box_label` in JSON comes from the `box-state` CLI when installed.

```console
$ gguf-inspect info model.gguf                    # header identity card
RESULT version=3 arch=lfm2 name=LFM2 350M file_type=15 alignment=32 data_start=2383808 file_size=229309376 tensor_count=148 kv_count=34
RESULT tensor_bytes_total=226925568 tensor_bytes_available=226925568
RESULT header_sha256=5deb0b… partial=true bytes_hashed=1048576
DTYPE q4_K code=12 tensors=82 bytes=139788288

$ gguf-inspect info model.gguf --json | jq .header.tensor_count
148

$ gguf-inspect meta model.gguf                    # all metadata KVs
$ gguf-inspect meta model.gguf tokenizer --json   # prefix filter; --full: no 1 KiB truncation
KV general.architecture type=str(8) "lfm2"

$ gguf-inspect tensors model.gguf --dtype q6_K    # directory table
$ gguf-inspect tensors model.gguf --name blk.0 --sort-offset --json
token_embd.weight   [1024, 65536]  q6_K  off=0  abs=2383808  bytes=55050240  end=57434048

$ gguf-inspect verify model.gguf                  # validate() + streaming whole-file sha256
$ gguf-inspect verify model.gguf --no-digest      # structure check only (fast)
$ gguf-inspect verify model.gguf --deep --chunk-mib 16   # per-tensor sha256 manifest
RESULT validate_ok=true warnings=0
RESULT whole_file_sha256=… chunk_mib=8
```

`verify --deep` reads every tensor byte (~18 GB on a 30B file) and streams
each digest as it completes (JSON-lines first in `--json` mode), so Ctrl-C
leaves a valid prefix. `validate()` warnings surface as exit 1 with the
warning in the JSON — never silently dropped.

```console
$ gguf-inspect patch-journal model.gguf.undo --file model.gguf --undo-preview --json
# audits an undo journal: record count, backup presence + sha256(backup)==sha256_before,
# Journal::verify interference check against the GGUF, and what undo_all would restore.
# Exit 1 on any mismatch.
RESULT records=1
RESULT mismatched=0
RESULT undo_preview would_restore=1

$ gguf-inspect live model.gguf --pid $(pgrep llama-server)   # proc feature (default on)
REGION 0x7f8a0c000000-0x7f8a1a000000 r--p file_offset=0
RESULT tensor=token_embd.weight abs=2383808 addr=0x7f8a0c245f80
```

## CLI: `gguf-demo` (0.2.1)

`gguf-demo` is the witnessed **patch → diff → undo → tamper-detect** demo tool
built on the journal API. Same fleet exit-code convention (0 ok / 1 findings /
2 error) and `--json` → stable **`gguf-demo/v1`** schema.

On top of the library's per-record digests, the bin writes a sidecar
`<journal>.witness` holding the *whole-file* SHA-256 before/after each patch,
so interference **outside** the journaled byte ranges is detected too — that
is what makes `undo` refuse and `tamper-test` fire.

```console
$ gguf-demo script model.gguf --workdir /dev/shm/demo      # full unattended cycle
STEP baseline sha256=… tensor=token_embd_norm.weight
STEP patched sha256=…
STEP journal-verify clean (records match sha256_after, sidecar matches)
RESULT verdict=DIFFERS
IDENTICAL post-undo sha256 … == baseline
POKED abs_offset=… byte 0x00 -> 0xa5 (outside every journal record, witnessed whole-file)
TAMPER_DETECTED whole-file sha256 … != witnessed … (edit OUTSIDE the journal)
SCRIPT PASS: patch -> witness -> diff -> undo -> IDENTICAL -> tamper-detected

$ gguf-demo patch copy.gguf --tensor blk.0.ffn_gate_inp.weight --scale 2.0 --workdir DIR
$ gguf-demo patch copy.gguf --tensor a.weight --bytes 01ff803f --in-place --journal J
$ gguf-demo patch copy.gguf --tensor a.weight --flip-bits 8 --in-place --journal J
$ gguf-demo diff pristine.gguf patched.gguf        # per-tensor byte-delta, exit 1 = differs
$ gguf-demo undo patched.gguf --journal J          # refuses (exit 1) on any interference
$ gguf-demo tamper-test patched.gguf --journal J   # pokes outside records, proves exit 1, self-cleans
```

`--json` on every subcommand emits one `gguf-demo/v1` object (`script --json`
keeps step noise on stderr so the object is jq-clean for quilt ingest).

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
