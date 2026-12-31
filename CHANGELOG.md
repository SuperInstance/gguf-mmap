# Changelog

## 0.3.0 — 2026-12-30

The **writer milestone**: the repack primitive the model-surgery lane
(expert-forge, prune/glue/extract) was blocked on, shipped **inside the reader
crate on purpose** — writer/reader invariant divergence is a silent-corruption
class, so the code that writes containers must be the code that reads them.

- New module `repack`: **`GgufFile::repack(output, &RepackEdits)` →
  `RepackReport`** — tensor removals, tensor-data replacement (raw bytes or
  stream-copy from another open GGUF's tensor), metadata set/add/remove, and
  uniqueness-checked renames (container-level rename is trivially safe; renaming
  a tensor llama.cpp recognizes by name is the caller's semantic call). Output
  is a valid GGUF (same version as input): tensor table rewritten, offsets
  re-laid at `general.alignment` (**metadata-driven, default 32** — the same
  constant the reader validates, honored end-to-end), metadata kept
  (`*.expert_count`-shaped keys cross-checked against packed-3D
  `ffn_*_exps.weight` dim-2 and router `ffn_gate_inp` dims — a contradiction
  **aborts**, never ships an inconsistent model). `RepackReport`
  (`gguf-repack/v1` JSON) carries whole-output sha256 + per-tensor digests
  captured streaming during the write.
- **Reopen-validate gate on every repack**: output written to
  `<output>.part`, reopened with `GgufFile`, tensor table compared entry-by-entry,
  all extents re-checked via `validate()`, N tensors (default 3, deterministic
  pseudo-random selection seeded from the output digest, `RepackOptions
  { spot_digests }`, `usize::MAX` = all) re-digested against the report. Only
  then renamed to the final path. **No repack API returns success without
  passing this gate**; failures surface as `RepackError::Verification` with the
  verified=false report attached and no output file left behind.
- New public module `writer`: **`write_gguf(&GgufSpec)`** — the family's
  **fixture writer** (moe-scan hand-rolled GGUF bytes until now): synthetic
  files with exact metadata/tensor control through the same encoder the reader
  decodes; validated before writing (dupes, size-vs-dims, unknown dtypes,
  heterogeneous arrays). Also `encode_value` for raw KV encoding.
- New binary **`gguf-repack`**: thin container face (`--remove`, `--rename`,
  `--from SRC.gguf:TENSOR` / `--replace-name`, `--set-meta`, `--del-meta`,
  `--spot-digests`, `--json`); fleet exit codes (0 ok+verified / 1 gate-failed /
  2 error). Surgery *verbs* (extract/prune/glue policies) stay in the
  consumer crate; this is the primitive.
- `GgufFile::path()` accessor (open paths only; `from_file` → `None`) —
  moe-scan gap list.
- `DType::MXFP4` (code 39), `DType::NVFP4` (40), `DType::Q8_0` (8) consts —
  codes verified against the compiled-from-`ggml-common.h` size table; Q6_K
  (14) already existed. moe-scan gap list.
- **`gguf-inspect --no-banner`**: suppresses the device-local
  `# cmd=… path=…` banner lines (text) and nulls `path`/`box_label` (JSON), so
  the same file inspected from two paths or two devices compares
  **byte-identical** — closes cert-lane friction item 5 (deferred from 0.2.2).
- `Sha256::update` rewritten to block-buffer semantics: previous Vec-drain
  implementation was quadratic in call size; streaming digests of multi-GB
  tensor chunks (repack, verify --deep) are now linear-time. Same API; known-
  answer + incremental-equivalence tests pass unchanged.
- Tests: 10 new synthetic (round-trip, remove, replace-bytes/FromTensor with
  exactly-one-digest-change check, metadata update + expert_count
  contradiction negative, rename + collision, 32-B alignment with odd tensor +
  custom alignment 16, `--no-banner` cross-path byte-equality, writer input
  validation, report JSON shape, dtype consts/path accessor) and 1 real-file
  (LFM2-350M 219 MB corpus file: remove-one-tensor repack → gate-verified,
  kept-tensor digests equal input, whole-file sha re-checked; llama.cpp smoke:
  replace-repacked file loads and generates, exit 0; remove-repacked file is
  rejected by llama.cpp with `check_tensor_dims: tensor … not found` — correct
  behavior, required tensor gone). Zero new dependencies.

## 0.2.1 — 2026-12-30

- New binary **`gguf-demo`**: the witnessed patch→diff→undo→tamper-detect demo
  CLI over the existing journal API — `patch` (`--tensor` + exactly one of
  `--scale F` / `--bytes HEX` / `--flip-bits N`, `--workdir` copy or
  `--in-place`), `diff` (per-tensor byte-delta summary, zero deps), `undo`
  (digest-verified restore that refuses with exit 1 on any interference),
  `tamper-test` (pokes one byte outside the journaled ranges and proves the
  alarm fires, then self-cleans to baseline) and `script` (full unattended
  witnessed cycle ending in `SCRIPT PASS`). Human `RESULT` lines plus `--json`
  emitting the stable `gguf-demo/v1` schema; fleet exit codes
  (0 ok / 1 findings-detected / 2 error). Adds a bin-local whole-file witness
  sidecar `<journal>.witness` (SHA-256 of the full file before/after each
  patch; hashed via the system `sha256sum` when available, streaming
  `Sha256` fallback otherwise) so edits *outside* journaled ranges are
  detected too — library API unchanged, zero new dependencies. Also exposed
  as `examples/gguf-demo.rs`.

## 0.2.0 — 2026-12-30

- New binary **`gguf-inspect`**: `info`, `meta`, `tensors`, `verify`
  (`--deep` per-tensor sha256 manifest, `--no-digest`, `--chunk-mib`),
  `patch-journal` (backup-digest audit, `--file` interference check,
  `--undo-preview`) and `live` (proc mappings). Human output with `RESULT`
  lines plus `--json` emitting the stable `gguf-inspect/v1` schema; fleet
  exit codes (0 ok / 1 findings / 2 error). Zero new dependencies.
- `GgufFile::read_bytes`: public bounds-checked read at an absolute file
  offset (whole-file streaming digests, journal-offset peeks).
- `Value::to_json`: schema-safe hand-rolled JSON rendering of all 13
  metadata value types (arrays recurse; non-finite floats → `null`).
- Fixed an `unused_mut` warning in `Sha256::update`.

## 0.1.1 — 2026-12-30

- `GgufFile::read_tensor_chunk`: bounded streaming reads into a tensor's data,
  so multi-GB tensors can be compared/analyzed without materializing them
  (built for the `weight-diff` crate).

## 0.1.0 — 2026-12-30

First release.

- Streaming GGUF v2/v3 reader: header, all 13 metadata value types with nested
  arrays (correct bare-element encoding), tensor directory, alignment handling,
  big-endian detection, sanity caps on every length field.
- Typed tensor reads: raw bytes, `f32`, `f16`→`f32`, `bf16`→`f32`; exhaustive
  f16↔f32 round-trip test over all 65 536 codes.
- Dtype size table for all 44 current `ggml_type` codes, extracted by compiling
  llama.cpp's own `static_assert` size formulas (includes `mxfp4`, `nvfp4`,
  `q1_0`, `q2_0`); unknown codes degrade gracefully.
- Witnessed in-place patching: SHA-256 before/after, byte backups, JSON-lines
  undo journal, digest-verified `undo_all`, tamper-detecting `verify`.
- Linux live editing: `/proc/<pid>/maps` GGUF region discovery, file-offset →
  virtual-address translation, `/proc/<pid>/mem` read/write, journaled
  `live_patch` with read-back verification.
- 15 tests + integration fixtures against real 8.2 GB BF16 and 30B-A3B Q4_K_M
  models (fixtures skip when absent).
