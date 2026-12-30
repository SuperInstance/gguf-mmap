# PROVENANCE

## What this crate is

A clean-room Rust implementation, written 2026-12-29/30 on a Jetson Thor, of:

1. **The GGUF file format** — implemented from the published specification:
   `ggml-org/ggml` `docs/gguf.md` (file layout, metadata value types, tensor
   info records, alignment rules). No GGUF-parsing source code (Python `gguf`
   package, llama.cpp `gguf` reader, `llama-rs`, others) was read or copied
   while writing `reader.rs`, `value.rs`, `tensor.rs`, `dtype.rs`.
2. **The dtype size table** — extracted mechanically, not copied: the
   `static_assert(sizeof(block_*) == ...)` formulas in llama.cpp's
   `ggml-common.h` were compiled locally (`gcc -DGGML_COMMON_DECL_C`) and the
   resulting `sizeof` values recorded. This yields facts about a public data
   format (sizes), not expression.
3. **The live-edit technique** — implemented from Linux documentation
   (`proc(5)`: `/proc/<pid>/maps`, `/proc/<pid>/mem`). The idea of editing a
   running llama.cpp server's mmapped weights through `/proc/<pid>/mem` is a
   known technique; it is publicly documented behavior of the Linux kernel
   interface, not any project's trade secret.

## Relationship to Aero-by-AI/live-weights

This crate is the first deliverable of a lane *inspired by*
[Aero-by-AI/live-weights](https://github.com/Aero-by-AI/live-weights) (AGPL-3.0),
which does live weight editing for llama.cpp/Gufo in Python. **No code from
live-weights was read into this crate.** Its README and repository structure
were seen during orientation (recorded in the fleet's
`reports/live-weights-lane.md`); the module decomposition here (reader /
journal-witnessed patcher / proc locator) follows from the GGUF spec, the fleet's
witness-tape discipline, and the Linux interfaces — not from their source.

Policy for this crate family (from the lane design doc):

- **Clean-room crates** (this one, `weight-diff`): MIT OR Apache-2.0,
  inspiration attributed, no code derived from AGPL sources.
- **Port crates** (if any later translate live-weights code directly): AGPL-3.0,
  with NOTICE and links, never mixed into a clean-room crate.

## Test fixtures

Integration tests reference real GGUF files by path (multi-GB models owned
locally) and skip gracefully when absent. No fixture bytes are redistributed.

## Authorship

Written by the SuperInstance fleet orchestrator (MiniMax Code agent) on Casey
Digennaro's machines. Hashes, test outputs, and the exact dtype-table extraction
procedure are recorded in the fleet handoff notes (NOTES §41) and the repository
commit history.
