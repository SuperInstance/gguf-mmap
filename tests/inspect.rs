//! `gguf-inspect` CLI integration tests.
//!
//! Corpus half: runs the built binary against the real 8-file corpus
//! (`GGUF_FIXTURE_DIR`, default `/home/caseydigennaro/models`), asserting the
//! pinned tensor counts and clean validation from the 410 corpus-verify
//! report. Metadata-only: no whole-file hashing here (`verify --no-digest`);
//! the streaming digest is covered on a synthetic file instead.
//!
//! Synthetic half: an in-memory GGUF with an nvfp4 (dtype 40) tensor exercises
//! the histogram/filter/digest paths, and a journal produced by the real
//! `Journal::patch` flow feeds `patch-journal`.

use std::io::Write;
use std::path::PathBuf;
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_gguf-inspect");

/// (path under fixture dir, pinned tensor count) — 410-gguf-corpus-verify REPORT.md
const CORPUS: [(&str, usize); 8] = [
    (
        "Dory2.0-4B-GGUF/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf",
        774,
    ),
    ("LFM2-350M/LFM2-350M-Q4_K_M.gguf", 148),
    ("Qwen3-0.6B-GGUF/qwen3-0.6b-bf16.gguf", 311),
    (
        "Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
        579,
    ),
    (
        "Qwen3-VL-30B-A3B-GGUF/mmproj-Qwen3VL-30B-A3B-Instruct-F16.gguf",
        352,
    ),
    (
        "Qwen3-VL-30B-A3B-GGUF/Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf",
        579,
    ),
    ("wide6local/gpt-oss-20b-MXFP4.gguf", 459),
    ("wide6local/NousResearch_Hermes-4-14B-Q4_K_M.gguf", 443),
];

fn fixture_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("GGUF_FIXTURE_DIR").unwrap_or_else(|_| "/home/caseydigennaro/models".into()),
    )
}

fn run(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(BIN)
        .args(args)
        .output()
        .expect("spawn gguf-inspect");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn corpus_counts_and_clean_validation() {
    let mut seen = 0;
    for (rel, want) in CORPUS {
        let p = fixture_dir().join(rel);
        if !p.exists() {
            eprintln!("skip corpus (missing): {}", p.display());
            continue;
        }
        seen += 1;
        let ps = p.to_string_lossy().into_owned();
        // info --json: schema + pinned tensor count (header-only read)
        let (code, out, err) = run(&["info", &ps, "--json"]);
        assert_eq!(code, 0, "{rel} info exit: {err}");
        assert!(
            out.contains("\"schema\":\"gguf-inspect/v1\""),
            "{rel} info schema: {out}"
        );
        assert!(
            out.contains(&format!("\"tensor_count\":{want}")),
            "{rel} info tensor_count: {out}"
        );
        // tensors --json: directory table matches the count
        let (code, out, err) = run(&["tensors", &ps, "--json"]);
        assert_eq!(code, 0, "{rel} tensors exit: {err}");
        assert!(
            out.contains(&format!("\"matched\":{want}")),
            "{rel} tensors matched: {out}"
        );
        // verify --no-digest: structure check only (never hash 18 GB in tests)
        let (code, out, err) = run(&["verify", &ps, "--no-digest", "--json"]);
        assert_eq!(code, 0, "{rel} verify exit {code} (warnings?): {out} {err}");
        assert!(
            out.contains("\"validate\":{\"ok\":true,\"warnings\":[]}"),
            "{rel} validate: {out}"
        );
    }
    eprintln!("corpus files present and checked: {seen}/8");
}

#[test]
fn corpus_meta_smoke() {
    let p = fixture_dir().join("LFM2-350M/LFM2-350M-Q4_K_M.gguf");
    if !p.exists() {
        eprintln!("skip corpus (missing): {}", p.display());
        return;
    }
    let ps = p.to_string_lossy().into_owned();
    let (code, out, err) = run(&["meta", &ps, "general", "--json"]);
    assert_eq!(code, 0, "meta exit: {err}");
    assert!(out.contains("\"key\":\"general.architecture\""), "{out}");
    assert!(out.contains("\"cmd\":\"meta\""), "{out}");
    // human mode works too
    let (code, out, _) = run(&["meta", &ps, "general.architecture"]);
    assert_eq!(code, 0);
    assert!(out.contains("KV general.architecture"), "{out}");
}

// --- synthetic file: nvfp4 tensor, digests, filters --------------------------

fn u64b(v: u64) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}
fn u32b(v: u32) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}
fn s(x: &str) -> Vec<u8> {
    let mut v = u64b(x.len() as u64);
    v.extend_from_slice(x.as_bytes());
    v
}

/// Minimal GGUF v3: one nvfp4 (code 40) tensor of 64 elements (= one 36-byte
/// block) and one f32 tensor, alignment 32.
fn build_nvfp4_gguf() -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(b"GGUF");
    f.extend(u32b(3));
    f.extend(u64b(2)); // tensors
    f.extend(u64b(2)); // kv
    f.extend(s("general.architecture"));
    f.extend(u32b(8));
    f.extend(s("synthetic"));
    f.extend(s("general.alignment"));
    f.extend(u32b(4));
    f.extend(u32b(32));
    f.extend(s("w.nvfp4"));
    f.extend(u32b(1));
    f.extend(u64b(64));
    f.extend(u32b(40));
    f.extend(u64b(0));
    f.extend(s("w.f32"));
    f.extend(u32b(1));
    f.extend(u64b(4));
    f.extend(u32b(0));
    f.extend(u64b(64));
    while f.len() % 32 != 0 {
        f.push(0);
    }
    let data_start = f.len();
    f.extend((0..36u8).collect::<Vec<u8>>()); // one nvfp4 block
    while f.len() - data_start < 64 {
        f.push(0);
    } // alignment gap
    for v in [1.0f32, 2.0, 3.0, 4.0] {
        f.extend(v.to_le_bytes().to_vec());
    }
    f
}

fn tmp(name: &str, bytes: &[u8]) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("gguf_inspect_test_{}_{}", std::process::id(), name));
    std::fs::File::create(&p).unwrap().write_all(bytes).unwrap();
    p
}

#[test]
fn synthetic_nvfp4_info_tensors_verify() {
    let p = tmp("nvfp4.gguf", &build_nvfp4_gguf());
    let ps = p.to_string_lossy().into_owned();
    let (code, out, err) = run(&["info", &ps, "--json"]);
    assert_eq!(code, 0, "{err}");
    assert!(
        out.contains("\"dtype\":\"nvfp4\",\"code\":40,\"tensors\":1,\"bytes\":36"),
        "{out}"
    );
    assert!(out.contains("\"tensor_count\":2"), "{out}");
    // dtype filter
    let (code, out, _) = run(&["tensors", &ps, "--dtype", "nvfp4", "--json"]);
    assert_eq!(code, 0);
    assert!(
        out.contains("\"matched\":1") && out.contains("\"name\":\"w.nvfp4\""),
        "{out}"
    );
    // whole-file streaming digest equals the library's one-shot sha256
    let (code, out, _) = run(&["verify", &ps, "--json"]);
    assert_eq!(code, 0, "{out}");
    let bytes = std::fs::read(&p).unwrap();
    assert!(
        out.contains(&gguf_mmap::sha256_hex(&bytes)),
        "digest mismatch: {out}"
    );
    // chunked path agrees with the one-shot digest
    let (code, out2, _) = run(&["verify", &ps, "--chunk-mib", "1", "--json"]);
    assert_eq!(code, 0);
    assert!(out2.contains(&gguf_mmap::sha256_hex(&bytes)));
    // deep manifest digests the nvfp4 tensor
    let (code, out, _) = run(&["verify", &ps, "--deep", "--json"]);
    assert_eq!(code, 0);
    assert!(
        out.contains("\"deep_manifest\":[{\"tensor\":\"w.nvfp4\",\"bytes\":36,\"sha256\":\""),
        "{out}"
    );
    assert!(
        out.contains(&gguf_mmap::sha256_hex(&(0..36u8).collect::<Vec<u8>>())),
        "{out}"
    );
    std::fs::remove_file(&p).ok();
}

#[test]
fn journal_audit_and_undo_preview() {
    use gguf_mmap::{GgufFile, Journal};
    let p = tmp("journal_audit.gguf", &build_nvfp4_gguf());
    let jp = tmp("journal_audit.undo", b"");
    std::fs::remove_file(&jp).ok();
    let g = GgufFile::open_rw(&p).unwrap();
    let t = g.tensor("w.nvfp4").unwrap().clone();
    let mut j = Journal::open(&jp).unwrap();
    j.patch(&g, &t, 0, &[0xAA, 0xBB, 0xCC, 0xDD]).unwrap();
    let jps = jp.to_string_lossy().into_owned();
    let ps = p.to_string_lossy().into_owned();
    // clean journal: exit 0, one record, no mismatch, undo preview lists it
    let (code, out, err) = run(&[
        "patch-journal",
        &jps,
        "--file",
        &ps,
        "--undo-preview",
        "--json",
    ]);
    assert_eq!(code, 0, "{err}\n{out}");
    assert!(
        out.contains("\"records\":1") && out.contains("\"mismatched\":0"),
        "{out}"
    );
    assert!(
        out.contains("\"undo_preview\":{\"would_restore\":1"),
        "{out}"
    );
    assert!(out.contains("\"tensor\":\"w.nvfp4\""), "{out}");
    // outside interference: exit 1, mismatched 1
    {
        let abs = g.tensor_abs_offset(&t);
        let mut f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
        use std::io::{Seek, SeekFrom};
        f.seek(SeekFrom::Start(abs)).unwrap();
        f.write_all(&[9u8, 9, 9, 9]).unwrap();
    }
    let (code, out, _) = run(&["patch-journal", &jps, "--file", &ps, "--json"]);
    assert_eq!(code, 1, "expected mismatch exit 1: {out}");
    assert!(out.contains("\"mismatched\":1"), "{out}");
    drop(g);
    std::fs::remove_file(&p).ok();
    std::fs::remove_file(&jp).ok();
    let _ = std::fs::remove_dir_all(format!("{}.d", jps));
}

#[test]
fn usage_and_error_exits() {
    let (code, _, err) = run(&["bogus"]);
    assert_eq!(code, 2);
    assert!(err.contains("unknown subcommand"), "{err}");
    let (code, _, err) = run(&["info", "/nonexistent/no.gguf"]);
    assert_eq!(code, 2, "{err}");
    let (code, _, _) = run(&["help"]);
    assert_eq!(code, 0);
    let (code, out, _) = run(&["--version"]);
    assert_eq!(code, 0);
    assert!(out.contains(env!("CARGO_PKG_VERSION")), "{out}");
}
