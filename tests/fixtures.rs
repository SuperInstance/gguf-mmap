//! Integration tests against real GGUF files, when present.
//!
//! Skipped silently when `GGUF_FIXTURE_DIR` (default `/home/caseydigennaro/models`)
//! or an individual file does not exist — CI and crates.io users will not have
//! 8 GB model files lying around, and that is fine.

use gguf_mmap::*;
use std::path::{Path, PathBuf};

fn fixture_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("GGUF_FIXTURE_DIR").unwrap_or_else(|_| "/home/caseydigennaro/models".into()),
    )
}

fn try_open(rel: &str) -> Option<(PathBuf, GgufFile)> {
    let p = fixture_dir().join(rel);
    if !p.exists() {
        eprintln!("skip fixture (missing): {}", p.display());
        return None;
    }
    match GgufFile::open(&p) {
        Ok(g) => Some((p, g)),
        Err(e) => panic!("{} failed to parse: {e}", p.display()),
    }
}

fn check_invariants(p: &Path, g: &GgufFile) {
    assert!(
        g.version() == 2 || g.version() == 3,
        "{}: version {}",
        p.display(),
        g.version()
    );
    assert!(g.data_start() % g.alignment() == 0);
    assert!(g.data_start() <= g.file_size());
    let warns = g
        .validate()
        .unwrap_or_else(|e| panic!("{}: validate failed: {e}", p.display()));
    for w in &warns {
        eprintln!(
            "warning [{}]: {w}",
            p.file_name().unwrap().to_string_lossy()
        );
    }
    assert!(
        g.tensors()
            .iter()
            .any(|t| t.name.ends_with("token_embd.weight") || t.name.contains("embd")),
        "{}: no embedding tensor found",
        p.display()
    );
}

#[test]
fn real_dory2_bf16() {
    let Some((p, g)) = try_open("Dory2.0-4B-GGUF/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf") else {
        return;
    };
    check_invariants(&p, &g);
    assert!(g.architecture().is_some());
    // bf16 embedding reads and widens
    let t = g
        .tensors()
        .iter()
        .find(|t| t.name.ends_with("token_embd.weight"))
        .unwrap();
    if t.dtype == DType::BF16 {
        let first = &g.read_tensor_bf16_as_f32(t).unwrap()[..16];
        assert!(first.iter().all(|v| v.is_finite()));
    }
    eprintln!(
        "dory2: arch={:?} tensors={} align={} data_start={} size={}",
        g.architecture(),
        g.tensor_count(),
        g.alignment(),
        g.data_start(),
        g.file_size()
    );
}

#[test]
fn real_lfm2_q4km() {
    let Some((p, g)) = try_open("LFM2-350M/LFM2-350M-Q4_K_M.gguf") else {
        return;
    };
    check_invariants(&p, &g);
    // Q4_K + Q6_K mixture: dtype histogram must all be known types
    let unknown: Vec<_> = g.tensors().iter().filter(|t| !t.dtype.is_known()).collect();
    assert!(
        unknown.is_empty(),
        "{}: unknown dtypes: {:?}",
        p.display(),
        unknown
            .iter()
            .map(|t| (t.name.clone(), t.dtype.code))
            .collect::<Vec<_>>()
    );
    // deterministic read: same bytes twice
    let t = g.tensors().iter().find(|t| t.dtype == DType::Q4_K).unwrap();
    let b1 = g.read_tensor_bytes(t).unwrap();
    let b2 = g.read_tensor_bytes(t).unwrap();
    assert_eq!(sha256_hex(&b1), sha256_hex(&b2));
    assert_eq!(b1.len() as u64, t.byte_len().unwrap());
    eprintln!(
        "lfm2: tensors={} file_type={:?}",
        g.tensor_count(),
        g.file_type()
    );
}

#[test]
fn real_qwen3_small_bf16() {
    let Some((p, g)) = try_open("Qwen3-0.6B-GGUF/qwen3-0.6b-bf16.gguf") else {
        return;
    };
    check_invariants(&p, &g);
    // tokenizer metadata: string arrays must parse
    let toks = g.get("tokenizer.ggml.tokens").and_then(Value::as_str_vec);
    assert!(
        toks.as_ref().map(|t| !t.is_empty()).unwrap_or(false),
        "tokenizer tokens missing"
    );
    eprintln!(
        "qwen3-0.6b: arch={:?} tokens={:?} ctx={:?}",
        g.architecture(),
        toks.as_ref().map(|t| t.len()),
        g.get("block_size")
    );
}

#[test]
fn real_qwen3_coder_q4km_bigfile() {
    let Some((p, g)) =
        try_open("Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf")
    else {
        return;
    };
    check_invariants(&p, &g);
    // big file: header parse must be fast and tensor count sane
    assert!(g.tensor_count() > 100);
    // read the LAST tensor fully (extent check at the far end of the file)
    let t = g
        .tensors()
        .iter()
        .filter(|t| t.byte_len().is_some())
        .max_by_key(|t| t.offset)
        .unwrap();
    let b = g.read_tensor_bytes(t).unwrap();
    assert_eq!(b.len() as u64, t.byte_len().unwrap());
    eprintln!(
        "qwen3-coder: tensors={} last={} bytes={}",
        g.tensor_count(),
        t.name,
        b.len()
    );
}
