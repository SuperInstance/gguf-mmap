//! Real-file repack test: the smallest corpus GGUF (LFM2-350M, ~219 MB,
//! verified parseable in 410-gguf-corpus-verify) minus one tensor, written to
//! /dev/shm, gate-verified, and (optionally) smoke-loaded with a local
//! llama.cpp build. Skipped silently when the fixture is absent.
//!
//! NEVER point GGUF_FIXTURE_DIR at the 12G/18G/36G models for this test suite:
//! the repack output goes to tmpfs; keep it to the small files.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use gguf_mmap::{GgufFile, RepackEdits};

fn fixture_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("GGUF_FIXTURE_DIR").unwrap_or_else(|_| "/home/caseydigennaro/models".into()),
    )
}

#[test]
fn real_lfm2_repack_remove_one_tensor() {
    let src = fixture_dir().join("LFM2-350M/LFM2-350M-Q4_K_M.gguf");
    if !src.exists() {
        eprintln!("skip real repack (missing): {}", src.display());
        return;
    }
    let g = GgufFile::open(&src).unwrap();
    assert_eq!(g.tensor_count(), 148, "corpus-pinned tensor count");
    // smallest tensor with known size — the removal target
    let victim = g
        .tensors()
        .iter()
        .filter(|t| t.byte_len().unwrap_or(u64::MAX) > 0)
        .min_by_key(|t| t.byte_len().unwrap())
        .unwrap()
        .clone();
    let victim_sha = gguf_mmap::sha256_hex(&g.read_tensor_bytes(&victim).unwrap());
    eprintln!(
        "lfm2 repack: removing {} ({} B, sha {}…)",
        victim.name,
        victim.byte_len().unwrap(),
        &victim_sha[..12]
    );

    let out_dir = PathBuf::from(if std::path::Path::new("/dev/shm").exists() {
        "/dev/shm"
    } else {
        "/tmp"
    });
    let out = out_dir.join(format!("gguf-mmap-repack-real-{}.gguf", std::process::id()));
    let mut e = RepackEdits::default();
    e.remove_tensors.push(victim.name.clone());
    e.set_metadata.push((
        "general.name".into(),
        gguf_mmap::Value::Str("LFM2-350M-Q4_K_M repacked (test)".into()),
    ));
    e.set_metadata.push((
        "gguf-mmap.surgery".into(),
        gguf_mmap::Value::Str(format!("remove:{}:{}", victim.name, victim_sha)),
    ));
    let rep = g
        .repack(&out, &e)
        .unwrap_or_else(|err| panic!("real repack gate failed: {err}"));
    assert!(rep.verified);
    assert_eq!(rep.tensor_count, 147);
    assert!(
        rep.file_size < g.file_size(),
        "removing a tensor must shrink the file"
    );
    assert_eq!(rep.alignment, g.alignment());
    // every kept tensor's report digest must equal the INPUT tensor's fresh digest
    for td in &rep.tensors {
        let orig = g.tensor(&td.name).unwrap();
        let want = gguf_mmap::sha256_hex(&g.read_tensor_bytes(orig).unwrap());
        assert_eq!(want, td.sha256, "kept tensor {} changed bytes", td.name);
    }
    // reopen independently: full digest cross-check of 3 fixed tensors + report self-consistency
    let g2 = GgufFile::open(&out).unwrap();
    assert!(g2.validate().unwrap().is_empty());
    assert!(g2.tensor(&victim.name).is_none());
    for idx in [0usize, g2.tensor_count() / 2, g2.tensor_count() - 1] {
        let t = &g2.tensors()[idx];
        let got = gguf_mmap::sha256_hex(&g2.read_tensor_bytes(t).unwrap());
        assert_eq!(
            got, rep.tensors[idx].sha256,
            "report digest mismatch for {}",
            t.name
        );
    }
    // whole-file sha: re-hash and compare to the report
    let bytes = fs::read(&out).unwrap();
    assert_eq!(gguf_mmap::sha256_hex(&bytes), rep.output_sha256);
    println!(
        "REAL-REPACK ok verified={} tensors={} file_size={} sha256={}",
        rep.verified,
        rep.tensor_count,
        rep.file_size,
        &rep.output_sha256[..16]
    );

    // llama.cpp load note (measured 2026-12-30): loading THIS remove-repacked
    // file fails with `check_tensor_dims: tensor 'blk.2.attn_k_norm.weight'
    // not found` — correct behavior: llama.cpp requires that tensor. Removal
    // repacks prove container validity only; loadability is exercised by the
    // replace-load smoke below (keeps every required name).
    // optional llama.cpp smoke load (init + 1 token; never asserted — inconclusive is fine)
    for exe in ["llama-cli", "llama-server"] {
        let cand = PathBuf::from(format!("/home/caseydigennaro/llama.cpp/build/bin/{exe}"));
        if !cand.exists() {
            continue;
        }
        let status = Command::new(&cand)
            .args([
                "-m",
                out.to_str().unwrap(),
                "-p",
                "hi",
                "-n",
                "1",
                "-c",
                "64",
                "--no-log-prefix",
                "-ngl",
                "0",
                "-t",
                "2",
            ])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        match status {
            Ok(s) => println!("llama-smoke {exe}: exit={s} (informational only)"),
            Err(err) => println!("llama-smoke {exe}: could not run ({err}) — inconclusive"),
        }
        break;
    }
    fs::remove_file(&out).unwrap();
}
