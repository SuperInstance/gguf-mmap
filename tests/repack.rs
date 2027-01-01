//! Repack + fixture-writer integration tests (all synthetic; the real-file
//! corpus test lives in tests/repack_real.rs).

use std::fs;
use std::path::{Path, PathBuf};

use gguf_mmap::writer::{write_gguf, GgufSpec, SpecTensor};
use gguf_mmap::{GgufFile, RepackEdits, RepackError, RepackOptions, TensorSource, Value};

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gguf-mmap-repack-{}-{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// Deterministic pseudo-random tensor payload (distinct per tensor name).
fn payload(seed: u8, n: usize) -> Vec<u8> {
    let mut x = seed as u64;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 33) as u8
        })
        .collect()
}

/// Small MoE-shaped fixture: 2 experts packed 3D + router + odd-size f32 + q6_K.
fn moe_fixture(path: &Path) {
    let spec = GgufSpec {
        version: 3,
        alignment: None,
        metadata: vec![
            ("general.architecture".into(), Value::Str("testmoe".into())),
            ("general.name".into(), Value::Str("fixture".into())),
            ("testmoe.expert_count".into(), Value::U32(2)),
            ("testmoe.expert_used_count".into(), Value::U32(1)),
            (
                "tok".into(),
                Value::Array(vec![Value::Str("a".into()), Value::Str("b".into())]),
            ),
            ("flag".into(), Value::Bool(true)),
        ],
        tensors: vec![
            // [128, 1, 2] = 256 elems = exactly one q4_K block: 144 B, expert dim (2) = metadata
            SpecTensor {
                name: "blk.0.ffn_gate_exps.weight".into(),
                dims: vec![128, 1, 2],
                dtype: gguf_mmap::DType::Q4_K,
                data: payload(1, 144),
            },
            SpecTensor {
                name: "blk.0.ffn_gate_inp.weight".into(),
                dims: vec![4, 2],
                dtype: gguf_mmap::DType::F32,
                data: payload(2, 32),
            },
            // 7 f32 elems = 28 B: odd size, forces inter-tensor padding
            SpecTensor {
                name: "odd.weight".into(),
                dims: vec![7],
                dtype: gguf_mmap::DType::F32,
                data: payload(3, 28),
            },
            SpecTensor {
                name: "tail.weight".into(),
                dims: vec![256],
                dtype: gguf_mmap::DType::Q6_K,
                data: payload(4, 210),
            },
        ],
    };
    write_gguf(path, &spec).unwrap();
}

#[test]
fn fixture_round_trip() {
    let d = tmpdir("rt");
    let p = d.join("f.gguf");
    moe_fixture(&p);
    let g = GgufFile::open(&p).unwrap();
    assert_eq!(g.path(), Some(p.as_path()));
    assert_eq!(g.version(), 3);
    assert_eq!(g.alignment(), 32);
    assert_eq!(g.tensor_count(), 4);
    assert_eq!(
        g.validate().unwrap(),
        Vec::<String>::new(),
        "fixture must validate clean"
    );
    assert_eq!(g.get("testmoe.expert_count").unwrap().as_u64(), Some(2));
    assert_eq!(g.get("tok").unwrap().as_str_vec().unwrap(), vec!["a", "b"]);
    // repack with no edits: same tensor bytes, gate passes
    let out = d.join("copy.gguf");
    let rep = g.repack(&out, &RepackEdits::default()).unwrap();
    assert!(rep.verified);
    let g2 = GgufFile::open(&out).unwrap();
    assert_eq!(g2.tensor_count(), 4);
    for (a, b) in g.tensors().iter().zip(g2.tensors()) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.dims, b.dims);
        assert_eq!(
            g.read_tensor_bytes(a).unwrap(),
            g2.read_tensor_bytes(b).unwrap()
        );
    }
    // all spot digests too
    let rep2 = g
        .repack_with(
            &out,
            &RepackEdits::default(),
            &RepackOptions {
                spot_digests: usize::MAX,
            },
        )
        .unwrap();
    assert_eq!(rep2.spot_checked, 4);
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn repack_remove_tensor() {
    let d = tmpdir("rm");
    let p = d.join("f.gguf");
    moe_fixture(&p);
    let g = GgufFile::open(&p).unwrap();
    let keep = g
        .tensors()
        .iter()
        .filter(|t| t.name != "tail.weight")
        .map(|t| {
            (
                t.name.clone(),
                gguf_mmap::sha256_hex(&g.read_tensor_bytes(t).unwrap()),
            )
        })
        .collect::<Vec<_>>();
    let out = d.join("r.gguf");
    let mut e = RepackEdits::default();
    e.remove_tensors.push("tail.weight".into());
    let rep = g.repack(&out, &e).unwrap();
    assert!(rep.verified);
    assert_eq!(rep.tensor_count, 3);
    assert!(rep.file_size < g.file_size());
    assert!(!rep.tensors.iter().any(|t| t.name == "tail.weight"));
    // every kept tensor digest identical to the input's
    let g2 = GgufFile::open(&out).unwrap();
    let mut got = Vec::new();
    for t in g2.tensors() {
        got.push((
            t.name.clone(),
            gguf_mmap::sha256_hex(&g2.read_tensor_bytes(t).unwrap()),
        ));
    }
    assert_eq!(got, keep);
    // offsets all 32-aligned, sequential-gap sane
    for t in g2.tensors() {
        assert_eq!(t.offset % 32, 0, "{} offset {}", t.name, t.offset);
    }
    // unknown tensor name is a hard error, not a silent no-op
    let mut e2 = RepackEdits::default();
    e2.remove_tensors.push("nope.weight".into());
    assert!(matches!(
        g.repack(d.join("x.gguf"), &e2),
        Err(RepackError::UnknownTensor(_))
    ));
    assert!(!d.join("x.gguf").exists());
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn repack_replace_tensor_data() {
    let d = tmpdir("repl");
    let p = d.join("f.gguf");
    let q = d.join("g.gguf");
    moe_fixture(&p);
    write_gguf(
        &q,
        &GgufSpec {
            tensors: vec![SpecTensor {
                name: "odd.weight".into(),
                dims: vec![7],
                dtype: gguf_mmap::DType::F32,
                data: payload(9, 28),
            }],
            ..Default::default()
        },
    )
    .unwrap();
    let g = GgufFile::open(&p).unwrap();
    let src = GgufFile::open(&q).unwrap();
    let before: Vec<(String, String)> = g
        .tensors()
        .iter()
        .map(|t| {
            (
                t.name.clone(),
                gguf_mmap::sha256_hex(&g.read_tensor_bytes(t).unwrap()),
            )
        })
        .collect();
    let out = d.join("r.gguf");
    let mut e = RepackEdits::default();
    e.replace_tensors.push((
        "odd.weight".into(),
        TensorSource::FromTensor {
            file: &src,
            tensor: src.tensors()[0].clone(),
        },
    ));
    let rep = g.repack(&out, &e).unwrap();
    assert!(rep.verified);
    let g2 = GgufFile::open(&out).unwrap();
    let after: Vec<(String, String)> = g2
        .tensors()
        .iter()
        .map(|t| {
            (
                t.name.clone(),
                gguf_mmap::sha256_hex(&g2.read_tensor_bytes(t).unwrap()),
            )
        })
        .collect();
    // exactly one tensor's digest changed — the replaced one — and matches src
    let changed: Vec<_> = before
        .iter()
        .zip(&after)
        .filter(|(a, b)| a != b)
        .map(|(_, b)| b.0.clone())
        .collect();
    assert_eq!(changed, vec!["odd.weight".to_string()]);
    let src_sha = gguf_mmap::sha256_hex(&src.read_tensor_bytes(&src.tensors()[0]).unwrap());
    assert_eq!(
        g2.tensor("odd.weight")
            .and_then(|_| after.iter().find(|(n, _)| n == "odd.weight"))
            .unwrap()
            .1,
        src_sha
    );
    // Bytes source + size mismatch rejection
    let mut e2 = RepackEdits::default();
    e2.replace_tensors
        .push(("odd.weight".into(), TensorSource::Bytes(vec![7u8; 27])));
    assert!(matches!(
        g.repack(d.join("y.gguf"), &e2),
        Err(RepackError::BadReplaceSize { .. })
    ));
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn metadata_update_and_contradiction() {
    let d = tmpdir("meta");
    let p = d.join("f.gguf");
    moe_fixture(&p);
    let g = GgufFile::open(&p).unwrap();
    // valid update + add + remove
    let out = d.join("r.gguf");
    let mut e = RepackEdits::default();
    e.set_metadata
        .push(("general.name".into(), Value::Str("repacked".into())));
    e.set_metadata.push((
        "expert-forge.surgery".into(),
        Value::Str("test: none".into()),
    ));
    e.remove_metadata.push("flag".into());
    let rep = g.repack(&out, &e).unwrap();
    assert!(rep.verified);
    let g2 = GgufFile::open(&out).unwrap();
    assert_eq!(g2.get("general.name").unwrap().as_str(), Some("repacked"));
    assert_eq!(
        g2.get("expert-forge.surgery").unwrap().as_str(),
        Some("test: none")
    );
    assert!(g2.get("flag").is_none());
    // contradiction: fake expert_count vs packed-3D dim2 / router dims
    let mut e2 = RepackEdits::default();
    e2.set_metadata
        .push(("testmoe.expert_count".into(), Value::U32(3)));
    match g.repack(d.join("z.gguf"), &e2) {
        Err(RepackError::MetadataContradiction {
            key,
            metadata,
            tensor_dim,
            ..
        }) => {
            assert_eq!(key, "testmoe.expert_count");
            assert_eq!(metadata, 3);
            assert_eq!(tensor_dim, 2);
        }
        other => panic!("expected contradiction, got {other:?}"),
    }
    assert!(
        !d.join("z.gguf").exists(),
        "contradictory repack must not write"
    );
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn rename_and_conflicts() {
    let d = tmpdir("ren");
    let p = d.join("f.gguf");
    moe_fixture(&p);
    let g = GgufFile::open(&p).unwrap();
    let out = d.join("r.gguf");
    let mut e = RepackEdits::default();
    e.rename_tensors
        .push(("odd.weight".into(), "renamed.weight".into()));
    let rep = g.repack(&out, &e).unwrap();
    assert!(rep.verified);
    let g2 = GgufFile::open(&out).unwrap();
    assert!(g2.tensor("renamed.weight").is_some() && g2.tensor("odd.weight").is_none());
    // renamed data must survive byte-identical
    let a = gguf_mmap::sha256_hex(
        &g.read_tensor_bytes(g.tensor("odd.weight").unwrap())
            .unwrap(),
    );
    let b = gguf_mmap::sha256_hex(
        &g2.read_tensor_bytes(g2.tensor("renamed.weight").unwrap())
            .unwrap(),
    );
    assert_eq!(a, b);
    // collision with an existing name must fail
    let mut e2 = RepackEdits::default();
    e2.rename_tensors
        .push(("odd.weight".into(), "tail.weight".into()));
    assert!(matches!(
        g.repack(d.join("c.gguf"), &e2),
        Err(RepackError::ConflictingEdits(_))
    ));
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn alignment_odd_tensor_padded() {
    // odd.weight is 28 B; tail.weight must start 32-aligned after padding.
    let d = tmpdir("align");
    let p = d.join("f.gguf");
    moe_fixture(&p);
    let g = GgufFile::open(&p).unwrap();
    let out = d.join("r.gguf");
    let rep = g.repack(&out, &RepackEdits::default()).unwrap();
    let odd = rep.tensors.iter().find(|t| t.name == "odd.weight").unwrap();
    let tail = rep
        .tensors
        .iter()
        .find(|t| t.name == "tail.weight")
        .unwrap();
    assert_eq!(odd.byte_len, 28);
    assert_eq!(tail.offset % 32, 0);
    assert_eq!(odd.offset % 32, 0);
    assert_eq!(
        tail.offset,
        (odd.offset + odd.byte_len).next_multiple_of(32)
    );
    assert_eq!(
        tail.offset - odd.offset,
        32,
        "28 B tensor must push next offset by one full block"
    );
    // custom alignment honored (16)
    let out16 = d.join("a16.gguf");
    let mut e = RepackEdits::default();
    e.set_metadata
        .push(("general.alignment".into(), Value::U32(16)));
    let rep16 = g.repack(&out16, &e).unwrap();
    assert_eq!(rep16.alignment, 16);
    assert_eq!(
        rep16
            .tensors
            .iter()
            .find(|t| t.name == "tail.weight")
            .unwrap()
            .offset
            % 16,
        0
    );
    let g16 = GgufFile::open(&out16).unwrap();
    assert_eq!(g16.alignment(), 16);
    assert!(g16.validate().unwrap().is_empty());
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn writer_input_validation() {
    let d = tmpdir("wv");
    // data length mismatch
    let bad = GgufSpec {
        tensors: vec![SpecTensor {
            name: "t".into(),
            dims: vec![8],
            dtype: gguf_mmap::DType::Q4_K,
            data: vec![0u8; 5],
        }],
        ..Default::default()
    };
    assert!(write_gguf(d.join("b.gguf"), &bad).is_err());
    // duplicate tensor name
    let dup = GgufSpec {
        tensors: vec![
            SpecTensor {
                name: "t".into(),
                dims: vec![1],
                dtype: gguf_mmap::DType::F32,
                data: vec![0u8; 4],
            },
            SpecTensor {
                name: "t".into(),
                dims: vec![1],
                dtype: gguf_mmap::DType::F32,
                data: vec![0u8; 4],
            },
        ],
        ..Default::default()
    };
    assert!(write_gguf(d.join("b2.gguf"), &dup).is_err());
    // heterogeneous array rejected
    let het = GgufSpec {
        metadata: vec![(
            "k".into(),
            Value::Array(vec![Value::U8(1), Value::Str("x".into())]),
        )],
        ..Default::default()
    };
    assert!(write_gguf(d.join("b3.gguf"), &het).is_err());
    // unknown dtype rejected
    let unk = GgufSpec {
        tensors: vec![SpecTensor {
            name: "t".into(),
            dims: vec![4],
            dtype: gguf_mmap::DType::new(99),
            data: vec![0u8; 4],
        }],
        ..Default::default()
    };
    assert!(write_gguf(d.join("b4.gguf"), &unk).is_err());
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn report_json_shape() {
    let d = tmpdir("json");
    let p = d.join("f.gguf");
    moe_fixture(&p);
    let g = GgufFile::open(&p).unwrap();
    let out = d.join("r.gguf");
    let mut e = RepackEdits::default();
    e.remove_tensors.push("tail.weight".into());
    let rep = g.repack(&out, &e).unwrap();
    let j = rep.to_json();
    assert!(j.starts_with("{\"schema\":\"gguf-repack/v1\""), "{j}");
    assert!(j.contains("\"verified\":true"));
    assert!(j.contains("\"removed\":[\"tail.weight\"]"));
    assert!(j.contains(&format!("\"output_sha256\":\"{}\"", rep.output_sha256)));
    // per-tensor entries with digests
    for t in &rep.tensors {
        assert!(j.contains(&format!("\"name\":\"{}\"", t.name)));
        assert_eq!(t.sha256.len(), 64);
    }
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn no_banner_byte_equality() {
    let d = tmpdir("nb");
    let a = d.join("one.gguf");
    let b = d.join("sub");
    fs::create_dir_all(&b).unwrap();
    let b = b.join("two.gguf");
    moe_fixture(&a);
    fs::copy(&a, &b).unwrap();
    let bin = env!("CARGO_BIN_EXE_gguf-inspect");
    let run = |args: &[&str]| -> String {
        let o = std::process::Command::new(bin).args(args).output().unwrap();
        assert_eq!(
            o.status.code(),
            Some(0),
            "{:?}",
            String::from_utf8_lossy(&o.stderr)
        );
        String::from_utf8(o.stdout).unwrap()
    };
    // same bytes, two paths: default banner differs (embeds path), --no-banner is identical
    let da = run(&["info", a.to_str().unwrap()]);
    let db = run(&["info", b.to_str().unwrap()]);
    assert_ne!(da, db, "default banner must embed the path");
    let na = run(&["info", a.to_str().unwrap(), "--no-banner"]);
    let nb = run(&["info", b.to_str().unwrap(), "--no-banner"]);
    assert_eq!(na, nb, "--no-banner must be byte-identical across paths");
    assert!(!na.contains("path="), "banner leaked: {na}");
    for cmd in ["meta", "tensors", "verify"] {
        let x = run(&[cmd, a.to_str().unwrap(), "--no-banner", "--no-digest"]);
        let y = run(&[cmd, b.to_str().unwrap(), "--no-banner", "--no-digest"]);
        assert_eq!(x, y, "--no-banner differs for {cmd}");
    }
    // JSON mode: path/box_label nulled
    let ja = run(&["info", a.to_str().unwrap(), "--json", "--no-banner"]);
    let jb = run(&["info", b.to_str().unwrap(), "--json", "--no-banner"]);
    assert_eq!(ja, jb);
    assert!(ja.contains("\"path\":null,\"box_label\":null"), "{ja}");
    // verify default whole-file sha matches across copies when digesting
    let va = run(&["verify", a.to_str().unwrap(), "--no-banner"]);
    let vb = run(&["verify", b.to_str().unwrap(), "--no-banner"]);
    assert_eq!(va, vb);
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn dtype_consts_and_path_accessor() {
    assert_eq!(gguf_mmap::DType::Q6_K.code, 14);
    assert_eq!(gguf_mmap::DType::MXFP4.code, 39);
    assert_eq!(gguf_mmap::DType::MXFP4.name(), Some("mxfp4"));
    assert_eq!(gguf_mmap::DType::MXFP4.byte_len(32), Some(17));
    let d = tmpdir("consts");
    let p = d.join("m.gguf");
    write_gguf(
        &p,
        &GgufSpec {
            tensors: vec![SpecTensor {
                name: "x".into(),
                dims: vec![64],
                dtype: gguf_mmap::DType::MXFP4,
                data: payload(5, 34),
            }],
            ..Default::default()
        },
    )
    .unwrap();
    let g = GgufFile::open(&p).unwrap();
    assert_eq!(g.tensors()[0].dtype, gguf_mmap::DType::MXFP4);
    assert_eq!(g.path().unwrap(), p.as_path());
    fs::remove_dir_all(&d).unwrap();
}
