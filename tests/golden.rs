//! Golden tests: build GGUF files in memory, parse them back, patch, undo.

use gguf_mmap::*;
use std::io::Write;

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

/// Build a tiny but complete GGUF v3: mixed metadata types, one f32 tensor
/// (dims [3,2]) and one f16 tensor (4), alignment 32.
fn build_gguf() -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(b"GGUF");
    f.extend(u32b(3)); // version
    f.extend(u64b(2)); // tensor_count
    f.extend(u64b(6)); // kv_count
    f.extend(s("general.architecture"));
    f.extend(u32b(8));
    f.extend(s("test"));
    f.extend(s("general.alignment"));
    f.extend(u32b(4));
    f.extend(u32b(32));
    f.extend(s("test.u8"));
    f.extend(u32b(0));
    f.push(7);
    f.extend(s("test.i64"));
    f.extend(u32b(11));
    f.extend((-42i64).to_le_bytes().to_vec());
    f.extend(s("test.f64"));
    f.extend(u32b(12));
    f.extend(3.5f64.to_le_bytes().to_vec());
    f.extend(s("test.arr"));
    f.extend(u32b(9));
    f.extend(u32b(4));
    f.extend(u64b(3));
    f.extend(u32b(0x11u32));
    f.extend(u32b(0x22));
    f.extend(u32b(0x33));
    f.extend(s("a.weight"));
    f.extend(u32b(2));
    f.extend(u64b(3));
    f.extend(u64b(2));
    f.extend(u32b(0));
    f.extend(u64b(0));
    f.extend(s("b.bias"));
    f.extend(u32b(1));
    f.extend(u64b(4));
    f.extend(u32b(1));
    f.extend(u64b(64));
    while f.len() % 32 != 0 {
        f.push(0);
    }
    let data_start = f.len();
    assert_eq!(data_start % 32, 0);
    for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
        f.extend(v.to_le_bytes().to_vec());
    }
    while f.len() - data_start < 64 {
        f.push(0);
    }
    for v in [0.5f32, -1.0, 2.0, -0.25] {
        f.extend(f32_to_f16(v).to_le_bytes().to_vec());
    }
    f
}

fn tmp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("gguf_mmap_test_{}_{}", std::process::id(), name));
    std::fs::File::create(&p).unwrap().write_all(bytes).unwrap();
    p
}

#[test]
fn parse_golden() {
    let p = tmp("golden.gguf", &build_gguf());
    let g = GgufFile::open(&p).unwrap();
    assert_eq!(g.version(), 3);
    assert_eq!(g.alignment(), 32);
    assert_eq!(g.tensor_count(), 2);
    assert_eq!(g.architecture(), Some("test"));
    assert_eq!(g.file_size(), std::fs::metadata(&p).unwrap().len());
    assert!(matches!(g.get("test.u8"), Some(Value::U8(7))));
    assert!(matches!(g.get("test.i64"), Some(Value::I64(-42))));
    assert!(matches!(g.get("test.f64"), Some(v) if v.as_f64() == Some(3.5)));
    let arr = g.get("test.arr").unwrap().as_array().unwrap();
    assert_eq!(arr.len(), 3);
    assert!(matches!(arr[0], Value::U32(0x11)));
    let a = g.tensor("a.weight").unwrap();
    assert_eq!(a.dims, vec![3, 2]);
    assert_eq!(a.dtype, DType::F32);
    assert_eq!(a.byte_len(), Some(24));
    let vals = g.read_tensor_f32(a).unwrap();
    assert_eq!(vals, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = g.tensor("b.bias").unwrap();
    assert_eq!(b.dtype, DType::F16);
    let bv = g.read_tensor_f16_as_f32(b).unwrap();
    assert_eq!(bv, vec![0.5, -1.0, 2.0, -0.25]);
    assert!(g.validate().unwrap().is_empty());
    std::fs::remove_file(&p).ok();
}

#[test]
fn read_bytes_bounded() {
    let p = tmp("readbytes.gguf", &build_gguf());
    let g = GgufFile::open(&p).unwrap();
    assert_eq!(g.read_bytes(0, 4).unwrap(), b"GGUF".to_vec());
    // tensor data through read_bytes matches the typed read
    let a = g.tensor("a.weight").unwrap();
    let raw = g
        .read_bytes(g.tensor_abs_offset(a), a.byte_len().unwrap() as usize)
        .unwrap();
    assert_eq!(raw, g.read_tensor_bytes(a).unwrap());
    // bounds: len past EOF -> OutOfBounds
    assert!(matches!(
        g.read_bytes(g.file_size() - 2, 10),
        Err(Error::OutOfBounds { .. })
    ));
    assert!(matches!(
        g.read_bytes(g.file_size() + 1, 0),
        Err(Error::OutOfBounds { .. })
    ));
    std::fs::remove_file(&p).ok();
}

#[test]
fn error_cases() {
    let p = tmp("badmagic", b"XXXXrest-of-file-padding-padding!!");
    assert!(matches!(GgufFile::open(&p), Err(Error::BadMagic(_))));
    std::fs::remove_file(&p).ok();
    let p = tmp("bigendian", b"FGUGrest-of-file-padding-padding!!");
    assert!(matches!(GgufFile::open(&p), Err(Error::BigEndian)));
    std::fs::remove_file(&p).ok();
    let mut f = Vec::new();
    f.extend_from_slice(b"GGUF");
    f.extend(u32b(1));
    f.extend(u64b(0));
    f.extend(u64b(0));
    let p = tmp("v1", &f);
    assert!(matches!(
        GgufFile::open(&p),
        Err(Error::UnsupportedVersion(1))
    ));
    std::fs::remove_file(&p).ok();
    let p = tmp("trunc", b"GGUF\x03\x00");
    assert!(matches!(GgufFile::open(&p), Err(Error::Truncated)));
    std::fs::remove_file(&p).ok();
    let mut f = Vec::new();
    f.extend_from_slice(b"GGUF");
    f.extend(u32b(3));
    f.extend(u64b(0));
    f.extend(u64b(1));
    f.extend(s("k"));
    f.extend(u32b(7));
    f.push(2);
    while f.len() % 32 != 0 {
        f.push(0);
    }
    let p = tmp("badbool", &f);
    assert!(matches!(GgufFile::open(&p), Err(Error::InvalidBool(2))));
    std::fs::remove_file(&p).ok();
    let mut f = Vec::new();
    f.extend_from_slice(b"GGUF");
    f.extend(u32b(3));
    f.extend(u64b(0));
    f.extend(u64b(1));
    f.extend(s("k"));
    f.extend(u32b(13));
    f.extend(u64b(0));
    while f.len() % 32 != 0 {
        f.push(0);
    }
    let p = tmp("badtype", &f);
    assert!(matches!(
        GgufFile::open(&p),
        Err(Error::UnknownValueType(13))
    ));
    std::fs::remove_file(&p).ok();
    // tensor data past EOF -> OutOfBounds on read + validate
    let mut f = Vec::new();
    f.extend_from_slice(b"GGUF");
    f.extend(u32b(3));
    f.extend(u64b(1));
    f.extend(u64b(1));
    f.extend(s("general.architecture"));
    f.extend(u32b(8));
    f.extend(s("t"));
    f.extend(s("x"));
    f.extend(u32b(1));
    f.extend(u64b(4096));
    f.extend(u32b(0));
    f.extend(u64b(0));
    while f.len() % 32 != 0 {
        f.push(0);
    }
    f.extend(vec![0u8; 64]); // data section far too small for 4096 f32
    let p = tmp("oob", &f);
    let g = GgufFile::open(&p).unwrap();
    assert!(matches!(g.validate(), Err(Error::OutOfBounds { .. })));
    assert!(matches!(
        g.read_tensor_bytes(g.tensor("x").unwrap()),
        Err(Error::OutOfBounds { .. })
    ));
    std::fs::remove_file(&p).ok();
}

#[test]
fn f16_conversions_exhaustive() {
    for bits in 0..=0xffffu32 {
        let h = bits as u16;
        let e = (h >> 10) & 0x1f;
        let m = h & 0x3ff;
        if e == 31 && m != 0 {
            continue;
        } // NaN
        let v = f16_to_f32(h);
        assert_eq!(f32_to_f16(v), h, "roundtrip failed for {h:#06x} -> {v}");
    }
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0xbc00), -1.0);
    assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
    assert_eq!(f16_to_f32(0x7bff), 65504.0);
    assert!(f16_to_f32(0x7c00).is_infinite());
    assert_eq!(bf16_to_f32(0x3f80), 1.0);
    assert_eq!(bf16_to_f32(0xbf80), -1.0);
}

#[test]
fn patch_journal_undo_verify() {
    let p = tmp("patchable.gguf", &build_gguf());
    let jp = tmp("journal", b"");
    std::fs::remove_file(&jp).ok();
    let g = GgufFile::open_rw(&p).unwrap();
    let a = g.tensor("a.weight").unwrap().clone();
    let mut j = Journal::open(&jp).unwrap();
    let newv: Vec<u8> = [7.0f32, 8.0].iter().flat_map(|x| x.to_le_bytes()).collect();
    let rec = j.patch(&g, &a, 0, &newv).unwrap();
    assert_eq!(rec.len, 8);
    assert_eq!(rec.target, "file");
    assert_eq!(j.records().len(), 1);
    let vals = g.read_tensor_f32(&a).unwrap();
    assert_eq!(&vals[..2], &[7.0, 8.0]);
    assert_eq!(vals[2], 3.0);
    assert_eq!(j.verify(&g).unwrap(), 0);
    assert!(matches!(
        j.patch(&g, &a, 20, &[0u8; 8]),
        Err(Error::OutOfBounds { .. })
    ));
    assert_eq!(j.undo_all(&g).unwrap(), 1);
    let vals = g.read_tensor_f32(&a).unwrap();
    assert_eq!(vals, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    drop(g);
    std::fs::remove_file(&p).ok();
    let bd = format!("{}.d", jp.display());
    std::fs::remove_file(&jp).ok();
    let _ = std::fs::remove_dir_all(bd);
}

#[test]
fn patch_verify_detects_outside_edit() {
    let p = tmp("patchable2.gguf", &build_gguf());
    let jp = tmp("journal2", b"");
    std::fs::remove_file(&jp).ok();
    let g = GgufFile::open_rw(&p).unwrap();
    let a = g.tensor("a.weight").unwrap().clone();
    let mut j = Journal::open(&jp).unwrap();
    j.patch(&g, &a, 0, &[1u8, 2, 3, 4]).unwrap();
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
        f.seek(SeekFrom::Start(g.tensor_abs_offset(&a))).unwrap();
        f.write_all(&[9u8, 9, 9, 9]).unwrap();
    }
    assert_eq!(j.verify(&g).unwrap(), 1);
    drop(g);
    std::fs::remove_file(&p).ok();
    let bd = format!("{}.d", jp.display());
    std::fs::remove_file(&jp).ok();
    let _ = std::fs::remove_dir_all(bd);
}

#[test]
fn journal_record_roundtrip() {
    let line = r#"{"ts":1767139200.123456,"tensor":"tok_embd.weight","file_offset":4096,"len":8,"sha256_before":"aa","sha256_after":"bb","backup_path":"/tmp/x.d/000001_tok_embd_weight_4096.bin","target":"file"}"#;
    let r = gguf_mmap::PatchRecord::from_json_line(line).unwrap();
    assert_eq!(r.tensor, "tok_embd.weight");
    assert_eq!(r.file_offset, 4096);
    assert_eq!(r.len, 8);
    assert_eq!(r.sha256_before, "aa");
    assert_eq!(r.target, "file");
}
