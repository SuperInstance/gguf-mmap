// `gguf-demo`: the witnessed patch -> diff -> undo -> tamper-detect demo CLI
// for `gguf-mmap`'s undo journal. Thin face over `Journal::{patch,verify,undo_all}`
// — zero new dependencies, no library changes.
//
// Exit codes (fleet convention, same as `gguf-inspect` / `weight-diff`):
// 0 = ok/identical, 1 = findings (diffs, or a *detected* tamper — the demo's
// success condition for `tamper-test`), 2 = usage/IO error.
// `--json` emits the stable `gguf-demo/v1` schema.
//
// The bin adds one artifact on top of the library journal: a sidecar
// `<journal>.witness` (JSON-lines, written by this bin only) holding the
// whole-file SHA-256 before/after each patch, so `undo` and `tamper-test` can
// detect interference *outside* the journaled byte ranges — not just inside them.

use std::fs::{self, OpenOptions};
use std::io::Write as IoWrite;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{SystemTime, UNIX_EPOCH};

use gguf_mmap::{GgufFile, Journal, Sha256, TensorInfo};

const HELP: &str = "gguf-demo SUBCOMMAND [args] [options] — witnessed patch/diff/undo/tamper demo\n\n  patch FILE --tensor NAME [--scale F | --bytes HEX | --flip-bits N] [--offset O]\n        [--length L] --workdir DIR [--journal J] [--in-place] [--no-witness] [--json]\n        copy FILE into DIR (or patch the given copy with --in-place), apply one\n        witnessed journal patch (sha256 before/after + backup + whole-file witness).\n  diff A B [--json]                per-tensor byte-delta summary via gguf-mmap reads.\n  undo FILE --journal J [--json]   digest-verified restore; FAILS (exit 1) on any\n        interference since the journal was written (inside records or outside).\n  tamper-test FILE --journal J [--json]\n        poke one byte OUTSIDE the journaled ranges, then run the undo check:\n        must report TAMPER and exit 1 (the demo's money shot); then self-cleans.\n  script FILE --workdir DIR [--tensor NAME] [--json]\n        full unattended cycle: baseline sha -> patch -> verify -> diff -> undo ->\n        IDENTICAL -> tamper-test -> summary JSON.\n  help | --version\n\nExit codes: 0 = ok/identical, 1 = findings (diffs / detected tamper), 2 = error.\n";

const SCHEMA: &str = "gguf-demo/v1";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--version") {
        println!(
            "gguf-demo {} (gguf-mmap {})",
            env!("CARGO_PKG_VERSION"),
            env!("CARGO_PKG_VERSION")
        );
        return ExitCode::SUCCESS;
    }
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("help");
    let rest: Vec<&str> = args.iter().skip(1).map(|s| s.as_str()).collect();
    let out = match cmd {
        "patch" => cmd_patch(&rest),
        "diff" => cmd_diff(&rest),
        "undo" => cmd_undo(&rest),
        "tamper-test" => cmd_tamper_test(&rest),
        "script" => cmd_script(&rest),
        "help" | "--help" | "-h" => {
            eprint!("{HELP}");
            return ExitCode::SUCCESS;
        }
        other => {
            eprintln!("error: unknown subcommand {other}");
            eprint!("{HELP}");
            return ExitCode::from(2);
        }
    };
    match out {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

// --- small arg / json helpers (same idiom as gguf-inspect) ------------------

fn flag(args: &[&str], name: &str) -> bool {
    args.contains(&name)
}

fn opt_val<'a>(args: &[&'a str], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| *a == name)
        .and_then(|i| args.get(i + 1))
        .copied()
}

fn positional<'a>(args: &[&'a str], value_opts: &[&str]) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut skip = false;
    for a in args {
        if skip {
            skip = false;
            continue;
        }
        if a.starts_with("--") {
            if value_opts.contains(a) {
                skip = true;
            }
            continue;
        }
        out.push(*a);
    }
    out
}

// JSON string literal with escaping (control chars as \u00xx).
fn jq(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn opt_str(o: Option<&str>) -> String {
    o.map(jq).unwrap_or_else(|| "null".into())
}

// box-state energy label, from the `box-state` CLI when installed; null otherwise.
fn box_label_json() -> String {
    Command::new("box-state")
        .arg("label")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| jq(String::from_utf8_lossy(&o.stdout).trim()))
        .unwrap_or_else(|| "null".into())
}

fn envelope(cmd: &str, path: Option<&str>, body: &str, exit: u8) -> String {
    format!(
        "{{\"schema\":\"{SCHEMA}\",\"cmd\":\"{cmd}\",\"path\":{},\"box_label\":{},{body},\"exit\":{exit}}}",
        opt_str(path),
        box_label_json()
    )
}

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

// Whole-file SHA-256: prefer the system `sha256sum` (hardware-accelerated,
// ~GB/s on aarch64 — the demo witnesses multi-GB shards), fall back to the
// crate's streaming `Sha256` through public bounded reads when the tool is
// absent (portability; the fallback is ~1000x slower on big files).
fn file_sha256(path: &Path, g: &GgufFile) -> Result<String, String> {
    if let Ok(out) = Command::new("sha256sum").arg(path).output() {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout).into_owned();
            if let Some(hex) = text.split_whitespace().next() {
                if hex.len() == 64 && hex.bytes().all(|c| c.is_ascii_hexdigit()) {
                    return Ok(hex.to_lowercase());
                }
            }
        }
    }
    const CHUNK: usize = 4 * 1024 * 1024;
    let mut h = Sha256::new();
    let mut off = 0u64;
    while off < g.file_size() {
        let n = CHUNK.min((g.file_size() - off) as usize);
        h = h.update(&g.read_bytes(off, n).map_err(|e| e.to_string())?);
        off += n as u64;
    }
    Ok(h.finish_hex())
}

// --- whole-file witness sidecar (bin-local artifact, one JSON line per patch) --

struct Witness {
    sha_before: String,
    sha_after: String,
    #[allow(dead_code)]
    size: u64,
}

fn witness_path(journal: &Path) -> PathBuf {
    PathBuf::from(format!("{}.witness", journal.display()))
}

fn append_witness(journal: &Path, file: &Path, w: &Witness) -> Result<(), String> {
    let line = format!(
        "{{\"ts\":{:.6},\"file\":{},\"size\":{},\"sha256_file_before\":{},\"sha256_file_after\":{}}}",
        now_ts(), jq(&file.display().to_string()), w.size, jq(&w.sha_before), jq(&w.sha_after)
    );
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(witness_path(journal))
        .map_err(|e| format!("witness sidecar: {e}"))?;
    f.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
    f.write_all(b"\n").map_err(|e| e.to_string())
}

// Last witness entry recorded for the file in this journal's sidecar, if any.
fn last_witness(journal: &Path, file: &Path) -> Option<Witness> {
    let data = fs::read(witness_path(journal)).ok()?;
    let text = String::from_utf8_lossy(&data).into_owned();
    let want = file.display().to_string();
    let mut found = None;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let field = |k: &str| -> Option<String> {
            let kk = format!("\"{k}\":");
            let j = line.find(&kk)? + kk.len();
            let r = &line[j..];
            if let Some(stripped) = r.strip_prefix('"') {
                let e = stripped.find('"')?;
                Some(stripped[..e].to_string())
            } else {
                let e = r.find([',', '}'])?;
                Some(r[..e].to_string())
            }
        };
        if field("file").as_deref() != Some(want.as_str()) {
            continue;
        }
        found = Some(Witness {
            sha_before: field("sha256_file_before")?,
            sha_after: field("sha256_file_after")?,
            size: field("size")?.parse().unwrap_or(0),
        });
    }
    found
}

// A tamper verdict over a file relative to a journal (record ranges + sidecar).
struct Tamper {
    record_mismatches: usize,
    file_sha: Option<String>,
    expected_sha: Option<String>,
}

impl Tamper {
    fn detected(&self) -> bool {
        self.record_mismatches > 0
            || match (&self.file_sha, &self.expected_sha) {
                (Some(cur), Some(want)) => cur != want,
                _ => false,
            }
    }
}

fn tamper_check_at(path: &Path, g: &GgufFile, journal: &Path) -> Result<Tamper, String> {
    let j = Journal::open(journal).map_err(|e| format!("journal: {e}"))?;
    let record_mismatches = j.verify(g).map_err(|e| e.to_string())?;
    let side = last_witness(journal, path);
    let (file_sha, expected_sha) = match &side {
        Some(w) => (Some(file_sha256(path, g)?), Some(w.sha_after.clone())),
        None => (None, None),
    };
    Ok(Tamper {
        record_mismatches,
        file_sha,
        expected_sha,
    })
}

fn tamper_reason(t: &Tamper) -> String {
    let mut parts = Vec::new();
    if t.record_mismatches > 0 {
        parts.push(format!(
            "{} journaled range(s) diverge from sha256_after",
            t.record_mismatches
        ));
    }
    if let (Some(cur), Some(want)) = (&t.file_sha, &t.expected_sha) {
        if cur != want {
            parts.push(format!(
                "whole-file sha256 {} != witnessed {} (edit OUTSIDE the journal)",
                cur, want
            ));
        }
    }
    if parts.is_empty() {
        "clean".into()
    } else {
        parts.join("; ")
    }
}

fn record_json(r: &gguf_mmap::PatchRecord) -> String {
    format!(
        "{{\"ts\":{:.6},\"tensor\":{},\"file_offset\":{},\"len\":{},\"sha256_before\":{},\"sha256_after\":{},\"backup_path\":{},\"target\":{}}}",
        r.ts, jq(&r.tensor), r.file_offset, r.len, jq(&r.sha256_before), jq(&r.sha256_after), jq(&r.backup_path), jq(&r.target)
    )
}

fn hex_bytes(h: &str) -> Result<Vec<u8>, String> {
    let cleaned: String = h
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '_')
        .collect();
    let b = cleaned
        .strip_prefix("0x")
        .or_else(|| cleaned.strip_prefix("0X"))
        .unwrap_or(&cleaned);
    if b.is_empty() || b.len() % 2 != 0 || !b.as_bytes().iter().all(|c| c.is_ascii_hexdigit()) {
        return Err("bad hex (need even-length hex, e.g. 01ff803f)".into());
    }
    let mut v = Vec::with_capacity(b.len() / 2);
    for pair in b.as_bytes().chunks(2) {
        v.push(u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap());
    }
    Ok(v)
}

// --- patch ------------------------------------------------------------------

fn cmd_patch(args: &[&str]) -> Result<u8, String> {
    let vo: Vec<&str> = vec![
        "--tensor",
        "--scale",
        "--bytes",
        "--flip-bits",
        "--offset",
        "--length",
        "--workdir",
        "--journal",
    ];
    let pos = positional(args, &vo);
    let json = flag(args, "--json");
    if pos.len() != 1 {
        return Err("usage: gguf-demo patch FILE --tensor NAME [--scale F | --bytes HEX | --flip-bits N] --workdir DIR".into());
    }
    let src = Path::new(pos[0]);
    let in_place = flag(args, "--in-place");
    let workdir = opt_val(args, "--workdir").map(PathBuf::from);
    let target = if in_place {
        if !src.is_file() {
            return Err(format!("--in-place: {} is not a file", src.display()));
        }
        src.to_path_buf()
    } else {
        let wd = workdir
            .clone()
            .ok_or("need --workdir DIR (or --in-place on an already-copied file)")?;
        fs::create_dir_all(&wd).map_err(|e| e.to_string())?;
        let name = src.file_name().ok_or("bad file name")?;
        let t = wd.join(name);
        eprintln!("gguf-demo: copying {} -> {}", src.display(), t.display());
        fs::copy(src, &t).map_err(|e| format!("copy: {e}"))?;
        t
    };
    let journal = match opt_val(args, "--journal") {
        Some(j) => PathBuf::from(j),
        None => {
            let wd = workdir.unwrap_or_else(|| {
                target
                    .parent()
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("."))
            });
            wd.join(format!(
                "{}.undo",
                target.file_name().unwrap().to_string_lossy()
            ))
        }
    };
    let tensor_name = opt_val(args, "--tensor").ok_or("need --tensor NAME")?;
    let offset: u64 = opt_val(args, "--offset")
        .unwrap_or("0")
        .parse()
        .map_err(|_| "bad --offset")?;
    let mut length: usize = opt_val(args, "--length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);

    let g = GgufFile::open_rw(&target).map_err(|e| format!("open_rw: {e}"))?;
    let t: TensorInfo = g.tensor(tensor_name).cloned().ok_or_else(|| {
        format!(
            "tensor {:?} not found ({} tensors; see gguf-inspect tensors)",
            tensor_name,
            g.tensor_count()
        )
    })?;
    let tlen = t
        .byte_len()
        .ok_or_else(|| format!("tensor {} has unknown dtype size", t.name))?;
    if offset >= tlen {
        return Err(format!(
            "--offset {offset} past end of tensor ({tlen} bytes)"
        ));
    }

    let modes = [
        opt_val(args, "--scale").is_some(),
        opt_val(args, "--bytes").is_some(),
        opt_val(args, "--flip-bits").is_some(),
    ];
    if modes.iter().filter(|m| **m).count() != 1 {
        return Err("choose exactly one of --scale F | --bytes HEX | --flip-bits N".into());
    }
    let new_bytes: Vec<u8> = if let Some(hex) = opt_val(args, "--bytes") {
        let v = hex_bytes(hex)?;
        length = v.len();
        v
    } else if let Some(s) = opt_val(args, "--scale") {
        let f: f32 = s.parse().map_err(|_| "bad --scale")?;
        if t.dtype != gguf_mmap::DType::F32 {
            return Err(format!(
                "--scale needs an f32 tensor, {} is {}",
                t.name, t.dtype
            ));
        }
        if offset % 4 != 0 {
            return Err("--offset must be a multiple of 4 for --scale".into());
        }
        let elems = (length / 4).max(1);
        let want = (elems * 4).min((tlen - offset) as usize);
        let mut buf = g
            .read_tensor_chunk(&t, offset, want)
            .map_err(|e| e.to_string())?;
        for w in buf.chunks_mut(4) {
            let v = f32::from_le_bytes(w.try_into().unwrap()) * f;
            w.copy_from_slice(&v.to_le_bytes());
        }
        length = buf.len();
        buf
    } else {
        let n: usize = opt_val(args, "--flip-bits")
            .unwrap()
            .parse()
            .map_err(|_| "bad --flip-bits")?;
        if n == 0 {
            return Err("--flip-bits must be >= 1".into());
        }
        let len = n.max(length).min((tlen - offset) as usize).max(1);
        let mut buf = g
            .read_tensor_chunk(&t, offset, len)
            .map_err(|e| e.to_string())?;
        for (i, b) in buf.iter_mut().enumerate().take(n) {
            *b ^= 1 << (i % 8);
        }
        length = buf.len();
        buf
    };
    if offset + new_bytes.len() as u64 > tlen {
        return Err(format!(
            "patch of {} bytes at offset {offset} exceeds tensor length {tlen}",
            new_bytes.len()
        ));
    }

    let sha_before = if flag(args, "--no-witness") {
        None
    } else {
        Some(file_sha256(&target, &g)?)
    };

    let mut j = Journal::open(&journal).map_err(|e| format!("journal: {e}"))?;
    let rec = j
        .patch(&g, &t, offset, &new_bytes)
        .map_err(|e| format!("patch: {e}"))?;

    let w_after = match &sha_before {
        Some(before) => {
            let after = file_sha256(&target, &g)?;
            append_witness(
                &journal,
                &target,
                &Witness {
                    sha_before: before.clone(),
                    sha_after: after.clone(),
                    size: g.file_size(),
                },
            )?;
            Some((before.clone(), after))
        }
        None => None,
    };
    let _ = length;

    if json {
        let body = format!(
            "\"target\":{},\"journal\":{},\"record\":{},\"witness\":{}",
            jq(&target.display().to_string()),
            jq(&journal.display().to_string()),
            record_json(&rec),
            match &w_after {
                Some((b, a)) => format!(
                    "{{\"sha256_file_before\":{},\"sha256_file_after\":{}}}",
                    jq(b),
                    jq(a)
                ),
                None => "null".into(),
            }
        );
        println!("{}", envelope("patch", Some(pos[0]), &body, 0));
    } else {
        println!("RESULT journal={}", journal.display());
        println!("PATCHED {}", record_json(&rec));
        if let Some((b, a)) = &w_after {
            println!("RESULT witness_file_sha256_before={b}");
            println!("RESULT witness_file_sha256_after={a}");
        }
        println!("RESULT exit=0");
    }
    Ok(0)
}

// --- diff -------------------------------------------------------------------

struct TensorDelta {
    name: String,
    dtype_a: String,
    dtype_b: String,
    bytes_a: u64,
    bytes_b: u64,
    bytes_differ: u64,
    first_diff: Option<u64>,
    kind: &'static str, // "bytes" | "shape" | "only_a" | "only_b"
}

fn cmd_diff(args: &[&str]) -> Result<u8, String> {
    let pos = positional(args, &[]);
    let json = flag(args, "--json");
    if pos.len() != 2 {
        return Err("usage: gguf-demo diff A B [--json]".into());
    }
    let ga = GgufFile::open(pos[0]).map_err(|e| format!("open {}: {e}", pos[0]))?;
    let gb = GgufFile::open(pos[1]).map_err(|e| format!("open {}: {e}", pos[1]))?;
    const CHUNK: usize = 2 * 1024 * 1024;
    let mut deltas: Vec<TensorDelta> = Vec::new();
    let mut bytes_differ_total = 0u64;
    let mut only_b = 0usize;
    for ta in ga.tensors() {
        let tb = match gb.tensor(&ta.name) {
            Some(t) => t,
            None => {
                deltas.push(TensorDelta {
                    name: ta.name.clone(),
                    dtype_a: ta.dtype.to_string(),
                    dtype_b: "-".into(),
                    bytes_a: ta.byte_len().unwrap_or(0),
                    bytes_b: 0,
                    bytes_differ: 0,
                    first_diff: None,
                    kind: "only_a",
                });
                continue;
            }
        };
        if tb.dtype != ta.dtype || tb.dims != ta.dims {
            deltas.push(TensorDelta {
                name: ta.name.clone(),
                dtype_a: ta.dtype.to_string(),
                dtype_b: tb.dtype.to_string(),
                bytes_a: ta.byte_len().unwrap_or(0),
                bytes_b: tb.byte_len().unwrap_or(0),
                bytes_differ: 0,
                first_diff: None,
                kind: "shape",
            });
            continue;
        }
        let len = match (ta.byte_len(), tb.byte_len()) {
            (Some(x), Some(y)) if x == y => x,
            _ => {
                deltas.push(TensorDelta {
                    name: ta.name.clone(),
                    dtype_a: ta.dtype.to_string(),
                    dtype_b: tb.dtype.to_string(),
                    bytes_a: ta.byte_len().unwrap_or(0),
                    bytes_b: tb.byte_len().unwrap_or(0),
                    bytes_differ: 0,
                    first_diff: None,
                    kind: "shape",
                });
                continue;
            }
        };
        let mut off = 0u64;
        let mut diff = 0u64;
        let mut first = None;
        while off < len {
            let n = CHUNK.min((len - off) as usize);
            let ca = ga
                .read_tensor_chunk(ta, off, n)
                .map_err(|e| e.to_string())?;
            let cb = gb
                .read_tensor_chunk(tb, off, n)
                .map_err(|e| e.to_string())?;
            if ca.len() != cb.len() {
                return Err(format!("short read at {}+{off}", ta.name));
            }
            for i in 0..ca.len() {
                if ca[i] != cb[i] {
                    diff += 1;
                    if first.is_none() {
                        first = Some(off + i as u64);
                    }
                }
            }
            off += n as u64;
        }
        bytes_differ_total += diff;
        if diff > 0 {
            deltas.push(TensorDelta {
                name: ta.name.clone(),
                dtype_a: ta.dtype.to_string(),
                dtype_b: tb.dtype.to_string(),
                bytes_a: len,
                bytes_b: len,
                bytes_differ: diff,
                first_diff: first,
                kind: "bytes",
            });
        }
    }
    for tb in gb.tensors() {
        if ga.tensor(&tb.name).is_none() {
            only_b += 1;
            deltas.push(TensorDelta {
                name: tb.name.clone(),
                dtype_a: "-".into(),
                dtype_b: tb.dtype.to_string(),
                bytes_a: 0,
                bytes_b: tb.byte_len().unwrap_or(0),
                bytes_differ: 0,
                first_diff: None,
                kind: "only_b",
            });
        }
    }
    let verdict = if deltas.is_empty() {
        "IDENTICAL"
    } else {
        "DIFFERS"
    };
    let exit: u8 = if deltas.is_empty() { 0 } else { 1 };
    if json {
        let items: Vec<String> = deltas.iter().map(|d| format!(
            "{{\"name\":{},\"kind\":\"{}\",\"dtype_a\":{},\"dtype_b\":{},\"bytes_a\":{},\"bytes_b\":{},\"bytes_differ\":{},\"first_diff_in_tensor\":{}}}",
            jq(&d.name), d.kind, jq(&d.dtype_a), jq(&d.dtype_b), d.bytes_a, d.bytes_b, d.bytes_differ,
            d.first_diff.map(|v| v.to_string()).unwrap_or_else(|| "null".into()))).collect();
        let body = format!(
            "\"a\":{},\"b\":{},\"tensors_a\":{},\"tensors_b\":{},\"tensors_differ\":{},\"bytes_differ_total\":{},\"only_a\":{},\"only_b\":{},\"verdict\":{},\"tensors\":[{}]",
            jq(pos[0]), jq(pos[1]), ga.tensor_count(), gb.tensor_count(), deltas.len(), bytes_differ_total,
            deltas.iter().filter(|d| d.kind == "only_a").count(), only_b, jq(verdict), items.join(","));
        println!("{}", envelope("diff", Some(pos[0]), &body, exit));
    } else {
        println!("# gguf-demo v1 diff");
        for d in &deltas {
            let fd = d
                .first_diff
                .map(|v| format!(" first_diff_offset={v}"))
                .unwrap_or_default();
            println!(
                "DIFF tensor={} kind={} dtype={} -> {} bytes={} differ={}{}",
                d.name, d.kind, d.dtype_a, d.dtype_b, d.bytes_a, d.bytes_differ, fd
            );
        }
        println!(
            "RESULT tensors_a={} tensors_b={} tensors_differ={} bytes_differ_total={}",
            ga.tensor_count(),
            gb.tensor_count(),
            deltas.len(),
            bytes_differ_total
        );
        println!("RESULT verdict={verdict}");
        println!("RESULT exit={exit}");
    }
    Ok(exit)
}

// --- undo (digest-verified restore, loud tamper failure) ---------------------

fn cmd_undo(args: &[&str]) -> Result<u8, String> {
    let pos = positional(args, &["--journal"]);
    let json = flag(args, "--json");
    if pos.len() != 1 || opt_val(args, "--journal").is_none() {
        return Err("usage: gguf-demo undo FILE --journal J".into());
    }
    let file = PathBuf::from(pos[0]);
    let journal = PathBuf::from(opt_val(args, "--journal").unwrap());
    let g = GgufFile::open_rw(&file).map_err(|e| format!("open_rw: {e}"))?;
    let t = tamper_check_at(&file, &g, &journal)?;
    let sha_patched = t.file_sha.clone();
    if t.detected() {
        let msg = format!(
            "TAMPER DETECTED before undo: {}. Refusing to restore blind.",
            tamper_reason(&t)
        );
        if json {
            println!(
                "{}",
                envelope(
                    "undo",
                    Some(pos[0]),
                    &format!("\"tamper\":true,\"reason\":{},\"restored\":0", jq(&msg)),
                    1
                )
            );
        } else {
            println!("TAMPER {msg}");
            println!("RESULT tamper=true");
            println!("RESULT exit=1");
        }
        eprintln!("gguf-demo: {msg}");
        return Ok(1);
    }
    let j = Journal::open(&journal).map_err(|e| format!("journal: {e}"))?;
    let restored = j.undo_all(&g).map_err(|e| format!("undo_all: {e}"))?;
    let sha_after_undo = file_sha256(&file, &g)?;
    let baseline = last_witness(&journal, &file).map(|w| w.sha_before);
    let identical = match &baseline {
        Some(b) => sha_after_undo == *b,
        None => true,
    };
    if json {
        println!("{}", envelope("undo", Some(pos[0]), &format!(
            "\"tamper\":false,\"restored\":{},\"sha256_after_undo\":{},\"baseline_sha256\":{},\"identical_to_baseline\":{}",
            restored, jq(&sha_after_undo), opt_str(baseline.as_deref()), identical), 0));
    } else {
        println!("RESULT restored={restored}");
        println!("RESULT sha256_after_undo={sha_after_undo}");
        if let Some(b) = &sha_patched {
            println!("RESULT sha256_patched_state={b}");
        }
        match &baseline {
            Some(bs) => println!("RESULT baseline_sha256={bs} identical={identical}"),
            None => println!("RESULT baseline_sha256=none (--no-witness)"),
        }
        println!("RESULT exit=0");
    }
    Ok(0)
}

// --- tamper-test -------------------------------------------------------------

// Pick one absolute file offset that is (a) inside the file, (b) not inside any
// journaled record range. Returns (abs, original_byte).
fn pick_outside_offset(g: &GgufFile, journal: &Path) -> Result<(u64, u8), String> {
    let j = Journal::open(journal).map_err(|e| e.to_string())?;
    let recs = j.records();
    let in_record = |off: u64| {
        recs.iter()
            .any(|r| r.file_offset <= off && off < r.file_offset + r.len as u64)
    };
    let last_rec_end = recs.iter().map(|r| r.file_offset + r.len as u64).max();
    let mut cands: Vec<u64> = Vec::new();
    if let Some(e) = last_rec_end {
        if e < g.file_size() {
            cands.push(e);
        }
    }
    cands.push(g.file_size() - 1);
    cands.push(g.data_start());
    for c in cands {
        if !in_record(c) {
            let b = g.read_bytes(c, 1).map_err(|e| e.to_string())?[0];
            return Ok((c, b));
        }
    }
    let mut off = g.data_start();
    while off < g.file_size() {
        if !in_record(off) {
            let b = g.read_bytes(off, 1).map_err(|e| e.to_string())?[0];
            return Ok((off, b));
        }
        off += 1;
    }
    Err("every data byte is inside a journal record; cannot poke outside".into())
}

fn poke(path: &Path, off: u64, byte: u8) -> Result<(), String> {
    use std::os::unix::fs::FileExt;
    let f = OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    f.write_at(&[byte], off).map_err(|e| e.to_string())?;
    Ok(())
}

// Run a subcommand as a child of ourselves with --json so its human output
// never pollutes `script --json` stdout (which must be exactly one object).
// Returns the subcommand's fleet exit code.
fn sub_child(cmd: &str, args: &[String]) -> Result<u8, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut argv: Vec<String> = vec![cmd.to_string()];
    argv.extend(args.iter().cloned());
    argv.push("--json".to_string());
    let out = Command::new(exe)
        .args(&argv)
        .output()
        .map_err(|e| format!("spawn {cmd}: {e}"))?;
    Ok(match out.status.code() {
        Some(0) => 0,
        Some(1) => 1,
        Some(2) => 2,
        Some(c) => return Err(format!("{cmd}: unexpected exit {c}")),
        None => return Err(format!("{cmd}: killed by signal")),
    })
}

fn cmd_tamper_test(args: &[&str]) -> Result<u8, String> {
    let pos = positional(args, &["--journal"]);
    let json = flag(args, "--json");
    if pos.len() != 1 || opt_val(args, "--journal").is_none() {
        return Err("usage: gguf-demo tamper-test FILE --journal J".into());
    }
    let file = PathBuf::from(pos[0]);
    let journal = PathBuf::from(opt_val(args, "--journal").unwrap());
    let g = GgufFile::open_rw(&file).map_err(|e| format!("open_rw: {e}"))?;
    let pre = tamper_check_at(&file, &g, &journal)?;
    if pre.detected() {
        return Err(
            "precondition: file already tampered before the test; start from a clean journal"
                .into(),
        );
    }
    let (off, orig) = pick_outside_offset(&g, &journal)?;
    let new = orig ^ 0xA5;
    let baseline = last_witness(&journal, &file).map(|w| w.sha_before.clone());
    poke(&file, off, new)?;
    let t = tamper_check_at(&file, &g, &journal)?;
    // Self-clean regardless of outcome: restore the poked byte, then undo the journal.
    poke(&file, off, orig)?;
    let mut restored = 0usize;
    let mut final_identical = false;
    if t.detected() {
        // Undo now runs on a byte-exact post-patch state, so it must succeed and
        // bring the file back to the witnessed baseline.
        let gg = GgufFile::open_rw(&file).map_err(|e| format!("reopen: {e}"))?;
        let j = Journal::open(&journal).map_err(|e| e.to_string())?;
        restored = j
            .undo_all(&gg)
            .map_err(|e| format!("undo after cleanup: {e}"))?;
        let fin = file_sha256(&file, &gg)?;
        final_identical = match &baseline {
            Some(b) => fin == *b,
            None => true,
        };
    }
    let exit: u8 = if t.detected() { 1 } else { 2 };
    let msg = tamper_reason(&t);
    if json {
        println!("{}", envelope("tamper-test", Some(pos[0]), &format!(
            "\"poke_offset\":{off},\"poke_byte\":\"{orig:#04x}->{new:#04x}\",\"detected\":{},\"reason\":{},\"outside_records_witnessed\":{},\"cleanup_restored\":{restored},\"final_identical\":{}",
            t.detected(), jq(&msg), t.file_sha.is_some(), final_identical), exit));
    } else {
        println!("POKED abs_offset={off} byte {orig:#04x} -> {new:#04x} (outside every journal record{})", if t.file_sha.is_some() { ", witnessed whole-file" } else { "" });
        if t.detected() {
            println!("TAMPER_DETECTED {msg}");
            println!("RESULT undo_would_refuse=true (demo condition met)");
            println!("RESULT cleanup_restored={restored} final_identical={final_identical}");
            println!("RESULT exit=1");
        } else {
            println!("RESULT tamper_detected=false — WITNESS FAILED (journal verify and sidecar both clean)");
        }
    }
    if !t.detected() {
        return Err("tamper-test FAILED: interference outside the journal went undetected".into());
    }
    Ok(exit)
}

// --- script: the full witnessed cycle, unattended ----------------------------

fn pick_default_tensor(g: &GgufFile) -> Option<TensorInfo> {
    g.tensors()
        .iter()
        .find(|t| t.dtype == gguf_mmap::DType::F32 && t.byte_len().unwrap_or(0) >= 8)
        .or_else(|| g.tensors().iter().find(|t| t.byte_len().unwrap_or(0) >= 8))
        .cloned()
}

fn cmd_script(args: &[&str]) -> Result<u8, String> {
    let pos = positional(args, &["--workdir", "--tensor"]);
    let json = flag(args, "--json");
    if pos.len() != 1 || opt_val(args, "--workdir").is_none() {
        return Err("usage: gguf-demo script FILE --workdir DIR [--tensor NAME] [--json]".into());
    }
    let src = Path::new(pos[0]);
    let wd = PathBuf::from(opt_val(args, "--workdir").unwrap());
    fs::create_dir_all(&wd).map_err(|e| e.to_string())?;
    let target = wd.join(src.file_name().ok_or("bad file name")?);
    eprintln!(
        "gguf-demo script: copying {} -> {}",
        src.display(),
        target.display()
    );
    fs::copy(src, &target).map_err(|e| format!("copy: {e}"))?;
    let journal = wd.join(format!(
        "{}.undo",
        target.file_name().unwrap().to_string_lossy()
    ));

    let mut steps: Vec<(&'static str, String)> = Vec::new();
    let mut fail: Option<String> = None;

    let g0 = GgufFile::open_rw(&target).map_err(|e| format!("open_rw: {e}"))?;
    let baseline_sha = file_sha256(&target, &g0)?;
    let tensor_name = match opt_val(args, "--tensor") {
        Some(n) => n.to_string(),
        None => pick_default_tensor(&g0)
            .map(|t| t.name.clone())
            .ok_or("no patchable tensor")?,
    };
    drop(g0);
    steps.push((
        "baseline",
        format!("sha256={baseline_sha} tensor={tensor_name}"),
    ));
    if json {
        eprintln!("STEP baseline sha256={baseline_sha} tensor={tensor_name}");
    } else {
        println!("STEP baseline sha256={baseline_sha} tensor={tensor_name}");
    }

    let pa: Vec<String> = vec![
        target.to_string_lossy().into_owned(),
        "--tensor".into(),
        tensor_name.clone(),
        "--flip-bits".into(),
        "8".into(),
        "--in-place".into(),
        "--journal".into(),
        journal.to_string_lossy().into_owned(),
    ];
    let pav: Vec<&str> = pa.iter().map(|s| s.as_str()).collect();
    if json {
        if sub_child("patch", &pa)? != 0 {
            return Err("patch step failed".into());
        }
    } else {
        cmd_patch(&pav)?;
    }
    let g1 = GgufFile::open_rw(&target).map_err(|e| e.to_string())?;
    let patched_sha = file_sha256(&target, &g1)?;
    drop(g1);
    if patched_sha == baseline_sha {
        fail = Some("patch did not change the file".into());
    }
    steps.push(("patch", format!("sha256_after={patched_sha}")));
    if json {
        eprintln!("STEP patched sha256={patched_sha}");
    } else {
        println!("STEP patched sha256={patched_sha}");
    }

    if fail.is_none() {
        let g2 = GgufFile::open_rw(&target).map_err(|e| e.to_string())?;
        let t2 = tamper_check_at(&target, &g2, &journal)?;
        drop(g2);
        if t2.detected() {
            fail = Some(format!(
                "journal verify failed right after patch: {}",
                tamper_reason(&t2)
            ));
        }
        steps.push((
            "journal-verify",
            if t2.detected() {
                "FAIL".into()
            } else {
                "clean".into()
            },
        ));
        if json {
            eprintln!(
                "STEP journal-verify {}",
                if t2.detected() {
                    "FAIL"
                } else {
                    "clean (records match sha256_after, sidecar matches)"
                }
            );
        } else {
            println!(
                "STEP journal-verify {}",
                if t2.detected() {
                    "FAIL"
                } else {
                    "clean (records match sha256_after, sidecar matches)"
                }
            );
        }
    }
    if fail.is_none() {
        if json {
            eprintln!("STEP diff source-vs-patched");
        } else {
            println!("STEP diff source-vs-patched:");
        }
        let da = vec![
            src.to_string_lossy().into_owned(),
            target.to_string_lossy().into_owned(),
        ];
        let dav: Vec<&str> = da.iter().map(|s| s.as_str()).collect();
        let code = if json {
            sub_child("diff", &da)?
        } else {
            cmd_diff(&dav)?
        };
        if code != 1 {
            fail = Some(format!(
                "diff after patch expected exit 1 (DIFFERS), got {code}"
            ));
        }
        steps.push((
            "diff",
            if code == 1 {
                "DIFFERS".into()
            } else {
                format!("unexpected exit {code}")
            },
        ));
    }

    if fail.is_none() {
        let ua = vec![
            target.to_string_lossy().into_owned(),
            "--journal".into(),
            journal.to_string_lossy().into_owned(),
        ];
        let uav: Vec<&str> = ua.iter().map(|s| s.as_str()).collect();
        let code = if json {
            sub_child("undo", &ua)?
        } else {
            cmd_undo(&uav)?
        };
        if code != 0 {
            fail = Some(format!("undo refused on a clean file (exit {code})"));
        }
        let g3 = GgufFile::open_rw(&target).map_err(|e| e.to_string())?;
        let undo_sha = file_sha256(&target, &g3)?;
        drop(g3);
        let identical = undo_sha == baseline_sha;
        if json {
            eprintln!(
                "{}",
                if identical {
                    format!("IDENTICAL post-undo sha256 {undo_sha} == baseline")
                } else {
                    format!("MISMATCH after undo: {undo_sha} != {baseline_sha}")
                }
            );
        } else {
            println!(
                "{}",
                if identical {
                    format!("IDENTICAL post-undo sha256 {undo_sha} == baseline")
                } else {
                    format!("MISMATCH after undo: {undo_sha} != {baseline_sha}")
                }
            );
        }
        if !identical {
            fail = Some("post-undo digest mismatch".into());
        }
        steps.push((
            "undo",
            if identical {
                "IDENTICAL".into()
            } else {
                "MISMATCH".into()
            },
        ));
    }

    if fail.is_none() {
        // fresh journal for the tamper phase: records from the already-undone
        // first journal would legitimately diverge post-undo.
        let journal2 = wd.join(format!(
            "{}.tamper.undo",
            target.file_name().unwrap().to_string_lossy()
        ));
        let pa2: Vec<String> = vec![
            target.to_string_lossy().into_owned(),
            "--tensor".into(),
            tensor_name.clone(),
            "--flip-bits".into(),
            "4".into(),
            "--offset".into(),
            "8".into(),
            "--length".into(),
            "4".into(),
            "--in-place".into(),
            "--journal".into(),
            journal2.to_string_lossy().into_owned(),
        ];
        let pav2: Vec<&str> = pa2.iter().map(|s| s.as_str()).collect();
        if json {
            if sub_child("patch", &pa2)? != 0 {
                return Err("patch-2 step failed".into());
            }
        } else {
            cmd_patch(&pav2)?;
        }
        if json {
            eprintln!("STEP tamper-test (poke one byte outside journal records, then undo)");
        } else {
            println!("STEP tamper-test (poke one byte outside journal records, then undo):");
        }
        let ta = vec![
            target.to_string_lossy().into_owned(),
            "--journal".into(),
            journal2.to_string_lossy().into_owned(),
        ];
        let tav: Vec<&str> = ta.iter().map(|s| s.as_str()).collect();
        match if json {
            sub_child("tamper-test", &ta)
        } else {
            cmd_tamper_test(&tav)
        } {
            Ok(1) => {
                steps.push(("tamper-test", "DETECTED (exit 1)".into()));
            }
            Ok(c) => fail = Some(format!("tamper-test exited {c}, expected 1")),
            Err(e) => fail = Some(format!("tamper-test errored: {e}")),
        }
        steps.push(("tamper-journal", journal2.to_string_lossy().into_owned()));
    }

    let exit: u8 = if fail.is_none() { 0 } else { 1 };
    let summary = format!(
        "\"baseline_sha256\":{},\"patched_sha256\":{},\"journal\":{},\"tensor\":{},\"steps\":[{}],\"pass\":{}",
        jq(&baseline_sha), jq(&patched_sha), jq(&journal.display().to_string()), jq(&tensor_name),
        steps.iter().map(|(k, v)| format!("{{\"step\":{},\"detail\":{}}}", jq(k), jq(v))).collect::<Vec<_>>().join(","),
        fail.is_none());
    if json {
        println!("{}", envelope("script", Some(pos[0]), &summary, exit));
    } else {
        println!("RESULT steps={}", steps.len());
        println!("RESULT pass={} exit={exit}", fail.is_none());
    }
    if let Some(f) = fail {
        if !json {
            println!("FAIL {f}");
        }
        eprintln!("gguf-demo script: FAIL {f}");
    } else if !json {
        println!("SCRIPT PASS: patch -> witness -> diff -> undo -> IDENTICAL -> tamper-detected");
    }
    Ok(exit)
}

// --- tests (synthetic GGUF; run via `cargo test --release --bins`) ----------

#[cfg(test)]
mod tests {
    use super::*;

    fn u64b(v: u64) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }
    fn u32b(v: u32) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }
    fn st(x: &str) -> Vec<u8> {
        let mut v = u64b(x.len() as u64);
        v.extend_from_slice(x.as_bytes());
        v
    }

    // Tiny complete GGUF v3 (golden.rs style): f32 tensor a.weight [3,2] at
    // data_start, f16 tensor b.bias [4] at data_start+64, alignment 32.
    fn build_gguf() -> Vec<u8> {
        let mut f = Vec::new();
        f.extend_from_slice(b"GGUF");
        f.extend(u32b(3));
        f.extend(u64b(2));
        f.extend(u64b(2));
        f.extend(st("general.architecture"));
        f.extend(u32b(8));
        f.extend(st("test"));
        f.extend(st("general.alignment"));
        f.extend(u32b(4));
        f.extend(u32b(32));
        f.extend(st("a.weight"));
        f.extend(u32b(2));
        f.extend(u64b(3));
        f.extend(u64b(2));
        f.extend(u32b(0));
        f.extend(u64b(0));
        f.extend(st("b.bias"));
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
            f.extend(gguf_mmap::f32_to_f16(v).to_le_bytes().to_vec());
        }
        f
    }

    struct Tmp(Vec<PathBuf>);
    impl Tmp {
        fn new() -> Tmp {
            Tmp(Vec::new())
        }
        fn path(&mut self, name: &str) -> PathBuf {
            let mut p = std::env::temp_dir();
            p.push(format!("gguf_demo_test_{}_{}", std::process::id(), name));
            self.0.push(p.clone());
            p
        }
        fn file(&mut self, name: &str, bytes: &[u8]) -> PathBuf {
            let p = self.path(name);
            fs::write(&p, bytes).unwrap();
            p
        }
        fn journal(&mut self, name: &str) -> PathBuf {
            let p = self.path(name);
            let _ = fs::remove_file(&p);
            let _ = fs::remove_file(format!("{}.witness", p.display()));
            let _ = fs::remove_dir_all(format!("{}.d", p.display()));
            p
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            for p in &self.0 {
                let _ = fs::remove_file(p);
                let _ = fs::remove_file(format!("{}.witness", p.display()));
                let _ = fs::remove_dir_all(format!("{}.d", p.display()));
            }
        }
    }

    fn sha_of(path: &Path) -> String {
        let g = GgufFile::open(path).unwrap();
        file_sha256(path, &g).unwrap()
    }

    fn strs(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }
    fn refs(v: &[String]) -> Vec<&str> {
        v.iter().map(|s| s.as_str()).collect()
    }

    #[test]
    fn hex_decode() {
        assert_eq!(hex_bytes("01ff803f").unwrap(), vec![1, 0xff, 0x80, 0x3f]);
        assert_eq!(
            hex_bytes("0xDEADBEEF").unwrap(),
            vec![0xde, 0xad, 0xbe, 0xef]
        );
        assert!(hex_bytes("xyz").is_err());
        assert!(hex_bytes("abc").is_err());
    }

    #[test]
    fn patch_undo_roundtrip() {
        let mut t = Tmp::new();
        let gg = t.file("round.gguf", &build_gguf());
        let pristine_sha = sha_of(&gg);
        let j1 = t.journal("round.j1");
        let a = t.file("round.a", b"");
        fs::copy(&gg, &a).unwrap();
        let c = strs(&[
            &a.to_string_lossy(),
            "--tensor",
            "a.weight",
            "--bytes",
            "01020304050607ff",
            "--in-place",
            "--journal",
            &j1.to_string_lossy(),
        ]);
        assert_eq!(cmd_patch(&refs(&c)).unwrap(), 0);
        assert_ne!(sha_of(&a), pristine_sha);
        // diff: pristine vs patched must report findings (exit 1)
        let d = strs(&[&gg.to_string_lossy(), &a.to_string_lossy()]);
        assert_eq!(cmd_diff(&refs(&d)).unwrap(), 1);
        // diff: same file vs itself -> identical (exit 0)
        let d2 = strs(&[&a.to_string_lossy(), &a.to_string_lossy()]);
        assert_eq!(cmd_diff(&refs(&d2)).unwrap(), 0);
        // undo -> exact baseline
        let u = strs(&[&a.to_string_lossy(), "--journal", &j1.to_string_lossy()]);
        assert_eq!(cmd_undo(&refs(&u)).unwrap(), 0);
        assert_eq!(sha_of(&a), pristine_sha);
    }

    #[test]
    fn undo_refuses_outside_tamper_and_tamper_test_detects() {
        let mut t = Tmp::new();
        let gg = t.file("tamper.gguf", &build_gguf());
        let pristine_sha = sha_of(&gg);
        let j = t.journal("tamper.j");
        let f = t.file("tamper.work", b"");
        fs::copy(&gg, &f).unwrap();
        let p = strs(&[
            &f.to_string_lossy(),
            "--tensor",
            "a.weight",
            "--flip-bits",
            "2",
            "--offset",
            "4",
            "--length",
            "2",
            "--in-place",
            "--journal",
            &j.to_string_lossy(),
        ]);
        assert_eq!(cmd_patch(&refs(&p)).unwrap(), 0);
        // poke the very last byte of the file: outside every journal record
        let g = GgufFile::open(&f).unwrap();
        let off = g.file_size() - 1;
        drop(g);
        let orig = {
            use std::os::unix::fs::FileExt;
            let mut b = [0u8; 1];
            fs::File::open(&f).unwrap().read_at(&mut b, off).unwrap();
            b[0]
        };
        poke(&f, off, orig ^ 0xA5).unwrap();
        // undo must FAIL loudly: record ranges are intact, so only the whole-file
        // witness can see this — exactly the outside-journal alarm.
        let u = strs(&[&f.to_string_lossy(), "--journal", &j.to_string_lossy()]);
        assert_eq!(cmd_undo(&refs(&u)).unwrap(), 1);
        // restore poke -> undo now passes and lands on the baseline digest
        poke(&f, off, orig).unwrap();
        assert_eq!(cmd_undo(&refs(&u)).unwrap(), 0);
        assert_eq!(sha_of(&f), pristine_sha);
        // tamper-test on a fresh journal: patches, pokes outside, detects, self-cleans
        let j2 = t.journal("tamper.j2");
        let p2 = strs(&[
            &f.to_string_lossy(),
            "--tensor",
            "a.weight",
            "--scale",
            "2.0",
            "--offset",
            "0",
            "--length",
            "8",
            "--in-place",
            "--journal",
            &j2.to_string_lossy(),
        ]);
        assert_eq!(cmd_patch(&refs(&p2)).unwrap(), 0);
        let tt = strs(&[&f.to_string_lossy(), "--journal", &j2.to_string_lossy()]);
        assert_eq!(cmd_tamper_test(&refs(&tt)).unwrap(), 1);
        assert_eq!(
            sha_of(&f),
            pristine_sha,
            "tamper-test must self-clean to baseline"
        );
    }

    #[test]
    fn script_full_cycle_synthetic() {
        let mut t = Tmp::new();
        let gg = t.file("script.gguf", &build_gguf());
        let wd = t.path("script.wd");
        let _ = fs::remove_dir_all(&wd);
        fs::create_dir_all(&wd).unwrap();
        let s = strs(&[&gg.to_string_lossy(), "--workdir", &wd.to_string_lossy()]);
        let code = cmd_script(&refs(&s)).unwrap();
        assert_eq!(code, 0, "full witnessed cycle must pass");
        let _ = fs::remove_dir_all(&wd);
    }
}
