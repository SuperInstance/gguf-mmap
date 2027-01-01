//! `gguf-inspect`: GGUF header/metadata/tensor inspection, integrity digests,
//! undo-journal audit, and live-mapping lookup — the CLI face of `gguf-mmap`.
//!
//! Exit codes (fleet convention, same as `weight-diff`):
//! 0 = ok/identical, 1 = findings (validation warnings, journal mismatch),
//! 2 = usage/IO error. JSON mode emits the stable `gguf-inspect/v1` schema.

use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicBool, Ordering};

/// Set from `--no-banner` in main(): suppresses the device-local banner lines
/// (text mode) and nulls `path`/`box_label` (JSON mode), so the same file
/// inspected from two paths/devices compares byte-identical. Caveat:
/// `patch-journal` UNDO/record lines still carry journal-derived backup paths.
static NO_BANNER: AtomicBool = AtomicBool::new(false);

fn nb() -> bool {
    NO_BANNER.load(Ordering::Relaxed)
}

use gguf_mmap::{sha256_hex, GgufFile, Journal, PatchRecord, Sha256, TensorInfo, Value};

const HELP: &str = "gguf-inspect SUBCOMMAND [args] [options]\n\n  info    FILE [--json]                       header identity card + dtype histogram\n  meta    FILE [KEY-PREFIX...] [--json] [--full]   metadata KV dump (all 13 types)\n  tensors FILE [--dtype NAME] [--name SUBSTR] [--sort-offset] [--json]\n  verify  FILE [--deep] [--no-digest] [--chunk-mib N] [--json]\n          integrity: validate() + streaming whole-file sha256; --deep adds a\n          per-tensor sha256 manifest (reads tensor data; streamed incrementally)\n  patch-journal JOURNAL [--file GGUF] [--undo-preview] [--json]\n          audit an undo journal: records, backup digests, file interference\n  live    FILE --pid N [--json]               /proc mappings of a running process\n  help | --version\n\nOptions: --json emits schema gguf-inspect/v1 (single object; --deep verify\nstreams JSON-lines records first so partial output stays a valid prefix).\n--no-banner suppresses the device-local \"# cmd=... path=...\" banner lines\n(text) and nulls path/box_label (JSON), so the same file inspected from two\npaths or two devices compares byte-identical (cross-device certifying).\n\nExit codes: 0 = ok, 1 = findings (warnings / journal mismatch), 2 = error.\n";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--version") {
        println!(
            "gguf-inspect {} (gguf-mmap {})",
            env!("CARGO_PKG_VERSION"),
            env!("CARGO_PKG_VERSION")
        );
        return ExitCode::SUCCESS;
    }
    NO_BANNER.store(args.iter().any(|a| a == "--no-banner"), Ordering::Relaxed);
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("help");
    let rest: Vec<&str> = args.iter().skip(1).map(|s| s.as_str()).collect();
    let out = match cmd {
        "info" => cmd_info(&rest),
        "meta" => cmd_meta(&rest),
        "tensors" => cmd_tensors(&rest),
        "verify" => cmd_verify(&rest),
        "patch-journal" => cmd_patch_journal(&rest),
        "live" => cmd_live(&rest),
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

// --- small arg / json helpers ---------------------------------------------

fn flag(args: &[&str], name: &str) -> bool {
    args.contains(&name)
}

fn opt_val<'a>(args: &[&'a str], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| *a == name)
        .and_then(|i| args.get(i + 1))
        .copied()
}

fn positional<'a>(args: &[&'a str]) -> Vec<&'a str> {
    const TAKES_VALUE: [&str; 5] = ["--dtype", "--name", "--chunk-mib", "--pid", "--file"];
    let mut out = Vec::new();
    let mut skip = false;
    for a in args {
        if skip {
            skip = false;
            continue;
        }
        if a.starts_with("--") {
            if TAKES_VALUE.contains(a) {
                skip = true;
            }
            continue;
        }
        out.push(*a);
    }
    out
}

/// JSON string literal with escaping (control chars as \\u00xx).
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

fn type_name(c: u32) -> &'static str {
    match c {
        0 => "u8",
        1 => "i8",
        2 => "u16",
        3 => "i16",
        4 => "u32",
        5 => "i32",
        6 => "f32",
        7 => "bool",
        8 => "str",
        9 => "array",
        10 => "u64",
        11 => "i64",
        12 => "f64",
        _ => "?",
    }
}

/// box-state energy label ("the box's state beside every published number"),
/// from the `box-state` CLI when installed; `null` otherwise.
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
    let (p, bl) = if nb() {
        ("null".to_string(), "null".to_string())
    } else {
        (opt_str(path), box_label_json())
    };
    format!(
        "{{\"schema\":\"gguf-inspect/v1\",\"cmd\":\"{cmd}\",\"path\":{p},\"box_label\":{bl},{body},\"exit\":{exit}}}"
    )
}

fn header_json(g: &GgufFile) -> String {
    format!(
        "{{\"version\":{},\"architecture\":{},\"name\":{},\"file_type\":{},\"alignment\":{},\"data_start\":{},\"file_size\":{},\"tensor_count\":{},\"kv_count\":{}}}",
        g.version(),
        opt_str(g.architecture()),
        opt_str(g.general_name()),
        g.file_type().map(|v| v.to_string()).unwrap_or_else(|| "null".into()),
        g.alignment(),
        g.data_start(),
        g.file_size(),
        g.tensor_count(),
        g.metadata().len()
    )
}

/// (dtype code, dtype display name, tensor count, total bytes) per dtype.
fn histogram(g: &GgufFile) -> Vec<(u32, String, usize, u64)> {
    let mut m: BTreeMap<u32, (String, usize, u64)> = BTreeMap::new();
    for t in g.tensors() {
        let e = m.entry(t.dtype.code).or_insert((t.dtype.to_string(), 0, 0));
        e.1 += 1;
        e.2 += t.byte_len().unwrap_or(0);
    }
    m.into_iter()
        .map(|(c, (n, cnt, b))| (c, n, cnt, b))
        .collect()
}

// --- info ------------------------------------------------------------------

fn cmd_info(args: &[&str]) -> Result<u8, String> {
    let pos = positional(args);
    if pos.len() != 1 {
        return Err("usage: gguf-inspect info FILE [--json]".into());
    }
    let path = pos[0];
    let g = GgufFile::open(path).map_err(|e| e.to_string())?;
    let hist = histogram(&g);
    let total_bytes: u64 = hist.iter().map(|h| h.3).sum();
    let avail = g.file_size().saturating_sub(g.data_start());
    // identity digest: header section only (bounded), marked partial — the
    // whole-file sha256 belongs to `verify`.
    let hlen = g.data_start().min(1 << 20) as usize;
    let hb = g.read_bytes(0, hlen).map_err(|e| e.to_string())?;
    let partial_sha = sha256_hex(&hb);
    if flag(args, "--json") {
        let histj: Vec<String> = hist
            .iter()
            .map(|(c, n, cnt, b)| {
                format!(
                    "{{\"dtype\":{},\"code\":{c},\"tensors\":{cnt},\"bytes\":{b}}}",
                    jq(n)
                )
            })
            .collect();
        let body = format!(
            "\"header\":{},\"dtype_histogram\":[{}],\"digest\":{{\"header_sha256\":{},\"partial\":true,\"bytes_hashed\":{hlen}}},\"tensor_data\":{{\"total_bytes\":{total_bytes},\"available_bytes\":{avail}}}",
            header_json(&g),
            histj.join(","),
            jq(&partial_sha)
        );
        println!("{}", envelope("info", Some(path), &body, 0));
    } else {
        if !nb() {
            println!("# gguf-inspect v1");
            println!("# cmd=info path={path}");
        }
        println!(
            "RESULT version={} arch={} name={} file_type={} alignment={} data_start={} file_size={} tensor_count={} kv_count={}",
            g.version(),
            g.architecture().unwrap_or("?"),
            g.general_name().unwrap_or("?"),
            g.file_type().map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
            g.alignment(),
            g.data_start(),
            g.file_size(),
            g.tensor_count(),
            g.metadata().len()
        );
        println!("RESULT tensor_bytes_total={total_bytes} tensor_bytes_available={avail}");
        println!("RESULT header_sha256={partial_sha} partial=true bytes_hashed={hlen}");
        for (c, n, cnt, b) in &hist {
            println!("DTYPE {n} code={c} tensors={cnt} bytes={b}");
        }
    }
    Ok(0)
}

// --- meta ------------------------------------------------------------------

fn cmd_meta(args: &[&str]) -> Result<u8, String> {
    let pos = positional(args);
    if pos.is_empty() {
        return Err("usage: gguf-inspect meta FILE [KEY-PREFIX...] [--json] [--full]".into());
    }
    let path = pos[0];
    let prefixes = &pos[1..];
    let g = GgufFile::open(path).map_err(|e| e.to_string())?;
    let full = flag(args, "--full");
    let kvs: Vec<&(String, Value)> = g
        .metadata()
        .iter()
        .filter(|(k, _)| prefixes.is_empty() || prefixes.iter().any(|p| k.starts_with(p)))
        .collect();
    if flag(args, "--json") {
        let items: Vec<String> = kvs
            .iter()
            .map(|(k, v)| {
                format!(
                    "{{\"key\":{},\"type_code\":{},\"type\":{},\"value\":{}}}",
                    jq(k),
                    v.type_code(),
                    jq(type_name(v.type_code())),
                    v.to_json()
                )
            })
            .collect();
        let body = format!(
            "\"kv_count\":{},\"metadata\":[{}]",
            kvs.len(),
            items.join(",")
        );
        println!("{}", envelope("meta", Some(path), &body, 0));
    } else {
        if !nb() {
            println!("# gguf-inspect v1");
            println!("# cmd=meta path={path} matched={}", kvs.len());
        }
        for (k, v) in &kvs {
            let s = v.to_string();
            let s = if !full && s.chars().count() > 1024 {
                let n = s.chars().count();
                format!(
                    "{}…(+{} chars, --full)",
                    s.chars().take(1024).collect::<String>(),
                    n - 1024
                )
            } else {
                s
            };
            println!(
                "KV {} type={}({}) {}",
                k,
                type_name(v.type_code()),
                v.type_code(),
                s
            );
        }
        println!("RESULT kv_matched={}", kvs.len());
    }
    Ok(0)
}

// --- tensors ---------------------------------------------------------------

fn tensor_json(g: &GgufFile, t: &TensorInfo) -> String {
    let dims: Vec<String> = t.dims.iter().map(|d| d.to_string()).collect();
    let abs = g.tensor_abs_offset(t);
    let (bytes, end) = match t.byte_len() {
        Some(b) => (b.to_string(), (abs + b).to_string()),
        None => ("null".into(), "null".into()),
    };
    format!(
        "{{\"name\":{},\"dims\":[{}],\"dtype\":{},\"code\":{},\"offset\":{},\"abs\":{},\"bytes\":{bytes},\"end\":{end}}}",
        jq(&t.name),
        dims.join(","),
        jq(&t.dtype.to_string()),
        t.dtype.code,
        t.offset,
        abs
    )
}

fn cmd_tensors(args: &[&str]) -> Result<u8, String> {
    let pos = positional(args);
    if pos.len() != 1 {
        return Err("usage: gguf-inspect tensors FILE [--dtype NAME] [--name SUBSTR] [--sort-offset] [--json]".into());
    }
    let path = pos[0];
    let g = GgufFile::open(path).map_err(|e| e.to_string())?;
    let dtype = opt_val(args, "--dtype");
    let name = opt_val(args, "--name");
    let mut ts: Vec<&TensorInfo> = g
        .tensors()
        .iter()
        .filter(|t| dtype.map(|d| t.dtype.to_string() == d).unwrap_or(true))
        .filter(|t| name.map(|n| t.name.contains(n)).unwrap_or(true))
        .collect();
    if flag(args, "--sort-offset") {
        ts.sort_by_key(|t| t.offset);
    }
    if flag(args, "--json") {
        let items: Vec<String> = ts.iter().map(|t| tensor_json(&g, t)).collect();
        let body = format!("\"matched\":{},\"tensors\":[{}]", ts.len(), items.join(","));
        println!("{}", envelope("tensors", Some(path), &body, 0));
    } else {
        if !nb() {
            println!("# gguf-inspect v1");
            println!("# cmd=tensors path={path} matched={}", ts.len());
        }
        for t in &ts {
            let abs = g.tensor_abs_offset(t);
            let (bytes, end) = match t.byte_len() {
                Some(b) => (b.to_string(), (abs + b).to_string()),
                None => ("?".into(), "?".into()),
            };
            println!(
                "{:<56} {:<20} {:<10} off={:<14} abs={:<14} bytes={:<14} end={end}",
                t.name,
                format!("{:?}", t.dims),
                t.dtype.to_string(),
                t.offset,
                abs,
                bytes
            );
        }
        println!("RESULT tensors={}", ts.len());
    }
    Ok(0)
}

// --- verify ----------------------------------------------------------------

fn stream_sha(
    read: impl Fn(u64, usize) -> Result<Vec<u8>, String>,
    total: u64,
    chunk: usize,
) -> Result<String, String> {
    let mut h = Sha256::new();
    let mut off = 0u64;
    while off < total {
        let n = chunk.min((total - off) as usize);
        let b = read(off, n)?;
        h = h.update(&b);
        off += n as u64;
    }
    Ok(h.finish_hex())
}

fn cmd_verify(args: &[&str]) -> Result<u8, String> {
    let pos = positional(args);
    if pos.len() != 1 {
        return Err(
            "usage: gguf-inspect verify FILE [--deep] [--no-digest] [--chunk-mib N] [--json]"
                .into(),
        );
    }
    let path = pos[0];
    let g = GgufFile::open(path).map_err(|e| e.to_string())?;
    let json = flag(args, "--json");
    let deep = flag(args, "--deep");
    let chunk_mib: u64 = opt_val(args, "--chunk-mib")
        .and_then(|v| v.parse().ok())
        .unwrap_or(8)
        .max(1);
    let chunk = (chunk_mib << 20) as usize;
    let warnings = g.validate().map_err(|e| e.to_string())?;
    let whole = if flag(args, "--no-digest") {
        None
    } else {
        Some(stream_sha(
            |o, n| g.read_bytes(o, n).map_err(|e| e.to_string()),
            g.file_size(),
            chunk,
        )?)
    };
    // --deep: per-tensor sha256 manifest, streamed as JSON-lines so Ctrl-C
    // leaves a valid prefix (each line flushed as it completes).
    let mut deep_items: Vec<String> = Vec::new();
    if deep {
        for t in g.tensors() {
            let Some(tlen) = t.byte_len() else { continue };
            let digest = stream_sha(
                |o, n| g.read_tensor_chunk(t, o, n).map_err(|e| e.to_string()),
                tlen,
                chunk,
            )?;
            let line = format!(
                "{{\"tensor\":{},\"bytes\":{tlen},\"sha256\":{}}}",
                jq(&t.name),
                jq(&digest)
            );
            if json {
                deep_items.push(line);
            } else {
                println!("DEEP {line}");
                let _ = std::io::stdout().flush();
            }
        }
    }
    let exit: u8 = if warnings.is_empty() { 0 } else { 1 };
    if json {
        let warnj: Vec<String> = warnings.iter().map(|w| jq(w)).collect();
        let dig = format!(
            "{{\"whole_file_sha256\":{},\"deep\":{deep},\"chunk_mib\":{chunk_mib}}}",
            whole.as_deref().map(jq).unwrap_or_else(|| "null".into())
        );
        let mut body = format!(
            "\"header\":{},\"validate\":{{\"ok\":{},\"warnings\":[{}]}},\"digest\":{dig}",
            header_json(&g),
            warnings.is_empty(),
            warnj.join(",")
        );
        if deep {
            body.push_str(&format!(",\"deep_manifest\":[{}]", deep_items.join(",")));
        }
        println!("{}", envelope("verify", Some(path), &body, exit));
    } else {
        if !nb() {
            println!("# gguf-inspect v1");
            println!("# cmd=verify path={path}");
        }
        println!(
            "RESULT validate_ok={} warnings={}",
            warnings.is_empty(),
            warnings.len()
        );
        for w in &warnings {
            println!("WARN {w}");
        }
        match &whole {
            Some(w) => println!("RESULT whole_file_sha256={w} chunk_mib={chunk_mib}"),
            None => {
                println!("RESULT whole_file_sha256=skipped chunk_mib={chunk_mib} (--no-digest)")
            }
        }
        println!("RESULT exit={exit}");
    }
    Ok(exit)
}

// --- patch-journal ---------------------------------------------------------

fn cmd_patch_journal(args: &[&str]) -> Result<u8, String> {
    let pos = positional(args);
    if pos.len() != 1 {
        return Err(
            "usage: gguf-inspect patch-journal JOURNAL [--file GGUF] [--undo-preview] [--json]"
                .into(),
        );
    }
    let jp = std::path::Path::new(pos[0]);
    if !jp.exists() {
        return Err(format!("journal not found: {}", pos[0]));
    }
    let j = Journal::open(jp).map_err(|e| e.to_string())?;
    let recs = j.records();
    // backup presence + digest agreement with sha256_before
    let mut backup_issues: Vec<String> = Vec::new();
    for (i, r) in recs.iter().enumerate() {
        match std::fs::read(&r.backup_path) {
            Ok(b) if b.len() != r.len => backup_issues.push(format!(
                "record {i} ({}): backup {} bytes, journal says {}",
                r.tensor,
                b.len(),
                r.len
            )),
            Ok(b) if sha256_hex(&b) != r.sha256_before => backup_issues.push(format!(
                "record {i} ({}): backup sha256 != sha256_before",
                r.tensor
            )),
            Ok(_) => {}
            Err(e) => backup_issues.push(format!(
                "record {i} ({}): backup missing at {} ({e})",
                r.tensor, r.backup_path
            )),
        }
    }
    // interference check against the live file, when given
    let mut mismatched: Option<usize> = None;
    if let Some(gp) = opt_val(args, "--file") {
        let g = GgufFile::open(gp).map_err(|e| e.to_string())?;
        mismatched = Some(j.verify(&g).map_err(|e| e.to_string())?);
    }
    let preview = flag(args, "--undo-preview");
    let undo_recs: Vec<&PatchRecord> = recs.iter().rev().filter(|r| r.target == "file").collect();
    let mut exit: u8 = 0;
    if !backup_issues.is_empty() || mismatched.unwrap_or(0) > 0 {
        exit = 1;
    }
    if flag(args, "--json") {
        let recj: Vec<String> = recs
            .iter()
            .map(|r| {
                format!(
                    "{{\"ts\":{:.6},\"tensor\":{},\"file_offset\":{},\"len\":{},\"sha256_before\":{},\"sha256_after\":{},\"target\":{}}}",
                    r.ts,
                    jq(&r.tensor),
                    r.file_offset,
                    r.len,
                    jq(&r.sha256_before),
                    jq(&r.sha256_after),
                    jq(&r.target)
                )
            })
            .collect();
        let issuej: Vec<String> = backup_issues.iter().map(|s| jq(s)).collect();
        let prev = if preview {
            let p: Vec<String> = undo_recs
                .iter()
                .map(|r| {
                    format!(
                        "{{\"tensor\":{},\"file_offset\":{},\"len\":{},\"backup_path\":{}}}",
                        jq(&r.tensor),
                        r.file_offset,
                        r.len,
                        jq(&r.backup_path)
                    )
                })
                .collect();
            format!(
                "{{\"would_restore\":{},\"records\":[{}]}}",
                undo_recs.len(),
                p.join(",")
            )
        } else {
            "null".into()
        };
        let body = format!(
            "\"journal\":{{\"path\":{},\"records\":{},\"entries\":[{}],\"mismatched\":{},\"backup_issues\":[{}],\"undo_preview\":{prev}}}",
            jq(pos[0]),
            recs.len(),
            recj.join(","),
            mismatched.map(|m| m.to_string()).unwrap_or_else(|| "null".into()),
            issuej.join(",")
        );
        println!("{}", envelope("patch-journal", Some(pos[0]), &body, exit));
    } else {
        if !nb() {
            println!("# gguf-inspect v1");
            println!("# cmd=patch-journal path={}", pos[0]);
        }
        println!("RESULT records={}", recs.len());
        for (i, r) in recs.iter().enumerate() {
            println!(
                "REC {i} ts={:.6} tensor={} target={} offset={} len={} sha_before={} sha_after={}",
                r.ts, r.tensor, r.target, r.file_offset, r.len, r.sha256_before, r.sha256_after
            );
        }
        for issue in &backup_issues {
            println!("BACKUP_ISSUE {issue}");
        }
        println!("RESULT backup_issues={}", backup_issues.len());
        if let Some(m) = mismatched {
            println!("RESULT mismatched={m}");
        }
        if preview {
            println!("RESULT undo_preview would_restore={}", undo_recs.len());
            for r in &undo_recs {
                println!(
                    "UNDO tensor={} offset={} len={} backup={}",
                    r.tensor, r.file_offset, r.len, r.backup_path
                );
            }
        }
        println!("RESULT exit={exit}");
    }
    Ok(exit)
}

// --- live ------------------------------------------------------------------

#[cfg(feature = "proc")]
fn cmd_live(args: &[&str]) -> Result<u8, String> {
    let pos = positional(args);
    if pos.len() != 1 {
        return Err("usage: gguf-inspect live FILE --pid N [--json]".into());
    }
    let pid: u32 = opt_val(args, "--pid")
        .and_then(|v| v.parse().ok())
        .ok_or("--pid N required")?;
    let path = std::path::Path::new(pos[0]);
    let g = GgufFile::open(path).map_err(|e| e.to_string())?;
    let regions = gguf_mmap::proc::find_regions_for(pid, path).map_err(|e| e.to_string())?;
    let sample: Vec<&TensorInfo> = g.tensors().iter().take(10).collect();
    let addr_of = |t: &TensorInfo| -> Option<u64> {
        let abs = g.tensor_abs_offset(t);
        regions.iter().find_map(|r| r.addr_of(abs))
    };
    if flag(args, "--json") {
        let rj: Vec<String> = regions
            .iter()
            .map(|r| {
                format!(
                    "{{\"start\":{},\"end\":{},\"perms\":{},\"file_offset\":{}}}",
                    r.start,
                    r.end,
                    jq(&r.perms),
                    r.file_offset
                )
            })
            .collect();
        let tj: Vec<String> = sample
            .iter()
            .map(|t| {
                format!(
                    "{{\"tensor\":{},\"abs\":{},\"addr\":{}}}",
                    jq(&t.name),
                    g.tensor_abs_offset(t),
                    addr_of(t)
                        .map(|a| a.to_string())
                        .unwrap_or_else(|| "null".into())
                )
            })
            .collect();
        let body = format!(
            "\"live\":{{\"pid\":{pid},\"regions\":[{}],\"tensor_addrs\":[{}]}}",
            rj.join(","),
            tj.join(",")
        );
        println!("{}", envelope("live", Some(pos[0]), &body, 0));
    } else {
        if !nb() {
            println!("# gguf-inspect v1");
            println!(
                "# cmd=live path={} pid={pid} regions={}",
                pos[0],
                regions.len()
            );
        }
        for r in &regions {
            println!(
                "REGION {:#x}-{:#x} {} file_offset={}",
                r.start, r.end, r.perms, r.file_offset
            );
        }
        for t in &sample {
            match addr_of(t) {
                Some(a) => println!(
                    "RESULT tensor={} abs={} addr={a:#x}",
                    t.name,
                    g.tensor_abs_offset(t)
                ),
                None => println!(
                    "RESULT tensor={} abs={} addr=unmapped",
                    t.name,
                    g.tensor_abs_offset(t)
                ),
            }
        }
    }
    Ok(0)
}

#[cfg(not(feature = "proc"))]
fn cmd_live(_args: &[&str]) -> Result<u8, String> {
    Err("live requires the `proc` feature (default on)".into())
}
