//! `gguf-repack`: container rewrite CLI over `gguf-mmap`'s repack primitive —
//! remove tensors, rename them, replace tensor data from another GGUF, and
//! add/update/remove metadata, emitting the `gguf-repack/v1` manifest.
//!
//! The model-surgery verbs (extract/prune/glue expert-level policies) live in
//! the consumer crate (`expert-forge`); this bin is the thin container face for
//! scripted repacks and the fleet's CLI smoke of the gate.
//!
//! Exit codes (fleet convention, same as `gguf-inspect`):
//! 0 = repacked and reopen-validated, 1 = gate failed (no output file),
//! 2 = usage/IO/edit error. `--json` prints the full report object.

use std::path::PathBuf;
use std::process::ExitCode;

use gguf_mmap::{
    GgufFile, RepackEdits, RepackError, RepackOptions, TensorInfo, TensorSource, Value,
};

const HELP: &str = "gguf-repack INPUT OUTPUT [options] — repack a GGUF with a validated gate\n\n  --remove NAME          drop a tensor (repeatable)\n  --rename FROM=TO       rename a tensor (repeatable; uniqueness enforced)\n  --from SRC.TGUF:NAME   replace a tensor with SRC's tensor NAME\n  --replace-name NAME    target for the next --from (default: --from's NAME)\n  --set-meta KEY=VALUE   update/add metadata (int->u32/u64, true/false->bool, float->f32, else str)\n  --del-meta KEY         remove metadata key (repeatable)\n  --spot-digests N       reopen-validate full digests (default 3; 'all' = every tensor)\n  --json                 print the gguf-repack/v1 report object\n  help | --version\n\nThe output is written to OUTPUT.part and renamed only after the reopen-validate\ngate passes; a failed gate never leaves an output file.\nExit codes: 0 = ok+verified, 1 = gate failed, 2 = error.\n";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--version") {
        println!(
            "gguf-repack {} (gguf-mmap {})",
            env!("CARGO_PKG_VERSION"),
            env!("CARGO_PKG_VERSION")
        );
        return ExitCode::SUCCESS;
    }
    match run(&args) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

fn collect(args: &[String], name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == name {
            if let Some(v) = it.next() {
                out.push(v.clone());
            }
        }
    }
    out
}

fn find(args: &[String], name: &str) -> Option<String> {
    collect(args, name).into_iter().next()
}

/// Heuristic metadata value parse (library API is typed; CLI guesses).
fn parse_meta(v: &str) -> Value {
    if v == "true" {
        return Value::Bool(true);
    }
    if v == "false" {
        return Value::Bool(false);
    }
    if let Ok(u) = v.parse::<u32>() {
        return Value::U32(u);
    }
    if let Ok(u) = v.parse::<u64>() {
        return Value::U64(u);
    }
    if let Ok(i) = v.parse::<i64>() {
        return Value::I64(i);
    }
    if let Ok(f) = v.parse::<f32>() {
        return Value::F32(f);
    }
    Value::Str(v.to_string())
}

fn run(args: &[String]) -> Result<u8, String> {
    if args
        .iter()
        .any(|a| a == "help" || a == "--help" || a == "-h")
    {
        eprint!("{HELP}");
        return Ok(0);
    }
    let json = args.iter().any(|a| a == "--json");
    const VALS: [&str; 7] = [
        "--remove",
        "--rename",
        "--from",
        "--replace-name",
        "--set-meta",
        "--del-meta",
        "--spot-digests",
    ];
    let positional: Vec<String> = args
        .iter()
        .enumerate()
        .filter(|(_, a)| !a.starts_with("--"))
        .filter(|(i, _)| {
            let prev = if *i == 0 { "" } else { args[*i - 1].as_str() };
            !VALS.contains(&prev)
        })
        .map(|(_, a)| a.clone())
        .collect();
    if positional.len() != 2 {
        eprint!("{HELP}");
        return Err("usage: gguf-repack INPUT OUTPUT [options]".into());
    }
    let input = PathBuf::from(&positional[0]);
    let output = PathBuf::from(&positional[1]);
    let g = GgufFile::open(&input).map_err(|e| e.to_string())?;

    // --from specs: pair each with its target name (explicit --replace-name or
    // the source tensor's own name).
    let froms = collect(args, "--from");
    let targets = collect(args, "--replace-name");
    let mut specs: Vec<(String, String, String)> = Vec::new(); // (target, src, tname)
    for (i, from) in froms.iter().enumerate() {
        let (src, tname) = from
            .split_once(':')
            .ok_or_else(|| format!("bad --from {from} (want FILE.gguf:TENSOR)"))?;
        let target = targets.get(i).cloned().unwrap_or_else(|| tname.to_string());
        specs.push((target, src.to_string(), tname.to_string()));
    }
    // Open sources first, then borrow: TensorSource::FromTensor borrows &GgufFile
    // that must outlive the repack call.
    let mut sources: Vec<GgufFile> = Vec::new();
    let mut stensors: Vec<TensorInfo> = Vec::new();
    for (_, src, tname) in &specs {
        let sg = GgufFile::open(src).map_err(|e| format!("source {src}: {e}"))?;
        let st = sg
            .tensor(tname)
            .ok_or_else(|| format!("{src} has no tensor {tname}"))?
            .clone();
        sources.push(sg);
        stensors.push(st);
    }

    let mut edits = RepackEdits {
        remove_tensors: collect(args, "--remove"),
        ..Default::default()
    };
    for rn in collect(args, "--rename") {
        let (a, b) = rn
            .split_once('=')
            .ok_or_else(|| format!("bad --rename {rn} (want FROM=TO)"))?;
        edits.rename_tensors.push((a.to_string(), b.to_string()));
    }
    for (i, (target, _, _)) in specs.iter().enumerate() {
        edits.replace_tensors.push((
            target.clone(),
            TensorSource::FromTensor {
                file: &sources[i],
                tensor: stensors[i].clone(),
            },
        ));
    }
    for sm in collect(args, "--set-meta") {
        let (k, v) = sm
            .split_once('=')
            .ok_or_else(|| format!("bad --set-meta {sm} (want KEY=VALUE)"))?;
        edits.set_metadata.push((k.to_string(), parse_meta(v)));
    }
    edits.remove_metadata = collect(args, "--del-meta");
    let spot = match find(args, "--spot-digests") {
        Some(s) if s == "all" => usize::MAX,
        Some(s) => s
            .parse::<usize>()
            .map_err(|_| format!("bad --spot-digests {s}"))?,
        None => 3,
    };

    match g.repack_with(&output, &edits, &RepackOptions { spot_digests: spot }) {
        Ok(report) => {
            if json {
                println!("{}", report.to_json());
            } else {
                println!("# gguf-repack v1");
                println!(
                    "RESULT status=ok verified={} tensors={} kv={} data_start={} file_size={} sha256={} spot_checked={}",
                    report.verified, report.tensor_count, report.kv_count, report.data_start, report.file_size, report.output_sha256, report.spot_checked
                );
                for d in &report.tensors {
                    println!(
                        "TENSOR {} {} code={} off={} len={} sha256={}",
                        d.name,
                        dims_s(&d.dims),
                        d.dtype_code,
                        d.offset,
                        d.byte_len,
                        d.sha256
                    );
                }
            }
            Ok(0)
        }
        Err(RepackError::Verification { detail, report }) => {
            if json {
                println!("{}", report.to_json());
            }
            eprintln!("error: reopen-validate gate failed: {detail}");
            println!("RESULT status=gate_failed verified=false detail={detail}");
            Ok(1)
        }
        Err(e) => Err(e.to_string()),
    }
}

fn dims_s(dims: &[u64]) -> String {
    format!(
        "[{}]",
        dims.iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",")
    )
}
