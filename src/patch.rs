//! Witnessed in-place tensor patching with an append-only undo journal.
//!
//! Every [`Journal::patch`] records: timestamp, tensor name, absolute file
//! offset, byte length, SHA-256 of the bytes before and after, and a backup
//! file holding the original bytes. [`Journal::undo_all`] restores every patch
//! in reverse order and verifies each restore by digest; [`Journal::verify`]
//! detects outside interference (bytes that no longer match the journal).
//!
//! The journal itself is JSON-lines — one record per patch — so it can feed
//! straight into hash-chained witness tapes.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::reader::{Error, GgufFile, Result};
use crate::sha256::sha256_hex;
use crate::tensor::TensorInfo;

/// One journaled patch.
#[derive(Clone, Debug, PartialEq)]
pub struct PatchRecord {
    /// Unix time (seconds, fractional) when the patch was applied.
    pub ts: f64,
    /// Tensor name that was patched.
    pub tensor: String,
    /// Absolute file offset of the patched range.
    pub file_offset: u64,
    /// Number of bytes patched.
    pub len: usize,
    /// SHA-256 of the original bytes.
    pub sha256_before: String,
    /// SHA-256 of the bytes after the patch.
    pub sha256_after: String,
    /// Path of the backup file holding the original bytes.
    pub backup_path: String,
    /// Where the patch was applied (`"file"` or `proc:<pid>`).
    pub target: String,
}

impl PatchRecord {
    fn to_json_line(&self) -> String {
        format!(
            "{{\"ts\":{:.6},\"tensor\":{},\"file_offset\":{},\"len\":{},\"sha256_before\":{},\"sha256_after\":{},\"backup_path\":{},\"target\":{}}}",
            self.ts,
            jq(&self.tensor),
            self.file_offset,
            self.len,
            jq(&self.sha256_before),
            jq(&self.sha256_after),
            jq(&self.backup_path),
            jq(&self.target),
        )
    }

    /// Parse one JSON line (minimal flat-object parser; this crate writes the
    /// journal, so records are trusted in shape, never in content).
    pub fn from_json_line(line: &str) -> Option<PatchRecord> {
        fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
            let k = format!("\"{key}\":");
            let i = line.find(&k)? + k.len();
            let rest = &line[i..];
            if let Some(stripped) = rest.strip_prefix('"') {
                let end = stripped.find('"')?;
                Some(&stripped[..end])
            } else {
                let end = rest.find([',', '}'])?;
                Some(&rest[..end])
            }
        }
        Some(PatchRecord {
            ts: field(line, "ts")?.parse().ok()?,
            tensor: field(line, "tensor")?.to_string(),
            file_offset: field(line, "file_offset")?.parse().ok()?,
            len: field(line, "len")?.parse().ok()?,
            sha256_before: field(line, "sha256_before")?.to_string(),
            sha256_after: field(line, "sha256_after")?.to_string(),
            backup_path: field(line, "backup_path")?.to_string(),
            target: field(line, "target").unwrap_or("file").to_string(),
        })
    }
}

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

/// An open undo journal bound to a journal file path.
pub struct Journal {
    path: PathBuf,
    backup_dir: PathBuf,
    file: File,
    count: usize,
}

impl Journal {
    /// Open (creating if needed) the journal at `path`.
    ///
    /// Backups live in `<path>.d/`. Existing records are counted so new backups
    /// do not collide.
    pub fn open<P: AsRef<Path>>(path: P) -> std::io::Result<Journal> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let backup_dir = PathBuf::from(format!("{}.d", path.display()));
        fs::create_dir_all(&backup_dir)?;
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let count = if path.exists() {
            BufReader::new(File::open(&path)?).lines().count()
        } else {
            0
        };
        Ok(Journal {
            path,
            backup_dir,
            file,
            count,
        })
    }

    /// The journal file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// All records currently in the journal, oldest first.
    ///
    /// A trailing partial line (crash mid-append) is skipped with a warning to
    /// stderr; earlier records remain usable.
    pub fn records(&self) -> Vec<PatchRecord> {
        let mut out = Vec::new();
        if let Ok(f) = File::open(&self.path) {
            for line in BufReader::new(f).lines() {
                match line {
                    Ok(l) if l.trim().is_empty() => {}
                    Ok(l) => match PatchRecord::from_json_line(&l) {
                        Some(r) => out.push(r),
                        None => eprintln!("gguf-mmap: skipping unparseable journal line"),
                    },
                    Err(_) => break,
                }
            }
        }
        out
    }

    /// Patch `len` bytes of tensor `t` at `offset_in_tensor` with `new_bytes`.
    ///
    /// Records a witnessed [`PatchRecord`] and writes the original bytes to the
    /// backup directory before touching the model.
    pub fn patch(
        &mut self,
        g: &GgufFile,
        t: &TensorInfo,
        offset_in_tensor: u64,
        new_bytes: &[u8],
    ) -> Result<PatchRecord> {
        self.patch_target(g, t, offset_in_tensor, new_bytes, "file", |abs, old| {
            g.write_at(abs, old)
        })
    }

    /// General patch path: `writer(abs_offset, bytes)` applies the change
    /// (file write_at for on-disk patches, /proc/pid/mem for live patches).
    pub(crate) fn patch_target<F>(
        &mut self,
        g: &GgufFile,
        t: &TensorInfo,
        offset_in_tensor: u64,
        new_bytes: &[u8],
        target: &str,
        writer: F,
    ) -> Result<PatchRecord>
    where
        F: FnOnce(u64, &[u8]) -> Result<()>,
    {
        let tlen = t.byte_len().ok_or(Error::DTypeUnknown(t.dtype.code))?;
        if offset_in_tensor
            .checked_add(new_bytes.len() as u64)
            .map(|e| e > tlen)
            .unwrap_or(true)
        {
            return Err(Error::OutOfBounds {
                tensor: t.name.clone(),
                need: offset_in_tensor + new_bytes.len() as u64,
                have: tlen,
            });
        }
        let abs = g.data_start() + t.offset + offset_in_tensor;
        // read the original bytes (through the same file object)
        let mut old = vec![0u8; new_bytes.len()];
        {
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                let f = g.file();
                let mut off = 0usize;
                while off < old.len() {
                    let n = f
                        .read_at(&mut old[off..], abs + off as u64)
                        .map_err(Error::Io)?;
                    if n == 0 {
                        return Err(Error::Truncated);
                    }
                    off += n;
                }
            }
            #[cfg(not(unix))]
            {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = g.file().try_clone().map_err(Error::Io)?;
                f.seek(SeekFrom::Start(abs)).map_err(Error::Io)?;
                f.read_exact(&mut old).map_err(Error::Io)?;
            }
        }
        let sha_before = sha256_hex(&old);
        // backup BEFORE writing
        let backup_path = self.backup_dir.join(format!(
            "{:06}_{}_{}.bin",
            self.count,
            t.name.replace(['/', '.'], "_"),
            abs
        ));
        fs::write(&backup_path, &old).map_err(Error::Io)?;
        // apply
        writer(abs, new_bytes)?;
        let sha_after = sha256_hex(new_bytes);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let rec = PatchRecord {
            ts,
            tensor: t.name.clone(),
            file_offset: abs,
            len: new_bytes.len(),
            sha256_before: sha_before,
            sha256_after: sha_after,
            backup_path: backup_path.to_string_lossy().into_owned(),
            target: target.to_string(),
        };
        self.file
            .write_all(format!("{}\n", rec.to_json_line()).as_bytes())
            .map_err(Error::Io)?;
        self.file.flush().map_err(Error::Io)?;
        self.count += 1;
        Ok(rec)
    }

    /// Undo every recorded patch, newest first, verifying each restore by digest.
    ///
    /// Only file-target patches are undone (live-process patches die with the
    /// process; their records stay in the journal for audit).
    /// Returns the number of restored patches.
    pub fn undo_all(&self, g: &GgufFile) -> Result<usize> {
        let recs = self.records();
        let mut n = 0;
        for r in recs.iter().rev() {
            if r.target != "file" {
                continue;
            }
            let backup = fs::read(&r.backup_path).map_err(Error::Io)?;
            if backup.len() != r.len {
                return Err(Error::PatchVerify {
                    offset: r.file_offset,
                    want: format!("{} bytes", r.len),
                    got: format!("{} bytes", backup.len()),
                });
            }
            if sha256_hex(&backup) != r.sha256_before {
                return Err(Error::PatchVerify {
                    offset: r.file_offset,
                    want: r.sha256_before.clone(),
                    got: sha256_hex(&backup),
                });
            }
            g.write_at(r.file_offset, &backup)?;
            // verify the file now matches the pre-patch digest
            let mut cur = vec![0u8; r.len];
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                g.file()
                    .read_at(&mut cur, r.file_offset)
                    .map_err(Error::Io)?;
            }
            #[cfg(not(unix))]
            {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = g.file().try_clone().map_err(Error::Io)?;
                f.seek(SeekFrom::Start(r.file_offset)).map_err(Error::Io)?;
                f.read_exact(&mut cur).map_err(Error::Io)?;
            }
            let got = sha256_hex(&cur);
            if got != r.sha256_before {
                return Err(Error::PatchVerify {
                    offset: r.file_offset,
                    want: r.sha256_before.clone(),
                    got,
                });
            }
            n += 1;
        }
        Ok(n)
    }

    /// Verify the file still matches the journal's *post-patch* digests.
    ///
    /// Returns the number of records whose current bytes do NOT match
    /// `sha256_after` — i.e. outside interference (or an already-undone patch).
    pub fn verify(&self, g: &GgufFile) -> Result<usize> {
        let mut mismatched = 0;
        for r in self.records() {
            let mut cur = vec![0u8; r.len];
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                g.file()
                    .read_at(&mut cur, r.file_offset)
                    .map_err(Error::Io)?;
            }
            #[cfg(not(unix))]
            {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = g.file().try_clone().map_err(Error::Io)?;
                f.seek(SeekFrom::Start(r.file_offset)).map_err(Error::Io)?;
                f.read_exact(&mut cur).map_err(Error::Io)?;
            }
            if sha256_hex(&cur) != r.sha256_after {
                mismatched += 1;
            }
        }
        Ok(mismatched)
    }
}
