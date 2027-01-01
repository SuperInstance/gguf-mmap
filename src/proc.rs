//! Live editing of GGUF tensors inside a **running** process (Linux).
//!
//! llama.cpp mmaps model files; a file-backed mapping shows up in
//! `/proc/<pid>/maps` with the path and a file offset. Given a tensor's
//! absolute file offset, [`live_addr`] converts it to the virtual address the
//! process is actually reading, and [`live_read`]/[`live_write`] go through
//! `/proc/<pid>/mem` — the kernel applies the change to the very pages the
//! inference engine sees. No restart, no reload.
//!
//! Permissions: writing `/proc/<pid>/mem` requires ptrace-attach rights over
//! the target (same uid + a permissive Yama setting, or CAP_SYS_PTRACE).
//! Reading maps of your own user's processes is normally allowed.
//!
//! On non-Linux targets every function returns an `Unsupported` error; the
//! module still compiles so downstream code stays portable.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::patch::Journal;
use crate::reader::{Error, GgufFile, Result};
use crate::sha256::sha256_hex;
use crate::tensor::TensorInfo;

/// One file-backed mapping from `/proc/<pid>/maps`.
#[derive(Clone, Debug, PartialEq)]
pub struct MappedRegion {
    /// Start virtual address.
    pub start: u64,
    /// End virtual address (exclusive).
    pub end: u64,
    /// File offset this mapping begins at.
    pub file_offset: u64,
    /// Permission string (e.g. `"rw-p"`, `"r--p"`).
    pub perms: String,
    /// Backing file path as printed by the kernel.
    pub path: String,
}

impl MappedRegion {
    /// `true` when the region covers absolute file offset `off`.
    pub fn covers(&self, off: u64) -> bool {
        off >= self.file_offset && off < self.file_offset + (self.end - self.start)
    }
    /// Virtual address for absolute file offset `off`, if covered.
    pub fn addr_of(&self, off: u64) -> Option<u64> {
        self.covers(off)
            .then(|| self.start + (off - self.file_offset))
    }
}

/// Parse `/proc/<pid>/maps` and return every region backed by a `*.gguf` file.
#[cfg(target_os = "linux")]
pub fn find_mapped_gguf(pid: u32) -> Result<Vec<MappedRegion>> {
    let maps = format!("/proc/{pid}/maps");
    let f = File::open(&maps).map_err(Error::Io)?;
    let mut out = Vec::new();
    for line in BufReader::new(f).lines() {
        let line = line.map_err(Error::Io)?;
        if let Some(r) = parse_maps_line(&line) {
            if r.path.ends_with(".gguf") {
                out.push(r);
            }
        }
    }
    Ok(out)
}

/// Parse `/proc/<pid>/maps` and return regions backing exactly `path`
/// (canonicalized on both sides; deleted-file suffixes are tolerated).
#[cfg(target_os = "linux")]
pub fn find_regions_for(pid: u32, path: &Path) -> Result<Vec<MappedRegion>> {
    let want = std::fs::canonicalize(path).map_err(Error::Io)?;
    let all = find_mapped_gguf_any(pid)?;
    Ok(all
        .into_iter()
        .filter(|r| {
            let p = r.path.trim_end_matches(" (deleted)");
            std::fs::canonicalize(p).map(|c| c == want).unwrap_or(false)
        })
        .collect())
}

#[cfg(target_os = "linux")]
fn find_mapped_gguf_any(pid: u32) -> Result<Vec<MappedRegion>> {
    let maps = format!("/proc/{pid}/maps");
    let f = File::open(&maps).map_err(Error::Io)?;
    let mut out = Vec::new();
    for line in BufReader::new(f).lines() {
        let line = line.map_err(Error::Io)?;
        if let Some(r) = parse_maps_line(&line) {
            out.push(r);
        }
    }
    Ok(out)
}

#[cfg(target_os = "linux")]
fn parse_maps_line(line: &str) -> Option<MappedRegion> {
    // 7f8a0c000000-7f8a0c100000 rw-p 00000000 fd:00 12345   /path/to/model.gguf
    let mut it = line
        .splitn(6, char::is_whitespace)
        .filter(|s| !s.is_empty());
    let range = it.next()?;
    let perms = it.next()?.to_string();
    let file_offset = u64::from_str_radix(it.next()?, 16).ok()?;
    let _dev = it.next()?;
    let _inode = it.next()?;
    let path = it.next().unwrap_or("").trim().to_string();
    if path.is_empty() {
        return None;
    }
    let (start, end) = range.split_once('-')?;
    Some(MappedRegion {
        start: u64::from_str_radix(start, 16).ok()?,
        end: u64::from_str_radix(end, 16).ok()?,
        file_offset,
        perms,
        path,
    })
}

/// Read `len` bytes at virtual address `addr` from process `pid`.
#[cfg(target_os = "linux")]
pub fn live_read(pid: u32, addr: u64, len: usize) -> Result<Vec<u8>> {
    use std::os::unix::fs::FileExt;
    let f = File::open(format!("/proc/{pid}/mem")).map_err(Error::Io)?;
    let mut buf = vec![0u8; len];
    let mut off = 0usize;
    while off < len {
        let n = f
            .read_at(&mut buf[off..], addr + off as u64)
            .map_err(Error::Io)?;
        if n == 0 {
            return Err(Error::Truncated);
        }
        off += n;
    }
    Ok(buf)
}

/// Write `bytes` at virtual address `addr` in process `pid`.
///
/// Requires ptrace-attach rights over the target (same uid + permissive Yama,
/// or CAP_SYS_PTRACE); otherwise the open/write fails with `EPERM`.
#[cfg(target_os = "linux")]
pub fn live_write(pid: u32, addr: u64, bytes: &[u8]) -> Result<()> {
    use std::os::unix::fs::FileExt;
    let f = std::fs::OpenOptions::new()
        .write(true)
        .open(format!("/proc/{pid}/mem"))
        .map_err(Error::Io)?;
    let mut off = 0usize;
    while off < bytes.len() {
        let n = f
            .write_at(&bytes[off..], addr + off as u64)
            .map_err(Error::Io)?;
        if n == 0 {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "live_write",
            )));
        }
        off += n;
    }
    Ok(())
}

/// Witnessed live patch: same journal semantics as [`Journal::patch`], but the
/// write lands in the running process's pages via `/proc/<pid>/mem`, and the
/// record's `target` is `proc:<pid>`.
///
/// The `GgufFile` must be the SAME file the process has mapped (use
/// [`find_regions_for`] to confirm); offsets come from its tensor directory.
#[cfg(target_os = "linux")]
pub fn live_patch(
    pid: u32,
    g: &GgufFile,
    regions: &[MappedRegion],
    t: &TensorInfo,
    offset_in_tensor: u64,
    new_bytes: &[u8],
    journal: &mut Journal,
) -> Result<crate::patch::PatchRecord> {
    let tlen = t.byte_len().ok_or(Error::DTypeUnknown(t.dtype.code))?;
    if offset_in_tensor + new_bytes.len() as u64 > tlen {
        return Err(Error::OutOfBounds {
            tensor: t.name.clone(),
            need: offset_in_tensor + new_bytes.len() as u64,
            have: tlen,
        });
    }
    let abs = g.data_start() + t.offset + offset_in_tensor;
    let mut addr = None;
    for r in regions {
        if let Some(a) = r.addr_of(abs) {
            if r.end - r.start >= (abs - r.file_offset) + new_bytes.len() as u64 {
                addr = Some(a);
                break;
            }
        }
    }
    let addr = addr.ok_or(Error::Io(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        format!(
            "no mapped region covers file offset {abs} ({} bytes)",
            new_bytes.len()
        ),
    )))?;
    journal.patch_target(
        g,
        t,
        offset_in_tensor,
        new_bytes,
        &format!("proc:{pid}"),
        |abs2, bytes| {
            let a = addr + (abs2 - abs);
            // read-back verification inside the writer keeps the record honest
            let before = live_read(pid, a, bytes.len())?;
            let _ = sha256_hex(&before);
            live_write(pid, a, bytes)?;
            let after = live_read(pid, a, bytes.len())?;
            if after != bytes {
                return Err(Error::PatchVerify {
                    offset: abs2,
                    want: sha256_hex(bytes),
                    got: sha256_hex(&after),
                });
            }
            Ok(())
        },
    )
}

// --- non-Linux stubs --------------------------------------------------------

#[cfg(not(target_os = "linux"))]
pub fn find_mapped_gguf(_pid: u32) -> Result<Vec<MappedRegion>> {
    Err(Error::Io(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "live editing requires Linux /proc",
    )))
}
#[cfg(not(target_os = "linux"))]
pub fn find_regions_for(_pid: u32, _path: &Path) -> Result<Vec<MappedRegion>> {
    Err(Error::Io(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "live editing requires Linux /proc",
    )))
}
#[cfg(not(target_os = "linux"))]
pub fn live_read(_pid: u32, _addr: u64, _len: usize) -> Result<Vec<u8>> {
    Err(Error::Io(std::io::ErrorKind::Unsupported.into()))
}
#[cfg(not(target_os = "linux"))]
pub fn live_write(_pid: u32, _addr: u64, _bytes: &[u8]) -> Result<()> {
    Err(Error::Io(std::io::ErrorKind::Unsupported.into()))
}
#[cfg(not(target_os = "linux"))]
pub fn live_patch(
    _pid: u32,
    _g: &GgufFile,
    _regions: &[MappedRegion],
    _t: &TensorInfo,
    _offset_in_tensor: u64,
    _new_bytes: &[u8],
    _journal: &mut Journal,
) -> Result<crate::patch::PatchRecord> {
    Err(Error::Io(std::io::ErrorKind::Unsupported.into()))
}
