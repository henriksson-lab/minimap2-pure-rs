use super::MmIdx;
use crate::flags::IdxFlags;
#[cfg(test)]
use crate::junc::JUNC_ANNO;
use crate::junc::{JumpDb, JumpEdge};
use crate::types::{IdxSeq, MM_IDX_MAGIC};
use std::io::{self, BufRead, BufWriter, Read, Write};

const MM2RS_ALT_MAGIC: &[u8; 4] = b"ALT\0";
const MM2RS_JUMP_MAGIC: &[u8; 4] = b"JJP\0";

/// Write an index to a binary .mmi file. Matches upstream `mm_idx_dump()`.
///
/// # Parameters
/// * `w` - destination writer (wrapped in a 64 KiB BufWriter internally)
/// * `mi` - index to serialize; little-endian-only on-disk layout
pub fn idx_dump<W: Write>(w: &mut W, mi: &MmIdx) -> io::Result<()> {
    idx_dump_inner(w, mi, false)
}

/// Write a Rust-extended index with optional ALT/JUMP metadata.
///
/// This format is readable by `idx_load_with_extensions()` but intentionally
/// not used for normal `.mmi` output because upstream minimap2 treats trailing
/// private bytes as extra index parts.
pub fn idx_dump_with_extensions<W: Write>(w: &mut W, mi: &MmIdx) -> io::Result<()> {
    idx_dump_inner(w, mi, true)
}

fn idx_dump_inner<W: Write>(w: &mut W, mi: &MmIdx, write_extensions: bool) -> io::Result<()> {
    // Little-endian-only: we cast &[u32]/&[u64] directly to &[u8] to match
    // C's fwrite(ptr, elem_size, count, fp). Rewrite per-element on BE if needed.
    const _: () = assert!(cfg!(target_endian = "little"));

    // 64 KiB matches stdio's buffering granularity. Larger buffers batch
    // kernel writes into giant syscalls, which on NFS backlogs ACKs until
    // close() — causing multi-second close stalls.
    let mut w = BufWriter::with_capacity(1 << 16, w);

    w.write_all(MM_IDX_MAGIC)?;
    let header: [u32; 5] = [
        mi.w as u32,
        mi.k as u32,
        mi.bucket_bits as u32,
        mi.seqs.len() as u32,
        mi.flag.bits() as u32,
    ];
    w.write_all(u32_slice_as_bytes(&header))?;

    let mut sum_len: u64 = 0;
    for seq in &mi.seqs {
        let name_bytes = seq.name.as_bytes();
        let l = name_bytes.len() as u8;
        w.write_all(&[l])?;
        if l > 0 {
            w.write_all(&name_bytes[..l as usize])?;
        }
        w.write_all(&seq.len.to_le_bytes())?;
        sum_len += seq.len as u64;
    }

    // Bucket output matches C's on-disk layout:
    //   [n : i32]               # number of u64 positions in p (multi-hit only)
    //   [p[0..n] : u64]         # multi-hit positions (singletons excluded)
    //   [size : u32]            # hash entry count
    //   (key, val) pairs : u64  # key LSB = 1 marks singleton (val = position)
    //                           # key LSB = 0 marks multi  (val = (offset<<32)|count)
    //
    // In memory, singletons are already stored as key|1 -> position. Multi-hit
    // entries use val = (offset<<32)|count into p[].
    let mut compact_p: Vec<u64> = Vec::new();
    let mut kv_pairs: Vec<u64> = Vec::new();
    for b in &mi.buckets {
        compact_p.clear();
        kv_pairs.clear();
        if let Some(h) = &b.h {
            kv_pairs.reserve(h.len() * 2);
            for (&key, &val) in h.iter() {
                if key & 1 != 0 {
                    kv_pairs.push(key);
                    kv_pairs.push(val);
                    continue;
                }
                let offset = (val >> 32) as usize;
                let count = (val as u32) as usize;
                let new_offset = compact_p.len() as u64;
                compact_p.extend_from_slice(&b.p[offset..offset + count]);
                kv_pairs.push(key);
                kv_pairs.push((new_offset << 32) | count as u64);
            }
        }
        let n = compact_p.len() as i32;
        w.write_all(&n.to_le_bytes())?;
        w.write_all(u64_slice_as_bytes(&compact_p))?;
        let size: u32 = b.h.as_ref().map_or(0, |h| h.len() as u32);
        w.write_all(&size.to_le_bytes())?;
        w.write_all(u64_slice_as_bytes(&kv_pairs))?;
    }

    if !mi.flag.contains(IdxFlags::NO_SEQ) {
        let n_words = (sum_len.div_ceil(8)) as usize;
        let avail = mi.packed_seq.len().min(n_words);
        // Chunked write: C's stdio pushes a steady stream of ~4KB writes to
        // the kernel, letting NFS ACK them in parallel with computation. A
        // single giant write() syscall backlogs all ACKs to close() time and
        // stalls for ~10s on NFS. Chunking matches NFS wsize (512KB) and keeps
        // the pipeline full.
        let bytes = u32_slice_as_bytes(&mi.packed_seq[..avail]);
        const WRITE_CHUNK: usize = 1 << 19; // 512 KiB
        for chunk in bytes.chunks(WRITE_CHUNK) {
            w.write_all(chunk)?;
        }
        if n_words > avail {
            let pad_bytes = (n_words - avail) * 4;
            let zeros = [0u8; 4096];
            let mut remaining = pad_bytes;
            while remaining > 0 {
                let chunk = remaining.min(zeros.len());
                w.write_all(&zeros[..chunk])?;
                remaining -= chunk;
            }
        }
    }
    if write_extensions && (mi.n_alt > 0 || mi.seqs.iter().any(|seq| seq.is_alt)) {
        w.write_all(MM2RS_ALT_MAGIC)?;
        w.write_all(&(mi.seqs.len() as u32).to_le_bytes())?;
        let alt_flags: Vec<u8> = mi.seqs.iter().map(|s| s.is_alt as u8).collect();
        w.write_all(&alt_flags)?;
    }
    if write_extensions {
        if let Some(jump_db) = &mi.jump_db {
            w.write_all(MM2RS_JUMP_MAGIC)?;
            w.write_all(&(jump_db.jumps.len() as u32).to_le_bytes())?;
            for jumps in &jump_db.jumps {
                w.write_all(&(jumps.len() as u32).to_le_bytes())?;
                for jump in jumps {
                    w.write_all(&jump.off.to_le_bytes())?;
                    w.write_all(&jump.off2.to_le_bytes())?;
                    w.write_all(&jump.cnt.to_le_bytes())?;
                    w.write_all(&jump.strand.to_le_bytes())?;
                    w.write_all(&jump.flag.to_le_bytes())?;
                }
            }
        }
    }
    w.flush()?;
    Ok(())
}

#[inline]
fn u32_slice_as_bytes(s: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding; len * 4 bytes always fit into the Vec's
    // allocation. target_endian assertion in idx_dump guarantees LE layout.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

#[inline]
fn u64_slice_as_bytes(s: &[u64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

#[cfg(target_endian = "little")]
#[inline]
fn u32_slice_as_bytes_mut(s: &mut [u32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

#[cfg(target_endian = "little")]
#[inline]
fn u64_slice_as_bytes_mut(s: &mut [u64]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

#[cfg(target_endian = "little")]
fn read_u32_array<R: Read>(r: &mut R, n: usize) -> io::Result<Vec<u32>> {
    let mut v = vec![0u32; n];
    r.read_exact(u32_slice_as_bytes_mut(&mut v))?;
    Ok(v)
}

#[cfg(not(target_endian = "little"))]
fn read_u32_array<R: Read>(r: &mut R, n: usize) -> io::Result<Vec<u32>> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let mut buf = [0u8; 4];
        r.read_exact(&mut buf)?;
        v.push(u32::from_le_bytes(buf));
    }
    Ok(v)
}

#[cfg(target_endian = "little")]
fn read_u64_array<R: Read>(r: &mut R, n: usize) -> io::Result<Vec<u64>> {
    let mut v = vec![0u64; n];
    r.read_exact(u64_slice_as_bytes_mut(&mut v))?;
    Ok(v)
}

#[cfg(not(target_endian = "little"))]
fn read_u64_array<R: Read>(r: &mut R, n: usize) -> io::Result<Vec<u64>> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf)?;
        v.push(u64::from_le_bytes(buf));
    }
    Ok(v)
}

/// Load an index from a binary .mmi file. Matches mm_idx_load().
///
/// # Parameters
/// * `r` - source reader positioned at start of an .mmi stream
pub fn idx_load<R: Read>(r: &mut R) -> io::Result<Option<MmIdx>> {
    idx_load_core(r)
}

/// Load an index from a Rust-extended stream, preserving optional ALT/JUMP
/// metadata. The caller must keep the `BufRead` wrapper alive when reading
/// concatenated index parts so extension probing cannot discard buffered bytes.
pub fn idx_load_with_extensions<R: BufRead>(r: &mut R) -> io::Result<Option<MmIdx>> {
    idx_load_buf_inner(r, true)
}

pub(crate) fn idx_load_buf<R: BufRead>(r: &mut R) -> io::Result<Option<MmIdx>> {
    idx_load_buf_inner(r, true)
}

fn idx_load_buf_inner<R: BufRead>(r: &mut R, read_extensions: bool) -> io::Result<Option<MmIdx>> {
    let Some(mut mi) = idx_load_core(r)? else {
        return Ok(None);
    };
    if read_extensions {
        read_optional_extensions(r, &mut mi)?;
    }
    Ok(Some(mi))
}

fn idx_load_core<R: Read>(r: &mut R) -> io::Result<Option<MmIdx>> {
    // Magic
    let mut magic = [0u8; 4];
    if r.read_exact(&mut magic).is_err() {
        return Ok(None);
    }
    if &magic != MM_IDX_MAGIC {
        return Ok(None);
    }
    // Header
    let header_vec = read_u32_array(r, 5)?;
    let header: [u32; 5] = header_vec.try_into().unwrap();
    let [w, k, b, n_seq, flag] = header;
    let idx_flags = IdxFlags::from_bits_truncate(flag as i32);

    let mut mi = MmIdx::new(w as i32, k as i32, b as i32, idx_flags);

    // Sequence metadata
    let mut sum_len: u64 = 0;
    for _ in 0..n_seq {
        let mut l_buf = [0u8; 1];
        r.read_exact(&mut l_buf)?;
        let l = l_buf[0] as usize;
        let name = if l > 0 {
            let mut name_buf = vec![0u8; l];
            r.read_exact(&mut name_buf)?;
            String::from_utf8_lossy(&name_buf).to_string()
        } else {
            String::new()
        };
        let mut len_buf = [0u8; 4];
        r.read_exact(&mut len_buf)?;
        let len = u32::from_le_bytes(len_buf);
        mi.seqs.push(IdxSeq {
            name,
            offset: sum_len,
            len,
            is_alt: false,
        });
        sum_len += len as u64;
    }

    // Buckets
    for bucket in &mut mi.buckets {
        let mut n_buf = [0u8; 4];
        r.read_exact(&mut n_buf)?;
        let n = i32::from_le_bytes(n_buf);
        if n < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "negative bucket position count",
            ));
        }
        let n = n as usize;
        bucket.p = read_u64_array(r, n)?;
        let mut size_buf = [0u8; 4];
        r.read_exact(&mut size_buf)?;
        let size = u32::from_le_bytes(size_buf) as usize;
        if size > 0 {
            let mut h = hashbrown::HashMap::with_capacity(size);
            let kv = read_u64_array(
                r,
                size.checked_mul(2).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "bucket hash is too large")
                })?,
            )?;
            for pair in kv.chunks_exact(2) {
                let key = pair[0];
                let val = pair[1];
                if key & 1 != 0 {
                    h.insert(key, val);
                    continue;
                }
                h.insert(key, val);
            }
            bucket.h = Some(h);
        }
    }

    // Packed sequence
    if !idx_flags.contains(IdxFlags::NO_SEQ) {
        let n_words = (sum_len.div_ceil(8)) as usize;
        mi.packed_seq = read_u32_array(r, n_words)?;
    }

    Ok(Some(mi))
}

fn read_optional_extensions<R: BufRead>(r: &mut R, mi: &mut MmIdx) -> io::Result<()> {
    loop {
        let buf = r.fill_buf()?;
        if buf.len() < 4 {
            return Ok(());
        }
        let magic = [buf[0], buf[1], buf[2], buf[3]];
        if &magic == MM2RS_ALT_MAGIC {
            r.consume(4);
            read_alt_extension(r, mi)?;
        } else if &magic == MM2RS_JUMP_MAGIC {
            r.consume(4);
            read_jump_extension(r, mi)?;
        } else {
            return Ok(());
        }
    }
}

fn read_alt_extension<R: Read>(r: &mut R, mi: &mut MmIdx) -> io::Result<()> {
    let mut n_buf = [0u8; 4];
    r.read_exact(&mut n_buf)?;
    let n_seq = u32::from_le_bytes(n_buf) as usize;
    let mut n_alt = 0i32;
    for i in 0..n_seq {
        let mut flag = [0u8; 1];
        r.read_exact(&mut flag)?;
        if let Some(seq) = mi.seqs.get_mut(i) {
            seq.is_alt = flag[0] != 0;
            if seq.is_alt {
                n_alt += 1;
            }
        }
    }
    mi.n_alt = n_alt;
    Ok(())
}

fn read_jump_extension<R: Read>(r: &mut R, mi: &mut MmIdx) -> io::Result<()> {
    let mut n_buf = [0u8; 4];
    r.read_exact(&mut n_buf)?;
    let n_seq = u32::from_le_bytes(n_buf) as usize;
    let mut jumps = Vec::with_capacity(n_seq);
    for _ in 0..n_seq {
        r.read_exact(&mut n_buf)?;
        let n_jump = u32::from_le_bytes(n_buf) as usize;
        let mut seq_jumps = Vec::with_capacity(n_jump);
        for _ in 0..n_jump {
            let mut off = [0u8; 4];
            let mut off2 = [0u8; 4];
            let mut cnt = [0u8; 4];
            let mut strand = [0u8; 2];
            let mut flag = [0u8; 2];
            r.read_exact(&mut off)?;
            r.read_exact(&mut off2)?;
            r.read_exact(&mut cnt)?;
            r.read_exact(&mut strand)?;
            r.read_exact(&mut flag)?;
            seq_jumps.push(JumpEdge {
                off: i32::from_le_bytes(off),
                off2: i32::from_le_bytes(off2),
                cnt: i32::from_le_bytes(cnt),
                strand: i16::from_le_bytes(strand),
                flag: u16::from_le_bytes(flag),
            });
        }
        jumps.push(seq_jumps);
    }
    mi.jump_db = Some(JumpDb { jumps });
    Ok(())
}

/// Check if a file is a minimap2 index by reading the magic bytes.
///
/// # Parameters
/// * `path` - file path; "-" (stdin) always returns false
pub fn is_idx_file(path: &str) -> io::Result<bool> {
    if path == "-" {
        return Ok(false);
    }
    let mut f = std::fs::File::open(path)?;
    let mut magic = [0u8; 4];
    match f.read_exact(&mut magic) {
        Ok(()) => Ok(&magic == MM_IDX_MAGIC),
        Err(_) => Ok(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dump_load_roundtrip() {
        let seqs: Vec<&[u8]> = vec![
            b"ACGTACGTACGTACGTACGTACGTACGTACGT",
            b"TGCATGCATGCATGCATGCATGCATGCATGCA",
        ];
        let names = vec!["seq1", "seq2"];
        let mi = MmIdx::build_from_str(10, 15, false, 14, &seqs, Some(&names)).unwrap();

        // Dump to buffer
        let mut buf = Vec::new();
        idx_dump(&mut buf, &mi).unwrap();

        // Load from buffer
        let mut cursor = io::Cursor::new(buf);
        let mi2 = idx_load(&mut cursor).unwrap().unwrap();

        assert_eq!(mi2.w, mi.w);
        assert_eq!(mi2.k, mi.k);
        assert_eq!(mi2.bucket_bits, mi.bucket_bits);
        assert_eq!(mi2.seqs.len(), mi.seqs.len());
        assert_eq!(mi2.seqs[0].name, "seq1");
        assert_eq!(mi2.seqs[1].name, "seq2");
        assert_eq!(mi2.seqs[0].len, 32);
        assert_eq!(mi2.seqs[1].len, 32);

        // Verify sequence data survived
        let mut buf1 = vec![0u8; 4];
        let mut buf2 = vec![0u8; 4];
        mi.getseq(0, 0, 4, &mut buf1);
        mi2.getseq(0, 0, 4, &mut buf2);
        assert_eq!(buf1, buf2);
    }

    #[test]
    fn test_dump_load_keeps_singletons_out_of_bucket_positions() {
        let mut mi = MmIdx::new(1, 1, 0, IdxFlags::NO_SEQ);
        mi.seqs.push(IdxSeq {
            name: "seq1".to_string(),
            offset: 0,
            len: 8,
            is_alt: false,
        });
        let minier = 0x123u64;
        let pos = 42u64;
        mi.buckets[0].add(crate::types::Mm128::new((minier << 8) | 1, pos));
        mi.buckets[0].post_process(0);
        assert!(mi.buckets[0].p.is_empty());

        let mut buf = Vec::new();
        idx_dump(&mut buf, &mi).unwrap();

        let mut cursor = io::Cursor::new(buf);
        let loaded = idx_load(&mut cursor).unwrap().unwrap();
        let key = minier << 1;
        let (n, positions) = loaded.get(minier);
        assert_eq!(n, 1);
        assert_eq!(positions, &[pos]);
        assert!(loaded.buckets[0].p.is_empty());
        assert!(loaded.buckets[0]
            .h
            .as_ref()
            .unwrap()
            .contains_key(&(key | 1)));
    }

    #[test]
    fn test_dump_load_roundtrip_preserves_alt() {
        let seqs: Vec<&[u8]> = vec![
            b"ACGTACGTACGTACGTACGTACGTACGTACGT",
            b"TGCATGCATGCATGCATGCATGCATGCATGCA",
        ];
        let names = vec!["seq1", "seq2_alt"];
        let mut mi = MmIdx::build_from_str(10, 15, false, 14, &seqs, Some(&names)).unwrap();
        mi.seqs[1].is_alt = true;
        mi.n_alt = 1;

        let mut buf = Vec::new();
        idx_dump(&mut buf, &mi).unwrap();
        assert!(!buf
            .windows(MM2RS_ALT_MAGIC.len())
            .any(|window| window == MM2RS_ALT_MAGIC));

        buf.clear();
        idx_dump_with_extensions(&mut buf, &mi).unwrap();

        let mut cursor = std::io::BufReader::new(io::Cursor::new(buf));
        let mi2 = idx_load_with_extensions(&mut cursor).unwrap().unwrap();

        assert_eq!(mi2.n_alt, 1);
        assert!(!mi2.seqs[0].is_alt);
        assert!(mi2.seqs[1].is_alt);
    }

    #[test]
    fn test_dump_truncates_overlong_name_to_one_byte_length() {
        let seqs: Vec<&[u8]> = vec![b"ACGTACGTACGTACGT"];
        let long_name = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".repeat(12);
        let names = vec![long_name.as_str()];
        let mi = MmIdx::build_from_str(10, 15, false, 14, &seqs, Some(&names)).unwrap();

        let mut buf = Vec::new();
        idx_dump(&mut buf, &mi).unwrap();

        let mut cursor = std::io::BufReader::new(io::Cursor::new(buf));
        let mi2 = idx_load_with_extensions(&mut cursor).unwrap().unwrap();
        let expected_len = long_name.len() as u8 as usize;

        assert_eq!(mi2.seqs.len(), 1);
        assert_eq!(mi2.seqs[0].name, &long_name[..expected_len]);
        assert_eq!(mi2.seqs[0].len, 16);
        let mut orig_seq = vec![0u8; 16];
        let mut loaded_seq = vec![0u8; 16];
        mi.getseq(0, 0, 16, &mut orig_seq);
        mi2.getseq(0, 0, 16, &mut loaded_seq);
        assert_eq!(orig_seq, loaded_seq);
    }

    #[test]
    fn test_dump_load_roundtrip_preserves_jump_db() {
        let seqs: Vec<&[u8]> = vec![b"ACGTACGTACGTACGT"];
        let names = vec!["seq1"];
        let mut mi = MmIdx::build_from_str(10, 15, false, 14, &seqs, Some(&names)).unwrap();
        mi.jump_db = Some(JumpDb {
            jumps: vec![vec![
                JumpEdge {
                    off: 10,
                    off2: 30,
                    cnt: 2,
                    strand: 1,
                    flag: JUNC_ANNO,
                },
                JumpEdge {
                    off: 30,
                    off2: 10,
                    cnt: 2,
                    strand: 1,
                    flag: JUNC_ANNO,
                },
            ]],
        });

        let mut buf = Vec::new();
        idx_dump(&mut buf, &mi).unwrap();
        assert!(!buf
            .windows(MM2RS_JUMP_MAGIC.len())
            .any(|window| window == MM2RS_JUMP_MAGIC));

        buf.clear();
        idx_dump_with_extensions(&mut buf, &mi).unwrap();

        let mut cursor = std::io::BufReader::new(io::Cursor::new(buf));
        let mi2 = idx_load_with_extensions(&mut cursor).unwrap().unwrap();
        let jump_db = mi2.jump_db.as_ref().unwrap();
        assert_eq!(jump_db.jumps.len(), 1);
        assert_eq!(jump_db.jumps[0].len(), 2);
        assert_eq!(jump_db.jumps[0][0].off, 10);
        assert_eq!(jump_db.jumps[0][0].off2, 30);
        assert_eq!(jump_db.jumps[0][0].cnt, 2);
        assert_eq!(jump_db.jumps[0][0].strand, 1);
        assert_eq!(jump_db.jumps[0][0].flag, JUNC_ANNO);
    }

    #[test]
    fn test_is_idx_file() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(MM_IDX_MAGIC).unwrap();
        f.flush().unwrap();
        assert!(is_idx_file(f.path().to_str().unwrap()).unwrap());

        let mut f2 = tempfile::NamedTempFile::new().unwrap();
        f2.write_all(b"NOPE").unwrap();
        f2.flush().unwrap();
        assert!(!is_idx_file(f2.path().to_str().unwrap()).unwrap());
    }

    #[test]
    fn test_public_idx_load_does_not_consume_next_concatenated_part() {
        let mi1 =
            MmIdx::build_from_str(5, 4, false, 10, &[b"ACGTACGT" as &[u8]], Some(&["r1"])).unwrap();
        let mi2 =
            MmIdx::build_from_str(5, 4, false, 10, &[b"TGCATGCA" as &[u8]], Some(&["r2"])).unwrap();
        let mut buf = Vec::new();
        idx_dump(&mut buf, &mi1).unwrap();
        idx_dump(&mut buf, &mi2).unwrap();

        let mut cursor = io::Cursor::new(buf);
        let part1 = idx_load(&mut cursor).unwrap().unwrap();
        let part2 = idx_load(&mut cursor).unwrap().unwrap();

        assert_eq!(part1.seqs[0].name, "r1");
        assert_eq!(part2.seqs[0].name, "r2");
    }
}
