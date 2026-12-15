use super::{bucket::IdxBucket, MmIdx};
use crate::flags::IdxFlags;
#[cfg(test)]
use crate::junc::JUNC_ANNO;
use crate::junc::{JumpDb, JumpEdge};
use crate::types::{IdxSeq, MM_IDX_MAGIC};
use std::io::{self, BufRead, BufWriter, Read, Write};

const MM2RS_ALT_MAGIC: &[u8; 4] = b"ALT\0";
const MM2RS_JUMP_MAGIC: &[u8; 4] = b"JJP\0";
#[cfg(target_endian = "little")]
const ARRAY_READ_BYTES: usize = 1 << 20;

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
                compact_p.extend_from_slice(bucket_positions(&b.p, offset, count)?);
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
    read_le_array(r, n, u32_slice_as_bytes_mut, |_| Ok(()))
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
fn read_u64_array<R: Read>(
    r: &mut R,
    n: usize,
    check_chunk: impl FnMut(&[u64]) -> io::Result<()>,
) -> io::Result<Vec<u64>> {
    read_le_array(r, n, u64_slice_as_bytes_mut, check_chunk)
}

#[cfg(not(target_endian = "little"))]
fn read_u64_array<R: Read>(
    r: &mut R,
    n: usize,
    mut check_chunk: impl FnMut(&[u64]) -> io::Result<()>,
) -> io::Result<Vec<u64>> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf)?;
        let value = u64::from_le_bytes(buf);
        check_chunk(std::slice::from_ref(&value))?;
        v.push(value);
    }
    Ok(v)
}

#[cfg(target_endian = "little")]
fn read_le_array<T: Copy + Default>(
    r: &mut impl Read,
    n: usize,
    as_bytes: fn(&mut [T]) -> &mut [u8],
    mut check_chunk: impl FnMut(&[T]) -> io::Result<()>,
) -> io::Result<Vec<T>> {
    let mut values = Vec::new();
    let chunk_len = ARRAY_READ_BYTES / std::mem::size_of::<T>();
    while values.len() < n {
        let start = values.len();
        let count = (n - start).min(chunk_len);
        values.try_reserve(count).map_err(io::Error::other)?;
        values.resize(start + count, T::default());
        let chunk = &mut values[start..];
        r.read_exact(as_bytes(chunk))?;
        check_chunk(chunk)?;
    }
    Ok(values)
}

fn bucket_positions(positions: &[u64], offset: usize, count: usize) -> io::Result<&[u64]> {
    positions
        .get(offset..)
        .and_then(|remaining| remaining.get(..count))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid bucket position range"))
}

/// Load an index from a binary .mmi file. Returns `Ok(None)` at end of input.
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
    match r.read_exact(&mut magic[..1]) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    r.read_exact(&mut magic[1..])?;
    if &magic != MM_IDX_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid MMI index part marker",
        ));
    }
    // Header
    let (w, k, b, n_seq, flag) = (
        read_u32(r)?,
        read_u32(r)?,
        read_u32(r)?,
        read_u32(r)?,
        read_u32(r)?,
    );
    let (w, k, b) = (w as i32, k as i32, b as i32);
    #[cfg(feature = "validateinput")]
    if !crate::sketch::valid_sketch_parameters(w, k) || !(0..=2 * k).contains(&b) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid index sketch parameters",
        ));
    }

    let idx_flags = IdxFlags::from_bits_truncate(flag as i32);
    let b = b.min(k.saturating_mul(2));
    let n_buckets = u32::try_from(b).ok().and_then(|b| 1usize.checked_shl(b));
    let Some(n_buckets) = n_buckets else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid index bucket bits",
        ));
    };
    let mut mi = MmIdx::empty(w.max(1), k, b, idx_flags);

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

    // The low 32 bits encode the position and strand. Store their exclusive
    // upper bound once per reference, including for contigs longer than 2^31.
    #[cfg(feature = "validateinput")]
    let position_limits: Vec<_> = mi
        .seqs
        .iter()
        .map(|seq| u64::from(seq.len.min(1 << 31)) << 1)
        .collect();
    #[cfg(feature = "validateinput")]
    let check_positions = |chunk: &[u64]| validate_positions(&position_limits, chunk);
    #[cfg(not(feature = "validateinput"))]
    let check_positions = |_: &[u64]| Ok(());

    // Buckets
    for _ in 0..n_buckets {
        let mut bucket = IdxBucket::new();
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
        bucket.p = read_u64_array(r, n, check_positions)?;
        let mut size_buf = [0u8; 4];
        r.read_exact(&mut size_buf)?;
        let size = u32::from_le_bytes(size_buf) as usize;
        if size > 0 {
            let kv = read_u64_array(
                r,
                size.checked_mul(2).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "bucket hash is too large")
                })?,
                |_| Ok(()),
            )?;
            let mut h = hashbrown::HashMap::new();
            h.try_reserve(size)
                .map_err(|e| io::Error::other(format!("{e:?}")))?;
            for pair in kv.chunks_exact(2) {
                let key = pair[0];
                let val = pair[1];
                #[cfg(feature = "validateinput")]
                if key & 1 == 0 {
                    bucket_positions(&bucket.p, (val >> 32) as usize, (val as u32) as usize)?;
                } else if !valid_position(&position_limits, val) {
                    return Err(invalid_position());
                }
                h.insert(key, val);
            }
            bucket.h = Some(h);
        }
        mi.buckets.try_reserve(1).map_err(io::Error::other)?;
        mi.buckets.push(bucket);
    }

    // Packed sequence
    if !idx_flags.contains(IdxFlags::NO_SEQ) {
        let n_words = usize::try_from(sum_len.div_ceil(8)).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "packed reference is too large")
        })?;
        mi.packed_seq = read_u32_array(r, n_words)?;
        #[cfg(feature = "validateinput")]
        if !usize::try_from(sum_len)
            .ok()
            .is_some_and(|len| crate::seq::packed::valid_nt4(&mi.packed_seq, len))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid packed reference symbol",
            ));
        }
    }

    Ok(Some(mi))
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0; 4];
    r.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

#[cfg(feature = "validateinput")]
#[inline]
fn valid_position(limits: &[u64], position: u64) -> bool {
    let rid = (position >> 32) as usize;
    u64::from(position as u32) < limits.get(rid).copied().unwrap_or(0)
}

#[cfg(feature = "validateinput")]
fn validate_positions(limits: &[u64], positions: &[u64]) -> io::Result<()> {
    let valid = match limits {
        // A nonzero reference ID sets a bit above this reference's limit.
        // Checking the maximum also gives the compiler a vectorizable loop.
        [limit] => positions
            .iter()
            .copied()
            .max()
            .map(|max| max < *limit)
            .unwrap_or(true),
        _ => positions
            .iter()
            .all(|&position| valid_position(limits, position)),
    };
    if valid {
        Ok(())
    } else {
        Err(invalid_position())
    }
}

#[cfg(feature = "validateinput")]
#[cold]
fn invalid_position() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "index position is outside its reference sequence",
    )
}

fn read_optional_extensions<R: BufRead>(r: &mut R, mi: &mut MmIdx) -> io::Result<()> {
    loop {
        // A part starts with 'M'. Leave its bytes in the reader, even if
        // fill_buf exposes fewer than four bytes at a buffer boundary.
        let expected = match r.fill_buf()?.first() {
            Some(b'A') => MM2RS_ALT_MAGIC,
            Some(b'J') => MM2RS_JUMP_MAGIC,
            _ => return Ok(()),
        };
        let mut magic = [0; 4];
        r.read_exact(&mut magic)?;
        if &magic != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid index extension marker",
            ));
        }
        if &magic == MM2RS_ALT_MAGIC {
            read_alt_extension(r, mi)?;
        } else {
            read_jump_extension(r, mi)?;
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
    let mut jumps = Vec::new();
    for _ in 0..n_seq {
        r.read_exact(&mut n_buf)?;
        let n_jump = u32::from_le_bytes(n_buf) as usize;
        let mut seq_jumps = Vec::new();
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
            seq_jumps.try_reserve(1).map_err(io::Error::other)?;
            seq_jumps.push(JumpEdge {
                off: i32::from_le_bytes(off),
                off2: i32::from_le_bytes(off2),
                cnt: i32::from_le_bytes(cnt),
                strand: i16::from_le_bytes(strand),
                flag: u16::from_le_bytes(flag),
            });
        }
        jumps.try_reserve(1).map_err(io::Error::other)?;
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
    fn malformed_index_returns_an_error() {
        let mut bytes = MM_IDX_MAGIC.to_vec();
        for field in [10, 15, u32::MAX, 0, IdxFlags::NO_SEQ.bits() as u32] {
            bytes.extend_from_slice(&field.to_le_bytes());
        }
        let error = idx_load(&mut bytes.as_slice()).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);

        let error = idx_load(&mut &MM_IDX_MAGIC[..2]).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        assert!(idx_load(&mut &[][..]).unwrap().is_none());
        let error = idx_load(&mut &b"BAD\0"[..]).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn hash_entry_validation_is_optional() {
        let mut bytes = MM_IDX_MAGIC.to_vec();
        for field in [1, 1, 0, 0, IdxFlags::NO_SEQ.bits() as u32, 0, 1] {
            bytes.extend_from_slice(&field.to_le_bytes());
        }
        for (key, value) in [(0u64, 2u64), (1, 0)] {
            let mut index = bytes.clone();
            index.extend_from_slice(&key.to_le_bytes());
            index.extend_from_slice(&value.to_le_bytes());
            let result = idx_load(&mut index.as_slice());
            if cfg!(feature = "validateinput") {
                assert_eq!(result.err().unwrap().kind(), io::ErrorKind::InvalidData);
            } else {
                assert!(result.unwrap().is_some());
            }
        }
    }

    #[test]
    fn packed_base_validation_ignores_padding_and_is_optional() {
        let mut bytes = MM_IDX_MAGIC.to_vec();
        for field in [1u32, 1, 0, 1, 0] {
            bytes.extend_from_slice(&field.to_le_bytes());
        }
        bytes.push(0); // No sequence name.
        for field in [1u32, 0, 0] {
            bytes.extend_from_slice(&field.to_le_bytes());
        }
        let packed = bytes.len();
        bytes.extend_from_slice(&0xffff_fff4u32.to_le_bytes());
        assert!(idx_load(&mut bytes.as_slice()).unwrap().is_some());

        bytes[packed] = 0xf7;
        let result = idx_load(&mut bytes.as_slice());
        if cfg!(feature = "validateinput") {
            assert_eq!(result.err().unwrap().kind(), io::ErrorKind::InvalidData);
        } else {
            let mut base = [0];
            assert_eq!(result.unwrap().unwrap().getseq(0, 0, 1, &mut base), 1);
            assert_eq!(base, [4]);
        }
    }

    #[cfg(all(feature = "validateinput", target_endian = "little"))]
    #[test]
    fn invalid_multi_hit_position_is_reported_before_reading_the_next_chunk() {
        let mut bytes = MM_IDX_MAGIC.to_vec();
        let count = (ARRAY_READ_BYTES / 8 + 1) as u32;
        for field in [1, 1, 0, 0, IdxFlags::NO_SEQ.bits() as u32, count] {
            bytes.extend_from_slice(&field.to_le_bytes());
        }
        // There are no reference sequences, so the first chunk is already
        // invalid. The declared second chunk is absent.
        bytes.resize(bytes.len() + ARRAY_READ_BYTES, 0);
        let error = idx_load(&mut bytes.as_slice()).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[cfg(feature = "validateinput")]
    #[test]
    fn single_reference_positions_distinguish_the_strand_bit_from_the_reference_id() {
        let mut bytes = MM_IDX_MAGIC.to_vec();
        for field in [1, 1, 0, 1, IdxFlags::NO_SEQ.bits() as u32] {
            bytes.extend_from_slice(&field.to_le_bytes());
        }
        bytes.push(0); // No sequence name.
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        let position = bytes.len();
        bytes.extend_from_slice(&u64::from(u32::MAX).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes()); // No hash entries.
        assert!(idx_load(&mut bytes.as_slice()).unwrap().is_some());

        bytes[position..position + 8].copy_from_slice(&(1u64 << 32).to_le_bytes());
        let error = idx_load(&mut bytes.as_slice()).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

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
        let pos = 12u64;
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
    fn extension_markers_can_span_buffer_boundaries() {
        let mut first = MmIdx::new(1, 1, 0, IdxFlags::NO_SEQ);
        first.seqs.push(IdxSeq {
            name: "alt".into(),
            offset: 0,
            len: 1,
            is_alt: true,
        });
        first.n_alt = 1;
        first.jump_db = Some(JumpDb {
            jumps: vec![vec![]],
        });
        let second = MmIdx::new(2, 1, 0, IdxFlags::NO_SEQ);
        let mut bytes = Vec::new();
        idx_dump_with_extensions(&mut bytes, &first).unwrap();
        idx_dump(&mut bytes, &second).unwrap();

        let mut reader = std::io::BufReader::with_capacity(1, bytes.as_slice());
        let first = idx_load_with_extensions(&mut reader).unwrap().unwrap();
        assert!(first.seqs[0].is_alt);
        assert!(first.jump_db.is_some());
        let second = idx_load_with_extensions(&mut reader).unwrap().unwrap();
        assert_eq!(second.w, 2);
        assert!(idx_load_with_extensions(&mut reader).unwrap().is_none());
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
