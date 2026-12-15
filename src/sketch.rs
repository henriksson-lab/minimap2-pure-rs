use crate::seq::SEQ_NT4_TABLE;
use crate::types::Mm128;

pub(crate) fn valid_sketch_parameters(w: i32, k: i32) -> bool {
    (1..256).contains(&w) && (1..=28).contains(&k)
}

/// Invertible hash function for k-mers. Matches hash64() from sketch.c.
#[inline]
fn hash64(mut key: u64, mask: u64) -> u64 {
    key = (!key).wrapping_add(key << 21) & mask;
    key ^= key >> 24;
    key = key.wrapping_add(key << 3).wrapping_add(key << 8) & mask; // * 265
    key ^= key >> 14;
    key = key.wrapping_add(key << 2).wrapping_add(key << 4) & mask; // * 21
    key ^= key >> 28;
    key = key.wrapping_add(key << 31) & mask;
    key
}

/// Simplified circular deque for HPC k-mer span tracking.
struct TinyQueue {
    front: usize,
    count: usize,
    a: [i32; 32],
}

impl TinyQueue {
    fn new() -> Self {
        Self {
            front: 0,
            count: 0,
            a: [0; 32],
        }
    }

    #[inline]
    fn push(&mut self, x: i32) {
        self.a[(self.count + self.front) & 0x1f] = x;
        self.count += 1;
    }

    #[inline]
    fn shift(&mut self) -> i32 {
        if self.count == 0 {
            return -1;
        }
        let x = self.a[self.front];
        self.front = (self.front + 1) & 0x1f;
        self.count -= 1;
        x
    }

    #[inline]
    fn reset(&mut self) {
        self.count = 0;
        self.front = 0;
    }
}

/// Invalid input to the minimizer sketch.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SketchError {
    #[error("sketch window size {0} must be in 1..256")]
    Window(usize),
    #[error("sketch k-mer size {0} must be in 1..=28")]
    Kmer(usize),
    #[error("sequence positions exceed the sketch's 31-bit coordinate field")]
    Length,
}

#[allow(clippy::needless_range_loop)]
/// Find symmetric (w,k)-minimizers on a DNA sequence.
///
/// Faithful port of mm_sketch() from sketch.c.
///
/// # Output encoding
/// - `p[i].x = hash64(kmer) << 8 | kmer_span`
/// - `p[i].y = rid << 32 | last_pos << 1 | strand`
///
/// Results are appended to `p`. Invalid parameters leave `p` unchanged.
///
/// # Parameters
/// * `seq` - ASCII DNA sequence (A/C/G/T/N); non-ACGT breaks the k-mer chain
/// * `w` - window size (>0, <256)
/// * `k` - k-mer size (>0, <=28)
/// * `rid` - 0-based reference id stored in the high 32 bits of each `y`
/// * `is_hpc` - if true, collapse homopolymer runs before hashing
/// * `p` - output vec; new minimizers are appended (existing entries preserved)
pub fn mm_sketch(seq: &[u8], w: usize, k: usize, rid: u32, is_hpc: bool, p: &mut Vec<Mm128>) {
    let _ = try_mm_sketch(seq, w, k, rid, is_hpc, p);
}

/// Checked version of [`mm_sketch`]. An empty sequence appends no minimizers.
/// Invalid parameters leave the output unchanged.
pub fn try_mm_sketch(
    seq: &[u8],
    w: usize,
    k: usize,
    rid: u32,
    is_hpc: bool,
    p: &mut Vec<Mm128>,
) -> Result<(), SketchError> {
    if !(1..256).contains(&w) {
        return Err(SketchError::Window(w));
    }
    if !(1..=28).contains(&k) {
        return Err(SketchError::Kmer(k));
    }
    // HPC run lengths are also stored as i32 in the circular queue.
    if seq.len() > i32::MAX as usize {
        return Err(SketchError::Length);
    }
    if !seq.is_empty() {
        sketch(seq, w, k, rid, is_hpc, p);
    }
    Ok(())
}

fn sketch(seq: &[u8], w: usize, k: usize, rid: u32, is_hpc: bool, p: &mut Vec<Mm128>) {
    let shift1 = 2 * (k - 1);
    let mask: u64 = (1u64 << (2 * k)) - 1;
    let mut kmer = [0u64; 2];
    let mut l: usize = 0;
    let mut buf_pos: usize = 0;
    let mut min_pos: usize = 0;
    let mut kmer_span: usize = 0;
    let mut buf = [Mm128 {
        x: u64::MAX,
        y: u64::MAX,
    }; 256];
    // buf_pos and j are always < w < 256, so all buf accesses are in bounds
    let mut min = Mm128 {
        x: u64::MAX,
        y: u64::MAX,
    };
    let mut tq = TinyQueue::new();

    if !is_hpc {
        mm_sketch_plain(seq, w, k, rid, p);
        return;
    }

    p.reserve(seq.len() / w);

    let len = seq.len();
    let mut i: usize = 0;
    while i < len {
        // SAFETY: i < len = seq.len(), and SEQ_NT4_TABLE has 256 entries (covers all u8)
        let c = unsafe { *SEQ_NT4_TABLE.get_unchecked(*seq.get_unchecked(i) as usize) };
        let mut info = Mm128 {
            x: u64::MAX,
            y: u64::MAX,
        };

        if c < 4 {
            if is_hpc {
                let mut skip_len: usize = 1;
                if i + 1 < len
                    && unsafe { *SEQ_NT4_TABLE.get_unchecked(*seq.get_unchecked(i + 1) as usize) }
                        == c
                {
                    skip_len = 2;
                    while i + skip_len < len {
                        if unsafe {
                            *SEQ_NT4_TABLE.get_unchecked(*seq.get_unchecked(i + skip_len) as usize)
                        } != c
                        {
                            break;
                        }
                        skip_len += 1;
                    }
                    i += skip_len - 1;
                }
                tq.push(skip_len as i32);
                kmer_span += skip_len;
                if tq.count > k {
                    kmer_span -= tq.shift() as usize;
                }
            } else {
                kmer_span = if l + 1 < k { l + 1 } else { k };
            }
            kmer[0] = (kmer[0] << 2 | c as u64) & mask;
            kmer[1] = (kmer[1] >> 2) | ((3u64 ^ c as u64) << shift1);
            if kmer[0] == kmer[1] {
                i += 1;
                continue; // skip symmetric k-mers
            }
            let z = if kmer[0] < kmer[1] { 0usize } else { 1usize };
            l += 1;
            if l >= k && kmer_span < 256 {
                info.x = hash64(kmer[z], mask) << 8 | kmer_span as u64;
                info.y = (rid as u64) << 32 | (i as u64) << 1 | z as u64;
            }
        } else {
            l = 0;
            tq.reset();
            kmer_span = 0;
        }

        // SAFETY: buf_pos < w < 256 = buf.len()
        unsafe {
            *buf.get_unchecked_mut(buf_pos) = info;
        }

        if l == w + k - 1 && min.x != u64::MAX {
            // special case for the first window
            for j in (buf_pos + 1)..w {
                let bj = unsafe { *buf.get_unchecked(j) };
                if min.x == bj.x && bj.y != min.y {
                    p.push(bj);
                }
            }
            for j in 0..buf_pos {
                let bj = unsafe { *buf.get_unchecked(j) };
                if min.x == bj.x && bj.y != min.y {
                    p.push(bj);
                }
            }
        }

        if info.x <= min.x {
            if l >= w + k && min.x != u64::MAX {
                p.push(min);
            }
            min = info;
            min_pos = buf_pos;
        } else if buf_pos == min_pos {
            if l >= w + k - 1 && min.x != u64::MAX {
                p.push(min);
            }
            // find new minimum in buffer
            min.x = u64::MAX;
            for j in (buf_pos + 1)..w {
                let bj = unsafe { *buf.get_unchecked(j) };
                if min.x >= bj.x {
                    min = bj;
                    min_pos = j;
                }
            }
            for j in 0..=buf_pos {
                let bj = unsafe { *buf.get_unchecked(j) };
                if min.x >= bj.x {
                    min = bj;
                    min_pos = j;
                }
            }
            if l >= w + k - 1 && min.x != u64::MAX {
                for j in (buf_pos + 1)..w {
                    let bj = unsafe { *buf.get_unchecked(j) };
                    if min.x == bj.x && min.y != bj.y {
                        p.push(bj);
                    }
                }
                for j in 0..=buf_pos {
                    let bj = unsafe { *buf.get_unchecked(j) };
                    if min.x == bj.x && min.y != bj.y {
                        p.push(bj);
                    }
                }
            }
        }

        buf_pos += 1;
        if buf_pos == w {
            buf_pos = 0;
        }
        i += 1;
    }
    if min.x != u64::MAX {
        p.push(min);
    }
}

#[allow(clippy::needless_range_loop)]
fn mm_sketch_plain(seq: &[u8], w: usize, k: usize, rid: u32, p: &mut Vec<Mm128>) {
    let shift1 = 2 * (k - 1);
    let mask: u64 = (1u64 << (2 * k)) - 1;
    let mut kmer = [0u64; 2];
    let mut l: usize = 0;
    let mut buf_pos: usize = 0;
    let mut min_pos: usize = 0;
    let mut buf = [Mm128 {
        x: u64::MAX,
        y: u64::MAX,
    }; 256];
    let mut min = Mm128 {
        x: u64::MAX,
        y: u64::MAX,
    };

    p.reserve(seq.len() / w);

    let len = seq.len();
    let mut i: usize = 0;
    while i < len {
        let c = unsafe { *SEQ_NT4_TABLE.get_unchecked(*seq.get_unchecked(i) as usize) };
        let mut info = Mm128 {
            x: u64::MAX,
            y: u64::MAX,
        };

        if c < 4 {
            kmer[0] = (kmer[0] << 2 | c as u64) & mask;
            kmer[1] = (kmer[1] >> 2) | ((3u64 ^ c as u64) << shift1);
            if kmer[0] == kmer[1] {
                i += 1;
                continue;
            }
            let z = if kmer[0] < kmer[1] { 0usize } else { 1usize };
            l += 1;
            if l >= k {
                info.x = hash64(kmer[z], mask) << 8 | (if l + 1 < k { l + 1 } else { k }) as u64;
                info.y = (rid as u64) << 32 | (i as u64) << 1 | z as u64;
            }
        } else {
            l = 0;
        }

        unsafe {
            *buf.get_unchecked_mut(buf_pos) = info;
        }

        if l == w + k - 1 && min.x != u64::MAX {
            for j in (buf_pos + 1)..w {
                let bj = unsafe { *buf.get_unchecked(j) };
                if min.x == bj.x && bj.y != min.y {
                    p.push(bj);
                }
            }
            for j in 0..buf_pos {
                let bj = unsafe { *buf.get_unchecked(j) };
                if min.x == bj.x && bj.y != min.y {
                    p.push(bj);
                }
            }
        }

        if info.x <= min.x {
            if l >= w + k && min.x != u64::MAX {
                p.push(min);
            }
            min = info;
            min_pos = buf_pos;
        } else if buf_pos == min_pos {
            if l >= w + k - 1 && min.x != u64::MAX {
                p.push(min);
            }
            min.x = u64::MAX;
            for j in (buf_pos + 1)..w {
                let bj = unsafe { *buf.get_unchecked(j) };
                if min.x >= bj.x {
                    min = bj;
                    min_pos = j;
                }
            }
            for j in 0..=buf_pos {
                let bj = unsafe { *buf.get_unchecked(j) };
                if min.x >= bj.x {
                    min = bj;
                    min_pos = j;
                }
            }
            if l >= w + k - 1 && min.x != u64::MAX {
                for j in (buf_pos + 1)..w {
                    let bj = unsafe { *buf.get_unchecked(j) };
                    if min.x == bj.x && min.y != bj.y {
                        p.push(bj);
                    }
                }
                for j in 0..=buf_pos {
                    let bj = unsafe { *buf.get_unchecked(j) };
                    if min.x == bj.x && min.y != bj.y {
                        p.push(bj);
                    }
                }
            }
        }

        buf_pos += 1;
        if buf_pos == w {
            buf_pos = 0;
        }
        i += 1;
    }
    if min.x != u64::MAX {
        p.push(min);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_sketch_validates_parameters_before_appending() {
        let mut output = vec![Mm128 { x: 4, y: 7 }];
        assert_eq!(
            try_mm_sketch(b"ACGT", 0, 3, 0, false, &mut output),
            Err(SketchError::Window(0))
        );
        assert_eq!(
            try_mm_sketch(b"ACGT", 1, 29, 0, true, &mut output),
            Err(SketchError::Kmer(29))
        );
        assert_eq!(try_mm_sketch(b"", 1, 3, 0, false, &mut output), Ok(()));
        assert_eq!(output.len(), 1);
        assert_eq!((output[0].x, output[0].y), (4, 7));
    }

    #[test]
    fn test_hash64() {
        let mask = (1u64 << 30) - 1; // k=15
        let h = hash64(0x12345, mask);
        assert_ne!(h, 0x12345);
        // hash should be invertible-ish (different inputs → different outputs)
        let h2 = hash64(0x12346, mask);
        assert_ne!(h, h2);
    }

    #[test]
    fn test_sketch_simple() {
        let seq = b"ACGTACGTACGTACGTACGTACGTACGTACGT"; // 32 bases
        let mut minimizers = Vec::new();
        mm_sketch(seq, 10, 15, 0, false, &mut minimizers);
        assert!(!minimizers.is_empty());

        // verify encoding
        for m in &minimizers {
            let span = m.x & 0xff;
            assert!(span > 0 && span <= 15);
            let strand = m.y & 1;
            assert!(strand <= 1);
            let pos = ((m.y >> 1) & 0x7fffffff) as usize;
            assert!(pos < seq.len());
            let rid = (m.y >> 32) as u32;
            assert_eq!(rid, 0);
        }
    }

    #[test]
    fn test_sketch_hpc() {
        let seq = b"AAACCCGGGTTTTACGTACGTACGTACGTACGT";
        let mut minimizers = Vec::new();
        mm_sketch(seq, 10, 15, 0, true, &mut minimizers);
        assert!(!minimizers.is_empty());
    }

    #[test]
    fn test_sketch_with_n() {
        let seq = b"ACGTACGTACNACGTACGTACGTACGTACGTACGT";
        let mut minimizers = Vec::new();
        mm_sketch(seq, 5, 10, 0, false, &mut minimizers);
        // N should break the k-mer chain but we should still get minimizers
        assert!(!minimizers.is_empty());
    }

    #[test]
    fn test_sketch_rid() {
        let seq = b"ACGTACGTACGTACGTACGTACGTACGTACGT";
        let mut minimizers = Vec::new();
        mm_sketch(seq, 10, 15, 42, false, &mut minimizers);
        for m in &minimizers {
            assert_eq!((m.y >> 32) as u32, 42);
        }
    }

    #[test]
    fn test_sketch_append() {
        let seq = b"ACGTACGTACGTACGTACGTACGTACGTACGT";
        let mut minimizers = Vec::new();
        mm_sketch(seq, 10, 15, 0, false, &mut minimizers);
        let n1 = minimizers.len();
        mm_sketch(seq, 10, 15, 1, false, &mut minimizers);
        assert!(minimizers.len() > n1); // appended
    }
}
