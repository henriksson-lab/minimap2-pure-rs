use crate::seq::SEQ_NT4_TABLE;
use std::collections::VecDeque;

const SD_WLEN: usize = 3;
const SD_WTOT: usize = 1 << (SD_WLEN << 1); // 64
const SD_WMSK: u32 = (SD_WTOT as u32) - 1;

#[derive(Clone)]
struct PerfIntv {
    start: i64,
    finish: i64,
    r: i64,
    l: i32,
}

/// SDUST low-complexity masking.
///
/// Returns a list of masked intervals as `(start, end)` pairs (0-based, end exclusive).
/// Returns an empty list if the sequence length exceeds the u32 coordinate range.
///
/// # Parameters
/// * `seq` - input sequence (ASCII); non-ACGT flushes pending intervals and resets the current word
/// * `threshold` - score threshold (default 20 in minimap2)
/// * `window` - window size in bases (default 64 in minimap2). Windows
///   shorter than three bases cannot contain a scored 3-mer.
pub fn sdust(seq: &[u8], threshold: i32, window: i32) -> Vec<(u32, u32)> {
    if window < SD_WLEN as i32 || u32::try_from(seq.len()).is_err() {
        return Vec::new();
    }
    let mut buf = SdustBuf::new();
    sdust_core(seq, threshold, window, &mut buf);
    buf.res
}

/// Reusable buffer for repeated SDUST calls.
struct SdustBuf {
    w: VecDeque<i32>,
    p: Vec<PerfIntv>,
    res: Vec<(u32, u32)>,
}

impl SdustBuf {
    fn new() -> Self {
        Self {
            w: VecDeque::with_capacity(256),
            p: Vec::new(),
            res: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.w.clear();
        self.p.clear();
        self.res.clear();
    }
}

#[inline]
fn shift_window(
    t: i32,
    w: &mut VecDeque<i32>,
    threshold: i32,
    window: i32,
    big_l: &mut i32,
    rw: &mut i64,
    rv: &mut i64,
    cw: &mut [i32; SD_WTOT],
    cv: &mut [i32; SD_WTOT],
) {
    if w.len() as i32 > window - SD_WLEN as i32 {
        let s = w.pop_front().unwrap();
        cw[s as usize] -= 1;
        *rw -= i64::from(cw[s as usize]);
        if *big_l > w.len() as i32 {
            *big_l -= 1;
            cv[s as usize] -= 1;
            *rv -= i64::from(cv[s as usize]);
        }
    }
    w.push_back(t);
    *big_l += 1;
    *rw += i64::from(cw[t as usize]);
    cw[t as usize] += 1;
    *rv += i64::from(cv[t as usize]);
    cv[t as usize] += 1;
    if i64::from(cv[t as usize]) * 10 > i64::from(threshold) * 2 {
        loop {
            let idx = w.len() as i32 - *big_l;
            let s = w[idx as usize];
            cv[s as usize] -= 1;
            *rv -= i64::from(cv[s as usize]);
            *big_l -= 1;
            if s == t {
                break;
            }
        }
    }
}

fn save_masked_regions(res: &mut Vec<(u32, u32)>, p: &mut Vec<PerfIntv>, start: i64) {
    let Some(last) = p.last().filter(|last| last.start < start) else {
        return;
    };
    let finish = last.finish.min(i64::from(u32::MAX)) as u32;
    if let Some(previous) = res
        .last_mut()
        .filter(|previous| last.start <= i64::from(previous.1))
    {
        previous.1 = previous.1.max(finish);
    } else {
        res.push((last.start.min(i64::from(u32::MAX)) as u32, finish));
    }
    // remove perfect intervals that have fallen out of the window
    let mut i = p.len() as i32 - 1;
    while i >= 0 && p[i as usize].start < start {
        i -= 1;
    }
    p.truncate((i + 1) as usize);
}

fn find_perfect(
    p: &mut Vec<PerfIntv>,
    w: &VecDeque<i32>,
    threshold: i32,
    start: i64,
    big_l: i32,
    rv: i64,
    cv: &[i32; SD_WTOT],
) {
    let mut c = *cv;
    let mut r = rv;
    let mut max_r: i64 = 0;
    let mut max_l: i32 = 0;
    let wlen = w.len() as i32;

    let mut i = wlen - big_l - 1;
    while i >= 0 {
        let t = w[i as usize];
        r += i64::from(c[t as usize]);
        c[t as usize] += 1;
        let new_r = r;
        let new_l = wlen - i - 1;
        if i128::from(new_r) * 10 > i128::from(threshold) * i128::from(new_l) {
            let mut j = 0i32;
            let interval_start = i64::from(i) + start;
            while j < p.len() as i32 && p[j as usize].start >= interval_start {
                let pp = &p[j as usize];
                if max_r == 0
                    || i128::from(pp.r) * i128::from(max_l) > i128::from(max_r) * i128::from(pp.l)
                {
                    max_r = pp.r;
                    max_l = pp.l;
                }
                j += 1;
            }
            if max_r == 0
                || i128::from(new_r) * i128::from(max_l) >= i128::from(max_r) * i128::from(new_l)
            {
                max_r = new_r;
                max_l = new_l;
                let intv = PerfIntv {
                    start: interval_start,
                    finish: i64::from(wlen) + SD_WLEN as i64 - 1 + start,
                    r: new_r,
                    l: new_l,
                };
                p.insert(j as usize, intv);
            }
        }
        i -= 1;
    }
}

fn sdust_core(seq: &[u8], threshold: i32, window: i32, buf: &mut SdustBuf) {
    buf.reset();
    let mut rv: i64 = 0;
    let mut rw: i64 = 0;
    let mut big_l: i32 = 0;
    let mut cv = [0i32; SD_WTOT];
    let mut cw = [0i32; SD_WTOT];
    let mut l: i64 = 0;
    let mut t: u32 = 0;
    let l_seq = seq.len() as i64;
    let window_length = i64::from(window);

    for i in 0..=l_seq {
        let b = if i < l_seq {
            SEQ_NT4_TABLE[seq[i as usize] as usize]
        } else {
            4
        };
        if b < 4 {
            l += 1;
            t = (t << 2 | b as u32) & SD_WMSK;
            if l >= SD_WLEN as i64 {
                let start = (l - window_length).max(0) + (i + 1 - l);
                save_masked_regions(&mut buf.res, &mut buf.p, start);
                shift_window(
                    t as i32, &mut buf.w, threshold, window, &mut big_l, &mut rw, &mut rv, &mut cw,
                    &mut cv,
                );
                if i128::from(rw) * 10 > i128::from(big_l) * i128::from(threshold) {
                    find_perfect(&mut buf.p, &buf.w, threshold, start, big_l, rv, &cv);
                }
            }
        } else {
            let start = (l - window_length + 1).max(0) + (i + 1 - l);
            let mut s = start;
            while !buf.p.is_empty() {
                save_masked_regions(&mut buf.res, &mut buf.p, s);
                s += 1;
            }
            l = 0;
            t = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sdust_no_mask() {
        // random-ish sequence should not be masked
        let seq = b"ACGTACGTTGCAATCGATCGATCGATCGATCGATCGATCG";
        let result = sdust(seq, 20, 64);
        // might or might not have masked regions depending on content
        // just ensure it doesn't panic
        let _ = result;
    }

    #[test]
    fn test_sdust_low_complexity() {
        // highly repetitive sequence should be masked
        let seq = b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
        let result = sdust(seq, 20, 64);
        // poly-A is low complexity — should produce masked regions
        // (sdust works on 3-mers so AAA repeated should trigger)
        assert!(!result.is_empty(), "poly-A should be masked");
    }

    #[test]
    fn test_sdust_with_n() {
        let seq = b"ACGTACGTNNNNACGTACGT";
        let result = sdust(seq, 20, 64);
        let _ = result; // just ensure no panic
    }

    #[test]
    fn test_sdust_ambiguous_base_keeps_window_state() {
        let seq = b"AAAAAACCCCCCGGGGGGNNAAAAAACCCCCCGGGGGG";
        let result = sdust(seq, 20, 64);
        assert_eq!(result, vec![(20, 54)]);
    }

    #[test]
    fn test_sdust_empty() {
        let seq = b"ACGT";
        let result = sdust(seq, 20, 64);
        assert!(result.is_empty()); // too short to mask
    }

    #[test]
    fn extreme_threshold_and_short_window() {
        let seq = b"ACGT".repeat(40);
        assert!(sdust(&seq, i32::MAX, 64).is_empty());
        assert!(sdust(&seq, 20, 2).is_empty());
        assert!(sdust(&vec![b'A'; 70_000], i32::MAX, 70_000).is_empty());
    }

    #[test]
    fn test_sdust_dinucleotide_repeat() {
        // AT repeat is low complexity
        let seq = b"ATATATATATATATATATATATATATATATATATATATATATATATATATAT";
        let result = sdust(seq, 20, 64);
        assert!(!result.is_empty(), "dinucleotide repeat should be masked");
    }
}
