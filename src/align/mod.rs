pub mod ksw2;
pub mod ksw2_simd;
pub mod score;

use std::cell::RefCell;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use crate::flags::{CigarOp, KswFlags};
use crate::index::MmIdx;
use crate::options::MapOpt;
use crate::seq::SEQ_NT4_TABLE;
use crate::types::{AlignExtra, AlignReg, Cigar, Mm128};
pub use ksw2::KswResult;

// Thread-local scratch buffers for alignment to avoid per-call allocations.
thread_local! {
    static ALIGN_TSEQ_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static ALIGN_REV_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static ALIGN_QSEQ_FWD: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static ALIGN_QSEQ_REV: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

static ALIGN_PROFILE_ENABLED: OnceLock<bool> = OnceLock::new();
static ALIGN_PROFILE_DO_ALIGN_NS: AtomicU64 = AtomicU64::new(0);
static ALIGN_PROFILE_DP_NS: AtomicU64 = AtomicU64::new(0);
static ALIGN_PROFILE_LEFT_PREP_NS: AtomicU64 = AtomicU64::new(0);
static ALIGN_PROFILE_GAP_PREP_NS: AtomicU64 = AtomicU64::new(0);
static ALIGN_PROFILE_RIGHT_PREP_NS: AtomicU64 = AtomicU64::new(0);
static ALIGN_PROFILE_ZDROP_RETRY_NS: AtomicU64 = AtomicU64::new(0);
static ALIGN_PROFILE_DO_ALIGN_CALLS: AtomicU64 = AtomicU64::new(0);
static ALIGN_PROFILE_ZDROP_RETRIES: AtomicU64 = AtomicU64::new(0);

#[inline]
fn align_profile_enabled() -> bool {
    *ALIGN_PROFILE_ENABLED.get_or_init(|| {
        std::env::var_os("MM2RS_ALIGN_PROFILE")
            .map(|v| v != "0")
            .unwrap_or(false)
    })
}

#[inline]
fn add_profile_time(counter: &AtomicU64, start: Instant) {
    counter.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Emit the accumulated alignment profiling counters to stderr if profiling is enabled.
///
/// Controlled by the `MM2RS_ALIGN_PROFILE` environment variable.
pub fn report_align_profile() {
    if !align_profile_enabled() {
        return;
    }
    let do_align_ns = ALIGN_PROFILE_DO_ALIGN_NS.load(Ordering::Relaxed);
    let dp_ns = ALIGN_PROFILE_DP_NS.load(Ordering::Relaxed);
    let left_prep_ns = ALIGN_PROFILE_LEFT_PREP_NS.load(Ordering::Relaxed);
    let gap_prep_ns = ALIGN_PROFILE_GAP_PREP_NS.load(Ordering::Relaxed);
    let right_prep_ns = ALIGN_PROFILE_RIGHT_PREP_NS.load(Ordering::Relaxed);
    let zdrop_retry_ns = ALIGN_PROFILE_ZDROP_RETRY_NS.load(Ordering::Relaxed);
    let do_align_calls = ALIGN_PROFILE_DO_ALIGN_CALLS.load(Ordering::Relaxed);
    let zdrop_retries = ALIGN_PROFILE_ZDROP_RETRIES.load(Ordering::Relaxed);
    diagnostic!(
        "[M::align_profile] do_align_calls={} do_align_total={:.3}s dp_total={:.3}s left_prep={:.3}s gap_prep={:.3}s right_prep={:.3}s zdrop_retry={:.3}s zdrop_retries={}",
        do_align_calls,
        do_align_ns as f64 / 1e9,
        dp_ns as f64 / 1e9,
        left_prep_ns as f64 / 1e9,
        gap_prep_ns as f64 / 1e9,
        right_prep_ns as f64 / 1e9,
        zdrop_retry_ns as f64 / 1e9,
        zdrop_retries,
    );
}

/// High-level alignment interface dispatching to scalar or SIMD implementations.
///
/// Single-gap affine alignment (extz2).
///
/// # Parameters
/// * `query` - 4-bit-encoded query bases (ACGTN -> 0..4)
/// * `target` - 4-bit-encoded target bases (ACGTN -> 0..4)
/// * `m` - scoring-matrix dimension (5 for ACGTN)
/// * `mat` - row-major `m*m` scoring matrix indexed by 4-bit codes
/// * `q` - gap-open penalty (positive; subtracted)
/// * `e` - gap-extension penalty (positive; subtracted)
/// * `w` - DP bandwidth; <0 disables banding
/// * `zdrop` - z-drop threshold; <0 disables
/// * `end_bonus` - extra score awarded for reaching either end
/// * `flag` - KSW flags (e.g. EXTZ_ONLY, RIGHT, GENERIC_SC)
pub fn align_pair(
    query: &[u8],
    target: &[u8],
    m: i8,
    mat: &[i8],
    q: i8,
    e: i8,
    w: i32,
    zdrop: i32,
    end_bonus: i32,
    flag: KswFlags,
) -> KswResult {
    // SSE2 SIMD for single-gap affine (score-only and CIGAR)
    ksw2_simd::ksw_extz2_dispatch(query, target, m, mat, q, e, w, zdrop, end_bonus, flag)
}

/// High-level dual-gap affine alignment (extd2).
///
/// Used when `(q, e) != (q2, e2)`. The minimum-cost gap path is taken at each
/// position between the two affine penalties.
///
/// # Parameters
/// * `query` - 4-bit-encoded query bases (ACGTN -> 0..4)
/// * `target` - 4-bit-encoded target bases (ACGTN -> 0..4)
/// * `m` - scoring-matrix dimension (5 for ACGTN)
/// * `mat` - row-major `m*m` scoring matrix indexed by 4-bit codes
/// * `q` - short-gap open penalty
/// * `e` - short-gap extension penalty
/// * `q2` - long-gap open penalty
/// * `e2` - long-gap extension penalty
/// * `w` - DP bandwidth; <0 disables banding
/// * `zdrop` - z-drop threshold; <0 disables
/// * `end_bonus` - extra score awarded for reaching either end
/// * `flag` - KSW flags (e.g. EXTZ_ONLY, RIGHT, GENERIC_SC)
pub fn align_pair_dual(
    query: &[u8],
    target: &[u8],
    m: i8,
    mat: &[i8],
    q: i8,
    e: i8,
    q2: i8,
    e2: i8,
    w: i32,
    zdrop: i32,
    end_bonus: i32,
    flag: KswFlags,
) -> KswResult {
    ksw2_simd::ksw_extd2_dispatch(
        query, target, m, mat, q, e, q2, e2, w, zdrop, end_bonus, flag,
    )
}

/// Decode a BAM-style CIGAR u32 into (op, len).
///
/// # Parameters
/// * `c` - packed CIGAR element: `len<<4 | op` (BAM encoding)
#[inline]
pub fn cigar_decode(c: u32) -> (u32, u32) {
    (c & 0xf, c >> 4)
}

#[inline]
pub(crate) fn decimal_digits_u32(mut n: u32) -> usize {
    let mut digits = 1;
    while n >= 10 {
        n /= 10;
        digits += 1;
    }
    digits
}

pub(crate) fn cigar_text_capacity(cigar: &[u32]) -> usize {
    cigar.iter().map(|&c| decimal_digits_u32(c >> 4) + 1).sum()
}

/// Format a CIGAR array as a human-readable string like "12M3I5M".
///
/// # Parameters
/// * `cigar` - slice of BAM-encoded CIGAR elements (`len<<4 | op`)
pub fn cigar_to_string(cigar: &[u32]) -> String {
    const OPS: &[u8] = b"MIDNSHP=XB";
    let mut s = String::with_capacity(cigar_text_capacity(cigar));
    for &c in cigar {
        let (op, len) = cigar_decode(c);
        write!(s, "{}", len).unwrap();
        if (op as usize) < OPS.len() {
            s.push(OPS[op as usize] as char);
        }
    }
    s
}

/// Matches minimap2's mm_fix_cigar(): left-align internal indels, normalize
/// adjacent indel runs, and remove a leading insertion/deletion.
/// Returns (query-start shift, target-start shift).
fn fix_cigar(cigar: &mut Vec<u32>, qseq: &[u8], tseq: &[u8]) -> (i32, i32) {
    let mut q_shift = 0i32;
    let mut t_shift = 0i32;
    if cigar.len() <= 1 {
        return (0, 0);
    }

    let mut toff = 0usize;
    let mut qoff = 0usize;
    let mut to_shrink = false;
    for k in 0..cigar.len() {
        let op = cigar[k] & 0xf;
        let len = (cigar[k] >> 4) as usize;
        if len == 0 {
            to_shrink = true;
        }
        match op {
            0 => {
                toff += len;
                qoff += len;
            }
            1 | 2 => {
                if k > 0
                    && k + 1 < cigar.len()
                    && (cigar[k - 1] & 0xf) == 0
                    && (cigar[k + 1] & 0xf) == 0
                {
                    let prev_len = (cigar[k - 1] >> 4) as usize;
                    let mut l = 0usize;
                    if op == 1 {
                        while l < prev_len
                            && qoff > l
                            && qoff + len > l
                            && qoff + len - 1 - l < qseq.len()
                            && qseq[qoff - 1 - l] == qseq[qoff + len - 1 - l]
                        {
                            l += 1;
                        }
                    } else {
                        while l < prev_len
                            && toff > l
                            && toff + len > l
                            && toff + len - 1 - l < tseq.len()
                            && tseq[toff - 1 - l] == tseq[toff + len - 1 - l]
                        {
                            l += 1;
                        }
                    }
                    if l > 0 {
                        cigar[k - 1] -= (l as u32) << 4;
                        cigar[k + 1] += (l as u32) << 4;
                        qoff -= l;
                        toff -= l;
                    }
                    if l == prev_len {
                        to_shrink = true;
                    }
                }
                if op == 1 {
                    qoff += len;
                } else {
                    toff += len;
                }
            }
            3 => {
                toff += len;
            }
            _ => {}
        }
    }

    let mut k = 0usize;
    while k + 2 < cigar.len() {
        let op0 = cigar[k] & 0xf;
        let op1 = cigar[k + 1] & 0xf;
        if (op0 == 1 || op0 == 2) && op0 + op1 == 3 {
            let mut l = k;
            let mut ins = 0u32;
            let mut del = 0u32;
            while l < cigar.len() {
                let op = cigar[l] & 0xf;
                if op == 1 || op == 2 || cigar[l] >> 4 == 0 {
                    if op == 1 {
                        ins += cigar[l] >> 4;
                    } else if op == 2 {
                        del += cigar[l] >> 4;
                    }
                    l += 1;
                } else {
                    break;
                }
            }
            if ins > 0 && del > 0 && l - k > 2 {
                cigar[k] = (ins << 4) | 1;
                cigar[k + 1] = (del << 4) | 2;
                for c in cigar.iter_mut().take(l).skip(k + 2) {
                    *c &= 0xf;
                }
                to_shrink = true;
            }
            k = l;
        } else {
            k += 1;
        }
    }

    if to_shrink {
        cigar.retain(|&c| c >> 4 != 0);
        let mut l = 0usize;
        for k in 0..cigar.len() {
            if k + 1 == cigar.len() || (cigar[k] & 0xf) != (cigar[k + 1] & 0xf) {
                cigar[l] = cigar[k];
                l += 1;
            } else {
                cigar[k + 1] += (cigar[k] >> 4) << 4;
            }
        }
        cigar.truncate(l);
    }

    if let Some(&first) = cigar.first() {
        let op = first & 0xf;
        let len = (first >> 4) as i32;
        if op == 1 {
            q_shift = len;
            cigar.remove(0);
        } else if op == 2 {
            t_shift = len;
            cigar.remove(0);
        }
    }

    (q_shift, t_shift)
}

/// Append CIGAR operations to a vector, merging adjacent same-op entries.
fn append_cigar(cigar: &mut Vec<u32>, new_ops: &[u32]) {
    for &c in new_ops {
        if c >> 4 == 0 {
            continue;
        }
        if let Some(last) = cigar.last_mut() {
            if (*last & 0xf) == (c & 0xf) {
                *last += c >> 4 << 4;
                continue;
            }
        }
        cigar.push(c);
    }
}

#[inline]
fn qseq_for_alignment<'a>(
    opt: &MapOpt,
    rev: bool,
    qseq_fwd: &'a [u8],
    qseq_rev: &'a [u8],
) -> &'a [u8] {
    if opt.flag.contains(crate::flags::MapFlags::QSTRAND) {
        qseq_fwd
    } else if rev {
        qseq_rev
    } else {
        qseq_fwd
    }
}

#[inline]
fn fill_tseq_for_alignment(
    opt: &MapOpt,
    mi: &MmIdx,
    rev: bool,
    rid: u32,
    st: u32,
    en: u32,
    buf: &mut [u8],
) -> i32 {
    if opt.flag.contains(crate::flags::MapFlags::QSTRAND) {
        mi.getseq2(rev, rid, st, en, buf)
    } else {
        mi.getseq(rid, st, en, buf)
    }
}

#[inline]
fn final_query_interval(opt: &MapOpt, rev: bool, qlen: i32, qs1: i32, q_cig: i32) -> (i32, i32) {
    if !rev || opt.flag.contains(crate::flags::MapFlags::QSTRAND) {
        (qs1.max(0), (qs1 + q_cig).min(qlen))
    } else {
        ((qlen - (qs1 + q_cig)).max(0), (qlen - qs1).min(qlen))
    }
}

#[inline]
fn splice_ksw_flags(
    mut flag: KswFlags,
    rev: bool,
    splice_strand: crate::flags::MapFlags,
    opt: &MapOpt,
) -> KswFlags {
    if splice_strand.contains(crate::flags::MapFlags::SPLICE_FOR) {
        flag |= if rev {
            KswFlags::SPLICE_REV
        } else {
            KswFlags::SPLICE_FOR
        };
    }
    if splice_strand.contains(crate::flags::MapFlags::SPLICE_REV) {
        flag |= if rev {
            KswFlags::SPLICE_FOR
        } else {
            KswFlags::SPLICE_REV
        };
    }
    if opt.flag.contains(crate::flags::MapFlags::SPLICE_FLANK) {
        flag |= KswFlags::SPLICE_FLANK;
    }
    if !opt.flag.contains(crate::flags::MapFlags::SPLICE_OLD) {
        flag |= KswFlags::SPLICE_CMPLX;
    }
    flag
}

#[inline]
fn apply_fix_cigar_shifts(
    opt: &MapOpt,
    rev: bool,
    q_shift: i32,
    t_shift: i32,
    qs1: &mut i32,
    qe1: &mut i32,
    rs1: &mut i32,
) {
    *rs1 += t_shift;
    if q_shift == 0 {
        return;
    }
    if rev && opt.flag.contains(crate::flags::MapFlags::QSTRAND) {
        *qe1 -= q_shift;
    } else {
        *qs1 += q_shift;
    }
}

#[cfg(feature = "tracehash")]
fn trace_align1_stage(
    stage: i64,
    qlen: i64,
    tlen: i64,
    flag_bits: i64,
    score: i64,
    max: i64,
    zdropped: bool,
    reach_end: bool,
    cigar: &[u32],
) {
    let mut th = tracehash::th_call!("align1_stage");
    th.input_i64(stage);
    th.input_i64(qlen);
    th.input_i64(tlen);
    th.input_i64(flag_bits);
    th.output_i64(score);
    th.output_i64(max);
    th.output_i64(if zdropped { 1 } else { 0 });
    th.output_i64(if reach_end { 1 } else { 0 });
    th.output_i64(cigar.len() as i64);
    for &c in cigar {
        th.output_u64(c as u64);
    }
    th.finish();
}

/// Helper: perform a single KSW2 alignment and return the result.
fn do_align(
    opt: &MapOpt,
    qsub: &[u8],
    tsub: &[u8],
    junc: Option<&[u8]>,
    mat: &[i8],
    bw: i32,
    zdrop: i32,
    end_bonus: i32,
    mut flag: KswFlags,
    rev: bool,
    splice_strand: crate::flags::MapFlags,
) -> KswResult {
    let profile = align_profile_enabled();
    let do_align_start = if profile { Some(Instant::now()) } else { None };
    if profile {
        ALIGN_PROFILE_DO_ALIGN_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    if qsub.is_empty() || tsub.is_empty() {
        return KswResult::new();
    }
    if opt.max_sw_mat > 0 && (qsub.len() as i64).saturating_mul(tsub.len() as i64) > opt.max_sw_mat
    {
        let mut ez = KswResult::new();
        ez.zdropped = true;
        return ez;
    }
    if opt.transition != 0 && opt.b != opt.transition {
        flag |= KswFlags::GENERIC_SC;
    }
    if opt.flag.contains(crate::flags::MapFlags::SPLICE) {
        let splice_flag = splice_ksw_flags(flag, rev, splice_strand, opt);
        let dp_start = if profile { Some(Instant::now()) } else { None };
        let splice_ez = ksw2_simd::ksw_exts2_dispatch(
            qsub,
            tsub,
            5,
            mat,
            opt.q as i8,
            opt.e as i8,
            opt.q2 as i8,
            opt.noncan as i8,
            bw,
            zdrop,
            end_bonus,
            opt.junc_bonus as i8,
            opt.junc_pen as i8,
            junc,
            splice_flag,
        );
        if let Some(start) = dp_start {
            add_profile_time(&ALIGN_PROFILE_DP_NS, start);
        }
        if let Some(start) = do_align_start {
            add_profile_time(&ALIGN_PROFILE_DO_ALIGN_NS, start);
        }
        return splice_ez;
    }
    let ez = if opt.q == opt.q2 && opt.e == opt.e2 {
        let dp_start = if profile { Some(Instant::now()) } else { None };
        let ez = align_pair(
            qsub,
            tsub,
            5,
            mat,
            opt.q as i8,
            opt.e as i8,
            bw,
            zdrop,
            end_bonus,
            flag,
        );
        if let Some(start) = dp_start {
            add_profile_time(&ALIGN_PROFILE_DP_NS, start);
        }
        ez
    } else {
        let dp_start = if profile { Some(Instant::now()) } else { None };
        let ez = align_pair_dual(
            qsub,
            tsub,
            5,
            mat,
            opt.q as i8,
            opt.e as i8,
            opt.q2 as i8,
            opt.e2 as i8,
            bw,
            zdrop,
            end_bonus,
            flag,
        );
        if let Some(start) = dp_start {
            add_profile_time(&ALIGN_PROFILE_DP_NS, start);
        }
        ez
    };
    if let Some(start) = do_align_start {
        add_profile_time(&ALIGN_PROFILE_DO_ALIGN_NS, start);
    }
    ez
}

fn splice_junc_window(
    mi: &MmIdx,
    opt: &MapOpt,
    rid: u32,
    st: i32,
    en: i32,
    rev: bool,
    splice_strand: crate::flags::MapFlags,
    rev_cigar: bool,
) -> Option<Vec<u8>> {
    if !opt.flag.contains(crate::flags::MapFlags::SPLICE) || st >= en {
        return None;
    }
    let mut splice_rev = false;
    if splice_strand.contains(crate::flags::MapFlags::SPLICE_FOR) && rev {
        splice_rev = true;
    }
    if splice_strand.contains(crate::flags::MapFlags::SPLICE_REV) && !rev {
        splice_rev = true;
    }
    let mut junc = mi.junc_db.as_ref()?.get_junc_array(rid, st, en, splice_rev);
    if rev_cigar {
        junc.reverse();
    }
    Some(junc)
}

/// Test for z-drop in a CIGAR alignment.
/// Returns 0 if no z-drop, 1 if regular z-drop > zdrop, 2 if potential inversion.
/// Matches mm_test_zdrop() from align.c.
fn test_zdrop(opt: &MapOpt, qseq: &[u8], tseq: &[u8], cigar: &[u32], mat: &[i8]) -> i32 {
    let mut score = 0i32;
    let mut max_score = i32::MIN;
    let mut max_i: i32 = -1;
    let mut max_j: i32 = -1;
    let mut max_zdrop = 0i32;
    let mut i = 0usize;
    let mut j = 0usize;
    // pos[0] = (max_t_start, max_t_end), pos[1] = (max_q_start, max_q_end)
    let mut pos = [[-1i32; 2]; 2];

    for &c in cigar {
        let op = c & 0xf;
        let len = (c >> 4) as usize;
        if op == 0 {
            // M
            let safe_len = len
                .min(tseq.len().saturating_sub(i))
                .min(qseq.len().saturating_sub(j));
            for l in 0..safe_len {
                // SAFETY: l < safe_len ensures i+l < tseq.len() and j+l < qseq.len()
                // tseq/qseq values are < 5, so tseq[]*5+qseq[] < 25 <= mat.len()
                unsafe {
                    score += *mat.get_unchecked(
                        *tseq.get_unchecked(i + l) as usize * 5
                            + *qseq.get_unchecked(j + l) as usize,
                    ) as i32;
                }
                // update_max_zdrop
                let ci = (i + l) as i32;
                let cj = (j + l) as i32;
                if score < max_score {
                    let tl = ci - max_i;
                    let ql = cj - max_j;
                    let diff = (tl - ql).abs();
                    let z = max_score - score - diff * opt.e;
                    if z > max_zdrop {
                        max_zdrop = z;
                        pos[0][0] = max_i;
                        pos[0][1] = ci;
                        pos[1][0] = max_j;
                        pos[1][1] = cj;
                    }
                } else {
                    max_score = score;
                    max_i = ci;
                    max_j = cj;
                }
            }
            i += len;
            j += len;
        } else if op == 1 || op == 2 || op == 3 {
            // I, D, N
            score -= opt.q + opt.e * len as i32;
            if op == 1 {
                j += len;
            } else {
                i += len;
            }
            let ci = i as i32;
            let cj = j as i32;
            if score < max_score {
                let tl = ci - max_i;
                let ql = cj - max_j;
                let diff = (tl - ql).abs();
                let z = max_score - score - diff * opt.e;
                if z > max_zdrop {
                    max_zdrop = z;
                    pos[0][0] = max_i;
                    pos[0][1] = ci;
                    pos[1][0] = max_j;
                    pos[1][1] = cj;
                }
            } else {
                max_score = score;
                max_i = ci;
                max_j = cj;
            }
        }
    }

    // Test for potential inversion in the z-dropped region
    let q_len = pos[1][1] - pos[1][0];
    let t_len = pos[0][1] - pos[0][0];
    if !opt.flag.intersects(
        crate::flags::MapFlags::SPLICE
            | crate::flags::MapFlags::SR
            | crate::flags::MapFlags::FOR_ONLY
            | crate::flags::MapFlags::REV_ONLY,
    ) && max_zdrop > opt.zdrop_inv
        && q_len > 0
        && q_len < opt.max_gap
        && t_len > 0
        && t_len < opt.max_gap
    {
        // Check if reverse-complement of the q region aligns well to the t region
        let q_start = pos[1][0] as usize;
        let q_end = pos[1][1] as usize;
        let t_start = pos[0][0] as usize;
        if q_end <= qseq.len() && (t_start + t_len as usize) <= tseq.len() {
            let qseq_rc: Vec<u8> = qseq[q_start..q_end]
                .iter()
                .rev()
                .map(|&c| if c < 4 { 3 - c } else { 4 })
                .collect();
            // Use ksw_ll_i16 for proper local alignment score
            let (score, _qe, _te) = ksw2::ksw_ll_i16(
                &qseq_rc,
                &tseq[t_start..t_start + t_len as usize],
                5,
                mat,
                opt.q,
                opt.e,
            );
            if score >= opt.min_chain_score * opt.a && score >= opt.min_dp_max {
                return 2; // potential inversion
            }
        }
    }
    if max_zdrop > opt.zdrop {
        1
    } else {
        0
    }
}

fn get_hplen_back(mi: &MmIdx, rid: u32, x: u32) -> i32 {
    if rid as usize >= mi.seqs.len() {
        return 1;
    }
    let seq = &mi.seqs[rid as usize];
    let off0 = seq.offset as usize;
    let off = off0 + x as usize;
    if off >= mi.packed_seq.len() * 8 {
        return 1;
    }
    let c = crate::seq::packed::seq4_get(&mi.packed_seq, off);
    let mut i = off;
    while i > off0 {
        if crate::seq::packed::seq4_get(&mi.packed_seq, i - 1) != c {
            break;
        }
        i -= 1;
    }
    (off - i + 1) as i32
}

/// Adjust anchor position to center on k-mer midpoint.
/// Matches mm_adjust_minier() from align.c for the paths used here.
#[inline]
fn adjust_minier(
    mi: &MmIdx,
    qseq_fwd: &[u8],
    qseq_rev: &[u8],
    anchor: &Mm128,
    k_half: i32,
    is_hpc: bool,
) -> (i32, i32) {
    if is_hpc {
        let qseq = if (anchor.x >> 63) != 0 {
            qseq_rev
        } else {
            qseq_fwd
        };
        let q_end = anchor.y as u32 as usize;
        let mut q = q_end as i32;
        if q_end < qseq.len() {
            let c = qseq[q_end];
            let mut i = q_end;
            while i > 0 {
                if qseq[i - 1] != c {
                    break;
                }
                i -= 1;
            }
            q = i as i32;
        }
        let rid = ((anchor.x << 1) >> 33) as u32;
        let rpos = anchor.x as u32;
        let hplen = get_hplen_back(mi, rid, rpos);
        let r = (rpos as i32 + 1 - hplen).max(0);
        (r, q)
    } else {
        let r = ((anchor.x as i32) - k_half).max(0);
        let q = ((anchor.y as i32) - k_half).max(0);
        (r, q)
    }
}

/// Trim bad chain ends where anchors have large diagonal deviations.
/// Matches mm_fix_bad_ends() from align.c.
/// Returns (new_as, new_cnt) trimming the start and end of the chain.
fn fix_bad_ends(
    as1: usize,
    cnt1: usize,
    a: &[Mm128],
    bw: i32,
    min_match: i32,
    mlen: i32,
) -> (usize, usize) {
    if cnt1 < 3 {
        return (as1, cnt1);
    }
    let mut new_as = as1;
    let mut new_cnt;

    // Trim from the start
    let mut m = ((a[as1].y >> 32) & 0xff) as i32;
    let mut l = m;
    for i in 1..cnt1 - 1 {
        let q_span = ((a[as1 + i].y >> 32) & 0xff) as i32;
        if a[as1 + i].y & crate::flags::SEED_LONG_JOIN != 0 {
            break;
        }
        let lr = (a[as1 + i].x as i32) - (a[as1 + i - 1].x as i32);
        let lq = (a[as1 + i].y as i32) - (a[as1 + i - 1].y as i32);
        let min_d = lr.min(lq);
        let max_d = lr.max(lq);
        if max_d - min_d > l >> 1 {
            new_as = as1 + i;
        }
        l += min_d;
        m += min_d.min(q_span);
        if l >= bw << 1 || (m >= min_match && m >= bw) || m >= mlen >> 1 {
            break;
        }
    }
    new_cnt = as1 + cnt1 - new_as;

    // Trim from the end
    m = ((a[as1 + cnt1 - 1].y >> 32) & 0xff) as i32;
    l = m;
    let mut i = as1 + cnt1 - 2;
    while i > new_as {
        let q_span = ((a[i + 1].y >> 32) & 0xff) as i32;
        if a[i + 1].y & crate::flags::SEED_LONG_JOIN != 0 {
            break;
        }
        let lr = (a[i + 1].x as i32) - (a[i].x as i32);
        let lq = (a[i + 1].y as i32) - (a[i].y as i32);
        let min_d = lr.min(lq);
        let max_d = lr.max(lq);
        if max_d - min_d > l >> 1 {
            new_cnt = i + 1 - new_as;
        }
        l += min_d;
        m += min_d.min(q_span);
        if l >= bw << 1 || (m >= min_match && m >= bw) || m >= mlen >> 1 {
            break;
        }
        if i == 0 {
            break;
        }
        i -= 1;
    }
    (new_as, new_cnt)
}

/// Crude k-mer–based boundary-anchor extension score for splice mode.
/// Matches `mm_seed_ext_score()` from `align.c:594` — extends each
/// endpoint anchor by `opt.anchor_ext_len` in both directions and returns
/// the local-alignment score of the extended window.
fn seed_ext_score(
    opt: &MapOpt,
    mi: &MmIdx,
    mat: &[i8],
    qlen: i32,
    qseq_fwd: &[u8],
    qseq_rev: &[u8],
    a: &Mm128,
) -> i32 {
    let q_span = ((a.y >> 32) & 0xff) as i32;
    let ext_len = opt.anchor_ext_len;
    let rid = ((a.x << 1) >> 33) as u32;
    let re_init = (a.x as u32 as i32) + 1;
    let rs_init = re_init - q_span;
    let qe_init = (a.y as u32 as i32) + 1;
    let qs_init = qe_init - q_span;
    let rs = (rs_init - ext_len).max(0);
    let qs = (qs_init - ext_len).max(0);
    let ref_len = mi.seqs[rid as usize].len as i32;
    let re = (re_init + ext_len).min(ref_len);
    let qe = (qe_init + ext_len).min(qlen);
    if re <= rs || qe <= qs {
        return 0;
    }
    let rev = (a.x >> 63) != 0;
    let mut tseq = vec![0u8; (re - rs) as usize];
    if fill_tseq_for_alignment(opt, mi, rev, rid, rs as u32, re as u32, &mut tseq) < 0 {
        return 0;
    }
    let qseq = qseq_for_alignment(opt, rev, qseq_fwd, qseq_rev);
    if qs as usize >= qseq.len() || qe as usize > qseq.len() {
        return 0;
    }
    let q_slice = &qseq[qs as usize..qe as usize];
    let (score, _, _) = crate::align::ksw2::ksw_ll_i16(q_slice, &tseq, 5, mat, opt.q, opt.e);
    score
}

/// Splice-mode variant of `mm_fix_bad_ends`: trim at most the single
/// first/last anchor when its k-mer extension score is weaker than
/// `log(gap_to_next) + opt.anchor_ext_shift`. Matches
/// `mm_fix_bad_ends_splice()` from `align.c:621`.
fn fix_bad_ends_splice(
    opt: &MapOpt,
    mi: &MmIdx,
    mat: &[i8],
    qlen: i32,
    qseq_fwd: &[u8],
    qseq_rev: &[u8],
    r: &AlignReg,
    a: &[Mm128],
) -> (usize, usize) {
    let as0 = r.as_ as usize;
    let mut as1 = as0;
    let mut cnt1 = r.cnt as usize;
    if cnt1 < 3 {
        return (as1, cnt1);
    }
    let ext_shift = opt.anchor_ext_shift as f64;
    let mat00 = mat[0] as f64;

    // Leading anchor: compare its q_span against log2(gap) + shift.
    let first_gap = (a[as0 + 1].x as u32 as i32) - (a[as0].x as u32 as i32);
    if first_gap > 0 {
        let log_gap = (first_gap as f64).ln();
        let q_span_a = ((a[as0].y >> 32) & 0xff) as f64;
        if q_span_a < log_gap + ext_shift {
            let score = seed_ext_score(opt, mi, mat, qlen, qseq_fwd, qseq_rev, &a[as0]) as f64;
            if mat00 > 0.0 && score / mat00 < log_gap + ext_shift {
                as1 += 1;
                cnt1 -= 1;
            }
        }
    }

    // Trailing anchor: same test against the gap to the previous anchor.
    if cnt1 >= 2 {
        let last_idx = as0 + r.cnt as usize - 1;
        let prev_idx = last_idx - 1;
        let last_gap = (a[last_idx].x as u32 as i32) - (a[prev_idx].x as u32 as i32);
        if last_gap > 0 {
            let log_gap = (last_gap as f64).ln();
            let q_span_a = ((a[last_idx].y >> 32) & 0xff) as f64;
            if q_span_a < log_gap + ext_shift {
                let score =
                    seed_ext_score(opt, mi, mat, qlen, qseq_fwd, qseq_rev, &a[last_idx]) as f64;
                if mat00 > 0.0 && score / mat00 < log_gap + ext_shift {
                    cnt1 -= 1;
                }
            }
        }
    }
    (as1, cnt1)
}

/// Find the longest exact-diagonal seed stretch. Matches mm_max_stretch().
fn max_stretch(r: &AlignReg, a: &[Mm128]) -> (usize, usize) {
    let as1 = r.as_ as usize;
    let cnt = r.cnt as usize;
    if cnt < 2 {
        return (as1, cnt);
    }

    let mut max_score = -1i32;
    let mut max_i = as1;
    let mut max_len = 0usize;
    let mut score = ((a[as1].y >> 32) & 0xff) as i32;
    let mut len = 1usize;

    for i in as1 + 1..as1 + cnt {
        let q_span = ((a[i].y >> 32) & 0xff) as i32;
        let lr = (a[i].x as i32) - (a[i - 1].x as i32);
        let lq = (a[i].y as i32) - (a[i - 1].y as i32);
        if lq == lr {
            score += lq.min(q_span);
            len += 1;
        } else {
            if score > max_score {
                max_score = score;
                max_len = len;
                max_i = i - len;
            }
            score = q_span;
            len = 1;
        }
    }
    if score > max_score {
        max_len = len;
        max_i = as1 + cnt - len;
    }
    (max_i, max_len)
}

/// Filter bad seeds: mark seeds with large gaps for ignoring.
/// Collect indices of seeds with large diagonal gaps. Matches collect_long_gaps() from align.c.
fn collect_long_gaps(as1: usize, cnt1: usize, a: &[Mm128], min_gap: i32) -> Vec<usize> {
    let mut k = Vec::new();
    for i in 1..cnt1 {
        let gap = ((a[as1 + i].y as i32) - (a[as1 + i - 1].y as i32))
            - ((a[as1 + i].x as i32) - (a[as1 + i - 1].x as i32));
        if gap < -min_gap || gap > min_gap {
            k.push(i);
        } // strictly greater, matching C
    }
    if k.len() <= 1 {
        return Vec::new();
    } // C returns 0 (null) when n <= 1
    k
}

/// Filter bad seeds by finding clusters of large-gap seeds. Matches mm_filter_bad_seeds() from align.c.
fn filter_bad_seeds(
    as1: usize,
    cnt1: usize,
    a: &mut [Mm128],
    min_gap: i32,
    diff_thres: i32,
    max_ext_len: i32,
    max_ext_cnt: usize,
) {
    let k = collect_long_gaps(as1, cnt1, a, min_gap);
    if k.is_empty() {
        return;
    }
    let n = k.len();
    let mut max_diff_val = 0i32;
    let mut max_st: i32 = -1;
    let mut max_en: i32 = -1;
    let mut ki = 0;
    loop {
        if ki == n || ki as i32 >= max_en {
            if max_en > 0 {
                let start = k[max_st as usize];
                let end = k[max_en as usize];
                for i in start..end {
                    a[as1 + i].y |= crate::flags::SEED_IGNORE;
                }
            }
            max_diff_val = 0;
            max_st = -1;
            max_en = -1;
            if ki == n {
                break;
            }
        }
        let i = k[ki];
        let gap = ((a[as1 + i].y as i32) - (a[as1 + i - 1].y as i32))
            - ((a[as1 + i].x as i32) - (a[as1 + i - 1].x as i32));
        let mut n_ins = if gap > 0 { gap } else { 0 };
        let mut n_del = if gap < 0 { -gap } else { 0 };
        let qs = a[as1 + i - 1].y as i32;
        let rs = a[as1 + i - 1].x as i32;
        let mut cur_max_diff = 0i32;
        let mut cur_max_diff_l: i32 = -1;
        for l in (ki + 1)..n.min(ki + 1 + max_ext_cnt) {
            let j = k[l];
            if (a[as1 + j].y as i32) - qs > max_ext_len || (a[as1 + j].x as i32) - rs > max_ext_len
            {
                break;
            }
            let gap2 = ((a[as1 + j].y as i32) - (a[as1 + j - 1].y as i32))
                - ((a[as1 + j].x as i32) - (a[as1 + j - 1].x as i32));
            if gap2 > 0 {
                n_ins += gap2;
            } else {
                n_del += -gap2;
            }
            let diff = n_ins + n_del - (n_ins - n_del).abs();
            if cur_max_diff < diff {
                cur_max_diff = diff;
                cur_max_diff_l = l as i32;
            }
        }
        if cur_max_diff > diff_thres && cur_max_diff > max_diff_val {
            max_diff_val = cur_max_diff;
            max_st = ki as i32;
            max_en = cur_max_diff_l;
        }
        ki += 1;
    }
}

/// Filter bad seeds — alternate version. Matches mm_filter_bad_seeds_alt() from align.c.
/// Finds chains of consecutive close gaps and marks intermediate seeds as SEED_IGNORE,
/// end seeds as SEED_LONG_JOIN.
fn filter_bad_seeds_alt(as1: usize, cnt1: usize, a: &mut [Mm128], min_gap: i32, max_ext: i32) {
    let k = collect_long_gaps(as1, cnt1, a, min_gap);
    if k.is_empty() {
        return;
    }
    let n = k.len();
    let mut ki = 0;
    while ki < n {
        let i = k[ki];
        let gap1 = ((a[as1 + i].y as i32) - (a[as1 + i - 1].y as i32))
            - ((a[as1 + i].x as i32) - (a[as1 + i - 1].x as i32));
        let mut re1 = a[as1 + i].x as i32;
        let mut qe1 = a[as1 + i].y as i32;
        let mut gap1_abs = gap1.abs();
        let mut l = ki + 1;
        while l < n {
            let j = k[l];
            if (a[as1 + j].y as i32) - qe1 > max_ext || (a[as1 + j].x as i32) - re1 > max_ext {
                break;
            }
            let gap2 = ((a[as1 + j].y as i32) - (a[as1 + j - 1].y as i32))
                - ((a[as1 + j].x as i32) - (a[as1 + j - 1].x as i32));
            let q_span_pre = ((a[as1 + j - 1].y >> 32) & 0xff) as i32;
            let rs2 = (a[as1 + j - 1].x as i32) + q_span_pre;
            let qs2 = (a[as1 + j - 1].y as i32) + q_span_pre;
            let m = (rs2 - re1).min(qs2 - qe1);
            let gap2_abs = gap2.abs();
            if m > gap1_abs + gap2_abs {
                break;
            }
            re1 = a[as1 + j].x as i32;
            qe1 = a[as1 + j].y as i32;
            gap1_abs = gap2_abs;
            l += 1;
        }
        if l > ki + 1 {
            let end = k[l - 1];
            for j in k[ki]..end {
                a[as1 + j].y |= crate::flags::SEED_IGNORE;
            }
            a[as1 + end].y |= crate::flags::SEED_LONG_JOIN;
        }
        ki = l;
    }
}

fn ungapped_score(qseq: &[u8], tseq: &[u8], opt: &MapOpt) -> i32 {
    qseq.iter()
        .zip(tseq)
        .map(|(&q, &t)| {
            if q >= 4 || t >= 4 {
                if opt.sc_ambi > 0 {
                    -opt.sc_ambi
                } else {
                    opt.sc_ambi
                }
            } else if q == t {
                opt.a
            } else {
                -opt.b
            }
        })
        .sum()
}

#[inline]
fn use_ungapped_gap_fill(is_sr: bool, is_sr_rna: bool, gap_qlen: usize, gap_tlen: usize) -> bool {
    (is_sr || is_sr_rna) && gap_qlen == gap_tlen
}

fn sr_rna_flank_match_counts(qsub: &[u8], tseq: &[u8]) -> (usize, usize) {
    let qlen = qsub.len();
    let tlen = tseq.len();
    let ll = (0..qlen)
        .filter(|&i| qsub[i] == tseq[i] && qsub[i] < 4)
        .count();
    let lr = (0..qlen)
        .filter(|&i| qsub[qlen - 1 - i] == tseq[tlen - 1 - i] && qsub[qlen - 1 - i] < 4)
        .count();
    (ll, lr)
}

fn align_sr_rna_gap(
    opt: &MapOpt,
    qsub: &[u8],
    tseq: &[u8],
    junc: Option<&[u8]>,
    mat: &[i8],
    bw: i32,
    zdrop: i32,
    flag: KswFlags,
    rev: bool,
    splice_strand: crate::flags::MapFlags,
) -> Option<KswResult> {
    const MAX_QLEN_FLANK: usize = 100;
    let qlen = qsub.len();
    let tlen = tseq.len();
    let ilen = (opt.q2 as usize).saturating_mul(2);
    let tlen2 = qlen.checked_mul(2)?.checked_add(ilen)?;
    if qlen > MAX_QLEN_FLANK || tlen2 > tlen {
        return None;
    }

    let (ll, lr) = sr_rna_flank_match_counts(qsub, tseq);
    if qlen.saturating_sub(ll + lr) > 9 {
        return None;
    }

    let mut tseq2 = vec![4u8; tlen2];
    tseq2[..qlen].copy_from_slice(&tseq[..qlen]);
    tseq2[qlen + ilen..].copy_from_slice(&tseq[tlen - qlen..]);

    let junc2 = junc.map(|j| {
        let mut out = vec![0u8; tlen2];
        out[..qlen].copy_from_slice(&j[..qlen]);
        out[qlen + ilen..].copy_from_slice(&j[tlen - qlen..]);
        out
    });

    let mut ez = do_align(
        opt,
        qsub,
        &tseq2,
        junc2.as_deref(),
        mat,
        bw,
        zdrop,
        -1,
        flag,
        rev,
        splice_strand,
    );
    if ez.zdropped || ez.cigar.is_empty() {
        return None;
    }
    if (ez.cigar[0] & 0xf) != CigarOp::Match as u32
        || (ez.cigar[ez.cigar.len() - 1] & 0xf) != CigarOp::Match as u32
    {
        return None;
    }
    let mut n_skip = 0;
    let mut n_ins = 0;
    for &c in &ez.cigar {
        match c & 0xf {
            x if x == CigarOp::NSkip as u32 => n_skip += 1,
            x if x == CigarOp::Ins as u32 => n_ins += 1,
            _ => {}
        }
    }
    if n_skip != 1 || n_ins > 0 {
        return None;
    }
    let extra_skip = ((tlen - tlen2) as u32) << 4;
    for c in &mut ez.cigar {
        if (*c & 0xf) == CigarOp::NSkip as u32 {
            *c += extra_skip;
        }
    }
    Some(ez)
}

/// Perform anchor-based gap-filling alignment for a single region.
///
/// Follows mm_align1() from align.c:
/// 1. Left extension from first anchor
/// 2. Gap filling between consecutive anchors
/// 3. Right extension from last anchor
///
/// Returns additional split regions created by z-drop.
fn align1(
    opt: &MapOpt,
    mi: &MmIdx,
    qlen: i32,
    qseq_fwd: &[u8],
    qseq_rev: &[u8],
    r: &mut AlignReg,
    a: &mut [Mm128],
    mat: &[i8],
    splice_strand: crate::flags::MapFlags,
) -> Vec<AlignReg> {
    if r.cnt == 0 {
        return Vec::new();
    }
    // Snapshot inputs for the cross-language tracehash probe. Mirrors the
    // C-side TH_IN_*_TO probe wrapping mm_align1 in minimap2/align.c.
    #[cfg(feature = "tracehash")]
    let th_in_anchors: Vec<(u64, u64)> = (0..r.cnt as usize)
        .map(|i| {
            let an = &a[r.as_ as usize + i];
            (an.x, an.y)
        })
        .collect();
    #[cfg(feature = "tracehash")]
    let (th_qlen, th_splice, th_id, th_cnt, th_as, th_rid, th_rev, th_qs, th_qe, th_rs, th_re) = (
        qlen as i64,
        splice_strand.bits() as i64,
        r.id as i64,
        r.cnt as i64,
        r.as_ as i64,
        r.rid as i64,
        if r.rev { 1i64 } else { 0i64 },
        r.qs as i64,
        r.qe as i64,
        r.rs as i64,
        r.re as i64,
    );

    let split_regs = align1_impl(opt, mi, qlen, qseq_fwd, qseq_rev, r, a, mat, splice_strand);

    #[cfg(feature = "tracehash")]
    {
        let mut th = tracehash::th_call!("mm_align1");
        th.input_i64(th_qlen);
        th.input_i64(th_splice);
        th.input_i64(th_id);
        th.input_i64(th_cnt);
        th.input_i64(th_as);
        th.input_i64(th_rid);
        th.input_i64(th_rev);
        th.input_i64(th_qs);
        th.input_i64(th_qe);
        th.input_i64(th_rs);
        th.input_i64(th_re);
        for (x, y) in &th_in_anchors {
            th.input_u64(*x);
            th.input_u64(*y);
        }
        th.output_i64(r.qs as i64);
        th.output_i64(r.qe as i64);
        th.output_i64(r.rs as i64);
        th.output_i64(r.re as i64);
        th.output_i64(r.mlen as i64);
        th.output_i64(r.blen as i64);
        th.output_i64(r.score as i64);
        th.output_i64(r.extra.as_ref().map(|p| p.dp_max as i64).unwrap_or(-1));
        th.output_i64(r.extra.as_ref().map(|p| p.dp_score as i64).unwrap_or(-1));
        let n_cig = r
            .extra
            .as_ref()
            .map(|p| p.cigar.0.len() as i64)
            .unwrap_or(0);
        th.output_i64(n_cig);
        if let Some(ref p) = r.extra {
            for c in &p.cigar.0 {
                th.output_u64(*c as u64);
            }
        }
        th.finish();
    }
    split_regs
}

fn align1_impl(
    opt: &MapOpt,
    mi: &MmIdx,
    qlen: i32,
    qseq_fwd: &[u8],
    qseq_rev: &[u8],
    r: &mut AlignReg,
    a: &mut [Mm128],
    mat: &[i8],
    splice_strand: crate::flags::MapFlags,
) -> Vec<AlignReg> {
    let mut split_regs: Vec<AlignReg> = Vec::new();
    if r.cnt == 0 {
        return split_regs;
    }
    let raw_as = r.as_ as usize;
    let raw_cnt = r.cnt as usize;

    let is_sr = opt.flag.contains(crate::flags::MapFlags::SR);
    let is_hpc = mi.flag.contains(crate::flags::IdxFlags::HPC);
    let is_splice = opt.flag.contains(crate::flags::MapFlags::SPLICE);
    let is_sr_rna = opt.flag.contains(crate::flags::MapFlags::SR_RNA) && is_splice;

    let (as1, cnt1) = if is_sr && !is_hpc {
        max_stretch(r, a)
    } else if !(opt.flag.contains(crate::flags::MapFlags::NO_END_FLT)) {
        // Match align.c:675-678 — splice gets its own boundary-exon filter.
        if is_splice {
            fix_bad_ends_splice(opt, mi, mat, qlen, qseq_fwd, qseq_rev, r, a)
        } else {
            fix_bad_ends(raw_as, raw_cnt, a, opt.bw, opt.min_chain_score * 2, r.mlen)
        }
    } else {
        (raw_as, raw_cnt)
    };
    if cnt1 == 0 {
        return split_regs;
    }
    if !(is_sr && !is_hpc) {
        filter_bad_seeds(as1, cnt1, a, 10, 40, opt.max_gap >> 1, 10);
        filter_bad_seeds_alt(as1, cnt1, a, 30, opt.max_gap >> 1);
    }
    let rid = r.rid as u32;
    let rev = r.rev;
    let qseq = qseq_for_alignment(opt, rev, qseq_fwd, qseq_rev);
    let ref_len = mi.seqs[rid as usize].len as i32;

    let bw = (opt.bw as f32 * 1.5 + 1.0) as i32;
    let bw_long = ((opt.bw_long as f32 * 1.5 + 1.0) as i32).max(bw);

    let k_half = mi.k >> 1;
    let (rs, qs, re, qe) = if is_sr && !is_hpc {
        let first = &a[as1];
        let last = &a[as1 + cnt1 - 1];
        let q_span = ((first.y >> 32) & 0xff) as i32;
        (
            (first.x as i32) + 1 - q_span,
            (first.y as i32) + 1 - q_span,
            (last.x as i32) + 1,
            (last.y as i32) + 1,
        )
    } else {
        let (rs, qs) = adjust_minier(mi, qseq_fwd, qseq_rev, &a[as1], k_half, is_hpc);
        let (re, qe) = adjust_minier(mi, qseq_fwd, qseq_rev, &a[as1 + cnt1 - 1], k_half, is_hpc);
        (rs, qs, re, qe)
    };

    log::debug!(
        "align1: rid={} rev={} cnt={} rs={} re={} qs={} qe={} qlen={} qseq.len={} ref_len={}",
        rid,
        rev,
        cnt1,
        rs,
        re,
        qs,
        qe,
        qlen,
        qseq.len(),
        ref_len
    );

    let (rs0, qs0, re0, qe0) = if is_sr && !is_hpc {
        let qs0 = 0;
        let qe0 = qlen;
        let extension = |clip: i32| {
            let clip = i64::from(clip);
            let score = clip * i64::from(opt.a) + i64::from(opt.end_bonus) - i64::from(opt.q);
            if score > 0 {
                clip + score / i64::from(opt.e)
            } else {
                clip
            }
        };
        let rs0 = (i64::from(rs) - extension(qs)).max(0) as i32;
        let re0 = (i64::from(re) + extension(qlen - qe)).min(i64::from(ref_len)) as i32;
        (rs0, qs0, re0, qe0)
    } else {
        let first_raw = &a[raw_as];
        let q_span_l = ((first_raw.y >> 32) & 0xff) as i32;
        let mut rs0 = (first_raw.x as i32) + 1 - q_span_l;
        let mut qs0 = (first_raw.y as i32) + 1 - q_span_l;
        if rs0 < 0 {
            rs0 = 0;
        }
        let mut rs_bound = 0;
        let mut qs_bound = 0;
        let chain_key = first_raw.x >> 32;
        let mut i = raw_as;
        let mut n_seen = 0;
        while i > 0 {
            i -= 1;
            if (a[i].x >> 32) != chain_key {
                break;
            }
            let q_span = ((a[i].y >> 32) & 0xff) as i32;
            let x = (a[i].x as i32) + 1 - q_span;
            let y = (a[i].y as i32) + 1 - q_span;
            if x < rs0 && y < qs0 {
                n_seen += 1;
                if n_seen > opt.min_cnt {
                    let l = (rs0 - x).max(qs0 - y);
                    rs_bound = (rs0 - l).max(0);
                    qs_bound = qs0 - l;
                    break;
                }
            }
        }
        if qs > 0 && rs > 0 {
            let mut l = qs.min(opt.max_gap);
            qs_bound = qs_bound.max(qs - l);
            qs0 = qs0.min(qs_bound);
            if l * opt.a > opt.q {
                l += (l * opt.a - opt.q) / opt.e;
            }
            l = l.min(opt.max_gap).min(rs);
            rs_bound = rs_bound.max(rs - l);
            rs0 = rs0.min(rs_bound).min(rs);
        } else {
            rs0 = rs;
            qs0 = qs;
        }

        let last_raw = &a[raw_as + raw_cnt - 1];
        let mut re0 = (last_raw.x as i32) + 1;
        let mut qe0 = (last_raw.y as i32) + 1;
        let mut re_bound = ref_len;
        let mut qe_bound = qlen;
        let mut n_seen = 0;
        i = raw_as + raw_cnt;
        while i < a.len() && (a[i].x >> 32) == chain_key {
            let x = (a[i].x as i32) + 1;
            let y = (a[i].y as i32) + 1;
            if x > re0 && y > qe0 {
                n_seen += 1;
                if n_seen > opt.min_cnt {
                    let l = (x - re0).max(y - qe0);
                    re_bound = re0 + l;
                    qe_bound = qe0 + l;
                    break;
                }
            }
            i += 1;
        }
        if qe < qlen && re < ref_len {
            let mut l = (qlen - qe).min(opt.max_gap);
            qe_bound = qe_bound.min(qe + l);
            qe0 = qe0.max(qe_bound);
            if l * opt.a > opt.q {
                l += (l * opt.a - opt.q) / opt.e;
            }
            l = l.min(opt.max_gap).min(ref_len - re);
            re_bound = re_bound.min(re + l);
            re0 = re0.max(re_bound);
        } else {
            re0 = re;
            qe0 = qe;
        }

        if (first_raw.y & crate::flags::SEED_SELF) != 0 {
            let max_ext = (r.qs - r.rs).abs();
            if r.rs - rs0 > max_ext {
                rs0 = r.rs - max_ext;
            }
            if r.qs - qs0 > max_ext {
                qs0 = r.qs - max_ext;
            }
            let max_ext = (r.qe - r.re).abs();
            if re0 - r.re > max_ext {
                re0 = r.re + max_ext;
            }
            if qe0 - r.qe > max_ext {
                qe0 = r.qe + max_ext;
            }
        }
        (rs0.max(0), qs0.max(0), re0.min(ref_len), qe0.min(qlen))
    };

    if re0 <= rs0 || qe0 <= qs0 {
        log::debug!(
            "align1: bail re0={} rs0={} qe0={} qs0={}",
            re0,
            rs0,
            qe0,
            qs0
        );
        return split_regs;
    }
    if qs0 < 0 || qe0 > qlen {
        log::debug!("align1: bail qs0={} qe0={} qlen={}", qs0, qe0, qlen);
        return split_regs;
    }
    if (qs0 as usize) >= qseq.len() || (qe0 as usize) > qseq.len() {
        log::debug!(
            "align1: bail qs0={} qe0={} qseq.len={}",
            qs0,
            qe0,
            qseq.len()
        );
        return split_regs;
    }

    let mut cigar_ops: Vec<u32> = Vec::new();
    let mut dp_score = 0i32;
    let mut tseq_buf = ALIGN_TSEQ_BUF.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let needed = (re0 - rs0 + 1) as usize;
    if tseq_buf.len() < needed {
        tseq_buf.resize(needed, 0);
    }
    let mut rs1 = rs;
    let mut qs1 = qs;

    // === LEFT EXTENSION ===
    if qs > qs0 && rs > rs0 {
        let tlen_ext = (rs - rs0) as usize;
        let qlen_ext = (qs - qs0) as usize;
        if tlen_ext > 0 && qlen_ext > 0 {
            let prep_start = if align_profile_enabled() {
                Some(Instant::now())
            } else {
                None
            };
            fill_tseq_for_alignment(
                opt,
                mi,
                rev,
                rid,
                rs0 as u32,
                rs as u32,
                &mut tseq_buf[..tlen_ext],
            );
            let mut rev_buf = ALIGN_REV_BUF.with(|c| std::mem::take(&mut *c.borrow_mut()));
            let total_rev = tlen_ext + qlen_ext;
            if rev_buf.len() < total_rev {
                rev_buf.resize(total_rev, 0);
            }
            // Pack reversed query and target into rev_buf: [qrev | trev]
            for k in 0..qlen_ext {
                rev_buf[k] = qseq[qs as usize - 1 - k];
            }
            for k in 0..tlen_ext {
                rev_buf[qlen_ext + k] = tseq_buf[tlen_ext - 1 - k];
            }
            // Match C align.c:794 —  inversion-split children get the
            // relaxed zdrop_inv so their left extension isn't prematurely
            // truncated by the standard z-drop.
            let left_zdrop = if r.split_inv {
                opt.zdrop_inv
            } else {
                opt.zdrop
            };
            let left_junc = splice_junc_window(mi, opt, rid, rs0, rs, rev, splice_strand, true);
            if let Some(start) = prep_start {
                add_profile_time(&ALIGN_PROFILE_LEFT_PREP_NS, start);
            }
            let ez = do_align(
                opt,
                &rev_buf[..qlen_ext],
                &rev_buf[qlen_ext..total_rev],
                left_junc.as_deref(),
                mat,
                bw,
                left_zdrop,
                opt.end_bonus,
                KswFlags::EXTZ_ONLY | KswFlags::RIGHT | KswFlags::REV_CIGAR,
                rev,
                splice_strand,
            );
            #[cfg(feature = "tracehash")]
            trace_align1_stage(
                0,
                qlen_ext as i64,
                tlen_ext as i64,
                (KswFlags::EXTZ_ONLY | KswFlags::RIGHT | KswFlags::REV_CIGAR).bits() as i64,
                ez.score as i64,
                ez.max as i64,
                ez.zdropped,
                ez.reach_end,
                &ez.cigar,
            );
            // (Previously: a Rust-only "SR z-drop-like tail" handler with
            // hard-coded indel-length constants 114 / 120 and a priors
            // heuristic. The block was gated on `is_sr` and designed to
            // rewrite the CIGAR when the left extension produced a long
            // indel. Audit found: no C counterpart, no test coverage, and
            // instrumentation on the 50,000-read ecoli SR paired fixture
            // showed the inner block fired zero times out of 83,232 outer
            // candidate evaluations. Removed as dead code; C's unconditional
            // append path covers all real cases.)
            if !ez.cigar.is_empty() {
                append_cigar(&mut cigar_ops, &ez.cigar);
                dp_score += ez.max;
                if ez.reach_end {
                    rs1 = rs - (ez.mqe_t + 1);
                    qs1 = qs0;
                } else if ez.max_t >= 0 && ez.max_q >= 0 {
                    rs1 = rs - (ez.max_t + 1);
                    qs1 = qs - (ez.max_q + 1);
                }
            }
            ALIGN_REV_BUF.with(|c| *c.borrow_mut() = rev_buf);
        }
    }

    // === GAP FILLING between anchors ===
    let mut cur_rs = rs;
    let mut cur_qs = qs;
    let mut dropped = false;
    let gap_start = if is_sr && !is_hpc { cnt1 - 1 } else { 1 };
    for i in gap_start..cnt1 {
        let ai = &a[as1 + i];
        // Skip tandem/ignored seeds (except last)
        if i != cnt1 - 1 && (ai.y & (crate::flags::SEED_IGNORE | crate::flags::SEED_TANDEM)) != 0 {
            continue;
        }
        // Compute next anchor position using mm_adjust_minier logic
        // C calls mm_adjust_minier for ALL anchors including the last.
        let (next_re, next_qe) = if is_sr && !is_hpc {
            ((ai.x as i32) + 1, (ai.y as i32) + 1)
        } else if is_hpc {
            adjust_minier(mi, qseq_fwd, qseq_rev, ai, k_half, true)
        } else {
            adjust_minier(mi, qseq_fwd, qseq_rev, ai, k_half, false)
        };

        // Check if gap is large enough to align, or if it's the last anchor, or LONG_JOIN
        let has_long_join = ai.y & crate::flags::SEED_LONG_JOIN != 0;
        if i == cnt1 - 1
            || has_long_join
            || (next_qe - cur_qs >= opt.min_ksw_len && next_re - cur_rs >= opt.min_ksw_len)
        {
            let gap_tlen = (next_re - cur_rs).max(0) as usize;
            let gap_qlen = (next_qe - cur_qs).max(0) as usize;
            if gap_tlen > 0
                && gap_qlen > 0
                && cur_qs >= 0
                && cur_rs >= 0
                && (cur_qs as usize) < qseq.len()
                && (next_qe as usize) <= qseq.len()
                && cur_rs < ref_len
                && next_re <= ref_len
            {
                let prep_start = if align_profile_enabled() {
                    Some(Instant::now())
                } else {
                    None
                };
                // Bandwidth: bw_long for all gaps; for LONG_JOIN, use max(gap_q, gap_t)
                // Matches C: bw1 = bw_long, then overridden for LONG_JOIN
                let use_bw = if has_long_join {
                    (gap_tlen as i32).max(gap_qlen as i32).max(bw_long)
                } else {
                    bw_long
                };
                if gap_tlen > tseq_buf.len() {
                    tseq_buf.resize(gap_tlen, 0);
                }
                fill_tseq_for_alignment(
                    opt,
                    mi,
                    rev,
                    rid,
                    cur_rs as u32,
                    next_re as u32,
                    &mut tseq_buf[..gap_tlen],
                );
                let qsub = &qseq[cur_qs as usize..next_qe as usize];
                let gap_junc =
                    splice_junc_window(mi, opt, rid, cur_rs, next_re, rev, splice_strand, false);
                if let Some(start) = prep_start {
                    add_profile_time(&ALIGN_PROFILE_GAP_PREP_NS, start);
                }
                // First pass: alignment with approximate z-drop
                let mut ungapped_cigar = false;
                let mut ez = if use_ungapped_gap_fill(is_sr, is_sr_rna, gap_qlen, gap_tlen) {
                    let score = ungapped_score(qsub, &tseq_buf[..gap_tlen], opt);
                    let max_gapped_score = (gap_qlen as i32 - 2) * opt.a - 2 * (opt.q + opt.e);
                    if score > max_gapped_score {
                        ungapped_cigar = true;
                        ksw2::KswResult {
                            max: score,
                            zdropped: false,
                            max_q: gap_qlen as i32 - 1,
                            max_t: gap_tlen as i32 - 1,
                            mqe: score,
                            mqe_t: gap_tlen as i32 - 1,
                            mte: score,
                            mte_q: gap_qlen as i32 - 1,
                            score,
                            reach_end: true,
                            cigar: vec![((gap_qlen as u32) << 4) | CigarOp::Match as u32],
                        }
                    } else {
                        do_align(
                            opt,
                            qsub,
                            &tseq_buf[..gap_tlen],
                            gap_junc.as_deref(),
                            mat,
                            use_bw,
                            opt.zdrop,
                            -1,
                            KswFlags::APPROX_MAX,
                            rev,
                            splice_strand,
                        )
                    }
                } else if is_sr_rna {
                    align_sr_rna_gap(
                        opt,
                        qsub,
                        &tseq_buf[..gap_tlen],
                        gap_junc.as_deref(),
                        mat,
                        use_bw,
                        opt.zdrop,
                        KswFlags::APPROX_MAX,
                        rev,
                        splice_strand,
                    )
                    .unwrap_or_else(|| {
                        do_align(
                            opt,
                            qsub,
                            &tseq_buf[..gap_tlen],
                            gap_junc.as_deref(),
                            mat,
                            use_bw,
                            opt.zdrop,
                            -1,
                            KswFlags::APPROX_MAX,
                            rev,
                            splice_strand,
                        )
                    })
                } else {
                    do_align(
                        opt,
                        qsub,
                        &tseq_buf[..gap_tlen],
                        gap_junc.as_deref(),
                        mat,
                        use_bw,
                        opt.zdrop,
                        -1,
                        KswFlags::APPROX_MAX,
                        rev,
                        splice_strand,
                    )
                };
                #[cfg(feature = "tracehash")]
                trace_align1_stage(
                    1,
                    gap_qlen as i64,
                    gap_tlen as i64,
                    KswFlags::APPROX_MAX.bits() as i64,
                    ez.score as i64,
                    ez.max as i64,
                    ez.zdropped,
                    ez.reach_end,
                    &ez.cigar,
                );

                // Test z-drop and potential inversion. Keep the first-pass classification
                // for split metadata, matching C's mm_align1().
                let mut zdrop_code = 0;
                if !ungapped_cigar && !ez.cigar.is_empty() {
                    zdrop_code = test_zdrop(opt, qsub, &tseq_buf[..gap_tlen], &ez.cigar, mat);
                    if zdrop_code > 0 {
                        let retry_start = if align_profile_enabled() {
                            Some(Instant::now())
                        } else {
                            None
                        };
                        if align_profile_enabled() {
                            ALIGN_PROFILE_ZDROP_RETRIES.fetch_add(1, Ordering::Relaxed);
                        }
                        // Second pass: re-align with exact z-drop (use zdrop_inv for inversions)
                        // Note: APPROX_MAX is intentionally NOT set here (matching C's "lift approximate")
                        // so the exact H-tracking path is used, which enables proper z-drop detection.
                        let zdrop2 = if zdrop_code == 2 {
                            opt.zdrop_inv
                        } else {
                            opt.zdrop
                        };
                        ez = do_align(
                            opt,
                            qsub,
                            &tseq_buf[..gap_tlen],
                            gap_junc.as_deref(),
                            mat,
                            use_bw,
                            zdrop2,
                            -1,
                            KswFlags::empty(),
                            rev,
                            splice_strand,
                        );
                        #[cfg(feature = "tracehash")]
                        trace_align1_stage(
                            2,
                            gap_qlen as i64,
                            gap_tlen as i64,
                            KswFlags::empty().bits() as i64,
                            ez.score as i64,
                            ez.max as i64,
                            ez.zdropped,
                            ez.reach_end,
                            &ez.cigar,
                        );
                        if let Some(start) = retry_start {
                            add_profile_time(&ALIGN_PROFILE_ZDROP_RETRY_NS, start);
                        }
                    }
                }

                log::debug!("  gap i={} cur_rs={} next_re={} cur_qs={} next_qe={} tlen={} qlen={} bw={} score={} zdropped={}",
                    i, cur_rs, next_re, cur_qs, next_qe, gap_tlen, gap_qlen, use_bw, ez.score, ez.zdropped);
                if !ez.cigar.is_empty() {
                    append_cigar(&mut cigar_ops, &ez.cigar);
                }
                if ez.zdropped {
                    dp_score += ez.max;
                    dropped = true;

                    let zdrop_re = cur_rs + ez.max_t + 1;
                    let zdrop_qe = cur_qs + ez.max_q + 1;
                    // Try to split at the first anchor after the z-drop point,
                    // matching minimap2's mm_align1().
                    let mut split_j = i as isize - 1;
                    while split_j >= 0 {
                        let anchor_x = a[as1 + split_j as usize].x as i32;
                        if anchor_x <= cur_rs + ez.max_t {
                            break;
                        }
                        split_j -= 1;
                    }
                    if split_j < 0 {
                        split_j = 0;
                    }
                    let split_n = as1 as i32 + split_j as i32 + 1 - r.as_;
                    let remaining_cnt = cnt1 as i32 - (split_j as i32 + 1);
                    if remaining_cnt >= opt.min_cnt {
                        if let Some(mut r2) = crate::hit::split_reg(
                            r,
                            split_n,
                            qlen,
                            a,
                            opt.flag.contains(crate::flags::MapFlags::QSTRAND),
                        ) {
                            // Check if first-pass z-drop was due to an inversion.
                            if zdrop_code == 2 {
                                r2.split_inv = true;
                            }
                            split_regs.push(r2);
                        }
                    }
                    cur_rs = zdrop_re;
                    cur_qs = zdrop_qe;
                    break;
                }
                // Match C align.c:872 — `r->p->dp_score += ez->score`
                // unconditionally. Previous Rust guard against
                // near-KSW_NEG_INF scores dropped boundary cases that C
                // allows through.
                dp_score += ez.score;
            }
            cur_rs = next_re;
            cur_qs = next_qe;
        }
    }
    let mut re1 = cur_rs;
    let mut qe1 = cur_qs;

    // === RIGHT EXTENSION ===
    if !dropped && cur_qs < qe0 && cur_rs < re0 {
        let rext = (re0 - cur_rs) as usize;
        let qext = (qe0 - cur_qs) as usize;
        if rext > 0 && qext > 0 && (cur_qs as usize) < qseq.len() && (qe0 as usize) <= qseq.len() {
            let prep_start = if align_profile_enabled() {
                Some(Instant::now())
            } else {
                None
            };
            if rext > tseq_buf.len() {
                tseq_buf.resize(rext, 0);
            }
            fill_tseq_for_alignment(
                opt,
                mi,
                rev,
                rid,
                cur_rs as u32,
                re0 as u32,
                &mut tseq_buf[..rext],
            );
            let qsub = &qseq[cur_qs as usize..qe0 as usize];
            let right_junc =
                splice_junc_window(mi, opt, rid, cur_rs, re0, rev, splice_strand, false);
            if let Some(start) = prep_start {
                add_profile_time(&ALIGN_PROFILE_RIGHT_PREP_NS, start);
            }
            let ez = do_align(
                opt,
                qsub,
                &tseq_buf[..rext],
                right_junc.as_deref(),
                mat,
                bw,
                opt.zdrop,
                opt.end_bonus,
                KswFlags::EXTZ_ONLY,
                rev,
                splice_strand,
            );
            #[cfg(feature = "tracehash")]
            trace_align1_stage(
                3,
                qext as i64,
                rext as i64,
                KswFlags::EXTZ_ONLY.bits() as i64,
                ez.score as i64,
                ez.max as i64,
                ez.zdropped,
                ez.reach_end,
                &ez.cigar,
            );
            if !ez.cigar.is_empty() {
                append_cigar(&mut cigar_ops, &ez.cigar);
                dp_score += ez.max;
            }
            if ez.reach_end {
                re1 = cur_rs + ez.mqe_t + 1;
                qe1 = qe0;
            } else if ez.max_t >= 0 && ez.max_q >= 0 {
                re1 = cur_rs + ez.max_t + 1;
                qe1 = cur_qs + ez.max_q + 1;
            }
        }
    }

    log::debug!(
        "align1: after gap-fill, cigar_ops.len={} dp_score={} re1={} qe1={} rs1={} qs1={}",
        cigar_ops.len(),
        dp_score,
        re1,
        qe1,
        rs1,
        qs1
    );
    if cigar_ops.is_empty() {
        return split_regs;
    }

    let fix_tlen = (re1 - rs1).max(0) as usize;
    if fix_tlen > tseq_buf.len() {
        tseq_buf.resize(fix_tlen, 0);
    }
    if fix_tlen > 0 {
        fill_tseq_for_alignment(
            opt,
            mi,
            rev,
            rid,
            rs1 as u32,
            re1 as u32,
            &mut tseq_buf[..fix_tlen],
        );
    }
    let fix_qseq = if qs1 >= 0 && qe1 <= qlen && qs1 < qe1 && (qe1 as usize) <= qseq.len() {
        &qseq[qs1 as usize..qe1 as usize]
    } else {
        &[]
    };

    // Fix CIGAR: left-align internal indels and normalize leading I/D.
    let (q_shift, t_shift) = fix_cigar(&mut cigar_ops, fix_qseq, &tseq_buf[..fix_tlen]);
    apply_fix_cigar_shifts(opt, rev, q_shift, t_shift, &mut qs1, &mut qe1, &mut rs1);
    if cigar_ops.is_empty() {
        return split_regs;
    }

    // Compute stats from final alignment — reuse tseq_buf
    let final_tlen = (re1 - rs1).max(0) as usize;
    if final_tlen > tseq_buf.len() {
        tseq_buf.resize(final_tlen, 0);
    }
    if final_tlen > 0 {
        fill_tseq_for_alignment(
            opt,
            mi,
            rev,
            rid,
            rs1 as u32,
            re1 as u32,
            &mut tseq_buf[..final_tlen],
        );
    }
    let final_qseq = if qs1 >= 0 && qe1 <= qlen && qs1 < qe1 && (qe1 as usize) <= qseq.len() {
        &qseq[qs1 as usize..qe1 as usize]
    } else {
        &[]
    };

    let (is_spliced, trans_strand, _splice_bonus) =
        annotate_splice_cigar(opt, mi, rid, rs1, &mut cigar_ops, rev);
    let (mlen, blen, n_ambi, dp_max) = compute_cigar_stats(
        &cigar_ops,
        final_qseq,
        &tseq_buf[..final_tlen],
        mat,
        opt.q,
        opt.e,
        !(is_sr || opt.flag.contains(crate::flags::MapFlags::SR_RNA)),
    );

    // Convert M to =/X if EQX mode requested
    if opt.flag.contains(crate::flags::MapFlags::EQX) && !final_qseq.is_empty() {
        update_cigar_eqx(&mut cigar_ops, final_qseq, &tseq_buf[..final_tlen]);
    }
    // Return thread-local buffers for reuse
    ALIGN_TSEQ_BUF.with(|c| *c.borrow_mut() = tseq_buf);

    let extra = AlignExtra {
        dp_score,
        dp_max,
        dp_max2: 0,
        dp_max0: dp_max,
        n_ambi,
        trans_strand,
        cigar: Cigar(cigar_ops),
    };

    // Walk CIGAR to determine actual consumed bases for coordinate consistency
    let mut q_cig = 0i32;
    let mut t_cig = 0i32;
    for &c in &extra.cigar.0 {
        let op = c & 0xf;
        let len = (c >> 4) as i32;
        match op {
            0 | 7 | 8 => {
                q_cig += len;
                t_cig += len;
            }
            1 => {
                q_cig += len;
            }
            2 | 3 => {
                t_cig += len;
            }
            _ => {}
        }
    }
    r.rs = rs1.max(0);
    r.re = (rs1 + t_cig).min(ref_len);
    (r.qs, r.qe) = final_query_interval(opt, rev, qlen, qs1, q_cig);
    r.mlen = mlen;
    r.blen = blen;
    r.is_spliced = is_spliced;
    r.extra = Some(Box::new(extra));
    split_regs
}

fn annotate_splice_cigar(
    opt: &MapOpt,
    mi: &MmIdx,
    rid: u32,
    rs: i32,
    cigar: &mut [u32],
    rev: bool,
) -> (bool, u8, i32) {
    if !opt.flag.contains(crate::flags::MapFlags::SPLICE) {
        return (false, 0, 0);
    }
    let mut t_off = rs;
    let mut is_spliced = false;
    let mut trans_strand = 0u8;
    let mut bonus = 0i32;
    // Helper: annotated_junction_strand returns a ref-strand value (1=+, 2=-)
    // straight from the BED annotation. C unifies this with the final
    // read-strand trans_strand by the `^= 3` flip at align.c:910 when
    // rev=true. infer_splice_strand already embeds the flip. Apply it only
    // on the annotated path so both arms end up in read-strand.
    let flip_for_read_strand = |s: u8| -> u8 {
        if rev && (s == 1 || s == 2) {
            3 ^ s
        } else {
            s
        }
    };
    for c in cigar.iter_mut() {
        let op = *c & 0xf;
        let len = (*c >> 4) as i32;
        match op {
            0 | 7 | 8 => t_off += len,
            2 => {
                // Convert D→N only for ANNOTATED junctions (BED). C does NOT
                // signal-infer post-DP — splice detection happens inside the
                // DP via donor/acceptor scoring, producing state 3 (N) there.
                // Earlier Rust path also flipped D→N when `infer_splice_strand`
                // detected a canonical GT-AG signal at any D≥6 region; this
                // produced spurious N-skips on yeast reads (e.g.
                // SRR30335018.169095 had 7N where C had 7D). Removed.
                let annotated = annotated_junction_strand(mi, rid, t_off, t_off + len);
                let strand = if annotated != 0 {
                    flip_for_read_strand(annotated)
                } else {
                    0
                };
                if annotated != 0 {
                    *c = (len as u32) << 4 | 3;
                    is_spliced = true;
                    trans_strand = strand;
                    bonus += opt.junc_bonus;
                }
                t_off += len;
            }
            3 => {
                is_spliced = true;
                let strand =
                    flip_for_read_strand(annotated_junction_strand(mi, rid, t_off, t_off + len));
                if strand == 1 || strand == 2 {
                    trans_strand = strand;
                    bonus += opt.junc_bonus;
                } else {
                    let inferred = infer_splice_strand(opt, mi, rid, t_off, len, rev);
                    if inferred == 1 || inferred == 2 {
                        trans_strand = inferred;
                    } else {
                        bonus -= splice_signal_penalty(opt, mi, rid, t_off, len, rev);
                    }
                }
                t_off += len;
            }
            _ => {}
        }
    }
    (is_spliced, trans_strand, bonus)
}

fn splice_signal_penalty(opt: &MapOpt, mi: &MmIdx, rid: u32, st: i32, len: i32, rev: bool) -> i32 {
    if opt.noncan <= 0 || len < 2 {
        return 0;
    }
    let mut donor = [4u8; 2];
    let mut acceptor = [4u8; 2];
    if mi.getseq(rid, st as u32, (st + 2) as u32, &mut donor) != 2
        || mi.getseq(rid, (st + len - 2) as u32, (st + len) as u32, &mut acceptor) != 2
    {
        return opt.noncan;
    }
    if rev {
        revcomp_pair(&mut donor);
        revcomp_pair(&mut acceptor);
        std::mem::swap(&mut donor, &mut acceptor);
    }
    let donor_ok = matches!((donor[0], donor[1]), (2, 3) | (2, 1) | (0, 3));
    let acceptor_ok = matches!((acceptor[0], acceptor[1]), (0, 2) | (0, 1));
    if donor_ok && acceptor_ok {
        0
    } else if opt.flag.contains(crate::flags::MapFlags::SPLICE_FLANK) && (donor_ok || acceptor_ok) {
        opt.noncan / 2
    } else {
        opt.noncan
    }
}

fn revcomp_pair(pair: &mut [u8; 2]) {
    pair.reverse();
    for b in pair {
        if *b < 4 {
            *b = 3 - *b;
        }
    }
}

fn annotated_junction_strand(mi: &MmIdx, rid: u32, st: i32, en: i32) -> u8 {
    let Some(ref db) = mi.junc_db else {
        return 0;
    };
    let Some(juncs) = db.juncs.get(rid as usize) else {
        return 0;
    };
    for j in juncs {
        if j.st == st && j.en == en {
            return match j.strand {
                1 => 1,
                2 => 2,
                _ => 0,
            };
        }
        if j.st > st {
            break;
        }
    }
    0
}

fn infer_splice_strand(opt: &MapOpt, mi: &MmIdx, rid: u32, st: i32, len: i32, rev: bool) -> u8 {
    if opt.flag.contains(crate::flags::MapFlags::SPLICE_FOR)
        && !opt.flag.contains(crate::flags::MapFlags::SPLICE_REV)
    {
        return if rev { 2 } else { 1 };
    }
    if opt.flag.contains(crate::flags::MapFlags::SPLICE_REV)
        && !opt.flag.contains(crate::flags::MapFlags::SPLICE_FOR)
    {
        return if rev { 1 } else { 2 };
    }
    let mut donor = [4u8; 2];
    let mut acceptor = [4u8; 2];
    if len >= 2
        && mi.getseq(rid, st as u32, (st + 2) as u32, &mut donor) == 2
        && mi.getseq(rid, (st + len - 2) as u32, (st + len) as u32, &mut acceptor) == 2
    {
        // Interpret splice motifs in read traversal order, matching the
        // reverse-path normalization already used by splice_signal_penalty().
        if rev {
            revcomp_pair(&mut donor);
            revcomp_pair(&mut acceptor);
            std::mem::swap(&mut donor, &mut acceptor);
        }
        let plus = matches!(
            (donor[0], donor[1], acceptor[0], acceptor[1]),
            (2, 3, 0, 2) | (2, 1, 0, 2) | (0, 3, 0, 1)
        );
        let minus = matches!(
            (donor[0], donor[1], acceptor[0], acceptor[1]),
            (1, 3, 0, 1) | (1, 3, 2, 1) | (0, 1, 0, 3)
        );
        if plus {
            return if rev { 2 } else { 1 };
        }
        if minus {
            return if rev { 1 } else { 2 };
        }
    }
    0
}

/// Attempt inversion realignment between two split regions.
/// Matches mm_align1_inv() from align.c.
/// Returns an inversion AlignReg if successful.
///
/// # Parameters
/// * `opt` - mapping options (penalties, bandwidth, z-drop, thresholds)
/// * `mi` - reference index, used to fetch target subsequences
/// * `qlen` - full query length in bases
/// * `qseq_fwd` - 4-bit-encoded forward-strand query
/// * `qseq_rev` - 4-bit-encoded reverse-complement query
/// * `r1` - upstream alignment region (must have split bit 1 set)
/// * `r2` - downstream alignment region (must have split bit 2 set)
/// * `mat` - row-major scoring matrix indexed by 4-bit ACGTN
pub fn align1_inv(
    opt: &MapOpt,
    mi: &MmIdx,
    qlen: i32,
    qseq_fwd: &[u8],
    qseq_rev: &[u8],
    r1: &AlignReg,
    r2: &AlignReg,
    mat: &[i8],
) -> Option<AlignReg> {
    if r1.split & 1 == 0 || r2.split & 2 == 0 {
        return None;
    }
    if r1.parent != r1.id && r1.parent != crate::types::PARENT_TMP_PRI {
        return None;
    }
    if r2.parent != r2.id && r2.parent != crate::types::PARENT_TMP_PRI {
        return None;
    }
    if r1.rid != r2.rid || r1.rev != r2.rev {
        return None;
    }

    let ref_len = mi.seqs.get(usize::try_from(r1.rid).ok()?)?.len;
    let query_len = usize::try_from(qlen).ok()?;
    if qseq_fwd.len() != query_len
        || qseq_rev.len() != query_len
        || [r1, r2].iter().any(|r| {
            r.qs < 0
                || r.qs > r.qe
                || r.qe > qlen
                || r.rs < 0
                || r.rs > r.re
                || r.re as u32 > ref_len
        })
    {
        return None;
    }

    let ql = if r1.rev { r1.qs - r2.qe } else { r2.qs - r1.qe };
    let tl = r2.rs - r1.re;
    if ql <= 0 || ql < opt.min_chain_score || ql > opt.max_gap {
        return None;
    }
    if tl <= 0 || tl < opt.min_chain_score || tl > opt.max_gap {
        return None;
    }

    // Get reference and query subsequences
    let mut tseq = vec![0u8; tl as usize];
    if mi.getseq(r1.rid as u32, r1.re as u32, r2.rs as u32, &mut tseq) != tl {
        return None;
    }

    // Get reverse-complement query for the inversion gap
    let qseq_src = if r1.rev { qseq_fwd } else { qseq_rev };
    let q_start = if r1.rev {
        r2.qe as usize
    } else {
        (qlen - r2.qs) as usize
    };
    let q_end = q_start.checked_add(ql as usize)?;
    let qsub = qseq_src.get(q_start..q_end)?;

    // Reverse both for LL alignment
    let qsub_rev: Vec<u8> = qsub.iter().rev().copied().collect();
    let tseq_rev: Vec<u8> = tseq.iter().rev().copied().collect();

    // Quick score check with ksw_ll_i16
    let (score, q_off_rev, t_off_rev) =
        ksw2::try_ksw_ll_i16(&qsub_rev, &tseq_rev, 5, mat, opt.q, opt.e).ok()?;
    if score < opt.min_dp_max {
        return None;
    }

    // Convert reversed offsets back
    let q_off = ql - (q_off_rev + 1);
    let t_off = tl - (t_off_rev + 1);
    let q_align_start = q_start as i32 + q_off;
    let q_align_len = ql - q_off;
    let t_align_start = t_off;
    let t_align_len = tl - t_off;
    if q_align_start < 0 || q_align_len <= 0 || t_align_start < 0 || t_align_len <= 0 {
        return None;
    }
    let q_align_start = q_align_start as usize;
    let q_align_end = q_align_start + q_align_len as usize;
    let t_align_start = t_align_start as usize;
    let t_align_end = t_align_start + t_align_len as usize;
    if q_align_end > qseq_src.len() || t_align_end > tseq.len() {
        return None;
    }

    // Full extension alignment on the remaining portion. C allows q_off to be
    // negative here, effectively extending before the nominal inversion gap.
    let q_align = &qseq_src[q_align_start..q_align_end];
    let t_align = &tseq[t_align_start..t_align_end];
    let bw = (opt.bw as f32 * 1.5) as i32;
    let ez = do_align(
        opt,
        q_align,
        t_align,
        None,
        mat,
        bw,
        opt.zdrop,
        -1,
        KswFlags::EXTZ_ONLY,
        r1.rev,
        opt.flag,
    );
    if ez.cigar.is_empty() {
        return None;
    }

    let mut r_inv = AlignReg::default();
    r_inv.id = -1;
    r_inv.parent = crate::types::PARENT_UNSET;
    r_inv.inv = true;
    r_inv.rev = !r1.rev;
    r_inv.rid = r1.rid;
    r_inv.div = -1.0;
    if !r_inv.rev {
        r_inv.qs = r2.qe + q_off;
        r_inv.qe = r_inv.qs + ez.max_q + 1;
    } else {
        r_inv.qe = r2.qs - q_off;
        r_inv.qs = r_inv.qe - (ez.max_q + 1);
    }
    r_inv.rs = r1.re + t_off;
    r_inv.re = r_inv.rs + ez.max_t + 1;
    update_inversion_extra_like_c(&mut r_inv, ez.cigar, q_align, t_align, mat, opt, ez.max);
    Some(r_inv)
}

fn update_inversion_extra_like_c(
    r: &mut AlignReg,
    mut cigar: Vec<u32>,
    qseq: &[u8],
    tseq: &[u8],
    mat: &[i8],
    opt: &MapOpt,
    dp_score: i32,
) {
    let (q_shift, t_shift) = fix_cigar(&mut cigar, qseq, tseq);
    if t_shift > 0 {
        r.rs += t_shift;
    }
    if q_shift > 0 {
        if r.rev {
            r.qe -= q_shift;
        } else {
            r.qs += q_shift;
        }
    }

    let q_start = q_shift.max(0) as usize;
    let t_start = t_shift.max(0) as usize;
    let qseq = qseq.get(q_start..).unwrap_or(&[]);
    let tseq = tseq.get(t_start..).unwrap_or(&[]);
    let log_gap = !(opt
        .flag
        .intersects(crate::flags::MapFlags::SR | crate::flags::MapFlags::SR_RNA));
    let (mlen, blen, n_ambi, dp_max) =
        compute_cigar_stats(&cigar, qseq, tseq, mat, opt.q, opt.e, log_gap);
    if opt.flag.contains(crate::flags::MapFlags::EQX) {
        update_cigar_eqx(&mut cigar, qseq, tseq);
    }

    r.mlen = mlen;
    r.blen = blen;
    r.extra = Some(Box::new(AlignExtra {
        dp_score,
        dp_max,
        dp_max2: 0,
        dp_max0: dp_max,
        n_ambi,
        trans_strand: 0,
        cigar: Cigar(cigar),
    }));
}

/// Convert M operations to =/X based on actual base comparison.
/// Matches mm_update_cigar_eqx() from align.c.
fn update_cigar_eqx(cigar: &mut Vec<u32>, qseq: &[u8], tseq: &[u8]) {
    let mut n_eqx = 0usize;
    let mut n_m = 0usize;
    let mut q_off = 0usize;
    let mut t_off = 0usize;
    for &c in cigar.iter() {
        let op = c & 0xf;
        let mut len = (c >> 4) as usize;
        if op == 0 {
            while len > 0 {
                let mut l = 0usize;
                while l < len && qseq[q_off + l] == tseq[t_off + l] {
                    l += 1;
                }
                if l > 0 {
                    n_eqx += 1;
                    len -= l;
                    q_off += l;
                    t_off += l;
                }

                l = 0;
                while l < len && qseq[q_off + l] != tseq[t_off + l] {
                    l += 1;
                }
                if l > 0 {
                    n_eqx += 1;
                    len -= l;
                    q_off += l;
                    t_off += l;
                }
            }
            n_m += 1;
        } else if op == 1 {
            q_off += len;
        } else if op == 2 || op == 3 {
            t_off += len;
        }
    }

    if n_eqx == n_m {
        for c in cigar.iter_mut() {
            if (*c & 0xf) == 0 {
                *c = (*c & !0xf) | 7;
            }
        }
        return;
    }

    let mut new_cigar = Vec::new();
    q_off = 0;
    t_off = 0;
    for &c in cigar.iter() {
        let op = c & 0xf;
        let len = (c >> 4) as usize;
        if op == 0 {
            // M → split into runs of = and X
            let mut i = 0;
            while i < len {
                // Run of matches (=)
                let mut n_eq = 0;
                while i + n_eq < len
                    && q_off + i + n_eq < qseq.len()
                    && t_off + i + n_eq < tseq.len()
                    && qseq[q_off + i + n_eq] == tseq[t_off + i + n_eq]
                {
                    n_eq += 1;
                }
                if n_eq > 0 {
                    append_cigar(&mut new_cigar, &[((n_eq as u32) << 4) | 7]); // =
                    i += n_eq;
                }
                // Run of mismatches (X)
                let mut n_x = 0;
                while i + n_x < len
                    && q_off + i + n_x < qseq.len()
                    && t_off + i + n_x < tseq.len()
                    && qseq[q_off + i + n_x] != tseq[t_off + i + n_x]
                {
                    n_x += 1;
                }
                if n_x > 0 {
                    append_cigar(&mut new_cigar, &[((n_x as u32) << 4) | 8]); // X
                    i += n_x;
                }
                if n_eq == 0 && n_x == 0 {
                    break;
                } // safety
            }
            q_off += len;
            t_off += len;
        } else {
            append_cigar(&mut new_cigar, &[c]);
            match op {
                1 => q_off += len,     // I
                2 | 3 => t_off += len, // D or N
                _ => {
                    q_off += len;
                    t_off += len;
                }
            }
        }
    }
    *cigar = new_cigar;
}

/// Compute match/block lengths from CIGAR and sequences.
fn compute_cigar_stats(
    cigar: &[u32],
    qseq: &[u8],
    tseq: &[u8],
    mat: &[i8],
    q_pen: i32,
    e_pen: i32,
    log_gap: bool,
) -> (i32, i32, u32, i32) {
    let mut mlen = 0i32;
    let mut blen = 0i32;
    let mut n_ambi = 0u32;
    let mut score_cur = 0.0f64;
    let mut dp_max = 0.0f64;
    let mut q_off = 0usize;
    let mut t_off = 0usize;
    for &c in cigar {
        let op = c & 0xf;
        let len = (c >> 4) as usize;
        match op {
            0 | 7 | 8 => {
                let safe_len = len
                    .min(qseq.len().saturating_sub(q_off))
                    .min(tseq.len().saturating_sub(t_off));
                for l in 0..safe_len {
                    // SAFETY: l < safe_len ensures q_off+l < qseq.len() and t_off+l < tseq.len()
                    let (qb, tb) = unsafe {
                        (
                            *qseq.get_unchecked(q_off + l),
                            *tseq.get_unchecked(t_off + l),
                        )
                    };
                    if qb > 3 || tb > 3 {
                        n_ambi += 1;
                    } else {
                        blen += 1;
                        if qb == tb {
                            mlen += 1;
                        }
                    }
                    // SAFETY: tb < 5, qb < 5 (encoded bases), so tb*5+qb < 25 <= mat.len()
                    score_cur +=
                        unsafe { *mat.get_unchecked(tb as usize * 5 + qb as usize) } as f64;
                    if score_cur < 0.0 {
                        score_cur = 0.0;
                    }
                    if score_cur > dp_max {
                        dp_max = score_cur;
                    }
                }
                q_off += len;
                t_off += len;
            }
            1 => {
                let safe_len = len.min(qseq.len().saturating_sub(q_off));
                let mut ambi = 0usize;
                for l in 0..safe_len {
                    if unsafe { *qseq.get_unchecked(q_off + l) } > 3 {
                        ambi += 1;
                    }
                }
                n_ambi += ambi as u32;
                blen += (safe_len - ambi) as i32;
                score_cur -= if log_gap {
                    q_pen as f64 + e_pen as f64 * crate::chain::mg_log2(1.0 + len as f32) as f64
                } else {
                    (q_pen + e_pen) as f64
                };
                if score_cur < 0.0 {
                    score_cur = 0.0;
                }
                q_off += len;
            }
            2 => {
                let safe_len = len.min(tseq.len().saturating_sub(t_off));
                let mut ambi = 0usize;
                for l in 0..safe_len {
                    if unsafe { *tseq.get_unchecked(t_off + l) } > 3 {
                        ambi += 1;
                    }
                }
                n_ambi += ambi as u32;
                blen += (safe_len - ambi) as i32;
                score_cur -= if log_gap {
                    q_pen as f64 + e_pen as f64 * crate::chain::mg_log2(1.0 + len as f32) as f64
                } else {
                    (q_pen + e_pen) as f64
                };
                if score_cur < 0.0 {
                    score_cur = 0.0;
                }
                t_off += len;
            }
            3 => {
                t_off += len;
            } // N_SKIP
            _ => {
                q_off += len;
                t_off += len;
            }
        }
    }
    (mlen, blen, n_ambi, (dp_max + 0.499) as i32)
}

/// Check a caller-supplied chain before compacting anchors or draining regions.
/// On a validation error both mutable inputs are unchanged. This scans the
/// index once and expects nonoverlapping chains as produced by `gen_regs`.
pub fn try_align_skeleton(
    opt: &MapOpt,
    mi: &MmIdx,
    qlen: i32,
    qstr: &[u8],
    regs: &mut Vec<AlignReg>,
    a: &mut [Mm128],
) -> Result<(), crate::map::MapError> {
    use crate::flags::{IdxFlags, MapFlags};
    use crate::map::MapError;

    if usize::try_from(qlen).ok() != Some(qstr.len()) {
        return Err(MapError::Query("query length does not match query slice"));
    }
    if mi.flag.contains(IdxFlags::NO_SEQ) {
        return Err(MapError::Index(
            "skeleton alignment requires packed reference bases",
        ));
    }
    crate::map::CheckedMapper::new(mi, opt)?.check_lengths(&[qstr])?;

    // Compaction visits chains in source order. Disjoint spans imply that
    // every destination fits and cannot overwrite an unread source.
    let mut ordered: Vec<_> = regs.iter().collect();
    ordered.sort_unstable_by_key(|r| r.as_);
    let mut end = 0;
    for r in ordered {
        if r.as_ < end || r.cnt <= 0 {
            return Err(MapError::Chain("invalid or overlapping anchor spans"));
        }
        if r.extra.is_some() || r.score < 0 || r.mlen < 0 || r.blen < 0 {
            return Err(MapError::Chain(
                "expected unaligned chains with nonnegative lengths and scores",
            ));
        }
        end = r
            .as_
            .checked_add(r.cnt)
            .ok_or(MapError::Chain("anchor range overflow"))?;
        let anchors = a
            .get(r.as_ as usize..end as usize)
            .ok_or(MapError::Chain("missing anchors"))?;
        let seq = mi
            .seqs
            .get(r.rid as usize)
            .ok_or(MapError::Chain("invalid reference ID"))?;
        if r.rs < 0
            || r.rs >= r.re
            || r.re > seq.len as i32
            || r.qs < 0
            || r.qs >= r.qe
            || r.qe > qlen
        {
            return Err(MapError::Chain("region outside reference or query"));
        }
        let (qs, qe) = if r.rev && !opt.flag.contains(MapFlags::QSTRAND) {
            (qlen - r.qe, qlen - r.qs)
        } else {
            (r.qs, r.qe)
        };
        let mut prev = (-1, -1);
        for anchor in anchors {
            let x = anchor.x as i32;
            let y = anchor.y as i32;
            let span = ((anchor.y >> 32) & 0xff) as i32;
            if ((anchor.x << 1) >> 33) as i32 != r.rid
                || (anchor.x >> 63 != 0) != r.rev
                || !(r.rs..r.re).contains(&x)
                || !(qs..qe).contains(&y)
                || x <= prev.0
                || y <= prev.1
                || span == 0
                || span > y + 1
                || (!mi.flag.contains(IdxFlags::HPC) && span > x + 1)
            {
                return Err(MapError::Chain("inconsistent anchor coordinates or span"));
            }
            prev = (x, y);
        }
        // As in hit::reg_set_coor, the first span can extend left of
        // reference position zero for homopolymer-compressed seeds.
        let span = ((anchors[0].y >> 32) & 0xff) as i32;
        if (anchors[0].x as i32 + 1 - span).max(0) != r.rs
            || anchors[0].y as i32 + 1 - span != qs
            || prev != (r.re - 1, qe - 1)
        {
            return Err(MapError::Chain(
                "chain endpoints do not match the supplied region",
            ));
        }
    }
    align_skeleton(opt, mi, qlen, qstr, regs, a);
    Ok(())
}

/// Perform DP alignment for all regions, filling CIGAR and extra fields.
///
/// Simplified version of mm_align_skeleton() from align.c.
/// If `qlen` does not match the length of `qstr`, the regions and anchors are left unchanged.
/// Otherwise requires valid options, references and disjoint chain spans.
/// Use [`try_align_skeleton`] after editing the index, chains or options.
///
/// # Parameters
/// * `opt` - mapping options (penalties, bandwidth, splice/flags, thresholds)
/// * `mi` - reference index, used to fetch target subsequences
/// * `qlen` - full query length in bases
/// * `qstr` - ASCII query sequence (encoded internally via `SEQ_NT4_TABLE`)
/// * `regs` - input chains / output aligned regions; drained and refilled in place
/// * `a` - anchor array referenced by `regs[i].as_` ranges; compacted in place via mm_squeeze_a
pub fn align_skeleton(
    opt: &MapOpt,
    mi: &MmIdx,
    qlen: i32,
    qstr: &[u8], // ASCII query
    regs: &mut Vec<AlignReg>,
    a: &mut [Mm128],
) {
    if regs.is_empty() || usize::try_from(qlen).ok() != Some(qstr.len()) {
        return;
    }

    // Cross-language parity probe (start). Captures the alignment inputs —
    // option flags, query sequence, anchor array, and the pre-alignment reg
    // state from chaining. Finalized at the function's single exit below.
    // Mirrors the TH_CALL probe wrapping mm_align_skeleton in
    // minimap2/align.c; canonical encoding must be kept identical on both
    // sides (per-element u64 pushes, not bulk bytes).
    // Anchor array `a` is intentionally NOT hashed here: the C-side
    // `mm_align_skeleton` receives `a` without a length — length is derived
    // later from per-region (as, cnt) fields after mm_squeeze_a. Hashing the
    // Rust-known `a.len()` would desynchronize the two probes. The
    // per-region `as_` / `cnt` inputs already expose the relevant offsets
    // into `a`.
    #[cfg(feature = "tracehash")]
    let mut th = {
        let mut th = tracehash::th_call!("mm_align_skeleton");
        th.input_u64(opt.flag.bits() as u64);
        th.input_i64(qlen as i64);
        th.input_u64(qstr.len() as u64);
        for &b in qstr {
            th.input_u64(b as u64);
        }
        th.input_u64(regs.len() as u64);
        for r in regs.iter() {
            th.input_i64(r.id as i64);
            th.input_i64(r.cnt as i64);
            th.input_i64(r.rid as i64);
            th.input_i64(r.score as i64);
            th.input_i64(r.qs as i64);
            th.input_i64(r.qe as i64);
            th.input_i64(r.rs as i64);
            th.input_i64(r.re as i64);
            th.input_i64(r.as_ as i64);
            th.input_i64(r.rev as i64);
        }
        th
    };

    // Encode query (forward and reverse complement) using thread-local buffers
    let mut qseq_fwd = ALIGN_QSEQ_FWD.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let mut qseq_rev = ALIGN_QSEQ_REV.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let ql = qstr.len();
    qseq_fwd.clear();
    qseq_fwd.resize(ql, 0);
    qseq_rev.clear();
    qseq_rev.resize(ql, 0);
    for ((&base, fwd), rev) in qstr
        .iter()
        .zip(&mut qseq_fwd)
        .zip(qseq_rev.iter_mut().rev())
    {
        let c = SEQ_NT4_TABLE[base as usize];
        *fwd = c;
        *rev = if c < 4 { 3 - c } else { 4 };
    }

    // Generate scoring matrix
    let mut mat = Vec::new();
    if opt.transition != 0 && opt.b != opt.transition {
        score::gen_ts_mat(5, &mut mat, opt.a, opt.b, opt.transition, opt.sc_ambi);
    } else {
        score::gen_simple_mat(5, &mut mat, opt.a, opt.b, opt.sc_ambi);
    }

    // Match C's mm_squeeze_a (hit.c:347-365): compact anchors referenced by
    // regions to the front of `a`, visiting regions in ascending `as` order
    // (not regs[] order) so lower-`as` regions settle first. Critical: without
    // sorting by `as` first, later regions overwrite anchors before earlier
    // regions have been copied.
    let n_a = {
        let n = regs.len();
        let mut aux: Vec<(i32, usize)> = (0..n).map(|i| (regs[i].as_, i)).collect();
        aux.sort_by_key(|&(a_, _)| a_);
        let mut as_cur: i32 = 0;
        for (_, i) in aux {
            let src = regs[i].as_ as usize;
            let cnt = regs[i].cnt as usize;
            if regs[i].as_ != as_cur && cnt > 0 {
                a.copy_within(src..src + cnt, as_cur as usize);
            }
            regs[i].as_ = as_cur;
            as_cur += cnt as i32;
        }
        as_cur as usize
    };

    // Align each region, collecting any split regions.
    let mut work: Vec<AlignReg> = regs.drain(..).collect();
    let mut new_regs: Vec<AlignReg> = Vec::new();
    let mut wi = 0;
    while wi < work.len() {
        let mut r = work[wi].clone();
        let splits = if opt.flag.contains(crate::flags::MapFlags::SPLICE)
            && opt.flag.contains(crate::flags::MapFlags::SPLICE_FOR)
            && opt.flag.contains(crate::flags::MapFlags::SPLICE_REV)
        {
            let mut r_for = r.clone();
            let splits_for = align1(
                opt,
                mi,
                qlen,
                &qseq_fwd,
                &qseq_rev,
                &mut r_for,
                &mut a[..n_a],
                &mat,
                crate::flags::MapFlags::SPLICE_FOR,
            );
            let skip_rev = should_skip_rev_sr_rna(opt, qlen, &r, &r_for);
            let (mut chosen, chosen_splits, trans_strand) = if skip_rev {
                (r_for, splits_for, 0u8)
            } else {
                let mut r_rev = r.clone();
                let splits_rev = align1(
                    opt,
                    mi,
                    qlen,
                    &qseq_fwd,
                    &qseq_rev,
                    &mut r_rev,
                    &mut a[..n_a],
                    &mat,
                    crate::flags::MapFlags::SPLICE_REV,
                );
                let dp_for = r_for.extra.as_ref().map(|p| p.dp_score).unwrap_or(i32::MIN);
                let dp_rev = r_rev.extra.as_ref().map(|p| p.dp_score).unwrap_or(i32::MIN);
                if dp_for > dp_rev {
                    (r_for, splits_for, 1u8)
                } else if dp_for < dp_rev {
                    (r_rev, splits_rev, 2u8)
                } else if (qlen + dp_for) & 1 == 0 {
                    (r_for, splits_for, 3u8)
                } else {
                    (r_rev, splits_rev, 3u8)
                }
            };
            if let Some(extra) = chosen.extra.as_mut() {
                // Match C align.c:1124 — `r->p->trans_strand = trans_strand;`
                // unconditional assignment from the score-derived winner.
                extra.trans_strand = trans_strand;
                apply_splice_trans_strand_dp_adjust(extra, chosen.is_spliced, trans_strand, opt);
            }
            r = chosen;
            chosen_splits
        } else {
            let splice_strand = if opt.flag.contains(crate::flags::MapFlags::SPLICE) {
                opt.flag & (crate::flags::MapFlags::SPLICE_FOR | crate::flags::MapFlags::SPLICE_REV)
            } else {
                crate::flags::MapFlags::empty()
            };
            let splits = align1(
                opt,
                mi,
                qlen,
                &qseq_fwd,
                &qseq_rev,
                &mut r,
                &mut a[..n_a],
                &mat,
                splice_strand,
            );
            if opt.flag.contains(crate::flags::MapFlags::SPLICE) {
                if let Some(extra) = r.extra.as_mut() {
                    extra.trans_strand = if opt.flag.contains(crate::flags::MapFlags::SPLICE_FOR) {
                        1
                    } else {
                        2
                    };
                }
            }
            splits
        };
        new_regs.push(r);
        // Insert splits right after current position so they're processed next
        for (j, sr) in splits.into_iter().enumerate() {
            work.insert(wi + 1 + j, sr);
        }
        wi += 1;
    }

    // Try inversion realignment between consecutive split regions
    if !(opt.flag.contains(crate::flags::MapFlags::NO_INV)) {
        let mut inv_regs: Vec<AlignReg> = Vec::new();
        for i in 1..new_regs.len() {
            if new_regs[i].split_inv {
                if let Some(inv) = align1_inv(
                    opt,
                    mi,
                    qlen,
                    &qseq_fwd,
                    &qseq_rev,
                    &new_regs[i - 1],
                    &new_regs[i],
                    &mat,
                ) {
                    inv_regs.push(inv);
                }
            }
        }
        new_regs.extend(inv_regs);
    }
    *regs = new_regs;

    // Filter and sort
    crate::hit::filter_regs(opt, qlen, regs);
    // Recalibrate dp_max for non-splice long reads based on divergence.
    if !(opt.flag.intersects(
        crate::flags::MapFlags::SR
            | crate::flags::MapFlags::SR_RNA
            | crate::flags::MapFlags::ALL_CHAINS,
    )) && opt.split_prefix.is_none()
        && qlen >= opt.rank_min_len
    {
        crate::hit::update_dp_max(qlen, regs, opt.rank_frac, opt.a, opt.b);
        crate::hit::filter_regs(opt, qlen, regs);
    }
    crate::hit::hit_sort(regs, opt.alt_drop);

    // Cross-language parity probe (end). Emits the post-alignment reg state
    // including CIGAR bytes. Matches the TH_FINISH probe at the tail of
    // mm_align_skeleton in minimap2/align.c.
    #[cfg(feature = "tracehash")]
    {
        th.output_u64(regs.len() as u64);
        for r in regs.iter() {
            th.output_i64(r.id as i64);
            th.output_i64(r.cnt as i64);
            th.output_i64(r.rid as i64);
            th.output_i64(r.score as i64);
            th.output_i64(r.qs as i64);
            th.output_i64(r.qe as i64);
            th.output_i64(r.rs as i64);
            th.output_i64(r.re as i64);
            th.output_i64(r.parent as i64);
            th.output_i64(r.subsc as i64);
            th.output_i64(r.mlen as i64);
            th.output_i64(r.blen as i64);
            th.output_i64(r.mapq as i64);
            th.output_i64(r.rev as i64);
            th.output_i64(r.split as i64);
            match &r.extra {
                Some(e) => {
                    th.output_i64(1);
                    th.output_i64(e.dp_score as i64);
                    th.output_i64(e.dp_max as i64);
                    th.output_i64(e.dp_max2 as i64);
                    th.output_i64(e.dp_max0 as i64);
                    th.output_u64(e.trans_strand as u64);
                    th.output_u64(e.cigar.0.len() as u64);
                    for &op in &e.cigar.0 {
                        th.output_u64(op as u64);
                    }
                }
                None => {
                    th.output_i64(0);
                }
            }
        }
        th.finish();
    }

    // Return thread-local buffers
    ALIGN_QSEQ_FWD.with(|c| *c.borrow_mut() = qseq_fwd);
    ALIGN_QSEQ_REV.with(|c| *c.borrow_mut() = qseq_rev);
}

#[inline]
fn should_skip_rev_sr_rna(
    opt: &MapOpt,
    qlen: i32,
    original: &AlignReg,
    forward: &AlignReg,
) -> bool {
    opt.flag.contains(crate::flags::MapFlags::SR_RNA)
        && original.qe - original.qs == original.re - original.rs
        && forward.qe - forward.qs == forward.re - forward.rs
        && forward.qs == 0
        && forward.qe == qlen
}

#[inline]
fn apply_splice_trans_strand_dp_adjust(
    extra: &mut AlignExtra,
    is_spliced: bool,
    trans_strand: u8,
    opt: &MapOpt,
) {
    if !is_spliced {
        return;
    }
    if trans_strand == 1 || trans_strand == 2 {
        extra.dp_max += (opt.a + opt.b) + ((opt.a + opt.b) >> 1);
    } else if trans_strand == 3 {
        extra.dp_max -= opt.a + opt.b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use score::gen_simple_mat;

    #[test]
    fn align_skeleton_leaves_inputs_unchanged_when_query_length_mismatches() {
        let mi = MmIdx::new(1, 1, 0, crate::flags::IdxFlags::empty());
        let anchors = [Mm128::new(1, 2), Mm128::new(3, 4)];
        for qlen in [-1, 0, 2] {
            let mut work = anchors;
            let mut regs = vec![AlignReg {
                as_: 1,
                cnt: 1,
                ..AlignReg::default()
            }];
            align_skeleton(&MapOpt::default(), &mi, qlen, b"A", &mut regs, &mut work);
            assert_eq!(regs.len(), 1);
            assert_eq!(regs[0].as_, 1);
            assert_eq!(regs[0].cnt, 1);
            assert_eq!(work, anchors);
        }
    }

    #[test]
    fn test_align_pair() {
        let mut mat = Vec::new();
        gen_simple_mat(5, &mut mat, 2, 4, 1);
        let query = [0u8, 1, 2, 3, 0, 1, 2, 3];
        let target = [0u8, 1, 2, 3, 0, 1, 2, 3];
        let ez = align_pair(
            &query,
            &target,
            5,
            &mat,
            4,
            2,
            -1,
            400,
            0,
            KswFlags::empty(),
        );
        // CIGAR must be correct; score may differ between SIMD/scalar implementations
        assert_eq!(cigar_to_string(&ez.cigar), "8M");
    }

    #[test]
    fn test_align_pair_dual() {
        let mut mat = Vec::new();
        gen_simple_mat(5, &mut mat, 2, 4, 1);
        let query = [0u8, 1, 2, 3, 0, 1, 2, 3];
        let target = [0u8, 1, 2, 3, 0, 1, 2, 3];
        let ez = align_pair_dual(
            &query,
            &target,
            5,
            &mat,
            4,
            2,
            24,
            1,
            -1,
            400,
            0,
            KswFlags::empty(),
        );
        assert_eq!(ez.score, 16);
    }

    #[test]
    fn test_do_align_transition_uses_generic_scoring() {
        let mut mat = Vec::new();
        score::gen_ts_mat(5, &mut mat, 2, 4, 1, 1);
        let mut opt = MapOpt::default();
        opt.a = 2;
        opt.b = 4;
        opt.transition = 1;
        opt.sc_ambi = 1;
        opt.q = 4;
        opt.e = 2;
        opt.q2 = 4;
        opt.e2 = 2;

        let query = [0u8, 2, 0, 2];
        let target = [0u8, 0, 0, 0];
        let generic = do_align(
            &opt,
            &query,
            &target,
            None,
            &mat,
            -1,
            400,
            0,
            KswFlags::EXTZ_ONLY,
            false,
            crate::flags::MapFlags::empty(),
        );
        // The scalar path always reads the supplied matrix. Give the
        // control a uniform mismatch penalty on every architecture.
        let mut simple = Vec::new();
        gen_simple_mat(5, &mut simple, opt.a, opt.b, opt.sc_ambi);
        let control = align_pair(
            &query,
            &target,
            5,
            &simple,
            opt.q as i8,
            opt.e as i8,
            -1,
            400,
            0,
            KswFlags::EXTZ_ONLY,
        );

        // Extension-only runs report the best score in max. The scalar
        // path leaves score unset. The best prefixes score 2 - 1 + 2 and 2.
        assert_eq!(generic.max, 3);
        assert_eq!(control.max, 2);
    }

    #[test]
    fn test_cigar_to_string() {
        let cigar = vec![
            (10u32 << 4) | 0, // 10M
            (2u32 << 4) | 1,  // 2I
            (5u32 << 4) | 0,  // 5M
        ];
        assert_eq!(cigar_to_string(&cigar), "10M2I5M");
    }

    #[test]
    fn test_qstrand_alignment_uses_forward_query_and_revcomp_target() {
        let mi =
            MmIdx::build_from_str(3, 2, false, 14, &[b"AAACCC" as &[u8]], Some(&["chr1"])).unwrap();
        let mut opt = MapOpt::default();
        let mut buf = vec![0u8; 6];

        fill_tseq_for_alignment(&opt, &mi, true, 0, 0, 6, &mut buf);
        assert_eq!(buf, vec![0, 0, 0, 1, 1, 1]);

        opt.flag |= crate::flags::MapFlags::QSTRAND;
        fill_tseq_for_alignment(&opt, &mi, true, 0, 0, 6, &mut buf);
        assert_eq!(buf, vec![2, 2, 2, 3, 3, 3]);

        let qseq_fwd = [2u8, 2, 2, 3, 3, 3];
        let qseq_rev = [0u8; 6];
        assert_eq!(
            qseq_for_alignment(&opt, true, &qseq_fwd, &qseq_rev),
            &qseq_fwd
        );
    }

    #[test]
    fn test_seed_ext_score_honors_qstrand_reference_orientation() {
        let mi =
            MmIdx::build_from_str(3, 2, false, 14, &[b"AAACCC" as &[u8]], Some(&["chr1"])).unwrap();
        let mut opt = MapOpt::default();
        opt.flag |= crate::flags::MapFlags::QSTRAND;
        opt.anchor_ext_len = 0;
        let mut mat = Vec::new();
        gen_simple_mat(5, &mut mat, 2, 4, 1);
        let qseq_fwd = [2u8, 2, 2, 3, 3, 3];
        let qseq_rev = [4u8; 6];
        let anchor = Mm128::new((1u64 << 63) | 5, (6u64 << 32) | 5);

        assert_eq!(
            seed_ext_score(&opt, &mi, &mat, 6, &qseq_fwd, &qseq_rev, &anchor),
            12
        );
    }

    #[test]
    fn test_qstrand_final_query_interval_stays_forward_on_rev_alignment() {
        let mut opt = MapOpt::default();

        assert_eq!(final_query_interval(&opt, true, 100, 10, 25), (65, 90));

        opt.flag |= crate::flags::MapFlags::QSTRAND;
        assert_eq!(final_query_interval(&opt, true, 100, 10, 25), (10, 35));
    }

    #[test]
    fn test_splice_no_strand_does_not_force_forward_ksw_flag() {
        let mut opt = MapOpt::default();
        opt.flag |= crate::flags::MapFlags::SPLICE;

        let flags = splice_ksw_flags(
            KswFlags::APPROX_MAX,
            false,
            crate::flags::MapFlags::empty(),
            &opt,
        );

        assert!(flags.contains(KswFlags::APPROX_MAX));
        assert!(flags.contains(KswFlags::SPLICE_CMPLX));
        assert!(!flags.intersects(KswFlags::SPLICE_FOR | KswFlags::SPLICE_REV));
    }

    #[test]
    fn test_splice_direction_flags_flip_on_reverse_alignment() {
        let mut opt = MapOpt::default();
        opt.flag |= crate::flags::MapFlags::SPLICE | crate::flags::MapFlags::SPLICE_OLD;

        let flags = splice_ksw_flags(
            KswFlags::empty(),
            true,
            crate::flags::MapFlags::SPLICE_FOR,
            &opt,
        );

        assert!(flags.contains(KswFlags::SPLICE_REV));
        assert!(!flags.contains(KswFlags::SPLICE_FOR));
        assert!(!flags.contains(KswFlags::SPLICE_CMPLX));
    }

    #[test]
    fn test_qstrand_rev_fix_cigar_query_shift_trims_query_end() {
        let mut opt = MapOpt::default();
        opt.flag |= crate::flags::MapFlags::QSTRAND;
        let mut qs1 = 10;
        let mut qe1 = 17;
        let mut rs1 = 20;

        apply_fix_cigar_shifts(&opt, true, 2, 3, &mut qs1, &mut qe1, &mut rs1);

        assert_eq!(qs1, 10);
        assert_eq!(qe1, 15);
        assert_eq!(rs1, 23);
    }

    #[test]
    fn test_inversion_extra_fixup_trims_leading_insert_like_c() {
        let mut mat = Vec::new();
        gen_simple_mat(5, &mut mat, 2, 4, 1);
        let opt = MapOpt::default();
        let qseq = [3u8, 3, 0, 1, 2, 3];
        let tseq = [0u8, 1, 2, 3];
        let cigar = vec![(2u32 << 4) | 1, 4u32 << 4];

        let mut fwd = AlignReg {
            qs: 10,
            qe: 16,
            rs: 20,
            re: 24,
            ..Default::default()
        };
        update_inversion_extra_like_c(&mut fwd, cigar.clone(), &qseq, &tseq, &mat, &opt, 8);
        assert_eq!((fwd.qs, fwd.qe, fwd.rs, fwd.re), (12, 16, 20, 24));
        assert_eq!(cigar_to_string(&fwd.extra.as_ref().unwrap().cigar.0), "4M");
        assert_eq!((fwd.mlen, fwd.blen), (4, 4));

        let mut rev = AlignReg {
            rev: true,
            qs: 10,
            qe: 16,
            rs: 20,
            re: 24,
            ..Default::default()
        };
        update_inversion_extra_like_c(&mut rev, cigar, &qseq, &tseq, &mat, &opt, 8);
        assert_eq!((rev.qs, rev.qe, rev.rs, rev.re), (10, 14, 20, 24));
        assert_eq!(cigar_to_string(&rev.extra.as_ref().unwrap().cigar.0), "4M");
    }

    #[test]
    fn test_inversion_extra_fixup_trims_leading_deletion_like_c() {
        let mut mat = Vec::new();
        gen_simple_mat(5, &mut mat, 2, 4, 1);
        let opt = MapOpt::default();
        let qseq = [0u8, 1, 2, 3];
        let tseq = [3u8, 3, 0, 1, 2, 3];
        let cigar = vec![(2u32 << 4) | 2, 4u32 << 4];

        let mut r = AlignReg {
            qs: 10,
            qe: 14,
            rs: 20,
            re: 26,
            ..Default::default()
        };
        update_inversion_extra_like_c(&mut r, cigar, &qseq, &tseq, &mat, &opt, 8);

        assert_eq!((r.qs, r.qe, r.rs, r.re), (10, 14, 22, 26));
        assert_eq!(cigar_to_string(&r.extra.as_ref().unwrap().cigar.0), "4M");
        assert_eq!((r.mlen, r.blen), (4, 4));
    }

    #[test]
    fn test_update_cigar_eqx() {
        let qseq = [0u8, 1, 2, 3, 0, 0, 2, 3]; // ACGTAAGTGT
        let tseq = [0u8, 1, 2, 3, 0, 1, 2, 3]; // ACGTACGT
        let mut cigar = vec![(8u32 << 4) | 0]; // 8M
        update_cigar_eqx(&mut cigar, &qseq, &tseq);
        // Should be 5=1X2= (positions 5 differs: 0 vs 1)
        let s = cigar_to_string(&cigar);
        assert!(
            s.contains('=') && s.contains('X'),
            "EQX CIGAR should contain = and X, got: {}",
            s
        );
    }

    #[test]
    fn test_update_cigar_eqx_preserves_in_place_match_boundaries() {
        let qseq = [0u8, 1, 2, 3, 0];
        let tseq = [0u8, 1, 2, 3, 0];
        let mut cigar = vec![2u32 << 4, 3u32 << 4];

        update_cigar_eqx(&mut cigar, &qseq, &tseq);

        assert_eq!(cigar, vec![(2u32 << 4) | 7, (3u32 << 4) | 7]);
    }

    #[test]
    fn test_annotate_splice_cigar_keeps_unannotated_deletion() {
        // C minimap2 does not signal-infer post-DP — splice detection is
        // entirely a DP-time decision (state 3 → N). Without an annotated
        // junction (BED), even a canonical-looking GT-AG region must stay
        // as a deletion. This reverses an earlier Rust-only behavior that
        // produced spurious N-skips on yeast reads.
        let mi = MmIdx::build_from_str(
            5,
            3,
            false,
            14,
            &[b"ACGTGTAAAAAGACGT" as &[u8]],
            Some(&["chr1"]),
        )
        .unwrap();
        let mut opt = MapOpt::default();
        opt.flag |= crate::flags::MapFlags::SPLICE
            | crate::flags::MapFlags::SPLICE_FOR
            | crate::flags::MapFlags::SPLICE_REV;
        let mut cigar = vec![(4u32 << 4), (8u32 << 4) | 2, (4u32 << 4)];

        let (is_spliced, _trans_strand, _) =
            annotate_splice_cigar(&opt, &mi, 0, 0, &mut cigar, false);

        assert!(!is_spliced);
        assert_eq!(cigar_to_string(&cigar), "4M8D4M");
    }

    #[test]
    fn test_annotate_splice_cigar_keeps_noncanonical_deletion() {
        let mi = MmIdx::build_from_str(
            5,
            3,
            false,
            14,
            &[b"ACGTAAAAAAAAACGT" as &[u8]],
            Some(&["chr1"]),
        )
        .unwrap();
        let mut opt = MapOpt::default();
        opt.flag |= crate::flags::MapFlags::SPLICE
            | crate::flags::MapFlags::SPLICE_FOR
            | crate::flags::MapFlags::SPLICE_REV;
        opt.noncan = 9;
        let mut cigar = vec![(4u32 << 4), (8u32 << 4) | 2, (4u32 << 4)];

        let (is_spliced, trans_strand, bonus) =
            annotate_splice_cigar(&opt, &mi, 0, 0, &mut cigar, false);

        assert!(!is_spliced);
        assert_eq!(trans_strand, 0);
        assert_eq!(bonus, 0);
        assert_eq!(cigar_to_string(&cigar), "4M8D4M");
    }

    #[test]
    fn test_infer_splice_strand_normalizes_rev_orientation() {
        let mi = MmIdx::build_from_str(
            5,
            3,
            false,
            14,
            &[b"AAAAGCTTTTAGAAAA" as &[u8]],
            Some(&["chr1"]),
        )
        .unwrap();
        let mut opt = MapOpt::default();
        opt.flag |= crate::flags::MapFlags::SPLICE
            | crate::flags::MapFlags::SPLICE_FOR
            | crate::flags::MapFlags::SPLICE_REV;

        // Genomic left->right motif is GC-AG. For a reverse-aligned read this
        // should be normalized to CT-GC and classified as transcript-same
        // (`ts:A:+`, encoded as 1) rather than the opposite strand.
        assert_eq!(infer_splice_strand(&opt, &mi, 0, 4, 8, true), 1);
    }

    #[test]
    fn test_simd_dispatch() {
        let mut mat = Vec::new();
        gen_simple_mat(5, &mut mat, 2, 4, 1);
        let query = [0u8, 1, 2, 3, 0, 1, 2, 3];
        let target = [0u8, 1, 2, 3, 0, 1, 2, 3];
        let ez = ksw2_simd::ksw_extz2_dispatch(
            &query,
            &target,
            5,
            &mat,
            4,
            2,
            -1,
            400,
            0,
            KswFlags::empty(),
        );
        assert_eq!(crate::align::cigar_to_string(&ez.cigar), "8M");
    }

    #[test]
    fn test_should_skip_rev_sr_rna_matches_c_guard() {
        let mut opt = MapOpt::default();
        opt.flag |= crate::flags::MapFlags::SR_RNA;

        let original = AlignReg {
            qs: 10,
            qe: 110,
            rs: 20,
            re: 120,
            ..Default::default()
        };
        let forward = AlignReg {
            qs: 0,
            qe: 150,
            rs: 500,
            re: 650,
            ..Default::default()
        };
        assert!(should_skip_rev_sr_rna(&opt, 150, &original, &forward));

        let mut not_full = forward.clone();
        not_full.qe = 149;
        assert!(!should_skip_rev_sr_rna(&opt, 150, &original, &not_full));

        let mut not_ungapped = original.clone();
        not_ungapped.re = 121;
        assert!(!should_skip_rev_sr_rna(&opt, 150, &not_ungapped, &forward));

        let no_sr_rna = MapOpt::default();
        assert!(!should_skip_rev_sr_rna(
            &no_sr_rna, 150, &original, &forward
        ));
    }

    #[test]
    fn test_spliced_dp_adjust_leaves_trans_strand_zero_unchanged() {
        let mut opt = MapOpt::default();
        opt.a = 2;
        opt.b = 4;

        let mut unknown = AlignExtra {
            dp_max: 100,
            ..Default::default()
        };
        apply_splice_trans_strand_dp_adjust(&mut unknown, true, 0, &opt);
        assert_eq!(unknown.dp_max, 100);

        let mut forward = AlignExtra {
            dp_max: 100,
            ..Default::default()
        };
        apply_splice_trans_strand_dp_adjust(&mut forward, true, 1, &opt);
        assert_eq!(forward.dp_max, 109);

        let mut reverse = AlignExtra {
            dp_max: 100,
            ..Default::default()
        };
        apply_splice_trans_strand_dp_adjust(&mut reverse, true, 2, &opt);
        assert_eq!(reverse.dp_max, 109);

        let mut ambiguous = AlignExtra {
            dp_max: 100,
            ..Default::default()
        };
        apply_splice_trans_strand_dp_adjust(&mut ambiguous, true, 3, &opt);
        assert_eq!(ambiguous.dp_max, 94);
    }

    #[test]
    fn test_sr_rna_equal_gap_uses_ungapped_shortcut() {
        assert!(use_ungapped_gap_fill(false, true, 42, 42));
        assert!(use_ungapped_gap_fill(true, false, 42, 42));
        assert!(!use_ungapped_gap_fill(false, true, 42, 43));
        assert!(!use_ungapped_gap_fill(false, false, 42, 42));
    }

    #[test]
    fn test_sr_rna_flank_counts_are_not_prefix_limited() {
        let qsub = [0u8, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
        let mut tseq = vec![4u8; 40];
        for (i, &b) in qsub.iter().enumerate() {
            tseq[i] = if i % 2 == 0 { b } else { 4 };
            let right = tseq.len() - qsub.len() + i;
            tseq[right] = if i % 3 == 0 { b } else { 4 };
        }

        assert_eq!(sr_rna_flank_match_counts(&qsub, &tseq), (6, 4));
    }
}
