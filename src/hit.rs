use crate::options::MapOpt;
use crate::sort::{radix_sort_mm128, radix_sort_u64};
use crate::types::{AlignReg, Mm128, PARENT_TMP_PRI, PARENT_UNSET};

/// Hash function for mixing chain hash values. Matches hash64() in hit.c.
fn hash64(mut key: u64) -> u64 {
    key = (!key).wrapping_add(key << 21);
    key ^= key >> 24;
    key = key.wrapping_add(key << 3).wrapping_add(key << 8);
    key ^= key >> 14;
    key = key.wrapping_add(key << 2).wrapping_add(key << 4);
    key ^= key >> 28;
    key = key.wrapping_add(key << 31);
    key
}

/// Compute fuzzy match/block lengths from anchors.
fn cal_fuzzy_len(r: &mut AlignReg, a: &[Mm128]) {
    r.mlen = 0;
    r.blen = 0;
    if r.cnt <= 0 {
        return;
    }
    let as_ = r.as_ as usize;
    let span = ((a[as_].y >> 32) & 0xff) as i32;
    r.mlen = span;
    r.blen = span;
    for i in 1..r.cnt as usize {
        let span = ((a[as_ + i].y >> 32) & 0xff) as i32;
        let tl = (a[as_ + i].x as i32).wrapping_sub(a[as_ + i - 1].x as i32);
        let ql = (a[as_ + i].y as i32).wrapping_sub(a[as_ + i - 1].y as i32);
        r.blen += tl.max(ql);
        r.mlen += if tl > span && ql > span {
            span
        } else {
            tl.min(ql)
        };
    }
}

/// Set coordinates from anchors. Matches mm_reg_set_coor().
fn reg_set_coor(r: &mut AlignReg, qlen: i32, a: &[Mm128], is_qstrand: bool) {
    let k = r.as_ as usize;
    let q_span = ((a[k].y >> 32) & 0xff) as i32;
    r.rev = (a[k].x >> 63) != 0;
    r.rid = ((a[k].x << 1) >> 33) as i32;
    r.rs = if (a[k].x as i32) + 1 > q_span {
        (a[k].x as i32) + 1 - q_span
    } else {
        0
    };
    r.re = (a[k + r.cnt as usize - 1].x as i32) + 1;
    if !r.rev || is_qstrand {
        r.qs = (a[k].y as i32) + 1 - q_span;
        r.qe = (a[k + r.cnt as usize - 1].y as i32) + 1;
    } else {
        r.qs = qlen - ((a[k + r.cnt as usize - 1].y as i32) + 1);
        r.qe = qlen - ((a[k].y as i32) + 1 - q_span);
    }
    cal_fuzzy_len(r, a);
}

/// Convert chains to alignment regions, sorted by mixed score. Matches `mm_gen_regs()`.
///
/// # Parameters
/// * `hash` - per-query hash used as a tie-breaker when scores collide
/// * `qlen` - query length (used to flip coordinates on reverse-strand regions when `is_qstrand` is false)
/// * `u` - per-chain `(score<<32 | n_anchors)` packed list from chaining
/// * `a` - anchor array (`Mm128.x = rev<<63 | rid<<32 | ref_pos`)
/// * `is_qstrand` - true for `QSTRAND` mode; suppresses the reverse-strand q-coordinate flip
#[inline(never)]
pub fn gen_regs(hash: u32, qlen: i32, u: &[u64], a: &[Mm128], is_qstrand: bool) -> Vec<AlignReg> {
    let n_u = u.len();
    if n_u == 0 {
        return Vec::new();
    }
    // Build (mixed_score, index) and sort descending
    let mut z: Vec<Mm128> = Vec::with_capacity(n_u);
    let mut k = 0usize;
    for i in 0..n_u {
        let h = hash64(hash64(a[k].x).wrapping_add(hash64(a[k].y)) ^ hash as u64);
        let h = h as u32;
        z.push(Mm128::new(
            u[i] ^ h as u64,
            ((k as u64) << 32) | (u[i] as u32 as u64),
        ));
        k += (u[i] as u32) as usize;
    }
    radix_sort_mm128(&mut z);
    z.reverse(); // largest score first

    let mut regs = Vec::with_capacity(n_u);
    for i in 0..n_u {
        let mut r = AlignReg::default();
        r.id = i as i32;
        r.parent = PARENT_UNSET;
        r.score = (z[i].x >> 32) as i32;
        r.score0 = r.score;
        r.hash = z[i].x as u32;
        r.cnt = z[i].y as u32 as i32;
        r.as_ = (z[i].y >> 32) as i32;
        r.div = -1.0;
        reg_set_coor(&mut r, qlen, a, is_qstrand);
        regs.push(r);
    }

    // Cross-language parity probe. Matches TH_CALL in minimap2/hit.c
    // mm_gen_regs. Inputs: hash, qlen, u[], anchors bytes.
    // Outputs: per-region (rid, rs, re, qs, qe, rev, score, cnt).
    #[cfg(feature = "tracehash")]
    {
        let mut th = tracehash::th_call!("mm_gen_regs");
        th.input_u64(hash as u64);
        th.input_i64(qlen as i64);
        th.input_u64(u.len() as u64);
        for &ui in u {
            th.input_u64(ui);
        }
        th.input_u64(a.len() as u64);
        for m in a {
            th.input_u64(m.x);
            th.input_u64(m.y);
        }
        th.input_i64(is_qstrand as i64);
        th.output_u64(regs.len() as u64);
        for r in &regs {
            th.output_i64(r.rid as i64);
            th.output_i64(r.rs as i64);
            th.output_i64(r.re as i64);
            th.output_i64(r.qs as i64);
            th.output_i64(r.qe as i64);
            th.output_i64(r.rev as i64);
            th.output_i64(r.score as i64);
            th.output_i64(r.cnt as i64);
        }
        th.finish();
    }

    regs
}

/// Split a region at anchor position `n`. Matches `mm_split_reg()`.
///
/// Returns the new tail region; `r` is shortened in place to the head.
/// Returns `None` if the split position is out of range.
///
/// # Parameters
/// * `r` - region to split; modified to become the head
/// * `n` - 0-based anchor index where the split occurs (must be `0 < n < r.cnt`)
/// * `qlen` - query length (forwarded to `reg_set_coor`)
/// * `a` - anchor array backing both halves
/// * `is_qstrand` - true for `QSTRAND` mode
pub fn split_reg(
    r: &mut AlignReg,
    n: i32,
    qlen: i32,
    a: &[Mm128],
    is_qstrand: bool,
) -> Option<AlignReg> {
    if n <= 0 || n >= r.cnt {
        return None;
    }
    let mut r2 = r.clone();
    r2.id = -1;
    r2.sam_pri = false;
    r2.extra = None;
    r2.split_inv = false;
    r2.cnt = r.cnt - n;
    let split_score = r.score as f32 * (r2.cnt as f32 / r.cnt as f32);
    r2.score = (split_score as f64 + 0.499) as i32;
    r2.as_ = r.as_ + n;
    if r.parent == r.id {
        r2.parent = PARENT_TMP_PRI;
    }

    if (r2.as_ as usize + r2.cnt as usize) <= a.len() {
        reg_set_coor(&mut r2, qlen, a, is_qstrand);
    }

    // Update r (head)
    r.cnt -= r2.cnt;
    r.score -= r2.score;
    if r.cnt > 0 && (r.as_ as usize + r.cnt as usize) <= a.len() {
        reg_set_coor(r, qlen, a, is_qstrand);
    }
    r.split |= 1;
    r2.split |= 2;
    Some(r2)
}

/// Mark regions on ALT contigs (sets `r.is_alt`). Matches `mm_mark_alt()`.
///
/// # Parameters
/// * `n_alt` - number of ALT contigs; no-op if zero
/// * `seq_is_alt` - per-reference ALT flag indexed by `rid`
/// * `regs` - regions to annotate in place
pub fn mark_alt(n_alt: i32, seq_is_alt: &[bool], regs: &mut [AlignReg]) {
    if n_alt == 0 {
        return;
    }
    for r in regs.iter_mut() {
        if r.rid >= 0 && (r.rid as usize) < seq_is_alt.len() && seq_is_alt[r.rid as usize] {
            r.is_alt = true;
        }
    }
}

fn alt_score(score: i32, alt_diff_frac: f32) -> i32 {
    if score < 0 {
        return score;
    }
    let s = (score as f32 * (1.0 - alt_diff_frac) + 0.499) as i32;
    if s > 0 {
        s
    } else {
        1
    }
}

/// Assign parent/secondary relationships among overlapping regions.
///
/// Matches `mm_set_parent()`. Primary regions have `parent == id`; secondaries
/// point to their parent index.
///
/// # Parameters
/// * `mask_level` - query-overlap fraction above which a region becomes secondary
/// * `mask_len` - maximum uncovered query bases allowed when masking
/// * `regs` - regions to annotate in place (parent/subsc/n_sub fields)
/// * `sub_diff` - DP-score margin below the primary that still counts as a substitute
/// * `hard_mask_level` - if true, ignore uncovered-length adjustment when masking
/// * `alt_diff_frac` - fraction by which ALT-contig scores are penalised vs non-ALT primaries
#[inline(never)]
pub fn set_parent(
    mask_level: f32,
    mask_len: i32,
    regs: &mut [AlignReg],
    sub_diff: i32,
    hard_mask_level: bool,
    alt_diff_frac: f32,
) {
    let n = regs.len();
    if n == 0 {
        return;
    }
    for i in 0..n {
        regs[i].id = i as i32;
    }

    let mut w: Vec<usize> = Vec::new(); // primary indices
    w.push(0);
    regs[0].parent = 0;
    let mut cov: Vec<u64> = Vec::new(); // reused across iterations

    for i in 1..n {
        let si = regs[i].qs;
        let ei = regs[i].qe;
        let mut uncov_len = 0i32;

        if !hard_mask_level {
            // Compute uncovered length
            cov.clear();
            for &j in &w {
                let sj = regs[j].qs;
                let ej = regs[j].qe;
                if ej <= si || sj >= ei {
                    continue;
                }
                let sj = sj.max(si);
                let ej = ej.min(ei);
                cov.push(((sj as u64) << 32) | ej as u64);
            }
            if !cov.is_empty() {
                radix_sort_u64(&mut cov);
                let mut x = si;
                for &c in &cov {
                    let cs = (c >> 32) as i32;
                    let ce = c as u32 as i32;
                    if cs > x {
                        uncov_len += cs - x;
                    }
                    x = x.max(ce);
                }
                if ei > x {
                    uncov_len += ei - x;
                }
            }
        }

        let mut found_parent = false;
        for &j in &w {
            let sj = regs[j].qs;
            let ej = regs[j].qe;
            if ej <= si || sj >= ei {
                continue;
            }
            let min = (ej - sj).min(ei - si);
            let max = (ej - sj).max(ei - si);
            let ol = {
                let (a, b, c, d) = (si, ei, sj, ej);
                if a < c {
                    if b < c {
                        0
                    } else if b < d {
                        b - c
                    } else {
                        d - c
                    }
                } else {
                    if d < a {
                        0
                    } else if d < b {
                        d - a
                    } else {
                        b - a
                    }
                }
            };
            if (ol as f32 / min as f32 - uncov_len as f32 / max as f32) > mask_level
                && uncov_len <= mask_len
            {
                regs[i].parent = regs[j].parent;
                let mut sci = regs[i].score;
                if !regs[j].is_alt && regs[i].is_alt {
                    sci = alt_score(sci, alt_diff_frac);
                }
                if regs[j].subsc < sci {
                    regs[j].subsc = sci;
                }
                let mut cnt_sub = false;
                if regs[i].cnt >= regs[j].cnt {
                    cnt_sub = true;
                }
                // Extract values from extras to avoid borrow conflicts
                let j_has_extra = regs[j].extra.is_some();
                let i_has_extra = regs[i].extra.is_some();
                if j_has_extra && i_has_extra {
                    let j_rid = regs[j].rid;
                    let j_rs = regs[j].rs;
                    let j_re = regs[j].re;
                    let i_rid = regs[i].rid;
                    let i_rs = regs[i].rs;
                    let i_re = regs[i].re;
                    let i_dp_max = regs[i].extra.as_ref().unwrap().dp_max;
                    let j_dp_max = regs[j].extra.as_ref().unwrap().dp_max;
                    if j_rid != i_rid || j_rs != i_rs || j_re != i_re || ol != min {
                        let mut sci2 = i_dp_max;
                        if !regs[j].is_alt && regs[i].is_alt {
                            sci2 = alt_score(sci2, alt_diff_frac);
                        }
                        let dp_max2 = &mut regs[j].extra.as_mut().unwrap().dp_max2;
                        if *dp_max2 < sci2 {
                            *dp_max2 = sci2;
                        }
                        if i64::from(j_dp_max) - i64::from(i_dp_max) <= i64::from(sub_diff) {
                            cnt_sub = true;
                        }
                    }
                }
                if cnt_sub {
                    regs[j].n_sub += 1;
                }
                found_parent = true;
                break;
            }
        }
        if !found_parent {
            w.push(i);
            regs[i].parent = i as i32;
            regs[i].n_sub = 0;
        }
    }
}

/// Sort hits by DP score (falling back to chain score) descending. Matches `mm_hit_sort()`.
///
/// Drops `cnt == 0` entries unless they carry an inversion flag.
///
/// # Parameters
/// * `regs` - regions to sort in place
/// * `alt_diff_frac` - ALT-contig score penalty fraction applied during ordering
pub fn hit_sort(regs: &mut Vec<AlignReg>, alt_diff_frac: f32) {
    let n = regs.len();
    if n <= 1 {
        return;
    }
    // Filter out cnt==0 entries (soft deleted) and sort
    let mut kept: Vec<(u64, usize, AlignReg)> = Vec::new();
    for (i, r) in regs.drain(..).enumerate() {
        if r.inv || r.cnt > 0 {
            let score = if let Some(ref p) = r.extra {
                p.dp_max
            } else {
                r.score
            };
            let score = if r.is_alt {
                alt_score(score, alt_diff_frac)
            } else {
                score
            };
            kept.push(((score as u64) << 32 | r.hash as u64, i, r));
        }
    }
    kept.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1))); // descending, C radix reverse tie order
    regs.extend(kept.into_iter().map(|(_, _, r)| r));
}

/// Set the SAM primary flag (`sam_pri`) on exactly one primary per query.
///
/// Matches `mm_set_sam_pri()`. Returns the count of regions where `id == parent`.
///
/// # Parameters
/// * `regs` - regions to update in place
pub fn set_sam_pri(regs: &mut [AlignReg]) -> i32 {
    let mut n_pri = 0;
    for r in regs.iter_mut() {
        if r.id == r.parent {
            n_pri += 1;
            r.sam_pri = n_pri == 1;
        } else {
            r.sam_pri = false;
        }
    }
    n_pri
}

/// Keep `parent`/`id` in sync after filtering reorders regions. Matches `mm_sync_regs()`.
///
/// Re-numbers `id` to the current position and rewires `parent` indices through
/// the surviving `id`s, leaving orphaned children as primaries.
///
/// # Parameters
/// * `regs` - regions to renumber in place
pub fn sync_regs(regs: &mut [AlignReg]) {
    let n = regs.len();
    if n == 0 {
        return;
    }
    let max_id = regs.iter().map(|r| r.id).max().unwrap_or(-1);
    if max_id < 0 {
        return;
    }
    let mut tmp = vec![-1i32; (max_id + 1) as usize];
    for (i, r) in regs.iter().enumerate() {
        if r.id >= 0 {
            tmp[r.id as usize] = i as i32;
        }
    }
    for i in 0..n {
        let old_parent = regs[i].parent;
        regs[i].id = i as i32;
        if old_parent == PARENT_TMP_PRI {
            regs[i].parent = i as i32;
        } else if old_parent >= 0
            && (old_parent as usize) < tmp.len()
            && tmp[old_parent as usize] >= 0
        {
            regs[i].parent = tmp[old_parent as usize];
        } else {
            regs[i].parent = PARENT_UNSET;
        }
    }
    set_sam_pri(regs);
}

/// Recalibrate `extra.dp_max` from observed divergence for assembly-style ranking.
///
/// Matches `mm_update_dp_max()` from align.c.
///
/// # Parameters
/// * `qlen` - query length
/// * `regs` - regions to rescore in place (only those with `extra` populated)
/// * `frac` - minimum query coverage fraction for the top hit before rescoring
/// * `a` - match score
/// * `b` - mismatch penalty
pub fn update_dp_max(qlen: i32, regs: &mut [AlignReg], frac: f32, a: i32, b: i32) {
    // Cross-language parity probe. Wraps the entire function so a row is
    // emitted even on early returns. The probe captures (inputs | before-dp_max
    // snapshot | after-dp_max snapshot) as a single call.
    #[cfg(feature = "tracehash")]
    let before_dp_max: Vec<i64> = regs
        .iter()
        .map(|r| r.extra.as_ref().map(|p| p.dp_max as i64).unwrap_or(-1))
        .collect();

    update_dp_max_inner(qlen, regs, frac, a, b);

    #[cfg(feature = "tracehash")]
    {
        let mut th = tracehash::th_call!("mm_update_dp_max");
        th.input_i64(qlen as i64);
        th.input_f32(frac);
        th.input_i64(a as i64);
        th.input_i64(b as i64);
        th.input_u64(regs.len() as u64);
        for (r, &b_dp) in regs.iter().zip(before_dp_max.iter()) {
            th.input_i64(r.mlen as i64);
            th.input_i64(r.blen as i64);
            th.input_i64(r.qs as i64);
            th.input_i64(r.qe as i64);
            th.input_i64(b_dp);
        }
        th.output_u64(regs.len() as u64);
        for r in regs.iter() {
            th.output_i64(r.extra.as_ref().map(|p| p.dp_max).unwrap_or(-1) as i64);
        }
        th.finish();
    }
}

fn update_dp_max_inner(qlen: i32, regs: &mut [AlignReg], frac: f32, a: i32, b: i32) {
    if regs.len() < 2 {
        return;
    }
    let mut max = -1i32;
    let mut max2 = -1i32;
    let mut max_i: i32 = -1;
    for (i, r) in regs.iter().enumerate() {
        if let Some(ref p) = r.extra {
            if p.dp_max > max {
                max2 = max;
                max = p.dp_max;
                max_i = i as i32;
            } else if p.dp_max > max2 {
                max2 = p.dp_max;
            }
        }
    }
    if max_i < 0 || max < 0 || max2 < 0 {
        return;
    }
    let mi = max_i as usize;
    if ((regs[mi].qe - regs[mi].qs) as f64) < qlen as f64 * frac as f64 {
        return;
    }
    if (max2 as f64) < max as f64 * frac as f64 {
        return;
    }

    let (mut best_gap_len, mut best_gap_open) = (0i64, 0i64);
    if let Some(ref p) = regs[mi].extra {
        for &c in &p.cigar.0 {
            let op = c & 0xf;
            if op == 1 || op == 2 {
                best_gap_open += 1;
                best_gap_len += i64::from(c >> 4);
            }
        }
    }
    let identity_den = i64::from(regs[mi].blen)
        + regs[mi]
            .extra
            .as_ref()
            .map(|p| i64::from(p.n_ambi))
            .unwrap_or(0)
        - best_gap_len
        + best_gap_open;
    let identity = if identity_den > 0 {
        regs[mi].mlen as f64 / identity_den as f64
    } else {
        1.0
    };
    let mut div = 1.0 - identity;
    if div < 0.02 {
        div = 0.02;
    }
    let mut b2 = 0.5 / div;
    if b2 * (a as f64) < b as f64 {
        b2 = a as f64 / b as f64;
    }

    for r in regs.iter_mut() {
        if let Some(ref mut p) = r.extra {
            let mut n_gap = 0i64;
            let mut gap_cost = 0.0f64;
            for &c in &p.cigar.0 {
                let op = c & 0xf;
                let len = (c >> 4) as i32;
                if op == 1 || op == 2 {
                    gap_cost += b2 + crate::chain::mg_log2(1.0 + len as f32) as f64;
                    n_gap += i64::from(len);
                }
            }
            let n_mis = i64::from(r.blen) + i64::from(p.n_ambi) - i64::from(r.mlen) - n_gap;
            let new_max =
                (a as f64 * (r.mlen as f64 - b2 * n_mis as f64 - gap_cost) + 0.499) as i32;
            p.dp_max = new_max.max(0);
        }
    }
}

/// Filter secondary hits, retaining at most `best_n` per primary. Matches `mm_select_sub()`.
///
/// # Parameters
/// * `pri_ratio` - minimum secondary/primary score ratio to keep; `<= 0` disables filtering
/// * `min_diff` - additive margin allowing slightly weaker secondaries through
/// * `best_n` - maximum number of secondaries to keep
/// * `regs` - regions to filter in place
pub fn select_sub(pri_ratio: f32, min_diff: i32, best_n: i32, regs: &mut Vec<AlignReg>) {
    select_sub_with_strand(pri_ratio, min_diff, best_n, false, 0, regs);
}

/// Filter secondary hits, optionally retaining opposite-strand chains for later `est_err` review.
///
/// Same as `select_sub` plus a strand-retention rule that keeps high-scoring
/// reverse-strand secondaries; these get `strand_retained = true` so
/// `filter_strand_retained` can drop them if their divergence is too high.
///
/// # Parameters
/// * `pri_ratio` - minimum secondary/primary score ratio
/// * `min_diff` - additive margin allowing slightly weaker secondaries through
/// * `best_n` - maximum number of secondaries to keep
/// * `check_strand` - enable the opposite-strand retention path
/// * `min_strand_sc` - minimum chain score to qualify for strand retention
/// * `regs` - regions to filter in place
pub fn select_sub_with_strand(
    pri_ratio: f32,
    min_diff: i32,
    best_n: i32,
    check_strand: bool,
    min_strand_sc: i32,
    regs: &mut Vec<AlignReg>,
) {
    if pri_ratio <= 0.0 || regs.is_empty() {
        return;
    }
    let n = regs.len();
    let mut n_2nd = 0i32;
    let mut keep = vec![false; n];
    for i in 0..n {
        let p = regs[i].parent as usize;
        let mut to_keep = false;
        if regs[i].parent == i as i32 || regs[i].inv {
            to_keep = true;
        } else if p < regs.len()
            && (regs[i].score as f32 >= regs[p].score as f32 * pri_ratio
                || regs[i].score + min_diff >= regs[p].score)
            && n_2nd < best_n
        {
            // Not identical hits
            if !(regs[i].qs == regs[p].qs
                && regs[i].qe == regs[p].qe
                && regs[i].rid == regs[p].rid
                && regs[i].rs == regs[p].rs
                && regs[i].re == regs[p].re)
            {
                to_keep = true;
                n_2nd += 1;
            }
        } else if check_strand
            && p < regs.len()
            && n_2nd < best_n
            && regs[i].score > min_strand_sc
            && regs[i].rev != regs[p].rev
        {
            regs[i].strand_retained = true;
            to_keep = true;
            n_2nd += 1;
        }
        keep[i] = to_keep;
    }

    let changed = keep.iter().any(|&x| !x);
    let mut keep = keep.into_iter();
    regs.retain(|_| keep.next().unwrap());
    if changed {
        sync_regs(regs);
    }
}

/// Drop opposite-strand secondaries flagged by `select_sub_with_strand` that
/// turned out to be too divergent. Matches `mm_filter_strand_retained()`.
///
/// # Parameters
/// * `regs` - regions to filter in place; consults each region's `div`
pub fn filter_strand_retained(regs: &mut Vec<AlignReg>) {
    let n = regs.len();
    let mut keep = vec![false; n];
    for i in 0..n {
        let p = regs[i].parent as usize;
        keep[i] = !regs[i].strand_retained
            || p >= regs.len()
            || regs[i].div < regs[p].div * 5.0
            || regs[i].div < 0.01;
    }

    let mut keep = keep.into_iter();
    regs.retain(|_| keep.next().unwrap());
}

/// Drop low-quality regions by chain count, DP score, and clipping ratio. Matches `mm_filter_regs()`.
///
/// # Parameters
/// * `opt` - mapping options (`min_cnt`, `min_chain_score`, `min_dp_max`, `max_clip_ratio`)
/// * `qlen` - query length (used for clipping ratio test)
/// * `regs` - regions to filter in place
pub fn filter_regs(opt: &MapOpt, qlen: i32, regs: &mut Vec<AlignReg>) {
    regs.retain(|r| {
        if !r.inv && !r.seg_split && r.cnt < opt.min_cnt {
            return false;
        }
        if let Some(ref p) = r.extra {
            if r.mlen < opt.min_chain_score {
                return false;
            }
            if p.dp_max < opt.min_dp_max {
                return false;
            }
            if r.qs as f32 > qlen as f32 * opt.max_clip_ratio
                && (qlen - r.qe) as f32 > qlen as f32 * opt.max_clip_ratio
            {
                return false;
            }
        }
        true
    });
}

/// Compute and assign MAPQ for each primary region. Matches `mm_set_mapq2()`.
///
/// MAPQ is clamped to `[0, 60]`. Secondary regions get MAPQ 0. Inversions get
/// the min of their flanking primaries.
///
/// # Parameters
/// * `regs` - regions to update in place
/// * `min_chain_sc` - minimum chain score threshold for the suboptimal-score term
/// * `match_sc` - match score from `MapOpt::a` (drives the score-to-MAPQ scaling)
/// * `rep_len` - repeat-occupied query length (reduces MAPQ via uniqueness ratio)
/// * `is_sr` - short-read mode flag (alters mapq formula)
/// * `is_splice` - splice-aware flag (alters mapq bonus for spliced primaries in SR mode)
pub fn set_mapq(
    regs: &mut [AlignReg],
    min_chain_sc: i32,
    match_sc: i32,
    rep_len: i32,
    is_sr: bool,
    is_splice: bool,
) {
    const Q_COEF: f32 = 40.0;
    if regs.is_empty() {
        return;
    }

    // Cross-language parity probe: input snapshot of every reg's
    // mapq-relevant fields. Paired with TH_FINISH at the tail below.
    // Matches TH_CALL in minimap2/hit.c mm_set_mapq2.
    #[cfg(feature = "tracehash")]
    let mut th = {
        let mut th = tracehash::th_call!("mm_set_mapq2");
        th.input_i64(regs.len() as i64);
        th.input_i64(min_chain_sc as i64);
        th.input_i64(match_sc as i64);
        th.input_i64(rep_len as i64);
        th.input_i64(is_sr as i64);
        th.input_i64(is_splice as i64);
        for r in regs.iter() {
            th.input_i64(r.id as i64);
            th.input_i64(r.cnt as i64);
            th.input_i64(r.score as i64);
            th.input_i64(r.parent as i64);
            th.input_i64(r.subsc as i64);
            th.input_i64(r.n_sub as i64);
            th.input_i64(r.inv as i64);
            th.input_i64(r.is_spliced as i64);
            th.input_i64(r.score0 as i64);
            th.input_i64(r.mlen as i64);
            th.input_i64(r.blen as i64);
            let (dp_max, dp_max2) = if let Some(ref p) = r.extra {
                (p.dp_max, p.dp_max2)
            } else {
                (0, 0)
            };
            th.input_i64(dp_max as i64);
            th.input_i64(dp_max2 as i64);
        }
        th
    };

    let mut sum_sc: i64 = 0;
    let mut n_2nd_splice = 0;
    for r in regs.iter() {
        if r.parent == r.id {
            sum_sc += r.score as i64;
        } else if r.is_spliced {
            n_2nd_splice += 1;
        }
    }
    let uniq_ratio = sum_sc as f32 / (sum_sc as f32 + rep_len as f32);

    for r in regs.iter_mut() {
        if r.inv {
            r.mapq = 0;
        } else if r.parent == r.id {
            let pen_s1 = (if r.score > 100 {
                1.0
            } else {
                0.01 * r.score as f32
            }) * uniq_ratio;
            let pen_cm = if r.cnt > 10 {
                1.0f32
            } else {
                0.1 * r.cnt as f32
            };
            let pen_cm = pen_s1.min(pen_cm);
            let subsc = if r.subsc > min_chain_sc {
                r.subsc
            } else {
                min_chain_sc
            };

            let mapq = if let Some(ref p) = r.extra {
                if p.dp_max2 > 0 && p.dp_max > 0 {
                    let identity = r.mlen as f32 / r.blen as f32;
                    let x = if is_sr && is_splice {
                        p.dp_max2 as f32 / p.dp_max as f32
                    } else {
                        p.dp_max2 as f32 * subsc as f32 / p.dp_max as f32 / r.score0 as f32
                    };
                    let mut mq = (identity
                        * pen_cm
                        * Q_COEF
                        * (1.0 - x * x)
                        * (p.dp_max as f32 / match_sc as f32).ln())
                        as i32;
                    if !is_sr {
                        let mq_alt = (6.02 * identity * identity * (p.dp_max - p.dp_max2) as f32
                            / match_sc as f32
                            + 0.499) as i32;
                        mq = mq.min(mq_alt);
                    }
                    if is_splice && is_sr && r.is_spliced && n_2nd_splice == 0 {
                        mq += 10;
                    }
                    mq
                } else {
                    let x = subsc as f32 / r.score0 as f32;
                    let identity = r.mlen as f32 / r.blen as f32;
                    (identity
                        * pen_cm
                        * Q_COEF
                        * (1.0 - x)
                        * (p.dp_max as f32 / match_sc as f32).ln()) as i32
                }
            } else {
                let x = subsc as f32 / r.score0 as f32;
                (pen_cm * Q_COEF * (1.0 - x) * (r.score as f32).ln()) as i32
            };

            let mapq = mapq - (4.343 * ((r.n_sub + 1) as f32).ln() + 0.499) as i32;
            let mapq = mapq.max(0).min(60);
            r.mapq = mapq as u8;
            if let Some(ref p) = r.extra {
                if p.dp_max > p.dp_max2 && r.mapq == 0 {
                    r.mapq = 1;
                }
            }
        } else {
            r.mapq = 0;
        }
    }
    set_inv_mapq(regs);

    // Close the parity probe: emit the post-MAPQ reg state.
    #[cfg(feature = "tracehash")]
    {
        th.output_u64(regs.len() as u64);
        for r in regs.iter() {
            th.output_i64(r.id as i64);
            th.output_i64(r.mapq as i64);
            th.output_i64(r.parent as i64);
        }
        th.finish();
    }
}

fn set_inv_mapq(regs: &mut [AlignReg]) {
    if regs.len() < 3 || !regs.iter().any(|r| r.inv) {
        return;
    }
    let mut aux: Vec<(u64, usize)> = regs
        .iter()
        .enumerate()
        .filter_map(|(i, r)| {
            if r.parent == r.id || r.parent < 0 {
                Some((((r.rid as u64) << 32) | r.rs as u32 as u64, i))
            } else {
                None
            }
        })
        .collect();
    aux.sort_unstable_by_key(|&(key, i)| (key, i));
    for i in 1..aux.len().saturating_sub(1) {
        let inv_idx = aux[i].1;
        if regs[inv_idx].inv {
            let left_idx = aux[i - 1].1;
            let right_idx = aux[i + 1].1;
            regs[inv_idx].mapq = regs[left_idx].mapq.min(regs[right_idx].mapq);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::AlignExtra;

    fn test_reg(id: i32, parent: i32, score: i32) -> AlignReg {
        AlignReg {
            id,
            parent,
            score,
            qs: id * 10,
            qe: id * 10 + 5,
            rs: id * 20,
            re: id * 20 + 5,
            ..Default::default()
        }
    }

    fn make_anchors_and_chains() -> (Vec<Mm128>, Vec<u64>) {
        // Simple chain: 5 anchors on rid=0, forward strand
        let mut a = Vec::new();
        for i in 0..5 {
            a.push(Mm128::new(
                0u64 << 32 | (i * 100 + 100) as u64,
                15u64 << 32 | (i * 100 + 100) as u64,
            ));
        }
        let u = vec![(75u64 << 32) | 5]; // score=75, 5 anchors
        (a, u)
    }

    #[test]
    fn test_gen_regs() {
        let (a, u) = make_anchors_and_chains();
        let regs = gen_regs(42, 600, &u, &a, false);
        assert_eq!(regs.len(), 1);
        assert_eq!(regs[0].cnt, 5);
        assert_eq!(regs[0].score, 75);
        assert!(regs[0].rs >= 0);
        assert!(regs[0].re > regs[0].rs);
    }

    #[test]
    fn test_set_parent_single() {
        let (a, u) = make_anchors_and_chains();
        let mut regs = gen_regs(42, 600, &u, &a, false);
        set_parent(0.5, i32::MAX, &mut regs, 0, false, 0.15);
        assert_eq!(regs[0].parent, 0); // primary
    }

    #[test]
    fn test_set_parent_two_overlapping() {
        // Create two overlapping chains
        let mut a = Vec::new();
        for i in 0..5 {
            a.push(Mm128::new(
                0u64 << 32 | (i * 50 + 50) as u64,
                15u64 << 32 | (i * 50 + 50) as u64,
            ));
        }
        for i in 0..3 {
            a.push(Mm128::new(
                0u64 << 32 | (i * 50 + 75) as u64,
                15u64 << 32 | (i * 50 + 75) as u64,
            ));
        }
        let u = vec![(80u64 << 32) | 5, (40u64 << 32) | 3];
        let mut regs = gen_regs(42, 600, &u, &a, false);
        set_parent(0.5, i32::MAX, &mut regs, 0, false, 0.15);
        // First should be primary
        assert_eq!(regs[0].parent, regs[0].id);
    }

    #[test]
    fn test_hit_sort() {
        let (a, u) = make_anchors_and_chains();
        let mut regs = gen_regs(42, 600, &u, &a, false);
        hit_sort(&mut regs, 0.15);
        assert_eq!(regs.len(), 1);
    }

    #[test]
    fn test_set_mapq() {
        let (a, u) = make_anchors_and_chains();
        let mut regs = gen_regs(42, 600, &u, &a, false);
        set_parent(0.5, i32::MAX, &mut regs, 0, false, 0.15);
        set_mapq(&mut regs, 40, 2, 0, false, false);
        assert!(regs[0].mapq > 0);
    }

    #[test]
    fn test_set_mapq_with_zero_dp_max_clamps_to_zero() {
        let mut r = AlignReg {
            id: 0,
            parent: 0,
            cnt: 12,
            score: 100,
            score0: 100,
            mlen: 90,
            blen: 100,
            extra: Some(Box::new(AlignExtra {
                dp_max: 0,
                dp_max2: 0,
                ..AlignExtra::default()
            })),
            ..Default::default()
        };
        r.subsc = 40;
        let mut regs = vec![r];

        set_mapq(&mut regs, 40, 2, 0, false, false);

        assert_eq!(regs[0].mapq, 0);
    }

    #[test]
    fn test_set_inv_mapq_copies_neighbor_minimum() {
        let mut left = AlignReg::default();
        left.id = 0;
        left.parent = 0;
        left.rid = 0;
        left.rs = 100;
        left.mapq = 60;

        let mut inv = AlignReg::default();
        inv.id = 1;
        inv.parent = PARENT_UNSET;
        inv.inv = true;
        inv.rid = 0;
        inv.rs = 200;
        inv.mapq = 0;

        let mut right = AlignReg::default();
        right.id = 2;
        right.parent = 2;
        right.rid = 0;
        right.rs = 300;
        right.mapq = 42;

        let mut regs = vec![right, inv, left];
        set_inv_mapq(&mut regs);
        let inv = regs.iter().find(|r| r.inv).unwrap();
        assert_eq!(inv.mapq, 42);
    }

    #[test]
    fn test_set_inv_mapq_ties_use_original_index_order() {
        let mut left = AlignReg {
            id: 0,
            parent: 0,
            rid: 0,
            rs: 100,
            mapq: 60,
            ..Default::default()
        };
        let inv = AlignReg {
            id: 1,
            parent: PARENT_UNSET,
            inv: true,
            rid: 0,
            rs: 100,
            mapq: 0,
            ..Default::default()
        };
        let right_same_key = AlignReg {
            id: 2,
            parent: 2,
            rid: 0,
            rs: 100,
            mapq: 12,
            ..Default::default()
        };
        let far_right = AlignReg {
            id: 3,
            parent: 3,
            rid: 0,
            rs: 200,
            mapq: 7,
            ..Default::default()
        };
        left.score = 1; // keep a non-default field to ensure sorting ignores scores
        let mut regs = vec![left, inv, right_same_key, far_right];

        set_inv_mapq(&mut regs);

        assert_eq!(regs[1].mapq, 12);
    }

    #[test]
    fn test_sync_regs() {
        let (a, u) = make_anchors_and_chains();
        let mut regs = gen_regs(42, 600, &u, &a, false);
        regs[0].parent = 0;
        sync_regs(&mut regs);
        assert_eq!(regs[0].id, 0);
        assert_eq!(regs[0].parent, 0);
    }

    #[test]
    fn test_select_sub_uses_original_parent_indices_while_filtering() {
        let mut regs = vec![
            test_reg(0, 0, 100),
            test_reg(1, 0, 1),
            test_reg(2, 2, 100),
            test_reg(3, 3, 1000),
            test_reg(4, 2, 200),
        ];

        select_sub(0.5, 0, 10, &mut regs);

        assert_eq!(regs.len(), 4);
        assert_eq!(
            regs.iter().map(|r| r.score).collect::<Vec<_>>(),
            vec![100, 100, 1000, 200]
        );
        assert_eq!(regs[3].parent, 1);
    }

    #[test]
    fn test_filter_strand_retained_uses_original_parent_indices() {
        let mut regs = vec![
            AlignReg {
                id: 0,
                parent: 0,
                div: 0.001,
                ..Default::default()
            },
            AlignReg {
                id: 1,
                parent: 0,
                strand_retained: true,
                div: 0.2,
                ..Default::default()
            },
            AlignReg {
                id: 2,
                parent: 2,
                div: 0.1,
                ..Default::default()
            },
            AlignReg {
                id: 3,
                parent: 3,
                div: 0.001,
                ..Default::default()
            },
            AlignReg {
                id: 4,
                parent: 2,
                strand_retained: true,
                div: 0.2,
                ..Default::default()
            },
        ];

        filter_strand_retained(&mut regs);

        assert_eq!(regs.len(), 4);
        assert_eq!(
            regs.iter().map(|r| r.id).collect::<Vec<_>>(),
            vec![0, 2, 3, 4]
        );
    }
}
