mod checked;
pub use checked::{try_map_frag_queries, try_map_query, CheckedMapper, MapError};

use crate::align;
use crate::chain;
use crate::esterr;
use crate::flags::{IdxFlags, MapFlags, SEED_SEG_MASK, SEED_SEG_SHIFT};
use crate::format::paf;
use crate::hit;
use crate::index::MmIdx;
use crate::options::MapOpt;
use crate::sdust;
use crate::seed;
use crate::sketch::mm_sketch;
use crate::sort::radix_sort_mm128;
use crate::types::{AlignReg, Mm128, MM_MAX_SEG};

/// Result of mapping a single query.
pub struct MapResult {
    pub regs: Vec<AlignReg>,
    pub rep_len: i32,
    pub frag_gap: i32,
}

struct FragChainResult {
    anchors: Vec<Mm128>,
    chains: Vec<u64>,
    seed_result: seed::SeedResult,
    rep_len: i32,
    max_chain_gap_ref: i32,
}

fn dust_minimizers(minimizers: &mut Vec<Mm128>, qseq: &[u8], sdust_thres: i32) {
    if sdust_thres <= 0 || minimizers.is_empty() {
        return;
    }
    let intervals = sdust::sdust(qseq, sdust_thres, 64);
    if intervals.is_empty() {
        return;
    }

    let mut u = 0usize;
    minimizers.retain(|m| {
        let qpos = (m.y as u32 >> 1) as i32;
        let span = (m.x & 0xff) as i32;
        let start = qpos - (span - 1);
        let end = start + span;
        while u < intervals.len() && intervals[u].1 as i32 <= start {
            u += 1;
        }
        if u >= intervals.len() || intervals[u].0 as i32 >= end {
            return true;
        }

        let mut overlap = 0i32;
        let mut v = u;
        while v < intervals.len() && (intervals[v].0 as i32) < end {
            let ss = start.max(intervals[v].0 as i32);
            let ee = end.min(intervals[v].1 as i32);
            overlap += ee - ss;
            v += 1;
        }
        overlap <= span >> 1
    });
}

fn expand_seed_anchors(
    mi: &MmIdx,
    opt: &MapOpt,
    seeds: &[seed::Seed],
    n_anchors: i64,
    qname: Option<&str>,
    qlen: i32,
) -> Vec<Mm128> {
    if opt.flag.contains(MapFlags::HEAP_SORT) {
        seed::expand_seeds_to_anchors_heap(mi, seeds, qname, qlen, opt.flag)
    } else {
        seed::expand_seeds_to_anchors(mi, seeds, n_anchors, qname, qlen, opt.flag)
    }
}

fn sort_seed_anchors(opt: &MapOpt, anchors: &mut Vec<Mm128>) {
    if !opt.flag.contains(MapFlags::HEAP_SORT) {
        radix_sort_mm128(anchors);
    }
}

fn should_estimate_error(flag: MapFlags, has_mini_pos: bool) -> bool {
    has_mini_pos && !flag.contains(MapFlags::SR) && !flag.contains(MapFlags::QSTRAND)
}

fn should_rechain_repetitive_short_read(opt: &MapOpt, rep_len: i32) -> bool {
    opt.max_occ > opt.mid_occ && rep_len > 0 && !opt.flag.contains(MapFlags::RMQ)
}

/// Map a single query sequence against the index.
///
/// Equivalent to `mm_map_frag_core()` for a single segment: sketch → seed →
/// chain → align → MAPQ. Returns raw regions plus the repeat-length estimate.
///
/// Requires a consistent index, options and lengths that fit the signed
/// coordinates. See [`try_map_query`] for callers editing index fields.
///
/// # Parameters
/// * `mi` - minimap2 index built by `MmIdx::build_from_file` / `build_from_str`
/// * `opt` - mapping parameters (preset-tuned; `MapFlags` drives the pipeline)
/// * `qname` - query name; used for log messages, SAM QNAME, and `NO_DIAG`/`NO_DUAL` self-hit filtering
/// * `qseq` - query sequence in ASCII (ACGT/acgt/N); `N` is encoded as 4 internally
pub fn map_query(mi: &MmIdx, opt: &MapOpt, qname: &str, qseq: &[u8]) -> MapResult {
    let qlen = qseq.len() as i32;
    if qlen == 0 {
        return MapResult {
            regs: Vec::new(),
            rep_len: 0,
            frag_gap: opt.max_gap,
        };
    }
    if opt.max_qlen > 0 && qlen > opt.max_qlen {
        return MapResult {
            regs: Vec::new(),
            rep_len: 0,
            frag_gap: opt.max_gap,
        };
    }

    let is_splice = opt.flag.contains(MapFlags::SPLICE);
    let is_sr = opt.flag.contains(MapFlags::SR);
    let is_sr_mapq = opt.flag.intersects(MapFlags::SR | MapFlags::SR_RNA);

    // Hash the query name for deterministic tie-breaking
    let mut hash = if !opt.flag.contains(MapFlags::NO_HASH_NAME) {
        hash_string(qname.as_bytes())
    } else {
        0u32
    };
    hash ^= wang_hash(qlen as u32).wrapping_add(wang_hash(opt.seed as u32));
    let hash = wang_hash(hash);

    // Step 1: Collect minimizers
    let is_hpc = mi.flag.contains(IdxFlags::HPC);
    let mut mv: Vec<Mm128> = Vec::with_capacity(qseq.len() / mi.w as usize + 16);
    mm_sketch(qseq, mi.w as usize, mi.k as usize, 0, is_hpc, &mut mv);
    dust_minimizers(&mut mv, qseq, opt.sdust_thres);

    // Step 2: Filter by query occurrence
    if opt.q_occ_frac > 0.0 {
        seed::seed_mz_flt(&mut mv, opt.mid_occ, opt.q_occ_frac);
    }

    // Step 3: Collect seed hits
    let mut seed_result =
        seed::collect_matches(mi, &mv, qlen, opt.mid_occ, opt.max_max_occ, opt.occ_dist);
    let mut rep_len = seed_result.rep_len;

    // Step 4: Expand seeds to anchors and sort
    let mut anchors = expand_seed_anchors(
        mi,
        opt,
        &seed_result.seeds,
        seed_result.n_a,
        Some(qname),
        qlen,
    );
    sort_seed_anchors(opt, &mut anchors);

    // Step 5: Chain
    // Match C minimap2/map.c:273-274 byte-for-byte: `0.01` is a double literal
    // in C, so the whole product is computed at f64 and rounded to f32 exactly
    // once at assignment. Rust's `f32 * 0.01` would infer 0.01 as f32 and
    // round twice, producing a one-ULP drift (caught by tracehash on
    // mg_lchain_dp inputs).
    let chn_pen_gap = (opt.chain_gap_scale as f64 * 0.01 * mi.k as f64) as f32;
    let chn_pen_skip = (opt.chain_skip_scale as f64 * 0.01 * mi.k as f64) as f32;

    let max_chain_gap_qry = if is_sr {
        qlen.max(opt.max_gap)
    } else {
        opt.max_gap
    };
    let max_chain_gap_ref = if opt.max_gap_ref > 0 {
        opt.max_gap_ref
    } else if opt.max_frag_len > 0 {
        (opt.max_frag_len - qlen).max(opt.max_gap)
    } else {
        opt.max_gap
    };

    let mut chain_result = if opt.flag.contains(MapFlags::RMQ) {
        chain::rmq::lchain_rmq(
            opt.max_gap,
            opt.rmq_inner_dist,
            opt.bw,
            opt.max_chain_skip,
            opt.rmq_size_cap,
            opt.min_cnt,
            opt.min_chain_score,
            chn_pen_gap,
            chn_pen_skip,
            &anchors,
        )
    } else {
        chain::dp::lchain_dp(
            max_chain_gap_ref,
            max_chain_gap_qry,
            opt.bw,
            opt.max_chain_skip,
            opt.max_chain_iter,
            opt.min_cnt,
            opt.min_chain_score,
            chn_pen_gap,
            chn_pen_skip,
            is_splice,
            1, // n_segs=1
            &anchors,
        )
    };

    // C minimap2 re-runs chaining with max_occ for repetitive short-read cases.
    // For single-segment mapping this matters when the first pass finds no chain.
    if chain_result.is_none() && should_rechain_repetitive_short_read(opt, rep_len) {
        seed_result =
            seed::collect_matches(mi, &mv, qlen, opt.max_occ, opt.max_max_occ, opt.occ_dist);
        rep_len = seed_result.rep_len;
        anchors = expand_seed_anchors(
            mi,
            opt,
            &seed_result.seeds,
            seed_result.n_a,
            Some(qname),
            qlen,
        );
        if !anchors.is_empty() {
            sort_seed_anchors(opt, &mut anchors);
            chain_result = chain::dp::lchain_dp(
                max_chain_gap_ref,
                max_chain_gap_qry,
                opt.bw,
                opt.max_chain_skip,
                opt.max_chain_iter,
                opt.min_cnt,
                opt.min_chain_score,
                chn_pen_gap,
                chn_pen_skip,
                is_splice,
                1,
                &anchors,
            );
        }
    }

    let (mut chain_anchors, mut chains) = match chain_result {
        Some(r) => (r.anchors, r.chains),
        None => {
            return MapResult {
                regs: Vec::new(),
                rep_len,
                frag_gap: max_chain_gap_ref,
            }
        }
    };

    if opt.bw_long > opt.bw
        && !opt
            .flag
            .intersects(MapFlags::SPLICE | MapFlags::SR | MapFlags::NO_LJOIN)
        && chains.len() > 1
    {
        let first_len = chains[0] as u32 as usize;
        if first_len > 0 && first_len <= chain_anchors.len() {
            let st = chain_anchors[0].y as i32;
            let en = chain_anchors[first_len - 1].y as i32;
            if qlen - (en - st) > opt.rmq_rescue_size
                || en - st > (qlen as f32 * opt.rmq_rescue_ratio) as i32
            {
                let n_a: usize = chains.iter().map(|&u| u as u32 as usize).sum();
                chain_anchors.truncate(n_a);
                // Match C's `radix_sort_128x(a, a + n_a)` at minimap2/map.c:289:
                // it sorts by `x` only and is stable on ties. Using
                // `sort_unstable()` here would sort by (x, y) — equivalent
                // when x values are unique but reorders tie groups
                // differently from C, leading to divergent post-RMQ chains
                // on a small fraction of reads.
                crate::sort::radix_sort_mm128(&mut chain_anchors);
                match chain::rmq::lchain_rmq(
                    opt.max_gap,
                    opt.rmq_inner_dist,
                    opt.bw_long,
                    opt.max_chain_skip,
                    opt.rmq_size_cap,
                    opt.min_cnt,
                    opt.min_chain_score,
                    chn_pen_gap,
                    chn_pen_skip,
                    &chain_anchors,
                ) {
                    Some(r) => {
                        chain_anchors = r.anchors;
                        chains = r.chains;
                    }
                    None => {
                        chain_anchors.clear();
                        chains.clear();
                    }
                }
            }
        }
    }

    // Step 6: Generate alignment regions
    let mut regs = hit::gen_regs(
        hash,
        qlen,
        &chains,
        &chain_anchors,
        opt.flag.contains(MapFlags::QSTRAND),
    );

    // Step 7: Mark ALT
    if mi.n_alt > 0 {
        let is_alt: Vec<bool> = mi.seqs.iter().map(|s| s.is_alt).collect();
        hit::mark_alt(mi.n_alt, &is_alt, &mut regs);
        hit::hit_sort(&mut regs, opt.alt_drop);
    }

    // Step 7b: Chain post-processing (set parent/secondary before alignment)
    if !opt.flag.contains(MapFlags::ALL_CHAINS) {
        hit::set_parent(
            opt.mask_level,
            opt.mask_len,
            &mut regs,
            opt.a * 2 + opt.b,
            opt.flag.contains(MapFlags::HARD_MLEVEL),
            opt.alt_drop,
        );
        hit::select_sub_with_strand(
            opt.pri_ratio,
            mi.k * 2,
            opt.best_n,
            true,
            (opt.max_gap as f32 * 0.8) as i32,
            &mut regs,
        );
    }

    if should_estimate_error(opt.flag, !seed_result.mini_pos.is_empty()) {
        esterr::est_err(mi, qlen, &mut regs, &chain_anchors, &seed_result.mini_pos);
        hit::filter_strand_retained(&mut regs);
    }

    // Step 8: DP alignment for CIGAR (if requested)
    if opt.flag.contains(MapFlags::CIGAR) {
        align::align_skeleton(opt, mi, qlen, qseq, &mut regs, &mut chain_anchors);
        // Re-do parent/secondary after alignment refinement, matching C after
        // mm_align_skeleton() has filtered weak aligned regions.
        if !opt.flag.contains(MapFlags::ALL_CHAINS) {
            hit::set_parent(
                opt.mask_level,
                opt.mask_len,
                &mut regs,
                opt.a * 2 + opt.b,
                opt.flag.contains(MapFlags::HARD_MLEVEL),
                opt.alt_drop,
            );
            hit::select_sub(opt.pri_ratio, mi.k * 2, opt.best_n, &mut regs);
            hit::set_sam_pri(&mut regs);
        }
    }
    // Step 9: Set MAPQ. Without CIGAR, upstream's align_regs() is a no-op and
    // does not apply mm_filter_regs(); chaining thresholds have already run.
    hit::set_mapq(
        &mut regs,
        opt.min_chain_score,
        opt.a,
        rep_len,
        is_sr_mapq,
        is_splice,
    );

    // Splice scoring via --junc-bed does not imply jump-based exon rescue.
    // C minimap2 only calls mm_jump_split() when a separate jump index
    // (`mi->J`) has been loaded via -j/--pass1.
    if is_splice && mi.jump_db.is_some() {
        let qseq_enc: Vec<u8> = qseq
            .iter()
            .map(|&b| crate::seq::SEQ_NT4_TABLE[b as usize])
            .collect();
        for r in &mut regs {
            crate::jump::jump_split(mi, opt, qlen, &qseq_enc, r, 0);
        }
    }
    MapResult {
        regs,
        rep_len,
        frag_gap: max_chain_gap_ref,
    }
}

/// Map a multi-segment fragment (e.g. paired-end reads) as one chained unit.
///
/// Mirrors the multi-segment branch of C minimap2's `mm_map_frag_core()`:
/// segment minimizers are chained together first, then split back into
/// per-segment chains for alignment and pairing.
///
/// Requires a consistent index and options and a combined length that fits in i32.
/// Groups over [`MM_MAX_SEG`] and multi-segment `QSTRAND` calls map each query
/// independently. Use [`try_map_frag_queries`] to report these cases as errors.
///
/// # Parameters
/// * `mi` - minimap2 index
/// * `opt` - mapping parameters; a negative `pe_ori` disables the paired-end
///   alignment step
/// * `qname` - shared query name for hashing (the original first read name)
/// * `qseqs` - per-segment query sequences (ASCII), already oriented for
///   chaining; empty segments have no alignments
pub fn map_frag_queries(mi: &MmIdx, opt: &MapOpt, qname: &str, qseqs: &[&[u8]]) -> Vec<MapResult> {
    let n_segs = qseqs.len();
    if n_segs == 0 {
        return Vec::new();
    }
    if n_segs == 1 {
        return vec![map_query(mi, opt, qname, qseqs[0])];
    }
    if n_segs > MM_MAX_SEG || opt.flag.contains(MapFlags::QSTRAND) {
        return qseqs
            .iter()
            .map(|seq| map_query(mi, opt, qname, seq))
            .collect();
    }
    let qlens: Vec<i32> = qseqs.iter().map(|s| s.len() as i32).collect();
    if opt.flag.contains(MapFlags::WEAK_PAIRING)
        && n_segs == 2
        && opt.pe_ori >= 0
        && opt.flag.contains(MapFlags::CIGAR)
    {
        let mut results: Vec<MapResult> = qseqs
            .iter()
            .map(|qseq| map_query(mi, opt, qname, qseq))
            .collect();
        let mut regs: Vec<Vec<AlignReg>> = results
            .iter_mut()
            .map(|result| std::mem::take(&mut result.regs))
            .collect();
        let mut n_regs: Vec<usize> = regs.iter().map(Vec::len).collect();
        crate::pe::pair(
            opt.max_gap_ref,
            opt.pe_bonus,
            opt.a * 2 + opt.b,
            opt.a,
            &qlens,
            &mut n_regs,
            &mut regs,
        );
        for (result, regs) in results.iter_mut().zip(regs) {
            result.regs = regs;
        }
        return results;
    }
    if opt.flag.contains(MapFlags::INDEPEND_SEG) {
        return qseqs
            .iter()
            .map(|qseq| map_query(mi, opt, qname, qseq))
            .collect();
    }
    let qlen_sum: i32 = qlens.iter().sum();
    if qlen_sum == 0 || opt.max_qlen > 0 && qlen_sum > opt.max_qlen {
        return qseqs
            .iter()
            .map(|_| MapResult {
                regs: Vec::new(),
                rep_len: 0,
                frag_gap: opt.max_gap,
            })
            .collect();
    }

    let frag = chain_fragment(mi, opt, qname, qseqs, &qlens);
    if frag.chains.is_empty() {
        return qseqs
            .iter()
            .map(|_| MapResult {
                regs: Vec::new(),
                rep_len: frag.rep_len,
                frag_gap: frag.max_chain_gap_ref,
            })
            .collect();
    }

    let hash = query_hash(qname, qlen_sum, opt);
    let is_splice = opt.flag.contains(MapFlags::SPLICE);
    let is_sr_mapq = opt.flag.intersects(MapFlags::SR | MapFlags::SR_RNA);
    let mut regs0 = hit::gen_regs(
        hash,
        qlen_sum,
        &frag.chains,
        &frag.anchors,
        opt.flag.contains(MapFlags::QSTRAND),
    );
    if mi.n_alt > 0 {
        let is_alt: Vec<bool> = mi.seqs.iter().map(|s| s.is_alt).collect();
        hit::mark_alt(mi.n_alt, &is_alt, &mut regs0);
        hit::hit_sort(&mut regs0, opt.alt_drop);
    }

    if !opt.flag.contains(MapFlags::ALL_CHAINS) {
        hit::set_parent(
            opt.mask_level,
            opt.mask_len,
            &mut regs0,
            opt.a * 2 + opt.b,
            opt.flag.contains(MapFlags::HARD_MLEVEL),
            opt.alt_drop,
        );
        let mut n_regs0 = regs0.len();
        crate::pe::select_sub_multi(
            opt.pri_ratio,
            0.2,
            0.7,
            frag.max_chain_gap_ref,
            mi.k * 2,
            opt.best_n,
            n_segs as i32,
            &qlens,
            &mut n_regs0,
            &mut regs0,
        );
    }
    if should_estimate_error(opt.flag, !frag.seed_result.mini_pos.is_empty()) {
        esterr::est_err(
            mi,
            qlen_sum,
            &mut regs0,
            &frag.anchors,
            &frag.seed_result.mini_pos,
        );
        hit::filter_strand_retained(&mut regs0);
    }
    let mut segs = split_fragment_regs(hash, &qlens, &regs0, &frag.anchors);

    for s in 0..n_segs {
        hit::set_parent(
            opt.mask_level,
            opt.mask_len,
            &mut segs[s].regs,
            opt.a * 2 + opt.b,
            opt.flag.contains(MapFlags::HARD_MLEVEL),
            opt.alt_drop,
        );
        if opt.flag.contains(MapFlags::CIGAR) {
            let seg = &mut segs[s];
            align::align_skeleton(opt, mi, qlens[s], qseqs[s], &mut seg.regs, &mut seg.anchors);
            if !opt.flag.contains(MapFlags::ALL_CHAINS) {
                hit::set_parent(
                    opt.mask_level,
                    opt.mask_len,
                    &mut segs[s].regs,
                    opt.a * 2 + opt.b,
                    opt.flag.contains(MapFlags::HARD_MLEVEL),
                    opt.alt_drop,
                );
                hit::select_sub(opt.pri_ratio, mi.k * 2, opt.best_n, &mut segs[s].regs);
                hit::set_sam_pri(&mut segs[s].regs);
            }
        }
        hit::set_mapq(
            &mut segs[s].regs,
            opt.min_chain_score,
            opt.a,
            frag.rep_len,
            is_sr_mapq,
            is_splice,
        );
    }

    if n_segs == 2 && opt.pe_ori >= 0 && opt.flag.contains(MapFlags::CIGAR) {
        let mut regs: Vec<Vec<AlignReg>> = segs
            .iter_mut()
            .map(|seg| std::mem::take(&mut seg.regs))
            .collect();
        let mut n_regs: Vec<usize> = regs.iter().map(Vec::len).collect();
        crate::pe::pair(
            frag.max_chain_gap_ref,
            opt.pe_bonus,
            opt.a * 2 + opt.b,
            opt.a,
            &qlens,
            &mut n_regs,
            &mut regs,
        );
        for (seg, regs) in segs.iter_mut().zip(regs) {
            seg.regs = regs;
        }
    }

    segs.into_iter()
        .map(|seg| MapResult {
            regs: seg.regs,
            rep_len: frag.rep_len,
            frag_gap: frag.max_chain_gap_ref,
        })
        .collect()
}

fn query_hash(qname: &str, qlen: i32, opt: &MapOpt) -> u32 {
    let mut hash = if !opt.flag.contains(MapFlags::NO_HASH_NAME) {
        hash_string(qname.as_bytes())
    } else {
        0u32
    };
    hash ^= wang_hash(qlen as u32).wrapping_add(wang_hash(opt.seed as u32));
    wang_hash(hash)
}

fn chain_fragment(
    mi: &MmIdx,
    opt: &MapOpt,
    qname: &str,
    qseqs: &[&[u8]],
    qlens: &[i32],
) -> FragChainResult {
    let n_segs = qseqs.len() as i32;
    let qlen_sum: i32 = qlens.iter().sum();
    let is_splice = opt.flag.contains(MapFlags::SPLICE);
    let is_sr = opt.flag.contains(MapFlags::SR);

    let mut mv = collect_fragment_minimizers(mi, opt, qseqs, qlens);
    if opt.q_occ_frac > 0.0 {
        seed::seed_mz_flt(&mut mv, opt.mid_occ, opt.q_occ_frac);
    }

    let max_chain_gap_qry = if is_sr {
        qlen_sum.max(opt.max_gap)
    } else {
        opt.max_gap
    };
    let max_chain_gap_ref = if opt.max_gap_ref > 0 {
        opt.max_gap_ref
    } else if opt.max_frag_len > 0 {
        (opt.max_frag_len - qlen_sum).max(opt.max_gap)
    } else {
        opt.max_gap
    };
    // See note at first call site: match C's double-precision intermediate.
    let chn_pen_gap = (opt.chain_gap_scale as f64 * 0.01 * mi.k as f64) as f32;
    let chn_pen_skip = (opt.chain_skip_scale as f64 * 0.01 * mi.k as f64) as f32;

    let mut seed_result = seed::collect_matches(
        mi,
        &mv,
        qlen_sum,
        opt.mid_occ,
        opt.max_max_occ,
        opt.occ_dist,
    );
    let mut rep_len = seed_result.rep_len;
    let mut anchors = expand_seed_anchors(
        mi,
        opt,
        &seed_result.seeds,
        seed_result.n_a,
        Some(qname),
        qlen_sum,
    );
    sort_seed_anchors(opt, &mut anchors);
    let mut chain_result = if opt.flag.contains(MapFlags::RMQ) {
        chain::rmq::lchain_rmq(
            opt.max_gap,
            opt.rmq_inner_dist,
            opt.bw,
            opt.max_chain_skip,
            opt.rmq_size_cap,
            opt.min_cnt,
            opt.min_chain_score,
            chn_pen_gap,
            chn_pen_skip,
            &anchors,
        )
    } else {
        chain::dp::lchain_dp(
            max_chain_gap_ref,
            max_chain_gap_qry,
            opt.bw,
            opt.max_chain_skip,
            opt.max_chain_iter,
            opt.min_cnt,
            opt.min_chain_score,
            chn_pen_gap,
            chn_pen_skip,
            is_splice,
            n_segs,
            &anchors,
        )
    };

    if should_rechain_repetitive_short_read(opt, rep_len)
        && chain_result
            .as_ref()
            .is_none_or(|ch| best_chain_segment_count(&ch.chains, &ch.anchors) < n_segs as usize)
    {
        seed_result = seed::collect_matches(
            mi,
            &mv,
            qlen_sum,
            opt.max_occ,
            opt.max_max_occ,
            opt.occ_dist,
        );
        rep_len = seed_result.rep_len;
        anchors = expand_seed_anchors(
            mi,
            opt,
            &seed_result.seeds,
            seed_result.n_a,
            Some(qname),
            qlen_sum,
        );
        sort_seed_anchors(opt, &mut anchors);
        chain_result = chain::dp::lchain_dp(
            max_chain_gap_ref,
            max_chain_gap_qry,
            opt.bw,
            opt.max_chain_skip,
            opt.max_chain_iter,
            opt.min_cnt,
            opt.min_chain_score,
            chn_pen_gap,
            chn_pen_skip,
            is_splice,
            n_segs,
            &anchors,
        );
    }

    let (anchors, chains) = chain_result
        .map(|ch| (ch.anchors, ch.chains))
        .unwrap_or_default();
    FragChainResult {
        anchors,
        chains,
        seed_result,
        rep_len,
        max_chain_gap_ref,
    }
}

fn collect_fragment_minimizers(
    mi: &MmIdx,
    opt: &MapOpt,
    qseqs: &[&[u8]],
    qlens: &[i32],
) -> Vec<Mm128> {
    let is_hpc = mi.flag.contains(IdxFlags::HPC);
    let cap = qseqs.iter().map(|s| s.len() / mi.w as usize + 16).sum();
    let mut mv = Vec::with_capacity(cap);
    let mut sum = 0i32;
    for (seg_id, seq) in qseqs.iter().enumerate() {
        if seq.is_empty() {
            continue;
        }
        let start = mv.len();
        mm_sketch(
            seq,
            mi.w as usize,
            mi.k as usize,
            seg_id as u32,
            is_hpc,
            &mut mv,
        );
        for m in &mut mv[start..] {
            m.y = m.y.wrapping_add((sum as u64) << 1);
        }
        if opt.sdust_thres > 0 {
            let mut segment = mv.split_off(start);
            dust_minimizers(&mut segment, seq, opt.sdust_thres);
            mv.extend(segment);
        }
        sum += qlens[seg_id];
    }
    mv
}

fn best_chain_segment_count(chains: &[u64], anchors: &[Mm128]) -> usize {
    if chains.is_empty() {
        return 0;
    }
    let mut best_idx = 0usize;
    let mut best_score = 0u64;
    for (i, &u) in chains.iter().enumerate() {
        let score = u >> 32;
        if best_score < score {
            best_score = score;
            best_idx = i;
        }
    }
    let off: usize = chains[..best_idx].iter().map(|u| *u as u32 as usize).sum();
    let len = chains[best_idx] as u32 as usize;
    if len == 0 {
        return 0;
    }
    let mut n = 1usize;
    let mut prev = anchors[off].y & SEED_SEG_MASK;
    for a in &anchors[off + 1..off + len] {
        let sid = a.y & SEED_SEG_MASK;
        if sid != prev {
            n += 1;
            prev = sid;
        }
    }
    n
}

struct SegmentMap {
    regs: Vec<AlignReg>,
    anchors: Vec<Mm128>,
}

fn split_fragment_regs(
    hash: u32,
    qlens: &[i32],
    regs0: &[AlignReg],
    anchors: &[Mm128],
) -> Vec<SegmentMap> {
    let n_segs = qlens.len();
    let mut acc = vec![0i32; n_segs + 1];
    for s in 1..=n_segs {
        acc[s] = acc[s - 1] + qlens[s - 1];
    }
    let qlen_sum = acc[n_segs];
    let mut seg_chains: Vec<Vec<u64>> = (0..n_segs)
        .map(|_| Vec::with_capacity(regs0.len()))
        .collect();
    let mut seg_anchors: Vec<Vec<Mm128>> = (0..n_segs).map(|_| Vec::new()).collect();

    for r in regs0 {
        let mut counts = vec![0u32; n_segs];
        for j in 0..r.cnt as usize {
            let sid = ((anchors[r.as_ as usize + j].y & SEED_SEG_MASK) >> SEED_SEG_SHIFT) as usize;
            if sid < n_segs {
                counts[sid] += 1;
            }
        }
        for s in 0..n_segs {
            if counts[s] > 0 {
                seg_chains[s].push(((r.score as u64) << 32) | counts[s] as u64);
            }
        }
        for j in 0..r.cnt as usize {
            let mut a = anchors[r.as_ as usize + j];
            let sid = ((a.y & SEED_SEG_MASK) >> SEED_SEG_SHIFT) as usize;
            if sid >= n_segs {
                continue;
            }
            let shift = if (a.x >> 63) != 0 {
                qlen_sum - (qlens[sid] + acc[sid])
            } else {
                acc[sid]
            };
            a.y = a.y.wrapping_sub(shift as u64);
            seg_anchors[sid].push(a);
        }
    }

    (0..n_segs)
        .map(|s| {
            let mut regs = hit::gen_regs(hash, qlens[s], &seg_chains[s], &seg_anchors[s], false);
            for r in &mut regs {
                r.seg_split = true;
                r.seg_id = s as u8;
            }
            SegmentMap {
                regs,
                anchors: std::mem::take(&mut seg_anchors[s]),
            }
        })
        .collect()
}

/// Format mapping results as PAF lines (one line per emitted region).
///
/// # Parameters
/// * `mi` - minimap2 index (provides reference names and lengths)
/// * `opt` - mapping parameters; flags select tags (CS/MD/DS) and PAF variants
/// * `qname` - query name written to the first PAF column
/// * `qseq` - query sequence in ASCII; used to regenerate cs/MD/DS tags
/// * `result` - regions from `map_query`
pub fn format_paf(
    mi: &MmIdx,
    opt: &MapOpt,
    qname: &str,
    qseq: &[u8],
    result: &MapResult,
) -> Vec<String> {
    format_paf_with_comment(mi, opt, qname, qseq, None, result)
}

/// Format mapping results as PAF, optionally appending a FASTQ/FASTA comment.
///
/// # Parameters
/// * `mi` - minimap2 index
/// * `opt` - mapping parameters; `COPY_COMMENT` triggers comment append
/// * `qname` - query name
/// * `qseq` - query sequence in ASCII
/// * `comment` - optional FASTA/FASTQ comment to append when `COPY_COMMENT` is set
/// * `result` - regions from `map_query`
pub fn format_paf_with_comment(
    mi: &MmIdx,
    opt: &MapOpt,
    qname: &str,
    qseq: &[u8],
    comment: Option<&str>,
    result: &MapResult,
) -> Vec<String> {
    format_paf_segment_with_comment(mi, opt, qname, qseq, comment, result, 0, 0)
}

/// Append PAF records to an existing buffer.
///
/// Records are appended with trailing newlines, matching the CLI output path.
#[allow(clippy::too_many_arguments)]
pub fn format_paf_segment_into(
    out: &mut String,
    mi: &MmIdx,
    opt: &MapOpt,
    qname: &str,
    qseq: &[u8],
    comment: Option<&str>,
    result: &MapResult,
    n_seg: i32,
    seg_idx: i32,
) {
    format_paf_segment_into_with_qname_suffix(
        out, mi, opt, qname, "", qseq, comment, result, n_seg, seg_idx,
    );
}

/// Append PAF records with a suffix written after the query name.
///
/// This keeps paired-end `/1` and `/2` output on the hot path allocation-free.
#[allow(clippy::too_many_arguments)]
pub fn format_paf_segment_into_with_qname_suffix(
    out: &mut String,
    mi: &MmIdx,
    opt: &MapOpt,
    qname: &str,
    qname_suffix: &str,
    qseq: &[u8],
    comment: Option<&str>,
    result: &MapResult,
    n_seg: i32,
    seg_idx: i32,
) {
    let qlen = qseq.len() as i32;
    if opt.flag.contains(MapFlags::OUT_JUNC) {
        let suffixed_qname;
        let qname = if qname_suffix.is_empty() {
            qname
        } else {
            suffixed_qname = format!("{}{}", qname, qname_suffix);
            &suffixed_qname
        };
        for r in &result.regs {
            if r.id == r.parent && r.mapq >= 10 {
                for line in format_junc(mi, qname, r) {
                    out.push_str(&line);
                    out.push('\n');
                }
            }
        }
        return;
    }
    if result.regs.is_empty() {
        if opt.flag.contains(MapFlags::PAF_NO_HIT) {
            paf::write_paf_into_with_qname_suffix(
                out,
                mi,
                qname,
                qname_suffix,
                qlen,
                None,
                opt.flag,
                result.rep_len,
                n_seg,
                seg_idx,
                comment,
            );
            out.push('\n');
        }
        return;
    }

    let needs_query_tag = opt
        .flag
        .intersects(MapFlags::OUT_MD | MapFlags::OUT_DS | MapFlags::OUT_CS);
    let mut qseq_enc: Option<Vec<u8>> = None;
    let mut qseq_rc: Option<Vec<u8>> = None;

    for r in result.regs.iter() {
        if opt.flag.contains(MapFlags::NO_PRINT_2ND) && r.id != r.parent {
            continue;
        }
        paf::write_paf_into_with_qname_suffix(
            out,
            mi,
            qname,
            qname_suffix,
            qlen,
            Some(r),
            opt.flag,
            result.rep_len,
            n_seg,
            seg_idx,
            None,
        );

        if needs_query_tag && r.extra.is_some() {
            let qstrand = opt.flag.contains(MapFlags::QSTRAND);
            if qseq_enc.is_none() {
                qseq_enc = Some(
                    qseq.iter()
                        .map(|&b| crate::seq::SEQ_NT4_TABLE[b as usize])
                        .collect(),
                );
            }
            let qseq_enc = qseq_enc.as_ref().unwrap();
            let aligned_qseq = if qstrand || !r.rev {
                qseq_enc.as_slice()
            } else {
                if qseq_rc.is_none() {
                    qseq_rc = Some(
                        qseq_enc
                            .iter()
                            .rev()
                            .map(|&c| if c < 4 { 3 - c } else { 4 })
                            .collect(),
                    );
                }
                qseq_rc.as_ref().unwrap().as_slice()
            };
            let qs = if qstrand || !r.rev { r.qs } else { qlen - r.qe };
            let qe = if qstrand || !r.rev { r.qe } else { qlen - r.qs };
            if qs >= 0 && qe > qs && (qe as usize) <= aligned_qseq.len() {
                let qsub = &aligned_qseq[qs as usize..qe as usize];
                if opt.flag.contains(MapFlags::OUT_MD) {
                    let md = if qstrand {
                        crate::format::cs::gen_md_qstrand(mi, r, qsub)
                    } else {
                        crate::format::cs::gen_md(mi, r, qsub)
                    };
                    if let Some(md_str) = md {
                        use std::fmt::Write;
                        write!(out, "\tMD:Z:{}", md_str).unwrap();
                    }
                } else if opt.flag.contains(MapFlags::OUT_DS) {
                    let ds = if qstrand {
                        crate::format::cs::gen_ds_qstrand(
                            mi,
                            r,
                            qsub,
                            !opt.flag.contains(MapFlags::OUT_CS_LONG),
                        )
                    } else {
                        crate::format::cs::gen_ds(
                            mi,
                            r,
                            qsub,
                            !opt.flag.contains(MapFlags::OUT_CS_LONG),
                        )
                    };
                    if let Some(ds_str) = ds {
                        use std::fmt::Write;
                        write!(out, "\tds:Z:{}", ds_str).unwrap();
                    }
                } else if opt.flag.contains(MapFlags::OUT_CS) {
                    let cs = if qstrand {
                        crate::format::cs::gen_cs_qstrand(
                            mi,
                            r,
                            qsub,
                            !opt.flag.contains(MapFlags::OUT_CS_LONG),
                        )
                    } else {
                        crate::format::cs::gen_cs(
                            mi,
                            r,
                            qsub,
                            !opt.flag.contains(MapFlags::OUT_CS_LONG),
                        )
                    };
                    if let Some(cs_str) = cs {
                        use std::fmt::Write;
                        write!(out, "\tcs:Z:{}", cs_str).unwrap();
                    }
                }
            }
        }
        if opt.flag.contains(MapFlags::COPY_COMMENT) {
            if let Some(comment) = comment.filter(|c| !c.is_empty()) {
                use std::fmt::Write;
                write!(out, "\t{}", comment).unwrap();
            }
        }
        out.push('\n');
    }
}

/// Format PAF for one segment of a multi-segment fragment.
///
/// # Parameters
/// * `mi` - minimap2 index
/// * `opt` - mapping parameters
/// * `qname` - query name
/// * `qseq` - query sequence for this segment (ASCII)
/// * `comment` - optional FASTA/FASTQ comment
/// * `result` - regions from `map_frag_queries` for this segment
/// * `n_seg` - total number of segments in the fragment (0 for single-segment)
/// * `seg_idx` - 0-based segment index within the fragment
pub fn format_paf_segment_with_comment(
    mi: &MmIdx,
    opt: &MapOpt,
    qname: &str,
    qseq: &[u8],
    comment: Option<&str>,
    result: &MapResult,
    n_seg: i32,
    seg_idx: i32,
) -> Vec<String> {
    let qlen = qseq.len() as i32;
    let mut lines = Vec::new();
    if opt.flag.contains(MapFlags::OUT_JUNC) {
        for r in &result.regs {
            if r.id == r.parent && r.mapq >= 10 {
                lines.extend(format_junc(mi, qname, r));
            }
        }
        return lines;
    }
    if result.regs.is_empty() {
        if opt.flag.contains(MapFlags::PAF_NO_HIT) {
            lines.push(paf::write_paf(
                mi,
                qname,
                qlen,
                None,
                opt.flag,
                result.rep_len,
                n_seg,
                seg_idx,
                comment,
            ));
        }
    } else {
        let needs_query_tag = opt
            .flag
            .intersects(MapFlags::OUT_MD | MapFlags::OUT_DS | MapFlags::OUT_CS);
        let mut qseq_enc: Option<Vec<u8>> = None;
        let mut qseq_rc: Option<Vec<u8>> = None;

        for r in result.regs.iter() {
            if opt.flag.contains(MapFlags::NO_PRINT_2ND) && r.id != r.parent {
                continue;
            }
            let mut line = paf::write_paf(
                mi,
                qname,
                qlen,
                Some(r),
                opt.flag,
                result.rep_len,
                n_seg,
                seg_idx,
                None,
            );

            // Append cs/MD tags if requested and CIGAR is available
            if needs_query_tag && r.extra.is_some() {
                let qstrand = opt.flag.contains(MapFlags::QSTRAND);
                if qseq_enc.is_none() {
                    qseq_enc = Some(
                        qseq.iter()
                            .map(|&b| crate::seq::SEQ_NT4_TABLE[b as usize])
                            .collect(),
                    );
                }
                let qseq_enc = qseq_enc.as_ref().unwrap();
                let aligned_qseq = if qstrand || !r.rev {
                    qseq_enc.as_slice()
                } else {
                    if qseq_rc.is_none() {
                        qseq_rc = Some(
                            qseq_enc
                                .iter()
                                .rev()
                                .map(|&c| if c < 4 { 3 - c } else { 4 })
                                .collect(),
                        );
                    }
                    qseq_rc.as_ref().unwrap().as_slice()
                };
                let qs = if qstrand || !r.rev { r.qs } else { qlen - r.qe };
                let qe = if qstrand || !r.rev { r.qe } else { qlen - r.qs };
                if qs >= 0 && qe > qs && (qe as usize) <= aligned_qseq.len() {
                    let qsub = &aligned_qseq[qs as usize..qe as usize];
                    if opt.flag.contains(MapFlags::OUT_MD) {
                        let md = if qstrand {
                            crate::format::cs::gen_md_qstrand(mi, r, qsub)
                        } else {
                            crate::format::cs::gen_md(mi, r, qsub)
                        };
                        if let Some(md_str) = md {
                            use std::fmt::Write;
                            write!(line, "\tMD:Z:{}", md_str).unwrap();
                        }
                    } else if opt.flag.contains(MapFlags::OUT_DS) {
                        let ds = if qstrand {
                            crate::format::cs::gen_ds_qstrand(
                                mi,
                                r,
                                qsub,
                                !opt.flag.contains(MapFlags::OUT_CS_LONG),
                            )
                        } else {
                            crate::format::cs::gen_ds(
                                mi,
                                r,
                                qsub,
                                !opt.flag.contains(MapFlags::OUT_CS_LONG),
                            )
                        };
                        if let Some(ds_str) = ds {
                            use std::fmt::Write;
                            write!(line, "\tds:Z:{}", ds_str).unwrap();
                        }
                    } else if opt.flag.contains(MapFlags::OUT_CS) {
                        let cs = if qstrand {
                            crate::format::cs::gen_cs_qstrand(
                                mi,
                                r,
                                qsub,
                                !opt.flag.contains(MapFlags::OUT_CS_LONG),
                            )
                        } else {
                            crate::format::cs::gen_cs(
                                mi,
                                r,
                                qsub,
                                !opt.flag.contains(MapFlags::OUT_CS_LONG),
                            )
                        };
                        if let Some(cs_str) = cs {
                            use std::fmt::Write;
                            write!(line, "\tcs:Z:{}", cs_str).unwrap();
                        }
                    }
                }
            }
            if opt.flag.contains(MapFlags::COPY_COMMENT) {
                if let Some(comment) = comment.filter(|c| !c.is_empty()) {
                    use std::fmt::Write;
                    write!(line, "\t{}", comment).unwrap();
                }
            }
            lines.push(line);
        }
    }
    lines
}

pub(crate) fn format_junc(mi: &MmIdx, qname: &str, r: &AlignReg) -> Vec<String> {
    let Some(ref p) = r.extra else {
        return Vec::new();
    };
    if !r.is_spliced || (p.trans_strand != 1 && p.trans_strand != 2) {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut t_off = r.rs;
    for &c in &p.cigar.0 {
        let op = c & 0xf;
        let len = (c >> 4) as i32;
        match op {
            0 | 2 | 7 | 8 => t_off += len,
            3 => {
                if len >= 2 {
                    let rev = (p.trans_strand == 2) ^ r.rev;
                    let mut donor = [4u8; 2];
                    let mut acceptor = [4u8; 2];
                    if !rev {
                        mi.getseq(r.rid as u32, t_off as u32, (t_off + 2) as u32, &mut donor);
                        mi.getseq(
                            r.rid as u32,
                            (t_off + len - 2) as u32,
                            (t_off + len) as u32,
                            &mut acceptor,
                        );
                    } else {
                        mi.getseq(
                            r.rid as u32,
                            t_off as u32,
                            (t_off + 2) as u32,
                            &mut acceptor,
                        );
                        mi.getseq(
                            r.rid as u32,
                            (t_off + len - 2) as u32,
                            (t_off + len) as u32,
                            &mut donor,
                        );
                        revcomp_splice(&mut donor);
                        revcomp_splice(&mut acceptor);
                    }
                    let score1 = match (donor[0], donor[1]) {
                        (2, 3) => 3,
                        (2, 1) => 2,
                        (0, 3) => 1,
                        _ => 0,
                    };
                    let score2 = match (acceptor[0], acceptor[1]) {
                        (0, 2) => 3,
                        (0, 1) => 1,
                        _ => 0,
                    };
                    lines.push(format!(
                        "{}\t{}\t{}\t{}\t{}\t{}",
                        mi.seqs[r.rid as usize].name,
                        t_off,
                        t_off + len,
                        qname,
                        score1 + score2,
                        if rev { '-' } else { '+' },
                    ));
                }
                t_off += len;
            }
            _ => {}
        }
    }
    lines
}

fn revcomp_splice(s: &mut [u8; 2]) {
    let c = if s[1] < 4 { 3 - s[1] } else { 4 };
    s[1] = if s[0] < 4 { 3 - s[0] } else { 4 };
    s[0] = c;
}

// Simple hash functions matching minimap2
fn hash_string(s: &[u8]) -> u32 {
    let mut h = 0u32;
    for &b in s {
        h = h.wrapping_mul(31).wrapping_add(b as u32);
    }
    h
}

fn wang_hash(mut key: u32) -> u32 {
    key = key.wrapping_add(!(key << 15));
    key ^= key >> 10;
    key = key.wrapping_add(key << 3);
    key ^= key >> 6;
    key = key.wrapping_add(!(key << 11));
    key ^= key >> 16;
    key
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flags::CigarOp;
    use crate::types::{AlignExtra, Cigar};

    const REVERSE_TEST_REF: &[u8] = b"CTCTCAAAGTGCTACTAGTCACTATTGGTGACCTGTATGCTCATCTTAACAGACCTAAACACACTGCCTAGGCCCTAGTGCCGATGAATTTCCCTCCCGACGAGTGACAGACTGTTACGCCGGTACCTAACCGTTGCGAGCGGCGCGGATAGGCAGGTCTCTGTAAGAA";

    fn make_test_data() -> (MmIdx, MapOpt) {
        let ref_seq = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
        let mi =
            MmIdx::build_from_str(10, 15, false, 14, &[ref_seq as &[u8]], Some(&["ref1"])).unwrap();
        let mut io = crate::options::IdxOpt::default();
        let mut mo = MapOpt::default();
        crate::options::set_opt(None, &mut io, &mut mo).unwrap();
        crate::options::mapopt_update(&mut mo, &mi);
        (mi, mo)
    }

    #[test]
    fn test_map_query_self() {
        let (mi, opt) = make_test_data();
        let query = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
        let result = map_query(&mi, &opt, "query1", query);
        // Self-mapping should produce at least one hit
        assert!(!result.regs.is_empty(), "Self-mapping should produce hits");
        assert_eq!(result.regs[0].rid, 0);
    }

    #[test]
    fn test_map_query_no_hit() {
        let (mi, opt) = make_test_data();
        let query = b"NNNNNNNNNNNNNNNN";
        let result = map_query(&mi, &opt, "query1", query);
        assert!(result.regs.is_empty());
    }

    #[test]
    fn test_map_fragment_with_empty_segment() {
        let (mi, opt) = make_test_data();
        let query = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
        for (segments, mapped_id) in [([&b""[..], &query[..]], 1), ([&query[..], &b""[..]], 0)] {
            let results = map_frag_queries(&mi, &opt, "pair", &segments);
            assert_eq!(results.len(), 2);
            assert!(results[1 - mapped_id].regs.is_empty());
            assert!(!results[mapped_id].regs.is_empty());
            assert!(results[mapped_id]
                .regs
                .iter()
                .all(|reg| reg.rid == 0 && reg.seg_id as usize == mapped_id));
        }
    }

    #[test]
    fn unmapped_fragments_keep_repeat_length_and_gap() {
        let reference = b"ACGT".repeat(150);
        let query = b"ACGT".repeat(25);
        let mi = MmIdx::build_from_str(11, 21, false, 10, &[&reference], Some(&["ref"])).unwrap();
        let opt = MapOpt {
            flag: MapFlags::SR | MapFlags::HEAP_SORT,
            mid_occ: 1,
            max_occ: 2,
            occ_dist: 0,
            q_occ_frac: 0.0,
            max_gap_ref: 123,
            ..MapOpt::default()
        };
        let result = map_query(&mi, &opt, "r", &query);
        assert!(result.regs.is_empty());
        assert_eq!(result.rep_len, 98);
        assert_eq!(result.frag_gap, 123);

        for result in map_frag_queries(&mi, &opt, "r", &[&query, &query]) {
            assert!(result.regs.is_empty());
            assert_eq!(result.rep_len, 196);
            assert_eq!(result.frag_gap, 123);
        }
    }

    #[test]
    fn qstrand_with_heap_flag_maps_reverse_alignment() {
        let reference = REVERSE_TEST_REF;
        let mi = MmIdx::build_from_str(5, 15, false, 10, &[reference], Some(&["ref"])).unwrap();
        let opt = MapOpt {
            flag: MapFlags::QSTRAND | MapFlags::HEAP_SORT | MapFlags::CIGAR,
            mid_occ: 10,
            ..MapOpt::default()
        };
        let mut query = reference[19..131].to_vec();
        crate::seq::revcomp_ascii(&mut query);
        let result = map_query(&mi, &opt, "r", &query);
        let r = &result.regs[0];
        let ref_len = reference.len() as i32;
        assert_eq!(
            (ref_len - r.re, ref_len - r.rs, r.qs, r.qe, r.rev),
            (19, 131, 0, 112, true)
        );
    }

    #[test]
    fn short_read_extension_handles_large_end_bonus() {
        let reference = REVERSE_TEST_REF;
        let mi = MmIdx::build_from_str(5, 15, false, 10, &[reference], Some(&["ref"])).unwrap();
        let opt = MapOpt {
            flag: MapFlags::SR | MapFlags::CIGAR,
            end_bonus: i32::MAX,
            mid_occ: 10,
            ..MapOpt::default()
        };
        let mut query = reference[19..131].to_vec();
        crate::seq::revcomp_ascii(&mut query);
        let result = map_query(&mi, &opt, "r", &query);
        let r = &result.regs[0];
        assert_eq!((r.rs, r.re, r.qs, r.qe, r.rev), (19, 131, 0, 112, true));
    }

    #[test]
    fn test_map_query_rechains_when_first_pass_has_no_anchors() {
        let motif = b"ACGTTGCATGTCAGTACCGATGCTAGTCGATCGTACGA";
        let mut ref_seq = Vec::new();
        for _ in 0..5 {
            ref_seq.extend_from_slice(motif);
        }
        let mi = MmIdx::build_from_str(5, 3, false, 10, &[&ref_seq], Some(&["ref1"])).unwrap();
        let mut opt = MapOpt::default();
        opt.mid_occ = 1;
        opt.max_occ = 100;
        opt.max_max_occ = 100;
        opt.occ_dist = 0;
        opt.min_cnt = 1;
        opt.min_chain_score = 1;
        opt.sdust_thres = 0;

        let rescued = map_query(&mi, &opt, "read1", motif);

        assert!(
            !rescued.regs.is_empty(),
            "max_occ rechain should rescue repetitive reads after empty first-pass anchors"
        );
    }

    #[test]
    fn test_map_query_rmq_keeps_empty_first_pass_behavior() {
        let motif = b"ACGTTGCATGTCAGTACCGATGCTAGTCGATCGTACGA";
        let mut ref_seq = Vec::new();
        for _ in 0..5 {
            ref_seq.extend_from_slice(motif);
        }
        let mi = MmIdx::build_from_str(5, 3, false, 10, &[&ref_seq], Some(&["ref1"])).unwrap();
        let mut opt = MapOpt::default();
        opt.flag |= MapFlags::RMQ;
        opt.mid_occ = 1;
        opt.max_occ = 100;
        opt.max_max_occ = 100;
        opt.occ_dist = 0;
        opt.min_cnt = 1;
        opt.min_chain_score = 1;
        opt.sdust_thres = 0;

        let result = map_query(&mi, &opt, "read1", motif);

        assert!(result.regs.is_empty());
        assert!(result.rep_len > 0);
    }

    #[test]
    fn test_map_query_empty() {
        let (mi, opt) = make_test_data();
        let result = map_query(&mi, &opt, "query1", b"");
        assert!(result.regs.is_empty());
    }

    #[test]
    fn test_format_paf() {
        let (mi, opt) = make_test_data();
        let query = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
        let result = map_query(&mi, &opt, "query1", query);
        let lines = format_paf(&mi, &opt, "query1", query, &result);
        assert!(!lines.is_empty());
        // Check PAF format: should have at least 12 tab-separated fields
        let fields: Vec<&str> = lines[0].split('\t').collect();
        assert!(
            fields.len() >= 12,
            "PAF should have >=12 fields, got {}",
            fields.len()
        );
        assert_eq!(fields[0], "query1");
        assert_eq!(fields[5], "ref1");
    }

    #[test]
    fn test_format_paf_copy_comment_after_tags() {
        let (mi, mut opt) = make_test_data();
        opt.flag |= MapFlags::CIGAR | MapFlags::OUT_CG | MapFlags::OUT_CS | MapFlags::COPY_COMMENT;
        let query = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
        let result = map_query(&mi, &opt, "query1", query);
        let lines =
            format_paf_with_comment(&mi, &opt, "query1", query, Some("comment text"), &result);
        assert!(!lines.is_empty());
        assert!(lines[0].contains("\tcs:Z:"));
        assert!(lines[0].ends_with("\tcomment text"));
    }

    #[test]
    fn test_est_err_gate_treats_sr_rna_like_upstream() {
        assert!(should_estimate_error(MapFlags::empty(), true));
        assert!(should_estimate_error(MapFlags::SR_RNA, true));
        assert!(!should_estimate_error(MapFlags::SR, true));
        assert!(!should_estimate_error(MapFlags::QSTRAND, true));
        assert!(!should_estimate_error(MapFlags::empty(), false));
    }

    #[test]
    fn test_format_paf_qstrand_cs_uses_query_strand_and_reversed_reference() {
        let mi = MmIdx::build_from_str(5, 5, false, 10, &[b"AAAACCGG" as &[u8]], Some(&["ref1"]))
            .unwrap();
        let mut opt = MapOpt::default();
        opt.flag |= MapFlags::QSTRAND | MapFlags::CIGAR | MapFlags::OUT_CS;
        let mut r = AlignReg::default();
        r.rid = 0;
        r.rs = 0;
        r.re = 8;
        r.qs = 0;
        r.qe = 8;
        r.rev = true;
        r.id = 0;
        r.parent = 0;
        r.sam_pri = true;
        r.mapq = 60;
        r.cnt = 1;
        r.score = 14;
        r.mlen = 7;
        r.blen = 8;
        let mut extra = AlignExtra::default();
        extra.cigar = Cigar(vec![(8u32 << 4) | CigarOp::Match as u32]);
        r.extra = Some(Box::new(extra));
        let result = MapResult {
            regs: vec![r],
            rep_len: -1,
            frag_gap: 0,
        };

        let lines = format_paf(&mi, &opt, "read1", b"CCGGTTTA", &result);

        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("\tcs:Z::7*ta"), "{}", lines[0]);
    }

    #[test]
    fn test_format_write_junc() {
        let mi = MmIdx::build_from_str(
            5,
            3,
            false,
            14,
            &[b"ACGTGTCCAGACGT" as &[u8]],
            Some(&["ref1"]),
        )
        .unwrap();
        let mut opt = MapOpt::default();
        opt.flag |= MapFlags::OUT_JUNC | MapFlags::CIGAR;
        let mut r = AlignReg::default();
        r.rid = 0;
        r.rs = 0;
        r.re = 14;
        r.qs = 0;
        r.qe = 8;
        r.id = 0;
        r.parent = 0;
        r.mapq = 60;
        r.is_spliced = true;
        let mut extra = AlignExtra::default();
        extra.trans_strand = 1;
        extra.cigar = Cigar(vec![
            (4u32 << 4) | CigarOp::Match as u32,
            (6u32 << 4) | CigarOp::NSkip as u32,
            (4u32 << 4) | CigarOp::Match as u32,
        ]);
        r.extra = Some(Box::new(extra));
        let result = MapResult {
            regs: vec![r],
            rep_len: 0,
            frag_gap: 0,
        };

        let lines = format_paf(&mi, &opt, "read1", b"ACGTACGT", &result);
        assert_eq!(lines, vec!["ref1\t4\t10\tread1\t6\t+".to_string()]);
    }

    #[test]
    fn test_dust_minimizers_removes_low_complexity_hits() {
        let mut minimizers = vec![
            Mm128::new((123u64 << 8) | 15, 20u64 << 1),
            Mm128::new((456u64 << 8) | 15, 80u64 << 1),
        ];
        let before = minimizers.len();
        dust_minimizers(
            &mut minimizers,
            b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
            20,
        );
        assert!(minimizers.len() < before);
    }

    #[test]
    fn test_collect_fragment_minimizers_offsets_before_dust() {
        let mi = MmIdx::build_from_str(
            5,
            5,
            false,
            10,
            &[b"ACGTACGTACGTACGTACGTACGTACGTACGT" as &[u8]],
            Some(&["ref1"]),
        )
        .unwrap();
        let mut opt = MapOpt::default();
        opt.sdust_thres = 20;
        let q0 = b"ACGTACGTACGTACGTACGTACGTACGTACGT";
        let q1 = b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
        let qlens = [q0.len() as i32, q1.len() as i32];

        let mv = collect_fragment_minimizers(&mi, &opt, &[q0, q1], &qlens);

        assert!(
            mv.iter().any(|m| (m.y >> 32) as u32 == 1),
            "later-segment minimizers should be dusted after cumulative offset is applied"
        );
    }

    #[test]
    fn test_non_cigar_chain_only_regs_are_not_post_filtered() {
        let mut opt = MapOpt::default();
        opt.min_cnt = 2;
        opt.min_chain_score = 1;
        opt.pri_ratio = 0.8;
        opt.a = 2;
        opt.b = 4;

        let mut regs = vec![AlignReg {
            id: 0,
            parent: 0,
            score: 40,
            score0: 40,
            cnt: 1,
            as_: 0,
            qs: 10,
            qe: 31,
            rs: 10,
            re: 31,
            ..Default::default()
        }];

        hit::set_parent(
            opt.mask_level,
            opt.mask_len,
            &mut regs,
            opt.a * 2 + opt.b,
            opt.flag.contains(MapFlags::HARD_MLEVEL),
            opt.alt_drop,
        );
        hit::set_mapq(&mut regs, opt.min_chain_score, opt.a, 0, false, false);
        hit::sync_regs(&mut regs);

        let mut incorrectly_filtered = regs.clone();
        hit::filter_regs(&opt, 40, &mut incorrectly_filtered);
        assert!(incorrectly_filtered.is_empty());
        assert_eq!(regs.len(), 1);
    }

    #[test]
    fn test_mapq_stage_does_not_resync_regs_like_upstream() {
        let mut regs = vec![AlignReg {
            id: 5,
            parent: 2,
            score: 40,
            score0: 40,
            cnt: 3,
            mlen: 30,
            blen: 30,
            sam_pri: true,
            ..Default::default()
        }];

        hit::set_mapq(&mut regs, 20, 2, 0, false, false);

        assert_eq!(regs[0].id, 5);
        assert_eq!(regs[0].parent, 2);
        assert!(regs[0].sam_pri);
    }

    #[test]
    fn test_map_with_preset() {
        let ref_seq = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
        let mut io = crate::options::IdxOpt::default();
        let mut mo = MapOpt::default();
        crate::options::set_opt(Some("map-ont"), &mut io, &mut mo).unwrap();

        let mi = MmIdx::build_from_str(
            io.w as i32,
            io.k as i32,
            false,
            io.bucket_bits as i32,
            &[ref_seq as &[u8]],
            Some(&["chr1"]),
        )
        .unwrap();
        crate::options::mapopt_update(&mut mo, &mi);

        let query = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
        let result = map_query(&mi, &mo, "read1", query);
        assert!(!result.regs.is_empty());
    }

    #[test]
    fn test_fragment_rmq_uses_rmq_chaining() {
        let (mi, mut opt) = make_test_data();
        opt.flag |= MapFlags::RMQ;
        let q0 = b"ACGTACGTACGTACGTACGTACGTACGTACGT";
        let q1 = b"ACGTACGTACGTACGTACGTACGTACGTACGT";
        let qlens = [q0.len() as i32, q1.len() as i32];
        let qlen_sum: i32 = qlens.iter().sum();

        let frag = chain_fragment(&mi, &opt, "pair", &[q0, q1], &qlens);

        let mut mv = collect_fragment_minimizers(&mi, &opt, &[q0, q1], &qlens);
        if opt.q_occ_frac > 0.0 {
            seed::seed_mz_flt(&mut mv, opt.mid_occ, opt.q_occ_frac);
        }
        let seed_result = seed::collect_matches(
            &mi,
            &mv,
            qlen_sum,
            opt.mid_occ,
            opt.max_max_occ,
            opt.occ_dist,
        );
        let mut anchors = expand_seed_anchors(
            &mi,
            &opt,
            &seed_result.seeds,
            seed_result.n_a,
            Some("pair"),
            qlen_sum,
        );
        sort_seed_anchors(&opt, &mut anchors);
        let chn_pen_gap = (opt.chain_gap_scale as f64 * 0.01 * mi.k as f64) as f32;
        let chn_pen_skip = (opt.chain_skip_scale as f64 * 0.01 * mi.k as f64) as f32;
        let rmq = chain::rmq::lchain_rmq(
            opt.max_gap,
            opt.rmq_inner_dist,
            opt.bw,
            opt.max_chain_skip,
            opt.rmq_size_cap,
            opt.min_cnt,
            opt.min_chain_score,
            chn_pen_gap,
            chn_pen_skip,
            &anchors,
        )
        .unwrap();

        assert_eq!(frag.chains, rmq.chains);
        assert_eq!(frag.anchors, rmq.anchors);
    }

    #[test]
    fn test_chain_fragment_rechains_when_first_pass_has_no_anchors() {
        let motif = b"ACGTTGCATGTCAGTACCGATGCTAGTCGATCGTACGA";
        let mut ref_seq = Vec::new();
        for _ in 0..5 {
            ref_seq.extend_from_slice(motif);
        }
        let mi = MmIdx::build_from_str(5, 3, false, 10, &[&ref_seq], Some(&["ref1"])).unwrap();
        let mut opt = MapOpt::default();
        opt.mid_occ = 1;
        opt.max_occ = 100;
        opt.max_max_occ = 100;
        opt.occ_dist = 0;
        opt.min_cnt = 1;
        opt.min_chain_score = 1;
        opt.sdust_thres = 0;
        let q0 = &motif[..20];
        let q1 = &motif[20..];
        let qlens = [q0.len() as i32, q1.len() as i32];

        let frag = chain_fragment(&mi, &opt, "pair", &[q0, q1], &qlens);

        assert!(
            !frag.chains.is_empty(),
            "max_occ rechain should rescue fragment chaining after empty first-pass anchors"
        );
    }

    #[test]
    fn test_normal_paired_end_path_pairs_after_alignment() {
        let ref_seq = b"ACGTTGCATGTCAGTACCGATGCTAGTCGATCGTACGATGCTAGCATCGATCGTACGATCGATGCTAGCATGCTAGTCAGTACGATCGATGCTAGCATCGATGCTAGTCGAT";
        let mi =
            MmIdx::build_from_str(5, 5, false, 14, &[ref_seq as &[u8]], Some(&["ref1"])).unwrap();
        let mut io = crate::options::IdxOpt::default();
        let mut opt = MapOpt::default();
        crate::options::set_opt(None, &mut io, &mut opt).unwrap();
        crate::options::mapopt_update(&mut opt, &mi);
        opt.flag |= MapFlags::CIGAR;
        opt.pe_ori = 1;
        opt.max_gap_ref = 1000;
        let q0 = &ref_seq[8..56];
        let q1 = &ref_seq[64..112];

        let results = map_frag_queries(&mi, &opt, "pair", &[q0, q1]);

        assert_eq!(results.len(), 2);
        assert!(!results[0].regs.is_empty());
        assert!(!results[1].regs.is_empty());
        assert!(
            results
                .iter()
                .all(|result| result.regs.iter().any(|r| r.proper_frag)),
            "normal paired-end path should run pe::pair after CIGAR alignment"
        );
    }

    #[test]
    fn test_weak_pairing_maps_segments_independently_before_pairing() {
        let (mi, mut opt) = make_test_data();
        opt.flag |= MapFlags::CIGAR | MapFlags::WEAK_PAIRING;
        opt.pe_ori = 1;
        opt.max_gap_ref = 1234;
        opt.best_n = 5;
        let q0 = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
        let q1 = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";

        let weak = map_frag_queries(&mi, &opt, "pair", &[q0, q1]);
        let single0 = map_query(&mi, &opt, "pair", q0);
        let single1 = map_query(&mi, &opt, "pair", q1);

        assert_eq!(weak.len(), 2);
        assert!(!weak[0].regs.is_empty());
        assert!(!weak[1].regs.is_empty());
        assert!(weak[0].regs.iter().all(|r| !r.seg_split && r.seg_id == 0));
        assert!(weak[1].regs.iter().all(|r| !r.seg_split && r.seg_id == 0));
        assert_eq!(weak[0].regs.len(), single0.regs.len());
        assert_eq!(weak[1].regs.len(), single1.regs.len());
        for (a, b) in weak[0].regs.iter().zip(single0.regs.iter()) {
            assert_eq!(
                (a.rid, a.rs, a.re, a.qs, a.qe, a.rev),
                (b.rid, b.rs, b.re, b.qs, b.qe, b.rev)
            );
        }
        for (a, b) in weak[1].regs.iter().zip(single1.regs.iter()) {
            assert_eq!(
                (a.rid, a.rs, a.re, a.qs, a.qe, a.rev),
                (b.rid, b.rs, b.re, b.qs, b.qe, b.rev)
            );
        }
    }

    #[test]
    fn test_weak_pairing_takes_precedence_over_independent_seg_like_upstream() {
        let (mi, mut opt) = make_test_data();
        opt.flag |= MapFlags::CIGAR | MapFlags::WEAK_PAIRING | MapFlags::INDEPEND_SEG;
        opt.pe_ori = 1;
        opt.max_gap_ref = 1234;
        opt.best_n = 5;
        let q0 = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
        let q1 = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";

        let both_flags = map_frag_queries(&mi, &opt, "pair", &[q0, q1]);
        let mut weak_only_opt = opt.clone();
        weak_only_opt.flag.remove(MapFlags::INDEPEND_SEG);
        let weak_only = map_frag_queries(&mi, &weak_only_opt, "pair", &[q0, q1]);

        assert_eq!(both_flags.len(), weak_only.len());
        for (a_result, b_result) in both_flags.iter().zip(weak_only.iter()) {
            assert_eq!(a_result.regs.len(), b_result.regs.len());
            for (a, b) in a_result.regs.iter().zip(b_result.regs.iter()) {
                assert_eq!(
                    (
                        a.rid,
                        a.rs,
                        a.re,
                        a.qs,
                        a.qe,
                        a.rev,
                        a.proper_frag,
                        a.pe_thru
                    ),
                    (
                        b.rid,
                        b.rs,
                        b.re,
                        b.qs,
                        b.qe,
                        b.rev,
                        b.proper_frag,
                        b.pe_thru
                    )
                );
            }
        }
    }
}
