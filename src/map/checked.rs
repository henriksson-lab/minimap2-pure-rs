use super::{map_frag_queries, map_query, MapResult};
use crate::flags::{IdxFlags, MapFlags};
use crate::index::MmIdx;
use crate::options::{check_opt, IdxOpt, MapOpt};
use crate::types::MM_MAX_SEG;

/// A checked, immutable view of the public index and options. Construction
/// scans the reference storage and all buckets once. Reuse the view for a
/// batch of queries so only the length checks run per query.
pub struct CheckedMapper<'a> {
    mi: &'a MmIdx,
    opt: &'a MapOpt,
    longest: i32,
}

impl<'a> CheckedMapper<'a> {
    /// Check dimensions, stored positions, reference ranges and scoring
    /// parameters. Does not verify that the index hashes match its sequences.
    pub fn new(mi: &'a MmIdx, opt: &'a MapOpt) -> Result<Self, String> {
        if !crate::sketch::valid_sketch_parameters(mi.w, mi.k)
            || !(0..=2 * mi.k).contains(&mi.bucket_bits)
            || 1usize.checked_shl(mi.bucket_bits as u32) != Some(mi.buckets.len())
        {
            return Err("invalid sketch parameters or bucket table size".into());
        }
        check_options(mi, opt)?;
        let longest = check_references(mi)?;
        check_buckets(mi)?;
        Ok(Self { mi, opt, longest })
    }

    /// Map one named query. The empty name denotes an anonymous query.
    pub fn try_map_named(&self, name: &str, seq: &[u8]) -> Result<MapResult, String> {
        self.check_lengths(&[seq])?;
        Ok(map_query(self.mi, self.opt, name, seq))
    }

    /// Map a fragment after checking all segment lengths and their sum.
    pub fn try_map_frag_queries(
        &self,
        name: &str,
        seqs: &[&[u8]],
    ) -> Result<Vec<MapResult>, String> {
        self.check_lengths(seqs)?;
        Ok(map_frag_queries(self.mi, self.opt, name, seqs))
    }

    pub(crate) fn check_lengths(&self, seqs: &[&[u8]]) -> Result<(), String> {
        if seqs.len() > MM_MAX_SEG {
            return Err("too many query segments".into());
        }
        let len = seqs
            .iter()
            .try_fold(0i32, |n, s| n.checked_add(i32::try_from(s.len()).ok()?))
            .ok_or("query length exceeds signed coordinate range")?;

        // Extension, paired-end distance and score calculations use i32.
        // Check the largest possible coordinates before entering those paths.
        let opt = self.opt;
        let gap = opt.max_gap_ref.max(opt.max_gap).max(opt.anchor_ext_len);
        let tail = i64::from(len) * (1 + i64::from(opt.a)) + i64::from(opt.end_bonus.max(0));
        let drop = i64::from(len.max(self.longest)) * i64::from(opt.e) + i64::from(opt.zdrop);
        if i64::from(self.longest) + tail.max(i64::from(gap)) > i64::from(i32::MAX)
            || len.checked_add(gap).is_none()
            || len.checked_mul(opt.b.max(opt.transition.abs())).is_none()
            || drop > i64::from(i32::MAX)
        {
            return Err("query and scoring parameters exceed signed coordinate range".into());
        }
        Ok(())
    }
}

/// Checked counterpart of [`map_query`]. For multiple calls use [`CheckedMapper`].
pub fn try_map_query(
    mi: &MmIdx,
    opt: &MapOpt,
    name: &str,
    seq: &[u8],
) -> Result<MapResult, String> {
    CheckedMapper::new(mi, opt)?.try_map_named(name, seq)
}

/// Checked counterpart of [`map_frag_queries`]. Scans the index once per call.
pub fn try_map_frag_queries(
    mi: &MmIdx,
    opt: &MapOpt,
    name: &str,
    seqs: &[&[u8]],
) -> Result<Vec<MapResult>, String> {
    CheckedMapper::new(mi, opt)?.try_map_frag_queries(name, seqs)
}

fn check_options(mi: &MmIdx, opt: &MapOpt) -> Result<(), String> {
    let io = IdxOpt {
        k: mi.k as i16,
        w: mi.w as i16,
        flag: mi.flag,
        ..IdxOpt::default()
    };
    check_opt(&io, opt)?;
    // check_opt checks the gap sums. Also check each conversion to i8 and
    // the multiplications done before alignment. Splice presets allow e2=0.
    if opt.a <= 0
        || opt.e2 < 0
        || opt.q2 <= 0
        || (opt.flag.contains(MapFlags::SPLICE) && opt.q2 <= opt.q + opt.e)
        || [
            opt.a,
            opt.b,
            opt.transition,
            opt.noncan,
            opt.junc_bonus,
            opt.junc_pen,
        ]
        .iter()
        .any(|&x| !(-127..=127).contains(&x))
        || opt.min_chain_score < 0
        || opt.min_chain_score.checked_mul(opt.a.max(2)).is_none()
        || opt.zdrop_inv < 0
        || opt.pe_bonus < 0
        || opt.end_bonus < -1
    {
        return Err("invalid mapping scores or gap penalties".into());
    }
    if opt.bw < 0
        || opt.bw_long > i32::MAX / 2
        || opt.max_gap < 0
        || opt.sdust_thres > i32::MAX / 64
        || opt.max_chain_iter < 0
        || opt.anchor_ext_len < 0
        || [
            opt.pri_ratio,
            opt.chain_gap_scale,
            opt.chain_skip_scale,
            opt.alt_drop,
            opt.mask_level,
            opt.max_clip_ratio,
            opt.rank_frac,
            opt.rmq_rescue_ratio,
            opt.q_occ_frac,
        ]
        .iter()
        .any(|x| !x.is_finite())
        || opt.chain_skip_scale < 0.0
        || opt.chain_gap_scale < 0.0
    {
        return Err("invalid mapping distances or chain parameters".into());
    }
    Ok(())
}

fn check_references(mi: &MmIdx) -> Result<i32, String> {
    let mut end = 0usize;
    let mut longest = 0;
    if mi.seqs.len() > i32::MAX as usize {
        return Err("too many references".into());
    }
    for (rid, s) in mi.seqs.iter().enumerate() {
        if s.offset != end as u64 || s.len > i32::MAX as u32 {
            return Err("invalid reference offset or length".into());
        }
        end = end
            .checked_add(s.len as usize)
            .ok_or("reference length overflow")?;
        longest = longest.max(s.len as i32);
        let range = 0..=s.len as i32;
        if let Some(juncs) = mi.junc_db.as_ref().and_then(|db| db.juncs.get(rid)) {
            if juncs
                .iter()
                .any(|j| j.st < 0 || j.st >= j.en || !range.contains(&j.en))
            {
                return Err("invalid junction interval".into());
            }
        }
        if let Some(jumps) = mi.jump_db.as_ref().and_then(|db| db.jumps.get(rid)) {
            if jumps
                .iter()
                .any(|j| !range.contains(&j.off) || !range.contains(&j.off2))
            {
                return Err("invalid jump coordinates".into());
            }
        }
    }
    if !mi.flag.contains(IdxFlags::NO_SEQ) {
        if mi.packed_seq.len() < end.div_ceil(8) {
            return Err("missing packed reference bases".into());
        }
        if (0..end).any(|i| crate::seq::packed::seq4_get(&mi.packed_seq, i) > 4) {
            return Err("invalid packed reference symbol".into());
        }
    }
    Ok(longest)
}

fn check_buckets(mi: &MmIdx) -> Result<(), String> {
    let check_position = |val: u64| {
        let pos = (val as u32) >> 1;
        mi.seqs
            .get((val >> 32) as usize)
            .is_some_and(|s| pos < s.len && pos + 1 >= mi.k as u32)
    };
    for bucket in &mi.buckets {
        if !bucket.p.iter().copied().all(check_position) {
            return Err("bucket position outside reference".into());
        }
        let Some(h) = &bucket.h else { continue };
        for (&key, &val) in h {
            if key & 1 != 0 {
                if !check_position(val) {
                    return Err("singleton position outside reference".into());
                }
            } else {
                let offset = (val >> 32) as usize;
                let count = val as u32;
                if !(2..=i32::MAX as u32).contains(&count)
                    || bucket
                        .p
                        .get(offset..)
                        .is_none_or(|p| p.len() < count as usize)
                {
                    return Err("invalid bucket position range".into());
                }
            }
        }
    }
    Ok(())
}
