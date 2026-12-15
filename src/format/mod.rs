pub mod cs;
pub mod paf;
pub mod sam;

use crate::flags::{CigarOp, MapFlags};
use crate::index::MmIdx;
use crate::types::{AlignReg, Cigar};

/// A record cannot be rendered with the supplied query and index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FormatError {
    #[error("unknown reference id {0}")]
    ReferenceId(i32),
    #[error("reference interval is outside the sequence or cannot be represented")]
    ReferenceSpan,
    #[error("query interval is outside the sequence or cannot be represented")]
    QuerySpan,
    #[error("query must be ASCII")]
    Query,
    #[error("qualities must be empty or ASCII with the same length as the query")]
    Quality,
    #[error("invalid fragment segment index or count")]
    Segment,
    #[error("CIGAR contains an invalid operation or disagrees with the region")]
    Cigar,
    #[error("invalid alignment counts")]
    Counts,
    #[error("requested tags require packed reference bases")]
    ReferenceBases,
}

pub(crate) fn query_length(seq: &[u8]) -> Result<i32, FormatError> {
    if !seq.is_ascii() {
        return Err(FormatError::Query);
    }
    i32::try_from(seq.len()).map_err(|_| FormatError::QuerySpan)
}

/// Check a mapped record before using the buffer-based or infallible writers.
///
/// The reference ID must exist in this index. Intervals must be ordered and
/// in bounds. A region CIGAR covers both aligned intervals exactly and uses
/// positive M/I/D/N/=/X runs. The writers derive clipping from the query
/// coordinates. Counts must fit the tag arithmetic. Supply the output flags
/// to also check reference storage for tags that read bases.
pub fn validate_record(
    mi: &MmIdx,
    r: &AlignReg,
    qlen: i32,
    flag: MapFlags,
) -> Result<(), FormatError> {
    let reference = mi
        .seqs
        .get(r.rid as usize)
        .ok_or(FormatError::ReferenceId(r.rid))?;
    if r.qs < 0 || r.qs > r.qe || r.qe > qlen {
        return Err(FormatError::QuerySpan);
    }
    if r.rs < 0
        || r.rs > r.re
        || r.rs == i32::MAX
        || r.re as u32 > reference.len
        || (r.rev && flag.contains(MapFlags::QSTRAND) && reference.len > i32::MAX as u32)
    {
        return Err(FormatError::ReferenceSpan);
    }
    if r.mlen < 0 || r.mlen > r.blen {
        return Err(FormatError::Counts);
    }
    let Some(extra) = &r.extra else {
        return Ok(());
    };

    // Keep cumulative lengths wide until both spans and the tag counts agree.
    let (mut q, mut t, mut block) = (i64::from(r.qs), i64::from(r.rs), 0i64);
    for &word in &extra.cigar.0 {
        let (op, len) = Cigar::try_decode(word).ok_or(FormatError::Cigar)?;
        let len = i64::from(len);
        match op {
            CigarOp::Match | CigarOp::EqMatch | CigarOp::XMismatch => {
                q += len;
                t += len;
            }
            CigarOp::Ins => q += len,
            CigarOp::Del | CigarOp::NSkip => t += len,
            _ => return Err(FormatError::Cigar),
        }
        if len == 0 || q > i64::from(r.qe) || t > i64::from(r.re) {
            return Err(FormatError::Cigar);
        }
        if op != CigarOp::NSkip {
            block += len;
        }
    }
    if q != i64::from(r.qe) || t != i64::from(r.re) {
        return Err(FormatError::Cigar);
    }
    if block == 0
        || block > i64::from(i32::MAX)
        || block != i64::from(r.blen) + i64::from(extra.n_ambi)
    {
        return Err(FormatError::Counts);
    }

    if flag.intersects(MapFlags::OUT_MD | MapFlags::OUT_CS | MapFlags::OUT_DS | MapFlags::OUT_JUNC)
    {
        let end = reference.offset.checked_add(u64::from(reference.len));
        if end.is_none_or(|end| end.div_ceil(8) > mi.packed_seq.len() as u64) {
            return Err(FormatError::ReferenceBases);
        }
    }
    Ok(())
}
