pub mod cs;
pub mod paf;
pub mod sam;

use crate::flags::{CigarOp, MapFlags};
use crate::index::MmIdx;
use crate::types::{AlignReg, Cigar, IdxSeq};

/// A record cannot be rendered with the supplied query and index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum FormatError {
    #[error("unknown reference id {0}")]
    ReferenceId(i32),
    #[error("reference interval is outside the sequence or cannot be represented")]
    ReferenceSpan,
    #[error("query interval is outside the sequence or cannot be represented")]
    QuerySpan,
    #[error("query must be ASCII without field separators")]
    Query,
    #[error("qualities must be empty or ASCII with the same length as the query and no field separators")]
    Quality,
    #[error("invalid fragment segment index or count")]
    Segment,
    #[error("query or reference name contains a record delimiter")]
    Name,
    #[error("comment contains a line break or null byte")]
    Comment,
    #[error("CIGAR contains an invalid operation or disagrees with the region")]
    Cigar,
    #[error("invalid alignment counts")]
    Counts,
    #[error("requested tags require packed reference bases")]
    ReferenceBases,
}

pub(crate) fn query_length(seq: &[u8]) -> Result<i32, FormatError> {
    if !valid_sequence_field(seq) {
        return Err(FormatError::Query);
    }
    i32::try_from(seq.len()).map_err(|_| FormatError::QuerySpan)
}

pub(crate) fn valid_sequence_field(bytes: &[u8]) -> bool {
    bytes.is_ascii()
        && !bytes
            .iter()
            .any(|&b| matches!(b, b'\t' | b'\r' | b'\n' | 0))
}

fn validate_name(name: &str) -> Result<(), FormatError> {
    if name.bytes().any(|b| matches!(b, b'\t' | b'\r' | b'\n' | 0)) {
        return Err(FormatError::Name);
    }
    Ok(())
}

pub(crate) fn validate_record_text(
    name: &str,
    comment: Option<&str>,
    flag: MapFlags,
) -> Result<(), FormatError> {
    validate_name(name)?;
    if flag.contains(MapFlags::COPY_COMMENT)
        && comment.is_some_and(|s| s.bytes().any(|b| matches!(b, b'\r' | b'\n' | 0)))
    {
        return Err(FormatError::Comment);
    }
    Ok(())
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
    let reference = validate_record_bounds(mi, r, qlen, flag)?;
    validate_name(&reference.name)?;
    let Some(extra) = &r.extra else {
        return Ok(());
    };

    validate_cigar(r, extra)?;

    if flag.intersects(MapFlags::OUT_MD | MapFlags::OUT_CS | MapFlags::OUT_DS | MapFlags::OUT_JUNC)
    {
        let end = reference.offset.checked_add(u64::from(reference.len));
        if end.is_none_or(|end| end.div_ceil(8) > mi.packed_seq.len() as u64) {
            return Err(FormatError::ReferenceBases);
        }
    }
    Ok(())
}

pub(crate) fn validate_record_bounds<'a>(
    mi: &'a MmIdx,
    r: &AlignReg,
    qlen: i32,
    flag: MapFlags,
) -> Result<&'a IdxSeq, FormatError> {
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
    if r.mlen < 0
        || r.mlen > r.blen
        || r.extra
            .as_ref()
            .is_some_and(|p| i64::from(r.blen) + i64::from(p.n_ambi) > i64::from(i32::MAX))
    {
        return Err(FormatError::Counts);
    }
    Ok(reference)
}

pub(crate) fn validate_cigar(
    r: &AlignReg,
    extra: &crate::types::AlignExtra,
) -> Result<(), FormatError> {
    let mut query_left = (r.qe - r.qs) as u32;
    let mut target_left = (r.re - r.rs) as u32;
    let mut block_left = (r.blen as u32)
        .checked_add(extra.n_ambi)
        .filter(|&len| len > 0)
        .ok_or(FormatError::Counts)?;
    for &word in &extra.cigar.0 {
        let (op, len) = Cigar::try_decode(word).ok_or(FormatError::Cigar)?;
        if len == 0 {
            return Err(FormatError::Cigar);
        }
        let (query, target) = match op {
            CigarOp::Match | CigarOp::EqMatch | CigarOp::XMismatch => (true, true),
            CigarOp::Ins => (true, false),
            CigarOp::Del | CigarOp::NSkip => (false, true),
            _ => return Err(FormatError::Cigar),
        };
        if query {
            query_left = query_left.checked_sub(len).ok_or(FormatError::Cigar)?;
        }
        if target {
            target_left = target_left.checked_sub(len).ok_or(FormatError::Cigar)?;
        }
        if op != CigarOp::NSkip {
            block_left = block_left.checked_sub(len).ok_or(FormatError::Counts)?;
        }
    }
    if query_left != 0 || target_left != 0 {
        return Err(FormatError::Cigar);
    }
    if block_left != 0 {
        return Err(FormatError::Counts);
    }

    Ok(())
}
