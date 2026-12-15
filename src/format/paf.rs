use super::{validate_record, FormatError};
use crate::flags::MapFlags;
use crate::index::MmIdx;
use crate::types::AlignReg;
use std::fmt::Write;

/// Compute "event identity" of an alignment used for the `de:f` PAF tag.
///
/// Defined as `mlen / (blen + n_ambi - n_gap + n_gapo)` when CIGAR is present, so
/// long insertions/deletions count as single events. Returns upstream's `-1.0`
/// sentinel when no CIGAR is attached.
///
/// # Parameters
/// * `r` - mapping region (reads `mlen`, `blen`, and optional CIGAR via `extra`)
pub fn event_identity(r: &AlignReg) -> f64 {
    let Some(extra) = r.extra.as_ref() else {
        return -1.0;
    };
    let mut n_gap = 0i32;
    let mut n_gapo = 0i32;
    for &c in &extra.cigar.0 {
        let op = c & 0xf;
        if op == 1 || op == 2 {
            n_gapo += 1;
            n_gap += (c >> 4) as i32;
        }
    }
    r.mlen as f64 / (r.blen + extra.n_ambi as i32 - n_gap + n_gapo) as f64
}

/// Write PAF tags for an alignment. Matches write_tags() from format.c.
fn write_tags(s: &mut String, r: &AlignReg) {
    let type_char = if r.id == r.parent {
        if r.inv {
            'I'
        } else {
            'P'
        }
    } else {
        if r.inv {
            'i'
        } else {
            'S'
        }
    };
    if let Some(ref p) = r.extra {
        let nm = r.blen - r.mlen + p.n_ambi as i32;
        write!(
            s,
            "\tNM:i:{}\tms:i:{}\tAS:i:{}\tnn:i:{}",
            nm, p.dp_max0, p.dp_score, p.n_ambi
        )
        .unwrap();
        if p.trans_strand == 1 || p.trans_strand == 2 {
            let ts = if p.trans_strand == 1 { '+' } else { '-' };
            write!(s, "\tts:A:{}", ts).unwrap();
        }
    }
    write!(s, "\ttp:A:{}\tcm:i:{}\ts1:i:{}", type_char, r.cnt, r.score).unwrap();
    if r.parent == r.id {
        write!(s, "\ts2:i:{}", r.subsc).unwrap();
    }
    if r.extra.is_some() {
        let div = 1.0 - event_identity(r);
        if div == 0.0 {
            write!(s, "\tde:f:0").unwrap();
        } else {
            write!(s, "\tde:f:{:.4}", div).unwrap();
        }
    } else if r.div >= 0.0 && r.div <= 1.0 {
        if r.div == 0.0 {
            write!(s, "\tdv:f:0").unwrap();
        } else {
            write!(s, "\tdv:f:{:.4}", r.div).unwrap();
        }
    }
    if r.split > 0 {
        write!(s, "\tzd:i:{}", r.split).unwrap();
    }
}

/// Check one low-level PAF record before appending to a reusable buffer.
/// For a single query pass zero for both segment fields.
pub fn validate_paf(
    mi: &MmIdx,
    qlen: i32,
    r: Option<&AlignReg>,
    flag: MapFlags,
    n_seg: i32,
    seg_idx: i32,
) -> Result<(), FormatError> {
    if qlen < 0 {
        return Err(FormatError::QuerySpan);
    }
    if n_seg < 0 || !(0..n_seg.max(1)).contains(&seg_idx) {
        return Err(FormatError::Segment);
    }
    if let Some(r) = r {
        // This writer only needs the reference metadata, even with tag flags.
        validate_record(mi, r, qlen, flag & MapFlags::QSTRAND)?;
    }
    Ok(())
}

/// Check the segment number and record before calling [`write_paf`].
/// For a single query pass zero for both segment fields.
pub fn try_write_paf(
    mi: &MmIdx,
    qname: &str,
    qlen: i32,
    r: Option<&AlignReg>,
    flag: MapFlags,
    rep_len: i32,
    n_seg: i32,
    seg_idx: i32,
    comment: Option<&str>,
) -> Result<String, FormatError> {
    super::validate_record_text(qname, comment, flag)?;
    validate_paf(mi, qlen, r, flag, n_seg, seg_idx)?;
    Ok(write_paf(
        mi, qname, qlen, r, flag, rep_len, n_seg, seg_idx, comment,
    ))
}

/// Format the core fields and context-free tags for a single PAF record.
///
/// Requires [valid regions](super::validate_record), a nonnegative query
/// length and a valid segment index. See [`try_write_paf`] for checked output.
///
/// Returns the PAF line without a trailing newline. When `r` is `None`, an unmapped
/// PAF line (12 columns with `*` strand) is emitted instead. Tags that require
/// query/reference sequence context, such as `cs`, `ds`, and `MD`, are emitted by
/// the higher-level formatting path in `map`, not this low-level line formatter.
///
/// # Parameters
/// * `mi` - minimap2 index (used to resolve target name and length)
/// * `qname` - query name (PAF column 1)
/// * `qlen` - query length in bases
/// * `r` - mapping region; `None` produces an unmapped record
/// * `flag` - mapping flags (gates `FRAG_MODE` segment suffix, `QSTRAND`, `OUT_CG`, `COPY_COMMENT`)
/// * `rep_len` - repetitive-seed length to emit as `rl:i:` tag; pass a negative value to skip
/// * `n_seg` - number of segments for this query (paired-end / fragment mode)
/// * `seg_idx` - segment index of this record (used to append `/1`, `/2`, ... in fragment mode)
/// * `comment` - optional FASTA/FASTQ comment appended when `COPY_COMMENT` is set
#[inline]
pub fn write_paf(
    mi: &MmIdx,
    qname: &str,
    qlen: i32,
    r: Option<&AlignReg>,
    flag: MapFlags,
    rep_len: i32,
    n_seg: i32,
    seg_idx: i32,
    comment: Option<&str>,
) -> String {
    let cigar_cap = if flag.contains(MapFlags::OUT_CG) {
        r.and_then(|r| r.extra.as_ref())
            .map_or(0, |p| crate::align::cigar_text_capacity(&p.cigar.0))
    } else {
        0
    };
    let comment_cap = if flag.contains(MapFlags::COPY_COMMENT) {
        comment.filter(|c| !c.is_empty()).map_or(0, |c| c.len() + 1)
    } else {
        0
    };
    let mut s = String::with_capacity(256 + qname.len() + cigar_cap + comment_cap);
    write_paf_into(
        &mut s, mi, qname, qlen, r, flag, rep_len, n_seg, seg_idx, comment,
    );
    s
}

/// Append one PAF record to an existing string buffer.
///
/// This is the allocation-free equivalent of [`write_paf`] for hot output
/// paths that can reuse a per-record or per-batch buffer. The same record
/// and segment requirements apply. Check them with [`validate_paf`].
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn write_paf_into(
    s: &mut String,
    mi: &MmIdx,
    qname: &str,
    qlen: i32,
    r: Option<&AlignReg>,
    flag: MapFlags,
    rep_len: i32,
    n_seg: i32,
    seg_idx: i32,
    comment: Option<&str>,
) {
    write_paf_into_with_qname_suffix(
        s, mi, qname, "", qlen, r, flag, rep_len, n_seg, seg_idx, comment,
    );
}

/// Append one PAF record while writing an extra suffix after the query name.
/// Requires the same record and segment invariants as [`write_paf`]. See [`validate_paf`].
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn write_paf_into_with_qname_suffix(
    s: &mut String,
    mi: &MmIdx,
    qname: &str,
    qname_suffix: &str,
    qlen: i32,
    r: Option<&AlignReg>,
    flag: MapFlags,
    rep_len: i32,
    n_seg: i32,
    seg_idx: i32,
    comment: Option<&str>,
) {
    s.push_str(qname);
    s.push_str(qname_suffix);
    if flag.contains(MapFlags::FRAG_MODE) && n_seg >= 2 && seg_idx >= 0 {
        write!(s, "/{}", seg_idx + 1).unwrap();
    }

    let r = match r {
        Some(r) => r,
        None => {
            write!(s, "\t{}\t0\t0\t*\t*\t0\t0\t0\t0\t0\t0", qlen).unwrap();
            if rep_len >= 0 {
                write!(s, "\trl:i:{}", rep_len).unwrap();
            }
            return;
        }
    };

    let strand = if r.rev { '-' } else { '+' };
    write!(s, "\t{}\t{}\t{}\t{}\t", qlen, r.qs, r.qe, strand).unwrap();

    // Reference name
    let rname = &mi.seqs[r.rid as usize].name;
    if !rname.is_empty() {
        s.push_str(rname);
    } else {
        write!(s, "{}", r.rid).unwrap();
    }

    let rlen = mi.seqs[r.rid as usize].len;
    if flag.contains(MapFlags::QSTRAND) && r.rev {
        write!(
            s,
            "\t{}\t{}\t{}",
            rlen,
            rlen as i32 - r.re,
            rlen as i32 - r.rs
        )
        .unwrap();
    } else {
        write!(s, "\t{}\t{}\t{}", rlen, r.rs, r.re).unwrap();
    }

    write!(s, "\t{}\t{}\t{}", r.mlen, r.blen, r.mapq).unwrap();
    write_tags(s, r);

    if rep_len >= 0 {
        write!(s, "\trl:i:{}", rep_len).unwrap();
    }

    // CIGAR tag (cg:Z:)
    if let Some(p) = r.extra.as_ref().filter(|_| flag.contains(MapFlags::OUT_CG)) {
        s.push_str("\tcg:Z:");
        for &c in &p.cigar.0 {
            let op = c & 0xf;
            let len = c >> 4;
            const OPS: &[u8] = b"MIDNSHP=XB";
            write!(s, "{}{}", len, OPS[op as usize] as char).unwrap();
        }
    }

    if flag.contains(MapFlags::COPY_COMMENT) {
        if let Some(comment) = comment.filter(|c| !c.is_empty()) {
            write!(s, "\t{}", comment).unwrap();
        }
    }
}

/// Format a minimal PAF record for an unmapped read (12 columns, strand `*`).
///
/// # Parameters
/// * `qname` - query name
/// * `qlen` - query length in bases
pub fn write_paf_unmapped(qname: &str, qlen: i32) -> String {
    format!("{}\t{}\t0\t0\t*\t*\t0\t0\t0\t0\t0\t0", qname, qlen)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_write_paf_unmapped() {
        let line = write_paf_unmapped("read1", 150);
        assert!(line.starts_with("read1\t150\t"));
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields.len(), 12);
        assert_eq!(fields[4], "*");
    }

    #[test]
    fn test_write_paf_no_hit() {
        let mi = MmIdx::build_from_str(
            5,
            10,
            false,
            10,
            &[b"ACGTACGTACGT" as &[u8]],
            Some(&["ref1"]),
        )
        .unwrap();
        let line = write_paf(&mi, "read1", 100, None, MapFlags::empty(), -1, 0, 0, None);
        assert!(line.starts_with("read1\t100\t0\t0\t*"));
    }

    #[test]
    fn test_write_paf_no_hit_copy_comment() {
        let mi = MmIdx::build_from_str(
            5,
            10,
            false,
            10,
            &[b"ACGTACGTACGT" as &[u8]],
            Some(&["ref1"]),
        )
        .unwrap();
        let line = write_paf(
            &mi,
            "read1",
            100,
            None,
            MapFlags::COPY_COMMENT,
            -1,
            0,
            0,
            Some("comment text"),
        );
        assert_eq!(line, "read1\t100\t0\t0\t*\t*\t0\t0\t0\t0\t0\t0");
    }

    #[test]
    fn test_write_paf_no_hit_fragment_mode_appends_segment_suffix() {
        let mi = MmIdx::build_from_str(
            5,
            10,
            false,
            10,
            &[b"ACGTACGTACGT" as &[u8]],
            Some(&["ref1"]),
        )
        .unwrap();
        let line = write_paf(&mi, "frag", 100, None, MapFlags::FRAG_MODE, -1, 2, 0, None);
        assert_eq!(line, "frag/1\t100\t0\t0\t*\t*\t0\t0\t0\t0\t0\t0");
    }

    #[test]
    fn test_write_paf_with_hit() {
        let mi = MmIdx::build_from_str(
            5,
            10,
            false,
            10,
            &[b"ACGTACGTACGTACGTACGTACGTACGTACGT" as &[u8]],
            Some(&["chr1"]),
        )
        .unwrap();
        let mut r = AlignReg::default();
        r.rid = 0;
        r.qs = 10;
        r.qe = 50;
        r.rs = 100;
        r.re = 140;
        r.rev = false;
        r.mlen = 35;
        r.blen = 40;
        r.mapq = 60;
        r.id = 0;
        r.parent = 0;
        r.score = 80;
        r.cnt = 5;

        let line = write_paf(
            &mi,
            "read1",
            100,
            Some(&r),
            MapFlags::empty(),
            -1,
            0,
            0,
            None,
        );
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields[0], "read1");
        assert_eq!(fields[1], "100"); // qlen
        assert_eq!(fields[4], "+"); // strand
        assert_eq!(fields[5], "chr1");
    }

    #[test]
    fn test_event_identity() {
        let mut r = AlignReg::default();
        r.mlen = 90;
        r.blen = 100;
        r.extra = Some(Box::new(crate::types::AlignExtra::default()));
        let id = event_identity(&r);
        assert!((id - 0.9).abs() < 0.001);
    }

    #[test]
    fn test_event_identity_without_cigar_matches_upstream_sentinel() {
        let mut r = AlignReg::default();
        r.mlen = 90;
        r.blen = 100;

        assert_eq!(event_identity(&r), -1.0);
    }
}
