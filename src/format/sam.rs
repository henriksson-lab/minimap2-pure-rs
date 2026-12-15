use super::{query_length, validate_record, FormatError};
use crate::flags::{CigarOp, MapFlags};
use crate::format::paf::event_identity;
use crate::index::MmIdx;
use crate::seq::{SEQ_COMP_TABLE, SEQ_NT4_TABLE};
use crate::types::{AlignExtra, AlignReg, MM_VERSION};
use std::fmt::Write;

const MAX_BAM_CIGAR_OP: usize = 65_535;

#[inline]
fn push_ascii_bytes(s: &mut String, bytes: &[u8]) {
    // Public callers can supply arbitrary bytes, including clipped UTF-8.
    s.push_str(&String::from_utf8_lossy(bytes));
}

/// Build the SAM header text (`@HD`, `@SQ`, optional `@RG`, `@PG`).
/// Matches `mm_write_sam_hdr()` from `format.c`.
///
/// # Parameters
/// * `mi` - index whose reference sequences become `@SQ` lines
/// * `rg` - optional read group string in `@RG\tID:...` form (literal `\t` is normalized)
/// * `args` - original program argv; `argv[1..]` is joined as the `CL:` field
///   on the `@PG` line
pub fn write_sam_hdr(mi: &MmIdx, rg: Option<&str>, args: &[String]) -> String {
    write_sam_hdr_inner(Some(mi), rg, args)
}

/// Build a SAM header without `@SQ` records, matching minimap2's first-pass
/// header for plain multi-part indexes without `--split-prefix`.
pub fn write_sam_hdr_no_sq(rg: Option<&str>, args: &[String]) -> String {
    write_sam_hdr_inner(None, rg, args)
}

fn write_sam_hdr_inner(mi: Option<&MmIdx>, rg: Option<&str>, args: &[String]) -> String {
    let mut s = String::with_capacity(4096);
    writeln!(s, "@HD\tVN:1.6\tSO:unsorted\tGO:query").unwrap();
    if let Some(mi) = mi {
        for seq in &mi.seqs {
            writeln!(s, "@SQ\tSN:{}\tLN:{}", seq.name, seq.len).unwrap();
        }
    }
    if let Some(rg) = rg {
        writeln!(s, "{}", normalize_rg_line(rg)).unwrap();
    }
    write!(s, "@PG\tID:minimap2\tPN:minimap2\tVN:{}", MM_VERSION).unwrap();
    if args.len() > 1 {
        write!(s, "\tCL:minimap2").unwrap();
        for arg in &args[1..] {
            write!(s, " {}", arg).unwrap();
        }
    }
    s
}

/// Validate a read-group line using minimap2's `sam_write_rg_line()` rules.
pub fn validate_rg_line(rg: &str) -> Result<(), &'static str> {
    if !rg.starts_with("@RG") {
        return Err("the read group line is not started with @RG");
    }
    if rg.contains('\t') {
        return Err("the read group line contained literal <tab> characters -- replace with escaped tabs: \\t");
    }
    let normalized = normalize_rg_line(rg);
    let Some(id_start) = normalized.find("\tID:").map(|i| i + 4) else {
        return Err("no ID within the read group line");
    };
    let id_end = normalized[id_start..]
        .find(['\t', '\n'])
        .map_or(normalized.len(), |i| id_start + i);
    if id_end - id_start + 1 > 256 {
        return Err("@RG:ID is longer than 255 characters");
    }
    Ok(())
}

/// Convert minimap2-supported read-group escapes (`\t` and `\\`) into literal characters.
///
/// # Parameters
/// * `rg` - raw read-group string as provided on the command line (e.g. `@RG\tID:foo\tSM:bar`)
pub fn normalize_rg_line(rg: &str) -> String {
    let mut out = String::with_capacity(rg.len());
    let mut chars = rg.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            Some(_) | None => {}
        }
    }
    out
}

/// Extract the `ID:` field from a read-group line (after tab normalization).
///
/// # Parameters
/// * `rg` - read-group line; returns `Some(id)` if an `ID:...` field is present
pub fn read_group_id(rg: &str) -> Option<String> {
    normalize_rg_line(rg)
        .split('\t')
        .find_map(|field| field.strip_prefix("ID:").map(str::to_owned))
}

/// Check sequence, quality, clipping and records before calling [`write_sam_record`].
pub fn try_write_sam_record(
    mi: &MmIdx,
    qname: &str,
    qseq: &[u8],
    qual: &[u8],
    r: Option<&AlignReg>,
    n_regs: usize,
    regs: &[AlignReg],
    flag: MapFlags,
    rep_len: i32,
) -> Result<String, FormatError> {
    try_write_sam_record_with_comment(mi, qname, qseq, qual, r, n_regs, regs, flag, rep_len, None)
}

/// Checked variant of [`write_sam_record_with_comment`]. All supplied regions
/// must refer to this query, including records used for supplementary tags.
/// This scans the supplied regions and their CIGARs on each call. When
/// writing a batch of trusted records, use [`write_sam_record_with_comment`].
pub fn try_write_sam_record_with_comment(
    mi: &MmIdx,
    qname: &str,
    qseq: &[u8],
    qual: &[u8],
    r: Option<&AlignReg>,
    n_regs: usize,
    regs: &[AlignReg],
    flag: MapFlags,
    rep_len: i32,
    comment: Option<&str>,
) -> Result<String, FormatError> {
    super::validate_record_text(qname, comment, flag)?;
    let qlen = query_length(qseq)?;
    if !qual.is_empty() && (qual.len() != qseq.len() || !super::valid_sequence_field(qual)) {
        return Err(FormatError::Quality);
    }
    if let Some(r) = r {
        let tags = flag & (MapFlags::OUT_MD | MapFlags::OUT_CS | MapFlags::OUT_DS);
        validate_record(mi, r, qlen, tags)?;
        if sam_long_cigar_in_tag(r, qlen, flag) && r.qs.max(qlen - r.qe) as u32 > u32::MAX >> 4 {
            return Err(FormatError::QuerySpan);
        }
    }
    for other in regs {
        if !r.is_some_and(|r| std::ptr::eq(r, other)) {
            validate_record(mi, other, qlen, MapFlags::empty())?;
        }
    }
    Ok(write_sam_record_with_comment(
        mi, qname, qseq, qual, r, n_regs, regs, flag, rep_len, comment,
    ))
}

/// Format a single SAM record (no FASTA/FASTQ comment). Convenience wrapper around
/// `write_sam_record_with_comment` with `comment=None`. Matches `mm_write_sam3()`.
///
/// Requires [valid regions](super::validate_record) for this index and query,
/// ASCII sequence and optional same-length ASCII qualities. Packed long CIGAR
/// clips must fit in 28 bits. See [`try_write_sam_record`] for checked output.
///
/// # Parameters
/// * `mi` - index (for `RNAME` lookup)
/// * `qname` - query name (SAM column 1)
/// * `qseq` - query sequence (ASCII), used for `SEQ` and to derive `qlen`
/// * `qual` - base qualities or empty for `*`
/// * `r` - mapping region; `None` emits an unmapped record
/// * `_n_regs` - number of regions for this query (reserved for SA-tag logic)
/// * `_regs` - all regions for this query (used to build the `SA:Z:` tag)
/// * `flag` - mapping flags (selects soft/hard clip, secondary-seq emission, MD/cs tags, etc.)
/// * `rep_len` - repetitive-seed length for `rl:i:` tag; negative skips it
pub fn write_sam_record(
    mi: &MmIdx,
    qname: &str,
    qseq: &[u8],
    qual: &[u8],
    r: Option<&AlignReg>,
    _n_regs: usize,
    _regs: &[AlignReg],
    flag: MapFlags,
    rep_len: i32,
) -> String {
    write_sam_record_with_comment(
        mi, qname, qseq, qual, r, _n_regs, _regs, flag, rep_len, None,
    )
}

/// Format a single SAM record with optional FASTA/FASTQ comment passthrough.
/// The same record and input requirements as [`write_sam_record`] apply.
/// See [`try_write_sam_record_with_comment`] for checked output.
///
/// # Parameters
/// * `mi` - index (for `RNAME` lookup)
/// * `qname` - query name (SAM column 1)
/// * `qseq` - query sequence (ASCII); reverse-complemented in-place for reverse-strand records
/// * `qual` - base qualities (same length as `qseq`) or empty for `*`
/// * `r` - mapping region; `None` emits an unmapped record
/// * `_n_regs` - number of regions (reserved)
/// * `_regs` - all regions for this query (used to build the `SA:Z:` tag for split alignments)
/// * `flag` - mapping flags (`SOFTCLIP`, `SECONDARY_SEQ`, `NO_QUAL`, `LONG_CIGAR`, `COPY_COMMENT`, ...)
/// * `rep_len` - repetitive-seed length for `rl:i:` tag; negative skips it
/// * `comment` - optional FASTA/FASTQ comment string appended when `COPY_COMMENT` is set
pub fn write_sam_record_with_comment(
    mi: &MmIdx,
    qname: &str,
    qseq: &[u8],
    qual: &[u8],
    r: Option<&AlignReg>,
    _n_regs: usize,
    _regs: &[AlignReg],
    flag: MapFlags,
    rep_len: i32,
    comment: Option<&str>,
) -> String {
    let qlen = qseq.len() as i32;
    let cigar_cap = r.and_then(|r| {
        r.extra
            .as_ref()
            .map(|p| sam_cigar_text_capacity(r, p, qlen))
    });
    let comment_cap = if flag.contains(MapFlags::COPY_COMMENT) {
        comment.filter(|c| !c.is_empty()).map_or(0, |c| c.len() + 1)
    } else {
        0
    };
    let mut s = String::with_capacity(
        512 + qname.len() + qseq.len() + qual.len() + cigar_cap.unwrap_or(0) + comment_cap,
    );

    // Unmapped
    let r = match r {
        Some(r) => r,
        None => {
            write!(s, "{}\t4\t*\t0\t0\t*\t*\t0\t0\t", qname).unwrap();
            // Sequence
            if qseq.is_empty() {
                s.push('*');
            } else {
                push_ascii_bytes(&mut s, qseq);
            }
            s.push('\t');
            // Quality
            if qual.is_empty() || flag.contains(MapFlags::NO_QUAL) {
                s.push('*');
            } else {
                push_ascii_bytes(&mut s, qual);
            }
            if rep_len >= 0 {
                write!(s, "\trl:i:{}", rep_len).unwrap();
            }
            if flag.contains(MapFlags::COPY_COMMENT) {
                if let Some(comment) = comment.filter(|c| !c.is_empty()) {
                    write!(s, "\t{}", comment).unwrap();
                }
            }
            return s;
        }
    };

    // SAM flag
    let mut sam_flag: u16 = 0;
    if r.id != r.parent {
        sam_flag |= 0x100; // secondary
    } else if !r.sam_pri {
        sam_flag |= 0x800; // supplementary
    }
    if r.rev {
        sam_flag |= 0x10;
    } // reverse

    // RNAME, POS
    let rname = &mi.seqs[r.rid as usize].name;
    let pos = r.rs + 1; // 1-based

    write!(
        s,
        "{}\t{}\t{}\t{}\t{}\t",
        qname, sam_flag, rname, pos, r.mapq
    )
    .unwrap();

    // CIGAR
    // Clip character: use hard-clip for supplementary/secondary (unless SOFTCLIP flag set),
    // soft-clip for primary. Matches C minimap2's write_sam_cigar() logic.
    let use_hard_clip = ((sam_flag & 0x800) != 0
        || ((sam_flag & 0x100) != 0 && flag.contains(MapFlags::SECONDARY_SEQ)))
        && !flag.contains(MapFlags::SOFTCLIP);
    let clip_char = if use_hard_clip { 'H' } else { 'S' };
    let cigar_in_tag = sam_long_cigar_in_tag(r, qlen, flag);

    if let Some(ref p) = r.extra {
        if cigar_in_tag {
            let slen = if (sam_flag & 0x900) == 0 || flag.contains(MapFlags::SOFTCLIP) {
                qlen
            } else if (sam_flag & 0x100) != 0 && !flag.contains(MapFlags::SECONDARY_SEQ) {
                0
            } else {
                r.qe - r.qs
            };
            write!(s, "{}S{}N", slen, r.re - r.rs).unwrap();
        } else {
            write_sam_cigar_text(&mut s, r, p, qlen, clip_char);
        }
    } else {
        s.push('*');
    }

    // RNEXT, PNEXT, TLEN
    write!(s, "\t*\t0\t0\t").unwrap();

    // Determine SEQ/QUAL range based on clipping mode
    let (seq_start, seq_end) = if !use_hard_clip || r.extra.is_none() {
        (0usize, qseq.len()) // full sequence for soft clips / primary
    } else {
        // Hard clip: output only aligned portion (supplementary/secondary)
        if r.rev {
            let qs_fwd = r.qs.max(0) as usize;
            let qe_fwd = r.qe.min(qlen) as usize;
            (qs_fwd.min(qseq.len()), qe_fwd.min(qseq.len()))
        } else {
            (r.qs.max(0) as usize, r.qe.min(qlen) as usize)
        }
    };

    // Match C format.c:587,628 — secondary records (FLAG 0x100) emit '*'
    // for SEQ and QUAL unless --secondary-seq is set.
    let skip_secondary_seq = (sam_flag & 0x100) != 0 && !flag.contains(MapFlags::SECONDARY_SEQ);

    // SEQ
    if qseq.is_empty() || skip_secondary_seq {
        s.push('*');
    } else if r.rev {
        for i in (seq_start..seq_end).rev() {
            s.push(SEQ_COMP_TABLE[qseq[i] as usize] as char);
        }
    } else {
        push_ascii_bytes(&mut s, &qseq[seq_start..seq_end]);
    }

    s.push('\t');

    // QUAL
    if qual.is_empty() || flag.contains(MapFlags::NO_QUAL) || skip_secondary_seq {
        s.push('*');
    } else {
        let qual_start = seq_start.min(qual.len());
        let qual_end = seq_end.min(qual.len());
        if r.rev {
            for i in (qual_start..qual_end).rev() {
                s.push(qual[i] as char);
            }
        } else {
            push_ascii_bytes(&mut s, &qual[qual_start..qual_end]);
        }
    }

    // Tags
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
    // SA tag for split/supplementary alignments
    if r.parent == r.id && r.extra.is_some() && _regs.len() > 1 {
        let mut wrote_sa = false;
        for other in _regs.iter() {
            if std::ptr::eq(other, r) {
                continue;
            }
            if other.parent != other.id {
                continue;
            }
            if other.extra.is_none() {
                continue;
            }
            let other_rname = if (other.rid as usize) < mi.seqs.len() {
                &mi.seqs[other.rid as usize].name
            } else {
                continue;
            };
            let strand = if other.rev { '-' } else { '+' };
            let cigar_str = sam_sa_cigar(other, qlen);
            let nm = other.blen - other.mlen + other.extra.as_ref().unwrap().n_ambi as i32;
            if !wrote_sa {
                s.push_str("\tSA:Z:");
                wrote_sa = true;
            }
            write!(
                s,
                "{},{},{},{},{},{};",
                other_rname,
                other.rs + 1,
                strand,
                cigar_str,
                other.mapq,
                nm
            )
            .unwrap();
        }
    }

    if r.extra.is_some() && flag.intersects(MapFlags::OUT_CS | MapFlags::OUT_DS | MapFlags::OUT_MD)
    {
        let qseq_enc: Vec<u8> = qseq.iter().map(|&b| SEQ_NT4_TABLE[b as usize]).collect();
        let qseq_rc: Vec<u8> = qseq_enc
            .iter()
            .rev()
            .map(|&c| if c < 4 { 3 - c } else { 4 })
            .collect();
        // C minimap2 passes is_qstrand=0 from mm_write_sam3(), even when the
        // mapping itself used MM_F_QSTRAND. PAF is the qstrand-aware output.
        let qstrand = false;
        let aligned_qseq = if qstrand || !r.rev {
            &qseq_enc
        } else {
            &qseq_rc
        };
        let qs = if qstrand || !r.rev { r.qs } else { qlen - r.qe };
        let qe = if qstrand || !r.rev { r.qe } else { qlen - r.qs };
        if qs >= 0 && qe > qs && (qe as usize) <= aligned_qseq.len() {
            let qsub = &aligned_qseq[qs as usize..qe as usize];
            if flag.contains(MapFlags::OUT_MD) {
                let md = if qstrand {
                    crate::format::cs::gen_md_qstrand(mi, r, qsub)
                } else {
                    crate::format::cs::gen_md(mi, r, qsub)
                };
                if let Some(md_str) = md {
                    write!(s, "\tMD:Z:{}", md_str).unwrap();
                }
            } else if flag.contains(MapFlags::OUT_DS) {
                let ds = if qstrand {
                    crate::format::cs::gen_ds_qstrand(
                        mi,
                        r,
                        qsub,
                        !flag.contains(MapFlags::OUT_CS_LONG),
                    )
                } else {
                    crate::format::cs::gen_ds(mi, r, qsub, !flag.contains(MapFlags::OUT_CS_LONG))
                };
                if let Some(ds_str) = ds {
                    write!(s, "\tds:Z:{}", ds_str).unwrap();
                }
            } else if flag.contains(MapFlags::OUT_CS) {
                let cs = if qstrand {
                    crate::format::cs::gen_cs_qstrand(
                        mi,
                        r,
                        qsub,
                        !flag.contains(MapFlags::OUT_CS_LONG),
                    )
                } else {
                    crate::format::cs::gen_cs(mi, r, qsub, !flag.contains(MapFlags::OUT_CS_LONG))
                };
                if let Some(cs_str) = cs {
                    write!(s, "\tcs:Z:{}", cs_str).unwrap();
                }
            }
        }
    }

    if cigar_in_tag {
        if let Some(ref p) = r.extra {
            write_sam_cigar_tag(&mut s, r, p, qlen, use_hard_clip);
        }
    }

    if rep_len >= 0 {
        write!(s, "\trl:i:{}", rep_len).unwrap();
    }

    if flag.contains(MapFlags::COPY_COMMENT) {
        if let Some(comment) = comment.filter(|c| !c.is_empty()) {
            write!(s, "\t{}", comment).unwrap();
        }
    }

    s
}

fn sam_sa_cigar(r: &AlignReg, qlen: i32) -> String {
    let q_span = r.qe - r.qs;
    let r_span = r.re - r.rs;
    let l_m = q_span.min(r_span).max(0);
    let l_i = (q_span - l_m).max(0);
    let l_d = (r_span - l_m).max(0);
    let clip5 = if r.rev { qlen - r.qe } else { r.qs }.max(0);
    let clip3 = if r.rev { r.qs } else { qlen - r.qe }.max(0);
    let mut cigar = String::with_capacity(
        crate::align::decimal_digits_u32(clip5 as u32)
            + crate::align::decimal_digits_u32(clip3 as u32)
            + crate::align::decimal_digits_u32(l_m as u32)
            + crate::align::decimal_digits_u32(l_i as u32)
            + crate::align::decimal_digits_u32(l_d as u32)
            + 5,
    );
    if clip5 > 0 {
        write!(cigar, "{}S", clip5).unwrap();
    }
    if l_m > 0 {
        write!(cigar, "{}M", l_m).unwrap();
    }
    if l_i > 0 {
        write!(cigar, "{}I", l_i).unwrap();
    }
    if l_d > 0 {
        write!(cigar, "{}D", l_d).unwrap();
    }
    if clip3 > 0 {
        write!(cigar, "{}S", clip3).unwrap();
    }
    cigar
}

fn sam_cigar_text_capacity(r: &AlignReg, p: &AlignExtra, qlen: i32) -> usize {
    let clip_start = if r.rev { qlen - r.qe } else { r.qs };
    let clip_end = if r.rev { r.qs } else { qlen - r.qe };
    let mut cap = crate::align::cigar_text_capacity(&p.cigar.0);
    if clip_start > 0 {
        cap += crate::align::decimal_digits_u32(clip_start as u32) + 1;
    }
    if clip_end > 0 {
        cap += crate::align::decimal_digits_u32(clip_end as u32) + 1;
    }
    cap
}

fn sam_long_cigar_in_tag(r: &AlignReg, qlen: i32, flag: MapFlags) -> bool {
    if !flag.contains(MapFlags::LONG_CIGAR) {
        return false;
    }
    let Some(ref p) = r.extra else {
        return false;
    };
    if p.cigar.0.len() <= MAX_BAM_CIGAR_OP - 2 {
        return false;
    }
    let mut n_cigar = p.cigar.0.len();
    if r.qs != 0 {
        n_cigar += 1;
    }
    if r.qe != qlen {
        n_cigar += 1;
    }
    n_cigar > MAX_BAM_CIGAR_OP
}

fn write_sam_cigar_text(s: &mut String, r: &AlignReg, p: &AlignExtra, qlen: i32, clip_char: char) {
    let clip_start = if r.rev { qlen - r.qe } else { r.qs };
    if clip_start > 0 {
        write!(s, "{}{}", clip_start, clip_char).unwrap();
    }
    for &c in &p.cigar.0 {
        let op = c & 0xf;
        let len = c >> 4;
        let op_char = CigarOp::CHARS[op as usize] as char;
        write!(s, "{}{}", len, op_char).unwrap();
    }
    let clip_end = if r.rev { r.qs } else { qlen - r.qe };
    if clip_end > 0 {
        write!(s, "{}{}", clip_end, clip_char).unwrap();
    }
}

fn write_sam_cigar_tag(
    s: &mut String,
    r: &AlignReg,
    p: &AlignExtra,
    qlen: i32,
    use_hard_clip: bool,
) {
    let clip_code = if use_hard_clip {
        CigarOp::HardClip as u32
    } else {
        CigarOp::SoftClip as u32
    };
    let clip_start = if r.rev { qlen - r.qe } else { r.qs };
    let clip_end = if r.rev { r.qs } else { qlen - r.qe };
    s.push_str("\tCG:B:I");
    if clip_start > 0 {
        write!(s, ",{}", ((clip_start as u32) << 4) | clip_code).unwrap();
    }
    for &c in &p.cigar.0 {
        write!(s, ",{}", c).unwrap();
    }
    if clip_end > 0 {
        write!(s, ",{}", ((clip_end as u32) << 4) | clip_code).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cigar;

    fn mapped_reg_with_cigar() -> AlignReg {
        let mut r = AlignReg::default();
        r.rid = 0;
        r.qs = 0;
        r.qe = 8;
        r.rs = 0;
        r.re = 8;
        r.mapq = 60;
        r.id = 0;
        r.parent = 0;
        r.sam_pri = true;
        r.score = 16;
        r.cnt = 3;
        r.mlen = 8;
        r.blen = 8;
        let mut extra = AlignExtra::default();
        extra.cigar = Cigar(vec![(8u32 << 4) | (CigarOp::Match as u32)]);
        r.extra = Some(Box::new(extra));
        r
    }

    #[test]
    fn test_write_sam_hdr() {
        let mi = MmIdx::build_from_str(
            5,
            10,
            false,
            10,
            &[b"ACGTACGTACGT" as &[u8]],
            Some(&["chr1"]),
        )
        .unwrap();
        let hdr = write_sam_hdr(&mi, None, &[]);
        assert!(hdr.contains("@HD\tVN:1.6"));
        assert!(hdr.contains("@SQ\tSN:chr1\tLN:12"));
        assert!(hdr.contains("@PG\tID:minimap2"));
    }

    #[test]
    fn test_write_sam_hdr_cl_skips_argv0() {
        let mi =
            MmIdx::build_from_str(5, 10, false, 10, &[b"ACGT" as &[u8]], Some(&["chr1"])).unwrap();
        let args = vec![
            "minimap2-pure-rs".to_string(),
            "-a".to_string(),
            "ref.fa".to_string(),
            "reads.fq".to_string(),
        ];
        let hdr = write_sam_hdr(&mi, None, &args);
        assert!(hdr.contains("\tCL:minimap2 -a ref.fa reads.fq"));
        assert!(!hdr.contains("minimap2-pure-rs -a"));
    }

    #[test]
    fn test_write_sam_hdr_no_sq() {
        let hdr = write_sam_hdr_no_sq(Some("@RG\\tID:grp1"), &["arg".to_string()]);
        assert!(hdr.contains("@HD\tVN:1.6"));
        assert!(!hdr.contains("@SQ\t"));
        assert!(hdr.contains("@RG\tID:grp1"));
        assert!(hdr.contains("@PG\tID:minimap2"));
    }

    #[test]
    fn test_read_group_validation_matches_minimap2() {
        assert!(validate_rg_line("@RG\\tID:grp1\\tSM:sample").is_ok());
        assert!(validate_rg_line("RG\\tID:grp1").is_err());
        assert!(validate_rg_line("@RG\tID:grp1").is_err());
        assert!(validate_rg_line("@RG\\tSM:sample").is_err());
        let long_id = format!("@RG\\tID:{}", "A".repeat(256));
        assert!(validate_rg_line(&long_id).is_err());
    }

    #[test]
    fn test_read_group_escape_handling_matches_minimap2() {
        assert_eq!(
            normalize_rg_line("@RG\\tID:grp1\\tDS:path\\\\sample"),
            "@RG\tID:grp1\tDS:path\\sample"
        );
        assert_eq!(normalize_rg_line("@RG\\qID:grp1"), "@RGID:grp1");
    }

    #[test]
    fn test_write_sam_unmapped() {
        let mi = MmIdx::build_from_str(5, 10, false, 10, &[b"ACGTACGT" as &[u8]], Some(&["chr1"]))
            .unwrap();
        let rec = write_sam_record(
            &mi,
            "read1",
            b"ACGT",
            b"IIII",
            None,
            0,
            &[],
            MapFlags::empty(),
            -1,
        );
        let fields: Vec<&str> = rec.split('\t').collect();
        assert_eq!(fields[0], "read1");
        assert_eq!(fields[1], "4"); // unmapped flag
        assert_eq!(fields[2], "*");
    }

    #[test]
    fn test_write_sam_unmapped_copy_comment() {
        let mi = MmIdx::build_from_str(5, 10, false, 10, &[b"ACGTACGT" as &[u8]], Some(&["chr1"]))
            .unwrap();
        let rec = write_sam_record_with_comment(
            &mi,
            "read1",
            b"ACGT",
            b"IIII",
            None,
            0,
            &[],
            MapFlags::COPY_COMMENT,
            -1,
            Some("comment text"),
        );
        assert!(rec.ends_with("\tcomment text"));
    }

    #[test]
    fn test_write_sam_no_qual_keeps_unmapped_seq() {
        let mi = MmIdx::build_from_str(5, 10, false, 10, &[b"ACGTACGT" as &[u8]], Some(&["chr1"]))
            .unwrap();
        let rec = write_sam_record(
            &mi,
            "read1",
            b"ACGT",
            b"IIII",
            None,
            0,
            &[],
            MapFlags::NO_QUAL,
            -1,
        );
        let fields: Vec<&str> = rec.split('\t').collect();
        assert_eq!(fields[9], "ACGT");
        assert_eq!(fields[10], "*");
    }

    #[test]
    fn test_write_sam_mapped() {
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
        r.qs = 0;
        r.qe = 8;
        r.rs = 10;
        r.re = 18;
        r.rev = false;
        r.mapq = 60;
        r.id = 0;
        r.parent = 0;
        r.sam_pri = true;
        r.score = 16;
        r.cnt = 3;
        r.mlen = 8;
        r.blen = 8;

        let rec = write_sam_record(
            &mi,
            "read1",
            b"ACGTACGT",
            b"",
            Some(&r),
            1,
            &[r.clone()],
            MapFlags::empty(),
            -1,
        );
        let fields: Vec<&str> = rec.split('\t').collect();
        assert_eq!(fields[2], "chr1");
        assert_eq!(fields[3], "11"); // 1-based pos
        assert_eq!(fields[4], "60"); // MAPQ
    }

    #[test]
    fn test_write_sam_mapped_without_cigar_emits_dv_tag() {
        let mi = MmIdx::build_from_str(5, 10, false, 10, &[b"ACGTACGT" as &[u8]], Some(&["chr1"]))
            .unwrap();
        let mut r = AlignReg::default();
        r.rid = 0;
        r.qs = 0;
        r.qe = 8;
        r.rs = 0;
        r.re = 8;
        r.mapq = 60;
        r.id = 0;
        r.parent = 0;
        r.sam_pri = true;
        r.score = 16;
        r.cnt = 3;
        r.mlen = 8;
        r.blen = 8;
        r.div = 0.125;

        let rec = write_sam_record(
            &mi,
            "read1",
            b"ACGTACGT",
            b"",
            Some(&r),
            1,
            &[r.clone()],
            MapFlags::empty(),
            -1,
        );

        assert!(rec.contains("\tdv:f:0.1250"), "{}", rec);
        assert!(!rec.contains("\tde:f:"), "{}", rec);
    }

    #[test]
    fn test_write_sam_mapped_copy_comment() {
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
        r.qs = 0;
        r.qe = 8;
        r.rs = 10;
        r.re = 18;
        r.rev = false;
        r.mapq = 60;
        r.id = 0;
        r.parent = 0;
        r.sam_pri = true;
        r.score = 16;
        r.cnt = 3;
        r.mlen = 8;
        r.blen = 8;

        let rec = write_sam_record_with_comment(
            &mi,
            "read1",
            b"ACGTACGT",
            b"",
            Some(&r),
            1,
            &[r.clone()],
            MapFlags::COPY_COMMENT,
            -1,
            Some("comment text"),
        );
        assert!(rec.ends_with("\tcomment text"));
    }

    #[test]
    fn test_write_sam_no_qual_keeps_mapped_seq() {
        let mi = MmIdx::build_from_str(5, 10, false, 10, &[b"ACGTACGT" as &[u8]], Some(&["chr1"]))
            .unwrap();
        let r = mapped_reg_with_cigar();
        let rec = write_sam_record(
            &mi,
            "read1",
            b"ACGTACGT",
            b"IIIIIIII",
            Some(&r),
            1,
            &[r.clone()],
            MapFlags::NO_QUAL,
            -1,
        );
        let fields: Vec<&str> = rec.split('\t').collect();
        assert_eq!(fields[9], "ACGTACGT");
        assert_eq!(fields[10], "*");
    }

    #[test]
    fn test_write_sam_long_cigar_in_cg_tag() {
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
        r.qs = 0;
        r.qe = 8;
        r.rs = 10;
        r.re = 18;
        r.rev = false;
        r.mapq = 60;
        r.id = 0;
        r.parent = 0;
        r.sam_pri = true;
        r.score = 16;
        r.cnt = 3;
        r.mlen = 8;
        r.blen = 8;
        let mut extra = AlignExtra::default();
        extra.cigar = Cigar(vec![
            (1u32 << 4) | (CigarOp::Match as u32);
            MAX_BAM_CIGAR_OP + 1
        ]);
        r.extra = Some(Box::new(extra));

        let rec = write_sam_record(
            &mi,
            "read1",
            b"ACGTACGT",
            b"",
            Some(&r),
            1,
            &[r.clone()],
            MapFlags::LONG_CIGAR,
            -1,
        );
        let fields: Vec<&str> = rec.split('\t').collect();
        assert_eq!(fields[5], "8S8N");
        assert!(rec.contains("\tCG:B:I,16,16,16"));
    }

    #[test]
    fn test_write_sam_long_cigar_tag_follows_md_tag() {
        let mi = MmIdx::build_from_str(5, 10, false, 10, &[b"ACGTACGT" as &[u8]], Some(&["chr1"]))
            .unwrap();
        let mut r = AlignReg::default();
        r.rid = 0;
        r.qs = 0;
        r.qe = 8;
        r.rs = 0;
        r.re = 8;
        r.mapq = 60;
        r.id = 0;
        r.parent = 0;
        r.sam_pri = true;
        r.score = 16;
        r.cnt = 3;
        r.mlen = 8;
        r.blen = 8;
        let mut extra = AlignExtra::default();
        extra.cigar = Cigar(vec![
            (1u32 << 4) | (CigarOp::Match as u32);
            MAX_BAM_CIGAR_OP + 1
        ]);
        r.extra = Some(Box::new(extra));

        let rec = write_sam_record(
            &mi,
            "read1",
            b"ACGTACGT",
            b"",
            Some(&r),
            1,
            &[r.clone()],
            MapFlags::LONG_CIGAR | MapFlags::OUT_MD,
            -1,
        );

        let md_pos = rec.find("\tMD:Z:8").unwrap();
        let cg_pos = rec.find("\tCG:B:I").unwrap();
        assert!(md_pos < cg_pos);
    }

    #[test]
    fn test_write_sam_with_cs_tag() {
        let mi = MmIdx::build_from_str(5, 10, false, 10, &[b"ACGTACGT" as &[u8]], Some(&["chr1"]))
            .unwrap();
        let mut r = AlignReg::default();
        r.rid = 0;
        r.qs = 0;
        r.qe = 8;
        r.rs = 0;
        r.re = 8;
        r.mapq = 60;
        r.id = 0;
        r.parent = 0;
        r.sam_pri = true;
        r.score = 16;
        r.cnt = 3;
        r.mlen = 8;
        r.blen = 8;
        let mut extra = AlignExtra::default();
        extra.cigar = Cigar(vec![(8u32 << 4) | (CigarOp::Match as u32)]);
        r.extra = Some(Box::new(extra));

        let rec = write_sam_record(
            &mi,
            "read1",
            b"ACGTACGT",
            b"",
            Some(&r),
            1,
            &[r.clone()],
            MapFlags::OUT_CS,
            -1,
        );

        assert!(rec.contains("\tcs:Z::8"));
    }

    #[test]
    fn test_write_sam_ts_tag_without_spliced_guard() {
        let mi = MmIdx::build_from_str(5, 10, false, 10, &[b"ACGTACGT" as &[u8]], Some(&["chr1"]))
            .unwrap();
        let mut r = mapped_reg_with_cigar();
        r.is_spliced = false;
        r.extra.as_mut().unwrap().trans_strand = 1;

        let rec = write_sam_record(
            &mi,
            "read1",
            b"ACGTACGT",
            b"",
            Some(&r),
            1,
            &[r.clone()],
            MapFlags::empty(),
            -1,
        );

        assert!(rec.contains("\tts:A:+"));
    }

    #[test]
    fn test_write_sam_with_long_cs_tag_uses_uppercase_bases() {
        let mi = MmIdx::build_from_str(5, 10, false, 10, &[b"ACGTACGT" as &[u8]], Some(&["chr1"]))
            .unwrap();
        let mut r = AlignReg::default();
        r.rid = 0;
        r.qs = 0;
        r.qe = 8;
        r.rs = 0;
        r.re = 8;
        r.mapq = 60;
        r.id = 0;
        r.parent = 0;
        r.sam_pri = true;
        r.score = 16;
        r.cnt = 3;
        r.mlen = 8;
        r.blen = 8;
        let mut extra = AlignExtra::default();
        extra.cigar = Cigar(vec![(8u32 << 4) | (CigarOp::Match as u32)]);
        r.extra = Some(Box::new(extra));

        let rec = write_sam_record(
            &mi,
            "read1",
            b"ACGTACGT",
            b"",
            Some(&r),
            1,
            &[r.clone()],
            MapFlags::OUT_CS | MapFlags::OUT_CS_LONG,
            -1,
        );

        assert!(rec.contains("\tcs:Z:=ACGTACGT"));
    }

    #[test]
    fn test_write_sam_qstrand_cs_ignores_qstrand_like_upstream() {
        let mi = MmIdx::build_from_str(5, 5, false, 10, &[b"AAAACCGG" as &[u8]], Some(&["ref1"]))
            .unwrap();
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

        let rec = write_sam_record(
            &mi,
            "read1",
            b"CCGGTTTA",
            b"",
            Some(&r),
            1,
            &[r.clone()],
            MapFlags::QSTRAND | MapFlags::OUT_CS,
            -1,
        );

        assert!(rec.contains("\tcs:Z:*at:7"), "{}", rec);
    }

    #[test]
    fn test_write_sam_requested_tag_precedence_md_over_ds_over_cs() {
        let mi = MmIdx::build_from_str(5, 10, false, 10, &[b"ACGTACGT" as &[u8]], Some(&["chr1"]))
            .unwrap();
        let r = mapped_reg_with_cigar();

        let md_rec = write_sam_record(
            &mi,
            "read1",
            b"ACGTACGT",
            b"",
            Some(&r),
            1,
            &[r.clone()],
            MapFlags::OUT_CS | MapFlags::OUT_DS | MapFlags::OUT_MD,
            -1,
        );
        assert!(md_rec.contains("\tMD:Z:8"));
        assert!(!md_rec.contains("\tcs:Z:"));
        assert!(!md_rec.contains("\tds:Z:"));

        let ds_rec = write_sam_record(
            &mi,
            "read1",
            b"ACGTACGT",
            b"",
            Some(&r),
            1,
            &[r.clone()],
            MapFlags::OUT_CS | MapFlags::OUT_DS,
            -1,
        );
        assert!(ds_rec.contains("\tds:Z::8"));
        assert!(!ds_rec.contains("\tcs:Z:"));
    }

    #[test]
    fn test_write_sam_sa_tag_excludes_only_current_record() {
        let mi = MmIdx::build_from_str(
            5,
            10,
            false,
            10,
            &[b"ACGTACGTACGTACGT" as &[u8]],
            Some(&["chr1"]),
        )
        .unwrap();
        let mut primary = mapped_reg_with_cigar();
        primary.rs = 0;
        primary.re = 8;
        primary.qs = 0;
        primary.qe = 8;
        primary.id = 0;
        primary.parent = 0;
        primary.sam_pri = true;

        let mut supplementary = mapped_reg_with_cigar();
        supplementary.rs = 8;
        supplementary.re = 16;
        supplementary.qs = 8;
        supplementary.qe = 16;
        supplementary.id = 0;
        supplementary.parent = 0;
        supplementary.sam_pri = false;

        let regs = vec![primary, supplementary];
        let rec = write_sam_record(
            &mi,
            "read1",
            b"ACGTACGTACGTACGT",
            b"",
            Some(&regs[0]),
            regs.len(),
            &regs,
            MapFlags::empty(),
            -1,
        );

        assert!(rec.contains("\tSA:Z:chr1,9,+,8S8M,60,0;"), "{}", rec);
    }
}
