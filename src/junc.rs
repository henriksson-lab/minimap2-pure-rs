//! BED/BED12 junction file parsing for splice-aware alignment.
//!
//! Reads junction annotations from BED/BED12 format files and stores them
//! in the index for use during splice-aware alignment.

use crate::index::MmIdx;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};

/// A junction interval on a reference sequence.
#[derive(Clone, Debug)]
pub struct JuncIntv {
    pub st: i32,
    pub en: i32,
    pub cnt: i32,
    pub strand: i8, // 1 = +, 2 = -, 0 = unknown
}

/// Junction database: stores junctions per reference sequence.
#[derive(Clone, Debug, Default)]
pub struct JuncDb {
    /// Junctions per reference, sorted by start position.
    pub juncs: Vec<Vec<JuncIntv>>,
}

pub const JUNC_ANNO: u16 = 0x1;
pub const JUNC_MISC: u16 = 0x2;

/// Junction jump edge used by the post-MAPQ jump rescue path (`mi->J` in C).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JumpEdge {
    pub off: i32,
    pub off2: i32,
    pub cnt: i32,
    pub strand: i16, // +1 / -1 / 0
    pub flag: u16,
}

/// Separate jump database for `-j/--pass1` splice rescue. This is distinct
/// from `JuncDb`, which backs splice scoring for `--junc-bed`.
#[derive(Clone, Debug, Default)]
pub struct JumpDb {
    pub jumps: Vec<Vec<JumpEdge>>,
}

impl JuncDb {
    /// Build a per-position junction bitmask over a reference window.
    ///
    /// Each byte encodes donor/acceptor bits for the position: forward-strand
    /// donor = 1, acceptor = 2; reverse-strand donor = 8, acceptor = 4.
    /// Matches `mm_idx_bed_junc()`. Annotations whose endpoints fall outside
    /// `[st, en)` are skipped.
    ///
    /// # Parameters
    /// * `rid` - 0-based reference id; out-of-range returns an all-zero buffer
    /// * `st` - inclusive start of the reference window
    /// * `en` - exclusive end of the reference window
    /// * `_rev` - unused (junction bits stay in genomic-strand space; DP handles read orientation)
    pub fn get_junc_array(&self, rid: u32, st: i32, en: i32, _rev: bool) -> Vec<u8> {
        let Some(len) = en.checked_sub(st).and_then(|len| usize::try_from(len).ok()) else {
            return Vec::new();
        };
        let mut junc = vec![0u8; len];
        if (rid as usize) >= self.juncs.len() {
            return junc;
        }
        for j in &self.juncs[rid as usize] {
            // Match minimap2/index.c:mm_idx_bed_junc():
            // BED annotations are stored in genomic-strand space and do not
            // depend on the current read/splice orientation. The downstream
            // DP interprets these fixed bits together with SPLICE_FOR/REV and
            // REV_CIGAR.
            if j.strand == 0 || j.st < st || j.en > en {
                continue;
            }
            let donor = i64::from(j.st) - i64::from(st);
            let acceptor = i64::from(j.en) - i64::from(st) - 1;
            if donor >= 0 && (donor as usize) < len {
                junc[donor as usize] |= if j.strand == 2 { 8 } else { 1 };
            }
            if acceptor >= 0 && (acceptor as usize) < len {
                junc[acceptor as usize] |= if j.strand == 2 { 4 } else { 2 };
            }
        }
        junc
    }
}

fn open_maybe_gzip(path: &str) -> io::Result<Box<dyn BufRead>> {
    let raw: Box<dyn Read> = if path == "-" {
        Box::new(io::stdin())
    } else {
        Box::new(File::open(path)?)
    };
    Ok(Box::new(BufReader::new(crate::bseq::open_maybe_gzip(raw)?)))
}

fn parse_c_atol(s: &str) -> i32 {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut sign = 1i64;
    if i < bytes.len() {
        if bytes[i] == b'-' {
            sign = -1;
            i += 1;
        } else if bytes[i] == b'+' {
            i += 1;
        }
    }
    let mut val = 0i64;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        val = val
            .saturating_mul(10)
            .saturating_add((bytes[i] - b'0') as i64);
        i += 1;
    }
    (val.saturating_mul(sign)).clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

fn parse_i32(s: Option<&&str>) -> Option<i32> {
    Some(parse_c_atol(s?))
}

fn parse_block_count(s: &str) -> Option<usize> {
    let first = s.as_bytes().first()?;
    if !first.is_ascii_digit() {
        return None;
    }
    Some(parse_c_atol(s).max(0) as usize)
}

fn parse_strand(s: Option<&&str>) -> i8 {
    match s.and_then(|s| s.as_bytes().first()).copied() {
        Some(b'+') => 1,
        Some(b'-') => 2,
        _ => 0,
    }
}

fn parse_comma_i32s(s: &str) -> Vec<i32> {
    s.split(',')
        .filter(|s| !s.is_empty())
        .map(parse_c_atol)
        .collect()
}

fn read_bed_intervals(
    mi: &mut MmIdx,
    path: &str,
    read_junc: bool,
    min_sc: i32,
) -> io::Result<Vec<Vec<JuncIntv>>> {
    let reader = open_maybe_gzip(path)?;
    let mut per_ref = vec![Vec::new(); mi.seqs.len()];

    mi.index_names();

    for line in reader.lines() {
        let line = line?;
        if line.is_empty()
            || line.starts_with('#')
            || line.starts_with("track")
            || line.starts_with("browser")
        {
            continue;
        }

        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() < 3 {
            continue;
        }

        let chrom = fields[0];
        let Some(chrom_start) = parse_i32(fields.get(1)) else {
            continue;
        };
        let Some(chrom_end) = parse_i32(fields.get(2)) else {
            continue;
        };
        if chrom_start < 0 || chrom_end <= chrom_start {
            continue;
        }
        if min_sc > 0 {
            let score = fields.get(4).map_or(0, |s| {
                if s.as_bytes()
                    .first()
                    .map(|b| b.is_ascii_digit())
                    .unwrap_or(false)
                {
                    parse_c_atol(s)
                } else {
                    -1
                }
            });
            if score < min_sc {
                continue;
            }
        }

        let Some(rid) = mi.name2id(chrom) else {
            continue;
        };
        let strand = parse_strand(fields.get(5));

        if read_junc && fields.len() >= 12 {
            if let Some(block_count) = fields.get(9).and_then(|s| parse_block_count(s)) {
                let block_sizes = parse_comma_i32s(fields[10]);
                let block_starts = parse_comma_i32s(fields[11]);
                if block_count > 0
                    && block_sizes.len() >= block_count
                    && block_starts.len() >= block_count
                {
                    let mut previous_end = None;
                    for (&start, &size) in block_starts.iter().zip(&block_sizes).take(block_count) {
                        let start = chrom_start
                            .checked_add(start)
                            .filter(|&start| start >= chrom_start);
                        let Some((start, end)) = start.and_then(|start| {
                            start
                                .checked_add(size)
                                .filter(|&end| size > 0 && end <= chrom_end)
                                .map(|end| (start, end))
                        }) else {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "invalid BED12 block bounds",
                            ));
                        };
                        if let Some(previous_end) = previous_end {
                            if start > previous_end {
                                per_ref[rid as usize].push(JuncIntv {
                                    st: previous_end,
                                    en: start,
                                    cnt: 1,
                                    strand,
                                });
                            }
                        }
                        previous_end = Some(end);
                    }
                    continue;
                }
            }
        }

        per_ref[rid as usize].push(JuncIntv {
            st: chrom_start,
            en: chrom_end,
            cnt: 1,
            strand,
        });
    }

    for juncs in &mut per_ref {
        juncs.sort_by_key(|j| (j.st, j.en));
        let mut merged: Vec<JuncIntv> = Vec::with_capacity(juncs.len());
        for junc in juncs.drain(..) {
            if let Some(last) = merged.last_mut() {
                if last.st == junc.st && last.en == junc.en {
                    last.cnt += junc.cnt;
                    continue;
                }
            }
            merged.push(junc);
        }
        *juncs = merged;
    }
    Ok(per_ref)
}

/// Read splice junctions from a BED/BED12 file and attach them to the index.
///
/// BED12 records contribute introns inferred from gaps between blocks. Records
/// with fewer than 12 fields are accepted as direct intervals, matching C
/// minimap2's fallback in `mm_idx_bed_read_core()`. Returns the number of
/// junctions loaded.
///
/// # Parameters
/// * `mi` - index to annotate; `mi.junc_db` is replaced
/// * `path` - path to a plain or gzipped BED file
pub fn read_junc_bed(mi: &mut MmIdx, path: &str) -> io::Result<usize> {
    let db = JuncDb {
        juncs: read_bed_intervals(mi, path, true, -1)?,
    };
    let n_junc = db.juncs.iter().map(Vec::len).sum();

    if n_junc > 0 {
        log::info!("read {} junctions from {}", n_junc, path);
    }
    mi.junc_db = Some(db);
    Ok(n_junc)
}

fn merge_jump_edges(edges: &mut Vec<JumpEdge>) {
    edges.sort_by_key(|e| (e.off, e.off2));
    let mut merged: Vec<JumpEdge> = Vec::with_capacity(edges.len());
    for edge in edges.drain(..) {
        if let Some(last) = merged.last_mut() {
            if last.off == edge.off && last.off2 == edge.off2 {
                last.cnt += edge.cnt;
                last.flag |= edge.flag;
                continue;
            }
        }
        merged.push(edge);
    }
    *edges = merged;
}

/// Read splice junctions and append bidirectional jump edges for `-j/--pass1` rescue.
///
/// For each BED12 intron `(st, en)` two `JumpEdge`s are pushed (`off→off2` and
/// reverse), then merged across calls. Returns the total edge count.
///
/// # Parameters
/// * `mi` - index to annotate; reuses `mi.jump_db` if present
/// * `path` - path to a plain or gzipped BED file
/// * `flag` - `JUNC_ANNO` or `JUNC_MISC`, merged via bitwise OR on duplicates
/// * `min_sc` - minimum BED score to accept; pass `-1` to disable the cutoff
pub fn read_jump_bed(mi: &mut MmIdx, path: &str, flag: u16, min_sc: i32) -> io::Result<usize> {
    let intervals = read_bed_intervals(mi, path, true, min_sc)?;
    let mut db = mi.jump_db.take().unwrap_or_else(|| JumpDb {
        jumps: vec![Vec::new(); mi.seqs.len()],
    });
    if db.jumps.len() < mi.seqs.len() {
        db.jumps.resize_with(mi.seqs.len(), Vec::new);
    }

    for (rid, juncs) in intervals.into_iter().enumerate() {
        for j in juncs {
            let strand = match j.strand {
                1 => 1,
                2 => -1,
                _ => 0,
            };
            db.jumps[rid].push(JumpEdge {
                off: j.st,
                off2: j.en,
                cnt: j.cnt,
                strand,
                flag,
            });
            db.jumps[rid].push(JumpEdge {
                off: j.en,
                off2: j.st,
                cnt: j.cnt,
                strand,
                flag,
            });
        }
        merge_jump_edges(&mut db.jumps[rid]);
    }

    let n_jump: usize = db.jumps.iter().map(Vec::len).sum();
    mi.jump_db = Some(db);
    Ok(n_jump)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    fn build_test_idx() -> MmIdx {
        let mut ref_file = tempfile::NamedTempFile::new().unwrap();
        writeln!(ref_file, ">chr1").unwrap();
        writeln!(
            ref_file,
            "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
        )
        .unwrap();
        ref_file.flush().unwrap();

        MmIdx::build_from_file(
            ref_file.path().to_str().unwrap(),
            10,
            15,
            14,
            crate::flags::IdxFlags::empty(),
            50_000_000,
            u64::MAX,
        )
        .unwrap()
        .unwrap()
    }

    #[test]
    fn test_read_junc_bed12() {
        let mut mi = build_test_idx();

        let mut bed = tempfile::NamedTempFile::new().unwrap();
        writeln!(bed, "chr1\t0\t50\tjunc1\t100\t+\t0\t50\t0\t2\t10,10\t0,30").unwrap();
        writeln!(bed, "chr1\t0\t50\texon\t100\t+\t0\t50\t0\t1\t50,\t0,").unwrap();
        bed.flush().unwrap();

        let n = read_junc_bed(&mut mi, bed.path().to_str().unwrap()).unwrap();
        assert_eq!(n, 1);
        let j = &mi.junc_db.as_ref().unwrap().juncs[0][0];
        assert_eq!((j.st, j.en, j.strand), (10, 30, 1));
        assert_eq!(j.cnt, 1);
    }

    #[test]
    fn test_read_junc_bed6_interval() {
        let mut mi = build_test_idx();

        let mut bed = tempfile::NamedTempFile::new().unwrap();
        writeln!(bed, "chr1\t12\t34\tjunc1\t100\t-").unwrap();
        bed.flush().unwrap();

        let n = read_junc_bed(&mut mi, bed.path().to_str().unwrap()).unwrap();
        assert_eq!(n, 1);
        let j = &mi.junc_db.as_ref().unwrap().juncs[0][0];
        assert_eq!((j.st, j.en, j.strand), (12, 34, 2));
        assert_eq!(j.cnt, 1);
    }

    #[test]
    fn test_read_junc_bed_preserves_duplicate_interval_count() {
        let mut mi = build_test_idx();

        let mut bed = tempfile::NamedTempFile::new().unwrap();
        writeln!(bed, "chr1\t0\t50\tjunc1\t100\t+\t0\t50\t0\t2\t10,10\t0,30").unwrap();
        writeln!(bed, "chr1\t0\t50\tjunc2\t100\t+\t0\t50\t0\t2\t10,10\t0,30").unwrap();
        bed.flush().unwrap();

        let n = read_junc_bed(&mut mi, bed.path().to_str().unwrap()).unwrap();
        assert_eq!(n, 1);
        let juncs = &mi.junc_db.as_ref().unwrap().juncs[0];
        assert_eq!(juncs.len(), 1);
        assert_eq!((juncs[0].st, juncs[0].en, juncs[0].strand), (10, 30, 1));
        assert_eq!(juncs[0].cnt, 2);
    }

    #[test]
    fn test_read_junc_bed_merges_duplicate_interval_across_strands() {
        let mut mi = build_test_idx();

        let mut bed = tempfile::NamedTempFile::new().unwrap();
        writeln!(bed, "chr1\t0\t50\tjunc1\t100\t+\t0\t50\t0\t2\t10,10\t0,30").unwrap();
        writeln!(bed, "chr1\t0\t50\tjunc2\t100\t-\t0\t50\t0\t2\t10,10\t0,30").unwrap();
        bed.flush().unwrap();

        let n = read_junc_bed(&mut mi, bed.path().to_str().unwrap()).unwrap();
        assert_eq!(n, 1);
        let juncs = &mi.junc_db.as_ref().unwrap().juncs[0];
        assert_eq!(juncs.len(), 1);
        assert_eq!((juncs[0].st, juncs[0].en, juncs[0].strand), (10, 30, 1));
        assert_eq!(juncs[0].cnt, 2);
    }

    #[test]
    fn test_read_junc_bed12_gzip() {
        let mut mi = build_test_idx();

        let gz = tempfile::NamedTempFile::new().unwrap();
        let mut encoder = GzEncoder::new(gz.reopen().unwrap(), Compression::default());
        writeln!(
            encoder,
            "chr1\t0\t50\tjunc1\t100\t+\t0\t50\t0\t2\t10,10\t0,30"
        )
        .unwrap();
        encoder.finish().unwrap();

        let n = read_junc_bed(&mut mi, gz.path().to_str().unwrap()).unwrap();
        assert_eq!(n, 1);
        let j = &mi.junc_db.as_ref().unwrap().juncs[0][0];
        assert_eq!((j.st, j.en, j.strand), (10, 30, 1));
        assert_eq!(j.cnt, 1);
    }

    #[test]
    fn test_get_junc_array_preserves_minus_strand_bits() {
        let db = JuncDb {
            juncs: vec![vec![JuncIntv {
                st: 12,
                en: 34,
                cnt: 1,
                strand: 2,
            }]],
        };
        let junc = db.get_junc_array(0, 10, 40, false);
        assert_eq!(junc[2], 8);
        assert_eq!(junc[23], 4);
    }

    #[test]
    fn test_get_junc_array_skips_unknown_strand_bits() {
        let db = JuncDb {
            juncs: vec![vec![JuncIntv {
                st: 12,
                en: 34,
                cnt: 1,
                strand: 0,
            }]],
        };
        let junc = db.get_junc_array(0, 10, 40, false);
        assert!(junc.iter().all(|&b| b == 0));
    }

    #[test]
    fn test_get_junc_array_skips_partial_window_overlap() {
        let db = JuncDb {
            juncs: vec![vec![JuncIntv {
                st: 12,
                en: 34,
                cnt: 1,
                strand: 1,
            }]],
        };
        let left_cut = db.get_junc_array(0, 13, 40, false);
        let right_cut = db.get_junc_array(0, 10, 33, false);
        assert!(left_cut.iter().all(|&b| b == 0));
        assert!(right_cut.iter().all(|&b| b == 0));
    }

    #[test]
    fn test_read_jump_bed_bed12_builds_bidirectional_edges() {
        let mut mi = build_test_idx();

        let mut bed = tempfile::NamedTempFile::new().unwrap();
        writeln!(bed, "chr1\t0\t50\tjunc1\t100\t+\t0\t50\t0\t2\t10,10\t0,30").unwrap();
        bed.flush().unwrap();

        let n = read_jump_bed(&mut mi, bed.path().to_str().unwrap(), JUNC_ANNO, -1).unwrap();
        assert_eq!(n, 2);
        let jumps = &mi.jump_db.as_ref().unwrap().jumps[0];
        assert_eq!(
            jumps,
            &vec![
                JumpEdge {
                    off: 10,
                    off2: 30,
                    cnt: 1,
                    strand: 1,
                    flag: JUNC_ANNO,
                },
                JumpEdge {
                    off: 30,
                    off2: 10,
                    cnt: 1,
                    strand: 1,
                    flag: JUNC_ANNO,
                },
            ]
        );
    }

    #[test]
    fn test_read_jump_bed_merges_duplicate_edges_and_flags() {
        let mut mi = build_test_idx();

        let mut anno = tempfile::NamedTempFile::new().unwrap();
        writeln!(anno, "chr1\t0\t50\tjunc1\t100\t+\t0\t50\t0\t2\t10,10\t0,30").unwrap();
        anno.flush().unwrap();
        read_jump_bed(&mut mi, anno.path().to_str().unwrap(), JUNC_ANNO, -1).unwrap();

        let mut pass1 = tempfile::NamedTempFile::new().unwrap();
        writeln!(pass1, "chr1\t0\t50\tjunc1\t10\t+\t0\t50\t0\t2\t10,10\t0,30").unwrap();
        pass1.flush().unwrap();
        read_jump_bed(&mut mi, pass1.path().to_str().unwrap(), JUNC_MISC, 5).unwrap();

        let jumps = &mi.jump_db.as_ref().unwrap().jumps[0];
        assert_eq!(jumps.len(), 2);
        assert_eq!(jumps[0].cnt, 2);
        assert_eq!(jumps[0].flag, JUNC_ANNO | JUNC_MISC);
        assert_eq!(jumps[1].cnt, 2);
        assert_eq!(jumps[1].flag, JUNC_ANNO | JUNC_MISC);
    }

    #[test]
    fn test_read_jump_bed_uses_duplicate_interval_count() {
        let mut mi = build_test_idx();

        let mut bed = tempfile::NamedTempFile::new().unwrap();
        writeln!(bed, "chr1\t0\t50\tjunc1\t100\t+\t0\t50\t0\t2\t10,10\t0,30").unwrap();
        writeln!(bed, "chr1\t0\t50\tjunc2\t100\t+\t0\t50\t0\t2\t10,10\t0,30").unwrap();
        bed.flush().unwrap();

        let n = read_jump_bed(&mut mi, bed.path().to_str().unwrap(), JUNC_ANNO, -1).unwrap();
        assert_eq!(n, 2);
        let jumps = &mi.jump_db.as_ref().unwrap().jumps[0];
        assert_eq!(jumps[0].cnt, 2);
        assert_eq!(jumps[1].cnt, 2);
    }

    #[test]
    fn test_read_jump_bed_min_score_zero_does_not_filter() {
        let mut mi = build_test_idx();

        let mut bed = tempfile::NamedTempFile::new().unwrap();
        writeln!(bed, "chr1\t0\t50\tjunc1\t-1\t+\t0\t50\t0\t2\t10,10\t0,30").unwrap();
        bed.flush().unwrap();

        let n = read_jump_bed(&mut mi, bed.path().to_str().unwrap(), JUNC_MISC, 0).unwrap();
        assert_eq!(n, 2);
    }

    #[test]
    fn test_bed_parser_accepts_c_atol_numeric_prefixes() {
        let mut mi = build_test_idx();

        let mut bed = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            bed,
            "chr1\t0bp\t50bp\tjunc1\t12score\t+\t0\t50\t0\t2blocks\t10bp,10bp\t0bp,30bp"
        )
        .unwrap();
        bed.flush().unwrap();

        let n = read_jump_bed(&mut mi, bed.path().to_str().unwrap(), JUNC_MISC, 10).unwrap();
        assert_eq!(n, 2);
        let jumps = &mi.jump_db.as_ref().unwrap().jumps[0];
        assert_eq!((jumps[0].off, jumps[0].off2), (10, 30));
        assert_eq!((jumps[1].off, jumps[1].off2), (30, 10));
    }

    #[test]
    fn test_bed_parser_treats_non_numeric_score_as_minus_one() {
        let mut mi = build_test_idx();

        let mut bed = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            bed,
            "chr1\t0\t50\tjunc1\tscore12\t+\t0\t50\t0\t2\t10,10\t0,30"
        )
        .unwrap();
        bed.flush().unwrap();

        let n = read_jump_bed(&mut mi, bed.path().to_str().unwrap(), JUNC_MISC, 1).unwrap();
        assert_eq!(n, 0);
    }

    #[test]
    fn test_bed_parser_uses_first_strand_byte_like_c() {
        let mut mi = build_test_idx();

        let mut bed = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            bed,
            "chr1\t0\t50\tjunc1\t100\t-extra\t0\t50\t0\t2\t10,10\t0,30"
        )
        .unwrap();
        bed.flush().unwrap();

        let n = read_junc_bed(&mut mi, bed.path().to_str().unwrap()).unwrap();
        assert_eq!(n, 1);
        let juncs = &mi.junc_db.as_ref().unwrap().juncs[0];
        assert_eq!(juncs.len(), 1);
        assert_eq!((juncs[0].st, juncs[0].en, juncs[0].strand), (10, 30, 2));
    }

    #[test]
    fn test_bed_parser_does_not_trim_leading_contig_whitespace() {
        let mut mi = build_test_idx();

        let mut bed = tempfile::NamedTempFile::new().unwrap();
        writeln!(bed, " chr1\t0\t50\tjunc1\t100\t+\t0\t50\t0\t2\t10,10\t0,30").unwrap();
        writeln!(
            bed,
            "\tchr1\t0\t50\tjunc1\t100\t+\t0\t50\t0\t2\t10,10\t0,30"
        )
        .unwrap();
        writeln!(bed, "chr1\t0\t50\tjunc1\t100\t+\t0\t50\t0\t2\t10,10\t0,30").unwrap();
        bed.flush().unwrap();

        let n = read_jump_bed(&mut mi, bed.path().to_str().unwrap(), JUNC_ANNO, -1).unwrap();
        assert_eq!(n, 2);
        let jumps = &mi.jump_db.as_ref().unwrap().jumps[0];
        assert_eq!(jumps[0].cnt, 1);
        assert_eq!(jumps[1].cnt, 1);
    }

    #[test]
    fn test_read_jump_bed_merge_preserves_first_strand() {
        let mut mi = build_test_idx();

        let mut unknown = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            unknown,
            "chr1\t0\t50\tjunc1\t100\t.\t0\t50\t0\t2\t10,10\t0,30"
        )
        .unwrap();
        unknown.flush().unwrap();
        read_jump_bed(&mut mi, unknown.path().to_str().unwrap(), JUNC_ANNO, -1).unwrap();

        let mut plus = tempfile::NamedTempFile::new().unwrap();
        writeln!(plus, "chr1\t0\t50\tjunc1\t100\t+\t0\t50\t0\t2\t10,10\t0,30").unwrap();
        plus.flush().unwrap();
        read_jump_bed(&mut mi, plus.path().to_str().unwrap(), JUNC_MISC, -1).unwrap();

        let jumps = &mi.jump_db.as_ref().unwrap().jumps[0];
        assert_eq!(jumps.len(), 2);
        assert_eq!(jumps[0].strand, 0);
        assert_eq!(jumps[1].strand, 0);
    }
}
