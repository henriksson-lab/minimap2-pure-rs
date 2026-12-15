use crate::bseq::{BseqFile, BseqRecord};
use crate::flags::MapFlags;
use crate::format::sam;
use crate::index::split::{self, SplitQueryRecord};
use crate::index::MmIdx;
use crate::map;
use crate::options::{self, MapOpt};
use crate::pe;
use crate::seq;
use rayon::prelude::*;
use std::borrow::Cow;
use std::fs::OpenOptions;
use std::io::{self, BufWriter, Write};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const PAF_CHUNK_FRAGMENTS: usize = 64;

fn open_query(path: &str, opt: &MapOpt) -> io::Result<BseqFile> {
    let mut fp = BseqFile::open(path)?;
    fp.set_strict_fastq(opt.flag.contains(MapFlags::STRICT_FASTQ));
    Ok(fp)
}

fn stdout_writer() -> BufWriter<io::StdoutLock<'static>> {
    BufWriter::with_capacity(1 << 20, io::stdout().lock())
}

fn mapping_thread_pool(n_threads: usize) -> io::Result<rayon::ThreadPool> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build()
        .map_err(io::Error::other)
}

fn add_rg_tag(line: &mut String, rg_id: Option<&str>) {
    let Some(rg_id) = rg_id else {
        return;
    };
    let tag = format!("\tRG:Z:{}", rg_id);
    let mut tabs_seen = 0usize;
    for (pos, ch) in line.char_indices() {
        if ch == '\t' {
            tabs_seen += 1;
            if tabs_seen == 11 {
                line.insert_str(pos, &tag);
                return;
            }
        }
    }
    line.push_str(&tag);
}

fn warn_unequal_pair_files() {
    diagnostic!(
        "[W::mm_bseq_read_frag2]\x1b[1;31m query files have different number of records; extra records skipped.\x1b[0m"
    );
}

fn read_two_file_pair_batch(
    fp1: &mut BseqFile,
    fp2: &mut BseqFile,
    chunk_size: i64,
    with_qual: bool,
) -> io::Result<Vec<(BseqRecord, BseqRecord)>> {
    let mut pairs = Vec::new();
    let mut total_len = 0i64;
    loop {
        let r1 = fp1.read_record_with_qual(with_qual)?;
        let r2 = fp2.read_record_with_qual(with_qual)?;
        match (r1, r2) {
            (Some(rec1), Some(rec2)) => {
                total_len += rec1.l_seq as i64 + rec2.l_seq as i64;
                pairs.push((rec1, rec2));
                if total_len >= chunk_size {
                    break;
                }
            }
            (Some(_), None) | (None, Some(_)) => {
                warn_unequal_pair_files();
                break;
            }
            (None, None) => break,
        }
    }
    Ok(pairs)
}

fn read_multi_file_fragment_batch(
    fps: &mut [BseqFile],
    chunk_size: i64,
    with_qual: bool,
) -> io::Result<Vec<Fragment>> {
    let mut records_flat = Vec::new();
    let mut total_len = 0i64;
    if fps.is_empty() {
        return Ok(Vec::new());
    }

    loop {
        let mut n_read = 0usize;
        let mut row = Vec::with_capacity(fps.len());
        for fp in fps.iter_mut() {
            if let Some(rec) = fp.read_record_with_qual(with_qual)? {
                row.push(rec);
                n_read += 1;
            }
        }

        if n_read < fps.len() {
            if n_read > 0 {
                warn_unequal_pair_files();
            }
            break;
        }

        for rec in row {
            total_len += rec.l_seq as i64;
            records_flat.push(rec);
        }

        if total_len >= chunk_size {
            break;
        }
    }

    let mut fragments = Vec::new();
    let mut current: Vec<BseqRecord> = Vec::new();
    for rec in records_flat {
        if current
            .last()
            .is_some_and(|prev| seq::qname_same(prev.name.as_bytes(), rec.name.as_bytes()))
        {
            current.push(rec);
        } else {
            if !current.is_empty() {
                fragments.push(Fragment { records: current });
            }
            current = vec![rec];
        }
    }
    if !current.is_empty() {
        fragments.push(Fragment { records: current });
    }

    Ok(fragments)
}

/// Map a FASTA/FASTQ(.gz) file against the index and write PAF to stdout.
///
/// # Parameters
/// * `mi` - minimap2 index
/// * `opt` - mapping options (`mini_batch_size` controls input chunking)
/// * `path` - path to the query file (`-` reads stdin)
/// * `n_threads` - size of the rayon worker pool used per batch
pub fn map_file_paf(mi: &MmIdx, opt: &MapOpt, path: &str, n_threads: usize) -> io::Result<()> {
    map_file_paf_to(mi, opt, path, n_threads, &mut stdout_writer())
}

/// Map a query file to PAF using a caller-supplied writer.
/// The writer is flushed on success. Input and output I/O errors are returned.
pub fn map_file_paf_to(
    mi: &MmIdx,
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    out: &mut dyn Write,
) -> io::Result<()> {
    let mut fp = open_query(path, opt)?;

    // Set up rayon thread pool
    let pool = mapping_thread_pool(n_threads)?;

    loop {
        let batch = fp.read_batch(opt.mini_batch_size, false)?;
        if batch.is_empty() {
            break;
        }

        // Map in parallel
        let results: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|rec| {
                    let result = map::map_query(mi, opt, &rec.name, &rec.seq);
                    map::format_paf_with_comment(
                        mi,
                        opt,
                        &rec.name,
                        &rec.seq,
                        Some(&rec.comment),
                        &result,
                    )
                })
                .collect()
        });

        // Write results sequentially
        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()?;
    Ok(())
}

/// Map a FASTA/FASTQ file against a split multi-part index and write PAF.
///
/// Used when the reference is too large for a single index — each query is
/// mapped against every part, then results are merged via `split::try_merge_split_query_records`.
///
/// # Parameters
/// * `mi` - merged-view index for output naming and lengths
/// * `parts` - per-part indices to map against
/// * `opt` - shared mapping options (per-part copies adjust `mid_occ`/`max_occ`)
/// * `path` - path to the query file
/// * `n_threads` - rayon thread-pool size
pub fn map_file_paf_split(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
) -> io::Result<()> {
    map_file_paf_split_to(mi, parts, opt, path, n_threads, &mut stdout_writer())
}

pub(crate) fn map_file_paf_split_to(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    out: &mut dyn Write,
) -> io::Result<()> {
    let mut fp = open_query(path, opt)?;
    let part_opts = prepare_part_opts(parts, opt);
    let rid_shifts = rid_shifts(mi, parts)?;

    let pool = mapping_thread_pool(n_threads)?;

    loop {
        let batch = fp.read_batch(opt.mini_batch_size, false)?;
        if batch.is_empty() {
            break;
        }
        let results: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|rec| {
                    let result =
                        map_split_query(parts, &part_opts, &rid_shifts, opt, &rec.name, &rec.seq)?;
                    Ok(map::format_paf_with_comment(
                        mi,
                        opt,
                        &rec.name,
                        &rec.seq,
                        Some(&rec.comment),
                        &result,
                    ))
                })
                .collect::<io::Result<_>>()
        })?;
        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()
}

/// Map a FASTA/FASTQ(.gz) file against the index and write SAM to stdout.
///
/// Emits SAM `@HD`/`@SQ`/`@PG` header first, then one SAM record per region.
///
/// # Parameters
/// * `mi` - minimap2 index
/// * `opt` - mapping options
/// * `path` - path to the query file
/// * `n_threads` - rayon thread-pool size
/// * `rg` - optional `@RG` header line (e.g. `"@RG\tID:foo\tSM:bar"`); ID propagates as the `RG:Z:` tag
/// * `args` - original command-line arguments emitted in the `@PG` header
pub fn map_file_sam(
    mi: &MmIdx,
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    rg: Option<&str>,
    args: &[String],
) -> io::Result<()> {
    map_file_sam_to(
        mi,
        opt,
        path,
        n_threads,
        rg,
        Some(args),
        &mut stdout_writer(),
    )
}

pub fn map_file_sam_no_hdr(
    mi: &MmIdx,
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    rg: Option<&str>,
) -> io::Result<()> {
    map_file_sam_to(mi, opt, path, n_threads, rg, None, &mut stdout_writer())
}

/// Map a query file to SAM using a caller-supplied writer.
/// Pass the program arguments to emit a header, or `None` for records only.
/// The writer is flushed on success. Input and output I/O errors are returned.
pub fn map_file_sam_to(
    mi: &MmIdx,
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    rg: Option<&str>,
    args: Option<&[String]>,
    out: &mut dyn Write,
) -> io::Result<()> {
    if let Some(args) = args {
        writeln!(out, "{}", sam::write_sam_hdr(mi, rg, args))?;
    }
    let mut fp = open_query(path, opt)?;
    let rg_id = rg.and_then(sam::read_group_id);

    let pool = mapping_thread_pool(n_threads)?;

    let with_qual = !opt.flag.contains(MapFlags::NO_QUAL);
    loop {
        let batch = fp.read_batch(opt.mini_batch_size, with_qual)?;
        if batch.is_empty() {
            break;
        }

        let results: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|rec| {
                    let result = map::map_query(mi, opt, &rec.name, &rec.seq);
                    let mut lines = Vec::new();
                    if opt.flag.contains(MapFlags::OUT_JUNC) {
                        for r in &result.regs {
                            if r.id == r.parent && r.mapq >= 10 {
                                lines.extend(map::format_junc(mi, &rec.name, r));
                            }
                        }
                    } else if result.regs.is_empty() {
                        if !opt.flag.contains(MapFlags::SAM_HIT_ONLY) {
                            let mut line = sam::write_sam_record_with_comment(
                                mi,
                                &rec.name,
                                &rec.seq,
                                &rec.qual,
                                None,
                                0,
                                &[],
                                opt.flag,
                                result.rep_len,
                                Some(&rec.comment),
                            );
                            add_rg_tag(&mut line, rg_id.as_deref());
                            lines.push(line);
                        }
                    } else {
                        for r in result.regs.iter() {
                            if opt.flag.contains(MapFlags::NO_PRINT_2ND) && r.id != r.parent {
                                continue;
                            }
                            let mut line = sam::write_sam_record_with_comment(
                                mi,
                                &rec.name,
                                &rec.seq,
                                &rec.qual,
                                Some(r),
                                result.regs.len(),
                                &result.regs,
                                opt.flag,
                                result.rep_len,
                                Some(&rec.comment),
                            );
                            add_rg_tag(&mut line, rg_id.as_deref());
                            lines.push(line);
                        }
                    }
                    lines
                })
                .collect()
        });

        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()
}

/// Map a FASTA/FASTQ file against a split multi-part index and write SAM.
///
/// # Parameters
/// * `mi` - merged-view index used for SAM headers
/// * `parts` - per-part indices to map against
/// * `opt` - shared mapping options
/// * `path` - path to the query file
/// * `n_threads` - rayon thread-pool size
/// * `rg` - optional `@RG` header line
/// * `args` - original command-line arguments for the `@PG` header
pub fn map_file_sam_split(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    rg: Option<&str>,
    args: &[String],
) -> io::Result<()> {
    map_file_sam_split_to(
        mi,
        parts,
        opt,
        path,
        n_threads,
        rg,
        args,
        &mut stdout_writer(),
    )
}

pub(crate) fn map_file_sam_split_to(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    rg: Option<&str>,
    args: &[String],
    out: &mut dyn Write,
) -> io::Result<()> {
    let mut fp = open_query(path, opt)?;
    let hdr = sam::write_sam_hdr(mi, rg, args);
    writeln!(out, "{}", hdr)?;
    let rg_id = rg.and_then(sam::read_group_id);

    let part_opts = prepare_part_opts(parts, opt);
    let rid_shifts = rid_shifts(mi, parts)?;
    let pool = mapping_thread_pool(n_threads)?;

    let with_qual = !opt.flag.contains(MapFlags::NO_QUAL);
    loop {
        let batch = fp.read_batch(opt.mini_batch_size, with_qual)?;
        if batch.is_empty() {
            break;
        }
        let results: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|rec| {
                    let result =
                        map_split_query(parts, &part_opts, &rid_shifts, opt, &rec.name, &rec.seq)?;
                    let mut lines = Vec::new();
                    if opt.flag.contains(MapFlags::OUT_JUNC) {
                        for r in &result.regs {
                            if r.id == r.parent && r.mapq >= 10 {
                                lines.extend(map::format_junc(mi, &rec.name, r));
                            }
                        }
                    } else if result.regs.is_empty() {
                        if !opt.flag.contains(MapFlags::SAM_HIT_ONLY) {
                            let mut line = sam::write_sam_record_with_comment(
                                mi,
                                &rec.name,
                                &rec.seq,
                                &rec.qual,
                                None,
                                0,
                                &[],
                                opt.flag,
                                result.rep_len,
                                Some(&rec.comment),
                            );
                            add_rg_tag(&mut line, rg_id.as_deref());
                            lines.push(line);
                        }
                    } else {
                        for r in result.regs.iter() {
                            if opt.flag.contains(MapFlags::NO_PRINT_2ND) && r.id != r.parent {
                                continue;
                            }
                            let mut line = sam::write_sam_record_with_comment(
                                mi,
                                &rec.name,
                                &rec.seq,
                                &rec.qual,
                                Some(r),
                                result.regs.len(),
                                &result.regs,
                                opt.flag,
                                result.rep_len,
                                Some(&rec.comment),
                            );
                            add_rg_tag(&mut line, rg_id.as_deref());
                            lines.push(line);
                        }
                    }
                    Ok(lines)
                })
                .collect::<io::Result<_>>()
        })?;
        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()
}

/// Map one index part and append records for a later disk merge.
/// The query must be a file that can be reopened for the merge.
pub fn write_split_single_part_records(
    prefix: &str,
    part_idx: usize,
    mi: &MmIdx,
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
) -> io::Result<()> {
    let mut part_opt = opt.clone();
    options::mapopt_update(&mut part_opt, mi);
    write_split_single_part_records_with_options(prefix, part_idx, mi, &part_opt, path, n_threads)
}

pub(crate) fn write_split_single_part_records_with_options(
    prefix: &str,
    part_idx: usize,
    mi: &MmIdx,
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
) -> io::Result<()> {
    require_disk_split_query_path(path)?;
    let mut fp = open_query(path, opt)?;
    let mut out = OpenOptions::new()
        .append(true)
        .open(split::split_tmp_path(prefix, part_idx))?;
    let pool = mapping_thread_pool(n_threads)?;

    let with_qual = !opt.flag.contains(MapFlags::NO_QUAL);
    loop {
        let batch = fp.read_batch(opt.mini_batch_size, with_qual)?;
        if batch.is_empty() {
            break;
        }
        let records: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|rec| {
                    let result = map::map_query(mi, opt, &rec.name, &rec.seq);
                    split_record(result, opt.flag.contains(MapFlags::CIGAR))
                })
                .collect::<io::Result<_>>()
        })?;
        for record in &records {
            split::write_split_query_record(&mut out, record, opt.flag.contains(MapFlags::CIGAR))?;
        }
    }
    out.flush()
}

fn require_disk_split_query_path(path: &str) -> io::Result<()> {
    if path == "-" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "disk split mapping must reopen the query file and cannot read from stdin",
        ));
    }
    Ok(())
}

pub(crate) fn map_file_single_split_disk_to(
    mi: &MmIdx,
    prefix: &str,
    n_parts: usize,
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    rg: Option<&str>,
    args: &[String],
    out: &mut dyn Write,
) -> io::Result<()> {
    require_disk_split_query_path(path)?;
    let ref_tags = opt.flag.contains(MapFlags::CIGAR)
        && opt
            .flag
            .intersects(MapFlags::OUT_CS | MapFlags::OUT_MD | MapFlags::OUT_DS);
    if (ref_tags || opt.flag.contains(MapFlags::OUT_JUNC)) && mi.packed_seq.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "split output requires packed reference bases",
        ));
    }
    let mut readers = Vec::new();
    for part in 0..n_parts {
        let mut reader =
            std::io::BufReader::new(std::fs::File::open(split::split_tmp_path(prefix, part))?);
        let header = split::read_split_header(&mut reader)?;
        if i32::try_from(header.k).ok() != Some(mi.k) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "inconsistent split k-mer size",
            ));
        }
        readers.push((reader, header.seqs.len()));
    }
    let rid_shifts = checked_rid_shifts(readers.iter().map(|&(_, count)| count), mi.seqs.len())?;

    let mut fp = open_query(path, opt)?;
    let rg_id = rg.and_then(sam::read_group_id);
    if opt.flag.contains(MapFlags::OUT_SAM) {
        let hdr = sam::write_sam_hdr(mi, rg, args);
        writeln!(out, "{}", hdr)?;
    }

    let _pool = mapping_thread_pool(n_threads)?;
    let with_qual = !opt.flag.contains(MapFlags::NO_QUAL);
    loop {
        let batch = fp.read_batch(opt.mini_batch_size, with_qual)?;
        if batch.is_empty() {
            break;
        }
        for rec in &batch {
            let mut records = Vec::with_capacity(n_parts);
            for (reader, count) in &mut readers {
                let record =
                    split::read_split_query_record(reader, opt.flag.contains(MapFlags::CIGAR))?;
                if record
                    .regs
                    .iter()
                    .any(|r| r.rid < 0 || r.rid as usize >= *count)
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "reference ID outside split part",
                    ));
                }
                records.push(record);
            }
            let result = merge_split_results(&records, &rid_shifts, opt, mi.k, rec.l_seq)?;
            for r in &result.regs {
                crate::format::validate_record_bounds(mi, r, rec.l_seq as i32, opt.flag)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            }
            if opt.flag.contains(MapFlags::OUT_SAM) {
                let mut lines = Vec::new();
                format_single_sam_records(mi, opt, rec, &result, rg_id.as_deref(), &mut lines);
                for line in &lines {
                    writeln!(out, "{}", line)?;
                }
            } else {
                let lines = map::format_paf_segment_with_comment(
                    mi,
                    opt,
                    &rec.name,
                    &rec.seq,
                    Some(&rec.comment),
                    &result,
                    1,
                    0,
                );
                for line in &lines {
                    writeln!(out, "{}", line)?;
                }
            }
        }
    }
    out.flush()
}

/// Merge on-disk records written for a query file that can be reopened.
pub fn map_file_single_split_disk(
    mi: &MmIdx,
    prefix: &str,
    n_parts: usize,
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    rg: Option<&str>,
    args: &[String],
) -> io::Result<()> {
    map_file_single_split_disk_to(
        mi,
        prefix,
        n_parts,
        opt,
        path,
        n_threads,
        rg,
        args,
        &mut stdout_writer(),
    )
}

struct Fragment {
    records: Vec<BseqRecord>,
}

const CHECK_PAIR_THRES: usize = 1_000_000;

fn read_fragment_batch(
    fp: &mut BseqFile,
    pending: &mut Option<BseqRecord>,
    chunk_size: i64,
    with_qual: bool,
) -> io::Result<Vec<Fragment>> {
    let mut fragments = Vec::new();
    let mut total_len = 0i64;
    loop {
        let first = match pending.take() {
            Some(rec) => rec,
            None => match fp.read_record_with_qual(with_qual)? {
                Some(rec) => rec,
                None => break,
            },
        };
        let mut records = vec![first];
        let mut completing_short_boundary = false;
        loop {
            if total_len + records.iter().map(|rec| rec.l_seq as i64).sum::<i64>() >= chunk_size {
                if records
                    .last()
                    .is_some_and(|rec| rec.l_seq >= CHECK_PAIR_THRES)
                    && !completing_short_boundary
                {
                    break;
                }
                completing_short_boundary = true;
            }
            match fp.read_record_with_qual(with_qual)? {
                Some(next) if seq::qname_same(records[0].name.as_bytes(), next.name.as_bytes()) => {
                    records.push(next);
                }
                Some(next) => {
                    *pending = Some(next);
                    break;
                }
                None => break,
            }
        }
        for rec in &mut records {
            total_len += rec.l_seq as i64;
        }
        fragments.push(Fragment { records });
        if total_len >= chunk_size {
            break;
        }
    }
    Ok(fragments)
}

/// Map a FASTA/FASTQ file in fragment mode (multi-segment same-name reads) and write PAF.
///
/// Adjacent records sharing a query name are grouped into one fragment so they
/// can be chained together (used for paired-end and Hi-C-like inputs).
///
/// # Parameters
/// * `mi` - minimap2 index
/// * `opt` - mapping options
/// * `path` - path to the query file (must have grouped records by name)
/// * `n_threads` - rayon thread-pool size
pub fn map_file_frag_paf(mi: &MmIdx, opt: &MapOpt, path: &str, n_threads: usize) -> io::Result<()> {
    map_file_frag_paf_to(mi, opt, path, n_threads, &mut stdout_writer())
}

pub(crate) fn map_file_frag_paf_to(
    mi: &MmIdx,
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    out: &mut dyn Write,
) -> io::Result<()> {
    let mut fp = open_query(path, opt)?;
    let mut pending = None;
    let phase_timing = std::env::var_os("MM2RS_PHASE_TIMING").is_some();
    let mut read_time = Duration::ZERO;
    let mut map_time = Duration::ZERO;
    let mut write_time = Duration::ZERO;
    let mut n_batches = 0usize;
    let mut n_fragments = 0usize;

    let pool = mapping_thread_pool(n_threads)?;

    loop {
        let start = Instant::now();
        let batch = read_fragment_batch(&mut fp, &mut pending, opt.mini_batch_size, false)?;
        if phase_timing {
            read_time += start.elapsed();
        }
        if batch.is_empty() {
            break;
        }
        n_batches += 1;
        n_fragments += batch.len();
        let start = Instant::now();
        let results: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|frag| format_fragment_paf(mi, opt, None, frag))
                .collect::<io::Result<_>>()
        })?;
        if phase_timing {
            map_time += start.elapsed();
        }
        let start = Instant::now();
        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
        if phase_timing {
            write_time += start.elapsed();
        }
    }
    let start = Instant::now();
    out.flush()?;
    if phase_timing {
        write_time += start.elapsed();
        let total = read_time + map_time + write_time;
        diagnostic!(
            "[M::mm2rs_phase] frag_paf batches={} fragments={} read={:.3}s map={:.3}s write={:.3}s total_measured={:.3}s",
            n_batches,
            n_fragments,
            read_time.as_secs_f64(),
            map_time.as_secs_f64(),
            write_time.as_secs_f64(),
            total.as_secs_f64()
        );
    }
    Ok(())
}

pub fn map_files_frag_paf(
    mi: &MmIdx,
    opt: &MapOpt,
    paths: &[String],
    n_threads: usize,
) -> io::Result<()> {
    map_files_frag_paf_to(mi, opt, paths, n_threads, &mut stdout_writer())
}

pub(crate) fn map_files_frag_paf_to(
    mi: &MmIdx,
    opt: &MapOpt,
    paths: &[String],
    n_threads: usize,
    out: &mut dyn Write,
) -> io::Result<()> {
    let mut fps = paths
        .iter()
        .map(|path| open_query(path, opt))
        .collect::<io::Result<Vec<_>>>()?;
    let phase_timing = std::env::var_os("MM2RS_PHASE_TIMING").is_some();
    let mut read_time = Duration::ZERO;
    let mut map_time = Duration::ZERO;
    let mut write_time = Duration::ZERO;
    let mut n_batches = 0usize;
    let mut n_fragments = 0usize;

    let pool = mapping_thread_pool(n_threads)?;

    loop {
        let start = Instant::now();
        let batch = read_multi_file_fragment_batch(&mut fps, opt.mini_batch_size, false)?;
        if phase_timing {
            read_time += start.elapsed();
        }
        if batch.is_empty() {
            break;
        }
        n_batches += 1;
        n_fragments += batch.len();
        let start = Instant::now();
        let results: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|frag| format_fragment_paf(mi, opt, None, frag))
                .collect::<io::Result<_>>()
        })?;
        if phase_timing {
            map_time += start.elapsed();
        }
        let start = Instant::now();
        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
        if phase_timing {
            write_time += start.elapsed();
        }
    }
    let start = Instant::now();
    out.flush()?;
    if phase_timing {
        write_time += start.elapsed();
        let total = read_time + map_time + write_time;
        diagnostic!(
            "[M::mm2rs_phase] multi_file_frag_paf batches={} fragments={} read={:.3}s map={:.3}s write={:.3}s total_measured={:.3}s",
            n_batches,
            n_fragments,
            read_time.as_secs_f64(),
            map_time.as_secs_f64(),
            write_time.as_secs_f64(),
            total.as_secs_f64()
        );
    }
    Ok(())
}

/// Map a fragment-grouped FASTA/FASTQ file against a split multi-part index and write PAF.
///
/// # Parameters
/// * `mi` - merged-view index for output naming
/// * `parts` - per-part indices
/// * `opt` - shared mapping options
/// * `path` - path to the query file
/// * `n_threads` - rayon thread-pool size
pub fn map_file_frag_paf_split(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
) -> io::Result<()> {
    map_file_frag_paf_split_to(mi, parts, opt, path, n_threads, &mut stdout_writer())
}

pub(crate) fn map_file_frag_paf_split_to(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    out: &mut dyn Write,
) -> io::Result<()> {
    let mut fp = open_query(path, opt)?;
    let mut pending = None;
    let part_opts = prepare_part_opts(parts, opt);
    let shifts = rid_shifts(mi, parts)?;

    let pool = mapping_thread_pool(n_threads)?;

    loop {
        let batch = read_fragment_batch(&mut fp, &mut pending, opt.mini_batch_size, false)?;
        if batch.is_empty() {
            break;
        }
        let results: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|frag| format_fragment_paf(mi, opt, Some((parts, &part_opts, &shifts)), frag))
                .collect::<io::Result<_>>()
        })?;
        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()
}

pub fn map_files_frag_paf_split(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    paths: &[String],
    n_threads: usize,
) -> io::Result<()> {
    map_files_frag_paf_split_to(mi, parts, opt, paths, n_threads, &mut stdout_writer())
}

pub(crate) fn map_files_frag_paf_split_to(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    paths: &[String],
    n_threads: usize,
    out: &mut dyn Write,
) -> io::Result<()> {
    let mut fps = paths
        .iter()
        .map(|path| open_query(path, opt))
        .collect::<io::Result<Vec<_>>>()?;
    let part_opts = prepare_part_opts(parts, opt);
    let shifts = rid_shifts(mi, parts)?;

    let pool = mapping_thread_pool(n_threads)?;

    loop {
        let batch = read_multi_file_fragment_batch(&mut fps, opt.mini_batch_size, false)?;
        if batch.is_empty() {
            break;
        }
        let results: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|frag| format_fragment_paf(mi, opt, Some((parts, &part_opts, &shifts)), frag))
                .collect::<io::Result<_>>()
        })?;
        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()
}

/// Map a fragment-grouped FASTA/FASTQ file and write SAM.
///
/// # Parameters
/// * `mi` - minimap2 index
/// * `opt` - mapping options
/// * `path` - path to the query file (records sharing a name are one fragment)
/// * `n_threads` - rayon thread-pool size
/// * `rg` - optional `@RG` header line
/// * `args` - command-line arguments emitted in the `@PG` header
pub fn map_file_frag_sam(
    mi: &MmIdx,
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    rg: Option<&str>,
    args: &[String],
) -> io::Result<()> {
    map_file_frag_sam_to(
        mi,
        opt,
        path,
        n_threads,
        rg,
        Some(args),
        &mut stdout_writer(),
    )
}

pub fn map_files_frag_sam(
    mi: &MmIdx,
    opt: &MapOpt,
    paths: &[String],
    n_threads: usize,
    rg: Option<&str>,
    args: &[String],
) -> io::Result<()> {
    map_files_frag_sam_to(
        mi,
        opt,
        paths,
        n_threads,
        rg,
        Some(args),
        &mut stdout_writer(),
    )
}

pub fn map_file_frag_sam_no_hdr(
    mi: &MmIdx,
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    rg: Option<&str>,
) -> io::Result<()> {
    map_file_frag_sam_to(mi, opt, path, n_threads, rg, None, &mut stdout_writer())
}

pub(crate) fn map_file_frag_sam_to(
    mi: &MmIdx,
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    rg: Option<&str>,
    args: Option<&[String]>,
    out: &mut dyn Write,
) -> io::Result<()> {
    if let Some(args) = args {
        writeln!(out, "{}", sam::write_sam_hdr(mi, rg, args))?;
    }
    let mut fp = open_query(path, opt)?;
    let mut pending = None;
    let rg_id = rg.and_then(sam::read_group_id);

    let pool = mapping_thread_pool(n_threads)?;

    let with_qual = !opt.flag.contains(MapFlags::NO_QUAL);
    loop {
        let batch = read_fragment_batch(&mut fp, &mut pending, opt.mini_batch_size, with_qual)?;
        if batch.is_empty() {
            break;
        }
        let results: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|frag| format_fragment_sam(mi, opt, None, frag, rg_id.as_deref()))
                .collect::<io::Result<_>>()
        })?;
        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()
}

pub fn map_files_frag_sam_no_hdr(
    mi: &MmIdx,
    opt: &MapOpt,
    paths: &[String],
    n_threads: usize,
    rg: Option<&str>,
) -> io::Result<()> {
    map_files_frag_sam_to(mi, opt, paths, n_threads, rg, None, &mut stdout_writer())
}

pub(crate) fn map_files_frag_sam_to(
    mi: &MmIdx,
    opt: &MapOpt,
    paths: &[String],
    n_threads: usize,
    rg: Option<&str>,
    args: Option<&[String]>,
    out: &mut dyn Write,
) -> io::Result<()> {
    if let Some(args) = args {
        writeln!(out, "{}", sam::write_sam_hdr(mi, rg, args))?;
    }
    let mut fps = paths
        .iter()
        .map(|path| open_query(path, opt))
        .collect::<io::Result<Vec<_>>>()?;
    let rg_id = rg.and_then(sam::read_group_id);

    let pool = mapping_thread_pool(n_threads)?;

    let with_qual = !opt.flag.contains(MapFlags::NO_QUAL);
    loop {
        let batch = read_multi_file_fragment_batch(&mut fps, opt.mini_batch_size, with_qual)?;
        if batch.is_empty() {
            break;
        }
        let results: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|frag| format_fragment_sam(mi, opt, None, frag, rg_id.as_deref()))
                .collect::<io::Result<_>>()
        })?;
        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()
}

/// Map a fragment-grouped FASTA/FASTQ file against a split multi-part index and write SAM.
///
/// # Parameters
/// * `mi` - merged-view index used for SAM headers
/// * `parts` - per-part indices
/// * `opt` - shared mapping options
/// * `path` - path to the query file
/// * `n_threads` - rayon thread-pool size
/// * `rg` - optional `@RG` header line
/// * `args` - command-line arguments for the `@PG` header
pub fn map_file_frag_sam_split(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    rg: Option<&str>,
    args: &[String],
) -> io::Result<()> {
    map_file_frag_sam_split_to(
        mi,
        parts,
        opt,
        path,
        n_threads,
        rg,
        args,
        &mut stdout_writer(),
    )
}

pub(crate) fn map_file_frag_sam_split_to(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    rg: Option<&str>,
    args: &[String],
    out: &mut dyn Write,
) -> io::Result<()> {
    let mut fp = open_query(path, opt)?;
    let mut pending = None;

    let hdr = sam::write_sam_hdr(mi, rg, args);
    writeln!(out, "{}", hdr)?;
    let rg_id = rg.and_then(sam::read_group_id);

    let part_opts = prepare_part_opts(parts, opt);
    let shifts = rid_shifts(mi, parts)?;
    let pool = mapping_thread_pool(n_threads)?;

    let with_qual = !opt.flag.contains(MapFlags::NO_QUAL);
    loop {
        let batch = read_fragment_batch(&mut fp, &mut pending, opt.mini_batch_size, with_qual)?;
        if batch.is_empty() {
            break;
        }
        let results: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|frag| {
                    format_fragment_sam(
                        mi,
                        opt,
                        Some((parts, &part_opts, &shifts)),
                        frag,
                        rg_id.as_deref(),
                    )
                })
                .collect::<io::Result<_>>()
        })?;
        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()
}

pub fn map_files_frag_sam_split(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    paths: &[String],
    n_threads: usize,
    rg: Option<&str>,
    args: &[String],
) -> io::Result<()> {
    map_files_frag_sam_split_to(
        mi,
        parts,
        opt,
        paths,
        n_threads,
        rg,
        args,
        &mut stdout_writer(),
    )
}

pub(crate) fn map_files_frag_sam_split_to(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    paths: &[String],
    n_threads: usize,
    rg: Option<&str>,
    args: &[String],
    out: &mut dyn Write,
) -> io::Result<()> {
    let mut fps = paths
        .iter()
        .map(|path| open_query(path, opt))
        .collect::<io::Result<Vec<_>>>()?;

    let hdr = sam::write_sam_hdr(mi, rg, args);
    writeln!(out, "{}", hdr)?;
    let rg_id = rg.and_then(sam::read_group_id);

    let part_opts = prepare_part_opts(parts, opt);
    let shifts = rid_shifts(mi, parts)?;
    let pool = mapping_thread_pool(n_threads)?;

    let with_qual = !opt.flag.contains(MapFlags::NO_QUAL);
    loop {
        let batch = read_multi_file_fragment_batch(&mut fps, opt.mini_batch_size, with_qual)?;
        if batch.is_empty() {
            break;
        }
        let results: Vec<_> = pool.install(|| {
            batch
                .par_iter()
                .map(|frag| {
                    format_fragment_sam(
                        mi,
                        opt,
                        Some((parts, &part_opts, &shifts)),
                        frag,
                        rg_id.as_deref(),
                    )
                })
                .collect::<io::Result<_>>()
        })?;
        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()
}

type SplitRefs<'a> = (&'a [MmIdx], &'a [MapOpt], &'a [u32]);

fn map_fragment_results(
    mi: &MmIdx,
    opt: &MapOpt,
    split_refs: Option<SplitRefs<'_>>,
    frag: &Fragment,
) -> io::Result<Vec<map::MapResult>> {
    if frag.records.len() > crate::types::MM_MAX_SEG {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "too many query segments in fragment",
        ));
    }
    if frag.records.is_empty() {
        return Ok(Vec::new());
    }
    if frag.records.len() > 1 && opt.flag.contains(MapFlags::QSTRAND) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "QSTRAND requires a single query segment",
        ));
    }
    if frag.records.len() == 1 {
        let rec = &frag.records[0];
        return Ok(vec![match split_refs {
            Some((parts, part_opts, shifts)) => {
                map_split_query(parts, part_opts, shifts, opt, &rec.name, &rec.seq)?
            }
            None => map::map_query(mi, opt, &rec.name, &rec.seq),
        }]);
    }

    let mut oriented = Vec::with_capacity(frag.records.len());
    let mut revcomped = Vec::with_capacity(frag.records.len());
    for (i, rec) in frag.records.iter().enumerate() {
        let rev = frag.records.len() == 2 && ((opt.pe_ori >> (1 - i)) & 1 != 0);
        let mut seq = rec.seq.clone();
        if rev {
            seq::revcomp_ascii(&mut seq);
        }
        oriented.push(seq);
        revcomped.push(rev);
    }
    let qseqs: Vec<&[u8]> = oriented.iter().map(Vec::as_slice).collect();
    if opt.flag.contains(MapFlags::INDEPEND_SEG) {
        let mut results: Vec<_> = frag
            .records
            .iter()
            .zip(&qseqs)
            .map(|(rec, qseq)| match split_refs {
                Some((parts, part_opts, shifts)) => {
                    map_split_query(parts, part_opts, shifts, opt, &rec.name, qseq)
                }
                None => Ok(map::map_query(mi, opt, &rec.name, qseq)),
            })
            .collect::<io::Result<_>>()?;
        for (result, (rec, rev)) in results.iter_mut().zip(frag.records.iter().zip(revcomped)) {
            restore_pair_orientation(result, rec.l_seq as i32, rev);
        }
        return Ok(results);
    }
    let qname = &frag.records[0].name;
    let mut results = match split_refs {
        Some((parts, part_opts, shifts)) => {
            map_split_fragment_queries(parts, part_opts, shifts, opt, qname, &qseqs)?
        }
        None => map::map_frag_queries(mi, opt, qname, &qseqs),
    };
    if split_refs.is_some() && results.len() == 2 {
        let (left, right) = results.split_at_mut(1);
        let split_merge_gap = right[0].frag_gap;
        pair_results_with_gap(
            opt,
            split_merge_gap,
            frag.records[0].l_seq as i32,
            frag.records[1].l_seq as i32,
            &mut left[0],
            &mut right[0],
        );
    }
    for (result, (rec, rev)) in results.iter_mut().zip(frag.records.iter().zip(revcomped)) {
        restore_pair_orientation(result, rec.l_seq as i32, rev);
    }
    Ok(results)
}

fn map_pair_queries(
    mi: &MmIdx,
    opt: &MapOpt,
    qname0: &str,
    qname1: &str,
    qseqs: &[&[u8]],
) -> Vec<map::MapResult> {
    if opt.flag.contains(MapFlags::INDEPEND_SEG) {
        vec![
            map::map_query(mi, opt, qname0, qseqs[0]),
            map::map_query(mi, opt, qname1, qseqs[1]),
        ]
    } else {
        map::map_frag_queries(mi, opt, qname0, qseqs)
    }
}

fn format_fragment_paf(
    mi: &MmIdx,
    opt: &MapOpt,
    split_refs: Option<SplitRefs<'_>>,
    frag: &Fragment,
) -> io::Result<Vec<String>> {
    let results = map_fragment_results(mi, opt, split_refs, frag)?;
    let n_seg = frag.records.len() as i32;
    let mut lines = Vec::new();
    for (seg_idx, (rec, result)) in frag.records.iter().zip(&results).enumerate() {
        lines.extend(map::format_paf_segment_with_comment(
            mi,
            opt,
            &rec.name,
            &rec.seq,
            Some(&rec.comment),
            result,
            n_seg,
            seg_idx as i32,
        ));
    }
    Ok(lines)
}

fn format_fragment_sam(
    mi: &MmIdx,
    opt: &MapOpt,
    split_refs: Option<SplitRefs<'_>>,
    frag: &Fragment,
    rg_id: Option<&str>,
) -> io::Result<Vec<String>> {
    let results = map_fragment_results(mi, opt, split_refs, frag)?;
    let mut lines = Vec::new();
    if frag.records.len() == 2 {
        format_pe_sam_records(
            mi,
            opt,
            &frag.records[0],
            &results[0],
            &results[1],
            true,
            rg_id,
            &mut lines,
        );
        format_pe_sam_records(
            mi,
            opt,
            &frag.records[1],
            &results[1],
            &results[0],
            false,
            rg_id,
            &mut lines,
        );
    } else if frag.records.len() > 2 {
        for (seg_idx, (rec, result)) in frag.records.iter().zip(&results).enumerate() {
            format_multi_segment_sam_records(
                mi, opt, rec, result, &results, seg_idx, rg_id, &mut lines,
            );
        }
    } else {
        for (rec, result) in frag.records.iter().zip(&results) {
            format_single_sam_records(mi, opt, rec, result, rg_id, &mut lines);
        }
    }
    Ok(lines)
}

fn format_multi_segment_sam_records(
    mi: &MmIdx,
    opt: &MapOpt,
    rec: &BseqRecord,
    result: &map::MapResult,
    all_results: &[map::MapResult],
    seg_idx: usize,
    rg_id: Option<&str>,
    lines: &mut Vec<String>,
) {
    if append_junc_records(mi, opt, &rec.name, result, lines) {
        return;
    }
    if result.regs.is_empty() {
        if opt.flag.contains(MapFlags::SAM_HIT_ONLY) {
            return;
        }
        let mut line = sam::write_sam_record_with_comment(
            mi,
            strip_pe_suffix(&rec.name),
            &rec.seq,
            &rec.qual,
            None,
            0,
            &[],
            opt.flag,
            result.rep_len,
            Some(&rec.comment),
        );
        add_multi_segment_fields(mi, &mut line, None, all_results, seg_idx);
        add_rg_tag(&mut line, rg_id);
        add_fi_tag(&mut line, seg_idx);
        lines.push(line);
    } else {
        for r in result.regs.iter() {
            if opt.flag.contains(MapFlags::NO_PRINT_2ND) && r.id != r.parent {
                continue;
            }
            let mut line = sam::write_sam_record_with_comment(
                mi,
                strip_pe_suffix(&rec.name),
                &rec.seq,
                &rec.qual,
                Some(r),
                result.regs.len(),
                &result.regs,
                opt.flag,
                result.rep_len,
                Some(&rec.comment),
            );
            add_multi_segment_fields(mi, &mut line, Some(r), all_results, seg_idx);
            add_rg_tag(&mut line, rg_id);
            add_fi_tag(&mut line, seg_idx);
            lines.push(line);
        }
    }
}

fn format_single_sam_records(
    mi: &MmIdx,
    opt: &MapOpt,
    rec: &BseqRecord,
    result: &map::MapResult,
    rg_id: Option<&str>,
    lines: &mut Vec<String>,
) {
    if append_junc_records(mi, opt, &rec.name, result, lines) {
        return;
    }
    if result.regs.is_empty() {
        if !opt.flag.contains(MapFlags::SAM_HIT_ONLY) {
            let mut line = sam::write_sam_record_with_comment(
                mi,
                &rec.name,
                &rec.seq,
                &rec.qual,
                None,
                0,
                &[],
                opt.flag,
                result.rep_len,
                Some(&rec.comment),
            );
            add_rg_tag(&mut line, rg_id);
            lines.push(line);
        }
    } else {
        for r in result.regs.iter() {
            if opt.flag.contains(MapFlags::NO_PRINT_2ND) && r.id != r.parent {
                continue;
            }
            let mut line = sam::write_sam_record_with_comment(
                mi,
                &rec.name,
                &rec.seq,
                &rec.qual,
                Some(r),
                result.regs.len(),
                &result.regs,
                opt.flag,
                result.rep_len,
                Some(&rec.comment),
            );
            add_rg_tag(&mut line, rg_id);
            lines.push(line);
        }
    }
}

fn prepare_part_opts(parts: &[MmIdx], opt: &MapOpt) -> Vec<MapOpt> {
    parts
        .iter()
        .map(|part| {
            let mut part_opt = opt.clone();
            options::mapopt_update(&mut part_opt, part);
            part_opt
        })
        .collect()
}

fn rid_shifts(mi: &MmIdx, parts: &[MmIdx]) -> io::Result<Vec<u32>> {
    checked_rid_shifts(parts.iter().map(|p| p.seqs.len()), mi.seqs.len())
}

fn checked_rid_shifts(counts: impl Iterator<Item = usize>, n_refs: usize) -> io::Result<Vec<u32>> {
    let mut offset = 0usize;
    let shifts = counts
        .map(|count| {
            let start = offset;
            offset = offset
                .checked_add(count)
                .filter(|&end| end <= n_refs && end <= i32::MAX as usize)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid split reference count")
                })?;
            Ok(start as u32)
        })
        .collect::<io::Result<Vec<_>>>()?;
    if offset != n_refs {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "split parts do not cover the merged index",
        ));
    }
    Ok(shifts)
}

// Keep the same fields as the on-disk record without a serialization round trip.
fn split_record(mut result: map::MapResult, with_cigar: bool) -> io::Result<SplitQueryRecord> {
    let n_reg = i32::try_from(result.regs.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "too many split regions"))?;
    if !with_cigar {
        for r in &mut result.regs {
            r.extra = None;
        }
    }
    Ok(SplitQueryRecord {
        n_reg,
        rep_len: result.rep_len,
        frag_gap: result.frag_gap,
        regs: result.regs,
    })
}

fn merge_split_results(
    records: &[SplitQueryRecord],
    rid_shifts: &[u32],
    opt: &MapOpt,
    idx_k: i32,
    qlen: usize,
) -> io::Result<map::MapResult> {
    let qlen = i32::try_from(qlen)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "split query too long"))?;
    let merged = split::try_merge_split_query_records(records, rid_shifts, opt, idx_k, qlen)?;
    Ok(map::MapResult {
        regs: merged.regs,
        rep_len: merged.rep_len,
        frag_gap: merged.frag_gap,
    })
}

fn map_split_query(
    parts: &[MmIdx],
    part_opts: &[MapOpt],
    rid_shifts: &[u32],
    opt: &MapOpt,
    qname: &str,
    qseq: &[u8],
) -> io::Result<map::MapResult> {
    let records = parts
        .iter()
        .zip(part_opts)
        .map(|(part, part_opt)| {
            let result = map::map_query(part, part_opt, qname, qseq);
            split_record(result, opt.flag.contains(MapFlags::CIGAR))
        })
        .collect::<io::Result<Vec<_>>>()?;
    let idx_k = parts.first().map(|part| part.k).unwrap_or(0);
    merge_split_results(&records, rid_shifts, opt, idx_k, qseq.len())
}

fn map_split_fragment_queries(
    parts: &[MmIdx],
    part_opts: &[MapOpt],
    rid_shifts: &[u32],
    opt: &MapOpt,
    qname: &str,
    qseqs: &[&[u8]],
) -> io::Result<Vec<map::MapResult>> {
    let n_segs = qseqs.len();
    let mut per_seg_records: Vec<Vec<SplitQueryRecord>> = (0..n_segs)
        .map(|_| Vec::with_capacity(parts.len()))
        .collect();
    for (part, part_opt) in parts.iter().zip(part_opts) {
        let frag_results = if opt.flag.contains(MapFlags::INDEPEND_SEG) {
            qseqs
                .iter()
                .map(|qseq| map::map_query(part, part_opt, qname, qseq))
                .collect()
        } else {
            map::map_frag_queries(part, part_opt, qname, qseqs)
        };
        if frag_results.len() != n_segs {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "inconsistent split segment count",
            ));
        }
        for (records, result) in per_seg_records.iter_mut().zip(frag_results) {
            records.push(split_record(result, opt.flag.contains(MapFlags::CIGAR))?);
        }
    }
    let idx_k = parts.first().map(|part| part.k).unwrap_or(0);
    per_seg_records
        .into_iter()
        .zip(qseqs)
        .map(|(records, qseq)| merge_split_results(&records, rid_shifts, opt, idx_k, qseq.len()))
        .collect()
}

/// Map interleaved paired-end reads from a single file and write SAM.
///
/// Records are consumed in pairs (`R1, R2, R1, R2, ...`); `/1`/`/2` suffixes
/// are stripped from the SAM `QNAME`. Pairs are oriented per `opt.pe_ori`
/// before mapping and re-oriented on output.
///
/// # Parameters
/// * `mi` - minimap2 index
/// * `opt` - mapping options (`pe_ori`, `pe_bonus`)
/// * `path` - path to the interleaved query file
/// * `n_threads` - rayon thread-pool size
/// * `rg` - optional `@RG` header line
/// * `args` - command-line arguments for the `@PG` header
pub fn map_file_interleaved_pe_sam(
    mi: &MmIdx,
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    rg: Option<&str>,
    args: &[String],
) -> io::Result<()> {
    let mut fp = open_query(path, opt)?;
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());

    let hdr = sam::write_sam_hdr(mi, rg, args);
    writeln!(out, "{}", hdr)?;
    let rg_id = rg.and_then(sam::read_group_id);

    let pool = mapping_thread_pool(n_threads)?;

    loop {
        // Read pairs from interleaved file
        let mut pairs: Vec<(BseqRecord, BseqRecord)> = Vec::new();
        let mut total_len = 0i64;
        loop {
            let r1 = fp.read_record()?;
            let r2 = fp.read_record()?;
            match (r1, r2) {
                (Some(rec1), Some(rec2)) => {
                    total_len += rec1.l_seq as i64 + rec2.l_seq as i64;
                    pairs.push((rec1, rec2));
                    if total_len >= opt.mini_batch_size {
                        break;
                    }
                }
                _ => break,
            }
        }
        if pairs.is_empty() {
            break;
        }

        let results: Vec<_> = pool.install(|| {
            pairs
                .par_iter()
                .map(|(rec1, rec2)| {
                    let base_name = strip_pe_suffix(&rec1.name);
                    let (seq1, seq2, rev1, rev2) =
                        oriented_pair_sequences(opt, &rec1.seq, &rec2.seq);
                    let mut frag_results = map_pair_queries(
                        mi,
                        opt,
                        &rec1.name,
                        &rec2.name,
                        &[seq1.as_ref(), seq2.as_ref()],
                    );
                    let mut res1 = frag_results.remove(0);
                    let mut res2 = frag_results.remove(0);
                    restore_pair_orientation(&mut res1, rec1.l_seq as i32, rev1);
                    restore_pair_orientation(&mut res2, rec2.l_seq as i32, rev2);

                    let mut lines = Vec::new();
                    // Use base name without /1 /2 suffix
                    format_pe_sam_records(
                        mi,
                        opt,
                        &BseqRecord {
                            name: base_name.to_string(),
                            ..rec1.clone()
                        },
                        &res1,
                        &res2,
                        true,
                        rg_id.as_deref(),
                        &mut lines,
                    );
                    format_pe_sam_records(
                        mi,
                        opt,
                        &BseqRecord {
                            name: base_name.to_string(),
                            ..rec2.clone()
                        },
                        &res2,
                        &res1,
                        false,
                        rg_id.as_deref(),
                        &mut lines,
                    );
                    lines
                })
                .collect()
        });

        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()?;
    Ok(())
}

/// Interleaved paired-end SAM output against a split multi-part index.
///
/// # Parameters
/// * `mi` - merged-view index used for SAM headers
/// * `parts` - per-part indices
/// * `opt` - shared mapping options
/// * `path` - path to the interleaved query file
/// * `n_threads` - rayon thread-pool size
/// * `rg` - optional `@RG` header line
/// * `args` - command-line arguments for the `@PG` header
pub fn map_file_interleaved_pe_sam_split(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
    rg: Option<&str>,
    args: &[String],
) -> io::Result<()> {
    let mut fp = open_query(path, opt)?;
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());

    let hdr = sam::write_sam_hdr(mi, rg, args);
    writeln!(out, "{}", hdr)?;
    let rg_id = rg.and_then(sam::read_group_id);

    let part_opts = prepare_part_opts(parts, opt);
    let rid_shifts = rid_shifts(mi, parts)?;
    let pool = mapping_thread_pool(n_threads)?;

    loop {
        let mut pairs: Vec<(BseqRecord, BseqRecord)> = Vec::new();
        let mut total_len = 0i64;
        loop {
            let r1 = fp.read_record()?;
            let r2 = fp.read_record()?;
            match (r1, r2) {
                (Some(rec1), Some(rec2)) => {
                    total_len += rec1.l_seq as i64 + rec2.l_seq as i64;
                    pairs.push((rec1, rec2));
                    if total_len >= opt.mini_batch_size {
                        break;
                    }
                }
                _ => break,
            }
        }
        if pairs.is_empty() {
            break;
        }

        let results: Vec<_> = pool.install(|| {
            pairs
                .par_iter()
                .map(|(rec1, rec2)| {
                    let base_name = strip_pe_suffix(&rec1.name);
                    let (seq1, seq2, rev1, rev2) =
                        oriented_pair_sequences(opt, &rec1.seq, &rec2.seq);
                    let mut frag_results = map_split_fragment_queries(
                        parts,
                        &part_opts,
                        &rid_shifts,
                        opt,
                        &rec1.name,
                        &[seq1.as_ref(), seq2.as_ref()],
                    )?;
                    let mut res1 = frag_results.remove(0);
                    let mut res2 = frag_results.remove(0);
                    restore_pair_orientation(&mut res1, rec1.l_seq as i32, rev1);
                    restore_pair_orientation(&mut res2, rec2.l_seq as i32, rev2);
                    if !opt.flag.contains(MapFlags::INDEPEND_SEG) {
                        let split_merge_gap = res2.frag_gap;
                        pair_results_with_gap(
                            opt,
                            split_merge_gap,
                            rec1.l_seq as i32,
                            rec2.l_seq as i32,
                            &mut res1,
                            &mut res2,
                        );
                    }

                    let mut lines = Vec::new();
                    format_pe_sam_records(
                        mi,
                        opt,
                        &BseqRecord {
                            name: base_name.to_string(),
                            ..rec1.clone()
                        },
                        &res1,
                        &res2,
                        true,
                        rg_id.as_deref(),
                        &mut lines,
                    );
                    format_pe_sam_records(
                        mi,
                        opt,
                        &BseqRecord {
                            name: base_name.to_string(),
                            ..rec2.clone()
                        },
                        &res2,
                        &res1,
                        false,
                        rg_id.as_deref(),
                        &mut lines,
                    );
                    Ok(lines)
                })
                .collect::<io::Result<_>>()
        })?;

        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()
}

/// Strip a trailing `/[0-9]` mate suffix from read name for paired/fragment output.
fn strip_pe_suffix(name: &str) -> &str {
    &name[..seq::qname_len(name.as_bytes())]
}

/// Map paired-end FASTQ files (R1, R2) against the index and write SAM.
///
/// Reads pairs in lockstep from two files. Each pair is mapped as a fragment,
/// then `pe::pair` sets the proper-pair flag and adjusts MAPQ on both ends.
///
/// # Parameters
/// * `mi` - minimap2 index
/// * `opt` - mapping options (`pe_ori`, `pe_bonus`)
/// * `path1` - path to the R1 file
/// * `path2` - path to the R2 file
/// * `n_threads` - rayon thread-pool size
/// * `rg` - optional `@RG` header line
/// * `args` - command-line arguments for the `@PG` header
pub fn map_file_pe_sam(
    mi: &MmIdx,
    opt: &MapOpt,
    path1: &str,
    path2: &str,
    n_threads: usize,
    rg: Option<&str>,
    args: &[String],
) -> io::Result<()> {
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());

    let hdr = sam::write_sam_hdr(mi, rg, args);
    writeln!(out, "{}", hdr)?;
    map_file_pe_sam_records(mi, opt, path1, path2, n_threads, rg, &mut out)?;
    out.flush()?;
    Ok(())
}

pub fn map_file_pe_sam_no_hdr(
    mi: &MmIdx,
    opt: &MapOpt,
    path1: &str,
    path2: &str,
    n_threads: usize,
    rg: Option<&str>,
) -> io::Result<()> {
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());
    map_file_pe_sam_records(mi, opt, path1, path2, n_threads, rg, &mut out)?;
    out.flush()
}

fn map_file_pe_sam_records<W: Write>(
    mi: &MmIdx,
    opt: &MapOpt,
    path1: &str,
    path2: &str,
    n_threads: usize,
    rg: Option<&str>,
    out: &mut W,
) -> io::Result<()> {
    let mut fp1 = open_query(path1, opt)?;
    let mut fp2 = open_query(path2, opt)?;
    let rg_id = rg.and_then(sam::read_group_id);

    let pool = mapping_thread_pool(n_threads)?;

    loop {
        // Read pairs
        let pairs = read_two_file_pair_batch(&mut fp1, &mut fp2, opt.mini_batch_size, true)?;
        if pairs.is_empty() {
            break;
        }

        // Map pairs in parallel
        let results: Vec<_> = pool.install(|| {
            pairs
                .par_iter()
                .map(|(rec1, rec2)| {
                    let (seq1, seq2, rev1, rev2) =
                        oriented_pair_sequences(opt, &rec1.seq, &rec2.seq);
                    let mut frag_results = map_pair_queries(
                        mi,
                        opt,
                        &rec1.name,
                        &rec2.name,
                        &[seq1.as_ref(), seq2.as_ref()],
                    );
                    let mut res1 = frag_results.remove(0);
                    let mut res2 = frag_results.remove(0);
                    restore_pair_orientation(&mut res1, rec1.l_seq as i32, rev1);
                    restore_pair_orientation(&mut res2, rec2.l_seq as i32, rev2);

                    // Format SAM records
                    let mut lines = Vec::new();
                    // Read 1
                    format_pe_sam_records(
                        mi,
                        opt,
                        rec1,
                        &res1,
                        &res2,
                        true,
                        rg_id.as_deref(),
                        &mut lines,
                    );
                    // Read 2
                    format_pe_sam_records(
                        mi,
                        opt,
                        rec2,
                        &res2,
                        &res1,
                        false,
                        rg_id.as_deref(),
                        &mut lines,
                    );
                    lines
                })
                .collect()
        });

        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    Ok(())
}

/// Paired-end (R1, R2) SAM output against a split multi-part index.
///
/// # Parameters
/// * `mi` - merged-view index used for SAM headers
/// * `parts` - per-part indices
/// * `opt` - shared mapping options
/// * `path1` - path to the R1 file
/// * `path2` - path to the R2 file
/// * `n_threads` - rayon thread-pool size
/// * `rg` - optional `@RG` header line
/// * `args` - command-line arguments for the `@PG` header
pub fn map_file_pe_sam_split(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    path1: &str,
    path2: &str,
    n_threads: usize,
    rg: Option<&str>,
    args: &[String],
) -> io::Result<()> {
    let mut fp1 = open_query(path1, opt)?;
    let mut fp2 = open_query(path2, opt)?;
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());

    let hdr = sam::write_sam_hdr(mi, rg, args);
    writeln!(out, "{}", hdr)?;
    let rg_id = rg.and_then(sam::read_group_id);

    let part_opts = prepare_part_opts(parts, opt);
    let rid_shifts = rid_shifts(mi, parts)?;
    let pool = mapping_thread_pool(n_threads)?;

    loop {
        let pairs = read_two_file_pair_batch(&mut fp1, &mut fp2, opt.mini_batch_size, true)?;
        if pairs.is_empty() {
            break;
        }

        let results: Vec<_> = pool.install(|| {
            pairs
                .par_iter()
                .map(|(rec1, rec2)| {
                    let (seq1, seq2, rev1, rev2) =
                        oriented_pair_sequences(opt, &rec1.seq, &rec2.seq);
                    let mut frag_results = map_split_fragment_queries(
                        parts,
                        &part_opts,
                        &rid_shifts,
                        opt,
                        &rec1.name,
                        &[seq1.as_ref(), seq2.as_ref()],
                    )?;
                    let mut res1 = frag_results.remove(0);
                    let mut res2 = frag_results.remove(0);
                    restore_pair_orientation(&mut res1, rec1.l_seq as i32, rev1);
                    restore_pair_orientation(&mut res2, rec2.l_seq as i32, rev2);
                    if !opt.flag.contains(MapFlags::INDEPEND_SEG) {
                        let split_merge_gap = res2.frag_gap;
                        pair_results_with_gap(
                            opt,
                            split_merge_gap,
                            rec1.l_seq as i32,
                            rec2.l_seq as i32,
                            &mut res1,
                            &mut res2,
                        );
                    }

                    let mut lines = Vec::new();
                    format_pe_sam_records(
                        mi,
                        opt,
                        rec1,
                        &res1,
                        &res2,
                        true,
                        rg_id.as_deref(),
                        &mut lines,
                    );
                    format_pe_sam_records(
                        mi,
                        opt,
                        rec2,
                        &res2,
                        &res1,
                        false,
                        rg_id.as_deref(),
                        &mut lines,
                    );
                    Ok(lines)
                })
                .collect::<io::Result<_>>()
        })?;

        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()
}

fn pair_results_with_gap(
    opt: &MapOpt,
    max_gap_ref: i32,
    qlen1: i32,
    qlen2: i32,
    res1: &mut map::MapResult,
    res2: &mut map::MapResult,
) {
    if !res1.regs.is_empty()
        && !res2.regs.is_empty()
        && res1.regs[0].extra.is_some()
        && res2.regs[0].extra.is_some()
    {
        let qlens = [qlen1, qlen2];
        let mut n_regs = [res1.regs.len(), res2.regs.len()];
        let mut regs_pair = [
            std::mem::take(&mut res1.regs),
            std::mem::take(&mut res2.regs),
        ];
        pe::pair(
            max_gap_ref,
            opt.pe_bonus,
            opt.a * 2 + opt.b,
            opt.a,
            &qlens,
            &mut n_regs,
            &mut regs_pair,
        );
        res1.regs = regs_pair[0].clone();
        res2.regs = regs_pair[1].clone();
    }
}

/// Format SAM records for one read of a pair.
fn format_pe_sam_records(
    mi: &MmIdx,
    opt: &MapOpt,
    rec: &BseqRecord,
    result: &map::MapResult,
    mate_result: &map::MapResult,
    is_read1: bool,
    rg_id: Option<&str>,
    lines: &mut Vec<String>,
) {
    if append_junc_records(mi, opt, &rec.name, result, lines) {
        return;
    }
    let qname = strip_pe_suffix(&rec.name);
    if result.regs.is_empty() {
        if opt.flag.contains(MapFlags::SAM_HIT_ONLY) {
            return;
        }
        let mut line = sam::write_sam_record_with_comment(
            mi,
            qname,
            &rec.seq,
            &rec.qual,
            None,
            0,
            &[],
            opt.flag,
            result.rep_len,
            Some(&rec.comment),
        );
        // Add PE flags
        add_pe_flags(&mut line, is_read1, true, mate_result, None);
        set_unmapped_record_mate_position(mi, &mut line, mate_result);
        add_rg_tag(&mut line, rg_id);
        lines.push(line);
    } else {
        for r in result.regs.iter() {
            if opt.flag.contains(MapFlags::NO_PRINT_2ND) && r.id != r.parent {
                continue;
            }
            let mut line = sam::write_sam_record_with_comment(
                mi,
                qname,
                &rec.seq,
                &rec.qual,
                Some(r),
                result.regs.len(),
                &result.regs,
                opt.flag,
                result.rep_len,
                Some(&rec.comment),
            );
            add_pe_flags(&mut line, is_read1, false, mate_result, Some(r));
            set_mapped_record_mate_fields(mi, &mut line, r, mate_result, is_read1);
            add_rg_tag(&mut line, rg_id);
            lines.push(line);
        }
    }
}

fn append_junc_records(
    mi: &MmIdx,
    opt: &MapOpt,
    qname: &str,
    result: &map::MapResult,
    lines: &mut Vec<String>,
) -> bool {
    if !opt.flag.contains(MapFlags::OUT_JUNC) {
        return false;
    }
    for r in &result.regs {
        if r.id == r.parent && r.mapq >= 10 {
            lines.extend(map::format_junc(mi, qname, r));
        }
    }
    true
}

/// Modify SAM flag field to include PE flags.
fn add_pe_flags(
    line: &mut String,
    is_read1: bool,
    unmapped: bool,
    mate_result: &map::MapResult,
    current: Option<&crate::types::AlignReg>,
) {
    // Parse existing flag from SAM line and modify it
    let fields: Vec<&str> = line.split('\t').collect();
    if fields.len() < 2 {
        return;
    }
    let mut flag: u16 = fields[1].parse().unwrap_or(0);

    flag |= 0x1; // paired
    if is_read1 {
        flag |= 0x40;
    } else {
        flag |= 0x80;
    }

    // Mate unmapped
    if mate_result.regs.is_empty() {
        flag |= 0x8;
    } else if let Some(mate) = primary_reg(mate_result) {
        // Mate reverse strand
        if mate.rev {
            flag |= 0x20;
        }
        // Proper pair
        if !unmapped && current.is_some_and(|r| r.proper_frag) {
            flag |= 0x2;
        }
    }

    // Rebuild line with updated flag
    let mut new_line = String::with_capacity(line.len());
    new_line.push_str(fields[0]); // QNAME
    new_line.push('\t');
    new_line.push_str(&flag.to_string());
    for field in &fields[2..] {
        new_line.push('\t');
        new_line.push_str(field);
    }
    *line = new_line;
}

fn primary_reg(result: &map::MapResult) -> Option<&crate::types::AlignReg> {
    result
        .regs
        .iter()
        .find(|r| r.sam_pri)
        .or_else(|| result.regs.iter().find(|r| r.id == r.parent))
        .or_else(|| result.regs.first())
}

fn add_multi_segment_fields(
    mi: &MmIdx,
    line: &mut String,
    current: Option<&crate::types::AlignReg>,
    all_results: &[map::MapResult],
    seg_idx: usize,
) {
    let fields: Vec<&str> = line.split('\t').collect();
    if fields.len() < 9 || all_results.is_empty() {
        return;
    }

    let n_seg = all_results.len();
    let next_idx = (seg_idx + 1) % n_seg;
    let r_next = primary_reg(&all_results[next_idx]);
    let r_prev = (1..n_seg).find_map(|i| {
        let prev_idx = (seg_idx + n_seg - i) % n_seg;
        primary_reg(&all_results[prev_idx])
    });

    let mut flag: u16 = fields[1].parse().unwrap_or(0);
    flag |= 0x1;
    if current.is_some_and(|r| r.proper_frag) {
        flag |= 0x2;
    }
    if seg_idx == 0 {
        flag |= 0x40;
    } else if seg_idx == n_seg - 1 {
        flag |= 0x80;
    }
    if r_next.is_none() {
        flag |= 0x8;
    } else if r_next.is_some_and(|r| r.rev) {
        flag |= 0x20;
    }

    let mut this_rid = current.map(|r| r.rid);
    let mut this_pos = current.map(|r| r.rs);
    if current.is_none() {
        if let Some(prev) = r_prev {
            this_rid = Some(prev.rid);
            this_pos = Some(prev.rs);
        }
    }

    let (rnext, pnext, tlen) = if let Some(next) = r_next {
        let rnext = if this_rid == Some(next.rid) {
            "=".to_string()
        } else {
            mi.seqs
                .get(next.rid as usize)
                .map(|seq| seq.name.clone())
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| "*".to_string())
        };
        let tlen = if let Some(current) = current {
            if current.rid == next.rid {
                inferred_template_len(current, next, seg_idx == 0)
            } else {
                0
            }
        } else {
            0
        };
        (rnext, (next.rs + 1).to_string(), tlen.to_string())
    } else if let (Some(_rid), Some(pos)) = (this_rid, this_pos) {
        ("=".to_string(), (pos + 1).to_string(), "0".to_string())
    } else {
        ("*".to_string(), "0".to_string(), "0".to_string())
    };

    let mut new_line = String::with_capacity(line.len() + rnext.len() + pnext.len() + tlen.len());
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            new_line.push('\t');
        }
        match i {
            1 => new_line.push_str(&flag.to_string()),
            2 if current.is_none() => {
                if let Some(rid) = this_rid {
                    new_line.push_str(
                        mi.seqs
                            .get(rid as usize)
                            .map(|seq| seq.name.as_str())
                            .filter(|name| !name.is_empty())
                            .unwrap_or("*"),
                    );
                } else {
                    new_line.push_str(field);
                }
            }
            3 if current.is_none() => {
                if let Some(pos) = this_pos {
                    new_line.push_str(&(pos + 1).to_string());
                } else {
                    new_line.push_str(field);
                }
            }
            6 => new_line.push_str(&rnext),
            7 => new_line.push_str(&pnext),
            8 => new_line.push_str(&tlen),
            _ => new_line.push_str(field),
        }
    }
    *line = new_line;
}

fn add_fi_tag(line: &mut String, seg_idx: usize) {
    let tag = format!("\tFI:i:{}", seg_idx);
    let mut tabs_seen = 0usize;
    let mut insert_pos = None;
    for (pos, ch) in line.char_indices() {
        if ch == '\t' {
            tabs_seen += 1;
            if tabs_seen == 11 {
                insert_pos = Some(pos);
            } else if tabs_seen == 12 {
                if line
                    .get(insert_pos.unwrap_or(pos) + 1..pos)
                    .is_some_and(|field| field.starts_with("RG:Z:"))
                {
                    insert_pos = Some(pos);
                }
                break;
            }
        }
    }
    if let Some(pos) = insert_pos {
        line.insert_str(pos, &tag);
    } else {
        line.push_str(&tag);
    }
}

fn set_unmapped_record_mate_position(mi: &MmIdx, line: &mut String, mate_result: &map::MapResult) {
    let Some(mate) = primary_reg(mate_result) else {
        return;
    };
    let fields: Vec<&str> = line.split('\t').collect();
    if fields.len() < 4 {
        return;
    }
    let rname = mi
        .seqs
        .get(mate.rid as usize)
        .map(|seq| seq.name.as_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("*");
    let mut new_line = String::with_capacity(line.len() + rname.len() + 16);
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            new_line.push('\t');
        }
        match i {
            2 => new_line.push_str(rname),
            3 => new_line.push_str(&(mate.rs + 1).to_string()),
            6 => new_line.push('='),
            7 => new_line.push_str(&(mate.rs + 1).to_string()),
            _ => new_line.push_str(field),
        }
    }
    *line = new_line;
}

fn set_mapped_record_mate_fields(
    mi: &MmIdx,
    line: &mut String,
    current: &crate::types::AlignReg,
    mate_result: &map::MapResult,
    is_read1: bool,
) {
    let fields: Vec<&str> = line.split('\t').collect();
    if fields.len() < 9 {
        return;
    }

    let (rnext, pnext, tlen) = if let Some(mate) = primary_reg(mate_result) {
        let rnext = if current.rid == mate.rid {
            "=".to_string()
        } else {
            mi.seqs
                .get(mate.rid as usize)
                .map(|seq| seq.name.clone())
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| "*".to_string())
        };
        let pnext = (mate.rs + 1).to_string();
        let tlen = if current.rid == mate.rid {
            inferred_template_len(current, mate, is_read1)
        } else {
            0
        };
        (rnext, pnext, tlen)
    } else {
        ("=".to_string(), (current.rs + 1).to_string(), 0)
    };
    let tlen = tlen.to_string();

    let mut new_line = String::with_capacity(line.len() + rnext.len() + pnext.len() + tlen.len());
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            new_line.push('\t');
        }
        match i {
            6 => new_line.push_str(&rnext),
            7 => new_line.push_str(&pnext),
            8 => new_line.push_str(&tlen),
            _ => new_line.push_str(field),
        }
    }
    *line = new_line;
}

fn inferred_template_len(
    current: &crate::types::AlignReg,
    mate: &crate::types::AlignReg,
    _is_read1: bool,
) -> i32 {
    let this_pos5 = if current.rev {
        current.re - 1
    } else {
        current.rs
    };
    let next_pos5 = if mate.rev { mate.re - 1 } else { mate.rs };
    let mut tlen = next_pos5 - this_pos5;
    if tlen > 0 {
        tlen += 1;
    } else if tlen < 0 {
        tlen -= 1;
    }
    tlen
}

/// Map paired-end FASTQ files (R1, R2) and write PAF (with `/1`/`/2` suffix on names).
///
/// # Parameters
/// * `mi` - minimap2 index
/// * `opt` - mapping options (`pe_ori` controls per-segment orientation)
/// * `path1` - path to the R1 file
/// * `path2` - path to the R2 file
/// * `n_threads` - rayon thread-pool size
pub fn map_file_pe_paf(
    mi: &MmIdx,
    opt: &MapOpt,
    path1: &str,
    path2: &str,
    n_threads: usize,
) -> io::Result<()> {
    // The C-style read/map/write pipeline is useful for experimentation, but
    // local paired-Illumina benchmarks currently favor the lower-overhead
    // ordered loop below.
    if std::env::var_os("MM2RS_PIPELINED_PE_PAF").is_some() {
        return map_file_pe_paf_pipelined(mi, opt, path1, path2, n_threads);
    }

    let mut fp1 = open_query(path1, opt)?;
    let mut fp2 = open_query(path2, opt)?;
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());
    let phase_timing = std::env::var_os("MM2RS_PHASE_TIMING").is_some();
    let mut read_time = Duration::ZERO;
    let mut map_time = Duration::ZERO;
    let mut write_time = Duration::ZERO;
    let mut n_batches = 0usize;
    let mut n_pairs = 0usize;

    let pool = mapping_thread_pool(n_threads)?;

    loop {
        let start = Instant::now();
        let pairs = read_two_file_pair_batch(&mut fp1, &mut fp2, opt.mini_batch_size, false)?;
        if phase_timing {
            read_time += start.elapsed();
        }
        if pairs.is_empty() {
            break;
        }
        n_batches += 1;
        n_pairs += pairs.len();

        let start = Instant::now();
        let buffers: Vec<String> = pool.install(|| {
            pairs
                .par_chunks(PAF_CHUNK_FRAGMENTS)
                .map(|chunk| {
                    let mut buffer = String::with_capacity(chunk.len() * 1024);
                    for (rec1, rec2) in chunk {
                        append_pair_paf_into(&mut buffer, mi, opt, rec1, rec2);
                    }
                    buffer
                })
                .collect()
        });
        if phase_timing {
            map_time += start.elapsed();
        }

        let start = Instant::now();
        for buffer in &buffers {
            out.write_all(buffer.as_bytes())?;
        }
        if phase_timing {
            write_time += start.elapsed();
        }
    }
    let start = Instant::now();
    out.flush()?;
    if phase_timing {
        write_time += start.elapsed();
        let total = read_time + map_time + write_time;
        diagnostic!(
            "[M::mm2rs_phase] paired_paf batches={} pairs={} read={:.3}s map={:.3}s write={:.3}s total_measured={:.3}s",
            n_batches,
            n_pairs,
            read_time.as_secs_f64(),
            map_time.as_secs_f64(),
            write_time.as_secs_f64(),
            total.as_secs_f64()
        );
    }
    Ok(())
}

fn map_file_pe_paf_pipelined(
    mi: &MmIdx,
    opt: &MapOpt,
    path1: &str,
    path2: &str,
    n_threads: usize,
) -> io::Result<()> {
    type PairBatch = Vec<(BseqRecord, BseqRecord)>;
    type BatchMsg = io::Result<Option<PairBatch>>;
    type OutputMsg = io::Result<Option<Vec<String>>>;

    let (batch_tx, batch_rx) = mpsc::sync_channel::<BatchMsg>(2);
    let (out_tx, out_rx) = mpsc::sync_channel::<OutputMsg>(2);
    let pool = mapping_thread_pool(n_threads)?;

    std::thread::scope(move |scope| -> io::Result<()> {
        // Start the writer first. If the reader cannot start, disconnecting
        // the output channel lets the writer exit before it locks stdout.
        let writer = std::thread::Builder::new().spawn_scoped(scope, move || {
            let mut messages = out_rx.into_iter();
            let Some(first) = messages.next() else {
                return Ok(());
            };
            let stdout = io::stdout();
            let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());
            for msg in std::iter::once(first).chain(messages) {
                let Some(buffers) = msg? else {
                    break;
                };
                for buffer in buffers {
                    out.write_all(buffer.as_bytes())?;
                }
            }
            out.flush()
        })?;

        let reader =
            std::thread::Builder::new().spawn_scoped(scope, move || -> io::Result<()> {
                let mut fp1 = open_query(path1, opt)?;
                let mut fp2 = open_query(path2, opt)?;
                loop {
                    let pairs =
                        read_two_file_pair_batch(&mut fp1, &mut fp2, opt.mini_batch_size, false)?;
                    let done = pairs.is_empty();
                    if batch_tx.send(Ok(Some(pairs))).is_err() {
                        return Ok(());
                    }
                    if done {
                        return Ok(());
                    }
                }
            })?;

        let mut map_status = Ok(());
        for msg in batch_rx {
            let pairs = match msg {
                Ok(Some(pairs)) if pairs.is_empty() => break,
                Ok(Some(pairs)) => pairs,
                Ok(None) => break,
                Err(e) => {
                    map_status = Err(e);
                    break;
                }
            };
            let buffers: Vec<String> = pool.install(|| {
                pairs
                    .par_chunks(PAF_CHUNK_FRAGMENTS)
                    .map(|chunk| {
                        let mut buffer = String::with_capacity(chunk.len() * 1024);
                        for (rec1, rec2) in chunk {
                            append_pair_paf_into(&mut buffer, mi, opt, rec1, rec2);
                        }
                        buffer
                    })
                    .collect()
            });
            if out_tx.send(Ok(Some(buffers))).is_err() {
                break;
            }
        }
        let _ = out_tx.send(Ok(None));

        let reader_status = reader.join();
        let writer_status = writer.join();
        let reader_status =
            reader_status.map_err(|_| io::Error::other("paired PAF reader thread panicked"))?;
        let writer_status =
            writer_status.map_err(|_| io::Error::other("paired PAF writer thread panicked"))?;
        reader_status?;
        map_status?;
        writer_status
    })
}

fn append_pair_paf_into(
    out: &mut String,
    mi: &MmIdx,
    opt: &MapOpt,
    rec1: &BseqRecord,
    rec2: &BseqRecord,
) {
    let (seq1, seq2, rev1, rev2) = oriented_pair_sequences(opt, &rec1.seq, &rec2.seq);
    let frag_results = map_pair_queries(
        mi,
        opt,
        &rec1.name,
        &rec2.name,
        &[seq1.as_ref(), seq2.as_ref()],
    );
    let mut results = frag_results.into_iter();
    let mut res1 = results.next().unwrap_or_else(|| map::MapResult {
        regs: Vec::new(),
        rep_len: 0,
        frag_gap: opt.max_gap,
    });
    let mut res2 = results.next().unwrap_or_else(|| map::MapResult {
        regs: Vec::new(),
        rep_len: 0,
        frag_gap: opt.max_gap,
    });
    restore_pair_orientation(&mut res1, rec1.l_seq as i32, rev1);
    restore_pair_orientation(&mut res2, rec2.l_seq as i32, rev2);

    map::format_paf_segment_into_with_qname_suffix(
        out,
        mi,
        opt,
        &rec1.name,
        "/1",
        &rec1.seq,
        Some(&rec1.comment),
        &res1,
        0,
        0,
    );
    map::format_paf_segment_into_with_qname_suffix(
        out,
        mi,
        opt,
        &rec2.name,
        "/2",
        &rec2.seq,
        Some(&rec2.comment),
        &res2,
        0,
        0,
    );
}

/// Paired-end (R1, R2) PAF output against a split multi-part index.
///
/// # Parameters
/// * `mi` - merged-view index for output naming
/// * `parts` - per-part indices
/// * `opt` - shared mapping options
/// * `path1` - path to the R1 file
/// * `path2` - path to the R2 file
/// * `n_threads` - rayon thread-pool size
pub fn map_file_pe_paf_split(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    path1: &str,
    path2: &str,
    n_threads: usize,
) -> io::Result<()> {
    let mut fp1 = open_query(path1, opt)?;
    let mut fp2 = open_query(path2, opt)?;
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());

    let part_opts = prepare_part_opts(parts, opt);
    let rid_shifts = rid_shifts(mi, parts)?;
    let pool = mapping_thread_pool(n_threads)?;

    loop {
        let pairs = read_two_file_pair_batch(&mut fp1, &mut fp2, opt.mini_batch_size, false)?;
        if pairs.is_empty() {
            break;
        }

        let results: Vec<_> = pool.install(|| {
            pairs
                .par_iter()
                .map(|(rec1, rec2)| {
                    let (seq1, seq2, rev1, rev2) =
                        oriented_pair_sequences(opt, &rec1.seq, &rec2.seq);
                    let mut frag_results = map_split_fragment_queries(
                        parts,
                        &part_opts,
                        &rid_shifts,
                        opt,
                        &rec1.name,
                        &[seq1.as_ref(), seq2.as_ref()],
                    )?;
                    let mut res1 = frag_results.remove(0);
                    let mut res2 = frag_results.remove(0);
                    restore_pair_orientation(&mut res1, rec1.l_seq as i32, rev1);
                    restore_pair_orientation(&mut res2, rec2.l_seq as i32, rev2);
                    if !opt.flag.contains(MapFlags::INDEPEND_SEG) {
                        let split_merge_gap = res2.frag_gap;
                        pair_results_with_gap(
                            opt,
                            split_merge_gap,
                            rec1.l_seq as i32,
                            rec2.l_seq as i32,
                            &mut res1,
                            &mut res2,
                        );
                    }
                    let name1 = format!("{}/1", rec1.name);
                    let name2 = format!("{}/2", rec2.name);
                    let mut lines = map::format_paf_with_comment(
                        mi,
                        opt,
                        &name1,
                        &rec1.seq,
                        Some(&rec1.comment),
                        &res1,
                    );
                    lines.extend(map::format_paf_with_comment(
                        mi,
                        opt,
                        &name2,
                        &rec2.seq,
                        Some(&rec2.comment),
                        &res2,
                    ));
                    Ok(lines)
                })
                .collect::<io::Result<_>>()
        })?;

        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()
}

/// Interleaved paired-end PAF output against a split multi-part index.
///
/// Strips `/1`/`/2` from base names and re-adds them on emission.
///
/// # Parameters
/// * `mi` - merged-view index for output naming
/// * `parts` - per-part indices
/// * `opt` - shared mapping options
/// * `path` - path to the interleaved query file
/// * `n_threads` - rayon thread-pool size
pub fn map_file_interleaved_pe_paf_split(
    mi: &MmIdx,
    parts: &[MmIdx],
    opt: &MapOpt,
    path: &str,
    n_threads: usize,
) -> io::Result<()> {
    let mut fp = open_query(path, opt)?;
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());

    let part_opts = prepare_part_opts(parts, opt);
    let rid_shifts = rid_shifts(mi, parts)?;
    let pool = mapping_thread_pool(n_threads)?;

    loop {
        let mut pairs: Vec<(BseqRecord, BseqRecord)> = Vec::new();
        let mut total_len = 0i64;
        loop {
            let r1 = fp.read_record()?;
            let r2 = fp.read_record()?;
            match (r1, r2) {
                (Some(rec1), Some(rec2)) => {
                    total_len += rec1.l_seq as i64 + rec2.l_seq as i64;
                    pairs.push((rec1, rec2));
                    if total_len >= opt.mini_batch_size {
                        break;
                    }
                }
                _ => break,
            }
        }
        if pairs.is_empty() {
            break;
        }

        let results: Vec<_> = pool.install(|| {
            pairs
                .par_iter()
                .map(|(rec1, rec2)| {
                    let base_name = strip_pe_suffix(&rec1.name);
                    let (seq1, seq2, rev1, rev2) =
                        oriented_pair_sequences(opt, &rec1.seq, &rec2.seq);
                    let mut frag_results = map_split_fragment_queries(
                        parts,
                        &part_opts,
                        &rid_shifts,
                        opt,
                        &rec1.name,
                        &[seq1.as_ref(), seq2.as_ref()],
                    )?;
                    let mut res1 = frag_results.remove(0);
                    let mut res2 = frag_results.remove(0);
                    restore_pair_orientation(&mut res1, rec1.l_seq as i32, rev1);
                    restore_pair_orientation(&mut res2, rec2.l_seq as i32, rev2);
                    if !opt.flag.contains(MapFlags::INDEPEND_SEG) {
                        let split_merge_gap = res2.frag_gap;
                        pair_results_with_gap(
                            opt,
                            split_merge_gap,
                            rec1.l_seq as i32,
                            rec2.l_seq as i32,
                            &mut res1,
                            &mut res2,
                        );
                    }
                    let name1 = format!("{}/1", base_name);
                    let name2 = format!("{}/2", base_name);
                    let mut lines = map::format_paf_with_comment(
                        mi,
                        opt,
                        &name1,
                        &rec1.seq,
                        Some(&rec1.comment),
                        &res1,
                    );
                    lines.extend(map::format_paf_with_comment(
                        mi,
                        opt,
                        &name2,
                        &rec2.seq,
                        Some(&rec2.comment),
                        &res2,
                    ));
                    Ok(lines)
                })
                .collect::<io::Result<_>>()
        })?;

        for lines in &results {
            for line in lines {
                writeln!(out, "{}", line)?;
            }
        }
    }
    out.flush()
}

fn oriented_pair_sequences<'a>(
    opt: &MapOpt,
    seq1: &'a [u8],
    seq2: &'a [u8],
) -> (Cow<'a, [u8]>, Cow<'a, [u8]>, bool, bool) {
    let rev1 = (opt.pe_ori >> 1) & 1 != 0;
    let rev2 = opt.pe_ori & 1 != 0;
    let s1 = oriented_sequence(seq1, rev1);
    let s2 = oriented_sequence(seq2, rev2);
    (s1, s2, rev1, rev2)
}

fn oriented_sequence(seq: &[u8], revcomp: bool) -> Cow<'_, [u8]> {
    if !revcomp {
        return Cow::Borrowed(seq);
    }
    let mut oriented = seq.to_vec();
    seq::revcomp_ascii(&mut oriented);
    Cow::Owned(oriented)
}

fn restore_pair_orientation(result: &mut map::MapResult, qlen: i32, was_revcomped: bool) {
    if !was_revcomped {
        return;
    }
    for r in &mut result.regs {
        let old_qs = r.qs;
        r.qs = qlen - r.qe;
        r.qe = qlen - old_qs;
        r.rev = !r.rev;
        if let Some(ref mut p) = r.extra {
            if p.trans_strand == 1 {
                p.trans_strand = 2;
            } else if p.trans_strand == 2 {
                p.trans_strand = 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flags::CigarOp;
    use crate::types::{AlignExtra, AlignReg, Cigar};
    use std::io::Write as IoWrite;

    #[test]
    fn strict_fastq_propagates_from_paired_reader_thread() {
        let mi = MmIdx::new(5, 5, 4, crate::flags::IdxFlags::empty());
        let mut opt = MapOpt::default();
        opt.flag |= MapFlags::STRICT_FASTQ;
        let mut malformed = tempfile::NamedTempFile::new().unwrap();
        writeln!(malformed, "@bad\nXX\n+\n!").unwrap();
        let path = malformed.path().to_str().unwrap();
        let err = map_file_pe_paf_pipelined(&mi, &opt, path, path, 1).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn test_two_file_pair_batch_warns_and_skips_extra_record_shape() {
        let mut r1_file = tempfile::NamedTempFile::new().unwrap();
        writeln!(r1_file, ">r1a\nACGT\n>r1b\nTGCA").unwrap();
        r1_file.flush().unwrap();
        let mut r2_file = tempfile::NamedTempFile::new().unwrap();
        writeln!(r2_file, ">r2a\nACGT").unwrap();
        r2_file.flush().unwrap();

        let mut fp1 = BseqFile::open(r1_file.path().to_str().unwrap()).unwrap();
        let mut fp2 = BseqFile::open(r2_file.path().to_str().unwrap()).unwrap();
        let batch = read_two_file_pair_batch(&mut fp1, &mut fp2, 1_000, true).unwrap();

        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].0.name, "r1a");
        assert_eq!(batch[0].1.name, "r2a");
        assert!(read_two_file_pair_batch(&mut fp1, &mut fp2, 1_000, true)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_multi_file_fragment_batch_reads_one_record_per_file() {
        let mut q1 = tempfile::NamedTempFile::new().unwrap();
        writeln!(q1, ">frag1/1\nACGT\n>frag2/1\nAAAA").unwrap();
        q1.flush().unwrap();
        let mut q2 = tempfile::NamedTempFile::new().unwrap();
        writeln!(q2, ">frag1/2\nTGCA\n>frag2/2\nCCCC").unwrap();
        q2.flush().unwrap();
        let mut q3 = tempfile::NamedTempFile::new().unwrap();
        writeln!(q3, ">frag1/3\nGGGG\n>frag2/3\nTTTT").unwrap();
        q3.flush().unwrap();

        let mut fps = vec![
            BseqFile::open(q1.path().to_str().unwrap()).unwrap(),
            BseqFile::open(q2.path().to_str().unwrap()).unwrap(),
            BseqFile::open(q3.path().to_str().unwrap()).unwrap(),
        ];
        let batch = read_multi_file_fragment_batch(&mut fps, 1_000, false).unwrap();

        assert_eq!(batch.len(), 2);
        assert_eq!(
            batch[0]
                .records
                .iter()
                .map(|rec| rec.name.as_str())
                .collect::<Vec<_>>(),
            vec!["frag1/1", "frag1/2", "frag1/3"]
        );
        assert_eq!(
            batch[1]
                .records
                .iter()
                .map(|rec| rec.name.as_str())
                .collect::<Vec<_>>(),
            vec!["frag2/1", "frag2/2", "frag2/3"]
        );
    }

    #[test]
    fn test_multi_file_fragment_batch_discards_incomplete_final_row_like_upstream() {
        let mut q1 = tempfile::NamedTempFile::new().unwrap();
        writeln!(q1, ">frag1/1\nACGT\n>extra/1\nAAAA").unwrap();
        q1.flush().unwrap();
        let mut q2 = tempfile::NamedTempFile::new().unwrap();
        writeln!(q2, ">frag1/2\nTGCA").unwrap();
        q2.flush().unwrap();

        let mut fps = vec![
            BseqFile::open(q1.path().to_str().unwrap()).unwrap(),
            BseqFile::open(q2.path().to_str().unwrap()).unwrap(),
        ];
        let batch = read_multi_file_fragment_batch(&mut fps, 1_000, false).unwrap();

        assert_eq!(batch.len(), 1);
        assert_eq!(
            batch[0]
                .records
                .iter()
                .map(|rec| rec.name.as_str())
                .collect::<Vec<_>>(),
            vec!["frag1/1", "frag1/2"]
        );
    }

    #[test]
    fn test_multi_file_fragment_batch_splits_different_qnames_like_upstream() {
        let mut q1 = tempfile::NamedTempFile::new().unwrap();
        writeln!(q1, ">left\nACGT\n>same/1\nAAAA").unwrap();
        q1.flush().unwrap();
        let mut q2 = tempfile::NamedTempFile::new().unwrap();
        writeln!(q2, ">right\nTGCA\n>same/2\nCCCC").unwrap();
        q2.flush().unwrap();

        let mut fps = vec![
            BseqFile::open(q1.path().to_str().unwrap()).unwrap(),
            BseqFile::open(q2.path().to_str().unwrap()).unwrap(),
        ];
        let batch = read_multi_file_fragment_batch(&mut fps, 1_000, false).unwrap();

        assert_eq!(batch.len(), 3);
        assert_eq!(
            batch
                .iter()
                .map(|frag| {
                    frag.records
                        .iter()
                        .map(|rec| rec.name.as_str())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>(),
            vec![vec!["left"], vec!["right"], vec!["same/1", "same/2"]]
        );
    }

    #[test]
    fn test_map_file_paf_basic() {
        // Create a temp reference and query
        let mut ref_file = tempfile::NamedTempFile::new().unwrap();
        writeln!(ref_file, ">ref1").unwrap();
        writeln!(
            ref_file,
            "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
        )
        .unwrap();
        ref_file.flush().unwrap();

        let mi = MmIdx::build_from_file(
            ref_file.path().to_str().unwrap(),
            10,
            15,
            14,
            crate::flags::IdxFlags::empty(),
            50_000_000,
            u64::MAX,
        )
        .unwrap()
        .unwrap();

        let mut query_file = tempfile::NamedTempFile::new().unwrap();
        writeln!(query_file, ">read1").unwrap();
        writeln!(
            query_file,
            "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
        )
        .unwrap();
        query_file.flush().unwrap();

        let mut opt = MapOpt::default();
        crate::options::mapopt_update(&mut opt, &mi);
        // Test the core mapping
        let result = map::map_query(
            &mi,
            &opt,
            "read1",
            b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT",
        );
        assert!(!result.regs.is_empty());
    }

    #[test]
    fn split_reference_offsets_stay_in_the_merged_index() {
        let shifts = checked_rid_shifts([2, 0, 3].into_iter(), 5).unwrap();
        assert_eq!(shifts, [0, 2, 2]);
        assert!(checked_rid_shifts([2, 1].into_iter(), 4).is_err());
        assert!(checked_rid_shifts([].into_iter(), 1).is_err());
        assert!(checked_rid_shifts([2, 3].into_iter(), 4).is_err());
        assert!(checked_rid_shifts([1, usize::MAX].into_iter(), usize::MAX).is_err());
        assert!(checked_rid_shifts([i32::MAX as usize, 1].into_iter(), usize::MAX).is_err());
    }

    #[test]
    fn split_disk_rejects_reference_ids_outside_their_part() {
        let dir = tempfile::tempdir().unwrap();
        let prefix = dir.path().join("part");
        let prefix = prefix.to_str().unwrap();
        let query = dir.path().join("query");
        std::fs::write(&query, b">q\nN\n").unwrap();
        let opt = MapOpt::default();
        let mi = MmIdx::new(5, 4, 2, crate::flags::IdxFlags::empty());
        let mut file = split::create_split_tmp(prefix, 0, &mi).unwrap();
        // The header names no references, so even ID zero is out of range.
        let record = SplitQueryRecord {
            n_reg: 1,
            regs: vec![AlignReg::default()],
            ..Default::default()
        };
        split::write_split_query_record(&mut file, &record, opt.flag.contains(MapFlags::CIGAR))
            .unwrap();
        drop(file);
        let err =
            map_file_single_split_disk(&mi, prefix, 1, &opt, query.to_str().unwrap(), 1, None, &[])
                .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn disk_split_requires_reopenable_queries_and_reference_bases_for_tags() {
        let mi = MmIdx::new(1, 1, 0, crate::flags::IdxFlags::NO_SEQ);
        let mut opt = MapOpt::default();
        let mut out = Vec::new();
        let err = write_split_single_part_records("missing", 0, &mi, &opt, "-", 1).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        let err =
            map_file_single_split_disk_to(&mi, "missing", 1, &opt, "-", 1, None, &[], &mut out)
                .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        for flag in [MapFlags::OUT_CS, MapFlags::OUT_MD, MapFlags::OUT_DS] {
            opt.flag = flag | MapFlags::CIGAR;
            let err = map_file_single_split_disk_to(
                &mi,
                "missing",
                1,
                &opt,
                "query",
                1,
                None,
                &[],
                &mut out,
            )
            .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        }
        assert!(out.is_empty());
    }

    #[test]
    fn split_in_memory_records_keep_only_the_requested_extras() {
        for with_cigar in [false, true] {
            let reg = AlignReg {
                rid: 2,
                extra: Some(Box::new(AlignExtra {
                    cigar: Cigar(vec![16]),
                    ..Default::default()
                })),
                ..Default::default()
            };
            let result = map::MapResult {
                regs: vec![reg],
                rep_len: 7,
                frag_gap: 22,
            };
            let record = split_record(result, with_cigar).unwrap();
            assert_eq!((record.n_reg, record.rep_len, record.frag_gap), (1, 7, 22));
            assert_eq!(record.regs[0].rid, 2);
            let cigar = record.regs[0].extra.as_ref().map(|e| e.cigar.0.as_slice());
            assert_eq!(cigar, with_cigar.then_some(&[16][..]));
        }
    }

    #[test]
    fn test_split_fragment_queries_matches_unsplit_pair() {
        let mut ref_file = tempfile::NamedTempFile::new().unwrap();
        writeln!(ref_file, ">t2").unwrap();
        writeln!(
            ref_file,
            "GGACATCCCGATGGTGCAGGTGCTATTAAAGGTTCGTTTGTTCAACGATTAAAGTCCTACCTGTACGAAAGGAC"
        )
        .unwrap();
        ref_file.flush().unwrap();

        let mut io = crate::options::IdxOpt::default();
        let mut opt = crate::options::MapOpt::default();
        crate::options::set_opt(Some("sr"), &mut io, &mut opt).unwrap();
        opt.flag |= MapFlags::CIGAR | MapFlags::OUT_CG;
        let full = MmIdx::build_from_file(
            ref_file.path().to_str().unwrap(),
            io.w as i32,
            io.k as i32,
            io.bucket_bits,
            io.flag,
            io.mini_batch_size,
            u64::MAX,
        )
        .unwrap()
        .unwrap();
        crate::options::mapopt_update(&mut opt, &full);
        let parts = MmIdx::build_parts_from_file(
            ref_file.path().to_str().unwrap(),
            io.w as i32,
            io.k as i32,
            io.bucket_bits,
            io.flag,
            40,
        )
        .unwrap();
        let part_opts = prepare_part_opts(&parts, &opt);
        let shifts = rid_shifts(&full, &parts).unwrap();
        let r1 = b"GGACATCCCGATGGTGCAGGTGCTATTAAAGGTTCGTTTG";
        let r2 = b"TCAACGATTAAAGTCCTACCTGTACGAAAGGAC";

        let split =
            map_split_fragment_queries(&parts, &part_opts, &shifts, &opt, "pair", &[r1, r2])
                .unwrap();
        let full_res = map::map_frag_queries(&full, &opt, "pair", &[r1, r2]);

        assert_eq!(split.len(), 2);
        assert_eq!(split[0].regs.is_empty(), full_res[0].regs.is_empty());
        assert_eq!(split[1].regs.is_empty(), full_res[1].regs.is_empty());
        if !split[0].regs.is_empty() && !full_res[0].regs.is_empty() {
            assert_eq!(split[0].regs[0].rid, full_res[0].regs[0].rid);
        }
        if !split[1].regs.is_empty() && !full_res[1].regs.is_empty() {
            assert_eq!(split[1].regs[0].rid, full_res[1].regs[0].rid);
        }
    }

    #[test]
    fn test_independent_segment_fragment_mapping_matches_single_queries() {
        let mi = MmIdx::build_from_str(
            5,
            10,
            false,
            10,
            &[b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT" as &[u8]],
            Some(&["ref"]),
        )
        .unwrap();
        let mut opt = MapOpt::default();
        opt.flag |= MapFlags::INDEPEND_SEG;
        crate::options::mapopt_update(&mut opt, &mi);
        let rec1 = BseqRecord {
            name: "pair/1".to_string(),
            seq: b"ACGTACGTACGTACGTACGTACGT".to_vec(),
            qual: Vec::new(),
            comment: String::new(),
            l_seq: 24,
        };
        let rec2 = BseqRecord {
            name: "pair/2".to_string(),
            seq: b"ACGTACGTACGTACGTACGTACGT".to_vec(),
            qual: Vec::new(),
            comment: String::new(),
            l_seq: 24,
        };
        let frag = Fragment {
            records: vec![rec1.clone(), rec2.clone()],
        };

        let results = map_fragment_results(&mi, &opt, None, &frag).unwrap();
        let single1 = map::map_query(&mi, &opt, &rec1.name, &rec1.seq);
        let single2 = map::map_query(&mi, &opt, &rec2.name, &rec2.seq);

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].regs.len(), single1.regs.len());
        assert_eq!(results[1].regs.len(), single2.regs.len());
        assert!(results[0].regs.iter().all(|r| !r.seg_split));
        assert!(results[1].regs.iter().all(|r| !r.seg_split));
    }

    #[test]
    fn test_fragment_batch_completes_short_same_name_across_boundary() {
        let mut query_file = tempfile::NamedTempFile::new().unwrap();
        query_file
            .write_all(b">frag/1\nACGT\n>frag/2\nTGCA\n>next\nAAAA\n")
            .unwrap();
        query_file.flush().unwrap();

        let mut fp = BseqFile::open(query_file.path().to_str().unwrap()).unwrap();
        let mut pending = None;

        let batch = read_fragment_batch(&mut fp, &mut pending, 4, false).unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].records.len(), 2);
        assert_eq!(batch[0].records[0].name, "frag/1");
        assert_eq!(batch[0].records[1].name, "frag/2");

        let batch = read_fragment_batch(&mut fp, &mut pending, 4, false).unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].records.len(), 1);
        assert_eq!(batch[0].records[0].name, "next");
    }

    #[test]
    fn test_fragment_batch_does_not_complete_very_long_same_name_across_boundary() {
        let seq = vec![b'A'; CHECK_PAIR_THRES];
        let mut query_file = tempfile::NamedTempFile::new().unwrap();
        query_file.write_all(b">frag/1\n").unwrap();
        query_file.write_all(&seq).unwrap();
        query_file.write_all(b"\n>frag/2\n").unwrap();
        query_file.write_all(&seq).unwrap();
        query_file.write_all(b"\n").unwrap();
        query_file.flush().unwrap();

        let mut fp = BseqFile::open(query_file.path().to_str().unwrap()).unwrap();
        let mut pending = None;

        let batch =
            read_fragment_batch(&mut fp, &mut pending, CHECK_PAIR_THRES as i64, false).unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].records.len(), 1);
        assert_eq!(batch[0].records[0].name, "frag/1");

        let batch =
            read_fragment_batch(&mut fp, &mut pending, CHECK_PAIR_THRES as i64, false).unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].records.len(), 1);
        assert_eq!(batch[0].records[0].name, "frag/2");
    }

    #[test]
    fn test_fragment_batch_keeps_extending_after_short_boundary_crossing() {
        let long_seq = vec![b'A'; CHECK_PAIR_THRES];
        let mut query_file = tempfile::NamedTempFile::new().unwrap();
        query_file.write_all(b">frag/1\nACGT\n>frag/2\n").unwrap();
        query_file.write_all(&long_seq).unwrap();
        query_file
            .write_all(b"\n>frag/3\nTGCA\n>next\nAAAA\n")
            .unwrap();
        query_file.flush().unwrap();

        let mut fp = BseqFile::open(query_file.path().to_str().unwrap()).unwrap();
        let mut pending = None;

        let batch = read_fragment_batch(&mut fp, &mut pending, 4, false).unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].records.len(), 3);
        assert_eq!(batch[0].records[0].name, "frag/1");
        assert_eq!(batch[0].records[1].name, "frag/2");
        assert_eq!(batch[0].records[2].name, "frag/3");

        let batch = read_fragment_batch(&mut fp, &mut pending, 4, false).unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].records.len(), 1);
        assert_eq!(batch[0].records[0].name, "next");
    }

    #[test]
    fn test_strip_pe_suffix_matches_mm_qname_len() {
        assert_eq!(strip_pe_suffix("read/1"), "read");
        assert_eq!(strip_pe_suffix("read/2"), "read");
        assert_eq!(strip_pe_suffix("read/7"), "read");
        assert_eq!(strip_pe_suffix("read/12"), "read/12");
        assert_eq!(strip_pe_suffix("read"), "read");
    }

    #[test]
    fn test_pe_sam_records_strip_mate_suffix_from_qname() {
        let mi = MmIdx::build_from_str(5, 10, false, 10, &[b"ACGTACGT" as &[u8]], Some(&["chr1"]))
            .unwrap();
        let opt = MapOpt::default();
        let rec = BseqRecord {
            name: "pair/1".to_string(),
            seq: b"ACGT".to_vec(),
            qual: b"IIII".to_vec(),
            comment: String::new(),
            l_seq: 4,
        };
        let result = map::MapResult {
            regs: Vec::new(),
            rep_len: -1,
            frag_gap: 0,
        };
        let mate_result = map::MapResult {
            regs: Vec::new(),
            rep_len: -1,
            frag_gap: 0,
        };
        let mut lines = Vec::new();

        format_pe_sam_records(
            &mi,
            &opt,
            &rec,
            &result,
            &mate_result,
            true,
            None,
            &mut lines,
        );

        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].split('\t').next().unwrap(), "pair");
    }

    #[test]
    fn test_fi_tag_is_inserted_before_alignment_tags() {
        let mut line = "read\t0\tchr1\t1\t60\t4M\t*\t0\t0\tACGT\tIIII\ttp:A:P\tcm:i:1".to_string();
        add_rg_tag(&mut line, Some("grp1"));
        add_fi_tag(&mut line, 2);

        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields[11], "RG:Z:grp1");
        assert_eq!(fields[12], "FI:i:2");
        assert_eq!(fields[13], "tp:A:P");
    }

    fn junc_test_index() -> MmIdx {
        MmIdx::build_from_str(
            5,
            3,
            false,
            14,
            &[b"ACGTGTCCAGACGT" as &[u8]],
            Some(&["ref1"]),
        )
        .unwrap()
    }

    fn junc_test_record(name: &str) -> BseqRecord {
        BseqRecord {
            name: name.to_string(),
            seq: b"ACGTACGT".to_vec(),
            qual: b"IIIIIIII".to_vec(),
            comment: String::new(),
            l_seq: 8,
        }
    }

    fn junc_test_result() -> map::MapResult {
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
        map::MapResult {
            regs: vec![r],
            rep_len: -1,
            frag_gap: 0,
        }
    }

    #[test]
    fn test_single_sam_out_junc_takes_precedence_for_split_merge_path() {
        let mi = junc_test_index();
        let mut opt = MapOpt::default();
        opt.flag |= MapFlags::OUT_SAM | MapFlags::OUT_JUNC | MapFlags::CIGAR;
        let rec = junc_test_record("read1");
        let result = junc_test_result();
        let mut lines = Vec::new();

        format_single_sam_records(&mi, &opt, &rec, &result, None, &mut lines);

        assert_eq!(lines, vec!["ref1\t4\t10\tread1\t6\t+".to_string()]);
    }

    #[test]
    fn test_paired_sam_out_junc_uses_original_segment_name() {
        let mi = junc_test_index();
        let mut opt = MapOpt::default();
        opt.flag |= MapFlags::OUT_SAM | MapFlags::OUT_JUNC | MapFlags::CIGAR;
        let rec = junc_test_record("pair/1");
        let result = junc_test_result();
        let mate_result = map::MapResult {
            regs: Vec::new(),
            rep_len: -1,
            frag_gap: 0,
        };
        let mut lines = Vec::new();

        format_pe_sam_records(
            &mi,
            &opt,
            &rec,
            &result,
            &mate_result,
            true,
            None,
            &mut lines,
        );

        assert_eq!(lines, vec!["ref1\t4\t10\tpair/1\t6\t+".to_string()]);
    }
}
