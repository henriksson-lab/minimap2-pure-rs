pub mod bucket;
pub mod io;
pub mod reader;
pub mod split;

use crate::bseq::{BseqFile, BseqRecord};
use crate::flags::IdxFlags;
use crate::seq::{packed, SEQ_NT4_TABLE};
use crate::sketch::{mm_sketch, valid_sketch_parameters};
use crate::sort::ksmall_u32;
use crate::types::{IdxSeq, Mm128};
use bucket::IdxBucket;
use flate2::read::GzDecoder;
use hashbrown::HashMap;
use rayon::prelude::*;
use std::io::{BufRead, BufReader, Cursor, Read};
use std::sync::{mpsc, LazyLock};
use std::thread;

type BucketPool = LazyLock<Result<rayon::ThreadPool, rayon::ThreadPoolBuildError>>;

/// The minimap2 index. Mirrors mm_idx_t.
pub struct MmIdx {
    pub w: i32,
    pub k: i32,
    pub bucket_bits: i32,
    pub flag: IdxFlags,
    pub seqs: Vec<IdxSeq>,
    pub packed_seq: Vec<u32>,
    pub buckets: Vec<IdxBucket>,
    pub n_alt: i32,
    pub index_part: i32,
    name_map: Option<HashMap<String, u32>>,
    pub junc_db: Option<crate::junc::JuncDb>,
    pub jump_db: Option<crate::junc::JumpDb>,
}

impl MmIdx {
    /// Initialize an empty index. Matches mm_idx_init().
    ///
    /// # Parameters
    /// * `w` - minimizer window size (clamped to >= 1)
    /// * `k` - minimizer k-mer size in bases
    /// * `bucket_bits` - bits used to select bucket from minimizer hash (capped at 2*k)
    /// * `flag` - index flags (HPC, NO_SEQ, NO_NAME, ...)
    ///
    /// # Panics
    /// Panics on invalid dimensions or if the bucket reservation fails.
    /// Use [`Self::try_new`] with caller-supplied parameters.
    pub fn new(w: i32, k: i32, bucket_bits: i32, flag: IdxFlags) -> Self {
        let bits = bucket_bits.min(k.saturating_mul(2));
        Self::try_new(w.max(1), k, bits, flag)
            .expect("failed to create index (use MmIdx::try_new to handle errors)")
    }

    /// Create an empty index. Accepts `w` in 1..=255, `k` in 1..=28 and
    /// 0..=30 bucket bits, capped at `2*k`. Reservation errors are returned.
    /// Unlike [`Self::new`], rejects a nonpositive window instead of clamping it.
    pub fn try_new(w: i32, k: i32, bucket_bits: i32, flag: IdxFlags) -> std::io::Result<Self> {
        // Reject unrepresentable signed bucket counts before any allocation.
        if !(0..=30).contains(&bucket_bits) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "index bucket bits must be in 0..=30",
            ));
        }
        Self::try_for_build(w, k, bucket_bits, flag)
    }

    fn empty(w: i32, k: i32, bucket_bits: i32, flag: IdxFlags) -> Self {
        Self {
            w,
            k,
            bucket_bits,
            flag,
            seqs: Vec::new(),
            packed_seq: Vec::new(),
            buckets: Vec::new(),
            n_alt: 0,
            index_part: 0,
            name_map: None,
            junc_db: None,
            jump_db: None,
        }
    }

    fn try_for_build(w: i32, k: i32, bucket_bits: i32, flag: IdxFlags) -> std::io::Result<Self> {
        if !valid_sketch_parameters(w, k) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "minimizer window must be in 1..=255 and k-mer size in 1..=28",
            ));
        }
        let b = bucket_bits.min(2 * k);
        let count = u32::try_from(b)
            .ok()
            .and_then(|b| 1usize.checked_shl(b))
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "invalid index bucket bits",
                )
            })?;
        let mut index = Self::empty(w, k, b, flag);
        index
            .buckets
            .try_reserve_exact(count)
            .map_err(std::io::Error::other)?;
        index.buckets.resize_with(count, IdxBucket::new);
        Ok(index)
    }

    /// Look up positions for a minimizer. Matches mm_idx_get().
    ///
    /// `minier` is the full minimizer hash (before bucket selection).
    /// Returns (count, positions_slice).
    ///
    /// # Parameters
    /// * `minier` - full minimizer hash (hash<<8 | span >> 8), selects bucket via low bits
    pub fn get(&self, minier: u64) -> (i32, &[u64]) {
        let mask = (1u64 << self.bucket_bits) - 1;
        let bucket_idx = (minier & mask) as usize;
        let key = (minier >> self.bucket_bits) << 1;
        self.buckets[bucket_idx].get(key)
    }

    /// Get a subsequence from the packed reference. Matches mm_idx_getseq().
    /// Returns 2-bit encoded bases (0-3) in `buf`, or -1 on error.
    ///
    /// # Parameters
    /// * `rid` - 0-based reference sequence id
    /// * `st` - start offset on forward strand (0-based, inclusive)
    /// * `en` - end offset on forward strand (exclusive; clamped to seq length)
    /// * `buf` - output buffer for 2-bit bases; must hold at least `en-st` elements
    pub fn getseq(&self, rid: u32, st: u32, en: u32, buf: &mut [u8]) -> i32 {
        if rid as usize >= self.seqs.len() || st >= self.seqs[rid as usize].len {
            return -1;
        }
        let en = en.min(self.seqs[rid as usize].len);
        let Some(n) = en.checked_sub(st).map(|n| n as usize) else {
            return -1;
        };
        let offset = self.seqs[rid as usize].offset;
        self.copy_packed_bases(offset, st, n, buf, false)
    }

    /// Get a reverse-complement subsequence. Matches mm_idx_getseq_rev().
    ///
    /// # Parameters
    /// * `rid` - 0-based reference sequence id
    /// * `st` - start offset on forward strand (0-based, inclusive)
    /// * `en` - end offset on forward strand (exclusive)
    /// * `buf` - output buffer for 2-bit revcomp bases (length >= en-st)
    pub fn getseq_rev(&self, rid: u32, st: u32, en: u32, buf: &mut [u8]) -> i32 {
        if rid as usize >= self.seqs.len() || st >= self.seqs[rid as usize].len {
            return -1;
        }
        let s = &self.seqs[rid as usize];
        let en = en.min(s.len);
        let Some(n) = en.checked_sub(st).map(|n| n as usize) else {
            return -1;
        };
        self.copy_packed_bases(s.offset, s.len - en, n, buf, true)
    }

    fn copy_packed_bases(
        &self,
        offset: u64,
        start: u32,
        n: usize,
        buf: &mut [u8],
        rev: bool,
    ) -> i32 {
        if n == 0 {
            return 0;
        }
        let Ok(len) = i32::try_from(n) else {
            return -1;
        };
        let Some(start) = offset
            .checked_add(u64::from(start))
            .and_then(|p| usize::try_from(p).ok())
        else {
            return -1;
        };
        let Some(last) = start.checked_add(n - 1) else {
            return -1;
        };
        if n > buf.len() || last / 8 >= self.packed_seq.len() {
            return -1;
        }
        if rev {
            for (dst, i) in buf[..n].iter_mut().zip((start..=last).rev()) {
                let c = packed::seq4_get(&self.packed_seq, i);
                *dst = if c < 4 { 3 - c } else { c };
            }
        } else {
            for (dst, i) in buf[..n].iter_mut().zip(start..=last) {
                *dst = packed::seq4_get(&self.packed_seq, i);
            }
        }
        len
    }

    /// Get a subsequence, forward or reverse complement. Matches mm_idx_getseq2().
    ///
    /// # Parameters
    /// * `is_rev` - if true return reverse-complemented bases, else forward strand
    /// * `rid` - 0-based reference sequence id
    /// * `st` - forward-strand start offset (0-based, inclusive)
    /// * `en` - forward-strand end offset (exclusive)
    /// * `buf` - output buffer for 2-bit bases (length >= en-st)
    pub fn getseq2(&self, is_rev: bool, rid: u32, st: u32, en: u32, buf: &mut [u8]) -> i32 {
        if is_rev {
            self.getseq_rev(rid, st, en, buf)
        } else {
            self.getseq(rid, st, en, buf)
        }
    }

    /// Build the name → id mapping. Matches mm_idx_index_name().
    pub fn index_names(&mut self) -> bool {
        if self.name_map.is_some() {
            return false;
        }
        let mut h = HashMap::with_capacity(self.seqs.len());
        let mut has_dup = false;
        for (i, seq) in self.seqs.iter().enumerate() {
            if h.contains_key(&seq.name) {
                has_dup = true;
            } else {
                h.insert(seq.name.clone(), i as u32);
            }
        }
        self.name_map = Some(h);
        has_dup
    }

    /// Look up a sequence by name. Matches mm_idx_name2id().
    ///
    /// # Parameters
    /// * `name` - reference sequence name; returns its 0-based rid if known
    pub fn name2id(&self, name: &str) -> Option<u32> {
        self.name_map.as_ref()?.get(name).copied()
    }

    /// Calculate max occurrence threshold from fractional cutoff.
    /// Matches mm_idx_cal_max_occ().
    ///
    /// # Parameters
    /// * `f` - fraction in (0,1] of high-occurrence minimizers to filter out; <=0 disables
    pub fn cal_max_occ(&self, f: f32) -> i32 {
        if f <= 0.0 {
            return i32::MAX;
        }
        // Collect all occurrence counts
        let mut counts: Vec<u32> = Vec::new();
        for b in &self.buckets {
            for c in b.iter_counts() {
                counts.push(c);
            }
        }
        if counts.is_empty() {
            return i32::MAX;
        }
        let n = counts.len();
        let k = ((1.0 - f as f64) * n as f64) as usize;
        let k = k.min(n - 1);
        (ksmall_u32(&mut counts, k) + 1) as i32
    }

    /// Print index statistics. Matches mm_idx_stat().
    pub fn stat(&self) {
        let mut n_keys: i64 = 0;
        let mut n_singletons: i64 = 0;
        let mut sum_occ: u64 = 0;
        let mut total_len: u64 = 0;

        for seq in &self.seqs {
            total_len += seq.len as u64;
        }
        for b in &self.buckets {
            if let Some(h) = &b.h {
                n_keys += h.len() as i64;
                for (&key, &val) in h.iter() {
                    if key & 1 != 0 {
                        sum_occ += 1;
                        n_singletons += 1;
                    } else {
                        let count = val as u32;
                        sum_occ += count as u64;
                    }
                }
            }
        }
        let is_hpc = if self.flag.contains(IdxFlags::HPC) {
            1
        } else {
            0
        };
        diagnostic!(
            "[M::idx_stat] kmer size: {}; skip: {}; is_hpc: {}; #seq: {}",
            self.k,
            self.w,
            is_hpc,
            self.seqs.len()
        );
        if n_keys > 0 {
            diagnostic!(
                "[M::idx_stat] distinct minimizers: {} ({:.2}% are singletons); average occurrences: {:.3}; average spacing: {:.3}; total length: {}",
                n_keys,
                100.0 * n_singletons as f64 / n_keys as f64,
                sum_occ as f64 / n_keys as f64,
                total_len as f64 / sum_occ as f64,
                total_len
            );
        }
    }

    /// Dispatch a minimizer to the appropriate bucket during building.
    fn add_minimizers(&mut self, minimizers: &[Mm128]) {
        let mask = (1i64 << self.bucket_bits) - 1;
        for m in minimizers {
            let bucket_idx = ((m.x >> 8) & mask as u64) as usize;
            self.buckets[bucket_idx].add(*m);
        }
    }

    /// Post-process all buckets (sort + build hash tables).
    fn post_process(&mut self) {
        // Share one startup attempt across index parts, even under a thread limit.
        static POOL: BucketPool = LazyLock::new(|| rayon::ThreadPoolBuilder::new().build());
        self.post_process_with(&POOL);
    }

    fn post_process_with(&mut self, pool: &BucketPool) {
        let bb = self.bucket_bits;
        let mut parallel = || self.buckets.par_iter_mut().for_each(|b| b.post_process(bb));
        // A bare parallel iterator outside a worker can panic starting Rayon's global pool.
        if rayon::current_thread_index().is_some() {
            parallel();
        } else if let Ok(pool) = pool.as_ref() {
            pool.install(parallel);
        } else {
            for bucket in &mut self.buckets {
                bucket.post_process(bb);
            }
        }
    }

    /// Build an index from a FASTA/FASTQ file. Matches mm_idx_gen().
    ///
    /// # Parameters
    /// * `path` - input FASTA/FASTQ path ("-" for stdin; gzip auto-detected)
    /// * `w` - minimizer window size
    /// * `k` - minimizer k-mer size (<=28)
    /// * `bucket_bits` - first-level hash table bits
    /// * `flag` - index flags (HPC, NO_SEQ, NO_NAME)
    /// * `mini_batch_size` - bases per reader batch (pipeline granularity)
    /// * `batch_size` - max total bases to index in this call (single-part cutoff)
    pub fn build_from_file(
        path: &str,
        w: i32,
        k: i32,
        bucket_bits: i16,
        flag: IdxFlags,
        mini_batch_size: i64,
        batch_size: u64,
    ) -> std::io::Result<Option<Self>> {
        let mut fp = BseqFile::open(path)?;
        Self::build_next_from_bseq(
            &mut fp,
            w,
            k,
            bucket_bits,
            flag,
            mini_batch_size,
            batch_size,
        )
    }

    pub(crate) fn build_next_from_bseq(
        fp: &mut BseqFile,
        w: i32,
        k: i32,
        bucket_bits: i16,
        flag: IdxFlags,
        mini_batch_size: i64,
        batch_size: u64,
    ) -> std::io::Result<Option<Self>> {
        if fp.is_eof() {
            return Ok(None);
        }
        let mut mi = Self::try_for_build(w, k, i32::from(bucket_bits), flag)?;
        let is_hpc = flag.contains(IdxFlags::HPC);
        let store_seq = !flag.contains(IdxFlags::NO_SEQ);
        let store_name = !flag.contains(IdxFlags::NO_NAME);
        let mut sum_len: u64 = 0;

        let effective_batch = if (mini_batch_size as u64) < batch_size {
            mini_batch_size
        } else {
            batch_size as i64
        };

        // 3-stage pipeline matching C kt_pipeline in index.c:
        //   stage 0 (main): read batch, pack bases into packed_seq, push IdxSeq
        //   stage 1 (sketch thread): mm_sketch every record in the batch
        //   stage 2 (dispatch thread): bucket-dispatch minimizers
        let bucket_mask = ((1i64 << mi.bucket_bits) - 1) as u64;
        let w_u = w as usize;
        let k_u = k as usize;

        struct SketchBatch {
            records: Vec<BseqRecord>,
            base_rid: u32,
        }

        // Depth-1 channels cap in-flight work at one batch per stage
        // (so memory stays bounded at ~3 * mini_batch_size).
        let (tx_sketch, rx_sketch) = mpsc::sync_channel::<SketchBatch>(1);
        let (tx_dispatch, rx_dispatch) = mpsc::sync_channel::<Vec<Mm128>>(1);

        let buckets = &mut mi.buckets;
        let read_result: std::io::Result<()> = thread::scope(|s| {
            let sketch_worker = thread::Builder::new().spawn_scoped(s, move || {
                while let Ok(batch) = rx_sketch.recv() {
                    let mut minis: Vec<Mm128> = Vec::new();
                    for (i, rec) in batch.records.iter().enumerate() {
                        if rec.l_seq > 0 {
                            let rid = batch.base_rid + i as u32;
                            mm_sketch(&rec.seq, w_u, k_u, rid, is_hpc, &mut minis);
                        }
                    }
                    if tx_dispatch.send(minis).is_err() {
                        break;
                    }
                }
            })?;

            let dispatch_worker = match thread::Builder::new().spawn_scoped(s, move || {
                while let Ok(minis) = rx_dispatch.recv() {
                    for m in &minis {
                        let bi = ((m.x >> 8) & bucket_mask) as usize;
                        buckets[bi].add(*m);
                    }
                }
            }) {
                Ok(worker) => worker,
                Err(error) => {
                    drop(tx_sketch);
                    let _ = sketch_worker.join();
                    return Err(error);
                }
            };

            let read_status = (|| -> std::io::Result<()> {
                loop {
                    if sum_len > batch_size {
                        break;
                    }
                    let records = fp.read_batch(effective_batch, false)?;
                    if records.is_empty() {
                        break;
                    }

                    let base_rid = mi.seqs.len() as u32;

                    for rec in &records {
                        let seq_entry = IdxSeq {
                            name: if store_name {
                                rec.name.clone()
                            } else {
                                String::new()
                            },
                            offset: sum_len,
                            len: rec.l_seq as u32,
                            is_alt: false,
                        };

                        if store_seq {
                            let needed = ((sum_len + rec.l_seq as u64).div_ceil(8)) as usize;
                            if mi.packed_seq.len() < needed {
                                mi.packed_seq.resize(needed, 0);
                            }
                            for (j, &b) in rec.seq.iter().enumerate() {
                                let c = SEQ_NT4_TABLE[b as usize];
                                packed::seq4_set(
                                    &mut mi.packed_seq,
                                    (sum_len + j as u64) as usize,
                                    c,
                                );
                            }
                        }

                        sum_len += rec.l_seq as u64;
                        mi.seqs.push(seq_entry);
                    }

                    if tx_sketch.send(SketchBatch { records, base_rid }).is_err() {
                        return Err(std::io::Error::other("index sketch worker stopped"));
                    }
                }
                Ok(())
            })();

            drop(tx_sketch);
            let sketch_status = sketch_worker.join();
            let dispatch_status = dispatch_worker.join();
            if sketch_status.is_err() || dispatch_status.is_err() {
                return Err(std::io::Error::other("index worker panicked"));
            }
            read_status
        });
        read_result?;

        // Post-process: sort and build hash tables
        mi.post_process();

        Ok(Some(mi))
    }

    /// Build all index parts from a FASTA/FASTQ file using a C minimap2-style
    /// batch boundary. Each part contains whole records and may exceed
    /// `batch_size` by the final record that crosses the boundary.
    ///
    /// # Parameters
    /// * `path` - input FASTA/FASTQ path ("-" for stdin; gzip auto-detected)
    /// * `w` - minimizer window size
    /// * `k` - minimizer k-mer size
    /// * `bucket_bits` - first-level hash table bits
    /// * `flag` - index flags (HPC, NO_SEQ, NO_NAME)
    /// * `batch_size` - target bases per part; a record that overflows still closes the part
    pub fn build_parts_from_file(
        path: &str,
        w: i32,
        k: i32,
        bucket_bits: i16,
        flag: IdxFlags,
        batch_size: u64,
    ) -> std::io::Result<Vec<Self>> {
        Self::build_parts_from_bseq(BseqFile::open(path)?, w, k, bucket_bits, flag, batch_size)
    }

    pub(crate) fn build_parts_from_bseq(
        mut fp: BseqFile,
        w: i32,
        k: i32,
        bucket_bits: i16,
        flag: IdxFlags,
        batch_size: u64,
    ) -> std::io::Result<Vec<Self>> {
        let mut parts = Vec::new();
        let mut records = Vec::new();
        let mut sum_len = 0u64;

        while let Some(rec) = fp.read_record()? {
            sum_len += rec.l_seq as u64;
            records.push(rec);
            if sum_len > batch_size && !records.is_empty() {
                let mut part = Self::build_from_records(w, k, bucket_bits, flag, &records)?;
                part.index_part = parts.len() as i32;
                parts.push(part);
                records.clear();
                sum_len = 0;
            }
        }
        if !records.is_empty() {
            let mut part = Self::build_from_records(w, k, bucket_bits, flag, &records)?;
            part.index_part = parts.len() as i32;
            parts.push(part);
        }

        Ok(parts)
    }

    fn build_from_records(
        w: i32,
        k: i32,
        bucket_bits: i16,
        flag: IdxFlags,
        records: &[BseqRecord],
    ) -> std::io::Result<Self> {
        let mut mi = Self::try_for_build(w, k, i32::from(bucket_bits), flag)?;
        let is_hpc = flag.contains(IdxFlags::HPC);
        let store_seq = !flag.contains(IdxFlags::NO_SEQ);
        let store_name = !flag.contains(IdxFlags::NO_NAME);
        let mut sum_len = 0u64;

        for rec in records {
            let seq_entry = IdxSeq {
                name: if store_name {
                    rec.name.clone()
                } else {
                    String::new()
                },
                offset: sum_len,
                len: rec.l_seq as u32,
                is_alt: false,
            };

            if store_seq {
                let needed = ((sum_len + rec.l_seq as u64).div_ceil(8)) as usize;
                if mi.packed_seq.len() < needed {
                    mi.packed_seq.resize(needed, 0);
                }
                for (j, &b) in rec.seq.iter().enumerate() {
                    let c = SEQ_NT4_TABLE[b as usize];
                    packed::seq4_set(&mut mi.packed_seq, (sum_len + j as u64) as usize, c);
                }
            }

            sum_len += rec.l_seq as u64;
            mi.seqs.push(seq_entry);
        }

        let mut all_minimizers = Vec::new();
        for (rid, rec) in records.iter().enumerate() {
            if rec.l_seq > 0 {
                mm_sketch(
                    &rec.seq,
                    w as usize,
                    k as usize,
                    rid as u32,
                    is_hpc,
                    &mut all_minimizers,
                );
            }
        }
        mi.add_minimizers(&all_minimizers);
        mi.post_process();
        Ok(mi)
    }

    /// Build an index from in-memory sequences. Matches mm_idx_str().
    ///
    /// # Parameters
    /// * `w` - minimizer window size
    /// * `k` - minimizer k-mer size
    /// * `is_hpc` - use homopolymer-compressed k-mers if true
    /// * `bucket_bits` - first-level hash bits; negative selects default (14)
    /// * `seqs` - ASCII sequences (A/C/G/T/N); each becomes one reference
    /// * `names` - optional names matching `seqs` length; None disables name index
    pub fn build_from_str(
        w: i32,
        k: i32,
        is_hpc: bool,
        bucket_bits: i32,
        seqs: &[&[u8]],
        names: Option<&[&str]>,
    ) -> Option<Self> {
        if seqs.is_empty() || names.is_some_and(|names| names.len() < seqs.len()) {
            return None;
        }
        let mut flag = IdxFlags::empty();
        if is_hpc {
            flag |= IdxFlags::HPC;
        }
        if names.is_none() {
            flag |= IdxFlags::NO_NAME;
        }
        let bb = if bucket_bits < 0 { 14 } else { bucket_bits };

        let sum_len: u64 = seqs.iter().map(|s| s.len() as u64).sum();
        let mut mi = Self::try_for_build(w, k, bb, flag).ok()?;
        mi.packed_seq = vec![0u32; (sum_len.div_ceil(8)) as usize];

        let mut offset: u64 = 0;
        for (i, &seq) in seqs.iter().enumerate() {
            let name = names.map_or(String::new(), |n| n[i].to_string());
            mi.seqs.push(IdxSeq {
                name,
                offset,
                len: seq.len() as u32,
                is_alt: false,
            });
            // Pack sequence
            for (j, &b) in seq.iter().enumerate() {
                let c = SEQ_NT4_TABLE[b as usize];
                packed::seq4_set(&mut mi.packed_seq, (offset + j as u64) as usize, c);
            }
            // Sketch
            if !seq.is_empty() {
                let mut minimizers = Vec::new();
                mm_sketch(
                    seq,
                    w as usize,
                    k as usize,
                    i as u32,
                    is_hpc,
                    &mut minimizers,
                );
                mi.add_minimizers(&minimizers);
            }
            offset += seq.len() as u64;
        }

        // Build name index if names provided
        if names.is_some() {
            mi.index_names();
        }

        mi.post_process();
        Some(mi)
    }

    /// Read ALT contig names and mark matching reference sequences.
    ///
    /// Matches `mm_idx_alt_read()`: each non-empty line contributes the first
    /// whitespace-delimited token as a contig name.
    ///
    /// # Parameters
    /// * `path` - ALT list file ("-" for stdin; gzip auto-detected). One contig name per line; tokens after whitespace ignored
    pub fn read_alt_file(&mut self, path: &str) -> std::io::Result<usize> {
        let input: Box<dyn Read> = if path == "-" {
            Box::new(std::io::stdin())
        } else {
            let file = std::fs::File::open(path)?;
            let mut reader = BufReader::new(file);
            let mut peek = [0u8; 2];
            let n = reader.read(&mut peek)?;
            let chain = Cursor::new(peek[..n].to_vec()).chain(reader);
            if n >= 2 && peek[0] == 0x1f && peek[1] == 0x8b {
                Box::new(GzDecoder::new(chain))
            } else {
                Box::new(chain)
            }
        };
        let reader = BufReader::new(input);
        self.index_names();
        let mut n_alt = 0usize;
        for line in reader.lines() {
            let line = line?;
            let name = line
                .find(|c: char| c.is_ascii_whitespace())
                .map_or(line.as_str(), |i| &line[..i]);
            if let Some(id) = self.name2id(name) {
                let seq = &mut self.seqs[id as usize];
                seq.is_alt = true;
                n_alt += 1;
            }
        }
        self.n_alt = n_alt as i32;
        Ok(n_alt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_bucket_sort(pool: &BucketPool) {
        let mut idx = MmIdx::new(5, 10, 2, IdxFlags::empty());
        idx.add_minimizers(&[
            Mm128::new(5 << 8, 13),
            Mm128::new(2 << 8, 42),
            Mm128::new(5 << 8, 3),
        ]);
        idx.post_process_with(pool);
        assert_eq!(idx.get(5), (2, &[3, 13][..]));
        assert_eq!(idx.get(2), (1, &[42][..]));
        assert_eq!(idx.get(0), (0, &[][..]));
    }

    #[test]
    fn sort_buckets_when_workers_cannot_start() {
        let pool: BucketPool = LazyLock::new(|| {
            rayon::ThreadPoolBuilder::new()
                .spawn_handler(|_| Err(std::io::Error::other("thread limit")))
                .build()
        });
        check_bucket_sort(&pool);
        assert!(pool.is_err());
        check_bucket_sort(&pool);
    }

    #[test]
    fn sort_buckets_reuses_callers_pool() {
        let unused: BucketPool = LazyLock::new(|| panic!("unexpected second pool"));
        let caller = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        caller.install(|| check_bucket_sort(&unused));
    }

    #[test]
    fn invalid_index_builder_arguments_and_reference_ranges() {
        let seqs = [b"ACGTACGT" as &[u8]];
        assert!(MmIdx::build_from_str(5, 5, false, 10, &seqs, Some(&[])).is_none());
        assert!(MmIdx::build_from_str(256, 5, false, 10, &seqs, None).is_none());

        let mut mi = MmIdx::build_from_str(5, 5, false, 10, &seqs, None).unwrap();
        let mut buf = [0; 8];
        assert_eq!(mi.getseq(0, 4, 3, &mut buf), -1);
        assert_eq!(mi.getseq_rev(0, 4, 3, &mut buf), -1);
        mi.packed_seq.clear();
        assert_eq!(mi.getseq(0, 0, 4, &mut buf), -1);
        assert_eq!(mi.getseq_rev(0, 0, 4, &mut buf), -1);
    }

    #[test]
    fn test_build_from_str() {
        let seqs: Vec<&[u8]> = vec![
            b"ACGTACGTACGTACGTACGTACGTACGTACGT",
            b"TGCATGCATGCATGCATGCATGCATGCATGCA",
        ];
        let names = vec!["seq1", "seq2"];
        let mi = MmIdx::build_from_str(10, 15, false, 14, &seqs, Some(&names)).unwrap();

        assert_eq!(mi.seqs.len(), 2);
        assert_eq!(mi.seqs[0].name, "seq1");
        assert_eq!(mi.seqs[0].len, 32);
        assert_eq!(mi.seqs[1].name, "seq2");
        assert_eq!(mi.seqs[1].len, 32);

        // Verify getseq retrieves correct bases
        let mut buf = vec![0u8; 4];
        mi.getseq(0, 0, 4, &mut buf);
        assert_eq!(buf, vec![0, 1, 2, 3]); // ACGT

        // Verify name lookup
        assert_eq!(mi.name2id("seq1"), Some(0));
        assert_eq!(mi.name2id("seq2"), Some(1));
        assert_eq!(mi.name2id("nope"), None);
    }

    #[test]
    fn test_read_alt_file() {
        use std::io::Write;

        let seqs: Vec<&[u8]> = vec![b"ACGTACGTACGT", b"TGCATGCATGCA"];
        let names = vec!["chr1", "chr1_alt"];
        let mut mi = MmIdx::build_from_str(5, 10, false, 10, &seqs, Some(&names)).unwrap();

        let mut alt = tempfile::NamedTempFile::new().unwrap();
        writeln!(alt, "chr1_alt comment").unwrap();
        writeln!(alt, "missing").unwrap();
        alt.flush().unwrap();

        let n = mi.read_alt_file(alt.path().to_str().unwrap()).unwrap();
        assert_eq!(n, 1);
        assert_eq!(mi.n_alt, 1);
        assert!(!mi.seqs[0].is_alt);
        assert!(mi.seqs[1].is_alt);
    }

    #[test]
    fn test_read_alt_file_counts_duplicate_matching_lines() {
        use std::io::Write;

        let seqs: Vec<&[u8]> = vec![b"ACGTACGTACGT", b"TGCATGCATGCA"];
        let names = vec!["chr1", "chr1_alt"];
        let mut mi = MmIdx::build_from_str(5, 10, false, 10, &seqs, Some(&names)).unwrap();

        let mut alt = tempfile::NamedTempFile::new().unwrap();
        writeln!(alt, "chr1_alt").unwrap();
        writeln!(alt, "chr1_alt duplicate").unwrap();
        writeln!(alt, "missing").unwrap();
        alt.flush().unwrap();

        let n = mi.read_alt_file(alt.path().to_str().unwrap()).unwrap();
        assert_eq!(n, 2);
        assert_eq!(mi.n_alt, 2);
        assert!(!mi.seqs[0].is_alt);
        assert!(mi.seqs[1].is_alt);
    }

    #[test]
    fn test_index_names_preserves_first_duplicate_name_binding() {
        let seqs: Vec<&[u8]> = vec![b"ACGTACGTACGT", b"TGCATGCATGCA"];
        let names = vec!["dup", "dup"];
        let mut mi = MmIdx::build_from_str(5, 10, false, 10, &seqs, Some(&names)).unwrap();

        mi.name_map = None;
        assert!(mi.index_names());

        assert_eq!(mi.name2id("dup"), Some(0));
    }

    #[test]
    fn test_read_alt_file_does_not_skip_leading_whitespace() {
        use std::io::Write;

        let seqs: Vec<&[u8]> = vec![b"ACGTACGTACGT", b"TGCATGCATGCA"];
        let names = vec!["chr1", "chr1_alt"];
        let mut mi = MmIdx::build_from_str(5, 10, false, 10, &seqs, Some(&names)).unwrap();

        let mut alt = tempfile::NamedTempFile::new().unwrap();
        writeln!(alt, " chr1_alt").unwrap();
        writeln!(alt, "\tchr1_alt").unwrap();
        writeln!(alt, "chr1_alt").unwrap();
        alt.flush().unwrap();

        let n = mi.read_alt_file(alt.path().to_str().unwrap()).unwrap();
        assert_eq!(n, 1);
        assert_eq!(mi.n_alt, 1);
        assert!(mi.seqs[1].is_alt);
    }

    #[test]
    fn test_read_alt_file_gzip() {
        use flate2::write::GzEncoder;
        use flate2::Compression;
        use std::io::Write;

        let seqs: Vec<&[u8]> = vec![b"ACGTACGTACGT", b"TGCATGCATGCA"];
        let names = vec!["chr1", "chr1_alt"];
        let mut mi = MmIdx::build_from_str(5, 10, false, 10, &seqs, Some(&names)).unwrap();

        let alt = tempfile::NamedTempFile::new().unwrap();
        let mut gz = GzEncoder::new(alt.reopen().unwrap(), Compression::default());
        writeln!(gz, "chr1_alt comment").unwrap();
        gz.finish().unwrap();

        let n = mi.read_alt_file(alt.path().to_str().unwrap()).unwrap();
        assert_eq!(n, 1);
        assert_eq!(mi.n_alt, 1);
        assert!(mi.seqs[1].is_alt);
    }

    #[test]
    fn test_index_get() {
        let seqs: Vec<&[u8]> = vec![b"ACGTACGTACGTACGTACGTACGTACGTACGT"];
        let mi = MmIdx::build_from_str(5, 10, false, 10, &seqs, None).unwrap();

        // The index should have some minimizers
        let mut total_keys = 0usize;
        for b in &mi.buckets {
            total_keys += b.n_keys();
        }
        assert!(total_keys > 0, "Index should have minimizers");
    }

    #[test]
    fn test_getseq_rev() {
        let seqs: Vec<&[u8]> = vec![b"ACGTAAAA"];
        let mi = MmIdx::build_from_str(5, 5, false, 10, &seqs, None).unwrap();

        let mut buf = vec![0u8; 4];
        mi.getseq(0, 0, 4, &mut buf);
        assert_eq!(buf, vec![0, 1, 2, 3]); // ACGT

        mi.getseq_rev(0, 0, 4, &mut buf);
        // reverse complement of last 4 bases "AAAA" = "TTTT" = [3,3,3,3]
        assert_eq!(buf, vec![3, 3, 3, 3]);
    }

    #[test]
    fn test_cal_max_occ() {
        let seqs: Vec<&[u8]> = vec![b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"];
        let mi = MmIdx::build_from_str(5, 10, false, 10, &seqs, None).unwrap();
        let occ = mi.cal_max_occ(0.02);
        assert!(occ > 0);
    }

    #[test]
    fn test_build_from_file() {
        use std::io::Write;
        let mut f = tempfile::NamedTempFile::new().unwrap();
        writeln!(f, ">seq1").unwrap();
        writeln!(f, "ACGTACGTACGTACGTACGTACGTACGTACGT").unwrap();
        writeln!(f, ">seq2").unwrap();
        writeln!(f, "TGCATGCATGCATGCATGCATGCATGCATGCA").unwrap();
        f.flush().unwrap();

        let mi = MmIdx::build_from_file(
            f.path().to_str().unwrap(),
            10,
            15,
            14,
            IdxFlags::empty(),
            1_000_000,
            u64::MAX,
        )
        .unwrap()
        .unwrap();

        assert_eq!(mi.seqs.len(), 2);
        assert_eq!(mi.seqs[0].name, "seq1");
        assert_eq!(mi.seqs[1].name, "seq2");
    }

    #[test]
    fn test_build_parts_from_file() {
        use std::io::Write;
        let mut f = tempfile::NamedTempFile::new().unwrap();
        writeln!(f, ">seq1").unwrap();
        writeln!(f, "ACGTACGTACGTACGTACGTACGTACGTACGT").unwrap();
        writeln!(f, ">seq2").unwrap();
        writeln!(f, "TGCATGCATGCATGCATGCATGCATGCATGCA").unwrap();
        writeln!(f, ">seq3").unwrap();
        writeln!(f, "AAAACCCCGGGGTTTTAAAACCCCGGGGTTTT").unwrap();
        f.flush().unwrap();

        let parts = MmIdx::build_parts_from_file(
            f.path().to_str().unwrap(),
            10,
            15,
            14,
            IdxFlags::empty(),
            40,
        )
        .unwrap();

        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].index_part, 0);
        assert_eq!(parts[1].index_part, 1);
        assert_eq!(parts[0].seqs.len(), 2);
        assert_eq!(parts[1].seqs.len(), 1);
        assert_eq!(parts[0].seqs[0].name, "seq1");
        assert_eq!(parts[0].seqs[1].name, "seq2");
        assert_eq!(parts[1].seqs[0].name, "seq3");
    }
}
