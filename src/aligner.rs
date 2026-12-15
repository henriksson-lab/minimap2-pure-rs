//! High-level aligner API for easy library usage.
//!
//! ```no_run
//! use minimap2::aligner::Aligner;
//!
//! let aligner = Aligner::builder()
//!     .preset("map-ont")
//!     .index("ref.fa")
//!     .build()
//!     .unwrap();
//!
//! let hits = aligner.map(b"ACGTACGTACGTACGT...");
//! for hit in &hits {
//!     println!("{} {}:{}-{}", hit.rid, hit.rs, hit.re, hit.mapq);
//! }
//! ```

use crate::flags::MapFlags;
use crate::index::MmIdx;
use crate::map;
use crate::options::{self, IdxOpt, MapOpt};
use crate::types::AlignReg;

/// High-level aligner wrapping index + options.
pub struct Aligner {
    pub idx: MmIdx,
    pub map_opt: MapOpt,
}

/// Builder for constructing an Aligner.
pub struct AlignerBuilder {
    idx_opt: IdxOpt,
    map_opt: MapOpt,
    index_path: Option<String>,
    cigar: bool,
}

impl Aligner {
    /// Create a new builder with default index and mapping options.
    pub fn builder() -> AlignerBuilder {
        AlignerBuilder {
            idx_opt: IdxOpt::default(),
            map_opt: MapOpt::default(),
            index_path: None,
            cigar: false,
        }
    }

    /// Validate the index and options before mapping. For repeated queries,
    /// reuse [`Self::checked_mapper`] to scan the index only once.
    pub fn try_map(&self, seq: &[u8]) -> Result<Vec<AlignReg>, map::MapError> {
        Ok(self.try_map_named("", seq)?.regs)
    }

    /// Checked counterpart to [`Self::map_named`]. Scans the index on each call.
    pub fn try_map_named(&self, name: &str, seq: &[u8]) -> Result<map::MapResult, map::MapError> {
        self.checked_mapper()?.try_map_named(name, seq)
    }

    /// Validate the index and options once for a batch of mapping calls.
    pub fn checked_mapper(&self) -> Result<map::CheckedMapper<'_>, map::MapError> {
        map::CheckedMapper::new(&self.idx, &self.map_opt)
    }

    /// Map a single anonymous query sequence and return its alignment regions.
    ///
    /// # Parameters
    /// * `seq` - query sequence as ASCII bases (`A`/`C`/`G`/`T`/`N`); case-insensitive
    pub fn map(&self, seq: &[u8]) -> Vec<AlignReg> {
        let result = map::map_query(&self.idx, &self.map_opt, "", seq);
        result.regs
    }

    /// Map a named query sequence. The full `MapResult` (regs + auxiliary state) is returned.
    ///
    /// # Parameters
    /// * `name` - query name (used in PAF/SAM output and for hashing)
    /// * `seq` - query sequence as ASCII bases
    pub fn map_named(&self, name: &str, seq: &[u8]) -> map::MapResult {
        map::map_query(&self.idx, &self.map_opt, name, seq)
    }

    /// Format the result of `map_named` as one PAF line per mapping region.
    ///
    /// The regions must refer to this index and query and obey the
    /// [record invariants](crate::format::validate_record). Use [`Self::try_format_paf`]
    /// if a result or its index has been modified.
    ///
    /// # Parameters
    /// * `name` - query name (PAF column 1)
    /// * `seq` - query sequence (used to derive query length and, with `OUT_CG`, CIGAR context)
    /// * `result` - the `MapResult` returned by `map_named`
    pub fn format_paf(&self, name: &str, seq: &[u8], result: &map::MapResult) -> Vec<String> {
        map::format_paf(&self.idx, &self.map_opt, name, seq, result)
    }

    /// Check every region before formatting the result, including optional tag data.
    pub fn try_format_paf(
        &self,
        name: &str,
        seq: &[u8],
        result: &map::MapResult,
    ) -> Result<Vec<String>, crate::format::FormatError> {
        crate::format::validate_record_text(name, None, self.map_opt.flag)?;
        let qlen = crate::format::query_length(seq)?;
        for r in &result.regs {
            crate::format::validate_record(&self.idx, r, qlen, self.map_opt.flag)?;
        }
        Ok(self.format_paf(name, seq, result))
    }

    /// Return the number of reference sequences in the index.
    pub fn n_seq(&self) -> usize {
        self.idx.seqs.len()
    }

    /// Look up a reference sequence name by its target id.
    ///
    /// # Parameters
    /// * `rid` - reference id (0..n_seq); matches `AlignReg::rid`
    ///
    /// # Panics
    /// Panics if `rid >= self.n_seq()`. See [`Self::try_seq_name`].
    pub fn seq_name(&self, rid: usize) -> &str {
        &self.idx.seqs[rid].name
    }

    /// Return the name, or `None` if the index has no such reference.
    pub fn try_seq_name(&self, rid: usize) -> Option<&str> {
        self.idx.seqs.get(rid).map(|seq| seq.name.as_str())
    }

    /// Look up a reference sequence length (in bases) by its target id.
    ///
    /// # Parameters
    /// * `rid` - reference id (0..n_seq)
    ///
    /// # Panics
    /// Panics if `rid >= self.n_seq()`. See [`Self::try_seq_len`].
    pub fn seq_len(&self, rid: usize) -> u32 {
        self.idx.seqs[rid].len
    }

    /// Return the length, or `None` if the index has no such reference.
    pub fn try_seq_len(&self, rid: usize) -> Option<u32> {
        self.idx.seqs.get(rid).map(|seq| seq.len)
    }
}

impl AlignerBuilder {
    /// Apply a minimap2 preset. Silently ignores unknown names.
    ///
    /// # Parameters
    /// * `name` - one of `map-ont`, `map-pb`, `map-hifi`, `map-ccs`, `sr`, `asm5`, `asm10`,
    ///   `asm20`, `ava-ont`, `ava-pb`, `splice`, `splice:hq`, `splice:sr`, `cdna`,
    ///   `lr:hq`, `lr:hqae`, `map-iclr`, `map-iclr-prerender`
    pub fn preset(mut self, name: &str) -> Self {
        options::set_opt(Some(name), &mut self.idx_opt, &mut self.map_opt).ok();
        self
    }

    /// Apply a minimap2 preset and report an unrecognized name.
    pub fn try_preset(mut self, name: &str) -> Result<Self, map::MapError> {
        options::set_opt(Some(name), &mut self.idx_opt, &mut self.map_opt)
            .map_err(map::MapError::Options)?;
        Ok(self)
    }

    /// Set the path used at `build()` time. May be a FASTA/FASTQ reference or a prebuilt `.mmi` index.
    ///
    /// # Parameters
    /// * `path` - filesystem path to the reference FASTA or `.mmi` index file
    pub fn index(mut self, path: &str) -> Self {
        self.index_path = Some(path.to_string());
        self
    }

    /// Enable CIGAR generation (`MapFlags::CIGAR | MapFlags::OUT_CG`).
    pub fn with_cigar(mut self) -> Self {
        self.cigar = true;
        self
    }

    /// Set the minimizer k-mer size used when building the index.
    ///
    /// # Parameters
    /// * `k` - k-mer length; minimap2 defaults range from 15 (long-read) to 21 (sr)
    pub fn k(mut self, k: i16) -> Self {
        self.idx_opt.k = k;
        self
    }

    /// Set the minimizer window size used when building the index.
    ///
    /// # Parameters
    /// * `w` - window size in k-mers (one minimizer is picked per window)
    pub fn w(mut self, w: i16) -> Self {
        self.idx_opt.w = w;
        self
    }

    /// Set the number of secondary alignments to report.
    ///
    /// # Parameters
    /// * `n` - maximum secondary alignments per primary (`-N` in the CLI)
    pub fn best_n(mut self, n: i32) -> Self {
        self.map_opt.best_n = n;
        self
    }

    /// Finalize the builder with a single-part index or build one from a reference file.
    /// Calls `mapopt_update` so options like `mid_occ` are derived from the index.
    pub fn build(mut self) -> Result<Aligner, String> {
        let path = self
            .index_path
            .as_deref()
            .ok_or_else(|| "No index path provided".to_string())?;

        if self.cigar {
            self.map_opt.flag |= MapFlags::CIGAR | MapFlags::OUT_CG;
        }

        let is_idx = crate::index::io::is_idx_file(path)
            .map_err(|e| format!("Failed to check index: {}", e))?;

        let mut reader = crate::index::reader::IdxReader::open(
            path,
            is_idx,
            self.idx_opt.w.into(),
            self.idx_opt.k.into(),
            self.idx_opt.bucket_bits,
            self.idx_opt.flag,
            self.idx_opt.mini_batch_size,
            u64::MAX,
        )
        .map_err(|e| format!("Failed to open index input: {e}"))?;
        let idx = reader
            .read_next()
            .map_err(|e| format!("Failed to read index: {e}"))?
            .ok_or_else(|| "Empty index or reference".to_string())?;
        if !reader
            .is_eof()
            .map_err(|e| format!("Failed to check for additional index parts: {e}"))?
        {
            return Err("Aligner requires a single-part index".into());
        }

        if self.cigar && idx.flag.contains(crate::flags::IdxFlags::NO_SEQ) {
            return Err("CIGAR output requires target sequences in the index".into());
        }
        options::mapopt_update(&mut self.map_opt, &idx);

        Ok(Aligner {
            idx,
            map_opt: self.map_opt,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_aligner_basic() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        writeln!(f, ">ref1").unwrap();
        writeln!(
            f,
            "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
        )
        .unwrap();
        f.flush().unwrap();

        let aligner = Aligner::builder()
            .index(f.path().to_str().unwrap())
            .build()
            .unwrap();

        assert_eq!(aligner.n_seq(), 1);
        assert_eq!(aligner.seq_name(0), "ref1");

        let hits = aligner.map(b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT");
        assert!(!hits.is_empty());
    }

    #[test]
    fn test_aligner_with_preset() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        writeln!(f, ">ref1").unwrap();
        writeln!(
            f,
            "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
        )
        .unwrap();
        f.flush().unwrap();

        let aligner = Aligner::builder()
            .preset("map-ont")
            .index(f.path().to_str().unwrap())
            .build()
            .unwrap();

        let hits = aligner.map(b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT");
        assert!(!hits.is_empty());
    }

    #[test]
    fn test_aligner_with_cigar() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        writeln!(f, ">ref1").unwrap();
        writeln!(
            f,
            "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
        )
        .unwrap();
        f.flush().unwrap();

        let aligner = Aligner::builder()
            .index(f.path().to_str().unwrap())
            .with_cigar()
            .build()
            .unwrap();

        let hits = aligner.map(b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT");
        assert!(!hits.is_empty());
        assert!(hits[0].extra.is_some(), "Should have CIGAR");
    }

    #[test]
    fn test_aligner_no_hit() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        writeln!(f, ">ref1").unwrap();
        writeln!(
            f,
            "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
        )
        .unwrap();
        f.flush().unwrap();

        let aligner = Aligner::builder()
            .index(f.path().to_str().unwrap())
            .build()
            .unwrap();

        let hits = aligner.map(b"NNNNNNNNNNNNNNNNNNNN");
        assert!(hits.is_empty());
    }
}
