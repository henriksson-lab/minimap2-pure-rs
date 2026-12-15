use flate2::read::MultiGzDecoder;
use std::io::{self, BufRead, Read};

/// A single sequence record from FASTA/FASTQ.
#[derive(Clone, Debug)]
pub struct BseqRecord {
    pub name: String,
    pub seq: Vec<u8>,
    pub qual: Vec<u8>,
    pub comment: String,
    pub l_seq: usize,
}

/// FASTA/FASTQ file reader supporting plain text and gzip.
pub struct BseqFile {
    reader: Box<dyn BufRead>,
    line_buf: Vec<u8>,
    /// Stashed header line for FASTA multi-line reading.
    stashed_header: Option<Vec<u8>>,
    eof: bool,
    strict_fastq: bool,
}

impl BseqFile {
    /// Open a FASTA/FASTQ file (gzip auto-detected via magic bytes).
    ///
    /// # Parameters
    /// * `path` - input filename, or "-" for stdin
    pub fn open(path: &str) -> io::Result<Self> {
        let raw: Box<dyn Read> = if path == "-" {
            Box::new(io::stdin())
        } else {
            Box::new(std::fs::File::open(path)?)
        };
        let file = open_maybe_gzip(raw)?;
        let mut reader = io::BufReader::with_capacity(1 << 20, file);

        // kseq_read() skips bytes until the first FASTA/FASTQ header marker.
        let stashed_header = read_next_header(&mut reader, false)?;
        let eof = stashed_header.is_none();

        Ok(Self {
            reader: Box::new(reader),
            line_buf: Vec::with_capacity(1024),
            stashed_header,
            eof,
            strict_fastq: false,
        })
    }

    /// Require a quality section of matching length for each `@` record.
    /// Report malformed qualities as [io::ErrorKind::InvalidData], even when
    /// discarding qualities. By default the reader follows kseq's EOF behavior.
    pub fn set_strict_fastq(&mut self, strict: bool) {
        self.strict_fastq = strict;
    }

    /// Read a line from the reader into self.line_buf.
    fn read_line(&mut self) -> io::Result<usize> {
        self.line_buf.clear();
        self.reader.read_until(b'\n', &mut self.line_buf)
    }

    /// Read one FASTA/FASTQ record. Returns None at EOF.
    pub fn read_record(&mut self) -> io::Result<Option<BseqRecord>> {
        self.read_record_with_qual(true)
    }

    /// Read one FASTA/FASTQ record, optionally discarding FASTQ qualities while parsing.
    pub fn read_record_with_qual(&mut self, with_qual: bool) -> io::Result<Option<BseqRecord>> {
        if self.eof {
            return Ok(None);
        }

        // Get header line (from stash or read new)
        let header = match self.stashed_header.take() {
            Some(h) => h,
            None => {
                let Some(h) = read_next_header(&mut self.reader, self.strict_fastq)? else {
                    self.eof = true;
                    return Ok(None);
                };
                h
            }
        };

        if header.is_empty() {
            self.eof = true;
            return Ok(None);
        }

        // Parse header: strip leading > or @, split name from comment
        let header_content = if header.starts_with(b">") || header.starts_with(b"@") {
            &header[1..]
        } else {
            header.as_slice()
        };
        let (name, comment) = parse_header(header_content);

        let mut seq = Vec::new();
        let mut has_qual = false;
        loop {
            let n = self.read_line()?;
            if n == 0 {
                self.eof = true;
                break;
            }
            let line = trim_line_ending(&self.line_buf);
            if line.starts_with(b">") || line.starts_with(b"@") {
                self.stashed_header = Some(line.to_vec());
                break;
            }
            if line.starts_with(b"+") {
                has_qual = true;
                break;
            }
            seq.extend_from_slice(line);
        }
        u_to_t(&mut seq);

        if self.strict_fastq && header.starts_with(b"@") && !has_qual {
            self.eof = true;
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("missing FASTQ quality section for '{name}'"),
            ));
        }

        let mut qual = Vec::new();
        if has_qual {
            // Quality may be wrapped. kseq keeps reading quality lines until
            // the sequence length is met, then rejects length mismatch.
            let mut qual_len = 0usize;
            // Even an empty strict record must have one (empty) quality line.
            let mut needs_line = self.strict_fastq;
            while needs_line || qual_len < seq.len() {
                let n = self.read_line()?;
                if n == 0 {
                    self.eof = true;
                    break;
                }
                needs_line = false;
                let line = trim_line_ending(&self.line_buf);
                qual_len += line.len();
                if with_qual {
                    qual.extend_from_slice(line);
                }
            }

            // Match C's kseq_read behavior: a FASTQ record with qual shorter
            // than seq (truncated file / corruption) returns ret<-1 and
            // kseq_read stops; mm_bseq_read drops the partial record and
            // emits a warning. Matching that behavior is required for output
            // parity with C on truncated FASTQs.
            if needs_line || qual_len != seq.len() {
                self.eof = true;
                if self.strict_fastq {
                    let reason = if needs_line {
                        format!("missing FASTQ quality line for '{name}'")
                    } else {
                        format!(
                            "FASTQ quality length for '{name}' is {qual_len}, expected {}",
                            seq.len()
                        )
                    };
                    return Err(io::Error::new(io::ErrorKind::InvalidData, reason));
                }
                diagnostic!(
                    "[WARNING] failed to parse the FASTA/FASTQ record{}. Continue anyway.",
                    if name.is_empty() {
                        String::new()
                    } else {
                        format!(" next to '{}'", name)
                    }
                );
                return Ok(None);
            }
            if !with_qual {
                qual.clear();
            }
        }

        let l_seq = seq.len();
        Ok(Some(BseqRecord {
            name,
            seq,
            qual,
            comment,
            l_seq,
        }))
    }

    /// Read a batch of sequences up to chunk_size total bases.
    ///
    /// # Parameters
    /// * `chunk_size` - target total sequence length (bases) per batch; batch stops once reached
    /// * `with_qual` - keep FASTQ quality strings if true, else drop them to save memory
    pub fn read_batch(&mut self, chunk_size: i64, with_qual: bool) -> io::Result<Vec<BseqRecord>> {
        let mut records = Vec::new();
        let mut total_len: i64 = 0;
        loop {
            match self.read_record_with_qual(with_qual)? {
                None => break,
                Some(rec) => {
                    total_len += rec.l_seq as i64;
                    records.push(rec);
                    if total_len >= chunk_size {
                        break;
                    }
                }
            }
        }
        Ok(records)
    }

    pub fn is_eof(&self) -> bool {
        self.eof
    }
}

fn read_next_header<R: BufRead + ?Sized>(
    reader: &mut R,
    strict: bool,
) -> io::Result<Option<Vec<u8>>> {
    let mut line = Vec::with_capacity(1024);
    loop {
        line.clear();
        let n = reader.read_until(b'\n', &mut line)?;
        if n == 0 {
            return Ok(None);
        }
        // With strict qualities, a completed record must be followed by
        // another header or EOF. Do not skip an extra wrapped quality line.
        if strict && !trim_line_ending(&line).is_empty() && !matches!(line[0], b'>' | b'@') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected data after FASTQ qualities",
            ));
        }
        if let Some(pos) = line.iter().position(|&b| b == b'>' || b == b'@') {
            return Ok(Some(trim_line_ending(&line[pos..]).to_vec()));
        }
    }
}

fn trim_line_ending(s: &[u8]) -> &[u8] {
    let s = s.strip_suffix(b"\n").unwrap_or(s);
    s.strip_suffix(b"\r").unwrap_or(s)
}

pub(crate) fn open_maybe_gzip<R: Read + 'static>(raw: R) -> io::Result<Box<dyn Read>> {
    let mut prefix = Vec::with_capacity(2);
    let mut raw = io::BufReader::with_capacity(1 << 20, raw);
    raw.by_ref().take(2).read_to_end(&mut prefix)?;
    let gzipped = prefix == [0x1f, 0x8b];
    let chain = io::Cursor::new(prefix).chain(raw);
    if gzipped {
        Ok(Box::new(MultiGzDecoder::new(chain)))
    } else {
        Ok(Box::new(chain))
    }
}

/// Convert U/u to T/t in sequence.
fn u_to_t(seq: &mut [u8]) {
    for b in seq.iter_mut() {
        if *b == b'u' || *b == b'U' {
            *b -= 1;
        }
    }
}

fn parse_header(s: &[u8]) -> (String, String) {
    match s.iter().position(|b| b.is_ascii_whitespace()) {
        Some(pos) => (
            String::from_utf8_lossy(&s[..pos]).into_owned(),
            String::from_utf8_lossy(&s[pos + 1..]).into_owned(),
        ),
        None => (String::from_utf8_lossy(s).into_owned(), String::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    fn write_temp_file(content: &[u8]) -> tempfile::NamedTempFile {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(content).unwrap();
        f.flush().unwrap();
        f
    }

    #[test]
    fn test_read_fasta() {
        let content = b">seq1 comment1\nACGTACGT\nTGCA\n>seq2\nAAAA\n";
        let f = write_temp_file(content);
        let mut reader = BseqFile::open(f.path().to_str().unwrap()).unwrap();

        let rec1 = reader.read_record().unwrap().unwrap();
        assert_eq!(rec1.name, "seq1");
        assert_eq!(rec1.comment, "comment1");
        assert_eq!(rec1.seq, b"ACGTACGTTGCA");
        assert_eq!(rec1.l_seq, 12);

        let rec2 = reader.read_record().unwrap().unwrap();
        assert_eq!(rec2.name, "seq2");
        assert_eq!(rec2.seq, b"AAAA");

        assert!(reader.read_record().unwrap().is_none());
    }

    #[test]
    fn test_skips_leading_non_header_text_like_kseq() {
        let content = b"\nnot a record yet\n>seq1\nACGT\n";
        let f = write_temp_file(content);
        let mut reader = BseqFile::open(f.path().to_str().unwrap()).unwrap();

        let rec = reader.read_record().unwrap().unwrap();
        assert_eq!(rec.name, "seq1");
        assert_eq!(rec.seq, b"ACGT");
        assert!(reader.read_record().unwrap().is_none());
    }

    #[test]
    fn test_finds_header_marker_inside_leading_text_like_kseq() {
        let content = b"not a record yet @seq1 comment\nACGT\n";
        let f = write_temp_file(content);
        let mut reader = BseqFile::open(f.path().to_str().unwrap()).unwrap();

        let rec = reader.read_record().unwrap().unwrap();
        assert_eq!(rec.name, "seq1");
        assert_eq!(rec.comment, "comment");
        assert_eq!(rec.seq, b"ACGT");
        assert!(reader.read_record().unwrap().is_none());
    }

    #[test]
    fn test_mixed_fasta_fastq_headers_are_record_local_like_kseq() {
        let content = b">fa1\nACGT\n@fq1\nTGCA\n+\nIIII\n>fa2\nAAAA\n";
        let f = write_temp_file(content);
        let mut reader = BseqFile::open(f.path().to_str().unwrap()).unwrap();

        let fa1 = reader.read_record().unwrap().unwrap();
        assert_eq!(fa1.name, "fa1");
        assert_eq!(fa1.seq, b"ACGT");
        assert!(fa1.qual.is_empty());

        let fq1 = reader.read_record().unwrap().unwrap();
        assert_eq!(fq1.name, "fq1");
        assert_eq!(fq1.seq, b"TGCA");
        assert_eq!(fq1.qual, b"IIII");

        let fa2 = reader.read_record().unwrap().unwrap();
        assert_eq!(fa2.name, "fa2");
        assert_eq!(fa2.seq, b"AAAA");
        assert!(fa2.qual.is_empty());
        assert!(reader.read_record().unwrap().is_none());
    }

    #[test]
    fn test_read_fastq() {
        let content = b"@read1 comment\nACGT\n+\nIIII\n@read2\nTGCA\n+\nHHHH\n";
        let f = write_temp_file(content);
        let mut reader = BseqFile::open(f.path().to_str().unwrap()).unwrap();

        let rec1 = reader.read_record().unwrap().unwrap();
        assert_eq!(rec1.name, "read1");
        assert_eq!(rec1.seq, b"ACGT");
        assert_eq!(rec1.qual, b"IIII");

        let rec2 = reader.read_record().unwrap().unwrap();
        assert_eq!(rec2.name, "read2");
        assert_eq!(rec2.seq, b"TGCA");
        assert_eq!(rec2.qual, b"HHHH");

        assert!(reader.read_record().unwrap().is_none());
    }

    #[test]
    fn test_preserves_trailing_space_quality_and_comment_like_kseq() {
        let content = b"@read1 comment  \nACGT\n+\n!! !\n";
        let f = write_temp_file(content);
        let mut reader = BseqFile::open(f.path().to_str().unwrap()).unwrap();

        let rec = reader.read_record().unwrap().unwrap();
        assert_eq!(rec.name, "read1");
        assert_eq!(rec.comment, "comment  ");
        assert_eq!(rec.seq, b"ACGT");
        assert_eq!(rec.qual, b"!! !");
        assert!(reader.read_record().unwrap().is_none());
    }

    #[test]
    fn test_read_wrapped_fastq() {
        let content = b"@read1 comment\nACGU\nacgu\n+\nIIII\nHHHH\n@read2\nTG\nCA\n+\nHH\nHH\n";
        let f = write_temp_file(content);
        let mut reader = BseqFile::open(f.path().to_str().unwrap()).unwrap();

        let rec1 = reader.read_record().unwrap().unwrap();
        assert_eq!(rec1.name, "read1");
        assert_eq!(rec1.comment, "comment");
        assert_eq!(rec1.seq, b"ACGTacgt");
        assert_eq!(rec1.qual, b"IIIIHHHH");
        assert_eq!(rec1.l_seq, 8);

        let rec2 = reader.read_record().unwrap().unwrap();
        assert_eq!(rec2.name, "read2");
        assert_eq!(rec2.seq, b"TGCA");
        assert_eq!(rec2.qual, b"HHHH");

        assert!(reader.read_record().unwrap().is_none());
    }

    #[test]
    fn test_gzip_stream_auto_detects_without_seek() {
        struct ShortReads(io::Cursor<Vec<u8>>);
        impl Read for ShortReads {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let len = buf.len().min(1);
                self.0.read(&mut buf[..len])
            }
        }
        let mut compressed = Vec::new();
        for record in [b">seq1\nACGT\n", b">seq2\nTGCA\n"] {
            let mut gz = GzEncoder::new(&mut compressed, Compression::default());
            gz.write_all(record).unwrap();
            gz.finish().unwrap();
        }

        let file = open_maybe_gzip(ShortReads(io::Cursor::new(compressed))).unwrap();
        let mut reader = io::BufReader::new(file);
        let mut text = String::new();
        reader.read_to_string(&mut text).unwrap();

        assert_eq!(text, ">seq1\nACGT\n>seq2\nTGCA\n");
    }

    #[test]
    fn test_u_to_t_conversion() {
        let content = b">seq1\nACGUacgu\n";
        let f = write_temp_file(content);
        let mut reader = BseqFile::open(f.path().to_str().unwrap()).unwrap();
        let rec = reader.read_record().unwrap().unwrap();
        assert_eq!(rec.seq, b"ACGTacgt");
    }

    #[test]
    fn test_read_batch() {
        let content = b">s1\nACGT\n>s2\nTGCA\n>s3\nAAAA\n";
        let f = write_temp_file(content);
        let mut reader = BseqFile::open(f.path().to_str().unwrap()).unwrap();

        let batch = reader.read_batch(5, false).unwrap();
        assert_eq!(batch.len(), 2); // 4 + 4 >= 5, stops after 2
        assert_eq!(batch[0].name, "s1");
        assert_eq!(batch[1].name, "s2");
    }

    #[test]
    fn strict_fastq_rejects_missing_short_and_long_qualities() {
        for contents in [
            "@bad\nXX\n",
            "@bad\nXX\n+\n",
            "@bad\nXX\n+\n!",
            "@bad\nXX\n+\n!!!\n",
            "@bad\n\n+\n",
        ] {
            let file = write_temp_file(contents.as_bytes());
            for keep in [false, true] {
                let mut reader = BseqFile::open(file.path().to_str().unwrap()).unwrap();
                reader.set_strict_fastq(true);
                let err = reader.read_record_with_qual(keep).unwrap_err();
                assert_eq!(err.kind(), io::ErrorKind::InvalidData);
                assert!(err.to_string().contains("bad"));
                assert!(reader.is_eof());
            }
        }
    }

    #[test]
    fn strict_fastq_rejects_extra_lines_after_complete_qualities() {
        let file = write_temp_file(b"@a\nXX\n+\n!!\n!\n@b\nX\n+\n?\n");
        let path = file.path().to_str().unwrap();
        let mut reader = BseqFile::open(path).unwrap();
        reader.set_strict_fastq(true);
        let error = reader.read_batch(100, false).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);

        let mut legacy = BseqFile::open(path).unwrap();
        assert_eq!(legacy.read_batch(100, false).unwrap().len(), 2);
    }

    #[test]
    fn strict_fastq_accepts_fasta_and_wrapped_qualities() {
        let file = write_temp_file(b">a\nXX\n@b\r\nXX\r\n+\r\n!\r\n@\r\n@c\n\n+\n\n");
        let mut reader = BseqFile::open(file.path().to_str().unwrap()).unwrap();
        reader.set_strict_fastq(true);
        let batch = reader.read_batch(100, true).unwrap();
        assert_eq!(batch.len(), 3);
        assert_eq!(batch[1].qual, b"!@");
    }

    #[test]
    fn test_fastq_truncated_qual_is_rejected() {
        // Last record has qual shorter than seq (simulating truncated file);
        // C minimap2 rejects such records via kseq_read returning -2.
        // Earlier records should still be returned before the bad record.
        let content = b"@good\nACGT\n+\nIIII\n@truncated\nACGTACGTACGT\n+\nIIII\n";
        let f = write_temp_file(content);
        let mut reader = BseqFile::open(f.path().to_str().unwrap()).unwrap();

        let rec1 = reader.read_record().unwrap().unwrap();
        assert_eq!(rec1.name, "good");
        assert_eq!(rec1.seq, b"ACGT");
        assert_eq!(rec1.qual, b"IIII");

        // Second record has qual.len()=4 but seq.len()=12 — must be rejected.
        assert!(reader.read_record().unwrap().is_none());
        assert!(reader.is_eof());
    }

    #[test]
    fn test_fastq_missing_qual_is_rejected() {
        // Record with header + seq + `+` but no qual line at all.
        let content = b"@bad\nACGT\n+\n";
        let f = write_temp_file(content);
        let mut reader = BseqFile::open(f.path().to_str().unwrap()).unwrap();

        assert!(reader.read_record().unwrap().is_none());
    }

    #[test]
    fn test_fastq_empty_last_record_is_rejected() {
        // Header + seq + `+`, then EOF mid-qual (empty qual line present but
        // shorter). Real-world case from truncated long-read FASTQs.
        let content = b"@first\nACGT\n+\nIIII\n@last\nACGTACGT\n+\nII";
        let f = write_temp_file(content);
        let mut reader = BseqFile::open(f.path().to_str().unwrap()).unwrap();

        let r1 = reader.read_record().unwrap().unwrap();
        assert_eq!(r1.name, "first");

        // qual "II" is shorter than seq "ACGTACGT" (8 bp)
        assert!(reader.read_record().unwrap().is_none());
    }
}
