use super::{io as idx_io, MmIdx};
use crate::bseq::BseqFile;
use crate::flags::IdxFlags;
use std::fs::File;
use std::io::{self, BufRead, BufReader};

pub struct IdxReader {
    inner: IdxReaderInner,
    next_part: i32,
}

enum IdxReaderInner {
    Index(BufReader<File>),
    Sequence {
        fp: BseqFile,
        w: i32,
        k: i32,
        bucket_bits: i16,
        flag: IdxFlags,
        mini_batch_size: i64,
        batch_size: u64,
    },
}

impl IdxReader {
    pub fn open(
        path: &str,
        is_idx: bool,
        w: i32,
        k: i32,
        bucket_bits: i16,
        flag: IdxFlags,
        mini_batch_size: i64,
        batch_size: u64,
    ) -> io::Result<Self> {
        let inner = if is_idx {
            IdxReaderInner::Index(BufReader::new(File::open(path)?))
        } else {
            IdxReaderInner::Sequence {
                fp: BseqFile::open(path)?,
                w,
                k,
                bucket_bits,
                flag,
                mini_batch_size,
                batch_size,
            }
        };
        Ok(Self {
            inner,
            next_part: 0,
        })
    }

    /// Apply strict FASTQ quality checking to sequence inputs only.
    pub fn set_strict_fastq(&mut self, strict: bool) {
        if let IdxReaderInner::Sequence { fp, .. } = &mut self.inner {
            fp.set_strict_fastq(strict);
        }
    }

    pub fn read_next(&mut self) -> io::Result<Option<MmIdx>> {
        let mut mi = match &mut self.inner {
            IdxReaderInner::Index(reader) => idx_io::idx_load_buf(reader)?,
            IdxReaderInner::Sequence {
                fp,
                w,
                k,
                bucket_bits,
                flag,
                mini_batch_size,
                batch_size,
            } => MmIdx::build_next_from_bseq(
                fp,
                *w,
                *k,
                *bucket_bits,
                *flag,
                *mini_batch_size,
                *batch_size,
            )?,
        };
        if let Some(mi) = &mut mi {
            mi.index_part = self.next_part;
            self.next_part += 1;
        }
        Ok(mi)
    }

    pub fn is_eof(&mut self) -> io::Result<bool> {
        match &mut self.inner {
            IdxReaderInner::Index(reader) => Ok(reader.fill_buf()?.is_empty()),
            IdxReaderInner::Sequence { fp, .. } => Ok(fp.is_eof()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::io::idx_dump;
    use std::io::Write;

    #[test]
    fn test_idx_reader_loads_concatenated_index_parts() {
        let mi1 = MmIdx::build_from_str(5, 10, false, 10, &[b"ACGTACGT" as &[u8]], Some(&["r1"]))
            .unwrap();
        let mi2 = MmIdx::build_from_str(5, 10, false, 10, &[b"TGCATGCA" as &[u8]], Some(&["r2"]))
            .unwrap();
        let mut file = tempfile::NamedTempFile::new().unwrap();
        idx_dump(&mut file, &mi1).unwrap();
        idx_dump(&mut file, &mi2).unwrap();
        file.flush().unwrap();

        let mut reader = IdxReader::open(
            file.path().to_str().unwrap(),
            true,
            10,
            5,
            14,
            IdxFlags::empty(),
            500_000_000,
            u64::MAX,
        )
        .unwrap();
        let part1 = reader.read_next().unwrap().unwrap();
        let part2 = reader.read_next().unwrap().unwrap();
        assert!(reader.read_next().unwrap().is_none());
        assert_eq!(part1.seqs[0].name, "r1");
        assert_eq!(part2.seqs[0].name, "r2");
        assert_eq!(part1.index_part, 0);
        assert_eq!(part2.index_part, 1);
    }
}
