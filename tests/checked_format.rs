use minimap2::aligner::Aligner;
use minimap2::flags::{IdxFlags, MapFlags};
use minimap2::format::{paf, sam, validate_record, FormatError};
use minimap2::index::MmIdx;
use minimap2::map::MapResult;
use minimap2::types::{AlignExtra, AlignReg, Cigar, IdxSeq};

fn fixture() -> (Aligner, AlignReg) {
    let mut idx = MmIdx::new(1, 1, 1, IdxFlags::empty());
    idx.seqs.push(IdxSeq {
        name: "ref".into(),
        len: 8,
        offset: 0,
        is_alt: false,
    });
    idx.packed_seq.push(0);
    let mut aligner = Aligner {
        idx,
        map_opt: Default::default(),
    };
    aligner.map_opt.flag = MapFlags::OUT_CG;
    let r = AlignReg {
        qs: 1,
        qe: 4,
        rs: 1,
        re: 5,
        rid: 0,
        id: 0,
        parent: 0,
        rev: true,
        mlen: 2,
        blen: 4,
        extra: Some(Box::new(AlignExtra {
            cigar: Cigar(vec![16, 17, 18, 19, 16]), // 1M1I1D1N1M
            ..Default::default()
        })),
        ..Default::default()
    };
    (aligner, r)
}

#[test]
fn checked_output_matches_legacy() {
    let (a, r) = fixture();
    assert_eq!(a.try_seq_name(0), Some(a.seq_name(0)));
    assert_eq!(a.try_seq_len(0), Some(a.seq_len(0)));
    assert_eq!(a.try_seq_name(1), None);
    assert_eq!(a.try_seq_len(usize::MAX), None);
    let mi = &a.idx;
    let flag = MapFlags::OUT_CG | MapFlags::QSTRAND;
    assert_eq!(
        paf::try_write_paf(mi, "q", 5, Some(&r), flag, -1, 0, 0, None).unwrap(),
        paf::write_paf(mi, "q", 5, Some(&r), flag, -1, 0, 0, None)
    );
    let flag = MapFlags::COPY_COMMENT | MapFlags::OUT_MD;
    let (q, qual, rec, comment) = (b"NNNNN", b"12345", Some(&r), Some("note"));
    let line =
        sam::try_write_sam_record_with_comment(mi, "q", q, qual, rec, 0, &[], flag, -1, comment);
    assert_eq!(
        line.unwrap(),
        sam::write_sam_record_with_comment(mi, "q", q, qual, rec, 0, &[], flag, -1, comment)
    );
    let mut result = MapResult {
        regs: vec![r.clone(), r],
        rep_len: -1,
        frag_gap: 0,
    };
    assert_eq!(
        a.try_format_paf("q", b"NNNNN", &result).unwrap(),
        a.format_paf("q", b"NNNNN", &result)
    );
    result.regs[1].rid = -1;
    assert_eq!(
        a.try_format_paf("q", b"NNNNN", &result),
        Err(FormatError::ReferenceId(-1))
    );
}

#[test]
fn reject_bad_spans_and_cigar_before_writing() {
    let (a, mut r) = fixture();
    let check = |r: &AlignReg| validate_record(&a.idx, r, 5, MapFlags::empty());
    for (start, end) in [(-1, 4), (2, 1), (1, 6), (1, i32::MIN)] {
        assert_eq!(
            check(&AlignReg {
                qs: start,
                qe: end,
                ..r.clone()
            }),
            Err(FormatError::QuerySpan)
        );
    }
    for (start, end) in [(-1, 4), (2, 1), (1, 9), (i32::MAX, i32::MAX)] {
        assert_eq!(
            check(&AlignReg {
                rs: start,
                re: end,
                ..r.clone()
            }),
            Err(FormatError::ReferenceSpan)
        );
    }
    for word in [0, 16 | 15, 16 | 4, 32, 0xfffffff0] {
        r.extra.as_mut().unwrap().cigar.0[0] = word;
        assert_eq!(check(&r), Err(FormatError::Cigar));
    }
    r.extra.as_mut().unwrap().cigar.0[0] = 16;
    r.extra.as_mut().unwrap().n_ambi = u32::MAX;
    assert_eq!(check(&r), Err(FormatError::Counts));
}

#[test]
fn reject_bad_secondary_record_and_missing_tag_data() {
    let (mut a, r) = fixture();
    let regs = [
        r.clone(),
        AlignReg {
            rid: 1,
            ..r.clone()
        },
    ];
    let flags = MapFlags::empty();
    assert_eq!(
        sam::try_write_sam_record(&a.idx, "q", b"A\tA", b"", None, 0, &[], flags, -1),
        Err(FormatError::Query)
    );
    assert_eq!(
        sam::try_write_sam_record(
            &a.idx,
            "q",
            b"NNNNN",
            b"",
            Some(&regs[0]),
            2,
            &regs,
            flags,
            -1
        ),
        Err(FormatError::ReferenceId(1))
    );
    a.idx.packed_seq.clear();
    assert!(validate_record(&a.idx, &r, 5, flags).is_ok());
    assert_eq!(
        validate_record(&a.idx, &r, 5, MapFlags::OUT_DS),
        Err(FormatError::ReferenceBases)
    );
}

#[test]
fn reject_bad_unmapped_inputs() {
    let (a, _) = fixture();
    let mi = &a.idx;
    let flag = MapFlags::FRAG_MODE;
    assert_eq!(
        paf::try_write_paf(mi, "q", 1, None, flag, -1, 2, i32::MAX, None),
        Err(FormatError::Segment)
    );
    let write =
        |q: &[u8], qual: &[u8]| sam::try_write_sam_record(mi, "q", q, qual, None, 0, &[], flag, -1);
    assert_eq!(write(b"\xff", b""), Err(FormatError::Query));
    assert_eq!(write(b"N", b"\xff"), Err(FormatError::Quality));
    assert_eq!(write(b"N", b"01"), Err(FormatError::Quality));
    assert!(write(b"N", b"").is_ok());
    assert_eq!(
        paf::try_write_paf(mi, "q\tname", 1, None, flag, -1, 0, 0, None),
        Err(FormatError::Name)
    );
    assert_eq!(
        sam::try_write_sam_record(mi, "q\nname", b"N", b"", None, 0, &[], flag, -1),
        Err(FormatError::Name)
    );

    // Even the unchecked entry point has to preserve Rust's String invariant.
    let legacy = sam::write_sam_record(mi, "q", b"\xff", b"", None, 0, &[], flag, -1);
    assert!(legacy.contains(char::REPLACEMENT_CHARACTER));
}
