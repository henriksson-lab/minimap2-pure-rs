use minimap2::align::try_align_skeleton;
use minimap2::aligner::Aligner;
use minimap2::flags::{IdxFlags, MapFlags};
use minimap2::index::MmIdx;
use minimap2::map::{map_frag_queries, try_map_frag_queries, try_map_query, CheckedMapper};
use minimap2::options::{mapopt_update, MapOpt};
use minimap2::types::{AlignReg, Mm128, MM_MAX_SEG};

const QUERY: &[u8] = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";

fn fixture() -> Aligner {
    let idx = MmIdx::build_from_str(3, 5, false, 2, &[QUERY], None).unwrap();
    let mut map_opt = MapOpt::default();
    mapopt_update(&mut map_opt, &idx);
    Aligner { idx, map_opt }
}

#[test]
fn constructor_checks_dimensions_before_arithmetic() {
    let flags = IdxFlags::empty();
    for (w, k, b) in [
        (0, 5, 0),
        (256, 5, 0),
        (1, i32::MAX, 0),
        (1, 5, -1),
        (1, 28, 56),
        (1, 15, i32::MAX),
    ] {
        assert!(MmIdx::try_new(w, k, b, flags).is_err());
    }
    let legacy = MmIdx::new(0, 1, 31, flags);
    assert_eq!(
        (legacy.w, legacy.bucket_bits, legacy.buckets.len()),
        (1, 2, 4)
    );
    assert_eq!(MmIdx::try_new(1, 1, 0, flags).unwrap().buckets.len(), 1);
    assert_eq!(MmIdx::new(256, 1, 0, flags).w, 256);
    assert_eq!(MmIdx::try_new(1, 1, 30, flags).unwrap().bucket_bits, 2);
}

#[test]
fn checked_mapping_matches_trusted_calls() {
    let a = fixture();
    let hits = a.try_map(QUERY).unwrap();
    assert!(!hits.is_empty());
    assert_eq!(hits.len(), a.map(QUERY).len());
    let checked = a.checked_mapper().unwrap();
    let named = checked.try_map_named("q", QUERY).unwrap();
    assert_eq!(
        a.format_paf("q", QUERY, &named),
        a.format_paf("q", QUERY, &a.map_named("q", QUERY))
    );
    let seqs: &[&[u8]] = &[b"", QUERY];
    let fragment = checked.try_map_frag_queries("q", seqs).unwrap();
    let expected = map_frag_queries(&a.idx, &a.map_opt, "q", seqs);
    assert_eq!(fragment.len(), expected.len());
    assert_eq!(fragment[1].regs.len(), expected[1].regs.len());
    let mut opt = a.map_opt.clone();
    opt.flag |= MapFlags::QSTRAND;
    assert!(matches!(
        try_map_frag_queries(&a.idx, &opt, "q", &[QUERY, QUERY]),
        Err(minimap2::map::MapError::Query(_))
    ));
}

#[test]
fn checked_mapping_accepts_preset_scores() {
    for name in [
        "sr",
        "splice",
        "splice:hq",
        "splice:sr",
        "asm5",
        "asm10",
        "asm20",
        "map-ont",
        "map-pb",
        "map-iclr",
        "map-hifi",
        "ava-ont",
        "ava-pb",
        "lr:hq",
    ] {
        let (io, opt) = minimap2::prelude::preset(name).unwrap();
        let mi = MmIdx::try_new(io.w.into(), io.k.into(), 0, io.flag).unwrap();
        CheckedMapper::new(&mi, &opt).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

#[test]
fn checked_mapping_rejects_invalid_public_fields() {
    let mut a = fixture();
    for change in [
        (|mi: &mut MmIdx| mi.w = 0) as fn(&mut MmIdx),
        |mi| mi.k = i32::MAX,
        |mi| mi.bucket_bits = -1,
        |mi| mi.buckets.clear(),
        |mi| mi.seqs[0].offset = u64::MAX,
        |mi| mi.seqs[0].len = u32::MAX,
        |mi| mi.packed_seq.clear(),
        |mi| mi.packed_seq[0] |= 15,
        |mi| mi.buckets[0].p.push(1 << 32),
        |mi| {
            mi.buckets[0].h.get_or_insert_default().insert(1, 1 << 32);
        },
        |mi| {
            mi.buckets[0].h.get_or_insert_default().insert(2, u64::MAX);
        },
    ] {
        let mut bad = fixture();
        change(&mut bad.idx);
        assert!(bad.try_map_named("q", QUERY).is_err());
    }
    for change in [
        (|o: &mut MapOpt| o.a = i32::MAX) as fn(&mut MapOpt),
        |o| o.e = 0,
        |o| {
            o.flag |= MapFlags::SPLICE;
            o.q2 = o.q;
            o.e2 = o.e;
        },
        |o| o.min_chain_score = i32::MAX,
        |o| o.transition = 128,
        |o| o.max_gap_ref = i32::MAX,
        |o| o.zdrop = i32::MAX,
        |o| o.chain_gap_scale = f32::NAN,
    ] {
        let mut opt = a.map_opt.clone();
        change(&mut opt);
        assert!(try_map_query(&a.idx, &opt, "", QUERY).is_err());
    }
    let opt = MapOpt {
        sdust_thres: i32::MAX,
        ..a.map_opt.clone()
    };
    assert!(try_map_query(&a.idx, &opt, "", QUERY).is_ok());
    a.map_opt.flag |= MapFlags::CIGAR;
    a.idx.flag |= IdxFlags::NO_SEQ;
    assert!(a.try_map(QUERY).is_err());
}

#[test]
fn fragment_limits_precede_narrowing_or_sketching() {
    let a = fixture();
    let map = |seqs: &[&[u8]]| try_map_frag_queries(&a.idx, &a.map_opt, "", seqs);
    assert_eq!(
        map(&[b"".as_slice(); MM_MAX_SEG]).unwrap().len(),
        MM_MAX_SEG
    );
    assert!(map(&[b"".as_slice(); MM_MAX_SEG + 1]).is_err());
    // Reuse one slice to exercise a sum over i32::MAX without allocating 2 GiB.
    let segment = vec![0u8; i32::MAX as usize / MM_MAX_SEG + 1];
    assert!(map(&[segment.as_slice(); MM_MAX_SEG]).is_err());
}

#[test]
fn skeleton_validation_is_atomic() {
    let a = fixture();
    let anchor = |end: u64| Mm128::new(end, (5 << 32) | end);
    let reg = AlignReg {
        as_: 1,
        cnt: 1,
        qe: 5,
        re: 5,
        ..Default::default()
    };
    let second = AlignReg {
        as_: 2,
        qs: 5,
        qe: 10,
        rs: 5,
        re: 10,
        ..reg.clone()
    };
    let run = |regs: &mut Vec<AlignReg>, anchors: &mut [Mm128]| {
        try_align_skeleton(&a.map_opt, &a.idx, 10, &QUERY[..10], regs, anchors)
    };
    for change in [
        (|r: &mut AlignReg| r.as_ = -1) as fn(&mut AlignReg),
        |r| r.as_ = 1,
        |r| r.cnt = -1,
        |r| r.cnt = i32::MAX,
        |r| r.rid = 1,
        |r| r.qe = 11,
        |r| r.qs = 3,
        |r| r.re = 3,
        |r| r.rev = true,
    ] {
        let mut regs = vec![reg.clone(), second.clone()];
        change(&mut regs[1]);
        let mut anchors = [Mm128::default(), anchor(4), anchor(9)];
        let before = anchors;
        assert!(run(&mut regs, &mut anchors).is_err());
        assert_eq!(regs.len(), 2);
        assert_eq!(regs[0].as_, 1);
        assert_eq!(anchors, before);
    }
    let mut regs = vec![reg, second];
    let mut anchors = [Mm128::default(), anchor(4), anchor(9)];
    for invalid in [
        Mm128::new(9, 9),
        Mm128::new(1 << 32 | 9, 5 << 32 | 9),
        anchor(11),
    ] {
        anchors[2] = invalid;
        let before = anchors;
        assert!(run(&mut regs, &mut anchors).is_err());
        assert_eq!(anchors, before);
    }
    anchors[2] = anchor(9);
    run(&mut regs, &mut anchors).unwrap();
    assert_eq!(anchors[0], anchor(4));
}
