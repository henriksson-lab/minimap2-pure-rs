use crate::flags::MapFlags;
use crate::index::{self, MmIdx};
use crate::options::{self, IdxOpt, MapOpt};
use crate::pipeline;
use crate::types::MM_VERSION;
use clap::Parser;

#[derive(Parser)]
#[command(
    name = "minimap2-pure-rs",
    version = MM_VERSION,
    about = "Pure Rust minimap2 sequence aligner"
)]
struct Cli {
    /// Reference FASTA/index file
    target: String,

    /// Query FASTA/FASTQ file(s)
    query: Vec<String>,

    /// Preset (map-ont, map-pb, map-hifi, sr, splice, asm5, asm10, asm20, ava-ont, ava-pb)
    #[arg(short = 'x', long = "preset")]
    preset: Option<String>,

    /// k-mer size
    #[arg(short = 'k')]
    kmer: Option<String>,

    /// Minimizer window size
    #[arg(short = 'w')]
    window: Option<String>,

    /// Number of threads
    #[arg(short = 't', long = "threads", default_value_t = 3)]
    threads: usize,

    /// Use two I/O threads during mapping
    #[arg(short = '2')]
    two_io_threads: bool,

    /// Output SAM
    #[arg(short = 'a', long = "sam")]
    sam: bool,

    /// Deprecated alias for --cs=long
    #[arg(short = 'S')]
    deprecated_long_cs: bool,

    /// Output CIGAR in PAF
    #[arg(short = 'c')]
    cigar: bool,

    /// Output cs tag
    #[arg(long = "cs", value_name = "STR", num_args = 0..=1, require_equals = true, default_missing_value = "short")]
    cs: Option<String>,

    /// Output MD tag
    #[arg(long = "MD")]
    md: bool,

    /// Output ds tag
    #[arg(long = "ds")]
    ds: bool,

    /// Output to FILE instead of stdout
    #[arg(short = 'o', value_name = "FILE")]
    output: Option<String>,

    /// Matching score
    #[arg(short = 'A')]
    match_score: Option<String>,

    /// Mismatch penalty
    #[arg(short = 'B')]
    mismatch: Option<String>,

    /// Filter out top FLOAT fraction, or minimizers occurring more than INT times
    #[arg(short = 'f', value_name = "FLOAT[,INT]")]
    mid_occ: Option<String>,

    /// Gap open penalty
    #[arg(short = 'O', value_name = "INT[,INT]")]
    gap_open: Option<String>,

    /// Gap extension penalty
    #[arg(short = 'E', value_name = "INT[,INT]")]
    gap_ext: Option<String>,

    /// Bandwidth
    #[arg(short = 'r', value_name = "INT[,INT]")]
    bandwidth: Option<String>,

    /// Top N secondary alignments
    #[arg(short = 'N')]
    best_n: Option<String>,

    /// Don't output secondary alignments
    #[arg(long = "secondary", value_name = "yes|no")]
    secondary: Option<String>,

    /// Min peak DP alignment score
    #[arg(short = 's', long = "min-dp-score")]
    min_dp_score: Option<String>,

    /// Z-drop score [,inversion Z-drop]
    #[arg(short = 'z', value_name = "INT[,INT]")]
    zdrop: Option<String>,

    /// Stop chain elongation if no minimizers in NUM bp
    #[arg(short = 'g', value_name = "NUM")]
    max_gap: Option<String>,

    /// Max fragment length
    #[arg(short = 'F', value_name = "NUM")]
    max_frag_len: Option<String>,

    /// Enable fragment mode for adjacent reads with the same name
    #[arg(long = "frag", value_name = "yes|no|y|n")]
    frag: Option<String>,

    /// Pairing mode: no, weak, or strong
    #[arg(long = "pairing", value_name = "STR")]
    pairing: Option<String>,

    /// Min number of minimizers on a chain
    #[arg(short = 'n', long = "min-count")]
    min_cnt: Option<String>,

    /// Min chaining score
    #[arg(short = 'm', long = "min-chain-score")]
    min_chain_score: Option<String>,

    /// Min secondary-to-primary score ratio
    #[arg(short = 'p')]
    pri_ratio: Option<String>,

    /// Skip self and dual mappings (all-vs-all mode)
    #[arg(short = 'X')]
    skip_self: bool,

    /// Ignore exact self-overlaps
    #[arg(short = 'D', long = "no-self")]
    no_self: bool,

    /// Suppress PAF output for unmapped
    #[arg(long = "paf-no-hit")]
    paf_no_hit: bool,

    /// Dump index to file
    #[arg(short = 'd', value_name = "FILE")]
    dump_index: Option<String>,

    /// Soft clipping
    #[arg(short = 'Y')]
    softclip: bool,

    /// Long CIGAR in CG tag for BAM compatibility
    #[arg(short = 'L')]
    long_cigar: bool,

    /// Use =/X instead of M in CIGAR
    #[arg(long = "eqx")]
    eqx: bool,

    /// Only map to forward strand
    #[arg(long = "for-only")]
    for_only: bool,

    /// Only map to reverse strand
    #[arg(long = "rev-only")]
    rev_only: bool,

    /// Preserve query-strand coordinates for reverse-strand PAF output
    #[arg(long = "qstrand")]
    qstrand: bool,

    /// Output all chains (no primary/secondary selection)
    #[arg(short = 'P', long = "all-chain")]
    all_chains: bool,

    /// Copy FASTA/FASTQ comments to output
    #[arg(short = 'y', long = "copy-comment")]
    copy_comment: bool,

    /// Do not output base qualities in SAM
    #[arg(short = 'Q')]
    no_qual: bool,

    /// Only output SAM records with hits
    #[arg(long = "sam-hit-only")]
    sam_hit_only: bool,

    /// Output SEQ/QUAL for secondary alignments with hard clipping
    #[arg(long = "secondary-seq")]
    secondary_seq: bool,

    /// HPC mode (homopolymer compression)
    #[arg(short = 'H')]
    hpc: bool,

    /// Build an index without target sequences
    #[arg(long = "idx-no-seq")]
    idx_no_seq: bool,

    /// Splice junction BED12 file
    #[arg(long = "junc-bed", value_name = "FILE")]
    junc_bed: Option<String>,

    /// Junction BED12 file used for jump-based splice rescue
    #[arg(short = 'j', value_name = "FILE")]
    jump_bed: Option<String>,

    /// Junctions extracted from pass-1 alignment for jump rescue
    #[arg(long = "pass1", value_name = "FILE")]
    pass1_bed: Option<String>,

    /// Write splice junctions extracted from spliced alignments
    #[arg(long = "write-junc")]
    write_junc: bool,

    /// Split index prefix for large genomes (multi-pass mapping)
    #[arg(long = "split-prefix", value_name = "PREFIX")]
    split_prefix: Option<String>,

    /// SDUST threshold (0 to disable)
    #[arg(short = 'T', long = "sdust-thres")]
    sdust_thres: Option<String>,

    /// Read group line
    #[arg(short = 'R', value_name = "STR")]
    rg: Option<String>,

    /// Splice junction score bonus
    #[arg(long = "junc-bonus")]
    junc_bonus: Option<String>,

    /// Splice junction penalty
    #[arg(long = "junc-pen")]
    junc_pen: Option<String>,

    /// Splice model: 0 for old, 1 for new
    #[arg(short = 'J')]
    splice_model: Option<String>,

    /// Splice strand: f, r, b, or n
    #[arg(short = 'u', long = "splice-strand", value_name = "CHAR")]
    splice_strand: Option<String>,

    /// ALT contig score drop fraction
    #[arg(long = "alt-drop")]
    alt_drop: Option<String>,

    /// First-level hash table size
    #[arg(long = "bucket-bits", value_name = "INT")]
    bucket_bits: Option<String>,

    /// Minimap hash seed
    #[arg(long = "seed", value_name = "INT")]
    seed: Option<String>,

    /// Max chain skip
    #[arg(long = "max-chain-skip", value_name = "INT")]
    max_chain_skip: Option<String>,

    /// Max chain iterations
    #[arg(long = "max-chain-iter", value_name = "INT")]
    max_chain_iter: Option<String>,

    /// Minimum DP extension length
    #[arg(long = "min-dp-len", value_name = "INT")]
    min_dp_len: Option<String>,

    /// Enable splice mode
    #[arg(long = "splice")]
    splice: bool,

    /// Short-read mode: dna, rna, or no
    #[arg(long = "sr", value_name = "STR", num_args = 0..=1, require_equals = true, default_missing_value = "dna")]
    sr: Option<String>,

    /// Non-canonical splice site penalty
    #[arg(short = 'C', long = "cost-non-gt-ag", value_name = "INT")]
    noncan: Option<String>,

    /// Disable long join
    #[arg(long = "no-long-join")]
    no_long_join: bool,

    /// End bonus
    #[arg(long = "end-bonus", value_name = "INT")]
    end_bonus: Option<String>,

    /// End seed penalty
    #[arg(long = "end-seed-pen", value_name = "INT")]
    end_seed_pen: Option<String>,

    /// Deprecated alias for --pairing=no
    #[arg(long = "no-pairing")]
    no_pairing: bool,

    /// Splice flank preference
    #[arg(long = "splice-flank", value_name = "yes|no|y|n")]
    splice_flank: Option<String>,

    /// Heap sort anchors
    #[arg(long = "heap-sort", value_name = "yes|no|y|n")]
    heap_sort: Option<String>,

    /// Dual mapping
    #[arg(long = "dual", value_name = "yes|no|y|n")]
    dual: Option<String>,

    /// Maximum clip ratio
    #[arg(long = "max-clip-ratio", value_name = "FLOAT")]
    max_clip_ratio: Option<String>,

    /// Minimum minimizer occurrence floor
    #[arg(long = "min-occ-floor", value_name = "INT")]
    min_occ_floor: Option<String>,

    /// Ambiguous-base score
    #[arg(long = "score-N", value_name = "INT")]
    score_n: Option<String>,

    /// Disable end filtering
    #[arg(long = "no-end-flt")]
    no_end_flt: bool,

    /// Hard mask level
    #[arg(long = "hard-mask-level")]
    hard_mask_level: bool,

    /// Cap SW memory
    #[arg(long = "cap-sw-mem", alias = "cap-sw-mat", value_name = "NUM")]
    cap_sw_mem: Option<String>,

    /// Cap kalloc memory
    #[arg(long = "cap-kalloc", value_name = "NUM")]
    cap_kalloc: Option<String>,

    /// Maximum query length
    #[arg(long = "max-qlen", value_name = "NUM")]
    max_qlen: Option<String>,

    /// Chaining gap scale
    #[arg(long = "chain-gap-scale", value_name = "FLOAT")]
    chain_gap_scale: Option<String>,

    /// Mask length
    #[arg(long = "mask-len", value_name = "NUM")]
    mask_len: Option<String>,

    /// RMQ chaining
    #[arg(long = "rmq", value_name = "yes|no|y|n", num_args = 0..=1, require_equals = true, default_missing_value = "yes")]
    rmq: Option<String>,

    /// Query occurrence fraction
    #[arg(long = "q-occ-frac", value_name = "FLOAT")]
    q_occ_frac: Option<String>,

    /// Chaining skip scale
    #[arg(long = "chain-skip-scale", value_name = "FLOAT")]
    chain_skip_scale: Option<String>,

    /// Do not hash query name into minimizer hash
    #[arg(long = "no-hash-name")]
    no_hash_name: bool,

    /// RMQ inner distance
    #[arg(long = "rmq-inner", value_name = "NUM")]
    rmq_inner: Option<String>,

    /// Minimum jump match length
    #[arg(long = "jump-min-match", value_name = "NUM")]
    jump_min_match: Option<String>,

    /// ALT contig name list
    #[arg(long = "alt", value_name = "FILE")]
    alt: Option<String>,

    /// Max intron length (for splice)
    #[arg(short = 'G', long = "max-intron-len", value_name = "NUM")]
    max_intron: Option<String>,

    /// Split index for every NUM input bases
    #[arg(short = 'I', value_name = "NUM")]
    batch_size: Option<String>,

    /// Mini-batch size for mapping (in bases)
    #[arg(short = 'K', long = "mb-size", value_name = "NUM")]
    mini_batch: Option<String>,

    /// Maximum number of secondary alignments to output
    #[arg(long = "max-occ", default_value_t = 0)]
    max_occ: i32,

    /// Transition mismatch penalty
    #[arg(short = 'b')]
    transition: Option<String>,

    /// Mask level
    #[arg(short = 'M', long = "mask-level")]
    mask_level: Option<String>,

    /// Occurrence distance
    #[arg(short = 'e', value_name = "NUM")]
    occ_dist: Option<String>,

    /// Minimum and maximum minimizer occurrence
    #[arg(short = 'U', value_name = "INT[,INT]")]
    mid_occ_bounds: Option<String>,
}

/// Check that the CPU supports the instruction set this binary was compiled for.
/// With `-C target-cpu=native`, the compiler may emit AVX2/AVX-512 instructions
/// in non-SIMD code. Without this check, the binary would SIGILL on older CPUs.
fn check_cpu_features() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let mut missing = Vec::new();
        // Check features that target-cpu=native may have enabled.
        // These are the common ones for Skylake+ (the build machine).
        if cfg!(target_feature = "avx2") && !is_x86_feature_detected!("avx2") {
            missing.push("AVX2");
        }
        if cfg!(target_feature = "avx") && !is_x86_feature_detected!("avx") {
            missing.push("AVX");
        }
        if cfg!(target_feature = "sse4.2") && !is_x86_feature_detected!("sse4.2") {
            missing.push("SSE4.2");
        }
        if cfg!(target_feature = "sse4.1") && !is_x86_feature_detected!("sse4.1") {
            missing.push("SSE4.1");
        }
        if cfg!(target_feature = "bmi2") && !is_x86_feature_detected!("bmi2") {
            missing.push("BMI2");
        }
        if cfg!(target_feature = "fma") && !is_x86_feature_detected!("fma") {
            missing.push("FMA");
        }
        if !missing.is_empty() {
            eprintln!(
                "ERROR: This binary was compiled for a CPU with {} support,",
                missing.join(", ")
            );
            eprintln!("but this CPU does not support: {}", missing.join(", "));
            eprintln!();
            eprintln!("Rebuild without -C target-cpu=native for a portable binary:");
            eprintln!("  Remove .cargo/config.toml or set rustflags = []");
            eprintln!("  Then: cargo build --release");
            return false;
        }
    }
    true
}

/// Run the command-line interface using the provided argv-style iterator and
/// return an exit code (0 for success, help or version, 1 for runtime
/// errors, 2 for invalid arguments).
///
/// # Parameters
/// * `args_in` - the program arguments (including `argv[0]`), each convertible to `OsString`
pub fn run_cli_from<I, T>(args_in: I) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    if !check_cpu_features() {
        return 1;
    }
    let _ = env_logger::try_init();
    let t_start = std::time::Instant::now();
    let argv: Vec<std::ffi::OsString> = args_in.into_iter().map(Into::into).collect();
    let args: Vec<String> = argv
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    let cli = match Cli::try_parse_from(argv) {
        Ok(cli) => cli,
        Err(err) => {
            let _ = err.print();
            return err.exit_code();
        }
    };

    // Initialize options
    let mut io = IdxOpt::default();
    let mut mo = MapOpt::default();

    // Apply preset first
    if let Err(e) = options::set_opt(cli.preset.as_deref(), &mut io, &mut mo) {
        eprintln!("[ERROR] unknown preset: {}", e);
        return 1;
    }

    let old_best_n = mo.best_n;
    let order_state = OrderSensitiveState::from_map_opt(&mo);
    if let Err(e) = apply_cli_options(&cli, &mut io, &mut mo, &args, order_state) {
        eprintln!("[ERROR] {}", e);
        return 1;
    }

    // Validate options
    if let Err(e) = options::check_opt(&io, &mo) {
        eprintln!("[ERROR] {}", e);
        return 1;
    }
    apply_post_check_options(old_best_n, &mut mo);
    if let Err(e) = validate_query_files(&cli, &mo) {
        eprintln!("[ERROR] {}", e);
        return 1;
    }

    if let Some(ref rg) = cli.rg {
        if let Err(e) = crate::format::sam::validate_rg_line(rg) {
            eprintln!("[ERROR] {}", e);
            return 1;
        }
    }

    // Upstream opens -o while parsing options, before index construction or -d.
    #[cfg(unix)]
    if let Some(ref path) = cli.output {
        if !should_redirect_output(path) {
            // Upstream treats "-o -" as the default stdout destination.
        } else {
            use std::os::unix::io::AsRawFd;
            let file = match std::fs::File::create(path) {
                Ok(file) => file,
                Err(e) => {
                    eprintln!("[ERROR] failed to create output file {}: {}", path, e);
                    return 1;
                }
            };
            if unsafe { libc_dup2(file.as_raw_fd(), 1) } < 0 {
                eprintln!(
                    "[ERROR] failed to redirect output to {}: {}",
                    path,
                    std::io::Error::last_os_error()
                );
                return 1;
            }
        }
    }

    // Build or load index
    let is_idx = index::io::is_idx_file(&cli.target).unwrap_or(false);
    if no_query_requires_dump_or_index(&cli, is_idx) {
        eprintln!("[ERROR] missing query file; use -d to build an index");
        return 1;
    }

    if cli.query.is_empty() && cli.dump_index.is_some() {
        return dump_all_index_parts(&cli, &io);
    }

    if use_disk_split_prefix_for_single_query(&cli, &mo) {
        return run_single_file_split_prefix_streaming(&cli, &io, &mo, is_idx, &args);
    }
    if can_stream_plain_mapping(&cli) {
        return run_plain_multi_part_mapping(&cli, &io, &mo, is_idx, &args);
    }

    let mut split_parts: Option<Vec<MmIdx>> = None;
    let mut mi = if is_idx {
        eprintln!("[M::main] loading index from {}", cli.target);
        match std::fs::File::open(&cli.target).and_then(|mut f| index::io::idx_load(&mut f)) {
            Ok(Some(mi)) => mi,
            Ok(None) => {
                eprintln!("[ERROR] failed to load index");
                return 1;
            }
            Err(e) => {
                eprintln!("[ERROR] failed to load index {}: {}", cli.target, e);
                return 1;
            }
        }
    } else {
        eprintln!(
            "[M::main] building index for {} (k={}, w={})",
            cli.target, io.k, io.w
        );
        if let Some(ref prefix) = cli.split_prefix {
            if let Ok(parts) = MmIdx::build_parts_from_file(
                &cli.target,
                io.w as i32,
                io.k as i32,
                io.bucket_bits,
                io.flag,
                io.batch_size,
            ) {
                for (part_idx, part) in parts.iter().enumerate() {
                    if let Err(e) = index::split::create_split_tmp(prefix, part_idx, part) {
                        eprintln!("[WARNING] failed to write split temp header: {}", e);
                        break;
                    }
                }
                let _ = index::split::remove_split_tmps(prefix, parts.len());
                split_parts = Some(parts);
            }
        }
        let build_batch_size = if cli.split_prefix.is_some() {
            u64::MAX
        } else {
            io.batch_size
        };
        match MmIdx::build_from_file(
            &cli.target,
            io.w as i32,
            io.k as i32,
            io.bucket_bits,
            io.flag,
            io.mini_batch_size,
            build_batch_size,
        ) {
            Ok(Some(mi)) => mi,
            Ok(None) => {
                eprintln!("[ERROR] failed to build index (empty file?)");
                return 1;
            }
            Err(e) => {
                eprintln!("[ERROR] failed to open {}: {}", cli.target, e);
                return 1;
            }
        }
    };
    if mi.flag.contains(crate::flags::IdxFlags::NO_SEQ) && output_needs_ref_seq(&mo) {
        eprintln!("[ERROR] the loaded index has no target sequence; CIGAR, SAM, cs or MD output is unavailable");
        return 1;
    }

    mi.stat();

    // Dump the upstream-compatible index before transient ALT/jump annotations are loaded.
    if let Some(ref out_path) = cli.dump_index {
        eprintln!("[M::main] writing index to {}", out_path);
        let mut f = match std::fs::File::create(out_path) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("[ERROR] failed to create index file {}: {}", out_path, e);
                return 1;
            }
        };
        if let Err(e) = index::io::idx_dump(&mut f, &mi) {
            eprintln!("[ERROR] failed to write index {}: {}", out_path, e);
            return 1;
        }
    }

    // Load junction annotations if provided
    if let Some(ref junc_path) = cli.junc_bed {
        match crate::junc::read_junc_bed(&mut mi, junc_path) {
            Ok(n) => eprintln!("[M::main] loaded {} junctions from {}", n, junc_path),
            Err(e) => eprintln!("[WARNING] failed to read junctions: {}", e),
        }
    }
    if let Some(ref jump_path) = cli.jump_bed {
        match crate::junc::read_jump_bed(&mut mi, jump_path, crate::junc::JUNC_ANNO, -1) {
            Ok(n) => eprintln!("[M::main] loaded {} jump edges from {}", n, jump_path),
            Err(e) => eprintln!("[WARNING] failed to read jump BED: {}", e),
        }
    }
    if let Some(ref pass1_path) = cli.pass1_bed {
        match crate::junc::read_jump_bed(&mut mi, pass1_path, crate::junc::JUNC_MISC, 5) {
            Ok(n) => eprintln!(
                "[M::main] loaded {} pass-1 jump edges from {}",
                n, pass1_path
            ),
            Err(e) => eprintln!("[WARNING] failed to read pass-1 jump BED: {}", e),
        }
    }

    if let Some(ref alt_path) = cli.alt {
        match mi.read_alt_file(alt_path) {
            Ok(n) => eprintln!("[M::main] found {} ALT contigs", n),
            Err(e) => eprintln!("[WARNING] failed to read ALT contigs: {}", e),
        }
    }

    if cli.split_prefix.is_some() {
        eprintln!(
            "[WARNING] --split-prefix uses Rust split-index merging for single-end, grouped fragment, and two-file paired-end mapping"
        );
    }

    // Map query files
    if cli.query.is_empty() {
        // No query files — index-only mode
        return 0;
    }

    // Update mapping options based on index
    options::mapopt_update(&mut mo, &mi);
    eprintln!(
        "[M::mapopt_update::{:.3}] mid_occ = {}",
        t_start.elapsed().as_secs_f64(),
        mo.mid_occ
    );
    let split_parts_ref = split_parts.as_deref();

    match query_dispatch(cli.query.len(), &mo) {
        QueryDispatch::MultiFileFragment => {
            eprintln!(
                "[M::main] mapping fragment files: {}",
                cli.query.join(" + ")
            );
            let result = if mo.flag.contains(MapFlags::OUT_SAM) {
                if let Some(parts) = split_parts_ref {
                    pipeline::map_files_frag_sam_split(
                        &mi,
                        parts,
                        &mo,
                        &cli.query,
                        cli.threads,
                        cli.rg.as_deref(),
                        &args,
                    )
                } else {
                    pipeline::map_files_frag_sam(
                        &mi,
                        &mo,
                        &cli.query,
                        cli.threads,
                        cli.rg.as_deref(),
                        &args,
                    )
                }
            } else if let Some(parts) = split_parts_ref {
                pipeline::map_files_frag_paf_split(&mi, parts, &mo, &cli.query, cli.threads)
            } else {
                pipeline::map_files_frag_paf(&mi, &mo, &cli.query, cli.threads)
            };
            if let Err(e) = result {
                eprintln!("[ERROR] fragment mapping failed: {}", e);
                return 1;
            }
        }
        QueryDispatch::FragmentGrouped => {
            for qpath in &cli.query {
                eprintln!("[M::main] mapping {}", qpath);
                let result = if mo.flag.contains(MapFlags::OUT_SAM) {
                    if let Some(parts) = split_parts_ref {
                        pipeline::map_file_frag_sam_split(
                            &mi,
                            parts,
                            &mo,
                            qpath,
                            cli.threads,
                            cli.rg.as_deref(),
                            &args,
                        )
                    } else {
                        pipeline::map_file_frag_sam(
                            &mi,
                            &mo,
                            qpath,
                            cli.threads,
                            cli.rg.as_deref(),
                            &args,
                        )
                    }
                } else if let Some(parts) = split_parts_ref {
                    pipeline::map_file_frag_paf_split(&mi, parts, &mo, qpath, cli.threads)
                } else {
                    pipeline::map_file_frag_paf(&mi, &mo, qpath, cli.threads)
                };
                if let Err(e) = result {
                    eprintln!("[ERROR] fragment mapping failed: {}", e);
                    return 1;
                }
            }
        }
        QueryDispatch::IndependentSingle => {
            for qpath in &cli.query {
                eprintln!("[M::main] mapping {}", qpath);
                let result = if mo.flag.contains(MapFlags::OUT_SAM) {
                    if let Some(parts) = split_parts_ref {
                        pipeline::map_file_sam_split(
                            &mi,
                            parts,
                            &mo,
                            qpath,
                            cli.threads,
                            cli.rg.as_deref(),
                            &args,
                        )
                    } else {
                        pipeline::map_file_sam(
                            &mi,
                            &mo,
                            qpath,
                            cli.threads,
                            cli.rg.as_deref(),
                            &args,
                        )
                    }
                } else {
                    if let Some(parts) = split_parts_ref {
                        pipeline::map_file_paf_split(&mi, parts, &mo, qpath, cli.threads)
                    } else {
                        pipeline::map_file_paf(&mi, &mo, qpath, cli.threads)
                    }
                };
                if let Err(e) = result {
                    eprintln!("[ERROR] mapping failed: {}", e);
                    return 1;
                }
            }
        }
    }
    eprintln!(
        "[M::worker_pipeline::{:.3}] mapping done",
        t_start.elapsed().as_secs_f64()
    );
    let elapsed = t_start.elapsed();
    eprintln!("[M::main] Version: {}, pairwise mapping", MM_VERSION);
    eprintln!("[M::main] CMD: {}", args.join(" "));
    eprintln!(
        "[M::main] Real time: {:.3} sec; Peak RSS: {:.3} GB",
        elapsed.as_secs_f64(),
        peak_rss_gb()
    );
    crate::align::report_align_profile();
    0
}

#[cfg(unix)]
unsafe fn libc_dup2(oldfd: i32, newfd: i32) -> i32 {
    extern "C" {
        fn dup2(oldfd: i32, newfd: i32) -> i32;
    }
    dup2(oldfd, newfd)
}

fn dump_all_index_parts(cli: &Cli, io: &IdxOpt) -> i32 {
    let is_idx = match index::io::is_idx_file(&cli.target) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[ERROR] failed to open {}: {}", cli.target, e);
            return 1;
        }
    };
    let Some(ref out_path) = cli.dump_index else {
        return 0;
    };
    let mut rdr = match index::reader::IdxReader::open(
        &cli.target,
        is_idx,
        io.w as i32,
        io.k as i32,
        io.bucket_bits,
        io.flag,
        io.mini_batch_size,
        io.batch_size,
    ) {
        Ok(rdr) => rdr,
        Err(e) => {
            eprintln!("[ERROR] failed to open {}: {}", cli.target, e);
            return 1;
        }
    };
    let mut out = match std::fs::File::create(out_path) {
        Ok(out) => out,
        Err(e) => {
            eprintln!("[ERROR] failed to create index file {}: {}", out_path, e);
            return 1;
        }
    };
    let mut n_parts = 0usize;
    loop {
        let mi = match rdr.read_next() {
            Ok(Some(mi)) => mi,
            Ok(None) => break,
            Err(e) => {
                eprintln!("[ERROR] failed to read index part: {}", e);
                return 1;
            }
        };
        if let Err(e) = index::io::idx_dump(&mut out, &mi) {
            eprintln!("[ERROR] failed to write index {}: {}", out_path, e);
            return 1;
        }
        n_parts += 1;
    }
    if n_parts == 0 {
        eprintln!("[ERROR] failed to build index (empty file?)");
        return 1;
    }
    0
}

fn use_disk_split_prefix_for_single_query(cli: &Cli, mo: &MapOpt) -> bool {
    cli.split_prefix.is_some() && cli.query.len() == 1 && !mo.flag.contains(MapFlags::FRAG_MODE)
}

fn can_stream_plain_mapping(cli: &Cli) -> bool {
    cli.split_prefix.is_none() && !cli.query.is_empty()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QueryDispatch {
    FragmentGrouped,
    MultiFileFragment,
    IndependentSingle,
}

fn query_dispatch(query_len: usize, mo: &MapOpt) -> QueryDispatch {
    if mo.flag.contains(MapFlags::FRAG_MODE) {
        if query_len > 1 {
            QueryDispatch::MultiFileFragment
        } else {
            QueryDispatch::FragmentGrouped
        }
    } else {
        QueryDispatch::IndependentSingle
    }
}

fn run_single_file_split_prefix_streaming(
    cli: &Cli,
    io: &IdxOpt,
    mo: &MapOpt,
    is_idx: bool,
    args: &[String],
) -> i32 {
    let Some(prefix) = cli.split_prefix.as_deref() else {
        return 1;
    };
    let mut rdr = match index::reader::IdxReader::open(
        &cli.target,
        is_idx,
        io.w as i32,
        io.k as i32,
        io.bucket_bits,
        io.flag,
        io.mini_batch_size,
        io.batch_size,
    ) {
        Ok(rdr) => rdr,
        Err(e) => {
            eprintln!("[ERROR] failed to open {}: {}", cli.target, e);
            return 1;
        }
    };

    let mut merged = MmIdx::new(io.w as i32, io.k as i32, io.bucket_bits as i32, io.flag);
    if let Some(ref out_path) = cli.dump_index {
        if let Err(e) = std::fs::File::create(out_path) {
            eprintln!("[ERROR] failed to create index file {}: {}", out_path, e);
            return 1;
        }
    }
    let mut n_parts = 0usize;
    loop {
        let mut mi = match rdr.read_next() {
            Ok(Some(mi)) => mi,
            Ok(None) => break,
            Err(e) => {
                eprintln!("[ERROR] failed to read index part: {}", e);
                let _ = index::split::remove_split_tmps(prefix, n_parts);
                return 1;
            }
        };
        if mi.flag.contains(crate::flags::IdxFlags::NO_SEQ) && output_needs_ref_seq(mo) {
            eprintln!("[ERROR] the loaded index has no target sequence; CIGAR, SAM, cs or MD output is unavailable");
            let _ = index::split::remove_split_tmps(prefix, n_parts);
            return 1;
        }
        if let Some(ref out_path) = cli.dump_index {
            let mut out = match std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(out_path)
            {
                Ok(out) => out,
                Err(e) => {
                    eprintln!("[ERROR] failed to create index file {}: {}", out_path, e);
                    let _ = index::split::remove_split_tmps(prefix, n_parts);
                    return 1;
                }
            };
            if let Err(e) = index::io::idx_dump(&mut out, &mi) {
                eprintln!("[ERROR] failed to write index {}: {}", out_path, e);
                let _ = index::split::remove_split_tmps(prefix, n_parts);
                return 1;
            }
        }
        apply_runtime_index_annotations(&mut mi, cli);
        append_split_part_metadata(&mut merged, &mi);
        if let Err(e) = index::split::create_split_tmp(prefix, n_parts, &mi).and_then(|_| {
            pipeline::write_split_single_part_records(
                prefix,
                n_parts,
                &mi,
                mo,
                &cli.query[0],
                cli.threads,
            )
        }) {
            eprintln!(
                "[ERROR] split-prefix mapping failed for part {}: {}",
                n_parts, e
            );
            let _ = index::split::remove_split_tmps(prefix, n_parts + 1);
            return 1;
        }
        n_parts += 1;
    }

    if n_parts == 0 {
        eprintln!("[ERROR] failed to build index (empty file?)");
        return 1;
    }
    let mut map_opt = mo.clone();
    options::mapopt_update(&mut map_opt, &merged);
    let ret = match pipeline::map_file_single_split_disk(
        &merged,
        prefix,
        n_parts,
        &map_opt,
        &cli.query[0],
        cli.threads,
        cli.rg.as_deref(),
        args,
    ) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("[ERROR] split-prefix merge failed: {}", e);
            1
        }
    };
    let _ = index::split::remove_split_tmps(prefix, n_parts);
    ret
}

fn append_split_part_metadata(merged: &mut MmIdx, part: &MmIdx) {
    let mut offset = merged
        .seqs
        .last()
        .map(|seq| seq.offset + seq.len as u64)
        .unwrap_or(0);
    for seq in &part.seqs {
        let mut seq = seq.clone();
        seq.offset = offset;
        offset += seq.len as u64;
        if seq.is_alt {
            merged.n_alt += 1;
        }
        merged.seqs.push(seq);
    }
    merged.k = part.k;
    merged.w = part.w;
    merged.bucket_bits = part.bucket_bits;
    merged.flag = part.flag;
}

fn run_plain_multi_part_mapping(
    cli: &Cli,
    io: &IdxOpt,
    mo: &MapOpt,
    is_idx: bool,
    args: &[String],
) -> i32 {
    let mut rdr = match index::reader::IdxReader::open(
        &cli.target,
        is_idx,
        io.w as i32,
        io.k as i32,
        io.bucket_bits,
        io.flag,
        io.mini_batch_size,
        io.batch_size,
    ) {
        Ok(rdr) => rdr,
        Err(e) => {
            eprintln!("[ERROR] failed to open {}: {}", cli.target, e);
            return 1;
        }
    };

    if let Some(ref out_path) = cli.dump_index {
        if let Err(e) = std::fs::File::create(out_path) {
            eprintln!("[ERROR] failed to create index file {}: {}", out_path, e);
            return 1;
        }
    }

    let mut first = match rdr.read_next() {
        Ok(Some(mi)) => mi,
        Ok(None) => {
            eprintln!("[ERROR] failed to build index (empty file?)");
            return 1;
        }
        Err(e) => {
            eprintln!("[ERROR] failed to read index part: {}", e);
            return 1;
        }
    };
    if first.flag.contains(crate::flags::IdxFlags::NO_SEQ) && output_needs_ref_seq(mo) {
        eprintln!("[ERROR] the loaded index has no target sequence; CIGAR, SAM, cs or MD output is unavailable");
        return 1;
    }
    if dump_streamed_index_part(cli, &first) != 0 {
        return 1;
    }
    let mut second = match rdr.read_next() {
        Ok(mi) => mi,
        Err(e) => {
            eprintln!("[ERROR] failed to read index part: {}", e);
            return 1;
        }
    };

    apply_runtime_index_annotations(&mut first, cli);
    let multi_part = second.is_some();
    if mo.flag.contains(MapFlags::OUT_SAM) {
        let header = if multi_part {
            crate::format::sam::write_sam_hdr_no_sq(cli.rg.as_deref(), args)
        } else {
            crate::format::sam::write_sam_hdr(&first, cli.rg.as_deref(), args)
        };
        println!("{}", header);
        let _ = std::io::Write::flush(&mut std::io::stdout());
        if multi_part {
            eprintln!("[WARNING] For a multi-part index, no @SQ lines will be outputted. Please use --split-prefix.");
        }
    }

    let mut n_parts = 0usize;
    if map_plain_part(&first, mo, cli) != 0 {
        return 1;
    }
    n_parts += 1;
    while let Some(mut mi) = second {
        if mi.flag.contains(crate::flags::IdxFlags::NO_SEQ) && output_needs_ref_seq(mo) {
            eprintln!("[ERROR] the loaded index has no target sequence; CIGAR, SAM, cs or MD output is unavailable");
            return 1;
        }
        if dump_streamed_index_part(cli, &mi) != 0 {
            return 1;
        }
        apply_runtime_index_annotations(&mut mi, cli);
        if map_plain_part(&mi, mo, cli) != 0 {
            return 1;
        }
        n_parts += 1;
        second = match rdr.read_next() {
            Ok(mi) => mi,
            Err(e) => {
                eprintln!("[ERROR] failed to read index part: {}", e);
                return 1;
            }
        };
    }
    if n_parts == 0 {
        eprintln!("[ERROR] failed to build index (empty file?)");
        return 1;
    }
    0
}

fn dump_streamed_index_part(cli: &Cli, mi: &MmIdx) -> i32 {
    let Some(ref out_path) = cli.dump_index else {
        return 0;
    };
    let mut out = match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(out_path)
    {
        Ok(out) => out,
        Err(e) => {
            eprintln!("[ERROR] failed to create index file {}: {}", out_path, e);
            return 1;
        }
    };
    if let Err(e) = index::io::idx_dump(&mut out, mi) {
        eprintln!("[ERROR] failed to write index {}: {}", out_path, e);
        return 1;
    }
    0
}

fn map_plain_part(mi: &MmIdx, mo: &MapOpt, cli: &Cli) -> i32 {
    let mut part_opt = mo.clone();
    options::mapopt_update(&mut part_opt, mi);
    match query_dispatch(cli.query.len(), &part_opt) {
        QueryDispatch::MultiFileFragment => {
            eprintln!(
                "[M::main] mapping fragment files: {}",
                cli.query.join(" + ")
            );
            let result = if part_opt.flag.contains(MapFlags::OUT_SAM) {
                pipeline::map_files_frag_sam_no_hdr(
                    mi,
                    &part_opt,
                    &cli.query,
                    cli.threads,
                    cli.rg.as_deref(),
                )
            } else {
                pipeline::map_files_frag_paf(mi, &part_opt, &cli.query, cli.threads)
            };
            if let Err(e) = result {
                eprintln!("[ERROR] fragment mapping failed: {}", e);
                return 1;
            }
        }
        QueryDispatch::FragmentGrouped => {
            for qpath in &cli.query {
                eprintln!("[M::main] mapping {}", qpath);
                let result = if part_opt.flag.contains(MapFlags::OUT_SAM) {
                    pipeline::map_file_frag_sam_no_hdr(
                        mi,
                        &part_opt,
                        qpath,
                        cli.threads,
                        cli.rg.as_deref(),
                    )
                } else {
                    pipeline::map_file_frag_paf(mi, &part_opt, qpath, cli.threads)
                };
                if let Err(e) = result {
                    eprintln!("[ERROR] fragment mapping failed: {}", e);
                    return 1;
                }
            }
        }
        QueryDispatch::IndependentSingle => {
            for qpath in &cli.query {
                eprintln!("[M::main] mapping {}", qpath);
                let result = if part_opt.flag.contains(MapFlags::OUT_SAM) {
                    pipeline::map_file_sam_no_hdr(
                        mi,
                        &part_opt,
                        qpath,
                        cli.threads,
                        cli.rg.as_deref(),
                    )
                } else {
                    pipeline::map_file_paf(mi, &part_opt, qpath, cli.threads)
                };
                if let Err(e) = result {
                    eprintln!("[ERROR] mapping failed: {}", e);
                    return 1;
                }
            }
        }
    }
    0
}

fn apply_runtime_index_annotations(mi: &mut MmIdx, cli: &Cli) {
    if let Some(ref junc_path) = cli.junc_bed {
        match crate::junc::read_junc_bed(mi, junc_path) {
            Ok(n) => eprintln!("[M::main] loaded {} junctions from {}", n, junc_path),
            Err(e) => eprintln!("[WARNING] failed to read junctions: {}", e),
        }
    }
    if let Some(ref jump_path) = cli.jump_bed {
        match crate::junc::read_jump_bed(mi, jump_path, crate::junc::JUNC_ANNO, -1) {
            Ok(n) => eprintln!("[M::main] loaded {} jump edges from {}", n, jump_path),
            Err(e) => eprintln!("[WARNING] failed to read jump BED: {}", e),
        }
    }
    if let Some(ref pass1_path) = cli.pass1_bed {
        match crate::junc::read_jump_bed(mi, pass1_path, crate::junc::JUNC_MISC, 5) {
            Ok(n) => eprintln!(
                "[M::main] loaded {} pass-1 jump edges from {}",
                n, pass1_path
            ),
            Err(e) => eprintln!("[WARNING] failed to read pass-1 jump BED: {}", e),
        }
    }
    if let Some(ref alt_path) = cli.alt {
        match mi.read_alt_file(alt_path) {
            Ok(n) => eprintln!("[M::main] found {} ALT contigs", n),
            Err(e) => eprintln!("[WARNING] failed to read ALT contigs: {}", e),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct OrderSensitiveState {
    bw: i32,
    bw_long: i32,
    max_gap_ref: i32,
    splice_active: bool,
    no_dual: bool,
    independent_seg: bool,
    weak_pairing: bool,
}

impl OrderSensitiveState {
    fn from_map_opt(mo: &MapOpt) -> Self {
        Self {
            bw: mo.bw,
            bw_long: mo.bw_long,
            max_gap_ref: mo.max_gap_ref,
            splice_active: mo.flag.contains(MapFlags::SPLICE),
            no_dual: mo.flag.contains(MapFlags::NO_DUAL),
            independent_seg: mo.flag.contains(MapFlags::INDEPEND_SEG),
            weak_pairing: mo.flag.contains(MapFlags::WEAK_PAIRING),
        }
    }
}

fn apply_cli_options(
    cli: &Cli,
    io: &mut IdxOpt,
    mo: &mut MapOpt,
    argv: &[String],
    order_state: OrderSensitiveState,
) -> Result<(), &'static str> {
    if let Some(ref kmer) = cli.kmer {
        io.k = parse_atoi_i16(kmer);
    }
    if let Some(ref window) = cli.window {
        io.w = parse_atoi_i16(window);
    }
    if let Some(ref match_score) = cli.match_score {
        mo.a = parse_atoi_i32(match_score);
    }
    if let Some(ref mismatch) = cli.mismatch {
        mo.b = parse_atoi_i32(mismatch);
    }
    if let Some(ref transition) = cli.transition {
        mo.transition = parse_atoi_i32(transition);
    }
    if let Some(ref s) = cli.mid_occ {
        let parts: Vec<&str> = s.split(',').collect();
        let x = parse_strtod(parts[0]);
        if !x.is_nan() {
            if x < 1.0 {
                mo.mid_occ_frac = x as f32;
                mo.mid_occ = 0;
            } else {
                mo.mid_occ = (x + 0.499) as i32;
            }
        }
        if parts.len() > 1 {
            let x = parse_strtod(parts[1]);
            if !x.is_nan() {
                mo.max_occ = (x + 0.499) as i32;
            }
        }
    }
    if let Some(ref mask_level) = cli.mask_level {
        mo.mask_level = parse_atof(mask_level);
    }
    if let Some(ref s) = cli.mid_occ_bounds {
        let parts: Vec<&str> = s.split(',').collect();
        mo.min_mid_occ = parse_strtol_i32(parts[0]).unwrap_or(mo.min_mid_occ);
        if parts.len() > 1 {
            mo.max_mid_occ = parse_strtol_i32(parts[1]).unwrap_or(mo.max_mid_occ);
        }
    }
    if let Some(ref s) = cli.occ_dist {
        if let Ok(v) = parse_num_i32(s) {
            mo.occ_dist = v;
        }
    }
    if let Some(ref s) = cli.gap_open {
        let parts: Vec<&str> = s.split(',').collect();
        mo.q = parse_strtol_i32(parts[0]).unwrap_or(mo.q);
        mo.q2 = mo.q;
        if parts.len() > 1 {
            mo.q2 = parse_strtol_i32(parts[1]).unwrap_or(mo.q2);
        }
    }
    if let Some(ref s) = cli.gap_ext {
        let parts: Vec<&str> = s.split(',').collect();
        mo.e = parse_strtol_i32(parts[0]).unwrap_or(mo.e);
        mo.e2 = mo.e;
        if parts.len() > 1 {
            mo.e2 = parse_strtol_i32(parts[1]).unwrap_or(mo.e2);
        }
    }
    if let Some(ref s) = cli.bandwidth {
        let parts: Vec<&str> = s.split(',').collect();
        mo.bw = parse_num_i32(parts[0]).unwrap_or(mo.bw);
        if parts.len() > 1 {
            mo.bw_long = parse_num_i32(parts[1]).unwrap_or(mo.bw_long);
        }
    }
    if let Some(ref best_n) = cli.best_n {
        mo.best_n = parse_atoi_i32(best_n);
    }
    if let Some(ref min_dp_score) = cli.min_dp_score {
        mo.min_dp_max = parse_atoi_i32(min_dp_score);
    }
    if cli.two_io_threads {
        mo.flag |= MapFlags::TWO_IO_THREADS;
    }
    if cli.sam {
        mo.flag |= MapFlags::OUT_SAM | MapFlags::CIGAR;
    }
    if cli.cigar {
        mo.flag |= MapFlags::CIGAR | MapFlags::OUT_CG;
    }
    if cli.deprecated_long_cs {
        mo.flag |= MapFlags::OUT_CS | MapFlags::CIGAR | MapFlags::OUT_CS_LONG;
    }
    if let Some(ref cs) = cli.cs {
        mo.flag |= MapFlags::OUT_CS | MapFlags::CIGAR;
        match cs.as_str() {
            "long" => mo.flag |= MapFlags::OUT_CS_LONG,
            "none" => mo.flag.remove(MapFlags::OUT_CS | MapFlags::OUT_CS_LONG),
            _ => mo.flag.remove(MapFlags::OUT_CS_LONG),
        }
    }
    if cli.md {
        mo.flag |= MapFlags::OUT_MD;
    }
    if cli.ds {
        mo.flag |= MapFlags::OUT_DS;
    }
    if cli.paf_no_hit {
        mo.flag |= MapFlags::PAF_NO_HIT;
    }
    if cli.for_only {
        mo.flag |= MapFlags::FOR_ONLY;
    }
    if cli.rev_only {
        mo.flag |= MapFlags::REV_ONLY;
    }
    if cli.qstrand {
        mo.flag |= MapFlags::QSTRAND | MapFlags::NO_INV;
    }
    if cli.all_chains {
        mo.flag |= MapFlags::ALL_CHAINS;
    }
    if cli.no_self {
        mo.flag |= MapFlags::NO_DIAG;
    }
    if cli.copy_comment {
        mo.flag |= MapFlags::COPY_COMMENT;
    }
    if cli.no_qual {
        mo.flag |= MapFlags::NO_QUAL;
    }
    if cli.sam_hit_only {
        mo.flag |= MapFlags::SAM_HIT_ONLY;
    }
    if cli.secondary_seq {
        mo.flag |= MapFlags::SECONDARY_SEQ;
    }
    if cli.hpc {
        io.flag |= crate::flags::IdxFlags::HPC;
    }
    if cli.idx_no_seq {
        io.flag |= crate::flags::IdxFlags::NO_SEQ;
    }
    if let Some(ref bucket_bits) = cli.bucket_bits {
        io.bucket_bits = parse_atoi_i16(bucket_bits);
    }
    if let Some(ref seed) = cli.seed {
        mo.seed = parse_atoi_i32(seed);
    }
    if let Some(ref max_chain_skip) = cli.max_chain_skip {
        mo.max_chain_skip = parse_atoi_i32(max_chain_skip);
    }
    if let Some(ref max_chain_iter) = cli.max_chain_iter {
        mo.max_chain_iter = parse_atoi_i32(max_chain_iter);
    }
    if let Some(ref min_dp_len) = cli.min_dp_len {
        mo.min_ksw_len = parse_atoi_i32(min_dp_len);
    }
    if cli.splice {
        mo.flag |= MapFlags::SPLICE;
    }
    if let Some(ref sr) = cli.sr {
        match sr.as_str() {
            "dna" => mo.flag |= MapFlags::SR,
            "rna" => mo.flag |= MapFlags::SR_RNA,
            "no" => mo.flag.remove(MapFlags::SR | MapFlags::SR_RNA),
            _ => mo.flag |= MapFlags::SR,
        }
    }
    if let Some(ref noncan) = cli.noncan {
        mo.noncan = parse_atoi_i32(noncan);
    }
    if cli.no_long_join {
        mo.flag |= MapFlags::NO_LJOIN;
    }
    if let Some(ref end_bonus) = cli.end_bonus {
        mo.end_bonus = parse_atoi_i32(end_bonus);
    }
    if let Some(ref end_seed_pen) = cli.end_seed_pen {
        mo.anchor_ext_shift = parse_atoi_i32(end_seed_pen);
    }
    if cli.no_pairing {
        mo.flag |= MapFlags::INDEPEND_SEG;
    }
    if let Some(ref splice_flank) = cli.splice_flank {
        apply_yes_or_no(
            mo,
            MapFlags::SPLICE_FLANK,
            "--splice-flank",
            splice_flank,
            true,
        );
    }
    if let Some(ref heap_sort) = cli.heap_sort {
        apply_yes_or_no(mo, MapFlags::HEAP_SORT, "--heap-sort", heap_sort, true);
    }
    if let Some(ref dual) = cli.dual {
        apply_yes_or_no(mo, MapFlags::NO_DUAL, "--dual", dual, false);
    }
    if let Some(ref max_clip_ratio) = cli.max_clip_ratio {
        mo.max_clip_ratio = parse_atof(max_clip_ratio);
    }
    if let Some(ref min_occ_floor) = cli.min_occ_floor {
        mo.min_mid_occ = parse_atoi_i32(min_occ_floor);
    }
    if let Some(ref score_n) = cli.score_n {
        mo.sc_ambi = parse_atoi_i32(score_n);
    }
    if cli.no_end_flt {
        mo.flag |= MapFlags::NO_END_FLT;
    }
    if cli.hard_mask_level {
        mo.flag |= MapFlags::HARD_MLEVEL;
    }
    if let Some(ref s) = cli.cap_sw_mem {
        if let Ok(v) = parse_num(s) {
            mo.max_sw_mat = v;
        }
    }
    if let Some(ref s) = cli.cap_kalloc {
        if let Ok(v) = parse_num(s) {
            mo.cap_kalloc = v;
        }
    }
    if let Some(ref s) = cli.max_qlen {
        if let Ok(v) = parse_num_i32(s) {
            mo.max_qlen = v;
        }
    }
    if let Some(ref chain_gap_scale) = cli.chain_gap_scale {
        mo.chain_gap_scale = parse_atof(chain_gap_scale);
    }
    if let Some(ref s) = cli.mask_len {
        if let Ok(v) = parse_num_i32(s) {
            mo.mask_len = v;
        }
    }
    if let Some(ref rmq) = cli.rmq {
        apply_yes_or_no(mo, MapFlags::RMQ, "--rmq", rmq, true);
    }
    if let Some(ref q_occ_frac) = cli.q_occ_frac {
        mo.q_occ_frac = parse_atof(q_occ_frac);
    }
    if let Some(ref chain_skip_scale) = cli.chain_skip_scale {
        mo.chain_skip_scale = parse_atof(chain_skip_scale);
    }
    if cli.no_hash_name {
        mo.flag |= MapFlags::NO_HASH_NAME;
    }
    if let Some(ref s) = cli.rmq_inner {
        if let Ok(v) = parse_num_i32(s) {
            mo.rmq_inner_dist = v;
        }
    }
    if let Some(ref s) = cli.jump_min_match {
        if let Ok(v) = parse_num_i32(s) {
            mo.jump_min_match = v;
        }
    }
    if cli.write_junc {
        mo.flag |= MapFlags::OUT_JUNC | MapFlags::CIGAR;
    }
    if let Some(ref sdust_thres) = cli.sdust_thres {
        mo.sdust_thres = parse_atoi_i32(sdust_thres);
    }
    if cli.softclip {
        mo.flag |= MapFlags::SOFTCLIP;
    }
    if cli.long_cigar {
        mo.flag |= MapFlags::LONG_CIGAR;
    }
    if cli.eqx {
        mo.flag |= MapFlags::EQX;
    }
    if let Some(ref sec) = cli.secondary {
        apply_yes_or_no(mo, MapFlags::NO_PRINT_2ND, "--secondary", sec, false);
    }
    if let Some(ref s) = cli.zdrop {
        let parts: Vec<&str> = s.split(',').collect();
        mo.zdrop = parse_strtol_i32(parts[0]).unwrap_or(mo.zdrop);
        mo.zdrop_inv = mo.zdrop;
        if parts.len() > 1 {
            mo.zdrop_inv = parse_strtol_i32(parts[1]).unwrap_or(mo.zdrop_inv);
        }
    }
    if let Some(ref s) = cli.max_gap {
        if let Ok(v) = parse_num_i32(s) {
            mo.max_gap = v;
        }
    }
    if let Some(ref s) = cli.max_frag_len {
        if let Ok(v) = parse_num_i32(s) {
            mo.max_frag_len = v;
        }
    }
    if let Some(ref frag) = cli.frag {
        apply_yes_or_no(mo, MapFlags::FRAG_MODE, "--frag", frag, true);
    }
    if let Some(ref pairing) = cli.pairing {
        match pairing.as_str() {
            "no" => mo.flag |= MapFlags::INDEPEND_SEG,
            "weak" => {
                mo.flag |= MapFlags::WEAK_PAIRING;
                mo.flag.remove(MapFlags::INDEPEND_SEG);
            }
            "strong" => mo
                .flag
                .remove(MapFlags::INDEPEND_SEG | MapFlags::WEAK_PAIRING),
            _ => mo
                .flag
                .remove(MapFlags::INDEPEND_SEG | MapFlags::WEAK_PAIRING),
        }
    }
    if let Some(ref min_cnt) = cli.min_cnt {
        mo.min_cnt = parse_atoi_i32(min_cnt);
    }
    if let Some(ref min_chain_score) = cli.min_chain_score {
        mo.min_chain_score = parse_atoi_i32(min_chain_score);
    }
    if let Some(ref pri_ratio) = cli.pri_ratio {
        mo.pri_ratio = parse_atof(pri_ratio);
    }
    if let Some(ref junc_bonus) = cli.junc_bonus {
        mo.junc_bonus = parse_atoi_i32(junc_bonus);
    }
    if let Some(ref junc_pen) = cli.junc_pen {
        mo.junc_pen = parse_atoi_i32(junc_pen);
    }
    if let Some(ref splice_model) = cli.splice_model {
        let splice_model = parse_atoi_i32(splice_model);
        if splice_model == 0 {
            mo.flag |= MapFlags::SPLICE_OLD;
        } else if splice_model == 1 {
            mo.flag.remove(MapFlags::SPLICE_OLD);
        }
    }
    if let Some(ref strand) = cli.splice_strand {
        match strand.as_str() {
            "b" => mo.flag |= MapFlags::SPLICE_FOR | MapFlags::SPLICE_REV,
            "f" => {
                mo.flag |= MapFlags::SPLICE_FOR;
                mo.flag.remove(MapFlags::SPLICE_REV);
            }
            "r" => {
                mo.flag |= MapFlags::SPLICE_REV;
                mo.flag.remove(MapFlags::SPLICE_FOR);
            }
            "n" => mo.flag.remove(MapFlags::SPLICE_FOR | MapFlags::SPLICE_REV),
            _ => return Err("-u/--splice-strand expects one of b, f, r or n"),
        }
    }
    if let Some(ref alt_drop) = cli.alt_drop {
        mo.alt_drop = parse_atof(alt_drop);
    }
    if cli.skip_self {
        mo.flag |=
            MapFlags::ALL_CHAINS | MapFlags::NO_DIAG | MapFlags::NO_DUAL | MapFlags::NO_LJOIN;
    }
    if let Some(ref prefix) = cli.split_prefix {
        mo.split_prefix = Some(prefix.clone());
    }
    if let Some(ref kb) = cli.mini_batch {
        if let Ok(v) = parse_num(kb) {
            mo.mini_batch_size = v;
        }
    }
    if let Some(ref ib) = cli.batch_size {
        if let Ok(v) = parse_num(ib) {
            io.batch_size = v as u64;
        }
    }
    if cli.max_occ > 0 {
        mo.max_occ = cli.max_occ;
    }
    replay_order_sensitive_options(argv, order_state, mo);

    if cli.dump_index.is_none() && !mo.flag.contains(MapFlags::CIGAR) {
        io.flag |= crate::flags::IdxFlags::NO_SEQ;
    }

    Ok(())
}

fn replay_order_sensitive_options(argv: &[String], initial: OrderSensitiveState, mo: &mut MapOpt) {
    let mut state = initial;
    let mut saw_bw_or_intron = false;
    let mut saw_dual = false;
    let mut saw_pairing = false;
    let mut i = 1usize;
    while i < argv.len() {
        let arg = argv[i].as_str();
        if arg == "--" {
            break;
        }
        if arg == "--splice" {
            state.splice_active = true;
            i += 1;
            continue;
        }
        if arg == "-X" {
            state.no_dual = true;
            saw_dual = true;
            i += 1;
            continue;
        }
        if let Some(value) = option_value_inline_or_next(argv, &mut i, "--dual", None) {
            apply_ordered_dual(&mut state, value);
            saw_dual = true;
            continue;
        }
        if arg == "--no-pairing" {
            state.independent_seg = true;
            saw_pairing = true;
            i += 1;
            continue;
        }
        if let Some(value) = option_value_inline_or_next(argv, &mut i, "--pairing", None) {
            apply_ordered_pairing(&mut state, value);
            saw_pairing = true;
            continue;
        }
        if let Some(value) =
            option_value_inline_or_next(argv, &mut i, "--max-intron-len", Some('G'))
        {
            if let Ok(v) = parse_num_i32(value) {
                if v > 0 && state.splice_active {
                    state.max_gap_ref = v;
                    state.bw = v;
                    state.bw_long = v;
                }
            }
            saw_bw_or_intron = true;
            continue;
        }
        if let Some(value) = option_value_inline_or_next(argv, &mut i, "", Some('r')) {
            apply_ordered_bandwidth(&mut state, value);
            saw_bw_or_intron = true;
            continue;
        }
        i += 1;
    }

    if saw_bw_or_intron {
        mo.max_gap_ref = state.max_gap_ref;
        mo.bw = state.bw;
        mo.bw_long = state.bw_long;
    }
    if saw_dual {
        mo.flag.set(MapFlags::NO_DUAL, state.no_dual);
    }
    if saw_pairing {
        mo.flag.set(MapFlags::INDEPEND_SEG, state.independent_seg);
        mo.flag.set(MapFlags::WEAK_PAIRING, state.weak_pairing);
    }
}

fn option_value_inline_or_next<'a>(
    argv: &'a [String],
    i: &mut usize,
    long: &str,
    short: Option<char>,
) -> Option<&'a str> {
    let arg = argv.get(*i)?.as_str();
    if !long.is_empty() {
        if arg == long {
            *i += 2;
            return argv.get(*i - 1).map(String::as_str);
        }
        if let Some(rest) = arg.strip_prefix(long).and_then(|s| s.strip_prefix('=')) {
            *i += 1;
            return Some(rest);
        }
    }
    if let Some(short) = short {
        let mut prefix = String::with_capacity(2);
        prefix.push('-');
        prefix.push(short);
        if arg == prefix {
            *i += 2;
            return argv.get(*i - 1).map(String::as_str);
        }
        if let Some(rest) = arg.strip_prefix(&prefix) {
            if !rest.is_empty() {
                *i += 1;
                return Some(rest);
            }
        }
    }
    None
}

fn apply_ordered_bandwidth(state: &mut OrderSensitiveState, value: &str) {
    let parts: Vec<&str> = value.split(',').collect();
    if let Ok(v) = parse_num_i32(parts[0]) {
        state.bw = v;
    }
    if parts.len() > 1 {
        if let Ok(v) = parse_num_i32(parts[1]) {
            state.bw_long = v;
        }
    }
}

fn apply_ordered_dual(state: &mut OrderSensitiveState, value: &str) {
    match value {
        "yes" | "y" => state.no_dual = false,
        "no" | "n" => state.no_dual = true,
        _ => {}
    }
}

fn apply_ordered_pairing(state: &mut OrderSensitiveState, value: &str) {
    match value {
        "no" => state.independent_seg = true,
        "weak" => {
            state.weak_pairing = true;
            state.independent_seg = false;
        }
        _ => {
            state.independent_seg = false;
            state.weak_pairing = false;
        }
    }
}

fn apply_post_check_options(old_best_n: i32, mo: &mut MapOpt) {
    if mo.best_n == 0 {
        eprintln!(
            "[WARNING]\x1b[1;31m changed '-N 0' to '-N {} --secondary=no'.\x1b[0m",
            old_best_n
        );
        mo.best_n = old_best_n;
        mo.flag |= MapFlags::NO_PRINT_2ND;
    }
}

/// Parse a number with optional K/M/G suffix.
fn parse_num(s: &str) -> Result<i64, &'static str> {
    let s = s.trim();
    if s.is_empty() {
        return Ok(0);
    }
    let (num_part, multiplier) = match s.as_bytes().last() {
        Some(b'k' | b'K') => (&s[..s.len() - 1], 1_000i64),
        Some(b'm' | b'M') => (&s[..s.len() - 1], 1_000_000i64),
        Some(b'g' | b'G') => (&s[..s.len() - 1], 1_000_000_000i64),
        _ => (s, 1i64),
    };
    let value = num_part
        .parse::<f64>()
        .map_err(|_| "expected decimal number")?;
    Ok((value * multiplier as f64 + 0.499) as i64)
}

fn parse_num_i32(s: &str) -> Result<i32, &'static str> {
    let value = parse_num(s)?;
    i32::try_from(value).map_err(|_| "number out of range")
}

fn parse_strtol_i32(s: &str) -> Result<i32, &'static str> {
    let s = s.trim_start();
    if s.is_empty() {
        return Err("expected integer");
    }

    let bytes = s.as_bytes();
    let mut end = 0;
    if matches!(bytes.first(), Some(b'+' | b'-')) {
        end = 1;
    }
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    if end == 0 || (end == 1 && matches!(bytes.first(), Some(b'+' | b'-'))) {
        return Err("expected integer");
    }

    s[..end].parse::<i32>().map_err(|_| "number out of range")
}

fn parse_strtod(s: &str) -> f64 {
    let s = s.trim_start();
    let bytes = s.as_bytes();
    let mut end = 0usize;
    if matches!(bytes.first(), Some(b'+' | b'-')) {
        end = 1;
    }
    let mut saw_digit = false;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        saw_digit = true;
        end += 1;
    }
    if end < bytes.len() && bytes[end] == b'.' {
        end += 1;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            saw_digit = true;
            end += 1;
        }
    }
    if saw_digit && end < bytes.len() && matches!(bytes[end], b'e' | b'E') {
        let exp_start = end;
        end += 1;
        if end < bytes.len() && matches!(bytes[end], b'+' | b'-') {
            end += 1;
        }
        let exp_digits = end;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
        if exp_digits == end {
            end = exp_start;
        }
    }
    if !saw_digit {
        return 0.0;
    }
    s[..end].parse::<f64>().unwrap_or(0.0)
}

fn parse_atof(s: &str) -> f32 {
    parse_strtod(s) as f32
}

fn parse_atoi_i32(s: &str) -> i32 {
    parse_strtol_i32(s).unwrap_or(0)
}

fn parse_atoi_i16(s: &str) -> i16 {
    parse_atoi_i32(s) as i16
}

fn output_needs_ref_seq(mo: &MapOpt) -> bool {
    mo.flag.contains(MapFlags::CIGAR)
}

fn apply_yes_or_no(mo: &mut MapOpt, flag: MapFlags, option: &str, arg: &str, yes_sets_flag: bool) {
    match (arg, yes_sets_flag) {
        ("yes" | "y", true) | ("no" | "n", false) => mo.flag |= flag,
        ("no" | "n", true) | ("yes" | "y", false) => mo.flag.remove(flag),
        _ => eprintln!("[WARNING] option '{}' only accepts 'yes' or 'no'.", option),
    }
}

fn should_redirect_output(path: &str) -> bool {
    path != "-"
}

fn no_query_requires_dump_or_index(cli: &Cli, is_idx: bool) -> bool {
    cli.query.is_empty() && cli.dump_index.is_none() && !is_idx
}

fn validate_query_files(cli: &Cli, mo: &MapOpt) -> Result<(), &'static str> {
    if mo.flag.contains(MapFlags::SR) && cli.query.len() > 2 {
        Err("incorrect input: in the sr mode, please specify no more than two query files.")
    } else {
        Ok(())
    }
}

fn peak_rss_gb() -> f64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if line.starts_with("VmHWM:") {
                    if let Some(kb) = line.split_whitespace().nth(1) {
                        if let Ok(kb) = kb.parse::<f64>() {
                            return kb / 1_048_576.0;
                        }
                    }
                }
            }
        }
    }
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(args: &[&str]) -> (IdxOpt, MapOpt) {
        try_opts(args).unwrap()
    }

    fn try_opts(args: &[&str]) -> Result<(IdxOpt, MapOpt), String> {
        let mut argv = vec!["minimap2-pure-rs".to_string()];
        argv.extend(args.iter().map(|arg| arg.to_string()));
        argv.push("ref.fa".to_string());
        let cli = Cli::parse_from(argv.iter().map(String::as_str));
        let mut io = IdxOpt::default();
        let mut mo = MapOpt::default();
        if let Some(ref preset) = cli.preset {
            options::set_opt(Some(preset), &mut io, &mut mo).unwrap();
        } else {
            options::set_opt(None, &mut io, &mut mo).unwrap();
        }
        let old_best_n = mo.best_n;
        let order_state = OrderSensitiveState::from_map_opt(&mo);
        apply_cli_options(&cli, &mut io, &mut mo, &argv, order_state).map_err(str::to_string)?;
        options::check_opt(&io, &mo)?;
        apply_post_check_options(old_best_n, &mut mo);
        Ok((io, mo))
    }

    fn raw_opts(args: &[&str]) -> (IdxOpt, MapOpt) {
        let mut argv = vec!["minimap2-pure-rs".to_string()];
        argv.extend(args.iter().map(|arg| arg.to_string()));
        argv.push("ref.fa".to_string());
        let cli = Cli::parse_from(argv.iter().map(String::as_str));
        let mut io = IdxOpt::default();
        let mut mo = MapOpt::default();
        if let Some(ref preset) = cli.preset {
            options::set_opt(Some(preset), &mut io, &mut mo).unwrap();
        } else {
            options::set_opt(None, &mut io, &mut mo).unwrap();
        }
        let order_state = OrderSensitiveState::from_map_opt(&mo);
        apply_cli_options(&cli, &mut io, &mut mo, &argv, order_state).unwrap();
        (io, mo)
    }

    #[test]
    fn cs_implies_cigar_and_none_clears_out_cs() {
        let (_io, mo) = opts(&["--cs"]);
        assert!(mo.flag.contains(MapFlags::CIGAR));
        assert!(mo.flag.contains(MapFlags::OUT_CS));
        assert!(!mo.flag.contains(MapFlags::OUT_CS_LONG));

        let (_io, mo) = opts(&["--cs=long"]);
        assert!(mo.flag.contains(MapFlags::CIGAR));
        assert!(mo.flag.contains(MapFlags::OUT_CS | MapFlags::OUT_CS_LONG));

        let (_io, mo) = opts(&["--cs=none"]);
        assert!(mo.flag.contains(MapFlags::CIGAR));
        assert!(!mo.flag.contains(MapFlags::OUT_CS));
    }

    #[test]
    fn skip_self_sets_all_ava_flags() {
        let (_io, mo) = opts(&["-X"]);
        assert!(mo.flag.contains(
            MapFlags::ALL_CHAINS | MapFlags::NO_DIAG | MapFlags::NO_DUAL | MapFlags::NO_LJOIN
        ));
    }

    #[test]
    fn no_self_sets_only_no_diag_like_upstream_d() {
        let (_io, mo) = opts(&["-D"]);
        assert!(mo.flag.contains(MapFlags::NO_DIAG));
        assert!(!mo
            .flag
            .intersects(MapFlags::ALL_CHAINS | MapFlags::NO_DUAL | MapFlags::NO_LJOIN));

        let (_io, mo) = opts(&["--no-self"]);
        assert!(mo.flag.contains(MapFlags::NO_DIAG));
    }

    #[test]
    fn all_chain_long_alias_matches_p() {
        let (_io, mo) = opts(&["--all-chain"]);
        assert!(mo.flag.contains(MapFlags::ALL_CHAINS));
    }

    #[test]
    fn best_n_zero_suppresses_secondaries_without_changing_best_n() {
        let (_io, mo) = opts(&["-N", "0"]);
        assert_eq!(mo.best_n, MapOpt::default().best_n);
        assert!(mo.flag.contains(MapFlags::NO_PRINT_2ND));
    }

    #[test]
    fn best_n_zero_is_applied_after_all_chains_validation_like_upstream() {
        let (_io, mo) = opts(&["-P", "-N", "0"]);
        assert!(mo.flag.contains(MapFlags::ALL_CHAINS));
        assert!(mo.flag.contains(MapFlags::NO_PRINT_2ND));
        assert_eq!(mo.best_n, MapOpt::default().best_n);
    }

    #[test]
    fn f_accepts_fraction_or_absolute_occurrence_with_max() {
        let (_io, mo) = opts(&["-f", "0.02"]);
        assert_eq!(mo.mid_occ_frac, 0.02);
        assert_eq!(mo.mid_occ, 0);

        let (_io, mo) = opts(&["-f", "25,500"]);
        assert_eq!(mo.mid_occ, 25);
        assert_eq!(mo.max_occ, 500);
    }

    #[test]
    fn single_value_gap_and_zdrop_options_set_both_fields() {
        let (_io, mo) = opts(&["-O", "9", "-E", "3", "-z", "77"]);
        assert_eq!((mo.q, mo.q2), (9, 9));
        assert_eq!((mo.e, mo.e2), (3, 3));
        assert_eq!((mo.zdrop, mo.zdrop_inv), (77, 77));
    }

    #[test]
    fn zdrop_uses_strtol_style_integer_prefixes() {
        let (_io, mo) = opts(&["-z", "1k"]);
        assert_eq!((mo.zdrop, mo.zdrop_inv), (1, 1));

        let (_io, mo) = opts(&["-z", "12,1k"]);
        assert_eq!((mo.zdrop, mo.zdrop_inv), (12, 1));
    }

    #[test]
    fn strtol_and_atof_options_accept_numeric_prefixes() {
        let (_io, mo) = raw_opts(&[
            "-O",
            "9open,3second",
            "-E",
            "4ext,2second",
            "-p",
            "0.75ratio",
            "-M",
            "0.25mask",
            "-f",
            "0.02frac,50max",
            "--alt-drop",
            "0.15alt",
            "--max-clip-ratio",
            "0.35clip",
            "--chain-gap-scale",
            "1.5gap",
            "--q-occ-frac",
            "0.04occ",
            "--chain-skip-scale",
            "0.6skip",
        ]);

        assert_eq!((mo.q, mo.q2), (9, 3));
        assert_eq!((mo.e, mo.e2), (4, 2));
        assert_eq!(mo.pri_ratio, 0.75);
        assert_eq!(mo.mask_level, 0.25);
        assert_eq!(mo.mid_occ_frac, 0.02);
        assert_eq!(mo.max_occ, 50);
        assert_eq!(mo.alt_drop, 0.15);
        assert_eq!(mo.max_clip_ratio, 0.35);
        assert_eq!(mo.chain_gap_scale, 1.5);
        assert_eq!(mo.q_occ_frac, 0.04);
        assert_eq!(mo.chain_skip_scale, 0.6);
    }

    #[test]
    fn atoi_style_integer_options_accept_numeric_prefixes() {
        let (io, mo) = raw_opts(&[
            "-k",
            "17bp",
            "-w",
            "9x",
            "-A",
            "3match",
            "-B",
            "5mis",
            "-b",
            "2ts",
            "-N",
            "4best",
            "-s",
            "40score",
            "-n",
            "2min",
            "-m",
            "30chain",
            "-T",
            "7dust",
            "--bucket-bits",
            "13bits",
            "--seed",
            "19seed",
            "--max-chain-skip",
            "21skip",
            "--max-chain-iter",
            "22iter",
            "--min-dp-len",
            "23dp",
            "-C",
            "24noncan",
            "--end-bonus",
            "25bonus",
            "--end-seed-pen",
            "26pen",
            "--min-occ-floor",
            "27floor",
            "--score-N",
            "1ambi",
            "--junc-bonus",
            "6junc",
            "--junc-pen",
            "8pen",
            "-J",
            "0old",
        ]);

        assert_eq!((io.k, io.w, io.bucket_bits), (17, 9, 13));
        assert_eq!((mo.a, mo.b, mo.transition), (3, 5, 2));
        assert_eq!(
            (mo.best_n, mo.min_dp_max, mo.min_cnt, mo.min_chain_score),
            (4, 40, 2, 30)
        );
        assert_eq!(mo.sdust_thres, 7);
        assert_eq!(
            (
                mo.seed,
                mo.max_chain_skip,
                mo.max_chain_iter,
                mo.min_ksw_len
            ),
            (19, 21, 22, 23)
        );
        assert_eq!((mo.noncan, mo.end_bonus, mo.anchor_ext_shift), (24, 25, 26));
        assert_eq!(
            (mo.min_mid_occ, mo.sc_ambi, mo.junc_bonus, mo.junc_pen),
            (27, 1, 6, 8)
        );
        assert!(mo.flag.contains(MapFlags::SPLICE_OLD));
    }

    #[test]
    fn max_intron_len_only_changes_splice_options_in_splice_mode() {
        let (_io, mo) = opts(&["-G", "12345"]);
        assert_eq!(mo.max_gap_ref, MapOpt::default().max_gap_ref);
        assert_eq!(mo.bw, MapOpt::default().bw);
        assert_eq!(mo.bw_long, MapOpt::default().bw_long);

        let (_io, mo) = opts(&["-x", "splice", "-G", "12345"]);
        assert_eq!(mo.max_gap_ref, 12345);
        assert_eq!(mo.bw, 12345);
        assert_eq!(mo.bw_long, 12345);
    }

    #[test]
    fn order_sensitive_cli_options_follow_upstream_second_pass() {
        let (_io, mo) = opts(&["-G", "12345", "--splice"]);
        assert!(mo.flag.contains(MapFlags::SPLICE));
        assert_eq!(mo.max_gap_ref, MapOpt::default().max_gap_ref);
        assert_eq!(mo.bw, MapOpt::default().bw);

        let (_io, mo) = opts(&["--splice", "-G", "12345"]);
        assert_eq!(mo.max_gap_ref, 12345);
        assert_eq!(mo.bw, 12345);
        assert_eq!(mo.bw_long, 12345);

        let (_io, mo) = opts(&["-x", "splice", "-G", "10k", "-r", "500"]);
        assert_eq!(mo.max_gap_ref, 10_000);
        assert_eq!(mo.bw, 500);
        assert_eq!(mo.bw_long, 10_000);

        let (_io, mo) = opts(&["-X", "--dual", "yes"]);
        assert!(mo
            .flag
            .contains(MapFlags::ALL_CHAINS | MapFlags::NO_DIAG | MapFlags::NO_LJOIN));
        assert!(!mo.flag.contains(MapFlags::NO_DUAL));

        let (_io, mo) = opts(&["--dual", "yes", "-X"]);
        assert!(mo.flag.contains(MapFlags::NO_DUAL));

        let (_io, mo) = opts(&["--pairing", "strong", "--no-pairing"]);
        assert!(mo.flag.contains(MapFlags::INDEPEND_SEG));

        let (_io, mo) = opts(&["--no-pairing", "--pairing", "strong"]);
        assert!(!mo
            .flag
            .intersects(MapFlags::INDEPEND_SEG | MapFlags::WEAK_PAIRING));
    }

    #[test]
    fn numeric_options_accept_decimal_suffixes() {
        assert_eq!(parse_num("1.5k").unwrap(), 1500);
        assert_eq!(parse_num("1.2346k").unwrap(), 1235);
        assert_eq!(parse_num("2M").unwrap(), 2_000_000);
        assert_eq!(parse_num("0.25G").unwrap(), 250_000_000);

        let (_io, mo) = opts(&["-g", "1.5k", "-F", "2K", "-r", "3.5k,4M"]);
        assert_eq!(mo.max_gap, 1500);
        assert_eq!(mo.max_frag_len, 2000);
        assert_eq!(mo.bw, 3500);
        assert_eq!(mo.bw_long, 4_000_000);

        let (io, mo) = opts(&["-x", "splice", "-G", "1.5M", "-I", "0.25G", "-K", "2.5M"]);
        assert_eq!(mo.max_gap_ref, 1_500_000);
        assert_eq!(io.batch_size, 250_000_000);
        assert_eq!(mo.mini_batch_size, 2_500_000);
    }

    #[test]
    fn provided_zero_values_override_presets_before_validation() {
        let (io, _mo) = raw_opts(&["-k", "0"]);
        assert_eq!(io.k, 0);
        assert!(options::check_opt(&io, &MapOpt::default()).is_err());

        let (io, _mo) = raw_opts(&["-w", "0"]);
        assert_eq!(io.w, 0);
        assert!(options::check_opt(&io, &MapOpt::default()).is_err());

        let (_io, mo) = raw_opts(&["-A", "0", "-B", "0", "-s", "0", "-n", "0", "-m", "0"]);
        assert_eq!(mo.a, 0);
        assert_eq!(mo.b, 0);
        assert_eq!(mo.min_dp_max, 0);
        assert_eq!(mo.min_cnt, 0);
        assert_eq!(mo.min_chain_score, 0);

        let (_io, mo) = raw_opts(&["-x", "sr", "-g", "0", "-F", "0"]);
        assert_eq!(mo.max_gap, 0);
        assert_eq!(mo.max_frag_len, 0);
    }

    #[test]
    fn splice_strand_rejects_values_other_than_bfrn() {
        for strand in ["b", "f", "r", "n"] {
            assert!(try_opts(&["-u", strand]).is_ok());
        }
        assert!(try_opts(&["--splice-strand", "f"]).is_ok());

        assert!(try_opts(&["-u", "x"]).is_err());
        assert!(try_opts(&["--splice-strand", "forward"]).is_err());
    }

    #[test]
    fn yes_no_options_match_upstream_values_and_invalid_warning_semantics() {
        let yes = Cli::try_parse_from(["minimap2-pure-rs", "--frag", "y", "ref.fa"]).unwrap();
        assert_eq!(yes.frag.as_deref(), Some("y"));

        let no = Cli::try_parse_from(["minimap2-pure-rs", "--frag", "n", "ref.fa"]).unwrap();
        assert_eq!(no.frag.as_deref(), Some("n"));

        assert!(Cli::try_parse_from(["minimap2-pure-rs", "--frag", "ref.fa"]).is_err());

        let (_io, mo) = opts(&["--frag", "y"]);
        assert!(mo.flag.contains(MapFlags::FRAG_MODE));
        let (_io, mo) = opts(&["--frag", "n"]);
        assert!(!mo.flag.contains(MapFlags::FRAG_MODE));
        let (_io, mo) = opts(&["--frag", "maybe"]);
        assert!(!mo.flag.contains(MapFlags::FRAG_MODE));

        let (_io, mo) = opts(&["--secondary", "no"]);
        assert!(mo.flag.contains(MapFlags::NO_PRINT_2ND));
        let (_io, mo) = opts(&["--secondary", "y"]);
        assert!(!mo.flag.contains(MapFlags::NO_PRINT_2ND));
        let (_io, mo) = opts(&["--secondary", "n"]);
        assert!(mo.flag.contains(MapFlags::NO_PRINT_2ND));
        let (_io, mo) = opts(&["--secondary", "maybe"]);
        assert!(!mo.flag.contains(MapFlags::NO_PRINT_2ND));
    }

    #[test]
    fn pairing_option_matches_upstream_modes() {
        let (_io, mo) = opts(&["--pairing", "no"]);
        assert!(mo.flag.contains(MapFlags::INDEPEND_SEG));

        let (_io, mo) = opts(&["--pairing", "weak"]);
        assert!(mo.flag.contains(MapFlags::WEAK_PAIRING));
        assert!(!mo.flag.contains(MapFlags::INDEPEND_SEG));

        let (_io, mo) = opts(&["-x", "sr", "--pairing", "strong"]);
        assert!(!mo
            .flag
            .contains(MapFlags::WEAK_PAIRING | MapFlags::INDEPEND_SEG));
    }

    #[test]
    fn advanced_upstream_options_are_parsed_into_mapping_fields() {
        let (io, mo) = raw_opts(&[
            "--bucket-bits",
            "12",
            "--seed",
            "7",
            "--max-chain-skip",
            "9",
            "--max-chain-iter",
            "123",
            "--min-dp-len",
            "17",
            "--splice",
            "--cost-non-gt-ag",
            "6",
            "--no-long-join",
            "--end-bonus",
            "5",
            "--end-seed-pen",
            "8",
            "--no-pairing",
            "--max-clip-ratio",
            "0.25",
            "--score-N",
            "1",
            "--no-end-flt",
            "--hard-mask-level",
            "--cap-sw-mem",
            "2M",
            "--cap-kalloc",
            "4M",
            "--max-qlen",
            "3k",
            "--chain-gap-scale",
            "1.5",
            "--mask-len",
            "4k",
            "--rmq",
            "--q-occ-frac",
            "0.02",
            "--chain-skip-scale",
            "0.3",
            "--no-hash-name",
            "--rmq-inner",
            "5k",
            "--jump-min-match",
            "11",
            "-b",
            "3",
            "-M",
            "0.7",
            "-e",
            "6k",
            "-U",
            "22,333",
        ]);

        assert_eq!(io.bucket_bits, 12);
        assert_eq!(mo.seed, 7);
        assert_eq!(mo.max_chain_skip, 9);
        assert_eq!(mo.max_chain_iter, 123);
        assert_eq!(mo.min_ksw_len, 17);
        assert!(mo.flag.contains(
            MapFlags::SPLICE
                | MapFlags::NO_LJOIN
                | MapFlags::INDEPEND_SEG
                | MapFlags::NO_END_FLT
                | MapFlags::HARD_MLEVEL
                | MapFlags::RMQ
                | MapFlags::NO_HASH_NAME
        ));
        assert_eq!(mo.noncan, 6);
        assert_eq!(mo.end_bonus, 5);
        assert_eq!(mo.anchor_ext_shift, 8);
        assert_eq!(mo.max_clip_ratio, 0.25);
        assert_eq!(mo.min_mid_occ, 22);
        assert_eq!(mo.max_mid_occ, 333);
        assert_eq!(mo.sc_ambi, 1);
        assert_eq!(mo.max_sw_mat, 2_000_000);
        assert_eq!(mo.cap_kalloc, 4_000_000);
        assert_eq!(mo.max_qlen, 3000);
        assert_eq!(mo.chain_gap_scale, 1.5);
        assert_eq!(mo.mask_len, 4000);
        assert_eq!(mo.q_occ_frac, 0.02);
        assert_eq!(mo.chain_skip_scale, 0.3);
        assert_eq!(mo.rmq_inner_dist, 5000);
        assert_eq!(mo.jump_min_match, 11);
        assert_eq!(mo.transition, 3);
        assert_eq!(mo.mask_level, 0.7);
        assert_eq!(mo.occ_dist, 6000);

        let (_io, mo) = raw_opts(&["--min-occ-floor", "21"]);
        assert_eq!(mo.min_mid_occ, 21);
    }

    #[test]
    fn mb_size_long_alias_sets_mapping_mini_batch() {
        let (_io, mo) = opts(&["--mb-size", "3M"]);
        assert_eq!(mo.mini_batch_size, 3_000_000);
    }

    #[test]
    fn upstream_long_aliases_set_same_fields_as_short_options() {
        let (_io, mo) = opts(&[
            "--min-count",
            "7",
            "--min-chain-score",
            "31",
            "--min-dp-score",
            "29",
            "--mask-level",
            "0.25",
        ]);
        assert_eq!(mo.min_cnt, 7);
        assert_eq!(mo.min_chain_score, 31);
        assert_eq!(mo.min_dp_max, 29);
        assert_eq!(mo.mask_level, 0.25);
    }

    #[test]
    fn two_io_and_deprecated_long_cs_short_options_match_upstream() {
        let (_io, mo) = opts(&["-2"]);
        assert!(mo.flag.contains(MapFlags::TWO_IO_THREADS));

        let (_io, mo) = opts(&["-S"]);
        assert!(mo
            .flag
            .contains(MapFlags::OUT_CS | MapFlags::CIGAR | MapFlags::OUT_CS_LONG));
    }

    #[test]
    fn optional_yes_no_upstream_options_match_flag_semantics() {
        let (_io, mo) = opts(&["--splice-flank", "no", "--heap-sort", "yes", "--dual", "no"]);
        assert!(!mo.flag.contains(MapFlags::SPLICE_FLANK));
        assert!(mo.flag.contains(MapFlags::HEAP_SORT | MapFlags::NO_DUAL));

        let (_io, mo) = opts(&["--rmq=no"]);
        assert!(!mo.flag.contains(MapFlags::RMQ));

        let (_io, mo) = opts(&["--sr"]);
        assert!(mo.flag.contains(MapFlags::SR));
        assert!(!mo.flag.contains(MapFlags::SR_RNA));

        let (_io, mo) = opts(&["--sr=rna"]);
        assert!(mo.flag.contains(MapFlags::SR_RNA));
    }

    #[test]
    fn short_y_sets_copy_comment() {
        let (_io, mo) = opts(&["-y"]);
        assert!(mo.flag.contains(MapFlags::COPY_COMMENT));
    }

    #[test]
    fn dash_output_keeps_stdout() {
        assert!(!should_redirect_output("-"));
        assert!(should_redirect_output("out.paf"));
    }

    #[test]
    fn no_query_non_index_requires_dump_index() {
        let cli = Cli::parse_from(["minimap2-pure-rs", "ref.fa"]);
        assert!(no_query_requires_dump_or_index(&cli, false));
        assert!(!no_query_requires_dump_or_index(&cli, true));

        let cli = Cli::parse_from(["minimap2-pure-rs", "-d", "ref.mmi", "ref.fa"]);
        assert!(!no_query_requires_dump_or_index(&cli, false));
    }

    #[test]
    fn split_prefix_single_query_parse_shape() {
        let cli = Cli::parse_from([
            "minimap2-pure-rs",
            "-I",
            "10",
            "--split-prefix",
            "tmp",
            "ref.fa",
            "query.fa",
        ]);
        assert_eq!(cli.target, "ref.fa");
        assert_eq!(cli.query, vec!["query.fa"]);
        assert_eq!(cli.split_prefix.as_deref(), Some("tmp"));
    }

    #[test]
    fn disk_split_prefix_does_not_intercept_fragment_mode() {
        let cli = Cli::parse_from([
            "minimap2-pure-rs",
            "--split-prefix",
            "tmp",
            "ref.fa",
            "query.fa",
        ]);
        let mo = MapOpt::default();
        assert!(use_disk_split_prefix_for_single_query(&cli, &mo));

        let mut mo = MapOpt::default();
        mo.flag |= MapFlags::FRAG_MODE;
        assert!(!use_disk_split_prefix_for_single_query(&cli, &mo));
    }

    #[test]
    fn plain_mapping_streaming_covers_all_query_shapes_without_split_prefix() {
        let cli = Cli::parse_from(["minimap2-pure-rs", "ref.fa", "query.fa"]);
        assert!(can_stream_plain_mapping(&cli));

        let cli = Cli::parse_from(["minimap2-pure-rs", "ref.fa", "q1.fa", "q2.fa"]);
        assert!(can_stream_plain_mapping(&cli));

        let cli = Cli::parse_from([
            "minimap2-pure-rs",
            "--split-prefix",
            "tmp",
            "ref.fa",
            "q.fa",
        ]);
        assert!(!can_stream_plain_mapping(&cli));

        let cli = Cli::parse_from(["minimap2-pure-rs", "ref.fa"]);
        assert!(!can_stream_plain_mapping(&cli));
    }

    #[test]
    fn query_dispatch_matches_upstream_fragment_gate() {
        let mo = MapOpt::default();
        assert_eq!(query_dispatch(1, &mo), QueryDispatch::IndependentSingle);
        assert_eq!(query_dispatch(2, &mo), QueryDispatch::IndependentSingle);
        assert_eq!(query_dispatch(3, &mo), QueryDispatch::IndependentSingle);

        let mut mo = MapOpt::default();
        mo.flag |= MapFlags::FRAG_MODE;
        assert_eq!(query_dispatch(1, &mo), QueryDispatch::FragmentGrouped);
        assert_eq!(query_dispatch(2, &mo), QueryDispatch::MultiFileFragment);
        assert_eq!(query_dispatch(3, &mo), QueryDispatch::MultiFileFragment);
    }

    #[test]
    fn sr_mode_rejects_more_than_two_query_files() {
        let cli = Cli::parse_from(["minimap2-pure-rs", "-x", "sr", "ref.fa", "q1", "q2", "q3"]);
        let mut mo = MapOpt::default();
        mo.flag |= MapFlags::SR | MapFlags::FRAG_MODE;

        assert!(validate_query_files(&cli, &mo).is_err());

        let cli = Cli::parse_from([
            "minimap2-pure-rs",
            "--frag",
            "yes",
            "ref.fa",
            "q1",
            "q2",
            "q3",
        ]);
        let mut mo = MapOpt::default();
        mo.flag |= MapFlags::FRAG_MODE;
        assert!(validate_query_files(&cli, &mo).is_ok());
    }

    #[test]
    fn split_part_metadata_uses_cumulative_offsets_and_alt_flags() {
        let mut merged = MmIdx::new(10, 5, 14, crate::flags::IdxFlags::empty());
        let part1 =
            MmIdx::build_from_str(10, 5, false, 14, &[b"ACGT" as &[u8]], Some(&["r1"])).unwrap();
        let mut part2 =
            MmIdx::build_from_str(10, 5, false, 14, &[b"ACGTAC" as &[u8]], Some(&["r2"])).unwrap();
        part2.seqs[0].is_alt = true;
        part2.n_alt = 1;

        append_split_part_metadata(&mut merged, &part1);
        append_split_part_metadata(&mut merged, &part2);

        assert_eq!(merged.seqs[0].offset, 0);
        assert_eq!(merged.seqs[1].offset, 4);
        assert_eq!(merged.n_alt, 1);
        assert!(merged.seqs[1].is_alt);
    }

    #[test]
    fn no_seq_index_rejects_reference_sequence_dependent_output() {
        let (_io, mo) = opts(&["-a"]);
        assert!(output_needs_ref_seq(&mo));

        let (_io, mo) = opts(&["-c"]);
        assert!(output_needs_ref_seq(&mo));

        let (_io, mo) = opts(&["--cs"]);
        assert!(output_needs_ref_seq(&mo));

        let (_io, mo) = opts(&["--MD"]);
        assert!(!output_needs_ref_seq(&mo));

        let (_io, mo) = opts(&[]);
        assert!(!output_needs_ref_seq(&mo));
    }
}
