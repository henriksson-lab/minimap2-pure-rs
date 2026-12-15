# Minimap2 v2.31 translation audit

The Rust port targets upstream C minimap2 v2.31 at `3c28777e7e2dcc90f825de1b9f17a89cca7d4452`. This audit used pristine C source from that commit. The local C checkout contains instrumentation changes. The Rust baseline was `3c429a1e14e6b9516b8f1b660b6db9537ebe11f9` plus the hardening described below.

## Translation parity

The port has broad mapping parity on the tested inputs. The pinned release and the Rust port differ in supported options, input handling, and some output details. The fixture matrix exercises mapping, splicing, paired and grouped fragments, split indexes, and standard MMI interoperability in both directions. Its SAM and selected PAF comparisons normalize fields, so each pass establishes the equality stated by that case.

| Difference | Evidence and impact |
|---|---|
| Splice-score input | Pinned C accepts `--spsc`, `--spsc-scale`, and `--spsc0` and uses the resulting scores in splice alignment. Rust rejected `--spsc-scale=1.0` in a CLI comparison. Some Rust kernels already accept splice scores. The missing pieces are loading and mapping-path wiring. See upstream `main.c` and `align.c`, and [Rust CLI](src/cli.rs) and [alignment kernels](src/align/ksw2.rs). |
| Concatenated gzip | The audited Rust build omitted records after the first gzip member. The release follow-up shares a multi-member decoder across FASTA/FASTQ, ALT and junction input and handles short reads during magic detection. [Sequence reader](src/bseq.rs). |
| SAM header identity | C emits version `2.31-r1302` and Rust emits `2.31-rs` in `@PG`. Raw SAM differs even when the alignment records agree. [SAM header](src/format/sam.rs) and [Rust version](src/types.rs). |
| Allocator control | C uses `--cap-kalloc` to decide when to release its arena. Rust accepts and stores the value and manages memory differently. The option provides no equivalent Rust memory bound. [Rust CLI](src/cli.rs) and [options](src/options.rs). |
| Index encoding and metadata | The standard MMI path is interoperable on the fixture matrix. Two Rust dumps of the same reference had different byte hashes because bucket entries follow hash table iteration order. Two C dumps matched one another. The explicit Rust extension format supports private ALT and JUMP trailers. The current CLI calls the standard writer before applying annotations, so the README's claim that `-d --alt` persists ALT flags does not describe that CLI path. [Index format](src/index/io.rs), [CLI](src/cli.rs), and [README](README.md). |
| Upstream development branch | The observed upstream `master` was one commit beyond v2.31 and adds opt-in `--adaptive` chaining. That feature belongs to a newer snapshot. [Upstream comparison](https://github.com/lh3/minimap2/compare/v2.31...master). |

The historical splice divergences in TODO.md predate the current snapshot. The current port passed the annotated 5,000-read yeast comparison against pristine C for exact PAF and SAM core fields.

## Hardening applied in this audit

- The embeddable CLI returns the parse status to its caller, reports an index reopen failure, and checks the result of stdout redirection. This overlaps PR #4's CLI behavior. The binary passes OS-native arguments to the parser.
- The CLI and current index builders reject sketch sizes outside the implemented range. Option validation sums gap penalties in a wider integer type. The file-based builder reports thread startup and worker failures through its existing I/O result.
- MMI loading uses checked size calculations and grows large arrays and the bucket table as the input is read. A truncated magic prefix is an error. The optional `validateinput` Cargo feature also checks sketch parameters, bucket ranges, and reference positions. Multi-hit positions are checked as each chunk arrives. Singleton positions and bucket ranges are checked while inserting the hash entries. Reference getters use their existing `-1` error sentinel for inverted ranges or missing packed bases. In-memory construction uses its existing `None` result for invalid sketch parameters and too few names. The high-level aligner declines to enable CIGAR on a sequence-free index.
- Mapping paths propagate thread pool creation failures through their existing I/O results. Empty segments no longer reach the nonempty sketch routine when mapped together with nonempty reads.
- The public skeleton alignment function checks the supplied query length before touching its mutable outputs. It leaves them alone on a length mismatch, as its current return type cannot report an error.

## Work identified in 0.5.4

| Priority | Finding | Error-handling work |
|---|---|---|
| P0 | Safe public low-level kernels trust raw matrix dimensions and encoded sequence bytes before unchecked reads. This is reachable through direct library calls to `ksw_ll_i16`, `ksw_extz2`, and `ksw_exts2_rot`, among others. This can cause undefined behavior in optimized builds. [Scalar and local kernels](src/align/ksw2.rs) and [SIMD dispatch](src/align/ksw2_simd.rs). | Validate lengths, alphabet symbols, and matrix dimensions at the public boundary before unsafe code. Add checked entry points returning a typed error when API changes are allowed. The legacy wrappers still need a defined failure behavior. |
| P1 | Scalar DP can exhaust a narrow band on unequal sequence lengths. Its row slice and, for dual-gap DP, best-column lookup assume an in-band column. [Scalar kernels](src/align/ksw2.rs). | Compare with C's band exhaustion and Z-drop behavior. Return the corresponding DP state inside the current API and exercise forced scalar dispatch on asymmetric inputs. |
| P1 | Public `MmIdx`, `MapOpt`, and `AlignReg` state is mutable. Direct calls can still reach invalid buckets, out-of-range reference IDs, negative or inconsistent anchor spans, and unchecked scoring or length arithmetic. Fragment segment IDs are encoded in eight bits. [Index](src/index/mod.rs), [mapping](src/map.rs), and [skeleton alignment](src/align/mod.rs). | Use checked construction and fallible `try_map`, `try_map_named`, `try_map_frag_queries`, and `try_align_skeleton` entry points. Validate coordinate ranges, scoring values, query sums and segment counts before mutation or narrowing. Audit the legacy `MmIdx::new` constructor independently. |
| P1 | Reference getters on `Aligner` index directly. CIGAR decode unwraps the opcode, and public PAF/SAM formatters trust record reference IDs and clipping or CIGAR fields. [High-level aligner](src/aligner.rs), [CIGAR](src/types.rs), [PAF](src/format/paf.rs), and [SAM](src/format/sam.rs). | Add fallible getters and decoding, and validated PAF/SAM formatting methods. State what index and record invariants the legacy methods require. |
| P1 | Split-file readers allocate from serialized counts, and the public merge function uses unchecked RID arithmetic. Split mapping internally serializes into memory and uses `expect` on the round trip. [Split I/O](src/index/split.rs) and [pipeline](src/pipeline.rs). | Use the existing I/O results for checked, incremental reads. Either move the in-memory records directly with the same CIGAR filtering or propagate checked serialization. Add a fallible public merge with checked RID shifts. |
| P1 | Sorting index buckets initializes the implicit global Rayon pool if needed. Under a process thread limit, that initialization panicked before it could return through the index builder. [Index post-processing](src/index/mod.rs). | Use a fallibly created pool with a deliberate lifetime, or fall back to serial bucket sorting when threads are unavailable. Measure build throughput and avoid creating a full pool for every index part. |
| P2 | Diagnostic writes through `eprintln!` can panic on a failing stderr. The embedded CLI's Unix `-o` redirects process-wide stdout. A malformed FASTQ quality record is warned about and treated as end-of-input to mirror C. [CLI](src/cli.rs), [pipeline](src/pipeline.rs), and [FASTQ parser](src/bseq.rs). | Pass explicit writers internally and handle diagnostic failures. A strict FASTQ mode should surface `InvalidData` while keeping the legacy CLI's C-compatible behavior available. |

Release builds use `panic = "abort"`. A library consumer's final build profile controls how its binary handles panics. Ordinary allocation failures can still abort where allocations are infallible. The fixes here handle specific boundaries and do not establish panic freedom or a memory bound for arbitrary inputs.

## 0.6.0 follow-up

The crate now validates public KSW calls, handles exhaustion in the banded scalar kernels, exposes checked mapping and formatting, and reads split files incrementally. Index bucket sorting can fall back to serial execution. The embedded CLI owns its output writer and provides opt-in strict FASTQ parsing. The direct banded scalar splice routine remains a Rust library variant. CLI splice dispatch follows upstream's unbanded kernel.

Checked library APIs validate explicitly supplied state. `validateinput` adds packed-base validation to MMI loading and CIGAR span checks to disk split merging. Legacy raw mapping and formatting entry points still expect consistent indexes, options, and records.

Both feature configurations passed the Rust test suite, with the fixture-gated tests left ignored. The default release build passed all 71 cases against pristine C v2.31.

On Linux x86-64, alternating release runs used 4.6% more CPU time for yeast index construction, 1.3% more for mapping 10,000 paired short reads to PAF with CIGAR, 1.7% more for the same reads to SAM, and 2.2% more for 5,000 annotated yeast RNA reads to PAF. These are medians of the per-pair changes versus 0.5.4, with nine pairs for indexing and short reads and seven for splice mapping. Elapsed times varied with host contention. Index profiles concentrated in sketching and radix sorting in both builds. A separate set of 100,000 paired reads and the yeast splice and disk-split runs produced matching alignment outputs between versions after excluding the SAM program line.

### MIRAI audit

MIRAI 1.1.12 (`aae0a56`) ran on Linux x86-64 with `nightly-2025-01-10`. The full solver-backed library run stopped at a Z3 bit-vector width error. Focused solver-backed checks completed without diagnostics for KSW input checks, widened score comparisons, packed-base validation, and the final record validator. Mapping and skeleton alignment analyses hit body time limits and reported an unresolved pointer-offset diagnostic in `core`. The split merge reached the same Z3 error and was checked again with the fallback solver.

Audit follow-up changed the CIGAR validator to consume checked remaining spans, made SIMD traceback offsets relative to their row, widened the split-hit DP score comparison, and guarded the `u32` radix counters for very large slices. The solver-free library pass reached 523 analysis roots before the crate time limit and emitted 359 diagnostics. Most report possible overflow or bounds errors in paths that assume valid input. Two deallocation diagnostics pointed to safe consumption of owned junction strings, where source inspection found no retained reference. The timeouts and unresolved diagnostics limit the audit's coverage.

### Parallel review fixes

- Fragment split mapping reads each reference part once and applies runtime annotations to every part. The single-index `Aligner` reports multipart MMI input as an error. Disk split mapping reports unsupported reference-dependent output flags before it writes alignment records.
- Fragment mapping checks the 255-segment limit and rejects multi-segment `QSTRAND` in fallible entry points. Paired orientation applies only to two-read groups, and mapping hashes the original first read name.
- Split merging checks counts before ranking, with CIGAR span checks under `validateinput`. Checked formatters reject record delimiters in names, and a one-block BED12 row contributes zero introns.
- Scalar affine extension handles leading gaps and records the peak with Z-drop disabled. Single-gap SIMD traceback honors `RIGHT`. Inversion realignment validates coordinates before slicing, and matrix generation has fallible entry points.

### Second parallel review

- Dual-gap SIMD honors transition-specific scoring. The scalar single- and dual-gap extensions use the same anti-diagonal recurrence and traceback rules as C. Single-gap approximate Z-drop starts after the first cell, and dual-gap approximate Z-drop includes it. Splice extension uses neutral motif scores when no strand is selected.
- Plain multipart mapping and disk split reuse the minimizer cutoff from the first part. Index readers read complete extension markers across buffer boundaries and surface invalid part markers as I/O errors. Disk split and plain multipart CLI mapping reject query stdin when they need to reopen it.
- Unmapped fragments retain their repeat length and chaining gap. QSTRAND uses radix sorting for reverse anchors and is rejected for indexes built with homopolymer compression.
- Mapping validates score ranges before alignment. Paired distances, short-read extension bounds, and SDUST handle large options without overflowing. Difference tags require readable reference bases. NT4 reverse complement preserves the ambiguous base, and `try_mm_sketch` reports invalid parameters without changing its output vector.
- The default and all-feature suites passed, with 341 and 343 unit tests respectively. The release binary passed all 71 fixture cases and five transition-scoring comparisons against pinned C. Randomized direct kernel comparisons matched C across 60,000 extension calls and 10,000 x86 local-alignment calls.
- In seven alternating x86-64 release runs per workload, median paired CPU time changed by −0.4% for 10,000 paired short reads, +0.3% for 1,000 ONT reads, and +1.3% for 5,000 annotated RNA reads compared with the build before the second review. All three produced identical PAF output. The CPU-time distributions overlapped, and elapsed times varied with contention.
- In paired measurements of direct scalar extension, the updated recurrence used 1.16–2.59 times the previous CPU time for 240-base inputs and 0.49–0.54 times for 8,000-base inputs with a 50-base band.

The second MIRAI run used `validateinput`. Within the time budget, the solver-backed library pass reached 93 analysis roots and emitted 102 warnings. The solver-free pass reached 441 roots and emitted 397 warnings. Focused checks of mapping option validation, difference-tag reference fetching, paired secondary filtering, and CLI index compatibility completed without diagnostics. The MMI extension check could not resolve the generic reader call. Sketching and disk merge hit body time limits. SDUST hit a solver bit-vector error. MIRAI crashed when it analyzed the const-generic scalar extension directly, and checks through its two public entry points timed out during body analysis.

The portable 16-bit local-alignment fallback now uses upstream's striped recurrence, score saturation, and endpoint tie rules. It matched pinned C and the existing x86 path in 20,000 randomized comparisons, with additional fixed cases for saturation and padded lanes. Direct portable-kernel benchmarks on x86-64 took 1.32 times the old median elapsed time at length 120 and 1.23 times at length 512. Focused MIRAI analysis timed out on the kernel and its checked entry point.

## Verification

- Linux x86_64 with Rust 1.98.1. The hardened code passed 305 unit tests, 32 integration test entries, and two doctests. Some existing integration entries skip internally when their optional fixtures or expected release binary are absent.
- The hardened binary passed all 71 cases in `scripts/parity_matrix.py` against pristine C v2.31.
- `cargo check --features tracehash-deep` passed with the locked dependencies.
- A library caller continued after CLI help, invalid arguments, and an out-of-range k-mer size. A separate Linux harness confirmed that paired PAF returns errors when starting the Rayon worker, writer, or reader fails. Successful sequential and pipelined PAF output matched.
- An isolated MMI load benchmark used a warm 310 MiB index written by C v2.31 from 12 copies of a yeast reference with distinct contig names. In nine alternating runs per optimized build, the median load was 409 ms with default features and 460 ms with `validateinput`. This measures index loading on one repeat-heavy input.
- For 0.5.4, validation precomputes each reference's packed position limit. On single-contig indexes, a chunk's maximum packed position also checks that every reference ID is zero. In 11 alternating release loads of each warm C-written index, the median changed from 428 to 419 ms on the 310 MiB multi-contig index, from 206 to 197 ms on a 154 MiB repeat-heavy single-contig index, and stayed at 40 ms on a 15.5 MiB E. coli index. These compare validation-enabled builds before and after the optimization.
