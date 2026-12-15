use minimap2::cli::run_cli_from;
use std::process::Command;

#[test]
fn multipart_mapping_reuses_first_cutoff_and_rejects_stdin_replay() {
    let dir = tempfile::tempdir().unwrap();
    let mut state = 123u64;
    let mut sequence = |len| {
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                b"ACGT"[(state & 3) as usize] as char
            })
            .collect::<String>()
    };
    let first = sequence(800);
    let motif = sequence(400);
    std::fs::write(
        dir.path().join("ref"),
        format!(">first\n{first}\n>repeat\n{}\n", motif.repeat(20)),
    )
    .unwrap();
    std::fs::write(dir.path().join("single"), format!(">first\n{first}\n")).unwrap();
    std::fs::write(dir.path().join("query"), format!(">read\n{motif}\n")).unwrap();

    let command = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_minimap2-pure-rs"));
        cmd.current_dir(dir.path()).args(["-t1", "-I", "500"]);
        cmd
    };
    for split_args in [&[][..], &["--split-prefix", "parts"][..]] {
        let output = command()
            .args(split_args)
            .args(["ref", "query"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");

        let permissive = command()
            .args(split_args)
            .args(["--ds", "-f", "100", "ref", "query"])
            .output()
            .unwrap();
        assert!(permissive.status.success(), "{permissive:?}");
        assert!(String::from_utf8_lossy(&permissive.stdout).contains("\trepeat\t"));

        let stdin_result = command()
            .args(split_args)
            .args(["ref", "-"])
            .stdin(std::fs::File::open(dir.path().join("query")).unwrap())
            .output()
            .unwrap();
        assert_eq!(stdin_result.status.code(), Some(1), "{stdin_result:?}");
        assert!(stdin_result.stdout.is_empty());
        assert!(String::from_utf8_lossy(&stdin_result.stderr).contains("stdin cannot be replayed"));
    }

    let single = command()
        .args(["-v0", "--paf-no-hit", "single", "-"])
        .stdin(std::fs::File::open(dir.path().join("query")).unwrap())
        .output()
        .unwrap();
    assert!(single.status.success(), "{single:?}");
    assert!(!single.stdout.is_empty(), "{single:?}");
    assert!(single.stderr.is_empty(), "{single:?}");

    let disk_single = command()
        .args(["--split-prefix", "parts", "single", "-"])
        .stdin(std::fs::File::open(dir.path().join("query")).unwrap())
        .output()
        .unwrap();
    assert_eq!(disk_single.status.code(), Some(1), "{disk_single:?}");
    assert!(String::from_utf8_lossy(&disk_single.stderr).contains("stdin cannot be replayed"));

    let indexed = command()
        .args(["-H", "-d", "hpc.mmi", "single"])
        .output()
        .unwrap();
    assert!(indexed.status.success(), "{indexed:?}");
    let hpc = command()
        .args(["--qstrand", "hpc.mmi", "query"])
        .output()
        .unwrap();
    assert_eq!(hpc.status.code(), Some(1), "{hpc:?}");
    assert!(String::from_utf8_lossy(&hpc.stderr).contains("homopolymer-compressed index"));
}

#[test]
fn split_fragments_use_every_reference_part_and_reject_oversized_groups() {
    let dir = tempfile::tempdir().unwrap();
    let mut state = 143u64;
    let mut sequence = || {
        (0..3000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                b"ACGT"[(state & 3) as usize] as char
            })
            .collect::<String>()
    };
    let first = sequence();
    let second = sequence();
    std::fs::write(
        dir.path().join("ref"),
        format!(">first\n{first}\n>second\n{second}\n"),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("r1"),
        format!(">pair/1\n{}\n", &second[200..350]),
    )
    .unwrap();
    let mut mate = second.as_bytes()[450..600].to_vec();
    minimap2::seq::revcomp_ascii(&mut mate);
    std::fs::write(
        dir.path().join("r2"),
        format!(">pair/2\n{}\n", String::from_utf8(mate).unwrap()),
    )
    .unwrap();

    let command = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_minimap2-pure-rs"));
        cmd.current_dir(dir.path());
        cmd
    };
    let build = command()
        .args(["-x", "sr", "-I", "1k", "-d", "ref.mmi", "ref"])
        .output()
        .unwrap();
    assert!(build.status.success(), "{build:?}");
    assert!(minimap2::aligner::Aligner::builder()
        .index(dir.path().join("ref.mmi").to_str().unwrap())
        .build()
        .err()
        .is_some_and(|e| e.contains("single-part")));

    for reference in ["ref.mmi", "-"] {
        let mut mapper = command();
        if reference == "-" {
            mapper.stdin(std::fs::File::open(dir.path().join("ref")).unwrap());
        }
        let result = mapper
            .args([
                "-x",
                "sr",
                "-I",
                "1k",
                "-c",
                "--split-prefix",
                "parts",
                reference,
                "r1",
                "r2",
            ])
            .output()
            .unwrap();
        assert!(result.status.success(), "{result:?}");
        let paf = String::from_utf8(result.stdout).unwrap();
        let refs: Vec<_> = paf
            .lines()
            .filter_map(|line| line.split('\t').nth(5))
            .collect();
        assert_eq!(refs, ["second", "second"], "{paf}");
    }

    let without_cigar = command()
        .args([
            "-x",
            "sr",
            "-I",
            "1k",
            "--ds",
            "--split-prefix",
            "parts",
            "ref",
            "r1",
            "r2",
        ])
        .output()
        .unwrap();
    assert!(without_cigar.status.success(), "{without_cigar:?}");
    let paf = String::from_utf8(without_cigar.stdout).unwrap();
    assert_eq!(paf.lines().count(), 2, "{paf}");
    assert!(!paf.contains("\tds:Z:"), "{paf}");

    let oversized = format!(">frag\n{}\n", &second[..80]).repeat(minimap2::types::MM_MAX_SEG + 2);
    std::fs::write(dir.path().join("oversized"), oversized).unwrap();
    let error = command()
        .args(["-x", "sr", "-c", "ref", "oversized"])
        .output()
        .unwrap();
    assert_eq!(error.status.code(), Some(1), "{error:?}");
    assert!(String::from_utf8_lossy(&error.stderr).contains("too many query segments"));
}

#[test]
fn cli_returns_to_caller() {
    // A regression can exit the test process, even with status 0 for --help.
    // Run the calls in a child and check that it reaches the last line.
    const CHILD: &str = "MINIMAP2_TEST_CLI_CHILD";
    const DONE: &str = "all CLI calls returned";
    if std::env::var_os(CHILD).is_some() {
        assert_eq!(run_cli_from(["mm", "--help"]), 0);
        assert_eq!(run_cli_from(["mm", "--version"]), 0);
        assert_eq!(run_cli_from(["mm", "--invalid-option"]), 2);
        println!("{DONE}");
        return;
    }

    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "cli_returns_to_caller", "--nocapture"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(
        output.status.success() && String::from_utf8_lossy(&output.stdout).contains(DONE),
        "CLI did not return to its caller: {output:?}"
    );
}

#[test]
fn embedded_output_does_not_redirect_the_callers_stdout() {
    // Check both the CLI's output and the host's next write in a child so a
    // regression cannot redirect the rest of the test runner's output.
    const CHILD: &str = "MINIMAP2_OUTPUT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        assert_eq!(
            run_cli_from(["mm", "-a", "-o", "out.sam", "ref", "query"]),
            0
        );
        assert_eq!(
            run_cli_from([
                "mm",
                "--paf-no-hit",
                "--split-prefix",
                "parts",
                "-o",
                "out.paf",
                "ref",
                "query"
            ]),
            0
        );
        assert_eq!(run_cli_from(["mm", "-o", "failed", "missing"]), 1);
        assert_eq!(
            run_cli_from(["mm", "--paf-no-hit", "-o", "-", "ref", "query"]),
            0
        );
        println!("back in the caller");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("ref"), ">ref\nX\n").unwrap();
    std::fs::write(dir.path().join("query"), ">query\nX\n").unwrap();
    let child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "embedded_output_does_not_redirect_the_callers_stdout",
            "--nocapture",
        ])
        .current_dir(dir.path())
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(child.status.success(), "{child:?}");
    let paf = std::fs::read_to_string(dir.path().join("out.paf")).unwrap();
    assert!(paf.starts_with("query\t1\t"), "{paf}");
    let sam = std::fs::read_to_string(dir.path().join("out.sam")).unwrap();
    assert!(
        sam.contains("@SQ\tSN:ref") && sam.contains("\nquery\t"),
        "{sam}"
    );
    assert!(std::fs::read(dir.path().join("failed")).unwrap().is_empty());
    let stdout = String::from_utf8(child.stdout).unwrap();
    assert!(
        stdout.matches("query\t1\t").count() == 1 && stdout.contains("back in the caller"),
        "{stdout}"
    );
    assert!(!stdout.contains("@SQ"));
}

#[test]
fn strict_fastq_is_opt_in_for_queries_and_reference_inputs() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("ref"), ">ref\nX\n").unwrap();
    std::fs::write(dir.path().join("bad"), "@broken\nXX\n+\n!\n").unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_minimap2-pure-rs"))
            .current_dir(dir.path())
            .args(args)
            .output()
            .unwrap()
    };
    let default = run(&["ref", "bad"]);
    assert!(default.status.success());
    assert!(String::from_utf8_lossy(&default.stderr).contains("[WARNING]"));
    for args in [
        &["--strict-fastq", "ref", "bad"][..],
        &["--strict-fastq", "-a", "-Q", "ref", "bad"],
        &["--strict-fastq", "--frag=yes", "ref", "ref", "bad"],
        &["--strict-fastq", "--split-prefix", "part", "ref", "bad"],
        &["--strict-fastq", "-d", "index", "bad"],
    ] {
        let result = run(args);
        assert_eq!(result.status.code(), Some(1), "{args:?}: {result:?}");
        assert!(
            String::from_utf8_lossy(&result.stderr).contains("broken"),
            "{result:?}"
        );
    }
}

#[cfg(unix)]
#[test]
fn failing_stderr_is_best_effort_but_failing_stdout_returns_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("ref");
    std::fs::write(&input, ">ref\nX\n").unwrap();
    let broken_pipe = || {
        let (reader, writer) = std::os::unix::net::UnixStream::pair().unwrap();
        drop(reader);
        std::os::fd::OwnedFd::from(writer)
    };
    let run = |fail_output| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_minimap2-pure-rs"));
        cmd.stderr(broken_pipe());
        if fail_output {
            cmd.stdout(broken_pipe());
        }
        cmd.arg("-a").arg(&input).arg(&input).output().unwrap()
    };
    assert!(run(false).status.success());
    assert_eq!(run(true).status.code(), Some(1));
}
