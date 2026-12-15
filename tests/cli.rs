use minimap2::cli::run_cli_from;
use std::process::Command;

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
