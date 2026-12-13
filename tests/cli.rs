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
