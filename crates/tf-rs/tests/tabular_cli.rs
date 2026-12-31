use std::process::{Command, Output};
fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tf-tabular"))
        .args(args)
        .output()
        .expect("launch tf-tabular")
}

#[test]
fn bundled_example_runs_without_an_interpreter() {
    for model in ["forest", "tree", "knn", "bayes", "mlp"] {
        let out = run(&["--model", model]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.contains("train=120 test=30"));
        assert!(text.contains("macro_f1="));
    }
    assert!(run(&["--help"]).status.success());
}

#[test]
fn cli_reads_user_csv_and_rejects_bad_options() {
    let file = std::env::temp_dir().join(format!("tf-tabular-{}.csv", std::process::id()));
    std::fs::write(&file, "x,y\n1,3\n2,5\n3,7\n4,9\n5,11\n6,13\n7,15\n8,17\n").unwrap();
    let path = file.to_str().unwrap();
    let out = run(&["--csv", path, "--header", "--model", "linear"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8(out.stdout)
        .unwrap()
        .contains("r2=1.000000"));
    std::fs::write(&file, "1,red\n2,red\n3,red\n4,blue\n5,blue\n6,blue\n").unwrap();
    let out = run(&["--csv", path, "--model", "tree"]);
    assert!(out.status.success());
    assert!(String::from_utf8(out.stdout).unwrap().contains("blue"));
    std::fs::write(&file, "1,2\n3,no,4\n").unwrap();
    let out = run(&["--csv", path]);
    assert!(!out.status.success());
    assert!(String::from_utf8(out.stderr).unwrap().contains("line 2"));
    std::fs::remove_file(file).unwrap();
    for args in [
        &["--seed", "-2"],
        &["--test-size", "1"],
        &["--model", "typo"],
        &["--model", "linear"],
    ] {
        let out = run(args);
        assert!(!out.status.success());
        assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked"));
    }
}
