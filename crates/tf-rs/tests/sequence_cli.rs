use std::process::{Command, Output};
fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tf-sequence"))
        .env("RAYON_NUM_THREADS", "1")
        .args(args)
        .output()
        .unwrap()
}
#[test]
fn reload_in_new_process_matches_fitted_model_and_protects_checkpoints() {
    for kind in ["lstm", "gru", "attention", "encoder", "transformer"] {
        let path =
            std::env::temp_dir().join(format!("sequence-{}-{kind}.json", std::process::id()));
        let file = path.to_str().unwrap();
        let out = run(&["--model", kind, "--epochs", "10", "--save", file]);
        assert!(
            out.status.success(),
            "{kind} {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let log = String::from_utf8(out.stdout).unwrap();
        let field = |k: &str| {
            log.split_whitespace()
                .find_map(|s| s.strip_prefix(k))
                .unwrap()
                .parse::<f32>()
                .unwrap()
        };
        assert!(field("train_mse=") < field("initial_mse="), "{log}");
        assert!(field("test_mse=").is_finite());
        let out = run(&["--model", kind, "--load", file]);
        assert!(out.status.success());
        assert_eq!(
            String::from_utf8(out.stdout).unwrap().trim(),
            log.lines().last().unwrap()
        );
        let before = std::fs::read(file).unwrap();
        assert!(!run(&["--save", file]).status.success());
        assert_eq!(std::fs::read(file).unwrap(), before);
        let wrong = if kind == "lstm" { "gru" } else { "lstm" };
        assert!(!run(&["--model", wrong, "--load", file]).status.success());
        std::fs::remove_file(path).unwrap();
    }
}
#[test]
fn malformed_sequence_arguments_return_errors() {
    assert!(run(&["--help"]).status.success());
    for args in [
        vec!["--model", "bad"],
        vec!["--values", "1,2"],
        vec!["--values", "NaN,1,0,0"],
        vec!["--epochs", "0"],
        vec!["--load", "model", "--seed", "3"],
    ] {
        let out = run(&args);
        assert!(
            !out.status.success() && !String::from_utf8_lossy(&out.stderr).contains("panicked")
        );
    }
}
