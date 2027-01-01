use std::{
    fs,
    process::{Command, Output},
};
fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tf-text"))
        .env("RAYON_NUM_THREADS", "1")
        .args(args)
        .output()
        .unwrap()
}
fn ok(args: &[&str]) -> String {
    let out = run(args);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}
#[test]
fn custom_text_cross_process_save_sample_resume_and_evaluate() {
    let dir = std::env::temp_dir().join(format!("tf-text-cli-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let files = [
        "train.txt",
        "eval.txt",
        "model.json",
        "resume.json",
        "control.json",
    ]
    .map(|name| dir.join(name));
    let [train, eval, model, resume, control] = files.each_ref().map(|p| p.to_str().unwrap());
    fs::write(train, "lá xanh\nlá vàng\n").unwrap();
    fs::write(eval, "lá đỏ\n").unwrap();
    let mut args = vec![
        "--train", train, "--steps", "3", "--save", model, "--eval", eval,
    ];
    let prompt = [
        "--prompt",
        "lá",
        "--seed",
        "7",
        "--temperature",
        "0.7",
        "--top-k",
        "10",
        "--top-p",
        "0.95",
        "--max-new-tokens",
        "5",
    ];
    args.extend(prompt);
    let log = ok(&args);
    assert!(log.contains("eval_loss=") && log.contains("step=3"));
    let mut reload = vec!["--load", model];
    reload.extend(prompt);
    assert!(log.ends_with(&ok(&reload)));
    let bytes = fs::read(model).unwrap();
    assert!(!run(&args).status.success());
    assert_eq!(bytes, fs::read(model).unwrap());
    assert!(
        ok(&["--resume", model, "--train", train, "--steps", "1", "--save", resume])
            .contains("step=4")
    );
    ok(&[
        "--train", train, "--steps", "4", "--save", control, "--seed", "7",
    ]);
    assert_eq!(fs::read(resume).unwrap(), fs::read(control).unwrap());
    for path in files {
        fs::remove_file(path).unwrap();
    }
    fs::remove_dir(dir).unwrap();
}
#[test]
fn invalid_options_return_diagnostics() {
    assert!(ok(&["--help"]).contains("--resume"));
    for args in [
        vec!["--load", "a", "--steps", "1"],
        vec!["--resume", "a"],
        vec!["--demo", "--train", "x"],
        vec!["--temperature", "NaN"],
        vec!["--top-p", "0"],
        vec!["--steps", "0"],
        vec!["--prompt"],
        vec!["--typo", "x"],
        vec!["--steps", "1", "--steps", "2"],
        vec![
            "--prompt",
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!",
        ],
    ] {
        let out = run(&args);
        let error = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && error.contains("tf-text:") && !error.contains("panicked"),
            "{args:?} {error}"
        );
    }
}
