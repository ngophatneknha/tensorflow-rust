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

#[test]
fn fresh_process_reproduces_predictions_and_checks_header() {
    let dir = std::env::temp_dir().join(format!("tabular-reload-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let train = dir.join("training.csv");
    let query = dir.join("query.csv");
    let saved = dir.join("trained.json");
    let path = saved.to_str().unwrap();
    std::fs::write(&train,"x,y,label\n0,0,low\n0,1,low\n1,1,low\n1,0,low\n0,2,low\n8,9,high\n9,8,high\n9,9,high\n8,8,high\n9,7,high\n").unwrap();
    std::fs::write(&query, "x,y\n0,0\n9,9\n").unwrap();
    let infer = || run(&["--load", path, "--csv", query.to_str().unwrap(), "--header"]);
    for model in [
        "ada", "extra", "hist", "logistic", "svm", "svm-rbf", "boost", "forest", "tree", "knn",
        "bayes", "mlp",
    ] {
        let out = run(&[
            "--model",
            model,
            "--header",
            "--csv",
            train.to_str().unwrap(),
            "--pca",
            "1",
            "--save",
            path,
        ]);
        assert!(
            out.status.success(),
            "{model}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        for _ in 0..2 {
            let out = infer();
            assert!(
                out.status.success(),
                "{model}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert_eq!(
                String::from_utf8(out.stdout)
                    .unwrap()
                    .lines()
                    .collect::<Vec<_>>(),
                ["low", "high"],
                "{model}"
            );
        }
        std::fs::remove_file(path).unwrap();
    }
    std::fs::write(
        &train,
        "x,y,z\n1,0,3\n2,0,5\n3,1,7\n4,2,9\n5,1,11\n6,0,13\n7,0,15\n8,0,17\n9,0,19\n10,1,21\n",
    )
    .unwrap();
    for model in ["linear", "ridge", "boost-reg", "hist-reg"] {
        let out = run(&[
            "--model",
            model,
            "--header",
            "--csv",
            train.to_str().unwrap(),
            "--save",
            path,
        ]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let out = infer();
        assert!(out.status.success());
        let values = String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(|s| s.parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(values.len(), 2);
        assert!(values[0] < values[1]);
        std::fs::write(&query, "y,x\n0,0\n9,9\n").unwrap();
        assert!(!infer().status.success());
        std::fs::write(&query, "x,y\n0,0\n9,9\n").unwrap();
        std::fs::remove_file(path).unwrap();
    }
    std::fs::remove_file(train).unwrap();
    std::fs::remove_file(query).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn standalone_pca_restores_projection_and_protects_existing_files() {
    let dir = std::env::temp_dir().join(format!("tabular-pca-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("data.csv");
    let model = dir.join("pca.json");
    let path = model.to_str().unwrap();
    let csv = input.to_str().unwrap();
    std::fs::write(&input, "x,y\n1,2\n3,4\n5,6\n").unwrap();
    let args = [
        "--model", "pca", "--csv", csv, "--header", "--pca", "1", "--save", path,
    ];
    let train = run(&args);
    assert!(
        train.status.success(),
        "{}",
        String::from_utf8_lossy(&train.stderr)
    );
    let original = std::fs::read(path).unwrap();
    assert!(!run(&args).status.success());
    assert_eq!(original, std::fs::read(path).unwrap());
    let infer = || run(&["--load", path, "--csv", csv, "--header"]);
    let result = infer();
    assert!(result.status.success());
    assert_eq!(result.stdout, train.stdout);
    assert_eq!(String::from_utf8(result.stdout).unwrap().lines().count(), 3);
    assert!(
        !run(&["--load", path, "--csv", csv, "--header", "--seed", "1"])
            .status
            .success()
    );
    for bad in ["x,y\n1,NaN", "x,y\n1,2,3", "x,x\n1,2", "x,y\n"] {
        std::fs::write(&input, bad).unwrap();
        assert!(!infer().status.success(), "{bad}");
    }
    std::fs::remove_file(input).unwrap();
    std::fs::remove_file(model).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn nested_csv_search_persists_preprocessing_and_refits_on_outer_training_rows() {
    let dir = std::env::temp_dir().join(format!("tabular-search-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let train = dir.join("train.csv");
    let query = dir.join("test.csv");
    let file = dir.join("model.json");
    std::fs::write(&train,"id,value,group\n1,0,a\n2,1,b\n1,2,a\n2,3,b\n1,,a\n2,5,b\n1,6,a\n2,7,b\n1,8,a\n2,9,b\n1,10,a\n2,11,b\n").unwrap();
    std::fs::write(&query, "id,value\n1,\n2,5\n3,1\n").unwrap();
    let out = run(&[
        "--model",
        "logistic",
        "--grid",
        "0.1,1,10",
        "--trials",
        "2",
        "--folds",
        "3",
        "--impute",
        "median",
        "--one-hot",
        "1",
        "--degree",
        "2",
        "--csv",
        train.to_str().unwrap(),
        "--header",
        "--save",
        file.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    assert_eq!(text.matches("cv_candidate=").count(), 2);
    assert!(text.contains("refit=9") && text.contains("train=9 test=3"));
    let out = run(&[
        "--load",
        file.to_str().unwrap(),
        "--csv",
        query.to_str().unwrap(),
        "--header",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap().lines().count(), 3);
    std::fs::write(
        &train,
        "x,y\n0,1\n1,2\n2,5\n3,10\n4,17\n5,26\n6,37\n7,50\n8,65\n9,82\n",
    )
    .unwrap();
    let out = run(&[
        "--model",
        "ridge",
        "--grid",
        "1,0,100",
        "--folds",
        "4",
        "--degree",
        "2",
        "--csv",
        train.to_str().unwrap(),
        "--header",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(
        text.contains("cv_best=0 ") && text.contains("r2=1.000000"),
        "{text}"
    );
    for path in [file, query, train] {
        std::fs::remove_file(path).unwrap();
    }
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn malformed_feature_and_search_flags_fail_cleanly() {
    for args in [
        vec!["--folds", "2"],
        vec!["--trials", "1"],
        vec!["--model", "knn", "--grid", "3.2"],
        vec!["--model", "svm", "--grid", "NaN"],
        vec!["--degree", "0"],
        vec!["--impute", "typo"],
        vec!["--one-hot", "0"],
        vec!["--model", "pca", "--grid", "2"],
    ] {
        let out = run(&args);
        assert!(
            !out.status.success() && !String::from_utf8_lossy(&out.stderr).contains("panicked"),
            "{args:?}"
        );
    }
}

#[test]
fn seeded_grid_repeats_and_preserves_outer_holdout() {
    for (model, grid) in [
        ("knn", "1,3,5"),
        ("svm", "0.5,1,2"),
        ("svm-rbf", "0.5,1,2"),
        ("logistic", "0.1,1,10"),
    ] {
        let args = [
            "--model", model, "--grid", grid, "--folds", "3", "--trials", "2", "--seed", "7",
        ];
        let a = run(&args);
        assert!(a.status.success(), "{}", String::from_utf8_lossy(&a.stderr));
        assert_eq!(a.stdout, run(&args).stdout);
        let s = String::from_utf8(a.stdout).unwrap();
        assert_eq!(s.matches("cv_candidate=").count(), 2);
        assert!(s.contains("refit=120") && s.contains("train=120 test=30"));
    }
}
