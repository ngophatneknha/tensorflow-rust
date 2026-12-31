//! Native training and evaluation for numeric CSV files or the bundled Iris data.
#![forbid(unsafe_code)]
#[path = "tabular/bundle.rs"]
mod bundle;
#[path = "tabular/search.rs"]
mod search;
use bundle::{Bundle, Output};
use std::{collections::BTreeMap, env, error::Error, fs, path::Path, process::ExitCode};
use tf_rs::keras::{Activation, Adam, Dense, Sequential, SparseCategoricalCrossentropy};
use tf_rs::ml::{
    datasets::{from_csv, from_csv_with_missing, load_iris, IRIS_NAMES},
    metrics::*,
    preprocessing::{ImputeStrategy, UnknownCategory},
    *,
};
use tf_rs::{set_global_seed, Tensor};

type Outcome<T> = std::result::Result<T, Box<dyn Error>>;

const HELP: &str = "tf-tabular [--csv PATH] [--header] [--model NAME] [--pca K] [--save FILE]
tf-tabular --load FILE --csv FEATURES [--header]

Train and evaluate on CPU or apply a saved model to feature-only rows.
Without --csv use Iris (R. A. Fisher, 1936, UCI, CC BY 4.0).
Source https://doi.org/10.24432/C56C76, bezdekIris.data

  --csv PATH       Unquoted numeric features. For supervised training add a final target.
  --header         Read column names, checked in order during inference
  --model NAME     forest (default), tree, knn, bayes, mlp, logistic, svm, svm-rbf,
                   boost, ada, extra, hist (classification), linear, ridge, boost-reg,
                   hist-reg (regression), pca
  --pca K          Number of principal components. Standalone PCA defaults to two.
  --impute METHOD  Fill empty CSV fields with mean, median or mode learned on training rows
  --one-hot LIST   Expand numeric category columns, e.g. 1,3 (one-based). Unseen levels give zeros
  --degree D       Add monomials up to degree D before scaling or PCA (no constant)
  --grid LIST      Candidate values for logistic L2, svm/svm-rbf C, knn k or ridge alpha
  --folds K        Inner validation folds for --grid (default 5)
  --trials N       Sample N entries of --grid without replacement using --seed
  --save FILE      Write a new JSON file with the fitted model and preprocessing
  --load FILE      Print predictions from a saved file without retraining
  --test-size F    Fraction held out for evaluation (default 0.2)
  --seed N         Nonnegative integer (default 42)
  --version        Print package version
  --help           Show usage

Examples
  tf-tabular --model logistic --pca 2 --save iris.json
  tf-tabular --load iris.json --csv features.csv
  tf-tabular --model svm-rbf --seed 7
  tf-tabular --csv data.csv --header --model boost-reg";

#[derive(Clone)]
struct Options {
    impute: Option<ImputeStrategy>,
    one_hot: Vec<usize>,
    degree: Option<usize>,
    grid: Option<Row>,
    folds: Option<usize>,
    trials: Option<usize>,
    parameter: Option<f64>,
    model: String,
    seed: u64,
    fraction: f64,
    header: bool,
    csv: Option<String>,
    pca: Option<usize>,
    save: Option<String>,
    load: Option<String>,
}

fn schema(text: &str, supervised: bool) -> Outcome<Vec<String>> {
    let line = text
        .lines()
        .find(|s| !s.trim().is_empty() && !s.trim_start().starts_with('#'))
        .ok_or("empty header")?;
    let mut columns = line
        .split(',')
        .map(|s| s.trim().to_owned())
        .collect::<Vec<_>>();
    if columns.iter().any(|s| s.is_empty())
        || columns
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != columns.len()
    {
        return Err("header names must be distinct and nonempty".into());
    }
    if supervised {
        columns.pop();
    }
    Ok(columns)
}

fn features(text: &str, header: bool, missing: bool) -> Outcome<Vec<Row>> {
    let mut input = text
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty() && !line.trim_start().starts_with('#'));
    if header {
        input.next();
    }
    let mut x = Vec::new();
    for (i, line) in input {
        let row = line
            .split(',')
            .map(|s| {
                if missing && s.trim().is_empty() {
                    return Ok(f64::NAN);
                }
                s.trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| format!("invalid number on line {}", i + 1))
            })
            .collect::<std::result::Result<Row, _>>()?;
        x.push(row);
    }
    if x.is_empty() {
        return Err("expected at least one feature row".into());
    }
    Ok(x)
}

fn print_values(model: &Bundle, x: &[Row]) -> Outcome<()> {
    match model.predict(x)? {
        Output::Labels(ids) => {
            for id in ids {
                println!("{}", model.names()[id]);
            }
        }
        Output::Values(y) => {
            for v in y {
                println!("{v}");
            }
        }
        Output::Components(z) => {
            for row in z {
                println!(
                    "{}",
                    row.iter().map(f64::to_string).collect::<Vec<_>>().join(",")
                );
            }
        }
    }
    Ok(())
}

fn run() -> Outcome<()> {
    let mut args = env::args().skip(1);
    let mut opts = Options {
        impute: None,
        one_hot: vec![],
        degree: None,
        grid: None,
        trials: None,
        folds: None,
        parameter: None,
        model: "forest".into(),
        seed: 42,
        fraction: 0.2,
        header: false,
        csv: None,
        pca: None,
        save: None,
        load: None,
    };
    let mut training_flags = false;
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        training_flags |= !matches!(flag.as_str(), "--csv" | "--header" | "--load");
        match flag.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "-V" | "--version" => {
                println!("tf-tabular {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            "--model" => opts.model = value()?,
            "--seed" => {
                opts.seed = value()?
                    .parse()
                    .map_err(|_| "expected a nonnegative integer seed")?
            }
            "--test-size" => {
                opts.fraction = value()?
                    .parse()
                    .map_err(|_| "expected a fraction for --test-size")?
            }
            "--impute" => {
                opts.impute = Some(match value()?.as_str() {
                    "mean" => ImputeStrategy::Mean,
                    "median" => ImputeStrategy::Median,
                    "mode" => ImputeStrategy::MostFrequent,
                    _ => return Err("expected mean, median or mode".into()),
                })
            }
            "--one-hot" => {
                opts.one_hot = value()?
                    .split(',')
                    .map(|s| {
                        s.parse::<usize>()
                            .ok()
                            .and_then(|i| i.checked_sub(1))
                            .ok_or("expected positive column numbers")
                    })
                    .collect::<std::result::Result<_, _>>()?
            }
            "--degree" => opts.degree = Some(value()?.parse()?),
            "--grid" => {
                opts.grid = Some(
                    value()?
                        .split(',')
                        .map(str::parse)
                        .collect::<std::result::Result<_, _>>()?,
                )
            }
            "--trials" => opts.trials = Some(value()?.parse()?),
            "--folds" => opts.folds = Some(value()?.parse()?),
            "--csv" => opts.csv = Some(value()?),
            "--header" => opts.header = true,
            "--pca" => opts.pca = Some(value()?.parse().map_err(|_| "expected a PCA dimension")?),
            "--save" => opts.save = Some(value()?),
            "--load" => opts.load = Some(value()?),
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let content = opts.csv.as_ref().map(fs::read_to_string).transpose()?;
    let columns = if opts.header {
        Some(schema(
            content.as_deref().ok_or("--header requires --csv")?,
            opts.load.is_none() && opts.model != "pca",
        )?)
    } else {
        None
    };
    if let Some(path) = &opts.load {
        if training_flags {
            return Err("--load only accepts --csv and --header".into());
        }
        let bundle = Bundle::load(path)?;
        if columns.as_deref() != bundle.columns() {
            return Err(
                "expected the same feature names in training order and matching --header setting"
                    .into(),
            );
        }
        let x = features(
            content
                .as_deref()
                .ok_or("--load requires --csv with feature rows only")?,
            opts.header,
            bundle.accepts_missing(),
        )?;
        return print_values(&bundle, &x);
    }
    if let Some(path) = &opts.save {
        if Path::new(path).try_exists()? {
            return Err("output already exists, choose a new model filename".into());
        }
    }
    opts.validate_search()?;
    let bundle = if opts.model == "pca" {
        opts.pca.get_or_insert(2);
        let rows = if let Some(text) = content {
            features(&text, opts.header, opts.impute.is_some())?
        } else {
            load_iris()?.features().to_vec()
        };
        if let Some(cols) = &columns {
            if cols.len() != rows[0].len() {
                return Err("header width mismatch".into());
            }
        }
        let model = Bundle::projection(&rows, columns, &opts)?;
        print_values(&model, &rows)?;
        model
    } else if matches!(
        opts.model.as_str(),
        "linear" | "ridge" | "boost-reg" | "hist-reg"
    ) {
        let text = content
            .as_deref()
            .ok_or("regression requires --csv with a numeric target")?;
        let data = opts.read_csv(text, |s| s.parse::<f64>().ok().filter(|n| n.is_finite()))?;
        let (train, test) = data.train_test_split(opts.fraction, opts.seed)?;
        let model = opts.regressor(&train, columns)?;
        let Output::Values(pred) = model.predict(test.features())? else {
            return Err("expected regression".into());
        };
        let y = test.targets();
        let (mae, rmse, r2) = (
            mean_absolute_error(y, &pred)?,
            root_mean_squared_error(y, &pred)?,
            r2_score(y, &pred)?,
        );
        println!(
            "model={} seed={} train={} test={}",
            opts.model,
            opts.seed,
            train.len(),
            test.len()
        );
        println!("mae={mae:.6} rmse={rmse:.6} r2={r2:.6}");
        model
    } else {
        let (data, names) = if let Some(text) = content {
            let mut labels = BTreeMap::new();
            let mut names = Vec::new();
            let data = opts.read_csv(&text, |s| {
                if s.is_empty() {
                    return None;
                }
                Some(*labels.entry(s.to_owned()).or_insert_with(|| {
                    names.push(s.to_owned());
                    names.len() - 1
                }))
            })?;
            (data, names)
        } else {
            println!("Iris (Fisher, 1936), UCI, CC BY 4.0 https://doi.org/10.24432/C56C76");
            (load_iris()?, IRIS_NAMES.map(str::to_owned).to_vec())
        };
        if !(2..=4096).contains(&names.len()) {
            return Err("classification needs 2 to 4096 distinct labels".into());
        }
        let (train, test) = data.stratified_split(opts.fraction, opts.seed)?;
        let model = opts.classifier(&train, names, columns)?;
        let Output::Labels(pred) = model.predict(test.features())? else {
            return Err("expected classification".into());
        };
        let report = classification_report(test.targets(), &pred)?;
        println!(
            "model={} seed={} train={} test={}",
            opts.model,
            opts.seed,
            train.len(),
            test.len()
        );
        println!(
            "accuracy={:.6} macro_f1={:.6}",
            report.accuracy, report.macro_f1
        );
        println!("Confusion matrix (true rows, predicted columns in label order)");
        for (i, row) in report.confusion.iter().enumerate() {
            println!("{row:?}  {:?}", model.names()[report.labels[i]]);
        }
        model
    };
    if let Some(path) = opts.save {
        bundle.save(path)?;
    }
    Ok(())
}

fn network(x: &[Row], targets: &[usize], classes: usize, seed: u64) -> Outcome<[Vec<f32>; 4]> {
    set_global_seed(seed);
    let input = Dataset::new(x.to_vec(), targets.to_vec())?.to_tensor()?;
    let y = Tensor::from_1d(&targets.iter().map(|&v| v as f32).collect::<Vec<_>>());
    let mut model = Sequential::new();
    model
        .add(Dense::new(x[0].len(), 16, Activation::Relu))
        .add(Dense::new(16, classes, Activation::Linear));
    let history = model.fit(
        &input,
        &y,
        &SparseCategoricalCrossentropy::new(true),
        &mut Adam::new(0.01),
        60,
        16,
        true,
        false,
    )?;
    if history.losses.iter().any(|v| !v.is_finite()) {
        return Err("non-finite training loss".into());
    }
    let weights = model
        .trainable_variables()
        .iter()
        .map(|v| v.value().to_vec())
        .collect::<Result<Vec<_>>>()?;
    Ok(weights
        .try_into()
        .map_err(|_| "unexpected dense network parameters")?)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tf-tabular: {e}. Run tf-tabular --help for usage.");
            ExitCode::FAILURE
        }
    }
}
