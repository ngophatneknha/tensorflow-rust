//! Native training and evaluation for numeric CSV files or the bundled Iris data.
#![forbid(unsafe_code)]
use std::{collections::BTreeMap, env, error::Error, fs, process::ExitCode};
use tf_rs::keras::{Activation, Adam, Dense, Sequential, SparseCategoricalCrossentropy};
use tf_rs::ml::{
    datasets::{from_csv, load_iris, IRIS_NAMES},
    metrics::*,
    preprocessing::{StandardScaler, Standardized},
    *,
};
use tf_rs::{set_global_seed, Tensor};

type Outcome<T> = std::result::Result<T, Box<dyn Error>>;

const HELP: &str =
    "tf-tabular [--csv PATH] [--header] [--model NAME] [--test-size FRACTION] [--seed N]

Run a reproducible train/test evaluation entirely on CPU.
Without --csv use Iris (R. A. Fisher, 1936, UCI, CC BY 4.0).
Source https://doi.org/10.24432/C56C76, bezdekIris.data

  --csv PATH       Unquoted numeric features, final column is the label or value
  --header         Skip the first CSV row
  --model NAME     forest (default), tree, knn, bayes, mlp, linear, ridge
  --test-size F    Fraction held out for evaluation (default 0.2)
  --seed N         Nonnegative integer (default 42)
  --version        Print the package version
  --help           Show usage

Examples
  tf-tabular
  tf-tabular --model mlp --seed 7
  tf-tabular --csv data.csv --header --model ridge";

struct Options {
    model: String,
    seed: u64,
    fraction: f64,
    header: bool,
    csv: Option<String>,
}

fn run() -> Outcome<()> {
    let mut args = env::args().skip(1);
    let mut opts = Options {
        model: "forest".into(),
        seed: 42,
        fraction: 0.2,
        header: false,
        csv: None,
    };
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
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
            "--csv" => opts.csv = Some(value()?),
            "--header" => opts.header = true,
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let content = opts.csv.as_ref().map(fs::read_to_string).transpose()?;
    if opts.header && content.is_none() {
        return Err("--header requires --csv".into());
    }
    if matches!(opts.model.as_str(), "linear" | "ridge") {
        let text = content
            .as_deref()
            .ok_or("regression requires --csv with a numeric target")?;
        let data = from_csv(text, opts.header, |s| {
            s.parse::<f64>().ok().filter(|n| n.is_finite())
        })?;
        let (train, test) = data.train_test_split(opts.fraction, opts.seed)?;
        let alpha = if opts.model == "linear" { 0. } else { 1. };
        let reg = LinearRegression::ridge(train.features(), train.targets(), alpha)?;
        let pred = reg.predict(test.features())?;
        let y = test.targets();
        let (mae, rmse, r2) = (
            mean_absolute_error(y, &pred)?,
            root_mean_squared_error(y, &pred)?,
            r2_score(y, &pred)?,
        );
        println!(
            "model={} seed={} train={} test={} alpha={alpha}",
            opts.model,
            opts.seed,
            train.len(),
            test.len()
        );
        println!("mae={mae:.6} rmse={rmse:.6} r2={r2:.6}");
        return Ok(());
    }
    let (data, names) = if let Some(text) = content {
        let mut labels = BTreeMap::new();
        let mut names = Vec::new();
        let data = from_csv(&text, opts.header, |s| {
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
    if names.len() < 2 || names.len() > 4096 {
        return Err("classification needs 2 to 4096 distinct labels".into());
    }
    let (train, test) = data.stratified_split(opts.fraction, opts.seed)?;
    let (x, y, z) = (train.features(), train.targets(), test.features());
    let pred = match opts.model.as_str() {
        "forest" => RandomForestClassifier::fit(
            x,
            y,
            ForestOptions {
                seed: opts.seed,
                ..Default::default()
            },
        )?
        .predict(z)?,
        "tree" => DecisionTreeClassifier::fit(x, y, Default::default())?.predict(z)?,
        "bayes" => GaussianNB::fit(x, y)?.predict(z)?,
        "knn" => Standardized::fit(x, y, |x, y| KNeighborsClassifier::fit(x, y, 5))?.predict(z)?,
        "mlp" => network(&train, &test, names.len(), opts.seed)?,
        other => return Err(format!("unknown model {other}").into()),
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
        println!("{row:?}  {:?}", names[report.labels[i]]);
    }
    Ok(())
}

fn network(
    train: &Dataset<usize>,
    test: &Dataset<usize>,
    classes: usize,
    seed: u64,
) -> Outcome<Vec<usize>> {
    set_global_seed(seed);
    let scaler = StandardScaler::fit(train.features())?;
    let input = |data: &Dataset<usize>| -> Result<Tensor> {
        Dataset::new(scaler.transform(data.features())?, data.targets().to_vec())?.to_tensor()
    };
    let y = Tensor::from_1d(
        &train
            .targets()
            .iter()
            .map(|&v| v as f32)
            .collect::<Vec<_>>(),
    );
    let mut model = Sequential::new();
    model
        .add(Dense::new(train.n_features(), 16, Activation::Relu))
        .add(Dense::new(16, classes, Activation::Linear));
    let history = model.fit(
        &input(train)?,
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
    Ok(model.predict(&input(test)?)?.argmax(-1)?.0)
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
