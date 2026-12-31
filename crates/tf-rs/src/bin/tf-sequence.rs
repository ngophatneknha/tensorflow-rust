//! Standalone CPU demonstration. Learn a sequence mean from synthetic examples.
#![forbid(unsafe_code)]
use std::{env, path::Path, process::ExitCode};
use tf_core::Rng;
use tf_rs::{keras::*, set_global_seed, Result, Tensor, TfError, TrackedTensor as T, Variable};

const HELP: &str = "tf-sequence --model lstm|gru|attention|encoder|transformer [OPTIONS]
Learn the mean of four numbers using synthetic, disjoint train/validation/test sets.
  --epochs N      Maximum epochs, at least 3 (default 80)
  --seed N        Initialize weights and training data (default 42)
  --values LIST   Four comma-separated finite numbers in [-1,1]
  --save PATH     Save best validation weights to a new file
  --load PATH     Load weights with the same --model and skip training
  --help          Show usage

Examples
  tf-sequence --model transformer --save mean.json
  tf-sequence --model transformer --load mean.json --values 0.2,0.5,-0.1,0.4";

enum Block {
    Recurrent(Box<dyn Layer>),
    Attention(Box<dyn Layer>),
    Transformer(Box<Transformer>),
}
struct Demo {
    input: Option<Dense>,
    block: Block,
    output: Dense,
}
impl Demo {
    fn new(kind: &str) -> Result<Self> {
        let cfg = TransformerConfig {
            width: 8,
            heads: 2,
            depth: 1,
            ff_width: 12,
            dropout: 0.,
        };
        let block = match kind {
            "lstm" => Block::Recurrent(Box::new(Lstm::new(1, 8)?)),
            "gru" => Block::Recurrent(Box::new(Gru::new(1, 8)?)),
            "attention" => Block::Attention(Box::new(MultiHeadAttention::new(8, 2)?)),
            "encoder" => Block::Attention(Box::new(TransformerEncoder::new(cfg)?)),
            "transformer" => Block::Transformer(Box::new(Transformer::new(cfg)?)),
            _ => return Err(TfError::InvalidArgument("unknown sequence model".into())),
        };
        let input =
            (!matches!(block, Block::Recurrent(_))).then(|| Dense::new(1, 8, Activation::Linear));
        Ok(Self {
            block,
            input,
            // The target distribution is centered. Start from its zero predictor.
            output: Dense::with_options(
                8,
                1,
                Activation::Linear,
                true,
                Initializer::Zeros,
                "readout",
            ),
        })
    }
}
impl Model for Demo {
    fn forward(&self, inputs: &[T], training: bool) -> Result<Vec<T>> {
        let [raw] = inputs else {
            return Err(TfError::InvalidArgument(
                "expected one sequence input".into(),
            ));
        };
        let projected = if let Some(layer) = &self.input {
            layer.call(raw, training)?
        } else {
            raw.clone()
        };
        let y = match &self.block {
            Block::Recurrent(layer) => layer.call(&projected, training)?,
            Block::Attention(layer) => layer.call(&projected, training)?.mean_axes(&[1], false)?,
            Block::Transformer(model) => {
                // A single start query pools the source via decoder cross-attention.
                let start = Tensor::zeros([raw.dims()[0], 1, 8]).into();
                model
                    .transform(&projected, &start, None, None, training)?
                    .mean_axes(&[1], false)?
            }
        };
        Ok(vec![self.output.call(&y, training)?])
    }
    fn trainable_variables(&self) -> Vec<Variable> {
        let mut vars = self
            .input
            .iter()
            .flat_map(Layer::trainable_variables)
            .collect::<Vec<_>>();
        vars.extend(match &self.block {
            Block::Recurrent(m) | Block::Attention(m) => m.trainable_variables(),
            Block::Transformer(m) => m.trainable_variables(),
        });
        vars.extend(self.output.trainable_variables());
        vars
    }
}

fn sample(rng: &mut Rng, n: usize) -> Result<(Tensor, Tensor)> {
    let x = (0..4 * n).map(|_| rng.uniform(-1., 1.)).collect::<Vec<_>>();
    let y = x
        .as_chunks::<4>()
        .0
        .iter()
        .map(|r| r.iter().sum::<f32>() / 4.)
        .collect();
    Ok((
        Tensor::from_vec(x, [n, 4, 1])?,
        Tensor::from_vec(y, [n, 1])?,
    ))
}
fn mse(m: &Demo, x: &[Tensor], y: &Tensor) -> Result<f32> {
    m.predict(x)?[0].sub(y)?.square()?.mean()?.to_scalar()
}
fn run() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let (mut kind, mut epochs, mut seed, mut save, mut load, mut values) = (
        "transformer".to_owned(),
        None,
        None,
        None,
        None,
        vec![0.2, 0.5, -0.1, 0.4],
    );
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag.as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--model" => kind = value()?,
            "--seed" => seed = Some(value()?.parse::<u64>()?),
            "--epochs" => epochs = Some(value()?.parse::<usize>()?),
            "--values" => {
                values = value()?
                    .split(',')
                    .map(|s| s.trim().parse::<f32>())
                    .collect::<std::result::Result<_, _>>()?
            }
            "--save" => save = Some(value()?),
            "--load" => load = Some(value()?),
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    if values.len() != 4 || values.iter().any(|v| !(-1.0..=1.).contains(v)) {
        return Err("expected four values in [-1,1]".into());
    }
    if load.is_some() && (save.is_some() || seed.is_some() || epochs.is_some()) {
        return Err("--load only accepts --model and --values".into());
    }
    if let Some(path) = &save {
        if Path::new(path).try_exists()? {
            return Err("choose a new file for --save".into());
        }
    }
    let epochs = epochs.unwrap_or(80);
    if epochs < 3 {
        return Err("expected at least 3 epochs".into());
    }
    let seed = seed.unwrap_or(42);
    set_global_seed(seed);
    let model = Demo::new(&kind)?;
    if let Some(path) = load {
        model.load_weights(path)?;
    } else {
        // Keep data generation independent of the initialization stream.
        let mut rng = Rng::from_seed(seed ^ 0x5351_5545_4e43_4500);
        let (x, y) = sample(&mut rng, 48)?;
        let (v, w) = sample(&mut rng, 16)?;
        let (test, target) = sample(&mut rng, 32)?;
        let (x, y, v, w) = ([x], [y], [v], [w]);
        let before = mse(&model, &x, &y[0])?;
        let mut opt = Scheduled::cosine(AdamW::new(0.01, 0.001)?, epochs / 10, epochs, 0.001)?;
        let history = EarlyStopping {
            patience: 25,
            min_delta: 0.,
        }
        .fit(
            &model,
            (&x, &y),
            (&v, &w),
            &MeanSquaredError,
            &mut opt,
            FitOptions {
                epochs,
                batch_size: 48,
                shuffle: false,
                ..Default::default()
            },
        )?;
        let after = mse(&model, &x, &y[0])?;
        let baseline = target.square()?.mean()?.to_scalar()?;
        let holdout = mse(&model, &[test], &target)?;
        println!(
            "model={kind} seed={seed} train=48 validation=16 test=32 params={}",
            model.count_params()
        );
        println!("epochs={} best_epoch={} initial_mse={before:.8} train_mse={after:.8} validation_mse={:.8} zero_test_mse={baseline:.8} test_mse={holdout:.8}",history.training.len(),history.best_epoch,history.validation[history.best_epoch-1]);
        if let Some(path) = save {
            model.save_weights(path)?;
        }
    }
    let expected = values.iter().sum::<f32>() / 4.;
    let prediction = model.predict(&[Tensor::from_vec(values, [1, 4, 1])?])?[0].to_vec()?[0];
    if !prediction.is_finite() {
        return Err("non-finite prediction".into());
    }
    println!("prediction={prediction:.8} expected={expected:.8}");
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tf-sequence: {e}");
            ExitCode::FAILURE
        }
    }
}
