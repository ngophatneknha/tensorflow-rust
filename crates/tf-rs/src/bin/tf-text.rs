//! Train, resume and sample a small language model.
#![forbid(unsafe_code)]
use std::{env, fs, path::Path, process::ExitCode};
use tf_rs::{keras::*, set_global_seed};

const DEMO: &str = "Sáng nay trời xanh và gió nhẹ.
Chiều nay mây trắng bay qua đồi.
Đêm nay trăng sáng trên sông.
Mùa xuân hoa nở trong vườn.
Mùa hè ve hát trên cành.
Mùa thu lá vàng rơi bên hồ.";
const HELP: &str = "tf-text [--train FILE | --demo | --load FILE] [OPTIONS]
Default: fit a tiny Vietnamese corpus and continue the prompt.
  --device MODE         dense (default), cpu (flash), gpu:N (WGPU forward)
  --train FILE          UTF-8 text, one document per line
  --steps N             Full-corpus AdamW updates (default 60)
  --save FILE           Write a new training checkpoint
  --load FILE           Generate without training
  --resume FILE         Continue training with the saved tokenizer and optimizer
                        Supply --train FILE or --demo explicitly when resuming
  --demo                Select the six built-in sentences
  --eval FILE           Report loss on a separate UTF-8 file
  --prompt TEXT         Default 'Sáng nay' (empty for a custom file or checkpoint)
  --seed N              Initialization and sampling seed (default 42)
  --max-new-tokens N    Output token budget (default 32)
  --temperature T       Nonnegative, zero is greedy (default 0)
  --top-k K             Keep up to K candidates, 0 for all (default 0)
  --top-p P             Nucleus probability in (0,1] (default 1)
  --help                Show usage";

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let (mut train, mut load, mut resume, mut save, mut eval, mut prompt) =
        (None, None, None, None, None, None);
    let mut steps: Option<usize> = None;
    let mut device = None;
    let mut sampling = Sampling::default();
    let mut seen = std::collections::HashSet::new();
    while let Some(key) = args.next() {
        if key == "--help" || key == "-h" {
            println!("{HELP}");
            return Ok(());
        }
        if !seen.insert(key.clone()) {
            return Err(format!("duplicate option {key}").into());
        }
        if key == "--demo" {
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {key}"))?;
        match key.as_str() {
            "--device" => {
                device = match value.as_str() {
                    "dense" => None,
                    "cpu" => Some(tf_rs::Device::Cpu),
                    s => Some(tf_rs::Device::Gpu(
                        s.strip_prefix("gpu:")
                            .ok_or("expected dense, cpu or gpu:N")?
                            .parse()?,
                    )),
                }
            }
            "--train" => train = Some(value),
            "--eval" => eval = Some(value),
            "--load" => load = Some(value),
            "--resume" => resume = Some(value),
            "--save" => save = Some(value),
            "--prompt" => prompt = Some(value),
            "--steps" => steps = Some(value.parse()?),
            "--seed" => sampling.seed = value.parse()?,
            "--temperature" => sampling.temperature = value.parse()?,
            "--top-k" => sampling.top_k = value.parse()?,
            "--top-p" => sampling.top_p = value.parse()?,
            "--max-new-tokens" => sampling.max_new_tokens = value.parse()?,
            _ => return Err(format!("unknown option {key}").into()),
        }
    }
    sampling.validate()?;
    if seen.contains("--demo") && (train.is_some() || load.is_some()) {
        return Err("--demo conflicts with --train and --load".into());
    }
    if resume.is_some() && train.is_none() && !seen.contains("--demo") {
        return Err("resume requires --train FILE or --demo".into());
    }
    if load.is_some() && (resume.is_some() || train.is_some() || steps.is_some() || save.is_some())
    {
        return Err("--load is inference only, use --resume for training".into());
    }
    if steps == Some(0) {
        return Err("--steps must be positive".into());
    }
    if let Some(path) = &save {
        if Path::new(path).try_exists()? {
            return Err("choose a new --save file".into());
        }
    }
    set_global_seed(sampling.seed);
    let demo = train.is_none() && load.is_none();
    let prompt = prompt
        .as_deref()
        .unwrap_or(if demo { "Sáng nay" } else { "" });
    let corpus = train.as_ref().map(fs::read_to_string).transpose()?;
    let text = corpus.as_deref().unwrap_or(DEMO);
    let mut trainer = if let Some(path) = load.as_ref().or(resume.as_ref()) {
        LanguageTrainer::load(path)?
    } else {
        let bpe = BpeTokenizer::train(text, 256, if demo { 1 } else { 2 })?;
        let config = DecoderConfig {
            vocab_size: bpe.vocab_size(),
            width: 24,
            heads: 3,
            depth: 1,
            ff_width: 48,
            max_seq_len: 64,
        };
        LanguageTrainer::new(bpe, config, 0.015, 1.)?
    };
    trainer.set_acceleration(device)?;
    let context = trainer.model().config().max_seq_len;
    if trainer.tokenizer().encode(prompt).len() >= context {
        return Err("prompt too long".into());
    }
    let batches = |s: &str| TokenBatch::from_text(trainer.tokenizer(), s, context, 8);
    let validation = eval
        .map(fs::read_to_string)
        .transpose()?
        .as_deref()
        .map(batches)
        .transpose()?;
    if load.is_none() {
        let data = batches(text)?;
        let before = trainer.evaluate(&data)?;
        let steps = steps.unwrap_or(60);
        for _ in 0..steps {
            trainer.train_step(&data)?;
        }
        let after = trainer.evaluate(&data)?;
        println!(
            "vocab={} params={} step={} initial_loss={before:.6} train_loss={after:.6}",
            trainer.tokenizer().vocab_size(),
            trainer.model().count_params(),
            trainer.step()
        );
    }
    if let Some(data) = validation {
        let loss = trainer.evaluate(&data)?;
        println!("eval_loss={loss:.6} perplexity={:.6}", (loss as f64).exp());
    }
    if let Some(path) = save {
        trainer.save(path)?;
    }
    let output = trainer
        .model()
        .generate(trainer.tokenizer(), prompt, sampling)?;
    println!("{prompt}{output}");
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tf-text: {e}");
            ExitCode::FAILURE
        }
    }
}
