//! Resident next-token training with portable snapshots.
#![forbid(unsafe_code)]
use std::{env, fs, path::Path, process::ExitCode, time::Instant};
use tf_rs::{keras::*, set_global_seed, Device, GpuPrecision, GpuSession, GpuTape};

const HELP: &str = "tf-train-transformer [--gpu N] [--steps N] [--demo | --train FILE]
  --precision f32|fp16|bf16|native-fp16   Matrix storage (default f32)
  --checkpoint-blocks         Recompute activations during backward
  --steps N                   Additional minibatch updates (default 30)
  --train FILE                UTF-8, one document per line (default Vietnamese demo)
  --save FILE                 Save a new GPU checkpoint
  --resume FILE               Restore precision and optimizer; specify --demo or --train
  --prompt TEXT               Greedy generation using a GPU KV cache";

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let mut seen = std::collections::HashSet::new();
    let (mut train, mut save, mut resume, mut prompt, mut precision) =
        (None, None, None, None, None);
    let mut gpu = 0;
    let mut steps = 30u64;
    while let Some(key) = args.next() {
        if key == "--help" || key == "-h" {
            println!("{HELP}");
            return Ok(());
        }
        if !seen.insert(key.clone()) {
            return Err(format!("duplicate option {key}").into());
        }
        if key == "--demo" || key == "--checkpoint-blocks" {
            continue;
        }
        let val = args
            .next()
            .ok_or_else(|| format!("missing value for {key}"))?;
        match key.as_str() {
            "--gpu" => gpu = val.parse()?,
            "--steps" => steps = val.parse()?,
            "--precision" => {
                precision = Some(match val.as_str() {
                    "f32" => GpuPrecision::F32,
                    "fp16" => GpuPrecision::F16,
                    "native-fp16" => GpuPrecision::NativeF16,
                    "bf16" => GpuPrecision::BF16,
                    _ => return Err("expected f32, fp16, bf16 or native-fp16".into()),
                })
            }
            "--train" => train = Some(val),
            "--save" => save = Some(val),
            "--resume" => resume = Some(val),
            "--prompt" => prompt = Some(val),
            _ => return Err(format!("unknown option {key}").into()),
        }
    }
    if steps == 0 {
        return Err("--steps must be positive".into());
    }
    if seen.contains("--demo") && train.is_some() {
        return Err("choose one dataset".into());
    }
    if resume.is_some() && (precision.is_some() || train.is_none() && !seen.contains("--demo")) {
        return Err("resume inherits precision and requires --demo or --train".into());
    }
    if let Some(file) = &save {
        if Path::new(file).try_exists()? {
            return Err("choose a new --save file".into());
        }
    }
    let corpus = train.as_ref().map(fs::read_to_string).transpose()?;
    let text = corpus
        .as_deref()
        .unwrap_or(include_str!("../../data/text-demo.txt"));
    set_global_seed(42);
    let s = GpuSession::new(Device::Gpu(gpu))?;
    let mut trainer = if let Some(path) = resume {
        GpuLanguageTrainer::load(&s, path)?
    } else {
        let bpe = BpeTokenizer::train(text, 256, if train.is_some() { 2 } else { 1 })?;
        let config = DecoderConfig {
            vocab_size: bpe.vocab_size(),
            width: 24,
            heads: 3,
            depth: 1,
            ff_width: 48,
            max_seq_len: 64,
        };
        GpuLanguageTrainer::new(
            &s,
            bpe,
            config,
            precision.unwrap_or(GpuPrecision::F32),
            GpuOptimizer::adamw(0.015, 0.01)?,
        )?
    };
    let batches =
        TokenBatch::from_text(trainer.tokenizer(), text, trainer.config().max_seq_len, 8)?
            .iter()
            .map(|b| trainer.upload(b))
            .collect::<tf_rs::Result<Vec<_>>>()?;
    let evaluate = |m: &GpuLanguageTrainer| {
        m.loss(&mut GpuTape::new(), &batches[0])?
            .download()?
            .to_scalar()
    };
    let initial = evaluate(&trainer)?;
    trainer.set_gradient_checkpointing(seen.contains("--checkpoint-blocks"));
    s.reset_peak_live_bytes();
    let before = s.stats();
    let started = Instant::now();
    for _ in 0..steps {
        let index = (trainer.step() % batches.len() as u64) as usize;
        trainer.train_step(&batches[index])?;
    }
    s.synchronize()?;
    let elapsed = started.elapsed().as_secs_f64();
    let after = s.stats();
    let pool = s.pool_stats();
    let loss = evaluate(&trainer)?;
    if !initial.is_finite() || !loss.is_finite() {
        return Err("non-finite loss".into());
    }
    println!("gpu={gpu} precision={:?} batches={} step={} first_batch_initial={initial:.6} first_batch_final={loss:.6}",trainer.precision(),batches.len(),trainer.step());
    println!("update_uploads={} update_readbacks={} dispatches={} allocations={} reuses={} cached_bytes={} seconds={elapsed:.4} peak_live_bytes={}",
             after.uploads-before.uploads,after.readbacks-before.readbacks,after.dispatches-before.dispatches,pool.allocations,pool.reuses,pool.cached_bytes,pool.peak_live_bytes);
    if let Some(path) = save {
        trainer.save(path)?;
    }
    if let Some(prompt) = prompt {
        let suffix = trainer
            .decoder(None)?
            .generate(&prompt, Sampling::default())?;
        println!("{prompt}{suffix}");
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tf-train-transformer: {e}");
            ExitCode::FAILURE
        }
    }
}
