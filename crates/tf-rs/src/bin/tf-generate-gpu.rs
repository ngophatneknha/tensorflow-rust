//! GPU text generation from a training snapshot.
#![forbid(unsafe_code)]
use std::{env, process::ExitCode};
use tf_rs::{
    keras::{GpuLanguageTrainer, Sampling},
    Device, GpuPrecision, GpuSession, Quantization,
};

const HELP: &str = "tf-generate-gpu --load FILE [--prompt TEXT] [--gpu N]
  --precision f32|fp16|bf16|native-fp16    Override saved operand precision
  --quantize int8|int4                     Weight-only inference with f32 compute
  --max-new-tokens N                       Token budget (default 32)
  --temperature T                          Zero for greedy (default)
  --top-k K                                Keep K candidates, zero for all
  --top-p P                                Nucleus threshold in (0,1]
  --seed N                                 Sampling seed (default 42)";

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let mut seen = std::collections::HashSet::new();
    let mut sampling = Sampling::default();
    let mut gpu = 0;
    let mut prompt = String::new();
    let (mut path, mut quant, mut precision) = (None, None, None);
    while let Some(key) = args.next() {
        if key == "--help" || key == "-h" {
            println!("{HELP}");
            return Ok(());
        }
        if !seen.insert(key.clone()) {
            return Err(format!("duplicate option {key}").into());
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {key}"))?;
        match key.as_str() {
            "--load" => path = Some(value),
            "--prompt" => prompt = value,
            "--gpu" => gpu = value.parse()?,
            "--seed" => sampling.seed = value.parse()?,
            "--temperature" => sampling.temperature = value.parse()?,
            "--max-new-tokens" => sampling.max_new_tokens = value.parse()?,
            "--top-k" => sampling.top_k = value.parse()?,
            "--top-p" => sampling.top_p = value.parse()?,
            "--precision" => {
                precision = Some(match value.as_str() {
                    "f32" => GpuPrecision::F32,
                    "fp16" => GpuPrecision::F16,
                    "bf16" => GpuPrecision::BF16,
                    "native-fp16" => GpuPrecision::NativeF16,
                    _ => return Err("invalid precision".into()),
                })
            }
            "--quantize" => {
                quant = Some(match value.as_str() {
                    "int4" => Quantization::Int4,
                    "int8" => Quantization::Int8,
                    _ => return Err("expected int4 or int8".into()),
                })
            }
            _ => return Err(format!("unknown option {key}").into()),
        }
    }
    sampling.validate()?;
    let path = path.ok_or("provide --load FILE")?;
    if quant.is_some() {
        if precision.is_some() {
            return Err("choose --precision or --quantize".into());
        }
        precision = Some(GpuPrecision::F32);
    }
    let session = GpuSession::new(Device::Gpu(gpu))?;
    let decoder =
        GpuLanguageTrainer::load_with_precision(&session, path, precision)?.decoder(quant)?;
    session.trim_pool();
    let before = session.stats();
    let suffix = decoder.generate(&prompt, sampling)?;
    let after = session.stats();
    eprintln!(
        "weight_bytes={} generation_uploads={} generation_readbacks={} read_bytes={}",
        decoder.weight_bytes(),
        after.uploads - before.uploads,
        after.readbacks - before.readbacks,
        after.read_bytes - before.read_bytes
    );
    println!("{prompt}{suffix}");
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tf-generate-gpu: {e}");
            ExitCode::FAILURE
        }
    }
}
