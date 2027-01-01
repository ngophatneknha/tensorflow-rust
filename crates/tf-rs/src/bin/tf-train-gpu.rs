//! Full-batch nonlinear regression with no tensor transfers during updates.
#![forbid(unsafe_code)]
use std::{env, process::ExitCode, time::Instant};
use tf_core::Rng;
use tf_rs::{gpu_adapters, GpuOptimizer, GpuSession, GpuTape, GpuTensor as T, Result, Tensor};

const HELP: &str =
    "tf-train-gpu [--gpu INDEX] [--optimizer adamw|sgd] [--steps N] [--seed N] [--unfused]
Train a 2-16-1 network on 257 synthetic samples and evaluate 113 held-out samples.
Defaults: adapter 0, AdamW, 100 steps, seed 42, fused linear kernels.
Use tf-accelerate --list to inspect adapters. Software adapters are labeled.";

fn data(s: &GpuSession, rng: &mut Rng, n: usize) -> Result<(T, T)> {
    let mut x = Vec::with_capacity(n * 2);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let (a, b) = (rng.uniform(-1., 1.), rng.uniform(-1., 1.));
        x.extend([a, b]);
        y.push(0.8 * a - 0.4 * b + 0.6 * (a + b).abs() - 0.2);
    }
    Ok((
        s.upload(&Tensor::from_vec(x, [n, 2])?)?,
        s.upload(&Tensor::from_vec(y, [n, 1])?)?,
    ))
}

fn loss(tape: &mut GpuTape, batch: &(T, T), params: &[T; 4], fused: bool) -> Result<T> {
    let [w1, b1, w2, b2] = params;
    let (x, target) = batch;
    let y = if fused {
        let h = tape.dense(x, w1, b1, true)?;
        tape.dense(&h, w2, b2, false)?
    } else {
        let h = tape.matmul(x, w1)?;
        let h = tape.add_bias(&h, b1)?;
        let h = tape.relu(&h)?;
        let y = tape.matmul(&h, w2)?;
        tape.add_bias(&y, b2)?
    };
    tape.mse(&y, target)
}

fn run() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let (mut index, mut steps, mut seed, mut fused) = (0usize, 100usize, 42u64, true);
    let mut name = String::from("adamw");
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--gpu" => index = args.next().ok_or("missing gpu index")?.parse()?,
            "--steps" => steps = args.next().ok_or("missing steps")?.parse()?,
            "--optimizer" => name = args.next().ok_or("missing optimizer")?,
            "--seed" => seed = args.next().ok_or("missing seed")?.parse()?,
            "--unfused" => fused = false,
            _ => return Err(format!("unknown option {arg}").into()),
        }
    }
    if steps == 0 {
        return Err("--steps must be positive".into());
    }
    let mut opt = match name.as_str() {
        "adamw" => GpuOptimizer::adamw(0.025, 0.001)?,
        "sgd" => GpuOptimizer::sgd(0.04, 0.85, 0.)?,
        _ => return Err("expected adamw or sgd".into()),
    };
    let adapters = gpu_adapters();
    let info = adapters
        .get(index)
        .ok_or("adapter unavailable, check tf-accelerate --list")?;
    let session = GpuSession::new(info.device)?;
    let mut rng = Rng::from_seed(seed);
    let train = data(&session, &mut rng, 257)?;
    let test = data(&session, &mut rng, 113)?;
    let mut weights = |m, n| {
        let vals = (0..m * n).map(|_| rng.uniform(-0.5, 0.5)).collect();
        session.upload(&Tensor::from_vec(vals, [m, n])?)
    };
    let mut params = [
        weights(2, 16)?,
        session.zeros([16])?,
        weights(16, 1)?,
        session.zeros([1])?,
    ];
    let evaluate = |p: &[T; 4], b: &(T, T)| loss(&mut GpuTape::new(), b, p, fused);
    let initial = evaluate(&params, &train)?;
    let holdout = evaluate(&params, &test)?;
    session.synchronize()?;
    let before = session.stats();
    let start = Instant::now();
    for _ in 0..steps {
        let mut tape = GpuTape::new();
        let loss = loss(&mut tape, &train, &params, fused)?;
        let grads = tape.backward(&loss)?;
        opt.apply(&mut params, &grads)?;
    }
    session.synchronize()?;
    let ms = start.elapsed().as_secs_f64() * 1000.;
    let after = session.stats();
    if before.readbacks != after.readbacks || before.uploads != after.uploads {
        return Err("unexpected tensor transfer".into());
    }
    let final_loss = evaluate(&params, &train)?;
    let final_test = evaluate(&params, &test)?;
    let mut metrics = [0.; 4];
    for (value, t) in metrics
        .iter_mut()
        .zip([initial, final_loss, holdout, final_test])
    {
        *value = t.download()?.to_scalar()?;
        if !value.is_finite() {
            return Err("non-finite loss".into());
        }
    }
    println!(
        "adapter={} api={} software={} optimizer={name} steps={steps} seed={seed} fused={fused}",
        info.name, info.api, info.software
    );
    println!("train=257 held_out=113 initial_mse={:.8} train_mse={:.8} initial_test_mse={:.8} test_mse={:.8}",metrics[0],metrics[1],metrics[2],metrics[3]);
    println!("update_uploads={} update_readbacks={} dispatches={} submissions={} descriptor_bytes={} elapsed_ms={ms:.3} metric_read_bytes={}",after.uploads-before.uploads,after.readbacks-before.readbacks,after.dispatches-before.dispatches,after.submissions-before.submissions,after.descriptor_bytes-before.descriptor_bytes,session.stats().read_bytes-after.read_bytes);
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tf-train-gpu: {e}");
            ExitCode::FAILURE
        }
    }
}
