//! Offline device discovery and end-to-end kernel measurements.
#![forbid(unsafe_code)]
use std::{env, hint::black_box, process::ExitCode, time::Instant};
use tf_rs::{flash_attention, simd_lanes, Device, Result, Tensor};

fn median(runs: usize, f: impl Fn() -> Result<Tensor>) -> Result<f64> {
    for _ in 0..2 {
        black_box(f()?);
    }
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let now = Instant::now();
        let value = f()?;
        times.push(now.elapsed().as_secs_f64() * 1000.);
        black_box(value);
    }
    times.sort_by(f64::total_cmp);
    Ok(times[runs / 2])
}
fn check(a: &Tensor, b: &Tensor, tolerance: f32) -> Result<f32> {
    let mut max = 0f32;
    if a.dims() != b.dims() {
        return Err(tf_rs::TfError::InvalidArgument("shape mismatch".into()));
    }
    for (x, y) in a.to_vec()?.iter().zip(b.to_vec()?) {
        let err = (x - y).abs();
        if !err.is_finite() || err > tolerance {
            return Err(tf_rs::TfError::InvalidArgument(format!(
                "numeric mismatch {x} vs {y}"
            )));
        }
        max = max.max(err);
    }
    Ok(max)
}
fn run() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let (mut n, mut runs, mut device, mut list) = (512usize, 9usize, Device::Cpu, false);
    while let Some(key) = args.next() {
        match key.as_str() {
            "--list" => list = true,
            "--size" => n = args.next().ok_or("missing size")?.parse()?,
            "--runs" => runs = args.next().ok_or("missing runs")?.parse()?,
            "--gpu" => device = Device::Gpu(args.next().ok_or("missing adapter")?.parse()?),
            "--help" | "-h" => {
                println!("tf-accelerate [--list] [--gpu INDEX] [--size 1..2048] [--runs ODD]\nTimes include allocation, transfers and readback. Defaults: CPU, size 512, 9 runs.");
                return Ok(());
            }
            _ => return Err(format!("unknown argument {key}").into()),
        }
    }
    println!("cpu_f32_lanes={}", simd_lanes());
    if list || device.is_gpu() {
        #[cfg(feature = "wgpu")]
        {
            let adapters = tf_rs::gpu_adapters();
            for a in &adapters {
                println!(
                    "{} {} {} software={} shader_f16={}",
                    a.device, a.name, a.api, a.software, a.shader_f16
                );
            }
            if adapters.is_empty() {
                println!("no supported WGPU adapters");
            }
            if device.is_gpu() && !adapters.iter().any(|a| a.device == device) {
                return Err("adapter unavailable".into());
            }
        }
        #[cfg(not(feature = "wgpu"))]
        if device.is_gpu() {
            return Err("rebuild with --features wgpu".into());
        } else {
            println!("WGPU disabled");
        }
        if list {
            return Ok(());
        }
    }
    if !(1..=2048).contains(&n) || !(1..=101).contains(&runs) || runs.is_multiple_of(2) {
        return Err("size must be 1..2048, runs must be odd in 1..101".into());
    }
    let d = 64;
    let mut rng = tf_core::Rng::from_seed(42);
    let mut random = |count| (0..count).map(|_| rng.uniform(-1., 1.)).collect::<Vec<_>>();
    let a = Tensor::from_vec(random(n * n), [n, n])?;
    let b = Tensor::from_vec(random(n * n), [n, n])?;
    let mut head = || Tensor::from_vec(random(n * d), [1, 1, n, d]);
    let (q, k, v) = (head()?, head()?, head()?);
    let dense = || {
        q.matmul(&k.transpose_axes(-2, -1)?)?
            .div_scalar((d as f32).sqrt())?
            .softmax(-1)?
            .matmul(&v)
    };
    let flash = || flash_attention(&q, &k, &v, false, device);
    let multiply = || a.matmul_on(&b, device);
    let product = multiply()?;
    let error = check(&flash()?, &dense()?, 3e-5)?;
    // Independent f64 check at corners and the center.
    let mut worst = 0f64;
    let (a_data, b_data) = (a.to_vec()?, b.to_vec()?);
    for i in [0, n / 2, n - 1] {
        for j in [0, n / 2, n - 1] {
            let expected = (0..n)
                .map(|r| a_data[i * n + r] as f64 * b_data[r * n + j] as f64)
                .sum::<f64>();
            let delta = (product.as_f32_slice().unwrap()[i * n + j] as f64 - expected).abs();
            if !delta.is_finite() || delta > 0.0003 {
                return Err("matrix reference mismatch".into());
            }
            worst = worst.max(delta);
        }
    }
    println!("device={device} n={n} head_width={d} warmup=2 runs={runs} matmul_sample_error={worst:.3e} flash_dense_error={error:.3e}");
    let mm = median(runs, multiply)?;
    let dense_ms = median(runs, dense)?;
    let flash_ms = median(runs, flash)?;
    println!("matmul_ms={mm:.4} gflops={:.3} dense_cpu_ms={dense_ms:.4} flash_ms={flash_ms:.4} score_matrix_bytes_avoided={}",2.*(n as f64).powi(3)/(mm*1e6),n*n*4);
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tf-accelerate: {e}");
            ExitCode::FAILURE
        }
    }
}
