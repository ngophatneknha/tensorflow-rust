#![cfg(feature = "wgpu")]
use tf_rs::{
    gpu_adapters, Device, GpuOptimizer, GpuSession, GpuTape, GpuTensor, Result, Tensor, UpdateRule,
};

fn upload(s: &GpuSession, values: &[f32], dims: &[usize]) -> Result<GpuTensor> {
    s.upload(&Tensor::from_slice(values, dims.to_vec())?)
}
fn values(t: &GpuTensor) -> Result<Vec<f32>> {
    t.download()?.to_vec()
}
fn compare(x: &[f32], expected: &[f64], tol: f64) -> f64 {
    assert_eq!(x.len(), expected.len());
    let mut worst = 0f64;
    for (i, (&a, &b)) in x.iter().zip(expected).enumerate() {
        let e = (a as f64 - b).abs();
        assert!(e < tol, "index {i}: {a} vs {b}, error {e}");
        worst = worst.max(e);
    }
    worst
}
fn numbers(n: usize, offset: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i + offset) as f32 * 0.71).sin() * 0.6)
        .collect()
}
fn as64(x: &[f32]) -> Vec<f64> {
    x.iter().map(|&x| x as f64).collect()
}

fn finite_difference(mut x: Vec<f64>, f: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    let h = 1e-5;
    (0..x.len())
        .map(|i| {
            let old = x[i];
            x[i] = old + h;
            let a = f(&x);
            x[i] = old - h;
            let b = f(&x);
            x[i] = old;
            (a - b) / (2. * h)
        })
        .collect()
}

fn dense(s: &GpuSession) -> Result<()> {
    let (m, k, n) = (7, 19, 17);
    let all = numbers(m * k + k * n + n, 4);
    let x = upload(s, &all[..m * k], &[m, k])?;
    let w = upload(s, &all[m * k..m * k + k * n], &[k, n])?;
    let b = upload(s, &all[m * k + k * n..], &[n])?;
    let mut tape = GpuTape::new();
    let before = s.stats();
    let fused = tape.dense(&x, &w, &b, true)?;
    assert_eq!(s.stats().dispatches - before.dispatches, 1);
    let a = tape.matmul(&x, &w)?;
    let a = tape.add_bias(&a, &b)?;
    let unfused = tape.relu(&a)?;
    assert_eq!(s.stats().dispatches - before.dispatches, 4);
    let both = tape.add(&fused, &unfused)?;
    let output = tape.scale(&both, 0.5)?;
    let target = s.zeros([m, n])?;
    let loss = tape.mse(&output, &target)?;
    let grads = tape.backward(&loss)?;
    s.synchronize()?;
    assert_eq!(s.stats().readbacks, before.readbacks);
    assert_eq!(s.stats().uploads, before.uploads);
    let f = values(&fused)?;
    compare(&values(&unfused)?, &as64(&f), 1e-6);
    let eval = |p: &[f64]| {
        let mut value = 0.;
        for i in 0..m {
            for j in 0..n {
                let mut z = p[m * k + k * n + j];
                for r in 0..k {
                    z += p[i * k + r] * p[m * k + r * n + j];
                }
                value += z.max(0.).powi(2);
            }
        }
        value / (m * n) as f64
    };
    compare(&values(&loss)?, &[eval(&as64(&all))], 3e-6);
    let numerical = finite_difference(as64(&all), eval);
    let mut actual = vec![];
    for t in [&x, &w, &b] {
        actual.extend(values(grads.get(t).unwrap())?);
    }
    let worst = compare(&actual, &numerical, 3e-6);
    eprintln!(
        "dense + shared branches: {} derivatives, max error {worst:e}",
        actual.len()
    );
    Ok(())
}

fn attention(s: &GpuSession, causal: bool) -> Result<()> {
    let (t, n, d) = (3, 5, 4);
    let all = numbers((t + 2 * n) * d, 3);
    let g = numbers(t * d, 9);
    let q = upload(s, &all[..t * d], &[1, 1, t, d])?;
    let k = upload(s, &all[t * d..(t + n) * d], &[1, 1, n, d])?;
    let v = upload(s, &all[(t + n) * d..], &[1, 1, n, d])?;
    let seed = upload(s, &g, &[1, 1, t, d])?;
    let mut tape = GpuTape::new();
    let before = s.stats();
    let y = tape.flash_attention(&q, &k, &v, causal)?;
    let grads = tape.backward_with(&y, &seed)?;
    s.synchronize()?;
    assert_eq!(s.stats().readbacks, before.readbacks);
    assert_eq!(s.stats().dispatches - before.dispatches, 3);
    let numerical = finite_difference(as64(&all), |p| {
        let mut value = 0.;
        for i in 0..t {
            let end = if causal { n - t + i + 1 } else { n };
            let mut divisor = 0.;
            let mut numerator = 0.;
            for j in 0..end {
                let score = (0..d)
                    .map(|r| p[i * d + r] * p[(t + j) * d + r])
                    .sum::<f64>()
                    / (d as f64).sqrt();
                let weight = score.exp();
                divisor += weight;
                numerator += weight
                    * (0..d)
                        .map(|a| p[(t + n + j) * d + a] * g[i * d + a] as f64)
                        .sum::<f64>();
            }
            value += numerator / divisor;
        }
        value
    });
    let mut actual = vec![];
    for t in [&q, &k, &v] {
        actual.extend(values(grads.get(t).unwrap())?);
    }
    let worst = compare(&actual, &numerical, 5e-6);
    eprintln!(
        "attention causal={causal}: {} derivatives, max error {worst:e}",
        actual.len()
    );
    Ok(())
}

fn optimizer(s: &GpuSession, adam: bool) -> Result<()> {
    let mut opt = if adam {
        GpuOptimizer::adamw(0.012, 0.03)?
    } else {
        GpuOptimizer::sgd(0.012, 0.8, 0.03)?
    };
    let data = numbers(259, 6);
    let mut weights = as64(&data);
    let mut m = vec![0f64; 259];
    let mut v = vec![0f64; 259];
    let original = upload(s, &data, &[259])?;
    let mut params = [original.clone()];
    let mut worst = 0f64;
    for step in 1..=12 {
        let grad = numbers(259, step * 3);
        let upstream = upload(s, &grad, &[259])?;
        let g = GpuTape::new().backward_with(&params[0], &upstream)?;
        let before = s.stats();
        opt.apply(&mut params, &g)?;
        assert_eq!(s.stats().dispatches - before.dispatches, 1);
        assert_eq!(s.stats().readbacks, before.readbacks);
        assert_eq!(opt.step(), step as u64);
        for (i, &gi) in grad.iter().enumerate() {
            let gi = gi as f64;
            if adam {
                m[i] = 0.9 * m[i] + 0.1 * gi;
                v[i] = 0.999 * v[i] + 0.001 * gi * gi;
                let mh = m[i] / (1. - 0.9f64.powi(step as i32));
                let vh = v[i] / (1. - 0.999f64.powi(step as i32));
                weights[i] *= 1. - 0.012 * 0.03;
                weights[i] -= 0.012 * mh / (vh.sqrt() + 1e-7);
            } else {
                m[i] = 0.8 * m[i] + gi + 0.03 * weights[i];
                weights[i] -= 0.012 * m[i];
            }
        }
        worst = worst.max(compare(&values(&params[0])?, &weights, 5e-6));
        let slots = opt.slots(0).unwrap();
        compare(&values(&slots[0])?, &m, 3e-6);
        if adam {
            compare(&values(&slots[1])?, &v, 2e-6);
        }
        assert!(opt.apply(&mut params, &g).is_err(), "reject stale gradient");
        assert_eq!(opt.step(), step as u64);
    }
    assert_eq!(values(&original)?, data);
    eprintln!("optimizer adamw={adam}, 12 steps, max weight error {worst:e}");
    Ok(())
}

fn errors(s: &GpuSession) -> Result<()> {
    let x = s.zeros([2, 4])?;
    let y = s.zeros([2, 4])?;
    let mut opt = GpuOptimizer::adamw(0.02, 0.)?;
    let grad = GpuTape::new().backward_with(&x, &y)?;
    let before = s.stats();
    assert!(opt.apply(&mut [x.clone(), x.clone()], &grad).is_err());
    assert!(opt.apply(&mut [x.clone(), y.clone()], &grad).is_err());
    assert_eq!(opt.step(), 0);
    assert!(GpuTape::new().backward(&x).is_err());
    assert!(GpuTape::new().backward_with(&x, &s.zeros([8])?).is_err());
    assert!(x.dense(&s.zeros([4, 3])?, &s.zeros([4])?, true).is_err());
    assert_eq!(s.stats().dispatches, before.dispatches);
    assert!(GpuOptimizer::sgd(0., 0., 0.).is_err());
    assert!(GpuOptimizer::sgd(1., 1., 0.).is_err());
    assert!(GpuOptimizer::adamw(f32::NAN, 0.).is_err());
    assert!(GpuOptimizer::new(UpdateRule::AdamW {
        lr: 0.01,
        beta1: 0.9,
        beta2: 1.,
        epsilon: 0.,
        decay: -1.
    })
    .is_err());
    Ok(())
}

#[test]
fn resident_numerics() -> Result<()> {
    let list = gpu_adapters();
    if list.is_empty() {
        assert!(std::env::var_os("TF_REQUIRE_WGPU").is_none());
        return Ok(());
    }
    let all = std::env::var_os("TF_ALL_ADAPTERS").is_some();
    for info in list.iter().take(if all { list.len() } else { 1 }) {
        eprintln!("{info:?}");
        let s = GpuSession::new(info.device)?;
        dense(&s)?;
        for width in [1, 7, 32, 128] {
            batched_attention(&s, width)?;
        }
        train_attention(&s)?;
        for flag in [false, true] {
            attention(&s, flag)?;
            optimizer(&s, flag)?;
        }
        errors(&s)?;
    }
    assert!(GpuSession::new(Device::Gpu(usize::MAX)).is_err());
    Ok(())
}

fn batched_attention(s: &GpuSession, d: usize) -> Result<()> {
    let mut rng = tf_core::Rng::from_seed(23);
    let mut make = |n| {
        Tensor::from_vec(
            (0..4 * n * d).map(|_| rng.uniform(-1., 1.)).collect(),
            [2, 2, n, d],
        )
    };
    let (q, k, v, dy) = (make(9)?, make(35)?, make(35)?, make(9)?);
    let y = tf_rs::flash_attention(&q, &k, &v, true, Device::Cpu)?;
    let expected = tf_rs::flash_attention_backward(&q, &k, &v, &y, &dy, true)?;
    let (q, k, v, dy) = (s.upload(&q)?, s.upload(&k)?, s.upload(&v)?, s.upload(&dy)?);
    let out = q.flash_attention(&k, &v, true)?;
    let actual = q.flash_backward(&k, &v, &out, &dy, true)?;
    compare(&values(&out)?, &as64(&y.to_vec()?), 2e-5);
    for (x, r) in actual.iter().zip(expected) {
        compare(&values(x)?, &as64(&r.to_vec()?), 2e-5);
    }
    Ok(())
}

// Learn the per-channel causal prefix mean with trainable Q, K and V projections.
// No tensor crosses the device boundary until the two scalar metrics are requested.
fn train_attention(s: &GpuSession) -> Result<()> {
    let (b, n, d) = (4, 9, 4);
    let mut rng = tf_core::Rng::from_seed(16);
    let x = (0..b * n * d)
        .map(|_| rng.uniform(-1., 1.))
        .collect::<Vec<_>>();
    let mut target = x.clone();
    for (src, dst) in x.chunks(n * d).zip(target.chunks_mut(n * d)) {
        for i in 0..n {
            for j in 0..d {
                dst[i * d + j] = (0..=i).map(|r| src[r * d + j]).sum::<f32>() / (i + 1) as f32;
            }
        }
    }
    let x = upload(s, &x, &[b * n, d])?;
    let y = upload(s, &target, &[b * n, d])?;
    let mut params = [
        upload(s, &numbers(d * d, 3), &[d, d])?,
        upload(s, &numbers(d * d, 7), &[d, d])?,
        upload(s, &numbers(d * d, 13), &[d, d])?,
    ];
    let mut opt = GpuOptimizer::adamw(0.045, 0.001)?;
    let forward = |p: &[GpuTensor; 3]| -> Result<_> {
        let mut tape = GpuTape::new();
        let mut project = |w: &GpuTensor| -> Result<_> {
            let z = tape.matmul(&x, w)?;
            tape.reshape(&z, [b, 1, n, d])
        };
        let (q, k, v) = (project(&p[0])?, project(&p[1])?, project(&p[2])?);
        let out = tape.flash_attention(&q, &k, &v, true)?;
        let out = tape.reshape(&out, [b * n, d])?;
        let loss = tape.mse(&out, &y)?;
        Ok((tape, loss))
    };
    let before = s.stats();
    let initial = forward(&params)?.1;
    for _ in 0..50 {
        let (tape, loss) = forward(&params)?;
        opt.apply(&mut params, &tape.backward(&loss)?)?;
    }
    let after = forward(&params)?.1;
    s.synchronize()?;
    assert_eq!(s.stats().uploads, before.uploads);
    assert_eq!(s.stats().readbacks, before.readbacks);
    let (a, z) = (
        initial.download()?.to_scalar()?,
        after.download()?.to_scalar()?,
    );
    eprintln!("causal training, 50 steps: {a} -> {z}");
    assert!(z < a * 0.08);
    Ok(())
}

#[test]
fn cli_validation() {
    let run = |args: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_tf-train-gpu"))
            .args(args)
            .output()
            .unwrap()
    };
    assert!(run(&["--help"]).status.success());
    for args in [
        ["--steps", "0"],
        ["--gpu", "bad"],
        ["--optimizer", "bad"],
        ["--other", "3"],
    ] {
        let result = run(&args);
        assert!(
            !result.status.success()
                && !String::from_utf8_lossy(&result.stderr).contains("panicked")
        );
    }
}
