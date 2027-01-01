#![cfg(feature = "wgpu")]
use tf_core::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use tf_rs::{
    gpu_adapters, keras::*, set_global_seed, GpuPrecision as P, GpuSession, GpuTape, GpuTensor,
    GradientTape, Result, Tensor,
};

fn compare(a: &[f32], b: &[f32], limit: f32) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut worst = 0f32;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let e = (x - y).abs();
        assert!(
            e <= limit,
            "index {i}: {x} vs {y}, error {e}, limit {limit}"
        );
        worst = worst.max(e)
    }
    worst
}
fn values(t: &GpuTensor) -> Result<Vec<f32>> {
    t.download()?.to_vec()
}
fn pool(s: &GpuSession) -> Result<()> {
    let x = s.upload(&Tensor::full([4], 2.))?;
    let view = x.reshape([2, 2])?;
    let snapshot = x.scale(3.)?;
    drop(x);
    let zero = s.zeros([4])?;
    assert_eq!(s.pool_stats().reuses, 0);
    assert_eq!(values(&view)?, [2.; 4]);
    drop(view);
    let y = s.zeros([4])?;
    assert_eq!(s.pool_stats().reuses, 1);
    assert_eq!(values(&y)?, [0.; 4]);
    // Reuse a pending output before submitting the command that reads it.
    let temp = snapshot.scale(3.)?;
    let saved = temp.scale(4.)?;
    drop(temp);
    let z = s.zeros([4])?;
    assert_eq!(values(&saved)?, [72.; 4]);
    assert_eq!(values(&z)?, [0.; 4]);
    assert_eq!(values(&zero)?, [0.; 4]);
    drop((snapshot, y, z, saved, zero));
    assert_eq!(s.pool_stats().cached_bytes, 32);
    s.trim_pool();
    assert_eq!(s.pool_stats().cached_bytes, 0);
    drop(s.zeros([9])?);
    assert_eq!(s.pool_stats().cached_bytes, 0);
    Ok(())
}

fn rounded(x: f32, p: P) -> f32 {
    match p {
        P::F32 => x,
        P::BF16 => bf16_to_f32(f32_to_bf16(x)),
        P::F16 | P::NativeF16 => f16_to_f32(f32_to_f16(x)),
    }
}
fn projections(s: &GpuSession, p: P) -> Result<()> {
    let mut input = vec![
        -0.,
        0.,
        1.,
        -1.,
        65504.,
        1. + 1. / 2048.,
        1. + 3. / 2048.,
        1. + 1. / 256.,
        1. + 3. / 256.,
        2f32.powi(-14),
        2f32.powi(-24),
    ];
    input.extend((0..512).map(|i| ((i as f32) * 0.731).sin() * 3.7));
    let packed = s
        .upload(&Tensor::from_slice(&input, [1, input.len()])?)?
        .matrix(p)?;
    assert_eq!(
        packed.storage_bytes(),
        4 * if p == P::F32 { 523 } else { 262 }
    );
    let actual = values(&packed.unpack()?)?;
    compare(
        &actual,
        &input.iter().map(|&x| rounded(x, p)).collect::<Vec<_>>(),
        0.,
    );
    let (m, k, n) = (5, 19, 17);
    let tensor = |a, b| {
        Tensor::from_vec(
            (0..a * b).map(|i| (0.3 + i as f32 * 0.11).cos()).collect(),
            [a, b],
        )
    };
    let cast = |t: &Tensor| {
        Tensor::from_vec(
            t.to_vec()?.into_iter().map(|x| rounded(x, p)).collect(),
            t.shape().clone(),
        )
    };
    let transpose = |t: &Tensor| t.transpose_axes(0, 1);
    let x = tensor(m, k)?;
    let seed = tensor(m, n)?;
    for tw in [true, false] {
        let w = if tw { tensor(n, k)? } else { tensor(k, n)? };
        let (a, b) = (s.upload(&x)?, s.upload(&w)?);
        let mut tape = GpuTape::new();
        let out = tape.project(&a, &b, p, tw)?;
        let g = tape.backward_with(&out, &s.upload(&seed)?)?;
        let xr = cast(&x)?;
        let wr = if tw {
            transpose(&cast(&w)?)?
        } else {
            cast(&w)?
        };
        let dw = transpose(&xr)?.matmul(&seed)?;
        let dw = if tw { transpose(&dw)? } else { dw };
        compare(&values(&out)?, &xr.matmul(&wr)?.to_vec()?, 1e-5);
        compare(
            &values(g.get(&a).unwrap())?,
            &seed.matmul(&transpose(&wr)?)?.to_vec()?,
            1e-5,
        );
        compare(&values(g.get(&b).unwrap())?, &dw.to_vec()?, 1e-5);
    }
    Ok(())
}

fn primitives(s: &GpuSession) -> Result<()> {
    assert!(s.token_ids(&[3], 3, None).is_err());
    let ids = s.token_ids(&[1, 1, 0], 3, None)?;
    let x = s.upload(&Tensor::from_slice(&[3., 4., 1., 2., 5., 6.], [3, 2])?)?;
    assert_eq!(values(&x.embedding(&ids)?)?, [1., 2., 1., 2., 3., 4.]);
    assert_eq!(values(&x.scatter_sum(&ids)?)?, [5., 6., 4., 6., 0., 0.]);
    let x = s.upload(&Tensor::from_slice(&[1e4, 1e4, -1e4, 0., 20., 0.], [2, 3])?)?;
    let labels = s.token_ids(&[0, 2], 3, Some(2))?;
    let mut tape = GpuTape::new();
    let y = tape.token_loss(&x, &labels)?;
    let g = tape.backward_with(&y, &s.upload(&Tensor::scalar(3.))?)?;
    compare(&values(&y)?, &[2f32.ln()], 1e-6);
    compare(
        &values(g.get(&x).unwrap())?,
        &[-1.5, 1.5, 0., 0., 0., 0.],
        1e-6,
    );
    assert!(x.token_loss(&s.token_ids(&[2, 2], 3, Some(2))?).is_err());
    assert!(x.split_heads(1, 1, true).is_err());
    let x = s.upload(&Tensor::from_vec(
        (0..120).map(|i| (i as f32).sin()).collect(),
        [10, 12],
    )?)?;
    let y = x.split_heads(2, 3, true)?;
    assert_eq!(y.dims(), [2, 3, 5, 4]);
    compare(&values(&y.merge_heads(true)?)?, &values(&x)?, 2e-6);
    Ok(())
}

fn config(bpe: &BpeTokenizer) -> DecoderConfig {
    DecoderConfig {
        width: 8,
        heads: 2,
        depth: 2,
        ff_width: 13,
        max_seq_len: 12,
        vocab_size: bpe.vocab_size(),
    }
}
fn decoder(s: &GpuSession) -> Result<()> {
    set_global_seed(83);
    let bpe = BpeTokenizer::train("rust", 0, 1)?;
    let model = DecoderOnlyTransformer::new(config(&bpe))?;
    let data = TokenBatch {
        inputs: Tensor::from_vec_i64(vec![256, 1, 2, 1, 3, 256, 2, 4, 258, 258], [2, 5])?,
        targets: Tensor::from_vec_i64(vec![1, 2, 1, 3, 257, 2, 4, 257, 258, 258], [2, 5])?,
    };
    let vars = model.trainable_variables();
    let cpu = GradientTape::new();
    let logits = model.logits(&data.inputs)?;
    let loss = TokenCrossEntropy {
        ignore_id: Some(BpeTokenizer::PAD),
    }
    .compute(&data.targets, &logits)?;
    let reference = cpu.gradients_for_vars(&loss, &vars)?;
    for (p, tol) in [(P::F32, 5e-5), (P::F16, 0.01), (P::BF16, 0.08)] {
        let gpu = GpuLanguageTrainer::from_cpu(
            s,
            bpe.clone(),
            &model,
            p,
            GpuOptimizer::adamw(0.01, 0.)?,
        )?;
        let batch = gpu.upload(&data)?;
        let scores = gpu.logits(&mut GpuTape::new(), &batch)?;
        let changed = TokenBatch {
            inputs: Tensor::from_vec_i64(vec![256, 1, 2, 5, 4, 256, 2, 4, 258, 258], [2, 5])?,
            targets: data.targets.clone(),
        };
        let altered = gpu.logits(&mut GpuTape::new(), &gpu.upload(&changed)?)?;
        let prefix = 3 * gpu.config().vocab_size;
        compare(
            &values(&scores)?[..prefix],
            &values(&altered)?[..prefix],
            0.,
        );
        let mut tape = GpuTape::new();
        let y = gpu.loss(&mut tape, &batch)?;
        let grads = tape.backward(&y)?;
        let err = compare(&values(&scores)?, &logits.to_vec()?, tol);
        let le = compare(&values(&y)?, &[loss.to_scalar()?], tol);
        let mut worst = 0f32;
        let mut count = 0;
        for (x, g) in gpu.parameters().iter().zip(&reference) {
            let expected = g.as_ref().unwrap().to_vec()?;
            count += expected.len();
            worst = worst.max(compare(&values(grads.get(x).unwrap())?, &expected, tol));
        }
        assert_eq!(count, model.count_params());
        eprintln!(
            "decoder {p:?}: {count} derivatives, max error {worst:e}, logits {err:e}, loss {le:e}"
        );
    }
    Ok(())
}

fn resume(s: &GpuSession, p: P, adam: bool) -> Result<()> {
    set_global_seed(17);
    let bpe = BpeTokenizer::train("one two one", 4, 1)?;
    let data = TokenBatch::from_text(&bpe, "one two one\none", 12, 2)?;
    let mut cfg = config(&bpe);
    cfg.depth = 1;
    let opt = if adam {
        GpuOptimizer::adamw(0.025, 0.01)?
    } else {
        GpuOptimizer::sgd(0.08, 0.85, 0.001)?
    };
    let mut trainer = GpuLanguageTrainer::new(s, bpe, cfg, p, opt)?;
    let batch = trainer.upload(&data[0])?;
    let dir = std::env::temp_dir().join(format!("tf-gpu-test-{}-{p:?}-{adam}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("state.json");
    trainer.save(&file)?;
    assert_eq!(GpuLanguageTrainer::load(s, &file)?.step(), 0);
    let before = s.stats();
    let initial = trainer.train_step(&batch)?;
    for _ in 1..5 {
        trainer.train_step(&batch)?;
    }
    let alloc = s.pool_stats().allocations;
    for _ in 5..12 {
        trainer.train_step(&batch)?;
    }
    let end = trainer.loss(&mut GpuTape::new(), &batch)?;
    s.synchronize()?;
    assert_eq!(s.stats().uploads, before.uploads);
    assert_eq!(s.stats().readbacks, before.readbacks);
    assert_eq!(s.pool_stats().allocations, alloc);
    let (a, b) = (
        initial.download()?.to_scalar()?,
        end.download()?.to_scalar()?,
    );
    eprintln!("training {p:?} adam={adam}: {a} -> {b}, 12 updates, zero tensor transfers");
    assert!(b < a * 0.85);
    trainer.save(&file)?;
    let mut loaded = GpuLanguageTrainer::load(s, &file)?;
    assert_eq!(loaded.step(), 12);
    assert_eq!(loaded.precision(), p);
    assert_eq!(loaded.tokenizer().merges(), trainer.tokenizer().merges());
    for _ in 0..3 {
        trainer.train_step(&batch)?;
        loaded.train_step(&batch)?;
    }
    let a = dir.join("a.json");
    let b = dir.join("b.json");
    trainer.save(&a)?;
    loaded.save(&b)?;
    assert!(
        std::fs::read(&a).unwrap() == std::fs::read(&b).unwrap(),
        "weights or optimizer diverged"
    );
    let original = std::fs::read_to_string(&file).unwrap();
    let uploads = s.stats().uploads;
    for bad in [
        original[..original.len() / 2].to_owned(),
        original.replace("gpu-decoder/1", "gpu-decoder/9"),
        original.replace("embedding/table", "other"),
        original.replace("\"step\":12", "\"step\":0"),
        original.replacen("\"slots\":[[", "\"slots\":[[0,", 1),
    ] {
        assert_ne!(bad, original);
        std::fs::write(&file, bad).unwrap();
        assert!(GpuLanguageTrainer::load(s, &file).is_err());
    }
    assert_eq!(s.stats().uploads, uploads);
    for path in [a, b, file] {
        std::fs::remove_file(path).unwrap();
    }
    std::fs::remove_dir(dir).unwrap();
    Ok(())
}

#[test]
fn gpu_transformer() -> Result<()> {
    let devices = gpu_adapters();
    if devices.is_empty() {
        assert!(std::env::var_os("TF_REQUIRE_WGPU").is_none());
        return Ok(());
    }
    let all = std::env::var_os("TF_ALL_ADAPTERS").is_some();
    for info in devices.iter().take(if all { devices.len() } else { 1 }) {
        eprintln!("{info:?}");
        pool(&GpuSession::with_pool_limit(info.device, 32)?)?;
        let s = GpuSession::new(info.device)?;
        primitives(&s)?;
        finite_difference(&s)?;
        half_roundtrip(&s)?;
        for p in [P::F32, P::F16, P::BF16] {
            projections(&s, p)?;
        }
        decoder(&s)?;
        for p in [P::F32, P::F16, P::BF16] {
            resume(&s, p, true)?;
        }
        resume(&s, P::F32, false)?;
    }
    Ok(())
}

#[test]
fn transformer_cli_rejects_ambiguous_inputs() {
    let run = |args: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_tf-train-transformer"))
            .args(args)
            .output()
            .unwrap()
    };
    assert!(run(&["--help"]).status.success());
    for args in [
        &["--steps", "0"][..],
        &["--gpu", "x"],
        &["--precision", "f8"],
        &["--demo", "--train", "example"],
        &["--resume", "state"],
        &["--resume", "state", "--demo", "--precision", "f32"],
        &["--steps", "2", "--steps", "3"],
        &["--save"],
    ] {
        let output = run(args);
        assert!(!output.status.success());
        assert!(!String::from_utf8_lossy(&output.stderr).contains("panicked"));
    }
}

// Independent f64 central differences exercise the normalization, scale,
// rotation adjoint and SiLU derivative, including a nearly zero row.
fn finite_difference(s: &GpuSession) -> Result<()> {
    let mut v: Vec<_> = (0..40).map(|i| (i as f32 * 0.81).cos()).collect();
    for x in &mut v[..8] {
        *x *= 0.0001;
    }
    let seed: Vec<_> = (0..32).map(|i| (i as f32 * 1.7).sin()).collect();
    let x = s.upload(&Tensor::from_slice(&v[..32], [4, 8])?)?;
    let gamma = s.upload(&Tensor::from_slice(&v[32..], [8])?)?;
    let mut tape = GpuTape::new();
    let z = tape.rms_norm(&x, &gamma)?;
    let z = tape.split_heads(&z, 1, 2, true)?;
    let z = tape.silu(&z)?;
    let grads = tape.backward_with(&z, &s.upload(&Tensor::from_slice(&seed, [1, 2, 4, 4])?)?)?;
    let scalar = |v: &[f64]| {
        let mut sum = 0.;
        for t in 0..4 {
            let row = &v[t * 8..t * 8 + 8];
            let rms = (1e-5 + row.iter().map(|x| x * x).sum::<f64>() / 8.).sqrt();
            for j in (0..8).step_by(2) {
                let (a, b) = (row[j] * v[32 + j] / rms, row[j + 1] * v[33 + j] / rms);
                let (sin, cos) = (t as f64 * 10000f64.powf(-((j % 4) as f64) / 4.)).sin_cos();
                for (k, r) in [a * cos - b * sin, a * sin + b * cos]
                    .into_iter()
                    .enumerate()
                {
                    sum += r / (1. + (-r).exp()) * seed[j / 4 * 16 + t * 4 + j % 4 + k] as f64;
                }
            }
        }
        sum
    };
    let mut point: Vec<_> = v.into_iter().map(f64::from).collect();
    let mut worst = 0f64;
    for (i, g) in values(grads.get(&x).unwrap())?
        .into_iter()
        .chain(values(grads.get(&gamma).unwrap())?)
        .enumerate()
    {
        let old = point[i];
        let h = 1e-7;
        point[i] = old + h;
        let plus = scalar(&point);
        point[i] = old - h;
        let minus = scalar(&point);
        point[i] = old;
        let expected = (plus - minus) / (2. * h);
        let scaled = (g as f64 - expected).abs() / (1. + expected.abs());
        assert!(scaled < 1e-5, "index {i}: {g} vs {expected}");
        worst = worst.max(scaled);
    }
    eprintln!("RMSNorm, RoPE and SiLU: 40 central differences, max scaled error {worst:e}");
    Ok(())
}

fn half_roundtrip(s: &GpuSession) -> Result<()> {
    let finite: Vec<_> = (0..=u16::MAX)
        .map(f16_to_f32)
        .filter(|x| x.is_finite())
        .collect();
    let x = s.upload(&Tensor::from_slice(&finite, [1, finite.len()])?)?;
    let decoded = values(&x.matrix(P::F16)?.unpack()?)?;
    for (&actual, &expected) in decoded.iter().zip(&finite) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    eprintln!("FP16: {} finite encodings round-trip exactly", finite.len());
    Ok(())
}
