#![cfg(feature = "wgpu")]
use tf_core::{f16_to_f32, f32_to_f16};
use tf_rs::{
    gpu_adapters, keras::*, set_global_seed, GpuPrecision as P, GpuSampler, GpuSession, GpuTape,
    GpuTensor as T, Quantization as Q, Result, Tensor,
};

fn read(x: &T) -> Result<Vec<f32>> {
    x.download()?.to_vec()
}
fn close(a: &[f32], b: &[f32], tol: f32) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut max = 0f32;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol,
            "index {i}: {x} vs {y} (tolerance {tol})"
        );
        max = max.max((x - y).abs());
    }
    max
}
fn half(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}
fn native(s: &GpuSession) -> Result<()> {
    let x = s.upload(&Tensor::full([1, 1], 1.0 + 1. / 1024.))?;
    if !s.supports_native_f16() {
        assert!(x.matrix(P::NativeF16).is_err());
        eprintln!("native fp16 unavailable: explicit error verified");
        return Ok(());
    }
    // Distinguish rounded f16 multiplication from packed storage + f32 multiplication.
    let square = |kind| -> Result<f32> {
        let a = x.matrix(kind)?;
        a.matmul(&a, false, false)?.download()?.to_scalar()
    };
    let native = square(P::NativeF16)?;
    let packed = square(P::F16)?;
    eprintln!("half product={native:?}, packed f32 product={packed:?}");
    assert_eq!(native, half(packed));
    assert_ne!(native, packed);
    let (m, k, n) = (5, 19, 17);
    let numbers = |len| {
        (0..len)
            .map(|i| 0.5 + 0.25 * (i as f32 * 0.73).cos())
            .collect::<Vec<_>>()
    };
    let (a, b) = (numbers(m * k), numbers(n * k));
    let x = s
        .upload(&Tensor::from_slice(&a, [m, k])?)?
        .matrix(P::NativeF16)?;
    let w = s
        .upload(&Tensor::from_slice(&b, [n, k])?)?
        .matrix(P::NativeF16)?;
    let expected: Vec<_> = (0..m * n)
        .map(|i| {
            (0..k)
                .map(|r| half(half(a[i / n * k + r]) * half(b[i % n * k + r])))
                .sum::<f32>()
        })
        .collect();
    close(&read(&x.matmul(&w, false, true)?)?, &expected, 1e-6);
    Ok(())
}

fn quantization(s: &GpuSession) -> Result<()> {
    let (m, k, n) = (3usize, 19usize, 11usize);
    let x: Vec<_> = (0..m * k).map(|i| (i as f32 * 0.39).cos()).collect();
    let a = s.upload(&Tensor::from_slice(&x, [m, k])?)?;
    let w: Vec<_> = (0..k * n)
        .map(|i| ((i as f32) * 0.7).sin() * (i % n) as f32 / 9.)
        .collect();
    let table = Tensor::from_slice(&w, [k, n])?;
    for (bits, bound, lanes) in [(Q::Int4, 7., 8), (Q::Int8, 127., 4)] {
        let mut rounded = w.clone();
        for j in 0..n {
            let scale = (0..k).map(|i| w[i * n + j].abs()).fold(0f32, f32::max) / bound;
            for i in 0..k {
                let idx = i * n + j;
                let r = if scale == 0. {
                    0.
                } else {
                    (w[idx] / scale).round_ties_even() * scale
                };
                assert!((r - w[idx]).abs() <= scale * 0.5 + 1e-6);
                rounded[idx] = r;
            }
        }
        let expected = Tensor::from_slice(&x, [m, k])?
            .matmul(&Tensor::from_slice(&rounded, [k, n])?)?
            .to_vec()?;
        for transposed in [false, true] {
            let t = if transposed {
                table.transpose_axes(0, 1)?
            } else {
                table.clone()
            };
            let matrix = s.upload(&t)?.quantize(bits, transposed)?;
            assert_eq!(
                matrix.storage_bytes(),
                (n * (k.div_ceil(lanes) + 1) * 4) as u64
            );
            let error = close(&read(&matrix.dequantize()?)?, &rounded, 2e-6);
            let product = close(&read(&matrix.matmul(&a)?)?, &expected, 1e-5);
            let ids = [0, 9, 2, 9];
            let rows = matrix.embedding(&s.token_ids(&ids, n, None)?)?;
            let gathered = (0..k * ids.len())
                .map(|i| rounded[(i % k) * n + ids[i / k]])
                .collect::<Vec<_>>();
            close(&read(&rows)?, &gathered, 2e-6);
            assert!(matrix.matmul(&rows.reshape([k, 4])?).is_err());
            eprintln!("{bits:?} transpose={transposed}: dequant error {error:e}, matmul error {product:e}");
        }
    }
    Ok(())
}

fn sampling(s: &GpuSession) -> Result<()> {
    let table = vec![vec![Some((0, 0)); 5]];
    let logits = s.upload(&Tensor::from_slice(
        &[4f32.ln(), 3f32.ln(), 2f32.ln(), 0., -10.],
        [1, 5],
    )?)?;
    let sample = |temp, k, p, r| -> Result<usize> {
        let mut sampler = GpuSampler::new(s, &table, 4, 1)?;
        sampler.draw(&logits, temp, k, p, r)?;
        assert!(sampler.draw(&logits, temp, k, p, r).is_err());
        Ok(sampler.finish()?[0])
    };
    assert_eq!(sample(0., 0, 1., 0.99)?, 0);
    assert_eq!(sample(1., 3, 0.72, 0.56)?, 0);
    assert_eq!(sample(1., 3, 0.72, 0.58)?, 1);
    assert_eq!(sample(1., 0, 1., 0.95)?, 3);
    assert_eq!(sample(2., 0, 1., 0.35)?, 1);
    assert!(sample(-1., 0, 1., 0.1).is_err());
    let mut invalid = GpuSampler::new(s, &table, 4, 1)?;
    invalid.draw(&s.upload(&Tensor::full([5], f32::NAN))?, 0., 0, 1., 0.)?;
    assert!(invalid.finish().is_err());
    assert!(GpuSampler::new(s, &[vec![None; 1025]], 1, 1).is_err());
    let mut mask = GpuSampler::new(
        s,
        &[
            vec![Some((1, 1)), None, None],
            vec![None, Some((0, 0)), None],
        ],
        2,
        2,
    )?;
    let equal = s.upload(&Tensor::zeros([3]))?;
    mask.draw(&equal, 0., 0, 1., 0.)?;
    mask.draw(&equal, 0., 0, 1., 0.)?;
    assert_eq!(mask.finish()?, [0, 1]);
    let mut filtered = GpuSampler::new(s, &[vec![Some((0, 1)), Some((0, 0)), None]], 2, 1)?;
    filtered.draw(&equal, 0., 0, 1., 0.)?;
    assert_eq!(filtered.finish()?, [1]);
    let mut stop = GpuSampler::new(s, &[vec![Some((0, 0)); 3]], 0, 2)?;
    stop.draw(&equal, 0., 0, 1., 0.)?;
    stop.draw(&equal, 1., 0, 1., 0.9)?;
    assert!(stop.finish()?.is_empty());
    Ok(())
}

fn trainer(s: &GpuSession, p: P, depth: usize) -> Result<GpuLanguageTrainer> {
    set_global_seed(35);
    let bpe = BpeTokenizer::train("Việt Nam", 12, 1)?;
    let cfg = DecoderConfig {
        width: 16,
        depth,
        heads: 2,
        max_seq_len: 24,
        ff_width: 27,
        vocab_size: bpe.vocab_size(),
    };
    GpuLanguageTrainer::new(s, bpe, cfg, p, GpuOptimizer::adamw(0.01, 0.01)?)
}

fn checkpointing(s: &GpuSession, p: P) -> Result<()> {
    let mut model = trainer(s, p, 4)?;
    let data = TokenBatch::from_text(
        model.tokenizer(),
        "long enough to fill a row\nsecond line\nViệt Nam\nabc",
        24,
        4,
    )?;
    let batch = model.upload(&data[0])?;
    let mut reference = Vec::new();
    let mut full_peak = 0;
    for recompute in [false, true] {
        model.set_gradient_checkpointing(recompute);
        s.reset_peak_live_bytes();
        let before = s.stats();
        let mut tape = GpuTape::new();
        let loss = model.loss(&mut tape, &batch)?;
        let saved = s.pool_stats().live_bytes;
        let g = tape.backward(&loss)?;
        let after = s.stats();
        assert_eq!(
            (before.uploads, before.readbacks),
            (after.uploads, after.readbacks)
        );
        let peak = s.pool_stats().peak_live_bytes;
        let mut result = read(&loss)?;
        for w in model.parameters() {
            result.extend(read(g.get(w).unwrap())?);
        }
        assert!(result.iter().all(|v| v.is_finite()));
        eprintln!("checkpoint {p:?} enabled={recompute} loss={} gradients={} live_after_forward={saved} peak={peak} dispatches={}",result[0],result.len()-1,after.dispatches-before.dispatches);
        if recompute {
            close(&result, &reference, 0.);
            assert!(peak < full_peak);
        } else {
            reference = result;
            full_peak = peak;
        }
    }
    let initial = model.train_step(&batch)?;
    for _ in 0..4 {
        model.train_step(&batch)?;
    }
    let end = model.loss(&mut GpuTape::new(), &batch)?;
    assert!(read(&end)?[0] < read(&initial)?[0]);
    // A shared parameter crossing the boundary twice must receive both paths.
    let x = s.upload(&Tensor::from_slice(&[2., -3.], [2])?)?;
    let mut tape = GpuTape::new();
    let y = tape.checkpoint(&[x.clone(), x.clone()], |inner, a| inner.mul(&a[0], &a[1]))?;
    let loss = tape.mean(&y)?;
    assert_eq!(read(tape.backward(&loss)?.get(&x).unwrap())?, [2., -3.]);
    Ok(())
}

// An independent dense CPU decoder with the same per-channel rounding.
// Compare arithmetic separately from the intended loss of precision.
fn cpu_quantized(cpu: &DecoderOnlyTransformer, bits: Q, ids: &Tensor) -> Result<Vec<f32>> {
    let model = DecoderOnlyTransformer::new(cpu.config())?;
    let bound = match bits {
        Q::Int4 => 7.,
        Q::Int8 => 127.,
    };
    for (src, dst) in cpu
        .trainable_variables()
        .into_iter()
        .zip(model.trainable_variables())
    {
        let value = src.value();
        let &[rows, cols] = value.dims() else {
            dst.assign(value);
            continue;
        };
        let tied = src.name() == "embedding/table";
        let (channels, size) = if tied { (rows, cols) } else { (cols, rows) };
        let mut data = value.to_vec()?;
        for j in 0..channels {
            let idx = |i| if tied { j * cols + i } else { i * cols + j };
            let scale = (0..size).map(|i| data[idx(i)].abs()).fold(0f32, f32::max) / bound;
            if scale > 0. {
                for i in 0..size {
                    let x = &mut data[idx(i)];
                    *x = (*x / scale).round_ties_even() * scale;
                }
            }
        }
        dst.assign(Tensor::from_vec(data, [rows, cols])?);
    }
    model.logits(ids)?.to_vec()
}

fn cache(s: &GpuSession) -> Result<()> {
    let trainer = trainer(s, P::F32, 2)?;
    let cpu = trainer.to_cpu()?;
    let tokens = [256, 15, 35, 8, 20, 19, 2, 1, 19, 140, 75, 41, 1];
    let ids = Tensor::from_vec_i64(
        tokens.iter().map(|&id| id as i64).collect(),
        [1, tokens.len()],
    )?;
    let dense = cpu.logits(&ids)?.to_vec()?;
    let mut sizes = vec![];
    for mode in [None, Some(Q::Int8), Some(Q::Int4)] {
        let decoder = trainer.decoder(mode)?;
        sizes.push(decoder.weight_bytes());
        let mut state = decoder.start(13)?;
        let mut cached = vec![];
        for chunk in [&tokens[..3], &tokens[3..10], &tokens[10..11], &tokens[11..]] {
            cached.extend(read(&state.append(chunk)?)?);
        }
        assert_eq!(state.position(), 13);
        assert!(state.append(&[1]).is_err());
        assert_eq!(state.position(), 13);
        state.reset();
        assert!(state.append(&[usize::MAX]).is_err());
        assert_eq!(state.position(), 0);
        let full = read(&state.append(&tokens)?)?;
        let err = close(&cached, &full, 2e-5);
        let delta = close(
            &full,
            &dense,
            match mode {
                None => 5e-5,
                Some(Q::Int8) => 0.04,
                Some(Q::Int4) => 0.6,
            },
        );
        if let Some(bits) = mode {
            let reference = cpu_quantized(&cpu, bits, &ids)?;
            let error = close(&full, &reference, 5e-5);
            eprintln!("{bits:?} vs quantized CPU logits: {error:e}");
        }
        eprintln!(
            "cache {mode:?} bytes={} chunk_error={err:e} vs_dense={delta:e}",
            decoder.weight_bytes()
        );
        let opts = Sampling {
            max_new_tokens: 8,
            ..Default::default()
        };
        let before = s.stats();
        let generated = decoder.generate("Việt", opts)?;
        let after = s.stats();
        assert_eq!(after.uploads - before.uploads, 2);
        assert_eq!(after.readbacks - before.readbacks, 1);
        assert_eq!(after.read_bytes - before.read_bytes, 36);
        if mode.is_none() {
            assert_eq!(generated, cpu.generate(trainer.tokenizer(), "Việt", opts)?);
        }
        let opts = Sampling {
            temperature: 0.8,
            top_k: 17,
            top_p: 0.9,
            ..opts
        };
        assert_eq!(decoder.generate("", opts)?, decoder.generate("", opts)?);
        assert!(decoder.generate(&"a".repeat(25), opts).is_err());
        assert_eq!(
            decoder.generate(
                "",
                Sampling {
                    max_new_tokens: 0,
                    ..opts
                }
            )?,
            ""
        );
    }
    assert!(sizes[0] > sizes[1] && sizes[1] > sizes[2]);
    Ok(())
}

#[test]
fn gpu_inference() -> Result<()> {
    let devices = gpu_adapters();
    if devices.is_empty() {
        assert!(std::env::var_os("TF_REQUIRE_WGPU").is_none());
        return Ok(());
    }
    let all = std::env::var_os("TF_ALL_ADAPTERS").is_some();
    for info in devices.iter().take(if all { devices.len() } else { 1 }) {
        eprintln!("{info:?}");
        let s = GpuSession::new(info.device)?;
        native(&s)?;
        quantization(&s)?;
        sampling(&s)?;
        cache(&s)?;
        checkpointing(&s, P::F32)?;
        if s.supports_native_f16() {
            checkpointing(&s, P::NativeF16)?;
        }
        assert_eq!(s.pool_stats().live_bytes, 0);
    }
    Ok(())
}

#[test]
fn cli_rejects_invalid_options() {
    let run = |args: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_tf-generate-gpu"))
            .args(args)
            .output()
            .unwrap()
    };
    assert!(run(&["--help"]).status.success());
    for args in [
        &["--prompt", "abc"][..],
        &["--quantize", "int3"],
        &["--precision", "fp8"],
        &[
            "--load",
            "file",
            "--precision",
            "fp16",
            "--quantize",
            "int4",
        ],
        &["--load", "file", "--top-p", "0"],
        &["--temperature", "NaN"],
        &["--prompt"],
    ] {
        let out = run(args);
        assert!(!out.status.success());
        assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked"));
    }
}
