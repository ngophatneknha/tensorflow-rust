use tf_rs::{keras::*, Device, GradientTape, Result, Tensor, TrackedTensor as T, Variable};
fn compare(a: &Tensor, b: &Tensor, tol: f32) -> Result<f32> {
    assert_eq!(a.dims(), b.dims());
    let mut worst = 0f32;
    for (x, y) in a.to_vec()?.iter().zip(b.to_vec()?) {
        let diff = (x - y).abs();
        assert!(diff < tol, "{x} vs {y}");
        worst = worst.max(diff);
    }
    Ok(worst)
}

fn flash_vjp(device: Device) -> Result<()> {
    // Non-contiguous Q/K/V, two KV tiles and a prefix of 32 cached tokens.
    let mut rng = tf_core::Rng::from_seed(27);
    let mut variable = |n| -> Result<Variable> {
        let t = Tensor::from_vec(
            (0..2 * n * 7).map(|_| rng.uniform(-1., 1.)).collect(),
            [1, n, 2, 7],
        )?;
        Ok(Variable::new(t.permute(&[0, 2, 1, 3])?))
    };
    let vars = [variable(5)?, variable(37)?, variable(37)?];
    let grad = variable(5)?.value();
    let run = |flash: bool| -> Result<_> {
        let tape = GradientTape::new();
        let [q, k, v] = vars.each_ref().map(Variable::read);
        let y = if flash {
            q.flash_attention(&k, &v, true, device)?
        } else {
            let mask = Tensor::from_vec_bool(
                (0..5 * 37).map(|i| i % 37 <= 32 + i / 37).collect(),
                [1, 1, 5, 37],
            )?;
            let logits = q
                .matmul(&k.transpose_axes(-1, -2)?)?
                .div_scalar(7f32.sqrt())?;
            T::where_cond(&mask, &logits, &Tensor::scalar(f32::NEG_INFINITY).into())?
                .softmax(-1)?
                .matmul(&v)?
        };
        let loss = y.mul(&grad.clone().into())?.sum()?;
        Ok((y.into_tensor(), tape.gradients_for_vars(&loss, &vars)?))
    };
    let (a, ga) = run(false)?;
    let (b, gb) = run(true)?;
    let mut worst = compare(&a, &b, 2e-5)?;
    for (u, v) in ga.into_iter().zip(gb) {
        worst = worst.max(compare(&u.unwrap(), &v.unwrap(), 2e-5)?);
    }
    eprintln!("flash forward and VJP {device}, max abs error {worst:e}");
    Ok(())
}

fn decoder(device: Device) -> Result<()> {
    static INIT: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = INIT.lock().unwrap();
    tf_rs::set_global_seed(54);
    let mut lm = DecoderOnlyTransformer::new(DecoderConfig {
        vocab_size: 11,
        width: 8,
        depth: 2,
        heads: 2,
        ff_width: 15,
        max_seq_len: 9,
    })?;
    drop(guard);
    let ids = Tensor::from_vec_i64(vec![1, 1, 2, 3, 5, 8, 3, 8, 0], [1, 9])?;
    let vars = lm.trainable_variables();
    let run = |lm: &DecoderOnlyTransformer| -> Result<_> {
        let tape = GradientTape::new();
        let logits = lm.logits(&ids)?;
        let loss = TokenCrossEntropy::default().compute(&ids, &logits)?;
        Ok((logits.into_tensor(), tape.gradients_for_vars(&loss, &vars)?))
    };
    let (a, ga) = run(&lm)?;
    lm.set_acceleration(Some(device))?;
    let (b, gb) = run(&lm)?;
    let mut worst = compare(&a, &b, 5e-5)?;
    for (u, v) in ga.into_iter().zip(gb) {
        worst = worst.max(compare(&u.unwrap(), &v.unwrap(), 5e-5)?);
    }
    eprintln!("decoder logits and gradients {device}, max abs error {worst:e}");
    lm.set_acceleration(None)?;
    compare(&a, lm.logits(&ids)?.tensor(), 1e-6)?;
    Ok(())
}

#[test]
fn cpu_flash_matches_dense_training() -> Result<()> {
    flash_vjp(Device::Cpu)?;
    decoder(Device::Cpu)
}
#[cfg(feature = "wgpu")]
#[test]
fn gpu_flash_matches_dense_training() -> Result<()> {
    if tf_rs::gpu_adapters().is_empty() {
        assert!(
            std::env::var_os("TF_REQUIRE_WGPU").is_none(),
            "no WGPU adapter"
        );
        return Ok(());
    }
    flash_vjp(Device::Gpu(0))?;
    decoder(Device::Gpu(0))
}

#[test]
fn benchmark_cli_handles_tails_and_invalid_options() {
    let run = |args: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_tf-accelerate"))
            .args(args)
            .output()
            .unwrap()
    };
    let out = run(&["--size", "17", "--runs", "1"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("flash_ms="));
    for args in [
        ["--size", "0"],
        ["--size", "2049"],
        ["--runs", "2"],
        ["--x", "0"],
    ] {
        assert!(!run(&args).status.success());
    }
    #[cfg(not(feature = "wgpu"))]
    assert!(!run(&["--gpu", "0"]).status.success());
}
