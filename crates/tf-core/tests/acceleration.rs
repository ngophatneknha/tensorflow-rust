use tf_core::{Device, Result, Rng, Tensor};

fn data(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::from_seed(seed);
    (0..n).map(|_| rng.uniform(-1., 1.)).collect()
}

fn check_matmul(device: Device) -> Result<()> {
    let mut worst = 0f64;
    for (m, k, n) in [
        (0, 4, 3),
        (5, 0, 3),
        (1, 7, 0),
        (1, 1, 1),
        (3, 5, 7),
        (4, 16, 16),
        (5, 17, 31),
        (7, 33, 64),
        (19, 127, 129),
        (34, 137, 77),
        (129, 133, 135),
    ] {
        let a = data(m * k, 11);
        let b = data(n * k, 13);
        let x = Tensor::from_slice(&a, [m, k])?;
        let y = Tensor::from_slice(&b, [n, k])?.transpose_axes(0, 1)?;
        let z = x.matmul_on(&y, device)?;
        assert_eq!(z.dims(), [m, n]);
        for (p, got) in z.to_vec()?.into_iter().enumerate() {
            let expected = (0..k)
                .map(|r| a[p / n * k + r] as f64 * b[p % n * k + r] as f64)
                .sum::<f64>();
            let error = (got as f64 - expected).abs();
            assert!(
                error < 2e-5 + 2e-6 * expected.abs(),
                "{device} {m}x{k}x{n} element {p}: {got} vs {expected}"
            );
            worst = worst.max(error);
        }
    }
    eprintln!("matmul {device} max abs error {worst:e}");
    Ok(())
}

fn batches(device: Device) -> Result<()> {
    let a = data(2 * 5 * 7, 5);
    let b = data(3 * 7 * 11, 6);
    let x = Tensor::from_slice(&a, [2, 1, 5, 7])?;
    let y = Tensor::from_slice(&b, [3, 7, 11])?;
    let z = x.matmul_on(&y, device)?;
    assert_eq!(z.dims(), [2, 3, 5, 11]);
    for (i, &actual) in z.to_vec()?.iter().enumerate() {
        let row = (i / 165) * 5 + i / 11 % 5;
        let expected = (0..7)
            .map(|r| a[row * 7 + r] as f64 * b[(i / 55 % 3 * 7 + r) * 11 + i % 11] as f64)
            .sum::<f64>();
        assert!(
            (actual as f64 - expected).abs() < 2e-6,
            "index {i}: {actual} vs {expected}"
        );
    }
    assert!(x.matmul_on(&x, device).is_err());
    assert!(x.matmul_on(&Tensor::zeros([3, 2, 7, 1]), device).is_err());
    Ok(())
}

#[test]
fn simd_and_batch_broadcast_match_f64() -> Result<()> {
    eprintln!("SIMD width {}", tf_core::simd_lanes());
    check_matmul(Device::Cpu)?;
    batches(Device::Cpu)
}

#[test]
fn unavailable_devices_do_not_silently_compute_on_cpu() {
    let x = Tensor::ones([2, 2]);
    assert!(x.matmul_on(&x, Device::Gpu(usize::MAX)).is_err());
    #[cfg(not(feature = "wgpu"))]
    assert!(x.matmul_on(&x, Device::Gpu(0)).is_err());
}

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_matches_scalar_reference() -> Result<()> {
    let adapters = tf_core::gpu_adapters();
    eprintln!("{adapters:?}");
    if adapters.is_empty() {
        assert!(
            std::env::var_os("TF_REQUIRE_WGPU").is_none(),
            "no WGPU adapter"
        );
        return Ok(());
    }
    for info in adapters
        .iter()
        .take(if std::env::var_os("TF_ALL_ADAPTERS").is_some() {
            adapters.len()
        } else {
            1
        })
    {
        let dev = info.device;
        check_matmul(dev)?;
        batches(dev)?;
        compare_flash(dev)?;
        let x = Tensor::ones([1, 1, 1, 129]);
        assert!(tf_core::flash_attention(&x, &x, &x, false, dev).is_err());
        assert!(x.cast(tf_core::DType::F64).matmul_on(&x, dev).is_err());
    }
    Ok(())
}

fn compare_flash(device: Device) -> Result<()> {
    let mut worst = 0f64;
    for (rows, keys, d, causal) in [
        (1, 1, 1, false),
        (3, 2, 7, false),
        (1, 39, 5, true),
        (9, 9, 16, true),
        (11, 37, 13, true),
        (33, 65, 32, false),
        (35, 35, 64, true),
        (9, 17, 128, false),
    ] {
        let (q, k, v) = (
            data(4 * rows * d, 17),
            data(4 * keys * d, 23),
            data(4 * keys * d, 29),
        );
        let y = tf_core::flash_attention(
            &Tensor::from_slice(&q, [2, 2, rows, d])?,
            &Tensor::from_slice(&k, [2, 2, keys, d])?,
            &Tensor::from_slice(&v, [2, 2, keys, d])?,
            causal,
            device,
        )?;
        assert_eq!(y.dims(), [2, 2, rows, d]);
        for (i, actual) in y.to_vec()?.chunks_exact(d).enumerate() {
            let end = if causal {
                keys - rows + i % rows + 1
            } else {
                keys
            };
            let start = i / rows * keys;
            let mut scores = (start..start + end)
                .map(|j| {
                    (0..d)
                        .map(|a| q[i * d + a] as f64 * k[j * d + a] as f64)
                        .sum::<f64>()
                        / (d as f64).sqrt()
                })
                .collect::<Vec<_>>();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for s in &mut scores {
                *s = (*s - max).exp();
            }
            let sum = scores.iter().sum::<f64>();
            for (a, &z) in actual.iter().enumerate() {
                let expected = scores
                    .iter()
                    .enumerate()
                    .map(|(j, p)| p * v[(start + j) * d + a] as f64)
                    .sum::<f64>()
                    / sum;
                let error = (z as f64 - expected).abs();
                assert!(
                    error < 3e-5,
                    "{device} {rows}x{keys}x{d}, row {i}, col {a}: {z} vs {expected}"
                );
                worst = worst.max(error);
            }
        }
    }
    eprintln!("flash {device} max abs error {worst:e}");
    let q = Tensor::full([1, 1, 1, 1], 1000.);
    let mut keys = vec![-1000.; 33];
    keys[32] = 1000.;
    let k = Tensor::from_vec(keys, [1, 1, 33, 1])?;
    let v = Tensor::from_vec((0..33).map(|i| i as f32).collect(), [1, 1, 33, 1])?;
    assert_eq!(
        tf_core::flash_attention(&q, &k, &v, true, device)?.to_vec()?,
        [32.]
    );
    Ok(())
}

#[test]
fn online_softmax_matches_independent_f64() -> Result<()> {
    compare_flash(Device::Cpu)?;
    let x = Tensor::ones([1, 1, 3, 4]);
    let y = Tensor::ones([1, 1, 2, 4]);
    for a in [
        Tensor::ones([1, 3, 4]),
        Tensor::ones([2, 1, 3, 4]),
        Tensor::ones([1, 1, 3, 5]),
        Tensor::ones([1, 1, 0, 4]),
        x.cast(tf_core::DType::F64),
    ] {
        assert!(tf_core::flash_attention(&a, &x, &x, false, Device::Cpu).is_err());
    }
    assert!(tf_core::flash_attention(&x, &y, &y, true, Device::Cpu).is_err());
    assert!(tf_core::flash_attention(&x, &y, &x, false, Device::Cpu).is_err());
    Ok(())
}

// Exceed the packing threshold and exercise both a partial row panel and
// a partial SIMD column tile. A selector matrix makes every answer exact.
#[test]
fn large_packed_rhs_and_tails_preserve_selected_rows() -> Result<()> {
    let (m, k, n) = (129, 513, 1025);
    let mut a = vec![0.; m * k];
    for i in 0..m {
        a[i * k + (i * 13) % k] = 1.;
    }
    let b = data(k * n, 29);
    let z = Tensor::from_vec(a, [m, k])?.matmul(&Tensor::from_slice(&b, [k, n])?)?;
    for (i, row) in z.as_f32_slice().unwrap().chunks_exact(n).enumerate() {
        let offset = (i * 13) % k * n;
        assert_eq!(row, &b[offset..offset + n]);
    }
    Ok(())
}
