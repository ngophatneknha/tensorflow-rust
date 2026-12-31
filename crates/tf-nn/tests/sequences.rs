use tf_autograd::{GradientTape, TrackedTensor as T, Variable};
use tf_core::{Result, Tensor};
use tf_nn::*;
fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol, "{i}: {x} != {y}");
    }
}
fn input(data: &[f32], shape: [usize; 3]) -> T {
    Tensor::from_slice(data, shape).unwrap().into()
}
fn set(layer: &dyn Layer, values: &[&[f32]]) {
    let vars = layer.trainable_variables();
    assert_eq!(vars.len(), values.len());
    for (v, vals) in vars.iter().zip(values) {
        v.assign(Tensor::from_slice(vals, v.shape()).unwrap());
    }
}
fn sigmoid(v: f64) -> f64 {
    1. / (1. + (-v).exp())
}
#[test]
fn lstm_matches_scalar_cell_over_three_steps() -> Result<()> {
    let m = Lstm::new(1, 1)?;
    set(
        &m,
        &[
            &[0.2, -0.3, 0.4, 0.7],
            &[0.5, 0.1, -0.2, 0.3],
            &[0.1, 0.2, 0.3, -0.1],
        ],
    );
    let x = input(&[1., -2., 0.5], [1, 3, 1]);
    let h0 = Tensor::from_2d(&[&[0.3]])?.into();
    let c0 = Tensor::from_2d(&[&[-0.2]])?.into();
    let state = m.run(&x, Some((&h0, &c0)), None)?;
    let (mut h, mut c) = (0.3_f64, -0.2_f64);
    let mut seq = vec![];
    for v in [1., -2., 0.5] {
        c = sigmoid(-0.3 * v + 0.1 * h + 0.2) * c
            + sigmoid(0.2 * v + 0.5 * h + 0.1) * (0.4 * v - 0.2 * h + 0.3).tanh();
        h = sigmoid(0.7 * v + 0.3 * h - 0.1) * c.tanh();
        seq.push(h as f32);
    }
    close(&state.sequence.to_vec()?, &seq, 2e-6);
    close(&state.hidden.to_vec()?, &[h as f32], 2e-6);
    close(&state.cell.to_vec()?, &[c as f32], 2e-6);
    Ok(())
}
#[test]
fn gru_reset_after_matches_scalar_cell_with_recurrent_bias() -> Result<()> {
    let m = Gru::new(1, 1)?;
    set(
        &m,
        &[
            &[0.2, -0.3, 0.4],
            &[0.5, 0.1, -0.2],
            &[0.1, 0.2, 0.3],
            &[-0.1, 0.2, 0.5],
        ],
    );
    let x = input(&[1., -2., 0.5], [1, 3, 1]);
    let h0 = Tensor::from_2d(&[&[0.3]])?.into();
    let state = m.run(&x, Some(&h0), None)?;
    let mut h = 0.3_f64;
    let mut seq = vec![];
    for v in [1., -2., 0.5] {
        let z = sigmoid(0.2 * v + 0.5 * h);
        let r = sigmoid(-0.3 * v + 0.1 * h + 0.4);
        let n = (0.4 * v + 0.3 + r * (-0.2 * h + 0.5)).tanh();
        h = z * h + (1. - z) * n;
        seq.push(h as f32);
    }
    close(&state.sequence.to_vec()?, &seq, 2e-6);
    close(&state.hidden.to_vec()?, &[h as f32], 2e-6);
    Ok(())
}

#[test]
fn padding_and_chunked_recurrence_preserve_state() -> Result<()> {
    let x = input(&[1., 2., 3., 4., 5., 6.], [2, 3, 1]);
    let l = Lstm::new(1, 2)?;
    let g = Gru::new(1, 2)?;
    let h = T::constant(Tensor::ones([2, 2]));
    let a = l.run(&x, Some((&h, &h)), Some(&[2, 0]))?;
    let b = g.run(&x, Some(&h), Some(&[2, 0]))?;
    for out in [&a.sequence, &b.sequence] {
        close(&out.to_vec()?[4..], &[0.; 8], 0.);
    }
    for out in [&a.hidden, &a.cell, &b.hidden] {
        close(&out.to_vec()?[2..], &[1.; 2], 0.);
    }
    let start = input(&[1., 4.], [2, 1, 1]);
    let end = input(&[2., 3., 5., 6.], [2, 2, 1]);
    let part = l.run(&start, None, None)?;
    let last = l.run(&end, Some((&part.hidden, &part.cell)), None)?;
    close(&last.hidden.to_vec()?, &l.call(&x, false)?.to_vec()?, 1e-6);
    let part = g.run(&start, None, None)?;
    let last = g.run(&end, Some(&part.hidden), None)?;
    close(&last.hidden.to_vec()?, &g.call(&x, false)?.to_vec()?, 1e-6);
    assert!(g.run(&x, None, Some(&[4, 0])).is_err());
    assert!(l.run(&x, Some((&x, &h)), None).is_err());
    Ok(())
}

#[test]
fn attention_heads_match_independent_scaled_softmax_and_cross_values() -> Result<()> {
    let m = MultiHeadAttention::new(4, 2)?;
    let id = [
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ];
    set(
        &m,
        &[&id, &[0.; 4], &id, &[0.; 4], &id, &[0.; 4], &id, &[0.; 4]],
    );
    let q = input(&[1., 0., 1., 2.], [1, 1, 4]);
    let k = input(&[2., 2., 1., 0., 0., 3., 0., 2.], [1, 2, 4]);
    let v = input(&[2., 1., 3., 5., 0., -1., 1., 2.], [1, 2, 4]);
    let (y, w) = m.attend(&q, &k, &v, None, false)?;
    let (a, b) = (
        sigmoid(2. / 2_f64.sqrt()) as f32,
        sigmoid(-3. / 2_f64.sqrt()) as f32,
    );
    assert_eq!(w.dims(), [1, 2, 1, 2]);
    close(&w.to_vec()?, &[a, 1. - a, b, 1. - b], 2e-6);
    close(
        &y.to_vec()?,
        &[2. * a, 2. * a - 1., 1. + 2. * b, 2. + 3. * b],
        2e-6,
    );
    Ok(())
}

#[test]
fn causal_mask_padding_and_empty_attention_rows_are_exact() -> Result<()> {
    let m = MultiHeadAttention::new(2, 2)?.causal(true);
    let x = Variable::new(Tensor::from_vec(vec![1., 2., 3., 4., 5., 6.], [1, 3, 2])?);
    let mask = Tensor::from_vec_bool(
        vec![true, true, true, false, false, false, true, false, true],
        [1, 3, 3],
    )?;
    let tape = GradientTape::new();
    let t = x.read();
    let (out, weights) = m.attend(&t, &t, &t, Some(&mask), false)?;
    for head in weights.to_vec()?.chunks(9) {
        close(&head[..6], &[1., 0., 0., 0., 0., 0.], 0.);
        assert_eq!(head[7], 0.);
        assert!((head[6] + head[8] - 1.).abs() < 1e-6);
    }
    close(&out.to_vec()?[2..4], &[0., 0.], 0.);
    let grad = tape.gradient_one(&out.sum()?, x.id())?.unwrap().to_vec()?;
    close(&grad[2..4], &[0., 0.], 0.);
    assert!(grad.iter().all(|v| v.is_finite()));
    assert!(MultiHeadAttention::new(5, 2).is_err());
    assert!(MultiHeadAttention::new(4, 0).is_err());
    assert!(m
        .attend(&t, &t, &t, Some(&Tensor::ones([3, 3])), false)
        .is_err());
    Ok(())
}

fn config() -> TransformerConfig {
    TransformerConfig {
        width: 4,
        heads: 2,
        ff_width: 7,
        depth: 2,
        dropout: 0.,
    }
}
#[test]
fn transformer_respects_source_padding_and_decoder_causality() -> Result<()> {
    let m = Transformer::new(config())?;
    let src = input(&[1., 2., 3., 4., 2., 3., 1., 0., 6., 5., 2., 9.], [1, 3, 4]);
    let changed = input(
        &[1., 2., 3., 4., 2., 3., 1., 0., 99., -88., 15., -19.],
        [1, 3, 4],
    );
    let tgt = input(&[0., 2., 0., 1., 1., 1., 0., 4.], [1, 2, 4]);
    let other = input(&[0., 2., 0., 1., -9., 5., 13., 11.], [1, 2, 4]);
    let out = m.transform(&src, &tgt, Some(&[2]), None, false)?;
    let altered = m.transform(&changed, &other, Some(&[2]), None, false)?;
    assert_eq!(out.dims(), [1, 2, 4]);
    close(&out.to_vec()?[..4], &altered.to_vec()?[..4], 1e-6);
    close(
        &out.to_vec()?,
        &m.transform(&changed, &tgt, Some(&[2]), None, false)?
            .to_vec()?,
        1e-6,
    );
    let padded = m.transform(&src, &tgt, None, Some(&[1]), false)?;
    close(&padded.to_vec()?[4..], &[0.; 4], 0.);
    let from_memory = m.decode(
        &m.encode(&src, Some(&[2]), false)?,
        &tgt,
        Some(&[2]),
        None,
        false,
    )?;
    close(&out.to_vec()?, &from_memory.to_vec()?, 0.);
    assert!(m.transform(&src, &tgt, Some(&[4]), None, false).is_err());
    assert!(Transformer::new(TransformerConfig {
        depth: 0,
        ..config()
    })
    .is_err());
    assert!(Transformer::new(TransformerConfig {
        dropout: 1.,
        ..config()
    })
    .is_err());
    Ok(())
}

#[test]
fn positional_encoding_and_zero_sublayers_match_pre_norm_reference() -> Result<()> {
    let pe = sinusoidal_positions(2, 5)?;
    assert_eq!(pe.dims(), [1, 2, 5]);
    close(&pe.to_vec()?[..5], &[0., 1., 0., 1., 0.], 1e-7);
    close(&pe.to_vec()?[5..7], &[1_f32.sin(), 1_f32.cos()], 1e-6);
    let m = TransformerEncoder::new(config())?;
    for var in m.trainable_variables() {
        if var.name().ends_with("kernel") {
            var.assign(Tensor::zeros(var.shape()));
        }
    }
    let x = input(&[1., 2., 3., 4.], [1, 1, 4]);
    let expected = [1_f32, 3., 3., 5.].map(|v| (v - 3.) / (2.0_f32 + 1e-5).sqrt());
    close(&m.call(&x, false)?.to_vec()?, &expected, 1e-5);
    Ok(())
}

#[test]
fn recurrent_and_attention_invalid_inputs_are_errors() -> Result<()> {
    assert!(Gru::new(0, 1).is_err());
    assert!(Lstm::new(1, usize::MAX).is_err());
    let x = T::constant(Tensor::ones([2, 2, 2]));
    assert!(Lstm::new(3, 1)?.call(&x, false).is_err());
    assert!(MultiHeadAttention::new(2, 1)?.with_dropout(-0.1).is_err());
    let m = MultiHeadAttention::new(2, 1)?;
    let y = T::constant(Tensor::ones([1, 2, 2]));
    assert!(m.attend(&x, &y, &y, None, false).is_err());
    assert!(m
        .attend(&x, &x, &x, Some(&Tensor::ones([2, 2, 2])), false)
        .is_err());
    assert!(m
        .call(&T::constant(Tensor::ones([2, 0, 2])), false)
        .is_err());
    Ok(())
}

#[test]
fn causal_encoder_and_decoder_block_future_gradients_and_padding() -> Result<()> {
    let m = Transformer::new(config())?;
    let src = Variable::new(Tensor::from_vec(
        (1..=12).map(|i| i as f32 / 12.).collect(),
        [1, 3, 4],
    )?);
    let tgt = Variable::new(Tensor::ones([1, 3, 4]));
    let tape = GradientTape::new();
    let out = m.transform(&src.read(), &tgt.read(), Some(&[2]), None, false)?;
    let loss = out.slice(&[
        tf_core::SliceArg::Index(0),
        tf_core::SliceArg::Index(0),
        tf_core::SliceArg::Index(0),
    ])?;
    let g = tape.gradients_for_vars(&loss, &[src.clone(), tgt])?;
    close(&g[0].as_ref().unwrap().to_vec()?[8..], &[0.; 4], 0.);
    close(&g[1].as_ref().unwrap().to_vec()?[4..], &[0.; 8], 0.);
    let encoder = TransformerEncoder::new(config())?.causal(true);
    let a = encoder.call(&src.read(), false)?;
    let mut changed = src.value().to_vec()?;
    changed[8..].fill(100.);
    let b = encoder.call(&input(&changed, [1, 3, 4]), false)?;
    close(&a.to_vec()?[..8], &b.to_vec()?[..8], 1e-6);
    Ok(())
}
#[test]
fn dropout_is_disabled_at_inference_and_full_padding_is_finite() -> Result<()> {
    let encoder = TransformerEncoder::new(TransformerConfig {
        dropout: 0.3,
        ..config()
    })?;
    let x = T::constant(Tensor::ones([2, 4, 4]));
    let out = encoder.encode(&x, Some(&[0, 4]), false)?;
    close(&out.to_vec()?[..16], &[0.; 16], 0.);
    assert_eq!(
        out.to_vec()?,
        encoder.encode(&x, Some(&[0, 4]), false)?.to_vec()?
    );
    assert!(encoder
        .call(&x, true)?
        .to_vec()?
        .iter()
        .all(|v| v.is_finite()));
    Ok(())
}
#[test]
fn large_logits_remain_stable_with_a_fully_hidden_query() -> Result<()> {
    let m = MultiHeadAttention::new(2, 1)?;
    let id = [1., 0., 0., 1.];
    set(
        &m,
        &[&id, &[0.; 2], &id, &[0.; 2], &id, &[0.; 2], &id, &[1., 2.]],
    );
    let x = input(&[1000., -1000., -1000., 1000.], [1, 2, 2]);
    let mask = Tensor::from_vec_bool(vec![true, true, false, false], [1, 2, 2])?;
    let (out, w) = m.attend(&x, &x, &x, Some(&mask), false)?;
    close(&w.to_vec()?, &[1., 0., 0., 0.], 0.);
    close(&out.to_vec()?, &[1001., -998., 0., 0.], 0.);
    Ok(())
}
