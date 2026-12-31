//! Differentiate a fixed, non-symmetric projection of all outputs. Perturb every
//! scalar in inputs, initial states and learned tensors, including biases.
use tf_autograd::{GradientTape, TrackedTensor as T, Variable};
use tf_core::{Result, Tensor};
use tf_nn::*;

fn sample(shape: impl Into<tf_core::Shape>) -> Variable {
    Variable::new(Tensor::zeros(shape))
}
fn check(
    name: &str,
    mut parameters: Vec<Variable>,
    inputs: Vec<Variable>,
    forward: impl Fn(&[T]) -> Result<T>,
) -> Result<()> {
    let n = parameters.len();
    parameters.extend(inputs);
    for (i, v) in parameters.iter().enumerate() {
        let scale = if v.name().ends_with("gamma") || v.name().ends_with("_norm") {
            1.
        } else {
            0.
        };
        let values = (0..v.shape().numel())
            .map(|j| scale + 0.31 * ((7 * i + 13 * j + 1) as f32 * 0.73).sin())
            .collect();
        v.assign(Tensor::from_vec(values, v.shape())?);
    }
    let run = || {
        forward(
            &parameters[n..]
                .iter()
                .map(Variable::read)
                .collect::<Vec<_>>(),
        )
    };
    let (grads, coeff) = {
        let tape = GradientTape::new();
        let y = run()?;
        let w = (0..y.numel())
            .map(|j| ((5 * j + 2) as f32).cos() * 0.5)
            .collect::<Vec<_>>();
        let loss = y
            .mul(&Tensor::from_slice(&w, y.shape().clone())?.into())?
            .sum()?;
        (tape.gradients_for_vars(&loss, &parameters)?, w)
    };
    let mut max_abs = 0_f64;
    let mut checked = 0;
    for (i, (var, grad)) in parameters.iter().zip(grads).enumerate() {
        let grad =
            grad.unwrap_or_else(|| panic!("disconnected {name} variable {i}: {}", var.name()));
        assert_eq!(grad.dims(), var.shape().dims());
        let orig = var.value();
        let values = orig.to_vec()?;
        for (j, g) in grad.to_vec()?.into_iter().enumerate() {
            let eval = |delta: f32| -> Result<f64> {
                let mut changed = values.clone();
                changed[j] += delta;
                var.assign(Tensor::from_vec(changed, var.shape())?);
                Ok(run()?
                    .to_vec()?
                    .iter()
                    .zip(&coeff)
                    .map(|(&x, &w)| x as f64 * w as f64)
                    .sum())
            };
            let step = 0.002;
            let numerical = (eval(step)? - eval(-step)?) / (2. * step as f64);
            var.assign(orig.clone());
            let error = (numerical - g as f64).abs();
            assert!(
                error < 0.0005 + 0.003 * numerical.abs(),
                "{name} {} {i}/{j}: tape {g}, finite diff {numerical}, error {error}",
                var.name()
            );
            max_abs = max_abs.max(error);
            checked += 1;
        }
    }
    println!("{name}: checked {checked} derivatives, maximum absolute error {max_abs:e}");
    Ok(())
}
#[test]
fn lstm_bptt_including_initial_hidden_cell_and_padding() -> Result<()> {
    let m = Lstm::new(2, 2)?;
    check(
        "LSTM",
        m.trainable_variables(),
        vec![sample([2, 3, 2]), sample([2, 2]), sample([2, 2])],
        |x| {
            let y = m.run(&x[0], Some((&x[1], &x[2])), Some(&[3, 1]))?;
            T::concat(
                &[
                    &y.sequence,
                    &y.hidden.expand_dims(1)?,
                    &y.cell.expand_dims(1)?,
                ],
                1,
            )
        },
    )
}
#[test]
fn gru_bptt_including_initial_hidden_and_padding() -> Result<()> {
    let m = Gru::new(2, 2)?;
    check(
        "GRU",
        m.trainable_variables(),
        vec![sample([2, 3, 2]), sample([2, 2])],
        |x| {
            let y = m.run(&x[0], Some(&x[1]), Some(&[1, 3]))?;
            T::concat(&[&y.sequence, &y.hidden.expand_dims(1)?], 1)
        },
    )
}
#[test]
fn attention_cross_gradients_include_all_projections_and_mask() -> Result<()> {
    let m = MultiHeadAttention::new(4, 2)?;
    let mask = Tensor::from_vec_bool(
        vec![
            true, true, false, false, false, false, true, true, true, true, false, true,
        ],
        [2, 2, 3],
    )?;
    check(
        "MHA",
        m.trainable_variables(),
        vec![sample([2, 2, 4]), sample([2, 3, 4]), sample([2, 3, 4])],
        |x| Ok(m.attend(&x[0], &x[1], &x[2], Some(&mask), false)?.0),
    )
}
#[test]
fn transformer_gradients_through_both_stacks_and_inputs() -> Result<()> {
    let m = Transformer::new(TransformerConfig {
        width: 4,
        heads: 2,
        ff_width: 5,
        depth: 1,
        dropout: 0.,
    })?;
    check(
        "Transformer",
        m.trainable_variables(),
        vec![sample([1, 3, 4]), sample([1, 2, 4])],
        |x| m.transform(&x[0], &x[1], Some(&[2]), None, false),
    )
}

#[test]
fn batch_norm_gradients_for_channels_and_affine_parameters() -> Result<()> {
    let m = BatchNorm::new(2, 0.9, 1e-5)?;
    check(
        "BatchNorm",
        m.trainable_variables(),
        vec![sample([2, 2, 2, 2])],
        |x| m.call(&x[0], true),
    )
}

#[test]
fn tied_causal_decoder() -> Result<()> {
    let mut model = DecoderOnlyTransformer::new(DecoderConfig {
        vocab_size: 5,
        width: 4,
        heads: 2,
        ff_width: 5,
        depth: 1,
        max_seq_len: 4,
    })?;
    let ids = Tensor::from_vec_i64(vec![0, 2, 0, 3], [1, 4])?;
    check("decoder", model.trainable_variables(), vec![], |_| {
        model.logits(&ids)
    })?;
    model.set_acceleration(Some(tf_core::Device::Cpu))?;
    check("flash decoder", model.trainable_variables(), vec![], |_| {
        model.logits(&ids)
    })
}

#[test]
fn flash_attention_gradients_with_rectangular_queries() -> Result<()> {
    for causal in [false, true] {
        check(
            if causal { "flash causal" } else { "flash full" },
            vec![],
            vec![
                sample([1, 2, 3, 3]),
                sample([1, 2, 5, 3]),
                sample([1, 2, 5, 3]),
            ],
            |x| x[0].flash_attention(&x[1], &x[2], causal, tf_core::Device::Cpu),
        )?;
    }
    Ok(())
}
