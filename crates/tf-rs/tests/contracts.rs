//! Regression tests for public training, shape and differentiation contracts.
mod common;
use common::{assert_close, numerical_grad};
use tf_rs::keras::{
    Activation, BinaryCrossentropy, CategoricalCrossentropy, Dense, Loss, MeanSquaredError,
    Sequential, SparseCategoricalCrossentropy, SGD,
};
use tf_rs::{GradientTape, Padding, Result, Tensor, TrackedTensor};

#[test]
fn logits_loss_and_gradient_survive_extreme_errors() -> Result<()> {
    let loss = BinaryCrossentropy::new(true);
    let x = TrackedTensor::constant(Tensor::from_1d(&[1000., -1000., 0., -1000.]));
    let labels = Tensor::from_1d(&[0., 1., 1., 0.]);
    let tape = GradientTape::new();
    tape.watch(&x);
    let value = loss.compute(&labels, &x)?;
    assert_close(&[value.to_scalar()?], &[(2000. + 2_f32.ln()) / 4.], 1e-4);
    let grad = tape.gradient_one(&value, x.id())?.unwrap();
    assert_close(&grad.to_vec()?, &[0.25, -0.25, -0.125, 0.], 1e-6);
    Ok(())
}

#[test]
fn binary_loss_matches_finite_differences_and_preserves_small_tails() -> Result<()> {
    let loss = BinaryCrossentropy::new(true);
    let labels = Tensor::from_1d(&[0., 0.25, 1.]);
    let x = TrackedTensor::constant(Tensor::from_1d(&[-1.5, 0., 2.]));
    let tape = GradientTape::new();
    tape.watch(&x);
    let value = loss.compute(&labels, &x)?;
    let dx = tape.gradient_one(&value, x.id())?.unwrap();
    let numeric = numerical_grad(x.tensor(), 1e-3, |t| {
        loss.compute(&labels, &t.clone().into())
            .unwrap()
            .into_tensor()
    });
    assert_close(&dx.to_vec()?, &numeric, 5e-3);
    let tail = loss.compute(&Tensor::scalar(1.), &Tensor::scalar(20.).into())?;
    assert_close(&[tail.to_scalar()?], &[(-20_f32).exp().ln_1p()], 1e-13);
    Ok(())
}

#[test]
fn target_vectors_align_with_single_output_batches() -> Result<()> {
    let labels = Tensor::from_1d(&[0., 1.]);
    let predictions = TrackedTensor::constant(Tensor::from_vec(vec![0.1, 0.9], [2, 1])?);
    let mse = MeanSquaredError.compute(&labels, &predictions)?;
    assert_close(&[mse.to_scalar()?], &[0.01], 1e-6);
    let bce = BinaryCrossentropy::new(false).compute(&labels, &predictions)?;
    assert_close(&[bce.to_scalar()?], &[-0.9_f32.ln()], 1e-6);
    let multi = TrackedTensor::constant(Tensor::ones([2, 2]));
    assert!(MeanSquaredError.compute(&labels, &multi).is_err());
    assert!(CategoricalCrossentropy::default()
        .compute(&labels, &multi)
        .is_err());
    Ok(())
}

#[test]
fn sparse_labels_must_be_valid_class_indices() -> Result<()> {
    let loss = SparseCategoricalCrossentropy::default();
    let x = TrackedTensor::constant(Tensor::zeros([2, 3]));
    for bad in [-1., 0.5, 3., f32::NAN, f32::INFINITY] {
        assert!(
            loss.compute(&Tensor::from_1d(&[0., bad]), &x).is_err(),
            "label {bad}"
        );
    }
    assert!(loss.compute(&Tensor::zeros([1, 2]), &x).is_err());
    assert!(loss
        .compute(&Tensor::from_vec_f64(vec![1.00000001, 0.], [2])?, &x)
        .is_err());
    loss.compute(&Tensor::from_vec_i64(vec![0, 2], [2, 1])?, &x)?;
    Ok(())
}

#[test]
fn accuracy_counts_binary_predictions_and_rejects_bad_shapes() -> Result<()> {
    let model = Sequential::new();
    let scores = Tensor::from_vec(vec![0.1, 0.5, 0.9], [3, 1])?;
    let labels = Tensor::from_1d(&[0., 0., 1.]);
    assert_eq!(model.evaluate_accuracy(&scores, &labels)?, 1.);
    assert!(model
        .evaluate_accuracy(&scores, &Tensor::zeros([1]))
        .is_err());
    assert!(model
        .evaluate_accuracy(&scores, &Tensor::ones([3, 2]))
        .is_err());
    let logits = Tensor::from_vec(vec![-3., -1., 4., 2.], [2, 2])?;
    assert_eq!(
        model.evaluate_accuracy(&logits, &Tensor::from_vec_i64(vec![1, 0], [2])?)?,
        1.
    );
    assert_eq!(
        model.evaluate_accuracy(&logits, &Tensor::from_vec(vec![0., 1., 1., 0.], [2, 2])?)?,
        1.
    );
    assert!(model
        .evaluate_accuracy(&logits, &Tensor::from_1d(&[-1., 0.]))
        .is_err());
    Ok(())
}

#[test]
fn reused_sequential_weights_receive_one_update() -> Result<()> {
    let dense = Dense::new(1, 1, Activation::Linear);
    dense.kernel.assign(Tensor::ones([1, 1]));
    let mut model = Sequential::new();
    model.add(dense.clone()).add(dense.clone());
    assert_eq!(model.count_params(), 2);
    model.train_step(
        &Tensor::ones([1, 1]),
        &Tensor::zeros([1, 1]),
        &MeanSquaredError,
        &mut SGD::new(0.1),
    )?;
    // y = w * (w * x + b) + b. At x=w=1, b=0 both derivatives of y² are 4.
    assert_close(&dense.kernel.value().to_vec()?, &[0.6], 1e-6);
    assert_close(&dense.bias.unwrap().value().to_vec()?, &[-0.4], 1e-6);
    Ok(())
}

#[test]
fn duplicate_normalized_axes_agree_in_forward_and_backward() -> Result<()> {
    let tape = GradientTape::new();
    let x = TrackedTensor::constant(Tensor::ones([2, 3]));
    tape.watch(&x);
    let sum = x.sum_axes(&[1, -1], false)?;
    let mean = x.mean_axes(&[-1, 1], true)?;
    let loss = sum.sum()?.add(&mean.sum()?)?;
    assert_eq!(loss.to_scalar()?, 8.);
    assert_close(
        &tape.gradient_one(&loss, x.id())?.unwrap().to_vec()?,
        &[4. / 3.; 6],
        1e-6,
    );
    Ok(())
}

#[test]
fn jacobian_respects_single_use_and_seed_shape() -> Result<()> {
    let tape = GradientTape::new();
    let x = TrackedTensor::constant(Tensor::ones([2]));
    tape.watch(&x);
    let y = x.square()?;
    tape.gradient_one(&y, x.id())?;
    assert!(tape.jacobian(&y, &x).is_err());
    let persistent = GradientTape::persistent();
    persistent.watch(&x);
    let y = x.square()?;
    assert!(persistent
        .gradients_tracked_with_seed(&y, &[x.id()], Tensor::scalar(1.).into())
        .is_err());
    for _ in 0..2 {
        assert_eq!(persistent.jacobian(&y, &x)?.to_vec()?, [2., 0., 0., 2.]);
    }
    Ok(())
}

#[test]
fn empty_batches_do_not_start_invalid_matmul_chunks() -> Result<()> {
    let rhs = Tensor::ones([3, 4]);
    for shape in [[0, 2, 3], [2, 0, 3]] {
        let out = Tensor::zeros(shape).matmul(&rhs)?;
        assert_eq!(out.dims(), &[shape[0], shape[1], 4]);
        assert!(out.to_vec()?.is_empty());
    }
    Ok(())
}

#[test]
fn invalid_spatial_parameters_return_errors() {
    let x = Tensor::ones([1, 4, 4, 1]);
    let k = Tensor::ones([2, 2, 1, 1]);
    for padding in [Padding::Same, Padding::Valid] {
        assert!(x.conv2d(&k, [0, 1], padding).is_err());
        assert!(x.max_pool2d([0, 1], [1, 1], padding).is_err());
        assert!(x.max_pool2d([1, 1], [0, 1], padding).is_err());
        assert!(x
            .conv2d(&Tensor::zeros([2, 2, 1, 0]), [1, 1], padding)
            .is_err());
    }
}

#[test]
fn failed_jacobian_restores_recording_and_single_use() -> Result<()> {
    let tape = GradientTape::new();
    let x = TrackedTensor::constant(Tensor::scalar(2.));
    tape.watch(&x);
    let bad = TrackedTensor::custom_gradient(
        &[&x],
        Tensor::scalar(1.),
        std::sync::Arc::new(|_| Err(tf_rs::TfError::AutogradError("test failure".into()))),
    );
    assert!(tape.jacobian(&bad, &x).is_err());
    let y = x.square()?;
    assert_eq!(tape.gradient_one(&y, x.id())?.unwrap().to_scalar()?, 4.);
    assert!(tape.gradient_one(&y, x.id()).is_err());
    Ok(())
}

#[test]
fn empty_reductions_and_broadcast_gradients() -> Result<()> {
    let input = Tensor::zeros([0, 3]);
    assert!(input.mean()?.to_scalar()?.is_nan());
    assert!(input
        .mean_axes(&[0], false)?
        .to_vec()?
        .iter()
        .all(|v| v.is_nan()));
    let tape = GradientTape::new();
    let x = TrackedTensor::constant(Tensor::ones([1, 3]));
    tape.watch(&x);
    let y = x.add(&input.into())?.sum()?;
    let dx = tape.gradient_one(&y, x.id())?.unwrap();
    assert_eq!(dx.dims(), [1, 3]);
    assert_eq!(dx.to_vec()?, [0.; 3]);
    Ok(())
}
