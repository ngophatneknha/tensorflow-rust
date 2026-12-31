use tf_autograd::{GradientTape, TrackedTensor as T, Variable};
use tf_core::{Result, Tensor};
use tf_nn::*;

#[test]
fn batch_norm_running_statistics_and_checkpoint() -> Result<()> {
    let bn = BatchNorm::new(2, 0.5, 1e-5)?;
    let data = Tensor::from_vec(vec![1., 2., 3., 6.], [1, 1, 2, 2])?;
    let x = Variable::new(data.clone());
    let tape = GradientTape::new();
    let y = bn.call(&x.read(), true)?;
    let values = y.to_vec()?;
    assert!((values[0] + 1.).abs() < 1e-5 && (values[3] - 1.).abs() < 1e-5);
    let grad = tape.gradient_one(&y.sum()?, x.id())?.unwrap();
    assert!(grad.to_vec()?.iter().all(|v| v.abs() < 1e-6));
    let mut seq = Sequential::new();
    seq.add(bn).add(GlobalAveragePool2D);
    assert_eq!(seq.trainable_variables().len(), 2);
    assert_eq!(seq.checkpoint_variables().len(), 4);
    let pred = seq.predict(&data)?;
    assert_eq!(pred.dims(), [1, 2]);
    assert!((pred.to_vec()?[0] - 1. / 1.00001_f32.sqrt()).abs() < 1e-5);
    assert!((pred.to_vec()?[1] - 2. / 2.50001_f32.sqrt()).abs() < 1e-5);
    let file = std::env::temp_dir().join(format!("tf-bn-{}.json", std::process::id()));
    seq.save_weights(&file)?;
    let mut restored = Sequential::new();
    restored
        .add(BatchNorm::new(2, 0.5, 1e-5)?)
        .add(GlobalAveragePool2D);
    restored.load_weights(&file)?;
    std::fs::remove_file(file).unwrap();
    assert_eq!(pred.to_vec()?, restored.predict(&data)?.to_vec()?);
    assert!(BatchNorm::new(0, 0.9, 1e-5).is_err());
    assert!(GlobalAveragePool2D
        .call(&Tensor::ones([2, 2]).into(), false)
        .is_err());
    Ok(())
}

#[test]
fn decoupled_decay_and_warmup_cosine_schedule_match_closed_forms() -> Result<()> {
    let v = Variable::new(Tensor::scalar(2.));
    let mut adam = AdamW::new(0.1, 0.2)?;
    adam.apply_gradients(&[(Some(Tensor::scalar(1.)), v.clone())])?;
    assert!((v.value().to_scalar()? - 1.86).abs() < 2e-6);
    let w = Variable::new(Tensor::scalar(1.));
    let mut opt = Scheduled::cosine(SGD::new(0.1), 2, 5, 0.02)?;
    for want in [0.05, 0.1, 0.1, 0.06, 0.02, 0.02] {
        opt.apply_gradients(&[(Some(Tensor::scalar(1.)), w.clone())])?;
        assert!((opt.learning_rate() - want).abs() < 1e-6);
    }
    assert!((w.value().to_scalar()? - 0.65).abs() < 1e-6);
    assert!(AdamW::new(f32::NAN, 0.1).is_err());
    assert!(Scheduled::cosine(SGD::new(0.1), 2, 2, 0.).is_err());
    Ok(())
}

#[test]
fn validation_early_stopping_restores_the_best_epoch() -> Result<()> {
    let layer = Dense::new(1, 1, Activation::Linear);
    layer.kernel.assign(Tensor::zeros([1, 1]));
    let mut model = Sequential::new();
    model.add(layer);
    let inputs = [Tensor::ones([1, 1])];
    let targets = [Tensor::ones([1, 1])];
    let validation = [Tensor::zeros([1, 1])];
    let history = EarlyStopping {
        patience: 2,
        min_delta: 0.,
    }
    .fit(
        &model,
        (&inputs, &targets),
        (&inputs, &validation),
        &MeanSquaredError,
        &mut SGD::new(0.1),
        FitOptions {
            epochs: 10,
            ..Default::default()
        },
    )?;
    assert_eq!(history.best_epoch, 1);
    assert_eq!(history.validation.len(), 3);
    let pred = model.predict(&inputs[0])?.to_vec()?[0];
    assert!((pred - 0.4).abs() < 1e-6);
    Ok(())
}

#[test]
fn residual_cnn_preserves_dimensions_and_connects_every_weight() -> Result<()> {
    let block = ResidualConv2D::new(2)?;
    let tape = GradientTape::new();
    let x = T::constant(Tensor::from_vec(
        (0..36).map(|v| v as f32 / 36.).collect(),
        [2, 3, 3, 2],
    )?);
    let y = block.call(&x, true)?;
    assert_eq!(x.dims(), y.dims());
    let grads = tape.gradients_for_vars(&y.square()?.mean()?, &block.trainable_variables())?;
    for g in grads {
        assert!(g.unwrap().to_vec()?.iter().all(|v| v.is_finite()));
    }
    let node = SymbolicNode::input([3, 3, 2]);
    let out = node.apply(block);
    let model = FunctionalModel::new(&[node], &[out])?;
    assert_eq!(
        model.checkpoint_variables().len(),
        model.trainable_variables().len() + 4
    );
    Ok(())
}

#[test]
fn input_checks_and_failed_validation_do_not_mutate_parameters() -> Result<()> {
    let mut model = Sequential::new();
    model.add(Dense::new(1, 1, Activation::Linear));
    let before = model.trainable_variables()[0].value().to_vec()?;
    let train = [Tensor::ones([2, 1])];
    let wrong = [Tensor::zeros([2, 2])];
    let stop = EarlyStopping {
        patience: 2,
        min_delta: 0.,
    };
    let mut opt = AdamW::new(0.02, 0.001)?;
    assert!(stop
        .fit(
            &model,
            (&train, &train),
            (&train, &wrong),
            &MeanSquaredError,
            &mut opt,
            Default::default()
        )
        .is_err());
    assert_eq!(before, model.trainable_variables()[0].value().to_vec()?);
    assert!(BatchNorm::new(1, 1., 1e-5).is_err());
    assert!(BatchNorm::new(1, 0.5, 1e-5)?
        .call(&Tensor::ones([2, 2]).into(), true)
        .is_err());
    assert!(ResidualConv2D::new(3)?
        .call(&Tensor::ones([2, 1, 2, 1]).into(), false)
        .is_err());
    assert!(AdamW::new(0.01, -1.).is_err());
    Ok(())
}
