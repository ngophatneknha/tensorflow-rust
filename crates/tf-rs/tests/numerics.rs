//! Independent cross-checks for execution modes and optimizer state.
mod common;
use common::{assert_close, numerical_grad};
use std::collections::HashMap;
use tf_rs::graph::{Graph, NodeId};
use tf_rs::keras::{
    Activation, Adam, Dense, FitOptions, Initializer, MeanSquaredError, Model, Optimizer, RMSprop,
    Sequential, SummaryWriter, SGD,
};
use tf_rs::{
    constant, DType, Device, DualTensor, GradientTape, Result, SliceArg, Tensor, Variable,
};

#[test]
fn forward_derivatives_match_central_differences() -> Result<()> {
    let data = Tensor::from_1d(&[0.1, 0.4, 0.7]);
    let direction = Tensor::from_1d(&[-0.2, 0.5, 1.1]);
    let d = DualTensor::new(data.clone(), direction.clone())?;
    assert!(DualTensor::new(data.clone(), Tensor::ones([1])).is_err());
    macro_rules! check {
        ($op:ident) => {{
            let out = d.$op()?;
            let numeric = numerical_grad(&data, 1e-3, |x| x.$op().unwrap().sum().unwrap());
            let expected: Vec<_> = numeric
                .iter()
                .zip(direction.to_vec()?)
                .map(|(g, v)| g * v)
                .collect();
            assert_close(&out.jvp().to_vec()?, &expected, 5e-3);
            assert_close(&out.primal.to_vec()?, &data.$op()?.to_vec()?, 1e-6);
        }};
    }
    check!(square);
    check!(exp);
    check!(log);
    check!(sin);
    check!(cos);
    check!(tanh);
    check!(sigmoid);
    check!(relu);
    check!(sqrt);
    check!(neg);
    check!(softplus);
    let tape = GradientTape::new();
    let x = constant(data.clone());
    tape.watch(&x);
    let y = x.softplus()?.sum()?;
    let backwards = tape.gradient_one(&y, x.id())?.unwrap();
    let expected = numerical_grad(&data, 1e-3, |v| v.softplus().unwrap().sum().unwrap());
    assert_close(&backwards.to_vec()?, &expected, 5e-3);
    Ok(())
}

#[test]
fn forward_reverse_duality_for_matmul_and_softmax() -> Result<()> {
    let a = Tensor::from_vec(vec![0.5, -0.4, 0.3, 0.6], [2, 2])?;
    let b = Tensor::from_vec(vec![0.2, 1.0, 1.2, -0.7], [2, 2])?;
    let da = Tensor::eye(2);
    let db = Tensor::full([2, 2], 0.25);
    let seed = Tensor::from_vec(vec![1., 2., -1., 0.], [2, 2])?;
    let dual_a = DualTensor::new(a.clone(), da.clone())?;
    let dual_b = DualTensor::new(b.clone(), db.clone())?;
    let shifted = dual_a.matmul(&dual_b)?.add(&dual_a)?.sub(&dual_b)?;
    let weighted = shifted
        .div(&dual_b.square()?.add_scalar(1.)?)?
        .softmax(-1)?
        .mul(&DualTensor::constant(seed.clone()))?;
    let sensitivity = weighted.mean()?.mul_scalar(4.)?.tangent.to_scalar()?;
    assert_close(
        &[sensitivity],
        &[weighted.sum()?.tangent.to_scalar()?],
        1e-6,
    );
    let tape = GradientTape::new();
    let (x, w) = (constant(a), constant(b));
    tape.watch(&x);
    tape.watch(&w);
    let scores = x
        .matmul(&w)?
        .add(&x)?
        .sub(&w)?
        .div(&w.square()?.add_scalar(1.)?)?;
    let loss = scores.softmax(-1)?.mul(&constant(seed))?.sum()?;
    let g = tape.gradients(&loss, &[x.id(), w.id()])?;
    let expected = g[0]
        .as_ref()
        .unwrap()
        .mul(&da)?
        .add(&g[1].as_ref().unwrap().mul(&db)?)?
        .sum()?;
    assert_close(&[sensitivity], &[expected.to_scalar()?], 1e-5);
    Ok(())
}

#[test]
fn optimizers_follow_scalar_recurrences_and_skip_disconnected_variables() -> Result<()> {
    let a = Variable::new(Tensor::scalar(1.));
    let b = Variable::new(Tensor::scalar(5.));
    let grads = |v| [(Some(Tensor::scalar(v)), a.clone()), (None, b.clone())];
    let mut sgd = SGD::new(0.1).with_momentum(0.5).with_weight_decay(0.2);
    sgd.apply_gradients(&grads(1.))?;
    sgd.apply_gradients(&grads(-0.5))?;
    assert_close(
        &[a.value().to_scalar()?],
        &[0.88 - 0.1 * (0.6 - 0.5 + 0.176)],
        1e-6,
    );
    a.assign(Tensor::scalar(1.));
    let mut adam = Adam::new(0.1)
        .with_betas(0., 0.)
        .with_epsilon(1e-6)
        .with_weight_decay(0.2);
    adam.apply_gradients(&grads(2.))?;
    assert_close(&[a.value().to_scalar()?], &[0.88], 1e-6);
    a.assign(Tensor::scalar(1.));
    let mut rms = RMSprop::new(0.1).with_rho(0.5);
    rms.apply_gradients(&grads(2.))?;
    rms.apply_gradients(&grads(-1.))?;
    assert_close(
        &[a.value().to_scalar()?],
        &[1. - 0.2 / 2_f32.sqrt() + 0.1 / 1.5_f32.sqrt()],
        1e-6,
    );
    for opt in [&mut sgd as &mut dyn Optimizer, &mut adam, &mut rms] {
        assert!(!opt.name().is_empty());
        opt.set_learning_rate(0.01);
        assert_eq!(opt.learning_rate(), 0.01);
    }
    assert_eq!(b.value().to_scalar()?, 5.);
    Ok(())
}

#[test]
fn graph_matches_eager_and_detects_missing_feeds() -> Result<()> {
    let mut g = Graph::new();
    assert!(g.is_empty());
    let input = g.placeholder("x");
    let w = g.constant("identity", Tensor::eye(2));
    let c = g.constant("c", Tensor::scalar(2.));
    let y = g.matmul(input, w);
    let y = g.sub(y, c);
    let y = g.div(y, c);
    let y = g.sigmoid(y);
    let y = g.tanh(y);
    let y = g.softmax(y, -1);
    let sum = g.sum(y);
    let mean = g.mean(y);
    assert_eq!(g.nodes().len(), g.len());
    assert!(g.run(&[sum], &HashMap::new()).is_err());
    let x = Tensor::from_vec(vec![-1., 1., 2., 3.], [2, 2])?;
    let expected = x
        .sub_scalar(2.)?
        .div_scalar(2.)?
        .sigmoid()?
        .tanh()?
        .softmax(-1)?;
    let result = g.run(&[sum, mean, y], &HashMap::from([("x", x)]))?;
    assert_close(
        &[result[0].to_scalar()?, result[1].to_scalar()?],
        &[2., 0.5],
        1e-6,
    );
    assert_close(&result[2].to_vec()?, &expected.to_vec()?, 1e-6);
    Ok(())
}

#[test]
fn invalid_graph_references_report_errors_without_panicking() {
    let mut g = Graph::new();
    let invalid = NodeId(usize::MAX);
    assert!(g.run(&[invalid], &HashMap::new()).is_err());
    let y = g.relu(invalid);
    assert!(g.run(&[y], &HashMap::new()).is_err());
    assert!(g.fold_constants().is_err());
}

#[test]
fn dtypes_survive_construction_views_and_like_operations() -> Result<()> {
    for (dt, bytes) in [
        (DType::Bool, 1),
        (DType::U8, 1),
        (DType::F16, 2),
        (DType::BF16, 2),
        (DType::I32, 4),
        (DType::F32, 4),
        (DType::I64, 8),
        (DType::F64, 8),
    ] {
        assert_eq!(DType::from_name(&dt.to_string()), Some(dt));
        assert_eq!(dt.size_bytes(), bytes);
        assert_eq!(dt.is_integer() || dt.is_floating(), dt != DType::Bool);
        let value = Tensor::eye(3).cast(dt).transpose()?;
        assert_eq!(value.zeros_like().dtype(), dt);
        assert_eq!(value.ones_like().dtype(), dt);
        assert_eq!(value.slice_rows(1, 3)?.to_vec()?, [0., 1., 0., 0., 0., 1.]);
        assert_eq!(
            value
                .boolean_mask(&Tensor::from_vec_bool(vec![false, true, false], [3])?)?
                .to_vec()?,
            [0., 1., 0.]
        );
        assert_eq!(value.slice(&[SliceArg::Index(-1)])?.to_vec()?, [0., 0., 1.]);
        assert_eq!(value.device().to_string(), "/CPU:0");
        assert!(value.device().is_cpu());
    }
    assert!(Device::Gpu(0).is_gpu());
    assert_eq!(Device::Gpu(3).to_string(), "/GPU:3");
    assert!(DType::from_name("float17").is_none());
    Ok(())
}

#[test]
fn half_precision_rounds_ties_to_even_and_round_trips() {
    use tf_core::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
    for bits in 0..=u16::MAX {
        let val = f16_to_f32(bits);
        if !val.is_nan() {
            assert_eq!(f32_to_f16(val), bits);
        }
        let val = bf16_to_f32(bits);
        if !val.is_nan() {
            assert_eq!(f32_to_bf16(val), bits);
        }
    }
    assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    assert_eq!(f32_to_f16(1. + 2_f32.powi(-11)), 0x3c00);
    assert_eq!(f32_to_f16(1. + 3. * 2_f32.powi(-11)), 0x3c02);
    assert_eq!(f32_to_f16(2_f32.powi(-25)), 0);
    assert_eq!(f32_to_f16(-2_f32.powi(-25)), 0x8000);
    assert_eq!(f32_to_f16(65520.), 0x7c00);
}

#[test]
fn fit_logging_and_checkpoints_work_together() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("tf-rs-events-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let writer = SummaryWriter::new(&dir)?;
    let first = writer.path().to_owned();
    drop(writer);
    let mut writer = SummaryWriter::new(&dir)?;
    assert_ne!(writer.path(), first);
    assert!(writer.scalar("", 1., 0).is_err());
    writer.scalar("validation/loss", 1.25, 300)?;
    writer.flush()?;
    let bytes = std::fs::read(writer.path()).unwrap();
    assert!(bytes.windows(15).any(|val| val == b"validation/loss"));
    drop(writer);
    let mut model = Sequential::new();
    model.add(Dense::with_options(
        1,
        1,
        Activation::Linear,
        false,
        Initializer::Ones,
        "scale",
    ));
    let x = Tensor::from_vec(vec![1., 2., 3.], [3, 1])?;
    let y = x.mul_scalar(2.)?;
    let before = model.evaluate_loss(&x, &y, &MeanSquaredError)?;
    let hist = Model::fit(
        &model,
        std::slice::from_ref(&x),
        std::slice::from_ref(&y),
        &MeanSquaredError,
        &mut SGD::new(0.02),
        FitOptions {
            epochs: 3,
            batch_size: 2,
            prefetch: 1,
            log_dir: Some(&dir),
            shuffle: false,
            verbose: true,
        },
    )?;
    assert!(hist.losses[2] < before);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 3);
    assert!(model.summary().contains("scale"));
    let path = dir.join("weights.json");
    model.save_weights(&path)?;
    model.load_weights(&path)?;
    assert!(SummaryWriter::new(&path).is_err());
    for entry in std::fs::read_dir(&dir).unwrap() {
        std::fs::remove_file(entry.unwrap().path()).unwrap();
    }
    std::fs::remove_dir(dir).unwrap();
    Ok(())
}

#[test]
fn integer_binary_ops_preserve_precision_and_report_overflow() -> Result<()> {
    let n = (1i64 << 53) + 1;
    let x = Tensor::from_vec_i64(vec![n, -n], [2, 1])?;
    let y = Tensor::from_vec_i64(vec![1, 2], [2])?;
    assert_eq!(x.add(&y)?.to_vec_i64()?, [n + 1, n + 2, -n + 1, -n + 2]);
    assert_eq!(x.sub(&y)?.to_vec_i64()?, [n - 1, n - 2, -n - 1, -n - 2]);
    assert_eq!(x.mul(&y)?.to_vec_i64()?, [n, 2 * n, -n, -2 * n]);
    assert_eq!(x.div(&y)?.to_vec_i64()?, [n, n / 2, -n, -n / 2]);
    let lower = Tensor::from_vec_i64(vec![n - 1], [])?;
    assert_eq!(x.gt(&lower)?.to_vec_bool()?, [true, false]);
    assert_eq!(x.eq_tensor(&lower)?.to_vec_bool()?, [false, false]);
    assert!(x.div(&Tensor::from_vec_i64(vec![0], [])?).is_err());
    assert!(x.mul(&x).is_err());
    let v = Tensor::from_vec_i32(vec![i32::MAX], [])?;
    assert!(v.add(&v).is_err());
    let byte = Tensor::from_vec_u8(vec![2], [])?;
    assert!(byte.sub(&Tensor::from_vec_u8(vec![3], [])?).is_err());
    assert_eq!(byte.pow(&byte)?.to_vec_i64()?, [4]);
    Ok(())
}

#[test]
fn equality_is_exact_including_infinities() -> Result<()> {
    let x = Tensor::from_1d(&[0., f32::INFINITY, f32::NAN]);
    let y = Tensor::from_1d(&[f32::EPSILON, f32::INFINITY, f32::NAN]);
    assert_eq!(x.eq_tensor(&y)?.to_vec_bool()?, [false, true, false]);
    let x = Tensor::from_vec_f64(vec![0., f64::INFINITY], [2])?;
    let y = Tensor::from_vec_f64(vec![f64::EPSILON, f64::INFINITY], [2])?;
    assert_eq!(x.eq_tensor(&y)?.to_vec_bool()?, [false, true]);
    Ok(())
}
