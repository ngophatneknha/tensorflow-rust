use std::collections::HashMap;
use tf_rs::graph::Graph;
use tf_rs::keras::{
    Activation, Adam, Conv2D, Dense, Dropout, Flatten, LayerNorm, MaxPool2D, MeanSquaredError,
    Optimizer, Sequential, SparseCategoricalCrossentropy, SGD,
};
use tf_rs::{set_global_seed, GradientTape, Padding, Tensor, TrackedTensor, Variable};

// Layer initialization and dropout consume the process-wide generator.
// Serialize only the cases that construct random layers.
static LAYER_RNG: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn normal(rng: &mut tf_core::Rng, dims: [usize; 4], std: f32) -> Tensor {
    let data = (0..dims.iter().product::<usize>())
        .map(|_| rng.normal(0., std))
        .collect();
    Tensor::from_vec(data, dims).unwrap()
}

mod common;
use common::{assert_close, numerical_grad};

#[test]
fn test_tensor_broadcast_and_views() {
    let a = Tensor::from_2d(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]).unwrap();
    let b = Tensor::from_1d(&[10.0, 20.0, 30.0]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.dims(), &[2, 3]);
    assert_close(
        &c.to_vec().unwrap(),
        &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0],
        1e-6,
    );

    let at = a.transpose().unwrap();
    assert_eq!(at.dims(), &[3, 2]);
    assert!(!at.is_contiguous());
    assert_close(&at.to_vec().unwrap(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0], 1e-6);

    let r = a.reshape(&[3, -1]).unwrap();
    assert_eq!(r.dims(), &[3, 2]);
    assert_close(&r.to_vec().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 1e-6);

    let stacked = Tensor::stack(&[&b, &b], 0).unwrap();
    assert_eq!(stacked.dims(), &[2, 3]);
}

#[test]
fn test_matmul_2d_and_batched() {
    let a = Tensor::from_2d(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]).unwrap();
    let b = Tensor::from_2d(&[&[7.0, 8.0], &[9.0, 10.0], &[11.0, 12.0]]).unwrap();
    let c = a.matmul(&b).unwrap();
    assert_eq!(c.dims(), &[2, 2]);
    assert_close(&c.to_vec().unwrap(), &[58.0, 64.0, 139.0, 154.0], 1e-5);

    // Batched [2, 2, 3] @ [1, 3, 2] -> [2, 2, 2]
    let a_batched = Tensor::stack(&[&a, &a.mul_scalar(2.0).unwrap()], 0).unwrap();
    let b_batched = b.expand_dims(0).unwrap();
    let c_batched = a_batched.matmul(&b_batched).unwrap();
    assert_eq!(c_batched.dims(), &[2, 2, 2]);
    assert_close(
        &c_batched.to_vec().unwrap(),
        &[58.0, 64.0, 139.0, 154.0, 116.0, 128.0, 278.0, 308.0],
        1e-4,
    );
}

#[test]
fn test_gradient_tape_basic_and_persistent() {
    let x = Variable::new(Tensor::scalar(3.0));
    let tape = GradientTape::persistent();
    let xv = x.read();
    let y = xv
        .square()
        .unwrap()
        .add(&xv.mul_scalar(2.0).unwrap())
        .unwrap(); // x^2 + 2x -> 2x+2 = 8
    let z = xv.pow_scalar(3.0).unwrap(); // x^3 -> 3x^2 = 27

    let dy_dx = tape
        .gradient_one(&y, x.id())
        .unwrap()
        .unwrap()
        .to_scalar()
        .unwrap();
    let dz_dx = tape
        .gradient_one(&z, x.id())
        .unwrap()
        .unwrap()
        .to_scalar()
        .unwrap();
    assert_close(&[dy_dx, dz_dx], &[8.0, 27.0], 1e-4);
}

#[test]
fn test_gradient_check_activations_and_matmul_broadcast() {
    let x_raw = Tensor::from_2d(&[&[0.5, -0.3, 1.2], &[-0.8, 0.4, 0.9]]).unwrap();
    let w_raw = Tensor::from_2d(&[&[0.2, -0.4], &[0.7, 0.1], &[-0.5, 0.6]]).unwrap();
    let b_raw = Tensor::from_1d(&[0.1, -0.2]);

    let x_var = Variable::new(x_raw.clone());
    let w_var = Variable::new(w_raw.clone());
    let b_var = Variable::new(b_raw.clone());

    let tape = GradientTape::new();
    let h = x_var
        .read()
        .matmul(&w_var.read())
        .unwrap()
        .add(&b_var.read())
        .unwrap();
    let out = h
        .gelu()
        .unwrap()
        .softmax(-1)
        .unwrap()
        .mul(&h.tanh().unwrap())
        .unwrap()
        .sum()
        .unwrap();
    let grads = tape
        .gradients_for_vars(&out, &[x_var, w_var, b_var])
        .unwrap();

    let eval = |x: &Tensor, w: &Tensor, b: &Tensor| {
        let h = x.matmul(w).unwrap().add(b).unwrap();
        h.gelu()
            .unwrap()
            .softmax(-1)
            .unwrap()
            .mul(&h.tanh().unwrap())
            .unwrap()
            .sum()
            .unwrap()
    };

    let num_dx = numerical_grad(&x_raw, 1e-3, |x| eval(x, &w_raw, &b_raw));
    let num_dw = numerical_grad(&w_raw, 1e-3, |w| eval(&x_raw, w, &b_raw));
    let num_db = numerical_grad(&b_raw, 1e-3, |b| eval(&x_raw, &w_raw, b));

    assert_close(&grads[0].as_ref().unwrap().to_vec().unwrap(), &num_dx, 2e-3);
    assert_close(&grads[1].as_ref().unwrap().to_vec().unwrap(), &num_dw, 2e-3);
    assert_close(&grads[2].as_ref().unwrap().to_vec().unwrap(), &num_db, 2e-3);
}

#[test]
fn test_gradient_check_conv2d_and_maxpool2d() {
    let mut rng = tf_core::Rng::from_seed(7);
    let x_raw = normal(&mut rng, [2, 5, 5, 2], 1.0);
    let k_raw = normal(&mut rng, [3, 3, 2, 3], 0.5);

    let x_var = Variable::new(x_raw.clone());
    let k_var = Variable::new(k_raw.clone());

    let tape = GradientTape::new();
    let y = x_var
        .read()
        .conv2d(&k_var.read(), [1, 1], Padding::Same)
        .unwrap()
        .max_pool2d([2, 2], [2, 2], Padding::Valid)
        .unwrap()
        .square()
        .unwrap()
        .mean()
        .unwrap();
    let grads = tape.gradients_for_vars(&y, &[x_var, k_var]).unwrap();

    let eval = |x: &Tensor, k: &Tensor| {
        let c = x.conv2d(k, [1, 1], Padding::Same).unwrap();
        let (p, _) = c.max_pool2d([2, 2], [2, 2], Padding::Valid).unwrap();
        p.square().unwrap().mean().unwrap()
    };

    let num_dx = numerical_grad(&x_raw, 1e-3, |x| eval(x, &k_raw));
    let num_dk = numerical_grad(&k_raw, 1e-3, |k| eval(&x_raw, k));

    assert_close(&grads[0].as_ref().unwrap().to_vec().unwrap(), &num_dx, 5e-3);
    assert_close(&grads[1].as_ref().unwrap().to_vec().unwrap(), &num_dk, 5e-3);
}

#[test]
fn test_train_xor_and_checkpoint_roundtrip() {
    let _guard = LAYER_RNG.lock().unwrap();
    set_global_seed(42);
    let x = Tensor::from_2d(&[&[0.0, 0.0], &[0.0, 1.0], &[1.0, 0.0], &[1.0, 1.0]]).unwrap();
    let y = Tensor::from_2d(&[&[0.0], &[1.0], &[1.0], &[0.0]]).unwrap();

    let mut model = Sequential::new();
    model
        .add(Dense::new(2, 8, Activation::Tanh))
        .add(Dense::new(8, 1, Activation::Sigmoid));

    let mut opt = Adam::new(0.05);
    let history = model
        .fit(&x, &y, &MeanSquaredError, &mut opt, 400, 4, false, false)
        .unwrap();

    let final_loss = *history.losses.last().unwrap();
    assert!(final_loss < 0.02, "XOR did not converge: loss={final_loss}");

    let preds = model.predict(&x).unwrap().to_vec().unwrap();
    assert!(preds[0] < 0.2 && preds[1] > 0.8 && preds[2] > 0.8 && preds[3] < 0.2);

    // Checkpoint round-trip
    let ckpt_path =
        std::env::temp_dir().join(format!("tf_rs_test_xor_ckpt_{}.json", std::process::id()));
    model.save_weights(&ckpt_path).unwrap();

    let mut model2 = Sequential::new();
    model2
        .add(Dense::new(2, 8, Activation::Tanh))
        .add(Dense::new(8, 1, Activation::Sigmoid));
    model2.load_weights(&ckpt_path).unwrap();
    let _ = std::fs::remove_file(&ckpt_path);

    let preds2 = model2.predict(&x).unwrap().to_vec().unwrap();
    assert_close(&preds, &preds2, 1e-6);
}

#[test]
fn test_cnn_layernorm_dropout_training_step() {
    let _guard = LAYER_RNG.lock().unwrap();
    set_global_seed(99);
    let mut cnn = Sequential::new();
    cnn.add(Conv2D::new(
        1,
        4,
        [3, 3],
        [1, 1],
        Padding::Same,
        Activation::Relu,
    ))
    .add(MaxPool2D::new([2, 2], [2, 2], Padding::Valid))
    .add(Flatten::new())
    .add(LayerNorm::new(4 * 4 * 4, 1e-5))
    .add(Dropout::new(0.1))
    .add(Dense::new(4 * 4 * 4, 3, Activation::Linear));

    let x = Tensor::rand_normal([4, 8, 8, 1], 0.0, 1.0);
    let y = Tensor::from_1d(&[0.0, 1.0, 2.0, 1.0]);
    let mut opt = SGD::new(0.05).with_momentum(0.9);
    let loss_fn = SparseCategoricalCrossentropy::new(true);

    let l0 = cnn.train_step(&x, &y, &loss_fn, &mut opt).unwrap();
    let mut l_last = l0;
    for _ in 0..20 {
        l_last = cnn.train_step(&x, &y, &loss_fn, &mut opt).unwrap();
    }
    assert!(
        l_last < l0,
        "CNN loss should decrease: l0={l0}, l_last={l_last}"
    );
}

#[test]
fn test_static_graph_constant_folding_and_dce() {
    let mut g = Graph::new();
    let x = g.placeholder("x");
    let c1 = g.constant("c1", Tensor::from_1d(&[2.0, 3.0]));
    let c2 = g.constant("c2", Tensor::from_1d(&[4.0, 5.0]));
    let c_prod = g.mul(c1, c2); // [8, 15] — foldable!
    let _dead = g.add(c1, c2); // Dead node — skipped by DCE!
    let y = g.add(x, c_prod);
    let out = g.relu(y);

    let folded = g.fold_constants().unwrap();
    assert_eq!(folded, 2); // c_prod and _dead both folded

    let live = g.reachable_from(&[out]);
    assert!(!live.contains(&_dead));

    let mut feeds = HashMap::new();
    feeds.insert("x", Tensor::from_1d(&[-10.0, 5.0]));
    let res = g.run(&[out], &feeds).unwrap();
    // [-10 + 8, 5 + 15] = [-2, 20] -> relu -> [0, 20]
    assert_close(&res[0].to_vec().unwrap(), &[0.0, 20.0], 1e-6);
}

#[test]
fn test_custom_tape_linear_regression() {
    let x = TrackedTensor::constant(Tensor::from_1d(&[1.0, 2.0, 3.0, 4.0]));
    let y = TrackedTensor::constant(Tensor::from_1d(&[3.0, 5.0, 7.0, 9.0])); // 2x + 1
    let w = Variable::new(Tensor::scalar(0.0));
    let b = Variable::new(Tensor::scalar(0.0));
    let mut opt = SGD::new(0.05);

    for _ in 0..300 {
        let tape = GradientTape::new();
        let pred = x.mul(&w.read()).unwrap().add(&b.read()).unwrap();
        let loss = pred.sub(&y).unwrap().square().unwrap().mean().unwrap();
        let grads = tape
            .gradients_for_vars(&loss, &[w.clone(), b.clone()])
            .unwrap();
        opt.apply_gradients(&[(grads[0].clone(), w.clone()), (grads[1].clone(), b.clone())])
            .unwrap();
    }
    assert_close(
        &[
            w.value().to_scalar().unwrap(),
            b.value().to_scalar().unwrap(),
        ],
        &[2.0, 1.0],
        1e-2,
    );
}

// ============================================================
// Milestone 2 Tests
// ============================================================

#[test]
fn test_bfc_allocator_and_cow_inplace() {
    use tf_rs::BFCAllocator;

    // Repeated medium allocations should hit the BFCAllocator free bin pool
    let before = BFCAllocator::global().stats();
    for _ in 0..10 {
        let t = Tensor::zeros([32, 32]); // 1024 f32 -> 4 KB bin
        assert_eq!(t.numel(), 1024);
    }
    let after = BFCAllocator::global().stats();
    assert!(
        after.pool_hits > before.pool_hits,
        "Expected BFCAllocator pool hits to increase: before={before:?}, after={after:?}"
    );

    // Copy-on-Write: uniquely owned tensor mutates in place without cloning
    let mut a = Tensor::from_1d(&[-2.0, 3.0, -1.0, 5.0]);
    assert_eq!(a.ref_count(), 1);
    a.relu_inplace().unwrap();
    assert_close(&a.to_vec().unwrap(), &[0.0, 3.0, 0.0, 5.0], 1e-6);

    // Shared tensor (ref_count == 2) triggers COW clone, leaving original untouched
    let original = Tensor::from_1d(&[1.0, 2.0, 3.0]);
    let mut shared = original.clone();
    assert_eq!(original.ref_count(), 2);
    shared.mul_scalar_inplace(10.0).unwrap();
    assert_close(&original.to_vec().unwrap(), &[1.0, 2.0, 3.0], 1e-6);
    assert_close(&shared.to_vec().unwrap(), &[10.0, 20.0, 30.0], 1e-6);
    assert_eq!(original.ref_count(), 1);
    assert_eq!(shared.ref_count(), 1);
}

#[test]
fn test_multi_dtype_precision_and_casting() {
    use tf_rs::DType;

    // Native 64-bit precision test (1e15 + 1.0 - 1e15 == 1.0, impossible in f32!)
    let big = Tensor::from_vec_f64(vec![1e15], [1]).unwrap();
    let one = Tensor::from_vec_f64(vec![1.0], [1]).unwrap();
    let diff = big.add(&one).unwrap().sub(&big).unwrap();
    assert_eq!(diff.dtype(), DType::F64);
    assert!((diff.to_scalar_f64().unwrap() - 1.0).abs() < 1e-9);

    // f16 & bf16 round-trip casting
    let src = Tensor::from_1d(&[0.0, 1.5, -3.25, 42.0]);
    let as_f16 = src.cast(DType::F16);
    assert_eq!(as_f16.dtype(), DType::F16);
    assert_close(
        &as_f16.cast(DType::F32).to_vec().unwrap(),
        &[0.0, 1.5, -3.25, 42.0],
        1e-2,
    );

    let as_bf16 = src.cast(DType::BF16);
    assert_eq!(as_bf16.dtype(), DType::BF16);
    assert_close(
        &as_bf16.cast(DType::F32).to_vec().unwrap(),
        &[0.0, 1.5, -3.25, 42.0],
        0.5,
    );

    // i64 & bool
    let ints = Tensor::from_vec_i64(vec![10, 20, 30], [3]).unwrap();
    assert_eq!(ints.dtype(), DType::I64);
    assert_eq!(ints.to_vec_i64().unwrap(), vec![10, 20, 30]);

    let mask = Tensor::from_vec_bool(vec![true, false, true], [3]).unwrap();
    assert_eq!(mask.dtype(), DType::Bool);
    assert_eq!(mask.to_vec_bool().unwrap(), vec![true, false, true]);
}

#[test]
fn test_fancy_slicing_and_boolean_mask() {
    use tf_rs::SliceArg;

    // 3x4 matrix: [[0,1,2,3], [4,5,6,7], [8,9,10,11]]
    let data: Vec<f32> = (0..12).map(|x| x as f32).collect();
    let t = Tensor::from_vec(data, [3, 4]).unwrap();

    // t[1:3, ::-2, None] -> rows 1..3, cols [3, 1], newaxis -> shape [2, 2, 1]
    let sliced = t
        .slice(&[
            SliceArg::range(Some(1), Some(3), 1),
            SliceArg::range(None, None, -2),
            SliceArg::NewAxis,
        ])
        .unwrap();
    assert_eq!(sliced.dims(), &[2, 2, 1]);
    assert_close(&sliced.to_vec().unwrap(), &[7.0, 5.0, 11.0, 9.0], 1e-6);

    // Ellipsis + negative index: t[..., -1] -> [3, 7, 11]
    let last_col = t.slice(&[SliceArg::Ellipsis, SliceArg::Index(-1)]).unwrap();
    assert_eq!(last_col.dims(), &[3]);
    assert_close(&last_col.to_vec().unwrap(), &[3.0, 7.0, 11.0], 1e-6);

    // Boolean masking
    let mask = Tensor::from_vec_bool(vec![true, false, true], [3]).unwrap();
    let selected = t.boolean_mask(&mask).unwrap();
    assert_eq!(selected.dims(), &[2, 4]);
    assert_close(
        &selected.to_vec().unwrap(),
        &[0.0, 1.0, 2.0, 3.0, 8.0, 9.0, 10.0, 11.0],
        1e-6,
    );
}

#[test]
fn test_einsum_and_differentiable_einsum() {
    let mut rng = tf_core::Rng::from_seed(321);
    // 1. Attention score contraction: bhqd,bhkd->bhqk
    let q_raw = normal(&mut rng, [2, 2, 3, 4], 1.0);
    let k_raw = normal(&mut rng, [2, 2, 5, 4], 1.0);
    let scores = Tensor::einsum("bhqd,bhkd->bhqk", &[&q_raw, &k_raw]).unwrap();
    let expected = q_raw
        .matmul(&k_raw.transpose_axes(-2, -1).unwrap())
        .unwrap();
    assert_eq!(scores.dims(), &[2, 2, 3, 5]);
    assert_close(&scores.to_vec().unwrap(), &expected.to_vec().unwrap(), 1e-4);

    // 2. Trace: ii->
    let m = Tensor::from_2d(&[&[1.0, 2.0], &[3.0, 4.0]]).unwrap();
    let tr = Tensor::einsum("ii->", &[&m]).unwrap();
    assert_close(&[tr.to_scalar().unwrap()], &[5.0], 1e-6);

    // 3. Differentiable einsum verified with finite differences
    let q_var = Variable::new(q_raw.clone());
    let k_var = Variable::new(k_raw.clone());
    let tape = GradientTape::new();
    let y = TrackedTensor::einsum("bhqd,bhkd->bhqk", &[&q_var.read(), &k_var.read()])
        .unwrap()
        .square()
        .unwrap()
        .mean()
        .unwrap();
    let grads = tape.gradients_for_vars(&y, &[q_var, k_var]).unwrap();

    let num_dq = numerical_grad(&q_raw, 1e-3, |q| {
        Tensor::einsum("bhqd,bhkd->bhqk", &[q, &k_raw])
            .unwrap()
            .square()
            .unwrap()
            .mean()
            .unwrap()
    });
    let num_dk = numerical_grad(&k_raw, 1e-3, |k| {
        Tensor::einsum("bhqd,bhkd->bhqk", &[&q_raw, k])
            .unwrap()
            .square()
            .unwrap()
            .mean()
            .unwrap()
    });
    assert_close(&grads[0].as_ref().unwrap().to_vec().unwrap(), &num_dq, 5e-3);
    assert_close(&grads[1].as_ref().unwrap().to_vec().unwrap(), &num_dk, 5e-3);
}

#[test]
fn test_higher_order_gradient_tape_2nd_and_3rd_order() {
    // 1. Polynomial y = x^3 at x = 3 -> y' = 27, y'' = 18, y''' = 6
    let x = Variable::new(Tensor::scalar(3.0));
    let tape3 = GradientTape::new();
    let d2y = {
        let tape2 = GradientTape::new();
        let dy = {
            let tape1 = GradientTape::new();
            let y = x.read().pow_scalar(3.0).unwrap();
            tape1.gradient_one_tracked(&y, x.id()).unwrap().unwrap()
        };
        assert_close(&[dy.to_scalar().unwrap()], &[27.0], 1e-4);
        tape2.gradient_one_tracked(&dy, x.id()).unwrap().unwrap()
    };
    assert_close(&[d2y.to_scalar().unwrap()], &[18.0], 1e-4);
    let d3y = tape3.gradient_one(&d2y, x.id()).unwrap().unwrap();
    assert_close(&[d3y.to_scalar().unwrap()], &[6.0], 1e-4);

    // 2. Transcendental y = exp(2*x) at x = 0.5 -> y' = 2e, y'' = 4e
    let z = Variable::new(Tensor::scalar(0.5));
    let t2 = GradientTape::new();
    let dz = {
        let t1 = GradientTape::new();
        let y = z.read().mul_scalar(2.0).unwrap().exp().unwrap();
        t1.gradient_one_tracked(&y, z.id()).unwrap().unwrap()
    };
    let d2z = t2.gradient_one(&dz, z.id()).unwrap().unwrap();
    let e = 1.0f32.exp();
    assert_close(
        &[dz.to_scalar().unwrap(), d2z.to_scalar().unwrap()],
        &[2.0 * e, 4.0 * e],
        1e-4,
    );
}

#[test]
fn test_custom_gradient_straight_through_estimator() {
    use std::sync::Arc;

    // Straight-Through Estimator (STE): forward rounds to nearest integer, backward passes grad unchanged
    let x = Variable::new(Tensor::from_1d(&[1.2, 2.7, -0.4]));
    let tape = GradientTape::new();
    let xv = x.read();
    let rounded_vals: Vec<f32> = xv
        .to_vec()
        .unwrap()
        .into_iter()
        .map(|v| v.round())
        .collect();
    let rounded = Tensor::from_vec(rounded_vals, xv.shape().clone()).unwrap();
    let q = TrackedTensor::custom_gradient(
        &[&xv],
        rounded,
        Arc::new(|grad_out: &TrackedTensor| Ok(vec![grad_out.clone()])),
    );
    let loss = q.mul_scalar(3.0).unwrap().sum().unwrap();
    assert_close(
        &[loss.to_scalar().unwrap()],
        &[(1.0 + 3.0 + 0.0) * 3.0],
        1e-5,
    );
    let dx = tape.gradient_one(&loss, x.id()).unwrap().unwrap();
    assert_close(&dx.to_vec().unwrap(), &[3.0, 3.0, 3.0], 1e-5);
}

#[test]
fn test_jacobian_and_forward_mode_jvp() {
    use tf_rs::forward_jvp;

    // f([x0, x1]) = [x0^2 + x1, 3*x0*x1] at x = [2.0, 5.0]
    // J = [[2*x0, 1], [3*x1, 3*x0]] = [[4, 1], [15, 6]]
    let x_raw = Tensor::from_1d(&[2.0, 5.0]);
    let x = TrackedTensor::constant(x_raw.clone());
    let tape = GradientTape::new();
    tape.watch(&x);
    let w = TrackedTensor::constant(Tensor::from_2d(&[&[1.0, 3.0], &[2.0, -1.0]]).unwrap());
    let y = x
        .reshape(&[1, 2])
        .unwrap()
        .matmul(&w)
        .unwrap()
        .square()
        .unwrap()
        .reshape(&[2])
        .unwrap();
    // y0 = (x0 + 2*x1)^2 = (12)^2 = 144 -> dy0/dx = [24, 48]
    // y1 = (3*x0 - x1)^2 = (1)^2 = 1    -> dy1/dx = [6, -2]
    let jac = tape.jacobian(&y, &x).unwrap();
    assert_eq!(jac.dims(), &[2, 2]);
    assert_close(&jac.to_vec().unwrap(), &[24.0, 48.0, 6.0, -2.0], 1e-4);

    // Verify Forward-Mode JVP matches J · v for v = [0.5, -1.0]
    let v = Tensor::from_1d(&[0.5, -1.0]);
    let (primal, jvp) = forward_jvp(x_raw, v.clone(), |dx| {
        let w_const =
            tf_rs::DualTensor::constant(Tensor::from_2d(&[&[1.0, 3.0], &[2.0, -1.0]]).unwrap());
        let x2d =
            tf_rs::DualTensor::new(dx.primal.reshape(&[1, 2])?, dx.tangent.reshape(&[1, 2])?)?;
        x2d.matmul(&w_const)?.square()
    })
    .unwrap();
    assert_close(&primal.to_vec().unwrap(), &[144.0, 1.0], 1e-4);
    // J · v = [24*0.5 + 48*(-1), 6*0.5 + (-2)*(-1)] = [-36.0, 5.0]
    assert_close(&jvp.to_vec().unwrap(), &[-36.0, 5.0], 1e-4);
}

// Milestone 3: functional API, slicing and concatenation.
mod functional {
    use super::*;
    use tf_rs::keras::{ActivationLayer, FitOptions, FunctionalModel, Layer, Model, SymbolicNode};
    use tf_rs::{DType, Result, SliceArg, TfError};

    #[test]
    fn residual_block_matches_finite_differences() -> Result<()> {
        let _guard = LAYER_RNG.lock().unwrap();
        let input = SymbolicNode::input([2]);
        let first = Dense::new(2, 2, Activation::Relu);
        let second = Dense::new(2, 2, Activation::Linear);
        first
            .kernel
            .assign(Tensor::from_vec(vec![0.4, 0.1, 0.3, 0.5], [2, 2])?);
        second
            .kernel
            .assign(Tensor::from_vec(vec![0.2, -0.1, 0.5, 0.4], [2, 2])?);
        let branch = input.apply(first.clone()).apply(second);
        let output = input
            .add(&branch)
            .apply(ActivationLayer::new(Activation::Relu));
        let model = FunctionalModel::new(&[input], &[output])?;
        let data = Tensor::from_vec(vec![0.3, 0.7, 1.0, 0.2], [2, 2])?;
        let x = TrackedTensor::constant(data.clone());
        let tape = GradientTape::new();
        tape.watch(&x);
        let loss = model.forward(std::slice::from_ref(&x), true)?[0]
            .square()?
            .mean()?;
        let grads = tape.gradients(&loss, &[x.id(), first.kernel.id()])?;
        let eval = |t: &Tensor| {
            model.predict(std::slice::from_ref(t)).unwrap()[0]
                .square()
                .unwrap()
                .mean()
                .unwrap()
        };
        let dx = numerical_grad(&data, 1e-3, eval);
        let w = first.kernel.value();
        let dw = numerical_grad(&w, 1e-3, |weight| {
            first.kernel.assign(weight.clone());
            eval(&data)
        });
        first.kernel.assign(w);
        assert_close(&grads[0].as_ref().unwrap().to_vec()?, &dx, 5e-3);
        assert_close(&grads[1].as_ref().unwrap().to_vec()?, &dw, 5e-3);
        Ok(())
    }

    #[test]
    fn concat_and_strided_slice_gradients() -> Result<()> {
        let a = Tensor::from_vec(vec![0.1, 0.3, -0.4, 0.2, -0.6, 0.8], [2, 3])?;
        let x = TrackedTensor::constant(a.clone());
        let slice = [
            SliceArg::NewAxis,
            SliceArg::range(None, None, -2),
            SliceArg::Index(-1),
        ];
        let outer = GradientTape::new();
        let inner = GradientTape::new();
        outer.watch(&x);
        inner.watch(&x);
        let part = x.transpose()?.slice(&slice)?;
        let joined = TrackedTensor::concat(
            &[&part, &part, &TrackedTensor::constant(Tensor::ones([1, 1]))],
            -1,
        )?;
        let loss = joined.square()?.sum()?;
        let grad = inner.gradient_one_tracked(&loss, x.id())?.unwrap();
        let numeric = numerical_grad(&a, 1e-3, |t| {
            let p = t.transpose().unwrap().slice(&slice).unwrap();
            Tensor::concat(&[&p, &p, &Tensor::ones([1, 1])], -1)
                .unwrap()
                .square()
                .unwrap()
                .sum()
                .unwrap()
        });
        assert_close(&grad.to_vec()?, &numeric, 5e-3);
        let second = outer.gradient_one(&grad.sum()?, x.id())?.unwrap();
        assert_close(&second.to_vec()?, &[0., 0., 0., 4., 0., 4.], 1e-6);
        Ok(())
    }

    #[test]
    fn concat_preserves_dtype_and_empty_sections() -> Result<()> {
        let big = (1_i64 << 60) + 1;
        let a = Tensor::from_vec_i64(vec![big, 2, 3, 4], [2, 2])?.transpose()?;
        let b = Tensor::from_vec_i64(vec![7, 9], [2, 1])?;
        let c = Tensor::concat(&[&a, &b], 1)?;
        assert_eq!(c.dtype(), DType::I64);
        assert_eq!(c.to_vec_i64()?, [big, 3, 7, 2, 4, 9]);
        assert!(Tensor::concat(&[&a, &b.cast(DType::F32)], 1).is_err());
        for dtype in [
            DType::F16,
            DType::BF16,
            DType::F32,
            DType::F64,
            DType::I32,
            DType::U8,
            DType::Bool,
        ] {
            let one = Tensor::ones([1, 2]).cast(dtype);
            let zero = Tensor::zeros([1, 2]).cast(dtype);
            let both = Tensor::concat(&[&one, &zero], 0)?;
            assert_eq!(both.dtype(), dtype);
            assert_eq!(both.to_vec()?, [1., 1., 0., 0.]);
        }
        let empty = TrackedTensor::constant(Tensor::zeros([2, 0]));
        let x = TrackedTensor::constant(Tensor::ones([2, 1]));
        let tape = GradientTape::new();
        tape.watch(&empty);
        let y = TrackedTensor::concat(&[&x, &empty], 1)?;
        assert_eq!(
            tape.gradient_one(&y.sum()?, empty.id())?.unwrap().dims(),
            &[2, 0]
        );
        Ok(())
    }

    #[test]
    fn shared_weights_updated_once_and_restored() -> Result<()> {
        let _guard = LAYER_RNG.lock().unwrap();
        let a = SymbolicNode::input([1]);
        let b = SymbolicNode::input([1]);
        let shared = Dense::new(1, 1, Activation::Linear);
        shared.kernel.assign(Tensor::ones([1, 1]));
        let left = a.apply(shared.clone());
        let right = b.apply(shared.clone());
        let joined = SymbolicNode::concat(&[right.clone(), left.clone()], -1)?;
        let model = FunctionalModel::new(&[a, b], &[joined, left.add(&right)])?;
        assert_eq!(model.count_params(), 2);
        assert_eq!(model.trainable_variables().len(), 2);
        let xs = [Tensor::ones([1, 1]), Tensor::full([1, 1], 2.0)];
        let outputs = model.predict(&xs)?;
        assert_eq!(outputs[0].to_vec()?, [2., 1.]);
        assert_eq!(outputs[1].to_vec()?, [3.]);
        let path = std::env::temp_dir().join(format!("tf-functional-{}.json", std::process::id()));
        model.save_weights(&path)?;
        let ys = [Tensor::zeros([1, 2]), Tensor::zeros([1, 1])];
        let loss = model.train_step(&xs, &ys, &MeanSquaredError, &mut SGD::new(0.01))?;
        // L = (2² + 1²)/2 + 3². dL/dw = 5+18, dL/db = 3+12.
        assert_eq!(loss, 11.5);
        assert_close(&shared.kernel.value().to_vec()?, &[0.77], 1e-6);
        assert_close(
            &shared.bias.as_ref().unwrap().value().to_vec()?,
            &[-0.15],
            1e-6,
        );
        model.load_weights(&path)?;
        assert_eq!(model.predict(&xs)?[0].to_vec()?, [2., 1.]);
        // Write a checkpoint where only the second variable has the wrong shape.
        let incompatible = Dense::new(1, 1, Activation::Linear);
        incompatible.kernel.assign(Tensor::full([1, 1], 123.));
        incompatible
            .bias
            .as_ref()
            .unwrap()
            .assign(Tensor::zeros([1, 1]));
        Sequential::new().add(incompatible).save_weights(&path)?;
        assert!(model.load_weights(&path).is_err());
        assert_eq!(shared.kernel.value().to_vec()?, [1.0]);
        std::fs::remove_file(path).unwrap();
        Ok(())
    }

    #[test]
    fn validation_and_weighted_last_batch() -> Result<()> {
        let a = SymbolicNode::input([1]);
        let b = SymbolicNode::input([2]);
        let sum = a.add(&b);
        let inputs = [a.clone(), b.clone()];
        assert!(FunctionalModel::new(&[], std::slice::from_ref(&a)).is_err());
        assert!(FunctionalModel::new(&inputs, &[]).is_err());
        assert!(
            FunctionalModel::new(std::slice::from_ref(&a), std::slice::from_ref(&sum)).is_err()
        );
        assert!(FunctionalModel::new(&inputs, std::slice::from_ref(&a)).is_err());
        assert!(FunctionalModel::new(&[a.clone(), a.clone()], std::slice::from_ref(&a)).is_err());
        assert!(
            FunctionalModel::new(std::slice::from_ref(&sum), std::slice::from_ref(&sum)).is_err()
        );
        assert!(SymbolicNode::concat(&[], -1).is_err());
        let model = FunctionalModel::new(&inputs, &[sum])?;
        assert!(model.predict(&[]).is_err());
        assert!(model
            .predict(&[Tensor::scalar(2.), Tensor::ones([1, 2])])
            .is_err());
        assert!(model
            .predict(&[Tensor::ones([1, 1]), Tensor::ones([2, 2])])
            .is_err());
        assert!(matches!(
            model.predict(&[Tensor::ones([1, 1]), Tensor::ones([1, 2])]),
            Err(TfError::ShapeMismatch { .. })
        ));
        let identity = FunctionalModel::new(std::slice::from_ref(&a), std::slice::from_ref(&a))?;
        let xs = [Tensor::from_vec(vec![1., 1., 4.], [3, 1])?];
        let ys = [Tensor::zeros([3, 1])];
        let opts = FitOptions {
            batch_size: 2,
            shuffle: false,
            ..Default::default()
        };
        let mut opt = SGD::new(0.1);
        let history = identity.fit(&xs, &ys, &MeanSquaredError, &mut opt, opts)?;
        assert_eq!(history.losses, [6.]);
        assert!(identity
            .fit(&xs, &[], &MeanSquaredError, &mut opt, opts)
            .is_err());
        Ok(())
    }

    #[test]
    fn fanout_runs_layer_once_and_forwards_training_flag() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        struct Counter(Arc<AtomicUsize>);
        impl Layer for Counter {
            fn name(&self) -> &str {
                "counter"
            }
            fn layer_type(&self) -> &'static str {
                "Counter"
            }
            fn trainable_variables(&self) -> Vec<Variable> {
                vec![]
            }
            fn call(&self, x: &TrackedTensor, training: bool) -> Result<TrackedTensor> {
                self.0.fetch_add(1, Ordering::Relaxed);
                x.add_scalar(if training { 1. } else { 0. })
            }
        }
        let count = Arc::new(AtomicUsize::new(0));
        let x = SymbolicNode::input([1]);
        let y = x.apply(Counter(count.clone()));
        let model = FunctionalModel::new(&[x], &[y.add(&y), y])?;
        assert_eq!(model.predict(&[Tensor::ones([1, 1])])?[0].to_vec()?, [2.]);
        let out = model.forward(&[Tensor::ones([2, 1]).into()], true)?;
        assert_eq!(out[0].to_vec()?, [4., 4.]);
        assert_eq!(count.load(Ordering::Relaxed), 2);
        Ok(())
    }
}
