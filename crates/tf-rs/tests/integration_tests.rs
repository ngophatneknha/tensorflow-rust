use std::collections::HashMap;
use tf_rs::graph::Graph;
use tf_rs::keras::{
    Activation, Adam, Conv2D, Dense, Dropout, Flatten, LayerNorm, MaxPool2D, MeanSquaredError,
    Optimizer, Sequential, SparseCategoricalCrossentropy, SGD,
};
use tf_rs::{set_global_seed, GradientTape, Padding, Tensor, TrackedTensor, Variable};

fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "length mismatch: {} vs {}",
        actual.len(),
        expected.len()
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "mismatch at index {i}: actual={a}, expected={e}, diff={}, tol={tol}",
            (a - e).abs()
        );
    }
}

/// Verify analytical `GradientTape` gradient against central finite differences.
fn numerical_grad<F>(x: &Tensor, eps: f32, f: F) -> Vec<f32>
where
    F: Fn(&Tensor) -> Tensor,
{
    let base = x.to_vec().unwrap();
    let mut grad = vec![0.0f32; base.len()];
    for i in 0..base.len() {
        let mut plus = base.clone();
        plus[i] += eps;
        let mut minus = base.clone();
        minus[i] -= eps;
        let y_plus = f(&Tensor::from_vec(plus, x.shape().clone()).unwrap())
            .to_scalar()
            .unwrap();
        let y_minus = f(&Tensor::from_vec(minus, x.shape().clone()).unwrap())
            .to_scalar()
            .unwrap();
        grad[i] = (y_plus - y_minus) / (2.0 * eps);
    }
    grad
}

#[test]
fn test_tensor_broadcast_and_views() {
    let a = Tensor::from_2d(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]).unwrap();
    let b = Tensor::from_1d(&[10.0, 20.0, 30.0]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.dims(), &[2, 3]);
    assert_close(&c.to_vec().unwrap(), &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0], 1e-6);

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
    let y = xv.square().unwrap().add(&xv.mul_scalar(2.0).unwrap()).unwrap(); // x^2 + 2x -> 2x+2 = 8
    let z = xv.pow_scalar(3.0).unwrap(); // x^3 -> 3x^2 = 27

    let dy_dx = tape.gradient_one(&y, x.id()).unwrap().unwrap().to_scalar().unwrap();
    let dz_dx = tape.gradient_one(&z, x.id()).unwrap().unwrap().to_scalar().unwrap();
    assert_close(&[dy_dx, dz_dx], &[8.0, 27.0], 1e-4);
}

#[test]
fn test_gradient_check_activations_and_matmul_broadcast() {
    set_global_seed(123);
    let x_raw = Tensor::from_2d(&[&[0.5, -0.3, 1.2], &[-0.8, 0.4, 0.9]]).unwrap();
    let w_raw = Tensor::from_2d(&[&[0.2, -0.4], &[0.7, 0.1], &[-0.5, 0.6]]).unwrap();
    let b_raw = Tensor::from_1d(&[0.1, -0.2]);

    let x_var = Variable::new(x_raw.clone());
    let w_var = Variable::new(w_raw.clone());
    let b_var = Variable::new(b_raw.clone());

    let tape = GradientTape::new();
    let h = x_var.read().matmul(&w_var.read()).unwrap().add(&b_var.read()).unwrap();
    let out = h.gelu().unwrap().softmax(-1).unwrap().mul(&h.tanh().unwrap()).unwrap().sum().unwrap();
    let grads = tape.gradients_for_vars(&out, &[x_var, w_var, b_var]).unwrap();

    let eval = |x: &Tensor, w: &Tensor, b: &Tensor| {
        let h = x.matmul(w).unwrap().add(b).unwrap();
        h.gelu().unwrap().softmax(-1).unwrap().mul(&h.tanh().unwrap()).unwrap().sum().unwrap()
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
    set_global_seed(7);
    let x_raw = Tensor::rand_normal([2, 5, 5, 2], 0.0, 1.0);
    let k_raw = Tensor::rand_normal([3, 3, 2, 3], 0.0, 0.5);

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
    let ckpt_path = std::env::temp_dir().join("tf_rs_test_xor_ckpt.json");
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
    set_global_seed(99);
    let mut cnn = Sequential::new();
    cnn.add(Conv2D::new(1, 4, [3, 3], [1, 1], Padding::Same, Activation::Relu))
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
    assert!(l_last < l0, "CNN loss should decrease: l0={l0}, l_last={l_last}");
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
        let grads = tape.gradients_for_vars(&loss, &[w.clone(), b.clone()]).unwrap();
        opt.apply_gradients(&[(grads[0].clone(), w.clone()), (grads[1].clone(), b.clone())])
            .unwrap();
    }
    assert_close(&[w.value().to_scalar().unwrap(), b.value().to_scalar().unwrap()], &[2.0, 1.0], 1e-2);
}
