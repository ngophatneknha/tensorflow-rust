use tf_rs::Tensor;

pub fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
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
pub fn numerical_grad<F>(x: &Tensor, eps: f32, f: F) -> Vec<f32>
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
