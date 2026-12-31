//! Example 1: Custom training loop with `tf_rs::GradientTape` and `tf_rs::Variable`
//! learning `y = 3.5 * x - 2.0`.

use tf_rs::keras::{Adam, Optimizer};
use tf_rs::{GradientTape, Tensor, TrackedTensor, Variable};

fn main() -> tf_rs::Result<()> {
    let x_data = Tensor::linspace(-2.0, 2.0, 64);
    let y_data = x_data.mul_scalar(3.5)?.sub_scalar(2.0)?;

    let w = Variable::named(Tensor::scalar(0.0), "weight", true);
    let b = Variable::named(Tensor::scalar(0.0), "bias", true);
    let mut optimizer = Adam::new(0.1);

    let x = TrackedTensor::constant(x_data);
    let y = TrackedTensor::constant(y_data);

    for step in 1..=200 {
        let tape = GradientTape::new();
        let y_pred = x.mul(&w.read())?.add(&b.read())?;
        let loss = y_pred.sub(&y)?.square()?.mean()?;
        let grads = tape.gradients_for_vars(&loss, &[w.clone(), b.clone()])?;

        optimizer.apply_gradients(&[
            (grads[0].clone(), w.clone()),
            (grads[1].clone(), b.clone()),
        ])?;

        if step % 40 == 0 || step == 1 {
            println!(
                "Step {:>3} | loss = {:.6} | w = {:.4} (target 3.5) | b = {:.4} (target -2.0)",
                step,
                loss.to_scalar()?,
                w.value().to_scalar()?,
                b.value().to_scalar()?
            );
        }
    }

    Ok(())
}
