//! Example 2: Training an MLP on the classic non-linear XOR problem using `tf_rs::keras::Sequential`.

use tf_rs::keras::{Activation, Adam, Dense, MeanSquaredError, Sequential};
use tf_rs::{set_global_seed, Tensor};

fn main() -> tf_rs::Result<()> {
    set_global_seed(42);

    let x = Tensor::from_2d(&[&[0.0, 0.0], &[0.0, 1.0], &[1.0, 0.0], &[1.0, 1.0]])?;
    let y = Tensor::from_2d(&[&[0.0], &[1.0], &[1.0], &[0.0]])?;

    let mut model = Sequential::new();
    model
        .add(Dense::new(2, 8, Activation::Tanh))
        .add(Dense::new(8, 1, Activation::Sigmoid));

    println!("{}", model.summary());

    let mut optimizer = Adam::new(0.05);
    let history = model.fit(
        &x,
        &y,
        &MeanSquaredError,
        &mut optimizer,
        400,
        4,
        false,
        false,
    )?;

    println!(
        "Initial loss: {:.6} -> Final loss: {:.6}",
        history.losses.first().unwrap(),
        history.losses.last().unwrap()
    );

    let preds = model.predict(&x)?.to_vec()?;
    let inputs = x.to_vec()?;
    println!("\nXOR Predictions:");
    for i in 0..4 {
        println!(
            "  [{:.0}, {:.0}] -> {:.4}",
            inputs[i * 2],
            inputs[i * 2 + 1],
            preds[i]
        );
    }

    Ok(())
}
