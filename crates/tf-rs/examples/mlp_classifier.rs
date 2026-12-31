//! Example 3: Multi-class classification (4 Gaussian clusters in 2D) using `Sequential`,
//! `SparseCategoricalCrossentropy`, `Adam`, accuracy evaluation, and checkpoint save/load.

use tf_rs::keras::{Activation, Adam, Dense, Sequential, SparseCategoricalCrossentropy};
use tf_rs::{set_global_seed, Tensor};

fn make_clusters(samples_per_class: usize) -> tf_rs::Result<(Tensor, Tensor)> {
    let centers = [(-2.0f32, -2.0f32), (-2.0, 2.0), (2.0, -2.0), (2.0, 2.0)];
    let total = samples_per_class * centers.len();
    let mut x_vals = Vec::with_capacity(total * 2);
    let mut y_vals = Vec::with_capacity(total);

    for (cls, &(cx, cy)) in centers.iter().enumerate() {
        let noise = Tensor::rand_normal([samples_per_class, 2], 0.0, 0.5).to_vec()?;
        for i in 0..samples_per_class {
            x_vals.push(cx + noise[i * 2]);
            x_vals.push(cy + noise[i * 2 + 1]);
            y_vals.push(cls as f32);
        }
    }

    Ok((
        Tensor::from_vec(x_vals, [total, 2])?,
        Tensor::from_vec(y_vals, [total])?,
    ))
}

fn main() -> tf_rs::Result<()> {
    set_global_seed(2026);

    let (x_train, y_train) = make_clusters(60)?;
    let (x_test, y_test) = make_clusters(20)?;

    let mut model = Sequential::new();
    model
        .add(Dense::new(2, 16, Activation::Relu))
        .add(Dense::new(16, 16, Activation::Relu))
        .add(Dense::new(16, 4, Activation::Linear));

    println!("{}", model.summary());

    let loss_fn = SparseCategoricalCrossentropy::new(true);
    let mut optimizer = Adam::new(0.02);

    model.fit(
        &x_train,
        &y_train,
        &loss_fn,
        &mut optimizer,
        60,
        32,
        true,
        false,
    )?;

    let train_acc = model.evaluate_accuracy(&x_train, &y_train)?;
    let test_acc = model.evaluate_accuracy(&x_test, &y_test)?;
    let test_loss = model.evaluate_loss(&x_test, &y_test, &loss_fn)?;

    println!("Train accuracy: {:.2}%", train_acc * 100.0);
    println!(
        "Test  accuracy: {:.2}% (loss: {:.4})",
        test_acc * 100.0,
        test_loss
    );

    Ok(())
}
