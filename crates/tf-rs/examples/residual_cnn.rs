//! Classify vertical and horizontal lines using a small residual CNN.
use std::path::Path;
use tf_rs::keras::{
    Activation, ActivationLayer, Adam, Conv2D, Dense, FitOptions, Flatten, FunctionalModel, Model,
    SparseCategoricalCrossentropy, SymbolicNode,
};
use tf_rs::{set_global_seed, Padding, Result, Tensor};

fn images(brightness: f32) -> Result<(Tensor, Tensor)> {
    let mut pixels = Vec::new();
    let mut labels = Vec::new();
    for label in 0..2 {
        for position in 0..6 {
            labels.push(label as f32);
            for row in 0..6 {
                for col in 0..6 {
                    let line = if label == 0 { col } else { row };
                    pixels.push(if line == position { brightness } else { 0.0 });
                }
            }
        }
    }
    Ok((
        Tensor::from_vec(pixels, [12, 6, 6, 1])?,
        Tensor::from_1d(&labels),
    ))
}

fn main() -> Result<()> {
    set_global_seed(42);
    let input = SymbolicNode::input([6, 6, 1]);
    let conv = |channels, act| Conv2D::new(channels, 4, [3, 3], [1, 1], Padding::Same, act);
    let stem = input.apply(conv(1, Activation::Relu));
    let branch = stem
        .apply(conv(4, Activation::Relu))
        .apply(conv(4, Activation::Linear));
    let logits = stem
        .add(&branch)
        .apply(ActivationLayer::new(Activation::Relu))
        .apply(Flatten::new())
        .apply(Dense::new(6 * 6 * 4, 2, Activation::Linear));
    let model = FunctionalModel::new(&[input], &[logits])?;
    print!("{}", model.summary());

    let (x, y) = images(1.0)?;
    let history = model.fit(
        &[x],
        &[y],
        &SparseCategoricalCrossentropy::new(true),
        &mut Adam::new(0.01),
        FitOptions {
            epochs: 15,
            batch_size: 4,
            prefetch: 2,
            log_dir: Some(Path::new("logs/residual-rust")),
            ..Default::default()
        },
    )?;
    let (dimmed, labels) = images(0.7)?;
    let (classes, _) = model.predict(&[dimmed])?[0].argmax(-1)?;
    let correct = classes
        .iter()
        .zip(labels.to_vec()?)
        .filter(|(pred, label)| **pred == *label as usize)
        .count();
    println!(
        "Loss {:.6} -> {:.6}, dimmed images: {correct}/12 correct",
        history.losses[0],
        history.losses.last().unwrap()
    );
    Ok(())
}
