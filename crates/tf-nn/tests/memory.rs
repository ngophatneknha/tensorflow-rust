//! The last two positions are distractors. Reversing a sequence can change
//! the correct answer while keeping its sum unchanged.
use tf_core::{set_global_seed, Result, Tensor};
use tf_nn::*;

#[test]
fn recurrent_layers_learn_to_recall_the_first_symbol() -> Result<()> {
    let mut values = Vec::new();
    let mut labels = Vec::new();
    for pattern in 0..8 {
        for bit in 0..3 {
            values.push(if pattern & (1 << bit) == 0 { -1. } else { 1. });
        }
        labels.push(values[values.len() - 3]);
    }
    let x = Tensor::from_vec(values, [8, 3, 1])?;
    let y = Tensor::from_vec(labels.clone(), [8, 1])?;
    for name in ["lstm", "gru"] {
        set_global_seed(123);
        let mut model = Sequential::new();
        if name == "lstm" {
            model.add(Lstm::new(1, 4)?);
        } else {
            model.add(Gru::new(1, 4)?);
        }
        model.add(Dense::new(4, 1, Activation::Linear));
        let mut optimizer = Adam::new(0.04);
        let before = model.evaluate_loss(&x, &y, &MeanSquaredError)?;
        for _ in 0..55 {
            model.train_step(&x, &y, &MeanSquaredError, &mut optimizer)?;
        }
        let after = model.evaluate_loss(&x, &y, &MeanSquaredError)?;
        println!("{name} first-symbol recall MSE {before} -> {after}");
        assert!(after < 0.1 && after < before * 0.1);
        for (p, t) in model.predict(&x)?.to_vec()?.iter().zip(&labels) {
            assert_eq!(p.signum(), *t);
        }
    }
    Ok(())
}
