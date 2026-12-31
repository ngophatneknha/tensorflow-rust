//! A two-step decoder must recover the sign of the source. The same decoder
//! input is used for both classes, so only the cross-attention path can solve it.
use tf_core::{set_global_seed, Result, Tensor};
use tf_nn::*;

#[test]
fn cross_attention_learns_source_conditioned_outputs_and_reloads() -> Result<()> {
    set_global_seed(111);
    let config = TransformerConfig {
        width: 4,
        heads: 2,
        depth: 1,
        ff_width: 8,
        dropout: 0.,
    };
    let model = Transformer::new(config)?;
    let input = |scale: f32| -> Result<[Tensor; 2]> {
        let mut x = vec![];
        for s in [-scale, scale] {
            x.extend_from_slice(&[s, -s, 0., 0., s, -s, 0., 0.]);
        }
        Ok([Tensor::from_vec(x, [2, 2, 4])?, Tensor::zeros([2, 2, 4])])
    };
    let y = [Tensor::from_vec(
        vec![
            -1., 1., -1., 1., -1., 1., -1., 1., 1., -1., 1., -1., 1., -1., 1., -1.,
        ],
        [2, 2, 4],
    )?];
    let x = input(1.)?;
    let score = |m: &Transformer, src: &[Tensor]| {
        m.predict(src)?[0].sub(&y[0])?.square()?.mean()?.to_scalar()
    };
    let before = score(&model, &x)?;
    let mut opt = Adam::new(0.02);
    for _ in 0..55 {
        model.train_step(&x, &y, &MeanSquaredError, &mut opt)?;
    }
    let after = score(&model, &x)?;
    let query = input(0.85)?;
    let unseen = score(&model, &query)?;
    println!("source conditioning MSE {before} -> {after}, scaled query {unseen}");
    assert!(after < 0.1 && after < before * 0.1 && unseen < 0.15);
    let path = std::env::temp_dir().join(format!("tf-decoder-{}.json", std::process::id()));
    model.save_weights(&path)?;
    let restored = Transformer::new(config)?;
    restored.load_weights(&path)?;
    assert_eq!(
        model.predict(&query)?[0].to_vec()?,
        restored.predict(&query)?[0].to_vec()?
    );
    let wrong = Transformer::new(TransformerConfig { heads: 1, ..config })?;
    assert!(wrong.load_weights(&path).is_err());
    std::fs::remove_file(path).unwrap();
    Ok(())
}
