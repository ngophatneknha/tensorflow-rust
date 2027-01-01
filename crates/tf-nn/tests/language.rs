use tf_autograd::GradientTape;
use tf_core::{Result, Tensor};
use tf_nn::*;

fn ids(data: &[i64], b: usize) -> Tensor {
    Tensor::from_vec_i64(data.to_vec(), [b, data.len() / b]).unwrap()
}

#[test]
fn byte_pairs_have_stable_ranks_overlap_and_unicode_fallback() -> Result<()> {
    let bpe = BpeTokenizer::train("ababa", 1, 2)?;
    assert_eq!(bpe.merges(), &[[97, 98]]);
    assert_eq!(bpe.encode("ababa"), [259, 259, 97]);
    assert_eq!(
        BpeTokenizer::train("aaaaa", 1, 2)?.encode("aaaaa"),
        [259, 259, 97]
    );
    let text = "  Bé học Rust!\r\nTôi yêu tiếng Việt.\tBé học Rust!\0";
    let bpe = BpeTokenizer::train(text, 100, 1)?;
    let restored = BpeTokenizer::from_merges(bpe.merges().to_vec())?;
    for s in [text, "", "e\u{301} 🌱 日本語 <pad>", "   \n\t"] {
        assert_eq!(bpe.decode(&restored.encode(s))?, s);
    }
    assert!(bpe.decode(&[255]).is_err());
    assert!(bpe.decode(&[bpe.vocab_size()]).is_err());
    for bad in [vec![[256, 1]], vec![[0, 259]], vec![[65, 66]; 2]] {
        assert!(BpeTokenizer::from_merges(bad).is_err());
    }
    Ok(())
}

#[test]
fn embedding_gathers_and_accumulates_repeated_rows() -> Result<()> {
    let layer = Embedding::new(4, 2)?;
    layer.weight.assign(Tensor::from_vec(
        (0..8).map(|x| x as f32).collect(),
        [4, 2],
    )?);
    let tape = GradientTape::new();
    let out = layer.call(&ids(&[2, 1, 2, 0], 2).into(), true)?;
    assert_eq!(out.dims(), [2, 2, 2]);
    assert_eq!(out.to_vec()?, [4., 5., 2., 3., 4., 5., 0., 1.]);
    let grad = tape
        .gradient_one(&out.square()?.sum()?, layer.weight.id())?
        .unwrap();
    assert_eq!(grad.to_vec()?, [0., 2., 4., 6., 16., 20., 0., 0.]);
    for bad in [ids(&[-1], 1), ids(&[4], 1), Tensor::ones([1, 1])] {
        assert!(layer.call(&bad.into(), false).is_err());
    }
    Ok(())
}

#[test]
fn token_loss_is_stable_and_padding_has_zero_derivative() -> Result<()> {
    let v = tf_autograd::Variable::new(Tensor::full([1, 3, 3], 10000.));
    let tape = GradientTape::new();
    let ce = TokenCrossEntropy { ignore_id: Some(2) };
    let loss = ce.compute(&ids(&[0, 1, 2], 1), &v.read())?;
    assert!((loss.to_scalar()? - 3f32.ln()).abs() < 1e-6);
    let grad = tape.gradient_one(&loss, v.id())?.unwrap().to_vec()?;
    for (g, n) in grad.iter().zip([-2., 1., 1., 1., -2., 1., 0., 0., 0.]) {
        assert!((g - n / 6.).abs() < 1e-6);
    }
    for bad in [ids(&[0], 1), ids(&[2, 2, 2], 1), ids(&[0, 0, 3], 1)] {
        assert!(ce.compute(&bad, &v.read()).is_err());
    }
    Ok(())
}

#[test]
fn causal_and_batch_isolation_and_input_errors() -> Result<()> {
    let config = DecoderConfig {
        vocab_size: 7,
        width: 8,
        heads: 2,
        depth: 2,
        ff_width: 13,
        max_seq_len: 4,
    };
    for bad in [
        DecoderConfig { heads: 0, ..config },
        DecoderConfig { width: 6, ..config },
        DecoderConfig { depth: 0, ..config },
        DecoderConfig {
            ff_width: 0,
            ..config
        },
    ] {
        assert!(DecoderOnlyTransformer::new(bad).is_err());
    }
    let model = DecoderOnlyTransformer::new(config)?;
    assert_eq!(model.trainable_variables().len(), 20);
    let a = model.predict(&[ids(&[0, 1, 2, 3, 3, 2, 1, 0], 2)])?;
    let b = model.predict(&[ids(&[0, 1, 2, 6, 4, 5, 6, 0], 2)])?;
    assert_eq!(a[0].dims(), [2, 4, 7]);
    assert_eq!(&a[0].to_vec()?[..21], &b[0].to_vec()?[..21]);
    assert_ne!(&a[0].to_vec()?[21..28], &b[0].to_vec()?[21..28]);
    assert!(model.forward(&[], false).is_err());
    for bad in [ids(&[0, 1, 2, 3, 4], 1), Tensor::ones([2]), ids(&[7], 1)] {
        assert!(model.logits(&bad).is_err());
    }
    Ok(())
}

fn trainer() -> Result<LanguageTrainer> {
    let bpe = BpeTokenizer::train("aba aba", 4, 2)?;
    let config = DecoderConfig {
        vocab_size: bpe.vocab_size(),
        width: 8,
        heads: 2,
        depth: 1,
        ff_width: 12,
        max_seq_len: 12,
    };
    let t = LanguageTrainer::new(bpe, config, 0.02, 0.1)?;
    // Independent of other tests consuming the process-wide initializer.
    for (i, v) in t.model().trainable_variables().iter().enumerate() {
        let x = (0..v.shape().numel())
            .map(|j| {
                if v.name().ends_with("norm") {
                    1.
                } else {
                    0.2 * ((i * 19 + j * 13) as f32 * 0.67).sin()
                }
            })
            .collect();
        v.assign(Tensor::from_vec(x, v.shape())?);
    }
    Ok(t)
}

#[test]
fn shifted_windows_cover_each_target_once() -> Result<()> {
    let tok = BpeTokenizer::from_merges(vec![])?;
    let rows = TokenBatch::from_text(&tok, "abcd\r\n\nx", 3, 2)?;
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].inputs.to_vec_i64()?, [256, 97, 98, 99, 100, 258]);
    assert_eq!(rows[0].targets.to_vec_i64()?, [97, 98, 99, 100, 257, 258]);
    assert_eq!(rows[1].targets.to_vec_i64()?, [120, 257]);
    for (text, t, b) in [("  ", 3, 2), ("a", 0, 1), ("a", 1, 0)] {
        assert!(TokenBatch::from_text(&tok, text, t, b).is_err());
    }
    Ok(())
}

#[test]
fn accumulation_matches_one_padded_batch_and_clips_after_averaging() -> Result<()> {
    let mut a = trainer()?;
    let mut b = trainer()?;
    let text = "a\nbacde";
    let small = TokenBatch::from_text(a.tokenizer(), text, 10, 1)?;
    let full = TokenBatch::from_text(b.tokenizer(), text, 10, 2)?;
    assert!(a.evaluate(&[]).is_err());
    assert!(a.train_step(&[]).is_err());
    let x = a.train_step(&small)?;
    let y = b.train_step(&full)?;
    assert_eq!(x.tokens, 8);
    assert_eq!(a.step(), 1);
    assert!((x.loss - y.loss).abs() < 2e-6);
    assert!(x.clip_scale < 1.);
    assert!((x.gradient_norm * x.clip_scale as f64 - 0.1).abs() < 1e-7);
    assert!((x.gradient_norm - y.gradient_norm).abs() < 1e-5);
    for (u, v) in a
        .model()
        .trainable_variables()
        .iter()
        .zip(b.model().trainable_variables())
    {
        for (x, y) in u.value().to_vec()?.iter().zip(v.value().to_vec()?) {
            assert!((x - y).abs() < 2e-5, "{} {x} vs {y}", u.name());
        }
    }
    Ok(())
}

#[test]
fn learning_resume_and_checkpoint_validation() -> Result<()> {
    let path = std::env::temp_dir().join(format!("tf-training-{}.json", std::process::id()));
    let mut a = trainer()?;
    let data = TokenBatch::from_text(a.tokenizer(), "ab\nab", 8, 2)?;
    let initial = a.evaluate(&data)?;
    for _ in 0..6 {
        a.train_step(&data)?;
    }
    assert!(a.evaluate(&data)? < initial);
    a.save(&path)?;
    let mut b = LanguageTrainer::load(&path)?;
    assert_eq!(b.step(), 6);
    assert_eq!(b.tokenizer().merges(), a.tokenizer().merges());
    for _ in 0..3 {
        assert_eq!(a.train_step(&data)?.loss, b.train_step(&data)?.loss);
    }
    for (u, v) in a
        .model()
        .trainable_variables()
        .iter()
        .zip(b.model().trainable_variables())
    {
        assert_eq!(u.value().to_vec()?, v.value().to_vec()?);
    }
    let original: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for (pointer, wrong) in [
        ("/version", 2.into()),
        ("/config/depth", usize::MAX.into()),
        ("/parameters/0/name", "wrong".into()),
        ("/parameters/1/v/0", (-1).into()),
        ("/parameters/0/m", serde_json::json!([])),
        ("/parameters/0/shape/0", 1.into()),
        ("/clip_norm", 0.into()),
        ("/merges/0/0", 259.into()),
    ] {
        let mut bad = original.clone();
        *bad.pointer_mut(pointer).unwrap() = wrong;
        std::fs::write(&path, bad.to_string()).unwrap();
        assert!(LanguageTrainer::load(&path).is_err(), "{pointer}");
    }
    std::fs::write(&path, "{").unwrap();
    assert!(LanguageTrainer::load(&path).is_err());
    std::fs::remove_file(&path).unwrap();
    Ok(())
}

#[test]
fn generation_seed_context_and_eos() -> Result<()> {
    let t = trainer()?;
    let model = t.model();
    let tok = t.tokenizer();
    let opts = Sampling {
        temperature: 1.,
        max_new_tokens: 10,
        ..Default::default()
    };
    for seed in 0..8 {
        let opts = Sampling { seed, ..opts };
        let s = model.generate(tok, "", opts)?;
        assert_eq!(s, model.generate(tok, "", opts)?);
        assert!(s.chars().count() <= 10);
    }
    assert!(model.generate(tok, "123456789012", opts).is_err());
    assert!(model
        .generate(&BpeTokenizer::from_merges(vec![])?, "", opts)
        .is_err());
    assert_eq!(
        model.generate(
            tok,
            "",
            Sampling {
                max_new_tokens: 0,
                ..opts
            }
        )?,
        ""
    );
    // Two aligned special-token rows, all projections zero. Only EOS wins
    // after excluding BOS. PAD would win if it were not suppressed.
    for var in model.trainable_variables() {
        if var.name().ends_with("norm") {
            continue;
        }
        let mut x = vec![0.; var.shape().numel()];
        if var.name() == "embedding/table" {
            for (i, v) in [(256, 3.), (257, 2.), (258, 4.)] {
                x[i * 8] = v;
            }
        }
        var.assign(Tensor::from_vec(x, var.shape())?);
    }
    assert_eq!(model.generate(tok, "", Sampling::default())?, "");
    Ok(())
}

#[test]
fn wordpiece_longest_match_unicode_and_whole_word_fallback() -> Result<()> {
    let w = WordPieceTokenizer::new(&["[UNK]", "x", "xa", "##nh", "##anh", "đ", "##ỏ"])?;
    assert_eq!(w.encode("xanh đỏ xanha nh"), [2, 3, 5, 6, 0, 0]);
    assert_eq!(w.encode(&"x".repeat(101)), [0]);
    assert!(WordPieceTokenizer::new(&["a"]).is_err());
    for token in ["x", "##", "", "two words"] {
        assert!(WordPieceTokenizer::new(&["[UNK]", "x", token]).is_err());
    }
    Ok(())
}

#[test]
fn nested_embedding_gradient_counts_visits() -> Result<()> {
    let layer = Embedding::new(3, 2)?;
    let outer = GradientTape::new();
    let grad = {
        let inner = GradientTape::new();
        let x = layer.call(&ids(&[2, 2, 1], 1).into(), true)?;
        inner
            .gradient_one_tracked(&x.square()?.sum()?, layer.weight.id())?
            .unwrap()
    };
    let second = outer
        .gradient_one(&grad.sum()?, layer.weight.id())?
        .unwrap();
    assert_eq!(second.to_vec()?, [0., 0., 2., 2., 4., 4.]);
    Ok(())
}

#[test]
fn bpe_bounds_expansion_and_roundtrips_sampled_unicode() -> Result<()> {
    let mut chain = vec![[97, 97]];
    for i in 259..267 {
        chain.push([i, i]);
    }
    assert!(BpeTokenizer::from_merges(chain).is_err());
    assert!(BpeTokenizer::train("abc", 10, 0).is_err());
    let text = (0..=0x10ffff)
        .step_by(179)
        .filter_map(char::from_u32)
        .collect::<String>();
    let tok = BpeTokenizer::train("đỏ xanh 🍀", 12, 1)?;
    assert_eq!(tok.decode(&tok.encode(&text))?, text);
    assert_eq!(tok.decode(&[256, 97, 257, 258])?, "a");
    Ok(())
}

#[test]
fn embedding_projects_with_one_shared_table_and_rejects_reassignment_errors() -> Result<()> {
    let e = Embedding::new(3, 2)?;
    assert_eq!(e.name(), "embedding");
    assert_eq!(e.layer_type(), "Embedding");
    assert_eq!(e.param_count(), 6);
    e.weight
        .assign(Tensor::from_vec(vec![1., 0., 0., 1., 1., 2.], [3, 2])?);
    let h = e.call(&ids(&[2], 1).into(), false)?;
    assert_eq!(e.project(&h)?.to_vec()?, [1., 2., 5.]);
    e.weight.assign(Tensor::zeros([1]));
    assert!(e.call(&ids(&[0], 1).into(), false).is_err());
    Ok(())
}

#[test]
fn failed_microbatch_does_not_change_parameters_or_step() -> Result<()> {
    let mut t = trainer()?;
    let mut data = TokenBatch::from_text(t.tokenizer(), "x\ny", 4, 1)?;
    data[1].targets = ids(&[258, 258], 1);
    let before = t.model().logits(&data[0].inputs)?.to_vec()?;
    assert!(t.train_step(&data).is_err());
    assert_eq!(t.step(), 0);
    assert_eq!(before, t.model().logits(&data[0].inputs)?.to_vec()?);
    let other = BpeTokenizer::from_merges(vec![])?;
    assert!(t.model().generate(&other, "", Sampling::default()).is_err());
    assert!(LanguageTrainer::new(other, t.model().config(), 0.1, 1.).is_err());
    Ok(())
}
