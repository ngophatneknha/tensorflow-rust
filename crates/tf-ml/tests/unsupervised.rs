use tf_ml::{metrics::*, *};
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "{a} != {b}");
}
#[test]
fn area_integrals_group_ties_and_match_pairwise_ranking() -> Result<()> {
    let y = [0, 0, 1, 1];
    let scores = [0.1, 0.4, 0.35, 0.8];
    close(roc_auc_score(&y, &scores)?, 0.75);
    close(pr_auc_score(&y, &scores)?, 0.5 + 0.5 * (0.5 + 2. / 3.) / 2.);
    close(pr_auc_score(&y, &[0.; 4])?, 0.75);
    for mask in 1usize..63 {
        let labels = (0..6).map(|i| (mask >> i) & 1usize).collect::<Vec<_>>();
        let scores = [-1., 0., -0., 1., 2., 2.];
        let mut count = 0.;
        let mut wins = 0.;
        for i in 0..6 {
            for j in 0..6 {
                if labels[i] > labels[j] {
                    count += 1.;
                    wins += if scores[i] > scores[j] {
                        1.
                    } else if scores[i] == scores[j] {
                        0.5
                    } else {
                        0.
                    };
                }
            }
        }
        close(roc_auc_score(&labels, &scores)?, wins / count);
    }
    assert!(roc_auc_score(&[1, 1], &[1., 1.]).is_err());
    assert!(pr_auc_score(&[0, 1], &[1., f64::NAN]).is_err());
    Ok(())
}
#[test]
fn multiclass_log_loss_checks_class_mapping_and_probabilities() -> Result<()> {
    let p = [vec![0.25, 0.25, 0.5], vec![0.5, 0.4, 0.1]];
    close(log_loss(&[7, 3], &p, &[3, 5, 7])?, 2_f64.ln());
    assert!(log_loss(&[9, 5], &p, &[3, 5, 7]).is_err());
    assert!(log_loss(&[3], &[vec![1., 0.5]], &[3, 5]).is_err());
    assert!(log_loss(&[3], &[vec![1., 0.]], &[3, 3]).is_err());
    assert!(log_loss(&[5], &[vec![1., 0.]], &[3, 5])?.is_finite());
    Ok(())
}
#[test]
fn dbscan_reclaims_border_points_without_linking_noise() -> Result<()> {
    let x = [0., 1., 1.5, 2., 5., 5., 5., 9.].map(|v| vec![v]);
    assert_eq!(
        dbscan(&x, 1., 3)?,
        [
            Some(0),
            Some(0),
            Some(0),
            Some(0),
            Some(1),
            Some(1),
            Some(1),
            None
        ]
    );
    assert_eq!(dbscan(&x, 0.1, 9)?, [None; 8]);
    assert!(dbscan(&x, -1., 1).is_err() && dbscan(&x, 1., 0).is_err());
    Ok(())
}
#[test]
fn linkage_choices_and_silhouettes_have_hand_computable_answers() -> Result<()> {
    let x = [0., 2., 5., 9.].map(|v| vec![v]);
    assert_eq!(agglomerative(&x, 2, Linkage::Single)?, [0, 0, 0, 1]);
    assert_eq!(agglomerative(&x, 2, Linkage::Complete)?, [0, 0, 1, 1]);
    let x = [0., 2., 5., 8.5].map(|v| vec![v]);
    assert_eq!(agglomerative(&x, 2, Linkage::Average)?, [0, 0, 1, 1]);
    let x = [0., 2., 10.].map(|v| vec![v]);
    close(silhouette_score(&x, &[9, 9, 3])?, (0.8 + 0.75) / 3.);
    assert!(silhouette_score(&x, &[1, 2, 3]).is_err());
    assert!(agglomerative(&x, 0, Linkage::Single).is_err());
    Ok(())
}
#[test]
fn gaussian_mixture_recovers_two_components_and_normalizes_posteriors() -> Result<()> {
    let x = [-11., -9., 9., 11.].map(|v| vec![v]);
    let g = GaussianMixture::fit(&x, 2, 7)?;
    let pred = g.predict(&x)?;
    assert_eq!(pred[0], pred[1]);
    assert_ne!(pred[0], pred[2]);
    close(g.means()[pred[2]][0], 10.);
    close(g.variances()[0][0], 1.);
    close(g.predict_proba(&[vec![0.]])?[0][0], 0.5);
    let copy: GaussianMixture = serde_json::from_value(serde_json::to_value(&g).unwrap()).unwrap();
    assert_eq!(copy.predict(&x)?, pred);
    assert!(GaussianMixture::fit(&x, 0, 7).is_err());
    let one = GaussianMixture::fit(&[vec![3.], vec![3.]], 1, 0)?;
    close(one.predict_proba(&[vec![3.]])?[0][0], 1.);
    Ok(())
}

#[test]
fn mixture_handles_overlapping_iris_classes_and_rejects_invalid_covariance() -> Result<()> {
    let d = datasets::load_iris()?;
    let m = GaussianMixture::fit(d.features(), 3, 42)?;
    let p = m.predict_proba(d.features())?;
    for r in &p {
        close(r.iter().sum(), 1.);
    }
    close(m.weights().iter().sum(), 1.);
    for j in 0..d.n_features() {
        let mean = d.features().iter().map(|r| r[j]).sum::<f64>() / d.len() as f64;
        close(
            m.weights()
                .iter()
                .zip(m.means())
                .map(|(w, r)| w * r[j])
                .sum(),
            mean,
        );
    }
    let mut raw = serde_json::to_value(m).unwrap();
    raw["variances"][0][0] = serde_json::json!(-1.);
    assert!(serde_json::from_value::<GaussianMixture>(raw).is_err());
    Ok(())
}
