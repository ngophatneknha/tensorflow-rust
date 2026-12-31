//! Local timing probe. Cargo profile, CPU load and available cores affect results.
use std::{
    hint::black_box,
    time::{Duration, Instant},
};
use tf_ml::{preprocessing::StandardScaler, Row};
fn median(mut run: impl FnMut() -> Vec<Row>) -> Duration {
    black_box(run());
    let mut timings = [Duration::ZERO; 11];
    for t in &mut timings {
        let start = Instant::now();
        let out = black_box(run());
        *t = start.elapsed();
        drop(out);
    }
    timings.sort();
    timings[5]
}

fn main() -> tf_ml::Result<()> {
    let rows = (0..8192)
        .map(|i| {
            (0..129)
                .map(|j| ((i * 17 + j * 13) % 997) as f64)
                .collect::<Row>()
        })
        .collect::<Vec<_>>();
    let s = StandardScaler::fit(&rows)?;
    let reference = || {
        rows.iter()
            .map(|r| {
                r.iter()
                    .enumerate()
                    .map(|(i, v)| (v - s.mean()[i]) / s.scale()[i])
                    .collect::<Row>()
            })
            .collect::<Vec<_>>()
    };
    let expected = reference();
    println!(
        "8192 x 129, median of 11 runs, scalar reference without validation {:?}",
        median(reference)
    );
    for threads in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let run = || pool.install(|| s.transform(black_box(&rows)).unwrap());
        assert_eq!(run(), expected);
        println!("validated scaler, {threads} thread(s) {:?}", median(run));
    }
    Ok(())
}
