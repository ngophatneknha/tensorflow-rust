use std::sync::Mutex;

/// Fast, deterministic, zero-dependency PRNG (SplitMix64 + Xoshiro256++)
/// used for tensor random initialization, shuffling, and dropout.
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// Create a seeded generator.
    pub fn from_seed(mut seed: u64) -> Self {
        let mut s = [0u64; 4];
        for slot in &mut s {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            *slot = z ^ (z >> 31);
        }
        Self { s }
    }

    /// Generate next uniform `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform `f32` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // 24 bits of precision for IEEE-754 f32
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }

    /// Uniform `f32` in `[low, high)`.
    #[inline]
    pub fn uniform(&mut self, low: f32, high: f32) -> f32 {
        low + self.next_f32() * (high - low)
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    #[inline]
    pub fn standard_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }

    /// Normal distribution `N(mean, std^2)`.
    #[inline]
    pub fn normal(&mut self, mean: f32, std: f32) -> f32 {
        mean + std * self.standard_normal()
    }

    /// Random usize in `0..upper`.
    #[inline]
    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    /// Fisher-Yates shuffle in place.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

static GLOBAL_RNG: Mutex<Option<Rng>> = Mutex::new(None);

/// Set the global random seed (like `tf.random.set_seed`).
pub fn set_global_seed(seed: u64) {
    let mut guard = GLOBAL_RNG.lock().unwrap();
    *guard = Some(Rng::from_seed(seed));
}

/// Access the global RNG (lazily initialized with a fixed default seed for reproducibility
/// or system-time seed if desired).
pub fn with_global_rng<F, R>(f: F) -> R
where
    F: FnOnce(&mut Rng) -> R,
{
    let mut guard = GLOBAL_RNG.lock().unwrap();
    let rng = guard.get_or_insert_with(|| {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x5eed_cafe_1234_5678);
        Rng::from_seed(nanos)
    });
    f(rng)
}
