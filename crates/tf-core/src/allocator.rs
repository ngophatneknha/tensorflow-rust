use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, OnceLock};

/// Runtime statistics for `BFCAllocator` (Best-Fit with Coalescing memory pool).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AllocatorStats {
    pub num_allocs: u64,
    pub pool_hits: u64,
    pub pool_misses: u64,
    pub bytes_in_use: usize,
    pub peak_bytes_in_use: usize,
    pub cached_bytes: usize,
}

const MIN_BIN_SHIFT: u32 = 8; // 256 f32s = 1 KB
const MAX_BIN_SHIFT: u32 = 24; // 16M f32s = 64 MB
const NUM_BINS: usize = (MAX_BIN_SHIFT - MIN_BIN_SHIFT + 1) as usize;
const MAX_CACHED_BYTES: usize = 256 * 1024 * 1024; // 256 MB cap

struct BfcState {
    bins: Vec<Vec<Vec<f32>>>,
    stats: AllocatorStats,
}

impl BfcState {
    fn new() -> Self {
        Self {
            bins: (0..NUM_BINS).map(|_| Vec::new()).collect(),
            stats: AllocatorStats::default(),
        }
    }

    #[inline]
    fn bin_index(cap: usize) -> Option<usize> {
        if cap < (1 << MIN_BIN_SHIFT) || cap > (1 << MAX_BIN_SHIFT) {
            return None;
        }
        let p2 = cap.next_power_of_two();
        let shift = p2.trailing_zeros();
        if shift < MIN_BIN_SHIFT || shift > MAX_BIN_SHIFT {
            return None;
        }
        Some((shift - MIN_BIN_SHIFT) as usize)
    }

    fn alloc_f32(&mut self, len: usize, zeroed: bool) -> Vec<f32> {
        let bytes = len * std::mem::size_of::<f32>();
        self.stats.num_allocs += 1;
        self.stats.bytes_in_use = self.stats.bytes_in_use.saturating_add(bytes);
        if self.stats.bytes_in_use > self.stats.peak_bytes_in_use {
            self.stats.peak_bytes_in_use = self.stats.bytes_in_use;
        }

        if let Some(start_bin) = Self::bin_index(len) {
            // Best-fit search: check exact bin first, then at most 1 larger bin
            // (mirrors TensorFlow BFCAllocator best-fit bin scan).
            let end_bin = (start_bin + 1).min(NUM_BINS - 1);
            for b in start_bin..=end_bin {
                if let Some(mut vec) = self.bins[b].pop() {
                    let cap_bytes = vec.capacity() * std::mem::size_of::<f32>();
                    self.stats.cached_bytes = self.stats.cached_bytes.saturating_sub(cap_bytes);
                    self.stats.pool_hits += 1;
                    vec.clear();
                    if zeroed {
                        vec.resize(len, 0.0);
                    } else {
                        vec.resize(len, 0.0);
                    }
                    return vec;
                }
            }
        }

        self.stats.pool_misses += 1;
        let alloc_cap = if let Some(bin) = Self::bin_index(len) {
            1usize << (MIN_BIN_SHIFT + bin as u32)
        } else {
            len
        };
        let mut vec = Vec::with_capacity(alloc_cap);
        vec.resize(len, 0.0);
        vec
    }

    fn free_f32(&mut self, mut vec: Vec<f32>) {
        let len_bytes = vec.len() * std::mem::size_of::<f32>();
        self.stats.bytes_in_use = self.stats.bytes_in_use.saturating_sub(len_bytes);

        let cap = vec.capacity();
        let cap_bytes = cap * std::mem::size_of::<f32>();
        if self.stats.cached_bytes + cap_bytes <= MAX_CACHED_BYTES {
            if let Some(bin) = Self::bin_index(cap) {
                vec.clear();
                self.bins[bin].push(vec);
                self.stats.cached_bytes += cap_bytes;
                return;
            }
        }
        // Otherwise drop vec normally to return memory to OS
        drop(vec);
    }

    fn clear_cache(&mut self) {
        for bin in &mut self.bins {
            bin.clear();
        }
        self.stats.cached_bytes = 0;
    }
}

/// Best-Fit with Coalescing memory allocator (`BFCAllocator`) inspired by TensorFlow's
/// `tensorflow/core/common_runtime/bfc_allocator.cc`.
pub struct BFCAllocator {
    state: Mutex<BfcState>,
}

impl BFCAllocator {
    fn new() -> Self {
        Self {
            state: Mutex::new(BfcState::new()),
        }
    }

    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<BFCAllocator> = OnceLock::new();
        GLOBAL.get_or_init(BFCAllocator::new)
    }

    pub fn allocate_f32(&self, len: usize) -> PooledF32 {
        let buf = self.state.lock().unwrap().alloc_f32(len, true);
        PooledF32 { buf, pooled: true }
    }

    pub fn adopt_f32(&self, vec: Vec<f32>) -> PooledF32 {
        let bytes = vec.len() * std::mem::size_of::<f32>();
        {
            let mut st = self.state.lock().unwrap();
            st.stats.bytes_in_use = st.stats.bytes_in_use.saturating_add(bytes);
            if st.stats.bytes_in_use > st.stats.peak_bytes_in_use {
                st.stats.peak_bytes_in_use = st.stats.bytes_in_use;
            }
        }
        PooledF32 {
            buf: vec,
            pooled: true,
        }
    }

    pub fn stats(&self) -> AllocatorStats {
        self.state.lock().unwrap().stats
    }

    pub fn clear_cache(&self) {
        self.state.lock().unwrap().clear_cache();
    }
}

/// RAII pooled `f32` buffer that automatically returns its capacity to `BFCAllocator` on `Drop`,
/// and supports Copy-on-Write (`Arc::make_mut`) cloning through the pool.
#[derive(Debug)]
pub struct PooledF32 {
    buf: Vec<f32>,
    pooled: bool,
}

impl PooledF32 {
    pub fn from_vec(vec: Vec<f32>) -> Self {
        BFCAllocator::global().adopt_f32(vec)
    }

    pub fn zeros(len: usize) -> Self {
        BFCAllocator::global().allocate_f32(len)
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.buf
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.buf
    }
}

impl Clone for PooledF32 {
    fn clone(&self) -> Self {
        let mut dst = BFCAllocator::global().allocate_f32(self.buf.len());
        dst.buf.copy_from_slice(&self.buf);
        dst
    }
}

impl Deref for PooledF32 {
    type Target = [f32];
    #[inline]
    fn deref(&self) -> &[f32] {
        &self.buf
    }
}

impl DerefMut for PooledF32 {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.buf
    }
}

impl Drop for PooledF32 {
    fn drop(&mut self) {
        if self.pooled {
            let vec = std::mem::take(&mut self.buf);
            BFCAllocator::global().state.lock().unwrap().free_f32(vec);
        }
    }
}
