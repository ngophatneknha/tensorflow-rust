use super::*;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub limit_bytes: u64,
    pub cached_bytes: u64,
    /// Logical bytes leased to live tensors, counting shared buffers once.
    pub live_bytes: u64,
    pub peak_live_bytes: u64,
    pub allocations: u64,
    pub reuses: u64,
}

#[derive(Default)]
pub(super) struct Pool {
    free: HashMap<u64, Vec<Buffer>>,
    stats: PoolStats,
}

// All uses, including clears, are encoded on the same ordered stream. The
// last view can return a buffer before submission without a device wait.
pub(super) struct Lease {
    pub(super) raw: Buffer,
    owner: std::sync::Weak<Context>,
}
impl Drop for Lease {
    fn drop(&mut self) {
        let Some(owner) = self.owner.upgrade() else {
            return;
        };
        let mut pool = owner.pool.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = self.raw.size();
        pool.stats.live_bytes -= bytes;
        if bytes <= pool.stats.limit_bytes - pool.stats.cached_bytes {
            pool.free.entry(bytes).or_default().push(self.raw.clone());
            pool.stats.cached_bytes += bytes;
        }
    }
}

impl Pool {
    pub(super) fn new(limit_bytes: u64) -> Self {
        Self {
            stats: PoolStats {
                limit_bytes,
                ..Default::default()
            },
            ..Default::default()
        }
    }
    pub(super) fn take(&mut self, bytes: u64) -> Option<Buffer> {
        let buffers = self.free.get_mut(&bytes)?;
        let buffer = buffers.pop()?;
        if buffers.is_empty() {
            self.free.remove(&bytes);
        }
        self.stats.reuses += 1;
        self.stats.cached_bytes -= bytes;
        Some(buffer)
    }
}
impl GpuSession {
    pub(super) fn pool(&self) -> std::sync::MutexGuard<'_, Pool> {
        self.0.pool.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub(super) fn lease(&self, raw: Buffer, fresh: bool) -> Arc<Lease> {
        {
            let stats = &mut self.pool().stats;
            if fresh {
                stats.allocations += 1;
            }
            stats.live_bytes += raw.size();
            stats.peak_live_bytes = stats.peak_live_bytes.max(stats.live_bytes);
        }
        Arc::new(Lease {
            raw,
            owner: Arc::downgrade(&self.0),
        })
    }
    /// Counts tensor buffers only. Staging and descriptors are separate.
    pub fn pool_stats(&self) -> PoolStats {
        self.pool().stats
    }
    pub fn reset_peak_live_bytes(&self) {
        let stats = &mut self.pool().stats;
        stats.peak_live_bytes = stats.live_bytes;
    }
    pub fn trim_pool(&self) {
        let mut pool = self.pool();
        pool.free.clear();
        pool.stats.cached_bytes = 0;
    }
}
