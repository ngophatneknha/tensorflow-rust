use serde::{Deserialize, Serialize};
use std::fmt;

/// Execution device for tensors and operations.
///
/// Storage is host-backed. The optional WGPU feature routes explicitly
/// selected matrix products and attention forward passes to an adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Device {
    #[default]
    Cpu,
    Gpu(usize),
}

impl Device {
    pub const fn is_cpu(self) -> bool {
        matches!(self, Device::Cpu)
    }

    pub const fn is_gpu(self) -> bool {
        matches!(self, Device::Gpu(_))
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Device::Cpu => write!(f, "/CPU:0"),
            Device::Gpu(id) => write!(f, "/GPU:{id}"),
        }
    }
}
