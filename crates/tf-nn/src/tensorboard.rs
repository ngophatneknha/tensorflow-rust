//! Minimal TensorBoard scalar event writer. Each event is a protobuf message
//! framed as a TFRecord, with separate masked CRC32C checksums for length and data.
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use tf_core::{Result, TfError};

static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

fn io_error(err: std::io::Error) -> TfError {
    TfError::SerializationError(format!("TensorBoard: {err}"))
}

fn now() -> std::time::Duration {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
}

fn crc32c(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0x82f63b78 & mask);
        }
    }
    !crc
}

fn checksum(bytes: &[u8]) -> [u8; 4] {
    crc32c(bytes)
        .rotate_right(15)
        .wrapping_add(0xa282ead8)
        .to_le_bytes()
}

fn varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 128 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn bytes_field(out: &mut Vec<u8>, field: u8, data: &[u8]) {
    out.push((field << 3) | 2);
    varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

fn event(step: u64) -> Vec<u8> {
    let mut out = vec![0x09]; // Event.wall_time (fixed64)
    out.extend_from_slice(&now().as_secs_f64().to_le_bytes());
    out.push(0x10); // Event.step (int64)
    varint(&mut out, step);
    out
}

/// A single event file. Call `flush` to make recent scalars visible to readers.
pub struct SummaryWriter {
    file: BufWriter<File>,
    path: PathBuf,
}

impl SummaryWriter {
    pub fn new(dir: impl AsRef<Path>) -> Result<Self> {
        fs::create_dir_all(&dir).map_err(io_error)?;
        let path = dir.as_ref().join(format!(
            "events.out.tfevents.{}.{}.{}",
            now().as_nanos(),
            std::process::id(),
            NEXT_FILE.fetch_add(1, Ordering::Relaxed)
        ));
        let mut writer = Self {
            file: BufWriter::new(File::create_new(&path).map_err(io_error)?),
            path,
        };
        let mut version = event(0);
        bytes_field(&mut version, 3, b"brain.Event:2");
        writer.record(&version)?;
        Ok(writer)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn record(&mut self, data: &[u8]) -> Result<()> {
        let length = (data.len() as u64).to_le_bytes();
        for part in [length.as_slice(), &checksum(&length), data, &checksum(data)] {
            self.file.write_all(part).map_err(io_error)?;
        }
        Ok(())
    }

    pub fn scalar(&mut self, tag: &str, value: f32, step: u64) -> Result<()> {
        if tag.is_empty() || step > i64::MAX as u64 {
            return Err(TfError::InvalidArgument(
                "expected nonempty tag and nonnegative int64 step".into(),
            ));
        }
        let mut entry = Vec::new();
        bytes_field(&mut entry, 1, tag.as_bytes());
        entry.push(0x15); // Summary.Value.simple_value (fixed32)
        entry.extend_from_slice(&value.to_le_bytes());
        let mut summary = Vec::new();
        bytes_field(&mut summary, 1, &entry);
        let mut record = event(step);
        bytes_field(&mut record, 5, &summary);
        self.record(&record)
    }

    pub fn flush(&mut self) -> Result<()> {
        self.file.flush().map_err(io_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_and_multibyte_fields() {
        assert_eq!(crc32c(b"123456789"), 0xe3069283);
        let mut out = Vec::new();
        varint(&mut out, 300);
        assert_eq!(out, [0xac, 0x02]);
        assert_eq!(checksum(&[]), 0xa282ead8u32.to_le_bytes());
    }
}
