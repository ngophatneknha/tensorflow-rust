use serde::{Deserialize, Serialize};
use std::fmt;

/// Full multi-precision data types supported by TensorFlow-Rust tensors.
///
/// Mirrors `tf.DType` in TensorFlow Python.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F16,
    BF16,
    F32,
    F64,
    I32,
    I64,
    U8,
    Bool,
}

impl DType {
    /// Size of a single element in bytes.
    pub const fn size_bytes(self) -> usize {
        match self {
            DType::U8 | DType::Bool => 1,
            DType::F16 | DType::BF16 => 2,
            DType::F32 | DType::I32 => 4,
            DType::F64 | DType::I64 => 8,
        }
    }

    pub const fn is_floating(self) -> bool {
        matches!(self, DType::F16 | DType::BF16 | DType::F32 | DType::F64)
    }

    pub const fn is_integer(self) -> bool {
        matches!(self, DType::I32 | DType::I64 | DType::U8)
    }

    pub const fn name(self) -> &'static str {
        match self {
            DType::F16 => "float16",
            DType::BF16 => "bfloat16",
            DType::F32 => "float32",
            DType::F64 => "float64",
            DType::I32 => "int32",
            DType::I64 => "int64",
            DType::U8 => "uint8",
            DType::Bool => "bool",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_lowercase().as_str() {
            "f16" | "float16" | "half" => Some(DType::F16),
            "bf16" | "bfloat16" => Some(DType::BF16),
            "f32" | "float32" | "float" => Some(DType::F32),
            "f64" | "float64" | "double" => Some(DType::F64),
            "i32" | "int32" => Some(DType::I32),
            "i64" | "int64" | "int" => Some(DType::I64),
            "u8" | "uint8" => Some(DType::U8),
            "bool" => Some(DType::Bool),
            _ => None,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ---- Zero-dependency IEEE-754 float16 & bfloat16 bit conversions ----

/// Convert `f32` to `bfloat16` bits (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Convert `bfloat16` bits to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert `f32` to IEEE-754 binary16 (`float16`) bits.
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 255 {
        // Inf or NaN
        if frac == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((frac >> 13) as u16);
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00; // Overflow to Inf
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign; // Underflow to 0
        }
        // Keep every discarded bit until rounding, including subnormal ties.
        let shift = (14 - new_exp) as u32;
        return sign | round_to_even(frac | 0x0080_0000, shift);
    }

    // A rounded mantissa of 1024 carries into the exponent (possibly +inf).
    sign | (((new_exp as u16) << 10) + round_to_even(frac, 13))
}

#[inline]
fn round_to_even(bits: u32, shift: u32) -> u16 {
    let retained = bits >> shift;
    let discarded = bits & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    let round_up = discarded > half || (discarded == half && retained & 1 == 1);
    retained as u16 + u16::from(round_up)
}

/// Convert IEEE-754 binary16 (`float16`) bits to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal f16
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let f_exp = ((e + 127) as u32) << 23;
            sign | f_exp | (m << 13)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (frac << 13)
        }
    } else {
        let f_exp = (exp + 127 - 15) << 23;
        sign | f_exp | (frac << 13)
    };
    f32::from_bits(f32_bits)
}
