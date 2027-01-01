@group(0) @binding(0) var<storage,read> x: array<u32>;
@group(0) @binding(1) var<storage,read> p: array<u32>;
@group(0) @binding(2) var<storage,read_write> y: array<u32>;

// Round to nearest, ties to even. Preserve NaNs whose payload would truncate.
fn bf16(v:u32) -> u32 {
    if (v & 0x7fffffffu) > 0x7f800000u { return (v >> 16u) | 64u; }
    return (v + 32767u + ((v >> 16u) & 1u)) >> 16u;
}

// Native pack2x16float may truncate halfway values on DX12. Use integer
// rounding for consistent subnormals, exponent carries and overflow.
fn fp16(v:u32) -> u32 {
    let sign = (v >> 16u) & 0x8000u;
    let e = (v >> 23u) & 255u;
    let fraction = v & 0x7fffffu;
    if e == 255u && fraction != 0u { return sign | 0x7e00u | (fraction >> 13u); }
    if e > 142u { return sign | 0x7c00u; }
    if e < 102u { return sign; }
    var shift = 13u;
    var significand = fraction;
    var base = 0u;
    if e < 113u {
        shift = 126u - e;
        significand |= 0x800000u;
    } else {
        base = (e - 112u) << 10u;
    }
    let bias = (1u << (shift - 1u)) - 1u + ((significand >> shift) & 1u);
    return sign | (base + ((significand + bias) >> shift));
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>, @builtin(num_workgroups) grid:vec3<u32>) {
    let i = id.x + id.y * grid.x * 128;
    let j = 2u * i;
    if j >= p[0] { return; }
    if p[2] == 0u {
        let a = x[j];
        var b = 0u;
        if j+1u < p[0] { b = x[j+1u]; }
        if p[1] == 1u {
            y[i] = fp16(a) | (fp16(b) << 16u);
        } else {
            y[i] = bf16(a) | (bf16(b) << 16u);
        }
    } else {
        let v = x[i];
        var pair = vec2(v << 16u, v & 0xffff0000u);
        if p[1] == 1u { pair = bitcast<vec2<u32>>(unpack2x16float(v)); }
        y[j] = pair.x;
        if j+1u < p[0] { y[j+1u] = pair.y; }
    }
}
