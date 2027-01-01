// The second input can be a tensor, row bias, or scalar seed.
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let i = id.x + id.y * grid.x * 128;
    if i >= p[0] { return; }
    switch p[1] {
        case 0u: { y[i] = a[i] + b[i]; }
        case 1u: { y[i] = a[i] * b[i]; }
        case 2u: { y[i] = max(0.0, a[i]); }
        case 3u: { y[i] = select(0.0, a[i], b[i] > 0.0); }
        case 4u: { y[i] = a[i] + b[i % p[2]]; }
        case 5u: { y[i] = a[i] - b[i]; }
        case 6u: { y[i] = a[i] * bitcast<f32>(p[2]); }
        case 7u: { y[i] = a[0] * bitcast<f32>(p[2]); }
        case 8u: { y[i] = bitcast<f32>(p[2]); }
        case 9u: { y[i] = a[i] / (1.0 + exp(-a[i])); }
        case 10u: {
            let s = 1.0 / (1.0 + exp(-b[i]));
            y[i] = a[i] * s * (1.0 + b[i] * (1.0 - s));
        }
        case 11u: { y[i] = a[i] * b[0]; }
        default: { y[i] = 0.0; }
    }
}
