// One invocation owns a query. Recompute the normalizer and dQ,
// saving only three scalars per row for the dK/dV pass.
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> y: array<f32>;
@group(0) @binding(4) var<storage, read> dy: array<f32>;
@group(0) @binding(5) var<storage, read> p: array<u32>;
@group(0) @binding(6) var<storage, read_write> dq: array<f32>;
@group(0) @binding(7) var<storage, read_write> stats: array<f32>;

fn score(a: u32, b: u32, d: u32) -> f32 {
    var s = 0.0;
    for (var z = 0u; z < d; z++) { s += q[a + z] * k[b + z]; }
    return s * inverseSqrt(f32(d));
}
@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let rows = p[0];
    let cols = p[1];
    let d = p[2];
    if id.x >= rows { return; }
    let i = id.y * rows + id.x;
    let a = i * d;
    let end = select(cols, cols - rows + id.x + 1, p[3] == 1u);
    var delta = 0.0;
    for (var z = 0u; z < d; z++) { delta += dy[a + z] * y[a + z]; }
    var peak = -3.402823e38;
    var mass = 0.0;
    for (var j = 0u; j < end; j++) {
        let s = score(a, (id.y * cols + j) * d, d);
        let updated = max(peak, s);
        mass = mass * exp(peak - updated) + exp(s - updated);
        peak = updated;
    }
    stats[3 * i] = peak;
    stats[3 * i + 1] = mass;
    stats[3 * i + 2] = delta;
    var acc: array<f32,128>;
    for (var j = 0u; j < end; j++) {
        let b = (id.y * cols + j) * d;
        let prob = exp(score(a, b, d) - peak) / mass;
        var dp = 0.0;
        for (var z = 0u; z < d; z++) { dp += dy[a + z] * v[b + z]; }
        let ds = prob * (dp - delta) * inverseSqrt(f32(d));
        for (var z = 0u; z < d; z++) { acc[z] += ds * k[b + z]; }
    }
    for (var z = 0u; z < d; z++) { dq[a + z] = acc[z]; }
}
