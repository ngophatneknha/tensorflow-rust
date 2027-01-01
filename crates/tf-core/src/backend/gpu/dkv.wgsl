// Assign each key to one writer. No float atomics or quadratic scratch.
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> dy: array<f32>;
@group(0) @binding(4) var<storage, read> stats: array<f32>;
@group(0) @binding(5) var<storage, read> p: array<u32>;
@group(0) @binding(6) var<storage, read_write> dk: array<f32>;
@group(0) @binding(7) var<storage, read_write> dv: array<f32>;

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let rows = p[0];
    let cols = p[1];
    let d = p[2];
    if id.x >= cols { return; }
    let b = (id.y * cols + id.x) * d;
    let scale = inverseSqrt(f32(d));
    var gk: array<f32,128>;
    var gv: array<f32,128>;
    for (var r = 0u; r < rows; r++) {
        if p[3] == 1u && id.x > cols - rows + r { continue; }
        let i = id.y * rows + r;
        let a = i * d;
        var s = 0.0;
        var dp = 0.0;
        for (var z = 0u; z < d; z++) {
            s += q[a + z] * k[b + z];
            dp += dy[a + z] * v[b + z];
        }
        let prob = exp(s * scale - stats[3 * i]) / stats[3 * i + 1];
        let ds = prob * (dp - stats[3 * i + 2]) * scale;
        for (var z = 0u; z < d; z++) {
            gk[z] += ds * q[a + z];
            gv[z] += prob * dy[a + z];
        }
    }
    for (var z = 0u; z < d; z++) {
        dk[b + z] = gk[z];
        dv[b + z] = gv[z];
    }
}
