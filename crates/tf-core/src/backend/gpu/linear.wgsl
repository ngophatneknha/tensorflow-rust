// Transpose flags allow dX and dW to use the same tiled kernel as forward.
// Bias and ReLU can be applied before the only store of the result.
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> lhs: array<f32, 256>;
var<workgroup> rhs: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) lane: vec3<u32>) {
    let m = p[0];
    let k = p[1];
    let n = p[2];
    let cell = lane.y * 16 + lane.x;
    var sum = 0.0;
    for (var start = 0u; start < k; start += 16u) {
        lhs[cell] = 0.0;
        rhs[cell] = 0.0;
        let col = start + lane.x;
        let row = start + lane.y;
        if id.y < m && col < k {
            lhs[cell] = x[select(id.y * k + col, col * m + id.y, p[3] != 0u)];
        }
        if id.x < n && row < k {
            rhs[cell] = w[select(row * n + id.x, id.x * k + row, p[4] != 0u)];
        }
        workgroupBarrier();
        for (var r = 0u; r < 16u; r++) {
            sum += lhs[lane.y * 16 + r] * rhs[r * 16 + lane.x];
        }
        workgroupBarrier();
    }
    if id.y < m && id.x < n {
        if p[5] != 0u { sum += bias[id.x]; }
        if p[6] != 0u { sum = max(0.0, sum); }
        y[id.y * n + id.x] = sum;
    }
}
