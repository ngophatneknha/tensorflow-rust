// Transpose flags allow dX and dW to use the same tiled kernel as forward.
// Bias and ReLU can be applied before the only store of the result.
@group(0) @binding(0) var<storage, read> x: array<u32>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> lhs: array<f32, 256>;
var<workgroup> rhs: array<f32, 256>;

fn decode(word:u32, i:u32, kind:u32) -> f32 {
    if kind == 0u { return bitcast<f32>(word); }
    if kind == 1u { return unpack2x16float(word)[i & 1u]; }
    return bitcast<f32>((word >> ((i & 1u) * 16u)) << 16u);
}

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
            let idx = select(id.y * k + col, col * m + id.y, p[3] != 0u);
            let kind = p[7];
            lhs[cell] = decode(x[idx >> min(kind, 1u)], idx, kind);
        }
        if id.x < n && row < k {
            let idx = select(row * n + id.x, id.x * k + row, p[4] != 0u);
            let kind = p[8];
            rhs[cell] = decode(w[idx >> min(kind, 1u)], idx, kind);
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
