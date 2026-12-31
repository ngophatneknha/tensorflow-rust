// Each group computes one 16 x 16 output tile for a single batch.
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read> dims: array<u32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;
var<workgroup> lhs: array<f32, 256>;
var<workgroup> rhs: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(local_invocation_id) lane: vec3<u32>) {
    let m = dims[0];
    let k = dims[1];
    let n = dims[2];
    let row = id.y;
    let a_base = dims[3 + id.z * 2];
    let b_base = dims[4 + id.z * 2];
    let cell = lane.y * 16 + lane.x;
    var sum = 0.0;
    for (var start = 0u; start < k; start += 16u) {
        lhs[cell] = 0.0;
        rhs[cell] = 0.0;
        if row < m && start + lane.x < k {
            lhs[cell] = a[a_base + row * k + start + lane.x];
        }
        if id.x < n && start + lane.y < k {
            rhs[cell] = b[b_base + (start + lane.y) * n + id.x];
        }
        workgroupBarrier();
        for (var r = 0u; r < 16u; r++) {
            sum += lhs[lane.y * 16 + r] * rhs[r * 16 + lane.x];
        }
        workgroupBarrier();
    }
    if row < m && id.x < n {
        c[(id.z * m + row) * n + id.x] = sum;
    }
}
