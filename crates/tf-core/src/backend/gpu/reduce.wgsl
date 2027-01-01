// One workgroup reduces a column, or the whole input for a scalar mean.
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> p: array<u32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
var<workgroup> sums: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    var total = 0.0;
    for (var i = lane; i < p[0]; i += 128u) {
        total += x[i * p[1] + group.x];
    }
    sums[lane] = total;
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride >>= 1u) {
        if lane < stride { sums[lane] += sums[lane + stride]; }
        workgroupBarrier();
    }
    if lane == 0u { y[group.x] = sums[0] * bitcast<f32>(p[2]); }
}
