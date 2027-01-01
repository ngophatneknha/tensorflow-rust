// One writer per element for gather/scatter, one writer per row for loss.
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> ids: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read_write> grad: array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(num_workgroups) grid:vec3<u32>) {
    let i = gid.x + gid.y * grid.x * 128;
    if i >= p[0] { return; }
    let d = p[2];
    if p[1] == 0u {
        y[i] = x[u32(ids[i/d])*d + i%d];
    } else if p[1] == 1u {
        // Deterministic even when the same token appears multiple times.
        var sum = 0.0;
        for(var r=0u; r<p[3]; r++) {
            if u32(ids[r]) == i/d { sum += x[r*d + i%d]; }
        }
        y[i] = sum;
    } else {
        let offset = i*d;
        let label = u32(ids[i]);
        if label == p[4] {
            y[i] = 0.0;
            for(var j=0u; j<d; j++) { grad[offset+j] = 0.0; }
            return;
        }
        var high = x[offset];
        for(var j=1u; j<d; j++) { high = max(high, x[offset+j]); }
        var total = 0.0;
        for(var j=0u; j<d; j++) { total += exp(x[offset+j]-high); }
        y[i] = (high-x[offset+label]) + log(total);
        for(var j=0u; j<d; j++) {
            let prob = exp(x[offset+j]-high) / total;
            grad[offset+j] = (prob - select(0.0,1.0,j==label)) / f32(p[5]);
        }
    }
}
