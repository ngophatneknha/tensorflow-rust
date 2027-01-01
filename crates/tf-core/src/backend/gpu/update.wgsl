// Fused immutable update. Read old weights and slots, write a new version.
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read> first: array<f32>;
@group(0) @binding(3) var<storage, read> second: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32>;
@group(0) @binding(5) var<storage, read_write> next: array<f32>;
@group(0) @binding(6) var<storage, read_write> m: array<f32>;
@group(0) @binding(7) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let i = id.x + id.y * grid.x * 128;
    if i >= p[0] { return; }
    let lr = bitcast<f32>(p[2]);
    let decay = bitcast<f32>(p[3]);
    let b1 = bitcast<f32>(p[4]);
    if p[1] == 0u {
        // Classical momentum SGD uses coupled L2 regularization.
        let velocity = b1 * first[i] + g[i] + decay * w[i];
        m[i] = velocity;
        next[i] = w[i] - lr * velocity;
    } else {
        let b2 = bitcast<f32>(p[5]);
        let mt = b1 * first[i] + (1.0 - b1) * g[i];
        let vt = b2 * second[i] + (1.0 - b2) * g[i] * g[i];
        m[i] = mt;
        v[i] = vt;
        let corrected = (mt / bitcast<f32>(p[6])) / (sqrt(vt / bitcast<f32>(p[7])) + bitcast<f32>(p[8]));
        next[i] = w[i] * (1.0 - lr * decay) - lr * corrected;
    }
}
