@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> gamma:array<f32>;
@group(0) @binding(2) var<storage,read> dy:array<f32>;
@group(0) @binding(3) var<storage,read> p:array<u32>;
@group(0) @binding(4) var<storage,read_write> y:array<f32>;
@group(0) @binding(5) var<storage,read_write> partial:array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(num_workgroups) grid:vec3<u32>) {
    let row = gid.x + gid.y * grid.x * 128;
    if row >= p[0] { return; }
    let d = p[1];
    let start = row*d;
    var sq = 0.0;
    var dot = 0.0;
    for(var j=0u; j<d; j++) {
        let v = x[start+j];
        sq += v*v;
        if p[2]!=0u { dot += v*dy[start+j]*gamma[j]; }
    }
    let inv = inverseSqrt(sq/f32(d) + 1e-5);
    for(var j=0u; j<d; j++) {
        let i = start+j;
        if p[2]==0u {
            y[i] = x[i]*inv*gamma[j];
        } else {
            partial[i] = dy[i]*x[i]*inv;
            y[i] = inv*(dy[i]*gamma[j] - x[i]*inv*inv*dot/f32(d));
        }
    }
}
