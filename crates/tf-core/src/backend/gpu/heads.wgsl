// Permute [B*T,H*D] <-> [B,H,T,D]. The adjoint uses the inverse angle.
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> p:array<u32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;

// Native trigonometry can drift even at position zero on some adapters.
// Reduce to [-pi/4,pi/4] before evaluating sine and cosine together.
fn sincos(angle:f32) -> vec2<f32> {
    let q = round(angle * 0.6366197723675814);
    let r = (angle - q * 1.5703125) - q * 0.00048382679489661923;
    let z = r*r;
    let s = r * (1.0 + z*(-1.0/6.0 + z*(1.0/120.0 + z*(-1.0/5040.0 + z/362880.0))));
    let c = 1.0 + z*(-1.0/2.0 + z*(1.0/24.0 + z*(-1.0/720.0 + z/40320.0)));
    switch (i32(q) & 3) {
        case 0: { return vec2(s,c); }
        case 1: { return vec2(c,-s); }
        case 2: { return vec2(-s,-c); }
        default: { return vec2(-c,s); }
    }
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(num_workgroups) grid:vec3<u32>) {
    let i = 2u*(gid.x + gid.y * grid.x * 128);
    if i>=p[0] { return; }
    let d = p[1];
    let t = p[2];
    let h = p[3];
    let pos = (i/d)%t;
    let head = (i/d/t)%h;
    let batch = i/d/t/h;
    let flat = ((batch*t+pos)*h+head)*d + i%d;
    let merge = p[4]!=0u;
    let src = select(flat,i,merge);
    let dst = select(i,flat,merge);
    var pair = vec2(x[src],x[src+1u]);
    if p[5]!=0u {
        let angle = select(1.0,-1.0,merge)*f32(pos+p[6])*pow(10000.0,-f32(i%d)/f32(d));
        let sc = sincos(angle);
        pair = pair*sc.y + vec2(-pair.y,pair.x)*sc.x;
    }
    y[dst] = pair.x;
    y[dst+1u] = pair.y;
}
