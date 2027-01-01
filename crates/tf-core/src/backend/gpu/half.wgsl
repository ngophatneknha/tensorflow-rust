enable f16;

// Packed binary16 storage, native half products, f32 partial sums.
@group(0) @binding(0) var<storage, read> x: array<u32>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> lhs: array<f16, 256>;
var<workgroup> rhs: array<f16, 256>;

// Widen the rounded half word explicitly. A plain f32 conversion or
// unpack2x16float can be folded into a wider multiply by some drivers.
fn widen(bits:u32) -> f32 {
    let sign=(bits & 0x8000u)<<16u;
    let e=(bits>>10u)&31u;
    let m=bits&1023u;
    if e==0u { return bitcast<f32>(sign | bitcast<u32>(f32(m)*0.000000059604644775390625)); }
    let exponent=select(e+112u,255u,e==31u);
    return bitcast<f32>(sign | (exponent<<23u) | (m<<13u));
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) lane: vec3<u32>) {
    let m = p[0];
    let k = p[1];
    let n = p[2];
    let cell = lane.y * 16 + lane.x;
    var sum = 0.0f;
    for (var start = 0u; start < k; start += 16u) {
        lhs[cell] = 0.0h;
        rhs[cell] = 0.0h;
        let col = start + lane.x;
        let row = start + lane.y;
        if id.y < m && col < k {
            let i = select(id.y*k+col, col*m+id.y, p[3]!=0u);
            lhs[cell] = bitcast<vec2<f16>>(x[i/2u])[i%2u];
        }
        if id.x < n && row < k {
            let i = select(row*n+id.x, id.x*k+row, p[4]!=0u);
            rhs[cell] = bitcast<vec2<f16>>(w[i/2u])[i%2u];
        }
        workgroupBarrier();
        // Observe the half bits before widening. A scalar conversion alone
        // can be contracted into a full-precision multiply-add by the driver.
        for (var r = 0u; r < 16u; r+=2u) {
            let a = lane.y*16u+r;
            let b = r*16u+lane.x;
            let product = vec2<f16>(lhs[a],lhs[a+1u]) * vec2<f16>(rhs[b],rhs[b+16u]);
            let bits = bitcast<u32>(product);
            sum += widen(bits);
            sum += widen(bits >> 16u);
        }
        workgroupBarrier();
    }
    if id.y < m && id.x < n {
        if p[5] != 0u { sum += bias[id.x]; }
        if p[6] != 0u { sum = max(0.0, sum); }
        y[id.y*n+id.x] = sum;
    }
}
