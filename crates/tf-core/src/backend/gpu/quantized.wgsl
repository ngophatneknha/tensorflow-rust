// Decode signed two's-complement coefficients inside the consumer.
@group(0) @binding(0) var<storage,read> words:array<u32>;
@group(0) @binding(1) var<storage,read> scales:array<f32>;
@group(0) @binding(2) var<storage,read> x:array<f32>;
@group(0) @binding(3) var<storage,read> p:array<u32>;
@group(0) @binding(4) var<storage,read_write> y:array<f32>;

fn coefficient(i:u32,j:u32)->f32{
    let bits=p[2];
    let lanes=32u/bits;
    let word=words[j*p[3]+i/lanes];
    let shift=32u-bits;
    let signed_value=bitcast<i32>(word << (shift - (i%lanes)*bits)) >> shift;
    return f32(signed_value)*scales[j];
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>){
    let i=id.x + id.y * grid.x * 128;
    if i>=p[4] { return; }
    let k=p[0];
    let n=p[1];
    if p[5]==1u {
        y[i]=coefficient(i%k,u32(x[i/k]));
    } else if p[5]==2u {
        y[i]=coefficient(i/n,i%n);
    } else {
        var sum=0.0;
        for(var r=0u;r<k;r++){
            sum+=x[(i/n)*k+r]*coefficient(r,i%n);
        }
        y[i]=sum;
    }
}
