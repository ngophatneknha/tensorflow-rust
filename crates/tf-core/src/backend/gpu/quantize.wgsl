// One scale per output channel. Consecutive input coefficients share a word.
@group(0) @binding(0) var<storage,read> w:array<f32>;
@group(0) @binding(1) var<storage,read> p:array<u32>;
@group(0) @binding(2) var<storage,read_write> words:array<u32>;
@group(0) @binding(3) var<storage,read_write> scales:array<f32>;

fn weight(i:u32,j:u32)->f32 {
    return w[select(i*p[1]+j,j*p[0]+i,p[3]!=0u)];
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>){
    let j = id.x + id.y * grid.x * 128;
    if j>=p[1] { return; }
    let bits = p[2];
    let mask = (1u<<bits)-1u;
    let bound = f32(mask>>1u);
    var peak = 0.0;
    for(var i=0u; i<p[0]; i++){ peak=max(peak,abs(weight(i,j))); }
    let scale = peak/bound;
    scales[j]=scale;
    let lanes=32u/bits;
    for(var r=0u; r<p[4]; r++){
        var word=0u;
        for(var l=0u; l<lanes; l++){
            let i=r*lanes+l;
            if i<p[0] && scale>0.0 {
                let q=i32(clamp(round(weight(i,j)/scale),-bound,bound));
                word |= (u32(q)&mask) << (bits*l);
            }
        }
        words[j*p[4]+r]=word;
    }
}
