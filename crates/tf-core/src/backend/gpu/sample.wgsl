// A single workgroup owns the whole (small BPE) vocabulary. Candidates
// are ordered by descending logit and then ascending ID, including ties.
@group(0) @binding(0) var<storage,read> logits:array<f32>;
@group(0) @binding(1) var<storage,read> transitions:array<f32>;
@group(0) @binding(2) var<storage,read> p:array<u32>;
@group(0) @binding(3) var<storage,read_write> history:array<f32>;
@group(0) @binding(4) var<storage,read_write> next_id:array<f32>;
var<workgroup> ids:array<u32,1024>;
var<workgroup> scores:array<f32,1024>;
var<workgroup> invalid:atomic<u32>;

fn better(i:u32,j:u32)->bool {
    if ids[i]==1024u { return false; }
    if ids[j]==1024u { return true; }
    return scores[i]>scores[j] || (scores[i]==scores[j] && ids[i]<ids[j]);
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane:u32){
    let n=p[0];
    let step=p[1];
    let budget=p[2];
    let eos=p[3];
    let temp=bitcast<f32>(p[4]);
    let top_p=bitcast<f32>(p[6]);
    let state=u32(history[budget]);
    var finished=false;
    if step>0u { finished = history[step-1u]==f32(eos) || history[step-1u]<0.0; }
    for(var part=0u;part<8u;part++){
        let i=lane+128u*part;
        ids[i]=1024u;
        scores[i]=0.0;
        if i<n {
            let score=logits[p[8]+i];
            let code=transitions[state*n+i];
            if (bitcast<u32>(score)&0x7f800000u)==0x7f800000u { atomicStore(&invalid,1u); }
            if code>=0.0 && u32(code)%4u<budget-step {
                ids[i]=i;
                scores[i]=score;
            }
        }
    }
    workgroupBarrier();
    // Greedy decoding only needs a reduction. Stochastic decoding uses a
    // bitonic sort followed by normalization over the retained prefix.
    if GREEDY {
        for(var stride=512u; stride>0u; stride/=2u){
            for(var part=0u;part<4u;part++){
                let i=lane+128u*part;
                if i<stride && better(i+stride,i){ids[i]=ids[i+stride]; scores[i]=scores[i+stride];}
            }
            workgroupBarrier();
        }
    } else {
        for(var size=2u;size<=1024u;size*=2u){
            for(var stride=size/2u;stride>0u;stride/=2u){
                for(var part=0u;part<8u;part++){
                    let i=lane+128u*part;
                    let j=i^stride;
                    if j>i {
                        if select(better(i,j),better(j,i),(i&size)==0u){
                            let a=ids[i]; let b=scores[i];
                            ids[i]=ids[j]; scores[i]=scores[j];
                            ids[j]=a; scores[j]=b;
                        }
                    }
                }
                workgroupBarrier();
            }
        }
    }
    storageBarrier();
    if lane==0u {
        next_id[0]=f32(eos);
        history[step]=f32(eos);
        if finished { return; }
        if ids[0]==1024u || atomicLoad(&invalid)!=0u {history[step]=-1.0; return;}
        var token=ids[0];
        if temp>0.0 {
            let peak=scores[0];
            var mass=0.0;
            var count=0u;
            for(var j=0u;j<p[5];j++){
                if ids[j]==1024u { break; }
                scores[j]=exp((scores[j]-peak)/temp);
                mass+=scores[j];
                count++;
            }
            let cutoff=top_p*mass;
            var prefix=0.0;
            for(var j=0u;j<count;j++){
                prefix+=scores[j];
                if prefix>=cutoff { count=j+1u; break; }
            }
            var draw=bitcast<f32>(p[7])*prefix;
            for(var j=0u;j<count;j++){
                token=ids[j];
                if draw<scores[j] { break; }
                draw-=scores[j];
            }
        }
        history[step]=f32(token);
        next_id[0]=f32(token);
        history[budget]=f32(u32(transitions[state*n+token])/4u);
    }
}
