// 8 queries x 8 keys per workgroup tile. D <= 128. Each lane owns
// one score and up to 16 channels of the output for its query.
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> dims: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
var<workgroup> keys: array<f32, 1024>;
var<workgroup> values: array<f32, 1024>;
var<workgroup> scores: array<f32, 64>;
var<workgroup> rescale: array<f32, 8>;
var<workgroup> norm: array<f32, 8>;

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) lane: vec3<u32>) {
    let rows = dims[0];
    let count = dims[1];
    let d = dims[2];
    let causal = dims[3] == 1u;
    let row = group.x * 8 + lane.y;
    let base = (group.y * rows + row) * d;
    let kv = group.y * dims[4] * d;
    let end = select(count, min(count, count - rows + group.x * 8 + 8), causal);
    let visible = select(count, count - rows + row + 1, causal);
    let cell = lane.y * 8 + lane.x;
    var acc: array<f32,16>;
    var peak = -3.402823e38;
    var mass = 0.0;
    for (var start = 0u; start < end; start += 8u) {
        for (var a = cell; a < 8 * d; a += 64u) {
            let src = kv + start * d + a;
            if start + a / d < count {
                keys[a] = k[src];
                values[a] = v[src];
            } else {
                keys[a] = 0.0;
                values[a] = 0.0;
            }
        }
        workgroupBarrier();
        var score = 0.0;
        if row < rows && start + lane.x < visible {
            for (var a = 0u; a < d; a++) {
                score += q[base + a] * keys[lane.x * d + a];
            }
        }
        scores[cell] = score * inverseSqrt(f32(d));
        workgroupBarrier();
        if lane.x == 0u {
            let old = peak;
            let first = lane.y * 8;
            for (var r = 0u; r < 8u; r++) {
                if start + r < visible {
                    peak = max(peak, scores[first + r]);
                }
            }
            let adjust = exp(old - peak);
            rescale[lane.y] = adjust;
            mass *= adjust;
            for (var r = 0u; r < 8u; r++) {
                var p = 0.0;
                if start + r < visible {
                    p = exp(scores[first + r] - peak);
                }
                scores[first + r] = p;
                mass += p;
            }
            norm[lane.y] = mass;
        }
        workgroupBarrier();
        for (var a = lane.x; a < d; a += 8u) {
            var z = acc[a / 8] * rescale[lane.y];
            for (var r = 0u; r < 8u; r++) {
                z += scores[lane.y * 8 + r] * values[r * d + a];
            }
            acc[a / 8] = z;
        }
        workgroupBarrier();
    }
    if row < rows {
        for (var a = lane.x; a < d; a += 8u) {
            out[base + a] = acc[a / 8] / norm[lane.y];
        }
    }
}
