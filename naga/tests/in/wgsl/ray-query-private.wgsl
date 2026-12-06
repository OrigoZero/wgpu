// A ray query in the private address space: one query per invocation that
// every function of the module traces through. Two helpers and the entry
// point use the same query, so the module declares one ray query.

enable wgpu_ray_query;

var<private> rq: ray_query;

@group(0) @binding(0)
var acc_struct: acceleration_structure;

struct Output {
    visible: u32,
    t: f32,
}

@group(0) @binding(1)
var<storage, read_write> output: Output;

fn trace_closest(pos: vec3<f32>, dir: vec3<f32>) -> RayIntersection {
    rayQueryInitialize(&rq, acc_struct, RayDesc(0u, 0xFFu, 0.1, 100.0, pos, dir));
    while (rayQueryProceed(&rq)) {
        let candidate = rayQueryGetCandidateIntersection(&rq);
        if (candidate.kind == 1u) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    return rayQueryGetCommittedIntersection(&rq);
}

fn trace_any(pos: vec3<f32>, dir: vec3<f32>) -> bool {
    rayQueryInitialize(&rq, acc_struct, RayDesc(4u, 0xFFu, 0.1, 100.0, pos, dir));
    while (rayQueryProceed(&rq)) {}
    return rayQueryGetCommittedIntersection(&rq).kind != 0u;
}

@compute @workgroup_size(1)
fn main() {
    let pos = vec3<f32>(0.0);
    let dir = vec3<f32>(0.0, 1.0, 0.0);
    let hit = trace_closest(pos, dir);
    let shadowed = trace_any(pos + dir * hit.t, vec3<f32>(0.0, 0.0, 1.0));

    rayQueryInitialize(&rq, acc_struct, RayDesc(0u, 0xFFu, 0.1, 100.0, pos, -dir));
    let candidate = rayQueryGetCandidateIntersection(&rq);
    if (candidate.kind == 3u) {
        rayQueryGenerateIntersection(&rq, 10.0);
    } else {
        rayQueryTerminate(&rq);
    }

    output.visible = u32(!shadowed);
    output.t = hit.t;
}
