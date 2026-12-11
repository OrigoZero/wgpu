// Mesh entry points whose outputs the SPIR-V backend writes where they go,
// without staging them in workgroup memory, and one it stages: workgroup
// memory is not zero-initialized here.
enable wgpu_mesh_shader;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
}
struct PrimitiveOutput {
    @builtin(triangle_indices) indices: vec3<u32>,
    @builtin(cull_primitive) cull: bool,
    @per_primitive @location(1) @interpolate(flat) id: u32,
}
struct MeshOutput {
    @builtin(vertices) vertices: array<VertexOutput, 64>,
    @builtin(primitives) primitives: array<PrimitiveOutput, 32>,
    @builtin(vertex_count) vertex_count: u32,
    @builtin(primitive_count) primitive_count: u32,
}

var<workgroup> mesh_output: MeshOutput;
var<workgroup> scratch: array<f32, 4>;

fn grid_vertex(v: u32) -> vec4<f32> {
    return vec4(f32(v % 8u), f32(v / 8u), 0.0, 1.0);
}

// The counts are stored by one invocation in a statement before the first
// vertex store, the vertices and primitives member by member in loops over
// the workgroup's invocations: written directly. The position's y is
// flipped as the stage's output takes it.
@mesh(mesh_output)
@workgroup_size(16)
fn ms_direct(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let vertices = min(group.x + 3u, 64u);
    let primitives = vertices - 2u;
    scratch[lane % 4u] = 1.0;
    if lane == 0u {
        mesh_output.vertex_count = vertices;
        mesh_output.primitive_count = primitives;
    }
    for (var v = lane; v < vertices; v += 16u) {
        mesh_output.vertices[v].position = grid_vertex(v);
        mesh_output.vertices[v].color = vec4(1.0, 0.5, 0.25, 1.0);
    }
    for (var t = lane; t < primitives; t += 16u) {
        mesh_output.primitives[t].indices = vec3(t, t + 1u, t + 2u);
        mesh_output.primitives[t].cull = false;
        mesh_output.primitives[t].id = group.x * 32u + t;
    }
}

// Reads a count back, so its outputs are staged and copied as ever.
@mesh(mesh_output)
@workgroup_size(16)
fn ms_staged(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u {
        mesh_output.vertex_count = 3u;
        mesh_output.primitive_count = 1u;
    }
    workgroupBarrier();
    if lane < mesh_output.vertex_count {
        mesh_output.vertices[lane].position = grid_vertex(lane);
        mesh_output.vertices[lane].color = vec4(1.0);
    }
    if lane == 0u {
        mesh_output.primitives[0].indices = vec3(0u, 1u, 2u);
        mesh_output.primitives[0].cull = false;
        mesh_output.primitives[0].id = 7u;
    }
}

@fragment
fn fs_main(vertex: VertexOutput, @per_primitive @location(1) @interpolate(flat) id: u32) -> @location(0) vec4<f32> {
    return vertex.color * f32(id);
}
