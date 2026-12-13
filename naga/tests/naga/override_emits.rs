//! `process_overrides` re-evaluates every function's expressions, and an
//! expression can fold to one already in the arena: an `AccessIndex` of a
//! constant vector folds to the literal the vector was composed from. Every
//! `Emit` still covers what its run of expressions became, so each runtime
//! expression the function uses stays emitted and the SPIR-V writer has it
//! cached where it is used.

use hashbrown::HashMap;
use naga::{back::spv, valid, ShaderStage};

/// A fragment entry point whose `let` of a constant vector is indexed into
/// runtime arithmetic, in a module that holds an override the function reads.
const SOURCE: &str = "
override O: bool = false;
struct M { scale: f32 }
@group(0) @binding(0) var<uniform> material: M;
@fragment
fn fs(@location(0) n: vec3<f32>) -> @location(0) vec4<f32> {
    let detail = vec3<f32>(0.0, 0.0, 1.0);
    var v = normalize(vec3<f32>(n.x + detail.x * material.scale, n.y, n.z + detail.y * material.scale));
    if O { v = v * 2.0; }
    return vec4<f32>(v, 1.0);
}
";

#[test]
fn a_folded_run_keeps_its_runtime_expressions_emitted() {
    let module = naga::front::wgsl::parse_str(SOURCE).expect("module should parse");
    let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
        .validate(&module)
        .expect("module should validate");

    let (processed, processed_info) = naga::back::pipeline_constants::process_overrides(
        &module,
        &info,
        Some((ShaderStage::Fragment, "fs")),
        &HashMap::new(),
    )
    .expect("overrides should process");

    // The processed module is still a valid module: every expression a
    // statement uses is emitted before it.
    valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
        .validate(&processed)
        .expect("the processed module should validate");

    let options = spv::Options::default();
    let pipeline = spv::PipelineOptions {
        shader_stage: ShaderStage::Fragment,
        entry_point: "fs".to_string(),
    };
    spv::write_vec(&processed, &processed_info, &options, Some(&pipeline))
        .expect("the processed module should write as SPIR-V");
}
