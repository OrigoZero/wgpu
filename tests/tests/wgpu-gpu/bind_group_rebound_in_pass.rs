//! A bind group set again inside a pass, and in a pass after the one that
//! set it before, reads what the commands ahead of it wrote.
//!
//! A pass merges a bind group's resources into its usage scope and registers
//! its memory init actions once, however often the group is set again in the
//! pass. Here one texture is written as an attachment, then read by a draw
//! through a group set, set aside for another group and set again, in passes
//! of their own: written and kept, written and kept again, written and
//! discarded. Each read lands in an attachment of its own, so a transition
//! left out of a later pass, or a discarded surface left uncleared, shows as
//! a wrong value. Done twice.

use wgpu_test::{
    apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters, TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.push(BIND_GROUP_REBOUND_IN_PASS);
}

const READ_SRC: &str = "
@group(0) @binding(0) var src: texture_2d<u32>;

@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn fs_main() -> @location(0) vec4<u32> {
    return vec4<u32>(textureLoad(src, vec2<i32>(0, 0), 0).x + 1u, 0u, 0u, 0u);
}
";

#[apply(gpu_test!)]
static BIND_GROUP_REBOUND_IN_PASS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits())
    .run_async(bind_group_rebound_in_pass);

fn texture(ctx: &TestingContext, label: &str) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn clear(
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    value: f64,
    store: wgpu::StoreOp,
) {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("attachment write"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: value,
                    g: 0.0,
                    b: 0.0,
                    a: 0.0,
                }),
                store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
}

/// Draws into `target` through `group`, then through `other`, then through
/// `group` set again, so the last draw reads what `group` names.
fn read_rebinding(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::RenderPipeline,
    target: &wgpu::TextureView,
    group: &wgpu::BindGroup,
    other: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("read rebinding"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    for bound in [group, other, group] {
        pass.set_bind_group(0, bound, &[]);
        pass.draw(0..3, 0..1);
    }
}

async fn bind_group_rebound_in_pass(ctx: TestingContext) {
    let source = texture(&ctx, "read through the group");
    let source_view = source.create_view(&wgpu::TextureViewDescriptor::default());
    let other = texture(&ctx, "read through the other group");
    let other_view = other.create_view(&wgpu::TextureViewDescriptor::default());
    const READS: usize = 3;
    let targets: Vec<wgpu::Texture> = (0..READS).map(|_| texture(&ctx, "read target")).collect();
    let target_views: Vec<wgpu::TextureView> = targets
        .iter()
        .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()))
        .collect();

    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(READ_SRC.into()),
        });
    let pipeline = ctx
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::R32Uint.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
    let group_of = |view: &wgpu::TextureView| {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            }],
        })
    };
    let group = group_of(&source_view);
    let other_group = group_of(&other_view);
    let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256 * READS as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    for round in 1..=2 {
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        clear(&mut encoder, &other_view, 100.0, wgpu::StoreOp::Store);
        // Written and kept, then read: 5 + 1.
        clear(&mut encoder, &source_view, 5.0, wgpu::StoreOp::Store);
        read_rebinding(
            &mut encoder,
            &pipeline,
            &target_views[0],
            &group,
            &other_group,
        );
        // Written and kept again, then read in a pass of its own: 7 + 1.
        clear(&mut encoder, &source_view, 7.0, wgpu::StoreOp::Store);
        read_rebinding(
            &mut encoder,
            &pipeline,
            &target_views[1],
            &group,
            &other_group,
        );
        // Written and discarded, then read: the discarded surface reads
        // cleared, 0 + 1.
        clear(&mut encoder, &source_view, 9.0, wgpu::StoreOp::Discard);
        read_rebinding(
            &mut encoder,
            &pipeline,
            &target_views[2],
            &group,
            &other_group,
        );
        for (i, target) in targets.iter().enumerate() {
            encoder.copy_texture_to_buffer(
                target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 256 * i as u64,
                        bytes_per_row: Some(256),
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
        }
        ctx.queue.submit([encoder.finish()]);

        readback.slice(..).map_async(wgpu::MapMode::Read, |_| ());
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        let values: Vec<u32> = {
            let data = readback.slice(..).get_mapped_range().unwrap();
            let words: &[u32] = bytemuck::cast_slice(&data);
            (0..READS).map(|i| words[64 * i]).collect()
        };
        readback.unmap();
        assert_eq!(
            values,
            [6, 8, 1],
            "round {round}: each read saw the write before it"
        );
    }
}
