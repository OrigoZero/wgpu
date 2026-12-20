use wgpu::util::DeviceExt;
use wgpu_test::{
    apply, gpu_test, image::ReadbackBuffers, GpuTestConfiguration, GpuTestInitializer,
    TestParameters, TestingContext,
};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.extend([
        MESH_PIPELINE_BASIC_MESH,
        MESH_PIPELINE_BASIC_TASK_MESH,
        MESH_PIPELINE_BASIC_MESH_FRAG,
        MESH_PIPELINE_BASIC_TASK_MESH_FRAG,
        MESH_DRAW,
        MESH_DRAW_NO_TASK,
        MESH_DRAW_DIVERGENT,
        MESH_DRAW_INDIRECT,
        MESH_MULTI_DRAW_INDIRECT,
        MESH_MULTI_DRAW_INDIRECT_COLOR_READBACK,
        MESH_MULTI_DRAW_INDIRECT_COUNT,
        MESH_PIPELINE_BASIC_MESH_NO_DRAW,
        MESH_PIPELINE_BASIC_TASK_MESH_FRAG_NO_DRAW,
        MESH_SHADER_HINTS,
        MESH_PIPELINE_ASYNC,
        MESH_SHADER_QUERIES,
        MESH_SHADER_QUERIES_NEED_THE_FEATURE,
        MESH_DRAW_REFUSES_VERTEX_STATISTICS,
    ]);
}

fn create_depth(
    device: &wgpu::Device,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::DepthStencilState) {
    let image_size = wgpu::Extent3d {
        width: 64,
        height: 64,
        depth_or_array_layers: 1,
    };
    let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: image_size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth_view = depth_texture.create_view(&Default::default());
    let state = wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::Less), // 1.
        stencil: wgpu::StencilState::default(),           // 2.
        bias: wgpu::DepthBiasState::default(),
    };
    (depth_texture, depth_view, state)
}

struct MeshPipelineTestInfo {
    use_task: bool,
    use_frag: bool,
    draw: bool,
    divergent: bool,
}

fn mesh_pipeline_build(ctx: &TestingContext, info: MeshPipelineTestInfo) {
    let device = &ctx.device;
    let (_depth_image, depth_view, depth_state) = create_depth(device);

    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipeline = device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
        label: None,
        layout: Some(&layout),
        task: info.use_task.then_some(wgpu::TaskState {
            module: &shader,
            entry_point: Some("ts_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        mesh: wgpu::MeshState {
            module: &shader,
            entry_point: Some(if info.divergent && info.use_task {
                "ms_divergent"
            } else if info.use_task {
                "ms_main"
            } else {
                "ms_no_ts"
            }),
            compilation_options: Default::default(),
        },
        fragment: info.use_frag.then_some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(depth_state),
        multisample: Default::default(),
        multiview: None,
        cache: None,
    });
    if info.draw {
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.draw_mesh_tasks(1, 1, 1);
        }
        ctx.queue.submit(Some(encoder.finish()));
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }
}

#[derive(PartialEq, Eq, Clone, Copy)]
pub enum DrawType {
    #[allow(dead_code)]
    Standard,
    Indirect,
    MultiIndirect,
    MultiIndirectCount,
}

fn mesh_draw(ctx: &TestingContext, draw_type: DrawType, info: MeshPipelineTestInfo) {
    let device = &ctx.device;
    let (_depth_image, depth_view, depth_state) = create_depth(device);

    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipeline = device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
        label: None,
        layout: Some(&layout),
        task: info.use_task.then_some(wgpu::TaskState {
            module: &shader,
            entry_point: Some("ts_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        mesh: wgpu::MeshState {
            module: &shader,
            entry_point: Some(if info.divergent && info.use_task {
                "ms_divergent"
            } else if info.use_task {
                "ms_main"
            } else {
                "ms_no_ts"
            }),
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(depth_state),
        multisample: Default::default(),
        multiview: None,
        cache: None,
    });
    let buffer = match draw_type {
        DrawType::Standard => None,
        DrawType::Indirect | DrawType::MultiIndirect | DrawType::MultiIndirectCount => Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                usage: wgpu::BufferUsages::INDIRECT,
                contents: bytemuck::bytes_of(&[1u32; 4]),
            }),
        ),
    };
    let count_buffer = match draw_type {
        DrawType::MultiIndirectCount => Some(device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: None,
                usage: wgpu::BufferUsages::INDIRECT,
                contents: bytemuck::bytes_of(&[1u32; 1]),
            },
        )),
        _ => None,
    };
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        match draw_type {
            DrawType::Standard => pass.draw_mesh_tasks(1, 1, 1),
            DrawType::Indirect => pass.draw_mesh_tasks_indirect(buffer.as_ref().unwrap(), 0),
            DrawType::MultiIndirect => {
                pass.multi_draw_mesh_tasks_indirect(buffer.as_ref().unwrap(), 0, 1)
            }
            DrawType::MultiIndirectCount => pass.multi_draw_mesh_tasks_indirect_count(
                buffer.as_ref().unwrap(),
                0,
                count_buffer.as_ref().unwrap(),
                0,
                1,
            ),
        }
    }
    ctx.queue.submit(Some(encoder.finish()));
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
}

async fn mesh_multi_draw_indirect_color_readback(ctx: TestingContext) {
    let device = &ctx.device;
    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipeline = device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
        label: None,
        layout: Some(&layout),
        task: Some(wgpu::TaskState {
            module: &shader,
            entry_point: Some("ts_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        mesh: wgpu::MeshState {
            module: &shader,
            entry_point: Some("ms_main"),
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: None,
        multisample: Default::default(),
        multiview: None,
        cache: None,
    });

    // Enough draws to take Metal's ICB path (`ICB_MIN_DRAW_COUNT`).
    let indirect_args = [wgpu::util::DispatchIndirectArgs { x: 1, y: 1, z: 1 }; 512];
    let indirect_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        usage: wgpu::BufferUsages::INDIRECT,
        contents: bytemuck::cast_slice(&indirect_args),
    });

    let texture_size = wgpu::Extent3d {
        width: 64,
        height: 64,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: texture_size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let readback = ReadbackBuffers::new(device, &texture);

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &texture_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    // Transparent black, so an untouched target reads back as
                    // all zeros and the assertion below cannot pass vacuously.
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.multi_draw_mesh_tasks_indirect(&indirect_buffer, 0, indirect_args.len() as u32);
    }

    readback.copy_from(device, &mut encoder, &texture);
    ctx.queue.submit([encoder.finish()]);

    assert!(
        !readback.are_zero(&ctx).await,
        "multi_draw_mesh_tasks_indirect should render something over the transparent clear"
    );
}

fn default_gpu_test_config(draw_type: DrawType) -> GpuTestConfiguration {
    let params = TestParameters::default();
    // Metal's shader validation layer (MTL_SHADER_VALIDATION=1, which the
    // harness enables) makes GPU-generated mesh commands in indirect command
    // buffers execute without drawing anything on macOS 26+ / Apple9, and
    // reports nothing; the same commands draw correctly without it. That
    // holds with every inherited bind count at 31 too, so it isn't a bind
    // count the commands read past. Multi-draws can be lowered to ICBs on
    // Metal, so they run without shader validation, as the ray-tracing tests
    // already do.
    let params = match draw_type {
        DrawType::MultiIndirect => params.disable_mtl_shader_validation(),
        DrawType::Standard | DrawType::Indirect | DrawType::MultiIndirectCount => params,
    };
    GpuTestConfiguration::new().parameters(
        params
            .instance_flags(wgpu::InstanceFlags::GPU_BASED_VALIDATION)
            .features(
                wgpu::Features::EXPERIMENTAL_MESH_SHADER
                    | wgpu::Features::PASSTHROUGH_SHADERS
                    | match draw_type {
                        DrawType::Standard | DrawType::Indirect | DrawType::MultiIndirect => {
                            wgpu::Features::empty()
                        }
                        DrawType::MultiIndirectCount => wgpu::Features::MULTI_DRAW_INDIRECT_COUNT,
                    },
            )
            .limits(wgpu::Limits::default().using_recommended_minimum_mesh_shader_values())
            .skip(wgpu_test::FailureCase {
                backends: None,
                // Skip Mesa because LLVMPIPE has what is believed to be a driver bug
                vendor: Some(0x10005),
                adapter: None,
                driver: None,
                reasons: vec![],
                behavior: wgpu_test::FailureBehavior::Ignore,
            }),
    )
}

#[apply(gpu_test!)]
pub static MESH_PIPELINE_BASIC_MESH: GpuTestConfiguration =
    default_gpu_test_config(DrawType::Standard).run_sync(|ctx| {
        mesh_pipeline_build(
            &ctx,
            MeshPipelineTestInfo {
                use_task: false,
                use_frag: false,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_PIPELINE_BASIC_TASK_MESH: GpuTestConfiguration =
    default_gpu_test_config(DrawType::Standard).run_sync(|ctx| {
        mesh_pipeline_build(
            &ctx,
            MeshPipelineTestInfo {
                use_task: true,
                use_frag: false,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_PIPELINE_BASIC_MESH_FRAG: GpuTestConfiguration =
    default_gpu_test_config(DrawType::Standard).run_sync(|ctx| {
        mesh_pipeline_build(
            &ctx,
            MeshPipelineTestInfo {
                use_task: false,
                use_frag: true,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_PIPELINE_BASIC_TASK_MESH_FRAG: GpuTestConfiguration =
    default_gpu_test_config(DrawType::Standard).run_sync(|ctx| {
        mesh_pipeline_build(
            &ctx,
            MeshPipelineTestInfo {
                use_task: true,
                use_frag: true,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_PIPELINE_BASIC_MESH_NO_DRAW: GpuTestConfiguration =
    default_gpu_test_config(DrawType::Standard).run_sync(|ctx| {
        mesh_pipeline_build(
            &ctx,
            MeshPipelineTestInfo {
                use_task: false,
                use_frag: false,
                draw: false,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_PIPELINE_BASIC_TASK_MESH_FRAG_NO_DRAW: GpuTestConfiguration =
    default_gpu_test_config(DrawType::Standard).run_sync(|ctx| {
        mesh_pipeline_build(
            &ctx,
            MeshPipelineTestInfo {
                use_task: true,
                use_frag: true,
                draw: false,
                divergent: false,
            },
        );
    });

// Mesh draw
#[apply(gpu_test!)]
pub static MESH_DRAW: GpuTestConfiguration =
    default_gpu_test_config(DrawType::Standard).run_sync(|ctx| {
        mesh_draw(
            &ctx,
            DrawType::Standard,
            MeshPipelineTestInfo {
                use_task: true,
                use_frag: true,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_DRAW_NO_TASK: GpuTestConfiguration = default_gpu_test_config(DrawType::Standard)
    .run_sync(|ctx| {
        mesh_draw(
            &ctx,
            DrawType::Standard,
            MeshPipelineTestInfo {
                use_task: false,
                use_frag: true,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_DRAW_DIVERGENT: GpuTestConfiguration = default_gpu_test_config(DrawType::Standard)
    .run_sync(|ctx| {
        mesh_draw(
            &ctx,
            DrawType::Standard,
            MeshPipelineTestInfo {
                use_task: false,
                use_frag: true,
                draw: true,
                divergent: true,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_DRAW_INDIRECT: GpuTestConfiguration = default_gpu_test_config(DrawType::Indirect)
    .run_sync(|ctx| {
        mesh_draw(
            &ctx,
            DrawType::Indirect,
            MeshPipelineTestInfo {
                use_task: true,
                use_frag: true,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_MULTI_DRAW_INDIRECT: GpuTestConfiguration =
    default_gpu_test_config(DrawType::MultiIndirect).run_sync(|ctx| {
        mesh_draw(
            &ctx,
            DrawType::MultiIndirect,
            MeshPipelineTestInfo {
                use_task: true,
                use_frag: true,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_MULTI_DRAW_INDIRECT_COLOR_READBACK: GpuTestConfiguration =
    default_gpu_test_config(DrawType::MultiIndirect)
        .run_async(mesh_multi_draw_indirect_color_readback);
#[apply(gpu_test!)]
pub static MESH_MULTI_DRAW_INDIRECT_COUNT: GpuTestConfiguration =
    default_gpu_test_config(DrawType::MultiIndirectCount).run_sync(|ctx| {
        mesh_draw(
            &ctx,
            DrawType::MultiIndirectCount,
            MeshPipelineTestInfo {
                use_task: true,
                use_frag: true,
                draw: true,
                divergent: false,
            },
        );
    });

/// An adapter with mesh shaders on a backend that states the driver's hints
/// reports them, each inside the limits it grants: the preferred workgroups
/// are at least one invocation and at most the largest workgroup, and the
/// output memory holds at least the smallest meshlet every driver must take.
#[apply(gpu_test!)]
pub static MESH_SHADER_HINTS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(wgpu::Features::EXPERIMENTAL_MESH_SHADER)
            .limits(wgpu::Limits::default().using_recommended_minimum_mesh_shader_values()),
    )
    .run_sync(|ctx| {
        if ctx.adapter_info.backend != wgpu::Backend::Vulkan {
            assert_eq!(ctx.adapter_info.mesh_shader_hints, None);
            return;
        }
        let hints = ctx
            .adapter_info
            .mesh_shader_hints
            .expect("a Vulkan adapter with mesh shaders states the driver's hints");
        let limits = ctx.adapter.limits();
        assert!(
            (1..=limits.max_task_invocations_per_workgroup)
                .contains(&hints.preferred_task_workgroup_invocations),
            "{hints:?} against {limits:?}"
        );
        assert!(
            (1..=limits.max_mesh_invocations_per_workgroup)
                .contains(&hints.preferred_mesh_workgroup_invocations),
            "{hints:?} against {limits:?}"
        );
        // VK_EXT_mesh_shader's required minimum of maxMeshOutputMemorySize.
        assert!(hints.max_mesh_output_memory_size >= 32 * 1024, "{hints:?}");
        assert!(hints.mesh_output_per_vertex_granularity >= 1, "{hints:?}");
        assert!(
            hints.mesh_output_per_primitive_granularity >= 1,
            "{hints:?}"
        );
    });

/// `create_mesh_pipeline_async` resolves to a pipeline that draws, and a
/// pipeline the device cannot create resolves to an error carrying the
/// device's reason, with nothing raised in the device's error scopes.
#[apply(gpu_test!)]
pub static MESH_PIPELINE_ASYNC: GpuTestConfiguration = default_gpu_test_config(DrawType::Standard)
    .run_sync(|ctx| {
        let device = &ctx.device;
        let (_depth_image, depth_view, depth_state) = create_depth(device);
        let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let descriptor = |entry_point| wgpu::MeshPipelineDescriptor {
            label: Some("mesh-pipeline-async"),
            layout: Some(&layout),
            task: Some(wgpu::TaskState {
                module: &shader,
                entry_point: Some("ts_main"),
                compilation_options: Default::default(),
            }),
            mesh: wgpu::MeshState {
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(depth_state.clone()),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let refused =
            pollster::block_on(device.create_mesh_pipeline_async(&descriptor("ms_no_such_entry")));
        let pipeline =
            pollster::block_on(device.create_mesh_pipeline_async(&descriptor("ms_main")))
                .expect("the mesh pipeline is created");
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.draw_mesh_tasks(1, 1, 1);
        }
        ctx.queue.submit(Some(encoder.finish()));
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        assert!(
            pollster::block_on(scope.pop()).is_none(),
            "neither creation raised an error in the device's scopes"
        );
        let error = refused.expect_err("a missing entry point refuses the pipeline");
        assert!(
            error.message().contains("ms_no_such_entry"),
            "the error names the entry point: {}",
            error.message()
        );
    });

/// A pipeline statistics query counts the task and mesh invocations a mesh
/// draw ran: four task workgroups of one invocation each launch one mesh
/// workgroup of one invocation each.
#[apply(gpu_test!)]
pub static MESH_SHADER_QUERIES: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(
                wgpu::Features::EXPERIMENTAL_MESH_SHADER
                    | wgpu::Features::PIPELINE_STATISTICS_QUERY
                    | wgpu::Features::EXPERIMENTAL_MESH_SHADER_QUERIES,
            )
            .limits(wgpu::Limits::default().using_recommended_minimum_mesh_shader_values())
            .skip(wgpu_test::FailureCase {
                backends: None,
                // Skip Mesa because LLVMPIPE has what is believed to be a driver bug
                vendor: Some(0x10005),
                adapter: None,
                driver: None,
                reasons: vec![],
                behavior: wgpu_test::FailureBehavior::Ignore,
            }),
    )
    .run_async(|ctx| async move {
        let device = &ctx.device;
        let (_depth_image, depth_view, depth_state) = create_depth(device);
        let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let pipeline = device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
            label: None,
            layout: Some(&layout),
            task: Some(wgpu::TaskState {
                module: &shader,
                entry_point: Some("ts_main"),
                compilation_options: Default::default(),
            }),
            mesh: wgpu::MeshState {
                module: &shader,
                entry_point: Some("ms_main"),
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(depth_state),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let types = wgpu::PipelineStatisticsTypes::TASK_SHADER_INVOCATIONS
            | wgpu::PipelineStatisticsTypes::MESH_SHADER_INVOCATIONS;
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::PipelineStatistics(types),
            count: 1,
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 2 * 8,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 2 * 8,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.begin_pipeline_statistics_query(&query_set, 0);
            pass.draw_mesh_tasks(4, 1, 1);
            pass.end_pipeline_statistics_query();
        }
        encoder.resolve_query_set(&query_set, 0..1, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, 2 * 8);
        ctx.queue.submit(Some(encoder.finish()));
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| ());
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        let counts: [u64; 2] = bytemuck::pod_read_unaligned(
            &readback
                .slice(..)
                .get_mapped_range()
                .expect("the readback is mapped"),
        );
        assert_eq!(counts, [4, 4], "task and mesh invocations");
    });

/// A query counting task or mesh invocations is refused on a device without
/// `EXPERIMENTAL_MESH_SHADER_QUERIES`.
#[apply(gpu_test!)]
pub static MESH_SHADER_QUERIES_NEED_THE_FEATURE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().features(wgpu::Features::PIPELINE_STATISTICS_QUERY))
    .run_sync(|ctx| {
        for types in [
            wgpu::PipelineStatisticsTypes::TASK_SHADER_INVOCATIONS,
            wgpu::PipelineStatisticsTypes::MESH_SHADER_INVOCATIONS,
        ] {
            wgpu_test::fail(
                &ctx.device,
                || {
                    ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: None,
                        ty: wgpu::QueryType::PipelineStatistics(types),
                        count: 1,
                    })
                },
                Some("EXPERIMENTAL_MESH_SHADER_QUERIES"),
            );
        }
    });

/// A mesh draw is refused while a pipeline statistics query counting vertex
/// shader invocations is active.
#[apply(gpu_test!)]
pub static MESH_DRAW_REFUSES_VERTEX_STATISTICS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(
                wgpu::Features::EXPERIMENTAL_MESH_SHADER
                    | wgpu::Features::PIPELINE_STATISTICS_QUERY,
            )
            .limits(wgpu::Limits::default().using_recommended_minimum_mesh_shader_values()),
    )
    .run_sync(|ctx| {
        let device = &ctx.device;
        let (_depth_image, depth_view, depth_state) = create_depth(device);
        let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
        let pipeline = device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
            label: None,
            layout: None,
            task: None,
            mesh: wgpu::MeshState {
                module: &shader,
                entry_point: Some("ms_no_ts"),
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: Default::default(),
            depth_stencil: Some(depth_state),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::PipelineStatistics(
                wgpu::PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS,
            ),
            count: 1,
        });
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.begin_pipeline_statistics_query(&query_set, 0);
            pass.draw_mesh_tasks(1, 1, 1);
            pass.end_pipeline_statistics_query();
        }
        wgpu_test::fail(
            device,
            || encoder.finish(),
            Some("VERTEX_SHADER_INVOCATIONS"),
        );
    });
