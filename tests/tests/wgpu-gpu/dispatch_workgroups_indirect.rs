use wgpu::util::DeviceExt as _;
use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
    TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        NUM_WORKGROUPS_BUILTIN,
        DISCARD_DISPATCH,
        RESET_BIND_GROUPS,
        ZERO_SIZED_BUFFER,
        LATE_NUM_WORKGROUPS,
        LATE_NUM_WORKGROUPS_WITHOUT_INDIRECT_VALIDATION,
    ]);
}

/// Make sure that the num_workgroups builtin works properly (it requires a workaround on D3D12).
#[apply(gpu_test!)]
static NUM_WORKGROUPS_BUILTIN: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(wgpu::Features::IMMEDIATES)
            .downlevel_flags(
                wgpu::DownlevelFlags::COMPUTE_SHADERS | wgpu::DownlevelFlags::INDIRECT_EXECUTION,
            )
            .limits(wgpu::Limits {
                max_immediate_size: 4,
                ..wgpu::Limits::downlevel_defaults()
            }),
    )
    .run_async(|ctx| async move {
        let num_workgroups = [1, 2, 3];
        let res = run_test(&ctx, &num_workgroups).await;
        assert_eq!(res, num_workgroups);
    });

/// Make sure that we discard (don't run) the dispatch if its size exceeds the device limit.
#[apply(gpu_test!)]
static DISCARD_DISPATCH: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(wgpu::Features::IMMEDIATES)
            .downlevel_flags(
                wgpu::DownlevelFlags::COMPUTE_SHADERS | wgpu::DownlevelFlags::INDIRECT_EXECUTION,
            )
            .limits(wgpu::Limits {
                max_compute_workgroups_per_dimension: 10,
                max_immediate_size: 4,
                ..wgpu::Limits::downlevel_defaults()
            }),
    )
    .run_async(|ctx| async move {
        let max = ctx.device.limits().max_compute_workgroups_per_dimension;

        let res = run_test(&ctx, &[max, max, max]).await;
        assert_eq!(res, [max; 3]);

        let res = run_test(&ctx, &[max + 1, 1, 1]).await;
        assert_eq!(res, [0; 3]);

        let res = run_test(&ctx, &[1, max + 1, 1]).await;
        assert_eq!(res, [0; 3]);

        let res = run_test(&ctx, &[1, 1, max + 1]).await;
        assert_eq!(res, [0; 3]);
    });

/// Make sure that resetting the bind groups set by the validation code works properly.
#[apply(gpu_test!)]
static RESET_BIND_GROUPS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(wgpu::Features::IMMEDIATES)
            .downlevel_flags(
                wgpu::DownlevelFlags::COMPUTE_SHADERS | wgpu::DownlevelFlags::INDIRECT_EXECUTION,
            )
            .limits(wgpu::Limits {
                max_immediate_size: 4,
                ..wgpu::Limits::downlevel_defaults()
            }).enable_noop(),
    )
    .run_async(|ctx| async move {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let test_resources = TestResources::new(&ctx);

        let indirect_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 12,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });

        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut compute_pass = encoder.begin_compute_pass(&Default::default());
            compute_pass.set_pipeline(&test_resources.pipeline);
            compute_pass.set_immediates(0, &[0, 0, 0, 0]);
            // compute_pass.set_bind_group(0, &test_resources.bind_group, &[]);
            compute_pass.dispatch_workgroups_indirect(&indirect_buffer, 0);
        }
        ctx.queue.submit(Some(encoder.finish()));

        let error = pollster::block_on(scope.pop());
        assert!(error.is_some_and(|error| {
            format!("{error}").contains("The current set ComputePipeline with '' label expects a BindGroup to be set at index 0")
        }));
    });

/// Make sure that zero sized buffer validation is raised.
#[apply(gpu_test!)]
static ZERO_SIZED_BUFFER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(wgpu::Features::IMMEDIATES)
            .downlevel_flags(
                wgpu::DownlevelFlags::COMPUTE_SHADERS | wgpu::DownlevelFlags::INDIRECT_EXECUTION,
            )
            .limits(wgpu::Limits {
                max_immediate_size: 4,
                ..wgpu::Limits::downlevel_defaults()
            })
            .enable_noop(),
    )
    .run_async(|ctx| async move {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let test_resources = TestResources::new(&ctx);

        let indirect_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 0,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });

        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut compute_pass = encoder.begin_compute_pass(&Default::default());
            compute_pass.set_pipeline(&test_resources.pipeline);
            compute_pass.set_immediates(0, &[0, 0, 0, 0]);
            compute_pass.set_bind_group(0, &test_resources.bind_group, &[]);
            compute_pass.dispatch_workgroups_indirect(&indirect_buffer, 0);
        }
        ctx.queue.submit(Some(encoder.finish()));

        let error = pollster::block_on(scope.pop());
        assert!(error.is_some_and(|error| {
            format!("{error}").contains(
                "Indirect buffer of 12 bytes starting at offset 0 would overrun buffer of size 0",
            )
        }));
    });

/// Every workgroup of an indirect dispatch reads the counts its own dispatch
/// was given, however late it loads `num_workgroups` and whatever is dispatched
/// after it.
///
/// A Vulkan driver can serve `num_workgroups` out of the argument buffer while
/// the workgroups run, as Intel's does. The first dispatch here loads the
/// builtin after a few milliseconds of work, by which time the arguments of the
/// second one are written over its own unless writing them waits for it. The
/// two are dispatched from one buffer at two offsets, and what wgpu-core
/// dispatches from is the one buffer it checks every dispatch's arguments into.
#[apply(gpu_test!)]
static LATE_NUM_WORKGROUPS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(late_num_workgroups_parameters())
    .run_async(|ctx| late_num_workgroups(ctx, Arguments::TwoOffsets));

/// The same with the dispatches reading the caller's buffer itself, which a
/// direct dispatch rewrites between them.
#[apply(gpu_test!)]
static LATE_NUM_WORKGROUPS_WITHOUT_INDIRECT_VALIDATION: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(
            late_num_workgroups_parameters()
                .remove_instance_flags(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL),
        )
        .run_async(|ctx| late_num_workgroups(ctx, Arguments::Rewritten));

/// Where the second dispatch of [`late_num_workgroups`] reads its arguments.
#[derive(Clone, Copy, PartialEq)]
enum Arguments {
    /// Behind the first one's, dispatched in the same pass.
    TwoOffsets,
    /// In the first one's place, written there by a dispatch between the two.
    Rewritten,
}

fn late_num_workgroups_parameters() -> TestParameters {
    TestParameters::default()
        .features(wgpu::Features::PASSTHROUGH_SHADERS)
        .limits(wgpu::Limits::downlevel_defaults())
        .downlevel_flags(
            wgpu::DownlevelFlags::COMPUTE_SHADERS | wgpu::DownlevelFlags::INDIRECT_EXECUTION,
        )
        .skip(FailureCase::backend(!wgpu::Backends::VULKAN))
}

async fn late_num_workgroups(ctx: TestingContext, arguments: Arguments) {
    /// Workgroups on every core of the GPU: a core's cache holds the new
    /// arguments written there until the next barrier, and only the workgroups
    /// beside them read those.
    const FIRST: u32 = 256;
    const SECOND: u32 = 7;
    /// Rounds of the first dispatch's loop: a few milliseconds.
    const SPINS: u32 = 200_000;

    let module = unsafe {
        ctx.device
            .create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                entry_points: std::borrow::Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
                    name: "main".into(),
                    workgroup_size: (1, 1, 1),
                }]),
                spirv: Some(wgpu::util::make_spirv_raw(include_bytes!(
                    "dispatch_workgroups_indirect/late_num_workgroups.spv"
                ))),
                ..Default::default()
            })
    };
    let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let bgl = ctx
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[storage(0, false), storage(1, true)],
        });
    let layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

    let buffer = |contents: &[u32], usage| {
        ctx.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(contents),
                usage,
            })
    };
    let group_of = |seen: &wgpu::Buffer, spins: u32| {
        let work = buffer(&[spins], wgpu::BufferUsages::STORAGE);
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: seen.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: work.as_entire_binding(),
                },
            ],
        })
    };
    // Each dispatch writes a buffer of its own, so nothing the two bind orders
    // one behind the other.
    let dispatch = |workgroups: u32, spins: u32| {
        let seen = buffer(
            &vec![0; workgroups as usize],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let group = group_of(&seen, spins);
        (seen, group)
    };
    let (first_seen, first) = dispatch(FIRST, SPINS);
    let (second_seen, second) = dispatch(SECOND, 0);
    let args = buffer(
        &[FIRST, 1, 1, SECOND, 1, 1, 0],
        wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::STORAGE,
    );
    // `SECOND` workgroups each write `SECOND` to a word of the arguments, so
    // the dispatch they make is `SECOND` workgroups along every axis.
    let rewrite = group_of(&args, 0);

    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &first, &[]);
        pass.dispatch_workgroups_indirect(&args, 0);
        let second_offset = match arguments {
            Arguments::TwoOffsets => 12,
            Arguments::Rewritten => {
                pass.set_bind_group(0, &rewrite, &[]);
                pass.dispatch_workgroups(SECOND, 1, 1);
                0
            }
        };
        pass.set_bind_group(0, &second, &[]);
        pass.dispatch_workgroups_indirect(&args, second_offset);
    }
    let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(FIRST + SECOND) * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(&first_seen, 0, &readback, 0, u64::from(FIRST) * 4);
    encoder.copy_buffer_to_buffer(
        &second_seen,
        0,
        &readback,
        u64::from(FIRST) * 4,
        u64::from(SECOND) * 4,
    );
    ctx.queue.submit([encoder.finish()]);

    readback.slice(..).map_async(wgpu::MapMode::Read, |_| ());
    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();
    let data = readback.slice(..).get_mapped_range().unwrap();
    let seen: &[u32] = bytemuck::cast_slice(&data);
    let (first_seen, second_seen) = seen.split_at(FIRST as usize);
    let wrong = first_seen.iter().filter(|&&n| n != FIRST).count();
    assert!(
        wrong == 0 && second_seen.iter().all(|&n| n == SECOND),
        "{wrong} of {FIRST} workgroups read another dispatch's num_workgroups: {first_seen:?}, {second_seen:?}"
    );
}

struct TestResources {
    pipeline: wgpu::ComputePipeline,
    out_buffer: wgpu::Buffer,
    readback_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl TestResources {
    fn new(ctx: &TestingContext) -> Self {
        const SHADER_SRC: &str = "
            struct TestOffsetPc {
                inner: u32,
            }

            // `test_offset.inner` should always be 0; we test that resetting the immediate data set by the validation code works properly.
            var<immediate> test_offset: TestOffsetPc;

            @group(0) @binding(0)
            var<storage, read_write> out: array<u32, 3>;

            @compute @workgroup_size(1)
            fn main(@builtin(num_workgroups) num_workgroups: vec3u, @builtin(workgroup_id) workgroup_id: vec3u) {
                if (all(workgroup_id == vec3u())) {
                    out[0] = num_workgroups.x + test_offset.inner;
                    out[1] = num_workgroups.y + test_offset.inner;
                    out[2] = num_workgroups.z + test_offset.inner;
                }
            }
        ";

        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
            });

        let bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 4,
            });

        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let out_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 12,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let readback_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 12,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: out_buffer.as_entire_binding(),
            }],
        });

        Self {
            pipeline,
            out_buffer,
            readback_buffer,
            bind_group,
        }
    }
}

async fn run_test(ctx: &TestingContext, num_workgroups: &[u32; 3]) -> [u32; 3] {
    let test_resources = TestResources::new(ctx);

    let mut res = None;

    for (indirect_offset, indirect_buffer_size) in [
        // internal src buffer binding size will be buffer.size
        (0, 12),
        (4, 4 + 12),
        (4, 8 + 12),
        (256 * 2 - 4 - 12, 256 * 2 - 4),
        // internal src buffer binding size will be 256 * 2 + x
        (0, 256 * 2 * 2 + 4),
        (256, 256 * 2 * 2 + 8),
        (256 + 4, 256 * 2 * 2 + 12),
        (256 * 2 + 16, 256 * 2 * 2 + 16),
        (256 * 2 * 2, 256 * 2 * 2 + 32),
        (256 + 12, 256 * 2 * 2 + 64),
    ] {
        let indirect_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: indirect_buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });

        ctx.queue.write_buffer(
            &indirect_buffer,
            indirect_offset,
            bytemuck::bytes_of(num_workgroups),
        );

        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut compute_pass = encoder.begin_compute_pass(&Default::default());
            compute_pass.set_pipeline(&test_resources.pipeline);
            compute_pass.set_immediates(0, &[0, 0, 0, 0]);
            compute_pass.set_bind_group(0, &test_resources.bind_group, &[]);
            compute_pass.dispatch_workgroups_indirect(&indirect_buffer, indirect_offset);
        }

        encoder.copy_buffer_to_buffer(
            &test_resources.out_buffer,
            0,
            &test_resources.readback_buffer,
            0,
            12,
        );

        ctx.queue.submit(Some(encoder.finish()));

        test_resources
            .readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |_| {});

        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();

        let view = test_resources
            .readback_buffer
            .slice(..)
            .get_mapped_range()
            .unwrap();

        let current_res = *bytemuck::from_bytes(&view);
        drop(view);
        test_resources.readback_buffer.unmap();

        if let Some(past_res) = res {
            assert_eq!(past_res, current_res);
        } else {
            res = Some(current_res);
        }
    }

    res.unwrap()
}
