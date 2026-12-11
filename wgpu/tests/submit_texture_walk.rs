//! A bind group of many sampled textures, bound in every command buffer
//! submitted: what finishing and submitting a command buffer costs as the
//! group grows, when nothing about its textures changes between submissions.
//!
//! It runs on the noop backend: `cargo test -p wgpu --no-default-features
//! --features std,wgsl,noop --test submit_texture_walk`.

#![cfg(all(feature = "noop", feature = "wgsl", feature = "std"))]

use std::num::NonZeroU32;

use wgpu::*;

struct Scene {
    device: Device,
    queue: Queue,
    group: BindGroup,
    storage: BindGroup,
    pipeline: ComputePipeline,
    _members: Vec<Texture>,
}

fn texture(device: &Device, label: &str, usage: TextureUsages) -> Texture {
    let usage = usage | TextureUsages::COPY_DST;
    device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn descriptor(members: u32) -> DeviceDescriptor<'static> {
    DeviceDescriptor {
        required_features: Features::TEXTURE_BINDING_ARRAY,
        required_limits: Limits {
            max_binding_array_elements_per_shader_stage: members,
            ..Limits::default()
        },
        ..DeviceDescriptor::default()
    }
}

/// The tests read process-wide counts and turn a process-wide switch, so
/// they run one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn scene(members: u32) -> Scene {
    scene_on(Device::noop(&descriptor(members)), members)
}

fn scene_on((device, queue): (Device, Queue), members: u32) -> Scene {
    let textures = (0..members)
        .map(|i| {
            texture(
                &device,
                &format!("member {i}"),
                TextureUsages::TEXTURE_BINDING,
            )
        })
        .collect::<Vec<_>>();
    let views = textures
        .iter()
        .map(|t| t.create_view(&TextureViewDescriptor::default()))
        .collect::<Vec<_>>();
    let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("members"),
        entries: &[BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: false },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: Some(NonZeroU32::new(members).unwrap()),
        }],
    });
    let view_refs = views.iter().collect::<Vec<_>>();
    let group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("members"),
        layout: &layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: BindingResource::TextureViewArray(&view_refs),
        }],
    });
    let storage_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("storage"),
        entries: &[BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::StorageTexture {
                access: StorageTextureAccess::WriteOnly,
                format: TextureFormat::Rgba8Unorm,
                view_dimension: TextureViewDimension::D2,
            },
            count: None,
        }],
    });
    let target = texture(&device, "target", TextureUsages::STORAGE_BINDING);
    let storage = device.create_bind_group(&BindGroupDescriptor {
        label: Some("storage"),
        layout: &storage_layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: BindingResource::TextureView(
                &target.create_view(&TextureViewDescriptor::default()),
            ),
        }],
    });
    let source = format!(
        "enable wgpu_binding_array;
         @group(0) @binding(0) var members: binding_array<texture_2d<f32>, {members}>;
         @group(1) @binding(0) var dst: texture_storage_2d<rgba8unorm, write>;
         @compute @workgroup_size(1)
         fn main() {{
             textureStore(dst, vec2<i32>(0, 0), textureLoad(members[0], vec2<i32>(0, 0), 0));
         }}"
    );
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(source.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout), Some(&storage_layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: PipelineCompilationOptions::default(),
        cache: None,
    });
    Scene {
        device,
        queue,
        group,
        storage,
        pipeline,
        _members: textures,
    }
}

impl Scene {
    /// One frame: a command buffer dispatching with the group, finished and
    /// submitted. Answers the time the finish and the submit took, the
    /// texture states the finish set and the ones the device set at submit.
    fn frame(&self) -> (std::time::Duration, std::time::Duration, u64, u64) {
        use wgpu::wgc::command::encode_profile as account;
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            pass.set_bind_group(1, &self.storage, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        account::set_encode_profiling(true);
        let _ = account::take_encode_profile();
        let t = std::time::Instant::now();
        let buffer = encoder.finish();
        let finish = t.elapsed();
        let finish_states = account::take_encode_profile().texture_states_set;
        account::set_encode_profiling(false);
        let before = submitted_sets();
        let t = std::time::Instant::now();
        self.queue.submit([buffer]);
        let submit = t.elapsed();
        (finish, submit, finish_states, submitted_sets() - before)
    }

    /// The mean finish and submit time (us) and texture states set a frame
    /// over `frames` frames, after a warm-up.
    fn measured(&self, frames: u32) -> (f64, f64, f64, f64) {
        for _ in 0..3 {
            self.frame();
        }
        let (mut finish, mut submit, mut states, mut sets) = (0.0, 0.0, 0.0, 0.0);
        for _ in 0..frames {
            let (f, s, fs, ss) = self.frame();
            finish += f.as_secs_f64();
            submit += s.as_secs_f64();
            states += fs as f64;
            sets += ss as f64;
        }
        let n = f64::from(frames);
        (finish * 1e6 / n, submit * 1e6 / n, states / n, sets / n)
    }
}

fn submitted_sets() -> u64 {
    wgpu::wgc::SUBMITTED_TEXTURE_SETS.load(std::sync::atomic::Ordering::Relaxed)
}

fn lazy(on: bool) {
    wgpu::wgc::LAZY_GROUP_TAKES.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// A group of 4,000 textures bound in each command buffer, nothing about
/// them changing between submissions: with lazy takes, a frame's finish and
/// submit set a handful of texture states however large the group; without,
/// each sets every member. One test, so the switch is turned in one thread.
#[test]
fn a_command_buffer_taking_an_unchanged_group_sets_none_of_its_textures() {
    const MEMBERS: u32 = 4000;
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for on in [true, false, true] {
        lazy(on);
        let scene = scene(MEMBERS);
        let (finish, submit, states, sets) = scene.measured(50);
        eprintln!(
            "[submit walk] lazy {on}, {MEMBERS} members: finish {finish:.1} us ({states:.0} states), submit {submit:.1} us ({sets:.0} sets)"
        );
        if on {
            assert!(states <= 4.0, "a finish set {states} texture states");
            assert!(sets <= 4.0, "a submit set {sets} texture states");
        } else {
            assert!(
                states >= f64::from(MEMBERS),
                "a finish set {states} texture states"
            );
            assert!(
                sets >= f64::from(MEMBERS),
                "a submit set {sets} texture states"
            );
        }
    }
    lazy(true);
}

/// A member written by a submission that does not take the group is
/// set back to the group's usage by the next submission taking it, alone.
#[test]
fn a_member_another_submission_changed_is_set_back_alone() {
    const MEMBERS: u32 = 200;
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    lazy(true);
    let scene = scene(MEMBERS);
    for _ in 0..3 {
        scene.frame();
    }
    let (_, _, _, still) = scene.frame();
    // A write into member 5: its state moves off sampling.
    scene.queue.write_texture(
        scene._members[5].as_image_copy(),
        &[0u8; 64],
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16),
            rows_per_image: None,
        },
        Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
    );
    let (_, _, _, after_write) = scene.frame();
    let (_, _, _, next) = scene.frame();
    assert_eq!(
        (after_write, next),
        (still + 1, still),
        "a still submission sets {still} texture states"
    );
}
