//! A bind group of many sampled textures, set in pass after pass: usage
//! conflicts with its textures are found in every order, and setting it
//! again costs the trackers nothing per texture.
//!
//! It runs on the noop backend: `cargo test -p wgpu --no-default-features
//! --features std,wgsl,noop --test bind_group_usage`.

#![cfg(all(feature = "noop", feature = "wgsl", feature = "std"))]

use std::{
    future::Future,
    num::NonZeroU32,
    pin::pin,
    task::{Context, Poll, Waker},
};

use wgpu::*;

/// The output of `future`, which the noop backend has ready at once.
fn ready<F: Future>(future: F) -> F::Output {
    match pin!(future).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(output) => output,
        Poll::Pending => panic!("the noop backend answers at once"),
    }
}

/// Runs `callback`, which must raise a validation error naming `expected`.
fn fail<T>(device: &Device, callback: impl FnOnce() -> T, expected: Option<&str>) -> T {
    let scope = device.push_error_scope(ErrorFilter::Validation);
    let result = callback();
    let error = ready(scope.pop()).expect("a validation error was raised");
    if let Some(expected) = expected {
        assert!(
            error.to_string().contains(expected),
            "the error names {expected}: {error}"
        );
    }
    result
}

/// Runs `callback`, which must raise no error.
fn valid<T>(device: &Device, callback: impl FnOnce() -> T) -> T {
    let scope = device.push_error_scope(ErrorFilter::Validation);
    let result = callback();
    if let Some(error) = ready(scope.pop()) {
        panic!("no validation error is raised: {error}");
    }
    result
}

/// Textures in the large group: past the size at which a usage scope keeps
/// a group of one read-only usage as one entry.
const MEMBERS: u32 = 70;

struct Fixture {
    device: Device,
    queue: Queue,
    members: Vec<Texture>,
    large_layout: BindGroupLayout,
    large: BindGroup,
    storage_layout: BindGroupLayout,
}

fn texture(device: &Device, label: &str) -> Texture {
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
        usage: TextureUsages::TEXTURE_BINDING
            | TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::STORAGE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn fixture() -> Fixture {
    let (device, queue) = Device::noop(&DeviceDescriptor {
        required_features: Features::TEXTURE_BINDING_ARRAY,
        required_limits: Limits {
            max_binding_array_elements_per_shader_stage: MEMBERS,
            ..Limits::default()
        },
        ..DeviceDescriptor::default()
    });
    let members = (0..MEMBERS)
        .map(|i| texture(&device, &format!("member {i}")))
        .collect::<Vec<_>>();
    let views = members
        .iter()
        .map(|t| t.create_view(&TextureViewDescriptor::default()))
        .collect::<Vec<_>>();
    let large_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("large"),
        entries: &[BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::FRAGMENT | ShaderStages::COMPUTE,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: false },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: Some(NonZeroU32::new(MEMBERS).unwrap()),
        }],
    });
    let view_refs = views.iter().collect::<Vec<_>>();
    let large = device.create_bind_group(&BindGroupDescriptor {
        label: Some("large"),
        layout: &large_layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: BindingResource::TextureViewArray(&view_refs),
        }],
    });
    let storage_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("storage"),
        entries: &[BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::FRAGMENT | ShaderStages::COMPUTE,
            ty: BindingType::StorageTexture {
                access: StorageTextureAccess::WriteOnly,
                format: TextureFormat::Rgba8Unorm,
                view_dimension: TextureViewDimension::D2,
            },
            count: None,
        }],
    });
    Fixture {
        device,
        queue,
        members,
        large_layout,
        large,
        storage_layout,
    }
}

impl Fixture {
    fn storage_group(&self, texture: &Texture) -> BindGroup {
        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("storage"),
            layout: &self.storage_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(
                    &texture.create_view(&TextureViewDescriptor::default()),
                ),
            }],
        })
    }

    /// A render pass drawing into `target`, setting `groups` in order.
    fn render_pass(&self, encoder: &mut CommandEncoder, target: &Texture, groups: &[&BindGroup]) {
        let view = target.create_view(&TextureViewDescriptor::default());
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("pass"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations::default(),
            })],
            ..RenderPassDescriptor::default()
        });
        for (index, group) in groups.iter().enumerate() {
            pass.set_bind_group(index as u32, *group, &[]);
        }
    }

    /// A compute pipeline reading the large group and writing a storage
    /// texture, with the large group at `large_index` and the storage group
    /// at the other index.
    fn compute_pipeline(&self, large_index: u32) -> ComputePipeline {
        let storage_index = 1 - large_index;
        let source = format!(
            "enable wgpu_binding_array;
             @group({large_index}) @binding(0) var members: binding_array<texture_2d<f32>, {MEMBERS}>;
             @group({storage_index}) @binding(0) var dst: texture_storage_2d<rgba8unorm, write>;
             @compute @workgroup_size(1)
             fn main() {{
                 textureStore(dst, vec2<i32>(0, 0), textureLoad(members[0], vec2<i32>(0, 0), 0));
             }}"
        );
        let module = self.device.create_shader_module(ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::Wgsl(source.into()),
        });
        let layouts = if large_index == 0 {
            [Some(&self.large_layout), Some(&self.storage_layout)]
        } else {
            [Some(&self.storage_layout), Some(&self.large_layout)]
        };
        let layout = self
            .device
            .create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &layouts,
                immediate_size: 0,
            });
        self.device
            .create_compute_pipeline(&ComputePipelineDescriptor {
                label: None,
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: PipelineCompilationOptions::default(),
                cache: None,
            })
    }

    fn dispatch(
        &self,
        encoder: &mut CommandEncoder,
        pipeline: &ComputePipeline,
        groups: [&BindGroup; 2],
        dispatches: u32,
    ) {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, groups[0], &[]);
        pass.set_bind_group(1, groups[1], &[]);
        for _ in 0..dispatches {
            pass.dispatch_workgroups(1, 1, 1);
        }
    }

    /// The texture states the trackers set while `encode` encodes into one
    /// command buffer, which is then finished.
    fn texture_states_set(&self, encode: impl FnOnce(&mut CommandEncoder)) -> u64 {
        use wgpu::wgc::command::encode_profile as account;
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor::default());
        encode(&mut encoder);
        account::set_encode_profiling(true);
        let _ = account::take_encode_profile();
        let buffer = valid(&self.device, || encoder.finish());
        let states = account::take_encode_profile().texture_states_set;
        account::set_encode_profiling(false);
        self.queue.submit([buffer]);
        states
    }
}

#[test]
fn a_member_drawn_into_while_the_group_is_set_conflicts() {
    let f = fixture();
    let mut encoder = f.device.create_command_encoder(&Default::default());
    f.render_pass(&mut encoder, &f.members[5], &[&f.large]);
    fail(&f.device, || encoder.finish(), Some("member 5"));
}

#[test]
fn a_member_written_by_another_group_of_a_render_pass_conflicts_in_either_order() {
    let f = fixture();
    let target = texture(&f.device, "target");
    let storage = f.storage_group(&f.members[5]);
    for groups in [[&f.large, &storage], [&storage, &f.large]] {
        let mut encoder = f.device.create_command_encoder(&Default::default());
        f.render_pass(&mut encoder, &target, &groups);
        fail(&f.device, || encoder.finish(), Some("member 5"));
    }
}

#[test]
fn a_member_written_by_the_same_dispatch_conflicts_in_either_order() {
    let f = fixture();
    let storage = f.storage_group(&f.members[5]);
    for large_index in [0, 1] {
        let pipeline = f.compute_pipeline(large_index);
        let groups = if large_index == 0 {
            [&f.large, &storage]
        } else {
            [&storage, &f.large]
        };
        let mut encoder = f.device.create_command_encoder(&Default::default());
        f.dispatch(&mut encoder, &pipeline, groups, 1);
        fail(&f.device, || encoder.finish(), Some("member 5"));
    }
}

#[test]
fn a_member_drawn_into_between_passes_that_sample_it_is_valid() {
    let f = fixture();
    let target = texture(&f.device, "target");
    let mut encoder = f.device.create_command_encoder(&Default::default());
    f.render_pass(&mut encoder, &target, &[&f.large]);
    f.render_pass(&mut encoder, &f.members[5], &[]);
    f.render_pass(&mut encoder, &target, &[&f.large]);
    let buffer = valid(&f.device, || encoder.finish());
    f.queue.submit([buffer]);
}

#[test]
fn setting_the_group_in_more_render_passes_sets_no_more_member_states() {
    let f = fixture();
    let target = texture(&f.device, "target");
    let passes = |count: usize| {
        f.texture_states_set(|encoder| {
            for _ in 0..count {
                f.render_pass(encoder, &target, &[&f.large]);
            }
        })
    };
    let one = passes(1);
    let ten = passes(10);
    // The group's members stand at its usage with no entry of their own
    // (`LAZY_GROUP_TAKES`): the first pass sets its attachment alone.
    assert!(one <= 2, "the first pass set {one} texture states");
    // Each further pass sets its attachment, and no member.
    assert!(
        ten - one <= 9,
        "one pass set {one} texture states, ten passes {ten}"
    );
}

#[test]
fn a_member_drawn_into_is_set_again_alone() {
    let f = fixture();
    let target = texture(&f.device, "target");
    let states = f.texture_states_set(|encoder| {
        f.render_pass(encoder, &target, &[&f.large]);
        f.render_pass(encoder, &f.members[5], &[]);
        f.render_pass(encoder, &target, &[&f.large]);
    });
    // The members once, the attachments of three passes, and member 5 set
    // back to sampling.
    assert!(
        states <= u64::from(MEMBERS) + 4,
        "three passes set {states} texture states"
    );
}

#[test]
fn dispatching_with_the_group_again_sets_no_more_member_states() {
    let f = fixture();
    let pipeline = f.compute_pipeline(0);
    let storage = f.storage_group(&texture(&f.device, "storage"));
    let dispatches = |count: u32| {
        f.texture_states_set(|encoder| f.dispatch(encoder, &pipeline, [&f.large, &storage], count))
    };
    let one = dispatches(1);
    let ten = dispatches(10);
    // The group's members stand at its usage with no entry of their own
    // (`LAZY_GROUP_TAKES`): the first dispatch sets its storage texture alone.
    assert!(one <= 2, "the first dispatch set {one} texture states");
    // Each further dispatch sets its storage texture, and no member.
    assert!(
        ten - one <= 9,
        "one dispatch set {one} texture states, ten dispatches {ten}"
    );
}
