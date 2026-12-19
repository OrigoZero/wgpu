//! The order acceleration structure work is recorded in: every command is
//! behind a barrier from the commands that wrote what it reads, and from the
//! ones that read what it writes.
//!
//! The validation layers check the builds and copies they can see the
//! structures of. A TLAS names its BLASes by addresses in GPU memory, and the
//! compacted size query is not checked at all, so the order is read here from
//! the commands themselves.

use wgpu::hal::noop::{AccelerationStructureCommand as Command, Api};
use wgpu::hal::AccelerationStructureUses as Uses;
use wgpu::*;

struct Scene {
    device: Device,
    queue: Queue,
    vertices: Buffer,
    size: BlasTriangleGeometrySizeDescriptor,
    blas: Blas,
    tlas: Tlas,
}

impl Scene {
    fn new(flags: AccelerationStructureFlags) -> Self {
        let (device, queue) = Device::noop(&DeviceDescriptor {
            required_features: Features::EXPERIMENTAL_RAY_QUERY,
            required_limits: Limits::default()
                .using_minimum_supported_acceleration_structure_values(),
            experimental_features: unsafe { ExperimentalFeatures::enabled() },
            ..Default::default()
        });
        let vertices = device.create_buffer(&BufferDescriptor {
            label: None,
            size: 36,
            usage: BufferUsages::BLAS_INPUT,
            mapped_at_creation: false,
        });
        let size = BlasTriangleGeometrySizeDescriptor {
            vertex_format: VertexFormat::Float32x3,
            vertex_count: 3,
            index_format: None,
            index_count: None,
            flags: AccelerationStructureGeometryFlags::empty(),
        };
        let blas = device.create_blas(
            &CreateBlasDescriptor {
                label: None,
                flags,
                update_mode: AccelerationStructureUpdateMode::Build,
            },
            BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![size.clone()],
            },
        );
        let tlas = device.create_tlas(&CreateTlasDescriptor {
            label: None,
            max_instances: 1,
            flags: AccelerationStructureFlags::empty(),
            update_mode: AccelerationStructureUpdateMode::Build,
        });
        Self {
            device,
            queue,
            vertices,
            size,
            blas,
            tlas,
        }
    }

    /// The acceleration structure commands of one submission that builds the
    /// BLAS and the TLAS over `instance`, each when it is asked for.
    fn build(&mut self, blas: bool, instance: Option<&Blas>) -> Vec<Command> {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let entry = blas.then(|| BlasBuildEntry {
            blas: &self.blas,
            geometry: BlasGeometries::TriangleGeometries(vec![BlasTriangleGeometry {
                size: &self.size,
                vertex_buffer: &self.vertices,
                first_vertex: 0,
                vertex_stride: 12,
                index_buffer: None,
                first_index: None,
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
        });
        if let Some(instance) = instance {
            self.tlas[0] = Some(TlasInstance::from_blas_untransformed(instance));
        }
        encoder.build_acceleration_structures(
            entry.as_ref(),
            instance.is_some().then_some(&self.tlas),
        );
        self.queue.submit([encoder.finish()]);
        let queue = unsafe { self.queue.as_hal::<Api>() }.unwrap();
        queue.last_acceleration_structure_commands()
    }
}

/// The index of the one command equal to `command`.
fn find(commands: &[Command], command: Command) -> usize {
    let found: Vec<_> = (0..commands.len())
        .filter(|&i| commands[i] == command)
        .collect();
    assert_eq!(found.len(), 1, "one {command:?} in {commands:#?}");
    found[0]
}

/// One barrier of `commands` takes every structure from `from` to `to`.
fn assert_ordered(commands: &[Command], from: Uses, to: Uses) {
    assert!(
        commands.iter().any(|command| matches!(
            command,
            Command::Barrier { from: f, to: t } if f.contains(from) && t.contains(to)
        )),
        "no barrier from {from:?} to {to:?} in {commands:#?}"
    );
}

const BLAS_BUILD: Command = Command::Build { top_level: false };
const TLAS_BUILD: Command = Command::Build { top_level: true };

#[test]
fn a_blas_build_waits_for_everything_reading_the_blas() {
    let mut scene = Scene::new(AccelerationStructureFlags::empty());
    let commands = scene.build(true, None);

    let build = find(&commands, BLAS_BUILD);
    assert_ordered(
        &commands[..build],
        Uses::BUILD_INPUT | Uses::SHADER_INPUT | Uses::QUERY_INPUT | Uses::COPY_SRC,
        Uses::BUILD_OUTPUT,
    );
}

#[test]
fn a_compacted_size_is_read_behind_its_build_and_ahead_of_the_host() {
    let mut scene = Scene::new(AccelerationStructureFlags::ALLOW_COMPACTION);
    let commands = scene.build(true, None);

    let build = find(&commands, BLAS_BUILD);
    let query = find(&commands, Command::ReadCompactSize);
    let host = find(
        &commands,
        Command::CompactSizeBarrier {
            to: BufferUses::MAP_READ,
        },
    );
    assert_ordered(
        &commands[build..query],
        Uses::BUILD_OUTPUT,
        Uses::QUERY_INPUT,
    );
    assert_ordered(&commands[build..], Uses::BUILD_OUTPUT, Uses::COPY_SRC);
    assert!(query < host, "{commands:#?}");
}

#[test]
fn a_tlas_build_waits_for_the_compacting_copy_it_is_built_over() {
    let mut scene = Scene::new(AccelerationStructureFlags::ALLOW_COMPACTION);
    scene.build(true, None);
    scene
        .blas
        .prepare_compaction_async(|result| result.unwrap());
    scene.device.poll(PollType::wait_indefinitely()).unwrap();
    let compacted = scene.queue.compact_blas(&scene.blas);
    let commands = scene.build(false, Some(&compacted));

    let copy = find(&commands, Command::Copy);
    let build = find(&commands, TLAS_BUILD);
    assert!(copy < build, "{commands:#?}");
    assert_ordered(&commands[copy..build], Uses::COPY_DST, Uses::BUILD_INPUT);
    assert_ordered(&commands[build..], Uses::BUILD_OUTPUT, Uses::SHADER_INPUT);
}

#[test]
fn a_submission_without_acceleration_structures_records_no_command_over_them() {
    let mut scene = Scene::new(AccelerationStructureFlags::empty());
    scene.build(true, None);
    let encoder = scene.device.create_command_encoder(&Default::default());
    scene.queue.submit([encoder.finish()]);
    let queue = unsafe { scene.queue.as_hal::<Api>() }.unwrap();
    assert_eq!(queue.last_acceleration_structure_commands(), []);
}
