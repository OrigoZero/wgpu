use alloc::{sync::Arc, vec::Vec};
use core::{cmp::max, num::NonZeroU64};

use wgt::{math::align_to, BufferUsages, BufferUses, Features};

use crate::{
    command::encoder::EncodingState,
    ray_tracing::{
        AsAction, AsBuild, BlasBuilt, GeometryShape, RebuildRequests, TlasBuild,
        ValidateAsActionsError,
    },
    resource::{Buffer, InvalidResourceError, TlasIntersectionType},
    tlas_instances::{Instance, InstanceCopy},
};
use crate::{command::EncoderStateError, device::resource::CommandIndices};
use crate::{
    command::{ArcCommand, ArcReferences, CommandBufferMutable},
    device::queue::TempResource,
    init_tracker::MemoryInitKind,
    ray_tracing::{
        ArcBlasAabbGeometry, ArcBlasBuildEntry, ArcBlasGeometries, ArcBlasTriangleGeometry,
        ArcTlasPackage, BlasBuildEntry, BlasGeometries, BuildAccelerationStructureError,
        OwnedBlasBuildEntry, OwnedTlasPackage,
    },
    resource::{Blas, BlasCompactState, Labeled, StagingBuffer, Tlas},
    scratch::ScratchBuffer,
    snatch::SnatchGuard,
};
use crate::{lock::RwLockWriteGuard, resource::RawResourceAccess};

struct BlasStore<'a> {
    blas: Arc<Blas>,
    entries: hal::AccelerationStructureEntries<'a, dyn hal::DynBuffer>,
    scratch_buffer_offset: u64,
    update: bool,
}

struct UnsafeTlasStore<'a> {
    tlas: Arc<Tlas>,
    entries: hal::AccelerationStructureEntries<'a, dyn hal::DynBuffer>,
    scratch_buffer_offset: u64,
    update: bool,
}

struct TlasStore<'a> {
    internal: UnsafeTlasStore<'a>,
    /// The copies into the instance buffer, their sources ranges of the
    /// build's staged instance bytes.
    copies: Vec<InstanceCopy>,
}

/// Whether a build of a structure whose update mode is `update_mode` may
/// update it, and how many of the caller's requests for a rebuild it answers.
fn prefers_update(
    update_mode: wgt::AccelerationStructureUpdateMode,
    rebuild_requests: &RebuildRequests,
) -> (bool, u32) {
    let (rebuild, answers) = rebuild_requests.standing();
    let update = update_mode == wgt::AccelerationStructureUpdateMode::PreferUpdate && !rebuild;
    (update, answers)
}

/// A BLAS as it stood before the build a submission carries.
#[derive(Debug)]
struct BlasBefore {
    blas: Arc<Blas>,
    built_index: Option<NonZeroU64>,
    submitted: Option<Arc<[GeometryShape]>>,
    submitted_encode: u64,
    rebuilds: u32,
}

/// A TLAS as it stood before the build a submission carries.
#[derive(Debug)]
struct TlasBefore {
    tlas: Arc<Tlas>,
    built_index: Option<NonZeroU64>,
    dependencies: Arc<[Arc<Blas>]>,
    max_intersection_index: Option<u32>,
    required_intersection_types: Vec<TlasIntersectionType>,
    instances: crate::tlas_instances::BeforeSubmit,
    rebuilds: u32,
}

/// The structures the command buffers of one submission build, as they stood
/// before it.
///
/// A command buffer is checked against the structures the ones before it in
/// the submission build, so each is marked built as its command buffer is
/// checked. A submission is refused whole, for any of its command buffers:
/// [`Self::refuse`] then leaves every structure as it was, and a submission
/// whose command buffers all passed keeps the marks ([`Self::accept`]).
#[derive(Debug, Default)]
pub(crate) struct AsSubmission {
    blas_s: Vec<BlasBefore>,
    tlas_s: Vec<TlasBefore>,
    last_blas_build_command_index: Option<u64>,
}

impl AsSubmission {
    /// Every command buffer passed: a compacted size read of a structure the
    /// submission builds is of the build before, and is asked for again.
    pub(crate) fn accept(&mut self) {
        for before in self.blas_s.drain(..) {
            // A prepare still waiting for its size ends here, before it maps
            // its buffer.
            *before.blas.compacted_state.lock() = BlasCompactState::Idle;
        }
        self.tlas_s.clear();
        self.last_blas_build_command_index = None;
    }

    /// The submission is refused: every structure it was to build is as it was
    /// before, the latest build undone first.
    pub(crate) fn refuse(&mut self, command_indices: &mut CommandIndices) {
        for before in self.tlas_s.drain(..).rev() {
            let tlas = before.tlas;
            tlas.instances.lock().refused(before.instances);
            *tlas.built_index.write() = before.built_index;
            *tlas.dependencies.write() = before.dependencies;
            *tlas.max_intersection_index.write() = before.max_intersection_index;
            *tlas.required_intersection_types.write() = before.required_intersection_types;
            tlas.rebuild_requests.restore(before.rebuilds);
        }
        for before in self.blas_s.drain(..).rev() {
            let blas = before.blas;
            {
                let mut build_state = blas.build_state.lock();
                build_state.submitted = before.submitted;
                build_state.submitted_encode = before.submitted_encode;
            }
            *blas.built_index.write() = before.built_index;
            blas.rebuild_requests.restore(before.rebuilds);
        }
        if let Some(index) = self.last_blas_build_command_index.take() {
            command_indices.last_blas_build_command_index = index;
        }
    }
}

impl super::CommandEncoder {
    fn mark_acceleration_structures_built_inner(
        self: &Arc<Self>,
        blases: &[Arc<Blas>],
        tlases: &[Arc<Tlas>],
    ) -> Result<(), EncoderStateError> {
        profiling::scope!("CommandEncoder::mark_acceleration_structures_built");

        let mut cmd_buf_data = self.data.lock();
        cmd_buf_data.with_buffer(
            crate::command::EncodingApi::Raw,
            |cmd_buf_data| -> Result<(), BuildAccelerationStructureError> {
                let device = &self.device;
                device.check_is_valid()?;
                device.require_acceleration_structures()?;

                let mut build_command = AsBuild::with_capacity(blases.len(), tlases.len());

                for blas in blases {
                    let blas = blas.clone();
                    blas.check_is_valid()?;
                    build_command.blas_s_built.push(BlasBuilt {
                        blas,
                        shape: None,
                        updated: false,
                        encode_index: 0,
                        rebuilds: 0,
                    });
                }

                for tlas in tlases {
                    let tlas = tlas.clone();
                    tlas.check_is_valid()?;
                    build_command.tlas_s_built.push(TlasBuild {
                        tlas,
                        dependencies: Arc::from([]),
                        max_intersection_idx: None,
                        required_intersection_types: Vec::new(),
                        shape: None,
                        updated: false,
                        uploaded: Vec::new(),
                        wrote_whole: false,
                        encode_index: 0,
                        held_at_indices: 0,
                        rebuilds: 0,
                    });
                }

                cmd_buf_data.as_actions.push(AsAction::Build(build_command));
                Ok(())
            },
        )
    }

    pub fn mark_acceleration_structures_built(
        self: &Arc<Self>,
        blases: &[Arc<Blas>],
        tlases: &[Arc<Tlas>],
    ) {
        if let Err(err) = self.mark_acceleration_structures_built_inner(blases, tlases) {
            self.device.handle_error(
                err,
                Some(self.label()),
                "CommandEncoder::mark_acceleration_structures_built",
            );
        }
    }

    fn build_acceleration_structures_inner<'a>(
        self: &Arc<Self>,
        blas_iter: impl Iterator<Item = BlasBuildEntry<'a, Arc<Blas>, Arc<Buffer>>>,
        tlases: Vec<ArcTlasPackage>,
    ) -> Result<(), EncoderStateError> {
        profiling::scope!("CommandEncoder::build_acceleration_structures");

        let mut cmd_buf_data = self.data.lock();

        cmd_buf_data.push_with(|| -> Result<_, BuildAccelerationStructureError> {
            let blas = blas_iter
                .map(|blas_entry| {
                    let geometries = match blas_entry.geometries {
                        BlasGeometries::TriangleGeometries(triangle_geometries) => {
                            let tri_geo = triangle_geometries
                                .map(|tg| {
                                    let vertex_buffer = tg.vertex_buffer;
                                    vertex_buffer.check_is_valid()?;
                                    Ok(ArcBlasTriangleGeometry {
                                        size: tg.size.clone(),
                                        vertex_buffer,
                                        index_buffer: tg
                                            .index_buffer
                                            .map(|index_buffer| -> Result<_, InvalidResourceError> {
                                                index_buffer.check_is_valid()?;
                                                Ok(index_buffer)
                                            })
                                            .transpose()?,
                                        transform_buffer: tg
                                            .transform_buffer
                                            .map(|transform_buffer| -> Result<_, InvalidResourceError> {
                                                transform_buffer.check_is_valid()?;
                                                Ok(transform_buffer)
                                            })
                                            .transpose()?,
                                        first_vertex: tg.first_vertex,
                                        vertex_stride: tg.vertex_stride,
                                        first_index: tg.first_index,
                                        transform_buffer_offset: tg.transform_buffer_offset,
                                    })
                                })
                                .collect::<Result<_, BuildAccelerationStructureError>>()?;
                            ArcBlasGeometries::TriangleGeometries(tri_geo)
                        }
                        BlasGeometries::AabbGeometries(aabb_geometries) => {
                            let aabb_geo = aabb_geometries
                                .map(|ag| {
                                    ag.aabb_buffer.check_is_valid()?;
                                    Ok(ArcBlasAabbGeometry {
                                        size: ag.size.clone(),
                                        stride: ag.stride,
                                        aabb_buffer: ag.aabb_buffer,
                                        primitive_offset: ag.primitive_offset,
                                    })
                                })
                                .collect::<Result<_, BuildAccelerationStructureError>>()?;
                            ArcBlasGeometries::AabbGeometries(aabb_geo)
                        }
                    };
                    let blas = blas_entry.blas;
                    blas.check_is_valid()?;
                    Ok(ArcBlasBuildEntry { blas, geometries })
                })
                .collect::<Result<_, BuildAccelerationStructureError>>()?;

            for tlas_package in &tlases {
                tlas_package.tlas.check_is_valid()?;
                for (_, instance) in &tlas_package.instances {
                    if let Some(instance) = instance {
                        instance.blas.check_is_valid()?;
                    }
                }
            }

            Ok(ArcCommand::BuildAccelerationStructures { blas, tlas: tlases })
        })
    }

    pub fn build_acceleration_structures<'a>(
        self: &Arc<Self>,
        blas_iter: impl Iterator<Item = BlasBuildEntry<'a, Arc<Blas>, Arc<Buffer>>>,
        tlases: Vec<ArcTlasPackage>,
    ) {
        if let Err(err) = self.build_acceleration_structures_inner(blas_iter, tlases) {
            self.device.handle_error(
                err,
                Some(self.label()),
                "CommandEncoder::build_acceleration_structures",
            );
        }
    }
}

pub(crate) fn build_acceleration_structures(
    state: &mut EncodingState,
    blases: Vec<OwnedBlasBuildEntry<ArcReferences>>,
    mut tlases: Vec<OwnedTlasPackage<ArcReferences>>,
) -> Result<(), BuildAccelerationStructureError> {
    profiling::scope!("build_acceleration_structures");
    state.device.require_acceleration_structures()?;

    let mut build_command = AsBuild::with_capacity(blases.len(), tlases.len());
    let mut input_barriers = Vec::<hal::BufferBarrier<dyn hal::DynBuffer>>::new();
    let mut scratch_buffer_blas_size = 0;
    let mut blas_storage = Vec::with_capacity(blases.len());
    iter_blas(
        blases.iter(),
        &mut build_command,
        &mut input_barriers,
        &mut scratch_buffer_blas_size,
        &mut blas_storage,
        state,
    )?;

    let mut scratch_buffer_tlas_size: u64 = 0;
    let mut tlas_storage = Vec::<TlasStore>::with_capacity(tlases.len());
    let mut instance_buffer_staging_source = Vec::<u8>::new();
    let mut instance_bytes = Vec::<u8>::new();

    for package in tlases.iter_mut() {
        profiling::scope!("tlas validation");
        let tlas = &package.tlas;
        state.tracker.tlas_s.insert_single(tlas.clone());

        for (index, instance) in &package.instances {
            if *index >= tlas.max_instance_count {
                return Err(BuildAccelerationStructureError::TlasInstanceIndexOutOfRange(
                    tlas.error_ident(),
                    *index,
                    tlas.max_instance_count,
                ));
            }
            let Some(instance) = instance else { continue };
            if instance.custom_data >= (1u32 << 24u32) {
                return Err(BuildAccelerationStructureError::TlasInvalidCustomData(
                    tlas.error_ident(),
                    *index as usize,
                ));
            }
            if instance.intersection_index >= (1u32 << 24u32) {
                return Err(
                    BuildAccelerationStructureError::TlasInvalidIntersectionIndex(
                        tlas.error_ident(),
                        *index as usize,
                        instance.intersection_index,
                    ),
                );
            } else if instance.intersection_index != 0 {
                state
                    .device
                    .require_features(Features::EXPERIMENTAL_RAY_TRACING_PIPELINES)?;
            }
            let blas = &instance.blas;
            if tlas
                .flags
                .contains(wgpu_types::AccelerationStructureFlags::ALLOW_RAY_HIT_VERTEX_RETURN)
                && !blas
                    .flags
                    .contains(wgpu_types::AccelerationStructureFlags::ALLOW_RAY_HIT_VERTEX_RETURN)
            {
                return Err(
                    BuildAccelerationStructureError::TlasDependentMissingVertexReturn(
                        tlas.error_ident(),
                        blas.error_ident(),
                    ),
                );
            }
        }

        let (prefer_update, rebuilds) = prefers_update(tlas.update_mode, &tlas.rebuild_requests);
        let mut instances = tlas.instances.lock();
        for (index, instance) in core::mem::take(&mut package.instances) {
            match instance {
                Some(instance) => {
                    instance_bytes.clear();
                    state.device.raw().tlas_instance_to_bytes(
                        hal::TlasInstance {
                            transform: instance.transform,
                            custom_data: instance.custom_data,
                            mask: instance.mask,
                            blas_address: instance.blas.handle,
                            pipeline_intersection_data_offset: instance.intersection_index,
                            flags: instance.flags,
                        },
                        &mut instance_bytes,
                    );
                    let intersection = crate::resource::TlasIntersectionType {
                        index: instance.intersection_index,
                        required_intersection_ty: match instance.blas.sizes {
                            wgt::BlasGeometrySizeDescriptors::Triangles { .. } => {
                                crate::ray_tracing_pipeline::RayTracingIntersectionType::Triangle
                            }
                            wgt::BlasGeometrySizeDescriptors::AABBs { .. } => {
                                crate::ray_tracing_pipeline::RayTracingIntersectionType::AABB
                            }
                        },
                    };
                    instances.set(
                        index,
                        Some(Instance {
                            blas: instance.blas,
                            bytes: &instance_bytes,
                            intersection_index: instance.intersection_index,
                            intersection,
                            device_transform: instance.device_transform,
                        }),
                    );
                }
                None => instances.set(index, None),
            }
        }
        let (encode_index, shape, update) = instances.begin_encode(prefer_update);
        let upload = instances.upload();
        let dependencies = instances.dependency_set();
        let max_intersection_idx = instances.max_intersection_index();
        let required_intersection_types = instances.required_intersection_types().collect();
        let instance_count = upload.count;
        drop(instances);

        for blas in dependencies.iter() {
            state.tracker.blas_s.insert_single(blas.clone());
        }

        let scratch_buffer_offset = scratch_buffer_tlas_size;
        let scratch_needed = if update {
            tlas.size_info.update_scratch_size
        } else {
            tlas.size_info.build_scratch_size
        };
        scratch_buffer_tlas_size = scratch_buffer_tlas_size.saturating_add(align_to(
            scratch_needed,
            u64::from(state.device.alignments.ray_tracing_scratch_buffer_alignment),
        ));

        let staged_from = instance_buffer_staging_source.len();
        instance_buffer_staging_source.extend_from_slice(&upload.bytes);
        let copies = upload
            .copies
            .into_iter()
            .map(|copy| InstanceCopy {
                src: copy.src.start + staged_from..copy.src.end + staged_from,
                dst: copy.dst,
            })
            .collect();

        build_command.tlas_s_built.push(TlasBuild {
            tlas: tlas.clone(),
            dependencies,
            max_intersection_idx,
            required_intersection_types,
            shape: Some(shape),
            updated: update,
            uploaded: upload.uploaded,
            wrote_whole: upload.whole,
            encode_index,
            held_at_indices: upload.held_at_indices,
            rebuilds,
        });

        // What the build reads of the instance buffer and the copies do not
        // write (a fresh buffer's gaps) reads as zeros, which place nothing.
        {
            let instance_buffer = &tlas.state()?.instance_buffer;
            let read = u64::from(instance_count) * u64::from(tlas.instance_stride());
            state.buffer_memory_init_actions.extend(
                instance_buffer.initialization_status.read().create_action(
                    instance_buffer,
                    0..read,
                    MemoryInitKind::NeedsInitializedMemory,
                ),
            );
        }

        tlas_storage.push(TlasStore {
            internal: UnsafeTlasStore {
                tlas: tlas.clone(),
                entries: hal::AccelerationStructureEntries::Instances(
                    hal::AccelerationStructureInstances {
                        buffer: Some(tlas.state()?.instance_buffer.try_raw(state.snatch_guard)?),
                        offset: 0,
                        count: instance_count,
                    },
                ),
                scratch_buffer_offset,
                update,
            },
            copies,
        });
    }

    let Some(scratch_size) =
        wgt::BufferSize::new(max(scratch_buffer_blas_size, scratch_buffer_tlas_size))
    else {
        // if the size is zero there is nothing to build
        return Ok(());
    };

    if scratch_size.get() == u64::MAX {
        return Err(crate::device::DeviceError::OutOfMemory.into());
    }

    let scratch_buffer = ScratchBuffer::new(state.device, scratch_size)?;

    let scratch_buffer_barrier = hal::BufferBarrier::<dyn hal::DynBuffer> {
        buffer: scratch_buffer.raw(),
        usage: hal::StateTransition {
            from: BufferUses::ACCELERATION_STRUCTURE_SCRATCH,
            to: BufferUses::ACCELERATION_STRUCTURE_SCRATCH,
        },
    };

    let mut tlas_descriptors = Vec::with_capacity(tlas_storage.len());

    for &TlasStore {
        internal:
            UnsafeTlasStore {
                ref tlas,
                ref entries,
                ref scratch_buffer_offset,
                update,
            },
        ..
    } in &tlas_storage
    {
        let raw = tlas.try_raw(state.snatch_guard)?;
        tlas_descriptors.push(hal::BuildAccelerationStructureDescriptor {
            entries,
            mode: if update {
                hal::AccelerationStructureBuildMode::Update
            } else {
                hal::AccelerationStructureBuildMode::Build
            },
            flags: tlas.flags,
            source_acceleration_structure: update.then_some(raw),
            destination_acceleration_structure: raw,
            scratch_buffer: scratch_buffer.raw(),
            scratch_buffer_offset: *scratch_buffer_offset,
        })
    }

    let blas_present = !blas_storage.is_empty();
    let tlas_present = !tlas_storage.is_empty();

    let raw_encoder = &mut state.raw_encoder;

    let mut blas_s_compactable = Vec::new();
    let mut descriptors = Vec::with_capacity(blases.len());

    for storage in &blas_storage {
        descriptors.push(map_blas(
            storage,
            scratch_buffer.raw(),
            state.snatch_guard,
            &mut blas_s_compactable,
        )?);
    }

    build_blas(
        *raw_encoder,
        blas_present,
        tlas_present,
        input_barriers,
        &descriptors,
        scratch_buffer_barrier,
        blas_s_compactable,
    );

    if tlas_present {
        let staging_buffer = if !instance_buffer_staging_source.is_empty() {
            let mut staging_buffer = StagingBuffer::new(
                state.device,
                wgt::BufferSize::new(instance_buffer_staging_source.len() as u64).unwrap(),
            )?;
            staging_buffer.write_exact(&instance_buffer_staging_source);
            let flushed = staging_buffer.flush();
            Some(flushed)
        } else {
            None
        };

        unsafe {
            if let Some(ref staging_buffer) = staging_buffer {
                raw_encoder.transition_buffers(&[hal::BufferBarrier::<dyn hal::DynBuffer> {
                    buffer: staging_buffer.raw(),
                    usage: hal::StateTransition {
                        from: BufferUses::MAP_WRITE,
                        to: BufferUses::COPY_SRC,
                    },
                }]);
            }
        }

        // The instance buffer is tracked like any other buffer (a pass may
        // write the transforms of the instances the device places), so its
        // states follow the tracker: the copies write it, then the build
        // reads it.
        let mut instance_buffer_barriers = Vec::new();
        for &TlasStore {
            internal: UnsafeTlasStore { ref tlas, .. },
            ref copies,
        } in &tlas_storage
        {
            let regions: Vec<hal::BufferCopy> = copies
                .iter()
                .filter_map(|copy| {
                    Some(hal::BufferCopy {
                        src_offset: copy.src.start as u64,
                        dst_offset: copy.dst,
                        size: wgt::BufferSize::new((copy.src.end - copy.src.start) as u64)?,
                    })
                })
                .collect();
            let instance_buffer = &tlas.state()?.instance_buffer;
            let instance_raw = instance_buffer.try_raw(state.snatch_guard)?;
            if !regions.is_empty() {
                let pending = state
                    .tracker
                    .buffers
                    .set_single(instance_buffer, BufferUses::COPY_DST);
                unsafe {
                    if let Some(barrier) = pending
                        .map(|pending| pending.into_hal(instance_buffer, state.snatch_guard))
                    {
                        state.raw_encoder.transition_buffers(&[barrier]);
                    }
                    state.raw_encoder.copy_buffer_to_buffer(
                        staging_buffer.as_ref().unwrap().raw(),
                        instance_raw,
                        &regions,
                    );
                }
            }
            let pending = state.tracker.buffers.set_single(
                instance_buffer,
                BufferUses::TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT,
            );
            instance_buffer_barriers.extend(
                pending.map(|pending| pending.into_hal(instance_buffer, state.snatch_guard)),
            );
        }

        let raw_encoder = &mut state.raw_encoder;
        unsafe {
            raw_encoder.transition_buffers(&instance_buffer_barriers);

            raw_encoder.build_acceleration_structures(&tlas_descriptors);

            raw_encoder.place_acceleration_structure_barrier(hal::AccelerationStructureBarrier {
                usage: hal::StateTransition {
                    from: hal::AccelerationStructureUses::BUILD_OUTPUT,
                    to: hal::AccelerationStructureUses::SHADER_INPUT,
                },
            });
        }

        if let Some(staging_buffer) = staging_buffer {
            state
                .temp_resources
                .push(TempResource::StagingBuffer(staging_buffer));
        }
    }

    state
        .temp_resources
        .push(TempResource::ScratchBuffer(scratch_buffer));

    state.as_actions.push(AsAction::Build(build_command));

    Ok(())
}

impl CommandBufferMutable {
    /// Checks the structures the command buffer builds and reads, and marks
    /// the ones it builds as built, stating in `submission` how each stood
    /// before.
    pub(crate) fn validate_acceleration_structure_actions(
        &self,
        snatch_guard: &SnatchGuard,
        command_index_guard: &mut RwLockWriteGuard<CommandIndices>,
        submission: &mut AsSubmission,
    ) -> Result<(), ValidateAsActionsError> {
        profiling::scope!("CommandEncoder::[submission]::validate_as_actions");
        for action in &self.as_actions {
            match action {
                AsAction::Build(build) => {
                    let build_command_index = NonZeroU64::new(
                        command_index_guard.next_acceleration_structure_build_command_index,
                    )
                    .unwrap();

                    command_index_guard.next_acceleration_structure_build_command_index += 1;
                    if !build.blas_s_built.is_empty() {
                        submission
                            .last_blas_build_command_index
                            .get_or_insert(command_index_guard.last_blas_build_command_index);
                        command_index_guard.last_blas_build_command_index =
                            build_command_index.get();
                    }
                    for BlasBuilt {
                        blas,
                        shape,
                        updated,
                        encode_index,
                        rebuilds,
                    } in build.blas_s_built.iter()
                    {
                        // A structure made by a compaction is refused as a
                        // build's destination when the build is encoded.
                        debug_assert!(!matches!(
                            *blas.compacted_state.lock(),
                            BlasCompactState::Compacted
                        ));
                        let (submitted, submitted_encode) = {
                            let mut build_state = blas.build_state.lock();
                            if *updated && build_state.submitted.as_deref() != shape.as_deref() {
                                return Err(ValidateAsActionsError::UpdateSourceMismatch(
                                    blas.error_ident(),
                                ));
                            }
                            let submitted =
                                core::mem::replace(&mut build_state.submitted, shape.clone());
                            if shape.is_none() {
                                build_state.encoded = None;
                            }
                            let submitted_encode = build_state.submitted_encode;
                            build_state.submitted_encode = submitted_encode.max(*encode_index);
                            (submitted, submitted_encode)
                        };
                        let built_index = blas.built_index.write().replace(build_command_index);
                        submission.blas_s.push(BlasBefore {
                            blas: blas.clone(),
                            built_index,
                            submitted,
                            submitted_encode,
                            rebuilds: blas.rebuild_requests.answer(*rebuilds),
                        });
                    }

                    for tlas_build in build.tlas_s_built.iter() {
                        // A structure once built stays built, so the set the
                        // TLAS's last submitted build was checked against holds
                        // only built structures: a build placing that same set
                        // (its instances moved, none placing another
                        // structure) is not checked again.
                        let checked = Arc::ptr_eq(
                            &tlas_build.dependencies,
                            &tlas_build.tlas.dependencies.read(),
                        );
                        if !checked {
                            for blas in tlas_build.dependencies.iter() {
                                if blas.built_index.read().is_none() {
                                    return Err(ValidateAsActionsError::UsedUnbuiltBlas(
                                        blas.error_ident(),
                                        tlas_build.tlas.error_ident(),
                                    ));
                                }
                            }
                        }
                        let instances = {
                            let mut instances = tlas_build.tlas.instances.lock();
                            let before = instances.before_submit();
                            if tlas_build.shape.is_none() {
                                instances.marked_built();
                            } else if !instances.submitted(tlas_build.into()) {
                                return Err(ValidateAsActionsError::UpdateSourceMismatch(
                                    tlas_build.tlas.error_ident(),
                                ));
                            }
                            before
                        };
                        // Each lock is let go of before the next is taken.
                        let tlas = &tlas_build.tlas;
                        let built_index = tlas.built_index.write().replace(build_command_index);
                        let dependencies = core::mem::replace(
                            &mut *tlas.dependencies.write(),
                            tlas_build.dependencies.clone(),
                        );
                        let max_intersection_index = core::mem::replace(
                            &mut *tlas.max_intersection_index.write(),
                            tlas_build.max_intersection_idx,
                        );
                        let required_intersection_types = core::mem::replace(
                            &mut *tlas.required_intersection_types.write(),
                            tlas_build.required_intersection_types.clone(),
                        );
                        submission.tlas_s.push(TlasBefore {
                            tlas: tlas.clone(),
                            built_index,
                            dependencies,
                            max_intersection_index,
                            required_intersection_types,
                            instances,
                            rebuilds: tlas.rebuild_requests.answer(tlas_build.rebuilds),
                        });
                    }
                }
                AsAction::BindTlas(tlas) => {
                    let tlas_build_index = tlas.built_index.read();
                    let Some(tlas_built) = *tlas_build_index else {
                        return Err(ValidateAsActionsError::UsedUnbuiltTlas(tlas.error_ident()));
                    };
                    // Every structure the TLAS places was built when its build
                    // was checked. While no structure was built after the TLAS,
                    // none it places can be newer than it, and a structure the
                    // TLAS holds is not destroyed while it holds it: a bind
                    // costs the same whatever the TLAS places.
                    if command_index_guard.last_blas_build_command_index <= tlas_built.get() {
                        continue;
                    }
                    let dependencies = tlas.dependencies.read();
                    for blas in dependencies.iter() {
                        let blas_build_index = *blas.built_index.read();
                        if blas_build_index.is_none() {
                            return Err(ValidateAsActionsError::UsedUnbuiltBlas(
                                tlas.error_ident(),
                                blas.error_ident(),
                            ));
                        }
                        if blas_build_index.unwrap() > tlas_build_index.unwrap() {
                            return Err(ValidateAsActionsError::BlasNewerThenTlas(
                                blas.error_ident(),
                                tlas.error_ident(),
                            ));
                        }
                        blas.try_raw(snatch_guard)?;
                    }
                }
                AsAction::TraceTlas(tlas, intersection_types) => {
                    let current_max = tlas.max_intersection_index.read();

                    let max_intersection_len = u32::try_from(intersection_types.len())
                        .expect("should be smaller than a u32");

                    if let Some(current_max) = *current_max {
                        if current_max >= max_intersection_len {
                            return Err(ValidateAsActionsError::TlasIntersectionInvalid(
                                tlas.error_ident(),
                                current_max,
                                max_intersection_len,
                            ));
                        }
                    }
                    drop(current_max);

                    let required_intersection_types = tlas.required_intersection_types.read();

                    for intersection_ty in required_intersection_types.iter() {
                        let Ok(index) = usize::try_from(intersection_ty.index) else {
                            return Err(
                                ValidateAsActionsError::TlasInstancesIntersectionIndicesDiffer(
                                    tlas.error_ident(),
                                    intersection_ty.required_intersection_ty,
                                    intersection_ty.index,
                                    None,
                                ),
                            );
                        };
                        match intersection_types.get(index) {
                            Some(ty) => {
                                if *ty != intersection_ty.required_intersection_ty {
                                    return Err(ValidateAsActionsError::TlasInstancesIntersectionIndicesDiffer(tlas.error_ident(), intersection_ty.required_intersection_ty, intersection_ty.index, Some(*ty)));
                                }
                            }
                            None => {
                                return Err(
                                    ValidateAsActionsError::TlasInstancesIntersectionIndicesDiffer(
                                        tlas.error_ident(),
                                        intersection_ty.required_intersection_ty,
                                        intersection_ty.index,
                                        None,
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Hand the backend the bottom-level structures the command buffer's
    /// builds and bound TLASes reach, for a backend that has to make them
    /// resident itself (Metal's residency sets). Every other backend's
    /// traversal reaches them through the TLAS, and is handed none. A TLAS bound
    /// several times is read once.
    pub(crate) fn set_acceleration_structure_dependencies(
        &self,
        snatch_guard: &SnatchGuard,
        backend: wgt::Backend,
    ) {
        profiling::scope!("CommandEncoder::[submission]::set_acceleration_structure_dependencies");
        if backend != wgt::Backend::Metal {
            return;
        }
        let mut dependencies = Vec::new();
        let mut bound: Vec<*const Tlas> = Vec::new();
        for action in &self.as_actions {
            match action {
                AsAction::Build(build) => {
                    dependencies.extend(build.blas_s_built.iter().map(|built| built.blas.clone()));
                }
                AsAction::BindTlas(tlas) => {
                    if bound.contains(&Arc::as_ptr(tlas)) {
                        continue;
                    }
                    bound.push(Arc::as_ptr(tlas));
                    dependencies.extend(tlas.dependencies.read().iter().map(Arc::clone));
                }
                // Any tlas traced against must also be bound.
                AsAction::TraceTlas(..) => {}
            }
        }

        let raw_dependencies = dependencies
            .iter()
            .flat_map(|blas| blas.raw(snatch_guard))
            .collect::<Vec<_>>();

        if !dependencies.is_empty() {
            unsafe {
                self.encoder
                    .raw
                    .set_acceleration_structure_dependencies(&self.encoder.list, &raw_dependencies);
            }
        }
    }
}

///iterates over the blas iterator, and it's geometry, pushing the buffers into a storage vector (and also some validation).
fn iter_blas<'snatch_guard: 'buffers, 'buffers>(
    blas_iter: impl Iterator<Item = &'buffers OwnedBlasBuildEntry<ArcReferences>>,
    build_command: &mut AsBuild,
    input_barriers: &mut Vec<hal::BufferBarrier<'buffers, dyn hal::DynBuffer>>,
    scratch_buffer_blas_size: &mut u64,
    blas_storage: &mut Vec<BlasStore<'buffers>>,
    state: &mut EncodingState<'snatch_guard, '_>,
) -> Result<(), BuildAccelerationStructureError> {
    for entry in blas_iter {
        let blas = &entry.blas;
        state.tracker.blas_s.insert_single(blas.clone());

        let mut shape = Vec::<GeometryShape>::new();

        match &entry.geometries {
            ArcBlasGeometries::TriangleGeometries(triangle_geometries) => {
                let mut triangle_entries =
                    Vec::<hal::AccelerationStructureTriangles<dyn hal::DynBuffer>>::new();

                for (i, mesh) in triangle_geometries.iter().enumerate() {
                    let size_desc = match &blas.sizes {
                        wgt::BlasGeometrySizeDescriptors::Triangles { descriptors } => descriptors,
                        _ => {
                            return Err(BuildAccelerationStructureError::BlasGeometryKindMismatch(
                                blas.error_ident(),
                            ));
                        }
                    };
                    if i >= size_desc.len() {
                        return Err(BuildAccelerationStructureError::IncompatibleBlasBuildSizes(
                            blas.error_ident(),
                        ));
                    }
                    let size_desc = &size_desc[i];

                    if size_desc.flags != mesh.size.flags {
                        return Err(BuildAccelerationStructureError::IncompatibleBlasFlags(
                            blas.error_ident(),
                            size_desc.flags,
                            mesh.size.flags,
                        ));
                    }

                    if size_desc.vertex_count < mesh.size.vertex_count {
                        return Err(
                            BuildAccelerationStructureError::IncompatibleBlasVertexCount(
                                blas.error_ident(),
                                size_desc.vertex_count,
                                mesh.size.vertex_count,
                            ),
                        );
                    }

                    if size_desc.vertex_format != mesh.size.vertex_format {
                        return Err(BuildAccelerationStructureError::DifferentBlasVertexFormats(
                            blas.error_ident(),
                            size_desc.vertex_format,
                            mesh.size.vertex_format,
                        ));
                    }

                    if size_desc
                        .vertex_format
                        .min_acceleration_structure_vertex_stride()
                        > mesh.vertex_stride
                    {
                        return Err(BuildAccelerationStructureError::VertexStrideTooSmall(
                            blas.error_ident(),
                            size_desc
                                .vertex_format
                                .min_acceleration_structure_vertex_stride(),
                            mesh.vertex_stride,
                        ));
                    }

                    if mesh.vertex_stride
                        % size_desc
                            .vertex_format
                            .acceleration_structure_stride_alignment()
                        != 0
                    {
                        return Err(BuildAccelerationStructureError::VertexStrideUnaligned(
                            blas.error_ident(),
                            size_desc
                                .vertex_format
                                .acceleration_structure_stride_alignment(),
                            mesh.vertex_stride,
                        ));
                    }

                    match (size_desc.index_count, mesh.size.index_count) {
                        (Some(_), None) | (None, Some(_)) => {
                            return Err(
                                BuildAccelerationStructureError::BlasIndexCountProvidedMismatch(
                                    blas.error_ident(),
                                ),
                            )
                        }
                        (Some(create), Some(build)) if create < build => {
                            return Err(
                                BuildAccelerationStructureError::IncompatibleBlasIndexCount(
                                    blas.error_ident(),
                                    create,
                                    build,
                                ),
                            )
                        }
                        _ => {}
                    }

                    if size_desc.index_format != mesh.size.index_format {
                        return Err(BuildAccelerationStructureError::DifferentBlasIndexFormats(
                            blas.error_ident(),
                            size_desc.index_format,
                            mesh.size.index_format,
                        ));
                    }

                    if size_desc.index_count.is_some() && mesh.index_buffer.is_none() {
                        return Err(BuildAccelerationStructureError::MissingIndexBuffer(
                            blas.error_ident(),
                        ));
                    }
                    let vertex_buffer = mesh.vertex_buffer.clone();
                    let vertex_pending = state.tracker.buffers.set_single(
                        &vertex_buffer,
                        BufferUses::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT,
                    );
                    let vertex_buffer = {
                        let vertex_raw = mesh.vertex_buffer.as_ref().try_raw(state.snatch_guard)?;
                        let vertex_buffer = &mesh.vertex_buffer;
                        vertex_buffer.check_usage(BufferUsages::BLAS_INPUT)?;

                        if let Some(barrier) = vertex_pending.map(|pending| {
                            pending.into_hal(vertex_buffer.as_ref(), state.snatch_guard)
                        }) {
                            input_barriers.push(barrier);
                        }
                        if u64::from(mesh.size.vertex_count)
                            .checked_add(u64::from(mesh.first_vertex))
                            .and_then(|end_vertex| end_vertex.checked_mul(mesh.vertex_stride))
                            .is_none_or(|end| vertex_buffer.size < end)
                        {
                            return Err(BuildAccelerationStructureError::InsufficientBufferSize {
                                buffer_ident: vertex_buffer.error_ident(),
                                offset: u64::from(mesh.first_vertex)
                                    .saturating_mul(mesh.vertex_stride),
                                region_size: u64::from(mesh.size.vertex_count)
                                    .saturating_mul(mesh.vertex_stride),
                                buffer_size: vertex_buffer.size,
                            });
                        }
                        let vertex_buffer_offset = mesh.first_vertex as u64 * mesh.vertex_stride;
                        state.buffer_memory_init_actions.extend(
                            vertex_buffer.initialization_status.read().create_action(
                                vertex_buffer,
                                vertex_buffer_offset
                                    ..(vertex_buffer_offset
                                        + mesh.size.vertex_count as u64 * mesh.vertex_stride),
                                MemoryInitKind::NeedsInitializedMemory,
                            ),
                        );
                        vertex_raw
                    };
                    let index_buffer = if let Some(ref index_buffer) = mesh.index_buffer {
                        if mesh.first_index.is_none()
                            || mesh.size.index_count.is_none()
                            || mesh.size.index_count.is_none()
                        {
                            return Err(BuildAccelerationStructureError::MissingAssociatedData(
                                index_buffer.error_ident(),
                            ));
                        }
                        let index_pending = state.tracker.buffers.set_single(
                            index_buffer,
                            BufferUses::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT,
                        );
                        let index_raw = index_buffer.try_raw(state.snatch_guard)?;
                        index_buffer.check_usage(BufferUsages::BLAS_INPUT)?;

                        if let Some(barrier) = index_pending.map(|pending| {
                            pending.into_hal(index_buffer.as_ref(), state.snatch_guard)
                        }) {
                            input_barriers.push(barrier);
                        }
                        let index_stride = mesh.size.index_format.unwrap().byte_size();
                        // `hal::AccelerationStructureTriangleIndices` accepts only `u32` offset
                        let Some(vertex_offset) =
                            mesh.first_index.unwrap().checked_mul(index_stride)
                        else {
                            return Err(BuildAccelerationStructureError::OffsetLimitedTo4GB {
                                buffer_ident: index_buffer.error_ident(),
                                offset: u64::from(mesh.first_index.unwrap())
                                    .saturating_mul(u64::from(index_stride)),
                                count: u64::from(mesh.first_index.unwrap()),
                                stride: u64::from(index_stride),
                            });
                        };
                        let Some(indexes_size) =
                            mesh.size.index_count.unwrap().checked_mul(index_stride)
                        else {
                            return Err(BuildAccelerationStructureError::OffsetLimitedTo4GB {
                                buffer_ident: index_buffer.error_ident(),
                                offset: u64::from(mesh.size.index_count.unwrap())
                                    .saturating_mul(u64::from(index_stride)),
                                count: u64::from(mesh.size.index_count.unwrap()),
                                stride: u64::from(index_stride),
                            });
                        };

                        if mesh.size.index_count.unwrap() % 3 != 0 {
                            return Err(BuildAccelerationStructureError::InvalidIndexCount(
                                index_buffer.error_ident(),
                                mesh.size.index_count.unwrap(),
                            ));
                        }
                        if index_buffer.size < u64::from(vertex_offset)
                            || index_buffer.size - u64::from(vertex_offset)
                                < u64::from(indexes_size)
                        {
                            return Err(BuildAccelerationStructureError::InsufficientBufferSize {
                                buffer_ident: index_buffer.error_ident(),
                                offset: u64::from(vertex_offset),
                                region_size: u64::from(indexes_size),
                                buffer_size: index_buffer.size,
                            });
                        }

                        state.buffer_memory_init_actions.extend(
                            index_buffer.initialization_status.read().create_action(
                                index_buffer,
                                u64::from(vertex_offset)
                                    ..(u64::from(vertex_offset) + u64::from(indexes_size)),
                                MemoryInitKind::NeedsInitializedMemory,
                            ),
                        );
                        Some((index_raw, vertex_offset))
                    } else {
                        None
                    };
                    let transform_buffer = if let Some(ref transform_buffer) = mesh.transform_buffer
                    {
                        if !blas
                            .flags
                            .contains(wgt::AccelerationStructureFlags::USE_TRANSFORM)
                        {
                            return Err(BuildAccelerationStructureError::UseTransformMissing(
                                blas.error_ident(),
                            ));
                        }
                        if mesh.transform_buffer_offset.is_none() {
                            return Err(BuildAccelerationStructureError::MissingAssociatedData(
                                transform_buffer.error_ident(),
                            ));
                        }
                        let transform_pending = state.tracker.buffers.set_single(
                            transform_buffer,
                            BufferUses::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT,
                        );
                        if mesh.transform_buffer_offset.is_none() {
                            return Err(BuildAccelerationStructureError::MissingAssociatedData(
                                transform_buffer.error_ident(),
                            ));
                        }
                        let transform_raw = transform_buffer.try_raw(state.snatch_guard)?;
                        transform_buffer.check_usage(BufferUsages::BLAS_INPUT)?;

                        if let Some(barrier) = transform_pending.map(|pending| {
                            pending.into_hal(transform_buffer.as_ref(), state.snatch_guard)
                        }) {
                            input_barriers.push(barrier);
                        }

                        // `hal::AccelerationStructureTriangleTransform` accepts only `u32` offset
                        let Ok(offset) = u32::try_from(mesh.transform_buffer_offset.unwrap())
                        else {
                            return Err(BuildAccelerationStructureError::OffsetLimitedTo4GB {
                                buffer_ident: transform_buffer.error_ident(),
                                offset: mesh.transform_buffer_offset.unwrap(),
                                count: mesh.transform_buffer_offset.unwrap(),
                                stride: 1,
                            });
                        };

                        if offset % wgt::TRANSFORM_BUFFER_ALIGNMENT as u32 != 0 {
                            return Err(
                                BuildAccelerationStructureError::UnalignedTransformBufferOffset(
                                    transform_buffer.error_ident(),
                                ),
                            );
                        }
                        if transform_buffer.size < 48
                            || transform_buffer.size - 48 < u64::from(offset)
                        {
                            return Err(BuildAccelerationStructureError::InsufficientBufferSize {
                                buffer_ident: transform_buffer.error_ident(),
                                region_size: 48,
                                offset: u64::from(offset),
                                buffer_size: transform_buffer.size,
                            });
                        }
                        state.buffer_memory_init_actions.extend(
                            transform_buffer.initialization_status.read().create_action(
                                transform_buffer,
                                u64::from(offset)..(u64::from(offset) + 48),
                                MemoryInitKind::NeedsInitializedMemory,
                            ),
                        );
                        Some((transform_raw, offset))
                    } else {
                        if blas
                            .flags
                            .contains(wgt::AccelerationStructureFlags::USE_TRANSFORM)
                        {
                            return Err(BuildAccelerationStructureError::TransformMissing(
                                blas.error_ident(),
                            ));
                        }
                        None
                    };

                    shape.push(GeometryShape {
                        aabbs: false,
                        vertex_count: mesh.size.vertex_count,
                        index_count: mesh.size.index_count,
                        primitive_count: mesh
                            .size
                            .index_count
                            .unwrap_or(mesh.size.vertex_count)
                            / 3,
                        transform: mesh.transform_buffer.is_some(),
                        flags: mesh.size.flags,
                    });
                    let triangles = hal::AccelerationStructureTriangles {
                        vertex_buffer: Some(vertex_buffer),
                        vertex_format: mesh.size.vertex_format,
                        first_vertex: mesh.first_vertex,
                        vertex_count: mesh.size.vertex_count,
                        vertex_stride: mesh.vertex_stride,
                        indices: index_buffer.map(|(index_raw, vertex_offset)| {
                            hal::AccelerationStructureTriangleIndices::<dyn hal::DynBuffer> {
                                format: mesh.size.index_format.unwrap(),
                                buffer: Some(index_raw),
                                offset: vertex_offset,
                                count: mesh.size.index_count.unwrap(),
                            }
                        }),
                        transform: transform_buffer.map(|(transform_raw, offset)| {
                            hal::AccelerationStructureTriangleTransform {
                                buffer: transform_raw,
                                offset,
                            }
                        }),
                        flags: mesh.size.flags,
                    };
                    triangle_entries.push(triangles);
                }

                blas_storage.push(BlasStore {
                    blas: blas.clone(),
                    entries: hal::AccelerationStructureEntries::Triangles(triangle_entries),
                    scratch_buffer_offset: 0,
                    update: false,
                });
            }
            ArcBlasGeometries::AabbGeometries(aabb_geometries) => {
                let mut aabb_entries =
                    Vec::<hal::AccelerationStructureAABBs<dyn hal::DynBuffer>>::new();

                for (i, aabb) in aabb_geometries.iter().enumerate() {
                    let size_desc = match &blas.sizes {
                        wgt::BlasGeometrySizeDescriptors::AABBs { descriptors } => descriptors,
                        _ => {
                            return Err(BuildAccelerationStructureError::BlasGeometryKindMismatch(
                                blas.error_ident(),
                            ));
                        }
                    };
                    if i >= size_desc.len() {
                        return Err(BuildAccelerationStructureError::IncompatibleBlasBuildSizes(
                            blas.error_ident(),
                        ));
                    }
                    let size_desc = &size_desc[i];

                    if size_desc.flags != aabb.size.flags {
                        return Err(BuildAccelerationStructureError::IncompatibleBlasFlags(
                            blas.error_ident(),
                            size_desc.flags,
                            aabb.size.flags,
                        ));
                    }

                    if size_desc.primitive_count < aabb.size.primitive_count {
                        return Err(
                            BuildAccelerationStructureError::IncompatibleBlasAabbPrimitiveCount(
                                blas.error_ident(),
                                size_desc.primitive_count,
                                aabb.size.primitive_count,
                            ),
                        );
                    }

                    if aabb.primitive_offset % 8 != 0 {
                        return Err(
                            BuildAccelerationStructureError::UnalignedAabbPrimitiveOffset(
                                blas.error_ident(),
                            ),
                        );
                    }

                    if aabb.stride < wgt::AABB_GEOMETRY_MIN_STRIDE || aabb.stride % 8 != 0 {
                        return Err(BuildAccelerationStructureError::InvalidAabbStride(
                            blas.error_ident(),
                            aabb.stride,
                        ));
                    }

                    let aabb_buffer = aabb.aabb_buffer.clone();
                    let aabb_pending = state.tracker.buffers.set_single(
                        &aabb_buffer,
                        BufferUses::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT,
                    );
                    let aabb_raw = {
                        let aabb_raw = aabb.aabb_buffer.as_ref().try_raw(state.snatch_guard)?;
                        let aabb_buffer = &aabb.aabb_buffer;
                        aabb_buffer.check_usage(BufferUsages::BLAS_INPUT)?;

                        if let Some(barrier) = aabb_pending.map(|pending| {
                            pending.into_hal(aabb_buffer.as_ref(), state.snatch_guard)
                        }) {
                            input_barriers.push(barrier);
                        }

                        // `hal::AccelerationStructureAABBs` accepts only `u32` offset
                        let Some(aabb_size) = u32::try_from(aabb.stride)
                            .ok()
                            .and_then(|stride| aabb.size.primitive_count.checked_mul(stride))
                        else {
                            return Err(BuildAccelerationStructureError::OffsetLimitedTo4GB {
                                buffer_ident: aabb_buffer.error_ident(),
                                offset: u64::from(aabb.size.primitive_count)
                                    .saturating_mul(aabb.stride),
                                count: u64::from(aabb.size.primitive_count),
                                stride: aabb.stride,
                            });
                        };

                        if aabb_buffer.size < u64::from(aabb.primitive_offset)
                            || aabb_buffer.size - u64::from(aabb.primitive_offset)
                                < u64::from(aabb_size)
                        {
                            return Err(BuildAccelerationStructureError::InsufficientBufferSize {
                                buffer_ident: aabb_buffer.error_ident(),
                                region_size: u64::from(aabb_size),
                                offset: u64::from(aabb.primitive_offset),
                                buffer_size: aabb_buffer.size,
                            });
                        }

                        state.buffer_memory_init_actions.extend(
                            aabb_buffer.initialization_status.read().create_action(
                                aabb_buffer,
                                u64::from(aabb.primitive_offset)
                                    ..u64::from(aabb.primitive_offset) + u64::from(aabb_size),
                                MemoryInitKind::NeedsInitializedMemory,
                            ),
                        );
                        aabb_raw
                    };

                    shape.push(GeometryShape {
                        aabbs: true,
                        vertex_count: 0,
                        index_count: None,
                        primitive_count: aabb.size.primitive_count,
                        transform: false,
                        flags: aabb.size.flags,
                    });
                    aabb_entries.push(hal::AccelerationStructureAABBs {
                        buffer: Some(aabb_raw),
                        offset: aabb.primitive_offset,
                        count: aabb.size.primitive_count,
                        stride: aabb.stride,
                        flags: aabb.size.flags,
                    });
                }

                blas_storage.push(BlasStore {
                    blas: blas.clone(),
                    entries: hal::AccelerationStructureEntries::AABBs(aabb_entries),
                    scratch_buffer_offset: 0,
                    update: false,
                });
            }
        }

        let shape: Arc<[GeometryShape]> = shape.into();
        let (prefer_update, rebuilds) = prefers_update(blas.update_mode, &blas.rebuild_requests);
        let (update, encode_index) = {
            let mut build_state = blas.build_state.lock();
            let update = prefer_update
                && build_state.submitted.as_deref() == Some(&*shape)
                && build_state.encoded.as_deref() == Some(&*shape);
            build_state.encoded = Some(shape.clone());
            build_state.encode_count += 1;
            (update, build_state.encode_count)
        };
        let store = blas_storage.last_mut().unwrap();
        store.update = update;
        store.scratch_buffer_offset = *scratch_buffer_blas_size;
        *scratch_buffer_blas_size = scratch_buffer_blas_size.saturating_add(align_to(
            if update {
                blas.size_info.update_scratch_size
            } else {
                blas.size_info.build_scratch_size
            },
            u64::from(state.device.alignments.ray_tracing_scratch_buffer_alignment),
        ));
        build_command.blas_s_built.push(BlasBuilt {
            blas: blas.clone(),
            shape: Some(shape),
            updated: update,
            encode_index,
            rebuilds,
        });
    }
    Ok(())
}

fn map_blas<'a>(
    storage: &'a BlasStore<'_>,
    scratch_buffer: &'a dyn hal::DynBuffer,
    snatch_guard: &'a SnatchGuard,
    blases_compactable: &mut Vec<(
        &'a dyn hal::DynBuffer,
        &'a dyn hal::DynAccelerationStructure,
    )>,
) -> Result<
    hal::BuildAccelerationStructureDescriptor<
        'a,
        dyn hal::DynBuffer,
        dyn hal::DynAccelerationStructure,
    >,
    BuildAccelerationStructureError,
> {
    let BlasStore {
        blas,
        entries,
        scratch_buffer_offset,
        update,
    } = storage;
    let raw = blas.try_raw(snatch_guard)?;

    let state_lock = blas.compacted_state.lock();
    if let BlasCompactState::Compacted = *state_lock {
        return Err(BuildAccelerationStructureError::CompactedBlas(
            blas.error_ident(),
        ));
    }

    if blas
        .flags
        .contains(wgpu_types::AccelerationStructureFlags::ALLOW_COMPACTION)
    {
        blases_compactable.push((blas.compaction_buffer.as_ref().unwrap().as_ref(), raw));
    }
    Ok(hal::BuildAccelerationStructureDescriptor {
        entries,
        mode: if *update {
            hal::AccelerationStructureBuildMode::Update
        } else {
            hal::AccelerationStructureBuildMode::Build
        },
        flags: blas.flags,
        source_acceleration_structure: update.then_some(raw),
        destination_acceleration_structure: raw,
        scratch_buffer,
        scratch_buffer_offset: *scratch_buffer_offset,
    })
}

fn build_blas<'a>(
    cmd_buf_raw: &mut dyn hal::DynCommandEncoder,
    blas_present: bool,
    tlas_present: bool,
    input_barriers: Vec<hal::BufferBarrier<dyn hal::DynBuffer>>,
    blas_descriptors: &[hal::BuildAccelerationStructureDescriptor<
        'a,
        dyn hal::DynBuffer,
        dyn hal::DynAccelerationStructure,
    >],
    scratch_buffer_barrier: hal::BufferBarrier<dyn hal::DynBuffer>,
    blas_s_for_compaction: Vec<(
        &'a dyn hal::DynBuffer,
        &'a dyn hal::DynAccelerationStructure,
    )>,
) {
    unsafe {
        cmd_buf_raw.transition_buffers(&input_barriers);
    }

    if blas_present {
        unsafe {
            // A build writes its structure in place, so it waits for everything
            // that reads what the structure held: the builds of the TLASes over
            // it, the shaders tracing them, and its compaction.
            cmd_buf_raw.place_acceleration_structure_barrier(hal::AccelerationStructureBarrier {
                usage: hal::StateTransition {
                    from: hal::AccelerationStructureUses::BUILD_INPUT
                        | hal::AccelerationStructureUses::SHADER_INPUT
                        | hal::AccelerationStructureUses::QUERY_INPUT
                        | hal::AccelerationStructureUses::COPY_SRC,
                    to: hal::AccelerationStructureUses::BUILD_OUTPUT,
                },
            });

            cmd_buf_raw.build_acceleration_structures(blas_descriptors);
        }
    }

    if blas_present && tlas_present {
        unsafe {
            cmd_buf_raw.transition_buffers(&[scratch_buffer_barrier]);
        }
    }

    let mut source_usage = hal::AccelerationStructureUses::empty();
    let mut destination_usage = hal::AccelerationStructureUses::empty();
    if !blas_s_for_compaction.is_empty() {
        let size_barriers = |to| {
            blas_s_for_compaction
                .iter()
                .map(|&(buffer, _)| hal::BufferBarrier {
                    buffer,
                    usage: hal::StateTransition {
                        from: BufferUses::ACCELERATION_STRUCTURE_QUERY,
                        to,
                    },
                })
                .collect::<Vec<_>>()
        };
        unsafe {
            // The compacted size is the built structure's, so its query waits
            // for the build.
            cmd_buf_raw.place_acceleration_structure_barrier(hal::AccelerationStructureBarrier {
                usage: hal::StateTransition {
                    from: hal::AccelerationStructureUses::BUILD_OUTPUT,
                    to: hal::AccelerationStructureUses::QUERY_INPUT,
                },
            });
            cmd_buf_raw
                .transition_buffers(&size_barriers(BufferUses::ACCELERATION_STRUCTURE_QUERY));
            for &(buffer, blas) in &blas_s_for_compaction {
                cmd_buf_raw.read_acceleration_structure_compact_size(blas, buffer);
            }
            // The host reads the sizes once the submission is done.
            cmd_buf_raw.transition_buffers(&size_barriers(BufferUses::MAP_READ));
        }
        destination_usage |= hal::AccelerationStructureUses::COPY_SRC;
    }

    if blas_present {
        source_usage |= hal::AccelerationStructureUses::BUILD_OUTPUT;
        destination_usage |= hal::AccelerationStructureUses::BUILD_INPUT
    }
    if tlas_present {
        source_usage |= hal::AccelerationStructureUses::SHADER_INPUT;
        destination_usage |= hal::AccelerationStructureUses::BUILD_OUTPUT;
    }
    unsafe {
        cmd_buf_raw.place_acceleration_structure_barrier(hal::AccelerationStructureBarrier {
            usage: hal::StateTransition {
                from: source_usage,
                to: destination_usage,
            },
        });
    }
}
