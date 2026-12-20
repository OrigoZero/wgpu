//! Device memory sub-allocation.
//!
//! gpu-allocator frees a block only after every allocation in it is freed,
//! so short-lived resources get their own pool.

use alloc::vec::Vec;
use core::ops::Deref;

use ash::vk;
use wgpu_sync::Mutex;

/// Coherent upload memory on the host side of a discrete device.
pub(super) fn host_upload_types(types: &[vk::MemoryType]) -> u32 {
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    types.iter().enumerate().fold(0, |mask, (i, ty)| {
        let flags = ty.property_flags;
        if flags.contains(host) && !flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            mask | (1 << i)
        } else {
            mask
        }
    })
}

/// A write mapping used solely as a transfer source crosses to the GPU
/// in the copy. Initialization can also give it COPY_DST.
pub(super) fn buffer_types(usage: wgt::BufferUses, allowed: u32, host: u32) -> u32 {
    let staged = wgt::BufferUses::MAP_WRITE | wgt::BufferUses::COPY_SRC;
    let host = host & allowed;
    if usage - wgt::BufferUses::COPY_DST == staged && host != 0 {
        host
    } else {
        allowed
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum MemoryPool {
    General,
    Transient,
}

impl MemoryPool {
    pub(super) fn from_memory_flags(flags: crate::MemoryFlags) -> Self {
        if flags.contains(crate::MemoryFlags::TRANSIENT) {
            Self::Transient
        } else {
            Self::General
        }
    }
}

/// A sub-allocation that records which pool to free it to.
#[derive(Debug)]
pub struct MemoryAllocation {
    pool: MemoryPool,
    inner: gpu_allocator::vulkan::Allocation,
}

impl Deref for MemoryAllocation {
    type Target = gpu_allocator::vulkan::Allocation;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

pub(super) struct MemoryAllocators {
    general: Mutex<gpu_allocator::vulkan::Allocator>,
    transient: Mutex<gpu_allocator::vulkan::Allocator>,
}

impl MemoryAllocators {
    pub(super) fn new(
        instance: ash::Instance,
        device: ash::Device,
        physical_device: vk::PhysicalDevice,
        buffer_device_address: bool,
        allocation_sizes: crate::AllocationSizes,
    ) -> Result<Self, gpu_allocator::AllocationError> {
        let mut desc = gpu_allocator::vulkan::AllocatorCreateDesc {
            instance,
            device,
            physical_device,
            debug_settings: Default::default(),
            buffer_device_address,
            allocation_sizes: allocation_sizes.into(),
        };
        let general = gpu_allocator::vulkan::Allocator::new(&desc)?;
        desc.allocation_sizes = allocation_sizes.transient().into();
        let transient = gpu_allocator::vulkan::Allocator::new(&desc)?;
        Ok(Self {
            general: Mutex::new(general),
            transient: Mutex::new(transient),
        })
    }

    fn allocator(&self, pool: MemoryPool) -> &Mutex<gpu_allocator::vulkan::Allocator> {
        match pool {
            MemoryPool::General => &self.general,
            MemoryPool::Transient => &self.transient,
        }
    }

    pub(super) fn allocate(
        &self,
        pool: MemoryPool,
        desc: &gpu_allocator::vulkan::AllocationCreateDesc<'_>,
    ) -> Result<MemoryAllocation, gpu_allocator::AllocationError> {
        let inner = self.allocator(pool).lock().allocate(desc)?;
        Ok(MemoryAllocation { pool, inner })
    }

    pub(super) fn free(
        &self,
        allocation: MemoryAllocation,
    ) -> Result<(), gpu_allocator::AllocationError> {
        self.allocator(allocation.pool)
            .lock()
            .free(allocation.inner)
    }

    pub(super) fn generate_report(&self) -> wgt::AllocatorReport {
        let mut allocations = Vec::new();
        let mut blocks = Vec::new();
        let mut total_allocated_bytes = 0;
        let mut total_reserved_bytes = 0;

        for allocator in [&self.general, &self.transient] {
            // The lock is held for the report alone, which shares each
            // allocation's name; the names' text is copied once it is let go.
            let report = allocator.lock().generate_report();

            // Each block's range indexes into its own report's allocation list.
            let allocation_base = allocations.len();
            allocations.extend(
                report
                    .allocations
                    .into_iter()
                    .map(|alloc| wgt::AllocationReport {
                        name: (&*alloc.name).into(),
                        offset: alloc.offset,
                        size: alloc.size,
                    }),
            );
            blocks.extend(
                report
                    .blocks
                    .into_iter()
                    .map(|block| wgt::MemoryBlockReport {
                        size: block.size,
                        allocations: (block.allocations.start + allocation_base)
                            ..(block.allocations.end + allocation_base),
                        memory_type_index: block.memory_type_index,
                        device_local: block.memory.device_local,
                        host_visible: block.memory.host_visible,
                        host_cached: block.memory.host_cached,
                        dedicated: block.dedicated,
                        mapped_address: block.mapped_address,
                    }),
            );
            total_allocated_bytes += report.total_allocated_bytes;
            total_reserved_bytes += report.total_capacity_bytes;
        }

        wgt::AllocatorReport {
            allocations,
            blocks,
            total_allocated_bytes,
            total_reserved_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{buffer_types, host_upload_types};
    use ash::vk::{MemoryPropertyFlags as Flags, MemoryType};
    use wgt::BufferUses as Uses;

    #[test]
    fn upload_buffers_use_permitted_host_memory() {
        let visible = Flags::HOST_VISIBLE;
        let host = visible | Flags::HOST_COHERENT;
        let local = Flags::DEVICE_LOCAL;
        let types = [
            local,
            local | host,
            visible,
            host,
            host | Flags::HOST_CACHED,
        ]
        .map(|flags| MemoryType::default().property_flags(flags));
        let mask = host_upload_types(&types);
        assert_eq!(mask, 0b11000);
        let upload = Uses::MAP_WRITE | Uses::COPY_SRC;
        assert_eq!(buffer_types(upload, 0b01111, mask), 0b01000);
        assert_eq!(
            buffer_types(upload | Uses::COPY_DST, 0b10011, mask),
            0b10000
        );
        assert_eq!(buffer_types(upload, 0b11111, mask), mask);
        assert_eq!(buffer_types(upload, 0b00111, mask), 0b00111);
        assert_eq!(buffer_types(upload, 0b00011, 0), 0b00011);
    }

    #[test]
    fn device_consumers_and_readback_keep_their_types() {
        let upload = Uses::MAP_WRITE | Uses::COPY_SRC;
        for usage in [
            Uses::MAP_READ | Uses::COPY_DST,
            Uses::COPY_SRC,
            Uses::MAP_WRITE,
            upload | Uses::VERTEX,
            upload | Uses::UNIFORM,
            upload | Uses::MAP_READ,
        ] {
            assert_eq!(buffer_types(usage, 0b111, 0b010), 0b111);
        }
    }
}
