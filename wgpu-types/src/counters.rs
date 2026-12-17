use alloc::{string::String, vec::Vec};
#[cfg(feature = "counters")]
use core::sync::atomic::{AtomicIsize, Ordering};
use core::{fmt, ops::Range};

/// An internal counter for debugging purposes
///
/// Internally represented as an atomic isize if the `counters` feature is enabled,
/// or compiles to nothing otherwise.
pub struct InternalCounter {
    #[cfg(feature = "counters")]
    value: AtomicIsize,
}

impl InternalCounter {
    /// Creates a counter with value 0.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        InternalCounter {
            #[cfg(feature = "counters")]
            value: AtomicIsize::new(0),
        }
    }

    /// Get the counter's value.
    #[cfg(feature = "counters")]
    #[inline]
    pub fn read(&self) -> isize {
        self.value.load(Ordering::Relaxed)
    }

    /// Get the counter's value.
    ///
    /// Always returns 0 if the `counters` feature is not enabled.
    #[cfg(not(feature = "counters"))]
    #[inline]
    #[must_use]
    pub fn read(&self) -> isize {
        0
    }

    /// Get and reset the counter's value.
    ///
    /// Always returns 0 if the `counters` feature is not enabled.
    #[cfg(feature = "counters")]
    #[inline]
    pub fn take(&self) -> isize {
        self.value.swap(0, Ordering::Relaxed)
    }

    /// Get and reset the counter's value.
    ///
    /// Always returns 0 if the `counters` feature is not enabled.
    #[cfg(not(feature = "counters"))]
    #[inline]
    #[must_use]
    pub fn take(&self) -> isize {
        0
    }

    /// Increment the counter by the provided amount.
    #[inline]
    pub fn add(&self, _val: isize) {
        #[cfg(feature = "counters")]
        self.value.fetch_add(_val, Ordering::Relaxed);
    }

    /// Decrement the counter by the provided amount.
    #[inline]
    pub fn sub(&self, _val: isize) {
        #[cfg(feature = "counters")]
        self.value.fetch_add(-_val, Ordering::Relaxed);
    }

    /// Sets the counter to the provided value.
    #[inline]
    pub fn set(&self, _val: isize) {
        #[cfg(feature = "counters")]
        self.value.store(_val, Ordering::Relaxed);
    }
}

impl Clone for InternalCounter {
    fn clone(&self) -> Self {
        InternalCounter {
            #[cfg(feature = "counters")]
            value: AtomicIsize::new(self.read()),
        }
    }
}

impl Default for InternalCounter {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for InternalCounter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.read().fmt(f)
    }
}

/// `wgpu-hal`'s part of [`InternalCounters`].
#[expect(missing_docs, reason = "fields are named after the objects they count")]
#[derive(Clone, Debug, Default)]
pub struct HalCounters {
    // API objects
    pub buffers: InternalCounter,
    pub textures: InternalCounter,
    pub texture_views: InternalCounter,
    pub bind_groups: InternalCounter,
    pub bind_group_layouts: InternalCounter,
    pub render_pipelines: InternalCounter,
    pub compute_pipelines: InternalCounter,
    pub ray_tracing_pipelines: InternalCounter,
    pub pipeline_layouts: InternalCounter,
    pub samplers: InternalCounter,
    pub command_encoders: InternalCounter,
    /// Number of command buffers the command encoders hold, in use or free
    /// for reuse. Counted by the Vulkan backend, where each command encoder
    /// is a command pool and the driver keeps host memory for every buffer
    /// allocated from it.
    pub command_buffers: InternalCounter,
    /// Number of framebuffers the device holds for the attachments render
    /// passes began on. Counted by the Vulkan backend, which keeps each one
    /// until one of its attachment views is destroyed.
    pub framebuffers: InternalCounter,
    pub shader_modules: InternalCounter,
    /// Bytes of the shader IR and its validation the device keeps for the
    /// shader modules it translates when a pipeline is made from them.
    pub shader_module_ir_memory: InternalCounter,
    pub query_sets: InternalCounter,
    pub fences: InternalCounter,

    // Resources
    /// Amount of allocated gpu memory attributed to buffers, in bytes.
    pub buffer_memory: InternalCounter,
    /// Amount of allocated gpu memory attributed to textures, in bytes.
    pub texture_memory: InternalCounter,
    /// Amount of allocated gpu memory attributed to acceleration structures, in bytes.
    pub acceleration_structure_memory: InternalCounter,
    /// Amount of gpu memory held in indirect command buffers that the backend
    /// creates to run multi-draws on the GPU, in bytes. Only the Metal backend
    /// creates them.
    pub indirect_command_buffer_memory: InternalCounter,
    /// Number of gpu memory allocations.
    pub memory_allocations: InternalCounter,
}

/// `wgpu-core`'s part of [`InternalCounters`].
#[derive(Clone, Debug, Default)]
pub struct CoreCounters {
    /// Number of staging buffers the device has created to carry data from
    /// the host to the GPU: the buffers of `Queue::write_buffer`,
    /// `Queue::write_texture` and `Queue::create_staging_buffer`, and the
    /// ones holding the initial contents of a buffer mapped at creation. It
    /// counts creations and only ever grows; a staging buffer the device
    /// reuses from its pool is counted once, when it was created.
    pub staging_buffer_creations: InternalCounter,
    /// Number of staging buffers the device keeps in its pool, free for the
    /// queue's next writes.
    pub pooled_staging_buffers: InternalCounter,
    /// Number of `Queue::write_buffer` calls the queue staged. It counts
    /// calls and only ever grows.
    pub buffer_writes: InternalCounter,
    /// Number of `Queue::write_texture` calls the queue staged. It counts
    /// calls and only ever grows.
    pub texture_writes: InternalCounter,
    /// Bytes of the shader IR and its validation the device keeps for each
    /// shader module made from IR, from which it makes a backend module for
    /// every pipeline stage that uses it, until the module is dropped.
    pub shader_module_ir_memory: InternalCounter,
}

/// All internal counters, exposed for debugging purposes.
///
/// Obtain this from
/// [`Device::get_internal_counters()`](../wgpu/struct.Device.html#method.get_internal_counters).
#[derive(Clone, Debug, Default)]
pub struct InternalCounters {
    /// `wgpu-core` counters.
    pub core: CoreCounters,
    /// `wgpu-hal` counters.
    pub hal: HalCounters,
}

/// Describes an allocation in the [`AllocatorReport`].
#[derive(Clone)]
pub struct AllocationReport {
    /// The name provided to the `allocate()` function.
    pub name: String,
    /// The offset in bytes of the allocation in its memory block.
    pub offset: u64,
    /// The size in bytes of the allocation.
    pub size: u64,
}

/// Describes a memory block in the [`AllocatorReport`].
#[derive(Clone, Debug)]
pub struct MemoryBlockReport {
    /// The size in bytes of this memory block.
    pub size: u64,
    /// The range of allocations in [`AllocatorReport::allocations`] that are associated
    /// to this memory block.
    pub allocations: Range<usize>,
    /// The index of the backend's memory type the block was allocated from.
    pub memory_type_index: usize,
    /// Whether the block's memory is local to the device.
    pub device_local: bool,
    /// Whether the host can map the block's memory.
    pub host_visible: bool,
    /// Whether the host caches the block's memory, so it reads it back fast.
    pub host_cached: bool,
    /// Whether the block was made for one allocation alone, so no other
    /// allocation is placed in it.
    pub dedicated: bool,
    /// The address of the block's first byte in the process, where the
    /// allocator maps the whole block (a block of host-visible memory on
    /// Vulkan). `None` for a block the allocator does not map.
    pub mapped_address: Option<usize>,
}

/// A report that can be generated for informational purposes using `Allocator::generate_report()`.
#[derive(Clone)]
pub struct AllocatorReport {
    /// All live allocations, sub-allocated from memory blocks.
    pub allocations: Vec<AllocationReport>,
    /// All memory blocks.
    pub blocks: Vec<MemoryBlockReport>,
    /// Sum of the memory used by all allocations, in bytes.
    pub total_allocated_bytes: u64,
    /// Sum of the memory reserved by all memory blocks including unallocated regions, in bytes.
    // XXX: Rename to total_capacity_bytes following the rename at https://github.com/Traverse-Research/gpu-allocator/pull/266?
    pub total_reserved_bytes: u64,
}

/// One memory heap a device allocates from, as the backend states it.
///
/// `budget` is what the operating system states this process may hold in the
/// heap now. It is a statement of the system, not a bound the heap enforces: it
/// can exceed `size` (NVIDIA's Vulkan driver states a budget of 102135 MiB for a
/// host heap of 64314 MiB), and `usage` can exceed `budget`. A consumer that
/// computes the headroom a process has reads `budget` and `usage` on the
/// device-local heaps and treats a heap whose figures are `None` as one the
/// backend did not state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryHeapBudget {
    /// The size in bytes of the heap.
    pub size: u64,
    /// The bytes the operating system states this process may hold in the heap
    /// now, or `None` when the backend states no budget for it.
    pub budget: Option<u64>,
    /// The bytes this process holds in the heap now, or `None` when the backend
    /// states no usage for it.
    pub usage: Option<u64>,
    /// Whether the heap is local to the GPU: device memory on a discrete GPU, the
    /// memory the GPU shares with the CPU on an integrated one.
    pub device_local: bool,
}

/// The memory heaps of a device with the budget and usage the backend states for
/// each, as returned by `Device::memory_budget()`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryBudgetReport {
    /// Every heap the backend states.
    pub heaps: Vec<MemoryHeapBudget>,
    /// Why some heap's `budget` and `usage` are `None`, where the backend states
    /// heap sizes and cannot state a budget for them (or for one of them): the
    /// driver removes the budget extension, or a query for one heap failed.
    pub budget_unavailable: Option<String>,
}

/// Why a device states no memory heaps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryBudgetUnavailable {
    /// The reason, in a sentence.
    pub reason: String,
}

impl MemoryBudgetUnavailable {
    /// An answer that states `reason`.
    pub fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

impl fmt::Display for MemoryBudgetUnavailable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason)
    }
}

impl core::error::Error for MemoryBudgetUnavailable {}

impl fmt::Debug for AllocationReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = if !self.name.is_empty() {
            self.name.as_str()
        } else {
            "--"
        };
        write!(f, "{name:?}: {}", FmtBytes(self.size))
    }
}

impl fmt::Debug for AllocatorReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut allocations = self.allocations.clone();
        allocations.sort_by_key(|alloc| core::cmp::Reverse(alloc.size));

        let max_num_allocations_to_print = f.precision().unwrap_or(usize::MAX);
        allocations.truncate(max_num_allocations_to_print);

        f.debug_struct("AllocatorReport")
            .field(
                "summary",
                &core::format_args!(
                    "{} / {}",
                    FmtBytes(self.total_allocated_bytes),
                    FmtBytes(self.total_reserved_bytes)
                ),
            )
            .field("blocks", &self.blocks.len())
            .field("allocations", &self.allocations.len())
            .field("largest", &allocations.as_slice())
            .finish()
    }
}

struct FmtBytes(u64);

impl fmt::Display for FmtBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const SUFFIX: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
        let mut idx = 0;
        let mut amount = self.0 as f64;
        loop {
            if amount < 1024.0 || idx == SUFFIX.len() - 1 {
                return write!(f, "{:.2} {}", amount, SUFFIX[idx]);
            }

            amount /= 1024.0;
            idx += 1;
        }
    }
}
