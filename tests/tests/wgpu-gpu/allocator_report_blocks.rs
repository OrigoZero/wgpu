//! Tests that the allocator report states where each block is mapped and
//! what memory it holds.

use wgpu::Backends;
use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.push(ALLOCATOR_REPORT_STATES_WHERE_BLOCKS_ARE_MAPPED);
}

#[apply(gpu_test!)]
static ALLOCATOR_REPORT_STATES_WHERE_BLOCKS_ARE_MAPPED: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(
            TestParameters::default()
                // Only the Vulkan backend's allocator maps its blocks itself.
                .skip(FailureCase::backend(Backends::all() - Backends::VULKAN)),
        )
        .run_async(|ctx| async move {
            match ctx.adapter_info.backend {
                #[cfg(any(
                    target_os = "windows",
                    target_os = "linux",
                    target_os = "android",
                    target_os = "freebsd",
                    target_os = "macos"
                ))]
                wgpu::Backend::Vulkan => check_report_states_where_blocks_are_mapped(&ctx),
                other => unreachable!(
                    "test is configured to skip all backends except Vulkan, but ran on {other:?}"
                ),
            }
        });

#[cfg(any(
    target_os = "windows",
    target_os = "linux",
    target_os = "android",
    target_os = "freebsd",
    target_os = "macos"
))]
fn check_report_states_where_blocks_are_mapped(ctx: &wgpu_test::TestingContext) {
    use wgpu::hal::{self, Device as _};

    // SAFETY: the hal device is only used to create, map and destroy buffers
    // that are never handed to wgpu-core.
    let hal_device =
        unsafe { ctx.device.as_hal::<hal::vulkan::Api>() }.expect("adapter backend mismatch");

    let create = |label: &'static str, usage: wgpu::BufferUses| {
        unsafe {
            hal_device.create_buffer(&hal::BufferDescriptor {
                label: Some(label),
                size: 64 * 1024,
                usage,
                memory_flags: hal::MemoryFlags::empty(),
            })
        }
        .expect("failed to create buffer")
        .0
    };
    let upload = create(
        "mapped upload",
        wgpu::BufferUses::MAP_WRITE | wgpu::BufferUses::COPY_SRC,
    );
    let storage = create(
        "device storage",
        wgpu::BufferUses::STORAGE_READ_WRITE | wgpu::BufferUses::COPY_DST,
    );
    let mapping = unsafe { hal_device.map_buffer(&upload, 0..64 * 1024) }
        .expect("failed to map the upload buffer");
    let at = mapping.ptr.as_ptr() as usize;

    let report = ctx
        .device
        .generate_allocator_report()
        .expect("Vulkan backend should produce an allocator report");
    let block_holding = |label: &str| {
        report
            .blocks
            .iter()
            .find(|block| {
                report.allocations[block.allocations.clone()]
                    .iter()
                    .any(|allocation| allocation.name == label)
            })
            .unwrap_or_else(|| panic!("no block holds {label:?}: {report:?}"))
    };

    let mapped = block_holding("mapped upload");
    assert!(mapped.host_visible, "{mapped:?}");
    let start = mapped
        .mapped_address
        .unwrap_or_else(|| panic!("the upload's block is mapped: {mapped:?}"));
    assert!(
        (start..start + mapped.size as usize).contains(&at),
        "the upload's mapping at {at:#x} lies in its block's: {mapped:?}"
    );
    assert!(
        report
            .blocks
            .iter()
            .all(|block| block.host_visible || block.mapped_address.is_none()),
        "a block the host cannot see is mapped nowhere: {report:?}"
    );
    let device = block_holding("device storage");
    assert!(device.device_local, "{device:?}");

    unsafe {
        hal_device.unmap_buffer(&upload);
        hal_device.destroy_buffer(upload);
        hal_device.destroy_buffer(storage);
    }
}
