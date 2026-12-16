//! Tests of [`wgpu::Buffer`] and related.

/// Ensures that submitting a command buffer referencing an already destroyed buffer
/// results in an error.
#[test]
#[should_panic = "Buffer with '' label has been destroyed"]
fn destroyed_buffer() {
    let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 1024,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    encoder.clear_buffer(&buffer, 0, None);

    buffer.destroy();

    queue.submit([encoder.finish()]);
}

/// A buffer built from contents that the device refuses to create comes back
/// invalid with the error reported, rather than panicking on the mapping the
/// invalid buffer does not hold.
#[test]
fn create_buffer_init_of_a_refused_buffer_reports_the_error() {
    use wgpu::util::DeviceExt as _;

    let (device, _queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
    let buffer = wgpu_test::fail(
        &device,
        || {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("refused"),
                contents: &[1u8; 6],
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::MAP_WRITE,
            })
        },
        Some("usage"),
    );
    assert_eq!(buffer.size(), 8);
}

/// A buffer built from contents on a destroyed device comes back invalid
/// rather than panicking on the mapping the invalid buffer does not hold.
#[test]
fn create_buffer_init_on_a_destroyed_device_returns_an_invalid_buffer() {
    use wgpu::util::DeviceExt as _;

    let (device, _queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
    device.destroy();
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("after destroy"),
        contents: &[1u8; 16],
        usage: wgpu::BufferUsages::UNIFORM,
    });
    assert_eq!(buffer.size(), 16);
}
