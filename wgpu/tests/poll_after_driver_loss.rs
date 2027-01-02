//! A device the driver reports lost answers every poll with
//! `PollError::DeviceLost`, after the device-lost callback has run with
//! `DeviceLostReason::Unknown`.
//!
//! A device whose driver stalls answers every poll as one that is behind, for
//! work submitted after the stall, until the loss that ends it.
//!
//! It runs on the noop backend: `cargo test -p wgpu --no-default-features
//! --features std,wgsl,noop --test poll_after_driver_loss`.

#![cfg(all(feature = "noop", feature = "std"))]

use std::{
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
    time::Duration,
};

use wgpu::*;

/// A device on the noop backend, with a count of the losses it reports.
fn device() -> (Device, Queue, Arc<AtomicU32>) {
    let (device, queue) = Device::noop(&DeviceDescriptor::default());
    let lost = Arc::new(AtomicU32::new(0));
    {
        let lost = lost.clone();
        device.set_device_lost_callback(move |reason, _message| {
            assert_eq!(reason, DeviceLostReason::Unknown);
            lost.fetch_add(1, Ordering::SeqCst);
        });
    }
    (device, queue, lost)
}

/// A read the device has not answered when the driver goes: its write
/// submitted and its map begun.
fn read_in_flight(device: &Device, queue: &Queue) -> Buffer {
    let buffer = device.create_buffer(&BufferDescriptor {
        label: Some("read in flight"),
        size: 16,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, &[1; 16]);
    queue.submit([]);
    buffer.slice(..).map_async(MapMode::Read, |_| ());
    buffer
}

/// Every kind of poll, after the loss, answers `DeviceLost`, and the loss is
/// reported once.
fn every_poll_answers_the_loss(device: &Device, lost: &AtomicU32) {
    for poll_type in [
        PollType::Poll,
        PollType::wait_indefinitely(),
        PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_secs(1)),
        },
    ] {
        let answer = device.poll(poll_type);
        assert!(
            matches!(answer, Err(PollError::DeviceLost)),
            "a poll of a lost device answers DeviceLost, not {answer:?}"
        );
        assert_eq!(lost.load(Ordering::SeqCst), 1, "the loss is reported once");
    }
}

#[test]
fn a_poll_that_meets_the_loss_answers_it() {
    let (device, queue, lost) = device();
    let _read = read_in_flight(&device, &queue);

    device.as_core().unwrap().simulate_driver_loss();
    assert_eq!(
        lost.load(Ordering::SeqCst),
        0,
        "nothing has met the loss yet"
    );

    every_poll_answers_the_loss(&device, &lost);
}

#[test]
fn a_poll_after_a_submission_met_the_loss_answers_it() {
    let (device, queue, lost) = device();
    let _read = read_in_flight(&device, &queue);
    let cleared = device.create_buffer(&BufferDescriptor {
        label: Some("cleared"),
        size: 16,
        usage: BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    device.as_core().unwrap().simulate_driver_loss();
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.clear_buffer(&cleared, 0, None);
    queue.submit([encoder.finish()]);
    assert_eq!(
        lost.load(Ordering::SeqCst),
        1,
        "the submission loses the device"
    );

    every_poll_answers_the_loss(&device, &lost);
}

#[test]
fn a_stalled_device_finishes_nothing_until_it_is_lost() {
    let (device, queue, lost) = device();
    device.as_core().unwrap().simulate_driver_stall().unwrap();

    let done = Arc::new(AtomicU32::new(0));
    queue.submit([]);
    {
        let done = done.clone();
        queue.on_submitted_work_done(move || {
            done.fetch_add(1, Ordering::SeqCst);
        });
    }
    let answer = device.poll(PollType::Wait {
        submission_index: None,
        timeout: Some(Duration::from_millis(10)),
    });
    assert!(
        matches!(answer, Err(PollError::Timeout)),
        "a wait on a stalled device runs out its time, not {answer:?}"
    );
    device.poll(PollType::Poll).unwrap();
    assert_eq!(
        (done.load(Ordering::SeqCst), lost.load(Ordering::SeqCst)),
        (0, 0),
        "the work is unfinished and no loss is reported"
    );

    device.as_core().unwrap().simulate_driver_loss();
    every_poll_answers_the_loss(&device, &lost);
}
