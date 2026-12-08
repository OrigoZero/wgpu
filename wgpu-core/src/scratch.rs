//! The scratch memory acceleration structure builds use.
//!
//! A build takes a scratch buffer from the device's [`ScratchPool`] and holds
//! it until the submission that runs the build is done; the buffer then goes
//! back to the pool for the next build. So a frame that builds or updates its
//! structures costs no buffer creation once the pool holds what the builds in
//! flight need.
//!
//! The pool holds on to what the builds of the last few frames needed and no
//! more. A build takes a pooled buffer only when it is at most
//! [`SCRATCH_POOL_OVERSIZE_FACTOR`] times the size the build rounds up to, so
//! a small build made every frame (a top-level structure over moving
//! instances) leaves the large buffers a burst of builds (a scene load) made
//! free. A pooled buffer free for more than [`SCRATCH_POOL_IDLE_SUBMISSIONS`]
//! queue submissions is destroyed as the device maintains its queue, so the
//! scratch only a burst needed goes back to the device a few frames after the
//! burst, whether or not anything builds after it.

use alloc::{boxed::Box, sync::Arc, vec::Vec};
use core::mem::ManuallyDrop;

use wgt::BufferUses;

use crate::device::{Device, DeviceError};
use crate::{hal_label, resource_log, SubmissionIndex};

/// How many queue submissions a pooled scratch buffer may stay free before
/// the pool destroys it.
pub(crate) const SCRATCH_POOL_IDLE_SUBMISSIONS: SubmissionIndex = 240;

/// The most free scratch buffers a [`ScratchPool`] keeps.
pub(crate) const SCRATCH_POOL_CAPACITY: usize = 8;

/// How many times larger than the power of two a build's scratch rounds up to
/// a pooled buffer may be and still be taken for it.
pub(crate) const SCRATCH_POOL_OVERSIZE_FACTOR: u64 = 4;

/// The size a scratch buffer created for a build of `size` bytes has: the
/// power of two `size` rounds up to, so a slowly growing need creates few.
pub(crate) fn scratch_size_for(size: u64) -> u64 {
    size.checked_next_power_of_two().unwrap_or(size)
}

#[derive(Debug)]
struct FreeScratch<B> {
    raw: B,
    size: u64,
    /// The submission index the pool's clock read when the buffer came back.
    free_since: SubmissionIndex,
}

/// The free scratch buffers of a device, and the bytes of scratch it holds.
///
/// `B` is the buffer the pool keeps: a hal buffer on a device. Every call that
/// can let a buffer go takes `destroy`, which the pool calls with each buffer
/// it lets go.
#[derive(Debug)]
pub(crate) struct ScratchPool<B = Box<dyn hal::DynBuffer>> {
    /// The free buffers, the one free the longest first.
    free: Vec<FreeScratch<B>>,
    /// Bytes of every scratch buffer the device holds: taken by a build or
    /// free in the pool.
    held: u64,
    /// The most bytes `held` has reached.
    peak: u64,
    /// The latest submission index [`ScratchPool::trim`] was given.
    now: SubmissionIndex,
}

impl<B> Default for ScratchPool<B> {
    fn default() -> Self {
        Self {
            free: Vec::new(),
            held: 0,
            peak: 0,
            now: 0,
        }
    }
}

impl<B> ScratchPool<B> {
    /// The scratch memory the device holds, and the most it has held.
    pub(crate) fn report(&self) -> wgt::AccelerationStructureScratchReport {
        wgt::AccelerationStructureScratchReport {
            held_bytes: self.held,
            peak_bytes: self.peak,
        }
    }

    /// Count a scratch buffer of `size` bytes the device created.
    fn created(&mut self, size: u64) {
        self.held += size;
        self.peak = self.peak.max(self.held);
    }

    /// Stop counting the free buffer at `index` and hand it to `destroy`.
    fn destroy_free(&mut self, index: usize, destroy: &mut impl FnMut(B)) {
        let f = self.free.remove(index);
        self.held = self.held.saturating_sub(f.size);
        destroy(f.raw);
    }

    /// The smallest free buffer that holds `size` bytes and is at most
    /// [`SCRATCH_POOL_OVERSIZE_FACTOR`] times [`scratch_size_for`] `size`, if
    /// the pool holds one.
    fn acquire(&mut self, size: u64) -> Option<(B, u64)> {
        let largest = scratch_size_for(size).saturating_mul(SCRATCH_POOL_OVERSIZE_FACTOR);
        let best = self
            .free
            .iter()
            .enumerate()
            .filter(|(_, f)| f.size >= size && f.size <= largest)
            .min_by_key(|(_, f)| f.size)
            .map(|(i, _)| i)?;
        let f = self.free.remove(best);
        Some((f.raw, f.size))
    }

    /// Put `raw`, a scratch buffer of `size` bytes no build uses any more,
    /// back in the pool. A pool holding [`SCRATCH_POOL_CAPACITY`] free buffers
    /// destroys the one free the longest to make room.
    fn release(&mut self, raw: B, size: u64, mut destroy: impl FnMut(B)) {
        if self.free.len() >= SCRATCH_POOL_CAPACITY {
            self.destroy_free(0, &mut destroy);
        }
        self.free.push(FreeScratch {
            raw,
            size,
            free_since: self.now,
        });
    }

    /// Move the pool's clock to `now`, the device's latest submission index,
    /// and destroy every free buffer that has stayed free for more than
    /// [`SCRATCH_POOL_IDLE_SUBMISSIONS`] submissions.
    pub(crate) fn trim(&mut self, now: SubmissionIndex, mut destroy: impl FnMut(B)) {
        self.now = self.now.max(now);
        let mut i = 0;
        while i < self.free.len() {
            if self.now.saturating_sub(self.free[i].free_since) > SCRATCH_POOL_IDLE_SUBMISSIONS {
                self.destroy_free(i, &mut destroy);
            } else {
                i += 1;
            }
        }
    }

    /// Destroy every free buffer.
    pub(crate) fn dispose(&mut self, mut destroy: impl FnMut(B)) {
        while !self.free.is_empty() {
            self.destroy_free(0, &mut destroy);
        }
    }
}

/// The `destroy` a device's [`ScratchPool`] lets its buffers go through.
pub(crate) fn destroy_on(device: &dyn hal::DynDevice) -> impl FnMut(Box<dyn hal::DynBuffer>) + '_ {
    move |raw| unsafe { device.destroy_buffer(raw) }
}

#[derive(Debug)]
pub struct ScratchBuffer {
    raw: ManuallyDrop<Box<dyn hal::DynBuffer>>,
    size: u64,
    device: Arc<Device>,
}

impl ScratchBuffer {
    /// A scratch buffer of at least `size` bytes: one from the device's pool
    /// when it holds one of a size that fits, otherwise a buffer created for
    /// it, [`scratch_size_for`] `size` bytes large.
    pub(crate) fn new(device: &Arc<Device>, size: wgt::BufferSize) -> Result<Self, DeviceError> {
        let pooled = device.scratch_pool.lock().acquire(size.get());
        let (raw, size) = match pooled {
            Some(pooled) => pooled,
            None => {
                let size = scratch_size_for(size.get());
                let (raw, _) = unsafe {
                    device
                        .raw()
                        .create_buffer(&hal::BufferDescriptor {
                            label: hal_label(Some("(wgpu) scratch buffer"), device.instance_flags),
                            size,
                            usage: BufferUses::ACCELERATION_STRUCTURE_SCRATCH,
                            memory_flags: hal::MemoryFlags::TRANSIENT,
                        })
                        .map_err(DeviceError::from_hal)?
                };
                device.scratch_pool.lock().created(size);
                (raw, size)
            }
        };
        Ok(Self {
            raw: ManuallyDrop::new(raw),
            size,
            device: device.clone(),
        })
    }
    pub(crate) fn raw(&self) -> &dyn hal::DynBuffer {
        self.raw.as_ref()
    }
}

impl Drop for ScratchBuffer {
    fn drop(&mut self) {
        resource_log!("Release raw ScratchBuffer");
        // SAFETY: We are in the Drop impl and we don't use self.raw anymore after this point.
        let raw = unsafe { ManuallyDrop::take(&mut self.raw) };
        self.device
            .scratch_pool
            .lock()
            .release(raw, self.size, destroy_on(self.device.raw()));
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::{
        ScratchPool, SCRATCH_POOL_CAPACITY, SCRATCH_POOL_IDLE_SUBMISSIONS,
        SCRATCH_POOL_OVERSIZE_FACTOR,
    };

    /// A pool of numbered buffers, holding each of `sizes` as created and then
    /// released at submission 0.
    fn pool_holding(sizes: &[u64]) -> ScratchPool<usize> {
        let mut pool = ScratchPool::default();
        for (id, &size) in sizes.iter().enumerate() {
            pool.created(size);
            pool.release(id, size, |_| {
                panic!("nothing is destroyed while the pool fills")
            });
        }
        pool
    }

    #[test]
    fn a_free_buffer_goes_back_once_it_stays_free_past_the_idle_submissions() {
        let mut pool = pool_holding(&[64 << 20, 1 << 20]);
        let mut destroyed = Vec::new();
        pool.trim(SCRATCH_POOL_IDLE_SUBMISSIONS, |id| destroyed.push(id));
        assert!(
            destroyed.is_empty(),
            "a buffer free for exactly the idle submissions stays"
        );
        assert_eq!(pool.report().held_bytes, (64 << 20) + (1 << 20));
        pool.trim(SCRATCH_POOL_IDLE_SUBMISSIONS + 1, |id| destroyed.push(id));
        destroyed.sort();
        assert_eq!(destroyed, [0, 1]);
        assert_eq!(pool.report().held_bytes, 0);
        assert_eq!(pool.report().peak_bytes, (64 << 20) + (1 << 20));
    }

    #[test]
    fn a_small_build_every_frame_leaves_the_burst_scratch_to_go_back() {
        // A burst of builds made a 64 MiB buffer; from then on one small build
        // a frame takes its scratch, and its buffer comes back a submission
        // later.
        let mut pool = pool_holding(&[64 << 20]);
        let mut destroyed = Vec::new();
        let mut next_id = 1;
        for submission in 1..=SCRATCH_POOL_IDLE_SUBMISSIONS + 2 {
            let (id, size) = pool.acquire(4096).unwrap_or_else(|| {
                let id = next_id;
                next_id += 1;
                pool.created(4096);
                (id, 4096)
            });
            assert_ne!(id, 0, "the small build takes the burst's buffer");
            pool.trim(submission, |id| destroyed.push(id));
            pool.release(id, size, |id| destroyed.push(id));
        }
        assert_eq!(destroyed, [0]);
        assert_eq!(pool.report().held_bytes, 4096);
    }

    #[test]
    fn a_build_takes_a_pooled_buffer_up_to_the_oversize_factor() {
        let mut pool = pool_holding(&[SCRATCH_POOL_OVERSIZE_FACTOR << 20, 64 << 20]);
        // 1 MiB + 1 rounds up to 2 MiB, so a buffer up to 4 x 2 MiB serves it.
        assert_eq!(
            pool.acquire((1 << 20) + 1),
            Some((0, SCRATCH_POOL_OVERSIZE_FACTOR << 20))
        );
        assert_eq!(pool.acquire(1 << 20), None);
        assert_eq!(pool.acquire(20 << 20), Some((1, 64 << 20)));
    }

    #[test]
    fn a_build_takes_the_smallest_pooled_buffer_that_fits() {
        let mut pool = pool_holding(&[8 << 20, 2 << 20, 4 << 20]);
        assert_eq!(pool.acquire(3 << 20), Some((2, 4 << 20)));
        assert_eq!(pool.acquire(3 << 20), Some((0, 8 << 20)));
        assert_eq!(pool.acquire(3 << 20), None);
    }

    #[test]
    fn a_full_pool_lets_the_buffer_free_longest_go() {
        let sizes: Vec<u64> = (0..SCRATCH_POOL_CAPACITY as u64)
            .map(|i| 1 << (20 + i))
            .collect();
        let mut pool = pool_holding(&sizes);
        pool.trim(1, |_| panic!("nothing is idle yet"));
        pool.created(1 << 10);
        let mut destroyed = Vec::new();
        pool.release(SCRATCH_POOL_CAPACITY, 1 << 10, |id| destroyed.push(id));
        assert_eq!(destroyed, [0]);
        assert_eq!(
            pool.acquire(1 << 10),
            Some((SCRATCH_POOL_CAPACITY, 1 << 10))
        );
    }

    #[test]
    fn dispose_lets_every_free_buffer_go() {
        let mut pool = pool_holding(&[1 << 20, 2 << 20]);
        let taken = pool.acquire(1 << 20);
        assert_eq!(taken, Some((0, 1 << 20)));
        let mut destroyed = Vec::new();
        pool.dispose(|id| destroyed.push(id));
        assert_eq!(destroyed, [1]);
        assert_eq!(
            pool.report().held_bytes,
            1 << 20,
            "the taken buffer stays counted"
        );
    }
}
