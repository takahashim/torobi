//! Device buffers by size class, kept for reuse (docs/wgpu.md 3.4 and 3.6).
//!
//! A step allocates and frees the same sizes over and over; asking the
//! driver each time is slow and fragments. So a freed buffer goes back to
//! its class and the next request of that class takes it. The numbers
//! `Torobi::Memory` reports are counted here: `active` is the bytes asked
//! for by the buffers that are out, `cache` the bytes of the buffers that
//! are waiting, `peak` the high-water mark of `active`, and `limit` the
//! point past which a request is refused.
//!
//! A buffer freed while a command encoder is still open may be read by a
//! dispatch recorded in it, so it is not handed out again until the next
//! submit (`release_pending`): a `write_buffer` into it before then would
//! land ahead of that dispatch.
//!
//! The limit counts those pending buffers with the active ones: they are
//! still the driver's. When they are all that stands between a request
//! and the limit, the request does not fail and does not overshoot: the
//! caller's `settle` sends what is recorded and waits for it, the pending
//! buffers go back to the driver with the rest of the cache, and the
//! request is tried once more.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::{bail, Result};

use crate::backend::MemoryReport;

/// The buffers, and the numbers about them.
pub struct Pool {
    device: wgpu::Device,
    /// The largest buffer the adapter will create.
    max_buffer: u64,
    inner: Mutex<Inner>,
}

#[derive(Default)]
struct Inner {
    free: HashMap<u64, Vec<wgpu::Buffer>>,
    pending: Vec<(u64, wgpu::Buffer)>,
    active: usize,
    cache: usize,
    peak: usize,
    limit: usize,
}

/// What one try at a request came to: a buffer, or the limit with only
/// pending buffers in the way.
enum Taken {
    Slab(Slab),
    Pending,
}

fn past_the_limit(inner: &Inner, bytes: u64) -> anyhow::Error {
    anyhow::anyhow!(
        "allocating {bytes} bytes would take the device past its limit of {} bytes \
         ({} bytes active, {} bytes freed but not yet reusable)",
        inner.limit,
        inner.active,
        inner.cache
    )
}

/// One buffer out of the pool; back in it when dropped.
pub struct Slab {
    buffer: Option<wgpu::Buffer>,
    class: u64,
    /// What was asked for: what `active` counts, as MLX's allocator
    /// counts the bytes in use rather than the blocks they sit in.
    bytes: u64,
    pool: Arc<Pool>,
}

impl Slab {
    pub fn buffer(&self) -> &wgpu::Buffer {
        self.buffer
            .as_ref()
            .expect("a slab holds its buffer until it is dropped")
    }
}

impl Drop for Slab {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            self.pool.give_back(self.class, self.bytes, buffer);
        }
    }
}

impl std::fmt::Debug for Slab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Slab({} bytes)", self.class)
    }
}

const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);

/// The size class `bytes` is served from: at least 256 bytes, and rounded
/// up to an eighth of the power of two below it, so no request wastes
/// more than an eighth and the classes stay few (eight per octave).
pub fn class_of(bytes: u64) -> u64 {
    let bytes = bytes.max(256);
    let floor = 1u64 << (63 - bytes.leading_zeros());
    let step = floor / 8;
    bytes.div_ceil(step) * step
}

impl Pool {
    pub fn new(device: wgpu::Device, max_buffer: u64) -> Arc<Pool> {
        Arc::new(Pool {
            device,
            max_buffer,
            inner: Mutex::new(Inner::default()),
        })
    }

    /// A buffer of at least `bytes`, from the pool or freshly made. Past
    /// the limit, `settle` is called once if the buffers freed since the
    /// last submit are what is in the way (it submits and waits; see the
    /// module's note), and the request is tried again.
    pub fn take(self: &Arc<Self>, bytes: u64, settle: impl FnOnce() -> Result<()>) -> Result<Slab> {
        let class = class_of(bytes).min(self.max_buffer);
        if class < bytes {
            bail!(
                "a buffer of {bytes} bytes is larger than this device will make ({} bytes)",
                self.max_buffer
            );
        }
        match self.take_class(class, bytes)? {
            Taken::Slab(slab) => Ok(slab),
            Taken::Pending => {
                settle()?;
                match self.take_class(class, bytes)? {
                    Taken::Slab(slab) => Ok(slab),
                    Taken::Pending => {
                        let inner = self.inner.lock().expect("the pool's lock is not poisoned");
                        Err(past_the_limit(&inner, bytes))
                    }
                }
            }
        }
    }

    fn take_class(self: &Arc<Self>, class: u64, bytes: u64) -> Result<Taken> {
        let mut inner = self.inner.lock().expect("the pool's lock is not poisoned");
        let reused = inner.free.get_mut(&class).and_then(|buffers| buffers.pop());
        let buffer = match reused {
            Some(buffer) => {
                inner.cache -= class as usize;
                buffer
            }
            None => {
                if inner.limit > 0 && inner.active + inner.cache + bytes as usize > inner.limit {
                    // Give the cached buffers back to the driver first: the
                    // limit is about what this process holds, and they count.
                    inner.free.clear();
                    inner.cache = inner.pending.iter().map(|(c, _)| *c as usize).sum();
                    // What is pending is still the driver's until the next
                    // submit, so it counts here as well as in `cache`.
                    if inner.active + inner.cache + bytes as usize > inner.limit {
                        if inner.active + bytes as usize <= inner.limit {
                            return Ok(Taken::Pending);
                        }
                        return Err(past_the_limit(&inner, bytes));
                    }
                }
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: class,
                    usage: USAGE,
                    mapped_at_creation: false,
                })
            }
        };
        inner.active += bytes as usize;
        inner.peak = inner.peak.max(inner.active);
        Ok(Taken::Slab(Slab {
            buffer: Some(buffer),
            class,
            bytes,
            pool: Arc::clone(self),
        }))
    }

    fn give_back(&self, class: u64, bytes: u64, buffer: wgpu::Buffer) {
        let mut inner = self.inner.lock().expect("the pool's lock is not poisoned");
        inner.active -= bytes as usize;
        inner.cache += class as usize;
        inner.pending.push((class, buffer));
    }

    /// After a submit: what was freed meanwhile may be reused.
    pub fn release_pending(&self) {
        let mut inner = self.inner.lock().expect("the pool's lock is not poisoned");
        let pending = std::mem::take(&mut inner.pending);
        for (class, buffer) in pending {
            inner.free.entry(class).or_default().push(buffer);
        }
    }

    pub fn report(&self) -> MemoryReport {
        let inner = self.inner.lock().expect("the pool's lock is not poisoned");
        MemoryReport {
            active: inner.active,
            cache: inner.cache,
            peak: inner.peak,
            limit: inner.limit,
        }
    }

    /// Returns the waiting buffers to the driver. What is pending stays
    /// until the next submit, for the reason given above.
    pub fn clear_cache(&self) {
        let mut inner = self.inner.lock().expect("the pool's lock is not poisoned");
        inner.free.clear();
        inner.cache = inner.pending.iter().map(|(c, _)| *c as usize).sum();
    }

    pub fn set_limit(&self, bytes: usize) -> usize {
        let mut inner = self.inner.lock().expect("the pool's lock is not poisoned");
        inner.limit = bytes;
        inner.limit
    }

    pub fn reset_peak(&self) {
        let mut inner = self.inner.lock().expect("the pool's lock is not poisoned");
        inner.peak = inner.active;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// A pool of its own on the process's device, so that its limit is
    /// no other test's.
    fn pool() -> Arc<Pool> {
        let gpu = crate::backend::wgpu::gpu().expect("a GPU to test on");
        Pool::new(gpu.device.clone(), gpu.limits.max_buffer_size)
    }

    #[test]
    fn at_the_limit_pending_buffers_are_settled_rather_than_refused() {
        let pool = pool();
        pool.set_limit(4096);
        let a = pool.take(2048, || panic!("nothing is pending yet")).unwrap();
        drop(a); // pending: freed, not yet submitted
        let settled = Cell::new(false);
        // 2048 active-or-pending + 3072 is past 4096; without the pending
        // buffer it is not, so the pool settles and takes it.
        let b = pool
            .take(3072, || {
                settled.set(true);
                pool.release_pending();
                Ok(())
            })
            .unwrap();
        assert!(settled.get(), "the pending buffer was in the way");
        let report = pool.report();
        assert_eq!(report.active, 3072);
        assert_eq!(report.cache, 0, "what was pending went back to the driver");
        drop(b);
    }

    #[test]
    fn past_the_limit_by_what_is_active_is_refused_without_settling() {
        let pool = pool();
        pool.set_limit(4096);
        let _a = pool.take(3072, || panic!("nothing is pending")).unwrap();
        let e = pool.take(2048, || panic!("settling cannot help")).unwrap_err();
        assert!(format!("{e}").contains("past its limit of 4096 bytes"), "{e}");
    }

    #[test]
    fn a_settle_that_does_not_free_anything_ends_in_the_limit_error() {
        let pool = pool();
        pool.set_limit(4096);
        drop(pool.take(2048, || panic!("nothing is pending yet")).unwrap());
        let e = pool.take(3072, || Ok(())).unwrap_err();
        assert!(format!("{e}").contains("2048 bytes freed but not yet reusable"), "{e}");
    }

    #[test]
    fn a_class_is_within_an_eighth_above_what_was_asked() {
        assert_eq!(class_of(1), 256);
        assert_eq!(class_of(256), 256);
        assert_eq!(class_of(257), 288);
        assert_eq!(class_of(1000), 1024);
        assert_eq!(class_of(1025), 1152);
        for bytes in [300u64, 5000, 123_456, 544_000_000] {
            let class = class_of(bytes);
            assert!(
                class >= bytes && class <= bytes + bytes / 8,
                "{bytes} -> {class}"
            );
        }
    }
}
