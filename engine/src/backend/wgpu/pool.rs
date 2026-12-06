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

    /// A buffer of at least `bytes`, from the pool or freshly made.
    pub fn take(self: &Arc<Self>, bytes: u64) -> Result<Slab> {
        let class = class_of(bytes).min(self.max_buffer);
        if class < bytes {
            bail!(
                "a buffer of {bytes} bytes is larger than this device will make ({} bytes)",
                self.max_buffer
            );
        }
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
                        bail!(
                            "allocating {bytes} bytes would take the device past its limit of {} bytes \
                             ({} bytes active, {} bytes freed but not yet reusable)",
                            inner.limit,
                            inner.active,
                            inner.cache
                        );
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
        Ok(Slab {
            buffer: Some(buffer),
            class,
            bytes,
            pool: Arc::clone(self),
        })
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
