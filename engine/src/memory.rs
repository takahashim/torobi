//! What the device is holding.
//!
//! Ruby's GC does not see device memory, so a long run needs numbers it can
//! watch and a limit it can set (docs/plan.md section 11.3). A backend's
//! allocator is process-wide, which is why these are free functions rather
//! than methods on a session: two sessions share one pool, and that is a
//! fact to report, not to hide.
//!
//! Being process-wide is also why they go through the runtime. They reach
//! the same allocator every running session is using, so they take their
//! turn like a step does. [`Memory`] is the way in; the functions under it
//! are crate-private, or a caller could reach the allocator around the
//! gate.

use anyhow::Result;

use crate::backend::{Backend, Selected};
use crate::runtime::{runtime, RuntimeError};

pub struct Memory;

impl Memory {
    pub fn report() -> Result<serde_json::Value, RuntimeError> {
        runtime().execute(report)
    }

    pub fn clear_cache() -> Result<(usize, usize), RuntimeError> {
        runtime().execute(clear_cache)
    }

    pub fn set_limit(bytes: usize) -> Result<usize, RuntimeError> {
        runtime().execute(|| set_limit(bytes))
    }

    pub fn reset_peak() -> Result<(), RuntimeError> {
        runtime().execute(reset_peak)
    }
}

fn report() -> Result<serde_json::Value> {
    let held = Selected::open()?.memory()?;
    Ok(serde_json::json!({
        "active": held.active,
        "cache": held.cache,
        "peak": held.peak,
        "limit": held.limit,
    }))
}

fn clear_cache() -> Result<(usize, usize)> {
    let b = Selected::open()?;
    let before = b.memory()?.cache;
    b.clear_cache()?;
    Ok((before, b.memory()?.cache))
}

fn set_limit(bytes: usize) -> Result<usize> {
    Selected::open()?.set_memory_limit(bytes)
}

fn reset_peak() -> Result<()> {
    Selected::open()?.reset_peak()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use crate::plan::Weights;
    use crate::Session;

    #[test]
    fn clearing_empties_the_cache() {
        let (config, weights) = fixtures::scaled_mean();
        let mut session = Session::open(&config, Weights::Inline(&weights)).unwrap();
        session.run_step(&fixtures::batch_x(&[1.0, 2.0, 3.0, 4.0])).unwrap();
        // A step's working buffers, and then the session's own.
        drop(session);

        let (before, after) = Memory::clear_cache().unwrap();

        assert!(before > 0, "a step and a drop leave the allocator holding buffers");
        assert_eq!(after, 0, "and clearing gives all of them back");
    }
}
