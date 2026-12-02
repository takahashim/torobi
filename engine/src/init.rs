//! Building a parameter from what the graph says it should start as.
//!
//! A GraphConfig declares an initializer per parameter, and until now
//! nobody read it: every run was handed its parameters. Fine-tuning is
//! what changes that. A classification head put on top of a published
//! encoder exists in no checkpoint, so it has to come from its
//! declaration, while everything under it comes from the file.
//!
//! Drawn from the run's seed, not from a global. `docs/plan.md` section
//! 11.1 lists "parameter 初期化 seed" among the state a reproducible run
//! must manage explicitly, and this is where that begins: the same seed
//! and the same graph give the same starting parameters, on any machine.

use anyhow::{Context, Result};
use crate::mlxc::Array;
use serde_json::Value;

use crate::graph::ParameterSpec;

/// One parameter, as its declaration says it should start.
///
/// `key` is this parameter's own, split from the run's by the caller, so
/// that what one parameter draws does not depend on how many were built
/// before it.
pub fn build(spec: &ParameterSpec, key: &Array) -> Result<Array> {
    let kind = spec
        .initializer
        .get("type")
        .and_then(Value::as_str)
        .with_context(|| format!("parameter {:?}: its initializer has no type", spec.path))?;
    let shape = &spec.shape;

    Ok(match kind {
        "zeros" => Array::zeros::<f32>(shape)?,
        "ones" => Array::ones::<f32>(shape)?,
        "normal" => {
            let std = number(spec, "std").unwrap_or(0.02);
            crate::mlxc::random::normal::<f32>(shape, 0.0, std, key)?
        }
        // Kaiming uniform as PyTorch's `Linear` uses it
        // (`kaiming_uniform_(w, a=sqrt(5))`): bound 1 / sqrt(fan_in),
        // where fan_in is the last dimension of a [out, in] weight. PEFT
        // starts a LoRA A the same way and mlx-lm with the same bound, so
        // an adapter trained here starts where theirs do. (Kaiming's own
        // default, a = 0, gives sqrt(6 / fan_in), 2.45 times as wide: an
        // A that wide trains as if at 2.45 times the learning rate.)
        "kaiming_uniform" => {
            let fan_in = *shape.last().with_context(|| {
                format!("parameter {:?}: kaiming_uniform wants a shape", spec.path)
            })? as f32;
            anyhow::ensure!(
                fan_in > 0.0,
                "parameter {:?}: kaiming_uniform wants a positive last dimension",
                spec.path
            );
            let bound = fan_in.sqrt().recip();
            crate::mlxc::random::uniform::<f32>(-bound, bound, shape, key)?
        }
        other => anyhow::bail!(
            "parameter {:?}: initializer {other:?} is not one this engine builds \
             (zeros, ones, normal, kaiming_uniform)",
            spec.path
        ),
    })
}

fn number(spec: &ParameterSpec, key: &str) -> Option<f32> {
    spec.initializer.get(key).and_then(Value::as_f64).map(|v| v as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A LoRA A on Qwen2.5-0.5B's width fills the bound PyTorch's `Linear`
    /// and PEFT draw from, 1 / sqrt(896), and goes no further.
    #[test]
    fn kaiming_uniform_draws_within_one_over_the_root_of_fan_in() {
        crate::runtime::runtime()
            .execute(|| {
                let mut initializer = serde_json::Map::new();
                initializer.insert("type".into(), "kaiming_uniform".into());
                let spec = ParameterSpec {
                    path: "a".into(),
                    shape: vec![8, 896],
                    dtype: "float32".into(),
                    initializer,
                    trainable: true,
                };
                let drawn = build(&spec, &crate::mlxc::random::key(42)?)?;
                drawn.eval()?;
                let widest = drawn.as_slice::<f32>()?.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let bound = 1.0 / 896f32.sqrt();
                assert!(widest <= bound, "{widest} is outside +-{bound}");
                // (7168 draws: the widest comes within 1% of the bound)
                assert!(widest > 0.99 * bound, "{widest} does not reach +-{bound}");
                Ok(())
            })
            .unwrap();
    }
}
