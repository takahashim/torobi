//! Running a plan: forward, and forward-with-gradients.
//!
//! Nothing here is stateful. Every function takes the backend, the plan,
//! the current parameters and the step's bound inputs, and returns values;
//! what to do with them is [`crate::state::TrainState`]'s business. Keeping
//! the two apart is what makes the transaction in `advance` reviewable:
//! this file decides what the numbers are, that one decides when they
//! become real.

use std::collections::BTreeMap;

use anyhow::Result;

use crate::autodiff::{self, Wanted};
use crate::backend::{Backend, Prim};
use crate::interp::{self, Tapped, Taps, Watch};
use crate::op::{Program, OBJECTIVE};
use crate::plan::{Model, Plan};
use crate::state::Pass;

/// What the models produced, by model and output name.
pub type Produced<V> = BTreeMap<(String, String), V>;

/// Runs the models and hands back what they produced.
///
/// The objective does not run: what it produces is the loss, and this is
/// for a caller that wants a model's own output (an embedding, a set of
/// logits). No randomness, so it is the evaluation pass that `evaluate`
/// is, and nothing here is stateful, so nothing about the run moves.
///
/// The taps report it, as they report any pass, except the objective's:
/// what did not run has nothing to say.
pub fn produce<B: Backend>(
    b: &B,
    plan: &Plan,
    params: &[B::Value],
    fields: &BTreeMap<String, B::Value>,
    watch: &mut Watch<'_, B::Value>,
) -> Result<Produced<B::Value>> {
    Ok(models(b, plan, params, fields, None, watch)?.0)
}

/// Every model, in order, each reading what the ones before it produced.
///
/// The one loop both passes are made of. `rng` is the step's randomness
/// and the mode with it: a key means a training pass, and the key that
/// comes back is what is left for the objective. No key means an
/// evaluation, where the random ops stand aside.
#[allow(clippy::type_complexity)]
fn models<B: Backend>(
    b: &B,
    plan: &Plan,
    params: &[B::Value],
    fields: &BTreeMap<String, B::Value>,
    rng: Option<&B::Value>,
    watch: &mut Watch<'_, B::Value>,
) -> Result<(Produced<B::Value>, Option<B::Value>)> {
    let mut produced = Produced::new();
    // One key per graph, split from the step's, so a model and the
    // objective never draw the same numbers.
    let mut key = rng.cloned();
    for Model {
        name,
        program,
        slice,
    } in &plan.models
    {
        let inputs = resolve(program, fields, &produced, name)?;
        let mine = model_key(b, &mut key)?;
        let values = interp::evaluate_tapped(
            b,
            program,
            &params[slice.clone()],
            &inputs,
            mine.as_ref(),
            name,
            watch,
        )?;
        for (output, value) in values {
            produced.insert((name.clone(), output), value);
        }
    }
    Ok((produced, key))
}

/// Runs every model, then the objective over their outputs.
///
/// `rng` is both the randomness and the mode: a key means a training pass,
/// and no key means an evaluation, where the random ops stand aside (see
/// [`crate::interp::evaluate_tapped`]).
pub fn forward<B: Backend>(
    b: &B,
    plan: &Plan,
    params: &[B::Value],
    fields: &BTreeMap<String, B::Value>,
    rng: Option<&B::Value>,
    watch: &mut Watch<'_, B::Value>,
) -> Result<B::Value> {
    let (outputs, key) = models(b, plan, params, fields, rng, watch)?;

    let Some(objective) = plan.objective.as_ref() else {
        // No objective: a single model's only output is the loss.
        let mut values = outputs.into_values();
        return values
            .next()
            .ok_or_else(|| anyhow::anyhow!("the model produced no output"));
    };

    let inputs = resolve(objective, fields, &outputs, OBJECTIVE)?;
    let produced =
        interp::evaluate_tapped(b, objective, &[], &inputs, key.as_ref(), OBJECTIVE, watch)?;
    produced
        .into_values()
        .next()
        .ok_or_else(|| anyhow::anyhow!("the objective produced no output"))
}

/// One model's key, split from the step's, which moves on. No key is no
/// key: an evaluation pass. The one place this split is written, so the
/// engine's autodiff draws what the plain forward draws.
pub(crate) fn model_key<B: Backend>(b: &B, key: &mut Option<B::Value>) -> Result<Option<B::Value>> {
    match key {
        Some(current) => {
            let next = b.run(&Prim::SplitKey(0), &[current])?;
            let mine = b.run(&Prim::SplitKey(1), &[current])?;
            *key = Some(next);
            Ok(Some(mine))
        }
        None => Ok(None),
    }
}

/// One graph's inputs, each read from its declared source.
pub(crate) fn resolve<V: Clone>(
    program: &Program,
    fields: &BTreeMap<String, V>,
    outputs: &BTreeMap<(String, String), V>,
    where_: &str,
) -> Result<BTreeMap<String, V>> {
    program
        .inputs
        .iter()
        .map(|spec| {
            let value = if let Some(field) = spec.batch_field() {
                fields
                    .get(field)
                    .cloned()
                    .ok_or_else(|| anyhow::anyhow!("{where_}: no batch field {field:?}"))?
            } else {
                let (model, output) = spec.model_output().ok_or_else(|| {
                    anyhow::anyhow!("{where_}: input {:?} has no source", spec.name)
                })?;
                outputs
                    .get(&(model.to_string(), output.to_string()))
                    .cloned()
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "{where_}: {model}.{output} has not been produced; \
                             a model must be declared before what reads it"
                        )
                    })?
            };
            Ok((spec.name.clone(), value))
        })
        .collect()
}

/// The loss and its gradients, and what the taps saw on the way.
///
/// The taps are collected from a forward pass of their own rather than
/// from inside the differentiated one: a traced pass produces values that
/// belong to the trace, and reading them out is not what a tap means. The
/// cost is one forward per step while a tap is on, which is why taps are
/// opt-in.
#[allow(clippy::type_complexity)]
pub fn differentiate<B: Backend>(
    b: &B,
    plan: &Plan,
    pass: Pass<'_, B::Value>,
    fields: &BTreeMap<String, B::Value>,
    taps: &Taps,
) -> Result<(B::Value, Vec<B::Value>, Tapped<B::Value>)> {
    let rng = pass.rng;
    let wanted = Wanted {
        params: pass.argnums,
        fields: &[],
    };
    let grads = autodiff::differentiate(b, plan, pass.params, fields, Some(rng), &wanted)?;
    let (loss, grads) = (grads.loss, grads.params);
    b.sync(std::iter::once(&loss).chain(grads.iter()))?;

    let mut collected = Tapped::new();
    if !taps.is_empty() {
        forward(
            b,
            plan,
            pass.params,
            fields,
            Some(rng),
            &mut Watch::new(taps, &mut collected),
        )?;
        b.sync(collected.values())?;
    }
    Ok((loss, grads, collected))
}

/// The loss and its gradients with respect to named batch fields, rather
/// than to the parameters.
///
/// What a gradient cache is defined in terms of: the loss over
/// representations that were computed elsewhere, differentiated with
/// respect to those representations, so the parts that produced them can
/// be re-run with the answer as their seed.
///
/// No randomness, for the same reason [`evaluate`] draws none: this is
/// read as a value, and a draw would make it a sample of one. Taps are not
/// collected either; a caller that wants to watch this pass evaluates it.
pub fn differentiate_fields<B: Backend>(
    b: &B,
    plan: &Plan,
    params: &[B::Value],
    fields: &BTreeMap<String, B::Value>,
    of: &[String],
) -> Result<(B::Value, Vec<B::Value>)> {
    let mut missing = of.iter().filter(|name| !fields.contains_key(*name));
    if let Some(name) = missing.next() {
        anyhow::bail!(
            "{name:?} is not in this batch, so there is nothing to differentiate by \
             (this batch has {:?})",
            fields.keys().collect::<Vec<_>>()
        );
    }

    let wanted = Wanted {
        params: &[],
        fields: of,
    };
    let grads = autodiff::differentiate(b, plan, params, fields, None, &wanted)?;
    let (loss, grads) = (grads.loss, grads.fields);
    b.sync(std::iter::once(&loss).chain(grads.iter()))?;
    Ok((loss, grads))
}

/// The loss for one batch, without gradients and without randomness.
///
/// What a validation set is read with. Running `differentiate` and throwing
/// the gradients away would pay for a backward pass nobody asked for, and
/// would sample dropout, which would make the number noise.
pub fn evaluate<B: Backend>(
    b: &B,
    plan: &Plan,
    params: &[B::Value],
    fields: &BTreeMap<String, B::Value>,
    taps: &Taps,
) -> Result<(B::Value, Tapped<B::Value>)> {
    let mut collected = Tapped::new();
    let loss = forward(
        b,
        plan,
        params,
        fields,
        None,
        &mut Watch::new(taps, &mut collected),
    )?;
    b.sync(std::iter::once(&loss).chain(collected.values()))?;
    Ok((loss, collected))
}
