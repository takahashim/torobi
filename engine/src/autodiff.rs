//! The engine's own backward pass (docs/wgpu.md 3.2, 4.2).
//!
//! The graph is static, so what the backward pass computes is settled when
//! the plan opens: every node's op is known, and so is which of its inputs
//! lead to something differentiated. What happens at a step is the forward
//! pass with its values kept (`interp::trace`), then the same nodes in
//! reverse order, each handing the gradient of its output to its inputs by
//! the rule in [`vjp`]. There is no tape: nothing is recorded at run time
//! that was not written here.
//!
//! The arithmetic is the backend's, one prim at a time, so the same rules
//! give the same gradients on MLX and on wgpu. MLX's own autodiff stood
//! beside this through Phase 4 as the thing to compare against, and went
//! once every comparison was on record (docs/wgpu.md 9); the tests here
//! hold the rules against central differences instead.
//!
//! What a rule has to get right, beyond the calculus:
//!
//! - **dtype.** A gradient is in the dtype of what it is the gradient of.
//!   Scalar forms (`MulScalar`) keep a half dtype where `Scalar` would
//!   promote, which is why the rules are written with them; a rule that
//!   computes in f32 (the norms, attention) casts back at the end, and
//!   [`Flow::add`] casts whatever arrives to the destination's dtype.
//! - **shape.** Broadcasting's inverse is `sum_to(g, like)`: the shape is
//!   dynamic, so the rule names the operand rather than a number.
//! - **sharing.** A value read twice gets the sum of what its readers hand
//!   back (a tied embedding, docs/plan.md 12).

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result};

use crate::backend::{Backend, Dtype, Ops, Prim, Value};
use crate::executor;
use crate::graph::Ref;
use crate::interp::{self, Tapped, Traced, Watch};
use crate::op::{Node, Op, Program, OBJECTIVE};
use crate::plan::Plan;
use crate::tensor::{Tensor, Values};

/// What a differentiation is asked for: positions in the parameter vector,
/// and batch fields by name.
pub struct Wanted<'a> {
    pub params: &'a [i32],
    pub fields: &'a [String],
}

/// The loss and the gradients asked for, each parallel to `Wanted`'s
/// lists. A parameter or field the loss does not reach gets zeros of its
/// shape, as MLX hands back.
pub struct Grads<V> {
    pub loss: V,
    pub params: Vec<V>,
    pub fields: Vec<V>,
}

/// One program's forward pass as the backward pass reads it.
struct Pass<'a, V> {
    name: &'a str,
    program: &'a Program,
    inputs: BTreeMap<String, V>,
    traced: Traced<V>,
    /// Where the program's parameters start in the plan's vector.
    offset: usize,
    /// Which nodes lead to something wanted, and which inputs do.
    live_nodes: Vec<bool>,
    live_inputs: Vec<bool>,
}

/// Runs the plan forward with `rng` (a key means a training pass, as in
/// [`executor::forward`]) and then backward, and hands back the loss and
/// the gradients `wanted` names.
pub fn differentiate<B: Backend>(
    b: &B,
    plan: &Plan,
    params: &[B::Value],
    fields: &BTreeMap<String, B::Value>,
    rng: Option<&B::Value>,
    wanted: &Wanted<'_>,
) -> Result<Grads<B::Value>> {
    let wanted_params: BTreeSet<usize> = wanted.params.iter().map(|&i| i as usize).collect();
    let wanted_fields: BTreeSet<&str> = wanted.fields.iter().map(String::as_str).collect();

    // --- forward, every program in order, with liveness worked out as we go ---
    let mut passes: Vec<Pass<'_, B::Value>> = Vec::with_capacity(plan.models.len() + 1);
    let mut produced: BTreeMap<(String, String), B::Value> = BTreeMap::new();
    let mut live_outputs: BTreeMap<(String, String), bool> = BTreeMap::new();
    let mut key = rng.cloned();
    let mut sink = Tapped::new();
    for model in &plan.models {
        let inputs = executor::resolve(&model.program, fields, &produced, &model.name)?;
        let mine = executor::model_key(b, &mut key)?;
        let slice = &params[model.slice.clone()];
        let mut watch = Watch::none(&mut sink);
        let live = liveness(
            &model.program,
            model.slice.start,
            &wanted_params,
            &wanted_fields,
            &live_outputs,
        );
        let keep = kept(&model.program, &live.0);
        let traced = interp::trace(
            b,
            &model.program,
            slice,
            &inputs,
            mine.as_ref(),
            &model.name,
            &mut watch,
            &keep,
        )?;
        let pass = Pass::new(&model.name, &model.program, inputs, traced, model.slice.start, live);
        for (output, r) in &model.program.outputs {
            produced.insert((model.name.clone(), output.clone()), pass.read(r)?);
            live_outputs.insert((model.name.clone(), output.clone()), pass.live(r));
        }
        passes.push(pass);
    }

    // Where the loss is: the objective's first output, or without an
    // objective the single model's only one (the first produced, in the
    // order `executor::forward` reads them).
    let loss_at: (usize, Ref);
    if let Some(objective) = plan.objective.as_ref() {
        let inputs = executor::resolve(objective, fields, &produced, OBJECTIVE)?;
        let mut watch = Watch::none(&mut sink);
        let live = liveness(objective, 0, &wanted_params, &wanted_fields, &live_outputs);
        let keep = kept(objective, &live.0);
        let traced = interp::trace(
            b,
            objective,
            &[],
            &inputs,
            key.as_ref(),
            OBJECTIVE,
            &mut watch,
            &keep,
        )?;
        let pass = Pass::new(OBJECTIVE, objective, inputs, traced, 0, live);
        let (_, r) = objective
            .outputs
            .first()
            .ok_or_else(|| anyhow::anyhow!("the objective produced no output"))?;
        loss_at = (passes.len(), *r);
        passes.push(pass);
    } else {
        let (model, output) = produced
            .keys()
            .next()
            .ok_or_else(|| anyhow::anyhow!("the model produced no output"))?;
        let at = plan
            .models
            .iter()
            .position(|m| &m.name == model)
            .expect("a produced output names its model");
        let (_, r) = plan.models[at]
            .program
            .outputs
            .iter()
            .find(|(name, _)| name == output)
            .expect("declared");
        loss_at = (at, *r);
    }
    let loss = passes[loss_at.0].read(&loss_at.1)?;

    // --- backward, the programs in reverse ---
    let seed = b.run(
        &Prim::Ones {
            shape: loss.shape().to_vec(),
            dtype: loss.dtype(),
        },
        &[],
    )?;
    let mut pending: BTreeMap<(String, String), B::Value> = BTreeMap::new();
    let mut param_grads: BTreeMap<usize, B::Value> = BTreeMap::new();
    let mut field_grads: BTreeMap<String, B::Value> = BTreeMap::new();
    // Each model's outputs were cloned into `produced`, which keeps the
    // next program's inputs alive while this one's values are released.
    drop(produced);
    for (at, pass) in passes.into_iter().enumerate().rev() {
        let (name, program, offset) = (pass.name, pass.program, pass.offset);
        let mut flow = Flow::new(b, pass);
        if at == loss_at.0 {
            flow.add(&loss_at.1, seed.clone())?;
        }
        if name != OBJECTIVE {
            for (output, r) in &program.outputs {
                if let Some(g) = pending.remove(&(name.to_string(), output.clone())) {
                    flow.add(r, g)?;
                }
            }
        }
        let reached = flow.run()?;
        for (index, grad) in reached.params {
            accumulate(b, &mut param_grads, offset + index, grad)?;
        }
        for (k, grad) in reached.inputs {
            let spec = &program.inputs[k];
            if let Some(field) = spec.batch_field() {
                if wanted_fields.contains(field) {
                    let slot = field_grads.entry(field.to_string());
                    match slot {
                        std::collections::btree_map::Entry::Vacant(v) => {
                            v.insert(grad);
                        }
                        std::collections::btree_map::Entry::Occupied(mut o) => {
                            let sum = b.add(o.get(), &grad)?;
                            o.insert(sum);
                        }
                    }
                }
            } else if let Some((model, output)) = spec.model_output() {
                let key = (model.to_string(), output.to_string());
                match pending.remove(&key) {
                    None => {
                        pending.insert(key, grad);
                    }
                    Some(held) => {
                        pending.insert(key, b.add(&held, &grad)?);
                    }
                }
            }
        }
    }

    let params = wanted
        .params
        .iter()
        .map(|&i| match param_grads.remove(&(i as usize)) {
            Some(grad) => Ok(grad),
            None => b.zeros_like(&params[i as usize]),
        })
        .collect::<Result<Vec<_>>>()?;
    let fields = wanted
        .fields
        .iter()
        .map(|name| match field_grads.remove(name) {
            Some(grad) => Ok(grad),
            None => b.zeros_like(&fields[name]),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Grads {
        loss,
        params,
        fields,
    })
}

fn accumulate<B: Backend>(
    b: &B,
    into: &mut BTreeMap<usize, B::Value>,
    index: usize,
    grad: B::Value,
) -> Result<()> {
    let sum = match into.remove(&index) {
        None => grad,
        Some(held) => b.add(&held, &grad)?,
    };
    into.insert(index, sum);
    Ok(())
}

/// Which nodes and inputs of a program lead to something wanted: `(nodes,
/// inputs)`. Worked out before the forward pass runs, so the pass knows
/// which values the backward one will read (`kept`).
fn liveness(
    program: &Program,
    offset: usize,
    wanted_params: &BTreeSet<usize>,
    wanted_fields: &BTreeSet<&str>,
    live_outputs: &BTreeMap<(String, String), bool>,
) -> (Vec<bool>, Vec<bool>) {
    {
        // An input is live if the loss's gradient by it is wanted, or it
        // carries a model's output that is.
        let live_inputs: Vec<bool> = program
            .inputs
            .iter()
            .map(|spec| {
                if let Some(field) = spec.batch_field() {
                    wanted_fields.contains(field)
                } else if let Some((model, output)) = spec.model_output() {
                    live_outputs
                        .get(&(model.to_string(), output.to_string()))
                        .copied()
                        .unwrap_or(false)
                } else {
                    false
                }
            })
            .collect();
        // A node is live if it is a wanted parameter or reads something
        // live; `stop_gradient` cuts the edge.
        let mut live_nodes = Vec::with_capacity(program.nodes.len());
        for node in &program.nodes {
            let live = match &node.op {
                Op::Parameter(index) => wanted_params.contains(&(offset + index)),
                Op::StopGradient => false,
                _ => node.inputs.iter().any(|r| match r {
                    Ref::Input(k) => live_inputs[*k],
                    Ref::Node(j) => live_nodes[*j],
                }),
            };
            live_nodes.push(live);
        }
        (live_nodes, live_inputs)
    }
}

/// Which forward values the backward pass will read, so `interp::trace`
/// keeps those and releases the rest at their last forward read: a node's
/// own value where its rule reads `y`, and each input a rule reads as `x`.
/// A rule that only asks an input's shape or dtype is served from
/// `Traced::meta`. Only live nodes run a rule.
fn kept(program: &Program, live_nodes: &[bool]) -> Vec<bool> {
    let mut keep = vec![false; program.nodes.len()];
    for (i, node) in program.nodes.iter().enumerate() {
        if !live_nodes[i] {
            continue;
        }
        let (x, y) = reads(&node.op, node.inputs.len());
        keep[i] |= y;
        for (r, read) in node.inputs.iter().zip(x) {
            if let (Ref::Node(j), true) = (r, read) {
                keep[*j] = true;
            }
        }
    }
    keep
}

/// What a node's backward rule (`vjp`) reads of the forward pass: which of
/// its inputs' values, and whether its own output's. The table is checked
/// by every differentiation: a rule that reads what it did not declare is
/// handed a released value and fails saying so (`Seen::value`).
fn reads(op: &Op, inputs: usize) -> (Vec<bool>, bool) {
    let all = vec![true; inputs];
    let none = vec![false; inputs];
    let only = |which: &[usize]| -> Vec<bool> { (0..inputs).map(|i| which.contains(&i)).collect() };
    match op {
        Op::Parameter(_) | Op::StopGradient => (none, false),
        Op::Add | Op::Sub => (none, false),
        Op::Mul | Op::SiluMul | Op::GeluMul => (all, false),
        Op::Div => (only(&[1]), true),
        Op::AddScalar(_) | Op::SubScalar(_) | Op::MulScalar(_) | Op::DivScalar(_) => (none, false),
        Op::RdivScalar(_) => (all, true),
        Op::Neg => (none, false),
        Op::Abs | Op::Square | Op::Log | Op::Relu | Op::Gelu | Op::GeluTanh => (all, false),
        Op::Sqrt | Op::Exp | Op::Sigmoid | Op::Tanh => (none, true),
        Op::Dropout(_) => (none, false),
        Op::Softmax { .. } => (none, true),
        Op::Mean { .. } | Op::Sum { .. } => (none, false),
        Op::Max { .. } => (all, true),
        Op::Transpose(_) | Op::Reshape(_) | Op::Slice { .. } | Op::Cast(_) => (none, false),
        Op::Matmul => (all, false),
        Op::QuantizedMatmul(_) => ((0..inputs).map(|i| i > 0).collect(), false),
        Op::Take => (only(&[1]), false),
        Op::LayerNorm { .. } => (only(&[0, 1]), false),
        Op::RmsNorm { .. } => (all, false),
        Op::Rope { .. } => (none, false),
        Op::Sdpa { .. } => (all, false),
        Op::CrossEntropy => (all, false),
    }
}

/// A forward value as a backward rule sees it: its shape and dtype always,
/// its value only where `reads` said the rule would read it.
struct Seen<V> {
    shape: Vec<i32>,
    dtype: Dtype,
    value: Option<V>,
    /// Whether the node is a plain `[1, 0]` transpose of a matrix: what a
    /// linear layer makes of its `[out, in]` weight.
    transposed: bool,
}

impl<V: Value> Seen<V> {
    fn of(v: V) -> Self {
        Self {
            shape: v.shape().to_vec(),
            dtype: v.dtype(),
            value: Some(v),
            transposed: false,
        }
    }

    fn shape(&self) -> &[i32] {
        &self.shape
    }

    fn ndim(&self) -> usize {
        self.shape.len()
    }

    fn dtype(&self) -> Dtype {
        self.dtype
    }

    fn value(&self) -> Result<&V> {
        self.value.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "a backward rule reads a {:?} value of {:?} that the forward pass released; \
                 `reads` does not say the rule reads it",
                self.dtype,
                self.shape
            )
        })
    }
}

impl<'a, V: Value> Pass<'a, V> {
    fn new(
        name: &'a str,
        program: &'a Program,
        inputs: BTreeMap<String, V>,
        traced: Traced<V>,
        offset: usize,
        (live_nodes, live_inputs): (Vec<bool>, Vec<bool>),
    ) -> Self {
        Self {
            name,
            program,
            inputs,
            traced,
            offset,
            live_nodes,
            live_inputs,
        }
    }

    fn read(&self, r: &Ref) -> Result<V> {
        interp::read(r, self.program, &self.inputs, &self.traced.values)
    }

    /// The shape and dtype of what `r` names, whether or not its value stayed.
    fn meta(&self, r: &Ref) -> Result<(Vec<i32>, Dtype)> {
        match r {
            Ref::Input(_) => {
                let v = self.read(r)?;
                Ok((v.shape().to_vec(), v.dtype()))
            }
            Ref::Node(j) => Ok(self.traced.meta[*j].clone()),
        }
    }

    fn live(&self, r: &Ref) -> bool {
        match r {
            Ref::Input(k) => self.live_inputs[*k],
            Ref::Node(j) => self.live_nodes[*j],
        }
    }
}

/// Gradients flowing backward through one program.
///
/// It owns the pass so that forward values can go as the backward passes
/// them: node `i`'s value is read by its own rule and by the rules of the
/// nodes after it, all of which have run by the time `i` is reached in
/// reverse, so it is dropped there. Held to the end, a 1.5B LoRA step at
/// seq 512 kept 7.7 GiB past the weights; see docs/wgpu.md Phase 5.
struct Flow<'a, B: Backend> {
    b: &'a B,
    pass: Pass<'a, B::Value>,
    values: Vec<Option<B::Value>>,
    masks: Vec<Option<B::Value>>,
    nodes: Vec<Option<B::Value>>,
    inputs: Vec<Option<B::Value>>,
}

/// What flowed out of a program: to its parameters (by position in its
/// own slice) and to its inputs (by position).
struct Reached<V> {
    params: Vec<(usize, V)>,
    inputs: Vec<(usize, V)>,
}

impl<'a, B: Backend> Flow<'a, B> {
    fn new(b: &'a B, mut pass: Pass<'a, B::Value>) -> Self {
        let values = std::mem::take(&mut pass.traced.values);
        let masks = std::mem::take(&mut pass.traced.masks);
        Self {
            b,
            nodes: (0..pass.program.nodes.len()).map(|_| None).collect(),
            inputs: (0..pass.program.inputs.len()).map(|_| None).collect(),
            pass,
            values,
            masks,
        }
    }

    /// The forward value `r` names as a rule sees it: shape and dtype, and
    /// the value where the forward pass kept it.
    fn seen(&self, r: &Ref) -> Result<Seen<B::Value>> {
        match r {
            Ref::Input(_) => Ok(Seen::of(self.pass.read(r)?)),
            Ref::Node(j) => {
                let (shape, dtype) = self.pass.traced.meta[*j].clone();
                let transposed = matches!(
                    &self.pass.program.nodes[*j].op,
                    Op::Transpose(axes) if shape.len() == 2 && axes[..] == [1, 0]
                );
                Ok(Seen {
                    shape,
                    dtype,
                    value: self.values[*j].clone(),
                    transposed,
                })
            }
        }
    }

    /// Hands `grad` to what `r` names, summing with what is already there
    /// and in the dtype of what it is the gradient of.
    fn add(&mut self, r: &Ref, grad: B::Value) -> Result<()> {
        if !self.pass.live(r) {
            return Ok(());
        }
        let (_, dtype) = self.pass.meta(r)?;
        let grad = self.b.cast(&grad, dtype)?;
        let slot = match r {
            Ref::Input(k) => &mut self.inputs[*k],
            Ref::Node(j) => &mut self.nodes[*j],
        };
        *slot = Some(match slot.take() {
            None => grad,
            Some(held) => self.b.add(&held, &grad)?,
        });
        Ok(())
    }

    fn run(mut self) -> Result<Reached<B::Value>> {
        let program = self.pass.program;
        let mut params = Vec::new();
        for (i, node) in program.nodes.iter().enumerate().rev() {
            // Nothing after this node is still to run, so its forward
            // value is read here for the last time.
            let y = self.values[i].take();
            let mask = self.masks[i].take();
            let Some(g) = self.nodes[i].take() else {
                continue;
            };
            if let Op::Parameter(index) = &node.op {
                params.push((*index, g));
                continue;
            }
            let x: Vec<Seen<B::Value>> = node
                .inputs
                .iter()
                .map(|r| self.seen(r))
                .collect::<Result<_>>()?;
            let wants: Vec<bool> = node.inputs.iter().map(|r| self.pass.live(r)).collect();
            let (shape, dtype) = self.pass.traced.meta[i].clone();
            let y = Seen {
                shape,
                dtype,
                value: y,
                transposed: false,
            };
            let grads = vjp(self.b, node, &x, &y, &g, mask.as_ref(), &wants).with_context(|| {
                format!("{}: node {i} ({:?}): backward", self.pass.name, node.op)
            })?;
            drop((x, y, mask, g));
            for (r, grad) in node.inputs.iter().zip(grads) {
                if let Some(grad) = grad {
                    self.add(r, grad)?;
                }
            }
        }
        let inputs = self
            .inputs
            .into_iter()
            .enumerate()
            .filter_map(|(k, g)| g.map(|g| (k, g)))
            .collect();
        Ok(Reached { params, inputs })
    }
}

/// The vector-Jacobian product of one node: `g` is the gradient of the
/// loss by the node's output `y`, and what comes back is the gradient by
/// each input `x[i]`, or `None` where no gradient flows (an index, a
/// packed weight, an input nobody wants).
///
/// The table of docs/wgpu.md 4.2, one arm per op. `wants[i]` says whether
/// anything downstream reads the gradient by `x[i]`; a rule may skip the
/// arithmetic for an input nobody wants, and must for one that has no
/// gradient (ids, a quantized weight), so that a backend is never asked
/// for one.
#[allow(clippy::too_many_arguments)]
fn vjp<B: Backend>(
    b: &B,
    node: &Node,
    x: &[Seen<B::Value>],
    y: &Seen<B::Value>,
    g: &B::Value,
    mask: Option<&B::Value>,
    wants: &[bool],
) -> Result<Vec<Option<B::Value>>> {
    let mut out: Vec<Option<B::Value>> = (0..x.len()).map(|_| None).collect();
    // The rule for one input, computed only when wanted.
    macro_rules! put {
        ($i:expr, $f:expr) => {
            if wants[$i] {
                out[$i] = Some($f?);
            }
        };
    }
    let u = |prim: Prim, v: &B::Value| b.unary(prim, v);
    match &node.op {
        Op::Parameter(_) | Op::StopGradient => {}

        // --- elementwise, two inputs: broadcasting undone by sum_to ---
        Op::Add => {
            put!(0, b.sum_to_shape(g, x[0].shape()));
            put!(1, b.sum_to_shape(g, x[1].shape()));
        }
        Op::Sub => {
            put!(0, b.sum_to_shape(g, x[0].shape()));
            put!(1, b.sum_to_shape(&u(Prim::Neg, g)?, x[1].shape()));
        }
        Op::Mul => {
            put!(0, b.sum_to_shape(&b.mul(g, x[1].value()?)?, x[0].shape()));
            put!(1, b.sum_to_shape(&b.mul(g, x[0].value()?)?, x[1].shape()));
        }
        Op::SiluMul => {
            let (xv, yv) = (x[0].value()?, x[1].value()?);
            put!(0, b.sum_to_shape(&b.run(&Prim::SiluMulGradX, &[xv, yv, g])?, x[0].shape()));
            put!(1, b.sum_to_shape(&b.run(&Prim::SiluMulGradY, &[xv, g])?, x[1].shape()));
        }
        Op::GeluMul => {
            let (xv, yv) = (x[0].value()?, x[1].value()?);
            put!(0, b.sum_to_shape(&b.run(&Prim::GeluMulGradX, &[xv, yv, g])?, x[0].shape()));
            put!(1, b.sum_to_shape(&b.run(&Prim::GeluMulGradY, &[xv, g])?, x[1].shape()));
        }
        Op::Div => {
            put!(0, b.sum_to_shape(&b.div(g, x[1].value()?)?, x[0].shape()));
            // y = a / b, so ∂y/∂b = −a / b² = −y / b.
            put!(
                1,
                b.sum_to_shape(&u(Prim::Neg, &b.div(&b.mul(g, y.value()?)?, x[1].value()?)?)?, x[1].shape())
            );
        }

        // --- elementwise with a number ---
        Op::AddScalar(_) | Op::SubScalar(_) => put!(0, Ok::<_, anyhow::Error>(g.clone())),
        Op::MulScalar(c) => put!(0, u(Prim::MulScalar(*c), g)),
        Op::DivScalar(c) => put!(0, u(Prim::DivScalar(*c), g)),
        // y = c / x, so ∂y/∂x = −c / x² = −y / x.
        Op::RdivScalar(_) => put!(0, u(Prim::Neg, &b.div(&b.mul(g, y.value()?)?, x[0].value()?)?)),

        // --- elementwise, one input ---
        Op::Neg => put!(0, u(Prim::Neg, g)),
        Op::Abs => put!(0, b.mul(g, &u(Prim::Sign, x[0].value()?)?)),
        Op::Sqrt => put!(0, b.div(g, &u(Prim::MulScalar(2.0), y.value()?)?)),
        Op::Square => put!(0, b.mul(g, &u(Prim::MulScalar(2.0), x[0].value()?)?)),
        Op::Exp => put!(0, b.mul(g, y.value()?)),
        Op::Log => put!(0, b.div(g, x[0].value()?)),
        Op::Relu => {
            let zero = b.run(
                &Prim::Scalar {
                    value: 0.0,
                    dtype: x[0].dtype(),
                },
                &[],
            )?;
            let positive = b.binary(Prim::Gt, x[0].value()?, &zero)?;
            put!(0, b.mul(g, &b.cast(&positive, g.dtype())?));
        }
        // y(1 − y.value()?) and 1 − y², with 1 − v as −(v − 1) to stay in v's dtype.
        Op::Sigmoid => put!(0, b.mul(g, &b.mul(y.value()?, &one_minus(b, y.value()?)?)?)),
        Op::Tanh => put!(0, b.mul(g, &one_minus(b, &b.square(y.value()?)?)?)),
        // y = x Φ(x): Φ(x) + x φ(x), with Φ through erf and φ through exp.
        Op::Gelu => {
            let inner = u(Prim::DivScalar(std::f32::consts::SQRT_2), x[0].value()?)?;
            let cdf = u(
                Prim::MulScalar(0.5),
                &u(Prim::AddScalar(1.0), &u(Prim::Erf, &inner)?)?,
            )?;
            let density = u(
                Prim::MulScalar(1.0 / (2.0 * std::f32::consts::PI).sqrt()),
                &u(Prim::Exp, &u(Prim::MulScalar(-0.5), &b.square(x[0].value()?)?)?)?,
            )?;
            put!(0, b.mul(g, &b.add(&cdf, &b.mul(x[0].value()?, &density)?)?));
        }
        // y = ½x(1 + t), t = tanh(u), u = √(2/π)(x + 0.044715x³):
        // ½(1 + t) + ½x(1 − t²)u'.
        Op::GeluTanh => {
            let k = (2.0 / std::f32::consts::PI).sqrt();
            let x2 = b.square(x[0].value()?)?;
            let cubic = b.add(x[0].value()?, &u(Prim::MulScalar(0.044715), &b.mul(x[0].value()?, &x2)?)?)?;
            let t = u(Prim::Tanh, &u(Prim::MulScalar(k), &cubic)?)?;
            let du = u(
                Prim::MulScalar(k),
                &u(
                    Prim::AddScalar(1.0),
                    &u(Prim::MulScalar(3.0 * 0.044715), &x2)?,
                )?,
            )?;
            let first = u(Prim::MulScalar(0.5), &u(Prim::AddScalar(1.0), &t)?)?;
            let second = b.mul(
                &u(Prim::MulScalar(0.5), x[0].value()?)?,
                &b.mul(&one_minus(b, &b.square(&t)?)?, &du)?,
            )?;
            put!(0, b.mul(g, &b.add(&first, &second)?));
        }
        // The mask the forward pass drew, or the identity when it drew
        // none (an evaluation pass).
        Op::Dropout(p) => match mask {
            Some(mask) => put!(0, u(Prim::DivScalar(1.0 - p), &b.mul(g, mask)?)),
            None => put!(0, Ok::<_, anyhow::Error>(g.clone())),
        },

        // --- along axes ---
        Op::Softmax { axis } => {
            let inner = b.run(
                &Prim::Sum {
                    axes: Some(vec![*axis]),
                    keepdims: true,
                },
                &[&b.mul(g, y.value()?)?],
            )?;
            put!(0, b.mul(y.value()?, &b.sub(g, &inner)?));
        }
        Op::Mean { axes, keepdims } => {
            let n: i32 = reduced_axes(axes.as_deref(), x[0].ndim())
                .iter()
                .map(|&a| x[0].shape()[a as usize])
                .product();
            let spread = spread(b, g, x[0].shape(), axes.as_deref(), *keepdims)?;
            put!(0, u(Prim::DivScalar(n as f32), &spread));
        }
        Op::Sum { axes, keepdims } => put!(0, spread(b, g, x[0].shape(), axes.as_deref(), *keepdims)),
        // Shared out equally among the positions that hold the maximum,
        // as MLX does.
        Op::Max { axes, keepdims } => {
            let wide_y = spread(b, y.value()?, x[0].shape(), axes.as_deref(), *keepdims)?;
            let hit = b.cast(&b.binary(Prim::Eq, x[0].value()?, &wide_y)?, x[0].dtype())?;
            let count = b.run(
                &Prim::Sum {
                    axes: Some(reduced_axes(axes.as_deref(), x[0].ndim())),
                    keepdims: true,
                },
                &[&hit],
            )?;
            let wide_g = spread(b, g, x[0].shape(), axes.as_deref(), *keepdims)?;
            put!(0, b.div(&b.mul(&wide_g, &hit)?, &count));
        }

        // --- shape ---
        Op::Transpose(axes) => {
            let n = x[0].ndim();
            let mut inverse = vec![0i32; n];
            for (i, &a) in axes.iter().enumerate() {
                let a = if a < 0 { a + n as i32 } else { a } as usize;
                inverse[a] = i as i32;
            }
            put!(0, u(Prim::Transpose(inverse), g));
        }
        Op::Reshape(_) => put!(0, u(Prim::Reshape(x[0].shape().to_vec()), g)),
        Op::Slice {
            axis,
            start,
            length,
        } => {
            let n = x[0].ndim() as i32;
            let a = if *axis < 0 { axis + n } else { *axis };
            let dim = x[0].shape()[a as usize];
            put!(
                0,
                u(
                    Prim::Pad {
                        axis: a,
                        before: *start,
                        after: dim - start - length
                    },
                    g
                )
            );
        }
        Op::Cast(_) => put!(0, b.cast(g, x[0].dtype())),

        // --- linear algebra ---
        Op::Matmul => {
            anyhow::ensure!(
                x[0].ndim() >= 2 && x[1].ndim() >= 2,
                "matmul: the backward pass wants matrices, not vectors ({:?} @ {:?})",
                x[0].shape(),
                x[1].shape()
            );
            put!(
                0,
                b.sum_to_shape(
                    &b.run(
                        &Prim::Matmul {
                            ta: false,
                            tb: true
                        },
                        &[g, x[1].value()?]
                    )?,
                    x[0].shape()
                )
            );
            // A weight shared across the batch takes the batch folded into
            // the rows, one GEMM over [B·M, K]ᵀ @ [B·M, N], rather than a
            // GEMM per batch entry and a sum over them: the sum would be
            // B copies of the weight's gradient, 0.5 GB each for an
            // embedding, written and then reduced.
            if B::CONTIGUOUS_WEIGHT_GRAD && contiguous_weight_grad() && x[1].transposed && g.ndim() == x[0].ndim() {
                // `x @ Wᵀ` with `W` stored `[out, in]`: the gradient by Wᵀ
                // is the transpose of the one by `W`, `gᵀ @ x`, and the
                // transpose rule after this turns it back. Asked for as
                // `gᵀ @ x` directly, the GEMM writes `W`'s gradient in
                // `W`'s own layout, and what reads it (the clip's norm, the
                // optimizer's moments) reads it contiguous rather than as a
                // transposed view, which a kernel reads at a quarter of the
                // bandwidth (docs/wgpu.md, 2026-12-10).
                let (xr, gr);
                let (rows, outs) = if x[0].ndim() > 2 {
                    let k = x[0].shape()[x[0].ndim() - 1];
                    let n = g.shape()[g.ndim() - 1];
                    xr = u(Prim::Reshape(vec![-1, k]), x[0].value()?)?;
                    gr = u(Prim::Reshape(vec![-1, n]), g)?;
                    (&xr, &gr)
                } else {
                    (x[0].value()?, g)
                };
                put!(1, {
                    let dw = b.run(&Prim::Matmul { ta: true, tb: false }, &[outs, rows])?;
                    u(Prim::Transpose(vec![1, 0]), &dw)
                });
            } else if x[1].ndim() == 2 && x[0].ndim() > 2 && g.ndim() == x[0].ndim() {
                let k = x[0].shape()[x[0].ndim() - 1];
                let n = g.shape()[g.ndim() - 1];
                let rows = u(Prim::Reshape(vec![-1, k]), x[0].value()?)?;
                let outs = u(Prim::Reshape(vec![-1, n]), g)?;
                put!(
                    1,
                    b.run(
                        &Prim::Matmul {
                            ta: true,
                            tb: false
                        },
                        &[&rows, &outs]
                    )
                );
            } else {
                put!(
                    1,
                    b.sum_to_shape(
                        &b.run(
                            &Prim::Matmul {
                                ta: true,
                                tb: false
                            },
                            &[x[0].value()?, g]
                        )?,
                        x[1].shape()
                    )
                );
            }
        }
        // x @ Wᵀ, so ∂x = g @ W: the same kernel read the other way. The
        // weight, its scales and biases get no gradient (docs/qlora.md 3.2).
        Op::QuantizedMatmul(quantization) => {
            let rest: Vec<&B::Value> = x[1..].iter().map(Seen::value).collect::<Result<_>>()?;
            let refs: Vec<&B::Value> = std::iter::once(g).chain(rest).collect();
            put!(
                0,
                b.run(
                    &Prim::QuantizedMatmul {
                        quantization: *quantization,
                        transpose: false
                    },
                    &refs
                )
            );
        }
        // Rows of the table: the gradient lands on the rows that were
        // read, summed where an id repeats. Ids have no gradient.
        Op::Take => {
            let zeros = b.run(
                &Prim::Zeros {
                    shape: x[0].shape().to_vec(),
                    dtype: x[0].dtype(),
                },
                &[],
            )?;
            put!(0, b.run(&Prim::ScatterAdd { axis: 0 }, &[&zeros, x[1].value()?, g]));
        }

        // --- the semantic ops, in f32 and back ---
        Op::LayerNorm { eps } => {
            let (x32, w32, g32) = (wide(b, x[0].value()?)?, wide(b, x[1].value()?)?, wide(b, g)?);
            let mean = |v: &B::Value| {
                b.run(
                    &Prim::Mean {
                        axes: Some(vec![-1]),
                        keepdims: true,
                    },
                    &[v],
                )
            };
            let centred = b.sub(&x32, &mean(&x32)?)?;
            let variance = mean(&b.square(&centred)?)?;
            let rstd = u(Prim::Rsqrt, &u(Prim::AddScalar(*eps), &variance)?)?;
            let normed = b.mul(&centred, &rstd)?;
            let gw = b.mul(&g32, &w32)?;
            if wants[0] {
                let inner = b.sub(
                    &b.sub(&gw, &mean(&gw)?)?,
                    &b.mul(&normed, &mean(&b.mul(&gw, &normed)?)?)?,
                )?;
                out[0] = Some(b.cast(&b.mul(&rstd, &inner)?, x[0].dtype())?);
            }
            put!(
                1,
                b.cast(&b.sum_to(&b.mul(&g32, &normed)?, &w32)?, x[1].dtype())
            );
            if x.len() > 2 {
                put!(2, b.cast(&b.sum_to_shape(&g32, x[2].shape())?, x[2].dtype()));
            }
        }
        Op::RmsNorm { eps } => {
            let (x32, w32, g32) = (wide(b, x[0].value()?)?, wide(b, x[1].value()?)?, wide(b, g)?);
            let mean = |v: &B::Value| {
                b.run(
                    &Prim::Mean {
                        axes: Some(vec![-1]),
                        keepdims: true,
                    },
                    &[v],
                )
            };
            let r = u(
                Prim::Rsqrt,
                &u(Prim::AddScalar(*eps), &mean(&b.square(&x32)?)?)?,
            )?;
            let gw = b.mul(&g32, &w32)?;
            if wants[0] {
                // r·gw − r³·x·mean(gw·x)
                let r3 = b.mul(&r, &b.square(&r)?)?;
                let pulled = b.mul(&b.mul(&r3, &x32)?, &mean(&b.mul(&gw, &x32)?)?)?;
                out[0] = Some(b.cast(&b.sub(&b.mul(&r, &gw)?, &pulled)?, x[0].dtype())?);
            }
            put!(
                1,
                b.cast(
                    &b.sum_to(&b.mul(&g32, &b.mul(&x32, &r)?)?, &w32)?,
                    x[1].dtype()
                )
            );
        }
        // A rotation's transpose is the rotation the other way.
        Op::Rope { theta, freqs } => {
            put!(
                0,
                u(
                    Prim::Rope {
                        theta: *theta,
                        freqs: freqs.clone(),
                        inverse: true
                    },
                    g
                )
            )
        }
        Op::Sdpa { scale, causal } => sdpa_backward(b, x, g, *scale, *causal, wants, &mut out)?,
        // ∂logits = softmax(logits) − one_hot(target), each row times its g.
        Op::CrossEntropy => {
            put!(
                0,
                b.run(
                    &Prim::CrossEntropyBackward,
                    &[x[0].value()?, x[1].value()?, g]
                )
            );
        }
    }
    Ok(out)
}

/// `1 − v`, written as `−(v − 1)` so a half dtype stays itself.
/// `TOROBI_CONTIG_GRAD=0` makes a weight's gradient the transpose of
/// `xᵀ @ g` as the graph spells it, for holding a result against.
fn contiguous_weight_grad() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TOROBI_CONTIG_GRAD").ok().as_deref() != Some("0"))
}

fn one_minus<B: Backend>(b: &B, v: &B::Value) -> Result<B::Value> {
    b.unary(Prim::Neg, &b.unary(Prim::AddScalar(-1.0), v)?)
}

fn wide<B: Backend>(b: &B, v: &B::Value) -> Result<B::Value> {
    b.cast(v, Dtype::Float32)
}

/// The axes a reduction took, as non-negative indices; `None` is all.
fn reduced_axes(axes: Option<&[i32]>, ndim: usize) -> Vec<i32> {
    match axes {
        None => (0..ndim as i32).collect(),
        Some(axes) => {
            let mut axes: Vec<i32> = axes
                .iter()
                .map(|&a| if a < 0 { a + ndim as i32 } else { a })
                .collect();
            axes.sort_unstable();
            axes
        }
    }
}

/// A reduced value spread back over `like`'s shape: the reduced axes put
/// back as 1 where `keepdims` dropped them, then broadcast.
fn spread<B: Backend>(
    b: &B,
    g: &B::Value,
    like: &[i32],
    axes: Option<&[i32]>,
    keepdims: bool,
) -> Result<B::Value> {
    let kept = if keepdims {
        g.clone()
    } else {
        match axes {
            None => b.unary(Prim::Reshape(vec![1; like.len()]), g)?,
            Some(_) => b.unary(Prim::ExpandDims(reduced_axes(axes, like.len())), g)?,
        }
    };
    b.broadcast_to_shape(&kept, like)
}

/// Attention's backward pass by recomputation: the scores and their
/// softmax are made again from q and k (what flash attention does rather
/// than keep them), and the standard four products follow. Grouped
/// queries (more query heads than key heads) are handled by giving the
/// group its own axis, so k and v's gradients sum over it.
fn sdpa_backward<B: Backend>(
    b: &B,
    x: &[Seen<B::Value>],
    g: &B::Value,
    scale: Option<f32>,
    causal: bool,
    wants: &[bool],
    out: &mut [Option<B::Value>],
) -> Result<()> {
    if !wants[..3].iter().any(|&w| w) {
        return Ok(());
    }
    let width = *x[0].shape().last().context("a query has a last axis")?;
    let scale = scale.unwrap_or_else(|| 1.0 / (width as f32).sqrt());
    let flat = x[0].ndim() == 3;
    let lift = |v: &B::Value| -> Result<B::Value> {
        let wide = b.cast(v, Dtype::Float32)?;
        if flat {
            b.unary(Prim::ExpandDims(vec![1]), &wide)
        } else {
            Ok(wide)
        }
    };
    let (q, k, v, g) = (lift(x[0].value()?)?, lift(x[1].value()?)?, lift(x[2].value()?)?, lift(g)?);
    let (q_shape, k_shape) = (q.shape().to_vec(), k.shape().to_vec());
    let (heads, key_heads) = (q_shape[1], k_shape[1]);
    anyhow::ensure!(
        key_heads > 0 && heads % key_heads == 0,
        "sdpa: {heads} query heads over {key_heads} key heads do not group"
    );
    let group = heads / key_heads;
    let grouped = group > 1;
    // [batch, key_heads, group, positions, width] for q and g; k and v get
    // a group axis of 1 to broadcast against it.
    let by_group = |v: &B::Value, positions: i32| -> Result<B::Value> {
        b.unary(
            Prim::Reshape(vec![q_shape[0], key_heads, group, positions, width]),
            v,
        )
    };
    let (qg, gg, kg, vg) = if grouped {
        (
            by_group(&q, q_shape[2])?,
            by_group(&g, q_shape[2])?,
            b.unary(Prim::ExpandDims(vec![2]), &k)?,
            b.unary(Prim::ExpandDims(vec![2]), &v)?,
        )
    } else {
        (q.clone(), g.clone(), k.clone(), v.clone())
    };

    let mut scores = b.unary(
        Prim::MulScalar(scale),
        &b.run(
            &Prim::Matmul {
                ta: false,
                tb: true,
            },
            &[&qg, &kg],
        )?,
    )?;
    if causal {
        let (lq, lk) = (q_shape[2], k_shape[2]);
        // Zero where a position may look (bottom-right aligned, as MLX
        // aligns a causal mask), −∞ where it may not.
        let mut mask = Vec::with_capacity((lq * lk) as usize);
        for i in 0..lq {
            for j in 0..lk {
                mask.push(if j <= i + (lk - lq) {
                    0.0
                } else {
                    f32::NEG_INFINITY
                });
            }
        }
        let mask = b.upload(&Tensor {
            shape: vec![lq, lk],
            values: Values::F32(mask),
        })?;
        scores = b.add(&scores, &mask)?;
    } else if let Some(mask) = x.get(3) {
        let mut mask = b.cast(mask.value()?, Dtype::Float32)?;
        if flat && mask.ndim() == 3 {
            mask = b.unary(Prim::ExpandDims(vec![1]), &mask)?;
        }
        if grouped && mask.ndim() == 4 {
            // Per query head: regroup like q. Per key head or shared: a
            // group axis of 1.
            mask = if mask.shape()[1] == heads {
                let s = mask.shape().to_vec();
                b.unary(
                    Prim::Reshape(vec![s[0], key_heads, group, s[2], s[3]]),
                    &mask,
                )?
            } else {
                b.unary(Prim::ExpandDims(vec![2]), &mask)?
            };
        }
        scores = b.add(&scores, &mask)?;
    }
    let p = b.unary(Prim::Softmax { axis: -1 }, &scores)?;

    // Back to [batch, heads, positions, width] for q, and summed over the
    // group for k and v.
    let ungroup_q = |v: &B::Value| -> Result<B::Value> {
        if grouped {
            b.unary(Prim::Reshape(q_shape.clone()), v)
        } else {
            Ok(v.clone())
        }
    };
    let ungroup_kv = |v: &B::Value| -> Result<B::Value> {
        if grouped {
            b.run(
                &Prim::Sum {
                    axes: Some(vec![2]),
                    keepdims: false,
                },
                &[v],
            )
        } else {
            Ok(v.clone())
        }
    };
    let finish = |v: &B::Value, like: &Seen<B::Value>| -> Result<B::Value> {
        let narrowed = b.cast(v, like.dtype())?;
        if flat {
            b.unary(Prim::Squeeze(vec![1]), &narrowed)
        } else {
            Ok(narrowed)
        }
    };

    if wants[2] {
        let dv = b.run(
            &Prim::Matmul {
                ta: true,
                tb: false,
            },
            &[&p, &gg],
        )?;
        out[2] = Some(finish(&ungroup_kv(&dv)?, &x[2])?);
    }
    if wants[0] || wants[1] {
        let dp = b.run(
            &Prim::Matmul {
                ta: false,
                tb: true,
            },
            &[&gg, &vg],
        )?;
        let pulled = b.run(
            &Prim::Sum {
                axes: Some(vec![-1]),
                keepdims: true,
            },
            &[&b.mul(&dp, &p)?],
        )?;
        let ds = b.unary(Prim::MulScalar(scale), &b.mul(&p, &b.sub(&dp, &pulled)?)?)?;
        if wants[0] {
            let dq = b.run(
                &Prim::Matmul {
                    ta: false,
                    tb: false,
                },
                &[&ds, &kg],
            )?;
            out[0] = Some(finish(&ungroup_q(&dq)?, &x[0])?);
        }
        if wants[1] {
            let dk = b.run(
                &Prim::Matmul {
                    ta: true,
                    tb: false,
                },
                &[&ds, &qg],
            )?;
            out[1] = Some(finish(&ungroup_kv(&dk)?, &x[1])?);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::{json, Value as Json};

    use super::{reads, vjp, Seen};
    use crate::backend::testing::{backend, f32s, read, V};
    use crate::backend::{Backend, Dtype, Ops, Prim, Selected};
    use crate::executor::{self, differentiate, differentiate_fields, forward};
    use crate::fixtures;
    use crate::interp::{self, Tapped, Taps, Watch};
    use crate::plan::{Plan, Weights};
    use crate::state::Pass;
    use crate::tensor::{Tensor, Values};

    /// A batch of f32 fields, each from numbers and a shape.
    fn batch(fields: &[(&str, &[i32], &[f32])]) -> BTreeMap<String, Tensor> {
        fields
            .iter()
            .map(|(name, shape, data)| {
                (
                    name.to_string(),
                    Tensor {
                        shape: shape.to_vec(),
                        values: Values::F32(data.to_vec()),
                    },
                )
            })
            .collect()
    }

    /// A node with attributes (`fixtures::node` takes the parameter list
    /// where this takes attributes).
    fn op(id: usize, op: &str, inputs: Json, attributes: Json) -> Json {
        let mut node = fixtures::node(id, op, inputs, json!([]));
        node["attributes"] = attributes;
        node
    }

    fn i32s(name: &str, shape: &[i32], data: &[i32]) -> (String, Tensor) {
        (
            name.to_string(),
            Tensor {
                shape: shape.to_vec(),
                values: Values::I32(data.to_vec()),
            },
        )
    }

    /// Deterministic numbers that are not special anywhere: no zeros, no
    /// ties, both signs unless `positive`.
    fn numbers(n: usize, positive: bool) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = ((i as f32 * 0.7310).sin() * 1.3 + (i as f32 * 0.137).cos() * 0.7)
                    + 0.05 * i as f32;
                if positive {
                    v.abs() + 0.3
                } else {
                    v
                }
            })
            .collect()
    }

    fn close(what: &str, got: &[f32], want: &[f32], tolerance: f32) {
        assert_eq!(got.len(), want.len(), "{what}: lengths");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let scale = w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tolerance * scale,
                "{what}: element {i}: ours {g} vs the reference's {w} (all ours {got:?}, reference {want:?})"
            );
        }
    }

    /// The loss at `params` and `fields`, drawn from `rng`: what the
    /// reference gradients are differences of. The key is the one the
    /// differentiation used (so a dropout mask is the same on both sides),
    /// or none where it used none (`differentiate_fields`).
    fn loss_at(
        b: &Selected,
        plan: &Plan,
        params: &[V],
        fields: &BTreeMap<String, V>,
        rng: Option<&V>,
    ) -> f32 {
        let mut tapped = Tapped::new();
        let loss = forward(b, plan, params, fields, rng, &mut Watch::none(&mut tapped)).unwrap();
        read(&loss)[0]
    }

    /// How many elements of a tensor central differences probe: every one
    /// of a small tensor, and a spread of a larger one. Two forwards per
    /// probe is what the budget is about.
    const PROBES: usize = 12;

    /// d loss / d `value` by central differences in f32 at the probed
    /// elements (`None` elsewhere): `loss_with` evaluates the loss with
    /// `value` replaced. A step of 1e-3 (scaled by the element) puts the
    /// truncation error at 1e-7 and the rounding error of an f32 loss at
    /// 1e-4 of it, which is what the 1e-2 the comparisons allow is for.
    fn central_differences(
        b: &Selected,
        value: &V,
        mut loss_with: impl FnMut(&V) -> f32,
    ) -> Vec<Option<f32>> {
        assert_eq!(
            value.dtype(),
            Dtype::Float32,
            "central differences are taken in f32"
        );
        let x = read(value);
        let shape = value.shape().to_vec();
        let n = x.len();
        let probed = |i: usize| n <= PROBES || i == n - 1 || i.is_multiple_of(n.div_ceil(PROBES));
        (0..n)
            .map(|i| {
                if !probed(i) {
                    return None;
                }
                let h = 1e-3 * x[i].abs().max(1.0);
                let mut plus = x.clone();
                plus[i] += h;
                let mut minus = x.clone();
                minus[i] -= h;
                let at = |data: &[f32]| b.cast(&f32s(data, &shape), Dtype::Float32).unwrap();
                Some((loss_with(&at(&plus)) - loss_with(&at(&minus))) / (2.0 * h))
            })
            .collect()
    }

    /// `got` against the probed elements of `want`, to `tolerance` relative
    /// to max(|want|, 1).
    fn close_at_probes(what: &str, got: &[f32], want: &[Option<f32>], tolerance: f32) {
        assert_eq!(got.len(), want.len(), "{what}: lengths");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let Some(w) = w else { continue };
            let scale = w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tolerance * scale,
                "{what}: element {i}: ours {g} vs central differences' {w} (all ours {got:?}, reference {want:?})"
            );
        }
    }

    /// The engine's loss and its gradients by the fields `of`, read back.
    fn gradients(
        config: &str,
        weights: &str,
        batch: &BTreeMap<String, Tensor>,
        of: &[&str],
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let b = backend();
        let (plan, params) = Plan::open(&b, config, Weights::Inline(weights)).unwrap();
        let fields = plan.bind(&b, batch).unwrap();
        let of: Vec<String> = of.iter().map(|s| s.to_string()).collect();
        let (loss, grads) = differentiate_fields(&b, &plan, &params, &fields, &of).unwrap();
        (read(&loss), grads.iter().map(read).collect())
    }

    /// The engine's autodiff over `config`, held against central differences:
    /// the gradients by every trainable parameter and by the batch fields
    /// `of`. `tolerance` is relative to max(|reference|, 1).
    fn agree(
        what: &str,
        config: &str,
        weights: &str,
        batch: &BTreeMap<String, Tensor>,
        of: &[&str],
        tolerance: f32,
    ) {
        agree_but_stopped(what, config, weights, batch, of, &[], tolerance);
    }

    /// `agree`, with the parameters and fields named in `stopped` behind a
    /// `stop_gradient`: their gradient is zero by definition, where central
    /// differences, which see through the stop, would say otherwise.
    fn agree_but_stopped(
        what: &str,
        config: &str,
        weights: &str,
        batch: &BTreeMap<String, Tensor>,
        of: &[&str],
        stopped: &[&str],
        tolerance: f32,
    ) {
        let b = backend();
        let (plan, params) = Plan::open(&b, config, Weights::Inline(weights)).unwrap();
        let fields = plan.bind(&b, batch).unwrap();
        let rng = b.random_key(7).unwrap();
        let of: Vec<String> = of.iter().map(|s| s.to_string()).collect();

        let pass = Pass {
            params: &params,
            argnums: &plan.candidates,
            rng: &rng,
        };
        let (loss, grads, _) = differentiate(&b, &plan, pass, &fields, &Taps::new()).unwrap();
        let field_grads = if of.is_empty() {
            Vec::new()
        } else {
            differentiate_fields(&b, &plan, &params, &fields, &of)
                .unwrap()
                .1
        };

        close(
            &format!("{what}: loss"),
            &read(&loss),
            &[loss_at(&b, &plan, &params, &fields, Some(&rng))],
            tolerance,
        );
        for (i, (ours, &which)) in grads.iter().zip(&plan.candidates).enumerate() {
            let which = which as usize;
            let name = &plan.paths[which];
            let what = format!("{what}: parameter {i} ({name})");
            assert_eq!(ours.dtype(), params[which].dtype(), "{what}: dtype");
            assert_eq!(ours.shape(), params[which].shape(), "{what}: shape");
            if stopped.contains(&name.as_str()) {
                assert!(
                    read(ours).iter().all(|&g| g == 0.0),
                    "{what}: zeros behind stop_gradient"
                );
                continue;
            }
            let reference = central_differences(&b, &params[which], |perturbed| {
                let mut params = params.clone();
                params[which] = perturbed.clone();
                loss_at(&b, &plan, &params, &fields, Some(&rng))
            });
            close_at_probes(&what, &read(ours), &reference, tolerance);
        }
        for (name, ours) in of.iter().zip(&field_grads) {
            let what = format!("{what}: field {name}");
            assert_eq!(ours.shape(), fields[name].shape(), "{what}: shape");
            if stopped.contains(&name.as_str()) {
                assert!(
                    read(ours).iter().all(|&g| g == 0.0),
                    "{what}: zeros behind stop_gradient"
                );
                continue;
            }
            let reference = central_differences(&b, &fields[name], |perturbed| {
                let mut fields = fields.clone();
                fields.insert(name.clone(), perturbed.clone());
                loss_at(&b, &plan, &params, &fields, None)
            });
            close_at_probes(&what, &read(ours), &reference, tolerance);
        }
    }

    /// Every op the IR has, over `fixtures::one_op`, differentiated by its
    /// input (and its parameter). The table is the one in docs/wgpu.md 4.2,
    /// checked row by row against central differences.
    #[test]
    fn every_op_differentiates_as_central_differences_say() {
        struct Case {
            op: &'static str,
            shape: Vec<i32>,
            attributes: Json,
            extra: usize,
            positive: bool,
        }
        let case = |op, shape: &[i32], attributes, extra, positive| Case {
            op,
            shape: shape.to_vec(),
            attributes,
            extra,
            positive,
        };
        let cases = vec![
            case("add", &[2, 3], json!({}), 1, false),
            case("sub", &[2, 3], json!({}), 1, false),
            case("mul", &[2, 3], json!({}), 1, false),
            case("div", &[2, 3], json!({}), 1, true),
            case("add_scalar", &[2, 3], json!({"value": 1.5}), 0, false),
            case("sub_scalar", &[2, 3], json!({"value": 1.5}), 0, false),
            case("mul_scalar", &[2, 3], json!({"value": -2.5}), 0, false),
            case("div_scalar", &[2, 3], json!({"value": 4.0}), 0, false),
            case("rdiv_scalar", &[2, 3], json!({"value": 3.0}), 0, true),
            case("neg", &[2, 3], json!({}), 0, false),
            case("abs", &[2, 3], json!({}), 0, false),
            case("sqrt", &[2, 3], json!({}), 0, true),
            case("square", &[2, 3], json!({}), 0, false),
            case("exp", &[2, 3], json!({}), 0, false),
            case("log", &[2, 3], json!({}), 0, true),
            case("gelu", &[2, 3], json!({}), 0, false),
            case("gelu_tanh", &[2, 3], json!({}), 0, false),
            case("relu", &[2, 3], json!({}), 0, false),
            case("sigmoid", &[2, 3], json!({}), 0, false),
            case("tanh", &[2, 3], json!({}), 0, false),
            case("stop_gradient", &[2, 3], json!({}), 0, false),
            case("softmax", &[2, 3], json!({"axis": -1}), 0, false),
            case("softmax", &[2, 3], json!({"axis": 0}), 0, false),
            case("rope", &[2, 4, 6], json!({"theta": 10000.0}), 0, false),
            case(
                "rope",
                &[2, 4, 6],
                json!({"theta": 100.0, "freqs": [0.5, 0.25, 0.125]}),
                0,
                false,
            ),
            case(
                "transpose",
                &[2, 3, 4],
                json!({"axes": [2, 0, 1]}),
                0,
                false,
            ),
            case("reshape", &[2, 3, 4], json!({"shape": [0, 12]}), 0, false),
            case("reshape", &[2, 3, 4], json!({"shape": [-1, 2]}), 0, false),
            case(
                "slice",
                &[2, 5],
                json!({"axis": 1, "start": 1, "length": 3}),
                0,
                false,
            ),
            case(
                "slice",
                &[4, 3],
                json!({"axis": -2, "start": 0, "length": 2}),
                0,
                false,
            ),
            case("mean", &[2, 3, 4], json!({"axes": [1]}), 0, false),
            case(
                "mean",
                &[2, 3, 4],
                json!({"axes": [0, 2], "keepdims": true}),
                0,
                false,
            ),
            case("mean", &[2, 3], json!({}), 0, false),
            case("sum", &[2, 3, 4], json!({"axes": [-1]}), 0, false),
            case("sum", &[2, 3], json!({"keepdims": true}), 0, false),
            case("max", &[2, 3, 4], json!({"axes": [1]}), 0, false),
            case("max", &[2, 3], json!({}), 0, false),
            case("cast", &[2, 3], json!({"dtype": "bf16"}), 0, false),
            case("matmul", &[3, 3], json!({}), 1, false),
            case("layer_norm", &[2, 4], json!({"eps": 1e-5}), 1, false),
            case("layer_norm", &[2, 4], json!({"eps": 1e-5}), 2, false),
            case("rms_norm", &[2, 4], json!({"eps": 1e-5}), 1, false),
            case("sdpa", &[1, 2, 3, 4], json!({}), 2, false),
            case(
                "sdpa",
                &[1, 2, 3, 4],
                json!({"causal": true, "scale": 0.7}),
                2,
                false,
            ),
            case("sdpa", &[2, 3, 4], json!({}), 2, false),
        ];
        for c in &cases {
            let (config, weights) =
                fixtures::one_op(c.op, json!(c.shape), c.attributes.clone(), c.extra);
            let n: usize = c.shape.iter().product::<i32>() as usize;
            let mut fields: Vec<(String, Tensor)> = Vec::new();
            let mut of: Vec<&str> = vec!["x"];
            fields.push((
                "x".to_string(),
                Tensor {
                    shape: c.shape.clone(),
                    values: Values::F32(numbers(n, c.positive)),
                },
            ));
            for (i, name) in ["v0", "v1", "v2"].iter().enumerate().take(c.extra) {
                // A different sequence per input, positive where division
                // wants it.
                let data: Vec<f32> = numbers(n + 3 * (i + 1), c.positive)
                    .into_iter()
                    .skip(3 * (i + 1))
                    .collect();
                fields.push((
                    name.to_string(),
                    Tensor {
                        shape: c.shape.clone(),
                        values: Values::F32(data),
                    },
                ));
                of.push(name);
            }
            let batch: BTreeMap<String, Tensor> = fields.into_iter().collect();
            let what = format!("{} {}", c.op, c.attributes);
            if c.op == "cast" {
                // A step central differences can take is below bf16's grain,
                // so the cast to bf16 is held against the cast to f32 (the
                // identity), to bf16's grain.
                let (bf16, f32) = (
                    gradients(&config, &weights, &batch, &of),
                    gradients(&config.replace("bf16", "f32"), &weights, &batch, &of),
                );
                close(&format!("{what}: loss"), &bf16.0, &f32.0, 3e-2);
                close(&format!("{what}: field x"), &bf16.1[0], &f32.1[0], 3e-2);
                continue;
            }
            let stopped: &[&str] = if c.op == "stop_gradient" { &["x"] } else { &[] };
            agree_but_stopped(&what, &config, &weights, &batch, &of, stopped, 1e-2);
        }
    }

    /// `reads` says exactly what each rule reads: handed only the values it
    /// declares, every rule runs, and with any one declared value taken away
    /// it stops saying so. Too little declared would fail every
    /// differentiation; too much would keep values the forward pass could
    /// have released, which nothing else notices.
    #[test]
    fn reads_declares_exactly_what_each_rule_reads() {
        let cases: Vec<(&str, Vec<i32>, Json, usize, bool)> = vec![
            ("add", vec![2, 3], json!({}), 1, false),
            ("sub", vec![2, 3], json!({}), 1, false),
            ("mul", vec![2, 3], json!({}), 1, false),
            ("div", vec![2, 3], json!({}), 1, true),
            ("add_scalar", vec![2, 3], json!({"value": 1.5}), 0, false),
            ("sub_scalar", vec![2, 3], json!({"value": 1.5}), 0, false),
            ("mul_scalar", vec![2, 3], json!({"value": -2.5}), 0, false),
            ("div_scalar", vec![2, 3], json!({"value": 4.0}), 0, false),
            ("rdiv_scalar", vec![2, 3], json!({"value": 3.0}), 0, true),
            ("neg", vec![2, 3], json!({}), 0, false),
            ("abs", vec![2, 3], json!({}), 0, false),
            ("sqrt", vec![2, 3], json!({}), 0, true),
            ("square", vec![2, 3], json!({}), 0, false),
            ("exp", vec![2, 3], json!({}), 0, false),
            ("log", vec![2, 3], json!({}), 0, true),
            ("gelu", vec![2, 3], json!({}), 0, false),
            ("gelu_tanh", vec![2, 3], json!({}), 0, false),
            ("relu", vec![2, 3], json!({}), 0, false),
            ("sigmoid", vec![2, 3], json!({}), 0, false),
            ("tanh", vec![2, 3], json!({}), 0, false),
            ("stop_gradient", vec![2, 3], json!({}), 0, false),
            ("softmax", vec![2, 3], json!({"axis": -1}), 0, false),
            ("rope", vec![2, 4, 6], json!({"theta": 10000.0}), 0, false),
            ("transpose", vec![2, 3, 4], json!({"axes": [2, 0, 1]}), 0, false),
            ("reshape", vec![2, 3, 4], json!({"shape": [0, 12]}), 0, false),
            ("slice", vec![2, 5], json!({"axis": 1, "start": 1, "length": 3}), 0, false),
            ("mean", vec![2, 3, 4], json!({"axes": [1]}), 0, false),
            ("sum", vec![2, 3, 4], json!({"axes": [-1]}), 0, false),
            ("max", vec![2, 3, 4], json!({"axes": [1]}), 0, false),
            ("cast", vec![2, 3], json!({"dtype": "bf16"}), 0, false),
            ("matmul", vec![3, 3], json!({}), 1, false),
            ("layer_norm", vec![2, 4], json!({"eps": 1e-5}), 2, false),
            ("rms_norm", vec![2, 4], json!({"eps": 1e-5}), 1, false),
            ("sdpa", vec![1, 2, 3, 4], json!({"causal": true}), 2, false),
        ];
        let b = backend();
        for (op, shape, attributes, extra, positive) in cases {
            let what = format!("{op} {attributes}");
            let (config, weights) = fixtures::one_op(op, json!(shape), attributes, extra);
            let n: usize = shape.iter().product::<i32>() as usize;
            let mut batch: BTreeMap<String, Tensor> = BTreeMap::new();
            for (i, name) in ["x", "v0", "v1"].iter().enumerate().take(extra + 1) {
                let data: Vec<f32> = numbers(n + 3 * i, positive).into_iter().skip(3 * i).collect();
                batch.insert(
                    name.to_string(),
                    Tensor {
                        shape: shape.clone(),
                        values: Values::F32(data),
                    },
                );
            }
            let (plan, params) = Plan::open(&b, &config, Weights::Inline(&weights)).unwrap();
            let fields = plan.bind(&b, &batch).unwrap();
            let model = &plan.models[0];
            let inputs =
                executor::resolve(&model.program, &fields, &BTreeMap::new(), &model.name).unwrap();
            let keep = vec![true; model.program.nodes.len()];
            let mut tapped = Tapped::new();
            let traced = interp::trace(
                &b,
                &model.program,
                &params[model.slice.clone()],
                &inputs,
                None,
                &model.name,
                &mut Watch::none(&mut tapped),
                &keep,
            )
            .unwrap();
            // Node 1 is the op under test (`fixtures::one_op`).
            let node = &model.program.nodes[1];
            let (reads_x, reads_y) = reads(&node.op, node.inputs.len());
            let x: Vec<V> = node
                .inputs
                .iter()
                .map(|r| interp::read(r, &model.program, &inputs, &traced.values).unwrap())
                .collect();
            let y = traced.values[1].clone().unwrap();
            let g = b
                .run(
                    &Prim::Ones {
                        shape: y.shape().to_vec(),
                        dtype: y.dtype(),
                    },
                    &[],
                )
                .unwrap();
            let wants = vec![true; x.len()];
            // The inputs as the rule sees them, less the one `without` names
            // (`x.len()` for y).
            let seen = |without: Option<usize>| -> (Vec<Seen<V>>, Seen<V>) {
                let xs = x
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let mut seen = Seen::of(v.clone());
                        if !reads_x[i] || without == Some(i) {
                            seen.value = None;
                        }
                        seen
                    })
                    .collect();
                let mut y_seen = Seen::of(y.clone());
                if !reads_y || without == Some(x.len()) {
                    y_seen.value = None;
                }
                (xs, y_seen)
            };
            let (xs, ys) = seen(None);
            vjp(&b, node, &xs, &ys, &g, None, &wants)
                .unwrap_or_else(|e| panic!("{what}: with what `reads` declares: {e:#}"));
            let declared: Vec<usize> = (0..x.len())
                .filter(|&i| reads_x[i])
                .chain(reads_y.then_some(x.len()))
                .collect();
            for i in declared {
                let (xs, ys) = seen(Some(i));
                let which = if i == x.len() { "its output".to_string() } else { format!("input {i}") };
                match vjp(&b, node, &xs, &ys, &g, None, &wants) {
                    Ok(_) => panic!("{what}: `reads` says the rule reads {which}, but it ran without it"),
                    Err(e) => assert!(
                        format!("{e:#}").contains("released"),
                        "{what}: without {which} the rule failed for another reason: {e:#}"
                    ),
                }
            }
        }
    }

    /// Broadcasting's inverse: the operand with the smaller shape gets the
    /// sum over the axes it was spread along.
    #[test]
    fn a_broadcast_operand_gets_the_sum_over_the_axes_it_was_spread_along() {
        for (op, small) in [
            ("add", vec![3]),
            ("mul", vec![2, 1]),
            ("sub", vec![1, 3]),
            ("div", vec![3]),
        ] {
            let graph = json!({
                "inputs": [fixtures::input(0, "x", json!([2, 3]), "f32"), fixtures::input(1, "v", json!(small), "f32")],
                "parameters": [fixtures::parameter(0, "w", json!([1]), true)],
                "nodes": [
                    fixtures::node(0, "parameter", json!([]), json!([0])),
                    fixtures::node(1, op, json!(["input:0", "input:1"]), json!([])),
                    fixtures::node(2, "mul", json!(["node:1", "node:0"]), json!([])),
                    fixtures::node(3, "sum", json!(["node:2"]), json!([])),
                ],
                "outputs": {"loss": "node:3"},
            });
            let config = fixtures::config(json!({"m": graph}), Json::Null, json!(["m"]));
            let weights = json!({"params": {"m.w": {"shape": [1], "data": [1.5]}}}).to_string();
            let n: usize = small.iter().product::<i32>() as usize;
            let batch = batch(&[
                ("x", &[2, 3], &numbers(6, true)),
                ("v", &small, &numbers(n, true)),
            ]);
            agree(
                &format!("{op} with {small:?}"),
                &config,
                &weights,
                &batch,
                &["x", "v"],
                1e-2,
            );
        }
    }

    /// Ops whose second input is integer: an embedding's ids and a cross
    /// entropy's targets get no gradient, and the table and the logits
    /// get theirs.
    #[test]
    fn take_and_cross_entropy_differentiate_as_central_differences_say() {
        // ids [3] read rows of a [4, 2] table, twice the same row; the
        // logits are [3, 5] over targets [3].
        let graph = json!({
            "inputs": [
                fixtures::input(0, "ids", json!([null]), "i32"),
                fixtures::input(1, "logits", json!([null, 5]), "f32"),
                fixtures::input(2, "targets", json!([null]), "i32"),
            ],
            "parameters": [fixtures::parameter(0, "table", json!([4, 2]), true)],
            "nodes": [
                fixtures::node(0, "parameter", json!([]), json!([0])),
                fixtures::node(1, "take", json!(["node:0", "input:0"]), json!([])),
                op(2, "sum", json!(["node:1"]), json!({"axes": [1]})),
                fixtures::node(3, "cross_entropy", json!(["input:1", "input:2"]), json!([])),
                fixtures::node(4, "mul", json!(["node:2", "node:3"]), json!([])),
                fixtures::node(5, "mean", json!(["node:4"]), json!([])),
            ],
            "outputs": {"loss": "node:5"},
        });
        let config = fixtures::config(json!({"m": graph}), Json::Null, json!(["m"]));
        let weights = json!({"params": {"m.table": {"shape": [4, 2], "data": numbers(8, false)}}})
            .to_string();
        let mut batch = batch(&[("logits", &[3, 5], &numbers(15, false))]);
        batch.extend([
            i32s("ids", &[3], &[2, 0, 2]),
            i32s("targets", &[3], &[4, 0, 1]),
        ]);
        agree(
            "take and cross_entropy",
            &config,
            &weights,
            &batch,
            &["logits"],
            1e-2,
        );
    }

    /// Grouped-query attention: four query heads over two key heads, with
    /// and without a causal mask. k and v's gradients sum over the group,
    /// which is what MLX's fused kernel does.
    #[test]
    fn grouped_attention_sums_the_group_into_k_and_v() {
        // Unmasked, causal, and with an additive mask of each shape a
        // graph writes: shared by every head, or one per key head.
        for (causal, mask_shape) in [
            (false, None),
            (true, None),
            (false, Some(vec![3, 3])),
            (false, Some(vec![1, 1, 3, 3])),
        ] {
            let mut inputs = vec![
                fixtures::input(0, "q", json!([1, 4, 3, 2]), "f32"),
                fixtures::input(1, "k", json!([1, 2, 3, 2]), "f32"),
                fixtures::input(2, "v", json!([1, 2, 3, 2]), "f32"),
            ];
            let mut reads = vec!["input:0", "input:1", "input:2"];
            if let Some(shape) = &mask_shape {
                inputs.push(fixtures::input(3, "mask", json!(shape), "f32"));
                reads.push("input:3");
            }
            let graph = json!({
                "inputs": inputs,
                "parameters": [fixtures::parameter(0, "w", json!([1]), true)],
                "nodes": [
                    fixtures::node(0, "parameter", json!([]), json!([0])),
                    op(1, "sdpa", json!(reads), json!({"causal": causal})),
                    fixtures::node(2, "mul", json!(["node:1", "node:0"]), json!([])),
                    fixtures::node(3, "sum", json!(["node:2"]), json!([])),
                ],
                "outputs": {"loss": "node:3"},
            });
            let config = fixtures::config(json!({"m": graph}), Json::Null, json!(["m"]));
            let weights = json!({"params": {"m.w": {"shape": [1], "data": [1.0]}}}).to_string();
            let mut batch = batch(&[
                ("q", &[1, 4, 3, 2], &numbers(24, false)),
                ("k", &[1, 2, 3, 2], &numbers(12, true)),
                ("v", &[1, 2, 3, 2], &numbers(12, false)),
            ]);
            if let Some(shape) = &mask_shape {
                let small: Vec<f32> = numbers(9, false).iter().map(|v| v * 0.3).collect();
                batch.insert(
                    "mask".to_string(),
                    Tensor {
                        shape: shape.clone(),
                        values: Values::F32(small),
                    },
                );
            }
            agree(
                &format!("grouped sdpa causal={causal} mask={mask_shape:?}"),
                &config,
                &weights,
                &batch,
                &["q", "k", "v"],
                1e-2,
            );
        }
    }

    /// The fixtures a trainer is made of: a dropout drawing from the same
    /// key, a frozen teacher behind `stop_gradient`, a LoRA adapter around
    /// a frozen weight, and a quantized linear whose packed weight has no
    /// gradient while what reads it does.
    #[test]
    fn the_training_fixtures_differentiate_as_central_differences_say() {
        let x = fixtures::batch_x(&[1.0, 2.0, -3.0, 4.0]);
        let (config, weights) = fixtures::with_dropout(0.5);
        agree("dropout", &config, &weights, &x, &["x"], 1e-2);
        let (config, weights) = fixtures::teacher_and_student();
        agree("teacher and student", &config, &weights, &x, &["x"], 1e-2);
        let (config, weights) = fixtures::adapted();
        agree("LoRA", &config, &weights, &x, &["x"], 1e-2);
        let (config, weights) = fixtures::scaled_mean();
        agree("scaled mean", &config, &weights, &x, &["x"], 1e-2);

        let dir = tempfile::tempdir().unwrap();
        let b = backend();
        let files = BTreeMap::from([(
            "m".to_string(),
            fixtures::quantized::file(dir.path(), false),
        )]);
        let (plan, params) = Plan::open(
            &b,
            &fixtures::quantized::config(),
            Weights::Pretrained {
                files: &files,
                fresh: &[],
            },
        )
        .unwrap();
        let xs = numbers(2 * fixtures::quantized::D_IN, false);
        let batch = batch(&[("x", &[2, fixtures::quantized::D_IN as i32], &xs)]);
        let fields = plan.bind(&b, &batch).unwrap();
        let of = ["x".to_string()];
        let rng = b.random_key(1).unwrap();
        let pass = Pass {
            params: &params,
            argnums: &plan.candidates,
            rng: &rng,
        };
        let (_, grads, _) = differentiate(&b, &plan, pass, &fields, &Taps::new()).unwrap();
        let (_, by_x) = differentiate_fields(&b, &plan, &params, &fields, &of).unwrap();
        let head = plan.candidates[0] as usize;
        let head_reference = central_differences(&b, &params[head], |perturbed| {
            let mut params = params.clone();
            params[head] = perturbed.clone();
            loss_at(&b, &plan, &params, &fields, Some(&rng))
        });
        close_at_probes(
            "quantized: head.weight",
            &read(&grads[0]),
            &head_reference,
            1e-2,
        );
        let x_reference = central_differences(&b, &fields["x"], |perturbed| {
            let mut fields = fields.clone();
            fields.insert("x".to_string(), perturbed.clone());
            loss_at(&b, &plan, &params, &fields, None)
        });
        close_at_probes("quantized: x", &read(&by_x[0]), &x_reference, 1e-2);
    }

    /// A parameter read twice gets the sum of both readings' gradients: a
    /// tied embedding, where the table is both the lookup and the head.
    #[test]
    fn a_parameter_read_twice_gets_the_sum_of_both_gradients() {
        let graph = json!({
            "inputs": [fixtures::input(0, "ids", json!([null]), "i32"), fixtures::input(1, "targets", json!([null]), "i32")],
            "parameters": [fixtures::parameter(0, "embed", json!([4, 3]), true)],
            "nodes": [
                fixtures::node(0, "parameter", json!([]), json!([0])),
                fixtures::node(1, "take", json!(["node:0", "input:0"]), json!([])),
                op(2, "transpose", json!(["node:0"]), json!({"axes": [1, 0]})),
                fixtures::node(3, "matmul", json!(["node:1", "node:2"]), json!([])),
                fixtures::node(4, "cross_entropy", json!(["node:3", "input:1"]), json!([])),
                fixtures::node(5, "mean", json!(["node:4"]), json!([])),
            ],
            "outputs": {"loss": "node:5"},
        });
        let config = fixtures::config(json!({"m": graph}), Json::Null, json!(["m"]));
        let weights = json!({"params": {"m.embed": {"shape": [4, 3], "data": numbers(12, false)}}})
            .to_string();
        let batch: BTreeMap<String, Tensor> =
            [i32s("ids", &[2], &[1, 3]), i32s("targets", &[2], &[0, 2])]
                .into_iter()
                .collect();
        agree("tied embedding", &config, &weights, &batch, &[], 1e-2);

        // And it is not zero, nor one reading alone: the table's gradient
        // has every row touched (the head reads all of them).
        let b = backend();
        let (plan, params) = Plan::open(&b, &config, Weights::Inline(&weights)).unwrap();
        let fields = plan.bind(&b, &batch).unwrap();
        let rng = b.random_key(1).unwrap();
        let pass = Pass {
            params: &params,
            argnums: &plan.candidates,
            rng: &rng,
        };
        let (_, grads, _) = differentiate(&b, &plan, pass, &fields, &Taps::new()).unwrap();
        let table = read(&grads[0]);
        for row in 0..4 {
            assert!(
                table[row * 3..row * 3 + 3].iter().any(|v| v.abs() > 1e-6),
                "row {row} of {table:?}"
            );
        }
    }

    /// Nothing flows past `stop_gradient`, and a parameter the loss does
    /// not reach gets zeros of its own shape and dtype.
    #[test]
    fn an_unreached_parameter_gets_zeros_and_a_stopped_edge_carries_nothing() {
        let graph = json!({
            "inputs": [fixtures::input(0, "x", json!([null, 2]), "f32")],
            "parameters": [fixtures::parameter(0, "used", json!([2]), true), fixtures::parameter(1, "behind", json!([2]), true)],
            "nodes": [
                fixtures::node(0, "parameter", json!([]), json!([0])),
                fixtures::node(1, "parameter", json!([]), json!([1])),
                fixtures::node(2, "mul", json!(["input:0", "node:0"]), json!([])),
                fixtures::node(3, "stop_gradient", json!(["node:1"]), json!([])),
                fixtures::node(4, "add", json!(["node:2", "node:3"]), json!([])),
                fixtures::node(5, "mean", json!(["node:4"]), json!([])),
            ],
            "outputs": {"loss": "node:5"},
        });
        let config = fixtures::config(json!({"m": graph}), Json::Null, json!(["m"]));
        let weights = json!({"params": {
            "m.used": {"shape": [2], "data": [1.0, 2.0]},
            "m.behind": {"shape": [2], "data": [3.0, 4.0]},
        }})
        .to_string();
        let x = fixtures::batch_x(&[1.0, 2.0, 3.0, 4.0]);
        agree_but_stopped(
            "stopped",
            &config,
            &weights,
            &x,
            &["x"],
            &["m.behind"],
            1e-2,
        );

        let b = backend();
        let (plan, params) = Plan::open(&b, &config, Weights::Inline(&weights)).unwrap();
        let fields = plan.bind(&b, &x).unwrap();
        let rng = b.random_key(1).unwrap();
        let pass = Pass {
            params: &params,
            argnums: &plan.candidates,
            rng: &rng,
        };
        let (_, grads, _) = differentiate(&b, &plan, pass, &fields, &Taps::new()).unwrap();
        assert_eq!(read(&grads[1]), vec![0.0, 0.0], "behind stop_gradient");
        assert_eq!(grads[1].dtype(), Dtype::Float32);
        // x = [[1,2],[3,4]], loss = mean(x·used + behind): ∂used = mean of x's columns.
        close("used", &read(&grads[0]), &[1.0, 1.5], 1e-6);
    }

    /// A bf16 model: gradients come back in bf16, within bf16's grain of
    /// the same block's in f32, through the ops a transformer block is made
    /// of. (Central differences cannot be taken in bf16, whose grain is the
    /// step they would need; the f32 twin is the reference, as in the
    /// Phase 2 record of docs/wgpu.md.)
    #[test]
    fn a_bf16_block_differentiates_within_bf16s_grain() {
        let d = 4;
        let typed = |id: usize, path: &str, shape: Json| {
            let mut spec = fixtures::parameter(id, path, shape, true);
            spec["dtype"] = json!("bf16");
            spec
        };
        let graph = json!({
            "inputs": [fixtures::input(0, "x", json!([null, d]), "f32")],
            "parameters": [typed(0, "norm", json!([d])), typed(1, "w", json!([d, d]))],
            "nodes": [
                fixtures::node(0, "parameter", json!([]), json!([0])),
                fixtures::node(1, "parameter", json!([]), json!([1])),
                op(2, "cast", json!(["input:0"]), json!({"dtype": "bf16"})),
                op(3, "rms_norm", json!(["node:2", "node:0"]), json!({"eps": 1e-5})),
                fixtures::node(4, "matmul", json!(["node:3", "node:1"]), json!([])),
                fixtures::node(5, "gelu", json!(["node:4"]), json!([])),
                op(6, "softmax", json!(["node:5"]), json!({"axis": -1})),
                op(7, "cast", json!(["node:6"]), json!({"dtype": "f32"})),
                fixtures::node(8, "mean", json!(["node:7"]), json!([])),
            ],
            "outputs": {"loss": "node:8"},
        });
        let config = fixtures::config(json!({"m": graph}), Json::Null, json!(["m"]));
        let weights = json!({"params": {
            "m.norm": {"shape": [d], "data": [1.0, 0.9, 1.1, 1.0]},
            "m.w": {"shape": [d, d], "data": numbers(16, false)},
        }})
        .to_string();
        let batch = batch(&[("x", &[3, d], &numbers(12, false))]);

        /// The loss, the parameter gradients, the gradient by x, and the
        /// gradients' dtypes, read back.
        type Taken = (Vec<f32>, Vec<Vec<f32>>, Vec<f32>, Vec<Dtype>);
        let b = backend();
        let both: Vec<Taken> = [config.clone(), config.replace("bf16", "f32")]
            .iter()
            .map(|config| {
                let (plan, params) = Plan::open(&b, config, Weights::Inline(&weights)).unwrap();
                let fields = plan.bind(&b, &batch).unwrap();
                let rng = b.random_key(1).unwrap();
                let pass = Pass {
                    params: &params,
                    argnums: &plan.candidates,
                    rng: &rng,
                };
                let (loss, grads, _) =
                    differentiate(&b, &plan, pass, &fields, &Taps::new()).unwrap();
                let (_, by_x) =
                    differentiate_fields(&b, &plan, &params, &fields, &["x".to_string()]).unwrap();
                (
                    read(&loss),
                    grads.iter().map(read).collect(),
                    read(&by_x[0]),
                    grads.iter().map(|g| g.dtype()).collect(),
                )
            })
            .collect();
        let (bf16, f32) = (&both[0], &both[1]);
        assert!(
            bf16.3.iter().all(|&d| d == Dtype::Bfloat16),
            "a bf16 parameter's gradient is bf16"
        );
        close("bf16 block: loss", &bf16.0, &f32.0, 2e-2);
        for (i, (ours, reference)) in bf16.1.iter().zip(&f32.1).enumerate() {
            close(&format!("bf16 block: parameter {i}"), ours, reference, 2e-2);
        }
        close("bf16 block: x", &bf16.2, &f32.2, 2e-2);
    }

    /// `sum_to` itself, the inverse of a broadcast: leading axes and axes
    /// of one both go.
    #[test]
    fn sum_to_undoes_a_broadcast() {
        let b = backend();
        let g = f32s(&numbers(12, false), &[2, 2, 3]);
        let to_row = b.sum_to(&g, &f32s(&[0.0; 3], &[3])).unwrap();
        let to_col = b.sum_to(&g, &f32s(&[0.0; 2], &[2, 1])).unwrap();
        let to_batch = b.sum_to(&g, &f32s(&[0.0; 6], &[2, 1, 3])).unwrap();
        let v = read(&g);
        assert_eq!(to_row.shape(), &[3]);
        close(
            "row",
            &read(&to_row),
            &[
                v[0] + v[3] + v[6] + v[9],
                v[1] + v[4] + v[7] + v[10],
                v[2] + v[5] + v[8] + v[11],
            ],
            1e-6,
        );
        assert_eq!(to_col.shape(), &[2, 1]);
        close(
            "col",
            &read(&to_col),
            &[
                v[0..3].iter().sum::<f32>() + v[6..9].iter().sum::<f32>(),
                v[3..6].iter().sum::<f32>() + v[9..12].iter().sum::<f32>(),
            ],
            1e-6,
        );
        assert_eq!(to_batch.shape(), &[2, 1, 3]);
        let same: V = b.sum_to(&g, &g).unwrap();
        assert_eq!(read(&same), v);
    }
}
