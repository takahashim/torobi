//! The interpreter: one pass over a resolved program's nodes, lowering
//! each `Op` to the prims that mean it and running them on the backend.
//!
//! Everything that could be decided without data was decided when the plan
//! opened (`crate::op`): the op is a variant, its attributes are fields,
//! and its inputs are indices that are known to be in range. What is left
//! here is arithmetic, and what the arithmetic is written in is
//! `crate::backend::Prim`; how each prim is computed is the backend's.

use std::collections::BTreeMap;

use anyhow::Result;

use crate::backend::{Backend, Dtype, Ops, Prim, Value};
use crate::graph::Ref;
use crate::op::{qualified, Node, Op, Program};

/// What a tap asked for, by node name.
pub type Taps = BTreeMap<String, Stat>;

/// What the taps saw, by node name.
pub type Tapped<V> = BTreeMap<String, V>;

/// What is being watched, and where what it saw goes.
///
/// The two always travelled together and as two parameters: one to say
/// which nodes are wanted, one to put them in. Two chances to pass a
/// mismatched pair, and the deciding (is anything watching? is this node
/// one of them? reduce it how?) sat inline in the interpreter's innermost
/// loop, which is not what that loop is about.
pub struct Watch<'a, V> {
    taps: &'a Taps,
    collected: &'a mut Tapped<V>,
}

impl<'a, V> Watch<'a, V> {
    pub fn new(taps: &'a Taps, collected: &'a mut Tapped<V>) -> Self {
        Self { taps, collected }
    }

    /// Nothing is watched, whatever is passed in to collect into.
    ///
    /// What a traced pass wants: the values a `value_and_grad` produces
    /// belong to the trace, and reading them out is not what a tap means
    /// (`crate::executor::differentiate`).
    pub fn none(collected: &'a mut Tapped<V>) -> Self {
        static NOTHING: std::sync::OnceLock<Taps> = std::sync::OnceLock::new();
        Self {
            taps: NOTHING.get_or_init(Taps::new),
            collected,
        }
    }

    /// Keeps what a node produced, if that node is one of the watched.
    ///
    /// Nothing is watched most of the time, and this is called once per
    /// node per pass, so the usual answer is the first line.
    fn saw<B: Backend<Value = V>>(
        &mut self,
        b: &B,
        qualifier: &str,
        name: &str,
        value: &V,
    ) -> Result<()> {
        if self.taps.is_empty() {
            return Ok(());
        }
        let watched = qualified(qualifier, name);
        let Some(stat) = self.taps.get(&watched) else {
            return Ok(());
        };
        self.collected.insert(watched, stat.apply(b, value)?);
        Ok(())
    }
}

/// What a tap asks for: a node's name, and how much of it to bring back.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stat {
    /// The whole tensor. Honest and expensive; for debugging.
    Full,
    Mean,
    /// The L2 norm, which is what a gradient or an activation is usually
    /// watched by.
    Norm,
    /// Smallest and largest, as a two-element tensor.
    Extent,
}

impl Stat {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "full" => Some(Stat::Full),
            "mean" => Some(Stat::Mean),
            "norm" => Some(Stat::Norm),
            "extent" => Some(Stat::Extent),
            _ => None,
        }
    }

    /// Reduces on the device, so a tap that is left on costs a scalar per
    /// step rather than a tensor (docs/plan.md section 8.3).
    fn apply<B: Backend>(self, b: &B, value: &B::Value) -> Result<B::Value> {
        let all =
            |b_: &B, prim: fn(Option<Vec<i32>>, bool) -> Prim| b_.unary(prim(None, false), value);
        match self {
            Stat::Full => Ok(value.clone()),
            Stat::Mean => all(b, |axes, keepdims| Prim::Mean { axes, keepdims }),
            Stat::Norm => b.sqrt(&b.sum_all(&b.square(value)?)?),
            Stat::Extent => {
                let min = all(b, |axes, keepdims| Prim::Min { axes, keepdims })?;
                let max = all(b, |axes, keepdims| Prim::Max { axes, keepdims })?;
                b.run(&Prim::Stack { axis: 0 }, &[&min, &max])
            }
        }
    }
}

/// Evaluates one program and returns its outputs by name.
///
/// `rng` is both the randomness and the mode. A key means this is a
/// training pass and the random ops draw; no key means it is not, and they
/// stand aside (dropout becomes the identity). Inference has no other
/// meaning here, and a flag beside the key could disagree with it.
///
/// Collects the values `taps` asks for as it goes. A tap is read-only: it
/// adds an output, it does not change one. What it costs is that the value
/// must be kept rather than fused away, which is why a standing tap should
/// reduce (docs/plan.md section 8.3).
///
/// `qualifier` is which graph this is (a model's name, or "objective"),
/// and a tap names a node through it: "student.hidden" rather than
/// "hidden". Two models of the same architecture have the same node names,
/// which is the ordinary shape of a distillation, so an unqualified tap
/// would report one of them and drop the other without saying so.
pub fn evaluate_tapped<B: Backend>(
    b: &B,
    program: &Program,
    params: &[B::Value],
    inputs: &BTreeMap<String, B::Value>,
    rng: Option<&B::Value>,
    qualifier: &str,
    watch: &mut Watch<'_, B::Value>,
) -> Result<BTreeMap<String, B::Value>> {
    let keep = vec![false; program.nodes.len()];
    let traced = trace(b, program, params, inputs, rng, qualifier, watch, &keep)?;
    traced.outputs(program, inputs)
}

/// What one program's forward pass leaves behind: the value of every node
/// that was asked for (`None` where it was released at its last forward
/// use), each node's shape and dtype whether or not its value stayed, and
/// beside each node what its backward pass needs that is not a value of
/// the graph (a dropout's mask). The engine's autodiff reads these
/// (`crate::autodiff`); an evaluation reads only the outputs.
pub struct Traced<V> {
    pub values: Vec<Option<V>>,
    pub meta: Vec<(Vec<i32>, Dtype)>,
    pub masks: Vec<Option<V>>,
}

impl<V: Clone> Traced<V> {
    /// The program's outputs by name, as declared.
    pub fn outputs(
        &self,
        program: &Program,
        inputs: &BTreeMap<String, V>,
    ) -> Result<BTreeMap<String, V>> {
        program
            .outputs
            .iter()
            .map(|(name, r)| Ok((name.clone(), read(r, program, inputs, &self.values)?)))
            .collect()
    }
}

/// Runs every node of one program, in order, and keeps what it computed.
/// `evaluate_tapped` is this plus reading the outputs; see it for what
/// `rng`, `qualifier` and `watch` mean.
///
/// `keep` says, per node, whether its value is wanted after the forward
/// pass has read it for the last time (a backward rule reads it). A value
/// nobody asked to keep is released at that last read, so a forward pass
/// holds what is still to be read and not everything it has made: a 0.5B
/// LoRA pass over 512 tokens held 3.4 GiB of values, most of them
/// consumed and done with (docs/wgpu.md Phase 5). Outputs are kept.
#[allow(clippy::too_many_arguments)]
pub fn trace<B: Backend>(
    b: &B,
    program: &Program,
    params: &[B::Value],
    inputs: &BTreeMap<String, B::Value>,
    rng: Option<&B::Value>,
    qualifier: &str,
    watch: &mut Watch<'_, B::Value>,
    keep: &[bool],
) -> Result<Traced<B::Value>> {
    debug_assert_eq!(keep.len(), program.nodes.len());
    // Where each node is read for the last time, by the node that reads it.
    let mut last_read: Vec<Option<usize>> = vec![None; program.nodes.len()];
    for (k, node) in program.nodes.iter().enumerate() {
        for r in &node.inputs {
            if let Ref::Node(j) = r {
                last_read[*j] = Some(k);
            }
        }
    }
    for (_, r) in &program.outputs {
        if let Ref::Node(j) = r {
            last_read[*j] = None;
        }
    }

    // One key per random op, split from the graph's, so two dropouts in one
    // step draw different masks and the same step always draws the same
    // ones.
    let mut key = rng.cloned();
    let mut values: Vec<Option<B::Value>> = Vec::with_capacity(program.nodes.len());
    let mut meta: Vec<(Vec<i32>, Dtype)> = Vec::with_capacity(program.nodes.len());
    let mut masks: Vec<Option<B::Value>> = Vec::with_capacity(program.nodes.len());

    for (k, node) in program.nodes.iter().enumerate() {
        let ins: Vec<B::Value> = node
            .inputs
            .iter()
            .map(|r| read(r, program, inputs, &values))
            .collect::<Result<_>>()?;
        for r in &node.inputs {
            if let Ref::Node(j) = r {
                if last_read[*j] == Some(k) && !keep[*j] {
                    values[*j] = None;
                }
            }
        }
        let (out, mask) = apply(b, node, &ins, params, &mut key)?;
        // What was computed has the dtype the graph says, or the graph and
        // the engine are describing two different runs. MLX promotes a
        // bf16 array combined with an f32 one to f32 without a word, and
        // that is how a bf16 model came to compute in f32 from its first
        // norm on, while the graph went on saying bf16 (2026-11-09).
        if let Some(declared) = node.dtype {
            anyhow::ensure!(
                out.dtype() == declared,
                "{qualifier}: node {} ({:?}) computed {:?} where the graph declares {:?}. \
                 This is the engine's mistake, not the graph's: an op mixed a dtype into its \
                 arithmetic that the graph did not ask for.",
                values.len(),
                node.op,
                out.dtype(),
                declared
            );
        }
        if let Some(name) = &node.name {
            watch.saw(b, qualifier, name, &out)?;
        }
        meta.push((out.shape().to_vec(), out.dtype()));
        values.push(Some(out));
        masks.push(mask);
    }

    Ok(Traced { values, meta, masks })
}

/// One resolved reference. Both arms were bounds-checked when the program
/// was resolved, so this cannot be out of range.
pub fn read<V: Clone>(
    reference: &Ref,
    program: &Program,
    inputs: &BTreeMap<String, V>,
    values: &[Option<V>],
) -> Result<V> {
    match *reference {
        Ref::Input(id) => {
            let name = &program.inputs[id].name;
            inputs
                .get(name)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("no binding for input {name:?}"))
        }
        Ref::Node(id) => values[id].clone().ok_or_else(|| {
            anyhow::anyhow!(
                "node {id} was released at its last forward read and is read again. \
                 This is the engine's mistake: `trace` was told nothing would read it"
            )
        }),
    }
}

/// One node's arithmetic: the op lowered to its prims, each run as it is
/// named. `key` is the graph's remaining randomness, split by each op that
/// draws.
///
/// Most ops are one prim of the same name; the lowering is a table, and
/// the table is the point (docs/wgpu.md 3.1): a backend implements prims,
/// and never sees an `Op`.
///
/// Beside the value comes what the backward pass will need of this node
/// that is not a value of the graph: a dropout's mask (in x's dtype, as
/// it was multiplied in), and nothing for any other op.
fn apply<B: Backend>(
    b: &B,
    node: &Node,
    ins: &[B::Value],
    params: &[B::Value],
    key: &mut Option<B::Value>,
) -> Result<(B::Value, Option<B::Value>)> {
    let refs: Vec<&B::Value> = ins.iter().collect();
    let all = |prim: Prim| b.run(&prim, &refs);
    let mut aside = None;
    let value = match &node.op {
        Op::Parameter(index) => params[*index].clone(),

        Op::Add => all(Prim::Add)?,
        Op::Sub => all(Prim::Sub)?,
        Op::Mul => all(Prim::Mul)?,
        Op::Div => all(Prim::Div)?,
        Op::AddScalar(v) => all(Prim::AddScalar(*v))?,
        Op::SubScalar(v) => all(Prim::SubScalar(*v))?,
        Op::MulScalar(v) => all(Prim::MulScalar(*v))?,
        Op::DivScalar(v) => all(Prim::DivScalar(*v))?,
        Op::RdivScalar(v) => all(Prim::RdivScalar(*v))?,

        Op::Neg => all(Prim::Neg)?,
        Op::Abs => all(Prim::Abs)?,
        Op::Sqrt => all(Prim::Sqrt)?,
        Op::Square => all(Prim::Square)?,
        Op::Exp => all(Prim::Exp)?,
        Op::Log => all(Prim::Log)?,
        Op::Relu => all(Prim::Relu)?,
        Op::Sigmoid => all(Prim::Sigmoid)?,
        Op::SiluMul => all(Prim::SiluMul)?,
        Op::GeluMul => all(Prim::GeluMul)?,
        Op::Tanh => all(Prim::Tanh)?,
        Op::Gelu => all(Prim::Gelu)?,
        Op::GeluTanh => all(Prim::GeluTanh)?,

        Op::Dropout(p) => {
            // No key means this is not a training pass. Inverted dropout
            // already scales what survives, so standing aside is the whole
            // of what inference has to do.
            match key.as_ref() {
                None => ins[0].clone(),
                Some(current) => {
                    let next = b.run(&Prim::SplitKey(0), &[current])?;
                    let draw = b.run(&Prim::SplitKey(1), &[current])?;
                    *key = Some(next);
                    let mask = b.run(&Prim::Bernoulli { p: 1.0 - p }, &[&draw, &ins[0]])?;
                    let mask = b.cast(&mask, ins[0].dtype())?;
                    let kept = b.mul(&ins[0], &mask)?;
                    aside = Some(mask);
                    b.unary(Prim::DivScalar(1.0 - p), &kept)?
                }
            }
        }
        Op::StopGradient => all(Prim::StopGradient)?,

        Op::Softmax { axis } => all(Prim::Softmax { axis: *axis })?,
        Op::Rope { theta, freqs } => all(Prim::Rope {
            theta: *theta,
            freqs: freqs.clone(),
            inverse: false,
        })?,

        Op::Transpose(axes) => all(Prim::Transpose(axes.clone()))?,
        Op::Reshape(shape) => all(Prim::Reshape(shape.clone()))?,
        Op::Slice {
            axis,
            start,
            length,
        } => all(Prim::Slice {
            axis: *axis,
            start: *start,
            length: *length,
        })?,
        Op::Mean { axes, keepdims } => all(Prim::Mean {
            axes: axes.clone(),
            keepdims: *keepdims,
        })?,
        Op::Sum { axes, keepdims } => all(Prim::Sum {
            axes: axes.clone(),
            keepdims: *keepdims,
        })?,
        Op::Max { axes, keepdims } => all(Prim::Max {
            axes: axes.clone(),
            keepdims: *keepdims,
        })?,

        Op::Cast(to) => all(Prim::Cast(*to))?,
        Op::Matmul => all(Prim::Matmul {
            ta: false,
            tb: false,
        })?,
        // The weight is a linear's [d_out, d_in], so it is always read
        // transposed; the IR has no attribute for it (config/ops.yml).
        Op::QuantizedMatmul(quantization) => all(Prim::QuantizedMatmul {
            quantization: *quantization,
            transpose: true,
        })?,
        // An embedding: rows of the table, selected by i32 ids.
        Op::Take => all(Prim::Take { axis: 0 })?,

        Op::LayerNorm { eps } => all(Prim::LayerNorm { eps: *eps })?,
        Op::RmsNorm { eps } => all(Prim::RmsNorm { eps: *eps })?,
        Op::Sdpa { scale, causal } => all(Prim::Sdpa {
            scale: *scale,
            causal: *causal,
        })?,
        Op::CrossEntropy => all(Prim::CrossEntropy)?,
    };
    Ok((value, aside))
}

#[cfg(test)]
mod tests {
    use crate::fixtures;
    use crate::plan::Weights;
    use crate::tensor::{Batch, Values};
    use crate::Session;

    /// Runs `op` over one batch and returns what its tap saw. The tap is
    /// how a value inside the graph is read without a second graph to read
    /// it with.
    fn output(op: &str, shape: &[i32], attributes: serde_json::Value, inputs: &[&[f32]]) -> Vec<f32> {
        let extra = inputs.len() - 1;
        let (config, weights) = fixtures::one_op(op, serde_json::json!(shape), attributes, extra);
        let mut session = Session::open(&config, Weights::Inline(&weights)).unwrap();
        session.tap("m.seen", "full").unwrap();

        let batch: Batch = inputs
            .iter()
            .enumerate()
            .map(|(i, data)| {
                let name = if i == 0 { "x".to_string() } else { format!("v{}", i - 1) };
                fixtures::field(&name, shape, data)
            })
            .collect();
        session.evaluate(&batch).unwrap();

        let seen = session.tapped().unwrap();
        match &seen[0].1.values {
            Values::F32(v) => v.clone(),
            _ => panic!("a tapped value is f32"),
        }
    }

    fn close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{got:?} against {want:?}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-5, "{got:?} against {want:?}");
        }
    }

    /// A value is released at its last forward read unless `keep` says
    /// otherwise; the outputs stay whatever `keep` says, and the shape and
    /// dtype of every node stay for the backward rules that ask only those.
    #[test]
    fn a_trace_releases_what_nothing_will_read_again() {
        use crate::backend::testing::{backend, f32s};
        use serde_json::json;
        let b = backend();
        // x → neg → neg → neg(output); node 1 is also read by the output.
        let nodes = vec![
            fixtures::node(0, "neg", json!(["input:0"]), json!([])),
            fixtures::node(1, "neg", json!(["node:0"]), json!([])),
            fixtures::node(2, "neg", json!(["node:1"]), json!([])),
        ];
        let graph: crate::graph::Graph = serde_json::from_value(json!({
            "inputs": [fixtures::input(0, "x", json!([3]), "f32")],
            "parameters": [], "nodes": nodes,
            "outputs": {"y": "node:2", "mid": "node:1"},
        }))
        .unwrap();
        let program = crate::op::Program::resolve(graph, 0, "m").unwrap();
        let fed = std::collections::BTreeMap::from([("x".to_string(), f32s(&[1.0, 2.0, 3.0], &[3]))]);
        let traced = |keep: &[bool]| {
            let mut collected = super::Tapped::new();
            let mut watch = super::Watch::none(&mut collected);
            super::trace(&b, &program, &[], &fed, None, "m", &mut watch, keep).unwrap()
        };

        let released = traced(&[false, false, false]);
        assert!(released.values[0].is_none(), "node 0 was read for the last time by node 1");
        assert!(released.values[1].is_some(), "node 1 is an output");
        assert!(released.values[2].is_some(), "node 2 is an output");
        assert_eq!(released.meta[0], (vec![3], crate::backend::Dtype::Float32));
        let outputs = released.outputs(&program, &fed).unwrap();
        assert_eq!(outputs.len(), 2);
        assert!(super::read(&crate::graph::Ref::Node(0), &program, &fed, &released.values)
            .unwrap_err()
            .to_string()
            .contains("released"));

        let kept = traced(&[true, false, false]);
        assert!(kept.values[0].is_some(), "asked to keep");
    }

    /// A graph built knowing neither its batch nor its sequence still
    /// splits the last axis: the 0s take whatever the array turns out to
    /// have (docs/plan.md 15.63).
    #[test]
    fn a_reshape_keeps_the_dimensions_the_graph_never_knew() {
        let (config, weights) = fixtures::one_op(
            "reshape",
            serde_json::json!([null, null, 4]),
            serde_json::json!({"shape": [0, 0, 2, 2]}),
            0,
        );
        let mut session = Session::open(&config, Weights::Inline(&weights)).unwrap();
        session.tap("m.seen", "full").unwrap();

        for rows in [3, 7] {
            let batch: Batch = [fixtures::field("x", &[rows, 5, 4], &vec![1.0f32; (rows * 20) as usize])]
                .into_iter()
                .collect();
            session.evaluate(&batch).unwrap();
            let seen = session.tapped().unwrap();
            assert_eq!(seen[0].1.shape, vec![rows, 5, 2, 2]);
        }
    }

    /// `value / x`, and at an infinite x that is 0, not NaN: the reason
    /// it is an op rather than a number spread to x's shape by x * 0.
    #[test]
    fn a_number_divided_by_the_value_is_zero_where_the_value_is_infinite() {
        let got = output(
            "rdiv_scalar",
            &[3],
            serde_json::json!({"value": 2.0}),
            &[&[4.0, -0.5, f32::INFINITY]],
        );
        close(&got, &[0.5, -4.0, 0.0]);
    }

    #[test]
    fn the_elementwise_ops_are_what_they_say() {
        let x = [-1.0f32, 0.0, 0.5, 2.0];
        let shape = [4];
        close(&output("neg", &shape, serde_json::json!({}), &[&x]), &[1.0, 0.0, -0.5, -2.0]);
        close(&output("abs", &shape, serde_json::json!({}), &[&x]), &[1.0, 0.0, 0.5, 2.0]);
        close(
            &output("relu", &shape, serde_json::json!({}), &[&x]),
            &[0.0, 0.0, 0.5, 2.0],
        );
        close(
            &output("exp", &shape, serde_json::json!({}), &[&x]),
            &[(-1.0f32).exp(), 1.0, 0.5f32.exp(), 2.0f32.exp()],
        );
        close(
            &output("tanh", &shape, serde_json::json!({}), &[&x]),
            &x.map(f32::tanh),
        );
        close(
            &output("sigmoid", &shape, serde_json::json!({}), &[&x]),
            &x.map(|v| 1.0 / (1.0 + (-v).exp())),
        );
        close(
            &output("sqrt", &[3], serde_json::json!({}), &[&[1.0, 4.0, 9.0]]),
            &[1.0, 2.0, 3.0],
        );
        close(
            &output("log", &[3], serde_json::json!({}), &[&[1.0, std::f32::consts::E, 10.0]]),
            &[0.0, 1.0, 10.0f32.ln()],
        );
    }

    #[test]
    fn gelu_is_the_exact_form_rather_than_the_tanh_approximation() {
        // 0.5 x (1 + erf(x / sqrt 2)). The reference implementations of
        // the models this has to match use erf, and a parity check is the
        // point (docs/plan.md 9.2).
        let x = [-2.0f32, -0.5, 0.0, 1.0];
        let want: Vec<f32> = x
            .iter()
            .map(|v| {
                // erf through the relation to the normal CDF, computed here
                // by a series good enough for a tolerance of 1e-5.
                let t = v / std::f32::consts::SQRT_2;
                0.5 * v * (1.0 + erf(t))
            })
            .collect();
        close(&output("gelu", &[4], serde_json::json!({}), &[&x]), &want);
    }

    /// Abramowitz and Stegun 7.1.26, accurate to about 1.5e-7.
    fn erf(x: f32) -> f32 {
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let x = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * x);
        let y = 1.0
            - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
                + 0.254829592)
                * t
                * (-x * x).exp();
        sign * y
    }

    #[test]
    fn softmax_sums_to_one_along_its_axis() {
        let got = output("softmax", &[2, 3], serde_json::json!({"axis": -1}),
                         &[&[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]]);
        let want = {
            let e: Vec<f32> = [1.0f32, 2.0, 3.0].iter().map(|v| v.exp()).collect();
            let total: f32 = e.iter().sum();
            let mut v: Vec<f32> = e.iter().map(|x| x / total).collect();
            v.extend([1.0 / 3.0; 3]);
            v
        };
        close(&got, &want);
    }

    #[test]
    fn reshape_rearranges_without_moving_anything() {
        // What multi-head attention needs: [seq, heads * head] becomes
        // [seq, heads, head], reading in order.
        let got = output(
            "reshape",
            &[2, 4],
            serde_json::json!({"shape": [2, 2, 2]}),
            &[&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]],
        );
        close(&got, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    }

    #[test]
    fn slice_takes_a_run_of_one_axis() {
        let got = output(
            "slice",
            &[2, 4],
            serde_json::json!({"axis": 1, "start": 1, "length": 2}),
            &[&[0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0]],
        );
        close(&got, &[1.0, 2.0, 11.0, 12.0]);
    }

    #[test]
    fn sum_reduces_the_axes_it_is_given() {
        let data = [1.0f32, 2.0, 3.0, 4.0];
        close(
            &output("sum", &[2, 2], serde_json::json!({"axes": [1], "keepdims": false}), &[&data]),
            &[3.0, 7.0],
        );
        close(
            &output("sum", &[2, 2], serde_json::json!({"axes": null, "keepdims": false}), &[&data]),
            &[10.0],
        );
    }

    #[test]
    fn layer_norm_centres_and_scales_the_last_axis() {
        // Two rows, gain 1: each row becomes mean 0 and variance 1.
        let got = output(
            "layer_norm",
            &[2, 3],
            serde_json::json!({"eps": 0.0}),
            &[&[1.0, 2.0, 3.0, 10.0, 20.0, 30.0], &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
        );
        // (x - mean) / sqrt(variance). Both rows come out the same,
        // because normalizing is scale-free and the second row is the
        // first times ten.
        let s = (2.0f32 / 3.0).sqrt();
        let row = [-1.0 / s, 0.0, 1.0 / s];
        close(&got, &[row[0], row[1], row[2], row[0], row[1], row[2]]);
    }

    #[test]
    fn rms_norm_scales_without_centring() {
        // rms of [3, 4] is sqrt((9 + 16) / 2) = 3.5355, and no mean is
        // subtracted: that is what makes it not layer_norm.
        let got = output(
            "rms_norm",
            &[1, 2],
            serde_json::json!({"eps": 0.0}),
            &[&[3.0, 4.0], &[1.0, 1.0]],
        );
        let rms = ((9.0f32 + 16.0) / 2.0).sqrt();
        close(&got, &[3.0 / rms, 4.0 / rms]);
    }

    #[test]
    fn sdpa_with_one_key_returns_the_value_it_attends_to() {
        // One query, one key: softmax over a single score is 1, so the
        // answer is v exactly, whatever q and k are. Rank 4, which is
        // what attention is: [batch, heads, positions, head_dim].
        let got = output(
            "sdpa",
            &[1, 1, 1, 2],
            serde_json::json!({"scale": null, "causal": false}),
            &[&[0.3, -0.7], &[1.1, 2.2], &[5.0, 6.0]],
        );
        close(&got, &[5.0, 6.0]);
    }

    #[test]
    fn rope_leaves_the_first_position_alone_and_rotates_the_next() {
        // At position 0 every angle is 0, so the identity. At position 1
        // the first pair rotates by 1 radian (theta^0 = 1).
        let got = output(
            "rope",
            &[2, 2],
            serde_json::json!({"theta": 10000.0}),
            &[&[1.0, 0.0, 1.0, 0.0]],
        );
        close(&got, &[1.0, 0.0, 1.0f32.cos(), 1.0f32.sin()]);
    }

    /// A scaled rope turns by the frequencies it was handed.
    ///
    /// The base is still there and is still ignored: what a model scaled
    /// its frequencies to is the model's arithmetic, and the engine is
    /// told the answer rather than the formula (`Op::Rope`).
    #[test]
    fn rope_turns_by_the_frequencies_it_is_given_rather_than_the_base() {
        let got = output(
            "rope",
            &[2, 2],
            serde_json::json!({"theta": 10000.0, "freqs": [0.25]}),
            &[&[1.0, 0.0, 1.0, 0.0]],
        );
        // Position 0 is still the identity; position 1 turns by 0.25
        // rather than by the 1 radian the base alone would have given.
        close(&got, &[1.0, 0.0, 0.25f32.cos(), 0.25f32.sin()]);
    }

    #[test]
    fn a_rope_given_the_wrong_number_of_frequencies_says_so() {
        // Four dimensions want two frequencies. A description handing
        // over another count has miscounted its head, and the difference
        // between being told and not being told is a wrong model that
        // trains.
        let (config, weights) = fixtures::one_op(
            "rope",
            serde_json::json!([2, 4]),
            serde_json::json!({"theta": 10000.0, "freqs": [0.25, 0.5, 0.75]}),
            0,
        );
        let mut session = Session::open(&config, Weights::Inline(&weights)).unwrap();
        let batch: Batch = [fixtures::field("x", &[2, 4], &[1.0f32; 8])].into_iter().collect();

        let said = session
            .evaluate(&batch)
            .expect_err("three frequencies for four dimensions")
            .to_string();

        assert!(said.contains("frequencies"), "{said}");
    }

    /// One node over bf16 inputs, by the interpreter alone, with the dtype
    /// the graph declares for it. `params` are the model's parameters, read
    /// by `parameter` nodes ahead of the op.
    fn through(
        op: &str,
        attributes: serde_json::Value,
        inputs: &[(&str, Vec<i32>)],
        params: Vec<crate::backend::testing::V>,
        declared: &str,
    ) -> Result<crate::backend::testing::V, String> {
        use crate::backend::testing::{backend, f32s};
        use crate::backend::{Dtype, Ops};
        use serde_json::json;
        let b = backend();
        crate::runtime::runtime()
            .execute(|| {
                let specs: Vec<_> = inputs
                    .iter()
                    .enumerate()
                    .map(|(i, (name, shape))| fixtures::input(i, name, json!(shape), "bf16"))
                    .collect();
                let parameters: Vec<_> = params
                    .iter()
                    .enumerate()
                    .map(|(i, a)| {
                        let mut spec = fixtures::parameter(i, &format!("p{i}"), json!(a.shape()), false);
                        spec["dtype"] = json!("bf16");
                        spec
                    })
                    .collect();
                let mut nodes: Vec<_> = (0..params.len())
                    .map(|i| fixtures::node(i, "parameter", json!([]), json!([i])))
                    .collect();
                let reads: Vec<String> = (0..inputs.len())
                    .map(|i| format!("input:{i}"))
                    .chain((0..params.len()).map(|i| format!("node:{i}")))
                    .collect();
                let mut under_test = fixtures::node(nodes.len(), op, json!(reads), json!([]));
                under_test["attributes"] = attributes.clone();
                under_test["dtype"] = json!(declared);
                nodes.push(under_test);
                let graph: crate::graph::Graph = serde_json::from_value(json!({
                    "inputs": specs, "parameters": parameters, "nodes": nodes,
                    "outputs": {"y": format!("node:{}", nodes.len() - 1)},
                }))
                .unwrap();
                let program = crate::op::Program::resolve(graph, params.len(), "m").unwrap();
                let fed: std::collections::BTreeMap<String, crate::backend::testing::V> = inputs
                    .iter()
                    .map(|(name, shape)| {
                        let count: i32 = shape.iter().product();
                        let values: Vec<f32> =
                            (0..count).map(|i| (i as f32 * 0.37).sin()).collect();
                        let array = b.cast(&f32s(&values, shape), Dtype::Bfloat16)?;
                        Ok((name.to_string(), array))
                    })
                    .collect::<anyhow::Result<_>>()?;
                let mut collected = super::Tapped::new();
                let mut watch = super::Watch::none(&mut collected);
                Ok(
                    super::evaluate_tapped(&b, &program, &params, &fed, None, "m", &mut watch)
                        .map(|mut out| out.remove("y").unwrap())
                        .map_err(|e| format!("{e:#}")),
                )
            })
            .expect("the runtime should let this through")
    }

    fn bf16(shape: &[i32]) -> crate::backend::testing::V {
        use crate::backend::testing::{backend, f32s};
        use crate::backend::Ops;
        let count: usize = shape.iter().map(|&d| d as usize).product();
        backend()
            .cast(
                &f32s(&vec![1.0; count], shape),
                crate::backend::Dtype::Bfloat16,
            )
            .unwrap()
    }

    /// A bf16 value through any op stays bf16. Every one of these used to
    /// come back f32, because the number it was combined with was made
    /// as an f32 array, and MLX promotes rather than narrows: the graph
    /// said bf16, and the engine computed the rest of the model in f32
    /// (2026-11-09).
    #[test]
    #[allow(clippy::type_complexity)]
    fn a_bf16_value_stays_bf16_through_every_op_that_adds_a_number_of_its_own() {
        use crate::backend::Dtype;
        use serde_json::json;
        let row = |name: &'static str| (name, vec![2, 4]);
        let cases: Vec<(
            &str,
            serde_json::Value,
            Vec<(&str, Vec<i32>)>,
            Vec<crate::backend::testing::V>,
        )> = vec![
            ("add_scalar", json!({"value": 1.0}), vec![row("x")], vec![]),
            ("sub_scalar", json!({"value": 1.0}), vec![row("x")], vec![]),
            ("mul_scalar", json!({"value": 2.0}), vec![row("x")], vec![]),
            ("div_scalar", json!({"value": 2.0}), vec![row("x")], vec![]),
            ("rdiv_scalar", json!({"value": 2.0}), vec![row("x")], vec![]),
            ("relu", json!({}), vec![row("x")], vec![]),
            ("gelu", json!({}), vec![row("x")], vec![]),
            ("gelu_tanh", json!({}), vec![row("x")], vec![]),
            ("rms_norm", json!({"eps": 1e-6}), vec![row("x")], vec![bf16(&[4])]),
            ("layer_norm", json!({"eps": 1e-5}), vec![row("x")], vec![bf16(&[4]), bf16(&[4])]),
            ("rope", json!({"theta": 10000.0}), vec![row("x")], vec![]),
            (
                "sdpa",
                json!({"scale": null, "causal": false}),
                vec![("q", vec![1, 2, 4]), ("k", vec![1, 2, 4]), ("v", vec![1, 2, 4]), ("mask", vec![1, 2, 2])],
                vec![],
            ),
        ];
        for (op, attributes, inputs, params) in cases {
            let out = through(op, attributes, &inputs, params, "bf16").unwrap_or_else(|e| panic!("{op}: {e}"));
            assert_eq!(out.dtype(), Dtype::Bfloat16, "{op}");
        }
    }

    /// The norms take their statistics in f32 and hand back bf16: over a
    /// row of 4096, the result is the f32 answer to bf16's own precision,
    /// which a mean of squares summed in bf16 would not be.
    #[test]
    fn a_norm_of_a_bf16_row_is_computed_wide_and_returned_narrow() {
        use crate::backend::Dtype;
        let out = through(
            "rms_norm",
            serde_json::json!({"eps": 0.0}),
            &[("x", vec![1, 4096])],
            vec![bf16(&[4096])],
            "bf16",
        )
        .unwrap();
        assert_eq!(out.dtype(), Dtype::Bfloat16);
        let values = crate::runtime::runtime()
            .execute(|| Ok(crate::backend::testing::read(&out)))
            .unwrap();
        // The input is sin(0.37 i) held in bf16; the answer is computed
        // here in f32 from the same bf16 values.
        let rms = ((0..4096).map(|i| (i as f32 * 0.37).sin()).map(|v| {
            let b = half_round(v);
            b * b
        }).sum::<f32>() / 4096.0).sqrt();
        for (i, got) in values.iter().enumerate() {
            let want = half_round((i as f32 * 0.37).sin()) / rms;
            assert!((got - want).abs() <= 1e-2 * (1.0 + want.abs()), "{i}: {got} for {want}");
        }
    }

    /// bf16 by truncating an f32 to its top sixteen bits, rounded to nearest.
    fn half_round(v: f32) -> f32 {
        let bits = v.to_bits();
        let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
        f32::from_bits(rounded)
    }

    /// A node that computes another dtype than the graph declares is
    /// refused where it happens, naming the node and both dtypes, rather
    /// than carrying on as a different run from the one described.
    #[test]
    fn a_node_that_computes_another_dtype_than_declared_is_refused() {
        let said = through("mul_scalar", serde_json::json!({"value": 2.0}), &[("x", vec![2, 4])], vec![], "f32")
            .expect_err("a bf16 product declared f32");
        assert!(said.contains("computed Bfloat16 where the graph declares Float32"), "{said}");
        assert!(said.contains("node 0"), "{said}");
    }
}

