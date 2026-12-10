//! The boundary between the engine and whatever computes for it
//! (docs/wgpu.md section 3.3).
//!
//! The engine decides *what* is computed: a plan, its forward program, the
//! gradients and the optimizer's arithmetic. A [`Backend`] decides *how*,
//! one [`Prim`] at a time, on values it alone can see. Nothing above this
//! module names a device library: `plan`, `state`, `optimizer`,
//! `checkpoint`, `export` and `session` are generic over `B: Backend`, and
//! what they hold is `B::Value`. There is a test below that holds the line.
//!
//! Two vocabularies meet here. The IR's `Op` (`crate::op`) is Ruby's and
//! stays what it is; [`Prim`] is the engine's own, smaller in meaning and
//! larger in count, and is what a backend has to implement. Most prims are
//! one op; the rest exist for the backward pass, the optimizer and the
//! backends' convenience.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};

use crate::tensor::Tensor;

#[cfg(feature = "mlx")]
pub mod mlx;
#[cfg(feature = "wgpu")]
pub mod wgpu;

/// The backend this build computes with. One per binary for now; the
/// public `Session` is `session::Session<Selected>`. MLX when it is built
/// in, wgpu otherwise.
#[cfg(feature = "mlx")]
pub type Selected = mlx::Mlx;
#[cfg(all(feature = "wgpu", not(feature = "mlx")))]
pub type Selected = wgpu::Wgpu;

#[cfg(not(any(feature = "mlx", feature = "wgpu")))]
compile_error!("torobi-engine needs a backend: build it with the `mlx` or the `wgpu` feature");

/// The dtypes, under the names mlx-rs gave them, since those names reach
/// messages and checkpoints' error text through `{:?}`. The IR speaks five
/// of them (`crate::tensor::VOCABULARY`); the rest are what a backend may
/// hand back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    Bool,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
    Int8,
    Int16,
    Int32,
    Int64,
    Float16,
    Float32,
    Float64,
    Bfloat16,
    Complex64,
}

impl Dtype {
    /// Whether a number of this dtype is held in fewer bits than f32: the
    /// dtypes a constant is made in rather than promoted out of.
    pub fn is_half(self) -> bool {
        matches!(self, Dtype::Bfloat16 | Dtype::Float16)
    }
}

/// A handle to an array a backend holds. Its dtype and shape are known
/// without touching the device; its numbers are reached only through
/// [`Backend::download`].
pub trait Value: Clone + std::fmt::Debug + Send + 'static {
    fn dtype(&self) -> Dtype;
    fn shape(&self) -> &[i32];
    fn ndim(&self) -> usize {
        self.shape().len()
    }
    fn size(&self) -> usize {
        self.shape().iter().map(|&d| d as usize).product()
    }
    /// The bytes the elements take.
    fn nbytes(&self) -> usize;
}

/// How the values in a group of a quantized matrix are mapped to the
/// integers that stand for them. Only `affine` (`q = round((w - bias) /
/// scale)`), which is what every published `*-4bit` checkpoint uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Affine,
}

impl Mode {
    /// The mode by the name a checkpoint's `config.json` gives it.
    pub fn parse(name: &str) -> Result<Mode> {
        match name {
            "affine" => Ok(Mode::Affine),
            other => {
                anyhow::bail!("quantization mode {other:?} is not one this engine reads; affine is")
            }
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Affine => "affine",
        }
    }
}

/// What a quantized matrix was made with, which every prim that reads it
/// has to be told again: nothing in the three arrays says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quantization {
    /// How many consecutive values along the last axis share one scale
    /// and one bias: 32, 64 or 128.
    pub group_size: i32,
    /// Bits per value: 2, 3, 4, 5, 6 or 8.
    pub bits: i32,
    pub mode: Mode,
}

impl Quantization {
    /// How many values one `u32` of the packed weight holds, which is what
    /// turns the packed shape `[d_out, d_in × bits / 32]` back into
    /// `[d_out, d_in]`.
    pub fn values_per_word(self) -> i32 {
        32 / self.bits
    }
}

/// A matrix as [`Backend::quantize`] leaves it: packed `u32` values of
/// shape `[d_out, d_in × bits / 32]`, and a scale and bias per group of
/// shape `[d_out, d_in / group_size]` in the matrix's own dtype.
pub struct Quantized<V> {
    pub weight: V,
    pub scales: V,
    pub biases: Option<V>,
}

/// One primitive a backend computes. The inputs each takes are listed
/// beside it; broadcasting is numpy's, axes count from the end when
/// negative, and a `0` in a reshape keeps the dimension the input has.
///
/// The scalar forms (`AddScalar` and its four siblings) take their number
/// in the input's dtype when that is half precision and in f32 otherwise,
/// so a bf16 model stays bf16 past an `x * 0.5` and an f32 one is not
/// rounded. `Scalar` is the explicit form, for arithmetic that means to
/// promote (the optimizer's, docs/plan.md 15.77).
#[derive(Clone, Debug, PartialEq)]
pub enum Prim {
    // --- constants: no inputs, or one read for its shape ---
    Scalar {
        value: f32,
        dtype: Dtype,
    },
    Zeros {
        shape: Vec<i32>,
        dtype: Dtype,
    },
    Ones {
        shape: Vec<i32>,
        dtype: Dtype,
    },
    /// `[x]`: zeros of x's shape and dtype.
    ZerosLike,

    // --- elementwise, two inputs, broadcasting ---
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Maximum,

    // --- elementwise with a number from the graph, one input ---
    AddScalar(f32),
    SubScalar(f32),
    MulScalar(f32),
    DivScalar(f32),
    /// `c / x`.
    RdivScalar(f32),

    // --- elementwise, one input ---
    Neg,
    Abs,
    Sqrt,
    Rsqrt,
    Square,
    Exp,
    Log,
    Cos,
    Sin,
    Erf,
    Tanh,
    Sigmoid,
    Relu,
    /// The exact form, `x · Φ(x)` through erf.
    Gelu,
    /// The tanh approximation, a different function.
    GeluTanh,
    /// The identity, past which no gradient flows.
    StopGradient,
    /// `−1`, `0` or `1`, in x's dtype.
    Sign,

    // --- comparison and selection (the backward pass's) ---
    /// `[a, b]`, `a > b`, bool.
    Gt,
    /// `[a, b]`, `a == b`, bool.
    Eq,
    /// `[cond, a, b]`: `a` where `cond`, `b` elsewhere.
    Where,
    /// `[moment, grad]`: `beta · moment + (1 − beta) · grad` (or `grad²`
    /// when `squared`), in f32: one of AdamW's running averages, as one
    /// kernel rather than four (docs/wgpu.md Phase 5).
    AdamMoment {
        beta: f32,
        squared: bool,
    },
    /// `[param, m, v]`: AdamW's update
    /// `param − lr · (m / bias1) / (√(v / bias2) + eps) − lr · weight_decay · param`,
    /// held as `param` is. The constants travel beside the kernel, not in
    /// it, so a schedule's changing rate compiles nothing.
    AdamUpdate {
        lr: f32,
        eps: f32,
        weight_decay: f32,
        bias1: f32,
        bias2: f32,
    },

    // --- along axes, one input ---
    Softmax {
        axis: i32,
    },
    Logsumexp {
        axes: Vec<i32>,
        keepdims: bool,
    },
    /// `None` reduces every axis.
    Sum {
        axes: Option<Vec<i32>>,
        keepdims: bool,
    },
    Mean {
        axes: Option<Vec<i32>>,
        keepdims: bool,
    },
    Max {
        axes: Option<Vec<i32>>,
        keepdims: bool,
    },
    Min {
        axes: Option<Vec<i32>>,
        keepdims: bool,
    },

    // --- shape, one input (concat and stack: any number) ---
    Transpose(Vec<i32>),
    Reshape(Vec<i32>),
    ExpandDims(Vec<i32>),
    Squeeze(Vec<i32>),
    Slice {
        axis: i32,
        start: i32,
        length: i32,
    },
    /// `before` and `after` zeros added along `axis`: a slice's inverse.
    Pad {
        axis: i32,
        before: i32,
        after: i32,
    },
    Concat {
        axis: i32,
    },
    Stack {
        axis: i32,
    },
    Cast(Dtype),
    /// `g` summed down to the shape, the inverse of the broadcast that
    /// made `g`'s shape from it (docs/wgpu.md 3.2). The shape travels in
    /// the prim so the backward pass need not keep a value of it.
    SumTo(Vec<i32>),
    /// `x` broadcast up to the shape.
    BroadcastTo(Vec<i32>),

    // --- linear algebra ---
    /// `[a, b]`, with either operand read transposed in its last two axes.
    Matmul {
        ta: bool,
        tb: bool,
    },
    /// `[x, weight, scales, (biases)]`: `x @ dequantize(weight)ᵀ` when
    /// `transpose`, which is how a linear's `[d_out, d_in]` is read.
    QuantizedMatmul {
        quantization: Quantization,
        transpose: bool,
    },
    /// `[weight, scales, (biases)]`: the numbers a packed weight stands
    /// for, in `dtype` or in the scales' dtype.
    Dequantize {
        quantization: Quantization,
        dtype: Option<Dtype>,
    },

    // --- indexing ---
    /// `[table, ids]`: the slices of `axis` the i32 ids name, in order.
    Take {
        axis: i32,
    },
    /// `[x, ids]`: at each position, the element along `axis` that `ids`
    /// names there.
    TakeAlong {
        axis: i32,
    },
    /// `[table, ids, g]`: `table` with the slices of `axis` that `ids`
    /// name increased by `g`, summing where an id repeats. `Take`'s
    /// inverse: `g` is `ids.shape ++ table.shape[1..]` for axis 0.
    ScatterAdd {
        axis: i32,
    },
    /// `[x, ids, g]`: `x` with `g` added at the positions `ids` name along
    /// `axis`. `TakeAlong`'s inverse; `ids` and `g` have one shape.
    ScatterAddAlong {
        axis: i32,
    },

    // --- the semantic ops a backend may fuse ---
    /// `[x, weight, (bias)]` over the last axis, in f32, in x's dtype.
    LayerNorm {
        eps: f32,
    },
    /// `[x, weight]`.
    RmsNorm {
        eps: f32,
    },
    /// `[x]`: positions are the second-to-last axis, the last axis is
    /// rotated half against half. `inverse` rotates the other way, which
    /// is the transpose of the rotation and so its gradient.
    Rope {
        theta: f32,
        freqs: Option<Vec<f32>>,
        inverse: bool,
    },
    /// `[q, k, v, (mask)]`, each `[batch, heads, positions, width]` or
    /// without the head axis.
    Sdpa {
        scale: Option<f32>,
        causal: bool,
    },
    /// `[logits, targets]`: `logsumexp(logits) - logits[target]`.
    CrossEntropy,
    /// `[logits, targets, g]`: `g[row] · (softmax(logits)[row] − onehot(target))`,
    /// the gradient of `CrossEntropy` into its logits, in one pass over
    /// them. Composed of a softmax, a product and a scatter it is three
    /// passes and three tensors the size of the logits (`[tokens, vocab]`,
    /// 600 MB each for Qwen2.5 at 1024 tokens), which is most of what a
    /// step's memory grows with the sequence by.
    CrossEntropyBackward,
    /// `[x, y]`: `x · sigmoid(x) · y` in one pass, rounded as the three
    /// prims would round it (`op::Op::SiluMul`). f32 only, and only on a
    /// backend that says `FUSES_GATED`.
    SiluMul,
    /// `[x, y, g]`: the gradient of `SiluMul` by `x`, `g y s + g y x s (1 − s)`
    /// rounded step by step as the rules of the three prims compute it.
    SiluMulGradX,
    /// `[x, g]`: the gradient of `SiluMul` by `y`, `g · x · sigmoid(x)`.
    SiluMulGradY,
    /// `[x, y]`: `gelu(x) · y`, GeGLU's middle, the same way (`op::Op::GeluMul`).
    GeluMul,
    /// `[x, y, g]`: its gradient by `x`, `g y (Φ(x) + x φ(x))` as Gelu's rule rounds it.
    GeluMulGradX,
    /// `[x, g]`: its gradient by `y`, `g · gelu(x)`.
    GeluMulGradY,

    // --- randomness: the key is a value like any other ---
    /// `[key]`: one half of a key split in two, `0` or `1`.
    SplitKey(u8),
    /// `[key]`: the key part `n` (from 1) of an accumulated step draws
    /// with, distinct from the step's own and from every other part's;
    /// a function of the two alone, so a resumed run draws what a
    /// continuous one would (`TrainState::part_rng`).
    PartKey(u32),
    /// `[key, like]`: `true` with probability `p`, in `like`'s shape.
    Bernoulli {
        p: f32,
    },
    /// `[key]`, f32.
    Normal {
        shape: Vec<i32>,
        loc: f32,
        scale: f32,
    },
    /// `[key]`, f32 on `[lower, upper)`.
    Uniform {
        shape: Vec<i32>,
        lower: f32,
        upper: f32,
    },
}

/// What a backend's allocator is holding, in bytes (docs/wgpu.md 3.6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryReport {
    pub active: usize,
    pub cache: usize,
    pub peak: usize,
    pub limit: usize,
}

/// Something that computes prims on values of its own.
///
/// One per process in practice (a device, a queue, an allocator), which is
/// why `open` takes nothing and the type is `Clone`: every holder has the
/// same one. The runtime's gate (`crate::runtime`) serializes what reaches
/// it; nothing here locks.
pub trait Backend: Clone + Send + Sync + 'static {
    type Value: Value;

    /// What `build_info` calls this backend.
    const NAME: &'static str;

    /// Whether the plan should make `Prim::SiluMul` of SwiGLU's three ops
    /// and `Prim::GeluMul` of GeGLU's two (`op::Program::fuse_gated`): a
    /// backend that runs each prim as its own pass over memory gains. MLX
    /// does too (the engine does not `compile`), but has no kernels for
    /// them yet.
    const FUSES_GATED: bool = false;

    /// Whether a weight's gradient should be made in the weight's own
    /// layout (`gᵀ @ x`) rather than as the transpose of `xᵀ @ g`, for a
    /// layer that reads its `[out, in]` weight transposed. A backend whose
    /// kernels read a transposed view slowly gains; one that reads strides
    /// as fast as it reads rows (MLX) keeps the arithmetic it had.
    const CONTIGUOUS_WEIGHT_GRAD: bool = false;

    /// The process's backend, made or found.
    fn open() -> Result<Self>;

    /// Once per process, before anything else is asked: whatever has to be
    /// in place for a failure to come back as an error rather than an
    /// abort (MLX's error handler).
    fn prepare() {}

    /// Why this backend cannot run here, if it cannot: the question the
    /// runtime asks before the first operation, because the failure it
    /// prevents would otherwise end the process rather than return.
    fn unavailable() -> Option<String> {
        None
    }

    /// The device, for `build_info`: `Vulkan: AMD Radeon 780M Graphics
    /// (RADV PHOENIX)` and the like; the backend's name when it has
    /// nothing more to say.
    fn device() -> String {
        Self::NAME.to_string()
    }

    /// One prim over the given inputs.
    fn run(&self, prim: &Prim, inputs: &[&Self::Value]) -> Result<Self::Value>;

    /// A host tensor (f32 or i32) as a value.
    fn upload(&self, tensor: &Tensor) -> Result<Self::Value>;

    /// A value as a host tensor: i32 stays i32, everything else is widened
    /// or narrowed to f32 (the two payloads the boundary carries).
    fn download(&self, value: &Self::Value) -> Result<Tensor>;

    /// Makes the values real. A lazy backend computes here; an eager one
    /// waits for its queue. Afterwards whatever produced them may go.
    fn sync<'a>(&self, values: impl IntoIterator<Item = &'a Self::Value>) -> Result<()>;

    /// The RNG key a run starts from.
    fn random_key(&self, seed: u64) -> Result<Self::Value>;

    /// `w` quantized along its last axis.
    fn quantize(
        &self,
        w: &Self::Value,
        quantization: Quantization,
    ) -> Result<Quantized<Self::Value>>;

    /// Every tensor in a safetensors file, by name. May be lazy: nothing
    /// need be read until a value is synced.
    fn load_safetensors(&self, path: &Path) -> Result<HashMap<String, Self::Value>>;

    /// Writes `named` to a safetensors file with `metadata` in its header.
    fn save_safetensors(
        &self,
        named: &[(&str, &Self::Value)],
        metadata: Option<&HashMap<String, String>>,
        path: &Path,
    ) -> Result<()>;

    fn memory(&self) -> Result<MemoryReport>;
    fn clear_cache(&self) -> Result<()>;
    /// Caps allocation at `bytes` (0 lifts the cap) and returns the cap
    /// now in force.
    fn set_memory_limit(&self, bytes: usize) -> Result<usize>;
    fn reset_peak(&self) -> Result<()>;
}

/// The prims as methods, for the arithmetic the engine writes out by hand
/// (the optimizer, a norm, a tap's statistic). Each is one `run`.
pub trait Ops: Backend {
    fn unary(&self, prim: Prim, x: &Self::Value) -> Result<Self::Value> {
        self.run(&prim, &[x])
    }

    fn binary(&self, prim: Prim, a: &Self::Value, b: &Self::Value) -> Result<Self::Value> {
        self.run(&prim, &[a, b])
    }

    fn scalar(&self, value: f32, dtype: Dtype) -> Result<Self::Value> {
        self.run(&Prim::Scalar { value, dtype }, &[])
    }

    /// An f32 number, which promotes what it is combined with.
    fn f32(&self, value: f32) -> Result<Self::Value> {
        self.scalar(value, Dtype::Float32)
    }

    fn add(&self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value> {
        self.binary(Prim::Add, a, b)
    }

    fn sub(&self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value> {
        self.binary(Prim::Sub, a, b)
    }

    fn mul(&self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value> {
        self.binary(Prim::Mul, a, b)
    }

    fn div(&self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value> {
        self.binary(Prim::Div, a, b)
    }

    fn matmul(&self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value> {
        self.binary(
            Prim::Matmul {
                ta: false,
                tb: false,
            },
            a,
            b,
        )
    }

    fn square(&self, x: &Self::Value) -> Result<Self::Value> {
        self.unary(Prim::Square, x)
    }

    fn sqrt(&self, x: &Self::Value) -> Result<Self::Value> {
        self.unary(Prim::Sqrt, x)
    }

    fn sum_all(&self, x: &Self::Value) -> Result<Self::Value> {
        self.unary(
            Prim::Sum {
                axes: None,
                keepdims: false,
            },
            x,
        )
    }

    fn zeros_like(&self, x: &Self::Value) -> Result<Self::Value> {
        self.unary(Prim::ZerosLike, x)
    }

    /// `g` summed down to `like`'s shape; `g` itself when they agree.
    fn sum_to(&self, g: &Self::Value, like: &Self::Value) -> Result<Self::Value> {
        self.sum_to_shape(g, like.shape())
    }

    /// `g` summed down to `shape`; `g` itself when they agree.
    fn sum_to_shape(&self, g: &Self::Value, shape: &[i32]) -> Result<Self::Value> {
        if g.shape() == shape {
            return Ok(g.clone());
        }
        self.unary(Prim::SumTo(shape.to_vec()), g)
    }

    /// `x` broadcast up to `shape`; `x` itself when they agree.
    fn broadcast_to_shape(&self, x: &Self::Value, shape: &[i32]) -> Result<Self::Value> {
        if x.shape() == shape {
            return Ok(x.clone());
        }
        self.unary(Prim::BroadcastTo(shape.to_vec()), x)
    }

    /// The numbers a packed weight stands for, in `dtype` (the scales' when
    /// none is named).
    fn dequantize(
        &self,
        w: &Self::Value,
        scales: &Self::Value,
        biases: Option<&Self::Value>,
        quantization: Quantization,
        dtype: Option<Dtype>,
    ) -> Result<Self::Value> {
        let prim = Prim::Dequantize {
            quantization,
            dtype,
        };
        match biases {
            Some(biases) => self.run(&prim, &[w, scales, biases]),
            None => self.run(&prim, &[w, scales]),
        }
    }

    /// `x` in `dtype`; `x` itself when it already is.
    fn cast(&self, x: &Self::Value, dtype: Dtype) -> Result<Self::Value> {
        if x.dtype() == dtype {
            Ok(x.clone())
        } else {
            self.unary(Prim::Cast(dtype), x)
        }
    }

    /// The one number a scalar value holds, as f32. Refused for anything
    /// but one value.
    fn item(&self, x: &Self::Value) -> Result<f32> {
        anyhow::ensure!(
            x.size() == 1,
            "an item was asked of an array of {} values",
            x.size()
        );
        let tensor = self.download(x)?;
        Ok(match tensor.values {
            crate::tensor::Values::F32(v) => v[0],
            crate::tensor::Values::I32(v) => v[0] as f32,
        })
    }
}

impl<B: Backend> Ops for B {}

/// A reshape target with its 0s filled in from the shape in hand.
///
/// A 0 says "the dimension this already has", which is how a graph that
/// does not know its batch *or* its sequence still splits the last axis
/// into heads. The Ruby side settles this when the graph is built; the
/// engine resolves it again here because it is handed a shape, not a
/// promise about one. Shared by the backends, so they refuse alike.
pub fn kept(target: &[i32], from: &[i32]) -> Result<Vec<i32>> {
    target
        .iter()
        .enumerate()
        .map(|(axis, &dim)| {
            if dim != 0 {
                return Ok(dim);
            }
            from.get(axis).copied().with_context(|| {
                format!(
                    "a reshape to {target:?} keeps axis {axis} of a shape with {} of them",
                    from.len()
                )
            })
        })
        .collect()
}

/// The permutation that swaps the last two of `ndim` axes: how a matmul
/// operand is read transposed.
#[cfg_attr(not(feature = "mlx"), allow(dead_code))]
pub fn swapped_last_two(ndim: usize) -> Vec<i32> {
    let mut axes: Vec<i32> = (0..ndim as i32).collect();
    if ndim >= 2 {
        axes.swap(ndim - 1, ndim - 2);
    }
    axes
}

/// Test conveniences: the build's backend, and values made from numbers.
#[cfg(test)]
pub mod testing {
    use super::*;
    use crate::tensor::{Tensor, Values};

    pub type V = <Selected as Backend>::Value;

    pub fn backend() -> Selected {
        Selected::open().expect("the build's backend opens")
    }

    pub fn f32s(data: &[f32], shape: &[i32]) -> V {
        backend()
            .upload(&Tensor {
                shape: shape.to_vec(),
                values: Values::F32(data.to_vec()),
            })
            .expect("an f32 upload")
    }

    pub fn i32s(data: &[i32], shape: &[i32]) -> V {
        backend()
            .upload(&Tensor {
                shape: shape.to_vec(),
                values: Values::I32(data.to_vec()),
            })
            .expect("an i32 upload")
    }

    /// The numbers, as f32 whatever the value is held in.
    pub fn read(value: &V) -> Vec<f32> {
        match backend().download(value).expect("a download").values {
            Values::F32(v) => v,
            Values::I32(v) => v.iter().map(|&i| i as f32).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Values;
    use testing::{backend, f32s, i32s, read};

    /// The gate is the whole design (docs/wgpu.md 3.3): a device library
    /// reached from anywhere but its backend is a second route past the
    /// boundary, and the wgpu backend would then be a second copy of
    /// whatever reached it. Held as a test rather than a convention.
    #[test]
    fn a_device_library_is_reached_only_through_its_backend() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut offenders = Vec::new();
        walk(&src, &mut |path| {
            if path.starts_with(src.join("backend")) {
                return;
            }
            let text = std::fs::read_to_string(path).expect("a source file reads");
            for (number, line) in text.lines().enumerate() {
                if line.contains("mlxc") && !line.trim_start().starts_with("//") {
                    offenders.push(format!(
                        "{}:{}: {}",
                        path.display(),
                        number + 1,
                        line.trim()
                    ));
                }
            }
        });
        assert!(
            offenders.is_empty(),
            "MLX is reached outside backend/mlx:\n{}",
            offenders.join("\n")
        );
    }

    fn walk(dir: &Path, f: &mut dyn FnMut(&Path)) {
        for entry in std::fs::read_dir(dir).expect("a directory lists") {
            let path = entry.expect("an entry").path();
            if path.is_dir() {
                walk(&path, f);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                f(&path);
            }
        }
    }

    /// A gradient can arrive through a transpose. Reading it out needs
    /// contiguous memory, so a download must not hand back the strides.
    #[test]
    fn a_strided_value_downloads_in_reading_order() {
        let b = backend();
        let a = f32s(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let t = b
            .download(&b.unary(Prim::Transpose(vec![1, 0]), &a).unwrap())
            .unwrap();
        assert_eq!(t.shape, vec![3, 2]);
        match t.values {
            Values::F32(v) => assert_eq!(v, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]),
            _ => panic!("f32 came back as something else"),
        }
    }

    /// The boundary carries two payloads, and says which one it is
    /// carrying rather than what the value was: a label that disagreed
    /// with the bytes would be a trap for whoever unpacked them.
    #[test]
    fn a_download_is_i32_or_f32_and_says_which() {
        let b = backend();
        let ids = b.download(&i32s(&[3, 4], &[2])).unwrap();
        assert_eq!(ids.dtype(), Dtype::Int32);
        assert!(matches!(ids.values, Values::I32(_)));

        let half = b.cast(&f32s(&[1.0, 0.0], &[2]), Dtype::Bfloat16).unwrap();
        assert_eq!(half.dtype(), Dtype::Bfloat16);
        let crossed = b.download(&half).unwrap();
        assert_eq!(crossed.dtype(), Dtype::Float32);
        match crossed.values {
            Values::F32(v) => assert_eq!(v, vec![1.0, 0.0]),
            _ => panic!("it should convert, not be reinterpreted"),
        }
    }

    #[test]
    fn an_upload_round_trips_both_payloads() {
        let b = backend();
        for t in [
            Tensor {
                shape: vec![2, 1],
                values: Values::F32(vec![1.0, 2.0]),
            },
            Tensor {
                shape: vec![2, 1],
                values: Values::I32(vec![1, 2]),
            },
        ] {
            let back = b.download(&b.upload(&t).unwrap()).unwrap();
            assert_eq!(back.dtype(), t.dtype());
            assert_eq!(back.shape, t.shape);
        }
    }

    /// The scalar forms keep a half-precision input half, and `Scalar`
    /// promotes: the two rules the engine's dtype discipline rests on.
    #[test]
    fn a_scalar_form_keeps_the_dtype_and_an_f32_scalar_promotes() {
        let b = backend();
        let half = b.cast(&f32s(&[1.0, 2.0], &[2]), Dtype::Bfloat16).unwrap();
        let kept = b.unary(Prim::MulScalar(0.5), &half).unwrap();
        assert_eq!(kept.dtype(), Dtype::Bfloat16);
        assert_eq!(read(&kept), vec![0.5, 1.0]);
        let promoted = b.mul(&half, &b.f32(0.5).unwrap()).unwrap();
        assert_eq!(promoted.dtype(), Dtype::Float32);
    }

    #[test]
    fn kept_fills_zeros_from_the_shape_in_hand() {
        assert_eq!(kept(&[0, 4, 0], &[2, 3, 5]).unwrap(), vec![2, 4, 5]);
        let e = kept(&[0, 0, 0], &[2]).unwrap_err().to_string();
        assert!(e.contains("keeps axis 1"), "{e}");
    }
}
