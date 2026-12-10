//! Each prim as MLX computes it: the one place a `Prim` meets an mlx-c
//! call.
//!
//! Where MLX has a kernel for a prim (`sdpa`, `quantized_matmul`,
//! `softmax`), it is used. Where it does not (`layer_norm`, `rms_norm`,
//! `rope`, `cross_entropy`, the exact `gelu`), the prim is written out in
//! MLX's primitives, in f32 where the arithmetic should be wider than the
//! value and back in the value's dtype after. What a prim means is the
//! engine's (`crate::backend::Prim`); these are MLX's readings of it.

use anyhow::{Context, Result};

use super::mlxc::fast::ScaledDotProductAttentionMask as Mask;
use super::mlxc::ops::indexing::take_along_axis;
use super::mlxc::{ops, Array};
use crate::backend::{kept, swapped_last_two, Dtype, Prim};

/// One prim over its inputs. The arity of each is `Prim`'s to say; an
/// input that is not there is a bug in the lowering, and indexes past the
/// end as one.
pub(super) fn apply(prim: &Prim, ins: &[&Array]) -> Result<Array> {
    // A number from the graph, in the dtype of what it is combined with.
    let scalar = |value: f32| constant(value, ins[0]);
    Ok(match prim {
        Prim::Scalar { value, dtype } => {
            let array = Array::from_f32(*value)?;
            if *dtype == Dtype::Float32 {
                array
            } else {
                array.as_dtype(*dtype)?
            }
        }
        Prim::Zeros { shape, dtype } => Array::zeros_dtype(shape, *dtype)?,
        Prim::Ones { shape, dtype } => {
            let ones = Array::ones::<f32>(shape)?;
            if *dtype == Dtype::Float32 {
                ones
            } else {
                ones.as_dtype(*dtype)?
            }
        }
        Prim::ZerosLike => ops::zeros_like(ins[0])?,

        Prim::Add => ins[0].add(ins[1])?,
        Prim::Sub => ins[0].subtract(ins[1])?,
        Prim::Mul => ins[0].multiply(ins[1])?,
        Prim::Div => ins[0].divide(ins[1])?,
        Prim::Pow => ins[0].power(ins[1])?,
        Prim::Maximum => ops::maximum(ins[0], ins[1])?,

        Prim::AddScalar(v) => ins[0].add(scalar(*v)?)?,
        Prim::SubScalar(v) => ins[0].subtract(scalar(*v)?)?,
        Prim::MulScalar(v) => ins[0].multiply(scalar(*v)?)?,
        Prim::DivScalar(v) => ins[0].divide(scalar(*v)?)?,
        Prim::RdivScalar(v) => scalar(*v)?.divide(ins[0])?,

        Prim::Neg => ins[0].negative()?,
        Prim::Abs => ins[0].abs()?,
        Prim::Sqrt => ins[0].sqrt()?,
        Prim::Rsqrt => ins[0].rsqrt()?,
        Prim::Square => ins[0].square()?,
        Prim::Exp => ins[0].exp()?,
        Prim::Log => ins[0].log()?,
        Prim::Cos => ins[0].cos()?,
        Prim::Sin => ins[0].sin()?,
        Prim::Erf => ops::erf(ins[0])?,
        Prim::Tanh => ops::tanh(ins[0])?,
        Prim::Sigmoid => ops::sigmoid(ins[0])?,
        Prim::Relu => ops::maximum(ins[0], scalar(0.0)?)?,
        // The exact form, not the tanh approximation: erf is what the
        // reference implementations of these models use, and a parity
        // check against them is the point (docs/plan.md 9.2).
        Prim::Gelu => {
            let half = ins[0].multiply(scalar(0.5)?)?;
            let inner = ins[0].divide(scalar(std::f32::consts::SQRT_2)?)?;
            half.multiply(ops::erf(&inner)?.add(scalar(1.0)?)?)?
        }
        // And the tanh approximation, which is a different function:
        // 0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x^3))). Gemma is trained
        // with it, so a graph that reached for the exact one above would
        // be a model that runs and is not the published one.
        Prim::GeluTanh => super::mlxc::nn::gelu_approximate(ins[0])?,
        Prim::StopGradient => ops::stop_gradient(ins[0])?,
        Prim::Sign => ins[0].sign()?,
        Prim::Gt => ins[0].greater(ins[1])?,
        Prim::Eq => ins[0].equal(ins[1])?,
        Prim::Where => ops::where_(ins[0], ins[1], ins[2])?,
        Prim::AdamMoment { beta, squared } => {
            let g = if *squared { ins[1].square()? } else { ins[1].clone() };
            let g = g.as_dtype(Dtype::Float32)?;
            ins[0].multiply(scalar(*beta)?)?.add(g.multiply(scalar(1.0 - beta)?)?)?
        }
        Prim::AdamUpdate { lr, eps, weight_decay, bias1, bias2 } => {
            let (p, m, v) = (ins[0], ins[1], ins[2]);
            let m_hat = m.divide(scalar(*bias1)?)?;
            let v_hat = v.divide(scalar(*bias2)?)?;
            let denom = v_hat.sqrt()?.add(scalar(*eps)?)?;
            let mut next = p.subtract(m_hat.divide(denom)?.multiply(scalar(*lr)?)?)?;
            if *weight_decay != 0.0 {
                next = next.subtract(p.multiply(scalar(lr * weight_decay)?)?)?;
            }
            next.as_dtype(p.dtype())?
        }

        Prim::Softmax { axis } => ops::softmax_axis(ins[0], *axis, None)?,
        Prim::Logsumexp { axes, keepdims } => ops::logsumexp_axes(ins[0], axes, *keepdims)?,
        Prim::Sum { axes, keepdims } => match axes {
            None => ins[0].sum(*keepdims)?,
            Some(axes) => ins[0].sum_axes(axes, *keepdims)?,
        },
        Prim::Mean { axes, keepdims } => match axes {
            None => ins[0].mean(*keepdims)?,
            Some(axes) => ins[0].mean_axes(axes, *keepdims)?,
        },
        Prim::Max { axes, keepdims } => match axes {
            None => ins[0].max(*keepdims)?,
            Some(axes) => ins[0].max_axes(axes, *keepdims)?,
        },
        Prim::Min { axes, keepdims } => match axes {
            None => ins[0].min(*keepdims)?,
            Some(axes) => anyhow::bail!("min over axes {axes:?} is not bound for MLX"),
        },

        Prim::Transpose(axes) => ins[0].transpose_axes(axes)?,
        Prim::Reshape(shape) => ins[0].reshape(&kept(shape, ins[0].shape())?)?,
        Prim::ExpandDims(axes) => ins[0].expand_dims_axes(axes)?,
        Prim::Squeeze(axes) => ins[0].squeeze_axes(axes)?,
        Prim::Slice {
            axis,
            start,
            length,
        } => slice(ins[0], *axis, *start, *length)?,
        Prim::Pad {
            axis,
            before,
            after,
        } => ops::pad(
            ins[0],
            *axis,
            *before,
            *after,
            Array::from_f32(0.0)?.as_dtype(ins[0].dtype())?,
        )?,
        Prim::SumTo(shape) => sum_to(ins[0], shape)?,
        Prim::BroadcastTo(shape) => ins[0].broadcast_to(shape)?,
        Prim::Concat { axis } => ops::concatenate(ins, *axis)?,
        Prim::Stack { axis } => ops::stack(ins, *axis)?,
        // The one prim that changes a dtype. Named rather than inferred:
        // the graph says where a model's precision changes.
        Prim::Cast(to) => ins[0].as_dtype(*to)?,

        Prim::Matmul { ta, tb } => {
            let a = if *ta {
                ins[0].transpose_axes(&swapped_last_two(ins[0].ndim()))?
            } else {
                ins[0].clone()
            };
            let b = if *tb {
                ins[1].transpose_axes(&swapped_last_two(ins[1].ndim()))?
            } else {
                ins[1].clone()
            };
            a.matmul(&b)?
        }
        Prim::QuantizedMatmul {
            quantization,
            transpose,
        } => super::mlxc::quantized::quantized_matmul(
            ins[0],
            ins[1],
            ins[2],
            ins.get(3).copied(),
            *transpose,
            *quantization,
        )?,
        Prim::Dequantize {
            quantization,
            dtype,
        } => super::mlxc::quantized::dequantize(
            ins[0],
            ins[1],
            ins.get(2).copied(),
            *quantization,
            *dtype,
        )?,

        // An embedding: rows of the table, selected by i32 ids. The
        // gradient reaches only the rows that were read.
        Prim::Take { axis } => ins[0].take_axis(ins[1], *axis)?,
        Prim::TakeAlong { axis } => take_along_axis(ins[0], ins[1], Some(*axis))?,
        Prim::ScatterAdd { axis } => {
            anyhow::ensure!(
                *axis == 0,
                "scatter_add along axis {axis} is not written for MLX (only 0)"
            );
            let (table, ids, g) = (ins[0], ins[1], ins[2]);
            // MLX wants flat ids and updates of [n, 1, ...rest], the 1
            // standing where the scattered axis was.
            let flat = ids.reshape(&[-1])?;
            let mut shape = vec![flat.size() as i32, 1];
            shape.extend_from_slice(&table.shape()[1..]);
            let updates = g.reshape(&shape)?;
            super::mlxc::ops::indexing::scatter_add(table, &flat, &updates, 0)?
        }
        Prim::ScatterAddAlong { axis } => {
            super::mlxc::ops::indexing::scatter_add_along_axis(ins[0], ins[1], ins[2], *axis)?
        }

        Prim::LayerNorm { eps } => layer_norm(ins, *eps)?,
        Prim::RmsNorm { eps } => rms_norm(ins[0], ins[1], *eps)?,
        Prim::Rope {
            theta,
            freqs,
            inverse,
        } => rope(ins[0], *theta, freqs.as_deref(), *inverse)?,
        Prim::Sdpa { scale, causal } => sdpa(ins, *scale, *causal)?,
        Prim::CrossEntropy => cross_entropy(ins[0], ins[1])?,
        Prim::CrossEntropyBackward => {
            let g_col = ins[2].expand_dims_axes(&[-1])?;
            let scaled = ops::softmax_axis(ins[0], -1, None)?.multiply(&g_col)?;
            let targets = ins[1].expand_dims_axes(&[-1])?;
            super::mlxc::ops::indexing::scatter_add_along_axis(
                &scaled,
                &targets,
                &g_col.negative()?,
                -1,
            )?
        }

        // The plan makes these only for a backend that asks
        // (`Backend::FUSES_GATED`), and MLX does not yet: fused, they would
        // be a `compile`d closure or a Metal kernel of their own, neither
        // of which the engine has, and the gain is unmeasured on Metal.
        Prim::SiluMul
        | Prim::SiluMulGradX
        | Prim::SiluMulGradY
        | Prim::GeluMul
        | Prim::GeluMulGradX
        | Prim::GeluMulGradY => {
            anyhow::bail!("{prim:?} is the wgpu backend's; MLX is given the ops it stands for")
        }

        Prim::PartKey(n) => super::mlxc::random::part(ins[0], *n as i32)?,
        Prim::SplitKey(which) => {
            let (first, second) = super::mlxc::random::split(ins[0], 2)?;
            if *which == 0 {
                first
            } else {
                second
            }
        }
        Prim::Bernoulli { p } => {
            super::mlxc::random::bernoulli(&Array::from_f32(*p)?, ins[1].shape(), ins[0])?
        }
        Prim::Normal { shape, loc, scale } => {
            super::mlxc::random::normal::<f32>(shape, *loc, *scale, ins[0])?
        }
        Prim::Uniform {
            shape,
            lower,
            upper,
        } => super::mlxc::random::uniform::<f32>(*lower, *upper, shape, ins[0])?,
    })
}

/// `g` summed down to `shape`: the leading axes `shape` does not have,
/// then every axis `shape` has as 1 and `g` does not.
fn sum_to(g: &Array, shape: &[i32]) -> Result<Array> {
    if g.shape() == shape {
        return Ok(g.clone());
    }
    let extra = g.ndim().saturating_sub(shape.len());
    let mut reduced = if extra > 0 {
        let leading: Vec<i32> = (0..extra as i32).collect();
        g.sum_axes(&leading, false)?
    } else {
        g.clone()
    };
    let axes: Vec<i32> = shape
        .iter()
        .enumerate()
        .filter(|&(axis, &dim)| dim == 1 && reduced.shape().get(axis).copied() != Some(1))
        .map(|(axis, _)| axis as i32)
        .collect();
    if !axes.is_empty() {
        reduced = reduced.sum_axes(&axes, true)?;
    }
    anyhow::ensure!(
        reduced.shape() == shape,
        "sum_to: {:?} does not reduce to {shape:?}",
        g.shape()
    );
    Ok(reduced)
}

/// `length` elements of `axis`, starting at `start`.
///
/// Through `take_axis` rather than a strided slice: mlx-rs kept the latter
/// to itself when this was written, and selecting a contiguous run of
/// indices is the same function.
fn slice(x: &Array, axis: i32, start: i32, length: i32) -> Result<Array> {
    let indices: Vec<i32> = (start..start + length).collect();
    Ok(x.take_axis(&Array::from_slice(&indices, &[length])?, axis)?)
}

/// `value` as an array of `like`'s dtype, when that is a floating dtype
/// narrower than f32; as f32 otherwise.
///
/// MLX's arrays carry their dtype strongly: a bf16 array times an f32
/// one is f32, where a Python scalar would have stayed out of the way.
/// So a constant made as f32 and combined with a bf16 value promotes the
/// value, and everything downstream of it, to f32.
fn constant(value: f32, like: &Array) -> Result<Array> {
    let array = Array::from_f32(value)?;
    Ok(if like.dtype().is_half() {
        array.as_dtype(like.dtype())?
    } else {
        array
    })
}

/// `x` in f32, for arithmetic whose precision should not be `x`'s own
/// (a norm's statistics, a rotation's angles).
fn widened(x: &Array) -> Result<Array> {
    Ok(if x.dtype() == Dtype::Float32 {
        x.clone()
    } else {
        x.as_dtype(Dtype::Float32)?
    })
}

/// `x` back in `dtype`, after arithmetic done wider.
fn narrowed(x: Array, dtype: Dtype) -> Result<Array> {
    Ok(if x.dtype() == dtype {
        x
    } else {
        x.as_dtype(dtype)?
    })
}

/// Normalize over the last axis, then scale and shift.
///
/// Two or three inputs: the value, the gain, and optionally the bias.
///
/// In f32 whatever `x` is held in, and returned in `x`'s dtype, as MLX's
/// own fused norms do: the mean and variance of a bf16 row are too coarse
/// in bf16, and a result left in f32 would turn the rest of a bf16 model
/// into an f32 one.
fn layer_norm(ins: &[&Array], eps: f32) -> Result<Array> {
    let (x, weight) = (widened(ins[0])?, widened(ins[1])?);
    let mean = x.mean_axes(&[-1], true)?;
    let centred = x.subtract(&mean)?;
    let variance = centred.square()?.mean_axes(&[-1], true)?;
    let normed = centred.divide(variance.add(Array::from_f32(eps)?)?.sqrt()?)?;
    let scaled = normed.multiply(&weight)?;
    let shifted = match ins.get(2) {
        Some(bias) => scaled.add(widened(bias)?)?,
        None => scaled,
    };
    narrowed(shifted, ins[0].dtype())
}

/// Scale by the root mean square of the last axis, then by the gain. No
/// centring and no bias, which is what makes it not layer_norm. In f32,
/// returned in `x`'s dtype, for the reason `layer_norm` is.
fn rms_norm(x: &Array, weight: &Array, eps: f32) -> Result<Array> {
    let wide = widened(x)?;
    let scale = wide
        .square()?
        .mean_axes(&[-1], true)?
        .add(Array::from_f32(eps)?)?
        .rsqrt()?;
    narrowed(wide.multiply(scale)?.multiply(widened(weight)?)?, x.dtype())
}

/// Rotary position embedding over the last axis, at the given base.
///
/// Positions are the second-to-last axis, which is the sequence, and the
/// last axis is split in half: the first half rotates against the second.
fn rope(x: &Array, theta: f32, freqs: Option<&[f32]>, inverse: bool) -> Result<Array> {
    let shape = x.shape().to_vec();
    let rank = shape.len();
    let (positions, width) = (shape[rank - 2], shape[rank - 1]);
    let half = width / 2;

    // angle[p, i] = p / theta^(2i/width), or p * freqs[i] where the model
    // scaled them. Built on the host: it is positions x half floats,
    // which is nothing beside the matmuls this sits between, and it keeps
    // the device graph to the rotation itself.
    let angles: Vec<f32> = match freqs {
        Some(given) => {
            anyhow::ensure!(
                given.len() == half as usize,
                "rope: {} frequencies for {width} dimensions, which wants {half}",
                given.len()
            );
            (0..positions)
                .flat_map(|p| given.iter().map(move |f| p as f32 * f))
                .collect()
        }
        None => (0..positions)
            .flat_map(|p| {
                (0..half).map(move |i| p as f32 / theta.powf(2.0 * i as f32 / width as f32))
            })
            .collect(),
    };
    let angle = Array::from_slice(&angles, &[positions, half])?;
    let (cos, sin) = (angle.cos()?, angle.sin()?);
    // Rotating the other way is the same arithmetic with the angle
    // negated: cos unchanged, sin negated.
    let sin = if inverse { sin.negative()? } else { sin };

    // Rotated in f32 and returned in `x`'s dtype, as MLX's fused rope
    // does: the angles are f32, and multiplying a bf16 `x` by them would
    // otherwise leave the queries and keys in f32.
    let wide = widened(x)?;
    let first = slice(&wide, -1, 0, half)?;
    let second = slice(&wide, -1, half, half)?;
    let rotated_first = first.multiply(&cos)?.subtract(second.multiply(&sin)?)?;
    let rotated_second = second.multiply(&cos)?.add(first.multiply(&sin)?)?;
    narrowed(
        ops::concatenate(&[rotated_first, rotated_second], -1)?,
        x.dtype(),
    )
}

/// Attention, through MLX's own kernel.
///
/// The fused one rather than the decomposition it replaced (docs/plan.md
/// 6.1: a semantic op uses the backend's kernel when there is one). What
/// that buys is not only speed: it takes k and v untiled, which is what
/// makes grouped-query attention expressible at all, and it has a causal
/// mode, so a decoder does not hand over a triangle of the same number
/// every step. It differentiates, which is the thing to check before
/// trusting a fused kernel in a trainer, and there is a test that it does.
fn sdpa(ins: &[&Array], scale: Option<f32>, causal: bool) -> Result<Array> {
    let width = *ins[0].shape().last().context("a query has a last axis")?;
    let scale = scale.unwrap_or_else(|| 1.0 / (width as f32).sqrt());

    // The kernel takes [batch, heads, positions, head_dim]. A graph that
    // writes attention without a head axis means one head, and saying so
    // is an axis of 1 rather than a different op.
    let flat = ins[0].ndim() == 3;
    let lift = |a: &Array| {
        if flat {
            a.expand_dims_axes(&[1])
        } else {
            Ok(a.clone())
        }
    };
    let (q, k, v) = (lift(ins[0])?, lift(ins[1])?, lift(ins[2])?);
    let held;
    let mask = if causal {
        Some(Mask::Causal)
    } else {
        match ins.get(3) {
            // A mask is broadcast against the scores, so one written for
            // three axes needs the head axis these just grew. And it is in
            // the scores' dtype, as mlx-lm casts it: an f32 mask added to
            // bf16 scores would hand back f32 attention.
            Some(mask) => {
                let lifted = if flat && mask.ndim() == 3 {
                    mask.expand_dims_axes(&[1])?
                } else {
                    (*mask).clone()
                };
                held = narrowed(lifted, q.dtype())?;
                Some(Mask::Array(&held))
            }
            None => None,
        }
    };
    // The last argument is attention sinks, which nothing here uses.
    let out = super::mlxc::fast::scaled_dot_product_attention(&q, &k, &v, scale, mask, None)?;
    Ok(if flat { out.squeeze_axes(&[1])? } else { out })
}

/// The loss at each position: `logsumexp(logits) - logits[target]`.
///
/// The largest logit comes out before anything is exponentiated, which is
/// what `logsumexp` is; a vocabulary's logits overflow f32 without it.
/// The same two lines as mlx-rs's `CrossEntropy` with no reduction,
/// written here because the reduction is the objective's to choose.
fn cross_entropy(logits: &Array, targets: &Array) -> Result<Array> {
    let wanted =
        take_along_axis(logits, &targets.expand_dims_axes(&[-1])?, -1)?.squeeze_axes(&[-1])?;
    Ok(ops::logsumexp_axes(logits, &[-1], None)?.subtract(wanted)?)
}
