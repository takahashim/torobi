//! Each prim as the wgpu backend computes it: the one place a `Prim`
//! becomes dispatches.
//!
//! Shape work is done here, on the host: a transpose, a slice, a reshape
//! of something contiguous, `expand_dims` and `squeeze` are views and
//! record nothing. Everything with arithmetic in it goes through one of a
//! handful of kernel families in `wgsl`: the elementwise family (which
//! also does gathers, pads, concats and the random draws, since each
//! output element is a function of its index), the row kernels (reductions,
//! softmax, the norms, cross-entropy), the tiled matmul, and the two
//! scatter-adds. The compound prims (`sdpa`, `quantized_matmul`) are
//! written in terms of the others.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};

use super::device::{Gpu, Launch};
use super::host;
use super::wgsl::{
    self, meta_offset, meta_strides, Body, Ct, Elementwise, Reduce, MAX_INPUTS, MAX_NDIM,
    META_EXTRA, META_FLAGS, META_N, META_NDIM, META_SCALAR, META_SHAPE, META_WORDS,
};
use super::{contiguous_strides, numel, Val};
use crate::backend::{kept, Dtype, Prim, Quantization};

/// One prim over its inputs.
pub(super) fn apply(gpu: &Arc<Gpu>, prim: &Prim, ins: &[&Val]) -> Result<Val> {
    let x = |k: usize| -> Result<&Val> {
        ins.get(k)
            .copied()
            .with_context(|| format!("{prim:?} wants input {k} and was given {}", ins.len()))
    };
    Ok(match prim {
        Prim::Scalar { value, dtype } => fill(gpu, *dtype, &[], *value)?,
        Prim::Zeros { shape, dtype } => zeros(gpu, *dtype, shape)?,
        Prim::Ones { shape, dtype } => fill(gpu, *dtype, shape, 1.0)?,
        Prim::ZerosLike => zeros(gpu, x(0)?.dtype, &x(0)?.shape)?,

        Prim::Add => binary(gpu, "a + b", x(0)?, x(1)?)?,
        Prim::Sub => binary(gpu, "a - b", x(0)?, x(1)?)?,
        Prim::Mul => binary(gpu, "a * b", x(0)?, x(1)?)?,
        // The driver's a / b is a * (1 / b), up to 1.8 ulp off; f32's is
        // mended to about half an ulp (wgsl.rs, `div_f32`).
        Prim::Div => {
            let f32 = Ct::of(promote(x(0)?.dtype, x(1)?.dtype)?)? == Ct::F32;
            binary(gpu, if f32 { "div_f32(a, b)" } else { "a / b" }, x(0)?, x(1)?)?
        }
        Prim::Pow => {
            ensure!(Ct::of(promote(x(0)?.dtype, x(1)?.dtype)?)? == Ct::F32, "pow is written for floats");
            binary(gpu, "pow_f32(a, b)", x(0)?, x(1)?)?
        }
        Prim::Maximum => binary(gpu, "max(a, b)", x(0)?, x(1)?)?,

        Prim::AddScalar(c) => scalar_form(gpu, "a + s", x(0)?, *c)?,
        Prim::SubScalar(c) => scalar_form(gpu, "a - s", x(0)?, *c)?,
        Prim::MulScalar(c) => scalar_form(gpu, "a * s", x(0)?, *c)?,
        Prim::DivScalar(c) => scalar_form(gpu, "div_f32(a, s)", x(0)?, *c)?,
        Prim::RdivScalar(c) => scalar_form(gpu, "div_f32(s, a)", x(0)?, *c)?,

        Prim::Neg => same_dtype(gpu, x(0)?, &["-a", "-a", ""])?,
        Prim::Abs => same_dtype(gpu, x(0)?, &["abs(a)", "abs(a)", "a"])?,
        Prim::Square => same_dtype(gpu, x(0)?, &["a * a", "a * a", "a * a"])?,
        Prim::Sign => same_dtype(gpu, x(0)?, &["sign(a)", "sign(a)", "u32(a != 0u)"])?,
        Prim::Relu => same_dtype(gpu, x(0)?, &["max(a, 0.0)", "max(a, 0)", "a"])?,
        Prim::Sqrt => float_fn(gpu, x(0)?, "sqrt(a)")?,
        // inverseSqrt is held to 2 ulp; one Newton step makes it rounded.
        Prim::Rsqrt => float_fn(gpu, x(0)?, "rsqrt_f32(a)")?,
        Prim::Exp => float_fn(gpu, x(0)?, "exp_f32(a)")?,
        Prim::Log => float_fn(gpu, x(0)?, "log(a)")?,
        Prim::Cos => float_fn(gpu, x(0)?, "cos_f32(a)")?,
        Prim::Sin => float_fn(gpu, x(0)?, "sin_f32(a)")?,
        Prim::Erf => float_fn(gpu, x(0)?, "erf_f32(a)")?,
        Prim::Tanh => float_fn(gpu, x(0)?, "tanh_f32(a)")?,
        Prim::Sigmoid => float_fn(gpu, x(0)?, "sigmoid_f32(a)")?,
        Prim::SiluMul => silu_mul(gpu, "silu_mul(a, b, oz)", &[x(0)?, x(1)?])?,
        Prim::SiluMulGradX => silu_mul(gpu, "silu_mul_dx(a, b, c, oz)", &[x(0)?, x(1)?, x(2)?])?,
        Prim::SiluMulGradY => silu_mul(gpu, "silu_mul_dy(a, b, oz)", &[x(0)?, x(1)?])?,
        Prim::GeluMul => silu_mul(gpu, "gelu_mul(a, b, oz)", &[x(0)?, x(1)?])?,
        Prim::GeluMulGradX => silu_mul(gpu, &gelu_mul_dx(), &[x(0)?, x(1)?, x(2)?])?,
        Prim::GeluMulGradY => silu_mul(gpu, "gelu_mul_dy(a, b, oz)", &[x(0)?, x(1)?])?,
        // The exact form, through erf (docs/plan.md 9.2).
        Prim::Gelu => float_fn(gpu, x(0)?, "gelu_f32(a)")?,
        Prim::GeluTanh => {
            float_fn(gpu, x(0)?, "a / (1.0 + exp_f32(-1.5957691216057308 * (a + 0.044715 * a * a * a)))")?
        }
        Prim::StopGradient => x(0)?.clone(),
        Prim::Gt => compare(gpu, "u32(a > b)", x(0)?, x(1)?)?,
        Prim::Eq => compare(gpu, "u32(a == b)", x(0)?, x(1)?)?,
        Prim::Where => {
            let (cond, a, b) = (x(0)?, x(1)?, x(2)?);
            let out = promote(a.dtype, b.dtype)?;
            let ct = Ct::of(out)?;
            let shape = broadcast_shape(&broadcast_shape(&cond.shape, &a.shape)?, &b.shape)?;
            ew(gpu, Ew {
                out,
                ct,
                shape: &shape,
                inputs: &[(cond, Ct::U32), (a, ct), (b, ct)],
                body: Body::Expr("select(c, b, a != 0u)"),
                scalar: 0,
                extra: &[],
            })?
        }
        Prim::AdamMoment { beta, squared } => {
            let (moment, grad) = (x(0)?, x(1)?);
            ensure!(moment.shape == grad.shape, "a moment of {:?} for a gradient of {:?}", moment.shape, grad.shape);
            ew(gpu, Ew {
                out: Dtype::Float32,
                ct: Ct::F32,
                shape: &moment.shape,
                inputs: &[(moment, Ct::F32), (grad, Ct::F32)],
                body: Body::Expr(if *squared {
                    "bitcast<f32>(mt[66]) * a + bitcast<f32>(mt[67]) * b * b"
                } else {
                    "bitcast<f32>(mt[66]) * a + bitcast<f32>(mt[67]) * b"
                }),
                scalar: 0,
                extra: &[beta.to_bits(), (1.0 - beta).to_bits()],
            })?
        }
        Prim::AdamUpdate { lr, eps, weight_decay, bias1, bias2 } => {
            let (p, m, v) = (x(0)?, x(1)?, x(2)?);
            ensure!(p.shape == m.shape && p.shape == v.shape, "moments of {:?} and {:?} for a parameter of {:?}", m.shape, v.shape, p.shape);
            ew(gpu, Ew {
                out: p.dtype,
                ct: Ct::F32,
                shape: &p.shape,
                inputs: &[(p, Ct::F32), (m, Ct::F32), (v, Ct::F32)],
                // lr, eps, lr · weight_decay, bias1, bias2
                body: Body::Expr(
                    "a - bitcast<f32>(mt[66]) * ((b / bitcast<f32>(mt[69])) / (sqrt(c / bitcast<f32>(mt[70])) + bitcast<f32>(mt[67]))) - bitcast<f32>(mt[68]) * a",
                ),
                scalar: 0,
                extra: &[lr.to_bits(), eps.to_bits(), (lr * weight_decay).to_bits(), bias1.to_bits(), bias2.to_bits()],
            })?
        }

        Prim::Softmax { axis } => softmax(gpu, x(0)?, *axis)?,
        Prim::Logsumexp { axes, keepdims } => logsumexp(gpu, x(0)?, axes, *keepdims)?,
        Prim::Sum { axes, keepdims } => reduce(gpu, x(0)?, axes.as_deref(), *keepdims, Reduce::Sum)?,
        Prim::Mean { axes, keepdims } => reduce(gpu, x(0)?, axes.as_deref(), *keepdims, Reduce::Mean)?,
        Prim::Max { axes, keepdims } => reduce(gpu, x(0)?, axes.as_deref(), *keepdims, Reduce::Max)?,
        Prim::Min { axes, keepdims } => reduce(gpu, x(0)?, axes.as_deref(), *keepdims, Reduce::Min)?,

        Prim::Transpose(axes) => transpose(x(0)?, axes)?,
        Prim::Reshape(shape) => reshape(gpu, x(0)?, shape)?,
        Prim::ExpandDims(axes) => expand_dims(x(0)?, axes)?,
        Prim::Squeeze(axes) => squeeze(x(0)?, axes)?,
        Prim::Slice { axis, start, length } => slice(x(0)?, *axis, *start, *length)?,
        Prim::Pad { axis, before, after } => pad(gpu, x(0)?, *axis, *before, *after)?,
        Prim::SumTo(shape) => sum_to(gpu, x(0)?, shape)?,
        Prim::BroadcastTo(to) => {
            let v = x(0)?;
            let shape = broadcast_shape(&v.shape, to)?;
            ensure!(&shape == to, "broadcast_to: {:?} does not broadcast to {to:?}", v.shape);
            copy_as(gpu, v, &shape)?
        }
        Prim::Concat { axis } => concat(gpu, ins, *axis)?,
        Prim::Stack { axis } => {
            let lifted: Vec<Val> = ins.iter().map(|v| expand_dims(v, &[*axis])).collect::<Result<_>>()?;
            let refs: Vec<&Val> = lifted.iter().collect();
            concat(gpu, &refs, *axis)?
        }
        Prim::Cast(to) => cast(gpu, x(0)?, *to)?,

        Prim::Matmul { ta, tb } => {
            let out = promote(x(0)?.dtype, x(1)?.dtype)?;
            narrow(gpu, matmul32(gpu, x(0)?, x(1)?, *ta, *tb)?, out)?
        }
        Prim::QuantizedMatmul { quantization, transpose: t } => {
            let (v, w, scales) = (x(0)?, x(1)?, x(2)?);
            let weight = dequantize(gpu, w, scales, ins.get(3).copied(), *quantization, Some(v.dtype))?;
            narrow(gpu, matmul32(gpu, v, &weight, false, *t)?, v.dtype)?
        }
        Prim::Dequantize { quantization, dtype } => {
            dequantize(gpu, x(0)?, x(1)?, ins.get(2).copied(), *quantization, *dtype)?
        }

        Prim::Take { axis } => take(gpu, x(0)?, x(1)?, *axis)?,
        Prim::TakeAlong { axis } => take_along(gpu, x(0)?, x(1)?, *axis)?,
        Prim::ScatterAdd { axis } => {
            ensure!(*axis == 0, "scatter_add along axis {axis} is not written (only 0)");
            scatter_add(gpu, x(0)?, x(1)?, x(2)?)?
        }
        Prim::ScatterAddAlong { axis } => scatter_add_along(gpu, x(0)?, x(1)?, x(2)?, *axis)?,
        Prim::CrossEntropyBackward => cross_entropy_backward(gpu, x(0)?, x(1)?, x(2)?)?,

        Prim::LayerNorm { eps } => layer_norm(gpu, x(0)?, x(1)?, ins.get(2).copied(), *eps)?,
        Prim::RmsNorm { eps } => rms_norm(gpu, x(0)?, x(1)?, *eps)?,
        Prim::Rope { theta, freqs, inverse } => rope(gpu, x(0)?, *theta, freqs.as_deref(), *inverse)?,
        Prim::Sdpa { scale, causal } => sdpa(gpu, ins, *scale, *causal)?,
        Prim::CrossEntropy => cross_entropy(gpu, x(0)?, x(1)?)?,

        Prim::SplitKey(which) => {
            let key = contiguous(gpu, x(0)?)?;
            ensure!(key.dtype == Dtype::Uint32 && key.size() == 2, "a key is two u32 words, not {key:?}");
            ew(gpu, Ew {
                out: Dtype::Uint32,
                ct: Ct::U32,
                shape: &[2],
                inputs: &[(&key, Ct::U32)],
                body: Body::Custom(
                    "    let r = philox(vec4<u32>(mt[66], 1u, 0u, 0u), vec2<u32>(in0[0], in0[1]));
    return select(r.x, r.y, i == 1u);
",
                ),
                scalar: 0,
                extra: &[*which as u32],
            })?
        }
        Prim::PartKey(n) => {
            let key = contiguous(gpu, x(0)?)?;
            ensure!(key.dtype == Dtype::Uint32 && key.size() == 2, "a key is two u32 words, not {key:?}");
            // A counter no split (`SplitKey`: second word 1) and no draw reaches.
            ew(gpu, Ew {
                out: Dtype::Uint32,
                ct: Ct::U32,
                shape: &[2],
                inputs: &[(&key, Ct::U32)],
                body: Body::Custom(
                    "    let r = philox(vec4<u32>(mt[66], 2u, 0u, 0u), vec2<u32>(in0[0], in0[1]));
    return select(r.x, r.y, i == 1u);
",
                ),
                scalar: 0,
                extra: &[*n],
            })?
        }
        Prim::Bernoulli { p } => draw(gpu, x(0)?, &x(1)?.shape, Dtype::Bool, Ct::U32,
            "    return u32(unit(r.x) < bitcast<f32>(mt[66]));\n", &[p.to_bits()])?,
        Prim::Normal { shape, loc, scale } => draw(gpu, x(0)?, shape, Dtype::Float32, Ct::F32,
            "    let u1 = (f32(r.x >> 8u) + 0.5) * 5.9604645e-08;
    let u2 = unit(r.y);
    return bitcast<f32>(mt[66]) + bitcast<f32>(mt[67]) * sqrt(-2.0 * log(u1)) * cos_f32(6.283185307179586 * u2);
", &[loc.to_bits(), scale.to_bits()])?,
        Prim::Uniform { shape, lower, upper } => draw(gpu, x(0)?, shape, Dtype::Float32, Ct::F32,
            "    let lower = bitcast<f32>(mt[66]);
    return lower + (bitcast<f32>(mt[67]) - lower) * unit(r.x);
", &[lower.to_bits(), upper.to_bits()])?,
    })
}

// --- dtypes and shapes ---

/// The dtype two operands meet in. Floats win over integers, f32 over the
/// halves, and two different halves meet in f32.
pub(super) fn promote(a: Dtype, b: Dtype) -> Result<Dtype> {
    use Dtype::*;
    if a == b {
        return Ok(a);
    }
    let rank = |d: Dtype| -> Result<u8> {
        Ok(match d {
            Bool => 0,
            Uint32 => 1,
            Int32 => 2,
            Float16 | Bfloat16 => 3,
            Float32 => 4,
            other => bail!("{other:?} is not a dtype the wgpu backend computes in"),
        })
    };
    let (ra, rb) = (rank(a)?, rank(b)?);
    Ok(if ra == rb {
        // Two different halves, or int32 against uint32: neither holds the other.
        if ra == 3 {
            Float32
        } else {
            Int32
        }
    } else if ra > rb {
        a
    } else {
        b
    })
}

pub(super) fn broadcast_shape(a: &[i32], b: &[i32]) -> Result<Vec<i32>> {
    let ndim = a.len().max(b.len());
    let mut out = Vec::with_capacity(ndim);
    for d in 0..ndim {
        let da = if d + a.len() >= ndim {
            a[d + a.len() - ndim]
        } else {
            1
        };
        let db = if d + b.len() >= ndim {
            b[d + b.len() - ndim]
        } else {
            1
        };
        out.push(if da == db || db == 1 {
            da
        } else if da == 1 {
            db
        } else {
            bail!("shapes {a:?} and {b:?} do not broadcast")
        });
    }
    Ok(out)
}

/// `v`'s strides as read against `shape` (which it broadcasts to): 0 along
/// an axis it does not have or has as 1.
fn broadcast_strides(v: &Val, shape: &[i32]) -> Result<Vec<usize>> {
    ensure!(
        v.shape.len() <= shape.len(),
        "{:?} does not broadcast to {shape:?}",
        v.shape
    );
    let lead = shape.len() - v.shape.len();
    (0..shape.len())
        .map(|d| {
            if d < lead {
                return Ok(0);
            }
            let j = d - lead;
            if v.shape[j] == shape[d] {
                Ok(v.strides[j])
            } else if v.shape[j] == 1 {
                Ok(0)
            } else {
                bail!("{:?} does not broadcast to {shape:?}", v.shape)
            }
        })
        .collect()
}

fn axis_of(axis: i32, ndim: usize) -> Result<usize> {
    let a = if axis < 0 { axis + ndim as i32 } else { axis };
    ensure!(
        a >= 0 && (a as usize) < ndim,
        "axis {axis} is out of range for {ndim} dimensions"
    );
    Ok(a as usize)
}

/// `(outer, axis, inner)`: the elements before `axis`, along it, after it.
fn split3(shape: &[i32], axis: usize) -> (usize, usize, usize) {
    let outer: usize = shape[..axis].iter().map(|&d| d as usize).product();
    let inner: usize = shape[axis + 1..].iter().map(|&d| d as usize).product();
    (outer, shape[axis] as usize, inner)
}

// --- allocation and copies ---

pub(super) fn alloc(gpu: &Arc<Gpu>, dtype: Dtype, shape: &[i32]) -> Result<Val> {
    let words = wgsl::words(dtype, numel(shape)).max(1);
    let slab = gpu.take((words * 4) as u64)?;
    Ok(Val::new(slab, dtype, shape.to_vec()))
}

fn zeros(gpu: &Arc<Gpu>, dtype: Dtype, shape: &[i32]) -> Result<Val> {
    Ct::of(dtype)?;
    let out = alloc(gpu, dtype, shape)?;
    gpu.clear(out.buffer(gpu)?);
    Ok(out)
}

/// The bits of `value` as `ct` sees them, for `meta`.
fn scalar_bits(value: f32, ct: Ct) -> u32 {
    match ct {
        Ct::F32 => value.to_bits(),
        Ct::I32 => (value as i32) as u32,
        Ct::U32 => value as u32,
    }
}

fn fill(gpu: &Arc<Gpu>, dtype: Dtype, shape: &[i32], value: f32) -> Result<Val> {
    let ct = Ct::of(dtype)?;
    ew(
        gpu,
        Ew {
            out: dtype,
            ct,
            shape,
            inputs: &[],
            body: Body::Expr("s"),
            scalar: scalar_bits(value, ct),
            extra: &[],
        },
    )
}

/// `x` in `dtype`, as a new contiguous value even when nothing changes.
fn cast_copy(gpu: &Arc<Gpu>, x: &Val, dtype: Dtype) -> Result<Val> {
    if dtype == Dtype::Bool {
        let ct = Ct::of(x.dtype)?;
        let expr = format!("u32(a != {})", ct.zero());
        return ew(
            gpu,
            Ew {
                out: dtype,
                ct: Ct::U32,
                shape: &x.shape,
                inputs: &[(x, ct)],
                body: Body::Expr(&expr),
                scalar: 0,
                extra: &[],
            },
        );
    }
    let ct = Ct::of(dtype)?;
    ew(
        gpu,
        Ew {
            out: dtype,
            ct,
            shape: &x.shape,
            inputs: &[(x, ct)],
            body: Body::Expr("a"),
            scalar: 0,
            extra: &[],
        },
    )
}

pub(super) fn cast(gpu: &Arc<Gpu>, x: &Val, dtype: Dtype) -> Result<Val> {
    if x.dtype == dtype {
        return Ok(x.clone());
    }
    cast_copy(gpu, x, dtype)
}

/// `x` as a contiguous value: itself when it is one.
pub(super) fn contiguous(gpu: &Arc<Gpu>, x: &Val) -> Result<Val> {
    if x.is_contiguous() {
        return Ok(x.clone());
    }
    cast_copy(gpu, x, x.dtype)
}

/// `x` read against `shape` (broadcast), written contiguous.
fn copy_as(gpu: &Arc<Gpu>, x: &Val, shape: &[i32]) -> Result<Val> {
    let ct = Ct::of(x.dtype)?;
    ew(
        gpu,
        Ew {
            out: x.dtype,
            ct,
            shape,
            inputs: &[(x, ct)],
            body: Body::Expr("a"),
            scalar: 0,
            extra: &[],
        },
    )
}

/// A 32-bit result in the dtype it is meant to be held in.
fn narrow(gpu: &Arc<Gpu>, x: Val, dtype: Dtype) -> Result<Val> {
    if x.dtype == dtype {
        return Ok(x);
    }
    cast_copy(gpu, &x, dtype)
}

// --- the elementwise family ---

struct Ew<'a> {
    out: Dtype,
    ct: Ct,
    shape: &'a [i32],
    inputs: &'a [(&'a Val, Ct)],
    body: Body<'a>,
    scalar: u32,
    extra: &'a [u32],
}

fn ew(gpu: &Arc<Gpu>, e: Ew) -> Result<Val> {
    ensure!(
        e.shape.len() <= MAX_NDIM,
        "a value of {} dimensions is more than the kernels index ({MAX_NDIM})",
        e.shape.len()
    );
    ensure!(
        e.inputs.len() <= MAX_INPUTS,
        "an elementwise kernel takes at most {MAX_INPUTS} inputs"
    );
    let n = numel(e.shape);
    let out = alloc(gpu, e.out, e.shape)?;
    if n == 0 {
        return Ok(out);
    }
    let mut meta = vec![0u32; META_WORDS];
    meta[META_N] = n as u32;
    meta[META_NDIM] = e.shape.len() as u32;
    meta[META_SCALAR] = e.scalar;
    for (d, &dim) in e.shape.iter().enumerate() {
        meta[META_SHAPE + d] = dim as u32;
    }
    let mut dtypes = Vec::with_capacity(e.inputs.len());
    for (k, (v, ct)) in e.inputs.iter().enumerate() {
        // A custom body may read an input by its own rule (a key, a
        // table): such an input need not broadcast to the output.
        let strides = match (broadcast_strides(v, e.shape), &e.body) {
            (Ok(strides), _) => strides,
            (Err(_), Body::Custom(_)) => vec![0; e.shape.len()],
            (Err(e), Body::Expr(_)) => return Err(e),
        };
        if v.shape == e.shape && v.is_contiguous() {
            meta[META_FLAGS] |= 1 << k;
        }
        for (d, s) in strides.iter().enumerate() {
            meta[meta_strides(k) + d] = *s as u32;
        }
        meta[meta_offset(k)] = v.offset as u32;
        dtypes.push((v.dtype, *ct));
    }
    ensure!(
        e.extra.len() <= META_WORDS - META_EXTRA,
        "too many extra numbers for a kernel"
    );
    for (i, x) in e.extra.iter().enumerate() {
        meta[META_EXTRA + i] = *x;
    }
    let body_text = match &e.body {
        Body::Expr(t) => format!("e:{t}"),
        Body::Custom(t) => format!("c:{t}"),
    };
    let name = format!(
        "ew|{:?}|{:?}/{:?}|{:016x}",
        dtypes,
        e.out,
        e.ct,
        hash_of(&body_text)
    );
    let kernel = gpu.kernel(&name, e.inputs.len(), || {
        wgsl::elementwise(&Elementwise {
            inputs: &dtypes,
            out: (e.out, e.ct),
            body: e.body,
        })
    })?;
    let buffers: Vec<&wgpu::Buffer> = e
        .inputs
        .iter()
        .map(|(v, _)| v.buffer(gpu))
        .collect::<Result<_>>()?;
    let threads = if wgsl::is_16bit(e.out) {
        n.div_ceil(2)
    } else {
        n
    };
    gpu.dispatch(
        &kernel,
        &buffers,
        out.buffer(gpu)?,
        &meta,
        Launch::Threads(threads),
    )?;
    Ok(out)
}

fn hash_of(text: &str) -> u64 {
    let mut h = DefaultHasher::new();
    text.hash(&mut h);
    h.finish()
}

fn binary(gpu: &Arc<Gpu>, expr: &str, a: &Val, b: &Val) -> Result<Val> {
    let out = promote(a.dtype, b.dtype)?;
    let ct = Ct::of(out)?;
    let shape = broadcast_shape(&a.shape, &b.shape)?;
    ew(
        gpu,
        Ew {
            out,
            ct,
            shape: &shape,
            inputs: &[(a, ct), (b, ct)],
            body: Body::Expr(expr),
            scalar: 0,
            extra: &[],
        },
    )
}

fn compare(gpu: &Arc<Gpu>, expr: &str, a: &Val, b: &Val) -> Result<Val> {
    let ct = Ct::of(promote(a.dtype, b.dtype)?)?;
    let shape = broadcast_shape(&a.shape, &b.shape)?;
    ew(
        gpu,
        Ew {
            out: Dtype::Bool,
            ct: Ct::U32,
            shape: &shape,
            inputs: &[(a, ct), (b, ct)],
            body: Body::Expr(expr),
            scalar: 0,
            extra: &[],
        },
    )
}

/// A number from the graph meets `x` in `x`'s dtype when that is half, and
/// in f32 otherwise (`Prim`'s rule for the scalar forms).
fn scalar_form(gpu: &Arc<Gpu>, expr: &str, x: &Val, c: f32) -> Result<Val> {
    let constant = if x.dtype.is_half() {
        x.dtype
    } else {
        Dtype::Float32
    };
    let out = promote(x.dtype, constant)?;
    let value = host::rounded_to(c, constant);
    ew(
        gpu,
        Ew {
            out,
            ct: Ct::F32,
            shape: &x.shape,
            inputs: &[(x, Ct::F32)],
            body: Body::Expr(expr),
            scalar: value.to_bits(),
            extra: &[],
        },
    )
}

/// A unary op that keeps its dtype; `exprs` for f32, i32 and u32, empty
/// where the op has no meaning.
fn same_dtype(gpu: &Arc<Gpu>, x: &Val, exprs: &[&str; 3]) -> Result<Val> {
    let ct = Ct::of(x.dtype)?;
    let expr = exprs[match ct {
        Ct::F32 => 0,
        Ct::I32 => 1,
        Ct::U32 => 2,
    }];
    ensure!(!expr.is_empty(), "that op has no meaning for {:?}", x.dtype);
    ew(
        gpu,
        Ew {
            out: x.dtype,
            ct,
            shape: &x.shape,
            inputs: &[(x, ct)],
            body: Body::Expr(expr),
            scalar: 0,
            extra: &[],
        },
    )
}

/// A function of a real number: an integer input comes out f32.
/// `gelu_mul_dx` with Gelu's rule's two constants as autodiff.rs makes
/// them, in f32 (`std::f32::consts::SQRT_2`, `1 / sqrt(2π)` computed in f32),
/// written as their bits so the kernel multiplies and divides by those.
fn gelu_mul_dx() -> String {
    let root2 = std::f32::consts::SQRT_2;
    let density = 1.0 / (2.0 * std::f32::consts::PI).sqrt();
    format!(
        "gelu_mul_dx(a, b, c, bitcast<f32>({}u), bitcast<f32>({}u), oz)",
        root2.to_bits(),
        density.to_bits()
    )
}

/// The fused gated units (`Prim::SiluMul`, `Prim::GeluMul` and their
/// gradients), f32 in and out. `oz` is a zero the compiler cannot see through (`kept_f32`): the
/// element count's top bit.
fn silu_mul(gpu: &Arc<Gpu>, call: &str, ins: &[&Val]) -> Result<Val> {
    ensure!(
        ins.iter().all(|v| v.dtype == Dtype::Float32),
        "the fused SwiGLU is f32's, and was given {:?}",
        ins.iter().map(|v| v.dtype).collect::<Vec<_>>()
    );
    let mut shape = ins[0].shape.clone();
    for v in &ins[1..] {
        shape = broadcast_shape(&shape, &v.shape)?;
    }
    let expr = call.replace("oz", &format!("(mt[{META_N}] >> 31u)"));
    let inputs: Vec<(&Val, Ct)> = ins.iter().map(|v| (*v, Ct::F32)).collect();
    ew(
        gpu,
        Ew {
            out: Dtype::Float32,
            ct: Ct::F32,
            shape: &shape,
            inputs: &inputs,
            body: Body::Expr(&expr),
            scalar: 0,
            extra: &[],
        },
    )
}

fn float_fn(gpu: &Arc<Gpu>, x: &Val, expr: &str) -> Result<Val> {
    let out = if Ct::of(x.dtype)? == Ct::F32 {
        x.dtype
    } else {
        Dtype::Float32
    };
    ew(
        gpu,
        Ew {
            out,
            ct: Ct::F32,
            shape: &x.shape,
            inputs: &[(x, Ct::F32)],
            body: Body::Expr(expr),
            scalar: 0,
            extra: &[],
        },
    )
}

// --- views ---

fn transpose(x: &Val, axes: &[i32]) -> Result<Val> {
    let ndim = x.ndim();
    ensure!(
        axes.len() == ndim,
        "transpose: {} axes for {ndim} dimensions",
        axes.len()
    );
    let perm: Vec<usize> = axes
        .iter()
        .map(|&a| axis_of(a, ndim))
        .collect::<Result<_>>()?;
    let mut seen = vec![false; ndim];
    for &p in &perm {
        ensure!(!seen[p], "transpose: axis {p} named twice in {axes:?}");
        seen[p] = true;
    }
    Ok(permuted(x, &perm))
}

fn permuted(x: &Val, perm: &[usize]) -> Val {
    let shape = perm.iter().map(|&p| x.shape[p]).collect();
    let strides = perm.iter().map(|&p| x.strides[p]).collect();
    x.view(shape, strides, x.offset)
}

fn reshape(gpu: &Arc<Gpu>, x: &Val, shape: &[i32]) -> Result<Val> {
    let mut target = kept(shape, &x.shape)?;
    let n = x.size();
    if let Some(hole) = target.iter().position(|&d| d == -1) {
        let known: usize = target
            .iter()
            .filter(|&&d| d != -1)
            .map(|&d| d as usize)
            .product();
        ensure!(
            known > 0 && n.is_multiple_of(known),
            "reshape: {:?} does not fit {n} values",
            shape
        );
        target[hole] = (n / known) as i32;
    }
    ensure!(
        numel(&target) == n,
        "reshape: {:?} ({} values) to {target:?} ({} values)",
        x.shape,
        n,
        numel(&target)
    );
    Ok(contiguous(gpu, x)?.with_shape(target))
}

fn expand_dims(x: &Val, axes: &[i32]) -> Result<Val> {
    let ndim = x.ndim() + axes.len();
    let mut positions: Vec<usize> = axes
        .iter()
        .map(|&a| axis_of(a, ndim))
        .collect::<Result<_>>()?;
    positions.sort_unstable();
    let mut shape = Vec::with_capacity(ndim);
    let mut strides = Vec::with_capacity(ndim);
    let mut j = 0;
    for d in 0..ndim {
        if positions.contains(&d) {
            shape.push(1);
            strides.push(0);
        } else {
            shape.push(x.shape[j]);
            strides.push(x.strides[j]);
            j += 1;
        }
    }
    Ok(x.view(shape, strides, x.offset))
}

fn squeeze(x: &Val, axes: &[i32]) -> Result<Val> {
    let drop: Vec<usize> = axes
        .iter()
        .map(|&a| axis_of(a, x.ndim()))
        .collect::<Result<_>>()?;
    let mut shape = Vec::new();
    let mut strides = Vec::new();
    for d in 0..x.ndim() {
        if drop.contains(&d) {
            ensure!(
                x.shape[d] == 1,
                "squeeze: axis {d} of {:?} is not 1",
                x.shape
            );
        } else {
            shape.push(x.shape[d]);
            strides.push(x.strides[d]);
        }
    }
    Ok(x.view(shape, strides, x.offset))
}

fn slice(x: &Val, axis: i32, start: i32, length: i32) -> Result<Val> {
    let axis = axis_of(axis, x.ndim())?;
    ensure!(
        start >= 0 && length >= 0 && start + length <= x.shape[axis],
        "slice: {start}..{} is outside axis {axis} of {:?}",
        start + length,
        x.shape
    );
    let mut shape = x.shape.clone();
    shape[axis] = length;
    Ok(x.view(
        shape,
        x.strides.clone(),
        x.offset + start as usize * x.strides[axis],
    ))
}

// --- gathers, pads, concats ---

fn pad(gpu: &Arc<Gpu>, x: &Val, axis: i32, before: i32, after: i32) -> Result<Val> {
    let axis = axis_of(axis, x.ndim())?;
    ensure!(before >= 0 && after >= 0, "pad: negative padding");
    let x = contiguous(gpu, x)?;
    let (_, len, inner) = split3(&x.shape, axis);
    let mut shape = x.shape.clone();
    shape[axis] += before + after;
    let ct = Ct::of(x.dtype)?;
    let body = format!(
        "    let inner = mt[66];
    let a_out = mt[67];
    let before = mt[68];
    let a_in = mt[69];
    let in_ = i % inner;
    let j = (i / inner) % a_out;
    let o = i / (inner * a_out);
    if (j < before || j >= before + a_in) {{ return {}; }}
    return load_a((o * a_in + (j - before)) * inner + in_);
",
        ct.zero()
    );
    ew(
        gpu,
        Ew {
            out: x.dtype,
            ct,
            shape: &shape,
            inputs: &[(&x, ct)],
            body: Body::Custom(&body),
            scalar: 0,
            extra: &[inner as u32, shape[axis] as u32, before as u32, len as u32],
        },
    )
}

fn concat(gpu: &Arc<Gpu>, ins: &[&Val], axis: i32) -> Result<Val> {
    ensure!(!ins.is_empty(), "concat of nothing");
    if ins.len() > MAX_INPUTS {
        let first = concat(gpu, &ins[..MAX_INPUTS], axis)?;
        let mut rest = vec![&first];
        rest.extend_from_slice(&ins[MAX_INPUTS..]);
        return concat(gpu, &rest, axis);
    }
    let ndim = ins[0].ndim();
    let axis = axis_of(axis, ndim)?;
    let mut dtype = ins[0].dtype;
    for v in ins {
        dtype = promote(dtype, v.dtype)?;
    }
    let parts: Vec<Val> = ins
        .iter()
        .map(|v| contiguous(gpu, &cast(gpu, v, dtype)?))
        .collect::<Result<_>>()?;
    let mut shape = parts[0].shape.clone();
    shape[axis] = 0;
    for p in &parts {
        ensure!(
            p.ndim() == ndim,
            "concat: {:?} against {:?}",
            p.shape,
            parts[0].shape
        );
        for d in 0..ndim {
            ensure!(
                d == axis || p.shape[d] == parts[0].shape[d],
                "concat: {:?} against {:?}",
                p.shape,
                parts[0].shape
            );
        }
        shape[axis] += p.shape[axis];
    }
    let (_, _, inner) = split3(&shape, axis);
    let ct = Ct::of(dtype)?;
    let mut extra = vec![inner as u32, shape[axis] as u32];
    let mut ends = Vec::new();
    let mut lens = Vec::new();
    let mut end = 0u32;
    for p in &parts {
        end += p.shape[axis] as u32;
        ends.push(end);
        lens.push(p.shape[axis] as u32);
    }
    extra.extend(&ends);
    extra.extend(&lens);
    let mut body = String::from(
        "    let inner = mt[66];
    let a_out = mt[67];
    let in_ = i % inner;
    let j = (i / inner) % a_out;
    let o = i / (inner * a_out);
",
    );
    for (k, name) in ["a", "b", "c", "d", "e", "f"]
        .iter()
        .enumerate()
        .take(parts.len())
    {
        let start = if k == 0 {
            "0u".to_string()
        } else {
            format!("mt[{}]", 68 + k - 1)
        };
        body += &format!(
            "    if (j < mt[{}]) {{ return load_{name}((o * mt[{}] + (j - {start})) * inner + in_); }}\n",
            68 + k,
            68 + MAX_INPUTS + k
        );
    }
    body += &format!("    return {};\n", ct.zero());
    let inputs: Vec<(&Val, Ct)> = parts.iter().map(|p| (p, ct)).collect();
    ew(
        gpu,
        Ew {
            out: dtype,
            ct,
            shape: &shape,
            inputs: &inputs,
            body: Body::Custom(&body),
            scalar: 0,
            extra: &extra,
        },
    )
}

fn take(gpu: &Arc<Gpu>, table: &Val, ids: &Val, axis: i32) -> Result<Val> {
    let axis = axis_of(axis, table.ndim())?;
    let table = contiguous(gpu, table)?;
    let ids = contiguous(gpu, &cast(gpu, ids, Dtype::Int32)?)?;
    let (_, len, inner) = split3(&table.shape, axis);
    let mut shape = table.shape[..axis].to_vec();
    shape.extend_from_slice(&ids.shape);
    shape.extend_from_slice(&table.shape[axis + 1..]);
    let ct = Ct::of(table.dtype)?;
    let body = "    let inner = mt[66];
    let n_ids = mt[67];
    let axis_len = mt[68];
    let in_ = i % inner;
    let j = (i / inner) % n_ids;
    let o = i / (inner * n_ids);
    var id = load_b(j);
    if (id < 0) { id = id + i32(axis_len); }
    return load_a((o * axis_len + u32(id)) * inner + in_);
";
    ew(
        gpu,
        Ew {
            out: table.dtype,
            ct,
            shape: &shape,
            inputs: &[(&table, ct), (&ids, Ct::I32)],
            body: Body::Custom(body),
            scalar: 0,
            extra: &[inner as u32, ids.size().max(1) as u32, len as u32],
        },
    )
}

fn take_along(gpu: &Arc<Gpu>, x: &Val, ids: &Val, axis: i32) -> Result<Val> {
    let ndim = x.ndim();
    ensure!(
        ids.ndim() == ndim,
        "take_along: ids of {} dimensions against {ndim}",
        ids.ndim()
    );
    let axis = axis_of(axis, ndim)?;
    let ids = cast(gpu, ids, Dtype::Int32)?;
    let mut shape = Vec::with_capacity(ndim);
    for d in 0..ndim {
        if d == axis {
            shape.push(ids.shape[d]);
        } else {
            ensure!(
                x.shape[d] == ids.shape[d] || x.shape[d] == 1 || ids.shape[d] == 1,
                "take_along: {:?} against ids {:?}",
                x.shape,
                ids.shape
            );
            shape.push(x.shape[d].max(ids.shape[d]));
        }
    }
    // `x` as if it had the output's extent along the axis: its stride
    // there is read directly by the kernel, by the id.
    let mut as_if = x.shape.clone();
    as_if[axis] = shape[axis];
    let x_view = x.view(as_if, x.strides.clone(), x.offset);
    let ct = Ct::of(x.dtype)?;
    let body = format!(
        "    var rem = i;
    var off = mt[{}];
    var id_off = mt[{}];
    let ndim = mt[1];
    let axis = mt[66];
    let axis_len = mt[67];
    for (var d = ndim; d > 0u; d = d - 1u) {{
        let dim = mt[4u + d - 1u];
        let c = rem % dim;
        rem = rem / dim;
        id_off = id_off + c * mt[{}u + d - 1u];
        if (d - 1u != axis) {{ off = off + c * mt[{}u + d - 1u]; }}
    }}
    var id = load_b(id_off);
    if (id < 0) {{ id = id + i32(axis_len); }}
    off = off + u32(id) * mt[{}u + axis];
    return load_a(off);
",
        meta_offset(0),
        meta_offset(1),
        meta_strides(1),
        meta_strides(0),
        meta_strides(0)
    );
    ew(
        gpu,
        Ew {
            out: x.dtype,
            ct,
            shape: &shape,
            inputs: &[(&x_view, ct), (&ids, Ct::I32)],
            body: Body::Custom(&body),
            scalar: 0,
            extra: &[axis as u32, x.shape[axis] as u32],
        },
    )
}

/// A copy of `x` in its compute type's own 32-bit dtype, to be added into.
fn writable32(gpu: &Arc<Gpu>, x: &Val) -> Result<Val> {
    let ct = Ct::of(x.dtype)?;
    if x.dtype == ct.dtype() {
        copy_as(gpu, x, &x.shape)
    } else {
        cast_copy(gpu, x, ct.dtype())
    }
}

fn scatter_add(gpu: &Arc<Gpu>, table: &Val, ids: &Val, g: &Val) -> Result<Val> {
    ensure!(table.ndim() >= 1, "scatter_add into a scalar");
    let out = writable32(gpu, table)?;
    let ids = contiguous(gpu, &cast(gpu, ids, Dtype::Int32)?)?;
    let g = contiguous(gpu, g)?;
    let (_, rows, inner) = split3(&table.shape, 0);
    ensure!(
        g.size() == ids.size() * inner,
        "scatter_add: {} updates for {} ids of {inner}",
        g.size(),
        ids.size()
    );
    let name = format!("scatter_add|{:?}|{:?}", out.dtype, g.dtype);
    let kernel = gpu.kernel(&name, 2, || wgsl::scatter_add(out.dtype, g.dtype))?;
    if inner > 0 && ids.size() > 0 {
        gpu.dispatch(
            &kernel,
            &[ids.buffer(gpu)?, g.buffer(gpu)?],
            out.buffer(gpu)?,
            &[inner as u32, ids.size() as u32, rows as u32],
            Launch::Threads(inner),
        )?;
    }
    narrow(gpu, out, table.dtype)
}

fn scatter_add_along(gpu: &Arc<Gpu>, x: &Val, ids: &Val, g: &Val, axis: i32) -> Result<Val> {
    let axis = axis_of(axis, x.ndim())?;
    ensure!(
        ids.shape == g.shape,
        "scatter_add_along: ids {:?} against updates {:?}",
        ids.shape,
        g.shape
    );
    ensure!(
        ids.ndim() == x.ndim(),
        "scatter_add_along: ids of {} dimensions against {}",
        ids.ndim(),
        x.ndim()
    );
    for d in 0..x.ndim() {
        ensure!(
            d == axis || ids.shape[d] == x.shape[d],
            "scatter_add_along: ids {:?} against {:?}",
            ids.shape,
            x.shape
        );
    }
    let out = writable32(gpu, x)?;
    let ids = contiguous(gpu, &cast(gpu, ids, Dtype::Int32)?)?;
    let g = contiguous(gpu, g)?;
    let (outer, len, inner) = split3(&x.shape, axis);
    let t_len = ids.shape[axis] as usize;
    let name = format!("scatter_add_along|{:?}|{:?}", out.dtype, g.dtype);
    let kernel = gpu.kernel(&name, 2, || wgsl::scatter_add_along(out.dtype, g.dtype))?;
    if outer * inner > 0 && t_len > 0 {
        gpu.dispatch(
            &kernel,
            &[ids.buffer(gpu)?, g.buffer(gpu)?],
            out.buffer(gpu)?,
            &[outer as u32, inner as u32, len as u32, t_len as u32],
            Launch::Threads(outer * inner),
        )?;
    }
    narrow(gpu, out, x.dtype)
}

// --- rows ---

/// `axes` as sorted, distinct, non-negative positions.
fn axes_of(axes: &[i32], ndim: usize) -> Result<Vec<usize>> {
    let mut out: Vec<usize> = axes
        .iter()
        .map(|&a| axis_of(a, ndim))
        .collect::<Result<_>>()?;
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// `x` with `reduced` moved to the end, contiguous, with the row count
/// and row length that leaves.
fn rows_last(gpu: &Arc<Gpu>, x: &Val, reduced: &[usize]) -> Result<(Val, usize, usize)> {
    let ndim = x.ndim();
    let kept_axes: Vec<usize> = (0..ndim).filter(|d| !reduced.contains(d)).collect();
    let perm: Vec<usize> = kept_axes.iter().chain(reduced.iter()).copied().collect();
    let moved = if perm.iter().enumerate().all(|(i, &p)| i == p) {
        x.clone()
    } else {
        permuted(x, &perm)
    };
    let moved = contiguous(gpu, &moved)?;
    let rows: usize = kept_axes.iter().map(|&d| x.shape[d] as usize).product();
    let r: usize = reduced.iter().map(|&d| x.shape[d] as usize).product();
    Ok((moved, rows, r))
}

fn reduced_shape(shape: &[i32], reduced: &[usize], keepdims: bool) -> Vec<i32> {
    shape
        .iter()
        .enumerate()
        .filter_map(|(d, &dim)| {
            if reduced.contains(&d) {
                keepdims.then_some(1)
            } else {
                Some(dim)
            }
        })
        .collect()
}

fn reduce(
    gpu: &Arc<Gpu>,
    x: &Val,
    axes: Option<&[i32]>,
    keepdims: bool,
    kind: Reduce,
) -> Result<Val> {
    let ndim = x.ndim();
    let reduced: Vec<usize> = match axes {
        None => (0..ndim).collect(),
        Some(a) => axes_of(a, ndim)?,
    };
    let in_ct = Ct::of(x.dtype)?;
    let ct = match kind {
        Reduce::Mean => Ct::F32,
        Reduce::Sum if x.dtype == Dtype::Bool => Ct::I32,
        _ => in_ct,
    };
    // The leading axes of a contiguous tensor reduce down the columns in
    // place; anything else is arranged rows-last first (a copy when the
    // reduced axes are not already last).
    let leading = x.is_contiguous()
        && reduced.len() < ndim
        && reduced.iter().enumerate().all(|(i, &d)| i == d);
    let (moved, rows, r) = if leading {
        let r: usize = reduced.iter().map(|&d| x.shape[d] as usize).product();
        (x.clone(), x.size() / r.max(1), r)
    } else {
        rows_last(gpu, x, &reduced)?
    };
    let out_dtype = match kind {
        Reduce::Mean => {
            if x.dtype.is_half() {
                x.dtype
            } else {
                Dtype::Float32
            }
        }
        _ if x.dtype == Dtype::Bool => Dtype::Int32,
        _ => x.dtype,
    };
    let out32 = alloc(gpu, ct.dtype(), &[rows as i32])?;
    if leading && rows > 0 && r > 0 {
        reduce_columns(gpu, &moved, rows, r, kind, ct, &out32)?;
    } else if rows > 0 && r > 0 {
        // A few very long rows are split across workgroups first, whose
        // partials the workgroup kernel below finishes.
        let parts = if r >= 1 << 16 && rows < 64 {
            (256 / rows).min(r / 4096).max(1)
        } else {
            1
        };
        let (moved, r, total) = if parts > 1 {
            let first = if kind == Reduce::Mean { Reduce::Sum } else { kind };
            let name = format!("reduce|long|{first:?}|{:?}|{:?}", moved.dtype, ct);
            let kernel = gpu.kernel(&name, 1, || wgsl::reduce_long(first, moved.dtype, ct))?;
            let partial = alloc(gpu, ct.dtype(), &[(rows * parts) as i32])?;
            gpu.dispatch(
                &kernel,
                &[moved.buffer(gpu)?],
                partial.buffer(gpu)?,
                &[rows as u32, r as u32, parts as u32],
                Launch::Groups(rows * parts),
            )?;
            (partial, parts, r)
        } else {
            (moved, r, r)
        };
        // Short rows by the thread, long ones by the workgroup: a sum over
        // the batch axis of an embedding's gradient is 136M rows of 2.
        let by_thread = r <= 64 && rows >= 1024;
        let name = format!(
            "reduce|{}{kind:?}|{:?}|{:?}",
            if by_thread { "thread|" } else { "" },
            moved.dtype,
            ct
        );
        let kernel = gpu.kernel(&name, 1, || {
            if by_thread {
                wgsl::reduce_by_thread(kind, moved.dtype, ct)
            } else {
                wgsl::reduce(kind, moved.dtype, ct)
            }
        })?;
        let launch = if by_thread {
            Launch::Threads(rows)
        } else {
            Launch::Groups(rows)
        };
        gpu.dispatch(
            &kernel,
            &[moved.buffer(gpu)?],
            out32.buffer(gpu)?,
            &[rows as u32, r as u32, total as u32],
            launch,
        )?;
    } else if rows > 0 {
        gpu.clear(out32.buffer(gpu)?);
    }
    let shaped = out32.with_shape(reduced_shape(&x.shape, &reduced, keepdims));
    narrow(gpu, shaped, out_dtype)
}

/// `out[c] = reduce(x[.., c])` over the leading `r` rows of a contiguous
/// `[r, cols]` (`wgsl::reduce_columns`): enough workgroups to fill the
/// device by splitting the rows into chunks, whose partials a second pass
/// of the same kernel reduces. A mean sums first and divides once.
fn reduce_columns(
    gpu: &Arc<Gpu>,
    x: &Val,
    cols: usize,
    r: usize,
    kind: Reduce,
    ct: Ct,
    out: &Val,
) -> Result<()> {
    let blocks = cols.div_ceil(256);
    let chunks = (48usize).div_ceil(blocks).clamp(1, r.min(64));
    let pass = |input: &Val, kind: Reduce, rows: usize, chunks: usize, out: &Val| -> Result<()> {
        let name = format!("reduce|columns|{kind:?}|{:?}|{:?}", input.dtype, ct);
        let kernel = gpu.kernel(&name, 1, || wgsl::reduce_columns(kind, input.dtype, ct))?;
        gpu.dispatch(
            &kernel,
            &[input.buffer(gpu)?],
            out.buffer(gpu)?,
            &[cols as u32, rows as u32, chunks as u32, r as u32],
            Launch::Groups(blocks * chunks),
        )
    };
    if chunks == 1 {
        return pass(x, kind, r, 1, out);
    }
    let first = if kind == Reduce::Mean { Reduce::Sum } else { kind };
    let partial = alloc(gpu, ct.dtype(), &[(chunks * cols) as i32])?;
    pass(x, first, r, chunks, &partial)?;
    pass(&partial, kind, chunks, 1, out)
}

fn logsumexp(gpu: &Arc<Gpu>, x: &Val, axes: &[i32], keepdims: bool) -> Result<Val> {
    ensure!(Ct::of(x.dtype)? == Ct::F32, "logsumexp of {:?}", x.dtype);
    let reduced = axes_of(axes, x.ndim())?;
    let (moved, rows, r) = rows_last(gpu, x, &reduced)?;
    let out32 = alloc(gpu, Dtype::Float32, &[rows as i32])?;
    if rows > 0 && r > 0 {
        let name = format!("logsumexp|{:?}", x.dtype);
        let kernel = gpu.kernel(&name, 1, || wgsl::logsumexp(x.dtype))?;
        gpu.dispatch(
            &kernel,
            &[moved.buffer(gpu)?],
            out32.buffer(gpu)?,
            &[rows as u32, r as u32],
            Launch::Groups(rows),
        )?;
    }
    let shaped = out32.with_shape(reduced_shape(&x.shape, &reduced, keepdims));
    narrow(gpu, shaped, x.dtype)
}

/// Softmax along `axis`, computed in f32 and returned in `x`'s dtype,
/// contiguous.
fn softmax(gpu: &Arc<Gpu>, x: &Val, axis: i32) -> Result<Val> {
    ensure!(Ct::of(x.dtype)? == Ct::F32, "softmax of {:?}", x.dtype);
    let ndim = x.ndim();
    let axis = axis_of(axis, ndim)?;
    let (moved, rows, r) = rows_last(gpu, x, &[axis])?;
    let out32 = alloc(gpu, Dtype::Float32, &moved.shape)?;
    if rows > 0 && r > 0 {
        let name = format!("softmax|{:?}", x.dtype);
        let kernel = gpu.kernel(&name, 1, || wgsl::softmax(x.dtype))?;
        gpu.dispatch(
            &kernel,
            &[moved.buffer(gpu)?],
            out32.buffer(gpu)?,
            &[rows as u32, r as u32],
            Launch::Groups(rows),
        )?;
    }
    if axis == ndim - 1 {
        return narrow(gpu, out32, x.dtype);
    }
    // Back into x's order: the axis was moved last, so it comes back to
    // its place and the axes after it move up one; the copy that makes it
    // contiguous also narrows.
    let inverse: Vec<usize> = (0..ndim)
        .map(|d| {
            if d == axis {
                ndim - 1
            } else if d < axis {
                d
            } else {
                d - 1
            }
        })
        .collect();
    let back = permuted(&out32, &inverse);
    cast_copy(gpu, &back, x.dtype)
}

/// What a row advances a norm's gain (or bias) by: a gain of one row is
/// shared by every row, a gain of x's own shape is read row by row.
fn row_stride(what: &str, x: &Val, w: &Val, d: usize) -> Result<u32> {
    if w.size() == d {
        Ok(0)
    } else if w.size() == x.size() && broadcast_shape(&w.shape, &x.shape).is_ok() {
        Ok(d as u32)
    } else {
        bail!("{what}: a gain of {:?} for rows of {d}", w.shape)
    }
}

fn layer_norm(gpu: &Arc<Gpu>, x: &Val, w: &Val, bias: Option<&Val>, eps: f32) -> Result<Val> {
    ensure!(Ct::of(x.dtype)? == Ct::F32, "layer_norm of {:?}", x.dtype);
    let x = contiguous(gpu, x)?;
    let w = contiguous(gpu, w)?;
    let bias = bias.map(|b| contiguous(gpu, b)).transpose()?;
    let d = *x.shape.last().context("layer_norm of a scalar")? as usize;
    let w_row = row_stride("layer_norm", &x, &w, d)?;
    let b_row = match &bias {
        Some(b) => row_stride("layer_norm", &x, b, d)?,
        None => 0,
    };
    let rows = x.size() / d.max(1);
    let out32 = alloc(gpu, Dtype::Float32, &x.shape)?;
    if rows > 0 && d > 0 {
        let name = format!(
            "layer_norm|{:?}|{:?}|{:?}",
            x.dtype,
            w.dtype,
            bias.as_ref().map(|b| b.dtype)
        );
        let kernel = gpu.kernel(&name, if bias.is_some() { 3 } else { 2 }, || {
            wgsl::layer_norm(x.dtype, w.dtype, bias.as_ref().map(|b| b.dtype))
        })?;
        let mut inputs = vec![x.buffer(gpu)?, w.buffer(gpu)?];
        if let Some(b) = &bias {
            inputs.push(b.buffer(gpu)?);
        }
        gpu.dispatch(
            &kernel,
            &inputs,
            out32.buffer(gpu)?,
            &[rows as u32, d as u32, eps.to_bits(), w_row, b_row],
            Launch::Groups(rows),
        )?;
    }
    narrow(gpu, out32, x.dtype)
}

fn rms_norm(gpu: &Arc<Gpu>, x: &Val, w: &Val, eps: f32) -> Result<Val> {
    ensure!(Ct::of(x.dtype)? == Ct::F32, "rms_norm of {:?}", x.dtype);
    let x = contiguous(gpu, x)?;
    let w = contiguous(gpu, w)?;
    let d = *x.shape.last().context("rms_norm of a scalar")? as usize;
    let w_row = row_stride("rms_norm", &x, &w, d)?;
    let rows = x.size() / d.max(1);
    let out32 = alloc(gpu, Dtype::Float32, &x.shape)?;
    if rows > 0 && d > 0 {
        let name = format!("rms_norm|{:?}|{:?}", x.dtype, w.dtype);
        let kernel = gpu.kernel(&name, 2, || wgsl::rms_norm(x.dtype, w.dtype))?;
        gpu.dispatch(
            &kernel,
            &[x.buffer(gpu)?, w.buffer(gpu)?],
            out32.buffer(gpu)?,
            &[rows as u32, d as u32, eps.to_bits(), w_row],
            Launch::Groups(rows),
        )?;
    }
    narrow(gpu, out32, x.dtype)
}

fn cross_entropy(gpu: &Arc<Gpu>, logits: &Val, targets: &Val) -> Result<Val> {
    ensure!(
        Ct::of(logits.dtype)? == Ct::F32,
        "cross_entropy of {:?}",
        logits.dtype
    );
    let logits = contiguous(gpu, logits)?;
    let targets = contiguous(gpu, &cast(gpu, targets, Dtype::Int32)?)?;
    let v = *logits.shape.last().context("cross_entropy of a scalar")? as usize;
    let rows = logits.size() / v.max(1);
    ensure!(
        targets.size() == rows,
        "cross_entropy: {} targets for {rows} rows",
        targets.size()
    );
    let out32 = alloc(gpu, Dtype::Float32, &targets.shape)?;
    if rows > 0 && v > 0 {
        let name = format!("cross_entropy|{:?}", logits.dtype);
        let kernel = gpu.kernel(&name, 2, || wgsl::cross_entropy(logits.dtype))?;
        gpu.dispatch(
            &kernel,
            &[logits.buffer(gpu)?, targets.buffer(gpu)?],
            out32.buffer(gpu)?,
            &[rows as u32, v as u32],
            Launch::Groups(rows),
        )?;
    }
    narrow(gpu, out32, logits.dtype)
}

/// `g[row] · (softmax(logits)[row] − onehot(targets[row]))`, one workgroup
/// a row, the logits read three times (max, sum, write) and written once.
fn cross_entropy_backward(gpu: &Arc<Gpu>, logits: &Val, targets: &Val, g: &Val) -> Result<Val> {
    ensure!(
        Ct::of(logits.dtype)? == Ct::F32,
        "cross_entropy_backward of {:?}",
        logits.dtype
    );
    let logits = contiguous(gpu, logits)?;
    let targets = contiguous(gpu, &cast(gpu, targets, Dtype::Int32)?)?;
    let g = contiguous(gpu, &cast(gpu, g, Dtype::Float32)?)?;
    let v = *logits.shape.last().context("cross_entropy_backward of a scalar")? as usize;
    let rows = logits.size() / v.max(1);
    ensure!(
        targets.size() == rows && g.size() == rows,
        "cross_entropy_backward: {} targets and {} gradients for {rows} rows",
        targets.size(),
        g.size()
    );
    let out = alloc(gpu, logits.dtype, &logits.shape)?;
    if rows > 0 && v > 0 {
        let name = format!("cross_entropy_backward|{:?}", logits.dtype);
        let kernel = gpu.kernel(&name, 3, || wgsl::cross_entropy_backward(logits.dtype))?;
        gpu.dispatch(
            &kernel,
            &[logits.buffer(gpu)?, targets.buffer(gpu)?, g.buffer(gpu)?],
            out.buffer(gpu)?,
            &[rows as u32, v as u32],
            Launch::Groups(rows),
        )?;
    }
    Ok(out)
}

// --- matmul and what is built on it ---

/// `a @ b` in f32, over broadcast batch axes.
/// `v` as the contiguous array it is a transpose of, when it is one: the
/// same buffer under the shape with the last two axes swapped.
fn as_transposed(v: &Val) -> Option<Val> {
    let n = v.ndim();
    if n < 2 || v.offset != 0 || v.is_contiguous() {
        return None;
    }
    let mut shape = v.shape.clone();
    shape.swap(n - 1, n - 2);
    let strides = contiguous_strides(&shape);
    let mut expected = strides.clone();
    expected.swap(n - 1, n - 2);
    (expected == v.strides).then(|| v.view(shape, strides, 0))
}

/// The per-line scales the matrix-core GEMM stages its operands by
/// (`wgsl::line_scales`): one f32 per line per batch entry, for `lines`
/// lines of `len` elements starting at each of `offsets`.
fn line_scales(
    gpu: &Arc<Gpu>,
    v: &Val,
    lines: i32,
    len: i32,
    contiguous: bool,
    offsets: &[u32],
) -> Result<Val> {
    let batch = offsets.len();
    let out = alloc(gpu, Dtype::Float32, &[(lines as usize * batch) as i32])?;
    let name = format!("line_scales|{:?}|{}", v.dtype, contiguous as u8);
    let kernel = gpu.kernel(&name, 1, || wgsl::line_scales(v.dtype, contiguous))?;
    let mut meta = vec![lines as u32, len as u32, batch as u32, 0];
    meta.extend_from_slice(offsets);
    let launch = if contiguous {
        Launch::Groups(lines as usize * batch)
    } else {
        Launch::Groups((lines as usize).div_ceil(16) * batch)
    };
    gpu.dispatch(&kernel, &[v.buffer(gpu)?], out.buffer(gpu)?, &meta, launch)?;
    Ok(out)
}

/// Whether a GEMM of this size runs on the 128 × 128 register-tiled kernel
/// rather than the 64 × 64 one: when it fills enough tiles to occupy the
/// device, or when neither side of C is smaller than the small kernel's
/// tile. Measured on RADV (docs/wgpu.md, 2026-12-06), the tiled kernel is
/// about twice as fast even at three tiles (384 × 896 × 128) and at a
/// long K over few tiles (384 × 151936 × 896, the gradient through a tied
/// head: 190 → 95 ms); the 64 × 64 one wins only where a side is a few
/// rows (32, or a LoRA rank of 8), by tenths of a millisecond.
/// `TOROBI_WGPU_GEMM=tiled|basic` forces one (for measuring).
fn gemm_tiles(m: i32, n: i32, batch: usize) -> bool {
    static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    match FORCED.get_or_init(|| match std::env::var("TOROBI_WGPU_GEMM").ok().as_deref() {
        Some("tiled") => Some(true),
        Some("basic") => Some(false),
        _ => None,
    }) {
        Some(forced) => *forced,
        None => {
            (m >= 64 && n >= 64)
                || (m as usize).div_ceil(128) * (n as usize).div_ceil(128) * batch >= 24
        }
    }
}

/// Whether a GEMM of these operand dtypes goes to the matrix cores, whose
/// operands are f16: yes for half-precision operands, which lose nothing
/// (bf16 has 8 bits of mantissa to f16's 11; its range past 65504 is not
/// one a weight or an activation reaches), no for f32 unless
/// `TOROBI_WGPU_GEMM=coop` asks for it, since the rounding of the operands
/// is then visible (docs/wgpu.md Phase 5 measures how much).
fn gemm_on_matrix_cores(a: Dtype, b: Dtype) -> bool {
    static FORCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let half = |d: Dtype| matches!(d, Dtype::Bfloat16 | Dtype::Float16);
    (half(a) && half(b))
        || *FORCED.get_or_init(|| std::env::var("TOROBI_WGPU_GEMM").ok().as_deref() == Some("coop"))
}

/// How many parts the tiled GEMMs (`matmul_tiled`, `matmul_coop`) split K
/// into: one unless K is long,
/// then enough that no part sums more than 4096 of it
/// (`TOROBI_WGPU_SPLIT_K` sets the length for measuring; 0 turns it off).
/// The parts' Cs are summed by the column reduce. One chain over a long K
/// rounds in proportion to its length, and a long K over few tiles leaves
/// most of the device idle: the gradient through Qwen's tied head
/// (K = 151936) was 20 times further from f64 than numpy's BLAS, and is
/// now a little nearer than it; 4096 was the fastest length measured, 2048 splitting
/// ModernBERT's K = 2304 for nothing (docs/wgpu.md, 2026-12-06). On the
/// matrix cores the same split halves a K = 151936 product's error.
fn split_k(k: usize, batch: usize) -> usize {
    static CHUNK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let chunk = *CHUNK.get_or_init(|| {
        std::env::var("TOROBI_WGPU_SPLIT_K")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4096)
    });
    if chunk == 0 || k <= chunk {
        return 1;
    }
    k.div_ceil(chunk).min(65535 / batch.max(1)).max(1)
}

/// How many parts of K a GEMM on the 64 × 64 kernel needs to fill the
/// device: the thin products of a LoRA (`[1024, 896] @ [896, 8]` and its
/// gradients) make 14 to 16 tiles, each summing all of K alone, and ran
/// at a fiftieth of the device's rate. Parts of at least 64 k, until
/// there are about 192 workgroups (12 compute units, 16 each).
fn fill_parts(k: usize, m: i32, n: i32, batch: usize) -> usize {
    let tiles = (m as usize).div_ceil(64) * (n as usize).div_ceil(64) * batch;
    if tiles == 0 {
        return 1;
    }
    192usize.div_ceil(tiles).min(k / 64).min(65535 / batch.max(1)).max(1)
}

fn matmul32(gpu: &Arc<Gpu>, a: &Val, b: &Val, ta: bool, tb: bool) -> Result<Val> {
    ensure!(
        a.ndim() >= 2 && b.ndim() >= 2,
        "matmul of {:?} and {:?}",
        a.shape,
        b.shape
    );
    ensure!(
        Ct::of(a.dtype)? == Ct::F32 && Ct::of(b.dtype)? == Ct::F32,
        "matmul of {:?} and {:?}",
        a.dtype,
        b.dtype
    );
    let (an, bn) = (a.ndim(), b.ndim());
    let (m, k) = if ta {
        (a.shape[an - 1], a.shape[an - 2])
    } else {
        (a.shape[an - 2], a.shape[an - 1])
    };
    let (k2, n) = if tb {
        (b.shape[bn - 1], b.shape[bn - 2])
    } else {
        (b.shape[bn - 2], b.shape[bn - 1])
    };
    ensure!(
        k == k2,
        "matmul: {:?}{} @ {:?}{}",
        a.shape,
        if ta { "ᵀ" } else { "" },
        b.shape,
        if tb { "ᵀ" } else { "" }
    );
    // A batch of rows against one weight is one GEMM over all the rows:
    // `[B, M, K] @ [K, N]` as `[B·M, K] @ [K, N]`, which fills tiles that
    // M alone would leave short and dispatches once rather than B times.
    if bn == 2 && an > 2 && !ta && a.is_contiguous() {
        let rows: i32 = a.shape[..an - 1].iter().product();
        let folded = a.view(vec![rows, k], contiguous_strides(&[rows, k]), a.offset);
        let out = matmul32(gpu, &folded, b, false, tb)?;
        let mut shape = a.shape[..an - 1].to_vec();
        shape.push(n);
        return Ok(out.view(shape.clone(), contiguous_strides(&shape), 0));
    }
    let a_batch = &a.shape[..an - 2];
    let b_batch = &b.shape[..bn - 2];
    let out_batch = broadcast_shape(a_batch, b_batch)?;
    let batch = numel(&out_batch);
    ensure!(
        batch <= 65535,
        "matmul over {batch} batch entries is more than one dispatch takes"
    );
    // A transposed view is read as the transpose flag rather than copied:
    // the kernel reads either layout, and a 0.5 GB embedding read through
    // `lm_head = h @ Wᵀ` would otherwise be copied once per forward.
    let (ac, ta) = match as_transposed(a) {
        Some(t) => (t, !ta),
        None => (contiguous(gpu, a)?, ta),
    };
    let (bc, tb) = match as_transposed(b) {
        Some(t) => (t, !tb),
        None => (contiguous(gpu, b)?, tb),
    };
    let a_mat = (a.shape[an - 2] * a.shape[an - 1]) as usize;
    let b_mat = (b.shape[bn - 2] * b.shape[bn - 1]) as usize;
    let mut meta = vec![
        m as u32,
        n as u32,
        k as u32,
        ta as u32,
        tb as u32,
        batch as u32,
    ];
    let offsets = |own: &[i32], mat: usize| -> Vec<u32> {
        let strides = contiguous_strides(own);
        (0..batch)
            .map(|bi| {
                let mut rem = bi;
                let mut off = 0usize;
                for d in (0..out_batch.len()).rev() {
                    let c = rem % out_batch[d] as usize;
                    rem /= out_batch[d] as usize;
                    let lead = out_batch.len() - own.len();
                    if d >= lead && own[d - lead] != 1 {
                        off += c * strides[d - lead];
                    }
                }
                (off * mat) as u32
            })
            .collect()
    };
    meta.extend(offsets(a_batch, a_mat));
    meta.extend(offsets(b_batch, b_mat));
    let mut shape = out_batch.clone();
    shape.push(m);
    shape.push(n);
    let tiles = gemm_tiles(m, n, batch);
    let coop = tiles && gpu.coop && gemm_on_matrix_cores(a.dtype, b.dtype);
    let parts = if tiles {
        split_k(k as usize, batch)
    } else {
        split_k(k as usize, batch).max(fill_parts(k as usize, m, n, batch))
    };
    // The chunk of K each part sums, which the kernels read after the
    // offsets: all of K when there is one part. A multiple of their slab,
    // 16 or (matrix cores) 32.
    let chunk = (k as usize).div_ceil(parts).next_multiple_of(if coop { 32 } else { 16 });
    let parts = (k as usize).div_ceil(chunk);
    meta.push(if parts > 1 { chunk as u32 } else { k as u32 });
    if batch == 0 || m == 0 || n == 0 {
        return alloc(gpu, Dtype::Float32, &shape);
    }
    if k == 0 {
        let out = alloc(gpu, Dtype::Float32, &shape)?;
        gpu.clear(out.buffer(gpu)?);
        return Ok(out);
    }
    // Each part's C to its own slice of `[parts, ...shape]`, summed by the
    // column reduce; one part writes the output itself.
    let mut out_shape = shape.clone();
    if parts > 1 {
        out_shape.insert(0, parts as i32);
    }
    if !tiles {
        let out = alloc(gpu, Dtype::Float32, &out_shape)?;
        let name = format!("matmul|{:?}|{:?}", a.dtype, b.dtype);
        let kernel = gpu.kernel(&name, 2, || wgsl::matmul(a.dtype, b.dtype))?;
        let groups = Launch::Grid(
            (n as u32).div_ceil(64),
            (m as u32).div_ceil(64),
            (batch * parts) as u32,
        );
        gpu.dispatch(
            &kernel,
            &[ac.buffer(gpu)?, bc.buffer(gpu)?],
            out.buffer(gpu)?,
            &meta,
            groups,
        )?;
        if parts > 1 {
            return reduce(gpu, &out, Some(&[0]), false, Reduce::Sum);
        }
        return Ok(out);
    }
    let out = alloc(gpu, Dtype::Float32, &out_shape)?;
    let groups = Launch::Grid(
        (n as u32).div_ceil(128),
        (m as u32).div_ceil(128),
        (batch * parts) as u32,
    );
    if coop {
        let name = format!(
            "matmul|coop|{:?}|{:?}|{}{}",
            a.dtype, b.dtype, ta as u8, tb as u8
        );
        let kernel = gpu.kernel(&name, 4, || wgsl::matmul_coop(a.dtype, b.dtype, ta, tb))?;
        // A row of A is contiguous unless A is read transposed; a
        // column of B is contiguous only if B is.
        let sa = line_scales(gpu, &ac, m, k, !ta, &meta[6..6 + batch])?;
        let sb = line_scales(gpu, &bc, n, k, tb, &meta[6 + batch..6 + 2 * batch])?;
        gpu.dispatch(
            &kernel,
            &[ac.buffer(gpu)?, bc.buffer(gpu)?, sa.buffer(gpu)?, sb.buffer(gpu)?],
            out.buffer(gpu)?,
            &meta,
            groups,
        )?;
    } else {
        let name = format!(
            "matmul|tiled|{:?}|{:?}|{}{}",
            a.dtype, b.dtype, ta as u8, tb as u8
        );
        let kernel = gpu.kernel(&name, 2, || wgsl::matmul_tiled(a.dtype, b.dtype, ta, tb))?;
        gpu.dispatch(
            &kernel,
            &[ac.buffer(gpu)?, bc.buffer(gpu)?],
            out.buffer(gpu)?,
            &meta,
            groups,
        )?;
    }
    if parts > 1 {
        return reduce(gpu, &out, Some(&[0]), false, Reduce::Sum);
    }
    Ok(out)
}

fn dequantize(
    gpu: &Arc<Gpu>,
    w: &Val,
    scales: &Val,
    biases: Option<&Val>,
    quantization: Quantization,
    dtype: Option<Dtype>,
) -> Result<Val> {
    ensure!(
        w.dtype == Dtype::Uint32,
        "a packed weight is u32, not {:?}",
        w.dtype
    );
    let w = contiguous(gpu, w)?;
    let scales = contiguous(gpu, scales)?;
    let biases = biases.map(|b| contiguous(gpu, b)).transpose()?;
    let out_dtype = dtype.unwrap_or(scales.dtype);
    let ct = Ct::of(out_dtype)?;
    ensure!(ct == Ct::F32, "dequantize to {out_dtype:?}");
    let (bits, gs) = (quantization.bits as usize, quantization.group_size as usize);
    let words_per_row = *w.shape.last().context("a packed weight has a last axis")? as usize;
    let k = words_per_row * 32 / bits;
    let rows = w.size() / words_per_row.max(1);
    let groups = k / gs;
    ensure!(
        scales.size() == rows * groups,
        "dequantize: {} scales for {rows} rows of {groups} groups",
        scales.size()
    );
    let mut shape = w.shape.clone();
    *shape.last_mut().unwrap() = k as i32;
    let body = format!(
        "    let k_cols = mt[66];
    let bits = mt[67];
    let gs = mt[68];
    let words_per_row = mt[69];
    let groups_per_row = mt[70];
    let r = i / k_cols;
    let k = i % k_cols;
    let bit = k * bits;
    let w0 = r * words_per_row + bit / 32u;
    let sh = bit % 32u;
    var q = in0[w0] >> sh;
    if (sh + bits > 32u) {{ q = q | (in0[w0 + 1u] << (32u - sh)); }}
    q = q & ((1u << bits) - 1u);
    let g = r * groups_per_row + k / gs;
    return f32(q) * load_b(g) + {};
",
        if biases.is_some() { "load_c(g)" } else { "0.0" }
    );
    let mut inputs: Vec<(&Val, Ct)> = vec![(&w, Ct::U32), (&scales, Ct::F32)];
    if let Some(b) = &biases {
        inputs.push((b, Ct::F32));
    }
    ew(
        gpu,
        Ew {
            out: out_dtype,
            ct,
            shape: &shape,
            inputs: &inputs,
            body: Body::Custom(&body),
            scalar: 0,
            extra: &[
                k as u32,
                bits as u32,
                gs as u32,
                words_per_row as u32,
                groups as u32,
            ],
        },
    )
}

fn rope(gpu: &Arc<Gpu>, x: &Val, theta: f32, freqs: Option<&[f32]>, inverse: bool) -> Result<Val> {
    ensure!(Ct::of(x.dtype)? == Ct::F32, "rope of {:?}", x.dtype);
    let rank = x.ndim();
    ensure!(rank >= 2, "rope wants positions and a width");
    let (positions, width) = (x.shape[rank - 2], x.shape[rank - 1]);
    ensure!(width % 2 == 0, "rope: an odd width {width}");
    let half = width / 2;
    // cos and sin of angle[p, i], interleaved, from the host: libm's sin
    // and cos, like MLX's, rather than the shader's.
    let mut table = Vec::with_capacity((positions * half * 2) as usize);
    for p in 0..positions {
        for i in 0..half {
            let angle = match freqs {
                Some(given) => {
                    ensure!(
                        given.len() == half as usize,
                        "rope: {} frequencies for {width} dimensions, which wants {half}",
                        given.len()
                    );
                    p as f32 * given[i as usize]
                }
                None => p as f32 / theta.powf(2.0 * i as f32 / width as f32),
            };
            table.push(angle.cos());
            table.push(angle.sin());
        }
    }
    let table = super::from_f32s(gpu, Dtype::Float32, &[positions * half * 2], &table)?;
    let x = contiguous(gpu, x)?;
    let body = "    let width = mt[66];
    let positions = mt[67];
    let inv = mt[68];
    let half = width / 2u;
    let d = i % width;
    let p = (i / width) % positions;
    let base = i - d;
    let dd = select(d, d - half, d >= half);
    let t = (p * half + dd) * 2u;
    let c = load_b(t);
    var s = load_b(t + 1u);
    if (inv != 0u) { s = -s; }
    let x1 = load_a(base + dd);
    let x2 = load_a(base + dd + half);
    if (d < half) { return x1 * c - x2 * s; }
    return x2 * c + x1 * s;
";
    ew(
        gpu,
        Ew {
            out: x.dtype,
            ct: Ct::F32,
            shape: &x.shape,
            inputs: &[(&x, Ct::F32), (&table, Ct::F32)],
            body: Body::Custom(body),
            scalar: 0,
            extra: &[width as u32, positions as u32, inverse as u32],
        },
    )
}

/// Attention by its decomposition (docs/wgpu.md 3.4: fused in Phase 5):
/// scores in f32, a causal or additive mask, softmax, and the weighted
/// sum of values, with grouped queries as a broadcast axis.
fn sdpa(gpu: &Arc<Gpu>, ins: &[&Val], scale: Option<f32>, causal: bool) -> Result<Val> {
    ensure!(ins.len() >= 3, "sdpa wants q, k and v");
    let flat = ins[0].ndim() == 3;
    let lift = |v: &Val| -> Result<Val> {
        if flat {
            expand_dims(v, &[1])
        } else {
            Ok(v.clone())
        }
    };
    let (q, k, v) = (lift(ins[0])?, lift(ins[1])?, lift(ins[2])?);
    ensure!(
        q.ndim() == 4,
        "sdpa wants [batch, heads, positions, width], not {:?}",
        ins[0].shape
    );
    let (b, h, l, d) = (q.shape[0], q.shape[1], q.shape[2], q.shape[3]);
    let (hk, s) = (k.shape[1], k.shape[2]);
    ensure!(
        hk > 0 && h % hk == 0,
        "sdpa: {h} query heads over {hk} key heads"
    );
    let g = h / hk;
    let width = d;
    let scale = scale.unwrap_or_else(|| 1.0 / (width as f32).sqrt());
    let q5 = reshape(gpu, &q, &[b, hk, g, l, d])?;
    let k5 = reshape(gpu, &k, &[b, hk, 1, s, d])?;
    let v5 = reshape(gpu, &v, &[b, hk, 1, s, v.shape[3]])?;
    let scores = matmul32(gpu, &q5, &k5, false, true)?;
    let mut scores = scalar_form(gpu, "a * s", &scores, scale)?;
    if causal {
        let body = "    let s_len = mt[66];
    let l_len = mt[67];
    let j = i % s_len;
    let r = (i / s_len) % l_len;
    if (j > r + (s_len - l_len)) { return bitcast<f32>(0xff800000u); }
    return load_a(i);
";
        scores = ew(
            gpu,
            Ew {
                out: Dtype::Float32,
                ct: Ct::F32,
                shape: &scores.shape,
                inputs: &[(&scores, Ct::F32)],
                body: Body::Custom(body),
                scalar: 0,
                extra: &[s as u32, l as u32],
            },
        )?;
    } else if let Some(mask) = ins.get(3) {
        let m = cast(gpu, mask, Dtype::Float32)?;
        let lifted = match m.ndim() {
            2 => m,
            3 => {
                ensure!(flat, "sdpa: a 3-d mask for 4-d attention");
                reshape(gpu, &m, &[m.shape[0], 1, 1, m.shape[1], m.shape[2]])?
            }
            4 => {
                if m.shape[1] == h && h != 1 {
                    reshape(gpu, &m, &[m.shape[0], hk, g, m.shape[2], m.shape[3]])?
                } else {
                    reshape(
                        gpu,
                        &m,
                        &[m.shape[0], m.shape[1], 1, m.shape[2], m.shape[3]],
                    )?
                }
            }
            other => bail!("sdpa: a mask of {other} dimensions"),
        };
        scores = binary(gpu, "a + b", &scores, &lifted)?;
    }
    let p = softmax(gpu, &scores, -1)?;
    let out = matmul32(gpu, &p, &v5, false, false)?;
    let out = narrow(gpu, out, q.dtype)?;
    let out = reshape(gpu, &out, &[b, h, l, v.shape[3]])?;
    if flat {
        squeeze(&out, &[1])
    } else {
        Ok(out)
    }
}

/// `g` summed down to `shape`: the leading axes `shape` does not have,
/// then every axis `shape` has as 1 and `g` does not.
fn sum_to(gpu: &Arc<Gpu>, g: &Val, shape: &[i32]) -> Result<Val> {
    if g.shape == shape {
        return Ok(g.clone());
    }
    let extra = g.ndim().saturating_sub(shape.len());
    let mut reduced = if extra > 0 {
        let leading: Vec<i32> = (0..extra as i32).collect();
        reduce(gpu, g, Some(&leading), false, Reduce::Sum)?
    } else {
        g.clone()
    };
    let axes: Vec<i32> = shape
        .iter()
        .enumerate()
        .filter(|&(axis, &dim)| dim == 1 && reduced.shape.get(axis).copied() != Some(1))
        .map(|(axis, _)| axis as i32)
        .collect();
    if !axes.is_empty() {
        reduced = reduce(gpu, &reduced, Some(&axes), true, Reduce::Sum)?;
    }
    ensure!(
        reduced.shape == shape,
        "sum_to: {:?} does not reduce to {shape:?}",
        g.shape
    );
    Ok(reduced)
}

/// A random draw of `shape` from `key`: `body` turns `r`, the Philox
/// words for element `i`, into the value.
fn draw(
    gpu: &Arc<Gpu>,
    key: &Val,
    shape: &[i32],
    dtype: Dtype,
    ct: Ct,
    body: &str,
    extra: &[u32],
) -> Result<Val> {
    let key = contiguous(gpu, key)?;
    ensure!(
        key.dtype == Dtype::Uint32 && key.size() == 2,
        "a key is two u32 words, not {key:?}"
    );
    let full =
        format!("    let r = philox(vec4<u32>(i, 0u, 0u, 0u), vec2<u32>(in0[0], in0[1]));\n{body}");
    ew(
        gpu,
        Ew {
            out: dtype,
            ct,
            shape,
            inputs: &[(&key, Ct::U32)],
            body: Body::Custom(&full),
            scalar: 0,
            extra,
        },
    )
}
