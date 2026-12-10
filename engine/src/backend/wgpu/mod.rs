//! wgpu as a backend: Vulkan on Linux, Metal on macOS, through one GPU
//! API and kernels written in WGSL (docs/wgpu.md).
//!
//! What is here is the `Backend` surface: values, the host crossings, and
//! the process's one device. The prims' arithmetic is in [`run`], the
//! kernels' text in [`wgsl`], the device and its queue in [`device`], the
//! buffers in [`pool`], and what is done on the host (16-bit floats,
//! safetensors, quantization) in [`host`].
//!
//! A value is a buffer with a dtype, a shape, strides and an offset, so
//! that a transpose or a slice is a view (docs/wgpu.md 3.4). A 16-bit
//! dtype is held two to a word; everything computes in f32 and rounds on
//! the way out (3.5).

mod device;
mod host;
mod pool;
mod run;
mod wgsl;

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{bail, Context, Result};

use self::device::Gpu;
use self::pool::Slab;
use super::{Backend, Dtype, MemoryReport, Prim, Quantization, Quantized, Value};
use crate::tensor::{Tensor, Values};

/// The one GPU this process computes on.
#[derive(Clone, Debug)]
pub struct Wgpu(Arc<Gpu>);

static GPU: OnceLock<Result<Arc<Gpu>, String>> = OnceLock::new();

pub(super) fn gpu() -> Result<Arc<Gpu>> {
    match GPU.get_or_init(|| Gpu::open().map_err(|e| format!("{e:#}"))) {
        Ok(gpu) => Ok(Arc::clone(gpu)),
        Err(why) => bail!("{why}"),
    }
}

/// An array on the device: a buffer, read through a dtype, a shape,
/// strides (in elements) and an offset (in elements).
#[derive(Clone)]
pub struct Val {
    storage: Arc<Storage>,
    dtype: Dtype,
    shape: Vec<i32>,
    strides: Vec<usize>,
    offset: usize,
}

/// Where a value's words are. A tensor read from a file stays on the host
/// until something on the device reads it, as MLX's lazy loading does: a
/// weight that is only quantized, or never used, never takes device
/// memory, and `open_budgeted` keeps the peak it promises.
enum Storage {
    Device(Slab),
    Deferred {
        words: Mutex<Option<Vec<u32>>>,
        slab: OnceLock<Slab>,
    },
}

fn numel(shape: &[i32]) -> usize {
    shape.iter().map(|&d| d as usize).product()
}

fn contiguous_strides(shape: &[i32]) -> Vec<usize> {
    let mut strides = vec![0usize; shape.len()];
    let mut acc = 1usize;
    for d in (0..shape.len()).rev() {
        strides[d] = acc;
        acc *= shape[d] as usize;
    }
    strides
}

impl Val {
    /// A fresh contiguous value over `slab`.
    fn new(slab: Slab, dtype: Dtype, shape: Vec<i32>) -> Val {
        Val::over(Arc::new(Storage::Device(slab)), dtype, shape)
    }

    /// A contiguous value whose words wait on the host until read.
    fn deferred(words: Vec<u32>, dtype: Dtype, shape: Vec<i32>) -> Val {
        let storage = Storage::Deferred {
            words: Mutex::new(Some(words)),
            slab: OnceLock::new(),
        };
        Val::over(Arc::new(storage), dtype, shape)
    }

    fn over(storage: Arc<Storage>, dtype: Dtype, shape: Vec<i32>) -> Val {
        let strides = contiguous_strides(&shape);
        Val {
            storage,
            dtype,
            shape,
            strides,
            offset: 0,
        }
    }

    /// The buffer, uploaded now if it was waiting.
    fn buffer(&self, gpu: &Arc<Gpu>) -> Result<&wgpu::Buffer> {
        match &*self.storage {
            Storage::Device(slab) => Ok(slab.buffer()),
            Storage::Deferred { words, slab } => {
                if let Some(slab) = slab.get() {
                    return Ok(slab.buffer());
                }
                let taken = words
                    .lock()
                    .expect("the deferred words are not poisoned")
                    .take()
                    .context("a deferred value lost its words")?;
                let fresh = gpu.take((taken.len().max(1) * 4) as u64)?;
                if !taken.is_empty() {
                    gpu.write(fresh.buffer(), &host::bytes_of(&taken));
                }
                let _ = slab.set(fresh);
                Ok(slab.get().expect("just set").buffer())
            }
        }
    }

    /// The words, if they are still on the host and this reads all of
    /// them in order.
    fn host_words(&self) -> Option<Vec<u32>> {
        match &*self.storage {
            Storage::Deferred { words, slab } if slab.get().is_none() && self.is_contiguous() => {
                words
                    .lock()
                    .expect("the deferred words are not poisoned")
                    .clone()
            }
            _ => None,
        }
    }

    /// Another reading of the same buffer.
    fn view(&self, shape: Vec<i32>, strides: Vec<usize>, offset: usize) -> Val {
        Val {
            storage: Arc::clone(&self.storage),
            dtype: self.dtype,
            shape,
            strides,
            offset,
        }
    }

    /// The same contiguous buffer under another shape of the same size.
    fn with_shape(&self, shape: Vec<i32>) -> Val {
        debug_assert!(self.is_contiguous());
        Val::over(Arc::clone(&self.storage), self.dtype, shape)
    }

    /// Row-major from the start of the buffer. Axes of extent 1 may have
    /// any stride and still count.
    fn is_contiguous(&self) -> bool {
        if self.offset != 0 {
            return false;
        }
        let expected = contiguous_strides(&self.shape);
        self.shape
            .iter()
            .zip(&self.strides)
            .zip(&expected)
            .all(|((&dim, &s), &e)| dim == 1 || s == e)
    }
}

impl Val {
    // Inherent as well as through `Value`, so code written against the
    // MLX array (which has these as methods) reads the same here.
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub fn shape(&self) -> &[i32] {
        &self.shape
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn size(&self) -> usize {
        numel(&self.shape)
    }
}

impl Value for Val {
    fn dtype(&self) -> Dtype {
        self.dtype
    }

    fn shape(&self) -> &[i32] {
        &self.shape
    }

    /// The bytes the value takes on the device, or would.
    fn nbytes(&self) -> usize {
        wgsl::words(self.dtype, numel(&self.shape)) * 4
    }
}

impl std::fmt::Debug for Val {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Val({:?} {:?})", self.dtype, self.shape)
    }
}

/// A value holding `words`, which are `shape`'s elements as `dtype` holds
/// them.
fn from_words(gpu: &Arc<Gpu>, dtype: Dtype, shape: &[i32], words: &[u32]) -> Result<Val> {
    let needed = wgsl::words(dtype, numel(shape));
    anyhow::ensure!(
        words.len() == needed,
        "{} words for a {dtype:?} of {shape:?}, which takes {needed}",
        words.len()
    );
    let out = run::alloc(gpu, dtype, shape)?;
    if !words.is_empty() {
        gpu.write(out.buffer(gpu)?, &host::bytes_of(words));
    }
    Ok(out)
}

fn from_f32s(gpu: &Arc<Gpu>, dtype: Dtype, shape: &[i32], values: &[f32]) -> Result<Val> {
    from_words(gpu, dtype, shape, &host::pack_f32(dtype, values)?)
}

/// The words of `value`, read back contiguous; from the host copy when
/// the value has not been uploaded.
fn words_of(gpu: &Arc<Gpu>, value: &Val) -> Result<Vec<u32>> {
    if let Some(words) = value.host_words() {
        return Ok(words);
    }
    let value = run::contiguous(gpu, value)?;
    let bytes = gpu.read(
        value.buffer(gpu)?,
        (wgsl::words(value.dtype, value.size()) * 4) as u64,
    )?;
    Ok(host::words_of(&bytes))
}

impl Backend for Wgpu {
    type Value = Val;

    const NAME: &'static str = "wgpu";
    const FUSES_GATED: bool = true;
    const CONTIGUOUS_WEIGHT_GRAD: bool = true;

    fn open() -> Result<Self> {
        Ok(Wgpu(gpu()?))
    }

    fn unavailable() -> Option<String> {
        gpu().err().map(|e| format!("{e:#}"))
    }

    fn device() -> String {
        match gpu() {
            Ok(gpu) => gpu.describe(),
            Err(_) => Self::NAME.to_string(),
        }
    }

    fn run(&self, prim: &Prim, inputs: &[&Val]) -> Result<Val> {
        run::apply(&self.0, prim, inputs).with_context(|| format!("{prim:?}"))
    }

    fn upload(&self, tensor: &Tensor) -> Result<Val> {
        let words = match &tensor.values {
            Values::F32(data) => host::pack_f32(Dtype::Float32, data)?,
            Values::I32(data) => host::pack_i32(Dtype::Int32, data)?,
        };
        from_words(&self.0, tensor.dtype(), &tensor.shape, &words)
    }

    /// i32 stays i32; everything else comes back as the f32 numbers it
    /// holds, as the MLX backend's does (a bf16 parameter is its numbers,
    /// a u32 key is its two words, a bool is 0 or 1).
    fn download(&self, value: &Val) -> Result<Tensor> {
        let words = words_of(&self.0, value)?;
        let values = host::unpack(value.dtype, &words, value.size())?;
        Ok(Tensor {
            shape: value.shape.clone(),
            values,
        })
    }

    fn sync<'a>(&self, values: impl IntoIterator<Item = &'a Val>) -> Result<()> {
        // What is lazy here is a file's tensor, which waits on the host
        // until read: making it real is uploading it. Everything else was
        // made by what is recorded, and waiting for the queue finishes it.
        for value in values {
            value.buffer(&self.0)?;
        }
        self.0.wait()
    }

    /// MLX's layout for a key, two u32 words, so a checkpoint that holds
    /// one reads the same either way; the draws from it differ (3.7).
    fn random_key(&self, seed: u64) -> Result<Val> {
        from_words(
            &self.0,
            Dtype::Uint32,
            &[2],
            &[(seed >> 32) as u32, seed as u32],
        )
    }

    fn quantize(&self, w: &Val, quantization: Quantization) -> Result<Quantized<Val>> {
        anyhow::ensure!(w.ndim() >= 2, "quantize wants a matrix, not {:?}", w.shape);
        let k = *w.shape.last().unwrap() as usize;
        let rows = w.size() / k.max(1);
        let numbers = match self.download(w)?.values {
            Values::F32(v) => v,
            Values::I32(_) => bail!("quantize of an integer matrix"),
        };
        let packed = host::affine_quantize(&numbers, rows, k, quantization, w.dtype)?;
        let mut wq_shape = w.shape.clone();
        *wq_shape.last_mut().unwrap() = (k * quantization.bits as usize / 32) as i32;
        let mut s_shape = w.shape.clone();
        *s_shape.last_mut().unwrap() = (k / quantization.group_size as usize) as i32;
        Ok(Quantized {
            weight: from_words(&self.0, Dtype::Uint32, &wq_shape, &packed.weight)?,
            scales: from_words(&self.0, w.dtype, &s_shape, &packed.scales)?,
            biases: Some(from_words(&self.0, w.dtype, &s_shape, &packed.biases)?),
        })
    }

    /// Lazy, as MLX's is: each tensor's words wait on the host until a
    /// prim reads them, so a weight that is only quantized, or dropped,
    /// never takes device memory.
    fn load_safetensors(&self, path: &Path) -> Result<HashMap<String, Val>> {
        let (tensors, _) = host::read_safetensors(path)?;
        Ok(tensors
            .into_iter()
            .map(|(name, stored)| {
                (
                    name,
                    Val::deferred(stored.words, stored.dtype, stored.shape),
                )
            })
            .collect())
    }

    fn save_safetensors(
        &self,
        named: &[(&str, &Val)],
        metadata: Option<&HashMap<String, String>>,
        path: &Path,
    ) -> Result<()> {
        let words: Vec<Vec<u32>> = named
            .iter()
            .map(|(_, v)| words_of(&self.0, v))
            .collect::<Result<_>>()?;
        let entries: Vec<(&str, Dtype, &[i32], &[u32])> = named
            .iter()
            .zip(&words)
            .map(|((name, v), w)| (*name, v.dtype, v.shape.as_slice(), w.as_slice()))
            .collect();
        host::write_safetensors(&entries, metadata, path)
    }

    fn memory(&self) -> Result<MemoryReport> {
        Ok(self.0.pool.report())
    }

    fn clear_cache(&self) -> Result<()> {
        self.0.submit();
        self.0.pool.clear_cache();
        Ok(())
    }

    fn set_memory_limit(&self, bytes: usize) -> Result<usize> {
        Ok(self.0.pool.set_limit(bytes))
    }

    fn reset_peak(&self) -> Result<()> {
        self.0.pool.reset_peak();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::testing::{backend, f32s, i32s, read};
    use crate::backend::Ops;

    #[test]
    fn the_device_opens_and_says_what_it_is() {
        let b = backend();
        let said = <Wgpu as Backend>::device();
        assert!(said.contains(':'), "{said}");
        assert!(b.0.describe() == said);
    }

    #[test]
    fn a_bf16_value_round_trips_through_the_device_rounded() {
        let b = backend();
        let x = f32s(&[1.0, 1.0 + 1.0 / 256.0, -2.5, 1.33725], &[4]);
        let h = b.cast(&x, Dtype::Bfloat16).unwrap();
        assert_eq!(h.dtype(), Dtype::Bfloat16);
        let back = read(&h);
        assert_eq!(back[0], 1.0);
        assert_eq!(back[1], 1.0, "ties to even");
        assert_eq!(back[2], -2.5);
        assert!((back[3] - 1.3359375).abs() < 1e-6, "{}", back[3]);
    }

    /// The transcendentals a model's forward and backward lean on, against
    /// f64. WGSL leaves their precision to the driver; what a training run
    /// needs is a few ulp, and what this catches is a lowering that loses
    /// digits (a tanh from exp, say, which cancels near zero).
    #[test]
    fn the_transcendentals_are_within_a_few_ulp_of_f64() {
        let b = backend();
        let xs: Vec<f32> = (0..2000).map(|i| -12.0 + i as f32 * 0.012).collect();
        let tiny: Vec<f32> = (1..200).map(|i| i as f32 * 1e-4).collect();
        let positive: Vec<f32> = xs.iter().map(|x| x.abs() + 1e-3).collect();
        type Case<'a> = (&'a str, Prim, &'a [f32], fn(f64) -> f64);
        let cases: Vec<Case> = vec![
            ("exp", Prim::Exp, &xs, f64::exp),
            ("log", Prim::Log, &positive, f64::ln),
            ("sqrt", Prim::Sqrt, &positive, f64::sqrt),
            ("rsqrt", Prim::Rsqrt, &positive, |x| 1.0 / x.sqrt()),
            ("tanh", Prim::Tanh, &xs, f64::tanh),
            ("tanh near 0", Prim::Tanh, &tiny, f64::tanh),
            ("sigmoid", Prim::Sigmoid, &xs, |x| 1.0 / (1.0 + (-x).exp())),
            ("erf", Prim::Erf, &xs, erf64),
            ("erf near 0", Prim::Erf, &tiny, erf64),
            ("gelu", Prim::Gelu, &xs, |x| {
                0.5 * x * (1.0 + erf64(x / 2f64.sqrt()))
            }),
            ("gelu_tanh", Prim::GeluTanh, &xs, |x| {
                0.5 * x * (1.0 + (0.797_884_560_802_865_4 * (x + 0.044715 * x * x * x)).tanh())
            }),
            ("sin", Prim::Sin, &xs, f64::sin),
            ("cos", Prim::Cos, &xs, f64::cos),
        ];
        let mut worst = Vec::new();
        for (name, prim, input, reference) in cases {
            let x = f32s(input, &[input.len() as i32]);
            let got = read(&b.run(&prim, &[&x]).unwrap());
            let mut max_rel = 0.0f64;
            for (x, y) in input.iter().zip(&got) {
                let want = reference(*x as f64);
                // Relative, down to an absolute 1e-7: gelu(-12) is -1e-32
                // and a zero for it is right.
                let scale = want.abs().max(1e-7);
                max_rel = max_rel.max(((*y as f64) - want).abs() / scale);
            }
            eprintln!("{name:12} max relative error {max_rel:.3e}");
            worst.push((name, max_rel));
        }
        // 1e-5 is about 80 ulp: generous for a driver's own exp or log, and
        // far below what a lowering with cancellation loses.
        for (name, max_rel) in worst {
            assert!(max_rel < 1e-5, "{name}: {max_rel:.3e}");
        }
    }

    /// erf in f64, by its Taylor series near zero and the continued
    /// fraction of erfc beyond: good to 1e-15, which is all a reference needs.
    fn erf64(x: f64) -> f64 {
        if x.abs() < 2.5 {
            let mut term = x;
            let mut sum = x;
            let x2 = x * x;
            for n in 1..60 {
                term *= -x2 / n as f64;
                sum += term / (2 * n + 1) as f64;
            }
            sum * 2.0 / std::f64::consts::PI.sqrt()
        } else {
            let a = x.abs();
            let mut f = 0.0;
            for k in (1..60).rev() {
                f = k as f64 / 2.0 / (a + f);
            }
            let erfc = (-a * a).exp() / (a + f) / std::f64::consts::PI.sqrt();
            (1.0 - erfc) * x.signum()
        }
    }

    /// Softmax over an axis that is not the last comes back in x's own
    /// order: the axis moved last for the kernel, and the view that moves
    /// it back is the inverse of that permutation, not a copy of it.
    #[test]
    fn softmax_over_a_leading_axis_comes_back_in_the_input_s_order() {
        let b = backend();
        let x = f32s(&[0., 1., 2., 3., 4., 5.], &[2, 3]);
        let y = b.unary(Prim::Softmax { axis: 0 }, &x).unwrap();
        assert_eq!(y.shape(), &[2, 3]);
        let got = read(&y);
        // Each column is a softmax of (v, v + 3).
        let (lo, hi) = (1.0 / (1.0 + 3f32.exp()), 3f32.exp() / (1.0 + 3f32.exp()));
        for (i, g) in got.iter().enumerate() {
            let want = if i < 3 { lo } else { hi };
            assert!(
                (g - want).abs() < 1e-6,
                "element {i}: {g} vs {want} (all {got:?})"
            );
        }
        let x3 = f32s(
            &(0..24).map(|i| i as f32 * 0.1).collect::<Vec<_>>(),
            &[2, 3, 4],
        );
        let y3 = b.unary(Prim::Softmax { axis: 1 }, &x3).unwrap();
        assert_eq!(y3.shape(), &[2, 3, 4]);
        let sums = read(
            &b.run(
                &Prim::Sum {
                    axes: Some(vec![1]),
                    keepdims: false,
                },
                &[&y3],
            )
            .unwrap(),
        );
        assert!(sums.iter().all(|s| (s - 1.0).abs() < 1e-6), "{sums:?}");
        let flat = read(&y3);
        // Within a column (fixed batch and position), the entries rise with x.
        assert!(flat[0] < flat[4] && flat[4] < flat[8]);
    }

    #[test]
    fn a_slice_of_a_transpose_reads_through_its_strides() {
        let b = backend();
        let x = f32s(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
        let t = b.unary(Prim::Transpose(vec![1, 0]), &x).unwrap();
        let s = b
            .unary(
                Prim::Slice {
                    axis: 0,
                    start: 1,
                    length: 2,
                },
                &t,
            )
            .unwrap();
        assert_eq!(s.shape(), &[2, 2]);
        assert_eq!(read(&s), vec![2., 5., 3., 6.]);
        let doubled = b.unary(Prim::MulScalar(2.0), &s).unwrap();
        assert_eq!(read(&doubled), vec![4., 10., 6., 12.]);
    }

    #[test]
    fn the_same_key_draws_the_same_numbers_and_a_split_key_others() {
        let b = backend();
        let key = b.random_key(7).unwrap();
        let shape = vec![1000];
        let first = read(
            &b.run(
                &Prim::Uniform {
                    shape: shape.clone(),
                    lower: 0.0,
                    upper: 1.0,
                },
                &[&key],
            )
            .unwrap(),
        );
        let again = read(
            &b.run(
                &Prim::Uniform {
                    shape: shape.clone(),
                    lower: 0.0,
                    upper: 1.0,
                },
                &[&key],
            )
            .unwrap(),
        );
        assert_eq!(first, again);
        assert!(first.iter().all(|&u| (0.0..1.0).contains(&u)));
        let mean = first.iter().sum::<f32>() / 1000.0;
        assert!((mean - 0.5).abs() < 0.05, "{mean}");
        let other = b.run(&Prim::SplitKey(1), &[&key]).unwrap();
        let drawn = read(
            &b.run(
                &Prim::Uniform {
                    shape,
                    lower: 0.0,
                    upper: 1.0,
                },
                &[&other],
            )
            .unwrap(),
        );
        assert_ne!(first, drawn);
        let normal = read(
            &b.run(
                &Prim::Normal {
                    shape: vec![4000],
                    loc: 0.0,
                    scale: 1.0,
                },
                &[&key],
            )
            .unwrap(),
        );
        let m = normal.iter().sum::<f32>() / 4000.0;
        let v = normal.iter().map(|z| (z - m) * (z - m)).sum::<f32>() / 4000.0;
        assert!(
            m.abs() < 0.1 && (v - 1.0).abs() < 0.15,
            "mean {m} variance {v}"
        );
    }

    /// exp is the prelude's, not the driver's (wgsl.rs, `exp_f32`): within
    /// 2 ulp of f64 from the bottom of f32's range to the top, and the
    /// edges where it is not a polynomial: NaN, the infinities, overflow
    /// and underflow.
    #[test]
    fn exp_is_within_two_ulp_and_keeps_its_edges() {
        let b = backend();
        let xs: Vec<f32> = (0..=40_000).map(|i| -100.0 + i as f32 * (188.0 / 40_000.0)).collect();
        let got = read(&b.run(&Prim::Exp, &[&f32s(&xs, &[xs.len() as i32])]).unwrap());
        for (&x, &g) in xs.iter().zip(&got) {
            let exact = (x as f64).exp();
            let e = exact as f32;
            if e == 0.0 || e.is_infinite() || e < f32::MIN_POSITIVE {
                continue;
            }
            let ulp = (f32::from_bits(e.to_bits() + 1) - e) as f64;
            assert!((g as f64 - exact).abs() <= 2.0 * ulp, "exp({x}) = {g}, f64 says {exact}");
        }
        let edges = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 89.0, 88.7, -104.0, 0.0];
        let got = read(&b.run(&Prim::Exp, &[&f32s(&edges, &[edges.len() as i32])]).unwrap());
        assert!(got[0].is_nan(), "NaN stays NaN: {}", got[0]);
        assert_eq!(got[1], f32::INFINITY);
        assert_eq!(got[2], 0.0);
        assert_eq!(got[3], f32::INFINITY, "past f32's range");
        assert!(got[4].is_finite() && got[4] > 1e38, "just inside it: {}", got[4]);
        assert_eq!(got[5], 0.0, "below the smallest subnormal");
        assert_eq!(got[6], 1.0);
    }

    #[test]
    fn a_large_matmul_agrees_with_the_host() {
        let b = backend();
        let (m, k, n) = (70, 130, 67);
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6)
            .collect();
        let w: Vec<f32> = (0..k * n)
            .map(|i| ((i * 5) % 11) as f32 * 0.1 - 0.5)
            .collect();
        let got = read(
            &b.matmul(
                &f32s(&a, &[m as i32, k as i32]),
                &f32s(&w, &[k as i32, n as i32]),
            )
            .unwrap(),
        );
        for i in 0..m {
            for j in 0..n {
                let want: f32 = (0..k).map(|t| a[i * k + t] * w[t * n + j]).sum();
                assert!(
                    (got[i * n + j] - want).abs() < 1e-3,
                    "({i}, {j}): {} vs {want}",
                    got[i * n + j]
                );
            }
        }
        // The transposed readings, through a batch broadcast.
        let at = f32s(&a, &[m as i32, k as i32]);
        let wt = b
            .unary(
                Prim::Transpose(vec![1, 0]),
                &f32s(&w, &[k as i32, n as i32]),
            )
            .unwrap();
        let wt = b
            .unary(Prim::Reshape(vec![1, n as i32, k as i32]), &wt)
            .unwrap();
        let again = read(
            &b.binary(
                Prim::Matmul {
                    ta: false,
                    tb: true,
                },
                &at,
                &wt,
            )
            .unwrap(),
        );
        assert_eq!(again.len(), got.len());
        assert!(again.iter().zip(&got).all(|(x, y)| (x - y).abs() < 1e-4));
    }

    /// GEMM throughput at the training shapes of docs/wgpu.md Phase 0 / 5,
    /// printed as GFLOPS: `cargo test ... -- --ignored --nocapture gemm`.
    /// Not an assertion: the number is for the record in docs/wgpu.md 9.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn gemm_throughput_at_training_shapes() {
        let b = backend();
        let normal = |seed: u64, shape: &[i32]| {
            let key = b.random_key(seed).unwrap();
            b.run(
                &Prim::Normal {
                    shape: shape.to_vec(),
                    loc: 0.0,
                    scale: 1.0,
                },
                &[&key],
            )
            .unwrap()
        };
        let shapes = [
            (512, 896, 896),
            (512, 896, 4864),
            (512, 4864, 896),
            (2048, 896, 896),
            (2048, 896, 4864),
            (2048, 4864, 896),
            (4096, 896, 896),
            (1024, 896, 151936),
        ];
        for (m, k, n) in shapes {
            for (ta, tb) in [(false, false), (true, false), (false, true)] {
                // A transposed operand is a view of a contiguous array of the
                // other shape, which the kernel reads through its flags.
                let x = if ta {
                    b.unary(Prim::Transpose(vec![1, 0]), &normal(1, &[k, m]))
                        .unwrap()
                } else {
                    normal(1, &[m, k])
                };
                let y = if tb {
                    b.unary(Prim::Transpose(vec![1, 0]), &normal(2, &[n, k]))
                        .unwrap()
                } else {
                    normal(2, &[k, n])
                };
                let run = |reps: usize| {
                    let started = std::time::Instant::now();
                    let mut last = None;
                    for _ in 0..reps {
                        last = Some(
                            b.binary(
                                Prim::Matmul {
                                    ta: false,
                                    tb: false,
                                },
                                &x,
                                &y,
                            )
                            .unwrap(),
                        );
                    }
                    b.sync(last.iter()).unwrap();
                    started.elapsed().as_secs_f64()
                };
                run(1);
                let reps = if (m as f64) * (k as f64) * (n as f64) > 1e11 {
                    2
                } else {
                    5
                };
                let seconds = run(reps) / reps as f64;
                let gflops = 2.0 * m as f64 * k as f64 * n as f64 / seconds / 1e9;
                let layout = match (ta, tb) {
                    (false, false) => "NN",
                    (true, false) => "TN",
                    _ => "NT",
                };
                eprintln!(
                    "gemm {layout} M {m:>6} K {k:>5} N {n:>6}: {:8.2} ms {gflops:8.1} GFLOPS",
                    seconds * 1e3
                );
            }
        }
    }

    /// A small deterministic generator for the fuzz tests: shapes and data
    /// that nobody chose, so the edges nobody thought of are visited.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
        fn range(&mut self, lo: usize, hi: usize) -> usize {
            lo + self.below(hi - lo + 1)
        }
        fn f32s(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| ((self.next() % 20001) as f32 / 10000.0 - 1.0) * scale).collect()
        }
    }

    /// The host's GEMM: `[batch, m, k] @ [batch, k, n]`, both contiguous.
    fn host_matmul(a: &[f32], w: &[f32], batch: usize, m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0f32; batch * m * n];
        for bi in 0..batch {
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0f32;
                    for t in 0..k {
                        acc += a[bi * m * k + i * k + t] * w[bi * k * n + t * n + j];
                    }
                    out[bi * m * n + i * n + j] = acc;
                }
            }
        }
        out
    }

    /// Every GEMM kernel at shapes nobody picked: m, n, k from 1 to a few
    /// hundred (below a tile, across tile edges, over the 24-tile line that
    /// chooses the 128 × 128 kernel), each layout by transposed views, a
    /// batch that broadcasts or folds, and bf16 operands for the matrix
    /// cores. Against the host, to f32's grain for f32 and to the operands'
    /// grain for bf16. A rank-8 adapter's thin shapes were not in any test
    /// until a training run found them (docs/wgpu.md Phase 5).
    #[test]
    fn the_gemm_agrees_with_the_host_at_random_shapes() {
        let b = backend();
        let mut rng = Lcg(20_261_206);
        for round in 0..40 {
            // Small, thin and tile-sized shapes in turn; big enough for
            // the host reference to stay quick in a debug build.
            let (m, k, n) = match round % 4 {
                0 => (rng.range(1, 40), rng.range(1, 40), rng.range(1, 40)),
                1 => (rng.range(1, 300), rng.range(1, 9), rng.range(1, 300)),
                2 => (rng.range(100, 400), rng.range(1, 200), rng.range(100, 400)),
                _ => (rng.range(1, 9), rng.range(100, 500), rng.range(100, 700)),
            };
            let batch = if round % 5 == 0 { rng.range(2, 3) } else { 1 };
            let a = rng.f32s(batch * m * k, 1.0);
            let w = rng.f32s(k * n, 1.0);
            let w_batched: Vec<f32> = (0..batch).flat_map(|_| w.iter().copied()).collect();
            let want = host_matmul(&a, &w_batched, batch, m, k, n);
            let scale = want.iter().fold(0f32, |s, v| s.max(v.abs())).max(1e-6);
            let shape_a: Vec<i32> = if batch > 1 { vec![batch as i32, m as i32, k as i32] } else { vec![m as i32, k as i32] };
            let a_v = f32s(&a, &shape_a);
            let w_v = f32s(&w, &[k as i32, n as i32]);
            let what = format!("round {round}: [{batch}×]{m}×{k}×{n}");
            let check = |layout: &str, got: &Val, tolerance: f32| {
                let got = read(got);
                assert_eq!(got.len(), want.len(), "{what} {layout}");
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - w).abs() <= tolerance * scale,
                        "{what} {layout}: element {i}: {g} vs {w} (scale {scale})"
                    );
                }
            };
            // Transposed views: the kernel reads them through its flags.
            let t = |v: &Val| {
                let n = v.ndim() as i32;
                let mut axes: Vec<i32> = (0..n).collect();
                axes.swap((n - 1) as usize, (n - 2) as usize);
                b.unary(Prim::Transpose(axes), v).unwrap()
            };
            let at = t(&b.unary(Prim::AddScalar(0.0), &t(&a_v)).unwrap());
            let wt = t(&b.unary(Prim::AddScalar(0.0), &t(&w_v)).unwrap());
            check("NN", &b.matmul(&a_v, &w_v).unwrap(), 2e-5);
            check("TN", &b.matmul(&at, &w_v).unwrap(), 2e-5);
            check("NT", &b.matmul(&a_v, &wt).unwrap(), 2e-5);
            check("TT", &b.matmul(&at, &wt).unwrap(), 2e-5);
            if b.0.coop {
                let half = |v: &Val| b.cast(v, Dtype::Bfloat16).unwrap();
                let wide = |v: &Val| b.cast(v, Dtype::Float32).unwrap();
                // bf16 operands against the f32 product of the same rounded operands.
                let (a16, w16) = (half(&a_v), half(&w_v));
                let want16 = read(&b.matmul(&wide(&a16), &wide(&w16)).unwrap());
                let got = read(&wide(&b.matmul(&a16, &w16).unwrap()));
                for (i, (g, w)) in got.iter().zip(&want16).enumerate() {
                    assert!((g - w).abs() <= 1e-2 * scale, "{what} bf16 NN: element {i}: {g} vs {w}");
                }
                let got = read(&wide(&b.matmul(&half(&at), &half(&wt)).unwrap()));
                for (i, (g, w)) in got.iter().zip(&want16).enumerate() {
                    assert!((g - w).abs() <= 1e-2 * scale, "{what} bf16 TT: element {i}: {g} vs {w}");
                }
            }
        }
    }

    /// Reductions and softmax at random shapes and axes, over contiguous
    /// inputs and over transposed views of them, against the host.
    #[test]
    fn reductions_and_softmax_agree_with_the_host_at_random_shapes() {
        let b = backend();
        let mut rng = Lcg(20261206);
        for round in 0..60 {
            let ndim = rng.range(1, 4);
            let shape: Vec<usize> = (0..ndim).map(|_| rng.range(1, if ndim > 2 { 24 } else { 300 })).collect();
            let n: usize = shape.iter().product();
            let data = rng.f32s(n, if round % 3 == 0 { 50.0 } else { 1.0 });
            let shape_i: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
            let x = f32s(&data, &shape_i);
            // A transposed view of a transposed copy reads the same numbers
            // through strides.
            let strided = if ndim >= 2 {
                let mut axes: Vec<i32> = (0..ndim as i32).collect();
                axes.swap(ndim - 1, rng.below(ndim));
                let moved = b.unary(Prim::AddScalar(0.0), &b.unary(Prim::Transpose(axes.clone()), &x).unwrap()).unwrap();
                let mut inverse = vec![0i32; ndim];
                for (i, &a) in axes.iter().enumerate() {
                    inverse[a as usize] = i as i32;
                }
                Some(b.unary(Prim::Transpose(inverse), &moved).unwrap())
            } else {
                None
            };
            let axis = rng.below(ndim);
            let strides: Vec<usize> = (0..ndim).map(|d| shape[d + 1..].iter().product()).collect();
            // Host: for each output position, the elements along `axis`.
            let outer: usize = n / shape[axis];
            let lines: Vec<Vec<f32>> = (0..outer)
                .map(|o| {
                    // o enumerates the positions with `axis` removed.
                    let mut rem = o;
                    let mut base = 0;
                    for d in (0..ndim).rev() {
                        if d == axis {
                            continue;
                        }
                        let c = rem % shape[d];
                        rem /= shape[d];
                        base += c * strides[d];
                    }
                    (0..shape[axis]).map(|i| data[base + i * strides[axis]]).collect()
                })
                .collect();
            let want_sum: Vec<f32> = lines.iter().map(|l| l.iter().sum()).collect();
            let want_max: Vec<f32> = lines.iter().map(|l| l.iter().cloned().fold(f32::NEG_INFINITY, f32::max)).collect();
            let want_softmax: Vec<f32> = {
                let mut out = vec![0f32; n];
                for (o, l) in lines.iter().enumerate() {
                    let mx = want_max[o];
                    let e: Vec<f32> = l.iter().map(|v| (v - mx).exp()).collect();
                    let z: f32 = e.iter().sum();
                    let mut rem = o;
                    let mut base = 0;
                    for d in (0..ndim).rev() {
                        if d == axis {
                            continue;
                        }
                        let c = rem % shape[d];
                        rem /= shape[d];
                        base += c * strides[d];
                    }
                    for (i, v) in e.iter().enumerate() {
                        out[base + i * strides[axis]] = v / z;
                    }
                }
                out
            };
            let what = format!("round {round}: {shape:?} axis {axis}");
            let close = |name: &str, got: &[f32], want: &[f32], tolerance: f32| {
                assert_eq!(got.len(), want.len(), "{what} {name}");
                for (i, (g, w)) in got.iter().zip(want).enumerate() {
                    let allowed = tolerance * w.abs().max(1.0);
                    assert!((g - w).abs() <= allowed, "{what} {name}: element {i}: {g} vs {w}");
                }
            };
            for (which, input) in [("contiguous", Some(&x)), ("strided", strided.as_ref())] {
                let Some(input) = input else { continue };
                let sum = b.run(&Prim::Sum { axes: Some(vec![axis as i32]), keepdims: false }, &[input]).unwrap();
                close(&format!("{which} sum"), &read(&sum), &want_sum, 1e-4 * shape[axis] as f32);
                let max = b.run(&Prim::Max { axes: Some(vec![axis as i32]), keepdims: false }, &[input]).unwrap();
                close(&format!("{which} max"), &read(&max), &want_max, 0.0);
                let soft = b.unary(Prim::Softmax { axis: axis as i32 }, input).unwrap();
                assert_eq!(soft.shape(), &shape_i[..], "{what} {which} softmax shape");
                close(&format!("{which} softmax"), &read(&soft), &want_softmax, 1e-5);
            }
        }
    }

    /// A few very long rows (a gradient norm's sum over a whole weight)
    /// are reduced by many workgroups and finished by one; the sum, the
    /// mean (which divides by the whole row, not the partials) and the
    /// max agree with the host, and so does the longest row by itself.
    #[test]
    fn long_rows_are_reduced_in_parts_and_agree_with_the_host() {
        let b = backend();
        let mut rng = Lcg(7);
        for shape in [vec![3usize, 100_003], vec![1, 1_000_001], vec![5, 65_536]] {
            let n: usize = shape.iter().product();
            let data = rng.f32s(n, 1.0);
            let shape_i: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
            let x = f32s(&data, &shape_i);
            let r = shape[1];
            let rows: Vec<&[f32]> = data.chunks(r).collect();
            let want_sum: Vec<f32> = rows.iter().map(|l| l.iter().map(|&v| v as f64).sum::<f64>() as f32).collect();
            let want_mean: Vec<f32> = want_sum.iter().map(|s| s / r as f32).collect();
            let want_max: Vec<f32> = rows.iter().map(|l| l.iter().cloned().fold(f32::NEG_INFINITY, f32::max)).collect();
            let sum = b.run(&Prim::Sum { axes: Some(vec![1]), keepdims: false }, &[&x]).unwrap();
            let mean = b.run(&Prim::Mean { axes: Some(vec![1]), keepdims: false }, &[&x]).unwrap();
            let max = b.run(&Prim::Max { axes: Some(vec![1]), keepdims: false }, &[&x]).unwrap();
            for (name, got, want, tolerance) in [
                ("sum", read(&sum), &want_sum, 1e-3 * (r as f32).sqrt()),
                ("mean", read(&mean), &want_mean, 1e-5),
                ("max", read(&max), &want_max, 0.0),
            ] {
                assert_eq!(got.len(), want.len(), "{shape:?} {name}");
                for (i, (g, w)) in got.iter().zip(want).enumerate() {
                    assert!((g - w).abs() <= tolerance * w.abs().max(1.0), "{shape:?} {name} row {i}: {g} vs {w}");
                }
            }
            // The whole tensor at once: one row of everything.
            let all = b.run(&Prim::Sum { axes: None, keepdims: false }, &[&x]).unwrap();
            let want: f32 = want_sum.iter().map(|&v| v as f64).sum::<f64>() as f32;
            let got = read(&all)[0];
            assert!((got - want).abs() <= 1e-3 * (n as f32).sqrt() * want.abs().max(1.0), "{shape:?} all: {got} vs {want}");
        }
    }

    /// The register-tiled GEMM, in every layout and with a batch folded
    /// into the rows, against the host: shapes that do not divide the
    /// tile, so every edge guard is exercised.
    #[test]
    fn the_tiled_gemm_agrees_with_the_host_in_every_layout() {
        let b = backend();
        // Edge tiles with an unaligned K (the checked loads), then whole
        // aligned tiles (the vector loads).
        for (m, k, n) in [(300, 70, 1100), (384, 64, 1152)] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6)
            .collect();
        let w: Vec<f32> = (0..k * n)
            .map(|i| ((i * 5) % 11) as f32 * 0.1 - 0.5)
            .collect();
        let want: Vec<f32> = (0..m)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| (0..k).map(|t| a[i * k + t] * w[t * n + j]).sum())
            .collect();
        let check = |what: &str, got: &[f32]| {
            assert_eq!(got.len(), want.len(), "{what}");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() < 1e-3, "{what}: element {i}: {g} vs {w}");
            }
        };
        let (a_mk, w_kn) = (
            f32s(&a, &[m as i32, k as i32]),
            f32s(&w, &[k as i32, n as i32]),
        );
        // The transposed operands are contiguous arrays of the other shape.
        let at: Vec<f32> = (0..k * m).map(|i| a[(i % m) * k + i / m]).collect();
        let wt: Vec<f32> = (0..n * k).map(|i| w[(i % k) * n + i / k]).collect();
        let a_km = f32s(&at, &[k as i32, m as i32]);
        let w_nk = f32s(&wt, &[n as i32, k as i32]);
        check(
            "NN",
            &read(
                &b.binary(
                    Prim::Matmul {
                        ta: false,
                        tb: false,
                    },
                    &a_mk,
                    &w_kn,
                )
                .unwrap(),
            ),
        );
        check(
            "TN",
            &read(
                &b.binary(
                    Prim::Matmul {
                        ta: true,
                        tb: false,
                    },
                    &a_km,
                    &w_kn,
                )
                .unwrap(),
            ),
        );
        check(
            "NT",
            &read(
                &b.binary(
                    Prim::Matmul {
                        ta: false,
                        tb: true,
                    },
                    &a_mk,
                    &w_nk,
                )
                .unwrap(),
            ),
        );
        check(
            "TT",
            &read(
                &b.binary(Prim::Matmul { ta: true, tb: true }, &a_km, &w_nk)
                    .unwrap(),
            ),
        );
        // A batch of 3 against one weight: folded into one GEMM of 3m rows.
        let batched = b
            .unary(Prim::Reshape(vec![3, (m / 3) as i32, k as i32]), &a_mk)
            .unwrap();
        let out = b
            .binary(
                Prim::Matmul {
                    ta: false,
                    tb: false,
                },
                &batched,
                &w_kn,
            )
            .unwrap();
        assert_eq!(out.shape(), &[3, (m / 3) as i32, n as i32]);
        check("folded batch", &read(&out));
        }
    }

    /// Division is mended to about half an ulp (wgsl.rs, `div_f32`), and
    /// what the mending cannot take (infinities, zeros, NaN, a divisor
    /// whose reciprocal overflows) is the driver's own quotient.
    #[test]
    fn division_is_rounded_and_keeps_its_special_values() {
        use crate::backend::{Backend, Prim};
        let b = backend();
        let inf = f32::INFINITY;
        let a = [1.0f32, -3.0, 0.0, 1.0, inf, 1.0, -inf, f32::NAN, 1.0, 1e30, 1.0, 7.0, 0.0];
        let d = [3.0f32, 7.0, 5.0, 0.0, 2.0, inf, -inf, 1.0, 1e-39, 1e-10, -0.0, 7.0, 0.0];
        let got = read(&b.run(&Prim::Div, &[&f32s(&a, &[13]), &f32s(&d, &[13])]).unwrap());
        for i in 0..a.len() {
            let want = a[i] / d[i];
            let ok = (want.is_nan() && got[i].is_nan()) || want == got[i] || (want.is_finite() && want != 0.0 && ((got[i] - want) / want).abs() < 1e-6);
            assert!(ok, "{} / {} gave {} (want {want})", a[i], d[i], got[i]);
        }
        // a/b against the correctly rounded quotient, bit for bit on most
        let mut rng = Lcg(20_261_210);
        let (x, y) = (rng.f32s(4096, 100.0), rng.f32s(4096, 100.0));
        let got = read(&b.run(&Prim::Div, &[&f32s(&x, &[4096]), &f32s(&y, &[4096])]).unwrap());
        // Where `fma` is not fused (lavapipe's is a multiply and an add),
        // the mending is good to an ulp rather than half of one.
        let fused = b.0.info.device_type != wgpu::DeviceType::Cpu;
        let off = (0..4096)
            .filter(|&i| y[i] != 0.0 && got[i] != ((x[i] as f64) / (y[i] as f64)) as f32)
            .count();
        assert!(off < if fused { 41 } else { 820 }, "{off} of 4096 quotients not rounded to nearest");
    }

    /// A norm's scale is one number for the whole row, so its error is a
    /// bias on every value (wgsl.rs, `layer_norm`). Rows with one massive
    /// channel, as Qwen's first token has, against f64: the scale each row
    /// was given, fitted to the rest of `got` by least squares, within 0.75
    /// of its ulp: rounded once, that is, where the driver's division and
    /// `inverseSqrt`, rounded each in turn, left 2.5.
    #[test]
    fn a_norm_s_scale_is_right_on_a_row_with_a_massive_channel() {
        use crate::backend::{Backend, Prim};
        let b = backend();
        let (rows, h) = (64usize, 896usize);
        let mut rng = Lcg(20_261_209);
        let mut x = rng.f32s(rows * h, 2.0);
        for r in 0..rows {
            x[r * h + (r * 37) % h] = 300.0 + 20.0 * r as f32;
        }
        let w: Vec<f32> = rng.f32s(h, 0.5).iter().map(|v| 1.0 + v).collect();
        let xv = f32s(&x, &[rows as i32, h as i32]);
        let wv = f32s(&w, &[h as i32]);
        let rms = read(&b.run(&Prim::RmsNorm { eps: 1e-6 }, &[&xv, &wv]).unwrap());
        let ln = read(&b.run(&Prim::LayerNorm { eps: 1e-5 }, &[&xv, &wv]).unwrap());
        for (what, got) in [("rms_norm", &rms), ("layer_norm", &ln)] {
            let mut worst = 0f64;
            for r in 0..rows {
                let row: Vec<f64> = x[r * h..(r + 1) * h].iter().map(|&v| v as f64).collect();
                let (shift, eps) = if what == "rms_norm" { (0.0, 1e-6) } else { (row.iter().sum::<f64>() / h as f64, 1e-5f32 as f64) };
                let var = row.iter().map(|v| (v - shift).powi(2)).sum::<f64>() / h as f64;
                let scale = 1.0 / (var + eps).sqrt();
                // got = (1 + bias) e + c w: the scale and, for layer_norm,
                // the mean's rounding, fitted by least squares over the row
                // but its massive channel, whose own roundings would lead
                let (mut see, mut sew, mut sww, mut sge, mut sgw) = (0f64, 0f64, 0f64, 0f64, 0f64);
                for j in (0..h).filter(|&j| j != (r * 37) % h) {
                    let e = (row[j] - shift) * scale * w[j] as f64;
                    let (g, wj) = (got[r * h + j] as f64 - e, w[j] as f64 * scale);
                    see += e * e;
                    sew += e * wj;
                    sww += wj * wj;
                    sge += g * e;
                    sgw += g * wj;
                }
                let bias = if what == "rms_norm" { sge / see } else { (sge * sww - sgw * sew) / (see * sww - sew * sew) };
                // in ulps of the f32 scale
                let ulp = {
                    let s32 = scale as f32;
                    (f32::from_bits(s32.to_bits() + 1) - s32) as f64
                };
                worst = worst.max(bias.abs() * scale / ulp);
            }
            eprintln!("{what}: worst row's scale {worst:.2} ulp");
            // An unfused `fma` (lavapipe's) leaves the Newton step's
            // residual rounded, and the scale an ulp and a half off.
            let bound = if b.0.info.device_type == wgpu::DeviceType::Cpu { 2.0 } else { 0.75 };
            assert!(worst < bound, "{what}: a row's scale off by {worst:.2} ulp");
        }
    }

    /// The rows a trained language model gives, over Qwen's vocabulary,
    /// against f64 (wgsl.rs, `EXP_SUM`): a near-certain target, whose
    /// gradient `p - 1` and loss are all in the small terms the 1 at the
    /// maximum would round away; and a second large term with tiny ones
    /// behind it, which a thread's plain running sum drops one by one.
    #[test]
    fn softmax_and_cross_entropy_keep_what_a_confident_row_is_made_of() {
        use crate::backend::{Backend, Prim};
        let b = backend();
        let v = 151_936usize;
        let mut rng = Lcg(20_261_208);
        let mut logits = Vec::with_capacity(3 * v);
        // 0: confident, p(target) about 1 - 1e-4
        logits.extend(rng.f32s(v, 2.0).iter().map(|x| x - 21.0));
        // 1: the maximum, a second term at -0.5, the rest e^-18 each
        logits.extend(rng.f32s(v, 0.5).iter().map(|x| x - 18.0));
        // 2: a flat row, for the scale of every probability
        logits.extend(rng.f32s(v, 3.0));
        let targets = [777i32, 5, 151_000];
        logits[777] = 0.0;
        logits[v + 5] = 0.0;
        logits[v + 100_003] = -0.5;
        let lv = f32s(&logits, &[3, v as i32]);
        let tv = i32s(&targets, &[3]);
        let g = [1.0f32, 1.0, 1.0];
        let sm = read(&b.run(&Prim::Softmax { axis: -1 }, &[&lv]).unwrap());
        let ce = read(&b.run(&Prim::CrossEntropy, &[&lv, &tv]).unwrap());
        let dl = read(&b.run(&Prim::CrossEntropyBackward, &[&lv, &tv, &f32s(&g, &[3])]).unwrap());
        for r in 0..3 {
            let row = &logits[r * v..(r + 1) * v];
            let m = row.iter().cloned().fold(f32::MIN, f32::max) as f64;
            let z: f64 = row.iter().map(|&x| (x as f64 - m).exp()).sum();
            let t = targets[r] as usize;
            let loss = z.ln() + m - row[t] as f64;
            assert!(((ce[r] as f64 - loss) / loss).abs() < 1e-5, "row {r} loss {} want {loss:e}", ce[r]);
            let (mut d2, mut g2, mut s2, mut p2) = (0f64, 0f64, 0f64, 0f64);
            for j in 0..v {
                let p = (row[j] as f64 - m).exp() / z;
                let want = p - if j == t { 1.0 } else { 0.0 };
                d2 += (dl[r * v + j] as f64 - want).powi(2);
                g2 += want * want;
                s2 += (sm[r * v + j] as f64 - p).powi(2);
                p2 += p * p;
            }
            let (e_grad, e_soft) = ((d2 / g2).sqrt(), (s2 / p2).sqrt());
            assert!(e_grad < 3e-7, "row {r}: cross-entropy gradient off by {e_grad:.2e}");
            assert!(e_soft < 3e-7, "row {r}: softmax off by {e_soft:.2e}");
            let want_t = (row[t] as f64 - m).exp() / z - 1.0;
            let e_t = ((dl[r * v + t] as f64 - want_t) / want_t).abs();
            assert!(e_t < 1e-5, "row {r}: p - 1 at the target off by {e_t:.2e}");
        }
    }

    /// The fused SwiGLU (`Prim::SiluMul` and its two gradients) rounds as
    /// the prims it stands for and their rules round, bit for bit: that is
    /// what lets the plan make it without a graph meaning anything else.
    /// Over the range sigmoid saturates in and past it (±88, ±104, ±inf),
    /// and zeros of both signs.
    #[test]
    fn the_fused_swiglu_rounds_as_its_prims() {
        let b = backend();
        let mut rng = Lcg(20_261_209);
        let n = 4099;
        let mut x = rng.f32s(n, 12.0);
        let specials = [0.0, -0.0, 88.8, -88.8, 104.0, -104.0, 30.0, -30.0, 1e-30, -1e-30, f32::INFINITY, f32::NEG_INFINITY];
        x[..specials.len()].copy_from_slice(&specials);
        let (x, y, g) = (f32s(&x, &[n as i32]), f32s(&rng.f32s(n, 3.0), &[n as i32]), f32s(&rng.f32s(n, 1.0), &[n as i32]));
        let u = |p: Prim, v: &Val| b.run(&p, &[v]).unwrap();
        let mul = |p: &Val, q: &Val| b.run(&Prim::Mul, &[p, q]).unwrap();
        // The three ops, and the rules of autodiff.rs (Mul's, and Sigmoid's
        // g (s (-(s - 1)))), with x's two contributions added.
        let s = u(Prim::Sigmoid, &x);
        let a = mul(&x, &s);
        let z = mul(&a, &y);
        let da = mul(&g, &y);
        let dy = mul(&g, &a);
        let om = u(Prim::Neg, &u(Prim::AddScalar(-1.0), &s));
        let dx = b.run(&Prim::Add, &[&mul(&da, &s), &mul(&mul(&da, &x), &mul(&s, &om))]).unwrap();
        let fused = [
            ("forward", b.run(&Prim::SiluMul, &[&x, &y]).unwrap(), z),
            ("by x", b.run(&Prim::SiluMulGradX, &[&x, &y, &g]).unwrap(), dx),
            ("by y", b.run(&Prim::SiluMulGradY, &[&x, &g]).unwrap(), dy),
        ];
        for (what, got, want) in fused {
            for (i, (p, q)) in read(&got).iter().zip(read(&want)).enumerate() {
                assert!(
                    p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan()),
                    "{what}: element {i}: {p:e} where the prims give {q:e}"
                );
            }
        }
    }

    /// GeGLU's `gelu(x) · y` (`Prim::GeluMul` and its gradients) the same
    /// way, against Gelu's prim and its rule in autodiff.rs: Φ through erf,
    /// φ through exp, each a prim of its own.
    #[test]
    fn the_fused_geglu_rounds_as_its_prims() {
        let b = backend();
        let mut rng = Lcg(20_261_210);
        let n = 4099;
        let mut x = rng.f32s(n, 9.0);
        let specials = [0.0, -0.0, 5.5, -5.5, 13.0, -13.0, 30.0, -30.0, 1e-30, -1e-30, f32::INFINITY, f32::NEG_INFINITY];
        x[..specials.len()].copy_from_slice(&specials);
        let (x, y, g) = (f32s(&x, &[n as i32]), f32s(&rng.f32s(n, 3.0), &[n as i32]), f32s(&rng.f32s(n, 1.0), &[n as i32]));
        let u = |p: Prim, v: &Val| b.run(&p, &[v]).unwrap();
        let bin = |p: Prim, l: &Val, r: &Val| b.run(&p, &[l, r]).unwrap();
        let gl = u(Prim::Gelu, &x);
        let z = bin(Prim::Mul, &gl, &y);
        let dg = bin(Prim::Mul, &g, &y);
        let dy = bin(Prim::Mul, &g, &gl);
        let inner = u(Prim::DivScalar(std::f32::consts::SQRT_2), &x);
        let cdf = u(Prim::MulScalar(0.5), &u(Prim::AddScalar(1.0), &u(Prim::Erf, &inner)));
        let density = u(
            Prim::MulScalar(1.0 / (2.0 * std::f32::consts::PI).sqrt()),
            &u(Prim::Exp, &u(Prim::MulScalar(-0.5), &u(Prim::Square, &x))),
        );
        let dx = bin(Prim::Mul, &dg, &bin(Prim::Add, &cdf, &bin(Prim::Mul, &x, &density)));
        let fused = [
            ("forward", b.run(&Prim::GeluMul, &[&x, &y]).unwrap(), z),
            ("by x", b.run(&Prim::GeluMulGradX, &[&x, &y, &g]).unwrap(), dx),
            ("by y", b.run(&Prim::GeluMulGradY, &[&x, &g]).unwrap(), dy),
        ];
        for (what, got, want) in fused {
            for (i, (p, q)) in read(&got).iter().zip(read(&want)).enumerate() {
                assert!(
                    p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan()),
                    "{what}: element {i}: {p:e} where the prims give {q:e}"
                );
            }
        }
    }

    /// A long K is split into parts summed apart (`split_k`): the part
    /// boundaries, a K that is not a multiple of 16 (the scalar loads) and
    /// one that is (the vector loads of a full 128 × 128 tile), every
    /// layout, and a batch that is not folded, so `wg.z` carries both the
    /// part and the batch entry. The thin products of a LoRA go to the
    /// 64 × 64 kernel and are split to fill the device (`fill_parts`), K
    /// short as it is. Against the host in f64.
    #[test]
    fn a_long_k_is_split_and_every_part_lands() {
        let b = backend();
        let mut rng = Lcg(20_261_207);
        for (batch, m, k, n) in [
            (1usize, 70usize, 20_001usize, 65usize),
            (1, 128, 12_288, 128),
            (2, 64, 9_000, 72),
            (1, 1024, 896, 8),
            (1, 8, 1_000, 900),
            (2, 8, 130, 128),
        ] {
            let a = rng.f32s(batch * m * k, 1.0);
            let w = rng.f32s(batch * k * n, 1.0);
            let mut want = vec![0f64; batch * m * n];
            for bi in 0..batch {
                for i in 0..m {
                    for t in 0..k {
                        let x = a[bi * m * k + i * k + t] as f64;
                        let row = &w[bi * k * n + t * n..bi * k * n + (t + 1) * n];
                        for (j, y) in row.iter().enumerate() {
                            want[bi * m * n + i * n + j] += x * *y as f64;
                        }
                    }
                }
            }
            let scale = want.iter().fold(0f64, |s, v| s.max(v.abs()));
            // The transposed copies, for the T layouts.
            let mut at = vec![0f32; a.len()];
            let mut wt = vec![0f32; w.len()];
            for bi in 0..batch {
                for i in 0..m {
                    for t in 0..k {
                        at[bi * m * k + t * m + i] = a[bi * m * k + i * k + t];
                    }
                }
                for t in 0..k {
                    for j in 0..n {
                        wt[bi * k * n + j * k + t] = w[bi * k * n + t * n + j];
                    }
                }
            }
            let shape = |r: usize, c: usize| -> Vec<i32> {
                if batch > 1 { vec![batch as i32, r as i32, c as i32] } else { vec![r as i32, c as i32] }
            };
            let (a_mk, a_km) = (f32s(&a, &shape(m, k)), f32s(&at, &shape(k, m)));
            let (w_kn, w_nk) = (f32s(&w, &shape(k, n)), f32s(&wt, &shape(n, k)));
            for (layout, ta, tb, x, y) in [
                ("NN", false, false, &a_mk, &w_kn),
                ("TN", true, false, &a_km, &w_kn),
                ("NT", false, true, &a_mk, &w_nk),
                ("TT", true, true, &a_km, &w_nk),
            ] {
                let got = b.binary(Prim::Matmul { ta, tb }, x, y).unwrap();
                assert_eq!(got.shape(), &shape(m, n)[..], "{layout}");
                for (i, (g, w)) in read(&got).iter().zip(&want).enumerate() {
                    assert!(
                        (*g as f64 - w).abs() <= 1e-5 * scale,
                        "[{batch}×]{m}×{k}×{n} {layout}: element {i}: {g} vs {w} (scale {scale})"
                    );
                }
            }
        }
    }

    /// A linear layer's weight gradient, asked for in the weight's own
    /// layout (`gᵀ @ x`, then the transpose rule's transpose back) is the
    /// same numbers as the transpose of `xᵀ @ g`, bit for bit, and is a
    /// contiguous array rather than a transposed view
    /// (`autodiff::contiguous_weight_grad`).
    #[test]
    fn a_weights_gradient_in_its_own_layout_is_the_same_numbers_contiguous() {
        let b = backend();
        let normal = |seed: u64, shape: &[i32]| {
            let key = b.random_key(seed).unwrap();
            b.run(&Prim::Normal { shape: shape.to_vec(), loc: 0.0, scale: 1.0 }, &[&key]).unwrap()
        };
        // rows, in, out: small and odd, thin (a LoRA's rank), and the
        // training shapes.
        for (rows, k, n) in [(13, 7, 5), (64, 8, 896), (1024, 896, 896), (1024, 896, 4864), (1024, 4864, 896)] {
            let x = normal(1, &[rows, k]);
            let g = normal(2, &[rows, n]);
            let t = |v: &_| b.unary(Prim::Transpose(vec![1, 0]), v).unwrap();
            let before = t(&b.binary(Prim::Matmul { ta: true, tb: false }, &x, &g).unwrap());
            let after = t(&t(&b.binary(Prim::Matmul { ta: true, tb: false }, &g, &x).unwrap()));
            assert_eq!(after.shape(), &[n, k][..]);
            assert!(!before.is_contiguous(), "{rows}x{k}x{n}: the old way was a view");
            assert!(after.is_contiguous(), "{rows}x{k}x{n}: the new way is not a view");
            let (want, got) = (read(&t(&before)), read(&t(&after)));
            // Compared as `[k, n]`, the layout the graph sees, to the bit.
            assert!(
                want.iter().zip(&got).all(|(w, g)| w.to_bits() == g.to_bits()),
                "{rows}x{k}x{n}: the gradient differs between the two layouts"
            );
        }
    }

    /// A gradient flowing back through a bf16 model is small: the loss is a
    /// mean, so a logit's gradient is 1e-3 / tokens and a deep layer's
    /// smaller still, below f16's normal range (6e-5) and down to its
    /// subnormals (6e-8). The matrix cores take f16 operands, so the kernel
    /// must scale such a row up before staging it and down after, or the
    /// product is of zeros (found 2026-12-06: a bf16 LoRA learned at a third
    /// of the f32 rate).
    #[test]
    fn the_cooperative_gemm_keeps_operands_below_f16s_range() {
        let b = backend();
        if !b.0.coop {
            eprintln!("no cooperative matrices here; skipped");
            return;
        }
        let normal = |seed: u64, shape: &[i32], scale: f32| {
            let key = b.random_key(seed).unwrap();
            b.run(
                &Prim::Normal {
                    shape: shape.to_vec(),
                    loc: 0.0,
                    scale,
                },
                &[&key],
            )
            .unwrap()
        };
        let half = |v: &Val| b.cast(v, Dtype::Bfloat16).unwrap();
        for (m, k, n, sa, sw) in [
            (384, 256, 1152, 1e-7, 1.0),
            (384, 256, 1152, 1.0, 1e-7),
            (300, 200, 1100, 1e-9, 3e-2),
            (1023, 8, 896, 2e-6, 1.0),
        ] {
            let (a32, w32) = (normal(1, &[m, k], sa), normal(2, &[k, n], sw));
            let (a16, w16) = (half(&a32), half(&w32));
            let want = read(
                &b.matmul(
                    &b.cast(&a16, Dtype::Float32).unwrap(),
                    &b.cast(&w16, Dtype::Float32).unwrap(),
                )
                .unwrap(),
            );
            let scale = want.iter().fold(0f32, |s, w| s.max(w.abs()));
            let check = |what: &str, got: &Val| {
                let got = read(&b.cast(got, Dtype::Float32).unwrap());
                let worst = got
                    .iter()
                    .zip(&want)
                    .map(|(g, w)| (g - w).abs())
                    .fold(0f32, f32::max);
                assert!(
                    worst <= 1e-2 * scale,
                    "{what} ({m}x{k}x{n}, a {sa:e}, w {sw:e}): worst |Δ| {worst} against a scale of {scale}"
                );
            };
            check("NN", &b.matmul(&a16, &w16).unwrap());
            let at = b
                .unary(Prim::Transpose(vec![1, 0]), &half(&b.unary(Prim::Transpose(vec![1, 0]), &a32).unwrap()))
                .unwrap();
            let wt = b
                .unary(Prim::Transpose(vec![1, 0]), &half(&b.unary(Prim::Transpose(vec![1, 0]), &w32).unwrap()))
                .unwrap();
            check("TN", &b.matmul(&at, &w16).unwrap());
            check("NT", &b.matmul(&a16, &wt).unwrap());
        }
    }

    /// The matrix-core GEMM against the f32 one, in every layout and with
    /// a folded batch: its operands are f16, so to f16's grain of the
    /// operands (2^-11 relative, summed over K with random signs). Skipped
    /// where the device has no matrix cores (lavapipe).
    #[test]
    fn the_cooperative_gemm_agrees_with_the_f32_one() {
        let b = backend();
        if !b.0.coop {
            eprintln!("skipped: {} has no cooperative matrices", b.0.info.name);
            return;
        }
        let normal = |seed: u64, shape: &[i32]| {
            let key = b.random_key(seed).unwrap();
            b.run(
                &Prim::Normal {
                    shape: shape.to_vec(),
                    loc: 0.0,
                    scale: 1.0,
                },
                &[&key],
            )
            .unwrap()
        };
        // Two problems: one with edge tiles and an unaligned K (the checked
        // loads), one of whole aligned tiles (the vector loads). The last
        // two split K into parts (`split_k`), one with a short last part.
        for (m, k, n) in [(300, 200, 1100), (384, 256, 1152), (1023, 8, 896), (897, 1024, 8), (9, 1024, 896), (39, 8, 39), (129, 9000, 136), (384, 12288, 256)] {
            let a32 = normal(1, &[m, k]);
            let w32 = normal(2, &[k, n]);
            let want = read(&b.matmul(&a32, &w32).unwrap());
            // The same numbers as bf16 take the matrix cores; what f16 rounding
            // of the operands costs is bounded by the operands' own grain.
            let check = |what: &str, got: &[f32]| {
                assert_eq!(got.len(), want.len(), "{what}");
                let scale = want.iter().fold(0f32, |s, w| s.max(w.abs()));
                let worst = got
                    .iter()
                    .zip(&want)
                    .map(|(g, w)| (g - w).abs())
                    .fold(0f32, f32::max);
                assert!(
                    worst <= 2e-2 * scale,
                    "{what}: worst |Δ| {worst} against a scale of {scale}"
                );
            };
            let half = |v: &Val| b.cast(v, Dtype::Bfloat16).unwrap();
            let (a16, w16) = (half(&a32), half(&w32));
            let want_bf16 = read(
                &b.cast(
                    &b.matmul(
                        &b.cast(&a16, Dtype::Float32).unwrap(),
                        &b.cast(&w16, Dtype::Float32).unwrap(),
                    )
                    .unwrap(),
                    Dtype::Float32,
                )
                .unwrap(),
            );
            let got = read(
                &b.cast(&b.matmul(&a16, &w16).unwrap(), Dtype::Float32)
                    .unwrap(),
            );
            // Against the f32 product of the same bf16 operands: only the f16
            // staging and the accumulation order differ, both below bf16's grain
            // of the result.
            let scale = want_bf16.iter().fold(0f32, |s, w| s.max(w.abs()));
            let worst = got
                .iter()
                .zip(&want_bf16)
                .map(|(g, w)| (g - w).abs())
                .fold(0f32, f32::max);
            assert!(
                worst <= 1e-2 * scale,
                "bf16 NN: worst |Δ| {worst} against a scale of {scale}"
            );
            check("bf16 NN vs f32", &got);
            let at = b
                .unary(
                    Prim::Transpose(vec![1, 0]),
                    &half(&b.unary(Prim::Transpose(vec![1, 0]), &a32).unwrap()),
                )
                .unwrap();
            let wt = b
                .unary(
                    Prim::Transpose(vec![1, 0]),
                    &half(&b.unary(Prim::Transpose(vec![1, 0]), &w32).unwrap()),
                )
                .unwrap();
            check(
                "bf16 TN",
                &read(
                    &b.cast(&b.matmul(&at, &w16).unwrap(), Dtype::Float32)
                        .unwrap(),
                ),
            );
            check(
                "bf16 NT",
                &read(
                    &b.cast(&b.matmul(&a16, &wt).unwrap(), Dtype::Float32)
                        .unwrap(),
                ),
            );
            check(
                "bf16 TT",
                &read(
                    &b.cast(&b.matmul(&at, &wt).unwrap(), Dtype::Float32)
                        .unwrap(),
                ),
            );
            let batched = b
                .unary(Prim::Reshape(vec![3, (m / 3), k]), &a16)
                .unwrap();
            check(
                "bf16 folded batch",
                &read(
                    &b.cast(&b.matmul(&batched, &w16).unwrap(), Dtype::Float32)
                        .unwrap(),
                ),
            );
        }
    }

    #[test]
    fn scatter_add_sums_repeated_ids_in_order() {
        let b = backend();
        let table = f32s(&[0.0; 6], &[3, 2]);
        let ids = i32s(&[2, 0, 2], &[3]);
        let g = f32s(&[1., 2., 3., 4., 5., 6.], &[3, 2]);
        let out = read(
            &b.run(&Prim::ScatterAdd { axis: 0 }, &[&table, &ids, &g])
                .unwrap(),
        );
        assert_eq!(out, vec![3., 4., 0., 0., 6., 8.]);
    }

    #[test]
    fn a_buffer_past_a_gibibyte_is_placed_and_filled() {
        let b = backend();
        let n = 300_000_000i32; // 1.2 GB of f32
        if (n as u64 * 4) > b.0.limits.max_storage_buffer_binding_size {
            eprintln!(
                "skipped: this adapter binds at most {} bytes",
                b.0.limits.max_storage_buffer_binding_size
            );
            return;
        }
        let ones = b
            .run(
                &Prim::Ones {
                    shape: vec![n],
                    dtype: Dtype::Float32,
                },
                &[],
            )
            .unwrap();
        let total = b.item(&b.sum_all(&ones).unwrap()).unwrap();
        assert!((total - n as f32).abs() / (n as f32) < 1e-6, "{total}");
    }
}

#[cfg(test)]
mod precision_probe {
    //! Not a test of correctness: a measurement of how far the GEMM's f32
    //! accumulation is from f64, beside two host orders. Run with
    //! `cargo test --features wgpu precision_probe -- --nocapture --ignored`.
    use crate::backend::testing::{backend, f32s, read};
    use crate::backend::Ops;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn normal(&mut self) -> f64 {
            let (u, v) = (self.next().max(1e-300), self.next());
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        }
    }

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    /// The driver's own transcendental functions against f64, in units in
    /// the last place of the f32 answer: what WGSL allows is wide (exp
    /// 3 + 2|x| ulp, log 2^-21 absolute near 1), and the prelude replaces
    /// a function where the driver's is not good enough.
    #[test]
    #[ignore]
    fn unary_functions_in_ulps() {
        use crate::backend::{Backend, Prim};
        let b = backend();
        let mut rng = Lcg(9);
        let ulps = |got: f32, exact: f64| {
            let e = exact as f32;
            let ulp = (f32::from_bits(e.abs().to_bits() + 1) - e.abs()) as f64;
            (got as f64 - exact).abs() / ulp.max(f32::MIN_POSITIVE as f64)
        };
        type F = fn(f64) -> f64;
        let cases: [(&str, Prim, f64, f64, F); 9] = [
            ("exp  [-30, 0]", Prim::Exp, -30.0, 0.0, f64::exp),
            ("exp  [-1, 1]", Prim::Exp, -1.0, 1.0, f64::exp),
            ("exp  [0, 80]", Prim::Exp, 0.0, 80.0, f64::exp),
            ("log  [0.5, 2]", Prim::Log, 0.5, 2.0, f64::ln),
            ("log  [1e-6, 1e6]", Prim::Log, 1e-6, 1e6, f64::ln),
            ("sqrt [1e-6, 1e6]", Prim::Sqrt, 1e-6, 1e6, f64::sqrt),
            ("rsqrt [1e-6, 1e6]", Prim::Rsqrt, 1e-6, 1e6, |x| 1.0 / x.sqrt()),
            ("sigmoid [-20, 20]", Prim::Sigmoid, -20.0, 20.0, |x| 1.0 / (1.0 + (-x).exp())),
            ("tanh [-5, 5]", Prim::Tanh, -5.0, 5.0, f64::tanh),
        ];
        for (label, prim, lo, hi, exact) in cases {
            let xs: Vec<f32> = (0..200_000).map(|_| (lo + (hi - lo) * rng.next()) as f32).collect();
            let got = read(&b.run(&prim, &[&f32s(&xs, &[xs.len() as i32])]).unwrap());
            let mut e: Vec<f64> = xs.iter().zip(&got).map(|(&x, &g)| ulps(g, exact(x as f64))).collect();
            e.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("{label:20} ulps: median {:6.2}  p99 {:7.2}  max {:8.2}", e[e.len() / 2], e[e.len() * 99 / 100], e[e.len() - 1]);
        }
        // and a / b, which WGSL allows 2.5 ulp
        let n = 200_000usize;
        let xs: Vec<f32> = (0..n).map(|_| (1e-3 + 1e3 * rng.next()) as f32).collect();
        let ys: Vec<f32> = (0..n).map(|_| (1e-3 + 1e3 * rng.next()) as f32).collect();
        let got = read(&b.run(&Prim::Div, &[&f32s(&xs, &[n as i32]), &f32s(&ys, &[n as i32])]).unwrap());
        let mut e: Vec<f64> = (0..n).map(|i| ulps(got[i], xs[i] as f64 / ys[i] as f64)).collect();
        e.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("{:20} ulps: median {:6.2}  p99 {:7.2}  max {:8.2}", "div", e[n / 2], e[n * 99 / 100], e[n - 1]);
    }

    /// A GEMM over Qwen's vocabulary (K = 151936) against f64, as the
    /// head's gradient is: run once as it is and once with
    /// `TOROBI_WGPU_SPLIT_K=0`, and with `TOROBI_WGPU_GEMM=coop` for the
    /// matrix cores (whose f16 staging is then in the number too).
    #[test]
    #[ignore]
    fn a_long_k_gemm_against_f64() {
        let b = backend();
        let mut rng = Lcg(11);
        let (m, k, n) = (128usize, 151_936usize, 128usize);
        let a: Vec<f32> = (0..m * k).map(|_| rng.normal() as f32).collect();
        let w: Vec<f32> = (0..k * n).map(|_| rng.normal() as f32).collect();
        let got = read(&b.matmul(&f32s(&a, &[m as i32, k as i32]), &f32s(&w, &[k as i32, n as i32])).unwrap());
        let (mut e2, mut x2) = (0f64, 0f64);
        for i in 0..m {
            for j in 0..n {
                let exact: f64 = (0..k).map(|t| a[i * k + t] as f64 * w[t * n + j] as f64).sum();
                e2 += (got[i * n + j] as f64 - exact).powi(2);
                x2 += exact * exact;
            }
        }
        println!("gemm {m} x {k} x {n}: rel L2 error {:.2e}", (e2 / x2).sqrt());
    }

    /// The other places a step sums or rounds, against f64: exp (WGSL
    /// allows 3 + 2|x| ulp), a softmax over Qwen's vocabulary, rms_norm
    /// over its hidden width, a sum over the leading axis (a bias or a
    /// gradient over tokens, `reduce_columns`), and the cross-entropy.
    /// Each beside the same thing done on the host in f32, sequentially.
    #[test]
    #[ignore]
    fn reductions_error_against_f64() {
        use crate::backend::{Backend, Prim};
        let b = backend();
        let mut rng = Lcg(5);
        let rel = |got: f32, exact: f64| (got as f64 - exact).abs() / exact.abs().max(1e-30);

        // exp over the range a softmax feeds it.
        let xs: Vec<f32> = (0..100_000).map(|_| (-30.0 * rng.next()) as f32).collect();
        let got = read(&b.run(&Prim::Exp, &[&f32s(&xs, &[xs.len() as i32])]).unwrap());
        let e_gpu: Vec<f64> = xs.iter().zip(&got).map(|(&x, &g)| rel(g, (x as f64).exp())).collect();
        let e_host: Vec<f64> = xs.iter().map(|&x| rel(x.exp(), (x as f64).exp())).collect();
        println!("exp on [-30, 0]: median rel error wgpu {:.2e} (max {:.2e})  host f32 {:.2e} (max {:.2e})",
                 median(e_gpu.clone()), e_gpu.iter().cloned().fold(0.0, f64::max),
                 median(e_host.clone()), e_host.iter().cloned().fold(0.0, f64::max));

        // softmax and cross-entropy over the vocabulary: logits ~ N(0, 3).
        let (rows, v) = (8usize, 151_936usize);
        let logits: Vec<f32> = (0..rows * v).map(|_| (rng.normal() * 3.0) as f32).collect();
        let lv = f32s(&logits, &[rows as i32, v as i32]);
        let sm = read(&b.run(&Prim::Softmax { axis: -1 }, &[&lv]).unwrap());
        let targets: Vec<i32> = (0..rows).map(|r| (r * 7919 % v) as i32).collect();
        let ce = read(&b.run(&Prim::CrossEntropy, &[&lv, &crate::backend::testing::i32s(&targets, &[rows as i32])]).unwrap());
        let (mut e_sm, mut e_sm_host, mut e_ce, mut e_ce_host) = (vec![], vec![], vec![], vec![]);
        for r in 0..rows {
            let row = &logits[r * v..(r + 1) * v];
            let m = row.iter().cloned().fold(f32::MIN, f32::max);
            let s64: f64 = row.iter().map(|&x| ((x - m) as f64).exp()).sum();
            let s32 = row.iter().fold(0f32, |s, &x| s + (x - m).exp());
            for j in (0..v).step_by(97) {
                let exact = ((row[j] - m) as f64).exp() / s64;
                e_sm.push(rel(sm[r * v + j], exact));
                e_sm_host.push(rel((row[j] - m).exp() / s32, exact));
            }
            let t = targets[r] as usize;
            let exact = s64.ln() + m as f64 - row[t] as f64;
            e_ce.push(rel(ce[r], exact));
            e_ce_host.push(rel(s32.ln() + m - row[t], exact));
        }
        println!("softmax [{rows}, {v}]: median rel error wgpu {:.2e}  host sequential {:.2e}", median(e_sm), median(e_sm_host));
        println!("cross-entropy [{rows}, {v}]: median rel error wgpu {:.2e}  host sequential {:.2e}", median(e_ce), median(e_ce_host));

        // rms_norm over Qwen's hidden width, with a few massive channels.
        let (rows, h) = (1024usize, 896usize);
        let mut x: Vec<f32> = (0..rows * h).map(|_| rng.normal() as f32).collect();
        for r in 0..rows { x[r * h + 3] *= 300.0; }
        let w: Vec<f32> = (0..h).map(|_| (1.0 + 0.1 * rng.normal()) as f32).collect();
        let got = read(&b.run(&Prim::RmsNorm { eps: 1e-6 }, &[&f32s(&x, &[rows as i32, h as i32]), &f32s(&w, &[h as i32])]).unwrap());
        let (mut e_rms, mut e_rms_host) = (vec![], vec![]);
        for r in 0..rows {
            let row = &x[r * h..(r + 1) * h];
            let ms64: f64 = row.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>() / h as f64;
            let ms32 = row.iter().fold(0f32, |s, &a| s + a * a) / h as f32;
            for j in (0..h).step_by(13) {
                let exact = row[j] as f64 / (ms64 + 1e-6).sqrt() * w[j] as f64;
                e_rms.push(rel(got[r * h + j], exact));
                e_rms_host.push(rel(row[j] / (ms32 + 1e-6).sqrt() * w[j], exact));
            }
        }
        println!("rms_norm [{rows}, {h}]: median rel error wgpu {:.2e}  host sequential {:.2e}", median(e_rms), median(e_rms_host));

        // a sum over the leading axis: a gradient summed over 2048 tokens.
        let (t, c) = (2048usize, 896usize);
        let g: Vec<f32> = (0..t * c).map(|_| rng.normal() as f32).collect();
        let got = read(&b.run(&Prim::Sum { axes: Some(vec![0]), keepdims: false }, &[&f32s(&g, &[t as i32, c as i32])]).unwrap());
        let (mut e_sum, mut e_sum_host) = (vec![], vec![]);
        for j in 0..c {
            let exact: f64 = (0..t).map(|i| g[i * c + j] as f64).sum();
            let seq = (0..t).fold(0f32, |s, i| s + g[i * c + j]);
            e_sum.push(rel(got[j], exact));
            e_sum_host.push(rel(seq, exact));
        }
        println!("sum over 2048 leading rows, 896 columns: median rel error wgpu {:.2e}  host sequential {:.2e}", median(e_sum), median(e_sum_host));
    }

    #[test]
    #[ignore]
    fn gemm_error_against_f64() {
        let b = backend();
        for (m, k, n, massive) in [(1024, 896, 896, true), (1024, 896, 896, false), (1024, 4864, 896, true)] {
            let mut rng = Lcg(7);
            let mut a: Vec<f32> = (0..m * k).map(|_| rng.normal() as f32).collect();
            if massive {
                // Qwen-like rows: a few channels hundreds of times the rest.
                for row in 0..m {
                    for c in [3usize, 171, 509] {
                        a[row * k + c] *= 300.0;
                    }
                }
            }
            let w: Vec<f32> = (0..k * n).map(|_| (rng.normal() * 0.02) as f32).collect();
            let got = read(&b.matmul(&f32s(&a, &[m as i32, k as i32]), &f32s(&w, &[k as i32, n as i32])).unwrap());
            let (mut e_gpu, mut e_seq, mut e_pair) = (vec![], vec![], vec![]);
            let mut rng2 = Lcg(11);
            for _ in 0..4000 {
                let i = (rng2.next() * m as f64) as usize;
                let j = (rng2.next() * n as f64) as usize;
                let exact: f64 = (0..k).map(|t| a[i * k + t] as f64 * w[t * n + j] as f64).sum();
                let seq = (0..k).fold(0f32, |s, t| s + a[i * k + t] * w[t * n + j]);
                // Pairwise over blocks of 32, as a vectorised host dot would.
                let pair = (0..k).step_by(32).map(|s0| (s0..(s0 + 32).min(k)).fold(0f32, |s, t| s + a[i * k + t] * w[t * n + j])).fold(0f32, |s, p| s + p);
                let scale = exact.abs().max(1e-30);
                e_gpu.push((got[i * n + j] as f64 - exact).abs() / scale);
                e_seq.push((seq as f64 - exact).abs() / scale);
                e_pair.push((pair as f64 - exact).abs() / scale);
            }
            println!("m={m} k={k} n={n} massive={massive}: median relative error  wgpu {:.2e}  host sequential {:.2e}  host pairwise(32) {:.2e}", median(e_gpu), median(e_seq), median(e_pair));
        }
    }
}
