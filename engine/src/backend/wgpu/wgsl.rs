//! The kernels, as WGSL made to order (docs/wgpu.md 3.4).
//!
//! Every buffer is bound as `array<u32>` and read through a `load_*`
//! function that knows the dtype: f32 and i32 are bitcasts, bf16 and f16
//! are two to a word and widened on the way in (docs/wgpu.md 3.5), bool is
//! a word that is 0 or not. A kernel computes in one of three types
//! ([`Ct`]) and writes through `encode`, which rounds back to the output's
//! dtype. So one template serves every dtype, and a bf16 model computes in
//! f32 and rounds once per op, which is what MLX does too.
//!
//! The elementwise family ([`elementwise`]) indexes its inputs through
//! strides from `meta`, so a transpose, a slice or a broadcast is a view
//! and costs nothing until something reads it. A 16-bit output is written
//! two elements to a thread, so no two threads share a word.

use anyhow::{bail, Result};

use crate::backend::Dtype;

/// The type a kernel computes in.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Ct {
    F32,
    I32,
    U32,
}

impl Ct {
    /// What values of `dtype` are computed in.
    pub fn of(dtype: Dtype) -> Result<Ct> {
        Ok(match dtype {
            Dtype::Float32 | Dtype::Bfloat16 | Dtype::Float16 => Ct::F32,
            Dtype::Int32 => Ct::I32,
            Dtype::Uint32 | Dtype::Bool => Ct::U32,
            other => bail!("{other:?} is not a dtype the wgpu backend computes in"),
        })
    }

    /// The 32-bit dtype whose words are this type.
    pub fn dtype(self) -> Dtype {
        match self {
            Ct::F32 => Dtype::Float32,
            Ct::I32 => Dtype::Int32,
            Ct::U32 => Dtype::Uint32,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Ct::F32 => "f32",
            Ct::I32 => "i32",
            Ct::U32 => "u32",
        }
    }

    pub fn zero(self) -> &'static str {
        match self {
            Ct::F32 => "0.0",
            Ct::I32 => "0",
            Ct::U32 => "0u",
        }
    }
}

/// Two to a word.
pub fn is_16bit(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Bfloat16 | Dtype::Float16)
}

/// The words `n` elements of `dtype` take.
pub fn words(dtype: Dtype, n: usize) -> usize {
    if is_16bit(dtype) {
        n.div_ceil(2)
    } else {
        n
    }
}

/// `expr`, of type `from`, as type `to`.
fn convert(expr: &str, from: Ct, to: Ct) -> String {
    if from == to {
        expr.to_string()
    } else {
        format!("{}({expr})", to.name())
    }
}

/// `fn NAME(i: u32) -> CT`: element `i` of `buf`, held as `dtype`.
pub fn load(name: &str, buf: &str, dtype: Dtype, ct: Ct) -> Result<String> {
    let (raw, raw_ct) = match dtype {
        Dtype::Float32 => (format!("bitcast<f32>({buf}[i])"), Ct::F32),
        Dtype::Int32 => (format!("bitcast<i32>({buf}[i])"), Ct::I32),
        Dtype::Uint32 => (format!("{buf}[i]"), Ct::U32),
        Dtype::Bool => (format!("u32({buf}[i] != 0u)"), Ct::U32),
        Dtype::Bfloat16 => (
            format!("bitcast<f32>((({buf}[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu) << 16u)"),
            Ct::F32,
        ),
        Dtype::Float16 => (format!("unpack2x16float({buf}[i >> 1u])[i & 1u]"), Ct::F32),
        other => bail!("{other:?} is not a dtype the wgpu backend holds"),
    };
    Ok(format!(
        "fn {name}(i: u32) -> {} {{ return {}; }}\n",
        ct.name(),
        convert(&raw, raw_ct, ct)
    ))
}

/// `fn {name}4(i: u32) -> vec4<f32>`: elements `i .. i + 4` of `buf`, for
/// `i` a multiple of 4, in one or two words' reads. The GEMMs' slab loads.
pub fn load4(name: &str, buf: &str, dtype: Dtype) -> Result<String> {
    let body = match dtype {
        Dtype::Float32 => format!("return vec4<f32>(bitcast<f32>({buf}[i]), bitcast<f32>({buf}[i + 1u]), bitcast<f32>({buf}[i + 2u]), bitcast<f32>({buf}[i + 3u]));"),
        Dtype::Bfloat16 => format!(
            "let w0 = {buf}[i >> 1u]; let w1 = {buf}[(i >> 1u) + 1u]; return vec4<f32>(bitcast<f32>(w0 << 16u), bitcast<f32>(w0 & 0xffff0000u), bitcast<f32>(w1 << 16u), bitcast<f32>(w1 & 0xffff0000u));"
        ),
        Dtype::Float16 => format!("let lo = unpack2x16float({buf}[i >> 1u]); let hi = unpack2x16float({buf}[(i >> 1u) + 1u]); return vec4<f32>(lo, hi);"),
        other => bail!("{other:?} is not a dtype a GEMM reads"),
    };
    Ok(format!("fn {name}4(i: u32) -> vec4<f32> {{ {body} }}\n"))
}

/// `fn encode(v: CT) -> u32`: `v` as the word it is held as in `dtype`, or
/// as the low 16 bits of one when `dtype` is 16-bit.
pub fn encode(dtype: Dtype, ct: Ct) -> Result<String> {
    let body = match dtype {
        Dtype::Float32 => format!("bitcast<u32>({})", convert("v", ct, Ct::F32)),
        Dtype::Int32 => format!("bitcast<u32>({})", convert("v", ct, Ct::I32)),
        Dtype::Uint32 => convert("v", ct, Ct::U32),
        Dtype::Bool => format!("u32(v != {})", ct.zero()),
        Dtype::Bfloat16 => format!("f32_to_bf16({})", convert("v", ct, Ct::F32)),
        Dtype::Float16 => format!(
            "(pack2x16float(vec2<f32>({}, 0.0)) & 0xffffu)",
            convert("v", ct, Ct::F32)
        ),
        other => bail!("{other:?} is not a dtype the wgpu backend holds"),
    };
    Ok(format!(
        "fn encode(v: {}) -> u32 {{ return {body}; }}\n",
        ct.name()
    ))
}

/// What every kernel may call.
const PRELUDE: &str = r#"
// f32 to bf16, round to nearest even; a NaN stays a NaN.
fn f32_to_bf16(x: f32) -> u32 {
    let u = bitcast<u32>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) { return ((u >> 16u) | 0x40u) & 0xffffu; }
    let lsb = (u >> 16u) & 1u;
    return ((u + 0x7fffu + lsb) >> 16u) & 0xffffu;
}
// exp to about 1 ulp. The driver's is exp2(x * log2 e), and the rounding
// of that product grows with |x|: 3 ulp at x = -15 and 60 near 80, which
// a softmax and a sigmoid carry into every gradient. Here n = round(x /
// ln 2) comes out exactly, with ln 2 in two parts (Cody and Waite), and
// e^r on |r| <= ln 2 / 2 is Cephes's expf polynomial.
fn exp_f32(x: f32) -> f32 {
    if (x != x) { return x; }
    if (x > 88.72283) { return bitcast<f32>(0x7f800000u); }
    if (x < -103.97208) { return 0.0; }
    let n = round(x * 1.4426950408889634);
    let r = (x - n * 0.693359375) + n * 2.12194440e-4;
    let p = (((((1.9875691500e-4 * r + 1.3981999507e-3) * r + 8.3334519073e-3) * r
        + 4.1665795894e-2) * r + 1.6666665459e-1) * r + 5.0000001201e-1) * r * r + r + 1.0;
    return ldexp(p, i32(n));
}
// log(1 + x) where x may be small: log1p(x) = 2 atanh(x / (2 + x)), the
// odd series through y^9 when |x| < 1/16 (|y| < 1/32, the next term is
// below 1e-14 of y); the driver's log is held only to 2^-21 absolute near
// 1, which is all of a small x.
fn log1p_f32(x: f32) -> f32 {
    if (abs(x) >= 0.0625) { return log(1.0 + x); }
    let y = x / (2.0 + x);
    let y2 = y * y;
    return 2.0 * y * (1.0 + y2 * (0.33333333 + y2 * (0.2 + y2 * (0.14285714 + y2 * 0.11111111))));
}
// a + b and its rounding error (Knuth's TwoSum), for sums that carry
// what they round away. `oz` is 0, but not to the compiler: without the
// xor, Mesa takes `s - a` for `b` and folds the error to 0.
fn two_sum(a: f32, b: f32, oz: u32) -> vec2<f32> {
    let s = bitcast<f32>(bitcast<u32>(a + b) ^ oz);
    // An infinite or NaN sum has no rounding error to carry (and the
    // formula's inf - inf would make one NaN).
    if (!(abs(s) <= 3.4028235e38)) { return vec2<f32>(s, 0.0); }
    let bb = s - a;
    return vec2<f32>(s, (a - (s - bb)) + (b - bb));
}
// The running sum (hi, lo) with x added, and x * x's own rounding when
// `sq`: what a norm's sum of squares carries.
fn acc_add(acc: vec2<f32>, x: f32, oz: u32) -> vec2<f32> {
    let t = two_sum(acc.x, x, oz);
    return finite_acc(t.x, acc.y + t.y);
}
fn finite_acc(hi: f32, lo: f32) -> vec2<f32> {
    if (!(abs(hi) <= 3.4028235e38)) { return vec2<f32>(hi, 0.0); }
    return vec2<f32>(hi, lo);
}
fn acc_add_sq(acc: vec2<f32>, x: f32, oz: u32) -> vec2<f32> {
    let p = x * x;
    let t = two_sum(acc.x, p, oz);
    return finite_acc(t.x, acc.y + t.y + fma(x, x, -p));
}
// The same for (x + x_lo)^2, x_lo what x - mean rounded away: on a massive
// channel that rounding is a part in 1e7 of the variance.
fn acc_add_sq_lo(acc: vec2<f32>, x: f32, x_lo: f32, oz: u32) -> vec2<f32> {
    let p = x * x;
    let t = two_sum(acc.x, p, oz);
    return finite_acc(t.x, acc.y + t.y + fma(x, x, -p) + 2.0 * x * x_lo);
}
// a / b to about half an ulp. The driver's is a * (1 / b), an ulp or more
// off, and a norm's mean puts that on every value of its row; one step on
// the exact remainder fma(-q, b, a) mends it.
fn div_f32(a: f32, b: f32) -> f32 {
    let q = a / b;
    let rb = 1.0 / b;
    if (!(abs(a) < 1.0e38) || !(abs(b) < 1.0e38) || !(abs(q) < 1.0e38) || !(abs(rb) < 1.0e38) || b == 0.0) {
        return q;
    }
    return fma(fma(-q, b, a), rb, q);
}
// 1 / sqrt(a) to about half an ulp: one Newton step on the residual
// 1 - a y^2, with y^2 taken as its rounded value and its error.
fn rsqrt_f32(a: f32) -> f32 {
    let y = inverseSqrt(a);
    let y2 = y * y;
    if (!(a > 0.0) || !(y2 < 1.0e38) || !(y > 0.0)) { return y; }
    let e = fma(-a, y2, 1.0) - a * fma(y, y, -y2);
    return fma(0.5 * y, e, y);
}
// A norm's scale 1 / sqrt(q / n + eps) from the sum q = hi + lo, rounded
// once: the mean and the eps are carried as hi + lo into the Newton step,
// whose residual takes all of them. Rounded at each step instead (the
// division, the add, the root) it is off by up to an ulp.
fn norm_scale(q: vec2<f32>, n: f32, eps: f32, oz: u32) -> f32 {
    let m = q.x / n;
    let m_lo = (fma(-m, n, q.x) + q.y) / n;
    let t = two_sum(m, eps, oz);
    let a = t.x;
    let a_lo = t.y + m_lo;
    let y = inverseSqrt(a);
    let y2 = y * y;
    if (!(a > 0.0) || !(y2 < 1.0e38) || !(y > 0.0)) { return y; }
    let e = fma(-a, y2, 1.0) - a * fma(y, y, -y2) - a_lo * y2;
    return fma(0.5 * y, e, y);
}
// Abramowitz and Stegun 7.1.26: |error| < 1.5e-7 over the line.
// erfc to a relative 1.2e-7 everywhere (Numerical Recipes' erfcc, a
// Chebyshev fit): what gelu's negative side reads, where 1 + erf would
// cancel to nothing.
fn erfc_f32(x: f32) -> f32 {
    let z = abs(x);
    let t = 1.0 / (1.0 + 0.5 * z);
    let ans = t * exp_f32(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
        + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587
        + t * (-0.82215223 + t * 0.17087277)))))))));
    return select(ans, 2.0 - ans, x < 0.0);
}
// erf: its series below 1 (twelve terms are 1e-9 there), which keeps
// erf(1e-4) right to its digits, and 1 - erfc beyond, where erf is at
// least 0.84 and erfc's relative error is absolute enough.
fn erf_f32(x: f32) -> f32 {
    if (abs(x) < 1.0) {
        let x2 = x * x;
        var term = x;
        var sum = x;
        for (var n = 1.0; n < 13.0; n = n + 1.0) {
            term = -term * x2 / n;
            sum = sum + term / (2.0 * n + 1.0);
        }
        return sum * 1.1283791670955126;
    }
    return 1.0 - erfc_f32(x);
}
// gelu as x * Phi(x): the erfc form on the negative side, where
// 1 + erf(x / sqrt 2) would be a difference of nearly equal numbers.
fn gelu_f32(x: f32) -> f32 {
    let u = x * 0.70710678118654752;
    return select(0.5 * x * (1.0 + erf_f32(u)), 0.5 * x * erfc_f32(-u), x < 0.0);
}
// tanh, which the driver may lower through exp and lose near zero: below
// 0.5 as expm1(2x) / (expm1(2x) + 2) with expm1 from its series, beyond
// as 1 - 2 / (exp(2|x|) + 1), which exp's overflow takes to 1.
fn tanh_f32(x: f32) -> f32 {
    let a = abs(x);
    if (a < 0.5) {
        let u = 2.0 * x;
        var term = u;
        var e = u;
        for (var n = 2.0; n < 11.0; n = n + 1.0) {
            term = term * u / n;
            e = e + term;
        }
        return e / (e + 2.0);
    }
    let y = 1.0 - 2.0 / (exp_f32(2.0 * a) + 1.0);
    return select(y, -y, x < 0.0);
}
// sin and cos from their series on [-pi/4, pi/4] after a quadrant
// reduction with pi/2 in two parts: the driver's own sin is 1e-4 off by
// |x| = 12, and 2.5e-8 is what the eighth-degree series leaves.
fn sincos_f32(x: f32) -> vec2<f32> {
    let k = round(x * 0.6366197723675814);
    let r = (x - k * 1.5703125) - k * 0.00048382677235734584;
    let r2 = r * r;
    let s = r * (1.0 - r2 * (0.16666666666666666 - r2 * (0.008333333333333333 - r2 * (0.0001984126984126984 - r2 * 0.0000027557319223985893))));
    let c = 1.0 - r2 * (0.5 - r2 * (0.041666666666666664 - r2 * (0.001388888888888889 - r2 * (0.0000248015873015873 - r2 * 0.00000027557319223985893))));
    let q = u32(i32(k) & 3);
    if (q == 0u) { return vec2<f32>(s, c); }
    if (q == 1u) { return vec2<f32>(c, -s); }
    if (q == 2u) { return vec2<f32>(-s, -c); }
    return vec2<f32>(-c, s);
}
fn sin_f32(x: f32) -> f32 { return sincos_f32(x).x; }
fn cos_f32(x: f32) -> f32 { return sincos_f32(x).y; }
// pow, extended to a negative base with an integral exponent as C's is.
fn pow_f32(a: f32, b: f32) -> f32 {
    if (a >= 0.0) { return pow(a, b); }
    if (b == floor(b)) {
        let p = pow(-a, b);
        return select(p, -p, (i32(b) & 1) != 0);
    }
    return bitcast<f32>(0x7fc00000u);
}
fn mulhilo(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu; let a1 = a >> 16u; let b0 = b & 0xffffu; let b1 = b >> 16u;
    let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(a * b, hi);
}
// Philox 4x32-10 (Salmon et al. 2011): the counter-based generator the
// random prims draw from. A key and a counter name a value; nothing is
// kept between draws.
fn philox(ctr: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
    var c = ctr;
    var k = key;
    for (var r = 0u; r < 10u; r = r + 1u) {
        let m0 = mulhilo(0xD2511F53u, c.x);
        let m1 = mulhilo(0xCD9E8D57u, c.z);
        c = vec4<u32>(m1.y ^ c.y ^ k.x, m1.x, m0.y ^ c.w ^ k.y, m0.x);
        k = vec2<u32>(k.x + 0x9E3779B9u, k.y + 0xBB67AE85u);
    }
    return c;
}
// A draw's word as a number in [0, 1).
fn unit(w: u32) -> f32 { return f32(w >> 8u) * 5.9604645e-08; }
// sigmoid as `Prim::Sigmoid` computes it, shared so the fused SwiGLU
// below rounds exactly as the prims it stands for.
fn sigmoid_f32(x: f32) -> f32 {
    return 1.0 / (1.0 + exp_f32(-x));
}
// `v`, through an xor with `oz` (0, but not to the compiler): a value the
// prims would have stored and read back, which the compiler must not
// contract into an fma with what comes next or reassociate.
fn kept_f32(v: f32, oz: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(v) ^ oz);
}
// SwiGLU's x sigmoid(x) y, and its gradients, rounded at each step as the
// prims of `mul(mul(x, sigmoid(x)), y)` and their rules round
// (autodiff.rs: Mul, and Sigmoid's g (s (-(s - 1)))). `Op::SiluMul`.
fn silu_mul(x: f32, y: f32, oz: u32) -> f32 {
    let s = kept_f32(sigmoid_f32(x), oz);
    let a = kept_f32(x * s, oz);
    return a * y;
}
fn silu_mul_dy(x: f32, g: f32, oz: u32) -> f32 {
    let s = kept_f32(sigmoid_f32(x), oz);
    let a = kept_f32(x * s, oz);
    return g * a;
}
fn silu_mul_dx(x: f32, y: f32, g: f32, oz: u32) -> f32 {
    let s = kept_f32(sigmoid_f32(x), oz);
    let da = kept_f32(g * y, oz);
    let d1 = kept_f32(da * s, oz);
    let ds = kept_f32(da * x, oz);
    let om = kept_f32(-kept_f32(s + -1.0, oz), oz);
    let q = kept_f32(s * om, oz);
    let d2 = kept_f32(ds * q, oz);
    return d1 + d2;
}
// GeGLU's gelu(x) y the same way: Mul's rules, and Gelu's
// g (Φ + x φ) with Φ = (erf(x / √2) + 1) 0.5 and φ = exp(x² · -0.5) / √(2π),
// each step as its prim (`DivScalar` is div_f32, `Square` x x). `root2` and
// `density` are the f32 constants autodiff.rs uses. `Op::GeluMul`.
fn gelu_mul(x: f32, y: f32, oz: u32) -> f32 {
    return kept_f32(gelu_f32(x), oz) * y;
}
fn gelu_mul_dy(x: f32, g: f32, oz: u32) -> f32 {
    return g * kept_f32(gelu_f32(x), oz);
}
fn gelu_mul_dx(x: f32, y: f32, g: f32, root2: f32, density: f32, oz: u32) -> f32 {
    let dg = kept_f32(g * y, oz);
    let inner = kept_f32(div_f32(x, root2), oz);
    let cdf = kept_f32(kept_f32(erf_f32(inner) + 1.0, oz) * 0.5, oz);
    let sq = kept_f32(x * x, oz);
    let e = kept_f32(exp_f32(kept_f32(sq * -0.5, oz)), oz);
    let d = kept_f32(e * density, oz);
    let xd = kept_f32(x * d, oz);
    let sum = kept_f32(cdf + xd, oz);
    return dg * sum;
}
"#;

/// The bindings, the prelude and the loads every kernel starts with:
/// `inputs` as `in0..` with their load functions by the names given,
/// then `out` (read-write) and `meta`.
pub fn program(
    inputs: &[(&str, Dtype, Ct)],
    out: Option<(Dtype, Ct)>,
    body: &str,
) -> Result<String> {
    let mut s = String::new();
    for (k, _) in inputs.iter().enumerate() {
        s += &format!("@group(0) @binding({k}) var<storage, read> in{k}: array<u32>;\n");
    }
    let n = inputs.len();
    s += &format!("@group(0) @binding({n}) var<storage, read_write> out: array<u32>;\n");
    s += &format!(
        "@group(0) @binding({}) var<storage, read> mt: array<u32>;\n",
        n + 1
    );
    s += PRELUDE;
    for (k, (name, dtype, ct)) in inputs.iter().enumerate() {
        s += &load(name, &format!("in{k}"), *dtype, *ct)?;
    }
    if let Some((dtype, ct)) = out {
        s += &encode(dtype, ct)?;
    }
    s += body;
    Ok(s)
}

/// The id of this thread's workgroup, across both dispatch dimensions.
const GROUP: &str = "(wg.y * nw.x + wg.x)";

/// The entry point's parameters.
const MAIN: &str = "@compute @workgroup_size(256)\nfn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {\n";

// --- the elementwise family ---

/// Words of `meta` an elementwise kernel reads.
pub const META_WORDS: usize = 80;
pub const MAX_INPUTS: usize = 6;
pub const META_N: usize = 0;
pub const META_NDIM: usize = 1;
/// Bit k set: input k is read at `i` itself (same shape, contiguous).
pub const META_FLAGS: usize = 2;
pub const META_SCALAR: usize = 3;
pub const META_SHAPE: usize = 4;
pub const MAX_NDIM: usize = 8;
/// Where kernel-specific numbers start.
pub const META_EXTRA: usize = 66;

pub fn meta_strides(k: usize) -> usize {
    12 + 9 * k
}

pub fn meta_offset(k: usize) -> usize {
    20 + 9 * k
}

const VARS: [&str; MAX_INPUTS] = ["a", "b", "c", "d", "e", "f"];

/// What `compute(i)` does.
pub enum Body<'a> {
    /// An expression over `a`.. (the inputs at `i`) and `s` (the scalar).
    Expr(&'a str),
    /// The whole body, which may call `load_a(idx_a(i))` and read `meta`.
    Custom(&'a str),
}

pub struct Elementwise<'a> {
    pub inputs: &'a [(Dtype, Ct)],
    pub out: (Dtype, Ct),
    pub body: Body<'a>,
}

fn index_fn(k: usize) -> String {
    format!(
        "fn idx_{}(i: u32) -> u32 {{
    if ((mt[{META_FLAGS}] & {}u) != 0u) {{ return i; }}
    var rem = i;
    var off = mt[{}];
    let ndim = mt[{META_NDIM}];
    for (var d = ndim; d > 0u; d = d - 1u) {{
        let dim = mt[{META_SHAPE}u + d - 1u];
        off = off + (rem % dim) * mt[{}u + d - 1u];
        rem = rem / dim;
    }}
    return off;
}}
",
        VARS[k],
        1u32 << k,
        meta_offset(k),
        meta_strides(k)
    )
}

/// One output element per thread (two for a 16-bit output), each from
/// `compute(i)`.
pub fn elementwise(e: &Elementwise) -> Result<String> {
    if e.inputs.len() > MAX_INPUTS {
        bail!(
            "an elementwise kernel takes at most {MAX_INPUTS} inputs, not {}",
            e.inputs.len()
        );
    }
    let named: Vec<(&str, Dtype, Ct)> = e
        .inputs
        .iter()
        .enumerate()
        .map(|(k, (dtype, ct))| {
            (
                ["load_a", "load_b", "load_c", "load_d", "load_e", "load_f"][k],
                *dtype,
                *ct,
            )
        })
        .collect();
    let mut body = String::new();
    for k in 0..e.inputs.len() {
        body += &index_fn(k);
    }
    let scalar_ct = e.inputs.first().map_or(e.out.1, |(_, ct)| *ct);
    let compute = match &e.body {
        Body::Expr(expr) => {
            let mut b = String::new();
            for (k, (_, ct)) in e.inputs.iter().enumerate() {
                let v = VARS[k];
                b += &format!("    let {v}: {} = load_{v}(idx_{v}(i));\n", ct.name());
            }
            b += &format!(
                "    let s: {} = bitcast<{}>(mt[{META_SCALAR}]);\n",
                scalar_ct.name(),
                scalar_ct.name()
            );
            b += &format!("    return {expr};\n");
            b
        }
        Body::Custom(c) => c.to_string(),
    };
    body += &format!("fn compute(i: u32) -> {} {{\n{compute}}}\n", e.out.1.name());
    body += MAIN;
    if is_16bit(e.out.0) {
        body += &format!(
            "    let w = {GROUP} * 256u + li;
    let i = w * 2u;
    let n = mt[{META_N}];
    if (i >= n) {{ return; }}
    var word = encode(compute(i));
    if (i + 1u < n) {{ word = word | (encode(compute(i + 1u)) << 16u); }}
    out[w] = word;
}}
"
        );
    } else {
        body += &format!(
            "    let i = {GROUP} * 256u + li;
    if (i >= mt[{META_N}]) {{ return; }}
    out[i] = encode(compute(i));
}}
"
        );
    }
    program(&named, Some(e.out), &body)
}

// --- row kernels: one workgroup per row of a contiguous [rows, r] ---

/// The workgroup-wide reductions the row kernels share. `sh` is the
/// scratch; each leaves it free for the next.
fn block_ops(ct: Ct) -> String {
    let t = ct.name();
    let sum2 = if ct == Ct::F32 { BLOCK_SUM2 } else { "" };
    format!(
        "var<workgroup> sh: array<{t}, 256>;
fn block_sum(v: {t}, li: u32) -> {t} {{
    sh[li] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {{
        if (li < s) {{ sh[li] = sh[li] + sh[li + s]; }}
        workgroupBarrier();
    }}
    let total = sh[0];
    workgroupBarrier();
    return total;
}}
fn block_max(v: {t}, li: u32) -> {t} {{
    sh[li] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {{
        if (li < s) {{ sh[li] = max(sh[li], sh[li + s]); }}
        workgroupBarrier();
    }}
    let total = sh[0];
    workgroupBarrier();
    return total;
}}
fn block_min(v: {t}, li: u32) -> {t} {{
    sh[li] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {{
        if (li < s) {{ sh[li] = min(sh[li], sh[li + s]); }}
        workgroupBarrier();
    }}
    let total = sh[0];
    workgroupBarrier();
    return total;
}}
{sum2}"
    )
}

/// A workgroup's sum of `(hi, lo)` pairs, each step of the tree a TwoSum:
/// on a row one large value dominates (a softmax's maximum, a massive
/// channel's square), the tree's eight roundings are otherwise each an ulp
/// of it. Needs `block_ops(Ct::F32)`'s `sh`.
const BLOCK_SUM2: &str = "var<workgroup> sh_lo: array<f32, 256>;
fn block_sum2(v: vec2<f32>, li: u32, oz: u32) -> vec2<f32> {
    sh[li] = v.x;
    sh_lo[li] = v.y;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (li < s) {
            let t = two_sum(sh[li], sh[li + s], oz);
            sh[li] = t.x;
            sh_lo[li] = select(sh_lo[li] + sh_lo[li + s] + t.y, 0.0, !(abs(t.x) <= 3.4028235e38));
        }
        workgroupBarrier();
    }
    let total = vec2<f32>(sh[0], sh_lo[0]);
    workgroupBarrier();
    return total;
}
";

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Reduce {
    Sum,
    Max,
    Min,
    Mean,
}

/// Whether a reduction sums in f32 with its roundings carried
/// (`acc_add`, `block_sum2`): a gradient's norm is a sum of squares of
/// every size, which a plain running sum rounds to the largest it holds.
fn carried(kind: Reduce, ct: Ct) -> bool {
    ct == Ct::F32 && matches!(kind, Reduce::Sum | Reduce::Mean)
}

/// `out[row] = reduce(in0[row, 0..r])`; `meta = [rows, r, total]`. The
/// output is `ct`'s own dtype; a mean is always f32, and divides by
/// `total`: `r` itself, or the whole row's length when `in0` holds the
/// partials `reduce_long` left of one.
pub fn reduce(kind: Reduce, dtype: Dtype, ct: Ct) -> Result<String> {
    if kind == Reduce::Mean && ct != Ct::F32 {
        bail!("a mean is computed in f32");
    }
    let (init, block, finish) = match (kind, ct) {
        (Reduce::Sum, _) => (ct.zero().to_string(), "block_sum", "v"),
        (Reduce::Mean, _) => (ct.zero().to_string(), "block_sum", "div_f32(v, f32(mt[2]))"),
        (Reduce::Max, Ct::F32) => ("bitcast<f32>(0xff800000u)".to_string(), "block_max", "v"),
        (Reduce::Max, Ct::I32) => ("bitcast<i32>(0x80000000u)".to_string(), "block_max", "v"),
        (Reduce::Max, Ct::U32) => ("0u".to_string(), "block_max", "v"),
        (Reduce::Min, Ct::F32) => ("bitcast<f32>(0x7f800000u)".to_string(), "block_min", "v"),
        (Reduce::Min, Ct::I32) => ("2147483647".to_string(), "block_min", "v"),
        (Reduce::Min, Ct::U32) => ("0xffffffffu".to_string(), "block_min", "v"),
    };
    let combine = match kind {
        Reduce::Sum | Reduce::Mean => "acc + x",
        Reduce::Max => "max(acc, x)",
        Reduce::Min => "min(acc, x)",
    };
    let t = ct.name();
    let carried = carried(kind, ct);
    let (acc, step, total) = if carried {
        ("let oz = r >> 31u;\n    var acc = vec2<f32>(0.0);".to_string(), "acc_add(acc, x, oz)", "dot(block_sum2(acc, li, oz), vec2<f32>(1.0))".to_string())
    } else {
        (format!("var acc: {t} = {init};"), combine, format!("{block}(acc, li)"))
    };
    let body = format!(
        "{}{MAIN}    let row = {GROUP};
    let rows = mt[0];
    let r = mt[1];
    if (row >= rows) {{ return; }}
    let base = row * r;
    {acc}
    for (var j = li; j < r; j = j + 256u) {{
        let x = load_a(base + j);
        acc = {step};
    }}
    let v = {total};
    if (li == 0u) {{ out[row] = encode({finish}); }}
}}
",
        block_ops(ct)
    );
    program(&[("load_a", dtype, ct)], Some((ct.dtype(), ct)), &body)
}

/// The same reduction down the columns of a contiguous `[r, cols]`: what a
/// sum over the leading axes is (the token axis of a bias's or a norm
/// weight's gradient), read in place rather than through a transposed copy
/// whose reads stride by a row. Threads are consecutive columns, so the
/// reads coalesce; each runs down its column over one of `chunks`
/// partitions of the rows, and the partitions are summed by a second
/// pass of the same kernel. `meta = [cols, r, chunks, total]`, workgroup
/// `block + chunk * blocks` over `ceil(cols / 256)` blocks; a mean
/// divides by `total` (the whole `r`) at the end, so its first pass is a
/// sum.
pub fn reduce_columns(kind: Reduce, dtype: Dtype, ct: Ct) -> Result<String> {
    if kind == Reduce::Mean && ct != Ct::F32 {
        bail!("a mean is computed in f32");
    }
    let (init, finish) = match (kind, ct) {
        (Reduce::Sum, _) => (ct.zero().to_string(), "acc"),
        (Reduce::Mean, _) => (ct.zero().to_string(), "div_f32(acc, f32(mt[3]))"),
        (Reduce::Max, Ct::F32) => ("bitcast<f32>(0xff800000u)".to_string(), "acc"),
        (Reduce::Max, Ct::I32) => ("bitcast<i32>(0x80000000u)".to_string(), "acc"),
        (Reduce::Max, Ct::U32) => ("0u".to_string(), "acc"),
        (Reduce::Min, Ct::F32) => ("bitcast<f32>(0x7f800000u)".to_string(), "acc"),
        (Reduce::Min, Ct::I32) => ("2147483647".to_string(), "acc"),
        (Reduce::Min, Ct::U32) => ("0xffffffffu".to_string(), "acc"),
    };
    let combine = match kind {
        Reduce::Sum | Reduce::Mean => "acc + x",
        Reduce::Max => "max(acc, x)",
        Reduce::Min => "min(acc, x)",
    };
    let t = ct.name();
    let (acc, step, finish) = if carried(kind, ct) {
        let finish = if kind == Reduce::Mean { "div_f32(acc.x + acc.y, f32(mt[3]))" } else { "acc.x + acc.y" };
        ("let oz = r >> 31u;\n    var acc = vec2<f32>(0.0);".to_string(), "acc_add(acc, x, oz)", finish)
    } else {
        (format!("var acc: {t} = {init};"), combine, finish)
    };
    let body = format!(
        "{MAIN}    let cols = mt[0];
    let r = mt[1];
    let chunks = mt[2];
    let blocks = (cols + 255u) / 256u;
    let g = {GROUP};
    let block = g % blocks;
    let chunk = g / blocks;
    let c = block * 256u + li;
    if (c >= cols || chunk >= chunks) {{ return; }}
    let per = (r + chunks - 1u) / chunks;
    let first = chunk * per;
    let last = min(first + per, r);
    {acc}
    for (var i = first; i < last; i = i + 1u) {{
        let x = load_a(i * cols + c);
        acc = {step};
    }}
    out[chunk * cols + c] = encode({finish});
}}
"
    );
    program(&[("load_a", dtype, ct)], Some((ct.dtype(), ct)), &body)
}

/// The same reduction with `parts` workgroups to a row, for a few very
/// long rows: the sum of all of a weight's gradient squared (a gradient
/// norm) is one row of 50M, and one workgroup over it reads at 3 GB/s.
/// Workgroup `row * parts + part` strides over the row and leaves its
/// partial at `out[row * parts + part]`, for `reduce` to finish;
/// `meta = [rows, r, parts]`. A mean's first pass is a sum.
pub fn reduce_long(kind: Reduce, dtype: Dtype, ct: Ct) -> Result<String> {
    if kind == Reduce::Mean {
        bail!("a mean's partials are sums");
    }
    let (init, block) = match (kind, ct) {
        (Reduce::Sum | Reduce::Mean, _) => (ct.zero().to_string(), "block_sum"),
        (Reduce::Max, Ct::F32) => ("bitcast<f32>(0xff800000u)".to_string(), "block_max"),
        (Reduce::Max, Ct::I32) => ("bitcast<i32>(0x80000000u)".to_string(), "block_max"),
        (Reduce::Max, Ct::U32) => ("0u".to_string(), "block_max"),
        (Reduce::Min, Ct::F32) => ("bitcast<f32>(0x7f800000u)".to_string(), "block_min"),
        (Reduce::Min, Ct::I32) => ("2147483647".to_string(), "block_min"),
        (Reduce::Min, Ct::U32) => ("0xffffffffu".to_string(), "block_min"),
    };
    let combine = match kind {
        Reduce::Sum | Reduce::Mean => "acc + x",
        Reduce::Max => "max(acc, x)",
        Reduce::Min => "min(acc, x)",
    };
    let t = ct.name();
    let (acc, step, total) = if carried(kind, ct) {
        ("let oz = r >> 31u;\n    var acc = vec2<f32>(0.0);".to_string(), "acc_add(acc, x, oz)", "dot(block_sum2(acc, li, oz), vec2<f32>(1.0))".to_string())
    } else {
        (format!("var acc: {t} = {init};"), combine, format!("{block}(acc, li)"))
    };
    let body = format!(
        "{}{MAIN}    let g = {GROUP};
    let rows = mt[0];
    let r = mt[1];
    let parts = mt[2];
    let row = g / parts;
    let part = g % parts;
    if (row >= rows) {{ return; }}
    let base = row * r;
    {acc}
    for (var j = part * 256u + li; j < r; j = j + parts * 256u) {{
        let x = load_a(base + j);
        acc = {step};
    }}
    let v = {total};
    if (li == 0u) {{ out[g] = encode(v); }}
}}
",
        block_ops(ct)
    );
    program(&[("load_a", dtype, ct)], Some((ct.dtype(), ct)), &body)
}

/// The same reduction with one thread per row, for many short rows: a
/// workgroup of 256 over a row of 2 would leave 254 threads idle and
/// take a thousand times the dispatches. `meta = [rows, r]`.
pub fn reduce_by_thread(kind: Reduce, dtype: Dtype, ct: Ct) -> Result<String> {
    if kind == Reduce::Mean && ct != Ct::F32 {
        bail!("a mean is computed in f32");
    }
    let (init, finish) = match (kind, ct) {
        (Reduce::Sum, _) => (ct.zero().to_string(), "acc"),
        (Reduce::Mean, _) => (ct.zero().to_string(), "acc / f32(mt[2])"),
        (Reduce::Max, Ct::F32) => ("bitcast<f32>(0xff800000u)".to_string(), "acc"),
        (Reduce::Max, Ct::I32) => ("bitcast<i32>(0x80000000u)".to_string(), "acc"),
        (Reduce::Max, Ct::U32) => ("0u".to_string(), "acc"),
        (Reduce::Min, Ct::F32) => ("bitcast<f32>(0x7f800000u)".to_string(), "acc"),
        (Reduce::Min, Ct::I32) => ("2147483647".to_string(), "acc"),
        (Reduce::Min, Ct::U32) => ("0xffffffffu".to_string(), "acc"),
    };
    let combine = match kind {
        Reduce::Sum | Reduce::Mean => "acc + x",
        Reduce::Max => "max(acc, x)",
        Reduce::Min => "min(acc, x)",
    };
    let t = ct.name();
    let body = format!(
        "{MAIN}    let row = {GROUP} * 256u + li;
    let rows = mt[0];
    let r = mt[1];
    if (row >= rows) {{ return; }}
    let base = row * r;
    var acc: {t} = {init};
    for (var j = 0u; j < r; j = j + 1u) {{
        let x = load_a(base + j);
        acc = {combine};
    }}
    out[row] = encode({finish});
}}
"
    );
    program(&[("load_a", dtype, ct)], Some((ct.dtype(), ct)), &body)
}

/// The sum of `exp(x - m)` over a row, after `m = block_max(..)`: the
/// terms at the maximum are exactly 1 and only counted, into `c`, and the
/// rest are summed apart, into `s`, so that `z = c + s` rounds once. Summed
/// together, a 1 in one thread's running sum rounds each small term to the
/// ulp of 1, and a confident row's `p - 1` (its gradient at the target,
/// or its loss `log z`) is made of nothing else.
/// The rest is summed with its rounding carried (`acc_add`, `block_sum2`):
/// plainly summed, a thread that holds one large term drops the half-ulp
/// of each tiny one after it, a biased scale error of about 10 ulp on
/// every probability of the row.
const EXP_SUM: &str = "    var c = 0.0;
    var acc = vec2<f32>(0.0);
    let oz = r >> 31u;
    for (var j = li; j < r; j = j + 256u) {
        let d = load_a(base + j) - m;
        if (d == 0.0) { c = c + 1.0; } else { acc = acc_add(acc, exp_f32(d), oz); }
    }
    c = block_sum(c, li);
    let s2 = block_sum2(acc, li, oz);
    let s = s2.x + s2.y;
    let z = c + s;
";

/// Softmax over each row, in f32; `meta = [rows, r]`.
pub fn softmax(dtype: Dtype) -> Result<String> {
    let body = format!(
        "{}{MAIN}    let row = {GROUP};
    let rows = mt[0];
    let r = mt[1];
    if (row >= rows) {{ return; }}
    let base = row * r;
    var m = bitcast<f32>(0xff800000u);
    for (var j = li; j < r; j = j + 256u) {{ m = max(m, load_a(base + j)); }}
    m = block_max(m, li);
{EXP_SUM}    for (var j = li; j < r; j = j + 256u) {{ out[base + j] = bitcast<u32>(exp_f32(load_a(base + j) - m) / z); }}
}}
",
        block_ops(Ct::F32)
    );
    program(&[("load_a", dtype, Ct::F32)], None, &body)
}

/// `log(sum(exp(row)))`, with the largest value taken out first; f32.
pub fn logsumexp(dtype: Dtype) -> Result<String> {
    let body = format!(
        "{}{MAIN}    let row = {GROUP};
    let rows = mt[0];
    let r = mt[1];
    if (row >= rows) {{ return; }}
    let base = row * r;
    var m = bitcast<f32>(0xff800000u);
    for (var j = li; j < r; j = j + 256u) {{ m = max(m, load_a(base + j)); }}
    m = block_max(m, li);
{EXP_SUM}    if (li == 0u) {{ out[row] = bitcast<u32>(m + log1p_f32((c - 1.0) + s)); }}
}}
",
        block_ops(Ct::F32)
    );
    program(&[("load_a", dtype, Ct::F32)], None, &body)
}

/// `logsumexp(row) - row[target]`: `in0` the logits, `in1` the i32
/// targets, one per row; f32 out.
pub fn cross_entropy(dtype: Dtype) -> Result<String> {
    let body = format!(
        "{}{MAIN}    let row = {GROUP};
    let rows = mt[0];
    let r = mt[1];
    if (row >= rows) {{ return; }}
    let base = row * r;
    var m = bitcast<f32>(0xff800000u);
    for (var j = li; j < r; j = j + 256u) {{ m = max(m, load_a(base + j)); }}
    m = block_max(m, li);
{EXP_SUM}    if (li == 0u) {{
        var t = load_b(row);
        if (t < 0) {{ t = t + i32(r); }}
        out[row] = bitcast<u32>((m - load_a(base + u32(t))) + log1p_f32((c - 1.0) + s));
    }}
}}
",
        block_ops(Ct::F32)
    );
    program(
        &[
            ("load_a", dtype, Ct::F32),
            ("load_b", Dtype::Int32, Ct::I32),
        ],
        None,
        &body,
    )
}

/// `out[row, j] = g[row] · (exp(x[row, j] − m) / z − [j == target])`, the
/// softmax and the one-hot of `cross_entropy`'s gradient in one pass;
/// `meta = [rows, r]`, a workgroup a row.
pub fn cross_entropy_backward(dtype: Dtype) -> Result<String> {
    let body = format!(
        "{}{MAIN}    let row = {GROUP};
    let rows = mt[0];
    let r = mt[1];
    if (row >= rows) {{ return; }}
    let base = row * r;
    var m = bitcast<f32>(0xff800000u);
    for (var j = li; j < r; j = j + 256u) {{ m = max(m, load_a(base + j)); }}
    m = block_max(m, li);
{EXP_SUM}    var t = load_b(row);
    if (t < 0) {{ t = t + i32(r); }}
    let gr = load_c(row);
    for (var j = li; j < r; j = j + 256u) {{
        let e = exp_f32(load_a(base + j) - m);
        var p = e / z;
        // p - 1 by itself cancels when the target is near certain; e - c is
        // exact there, and what is left is the small sum, unrounded by 1.
        if (j == u32(t)) {{ p = ((e - c) - s) / z; }}
        out[base + j] = encode(gr * p);
    }}
}}
",
        block_ops(Ct::F32)
    );
    program(
        &[
            ("load_a", dtype, Ct::F32),
            ("load_b", Dtype::Int32, Ct::I32),
            ("load_c", Dtype::Float32, Ct::F32),
        ],
        Some((dtype, Ct::F32)),
        &body,
    )
}

/// Layer norm over each row: `in0` x, `in1` the gain, `in2` the bias when
/// `bias`; `meta = [rows, r, eps, w_row, b_row]` where `w_row` and `b_row`
/// are what a row advances the gain and bias by (0 for one row shared by
/// all, `r` for a gain of x's own shape); f32 out.
///
/// Both norms sum with their roundings carried and take the mean and
/// `1 / sqrt` to about half an ulp (`block_sum2`, `div_f32`, `rsqrt_f32`):
/// the scale is one number for the whole row, so its error is every
/// value's, and on Qwen's first token, whose one channel near 1000 makes
/// the sum of squares, the driver's division and `inverseSqrt` put 1.5
/// ulp on it, which the MLP of layer 3 carried into the residual stream.
pub fn layer_norm(x: Dtype, w: Dtype, bias: Option<Dtype>) -> Result<String> {
    let shift = if bias.is_some() {
        " + load_c(mt[4] * row + j)"
    } else {
        ""
    };
    let body = format!(
        "{}{MAIN}    let row = {GROUP};
    let rows = mt[0];
    let r = mt[1];
    let eps = bitcast<f32>(mt[2]);
    if (row >= rows) {{ return; }}
    let base = row * r;
    let oz = r >> 31u;
    var s = vec2<f32>(0.0);
    for (var j = li; j < r; j = j + 256u) {{ s = acc_add(s, load_a(base + j), oz); }}
    let s2 = block_sum2(s, li, oz);
    let mean = div_f32(s2.x + s2.y, f32(r));
    var q = vec2<f32>(0.0);
    for (var j = li; j < r; j = j + 256u) {{
        let d = two_sum(load_a(base + j), -mean, oz);
        q = acc_add_sq_lo(q, d.x, d.y, oz);
    }}
    let scale = norm_scale(block_sum2(q, li, oz), f32(r), eps, oz);
    for (var j = li; j < r; j = j + 256u) {{
        out[base + j] = bitcast<u32>((load_a(base + j) - mean) * scale * load_b(mt[3] * row + j){shift});
    }}
}}
",
        block_ops(Ct::F32)
    );
    let mut inputs = vec![("load_a", x, Ct::F32), ("load_b", w, Ct::F32)];
    if let Some(b) = bias {
        inputs.push(("load_c", b, Ct::F32));
    }
    program(&inputs, None, &body)
}

/// RMS norm over each row: `in0` x, `in1` the gain; `meta = [rows, r, eps,
/// w_row]` as for `layer_norm`.
pub fn rms_norm(x: Dtype, w: Dtype) -> Result<String> {
    let body = format!(
        "{}{MAIN}    let row = {GROUP};
    let rows = mt[0];
    let r = mt[1];
    let eps = bitcast<f32>(mt[2]);
    if (row >= rows) {{ return; }}
    let base = row * r;
    let oz = r >> 31u;
    var q = vec2<f32>(0.0);
    for (var j = li; j < r; j = j + 256u) {{ q = acc_add_sq(q, load_a(base + j), oz); }}
    let scale = norm_scale(block_sum2(q, li, oz), f32(r), eps, oz);
    for (var j = li; j < r; j = j + 256u) {{
        out[base + j] = bitcast<u32>(load_a(base + j) * scale * load_b(mt[3] * row + j));
    }}
}}
",
        block_ops(Ct::F32)
    );
    program(
        &[("load_a", x, Ct::F32), ("load_b", w, Ct::F32)],
        None,
        &body,
    )
}

// --- matmul ---

/// `C[b] = A[b] @ B[b]` in f32 with 64 × 64 tiles, each thread a 4 × 4
/// block. `meta = [M, N, K, ta, tb, batch, a_off[batch]..., b_off[batch]...,
/// chunk]`; a transposed operand is read as stored and indexed the other
/// way. Dispatched as `(ceil(N / 64), ceil(M / 64), parts × batch)`: as in
/// [`matmul_tiled`], part `s` sums k in `[s · chunk, (s + 1) · chunk)`
/// into its own C, which is how a thin product (a LoRA's rank 8 against a
/// thousand rows) gets enough workgroups to fill the device.
pub fn matmul(a: Dtype, b: Dtype) -> Result<String> {
    let body = format!(
        "var<workgroup> As: array<f32, 1024>;
var<workgroup> Bs: array<f32, 1024>;
fn a_at(off: u32, m: u32, k: u32, M: u32, K: u32, ta: u32, kend: u32) -> f32 {{
    if (m >= M || k >= kend) {{ return 0.0; }}
    if (ta != 0u) {{ return load_a(off + k * M + m); }}
    return load_a(off + m * K + k);
}}
fn b_at(off: u32, k: u32, n: u32, K: u32, N: u32, tb: u32, kend: u32) -> f32 {{
    if (k >= kend || n >= N) {{ return 0.0; }}
    if (tb != 0u) {{ return load_b(off + n * K + k); }}
    return load_b(off + k * N + n);
}}
{MAIN}    let M = mt[0];
    let N = mt[1];
    let K = mt[2];
    let ta = mt[3];
    let tb = mt[4];
    let batch = mt[5];
    let chunk = mt[6u + 2u * batch];
    let bi = wg.z % batch;
    let kbeg = (wg.z / batch) * chunk;
    let kend = min(K, kbeg + chunk);
    let m0 = wg.y * 64u;
    let n0 = wg.x * 64u;
    let a_off = mt[6u + bi];
    let b_off = mt[6u + batch + bi];
    let tm = (li / 16u) * 4u;
    let tn = (li % 16u) * 4u;
    var acc: array<f32, 16>;
    for (var i = 0u; i < 16u; i = i + 1u) {{ acc[i] = 0.0; }}
    for (var kb = kbeg; kb < kend; kb = kb + 16u) {{
        for (var j = 0u; j < 4u; j = j + 1u) {{
            let e = li * 4u + j;
            As[e] = a_at(a_off, m0 + e / 16u, kb + e % 16u, M, K, ta, kend);
            Bs[e] = b_at(b_off, kb + e / 64u, n0 + e % 64u, K, N, tb, kend);
        }}
        workgroupBarrier();
        // A slab's products are summed apart and then added to `acc`, as
        // in `matmul_tiled`: one chain over all of K grows its rounding
        // with K, which for a gradient through the vocabulary is 151936.
        var p: array<f32, 16>;
        for (var i = 0u; i < 16u; i = i + 1u) {{ p[i] = 0.0; }}
        for (var kk = 0u; kk < 16u; kk = kk + 1u) {{
            var av: array<f32, 4>;
            var bv: array<f32, 4>;
            for (var i = 0u; i < 4u; i = i + 1u) {{
                av[i] = As[(tm + i) * 16u + kk];
                bv[i] = Bs[kk * 64u + tn + i];
            }}
            for (var i = 0u; i < 4u; i = i + 1u) {{
                for (var j = 0u; j < 4u; j = j + 1u) {{
                    p[i * 4u + j] = fma(av[i], bv[j], p[i * 4u + j]);
                }}
            }}
        }}
        for (var i = 0u; i < 16u; i = i + 1u) {{ acc[i] = acc[i] + p[i]; }}
        workgroupBarrier();
    }}
    let c_off = wg.z * M * N;
    for (var i = 0u; i < 4u; i = i + 1u) {{
        let m = m0 + tm + i;
        if (m < M) {{
            for (var j = 0u; j < 4u; j = j + 1u) {{
                let n = n0 + tn + j;
                if (n < N) {{ out[c_off + m * N + n] = bitcast<u32>(acc[i * 4u + j]); }}
            }}
        }}
    }}
}}
"
    );
    program(
        &[("load_a", a, Ct::F32), ("load_b", b, Ct::F32)],
        None,
        &body,
    )
}

/// The register-tiled GEMM: 128 × 128 tiles of C per workgroup, 8 × 8 of
/// them per thread, K in slabs of 16 staged through workgroup memory.
/// Specialized on the layouts (`ta`, `tb`) so the loads carry no branch;
/// the same `meta` as [`matmul`]. Four variants, cached by name.
///
/// Why this shape: the 64 × 64 / 4 × 4 kernel is bound by its shared-memory
/// reads (8 per 16 FMAs); here four vec4 reads feed 64 FMAs. A thread's 8
/// rows and 8 columns are two runs of 4, 64 apart, so that the threads of
/// a wave read consecutive vec4s; a slab row is 33 vec4s, not 32, so that
/// a transposing store spreads over the banks. The next slab is fetched
/// into registers while this one is multiplied. The inner product is
/// written out unrolled with named accumulators: an `array<f32, 64>`
/// indexed in a loop went to scratch memory on RADV and ran six times
/// slower than the kernel it was to replace. Loads from global memory are
/// arranged so consecutive threads read consecutive addresses in whichever
/// layout the operand has.
pub fn matmul_tiled(a: Dtype, b: Dtype, ta: bool, tb: bool) -> Result<String> {
    // Which element of the 128 × 16 A slab (or 16 × 128 B slab) thread
    // `li` fetches in pass `j`: `e = li + 256 j`, split so that `e`'s fast
    // index runs along the operand's contiguous dimension.
    let a_load = if ta {
        "let k = e / 128u; let m = e % 128u; var v = 0.0; if (m0 + m < M && kb + k < kend) { v = load_a(a_off + (kb + k) * M + m0 + m); } As[k * 33u + m / 4u][m % 4u] = v;"
    } else {
        "let m = e / 16u; let k = e % 16u; var v = 0.0; if (m0 + m < M && kb + k < kend) { v = load_a(a_off + (m0 + m) * K + kb + k); } As[k * 33u + m / 4u][m % 4u] = v;"
    };
    let b_load = if tb {
        "let n = e / 16u; let k = e % 16u; var v = 0.0; if (n0 + n < N && kb + k < kend) { v = load_b(b_off + (n0 + n) * K + kb + k); } Bs[k * 33u + n / 4u][n % 4u] = v;"
    } else {
        "let k = e / 128u; let n = e % 128u; var v = 0.0; if (n0 + n < N && kb + k < kend) { v = load_b(b_off + (kb + k) * N + n0 + n); } Bs[k * 33u + n / 4u][n % 4u] = v;"
    };
    // The unchecked vector loads of an interior tile: 512 vec4s per slab,
    // two per thread (`e4 = li + 256 j`), fetched a slab ahead into
    // registers (`fetch`, for slab `kn`) and put in workgroup memory when
    // the slab before is done with (`put`).
    let a_fetch = if ta {
        "{ let k = e4 / 32u; let m4 = (e4 % 32u) * 4u; ra[j] = load_a4(a_off + (kn + k) * M + m0 + m4); }"
    } else {
        "{ let m = e4 / 4u; let k4 = (e4 % 4u) * 4u; ra[j] = load_a4(a_off + (m0 + m) * K + kn + k4); }"
    };
    let a_put = if ta {
        "{ let v = ra[j]; As[e4 + e4 / 32u] = v; }"
    } else {
        "{ let v = ra[j]; let m = e4 / 4u; let r = (e4 % 4u) * 132u + m / 4u; let q = m % 4u; As[r][q] = v.x; As[r + 33u][q] = v.y; As[r + 66u][q] = v.z; As[r + 99u][q] = v.w; }"
    };
    let b_fetch = if tb {
        "{ let n = e4 / 4u; let k4 = (e4 % 4u) * 4u; rb[j] = load_b4(b_off + (n0 + n) * K + kn + k4); }"
    } else {
        "{ let k = e4 / 32u; let n4 = (e4 % 32u) * 4u; rb[j] = load_b4(b_off + (kn + k) * N + n0 + n4); }"
    };
    let b_put = if tb {
        "{ let v = rb[j]; let n = e4 / 4u; let r = (e4 % 4u) * 132u + n / 4u; let q = n % 4u; Bs[r][q] = v.x; Bs[r + 33u][q] = v.y; Bs[r + 66u][q] = v.z; Bs[r + 99u][q] = v.w; }"
    } else {
        "{ let v = rb[j]; Bs[e4 + e4 / 32u] = v; }"
    };
    let a_aligned = if ta { "(M % 4u == 0u)" } else { "(K % 4u == 0u)" };
    let b_aligned = if tb { "(K % 4u == 0u)" } else { "(N % 4u == 0u)" };
    // Two levels of sum: a slab of 16 k accumulates into fresh partials
    // `p`, which are then added to the totals `c`. One chain over all of K
    // loses about four times what this does against f64 at K = 896 (the
    // host's blocked dot products lose as little), and the gradients of a
    // 24-layer model carry that loss through every GEMM of the chain.
    let mut decl = String::new();
    for i in 0..8 {
        decl += &format!("    var c{i}: array<vec4<f32>, 2>;\n    c{i}[0] = vec4<f32>(0.0); c{i}[1] = vec4<f32>(0.0);\n");
    }
    let mut slab_start = String::new();
    let mut slab_end = String::new();
    for i in 0..8 {
        slab_start += &format!("        var p{i}: array<vec4<f32>, 2>;\n        p{i}[0] = vec4<f32>(0.0); p{i}[1] = vec4<f32>(0.0);\n");
        slab_end += &format!("        c{i}[0] = c{i}[0] + p{i}[0]; c{i}[1] = c{i}[1] + p{i}[1];\n");
    }
    // One k: a thread's 8 rows of A and 8 columns of B are two runs of 4,
    // 64 apart, read as vec4s; consecutive threads read consecutive vec4s
    // of B, so the reads are free of bank conflicts (8 contiguous columns
    // a thread put threads 8 words apart, an 8-way conflict on every read).
    let mut inner = String::new();
    inner += "            let a0 = As[kr + ty]; let a1 = As[kr + 16u + ty];\n";
    inner += "            let b0 = Bs[kr + tx]; let b1 = Bs[kr + 16u + tx];\n";
    for i in 0..8 {
        let a = format!("a{}.{}", i / 4, ["x", "y", "z", "w"][i % 4]);
        inner += &format!("            p{i}[0] = fma(vec4<f32>({a}), b0, p{i}[0]); p{i}[1] = fma(vec4<f32>({a}), b1, p{i}[1]);\n");
    }
    let mut store = String::new();
    for i in 0..8 {
        store += &format!("    {{ let m = m0 + {}u + ty * 4u + {}u; if (m < M) {{ let r = c_off + m * N;\n", 64 * (i / 4), i % 4);
        for h in 0..2 {
            for j in 0..4 {
                store += &format!("        {{ let n = n0 + {}u + tx * 4u + {j}u; if (n < N) {{ out[r + n] = bitcast<u32>(c{i}[{h}][{j}]); }} }}\n", 64 * h);
            }
        }
        store += "    } }\n";
    }
    let body = format!(
        "var<workgroup> As: array<vec4<f32>, 528>;
var<workgroup> Bs: array<vec4<f32>, 528>;
{MAIN}    let M = mt[0];
    let N = mt[1];
    let K = mt[2];
    let batch = mt[5];
    // Split K: `wg.z` is `s · batch + bi`, and part `s` sums k in
    // [s · chunk, (s + 1) · chunk) into its own C (`chunk` is a multiple
    // of 16, and is K when there is one part).
    let chunk = mt[6u + 2u * batch];
    let bi = wg.z % batch;
    let kbeg = (wg.z / batch) * chunk;
    let kend = min(K, kbeg + chunk);
    let m0 = wg.y * 128u;
    let n0 = wg.x * 128u;
    let a_off = mt[6u + bi];
    let b_off = mt[6u + batch + bi];
    let ty = li / 16u;
    let tx = li % 16u;
    // An interior tile of aligned operands takes the vector loads.
    let full = (m0 + 128u <= M) && (n0 + 128u <= N) && (K % 16u == 0u) && {a_aligned} && {b_aligned} && (a_off % 4u == 0u) && (b_off % 4u == 0u);
{decl}    var ra: array<vec4<f32>, 2>;
    var rb: array<vec4<f32>, 2>;
    if (full && kbeg < kend) {{
        let kn = kbeg;
        for (var j = 0u; j < 2u; j = j + 1u) {{ let e4 = li + 256u * j; {a_fetch} {b_fetch} }}
    }}
    for (var kb = kbeg; kb < kend; kb = kb + 16u) {{
        if (full) {{
            for (var j = 0u; j < 2u; j = j + 1u) {{ let e4 = li + 256u * j; {a_put} {b_put} }}
        }} else {{
            for (var j = 0u; j < 8u; j = j + 1u) {{ let e = li + 256u * j; {a_load} }}
            for (var j = 0u; j < 8u; j = j + 1u) {{ let e = li + 256u * j; {b_load} }}
        }}
        workgroupBarrier();
        // The next slab's loads, in flight while this one is multiplied.
        let kn = kb + 16u;
        if (full && kn < kend) {{
            for (var j = 0u; j < 2u; j = j + 1u) {{ let e4 = li + 256u * j; {a_fetch} {b_fetch} }}
        }}
{slab_start}        for (var kk = 0u; kk < 16u; kk = kk + 1u) {{
            let kr = kk * 33u;
{inner}        }}
{slab_end}        workgroupBarrier();
    }}
    let c_off = wg.z * M * N;
{store}}}
"
    );
    let program = program(&[("load_a", a, Ct::F32), ("load_b", b, Ct::F32)], None, &body)?;
    Ok(format!("{program}{}{}", load4("load_a", "in0", a)?, load4("load_b", "in1", b)?))
}

/// A power of two per line of a matrix that puts the line's largest
/// element in [1, 2): `2^(127 − e)` for the exponent `e` of its max,
/// clamped to 2^±60, and 1 for a line of zeros (or of inf / NaN, which
/// then pass through). `contiguous` says a line is contiguous in memory
/// (one workgroup per line) or strided by the line count (a workgroup per
/// 16 lines, 16 threads along each: consecutive threads read consecutive
/// words, and a thread per line would leave the device idle on a 896-line
/// operand). `meta = [lines, len, batch, 0, offset per batch entry...]`;
/// out is `[batch × lines]` f32.
pub fn line_scales(dtype: Dtype, contiguous: bool) -> Result<String> {
    let scale_of = "fn scale_of(m: f32) -> f32 {
    let e = i32((bitcast<u32>(m) >> 23u) & 0xffu);
    if (e == 0 || e == 255) { return 1.0; }
    let p = clamp(127 - e, -60, 60);
    return bitcast<f32>(u32(p + 127) << 23u);
}
";
    let body = if contiguous {
        format!(
            "{}{scale_of}{MAIN}    let group = {GROUP};
    let lines = mt[0];
    let len = mt[1];
    if (group >= lines * mt[2]) {{ return; }}
    let bi = group / lines;
    let line = group % lines;
    let base = mt[4u + bi] + line * len;
    var acc = 0.0;
    for (var j = li; j < len; j = j + 256u) {{ acc = max(acc, abs(load_a(base + j))); }}
    let m = block_max(acc, li);
    if (li == 0u) {{ out[group] = bitcast<u32>(scale_of(m)); }}
}}
",
            block_ops(Ct::F32)
        )
    } else {
        format!(
            "var<workgroup> part: array<f32, 256>;
{scale_of}{MAIN}    let group = {GROUP};
    let lines = mt[0];
    let len = mt[1];
    let per = (lines + 15u) / 16u;
    if (group >= per * mt[2]) {{ return; }}
    let bi = group / per;
    let line = (group % per) * 16u + li % 16u;
    var acc = 0.0;
    if (line < lines) {{
        let base = mt[4u + bi] + line;
        for (var j = li / 16u; j < len; j = j + 16u) {{ acc = max(acc, abs(load_a(base + j * lines))); }}
    }}
    part[li] = acc;
    workgroupBarrier();
    if (li < 16u) {{
        var m = 0.0;
        for (var q = 0u; q < 16u; q = q + 1u) {{ m = max(m, part[q * 16u + li]); }}
        if (line < lines) {{ out[bi * lines + line] = bitcast<u32>(scale_of(m)); }}
    }}
}}
"
        )
    };
    program(&[("load_a", dtype, Ct::F32)], None, &body)
}

/// The GEMM on the matrix cores: 16 × 16 × 16 cooperative matrices of f16
/// accumulating in f32 (`wgpu_cooperative_matrix`, RADV and the GPUs with
/// `SHADER_F16` + `SUBGROUP`). The same tiling as [`matmul_tiled`]: a
/// 128 × 128 tile of C per workgroup of 256 threads, K in slabs of 32,
/// the slabs staged in workgroup memory **as f16**, which is where an f32
/// operand is rounded (docs/wgpu.md 3.4, 3.5). The subgroups share the tile
/// by their count: 4 of 64 lanes take 64 × 64 quadrants (16 accumulators),
/// 8 of 32 lanes take 64 × 32 (8). A result tile goes out through
/// workgroup memory so a partial edge tile writes only what is in bounds.
///
/// f16 flushes below 6e-8 and loses digits below 6e-5, and a gradient
/// flowing back through a model is that small (a mean loss over a thousand
/// tokens puts a logit's gradient near 1e-6). So each row of A and column
/// of B is scaled by a power of two from [`line_scales`] as it is staged,
/// and the result is unscaled: exact, since the scales are powers of two,
/// and the cost of two small reductions before the GEMM. Inputs:
/// `[a, b, scales of a's rows, scales of b's columns]`; `meta` as
/// [`matmul_tiled`]'s, the chunk of K a part sums last (`split_k`), a
/// multiple of 32.
pub fn matmul_coop(a: Dtype, b: Dtype, ta: bool, tb: bool) -> Result<String> {
    // The checked, scalar slab loads, for a tile at an edge (or an operand
    // whose rows are not 4-aligned): element `e = li + 256 j` of the slab,
    // split so `e`'s fast index runs along the operand's contiguous
    // dimension.
    let a_load = if ta {
        "let k = e / 128u; let m = e % 128u; var v = 0.0; if (m0 + m < M && kb + k < kend) { v = load_a(a_off + (kb + k) * M + m0 + m); } As[k * 136u + m] = f16(v * Sa[m >> 2u][m & 3u]);"
    } else {
        "let m = e / 32u; let k = e % 32u; var v = 0.0; if (m0 + m < M && kb + k < kend) { v = load_a(a_off + (m0 + m) * K + kb + k); } As[m * 40u + k] = f16(v * Sa[m >> 2u][m & 3u]);"
    };
    let b_load = if tb {
        "let n = e / 32u; let k = e % 32u; var v = 0.0; if (n0 + n < N && kb + k < kend) { v = load_b(b_off + (n0 + n) * K + kb + k); } Bs[n * 40u + k] = f16(v * Sb[n >> 2u][n & 3u]);"
    } else {
        "let k = e / 128u; let n = e % 128u; var v = 0.0; if (n0 + n < N && kb + k < kend) { v = load_b(b_off + (kb + k) * N + n0 + n); } Bs[k * 136u + n] = f16(v * Sb[n >> 2u][n & 3u]);"
    };
    // Rows 4-aligned in the layout each operand has.
    let a_aligned = if ta {
        "(M % 4u == 0u)"
    } else {
        "(K % 4u == 0u)"
    };
    let b_aligned = if tb {
        "(K % 4u == 0u)"
    } else {
        "(N % 4u == 0u)"
    };
    // The vector path split in two, so a slab's global reads can be issued
    // before the previous slab's MMAs and written to workgroup memory after
    // them: `fetch` into registers `ra[j]` / `rb[j]`, `put` from them.
    let (a_fetch4, a_put4) = if ta {
        ("ra[j] = load_a4(a_off + (kb + e4 / 32u) * M + m0 + (e4 % 32u) * 4u);",
         "let m4 = (e4 % 32u) * 4u; let r = (e4 / 32u) * 136u + m4; let v = ra[j] * Sa[m4 >> 2u]; As[r] = f16(v.x); As[r + 1u] = f16(v.y); As[r + 2u] = f16(v.z); As[r + 3u] = f16(v.w);")
    } else {
        ("ra[j] = load_a4(a_off + (m0 + e4 / 8u) * K + kb + (e4 % 8u) * 4u);",
         "let r = (e4 / 8u) * 40u + (e4 % 8u) * 4u; let m = e4 / 8u; let v = ra[j] * Sa[m >> 2u][m & 3u]; As[r] = f16(v.x); As[r + 1u] = f16(v.y); As[r + 2u] = f16(v.z); As[r + 3u] = f16(v.w);")
    };
    let (b_fetch4, b_put4) = if tb {
        ("rb[j] = load_b4(b_off + (n0 + e4 / 8u) * K + kb + (e4 % 8u) * 4u);",
         "let n = e4 / 8u; let r = n * 40u + (e4 % 8u) * 4u; let v = rb[j] * Sb[n >> 2u][n & 3u]; Bs[r] = f16(v.x); Bs[r + 1u] = f16(v.y); Bs[r + 2u] = f16(v.z); Bs[r + 3u] = f16(v.w);")
    } else {
        ("rb[j] = load_b4(b_off + (kb + e4 / 32u) * N + n0 + (e4 % 32u) * 4u);",
         "let n4 = (e4 % 32u) * 4u; let r = (e4 / 32u) * 136u + n4; let v = rb[j] * Sb[n4 >> 2u]; Bs[r] = f16(v.x); Bs[r + 1u] = f16(v.y); Bs[r + 2u] = f16(v.z); Bs[r + 3u] = f16(v.w);")
    };
    // Each slab sits in workgroup memory the way its operand sits in
    // memory, so that staging it writes runs of consecutive f16s (writing
    // across the rows, two bytes at a time, cost more than the MMAs); the
    // fragments are loaded row- or column-major to match. A row is padded
    // (32 + 8, 128 + 8) so the 16 rows of a fragment are off each other's
    // banks.
    let a_frag = |i: usize| {
        if ta {
            format!("                let a{i} = coopLoad<coop_mat16x16<f16, A>>(&As[kk * 136u + r0 + {}u], 136u);\n", 16 * i)
        } else {
            format!("                let a{i} = coopLoadT<coop_mat16x16<f16, A>>(&As[(r0 + {}u) * 40u + kk], 40u);\n", 16 * i)
        }
    };
    let b_frag = |j: usize| {
        if tb {
            format!("                let b{j} = coopLoad<coop_mat16x16<f16, B>>(&Bs[(c0 + {}u) * 40u + kk], 40u);\n", 16 * j)
        } else {
            format!("                let b{j} = coopLoadT<coop_mat16x16<f16, B>>(&Bs[kk * 136u + c0 + {}u], 136u);\n", 16 * j)
        }
    };
    // One subgroup's share: `rows` × `cols` matrices of 16 × 16 at (r0, c0).
    let share = |rows: usize, cols: usize| -> String {
        let mut t = String::new();
        for i in 0..rows {
            for j in 0..cols {
                t += &format!("        var c{i}{j} = coop_mat16x16<f32, C>();\n");
            }
        }
        let mma = {
            let mut m = String::new();
            m += "            workgroupBarrier();\n";
            m += "            for (var kk = 0u; kk < 32u; kk = kk + 16u) {\n";
            for i in 0..rows {
                m += &a_frag(i);
            }
            for j in 0..cols {
                m += &b_frag(j);
            }
            for i in 0..rows {
                for j in 0..cols {
                    m += &format!("                c{i}{j} = coopMultiplyAdd(a{i}, b{j}, c{i}{j});\n");
                }
            }
            m += "            }\n            workgroupBarrier();\n";
            m
        };
        t += "        if (full) {\n";
        t += "            var ra: array<vec4<f32>, 4>;\n            var rb: array<vec4<f32>, 4>;\n";
        t += "            var kb = kbeg;\n";
        t += &format!("            for (var j = 0u; j < 4u; j = j + 1u) {{ let e4 = li + 256u * j; {a_fetch4} {b_fetch4} }}\n");
        t += "            loop {\n";
        t += &format!("                for (var j = 0u; j < 4u; j = j + 1u) {{ let e4 = li + 256u * j; {{ {a_put4} }} {{ {b_put4} }} }}\n");
        t += "                kb = kb + 32u;\n";
        t += "                let more = kb < kend;\n";
        t += &format!("                if (more) {{ for (var j = 0u; j < 4u; j = j + 1u) {{ let e4 = li + 256u * j; {a_fetch4} {b_fetch4} }} }}\n");
        t += &mma.replace("            ", "                ");
        t += "                if (!more) { break; }\n";
        t += "            }\n";
        t += "        } else {\n";
        t += "            for (var kb = kbeg; kb < kend; kb = kb + 32u) {\n";
        t += &format!("                for (var j = 0u; j < 16u; j = j + 1u) {{ let e = li + 256u * j; {a_load} }}\n");
        t += &format!("                for (var j = 0u; j < 16u; j = j + 1u) {{ let e = li + 256u * j; {b_load} }}\n");
        t += &mma.replace("            ", "                ");
        t += "            }\n";
        t += "        }\n";
        // Out through this subgroup's 16 × 16 of workgroup memory.
        for i in 0..rows {
            for j in 0..cols {
                t += &format!(
                    "        coopStoreT(c{i}{j}, &Cs[sg * 256u], 16u);\n        subgroupBarrier();\n        for (var e = sl; e < 256u; e = e + ssz) {{ let ml = r0 + {}u + e / 16u; let nl = c0 + {}u + e % 16u; let m = m0 + ml; let n = n0 + nl; if (m < M && n < N) {{ out[c_off + m * N + n] = bitcast<u32>(Cs[sg * 256u + e] / (Sa[ml >> 2u][ml & 3u] * Sb[nl >> 2u][nl & 3u])); }} }}\n        subgroupBarrier();\n",
                    16 * i, 16 * j
                );
            }
        }
        t
    };
    let body = format!(
        "var<workgroup> As: array<f16, 5120>;
var<workgroup> Bs: array<f16, 5120>;
var<workgroup> Cs: array<f32, 2048>;
var<workgroup> Sa: array<vec4<f32>, 32>;
var<workgroup> Sb: array<vec4<f32>, 32>;
var<workgroup> shape: vec4<u32>;
var<workgroup> offsets: vec4<u32>;
var<workgroup> range: vec2<u32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32,
        @builtin(subgroup_id) sg: u32, @builtin(num_subgroups) ns: u32,
        @builtin(subgroup_invocation_id) sl: u32, @builtin(subgroup_size) ssz: u32) {{
    // The cooperative ops must sit in uniform control flow, and a storage
    // read (or a builtin) is not one to the validator: the loop bounds go
    // through workgroup memory and `workgroupUniformLoad`.
    // `wg.z` is a part of K and a batch entry (`split_k`): the part's
    // range of K is `[kbeg, kend)`, and its C goes to its own slice.
    let bi = wg.z % mt[5];
    let m0 = wg.y * 128u;
    let n0 = wg.x * 128u;
    if (li == 0u) {{
        let M = mt[0];
        let N = mt[1];
        let K = mt[2];
        let a_off = mt[6u + bi];
        let b_off = mt[6u + mt[5] + bi];
        // An interior tile of aligned operands takes the vector loads.
        let chunk = mt[6u + 2u * mt[5]];
        let kbeg = (wg.z / mt[5]) * chunk;
        range = vec2<u32>(kbeg, min(K, kbeg + chunk));
        let full = (m0 + 128u <= M) && (n0 + 128u <= N) && (K % 32u == 0u) && (chunk % 32u == 0u) && {a_aligned} && {b_aligned} && (a_off % 4u == 0u) && (b_off % 4u == 0u);
        shape = vec4<u32>(M, N, K, ns);
        offsets = vec4<u32>(a_off, b_off, u32(full), 0u);
    }}
    let u = workgroupUniformLoad(&shape);
    let o = workgroupUniformLoad(&offsets);
    let M = u.x;
    let N = u.y;
    let K = u.z;
    let a_off = o.x;
    let b_off = o.y;
    let full = o.z != 0u;
    let kr = workgroupUniformLoad(&range);
    let kbeg = kr.x;
    let kend = kr.y;
    let c_off = wg.z * M * N;
    // The tile's row and column scales (`line_scales`): a power of two per
    // line that puts its largest element in [1, 2), so an f16 slab holds a
    // line of 1e-7s as well as one of 1s. Undone in the epilogue. Held as
    // vec4s so a vector load along the line axis scales with one read.
    if (li < 128u) {{
        var s = 1.0;
        if (m0 + li < M) {{ s = load_sa(bi * M + m0 + li); }}
        Sa[li >> 2u][li & 3u] = s;
    }} else {{
        let n = li - 128u;
        var s = 1.0;
        if (n0 + n < N) {{ s = load_sb(bi * N + n0 + n); }}
        Sb[n >> 2u][n & 3u] = s;
    }}
    workgroupBarrier();
    if (u.w == 4u) {{
        let r0 = (sg / 2u) * 64u;
        let c0 = (sg % 2u) * 64u;
{}    }} else {{
        let r0 = (sg / 4u) * 64u;
        let c0 = (sg % 4u) * 32u;
{}    }}
}}
",
        share(4, 4),
        share(4, 2)
    );
    let program = program(
        &[
            ("load_a", a, Ct::F32),
            ("load_b", b, Ct::F32),
            ("load_sa", Dtype::Float32, Ct::F32),
            ("load_sb", Dtype::Float32, Ct::F32),
        ],
        None,
        &body,
    )?;
    Ok(format!(
        "enable f16;\nenable wgpu_cooperative_matrix;\n{program}{}{}",
        load4("load_a", "in0", a)?,
        load4("load_b", "in1", b)?
    ))
}

// --- scatter-add, in place and in order (docs/wgpu.md 3.7) ---

/// `out[ids[j], c] += g[j, c]` for every id `j`, by one thread per column
/// `c`: deterministic, whatever the ids. `out` already holds the table;
/// `in0` the i32 ids, `in1` the updates; `meta = [inner, n_ids, rows]`.
pub fn scatter_add(out: Dtype, g: Dtype) -> Result<String> {
    let ct = Ct::of(out)?;
    let body = format!(
        "{}{MAIN}    let c = {GROUP} * 256u + li;
    let inner = mt[0];
    let n = mt[1];
    let rows = mt[2];
    if (c >= inner) {{ return; }}
    for (var j = 0u; j < n; j = j + 1u) {{
        var id = load_a(j);
        if (id < 0) {{ id = id + i32(rows); }}
        let o = u32(id) * inner + c;
        out[o] = encode(load_o(o) + load_b(j * inner + c));
    }}
}}
",
        load("load_o", "out", out, ct)?
    );
    program(
        &[("load_a", Dtype::Int32, Ct::I32), ("load_b", g, ct)],
        Some((out, ct)),
        &body,
    )
}

/// `out[o, ids[o, t, i], i] += g[o, t, i]` by one thread per line
/// `(o, i)`, in order of `t`. `meta = [outer, inner, axis_len, t_len]`.
pub fn scatter_add_along(out: Dtype, g: Dtype) -> Result<String> {
    let ct = Ct::of(out)?;
    let body = format!(
        "{}{MAIN}    let line = {GROUP} * 256u + li;
    let outer = mt[0];
    let inner = mt[1];
    let axis_len = mt[2];
    let t_len = mt[3];
    if (line >= outer * inner) {{ return; }}
    let o = line / inner;
    let i = line % inner;
    for (var t = 0u; t < t_len; t = t + 1u) {{
        let p = (o * t_len + t) * inner + i;
        var id = load_a(p);
        if (id < 0) {{ id = id + i32(axis_len); }}
        let q = (o * axis_len + u32(id)) * inner + i;
        out[q] = encode(load_o(q) + load_b(p));
    }}
}}
",
        load("load_o", "out", out, ct)?
    );
    program(
        &[("load_a", Dtype::Int32, Ct::I32), ("load_b", g, ct)],
        Some((out, ct)),
        &body,
    )
}
