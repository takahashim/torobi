//! What the wgpu backend does on the host: the 16-bit conversions, the
//! packing of numbers into the words a buffer holds, safetensors files,
//! and affine quantization (which runs once per weight at open, and is
//! simpler to get bit-right here than in a kernel).

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

use anyhow::{bail, Context, Result};

use super::wgsl::is_16bit;
use crate::backend::{Dtype, Quantization};
use crate::tensor::Values;

// --- 16-bit floats ---

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round to nearest even, as the kernels do (`f32_to_bf16`).
pub fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return ((u >> 16) | 0x40) as u16;
    }
    let lsb = (u >> 16) & 1;
    ((u.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

pub fn f16_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

pub fn f32_to_f16(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}

/// `x` rounded to what `dtype` can hold, as f32: how a constant is made in
/// a half dtype before it meets a half value.
pub fn rounded_to(x: f32, dtype: Dtype) -> f32 {
    match dtype {
        Dtype::Bfloat16 => bf16_to_f32(f32_to_bf16(x)),
        Dtype::Float16 => f16_to_f32(f32_to_f16(x)),
        _ => x,
    }
}

// --- words ---

/// Two 16-bit elements to a word, the even one low.
fn pack16(halves: impl ExactSizeIterator<Item = u16>) -> Vec<u32> {
    let n = halves.len();
    let mut out = vec![0u32; n.div_ceil(2)];
    for (i, h) in halves.enumerate() {
        out[i / 2] |= (h as u32) << ((i % 2) * 16);
    }
    out
}

fn unpack16(words: &[u32], n: usize) -> impl Iterator<Item = u16> + '_ {
    (0..n).map(move |i| ((words[i / 2] >> ((i % 2) * 16)) & 0xffff) as u16)
}

/// `values` as the words a buffer of `dtype` holds them in.
pub fn pack_f32(dtype: Dtype, values: &[f32]) -> Result<Vec<u32>> {
    Ok(match dtype {
        Dtype::Float32 => values.iter().map(|v| v.to_bits()).collect(),
        Dtype::Bfloat16 => pack16(values.iter().map(|&v| f32_to_bf16(v))),
        Dtype::Float16 => pack16(values.iter().map(|&v| f32_to_f16(v))),
        Dtype::Int32 => values.iter().map(|&v| (v as i32) as u32).collect(),
        Dtype::Uint32 => values.iter().map(|&v| v as u32).collect(),
        Dtype::Bool => values.iter().map(|&v| (v != 0.0) as u32).collect(),
        other => bail!("{other:?} is not a dtype the wgpu backend holds"),
    })
}

pub fn pack_i32(dtype: Dtype, values: &[i32]) -> Result<Vec<u32>> {
    Ok(match dtype {
        Dtype::Int32 => values.iter().map(|&v| v as u32).collect(),
        Dtype::Uint32 => values.iter().map(|&v| v as u32).collect(),
        Dtype::Bool => values.iter().map(|&v| (v != 0) as u32).collect(),
        _ => pack_f32(dtype, &values.iter().map(|&v| v as f32).collect::<Vec<_>>())?,
    })
}

/// The numbers `n` elements of `dtype` held in `words` stand for: i32
/// stays i32, everything else is read as f32 (`Backend::download`).
pub fn unpack(dtype: Dtype, words: &[u32], n: usize) -> Result<Values> {
    Ok(match dtype {
        Dtype::Int32 => Values::I32(words[..n].iter().map(|&w| w as i32).collect()),
        Dtype::Float32 => Values::F32(words[..n].iter().map(|&w| f32::from_bits(w)).collect()),
        Dtype::Bfloat16 => Values::F32(unpack16(words, n).map(bf16_to_f32).collect()),
        Dtype::Float16 => Values::F32(unpack16(words, n).map(f16_to_f32).collect()),
        Dtype::Uint32 => Values::F32(words[..n].iter().map(|&w| w as f32).collect()),
        Dtype::Bool => Values::F32(words[..n].iter().map(|&w| (w != 0) as u32 as f32).collect()),
        other => bail!("{other:?} is not a dtype the wgpu backend holds"),
    })
}

pub fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_ne_bytes()).collect()
}

pub fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// --- safetensors ---

/// One tensor read from a file: its dtype, shape, and words as a buffer
/// of that dtype holds them.
pub struct Stored {
    pub dtype: Dtype,
    pub shape: Vec<i32>,
    pub words: Vec<u32>,
}

fn dtype_named(name: &str) -> Result<Dtype> {
    Ok(match name {
        "F32" => Dtype::Float32,
        "BF16" => Dtype::Bfloat16,
        "F16" => Dtype::Float16,
        "I32" => Dtype::Int32,
        "U32" => Dtype::Uint32,
        "BOOL" => Dtype::Bool,
        other => bail!("safetensors dtype {other} is not one the wgpu backend reads (F32, BF16, F16, I32, U32, BOOL)"),
    })
}

fn dtype_name(dtype: Dtype) -> Result<&'static str> {
    Ok(match dtype {
        Dtype::Float32 => "F32",
        Dtype::Bfloat16 => "BF16",
        Dtype::Float16 => "F16",
        Dtype::Int32 => "I32",
        Dtype::Uint32 => "U32",
        Dtype::Bool => "BOOL",
        other => bail!("{other:?} is not a dtype the wgpu backend writes"),
    })
}

/// Bytes per element in the file.
fn stored_bytes(dtype: Dtype) -> usize {
    match dtype {
        Dtype::Bool => 1,
        d if is_16bit(d) => 2,
        _ => 4,
    }
}

/// The header's `__metadata__`.
pub type Metadata = HashMap<String, String>;

/// Every tensor in a safetensors file, with the header's metadata.
pub fn read_safetensors(path: &Path) -> Result<(Vec<(String, Stored)>, Metadata)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() < 8 {
        bail!(
            "{} is not a safetensors file: shorter than its header length",
            path.display()
        );
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(
        bytes
            .get(8..8 + header_len)
            .with_context(|| format!("{}: header runs past the file", path.display()))?,
    )
    .with_context(|| format!("{}: the header is not JSON", path.display()))?;
    let data = &bytes[8 + header_len..];
    let object = header
        .as_object()
        .with_context(|| format!("{}: the header is not an object", path.display()))?;
    let mut metadata = HashMap::new();
    let mut tensors = Vec::new();
    for (name, entry) in object {
        if name == "__metadata__" {
            if let Some(map) = entry.as_object() {
                for (k, v) in map {
                    metadata.insert(k.clone(), v.as_str().unwrap_or_default().to_string());
                }
            }
            continue;
        }
        let dtype = dtype_named(entry["dtype"].as_str().unwrap_or(""))
            .with_context(|| format!("{}: tensor {name}", path.display()))?;
        let shape: Vec<i32> = entry["shape"]
            .as_array()
            .context("a shape")?
            .iter()
            .map(|d| d.as_i64().unwrap_or(0) as i32)
            .collect();
        let offsets = entry["data_offsets"].as_array().context("data offsets")?;
        let (start, end) = (
            offsets[0].as_u64().unwrap_or(0) as usize,
            offsets[1].as_u64().unwrap_or(0) as usize,
        );
        let raw = data
            .get(start..end)
            .with_context(|| format!("{}: tensor {name} runs past the file", path.display()))?;
        let n: usize = shape.iter().map(|&d| d as usize).product();
        if raw.len() != n * stored_bytes(dtype) {
            bail!(
                "{}: tensor {name} has {} bytes for {n} values of {dtype:?}",
                path.display(),
                raw.len()
            );
        }
        let words = match dtype {
            Dtype::Bool => raw.iter().map(|&b| (b != 0) as u32).collect(),
            d if is_16bit(d) => {
                let mut padded = raw.to_vec();
                if padded.len() % 4 != 0 {
                    padded.extend_from_slice(&[0, 0]);
                }
                padded
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            }
            _ => raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        };
        tensors.push((
            name.clone(),
            Stored {
                dtype,
                shape,
                words,
            },
        ));
    }
    Ok((tensors, metadata))
}

/// Writes `named` as a safetensors file; `words` are as a buffer holds
/// them, with `n` elements each.
pub fn write_safetensors(
    named: &[(&str, Dtype, &[i32], &[u32])],
    metadata: Option<&HashMap<String, String>>,
    path: &Path,
) -> Result<()> {
    let mut header = serde_json::Map::new();
    if let Some(metadata) = metadata {
        let map: serde_json::Map<String, serde_json::Value> = metadata
            .iter()
            .map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone())))
            .collect();
        header.insert("__metadata__".into(), serde_json::Value::Object(map));
    }
    let mut data: Vec<u8> = Vec::new();
    let mut sorted: Vec<&(&str, Dtype, &[i32], &[u32])> = named.iter().collect();
    sorted.sort_by_key(|(name, ..)| *name);
    for (name, dtype, shape, words) in sorted {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let start = data.len();
        match dtype {
            Dtype::Bool => data.extend(words[..n].iter().map(|&w| (w != 0) as u8)),
            d if is_16bit(*d) => {
                for h in unpack16(words, n) {
                    data.extend_from_slice(&h.to_le_bytes());
                }
            }
            _ => {
                for w in &words[..n] {
                    data.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        header.insert(
            name.to_string(),
            serde_json::json!({ "dtype": dtype_name(*dtype)?, "shape": shape, "data_offsets": [start, data.len()] }),
        );
    }
    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }
    let mut file =
        std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    file.write_all(&header_bytes)?;
    file.write_all(&data)?;
    Ok(())
}

// --- affine quantization (MLX's `quantize`, mode affine) ---

/// The three arrays of an affine-quantized matrix, as words: the packed
/// weight (`u32`, `[rows, k × bits / 32]`), and the scales and biases in
/// `dtype` (`[rows, k / group_size]`).
pub struct Packed {
    pub weight: Vec<u32>,
    pub scales: Vec<u32>,
    pub biases: Vec<u32>,
}

/// `w` (`[rows, k]`, as f32) quantized along its last axis as MLX does it:
/// per group, the range is mapped onto `2^bits - 1` steps, the edge with
/// the larger magnitude is made exactly representable, and the scales and
/// biases are rounded to `dtype` before anything is quantized against them.
pub fn affine_quantize(
    w: &[f32],
    rows: usize,
    k: usize,
    quantization: Quantization,
    dtype: Dtype,
) -> Result<Packed> {
    let (gs, bits) = (quantization.group_size as usize, quantization.bits as usize);
    if !matches!(gs, 32 | 64 | 128) {
        bail!("group size {gs} is not one of 32, 64, 128");
    }
    if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
        bail!("{bits} bits is not one of 2, 3, 4, 5, 6, 8");
    }
    if !k.is_multiple_of(gs) {
        bail!("the last axis ({k}) is not a multiple of the group size ({gs})");
    }
    let n_bins = ((1u32 << bits) - 1) as f32;
    let groups = k / gs;
    let words_per_row = k * bits / 32;
    let mut weight = vec![0u32; rows * words_per_row];
    let mut scales = Vec::with_capacity(rows * groups);
    let mut biases = Vec::with_capacity(rows * groups);
    for r in 0..rows {
        for g in 0..groups {
            let group = &w[r * k + g * gs..r * k + (g + 1) * gs];
            let w_max = group.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let w_min = group.iter().copied().fold(f32::INFINITY, f32::min);
            let mask = w_min.abs() > w_max.abs();
            let mut scale = ((w_max - w_min) / n_bins).max(1e-7);
            if !mask {
                scale = -scale;
            }
            let edge = if mask { w_min } else { w_max };
            let q0 = (edge / scale).round_ties_even();
            if q0 != 0.0 {
                scale = edge / q0;
            }
            let bias = if q0 == 0.0 { 0.0 } else { edge };
            // Stored in the matrix's dtype, so the numbers used from here
            // are the numbers that are kept.
            let scale = rounded_to(scale, dtype);
            let bias = rounded_to(bias, dtype);
            scales.push(scale);
            biases.push(bias);
            for (j, &x) in group.iter().enumerate() {
                let q = ((x - bias) / scale).round_ties_even().clamp(0.0, n_bins) as u32;
                let col = g * gs + j;
                let bit = col * bits;
                let word = r * words_per_row + bit / 32;
                let shift = bit % 32;
                weight[word] |= q << shift;
                if shift + bits > 32 {
                    weight[word + 1] |= q >> (32 - shift);
                }
            }
        }
    }
    Ok(Packed {
        weight,
        scales: pack_f32(dtype, &scales)?,
        biases: pack_f32(dtype, &biases)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounds_to_nearest_even_and_keeps_nan() {
        assert_eq!(bf16_to_f32(f32_to_bf16(1.0)), 1.0);
        // 1 + 2^-8 is halfway between two bf16 values; even wins (1.0).
        assert_eq!(bf16_to_f32(f32_to_bf16(1.0 + 1.0 / 256.0)), 1.0);
        // Just above halfway rounds up.
        assert_eq!(
            bf16_to_f32(f32_to_bf16(1.0 + 1.5 / 256.0)),
            1.0 + 1.0 / 128.0
        );
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
        assert_eq!(bf16_to_f32(f32_to_bf16(-2.5)), -2.5);
    }

    #[test]
    fn sixteen_bit_values_pack_two_to_a_word_even_low() {
        let words = pack_f32(Dtype::Bfloat16, &[1.0, -2.0, 0.5]).unwrap();
        assert_eq!(words.len(), 2);
        assert_eq!(words[0] & 0xffff, f32_to_bf16(1.0) as u32);
        assert_eq!(words[0] >> 16, f32_to_bf16(-2.0) as u32);
        assert_eq!(words[1], f32_to_bf16(0.5) as u32);
        match unpack(Dtype::Bfloat16, &words, 3).unwrap() {
            Values::F32(v) => assert_eq!(v, vec![1.0, -2.0, 0.5]),
            _ => panic!("bf16 reads as f32"),
        }
    }

    #[test]
    fn a_safetensors_file_round_trips_every_dtype() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.safetensors");
        let f = pack_f32(Dtype::Float32, &[1.0, 2.0, 3.0]).unwrap();
        let h = pack_f32(Dtype::Bfloat16, &[1.0, -2.0, 0.5]).unwrap();
        let i = pack_i32(Dtype::Int32, &[7, -1]).unwrap();
        let b = pack_f32(Dtype::Bool, &[1.0, 0.0, 1.0]).unwrap();
        let mut metadata = HashMap::new();
        metadata.insert("format".to_string(), "pt".to_string());
        write_safetensors(
            &[
                ("f", Dtype::Float32, &[3], &f),
                ("h", Dtype::Bfloat16, &[3], &h),
                ("i", Dtype::Int32, &[2], &i),
                ("b", Dtype::Bool, &[3], &b),
            ],
            Some(&metadata),
            &path,
        )
        .unwrap();
        let (tensors, meta) = read_safetensors(&path).unwrap();
        assert_eq!(meta.get("format").map(String::as_str), Some("pt"));
        let by_name: HashMap<_, _> = tensors.into_iter().collect();
        assert_eq!(by_name["f"].words, f);
        assert_eq!(by_name["h"].words, h);
        assert_eq!(by_name["h"].dtype, Dtype::Bfloat16);
        assert_eq!(by_name["i"].words, i);
        assert_eq!(by_name["b"].words, b);
        assert_eq!(by_name["b"].shape, vec![3]);
    }

    #[test]
    fn quantizing_round_trips_values_on_the_grid() {
        // A group whose values sit on 15 even steps dequantizes exactly.
        let k = 32;
        let w: Vec<f32> = (0..k).map(|j| (j % 16) as f32 * 0.5 - 2.0).collect();
        let q = Quantization {
            group_size: 32,
            bits: 4,
            mode: crate::backend::Mode::Affine,
        };
        let packed = affine_quantize(&w, 1, k, q, Dtype::Float32).unwrap();
        let scale = f32::from_bits(packed.scales[0]);
        let bias = f32::from_bits(packed.biases[0]);
        for (j, &x) in w.iter().enumerate() {
            let bit = j * 4;
            let word = packed.weight[bit / 32];
            let qv = (word >> (bit % 32)) & 0xf;
            let back = qv as f32 * scale + bias;
            assert!((back - x).abs() < 1e-6, "{j}: {x} came back as {back}");
        }
    }
}
