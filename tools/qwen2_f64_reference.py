#!/usr/bin/env python3
"""An f64 arbiter for two backends' gradients (docs/wgpu.md Phase 4).

Two f32 backends disagree on a gradient at 1e-4 and neither can say which
is right; this can. It is the Qwen2 forward tools/autodiff_parity.rb's
`--model llama` dump evaluates (same rows, same next-token loss), written
in numpy f64, plus the gradient at chosen weight elements by central
differences in f64. It reads the published bf16 checkpoint itself (no
torch, no safetensors package) and prints, per probe, the f64 gradient
and each backend's, scaled by the backend's largest gradient of that
weight.

    python3 tools/qwen2_f64_reference.py <model dir> <dump A> <dump B> \
      [probes per weight] [weight paths...]

Probes are the elements the two dumps disagree on most and the largest
gradients; weights default to a few across the depth. A forward is about
five seconds on sixteen cores, and a probe is two of them.
"""
import json
import struct
import sys
import time

import numpy as np

model_dir, wgpu_dir, mlx_dir = sys.argv[1:4]
probes_per_param = int(sys.argv[4]) if len(sys.argv) > 4 else 6
cfg = json.load(open(f"{model_dir}/config.json"))
H, I, NH, NKV, NL = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["num_hidden_layers"]
EPS, THETA, V = cfg["rms_norm_eps"], cfg["rope_theta"], cfg["vocab_size"]
HD = H // NH
SEQ, ROWS = 8, 2

def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            b, e = meta["data_offsets"]
            f.seek(base + b)
            raw = f.read(e - b)
            if meta["dtype"] == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                arr = u16.view(np.float32).astype(np.float64)
            elif meta["dtype"] == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
            else:
                raise SystemExit(f"{name}: {meta['dtype']}")
            out[name] = arr.reshape(meta["shape"])
        return out

t0 = time.time()
W = read_safetensors(f"{model_dir}/model.safetensors")
print(f"weights read in {time.time()-t0:.1f}s, {len(W)} tensors", flush=True)

# The parity tool's rows: deterministic ids, the second row two shorter.
def rows(vocab, seq, count):
    out = []
    for r in range(count):
        length = seq if r == 0 else max(seq - 2, 1)
        out.append([((i * 137) + (r * 31) + 11) % min(vocab, 30_000) for i in range(length)])
    return out
pad = cfg.get("pad_token_id") or cfg.get("eos_token_id", 0)
rs = rows(V, SEQ, ROWS)
ids = np.array([r + [pad] * (SEQ - len(r)) for r in rs])
targets = np.concatenate([ids[:, 1:], ids[:, -1:]], axis=1)
kept = np.array([[1.0 if i + 1 < len(r) else 0.0 for i in range(SEQ)] for r in rs])

inv_freq = 1.0 / (THETA ** (np.arange(0, HD, 2, dtype=np.float64) / HD))
angles = np.arange(SEQ, dtype=np.float64)[:, None] * inv_freq[None, :]  # [L, HD/2]
cos, sin = np.cos(angles), np.sin(angles)

def rope(x):  # x [B, L, nh, HD], rotate-half pairs (i, i + HD/2)
    x1, x2 = x[..., : HD // 2], x[..., HD // 2 :]
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)

def rms(x, w):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * w

causal = np.triu(np.ones((SEQ, SEQ), dtype=bool), 1)

def forward():
    x = W["model.embed_tokens.weight"][ids]  # [B, L, H]
    B = x.shape[0]
    for l in range(NL):
        p = f"model.layers.{l}."
        h = rms(x, W[p + "input_layernorm.weight"])
        q = h @ W[p + "self_attn.q_proj.weight"].T + W[p + "self_attn.q_proj.bias"]
        k = h @ W[p + "self_attn.k_proj.weight"].T + W[p + "self_attn.k_proj.bias"]
        v = h @ W[p + "self_attn.v_proj.weight"].T + W[p + "self_attn.v_proj.bias"]
        q = rope(q.reshape(B, SEQ, NH, HD))
        k = rope(k.reshape(B, SEQ, NKV, HD))
        v = v.reshape(B, SEQ, NKV, HD)
        rep = NH // NKV
        k = np.repeat(k, rep, axis=2)
        v = np.repeat(v, rep, axis=2)
        scores = np.einsum("blhd,bmhd->bhlm", q, k) / np.sqrt(HD)
        scores = np.where(causal[None, None], -np.inf, scores)
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        out = np.einsum("bhlm,bmhd->blhd", probs, v).reshape(B, SEQ, H)
        x = x + out @ W[p + "self_attn.o_proj.weight"].T
        h2 = rms(x, W[p + "post_attention_layernorm.weight"])
        gate = h2 @ W[p + "mlp.gate_proj.weight"].T
        up = h2 @ W[p + "mlp.up_proj.weight"].T
        act = gate / (1.0 + np.exp(-gate)) * up
        x = x + act @ W[p + "mlp.down_proj.weight"].T
    x = rms(x, W["model.norm.weight"])
    logits = x @ W["model.embed_tokens.weight"].T  # tied
    m = logits.max(axis=-1, keepdims=True)
    lse = (m + np.log(np.exp(logits - m).sum(axis=-1, keepdims=True)))[..., 0]
    picked = np.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
    ce = lse - picked
    return float((ce * kept).sum() / kept.sum())

t0 = time.time()
loss = forward()
print(f"f64 loss {loss:.9f} ({time.time()-t0:.2f}s per forward)", flush=True)

def dump(dir_):
    index = json.load(open(f"{dir_}/index.json"))
    print(f"{dir_.split('/')[-1]}: loss {index['loss']!r} on {index['engine'].get('backend')}")
    return index
iw, im = dump(wgpu_dir), dump(mlx_dir)
print(f"loss: wgpu - f64 = {iw['loss']-loss:+.3e}, mlx - f64 = {im['loss']-loss:+.3e}", flush=True)

def grads(index, dir_, path):
    meta = index["params"][path]
    return np.fromfile(f"{dir_}/{meta['file']}", dtype=np.float32).astype(np.float64).reshape(meta["shape"])

probe_params = list(sys.argv[5:]) or [
    "m.model.layers.3.mlp.gate_proj.weight",
    "m.model.layers.0.self_attn.q_proj.weight",
    "m.model.layers.23.mlp.down_proj.weight",
    "m.model.layers.12.input_layernorm.weight",
]
h = 1e-4
summary = []
for path in probe_params:
    gw, gm = grads(iw, wgpu_dir, path), grads(im, mlx_dir, path)
    key = path[len("m."):]
    Wt = W[key]
    assert Wt.shape == gw.shape, (Wt.shape, gw.shape)
    scale = np.abs(gm).max()
    diff = np.abs(gw - gm).ravel()
    # Where the two disagree most, and where the gradient is largest.
    picks = list(np.argsort(diff)[-probes_per_param:]) + list(np.argsort(np.abs(gm).ravel())[-probes_per_param:])
    print(f"\n{path} shape {list(Wt.shape)} scale(max|mlx|) {scale:.3e} max|wgpu-mlx| {diff.max():.3e} (rel {diff.max()/scale:.2e})")
    print(f"  {'index':>12} {'f64 grad':>14} {'wgpu':>14} {'mlx':>14} {'wgpu-f64':>11} {'mlx-f64':>11}  (/scale)")
    for flat in picks:
        idx = np.unravel_index(flat, Wt.shape)
        orig = Wt[idx]
        Wt[idx] = orig + h
        lp = forward()
        Wt[idx] = orig - h
        lm = forward()
        Wt[idx] = orig
        g = (lp - lm) / (2 * h)
        ew, em = (gw[idx] - g) / scale, (gm[idx] - g) / scale
        summary.append((path, abs(ew), abs(em)))
        print(f"  {str(tuple(int(i) for i in idx)):>12} {g:14.6e} {gw[idx]:14.6e} {gm[idx]:14.6e} {ew:11.2e} {em:11.2e}", flush=True)
print("\nworst |backend - f64| / scale over the probes:")
for path in probe_params:
    ws = [e for p, e, _ in summary if p == path]
    ms = [e for p, _, e in summary if p == path]
    print(f"  {path:50} wgpu {max(ws):.2e}  mlx {max(ms):.2e}")
