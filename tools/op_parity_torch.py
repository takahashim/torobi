#!/usr/bin/env python3
"""The PyTorch side of tools/op_parity.rb: the same LoRA step in f64 and
f32, the same points hooked by their module names, and the table of how
far torobi's and PyTorch f32's values and gradients are from f64's.

    python3 tools/op_parity_torch.py <dump> [--loss logsumexp|cross_entropy] [--detail KIND...]
    python3 tools/op_parity_torch.py --summary <dump> <dump> ...

The batch, the adapter's settings and its starting weights come from the
dump, so both sides run one step from one state. Writes
`<dump>/compare.json` and prints, per kind of tag (the path with its layer
taken out), the median over layers of the relative L2 distance from f64
over the real positions, forward and backward, torobi's and PyTorch
f32's; then each lora_B gradient's max |Δ| / max |g|. `--detail KIND`
prints a kind layer by layer ("mlp.down_proj:in"). `--summary` puts
several dumps' compare.json side by side: one batch's worst case moves a
lot from batch to batch.

The loss is the next token's, averaged over the kept positions. By default
PyTorch computes it as logsumexp written out; `--loss cross_entropy` uses
torch's own, whose CPU log_softmax loses accuracy as the vocabulary grows
(about 1e-5 at Qwen's 151936), which makes PyTorch f32 look farther from
f64 than its arithmetic is (docs/wgpu.md, 2026-12-06).

Needs torch and transformers; the f64 model is about 4 GB for Qwen2.5-0.5B.
"""
import json
import os
import re
import struct
import sys

import numpy as np


def read_lora(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        out = {}
        for k, m in header.items():
            if k == "__metadata__" or ".lora_" not in k:
                continue
            a, b = m["data_offsets"]
            f.seek(8 + n + a)
            out[k] = np.frombuffer(f.read(b - a), dtype="<f4").reshape(m["shape"]).copy()
    return out


def run(dump, index, real, loss_form):
    import torch
    from transformers import AutoModelForCausalLM

    lora = index["lora"]
    scale = lora["alpha"] / lora["rank"]
    started = read_lora(os.path.join(dump, "checkpoint", "parameters.safetensors"))
    model = AutoModelForCausalLM.from_pretrained(index["model"], torch_dtype=real,
                                                 attn_implementation="eager")
    model.train(False)
    for p in model.parameters():
        p.requires_grad_(False)
    modules = dict(model.named_modules())

    # The adapter first, so a hook on a projection's output sees it.
    params = {}
    for name, module in modules.items():
        if name.rsplit(".", 1)[-1] not in lora["on"] or not name.startswith("model.layers."):
            continue
        a = torch.nn.Parameter(torch.from_numpy(started[f"m.{name}.lora_A.weight"]).to(real))
        b = torch.nn.Parameter(torch.from_numpy(started[f"m.{name}.lora_B.weight"]).to(real))
        params[f"m.{name}.lora_A.weight"], params[f"m.{name}.lora_B.weight"] = a, b
        module.register_forward_hook(lambda m, i, o, a=a, b=b: o + scale * ((i[0] @ a.t()) @ b.t()))

    captured = {}

    def keep(path, t):
        if not t.requires_grad:
            t = t.detach().requires_grad_(True)
        t.retain_grad()
        captured[path] = t
        return t

    for path in index["tags"]:
        name, _, side = path.partition(":")
        module = modules[name]
        if side == "in":
            def before(m, args, kwargs, path=path):
                if args:
                    return (keep(path, args[0]),) + tuple(args[1:]), kwargs
                kwargs = dict(kwargs)
                kwargs["hidden_states"] = keep(path, kwargs["hidden_states"])
                return args, kwargs
            module.register_forward_pre_hook(before, with_kwargs=True)
        else:
            module.register_forward_hook(lambda m, i, o, path=path: keep(path, o))

    ids = torch.tensor(index["input_ids"])
    targets = torch.tensor(index["targets"])
    kept = torch.tensor(index["kept"], dtype=real)
    logits = model(input_ids=ids).logits.to(real)
    if loss_form == "cross_entropy":
        each = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                                                 reduction="none").reshape(targets.shape)
    else:
        top = logits.max(-1, keepdim=True).values.detach()
        each = (logits - top).exp().sum(-1).log() + top[..., 0] - logits.gather(-1, targets[..., None])[..., 0]
    loss = (each * kept).sum() / kept.sum()
    loss.backward()
    values = {k: (v.detach().double().numpy(), v.grad.double().numpy()) for k, v in captured.items()}
    grads = {k: p.grad.double().numpy() for k, p in params.items()}
    return loss.item(), values, grads


def compare(dump, loss_form, detail):
    import torch
    torch.set_num_threads(os.cpu_count() or 8)
    index = json.load(open(os.path.join(dump, "index.json")))
    l64, v64, g64 = run(dump, index, torch.float64, loss_form)
    l32, v32, g32 = run(dump, index, torch.float32, loss_form)
    real = np.zeros(np.array(index["kept"]).shape, bool)
    for i, n in enumerate(index["lengths"]):
        real[i, :n] = True

    def read(i, ext, shape):
        return np.fromfile(os.path.join(dump, f"{i:04d}.{ext}"), dtype="<f4").reshape(shape).astype(np.float64)

    def rel(x, ref):
        x, ref = x[real], ref[real]
        return float(np.linalg.norm(x - ref) / max(np.linalg.norm(ref), 1e-300))

    tags = []
    for path, meta in index["tags"].items():
        value, grad = read(meta["i"], "act", meta["shape"]), read(meta["i"], "grad", meta["shape"])
        (r_value, r_grad), (t_value, t_grad) = v64[path], v32[path]
        tags.append([path, rel(value, r_value), rel(t_value, r_value), rel(grad, r_grad), rel(t_grad, r_grad)])
    params = []
    for path, meta in index["params"].items():
        ref = g64.get(path)
        if ref is None or not np.abs(ref).max() > 0:
            continue
        got = np.fromfile(os.path.join(dump, f"{meta['i']:04d}.param"), dtype="<f4").reshape(meta["shape"])
        scale = np.abs(ref).max()
        params.append([path, float(np.abs(got - ref).max() / scale), float(np.abs(g32[path] - ref).max() / scale)])
    result = {"loss_form": loss_form, "loss": {"f64": l64, "torch_f32": l32, "torobi": index["loss"]},
              "tags": tags, "params": params}
    json.dump(result, open(os.path.join(dump, "compare.json"), "w"), indent=0)
    report(result, detail)


def kind(path):
    m = re.match(r"model\.layers\.(\d+)(?:\.(.*)|:in)?\Z", path)
    if not m:
        return 99, path
    return int(m[1]), m[2] or "(layer input)"


def report(result, detail):
    loss = result["loss"]
    print(f"loss f64 {loss['f64']:.9f}   torch f32 {loss['torch_f32'] - loss['f64']:+.2e}   "
          f"torobi {loss['torobi'] - loss['f64']:+.2e}   (PyTorch's loss: {result['loss_form']})")
    kinds = {}
    for path, *errors in result["tags"]:
        layer, k = kind(path)
        kinds.setdefault(k, []).append((layer, *errors))
    print(f"{'':28} {'forward':>27} | {'backward':>27}   (relative L2 from f64;")
    print(f"{'':28} {'torobi':>9} {'torch f32':>10} {'ratio':>6} | {'torobi':>9} {'torch f32':>10} {'ratio':>6}    median over layers)")
    for k, rows in kinds.items():
        e = np.array([r[1:] for r in rows])
        with np.errstate(divide="ignore", invalid="ignore"):
            print(f"{k:28} {np.median(e[:, 0]):9.2e} {np.median(e[:, 1]):10.2e} {np.nanmedian(e[:, 0] / e[:, 1]):6.2f} | "
                  f"{np.median(e[:, 2]):9.2e} {np.median(e[:, 3]):10.2e} {np.nanmedian(e[:, 2] / e[:, 3]):6.2f}")
    for k in detail:
        print(f"-- {k}")
        for layer, *e in sorted(kinds.get(k, [])):
            print(f"  L{layer:<3} forward {e[0]:.2e} / {e[1]:.2e}   backward {e[2]:.2e} / {e[3]:.2e}")
    p = np.array([r[1:] for r in result["params"] if ".lora_B." in r[0]])
    if len(p):
        print(f"lora_B gradients, max|Δ| / max|g|: torobi median {np.median(p[:, 0]):.2e} worst {p[:, 0].max():.2e}"
              f" | torch f32 median {np.median(p[:, 1]):.2e} worst {p[:, 1].max():.2e}"
              f" | torobi farther in {(p[:, 0] > p[:, 1]).sum()} of {len(p)}")


def summary(dumps):
    every = []
    for d in dumps:
        result = json.load(open(os.path.join(d, "compare.json")))
        p = np.array([r[1:] for r in result["params"] if ".lora_B." in r[0]])
        every.append(p)
        print(f"{d}: torobi median {np.median(p[:, 0]):.2e} worst {p[:, 0].max():.2e} | "
              f"torch f32 median {np.median(p[:, 1]):.2e} worst {p[:, 1].max():.2e} | "
              f"torobi farther in {(p[:, 0] > p[:, 1]).sum()} of {len(p)}")
    a = np.concatenate(every)
    print(f"all: torobi median {np.median(a[:, 0]):.2e} p90 {np.percentile(a[:, 0], 90):.2e} worst {a[:, 0].max():.2e} | "
          f"torch f32 median {np.median(a[:, 1]):.2e} p90 {np.percentile(a[:, 1], 90):.2e} worst {a[:, 1].max():.2e} | "
          f"torobi farther in {(a[:, 0] > a[:, 1]).sum()} of {len(a)}, median ratio {np.median(a[:, 0] / a[:, 1]):.2f}")


def main(argv):
    if argv[:1] == ["--summary"]:
        return summary(argv[1:])
    dump, loss_form, detail = None, "logsumexp", []
    while argv:
        arg = argv.pop(0)
        if arg == "--loss":
            loss_form = argv.pop(0)
        elif arg == "--detail":
            while argv and not argv[0].startswith("--"):
                detail.append(argv.pop(0))
        else:
            dump = arg
    if dump is None or loss_form not in ("logsumexp", "cross_entropy"):
        sys.exit(__doc__)
    compare(dump, loss_form, detail)


if __name__ == "__main__":
    main(sys.argv[1:])
