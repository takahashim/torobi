#!/usr/bin/env python3
"""An independent reference for a LoRA fine-tune: PyTorch's autodiff and
AdamW over transformers' Qwen2, on the batch tools/autodiff_parity.rb
builds, from the adapter matrices a torobi run started with. Nothing here
is shared with torobi (docs/wgpu.md Phase 5: a kernel that agreed with
every reference inside torobi still learned at a third of the rate).

    ~/.venvs/torobi-ref/bin/python tools/torch_reference.py \\
        <model dir> <torobi dump dir> <out dir> [--steps 20] [--lr 1e-4]

The torobi dump is one `autodiff_parity.rb dump --lora` wrote: its
`checkpoint/parameters.safetensors` holds the adapter's initial A (B is
zero), its `index.json` the options (rows, seq, lr, steps) and the order
of the gradients. The out dir gets the same layout (the step-0 gradients
as raw f32 and an index.json with the 20 losses), so

    ruby tools/autodiff_parity.rb compare <torobi dump> <out dir>

holds the two to each other. Two f32 implementations agree to about 1e-4
on a gradient and drift apart slowly over steps; a kernel that is wrong
shows at 1e-1.
"""
import json
import os
import struct
import sys

import numpy as np
import torch

argv = sys.argv[1:]
model_dir, dump_dir, out_dir = argv[:3]
options = json.load(open(os.path.join(dump_dir, "index.json")))
want_params = list(options["params"].keys())
opts = options["options"]
steps = int(argv[argv.index("--steps") + 1]) if "--steps" in argv else int(opts["steps"])
lr = float(argv[argv.index("--lr") + 1]) if "--lr" in argv else float(opts["lr"])
# `--f64`: the whole model in double precision, an arbiter between two f32 runs
# (the gradients are still written as f32).
real = torch.float64 if "--f64" in argv else torch.float32
rows_n, seq = int(opts["rows"]), int(opts["seq"])
rank, alpha = 8, 16.0
targets_on = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"] \
    if opts.get("lora_all") else ["q_proj", "v_proj"]
torch.set_num_threads(os.cpu_count() or 8)
torch.manual_seed(0)

from transformers import AutoModelForCausalLM  # noqa: E402

cfg = json.load(open(os.path.join(model_dir, "config.json")))
pad = cfg.get("pad_token_id") or cfg.get("eos_token_id", 0)
vocab = cfg["vocab_size"]
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32,
                                             attn_implementation="eager").to(real)
model.train(False)  # no dropout anywhere; gradients still flow
for p in model.parameters():
    p.requires_grad_(False)


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            assert meta["dtype"] == "F32", (name, meta["dtype"])
            a, b = meta["data_offsets"]
            f.seek(base + a)
            out[name] = np.frombuffer(f.read(b - a), dtype="<f4").reshape(meta["shape"]).copy()
    return out


started = read_safetensors(os.path.join(dump_dir, "checkpoint", "parameters.safetensors"))

# The adapter, by torobi's formula (lib/torobi/lora.rb): y += (alpha / rank) · B(Ax),
# A [rank, in] from the checkpoint, B [out, rank] zeros.
scale = alpha / rank
lora = {}
for layer_index, layer in enumerate(model.model.layers):
    for target in targets_on:
        parent = layer.self_attn if target in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp
        linear = getattr(parent, target)
        prefix = f"m.model.layers.{layer_index}.{'self_attn' if parent is layer.self_attn else 'mlp'}.{target}"
        a0 = started[f"{prefix}.lora_A.weight"]
        b0 = started[f"{prefix}.lora_B.weight"]
        assert a0.shape == (rank, linear.in_features) and b0.shape == (linear.out_features, rank)
        a = torch.nn.Parameter(torch.from_numpy(a0).to(real))
        b = torch.nn.Parameter(torch.from_numpy(b0).to(real))
        lora[f"{prefix}.lora_A.weight"] = a
        lora[f"{prefix}.lora_B.weight"] = b

        def hook(module, inputs, output, a=a, b=b):
            x = inputs[0]
            return output + scale * ((x @ a.t()) @ b.t())

        linear.register_forward_hook(hook)
assert set(lora) == set(want_params), set(lora) ^ set(want_params)


# The batch, as autodiff_parity.rb builds it: rows of two lengths, padded
# on the right, next-token targets, and a mask over positions that have one.
def rows(count):
    out = []
    for r in range(count):
        length = seq if r == 0 else max(seq - 2, 1)
        out.append([((i * 137) + (r * 31) + 11) % min(vocab, 30_000) for i in range(length)])
    return out


# `--tokens FILE` in the dump: the rows a training run saw, in place of the synthetic ones.
token_rows = json.load(open(opts["tokens"])) if opts.get("tokens") else rows(rows_n)
rows_n = len(token_rows)
ids = [row + [pad] * (seq - len(row)) for row in token_rows]
targets = [row[1:] + [row[-1]] for row in ids]
kept = [[1.0 if i + 1 < len(row) else 0.0 for i in range(seq)] for row in token_rows]
ids_t = torch.tensor(ids, dtype=torch.long)
targets_t = torch.tensor(targets, dtype=torch.long)
kept_t = torch.tensor(kept, dtype=real)


def loss_now():
    logits = model(input_ids=ids_t).logits.to(real)
    at = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab), targets_t.reshape(-1),
                                           reduction="none").reshape(rows_n, seq)
    return (at * kept_t).sum() / kept_t.sum()


os.makedirs(out_dir, exist_ok=True)
index = {"engine": {"backend": "torch", "device": f"cpu {str(real)[6:]}, torch {torch.__version__}"},
         "options": opts, "params": {}, "losses": []}
loss = loss_now()
index["loss"] = loss.item()
loss.backward()
for i, name in enumerate(want_params):
    g = lora[name].grad.detach().numpy().astype("<f4")
    file = f"{i:04d}.f32"
    with open(os.path.join(out_dir, file), "wb") as f:
        f.write(g.tobytes())
    index["params"][name] = {"shape": list(g.shape), "dtype": "f32", "file": file}
for p in lora.values():
    p.grad = None

# torobi's AdamW: betas 0.9 / 0.999, eps 1e-8, no weight decay, bias
# correction from the step count (engine/src/optimizer.rs). PyTorch's AdamW
# with weight_decay=0 is the same update.
opt = torch.optim.AdamW(list(lora.values()), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
for step in range(steps):
    opt.zero_grad(set_to_none=True)
    loss = loss_now()
    index["losses"].append(loss.item())
    loss.backward()
    opt.step()
    print(f"step {step + 1:2d} loss {loss.item():.6f}", flush=True)
json.dump(index, open(os.path.join(out_dir, "index.json"), "w"), indent=1)
print(f"torch: loss {index['loss']}, {len(want_params)} gradients, {steps} steps -> {out_dir}")
