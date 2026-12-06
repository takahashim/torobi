#!/usr/bin/env python3
"""The f64 arbiter for the ModernBERT dumps of tools/autodiff_parity.rb:
transformers' ModernBert in float64 on the CPU, the same rows, padding mask
and sliding window, the same objective (the mean of the squared final
hidden state), torch's autodiff. Writes a dump in the parity tool's layout
under torobi's parameter names, so

    python tools/modernbert_f64_reference.py <model dir> <torobi dump> <out dir>
    ruby tools/autodiff_parity.rb compare <torobi dump> <out dir>

says how far each f32 engine is from the f64 answer, and which of two
disagreeing f32 engines is nearer it (docs/wgpu.md Phase 5).
"""
import json
import os
import sys

import torch

model_dir, dump_dir, out_dir = sys.argv[1:4]
index_in = json.load(open(os.path.join(dump_dir, "index.json")))
opts = index_in["options"]
rows_n, seq = int(opts["rows"]), int(opts["seq"])
torch.set_num_threads(os.cpu_count() or 8)

from transformers import ModernBertModel  # noqa: E402

cfg = json.load(open(os.path.join(model_dir, "config.json")))
pad = cfg["pad_token_id"]
vocab = cfg["vocab_size"]
model = ModernBertModel.from_pretrained(model_dir, dtype=torch.float64, attn_implementation="eager")
model.train(False)


def rows(count):
    out = []
    for r in range(count):
        length = seq if r == 0 else max(seq - 2, 1)
        out.append([((i * 137) + (r * 31) + 11) % min(vocab, 30_000) for i in range(length)])
    return out


token_rows = rows(rows_n)
ids = torch.tensor([row + [pad] * (seq - len(row)) for row in token_rows], dtype=torch.long)
mask = torch.tensor([[1] * len(row) + [0] * (seq - len(row)) for row in token_rows], dtype=torch.long)

hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
loss = hidden.square().mean()
loss.backward()

want = list(index_in["params"].keys())
grads = {}
for name, p in model.named_parameters():
    grads["m." + name] = p.grad
missing = [w for w in want if w not in grads]
assert not missing, missing

os.makedirs(out_dir, exist_ok=True)
index = {"engine": {"backend": "torch-f64", "device": f"cpu, torch {torch.__version__}"},
         "options": opts, "params": {}, "losses": [], "loss": loss.item()}
for i, name in enumerate(want):
    g = grads[name].detach().to(torch.float32).numpy().astype("<f4")
    file = f"{i:04d}.f32"
    with open(os.path.join(out_dir, file), "wb") as f:
        f.write(g.tobytes())
    index["params"][name] = {"shape": list(g.shape), "dtype": "f32", "file": file}
json.dump(index, open(os.path.join(out_dir, "index.json"), "w"), indent=1)
print(f"torch f64: loss {loss.item()!r}, {len(want)} gradients -> {out_dir}")
