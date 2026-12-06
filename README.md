# Torobi(とろ火)

A Ruby training framework for the GPU on your desk: Apple Silicon through MLX, and Linux through Vulkan.

Torobi is for slow cooking: fine-tuning and distilling known model architectures on a local machine, declaratively and safely.

Models and objectives are described once in a Graph DSL and become an immutable, serializable `GraphConfig`.
A Rust engine owns the execution, and the boundary between them is about a dozen calls wide.
The engine differentiates the graph itself and computes on one of two backends: MLX on Metal, or its own wgpu backend, WGSL kernels on Vulkan.

## Requirements

- Ruby 3.3 or newer
- an Apple Silicon Mac, where the engine computes with MLX on Metal; or
  Linux x86_64 with a Vulkan driver, where it computes with its own wgpu
  backend (AMD and Intel through Mesa; NVIDIA through its driver's Vulkan,
  which is not yet measured; see `docs/wgpu.md`). No CUDA.
- no Metal toolchain: on a Mac a pre-built MLX is fetched and checked at
  build time (`lib/torobi/mlx_prebuilt.rb`), and the engine binds its
  mlx-c directly. On Linux nothing is fetched: the kernels are WGSL,
  compiled by the Vulkan driver at run time.
- a Rust toolchain, only for a source install (a precompiled gem needs none)

## Install

The precompiled gems for Apple Silicon and Linux x86_64 install with no
Rust toolchain:

```sh
gem install torobi
```

A source install (another platform, or a checkout) builds the extension and
needs Rust:

```ruby
gem "torobi", github: "takahashim/torobi"
```

## Backends

| | Apple Silicon (macOS) | Linux x86_64 |
| --- | --- | --- |
| backend | MLX on Metal | wgpu on Vulkan |
| GPUs | the Mac's own | AMD and Intel through Mesa (measured on AMD's RADV); NVIDIA's Vulkan is not yet measured |
| bf16 | yes | yes; on cooperative-matrix hardware the GEMM runs on it |
| 4-bit base (QLoRA) | yes | yes |

The precompiled gem carries the backend for its platform, and a source
build picks it the same way: MLX on a Mac, wgpu on Linux.
`TOROBI_BACKEND=mlx|wgpu` overrides that when building, and a Linux MLX
build needs `TOROBI_MLX_PREFIX` pointed at an MLX you built yourself
(`docs/vendoring.md`). `Torobi::Native.build_info` says which one a
process is running and on which device.

The two backends share everything above the arithmetic: the graph, the
gradients, the optimizers, the checkpoint format. The wgpu backend is held to MLX, to f64 references and to
PyTorch on whole published models; `docs/wgpu.md` is that record, with
what it measured on a Radeon 780M.

On Linux, the engine uses a hardware GPU only. `TOROBI_SOFTWARE_GPU=1`
also admits a software one (Mesa's lavapipe, which is what CI runs on),
and `TOROBI_SOFTWARE_GPU=only` prefers it. lavapipe binds at most 128 MiB
in one buffer, which a published model's embedding table can exceed.

## A first run

```ruby
require "torobi"

# What to compute. Plain Ruby, run once, at build time.
model = Torobi.graph do |g|
  x = g.input :x, [nil, 2]
  y = g.input :y, [nil, 1]
  g.output :loss, g.mse(g.linear(x, 1, name: "l"), y)
end
config = Torobi::GraphConfig.new(models: { m: model })

# What to start from. A file or a published checkpoint, or values here.
weights = { params: { "m.l.weight" => { shape: [1, 2], data: [0.0, 0.0] },
                      "m.l.bias" => { shape: [1], data: [0.0] } } }

batch = { x: Torobi::TensorData.nested([[1.0, 2.0], [2.0, 1.0]]),
          y: Torobi::TensorData.nested([[3.0], [3.0]]) }

Torobi::Session.open(config, weights:, seed: 1,
                     optimizer: { kind: :adamw, lr: 0.05 }) do |s|
  s.repeat(batch, steps: 100)
  puts s.loss
  puts s.fetch("m.l.weight").to_a.inspect
end
```

## Fine-tuning a published model

The parameter paths are the checkpoint's own, so a published model
imports with no renaming, and what the file does not hold is named
rather than guessed:

```ruby
config = Torobi::Models::ModernBERT.from_config_file("ruri-v3-130m/config.json")
student = Torobi::Models::ModernBERT.classifier(config, seq: 128, encoder_prefix: "")

Torobi::Session.open(
  Torobi::GraphConfig.new(models: { student: }, objective:),
  pretrained: { student: "ruri-v3-130m/model.safetensors" },
  fresh: ["student.head.*", "student.classifier.*"],
  optimizer: { kind: :adamw, lr: 2e-5 }, seed: 1, io: journal
) { |s| s.run(batches) }
```

`experiments/distill_reranker.rb` is that with the rest of an experiment
around it: a teacher's scores, a validation metric, and a record. It is
the run described in [docs/plan.md](docs/plan.md) section 15.28, where a
130M encoder reached nDCG@10 0.7680 against its 310M teacher's 0.7770.

## Training a sentence embedder

An embedder is the encoder, a mean over the tokens a row actually has,
and the normalization that makes a dot product a cosine. The contrastive
loss is not in the model: it reads across the batch, which makes it the
recipe's. `GradCache` is how the batch gets larger than the machine,
encoding the parts one at a time and still taking the loss over all of
them:

```ruby
model = Torobi::Models::ModernBERT.embedder(config, seq: 128, pooling: :mean)
cache = Torobi::GradCache.new(session, loss: over_vectors,
                              tap: "student.embedding", into: :vectors, seed: :seed)
cache.step(parts)   # one optimizer step over every part
```

`test/contrastive_test.rb` is the whole of it on a tiny model, held to
the step the same batch would have taken in one piece.

## Asking a model what it produces

Training asks what the loss is. Everything else asks what the model
says, which is a different question and now a first-class one:

```ruby
Torobi::Session.open(
  Torobi::GraphConfig.new(models: { m: embedder }, train: []),
  pretrained: { m: "runs/001/model.safetensors" }
) do |s|
  s.output_names                             # => ["m.embedding"]
  s.forward(batch)["m.embedding"]            # => TensorData [rows, dim]
  s.forward(batch, outputs: ["m.logits"])    # or just the one
end
```

It is the pass `evaluate` runs, stopping before the objective: no
gradients, no randomness, and nothing about the run moves. The batch
needs what the models read and no more, so a run trained against labels
does not need them to be asked what it thinks. `train: []` is a run
opened to be read, and needs no loss at all.

What this is not is serving. No HTTP, no tokenizer, no continuous
batching, no KV cache, no generation loop: those belong to whatever
serves the model (docs/plan.md section 14).

A model can be held in the precision its checkpoint is stored in, which
halves what it takes:

```ruby
model = Torobi::Models::Llama.causal_lm(config, seq: 512, dtype: :bf16)
```

The loss is read as f32, so an objective over a bf16 model says where it
comes back (`g.cast(logits, :f32)`); a config whose loss is not f32 is
refused when it is built rather than on the first step.

## Fine-tuning without moving the model

LoRA trains a pair of small matrices beside each weight and leaves the
weight alone. What is adapted is the fine-tune's decision, so it is a
keyword rather than a different model description:

```ruby
adapter = Torobi::LoRA.new(rank: 8, alpha: 16, on: %w[q_proj v_proj])
model = Torobi::Models::Llama.causal_lm(config, seq: 512, adapter:)
config = Torobi::GraphConfig.new(models: { m: model }, objective:)

Torobi::Session.open(config, pretrained: { m: "Qwen2.5-0.5B/model.safetensors" },
                     fresh: adapter.fresh(config),
                     optimizer: { kind: :adamw, lr: 1e-4 }) { |s| s.run(batches) }
```

Inside an adapter nothing else is trainable, so the base is the same
bytes at the end as at the start. On Qwen2.5-0.5B with rank 8 that
leaves 0.109% of the parameters being trained.

The base can also be held in 4 bits (QLoRA), which is what makes a model
several times larger than memory would otherwise allow fit at all. A
published `*-4bit` checkpoint imports as it is, and a bf16 one is
quantized as it is read (`docs/qlora.md`):

```ruby
quant = Torobi::Quantization.new(bits: 4, group_size: 64)
model = Torobi::Models::Llama.causal_lm(config, seq: 512, adapter:, quantization: quant)
```

## Keeping the step bounded

A step can be capped by the L2 norm of its gradients. The cap is set on
the optimizer or turned while the run goes, is recorded with the run, and
`grad_norm` reports what the last step's norm was *before* clipping, so the
cap reads as a measurement rather than a switch:

```ruby
Torobi::Session.open(config, weights:,
                     optimizer: { kind: :adamw, lr: 2e-5, clip: 1.0 }) do |s|
  s.step!(batch)
  s.grad_norm        # => the norm this step had, before the cap
  s.adjust(clip: 0.5)
  s.adjust(clip: nil) # no cap again
end
```

`param_norm` is the other half of that reading: the L2 norm of every
weight, frozen ones included. It is a reduction over the whole model, so
it is computed when asked rather than carried with the step.

## Running a long one

A training run belongs in a process of its own with a cap on what it may
hold. On a Mac, and on a Linux machine whose GPU is integrated, the GPU
draws from the same memory as the rest of the machine, and a run that
asks for more than there is takes the machine with it:

```ruby
runner = Torobi::Runner.new(["ruby", "train.rb"], dir: "runs/001",
                            memory_limit: 8 * 1024**3).start
runner.progress          # => {step: 1400, loss: 0.21, at: "..."}
runner.stop              # asks it to stop at the next step boundary
runner.wait.finished?    # => true
```

## Preprocessing

Torobi is handed token ids and does not tokenize. What turns a dataset
into them lives beside it, in whichever language you have:

```
ruby tools/retrieval_pairs.rb --tokenizer <model>/tokenizer.json \
  --pairs 'data/*.parquet' --rows 100000 --seq 192 --out train.jsonl
```

That needs the `tokenizers` gem and nothing else: the parquet is read by
`parquet/`, a reader for the part of the format datasets are written in,
with no dependencies and no extension of its own. `tools/retrieval_pairs.py`
is the same thing through pyarrow, for the parquet the Ruby one refuses.

## Development

```
bundle exec rake     # rubocop, the Ruby tests, the engine's Rust tests, engine:check
bundle exec rake smoke   # build the gem, install it somewhere clean, take a step there
```

The Ruby tests build the extension. On a Mac it links a prebuilt MLX
fetched once and checked against the digest in
`lib/torobi/mlx_prebuilt.json` (`rake mlx:pin` moves it); on Linux it is
the wgpu backend and fetches nothing. CI runs the same `rake` on a
`macos-15` runner, on Ruby 3.3, 3.4 and 4.0, and on `ubuntu-22.04` with
lavapipe, a GPU-less runner's software Vulkan.

`TOROBI_WGPU_TRACE=1` prints every dispatch the wgpu backend records,
`sync` waits for each one, and `gpu` times each on the device's own clock.
`docs/wgpu.md` says what the numbers have meant so far.

`.rubocop.yml` says which rules are on and why the rest are not. What is
off is the part that would argue about design; what is on is the part a
reader cannot be relied on to catch.

## Status

`Models::Llama` is the Llama-shaped decoder, which is most of them: it
declares exactly what Qwen2.5-0.5B holds and exactly what
sarashina2.2-0.5b holds, its gradients agree with its forward, and both
of their numbers agree with transformers to about a millionth. It also
builds the scaled rotary embedding Llama 3.1, 3.2 and 3.3 carry, whose
frequencies are held to the reference arithmetic but not yet to a
published checkpoint's numbers. What it does not implement it refuses to
build (the other rope scalings, sliding window attention).

`Models::Gemma3` is the other shape: four norms a layer, head-wise
norms on q and k, `1 + w` scaling, a tanh GELU, and most layers seeing
only a window of the recent past. It declares exactly what gemma-3-270m
holds, and its numbers agree with transformers as closely as the family
above does.

Both backends train all of the above. On a Radeon 780M, a Qwen2.5-0.5B
LoRA step (8 rows of 128 tokens) takes about 2.4 s in f32 and 1.5 s in
bf16; `docs/wgpu.md` has where that time goes.

The version is 0.2.0 and the API still moves.

## License

[MIT](./LICENSE).

The engine builds against MLX (MIT, ml-explore) through mlx-c (MIT,
ml-explore), which it binds itself; the binding follows mlx-rs (MIT or
Apache-2.0) as its reference.

The `arm64-darwin` platform gem links MLX's compiled code into
`torobi.bundle`, so it redistributes it: the notices for MLX, mlx-c,
gguflib and mlx-rs travel in [`licenses/`](./licenses). A source install
on a Mac fetches the pre-built MLX, mlx-c included, from
`takahashim/mlx-prebuilt` and links it on your machine, so the package you
download carries no MLX bytes. The `x86_64-linux` platform gem is the
wgpu backend and carries no MLX at all. Both gems also compile in the
Rust crates the engine and the extension depend on (wgpu and naga in the
Linux gem; MIT, Apache-2.0 and a few permissive others), and their
notices are in `licenses/` too, one file per gem. `docs/vendoring.md` names all of
them, with their licences and with what a redistributor owes.
