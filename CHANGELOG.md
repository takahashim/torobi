# Changelog

What changed, for somebody deciding whether to upgrade.

## Unreleased

- On the wgpu backend a linear layer's weight gradient is made in the
  weight's own `[out, in]` layout (`gᵀ @ x`) instead of as a transposed
  view of `xᵀ @ g`, so the clip's norm and AdamW's moments read it
  contiguous rather than at a quarter of the bandwidth. The numbers are
  the same bit for bit: a ModernBERT 130M full fine-tune step goes from
  0.60 s to 0.54 s. A LoRA step is unchanged (its big weights are
  frozen). `TOROBI_CONTIG_GRAD=0` turns it off; MLX is untouched.

## 0.2.1 - 2026-12-10

- The MLX backend is built against mlx-c v0.8.0 over MLX 0.32.4 (from
  mlx-c `c74db530` over 0.32.2). Nothing the engine calls changed; the
  whole suite passes unchanged.
- The wgpu backend's f32 GEMM is about 1.6 times as fast (1.2-1.3 to
  1.9-2.3 TFLOPS on a Radeon 780M at the training shapes), with the same
  results bit for bit: a Qwen2.5-0.5B f32 LoRA step goes from about 2.4 s
  to 1.6 s, a ModernBERT full fine-tune step from 0.9 s to 0.7 s.
- The matrix-core GEMM (bf16) stages its slabs as the operands lie in
  memory, with padded rows: 10-70 % faster by shape, results unchanged
  bit for bit. A bf16 Qwen2.5-0.5B LoRA step goes from 1.4 s to 1.2 s.
- A LoRA's thin products (rank 8 against a thousand rows) split their K
  to fill the device: about 3 % off an f32 LoRA step.
- On the wgpu backend an f32 SwiGLU (`x * sigmoid(x) * y`, as
  `Models::Llama` writes it) runs as one pass forward and two back,
  rounded as the three ops would round, so the numbers are the same bit
  for bit: 8 % off a Qwen2.5-0.5B f32 LoRA step (now about 1.5 s), and
  0.9 GiB off its peak. GeGLU (`gelu(x) * y`, `Models::ModernBert`) the
  same way: 8 % off a ModernBERT step. `TOROBI_FUSE=0` turns both off.
  The graph and its vocabulary are unchanged.

## 0.2.0 - 2026-12-07

- **Linux computes on Vulkan, through the engine's own wgpu backend.**
  There is now an x86_64-linux platform gem, built on it: it carries no
  MLX, fetches nothing, and needs a Vulkan driver rather than a CUDA
  toolkit (AMD and Intel through Mesa, measured on AMD's RADV; NVIDIA's
  Vulkan is not yet measured). A source install on Linux builds the same
  backend. **Until 0.1.2 a Linux install fetched MLX's CUDA 12 build and
  computed on CUDA; it no longer does.** An MLX build on Linux is still
  possible from source: `TOROBI_BACKEND=mlx` with `TOROBI_MLX_PREFIX`
  pointed at an MLX you built. On a Mac nothing changes: the gem is MLX
  on Metal as before.
- The two backends share the autodiff, the interpreter, the optimizers
  and the checkpoint code; what differs is the kernels. Every model the
  README lists trains on both. On a Radeon 780M a Qwen2.5-0.5B LoRA step
  of 8 rows × 128 tokens takes about 2.4 s in f32 and 1.5 s in bf16.
- The wgpu backend's f32 gradients are held to f64: on real Qwen2.5-0.5B
  LoRA batches they are nearer f64 than PyTorch f32's (median 0.55 of its
  distance, and every op on the way), by an exp to about an ulp,
  division and rsqrt to half of one, sums that carry their rounding, a
  long K split across workgroups, and softmax and cross-entropy that sum
  the terms at the maximum apart. `docs/wgpu.md` is the record.
- `TOROBI_WGPU_TRACE=1|sync|gpu` prints the backend's dispatches (the
  last with GPU timestamps); `TOROBI_SOFTWARE_GPU=1` admits a software
  Vulkan device such as lavapipe, which CI runs the whole of `rake` on.
- Both platform gems carry the licenses of the Rust crates compiled into
  them (`licenses/`).
- Tools: `tools/op_parity.rb` with `tools/op_parity_torch.py` compare a
  LoRA step's values and gradients op by op against PyTorch in f64 and
  f32; `tools/autodiff_parity.rb` holds one build's gradients to
  another's, and `tools/qwen2_f64_reference.py` says which is right.

## 0.1.2 - 2026-12-05

- The safetensors format is read and written in one place,
  `Torobi::ModelFiles::Safetensors` (`read_header`, `parse_header`,
  `read`, `write`), in the pure-Ruby half of the library. The header
  readings that stood in `AdapterFile`, `Export`, `Quantization` and
  tools/inventory.rb, and the writer in `Export`, go through it now.
  What each caller does with a tensor is unchanged: an adapter still
  widens F16 and BF16 to F32 and refuses the rest, an adapter the engine
  wrote is still F32 only, and no behaviour is intended to change.

## 0.1.1 - 2026-12-02

- A parameter declared `kaiming_uniform` (a LoRA's A, a `linear` that no
  file holds) is drawn within 1 / sqrt(fan_in), as PyTorch's `Linear`,
  PEFT and mlx-lm draw it, not sqrt(6 / fan_in). A LoRA A 2.45 times as
  wide made the adapter's update B A as much larger, much as a learning
  rate 2.45 times as high would: Qwen2.5-0.5B's LoRA run with PEFT's
  defaults ended at a mean loss of 1.107 here against PEFT's 1.385, and at
  1.116 on PEFT with its A drawn as wide. A checkpoint taken before this
  resumes as before (its A is in the file), but a new run starts elsewhere.

## 0.1.0 - 2026-11-30

The first release: a training framework for Ruby that describes a model
in plain Ruby and runs it on MLX, on Apple Silicon. The API still moves;
nothing here is a compatibility promise yet.

### Models and training

- A model and its objective are described in a Graph DSL (`Torobi.graph`),
  frozen into a `GraphConfig`; shape and dtype mistakes are reported where
  the graph is written, not on the first step.
- `Torobi::Session` runs it: `step!`, `run`, `evaluate`, `forward`,
  `fetch`/`put`, `freeze!`, gradient accumulation, global-norm gradient
  clipping, `grad_norm` and `param_norm`, learning-rate policies
  (`Policies::Schedule`, `Policies::Linear`), and a memory cap.
- Models: `Torobi::Models::Llama` (Qwen2/2.5, sarashina2.2 and other
  Llama-shaped decoders; scaled rotary embeddings and sliding-window
  attention are refused), `Gemma3`, and `ModernBERT` (classifier and
  embedder). A model can be held in bf16, which halves its memory
  (Qwen2.5-0.5B: 1.84 GiB to 0.92 GiB).
- `Torobi::GradCache` trains a contrastive batch larger than memory.

### LoRA and QLoRA

- `Torobi::LoRA`: `causal_lm(adapter:)` trains only the adapter; the base
  bytes do not change (0.109% of Qwen2.5-0.5B's parameters at rank 8 over
  `q_proj` and `v_proj`). On a bf16 model the matrices are f32.
- `dropout:` is PEFT's `lora_dropout`. It is not allowed with `GradCache`.
- `tokens: [id, ...]` is PEFT's `trainable_token_indices`: the rows of the
  embedding table (and of the output layer) for those tokens train with the
  adapter, which a base model needs to learn a token such as end-of-turn.
- `Torobi::Quantization` (QLoRA): a base held at 4 bits,
  imported as it is from mlx-lm's `*-4bit` checkpoints, or quantized as a
  bf16 checkpoint is read (Qwen2.5-0.5B: 0.92 GiB to 0.44 GiB).

### Checkpoints, adapters and merged models

- `checkpoint!` / `restore` stop and resume a run exactly, optimizer state
  included. `checkpoint!(dir, light: true)` writes only what trains, so a
  LoRA run's checkpoint is the adapter's few megabytes, not the model.
- `export_adapter!` writes an adapter as PEFT saves one, and
  `import_adapter!` / `Torobi::AdapterFile.read` read one back (a PEFT
  adapter from another tool included, with its `lora_dropout` and trained
  token rows; what is not a plain LoRA, such as DoRA, rsLoRA or a rank per
  layer, is refused by name).
- `export_model!(dir, merge: adapter, dtype: :bf16)` writes a model other
  tools load. A merged decoder carries its tokenizer, chat template and
  `generation_config.json` (which tokens end a reply). `dtype:` writes
  bf16 or f16 (half the size of f32), and a merge is computed in f32 first.
- A journal of a run, with hooks, knobs, and replay; `Torobi::Runner` runs a
  long job in a process of its own with a memory cap.

### Installing

- An `arm64-darwin` platform gem installs with no Rust toolchain, for
  Ruby 3.3, 3.4 and 4.0.

### Known limitations

- Other decoder architectures and variable-length attention are not
  implemented.
- `Torobi::Memory.limit=` does not refuse an allocation that exceeds it; a
  run that must stay under a number wants `Policies::MemoryGuard`.
- Apple Silicon only. Linux + NVIDIA builds and trains from a checkout, but
  there is no Linux gem yet.
