# Changelog

What changed, for somebody deciding whether to upgrade. The reasoning
behind each change is in [docs/plan.md](docs/plan.md) section 15, which
is the long form and stays that way; this is the short one.

Nothing has been released yet. Until 0.0.1 is pushed, everything below
is what the first release will hold rather than a record of what moved
between two versions people have.

## Unreleased

### Added

- **An adapter can train rows of the embedding table.** `Torobi::LoRA.new(tokens: [id, ...])` is
  PEFT's `trainable_token_indices`: the rows of those tokens (and, when the table is the output
  layer, their columns of the scores; for a model with an output layer of its own, its rows too)
  are trained with the adapter. rpeft trains the end-of-turn token's row this way when a base
  model that never writes it is trained on chat data. Held as a difference from the table's rows,
  started at zero; the model with the difference added answers as the model with the rows
  replaced does. `export_adapter!` writes them as PEFT does and `export_model!(merge: adapter)`
  puts them into the table. `Llama.batch(config, rows, seq:, adapter:)` carries what the graph
  reads for them.
- **LoRA dropout.** `Torobi::LoRA.new(rank:, on:, dropout: 0.05)` is
  PEFT's `lora_dropout`: the input of the low-rank path is dropped out
  in training, a mask for each adapted linear, and not in an
  evaluation. It defaults to 0, which adds nothing to the graph, and
  the adapter written for PEFT now says the value it was trained with.
  `GradCache` refuses a graph that has a dropout, since it encodes every
  part twice and the two have to agree.
- **Reading an adapter back.** `Session#import_adapter!(dir, adapter:)`
  puts the matrices of an adapter PEFT saved (`export_adapter!` writes
  one, and so does PEFT) into a run that declared the same adapter, and
  `Torobi::AdapterFile.read(dir)` reads one without a run: its config as
  a `Torobi::LoRA`, the base model it names, and its matrices in f32
  (a file in f16 or bf16 is widened). The adapter the run declared is held to
  the file's rank, alpha and target modules, since the scale is in the graph
  and a mismatch would load as another function. What is not a plain LoRA
  (`use_rslora`, `use_dora`, trained biases, `modules_to_save`, a rank or alpha
  per layer, a regular expression for `target_modules`) is refused with the
  key's name, not read as one.
- **Reading back an adapter that trains rows of the embedding table.** A file with
  `trainable_token_indices` (a list, or a dict by module) is read into a `LoRA` with
  `tokens:`, and `import_adapter!` takes the rows PEFT saved
  (`token_adapter.trainable_tokens_delta`, the rows themselves) as the difference from
  the table that the session holds them as. The file's `lora_dropout` is read into
  `LoRA#dropout`; the declared adapter is held to the file's tokens too.
- **A model can be exported as bf16 or f16.** `export_model!(dir, dtype: :bf16)` writes the weights
  rounded once to that type, half the size of the f32 they were always written as (a 7B model: 15 GB
  against 30). A merge is computed in f32 first. `:f32` is the default.

### Fixed

- **The parts of an accumulated step drew the same dropout mask.** The
  random key moves when a step is taken, not when a part is added, so a
  batch split to fit in memory drew one mask for all of its parts. Each
  part after the first now draws its own, from the step's key and its
  place in it; a step of one part is as it was.

- **A model held in bf16 computed in f32.** Constants the engine made
  for itself (a norm's epsilon, a scalar op's number, a rotary
  embedding's angles, an attention mask) were f32 arrays, and MLX
  promotes bf16 combined with f32 to f32, so everything after the first
  norm ran in f32 and every matmul made an f32 copy of its weight. The
  constants now take their input's dtype, the norms and the rotation
  are computed in f32 and returned in their input's, and the engine
  refuses a node whose result is not the dtype the graph declares.
  The same check found two more: an optimizer step left a bf16
  parameter in f32, and a parameter drawn fresh (a LoRA's matrices)
  was never converted to its declared dtype. Both are held to it now.

### Changed

- **A merged decoder keeps what its source says about stopping and chat.**
  `export_model!(from:)` now carries `generation_config.json` (which
  tokens end a reply), `chat_template.jinja` / `chat_template.json` and
  `added_tokens.json` beside the weights, and writes no
  sentence-transformers description (`modules.json`, `1_Pooling/`) for a
  source whose architecture is a `...ForCausalLM`, since nothing about
  pooling is true of one. Asking for a pooling still writes it.
- **A LoRA's matrices are f32 on a bf16 model.** They are the only
  parameters that train, and bf16 rounds away an Adam step on most of
  their entries. The adapter's arithmetic is done in f32 and its result
  cast back to the linear's dtype, as mlx-lm does; on an f32 model
  nothing changes.

### Added

- **LoRA dropout.** `Torobi::LoRA.new(rank:, on:, dropout: 0.05)` is
  PEFT's `lora_dropout`: the input of the low-rank path is dropped out
  in training, a mask for each adapted linear, and not in an
  evaluation. It defaults to 0, which adds nothing to the graph, and
  the adapter written for PEFT now says the value it was trained with.
  `GradCache` refuses a graph that has a dropout, since it encodes every
  part twice and the two have to agree.
- **`checkpoint!(dir, light: true)`.** Writes the trained parameters and
  the optimizer's state for them, and leaves out the rest, so a LoRA
  run's checkpoint is the adapter's few megabytes rather than the model
  again. `restore` puts those back and keeps every other parameter as
  the session was opened with (the shape and type of each are still
  checked). The manifest says which were written (`parameters[].saved`);
  a checkpoint without the field reads as a full one.
- **A Graph DSL and an immutable `GraphConfig`.** Models and objectives
  are described once in plain Ruby, at build time, and become a frozen
  IR with a digest. Shape and dtype mistakes are reported where the
  graph is written rather than on the first step.
- **`Torobi::Session`**, the whole of the run: `step!`, `run`,
  `evaluate`, `fetch`, `tap`, `freeze`/`thaw`, `accumulate`/`apply!`,
  `field_gradients`, checkpoints and resume. A run is opened with
  `weights:` or `pretrained:` and closed, and what it reads and holds is
  reported rather than assumed.
- **An MLX engine in Rust**, which owns execution. The boundary is about
  a dozen calls wide, releases the GVL, and serializes everything that
  reaches MLX through one runtime.
- **`Torobi::Models::ModernBERT`**: the published architecture as a
  graph, built from a checkpoint's own `config.json`, with the
  checkpoint's own parameter names so a model imports with no renaming.
  `classifier` for a cross-encoder, `embedder` for a sentence embedder,
  and `batch` for the ids, masks and pooling weights a step needs.
- **`Session#forward`**, which asks a model what it produces rather than
  what its loss is: named outputs as `TensorData`, from the same
  deterministic pass `evaluate` runs, stopping before the objective. A
  config that trains nothing (`train: []`) needs no loss at all, which
  is what a run opened for inference looks like. Serving is still out of
  scope: no HTTP, no tokenizer, no KV cache.
- **A model can be held in bf16**, which is what published checkpoints
  are stored in: `causal_lm(dtype: :bf16)` halves what a model takes
  before anything has been computed with it (1.84 GiB to 0.92 GiB for
  Qwen2.5-0.5B). The loss is read as f32 at the boundary, so `g.cast`
  says where a model stops being bf16, and a config whose loss is not
  f32 is refused where it is declared.
- **`Torobi::LoRA`**, low-rank adaptation as something to build a graph
  with: `g.adapting(adapter) { ... }` in the model description, and
  `causal_lm(adapter:)` for whoever is doing the fine-tune. Inside the
  block only the adapter is trainable, an adapted model starts as
  exactly the model it adapts, and training leaves the base bytes alone.
  On Qwen2.5-0.5B with rank 8 over q_proj and v_proj that is 0.109% of
  the parameters.
- **`Torobi::Quantization`**, a base held at a few bits a weight
  (QLoRA, docs/qlora.md): `g.quantized(quant) { ... }` in the model
  description and `causal_lm(quantization:)` for whoever is doing the
  fine-tune. A quantized linear is three frozen parameters named as
  mlx-lm's `*-4bit` checkpoints name them and one `quantized_matmul`,
  so a published 4-bit file imports with no renaming; a weight the file
  holds packed and the graph holds as numbers (the embedding, tied head
  included) is dequantized as it is read. `fetch` returns the numbers a
  packed weight stands for; `put` and `export_model!` refuse it. On
  Qwen2.5-0.5B at 4 bits in groups of 64 that is 0.92 GiB to 0.44 GiB,
  the embedding still in bf16. A bf16 checkpoint opens as a quantized
  model too: a weight the graph holds packed and the file holds as
  numbers is quantized as it is read, once, with MLX's own `quantize`,
  and the file's copy is let go before anything is evaluated.
- **An adapted run has two ways out.** `export_adapter!` writes the
  adapter alone as PEFT saves one (`adapter_model.safetensors` under
  `base_model.model.`, with an `adapter_config.json` that says `r`,
  `lora_alpha` and `target_modules`). `export_model!(merge: adapter)`
  folds it into the weights, `W + scale · B A`, and drops the matrices;
  without `merge:` an adapted run is still refused, since its base
  never moved. A quantized base is exported as the numbers it stands
  for either way, scales and biases left behind.
- **`Torobi::Models::Gemma3`**, which is deliberately not one of the
  above: four norms a layer rather than two, q and k normalized per
  head, norms that scale by `1 + w`, the tanh approximation of GELU, and
  embeddings scaled by the square root of the width. It declares exactly
  the 236 parameters gemma-3-270m holds and answers what transformers
  answers. Most of its layers see only the recent past, which is one
  additive mask that is causal and windowed at once.
- **`Torobi::Models::Llama`**, the Llama-shaped decoder and so most of
  them: one description that declares exactly the 290 parameters
  Qwen2.5-0.5B holds and exactly the 219 sarashina2.2-0.5b holds, biases
  and tied head included, and whose hidden states and next tokens agree
  with transformers. What it does not implement (scaled rotary
  embeddings, sliding window attention) it refuses rather than ignores.
  No KV cache and no sampling loop, which stay out of scope; what it is
  for is fine-tuning, and one forward is `Session#forward`.
- **The vocabulary a decoder is written in**: `max`, a `cross_entropy`
  that takes the largest logit out before it exponentiates, attention
  with fewer key heads than query heads (grouped-query attention) and a
  `causal:` mode instead of a handed-over triangle, and `g.parameter` for
  a weight read twice (a tied embedding). Attention now runs through
  MLX's fused kernel, which is what makes the first two of those
  possible; it differentiates, and there is a test that it does.
- **`Torobi::GradCache`**, which trains a contrastive batch larger than
  the machine can hold, landing where the whole batch would have.
- **Gradient clipping by global norm**: `optimizer: { kind: :adamw, lr:,
  clip: }` at open, `adjust(clip:)` while it runs. The norm is taken in
  f32 whatever the run is held in, one factor scales every gradient so the
  direction is untouched, and `Session#grad_norm` reports what the norm was
  before the cap. A finite loss with a non-finite gradient is a step that
  is not taken, the way a non-finite loss already was.
- **`Session#param_norm`**, the L2 norm of the whole model (frozen weights
  included), computed when asked rather than kept with the step.
- **`Torobi::Export`**: a run's weights written as a HuggingFace /
  sentence-transformers checkpoint, carrying the source model's
  tokenizer and configuration so the result loads as the model it is.
- **`Policies::Schedule`**, a learning rate that warms up and decays,
  because a fine-tune of a model that is already good spends it
  otherwise. It turns the same knob a caller could turn, and a gradient
  cache's `apply!` fires the hook a plain step does, so it sees them all.
  `Policies::Linear` is the same warmup with a straight-line decay, for
  the references that use one.
- **The window**: a journal of what a run did, hooks and knobs while it
  runs, two kinds of replay, and `Torobi::Runner` for a long run in a
  process of its own with a memory cap.
- **`rake mlx:pin`**, and a prebuilt MLX fetched by digest rather than
  by URL alone.
- **An `arm64-darwin` platform gem**, which installs with no Rust
  toolchain: the compiled extension travels in the package, one per Ruby
  ABI (3.3, 3.4, 4.0) in a single gem and chosen at require time, and
  `mlx.metallib` is fetched on first use into a cache and named to MLX
  (`mlx_metal_set_metallib_path`), so the installed gem's own directory
  need not be writable. The notices it redistributes travel in
  `licenses/`.
- **mlx-c, bound by the engine itself** (MLX 0.32.2, mlx-c `c74db530`),
  rather than through mlx-rs. The engine used a few percent of mlx-rs,
  and mlx-rs cannot compile for x86_64 for a reason in mlx-c's headers
  that it could only fix by changing its public API. The binding keeps
  mlx-rs's names and calls, and the numbers are the same to the bit. No
  fork, no patch, and no cmake run at build time: the pre-built MLX
  carries mlx-c, and the gem still installs with no Metal toolchain
  (docs/vendoring.md, "mlx-c, bound here").

- **`parquet/`**, a reader for the part of parquet that datasets are
  written in: flat columns, snappy, dictionary-encoded pages of the
  first version, and no dependencies at all. It is its own gemspec in
  this repository and is not published; what it does not implement it
  refuses by name.

### Changed

- **A journal names the data a batch held.** `batches_digest` is now a
  digest of a batch's dtype, shape and bytes rather than of its field
  names, an accumulation carries one too, and action replay holds each
  batch it is fed to the digest that was recorded. `Journal.read` refuses
  a journal from another schema rather than replaying it under the wrong
  meaning (the journal schema is now 3).
- **A deterministic rerun holds a policy to what it observed.**
  Observations a `Torobi::Policies` object makes in the window now go
  through `Session#observe` like the driving program's do, so a rerun
  collects them; before this, rerunning a program that used a policy
  reported divergences when nothing had changed. `Session.open(observer:)`
  is how a caller sees every observation a run makes.

### Known limitations

- Other decoder architectures, quantized ops and variable length
  attention are not implemented (docs/plan.md section 9.1, M6).
- `Torobi::Memory.limit=` does not refuse an allocation that exceeds it;
  a run that must stay under a number wants `Policies::MemoryGuard`.
- The targets are Apple Silicon and Linux + NVIDIA. The binding links
  CUDA on Linux in CI, the Linux archive is pinned, and a first session on
  an NVIDIA GPU built the extension, trained through both the engine's
  command line and a Ruby session, and exited cleanly. No Linux platform
  gem is built yet.
- The API still moves. Nothing here is a compatibility promise yet.
