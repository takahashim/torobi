#!/usr/bin/env ruby
# frozen_string_literal: true

# What a training step takes, at the shapes docs/wgpu.md quotes.
#
#   ruby bench/step.rb <case> <checkpoint-dir> [--rows 8] [--seq 128] [--steps 10]
#
# Cases:
#
#   qwen-f32     a Qwen2.5-style causal LM, f32, LoRA (rank 8 on q_proj, v_proj)
#   qwen-bf16    the same in bf16
#   modernbert   a ModernBERT classifier, full fine-tune
#
# One warm-up step is taken and not counted (it builds the pipelines); then
# `--steps` steps are timed and averaged. What it prints is one line of
# JSON, so a run on each of two builds can be put side by side. Put nothing
# else on the GPU while it runs: the number is only as good as the quiet.

$LOAD_PATH.unshift File.expand_path("../lib", __dir__)
require "torobi"
require "json"
require "optparse"

options = { rows: 8, seq: 128, steps: 10 }
OptionParser.new do |o|
  o.on("--rows N", Integer) { |v| options[:rows] = v }
  o.on("--seq N", Integer) { |v| options[:seq] = v }
  o.on("--steps N", Integer) { |v| options[:steps] = v }
end.parse!
kind, dir = ARGV
abort "usage: step.rb <qwen-f32|qwen-bf16|modernbert> <checkpoint-dir> [options]" unless kind && dir

rows = options[:rows]
seq = options[:seq]
rng = Random.new(1)

def now = Process.clock_gettime(Process::CLOCK_MONOTONIC)

def build_qwen(dir, rows, seq, dtype, rng)
  config = Torobi::Models::Llama.from_config_file(File.join(dir, "config.json"))
  adapter = Torobi::LoRA.new(rank: 8, alpha: 16, on: %w[q_proj v_proj])
  graph = Torobi::Models::Llama.causal_lm(config, seq:, dtype:, adapter:)
  run = Torobi::GraphConfig.new(
    models: { m: graph },
    objective: Torobi.objective(m: graph) do |g|
      logits = g.cast(g.from_model(:m, :logits), :f32)
      g.output :loss,
               g.mean(g.cross_entropy(logits, g.from_batch(:targets, [nil, seq], dtype: :i32)))
    end
  )
  ids = Array.new(rows) { Array.new(seq) { rng.rand(1000...(config.vocab_size - 1000)) } }
  batch = Torobi::Models::Llama.batch(config, ids, seq:).merge(
    targets: Torobi::TensorData.from_a([rows, seq], ids.flat_map do |r|
      r[1..] + [config.pad_token_id]
    end,
                                       dtype: :i32)
  )
  [run, batch, { pretrained: { m: dir }, fresh: adapter.fresh(run) }]
end

def build_modernbert(dir, rows, seq, rng)
  config = Torobi::Models::ModernBERT.from_config_file(File.join(dir, "config.json"))
  student = Torobi::Models::ModernBERT.classifier(config, seq:, encoder_prefix: "")
  objective = Torobi.objective(student:) do |g|
    g.output :loss, g.mse(g.from_model(:student, :logits).sigmoid, g.from_batch(:teacher, [nil, 1]))
  end
  run = Torobi::GraphConfig.new(models: { student: }, objective:)
  ids = Array.new(rows) { Array.new(seq) { rng.rand(1000...(config.vocab_size - 1000)) } }
  teacher = Torobi::TensorData.from_a([rows, 1], Array.new(rows) { rng.rand })
  batch = Torobi::Models::ModernBERT.batch(config, ids, seq:).merge(teacher:)
  [run, batch, { pretrained: { student: File.join(dir, "model.safetensors") },
                 fresh: ["student.head.*", "student.classifier.*"] }]
end

run, batch, open = case kind
                   when "qwen-f32" then build_qwen(dir, rows, seq, :f32, rng)
                   when "qwen-bf16" then build_qwen(dir, rows, seq, :bf16, rng)
                   when "modernbert" then build_modernbert(dir, rows, seq, rng)
                   else abort "unknown case #{kind}"
                   end

Torobi::Memory.reset_peak!
Torobi::Session.open(run, **open, optimizer: { kind: :adamw, lr: 1e-5 }) do |s|
  s.step!(batch)
  times = Array.new(options[:steps]) do
    t = now
    s.step!(batch)
    now - t
  end
  mean = times.sum / times.size
  puts JSON.generate(
    case: kind, rows:, seq:, steps: times.size, version: Torobi::VERSION,
    fuse: ENV.fetch("TOROBI_FUSE", "default"),
    mean_s: mean.round(3), min_s: times.min.round(3), max_s: times.max.round(3),
    tok_per_s: (rows * seq / mean).round(0), peak_gib: (Torobi::Memory.peak / (1024.0**3)).round(2),
    loss: s.loss.round(4)
  )
end
