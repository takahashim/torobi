#!/usr/bin/env ruby
# frozen_string_literal: true

# Per-op values and gradients of a Llama-family LoRA step, for comparing
# against f64 one op at a time (docs/wgpu.md, 2026-12-06 and 2026-12-07:
# how the wgpu backend's f32 gradients were brought nearer f64 than
# PyTorch's). A whole-model comparison says that a gradient is off; this
# says where it went off.
#
#   bundle exec ruby tools/op_parity.rb --dir <model dir> --tokens rows.json --out /tmp/op
#   python3 tools/op_parity_torch.py /tmp/op            # f64 and f32 PyTorch, the table
#   python3 tools/op_parity_torch.py --summary /tmp/op /tmp/op2 ...
#
# The graph is `Models::Llama`'s own: a subclass of its description tags
# what the vocabulary methods it calls return, without restating a layer.
#
# - `name` the output of every `linear` and `rms_norm`, under its
#   checkpoint path ("model.layers.3.self_attn.q_proj");
# - `name:in` a layer's input (the residual stream) and a `linear`'s
#   input where nothing tagged it yet (o_proj's: the attention, merged;
#   down_proj's: the SwiGLU product);
# - `model.norm` and `lm_head`, the last hidden state and the logits.
#
# The names are the Hugging Face module paths, so the PyTorch side hooks
# the same points by name. The residual after attention (the input of
# post_attention_layernorm) is not among them: it is read twice, and a tag
# made inside one reader would see only that reader's gradient.
#
# A tag is `value + probe`, where `probe` is a batch field of zeros: the
# value is unchanged, a full tap of the sum reads it, and
# `field_gradients` of the probe is the loss's gradient with respect to it.
#
# Writes `index.json` (the batch, the settings, each tag's shape), the
# tags' values and gradients (`NNNN.act`, `NNNN.grad`), every trainable
# parameter's gradient (`NNNN.param`), and `checkpoint/`, which holds the
# adapter's starting weights for the PyTorch side to start from. The logits
# and their gradient are rows × seq × vocab floats each: 233 MB for Qwen at
# 4 × 96.
#
# Options: --seq N (96), --rank N (8), --alpha X (16), --on a,b
# (q_proj,v_proj), --seed N (3).

require "json"
require "fileutils"
require_relative "../lib/torobi"

def parse(argv)
  options = { seq: 96, rank: 8, alpha: 16.0, on: %w[q_proj v_proj], seed: 3 }
  until argv.empty?
    arg = argv.shift
    case arg
    when "--dir" then options[:dir] = argv.shift
    when "--tokens" then options[:tokens] = argv.shift
    when "--out" then options[:out] = argv.shift
    when "--seq" then options[:seq] = Integer(argv.shift)
    when "--rank" then options[:rank] = Integer(argv.shift)
    when "--alpha" then options[:alpha] = Float(argv.shift)
    when "--on" then options[:on] = argv.shift.split(",")
    when "--seed" then options[:seed] = Integer(argv.shift)
    else abort "unknown option #{arg}"
    end
  end
  %i[dir tokens out].each { |k| abort "--#{k} is required" unless options[k] }
  options
end

# `Models::Llama`'s description, tagging as it goes.
class Tagged < Torobi::Models::Llama::Describe
  # [path, shape] of each tag, in the order the graph made them.
  attr_reader :tags

  def initialize(...)
    super
    @tags = []
    @path = []
    @tagged = {}.compare_by_identity
  end

  def scope(prefix, &)
    @path.push(prefix.to_s)
    super
  ensure
    @path.pop
  end

  def layer(x) = super(tag(x, "#{here}:in"))

  def linear(x, d_out, name:, **)
    x = tag(x, "#{here(name)}:in") unless @tagged.key?(x)
    tag(super, here(name))
  end

  # The last norm is tagged where the head reads it: `causal_lm` names
  # the encoder's output "hidden", and a node has one name.
  def rms_norm(x, name:, **)
    y = super
    name == "norm" ? y : tag(y, here(name))
  end

  def head(hidden)
    tag(super(tag(hidden, "model.norm")), "lm_head")
  end

  private

  def here(name = nil) = [*@path, name].compact.join(".")

  def tag(y, path)
    probe = input(:"probe:#{path}", y.shape, dtype: :f32)
    z = (y + probe).named("op:#{path}")
    @tags << [path, y.shape]
    @tagged[z] = true
    z
  end
end

def main(argv)
  options = parse(argv.dup)
  seq = options[:seq]
  config = Torobi::Models::Llama.from_config_file(File.join(options[:dir], "config.json"))
  rows = JSON.parse(File.read(options[:tokens])).map { |r| r.first(seq) }
  adapter = Torobi::LoRA.new(rank: options[:rank], alpha: options[:alpha], on: options[:on])
  build = Torobi::Models::Build.new(seq:, rows: rows.size, dtype: :f32)
  described = nil
  lm = Torobi.graph do |g|
    described = Tagged.new(g, config, build)
    described.causal_lm(adapter)
  end

  # The next token's loss, averaged over the positions that have one.
  gc = Torobi::GraphConfig.new(
    models: { m: lm },
    objective: Torobi.objective(m: lm) do |g|
      logits = g.from_model(:m, :logits)
      each = g.cross_entropy(logits, g.from_batch(:targets, [nil, seq], dtype: :i32))
      kept = g.from_batch(:kept, [nil, seq])
      g.output :loss, g.sum(each * kept) / g.sum(kept)
    end
  )

  batch = Torobi::Models::Llama.batch(config, rows, seq:)
  ids = batch[:input_ids].to_a.each_slice(seq).to_a
  targets = ids.map { |r| r.drop(1) + [r.last] }
  kept = rows.map { |r| Array.new(seq) { |i| i + 1 < r.size ? 1.0 : 0.0 } }
  batch[:targets] = Torobi::TensorData.from_a([rows.size, seq], targets.flatten, dtype: :i32)
  batch[:kept] = Torobi::TensorData.from_a([rows.size, seq], kept.flatten)
  tags = described.tags
  tags.each do |path, shape|
    batch[:"probe:#{path}"] = Torobi::TensorData.from_a(shape, Array.new(shape.inject(:*), 0.0))
  end

  out = options[:out]
  FileUtils.mkdir_p(out)
  index = {
    "model" => File.expand_path(options[:dir]),
    "lora" => { "rank" => options[:rank], "alpha" => options[:alpha], "on" => options[:on] },
    "input_ids" => ids, "targets" => targets, "kept" => kept,
    "lengths" => rows.map(&:size), "tags" => {}, "params" => {}
  }
  Torobi::Session.open(gc, pretrained: { m: File.join(options[:dir], "model.safetensors") },
                           fresh: adapter.fresh(gc), optimizer: { kind: :adamw, lr: 2e-4 },
                           seed: options[:seed]) do |s|
    s.checkpoint!(File.join(out, "checkpoint"))
    names = s.node_names.filter_map { |n| [n[/op:(.*)\z/, 1], n] if n.include?("op:") }.to_h
    tags.map(&:first).each { |path| s.tap(names.fetch(path), stat: :full) }
    s.forward(batch)
    values = s.tapped
    index["loss"] = s.evaluate(batch)
    grads = s.field_gradients(batch, of: tags.map { |path, _| :"probe:#{path}" })
    tags.each_with_index do |(path, _), i|
      value = values.fetch(names.fetch(path))
      grad = grads.fetch("probe:#{path}")
      File.binwrite(File.join(out, format("%04d.act", i)), value.bytes)
      File.binwrite(File.join(out, format("%04d.grad", i)), grad.bytes)
      index["tags"][path] = { "i" => i, "shape" => value.shape }
    end
    s.gradients(batch).each_with_index do |(path, t), i|
      File.binwrite(File.join(out, format("%04d.param", i)), t.bytes)
      index["params"][path] = { "i" => i, "shape" => t.shape }
    end
  end
  File.write(File.join(out, "index.json"), JSON.generate(index))
  puts "loss #{index["loss"]}; #{tags.size} tags and #{index["params"].size} gradients in #{out}"
end

main(ARGV) if $PROGRAM_NAME == __FILE__
