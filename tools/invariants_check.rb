#!/usr/bin/env ruby
# frozen_string_literal: true

# Invariants a correct engine keeps on a real model, checked without a
# second implementation (docs/wgpu.md Phase 5):
#
# 1. Rows are independent. A causal LM's loss over a batch is a weighted
#    mean of the rows' losses, and its gradient the same weighted mean of
#    the rows' gradients, with the weights the rows' kept counts. Attention
#    that leaked across rows, a softmax over the wrong axis, or a GEMM that
#    folded the batch wrongly would break this.
# 2. A batch of one row evaluates as that row did inside the batch of
#    eight: the folded GEMM, the tiles at the edge, the reductions over a
#    different count all give the same number.
# 3. bf16 holds the f32 model to its grain: the same batch through the
#    model held in bf16 gives the f32 loss within 1e-2 and the typical
#    gradient within a few percent of its scale (the median over the
#    parameters; the worst one is a cancelling gradient and sits at 0.1 to
#    0.2 even when everything is right, docs/wgpu.md Phase 4). A kernel that
#    flushes small values moves the median to 0.07 (Phase 5's f16 range).
#
#   ruby tools/invariants_check.rb --model llama --dir <checkpoint dir> \
#     [--seq N] [--rows N] [--lora|--lora-all]

require "json"
require_relative "../lib/torobi"
require_relative "autodiff_parity"

def dot(a, b) = a.zip(b).sum { |x, y| x * y }
def norm(a) = Math.sqrt(dot(a, a))

def open_llama(options, rows_override: nil)
  options = options.merge(rows: rows_override) if rows_override
  graph_config, batch, file, fresh = llama(options)
  [graph_config, batch, file, fresh]
end

def check_rows_independent(options)
  rows_n = options[:rows]
  seq = options[:seq]
  graph_config, batch, file, fresh = open_llama(options)
  worst = 0.0
  Torobi::Session.open(graph_config, pretrained: { m: file }, fresh:, seed: 3) do |s|
    whole_loss = s.evaluate(batch)
    whole = s.gradients(batch).transform_values(&:to_a)
    kept = batch[:kept].to_a.each_slice(seq).map(&:sum)
    total = kept.sum
    # Each row alone, through the same session (the parameters are the
    # adapter's initial ones throughout: nothing steps).
    mixed_loss = 0.0
    mixed = whole.transform_values { |g| Array.new(g.size, 0.0) }
    rows_n.times do |r|
      one = batch.transform_values do |t|
        shape = [1] + t.shape[1..]
        per = t.shape[1..].inject(1, :*)
        Torobi::TensorData.from_a(shape, t.to_a[r * per, per], dtype: t.dtype)
      end
      w = kept[r] / total
      mixed_loss += w * s.evaluate(one)
      s.gradients(one).each do |path, g|
        g.to_a.each_with_index { |v, i| mixed[path][i] += w * v }
      end
    end
    loss_gap = (mixed_loss - whole_loss).abs
    whole.each do |path, g|
      scale = [g.map(&:abs).max, 1e-30].max
      gap = g.zip(mixed[path]).map { |x, y| (x - y).abs }.max / scale
      worst = [worst, gap].max
    end
    puts format("rows independent: loss %.7f vs rows' mean %.7f (Δ %.1e); " \
                "worst gradient gap %.2e of its scale over %d parameters",
                whole_loss, mixed_loss, loss_gap, worst, whole.size)
    worst = [worst, loss_gap / whole_loss.abs].max
  end
  worst
end

def check_bf16_follows_f32(options)
  graph32, batch, file, fresh = open_llama(options.merge(dtype: "f32"))
  graph16, = open_llama(options.merge(dtype: "bf16"))
  loss32 = grads32 = nil
  adapter = {}
  Torobi::Session.open(graph32, pretrained: { m: file }, fresh:, seed: 3) do |s|
    loss32 = s.evaluate(batch)
    grads32 = s.gradients(batch).transform_values(&:to_a)
    # The adapter's matrices are drawn at open, so the bf16 session takes
    # the f32 one's rather than its own draw.
    fresh.each { |path| adapter[path] = s.fetch(path) }
  end
  gaps = []
  median = nil
  Torobi::Session.open(graph16, pretrained: { m: file }, fresh:, seed: 3) do |s|
    adapter.each { |path, tensor| s.put(path, tensor) }
    loss16 = s.evaluate(batch)
    grads16 = s.gradients(batch).transform_values(&:to_a)
    grads32.each do |path, g|
      scale = [g.map(&:abs).max, 1e-30].max
      gaps << (g.zip(grads16[path]).map { |x, y| (x - y).abs }.max / scale)
    end
    median = gaps.sort[gaps.size / 2]
    puts format("bf16 follows f32: loss %.6f vs %.6f (Δ %.1e); gradient gap of its scale: " \
                "median %.2e, worst %.2e over %d parameters",
                loss16, loss32, (loss16 - loss32).abs, median, gaps.max, gaps.size)
    median = [median, (loss16 - loss32).abs].max
  end
  median
end

if $PROGRAM_NAME == __FILE__
  options, = parse(ARGV.dup)
  abort "--model llama only" unless options[:model] == "llama"
  a = check_rows_independent(options)
  b = check_bf16_follows_f32(options)
  ok = a < 1e-3 && b < 2e-2
  puts(ok ? "OK" : "OVER")
  exit(ok ? 0 : 1)
end
