#!/usr/bin/env ruby
# frozen_string_literal: true

# A gradient check on a real model that needs no second implementation:
# the directional derivative of the loss along the gradient itself.
#
# With g the engine's gradient (every trainable parameter at once) and
# d = g / |g|, the loss along d is L(θ + εd), and its slope at ε = 0 is
# ⟨g, d⟩ = |g| if g is right. Two forwards give the slope by central
# differences, (L(θ + εd) − L(θ − εd)) / 2ε, to a truncation error of
# ε²·L''' and a rounding error of the forward's own f32 noise over 2ε.
# The check passes through the whole engine on the real weights, the real
# activations and their real scales: the autodiff rules, what the forward
# released, the kernels at the shapes a model has. It was written after a
# kernel that passed its unit tests at N(0, 1) was found to flush a model's
# gradients (docs/wgpu.md Phase 5), which this sees and those did not.
#
#   ruby tools/directional_check.rb --model llama --dir <checkpoint dir> \
#     [--dtype f32|bf16] [--seq N] [--rows N] [--lora|--lora-all] [--eps 1e-3]
#
# Prints |g|, the central-difference slope, and their relative gap. The
# run must be deterministic (two forwards from the same state agree), which
# the engine promises (docs/wgpu.md 3.7). bf16 models have a grain of 2^-8,
# so a perturbation below it does nothing; use f32 for a tight check and
# bf16 only to see that the two agree coarsely.

require "json"
require_relative "../lib/torobi"
require_relative "autodiff_parity"

def directional(options)
  graph_config, batch, file, fresh = case options.fetch(:model)
                                     when "llama" then llama(options)
                                     when "modernbert" then modernbert(options)
                                     else abort "unknown --model #{options[:model].inspect}"
                                     end
  eps = options[:eps]
  Torobi::Session.open(graph_config, pretrained: { m: file }, fresh:, seed: 3) do |s|
    base = s.evaluate(batch)
    grads = s.gradients(batch)
    norm = Math.sqrt(grads.sum { |_, t| t.to_a.sum { |v| v * v } })
    abort "the gradient is zero" if norm.zero?
    # θ ± ε·g/|g|, one parameter at a time, restoring each from its copy.
    originals = grads.to_h { |path, _| [path, s.fetch(path)] }
    moved = lambda do |sign|
      grads.each do |path, g|
        theta = originals[path].to_a
        step = g.to_a
        data = theta.each_with_index.map { |v, i| v + (sign * eps * step[i] / norm) }
        s.put(path, Torobi::TensorData.from_a(originals[path].shape, data))
      end
      loss = s.evaluate(batch)
      originals.each { |path, t| s.put(path, t) }
      loss
    end
    plus = moved.call(1.0)
    minus = moved.call(-1.0)
    again = s.evaluate(batch)
    slope = (plus - minus) / (2 * eps)
    gap = (slope - norm).abs / norm
    puts format("loss %.7f (again %.7f, Δ %.1e); |g| %.6f; slope %.6f; relative gap %.2e; " \
                "L(θ+εd) %.7f L(θ−εd) %.7f; %d parameters, eps %g",
                base, again, (again - base).abs, norm, slope, gap, plus, minus, grads.size, eps)
    gap
  end
end

if $PROGRAM_NAME == __FILE__
  options, = parse(ARGV.dup)
  options[:eps] ||= 1e-3
  gap = directional(options)
  exit(gap < 1e-2 ? 0 : 1)
end
