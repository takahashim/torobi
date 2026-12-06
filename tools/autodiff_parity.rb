#!/usr/bin/env ruby
# frozen_string_literal: true

# Whole-model gradient parity between two builds of the engine (docs/wgpu.md
# Phase 2 held the engine's autodiff against MLX's this way; Phase 4 holds
# one backend against another). The extension is built once per backend
# (`TOROBI_BACKEND=wgpu rake compile`), each build dumps, and the dumps are
# compared:
#
#   ruby tools/autodiff_parity.rb dump --model llama \
#     --dir ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/<rev> --out /tmp/a
#   TOROBI_BACKEND=mlx rake compile
#   ruby tools/autodiff_parity.rb dump --model llama --dir ... --out /tmp/b
#   ruby tools/autodiff_parity.rb compare /tmp/a /tmp/b [--tolerance 1e-4]
#
# Two f32 backends agree to about 1e-4 on well-conditioned gradients and
# worse where a gradient cancels; which is right, tools/qwen2_f64_reference.py
# says.
#
# `dump` opens the published checkpoint with a next-token (llama) or
# squared-hidden (modernbert) objective, takes the gradients of every
# trainable parameter for one fixed batch, and writes them raw. With
# `--steps N` it then takes N optimizer steps from the same seed and
# records the losses, so two runs can be held to the same curve.
#
# Options: --dtype f32|bf16 (the model's), --seq N, --lora (a rank-8
# adapter on q_proj and v_proj; llama only; --lora-all adapts every
# linear, as docs/qlora.md's memory table does), --steps N, --rows N,
# --optimizer sgd|adamw, --lr X (the steps' optimizer; small enough that
# the run is stable, or rounding differences grow into different curves),
# --start DIR (restore the run from DIR/checkpoint before anything is
# evaluated: a dump that drew fresh parameters writes one, and two
# backends draw different numbers from the same seed, so the second dump
# starts from the first's rather than from its own luck), --tokens FILE
# (the rows as a JSON list of token id lists, in place of the synthetic
# ones: a batch a training run saw, padded on the right to --seq).

require "json"
require "fileutils"
require_relative "../lib/torobi"

def parse(argv)
  options = { dtype: "f32", seq: 8, steps: 0, rows: 2, lora: false, tolerance: 1e-4,
              optimizer: "sgd", lr: 1e-3 }
  rest = []
  until argv.empty?
    arg = argv.shift
    case arg
    when "--model" then options[:model] = argv.shift
    when "--dir" then options[:dir] = argv.shift
    when "--out" then options[:out] = argv.shift
    when "--dtype" then options[:dtype] = argv.shift
    when "--seq" then options[:seq] = Integer(argv.shift)
    when "--steps" then options[:steps] = Integer(argv.shift)
    when "--rows" then options[:rows] = Integer(argv.shift)
    when "--tolerance" then options[:tolerance] = Float(argv.shift)
    when "--optimizer" then options[:optimizer] = argv.shift
    when "--lr" then options[:lr] = Float(argv.shift)
    when "--start" then options[:start] = argv.shift
    when "--tokens" then options[:tokens] = File.expand_path(argv.shift)
    when "--lora" then options[:lora] = true
    when "--lora-all" then options[:lora] = options[:lora_all] = true
    when "--eps" then options[:eps] = Float(argv.shift)
    else rest << arg
    end
  end
  [options, rest]
end

# Token rows that are not special anywhere: deterministic, in range, and
# of two lengths so padding is exercised where a model masks it.
def rows(vocab, seq, count)
  Array.new(count) do |r|
    length = r.zero? ? seq : [seq - 2, 1].max
    Array.new(length) { |i| ((i * 137) + (r * 31) + 11) % [vocab, 30_000].min }
  end
end

def llama(options)
  dir = options.fetch(:dir)
  config = Torobi::Models::Llama.from_config_file(File.join(dir, "config.json"))
  seq = options[:seq]
  on = if options[:lora_all]
         %w[q_proj k_proj v_proj o_proj gate_proj up_proj
            down_proj]
       else
         %w[q_proj v_proj]
       end
  adapter = options[:lora] ? Torobi::LoRA.new(rank: 8, alpha: 16, on:) : nil
  lm = Torobi::Models::Llama.causal_lm(config, seq:, adapter:, dtype: options[:dtype].to_sym)
  graph_config = Torobi::GraphConfig.new(
    models: { m: lm },
    objective: Torobi.objective(m: lm) do |g|
      logits = g.from_model(:m, :logits)
      logits = g.cast(logits, :f32) if options[:dtype] != "f32"
      at = g.cross_entropy(logits, g.from_batch(:targets, [nil, seq], dtype: :i32))
      kept = g.from_batch(:kept, [nil, seq])
      g.output :loss, g.sum(at * kept) / g.sum(kept)
    end
  )
  rows = if options[:tokens]
           JSON.parse(File.read(options[:tokens]))
         else
           rows(config.vocab_size, seq, options[:rows])
         end
  batch = Torobi::Models::Llama.batch(config, rows, seq:)
  # Next-token targets, and a mask that keeps the positions that have one.
  ids = batch[:input_ids].to_a.each_slice(seq).to_a
  targets = ids.map { |row| row.drop(1) + [row.last] }
  kept = rows.map { |row| Array.new(seq) { |i| i + 1 < row.size ? 1.0 : 0.0 } }
  batch[:targets] = Torobi::TensorData.from_a([rows.size, seq], targets.flatten, dtype: :i32)
  batch[:kept] = Torobi::TensorData.from_a([rows.size, seq], kept.flatten)
  fresh = adapter ? adapter.fresh(graph_config) : []
  # One file, or the directory of a model published in shards.
  file = File.join(dir, "model.safetensors")
  [graph_config, batch, File.exist?(file) ? file : dir, fresh]
end

def modernbert(options)
  dir = options.fetch(:dir)
  config = Torobi::Models::ModernBERT.from_config_file(File.join(dir, "config.json"))
  seq = options[:seq]
  encoder = Torobi::Models::ModernBERT.graph(config, seq:, dtype: options[:dtype].to_sym)
  graph_config = Torobi::GraphConfig.new(
    models: { m: encoder },
    objective: Torobi.objective(m: encoder) do |g|
      hidden = g.from_model(:m, :hidden)
      hidden = g.cast(hidden, :f32) if options[:dtype] != "f32"
      g.output :loss, g.mean(hidden.square)
    end
  )
  rows = rows(config.vocab_size, seq, options[:rows])
  batch = Torobi::Models::ModernBERT.batch(config, rows, seq:)
  [graph_config, batch, File.join(dir, "model.safetensors"), []]
end

def dump(options)
  graph_config, batch, file, fresh = case options.fetch(:model)
                                     when "llama" then llama(options)
                                     when "modernbert" then modernbert(options)
                                     else abort "unknown --model #{options[:model].inspect}"
                                     end
  out = options.fetch(:out)
  FileUtils.mkdir_p(out)
  index = { "engine" => Torobi::Native.build_info,
            "options" => options.transform_keys(&:to_s), "params" => {}, "losses" => [] }
  started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  optimizer = { kind: options[:optimizer].to_sym, lr: options[:lr] }
  Torobi::Session.open(graph_config, pretrained: { m: file }, fresh:, optimizer:, seed: 3) do |s|
    if options[:start]
      s.restore(File.join(options[:start], "checkpoint"))
      index["start"] = options[:start]
    elsif !fresh.empty?
      s.checkpoint!(File.join(out, "checkpoint"))
    end
    opened = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    # The peak of opening (file arrays beside their parameters) and the
    # peak of a step are different numbers; docs/qlora.md's table keeps both.
    index["memory"] = { "opened" => Torobi::Memory.active, "open_peak" => Torobi::Memory.peak }
    Torobi::Memory.reset_peak!
    index["loss"] = s.evaluate(batch)
    evaluated = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    grads = s.gradients(batch)
    differentiated = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    grads.each_with_index do |(path, tensor), i|
      name = format("%04d.f32", i)
      File.binwrite(File.join(out, name), tensor.bytes)
      index["params"][path] =
        { "shape" => tensor.shape, "dtype" => tensor.dtype.to_s, "file" => name }
    end
    options[:steps].times { index["losses"] << s.step!(batch) }
    stepped = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    index["seconds"] = { "open" => opened - started, "evaluate" => evaluated - opened,
                         "gradients" => differentiated - evaluated,
                         "steps" => stepped - differentiated }
    index["memory"].merge!("peak" => Torobi::Memory.peak, "active" => Torobi::Memory.active)
  end
  File.write(File.join(out, "index.json"), JSON.pretty_generate(index))
  gib = ->(bytes) { format("%.2f GiB", bytes / (1024.0**3)) }
  puts "#{index.dig("engine",
                    "backend")}: loss #{index["loss"]}, #{index["params"].size} gradients, " \
       "#{index["seconds"].map { |k, v| "#{k} #{v.round(2)}s" }.join(", ")}, " \
       "opened #{gib.call(index.dig("memory", "opened"))}, " \
       "step peak #{gib.call(index.dig("memory", "peak"))}"
end

def compare(a, b, tolerance)
  ia = JSON.parse(File.read(File.join(a, "index.json")))
  ib = JSON.parse(File.read(File.join(b, "index.json")))
  describe = lambda { |index|
    "#{index.dig("engine", "backend")} (#{index.dig("engine", "device")})"
  }
  puts "#{describe.call(ia)} vs #{describe.call(ib)}: loss #{ia["loss"]} vs #{ib["loss"]}"
  abort "different parameters" unless ia["params"].keys == ib["params"].keys
  worst = { path: nil, relative: 0.0, absolute: 0.0 }
  ia["params"].each do |path, meta|
    ga = File.binread(File.join(a, meta["file"])).unpack("e*")
    gb = File.binread(File.join(b, ib["params"][path]["file"])).unpack("e*")
    abort "#{path}: #{ga.size} vs #{gb.size} values" unless ga.size == gb.size
    scale = [gb.map(&:abs).max || 0.0, 1e-30].max
    absolute = ga.zip(gb).map { |x, y| (x - y).abs }.max || 0.0
    relative = absolute / scale
    worst = { path:, relative:, absolute: } if relative > worst[:relative]
    flag = relative > tolerance ? "  <-- over" : ""
    printf("%-50s max|Δ| %.3e  scale %.3e  relative %.3e%s\n", path, absolute, scale, relative,
           flag)
  end
  unless ia["losses"].empty? || ib["losses"].empty?
    puts "losses:"
    ia["losses"].zip(ib["losses"]).each_with_index do |(x, y), i|
      printf("  step %2d  %.6f  %.6f  Δ %.2e\n", i + 1, x, y, (x - y).abs)
    end
  end
  printf("worst: %s relative %.3e (tolerance %.1e): %s\n",
         worst[:path], worst[:relative], tolerance, worst[:relative] <= tolerance ? "OK" : "OVER")
  exit(worst[:relative] <= tolerance ? 0 : 1)
end

# The model builders above are shared with tools/directional_check.rb.
if $PROGRAM_NAME == __FILE__
  options, rest = parse(ARGV.dup)
  case rest.first
  when "dump" then dump(options)
  when "compare" then compare(rest[1], rest[2], options[:tolerance])
  else
    abort "usage: autodiff_parity.rb dump --model llama|modernbert --dir DIR --out DIR " \
          "| compare A B"
  end
end
