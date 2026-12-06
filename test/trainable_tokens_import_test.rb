# frozen_string_literal: true

require_relative "test_helper"
require "json"

# Rows an adapter trains, read back from the file PEFT reads (`Session#import_adapter!`).
class TrainableTokensImportTest < Minitest::Test
  SEQ = 6
  DIM = 8
  VOCAB = 20
  TOKENS = [3, 7].freeze
  ROWS = [[3, 1, 7, 2, 3, 9], [7, 7, 4, 3, 5, 6]].freeze

  def setup
    skip "extension not compiled" unless defined?(Torobi::Session)
    @dir = Dir.mktmpdir("torobi-tokens-import")
  end

  def teardown
    FileUtils.remove_entry(@dir) if @dir && File.exist?(@dir)
  end

  def config(tied)
    Torobi::Models::Llama.from_hash(
      "vocab_size" => VOCAB, "hidden_size" => DIM, "intermediate_size" => 16,
      "num_hidden_layers" => 2, "num_attention_heads" => 4, "num_key_value_heads" => 2,
      "rms_norm_eps" => 1e-6, "rope_theta" => 10_000.0, "tie_word_embeddings" => tied,
      "eos_token_id" => 19
    )
  end

  def adapter = Torobi::LoRA.new(rank: 2, alpha: 4, on: %w[q_proj v_proj], tokens: TOKENS)

  def run_config(tied, built)
    graph = Torobi::Models::Llama.causal_lm(config(tied), seq: SEQ, adapter: built)
    Torobi::GraphConfig.new(models: { m: graph }, train: [])
  end

  def base_file(tied)
    rng = Random.new(11)
    tensors = Torobi::Models::Llama.causal_lm(config(tied), seq: SEQ).parameters.to_h do |spec|
      [spec.path, { shape: spec.shape, data: Array.new(spec.shape.reduce(1, :*)) do
        rng.rand(-0.4..0.4)
      end }]
    end
    offset = 0
    header = tensors.to_h do |name, t|
      bytes = t[:data].size * 4
      entry = { "dtype" => "F32", "shape" => t[:shape], "data_offsets" => [offset, offset + bytes] }
      offset += bytes
      [name, entry]
    end
    json = JSON.generate(header)
    json += " " * ((8 - (json.bytesize % 8)) % 8)
    path = File.join(@dir, "base#{"-untied" unless tied}.safetensors")
    File.binwrite(path, [json.bytesize].pack("Q<") + json + tensors.values.map { |t|
      t[:data].pack("e*")
    }.join)
    path
  end

  def open_run(tied, &)
    built = adapter
    run = run_config(tied, built)
    Torobi::Session.open(run, pretrained: { m: base_file(tied) }, fresh: built.fresh(run)) do |s|
      yield s, built
    end
  end

  def rows(seed, scale = 1.0)
    rng = Random.new(seed)
    Array.new(TOKENS.size * DIM) { rng.rand(-0.5..0.5) * scale }
  end

  def test_the_rows_come_back_as_they_were_written
    out = File.join(@dir, "adapter")
    written = rows(5)
    logits = nil
    open_run(true) do |s, built|
      s.put("m.model.embed_tokens.trainable_tokens_delta",
            { shape: [TOKENS.size, DIM], data: written })
      batch = Torobi::Models::Llama.batch(config(true), ROWS, seq: SEQ, adapter: built)
      logits = s.forward(batch)["m.logits"].to_a
      s.export_adapter!(out, adapter: built)
    end

    open_run(true) do |s, built|
      imported = s.import_adapter!(out, adapter: built)

      assert_includes imported, "m.model.embed_tokens.trainable_tokens_delta"
      s.fetch("m.model.embed_tokens.trainable_tokens_delta").to_a.zip(written).each do |a, b|
        assert_in_delta b, a, 1e-6
      end
      batch = Torobi::Models::Llama.batch(config(true), ROWS, seq: SEQ, adapter: built)

      worst = logits.zip(s.forward(batch)["m.logits"].to_a).map { |a, b| (a - b).abs }.max

      assert_operator worst, :<, 1e-6,
                      "the model answers as it did (the rows are written as themselves)"
    end
  end

  def test_an_untied_model_reads_both_tables_rows
    out = File.join(@dir, "adapter")
    embedding = rows(5)
    output = rows(6, -0.7)
    open_run(false) do |s, built|
      s.put("m.model.embed_tokens.trainable_tokens_delta",
            { shape: [TOKENS.size, DIM], data: embedding })
      s.put("m.lm_head.trainable_tokens_delta", { shape: [TOKENS.size, DIM], data: output })
      s.export_adapter!(out, adapter: built)
    end

    open_run(false) do |s, built|
      s.import_adapter!(out, adapter: built)

      s.fetch("m.lm_head.trainable_tokens_delta").to_a.zip(output).each do |a, b|
        assert_in_delta b, a, 1e-6
      end
      s.fetch("m.model.embed_tokens.trainable_tokens_delta").to_a.zip(embedding).each do |a, b|
        assert_in_delta b, a, 1e-6
      end
    end
  end

  def test_the_file_says_which_tokens_and_the_dropout
    out = File.join(@dir, "adapter")
    open_run(true) { |s, built| s.export_adapter!(out, adapter: built) }
    config_path = File.join(out, "adapter_config.json")
    written = JSON.parse(File.read(config_path)).merge("lora_dropout" => 0.05)
    File.write(config_path, JSON.generate(written))
    lora = Torobi::AdapterFile.read(out).lora

    assert_equal TOKENS, lora.tokens
    assert_in_delta 0.05, lora.dropout
  end

  def test_an_adapter_trained_on_other_tokens_is_refused
    out = File.join(@dir, "adapter")
    open_run(true) { |s, built| s.export_adapter!(out, adapter: built) }
    other = Torobi::LoRA.new(rank: 2, alpha: 4, on: %w[q_proj v_proj], tokens: [3, 8])
    run = run_config(true, other)
    error = Torobi::Session.open(run, pretrained: { m: base_file(true) },
fresh: other.fresh(run)) do |s|
      assert_raises(Torobi::ConfigError) { s.import_adapter!(out, adapter: other) }
    end

    assert_match(/trainable_token_indices/, error.message)
  end

  def test_different_tokens_for_different_modules_are_not_one_adapter
    peft = { "peft_type" => "LORA", "r" => 2, "lora_alpha" => 4, "target_modules" => ["q_proj"],
             "trainable_token_indices" => { "a" => [1], "b" => [2] } }
    file = Torobi::AdapterFile.new(peft, {})

    assert_raises(Torobi::ConfigError) { file.lora }
  end
end
