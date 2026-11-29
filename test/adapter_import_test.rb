# frozen_string_literal: true

require_relative "test_helper"
require "json"

# An adapter read back (`Session#import_adapter!`, `AdapterFile`): what
# `export_adapter!` wrote, or what PEFT did, put into a run that declared
# the same adapter.
class AdapterImportTest < Minitest::Test
  def setup
    @dir = Dir.mktmpdir("torobi-adapter-import")
  end

  def teardown
    FileUtils.remove_entry(@dir) if @dir && File.exist?(@dir)
  end

  def adapter(rank: 2, alpha: 4, on: %w[head])
    Torobi::LoRA.new(rank:, alpha:, on:)
  end

  def config_for(adapter, d_in: 2)
    graph = Torobi.graph do |g|
      x = g.input :x, [nil, d_in]
      g.adapting(adapter) { g.output :loss, g.mean(g.linear(x, 1, name: "head", bias: false)) }
    end
    Torobi::GraphConfig.new(models: { m: graph })
  end

  # The run, its base weight and the matrices to start from.
  def params(a_data:, b_data:, rank: 2)
    { "m.head.weight" => { shape: [1, 2], data: [0.5, -1.0] },
      "m.head.lora_A.weight" => { shape: [rank, 2], data: a_data },
      "m.head.lora_B.weight" => { shape: [1, rank], data: b_data } }
  end

  def trained = params(a_data: [1.0, 2.0, 0.0, 1.0], b_data: [3.0, 1.0])
  def fresh = params(a_data: [9.0, 9.0, 9.0, 9.0], b_data: [0.0, 0.0])

  def written(adapter: self.adapter)
    out = File.join(@dir, "adapter")
    Torobi::Session.open(config_for(adapter), weights: { params: trained }) do |s|
      s.export_adapter!(out, adapter:, base: "Qwen/Qwen2.5-0.5B", task_type: "CAUSAL_LM")
    end
    out
  end

  def test_what_was_exported_is_what_comes_back
    out = written
    a = adapter
    Torobi::Session.open(config_for(a), weights: { params: fresh }) do |s|
      written = s.import_adapter!(out, adapter: a)

      assert_equal %w[m.head.lora_A.weight m.head.lora_B.weight], written.sort
      assert_equal [1.0, 2.0, 0.0, 1.0], s.fetch("m.head.lora_A.weight").to_a
      assert_equal [3.0, 1.0], s.fetch("m.head.lora_B.weight").to_a
      assert_equal [0.5, -1.0], s.fetch("m.head.weight").to_a,
                   "the base is not the adapter's to move"
    end
  end

  def test_the_file_says_what_it_was_trained_as
    out = written
    file = Torobi::AdapterFile.read(out)

    assert_equal "Qwen/Qwen2.5-0.5B", file.base
    assert_equal adapter, file.lora
    assert_equal %w[head.lora_A.weight head.lora_B.weight], file.tensors.keys.sort
  end

  def test_an_adapter_of_another_rank_alpha_or_target_is_refused
    out = written
    {
      adapter(rank: 4, alpha: 4) => /rank 2 \(declared 4\)/,
      adapter(alpha: 8) => /lora_alpha 4.0 \(declared 8.0\)/,
      adapter(on: %w[head other]) => /target_modules/
    }.each do |other, message|
      start = params(a_data: [9.0] * (other.rank * 2), b_data: [0.0] * other.rank, rank: other.rank)
      error = Torobi::Session.open(config_for(other), weights: { params: start }) do |s|
        assert_raises(Torobi::ConfigError) { s.import_adapter!(out, adapter: other) }
      end

      assert_match(message, error.message)
      assert_match(/another function/, error.message)
    end
  end

  def test_a_matrix_of_the_wrong_shape_is_refused_before_anything_is_written
    out = written
    a = adapter
    error = Torobi::Session.open(config_for(a, d_in: 3), weights: { params: {
      "m.head.weight" => { shape: [1, 3], data: [0.0, 0.0, 0.0] },
      "m.head.lora_A.weight" => { shape: [2, 3], data: [9.0] * 6 },
      "m.head.lora_B.weight" => { shape: [1, 2], data: [7.0, 7.0] }
    } }) do |s|
      e = assert_raises(Torobi::ConfigError) { s.import_adapter!(out, adapter: a) }

      assert_equal [7.0, 7.0], s.fetch("m.head.lora_B.weight").to_a, "a refusal writes nothing"
      e
    end

    assert_match(/lora_A.*\[2, 2\].*\[2, 3\]/, error.message)
  end

  def test_a_matrix_the_file_lacks_or_the_run_lacks_is_named
    out = written
    a = adapter
    path = File.join(out, "adapter_model.safetensors")
    # The same file with lora_B renamed to a module this run does not have.
    header, body = split_safetensors(File.binread(path))
    header["base_model.model.elsewhere.lora_B.weight"] =
      header.delete("base_model.model.head.lora_B.weight")
    File.binwrite(path, join_safetensors(header, body))

    error = Torobi::Session.open(config_for(a), weights: { params: fresh }) do |s|
      assert_raises(Torobi::ConfigError) { s.import_adapter!(out, adapter: a) }
    end

    assert_match(/missing from the file: head.lora_B.weight/, error.message)
    assert_match(/not in this run: elsewhere.lora_B.weight/, error.message)
  end

  # PEFT's own: the older `.default.` in the name, and a file in bf16.
  def test_a_file_as_peft_writes_it_is_read
    out = File.join(@dir, "peft")
    FileUtils.mkdir_p(out)
    peft_config = {
      "peft_type" => "LORA", "r" => 2, "lora_alpha" => 4, "lora_dropout" => 0.05,
      "target_modules" => ["head"], "bias" => "none", "use_rslora" => false,
      "use_dora" => false, "fan_in_fan_out" => false, "modules_to_save" => nil,
      "rank_pattern" => {}, "alpha_pattern" => {}
    }
    File.write(File.join(out, "adapter_config.json"), JSON.generate(peft_config))
    bf16 = ->(values) { values.pack("f*").unpack("L<*").map { |bits| bits >> 16 }.pack("S<*") }
    a_bytes = bf16.call([1.0, 2.0, 0.0, 1.0])
    b_bytes = bf16.call([3.0, 1.0])
    size = a_bytes.bytesize
    header = {
      "base_model.model.head.lora_A.default.weight" =>
        { "dtype" => "BF16", "shape" => [2, 2], "data_offsets" => [0, size] },
      "base_model.model.head.lora_B.default.weight" =>
        { "dtype" => "BF16", "shape" => [1, 2], "data_offsets" => [size, size + b_bytes.bytesize] }
    }
    File.binwrite(File.join(out, "adapter_model.safetensors"),
                  join_safetensors(header, a_bytes + b_bytes))

    a = adapter
    Torobi::Session.open(config_for(a), weights: { params: fresh }) do |s|
      s.import_adapter!(out, adapter: a)

      assert_equal [1.0, 2.0, 0.0, 1.0], s.fetch("m.head.lora_A.weight").to_a
      assert_equal [3.0, 1.0], s.fetch("m.head.lora_B.weight").to_a
    end
  end

  def test_an_f16_value_is_widened_exactly
    assert_in_delta 1.5, Torobi::AdapterFile.half(0x3e00)
    assert_in_delta(-2.0, Torobi::AdapterFile.half(0xc000))
    assert_in_delta 6.1035e-05, Torobi::AdapterFile.half(0x0400), 1e-9
    assert_equal Float::INFINITY, Torobi::AdapterFile.half(0x7c00)
  end

  # Looks like a LoRA and is not: each is a refusal naming the key.
  def test_what_is_not_a_plain_lora_is_refused
    base = { "peft_type" => "LORA", "r" => 2, "lora_alpha" => 4, "target_modules" => ["head"] }
    {
      { "use_rslora" => true } => /use_rslora.*sqrt\(rank\)/,
      { "use_dora" => true } => /use_dora/,
      { "bias" => "all" } => /bias/,
      { "modules_to_save" => ["lm_head"] } => /modules_to_save/,
      { "trainable_token_indices" => [151_645] } => /trainable_token_indices/,
      { "peft_type" => "IA3" } => /only LORA/
    }.each do |change, message|
      error = assert_raises(Torobi::ConfigError) { Torobi::AdapterFile.new(base.merge(change), {}) }

      assert_match(message, error.message)
    end

    patterned = Torobi::AdapterFile.new(base.merge("rank_pattern" => { "head" => 4 }), {})

    assert_raises(Torobi::ConfigError) { patterned.lora }
    regex = Torobi::AdapterFile.new(base.merge("target_modules" => ".*_proj"), {})

    assert_raises(Torobi::ConfigError) { regex.lora }
  end

  def test_a_file_holding_more_than_the_matrices_is_refused
    base = { "peft_type" => "LORA", "r" => 2, "lora_alpha" => 4, "target_modules" => ["head"] }
    tensor = Torobi::TensorData.new([1], [0.0].pack("f"))
    error = assert_raises(Torobi::ConfigError) do
      Torobi::AdapterFile.new(base, { "base_model.model.embed.weight" => tensor })
    end

    assert_match(/not one of the low-rank matrices/, error.message)
  end

  private

  def split_safetensors(bytes)
    length = bytes.unpack1("Q<")
    [JSON.parse(bytes[8, length]), bytes[(8 + length)..]]
  end

  def join_safetensors(header, body)
    json = JSON.generate(header)
    [json.bytesize].pack("Q<") + json + body
  end
end
