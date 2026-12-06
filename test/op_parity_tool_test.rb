# frozen_string_literal: true

require_relative "test_helper"
require_relative "../tools/op_parity"

# tools/op_parity.rb tags a Llama graph by subclassing its description and
# wrapping the vocabulary methods the description calls. That leans on
# the description's shape without restating it, so a change to
# `Models::Llama` can move or drop a tag silently; this says which tags a
# layer has, and that tagging changes nothing the model computes.
class OpParityToolTest < Minitest::Test
  SEQ = 5
  ROWS = [[3, 8, 5, 9, 2], [4, 6, 1]].freeze

  def config
    @config ||= Torobi::Models::Llama.from_hash(
      "vocab_size" => 11, "hidden_size" => 8, "intermediate_size" => 16,
      "num_hidden_layers" => 2, "num_attention_heads" => 4,
      "num_key_value_heads" => 2, "rms_norm_eps" => 1e-6, "rope_theta" => 10_000.0,
      "tie_word_embeddings" => true, "eos_token_id" => 10
    )
  end

  def build = Torobi::Models::Build.new(seq: SEQ, rows: ROWS.size, dtype: :f32)

  def tagged
    @tagged ||= begin
      described = nil
      graph = Torobi.graph do |g|
        described = Tagged.new(g, config, build)
        described.causal_lm(nil)
      end
      [graph, described.tags]
    end
  end

  # The Hugging Face module paths, so the PyTorch side can hook each by
  # name; `:in` is a module's input.
  def test_each_layer_is_tagged_where_its_module_paths_are
    per_layer = %w[:in .input_layernorm .self_attn.q_proj .self_attn.k_proj .self_attn.v_proj
                   .self_attn.o_proj:in .self_attn.o_proj .post_attention_layernorm
                   .mlp.gate_proj .mlp.up_proj .mlp.down_proj:in .mlp.down_proj]
    want = (0...2).flat_map { |i| per_layer.map { |t| "model.layers.#{i}#{t}" } }
    want += %w[model.norm lm_head]

    assert_equal want, tagged.last.map(&:first)
    assert_equal [ROWS.size, SEQ, 11], tagged.last.to_h.fetch("lm_head")
  end

  # A tag adds a field of zeros: the logits are the untagged model's, bit
  # for bit.
  def test_tagging_leaves_the_logits_as_they_were
    plain = Torobi::Models::Llama.causal_lm(config, seq: SEQ, rows: ROWS.size)
    graph, tags = tagged
    batch = Torobi::Models::Llama.batch(config, ROWS, seq: SEQ)
    weights = random_weights(Torobi::GraphConfig.new(models: { m: plain }, train: []))
    zeros = tags.to_h do |path, shape|
      [:"probe:#{path}", Torobi::TensorData.from_a(shape, Array.new(shape.inject(:*), 0.0))]
    end
    logits = [[plain, batch], [graph, batch.merge(zeros)]].map do |built, fields|
      Torobi::Session.open(Torobi::GraphConfig.new(models: { m: built }, train: []),
                           weights:) do |s|
        s.forward(fields)["m.logits"].to_a
      end
    end

    assert_equal logits.first, logits.last
  end

  def random_weights(config)
    rng = Random.new(23)
    params = config.parameters.to_h do |parameter|
      shape = parameter.spec.shape
      [parameter.qualified_path,
       { shape:, data: Array.new(shape.reduce(1, :*)) { rng.rand(-0.4..0.4) } }]
    end
    { params: }
  end
end
