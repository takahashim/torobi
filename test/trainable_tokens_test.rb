# frozen_string_literal: true

require_relative "test_helper"
require "json"

# Rows of the embedding table (and of the output layer) that an adapter trains
# (`Torobi::LoRA.new(tokens:)`, PEFT's `trainable_token_indices`).
#
# What is claimed is one thing: **a model with a row's difference added is the model with that
# row replaced.** So each test builds the second model by writing the rows into the file and
# reading the file with no adapter at all.
class TrainableTokensTest < Minitest::Test
  SEQ = 6
  DIM = 8
  VOCAB = 20
  TOKENS = [3, 7].freeze

  def setup
    skip "extension not compiled" unless defined?(Torobi::Session)
    @dir = Dir.mktmpdir("torobi-tokens")
  end

  def teardown
    FileUtils.remove_entry(@dir) if @dir && File.exist?(@dir)
  end

  def config(tied: true)
    Torobi::Models::Llama.from_hash(
      "vocab_size" => VOCAB, "hidden_size" => DIM, "intermediate_size" => 16,
      "num_hidden_layers" => 2, "num_attention_heads" => 4, "num_key_value_heads" => 2,
      "rms_norm_eps" => 1e-6, "rope_theta" => 10_000.0, "tie_word_embeddings" => tied,
      "eos_token_id" => 19
    )
  end

  def adapter(tokens: TOKENS) = Torobi::LoRA.new(rank: 2, alpha: 4, on: %w[q_proj v_proj], tokens:)

  def graph(tied:, with: nil)
    Torobi::Models::Llama.causal_lm(config(tied:), seq: SEQ, adapter: with)
  end

  def run_config(graph) = Torobi::GraphConfig.new(models: { m: graph }, train: [])

  # Rows with the tokens in them, in different places.
  ROWS = [[3, 1, 7, 2, 3, 9], [7, 7, 4, 3, 5, 6]].freeze

  def batch(with: nil)
    Torobi::Models::Llama.batch(config, ROWS, seq: SEQ, adapter: with)
  end

  # The base model's own weights, as a file, and what is in it, by name.
  def base_tensors(tied)
    @base_tensors ||= {}
    @base_tensors[tied] ||= begin
      rng = Random.new(11)
      graph(tied:).parameters.to_h do |spec|
        [spec.path, { shape: spec.shape,
                      data: Array.new(spec.shape.reduce(1, :*)) { rng.rand(-0.4..0.4) } }]
      end
    end
  end

  def write(name, tensors)
    path = File.join(@dir, name)
    offset = 0
    header = tensors.to_h do |tensor_name, t|
      bytes = t[:data].size * 4
      entry = { "dtype" => "F32", "shape" => t[:shape], "data_offsets" => [offset, offset + bytes] }
      offset += bytes
      [tensor_name, entry]
    end
    json = JSON.generate(header)
    json += " " * ((8 - (json.bytesize % 8)) % 8)
    File.binwrite(path, [json.bytesize].pack("Q<") + json + tensors.values.map { |t|
      t[:data].pack("e*")
    }.join)
    path
  end

  # Differences for the trained rows, the same each time.
  def deltas(count = TOKENS.size)
    rng = Random.new(5)
    Array.new(count) { Array.new(DIM) { rng.rand(-0.5..0.5) } }
  end

  # `tensors` with the rows of `name`'s table replaced by what they are plus the differences.
  def with_rows_replaced(tensors, name, differences)
    table = tensors.fetch(name)
    data = table[:data].dup
    TOKENS.each_with_index do |token, i|
      DIM.times { |j| data[(token * DIM) + j] += differences[i][j] }
    end
    tensors.merge(name => table.merge(data:))
  end

  def logits_with_tokens(tied, &)
    built = adapter
    config = run_config(graph(tied:, with: built))
    Torobi::Session.open(config, pretrained: { m: write("base.safetensors", base_tensors(tied)) },
                                 fresh: built.fresh(config)) do |s|
      yield s if block_given?
      s.forward(batch(with: built))["m.logits"].to_a
    end
  end

  def logits_of(tensors, tied)
    Torobi::Session.open(run_config(graph(tied:)),
                         pretrained: { m: write("replaced.safetensors", tensors) }) do |s|
      s.forward(batch)["m.logits"].to_a
    end
  end

  def assert_close(want, got, tolerance, message = nil)
    worst = want.zip(got).map { |a, b| (a - b).abs }.max

    assert_operator worst, :<, tolerance, "#{message}: logits differ by #{worst}"
  end

  # --- the claim ---

  def test_a_model_with_no_difference_is_the_model
    plain = Torobi::Session.open(run_config(graph(tied: true)),
                                 pretrained: { m: write("b.safetensors",
                                                        base_tensors(true)) }) do |s|
      s.forward(batch)["m.logits"].to_a
    end

    assert_equal plain, logits_with_tokens(true), "a difference of zero adds exactly nothing"
  end

  def test_tied_a_difference_is_the_row_replaced_in_the_one_table
    differences = deltas
    replaced = with_rows_replaced(base_tensors(true), "model.embed_tokens.weight", differences)
    got = logits_with_tokens(true) do |s|
      s.put("m.model.embed_tokens.trainable_tokens_delta",
            { shape: [TOKENS.size, DIM], data: differences.flatten })
    end

    assert_close logits_of(replaced, true), got, 1e-5, "the input rows and the output columns"
  end

  def test_untied_the_embedding_and_the_output_layer_are_trained_on_their_own
    embedding = deltas
    output = deltas(TOKENS.size).map { |row| row.map { |v| v * -0.7 } }
    replaced = with_rows_replaced(base_tensors(false), "model.embed_tokens.weight", embedding)
    replaced = with_rows_replaced(replaced, "lm_head.weight", output)
    got = logits_with_tokens(false) do |s|
      s.put("m.model.embed_tokens.trainable_tokens_delta",
            { shape: [TOKENS.size, DIM], data: embedding.flatten })
      s.put("m.lm_head.trainable_tokens_delta", { shape: [TOKENS.size, DIM], data: output.flatten })
    end

    assert_close logits_of(replaced, false), got, 1e-5, "two tables, two sets of rows"
  end

  # --- what trains ---

  def test_what_is_trained_is_the_adapter_and_the_rows_and_not_the_tables
    built = adapter
    config = run_config(graph(tied: true, with: built))
    trainable = graph(tied: true, with: built).parameters.select(&:trainable).map(&:path)

    assert_includes trainable, "model.embed_tokens.trainable_tokens_delta"
    refute_includes trainable, "model.embed_tokens.weight"
    assert_includes built.fresh(config), "m.model.embed_tokens.trainable_tokens_delta"
    assert_equal 8 + 1, trainable.size, "A and B of q and v in two layers, and the rows"
  end

  def test_training_moves_the_rows_toward_what_is_asked_and_leaves_the_table
    built = adapter(tokens: [7])
    graph = graph(tied: true, with: built)
    run = Torobi::GraphConfig.new(
      models: { m: graph },
      objective: Torobi.objective(m: graph) do |g|
        at = g.cross_entropy(g.from_model(:m, :logits),
                             g.from_batch(:targets, [nil, SEQ], dtype: :i32))
        g.output :loss, g.mean(at)
      end
    )
    # every position is to say token 7: the only way to move toward that is the row of 7
    # (and the adapter, which this does not stop from helping)
    targets = Torobi::TensorData.from_a([ROWS.size, SEQ], Array.new(ROWS.size * SEQ, 7),
                                        dtype: :i32)
    fields = batch(with: built).merge(targets:)

    Torobi::Session.open(run, pretrained: { m: write("b.safetensors", base_tensors(true)) },
                              fresh: built.fresh(run), optimizer: { kind: :adamw, lr: 0.05 }) do |s|
      table = s.fetch("m.model.embed_tokens.weight").to_a
      before = s.evaluate(fields)
      s.repeat(fields, steps: 30)

      assert_operator s.evaluate(fields), :<, before
      refute_equal Array.new(DIM, 0.0), s.fetch("m.model.embed_tokens.trainable_tokens_delta").to_a
      assert_equal table, s.fetch("m.model.embed_tokens.weight").to_a, "the table did not move"
    end
  end

  def test_a_token_is_an_id
    assert_raises(Torobi::ConfigError) { Torobi::LoRA.new(rank: 2, on: "q_proj", tokens: [-1]) }
    assert_equal [3], Torobi::LoRA.new(rank: 2, on: "q_proj", tokens: [3, 3]).tokens
    refute_predicate Torobi::LoRA.new(rank: 2, on: "q_proj"), :tokens?
  end

  # --- what is written ---

  def open_with_rows(tied, differences, &)
    built = adapter
    config = run_config(graph(tied:, with: built))
    Torobi::Session.open(config, pretrained: { m: write("base.safetensors", base_tensors(tied)) },
                                 fresh: built.fresh(config)) do |s|
      s.put("m.model.embed_tokens.trainable_tokens_delta",
            { shape: [TOKENS.size, DIM], data: differences.flatten })
      yield s, built
    end
  end

  def read_safetensors(path)
    File.open(path, "rb") do |io|
      header = JSON.parse(io.read(io.read(8).unpack1("Q<")))
      base = io.pos
      header.except("__metadata__").to_h do |name, e|
        a, b = e["data_offsets"]
        io.seek(base + a)
        [name, { shape: e["shape"], data: io.read(b - a).unpack("e*") }]
      end
    end
  end

  # PEFT's `trainable_tokens_delta` holds the rows themselves, started from the table's: so
  # what is written is the table's rows with the difference added.
  def test_the_adapter_file_holds_the_rows_as_peft_does
    differences = deltas
    out = File.join(@dir, "adapter")
    open_with_rows(true, differences) do |s, built|
      s.export_adapter!(out, adapter: built, base: "x/y")
    end
    file = read_safetensors(File.join(out, "adapter_model.safetensors"))
    key = "base_model.model.model.embed_tokens.token_adapter.trainable_tokens_delta"

    assert_includes file.keys, key
    assert_equal [TOKENS.size, DIM], file[key][:shape]
    table = base_tensors(true).fetch("model.embed_tokens.weight")[:data]
    want = TOKENS.each_with_index.flat_map do |t, i|
      Array.new(DIM) do |j|
        table[(t * DIM) + j] + differences[i][j]
      end
    end

    assert_equal want.size, file[key][:data].size
    want.zip(file[key][:data]).each { |a, b| assert_in_delta a, b, 1e-6 }
    assert_equal 8, file.keys.count { |k| k.include?("lora_") }, "the matrices are still there"
    assert_equal TOKENS,
                 JSON.parse(File.read(File.join(out,
                                                "adapter_config.json")))["trainable_token_indices"]
  end

  def test_an_untied_model_writes_the_rows_of_both_tables_and_names_both_in_the_config
    built = adapter
    config = run_config(graph(tied: false, with: built))
    out = File.join(@dir, "adapter")
    Torobi::Session.open(config, pretrained: { m: write("base.safetensors", base_tensors(false)) },
                                 fresh: built.fresh(config)) do |s|
      s.export_adapter!(out, adapter: built)
    end
    file = read_safetensors(File.join(out, "adapter_model.safetensors"))
    named = JSON.parse(File.read(File.join(out, "adapter_config.json")))["trainable_token_indices"]

    assert_equal({ "model.embed_tokens" => TOKENS, "lm_head" => TOKENS }, named)
    assert_includes file.keys,
                    "base_model.model.model.embed_tokens.token_adapter.trainable_tokens_delta"
    assert_includes file.keys, "base_model.model.lm_head.token_adapter.trainable_tokens_delta"
  end

  def test_an_adapter_with_no_rows_writes_no_such_key
    out = File.join(@dir, "adapter")
    plain = Torobi::LoRA.new(rank: 2, alpha: 4, on: %w[q_proj v_proj])
    run = run_config(graph(tied: true, with: plain))
    Torobi::Session.open(run, pretrained: { m: write("b.safetensors", base_tensors(true)) },
                              fresh: plain.fresh(run)) do |s|
      s.export_adapter!(out,
                        adapter: plain)
    end

    refute JSON.parse(File.read(File.join(out,
                                          "adapter_config.json"))).key?("trainable_token_indices")
  end

  # The other half of the claim: merged, the model needs no adapter. Its rows are the table's
  # plus the difference, and read with no adapter it answers as the model with rows did.
  def test_a_merged_model_is_the_table_with_the_rows_in_it
    differences = deltas
    out = File.join(@dir, "merged")
    with_rows = nil
    open_with_rows(true, differences) do |s, built|
      with_rows = s.forward(batch(with: built))["m.logits"].to_a
      table = s.fetch("m.model.embed_tokens.weight").to_a
      s.export_model!(out, merge: built, pooling: :mean, pooling_dim: DIM)

      assert_equal table, s.fetch("m.model.embed_tokens.weight").to_a,
                   "the run goes on with its table as it was"
      assert_equal with_rows, s.forward(batch(with: built))["m.logits"].to_a
    end
    written = read_safetensors(File.join(out, "model.safetensors"))

    assert_equal(false, written.keys.any? do |k|
      k.include?("trainable_tokens") || k.include?("lora_")
    end)
    plain = Torobi::Session.open(run_config(graph(tied: true)), pretrained: { m: out }) do |s|
      s.forward(batch)["m.logits"].to_a
    end

    assert_close with_rows, plain, 1e-5, "the merged model against the model with rows"
  end

  def test_merging_a_model_with_rows_needs_the_adapter_and_not_a_scale
    open_with_rows(true, deltas) do |s, _|
      error = assert_raises(Torobi::ConfigError) do
        s.export_model!(File.join(@dir, "x"), merge: 2.0, pooling: :mean, pooling_dim: DIM)
      end

      assert_match(/needs the adapter/, error.message)
    end
  end
end
