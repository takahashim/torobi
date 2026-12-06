# frozen_string_literal: true

require_relative "test_helper"
require "tmpdir"
require "json"

# The promise of docs/plan.md section 11: a run stopped and resumed reaches
# the same place a continuous run would, and a checkpoint that does not
# belong is refused rather than absorbed.
class CheckpointTest < Minitest::Test
  STEPS = 12

  def setup
    skip "extension not compiled" unless defined?(Torobi::Session)
    @dir = Dir.mktmpdir("torobi-checkpoint")
  end

  def teardown
    FileUtils.remove_entry(@dir) if @dir && File.exist?(@dir)
  end

  def config
    model = Torobi.graph do |g|
      x = g.input :x, [nil, 2]
      y = g.input :y, [nil, 1]
      g.output :loss, g.mse(g.linear(x, 1, name: "l"), y)
    end
    Torobi::GraphConfig.new(models: { "m" => model })
  end

  def weights
    { params: { "m.l.weight" => { shape: [1, 2], data: [0.3, -0.4] },
                "m.l.bias" => { shape: [1], data: [0.1] } } }
  end

  # The same batches every time, so the only variable is the interruption.
  def batches(count = STEPS)
    rng = Random.new(11)
    Array.new(count) do
      rows = 6
      xs = Array.new(rows) { [rng.rand(-1.0..1.0), rng.rand(-1.0..1.0)] }
      ys = xs.map { |a, b| [(2 * a) - b + 0.5] }
      { x: { shape: [rows, 2], data: xs.flatten },
        y: { shape: [rows, 1], data: ys.flatten } }
    end
  end

  def state_of(session)
    session.parameter_paths.to_h { |path| [path, session.fetch(path).to_a] }
  end

  # The heart of it: with AdamW, whose moments and step count both matter,
  # stopping and resuming must reach exactly where not stopping would.
  def test_a_resumed_run_reaches_where_a_continuous_one_does
    optimizer = { kind: :adamw, lr: 0.05 }
    all = batches

    continuous = Torobi::Session.open(config, weights: weights, optimizer:) do |s|
      s.run(all)
      state_of(s)
    end

    resumed = Torobi::Session.open(config, weights: weights, optimizer:) do |s|
      s.run(all.first(5))
      s.checkpoint!(File.join(@dir, "half"))
      state_of(s)
    end

    assert_equal 5, Torobi::Session.open(config, weights: weights, optimizer:) { |s|
      s.restore(File.join(@dir, "half"))
      s.step
    }

    final = Torobi::Session.open(config, weights: weights, optimizer:) do |s|
      s.restore(File.join(@dir, "half"))
      s.run(all.drop(5))
      state_of(s)
    end

    refute_equal continuous, resumed, "the halfway state should differ from the end"
    continuous.each do |path, values|
      values.each_with_index do |value, i|
        assert_in_delta value, final.fetch(path)[i], 1e-6,
                        "#{path}[#{i}] after resuming"
      end
    end

    assert_equal STEPS, Torobi::Session.open(config, weights: weights, optimizer:) { |s|
      s.restore(File.join(@dir, "half"))
      s.run(all.drop(5))
      s.step
    }
  end

  # Without the optimizer's slots, a resumed AdamW run takes a different
  # first step. This is what makes the test above meaningful.
  def test_the_optimizer_state_is_what_makes_resuming_exact
    optimizer = { kind: :adamw, lr: 0.05 }
    all = batches(6)
    path = File.join(@dir, "half")

    Torobi::Session.open(config, weights: weights, optimizer:) do |s|
      s.run(all.first(3))
      s.checkpoint!(path)
    end
    with_state = Torobi::Session.open(config, weights: weights, optimizer:) do |s|
      s.restore(path)
      s.run(all.drop(3))
      state_of(s)
    end

    # A run given the checkpoint's parameters but not its optimizer state.
    parameters = JSON.parse(File.read(File.join(path, "manifest.json")))

    assert_equal 3, parameters.fetch("step")
    fresh_weights = { params: Torobi::Session.open(config, weights: weights, optimizer:) do |s|
      s.restore(path)
      s.parameter_paths.to_h { |p| [p, s.fetch(p)] }
    end }
    without_state = Torobi::Session.open(config, weights: fresh_weights, optimizer:) do |s|
      s.run(all.drop(3))
      state_of(s)
    end

    refute_in_delta with_state.fetch("m.l.weight")[0],
                    without_state.fetch("m.l.weight")[0], 1e-6,
                    "resuming without the moments should not land in the same place"
  end

  # A checkpoint is a run's record, not only its numbers (docs/plan.md
  # section 11.2). These are the parts that make it one.

  def test_a_checkpoint_carries_the_description_it_belongs_to
    written = Torobi::Session.open(config, weights: weights) do |s|
      s.run(batches(1))
      s.checkpoint!(File.join(@dir, "c"))
    end

    # Not only the digest: the GraphConfig itself, so the checkpoint can be
    # read by someone who does not have the run that wrote it.
    assert_equal config.canonical_json, written.graph_json
    assert_equal config.digest,
                 written.manifest.fetch("config_digest")
    assert_equal config.semantics_version,
                 written.manifest.fetch("semantics_version")
  end

  def test_a_checkpoint_inventories_shapes_and_dtypes
    written = Torobi::Session.open(config, weights: weights) do |s|
      s.run(batches(1))
      s.checkpoint!(File.join(@dir, "c"))
    end
    entries = written.manifest.fetch("parameters")

    assert_equal(%w[m.l.weight m.l.bias], entries.map { _1["path"] })
    assert_equal([[1, 2], [1]], entries.map { _1["shape"] })
    assert_equal(%w[f32 f32], entries.map { _1["dtype"] })
  end

  def test_a_checkpoint_records_where_in_the_data_the_run_was
    # Torobi is handed batches and never fetches them, so it cannot work
    # this out. It records what it is told and hands it back.
    written = Torobi::Session.open(config, weights: weights) do |s|
      s.run(batches(2))
      s.checkpoint!(File.join(@dir, "c"), at: { epoch: 3, batch: 1400,
                                                sampler: { kind: :shuffled, seed: 9 } })
    end

    assert_equal({ "epoch" => 3, "batch" => 1400,
                   "sampler" => { "kind" => "shuffled", "seed" => 9 } },
                 written.position)

    resumed = Torobi::Session.open(config, weights: weights) { |s| s.restore(written) }

    assert_equal 3, resumed.fetch("epoch")
    assert_equal 1400, resumed.fetch("batch")
  end

  def test_a_checkpoint_without_a_position_restores_to_nothing
    written = Torobi::Session.open(config, weights: weights) do |s|
      s.run(batches(1))
      s.checkpoint!(File.join(@dir, "c"))
    end

    assert_nil written.position
    assert_nil Torobi::Session.open(config, weights: weights) { |s| s.restore(written) }
  end

  # A position is arbitrary JSON the caller owns, so it may be nested and
  # may hold symbols; both are written as JSON and read back the same way.
  def test_a_position_keeps_its_nesting_and_writes_symbols_as_strings
    written = Torobi::Session.open(config, weights: weights) do |s|
      s.run(batches(1))
      s.checkpoint!(File.join(@dir, "c"), at: { epoch: 2, batches: [1, :two] })
    end

    assert_equal({ "epoch" => 2, "batches" => [1, "two"] }, written.position)
  end

  def test_a_checkpoint_records_the_runs_provenance
    dataset = { "name" => "spike", "digest" => "abc" }
    written = Torobi::Session.open(config, weights: weights, dataset:) do |s|
      s.run(batches(1))
      s.checkpoint!(File.join(@dir, "c"))
    end
    recorded = written.manifest.dig("run", "provenance")

    assert_equal config.digest, recorded.dig("config", "digest")
    assert_equal dataset, recorded.fetch("dataset")
    assert_equal RUBY_VERSION, recorded.dig("runtime", "ruby")
    refute_empty recorded.dig("runtime", "engine", "mlx")
    refute_empty recorded.dig("runtime", "engine", "mlx_c")
  end

  def test_a_manifest_reads_without_a_session_to_read_it_into
    written = Torobi::Session.open(config, weights: weights) do |s|
      s.run(batches(2))
      s.checkpoint!(File.join(@dir, "c"), at: { epoch: 1 })
    end

    assert_predicate written, :exist?
    refute_predicate Torobi::Checkpoint.new(File.join(@dir, "nowhere")), :exist?
    manifest = written.manifest

    assert_equal 2, manifest.fetch("step")
    # Rust's names for these, not Ruby's: the engine wrote them, and a
    # checkpoint should say what actually produced it. `std::env::consts`
    # spells Apple's arm64 "aarch64" and Darwin "macos".
    host_os = { "darwin" => "macos" }.fetch(Gem::Platform.local.os, Gem::Platform.local.os)
    host_arch = { "arm64" => "aarch64" }.fetch(Gem::Platform.local.cpu, Gem::Platform.local.cpu)

    assert_equal host_arch, manifest.dig("platform", "arch")
    assert_equal host_os, manifest.dig("platform", "os")
  end

  def test_a_graph_that_is_not_the_one_the_manifest_claims_is_refused
    written = Torobi::Session.open(config, weights: weights) do |s|
      s.run(batches(1))
      s.checkpoint!(File.join(@dir, "c"))
    end
    File.write(File.join(written.dir, "graph.json"), "{}")

    error = assert_raises(Torobi::StepError) do
      Torobi::Session.open(config, weights: weights) { |s| s.restore(written) }
    end
    assert_match(/not the description this manifest claims/, error.message)
  end

  def test_a_position_that_is_not_json_is_refused_before_anything_is_written
    Torobi::Session.open(config, weights: weights) do |s|
      s.run(batches(1))
      # An object JSON cannot represent: the refusal is the engine's, and
      # it happens before the directory exists.
      assert_raises(JSON::GeneratorError, Torobi::StepError) do
        s.checkpoint!(File.join(@dir, "c"), at: { at: Float::NAN })
      end
    end
    refute_predicate Torobi::Checkpoint.new(File.join(@dir, "c")), :exist?
  end

  def test_a_checkpoint_says_what_it_belongs_to
    Torobi::Session.open(config, weights: weights, optimizer: { kind: :adamw, lr: 0.05 }) do |s|
      s.run(batches(2))
      s.checkpoint!(File.join(@dir, "c"))
    end
    manifest = JSON.parse(File.read(File.join(@dir, "c", "manifest.json")))

    assert_equal 2, manifest.fetch("schema_version")
    assert_equal config.digest, manifest.fetch("config_digest")
    assert_equal 2, manifest.fetch("step")
    assert_equal 2, manifest.fetch("optimizer_steps")
    assert_equal "adamw", manifest.dig("optimizer", "kind")
    assert_equal(%w[m.l.weight m.l.bias], manifest.fetch("parameters").map { _1["path"] })
    assert_equal([[1, 2], [1]], manifest.fetch("parameters").map { _1["shape"] })
    assert(manifest.fetch("parameters").all? { _1["trained"] })
    refute_empty manifest.dig("build", "torobi_engine")

    assert_path_exists File.join(@dir, "c", "parameters.safetensors")
    assert_path_exists File.join(@dir, "c", "optimizer.safetensors")
  end

  # SGD has no slots, so it writes none; the checkpoint is still complete.
  # A run that trains some of its parameters (a LoRA run trains an adapter's few
  # megabytes of a model's gigabytes) need not write the rest at every checkpoint.
  def test_a_light_checkpoint_holds_what_is_trained_and_resumes_exactly
    optimizer = { kind: :adamw, lr: 0.05 }
    all = batches
    light = File.join(@dir, "light")
    open = lambda do |&block|
      Torobi::Session.open(config, weights: weights, optimizer:) do |s|
        s.freeze!("m.l.bias")
        block.call(s)
      end
    end

    continuous = open.call { |s| s.run(all).then { state_of(s) } }
    open.call { |s| s.run(all.first(5)).then { s.checkpoint!(light, light: true) } }
    final = open.call do |s|
      s.restore(light)
      s.run(all.drop(5))
      state_of(s)
    end

    saved = Torobi::Checkpoint.new(light).manifest["parameters"].to_h { |e| [e["path"], e["saved"]] }

    assert_equal({ "m.l.weight" => true, "m.l.bias" => false }, saved)
    continuous.each do |path, values|
      values.each_with_index do |v, i|
        assert_in_delta v, final.fetch(path)[i], 1e-6, "#{path}[#{i}]"
      end
    end
  end

  def test_a_light_checkpoint_is_refused_where_what_it_left_out_is_trained
    optimizer = { kind: :adamw, lr: 0.05 }
    light = File.join(@dir, "light")
    Torobi::Session.open(config, weights: weights, optimizer:) do |s|
      s.freeze!("m.l.bias")
      s.run(batches(2))
      s.checkpoint!(light, light: true)
    end

    Torobi::Session.open(config, weights: weights, optimizer:) do |s|
      assert_raises(Torobi::Error) { s.restore(light) }
      assert_equal 0, s.step, "nothing was restored"
    end
  end

  def test_an_optimizer_without_slots_writes_none
    Torobi::Session.open(config, weights: weights, optimizer: { kind: :sgd, lr: 0.1 }) do |s|
      s.run(batches(2))
      s.checkpoint!(File.join(@dir, "sgd"))
    end

    refute_path_exists File.join(@dir, "sgd", "optimizer.safetensors")

    Torobi::Session.open(config, weights: weights, optimizer: { kind: :sgd, lr: 0.1 }) do |s|
      s.restore(File.join(@dir, "sgd"))

      assert_equal 2, s.step
    end
  end

  def test_what_does_not_belong_is_refused
    path = File.join(@dir, "c")
    optimizer = { kind: :adamw, lr: 0.05 }
    Torobi::Session.open(config, weights: weights, optimizer:) do |s|
      s.run(batches(2))
      s.checkpoint!(path)
    end

    # Another description.
    other = Torobi::GraphConfig.new(models: { "m" => Torobi.graph do |g|
      x = g.input :x, [nil, 2]
      y = g.input :y, [nil, 1]
      g.output :loss, g.mse(g.linear(x, 1, name: "different"), y)
    end })
    other_weights = { params: { "m.different.weight" => { shape: [1, 2], data: [0.0, 0.0] },
                                "m.different.bias" => { shape: [1], data: [0.0] } } }
    e = assert_raises(Torobi::StepError) do
      Torobi::Session.open(other, weights: other_weights, optimizer:) { |s| s.restore(path) }
    end
    assert_match(/belongs to another graph/, e.message)

    # Another optimizer.
    e = assert_raises(Torobi::StepError) do
      Torobi::Session.open(config, weights: weights, optimizer: { kind: :sgd, lr: 0.05 }) do |s|
        s.restore(path)
      end
    end
    assert_match(/different optimizer/, e.message)

    # Nothing there at all.
    e = assert_raises(Torobi::StepError) do
      Torobi::Session.open(config, weights: weights, optimizer:) { |s| s.restore(File.join(@dir, "nope")) }
    end
    assert_match(/manifest.json/, e.message)
  end

  # Written to one side and renamed, so an interrupted write cannot be
  # mistaken for a checkpoint.
  def test_writing_is_atomic
    path = File.join(@dir, "c")
    Torobi::Session.open(config, weights: weights, optimizer: { kind: :adamw, lr: 0.05 }) do |s|
      s.run(batches(2))
      s.checkpoint!(path)

      refute_path_exists "#{path}.writing", "the staging directory should be gone"

      # Writing again over a complete checkpoint replaces it wholesale.
      s.run(batches(2))
      s.checkpoint!(path)

      assert_equal 4, JSON.parse(File.read(File.join(path, "manifest.json"))).fetch("step")
    end
  end
end
