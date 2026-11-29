# frozen_string_literal: true

require "json"
require "fileutils"

module Torobi
  # What a trained model needs around its weights to be a model somebody
  # else can load (docs/plan.md section 14).
  #
  # The engine writes `model.safetensors`. A sentence-transformers
  # checkpoint is that file plus a tokenizer, the transformer's config, and
  # three small descriptions of how the pieces fit. Without the tokenizer
  # there is nothing to turn text into ids, so a directory holding only
  # weights and metadata does not load at all, however correct the
  # metadata is.
  #
  # **So the source model is copied rather than reinvented.** Fine-tuning
  # starts from a published checkpoint, and everything except the weights
  # is still true of the result: the tokenizer, the vocabulary, the
  # sequence length, and how the pooling was configured. Writing those from
  # scratch means writing what this code happens to know, and what it
  # happens to know is not everything: ruri-v3's pooling config carries
  # `include_prompt`, which decides whether the task prefix is inside the
  # average that becomes the vector.
  #
  #   Export.new("out/ruri-ft", from: "ruri-v3-130m", pooling: :mean).publish
  #
  # One export is one directory the engine has already written its weights
  # into, and one source to carry from. Held as that, so each step below
  # asks the export rather than being handed its pieces.
  class Export
    # The files a sentence-transformers model is made of, apart from its
    # weights. Named rather than "everything in the directory": a source
    # may also hold `pytorch_model.bin`, which is the same weights before
    # training and must not travel with the new ones, and a README that
    # describes a model this is no longer.
    CARRIED = %w[
      config.json
      sentence_bert_config.json
      config_sentence_transformers.json
      modules.json
      tokenizer.json
      tokenizer_config.json
      tokenizer.model
      special_tokens_map.json
      vocab.txt
      vocab.json
      merges.txt
      spiece.model
      added_tokens.json
      generation_config.json
      chat_template.jinja
      chat_template.json
    ].freeze

    # Where the pooling module's own configuration lives.
    POOLING = File.join("1_Pooling", "config.json").freeze

    # What the engine writes the weights as (`state.rs`). Named here
    # because everything in this file is about what sits beside them.
    WEIGHTS = "model.safetensors"

    # How the pooled vector is made, when the caller says: `mode` (:cls or
    # :mean) and `dim`, the width it pools. Either may be left out, and
    # then what the source said stands.
    class Pooling < Data.define(:mode, :dim)
      MODES = { cls: "pooling_mode_cls_token", mean: "pooling_mode_mean_tokens" }.freeze

      # A config nobody carried starts from every mode off.
      BLANK = {
        "pooling_mode_cls_token" => false,
        "pooling_mode_mean_tokens" => false,
        "pooling_mode_max_tokens" => false,
        "pooling_mode_mean_sqrt_len_tokens" => false,
        "pooling_mode_weightedmean_tokens" => false,
        "pooling_mode_lasttoken" => false
      }.freeze

      def initialize(mode: nil, dim: nil)
        if mode && !MODES.key?(mode)
          raise ArgumentError, "pooling must be one of #{MODES.keys.inspect}, got #{mode.inspect}"
        end

        super
      end

      # Whether the caller said anything about pooling at all.
      def given? = !(mode.nil? && dim.nil?)

      # The pooling module's configuration, starting from whatever was
      # carried so that keys this does not know about survive.
      #
      # `include_prompt` is the one that matters and the one most easily
      # lost: it says whether the task prefix is part of the average, which
      # is a property of how the source model was trained rather than a
      # choice being made here.
      def config(carried)
        config = (carried || BLANK).dup
        config["word_embedding_dimension"] = dim if dim
        unless config["word_embedding_dimension"]
          raise ArgumentError, "pooling_dim: is required when nothing carries one"
        end

        if mode
          MODES.each_value { |flag| config[flag] = false }
          config[MODES.fetch(mode)] = true
        end
        config
      end
    end

    # The one model this run holds, or a refusal when it holds several.
    def self.sole_model(paths)
      names = paths.map { |path| path.split(".").first }.uniq
      return names.first if names.size == 1

      raise ArgumentError, "model: is required (this run has #{names.inspect})"
    end

    # LoRA leaves the weight alone and trains a pair of small matrices
    # next to it, so an adapted run holds the base weights it started
    # with and never moved. Exporting writes every parameter, which would
    # be those weights plus `lora_A` and `lora_B` tensors nothing else
    # knows: **a directory that looks trained and is not.** What makes one
    # is merging (`export_model!(dir, merge: adapter)`, which folds
    # `scale * BA` into each weight and drops the matrices) or writing the
    # adapter by itself (`export_adapter!`). Asked for neither, this
    # refuses rather than writes something misleading.
    #
    # Before the weights are written, so a refusal leaves the directory
    # as it was.
    def self.refuse_adapted!(model, paths)
      adapted = paths.select do |path|
        path.start_with?("#{model}.") && LoRA.adapted?(path)
      end
      return if adapted.empty?

      raise ConfigError,
            "#{model.inspect} was trained through an adapter (#{adapted.size} " \
            "parameters like #{adapted.first.inspect}), and its base weights have " \
            "not moved. Writing them would be a model that looks trained and is " \
            "not. Say merge: with the adapter to fold it into the weights, or " \
            "write the adapter alone with export_adapter!."
    end

    # The rows an adapter trains, where a session holds them: `[module, delta, table]` for each,
    # as session paths ("m.model.embed_tokens", "m.model.embed_tokens.trainable_tokens_delta",
    # "m.model.embed_tokens.weight").
    def self.token_rows(paths, model)
      suffix = ".#{LoRA.rows_name}"
      paths.select { |path| path.start_with?("#{model}.") && path.end_with?(suffix) }.map do |delta|
        owner = delta.delete_suffix(suffix)
        [owner.delete_prefix("#{model}."), delta, "#{owner}.weight"]
      end
    end

    # The rows of `table` (a TensorData of [vocab, dim]) that are `tokens`, as arrays of floats.
    def self.rows_of(table, tokens)
      dim = table.shape.last
      tokens.map do |token|
        offset = token * dim * 4
        if offset + (dim * 4) > table.bytes.bytesize
          raise ConfigError, "token #{token} is not in a table of #{table.shape.first} rows"
        end

        table.bytes.byteslice(offset, dim * 4).unpack("e*")
      end
    end

    # `table` with its `tokens` rows made what they are plus `delta`'s rows.
    def self.with_rows_added(table, tokens, delta)
      dim = table.shape.last
      bytes = table.bytes.dup
      rows_of(table, tokens).each_with_index do |row, i|
        added = delta.bytes.byteslice(i * dim * 4, dim * 4).unpack("e*")
        bytes[tokens[i] * dim * 4, dim * 4] = row.zip(added).map { |a, b| a + b }.pack("e*")
      end
      TensorData.new(table.shape, bytes)
    end

    # The rows as PEFT saves them (`token_adapter.trainable_tokens_delta`): the rows themselves,
    # as they are after training. Added to the file the engine wrote beside the matrices.
    def self.add_token_rows_to_adapter(dir, rows)
      path = File.join(dir, "adapter_model.safetensors")
      tensors = read_safetensors(path)
      rows.each do |name, shape, values|
        tensors["base_model.model.#{name}.token_adapter.#{LoRA.rows_name}"] =
          [shape, values.pack("e*")]
      end
      write_safetensors(path, tensors)
    end

    # Float32 tensors only, which is what the engine writes and what is written back:
    # `{ name => [shape, bytes] }`.
    def self.read_safetensors(path)
      File.open(path, "rb") do |io|
        header = JSON.parse(io.read(io.read(8).unpack1("Q<")))
        base = io.pos
        header.except("__metadata__").to_h do |name, entry|
          unless entry["dtype"] == "F32"
            raise ConfigError,
                  "#{path}: #{name} is #{entry["dtype"]}; an adapter the engine writes is F32"
          end

          from, to = entry["data_offsets"]
          io.seek(base + from)
          [name, [entry["shape"], io.read(to - from)]]
        end
      end
    end

    def self.write_safetensors(path, tensors)
      offset = 0
      header = tensors.to_h do |name, (shape, bytes)|
        entry = { "dtype" => "F32", "shape" => shape,
                  "data_offsets" => [offset, offset + bytes.bytesize] }
        offset += bytes.bytesize
        [name, entry]
      end
      # (as PEFT writes it: the format named, which `safetensors` loaders for PyTorch read)
      header = { "__metadata__" => { "format" => "pt" } }.merge(header)
      json = JSON.generate(header)
      json += " " * ((8 - (json.bytesize % 8)) % 8)
      File.binwrite(path, [json.bytesize].pack("Q<") + json + tensors.values.map(&:last).join)
    end

    # That the adapter a run declared is the one a file holds: the rank,
    # the alpha (which is the scale), and the linears. The graph has them
    # built in, so a file that differs would be read as the wrong function.
    def self.check_same_adapter!(declared, saved, dir)
      differences = []
      unless saved.rank == declared.rank
        differences << "rank #{saved.rank} (declared #{declared.rank})"
      end
      unless saved.alpha == declared.alpha
        differences << "lora_alpha #{saved.alpha} (declared #{declared.alpha})"
      end
      unless saved.on.sort == declared.on.sort
        differences << "target_modules #{saved.on.sort.inspect} " \
                       "(declared #{declared.on.sort.inspect})"
      end
      unless saved.tokens.sort == declared.tokens.sort
        differences << "trainable_token_indices #{saved.tokens.sort.inspect} " \
                       "(declared #{declared.tokens.sort.inspect})"
      end
      return if differences.empty?

      raise ConfigError,
            "the adapter in #{dir} is not the one this run declared: #{differences.join(", ")}. " \
            "The scale alpha / rank is part of the graph, so it would load as another function."
    end

    # That the matrices a file holds are exactly the ones a run declared.
    def self.check_same_matrices!(declared, saved, dir)
      missing = declared - saved
      extra = saved - declared
      return if missing.empty? && extra.empty?

      said = []
      unless missing.empty?
        said << "missing from the file: #{missing.first(3).join(", ")}#{" ..." if missing.size > 3}"
      end
      unless extra.empty?
        said << "not in this run: #{extra.first(3).join(", ")}#{" ..." if extra.size > 3}"
      end
      raise ConfigError, "the matrices in #{dir} are not this run's (#{said.join("; ")})"
    end

    # What an adapter is multiplied by before it is added: a `LoRA`'s own
    # scale, or a number for whoever has only that.
    # How a model's weights are stored: f32 (what the engine computes in), or bf16 or f16, which
    # is half the size and what a published checkpoint usually is.
    def self.dtype_named(dtype)
      name = dtype.to_s
      return name if %w[f32 bf16 f16].include?(name)

      raise ConfigError, "a model is exported as :f32, :bf16 or :f16, got #{dtype.inspect}"
    end

    def self.scale_of(merge)
      return merge.scale if merge.respond_to?(:scale)
      return Float(merge) if merge.is_a?(Numeric)

      raise ArgumentError,
            "merge: is the adapter (a Torobi::LoRA) or its scale, got #{merge.inspect}"
    end

    # The `adapter_config.json` PEFT reads beside `adapter_model.safetensors`
    # (docs/qlora.md section 3.6): a `LoraConfig`, as PEFT writes one, with
    # what the graph said. `r` and `lora_alpha` are the adapter's; the
    # `target_modules` are the last segments it was built `on:`, which is
    # how PEFT names them too. `base:` is the published model the adapter
    # was trained on (`base_model_name_or_path`), and `task_type:` is
    # PEFT's word for what the model does ("CAUSAL_LM" for a decoder).
    # Both may be left out; PEFT then has to be told at load time.
    #
    # What is not here is as deliberate: no bias (the adapter trains
    # none), plain initialization, and the matrices' own dtype left to the
    # file. The dropout is the adapter's own, as PEFT's `lora_dropout`.
    def self.adapter_config(adapter, base: nil, task_type: nil, token_modules: nil)
      unless adapter.is_a?(LoRA)
        raise ArgumentError, "adapter: is a Torobi::LoRA, got #{adapter.inspect}"
      end

      config = {
        "peft_type" => "LORA",
        "task_type" => task_type&.to_s,
        "base_model_name_or_path" => base&.to_s,
        "r" => adapter.rank,
        "lora_alpha" => adapter.alpha,
        "lora_dropout" => adapter.dropout,
        "target_modules" => adapter.on.to_a,
        "bias" => "none",
        "fan_in_fan_out" => false,
        "init_lora_weights" => true,
        "inference_mode" => true,
        "use_rslora" => false,
        "use_dora" => false,
        "rank_pattern" => {},
        "alpha_pattern" => {},
        "modules_to_save" => nil,
        "layers_to_transform" => nil,
        "layers_pattern" => nil,
        "revision" => nil
      }
      return config unless adapter.tokens?

      # PEFT's `trainable_token_indices`: the ids alone say them for the embedding table (and an
      # output layer tied to it), and a hash of module name to ids when the output layer has rows
      # of its own.
      config["trainable_token_indices"] =
        if token_modules && token_modules.size > 1
          token_modules.to_h do |m|
            [m, adapter.tokens]
          end
        else
          adapter.tokens
        end
      config
    end

    # Writes that config into `dir`, beside what the engine wrote, and
    # returns its path.
    def self.write_adapter_config(dir, adapter, base: nil, task_type: nil, token_modules: nil)
      config = adapter_config(adapter, base:, task_type:, token_modules:)
      FileUtils.mkdir_p(dir)
      path = File.join(dir, "adapter_config.json")
      File.write(path, "#{JSON.pretty_generate(config)}\n")
      path
    end

    def initialize(dir, from: nil, pooling: nil, pooling_dim: nil)
      @dir = dir.to_s
      @from = from&.to_s
      @pooling = Pooling.new(mode: pooling, dim: pooling_dim)
    end

    attr_reader :dir, :from, :pooling

    # Everything that goes beside the weights, in the order it has to
    # happen. Returns what was carried from the source.
    #
    # **The order is why this is one call rather than three.** The widths
    # have to be read before anything is written, because what they
    # answer is whether the descriptions about to be written are about
    # these weights; and carrying has to happen before the metadata,
    # which starts from whatever pooling config the source had so that
    # keys this code knows nothing about survive.
    def publish
      seen = widths
      carried = carry
      write_metadata(seen)
      carried
    end

    private

    def path(name) = File.join(@dir, name)

    # Copies what the source holds beside the weights, and returns the
    # names copied. No source copies nothing, which is what a model
    # trained from nothing has to do.
    def carry
      return [] unless @from
      raise ArgumentError, "from: #{@from.inspect} is not a directory" unless File.directory?(@from)

      copied = CARRIED.select { |name| File.file?(File.join(@from, name)) }
      copied.each { |name| FileUtils.cp(File.join(@from, name), path(name)) }
      if File.file?(File.join(@from, POOLING))
        FileUtils.mkdir_p(File.dirname(path(POOLING)))
        FileUtils.cp(File.join(@from, POOLING), path(POOLING))
        copied << POOLING
      end
      copied
    end

    # The pooling configuration already in the directory, or nil.
    def carried_pooling
      JSON.parse(File.read(path(POOLING)))
    rescue SystemCallError, JSON::ParserError
      nil
    end

    # Writes the descriptions that are not carried, and overrides the
    # pooling when the caller asks for one.
    #
    # Everything is built and checked before anything is written. What is
    # already there was carried from the source and is the source's to be
    # right about; what this writes is this code's, and it should not write
    # something it can see is wrong.
    def write_metadata(widths)
      carried = carried_pooling
      # Before the pooling config, which refuses a missing dimension: a
      # source that belongs to another model is worth saying so about,
      # rather than reporting whatever else is wrong downstream of it.
      check_widths(carried, widths)
      return if decoder? && !@pooling.given?

      modules = File.exist?(path("modules.json")) ? nil : modules_json
      pooling = @pooling.config(carried) if @pooling.given? || carried.nil?
      described = File.exist?(path("config_sentence_transformers.json"))

      FileUtils.mkdir_p(@dir)
      File.write(path("modules.json"), modules) if modules
      if pooling
        FileUtils.mkdir_p(File.dirname(path(POOLING)))
        File.write(path(POOLING), JSON.pretty_generate(pooling))
      end
      return if described

      File.write(path("config_sentence_transformers.json"),
                 sentence_transformers_json)
    end

    # That the descriptions in the directory are about its weights.
    #
    # Two ways to be wrong, and neither is an error anywhere else: a
    # `pooling_dim` the model does not have makes a pooling layer of the
    # wrong shape, and a source model that is not the one these weights
    # came from carries a tokenizer for another vocabulary. Both are
    # visible in one number, because the hidden state's width is a width
    # the tensors have.
    #
    # Before anything is written, so that a refusal leaves the weights and
    # whatever was carried, and nothing this code made up.
    def check_widths(carried, widths)
      return if widths.empty?

      # The carried config only when nothing was given, because a given
      # dimension is what overrides it: two complaints about a number the
      # caller has already replaced is one complaint too many.
      claims = { "the given pooling_dim" => @pooling.dim,
                 "the source's config.json" => hidden_size }
      unless @pooling.dim
        claims["the carried pooling config"] =
          carried&.dig("word_embedding_dimension")
      end

      wrong = claims.reject { |_, dim| dim.nil? || widths.include?(dim) }
      return if wrong.empty?

      said = wrong.map { |what, dim| "#{what} says #{dim}" }.join(", ")
      raise ArgumentError,
            "#{said}, which is not a width these weights have " \
            "(#{widths.to_a.sort.inspect}). The pooled vector is as wide as the " \
            "model's hidden state, so this is either the wrong pooling_dim or the " \
            "wrong `from:`. model.safetensors and anything carried are in #{@dir}; " \
            "no pooling config was written."
    end

    # Whether what was carried is a language model that continues text
    # (`Qwen2ForCausalLM`, ...) rather than one that embeds it. Nothing about
    # pooling is true of one, so none is written for it: a `modules.json` and a
    # `1_Pooling/` beside a decoder's weights would have sentence-transformers
    # load a chat model as an embedder. Asking for a pooling says otherwise.
    def decoder?
      config = JSON.parse(File.read(path("config.json")))
      Array(config["architectures"]).any? { |name| name.to_s.end_with?("ForCausalLM") }
    rescue SystemCallError, JSON::ParserError
      false
    end

    # What the transformer's own config calls its hidden state, under
    # whichever of the three names its family uses.
    def hidden_size
      config = JSON.parse(File.read(path("config.json")))
      config.values_at("hidden_size", "d_model", "n_embd").compact.first
    rescue SystemCallError, JSON::ParserError
      nil
    end

    # Every width the tensors in the weights have, as a Set of trailing
    # dimensions.
    #
    # Enough to answer one question: is the pooled vector's width a width
    # this model actually has? Reading the header is all it takes, and the
    # header is the first thing in the file: eight bytes of length, then
    # that many bytes of JSON.
    #
    # A file that cannot be read raises rather than answering "no widths".
    # The engine reads an export back before returning (docs/plan.md
    # section 15.27), so a file that gets here is one that loaded; an empty
    # answer means every tensor is a scalar, which is a fact about the
    # model rather than a failure to look.
    def widths
      header = File.open(path(WEIGHTS), "rb") do |io|
        JSON.parse(io.read(io.read(8).unpack1("Q<")))
      end
      header.except("__metadata__")
            .values.filter_map { |entry| Array(entry["shape"]).last }
            .to_set
    end

    # The two modules a plain encoder is: the transformer, and the pooling
    # that turns its tokens into one vector.
    def modules_json
      JSON.pretty_generate([
                             { "idx" => 0, "name" => "0", "path" => "",
                               "type" => "sentence_transformers.models.Transformer" },
                             { "idx" => 1, "name" => "1", "path" => "1_Pooling",
                               "type" => "sentence_transformers.models.Pooling" }
                           ])
    end

    def sentence_transformers_json
      JSON.pretty_generate({
        "__version__" => { "torobi" => Torobi::VERSION },
        "prompts" => {},
        "default_prompt_name" => nil,
        "similarity_fn_name" => "cosine"
      })
    end
  end
end
