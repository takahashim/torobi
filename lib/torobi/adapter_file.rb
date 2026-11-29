# frozen_string_literal: true

require "json"

module Torobi
  # An adapter as PEFT saves one: `adapter_config.json` and
  # `adapter_model.safetensors`, read back (docs/qlora.md section 3.6 is
  # the other direction).
  #
  # What it is for is carrying an adapter between processes. A fine-tune
  # writes one (`Session#export_adapter!`), and what generates with it, or
  # trains it further, is another run that opened the base model and
  # declared the same adapter. An adapter made by PEFT itself comes the
  # same way.
  #
  # **It reads what it understands and refuses the rest.** PEFT's adapters
  # can be many things, and a few of them look like a LoRA and are not: a
  # `use_rslora` adapter scales by `alpha / sqrt(rank)` rather than by
  # `alpha / rank`, so its matrices read as a LoRA would be a different
  # function that runs without complaint. Each of those is a refusal that
  # names the key, rather than a model that is quietly not the one that was
  # trained.
  #
  #   file = Torobi::AdapterFile.read("out/adapter")
  #   file.lora      # => Torobi::LoRA, from the config
  #   file.base      # => "Qwen/Qwen2.5-0.5B" (what it was trained on), or nil
  #   file.tensors   # => { "model.layers.0.self_attn.q_proj.lora_A.weight" => TensorData, ... }
  class AdapterFile
    CONFIG = "adapter_config.json"
    WEIGHTS = "adapter_model.safetensors"

    # What PEFT puts before a module's own path in the file.
    PREFIX = "base_model.model."

    # Keys of the config that make an adapter something other than the
    # plain LoRA this is: key => [the value that means plain, why not].
    PLAIN = {
      "use_rslora" => [false, "it scales by alpha / sqrt(rank), not alpha / rank"],
      "use_dora" => [false, "it also trains a magnitude vector per weight"],
      "bias" => ["none", "it trains biases too"],
      "fan_in_fan_out" => [false, "its weights are stored transposed"],
      "modules_to_save" => [nil, "it saves whole modules beside the low-rank matrices"]
    }.freeze

    attr_reader :config, :tensors

    def self.read(dir)
      dir = dir.to_s
      raise ArgumentError, "#{dir.inspect} is not a directory" unless File.directory?(dir)

      config_path = File.join(dir, CONFIG)
      weights_path = File.join(dir, WEIGHTS)
      [config_path, weights_path].each do |path|
        raise ArgumentError, "#{path} is missing: not an adapter PEFT saved" unless File.file?(path)
      end
      new(JSON.parse(File.read(config_path)), read_safetensors(weights_path), dir)
    end

    def initialize(config, tensors, dir = nil)
      @config = config
      @dir = dir
      check_plain!
      @tensors = name_tensors(tensors)
      freeze
    end

    # What the adapter was trained on, as the config says it.
    def base = config["base_model_name_or_path"]

    # The adapter as a graph declares one: the rank, the scale's alpha and
    # the linears it is on. `lora_dropout` is how it was trained and not
    # what it is, so it is not read.
    def lora
      targets = config["target_modules"]
      unless targets.is_a?(Array) && !targets.empty? && targets.all?(String)
        raise ConfigError,
              "#{where}target_modules is #{targets.inspect}; a list of module names is " \
              "what is read (a string is a regular expression to PEFT, which this does not match)"
      end
      %w[rank_pattern alpha_pattern].each do |key|
        next if config[key].nil? || config[key].empty?

        raise ConfigError, "#{where}#{key} gives some layers another rank or alpha than " \
                           "the rest, which a Torobi::LoRA does not say"
      end
      LoRA.new(rank: config.fetch("r"), alpha: config.fetch("lora_alpha"), on: targets,
               dropout: config["lora_dropout"] || 0.0, tokens: trained_tokens)
    end

    # The tokens whose rows it trains (`trainable_token_indices`): a list of ids, or ids by
    # module, which must be the same for each module, as a `Torobi::LoRA` trains one set.
    def trained_tokens
      given = config["trainable_token_indices"]
      case given
      when nil then []
      when Array then given
      when Hash
        sets = given.values.uniq
        return sets.first if sets.size == 1

        raise ConfigError,
              "#{where}trainable_token_indices names different tokens for different modules, " \
              "which a Torobi::LoRA does not say"
      else
        raise ConfigError, "#{where}trainable_token_indices is #{given.inspect}"
      end
    end

    # Reads the file as safetensors, to `{ name => TensorData }` in f32:
    # an adapter's matrices are f32 in a run, and a file in f16 or bf16 is
    # widened on the way in.
    def self.read_safetensors(path)
      File.open(path, "rb") do |io|
        header = JSON.parse(io.read(io.read(8).unpack1("Q<")))
        base = io.pos
        header.except("__metadata__").to_h do |name, entry|
          from, to = entry.fetch("data_offsets")
          io.seek(base + from)
          [name, decode(name, entry.fetch("dtype"), entry.fetch("shape"), io.read(to - from))]
        end
      end
    end

    def self.decode(name, dtype, shape, bytes)
      packed =
        case dtype
        when "F32" then bytes
        when "BF16" then bytes.unpack("S<*").map { |bits| bits << 16 }.pack("L<*")
        when "F16" then bytes.unpack("S<*").map { |bits| half(bits) }.pack("f*")
        else raise ConfigError,
                   "#{name}: a tensor of dtype #{dtype}; an adapter's are F32, F16 or BF16"
        end
      TensorData.new(shape, packed, dtype: :f32, where: name)
    end

    # An IEEE half as a Float.
    def self.half(bits)
      sign = bits[15].zero? ? 1.0 : -1.0
      exponent = (bits >> 10) & 0x1f
      fraction = bits & 0x3ff
      return sign * fraction * (2.0**-24) if exponent.zero?
      return fraction.zero? ? sign * Float::INFINITY : Float::NAN if exponent == 31

      sign * (1 + (fraction / 1024.0)) * (2.0**(exponent - 15))
    end

    private

    def where = @dir ? "#{File.join(@dir, CONFIG)}: " : "adapter config: "

    def check_plain!
      unless config["peft_type"] == "LORA"
        raise ConfigError, "#{where}peft_type is #{config["peft_type"].inspect}; only LORA is read"
      end

      PLAIN.each do |key, (plain, why)|
        value = config[key]
        next if value.nil? || value == plain || value == []

        raise ConfigError,
              "#{where}#{key} is #{value.inspect}, and #{why}; that is not a LoRA this reads"
      end
    end

    # The names in the file are `base_model.model.<module path>.lora_A.weight`
    # (older PEFT wrote `lora_A.default.weight`); what a run calls the same
    # parameter is the module path with the same ending.
    def name_tensors(tensors)
      tensors.to_h do |name, tensor|
        path = name.delete_prefix(PREFIX).sub(/\.(lora_[AB])\.default\.weight\z/, '.\1.weight')
                   .sub(/\.token_adapter\.#{LoRA.rows_name}(\.default)?\z/, ".#{LoRA.rows_name}")
        known = path.match?(/\.lora_[AB]\.weight\z|\.#{LoRA.rows_name}\z/)
        unless known && name.start_with?(PREFIX)
          raise ConfigError,
                "#{name.inspect} is not one of the low-rank matrices " \
                "(base_model.model.<module>.lora_A.weight and lora_B) or trained rows " \
                "(<module>.token_adapter.trainable_tokens_delta); " \
                "what else the file holds is not read"
        end
        [path, tensor]
      end
    end
  end
end
