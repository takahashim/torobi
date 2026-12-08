# frozen_string_literal: true

module Torobi
  module Models
    # The Llama-shaped decoder, as a GraphConfig.
    #
    # Llama itself, and everything built to its shape: Qwen2, sarashina2.2,
    # Mistral without its sliding window. One description rather than one
    # per name, because they are one architecture and the differences
    # between them are things their configs already say (docs/plan.md
    # section 15.53). The tensor names are identical, which is the
    # strongest evidence that this is so.
    #
    # ModernBERT reads a sequence; this continues one, which changes four
    # things and nothing else: attention only looks backwards, the key
    # heads are fewer than the query heads, the MLP is gated with SiLU
    # rather than GELU, and the output projection is sometimes the
    # embedding table read a second time.
    #
    # Written against the published configuration, and named the way the
    # checkpoint names things, so a model imports with no renaming:
    # `pretrained: { m: "Qwen2.5-0.5B/model.safetensors" }`.
    #
    # What it is not: a tokenizer, a training recipe, or a way to generate
    # text. **There is no KV cache and no sampling loop here**, and there
    # is not going to be: a decoder in Torobi is a decoder being
    # fine-tuned, and what serves the result is llama.cpp or vLLM
    # (docs/plan.md section 14). One forward is `Session#forward`.
    module Llama
      # How Llama 3.1 and 3.2 scale their rotary embedding.
      #
      # A rope turns position `p` in dimension pair `i` by `p * inv[i]`,
      # where `inv[i] = 1 / theta^(2i/head_dim)`. This divides the slow
      # turns by `factor`, leaves the fast ones alone, and interpolates
      # across the band between. Which is which is said in wavelengths:
      # `original_context / low_freq_factor` and the same over
      # `high_freq_factor`.
      #
      # **It is not something that happens once a sequence gets long.**
      # The frequencies themselves move, so position 1 of a scaled model
      # is not position 1 of an unscaled one. That is why a file saying
      # this cannot be read as though it did not: what would be built runs
      # and trains and is a different model (docs/plan.md section 15.53).
      RopeScaling = Data.define(:factor, :low_freq_factor, :high_freq_factor,
                                :original_context) do
        # What `rope_scaling` holds, when it holds this. The reference
        # names the type twice over its versions (`rope_type`, `type`),
        # and the rest of the keys have no defaults worth guessing.
        def self.read(scaling)
          new(factor: Float(scaling.fetch("factor")),
              low_freq_factor: Float(scaling.fetch("low_freq_factor")),
              high_freq_factor: Float(scaling.fetch("high_freq_factor")),
              original_context: Float(scaling.fetch("original_max_position_embeddings")))
        end

        # One angular frequency per pair of dimensions, which is what the
        # `rope` op turns by.
        def frequencies(theta:, dim:)
          (0...(dim / 2)).map do |i|
            scale(1.0 / (theta**(2.0 * i / dim)))
          end
        end

        private

        # The three bands, by the wavelength a frequency turns at.
        def scale(inv)
          wavelength = 2 * Math::PI / inv
          return inv if wavelength < original_context / high_freq_factor
          return inv / factor if wavelength > original_context / low_freq_factor

          share = ((original_context / wavelength) - low_freq_factor) /
                  (high_freq_factor - low_freq_factor)
          ((1 - share) * (inv / factor)) + (share * inv)
        end
      end

      # What one of these configs says, with the defaults the reference
      # uses when a file leaves one out.
      Config = Data.define(
        :vocab_size, :hidden_size, :intermediate_size, :num_hidden_layers,
        :num_attention_heads, :num_key_value_heads, :head_dim, :rms_norm_eps,
        :rope_theta, :rope_scaling, :tie_word_embeddings, :attention_bias, :pad_token_id
      ) do
        # How many query heads share one key head. Grouped-query
        # attention: 14 heads over 2 in Qwen2.5-0.5B, so seven of them
        # read the same keys and the checkpoint carries a seventh of the
        # keys it otherwise would.
        def group = num_attention_heads / num_key_value_heads

        # What the rotary embedding is told: the base, and the
        # frequencies only where the file scales them.
        #
        # **Absent rather than null** when it does not. An attribute that
        # is emitted is part of the graph's digest, and a description
        # nobody changed should go on producing the digest it always did.
        def rope
          return { theta: rope_theta } unless rope_scaling

          { theta: rope_theta,
            freqs: rope_scaling.frequencies(theta: rope_theta, dim: head_dim) }
        end

        def check!
          unless head_dim * num_attention_heads == hidden_size
            raise ConfigError,
                  "#{num_attention_heads} heads of #{head_dim} is not " \
                  "hidden_size #{hidden_size}"
          end
          unless (num_attention_heads % num_key_value_heads).zero?
            raise ConfigError,
                  "#{num_attention_heads} query heads do not divide into " \
                  "#{num_key_value_heads} key heads"
          end
          self
        end
      end

      module_function

      def from_config_file(path)
        require "json"
        from_hash(JSON.parse(File.read(path.to_s)))
      end

      # Reads one of these configs, whichever of the family it is.
      #
      # Two things differ between them and neither is optional to get
      # right. **Qwen2 puts a bias on q, k and v and says so nowhere**:
      # its config has no `attention_bias` because the implementation
      # hardcodes it, while Llama's says false and means it. And whether
      # the output projection is the embedding table is `tie_word_embeddings`,
      # which decides whether the checkpoint holds an `lm_head.weight` at
      # all. So the family is read off `model_type` and the rest is read
      # off the file.
      def from_hash(raw)
        family = raw.fetch("model_type", "llama")
        refuse_what_is_not_built(raw, family)
        heads = raw.fetch("num_attention_heads")
        Config.new(
          vocab_size: raw.fetch("vocab_size"),
          hidden_size: raw.fetch("hidden_size"),
          intermediate_size: raw.fetch("intermediate_size"),
          num_hidden_layers: raw.fetch("num_hidden_layers"),
          num_attention_heads: heads,
          num_key_value_heads: raw.fetch("num_key_value_heads", heads),
          head_dim: raw["head_dim"] || (raw.fetch("hidden_size") / heads),
          rms_norm_eps: raw.fetch("rms_norm_eps", 1e-6),
          rope_theta: raw.fetch("rope_theta", 10_000.0),
          rope_scaling: rope_scaling(raw, family),
          tie_word_embeddings: raw.fetch("tie_word_embeddings", false),
          attention_bias: raw.fetch("attention_bias", family == "qwen2"),
          # A decoder is trained on what it should say next, and the
          # positions it should say nothing at are dropped by the
          # objective rather than attended around. What pads them only has
          # to be a token id, and the end-of-text one is the one to hand.
          pad_token_id: raw["pad_token_id"] || raw.fetch("eos_token_id", 0)
        ).check!
      end

      # How this file scales its rotary embedding, if it does.
      #
      # `llama3` is what Llama 3.1, 3.2 and 3.3 say, and it is the one
      # built here (`RopeScaling`). The others are refused rather than
      # approximated by it: `linear` and `dynamic` are different
      # arithmetic, and `yarn` also changes the scale attention is read
      # at, so building any of them as this one would be a model that runs
      # and is not the file's.
      def rope_scaling(raw, family)
        scaling = raw["rope_scaling"]
        return nil unless scaling

        type = scaling["rope_type"] || scaling["type"]
        return RopeScaling.read(scaling) if type == "llama3"

        raise ConfigError,
              "#{family}: rope_scaling #{type.inspect} is not implemented here " \
              "(llama3 is), and a rotary embedding scaled by the wrong " \
              "arithmetic is a different model"
      end

      # What this family does that this description does not.
      #
      # Refused rather than ignored. A window that should have been slid
      # and was not is a model that runs, trains, and is not the model the
      # file names; nothing downstream would notice.
      def refuse_what_is_not_built(raw, family)
        return unless raw["use_sliding_window"] || (family == "mistral" && raw["sliding_window"])

        raise ConfigError,
              "#{family}: sliding window attention is not implemented here; " \
              "this builds a decoder that attends to everything before it"
      end

      # The language model: token ids in, one score per token of the
      # vocabulary out, at every position.
      #
      # The loss is not here. What to predict (the next token, or the
      # answer and not the question), which positions count and how they
      # are weighed is the recipe's, and it is a `cross_entropy` and a
      # weighted mean away:
      #
      #   objective = Torobi.objective(m: model) do |g|
      #     logits = g.from_model(:m, :logits)
      #     targets = g.from_batch(:targets, [nil, seq], dtype: :i32)
      #     kept = g.from_batch(:kept, [nil, seq])
      #     at = g.cross_entropy(logits, targets) * kept
      #     g.output :loss, g.sum(at) / g.sum(kept)
      #   end
      #
      # `rows:` fixes how many rows a batch has, and is normally left
      # alone; it is for an objective that reads across the batch rather
      # than down it.
      # `adapter:` is a `Torobi::LoRA`, and adapts the linears it names
      # rather than this description having to know about it.
      # `dtype:` is what the model is held in. bf16 halves it, which is
      # what a published checkpoint is stored in anyway; the loss is read
      # as f32, so an objective over a bf16 model says where it comes
      # back (`g.cast(logits, :f32)`).
      # `quantization:` is a `Torobi::Quantization`, and holds the linears
      # it names packed at a few bits a weight (docs/qlora.md). The
      # embedding stays in `dtype:`, tied head included.
      def causal_lm(config, seq:, rows: nil, adapter: nil, dtype: :f32, quantization: nil)
        config.check!
        build = Build.new(seq:, rows:, dtype:)
        Torobi.graph { |g| Describe.new(g, config, build).causal_lm(adapter, quantization) }
      end

      # The description itself: the builder, the config and what it is
      # built for are held once (`Models::Description`), so what a method
      # takes is the value flowing through it.
      class Describe < Description
        def causal_lm(adapter, quantization = nil)
          @tokens = adapter if adapter&.tokens?
          quantized quantization do
            hidden = adapting adapter do
              encoded = scope "model" do
                encode
              end
              encoded.named("hidden")
            end
            # Not named: an untied head is a `linear`, which names its own
            # node after its parameters, and `forward` reaches an output by
            # the name the output has.
            output :logits, head(hidden)
          end
        end

        # The output projection, which is usually not a parameter of its
        # own.
        #
        # **Tied weights are one parameter read twice**, not two that are
        # kept equal: the table that turns an id into a vector turns a
        # vector back into scores over ids, transposed. Qwen2.5-0.5B holds
        # no `lm_head.weight` at all for that reason, and a graph that
        # declared one would be asking a checkpoint for something it does
        # not have.
        def head(hidden)
          scores =
            if @config.tie_word_embeddings
              table = parameter("model.embed_tokens.weight")
              matmul(hidden, table.transpose(axes: [1, 0]))
            else
              linear(hidden, @config.vocab_size, name: "lm_head", bias: false)
            end
          @tokens ? scores + trained_scores(hidden) : scores
        end

        # What the trained rows change in the scores: the rows of the table, read as the output
        # layer, when the two are one table (the one parameter, read twice), and the output
        # layer's own rows when they are not.
        def trained_scores(hidden)
          delta =
            if @config.tie_word_embeddings
              parameter("model.embed_tokens.#{LoRA.rows_name}")
            else
              @g.param("lm_head.#{LoRA.rows_name}", [@tokens.tokens.size, @config.hidden_size],
                       dtype: :f32, init: { "type" => "zeros" })
            end
          columns = input(@build.field(:token_columns), [@config.vocab_size], dtype: :f32)
          @tokens.token_scores(@g, hidden, columns, delta)
        end

        # The decoder body: ids in, hidden states out, under `model.` as
        # the checkpoint has it.
        def encode
          ids = input(@build.field(:input_ids), [@build.rows, @build.seq], dtype: :i32)
          x = embedding(ids, vocab: @config.vocab_size, dim: @config.hidden_size,
                        name: "embed_tokens", dtype: @build.dtype)
          if @tokens
            x += @tokens.token_embeddings(@g, ids, dim: @config.hidden_size, name: "embed_tokens",
                                                   dtype: @build.dtype)
          end
          @config.num_hidden_layers.times do |i|
            x = scope "layers.#{i}" do
              layer(x)
            end
          end
          norm(x, name: "norm")
        end

        # One block: attention with a residual, then the MLP with another,
        # each normalized before rather than after (pre-norm).
        def layer(x)
          x += attention(norm(x, name: "input_layernorm"))
          x + mlp(norm(x, name: "post_attention_layernorm"))
        end

        # Attention that only looks backwards, over fewer keys than queries.
        #
        # `causal: true` rather than a mask in the batch: the triangle
        # depends on nothing but the sequence length, and handing over
        # [1, 1, seq, seq] of the same number every step is megabytes to say
        # what the attention already knows.
        #
        # There is no padding mask either, and that is a claim rather than
        # an omission: rows are padded on the right, so a real position is
        # never after a padded one and never attends to it. What the padded
        # positions themselves produce is discarded by the objective.
        #
        # Whether q, k and v carry biases is the family's own asymmetry:
        # Qwen2 has them and Llama does not. The output projection has none
        # either way.
        def attention(x)
          heads = @config.num_attention_heads
          kv = @config.num_key_value_heads
          dim = @config.head_dim
          rope = @config.rope
          bias = @config.attention_bias
          scope "self_attn" do
            q = linear(x, heads * dim, name: "q_proj", bias:)
            k = linear(x, kv * dim, name: "k_proj", bias:)
            v = linear(x, kv * dim, name: "v_proj", bias:)
            # The key heads are fewer and stay that way: the backend takes
            # them untiled, which is the whole saving.
            attended = sdpa(q.split_heads(heads).rope(**rope),
                            k.split_heads(kv).rope(**rope),
                            v.split_heads(kv),
                            causal: true)
            linear(attended.merge_heads, @config.hidden_size, name: "o_proj", bias: false)
          end
        end

        # SwiGLU: one projection gated by another, through SiLU, then back
        # down. SiLU is `x * sigmoid(x)`, which is two ops here rather than
        # one; it is what the name means, and nothing is fused away. (The
        # wgpu engine runs the three ops as one pass when it can, rounding
        # each step as they would, so the numbers are these ops' to the bit:
        # `Op::SiluMul` in engine/src/op.rs.)
        def mlp(x)
          scope "mlp" do
            gate = linear(x, @config.intermediate_size, name: "gate_proj", bias: false)
            up = linear(x, @config.intermediate_size, name: "up_proj", bias: false)
            linear((gate * gate.sigmoid) * up, @config.hidden_size,
                   name: "down_proj", bias: false)
          end
        end

        # Every norm here is an RMS norm with a gain and no bias.
        def norm(x, name:)
          rms_norm(x, name:, eps: @config.rms_norm_eps)
        end
      end

      # One batch, from token ids.
      #
      # Ids and nothing else: a causal attention needs no mask, and what
      # a position should have said next is the recipe's to decide (see
      # `causal_lm`). Rows are padded on the right, which is what makes
      # the missing padding mask sound.
      # `adapter:` is the one the graph was built with: one that trains tokens' rows also reads
      # their columns, which are the same for every batch, here in the one place.
      def batch(config, rows, seq:, adapter: nil)
        ids = Padding.ids(rows, seq:, pad: config.pad_token_id)
        fields = { input_ids: TensorData.from_a([rows.size, seq], ids, dtype: :i32) }
        if adapter&.tokens?
          fields[:token_columns] =
            TensorData.from_a([config.vocab_size], (0...config.vocab_size).map(&:to_f))
        end
        fields
      end
    end
  end
end
