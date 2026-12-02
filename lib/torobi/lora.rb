# frozen_string_literal: true

module Torobi
  # Low-rank adaptation (Hu et al., 2021), as something a graph is built
  # with (docs/plan.md section 15.50).
  #
  # A fine-tune that moves every weight of a 0.5B model needs the
  # gradients and the optimizer's two moments for every one of them,
  # which is four copies of the model. LoRA trains a pair of small
  # matrices beside each weight instead and leaves the weight alone:
  #
  #   y = Wx + b  +  (alpha / rank) * B(Ax)
  #
  # `A` is [rank, d_in] and starts random; `B` is [d_out, rank] and
  # **starts at zero**, so before any step the sum is exactly the base
  # model. That is not a detail: it is what makes an adapted model safe
  # to start from, and there is a test that it holds.
  #
  # What this holds is the decision, not the arithmetic:
  #
  #   adapter = Torobi::LoRA.new(rank: 8, alpha: 16, on: %w[q_proj v_proj])
  #   model = Torobi::Models::Llama.causal_lm(config, seq: 512, adapter:)
  #
  # `on` names the linears to adapt by their last segment, which is how
  # everyone else spells it (`target_modules` in PEFT) and is the only
  # part of the path a model's author and its adapter agree about: the
  # layer number is the model's business.
  #
  # `dropout:` is PEFT's `lora_dropout`: the input of the low-rank path is
  # dropped out before `A` reads it, in training and not otherwise, each
  # adapted linear drawing its own mask. It is 0 by default, and then adds
  # nothing to the graph, so what was built before is the same graph
  # (and has the same digest). A graph that draws randomness cannot be
  # back-propagated twice, which is what a gradient cache does, so
  # `Torobi::GradCache` refuses one.
  LoRA = Data.define(:rank, :alpha, :on, :dropout, :tokens) do
    # The two halves of the product, as a checkpoint spells them.
    SUFFIXES = %w[lora_A.weight lora_B.weight].freeze

    # What the rows of a table that are trained are called beside the table
    # (`trainable_token_indices` in PEFT's terms). A constant in this block belongs to
    # `Torobi`, so it is read as a method.
    TOKENS = "trainable_tokens_delta"

    def self.rows_name = TOKENS

    def initialize(rank:, on:, alpha: nil, dropout: 0.0, tokens: [])
      rank = Integer(rank)
      raise ConfigError, "a LoRA rank must be positive, got #{rank}" unless rank.positive?

      on = Array(on).map(&:to_s)
      raise ConfigError, "a LoRA adapts something: on: names which linears" if on.empty?

      # alpha defaults to the rank, which is a scale of one: what the
      # rank changes is then capacity rather than step size.
      dropout = Float(dropout)
      unless dropout >= 0.0 && dropout < 1.0
        raise ConfigError, "a LoRA dropout is a chance in 0...1, got #{dropout}"
      end

      tokens = Array(tokens).map { |id| Integer(id) }.uniq
      if tokens.any?(&:negative?)
        raise ConfigError,
              "a token to train is an id of 0 or more, got #{tokens.inspect}"
      end

      super(rank:, alpha: Float(alpha || rank), on: on.freeze, dropout:, tokens: tokens.freeze)
    end

    # Whether the adapter trains rows of the embedding table (and of the output layer).
    def tokens? = !tokens.empty?

    # What the low-rank product is multiplied by before it is added.
    def scale = alpha / rank

    # Whether the linear at `path` is one of the ones being adapted.
    # Matched on the last segment, so `q_proj` names the one in every
    # layer and `layers.0.self_attn.q_proj` names one.
    def wraps?(path)
      path = path.to_s
      on.any? { |target| path == target || path.end_with?(".#{target}") }
    end

    # What an adapter adds to a linear, by the names PEFT gives them.
    def paths(name) = SUFFIXES.map { |suffix| "#{name}.#{suffix}" }

    # Whether the parameter at `path` is trained while this adapter is in
    # scope: only the adapter's own are. A base model left trainable by an
    # oversight is not a LoRA fine-tune, and the window's `unfreeze!` moves
    # only within what the graph declared trainable, so this is the
    # declaration that matters.
    def trains?(path) = adapted?(path)

    # The adapter's own arithmetic, added to the linear `name` over `x`:
    # `x` through a narrow matrix and back out to the width the linear
    # has, scaled. Built through the graph's public vocabulary, with the
    # names `paths` gives, which are the names every other part of Torobi
    # reads them by.
    #
    # `B` starts at zero, so this contributes nothing until something has
    # trained it. That is what makes an adapted model start as the model
    # it adapts.
    #
    # **The two matrices are f32, whatever the model is held in**, and so
    # is their arithmetic: `x` is widened on the way in and the result is
    # narrowed back to `x`'s dtype on the way out, so the layers around
    # it are as they were. They are the only parameters that train, and
    # bf16 holds a value to about 0.4%: an Adam step of 1e-4 on an entry
    # of A near 0.02 (A starts within 1 / sqrt(d_in), 0.033 for 896) is
    # a change of 0.5%, which bf16 rounds to a whole step of its own or
    # away. mlx-lm makes
    # the same choice (`tuner/lora.py`: its matrices are made in MLX's
    # default f32 and the result is `astype(x.dtype)`). On an f32 model
    # neither cast is a node, and nothing changes.
    def contribution(g, x, d_in:, d_out:, name:)
      a_path, b_path = paths(name)
      a = g.param(a_path, [rank, d_in], dtype: :f32, init: { "type" => "kaiming_uniform" })
      b = g.param(b_path, [d_out, rank], dtype: :f32, init: { "type" => "zeros" })
      wide = g.cast(x, :f32)
      wide = wide.dropout(p: dropout) if dropout.positive?
      down = g.matmul(wide, a.transpose(axes: [1, 0]))
      g.cast(g.matmul(down, b.transpose(axes: [1, 0])) * scale, x.dtype)
    end

    # What `fresh:` should say when starting from a published checkpoint:
    # the adapter's matrices are in no file, and everything else must be.
    #
    #   Session.open(config, pretrained: { m: file },
    #                fresh: adapter.fresh(config))
    #
    # The paths themselves rather than a pattern. The engine's patterns
    # are prefixes (`student.layers.3.*`), and what these have in common
    # is how they end; asking for a wildcard in the middle would be
    # asking for a query language to say something a list already says.
    def fresh(config)
      config.parameters.map(&:qualified_path).select { |path| adapted?(path) }
    end

    # Whether a parameter path is an adapter's own.
    #
    # A fact about the name rather than about any particular adapter, so
    # it is asked of the class: `Session#export_model!` wants to know
    # whether what it is about to write holds an adapter, and it has the
    # paths rather than the LoRA that made them.
    def self.adapted?(path)
      path = path.to_s
      SUFFIXES.any? { |suffix| path.end_with?(".#{suffix}") } || path.end_with?(".#{TOKENS}")
    end

    # The rows of an embedding table or an output layer that are trained, as what to add to
    # what the table gives for them.
    #
    # PEFT trains these as the rows themselves, started from the table's. Held here as a
    # difference from the table's, started at zero, so that nothing has to be copied out of a
    # checkpoint to begin: what a row is, is the table's plus this. `Session#export_adapter!`
    # translates at the boundary; `import_adapter!` does not yet read these rows.
    #
    # `ids` is what the model reads (`[rows, seq]`, i32) and the result is what is added to its
    # embeddings. A token's rows are found in the graph from the ids (`relu(1 - |id - token|)`
    # is 1 for the token and 0 for any other integer), so no field is added to a batch.
    def token_embeddings(g, ids, dim:, name:, dtype:)
      delta = g.param("#{name}.#{TOKENS}", [tokens.size, dim], dtype: :f32,
init: { "type" => "zeros" })
      found = g.cast(ids, :f32)
      extra = nil
      tokens.each_with_index do |token, i|
        match = (((found - token).abs * -1.0) + 1.0).relu.reshape(shape: [-1, ids.shape[1], 1])
        row = match * delta.slice(axis: 0, start: i, length: 1)
        extra = extra ? extra + row : row
      end
      g.cast(extra, dtype)
    end

    # What the output layer adds to its scores for the trained rows: each row's score is the
    # hidden state's product with the row, so the difference is the product with the difference,
    # in the token's column. `columns` is `[vocab]`, 0, 1, 2, ... (the batch's `token_columns`).
    # `delta` is the same parameter the embeddings use when the table is tied to the output.
    def token_scores(g, hidden, columns, delta)
      wide = g.cast(hidden, :f32)
      extra = nil
      tokens.each_with_index do |token, i|
        product = g.matmul(wide, delta.slice(axis: 0, start: i, length: 1).transpose(axes: [1, 0]))
        column = (((columns - token).abs * -1.0) + 1.0).relu
        scored = product * column
        extra = extra ? extra + scored : scored
      end
      g.cast(extra, hidden.dtype)
    end

    def adapted?(path) = self.class.adapted?(path)
  end
end
