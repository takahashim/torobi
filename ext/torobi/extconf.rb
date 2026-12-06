# frozen_string_literal: true

require "mkmf"
require "rb_sys/mkmf"
require_relative "../../lib/torobi/mlx_prebuilt"

# Which backend this extension computes with (docs/wgpu.md 3.3 and 3.8):
# `TOROBI_BACKEND=mlx|wgpu`. Without it, MLX where MLX is at hand (macOS,
# or a Linux build pointed at a prefix by TOROBI_MLX_PREFIX), wgpu on any
# other Linux.
backend = ENV.fetch("TOROBI_BACKEND") do
  RUBY_PLATFORM.include?("darwin") || ENV.key?("TOROBI_MLX_PREFIX") ? "mlx" : "wgpu"
end
unless %w[mlx wgpu].include?(backend)
  abort "torobi: TOROBI_BACKEND must be mlx or wgpu, not #{backend.inspect}"
end

# Before cargo runs, for MLX: fetch the pre-built MLX and check it, so the
# engine's build.rs has a prefix to bind and link (lib/torobi/mlx_prebuilt.rb).
prefix =
  if backend == "mlx"
    begin
      MlxPrebuilt.ensure!
    rescue MlxPrebuilt::Refused => e
      abort "torobi: #{e.message}"
    end
  end

create_rust_makefile("torobi/torobi") do |r|
  r.features = [backend]
  r.extra_cargo_args = ["--no-default-features"]
end

# wgpu needs nothing staged beside the bundle: its kernels are compiled
# from WGSL at run time, and the GPU API comes with the platform.
exit if backend == "wgpu"

# MLX finds its Metal kernels through dladdr: mlx.metallib must sit beside
# the library that holds the MLX symbols, which is this extension. It is
# installed from the prefix, where the archive put it. Without it MLX ends
# the process rather than raising, which is why Torobi::Preflight refuses
# first (docs/plan.md section 4.1).
File.open("Makefile", "a") do |makefile|
  # Exported rather than set in this process: make spawns cargo, and this
  # process is gone by then.
  # What engine/build.rs reads: the headers it generates bindings from and
  # the archives it links.
  makefile.puts("\nexport TOROBI_MLX_PREFIX := #{prefix}")

  # The rest is Metal's: CUDA compiles its kernels at run time and ships
  # no metallib to install beside the bundle.
  next unless MlxPrebuilt.metal?

  makefile.puts(<<~MAKE)

    install-so: install-metallib
    install-metallib: $(RUSTLIB)
    \t$(ECHO) installing mlx.metallib to $(RUBYARCHDIR)
    \t$(Q) $(MAKEDIRS) $(RUBYARCHDIR)
    \t$(Q) $(COPY) "#{MlxPrebuilt.metallib(prefix)}" $(RUBYARCHDIR)
  MAKE
end
