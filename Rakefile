# frozen_string_literal: true

require "minitest/test_task"
require "shellwords"
require "rb_sys/extensiontask"

GEMSPEC = Gem::Specification.load("torobi.gemspec")

# The pre-built MLX every cargo build here links, fetched once and checked
# against a recorded digest and the mlx-c generation it was built for
# (lib/torobi/mlx_prebuilt.rb). `rake compile` reaches it through
# extconf.rb; the engine's own builds reach it here, and both share one
# copy.
require_relative "lib/torobi/mlx_prebuilt"

# Points cargo at that MLX. engine/build.rs reads the prefix for everything
# it needs: the headers it generates bindings from, the archives it links,
# the manifest that says which MLX they are, and the metallib it puts
# beside the test binaries. Returns the prefix.
def with_mlx
  prefix = MlxPrebuilt.ensure!
  ENV["TOROBI_MLX_PREFIX"] = prefix
  prefix
rescue MlxPrebuilt::Refused => e
  abort "torobi: #{e.message}"
end

# Which backend the engine computes with (docs/wgpu.md 3.3): what
# ext/torobi/extconf.rb decides from TOROBI_BACKEND, decided the same way
# here so the engine's own cargo builds match the extension's. The MLX
# build fetches its prefix; the wgpu build needs nothing fetched.
def backend
  ENV.fetch("TOROBI_BACKEND") do
    RUBY_PLATFORM.include?("darwin") || ENV.key?("TOROBI_MLX_PREFIX") ? "mlx" : "wgpu"
  end
end

# The cargo flags that select `backend`, after preparing what it needs.
def cargo_backend_flags
  if backend == "mlx"
    with_mlx
    link_metallib_beside_test_binaries
    []
  else
    %w[--no-default-features --features wgpu]
  end
end

# MLX looks for its metallib beside the binary that loaded it. engine/build.rs
# links it into deps/, where cargo used to put test binaries; cargo 1.100 puts
# them in a hashed directory the build script cannot name. So the binaries are
# built first, asked where they are, and linked beside there.
def link_metallib_beside_test_binaries
  return unless MlxPrebuilt.metal?
  return if backend != "mlx"

  require "json"
  require "fileutils"
  source = MlxPrebuilt.metallib(ENV.fetch("TOROBI_MLX_PREFIX"))
  out = `cargo test -p torobi-engine --no-run --message-format=json 2>/dev/null`
  abort "torobi: cargo could not build the engine's tests" unless $?.success?
  out.each_line do |line|
    next unless line.start_with?("{")

    message = JSON.parse(line)
    executable = message["executable"]
    next unless executable && message.dig("profile", "test")

    FileUtils.ln_sf(source, File.join(File.dirname(executable), "mlx.metallib"))
  end
end

RbSys::ExtensionTask.new("torobi", GEMSPEC) do |ext|
  ext.lib_dir = "lib/torobi"
  ext.ext_dir = "ext/torobi"
end

# MLX finds its Metal kernels through dladdr: the metallib must sit beside
# the loaded library, which for us is the extension bundle, not the engine
# binary. The archive brought it to the machine inside the prefix; put a
# copy where the bundle can find it. See docs/vendoring.md.
task :metallib do
  next unless MlxPrebuilt.metal?

  source = MlxPrebuilt.metallib(with_mlx)
  destination = "lib/torobi/mlx.metallib"
  next if File.exist?(destination) && File.mtime(destination) >= File.mtime(source)

  require "fileutils"
  FileUtils.cp(source, destination)
  puts "copied #{source} -> #{destination}"
end

# The platform gem: the extension already built, one per Ruby ABI under
# `lib/torobi/<abi>/`: MLX on a Mac, wgpu on Linux (docs/wgpu.md Phase 6;
# an MLX CUDA build adds the JIT headers it needs at run time). No
# `extensions`, so installing compiles nothing and a Rust toolchain is not
# required (docs/plan.md section 11.5).
#
# Locally this stages the one ABI this machine's Ruby built. The release
# workflow builds each ABI on its own runner and runs the same assembly
# script (script/build_platform_gem.rb), which is what makes a fat gem.
desc "build the platform gem for this machine"
task :platform_gem do
  Rake::Task[:compile].invoke
  stage_runtime_headers
  stage_extension
  sh RbConfig.ruby, "script/build_platform_gem.rb", platform_tag
end

# The compiled extension under its Ruby minor, the way a fat gem carries it
# (`lib/torobi/<abi>/torobi.<dlext>`), so the assembly script finds it. The
# loader in `lib/torobi.rb` looks here first.
def stage_extension
  require "fileutils"
  abi = RUBY_VERSION[/\d+\.\d+/]
  dlext = RbConfig::CONFIG["DLEXT"]
  destination = "lib/torobi/#{abi}/torobi.#{dlext}"
  FileUtils.mkdir_p(File.dirname(destination))
  FileUtils.cp("lib/torobi/torobi.#{dlext}", destination)
  puts "staged #{destination}"
end

# The gem's platform, as `Gem::Platform` and the gem filename spell it.
def platform_tag
  case RUBY_PLATFORM
  when /\Aarm64-darwin/ then "arm64-darwin"
  when /\Ax86_64-linux/ then "x86_64-linux"
  else Gem::Platform.local.to_s
  end
end

# MLX's CUDA backend compiles its kernels at run time and looks for
# NVIDIA's headers one directory above the extension (its parent's
# `include/`). They come from the same prefix the build linked, and they
# are small (a few megabytes gzipped), so they travel in the gem rather
# than being fetched. macOS has no equivalent: its kernels are one file,
# `mlx.metallib`, which is fetched on first use.
def stage_runtime_headers
  # Only an MLX CUDA build has any; the Linux gem is wgpu (docs/wgpu.md
  # Phase 6) and the Metal kernels are one file fetched on first use.
  return if backend != "mlx" || MlxPrebuilt.metal?

  prefix = with_mlx
  require "fileutils"
  %w[cccl cute cutlass].each do |name|
    source = File.join(prefix, "include", name)
    next unless File.directory?(source)

    FileUtils.mkdir_p("lib/include")
    FileUtils.cp_r(source, "lib/include")
  end
end

# The Linux counterpart of `metallib`: MLX's CUDA backend compiles its
# kernels at run time and looks for NVIDIA's headers one directory above
# the extension, so a checkout stages them into `lib/include` the way a
# platform gem carries them. A no-op on Apple, where the kernels are one
# file `rake metallib` puts beside the bundle.
task :runtime_headers do
  stage_runtime_headers
end

# The engine's own tests. Serial, and not by preference: MLX's default
# stream is one command queue, and two threads submitting to it at once
# trips a Metal assertion that aborts the process.
#
# The engine's runtime serializes everything that reaches MLX *through a
# Session*, but most of these tests are of the layers below that (plan,
# state, optimizer, tensor) and build arrays by hand. Pushing the gate down
# into every layer to satisfy a test harness would be the wrong shape: the
# gate belongs at the facade. So the harness is told to go one at a time,
# and `rust_test:facade` below is what shows the facade actually works.
desc "run the engine's Rust tests"
task :rust_test do
  sh "cargo", "test", "-p", "torobi-engine", *cargo_backend_flags, "--", "--test-threads=1"
end

namespace :rust_test do
  # The proof that the runtime is where the constraint is. Every test that
  # goes through the public Session runs at the harness's default
  # parallelism; before the runtime moved into the engine, this crashed.
  desc "run the engine's facade tests in parallel, which is the point of the runtime"
  task :facade do
    sh "cargo", "test", "-p", "torobi-engine", *cargo_backend_flags, "--lib", "session::"
  end
end

# The versioned artifacts a parity test is held to (docs/plan.md section
# 12). Committed, so the comparison runs on a machine that has never
# downloaded the model; regenerated deliberately, and failing closed when
# the checkpoint is not there rather than quietly writing an empty one.
namespace :oracle do
  RURI_V3_130M = File.expand_path(
    "~/.cache/huggingface/hub/models--cl-nagoya--ruri-v3-130m/snapshots"
  )

  # kohagi is the second implementation Torobi's forward is held to
  # (docs/plan.md 9.2): candle on the CPU, the same published weights, an
  # encoder whose output people already rely on. Its `tools/reference`
  # emitter reads kohagi's public API and changes nothing about it.
  KOHAGI = File.expand_path("../kohagi", __dir__)

  desc "record kohagi's forward pass on ruri-v3-130m, for test/oracle"
  task :forward do
    dir = ENV["RURI_V3_130M"] || Dir[File.join(RURI_V3_130M, "*")].max_by { File.mtime(_1) }
    raise "no ruri-v3-130m checkpoint (set RURI_V3_130M)" unless dir && File.directory?(dir)

    manifest = File.join(ENV.fetch("KOHAGI", KOHAGI), "tools/reference/Cargo.toml")
    raise "no kohagi at #{File.dirname(manifest, 2)} (set KOHAGI)" unless File.exist?(manifest)

    long = "駅前の駐輪場が不足しているため、増設を要望します。" * 30
    sh "cargo run --release --manifest-path #{manifest.shellescape} -- " \
       "--model-path #{File.join(dir, "model.safetensors").shellescape} " \
       "--tokenizer-path #{File.join(dir, "tokenizer.json").shellescape} " \
       "--out test/oracle/ruri-v3-130m.forward.json " \
       "#{"瑠璃も玻璃も照らせば光る".shellescape} #{"犬も歩けば棒に当たる".shellescape} #{long.shellescape}"
  end

  RERANKER_310M = File.expand_path(
    "~/.cache/huggingface/hub/models--cl-nagoya--ruri-v3-reranker-310m/snapshots"
  )

  desc "record what cl-nagoya/ruri-v3-130m holds, for test/oracle"
  task :ruri do
    dir = ENV["RURI_V3_130M"] || Dir[File.join(RURI_V3_130M, "*")].max_by { File.mtime(_1) }
    raise "no ruri-v3-130m checkpoint (set RURI_V3_130M)" unless dir && File.directory?(dir)

    sh "ruby tools/inventory.rb #{dir.shellescape} test/oracle/ruri-v3-130m.json"
  end

  # The one that needs no checkpoint on disk. A safetensors file says
  # what it holds in a header at the front of it, so an inventory of a
  # published model is a config.json and a byte range rather than the
  # gigabytes underneath (tools/inventory.rb).
  desc "record what Qwen/Qwen2.5-0.5B holds, for test/oracle (over the network)"
  task :qwen2 do
    sh RbConfig.ruby, "tools/inventory.rb", "Qwen/Qwen2.5-0.5B",
       "test/oracle/qwen2.5-0.5b.json"
  end

  # The numbers, from the implementation everyone else is held to. Needs
  # the weights (about 1GB) and a Python environment, so it is `uv run`
  # with the dependencies named on the command line rather than anything
  # installed here.
  desc "record what transformers answers for Qwen2.5-0.5B, for test/oracle"
  task :qwen2_forward do
    reference "Qwen/Qwen2.5-0.5B", "test/oracle/qwen2.5-0.5b.forward.json"
  end

  # The same model as mlx-lm publishes it at 4 bits (docs/qlora.md): what
  # the file holds, by name, shape and dtype, and what mlx-lm answers for
  # it. The second needs MLX, so a Mac or a CUDA machine.
  desc "record what mlx-community/Qwen2.5-0.5B-Instruct-4bit holds, for test/oracle"
  task :qwen2_4bit do
    sh RbConfig.ruby, "tools/inventory.rb", "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
       "test/oracle/qwen2.5-0.5b-instruct-4bit.json"
  end

  desc "record what mlx-lm answers for the 4-bit Qwen2.5-0.5B-Instruct, for test/oracle"
  task :qwen2_4bit_forward do
    sh "uv", "run", "--with", "mlx-lm", "python", "tools/qlora_reference.py",
       "--model", "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
       "--out", "test/oracle/qwen2.5-0.5b-instruct-4bit.forward.json"
  end

  # The same architecture as Qwen2 with two flags moved, which is the
  # claim `Models::Llama` makes and this is what holds it to it.
  desc "record what sbintuitions/sarashina2.2-0.5b holds, for test/oracle"
  task :sarashina do
    sh RbConfig.ruby, "tools/inventory.rb", "sbintuitions/sarashina2.2-0.5b",
       "test/oracle/sarashina2.2-0.5b.json"
  end

  desc "record what transformers answers for sarashina2.2-0.5b, for test/oracle"
  task :sarashina_forward do
    reference "sbintuitions/sarashina2.2-0.5b", "test/oracle/sarashina2.2-0.5b.forward.json"
  end

  # Behind a licence: the inventory sends the token `hf auth login`
  # leaves, and the reference needs one too.
  desc "record what google/gemma-3-270m holds, for test/oracle"
  task :gemma3 do
    sh RbConfig.ruby, "tools/inventory.rb", "google/gemma-3-270m",
       "test/oracle/gemma-3-270m.json"
  end

  desc "record what transformers answers for gemma-3-270m, for test/oracle"
  task :gemma3_forward do
    reference "google/gemma-3-270m", "test/oracle/gemma-3-270m.forward.json"
  end

  # The third member of the family the one description claims, and the
  # one that carries a scaled rope (§15.72). Behind Meta's licence, which
  # is reviewed by a person rather than granted on acceptance: until that
  # comes back the inventory answers 403, and there is no artifact to
  # record.
  desc "record what meta-llama/Llama-3.2-1B holds, for test/oracle"
  task :llama3 do
    sh RbConfig.ruby, "tools/inventory.rb", "meta-llama/Llama-3.2-1B",
       "test/oracle/llama-3.2-1b.json"
  end

  desc "record what transformers answers for Llama-3.2-1B, for test/oracle"
  task :llama3_forward do
    reference "meta-llama/Llama-3.2-1B", "test/oracle/llama-3.2-1b.forward.json"
  end

  desc "record what cl-nagoya/ruri-v3-reranker-310m holds, for test/oracle"
  task :reranker do
    dir = ENV["RURI_V3_RERANKER_310M"] ||
          Dir[File.join(RERANKER_310M, "*")].max_by { File.mtime(_1) }
    raise "no reranker checkpoint (set RURI_V3_RERANKER_310M)" unless dir && File.directory?(dir)

    sh "ruby tools/inventory.rb #{dir.shellescape} test/oracle/ruri-v3-reranker-310m.json"
  end

  # The rendering and tokenization a Jev Local checkpoint is served with,
  # recorded from the reference itself so the Ruby port can be held to the
  # same bytes (docs/plan.md section 15.58). Not part of `rake oracle`:
  # it needs a jev_local checkout and the tokenizer, which the others do
  # not.
  JEV_LOCAL = ENV.fetch("JEV_LOCAL", File.expand_path("../jev_local", __dir__))
  JEV_BASE = "sbintuitions/modernbert-ja-130m"
  JEV_REVISION = "28c180b16463ba6f3fa79b48756fbf21586fe23e"

  desc "record what jev_local renders and tokenizes, for test/oracle"
  task :jev_tokenizer do
    tokenizer = ENV.fetch("JEV_TOKENIZER", nil)
    unless tokenizer
      raise "set JEV_TOKENIZER to #{JEV_BASE}'s tokenizer.json " \
            "(from the Hub cache or `huggingface-cli download`)"
    end

    sh "uv", "run", "--with", "tokenizers", "python", "tools/jev_tokenizer_oracle.py",
       "--jev-local", JEV_LOCAL, "--tokenizer", tokenizer,
       "--model", JEV_BASE, "--revision", JEV_REVISION,
       "--out", "test/oracle/jev-tokenizer.json"
  end
end

desc "regenerate every oracle artifact"
task oracle: ["oracle:ruri", "oracle:reranker", "oracle:qwen2", "oracle:sarashina",
              "oracle:gemma3", "oracle:forward"]

# One decoder's numbers, from the implementation everyone else is held to.
# Needs the weights and a Python environment, so the dependencies are
# named on the command line rather than installed here.
#
# sentencepiece and protobuf are there for the tokenizer rather than the
# model: a checkpoint whose vocabulary is a `tokenizer.model` (sarashina2.2)
# is converted through them, where one with a `tokenizer.json` (Qwen2) is
# not. Torobi never tokenizes; this is only how the ids in the artifact
# are produced.
def reference(repo, out)
  sh "uv", "run", "--with", "transformers", "--with", "torch",
     "--with", "sentencepiece", "--with", "protobuf",
     "python", "tools/qwen2_reference.py", "--model", repo, "--out", out
end

# Moving the MLX pin to another release of takahashim/mlx-prebuilt.
#
#   rake mlx:pin          # whatever that repository released last
#   rake mlx:pin[v0.4.2]  # a release by name
#
# What it automates is transcription, which is the part a person does
# badly: it asks GitHub for the release, takes the asset and the digest
# GitHub computed, writes lib/torobi/mlx_prebuilt.json, and then fetches
# through the same code an install uses, so the download is verified
# against the digest that was just recorded. If those bytes are not those
# bytes, nothing is installed and the pin is left as it was.
#
# It stops there on purpose. What makes a pin trustworthy is a test run
# against it, and that is `rake`, and then a commit.
namespace :mlx do
  desc "pin MLX to a release of the prebuilt archive (default: the latest)"
  task :pin, [:tag] do |_task, args|
    require_relative "lib/torobi/mlx_prebuilt"
    require "json"
    require "net/http"

    pin = MlxPrebuilt.pin
    tag = args[:tag]
    api = "https://api.github.com/repos/#{pin.fetch("repo")}/releases/" \
          "#{tag ? "tags/#{tag}" : "latest"}"
    release = JSON.parse(fetch_json(api))
    # Only this machine's archive: the digest is checked against the bytes,
    # and only these bytes can be fetched and run here.
    #
    # The assets are read from the release's own list rather than from the
    # copy the tag lookup embeds: on 2026-09-23 that copy said a release had
    # no assets while its list held four.
    #
    # The platform key is coarse on purpose (mlx_prebuilt.rb), and an
    # archive may name a variant after it: `-linux-x86_64-cuda12.tar.gz` is
    # the `linux-x86_64` archive.
    platform = MlxPrebuilt.platform
    assets = JSON.parse(fetch_json(release.fetch("assets_url")))
    named = /-#{Regexp.escape(platform)}(-[a-z0-9]+)?\.tar\.gz\z/
    asset = assets.find { |a| a.fetch("name").match?(named) }
    unless asset
      abort "#{release["tag_name"]} has no .tar.gz asset for #{platform}; it holds " \
            "#{assets.map { |a| a["name"] }.join(", ")}"
    end
    digest = asset["digest"].to_s.delete_prefix("sha256:")
    abort "#{asset["name"]} carries no sha256 digest" if digest.empty?

    # The kernels on their own, where the release carries them: a platform
    # gem fetches this rather than the whole archive. Absent on Linux, whose
    # kernels are compiled at run time.
    kernels = assets.find do |a|
      a.fetch("name").match?(/-#{Regexp.escape(platform)}\.metallib\.tar\.gz\z/)
    end
    entry = { "asset" => asset.fetch("name"), "digest" => digest }
    if kernels
      kernel_digest = kernels["digest"].to_s.delete_prefix("sha256:")
      abort "#{kernels["name"]} carries no sha256 digest" if kernel_digest.empty?

      entry["metallib"] = { "asset" => kernels.fetch("name"), "digest" => kernel_digest }
    end

    was = pin.slice("release").merge(pin.dig("platforms", platform) || {})
    pin["release"] = release.fetch("tag_name")
    pin["platforms"] ||= {}
    pin["platforms"][platform] = entry

    # The pin is written before it is fetched, because the fetch reads it;
    # but a pin that does not survive its own check is put back. A wrong
    # or wrong-generation archive must leave the file as it was, since the
    # next `rake` is what would otherwise build against it.
    before = File.read("lib/torobi/mlx_prebuilt.json")
    begin
      write_pin(pin)
      # Through the same path an install takes, so the digest is checked
      # against the bytes rather than believed, and the generation is
      # checked against what the binding wants.
      MlxPrebuilt.ensure!(io: $stdout)
      said = MlxPrebuilt.manifest
      if said
        pin["mlx"] = said.fetch("mlx", pin["mlx"]).delete_prefix("v")
        pin["mlx_c"] = said.fetch("mlx-c", pin["mlx_c"]).delete_prefix("v")
        write_pin(pin)
      else
        warn "torobi: the archive has no MANIFEST.txt, so the versions are unchanged"
      end
    rescue MlxPrebuilt::Refused => e
      File.write("lib/torobi/mlx_prebuilt.json", before)
      abort "torobi: #{e.message}\nthe pin is unchanged"
    end

    now = pin.slice("release").merge(pin.fetch("platforms").fetch(platform))
    puts was == now ? "unchanged" : "pinned:"
    puts "  platform: #{platform}"
    now.each { |key, value| puts "  #{key}: #{value}" }
    %w[mlx mlx_c].each { |key| puts "  #{key}: #{pin[key]}" }
    puts "now run `rake`, and commit lib/torobi/mlx_prebuilt.json if it passes"
  end
end

def write_pin(pin)
  File.write("lib/torobi/mlx_prebuilt.json", "#{JSON.pretty_generate(pin)}\n")
end

# One GitHub API read, following its redirects and saying what went wrong
# in its own words (a rate limit is the usual answer).
def fetch_json(url, hops: 5)
  abort "#{url} redirects too far" if hops.zero?

  uri = URI.parse(url)
  response = Net::HTTP.get_response(uri)
  case response
  when Net::HTTPRedirection then fetch_json(response["location"], hops: hops - 1)
  when Net::HTTPSuccess then response.body
  else abort "#{url} answered #{response.code} #{response.message}: #{response.body[0, 200]}"
  end
end

# The parquet reader, which is its own gem in the same repository: no
# dependencies, no extension, and nothing of Torobi in it. It is here
# because it has one user, and it can be split out the day it has two.
namespace :parquet do
  desc "run the parquet reader's tests"
  task :test do
    sh RbConfig.ruby, "-Iparquet/lib", "-Iparquet/test", "parquet/test/parquet_test.rb"
  end

  # The files it is held to, made with pyarrow rather than borrowed from
  # somebody's dataset: what is tested is the format.
  desc "regenerate the parquet fixtures (needs uv)"
  task :fixtures do
    sh "uv", "run", "--with", "pyarrow", "python", "parquet/test/fixtures.py"
  end
end

# The engine held to exact arithmetic, through its command line
# (engine/check). Part of the default task: it is cheap, it is the only
# thing that runs the `torobi-engine` binary, and a check nobody runs is
# not a check.
namespace :engine do
  desc "run the engine's command line against a closed-form oracle"
  task :check do
    sh "cargo", "build", "-q", "-p", "torobi-engine", *cargo_backend_flags, "--bin", "torobi-engine"
    sh RbConfig.ruby, "engine/check/generate.rb"
    sh RbConfig.ruby, "engine/check/verify.rb"
  end
end

# The notices of the Rust crates each platform gem compiles in
# (licenses/README.md). Part of the default task, so that a Cargo.lock
# that moves a crate moves its notice in the same commit: `check` fails
# on a file that is out of date, and `write` brings it up to date.
namespace :licenses do
  desc "write licenses/rust-*.txt from Cargo.lock"
  task(:write) { sh RbConfig.ruby, "script/rust_notices.rb" }

  desc "check licenses/rust-*.txt against Cargo.lock"
  task(:check) { sh RbConfig.ruby, "script/rust_notices.rb", "--check" }
end

# M1's last exit condition (docs/plan.md section 9.1): the gem installs
# somewhere clean and takes a step there.
#
# Not part of `rake default`, because it builds the extension a second
# time from what `spec.files` ships rather than from `target/`, which is
# the point of it and also a few minutes. It is what to run before
# releasing, and after touching the gemspec, extconf.rb or the metallib's
# path.
desc "build the gem, install it into a directory of its own, and take a step there"
task :smoke do
  require "tmpdir"
  Dir.mktmpdir("torobi-smoke") do |dir|
    package = File.join(dir, "torobi.gem")
    home = File.join(dir, "gems")
    sh "gem build torobi.gemspec -o #{package.shellescape}"
    # Bundler is taken out of the environment rather than pointed
    # elsewhere. It reaches a child through several variables at once
    # (RUBYOPT, RUBYLIB, BUNDLE_*), and any one of them left behind puts
    # this checkout back on the load path, leaving the install untested.
    # tools/smoke.rb refuses that outright rather than passing quietly.
    require "bundler"
    Bundler.with_unbundled_env do
      ENV["GEM_HOME"] = ENV["GEM_PATH"] = home
      sh "gem", "install", package, "--no-document"
      sh RbConfig.ruby, "tools/smoke.rb"
    end
  end
end

Minitest::TestTask.create

# The lint, and what it is for: .rubocop.yml says which rules are on and
# why the rest are not. Guarded because a checkout without the
# development dependencies should still be able to compile.
begin
  require "rubocop/rake_task"
  RuboCop::RakeTask.new
rescue LoadError
  nil
end

task compile: [] # defined by RbSys::ExtensionTask above
task test: %i[compile metallib runtime_headers]

# The Ruby tests again, under line coverage. What it holds is that a
# refusal, a branch or a value object does not quietly stop being
# exercised; the subprocess layer does not appear in it, and is covered by
# the tests that spawn it, so the floor sits below the in-process figure
# rather than at it.
desc "run the Ruby tests under line coverage"
task coverage: %i[compile metallib runtime_headers] do
  sh RbConfig.ruby, "-Ilib", "-Itest", "tools/coverage.rb"
end

# Lint first: it is five seconds, and the rest is a compile. The suite
# runs plainly; the coverage gate is deliberately not here - it is a local
# guard (`rake coverage`) - because a file moving into `lib/torobi` moves
# the in-process figure under a floor that has to catch a file losing its
# tests, not a module that is mostly network and environment
# (`mlx_prebuilt.rb`). See JM-140.
DEFAULT = %w[test parquet:test rust_test rust_test:facade engine:check licenses:check].freeze
task default: (Rake::Task.task_defined?(:rubocop) ? ["rubocop", *DEFAULT] : DEFAULT)
