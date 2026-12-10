#!/usr/bin/env bash
# What the wgpu backend does on this machine's GPU: is it the GPU you meant,
# does the suite pass, how fast is the GEMM, how long does a training step
# take. Written for a rented NVIDIA box (docs/wgpu.md leaves NVIDIA's Vulkan
# unmeasured), and works on any Linux with Vulkan.
#
#   script/gpu_bench.sh [out_dir]          from the root of a checkout
#   SKIP_TESTS=1 script/gpu_bench.sh       skip `rake` (a few minutes)
#   QWEN_DIR=... MODERNBERT_DIR=...        checkpoints already on disk
#
# On a fresh Ubuntu VM, script/gpu_setup.sh installs all of the following.
#
# Needs: Ruby 3.3+ with bundler, Rust, a Vulkan driver that shows the GPU
# (`vulkaninfo --summary`). In a container the driver needs
# NVIDIA_DRIVER_CAPABILITIES to include `graphics`, or Vulkan sees no GPU.
# libclang (apt: libclang-dev clang) is needed to build the extension, and
# on a bare container libxext6 libx11-6 for NVIDIA's Vulkan driver to load.
# A failed preflight stops early; IGNORE_PREFLIGHT=1 goes on anyway.
# Models come from the Hugging Face Hub (`hf`, installed if missing) unless
# the two directories are given.
#
# Every step logs into out_dir and a failed step does not stop the rest, so
# an interrupted spot instance leaves what finished. Nothing else should be
# using the GPU while this runs: a step's time is only as good as the quiet.

set -u
cd "$(dirname "$0")/.."
out="${1:-gpu-bench-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$out"
export TOROBI_BACKEND=wgpu
say() { printf '\n== %s\n' "$*" | tee -a "$out/progress.txt"; }

say "environment"
{
  date -u
  git rev-parse --short HEAD 2>/dev/null
  uname -a
  ruby -v
  rustc --version
  nvidia-smi 2>&1 || echo "no nvidia-smi"
  vulkaninfo --summary 2>&1 | grep -E "deviceName|deviceType|driverName|driverInfo|apiVersion" || echo "no vulkaninfo"
} > "$out/env.txt" 2>&1
cat "$out/env.txt"

say "preflight"
# Both of these used to be found only after minutes of compiling.
if ! ldconfig -p 2>/dev/null | grep -q 'libclang' && ! ls /usr/lib/llvm-*/lib/libclang*.so* > /dev/null 2>&1; then
  echo "no libclang (bindgen needs it): apt-get install -y libclang-dev clang" | tee -a "$out/progress.txt"
  exit 1
fi
if command -v vulkaninfo > /dev/null; then
  if ! vulkaninfo --summary 2>/dev/null | grep -E "deviceType" | grep -qv "PHYSICAL_DEVICE_TYPE_CPU"; then
    cat <<MSG | tee -a "$out/progress.txt"
Vulkan sees no hardware GPU (only a software one). On a container with an NVIDIA GPU:
  - NVIDIA_DRIVER_CAPABILITIES must include graphics (all, or compute,utility,graphics), set on the pod/template
  - the driver's Vulkan files must be in the container:
      ls /usr/share/vulkan/icd.d /etc/vulkan/icd.d      (nvidia_icd.json)
      ldconfig -p | grep -E 'libGLX_nvidia|libnvidia-glvkspirv'
  - if the driver library is there but the loader skips it, a dependency is missing:
      ldd /lib/x86_64-linux-gnu/libGLX_nvidia.so.0 | grep 'not found'
      (a bare container lacks libXext.so.6: apt-get install -y libxext6 libx11-6)
  - if libGLX_nvidia.so.0 is there but no nvidia_icd.json, write one:
      mkdir -p /etc/vulkan/icd.d && echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}' > /etc/vulkan/icd.d/nvidia_icd.json
  - if the library is missing, install the driver's GL package at the same version as nvidia-smi
    (libnvidia-gl-<major>), then check again with vulkaninfo --summary
MSG
    [ -n "${IGNORE_PREFLIGHT:-}" ] || exit 2
  fi
fi

say "compile"
bundle install --quiet > "$out/bundle.log" 2>&1
bundle exec rake compile > "$out/compile.log" 2>&1 || { tail -20 "$out/compile.log"; echo "compile failed" | tee -a "$out/progress.txt"; exit 1; }

say "which GPU"
device="$(bundle exec ruby -Ilib -rtorobi -e 'puts Torobi::Provenance.runtime.dig("engine", "device")' 2>&1 | tail -1)"
echo "$device" | tee "$out/device.txt"
case "$device" in
  *llvmpipe*|*lavapipe*|*"no Vulkan"*|*"no "*" GPU found"*|"")
    echo "this is not a hardware GPU. In a container, set NVIDIA_DRIVER_CAPABILITIES=all (or compute,utility,graphics)" \
         "and install libvulkan1 + vulkan-tools, then check vulkaninfo --summary." | tee -a "$out/progress.txt"
    exit 2 ;;
esac

if [ -z "${SKIP_TESTS:-}" ]; then
  say "rake (the whole suite)"
  bundle exec rake > "$out/rake.log" 2>&1
  echo "rake exit $?" | tee -a "$out/progress.txt"
  grep -E "runs,|^test result|offenses|engine check|FAILED|Failure|Error:" "$out/rake.log" | head -30 | tee "$out/rake-summary.txt"
fi

say "GEMM throughput"
cargo test --release -p torobi-engine --no-default-features --features wgpu \
  gemm_throughput_at_training_shapes -- --ignored --nocapture > "$out/gemm.log" 2>&1
grep -E "^gemm " "$out/gemm.log" | tee "$out/gemm.txt"

say "checkpoints"
fetch() { hf download "$1" --quiet 2>>"$out/hf.log" | tail -1; }
if [ -z "${QWEN_DIR:-}" ] || [ -z "${MODERNBERT_DIR:-}" ]; then
  command -v hf > /dev/null || pip install -q -U huggingface_hub > "$out/pip.log" 2>&1
fi
QWEN_DIR="${QWEN_DIR:-$(fetch Qwen/Qwen2.5-0.5B)}"
MODERNBERT_DIR="${MODERNBERT_DIR:-$(fetch cl-nagoya/ruri-v3-130m)}"
echo "qwen: $QWEN_DIR" | tee -a "$out/progress.txt"
echo "modernbert: $MODERNBERT_DIR" | tee -a "$out/progress.txt"

step() { # case dir
  bundle exec ruby bench/step.rb "$1" "$2" 2>&1 | tail -1
}
say "training steps (rows 8, seq 128, 10 steps after a warm-up)"
for round in 1 2; do
  for pair in "qwen-f32 $QWEN_DIR" "qwen-bf16 $QWEN_DIR" "modernbert $MODERNBERT_DIR"; do
    set -- $pair
    step "$1" "$2" | tee -a "$out/steps.jsonl"
  done
done

say "where the time goes (TOROBI_WGPU_TRACE=gpu)"
for pair in "qwen-f32 $QWEN_DIR" "modernbert $MODERNBERT_DIR"; do
  set -- $pair
  TOROBI_WGPU_TRACE=gpu bundle exec ruby bench/step.rb "$1" "$2" --steps 1 > /dev/null 2> "$out/trace-$1.txt"
  ruby script/gpu_trace_summary.rb "$out/trace-$1.txt" 15 | tee "$out/trace-$1-summary.txt"
done

say "done: $out"
tar -czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")" 2>/dev/null && echo "$out.tar.gz"
