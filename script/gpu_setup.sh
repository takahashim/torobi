#!/usr/bin/env bash
# Sets up a fresh Ubuntu 22.04 / 24.04 machine (a rented GPU VM) to run
# script/gpu_bench.sh: build tools, libclang, Vulkan, an NVIDIA driver if
# there is none, Ruby (rbenv) and Rust (rustup), and the `hf` command.
#
#   git clone https://github.com/takahashim/torobi && cd torobi
#   script/gpu_setup.sh            # as a user with sudo; safe to run again
#
# If it installs an NVIDIA driver it stops and asks for a reboot: run it
# again afterwards. Afterwards, open a new shell (or `source ~/.profile`)
# before script/gpu_bench.sh, so the new PATH is in force.
#
# Not for containers (RunPod and the like): there the host owns the driver,
# and Vulkan may not be passed through at all (docs/wgpu.md).

set -euo pipefail

say() { printf '\n== %s\n' "$*"; }
SUDO=""
[ "$(id -u)" -eq 0 ] || SUDO="sudo"

say "packages"
$SUDO apt-get update -y
$SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  build-essential git curl ca-certificates pkg-config autoconf \
  libssl-dev libyaml-dev zlib1g-dev libffi-dev libreadline-dev \
  libclang-dev clang libxext6 libx11-6 \
  vulkan-tools libvulkan1 mesa-vulkan-drivers \
  python3 python3-venv ubuntu-drivers-common

say "NVIDIA driver"
if command -v nvidia-smi > /dev/null && nvidia-smi > /dev/null 2>&1; then
  echo "driver present: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
else
  if lspci 2>/dev/null | grep -qi nvidia; then
    echo "an NVIDIA GPU and no working driver: installing the recommended one"
    $SUDO ubuntu-drivers install
    echo
    echo "A reboot is needed. Run: sudo reboot"
    echo "Then run script/gpu_setup.sh again."
    exit 0
  fi
  echo "no NVIDIA GPU found (lspci); skipping the driver"
fi

say "Vulkan sees"
vulkaninfo --summary 2>/dev/null | grep -E "deviceName|deviceType" || echo "vulkaninfo shows nothing"
if command -v nvidia-smi > /dev/null && ! vulkaninfo --summary 2>/dev/null | grep -E "deviceType" | grep -qv "PHYSICAL_DEVICE_TYPE_CPU"; then
  echo
  echo "The driver works but Vulkan sees no GPU. The graphics libraries may be missing:"
  echo "  dpkg -l | grep libnvidia-gl      then: sudo apt-get install -y libnvidia-gl-<same major as the driver>"
fi

say "Rust"
if ! command -v rustc > /dev/null && [ ! -x "$HOME/.cargo/bin/rustc" ]; then
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
# shellcheck disable=SC1091
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
rustc --version

say "Ruby (rbenv)"
if [ ! -d "$HOME/.rbenv" ]; then
  git clone --depth 1 https://github.com/rbenv/rbenv.git "$HOME/.rbenv"
  git clone --depth 1 https://github.com/rbenv/ruby-build.git "$HOME/.rbenv/plugins/ruby-build"
fi
export PATH="$HOME/.rbenv/bin:$HOME/.rbenv/shims:$PATH"
eval "$(rbenv init - bash)"
# The newest 3.4.x the installed ruby-build knows: the gemspec asks for 3.3+.
want="$(rbenv install -l 2>/dev/null | grep -E '^3\.4\.[0-9]+$' | tail -1)"
[ -n "$want" ] || { echo "ruby-build knows no 3.4.x"; exit 1; }
rbenv versions --bare | grep -qx "$want" || rbenv install "$want"
rbenv global "$want"
ruby -v
gem install bundler --no-document > /dev/null

say "hf command"
if [ ! -x "$HOME/.local/bin/hf" ]; then
  python3 -m venv "$HOME/.hf-venv"
  "$HOME/.hf-venv/bin/pip" install -q -U "huggingface_hub[cli]"
  mkdir -p "$HOME/.local/bin"
  ln -sf "$HOME/.hf-venv/bin/hf" "$HOME/.local/bin/hf"
fi

say "PATH for later shells"
marker="# torobi gpu_setup"
if ! grep -q "$marker" "$HOME/.profile" 2>/dev/null; then
  cat >> "$HOME/.profile" <<PROFILE
$marker
export PATH="\$HOME/.local/bin:\$HOME/.cargo/bin:\$HOME/.rbenv/bin:\$HOME/.rbenv/shims:\$PATH"
PROFILE
fi

say "done"
echo "Open a new shell (or: source ~/.profile), then: script/gpu_bench.sh results"
