#!/usr/bin/env bash
# Compile native sm_120 code. Needs nvcc; never autodetects the local GPU.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
build="${1:-$root/build-sm120}"
command -v nvcc >/dev/null || { echo "nvcc not found: build in molab or the manual CI job" >&2; exit 1; }
nvcc --version
cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120-real \
  -DCMAKE_CUDA_FLAGS="-ffile-prefix-map=$root=."
cmake --build "$build" --parallel "${JOBS:-2}"
"$root/scripts/inspect_binary.sh" "$build/libatalla_cuda.so"
