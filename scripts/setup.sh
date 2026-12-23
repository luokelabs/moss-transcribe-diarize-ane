#!/bin/bash
# One-time setup: Python venv, ANEMLL Forge (Swift bridge to Core AI) at the tested commit, bridge build.
#   scripts/setup.sh [--gpu] [--bench]
#     --gpu     also install mlx + mlx-lm for the GPU baseline (gpu_mlx.py) and export/encoder_mlx.py
#     --bench   also clone luokelabs/luoke-bench (voice sets + scorer) for eval/ and the encoder calibration
#   env PYTHON=/path/to/python3.13 picks the interpreter; otherwise python3.13 on PATH or uv
set -euo pipefail
cd "$(dirname "$0")/.."
FORGE_URL=https://github.com/Anemll/anemll-forge.git
FORGE_COMMIT=703131ebaa8fb43180926e2fbe4480ceaa445bdf
GPU=0; BENCH=0
for a in "$@"; do case $a in --gpu) GPU=1;; --bench) BENCH=1;; *) echo "unknown option $a" >&2; exit 2;; esac; done

if [ ! -d .venv ]; then
  PY=${PYTHON:-$(command -v python3.13 || true)}
  if [ -n "$PY" ]; then "$PY" -m venv .venv
  elif command -v uv >/dev/null; then uv venv -q --seed --python 3.13 .venv
  else echo "Python 3.13 not found: brew install python@3.13, or install uv, or set PYTHON=/path/to/python3.13" >&2; exit 1; fi
fi
.venv/bin/pip install -q -U pip
.venv/bin/pip install -q -r requirements.txt
[ $GPU = 1 ] && .venv/bin/pip install -q mlx==0.32.4 mlx-lm

mkdir -p third_party
[ -d third_party/anemll-forge/.git ] || git clone -q "$FORGE_URL" third_party/anemll-forge
git -C third_party/anemll-forge fetch -q origin
git -C third_party/anemll-forge checkout -q "$FORGE_COMMIT"
bash third_party/anemll-forge/coreai/swift_bridge/build.sh > /dev/null
if [ $BENCH = 1 ]; then
  [ -d third_party/luoke-bench/.git ] || git clone -q https://github.com/luokelabs/luoke-bench.git third_party/luoke-bench
fi
echo "setup done"
