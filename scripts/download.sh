#!/usr/bin/env bash
# Downloads the NVFP4 target (46.9 GB) and the DFlash2 drafter (0.8 GB), and pulls the pinned SGLang image.
# No Hugging Face login needed.
set -euo pipefail
MODELS_DIR=${MODELS_DIR:-$HOME/qwen4}
IMAGE=${IMAGE:-lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf}
mkdir -p "$MODELS_DIR"
if ! command -v hf >/dev/null; then
  python3 -m venv "$MODELS_DIR/.hf-venv"
  "$MODELS_DIR/.hf-venv/bin/pip" -q install huggingface_hub
  PATH="$MODELS_DIR/.hf-venv/bin:$PATH"
fi
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$MODELS_DIR/Qwen4-35B-A3B-NVFP4"
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$MODELS_DIR/Qwen4-35B-A3B-Dflash2"
# LEAN=1: also my Lean checkpoint (~42 GB) for PROFILE=lean.
if [[ ${LEAN:-0} == 1 ]]; then
  hf download sojufx/Qwen4-35B-A3B-Lean-NVFP4 --local-dir "$MODELS_DIR/Qwen4-35B-A3B-Lean-NVFP4"
fi
docker pull --platform linux/arm64 "$IMAGE"
echo "Done. Next: ./start.sh"
