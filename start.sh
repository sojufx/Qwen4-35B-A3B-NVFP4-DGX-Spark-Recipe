#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 + DFlash2 on one DGX Spark (GB10) with SGLang.
# This is the exact flag set I run in production. All settings can be overridden with env vars.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODELS_DIR=${MODELS_DIR:-$HOME/qwen4}
# PROFILE=lossless (default): RadixArk's checkpoint as published. PROFILE=fast: the same checkpoint with the BF16 dense
# projections converted to MXFP8 by scripts/mx8_convert.py (lossy; see README).
PROFILE=${PROFILE:-lossless}
case $PROFILE in
  lossless) TARGET_DIR=${TARGET_DIR:-$MODELS_DIR/Qwen4-35B-A3B-NVFP4} ;;
  fast) TARGET_DIR=${TARGET_DIR:-$MODELS_DIR/Qwen4-35B-A3B-NVFP4-MXFP8} ;;
  *) echo "PROFILE must be lossless or fast" >&2; exit 2 ;;
esac
DRAFT_DIR=${DRAFT_DIR:-$MODELS_DIR/Qwen4-35B-A3B-Dflash2}
# lmsysorg/sglang Qwen4 day-0 image, linux/arm64, pinned by digest (SGLang 0.5.24.dev1+gcd1dc28).
IMAGE=${IMAGE:-lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf}
NAME=${NAME:-qwen4-sglang}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
SERVED_NAME=${SERVED_NAME:-qwen4-35b-a3b-nvfp4}
CONTEXT_LENGTH=${CONTEXT_LENGTH:-262144}
MAX_RUNNING=${MAX_RUNNING:-4}
MEM_FRACTION=${MEM_FRACTION:-0.65}
DRAFT_BLOCK=${DRAFT_BLOCK:-8}
PREFILL_CHUNK=${PREFILL_CHUNK:-8192}
# Prefix (radix) cache: agent turns reuse the shared history. 1024 = how often linear-attention state is checkpointed.
MAMBA_TRACK=${MAMBA_TRACK:-1024}
# 3 = also checkpoint state at prefill chunk boundaries, so an exact repeat of a prompt is cached too (2 = SGLang default).
CACHE_LEVEL=${CACHE_LEVEL:-3}
# 1 = scheduler sleeps when idle: one busy-polling CPU core (~100%) drops to ~2%, so the fan can rest. No measured decode loss.
SLEEP_ON_IDLE=${SLEEP_ON_IDLE:-1}
# 1 = enforce a per-request thinking budget ("custom_params": {"thinking_budget": N}); without it SGLang ignores the budget.
STRICT_THINKING=${STRICT_THINKING:-1}
# 1 = before start, drop SGLang's legacy "<image>" text alias, which breaks image turns in agent chats (scripts/sglang_image_fix.py).
IMAGE_FIX=${IMAGE_FIX:-1}
RESTART_POLICY=${RESTART_POLICY:-unless-stopped}
CACHE_DIR=${CACHE_DIR:-$MODELS_DIR/cache-sglang}

if [[ $(find "$TARGET_DIR" -maxdepth 1 -name 'model-*-of-00011.safetensors' | wc -l) -ne 11 ]]; then
  echo "Target checkpoint incomplete in $TARGET_DIR (run ./scripts/download.sh)" >&2
  exit 1
fi
[[ -s $DRAFT_DIR/config.json && -s $DRAFT_DIR/model.safetensors ]] || {
  echo "DFlash2 drafter missing in $DRAFT_DIR (run ./scripts/download.sh)" >&2
  exit 1
}
mkdir -p "$CACHE_DIR"

args=(
  -m sglang.launch_server
  --model-path /models/target --trust-remote-code --tp-size 1
  --served-model-name "$SERVED_NAME" --host "$HOST" --port "$PORT"
  --context-length "$CONTEXT_LENGTH" --max-running-requests "$MAX_RUNNING"
  --mem-fraction-static "$MEM_FRACTION" --kv-cache-dtype bf16
  --reasoning-parser qwen4 --tool-call-parser qwen4
  --cuda-graph-max-bs-decode "$MAX_RUNNING" --chunked-prefill-size "$PREFILL_CHUNK"
  --qsa-indexer-dtype fp8_e4m3
  --enable-cache-report --mamba-track-interval "$MAMBA_TRACK" --hybrid-cache-checkpoints-level "$CACHE_LEVEL"
  --enable-linear-replayssm-spec
  --speculative-algorithm DFLASH --speculative-draft-model-path /models/draft
  --speculative-dflash-block-size "$DRAFT_BLOCK" --speculative-draft-kv-cache-dtype bf16
  --speculative-use-block-verification
  --no-ple-offload-embedding
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer
  --mamba-ssm-dtype bfloat16
)
[[ $SLEEP_ON_IDLE == 1 ]] && args+=(--sleep-on-idle)
[[ $STRICT_THINKING == 1 ]] && args+=(--enable-strict-thinking)
# The converted checkpoint mixes NVFP4 experts with MXFP8 dense layers; keep the BF16 drafter unquantized.
[[ $PROFILE == fast ]] && args+=(--quantization modelopt_mixed --speculative-draft-model-quantization unquant)

cmd=(docker run -d --name "$NAME" --restart "$RESTART_POLICY" --gpus all --network host --ipc host
  --ulimit memlock=-1 --ulimit stack=67108864
  -e HF_HUB_OFFLINE=1 -e TORCH_CUDA_ARCH_LIST=12.1a -e FLASHINFER_CUDA_ARCH_LIST=12.1a -e CUTE_DSL_ARCH=sm_121a
  -v "$TARGET_DIR:/models/target:ro" -v "$DRAFT_DIR:/models/draft:ro" -v "$CACHE_DIR:/root/.cache")
if [[ $IMAGE_FIX == 1 ]]; then
  cmd+=(-v "$SCRIPT_DIR/scripts/sglang_image_fix.py:/opt/sglang_image_fix.py:ro" --entrypoint bash "$IMAGE"
    -c 'python3 /opt/sglang_image_fix.py && exec python3 "$@"' _ "${args[@]}" "$@")
else
  cmd+=(--entrypoint python3 "$IMAGE" "${args[@]}" "$@")
fi

if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf '%q ' "${cmd[@]}"; echo
  exit 0
fi
docker rm "$NAME" >/dev/null 2>&1 || true
"${cmd[@]}"
echo "Started $NAME. First boot takes several minutes (weights, JIT, CUDA graphs)."
echo "Ready when: curl -s http://$HOST:$PORT/v1/models   |   logs: docker logs -f $NAME"
