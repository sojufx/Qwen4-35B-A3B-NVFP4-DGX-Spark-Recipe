#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 + DFlash2 on one DGX Spark (GB10) with SGLang.
# This is the exact flag set I run in production. All settings can be overridden with env vars.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODELS_DIR=${MODELS_DIR:-$HOME/qwen4}
# PROFILE=lossless (default): RadixArk's checkpoint as published.
# PROFILE=fast: the BF16 dense projections converted to MXFP8 by scripts/mx8_convert.py --stage B (lossy; see README).
# PROFILE=fastest (what I run): fast + MXFP8 output head (--stage C) + MXFP8 drafter gate/up (scripts/mx8_draft_convert.py),
#   the SGLang patches in patches/sglang/ (hot-token draft head + learned verify cutoff from Alssndr0, GB10 kernel tiles),
#   and my GB10 kernel-tactic file (tuning/) seeded so the MXFP8 GEMMs use fast tactics.
# PROFILE=lean (what I run now): fastest with my sojufx/Qwen4-35B-A3B-Lean-NVFP4 checkpoint (about half the thinking; v3 uses NVIDIA's NVFP4 experts).
#   Download it with LEAN=1 ./scripts/download.sh; it already contains the MXFP8 dense layers and output head.
PROFILE=${PROFILE:-lossless}
DRAFT_DIR_DEFAULT=$MODELS_DIR/Qwen4-35B-A3B-Dflash2
case $PROFILE in
  lossless) TARGET_DIR=${TARGET_DIR:-$MODELS_DIR/Qwen4-35B-A3B-NVFP4} ;;
  fast) TARGET_DIR=${TARGET_DIR:-$MODELS_DIR/Qwen4-35B-A3B-NVFP4-MXFP8} ;;
  fastest|lean)
    if [[ $PROFILE == lean ]]; then TARGET_DIR=${TARGET_DIR:-$MODELS_DIR/Qwen4-35B-A3B-Lean-NVFP4}
    else TARGET_DIR=${TARGET_DIR:-$MODELS_DIR/Qwen4-35B-A3B-NVFP4-MXFP8-head}; fi
    DRAFT_DIR_DEFAULT=$MODELS_DIR/Qwen4-35B-A3B-Dflash2-MXFP8-gateup ;;
  *) echo "PROFILE must be lossless, fast, fastest or lean" >&2; exit 2 ;;
esac
DRAFT_DIR=${DRAFT_DIR:-$DRAFT_DIR_DEFAULT}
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
# The converted checkpoint mixes NVFP4 experts with MXFP8 dense layers. "unquant" keeps the target's quant config off the
# drafter; in fastest, the patched dflash.py reads the drafter's own gate/up MXFP8 manifest from its config.json.
[[ $PROFILE != lossless ]] && args+=(--quantization modelopt_mixed --speculative-draft-model-quantization unquant)

cmd=(docker run -d --name "$NAME" --restart "$RESTART_POLICY" --gpus all --network host --ipc host
  --ulimit memlock=-1 --ulimit stack=67108864
  -e HF_HUB_OFFLINE=1 -e TORCH_CUDA_ARCH_LIST=12.1a -e FLASHINFER_CUDA_ARCH_LIST=12.1a -e CUTE_DSL_ARCH=sm_121a
  -v "$TARGET_DIR:/models/target:ro" -v "$DRAFT_DIR:/models/draft:ro" -v "$CACHE_DIR:/root/.cache")
prestart=()
if [[ $IMAGE_FIX == 1 ]]; then
  cmd+=(-v "$SCRIPT_DIR/scripts/sglang_image_fix.py:/opt/sglang_image_fix.py:ro")
  prestart+=('python3 /opt/sglang_image_fix.py')
fi
if [[ $PROFILE == fastest || $PROFILE == lean ]]; then
  # SGLang keys its FlashInfer tactic file by model path, quantization and parallel layout; with this script's flags on
  # the pinned image that is the path below. Without the seed, the small-batch MXFP8 GEMMs fall back to a default tactic
  # that is slower than BF16. Copied on every start, so a re-tune can never leave a slower file behind.
  TACTICS=/root/.cache/sglang/flashinfer/autotune/0.7.4/sm121/99e8ce65f11a137a/rank_tp0_pp0_dp0.json
  cmd+=(-v "$SCRIPT_DIR/tuning/flashinfer-autotune-gb10.json:/opt/tactics-seed.json:ro")
  # Every file under patches/sglang/ replaces (or adds) the file at the same path in the image's SGLang tree:
  # MXFP8 drafter loading, hot-token draft head and learned verify cutoff (Alssndr0), HC mix tile, Marlin verify tile.
  while IFS= read -r -d '' f; do
    cmd+=(-v "$f:/sgl-workspace/sglang/${f#"$SCRIPT_DIR/patches/sglang/"}:ro")
  done < <(find "$SCRIPT_DIR/patches/sglang" -type f \( -name '*.py' -o -name '*.cuh' \) -print0 | sort -z)
  # Hot-token list and verify-cutoff predictor (token ids and a few small weight tensors; loaded with weights_only=True).
  cmd+=(-v "$SCRIPT_DIR/data/hot49152_mix.pt:/opt/qwen-alss/hot.pt:ro" -v "$SCRIPT_DIR/data/vl3_models.pt:/opt/qwen-alss/vl3.pt:ro"
    -e SGLANG_DFLASH_HOT_TOKENS=/opt/qwen-alss/hot.pt -e SGLANG_CAMPAIGN_VL3_MODEL=/opt/qwen-alss/vl3.pt
    -e SGLANG_CAMPAIGN_VL1_TAU="${VL1_TAU:-0.11}")
  prestart+=("mkdir -p $(dirname $TACTICS) && cp /opt/tactics-seed.json $TACTICS")
fi
if (( ${#prestart[@]} )); then
  joined=$(printf '%s && ' "${prestart[@]}")
  cmd+=(--entrypoint bash "$IMAGE" -c "${joined}exec python3 \"\$@\"" _ "${args[@]}" "$@")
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
