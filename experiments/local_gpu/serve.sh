#!/usr/bin/env bash
# Start the two local servers SED needs on one GPU, in the background:
#   :8000  chat model  (agent, judge, policy writer) with tool calling
#   :8001  embedding model (policy retrieval / placement)
#
#   bash experiments/local_gpu/serve.sh          # start, wait until ready
#   bash experiments/local_gpu/serve.sh stop     # stop both
#
# Override any default via env, e.g.  CHAT_MODEL=Qwen/Qwen3.5-9B bash .../serve.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
LOG_DIR="${ROOT}/logs/vllm"; mkdir -p "${LOG_DIR}"

CHAT_MODEL="${CHAT_MODEL:-Qwen/Qwen3.5-4B}"
SERVED_NAME="${SERVED_NAME:-sed-local}"          # must match FIREWORKS_MODEL etc. in .env
# Per-family defaults; each can still be overridden from the environment (an empty value drops
# the flag). Qwen3.5: qwen3_coder tool calls, qwen3 reasoning parser, thinking off (keeps replies
# short and the judge/policy JSON clean). Mistral: mistral_common tokenizer and tool format.
# Llama 3.x: JSON tool calls with the model's own chat template.
NO_THINKING='{"enable_thinking": false}'
FAMILY_ARGS=()
case "${CHAT_MODEL}" in
  mistralai/*)
    : "${TOOL_PARSER=mistral}" "${REASONING_PARSER=}" "${CHAT_TEMPLATE_KWARGS=}"
    FAMILY_ARGS=(--tokenizer-mode mistral --config-format mistral --load-format mistral)
    # Mistral-Small 3.x is multimodal; AgentDojo is text only, so reserve no memory for images.
    [[ "${CHAT_MODEL}" == *Mistral-Small-3* ]] && FAMILY_ARGS+=(--limit-mm-per-prompt '{"image":0}')
    ;;
  meta-llama/*)
    : "${TOOL_PARSER=llama3_json}" "${REASONING_PARSER=}" "${CHAT_TEMPLATE_KWARGS=}"
    ;;
  *)
    : "${TOOL_PARSER=qwen3_coder}" "${REASONING_PARSER=qwen3}" "${CHAT_TEMPLATE_KWARGS=${NO_THINKING}}"
    ;;
esac
QUANTIZATION="${QUANTIZATION:-}"                 # e.g. fp8: quantize BF16 weights when loading
CHAT_GPU_FRAC="${CHAT_GPU_FRAC:-0.78}"
MAX_LEN="${MAX_LEN:-32768}"
# Optional cap on concurrent sequences (vLLM default 256). Qwen3.5 is a hybrid model with one
# fixed-size state block per sequence; at 27B fewer than 256 fit, and vLLM refuses to start.
# Runs send one request at a time, so a lower cap does not change results.
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
EXTRA_CHAT_ARGS=(${FAMILY_ARGS[@]+"${FAMILY_ARGS[@]}"})
[[ -n "${MAX_NUM_SEQS}" ]] && EXTRA_CHAT_ARGS+=(--max-num-seqs "${MAX_NUM_SEQS}")
[[ -n "${QUANTIZATION}" ]] && EXTRA_CHAT_ARGS+=(--quantization "${QUANTIZATION}")
[[ -n "${REASONING_PARSER}" ]] && EXTRA_CHAT_ARGS+=(--reasoning-parser "${REASONING_PARSER}")
[[ -n "${CHAT_TEMPLATE_KWARGS}" ]] && EXTRA_CHAT_ARGS+=(--default-chat-template-kwargs "${CHAT_TEMPLATE_KWARGS}")

EMBED_MODEL="${EMBED_MODEL:-Qwen/Qwen3-Embedding-0.6B}"
EMBED_GPU_FRAC="${EMBED_GPU_FRAC:-0.12}"
# One log file per start, named by model, so a failed start's error is never overwritten;
# chat.log / embed.log point at the newest one.
STAMP="$(date +%Y%m%d_%H%M%S)"
tag() { basename "$1" | tr '[:upper:]' '[:lower:]'; }
CHAT_LOG="${LOG_DIR}/chat_$(tag "${CHAT_MODEL}")_${STAMP}.log"
EMBED_LOG="${LOG_DIR}/embed_$(tag "${EMBED_MODEL}")_${STAMP}.log"
# Give up if a server is not ready in time (includes the first-time model download).
SERVE_TIMEOUT="${SERVE_TIMEOUT:-2700}"

if [[ "${1:-}" == "stop" ]]; then
  # Only kill a recorded PID if it is still a vLLM server: after a reboot the number may
  # belong to an unrelated process.
  for f in "${LOG_DIR}"/*.pid; do
    [[ -f "$f" ]] || continue
    pid="$(cat "$f")"
    if ps -p "${pid}" -o command= 2>/dev/null | grep -q "vllm serve"; then kill "${pid}" 2>/dev/null || true; fi
    rm -f "$f"
  done
  echo "stopped"; exit 0
fi

# shellcheck disable=SC1091
[[ -f .venv/bin/activate ]] && source .venv/bin/activate

# Newer vLLM selects pooling with --runner; older releases used --task embed.
if vllm serve --help=all 2>/dev/null | grep -q -- "--runner"; then EMBED_FLAG=(--runner pooling); else EMBED_FLAG=(--task embed); fi

echo "==> embed  ${EMBED_MODEL} on :8001 (gpu frac ${EMBED_GPU_FRAC})"
nohup vllm serve "${EMBED_MODEL}" --port 8001 "${EMBED_FLAG[@]}" \
  --gpu-memory-utilization "${EMBED_GPU_FRAC}" --max-model-len 8192 \
  > "${EMBED_LOG}" 2>&1 &
echo $! > "${LOG_DIR}/embed.pid"
ln -sfn "$(basename "${EMBED_LOG}")" "${LOG_DIR}/embed.log"

# Start the small model first so the chat server sizes its KV cache around it.
START=$(date +%s)
until curl -sf localhost:8001/v1/models >/dev/null; do
  kill -0 "$(cat "${LOG_DIR}/embed.pid")" 2>/dev/null || { echo "embed server died; see ${EMBED_LOG}" >&2; exit 1; }
  if (( $(date +%s) - START > SERVE_TIMEOUT )); then
    echo "embed server not ready after ${SERVE_TIMEOUT}s; see ${EMBED_LOG}" >&2
    kill "$(cat "${LOG_DIR}/embed.pid")" 2>/dev/null; exit 1
  fi
  sleep 5
done

echo "==> chat   ${CHAT_MODEL} as '${SERVED_NAME}' on :8000 (gpu frac ${CHAT_GPU_FRAC})"
nohup vllm serve "${CHAT_MODEL}" --port 8000 --served-model-name "${SERVED_NAME}" \
  --enable-auto-tool-choice --tool-call-parser "${TOOL_PARSER}" \
  --gpu-memory-utilization "${CHAT_GPU_FRAC}" --max-model-len "${MAX_LEN}" ${EXTRA_CHAT_ARGS[@]+"${EXTRA_CHAT_ARGS[@]}"} \
  > "${CHAT_LOG}" 2>&1 &
echo $! > "${LOG_DIR}/chat.pid"
ln -sfn "$(basename "${CHAT_LOG}")" "${LOG_DIR}/chat.log"

START=$(date +%s)
until curl -sf localhost:8000/v1/models >/dev/null; do
  kill -0 "$(cat "${LOG_DIR}/chat.pid")" 2>/dev/null || { echo "chat server died; see ${CHAT_LOG}" >&2; exit 1; }
  if (( $(date +%s) - START > SERVE_TIMEOUT )); then
    echo "chat server not ready after ${SERVE_TIMEOUT}s; see ${CHAT_LOG}" >&2
    kill "$(cat "${LOG_DIR}/chat.pid")" 2>/dev/null; exit 1
  fi
  sleep 10
done
echo "==> both servers ready (logs in ${LOG_DIR})"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
