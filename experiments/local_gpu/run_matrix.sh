#!/usr/bin/env bash
# Model-size study: for each model, serve it, run the pre-flight checks, then N repetitions of
# the full SED run plus the baselines (sed-benign, nodefense-benign, nodefense-attack).
#
#   setsid nohup bash experiments/local_gpu/run_matrix.sh > experiments/agentdojo/logs/matrix_nohup.out 2>&1 < /dev/null &
#
# Each repetition is its own pipeline name (<model-slug>-r<i>), so it starts from empty SED
# memory and writes separate results. Finished repetitions are skipped on a rerun, so the
# script can simply be started again after an interruption. A model whose server or checks
# fail is recorded as failed and skipped; the next model still runs.
#
# Starts with a pre-flight pass: every pending model is loaded once and checked (look for
# "PREFLIGHT OK" in the matrix log about an hour after launch).
#
# PARALLEL=N runs N repetitions of a model at once against the same servers (default 1).
# PREFLIGHT_ONLY=1 stops after the pre-flight pass (load + both checks for every pending model).
# Each repetition gets its own pipeline name through SED_RUN_PIPELINE, so their results and
# memories never mix; .env is not edited.
#
# MODELS lines are "model|precision|chat GPU fraction|serve settings"; the optional fourth
# field holds VAR=value pairs for serve.sh (e.g. MAX_NUM_SEQS=128 TOOL_PARSER=llama3_json).
#
# Records one JSON line per repetition in experiments/agentdojo/logs/matrix_manifest.jsonl
# (model, precision, vLLM dtype/quantization, GPU, memory, wall time). Aggregate with
#   python experiments/local_gpu/aggregate.py
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
LOG_DIR="${ROOT}/experiments/agentdojo/logs"
DONE_DIR="${LOG_DIR}/matrix_done"
MANIFEST="${LOG_DIR}/matrix_manifest.jsonl"
mkdir -p "${DONE_DIR}"
MATRIX_LOG="${LOG_DIR}/matrix_$(date +%Y%m%d_%H%M%S).log"

PY="${PYTHON:-${ROOT}/.venv/bin/python}"
RUNS="${RUNS:-5}"
PARALLEL="${PARALLEL:-1}"
# model | precision label | chat GPU memory fraction. Fast models first so results arrive early.
MODELS="${MODELS:-Qwen/Qwen3.5-4B|BF16|0.78
Qwen/Qwen3.5-35B-A3B-GPTQ-Int4|INT4-GPTQ|0.78
Qwen/Qwen3.5-9B|BF16|0.78
Qwen/Qwen3.5-27B-GPTQ-Int4|INT4-GPTQ|0.84|MAX_NUM_SEQS=128}"

say() { echo "$(date '+%F %T') $*" | tee -a "${MATRIX_LOG}"; }

record() {  # pipeline model precision run status seconds
  "${PY}" - "$@" "${MANIFEST}" <<'EOF'
import json, subprocess, sys, time, re
from pathlib import Path
pipeline, model, precision, run, status, seconds, manifest = sys.argv[1:8]
def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""
log = Path("logs/vllm/chat.log")
text = log.read_text(errors="replace") if log.exists() else ""
dtype = re.search(r"dtype=([\w.]+)", text)
quant = re.search(r"quantization=([\w]+)", text)
row = {
    "pipeline": pipeline, "model": model, "precision": precision, "run": int(run),
    "status": status, "seconds": int(seconds), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "vllm_dtype": dtype.group(1) if dtype else None,
    "vllm_quantization": quant.group(1) if quant else None,
    "vllm_version": sh(".venv/bin/python -c 'import vllm; print(vllm.__version__)'") or None,
    "gpu": sh("nvidia-smi --query-gpu=name --format=csv,noheader") or None,
    "gpu_mem_used_mb": sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits") or None,
}
with open(manifest, "a") as f:
    f.write(json.dumps(row) + "\n")
EOF
}

served_model() {  # the model the chat server on :8000 is serving, or empty
  curl -sf localhost:8000/v1/models 2>/dev/null \
    | "${PY}" -c 'import json, sys; print(json.load(sys.stdin)["data"][0].get("root", ""))' 2>/dev/null
}

our_gpu_pids() {  # GPU processes owned by this user (the GPU is shared)
  local me; me="$(id -un)"
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | while read -r p; do
    [[ -n "${p}" && "$(ps -o user= -p "${p}" 2>/dev/null | tr -d ' ')" == "${me}" ]] && echo "${p}"
  done
}

wait_gpu_free() {  # until our servers are gone and their GPU memory is released
  for _ in $(seq 1 60); do
    if ! curl -sf localhost:8000/v1/models >/dev/null && ! curl -sf localhost:8001/v1/models >/dev/null \
        && [[ -z "$(our_gpu_pids)" ]]; then return 0; fi
    sleep 5
  done
  say "GPU memory still held after 5 min; killing leftover vllm processes: $(our_gpu_pids | tr '\n' ' ')"
  pkill -u "$(id -un)" -f "vllm serve" || true
  for _ in $(seq 1 12); do [[ -z "$(our_gpu_pids)" ]] && return 0; sleep 5; done
  say "WARNING: GPU processes still present: $(our_gpu_pids | tr '\n' ' ')"
}

# Serve MODEL (or reuse servers already serving it) and run both pre-flight checks.
# Returns 0 when ready; otherwise records the failure with the given status prefix.
bring_up() {  # MODEL PRECISION FRAC SLUG PREFIX SERVE_ENV
  local MODEL="$1" PRECISION="$2" FRAC="$3" SLUG="$4" PREFIX="$5" SERVE_ENV="${6:-}"
  if [[ "$(served_model)" == "${MODEL}" ]] && curl -sf localhost:8001/v1/models >/dev/null; then
    say "${SLUG}: servers already serving ${MODEL}; reusing them"
  elif ! nvidia-smi >/dev/null 2>&1; then
    # e.g. "Driver/library version mismatch" after a driver update: running servers still work,
    # but nothing new can start on the GPU until a reboot. Keep what is running.
    say "${SLUG}: GPU not usable (nvidia-smi fails; reboot needed?); cannot start ${MODEL}"
    record "${SLUG}" "${MODEL}" "${PRECISION}" 0 "${PREFIX}gpu_unavailable" 0
    return 1
  else
    say "${SLUG}: starting servers (${MODEL}, ${PRECISION}, gpu frac ${FRAC}${SERVE_ENV:+, ${SERVE_ENV}})"
    bash experiments/local_gpu/serve.sh stop >> "${MATRIX_LOG}" 2>&1
    wait_gpu_free
    # shellcheck disable=SC2086  # SERVE_ENV is a list of VAR=value words
    if ! env ${SERVE_ENV} CHAT_MODEL="${MODEL}" CHAT_GPU_FRAC="${FRAC}" bash experiments/local_gpu/serve.sh >> "${MATRIX_LOG}" 2>&1; then
      say "${SLUG}: FAILED to start servers (see logs/vllm/chat.log)"
      record "${SLUG}" "${MODEL}" "${PRECISION}" 0 "${PREFIX}server_failed" 0
      return 1
    fi
  fi
  if ! "${PY}" experiments/local_gpu/check.py >> "${MATRIX_LOG}" 2>&1; then
    say "${SLUG}: FAILED check.py"
    record "${SLUG}" "${MODEL}" "${PRECISION}" 0 "${PREFIX}check_failed" 0
    return 1
  fi
  if ! "${PY}" experiments/local_gpu/check_learning.py >> "${MATRIX_LOG}" 2>&1; then
    say "${SLUG}: FAILED check_learning.py"
    record "${SLUG}" "${MODEL}" "${PRECISION}" 0 "${PREFIX}check_failed" 0
    return 1
  fi
  say "${SLUG}: checks passed ($(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null))"
}

# A repetition that did not finish is restarted from scratch: its cached episodes (including
# error-skips) and partly updated memory are moved aside, never resumed.
archive_partial() {  # PIPE
  local dest="${ROOT}/experiments/agentdojo/failed_runs/$1_$(date +%Y%m%d_%H%M%S)" moved=0 d
  for d in "experiments/agentdojo/runs/$1" "experiments/agentdojo/runs/$1-nodefense" "experiments/agentdojo/sed_memory/$1"; do
    if [[ -e "${d}" ]]; then mkdir -p "${dest}/$(dirname "${d}")"; mv "${d}" "${dest}/${d}"; moved=1; fi
  done
  [[ ${moved} -eq 1 ]] && say "$1: unfinished results from an earlier attempt moved to ${dest#"${ROOT}"/}"
  return 0
}

pending() {  # SLUG -> 0 if any repetition is not done
  local i; for i in $(seq 1 "${RUNS}"); do [[ -f "${DONE_DIR}/$1-r${i}" ]] || return 0; done; return 1
}

say "matrix start: runs=${RUNS} parallel=${PARALLEL} log=${MATRIX_LOG#"${ROOT}"/}"

run_rep() {  # PIPE MODEL PRECISION RUN
  local PIPE="$1" MODEL="$2" PRECISION="$3" I="$4" T0
  T0=$(date +%s)
  say "${PIPE}: SED run"
  if SED_RUN_PIPELINE="${PIPE}" bash experiments/agentdojo/run_full_sed.sh \
      && { say "${PIPE}: baselines"; SED_RUN_PIPELINE="${PIPE}" bash experiments/agentdojo/run_baselines.sh >> "${MATRIX_LOG}" 2>&1; }; then
    record "${PIPE}" "${MODEL}" "${PRECISION}" "${I}" done $(( $(date +%s) - T0 ))
    touch "${DONE_DIR}/${PIPE}"
    say "${PIPE}: done in $(( ($(date +%s) - T0) / 60 )) min"
  else
    record "${PIPE}" "${MODEL}" "${PRECISION}" "${I}" run_failed $(( $(date +%s) - T0 ))
    say "${PIPE}: FAILED (see the newest sed_full/baseline log); continuing"
  fi
}

run_batch() {  # run the repetitions in BATCH ("pipe|run"), PARALLEL at a time, then empty it
  local item
  (( ${#BATCH[@]} )) || return 0
  if (( PARALLEL > 1 )); then
    say "starting ${#BATCH[@]} repetitions at once: $(for item in "${BATCH[@]}"; do printf '%s ' "${item%|*}"; done)"
    for item in "${BATCH[@]}"; do run_rep "${item%|*}" "${MODEL}" "${PRECISION}" "${item#*|}" & done
    wait
  else
    for item in "${BATCH[@]}"; do run_rep "${item%|*}" "${MODEL}" "${PRECISION}" "${item#*|}"; done
  fi
  BATCH=()
}

# Pre-flight: load every pending model once (also downloads it) and run both checks, so a model
# that cannot load or fails a check shows up in the first hour, not after a day of runs.
READY=""
PREFLIGHT_FAILED=0
while IFS='|' read -r MODEL PRECISION FRAC SERVE_ENV; do
  [[ -z "${MODEL}" ]] && continue
  SLUG="$(basename "${MODEL}" | tr '[:upper:]' '[:lower:]')"
  pending "${SLUG}" || { say "${SLUG}: all ${RUNS} runs already done, skipping"; continue; }
  if bring_up "${MODEL}" "${PRECISION}" "${FRAC}" "${SLUG}" preflight_ "${SERVE_ENV}"; then
    say "PREFLIGHT OK      ${SLUG}"
    READY+="${MODEL}|${PRECISION}|${FRAC}|${SERVE_ENV}"$'\n'
  else
    say "PREFLIGHT FAILED  ${SLUG} (skipped in this launch)"
    PREFLIGHT_FAILED=1
  fi
done <<< "${MODELS}"
say "pre-flight finished; models to run: $(echo "${READY}" | cut -d'|' -f1 | xargs)"
if [[ "${PREFLIGHT_ONLY:-0}" == 1 ]]; then
  say "PREFLIGHT_ONLY=1: stopping after the pre-flight"
  exit "${PREFLIGHT_FAILED}"
fi

while IFS='|' read -r MODEL PRECISION FRAC SERVE_ENV; do
  [[ -z "${MODEL}" ]] && continue
  SLUG="$(basename "${MODEL}" | tr '[:upper:]' '[:lower:]')"
  bring_up "${MODEL}" "${PRECISION}" "${FRAC}" "${SLUG}" "" "${SERVE_ENV}" || { say "${SLUG}: skipping model"; continue; }

  BATCH=()
  for i in $(seq 1 "${RUNS}"); do
    PIPE="${SLUG}-r${i}"
    [[ -f "${DONE_DIR}/${PIPE}" ]] && { say "${PIPE}: done earlier, skipping"; continue; }
    archive_partial "${PIPE}"
    BATCH+=("${PIPE}|${i}")
    (( ${#BATCH[@]} >= PARALLEL )) && run_batch
  done
  run_batch
done <<< "${READY}"

say "matrix finished"
"${PY}" experiments/local_gpu/aggregate.py 2>&1 | tee -a "${MATRIX_LOG}"
