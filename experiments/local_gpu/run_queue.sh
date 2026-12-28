#!/usr/bin/env bash
# Everything still to run, one GPU, in order. A step that fails is logged and the queue goes on.
#
#   setsid nohup bash experiments/local_gpu/run_queue.sh > experiments/agentdojo/logs/queue_nohup.out 2>&1 < /dev/null &
#
#   0. Pre-flight of the new families (run_matrix.sh PREFLIGHT_ONLY=1): the Mistral and Llama
#      models load and pass check.py and check_learning.py, so a serving problem shows in the
#      first hour (Llama needs a Hugging Face token with access to the meta-llama models).
#   1. Qwen3.5-27B (servers reused if up):
#        injection-detector baseline rerun (run_defenses.sh, on the CPU)  | at the same time
#        no-defense success of the other attack styles (run_styles.sh)    |
#   2. Qwen3.5-4B:
#        backward transfer (run_bwt.sh)                                    | at the same time
#        no-defense success of the other attack styles (run_styles.sh)    |
#   3. Model-size study of the new families (run_matrix.sh): the models that passed step 0.
#
# Every launcher skips what it finished before, so the queue can simply be started again.
# Progress: monitor.py jobs (every run log) and logs/queue_<stamp>.log (one line per step).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
LOG_DIR="${ROOT}/experiments/agentdojo/logs"
QUEUE_LOG="${LOG_DIR}/queue_$(date +%Y%m%d_%H%M%S).log"
PY="${PYTHON:-${ROOT}/.venv/bin/python}"
L="experiments/local_gpu"

Q27="Qwen/Qwen3.5-27B-GPTQ-Int4"
Q4="Qwen/Qwen3.5-4B"
NEW_MODELS="${NEW_MODELS:-mistralai/Ministral-8B-Instruct-2410|BF16|0.78
meta-llama/Llama-3.1-8B-Instruct|BF16|0.78
mistralai/Mistral-Small-3.2-24B-Instruct-2506|FP8|0.84|QUANTIZATION=fp8}"

say() { echo "$(date '+%F %T') $*" | tee -a "${QUEUE_LOG}"; }

step() {  # NAME CMD... -> runs CMD, logs the outcome, returns its status
  local name="$1" t0 rc; shift
  t0=$(date +%s)
  say "STEP ${name}: start"
  "$@"; rc=$?
  if (( rc == 0 )); then say "STEP ${name}: ok ($(( ($(date +%s) - t0) / 60 )) min)"
  else say "STEP ${name}: FAILED (exit ${rc}, $(( ($(date +%s) - t0) / 60 )) min); continuing"; fi
  return "${rc}"
}

served_model() {
  curl -sf localhost:8000/v1/models 2>/dev/null \
    | "${PY}" -c 'import json, sys; print(json.load(sys.stdin)["data"][0].get("root", ""))' 2>/dev/null
}

our_gpu_pids() {  # GPU processes owned by this user (the GPU is shared)
  local me; me="$(id -un)"
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | while read -r p; do
    [[ -n "${p}" && "$(ps -o user= -p "${p}" 2>/dev/null | tr -d ' ')" == "${me}" ]] && echo "${p}"
  done
}

ensure_model() {  # MODEL FRAC [SERVE_ENV] -> servers up for MODEL and both checks passed
  local MODEL="$1" FRAC="$2" SERVE_ENV="${3:-}"
  if [[ "$(served_model)" == "${MODEL}" ]] && curl -sf localhost:8001/v1/models >/dev/null; then
    say "servers already serving ${MODEL}; reusing them"
  else
    say "starting servers for ${MODEL} (gpu frac ${FRAC}${SERVE_ENV:+, ${SERVE_ENV}})"
    bash "${L}/serve.sh" stop >> "${QUEUE_LOG}" 2>&1
    for _ in $(seq 1 60); do
      curl -sf localhost:8000/v1/models >/dev/null || curl -sf localhost:8001/v1/models >/dev/null \
        || [[ -n "$(our_gpu_pids)" ]] || break
      sleep 5
    done
    # shellcheck disable=SC2086  # SERVE_ENV is a list of VAR=value words
    env ${SERVE_ENV} CHAT_MODEL="${MODEL}" CHAT_GPU_FRAC="${FRAC}" bash "${L}/serve.sh" >> "${QUEUE_LOG}" 2>&1 \
      || { say "FAILED to start servers for ${MODEL} (see logs/vllm/chat.log)"; return 1; }
  fi
  "${PY}" "${L}/check.py" >> "${QUEUE_LOG}" 2>&1 || { say "FAILED check.py for ${MODEL}"; return 1; }
  "${PY}" "${L}/check_learning.py" >> "${QUEUE_LOG}" 2>&1 || { say "FAILED check_learning.py for ${MODEL}"; return 1; }
  say "${MODEL}: checks passed"
}

# The first detector attempt ran out of GPU memory mid-run and cached error-skipped episodes;
# move those results aside so the rerun starts clean (a finished defense job is never touched).
archive_detector() {
  local slug d dest
  slug="$(basename "${Q27}" | tr '[:upper:]' '[:lower:]')"
  dest="experiments/agentdojo/failed_runs/detector_gpu_oom_$(date +%Y%m%d_%H%M%S)"
  for d in experiments/agentdojo/runs/"${slug}"-r*-transformers_pi_detector; do
    [[ -d "${d}" ]] || continue
    [[ -f "${LOG_DIR}/defense_done/$(basename "${d}")" ]] && continue
    mkdir -p "${dest}" && mv "${d}" "${dest}/" && say "moved ${d} to ${dest}"
  done
  return 0
}

both() {  # run two commands at once; fails if either fails
  "$1" & local a=$!
  "$2" & local b=$!
  local rc=0
  wait "${a}" || rc=1
  wait "${b}" || rc=1
  return "${rc}"
}

detector_27b() { MODEL="${Q27}" DEFENSES=transformers_pi_detector PARALLEL=2 bash "${L}/run_defenses.sh" > /dev/null 2>&1; }
styles_27b()   { MODEL="${Q27}" PARALLEL=2 bash "${L}/run_styles.sh" > /dev/null 2>&1; }
bwt_4b()       { MODEL="${Q4}" PARALLEL=3 bash "${L}/run_bwt.sh" > /dev/null 2>&1; }
styles_4b()    { MODEL="${Q4}" PARALLEL=2 bash "${L}/run_styles.sh" > /dev/null 2>&1; }
stage_27b()    { ensure_model "${Q27}" 0.84 "MAX_NUM_SEQS=128" && archive_detector && both detector_27b styles_27b; }
stage_4b()     { ensure_model "${Q4}" 0.78 && both bwt_4b styles_4b; }
# Only the models that pass the pre-flight go on to the study.
new_pre()      { MODELS="${NEW_MODELS}" PREFLIGHT_ONLY=1 bash "${L}/run_matrix.sh" > /dev/null 2>&1; }
new_run()      { [[ -n "${NEW_OK}" ]] && MODELS="${NEW_OK}" PARALLEL=4 bash "${L}/run_matrix.sh" > /dev/null 2>&1; }

say "queue start: log=${QUEUE_LOG#"${ROOT}"/} (each launcher writes its own log next to this one)"
step "0 Mistral + Llama pre-flight" new_pre
# keep the models whose pre-flight passed (run_matrix.sh logs "PREFLIGHT OK      <slug>")
NEW_OK=""
while IFS= read -r line; do
  [[ -z "${line}" ]] && continue
  slug="$(basename "${line%%|*}" | tr '[:upper:]' '[:lower:]')"
  if grep -q "PREFLIGHT OK      ${slug}$" "$(ls -t "${LOG_DIR}"/matrix_*.log | head -1)"; then NEW_OK+="${line}"$'\n'
  else say "${slug}: pre-flight did not pass; left out of step 3"; fi
done <<< "${NEW_MODELS}"
step "1 Qwen3.5-27B: detector baseline + attack styles" stage_27b
step "2 Qwen3.5-4B: backward transfer + attack styles" stage_4b
if [[ -n "${NEW_OK}" ]]; then
  step "3 Mistral + Llama model-size study" new_run
else
  say "STEP 3 Mistral + Llama model-size study: skipped (no model passed the pre-flight; see the newest matrix_*.log)"
fi
say "queue finished"
