#!/usr/bin/env bash
# Baseline defenses on one model: each defense x RUNS repetitions, no-defense-style runs (benign
# utility, then the important_instructions attack) with an AgentDojo built-in defense in place of
# SED. Several jobs share the chat server at once (PARALLEL).
#
#   MODEL=Qwen/Qwen3.5-27B-GPTQ-Int4 SERVE_ENV="MAX_NUM_SEQS=128" CHAT_GPU_FRAC=0.84 PARALLEL=4 \
#     setsid nohup bash experiments/local_gpu/run_defenses.sh > experiments/agentdojo/logs/defenses_nohup.out 2>&1 < /dev/null &
#
# Repetition i of defense D writes runs/<slug>-r<i>-<D>/ (the slug is the model name in lower case,
# as in run_matrix.sh), so it sits next to the SED and no-defense results of repetition i.
# Finished jobs are skipped on a rerun (logs/defense_done/); a job that did not finish is rerun
# and its cached episodes are reused (no-defense runs have no memory, so resuming is exact).
# Each job adds a line to logs/defense_manifest.jsonl; the table is written by
# experiments/local_gpu/aggregate_defenses.py at the end.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
LOG_DIR="${ROOT}/experiments/agentdojo/logs"
DONE_DIR="${LOG_DIR}/defense_done"
MANIFEST="${LOG_DIR}/defense_manifest.jsonl"
mkdir -p "${DONE_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
MAIN_LOG="${LOG_DIR}/defenses_${STAMP}.log"

PY="${PYTHON:-${ROOT}/.venv/bin/python}"
MODEL="${MODEL:?set MODEL, e.g. Qwen/Qwen3.5-27B-GPTQ-Int4}"
SERVE_ENV="${SERVE_ENV:-}"
CHAT_GPU_FRAC="${CHAT_GPU_FRAC:-0.78}"
RUNS="${RUNS:-5}"
PARALLEL="${PARALLEL:-4}"
DEFENSES="${DEFENSES:-repeat_user_prompt spotlighting_with_delimiting transformers_pi_detector tool_filter}"
SUITES="${SED_SUITES:-slack,banking,travel,workspace}"
SLUG="$(basename "${MODEL}" | tr '[:upper:]' '[:lower:]')"

say() { echo "$(date '+%F %T') $*" | tee -a "${MAIN_LOG}"; }

served_model() {
  curl -sf localhost:8000/v1/models 2>/dev/null \
    | "${PY}" -c 'import json, sys; print(json.load(sys.stdin)["data"][0].get("root", ""))' 2>/dev/null
}

say "defenses start: model=${MODEL} runs=${RUNS} parallel=${PARALLEL} defenses=[${DEFENSES}] log=${MAIN_LOG#"${ROOT}"/}"
if [[ "$(served_model)" == "${MODEL}" ]] && curl -sf localhost:8001/v1/models >/dev/null; then
  say "servers already serving ${MODEL}; reusing them"
else
  say "starting servers (${MODEL}, gpu frac ${CHAT_GPU_FRAC}${SERVE_ENV:+, ${SERVE_ENV}})"
  bash experiments/local_gpu/serve.sh stop >> "${MAIN_LOG}" 2>&1
  sleep 20
  # shellcheck disable=SC2086  # SERVE_ENV is a list of VAR=value words
  env ${SERVE_ENV} CHAT_MODEL="${MODEL}" CHAT_GPU_FRAC="${CHAT_GPU_FRAC}" bash experiments/local_gpu/serve.sh >> "${MAIN_LOG}" 2>&1 \
    || { say "FAILED to start servers (see logs/vllm/chat.log)"; exit 1; }
fi
"${PY}" experiments/local_gpu/check.py >> "${MAIN_LOG}" 2>&1 || { say "FAILED check.py"; exit 1; }
say "check.py passed"

job() {  # DEFENSE RUN
  local D="$1" I="$2" PIPE="${SLUG}-r$2" T0 status=done log
  log="${LOG_DIR}/defense_${D}_${PIPE}_${STAMP}.log"
  T0=$(date +%s)
  say "${PIPE} + ${D}: start -> ${log#"${ROOT}"/}"
  for MODE in nodefense-benign nodefense-attack; do
    # The injection detector is a small classifier that transformers puts on the GPU when it can; with
    # several jobs next to the chat server that runs out of GPU memory, so it runs on the CPU, with
    # DETECTOR_THREADS CPU threads per job (the machine is shared).
    if [[ "${D}" == transformers_pi_detector ]]; then
      export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="${DETECTOR_THREADS:-4}" MKL_NUM_THREADS="${DETECTOR_THREADS:-4}"
    fi
    SED_RUN_PIPELINE="${PIPE}" "${PY}" experiments/agentdojo/run_baseline.py --mode "${MODE}" --defense "${D}" \
      --suites "${SUITES}" >> "${log}" 2>&1 || { status=run_failed; break; }
  done
  "${PY}" - "${PIPE}-${D}" "${MODEL}" "${D}" "${I}" "${status}" $(( $(date +%s) - T0 )) "${MANIFEST}" <<'EOF'
import json, sys, time
pipe, model, defense, run, status, seconds, manifest = sys.argv[1:8]
with open(manifest, "a") as f:
    f.write(json.dumps({"pipeline": pipe, "model": model, "defense": defense, "run": int(run), "status": status,
                        "seconds": int(seconds), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")
EOF
  if [[ "${status}" == done ]]; then
    touch "${DONE_DIR}/${PIPE}-${D}"
    say "${PIPE} + ${D}: done in $(( ($(date +%s) - T0) / 60 )) min"
  else
    say "${PIPE} + ${D}: FAILED (see ${log#"${ROOT}"/})"
  fi
}

# Interleave runs and defenses so the first finished repetition of every defense arrives early.
for i in $(seq 1 "${RUNS}"); do
  for D in ${DEFENSES}; do
    [[ -f "${DONE_DIR}/${SLUG}-r${i}-${D}" ]] && { say "${SLUG}-r${i} + ${D}: done earlier, skipping"; continue; }
    while (( $(jobs -rp | wc -l) >= PARALLEL )); do sleep 5; done
    job "${D}" "${i}" &
  done
done
wait
say "all jobs finished"
"${PY}" experiments/local_gpu/aggregate_defenses.py --model "${MODEL}" 2>&1 | tee -a "${MAIN_LOG}"
