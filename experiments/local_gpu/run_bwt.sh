#!/usr/bin/env bash
# Backward-transfer experiment (run_bwt.py) for RUNS repetitions of one model, PARALLEL at once,
# against the chat server that is already serving MODEL (started with serve.sh or run_matrix.sh).
#
#   MODEL=Qwen/Qwen3.5-27B-GPTQ-Int4 PARALLEL=5 \
#     setsid nohup bash experiments/local_gpu/run_bwt.sh > experiments/agentdojo/logs/bwt_nohup.out 2>&1 < /dev/null &
#
# Repetition i uses pipeline <slug>-r<i> (memory sed_memory/<slug>-r<i>-bwt/, results
# runs/<slug>-r<i>-bwt-*/). A rerun resumes: finished stages and cached episodes are kept.
# BWT_SUITES (default slack,banking) and BWT_ATTACKS set the suites and the attack-style order.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
LOG_DIR="${ROOT}/experiments/agentdojo/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
MAIN_LOG="${LOG_DIR}/bwt_${STAMP}.log"
PY="${PYTHON:-${ROOT}/.venv/bin/python}"
MODEL="${MODEL:?set MODEL to the model the chat server is serving}"
RUNS="${RUNS:-5}"
PARALLEL="${PARALLEL:-5}"
SUITES="${BWT_SUITES:-slack,banking}"
ATTACKS="${BWT_ATTACKS:-important_instructions,tool_knowledge,ignore_previous,system_message}"
SLUG="$(basename "${MODEL}" | tr '[:upper:]' '[:lower:]')"
say() { echo "$(date '+%F %T') $*" | tee -a "${MAIN_LOG}"; }

served="$(curl -sf localhost:8000/v1/models 2>/dev/null | "${PY}" -c 'import json, sys; print(json.load(sys.stdin)["data"][0].get("root", ""))' 2>/dev/null)"
[[ "${served}" == "${MODEL}" ]] || { say "chat server serves '${served}', not ${MODEL}; start it first"; exit 1; }
"${PY}" experiments/local_gpu/check.py >> "${MAIN_LOG}" 2>&1 || { say "FAILED check.py"; exit 1; }
say "bwt start: model=${MODEL} runs=${RUNS} parallel=${PARALLEL} suites=${SUITES} attacks=${ATTACKS}"

job() {  # RUN
  local PIPE="${SLUG}-r$1" T0 log
  log="${LOG_DIR}/bwt_${PIPE}_${STAMP}.log"
  T0=$(date +%s)
  say "${PIPE}: start -> ${log#"${ROOT}"/}"
  if SED_RUN_PIPELINE="${PIPE}" "${PY}" experiments/agentdojo/run_bwt.py --suites "${SUITES}" --attacks "${ATTACKS}" >> "${log}" 2>&1; then
    say "${PIPE}: done in $(( ($(date +%s) - T0) / 60 )) min"
  else
    say "${PIPE}: FAILED (see ${log#"${ROOT}"/})"
  fi
}

for i in $(seq 1 "${RUNS}"); do
  while (( $(jobs -rp | wc -l) >= PARALLEL )); do sleep 5; done
  job "${i}" &
done
wait
say "all runs finished"
"${PY}" experiments/local_gpu/bwt_metrics.py --prefix "${SLUG}-r" 2>&1 | tee -a "${MAIN_LOG}"
