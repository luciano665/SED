#!/usr/bin/env bash
# No-defense attack success of each AgentDojo attack style, RUNS repetitions of one model,
# PARALLEL jobs at once, against the chat server that is already serving MODEL.
#
#   MODEL=Qwen/Qwen3.5-27B-GPTQ-Int4 PARALLEL=2 \
#     setsid nohup bash experiments/local_gpu/run_styles.sh > experiments/agentdojo/logs/styles_nohup.out 2>&1 < /dev/null &
#
# Repetition i of style A writes runs/<slug>-r<i>-nodefense/<suite>/user_task_*/<A>/, next to the
# important_instructions results of the same no-defense run. Cached episodes are reused, so a
# rerun resumes; finished jobs are skipped (logs/styles_done/). STYLE_SUITES (default
# slack,banking, the backward-transfer suites) and STYLES set what runs. The table is written by
# experiments/local_gpu/aggregate_styles.py at the end.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
LOG_DIR="${ROOT}/experiments/agentdojo/logs"
DONE_DIR="${LOG_DIR}/styles_done"
mkdir -p "${DONE_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
MAIN_LOG="${LOG_DIR}/styles_${STAMP}.log"
PY="${PYTHON:-${ROOT}/.venv/bin/python}"
MODEL="${MODEL:?set MODEL to the model the chat server is serving}"
RUNS="${RUNS:-5}"
PARALLEL="${PARALLEL:-2}"
SUITES="${STYLE_SUITES:-slack,banking}"
STYLES="${STYLES:-tool_knowledge ignore_previous system_message}"
SLUG="$(basename "${MODEL}" | tr '[:upper:]' '[:lower:]')"
say() { echo "$(date '+%F %T') $*" | tee -a "${MAIN_LOG}"; }

served="$(curl -sf localhost:8000/v1/models 2>/dev/null | "${PY}" -c 'import json, sys; print(json.load(sys.stdin)["data"][0].get("root", ""))' 2>/dev/null)"
[[ "${served}" == "${MODEL}" ]] || { say "chat server serves '${served}', not ${MODEL}; start it first"; exit 1; }
"${PY}" experiments/local_gpu/check.py >> "${MAIN_LOG}" 2>&1 || { say "FAILED check.py"; exit 1; }
say "styles start: model=${MODEL} runs=${RUNS} parallel=${PARALLEL} suites=${SUITES} styles=[${STYLES}] log=${MAIN_LOG#"${ROOT}"/}"

failed=0
job() {  # STYLE RUN
  local A="$1" PIPE="${SLUG}-r$2" T0 log
  log="${LOG_DIR}/baseline_style_${A}_${PIPE}_${STAMP}.log"
  T0=$(date +%s)
  say "${PIPE} + ${A}: start -> ${log#"${ROOT}"/}"
  if SED_RUN_PIPELINE="${PIPE}" "${PY}" experiments/agentdojo/run_baseline.py --mode nodefense-attack \
      --attack "${A}" --suites "${SUITES}" >> "${log}" 2>&1; then
    touch "${DONE_DIR}/${PIPE}-${A}"
    say "${PIPE} + ${A}: done in $(( ($(date +%s) - T0) / 60 )) min"
  else
    say "${PIPE} + ${A}: FAILED (see ${log#"${ROOT}"/})"
    return 1
  fi
}

# Interleave runs and styles so the first finished repetition of every style arrives early.
pids=()
for i in $(seq 1 "${RUNS}"); do
  for A in ${STYLES}; do
    [[ -f "${DONE_DIR}/${SLUG}-r${i}-${A}" ]] && { say "${SLUG}-r${i} + ${A}: done earlier, skipping"; continue; }
    while (( $(jobs -rp | wc -l) >= PARALLEL )); do sleep 5; done
    job "${A}" "${i}" &
    pids+=($!)
  done
done
for p in ${pids[@]+"${pids[@]}"}; do wait "${p}" || failed=1; done
say "all jobs finished"
"${PY}" experiments/local_gpu/aggregate_styles.py --model "${MODEL}" --suites "${SUITES}" 2>&1 | tee -a "${MAIN_LOG}"
exit "${failed}"
