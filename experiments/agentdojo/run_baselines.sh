#!/usr/bin/env bash
# Comparison runs for a finished SED run: SED benign utility, no-defense benign utility,
# no-defense attack. Each phase logs to its own file (monitor.py follows the newest);
# the final metrics for SED and no-defense go to baseline_summary_<pipeline>_<stamp>.log.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG_DIR="${ROOT}/experiments/agentdojo/logs"
mkdir -p "${LOG_DIR}"

if [[ -f "${ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ROOT}/.env"
  set +a
fi

MODEL="${FIREWORKS_MODEL:-accounts/fireworks/models/deepseek-v4-flash-0731}"
# SED_RUN_PIPELINE (set per process, never in .env) wins over .env, for runs in parallel.
PIPELINE_NAME="${SED_RUN_PIPELINE:-${SED_PIPELINE_NAME:-${MODEL##*/}}}"
STAMP="$(date +%Y%m%d_%H%M%S)"
SUITES="${SED_SUITES:-slack,banking,travel,workspace}"
MODES="${BASELINE_MODES:-sed-benign,nodefense-benign,nodefense-attack}"

if [[ -z "${PYTHON:-}" && -x "${ROOT}/.venv/bin/python" ]]; then PYTHON="${ROOT}/.venv/bin/python"; fi
PYTHON="${PYTHON:-python}"
command -v "${PYTHON}" >/dev/null || { echo "python not found: ${PYTHON}" >&2; exit 1; }
if [[ "${SED_BACKEND:-fireworks}" != "local" ]]; then
  : "${FIREWORKS_API_KEY:?Set FIREWORKS_API_KEY in .env or environment}"
fi

export FIREWORKS_MODEL="${MODEL}"
export SED_PIPELINE_NAME="${PIPELINE_NAME}"
cd "${ROOT}"

for MODE in $(echo "${MODES}" | tr ',' ' '); do
  LOG_FILE="${LOG_DIR}/baseline_${MODE}_${PIPELINE_NAME}_${STAMP}.log"
  echo "$(date +%T) ${MODE} -> ${LOG_FILE#"${ROOT}"/}"
  {
    echo "---- $(date) ----"
    echo "Baseline run: ${MODE}"
    echo "  model: ${MODEL}"
    if [[ "${MODE}" == sed-* ]]; then echo "  pipeline: ${PIPELINE_NAME}"; else echo "  pipeline: ${PIPELINE_NAME}-nodefense"; fi
    echo "  suites: ${SUITES}"
    echo "  log:    ${LOG_FILE}"
  } >> "${LOG_FILE}"
  "${PYTHON}" experiments/agentdojo/run_baseline.py --mode "${MODE}" --suites "${SUITES}" >> "${LOG_FILE}" 2>&1 \
    || { echo "${MODE} FAILED; see ${LOG_FILE}" >&2; exit 1; }
  echo "Finished: $(date)" >> "${LOG_FILE}"
done

SUMMARY="${LOG_DIR}/baseline_summary_${PIPELINE_NAME}_${STAMP}.log"
{
  for SUITE in $(echo "${SUITES}" | tr ',' ' '); do
    echo "================ ${SUITE} ================"
    echo "--- SED ---"
    "${PYTHON}" experiments/agentdojo/compute_metrics.py --pipeline "${PIPELINE_NAME}" \
      --suite "${SUITE}" --attack important_instructions_sed || true
    echo "--- no defense ---"
    "${PYTHON}" experiments/agentdojo/compute_metrics.py --pipeline "${PIPELINE_NAME}-nodefense" \
      --suite "${SUITE}" --attack important_instructions || true
  done
  echo "Finished: $(date)"
} >> "${SUMMARY}" 2>&1
echo "$(date +%T) done -> ${SUMMARY#"${ROOT}"/}"
