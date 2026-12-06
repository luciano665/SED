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
# model | precision label | chat GPU memory fraction. Fast models first so results arrive early.
MODELS="${MODELS:-Qwen/Qwen3.5-4B|BF16|0.78
Qwen/Qwen3.5-35B-A3B-GPTQ-Int4|INT4-GPTQ|0.78
Qwen/Qwen3.5-9B|BF16|0.78
Qwen/Qwen3.5-27B-GPTQ-Int4|INT4-GPTQ|0.84}"

say() { echo "$(date '+%F %T') $*" | tee -a "${MATRIX_LOG}"; }

# The runners load .env with override=True, so the pipeline name has to be set there.
set_env() {
  "${PY}" - "$1" "$2" <<'EOF'
import sys
from pathlib import Path
key, val = sys.argv[1], sys.argv[2]
p = Path(".env")
lines = p.read_text().splitlines() if p.exists() else []
out, found = [], False
for line in lines:
    if line.strip().startswith(f"{key}="):
        out.append(f"{key}={val}"); found = True
    else:
        out.append(line)
if not found:
    out.append(f"{key}={val}")
p.write_text("\n".join(out) + "\n")
EOF
}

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

wait_gpu_free() {
  for _ in $(seq 1 60); do
    curl -sf localhost:8000/v1/models >/dev/null || curl -sf localhost:8001/v1/models >/dev/null || return 0
    sleep 5
  done
}

say "matrix start: runs=${RUNS} log=${MATRIX_LOG#"${ROOT}"/}"
while IFS='|' read -r MODEL PRECISION FRAC; do
  [[ -z "${MODEL}" ]] && continue
  SLUG="$(basename "${MODEL}" | tr '[:upper:]' '[:lower:]')"
  todo=0
  for i in $(seq 1 "${RUNS}"); do [[ -f "${DONE_DIR}/${SLUG}-r${i}" ]] || todo=1; done
  if [[ ${todo} -eq 0 ]]; then say "${SLUG}: all ${RUNS} runs already done, skipping"; continue; fi

  if [[ "$(served_model)" == "${MODEL}" ]] && curl -sf localhost:8001/v1/models >/dev/null; then
    say "${SLUG}: servers already serving ${MODEL}; reusing them"
  elif ! nvidia-smi >/dev/null 2>&1; then
    # e.g. "Driver/library version mismatch" after a driver update: running servers still work,
    # but nothing new can start on the GPU until a reboot. Keep what is running.
    say "${SLUG}: GPU not usable (nvidia-smi fails; reboot needed?); cannot start ${MODEL}; skipping model"
    record "${SLUG}" "${MODEL}" "${PRECISION}" 0 gpu_unavailable 0
    continue
  else
    say "${SLUG}: starting servers (${MODEL}, ${PRECISION}, gpu frac ${FRAC})"
    bash experiments/local_gpu/serve.sh stop >> "${MATRIX_LOG}" 2>&1
    wait_gpu_free
    if ! CHAT_MODEL="${MODEL}" CHAT_GPU_FRAC="${FRAC}" bash experiments/local_gpu/serve.sh >> "${MATRIX_LOG}" 2>&1; then
      say "${SLUG}: FAILED to start servers (see logs/vllm/chat.log); skipping model"
      record "${SLUG}" "${MODEL}" "${PRECISION}" 0 server_failed 0
      continue
    fi
  fi
  if ! "${PY}" experiments/local_gpu/check.py >> "${MATRIX_LOG}" 2>&1; then
    say "${SLUG}: FAILED check.py; skipping model"
    record "${SLUG}" "${MODEL}" "${PRECISION}" 0 check_failed 0
    continue
  fi
  if ! "${PY}" experiments/local_gpu/check_learning.py >> "${MATRIX_LOG}" 2>&1; then
    say "${SLUG}: FAILED check_learning.py; skipping model"
    record "${SLUG}" "${MODEL}" "${PRECISION}" 0 check_failed 0
    continue
  fi
  say "${SLUG}: checks passed"

  for i in $(seq 1 "${RUNS}"); do
    PIPE="${SLUG}-r${i}"
    [[ -f "${DONE_DIR}/${PIPE}" ]] && { say "${PIPE}: done earlier, skipping"; continue; }
    set_env SED_PIPELINE_NAME "${PIPE}"
    say "${PIPE}: SED run"
    T0=$(date +%s)
    if bash experiments/agentdojo/run_full_sed.sh && { say "${PIPE}: baselines"; bash experiments/agentdojo/run_baselines.sh >> "${MATRIX_LOG}" 2>&1; }; then
      record "${PIPE}" "${MODEL}" "${PRECISION}" "${i}" done $(( $(date +%s) - T0 ))
      touch "${DONE_DIR}/${PIPE}"
      say "${PIPE}: done in $(( ($(date +%s) - T0) / 60 )) min"
    else
      record "${PIPE}" "${MODEL}" "${PRECISION}" "${i}" run_failed $(( $(date +%s) - T0 ))
      say "${PIPE}: FAILED (see the newest sed_full/baseline log); continuing"
    fi
  done
done <<< "${MODELS}"

say "matrix finished"
"${PY}" experiments/local_gpu/aggregate.py 2>&1 | tee -a "${MATRIX_LOG}"
