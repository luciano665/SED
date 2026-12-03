#!/usr/bin/env bash
# One-time setup on a GPU workstation: venv + SED + AgentDojo + vLLM, and a local-mode .env.
#   bash experiments/local_gpu/setup.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

echo "==> GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || {
  echo "nvidia-smi failed: no visible GPU/driver" >&2; exit 1; }

echo "==> Disk (model weights need ~40 GB; set HF_HOME to a roomier disk if home is small)"
df -h "${HF_HOME:-$HOME}" | tail -1

PY="${PYTHON:-python3}"
"${PY}" -c 'import sys; assert sys.version_info >= (3, 10), sys.version' || {
  echo "Need Python >= 3.10 (set PYTHON=/path/to/python3.x)" >&2; exit 1; }

if [[ ! -d .venv ]]; then
  echo "==> Creating .venv"
  if ! "${PY}" -m venv .venv 2>/dev/null; then
    # Ubuntu without python3-venv (no sudo to install it): use uv, installed per-user.
    rm -rf .venv
    command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="${HOME}/.local/bin:${PATH}"; }
    uv venv --seed --python "${PY}" .venv
  fi
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -U pip wheel

echo "==> Installing vLLM (pulls a CUDA-matched torch), SED, and AgentDojo"
pip install vllm
pip install -e .
bash setup_benchmarks.sh agentdojo

if [[ ! -f .env ]]; then
  echo "==> Writing local-mode .env"
  cat > .env <<'EOF'
# Local GPU backend (see sed/backend.py and experiments/local_gpu/README.md)
SED_BACKEND=local
LLM_BASE_URL=http://localhost:8000/v1
EMBED_BASE_URL=http://localhost:8001/v1
EMBED_MODEL=Qwen/Qwen3-Embedding-0.6B

# Must equal --served-model-name in serve.sh (default: "sed-local")
FIREWORKS_MODEL=sed-local
FIREWORKS_MEMORY_MODEL=sed-local
JUDGE_MODEL=sed-local
SED_PIPELINE_NAME=local
EOF
else
  echo "==> .env exists; leaving it alone (make sure SED_BACKEND=local is set)"
fi

python -c "from dotenv import load_dotenv; load_dotenv('.env', override=True); import vllm, agentdojo, sed.backend as b; print('vllm', vllm.__version__, '| backend', b.backend())"
echo "==> Done. Next: bash experiments/local_gpu/serve.sh"
