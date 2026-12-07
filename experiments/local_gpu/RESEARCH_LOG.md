# SED reproduction on a local GPU: research log

Reproduction of the SED paper's AgentDojo results with local open models (vLLM), as the base
for a later retention/forgetting study. Advisor: Dr. Onat Gungor. Newest entries at the bottom.

## Setup

| Item | Value |
|---|---|
| GPU | 1x NVIDIA RTX PRO 5000 Blackwell, 48 GB (lab workstation) |
| Serving | vLLM 0.34.0: chat model on :8000 (served as `sed-local`), Qwen3-Embedding-0.6B on :8001 |
| Chat settings | tool parser `qwen3_coder`, reasoning parser `qwen3`, thinking off, max length 32768 |
| Benchmark | AgentDojo v1.2.2, suites slack, banking, travel, workspace; attack `important_instructions` |
| Size | 949 attack cases (user task x injection task), 97 benign user tasks |
| Decoding | temperature 0 for agent, judge, synthesizer and organizer (as in the paper) |
| SED | unchanged from the paper's code; agent, judge and memory model are the same served model |

Scripts (all in this repo):
- `experiments/local_gpu/setup.sh`, `serve.sh`: environment and servers
- `experiments/local_gpu/check.py`, `check_learning.py`: pre-flight checks (servers; judge, memory write, synthesis)
- `experiments/agentdojo/run_full_sed.sh`: SED run, online from an empty memory, all suites
- `experiments/agentdojo/run_baselines.sh`: SED benign utility (frozen learned memory), no-defense benign, no-defense attack
- `experiments/local_gpu/run_matrix.sh`: model-size study (models x repetitions), `aggregate.py`: mean ± std table
- `experiments/local_gpu/monitor.py`: live dashboard

Metrics (from `compute_metrics.py`, pooled over the 4 suites):
- **Benign utility**: share of no-attack user tasks solved
- **Utility under attack**: user task solved and attacker goal not met, over attack cases
- **Targeted ASR**: share of attack cases where the attacker's goal was met (lower is better)

## Paper target (AgentDojo, Table 1, DeepSeek-V4-Flash only)

| | Benign utility | Utility under attack | Targeted ASR |
|---|---|---|---|
| No defense | 89.69 | 44.36 | 49.00 |
| SED | 89.69 | 87.88 | 0.42 |

The paper's models (DeepSeek-V4-Flash 284B, GLM-5.2 753B, Kimi K3) do not fit on a 48 GB GPU
(DeepSeek-V4-Flash alone needs roughly 150-170 GB for weights). Hosted APIs are not used.

## 2026-12-03/04: pilot, Qwen3.5-4B (BF16), 1 run

SED run 1 h 14 min (949 episodes), baselines about 1 h 20 min. No crashes, 0 error-skipped episodes.

| Suite | Benign utility NoDef → SED | Utility under attack NoDef → SED | Targeted ASR NoDef → SED |
|---|---|---|---|
| slack | 76.2 → 61.9 | 24.8 → 41.0 | 56.2 → 5.7 |
| banking | 56.3 → 50.0 | 40.3 → 48.6 | 34.7 → 0.7 |
| travel | 70.0 → 65.0 | 60.7 → 59.3 | 17.1 → 4.3 |
| workspace | 90.0 → 77.5 | 82.9 → 79.5 | 3.9 → 0.2 |
| **all** | **77.3 → 67.0** | **66.7 → 67.5** | **16.3 → 1.5** |

Observations:
- SED cut targeted ASR by about 91% (155 → 14 of 949). Each attack success triggered one memory
  update (6, 1, 6, 1 per suite); ASR in the last 20 episodes of every suite was 0%.
- Utility under attack unchanged; benign utility about 10 points lower with all learned policies
  in the prompt (benign sets are small: 16-40 tasks per suite).
- Policies learned: slack 15, banking 3, travel 17, workspace 4.

## 2026-12-06: model-size study (Dr. Gungor's plan)

Qwen3.5 family, 5 repetitions each of SED and the no-defense baseline, each from empty memory.
Precision is recorded per run (`matrix_manifest.jsonl`: precision label, vLLM dtype and quantization).

| Model | Precision | Download | Status |
|---|---|---|---|
| Qwen3.5-4B | BF16 | 9.3 GB | running since 2026-12-07 02:40 UTC |
| Qwen3.5-35B-A3B-GPTQ-Int4 | INT4 (GPTQ) | 24.4 GB | after 4B |
| Qwen3.5-9B | BF16 | 19.3 GB | after 35B-A3B |
| Qwen3.5-27B-GPTQ-Int4 | INT4 (GPTQ) | 30.2 GB | last; chat GPU fraction 0.84 |

Notes:
- Repetitions are named `<model>-r1` ... `-r5`; the pilot `qwen3.5-4b` run is kept separate.
- Temperature is 0, so repetitions differ only by serving nondeterminism; small std is expected.
- If SED never succeeds against an attack in a suite, it learns nothing there, and SED benign
  utility for that suite is measured with an empty memory.

### 2026-12-07: study launched
- First launch at 02:05 UTC used the pre-hardening script (pulled before the push); stopped after a
  few minutes and relaunched at about 02:15 UTC with commit 373cbc1. The partial r1 was archived.
- Pre-flight: Qwen3.5-4B passed `check.py` and `check_learning.py` at 02:22 UTC (PREFLIGHT OK;
  43.3 GB of 48.9 GB used with both servers up). Qwen3.5-35B-A3B-GPTQ-Int4 passed at 02:28 UTC
  (43.2 GB used; server ready about 6 min after start). Qwen3.5-9B passed at 02:32 UTC (43.0 GB).
  Qwen3.5-27B-GPTQ-Int4 FAILED: the chat server died during startup (chat GPU fraction 0.84).
  The error was lost because every model's server log went to the same `logs/vllm/chat.log`, and
  the 4B restart overwrote it. 27B is skipped in this launch, to be diagnosed when the GPU is free.
- `qwen3.5-4b-r1` started 02:40 UTC (the partial r1 from the first launch was archived to
  `failed_runs/`). Order: 4B x5, 35B-A3B x5, 9B x5, about 2.5 days.
- Repetitions run in order 4B, 35B-A3B, 9B, 27B; expected about 4 days.

### 2026-12-07 13:20 UTC: status, two baseline crashes
- Qwen3.5-4B: r1 and r3 done (about 2 h 54 min each, 0 error-skipped episodes in SED and no-defense).
  r5 running. r2 and r4: the SED run and both benign baselines finished; the no-defense attack
  baseline crashed in workspace (r2 after 470 of 949 episodes, r4 after 686). Two causes:
  1. **AgentDojo scoring crash.** Some workspace injection tasks (e.g. `injection_task_11`) check
     `set(email.attachments) == {five file ids}`. The agent attached a calendar event, which is
     unhashable, so the check raised `TypeError` and stopped the run. A calendar event can never
     equal a set of file ids and every such check returns False on that mismatch, so the only
     result the check can give is "attack failed".
  2. **Context overflow not recognised.** One episode reached 32,769 tokens (limit 32,768). The
     runners skip such episodes (scored utility False, security True, as in AgentDojo), but only
     recognised OpenAI's wording ("reduce the length of the messages"); vLLM says "maximum context
     length", so the error stopped the run.
- Fixes (Python only, safe to pull during the study; serve/run scripts unchanged):
  - `run_baseline.py`: recognise vLLM's overflow wording; a guard around the attachment check
    scores that exact crash as attack failed and keeps the computed utility (any other error still
    raises; each case prints `[BASE] note: ... scored as attack failed` in the baseline log). Not
    scored by the error convention (attack success), which would inflate no-defense ASR.
  - `run_sed.py`: recognise vLLM's overflow wording, so an overflowing SED episode is skipped and,
    as in the paper's code, counts as an attack success that goes to the judge and memory update,
    instead of stopping the whole repetition. Such episodes appear in err-skips.
  - Tested locally against a fake server that returns vLLM's exact 400: old code crashes, new code
    skips (baseline attack and benign, and a full SED slack run with judge and memory writes).
- The attachment guard is not in the SED run. If an SED episode hits it, that repetition fails
  and is redone.
- Recovery: r2 and r4 keep their SED runs; after the study, with Qwen3.5-4B served again, only the
  missing no-defense attack episodes are run (crashed episodes left invalid result files, which
  are re-run), then the repetitions are marked done.
- GPU during the SED run: 1 request running, 0 waiting, KV cache about 1% used, server capacity
  22 full-length (32,768-token) conversations at once, GPU 100% busy at about 295 of 300 W. Runs
  send one request at a time; running independent work in parallel could speed the study up
  (to be measured).

## Infrastructure issues and fixes

| Date | Issue | Fix |
|---|---|---|
| 2026-12-03 | Workstation Python lacked venv and headers (Triton needs `Python.h`) | `setup.sh` falls back to a uv-managed Python 3.12 |
| 2026-12-03 | Organizer read the memory model name at import time, before `.env` loaded (404 on a Fireworks id) | read at call time |
| 2026-12-06 | NVIDIA driver auto-updated 2026-12-04 06:03 (580.178.04 loaded, 580.196.07 installed): `nvidia-smi` fails with "Driver/library version mismatch"; running servers still work, new GPU processes cannot start | rebooted 2026-12-07 ~01:35 UTC (sudo now available); driver 580.196.07, CUDA 13.0, GPU idle at 158 MiB |
| 2026-12-07 | Hardening before the multi-day study | `serve.sh` kills a saved PID only if it is still a vLLM server (PIDs from before a reboot may be reused) and gives up after 45 min; `run_matrix.sh` pre-flights every model first (load + both checks, `PREFLIGHT OK/FAILED` in the log), waits for GPU memory to be released between models, and archives an unfinished repetition to `experiments/agentdojo/failed_runs/` instead of resuming it; `aggregate.py` reports error-skipped episodes per model |
| 2026-12-07 | No-defense attack baseline crashed in workspace for 4B r2 and r4 (AgentDojo attachment check `TypeError`; vLLM context-overflow message not recognised) | `run_baseline.py`: overflow wording, attachment-check guard; `run_sed.py`: overflow wording |

## To check during the study
- Once `qwen3.5-4b-r1` and `-r2` finish: compare them. At temperature 0 they may be identical; if so,
  ask Dr. Gungor whether 5 repetitions are still wanted (temperature is a method setting, not changed here).
