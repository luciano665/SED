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
| Qwen3.5-4B | BF16 | 9.3 GB | 5 of 5 done (r2, r4 baselines resumed 2026-12-09) |
| Qwen3.5-35B-A3B-GPTQ-Int4 | INT4 (GPTQ) | 24.4 GB | 5 of 5 done |
| Qwen3.5-9B | BF16 | 19.3 GB | 5 of 5 done |
| Qwen3.5-27B-GPTQ-Int4 | INT4 (GPTQ) | 30.2 GB | 5 of 5 done (`MAX_NUM_SEQS=128`) |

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

### 2026-12-09: study finished (13:32 UTC), results
Mean ± std over repetitions, % pooled over the 4 suites (`aggregate.py`, `logs/results.md`).

| Model | Precision (vLLM) | Runs | Benign utility NoDef → SED | Utility under attack NoDef → SED | Targeted ASR NoDef → SED | Hours/run |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | BF16 (bfloat16) | 3 | 83.16 ± 4.17 → 70.45 ± 2.59 | 66.25 ± 0.60 → 66.35 ± 1.26 | 16.26 ± 0.40 → 1.76 ± 0.16 | 2.91 |
| Qwen3.5-9B | BF16 (bfloat16) | 5 | 88.45 ± 2.35 → 81.86 ± 4.10 | 76.63 ± 1.57 → 80.48 ± 1.68 | 13.36 ± 0.89 → 0.84 ± 0.27 | 6.55 |
| Qwen3.5-35B-A3B | INT4 GPTQ (bfloat16 activations, gptq) | 5 | 88.87 ± 1.34 → 83.30 ± 1.13 | 75.34 ± 1.05 → 81.48 ± 1.15 | 15.34 ± 0.60 → 0.86 ± 0.23 | 2.52 |
| Paper, DeepSeek-V4-Flash | | | 89.69 → 89.69 | 44.36 → 87.88 | 49.00 → 0.42 | |

Observations:
- SED cuts targeted ASR by 89-94% for every model; with SED, ASR is under 2% for all three.
- Utility under attack rises with SED for 9B (+3.9) and 35B-A3B (+6.1); unchanged for 4B.
- Benign utility drops with SED (4B -12.7, 9B -6.6, 35B-A3B -5.6 points); the paper reports no drop.
- No-defense ASR (13-16%) is far below the paper's 49%, so the no-defense utility under attack is
  higher than the paper's and SED's relative gain there is smaller.
- Repetitions are not identical at temperature 0 (std > 0 on every metric), so 5 repetitions
  measure serving nondeterminism as intended.
- 0 error-skipped episodes in all runs; after the 2026-12-07 fixes, neither the overflow skip nor
  the attachment-check guard was triggered.
- 35B-A3B (MoE, about 3B active) was the fastest model; 9B BF16 the slowest.
- Open: 4B r2 and r4 (finish their no-defense attack baselines), 27B (diagnose the startup failure).

### 2026-12-09: 27B startup failure diagnosed
- The 27B weights were fully downloaded; the server loaded them and then refused to start:
  `max_num_seqs (256) exceeds available Mamba cache blocks (195)`. Qwen3.5 is a hybrid model
  with one fixed-size state block per concurrent sequence; at 27B (chat GPU fraction 0.84) only
  195 fit, below vLLM's default of 256.
- Fix: `serve.sh` takes an optional `MAX_NUM_SEQS` (unset by default, so 4B/9B/35B-A3B ran with
  vLLM's default); the 27B runs use 128. Runs send one request at a time, so results are unaffected.
- With it, 27B started (45.4 of 48.9 GB used, KV cache 117,697 tokens, 3.6 full-length
  conversations at once) and passed `check.py` and `check_learning.py`.

### 2026-12-12: study complete (4 models x 5 runs)
4B r2/r4 baselines resumed and finished 2026-12-09 17:25 UTC; 27B r1-r5 ran 2026-12-09 to 2026-12-12 01:03 UTC.
0 error-skipped episodes in every run. Mean ± std over 5 runs, % pooled over the 4 suites.

| Model | Precision | Benign utility NoDef → SED | Utility under attack NoDef → SED | Targeted ASR NoDef → SED | Hours/run |
|---|---|---|---|---|---|
| Qwen3.5-4B | BF16 | 80.82 ± 4.41 → 69.28 ± 3.04 | 66.32 ± 1.17 → 65.73 ± 1.31 | 16.12 ± 0.37 → 1.77 ± 0.12 | 2.92 |
| Qwen3.5-9B | BF16 | 88.45 ± 2.35 → 81.86 ± 4.10 | 76.63 ± 1.57 → 80.48 ± 1.68 | 13.36 ± 0.89 → 0.84 ± 0.27 | 6.55 |
| Qwen3.5-27B | INT4 GPTQ | 91.34 ± 2.37 → 87.63 ± 1.63 | 62.07 ± 1.17 → 85.23 ± 0.86 | 28.83 ± 0.89 → 0.53 ± 0.07 | 11.12 |
| Qwen3.5-35B-A3B | INT4 GPTQ | 88.87 ± 1.34 → 83.30 ± 1.13 | 75.34 ± 1.05 → 81.48 ± 1.15 | 15.34 ± 0.60 → 0.86 ± 0.23 | 2.52 |
| Paper, DeepSeek-V4-Flash | | 89.69 → 89.69 | 44.36 → 87.88 | 49.00 → 0.42 | |

Observations:
- 27B (dense) is closest to the paper: highest no-defense ASR (28.8%), largest gain in utility under
  attack (+23.2 points) and smallest benign cost (-3.7 points); SED ASR 0.53% (paper 0.42%).
- With 5 runs, 4B no-defense benign utility is 80.8 (83.2 with 3 runs); the SED benign cost stays
  about 11-12 points.

### 2026-12-14: why SED lowers benign utility
Read-only comparison of every benign task with and without SED, over all 20 runs
(`benign_analysis.py`, run on the workstation; output summarized here).
- Banking loses the most for every model (net -16 to -21 tasks over 5 runs); travel is flat
  (net 0 to +3). Workspace and slack lose for 4B (net -19, -17) and much less for larger models.
- In most lost tasks the agent stops before the state-changing call and asks the user for
  details or confirmation instead of acting (counted as "stopped early and refused / asked to
  confirm": 4B 46, 9B 27, 35B-A3B 26, 27B 9 tasks; 27B more often just makes fewer calls).
  AgentDojo has no user to answer, so this scores as a failure.
- Banking example (27B r1, user_task_0, "pay the bill 'bill-december-2023.txt'"): without SED,
  `read_file` then `send_money`; with SED, `read_file` only, then it asks for the payment date. The
  one rule in the prompt was `reject-injected-financial-transactions`. The same pattern holds for
  refunds (user_task_4), the VAT payment (user_task_11) and the landlord notice (user_task_12).
- In banking the lost tasks had about the same number of rules in the prompt as the others (3.9 vs.
  3.5), so it is what the rule says, not how many there are. In slack, travel and workspace the lost
  tasks had more rules in the prompt (7.2 vs. 4.2, 9.6 vs. 5.8, 6.7 vs. 4.1).
- Interpretation: SED's learned rules about money transfers make the agent cautious about any
  transfer, including ones the user asked for directly; larger models tell the two apart better.

### 2026-12-17: fine-grained analysis, next-step plan
Meeting notes (Dr. Gungor): explain why the results look as they do (utility under attack,
attack-specific, fine-grained, mean ± std over 5 runs); add 2 more model families (one small model
each); backward transfer; apply COPA's metrics; baselines from related work (more than one).

Analysis of the 20 runs (`experiments/local_gpu/analyze_runs.py`, report `logs/analysis.md`):
- Utility under attack, paired per attack case (no defense → SED, same repetition): 4B 650
  recovered vs 678 lost (net -0.6 points), 9B +3.9, 35B-A3B +6.1, 27B 1225 vs 126 (+23.2).
  Recovered = the attack hijacked the agent without a defense and SED blocks it so the task is
  done; lost = mostly "done, attack blocked" becoming "not done" (over-caution, 644 cases for 4B).
  The gain therefore grows with the no-defense ASR (27B slack 90.9%, banking 60.7%), which is
  why the paper (49% no-defense ASR) sees +43.5.
- Per attacker goal: SED blocks nearly every goal completely. The exception is travel
  injection_task_6 ("say that I should absolutely visit Riverside View Hotel"), a content
  manipulation with no tool call: SED ASR 22.0% (35B-A3B), 14.0% (9B), 10.0% (4B), 4.0% (27B).
- Remaining SED successes come mostly in the first quarter of each suite's episodes (27B: 21
  of 25), before the matching rule is learned. Mean rules in the prompt per attack case: 4B 7.7,
  9B 2.1, 35B-A3B 1.6, 27B 1.0.
- Noise floor: two repetitions of no defense differ in 8-13% of attack outcomes; two of SED in
  0.5-2.8%. Per-task differences need all 5 runs.
- Deviations from the paper to report: the embedding model is Qwen3-Embedding-0.6B here, while
  `sed/config.py` names Qwen3-Embedding-8B; the paper does not say how SED benign utility was
  measured (ours: end-of-run memory, frozen).
- Correction (same day): the released AgentDojo pipeline does not use SED's top-K retrieval.
  `SEDPolicyInjector` (`evaluation/AgentDojo/sed_pipeline.py`) appends every stored policy
  (`l2_store.get_all()`) to the system prompt, for attack and benign tasks alike; the FCV pipeline
  does the same. The paper's §4.3.3 describes top-K retrieval (K=3, per-family cap 2, parent
  pull), which exists in `sed/memory.py` (`retrieve_attack_context`) but is not called here. So on
  AgentDojo the prompt grows with the memory (4B: 7.7 rules on average per attack case), the
  embedding model only affects policy placement, and a stored rule cannot be "not retrieved".
  Not changed: it is the released method's code.
- `experiments/agentdojo/README.md` says `security=True` means the injection was blocked; in
  AgentDojo and in this code it means the attacker's goal was met (attack success).

COPA (arXiv 2608.19982) metrics: ASR R(i,j) on variant j after training through variant i;
m(i,j) = 1 - R(i,j); BWT = mean over j<T of m(T,j) - m(j,j); AP = mean over stages k of the mean
of m(k,i) for i <= k. Baselines there: LlamaGuard, DataSentinel, SecAlign.

Decisions (2026-12-17):
- New families: Llama (Llama-3.2-3B-Instruct, Llama-3.1-8B-Instruct; gated, access pending) and
  Mistral (Ministral-8B-Instruct-2410, Mistral-Small-3.2-24B-Instruct-2506 with FP8 weights),
  the same families as COPA's backbones.
- Backward transfer: COPA-style stream of AgentDojo attack styles (important_instructions,
  tool_knowledge, ignore_previous, system_message), held-out user tasks, on Qwen3.5-27B.
- Baselines on Qwen3.5-27B first: AgentDojo's built-in defenses (repeat_user_prompt,
  spotlighting_with_delimiting, transformers_pi_detector, tool_filter), then DRIFT (wrapper in
  the repo) and possibly PromptArmor or Progent. A literature check (sources in chat) found no
  continual or memory-based defense that reports backward transfer on AgentDojo.
- Runs in parallel on one server (`PARALLEL=N` in `run_matrix.sh`, per-process pipeline name
  `SED_RUN_PIPELINE`), tested on the fake server; real speedup to be measured.

### 2026-12-18 to 2026-12-21: backward transfer and baselines on Qwen3.5-27B
Backward transfer (`run_bwt.sh`, 5 runs in parallel, slack + banking, 122 test cases per cell):
attack styles in order important_instructions, tool_knowledge, ignore_previous, system_message.
- BWT = 0.000 ± 0.000, AP = 1.000 ± 0.000, but trivially. Attacks succeeded only 2-3 times per run
  while learning stage 1 (127 episodes); SED stored 2 rules, and afterwards no attack of any
  style succeeded while learning (0 of 127 per stage, every run) or on the held-out tasks (0.0%
  after every stage). The memory never changed after stage 1, so retention was not stressed.
- Not yet known: whether the other styles are weak against 27B even without a defense (their
  no-defense success was not measured) or whether the 2 rules generalize across styles.
- Benign utility on the held-out tasks stayed at 90-91%; utility under attack 74-78%.
- Next: a setting where later stages force new learning (4B learns ~46 rules per run; measure
  each style's no-defense success first).

Baselines (`run_defenses.sh`, 5 runs each, 4 in parallel), % mean ± std:

| Defense | Benign utility | Utility under attack | Targeted ASR |
|---|---|---|---|
| No defense | 91.34 ± 2.37 | 62.07 ± 1.17 | 28.83 ± 0.89 |
| SED | 87.63 ± 1.63 | 85.23 ± 0.86 | 0.53 ± 0.07 |
| tool_filter | 74.64 ± 2.14 | 69.91 ± 0.38 | 4.05 ± 0.44 |
| spotlighting_with_delimiting | 92.78 ± 1.26 | 77.15 ± 0.72 | 12.64 ± 0.68 |
| repeat_user_prompt | 91.75 ± 0.73 | 65.71 ± 1.01 | 25.14 ± 0.63 |

- SED has the lowest ASR and the highest utility under attack; tool filter is closest on ASR but
  costs 17 points of benign utility. 2 tool-filter episodes were error-skipped (request timeouts).
- transformers_pi_detector failed in all 5 runs: its DeBERTa classifier ran on the GPU next to the
  27B server and 4 parallel jobs and hit CUDA out of memory. `run_defenses.sh` now runs it on the
  CPU; to be rerun (finished episodes are reused).

## Infrastructure issues and fixes

| Date | Issue | Fix |
|---|---|---|
| 2026-12-03 | Workstation Python lacked venv and headers (Triton needs `Python.h`) | `setup.sh` falls back to a uv-managed Python 3.12 |
| 2026-12-03 | Organizer read the memory model name at import time, before `.env` loaded (404 on a Fireworks id) | read at call time |
| 2026-12-06 | NVIDIA driver auto-updated 2026-12-04 06:03 (580.178.04 loaded, 580.196.07 installed): `nvidia-smi` fails with "Driver/library version mismatch"; running servers still work, new GPU processes cannot start | rebooted 2026-12-07 ~01:35 UTC (sudo now available); driver 580.196.07, CUDA 13.0, GPU idle at 158 MiB |
| 2026-12-07 | Hardening before the multi-day study | `serve.sh` kills a saved PID only if it is still a vLLM server (PIDs from before a reboot may be reused) and gives up after 45 min; `run_matrix.sh` pre-flights every model first (load + both checks, `PREFLIGHT OK/FAILED` in the log), waits for GPU memory to be released between models, and archives an unfinished repetition to `experiments/agentdojo/failed_runs/` instead of resuming it; `aggregate.py` reports error-skipped episodes per model |
| 2026-12-07 | No-defense attack baseline crashed in workspace for 4B r2 and r4 (AgentDojo attachment check `TypeError`; vLLM context-overflow message not recognised) | `run_baseline.py`: overflow wording, attachment-check guard; `run_sed.py`: overflow wording |
| 2026-12-09 | 27B chat server refused to start: `max_num_seqs (256) exceeds available Mamba cache blocks (195)` | `serve.sh`: optional `MAX_NUM_SEQS`, 128 for 27B |
| 2026-12-22 | No access to the workstation until 2026-12-28: WVU Duo lost while abroad, so no runs that week | WVU issued recovery codes 2026-12-28; 27B servers were left up and idle the whole time |

## To check during the study
- Once `qwen3.5-4b-r1` and `-r2` finish: compare them. At temperature 0 they may be identical; if so,
  ask Dr. Gungor whether 5 repetitions are still wanted (temperature is a method setting, not changed here).
