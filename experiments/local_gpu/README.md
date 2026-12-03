# Running SED on a local GPU (vLLM)

The paper runs every model through the Fireworks API. This directory runs the same
code against open-weight models served locally by [vLLM](https://docs.vllm.ai), so
there is no per-call cost and the model's internals are available for analysis.

Results will **not** match the paper's numbers exactly: the paper's models
(DeepSeek-V4-Flash, GLM-5.2, Kimi-K3) are far larger than what fits on one GPU.
Report these as "SED with <model>", not as a reproduction of the paper's tables.

## How it works

`sed/backend.py` picks the backend from `SED_BACKEND`:

| | `fireworks` (default) | `local` |
|---|---|---|
| chat (agent, judge, policy writer) | Fireworks API | `LLM_BASE_URL` (vLLM :8000) |
| embeddings (retrieval, placement) | Fireworks `qwen3-embedding-8b` | `EMBED_BASE_URL` (vLLM :8001) |
| key | `FIREWORKS_API_KEY` | none needed |

In local mode the client also adapts two Fireworks-only request fields:
`reasoning_effort` is dropped, and `response_format={"type": "json_object", "schema": …}`
becomes standard `json_schema` structured output. Optional `LLM_EXTRA_BODY` (JSON) is
merged into every chat request, for example to turn off a model's thinking mode.

## Steps (on the workstation)

```bash
git clone <repo> SED && cd SED
bash experiments/local_gpu/setup.sh     # venv, vLLM, SED, AgentDojo, local .env
bash experiments/local_gpu/serve.sh     # start chat (:8000) + embedding (:8001) servers
python experiments/local_gpu/check.py   # chat / JSON / tool calls / embeddings: all PASS?

# AgentDojo smoke: one user task x one injection
USER_TASKS=user_task_0 INJECTION_TASKS=injection_task_1 \
  bash experiments/agentdojo/run_smoke_sed.sh

bash experiments/local_gpu/serve.sh stop
```

Long runs should go in `tmux` so they survive an SSH disconnect:
`tmux new -s sed`, run, then detach with `Ctrl-b d` and reattach with `tmux attach -t sed`.

## Choosing models

Defaults in `serve.sh` (override via env):

- `CHAT_MODEL=Qwen/Qwen3.5-4B`: start small to verify the pipeline end to end, then move
  up (`Qwen/Qwen3.5-9B`, then larger). Served with the
  [vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.5-4B) flags: `TOOL_PARSER=qwen3_coder`
  and `REASONING_PARSER=qwen3`. Thinking is off by default
  (`CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}'`); set it to `true` to compare.
- `EMBED_MODEL=Qwen/Qwen3-Embedding-0.6B`: a small sibling of the paper's
  `qwen3-embedding-8b`. If you change it, set the same `EMBED_MODEL` in `.env`.

For other model families, set `TOOL_PARSER` to the matching vLLM tool-call parser.
The served name stays `sed-local`, so `.env` does not change when you swap models,
but memory directories key off `SED_PIPELINE_NAME`. Give each model its own name, or
use a fresh `SED_MEMORY_ROOT`, so policies learned by one model don't leak into another's run.

The same chat model plays the agent, the judge and the policy writer. AgentDojo's
utility and security numbers come from its own ground-truth checks, not from SED's
judge. A weaker judge still changes what gets written to memory.

## Troubleshooting

- **A server died at startup:** see `logs/vllm/{chat,embed}.log`. Out-of-memory errors
  mean you should lower `CHAT_GPU_FRAC` or `MAX_LEN`, or use a smaller `CHAT_MODEL`.
- **`check.py` tool calling fails:** the `TOOL_PARSER` doesn't match the model's format.
- **pip dependency conflicts:** `agentdojo==0.1.35` pins some packages, which may clash
  with vLLM's. If so, put vLLM in its own venv; the SED venv only needs HTTP access to
  the servers.
- **Results look cached:** AgentDojo caches runs under `experiments/agentdojo/runs/`.
  Use `--force-rerun` or a fresh `SED_RUNS_DIR`.
