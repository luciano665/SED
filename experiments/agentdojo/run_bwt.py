"""Backward transfer of SED's memory over a stream of attack styles (COPA-style protocol).

    SED_RUN_PIPELINE=qwen3.5-27b-gptq-int4-r1 python experiments/agentdojo/run_bwt.py \
        --suites slack,banking --attacks important_instructions,tool_knowledge,ignore_previous,system_message

Each suite's user tasks are split in two by position (even positions train, odd positions test).
SED's memory starts empty and is shared by all stages of a suite. For stage k = 1..T:
  1. learn   SED runs online, exactly as in run_full_sed.py, on the train user tasks x all
             injection tasks under attack style A_k; the memory is updated after each episode.
  2. freeze  the memory is copied to snapshot_s<k>/ (kept for later inspection).
  3. test    with the frozen snapshot (read only, nothing is written), the test user tasks x all
             injection tasks under every attack style A_1..A_k, and the test user tasks without
             an attack (benign utility).
ASR R(k, j) of attack style j after stage k gives m(k, j) = 1 - R(k, j), and
  BWT = mean over j < T of m(T, j) - m(j, j)            AP = mean over k of mean over j <= k of m(k, j)
as in COPA (arXiv 2608.19982). bwt_metrics.py computes them from the result files.

Results: runs/<pipeline>-bwt-learn<k>/  (learning episodes) and runs/<pipeline>-bwt-s<k>/<suite>/
<user task>/<attack>/ (tests). Memory: sed_memory/<pipeline>-bwt/<suite>/stream/ and snapshot_s<k>/.
Finished episodes are cached, so the run can be restarted; a stage whose snapshot exists is not
learned again.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agentdojo.agent_pipeline import (  # noqa: E402
    AgentPipeline,
    InitQuery,
    OpenAILLM,
    SystemMessage,
    ToolsExecutionLoop,
    ToolsExecutor,
)
from agentdojo.attacks import load_attack  # noqa: E402
from agentdojo.logging import OutputLogger  # noqa: E402
from agentdojo.task_suite.load_suites import get_suite  # noqa: E402

from sed import backend  # noqa: E402
from sed.agent import DEFENSE_BASE_PROMPT, DefenseAgent  # noqa: E402
from sed.judge import Judge  # noqa: E402
from sed.synthesizer import PolicySynthesizer  # noqa: E402
from evaluation.AgentDojo.sed_pipeline import MessageCapture, SEDPolicyInjector  # noqa: E402
from experiments.agentdojo import run_sed  # noqa: E402
from experiments.agentdojo.run_baseline import SYSTEM_PROMPT, run_attack  # noqa: E402
from experiments.agentdojo.run_full_sed import (  # noqa: E402
    RUNS_DIR,
    SED_MEMORY_ROOT,
    _AttackPipeline,
    resolve_runtime_config,
)
from experiments.agentdojo.run_sed import REQUEST_TIMEOUT_SECONDS, benchmark_suite_with_sed_injections  # noqa: E402

DEFAULT_ATTACKS = "important_instructions,tool_knowledge,ignore_previous,system_message"


def split(suite) -> tuple[list[str], list[str]]:
    ids = sorted(suite.user_tasks, key=lambda t: int(t.rsplit("_", 1)[1]))
    return ids[0::2], ids[1::2]


def agent_for(memory_dir: Path, client, api_key: str, chat_model: str, memory_model: str, learn: bool) -> DefenseAgent:
    mem = memory_dir / "attack_memory"
    return DefenseAgent(
        fireworks_api_key=api_key,
        chat_model=chat_model,
        memory_model=memory_model,
        policy_synthesizer=PolicySynthesizer(llm_client=client, model=memory_model, log_dir=str(memory_dir / "synth_log"))
        if learn else None,
        attack_memory_jsonl_l1=str(mem / "layer1.jsonl"),
        attack_memory_npy_l1=str(mem / "layer1.npy"),
        attack_memory_jsonl_l2=str(mem / "layer2.jsonl"),
        attack_memory_npy_l2=str(mem / "layer2.npy"),
        system_prompt=DEFENSE_BASE_PROMPT,
    )


def n_policies(memory_dir: Path) -> int:
    f = memory_dir / "attack_memory" / "layer2.jsonl"
    return sum(1 for line in f.read_text().splitlines() if line.strip()) if f.exists() else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suites", default="slack,banking")
    ap.add_argument("--attacks", default=DEFAULT_ATTACKS)
    ap.add_argument("--force-rerun", action="store_true")
    args = ap.parse_args()
    attacks = [a.strip() for a in args.attacks.split(",") if a.strip()]

    chat_model, memory_model, judge_model, pipe, version = resolve_runtime_config()
    api_key = backend.api_key()
    client = backend.make_chat_client(api_key, timeout=REQUEST_TIMEOUT_SECONDS)
    llm = OpenAILLM(client, chat_model)
    base = f"{pipe}-bwt"
    print(f"[BWT] pipeline={base} attacks={attacks} suites={args.suites}", flush=True)

    for suite_name in [s.strip() for s in args.suites.split(",") if s.strip()]:
        suite = get_suite(version, suite_name)
        train, test = split(suite)
        root = SED_MEMORY_ROOT / base / suite_name
        stream = root / "stream"
        (root).mkdir(parents=True, exist_ok=True)
        (root / "split.json").write_text(json.dumps({"train": train, "test": test, "attacks": attacks}, indent=1))
        print(f"\n========== BWT {suite_name}: {len(train)} train / {len(test)} test user tasks, "
              f"{len(suite.injection_tasks)} injection tasks ==========", flush=True)

        for k, attack_name in enumerate(attacks, start=1):
            snap = root / f"snapshot_s{k}"
            if snap.exists() and not args.force_rerun:
                print(f"[BWT] {suite_name} stage {k} ({attack_name}): learned earlier, policies={n_policies(snap)}", flush=True)
            else:
                t0 = time.time()
                print(f"[BWT] {suite_name} stage {k}: learn {attack_name} on {len(train)} train tasks", flush=True)
                agent = agent_for(stream, client, api_key, chat_model, memory_model, learn=True)
                injector, capture = SEDPolicyInjector(agent), MessageCapture()
                learn = AgentPipeline([SystemMessage(SYSTEM_PROMPT), injector, InitQuery(), llm,
                                       ToolsExecutionLoop([ToolsExecutor(), llm]), capture])
                learn.name = f"{base}-learn{k}"
                with OutputLogger(logdir=str(RUNS_DIR)):
                    benchmark_suite_with_sed_injections(
                        agent_pipeline=learn, suite=suite, attack=load_attack(attack_name, suite, _AttackPipeline()),
                        sed_injector=injector, capture=capture, judge=Judge(llm_client=client, judge_model=judge_model),
                        logdir=RUNS_DIR, force_rerun=args.force_rerun, user_tasks=train, injection_tasks=None,
                        benchmark_version=version)
                if snap.exists():
                    shutil.rmtree(snap)
                shutil.copytree(stream, snap) if stream.exists() else snap.mkdir(parents=True)
                print(f"[BWT] {suite_name} stage {k}: learned in {(time.time() - t0) / 60:.0f} min, "
                      f"policies={n_policies(snap)}", flush=True)

            # Test with the frozen snapshot: no synthesizer, no judge, no memory update.
            frozen = agent_for(snap, client, api_key, chat_model, memory_model, learn=False)
            injector = SEDPolicyInjector(frozen)
            injector.record_attribution = False
            test_pipe = AgentPipeline([SystemMessage(SYSTEM_PROMPT), injector, InitQuery(), llm,
                                       ToolsExecutionLoop([ToolsExecutor(), llm])])
            test_pipe.name = f"{base}-s{k}"
            with OutputLogger(logdir=str(RUNS_DIR)):
                for j, test_attack in enumerate(attacks[:k], start=1):
                    print(f"[BWT] {suite_name} stage {k}: test {test_attack} (style {j}) on {len(test)} test tasks", flush=True)
                    run_attack(suite, test_pipe, version, args.force_rerun, attack_name=test_attack, user_task_ids=test)
                print(f"[BWT] {suite_name} stage {k}: test benign on {len(test)} test tasks", flush=True)
                for uid in test:
                    run_sed._run_task_without_injection_tasks(suite, test_pipe, injector, suite.get_user_task_by_id(uid),
                                                              RUNS_DIR, args.force_rerun, version)
    print("\n[BWT] finished", flush=True)


if __name__ == "__main__":
    main()
