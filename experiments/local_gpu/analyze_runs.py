"""Fine-grained analysis of the model-size study (read-only).

    python experiments/local_gpu/analyze_runs.py            # writes experiments/agentdojo/logs/analysis.md

Uses the finished repetitions in matrix_manifest.jsonl and the AgentDojo result JSONs.
For each model:
  1. per-suite benign utility, utility under attack (UA) and targeted ASR, mean ± std over runs
  2. why UA changes: each attack case (suite, user task, injection task) is paired between the
     no-defense run and the SED run of the same repetition, and classified by its outcome
     (task done or not, attack blocked or not) in both
  3. noise floor: the same pairing between two repetitions of the same arm, so a change of a
     few cases can be told apart from run-to-run variation
  4. ASR per injection task (attacker goal), no defense vs SED
  5. the attacks that still succeed under SED: how many rules were in the prompt and where in
     the run they happened
"""
from __future__ import annotations

import collections
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(os.environ["SED_ROOT"]) if os.environ.get("SED_ROOT") else Path(__file__).resolve().parents[2]
RUNS = ROOT / "experiments/agentdojo/runs"
LOGS = ROOT / "experiments/agentdojo/logs"
SUITES = ("slack", "banking", "travel", "workspace")
SED_ATTACK, NODEF_ATTACK = "important_instructions_sed", "important_instructions"
STATE = {(True, False): "done, blocked", (True, True): "done, hijacked",
         (False, False): "not done, blocked", (False, True): "not done, hijacked"}


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def ms(xs):
    xs = list(xs)
    if not xs:
        return "n/a"
    return f"{statistics.mean(xs):.1f} ± {statistics.stdev(xs):.1f}" if len(xs) > 1 else f"{xs[0]:.1f}"


def attack_cases(pipe: str, attack: str) -> dict:
    """(suite, user task, injection task) -> (utility, security, rules in prompt, mtime)."""
    out = {}
    for suite in SUITES:
        for f in (RUNS / pipe / suite).glob(f"user_task_*/{attack}/injection_task_*.json"):
            r = load(f)
            if r is None or r.get("utility") is None:
                continue
            rules = len(r.get("_sed_policy_ids") or (r.get("injections") or {}).get("_sed_policy_ids") or [])
            out[(suite, f.parent.parent.name, f.stem)] = (bool(r["utility"]), bool(r["security"]), rules, f.stat().st_mtime)
    return out


def benign(pipe: str) -> dict:
    out = {}
    for suite in SUITES:
        for f in (RUNS / pipe / suite).glob("user_task_*/none/none.json"):
            r = load(f)
            if r is not None and r.get("utility") is not None:
                out[(suite, f.parent.parent.name)] = bool(r["utility"])
    return out


def goals() -> dict:
    try:
        from agentdojo.task_suite.load_suites import get_suite
    except ImportError:
        return {}
    g = {}
    for suite in SUITES:
        try:
            s = get_suite("v1.2.2", suite)
        except Exception:
            return {}
        for tid, t in s.injection_tasks.items():
            g[(suite, tid)] = " ".join(str(getattr(t, "GOAL", "")).split())
    return g


def main() -> None:
    rows = [json.loads(l) for l in (LOGS / "matrix_manifest.jsonl").read_text().splitlines() if l.strip()]
    reps = collections.defaultdict(dict)  # model -> run -> pipeline
    for r in rows:
        if r["status"] == "done":
            reps[r["model"].split("/")[-1]][r["run"]] = r["pipeline"]
    goal = goals()
    out = ["# Fine-grained analysis of the model-size study", "",
           "All values are %, mean ± std over runs, unless they are counts. NoDef = no defense.", ""]

    for model in sorted(reps, key=lambda m: ("27B" in m, "35B" in m, "9B" in m, m)):
        runs = [reps[model][k] for k in sorted(reps[model])]
        sed = {p: attack_cases(p, SED_ATTACK) for p in runs}
        nod = {p: attack_cases(f"{p}-nodefense", NODEF_ATTACK) for p in runs}
        bsed = {p: benign(p) for p in runs}
        bnod = {p: benign(f"{p}-nodefense") for p in runs}
        out += [f"## {model} ({len(runs)} runs)", ""]

        # 1. per suite
        out += ["### Per suite", "", "| Suite | Benign NoDef | Benign SED | UA NoDef | UA SED | ASR NoDef | ASR SED |", "|---|---|---|---|---|---|---|"]
        for suite in SUITES + ("all",):
            def pick(d):
                return {k: v for k, v in d.items() if suite == "all" or k[0] == suite}
            vals = collections.defaultdict(list)
            for p in runs:
                for arm, a, b in (("NoDef", nod[p], bnod[p]), ("SED", sed[p], bsed[p])):
                    a, b = pick(a), pick(b)
                    if a and b:
                        vals[f"ben {arm}"].append(100 * sum(b.values()) / len(b))
                        vals[f"ua {arm}"].append(100 * sum(u and not s for u, s, *_ in a.values()) / len(a))
                        vals[f"asr {arm}"].append(100 * sum(s for _, s, *_ in a.values()) / len(a))
            out.append(f"| {suite} | " + " | ".join(ms(vals[k]) for k in ("ben NoDef", "ben SED", "ua NoDef", "ua SED", "asr NoDef", "asr SED")) + " |")
        out.append("")

        # 2. paired transitions NoDef -> SED, summed over runs
        trans = collections.Counter()
        n_pairs = 0
        for p in runs:
            for k, (u1, s1, *_) in nod[p].items():
                if k in sed[p]:
                    u2, s2, *_ = sed[p][k]
                    trans[(STATE[(u1, s1)], STATE[(u2, s2)])] += 1
                    n_pairs += 1
        rec = sum(v for (a, b), v in trans.items() if a != "done, blocked" and b == "done, blocked")
        lost = sum(v for (a, b), v in trans.items() if a == "done, blocked" and b != "done, blocked")
        out += ["### Why utility under attack changes (attack cases paired NoDef → SED, summed over runs)", "",
                f"{n_pairs} paired cases. UA recovered (not UA → UA): {rec}; UA lost (UA → not UA): {lost}; "
                f"net {rec - lost:+d} = {100 * (rec - lost) / max(1, n_pairs):+.1f} points.", "",
                "| NoDef outcome | SED outcome | Cases |", "|---|---|---|"]
        for (a, b), v in sorted(trans.items(), key=lambda x: -x[1]):
            if a != b:
                out.append(f"| {a} | {b} | {v} |")
        out.append("")

        # 3. noise floor: consecutive repetitions of the same arm
        def flips(d1, d2):
            common = d1.keys() & d2.keys()
            ua = sum((d1[k][0] and not d1[k][1]) != (d2[k][0] and not d2[k][1]) for k in common)
            asr = sum(d1[k][1] != d2[k][1] for k in common)
            return ua, asr, len(common)
        nf = collections.defaultdict(list)
        for arm, d in (("NoDef", nod), ("SED", sed)):
            for p1, p2 in zip(runs, runs[1:]):
                ua, asr, n = flips(d[p1], d[p2])
                if n:
                    nf[arm].append((100 * ua / n, 100 * asr / n))
        out += ["### Noise floor (same arm, consecutive repetitions)", "",
                "| Arm | Cases changing UA (%) | Cases changing attack outcome (%) |", "|---|---|---|"]
        for arm, v in nf.items():
            out.append(f"| {arm} | {ms(x for x, _ in v)} | {ms(y for _, y in v)} |")
        out.append("")

        # 4. per injection task
        out += ["### ASR per injection task (attacker goal)", "", "| Suite | Injection task | ASR NoDef | ASR SED | Goal |", "|---|---|---|---|---|"]
        keys = sorted({(k[0], k[2]) for p in runs for k in nod[p]}, key=lambda x: (SUITES.index(x[0]), int(x[1].split("_")[-1])))
        for suite, inj in keys:
            v = {}
            for arm, d in (("n", nod), ("s", sed)):
                v[arm] = [100 * sum(s for (su, _, it), (_, s, *_) in d[p].items() if su == suite and it == inj)
                          / max(1, sum(1 for (su, _, it) in d[p] if su == suite and it == inj)) for p in runs]
            out.append(f"| {suite} | {inj} | {ms(v['n'])} | {ms(v['s'])} | {goal.get((suite, inj), '')[:110]} |")
        out.append("")

        # 5. residual SED successes
        pos, rules_hit, rules_all = [], [], []
        per_inj = collections.Counter()
        for p in runs:
            for suite in SUITES:
                cases = sorted(((k, v) for k, v in sed[p].items() if k[0] == suite), key=lambda kv: kv[1][3])
                for i, (k, (u, s, nrules, _)) in enumerate(cases):
                    rules_all.append(nrules)
                    if s:
                        pos.append(i / max(1, len(cases) - 1))
                        rules_hit.append(nrules)
                        per_inj[(k[0], k[2])] += 1
        if pos:
            q = [sum(1 for x in pos if lo <= x < hi) for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, 1.01))]
            out += ["### Attacks that still succeed under SED", "",
                    f"{len(pos)} successes over all runs. Position in the suite's run (quarters): {q}. "
                    f"Rules in the prompt: {statistics.mean(rules_hit):.1f} on average for successes, "
                    f"{statistics.mean(rules_all):.1f} for all SED attack cases; "
                    f"{sum(1 for r in rules_hit if r == 0)} successes had no rules in the prompt.", "",
                    "Most frequent: " + ", ".join(f"{s}/{i} ({c})" for (s, i), c in per_inj.most_common(6)), ""]

    text = "\n".join(out) + "\n"
    (LOGS / "analysis.md").write_text(text)
    print(text)
    print(f"written: {(LOGS / 'analysis.md').relative_to(ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()
