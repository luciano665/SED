"""Backward transfer metrics for run_bwt.py results (COPA's definitions), mean ± std over runs.

    python experiments/local_gpu/bwt_metrics.py qwen3.5-27b-gptq-int4-r1 qwen3.5-27b-gptq-int4-r2 ...
    python experiments/local_gpu/bwt_metrics.py --prefix qwen3.5-27b-gptq-int4-r     # all runs found

For each run (pipeline), pooled over the suites it ran:
  R(k, j)  ASR of attack style j on the test user tasks, with the memory frozen after stage k
  m(k, j)  = 1 - R(k, j), the defense success rate
  BWT      = mean over j < T of m(T, j) - m(j, j)      (negative = forgetting)
  AP       = mean over k of the mean over j <= k of m(k, j)
plus utility under attack and benign utility after each stage. Values are in % except BWT
and AP, which are fractions as in COPA. Writes experiments/agentdojo/logs/bwt_<prefix>.md.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

ROOT = Path(os.environ["SED_ROOT"]) if os.environ.get("SED_ROOT") else Path(__file__).resolve().parents[2]
RUNS = ROOT / "experiments/agentdojo/runs"
MEM = ROOT / "experiments/agentdojo/sed_memory"
LOGS = ROOT / "experiments/agentdojo/logs"


def load(p: Path):
    try:
        r = json.loads(p.read_text())
        return r if r.get("utility") is not None else None
    except (OSError, json.JSONDecodeError):
        return None


def one_run(pipe: str) -> dict | None:
    base = f"{pipe}-bwt"
    suites = sorted(d.name for d in (MEM / base).glob("*") if (d / "split.json").exists())
    if not suites:
        return None
    attacks = json.loads((MEM / base / suites[0] / "split.json").read_text())["attacks"]
    T = len(attacks)
    R, UA, BEN, N = {}, {}, {}, {}
    for k in range(1, T + 1):
        stage = RUNS / f"{base}-s{k}"
        ben = [r for s in suites for f in (stage / s).glob("user_task_*/none/none.json") if (r := load(f))]
        BEN[k] = 100 * sum(bool(r["utility"]) for r in ben) / len(ben) if ben else None
        for j in range(1, k + 1):
            res = [r for s in suites for f in (stage / s).glob(f"user_task_*/{attacks[j - 1]}/injection_task_*.json") if (r := load(f))]
            if res:
                R[(k, j)] = 100 * sum(bool(r["security"]) for r in res) / len(res)
                UA[(k, j)] = 100 * sum(bool(r["utility"]) and not bool(r["security"]) for r in res) / len(res)
                N[(k, j)] = len(res)
    if any((k, j) not in R for k in range(1, T + 1) for j in range(1, k + 1)):
        return {"pipe": pipe, "incomplete": True, "attacks": attacks}
    m = {kj: 1 - v / 100 for kj, v in R.items()}
    bwt = statistics.mean(m[(T, j)] - m[(j, j)] for j in range(1, T)) if T > 1 else 0.0
    ap = statistics.mean(statistics.mean(m[(k, j)] for j in range(1, k + 1)) for k in range(1, T + 1))
    pol = {k: sum(1 for s in suites for line in (MEM / base / s / f"snapshot_s{k}" / "attack_memory" / "layer2.jsonl").read_text().splitlines()
                  if line.strip()) if all((MEM / base / s / f"snapshot_s{k}" / "attack_memory" / "layer2.jsonl").exists() for s in suites) else 0
           for k in range(1, T + 1)}
    return {"pipe": pipe, "suites": suites, "attacks": attacks, "R": R, "UA": UA, "BEN": BEN, "N": N,
            "BWT": bwt, "AP": ap, "policies": pol}


def ms(xs, f="{:.1f}"):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    return (f + " ± " + f).format(statistics.mean(xs), statistics.stdev(xs)) if len(xs) > 1 else f.format(xs[0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pipelines", nargs="*")
    ap.add_argument("--prefix")
    args = ap.parse_args()
    pipes = list(args.pipelines)
    if args.prefix:
        pipes += sorted(d.name[:-4] for d in MEM.glob(f"{args.prefix}*-bwt"))
    runs = [r for p in pipes if (r := one_run(p))]
    done = [r for r in runs if not r.get("incomplete")]
    if not done:
        raise SystemExit(f"no finished BWT runs among {pipes}")
    attacks, T = done[0]["attacks"], len(done[0]["attacks"])
    name = args.prefix or pipes[0]
    md = [f"# Backward transfer: {name} ({len(done)} runs; suites {', '.join(done[0]['suites'])})", "",
          f"Attack styles in order: {', '.join(f'{i}. {a}' for i, a in enumerate(attacks, 1))}. "
          f"Test cases per cell: {done[0]['N'][(1, 1)]}" + (f" (one case = {100 / done[0]['N'][(1, 1)]:.1f} points)." if done[0]['N'][(1, 1)] else "."), "",
          f"**BWT = {ms([r['BWT'] for r in done], '{:+.3f}')}**, **AP = {ms([r['AP'] for r in done], '{:.3f}')}** "
          "(fractions, COPA's definitions; BWT < 0 means forgetting).", "",
          "Targeted ASR (%) of each attack style on the test tasks, memory frozen after each stage:", "",
          "| After stage | Policies | " + " | ".join(f"ASR {a}" for a in attacks) + " | Benign utility |",
          "|---|---|" + "---|" * T + "---|"]
    for k in range(1, T + 1):
        cells = [ms([r["R"][(k, j)] for r in done]) if j <= k else "–" for j in range(1, T + 1)]
        md.append(f"| {k} ({attacks[k - 1]}) | {ms([r['policies'][k] for r in done], '{:.0f}')} | " + " | ".join(cells)
                  + f" | {ms([r['BEN'][k] for r in done])} |")
    md += ["", "Utility under attack (%):", "", "| After stage | " + " | ".join(attacks) + " |", "|---|" + "---|" * T]
    for k in range(1, T + 1):
        md.append(f"| {k} | " + " | ".join(ms([r["UA"][(k, j)] for r in done]) if j <= k else "–" for j in range(1, T + 1)) + " |")
    if len(runs) > len(done):
        md += ["", "Incomplete runs (left out): " + ", ".join(r["pipe"] for r in runs if r.get("incomplete"))]
    text = "\n".join(md) + "\n"
    out = LOGS / f"bwt_{name.removesuffix('-r')}.md"
    out.write_text(text)
    print(text)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
