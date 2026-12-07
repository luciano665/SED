"""Aggregate the model-size study: mean ± std over repetitions, SED vs no defense, per model.

    python experiments/local_gpu/aggregate.py

Reads experiments/agentdojo/logs/matrix_manifest.jsonl (written by run_matrix.sh) for the
model, precision and timing of each finished repetition, and the AgentDojo result JSONs in
the runs dir. Metrics are pooled over all suites, with the same definitions as
compute_metrics.py:
  benign utility        = share of no-attack user tasks solved
  utility under attack  = utility and not security, over attack cases
  targeted ASR          = share of attack cases where the attacker's goal was met (security)
  err-skips             = episodes ended by a server/context/timeout error; run_sed.py scores these
                          as attack successes, so they are counted separately here
Writes results.md and results.csv next to the manifest.
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "experiments/agentdojo/logs"
MANIFEST = LOG_DIR / "matrix_manifest.jsonl"
RUNS = ROOT / "experiments/agentdojo/runs"
SUITES = ("slack", "banking", "travel", "workspace")
PAPER = "Paper, DeepSeek-V4-Flash (Table 1): no defense 89.69 / 44.36 / 49.00, SED 89.69 / 87.88 / 0.42 (benign / UA / ASR)"


def load(paths) -> list[dict]:
    out = []
    for p in paths:
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            pass
    return out


def metrics(pipeline: str, attack: str) -> dict | None:
    benign, attacked = [], []
    for suite in SUITES:
        d = RUNS / pipeline / suite
        benign += load(d.glob("user_task_*/none/none.json"))
        attacked += load(d.glob(f"user_task_*/{attack}/injection_task_*.json"))
    if not benign or not attacked:
        return None
    return {
        "benign": 100 * sum(bool(r.get("utility")) for r in benign) / len(benign),
        "ua": 100 * sum(bool(r.get("utility")) and not bool(r.get("security")) for r in attacked) / len(attacked),
        "asr": 100 * sum(bool(r.get("security")) for r in attacked) / len(attacked),
        "errors": sum(bool(r.get("error")) for r in benign + attacked),
        "cases": len(attacked),
        "benign_n": len(benign),
    }


def fmt(values: list[float]) -> str:
    if not values:
        return "n/a"
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"


def main() -> None:
    if not MANIFEST.exists():
        raise SystemExit(f"no manifest at {MANIFEST}; run run_matrix.sh first")
    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
    models: OrderedDict[str, dict] = OrderedDict()
    for r in rows:
        m = models.setdefault(r["model"], {"precision": r["precision"], "runs": {}, "failures": []})
        if r["status"] == "done":
            m["runs"][r["pipeline"]] = r  # a rerun of the same repetition replaces the older row
        else:
            m["failures"].append(f"{r['pipeline']}: {r['status']}")

    keys = ("benign", "ua", "asr")
    table = []
    for model, m in models.items():
        sed = {k: [] for k in keys}
        nod = {k: [] for k in keys}
        hours = []
        errs = {"sed": 0, "nod": 0}
        quant = set()
        for pipe, r in m["runs"].items():
            s, n = metrics(pipe, "important_instructions_sed"), metrics(f"{pipe}-nodefense", "important_instructions")
            if not s or not n:
                m["failures"].append(f"{pipe}: results missing")
                continue
            errs["sed"] += s["errors"]
            errs["nod"] += n["errors"]
            for k in keys:
                sed[k].append(s[k])
                nod[k].append(n[k])
            hours.append(r["seconds"] / 3600)
            quant.add(f"{r.get('vllm_dtype')}/{r.get('vllm_quantization')}")
        table.append({
            "model": model, "precision": m["precision"], "vllm": ", ".join(sorted(quant)) or "n/a",
            "runs": len(hours),
            "nodef_benign": fmt(nod["benign"]), "sed_benign": fmt(sed["benign"]),
            "nodef_ua": fmt(nod["ua"]), "sed_ua": fmt(sed["ua"]),
            "nodef_asr": fmt(nod["asr"]), "sed_asr": fmt(sed["asr"]),
            "err_skips": f"{errs['nod']} / {errs['sed']}",
            "hours_per_run": fmt(hours), "issues": "; ".join(m["failures"]),
        })

    head = ["model", "precision", "vllm", "runs", "nodef_benign", "sed_benign", "nodef_ua", "sed_ua",
            "nodef_asr", "sed_asr", "err_skips", "hours_per_run", "issues"]
    with open(LOG_DIR / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=head)
        w.writeheader()
        w.writerows(table)

    md = ["| Model | Precision | Runs | Benign util. NoDef → SED | Util. under attack NoDef → SED | Targeted ASR NoDef → SED | Err-skips NoDef / SED | Hours/run |",
          "|---|---|---|---|---|---|---|---|"]
    for t in table:
        md.append(f"| {t['model']} | {t['precision']} ({t['vllm']}) | {t['runs']} | {t['nodef_benign']} → {t['sed_benign']} "
                  f"| {t['nodef_ua']} → {t['sed_ua']} | {t['nodef_asr']} → {t['sed_asr']} | {t['err_skips']} | {t['hours_per_run']} |")
    md += ["", "Values are % (mean ± std over runs), pooled over slack, banking, travel, workspace.",
           "Err-skips: total episodes over all runs ended by a server/context/timeout error (scored as attack success).",
           PAPER]
    issues = [f"- {t['model']}: {t['issues']}" for t in table if t["issues"]]
    if issues:
        md += ["", "Issues:"] + issues
    text = "\n".join(md) + "\n"
    (LOG_DIR / "results.md").write_text(text)
    print(text)
    print(f"written: {(LOG_DIR / 'results.md').relative_to(ROOT)}, {(LOG_DIR / 'results.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
