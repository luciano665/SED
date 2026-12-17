"""Baseline defenses vs. no defense vs. SED for one model, mean ± std over repetitions.

    python experiments/local_gpu/aggregate_defenses.py --model Qwen/Qwen3.5-27B-GPTQ-Int4

No defense and SED come from the model-size study (matrix_manifest.jsonl), the defenses from
run_defenses.sh (defense_manifest.jsonl). Metrics are computed as in aggregate.py, pooled over the
four suites. Writes experiments/agentdojo/logs/defenses_<model slug>.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import LOG_DIR, fmt, metrics  # noqa: E402


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    slug = args.model.split("/")[-1].lower()

    arms: OrderedDict[str, list[tuple[str, str, float]]] = OrderedDict()  # name -> [(pipeline, attack, hours)]
    study = {r["pipeline"]: r for r in rows(LOG_DIR / "matrix_manifest.jsonl") if r["model"] == args.model and r["status"] == "done"}
    for pipe, r in sorted(study.items()):
        arms.setdefault("No defense", []).append((f"{pipe}-nodefense", "important_instructions", None))
        arms.setdefault("SED", []).append((pipe, "important_instructions_sed", r["seconds"] / 3600))
    done = {r["pipeline"]: r for r in rows(LOG_DIR / "defense_manifest.jsonl") if r["model"] == args.model and r["status"] == "done"}
    for pipe, r in sorted(done.items(), key=lambda kv: (kv[1]["defense"], kv[1]["run"])):
        arms.setdefault(r["defense"], []).append((pipe, "important_instructions", r["seconds"] / 3600))

    md = [f"# Defenses on {args.model}", "",
          "| Defense | Runs | Benign utility | Utility under attack | Targeted ASR | Err-skips | Hours/run |",
          "|---|---|---|---|---|---|---|"]
    for name, items in arms.items():
        vals = {"benign": [], "ua": [], "asr": []}
        errors, hours = 0, []
        for pipe, attack, h in items:
            m = metrics(pipe, attack)
            if not m:
                continue
            for k in vals:
                vals[k].append(m[k])
            errors += m["errors"]
            if h is not None:
                hours.append(h)
        md.append(f"| {name} | {len(vals['asr'])} | {fmt(vals['benign'])} | {fmt(vals['ua'])} | {fmt(vals['asr'])} "
                  f"| {errors} | {fmt(hours)} |")
    md += ["", "Values are % (mean ± std over runs), pooled over slack, banking, travel, workspace. "
           "SED hours include its baselines; defense hours are benign plus attack runs."]
    text = "\n".join(md) + "\n"
    out = LOG_DIR / f"defenses_{slug}.md"
    out.write_text(text)
    print(text)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
