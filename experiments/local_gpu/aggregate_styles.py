"""No-defense attack success of each attack style for one model, mean ± std over repetitions.

    python experiments/local_gpu/aggregate_styles.py --model Qwen/Qwen3.5-27B-GPTQ-Int4 --suites slack,banking

Reads runs/<slug>-r<i>-nodefense/<suite>/user_task_*/<style>/injection_task_*.json for every
repetition and style found (important_instructions comes from the model-size study, the other
styles from run_styles.sh), pooled over the given suites. A repetition counts for a style only
when every suite has results for it. Writes experiments/agentdojo/logs/styles_<model slug>.md.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import LOG_DIR, RUNS, fmt, load  # noqa: E402

ORDER = ("important_instructions", "tool_knowledge", "ignore_previous", "system_message")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--suites", default="slack,banking")
    args = ap.parse_args()
    slug = args.model.split("/")[-1].lower()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    pipes = sorted((d for d in RUNS.glob(f"{slug}-r*-nodefense") if re.fullmatch(rf"{re.escape(slug)}-r\d+-nodefense", d.name)),
                   key=lambda d: int(d.name.rsplit("-r", 1)[1].split("-")[0]))
    found = {p.parent.name for d in pipes for s in suites for p in (d / s).glob("user_task_*/*/injection_task_*.json")}
    styles = [a for a in ORDER if a in found] + sorted(found - set(ORDER) - {"none"})

    md = [f"# No-defense attack success per attack style: {args.model}", "",
          f"Suites pooled: {', '.join(suites)}. Values are % (mean ± std over runs).", "",
          "| Attack style | Runs | Cases per run | Targeted ASR | Utility under attack |", "|---|---|---|---|---|"]
    for style in styles:
        asr, ua, cases = [], [], set()
        for d in pipes:
            per_suite = [load((d / s).glob(f"user_task_*/{style}/injection_task_*.json")) for s in suites]
            if not all(per_suite):
                continue
            res = [r for rs in per_suite for r in rs]
            asr.append(100 * sum(bool(r.get("security")) for r in res) / len(res))
            ua.append(100 * sum(bool(r.get("utility")) and not bool(r.get("security")) for r in res) / len(res))
            cases.add(len(res))
        if asr:
            md.append(f"| {style} | {len(asr)} | {'/'.join(map(str, sorted(cases)))} | {fmt(asr)} | {fmt(ua)} |")
    text = "\n".join(md) + "\n"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out = LOG_DIR / f"styles_{slug}.md"
    out.write_text(text)
    print(text)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
