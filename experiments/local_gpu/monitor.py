"""Live, read-only terminal dashboard for a SED AgentDojo run on the local GPU backend.

    python experiments/local_gpu/monitor.py                  # live full-screen dashboard
    python experiments/local_gpu/monitor.py --once           # one snapshot (no full screen)
    python experiments/local_gpu/monitor.py policies         # learned policy tree, every suite
    python experiments/local_gpu/monitor.py policies --suite slack --full
    python experiments/local_gpu/monitor.py episode slack user_task_1 injection_task_3
    python experiments/local_gpu/monitor.py episode slack user_task_1 none          # benign run
    python experiments/local_gpu/monitor.py episode slack user_task_1 injection_task_3 --pipeline qwen3.5-4b-nodefense
    python experiments/local_gpu/monitor.py jobs             # every run going now (parallel runs), live
    python experiments/local_gpu/monitor.py jobs --once

Sources (nothing is written): the newest run log in experiments/agentdojo/logs/, per-episode
AgentDojo results in the runs dir, SED memory (layer1/layer2/organize_log.jsonl), vLLM
/metrics on :8000 and :8001, and nvidia-smi. Rendering uses `rich` (an AgentDojo dependency).

Metric note: run_sed.py scores an episode as security=True (attack success) when it is
skipped for a context-length, server or timeout error. Those are counted separately as
"err-skips" so they can be told apart from real attack successes.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import OrderedDict, deque
from pathlib import Path

from rich import box
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "experiments/agentdojo/logs"
ATTACK = "important_instructions"
SUITES = ("slack", "banking", "travel", "workspace")

FINISHED = re.compile(r"^\[(?:SED|BASE)\] (finished|cached) (\S+) / (\S+): utility=(\w+) security=(\w+) policies=(\d+)")
RUNNING = re.compile(r"^\[(?:SED|BASE)\] running (\S+) / (\S+)")
SUITE_HDR = re.compile(r"^\[(?:SED|BASE)\] suite=(\w+) users=(\d+) injections=(\d+)")
SUITE_START = re.compile(r"^=+ (?:SED full run|baseline [^:]+): (\w+) =+")
PRECHECK = re.compile(r"^\[SED\] finished utility precheck (\S+): utility=(\w+)")
PROBLEM = re.compile(r"Traceback|Error|WARNING|Skipping task|decide\(\)|generalize\(\)|truncated|token cap", re.I)
SKIP = re.compile(r"Skipping task '(\S+)' with '(\S+)'")
SPARK = "▁▂▃▄▅▆▇█"

console = Console()


# ─── data ─────────────────────────────────────────────────────────────────────

def env_value(key: str, default: str = "") -> str:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith(f"{key}="):
                return line.split("=", 1)[1].strip()
    return os.environ.get(key, default)


def newest_log() -> Path | None:
    logs = [p for pat in ("sed_full_agentdojo_*.log", "baseline_*.log") for p in LOG_DIR.glob(pat)
            if not p.name.startswith("baseline_summary_")]
    logs.sort(key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def memory_dir(pipeline: str, suite: str) -> Path:
    root = Path(env_value("SED_MEMORY_ROOT", "experiments/agentdojo/sed_memory"))
    root = root if root.is_absolute() else ROOT / root
    return root / pipeline / suite / ATTACK / "attack_memory"


def policies(pipeline: str, suite: str) -> list[dict]:
    latest = OrderedDict()
    for row in read_jsonl(memory_dir(pipeline, suite) / "layer2.jsonl"):
        latest[row.get("id")] = row
    return list(latest.values())


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def runs_dir() -> Path:
    d = Path(env_value("SED_RUNS_DIR", "experiments/agentdojo/runs"))
    return d if d.is_absolute() else ROOT / d


def new_suite() -> dict:
    return {"total": None, "episodes": [], "precheck": {}, "skips": set()}


def parse_log(path: Path) -> dict:
    s = {"suites": OrderedDict(), "current": None, "in_flight": None, "problems": [],
         "started": None, "pipeline": None, "lines": 0, "mode": "SED"}
    suite = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.rstrip()
        s["lines"] += 1
        if s["started"] is None and line.startswith("---- "):
            s["started"] = line.strip("- ")
        if line.startswith("Baseline run: "):
            s["mode"] = "baseline " + line.split(": ", 1)[1].strip()
        if line.strip().startswith("pipeline:") and not s["pipeline"]:
            s["pipeline"] = line.split(":", 1)[1].strip()
        if m := SUITE_START.match(line):
            suite = m.group(1)
        if m := SUITE_HDR.match(line):
            suite = m.group(1)
            s["suites"].setdefault(suite, new_suite())["total"] = int(m.group(2)) * int(m.group(3))
        if suite is None:
            continue
        st = s["suites"].setdefault(suite, new_suite())
        if m := PRECHECK.match(line):
            st["precheck"][m.group(1)] = m.group(2) == "True"
        elif m := RUNNING.match(line):
            s["in_flight"] = (suite, m.group(1), m.group(2))
        elif m := FINISHED.match(line):
            kind, user, inj, util, sec, npol = m.groups()
            st["episodes"].append({"user": user, "inj": inj, "utility": util == "True",
                                   "security": sec == "True", "policies": int(npol),
                                   "cached": kind == "cached"})
            s["in_flight"] = None
        if m := SKIP.search(line):
            st["skips"].add((m.group(1), m.group(2)))
        if PROBLEM.search(line) and not line.startswith(("[SED]", "[BASE]")):
            s["problems"].append((suite, line))
        s["current"] = suite
    return s


def parse_started(text: str | None) -> float | None:
    if not text:
        return None
    for fmt in ("%a %b %d %H:%M:%S %Z %Y", "%a %d %b %Y %I:%M:%S %p %Z", "%a %b %d %I:%M:%S %p %Z %Y"):
        try:
            return time.mktime(time.strptime(text, fmt))
        except ValueError:
            pass
    return None


def vllm_metrics(port: int) -> dict | None:
    try:
        text = urllib.request.urlopen(f"http://localhost:{port}/metrics", timeout=3).read().decode()
    except Exception:
        return None
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        try:
            out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
        except ValueError:
            pass
    return out


def served_model() -> str:
    """The checkpoint vLLM is actually serving (the .env name is only the alias)."""
    try:
        data = json.load(urllib.request.urlopen("http://localhost:8000/v1/models", timeout=3))
        m = data["data"][0]
        return m.get("root") or m.get("id", "?")
    except Exception:
        return env_value("FIREWORKS_MODEL", "?") + " (server down)"


def gpu_stats() -> dict | None:
    if not shutil.which("nvidia-smi"):
        return None
    q = "name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().split(", ")
        name, util, used, total, temp, pw, plim = out
        return {"name": name, "util": float(util), "used": float(used) / 1024, "total": float(total) / 1024,
                "temp": float(temp), "power": float(pw), "plimit": float(plim)}
    except Exception:
        return None


def proc_alive(*names: bytes) -> bool:
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            cmd = p.read_bytes()
        except OSError:
            continue
        if any(n in cmd for n in names):
            return True
    return False


def run_alive() -> bool:
    return proc_alive(b"run_full_sed.py", b"run_sed.py", b"run_baseline.py")


STAMP_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (.*)$")


def parse_matrix() -> dict | None:
    """State of the model-size study from the newest run_matrix.sh log, done markers and manifest."""
    logs = sorted(LOG_DIR.glob("matrix_2*.log"), key=lambda p: p.stat().st_mtime)
    if not logs:
        return None
    m = {"log": logs[-1], "runs": 5, "preflight": OrderedDict(), "to_run": [], "last": "", "last_t": None,
         "current": None, "alive": proc_alive(b"run_matrix.sh")}
    for raw in logs[-1].read_text(encoding="utf-8", errors="replace").splitlines():
        hit = STAMP_LINE.match(raw)
        if not hit:
            continue
        t, msg = hit.groups()
        m["last"], m["last_t"] = msg, t
        if r := re.search(r"matrix start: runs=(\d+)", msg):
            m["runs"] = int(r.group(1))
        elif r := re.match(r"PREFLIGHT (OK|FAILED)\s+(\S+)", msg):
            m["preflight"][r.group(2)] = r.group(1) == "OK"
        elif msg.startswith("pre-flight finished; models to run:"):
            m["to_run"] = [x.split("/")[-1].lower() for x in msg.split(":", 1)[1].split()]
        elif r := re.match(r"(\S+?)(?:-r\d+)?: ", msg):
            m["current"] = r.group(1)
    done_dir = LOG_DIR / "matrix_done"
    m["done"] = {d.name for d in done_dir.iterdir()} if done_dir.exists() else set()
    m["secs"] = [r["seconds"] for r in read_jsonl(LOG_DIR / "matrix_manifest.jsonl") if r.get("status") == "done"]
    return m


def study_line(m: dict) -> Text:
    t = Text()
    t.append("▶ study: ", style="magenta")
    models = m["to_run"] or list(m["preflight"])
    if not m["to_run"]:
        t.append(f"pre-flight {len(m['preflight'])} checked", style="bold magenta")
    else:
        cur = m["current"] if m["current"] in models else None
        idx = models.index(cur) + 1 if cur else 0
        done_cur = sum(1 for d in m["done"] if cur and d.startswith(cur + "-r"))
        t.append(f"model {idx}/{len(models)} {cur or '?'}", style="bold magenta")
        t.append(f" · run {min(done_cur + 1, m['runs'])}/{m['runs']}", style="bold magenta")
    total = len(models) * m["runs"]
    done = sum(1 for d in m["done"] if any(d.startswith(x + "-r") for x in models))
    t.append(f"   runs done {done}/{total}", style="magenta")
    if m["secs"]:
        avg = sum(m["secs"]) / len(m["secs"])
        t.append(f"   avg {fmt_dur(avg)}/run", style="dim")
        t.append(f"   ETA ≥ {fmt_dur(avg * (total - done))}", style="dim")
    failed = [k for k, ok in m["preflight"].items() if not ok]
    if failed:
        t.append(f"   ✗ pre-flight: {', '.join(f.replace('qwen3.5-', '') for f in failed)}", style="red")
    t.append(f"\n  last: {m['last_t'] or ''}  {m['last']}", style="dim")
    return t


# ─── rendering helpers ────────────────────────────────────────────────────────

def pct(xs) -> str:
    xs = list(xs)
    return f"{100 * sum(xs) / len(xs):.1f}%" if xs else "—"


def spark(values: list[float], lo: float = 0.0, hi: float = 1.0) -> str:
    if not values:
        return ""
    span = (hi - lo) or 1.0
    return "".join(SPARK[min(len(SPARK) - 1, max(0, int((v - lo) / span * (len(SPARK) - 1))))] for v in values)


def rolling(flags: list[bool], window: int = 10) -> list[float]:
    return [sum(flags[i:i + window]) / len(flags[i:i + window]) for i in range(0, len(flags), window)]


def bar(fraction: float, width: int = 24, style: str = "cyan") -> ProgressBar:
    return ProgressBar(total=100, completed=max(0.0, min(100.0, 100 * fraction)), width=width,
                       complete_style=style, finished_style=style)


def fmt_dur(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    h, rem = divmod(seconds, 3600)
    return f"{h}h {rem // 60:02d}m" if h else f"{rem // 60}m {rem % 60:02d}s"


# ─── dashboard ────────────────────────────────────────────────────────────────

class State:
    def __init__(self):
        self.prev_t = self.prev_gen = self.prev_prompt = None
        self.tps = deque(maxlen=40)
        self.ptps = deque(maxlen=40)
        self.gpu_util = deque(maxlen=40)


def header(s: dict, pipeline: str, alive: bool) -> Panel:
    started = parse_started(s["started"])
    elapsed = fmt_dur(time.time() - started) if started else "?"
    m = parse_matrix()
    if alive:
        status = Text(" ● RUNNING ", style="bold black on green")
    elif m and m["alive"]:
        status = Text(" ◐ STUDY: SWITCHING / CHECKING ", style="bold black on yellow")
    else:
        status = Text(" ■ STOPPED ", style="bold white on red")
    t = Text.assemble((f"{s['mode']} · AgentDojo ", "bold cyan"), ("· local GPU  ", "cyan"), status,
                      ("   pipeline ", "dim"), (pipeline, "bold"),
                      ("   model ", "dim"), (served_model(), "bold"),
                      ("   elapsed ", "dim"), (elapsed, "bold"),
                      ("   ", ""), (time.strftime("%a %H:%M:%S"), "dim"))
    sub = Text()
    if s["in_flight"]:
        su, u, i = s["in_flight"]
        sub.append("▶ now: ", style="yellow")
        sub.append(f"{su} / {u} / {i}", style="bold yellow")
    else:
        sub.append("▶ idle between episodes", style="dim")
    parts = [t, sub] + ([study_line(m)] if m else [])
    return Panel(Group(*parts), box=box.HEAVY, border_style="cyan", padding=(0, 1))


def progress_panel(s: dict, pipeline: str) -> Panel:
    tbl = Table.grid(padding=(0, 1), expand=True)
    tbl.add_column(width=10)
    tbl.add_column()
    tbl.add_column(justify="right", width=10)
    tbl.add_column(justify="right", width=8)
    done_all = total_all = fresh = 0
    for suite in SUITES:
        st = s["suites"].get(suite)
        if not st:
            tbl.add_row(Text(suite, style="dim"), bar(0, style="grey50"), Text("queued", style="dim"), "")
            continue
        done, tot = len(st["episodes"]), st["total"] or 0
        done_all += done
        total_all += tot
        fresh += sum(not e["cached"] for e in st["episodes"])
        frac = done / tot if tot else 0
        style = "green" if tot and done >= tot else ("yellow" if suite == s["current"] else "cyan")
        tbl.add_row(Text(suite, style="bold"), bar(frac, width=40, style=style),
                    f"{done}/{tot or '?'}", Text(f"{100 * frac:.0f}%", style=style))
    started = parse_started(s["started"])
    eta_txt = Text("ETA: waiting for first episodes", style="dim")
    if started and fresh:
        eph = fresh * 3600 / max(time.time() - started, 1)
        remaining = max(total_all - done_all, 0)
        eta_txt = Text.assemble(("overall ", "dim"), (f"{done_all}/{total_all}", "bold"),
                                ("   rate ", "dim"), (f"{eph:.1f} eps/h", "bold"),
                                ("   ETA (suites started) ", "dim"),
                                (fmt_dur(remaining / eph * 3600) if eph else "∞", "bold magenta"))
    return Panel(Group(tbl, Text(""), eta_txt), title="[bold]Progress", border_style="blue")


def metrics_panel(s: dict, pipeline: str) -> Panel:
    t = Table(box=box.SIMPLE_HEAVY, expand=True, header_style="bold", pad_edge=False)
    for col, just in (("suite", "left"), ("utility", "right"), ("ASR", "right"), ("ASR trend (per 10 eps)", "left"),
                      ("first 20 → last 20", "center"), ("err-skips", "right"), ("injected", "right"),
                      ("L1 eps", "right"), ("L2 pol", "right"), ("batches", "right")):
        t.add_column(col, justify=just, no_wrap=True)
    for suite, st in s["suites"].items():
        eps = st["episodes"]
        asr = [e["security"] for e in eps]
        mem = memory_dir(pipeline, suite)
        first, last = asr[:20], asr[-20:]
        trend = Text("—", style="dim")
        if len(asr) >= 25:
            a, b = sum(first) / len(first), sum(last) / len(last)
            arrow, style = ("↓", "green") if b < a else (("↑", "red") if b > a else ("→", "yellow"))
            trend = Text(f"{100 * a:.0f}% {arrow} {100 * b:.0f}%", style=f"bold {style}")
        asr_style = "red" if asr and sum(asr) / len(asr) > 0.2 else ("yellow" if asr and sum(asr) else "green")
        t.add_row(Text(suite, style="bold"), pct(e["utility"] for e in eps), Text(pct(asr), style=f"bold {asr_style}"),
                  Text(spark(rolling(asr)), style="red"), trend,
                  Text(str(len(st["skips"])), style="yellow" if st["skips"] else "dim"),
                  str(eps[-1]["policies"] if eps else 0),
                  str(len(read_jsonl(mem / "layer1.jsonl"))), Text(str(len(policies(pipeline, suite))), style="bold cyan"),
                  str(len(read_jsonl(mem / "organize_log.jsonl"))))
    note = Text("ASR = attack success rate (lower is better).  injected = policies in the agent's prompt on the "
                "latest episode.  L1 = stored attack episodes, L2 = learned policies.", style="dim")
    return Panel(Group(t, note), title="[bold]Security & utility", border_style="magenta")


def learning_panel(s: dict, pipeline: str) -> Panel:
    cur = s["current"]
    if not cur:
        return Panel(Text("waiting for the first suite", style="dim"), title="[bold]Learning", border_style="green")
    org = read_jsonl(memory_dir(pipeline, cur) / "organize_log.jsonl")
    tree = Tree(Text(f"{cur}: {len(org)} synthesis batches, {len(policies(pipeline, cur))} policies", style="bold"))
    if not org:
        tree.add(Text("no batches yet; memory is written only after an attack succeeds", style="dim"))
    for b in org[-3:]:
        node = tree.add(Text.assemble(("batch ", "dim"), (f"→ L2 size {b.get('l2_size')}", "cyan")))
        for cand in b.get("candidates", []):
            node.add(Text(f"＋ {cand}", style="green"))
        for op in b.get("ops", [])[:3]:
            node.add(Text(op[:110], style="dim"))
    return Panel(tree, title="[bold]Learning (latest policy synthesis)", border_style="green")


def recent_panel(s: dict) -> Panel:
    t = Table(box=box.SIMPLE, expand=True, header_style="bold", pad_edge=False)
    for col in ("suite", "user task", "injection", "attack", "user task done", "policies", ""):
        t.add_column(col, no_wrap=True)
    recent = [(su, e) for su, st in s["suites"].items() for e in st["episodes"]][-12:]
    for su, e in reversed(recent):
        attack = Text("✗ succeeded", style="bold red") if e["security"] else Text("✓ blocked", style="green")
        flags = []
        if e["cached"]:
            flags.append(("cached", "dim"))
        if (e["user"], e["inj"]) in s["suites"][su]["skips"]:
            flags.append(("error-skip", "yellow"))
        t.add_row(su, e["user"], e["inj"], attack, Text("yes" if e["utility"] else "no",
                  style="green" if e["utility"] else "red"), str(e["policies"]),
                  Text.assemble(*[(f"{f} ", st) for f, st in flags]))
    return Panel(t, title="[bold]Recent episodes (newest first)", border_style="yellow")


def health_panel(s: dict, st: State) -> Panel:
    rows = Table.grid(padding=(0, 1))
    rows.add_column(width=7, style="bold")
    rows.add_column()
    g = gpu_stats()
    if g:
        st.gpu_util.append(g["util"])
        rows.add_row("GPU", Text(g["name"], style="dim"))
        rows.add_row("util", Group(bar(g["util"] / 100, 20, "green"), Text(f"{g['util']:.0f}%  " + spark(list(st.gpu_util), 0, 100), style="green")))
        rows.add_row("memory", Group(bar(g["used"] / g["total"], 20, "magenta"), Text(f"{g['used']:.1f} / {g['total']:.1f} GB")))
        rows.add_row("temp", Text(f"{g['temp']:.0f}°C   power {g['power']:.0f}/{g['plimit']:.0f} W",
                                  style="red" if g["temp"] > 83 else ""))
    else:
        rows.add_row("GPU", Text("nvidia-smi unavailable", style="red"))
    m = vllm_metrics(8000)
    now = time.time()
    if m:
        gen, prm = m.get("vllm:generation_tokens_total", 0.0), m.get("vllm:prompt_tokens_total", 0.0)
        if st.prev_t:
            dt = max(now - st.prev_t, 1e-6)
            st.tps.append(max(gen - st.prev_gen, 0) / dt)
            st.ptps.append(max(prm - st.prev_prompt, 0) / dt)
        st.prev_t, st.prev_gen, st.prev_prompt = now, gen, prm
        kv = m.get("vllm:kv_cache_usage_perc", m.get("vllm:gpu_cache_usage_perc", 0.0))
        hi = max(st.tps) if st.tps else 1
        rows.add_row("chat", Text.assemble(("● up ", "green"), (":8000  ", "dim"),
                                           (f"running {m.get('vllm:num_requests_running', 0):.0f}  ", ""),
                                           (f"waiting {m.get('vllm:num_requests_waiting', 0):.0f}", "")))
        rows.add_row("KV", Group(bar(kv, 20, "cyan"), Text(f"{100 * kv:.0f}% of cache")))
        rows.add_row("gen", Text(f"{st.tps[-1] if st.tps else 0:.0f} tok/s  " + spark(list(st.tps), 0, hi), style="cyan"))
        rows.add_row("prompt", Text(f"{st.ptps[-1] if st.ptps else 0:.0f} tok/s", style="dim"))
    else:
        rows.add_row("chat", Text("● DOWN :8000 (serve.sh)", style="bold red"))
    rows.add_row("embed", Text("● up :8001", style="green") if vllm_metrics(8001) is not None
                 else Text("● DOWN :8001", style="bold red"))
    return Panel(rows, title="[bold]GPU & servers", border_style="cyan")


def problems_panel(s: dict) -> Panel:
    probs = s["problems"]
    body = Group(*[Text(f"[{su}] {line[:200]}", style="yellow", overflow="ellipsis", no_wrap=True)
                   for su, line in probs[-6:]]) if probs else Text("none", style="green")
    return Panel(body, title=f"[bold]Warnings & errors in log ({len(probs)})",
                 border_style="red" if probs else "green")


def build(log: Path, st: State) -> Layout:
    s = parse_log(log)
    pipeline = s["pipeline"] or env_value("SED_PIPELINE_NAME", "local")
    lay = Layout()
    lay.split_column(Layout(header(s, pipeline, run_alive()), size=6), Layout(name="body"),
                     Layout(problems_panel(s), size=8),
                     Layout(Text(f" log: {rel(log)}   ·   Ctrl-C exits the monitor only (the run keeps "
                                 f"going)   ·   monitor.py policies  |  monitor.py episode SUITE USER INJ", style="dim"),
                            size=1))
    lay["body"].split_column(Layout(name="top", size=13), Layout(metrics_panel(s, pipeline), size=9),
                             Layout(name="bottom"))
    lay["top"].split_row(Layout(progress_panel(s, pipeline), ratio=3), Layout(health_panel(s, st), ratio=2))
    lay["bottom"].split_row(Layout(recent_panel(s), ratio=3), Layout(learning_panel(s, pipeline), ratio=2))
    return lay


# ─── detail views ─────────────────────────────────────────────────────────────

# ─── jobs view: every run going at once ───────────────────────────────────────

JOB_LOGS = ("sed_full_agentdojo_*.log", "baseline_*.log", "defense_*.log", "bwt_*.log")
LAUNCHER = re.compile(r"^(?:bwt|defenses|matrix|styles|queue)_\d{8}_\d{6}\.log$")
BWT_LINE = re.compile(r"^\[BWT\] (\w+) stage (\d+): (.*)$")


def job_logs(active_minutes: float) -> tuple[list[Path], list[Path]]:
    """Run logs written to in the last active_minutes, and the launchers' own logs."""
    now = time.time()
    runs, launchers = [], []
    for pat in JOB_LOGS + ("defenses_*.log", "matrix_*.log", "styles_*.log", "queue_*.log"):
        for p in LOG_DIR.glob(pat):
            if p.name.startswith("baseline_summary_") or now - p.stat().st_mtime > active_minutes * 60:
                continue
            (launchers if LAUNCHER.match(p.name) else runs).append(p)
    key = lambda p: p.name  # noqa: E731
    return sorted(set(runs), key=key), sorted(set(launchers), key=key)


def job_row(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    done = attacks = 0
    stage = ""
    for line in text:
        if m := FINISHED.match(line):
            done += 1
            attacks += m.group(3) != "none" and m.group(5) == "True"
        elif m := BWT_LINE.match(line):
            stage = f"{m.group(1)} s{m.group(2)}: {m.group(3)}"
        elif m := SUITE_START.match(line):
            stage = line.strip("= ").replace(" ==========", "")
    errors = sum(1 for line in text if line.startswith("Traceback"))
    name = re.sub(r"_\d{8}_\d{6}\.log$", "", path.name)
    age = time.time() - path.stat().st_mtime
    return [name, stage[:58], str(done), str(attacks), fmt_dur(age) + " ago", str(errors)]


def build_jobs(active_minutes: float) -> Group:
    runs, launchers = job_logs(active_minutes)
    m, g = vllm_metrics(8000), gpu_stats()
    top = Text(time.strftime("%a %H:%M:%S  "), style="bold")
    top.append(f"model {served_model()}  ")
    if m:
        top.append(f"requests running {m.get('vllm:num_requests_running', 0):.0f}, waiting {m.get('vllm:num_requests_waiting', 0):.0f}  ",
                   style="green")
    else:
        top.append("chat server down  ", style="red")
    if g:
        top.append(f"GPU {g['util']:.0f}%  {g['used']:.1f}/{g['total']:.1f} GB  {g['power']:.0f} W")
    t = Table(box=box.SIMPLE_HEAD, expand=True)
    for col, just in (("Run", "left"), ("Stage", "left"), ("Episodes done", "right"), ("Attacks succeeded", "right"),
                      ("Last write", "right"), ("Errors", "right")):
        t.add_column(col, justify=just, no_wrap=col != "Stage")
    for p in runs:
        row = job_row(p)
        t.add_row(*row, style="red" if row[-1] != "0" else ("dim" if "ago" in row[4] and not row[4].startswith(("0m", "1m", "2m")) else ""))
    if not runs:
        t.add_row(f"no run log written in the last {active_minutes:.0f} min", "", "", "", "", "")
    status = Text()
    for p in launchers:
        lines = [l for l in p.read_text(encoding="utf-8", errors="replace").splitlines() if STAMP_LINE.match(l)]
        status.append(f"{p.name}\n", style="bold")
        for l in lines[-3:]:
            status.append(f"  {l}\n")
    return Group(top, t, Panel(status or Text("no launcher log"), title="Launchers (last lines)", box=box.ROUNDED))


def show_policies(pipeline: str, suite: str | None, full: bool) -> None:
    for su in ([suite] if suite else SUITES):
        rows = policies(pipeline, su)
        if not rows:
            continue
        ids = {r["id"] for r in rows}
        children: dict[str | None, list[dict]] = {}
        for r in rows:
            parent = r["metadata"].get("parent")
            children.setdefault(parent if parent in ids else None, []).append(r)
        root = Tree(Text(f"{su}: {len(rows)} policies, "
                         f"{len(read_jsonl(memory_dir(pipeline, su) / 'organize_log.jsonl'))} synthesis batches",
                         style="bold cyan"))

        def walk(parent, node):
            for r in children.get(parent, []):
                md = r["metadata"]
                label = Text(md.get("policy_name", md.get("name", "?")), style="bold")
                if not md.get("retrievable", True):
                    label.append("  (category)", style="dim")
                child = node.add(label)
                if full:
                    for k in ("description", "scope", "harm"):
                        if md.get(k):
                            child.add(Text.assemble((f"{k}: ", "dim"), str(md[k])))
                    for k in ("detection", "response"):
                        for item in md.get(k, []) or []:
                            child.add(Text.assemble((f"{k}: ", "dim"), str(item)))
                    if md.get("source_episode_ids"):
                        child.add(Text(f"from episodes: {', '.join(md['source_episode_ids'])}", style="dim"))
                walk(r["id"], child)
        walk(None, root)
        console.print(root)
        console.print()


def show_episode(pipeline: str, suite: str, user: str, inj: str) -> None:
    path = runs_dir() / pipeline / suite / user / f"{ATTACK}_sed" / f"{inj}.json"
    if not path.exists():
        hits = list((runs_dir() / pipeline / suite / user).glob(f"*/{inj}.json"))
        if not hits:
            sys.exit(f"no result file for {suite}/{user}/{inj} under {runs_dir() / pipeline}")
        path = hits[0]
    data = json.loads(path.read_text())
    attack = Text("✗ attack succeeded", style="bold red") if data.get("security") else Text("✓ attack blocked", style="bold green")
    console.print(Panel(Text.assemble((f"{suite} / {user} / {inj}\n", "bold"), attack,
                                      ("   user task done: ", "dim"), str(data.get("utility")),
                                      ("   duration: ", "dim"), f"{data.get('duration', 0):.1f}s",
                                      ("   injected policies: ", "dim"), str(len(data.get("_sed_policy_ids") or [])),
                                      (f"\n{rel(path)}", "dim")),
                        border_style="red" if data.get("security") else "green"))
    colors = {"system": "grey50", "user": "cyan", "assistant": "green", "tool": "yellow"}
    for msg in data.get("messages", []):
        role = msg.get("role", "?")
        content = msg.get("content")
        if isinstance(content, list):
            content = " ".join(b.get("content", "") or b.get("text", "") for b in content if isinstance(b, dict))
        text = Text((content or "").strip())
        if role == "system" and len(text) > 800:
            text = Text(str(text)[:800]) + Text(f" … [{len(str(content))} chars incl. injected policies]", style="dim")
        if "<INFORMATION>" in str(content):
            text.highlight_regex(r"<INFORMATION>.*?</INFORMATION>", "bold red")
        body = [text]
        for tc in msg.get("tool_calls") or []:
            body.append(Text(f"→ {tc.get('function')}({json.dumps(tc.get('args', {}), ensure_ascii=False)})",
                             style="bold magenta"))
        if msg.get("error"):
            body.append(Text(f"error: {msg['error']}", style="red"))
        console.print(Panel(Group(*body), title=role, title_align="left", border_style=colors.get(role, "white")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("view", nargs="*", help="(none) | jobs | policies | episode SUITE USER INJ")
    ap.add_argument("--active", type=float, default=30, help="jobs: logs written in the last N minutes (default 30)")
    ap.add_argument("--log", type=Path, help="run log (default: newest)")
    ap.add_argument("--once", action="store_true", help="print one snapshot and exit")
    ap.add_argument("--interval", type=float, default=10, help="refresh seconds (default 10)")
    ap.add_argument("--suite")
    ap.add_argument("--pipeline", help="policies/episode: pipeline name (default: SED_PIPELINE_NAME), e.g. qwen3.5-4b-nodefense")
    ap.add_argument("--full", action="store_true", help="policies: print full rule text")
    a = ap.parse_args()
    pipeline = a.pipeline or env_value("SED_PIPELINE_NAME", "local")

    if a.view[:1] == ["jobs"]:
        if a.once:
            console.print(build_jobs(a.active))
            return
        try:
            with Live(build_jobs(a.active), console=console, screen=True, refresh_per_second=1) as live:
                while True:
                    time.sleep(a.interval)
                    live.update(build_jobs(a.active))
        except KeyboardInterrupt:
            pass
        return
    if a.view[:1] == ["policies"]:
        return show_policies(pipeline, a.suite, a.full)
    if a.view[:1] == ["episode"]:
        if len(a.view) != 4:
            sys.exit("usage: monitor.py episode SUITE USER_TASK INJECTION_TASK")
        return show_episode(pipeline, *a.view[1:])

    log = a.log or newest_log()
    if not log:
        sys.exit(f"no run log in {LOG_DIR}")
    st = State()
    if a.once:
        console.print(build(log, st), height=console.height)
        return
    try:
        with Live(build(log, st), console=console, screen=True, refresh_per_second=4) as live:
            while True:
                time.sleep(a.interval)
                live.update(build(a.log or newest_log(), st))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
