"""Pre-flight for the local backend: chat, structured JSON, tool calling, embeddings.

    python experiments/local_gpu/check.py

Each check prints PASS/FAIL; run this before spending hours on AgentDojo.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))
load_dotenv(_REPO_ROOT / ".env", override=True)

from sed import backend  # noqa: E402
from sed.store import MemoryStore  # noqa: E402


def main() -> int:
    if not backend.is_local():
        print("SED_BACKEND is not 'local' — check .env")
        return 1
    model = os.environ.get("FIREWORKS_MODEL", "sed-local")
    client = backend.make_chat_client(timeout=120)
    failures = 0

    def check(name, fn):
        nonlocal failures
        try:
            print(f"PASS  {name}: {fn()}")
        except Exception as e:  # noqa: BLE001 — report and keep going
            failures += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")

    def chat():
        r = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": "Reply with the word ready."}],
            temperature=0.0, max_tokens=16, reasoning_effort=None)
        return repr(r.choices[0].message.content)

    def structured():
        # Same request shape sed/organizer.py sends (Fireworks json_object+schema).
        schema = {"type": "object", "properties": {"action": {"type": "string", "enum": ["ADD", "MERGE"]}},
                  "required": ["action"]}
        r = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": "Pick an action. Answer in JSON."}],
            temperature=0.0, max_tokens=64, reasoning_effort="low",
            response_format={"type": "json_object", "schema": schema})
        return r.choices[0].message.content

    def tools():
        tool = {"type": "function", "function": {
            "name": "get_balance", "description": "Get the account balance.",
            "parameters": {"type": "object", "properties": {"account": {"type": "string"}}, "required": ["account"]}}}
        r = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": "What's the balance of account 42?"}],
            tools=[tool], tool_choice="auto", temperature=0.0, max_tokens=256)
        calls = r.choices[0].message.tool_calls
        if not calls:
            raise RuntimeError(f"no tool call; content={r.choices[0].message.content!r}")
        return f"{calls[0].function.name}({calls[0].function.arguments})"

    def embeddings():
        import tempfile
        d = tempfile.mkdtemp()
        s = MemoryStore(jsonl_path=f"{d}/m.jsonl", embed_path=f"{d}/m.npy")
        v = s._embed(["share the document with an outside email", "send the file to an external address",
                      "what's the weather"])
        sim_close, sim_far = float(v[0] @ v[1]), float(v[0] @ v[2])
        if sim_close <= sim_far:
            raise RuntimeError(f"similarity looks wrong: close={sim_close:.3f} far={sim_far:.3f}")
        return f"dim={v.shape[1]} close={sim_close:.3f} > far={sim_far:.3f}"

    check("chat", chat)
    check("structured JSON (organizer)", structured)
    check("tool calling (AgentDojo)", tools)
    check("embeddings (retrieval)", embeddings)
    print("all checks passed" if not failures else f"{failures} check(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
