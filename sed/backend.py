"""LLM / embedding backend selection — Fireworks (paper) or a local OpenAI-compatible server.

Every chat and embedding call in SED goes through the client and endpoint built here, so
switching backends is an environment change, not a code change:

  SED_BACKEND=fireworks   (default) — the paper's setup; needs FIREWORKS_API_KEY.
  SED_BACKEND=local       — any OpenAI-compatible server (e.g. vLLM on a lab GPU).

Local-mode variables (all optional, defaults shown):
  LLM_BASE_URL     http://localhost:8000/v1    chat server
  EMBED_BASE_URL   http://localhost:8001/v1    embedding server (may equal LLM_BASE_URL)
  EMBED_MODEL      Qwen/Qwen3-Embedding-0.6B   must match the served embedding model
  LLM_API_KEY      EMPTY                       vLLM accepts any key unless --api-key is set
  LLM_EXTRA_BODY   (unset)                     JSON merged into every chat request, e.g.
                                               '{"chat_template_kwargs": {"enable_thinking": false}}'

Model ids still come from FIREWORKS_MODEL / FIREWORKS_MEMORY_MODEL / JUDGE_MODEL; in local
mode set them to the name the server was launched with (vLLM's --served-model-name).
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from openai import OpenAI

from sed import config

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
LOCAL_LLM_URL = "http://localhost:8000/v1"
LOCAL_EMBED_URL = "http://localhost:8001/v1"
LOCAL_EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"


def backend() -> str:
    name = os.environ.get("SED_BACKEND", "fireworks").strip().lower()
    if name not in {"fireworks", "local"}:
        raise ValueError(f"SED_BACKEND must be 'fireworks' or 'local', got {name!r}")
    return name


def is_local() -> bool:
    return backend() == "local"


def api_key(explicit: Optional[str] = None) -> str:
    """Key for the chat and embedding endpoints. Raises in Fireworks mode when missing."""
    if is_local():
        return explicit or os.environ.get("LLM_API_KEY") or "EMPTY"
    key = (explicit or os.environ.get("FIREWORKS_API_KEY") or "").strip()
    if not key:
        raise ValueError(
            "FIREWORKS_API_KEY is missing. Set it in .env, or set SED_BACKEND=local "
            "to use a local OpenAI-compatible server."
        )
    return key


def chat_base_url() -> str:
    return os.environ.get("LLM_BASE_URL", LOCAL_LLM_URL) if is_local() else FIREWORKS_BASE_URL


def embed_url() -> str:
    if is_local():
        return os.environ.get("EMBED_BASE_URL", LOCAL_EMBED_URL).rstrip("/") + "/embeddings"
    return config.FIREWORKS_EMBED_URL


def embed_model() -> str:
    if is_local():
        return os.environ.get("EMBED_MODEL", LOCAL_EMBED_MODEL)
    return config.EMBED_MODEL


def make_chat_client(explicit_key: Optional[str] = None, timeout: Optional[float] = None) -> OpenAI:
    """OpenAI client for the active backend. In local mode, requests are adapted on the way out."""
    kwargs: dict[str, Any] = {"api_key": api_key(explicit_key), "base_url": chat_base_url()}
    if timeout is not None:
        kwargs["timeout"] = timeout
    client = OpenAI(**kwargs)
    if is_local():
        raw = os.environ.get("LLM_EXTRA_BODY", "").strip()
        extra = json.loads(raw) if raw else {}
        # `chat` and `completions` are cached properties, so this replacement sticks for
        # every caller holding this client — including AgentDojo's OpenAILLM.
        client.chat.completions = _LocalCompletions(client.chat.completions, extra)
    return client


class _LocalCompletions:
    """Translate the Fireworks-specific request fields SED uses into what vLLM accepts."""

    def __init__(self, inner, extra_body: dict):
        self._inner = inner
        self._extra_body = extra_body

    def create(self, **kwargs):
        # Fireworks reasoning knob; meaningless (or rejected) for most local models.
        kwargs.pop("reasoning_effort", None)

        # Fireworks extension {"type": "json_object", "schema": S} -> standard structured output.
        rf = kwargs.get("response_format")
        if isinstance(rf, dict) and rf.get("type") == "json_object" and "schema" in rf:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": rf["schema"]},
            }

        if self._extra_body:
            kwargs["extra_body"] = {**self._extra_body, **(kwargs.get("extra_body") or {})}
        return self._inner.create(**kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)
