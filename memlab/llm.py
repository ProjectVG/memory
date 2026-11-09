"""LLM access with a content-addressed cache, cost accounting and a hard budget guard.

- Cache key = sha256(model, prompt_version, request JSON). Cached responses are replayed
  without calling the API, so experiments are reproducible and re-runs cost nothing.
- Each cache entry records which message IDs its input contained, so a hard delete can purge
  every cached response derived from a deleted message (ML-04).
- Cost is computed from the API's reported token usage and appended to a ledger. When the
  ledger total would exceed MEMLAB_BUDGET_USD (default 30) the call is refused (BudgetExceeded).
- Nothing about message content is written to logs (NFR-07 / MQ-06).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("memlab.llm")

# USD per 1M tokens (developers.openai.com/api/docs/pricing, checked 2026-11-10)
PRICES = {
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5.4-nano": (0.20, 0.02, 1.25),
    "gpt-5-mini": (0.25, 0.025, 2.00),
    "gpt-5-nano": (0.05, 0.005, 0.40),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "text-embedding-3-small": (0.02, 0.02, 0.0),
}


class BudgetExceeded(RuntimeError):
    pass


class LLMUnavailable(RuntimeError):
    pass


def cost_usd(model: str, usage: dict) -> float:
    pin, pcached, pout = PRICES.get(model, (1.0, 0.1, 5.0))
    inp = usage.get("prompt_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    out = usage.get("completion_tokens", 0)
    return ((inp - cached) * pin + cached * pcached + out * pout) / 1_000_000


@dataclass
class Ledger:
    path: Path
    budget: float
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def total(self) -> float:
        if not self.path.exists():
            return 0.0
        tot = 0.0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                tot += json.loads(line)["usd"]
        return tot

    def check(self, est: float = 0.0) -> None:
        if self.total() + est > self.budget:
            raise BudgetExceeded(f"budget {self.budget:.2f} USD would be exceeded (spent {self.total():.4f})")

    def add(self, model: str, purpose: str, usage: dict, usd: float) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            rec = {"ts": time.time(), "model": model, "purpose": purpose, "usd": usd,
                   "in": usage.get("prompt_tokens", 0), "out": usage.get("completion_tokens", 0)}
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")


class LLMCache:
    """JSONL cache; one file per (purpose). Loaded fully into memory."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, dict] = {}
        self._lock = threading.Lock()
        for f in sorted(self.root.glob("*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._data[rec["key"]] = rec

    def get(self, key: str) -> dict | None:
        return self._data.get(key)

    def put(self, rec: dict, purpose: str) -> None:
        with self._lock:
            self._data[rec["key"]] = rec
            with (self.root / f"{purpose}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def purge_messages(self, message_ids: set[str]) -> int:
        """Remove every cached entry whose input contained one of message_ids. Rewrites files."""
        with self._lock:
            doomed = {k for k, r in self._data.items() if set(r.get("message_ids", [])) & message_ids}
            if not doomed:
                return 0
            for k in doomed:
                del self._data[k]
            for f in sorted(self.root.glob("*.jsonl")):
                keep = []
                for line in f.read_text(encoding="utf-8").splitlines():
                    if line.strip() and json.loads(line)["key"] not in doomed:
                        keep.append(line)
                f.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
            return len(doomed)


@dataclass
class CallStats:
    calls: int = 0
    cache_hits: int = 0
    usd: float = 0.0
    in_tokens: int = 0
    out_tokens: int = 0
    seconds: float = 0.0


class LLM:
    """Structured-output chat call (OpenAI). Tests use FakeLLM instead."""

    def __init__(self, model: str = "gpt-5.4-mini", cache_dir: str | Path = "cache/llm",
                 ledger_path: str | Path = "results/cost_ledger.jsonl", budget: float | None = None,
                 offline: bool = False, reasoning_effort: str | None = "none"):
        self.model = model
        self.cache = LLMCache(Path(cache_dir))
        b = budget if budget is not None else float(os.environ.get("MEMLAB_BUDGET_USD", "30"))
        self.ledger = Ledger(Path(ledger_path), b)
        self.offline = offline or os.environ.get("MEMLAB_OFFLINE") == "1"
        self.reasoning_effort = reasoning_effort
        self.stats: dict[str, CallStats] = {}
        self._client = None
        self.fail_next = 0  # failure injection for tests/experiments

    def _client_get(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(timeout=90, max_retries=2)
        return self._client

    @staticmethod
    def key(model: str, prompt_version: str, payload: dict) -> str:
        blob = json.dumps({"m": model, "v": prompt_version, "p": payload}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def call_json(self, *, purpose: str, prompt_version: str, system: str, payload: dict,
                  schema: dict, message_ids: list[str]) -> dict:
        st = self.stats.setdefault(purpose, CallStats())
        k = self.key(self.model, prompt_version, {"system": system, "payload": payload, "schema": schema})
        hit = self.cache.get(k)
        if hit is not None:
            st.cache_hits += 1
            return hit["response"]
        if self.fail_next > 0:
            self.fail_next -= 1
            raise LLMUnavailable("injected failure")
        if self.offline:
            raise LLMUnavailable("offline mode and no cached response")
        self.ledger.check(est=0.02)
        t0 = time.perf_counter()
        kwargs = dict(
            model=self.model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            response_format={"type": "json_schema", "json_schema": {"name": purpose, "schema": schema, "strict": True}},
        )
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        try:
            resp = self._client_get().chat.completions.create(**kwargs)
        except Exception as e:  # noqa: BLE001
            log.warning("llm call failed purpose=%s err=%s", purpose, type(e).__name__)
            raise LLMUnavailable(type(e).__name__) from e
        dt = time.perf_counter() - t0
        usage = resp.usage.model_dump() if resp.usage else {}
        usd = cost_usd(self.model, usage)
        self.ledger.add(self.model, purpose, usage, usd)
        out = json.loads(resp.choices[0].message.content)
        st.calls += 1
        st.usd += usd
        st.in_tokens += usage.get("prompt_tokens", 0)
        st.out_tokens += usage.get("completion_tokens", 0)
        st.seconds += dt
        self.cache.put({"key": k, "model": self.model, "v": prompt_version, "purpose": purpose,
                        "message_ids": message_ids, "response": out, "usage": usage, "seconds": dt}, purpose)
        log.info("llm call purpose=%s in=%d out=%d usd=%.5f sec=%.2f", purpose,
                 usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), usd, dt)
        return out


class FakeLLM:
    """Deterministic stand-in for tests: a handler maps (purpose, payload) -> response dict."""

    def __init__(self, handler):
        self.handler = handler
        self.stats: dict[str, CallStats] = {}
        self.fail_next = 0
        self.cache = None
        self.model = "fake"

    def call_json(self, *, purpose, prompt_version, system, payload, schema, message_ids):
        st = self.stats.setdefault(purpose, CallStats())
        if self.fail_next > 0:
            self.fail_next -= 1
            raise LLMUnavailable("injected failure")
        st.calls += 1
        return self.handler(purpose, payload)
