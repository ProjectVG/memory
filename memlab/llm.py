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
    # Gemini: free tier when available; ledger records a conservative paid-tier estimate (upper bound)
    "gemini-3.1-flash-lite": (0.25, 0.025, 1.50),
    "gemini-3.5-flash-lite": (0.25, 0.025, 1.50),
}

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Cheapest-first provider mix (cost minimisation). Keys come from env vars only.
DEFAULT_PROVIDERS = [
    {"model": "gemini-3.1-flash-lite", "base_url": GEMINI_BASE, "key_env": "GEMINI_API_KEY", "effort": None, "primary": True},
    {"model": "gemini-3.5-flash-lite", "base_url": GEMINI_BASE, "key_env": "GEMINI_API_KEY", "effort": None, "primary": True},
    {"model": "gpt-5.4-nano", "base_url": None, "key_env": "OPENAI_API_KEY", "effort": "none", "primary": False},
]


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
        """Sum over every ledger file in the folder (parallel processes write separate files)."""
        tot = 0.0
        for f in sorted(self.path.parent.glob("cost_ledger*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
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
        # read this dir plus sibling cache dirs (read-only), so a parallel run's responses can be replayed later
        dirs = [self.root] + sorted(d for d in self.root.parent.glob("llm*") if d.is_dir() and d != self.root
                                    and "archive" not in d.name)
        for dd in dirs:
            for f in sorted(dd.glob("*.jsonl")):
                for line in f.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        self._data.setdefault(rec["key"], rec)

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
    """Structured-output chat call routed over several providers (OpenAI-compatible endpoints).

    - Each request is assigned deterministically (hash of its cache key) to one of the primary providers,
      so different systems see the same model mix; on any failure (rate limit, schema error, outage) the
      next provider is tried (NFR-08 / NFR-15).
    - The cache key does not include the model, so cached responses replay whichever provider produced them.
    """

    def __init__(self, model: str = "mix-v1", cache_dir: str | Path = "cache/llm",
                 ledger_path: str | Path = "results/cost_ledger.jsonl", budget: float | None = None,
                 offline: bool = False, providers: list[dict] | None = None):
        self.model = model
        self.providers = [p for p in (providers or DEFAULT_PROVIDERS) if os.environ.get(p["key_env"])]
        only = os.environ.get("MEMLAB_PROVIDERS")  # e.g. "gpt-5.4-nano" to skip rate-limited free tiers
        if only:
            keep = {x.strip() for x in only.split(",")}
            self.providers = [dict(p, primary=True) for p in self.providers if p["model"] in keep]
        self.cache = LLMCache(Path(cache_dir))
        b = budget if budget is not None else float(os.environ.get("MEMLAB_BUDGET_USD", "30"))
        self.ledger = Ledger(Path(ledger_path), b)
        self.offline = offline or os.environ.get("MEMLAB_OFFLINE") == "1"
        self.stats: dict[str, CallStats] = {}
        self.by_model: dict[str, int] = {}
        self._clients: dict[str, object] = {}
        self._cool: dict[str, float] = {}
        self.fail_next = 0

    def _client(self, p: dict):
        k = p["model"]
        if k not in self._clients:
            from openai import OpenAI
            self._clients[k] = OpenAI(api_key=os.environ[p["key_env"]], base_url=p["base_url"], timeout=90, max_retries=1)
        return self._clients[k]

    @staticmethod
    def key(model: str, prompt_version: str, payload: dict) -> str:
        blob = json.dumps({"m": model, "v": prompt_version, "p": payload}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _order(self, k: str) -> list[dict]:
        prim = [p for p in self.providers if p.get("primary")]
        rest = [p for p in self.providers if not p.get("primary")]
        if prim:
            i = int(k[:8], 16) % len(prim)
            prim = prim[i:] + prim[:i]
        now = time.time()
        order = prim + rest
        return [p for p in order if self._cool.get(p["model"], 0) <= now] + [p for p in order if self._cool.get(p["model"], 0) > now]

    def call_json(self, *, purpose: str, prompt_version: str, system: str, payload: dict,
                  schema: dict, message_ids: list[str], key_payload: dict | None = None) -> dict:
        st = self.stats.setdefault(purpose, CallStats())
        k = self.key(self.model, prompt_version, {"system": system, "payload": key_payload if key_payload is not None
                                                  else payload, "schema": schema})
        hit = self.cache.get(k)
        if hit is not None:
            st.cache_hits += 1
            return hit["response"]
        if self.fail_next > 0:
            self.fail_next -= 1
            raise LLMUnavailable("injected failure")
        if self.offline or not self.providers:
            raise LLMUnavailable("offline mode and no cached response")
        self.ledger.check(est=0.01)
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        last = None
        for p in self._order(k):
            kwargs = dict(model=p["model"], messages=msgs, response_format={
                "type": "json_schema", "json_schema": {"name": purpose, "schema": schema, "strict": True}})
            if p.get("effort"):
                kwargs["reasoning_effort"] = p["effort"]
            t0 = time.perf_counter()
            try:
                resp = self._client(p).chat.completions.create(**kwargs)
                out = json.loads(resp.choices[0].message.content)
            except Exception as e:  # noqa: BLE001
                last = e
                name = type(e).__name__
                if "RateLimit" in name:
                    self._cool[p["model"]] = time.time() + 20
                log.warning("llm call failed purpose=%s model=%s err=%s", purpose, p["model"], name)
                continue
            dt = time.perf_counter() - t0
            usage = resp.usage.model_dump() if resp.usage else {}
            usd = cost_usd(p["model"], usage)
            self.ledger.add(p["model"], purpose, usage, usd)
            st.calls += 1
            st.usd += usd
            st.in_tokens += usage.get("prompt_tokens", 0)
            st.out_tokens += usage.get("completion_tokens", 0)
            st.seconds += dt
            self.by_model[p["model"]] = self.by_model.get(p["model"], 0) + 1
            self.cache.put({"key": k, "model": p["model"], "v": prompt_version, "purpose": purpose,
                            "message_ids": message_ids, "response": out, "usage": usage, "seconds": dt}, purpose)
            log.info("llm call purpose=%s model=%s in=%d out=%d usd=%.5f sec=%.2f", purpose, p["model"],
                     usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), usd, dt)
            return out
        raise LLMUnavailable(type(last).__name__ if last else "no provider")


class FakeLLM:
    """Deterministic stand-in for tests: a handler maps (purpose, payload) -> response dict."""

    def __init__(self, handler):
        self.handler = handler
        self.stats: dict[str, CallStats] = {}
        self.fail_next = 0
        self.cache = None
        self.model = "fake"

    def call_json(self, *, purpose, prompt_version, system, payload, schema, message_ids, key_payload=None):
        st = self.stats.setdefault(purpose, CallStats())
        if self.fail_next > 0:
            self.fail_next -= 1
            raise LLMUnavailable("injected failure")
        st.calls += 1
        return self.handler(purpose, payload)
