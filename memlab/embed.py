"""Embedding backends (semantic search). All return L2-normalized float32 vectors.

- "bge-m3":  BAAI/bge-m3 via sentence-transformers (local, GPU if available). Default.
- "e5":      intfloat/multilingual-e5-base (local) with query:/passage: prefixes.
- "openai":  text-embedding-3-small (paid; cost goes to the same ledger as the LLM).
- "hash":    deterministic hashed bag of Korean tokens (no model; tests and failure fallback).

Embeddings are derived data: cached by sha256(model, role, text) in memory, purgeable on delete.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from .textnorm import tokens_char2


class EmbedUnavailable(RuntimeError):
    pass


class Embedder:
    name = "base"
    dim = 0

    def __init__(self):
        self._cache: dict[str, np.ndarray] = {}
        self.fail = False  # failure injection (MQ-07)
        self.seconds = 0.0
        self.calls = 0

    def _key(self, text: str, role: str) -> str:
        return hashlib.sha256(f"{self.name}|{role}|{text}".encode("utf-8")).hexdigest()

    def encode(self, texts: list[str], role: str = "passage") -> np.ndarray:
        if self.fail:
            raise EmbedUnavailable("injected failure")
        keys = [self._key(t, role) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._cache]
        if missing:
            t0 = time.perf_counter()
            vecs = self._encode([texts[i] for i in missing], role)
            self.seconds += time.perf_counter() - t0
            self.calls += 1
            for i, v in zip(missing, vecs):
                self._cache[keys[i]] = v.astype(np.float32)
        return np.stack([self._cache[k] for k in keys]) if keys else np.zeros((0, self.dim), np.float32)

    def forget_text(self, text: str) -> None:
        for role in ("passage", "query"):
            self._cache.pop(self._key(text, role), None)

    def cache_texts_contain(self, needle: str) -> bool:  # embeddings hold no plaintext
        return False

    def _encode(self, texts: list[str], role: str) -> np.ndarray:
        raise NotImplementedError


class HashEmbedder(Embedder):
    name = "hash"
    dim = 512

    def _encode(self, texts, role):
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            for tok in tokens_char2(t):
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
        return out


class STEmbedder(Embedder):
    def __init__(self, model_name: str, name: str, prefix: dict | None = None):
        super().__init__()
        self.model_name = model_name
        self.name = name
        self.prefix = prefix or {}
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                import torch
                from sentence_transformers import SentenceTransformer
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                self._model = SentenceTransformer(self.model_name, device=dev)
                if dev == "cuda":
                    self._model.half()
                self.dim = self._model.get_sentence_embedding_dimension()
            except Exception as e:  # noqa: BLE001
                raise EmbedUnavailable(type(e).__name__) from e
        return self._model

    def _encode(self, texts, role):
        m = self._load()
        p = self.prefix.get(role, "")
        v = m.encode([p + t for t in texts], batch_size=64, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=False)
        return v.astype(np.float32)


class OpenAIEmbedder(Embedder):
    name = "openai-3-small"
    dim = 1536

    def __init__(self, ledger=None):
        super().__init__()
        self.ledger = ledger
        self._client = None

    def _encode(self, texts, role):
        from openai import OpenAI
        from .llm import cost_usd
        if self._client is None:
            self._client = OpenAI(timeout=60, max_retries=2)
        if self.ledger:
            self.ledger.check(0.01)
        r = self._client.embeddings.create(model="text-embedding-3-small", input=texts)
        if self.ledger:
            u = {"prompt_tokens": r.usage.prompt_tokens, "completion_tokens": 0}
            self.ledger.add("text-embedding-3-small", "embed", u, cost_usd("text-embedding-3-small", u))
        v = np.array([d.embedding for d in r.data], np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class DiskCachedEmbedder(Embedder):
    """Wraps an embedder with a persistent vector cache (vectors only; no text stored)."""

    def __init__(self, inner: Embedder, path: str | Path):
        super().__init__()
        self.inner = inner
        self.name = inner.name
        self.path = Path(path)
        self._disk: dict[str, np.ndarray] = {}
        if self.path.exists():
            d = np.load(self.path, allow_pickle=False)
            keys = json.loads(str(d["keys"]))
            for k, v in zip(keys, d["vecs"]):
                self._disk[k] = v
        self._dirty = False

    @property
    def dim(self):  # type: ignore[override]
        return self.inner.dim

    def encode(self, texts, role="passage"):
        if self.fail or self.inner.fail:
            raise EmbedUnavailable("injected failure")
        keys = [self.inner._key(t, role) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._disk]
        if missing:
            vecs = self.inner.encode([texts[i] for i in missing], role)
            for i, v in zip(missing, vecs):
                self._disk[keys[i]] = v
            self._dirty = True
        return np.stack([self._disk[k] for k in keys]) if keys else np.zeros((0, self.dim), np.float32)

    def forget_text(self, text):
        for role in ("passage", "query"):
            if self._disk.pop(self.inner._key(text, role), None) is not None:
                self._dirty = True
        self.inner.forget_text(text)

    def save(self):
        if not self._dirty:
            return
        keys = list(self._disk)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, keys=json.dumps(keys), vecs=np.stack([self._disk[k] for k in keys]) if keys
                 else np.zeros((0, 1), np.float32))
        self._dirty = False


def make_embedder(name: str, cache_dir: str | Path | None = None, ledger=None) -> Embedder:
    if name == "hash":
        e: Embedder = HashEmbedder()
    elif name == "bge-m3":
        e = STEmbedder("BAAI/bge-m3", "bge-m3")
    elif name == "e5":
        e = STEmbedder("intfloat/multilingual-e5-base", "e5-base", {"query": "query: ", "passage": "passage: "})
    elif name == "openai":
        e = OpenAIEmbedder(ledger)
    else:
        raise ValueError(name)
    if cache_dir and name != "hash":
        return DiskCachedEmbedder(e, Path(cache_dir) / f"emb_{e.name}.npz")
    return e
