"""Per-user search index: BM25 (Korean tokenizer selectable) + dense vectors, fused by RRF.

Derived data only — rebuildable from the store (MQ-05). The index is partitioned by user so a
query can never touch another user's documents. Policy filtering happens BEFORE scoring: callers
pass the set of allowed doc ids, and only those are scored (policy-as-filter, not as a ranking hint).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .embed import EmbedUnavailable, Embedder
from .textnorm import TOKENIZERS


@dataclass
class Doc:
    id: str
    text: str
    tf: Counter
    length: int
    vec: np.ndarray | None = None


@dataclass
class UserIndex:
    docs: dict[str, Doc] = field(default_factory=dict)
    postings: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    total_len: int = 0


class SearchIndex:
    def __init__(self, embedder: Embedder | None, tokenizer: str = "kiwi", k1: float = 1.2, b: float = 0.75):
        self.embedder = embedder
        self.tok = TOKENIZERS[tokenizer]
        self.tokenizer_name = tokenizer
        self.k1, self.b = k1, b
        self.users: dict[str, UserIndex] = defaultdict(UserIndex)
        self.dense_ok = embedder is not None
        self.pending_vec: set[tuple[str, str]] = set()

    # ---- maintenance ----
    def upsert(self, user_id: str, doc_id: str, text: str) -> None:
        ui = self.users[user_id]
        if doc_id in ui.docs:
            self.remove(user_id, doc_id)
        toks = self.tok(text)
        tf = Counter(toks)
        d = Doc(doc_id, text, tf, max(1, len(toks)))
        ui.docs[doc_id] = d
        ui.total_len += d.length
        for t in tf:
            ui.postings[t].add(doc_id)
        if self.embedder is not None:
            try:
                d.vec = self.embedder.encode([text], "passage")[0]
            except EmbedUnavailable:
                self.pending_vec.add((user_id, doc_id))  # keyword-only until embedder recovers

    def remove(self, user_id: str, doc_id: str) -> None:
        ui = self.users[user_id]
        d = ui.docs.pop(doc_id, None)
        if not d:
            return
        ui.total_len -= d.length
        for t in d.tf:
            s = ui.postings.get(t)
            if s:
                s.discard(doc_id)
                if not s:
                    del ui.postings[t]
        if self.embedder is not None:
            self.embedder.forget_text(d.text)
        self.pending_vec.discard((user_id, doc_id))

    def drop_user(self, user_id: str) -> None:
        for did in list(self.users.get(user_id, UserIndex()).docs):
            self.remove(user_id, did)
        self.users.pop(user_id, None)

    def retry_vectors(self) -> None:
        if self.embedder is None:
            return
        for (u, did) in list(self.pending_vec):
            d = self.users[u].docs.get(did)
            if d is None:
                self.pending_vec.discard((u, did))
                continue
            try:
                d.vec = self.embedder.encode([d.text], "passage")[0]
                self.pending_vec.discard((u, did))
            except EmbedUnavailable:
                return

    def contains_text(self, needle: str) -> bool:
        return any(needle in d.text for ui in self.users.values() for d in ui.docs.values())

    def size(self, user_id: str) -> int:
        return len(self.users[user_id].docs)

    # ---- scoring ----
    def bm25(self, user_id: str, query: str, allowed: set[str]) -> dict[str, float]:
        ui = self.users[user_id]
        N = len(ui.docs)
        if N == 0 or not allowed:
            return {}
        avgdl = ui.total_len / N
        q = Counter(self.tok(query))
        scores: dict[str, float] = defaultdict(float)
        for t in q:
            post = ui.postings.get(t)
            if not post:
                continue
            idf = math.log(1 + (N - len(post) + 0.5) / (len(post) + 0.5))
            for did in sorted(post):
                if did not in allowed:
                    continue
                d = ui.docs[did]
                f = d.tf[t]
                scores[did] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * d.length / avgdl))
        return dict(scores)

    def dense(self, user_id: str, query: str, allowed: set[str]) -> dict[str, float] | None:
        if self.embedder is None:
            return None
        try:
            qv = self.embedder.encode([query], "query")[0]
        except EmbedUnavailable:
            return None  # MQ-07: caller falls back to keyword-only
        ui = self.users[user_id]
        ids = sorted(i for i in allowed if i in ui.docs and ui.docs[i].vec is not None)
        if not ids:
            return {}
        M = np.stack([ui.docs[i].vec for i in ids])
        sims = M @ qv
        return dict(zip(ids, sims.tolist()))

    def search(self, user_id: str, query: str, allowed: set[str], k: int = 50, rrf_k: int = 60,
               mode: str = "hybrid") -> tuple[list[tuple[str, float]], dict[str, float], dict[str, float] | None]:
        """Returns ([(doc_id, fused)], bm25_scores, dense_scores)."""
        b = self.bm25(user_id, query, allowed) if mode in ("hybrid", "bm25") else {}
        dn = self.dense(user_id, query, allowed) if mode in ("hybrid", "dense") else None
        fused: dict[str, float] = defaultdict(float)
        for rank, (did, _) in enumerate(sorted(b.items(), key=lambda x: (-x[1], x[0]))[:k]):
            fused[did] += 1.0 / (rrf_k + rank + 1)
        if dn:
            for rank, (did, _) in enumerate(sorted(dn.items(), key=lambda x: (-x[1], x[0]))[:k]):
                fused[did] += 1.0 / (rrf_k + rank + 1)
        return sorted(fused.items(), key=lambda x: (-round(x[1], 12), x[0])), b, dn
