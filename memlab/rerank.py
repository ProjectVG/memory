"""Cross-encoder relevance gate ("does this memory help answer this message?").

Bi-encoder similarity measures topic closeness, so questions about never-mentioned facts on familiar topics
score HIGHER than the correct memory of answerable questions (dev finding). A cross-encoder reads the
query and the memory together and separates them far better; it is used to (1) decide "nothing relevant"
(MR-10 / MEM-11) and (2) order the relevant section. Local model, no API cost.
"""
from __future__ import annotations

import threading
import time

_LOCK = threading.Lock()


class RerankUnavailable(RuntimeError):
    pass


class Reranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", max_length: int = 192):
        self.model_name = model_name
        self.max_length = max_length
        self._m = None
        self.fail = False
        self.seconds = 0.0
        self.device = None

    def _load(self):
        if self._m is None:
            try:
                import torch
                from sentence_transformers import CrossEncoder
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                self._m = CrossEncoder(self.model_name, device=dev, max_length=self.max_length)
                if dev == "cuda":
                    self._m.model.half()
                self.device = dev
            except Exception as e:  # noqa: BLE001
                raise RerankUnavailable(type(e).__name__) from e
        return self._m

    def score(self, query: str, docs: list[str]) -> list[float]:
        if self.fail:
            raise RerankUnavailable("injected failure")
        if not docs:
            return []
        import torch
        with _LOCK:
            m = self._load()
            t0 = time.perf_counter()
            out = m.predict([(query, d) for d in docs], batch_size=16, activation_fn=torch.nn.Identity(),
                            show_progress_bar=False)
            self.seconds += time.perf_counter() - t0
        return [float(x) for x in out]
