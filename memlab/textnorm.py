"""Korean text utilities: normalization, tokenization for keyword search, fingerprints.

Three tokenizers are offered so the keyword-search choice can be compared:
- "kiwi":    morphological analysis (content morphemes, lemma form)
- "char3":   character trigrams over whitespace-joined text (FTS5-trigram style)
- "char2":   word tokens + hangul character bigrams (RAG repo's server baseline)
"""
from __future__ import annotations

import hashlib
import hmac
import re
import threading
import unicodedata
from functools import lru_cache

_WS = re.compile(r"\s+")
_KIWI = None
_KLOCK = threading.Lock()
CONTENT_TAGS = {"NNG", "NNP", "NNB", "NR", "NP", "VV", "VA", "XR", "SL", "SN", "SH", "MAG"}
# Tags kept for fingerprints (exclude very generic ones)
FP_TAGS = {"NNG", "NNP", "VV", "VA", "XR", "SL", "SN", "SH"}
STOP_LEMMAS = {"사용자", "캐릭터", "하", "있", "없", "되", "이", "그", "저", "것", "수", "나", "너", "좀", "진짜", "너무", "그냥", "막", "완전", "ㅋㅋ", "ㅎㅎ"}


def norm(s: str) -> str:
    """NFC + collapse whitespace + strip. Used for quote verification."""
    return _WS.sub(" ", unicodedata.normalize("NFC", s)).strip()


def loose(s: str) -> str:
    """Normalization for quote matching: drop whitespace and common punctuation variance."""
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"[\s~!?.,…·'\"“”‘’()\[\]{}\-–—:;]+", "", s)
    return s.lower()


def quote_in(quote: str, text: str) -> tuple[int, int] | None:
    """Return (start, end) of quote inside text if quote occurs verbatim (whitespace-insensitive).

    Exact match first; then a loose match that ignores whitespace/punctuation differences.
    Returns None when the quote is not grounded in the text.
    """
    q = norm(quote)
    if len(loose(q)) < 2:
        return None
    t = text
    i = t.find(q)
    if i >= 0:
        return i, i + len(q)
    tn = norm(t)
    i = tn.find(q)
    if i >= 0:
        # map approximately (positions in normalized text); good enough for span display
        return i, i + len(q)
    lq, lt = loose(q), loose(t)
    i = lt.find(lq)
    if i >= 0:
        # find span in original by walking characters
        mapping = [k for k, ch in enumerate(unicodedata.normalize("NFC", t)) if loose(ch)]
        if i + len(lq) - 1 < len(mapping):
            return mapping[i], mapping[i + len(lq) - 1] + 1
    return None


def kiwi():
    global _KIWI
    if _KIWI is None:
        from kiwipiepy import Kiwi
        _KIWI = Kiwi()
    return _KIWI


@lru_cache(maxsize=200_000)
def _kiwi_tokens(text: str) -> tuple[str, ...]:
    out = []
    with _KLOCK:
        toks = kiwi().tokenize(text)
    for t in toks:
        if t.tag in CONTENT_TAGS:
            form = t.form.lower()
            if t.tag in ("VV", "VA"):
                form = form + "다"  # lemma marker so 먹/먹다 align
            out.append(form)
    return tuple(out)


def tokens_kiwi(text: str) -> list[str]:
    return list(_kiwi_tokens(norm(text)))


def tokens_char3(text: str) -> list[str]:
    s = loose(text)
    if len(s) < 3:
        return [s] if s else []
    return [s[i:i + 3] for i in range(len(s) - 2)]


_HANGUL = re.compile(r"[가-힣]")


def tokens_char2(text: str) -> list[str]:
    words = re.findall(r"[\w]+", norm(text).lower())
    out = list(words)
    for w in words:
        if _HANGUL.search(w) and len(w) >= 2:
            out.extend(w[i:i + 2] for i in range(len(w) - 1))
    return out


TOKENIZERS = {"kiwi": tokens_kiwi, "char3": tokens_char3, "char2": tokens_char2}


def fingerprint_tokens(text: str) -> set[str]:
    """Content lemmas + hangul bigrams of content words, used for suppression fingerprints (before hashing).

    Bigrams make the fingerprint robust to tokenizer variance ("김민지야" vs "김민지").
    """
    toks = set()
    with _KLOCK:
        analyzed = kiwi().tokenize(norm(text))
    for t in analyzed:
        if t.tag in FP_TAGS:
            f = t.form.lower()
            if f in STOP_LEMMAS:
                continue
            toks.add(f)
            if t.tag in ("NNG", "NNP", "XR") and len(f) >= 2 and _HANGUL.search(f):
                toks.update("~" + f[i:i + 2] for i in range(len(f) - 1))
    return toks


def hmac_tokens(key: bytes, toks: set[str]) -> set[str]:
    return {hmac.new(key, t.encode("utf-8"), hashlib.sha256).hexdigest()[:20] for t in toks}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def containment(small: set, big: set) -> float:
    """Fraction of `small` contained in `big`."""
    if not small:
        return 0.0
    return len(small & big) / len(small)


# Credential-like strings (MW-17 / DM-3 design default: do not store)
_CRED_PATTERNS = [
    re.compile(r"\b\d{6}\s*-\s*[1-4]\d{6}\b"),               # resident registration number
    re.compile(r"\b\d{3,6}-\d{2,6}-\d{2,8}\b"),               # bank account-like
    re.compile(r"\b(?:\d[ -]?){15,16}\b"),                     # card number-like
    re.compile(r"(비밀번호|비번|패스워드|password|pw)\s*(은|는|이|가|:|=)?\s*\S{4,}", re.I),
    re.compile(r"\b(sk|pk|ghp|xox[abp])[-_][A-Za-z0-9]{16,}\b"),  # api-key-like
]


def looks_like_credential(text: str) -> bool:
    return any(p.search(text) for p in _CRED_PATTERNS)


def lsh_bits(key: bytes, vec, nbits: int = 256) -> str:
    """Keyed random-hyperplane signature (sign bits) of an embedding, as hex.

    Hyperplanes are generated from the user's secret key, so without the key the bits cannot be compared
    to anything; with the key they only support approximate similarity tests, not text reconstruction.
    """
    import numpy as np
    seed = int.from_bytes(hashlib.sha256(key + b"lsh").digest()[:8], "little")
    rng = np.random.default_rng(seed)
    H = rng.standard_normal((nbits, len(vec))).astype("float32")
    bits = (H @ np.asarray(vec, dtype="float32")) > 0
    return np.packbits(bits).tobytes().hex()


def lsh_cos(a: str, b: str) -> float:
    """Estimated cosine similarity from two signatures (SimHash angle estimate)."""
    import math
    ba, bb = bytes.fromhex(a), bytes.fromhex(b)
    if len(ba) != len(bb):
        return 0.0
    diff = sum(bin(x ^ y).count("1") for x, y in zip(ba, bb))
    return math.cos(math.pi * diff / (len(ba) * 8))
