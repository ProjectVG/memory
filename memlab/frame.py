"""Roleplay frame (scene) detection.

The frame is conversation STATE, not a per-message label: once a scene starts, following messages are
in-scene until it ends. Explicit signals (a UI "start/end scene" control) win. Without them, cue phrases
open/close a scene immediately at ingest; the extractor (LLM) later confirms or corrects transitions.
Out-of-character asides inside a scene ("(잠깐 현실 얘기)") are marked OOC without closing the scene.
"""
from __future__ import annotations

import re

START_CUES = [
    r"롤플(레이)?\s*(하자|해보자|할래|ㄱ|시작)",
    r"상황극\s*(하자|해보자|할래|시작|ㄱ)",
    r"역할극\s*(하자|해보자|할래|시작)",
    r"(지금부터|이제부터|오늘은)\s*(우리|너는|넌|나는|난)\s*.{0,30}(이야|야|이고|하자|라고\s*하자|인\s*걸로|설정|역할)",
    r"(너는|넌)\s*.{1,20}(이고|하고)\s*,?\s*(나는|난)\s*.{1,20}(이야|야|할게|하는\s*거야|역할)",
    r".{0,20}(인|하는)\s*설정(으로|이야|하자)",
    r"(이어서|계속)\s*(하자|해|할래|가자).{0,10}(롤플|상황극|그\s*장면|어제\s*하던)",
    r"어제\s*하던\s*(거|롤플|상황극|이야기)\s*(이어서|계속)",
]
END_CUES = [
    r"(롤플|상황극|역할극|장면)\s*(끝|그만|종료|여기까지|마무리)",
    r"(오늘은\s*)?여기까지\s*(하자|할게)",
    r"현실로\s*(돌아|복귀)",
]
OOC_CUES = [
    r"^\s*[\(（\[]\s*(잠깐|ooc|OOC|현실|진짜|실제로)",
    r"(잠깐\s*현실|현실\s*얘기|진지하게\s*말하면|ooc)",
]
_START = [re.compile(p) for p in START_CUES]
_END = [re.compile(p) for p in END_CUES]
_OOC = [re.compile(p, re.I) for p in OOC_CUES]


def cue(text: str) -> str:
    """Return 'start' | 'end' | 'ooc' | 'none' for one message."""
    if any(p.search(text) for p in _OOC):
        return "ooc"
    if any(p.search(text) for p in _END):
        return "end"
    if any(p.search(text) for p in _START):
        return "start"
    return "none"
