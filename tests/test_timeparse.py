"""TIME-02 / MW-10: relative time rules (conventions from docs/02-dataset-spec.md §3.7)."""
from datetime import date, datetime

import pytest

from memlab.timeparse import find, resolve

REF = datetime(2026, 9, 16, 21, 0)  # Wednesday


@pytest.mark.parametrize("expr,sentence,want", [
    ("어제", None, ("2026-09-15", "2026-09-15")),
    ("그저께", None, ("2026-09-14", "2026-09-14")),
    ("모레", None, ("2026-09-18", "2026-09-18")),
    ("글피", None, ("2026-09-19", "2026-09-19")),
    ("낼", None, ("2026-09-17", "2026-09-17")),
    ("다음 주 금요일", None, ("2026-09-25", "2026-09-25")),
    ("담주 월요일", None, ("2026-09-21", "2026-09-21")),
    ("이번 주 일요일", None, ("2026-09-20", "2026-09-20")),
    ("지난주 화요일", None, ("2026-09-08", "2026-09-08")),
    ("이번 주", None, ("2026-09-14", "2026-09-20")),
    ("지난주", None, ("2026-09-07", "2026-09-13")),
    ("주말", None, ("2026-09-19", "2026-09-20")),
    ("다음 주말", None, ("2026-09-26", "2026-09-27")),
    ("다음 달", None, ("2026-10-01", "2026-10-31")),
    ("지난달", None, ("2026-08-01", "2026-08-31")),
    ("3일 뒤", None, ("2026-09-19", "2026-09-19")),
    ("일주일 전", None, ("2026-09-09", "2026-09-09")),
    ("2주 후", None, ("2026-09-30", "2026-09-30")),
    ("10월 3일", None, ("2026-10-03", "2026-10-03")),
    ("추석", None, ("2026-09-24", "2026-09-26")),
    ("금요일", "금요일에 만나자", ("2026-09-18", "2026-09-18")),
    ("월요일", "월요일에 병원 갔었어", ("2026-09-14", "2026-09-14")),
])
def test_resolve(expr, sentence, want):
    tv = resolve(expr, REF, sentence)
    assert tv is not None
    assert (tv.start.isoformat(), tv.end.isoformat()) == want


def test_sunday_reference_week_boundary():
    sun = date(2026, 9, 20)
    assert resolve("다음 주 월요일", sun).start == date(2026, 9, 21)
    assert resolve("이번 주 월요일", sun).start == date(2026, 9, 14)


def test_unknown_expression_returns_none():
    assert resolve("조만간", REF) is None


def test_find_in_query():
    got = find("지난주에 우리 무슨 얘기 했지?", REF)
    assert got and got[0][1].start == date(2026, 9, 7)
