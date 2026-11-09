"""Rule-based Korean relative-time resolver.

Conventions (docs/02-dataset-spec.md §3.7): week starts Monday; "이번 주 X" = X in the reference
week; "다음 주 X" = X in the next week; "주말" = Sat..Sun; 모레 +2, 글피 +3, 그저께 -2.
Bare weekday ("금요일에") resolves forward for future-tense sentences and backward for past tense.

resolve(expr, ref, sentence=None) -> TimeValue | None
find(sentence, ref) -> list of (expr, TimeValue) found in the sentence (for queries)
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta


@dataclass(frozen=True)
class TimeValue:
    start: date
    end: date

    @property
    def is_point(self) -> bool:
        return self.start == self.end

    def as_dict(self) -> dict:
        if self.is_point:
            return {"kind": "point", "date": self.start.isoformat()}
        return {"kind": "range", "start": self.start.isoformat(), "end": self.end.isoformat()}


WD = {"월": 0, "화": 1, "수": 2, "목": 3, "금": 4, "토": 5, "일": 6}
NUM = {"한": 1, "하루": 1, "두": 2, "이틀": 2, "세": 3, "사흘": 3, "네": 4, "나흘": 4, "다섯": 5,
       "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10, "일": 1, "이": 2, "삼": 3, "사": 4, "오": 5}
# Lunar holidays (fixed table; extend as needed)
HOLIDAYS = {
    "추석": {2025: (date(2025, 10, 5), date(2025, 10, 7)), 2026: (date(2026, 9, 24), date(2026, 9, 26)),
             2027: (date(2027, 9, 14), date(2027, 9, 16))},
    "설날": {2026: (date(2026, 2, 16), date(2026, 2, 18)), 2027: (date(2027, 2, 6), date(2027, 2, 8))},
    "설": {2026: (date(2026, 2, 16), date(2026, 2, 18)), 2027: (date(2027, 2, 6), date(2027, 2, 8))},
}
FIXED = {"크리스마스": (12, 25), "성탄절": (12, 25), "개천절": (10, 3), "한글날": (10, 9),
         "광복절": (8, 15), "삼일절": (3, 1), "어린이날": (5, 5), "현충일": (6, 6)}

PAST_HINT = re.compile(r"(었|았|였|했|갔|왔|봤|됐|났|썼|셨|었었|았었|던|드렸|줬|샀|먹었|ㅆ)")
FUTURE_HINT = re.compile(r"(ㄹ\s*거|을\s*거|할\s*거|갈\s*거|거야|예정|하자|가자|보자|만나자|할게|갈게|올게|려고|ㄹ게|을게|있어\s*$|있음|기로)")


def _week_monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


def _month_range(y: int, m: int) -> TimeValue:
    last = calendar.monthrange(y, m)[1]
    return TimeValue(date(y, m, 1), date(y, m, last))


def _add_months(y: int, m: int, k: int) -> tuple[int, int]:
    m2 = m - 1 + k
    return y + m2 // 12, m2 % 12 + 1


def _tense(sentence: str | None) -> str:
    if not sentence:
        return "future"
    if FUTURE_HINT.search(sentence):
        return "future"
    if PAST_HINT.search(sentence):
        return "past"
    return "future"


def _nearest_year(r: date, mo: int, day: int) -> int:
    """Year whose (mo, day) is closest to the reference date."""
    best = None
    for y in (r.year - 1, r.year, r.year + 1):
        try:
            d = date(y, mo, day)
        except ValueError:
            continue
        if best is None or abs((d - r).days) < abs((best - r).days):
            best = d
    return best.year if best else r.year


def _num(tok: str) -> int | None:
    if tok.isdigit():
        return int(tok)
    return NUM.get(tok)


def _canon(expr: str) -> str:
    e = expr.strip()
    rep = [("담주", "다음 주"), ("담달", "다음 달"), ("다음주", "다음 주"), ("이번주", "이번 주"),
           ("지난 주", "지난주"), ("저번 주", "지난주"), ("저번주", "지난주"), ("지지난주", "지지난주"),
           ("다음달", "다음 달"), ("이번달", "이번 달"), ("저번 달", "지난달"), ("저번달", "지난달"),
           ("지난 달", "지난달"), ("낼모레", "내일모레"), ("낼", "내일"), ("어제밤", "어제 밤"),
           ("어젯밤", "어제 밤"), ("오늘밤", "오늘 밤"), ("그제", "그저께"), ("엊그제", "그저께")]
    for a, b in rep:
        e = e.replace(a, b)
    e = re.sub(r"\s+", " ", e)
    return e


def resolve(expr: str, ref: datetime | date, sentence: str | None = None) -> TimeValue | None:
    r = ref.date() if isinstance(ref, datetime) else ref
    e = _canon(expr)
    e_nos = e.replace(" ", "")

    # day words (allow trailing time-of-day words)
    day_words = [("내일모레", 2), ("오늘", 0), ("내일", 1), ("모레", 2), ("글피", 3),
                 ("어제", -1), ("그저께", -2)]
    for w, k in day_words:
        if re.fullmatch(w + r"\s*(아침|점심|저녁|밤|낮|오전|오후|새벽)?", e):
            d = r + timedelta(days=k)
            return TimeValue(d, d)

    # N일/주/달 뒤·후·전
    m = re.fullmatch(r"(\d+|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|하루|이틀|사흘|나흘)\s*(일|주|주일|달|개월)?\s*(뒤|후|전|만에)", e)
    if m:
        n = _num(m.group(1))
        unit = m.group(2) or ("일" if m.group(1) in ("하루", "이틀", "사흘", "나흘") else None)
        if n is not None and unit:
            sign = -1 if m.group(3) == "전" else 1
            if unit == "일":
                d = r + timedelta(days=sign * n)
            elif unit in ("주", "주일"):
                d = r + timedelta(days=sign * 7 * n)
            else:
                y, mo = _add_months(r.year, r.month, sign * n)
                day = min(r.day, calendar.monthrange(y, mo)[1])
                d = date(y, mo, day)
            return TimeValue(d, d)
    if re.fullmatch(r"일주일\s*(뒤|후)", e):
        d = r + timedelta(days=7)
        return TimeValue(d, d)
    if re.fullmatch(r"일주일\s*전", e):
        d = r - timedelta(days=7)
        return TimeValue(d, d)

    # week-relative
    wk_prefix = {"이번 주": 0, "다음 주": 1, "다다음 주": 2, "지난주": -1, "지지난주": -2}
    for p, k in sorted(wk_prefix.items(), key=lambda x: -len(x[0])):
        if e.startswith(p):
            rest = e[len(p):].strip()
            mon = _week_monday(r) + timedelta(days=7 * k)
            if rest in ("", "에", "중", "중에", "동안", "내내"):
                return TimeValue(mon, mon + timedelta(days=6))
            mm = re.fullmatch(r"([월화수목금토일])(요일)?(\s*(아침|점심|저녁|밤|오전|오후))?", rest)
            if mm:
                d = mon + timedelta(days=WD[mm.group(1)])
                return TimeValue(d, d)
            if rest in ("주말",):
                return TimeValue(mon + timedelta(days=5), mon + timedelta(days=6))
            if rest in ("평일",):
                return TimeValue(mon, mon + timedelta(days=4))
            if rest in ("초",):
                return TimeValue(mon, mon + timedelta(days=2))
    if e in ("주말", "이번 주말"):
        mon = _week_monday(r)
        return TimeValue(mon + timedelta(days=5), mon + timedelta(days=6))
    if e in ("다음 주말",):
        mon = _week_monday(r) + timedelta(days=7)
        return TimeValue(mon + timedelta(days=5), mon + timedelta(days=6))
    if e in ("지난 주말", "지난주말", "저번 주말"):
        mon = _week_monday(r) - timedelta(days=7)
        return TimeValue(mon + timedelta(days=5), mon + timedelta(days=6))

    # month-relative
    mo_prefix = {"이번 달": 0, "다음 달": 1, "다다음 달": 2, "지난달": -1}
    for p, k in sorted(mo_prefix.items(), key=lambda x: -len(x[0])):
        if e.startswith(p):
            rest = e[len(p):].strip()
            y, mo = _add_months(r.year, r.month, k)
            if rest in ("", "에", "중", "중에", "동안", "내내"):
                return _month_range(y, mo)
            mm = re.fullmatch(r"(\d{1,2})\s*일", rest)
            if mm:
                day = int(mm.group(1))
                if day <= calendar.monthrange(y, mo)[1]:
                    d = date(y, mo, day)
                    return TimeValue(d, d)
            if rest in ("초",):
                return TimeValue(date(y, mo, 1), date(y, mo, 10))
            if rest in ("말",):
                last = calendar.monthrange(y, mo)[1]
                return TimeValue(date(y, mo, last - 9), date(y, mo, last))

    # absolute month/day
    mm = re.fullmatch(r"(?:(\d{4})\s*년\s*)?(\d{1,2})\s*월\s*(\d{1,2})\s*일", e)
    if mm:
        y = int(mm.group(1)) if mm.group(1) else None
        mo, day = int(mm.group(2)), int(mm.group(3))
        if y is None:
            y = _nearest_year(r, mo, day)
        try:
            d = date(y, mo, day)
            return TimeValue(d, d)
        except ValueError:
            return None
    mm = re.fullmatch(r"(\d{1,2})\s*월", e)
    if mm:
        mo = int(mm.group(1))
        y = r.year
        tense = _tense(sentence)
        if tense == "future" and mo < r.month:
            y += 1
        elif tense == "past" and mo > r.month:
            y -= 1
        return _month_range(y, mo)

    # holidays
    for name, table in HOLIDAYS.items():
        if e_nos in (name, name + "연휴", name + "때", name + "에", name + "날"):
            best = min(table.values(), key=lambda se: min(abs((se[0] - r).days), abs((se[1] - r).days)))
            return TimeValue(*best)
    for name, (mo, day) in FIXED.items():
        if e_nos in (name, name + "에", name + "날", name + "때"):
            y = _nearest_year(r, mo, day)
            d = date(y, mo, day)
            return TimeValue(d, d)

    # bare weekday
    mm = re.fullmatch(r"([월화수목금토일])요일(\s*(아침|점심|저녁|밤|오전|오후))?", e)
    if mm:
        wd = WD[mm.group(1)]
        tense = _tense(sentence)
        if tense == "past":
            delta = (r.weekday() - wd) % 7 or 7
            d = r - timedelta(days=delta)
        else:
            delta = (wd - r.weekday()) % 7 or 7
            d = r + timedelta(days=delta)
        return TimeValue(d, d)
    return None


# ---- finding expressions inside a sentence (used for queries) ----
_FIND_PATTERNS = [
    r"(?:이번\s*주|다음\s*주|다다음\s*주|담주|지난\s*주|지지난주|저번\s*주)\s*[월화수목금토일]요일",
    r"(?:이번\s*주|다음\s*주|담주|지난\s*주|저번\s*주)\s*주말",
    r"(?:이번|다음|지난|저번)\s*주말",
    r"(?:이번\s*주|다음\s*주|다다음\s*주|담주|지난\s*주|지지난주|저번\s*주)",
    r"(?:이번\s*달|다음\s*달|담달|지난\s*달|저번\s*달)\s*\d{1,2}\s*일",
    r"(?:이번\s*달|다음\s*달|다다음\s*달|담달|지난\s*달|저번\s*달)",
    r"(?:\d{4}\s*년\s*)?\d{1,2}\s*월\s*\d{1,2}\s*일",
    r"(?:\d+|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s*(?:일|주|달|개월)\s*(?:뒤|후|전)",
    r"(?:하루|이틀|사흘|나흘)\s*(?:뒤|후|전)",
    r"일주일\s*(?:뒤|후|전)",
    r"(?:추석|설날)(?:\s*연휴)?",
    r"(?:크리스마스|성탄절|개천절|한글날|광복절)",
    r"(?:내일모레|낼모레|그저께|엊그제|그제|어제|오늘|내일|낼|모레|글피)",
    r"주말",
    r"[월화수목금토일]요일",
]
_FIND_RE = re.compile("|".join(f"({p})" for p in _FIND_PATTERNS))


def find(sentence: str, ref: datetime | date) -> list[tuple[str, TimeValue]]:
    out = []
    for m in _FIND_RE.finditer(sentence):
        expr = m.group(0)
        tv = resolve(expr, ref, sentence)
        if tv:
            out.append((expr, tv))
    return out
