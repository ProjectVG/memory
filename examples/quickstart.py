"""memlab 빠른 시작: 대화 몇 턴을 넣고 기억을 꺼내 본다.

기본(오프라인): API 키·GPU·모델 다운로드 없이 돈다. 임베딩은 해시, 추출기는 장난감(사용자 말 한 줄을 그대로 기억으로 제안)이다.
    python examples/quickstart.py

실제 구성: bge-m3 임베딩 + bge-reranker + LLM 추출. GEMINI_API_KEY 또는 OPENAI_API_KEY 환경변수가 필요하다.
    python examples/quickstart.py --real

보여 주는 것
1. 원문(증거 층)은 추출 전에도 검색된다.
2. 모델이 원문에 없는 인용을 내면 코드가 거부한다.
3. 관계(사용자, 캐릭터)가 다르면 기억이 섞이지 않는다.
4. 관련 기억이 없으면 has_relevant=False로 "모른다"를 알린다.
5. 사용자가 잊으라고 한 기억은 다시 나오지 않는다.
"""
import argparse
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from memlab.embed import make_embedder
from memlab.engine import Config, MemoryEngine
from memlab.llm import LLM, FakeLLM
from memlab.store import Store

KST = timezone(timedelta(hours=9))


def toy_extractor(purpose, payload):
    """Stand-in for the LLM: proposes one memory per user message, quoting it whole.
    For '오늘 비 맞았어' it also proposes '나는 서울대 다녀', a quote NOT in the message (a hallucination)."""
    mems = []
    for m in payload["new_messages"]:
        if m["speaker"] != "user":
            continue
        mems.append({"source_msg": m["id"], "quote": m["text"], "text": m["text"],  # 실제 추출기는 "사용자는 …" 형태의 한 줄 해석을 만든다
                     "subject": "user", "evidence": "stated", "kind": "fact", "time_expr": None,
                     "event_date": None, "valid_until": None, "importance": 2, "emotional": False,
                     "pending_outcome": False, "same_as": None, "replaces": []})
        if "비 맞았어" in m["text"]:
            mems.append(dict(mems[-1], quote="나는 서울대 다녀", text="사용자는 서울대에 다닌다."))
    return {"frames": [], "memories": mems, "requests": []}


def build(real: bool, workdir: Path) -> MemoryEngine:
    store = Store(workdir / "memory.db")
    if not real:
        return MemoryEngine(store, FakeLLM(toy_extractor), make_embedder("hash"),
                            Config(dense_floor=0.15, bm25_floor=0.1))
    from memlab.rerank import Reranker
    llm = LLM(cache_dir=workdir / "llm", ledger_path=workdir / "cost_ledger.jsonl", budget=1.0)
    return MemoryEngine(store, llm, make_embedder("bge-m3", workdir), Config(), reranker=Reranker())


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows에서 출력을 파일·파이프로 보내도 한글이 깨지지 않게
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="bge-m3 + reranker + LLM extraction (needs an API key)")
    args = ap.parse_args()

    work = Path(tempfile.mkdtemp(prefix="memlab-quickstart-"))
    eng = build(args.real, work)
    print("읽는 법: u1/c1 = 사용자 u1과 캐릭터 c1의 관계(기억의 경계).")
    print("        has_relevant=False면 '관련 기억 없음'. 카드 [구역/종류]에서 evidence는 아직 기억으로")
    print("        정리되지 않은 원문, memory는 정리된 기억이다.\n")
    t = datetime(2026, 9, 1, 21, 0, tzinfo=KST)
    n = 0

    def say(text, user="u1", char="c1", speaker="user", process=True):
        nonlocal t, n
        t += timedelta(days=1)  # 턴 사이를 하루씩 띄운다(아래 recall 주석 참고)
        n += 1
        mid = f"m{n}"
        eng.ingest({"id": mid, "user_id": user, "character_id": char, "ts": t.isoformat(),
                    "speaker": speaker, "text": text})
        if process:
            eng.process_pending()  # 해석 층(LLM 추출). 실제 서비스에서는 백그라운드로 돌린다.
        return mid

    def recall(text, user="u1", char="c1"):
        nonlocal t
        # 회상은 최근 30분 안의 사용자 말을 질문에 덧붙인다(지시어 풀기, MR-03).
        # 예제에서는 질문마다 결과가 섞이지 않도록 한 시간 뒤에 묻는다.
        t += timedelta(hours=1)
        r = eng.recall({"user_id": user, "character_id": char, "text": text, "now": t.isoformat(),
                        "scene": None, "budget_tokens": 700})
        print(f"\n> {user}/{char}: {text}")
        print(f"  has_relevant={r['has_relevant']}")
        for c in r["cards"]:
            print(f"  - [{c['section']}/{c['type']}] {c['text']}")
        return r

    print("1) 추출 전에도 원문이 검색된다")
    say("다음 주에 부산으로 출장 가", process=False)
    recall("출장 어디로 간다고 했지?")
    eng.process_pending()

    print("\n2) 원문에 없는 인용은 거부된다")
    say("오늘 비 맞았어")
    print(f"  거부 사유 집계: {dict(eng.metrics['rejected'])}")
    recall("내가 어느 학교 다닌다고 했지?")

    print("\n3) 다른 관계에는 새지 않는다")
    say("매운 떡볶이 진짜 좋아해")
    recall("내가 좋아하는 음식 기억나?", char="c1")
    recall("내가 좋아하는 음식 기억나?", char="c2")

    print("\n4) 잊어 달라고 하면 다시 나오지 않는다")
    for c in eng.list_memories("u1", "c1", include_archived=False):
        if "떡볶이" in c["text"]:
            eng.forget(c["id"])
    recall("내가 좋아하는 음식 기억나?")

    print(f"\n저장 위치(임시): {work}")


if __name__ == "__main__":
    main()
