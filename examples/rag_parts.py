"""memlab 부품을 문서 RAG에 쓰는 예: 한국어 하이브리드 검색 + 권한 필터 + 인용 검증 + 날짜 해석.

기본(오프라인): 해시 임베딩이라 모델 다운로드가 없다. 의미 검색 품질은 낮고 키워드 검색이 주로 일한다.
    python examples/rag_parts.py
실제 구성: bge-m3 임베딩 + bge-reranker 관련성 관문 (첫 실행 때 HuggingFace에서 모델을 받는다).
    python examples/rag_parts.py --real

각 부품이 memory-lab에서 맡은 일과 문서 RAG에서 맡을 일은 docs/09-rag-guide.md 참고.
"""
import argparse
import sys
from datetime import datetime, timedelta, timezone

from memlab.embed import make_embedder
from memlab.index import SearchIndex
from memlab.textnorm import quote_in
from memlab.timeparse import find

KST = timezone(timedelta(hours=9))

# (tenant, doc_id, text, acl) — tenant는 memory-lab의 user_id 자리(색인 분할 키), acl은 볼 수 있는 역할
DOCS = [
    ("acme", "hr-01", "연차는 입사 1년 차부터 15일이 주어지며, 3년마다 1일씩 늘어난다.", {"all"}),
    ("acme", "hr-02", "경조 휴가는 본인 결혼 5일, 자녀 결혼 1일이다.", {"all"}),
    ("acme", "fin-07", "2026년 4분기 영업이익 목표는 120억 원이다.", {"finance"}),
    ("beta", "hr-01", "연차는 입사 첫날부터 매달 1일씩 생긴다.", {"all"}),
]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows에서 출력을 파일·파이프로 보내도 한글이 깨지지 않게
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    args = ap.parse_args()

    emb = make_embedder("bge-m3" if args.real else "hash")
    index = SearchIndex(emb, tokenizer="kiwi")  # 형태소 BM25 + 의미 검색, RRF로 합침. char3는 "연차" 같은 두 글자 단어를 놓친다(09-rag-guide ④)
    acl = {}
    for tenant, doc_id, text, roles in DOCS:
        index.upsert(tenant, doc_id, text)
        acl[(tenant, doc_id)] = roles
    texts = {(t, d): x for t, d, x, _ in DOCS}
    reranker = None
    if args.real:
        from memlab.rerank import Reranker
        reranker = Reranker()

    def search(tenant, role, query, rerank_floor=-5.0):
        # 1) 권한은 점수보다 먼저: 볼 수 없는 문서는 후보에도 넣지 않는다 (memory-lab의 정책 관문과 같은 자리)
        allowed = {d for (t, d), roles in acl.items() if t == tenant and ("all" in roles or role in roles)}
        ranked, bm, dn = index.search(tenant, query, allowed, k=5)
        hits = [(d, s) for d, s in ranked if bm.get(d, 0) > 0 or (dn or {}).get(d, 0) > 0.5]
        # 2) 관련성 관문: 유사도는 '같은 주제'만 잰다. 교차 인코더로 '답이 되나'를 따로 묻고, 못 넘으면 '없음'
        if reranker is not None and hits:
            rr = reranker.score(query, [texts[(tenant, d)] for d, _ in hits])
            hits = [(d, r) for (d, _), r in zip(hits, rr) if r >= rerank_floor]
        print(f"\n> [{tenant}/{role}] {query}")
        for d, s in hits:
            print(f"  {d} ({s:.3f}) {texts[(tenant, d)]}")
        if not hits:
            print("  관련 문서 없음")
        return hits

    print("1) 같은 질문이라도 회사(tenant)마다 다른 색인을 본다")
    search("acme", "staff", "연차 며칠이야?")
    search("beta", "staff", "연차 며칠이야?")

    print("\n2) 권한 없는 문서는 점수와 상관없이 나오지 않는다")
    search("acme", "staff", "4분기 영업이익 목표")
    search("acme", "finance", "4분기 영업이익 목표")

    print("\n3) 답변이 인용한 구절이 근거 문서에 실제로 있는지 코드로 확인한다")
    src = texts[("acme", "hr-02")]
    for quote in ["본인 결혼 5일", "본인 결혼 7일"]:
        span = quote_in(quote, src)
        print(f"  인용 '{quote}' → {'근거 있음 ' + str(span) if span else '근거 없음: 답변에서 빼거나 다시 생성'}")

    print("\n4) 질문 속 상대 시간을 날짜 범위로 바꿔 메타데이터 필터에 쓴다")
    now = datetime(2026, 11, 28, 10, 0, tzinfo=KST)
    for q in ["지난주 회의록 보여줘", "다음 달 일정"]:
        print(f"  '{q}' → {[(e, v.as_dict()) for e, v in find(q, now)]}")


if __name__ == "__main__":
    main()
