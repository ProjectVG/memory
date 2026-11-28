# 12. 실험 재현

> [05-results.md](05-results.md)의 숫자를 직접 다시 계산하는 방법. 라이브러리를 쓰기만 할 거라면 필요 없다.

## 12.1 환경

Python 3.11 이상. 회상 지연(p95 150ms 목표)을 재려면 NVIDIA GPU와 CUDA용 PyTorch가 필요하다. 숫자만 다시 계산한다면 CPU로도 된다(느릴 뿐).

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

```bash
.venv/Scripts/python -m pip install -e ".[test]"
```

macOS/Linux는 `.venv/bin/python`을 쓴다. GPU가 없으면 첫 줄의 torch 설치를 건너뛴다(기본 인덱스의 CPU 버전이 깔린다).

| 환경변수 | 용도 |
|---|---|
| `GEMINI_API_KEY` | 기억 추출 1순위 (Gemini flash-lite, 무료 등급). 재계산에는 필요 없음 |
| `OPENAI_API_KEY` | 기억 추출 대체 (gpt-5.4-nano). 재계산에는 필요 없음 |
| `MEMLAB_BUDGET_USD` | 누적 비용 상한, 기본 30 |
| `MEMLAB_PROVIDERS` | 공급자 하나만 쓰기, 예: `gpt-5.4-nano` |
| `MEMLAB_OFFLINE=1` | 캐시에 없는 LLM 호출을 막음 |

## 12.2 데이터가 고정본인지 확인

정답 파일은 실험 전에 SHA-256으로 고정했다(`data/MANIFEST.json`). 실행기는 해시가 다르면 실행을 거부한다.

```bash
.venv/Scripts/python -m memlab.eval.freeze verify
```

출력이 `9a125a47…`이면 고정본이다.

## 12.3 비용 없이 전체 재계산

저장된 LLM 응답(`cache/llm/`)만 써서 본 비교, 대화방 없음, 설계 선택별 비교, 규모 실험을 모두 다시 계산한다. 처음 실행 때 bge-m3와 bge-reranker 모델을 내려받는다.

```bash
bash results/replay_final.sh
```

macOS/Linux:

```bash
PY=.venv/bin/python bash results/replay_final.sh
```

결과는 `results/test_final_*.json`에 쓰인다.

## 12.4 개별 실행

본 비교 (최근 대화 6개가 화면에 있다고 보고 채점):

```bash
.venv/Scripts/python -m memlab.eval.run --split test --systems P,B3,B2,B1,B0 --window 6 --tag final_main --offline
```

결과표 만들기:

```bash
.venv/Scripts/python -m memlab.eval.report results/test_final_main.json results/test_final_newroom.json results/test_final_ablation.json
```

회상 지연 측정:

```bash
.venv/Scripts/python -m memlab.eval.bench --sizes 300,1000,3000,10000
```

상대 시간 해석기 정확도:

```bash
.venv/Scripts/python -m memlab.eval.timeeval test
```

dev 시나리오 하나를 자세히 보기 (실패 분석용):

```bash
.venv/Scripts/python -m memlab.eval.debug s01 P
```

시스템 이름(P, B0~B3, P-soft 등)의 뜻은 [11-glossary.md](11-glossary.md) 11.3절.

## 12.5 처음부터 다시 (API 비용 발생)

LLM을 새로 불러 추출부터 다시 하려면 `results/run_final.sh`를 쓴다. 키 환경변수가 필요하고, 무료 등급 한도 때문에 순차로 돈다. 1차 실험의 총비용은 $13.43이었다. 비용 원장은 `results/cost_ledger.jsonl`.

## 12.6 데이터에 대해

`data/`는 Claude 에이전트가 쓴 합성 대화로, 실제 사람의 대화가 없다. `cache/llm/`은 그 대화에 대한 추출 모델(Gemini flash-lite, gpt-5.4-nano)의 응답이다.

test 셋을 저장소에 함께 두었으므로, 이 저장소를 보고 만든 시스템에는 이 test 셋이 더 이상 "보지 않은 데이터"가 아니다. 공정한 비교가 필요하면 [02-dataset-spec.md](02-dataset-spec.md) 명세로 새 test 셋을 만든다.
