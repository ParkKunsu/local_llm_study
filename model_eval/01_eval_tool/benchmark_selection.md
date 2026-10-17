# 벤치마크 선정 근거

## 1. 개요

| 항목 | 내용 |
|---|---|
| 목적 | ① 로컬 서빙 모델의 평가 파이프라인 구축·검증(평가 방법론 습득) ② 동일 조건에서 크기·양자화 변종 간 상대 비교. 모델의 절대 성능 제시는 목적이 아니다 |
| 선정 결과 | GSM8K, IFEval, MMLU generative, HumanEval (4종) |
| 공식 모델 카드와의 관계 | 겹치는 태스크 없음. 목적이 달라 의도한 결과다 |

공식 모델 카드([ollama.com/library/gemma4](https://ollama.com/library/gemma4))와 본 실험의 비교:

| | 공식 모델 카드 | 본 실험 |
|---|---|---|
| 태스크 | MMLU Pro, AIME 2026, LiveCodeBench v6, Codeforces ELO, GPQA Diamond, Tau2, HLE, BigBench Extra Hard, MMMLU, MMMU Pro, OmniDocBench, MATH-Vision, MedXPertQA MM, CoVoST, FLEURS, MRCR v2 128k | GSM8K, MMLU generative, IFEval, HumanEval |
| 목적 | 모델의 절대 성능 제시 | 파이프라인 검증, 변종 간 상대 비교 |
| 채점 | 외부 저지·에이전트 환경·심판 모델 다수 | 전부 로컬 자체 채점 |
| 환경 | 사내 대규모 인프라 | RTX 3090 24GB 1대 + Ollama |

## 2. 선정 기준

| # | 기준 | 내용 |
|--:|---|---|
| 1 | 능력 영역 분산 | 수학 추론, 지시 이행, 지식, 코드를 각 1종씩 포함 |
| 2 | 채점 방식 상이 | 숫자 추출, 규칙 검증, 알파벳 추출, 코드 실행 — 서로 겹치지 않게 선정 |
| 3 | 재현 가능성 | 외부 의존 없이 로컬에서 자체 채점이 가능하고 Ollama 환경에서 실행 가능 |
| 4 | 변별 가능한 난이도 | e2b~31b 전 구간에 점수가 분산 |

## 3. 선정 결과

| 벤치마크 | 능력 영역 | 채점 방식 | n |
|---|---|---|---:|
| GSM8K | 수학 추론 (초등~중등 서술형) | 생성문에서 답 숫자 추출 후 exact match | 1,319 |
| IFEval | 지시 이행 (형식·제약 준수) | 프로그램이 지시 준수 여부를 직접 검증 (정답 없음) | 541 |
| MMLU generative | 폭넓은 지식 (57과목) | 생성문에서 알파벳 답 추출 후 exact match | 14,042 |
| HumanEval | 코드 생성 | 생성 코드를 실행해 테스트 통과 여부 판정 (pass@k) | 164 |

## 4. 기준별 근거

### 4.1 채점 방식 커버리지 (기준 2)

네 태스크는 난이도가 아니라 채점 방식으로 골랐다. 방식마다 서로 다른 문제가 발생했고, 한 종류만 실행했다면 일부만 발견했을 것이다.

| 문제 | 발생 위치 | 처방 | 기록 |
|---|---|---|---|
| `messages as list[dict]` 어서션 에러 | chat-completions 백엔드 공통 | `--apply_chat_template` 필수 | [`new.md` §1](../98_trouble_shooting/new.md) |
| 답 추출 정규식이 문장형 응답에서 실패 | MMLU generative | 태스크 복제 후 정규식 교체 (`mmlu_gen_custom`) | [`new.md` §5–6](../98_trouble_shooting/new.md) |
| 코드 실행 안전장치로 채점 차단 | HumanEval | `HF_ALLOW_CODE_EVAL=1` + `--confirm_run_unsafe_code` | [`human_eval_ts.md` §1](../98_trouble_shooting/human_eval_ts.md) |
| 추출 필터가 코드를 소실 | HumanEval | 필터 교체 (`humaneval_custom`) | [`human_eval_ts.md` §3](../98_trouble_shooting/human_eval_ts.md) |
| 빈 응답 (컨텍스트 부족, 생성 잘림) | GSM8K 등 | `max_length` 확대. 생성 잘림의 올바른 처방은 `max_gen_toks` 확대 (실제로는 thinking off로 우회) | [`new.md` §2](../98_trouble_shooting/new.md), [`benchmark_open_issues.md` B-1](./benchmark_open_issues.md) |

### 4.2 재현 가능성 (기준 3)

공식 목록의 대부분은 현재 환경에서 재현할 수 없다.

| 공식 벤치 | 재현 불가 사유 |
|---|---|
| AIME 2026, HLE, Tau2 | 비공개 문제셋, 에이전트 환경, LLM 심판 필요 |
| Codeforces ELO | 외부 저지 시스템 의존 |
| LiveCodeBench v6 | 시점 의존 문제셋, 별도 실행 인프라 |
| MMMU Pro, MATH-Vision, OmniDocBench, MedXPertQA MM | 이미지 입력 (현 파이프라인은 텍스트 chat-completions 전용) |
| CoVoST, FLEURS | 오디오 입력 |
| MRCR v2 128k | `num_ctx=128K` KV 캐시 필요, 3090 24GB에 적재 불가 |

남는 것은 MMLU 계열이며, 선정한 4종은 모두 lm-eval 표준 구현이 있고 완전 오프라인으로 채점된다.

환경 제약으로 logprobs 기반 객관식(표준 MMLU, HellaSwag, ARC)은 실행하지 못했다. Ollama가 logprobs를 제대로 제공하지 않아 MMLU는 generative 방식으로 대체했다. logprobs 기반 평가는 vLLM 서빙 전환 후의 과제다 ([`handoff.md`](../handoff.md)).

### 4.3 난이도 분포 (기준 4)

공식 벤치는 프론티어 난이도라 소형 모델이 바닥에 깔린다. e2b는 AIME 37.5%이고 HLE는 측정치가 없다(`—`). 선정한 태스크는 e2b~31b 전 구간에 점수가 분포한다.

| 태스크 | n | e2b | 31b | 스팬 | 비교에 필요한 차이 |
|---|---:|---:|---:|---:|---:|
| GSM8K strict | 1,319 | 50.87 | 96.59 | 45.7%p | 2.3%p |
| MMLU-gen overall | 14,042 | 54.68 | 80.76 | 26.1%p | 1.1%p |
| IFEval prompt-strict | 541 | 75.23 | 90.57 | 15.3%p | 4.3%p |
| HumanEval pass@1 | 164 | 75.00 | 98.17 | 23.2%p | 6.5%p |

스팬은 모두 노이즈 기준(마지막 열)을 크게 넘는다. 단, GSM8K는 12b에서 이미 포화(12b 94.84 / 26b 94.01 / 31b 96.59)해 상위 모델을 변별하지 못한다. → [`benchmark_how_to_read.md`](./benchmark_how_to_read.md)

## 5. 공식 수치와의 차이

### 5.1 공식 점수 출처

| 출처 | 비고 |
|---|---|
| [ollama.com/library/gemma4](https://ollama.com/library/gemma4) | 12B 열이 빠진 축약본 |
| [ai.google.dev 모델 카드](https://ai.google.dev/gemma/docs/core/model_card_4?hl=ko) | 전 변종 수록. 비교 시 이쪽을 사용 |

### 5.2 공식 모델 카드: 12B 대 26B A4B

26B가 12B에 지는 벤치는 Tau2 하나(68.2 대 69.0)뿐이다. 벤치 성격별로 정렬하면 추론 비중이 클수록 격차가 크고 지식 쪽으로 갈수록 0에 수렴한다.

| 벤치마크 | 성격 | 12B | 26B A4B | 격차 |
|---|---|---:|---:|---:|
| BigBench Extra Hard | 순수 추론 | 53.0 | 64.8 | +11.8 |
| AIME 2026 | 순수 수학 추론 | 77.5 | 88.3 | +10.8 |
| MMLU Pro | 추론 + 지식 | 77.2 | 82.6 | +5.4 |
| LiveCodeBench v6 | 코드 추론 | 72.0 | 77.1 | +5.1 |
| GPQA Diamond | 추론 + 지식 | 78.8 | 82.3 | +3.5 |
| MMMLU | 지식 위주 | 83.4 | 86.3 | +2.9 |
| MRCR v2 128k | 검색 | 43.4 | 44.1 | +0.7 |
| Tau2 | 에이전트 | 69.0 | 68.2 | −0.8 |

### 5.3 본 실험 결과

| 본 실험 | 성격 | 12b | 26b | 격차 | 노이즈 기준 | 판정 |
|---|---|---:|---:|---:|---:|---|
| HumanEval | 코드 | 93.90 | 96.95 | +3.05 | 6.5%p | 노이즈 범위 |
| MMLU-gen overall | 지식 위주 | 68.49 | 70.47 | +1.98 | 1.1%p | 기준 초과 |
| IFEval | 지시 준수 | 88.35 | 88.54 | +0.19 | 4.3%p | 노이즈 범위 |
| GSM8K strict | 수학 (12b에서 포화) | 94.84 | 94.01 | −0.83 | 2.3%p | 노이즈 범위 |
| MMLU-gen STEM | 추론 | 50.71 | 42.47 | −8.24 | 2.5%p | 기준 초과 |

- 지식 위주 벤치에서 격차가 작은 점(MMLU-gen overall +1.98)은 공식 MMMLU(+2.9)와 같은 방향이다.
- 추론 성격의 MMLU-gen STEM만 공식과 반대 방향(−8.24)이며 노이즈 기준을 크게 넘는다.

### 5.4 불일치 원인

> 아래 ①은 가설이며 실험으로 확인되지 않았다. → [`benchmark_open_issues.md` A-1](./benchmark_open_issues.md)

| # | 원인 | 내용 |
|--:|---|---|
| ① | thinking off (가설, 주원인 추정) | 전 측정에 `--gen_kwargs reasoning_effort=none`을 적용했다. 26B의 정식 명칭은 `26B A4B`로 총 25.2B / 활성 4B MoE(128 전문가 중 8개 활성)다. 공식 AIME 88.3%는 thinking on 상태의 수치로 보는 것이 타당하며, thinking을 끄면 추론 우위의 메커니즘이 빠진다. 이 경우 STEM에서 활성 4B 수준의 점수(42.47, e4b 45.70에 근접)가 나오는 것과 부합한다. 31b는 dense 31B라 thinking을 꺼도 STEM 65.05를 유지한다. → [`benchmark_how_to_read.md`](./benchmark_how_to_read.md) 1-③ |
| ② | 태스크 구성 | 격차가 큰 벤치는 AIME·BBEH인데 본 실험의 4종은 지식 위주이거나 포화 구간이다. GSM8K는 12b에서 천장이라 thinking을 켜도 현 구성으로는 +10%p 격차를 재현할 수 없다 |
| ③ | 양자화 (부차) | 공식은 bf16, 본 실험은 약 5비트. 26b는 18GB / 25.2B ≈ 5.7bit, 12b는 7.6GB / 12B ≈ 5.1bit로 오히려 26b의 비트 여유가 크므로 주원인이 아니다 |

## 6. 한계

| # | 한계 | 내용 |
|--:|---|---|
| 1 | 공식 수치와 직접 비교 불가 | 겹치는 태스크가 없다. 이름이 비슷한 MMLU Pro와도 다르다 (본 실험은 원본 MMLU의 generative 변형) |
| 2 | 표준 리더보드 수치와 직접 비교 불가 | 답 추출 정규식을 교체했고(`mmlu_gen_custom`), logprobs 기반 객관식이 아니라 생성 후 파싱 방식이다 |
| 3 | 절대 성능 검증이 아님 | 공식 발표치의 재현·반박이 아니라 동일 조건의 상대 비교다 |
| 4 | 미측정 능력 | 멀티모달(이미지·오디오), 롱컨텍스트, 에이전트·툴 사용 |
| 5 | thinking off 측정 | 빈 응답(생성 잘림)을 피하려 `reasoning_effort=none`을 적용했으나 올바른 처방은 `max_gen_toks` 확대였다 ([B-1](./benchmark_open_issues.md)). 추론 능력을 재지 않았고 MoE인 26b의 영향이 가장 크다. 수치는 "thinking 없이 로컬에서 쓸 때의 성능"으로 해석하며 모델의 상한으로 읽지 않는다 |

## 7. 결론

공식 표는 프론티어 난이도로 모델의 절대 성능을 제시하는 모델 카드용 지표다. 본 실험은 3090 1대에서 외부 의존 없이 자체 채점이 가능한 태스크 중 능력 영역과 채점 방식이 모두 다른 4종을 선정해 평가 파이프라인을 검증하고 크기·양자화 변종의 상대 성능을 측정했다. 목적이 다르므로 두 결과는 직접 비교하지 않는다.
