# 미해결 항목

벤치마크 결과에 남아 있는 미검증·미확정 사항. 결론을 인용하기 전에 이 문서에서 해당 항목의 상태를 확인한다.

관련: [`benchmark_how_to_read.md`](./benchmark_how_to_read.md) · [`benchmark_selection.md`](./benchmark_selection.md)

---

## A. 검증 필요 (실험을 돌려야 함)

### A-1. 26b STEM 저하의 원인 — **미검증** ⚠️ 최우선

**현상**: MMLU STEM에서 26b(42.47)가 12b(50.71)보다 8.2%p 낮고, 절반 크기 e4b(45.70)보다도 낮다. 판정 기준 2.5%p를 크게 벗어나 노이즈가 아니다. 반면 공식 모델 카드에서는 26B가 12B를 거의 전 항목에서 이긴다.

**유력 가설**: `gemma4:26b`는 `26B A4B` MoE(총 25.2B / 활성 4B)이고, 이 실험은 `reasoning_effort=none`으로 **thinking을 끄고** 측정했다. MoE는 적은 활성 파라미터를 긴 CoT로 보상하는 구조라 thinking을 끄면 dense보다 훨씬 크게 잃는다.

**정황 증거** (실험 아님):
- 26b STEM(42.47) ≈ e4b STEM(45.70) — 활성 파라미터가 같은 급
- 반대로 지식 카테고리는 26b가 e4b를 +13~14%p 압도 (총 25.2B에 지식이 분산 저장)
- 공식 표의 26B−12B 격차가 추론 의존도에 비례 (BBEH +11.8 / AIME +10.8 → MMMLU +2.9 → Tau2 −0.8)

**검증 방법 — 2×2 설계**

|  | thinking off | thinking on (`reasoning_effort=high`) |
|---|---|---|
| **12b** (dense 12B) | 신규 | 신규 |
| **26b** (A4B MoE) | 신규 | 신규 |

- 문항: MMLU STEM 18개 과목 × `--limit 30` ≈ **셀당 540문항** (과목 구성 유지 필수 — 과목별 편차가 큼)
- 기존 점수는 3,153문항 전체라 부분집합과 직접 비교 불가 → **네 셀 모두 새로 측정**
- 표본 근거: n=540이면 두 점수 차의 판정 기준이 약 ±6%p → 검증 대상 8.2%p를 가른다
- `--log_samples` 필수 (A-3, A-4의 입력이 된다)

**필요 설정** (실측 근거는 아래 "확정된 사실" 참조)
```
max_gen_toks:                        1024  → 8192
max_length / OLLAMA_CONTEXT_LENGTH:  8192  → 16384
OLLAMA_NUM_PARALLEL:                 16    → 4      # 16384×16이면 24GB 초과
```

**판정 기준 (사전 확정)**
- thinking on에서 26b−12b 격차가 **양수로 반전** → 가설 확인
- 격차가 **−8%p 근처로 유지** → 가설 기각. A-3(잘림) 또는 정규식 오작동으로 이동
- **두 모델 다 점수가 안 오름** → thinking이 실제로 안 켜진 것. 설정 문제부터 확인

**차단 요인**: 서버 env 변경에 `sudo systemctl stop ollama` 필요
**비용**: 약 2시간

---

### A-2. qat의 GSM8K strict/flexible 간극 — **미검증**

**현상**: `e4b-it-qat`가 strict 69.52 / flexible 89.46으로 간극이 19.9다 (bf16은 8.6).

**추정**: 답은 맞히는데 출력 **형식**이 달라 strict 추출에 걸리는 것. 능력 저하가 아니다. MMLU 65.02가 bf16(65.33)과 동률인 것이 방증.

**검증 방법**: `e4b-it-qat` GSM8K `--limit 200 --log_samples` 후, strict 실패 & flexible 성공 케이스의 답 형식 확인.
**비용**: 약 10분. A-1과 독립이므로 병행 가능.

---

### A-3. 기존 thinking-off 측정에도 잘림이 있었는가 — **미검증**

**단서**: 프로브에서 12b가 thinking off인데도 1,029 토큰을 썼다. 기존 설정 `max_gen_toks=1024`를 방금 넘긴 값이다.

**주의**: 그 프로브는 0-shot이라 5-shot 실제 평가보다 응답이 길게 나온다. 그대로 일반화하면 안 된다.

**검증 방법**: A-1에서 확보되는 samples로 `finish_reason` 분포와 응답 길이 분포를 확인. `length`로 끝난 비율이 유의미하면 기존 점수 전체가 과소평가다.

---

## B. 사실은 확정, 문서 반영만 남음

### B-1. `98_trouble_shooting/new.md` 3번의 원인 귀속이 틀렸다

**기록된 진단**: "gemma4는 답을 `reasoning` 필드에 넣고 `content`를 비운다. lm-eval은 `content`만 읽어서 못 읽는다."

**실제**: 추론이 토큰 예산을 다 먹고 잘려서 답을 뱉기 전에 생성이 끝난 것. 답이 `reasoning`으로 새는 게 아니라 **애초에 생성되지 못한** 것이다.

**확정 근거** (curl 프로브, `gemma4:12b`, 동일 문항):

| 조건 | finish_reason | content | reasoning |
|---|---|---:|---:|
| high · `max_tokens=256` | length | **0자** | 657자 |
| high · `max_tokens=4096` | length | 2,240자 | 7,880자 |
| none · `max_tokens=4096` | stop | 2,897자 | 0자 |

**따라서**:
- 올바른 처방은 `max_gen_toks` 확대였다 (`reasoning_effort=none`이 아니라)
- `openai_completions.py:219`에 `reasoning` 폴백 패치는 **불필요**
- `reasoning_effort=none`으로도 점수가 회복된 건 thinking을 꺼서 예산 안에 답이 들어갔기 때문. **결과가 맞아서 오진을 못 잡았다**

**교훈**: 증상을 없애는 우회책이 측정 대상 자체를 바꿨다. 이후 모든 벤치가 "추론을 끈 상태"로 측정된 원인이 여기다.

### B-2. 문서가 미검증 가설을 단정형으로 서술 중

`benchmark_how_to_read.md` 1-③과 `benchmark_selection.md`의 "공식 수치와 왜 다른가"가 A-1의 MoE 설명을 **확인된 원인처럼** 적고 있다. A-1 결과가 나오기 전까지는 "유력한 설명"이다. A-1 완료 시 확정하거나 철회한다.

---

## C. 결정 필요

### C-1. 기존 벤치 전체를 thinking on으로 재측정할 것인가

`benchmark_by_size.md` / `benchmark_by_quant.md`의 **모든 숫자가 thinking off 상태**다. 즉 추론 능력을 재지 않은 수치다.

- 재측정 비용: 5모델 × 4벤치, 생성 토큰 4~6배 → **며칠 단위**
- **A-1 결과를 보고 결정한다.** 왜곡이 크면 재측정, 작으면 문서에 단서만 달고 유지

---

## D. 측정 공백 (알고만 있으면 되는 것)

- **`--log_samples` 미저장** — 기존 실행분은 `eval/`에 samples가 없어 사후 분석 불가. **새 실행에는 항상 켠다**
- **q4_K_M의 IFEval·MMLU 자체 실행분 없음** — 동일 digest인 `gemma4:e4b` 실행분으로 대체. 점수는 비교 가능(그리디 디코딩), 실행시간은 불가
- **실행시간 상호 비교 불가** — `num_concurrent`가 모델별 6~16으로 다름
- **`OLLAMA_NUM_PARALLEL=16` 고정** — 스크립트가 모델별 `num_concurrent`와 무관하게 16으로 KV를 예약한다. 31b(20GB)에서 CPU 오프로딩을 유발해 실행시간 이상치(GSM8K 136분, MMLU 142분)의 원인일 가능성. `ollama ps`의 PROCESSOR 열로 확인 가능
- **미측정 능력** — 멀티모달, 롱컨텍스트, 에이전트/툴 사용

---

## 확정된 사실 (재확인 불필요)

- `reasoning_effort`는 `none` / `low` / `medium` / `high`를 모두 받는다
- thinking on에서도 최종 답은 `content`에 정상적으로 들어간다 (예산만 충분하면)
- 추론 텍스트는 `reasoning`으로 분리되므로 채점 대상 `content`는 오히려 짧아진다 → **답 추출 정규식 위험은 thinking on에서 오히려 줄어든다**
- 필요 생성 예산 실측: 26b high 3,686 토큰(완료) / 12b high는 4,096에서도 잘림 → **8192 필요**
- thinking on/off 생성량 비율: 26b 625 → 3,686 (**약 6배**), 12b 1,029 → 4,096+ (**4배 이상**)
