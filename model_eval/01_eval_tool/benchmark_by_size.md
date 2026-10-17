# Gemma4 벤치마크 — 모델 크기별

출처: `01_eval_tool/eval/*/*/results_*.json` (lm-evaluation-harness 0.4.13.dev)

> 읽는 법: [`benchmark_how_to_read.md`](./benchmark_how_to_read.md) · 태스크 선정 근거: [`benchmark_selection.md`](./benchmark_selection.md)

공통 옵션: `max_length=8192`, `max_gen_toks=1024`, `eos_string=<end_of_turn>`, `--apply_chat_template`, `--gen_kwargs reasoning_effort=none`
`num_concurrent`: 26b/31b = 6, 12b/e4b = 12, e2b = 16

---

## 대상 모델

| 모델 | 크기 |
|------|------:|
| `gemma4:e2b` | 7.2GB |
| `gemma4:e4b` | 9.6GB |
| `gemma4:12b` | 7.6GB |
| `gemma4:26b` | 18GB |
| `gemma4:31b` | 20GB |

---

## 종합 (단위 %)

| 모델 | GSM8K<br>strict | HumanEval<br>pass@1 | IFEval<br>prompt-strict | MMLU-gen<br>overall |
|------|------:|------:|------:|------:|
| `e2b` | 50.87 | 75.00 | 75.23 | 54.68 |
| `e4b` | 79.23 | 81.71 | 82.26 | 63.21 |
| `12b` | 94.84 | 93.90 | 88.35 | 68.49 |
| `26b` | 94.01 | 96.95 | 88.54 | 70.47 |
| `31b` | 96.59 | 98.17 | 90.57 | 80.76 |

---

## GSM8K

n = 1,319

| 모델 | strict-match | flexible-extract | 실행시간 |
|------|------:|------:|------:|
| `e2b` | 50.87 | 77.56 | 38분 |
| `e4b` | 79.23 | 87.72 | 48분 |
| `26b` | 94.01 | 93.86 | 47분 |
| `12b` | 94.84 | 94.77 | 76분 |
| `31b` | 96.59 | 96.51 | 136분 |

## HumanEval

n = 164 · `humaneval_instruct`

| 모델 | pass@1 | 실행시간 |
|------|------:|------:|
| `e2b` | 75.00 | 7분 |
| `e4b` | 81.71 | 8분 |
| `12b` | 93.90 | 10분 |
| `26b` | 96.95 | 8분 |
| `31b` | 98.17 | 45분 |

## IFEval

n = 541

| 모델 | prompt-strict | inst-strict | prompt-loose | inst-loose | 실행시간 |
|------|------:|------:|------:|------:|------:|
| `e2b` | 75.23 | 82.85 | 77.45 | 84.65 | 20분 |
| `e4b` | 82.26 | 87.17 | 83.92 | 88.73 | 35분 |
| `12b` | 88.35 | 91.73 | 90.02 | 93.05 | 40분 |
| `26b` | 88.54 | 91.85 | 90.57 | 93.53 | 27분 |
| `31b` | 90.57 | 92.93 | 92.42 | 94.72 | 69분 |

## MMLU generative

n = 14,042 · `exact_match` · 커스텀 답 추출(`mmlu_gen_custom`)

| 모델 | overall | STEM | humanities | social sci. | other | 실행시간 |
|------|------:|------:|------:|------:|------:|------:|
| `e2b` | 54.68 | 36.66 | 53.28 | 68.12 | 61.76 | 65분 |
| `e4b` | 63.21 | 45.70 | 60.23 | 77.64 | 71.19 | 69분 |
| `12b` | 68.49 | 50.71 | 69.69 | 80.44 | 72.87 | 80분 |
| `26b` | 70.47 | 42.47 | 73.30 | 86.25 | 78.98 | 58분 |
| `31b` | 80.76 | 65.05 | 82.91 | 91.65 | 82.68 | 142분 |

카테고리 샘플 수: STEM 3,153 / humanities 4,705 / social sciences 3,077 / other 3,107

---

## 주의

- 실행시간은 `num_concurrent`가 모델별로 달라 직접 비교 불가
- `e4b` = `e4b-it-q4_K_M` (동일 digest `4c27e0f5b5ad`) → [`benchmark_by_quant.md`](./benchmark_by_quant.md)

## 원본 경로

```
01_eval_tool/eval/<모델>/<태스크>/results_<타임스탬프>.json
01_eval_tool/eval/<모델>/<태스크>/samples_*.jsonl
01_eval_tool/eval/<모델>_<태스크>.log
```
