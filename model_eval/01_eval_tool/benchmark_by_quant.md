# Gemma4 벤치마크 — 양자화 정밀도별 (e4b-it)

출처: `01_eval_tool/eval/e4b-it-*/*/results_*.json` (lm-evaluation-harness 0.4.13.dev)

> 읽는 법: [`benchmark_how_to_read.md`](./benchmark_how_to_read.md) · 태스크 선정 근거: [`benchmark_selection.md`](./benchmark_selection.md)

공통 옵션: `max_length=8192`, `max_gen_toks=1024`, `eos_string=<end_of_turn>`, `--apply_chat_template`, `--gen_kwargs reasoning_effort=none`
`num_concurrent`: 8

---

## 대상 변종

Ollama 매니페스트 기준 (10진 GB)

| 변종 | 크기 | bf16 대비 | digest |
|------|------:|------:|------|
| `e4b-it-bf16` | 16.0GB | 100% | `cbdeb708e200` |
| `e4b-it-q8_0` | 11.6GB | 73% | `62d767a4c82f` |
| `e4b-it-q4_K_M` | 9.6GB | 60% | `4c27e0f5b5ad` |
| `e4b-it-qat` | 6.1GB | 38% | `e8b6a059ba86` |

`gemma4:e4b`(= `latest`)와 `e4b-it-q4_K_M`은 digest 동일.

---

## 종합 (단위 %)

| 지표 | bf16 | q8_0 | q4_K_M | qat |
|------|------:|------:|------:|------:|
| GSM8K strict | 81.20 | 81.35 | 79.23 | 69.52 |
| GSM8K flexible | 89.76 | 90.07 | 87.72 | 89.46 |
| HumanEval pass@1 | 85.98 | 88.41 | 82.93 | 86.59 |
| IFEval prompt-strict | 82.26 | 83.36 | 82.26 | 80.78 |
| MMLU overall | 65.33 | 65.22 | 63.21 | 65.02 |
| 크기 | 16.0GB | 11.6GB | 9.6GB | 6.1GB |

---

## GSM8K

n = 1,319

| 변종 | strict | flexible | 실행시간 |
|------|------:|------:|------:|
| `bf16` | 81.20 | 89.76 | 79분 |
| `q8_0` | 81.35 | 90.07 | 57분 |
| `q4_K_M` | 79.23 | 87.72 | 47분 |
| `qat` | 69.52 | 89.46 | 46분 |

## HumanEval

n = 164 · `humaneval_instruct`

| 변종 | pass@1 | 실행시간 |
|------|------:|------:|
| `bf16` | 85.98 | 22분 |
| `q8_0` | 88.41 | 16분 |
| `q4_K_M` | 82.93 | 14분 |
| `qat` | 86.59 | 12분 |

## IFEval

n = 541

| 변종 | prompt-strict | inst-strict | prompt-loose | inst-loose | 실행시간 |
|------|------:|------:|------:|------:|------:|
| `bf16` | 82.26 | 87.29 | 84.10 | 89.33 | 55분 |
| `q8_0` | 83.36 | 87.89 | 85.21 | 89.57 | 39분 |
| `q4_K_M` | 82.26 | 87.17 | 83.92 | 88.73 | — |
| `qat` | 80.78 | 86.81 | 82.81 | 88.49 | 31분 |

## MMLU generative

n = 14,042 · `exact_match` · 커스텀 답 추출(`mmlu_gen_custom`)

| 변종 | overall | STEM | humanities | social sci. | other | 실행시간 |
|------|------:|------:|------:|------:|------:|------:|
| `bf16` | 65.33 | 47.48 | 63.72 | 79.36 | 72.00 | 71분 |
| `q8_0` | 65.22 | 47.26 | 63.78 | 79.10 | 71.87 | 53분 |
| `q4_K_M` | 63.21 | 45.70 | 60.23 | 77.64 | 71.19 | — |
| `qat` | 65.02 | 47.70 | 63.00 | 79.20 | 71.61 | 42분 |

카테고리 샘플 수: STEM 3,153 / humanities 4,705 / social sciences 3,077 / other 3,107

## 실행 속도 (bf16 대비 배수)

| 벤치마크 | bf16 | q8_0 | q4_K_M | qat |
|------|------:|------:|------:|------:|
| GSM8K | 79분 | 57분 (1.39×) | 47분 (1.66×) | 46분 (1.72×) |
| HumanEval | 22분 | 16분 (1.34×) | 14분 (1.52×) | 12분 (1.80×) |
| IFEval | 55분 | 39분 (1.40×) | — | 31분 (1.77×) |
| MMLU-gen | 71분 | 53분 (1.32×) | — | 42분 (1.69×) |

---

## 주의

- `q4_K_M`의 IFEval·MMLU는 동일 digest인 `gemma4:e4b` 실행분. `num_concurrent`가 달라 실행시간은 생략
- `qat` 크기 구성: 가중치 5.2GB + 부가 레이어 1.0GB

## 원본 경로

```
01_eval_tool/eval/
├── e4b-it-bf16/{gsm8k,humaneval_instruct,ifeval,mmlu_generative}/results_*.json
├── e4b-it-q8_0/{gsm8k,humaneval_instruct,ifeval,mmlu_generative}/results_*.json
├── e4b-it-q4_K_M/{gsm8k,humaneval_instruct}/results_*.json
├── e4b-it-qat/{gsm8k,humaneval_instruct,ifeval,mmlu_generative}/results_*.json
└── e4b/{gsm8k,humaneval,ifeval,mmlu_generative}/results_*.json   # = q4_K_M 동일 digest
```
