# model_eval — Gemma4 로컬 서빙·평가

Ollama로 서빙한 Gemma4(e2b / e4b / 12b / 26b / 31b, e4b는 양자화 4종)를 [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)로 평가·비교한 기록.

## 결과 요약

단위 %, **전부 thinking off(`reasoning_effort=none`)로 측정** → 추론 능력을 잰 수치가 아니다.

| 모델 | GSM8K strict<br>n=1,319 | HumanEval pass@1<br>n=164 | IFEval prompt-strict<br>n=541 | MMLU-gen overall<br>n=14,042 |
|------|------:|------:|------:|------:|
| `e2b` | 50.87 | 75.00 | 75.23 | 54.68 |
| `e4b` | 79.23 | 81.71 | 82.26 | 63.21 |
| `12b` | 94.84 | 93.90 | 88.35 | 68.49 |
| `26b` | 94.01 | 96.95 | 88.54 | 70.47 |
| `31b` | 96.59 | 98.17 | 90.57 | 80.76 |
| **두 모델 비교에 필요한 차이** | 2.3%p | 6.5%p | 4.3%p | 1.1%p |

마지막 행(95% 기준)보다 작은 차이는 노이즈로 보고 해석하지 않는다. 태스크별 상세·양자화 비교는 [`benchmark_by_size.md`](./01_eval_tool/benchmark_by_size.md) · [`benchmark_by_quant.md`](./01_eval_tool/benchmark_by_quant.md), 읽는 법은 [`benchmark_how_to_read.md`](./01_eval_tool/benchmark_how_to_read.md).

### 읽기 전에

- 실행시간은 모델별 `num_concurrent`가 6~16으로 달라 **직접 비교 불가**
- `26b`는 MoE(총 25.2B / 활성 4B). MMLU STEM이 12b보다 8.2%p 낮은데, **원인은 미검증 가설**이다 → [`benchmark_open_issues.md` A-1](./01_eval_tool/benchmark_open_issues.md)
- `eval/`에는 `results_*.json`과 `.log`만 있고 `samples_*.jsonl`은 없다 (`--log_samples` 없이 돌린 실행분이라 사후 응답 분석 불가)

### 정정된 오진

`handoff.md`와 `98_trouble_shooting/new.md` §3은 "빈 응답 = gemma4가 답을 `reasoning` 필드로 빼서"라고 적고 있으나 **틀렸다.** 추론이 토큰 예산을 다 먹고 잘린 것이며 올바른 처방은 `max_gen_toks` 확대다. 근거는 [`benchmark_open_issues.md` B-1](./01_eval_tool/benchmark_open_issues.md). 이 오진 때문에 위 수치가 모두 thinking off다.

## 환경

| 항목 | 내용 |
|------|------|
| GPU | RTX 3090 ×2 (24GB), compute capability 8.6 |
| 서빙 | Ollama (OpenAI 호환 `http://localhost:11434/v1`) |
| 평가 | lm-evaluation-harness 0.4.13.dev0 — 아래 [사용 도구](#사용-도구) |
| 실행 환경 | conda env `llm` (py3.12, torch 2.13.0+cu130) |

## 사용 도구

| 도구 | 쓰임 | 버전·위치 |
|------|------|------|
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | **모든 수치의 평가 도구.** 5개 모델 × GSM8K·HumanEval·IFEval·MMLU-gen | `97a5e2c710e2b56b9dd48f367bb6fe87bbb2c176` (2026-06-25). 로컬 수정 없음. 저장소에는 미포함 |
| [Ollama](https://ollama.com) | 모델 서빙 (`local-chat-completions`로 연결) | 모델 목록: [`gemma4_model_list.md`](./gemma4_model_list.md) |
| [bigcode-evaluation-harness](https://github.com/bigcode-project/bigcode-evaluation-harness) | HumanEval용으로 검토만 했고 **쓰지 않았다** (HF 직접 로드 전제 → Ollama API 연결 곤란). HumanEval도 lm-eval로 측정 | 미포함. [`human_eval_ts.md` §0](./98_trouble_shooting/human_eval_ts.md) |

고정한 커밋은 로컬 클론의 reflog로 확인했다: 2026-07-05 10:34 clone 이후 HEAD가 한 번도 바뀌지 않았고, 첫 평가(07-05)부터 마지막(08-09)까지 같은 커밋이다. 단, 결과 JSON의 `git_hash`는 `None`이라 **결과 파일 자체에는 커밋이 기록돼 있지 않다.**

## 구성

| 경로 | 내용 |
|------|------|
| `01_eval_tool/benchmark_*.md` | 결과·해석·태스크 선정 근거·미해결 항목 |
| `01_eval_tool/eval/` | 결과 원본 (`<모델>/<태스크>/results_*.json`, `<모델>_<태스크>.log`) |
| `01_eval_tool/scripts/` | `run_bench.sh`(벤치 1개 × 모델 N개), `run_model.sh`(모델 1개 × 벤치 N개), `run_all.sh`(전체) |
| `01_eval_tool/mmlu_gen_custom/` | MMLU generative 답 추출 정규식을 고친 태스크 |
| `01_eval_tool/humaneval_custom/` | HumanEval 변형 태스크 |
| `98_trouble_shooting/` | 디버깅 기록 (증상 → 원인 → 해결 → 교훈) |
| `CLAUDE.md` | lm-eval·Ollama 운영 함정 모음 |

## 재현

```bash
git clone https://github.com/EleutherAI/lm-evaluation-harness 01_eval_tool/lm-evaluation-harness
git -C 01_eval_tool/lm-evaluation-harness checkout 97a5e2c7
pip install -e 01_eval_tool/lm-evaluation-harness   # + langdetect immutabledict (IFEval)

bash 01_eval_tool/scripts/run_bench.sh -l          # 벤치/모델 목록
bash 01_eval_tool/scripts/run_bench.sh -n 5 gsm8k  # 5문제 스모크
```

- 스크립트의 `BASE=~/work/01_study/01_ollama/01_eval_tool`는 작성 당시 경로다. 이 저장소 위치에 맞게 고칠 것
- `run_bench.sh`는 Ollama 서버를 직접 기동한다 (`sudo systemctl stop ollama` 후 사용자 권한으로 재기동). 동작을 확인하려면 `--dry-run`
- 새 실행에는 `-s`(samples 저장)를 켤 것

## 라이선스

`mmlu_gen_custom/`, `humaneval_custom/`은 lm-evaluation-harness(MIT, © EleutherAI)의 태스크를 복사·수정한 것이다.
