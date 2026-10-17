# model_eval — Gemma4 로컬 서빙·평가

Ollama로 서빙한 Gemma4(e2b / e4b / 12b / 26b / 31b, e4b는 양자화 4종)를 **GSM8K · IFEval · MMLU generative · HumanEval** 네 벤치마크로 평가·비교한 기록. 평가 프레임워크는 [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

## 환경

| 항목 | 내용 |
|------|------|
| GPU | RTX 3090 ×2 (24GB), compute capability 8.6. 평가용 Ollama는 [실행 방식](#실행-방식)의 스크립트 기준 GPU 1대 |
| 서빙 | Ollama (OpenAI 호환 `http://localhost:11434/v1`) |
| 평가 | lm-evaluation-harness 0.4.13.dev0 — 아래 [평가별 사용 도구](#평가별-사용-도구) |
| 실행 환경 | conda env `llm` (py3.12, torch 2.13.0+cu130) |

## 왜 이 네 벤치마크인가

목적은 모델의 절대 성능 순위가 아니라 **평가 방법론 자체를 익히면서 크기별·양자화별 상대 비교**를 하는 것이었다. 그래서 두 축으로 골랐다. 공식 모델 카드의 벤치 목록과 겹치지 않는 이유 등 상세 근거는 [`benchmark_selection.md`](./01_eval_tool/benchmark_selection.md).

**① 능력 축 — 서로 다른 영역을 커버**

| 벤치마크 | 보는 능력 | 비고 |
|------|------|------|
| GSM8K | 수학 추론 (초등~중등 서술형) | 소형 모델 비교의 하한선·베이스라인. 단 12b에서 포화(12b 94.84 / 26b 94.01 / 31b 96.59)해 상위 모델은 변별하지 못한다 |
| IFEval | 지시 이행 (형식·제약을 지키는가) | |
| MMLU generative | 폭넓은 지식 (57개 과목) | |
| HumanEval | 코드 생성 | |

**② 채점 방식 축 — 전부 다르게**

| 벤치마크 | 채점 방식 |
|------|------|
| GSM8K | 생성문에서 답 숫자 추출 → exact match |
| IFEval | 프로그램이 지시 준수 여부를 직접 검증 (정답 없음) |
| MMLU generative | 생성문에서 알파벳 답 추출 (정규식 커스터마이징 필요) |
| HumanEval | 생성 코드를 실제 실행해 테스트 통과 여부로 판정 (pass@k) |

채점 방식이 겹치지 않게 고른 것이 핵심이다. 방식마다 다른 문제가 나왔다: chat-completions 백엔드의 `--apply_chat_template` 필수, 문장형 응답에서 답 추출 정규식 실패, 코드 실행 채점의 `HF_ALLOW_CODE_EVAL` 안전장치, 빈 응답(생성 잘림, [정정된 오진](#정정된-오진)). → [`98_trouble_shooting/`](./98_trouble_shooting/)

**환경 제약.** Ollama가 logprobs를 제대로 주지 않아 logprobs 기반 객관식(표준 MMLU 등)은 돌리지 못했고, 그래서 MMLU는 generative 방식으로 우회했다. logprobs 기반 평가는 vLLM 서빙으로 넘어간 뒤의 과제다.

## 평가별 사용 도구

| 벤치마크 | lm-eval 태스크 | 데이터셋 | n | 채점 구현·의존성 |
|------|------|------|------:|------|
| GSM8K | `gsm8k` | `openai/gsm8k` (main) | 1,319 | 정규식 필터 두 가지 — strict(`#### N`) / flexible(숫자 추출) → `exact_match` |
| IFEval | `ifeval` | `google/IFEval` | 541 | lm-eval 내장 규칙 검증기. `langdetect`, `immutabledict`, `nltk`(punkt) 필요 |
| MMLU generative | `mmlu_generative` → 커스텀 [`mmlu_gen_custom`](./01_eval_tool/mmlu_gen_custom/) | `cais/mmlu` (57과목) | 14,042 | `exact_match`. 원본의 답 추출 정규식 `^(.*?)(?=\n\|$)`(첫 줄 전체)를 `\b([ABCD])\b`로 교체 |
| HumanEval | `humaneval_instruct` (커스텀 [`humaneval_custom`](./01_eval_tool/humaneval_custom/): 원본에서 `utils.py`의 코드 추출 필터 한 곳만 교체) | `openai/openai_humaneval` | 164 | HF `evaluate`의 `code_eval`로 코드 실행 → pass@k. `HF_ALLOW_CODE_EVAL=1` + `--confirm_run_unsafe_code` |

HumanEval은 통상 [bigcode-evaluation-harness](https://github.com/bigcode-project/bigcode-evaluation-harness)로 돌리지만, HF 모델 직접 로드를 전제로 해서 Ollama API에 붙이기 어렵다. 받아서 설치까지 했으나 **실행하지 않고** lm-eval로 전환했다 ([구성 과정](#01_eval_tool-구성-과정) · [`human_eval_ts.md` §0](./98_trouble_shooting/human_eval_ts.md)).

**공통 스택**

| 도구 | 쓰임 |
|------|------|
| [Ollama](https://ollama.com) | 모델 서빙. OpenAI 호환 `/v1/chat/completions`. 모델 목록: [`gemma4_model_list.md`](./gemma4_model_list.md) |
| lm-evaluation-harness | 평가 프레임워크. `local-chat-completions` 백엔드(`requests`/`aiohttp`, `tenacity` 재시도) + `--apply_chat_template` |
| Hugging Face `datasets` | 위 데이터셋을 HF Hub에서 다운로드 |
| Hugging Face `evaluate` | HumanEval의 `code_eval` 메트릭 |
| `curl` | 서버에 직접 요청해 원인을 격리하는 디버깅 |
| `gpustat`, `nvitop` | GPU 사용량 모니터링 (설치 기록 기준) |

공통 옵션: `max_length=8192`, `max_gen_toks=1024`, `eos_string=<end_of_turn>`, `--gen_kwargs reasoning_effort=none`. HumanEval만 `reasoning_effort=none,until=[]`를 쓴다 (`until`이 코드를 첫 줄에서 끊는 문제, [`human_eval_ts.md` §2](./98_trouble_shooting/human_eval_ts.md)).

**lm-evaluation-harness 버전.** 0.4.13.dev0, 커밋 `97a5e2c710e2b56b9dd48f367bb6fe87bbb2c176` (2026-06-25). 로컬 수정 없음, 이 저장소에는 미포함. 로컬 클론의 reflog로 확인했다: 2026-07-05 10:34 clone 이후 HEAD가 한 번도 바뀌지 않았고, 첫 평가(07-05)부터 마지막(08-09)까지 같은 커밋이다. 단, 결과 JSON의 `git_hash`는 `None`이라 **결과 파일 자체에는 커밋이 기록돼 있지 않다.**

## 01_eval_tool 구성 과정

`01_eval_tool/` 아래에 평가 도구를 받아 두고, 그 위에 커스텀 태스크와 실행 스크립트를 얹었다. 날짜는 git reflog·conda 이력으로 확인한 값이고, 나머지는 셸 히스토리와 파일 diff 기준이다.

### 받은 것

| 경로 | 출처 | 받은 방법 | 평가에서의 역할 |
|------|------|------|------|
| `lm-evaluation-harness/` | EleutherAI/lm-evaluation-harness `97a5e2c7` | `git clone --depth 1` (2026-07-05) → `pip install -e ".[api]"` | **모든 수치를 낸 평가 프레임워크.** editable 설치라 여기서 고친 코드는 `llm` env 전역에 반영된다 |
| `bigcode-evaluation-harness/` | bigcode-project/bigcode-evaluation-harness `8fc5bae` (2025-07-22) | `git clone` (2026-07-11) → editable 설치 (`bigcode_eval 0.0.0`) | HumanEval용으로 받았으나 **실행하지 않았다.** 실행 흔적도, 이 도구로 낸 결과도 없다 |
| `mmlu_gen_custom/` | lm-eval `tasks/mmlu/generative`를 복사 | `cp -r` 후 `_default_template_yaml`의 답 추출 정규식 **한 줄** 교체 | MMLU generative 측정 |
| `humaneval_custom/` | lm-eval `tasks/humaneval`을 복사 | `cp -r` 후 `utils.py`의 `build_predictions_instruct` 교체. `humaneval_instruct.yaml`은 원본과 동일 | HumanEval 측정 |
| `scripts/` | 직접 작성 | — | Ollama 기동 + 모델 × 벤치 실행 |
| `eval/` | 평가 산출물 | `lm_eval --output_path` | 결과 원본 |

`lm-evaluation-harness/`와 `bigcode-evaluation-harness/`는 서드파티 클론이라 이 저장소에 넣지 않았다.

### 구축 순서

| # | 한 일 | 내용 |
|--:|------|------|
| 1 | 모델 받기 | `ollama pull gemma4:e2b` · `12b` · `26b` · `31b`. e4b 양자화 변종은 [`benchmark_by_quant.md`](./01_eval_tool/benchmark_by_quant.md) |
| 2 | lm-eval 받기 (07-05 10:34) | `git clone --depth 1 https://github.com/EleutherAI/lm-evaluation-harness` |
| 3 | conda env 생성 (07-05 10:36) | `conda create -n llm python=3.12` |
| 4 | lm-eval 설치 | `pip install -e ".[api]"` — `api` extra가 OpenAI 호환 API 백엔드(`local-chat-completions`)를 켠다 |
| 5 | IFEval 의존성 | `pip install langdetect immutabledict` ([`new.md` §4](./98_trouble_shooting/new.md)) |
| 6 | MMLU 커스텀 태스크 | 원본 정규식 `^(.*?)(?=\n\|$)`가 `The correct answer is **D**.` 같은 문장형 응답에서 전 과목 0점 → `\b([ABCD])\b`로 교체 ([`new.md` §5–6](./98_trouble_shooting/new.md)) |
| 7 | bigcode 받기 (07-11 13:07) | `git clone` + editable 설치 후 HumanEval에 쓰려 했으나 Ollama API에 붙이기 어려워 곧바로 lm-eval의 `humaneval` 태스크로 전환 ([`human_eval_ts.md` §0](./98_trouble_shooting/human_eval_ts.md)) |
| 8 | HumanEval 커스텀 태스크 | 원본 필터는 응답에서 첫 백틱 **앞**을 취하는데 gemma4는 백틱으로 바로 시작해 코드가 통째로 사라졌다 → 코드블록 **안**의 코드를 꺼내도록 교체. 5문제 스모크 pass@1 0 → 1.0 ([`human_eval_ts.md` §3](./98_trouble_shooting/human_eval_ts.md)) |
| 9 | 실행 자동화 | [`scripts/run_bench.sh`](./01_eval_tool/scripts/run_bench.sh) |

### 실행 방식

`bash scripts/run_bench.sh <벤치> [모델…]` — 벤치마크 하나를 여러 모델에 순서대로 돌린다.

- Ollama가 안 떠 있으면 직접 기동한다: `CUDA_VISIBLE_DEVICES=${GPU:-0}`(GPU 1대), `OLLAMA_CONTEXT_LENGTH=8192`, `OLLAMA_NUM_PARALLEL=16`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_VULKAN=0`
- 모델별 동시 요청 수 `num_concurrent`: 26b·31b = 6, 12b·e4b = 12, e2b = 16, 그 외(e4b 양자화 변종) = 8
- 산출물: `eval/<모델>/<벤치>/results_*.json`, 실행 로그 `eval/<모델>_<벤치>.log`. `samples_*.jsonl`은 `-s`를 줄 때만 저장된다
- 스크립트가 내부에서 호출하는 명령 (HumanEval은 `--include_path humaneval_custom`, `--confirm_run_unsafe_code`, `HF_ALLOW_CODE_EVAL=1` 추가):

```bash
OPENAI_API_KEY=ollama lm_eval --model local-chat-completions \
  --model_args model=gemma4:12b,base_url=http://localhost:11434/v1/chat/completions,num_concurrent=12,tokenized_requests=False,max_length=8192,eos_string=<end_of_turn>,max_gen_toks=1024 \
  --tasks gsm8k --apply_chat_template --gen_kwargs reasoning_effort=none --output_path <임시 폴더>
```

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

## 구성

| 경로 | 내용 |
|------|------|
| `01_eval_tool/benchmark_*.md` | 결과·해석·태스크 선정 근거·미해결 항목 |
| `01_eval_tool/eval/` | 결과 원본 (`<모델>/<태스크>/results_*.json`, `<모델>_<태스크>.log`) |
| `01_eval_tool/scripts/` | `run_bench.sh`(벤치 1개 × 모델 N개), `run_model.sh`(모델 1개 × 벤치 N개), `run_all.sh`(전체) |
| `01_eval_tool/mmlu_gen_custom/` | MMLU generative 답 추출 정규식을 고친 태스크 |
| `01_eval_tool/humaneval_custom/` | HumanEval 코드 추출 필터를 고친 태스크 |
| `98_trouble_shooting/` | 디버깅 기록 (증상 → 원인 → 해결 → 교훈) |
| `CLAUDE.md` | lm-eval·Ollama 운영 함정 모음 |

## 재현

```bash
conda create -n llm python=3.12 && conda activate llm
git clone https://github.com/EleutherAI/lm-evaluation-harness 01_eval_tool/lm-evaluation-harness
git -C 01_eval_tool/lm-evaluation-harness checkout 97a5e2c7
pip install -e "01_eval_tool/lm-evaluation-harness[api]"
pip install langdetect immutabledict                # IFEval
ollama pull gemma4:12b                              # 평가할 모델

bash 01_eval_tool/scripts/run_bench.sh -l          # 벤치/모델 목록
bash 01_eval_tool/scripts/run_bench.sh -n 5 gsm8k  # 5문제 스모크
```

- 스크립트의 `BASE=~/work/01_study/01_ollama/01_eval_tool`는 작성 당시 경로다. 이 저장소 위치에 맞게 고칠 것
- `run_bench.sh`는 Ollama 서버를 직접 기동한다 (`sudo systemctl stop ollama` 후 사용자 권한으로 재기동). 동작을 확인하려면 `--dry-run`
- 새 실행에는 `-s`(samples 저장)를 켤 것

## 라이선스

`mmlu_gen_custom/`, `humaneval_custom/`은 lm-evaluation-harness(MIT, © EleutherAI)의 태스크를 복사·수정한 것이다.
