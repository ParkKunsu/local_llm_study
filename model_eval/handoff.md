# Ollama + lm-evaluation-harness 모델 평가 진행 상황

## 목표
로컬 Ollama로 서빙한 모델의 정확도를 lm-evaluation-harness로 평가하는 파이프라인을 구축하고, 채점 방식이 서로 다른 벤치마크를 하나씩 검증한다.

## 환경
- GPU: RTX 3090 (24GB)
- 서빙: Ollama (OpenAI 호환 엔드포인트 `http://localhost:11434/v1`)
- 평가 도구: lm-evaluation-harness 0.4.13.dev
- 대상 모델: gemma4:12b
- 구조: Ollama가 모델을 GPU에 올려 추론, lm-eval은 API 클라이언트로 문제 출제·채점

## 핵심 실행 옵션 (검증 완료)
```
--model local-chat-completions
--model_args model=<모델>,base_url=http://localhost:11434/v1/chat/completions,
             num_concurrent=4,tokenized_requests=False,max_length=8192,
             eos_string=<end_of_turn>,max_gen_toks=1024
--apply_chat_template
--gen_kwargs reasoning_effort=none
--log_samples
```

## 디버깅에서 배운 것 (중요)
평가 파이프라인 구축 중 마주친 문제와 해결책을 정리한다. 실제 MLOps에서 그대로 재현되는 흐름이다.

1. **chat-completions 백엔드는 `--apply_chat_template` 필수**
   - 없으면 `messages as list[dict]` 어서션 에러 발생. 이중 적용이 아니라 정상 절차.

2. **빈 응답 → 컨텍스트 길이 부족**
   - 기본 `max_length=2048`이면 5-shot 프롬프트가 컨텍스트를 다 채워 생성 공간이 없어짐.
   - `max_length=8192`로 확대해 해결.

3. **빈 응답의 진짜 원인 → gemma4의 reasoning 필드 분리**
   - gemma4는 추론 모델이라 답을 `reasoning` 필드로 빼고 `content`를 비우는 경우가 있음.
   - lm-eval은 `content`만 읽으므로 빈 응답으로 처리됨.
   - `--gen_kwargs reasoning_effort=none`으로 reasoning을 꺼서 `content`에 답이 담기게 해 해결.

4. **MMLU generative 답 추출 실패**
   - 모델은 정답을 맞히지만 `The correct answer is **D**.` 처럼 문장으로 답해 `exact_match` 실패.
   - 원본 태스크의 추출 정규식이 "첫 줄 전체"를 잡는 게 원인.
   - 태스크 폴더를 복사(`mmlu_gen_custom`)해 정규식을 `\\b([ABCD])\\b`로 수정, `--include_path`로 지정해 해결.
   - 주의: YAML 문자열에서는 백슬래시를 `\\b`(두 개)로 써야 파이썬에 단어경계 `\b`로 전달됨.

## 검증 완료된 태스크 (스모크 테스트 기준)
| 태스크 | 채점 방식 | 결과 | 비고 |
|--------|-----------|------|------|
| GSM8K | 답 숫자 추출 후 exact match | 0.95 | strict/flexible 모두 통과 |
| IFEval | 프로그램이 지시 준수 여부 검증 | 0.95~1.0 | langdetect, immutabledict 설치 필요 |
| MMLU generative | 문장에서 알파벳 답 추출 | 0.67 | 커스텀 정규식 필요 |

## 통합 스크립트
`scripts/run_all_eval.sh` — 모델명을 인자로 받아 세 태스크를 한 번에 전체 실행.

```bash
#!/bin/bash
# 실행: bash run_all_eval.sh <모델명>

export OPENAI_API_KEY=ollama

MODEL="$1"
if [ -z "$MODEL" ]; then
  echo "사용법: bash run_all_eval.sh <모델명>"
  exit 1
fi

BASE=~/work/01_study/01_ollama/01_eval_tool
MMLU_CUSTOM=${BASE}/mmlu_gen_custom
MODEL_ARGS="model=${MODEL},base_url=http://localhost:11434/v1/chat/completions,num_concurrent=4,tokenized_requests=False,max_length=8192,eos_string=<end_of_turn>,max_gen_toks=1024"

STAMP=$(date +%Y%m%d_%H%M%S)
OUTDIR=${BASE}/eval_results/full_${MODEL##*:}_${STAMP}

lm_eval --model local-chat-completions \
  --model_args ${MODEL_ARGS} \
  --tasks gsm8k,ifeval,mmlu_generative \
  --include_path ${MMLU_CUSTOM} \
  --apply_chat_template \
  --gen_kwargs reasoning_effort=none \
  --log_samples \
  --output_path ${OUTDIR}
```

### 결과 저장 구조
- 점수 요약(`results_*.json`): 세 태스크가 한 파일에 정리됨
- 상세 응답(`samples_*.jsonl`): 태스크별(MMLU는 과목별)로 분리 저장

## 남은 작업 / 다음 후보
- [ ] 통합 스크립트로 세 태스크 전체(limit 없이) 실행 → 진짜 점수 산출
- [ ] HumanEval (코드 생성, pass@k) — bigcode-evaluation-harness + 코드 실행 샌드박스 필요
- [ ] (선택) logprobs 기반 정통 객관식(표준 MMLU/HellaSwag/ARC) — vLLM 서빙으로 전환 시