# 01_ollama — Ollama 서빙 + lm-eval 평가

gemma4 계열을 Ollama로 서빙하고 lm-evaluation-harness로 평가한다. 하드웨어·툴체인은 [README](./README.md#환경) 참조.

```
01_eval_tool/
  scripts/run_bench.sh          모델×벤치 실행 (서버 자동 기동 로직 포함)
  lm-evaluation-harness/        editable 설치됨 — 수정 시 env 전역 반영
  mmlu_gen_custom/              답 추출 정규식 커스터마이징 태스크
  eval/<모델>/<태스크>/          결과 원본
  benchmark_*.md                결과 문서
98_trouble_shooting/            디버깅 기록
handoff.md                      진행 상황 (GPU 1대 기준으로 쓰여 있음 — 실제 2대)
```

## Ollama 운영

- systemd 서비스(uid 999), 바이너리 `/usr/local/bin/ollama`, 모델 `/usr/share/ollama/.ollama/models` (**90GB**)
- env(`OLLAMA_CONTEXT_LENGTH`, `OLLAMA_NUM_PARALLEL` 등)를 바꾸려면 `sudo systemctl stop ollama` 후 사용자 권한으로 재기동 — `scripts/run_bench.sh`에 그 로직이 있다
- **KV 캐시 = `num_ctx` × `OLLAMA_NUM_PARALLEL`.** 스크립트는 NUM_PARALLEL=16 고정이라 큰 모델에서 VRAM을 낭비하고 CPU 오프로딩을 유발한다 → `ollama ps`의 PROCESSOR 열이 `100% GPU`인지 확인
- 실행시간은 모델별 `num_concurrent`가 6~16으로 달라 **직접 비교 불가**

## lm-eval 함정

- `local-chat-completions`에는 `--apply_chat_template` **필수** (없으면 messages 어서션 에러)
- **thinking on일 때 `content`가 비는 건 파서 문제가 아니라 생성 잘림이다** — 추론이 토큰 예산을 다 먹고 답을 뱉기 전에 끝난 것. 처방은 `max_gen_toks` 확대(thinking on이면 **8192** 필요, 생성량이 4~6배). `openai_completions.py:219` 폴백 패치는 불필요
- 그 오진 때문에 **기존 벤치는 전부 `--gen_kwargs reasoning_effort=none`(thinking off)** 로 측정됐다 → **추론 능력을 재지 않은 수치**다. 해석할 때 반드시 감안할 것
- `tokenized_requests=False`라 컨텍스트 초과가 **에러 없이 조용히 잘린다** (로그: `Context + generation length is not checked`)
- `max_length`는 임계값 파라미터 — 프롬프트+생성이 들어가기만 하면 더 키워도 점수는 불변. 현재 태스크 최대 소요 ~2.5k, 설정 8192로 충분
- `--log_samples` 없이 돌린 실행분은 `eval/`에 samples가 없어 사후 분석이 불가능하다. **새 실행에는 항상 켤 것**
- MMLU generative는 원본 정규식이 문장형 응답에서 실패해 `mmlu_gen_custom`으로 대체 (YAML에선 백슬래시를 `\\b`로 이스케이프)

## 결과 해석

**점수를 인용하기 전에 [`benchmark_how_to_read.md`](./01_eval_tool/benchmark_how_to_read.md)와 [`benchmark_open_issues.md`](./01_eval_tool/benchmark_open_issues.md)를 먼저 본다.** 후자에 미검증 항목이 정리돼 있다 — 특히 **26b STEM 저하의 원인(A-1)은 아직 가설이다.**

- n이 태스크마다 30배 차이난다 (MMLU 14,042 ↔ HumanEval 164). **HumanEval은 6.5%p 미만 차이가 전부 노이즈**, GSM8K는 12b에서 포화해 상위 모델을 변별하지 못한다
- `gemma4:26b` = **`26B A4B` MoE**(총 25.2B / 활성 4B, 128 전문가 중 8개). thinking off면 **지식은 26B급, 추론은 4B급** — STEM에서 12b에 8.2%p 지는 게 이 때문
- 공식 점수는 [ai.google.dev 모델 카드](https://ai.google.dev/gemma/docs/core/model_card_4?hl=ko)를 본다. **ollama 라이브러리 페이지는 12B 열이 빠진 축약본**
- 태스크 선정 근거·공식 수치와 다른 이유는 [`benchmark_selection.md`](./01_eval_tool/benchmark_selection.md)
