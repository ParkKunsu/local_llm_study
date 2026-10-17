# Ollama + lm-evaluation-harness 트러블슈팅 기록

Ollama로 서빙한 gemma4:12b를 lm-evaluation-harness로 평가하며 마주친 문제와 해결 과정을 순서대로 정리한다. 각 항목은 **증상 → 원인 → 해결 → 교훈** 구조로 기록한다.

---

## 1. `messages as list[dict]` 어서션 에러

**증상**
```
AssertionError: LocalChatCompletion expects messages as list[dict].
If you see this error, ensure --apply_chat_template is set or upstream code formats messages correctly.
```

**원인**
`local-chat-completions` 백엔드는 입력을 OpenAI chat 포맷(`messages` 리스트)으로 변환해야 하는데, 그 변환을 `--apply_chat_template`가 담당한다. 이 옵션이 없으면 프롬프트가 문자열로 남아 어서션에서 터진다.

**해결**
`--apply_chat_template`를 항상 포함한다.

**교훈**
chat-completions 계열에서 `--apply_chat_template`는 "이중 적용"이 아니라 필수 절차다. Ollama 서버가 템플릿을 씌우는 것과 별개로, lm-eval이 API 요청의 messages 배열을 만드는 데 필요하다.

---

## 2. 응답이 비어서 점수 0 (1차 원인: 컨텍스트 길이)

**증상**
- 점수가 strict/flexible 모두 정확히 0.00
- samples 파일의 `resps`가 `[['']]` (빈 문자열)

**원인**
로그에 `Using max length 2048 - 1`. 기본 컨텍스트가 2048로 잡혀, GSM8K 5-shot 프롬프트(예시 5개 + 문제)가 컨텍스트를 거의 다 채워 생성할 토큰 공간이 남지 않았다.

**해결**
`model_args`에 `max_length=8192` 추가. 응답 시간이 4.7초 → 12초로 늘며 실제 생성이 시작됨(점수 0 → 0.05로 일부 개선).

**교훈**
빈 응답이 나오면 먼저 컨텍스트 길이를 의심한다. lm-eval의 `max_length`는 "여기까지 보내도 된다"는 기준일 뿐, 실제 처리는 서버가 하므로 서버 컨텍스트(`num_ctx`)도 함께 고려해야 한다.

---

## 3. 응답이 여전히 비어서 점수 낮음 (진짜 원인: reasoning 필드 분리)

**증상**
- `max_length` 확대 후에도 대부분 응답이 비고 점수가 0.05에 머묾
- curl로 Ollama에 직접 요청하면 정상 응답이 옴 → Ollama 자체는 정상

**원인**
Ollama 응답 JSON을 직접 확인한 결과, gemma4는 추론 모델이라 답을 `reasoning` 필드에 넣고 `content`를 비우는 경우가 있었다. lm-eval은 `content`만 읽으므로 빈 응답으로 처리됨.

응답 구조 예시:
```json
"message": {
  "content": "",              // lm-eval이 읽는 필드 (비어있음)
  "reasoning": "... #### 18"   // 실제 답이 여기 있음
}
```

**해결**
1. `reasoning_effort: "none"`을 주고 curl 재요청 → `reasoning` 필드가 사라지고 `content`에 답이 담기는 것 확인
2. lm-eval에 `--gen_kwargs reasoning_effort=none` 추가
3. 결과: 점수 0.05 → **0.95**, 응답 시간도 12초 → 4.3초로 감소(불필요한 reasoning 생성 제거)

**교훈**
- 원인 격리를 위해 curl로 서버에 직접 요청해보는 게 결정적이었다.
- 추론 모델(reasoning model)을 평가할 때는 답이 `content`가 아닌 `reasoning` 필드로 새는지 반드시 확인한다.

---

## 4. IFEval `ModuleNotFoundError: No module named 'langdetect'`

**증상**
IFEval 실행 시 태스크 로드 단계에서 `langdetect` 모듈 없음 에러.

**원인**
IFEval 채점에 필요한 의존성 패키지가 미설치 상태.

**해결**
```bash
pip install langdetect immutabledict
```
`immutabledict`도 함께 필요하므로 미리 같이 설치한다.

**교훈**
태스크마다 고유한 채점 의존성이 있을 수 있다. 태스크 로직이 아니라 단순 패키지 누락인 경우가 많으니 에러 메시지의 모듈명을 그대로 설치한다.

---

## 5. MMLU generative 전 과목 점수 0 (답 추출 실패)

**증상**
- 57개 과목 전부 exact_match 0
- 응답: `'The correct answer is **D**.'` / 정답: `'D'` → 모델은 맞혔으나 추출 실패
- `filtered_resps`가 문장 전체를 담고 있음

**원인**
generative 태스크의 답 추출 정규식이 "첫 줄 전체"(`^(.*?)(?=\n|$)`)를 잡도록 되어 있어, 문장 전체를 답으로 간주하고 정답 알파벳과 비교해 실패.

**해결**
1. 원본은 read-only 관행이므로 태스크 폴더를 복사:
   ```bash
   cp -r .../lm_eval/tasks/mmlu/generative .../mmlu_gen_custom
   ```
2. `_default_template_yaml`의 추출 정규식을 문장 속 알파벳만 뽑도록 수정:
   ```yaml
   regex_pattern: "\\b([ABCD])\\b"
   ```
3. 실행 시 `--include_path .../mmlu_gen_custom`로 커스텀 태스크 지정
4. 결과: 전 과목 0 → 전체 **0.67**

**교훈**
- instruct/추론 모델은 `Answer:` 신호를 무시하고 문장으로 답하는 경향이 있어, 원본 태스크의 추출 정규식과 자주 미스매치가 난다.
- 채점이 안 될 때는 모델 출력을 바꾸기보다 추출 로직(정규식)을 견고하게 고치는 편이 더 안정적이다.

---

## 6. 커스텀 정규식이 여전히 매칭 실패 (`[invalid]`)

**증상**
정규식을 `\b([ABCD])\b`로 고쳤는데도 `filtered_resps`가 `[invalid]`.

**원인**
`sed`로 넣을 때 백슬래시가 하나(`\b`)만 들어갔다. YAML 문자열 안에서 `\b`는 백스페이스 문자로 해석돼 단어 경계로 동작하지 않는다.

**해결**
YAML에서는 백슬래시를 두 개로:
```yaml
regex_pattern: "\\b([ABCD])\\b"
```
`sed`로 넣을 때는 이스케이프가 더 겹쳐 `\\\\b`로 작성해야 파일에 `\\b`로 저장된다.

**교훈**
정규식을 YAML에 넣을 때는 백슬래시 이스케이프 단계를 항상 확인한다. YAML 파싱 → 파이썬 전달 과정에서 백슬래시가 한 단계씩 소모된다.

---

## 참고: 무해한 경고/메시지 (무시 가능)
- `--limit SHOULD ONLY BE USED FOR TESTING` — 스모크 테스트에서 limit 사용 시 정상 경고
- `fatal: ... 깃 저장소가 아닙니다: .git` — git hash 기록 시도 실패일 뿐 평가에 영향 없음
- `Warning: You are sending unauthenticated requests to the HF Hub` — HF 토큰 미설정 경고, 공개 데이터셋은 그대로 다운로드됨
- `Cannot determine EOS string ...` — `eos_string`을 model_args에 명시하면 사라짐

---

## 최종 검증 결과 요약
| 태스크 | 채점 방식 | 결과 | 필요했던 조치 |
|--------|-----------|------|----------------|
| GSM8K | 답 숫자 추출 후 exact match | 0.95 | max_length, reasoning_effort=none |
| IFEval | 지시 준수 프로그램 검증 | 0.95~1.0 | langdetect, immutabledict 설치 |
| MMLU generative | 문장에서 알파벳 추출 | 0.67 | 커스텀 정규식 + include_path |