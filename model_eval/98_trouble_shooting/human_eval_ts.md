# HumanEval (lm-evaluation-harness + Ollama) 트러블슈팅 기록

Ollama로 서빙한 gemma4 모델을 lm-evaluation-harness의 `humaneval_instruct` 태스크로 평가하며 마주친 문제와 해결 과정. **증상 → 원인 → 해결 → 교훈** 순으로 정리한다.

HumanEval은 앞선 GSM8K/IFEval/MMLU와 채점 축이 다르다. **모델이 생성한 코드를 실제로 실행해 테스트 통과 여부(pass@k)로 채점**하므로, 생성·추출·실행 세 단계 모두가 맞아떨어져야 점수가 나온다. 세 단계 각각에서 문제가 하나씩 터졌다.

---

## 0. 도구 선택 — bigcode-harness가 아니라 lm-eval

**상황**
HumanEval은 통상 `bigcode-evaluation-harness`로 돌리지만, 이 도구는 HuggingFace 모델 직접 로드를 전제로 해서 Ollama의 OpenAI 호환 API를 바로 붙이기 어렵다.

**해결**
lm-evaluation-harness에도 `humaneval` 계열 태스크가 있고 코드 실행 채점(`code_eval`)을 지원한다. 기존에 검증된 파이프라인(`local-chat-completions`, `reasoning_effort=none`, `max_length=8192` 등)을 그대로 재사용할 수 있어 lm-eval로 진행했다.

**태스크 선택**
- `humaneval` (base 모델용) → **사용 불가**. 함수 시그니처만 주고 이어서 채우게 하는 방식이라 chat 모델과 안 맞음
- `humaneval_instruct` (instruct 모델용) → **채택**. gemma4가 chat 모델이므로 이쪽

---

## 1. `ValueError: HF_ALLOW_CODE_EVAL` — 코드 실행 차단

**증상**
```
ValueError:
The "code_eval" metric executes untrusted model-generated code in Python.
...
set the environment variable HF_ALLOW_CODE_EVAL="1"
```

**원인**
HumanEval 채점은 모델이 만든 코드를 실제 실행한다. lm-eval의 `--confirm_run_unsafe_code` 플래그만으로는 부족하고, 내부적으로 쓰는 HuggingFace `evaluate` 라이브러리가 **별도로** `HF_ALLOW_CODE_EVAL=1` 환경변수를 요구한다.

**해결**
스크립트 상단에 환경변수 추가 (플래그와 **둘 다** 필요):
```bash
export HF_ALLOW_CODE_EVAL=1
```
```bash
lm_eval ... --confirm_run_unsafe_code
```

**교훈**
안전장치가 두 겹으로 걸려 있다. lm-eval 레벨(플래그)과 evaluate 라이브러리 레벨(환경변수)을 모두 통과해야 한다. 경고 문구대로 원칙적으로는 샌드박스 실행이 안전하지만, HumanEval은 잘 알려진 벤치마크 문제라 로컬 실행이 관행적으로 허용된다.

---

## 2. pass@1 = 0 (1차 원인: `until`이 코드를 첫 줄에서 끊음)

**증상**
- pass@1이 정확히 0
- 164문제를 **140초** 만에 처리 (문제당 0.85초 — 생성이 거의 없었다는 신호)
- 응답 확인 결과:
```python
'```python\nfrom typing import List\n\n'   # import까지만 나오고 끝
```

**원인**
태스크 config의 정지 문자열:
```yaml
until: ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]
```
`\ndef`가 들어 있어서, 모델이 **함수 정의를 시작하는 순간 생성이 즉시 중단**된다. chat 모델은 답을 처음부터 통째로(`import` → `def` → 본문) 쓰기 때문에 첫 `def`에서 잘려 본문이 하나도 안 나온다.

이 `until`은 원래 **base 모델용** 설정이다. base 모델은 프롬프트로 이미 `def ...`를 받고 그 뒤를 이어 채우므로, 새로운 `def`가 등장하면 "다음 문제로 넘어갔다"고 보고 끊는 게 맞다. chat 모델에는 정반대로 작동한다.

**해결**
`until`을 비운다:
```bash
--gen_kwargs reasoning_effort=none,until=[]
```

**교훈**
base 모델 기준으로 만들어진 태스크 설정을 chat 모델에 그대로 쓰면 정지 조건이 역효과를 낸다. 응답이 부자연스럽게 짧거나 전체 실행 시간이 비상식적으로 빠르면 `until`을 먼저 의심한다.

---

## 3. pass@1 = 0 (진짜 원인: 추출 필터가 docstring에서 코드를 잘라냄)

**증상**
`until=[]` 적용 후 **응답은 완벽해졌는데** 여전히 pass@1 = 0.

응답 (정상 — 올바른 구현):
```python
```python
from typing import List

def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers... """
    sorted_numbers = sorted(numbers)
    for i in range(len(sorted_numbers) - 1):
        if sorted_numbers[i+1] - sorted_numbers[i] < threshold:
            return True
    return False
```
```

추출된 코드 (`filtered_resps`) — **본문이 통째로 사라짐**:
```python
def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers... """
    # ← 여기서 끝. 구현부 없음
```

**원인**
`lm_eval/tasks/humaneval/utils.py`의 필터 함수:
```python
def build_predictions_instruct(resps, docs):
    return [
        [
            doc["prompt"] + (r if r.find("```") == -1 else r[: r.find("```")])
            for r in resp
        ]
        for resp, doc in zip(resps, docs)
    ]
```

이 로직은 "응답에서 **첫 번째 백틱 이전까지**를 취하고 앞에 원본 프롬프트를 붙인다"는 뜻이다. 즉 "모델이 설명을 먼저 쓰고 그 다음에 코드블록을 연다"고 가정한다.

그런데 gemma4의 응답은 **백틱으로 바로 시작**한다:
```
```python\nfrom typing import List...
```
따라서 `r.find("```")`가 **0**을 반환 → `r[:0]` = **빈 문자열** → 코드가 통째로 날아가고 `doc["prompt"]`(시그니처 + docstring)만 남는다. 본문 없는 빈 함수가 실행되니 테스트는 당연히 실패한다.

**해결**
커스텀 태스크 폴더를 만들어 필터를 교체한다 (MMLU generative 때 정규식을 고친 것과 같은 패턴).

1. 원본 복사:
```bash
cp -r .../lm_eval/tasks/humaneval .../humaneval_custom
```

2. `humaneval_custom/utils.py`의 필터를 **코드블록 안의 코드를 꺼내도록** 교체:
```python
import re

def _extract_code(r: str) -> str:
    """마크다운 코드블록 안의 코드를 꺼낸다. 없으면 원문 그대로."""
    m = re.search(r"```(?:python)?\n(.*?)```", r, re.DOTALL)
    if m:
        return m.group(1)
    m = re.search(r"```(?:python)?\n(.*)", r, re.DOTALL)
    if m:
        return m.group(1)
    return r


def build_predictions_instruct(resps, docs):
    return [
        [_extract_code(r) for r in resp]
        for resp, doc in zip(resps, docs)
    ]
```
포인트 두 가지:
- 백틱 **앞**을 자르는 게 아니라 백틱 **안**의 코드를 추출
- `doc["prompt"]`를 앞에 붙이지 않음 — 모델이 이미 import부터 함수 전체를 다 쓰므로 중복됨

3. 실행 시 커스텀 경로 지정:
```bash
--include_path ~/work/01_study/01_ollama/01_eval_tool/humaneval_custom
```

**결과**: pass@1 = 0 → **1.0** (5문제 전원 통과)

**교훈**
- 응답이 멀쩡한데 점수가 0이면 **추출 단계**를 의심한다. `resps`(원본)와 `filtered_resps`(실제 채점되는 값)를 나란히 봐야 원인이 보인다.
- chat 모델의 마크다운 습관(백틱으로 시작, 설명 덧붙임)은 base 모델 기준 파서를 자주 깨뜨린다. MMLU에서 `The correct answer is **D**.` 때문에 정규식을 고쳤던 것과 정확히 같은 종류의 문제다.

---

## 4. 부수적으로 겪은 것들

**존재하지 않는 모델명**
`gemma4:21b`, `gemma4:e4b`(과거) 등으로 실행 시 404 → `ollama list`로 실제 이름 확인 필수.
실제 보유: `gemma4:e2b`, `gemma4:e4b`, `gemma4:12b`, `gemma4:26b`, `gemma4:31b`

**samples 파일이 사라짐**
스크립트가 결과 정리 시 `rm -rf ${TMP}`로 임시 폴더를 통째로 지우면서 `--log_samples`로 만든 samples까지 삭제됨. 디버깅할 때는 스크립트를 쓰지 말고 `/tmp`에 직접 출력하도록 실행할 것.

**서버 미기동 상태에서 실행**
`Cannot connect to host localhost:11434` → Ollama 서버가 안 떠 있음. 스크립트가 서버를 띄우기 전에 lm_eval이 먼저 도는 일이 없도록 `sleep 8` 등으로 기동 대기 필요.

---

## 최종 실행 설정 (검증 완료)

```bash
export OPENAI_API_KEY=ollama
export HF_ALLOW_CODE_EVAL=1

lm_eval --model local-chat-completions \
    --model_args "model=${MODEL},base_url=http://localhost:11434/v1/chat/completions,num_concurrent=${NPAR},tokenized_requests=False,max_length=8192,eos_string=<end_of_turn>,max_gen_toks=1024" \
    --tasks humaneval_instruct \
    --include_path ${BASE}/humaneval_custom \
    --apply_chat_template \
    --gen_kwargs reasoning_effort=none,until=[] \
    --confirm_run_unsafe_code \
    --output_path ${TMP}
```

HumanEval을 chat 모델 + Ollama로 돌리기 위해 필요한 것 **세 가지**:
1. `HF_ALLOW_CODE_EVAL=1` + `--confirm_run_unsafe_code` — 코드 실행 허용
2. `until=[]` — `\ndef`에서 생성이 끊기는 것 방지
3. `--include_path humaneval_custom` — 마크다운 코드블록에서 코드 추출하는 커스텀 필터

---

## 채점 방식 관점 정리

| 벤치마크 | 채점 방식 | 이 환경에서 필요했던 조치 |
|----------|-----------|---------------------------|
| GSM8K | 답 숫자 추출 후 exact match | max_length, reasoning_effort=none |
| IFEval | 지시 준수 프로그램 검증 | langdetect, immutabledict 설치 |
| MMLU generative | 문장에서 알파벳 추출 | 커스텀 정규식 |
| MMLU-Pro | 10지선다 생성형 추출 | 기본 custom-extract 필터로 충분 |
| **HumanEval** | **코드 실행 후 pass@k** | **코드 실행 허용 + until 제거 + 커스텀 추출 필터** |

HumanEval까지 마치면 exact match / 규칙 검증 / 생성형 객관식 / **코드 실행** 네 가지 채점 축을 모두 경험한 것이 된다. 남은 축은 logprobs 기반 정통 객관식이며, 이는 Ollama가 아닌 vLLM 서빙에서 다룬다.