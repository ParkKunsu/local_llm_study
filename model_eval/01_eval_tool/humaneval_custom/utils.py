import re
import evaluate as hf_evaluate


try:
    compute_ = hf_evaluate.load("code_eval")
    test_cases = ["assert add(2, 3)==5"]
    candidates = [["def add(a,b): return a*b"]]
    results = compute_.compute(references=test_cases, predictions=candidates, k=[1])
except Exception as e:
    raise e


def pass_at_k(references: list[str], predictions: list[list[str]], k: list[int] = None):
    global compute_
    assert k is not None
    if isinstance(k, int):
        k = [k]
    res = compute_.compute(
        references=references,
        predictions=predictions,
        k=k,
    )
    return res[0]


def build_predictions(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    return [[doc["prompt"] + r for r in resp] for resp, doc in zip(resps, docs)]


def _extract_code(r: str) -> str:
    """마크다운 코드블록 안의 코드를 꺼낸다. 없으면 원문 그대로."""
    m = re.search(r"```(?:python)?\n(.*?)```", r, re.DOTALL)
    if m:
        return m.group(1)
    m = re.search(r"```(?:python)?\n(.*)", r, re.DOTALL)
    if m:
        return m.group(1)
    return r


def build_predictions_instruct(
    resps: list[list[str]], docs: list[dict]
) -> list[list[str]]:
    return [
        [_extract_code(r) for r in resp]
        for resp, doc in zip(resps, docs)
    ]
