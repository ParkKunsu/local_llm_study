#!/bin/bash
# =============================================================================
# run_all.sh — 여러 벤치마크 × 여러 모델 (기본: 전체 벤치 × 설치된 전체 모델)
#
# 사용법:
#   bash run_all.sh [옵션]
#     -m "모델1 모델2 ..."   평가할 모델 목록 (공백 구분). 생략 시 설치된 전체
#     -b "벤치1 벤치2 ..."   실행할 벤치 목록 (공백 구분). 생략 시 전체
#     -n N                   각 태스크 N문제만 실행 (스모크 테스트)
#     -s                     상세 응답(samples_*.jsonl)도 저장
#     --dry-run              실제 실행 대신 lm_eval 명령만 출력
#     -l                     사용 가능한 벤치/모델 목록만 출력하고 종료
#     -h                     도움말
#
# 예:
#   bash run_all.sh                          # 전체 × 전체
#   bash run_all.sh -b "gsm8k ifeval"        # 두 벤치만, 전체 모델
#   bash run_all.sh -m "gemma4:12b gemma4:e2b" -n 5   # 두 모델 스모크
# =============================================================================

# ---- conda (lm_eval 환경) ----------------------------------------------------
if [ -f ~/miniconda3/etc/profile.d/conda.sh ]; then
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate llm 2>/dev/null
fi

export OPENAI_API_KEY=ollama

# ---- 공통 설정 ---------------------------------------------------------------
BASE=~/work/01_study/01_ollama/01_eval_tool
MMLU_CUSTOM=${BASE}/mmlu_gen_custom
HE_CUSTOM=${BASE}/humaneval_custom
MODELS_DIR=${OLLAMA_MODELS:-/usr/share/ollama/.ollama/models}
PORT=11434
GPU=${GPU:-0}

# 실행 가능한 벤치마크 목록 (여기에 등록된 것만 -b 로 지정 가능)
ALL_BENCHES=(gsm8k ifeval mmlu_generative mmlu_pro humaneval_instruct)

# ---- 함수 -------------------------------------------------------------------
# 설치된 모델 목록을 매니페스트에서 직접 읽는다 (Ollama 서버 없이도 동작)
discover_models() {
  find "${MODELS_DIR}/manifests" -mindepth 4 -maxdepth 4 -type f 2>/dev/null \
    | sed -E 's|.*/([^/]+)/([^/]+)$|\1:\2|' | sort
}

print_lists() {
  echo "사용 가능한 벤치마크:"
  printf '  - %s\n' "${ALL_BENCHES[@]}"
  echo
  echo "설치된 모델:"
  discover_models | sed 's/^/  - /'
  echo
  echo "  * gemma4:e4b 와 gemma4:e4b-it-q4_K_M 는 동일 모델(같은 digest)입니다."
}

valid_bench() {
  local b
  for b in "${ALL_BENCHES[@]}"; do [ "$b" = "$1" ] && return 0; done
  return 1
}

# 모델 크기에 맞춘 동시 요청 수
get_parallel() {
  case "$1" in
    *:26b|*:31b) echo 6  ;;
    *:e2b)       echo 16 ;;
    *:12b|*:e4b) echo 12 ;;
    *)           echo 8  ;;
  esac
}

# Ollama 서버가 떠 있으면 그대로 쓰고, 없으면 직접 기동한다.
SERVER_STARTED=0
SERVER_PID=""
ensure_server() {
  if curl -sf "http://localhost:${PORT}/api/tags" >/dev/null 2>&1; then
    echo "[server] 이미 실행 중 (포트 ${PORT}) — 그대로 사용"
    return 0
  fi
  echo "[server] 미실행 → 새로 기동 (GPU ${GPU})"
  CUDA_VISIBLE_DEVICES=${GPU} \
  OLLAMA_HOST=127.0.0.1:${PORT} \
  OLLAMA_MODELS=${MODELS_DIR} \
  OLLAMA_CONTEXT_LENGTH=8192 \
  OLLAMA_VULKAN=0 \
  OLLAMA_NUM_PARALLEL=16 \
  OLLAMA_MAX_LOADED_MODELS=1 \
    ollama serve > /tmp/ollama_bench.log 2>&1 &
  SERVER_PID=$!
  SERVER_STARTED=1
  local i
  for i in $(seq 1 30); do
    curl -sf "http://localhost:${PORT}/api/tags" >/dev/null 2>&1 && { echo "[server] 준비 완료"; return 0; }
    sleep 1
  done
  echo "[server] 기동 실패 — /tmp/ollama_bench.log 확인"
  return 1
}

# 스크립트가 띄운 서버만 종료 (원래 떠 있던 서버는 건드리지 않음)
stop_server() {
  if [ "$SERVER_STARTED" = "1" ] && [ -n "$SERVER_PID" ]; then
    echo "[server] 스크립트가 띄운 서버 종료"
    kill "$SERVER_PID" 2>/dev/null
    wait "$SERVER_PID" 2>/dev/null
  fi
}
trap stop_server EXIT

# 벤치 하나를 모델 하나에 실행
FAILS=()
run_one() {
  local BENCH=$1 MODEL=$2
  local SHORT=${MODEL##*:}
  local NPAR; NPAR=$(get_parallel "$MODEL")
  local DEST=${BASE}/eval/${SHORT}/${BENCH}
  local TMP=${DEST}/_tmp
  local MODEL_ARGS="model=${MODEL},base_url=http://localhost:${PORT}/v1/chat/completions,num_concurrent=${NPAR},tokenized_requests=False,max_length=8192,eos_string=<end_of_turn>,max_gen_toks=1024"
  local GENKW="reasoning_effort=none"
  local TASK=$BENCH
  local INCLUDE=() EXTRA=()

  case "$BENCH" in
    gsm8k|ifeval) ;;
    mmlu_generative) INCLUDE=(--include_path "$MMLU_CUSTOM") ;;
    mmlu_pro)        INCLUDE=(--include_path "$MMLU_CUSTOM") ;;
    humaneval_instruct)
        INCLUDE=(--include_path "$HE_CUSTOM")
        GENKW="reasoning_effort=none,until=[]"
        EXTRA=(--confirm_run_unsafe_code)
        export HF_ALLOW_CODE_EVAL=1 ;;
    *) echo "  [skip] 알 수 없는 벤치: $BENCH"; FAILS+=("${MODEL}/${BENCH}:unknown"); return 1 ;;
  esac

  local SAMPLES=(); [ "$LOG_SAMPLES" = "1" ] && SAMPLES=(--log_samples)
  local LIM=();     [ -n "$LIMIT" ]         && LIM=(--limit "$LIMIT")

  echo "  → ${MODEL} / ${BENCH}  (num_concurrent=${NPAR})"
  if [ "$DRY_RUN" = "1" ]; then
    echo "    lm_eval --model local-chat-completions --model_args ${MODEL_ARGS} --tasks ${TASK} ${INCLUDE[*]} --apply_chat_template --gen_kwargs ${GENKW} ${LIM[*]} ${SAMPLES[*]} ${EXTRA[*]} --output_path ${TMP}"
    return 0
  fi

  mkdir -p "$DEST"
  lm_eval --model local-chat-completions \
    --model_args "$MODEL_ARGS" \
    --tasks "$TASK" \
    "${INCLUDE[@]}" \
    --apply_chat_template \
    --gen_kwargs "$GENKW" \
    "${LIM[@]}" \
    "${SAMPLES[@]}" \
    "${EXTRA[@]}" \
    --output_path "$TMP" \
    > "${BASE}/eval/${SHORT}_${BENCH}.log" 2>&1
  local RC=$?

  if [ $RC -eq 0 ]; then
    find "$TMP" -name "results_*.json"  -exec mv {} "$DEST"/ \; 2>/dev/null
    [ "$LOG_SAMPLES" = "1" ] && find "$TMP" -name "samples_*.jsonl" -exec mv {} "$DEST"/ \; 2>/dev/null
    rm -rf "$TMP"
    echo "    ✓ 완료 → ${DEST}"
  else
    echo "    ✗ 실패 (rc=$RC) → 로그: ${BASE}/eval/${SHORT}_${BENCH}.log"
    FAILS+=("${MODEL}/${BENCH}:$RC")
  fi
  return $RC
}

usage() {
  sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
  echo
  print_lists
}

# ---- 인자 파싱 --------------------------------------------------------------
MODELS_ARG=""; BENCHES_ARG=""; LIMIT=""; LOG_SAMPLES=0; DRY_RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    -m|--models)  MODELS_ARG="$2";  shift 2 ;;
    -b|--benches) BENCHES_ARG="$2"; shift 2 ;;
    -n|--limit)   LIMIT="$2";       shift 2 ;;
    -s|--samples) LOG_SAMPLES=1;    shift ;;
    --dry-run)    DRY_RUN=1;        shift ;;
    -l|--list)    print_lists;      exit 0 ;;
    -h|--help)    usage;            exit 0 ;;
    *) echo "알 수 없는 인자: $1"; echo; usage; exit 1 ;;
  esac
done

# ---- 목록 확정 --------------------------------------------------------------
read -r -a MODELS  <<< "${MODELS_ARG:-$(discover_models | tr '\n' ' ')}"
read -r -a BENCHES <<< "${BENCHES_ARG:-${ALL_BENCHES[*]}}"

if [ ${#MODELS[@]} -eq 0 ]; then
  echo "실행할 모델이 없습니다. 설치된 모델을 확인하세요 (-l)."; exit 1
fi

# 벤치 유효성 검사
for b in "${BENCHES[@]}"; do
  valid_bench "$b" || { echo "알 수 없는 벤치: $b"; echo; print_lists; exit 1; }
done

echo "대상 모델 (${#MODELS[@]}): ${MODELS[*]}"
echo "대상 벤치 (${#BENCHES[@]}): ${BENCHES[*]}"
[ -n "$LIMIT" ] && echo "limit: $LIMIT"
echo

[ "$DRY_RUN" = "1" ] || ensure_server || exit 1

# ---- 실행 (모델 바깥, 벤치 안쪽: 모델당 한 번 로드) --------------------------
for MODEL in "${MODELS[@]}"; do
  echo "===== ${MODEL} ====="
  for BENCH in "${BENCHES[@]}"; do
    run_one "$BENCH" "$MODEL"
  done
done

# ---- 요약 -------------------------------------------------------------------
echo
echo "================ 요약 ================"
if [ ${#FAILS[@]} -eq 0 ]; then
  echo "모든 실행 성공"
else
  echo "실패 ${#FAILS[@]}건:"
  printf '  - %s\n' "${FAILS[@]}"
fi
