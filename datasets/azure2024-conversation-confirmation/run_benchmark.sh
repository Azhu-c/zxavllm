#!/usr/bin/env bash
# Benchmark an already-running proxy; this script does not launch serving workers.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN="${PYTHON_BIN:-python3}"
DATASET_PATH="${DATASET_PATH:-${SCRIPT_DIR}/data/azure2024_conversation_confirmation_10000_qwen3_chat.jsonl}"
HOST_IP="${HOST_IP:-127.0.0.1}"
PROXY_PORT="${PROXY_PORT:-8080}"
BENCHMARK_MODEL="${BENCHMARK_MODEL:-qwen3_30B}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${SCRIPT_DIR}/tokenizer}"
NUM_PROMPTS="${NUM_PROMPTS:-10000}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1632}"
REQUEST_RATE="${REQUEST_RATE:-inf}"
MODE="${MODE:-manual}"
RESULT_DIR="${RESULT_DIR:-${SCRIPT_DIR}/results/${MODE}}"
DRY_RUN="${DRY_RUN:-0}"

[[ "$MODE" =~ ^[A-Za-z0-9._-]+$ ]] || { echo 'MODE must contain only letters, numbers, dot, underscore or dash.' >&2; exit 2; }

for value in "$NUM_PROMPTS" "$MAX_CONCURRENCY" "$PROXY_PORT"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer: $value" >&2; exit 2; }
done
(( NUM_PROMPTS <= 10000 )) || { echo 'NUM_PROMPTS must be <= 10000; oversampling is not allowed.' >&2; exit 2; }
[[ "$REQUEST_RATE" =~ ^([1-9][0-9]*([.][0-9]+)?|0[.][0-9]*[1-9][0-9]*|inf)$ ]] || { echo 'Invalid REQUEST_RATE' >&2; exit 2; }

"$PYTHON_BIN" "$SCRIPT_DIR/prepare.py" --check --output "$DATASET_PATH" --tokenizer-dir "$TOKENIZER_PATH"
EXTRA_BODY=$("$PYTHON_BIN" - "$DATASET_PATH.metadata.json" <<'PY'
import json,sys
m=json.load(open(sys.argv[1],encoding='utf-8'))
print(json.dumps({'chat_template_kwargs':m['chat_template_kwargs']}) if m['chat_template_kwargs'] else '{}')
PY
)
STAMP=$(date +%Y%m%d_%H%M%S)
CMD=(vllm bench serve --backend openai-chat --host "$HOST_IP" --port "$PROXY_PORT"
    --endpoint /v1/chat/completions --model "$BENCHMARK_MODEL" --tokenizer "$TOKENIZER_PATH"
    --dataset-name custom --dataset-path "$DATASET_PATH" --num-prompts "$NUM_PROMPTS"
    --custom-output-len -1 --skip-chat-template --disable-shuffle --ignore-eos --temperature 0 --seed 100
    --max-concurrency "$MAX_CONCURRENCY" --request-rate "$REQUEST_RATE"
    --save-result --save-detailed --result-dir "$RESULT_DIR" --result-filename "${STAMP}_${MODE}.json")
if [[ "$EXTRA_BODY" != '{}' ]]; then
    CMD+=(--extra-body "$EXTRA_BODY")
fi
printf 'Command: '
printf '%q ' "${CMD[@]}"
printf '\n'
if [[ "$DRY_RUN" == 1 ]]; then
    exit 0
fi
# Check CLI support before contacting a service; avoid silently omitting flags.
HELP_TEXT=$(vllm bench serve --help)
for flag in --custom-output-len --skip-chat-template --disable-shuffle --ignore-eos --save-detailed; do
    [[ "$HELP_TEXT" == *"$flag"* ]] || { echo "Your vLLM CLI lacks $flag; use the documented compatible custom loader." >&2; exit 2; }
done
mkdir -p "$RESULT_DIR"
printf '%q ' "${CMD[@]}" > "$RESULT_DIR/${STAMP}_${MODE}.command.txt"
printf '\n' >> "$RESULT_DIR/${STAMP}_${MODE}.command.txt"
cp -- "$DATASET_PATH.metadata.json" "$RESULT_DIR/${STAMP}_${MODE}.dataset-metadata.json"
vllm --version > "$RESULT_DIR/${STAMP}_${MODE}.vllm-version.txt" 2>&1
export NO_PROXY="${NO_PROXY:-},${HOST_IP},127.0.0.1,localhost"
export no_proxy="${no_proxy:-},${HOST_IP},127.0.0.1,localhost"
"${CMD[@]}" 2>&1 | tee "$RESULT_DIR/${STAMP}_${MODE}.log"
"$PYTHON_BIN" "$SCRIPT_DIR/check_results.py" "$RESULT_DIR/${STAMP}_${MODE}.json" \
    --num-prompts "$NUM_PROMPTS" --output "$RESULT_DIR/${STAMP}_${MODE}.length-check.json"
