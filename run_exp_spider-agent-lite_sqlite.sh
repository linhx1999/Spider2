#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export OPENAI_API_BASE="${OPENAI_API_BASE:-http://127.0.0.1:8000/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
ENABLE_THINKING="${ENABLE_THINKING:-true}"
MODEL_NAME="${MODEL_NAME:-Qwen3-8B}"
TEMPERATURE="${TEMPERATURE:-0.6}"
MAX_STEPS="${MAX_STEPS:-20}"
CONTEXT_RETRIES="${CONTEXT_RETRIES:-3}"
API_RETRIES="${API_RETRIES:-3}"
MAX_TOKENS="${MAX_TOKENS:-16384}"
WORKERS="${WORKERS:-8}"
RUN_ID="${RUN_ID:-run01}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/spider-agent-lite_sqlite_react_thinking${ENABLE_THINKING}_${MODEL_NAME//\//_}_temp${TEMPERATURE}_${RUN_ID}}"

python_bin="${PYTHON_BIN:-$PWD/.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then python_bin=python; fi
exec "$python_bin" methods/spider-agent-lite/run.py --local-executor --local_only --enable-thinking "$ENABLE_THINKING" \
    --model "$MODEL_NAME" --temperature "$TEMPERATURE" \
    --context-retries "$CONTEXT_RETRIES" --api-retries "$API_RETRIES" \
    --max_steps "$MAX_STEPS" --max_tokens "$MAX_TOKENS" --workers "$WORKERS" \
    --output_dir "$OUTPUT_DIR" "$@"
