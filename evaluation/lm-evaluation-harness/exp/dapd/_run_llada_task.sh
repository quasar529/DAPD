#!/bin/bash
# Shared paper DAPD runner for LLaDA lm-eval tasks.

set -e

if [ -z "${TASK:-}" ]; then
    echo "TASK must be set before sourcing _run_llada_task.sh" >&2
    exit 1
fi
if [ "$#" -ne 0 ]; then
    echo "Usage: set configuration with environment variables, then run the task script without positional arguments." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
REPO_ROOT="${REPO_ROOT:-$DEFAULT_REPO_ROOT}"
LM_EVAL_ROOT="${LM_EVAL_ROOT:-$REPO_ROOT/evaluation/lm-evaluation-harness}"
PYTHON_BIN="${PYTHON_BIN:-python}"

MODEL="${MODEL:-GSAI-ML/LLaDA-8B-Instruct}"
NUM_FEWSHOT="${NUM_FEWSHOT:-__TASK_DEFAULT__}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GEN_LENGTH="${GEN_LENGTH:-256}"

DAPD_ALG="${DAPD_ALG:-dapd_staged}"
LAYER_RATIO="${LAYER_RATIO:-0.3}"
BLOCK_LENGTH="${BLOCK_LENGTH:-0}"
APPLY_CHAT_TEMPLATE="${APPLY_CHAT_TEMPLATE:-False}"

DEFAULT_TAU_MIN="0.01"
DEFAULT_TAU_MAX="0.15"
case "$DAPD_ALG:$TASK" in
    dapd_staged:gsm8k|dapd_staged:minerva_math500)
        DEFAULT_TAU_MIN="0.01"
        DEFAULT_TAU_MAX="0.05"
        ;;
    dapd_direct:gsm8k|dapd_direct:minerva_math500)
        DEFAULT_TAU_MIN="0.005"
        DEFAULT_TAU_MAX="0.05"
        ;;
    dapd_direct:humaneval|dapd_direct:ifeval)
        DEFAULT_TAU_MIN="0.01"
        DEFAULT_TAU_MAX="0.05"
        ;;
    dapd_direct:mbpp)
        DEFAULT_TAU_MIN="0.01"
        DEFAULT_TAU_MAX="0.02"
        ;;
esac
TAU_MIN="${TAU_MIN:-$DEFAULT_TAU_MIN}"
TAU_MAX="${TAU_MAX:-$DEFAULT_TAU_MAX}"

export HF_ALLOW_CODE_EVAL=1

RUN_ROOT="${RUN_ROOT:-}"
if [ -n "$RUN_ROOT" ]; then
    mkdir -p "$RUN_ROOT"
    OUTPUT_FILE="${OUTPUT_FILE:-$RUN_ROOT/eval_output}"
    SUMMARY_CSV="${SUMMARY_CSV:-$RUN_ROOT/summary.csv}"
else
    OUTPUT_DIR="${OUTPUT_DIR:-$LM_EVAL_ROOT/exp/results/dapd/llada}"
    mkdir -p "$OUTPUT_DIR"
    TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
    OUTPUT_FILE="${OUTPUT_FILE:-$OUTPUT_DIR/${TASK}_dapd_${DAPD_ALG}_tau${TAU_MIN}_${TAU_MAX}_L${GEN_LENGTH}_B${BLOCK_LENGTH}_${TIMESTAMP}}"
    SUMMARY_CSV="${SUMMARY_CSV:-$OUTPUT_DIR/summary.csv}"
fi

DEFAULT_METRICS_ROOT="$OUTPUT_FILE"
if [ -n "$RUN_ROOT" ]; then
    DEFAULT_METRICS_ROOT="$RUN_ROOT"
fi
DAPD_METRICS_DIR="${DAPD_METRICS_DIR:-$DEFAULT_METRICS_ROOT/metrics}"
mkdir -p "$DAPD_METRICS_DIR"

echo "============================================"
echo "DAPD paper eval: $TASK"
echo "Model: $MODEL"
echo "Algorithm: $DAPD_ALG"
echo "Tau: [$TAU_MIN, $TAU_MAX]"
echo "Generation length: $GEN_LENGTH"
echo "Python: $PYTHON_BIN"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
if [ "$NUM_FEWSHOT" = "__TASK_DEFAULT__" ]; then
    echo "Few-shot: task default"
else
    echo "Few-shot: $NUM_FEWSHOT"
fi
echo "Apply chat template: $APPLY_CHAT_TEMPLATE"
echo "============================================"

NUM_FEWSHOT_ARG=""
if [ "$NUM_FEWSHOT" != "__TASK_DEFAULT__" ]; then
    NUM_FEWSHOT_ARG="--num_fewshot $NUM_FEWSHOT"
fi

SEED_ARG=""
if [ -n "${LM_EVAL_SEED:-}" ]; then
    SEED_ARG="--seed $LM_EVAL_SEED"
fi

CHAT_TEMPLATE_ARG=""
if [[ "${APPLY_CHAT_TEMPLATE,,}" == "true" ]]; then
    CHAT_TEMPLATE_ARG="--apply_chat_template"
fi

MODEL_ARGS="pretrained=$MODEL"
MODEL_ARGS="$MODEL_ARGS,alg=$DAPD_ALG"
MODEL_ARGS="$MODEL_ARGS,tau_min=$TAU_MIN"
MODEL_ARGS="$MODEL_ARGS,tau_max=$TAU_MAX"
MODEL_ARGS="$MODEL_ARGS,layer_ratio=$LAYER_RATIO"
MODEL_ARGS="$MODEL_ARGS,max_gen_toks=$GEN_LENGTH"
MODEL_ARGS="$MODEL_ARGS,summary_file=$SUMMARY_CSV"
MODEL_ARGS="$MODEL_ARGS,task_name=$TASK"
MODEL_ARGS="$MODEL_ARGS,block_length=$BLOCK_LENGTH"

cd "$LM_EVAL_ROOT"

"$PYTHON_BIN" -m lm_eval --model llada-dapd \
        --model_args "$MODEL_ARGS" \
        --tasks "$TASK" \
        $NUM_FEWSHOT_ARG \
        --batch_size "$BATCH_SIZE" \
        --output_path "$OUTPUT_FILE" \
        --confirm_run_unsafe_code \
        --log_samples \
        $CHAT_TEMPLATE_ARG \
        $SEED_ARG

echo ">>> Results saved to $OUTPUT_FILE"

RESULTS_JSON=$(find "${OUTPUT_FILE}" -name "results_*.json" 2>/dev/null | head -1)
if [ "${UPDATE_SUMMARY_CSV:-1}" = "1" ] && [ -n "$RESULTS_JSON" ] && [ -f "$RESULTS_JSON" ]; then
    "$PYTHON_BIN" "$LM_EVAL_ROOT/exp/update_summary_with_metrics.py" "$RESULTS_JSON" "$SUMMARY_CSV" "$TASK"
fi
