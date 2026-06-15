#!/bin/bash
# Baseline-only lm-eval entrypoint.
#
# Usage:
#   ./run_eval.sh <baseline> <task>
#
# Baselines:
#   fast-dllm, klass, eb, dream-fast-dllm, dream-klass, dream-eb
#
# Task aliases:
#   gsm8k, humaneval, humaneval_instruct, mbpp, math500, ifeval

set -euo pipefail

if [ $# -ne 2 ]; then
    echo "Usage: $0 <baseline> <task>"
    echo "Baselines: fast-dllm, klass, eb, dream-fast-dllm, dream-klass, dream-eb"
    exit 1
fi

BASELINE="$1"
TASK_ALIAS="$2"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/../../../.." && pwd)}"
LM_EVAL_ROOT="${LM_EVAL_ROOT:-$REPO_ROOT/evaluation/lm-evaluation-harness}"
PYTHON_BIN="${PYTHON_BIN:-python}"

LLADA_MODEL="${LLADA_MODEL:-GSAI-ML/LLaDA-8B-Instruct}"
DREAM_MODEL="${DREAM_MODEL:-Dream-org/Dream-v0-Instruct-7B}"
GEN_LENGTH="${GEN_LENGTH:-256}"
BATCH_SIZE="${BATCH_SIZE:-1}"
TEMPERATURE="${TEMPERATURE:-0.0}"
SOFTMAX_DTYPE="${SOFTMAX_DTYPE:-float64}"

case "$TASK_ALIAS" in
    gsm8k)
        TASK="gsm8k"
        NUM_FEWSHOT="${NUM_FEWSHOT:-3}"
        ;;
    math500|minerva_math500)
        TASK="minerva_math500"
        NUM_FEWSHOT="${NUM_FEWSHOT:-4}"
        ;;
    humaneval)
        TASK="humaneval"
        NUM_FEWSHOT="${NUM_FEWSHOT:-0}"
        ;;
    humaneval_instruct)
        TASK="humaneval_instruct"
        NUM_FEWSHOT="${NUM_FEWSHOT:-0}"
        ;;
    mbpp)
        TASK="mbpp"
        NUM_FEWSHOT="${NUM_FEWSHOT:-3}"
        ;;
    ifeval)
        TASK="ifeval"
        NUM_FEWSHOT="${NUM_FEWSHOT:-0}"
        ;;
    *)
        TASK="$TASK_ALIAS"
        NUM_FEWSHOT="${NUM_FEWSHOT:-0}"
        ;;
esac

if [ -z "${APPLY_CHAT_TEMPLATE+x}" ]; then
    if [[ "$BASELINE" == dream-* && "$TASK" == "minerva_math500" ]]; then
        APPLY_CHAT_TEMPLATE=True
    else
        APPLY_CHAT_TEMPLATE=False
    fi
fi

BASELINE_KEY="${BASELINE//-/_}"
OUTPUT_DIR="${OUTPUT_DIR:-$LM_EVAL_ROOT/exp/results/baselines/$BASELINE_KEY}"
mkdir -p "$OUTPUT_DIR"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_FILE="$OUTPUT_DIR/${TASK}_L${GEN_LENGTH}_${TIMESTAMP}"
SUMMARY_CSV="$OUTPUT_DIR/summary.csv"

case "$BASELINE" in
    fast-dllm)
        MODEL_NAME="fast-dllm"
        MODEL_ARGS="pretrained=$LLADA_MODEL,max_gen_toks=$GEN_LENGTH,steps=${STEPS:-$GEN_LENGTH},block_length=${BLOCK_LENGTH:-0},threshold=${THRESHOLD:-0.9},remasking=${REMASKING:-low_confidence},temperature=$TEMPERATURE,softmax_dtype=$SOFTMAX_DTYPE"
        ;;
    klass)
        MODEL_NAME="llada-klass"
        MODEL_ARGS="pretrained=$LLADA_MODEL,max_gen_toks=$GEN_LENGTH,steps=${STEPS:-$GEN_LENGTH},block_length=${BLOCK_LENGTH:-0},conf_threshold=${CONF_THRESHOLD:-0.9},kl_threshold=${KL_THRESHOLD:-0.01},kl_history_length=${KL_HISTORY_LENGTH:-2},alg=${ALG:-klass},unmask_strategy=${UNMASK_STRATEGY:-all},temperature=$TEMPERATURE,softmax_dtype=$SOFTMAX_DTYPE"
        ;;
    eb)
        MODEL_NAME="llada-eb-sampler"
        MODEL_ARGS="pretrained=$LLADA_MODEL,max_gen_toks=$GEN_LENGTH,steps=${STEPS:-$GEN_LENGTH},block_length=${BLOCK_LENGTH:-0},eb_gamma=${EB_GAMMA:-0.1},remasking=${REMASKING:-low_confidence},temperature=$TEMPERATURE,softmax_dtype=$SOFTMAX_DTYPE"
        ;;
    dream-fast-dllm)
        MODEL_NAME="dream-fast-dllm"
        MODEL_ARGS="pretrained=$DREAM_MODEL,max_gen_toks=$GEN_LENGTH,steps=${STEPS:-128},block_length=${BLOCK_LENGTH:-32},threshold=${THRESHOLD:-0.9},alg=${ALG:-confidence_threshold},temperature=$TEMPERATURE"
        ;;
    dream-klass)
        MODEL_NAME="dream-klass"
        MODEL_ARGS="pretrained=$DREAM_MODEL,max_gen_toks=$GEN_LENGTH,steps=${STEPS:-$GEN_LENGTH},block_length=${BLOCK_LENGTH:-0},conf_threshold=${CONF_THRESHOLD:-0.9},kl_threshold=${KL_THRESHOLD:-0.01},alg=${ALG:-klass},temperature=$TEMPERATURE"
        ;;
    dream-eb)
        MODEL_NAME="dream-eb"
        MODEL_ARGS="pretrained=$DREAM_MODEL,max_gen_toks=$GEN_LENGTH,steps=${STEPS:-$GEN_LENGTH},block_length=${BLOCK_LENGTH:-0},eb_gamma=${EB_GAMMA:-0.1},remasking=${REMASKING:-low_confidence},temperature=$TEMPERATURE"
        ;;
    *)
        echo "Unknown baseline: $BASELINE"
        echo "Baselines: fast-dllm, klass, eb, dream-fast-dllm, dream-klass, dream-eb"
        exit 1
        ;;
esac

MODEL_ARGS="$MODEL_ARGS,summary_file=$SUMMARY_CSV,task_name=$TASK"

export HF_ALLOW_CODE_EVAL=1

echo "============================================"
echo "Baseline: $BASELINE"
echo "lm-eval model: $MODEL_NAME"
echo "Task: $TASK"
echo "Few-shot: $NUM_FEWSHOT"
echo "Apply chat template: $APPLY_CHAT_TEMPLATE"
echo "Gen length: $GEN_LENGTH"
echo "Python: $PYTHON_BIN"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Output: $OUTPUT_FILE"
echo "Model args: $MODEL_ARGS"
echo "============================================"

CHAT_TEMPLATE_ARG=()
if [[ "${APPLY_CHAT_TEMPLATE,,}" == "true" ]]; then
    CHAT_TEMPLATE_ARG=(--apply_chat_template)
fi

cd "$LM_EVAL_ROOT"
"$PYTHON_BIN" -m lm_eval \
    --model "$MODEL_NAME" \
    --model_args "$MODEL_ARGS" \
    --tasks "$TASK" \
    --num_fewshot "$NUM_FEWSHOT" \
    --batch_size "$BATCH_SIZE" \
    --output_path "$OUTPUT_FILE" \
    --confirm_run_unsafe_code \
    --log_samples \
    "${CHAT_TEMPLATE_ARG[@]}"

RESULTS_JSON="$(find "$OUTPUT_FILE" -name 'results_*.json' 2>/dev/null | head -1)"
if [ -n "$RESULTS_JSON" ] && [ -f "$RESULTS_JSON" ]; then
    "$PYTHON_BIN" "$LM_EVAL_ROOT/exp/update_summary_with_metrics.py" "$RESULTS_JSON" "$SUMMARY_CSV" "$TASK"
fi

echo ">>> Results saved to $OUTPUT_FILE"
