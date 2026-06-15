#!/bin/bash
# LLaDA DAPD paper eval on HumanEval.

TASK="${TASK:-humaneval}"
NUM_FEWSHOT="${NUM_FEWSHOT:-0}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_run_llada_task.sh"
