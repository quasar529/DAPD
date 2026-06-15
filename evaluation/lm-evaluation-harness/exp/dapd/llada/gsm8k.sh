#!/bin/bash
# LLaDA DAPD paper eval on GSM8K.

TASK="${TASK:-gsm8k}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_run_llada_task.sh"
