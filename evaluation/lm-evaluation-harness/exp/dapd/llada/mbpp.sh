#!/bin/bash
# LLaDA DAPD paper eval on MBPP.

TASK="${TASK:-mbpp}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_run_llada_task.sh"
