#!/bin/bash
# Dream DAPD paper eval on HumanEval Instruct.

TASK="${TASK:-humaneval_instruct}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_run_dream_task.sh"
