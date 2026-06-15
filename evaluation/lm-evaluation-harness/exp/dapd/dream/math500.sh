#!/bin/bash
# Dream DAPD paper eval on Minerva Math500.

TASK="${TASK:-minerva_math500}"
APPLY_CHAT_TEMPLATE="${APPLY_CHAT_TEMPLATE:-True}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_run_dream_task.sh"
