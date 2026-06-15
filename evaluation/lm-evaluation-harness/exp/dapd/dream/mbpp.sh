#!/bin/bash
# Dream DAPD paper eval on MBPP.

TASK="${TASK:-mbpp}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_run_dream_task.sh"
