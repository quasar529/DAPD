#!/bin/bash
# LLaDA DAPD paper eval on Minerva Math500.

TASK="${TASK:-minerva_math500}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_run_llada_task.sh"
