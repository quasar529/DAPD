#!/bin/bash
# LLaDA DAPD paper eval on IFEval.

TASK="${TASK:-ifeval}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_run_llada_task.sh"
