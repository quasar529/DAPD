# DAPD lm-eval Scripts

This directory contains the official lm-evaluation-harness entrypoints for DAPD.

```text
dapd/
|-- llada/       # LLaDA task wrappers
|-- dream/       # Dream task wrappers
|-- _run_llada_task.sh
`-- _run_dream_task.sh
```

DAPD is fixed to the paper configuration:
the task wrappers expose only model, task, algorithm, length, and tau values.

Recommended DAPD-Direct tau values are task-specific:

- LLaDA HumanEval, IFEval: `0.01 -> 0.05`
- LLaDA GSM8K, Math500: `0.005 -> 0.05`
- LLaDA MBPP: `0.01 -> 0.02`
- Dream HumanEval, MBPP, GSM8K, Math500: `0.005 -> 0.01`
- Dream IFEval: `0.1 -> 0.5`

For `dapd_staged`, LLaDA uses `0.01 -> 0.05` on GSM8K and Math500 and
`0.01 -> 0.15` on the remaining tasks. Dream uses `0.005 -> 0.05` except
IFEval, which uses `0.1 -> 0.5`.

The only public algorithm selector is:

- `dapd_staged`
- `dapd_direct`

Example:

```bash
cd evaluation/lm-evaluation-harness/exp/dapd

TAU_MIN=0.01 TAU_MAX=0.05 DAPD_ALG=dapd_direct ./llada/humaneval.sh
TAU_MIN=0.005 TAU_MAX=0.01 DAPD_ALG=dapd_direct ./dream/humaneval.sh
```
