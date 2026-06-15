# Baseline lm-eval Scripts

This directory is intentionally baseline-only. Use it for EB-Sampler, KLASS,
and Fast-dLLM evaluations. DAPD evaluations live in `../dapd`.

## Examples

```bash
cd evaluation/lm-evaluation-harness/exp/baselines

# LLaDA baselines
./run_eval.sh fast-dllm humaneval
./run_eval.sh klass mbpp
./run_eval.sh eb math500

# Dream baselines
./run_eval.sh dream-fast-dllm humaneval_instruct
./run_eval.sh dream-klass gsm8k
./run_eval.sh dream-eb ifeval
```

Common overrides:

```bash
GEN_LENGTH=256 THRESHOLD=0.9 ./run_eval.sh fast-dllm gsm8k
CONF_THRESHOLD=0.9 KL_THRESHOLD=0.01 ./run_eval.sh klass humaneval
EB_GAMMA=0.1 ./run_eval.sh eb mbpp
```

Outputs are written to `../results/baselines/<baseline>/`.
