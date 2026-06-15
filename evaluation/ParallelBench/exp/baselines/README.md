# ParallelBench Baselines

This directory is baseline-only. It runs Fast-dLLM, KLASS, and EB-Sampler
through the vendored implementations in `baselines/`.

Examples:

```bash
cd evaluation/ParallelBench

python exp/baselines/run_all_parallelbench_baselines.py \
  --baseline fast_dllm --task-type waiting_line_n15 --num-samples 1

python exp/baselines/run_all_parallelbench_baselines.py \
  --baseline klass --tasks puzzle/latin_square_n4 --num-samples 1

python exp/baselines/run_all_parallelbench_baselines.py \
  --baseline eb --tasks paraphrase_summarize/samsum --num-samples 1
```

DAPD ParallelBench runs live in `../dapd`.
