# EB Sampler Baseline

The EB Sampler implementation used by the lm-eval wrappers is exposed here for
consistency with the public `baselines/` layout.

The original EB wrapper code is shared with the KLASS baseline tree:

- `baselines/KLASS/src/model/eb_sampler_wrapper.py`
- `baselines/KLASS/src/model/dream_eb_wrapper.py`

The modules in this directory re-export those implementations so callers can use
`EB_ROOT=baselines/EB` without duplicating the algorithm code.
