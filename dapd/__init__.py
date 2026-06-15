"""Public API for DAPD decoding.

The package intentionally exposes the small set of primitives and generation
entrypoints used by the official evaluation scripts. DAPD itself is fixed to
the paper-facing behavior implemented in :mod:`dapd.core` and
:mod:`dapd.generation`; legacy experimental knobs are kept out of this surface.
"""

from .core import (
    AttentionCaptureHook,
    build_dependency_graph,
    compute_dependency_scores,
    select_independent_set,
)
from .dream_generation import (
    dream_generate_dapd,
    dream_generate_dapd_with_blocks,
)
from .generation import (
    generate_dapd,
    generate_dapd_with_blocks,
)

__all__ = [
    # Core primitives
    "AttentionCaptureHook",
    "build_dependency_graph",
    "compute_dependency_scores",
    "select_independent_set",
    # LLaDA generation
    "generate_dapd",
    "generate_dapd_with_blocks",
    # Dream generation
    "dream_generate_dapd",
    "dream_generate_dapd_with_blocks",
]
