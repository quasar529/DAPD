"""Compatibility re-export for the LLaDA EB Sampler implementation."""

from importlib import util
from pathlib import Path


_IMPL_PATH = Path(__file__).resolve().parents[1] / "KLASS" / "src" / "model" / "eb_sampler_wrapper.py"
_SPEC = util.spec_from_file_location("_baseline_eb_sampler_wrapper_impl", _IMPL_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Could not load EB Sampler implementation from {_IMPL_PATH}")

_MODULE = util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

for _name in dir(_MODULE):
    if not _name.startswith("_"):
        globals()[_name] = getattr(_MODULE, _name)

__all__ = [name for name in globals() if not name.startswith("_")]
