"""Helpers for synchronized wall-clock timing and lightweight latency summaries."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch


def compute_tokens_per_second(tokens: float, elapsed_seconds: float) -> float:
    if elapsed_seconds <= 0:
        return 0.0
    if tokens <= 0:
        return 0.0
    return float(tokens) / float(elapsed_seconds)


@contextmanager
def generation_inference_context():
    with torch.inference_mode():
        yield


def sync_if_cuda(device: Any) -> bool:
    """Synchronize the given device if it is CUDA-backed."""
    if device is None:
        return False

    try:
        resolved_device = torch.device(device)
    except (TypeError, ValueError, RuntimeError):
        resolved_device = device

    device_type = getattr(resolved_device, "type", None)
    if device_type != "cuda" or not torch.cuda.is_available():
        return False

    torch.cuda.synchronize(device=resolved_device)
    return True
