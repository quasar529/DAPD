"""Paper-facing DAPD generation for Dream models."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

from .core import (
    build_dependency_graph,
    compute_dependency_scores,
    select_independent_set,
    validate_dapd_algorithm,
)
from .dream_core import (
    DreamAttentionCaptureHook,
    get_dream_mask_token_id,
    sample_tokens_dream,
    shift_logits_dream,
)


def _compute_tau(
    *,
    remaining_masks: int,
    gen_length: int,
    tau_min: float,
    tau_max: float,
) -> float:
    progress = 1.0 - (remaining_masks / gen_length)
    return float(tau_min + (tau_max - tau_min) * progress)


def _init_dream_dapd_algorithm_stats(stats: Dict[str, Any], dapd_alg: str) -> None:
    stats["dapd_alg"] = dapd_alg
    if dapd_alg == "dapd_staged":
        stats["staged_conf_unmasked_per_step"] = []
    elif dapd_alg == "dapd_direct":
        stats["direct_conf_unmasked_per_step"] = []


def _compute_dapd_direct_selection(
    *,
    confidence: torch.Tensor,
    mask_index: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    selected = (confidence >= 1.0) & mask_index
    return selected, int(selected.sum().item())


def _apply_dapd_staged_selection(
    *,
    selected: torch.Tensor,
    confidence: torch.Tensor,
    mask_index: torch.Tensor,
    progress: float,
) -> Tuple[torch.Tensor, int]:
    if progress < 0.5:
        return selected, 0
    staged = (confidence >= 0.9) & mask_index
    added = staged & ~selected
    return selected | staged, int(added.sum().item())


def _build_dependency(attention: torch.Tensor, mask_index: torch.Tensor):
    return build_dependency_graph(
        attention,
        mask_index,
    )


def _forward_dream(model, x: torch.Tensor, *, output_attentions: bool):
    outputs = model.model(
        x,
        output_attentions=output_attentions,
        return_dict=True,
    )
    logits = model.lm_head(outputs.last_hidden_state)
    return outputs, shift_logits_dream(logits)


@torch.no_grad()
def dream_generate_dapd(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int = 128,
    layer_ratio: float = 0.3,
    tau_min: float = 0.001,
    tau_max: float = 0.05,
    dapd_alg: str = "dapd_staged",
    verbose: bool = False,
    **removed_options,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Dream generation with the same paper DAPD policy as LLaDA."""
    if removed_options:
        raise ValueError(f"Unsupported Dream DAPD options in deploy path: {sorted(removed_options)}")

    dapd_alg = validate_dapd_algorithm(dapd_alg)
    device = input_ids.device
    batch_size = input_ids.shape[0]
    mask_token_id = get_dream_mask_token_id(model, tokenizer)

    x = F.pad(input_ids, (0, max_new_tokens), value=mask_token_id)
    stats: Dict[str, Any] = {
        "total_steps": 0,
        "total_forward_passes": 0,
        "tokens_per_step": [],
        "avg_dependency": [],
        "avg_confidence": [],
        "tau_per_step": [],
    }
    _init_dream_dapd_algorithm_stats(stats, dapd_alg)

    hook = DreamAttentionCaptureHook()
    step = 0
    while True:
        mask_index = x == mask_token_id
        remaining_masks = int(mask_index.sum().item())
        if remaining_masks == 0:
            break

        current_tau = _compute_tau(
            remaining_masks=remaining_masks,
            gen_length=max_new_tokens,
            tau_min=float(tau_min),
            tau_max=float(tau_max),
        )
        stats["tau_per_step"].append(current_tau)
        if verbose:
            print(f"Step {step}: {remaining_masks} masks remaining, tau={current_tau:.6f}")

        hook.register(model, layer_ratio=layer_ratio)
        try:
            _, logits = _forward_dream(model, x, output_attentions=False)
            attention = hook.compute_attention_weights()
        finally:
            hook.remove()
        stats["total_forward_passes"] += 1

        raw_dependency, dependency = _build_dependency(attention, mask_index)
        dependency_scores = compute_dependency_scores(raw_dependency, mask_index)

        mask_logits = logits[mask_index]
        confidence, predictions = sample_tokens_dream(
            mask_logits,
        )
        full_confidence = torch.full(
            (batch_size, x.shape[1]),
            -float("inf"),
            dtype=torch.float32,
            device=device,
        )
        full_predictions = x.clone()
        full_confidence[mask_index] = confidence.float()
        full_predictions[mask_index] = predictions

        greedy_mask_index = mask_index
        direct_selected = torch.zeros_like(mask_index)
        if dapd_alg == "dapd_direct":
            direct_selected, direct_added = _compute_dapd_direct_selection(
                confidence=full_confidence,
                mask_index=mask_index,
            )
            greedy_mask_index = mask_index & ~direct_selected
            stats["direct_conf_unmasked_per_step"].append(direct_added)

        selected = select_independent_set(
            confidence=full_confidence,
            dependency_score=dependency_scores,
            dependency=dependency,
            mask_index=greedy_mask_index,
            tau=current_tau,
        )
        selected = selected | direct_selected

        if dapd_alg == "dapd_staged":
            progress = 1.0 - (remaining_masks / max_new_tokens)
            selected, staged_added = _apply_dapd_staged_selection(
                selected=selected,
                confidence=full_confidence,
                mask_index=mask_index,
                progress=progress,
            )
            stats["staged_conf_unmasked_per_step"].append(staged_added)

        num_selected = int(selected.sum().item())
        if num_selected < 1 and remaining_masks > 0:
            mask_positions = mask_index.nonzero(as_tuple=True)
            mask_confidences = full_confidence[mask_positions]
            top_k_count = min(1, len(mask_confidences))
            _, top_indices = mask_confidences.topk(top_k_count)
            for idx in top_indices:
                b, t = mask_positions[0][idx].item(), mask_positions[1][idx].item()
                selected[b, t] = True
            num_selected = int(selected.sum().item())

        dep_values = dependency[mask_index.unsqueeze(-1) & mask_index.unsqueeze(-2)]
        if dep_values.numel() > 0:
            stats["avg_dependency"].append(float(dep_values.mean().item()))
        if confidence.numel() > 0:
            stats["avg_confidence"].append(float(confidence.float().mean().item()))
        stats["tokens_per_step"].append(num_selected)

        x = torch.where(selected, full_predictions, x)

        step += 1
        stats["total_steps"] = step
        if step > max_new_tokens:
            if verbose:
                print("Warning: Max iterations reached")
            break

    stats["avg_tokens_per_step"] = sum(stats["tokens_per_step"]) / max(len(stats["tokens_per_step"]), 1)
    return x, stats


@torch.no_grad()
def dream_generate_dapd_with_blocks(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    gen_length: int = 128,
    block_length: int = 128,
    attention_scope: str = "global",
    **kwargs,
):
    """Dream DAPD block generation with LLaDA-style active-block selection."""
    if attention_scope != "global":
        raise ValueError("Dream DAPD block generation keeps attention_scope fixed to 'global'.")

    block_length = int(block_length) if block_length else int(gen_length)
    gen_length = int(gen_length)
    if block_length <= 0:
        raise ValueError(f"block_length must be positive, got {block_length}")
    if block_length >= gen_length:
        return dream_generate_dapd(
            model=model,
            tokenizer=tokenizer,
            input_ids=input_ids,
            max_new_tokens=gen_length,
            **kwargs,
        )
    if gen_length % block_length != 0:
        raise ValueError(f"block_length ({block_length}) must divide gen_length ({gen_length}).")

    layer_ratio = float(kwargs.pop("layer_ratio", 0.3))
    tau_min = float(kwargs.pop("tau_min", 0.001))
    tau_max = float(kwargs.pop("tau_max", 0.05))
    dapd_alg = validate_dapd_algorithm(kwargs.pop("dapd_alg", "dapd_staged"))
    verbose = bool(kwargs.pop("verbose", False))
    if kwargs:
        raise ValueError(f"Unsupported Dream DAPD options in deploy path: {sorted(kwargs)}")

    device = input_ids.device
    batch_size = input_ids.shape[0]
    prompt_len = input_ids.shape[1]
    mask_token_id = get_dream_mask_token_id(model, tokenizer)
    num_blocks = gen_length // block_length
    x = F.pad(input_ids, (0, gen_length), value=mask_token_id)

    stats: Dict[str, Any] = {
        "total_steps": 0,
        "total_forward_passes": 0,
        "tokens_per_step": [],
        "avg_dependency": [],
        "avg_confidence": [],
        "tau_per_step": [],
        "num_blocks": num_blocks,
        "block_length": block_length,
        "per_block_stats": [],
    }
    _init_dream_dapd_algorithm_stats(stats, dapd_alg)

    hook = DreamAttentionCaptureHook()
    step = 0
    for block_idx in range(num_blocks):
        block_start = prompt_len + block_idx * block_length
        block_end = block_start + block_length
        block_step_start = step
        block_forward_start = stats["total_forward_passes"]
        block_token_start = len(stats["tokens_per_step"])

        if verbose:
            print(f"Dream block {block_idx + 1}/{num_blocks}: positions [{block_start}, {block_end})")

        while True:
            full_mask_index = x == mask_token_id
            block_mask_index = full_mask_index.clone()
            block_mask_index[:, :block_start] = False
            block_mask_index[:, block_end:] = False

            remaining_in_block = int(block_mask_index.sum().item())
            if remaining_in_block == 0:
                break

            remaining_masks = int(full_mask_index[:, prompt_len:].sum().item())
            current_tau = _compute_tau(
                remaining_masks=remaining_masks,
                gen_length=gen_length,
                tau_min=tau_min,
                tau_max=tau_max,
            )
            stats["tau_per_step"].append(current_tau)
            if verbose:
                print(
                    f"Step {step}: block_remaining={remaining_in_block}, "
                    f"total_remaining={remaining_masks}, tau={current_tau:.6f}"
                )

            hook.register(model, layer_ratio=layer_ratio)
            try:
                _, logits = _forward_dream(model, x, output_attentions=False)
                attention = hook.compute_attention_weights()
            finally:
                hook.remove()
            stats["total_forward_passes"] += 1

            raw_dependency, dependency = _build_dependency(attention, block_mask_index)
            dependency_scores = compute_dependency_scores(raw_dependency, block_mask_index)

            mask_logits = logits[block_mask_index]
            confidence, predictions = sample_tokens_dream(mask_logits)
            full_confidence = torch.full(
                (batch_size, x.shape[1]),
                -float("inf"),
                dtype=torch.float32,
                device=device,
            )
            full_predictions = x.clone()
            full_confidence[block_mask_index] = confidence.float()
            full_predictions[block_mask_index] = predictions

            greedy_mask_index = block_mask_index
            direct_selected = torch.zeros_like(block_mask_index)
            if dapd_alg == "dapd_direct":
                direct_selected, direct_added = _compute_dapd_direct_selection(
                    confidence=full_confidence,
                    mask_index=block_mask_index,
                )
                greedy_mask_index = block_mask_index & ~direct_selected
                stats["direct_conf_unmasked_per_step"].append(direct_added)

            selected = select_independent_set(
                confidence=full_confidence,
                dependency_score=dependency_scores,
                dependency=dependency,
                mask_index=greedy_mask_index,
                tau=current_tau,
            )
            selected = selected | direct_selected

            if dapd_alg == "dapd_staged":
                progress = 1.0 - (remaining_masks / gen_length)
                selected, staged_added = _apply_dapd_staged_selection(
                    selected=selected,
                    confidence=full_confidence,
                    mask_index=block_mask_index,
                    progress=progress,
                )
                stats["staged_conf_unmasked_per_step"].append(staged_added)

            num_selected = int(selected.sum().item())
            if num_selected < 1:
                mask_positions = block_mask_index.nonzero(as_tuple=True)
                mask_confidences = full_confidence[mask_positions]
                top_k_count = min(1, len(mask_confidences))
                _, top_indices = mask_confidences.topk(top_k_count)
                for idx in top_indices:
                    b, t = mask_positions[0][idx].item(), mask_positions[1][idx].item()
                    selected[b, t] = True
                num_selected = int(selected.sum().item())

            dep_values = dependency[
                block_mask_index.unsqueeze(-1) & block_mask_index.unsqueeze(-2)
            ]
            if dep_values.numel() > 0:
                stats["avg_dependency"].append(float(dep_values.mean().item()))
            if confidence.numel() > 0:
                stats["avg_confidence"].append(float(confidence.float().mean().item()))
            stats["tokens_per_step"].append(num_selected)

            x = torch.where(selected, full_predictions, x)

            step += 1
            stats["total_steps"] = step
            if (step - block_step_start) > block_length:
                if verbose:
                    print(f"Warning: Dream block {block_idx + 1} exceeded block_length iterations")
                break

        block_steps = step - block_step_start
        block_tokens = stats["tokens_per_step"][block_token_start:]
        stats["per_block_stats"].append(
            {
                "block_idx": block_idx,
                "block_range": f"[{block_start}:{block_end}]",
                "steps": block_steps,
                "forward_passes": stats["total_forward_passes"] - block_forward_start,
                "avg_tokens_per_step": (
                    sum(block_tokens) / len(block_tokens) if block_tokens else 0.0
                ),
            }
        )

    stats["avg_tokens_per_step"] = sum(stats["tokens_per_step"]) / max(len(stats["tokens_per_step"]), 1)
    stats["avg_steps_per_block"] = stats["total_steps"] / num_blocks if num_blocks > 0 else 0.0
    return x, stats


__all__ = [
    "dream_generate_dapd",
    "dream_generate_dapd_with_blocks",
]
