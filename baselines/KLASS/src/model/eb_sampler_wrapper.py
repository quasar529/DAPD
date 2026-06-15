"""
EB Sampler Wrapper for KLASS Evaluation Framework

Provides a common interface between EB Sampler generation and the KLASS evaluation workflow.
EB Sampler is an entropy-based decoding strategy that unmasks tokens with both high confidence
and stable (low KL-divergence) softmax distributions.
"""
import os
import json
import torch
import numpy as np
import torch.nn.functional as F
import math
from typing import Tuple

torch.set_printoptions(sci_mode=False, precision=3)


def add_gumbel_noise(logits, temperature, dtype=torch.float64):
    """The Gumbel max is a method for sampling categorical distributions."""
    if temperature == 0:
        return logits
    logits = logits.to(dtype)
    noise = torch.rand_like(logits, dtype=dtype)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(block_mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    """
    block_mask_index: (B, L) bool – which positions are masked in the current block
    returns: (B, steps) int – how many tokens to transfer at each step per batch item
    """
    device = block_mask_index.device
    dtype = torch.long

    total = block_mask_index.sum(dim=1)                  # (B,)
    base  = torch.div(total, steps, rounding_mode='floor')  # (B,)
    rem   = total - base * steps                         # (B,)

    # Start with base for all steps
    num_transfer_tokens = base.unsqueeze(1).expand(-1, steps).to(dtype)  # (B, steps)

    # Add +1 to the first `rem[b]` steps for each batch b
    cols = torch.arange(steps, device=device).unsqueeze(0)               # (1, steps)
    add_mask = cols < rem.unsqueeze(1)                                   # (B, steps)
    num_transfer_tokens = num_transfer_tokens + add_mask.to(dtype)       # (B, steps)

    return num_transfer_tokens


@torch.no_grad()
def generate_eb(
    model, prompt, 
    attention_mask=None, steps=128, gen_length=128, block_length=128,
    remasking='low_confidence', temperature=0., mask_id=126336,
    eb_gamma=0.1, verbose=False, softmax_dtype="float64",
    confidence_eos_eot_inf=False,  # Whether to set EOT (126081) confidence to -inf
    analyze_nfe=False,
):
    """
    Decoding strategy: EB sampler with configurable softmax dtype.
    softmax_dtype: "float64" (default) or "float32" for softmax computation dtype.
    analyze_nfe: If True, track effective vs EOT-only NFE per step/block.
    """
    # EOT token IDs for LLaDA (non-effective tokens)
    EOT_TOKEN_IDS = {126348, 126081}  # eot_id, endoftext
    
    _dtype = torch.float64 if softmax_dtype == "float64" else torch.bfloat16
    steps = gen_length
    batch_size = 1  # batch always 1
    x = torch.full((batch_size, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    used_steps = 0

    stats = {
        'total_steps': 0, 'tokens_per_step': [], 'total_forward_passes': 0,
        # Unmask order tracking
        'generation_order': torch.zeros(batch_size, gen_length, dtype=torch.long, device=x.device),  # position -> step
        'step_positions': [],  # step -> list of (batch_idx, position) tuples
        'step_confidence': [],  # confidence values at each step
        'step_entropy_minus_cummax': [],
    }
    
    # NFE analysis stats
    if analyze_nfe:
        nfe_stats = {
            'effective_nfe': 0,
            'eot_only_nfe': 0,
            'per_block_nfe': [],
            'per_block_effective_nfe': [],
            'per_block_eot_only_nfe': [],
            'effective_tokens_per_step': [],
            'per_block_effective_tokens_per_step': [],
            'effective_gen_length': None,
        }

    for num_block in range(num_blocks):
        block_start = prompt.shape[1] + num_block * block_length
        block_end = prompt.shape[1] + (num_block + 1) * block_length
        block_mask_index = (x[:, block_start:block_end] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)
        
        # Per-block NFE tracking
        if analyze_nfe:
            block_nfe = 0
            block_effective_nfe = 0
            block_eot_only_nfe = 0
            block_effective_tokens_per_step = []

        for step in range(steps_per_block):
            mask_index = (x == mask_id)
            block_mask = torch.zeros_like(mask_index)
            block_mask[:, block_start:block_end] = True
            mask_index = mask_index & block_mask

            # --- Break if all tokens in current block are unmasked ---
            if not mask_index[:, block_start:block_end].any():
                break

            logits = model(x).logits
            stats['total_forward_passes'] += 1
            if temperature > 0:
                logits = add_gumbel_noise(logits, temperature, dtype=_dtype)
            p_curr = F.softmax(logits.to(_dtype), dim=-1)
            x0 = torch.argmax(p_curr, dim=-1)

            # --- Compute confidence according to alg ---
            if remasking == "topk_margin":
                sorted_probs, _ = torch.sort(p_curr, dim=-1, descending=True)
                top1 = sorted_probs[..., 0]
                top2 = sorted_probs[..., 1]
                curr_conf = top1 - top2

                # Apply confidence_eos_eot_inf: set confidence of EOT (126081) tokens to -1e9
                if confidence_eos_eot_inf:
                    eot_mask = (x0 == 126081)
                    curr_conf = torch.where(eot_mask, torch.tensor(-1e9, device=curr_conf.device, dtype=curr_conf.dtype), curr_conf)

                # sorting (higher: lower error)
                err_proxy = torch.where(mask_index, curr_conf, np.inf)
                _, ids = torch.sort(err_proxy, descending=True, dim=-1)

            elif remasking == "entropy":
                eps_ent = 1e-10
                log_p = torch.log(p_curr + eps_ent)
                curr_conf = -torch.sum(p_curr * log_p, dim=-1)  # negative entropy (lower entropy = higher confidence)

                # Apply confidence_eos_eot_inf: set confidence of EOT (126081) tokens to -1e9
                if confidence_eos_eot_inf:
                    eot_mask = (x0 == 126081)
                    curr_conf = torch.where(eot_mask, torch.tensor(-1e9, device=curr_conf.device, dtype=curr_conf.dtype), curr_conf)

                # sorting (higher: high error)
                err_proxy = torch.where(mask_index, curr_conf, np.inf)
                _, ids = torch.sort(err_proxy, descending=False, dim=-1)
                
            else:  # default (low confidence)
                curr_conf = torch.squeeze(torch.gather(p_curr, dim=-1, index=torch.unsqueeze(x0, -1)), -1)

                # Apply confidence_eos_eot_inf: set confidence of EOT (126081) tokens to -1e9
                if confidence_eos_eot_inf:
                    eot_mask = (x0 == 126081)
                    curr_conf = torch.where(eot_mask, torch.tensor(-1e9, device=curr_conf.device, dtype=curr_conf.dtype), curr_conf)

                err_proxy = torch.where(mask_index, curr_conf, -np.inf) 
                _, ids = torch.sort(err_proxy, descending=True, dim=-1) 

            # EB sampler logic
            # Note: Categorical requires float32 for numerical stability (bfloat16 causes probs to round to 0)
            p_curr_f32 = p_curr.float()  # Convert to float32 for entropy calculation
            entropy = torch.distributions.Categorical(probs=p_curr_f32).entropy()[0][ids]
            acc_entropy = torch.cumsum(entropy, dim=1)
            cummax_entropy = torch.cummax(entropy, dim=1).values
            k = (acc_entropy - cummax_entropy <= eb_gamma).sum()
            k = torch.minimum(k, mask_index.sum())
            ready_mask = ids[0][:k]

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x.device)

            for j in range(batch_size):
                ready_indices = ready_mask
                selected_indices = ready_indices
                transfer_index[j, selected_indices] = True

                stats['tokens_per_step'].append(len(ready_indices))
                stats['step_positions'].append(selected_indices.tolist())
                stats['step_confidence'].append(curr_conf[j, selected_indices].tolist())
                stats['step_entropy_minus_cummax'].append((acc_entropy[j, selected_indices]-cummax_entropy[j, selected_indices]).tolist())

                for s in selected_indices:
                    stats['generation_order'][j, s - prompt.shape[1]] = step + 1

            x[transfer_index] = x0[transfer_index]
            
            # NFE analysis: classify this step
            if analyze_nfe:
                block_nfe += 1
                if transfer_index.any():
                    transferred_tokens = x0[transfer_index].tolist()
                    num_effective = sum(1 for t in transferred_tokens if t not in EOT_TOKEN_IDS)
                    if num_effective > 0:
                        nfe_stats['effective_nfe'] += 1
                        nfe_stats['effective_tokens_per_step'].append(num_effective)
                        block_effective_nfe += 1
                        block_effective_tokens_per_step.append(num_effective)
                    else:
                        nfe_stats['eot_only_nfe'] += 1
                        block_eot_only_nfe += 1
            
            used_steps += 1
            stats['total_steps'] = used_steps
        
        # Record per-block stats
        if analyze_nfe:
            nfe_stats['per_block_nfe'].append(block_nfe)
            nfe_stats['per_block_effective_nfe'].append(block_effective_nfe)
            nfe_stats['per_block_eot_only_nfe'].append(block_eot_only_nfe)
            nfe_stats['per_block_effective_tokens_per_step'].append(block_effective_tokens_per_step)

    stats['avg_tokens_per_step'] = sum(stats['tokens_per_step']) / max(len(stats['tokens_per_step']), 1)

    if verbose:
        print(f"\nSummary: {stats['total_steps']} steps, {stats['total_forward_passes']} forward passes")
        print(f"Avg tokens/step: {stats['avg_tokens_per_step']:.2f}")
    
    # Calculate effective_gen_length
    if analyze_nfe:
        prompt_len = prompt.shape[1]
        generated_tokens = x[0, prompt_len:].tolist()
        first_eot_pos = None
        for idx, token in enumerate(generated_tokens):
            if token in EOT_TOKEN_IDS:
                first_eot_pos = idx
                break
        nfe_stats['effective_gen_length'] = first_eot_pos if first_eot_pos is not None else gen_length
        return x, stats, nfe_stats
    
    return x, stats


def eb_sampler_decode(
    model, 
    tokenizer, 
    input_ids: torch.Tensor, 
    gen_length: int,
    steps: int = 128,
    block_length: int = 128,
    # EB Sampler parameters
    eb_gamma: float = 0.1,
    remasking: str = 'low_confidence',
    # Generation parameters
    temperature: float = 0.0,
    mask_id: int = 126336,
    softmax_dtype: str = "float64",
    confidence_eos_eot_inf: bool = False,  # Whether to set EOT (126081) confidence to -inf
    analyze_nfe: bool = False,
):
    """
    EB Sampler generation wrapper matching KLASS interface.
    
    Uses entropy-based selection to determine unmasking.
    
    Args:
        model: LLaDA model
        tokenizer: Tokenizer (unused but kept for interface compatibility)
        input_ids: Input prompt tensor (batch_size, prompt_len)
        gen_length: Number of tokens to generate
        steps: Sampling steps, less than or equal to gen_length
        block_length: Block length for semi-autoregressive generation
        eb_gamma: Entropy budget threshold for EB sampler
        remasking: Remasking strategy - 'low_confidence', 'topk_margin', 'entropy', or 'random'
        temperature: Categorical distribution sampling temperature
        mask_id: The token id of [MASK]
        softmax_dtype: "float64" (default) or "bfloat16" for softmax computation
        confidence_eos_eot_inf: Whether to set EOT (126081) token confidence to -inf
        analyze_nfe: If True, track effective vs EOT-only NFE per step/block.
        
    Returns:
        (output_ids, used_steps, nfe_stats): Generated sequence, steps used, and NFE analysis (if analyze_nfe=True)
    """
    # Call EB Sampler generation
    if analyze_nfe:
        x_output, stats, nfe_stats = generate_eb(
            model=model,
            prompt=input_ids,
            attention_mask=None,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            remasking=remasking,
            temperature=temperature,
            mask_id=mask_id,
            eb_gamma=eb_gamma,
            verbose=False,
            softmax_dtype=softmax_dtype,
            confidence_eos_eot_inf=confidence_eos_eot_inf,
            analyze_nfe=True,
        )
        used_steps = stats['total_steps']
        return x_output, used_steps, nfe_stats
    else:
        x_output, stats = generate_eb(
            model=model,
            prompt=input_ids,
            attention_mask=None,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            remasking=remasking,
            temperature=temperature,
            mask_id=mask_id,
            eb_gamma=eb_gamma,
            verbose=False,
            softmax_dtype=softmax_dtype,
            confidence_eos_eot_inf=confidence_eos_eot_inf,
            analyze_nfe=False,
        )
        used_steps = stats['total_steps']
        return x_output, used_steps
