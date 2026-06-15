"""
Dream EB Sampler Wrapper

EB Sampler implementation adapted for Dream model.
Reference: "Accelerated Sampling from Masked Diffusion Models via Entropy Bounded Unmasking"
           (https://arxiv.org/abs/2505.24857)

This implementation maintains EXACT algorithm equivalence with LLaDA EB sampler,
with only model-specific adaptations:
1. Logit shifting: Dream requires torch.cat([logits[:,:1], logits[:, :-1]], dim=1)
2. Dynamic mask token ID retrieval via get_dream_mask_token_id()
"""
import os
import json
import torch
import numpy as np
import torch.nn.functional as F
import math
from typing import Tuple

torch.set_printoptions(sci_mode=False, precision=3)


def get_dream_mask_token_id(model, tokenizer) -> int:
    """
    Get the mask token ID for Dream model.
    
    Note: model.generation_config.mask_token_id may be None,
    so we use tokenizer.mask_token_id instead.
    """
    if tokenizer.mask_token_id is not None:
        return tokenizer.mask_token_id
    if hasattr(model, 'generation_config') and model.generation_config.mask_token_id is not None:
        return model.generation_config.mask_token_id
    if hasattr(model.config, 'mask_token_id') and model.config.mask_token_id is not None:
        return model.config.mask_token_id
    raise ValueError("Cannot find mask_token_id in tokenizer or model config")


def add_gumbel_noise(logits, temperature):
    """The Gumbel max is a method for sampling categorical distributions.
    
    IDENTICAL to LLaDA implementation.
    """
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(block_mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    """
    block_mask_index: (B, L) bool – which positions are masked in the current block
    returns: (B, steps) int – how many tokens to transfer at each step per batch item
    
    IDENTICAL to LLaDA implementation.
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
def generate_eb_dream(
    model, prompt, 
    attention_mask=None, steps=128, gen_length=128, block_length=128,
    remasking='low_confidence', temperature=0., mask_id=None,
    eb_gamma=0.1, confidence_eos_eot_inf=False, verbose=False,
):
    """
    EB Sampler decoding for Dream model.
    
    Decoding strategy: Unmask tokens based on entropy budget constraint.
    Key criterion: acc_entropy - cummax_entropy <= eb_gamma
    
    This is ALGORITHMICALLY IDENTICAL to LLaDA's generate_eb(), with only
    model-specific adaptations:
    - Logit shifting for Dream: logits = torch.cat([logits[:,:1], logits[:, :-1]], dim=1)
    
    Args:
        model: Dream model instance
        prompt: Input prompt tensor (batch_size, prompt_len)
        attention_mask: Optional attention mask
        steps: Maximum number of generation steps (set to gen_length in practice)
        gen_length: Number of tokens to generate
        block_length: Block length for semi-autoregressive generation
        remasking: Confidence computation strategy - 'low_confidence', 'topk_margin', 'entropy'
        temperature: Sampling temperature (0 = greedy)
        mask_id: Mask token ID for Dream model
        eb_gamma: Entropy budget threshold (key EB parameter)
        verbose: Whether to print summary statistics
        confidence_eos_eot_inf: Whether to set EOS/EOT confidence to -inf (LLaDA Appendix B.4)
        
    Returns:
        x: Generated sequence tensor
        stats: Generation statistics dictionary
    """
    # [IDENTICAL to LLaDA] Set steps = gen_length (as per original implementation)
    steps = gen_length
    batch_size = 1  # batch always 1
    
    # [IDENTICAL] Initialize sequence with mask tokens
    x = torch.full((batch_size, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    # [IDENTICAL] Block-based generation setup
    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    used_steps = 0

    # [IDENTICAL] Statistics tracking
    stats = {
        'total_steps': 0, 'tokens_per_step': [], 'total_forward_passes': 0,
        # Unmask order tracking
        'generation_order': torch.zeros(batch_size, gen_length, dtype=torch.long, device=x.device),
        'step_positions': [],
        'step_confidence': [],
        'step_entropy_minus_cummax': [],
    }
    
    # EOS/EOT token IDs for Dream (non-effective tokens)
    # Dream model EOS token (not LLaDA's 126081)
    EOS_TOKEN_ID = 151643

    for num_block in range(num_blocks):
        block_start = prompt.shape[1] + num_block * block_length
        block_end = prompt.shape[1] + (num_block + 1) * block_length
        block_mask_index = (x[:, block_start:block_end] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)

        for step in range(steps_per_block):
            # [IDENTICAL] Compute mask indices
            mask_index = (x == mask_id)
            block_mask = torch.zeros_like(mask_index)
            block_mask[:, block_start:block_end] = True
            mask_index = mask_index & block_mask

            # [IDENTICAL] Break if all tokens in current block are unmasked
            if not mask_index[:, block_start:block_end].any():
                break

            # ===== DREAM-SPECIFIC: Model forward pass with logit shifting =====
            logits = model(x).logits
            # Dream-specific logit shifting (aligns predictions with positions)
            logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
            # ===================================================================
            
            stats['total_forward_passes'] += 1
            
            # [IDENTICAL] Apply temperature via Gumbel noise
            if temperature > 0:
                logits = add_gumbel_noise(logits, temperature)
            
            # [IDENTICAL] Compute softmax and predictions
            p_curr = F.softmax(logits.to(torch.float64), dim=-1)
            x0 = torch.argmax(p_curr, dim=-1)

            # [IDENTICAL] Compute confidence according to remasking strategy
            if remasking == "topk_margin":
                sorted_probs, _ = torch.sort(p_curr, dim=-1, descending=True)
                top1 = sorted_probs[..., 0]
                top2 = sorted_probs[..., 1]
                curr_conf = top1 - top2

                # Apply confidence_eos_eot_inf: set EOS confidence to -1e9
                if confidence_eos_eot_inf:
                    eos_mask = (x0 == EOS_TOKEN_ID)
                    curr_conf = torch.where(eos_mask, torch.tensor(-1e9, device=curr_conf.device), curr_conf)

                # sorting (higher confidence: lower error)
                err_proxy = torch.where(mask_index, curr_conf, np.inf)
                _, ids = torch.sort(err_proxy, descending=True, dim=-1)

            elif remasking == "entropy":
                eps_ent = 1e-10
                log_p = torch.log(p_curr + eps_ent)
                curr_conf = -torch.sum(p_curr * log_p, dim=-1)  # negative entropy

                # Apply confidence_eos_eot_inf: set EOS confidence to -1e9
                if confidence_eos_eot_inf:
                    eos_mask = (x0 == EOS_TOKEN_ID)
                    curr_conf = torch.where(eos_mask, torch.tensor(-1e9, device=curr_conf.device), curr_conf)

                # sorting (lower entropy: higher confidence)
                err_proxy = torch.where(mask_index, curr_conf, np.inf)
                _, ids = torch.sort(err_proxy, descending=False, dim=-1)
                
            else:  # default: low_confidence
                curr_conf = torch.squeeze(torch.gather(p_curr, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
                
                # Apply confidence_eos_eot_inf: set EOS (151643) confidence to -1e9
                # Use -1e9 instead of -inf to avoid conflicts with unmask logic
                if confidence_eos_eot_inf:
                    eos_mask = (x0 == EOS_TOKEN_ID)
                    curr_conf = torch.where(eos_mask, torch.tensor(-1e9, device=curr_conf.device), curr_conf)
                
                err_proxy = torch.where(mask_index, curr_conf, -np.inf) 
                _, ids = torch.sort(err_proxy, descending=True, dim=-1) 

            # ==================== EB SAMPLER CORE LOGIC ====================
            # This is the key algorithm from the paper:
            # Select tokens where cumulative entropy minus running max entropy <= gamma
            #
            # IDENTICAL to LLaDA implementation:
            entropy = torch.distributions.Categorical(probs=p_curr).entropy()[0][ids]
            acc_entropy = torch.cumsum(entropy, dim=1)
            cummax_entropy = torch.cummax(entropy, dim=1).values
            k = (acc_entropy - cummax_entropy <= eb_gamma).sum()
            k = torch.minimum(k, mask_index.sum())
            ready_mask = ids[0][:k]
            # ================================================================

            # [IDENTICAL] Create transfer index and apply unmasking
            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x.device)

            for j in range(batch_size):
                ready_indices = ready_mask
                selected_indices = ready_indices
                transfer_index[j, selected_indices] = True

                # [IDENTICAL] Statistics tracking
                stats['tokens_per_step'].append(len(ready_indices))
                stats['step_positions'].append(selected_indices.tolist())
                stats['step_confidence'].append(curr_conf[j, selected_indices].tolist())
                stats['step_entropy_minus_cummax'].append(
                    (acc_entropy[j, selected_indices] - cummax_entropy[j, selected_indices]).tolist()
                )

                for s in selected_indices:
                    stats['generation_order'][j, s - prompt.shape[1]] = step + 1

            # [IDENTICAL] Apply unmasking
            x[transfer_index] = x0[transfer_index]
            used_steps += 1
            stats['total_steps'] = used_steps

    # [IDENTICAL] Compute average tokens per step
    stats['avg_tokens_per_step'] = sum(stats['tokens_per_step']) / max(len(stats['tokens_per_step']), 1)

    if verbose:
        print(f"\nSummary: {stats['total_steps']} steps, {stats['total_forward_passes']} forward passes")
        print(f"Avg tokens/step: {stats['avg_tokens_per_step']:.2f}")
    
    return x, stats


def dream_eb_sampler_decode(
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
    mask_id: int = None,
    # EOS handling (LLaDA Appendix B.4)
    confidence_eos_eot_inf: bool = False,
) -> Tuple[torch.Tensor, int]:
    """
    Dream EB Sampler generation wrapper.
    
    Uses entropy-based selection to determine unmasking.
    Interface is IDENTICAL to LLaDA's eb_sampler_decode().
    
    Args:
        model: Dream model
        tokenizer: Tokenizer (used to get mask_id if not provided)
        input_ids: Input prompt tensor (batch_size, prompt_len)
        gen_length: Number of tokens to generate
        steps: Sampling steps, less than or equal to gen_length
        block_length: Block length for semi-autoregressive generation
        eb_gamma: Entropy budget threshold for EB sampler
        remasking: Remasking strategy - 'low_confidence', 'topk_margin', 'entropy'
        temperature: Categorical distribution sampling temperature
        mask_id: The token id of [MASK] (if None, retrieved from tokenizer/model)
        confidence_eos_eot_inf: Whether to set EOS/EOT confidence to -inf (LLaDA Appendix B.4)
        
    Returns:
        (output_ids, used_steps): Generated sequence and number of steps used
    """
    # Get mask_id dynamically if not provided
    if mask_id is None:
        mask_id = get_dream_mask_token_id(model, tokenizer)
    
    # Call EB Sampler generation (Dream-adapted)
    x_output, stats = generate_eb_dream(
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
        confidence_eos_eot_inf=confidence_eos_eot_inf,
        verbose=False,
    )
    
    # Extract number of steps used
    used_steps = stats['total_steps']
    
    return x_output, used_steps
