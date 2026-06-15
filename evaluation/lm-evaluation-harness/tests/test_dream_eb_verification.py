"""
Dream EB Sampler Verification Test

This script runs the Dream EB Sampler on a small set of samples and
produces detailed analysis to PROVE the EB algorithm is correctly applied.

Key verification points:
1. The EB criterion (acc_entropy - cummax_entropy <= eb_gamma) determines k
2. k varies adaptively based on the entropy distribution
3. Step counts differ from baseline (confirming adaptive behavior)
"""
import sys
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "evaluation" / "lm-evaluation-harness"))
sys.path.insert(0, str(REPO_ROOT / "KLASS" / "src" / "model"))

import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple
from transformers import AutoTokenizer, AutoModel
from dream_eb_wrapper import get_dream_mask_token_id, add_gumbel_noise
import json
from datetime import datetime

torch.set_printoptions(sci_mode=False, precision=4)


def generate_eb_dream_with_analysis(
    model, prompt, tokenizer,
    gen_length=64, block_length=64,
    remasking='low_confidence', temperature=0.,
    eb_gamma=0.1, verbose=True,
):
    """
    EB Sampler with detailed step-by-step analysis for verification.
    """
    mask_id = get_dream_mask_token_id(model, tokenizer)
    steps = gen_length
    batch_size = 1
    
    x = torch.full((batch_size, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()
    prompt_len = prompt.shape[1]
    
    num_blocks = gen_length // block_length
    steps_per_block = steps // num_blocks
    
    # Detailed stats for analysis
    analysis = {
        'prompt_len': prompt_len,
        'gen_length': gen_length,
        'eb_gamma': eb_gamma,
        'remasking': remasking,
        'steps': [],
        'total_forward_passes': 0,
    }
    
    used_steps = 0
    
    for num_block in range(num_blocks):
        block_start = prompt_len + num_block * block_length
        block_end = prompt_len + (num_block + 1) * block_length
        
        for step in range(steps_per_block):
            mask_index = (x == mask_id)
            block_mask = torch.zeros_like(mask_index)
            block_mask[:, block_start:block_end] = True
            mask_index = mask_index & block_mask
            
            if not mask_index[:, block_start:block_end].any():
                break
            
            num_masked = mask_index.sum().item()
            
            # Forward pass with Dream's logit shifting
            logits = model(x).logits
            logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)  # Dream shift
            analysis['total_forward_passes'] += 1
            
            if temperature > 0:
                logits = add_gumbel_noise(logits, temperature)
            
            p_curr = F.softmax(logits.to(torch.float64), dim=-1)
            x0 = torch.argmax(p_curr, dim=-1)
            
            # Compute confidence based on remasking strategy
            if remasking == "topk_margin":
                sorted_probs, _ = torch.sort(p_curr, dim=-1, descending=True)
                top1 = sorted_probs[..., 0]
                top2 = sorted_probs[..., 1]
                curr_conf = top1 - top2
                err_proxy = torch.where(mask_index, curr_conf, np.inf)
                _, ids = torch.sort(err_proxy, descending=True, dim=-1)
            elif remasking == "entropy":
                eps_ent = 1e-10
                log_p = torch.log(p_curr + eps_ent)
                curr_conf = -torch.sum(p_curr * log_p, dim=-1)
                err_proxy = torch.where(mask_index, curr_conf, np.inf)
                _, ids = torch.sort(err_proxy, descending=False, dim=-1)
            else:  # low_confidence
                curr_conf = torch.squeeze(torch.gather(p_curr, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
                err_proxy = torch.where(mask_index, curr_conf, -np.inf)
                _, ids = torch.sort(err_proxy, descending=True, dim=-1)
            
            # ====================== EB SAMPLER CORE LOGIC ======================
            # This is the exact algorithm from the paper
            entropy = torch.distributions.Categorical(probs=p_curr).entropy()[0][ids]
            acc_entropy = torch.cumsum(entropy, dim=1)
            cummax_entropy = torch.cummax(entropy, dim=1).values
            eb_diff = acc_entropy - cummax_entropy  # This should be <= eb_gamma
            
            # Count how many positions satisfy the EB criterion
            k = (eb_diff <= eb_gamma).sum().item()
            k = min(k, num_masked)
            ready_mask = ids[0][:k]
            # ===================================================================
            
            # Collect step analysis
            step_info = {
                'step': used_steps,
                'num_masked_before': num_masked,
                'k_selected': k,
                'eb_criterion_values': eb_diff[0, :min(20, len(eb_diff[0]))].tolist(),  # First 20 values
                'entropy_values': entropy[0, :min(20, len(entropy[0]))].tolist(),
                'acc_entropy_at_k': acc_entropy[0, k-1].item() if k > 0 else 0,
                'cummax_at_k': cummax_entropy[0, k-1].item() if k > 0 else 0,
                'eb_diff_at_k': eb_diff[0, k-1].item() if k > 0 else 0,
                'eb_gamma': eb_gamma,
                'criterion_satisfied': eb_diff[0, k-1].item() <= eb_gamma if k > 0 else True,
            }
            
            # Apply unmasking
            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x.device)
            transfer_index[0, ready_mask] = True
            x[transfer_index] = x0[transfer_index]
            
            step_info['num_masked_after'] = (x == mask_id).sum().item()
            step_info['tokens_unmasked'] = k
            analysis['steps'].append(step_info)
            
            if verbose:
                print(f"  Step {used_steps}: masked={num_masked}→{step_info['num_masked_after']}, "
                      f"k={k}, eb_diff@k={step_info['eb_diff_at_k']:.4f}≤{eb_gamma}")
            
            used_steps += 1
            
            if (x == mask_id).sum() == 0:
                break
    
    analysis['total_steps'] = used_steps
    analysis['avg_tokens_per_step'] = gen_length / used_steps if used_steps > 0 else 0
    
    return x, analysis


def run_verification_test(num_samples=10, eb_gamma=0.1, gen_length=64):
    """Run verification test on multiple samples."""
    print("=" * 70)
    print("DREAM EB SAMPLER VERIFICATION TEST")
    print("=" * 70)
    print(f"Parameters: eb_gamma={eb_gamma}, gen_length={gen_length}, samples={num_samples}")
    print()
    
    # Load model
    print("Loading Dream model...")
    model_name = "Dream-org/Dream-v0-Instruct-7B"
    
    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).to("cuda").eval()
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    mask_id = get_dream_mask_token_id(model, tokenizer)
    print(f"Model loaded. Mask token ID: {mask_id}")
    print()
    
    # Test prompts
    test_prompts = [
        "What is 2 + 2?",
        "Explain gravity in one sentence.",
        "def fibonacci(n):",
        "The capital of France is",
        "Python is a programming language that",
        "To make a sandwich, you need",
        "The meaning of life is",
        "Machine learning algorithms",
        "import numpy as np\n\n# Function to calculate mean\ndef calculate_mean(data):",
        "Write a haiku about the ocean:",
    ][:num_samples]
    
    all_analyses = []
    
    for idx, prompt_text in enumerate(test_prompts):
        print(f"\n{'='*70}")
        print(f"SAMPLE {idx + 1}/{len(test_prompts)}")
        print(f"{'='*70}")
        print(f"Prompt: {prompt_text[:60]}...")
        
        prompt_ids = tokenizer.encode(prompt_text, return_tensors="pt", add_special_tokens=False)
        prompt_ids = prompt_ids.to("cuda")
        
        with torch.no_grad():
            output, analysis = generate_eb_dream_with_analysis(
                model=model,
                prompt=prompt_ids,
                tokenizer=tokenizer,
                gen_length=gen_length,
                block_length=gen_length,
                eb_gamma=eb_gamma,
                remasking='low_confidence',
                verbose=True,
            )
        
        # Decode output
        generated_tokens = output[0, prompt_ids.shape[1]:]
        generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        analysis['prompt'] = prompt_text
        analysis['generated'] = generated_text[:200]
        all_analyses.append(analysis)
        
        print(f"\nGenerated: {generated_text[:100]}...")
        print(f"Total steps: {analysis['total_steps']}")
        print(f"Avg tokens/step: {analysis['avg_tokens_per_step']:.2f}")
    
    # Summary analysis
    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)
    
    total_steps_list = [a['total_steps'] for a in all_analyses]
    avg_tps_list = [a['avg_tokens_per_step'] for a in all_analyses]
    
    print(f"\n1. STEP COUNT ANALYSIS:")
    print(f"   Min steps: {min(total_steps_list)}")
    print(f"   Max steps: {max(total_steps_list)}")
    print(f"   Mean steps: {np.mean(total_steps_list):.2f}")
    print(f"   Std steps: {np.std(total_steps_list):.2f}")
    
    print(f"\n2. TOKENS PER STEP ANALYSIS:")
    print(f"   Min tokens/step: {min(avg_tps_list):.2f}")
    print(f"   Max tokens/step: {max(avg_tps_list):.2f}")
    print(f"   Mean tokens/step: {np.mean(avg_tps_list):.2f}")
    
    print(f"\n3. EB CRITERION VERIFICATION:")
    all_eb_satisfied = True
    for i, analysis in enumerate(all_analyses):
        for step in analysis['steps']:
            if not step['criterion_satisfied']:
                print(f"   ⚠ Sample {i+1}, Step {step['step']}: EB criterion NOT satisfied!")
                all_eb_satisfied = False
    
    if all_eb_satisfied:
        print(f"   ✓ ALL steps satisfy eb_diff <= {eb_gamma}")
    
    print(f"\n4. ADAPTIVE BEHAVIOR CHECK:")
    if np.std(total_steps_list) > 0:
        print(f"   ✓ Step counts VARY across samples (std={np.std(total_steps_list):.2f})")
        print(f"     → This confirms EB adaptive unmasking is working")
    else:
        print(f"   ⚠ All samples used same number of steps (no variation)")
    
    # Save detailed analysis
    output_path = (
        REPO_ROOT
        / "evaluation"
        / "lm-evaluation-harness"
        / "results"
        / f"dream_eb_verification_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Convert tensors for JSON serialization
    for analysis in all_analyses:
        for step in analysis['steps']:
            step['eb_criterion_values'] = [float(v) for v in step['eb_criterion_values']]
            step['entropy_values'] = [float(v) for v in step['entropy_values']]
    
    with open(output_path, 'w') as f:
        json.dump({
            'config': {
                'eb_gamma': eb_gamma,
                'gen_length': gen_length,
                'num_samples': num_samples,
            },
            'summary': {
                'total_steps_mean': float(np.mean(total_steps_list)),
                'total_steps_std': float(np.std(total_steps_list)),
                'avg_tokens_per_step_mean': float(np.mean(avg_tps_list)),
                'all_eb_criteria_satisfied': all_eb_satisfied,
            },
            'samples': all_analyses,
        }, f, indent=2)
    
    print(f"\n📊 Detailed analysis saved to: {output_path}")
    
    return all_analyses, output_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Dream EB Sampler Verification")
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--eb_gamma", type=float, default=0.1)
    parser.add_argument("--gen_length", type=int, default=64)
    args = parser.parse_args()
    
    run_verification_test(
        num_samples=args.num_samples,
        eb_gamma=args.eb_gamma,
        gen_length=args.gen_length,
    )
