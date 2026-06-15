"""
Dream DAPD model wrapper for lm-evaluation-harness.
Enables evaluation of DAPD decoding on Dream model for HumanEval, MBPP, GSM8K, etc.
"""
import sys
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from typing import List
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from transformers import AutoTokenizer, AutoModel

# Import Dream DAPD functions
from dapd.dream_generation import dream_generate_dapd, dream_generate_dapd_with_blocks
from dapd.dream_core import get_dream_mask_token_id
from dapd.core import validate_dapd_algorithm
from dapd.latency import compute_tokens_per_second, sync_if_cuda


@register_model("dream-dapd")
class DreamDAPDModel(LM):
    """
    Dream DAPD: Training-Free Latent Dependency Graph Decoding for Dream model.
    
    Usage:
        lm_eval --model dream-dapd \\
                --model_args pretrained=Dream-org/Dream-v0-Instruct-7B,tau_min=0.005,tau_max=0.05,alg=dapd_staged \\
                --tasks humaneval \\
                --batch_size 1
    """
    
    def __init__(
        self,
        pretrained: str = "Dream-org/Dream-v0-Instruct-7B",
        batch_size: int = 1,
        max_gen_toks: int = 256,
        # DAPD paper parameters
        tau_min: float = 0.001,
        tau_max: float = 0.05,
        layer_ratio: float = 0.3,
        # Paper-facing DAPD algorithm selector.
        alg: str = "dapd_staged",
        # Block length for compatibility
        block_length: int = 0,  # Block length (0 = gen_length, for logging)
        # Logging
        summary_file: str = "",
        task_name: str = "",
        **kwargs,
    ):
        super().__init__()
        
        device = kwargs.pop('device', 'cuda')
        if kwargs:
            raise ValueError(f"Unsupported model_args for public Dream DAPD: {sorted(kwargs)}")
        
        self.pretrained = pretrained
        self._device = torch.device(device)
        self._batch_size = int(batch_size)
        self._max_gen_toks = int(max_gen_toks)
        
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.layer_ratio = float(layer_ratio)
        
        self.dapd_algorithm = validate_dapd_algorithm(alg)
        
        # Block length for compatibility
        self.block_length = int(block_length) if block_length else 0
        
        # Logging
        self.summary_file = summary_file
        self.task_name = task_name
        
        print(f"Loading Dream model: {pretrained}")
        print(f"DAPD alg={self.dapd_algorithm}, tau=[{tau_min}, {tau_max}]")
        print("Dream confidence=max_prob")
        
        self.model = AutoModel.from_pretrained(
            pretrained,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).to(self._device).eval()
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained,
            trust_remote_code=True,
        )
        self.tokenizer.padding_side = 'left'
        
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        self.mask_token_id = get_dream_mask_token_id(self.model, self.tokenizer)
        print(f"Mask token ID: {self.mask_token_id}")
    
    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id
    
    @property
    def tokenizer_name(self):
        return self.pretrained
    
    @property
    def max_length(self):
        return 4096
    
    @property
    def max_gen_toks(self):
        return self._max_gen_toks
    
    @property
    def batch_size(self):
        return self._batch_size
    
    @property
    def device(self):
        return self._device
    
    def tok_encode(self, string: str, **kwargs) -> List[int]:
        return self.tokenizer.encode(string, add_special_tokens=False)
    
    def tok_decode(self, tokens, **kwargs) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=True)
    
    def apply_chat_template(
        self, chat_history: List[dict], add_generation_prompt: bool = True
    ) -> str:
        """Apply chat template to a list of chat history between user and model."""
        return self.tokenizer.apply_chat_template(
            chat_history,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    
    def generate_until(self, requests, disable_tqdm: bool = False) -> List[str]:
        """Generate text until stop sequences are reached using DAPD."""
        from tqdm import tqdm
        import time
        
        results = []
        dapd_stats = {
            'steps': [],
            'tokens_per_step': [],
            'generation_times': [],
        }
        sample_details = []
        
        for idx, request in enumerate(tqdm(requests, disable=disable_tqdm, desc="Generating")):
            context, gen_kwargs = request.args
            
            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]
            
            max_gen_toks = self._max_gen_toks
            
            # Encode context
            context_enc = self.tokenizer.encode(context, return_tensors="pt", add_special_tokens=False)
            context_enc = context_enc.to(self._device)
            
            # MBPP-specific: Truncate input if total sequence would exceed 2048 tokens
            # This handles Sample 483 which has abnormally long test cases (4717 tokens)
            if self.task_name == 'mbpp':
                max_input_length = 2048 - max_gen_toks  # Reserve space for generation
                if context_enc.shape[1] > max_input_length:
                    original_len = context_enc.shape[1]
                    context_enc = context_enc[:, -max_input_length:]  # Keep rightmost (most recent) tokens
                    print(f"  [Truncated] Sample {idx+1}: {original_len} -> {context_enc.shape[1]} tokens (max_input={max_input_length})", flush=True)
            
            # Generate with DAPD
            sync_if_cuda(self._device)
            start_time = time.perf_counter()
            
            with torch.no_grad():
                actual_block_length = self.block_length if self.block_length > 0 else max_gen_toks
                use_blockwise_dapd = 0 < actual_block_length < max_gen_toks
                if use_blockwise_dapd and max_gen_toks % actual_block_length != 0:
                    raise ValueError(
                        f"block_length ({actual_block_length}) must divide gen_length ({max_gen_toks}) "
                        "for block-aware Dream DAPD decoding."
                    )
                if use_blockwise_dapd:
                    output, stats = dream_generate_dapd_with_blocks(
                        model=self.model,
                        tokenizer=self.tokenizer,
                        input_ids=context_enc,
                        gen_length=max_gen_toks,
                        block_length=actual_block_length,
                        attention_scope="global",
                        layer_ratio=self.layer_ratio,
                        tau_min=self.tau_min,
                        tau_max=self.tau_max,
                        dapd_alg=self.dapd_algorithm,
                        verbose=False,
                    )
                else:
                    output, stats = dream_generate_dapd(
                        model=self.model,
                        tokenizer=self.tokenizer,
                        input_ids=context_enc,
                        max_new_tokens=max_gen_toks,
                        layer_ratio=self.layer_ratio,
                        tau_min=self.tau_min,
                        tau_max=self.tau_max,
                        dapd_alg=self.dapd_algorithm,
                        verbose=False,
                    )
            
            sync_if_cuda(self._device)
            gen_time = time.perf_counter() - start_time
            
            # Collect stats
            total_steps = stats.get('total_steps', 0)
            avg_tokens_per_step = stats.get('avg_tokens_per_step', 0)
            token_per_second = compute_tokens_per_second(max_gen_toks, gen_time)
            dapd_stats['steps'].append(total_steps)
            dapd_stats['tokens_per_step'].append(avg_tokens_per_step)
            dapd_stats['generation_times'].append(gen_time)
            
            # Decode only generated tokens
            generated_tokens = output[0, context_enc.shape[1]:]
            generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            
            # Save raw output BEFORE stop sequence parsing (truly raw model output)
            raw_output = generated_text
            
            # Calculate valid token length (excluding EOS/EOT token - they are the same for Dream: 151643)
            eos_token_id = 151643  # Dream's eos_token_id == tokenizer.eos_token_id
            valid_tokens = [t for t in generated_tokens.tolist() if t != eos_token_id]
            raw_output_length = len(valid_tokens)
            
            # Apply stop sequences
            for stop_seq in until:
                if stop_seq in generated_text:
                    generated_text = generated_text.split(stop_seq)[0]
            
            results.append(generated_text)
            
            sample_details.append({
                'sample_idx': idx,
                'output': generated_text,
                'raw_output': raw_output,
                'raw_output_length': raw_output_length,
                'steps': total_steps,
                'avg_tokens_per_step': round(avg_tokens_per_step, 1),
                'token_per_second': round(token_per_second, 3),
                'time': round(gen_time, 2),
            })
            
            # Console log
            output_preview = generated_text[:50].replace('\n', ' ') + "..." if len(generated_text) > 50 else generated_text.replace('\n', ' ')
            print(f"  [{idx+1}/{len(requests)}] Steps={total_steps} | TPS={token_per_second:.1f} | Tok/Step={avg_tokens_per_step:.1f} | Time={gen_time:.2f}s | {output_preview}", flush=True)
            
            # Memory cleanup after each sample to prevent GPU memory accumulation
            del output, stats, context_enc, generated_tokens
            torch.cuda.empty_cache()
            import gc
            gc.collect()

        
        # Summary
        if dapd_stats['steps']:
            avg_steps = sum(dapd_stats['steps']) / len(dapd_stats['steps'])
            avg_tokens_per_step = sum(dapd_stats['tokens_per_step']) / len(dapd_stats['tokens_per_step'])
            avg_time = sum(dapd_stats['generation_times']) / len(dapd_stats['generation_times'])
            total_time = sum(dapd_stats['generation_times'])
            token_per_second = compute_tokens_per_second(len(results) * self._max_gen_toks, total_time)
            print(f"\n📊 Dream DAPD Summary: {len(results)} samples")
            print(f"   Avg Steps: {avg_steps:.1f}, TPS: {token_per_second:.1f}, Avg Tok/Step: {avg_tokens_per_step:.1f}, Avg Time: {avg_time:.2f}s")
        
        # Save to summary CSV if specified
        if self.summary_file:
            import csv
            import datetime
            
            avg_steps = sum(dapd_stats['steps']) / len(dapd_stats['steps']) if dapd_stats['steps'] else 0
            avg_tokens_per_step = sum(dapd_stats['tokens_per_step']) / len(dapd_stats['tokens_per_step']) if dapd_stats['tokens_per_step'] else 0
            avg_time = sum(dapd_stats['generation_times']) / len(dapd_stats['generation_times']) if dapd_stats['generation_times'] else 0
            total_time = sum(dapd_stats['generation_times'])
            token_per_second = compute_tokens_per_second(len(results) * self._max_gen_toks, total_time)
            
            file_exists = os.path.exists(self.summary_file)
            with open(self.summary_file, 'a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(['timestamp', 'task', 'alg',
                                    'tau_min', 'tau_max',
                                    'gen_length', 'block_length', 'num_samples', 
                                    'avg_steps', 'avg_tokens_per_step', 'avg_time',
                                    'token_per_second', 'avg_raw_output_length',
                                    'metric_name', 'metric_value'])
                writer.writerow([
                    datetime.datetime.now().isoformat(),
                    self.task_name,
                    self.dapd_algorithm,
                    self.tau_min,
                    self.tau_max,
                    self._max_gen_toks,
                    self.block_length if self.block_length > 0 else self._max_gen_toks,
                    len(results),
                    round(avg_steps, 1),
                    round(avg_tokens_per_step, 2),
                    round(avg_time, 2),
                    round(token_per_second, 3),
                    round(sum(s['raw_output_length'] for s in sample_details) / len(sample_details), 1) if sample_details else 0,
                    '',  # metric_name will be filled by update_summary_with_metrics.py
                    ''   # metric_value will be filled by update_summary_with_metrics.py
                ])
            print(f"📝 Summary appended to {self.summary_file}")
        
        return results
    
    def loglikelihood(self, requests, disable_tqdm: bool = False):
        """Compute log-likelihood - not supported for discrete diffusion models."""
        raise NotImplementedError(
            "loglikelihood is not supported for discrete diffusion models. "
            "Use generation tasks (HumanEval, MBPP, GSM8K) instead."
        )
    
    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("loglikelihood_rolling not supported for Dream DAPD")


if __name__ == "__main__":
    print("Dream DAPD model wrapper for lm-evaluation-harness")
    print("Usage: lm_eval --model dream-dapd --model_args pretrained=Dream-org/Dream-v0-Instruct-7B --tasks humaneval")
