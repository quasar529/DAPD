"""
Dream Fast-dLLM model wrapper for lm-evaluation-harness.
Enables evaluation of Fast-dLLM block-based parallel decoding on Dream model.

Based on: https://github.com/NVIDIA/Fast-dLLM

Fast-dLLM uses block-based generation with KV cache for efficient decoding
of discrete diffusion models.
"""
import sys
import os
from pathlib import Path

# Resolve Fast-dLLM paths relative to the current repo checkout.
REPO_ROOT = Path(__file__).resolve().parents[4]
FAST_DLLM_ROOT = Path(os.environ.get("FAST_DLLM_ROOT", REPO_ROOT / "baselines" / "Fast-dLLM"))
FAST_DLLM_DREAM_ROOT = FAST_DLLM_ROOT / "dream"
for path in (REPO_ROOT, FAST_DLLM_DREAM_ROOT, FAST_DLLM_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

# Fast-dLLM's LLaDA and Dream code both use a top-level package named `model`.
# Drop a previously loaded sibling baseline package before importing Dream.
_existing_model = sys.modules.get("model")
if _existing_model is not None and str(FAST_DLLM_DREAM_ROOT) not in str(getattr(_existing_model, "__file__", "")):
    for _module_name in list(sys.modules):
        if _module_name == "model" or _module_name.startswith("model."):
            del sys.modules[_module_name]

import types
import time
import json
import datetime
import torch
from typing import List, Optional, Tuple
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from transformers import AutoTokenizer
from dapd.latency import compute_tokens_per_second, sync_if_cuda

# Import Fast-dLLM Dream components
from model.modeling_dream import DreamModel
from model.generation_utils_block import (
    DreamGenerationMixin,
    DreamGenerationConfig,
    DreamModelOutput,
)


def get_dream_mask_token_id(model, tokenizer):
    """Get the mask token ID for Dream model."""
    if hasattr(model.config, 'mask_token_id') and model.config.mask_token_id is not None:
        return model.config.mask_token_id
    if hasattr(tokenizer, 'mask_token_id') and tokenizer.mask_token_id is not None:
        return tokenizer.mask_token_id
    # Default Dream mask token ID
    return 126336


@register_model("dream-fast-dllm")
class DreamFastDLLMModel(LM):
    """
    Dream Fast-dLLM: Block-based parallel decoding for Dream diffusion model.
    
    This wrapper implements the Fast-dLLM decoding strategy which:
    1. Divides generation into blocks of size `block_length`
    2. Uses KV cache for efficient computation
    3. Supports confidence threshold early-exit or entropy-based unmasking
    
    Usage:
        # Entropy algorithm (default)
        lm_eval --model dream-fast-dllm \\
                --model_args pretrained=Dream-org/Dream-v0-Instruct-7B,steps=128,block_length=32 \\
                --tasks humaneval \\
                --batch_size 1
        
        # Confidence threshold mode
        lm_eval --model dream-fast-dllm \\
                --model_args pretrained=Dream-org/Dream-v0-Instruct-7B,alg=confidence_threshold,threshold=0.9 \\
                --tasks gsm8k
        
        # Dual cache mode
        lm_eval --model dream-fast-dllm \\
                --model_args pretrained=Dream-org/Dream-v0-Instruct-7B,dual_cache=True,block_length=64 \\
                --tasks mbpp
    """
    
    def __init__(
        self,
        pretrained: str = "Dream-org/Dream-v0-Instruct-7B",
        batch_size: int = 1,
        max_gen_toks: int = 256,
        # Fast-dLLM block-based parameters
        steps: int = 128,
        block_length: int = 32,
        threshold: float = 0.9,
        # Decoding algorithm
        alg: str = "entropy",  # 'entropy', 'confidence_threshold', 'maskgit_plus', 'topk_margin'
        alg_temp: float = 0.0,
        # Sampling parameters
        temperature: float = 0.0,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        # Cache options
        use_cache: bool = True,
        dual_cache: bool = False,
        # Generation config
        eps: float = 1e-3,
        # Logging
        summary_file: str = "",
        task_name: str = "",
        **kwargs,
    ):
        super().__init__()
        
        device = kwargs.pop('device', 'cuda')
        
        self.pretrained = pretrained
        self._device = torch.device(device)
        self._batch_size = int(batch_size)
        self._max_gen_toks = int(max_gen_toks)
        
        # Fast-dLLM parameters
        self.steps = int(steps)
        self.block_length = int(block_length)
        self.threshold = float(threshold)
        
        # Decoding algorithm
        self.alg = alg
        self.alg_temp = float(alg_temp) if alg_temp is not None else None
        
        # Sampling parameters
        self.temperature = float(temperature)
        self.top_p = float(top_p) if top_p is not None else None
        self.top_k = int(top_k) if top_k is not None else None
        
        # Cache options
        self.use_cache = use_cache
        self.dual_cache = dual_cache
        
        # Generation config
        self.eps = float(eps)
        
        # EOS handling (LLaDA Appendix B.4)
        confidence_eos_eot_inf = kwargs.pop('confidence_eos_eot_inf', False)
        self.confidence_eos_eot_inf = confidence_eos_eot_inf if isinstance(confidence_eos_eot_inf, bool) else str(confidence_eos_eot_inf).lower() == 'true'
        
        # Logging
        self.summary_file = summary_file
        self.task_name = task_name
        
        print(f"Loading Dream model for Fast-dLLM: {pretrained}")
        print(f"Fast-dLLM config: steps={steps}, block_length={block_length}")
        print(f"  alg={alg}, threshold={threshold}, dual_cache={dual_cache}")
        print(f"  temperature={temperature}, top_p={top_p}, top_k={top_k}")
        if self.confidence_eos_eot_inf:
            print(f"  confidence_eos_eot_inf={self.confidence_eos_eot_inf}")
        
        # Load model
        self.model = DreamModel.from_pretrained(
            pretrained,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(self._device).eval()
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained,
            trust_remote_code=True,
        )
        self.tokenizer.padding_side = 'left'
        
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Get mask token ID
        self.mask_token_id = get_dream_mask_token_id(self.model, self.tokenizer)
        print(f"Mask token ID: {self.mask_token_id}")
        
        # Bind DreamGenerationMixin methods to model instance
        self._bind_generation_mixin()
        
        # Create default generation config for the model
        self.model.generation_config = DreamGenerationConfig(
            mask_token_id=self.mask_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            steps=self.steps,
            alg=self.alg,
            alg_temp=self.alg_temp,
            eps=self.eps,
        )
        
        print("✓ Fast-dLLM DreamGenerationMixin methods bound to model")
    
    def _bind_generation_mixin(self):
        """Bind DreamGenerationMixin methods to the model instance."""
        # Instance methods - use types.MethodType
        self.model.diffusion_generate = types.MethodType(
            DreamGenerationMixin.diffusion_generate, self.model
        )
        self.model._sample = types.MethodType(
            DreamGenerationMixin._sample, self.model
        )
        self.model._prepare_generation_config = types.MethodType(
            DreamGenerationMixin._prepare_generation_config, self.model
        )
        self.model._prepare_special_tokens = types.MethodType(
            DreamGenerationMixin._prepare_special_tokens, self.model
        )
        self.model._prepare_generated_length = types.MethodType(
            DreamGenerationMixin._prepare_generated_length, self.model
        )
        self.model._validate_generated_length = types.MethodType(
            DreamGenerationMixin._validate_generated_length, self.model
        )
        
        # Static method - assign directly
        self.model._expand_inputs_for_generation = DreamGenerationMixin._expand_inputs_for_generation
    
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
    
    def _adjust_generation_params(self, max_gen_toks: int) -> Tuple[int, int, int]:
        """
        Adjust generation parameters to ensure divisibility constraints.
        
        Returns:
            Tuple of (adjusted_gen_length, adjusted_block_length, adjusted_steps)
        """
        gen_length = max_gen_toks
        block_length = self.block_length if self.block_length > 0 else gen_length
        steps = self.steps
        
        # Ensure gen_length is divisible by block_length
        if gen_length % block_length != 0:
            # Adjust gen_length up to nearest multiple of block_length
            gen_length = ((gen_length // block_length) + 1) * block_length
        
        num_blocks = gen_length // block_length
        
        # Ensure steps is divisible by num_blocks
        if steps % num_blocks != 0:
            # Adjust steps up to nearest multiple of num_blocks
            steps = ((steps // num_blocks) + 1) * num_blocks
        
        return gen_length, block_length, steps
    
    def generate_until(self, requests, disable_tqdm: bool = False) -> List[str]:
        """Generate text until stop sequences are reached using Fast-dLLM block-based decoding."""
        from tqdm import tqdm
        
        results = []
        fast_dllm_stats = {
            'generation_times': [],
            'block_counts': [],
            'nfe': [],  # Number of Forward Evaluations
        }
        sample_details = []
        
        for idx, request in enumerate(tqdm(requests, disable=disable_tqdm, desc="Generating")):
            context, gen_kwargs = request.args
            
            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]
            
            # Use configured max_gen_toks
            max_gen_toks = self._max_gen_toks
            
            # Adjust parameters for divisibility
            gen_length, block_length, steps = self._adjust_generation_params(max_gen_toks)
            
            # Encode context
            context_enc = self.tokenizer.encode(context, return_tensors="pt", add_special_tokens=False)
            context_enc = context_enc.to(self._device)
            attention_mask = torch.ones_like(context_enc)
            
            # Generate with Fast-dLLM block-based decoding
            sync_if_cuda(self._device)
            start_time = time.perf_counter()
            
            with torch.no_grad():
                output = self.model.diffusion_generate(
                    context_enc,
                    attention_mask=attention_mask,
                    max_new_tokens=gen_length,
                    steps=steps,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=self.top_k,
                    alg=self.alg,
                    alg_temp=self.alg_temp,
                    threshold=self.threshold,
                    block_length=block_length,
                    dual_cache=self.dual_cache,
                    confidence_eos_eot_inf=self.confidence_eos_eot_inf,
                    return_dict_in_generate=True,
                    output_history=False,
                )
            
            sync_if_cuda(self._device)
            gen_time = time.perf_counter() - start_time
            token_per_second = compute_tokens_per_second(gen_length, gen_time)
            
            # Extract sequences and NFE
            if hasattr(output, 'sequences'):
                generated_ids = output.sequences
                nfe = output.nfe if hasattr(output, 'nfe') and output.nfe is not None else 0
            elif isinstance(output, tuple):
                generated_ids, nfe = output
            else:
                generated_ids = output
                nfe = 0
            
            # Calculate block count
            num_blocks = gen_length // block_length
            
            # Collect stats
            fast_dllm_stats['generation_times'].append(gen_time)
            fast_dllm_stats['block_counts'].append(num_blocks)
            fast_dllm_stats['nfe'].append(nfe)
            
            # Decode only generated tokens
            generated_tokens = generated_ids[0, context_enc.shape[1]:]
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
                'prompt': context,
                'output': generated_text,
                'raw_output': raw_output,
                'raw_output_length': raw_output_length,
                'time': round(gen_time, 2),
                'steps': steps,
                'blocks': num_blocks,
                'block_length': block_length,
                'nfe': nfe,
                'token_per_second': round(token_per_second, 3),
            })
            
            # Console log
            output_preview = generated_text[:50].replace('\n', ' ') + "..." if len(generated_text) > 50 else generated_text.replace('\n', ' ')
            print(f"  [{idx+1}/{len(requests)}] Blocks={num_blocks} NFE={nfe} | TPS={token_per_second:.1f} | Time={gen_time:.2f}s | {output_preview}")
        
        # Summary statistics
        if fast_dllm_stats['generation_times']:
            avg_time = sum(fast_dllm_stats['generation_times']) / len(fast_dllm_stats['generation_times'])
            total_time = sum(fast_dllm_stats['generation_times'])
            avg_nfe = sum(fast_dllm_stats['nfe']) / len(fast_dllm_stats['nfe']) if fast_dllm_stats['nfe'] else 0
            total_tokens = sum(d['blocks'] * d['block_length'] for d in sample_details)
            token_per_second = compute_tokens_per_second(total_tokens, total_time)
            print(f"\n📊 Dream Fast-dLLM Summary: {len(results)} samples")
            print(f"   Avg Time: {avg_time:.2f}s, Total Time: {total_time:.1f}s")
            print(f"   Avg NFE: {avg_nfe:.1f}, TPS: {token_per_second:.1f}")
            print(f"   Algorithm: {self.alg}, Block Length: {self.block_length}")
        
        # Save metrics to JSON
        self._save_metrics(results, fast_dllm_stats, sample_details)
        
        # Save to summary CSV if specified
        if self.summary_file:
            self._save_summary_csv(results, fast_dllm_stats, sample_details)
        
        return results
    
    def _save_metrics(self, results, stats, sample_details):
        """Save detailed metrics to JSON file."""
        avg_time = sum(stats['generation_times']) / len(stats['generation_times']) if stats['generation_times'] else 0
        total_time = sum(stats['generation_times'])
        avg_nfe = sum(stats['nfe']) / len(stats['nfe']) if stats['nfe'] else 0
        total_tokens = sum(d['blocks'] * d['block_length'] for d in sample_details)
        token_per_second = compute_tokens_per_second(total_tokens, total_time)
        
        metrics = {
            'timestamp': datetime.datetime.now().isoformat(),
            'config': {
                'model': self.pretrained,
                'alg': self.alg,
                'steps': self.steps,
                'block_length': self.block_length,
                'threshold': self.threshold,
                'max_gen_toks': self._max_gen_toks,
                'temperature': self.temperature,
                'top_p': self.top_p,
                'top_k': self.top_k,
                'dual_cache': self.dual_cache,
                'latency_definition': 'prompt_tokenization_to_decoded_output_wall_clock',
                'cuda_synchronized_timing': True,
                'token_per_second_definition': 'sum(actual_gen_length) / total_time',
            },
            'summary': {
                'num_samples': len(results),
                'avg_generation_time': round(avg_time, 3),
                'total_time': round(total_time, 1),
                'avg_nfe': round(avg_nfe, 1),
                'token_per_second': round(token_per_second, 3),
            },
            'per_sample': sample_details,
            'raw_stats': {
                'all_times': [round(x, 3) for x in stats['generation_times']],
                'all_block_counts': stats['block_counts'],
                'all_nfe': stats['nfe'],
            }
        }
        
        # Save to file - use OUTPUT_PATH env var (set by sbatch) if available
        output_path = os.environ.get('OUTPUT_PATH', '')
        if output_path and os.path.isdir(output_path):
            metrics_dir = output_path
        else:
            metrics_dir = os.environ.get(
                'DREAM_FAST_DLLM_METRICS_DIR',
                str(REPO_ROOT / 'results' / 'dream_fast_dllm_metrics'),
            )
        os.makedirs(metrics_dir, exist_ok=True)
        
        timestamp_str = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        config_str = f"{self.alg}_steps{self.steps}_block{self.block_length}"
        
        metrics_filename = f"dream_fast_dllm_metrics_{config_str}_L{self._max_gen_toks}_{timestamp_str}.json"
        metrics_path = os.path.join(metrics_dir, metrics_filename)
        
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"📊 Dream Fast-dLLM metrics saved to: {metrics_path}")
    
    def _save_summary_csv(self, results, stats, sample_details):
        """Save summary to CSV file."""
        import csv
        
        avg_time = sum(stats['generation_times']) / len(stats['generation_times']) if stats['generation_times'] else 0
        total_time = sum(stats['generation_times'])
        avg_nfe = sum(stats['nfe']) / len(stats['nfe']) if stats['nfe'] else 0
        total_tokens = sum(d['blocks'] * d['block_length'] for d in sample_details)
        token_per_second = compute_tokens_per_second(total_tokens, total_time)
        
        file_exists = os.path.exists(self.summary_file)
        with open(self.summary_file, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    'timestamp', 'task', 'alg', 'steps', 'block_length', 'threshold',
                    'gen_length', 'dual_cache', 'num_samples', 'avg_nfe', 'avg_time', 'total_time',
                    'token_per_second', 'avg_raw_output_length', 'metric_name', 'metric_value'
                ])
            writer.writerow([
                datetime.datetime.now().isoformat(),
                self.task_name,
                self.alg,
                self.steps,
                self.block_length,
                self.threshold,
                self._max_gen_toks,
                self.dual_cache,
                len(results),
                round(avg_nfe, 1),
                round(avg_time, 2),
                round(total_time, 1),
                round(token_per_second, 3),
                round(sum(s['raw_output_length'] for s in sample_details) / len(sample_details), 1) if sample_details else 0,
                '',  # metric_name will be filled by update_summary_with_metrics.py
                ''   # metric_value will be filled by update_summary_with_metrics.py
            ])
        print(f"📝 Summary appended to {self.summary_file}")
    
    def loglikelihood(self, requests, disable_tqdm: bool = False):
        """Compute log-likelihood - not supported for discrete diffusion models."""
        raise NotImplementedError(
            "loglikelihood is not supported for discrete diffusion models. "
            "Use generation tasks (HumanEval, MBPP, GSM8K) instead."
        )
    
    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("loglikelihood_rolling not supported for Dream Fast-dLLM")


if __name__ == "__main__":
    print("Dream Fast-dLLM model wrapper for lm-evaluation-harness")
    print("Usage: lm_eval --model dream-fast-dllm --model_args pretrained=Dream-org/Dream-v0-Instruct-7B,steps=128,block_length=32 --tasks humaneval")
