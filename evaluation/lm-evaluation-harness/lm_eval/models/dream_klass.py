"""
Dream KLASS model wrapper for lm-evaluation-harness.
Enables evaluation of KLASS (KL-Aware Significance Sampling) on Dream model.

KLASS algorithm is an early-exit strategy for discrete diffusion models that
uses KL divergence stability and confidence thresholds to determine when to
decode tokens.
"""
import sys
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
repo_root_str = str(REPO_ROOT)
if repo_root_str not in sys.path:
    sys.path.insert(0, repo_root_str)

KLASS_ROOT = Path(os.environ.get("KLASS_ROOT", REPO_ROOT / "baselines" / "KLASS"))
klass_model_path = str(KLASS_ROOT / "src" / "model")
if klass_model_path not in sys.path:
    sys.path.insert(0, klass_model_path)

import types
import torch
from typing import List, Optional
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from transformers import AutoTokenizer, AutoModel
from dapd.latency import compute_tokens_per_second, sync_if_cuda

# Import KLASS-enabled Dream generation components.
from dream_klass import DreamGenerationConfig, DreamGenerationMixin


def get_dream_mask_token_id(model, tokenizer):
    """Get the mask token ID for Dream model."""
    if hasattr(model.config, 'mask_token_id') and model.config.mask_token_id is not None:
        return model.config.mask_token_id
    if hasattr(tokenizer, 'mask_token_id') and tokenizer.mask_token_id is not None:
        return tokenizer.mask_token_id
    # Default Dream mask token ID
    return 126336


@register_model("dream-klass")
class DreamKLASSModel(LM):
    """
    Dream KLASS: KL-Aware Significance Sampling for Dream model.
    
    KLASS uses KL divergence history and confidence thresholds to make
    early-exit decisions during discrete diffusion generation.
    
    Usage:
        lm_eval --model dream-klass \\
                --model_args pretrained=Dream-org/Dream-v0-Instruct-7B,conf_threshold=0.9,kl_threshold=0.01 \\
                --tasks humaneval \\
                --batch_size 1
    """
    
    def __init__(
        self,
        pretrained: str = "Dream-org/Dream-v0-Instruct-7B",
        batch_size: int = 1,
        max_gen_toks: int = 256,
        # KLASS parameters
        alg: str = "klass",
        conf_threshold: float = 0.9,
        kl_threshold: float = 0.01,
        kl_history_length: int = 2,
        unmask_strategy: str = "all",
        # Generation params
        temperature: float = 0.0,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        steps: int = 256,
        eps: float = 1e-3,
        # Block decoding params
        block_length: Optional[int] = None,
        # Output options
        output_history: bool = False,
        save_steps: bool = False,
        # EOS handling (LLaDA Appendix B.4)
        confidence_eos_eot_inf: bool = False,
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
        
        # KLASS parameters
        self.alg = alg
        self.conf_threshold = float(conf_threshold)
        self.kl_threshold = float(kl_threshold)
        self.kl_history_length = int(kl_history_length)
        self.unmask_strategy = unmask_strategy
        
        # Generation params
        self.temperature = float(temperature)
        self.top_p = float(top_p) if top_p is not None else None
        self.top_k = int(top_k) if top_k is not None else None
        self.steps = int(steps)
        self.eps = float(eps)
        
        # Block decoding
        self.block_length = int(block_length) if block_length else None
        
        # Output options
        self.output_history = output_history
        self.save_steps = save_steps
        
        # EOS handling (LLaDA Appendix B.4)
        self.confidence_eos_eot_inf = confidence_eos_eot_inf if isinstance(confidence_eos_eot_inf, bool) else str(confidence_eos_eot_inf).lower() == 'true'
        
        # Logging
        self.summary_file = summary_file
        self.task_name = task_name
        
        print(f"Loading Dream model: {pretrained}")
        print(f"KLASS config: alg={alg}, conf_threshold={conf_threshold}, kl_threshold={kl_threshold}")
        print(f"  kl_history_length={kl_history_length}, unmask_strategy={unmask_strategy}")
        print(f"  steps={steps}, temperature={temperature}, block_length={block_length}")
        if self.confidence_eos_eot_inf:
            print(f"  confidence_eos_eot_inf={self.confidence_eos_eot_inf}")
        
        self.model = AutoModel.from_pretrained(
            pretrained,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).to(self._device).eval()
        
        # Apply KLASS-enabled DreamGenerationMixin methods using types.MethodType
        # This is the correct way to bind mixin methods to an instance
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
        # _expand_inputs_for_generation is a @staticmethod, so assign directly
        self.model._expand_inputs_for_generation = DreamGenerationMixin._expand_inputs_for_generation
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained,
            trust_remote_code=True,
        )
        self.tokenizer.padding_side = 'left'
        
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        self.mask_token_id = get_dream_mask_token_id(self.model, self.tokenizer)
        print(f"Mask token ID: {self.mask_token_id}")
        
        # Set mask token ID on the model config for DreamGenerationMixin
        self.model.config.mask_token_id = self.mask_token_id
        
        # Create default generation config for the model
        self.model.generation_config = DreamGenerationConfig(
            mask_token_id=self.mask_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        
        print("✓ KLASS-enabled DreamGenerationMixin methods bound to model")
    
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
        """Generate text until stop sequences are reached using KLASS."""
        from tqdm import tqdm
        import time
        
        results = []
        klass_stats = {
            'steps': [],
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
            
            # Generate with KLASS via diffusion_generate
            sync_if_cuda(self._device)
            start_time = time.perf_counter()
            
            with torch.no_grad():
                output = self.model.diffusion_generate(
                    inputs=context_enc,
                    max_new_tokens=max_gen_toks,
                    alg=self.alg,
                    conf_threshold=self.conf_threshold,
                    kl_threshold=self.kl_threshold,
                    kl_history_length=self.kl_history_length,
                    unmask_strategy=self.unmask_strategy,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=self.top_k,
                    steps=self.steps,
                    eps=self.eps,
                    block_length=self.block_length,  # Block decoding
                    confidence_eos_eot_inf=self.confidence_eos_eot_inf,
                    return_dict_in_generate=True,
                    output_history=self.output_history,
                    save_steps=self.save_steps,
                )
            
            sync_if_cuda(self._device)
            gen_time = time.perf_counter() - start_time
            token_per_second = compute_tokens_per_second(max_gen_toks, gen_time)
            
            # Extract results
            if hasattr(output, 'sequences'):
                generated_ids = output.sequences
                used_steps = output.used_steps if hasattr(output, 'used_steps') else self.steps
            else:
                generated_ids, used_steps = output
            
            # Collect stats
            klass_stats['steps'].append(used_steps)
            klass_stats['generation_times'].append(gen_time)
            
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
            
            # Collect sample details
            sample_details.append({
                'sample_idx': idx,
                'steps': used_steps,
                'time': round(gen_time, 2),
                'token_per_second': round(token_per_second, 3),
                'raw_output': raw_output,
                'raw_output_length': raw_output_length,
            })
            
            # Console log
            output_preview = generated_text[:50].replace('\n', ' ') + "..." if len(generated_text) > 50 else generated_text.replace('\n', ' ')
            print(f"  [{idx+1}/{len(requests)}] Steps={used_steps} | TPS={token_per_second:.1f} | Time={gen_time:.2f}s | {output_preview}")
        
        # Summary
        if klass_stats['steps']:
            avg_steps = sum(klass_stats['steps']) / len(klass_stats['steps'])
            avg_time = sum(klass_stats['generation_times']) / len(klass_stats['generation_times'])
            total_time = sum(klass_stats['generation_times'])
            token_per_second = compute_tokens_per_second(len(results) * self._max_gen_toks, total_time)
            print(f"\n📊 Dream KLASS Summary: {len(results)} samples")
            print(f"   Avg Steps: {avg_steps:.1f}, TPS: {token_per_second:.1f}, Avg Time: {avg_time:.2f}s")
        
        # Save to summary CSV if specified
        if self.summary_file:
            import csv
            import datetime
            
            avg_steps = sum(klass_stats['steps']) / len(klass_stats['steps']) if klass_stats['steps'] else 0
            avg_time = sum(klass_stats['generation_times']) / len(klass_stats['generation_times']) if klass_stats['generation_times'] else 0
            total_time = sum(klass_stats['generation_times'])
            token_per_second = compute_tokens_per_second(len(results) * self._max_gen_toks, total_time)
            
            file_exists = os.path.exists(self.summary_file)
            with open(self.summary_file, 'a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(['timestamp', 'task', 'alg', 'conf_threshold', 'kl_threshold',
                                    'kl_history_length', 'unmask_strategy', 'steps', 'temperature',
                                    'gen_length', 'num_samples', 'avg_steps', 'avg_time',
                                    'token_per_second', 'avg_raw_output_length',
                                    'metric_name', 'metric_value'])
                writer.writerow([
                    datetime.datetime.now().isoformat(),
                    self.task_name,
                    self.alg,
                    self.conf_threshold,
                    self.kl_threshold,
                    self.kl_history_length,
                    self.unmask_strategy,
                    self.steps,
                    self.temperature,
                    self._max_gen_toks,
                    len(results),
                    round(avg_steps, 1),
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
        raise NotImplementedError("loglikelihood_rolling not supported for Dream KLASS")


if __name__ == "__main__":
    print("Dream KLASS model wrapper for lm-evaluation-harness")
    print("Usage: lm_eval --model dream-klass --model_args pretrained=Dream-org/Dream-v0-Instruct-7B,conf_threshold=0.9,kl_threshold=0.01 --tasks humaneval")
