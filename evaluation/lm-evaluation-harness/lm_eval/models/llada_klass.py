"""
KLASS model wrapper for lm-evaluation-harness.
KLASS: KL-divergence based stability-aware decoding for discrete diffusion models.
"""
import sys
import os
from pathlib import Path

# Add repository root to path for `dapd` import.
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Add KLASS paths for proper module resolution.
KLASS_ROOT = Path(os.environ.get("KLASS_ROOT", REPO_ROOT / "baselines" / "KLASS"))
sys.path.insert(0, str(KLASS_ROOT / "src" / "model"))
sys.path.insert(0, str(KLASS_ROOT / "src"))
sys.path.insert(0, str(KLASS_ROOT))

import torch
from typing import List, Optional
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from transformers import AutoTokenizer, AutoModel
from dapd.latency import compute_tokens_per_second, sync_if_cuda

# Import KLASS generate function
from llada_klass import stable_confident_decode


@register_model("llada-klass")
class KLASSModel(LM):
    """
    KLASS: KL-divergence based Stability-aware Decoding.
    
    Uses KL divergence to detect when token predictions have stabilized,
    combined with confidence thresholding for early unmasking.
    
    Usage:
        # Default KLASS mode
        lm_eval --model llada-klass \\
                --model_args pretrained=GSAI-ML/LLaDA-8B-Instruct,alg=klass \\
                --tasks humaneval \\
                --batch_size 1
        
        # With custom thresholds
        lm_eval --model llada-klass \\
                --model_args pretrained=GSAI-ML/LLaDA-8B-Instruct,conf_threshold=0.8,kl_threshold=0.02 \\
                --tasks humaneval
    """
    
    def __init__(
        self,
        pretrained: str = "GSAI-ML/LLaDA-8B-Instruct",
        batch_size: int = 1,
        max_gen_toks: int = 256,
        # KLASS parameters
        steps: int = 256,              # Total steps
        block_length: int = 0,         # Block length (0 = same as gen_length)
        conf_threshold: float = 0.9,   # Confidence threshold
        kl_threshold: float = 0.01,    # KL divergence threshold
        kl_history_length: int = 2,    # Number of steps to check KL history
        temperature: float = 0.0,      # Sampling temperature
        alg: str = "klass",            # Algorithm: "klass", "default", "random", "topk_margin", "entropy"
        unmask_strategy: str = "all",  # "all", "max_conf", "min_kl", "random"
        softmax_dtype: str = "float64",  # "float64" (default) or "bfloat16"
        confidence_eos_eot_inf: str = "False",  # Whether to set EOT (126081) confidence to -inf
        # NFE analysis
        analyze_nfe: bool = False,
        nfe_output_dir: str = "",   # Directory to save NFE analysis JSON (overrides default)
        # Logging
        summary_file: str = "",
        task_name: str = "",
        **kwargs,
    ):
        super().__init__()
        
        # Handle device from kwargs or default
        device = kwargs.pop('device', 'cuda')
        
        self.pretrained = pretrained
        self._device = torch.device(device)
        self._batch_size = int(batch_size)
        self._max_gen_toks = int(max_gen_toks)
        
        # KLASS parameters
        self.steps = int(steps)
        self.block_length = int(block_length) if block_length else 0
        self.conf_threshold = float(conf_threshold)
        self.kl_threshold = float(kl_threshold)
        self.kl_history_length = int(kl_history_length)
        self.temperature = float(temperature)
        self.alg = alg
        self.unmask_strategy = unmask_strategy
        self.softmax_dtype = softmax_dtype
        self.confidence_eos_eot_inf = confidence_eos_eot_inf if isinstance(confidence_eos_eot_inf, bool) else str(confidence_eos_eot_inf).lower() == 'true'
        
        # NFE analysis
        self.analyze_nfe = analyze_nfe if isinstance(analyze_nfe, bool) else str(analyze_nfe).lower() == 'true'
        self.nfe_output_dir = nfe_output_dir
        
        # Logging
        self.summary_file = summary_file
        self.task_name = task_name
        
        # LLaDA mask token ID
        self.mask_id = 126336
        
        print(f"Loading LLaDA model for KLASS: {pretrained}")
        print(f"KLASS algorithm: {self.alg}")
        print(f"  conf_threshold={self.conf_threshold}")
        print(f"  kl_threshold={self.kl_threshold}")
        print(f"  kl_history_length={self.kl_history_length}")
        print(f"  unmask_strategy={self.unmask_strategy}")
        if self.analyze_nfe:
            print(f"  NFE analysis: ENABLED")
        if summary_file:
            print(f"Summary will be logged to: {summary_file}")
        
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
        
        # Update wandb run name if active
        try:
            import wandb
            if wandb.run is not None:
                run_name = f"klass_{self.alg}_conf{self.conf_threshold}_kl{self.kl_threshold}_L{self._max_gen_toks}"
                wandb.run.name = run_name
                print(f"WandB run name set to: {run_name}")
        except ImportError:
            pass
    
    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id
    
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
    
    def generate_until(self, requests, disable_tqdm: bool = False) -> List[str]:
        """Generate text until stop sequences are reached."""
        from tqdm import tqdm
        
        results = []
        klass_stats = {
            'used_steps': [],
            'generation_times': [],
        }
        # NFE analysis stats
        if self.analyze_nfe:
            klass_stats['effective_nfe'] = []
            klass_stats['eot_only_nfe'] = []
            klass_stats['effective_gen_length'] = []
            klass_stats['per_block_nfe'] = []
            klass_stats['per_block_effective_nfe'] = []
            klass_stats['per_block_eot_only_nfe'] = []
            klass_stats['effective_tokens_per_step'] = []
            klass_stats['per_block_effective_tokens_per_step'] = []
        sample_details = []
        
        import time
        
        for idx, request in enumerate(tqdm(requests, disable=disable_tqdm, desc="Generating")):
            context, gen_kwargs = request.args
            
            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]
            
            # Use our max_gen_toks from model_args
            max_gen_toks = self._max_gen_toks
            task_max_gen_toks = gen_kwargs.get("max_gen_toks", None)
            if task_max_gen_toks and task_max_gen_toks != max_gen_toks:
                print(f"  [Override] Task requested max_gen_toks={task_max_gen_toks}, using model_args value={max_gen_toks}")
            
            sync_if_cuda(self._device)
            start_time = time.perf_counter()

            # Encode context
            context_enc = self.tokenizer.encode(context, return_tensors="pt", add_special_tokens=False)
            context_enc = context_enc.to(self._device)

            gen_length = max_gen_toks
            block_length = self.block_length if self.block_length > 0 else gen_length
            
            # Ensure gen_length is divisible by block_length
            if gen_length % block_length != 0:
                block_length = gen_length
            
            # Ensure steps is divisible by num_blocks
            num_blocks = gen_length // block_length
            if self.steps % num_blocks != 0:
                adjusted_steps = (self.steps // num_blocks) * num_blocks
                if adjusted_steps == 0:
                    adjusted_steps = num_blocks
            else:
                adjusted_steps = self.steps
            
            with torch.no_grad():
                if self.analyze_nfe:
                    output, used_steps, nfe_stats = stable_confident_decode(
                        model=self.model,
                        tokenizer=self.tokenizer,
                        input_ids_original=context_enc,
                        gen_length=gen_length,
                        steps=adjusted_steps,
                        block_length=block_length,
                        temperature=self.temperature,
                        mask_id=self.mask_id,
                        conf_threshold=self.conf_threshold,
                        kl_threshold=self.kl_threshold,
                        kl_history_length=self.kl_history_length,
                        alg=self.alg,
                        unmask_strategy=self.unmask_strategy,
                        softmax_dtype=self.softmax_dtype,
                        confidence_eos_eot_inf=self.confidence_eos_eot_inf,
                        analyze_nfe=True,
                    )
                    # Collect NFE analysis stats
                    klass_stats['effective_nfe'].append(nfe_stats.get('effective_nfe', 0))
                    klass_stats['eot_only_nfe'].append(nfe_stats.get('eot_only_nfe', 0))
                    klass_stats['effective_gen_length'].append(nfe_stats.get('effective_gen_length', gen_length))
                    klass_stats['per_block_nfe'].append(nfe_stats.get('per_block_nfe', []))
                    klass_stats['per_block_effective_nfe'].append(nfe_stats.get('per_block_effective_nfe', []))
                    klass_stats['per_block_eot_only_nfe'].append(nfe_stats.get('per_block_eot_only_nfe', []))
                    klass_stats['effective_tokens_per_step'].append(nfe_stats.get('effective_tokens_per_step', []))
                    klass_stats['per_block_effective_tokens_per_step'].append(nfe_stats.get('per_block_effective_tokens_per_step', []))
                else:
                    output, used_steps = stable_confident_decode(
                        model=self.model,
                        tokenizer=self.tokenizer,
                        input_ids_original=context_enc,
                        gen_length=gen_length,
                        steps=adjusted_steps,
                        block_length=block_length,
                        temperature=self.temperature,
                        mask_id=self.mask_id,
                        conf_threshold=self.conf_threshold,
                        kl_threshold=self.kl_threshold,
                        kl_history_length=self.kl_history_length,
                        alg=self.alg,
                        unmask_strategy=self.unmask_strategy,
                        softmax_dtype=self.softmax_dtype,
                        confidence_eos_eot_inf=self.confidence_eos_eot_inf,
                    )
                    nfe_stats = None
            
            # Decode only generated tokens
            generated_tokens = output[0, context_enc.shape[1]:]
            generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            
            # Save raw output BEFORE stop sequence parsing (truly raw model output)
            raw_output = generated_text
            
            # Calculate valid token length (excluding EOS token - LLaDA EOS is 126081)
            eos_token_id = 126081  # LLaDA's eos_token_id
            valid_tokens = [t for t in generated_tokens.tolist() if t != eos_token_id]
            raw_output_length = len(valid_tokens)
            
            # Apply stop sequences
            for stop_seq in until:
                if stop_seq in generated_text:
                    generated_text = generated_text.split(stop_seq)[0]

            sync_if_cuda(self._device)
            gen_time = time.perf_counter() - start_time
            klass_stats['used_steps'].append(used_steps)
            klass_stats['generation_times'].append(gen_time)
            
            results.append(generated_text)
            
            # Collect sample details
            sample_details.append({
                'sample_idx': idx,
                'prompt': context,
                'output': generated_text,
                'raw_output': raw_output,
                'raw_output_length': raw_output_length,
                'time': round(gen_time, 2),
                'token_per_second': round(compute_tokens_per_second(gen_length, gen_time), 3),
                'used_steps': used_steps,
            })
            
            # Per-sample console log
            if self.analyze_nfe and nfe_stats:
                eff_nfe = nfe_stats.get('effective_nfe', 0)
                eot_nfe = nfe_stats.get('eot_only_nfe', 0)
                eff_len = nfe_stats.get('effective_gen_length', gen_length)
                per_block = nfe_stats.get('per_block_nfe', [])
                per_block_eff = nfe_stats.get('per_block_effective_nfe', [])
                per_block_eot = nfe_stats.get('per_block_eot_only_nfe', [])
                eff_toks_per_step = nfe_stats.get('effective_tokens_per_step', [])
                print(f"  [{idx+1}/{len(requests)}] Steps={used_steps} (Eff={eff_nfe}, EOT={eot_nfe}) | EffLen={eff_len}/{gen_length}")
                if eff_toks_per_step:
                    avg_eff_toks = sum(eff_toks_per_step) / len(eff_toks_per_step) if eff_toks_per_step else 0
                    print(f"    Eff tokens/step: {eff_toks_per_step[:10]}{'...' if len(eff_toks_per_step) > 10 else ''} (avg={avg_eff_toks:.1f})")
                if per_block:
                    block_info = " | ".join([f"B{i+1}:{per_block[i]}({per_block_eff[i] if i < len(per_block_eff) else 0}/{per_block_eot[i] if i < len(per_block_eot) else 0})" for i in range(len(per_block))])
                    print(f"    Per-block [NFE(Eff/EOT)]: {block_info}")
            else:
                output_preview = generated_text[:50].replace('\n', ' ') + "..." if len(generated_text) > 50 else generated_text.replace('\n', ' ')
                print(f"  [{idx+1}/{len(requests)}] Steps={used_steps} | Time={gen_time:.2f}s | Output: {output_preview}")
        
        # Log stats to wandb if available
        try:
            import wandb
            if wandb.run is not None:
                if klass_stats['used_steps']:
                    avg_steps = sum(klass_stats['used_steps']) / len(klass_stats['used_steps'])
                    avg_time = sum(klass_stats['generation_times']) / len(klass_stats['generation_times'])
                    
                    wandb.log({
                        'klass/avg_steps': avg_steps,
                        'klass/avg_generation_time': avg_time,
                        'klass/total_samples': len(results),
                    })
        except ImportError:
            pass
        
        # Save metrics to JSON
        import json
        import datetime
        
        avg_steps = sum(klass_stats['used_steps']) / len(klass_stats['used_steps']) if klass_stats['used_steps'] else 0
        avg_time = sum(klass_stats['generation_times']) / len(klass_stats['generation_times']) if klass_stats['generation_times'] else 0
        total_time = sum(klass_stats['generation_times'])
        total_tokens = len(results) * self._max_gen_toks
        token_per_second = compute_tokens_per_second(total_tokens, total_time)
        
        metrics = {
            'timestamp': datetime.datetime.now().isoformat(),
            'config': {
                'alg': self.alg,
                'conf_threshold': self.conf_threshold,
                'kl_threshold': self.kl_threshold,
                'kl_history_length': self.kl_history_length,
                'steps': self.steps,
                'max_gen_toks': self._max_gen_toks,
                'block_length': self.block_length,
                'temperature': self.temperature,
                'unmask_strategy': self.unmask_strategy,
                'latency_definition': 'prompt_tokenization_to_decoded_output_wall_clock',
                'cuda_synchronized_timing': True,
                'token_per_second_definition': 'num_samples * max_gen_toks / total_time',
            },
            'summary': {
                'num_samples': len(results),
                'avg_steps': round(avg_steps, 2),
                'avg_generation_time': round(avg_time, 3),
                'total_time': round(total_time, 1),
                'token_per_second': round(token_per_second, 3),
            },
            'per_sample': sample_details,
            'raw_stats': {
                'all_steps': klass_stats['used_steps'],
                'all_times': [round(x, 3) for x in klass_stats['generation_times']],
            }
        }
        
        # Save to file - use OUTPUT_PATH env var (set by sbatch) if available
        output_path = os.environ.get('OUTPUT_PATH', '')
        if output_path and os.path.isdir(output_path):
            metrics_dir = output_path
        else:
            metrics_dir = os.environ.get(
                'KLASS_METRICS_DIR',
                str(REPO_ROOT / 'results' / 'klass_metrics'),
            )
        os.makedirs(metrics_dir, exist_ok=True)
        
        timestamp_str = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        config_str = f"{self.alg}_conf{self.conf_threshold}_kl{self.kl_threshold}"
        
        metrics_filename = f"klass_metrics_{config_str}_L{self._max_gen_toks}_{timestamp_str}.json"
        metrics_path = os.path.join(metrics_dir, metrics_filename)
        
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"📊 KLASS metrics saved to: {metrics_path}")
        
        # Save NFE analysis to separate JSON if enabled
        if self.analyze_nfe and klass_stats.get('effective_nfe'):
            block_length = self.block_length if self.block_length > 0 else self._max_gen_toks
            nfe_analysis = {
                'timestamp': datetime.datetime.now().isoformat(),
                'task': self.task_name,
                'config': {
                    'alg': self.alg,
                    'conf_threshold': self.conf_threshold,
                    'kl_threshold': self.kl_threshold,
                    'block_length': block_length,
                    'gen_length': self._max_gen_toks,
                },
                'summary': {
                    'num_samples': len(results),
                    'avg_nfe': round(avg_steps, 2),
                    'avg_effective_nfe': round(sum(klass_stats['effective_nfe']) / len(klass_stats['effective_nfe']), 2),
                    'avg_eot_only_nfe': round(sum(klass_stats['eot_only_nfe']) / len(klass_stats['eot_only_nfe']), 2),
                    'avg_effective_gen_length': round(sum(klass_stats['effective_gen_length']) / len(klass_stats['effective_gen_length']), 1),
                },
                'per_sample': [
                    {
                        'sample_idx': i,
                        'nfe': klass_stats['used_steps'][i],
                        'effective_nfe': klass_stats['effective_nfe'][i],
                        'eot_only_nfe': klass_stats['eot_only_nfe'][i],
                        'effective_gen_length': klass_stats['effective_gen_length'][i],
                        'effective_tokens_per_step': klass_stats['effective_tokens_per_step'][i] if i < len(klass_stats['effective_tokens_per_step']) else [],
                        'per_block_nfe': klass_stats['per_block_nfe'][i] if i < len(klass_stats['per_block_nfe']) else [],
                        'per_block_effective_nfe': klass_stats['per_block_effective_nfe'][i] if i < len(klass_stats['per_block_effective_nfe']) else [],
                        'per_block_eot_only_nfe': klass_stats['per_block_eot_only_nfe'][i] if i < len(klass_stats['per_block_eot_only_nfe']) else [],
                        'per_block_effective_tokens_per_step': klass_stats['per_block_effective_tokens_per_step'][i] if i < len(klass_stats['per_block_effective_tokens_per_step']) else [],
                        'prompt': sample_details[i].get('prompt', ''),
                        'output': sample_details[i].get('output', ''),
                        'raw_output': sample_details[i].get('raw_output', ''),
                    }
                    for i in range(len(results))
                ],
            }
            
            nfe_filename = f"nfe_analysis_{self.task_name}_{config_str}_B{block_length}_{timestamp_str}.json"
            # Use nfe_output_dir if specified, otherwise summary_file directory, otherwise metrics_dir
            if self.nfe_output_dir:
                os.makedirs(self.nfe_output_dir, exist_ok=True)
                nfe_save_dir = self.nfe_output_dir
            elif self.summary_file:
                nfe_save_dir = os.path.dirname(self.summary_file)
            else:
                nfe_save_dir = metrics_dir
            nfe_path = os.path.join(nfe_save_dir, nfe_filename)
            
            with open(nfe_path, 'w') as f:
                json.dump(nfe_analysis, f, indent=2)
            print(f"🔍 NFE Analysis saved to: {nfe_path}")
        
        # Save to summary CSV if specified
        if self.summary_file:
            import csv
            file_exists = os.path.exists(self.summary_file)
            with open(self.summary_file, 'a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(['timestamp', 'task', 'alg', 'conf_threshold', 'kl_threshold',
                                    'gen_length', 'block_length', 'num_samples', 'avg_steps', 'avg_time', 'total_time', 'avg_raw_output_length'])
                writer.writerow([
                    datetime.datetime.now().isoformat(),
                    self.task_name,
                    self.alg,
                    self.conf_threshold,
                    self.kl_threshold,
                    self._max_gen_toks,
                    self.block_length if self.block_length > 0 else self._max_gen_toks,
                    len(results),
                    round(avg_steps, 1),
                    round(avg_time, 2),
                    round(total_time, 1),
                    round(sum(s['raw_output_length'] for s in sample_details) / len(sample_details), 1) if sample_details else 0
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
        raise NotImplementedError("loglikelihood_rolling not supported for KLASS")


# For direct import
if __name__ == "__main__":
    print("KLASS model wrapper for lm-evaluation-harness")
    print("Usage: lm_eval --model llada-klass --model_args pretrained=GSAI-ML/LLaDA-8B-Instruct,alg=klass --tasks humaneval")
