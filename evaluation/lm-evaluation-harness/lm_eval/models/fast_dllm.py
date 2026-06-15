"""
Fast-dLLM model wrapper for lm-evaluation-harness.
Enables evaluation of Fast-dLLM decoding on HumanEval, MBPP, GSM8K, and other generation tasks.

Based on: https://github.com/NVIDIA/Fast-dLLM
"""
import sys
import os
from pathlib import Path

# Add repository root to path for `dapd` import.
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Add Fast-dLLM paths for proper module resolution.
FAST_DLLM_ROOT = Path(os.environ.get("FAST_DLLM_ROOT", REPO_ROOT / "baselines" / "Fast-dLLM"))
sys.path.insert(0, str(FAST_DLLM_ROOT / "llada"))
sys.path.insert(0, str(FAST_DLLM_ROOT))

# Fast-dLLM's LLaDA and Dream code both use a top-level package named `model`.
# Drop a previously loaded sibling baseline package before importing LLaDA.
_existing_model = sys.modules.get("model")
if _existing_model is not None and str(FAST_DLLM_ROOT / "llada") not in str(getattr(_existing_model, "__file__", "")):
    for _module_name in list(sys.modules):
        if _module_name == "model" or _module_name.startswith("model."):
            del sys.modules[_module_name]

import torch
from typing import List, Optional
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from transformers import AutoTokenizer, AutoModel
from dapd.latency import compute_tokens_per_second, sync_if_cuda

# Import Fast-dLLM generate function
from generate import generate as fast_dllm_generate


@register_model("fast-dllm")
class FastDLLMModel(LM):
    """
    Fast-dLLM: Confidence-based parallel decoding for discrete diffusion models.
    
    Usage:
        # Threshold mode (recommended)
        lm_eval --model fast-dllm \\
                --model_args pretrained=GSAI-ML/LLaDA-8B-Instruct,threshold=0.9 \\
                --tasks humaneval \\
                --batch_size 1
        
        # Dynamic factor mode
        lm_eval --model fast-dllm \\
                --model_args pretrained=GSAI-ML/LLaDA-8B-Instruct,factor=1.0 \\
                --tasks humaneval
        
        # Fixed steps mode (baseline)
        lm_eval --model fast-dllm \\
                --model_args pretrained=GSAI-ML/LLaDA-8B-Instruct,steps=64 \\
                --tasks humaneval
    """
    
    def __init__(
        self,
        pretrained: str = "GSAI-ML/LLaDA-8B-Instruct",
        batch_size: int = 1,
        max_gen_toks: int = 256,
        # Fast-dLLM parameters
        steps: int = 256,           # Baseline steps (used when threshold/factor is None)
        block_length: int = 0,      # Block length (0 means same as gen_length)
        threshold: float = None,    # Confidence threshold (e.g., 0.9)
        factor: float = None,       # Dynamic factor (e.g., 1.0)
        remasking: str = "low_confidence",  # 'low_confidence' or 'random'
        temperature: float = 0.0,
        softmax_dtype: str = "float64",  # "float64" (default) or "bfloat16"
        logits_eos_inf: bool = False,  # Set EOS token logits to -inf
        confidence_eos_eot_inf: bool = False,  # Set EOS/EOT confidence to -inf
        # NFE analysis
        analyze_nfe: bool = False,  # If True, track effective vs EOT-only NFE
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
        
        # Fast-dLLM parameters
        self.steps = int(steps)
        self.block_length = int(block_length) if block_length else 0
        self.threshold = float(threshold) if threshold is not None else None
        self.factor = float(factor) if factor is not None else None
        self.remasking = remasking
        self.temperature = float(temperature)
        self.softmax_dtype = softmax_dtype
        self.logits_eos_inf = logits_eos_inf if isinstance(logits_eos_inf, bool) else str(logits_eos_inf).lower() == 'true'
        self.confidence_eos_eot_inf = confidence_eos_eot_inf if isinstance(confidence_eos_eot_inf, bool) else str(confidence_eos_eot_inf).lower() == 'true'
        
        # NFE analysis
        self.analyze_nfe = analyze_nfe if isinstance(analyze_nfe, bool) else str(analyze_nfe).lower() == 'true'
        self.nfe_output_dir = nfe_output_dir
        
        # Logging
        self.summary_file = summary_file
        self.task_name = task_name
        
        # LLaDA mask token ID
        self.mask_id = 126336
        
        # Determine mode
        if self.threshold is not None:
            self.mode = "threshold"
        elif self.factor is not None:
            self.mode = "dynamic"
        else:
            self.mode = "fixed_steps"
        
        print(f"Loading LLaDA model for Fast-dLLM: {pretrained}")
        print(f"Fast-dLLM mode: {self.mode}")
        if self.mode == "threshold":
            print(f"  threshold={self.threshold}")
        elif self.mode == "dynamic":
            print(f"  factor={self.factor}")
        else:
            print(f"  steps={self.steps}")
        if self.block_length > 0:
            print(f"  block_length={self.block_length}")
        if self.logits_eos_inf:
            print(f"  logits_eos_inf={self.logits_eos_inf}")
        if self.confidence_eos_eot_inf:
            print(f"  confidence_eos_eot_inf={self.confidence_eos_eot_inf}")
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
                if self.mode == "threshold":
                    run_name = f"fast_dllm_thresh{self.threshold}_L{self._max_gen_toks}"
                elif self.mode == "dynamic":
                    run_name = f"fast_dllm_factor{self.factor}_L{self._max_gen_toks}"
                else:
                    run_name = f"fast_dllm_steps{self.steps}_L{self._max_gen_toks}"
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
        fast_dllm_stats = {
            'nfe': [],  # Number of Forward Evaluations
            'generation_times': [],
        }
        # NFE analysis stats (only populated when analyze_nfe=True)
        if self.analyze_nfe:
            fast_dllm_stats['effective_nfe'] = []
            fast_dllm_stats['eot_only_nfe'] = []
            fast_dllm_stats['effective_gen_length'] = []
            fast_dllm_stats['per_block_nfe'] = []
            fast_dllm_stats['per_block_effective_nfe'] = []
            fast_dllm_stats['per_block_eot_only_nfe'] = []
            fast_dllm_stats['effective_tokens_per_step'] = []
            fast_dllm_stats['per_block_effective_tokens_per_step'] = []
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
                # Adjust block_length to be a divisor of gen_length
                block_length = gen_length
            
            with torch.no_grad():
                if self.analyze_nfe:
                    output, nfe, nfe_stats = fast_dllm_generate(
                        model=self.model,
                        prompt=context_enc,
                        steps=self.steps,
                        gen_length=gen_length,
                        block_length=block_length,
                        temperature=self.temperature,
                        remasking=self.remasking,
                        mask_id=self.mask_id,
                        threshold=self.threshold,
                        factor=self.factor,
                        softmax_dtype=self.softmax_dtype,
                        logits_eos_inf=self.logits_eos_inf,
                        confidence_eos_eot_inf=self.confidence_eos_eot_inf,
                        analyze_nfe=True,
                    )
                    # Collect NFE analysis stats
                    fast_dllm_stats['effective_nfe'].append(nfe_stats.get('effective_nfe', 0))
                    fast_dllm_stats['eot_only_nfe'].append(nfe_stats.get('eot_only_nfe', 0))
                    fast_dllm_stats['effective_gen_length'].append(nfe_stats.get('effective_gen_length', gen_length))
                    fast_dllm_stats['per_block_nfe'].append(nfe_stats.get('per_block_nfe', []))
                    fast_dllm_stats['per_block_effective_nfe'].append(nfe_stats.get('per_block_effective_nfe', []))
                    fast_dllm_stats['per_block_eot_only_nfe'].append(nfe_stats.get('per_block_eot_only_nfe', []))
                    fast_dllm_stats['effective_tokens_per_step'].append(nfe_stats.get('effective_tokens_per_step', []))
                    fast_dllm_stats['per_block_effective_tokens_per_step'].append(nfe_stats.get('per_block_effective_tokens_per_step', []))
                else:
                    output, nfe = fast_dllm_generate(
                        model=self.model,
                        prompt=context_enc,
                        steps=self.steps,
                        gen_length=gen_length,
                        block_length=block_length,
                        temperature=self.temperature,
                        remasking=self.remasking,
                        mask_id=self.mask_id,
                        threshold=self.threshold,
                        factor=self.factor,
                        softmax_dtype=self.softmax_dtype,
                        logits_eos_inf=self.logits_eos_inf,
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
            fast_dllm_stats['nfe'].append(nfe)
            fast_dllm_stats['generation_times'].append(gen_time)
            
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
                'nfe': nfe,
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
                per_block_eff_toks = nfe_stats.get('per_block_effective_tokens_per_step', [])
                output_preview = generated_text[:50].replace('\n', ' ') + "..." if len(generated_text) > 50 else generated_text.replace('\n', ' ')
                print(f"  [{idx+1}/{len(requests)}] NFE={nfe} (Eff={eff_nfe}, EOT={eot_nfe}) | EffLen={eff_len}/{gen_length}")
                if eff_toks_per_step:
                    avg_eff_toks = sum(eff_toks_per_step) / len(eff_toks_per_step) if eff_toks_per_step else 0
                    print(f"    Eff tokens/step: {eff_toks_per_step} (avg={avg_eff_toks:.1f})")
                if per_block:
                    block_info = " | ".join([f"B{i+1}:{per_block[i]}({per_block_eff[i] if i < len(per_block_eff) else 0}/{per_block_eot[i] if i < len(per_block_eot) else 0})" for i in range(len(per_block))])
                    print(f"    Per-block [NFE(Eff/EOT)]: {block_info}")
            else:
                output_preview = generated_text[:50].replace('\n', ' ') + "..." if len(generated_text) > 50 else generated_text.replace('\n', ' ')
                print(f"  [{idx+1}/{len(requests)}] NFE={nfe} | Time={gen_time:.2f}s | Output: {output_preview}")
        
        # Log stats to wandb if available
        try:
            import wandb
            if wandb.run is not None:
                if fast_dllm_stats['nfe']:
                    avg_nfe = sum(fast_dllm_stats['nfe']) / len(fast_dllm_stats['nfe'])
                    avg_time = sum(fast_dllm_stats['generation_times']) / len(fast_dllm_stats['generation_times'])
                    
                    wandb.log({
                        'fast_dllm/avg_nfe': avg_nfe,
                        'fast_dllm/avg_generation_time': avg_time,
                        'fast_dllm/total_samples': len(results),
                    })
                
                # Summary table
                summary_columns = ["Mode", "Threshold/Factor/Steps", "Avg_NFE", "Avg_Time"]
                if self.mode == "threshold":
                    mode_val = self.threshold
                elif self.mode == "dynamic":
                    mode_val = self.factor
                else:
                    mode_val = self.steps
                summary_data = [[
                    self.mode,
                    mode_val,
                    round(avg_nfe if fast_dllm_stats['nfe'] else 0, 1),
                    round(avg_time if fast_dllm_stats['generation_times'] else 0, 2),
                ]]
                wandb.log({"summary_comparison": wandb.Table(columns=summary_columns, data=summary_data)})
                
                # Sample results table
                columns = ["Sample", "Prompt", "Output", "Time", "NFE"]
                table_data = [
                    [d['sample_idx'], d['prompt'], d['output'], d['time'], d['nfe']]
                    for d in sample_details
                ]
                wandb.log({"sample_results": wandb.Table(columns=columns, data=table_data)})
        except ImportError:
            pass
        
        # Save metrics to JSON
        import json
        import datetime
        
        avg_nfe = sum(fast_dllm_stats['nfe']) / len(fast_dllm_stats['nfe']) if fast_dllm_stats['nfe'] else 0
        avg_time = sum(fast_dllm_stats['generation_times']) / len(fast_dllm_stats['generation_times']) if fast_dllm_stats['generation_times'] else 0
        total_time = sum(fast_dllm_stats['generation_times'])
        total_tokens = len(results) * self._max_gen_toks
        token_per_second = compute_tokens_per_second(total_tokens, total_time)
        
        metrics = {
            'timestamp': datetime.datetime.now().isoformat(),
            'config': {
                'mode': self.mode,
                'threshold': self.threshold,
                'factor': self.factor,
                'steps': self.steps,
                'max_gen_toks': self._max_gen_toks,
                'block_length': self.block_length,
                'temperature': self.temperature,
                'remasking': self.remasking,
                'logits_eos_inf': self.logits_eos_inf,
                'confidence_eos_eot_inf': self.confidence_eos_eot_inf,
                'latency_definition': 'prompt_tokenization_to_decoded_output_wall_clock',
                'cuda_synchronized_timing': True,
                'token_per_second_definition': 'num_samples * max_gen_toks / total_time',
            },
            'summary': {
                'num_samples': len(results),
                'avg_nfe': round(avg_nfe, 2),
                'avg_generation_time': round(avg_time, 3),
                'total_time': round(total_time, 1),
                'token_per_second': round(token_per_second, 3),
            },
            'per_sample': sample_details,
            'raw_stats': {
                'all_nfe': fast_dllm_stats['nfe'],
                'all_times': [round(x, 3) for x in fast_dllm_stats['generation_times']],
            }
        }
        
        # Save to file - use OUTPUT_PATH env var (set by sbatch) if available
        output_path = os.environ.get('OUTPUT_PATH', '')
        if output_path and os.path.isdir(output_path):
            metrics_dir = output_path
        else:
            metrics_dir = os.environ.get(
                'FAST_DLLM_METRICS_DIR',
                str(REPO_ROOT / 'results' / 'fast_dllm_metrics'),
            )
        os.makedirs(metrics_dir, exist_ok=True)
        
        timestamp_str = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        if self.mode == "threshold":
            config_str = f"thresh{self.threshold}"
        elif self.mode == "dynamic":
            config_str = f"factor{self.factor}"
        else:
            config_str = f"steps{self.steps}"
        
        metrics_filename = f"fast_dllm_metrics_{config_str}_L{self._max_gen_toks}_{timestamp_str}.json"
        metrics_path = os.path.join(metrics_dir, metrics_filename)
        
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"📊 Fast-dLLM metrics saved to: {metrics_path}")
        
        # Save NFE analysis to separate JSON if enabled
        if self.analyze_nfe and fast_dllm_stats.get('effective_nfe'):
            nfe_analysis = {
                'timestamp': datetime.datetime.now().isoformat(),
                'task': self.task_name,
                'config': {
                    'mode': self.mode,
                    'threshold': self.threshold,
                    'block_length': self.block_length,
                    'gen_length': self._max_gen_toks,
                },
                'summary': {
                    'num_samples': len(results),
                    'avg_nfe': round(avg_nfe, 2),
                    'avg_effective_nfe': round(sum(fast_dllm_stats['effective_nfe']) / len(fast_dllm_stats['effective_nfe']), 2),
                    'avg_eot_only_nfe': round(sum(fast_dllm_stats['eot_only_nfe']) / len(fast_dllm_stats['eot_only_nfe']), 2),
                    'avg_effective_gen_length': round(sum(fast_dllm_stats['effective_gen_length']) / len(fast_dllm_stats['effective_gen_length']), 1),
                },
                'per_sample': [
                    {
                        'sample_idx': i,
                        'nfe': fast_dllm_stats['nfe'][i],
                        'effective_nfe': fast_dllm_stats['effective_nfe'][i],
                        'eot_only_nfe': fast_dllm_stats['eot_only_nfe'][i],
                        'effective_gen_length': fast_dllm_stats['effective_gen_length'][i],
                        'effective_tokens_per_step': fast_dllm_stats['effective_tokens_per_step'][i] if i < len(fast_dllm_stats['effective_tokens_per_step']) else [],
                        'per_block_nfe': fast_dllm_stats['per_block_nfe'][i] if i < len(fast_dllm_stats['per_block_nfe']) else [],
                        'per_block_effective_nfe': fast_dllm_stats['per_block_effective_nfe'][i] if i < len(fast_dllm_stats['per_block_effective_nfe']) else [],
                        'per_block_eot_only_nfe': fast_dllm_stats['per_block_eot_only_nfe'][i] if i < len(fast_dllm_stats['per_block_eot_only_nfe']) else [],
                        'per_block_effective_tokens_per_step': fast_dllm_stats['per_block_effective_tokens_per_step'][i] if i < len(fast_dllm_stats['per_block_effective_tokens_per_step']) else [],
                        'prompt': sample_details[i].get('prompt', ''),
                        'output': sample_details[i].get('output', ''),
                        'raw_output': sample_details[i].get('raw_output', ''),
                    }
                    for i in range(len(results))
                ],
            }
            
            # Save NFE analysis - use nfe_output_dir if specified, otherwise metrics_dir
            nfe_filename = f"nfe_analysis_{self.task_name}_{config_str}_B{self.block_length}_{timestamp_str}.json"
            if self.nfe_output_dir:
                os.makedirs(self.nfe_output_dir, exist_ok=True)
                nfe_path = os.path.join(self.nfe_output_dir, nfe_filename)
            else:
                nfe_path = os.path.join(metrics_dir, nfe_filename)
            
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
                    header = ['timestamp', 'task', 'mode', 'threshold', 'factor', 'steps', 
                                    'gen_length', 'block_length', 'num_samples', 'avg_nfe', 'avg_time', 'total_time', 'avg_raw_output_length']
                    if self.analyze_nfe:
                        header.extend(['avg_effective_nfe', 'avg_eot_only_nfe', 'avg_effective_gen_length'])
                    writer.writerow(header)
                
                row_data = [
                    datetime.datetime.now().isoformat(),
                    self.task_name,
                    self.mode,
                    self.threshold,
                    self.factor,
                    self.steps,
                    self._max_gen_toks,
                    self.block_length if self.block_length > 0 else self._max_gen_toks,
                    len(results),
                    round(avg_nfe, 1),
                    round(avg_time, 2),
                    round(total_time, 1),
                    round(sum(s['raw_output_length'] for s in sample_details) / len(sample_details), 1) if sample_details else 0
                ]
                if self.analyze_nfe and fast_dllm_stats['effective_nfe']:
                    avg_eff_nfe = sum(fast_dllm_stats['effective_nfe']) / len(fast_dllm_stats['effective_nfe'])
                    avg_eot_nfe = sum(fast_dllm_stats['eot_only_nfe']) / len(fast_dllm_stats['eot_only_nfe'])
                    avg_eff_len = sum(fast_dllm_stats['effective_gen_length']) / len(fast_dllm_stats['effective_gen_length'])
                    row_data.extend([round(avg_eff_nfe, 1), round(avg_eot_nfe, 1), round(avg_eff_len, 1)])
                writer.writerow(row_data)
            print(f"📝 Summary appended to {self.summary_file}")
        
        return results
    
    def loglikelihood(self, requests, disable_tqdm: bool = False):
        """Compute log-likelihood - not supported for discrete diffusion models."""
        raise NotImplementedError(
            "loglikelihood is not supported for discrete diffusion models. "
            "Use generation tasks (HumanEval, MBPP, GSM8K) instead."
        )
    
    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("loglikelihood_rolling not supported for Fast-dLLM")


# For direct import
if __name__ == "__main__":
    print("Fast-dLLM model wrapper for lm-evaluation-harness")
    print("Usage: lm_eval --model fast-dllm --model_args pretrained=GSAI-ML/LLaDA-8B-Instruct,threshold=0.9 --tasks humaneval")
