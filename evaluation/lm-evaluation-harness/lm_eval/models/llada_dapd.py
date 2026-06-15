"""
LLaDA + DAPD model wrapper for lm-evaluation-harness.
Enables evaluation of DAPD decoding on HumanEval, MBPP, and other generation tasks.
"""
import sys
import os
import time
from pathlib import Path

# Add repository root to path for `dapd` import.
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from typing import Any, List
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from transformers import AutoTokenizer, AutoModel

from dapd import generate_dapd, generate_dapd_with_blocks
from dapd.core import validate_dapd_algorithm
from dapd.latency import (
    compute_tokens_per_second,
    generation_inference_context,
    sync_if_cuda,
)

_LEGACY_LLADA1_MASK_ID = 126336
_LEGACY_LLADA1_EOS_ID = 126081


def _resolve_runtime_token_ids(tokenizer: Any) -> tuple[int, int]:
    mask_id = getattr(tokenizer, "mask_token_id", None)
    if mask_id is None:
        mask_id = _LEGACY_LLADA1_MASK_ID
    if mask_id is None:
        raise ValueError("Could not resolve mask_token_id for the current model.")

    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        eos_id = getattr(tokenizer, "pad_token_id", None)
    if eos_id is None:
        eos_id = _LEGACY_LLADA1_EOS_ID
    if eos_id is None:
        raise ValueError("Could not resolve eos_token_id for the current model.")

    return int(mask_id), int(eos_id)


@register_model("llada-dapd")
class LLaDAModelDAPD(LM):
    """
    LLaDA model with DAPD (Training-Free Latent Dependency Graph Decoding).
    
    Usage:
        lm_eval --model llada-dapd \
                --model_args pretrained=GSAI-ML/LLaDA-8B-Instruct,tau_min=0.01,tau_max=0.15,alg=dapd_staged \
                --tasks humaneval \
                --batch_size 1
    """
    
    def __init__(
        self,
        pretrained: str = "GSAI-ML/LLaDA-8B-Instruct",
        batch_size: int = 1,
        max_gen_toks: int = 512,
        # DAPD paper parameters
        layer_ratio: float = 0.3,
        summary_file: str = "",  # Path to CSV summary file
        task_name: str = "",  # Task name for logging (e.g., "humaneval")
        tau_min: float = 0.01,
        tau_max: float = 0.15,
        # Block length for compatibility
        block_length: int = 0,  # Block length (0 = gen_length, for logging)
        # Paper-facing DAPD algorithm selector.
        alg: str = "dapd_staged",
        **kwargs,
    ):
        super().__init__()

        # Handle device from kwargs or default
        device = kwargs.pop('device', 'cuda')
        if kwargs:
            raise ValueError(f"Unsupported model_args for public DAPD: {sorted(kwargs)}")
        
        self.pretrained = pretrained
        self._device = torch.device(device)
        self._batch_size = int(batch_size)
        self._max_gen_toks = int(max_gen_toks)
        
        # DAPD parameters
        self.method = "dapd"
        self.layer_ratio = float(layer_ratio)
        self.summary_file = summary_file
        self.task_name = task_name
        
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        
        # Block length for compatibility
        self.block_length = int(block_length) if block_length else 0

        self.dapd_algorithm = validate_dapd_algorithm(alg)
        print(f"Loading LLaDA model: {pretrained}")
        print("DAPD enabled: True")
        print(f"  DAPD alg: {self.dapd_algorithm}, tau=[{self.tau_min}, {self.tau_max}]")
        if summary_file:
            print(f"Summary will be logged to: {summary_file}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained,
            trust_remote_code=True,
        )
        self.tokenizer.padding_side = 'left'
        
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.mask_id, self.eos_token_id = _resolve_runtime_token_ids(self.tokenizer)
        print(
            f"  runtime_tokens: mask_id={self.mask_id}, eos_id={self.eos_token_id}"
        )

        self.model = AutoModel.from_pretrained(
            pretrained,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).to(self._device).eval()
        
        # Update wandb run name with experiment info if wandb is active
        try:
            import wandb
            if wandb.run is not None:
                run_name = f"dapd_L{self._max_gen_toks}_τ{self.tau_min}-{self.tau_max}_{self.dapd_algorithm}"
                wandb.run.name = run_name
                print(f"WandB run name set to: {run_name}")
        except ImportError:
            pass
    
    @property
    def eot_token_id(self):
        return self.eos_token_id
    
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

    @property
    def tokenizer_name(self) -> str:
        return self.pretrained

    def apply_chat_template(
        self, chat_history: List[dict], add_generation_prompt: bool = True
    ) -> str:
        """Apply the tokenizer chat template when lm-eval is run with --apply_chat_template."""
        return self.tokenizer.apply_chat_template(
            chat_history,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    
    def _model_generate(self, context: torch.Tensor, max_length: int, **kwargs) -> torch.Tensor:
        """Generate tokens using the paper DAPD decoder."""
        gen_length = max_length - context.shape[1]
        
        if gen_length <= 0:
            return context
        
        attention_mask = torch.ones_like(context)
        
        with generation_inference_context():
            output, stats = generate_dapd(
                model=self.model,
                prompt=context,
                attention_mask=attention_mask,
                gen_length=gen_length,
                tau_min=self.tau_min,
                tau_max=self.tau_max,
                layer_ratio=self.layer_ratio,
                mask_id=self.mask_id,
                alg=self.dapd_algorithm,
                verbose=False,
            )
        
        return output
    
    def generate_until(self, requests, disable_tqdm: bool = False) -> List[str]:
        """Generate text until stop sequences are reached."""
        from tqdm import tqdm
        
        results = []
        dapd_stats = {
            'total_steps': [],
            'tokens_per_step': [],
            'unmasked_tokens_per_step': [],
            'avg_dependency': [],
            'generation_times': [],
        }
        sample_details = []  # For WandB table
        
        for idx, request in enumerate(tqdm(requests, disable=disable_tqdm, desc="Generating")):
            context, gen_kwargs = request.args
            
            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]
            
            # ALWAYS use our max_gen_toks from model_args, ignoring task defaults
            # Task yaml often specifies max_gen_toks (e.g., 1024 for humaneval)
            # but we want to use whatever was passed via --model_args
            max_gen_toks = self._max_gen_toks
            task_max_gen_toks = gen_kwargs.get("max_gen_toks", None)
            if task_max_gen_toks and task_max_gen_toks != max_gen_toks:
                print(f"  [Override] Task requested max_gen_toks={task_max_gen_toks}, using model_args value={max_gen_toks}")
            
            sync_if_cuda(self._device)
            start_time = time.perf_counter()

            # Encode context
            context_enc = self.tokenizer.encode(context, return_tensors="pt", add_special_tokens=False)
            context_enc = context_enc.to(self._device)

            max_length = context_enc.shape[1] + max_gen_toks
            
            gen_length = max_length - context_enc.shape[1]
            attention_mask = torch.ones_like(context_enc)
            
            current_stats = {
                'total_steps': 0,
                'avg_tokens_per_step': 0,
                'avg_dependency': [],
                'tokens_per_step': [],
            }
            
            with generation_inference_context():
                actual_block_length = self.block_length if self.block_length > 0 else gen_length
                use_blockwise_dapd = 0 < actual_block_length < gen_length
                if use_blockwise_dapd and gen_length % actual_block_length != 0:
                    raise ValueError(
                        f"block_length ({actual_block_length}) must divide gen_length ({gen_length}) "
                        "for block-aware DAPD decoding."
                    )

                generation_fn = generate_dapd_with_blocks if use_blockwise_dapd else generate_dapd
                dapd_kwargs = dict(
                    model=self.model,
                    prompt=context_enc,
                    attention_mask=attention_mask,
                    gen_length=gen_length,
                    tau_min=self.tau_min,
                    tau_max=self.tau_max,
                    layer_ratio=self.layer_ratio,
                    mask_id=self.mask_id,
                    alg=self.dapd_algorithm,
                    collect_step_history=False,
                    verbose=False,
                )
                if use_blockwise_dapd:
                    dapd_kwargs.update(block_length=actual_block_length, attention_scope="global")

                output, current_stats = generation_fn(**dapd_kwargs)
                # Collect stats
                dapd_stats['total_steps'].append(current_stats['total_steps'])
                dapd_stats['tokens_per_step'].append(current_stats['avg_tokens_per_step'])
                dapd_stats['unmasked_tokens_per_step'].append([
                    int(x) for x in current_stats.get('tokens_per_step', [])
                ])
                if current_stats.get('avg_dependency'):
                    dapd_stats['avg_dependency'].append(sum(current_stats['avg_dependency']) / len(current_stats['avg_dependency']))
            
            # Decode only generated tokens
            generated_tokens = output[0, context_enc.shape[1]:]
            generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            
            # Save raw output BEFORE stop sequence parsing (truly raw model output)
            raw_output = generated_text
            
            # Calculate valid token length (excluding runtime EOS token)
            valid_tokens = [t for t in generated_tokens.tolist() if t != self.eos_token_id]
            raw_output_length = len(valid_tokens)
            
            # Apply stop sequences
            for stop_seq in until:
                if stop_seq in generated_text:
                    generated_text = generated_text.split(stop_seq)[0]

            sync_if_cuda(self._device)
            gen_time = time.perf_counter() - start_time
            dapd_stats['generation_times'].append(gen_time)
            
            results.append(generated_text)
            
            # Collect sample details for WandB table
            avg_dep = sum(current_stats.get('avg_dependency', [0])) / max(len(current_stats.get('avg_dependency', [1])), 1)
            sample_details.append({
                'sample_idx': idx,
                'prompt': context,
                'output': generated_text,
                'raw_output': raw_output,
                'raw_output_length': raw_output_length,
                'time': round(gen_time, 2),
                'token_per_second': round(compute_tokens_per_second(gen_length, gen_time), 3),
                'steps': current_stats['total_steps'],
                'tokens_per_step': round(current_stats['avg_tokens_per_step'], 2),
                'unmasked_tokens_per_step': [
                    int(x) for x in current_stats.get('tokens_per_step', [])
                ],
                'avg_dependency': round(avg_dep, 4),
            })
            # Per-sample console log
            actual_toks_generated = current_stats['total_steps'] * current_stats['avg_tokens_per_step']
            output_preview = generated_text[:50].replace('\n', ' ') + "..." if len(generated_text) > 50 else generated_text.replace('\n', ' ')
            print(f"  [{idx+1}/{len(requests)}] Steps={current_stats['total_steps']} | Toks={int(actual_toks_generated)} | Tok/Step={current_stats['avg_tokens_per_step']:.1f} | Output: {output_preview}", flush=True)
        
        # Log DAPD stats and tables to wandb if available
        try:
            import wandb
            if wandb.run is not None:
                # Summary metrics
                if dapd_stats['total_steps']:
                    avg_steps = sum(dapd_stats['total_steps']) / len(dapd_stats['total_steps'])
                    avg_tokens_per_step = sum(dapd_stats['tokens_per_step']) / len(dapd_stats['tokens_per_step']) if dapd_stats['tokens_per_step'] else 0
                    avg_time = sum(dapd_stats['generation_times']) / len(dapd_stats['generation_times'])
                    
                    wandb.log({
                        'dapd/avg_steps': avg_steps,
                        'dapd/avg_tokens_per_step': avg_tokens_per_step,
                        'dapd/avg_generation_time': avg_time,
                        'dapd/total_samples': len(results),
                    })
                    if dapd_stats['avg_dependency']:
                        wandb.log({
                            'dapd/avg_dependency': sum(dapd_stats['avg_dependency']) / len(dapd_stats['avg_dependency']),
                        })
                
                # Summary comparison table
                summary_columns = ["Method", "Avg_Steps", "Tokens/Step", "Avg_Time", "Avg_Dependency"]
                summary_data = [[
                    "DAPD",
                    round(avg_steps if dapd_stats['total_steps'] else 0, 1),
                    round(avg_tokens_per_step if dapd_stats['tokens_per_step'] else 0, 2),
                    round(avg_time if dapd_stats['generation_times'] else 0, 2),
                    round(sum(dapd_stats['avg_dependency'])/len(dapd_stats['avg_dependency']) if dapd_stats['avg_dependency'] else 0, 4),
                ]]
                wandb.log({"summary_comparison": wandb.Table(columns=summary_columns, data=summary_data)})
                
                # Sample results table
                columns = ["Sample", "Prompt", "Output", "Time", "Steps", "Tokens/Step", "Avg_Dependency"]
                table_data = [
                    [d['sample_idx'], d['prompt'], d['output'], d['time'], 
                     d['steps'], d['tokens_per_step'], d['avg_dependency']]
                    for d in sample_details
                ]
                wandb.log({"sample_results": wandb.Table(columns=columns, data=table_data)})
        except ImportError:
            pass
        
        # =====================================================================
        # ALWAYS save DAPD metrics to JSON for analysis
        # =====================================================================
        import json
        import datetime
        import os
        
        # Compute summary statistics
        avg_steps = sum(dapd_stats['total_steps']) / len(dapd_stats['total_steps']) if dapd_stats['total_steps'] else 0
        avg_tokens_per_step = sum(dapd_stats['tokens_per_step']) / len(dapd_stats['tokens_per_step']) if dapd_stats['tokens_per_step'] else 0
        avg_time = sum(dapd_stats['generation_times']) / len(dapd_stats['generation_times']) if dapd_stats['generation_times'] else 0
        avg_dep = sum(dapd_stats['avg_dependency']) / len(dapd_stats['avg_dependency']) if dapd_stats['avg_dependency'] else 0
        total_time = sum(dapd_stats['generation_times'])
        total_tokens = len(results) * self._max_gen_toks
        token_per_second = compute_tokens_per_second(total_tokens, total_time)
        
        # Build metrics dict
        dapd_metrics = {
            'timestamp': datetime.datetime.now().isoformat(),
            'config': {
                'method': self.method,
                'task_name': self.task_name,
                'max_gen_toks': self._max_gen_toks,
                'block_length': self.block_length if self.block_length > 0 else self._max_gen_toks,
                'layer_ratio': self.layer_ratio,
                'tau_min': self.tau_min,
                'tau_max': self.tau_max,
                'alg': self.dapd_algorithm,
                'latency_definition': 'prompt_tokenization_to_decoded_output_wall_clock',
                'cuda_synchronized_timing': True,
                'token_per_second_definition': 'num_samples * max_gen_toks / total_time',
            },
            'summary': {
                'num_samples': len(results),
                'avg_steps': round(avg_steps, 2),
                'avg_tokens_per_step': round(avg_tokens_per_step, 2),
                'avg_generation_time': round(avg_time, 3),
                'avg_dependency': round(avg_dep, 5),
                'total_time': round(total_time, 1),
                'token_per_second': round(token_per_second, 3),
                'speedup_vs_sequential': round(self._max_gen_toks / avg_steps, 2) if avg_steps > 0 else 0,
            },
            'per_sample': sample_details,
            'raw_stats': {
                'all_steps': dapd_stats['total_steps'],
                'all_tokens_per_step': [round(x, 2) for x in dapd_stats['tokens_per_step']],
                'all_unmasked_tokens_per_step': dapd_stats['unmasked_tokens_per_step'],
                'all_times': [round(x, 3) for x in dapd_stats['generation_times']],
            }
        }
        
        # Save to file - use OUTPUT_PATH env var (set by sbatch) if available
        output_path = os.environ.get('OUTPUT_PATH', '')
        if output_path and os.path.isdir(output_path):
            metrics_dir = output_path
        else:
            metrics_dir = os.environ.get(
                'DAPD_METRICS_DIR',
                str(REPO_ROOT / 'results' / 'dapd_metrics'),
            )
        os.makedirs(metrics_dir, exist_ok=True)
        
        # Generate collision-resistant filename from config.
        # Include task/dependency mode + microseconds + PID for concurrent sweep safety.
        def _safe_str(v):
            return str(v).replace("/", "_").replace(" ", "_")

        method_str = _safe_str(self.method)
        task_str = _safe_str(self.task_name if self.task_name else 'unknown_task')
        timestamp_str = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        pid_str = str(os.getpid())

        metrics_filename = (
            f"dapd_metrics_{task_str}_{method_str}_L{self._max_gen_toks}_{timestamp_str}_pid{pid_str}.json"
        )
        metrics_path = os.path.join(metrics_dir, metrics_filename)
        
        with open(metrics_path, 'w') as f:
            json.dump(dapd_metrics, f, indent=2)
        print(f"📊 DAPD metrics saved to: {metrics_path}")
        
        # Also save summary CSV (optional, for backward compatibility)
        if self.summary_file:
            import csv
            # Check if file exists AND has content (not empty)
            file_has_content = os.path.exists(self.summary_file) and os.path.getsize(self.summary_file) > 0
            with open(self.summary_file, 'a', newline='') as f:
                writer = csv.writer(f)
                if not file_has_content:
                    writer.writerow(['timestamp', 'task', 'method', 'alg',
                                    'gen_length', 'block_length', 'tau_min', 'tau_max',
                                    'num_samples', 'avg_steps', 'avg_tokens_per_step',
                                    'avg_time', 'avg_dependency', 'total_time', 'avg_raw_output_length', 'metric_name', 'metric_value'])
                writer.writerow([
                    datetime.datetime.now().isoformat(),
                    self.task_name,
                    self.method,
                    self.dapd_algorithm,
                    self._max_gen_toks,
                    self.block_length if self.block_length > 0 else self._max_gen_toks,
                    self.tau_min,
                    self.tau_max,
                    len(results),
                    round(avg_steps, 1),
                    round(avg_tokens_per_step, 2),
                    round(avg_time, 2),
                    round(avg_dep, 4),
                    round(total_time, 1),
                    round(sum(s['raw_output_length'] for s in sample_details) / len(sample_details), 1) if sample_details else 0,
                    '',  # metric_name - filled by update_summary_with_metrics.py
                    ''   # metric_value - filled by update_summary_with_metrics.py
                ])
            print(f"📝 Summary appended to {self.summary_file}")
        
        return results
    
    def loglikelihood(self, requests, disable_tqdm: bool = False):
        """Compute log-likelihood - not the primary use case for discrete diffusion."""
        raise NotImplementedError(
            "loglikelihood is not supported for discrete diffusion models. "
            "Use generation tasks (HumanEval, MBPP) instead."
        )
    
    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("loglikelihood_rolling not supported for LLaDA")


# For direct import
if __name__ == "__main__":
    print("LLaDA-DAPD model wrapper for lm-evaluation-harness")
    print("Usage: lm_eval --model llada-dapd --model_args pretrained=GSAI-ML/LLaDA-8B-Instruct,tau_min=0.01,tau_max=0.15,alg=dapd_staged --tasks humaneval")
