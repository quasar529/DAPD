"""
Dream EB Sampler model wrapper for lm-evaluation-harness.

EB Sampler: Entropy-Budget based decoding for Dream discrete diffusion model.
Reference: "Accelerated Sampling from Masked Diffusion Models via Entropy Bounded Unmasking"
           (https://arxiv.org/abs/2505.24857)

This implementation is algorithmically identical to llada_eb_sampler.py,
adapted for Dream model architecture.
"""
import sys
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
repo_root_str = str(REPO_ROOT)
if repo_root_str not in sys.path:
    sys.path.insert(0, repo_root_str)

EB_ROOT = Path(os.environ.get("EB_ROOT", REPO_ROOT / "baselines" / "EB"))
KLASS_ROOT = Path(os.environ.get("KLASS_ROOT", REPO_ROOT / "baselines" / "KLASS"))
for path in (EB_ROOT, KLASS_ROOT / "src" / "model"):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

import torch
from typing import List, Optional
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from transformers import AutoTokenizer, AutoModel
from dapd.latency import compute_tokens_per_second, sync_if_cuda

# Import Dream EB Sampler decode function from the EB/KLASS baseline tree.
from dream_eb_wrapper import dream_eb_sampler_decode, get_dream_mask_token_id


@register_model("dream-eb")
class DreamEBModel(LM):
    """
    Dream EB Sampler: Entropy-Budget based Decoding for Dream model.
    
    Uses entropy budget constraint to dynamically determine how many
    tokens to unmask at each step based on accumulated entropy.
    
    Usage:
        # Default EB Sampler mode
        lm_eval --model dream-eb \\
                --model_args pretrained=Dream-org/Dream-v0-Instruct-7B,eb_gamma=0.1 \\
                --tasks humaneval \\
                --batch_size 1
        
        # With custom remasking strategy
        lm_eval --model dream-eb \\
                --model_args pretrained=Dream-org/Dream-v0-Instruct-7B,eb_gamma=0.2,remasking=topk_margin \\
                --tasks humaneval
    """
    
    def __init__(
        self,
        pretrained: str = "Dream-org/Dream-v0-Instruct-7B",
        batch_size: int = 1,
        max_gen_toks: int = 256,
        # EB Sampler parameters
        steps: int = 256,              # Total steps
        block_length: int = 0,         # Block length (0 = same as gen_length)
        eb_gamma: float = 0.1,         # Entropy budget threshold
        remasking: str = "low_confidence",  # 'low_confidence', 'topk_margin', 'entropy'
        temperature: float = 0.0,      # Sampling temperature
        # EOS handling (LLaDA Appendix B.4)
        confidence_eos_eot_inf: bool = False,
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
        
        # EB Sampler parameters
        self.steps = int(steps)
        self.block_length = int(block_length) if block_length else 0
        self.eb_gamma = float(eb_gamma)
        self.remasking = remasking
        self.temperature = float(temperature)
        
        # EOS handling (LLaDA Appendix B.4)
        self.confidence_eos_eot_inf = confidence_eos_eot_inf if isinstance(confidence_eos_eot_inf, bool) else str(confidence_eos_eot_inf).lower() == 'true'
        
        # Logging
        self.summary_file = summary_file
        self.task_name = task_name
        
        print(f"Loading Dream model for EB Sampler: {pretrained}")
        print(f"EB Sampler configuration:")
        print(f"  eb_gamma={self.eb_gamma}")
        print(f"  remasking={self.remasking}")
        print(f"  steps={self.steps}")
        print(f"  block_length={self.block_length if self.block_length > 0 else 'gen_length'}")
        if self.confidence_eos_eot_inf:
            print(f"  confidence_eos_eot_inf={self.confidence_eos_eot_inf}")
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
        
        # Get Dream mask token ID dynamically
        self.mask_id = get_dream_mask_token_id(self.model, self.tokenizer)
        print(f"Mask token ID: {self.mask_id}")
        
        # Update wandb run name if active
        try:
            import wandb
            if wandb.run is not None:
                run_name = f"dream_eb_gamma{self.eb_gamma}_{self.remasking}_L{self._max_gen_toks}"
                wandb.run.name = run_name
                print(f"WandB run name set to: {run_name}")
        except ImportError:
            pass
    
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
        """Generate text until stop sequences are reached."""
        from tqdm import tqdm
        
        results = []
        eb_stats = {
            'used_steps': [],
            'generation_times': [],
        }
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
            
            # Encode context
            context_enc = self.tokenizer.encode(context, return_tensors="pt", add_special_tokens=False)
            context_enc = context_enc.to(self._device)
            
            # Generate with timing
            sync_if_cuda(self._device)
            start_time = time.perf_counter()
            gen_length = max_gen_toks
            block_length = self.block_length if self.block_length > 0 else gen_length
            
            # Ensure gen_length is divisible by block_length
            if gen_length % block_length != 0:
                block_length = gen_length
            
            with torch.no_grad():
                output, used_steps = dream_eb_sampler_decode(
                    model=self.model,
                    tokenizer=self.tokenizer,
                    input_ids=context_enc,
                    gen_length=gen_length,
                    steps=self.steps,
                    block_length=block_length,
                    eb_gamma=self.eb_gamma,
                    remasking=self.remasking,
                    temperature=self.temperature,
                    mask_id=self.mask_id,
                    confidence_eos_eot_inf=self.confidence_eos_eot_inf,
                )
            
            sync_if_cuda(self._device)
            gen_time = time.perf_counter() - start_time
            token_per_second = compute_tokens_per_second(gen_length, gen_time)
            eb_stats['used_steps'].append(used_steps)
            eb_stats['generation_times'].append(gen_time)
            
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
                'prompt': context,
                'output': generated_text,
                'raw_output': raw_output,
                'raw_output_length': raw_output_length,
                'time': round(gen_time, 2),
                'token_per_second': round(token_per_second, 3),
                'used_steps': used_steps,
            })
            
            # Per-sample console log
            output_preview = generated_text[:50].replace('\n', ' ') + "..." if len(generated_text) > 50 else generated_text.replace('\n', ' ')
            print(f"  [{idx+1}/{len(requests)}] Steps={used_steps} | TPS={token_per_second:.1f} | Time={gen_time:.2f}s | Output: {output_preview}")
        
        # Log stats to wandb if available
        try:
            import wandb
            if wandb.run is not None:
                if eb_stats['used_steps']:
                    avg_steps = sum(eb_stats['used_steps']) / len(eb_stats['used_steps'])
                    avg_time = sum(eb_stats['generation_times']) / len(eb_stats['generation_times'])
                    
                    wandb.log({
                        'dream_eb/avg_steps': avg_steps,
                        'dream_eb/avg_generation_time': avg_time,
                        'dream_eb/total_samples': len(results),
                    })
        except ImportError:
            pass
        
        # Save metrics to JSON
        import json
        import datetime
        
        avg_steps = sum(eb_stats['used_steps']) / len(eb_stats['used_steps']) if eb_stats['used_steps'] else 0
        avg_time = sum(eb_stats['generation_times']) / len(eb_stats['generation_times']) if eb_stats['generation_times'] else 0
        total_time = sum(eb_stats['generation_times'])
        token_per_second = compute_tokens_per_second(len(results) * self._max_gen_toks, total_time)
        
        metrics = {
            'timestamp': datetime.datetime.now().isoformat(),
            'config': {
                'alg': 'dream_eb_sampler',
                'eb_gamma': self.eb_gamma,
                'remasking': self.remasking,
                'steps': self.steps,
                'max_gen_toks': self._max_gen_toks,
                'block_length': self.block_length,
                'temperature': self.temperature,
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
                'all_steps': eb_stats['used_steps'],
                'all_times': [round(x, 3) for x in eb_stats['generation_times']],
            }
        }
        
        # Save to file - use OUTPUT_PATH env var (set by sbatch) if available
        output_path = os.environ.get('OUTPUT_PATH', '')
        if output_path and os.path.isdir(output_path):
            metrics_dir = output_path
        else:
            default_metrics_dir = REPO_ROOT / "evaluation" / "lm-evaluation-harness" / "results" / "metrics"
            metrics_dir = os.environ.get('DREAM_EB_METRICS_DIR', str(default_metrics_dir))
        os.makedirs(metrics_dir, exist_ok=True)
        
        timestamp_str = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        config_str = f"eb_gamma{self.eb_gamma}_{self.remasking}"
        
        metrics_filename = f"dream_eb_metrics_{config_str}_L{self._max_gen_toks}_{timestamp_str}.json"
        metrics_path = os.path.join(metrics_dir, metrics_filename)
        
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"📊 Dream EB Sampler metrics saved to: {metrics_path}")
        
        # Save to summary CSV if specified
        if self.summary_file:
            import csv
            file_exists = os.path.exists(self.summary_file)
            with open(self.summary_file, 'a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(['timestamp', 'task', 'alg', 'eb_gamma', 'remasking',
                                    'gen_length', 'block_length', 'num_samples', 'avg_steps',
                                    'avg_time', 'total_time', 'token_per_second',
                                    'avg_raw_output_length'])
                writer.writerow([
                    datetime.datetime.now().isoformat(),
                    self.task_name,
                    'dream_eb_sampler',
                    self.eb_gamma,
                    self.remasking,
                    self._max_gen_toks,
                    self.block_length if self.block_length > 0 else self._max_gen_toks,
                    len(results),
                    round(avg_steps, 1),
                    round(avg_time, 2),
                    round(total_time, 1),
                    round(token_per_second, 3),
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
        raise NotImplementedError("loglikelihood_rolling not supported for Dream EB Sampler")


# For direct import
if __name__ == "__main__":
    print("Dream EB Sampler model wrapper for lm-evaluation-harness")
    print("Usage: lm_eval --model dream-eb --model_args pretrained=Dream-org/Dream-v0-Instruct-7B,eb_gamma=0.1 --tasks humaneval")
