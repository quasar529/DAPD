"""DAPD model wrapper for ParallelBench."""

from __future__ import annotations

import sys
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from model.base_model import BaseModel, DLLMOutput

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dapd.core import validate_dapd_algorithm
from dapd.generation import generate_dapd, generate_dapd_with_blocks


LLADA_MASK_TOKEN_ID = 126336


@dataclass
class DapdGenerationConfig:
    gen_length: int = 32
    block_length: int = 0
    layer_ratio: float = 0.3
    tau_min: float = 0.01
    tau_max: float = 0.15
    alg: str = "dapd_staged"


class DapdModel(BaseModel):
    """ParallelBench wrapper for the paper DAPD decoder."""

    def __init__(self, model_name, **kwargs):
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).cuda()
        self.model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.tokenizer.mask_token_id = LLADA_MASK_TOKEN_ID
        self.mask_id = LLADA_MASK_TOKEN_ID
        self.model_name = model_name

        valid_config_keys = {f.name for f in fields(DapdGenerationConfig)}
        unsupported = sorted(set(kwargs) - valid_config_keys)
        if unsupported:
            raise ValueError(f"Unsupported public DAPD ParallelBench config keys: {unsupported}")
        self.default_gen_config = {key: value for key, value in kwargs.items() if key in valid_config_keys}

    def generate(self, messages, gen_config=None, output_history=False, **kwargs):
        del kwargs
        if isinstance(messages, list):
            prompt = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
        else:
            prompt = messages

        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.model.device)

        effective_gen_config = dict(self.default_gen_config)
        if gen_config is not None:
            unsupported = sorted(set(gen_config) - {f.name for f in fields(DapdGenerationConfig)})
            if unsupported:
                raise ValueError(f"Unsupported public DAPD ParallelBench config keys: {unsupported}")
            effective_gen_config.update(gen_config)
        config = DapdGenerationConfig(**effective_gen_config)

        generation_kwargs = dict(
            model=self.model,
            prompt=input_ids,
            attention_mask=None,
            gen_length=config.gen_length,
            layer_ratio=config.layer_ratio,
            tau_min=config.tau_min,
            tau_max=config.tau_max,
            mask_id=self.mask_id,
            alg=validate_dapd_algorithm(config.alg),
            verbose=False,
        )
        if 0 < config.block_length < config.gen_length:
            if config.gen_length % config.block_length != 0:
                raise ValueError(
                    f"block_length ({config.block_length}) must divide gen_length ({config.gen_length})."
                )
            result = generate_dapd_with_blocks(
                **generation_kwargs,
                block_length=config.block_length,
                attention_scope="global",
            )
        else:
            result = generate_dapd(**generation_kwargs)
        output_ids, stats = result

        generated_ids = output_ids[:, input_ids.shape[1] :]
        output_text = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

        history = self._build_history_from_stats(stats) if output_history else None
        decoding_order = stats.get("generation_order")

        return DLLMOutput(
            output=output_text,
            output_full={
                "stats": {k: v for k, v in stats.items() if k not in ["generation_order", "step_positions"]},
                "alg": config.alg,
            },
            input_ids=input_ids,
            output_ids=generated_ids,
            pad_token_id=self.tokenizer.pad_token_id,
            nfe=stats.get("total_forward_passes", stats.get("total_steps", 0)),
            history=history,
            decoding_order=decoding_order,
            decoding_order_corrs=None,
        )

    def _build_history_from_stats(self, stats):
        history = {
            "total_steps": stats.get("total_steps", 0),
            "tokens_per_step": stats.get("tokens_per_step", []),
            "avg_tokens_per_step": stats.get("avg_tokens_per_step", 0),
            "total_forward_passes": stats.get("total_forward_passes", 0),
        }
        if "tau_per_step" in stats:
            history["tau_per_step"] = stats["tau_per_step"]
        return history
