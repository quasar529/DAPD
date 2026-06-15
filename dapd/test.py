#!/usr/bin/env python3
"""Minimal end-to-end DAPD generation smoke test.

This script is intentionally separate from the official evaluation entrypoints.
Use it only to verify that the core DAPD generation path can load a model and
produce text from a prompt.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dapd.generation import generate_dapd, generate_dapd_with_blocks


LLADA1_MASK_TOKEN_ID = 126336


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one small DAPD generation.")
    parser.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument(
        "--prompt",
        default="Write one concise sentence explaining dependency-aware parallel decoding.",
    )
    parser.add_argument("--gen-length", type=int, default=32)
    parser.add_argument(
        "--block-length",
        type=int,
        default=0,
        help="Use multi-block DAPD when 0 < block_length < gen_length. Default: one block.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tau-min", type=float, default=0.01)
    parser.add_argument("--tau-max", type=float, default=0.15)
    parser.add_argument("--layer-ratio", type=float, default=0.3)
    parser.add_argument("--alg", default="dapd_direct", choices=("dapd_staged", "dapd_direct"))
    parser.add_argument("--apply-chat-template", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_mask_token_id(tokenizer: object) -> int:
    mask_id = getattr(tokenizer, "mask_token_id", None)
    if mask_id is None:
        mask_id = LLADA1_MASK_TOKEN_ID
    if mask_id is None:
        raise ValueError("Could not resolve mask_token_id. Pass a LLaDA-compatible model.")
    return int(mask_id)


def build_prompt(tokenizer: object, prompt: str, apply_chat_template: bool) -> str:
    if not apply_chat_template or not hasattr(tokenizer, "apply_chat_template"):
        return prompt
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def load_model_and_tokenizer(model_name: str, device: torch.device):
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=dtype,
    ).to(device).eval()
    return model, tokenizer


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device)
    model, tokenizer = load_model_and_tokenizer(args.model, device)
    mask_id = resolve_mask_token_id(tokenizer)
    prompt_text = build_prompt(tokenizer, args.prompt, args.apply_chat_template)
    input_ids = tokenizer.encode(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
    attention_mask = torch.ones_like(input_ids)

    print("DAPD smoke test")
    print(f"  model={args.model}")
    print(f"  device={device}")
    print(f"  seed={args.seed}")
    print(f"  gen_length={args.gen_length}")
    block_length = args.block_length if args.block_length > 0 else args.gen_length
    print(f"  block_length={block_length}")
    print(f"  tau={args.tau_min}->{args.tau_max}")
    algorithm = args.alg
    print(f"  alg={algorithm}")

    with torch.no_grad():
        generation_kwargs = dict(
            model=model,
            prompt=input_ids,
            attention_mask=attention_mask,
            gen_length=args.gen_length,
            mask_id=mask_id,
            tau_min=args.tau_min,
            tau_max=args.tau_max,
            layer_ratio=args.layer_ratio,
            alg=algorithm,
            verbose=args.verbose,
        )
        if 0 < args.block_length < args.gen_length:
            output_ids, stats = generate_dapd_with_blocks(
                **generation_kwargs,
                block_length=args.block_length,
            )
        else:
            output_ids, stats = generate_dapd(**generation_kwargs)

    generated_ids = output_ids[0, input_ids.shape[1] :]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    print("\nGenerated text:")
    print(generated_text)
    print("\nStats:")
    print(f"  steps={stats.get('total_steps')}")


if __name__ == "__main__":
    main()
