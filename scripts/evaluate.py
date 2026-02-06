#!/usr/bin/env python3
"""
GRPO Evaluation Script

Evaluates a trained model by generating completions and scoring them with reward
functions. Useful for validating training results.

Usage:
    python scripts/evaluate.py \
        --model_name_or_path output/grpo-training \
        --dataset_name AI-MO/NuminaMath-TIR \
        --reward_funcs accuracy_reward \
        --num_samples 100
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.rewards.registry import REWARD_REGISTRY

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def generate_completions(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    device: str = "cuda",
) -> list[str]:
    """Generate completions for a list of prompts."""
    completions = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        # Decode only the new tokens
        new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
        completion = tokenizer.decode(new_tokens, skip_special_tokens=True)
        completions.append(completion)
    return completions


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="Path to the trained model or HuggingFace model ID.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        required=True,
        help="HuggingFace dataset name for evaluation prompts.",
    )
    parser.add_argument(
        "--dataset_config",
        type=str,
        default=None,
        help="Dataset configuration/subset name.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to evaluate on.",
    )
    parser.add_argument(
        "--reward_funcs",
        nargs="+",
        default=["accuracy_reward"],
        help="Reward functions to use for scoring.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of samples to evaluate.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Maximum number of new tokens to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for generation.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Path to save evaluation results as JSON.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        help="Model dtype.",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype) if args.dtype != "auto" else "auto"

    # Load model and tokenizer
    logger.info("Loading model: %s", args.model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=dtype,
        device_map=device,
    )
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load dataset
    logger.info("Loading dataset: %s (split=%s)", args.dataset_name, args.split)
    dataset = load_dataset(args.dataset_name, name=args.dataset_config, split=args.split)
    if args.num_samples < len(dataset):
        dataset = dataset.select(range(args.num_samples))

    # Resolve reward functions
    reward_fns = []
    for name in args.reward_funcs:
        if name in REWARD_REGISTRY:
            reward_fns.append((name, REWARD_REGISTRY[name]))
        else:
            raise ValueError(f"Unknown reward function: {name}. Available: {list(REWARD_REGISTRY.keys())}")

    # Prepare prompts
    if "prompt" in dataset.column_names:
        prompts = dataset["prompt"]
    elif "problem" in dataset.column_names:
        prompts = dataset["problem"]
    else:
        raise ValueError(f"Dataset must contain 'prompt' or 'problem' column. Found: {dataset.column_names}")

    # Convert prompts to strings if they are conversational format
    prompt_strings = []
    for p in prompts:
        if isinstance(p, list):
            # Conversational format -- apply chat template
            prompt_strings.append(tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True))
        else:
            prompt_strings.append(p)

    # Generate completions
    logger.info("Generating completions for %d samples...", len(prompt_strings))
    completions = generate_completions(
        model, tokenizer, prompt_strings,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        device=device,
    )

    # Score with reward functions
    results = {"num_samples": len(completions), "rewards": {}}

    for reward_name, reward_fn in reward_fns:
        # Wrap completions in the format expected by reward functions
        formatted_completions = [[{"role": "assistant", "content": c}] for c in completions]

        # Build kwargs from dataset columns
        kwargs = {}
        if "solution" in dataset.column_names:
            kwargs["solution"] = dataset["solution"]

        try:
            scores = reward_fn(formatted_completions, **kwargs)
            valid_scores = [s for s in scores if s is not None]
            results["rewards"][reward_name] = {
                "mean": sum(valid_scores) / len(valid_scores) if valid_scores else 0.0,
                "num_valid": len(valid_scores),
                "num_skipped": len(scores) - len(valid_scores),
            }
            logger.info(
                "Reward '%s': mean=%.4f (valid=%d, skipped=%d)",
                reward_name,
                results["rewards"][reward_name]["mean"],
                results["rewards"][reward_name]["num_valid"],
                results["rewards"][reward_name]["num_skipped"],
            )
        except Exception as e:
            logger.error("Error computing reward '%s': %s", reward_name, e)
            results["rewards"][reward_name] = {"error": str(e)}

    # Save results
    if args.output_file:
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("Results saved to %s", output_path)

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
