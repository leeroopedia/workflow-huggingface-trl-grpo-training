#!/usr/bin/env python3
"""
Model Export Script

Exports a trained GRPO model or merges LoRA adapters into a base model for
deployment.

Usage:
    # Merge LoRA adapters and save
    python scripts/export_model.py \
        --model_name_or_path output/grpo-lora \
        --output_dir output/merged-model \
        --merge_lora

    # Push to HuggingFace Hub
    python scripts/export_model.py \
        --model_name_or_path output/grpo-training \
        --push_to_hub \
        --hub_model_id my-org/my-grpo-model
"""

import argparse
import logging

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="Path to the trained model.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save the exported model.",
    )
    parser.add_argument(
        "--merge_lora",
        action="store_true",
        help="Merge LoRA adapters into the base model before saving.",
    )
    parser.add_argument(
        "--push_to_hub",
        action="store_true",
        help="Push the model to HuggingFace Hub.",
    )
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="HuggingFace Hub model ID for pushing (e.g., 'user/model-name').",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        help="Model dtype for saving.",
    )
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype) if args.dtype != "auto" else "auto"

    if args.merge_lora:
        logger.info("Loading PEFT model and merging LoRA adapters...")
        try:
            from peft import AutoPeftModelForCausalLM
        except ImportError:
            raise ImportError("The `peft` package is required for LoRA merging. Install with: pip install peft")

        model = AutoPeftModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            torch_dtype=dtype,
            device_map="auto",
        )
        model = model.merge_and_unload()
        logger.info("LoRA adapters merged successfully.")
    else:
        from transformers import AutoModelForCausalLM
        logger.info("Loading model from %s", args.model_name_or_path)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            torch_dtype=dtype,
            device_map="auto",
        )

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)

    if args.output_dir:
        logger.info("Saving model to %s", args.output_dir)
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        logger.info("Model saved successfully.")

    if args.push_to_hub:
        hub_id = args.hub_model_id or args.model_name_or_path.rstrip("/").split("/")[-1]
        logger.info("Pushing model to Hub as %s", hub_id)
        model.push_to_hub(hub_id)
        tokenizer.push_to_hub(hub_id)
        logger.info("Model pushed to Hub: https://huggingface.co/%s", hub_id)

    logger.info("Export complete.")


if __name__ == "__main__":
    main()
