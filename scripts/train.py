#!/usr/bin/env python3
"""
GRPO Training Script

Main entry point for Group Relative Policy Optimization (GRPO) training using
HuggingFace TRL. Supports YAML config files and CLI argument overrides.

Usage:
    # Using a config file
    python scripts/train.py --config config/default.yaml

    # Using CLI arguments directly
    python scripts/train.py \
        --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
        --dataset_name AI-MO/NuminaMath-TIR \
        --reward_funcs accuracy_reward think_format_reward \
        --output_dir output/grpo-training

    # With LoRA
    python scripts/train.py --config config/experiments/lora_efficient.yaml

    # With vLLM for faster generation
    python scripts/train.py --config config/default.yaml --use_vllm --vllm_mode colocate

    # Multi-GPU with accelerate
    accelerate launch --num_processes 4 scripts/train.py --config config/default.yaml

    # With DeepSpeed ZeRO-3
    accelerate launch --config_file deepspeed_zero3.yaml scripts/train.py --config config/default.yaml
"""

import importlib
import logging
import os
import sys
from dataclasses import dataclass, field

import torch
from accelerate import logging as accel_logging
from datasets import load_dataset

from trl import (
    DatasetMixtureConfig,
    GRPOConfig,
    GRPOTrainer,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_dataset,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)

# Add project root to path for custom reward imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.rewards.registry import REWARD_REGISTRY

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = accel_logging.get_logger(__name__)


@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Extends the base ScriptArguments with GRPO-specific options for reward model
    selection and reward function configuration.

    Args:
        reward_model_name_or_path: HuggingFace reward model ID or local path.
        reward_funcs: List of reward function names. Built-in options:
            - "accuracy_reward": Math answer correctness checking
            - "reasoning_accuracy_reward": Answer checking with reasoning extraction
            - "think_format_reward": <think></think> tag format verification
            - "get_soft_overlong_punishment": Length penalty (L_max=1280, L_cache=256)
            - Any dotted import path (e.g., "my_lib.rewards.custom_reward")
    """

    reward_model_name_or_path: str | None = field(
        default=None,
        metadata={
            "help": "Reward model ID on HuggingFace Hub or local path to model weights."
        },
    )
    reward_funcs: list[str] | None = field(
        default=None,
        metadata={
            "help": "Reward functions to use. Options: accuracy_reward, reasoning_accuracy_reward, "
            "think_format_reward, get_soft_overlong_punishment, or any dotted import path."
        },
    )


def main(
    script_args: GRPOScriptArguments,
    training_args: GRPOConfig,
    model_args: ModelConfig,
    dataset_args: DatasetMixtureConfig,
) -> None:
    """Run GRPO training with the provided configuration."""

    # ===== Step 2: Resolve reward functions =====
    reward_funcs = []
    if script_args.reward_model_name_or_path:
        reward_funcs.append(script_args.reward_model_name_or_path)

    if script_args.reward_funcs:
        for func_name in script_args.reward_funcs:
            if func_name in REWARD_REGISTRY:
                reward_funcs.append(REWARD_REGISTRY[func_name])
            elif "." in func_name:
                module_path, attr_name = func_name.rsplit(".", 1)
                sys.path.insert(0, os.getcwd())
                module = importlib.import_module(module_path)
                reward_func = getattr(module, attr_name)
                reward_funcs.append(reward_func)
            else:
                raise ValueError(
                    f"Could not load reward function '{func_name}'. Expected one of "
                    f"{list(REWARD_REGISTRY.keys())} or a valid import path."
                )

    if not reward_funcs:
        raise ValueError(
            "No reward functions specified. Use --reward_funcs and/or "
            "--reward_model_name_or_path to configure reward signals."
        )

    logger.info(f"Using {len(reward_funcs)} reward function(s)")

    # ===== Step 3: Prepare model kwargs =====
    dtype = model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)

    model_kwargs = dict(
        revision=model_args.model_revision,
        attn_implementation=model_args.attn_implementation,
        dtype=dtype,
    )
    quantization_config = get_quantization_config(model_args)

    if quantization_config is not None:
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    training_args.model_init_kwargs = model_kwargs

    # ===== Step 4: Load dataset =====
    if dataset_args.datasets and script_args.dataset_name:
        logger.warning(
            "Both `datasets` and `dataset_name` are provided. Using `datasets`."
        )
        dataset = get_dataset(dataset_args)
    elif dataset_args.datasets and not script_args.dataset_name:
        dataset = get_dataset(dataset_args)
    elif not dataset_args.datasets and script_args.dataset_name:
        dataset = load_dataset(
            script_args.dataset_name,
            name=script_args.dataset_config,
            streaming=script_args.dataset_streaming,
        )
    else:
        raise ValueError("Either `datasets` or `dataset_name` must be provided.")

    # ===== Step 5: Initialize trainer =====
    trainer = GRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=(
            dataset[script_args.dataset_test_split]
            if training_args.eval_strategy != "no"
            else None
        ),
        peft_config=get_peft_config(model_args),
    )

    # ===== Step 6: Train =====
    trainer.train()
    trainer.accelerator.print("Training completed.")

    # ===== Step 7: Save and distribute =====
    trainer.save_model(training_args.output_dir)
    trainer.accelerator.print(f"Model saved to {training_args.output_dir}.")

    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)
        trainer.accelerator.print(
            f"Model pushed to Hub: https://huggingface.co/{trainer.hub_model_id}"
        )


if __name__ == "__main__":
    parser = TrlParser(
        (GRPOScriptArguments, GRPOConfig, ModelConfig, DatasetMixtureConfig)
    )
    script_args, training_args, model_args, dataset_args, _ = (
        parser.parse_args_and_config(return_remaining_strings=True)
    )
    main(script_args, training_args, model_args, dataset_args)
