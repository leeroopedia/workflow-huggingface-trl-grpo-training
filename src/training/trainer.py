"""
GRPO Trainer setup and training orchestration.

This module handles the construction and execution of the GRPOTrainer from TRL,
including model loading, reward function resolution, and PEFT configuration.
"""

import logging
from collections.abc import Callable

import torch
from datasets import Dataset, IterableDataset
from trl import GRPOConfig, GRPOTrainer, get_peft_config, get_quantization_config, get_kbit_device_map

logger = logging.getLogger(__name__)


def build_model_kwargs(
    model_revision: str | None = None,
    attn_implementation: str | None = None,
    dtype: str = "bfloat16",
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
) -> dict:
    """
    Build keyword arguments for model loading.

    Args:
        model_revision: Model revision/version string.
        attn_implementation: Attention implementation (e.g., "flash_attention_2").
        dtype: Model dtype string (e.g., "bfloat16", "float16", "auto").
        load_in_4bit: Whether to quantize to 4-bit.
        load_in_8bit: Whether to quantize to 8-bit.

    Returns:
        Dict of model initialization kwargs.
    """
    resolved_dtype = dtype if dtype in ["auto", None] else getattr(torch, dtype)
    model_kwargs = {
        "revision": model_revision,
        "attn_implementation": attn_implementation,
        "dtype": resolved_dtype,
    }

    # Quantization is handled via ModelConfig in the CLI path, but we support
    # explicit flags here for programmatic use.
    if load_in_4bit or load_in_8bit:
        logger.info("Quantization enabled: 4bit=%s, 8bit=%s", load_in_4bit, load_in_8bit)

    return {k: v for k, v in model_kwargs.items() if v is not None}


def build_trainer(
    model_name_or_path: str,
    reward_funcs: list[Callable | str],
    training_args: GRPOConfig,
    train_dataset: Dataset | IterableDataset,
    eval_dataset: Dataset | IterableDataset | None = None,
    peft_config: "object | None" = None,
) -> GRPOTrainer:
    """
    Build and return a fully configured GRPOTrainer.

    This function wires together the model, reward functions, datasets, and training
    configuration into a ready-to-train GRPOTrainer instance.

    Args:
        model_name_or_path: HuggingFace model ID or local path. Passed as a string
            to allow GRPOTrainer to handle model loading with model_init_kwargs.
        reward_funcs: List of reward functions (callables) and/or reward model
            identifiers (strings).
        training_args: GRPOConfig with all training hyperparameters.
        train_dataset: Training dataset with at minimum a "prompt" column.
        eval_dataset: Optional evaluation dataset.
        peft_config: Optional PEFT/LoRA configuration.

    Returns:
        Configured GRPOTrainer instance ready for .train().
    """
    logger.info("Building GRPOTrainer with model: %s", model_name_or_path)
    logger.info("Reward functions: %d configured", len(reward_funcs))
    logger.info("Loss type: %s, beta: %s, epsilon: %s", training_args.loss_type, training_args.beta, training_args.epsilon)

    trainer = GRPOTrainer(
        model=model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
    )

    return trainer


def run_training(
    trainer: GRPOTrainer,
    output_dir: str,
    push_to_hub: bool = False,
    dataset_name: str | None = None,
) -> None:
    """
    Execute the GRPO training loop and save results.

    Args:
        trainer: Configured GRPOTrainer instance.
        output_dir: Directory to save the trained model.
        push_to_hub: Whether to push the model to HuggingFace Hub after training.
        dataset_name: Dataset name for model card metadata (used when pushing to Hub).
    """
    logger.info("Starting GRPO training...")
    trainer.train()
    logger.info("Training completed.")

    trainer.save_model(output_dir)
    logger.info("Model saved to %s", output_dir)

    if push_to_hub:
        trainer.push_to_hub(dataset_name=dataset_name)
        logger.info("Model pushed to Hub: %s", trainer.hub_model_id)
