"""
Reward function registry for GRPO training.

Provides a central registry of built-in reward functions and utilities for loading
custom reward functions by dotted import path.
"""

import importlib
import logging
import os
import sys
from collections.abc import Callable

from src.rewards.accuracy import accuracy_reward, reasoning_accuracy_reward
from src.rewards.format import think_format_reward
from src.rewards.length import get_soft_overlong_punishment

logger = logging.getLogger(__name__)


REWARD_REGISTRY: dict[str, Callable] = {
    "accuracy_reward": accuracy_reward,
    "reasoning_accuracy_reward": reasoning_accuracy_reward,
    "think_format_reward": think_format_reward,
    "get_soft_overlong_punishment": get_soft_overlong_punishment(
        max_completion_len=1280, soft_punish_cache=256
    ),
}


def get_reward_functions(
    reward_func_names: list[str] | None = None,
    reward_model_name_or_path: str | None = None,
) -> list[Callable | str]:
    """
    Resolve reward function names to callable objects or model identifiers.

    Supports three types of reward sources:
      1. Built-in functions: names registered in REWARD_REGISTRY
      2. Custom functions: dotted import paths (e.g., 'my_module.rewards.custom_fn')
      3. Reward models: HuggingFace model IDs passed as strings

    Args:
        reward_func_names: List of reward function names or import paths.
        reward_model_name_or_path: HuggingFace reward model identifier or local path.

    Returns:
        List of reward functions (callables) and/or reward model identifiers (strings).

    Raises:
        ValueError: If a reward function name cannot be resolved.

    Example:
        >>> fns = get_reward_functions(["accuracy_reward", "think_format_reward"])
        >>> len(fns)
        2
    """
    reward_funcs: list[Callable | str] = []

    if reward_model_name_or_path:
        reward_funcs.append(reward_model_name_or_path)

    if reward_func_names:
        for func_name in reward_func_names:
            if func_name in REWARD_REGISTRY:
                reward_funcs.append(REWARD_REGISTRY[func_name])
            elif "." in func_name:
                # Attempt dynamic import of custom reward function
                module_path, attr_name = func_name.rsplit(".", 1)
                sys.path.insert(0, os.getcwd())
                try:
                    module = importlib.import_module(module_path)
                    reward_func = getattr(module, attr_name)
                    reward_funcs.append(reward_func)
                    logger.info("Loaded custom reward function: %s", func_name)
                except (ImportError, AttributeError) as e:
                    raise ValueError(
                        f"Could not import reward function '{func_name}': {e}"
                    ) from e
            else:
                raise ValueError(
                    f"Unknown reward function '{func_name}'. "
                    f"Available built-in functions: {list(REWARD_REGISTRY.keys())}. "
                    f"For custom functions, use a dotted import path (e.g., 'my_module.my_reward')."
                )

    return reward_funcs
