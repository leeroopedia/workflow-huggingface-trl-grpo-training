"""
Reward functions for GRPO training.

Reward functions score model completions and drive the policy gradient updates.
Multiple reward functions can be combined; their scores are summed by the trainer.
"""

from src.rewards.accuracy import accuracy_reward, reasoning_accuracy_reward
from src.rewards.format import think_format_reward
from src.rewards.length import get_soft_overlong_punishment
from src.rewards.registry import REWARD_REGISTRY, get_reward_functions

__all__ = [
    "accuracy_reward",
    "reasoning_accuracy_reward",
    "think_format_reward",
    "get_soft_overlong_punishment",
    "REWARD_REGISTRY",
    "get_reward_functions",
]
