"""
GRPO Training Workflow
======================

End-to-end Group Relative Policy Optimization (GRPO) training for language models
using HuggingFace TRL.
"""

from src.rewards.accuracy import accuracy_reward, reasoning_accuracy_reward
from src.rewards.format import think_format_reward
from src.rewards.length import get_soft_overlong_punishment
from src.rewards.registry import get_reward_functions

__all__ = [
    "accuracy_reward",
    "reasoning_accuracy_reward",
    "think_format_reward",
    "get_soft_overlong_punishment",
    "get_reward_functions",
]
