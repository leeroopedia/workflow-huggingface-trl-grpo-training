"""
Length-based reward functions for GRPO training.

These reward functions penalize overly long completions, encouraging the model to
produce concise responses. Based on the DAPO paper (https://arxiv.org/abs/2503.14476).
"""

from collections.abc import Callable


def get_soft_overlong_punishment(
    max_completion_len: int,
    soft_punish_cache: int,
) -> Callable:
    """
    Factory for a reward function that penalizes overlong completions.

    Implements a soft length penalty from the DAPO paper (Eq. 13):
      - 0 if length <= max_completion_len - soft_punish_cache
      - Linear penalty from 0 to -1 in the transition window
      - -1 if length > max_completion_len

    Args:
        max_completion_len: Maximum acceptable completion length (L_max).
        soft_punish_cache: Size of the transition window (L_cache).

    Returns:
        A reward function that takes completion_ids and returns per-completion penalties.

    Example:
        >>> penalty_fn = get_soft_overlong_punishment(max_completion_len=100, soft_punish_cache=20)
        >>> penalty_fn([[1] * 70])   # Under threshold: no penalty
        [0.0]
        >>> penalty_fn([[1] * 90])   # In transition window: partial penalty
        [-0.5]
        >>> penalty_fn([[1] * 110])  # Over max: full penalty
        [-1.0]
    """

    def soft_overlong_punishment_reward(
        completion_ids: list[list[int]],
        **kwargs,
    ) -> list[float]:
        """Reward function that penalizes overlong completions."""
        rewards: list[float] = []
        for ids in completion_ids:
            completion_length = len(ids)
            if completion_length <= max_completion_len - soft_punish_cache:
                rewards.append(0.0)
            elif max_completion_len - soft_punish_cache < completion_length <= max_completion_len:
                rewards.append(
                    (max_completion_len - soft_punish_cache - completion_length) / soft_punish_cache
                )
            else:
                rewards.append(-1.0)
        return rewards

    return soft_overlong_punishment_reward
