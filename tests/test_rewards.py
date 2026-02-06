"""
Tests for reward functions.

These tests verify the correctness of built-in reward functions without requiring
GPU resources or model loading.
"""

import pytest

from src.rewards.format import think_format_reward
from src.rewards.length import get_soft_overlong_punishment


class TestThinkFormatReward:
    """Tests for the think_format_reward function."""

    def test_correct_format(self):
        completions = [
            [{"content": "<think>\nReasoning here.\n</think>\nFinal answer."}]
        ]
        rewards = think_format_reward(completions)
        assert rewards == [1.0]

    def test_missing_closing_tag(self):
        completions = [
            [{"content": "<think>\nReasoning without closing tag."}]
        ]
        rewards = think_format_reward(completions)
        assert rewards == [0.0]

    def test_missing_opening_tag(self):
        completions = [
            [{"content": "No opening tag.\n</think>\nAnswer."}]
        ]
        rewards = think_format_reward(completions)
        assert rewards == [0.0]

    def test_nested_think_tags(self):
        completions = [
            [{"content": "<think><think>nested</think>\nAnswer."}]
        ]
        rewards = think_format_reward(completions)
        assert rewards == [0.0]

    def test_multiple_completions(self):
        completions = [
            [{"content": "<think>\nGood reasoning.\n</think>\nGood answer."}],
            [{"content": "No tags at all."}],
            [{"content": "<think>\nAnother good one.\n</think>\nAnother answer."}],
        ]
        rewards = think_format_reward(completions)
        assert rewards == [1.0, 0.0, 1.0]


class TestSoftOverlongPunishment:
    """Tests for the get_soft_overlong_punishment function."""

    def test_under_threshold_no_penalty(self):
        penalty_fn = get_soft_overlong_punishment(max_completion_len=100, soft_punish_cache=20)
        rewards = penalty_fn([[1] * 70])
        assert rewards == [0.0]

    def test_at_threshold_no_penalty(self):
        penalty_fn = get_soft_overlong_punishment(max_completion_len=100, soft_punish_cache=20)
        rewards = penalty_fn([[1] * 80])
        assert rewards == [0.0]

    def test_in_transition_window(self):
        penalty_fn = get_soft_overlong_punishment(max_completion_len=100, soft_punish_cache=20)
        rewards = penalty_fn([[1] * 90])
        assert rewards == [-0.5]

    def test_over_max_full_penalty(self):
        penalty_fn = get_soft_overlong_punishment(max_completion_len=100, soft_punish_cache=20)
        rewards = penalty_fn([[1] * 110])
        assert rewards == [-1.0]

    def test_exactly_at_max(self):
        penalty_fn = get_soft_overlong_punishment(max_completion_len=100, soft_punish_cache=20)
        rewards = penalty_fn([[1] * 100])
        assert rewards == [-1.0]

    def test_multiple_completions(self):
        penalty_fn = get_soft_overlong_punishment(max_completion_len=100, soft_punish_cache=20)
        rewards = penalty_fn([
            [1] * 50,   # Under threshold
            [1] * 90,   # In transition
            [1] * 110,  # Over max
        ])
        assert rewards == [0.0, -0.5, -1.0]
