"""
Format-checking reward functions for GRPO training.

These reward functions verify that model completions follow expected structural
formats, such as wrapping reasoning in <think></think> tags.
"""

import re


def think_format_reward(
    completions: list[list[dict[str, str]]],
    **kwargs,
) -> list[float]:
    """
    Reward function that checks if reasoning is enclosed in <think></think> tags.

    Returns 1.0 if the completion starts with <think>, contains reasoning, closes with
    </think>, and has content after the closing tag. Returns 0.0 otherwise.

    Args:
        completions: List of completions. Each is a list of one message dict with a
            "content" key containing the completion text.
        **kwargs: Additional keyword arguments (unused, required for GRPOTrainer
            compatibility).

    Returns:
        List of float rewards: 1.0 if format is correct, 0.0 otherwise.

    Example:
        >>> completions = [
        ...     [{"content": "<think>\\nReasoning here.\\n</think>\\nFinal answer."}],
        ...     [{"content": "<think>\\nNo closing tag here."}],
        ... ]
        >>> think_format_reward(completions)
        [1.0, 0.0]
    """
    pattern = r"^<think>(?!.*<think>)(.*?)</think>.*$"
    completion_contents = [completion[0]["content"] for completion in completions]
    matches = [
        re.match(pattern, content, re.DOTALL | re.MULTILINE)
        for content in completion_contents
    ]
    return [1.0 if match else 0.0 for match in matches]
