"""
Accuracy-based reward functions for GRPO training.

These reward functions check whether model completions match ground-truth solutions
using mathematical verification. They support LaTeX-formatted answers and handle
edge cases like unparseable gold solutions.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def _check_math_verify_available() -> bool:
    """Check if the math_verify package is available."""
    try:
        import math_verify  # noqa: F401
        return True
    except ImportError:
        return False


def accuracy_reward(
    completions: list[list[dict[str, str]]],
    solution: list[str],
    **kwargs,
) -> list[Optional[float]]:
    """
    Reward function that checks if the completion matches the ground truth.

    Uses math_verify to parse and compare LaTeX expressions. Returns 1.0 for correct
    answers, 0.0 for incorrect, and None if the gold solution is unparseable (skipping
    the example).

    Args:
        completions: List of completions. Each is a list of one message dict with a
            "content" key containing the completion text.
        solution: List of ground-truth solutions as raw text/LaTeX strings.
        **kwargs: Additional keyword arguments (unused, required for GRPOTrainer
            compatibility).

    Returns:
        List of reward scores: 1.0 (correct), 0.0 (incorrect), or None (skip).

    Example:
        >>> completions = [
        ...     [{"role": "assistant", "content": r"The answer is \\boxed{\\frac{1}{3}}"}],
        ...     [{"role": "assistant", "content": r"The answer is \\boxed{\\frac{1}{2}}"}],
        ... ]
        >>> solutions = [r"\\frac{1}{3}", r"\\frac{1}{3}"]
        >>> accuracy_reward(completions, solutions)
        [1.0, 0.0]
    """
    if not _check_math_verify_available():
        raise ImportError(
            "The `math-verify` and `latex2sympy2_extended` packages are required for "
            "accuracy_reward. Install them with: pip install math-verify latex2sympy2_extended"
        )

    from latex2sympy2_extended import NormalizationConfig
    from math_verify import LatexExtractionConfig, parse, verify

    contents = [completion[0]["content"] for completion in completions]
    rewards: list[Optional[float]] = []

    for content, sol in zip(contents, solution, strict=True):
        gold_parsed = parse(sol)
        if len(gold_parsed) != 0:
            answer_parsed = parse(
                content,
                extraction_config=[
                    LatexExtractionConfig(
                        normalization_config=NormalizationConfig(units=True),
                        boxed_match_priority=0,
                        try_extract_without_anchor=False,
                    )
                ],
                extraction_mode="first_match",
            )
            reward = float(verify(gold_parsed, answer_parsed))
        else:
            # Gold solution unparseable -- skip this example
            reward = None

        rewards.append(reward)

    return rewards


def reasoning_accuracy_reward(
    completions: list[list[dict[str, str]]],
    solution: list[str],
    reasoning_delimiters: Optional[list[str]] = None,
    **kwargs,
) -> list[Optional[float]]:
    """
    Reward function that strips reasoning content before checking answer correctness.

    Similar to accuracy_reward, but first removes everything before the reasoning
    delimiter (e.g., </think>). This ensures only the final answer is evaluated,
    not intermediate reasoning steps that may contain partial answers.

    Args:
        completions: List of completions. Each is a list of one message dict with a
            "content" key containing the completion text.
        solution: List of ground-truth solutions as raw text/LaTeX strings.
        reasoning_delimiters: List of strings marking the end of reasoning. The final
            answer is taken after the last occurrence of any delimiter.
            Defaults to ["</think>"].
        **kwargs: Additional keyword arguments (unused, required for GRPOTrainer
            compatibility).

    Returns:
        List of reward scores: 1.0 (correct), 0.0 (incorrect/incomplete reasoning),
        or None (skip if gold unparseable).

    Example:
        >>> completions = [
        ...     [{"content": "<think>reasoning</think> The answer is \\\\boxed{42}"}],
        ...     [{"content": "<think>reasoning without close tag \\\\boxed{42}"}],
        ... ]
        >>> solutions = ["42", "42"]
        >>> reasoning_accuracy_reward(completions, solutions)
        [1.0, 0.0]
    """
    if not _check_math_verify_available():
        raise ImportError(
            "The `math-verify` and `latex2sympy2_extended` packages are required for "
            "reasoning_accuracy_reward. Install them with: pip install math-verify latex2sympy2_extended"
        )

    from latex2sympy2_extended import NormalizationConfig
    from math_verify import LatexExtractionConfig, parse, verify

    if reasoning_delimiters is None:
        reasoning_delimiters = ["</think>"]

    rewards: list[Optional[float]] = []
    contents = [completion[0]["content"] for completion in completions]

    for content, sol in zip(contents, solution, strict=True):
        # Strip reasoning content
        is_reasoning_complete = False
        for delim in reasoning_delimiters:
            if delim in content:
                content = content.split(delim)[-1]
                is_reasoning_complete = True
                break

        if not is_reasoning_complete:
            # Penalize incomplete reasoning with 0 reward
            rewards.append(0.0)
            continue

        gold_parsed = parse(sol)
        if len(gold_parsed) != 0:
            answer_parsed = parse(
                content,
                extraction_config=[
                    LatexExtractionConfig(
                        boxed_match_priority=0,
                        normalization_config=NormalizationConfig(units=True),
                        try_extract_without_anchor=False,
                    )
                ],
                extraction_mode="first_match",
            )
            reward = float(verify(gold_parsed, answer_parsed))
        else:
            reward = None

        rewards.append(reward)

    return rewards
