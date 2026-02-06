# GRPO Training with HuggingFace TRL

> Train language models using Group Relative Policy Optimization (GRPO) -- an online reinforcement learning method that uses reward functions to improve model reasoning and task performance.

## Overview

### What is this?

This workflow trains language models with reinforcement learning using the GRPO algorithm. Instead of learning from static preference data (like DPO), GRPO generates multiple responses per prompt, scores them with reward functions, and updates the model to favor higher-scoring responses. It is an end-to-end pipeline built on [HuggingFace TRL](https://github.com/huggingface/trl).

### Why use this?

Standard fine-tuning requires labeled training data (prompt-response pairs). GRPO only requires prompts and a way to score responses programmatically. This is valuable when:

- You can define a correctness function but cannot easily create training data (e.g., math problems where you can verify answers)
- You want the model to develop its own reasoning strategies rather than imitating a fixed dataset
- You need to optimize for multiple objectives simultaneously (correctness, format, conciseness)

### When to use this?

Use GRPO when you have a pretrained or SFT-tuned model and want to improve its performance on tasks where reward functions can be defined. This is the recommended online RL method in TRL.

**Example use cases:**
- Improving mathematical reasoning (checking answer correctness with `math_verify`)
- Training models to follow structured output formats (e.g., `<think></think>` reasoning tags)
- Optimizing code generation models (using test suite pass rates as reward)
- Any task where you can write a function that scores model outputs

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with at least 16GB VRAM (24GB+ recommended)
- For multi-GPU setups: `accelerate` configured

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-trl-grpo-training.git
cd workflow-huggingface-trl-grpo-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train with default configuration (Qwen2.5-1.5B on NuminaMath)
python scripts/train.py --config config/default.yaml

# Override specific parameters
python scripts/train.py --config config/default.yaml \
    --learning_rate 5e-7 \
    --num_generations 16

# Train with LoRA for memory efficiency
python scripts/train.py --config config/experiments/lora_efficient.yaml

# Math reasoning with multiple reward functions
python scripts/train.py --config config/experiments/math_reasoning.yaml
```

---

## Project Structure

```
workflow-huggingface-trl-grpo-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                    # Default training configuration
│   └── experiments/
│       ├── math_reasoning.yaml         # Math reasoning with extended rewards
│       └── lora_efficient.yaml         # Memory-efficient LoRA training
├── src/
│   ├── __init__.py
│   ├── rewards/                        # Reward functions
│   │   ├── __init__.py
│   │   ├── accuracy.py                 # Math accuracy verification
│   │   ├── format.py                   # Structural format checking
│   │   ├── length.py                   # Length penalty functions
│   │   └── registry.py                 # Central reward function registry
│   ├── data/                           # Dataset loading
│   │   ├── __init__.py
│   │   └── dataset.py                  # Prompt dataset utilities
│   ├── training/                       # Training orchestration
│   │   ├── __init__.py
│   │   └── trainer.py                  # GRPOTrainer setup
│   └── utils/                          # Shared utilities
│       ├── __init__.py
│       └── config.py                   # YAML config loading
├── scripts/
│   ├── train.py                        # Main training entry point
│   ├── evaluate.py                     # Evaluation script
│   └── export_model.py                 # Model export / LoRA merge
└── tests/
    ├── __init__.py
    └── test_rewards.py                 # Reward function unit tests
```

**Why this structure?** The repository separates concerns by responsibility: reward functions are isolated in `src/rewards/` (the core differentiator of GRPO), data loading in `src/data/`, and training orchestration in `src/training/`. The `scripts/` directory provides clear entry points for the three main operations: training, evaluation, and model export. Config files are separated into defaults and experiment-specific overrides.

---

## Configuration

All training parameters can be set via YAML config files, CLI arguments, or both (CLI overrides config).

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_name_or_path` | HuggingFace model ID or local path | `Qwen/Qwen2.5-1.5B-Instruct` |
| `dataset_name` | HuggingFace dataset name | `AI-MO/NuminaMath-TIR` |
| `reward_funcs` | List of reward function names | `[accuracy_reward, think_format_reward]` |
| `num_generations` | Completions generated per prompt | `8` |
| `max_completion_length` | Maximum generated token count | `256` |
| `temperature` | Sampling temperature | `1.0` |
| `learning_rate` | AdamW learning rate | `1e-6` |
| `loss_type` | Loss formulation (`grpo`, `dapo`, `dr_grpo`, `bnpo`, `cispo`, `sapo`) | `dapo` |
| `beta` | KL penalty coefficient (0 = no ref model) | `0.0` |
| `epsilon` | Clipping epsilon for policy updates | `0.2` |
| `num_iterations` | Gradient steps per generation batch | `1` |
| `scale_rewards` | Reward scaling strategy (`group`, `batch`, `none`) | `group` |
| `use_vllm` | Use vLLM for fast generation | `false` |
| `use_peft` | Enable LoRA/PEFT training | `false` |

### Built-in Reward Functions

| Function | Description |
|----------|-------------|
| `accuracy_reward` | Checks if the completion's answer matches ground truth using LaTeX math verification |
| `reasoning_accuracy_reward` | Like `accuracy_reward` but strips `<think>` blocks before checking the final answer |
| `think_format_reward` | Returns 1.0 if the completion uses proper `<think>...</think>` format, 0.0 otherwise |
| `get_soft_overlong_punishment` | Smooth length penalty: 0 below threshold, linear ramp to -1 at max length |

### Custom Reward Functions

Write a Python function with this signature and pass its dotted import path:

```python
# my_rewards.py
def custom_reward(completions: list[list[dict[str, str]]], **kwargs) -> list[float]:
    """Each completion is [{"role": "assistant", "content": "..."}]."""
    return [1.0 if "correct" in c[0]["content"] else 0.0 for c in completions]
```

```bash
python scripts/train.py --config config/default.yaml \
    --reward_funcs my_rewards.custom_reward
```

---

## Detailed Usage

### Step-by-Step Guide

1. **Choose a base model**: Start with an instruction-tuned model (e.g., `Qwen/Qwen2.5-1.5B-Instruct`).

2. **Prepare your dataset**: The dataset needs a `prompt` column. Additional columns (like `solution`) are passed to reward functions automatically.

3. **Select reward functions**: Pick from built-in options or write your own. Multiple reward functions are summed.

4. **Configure training**: Adjust `num_generations`, `max_completion_length`, and `learning_rate` for your task.

5. **Run training**:
   ```bash
   python scripts/train.py --config config/default.yaml
   ```

6. **Evaluate**:
   ```bash
   python scripts/evaluate.py \
       --model_name_or_path output/grpo-training \
       --dataset_name AI-MO/NuminaMath-TIR \
       --reward_funcs accuracy_reward \
       --num_samples 200
   ```

7. **Export** (merge LoRA if applicable):
   ```bash
   python scripts/export_model.py \
       --model_name_or_path output/grpo-lora \
       --output_dir output/merged-model \
       --merge_lora
   ```

### Multi-GPU Training

```bash
# With accelerate
accelerate launch --num_processes 4 scripts/train.py --config config/default.yaml

# With DeepSpeed ZeRO-3
accelerate launch --config_file deepspeed_zero3.yaml scripts/train.py --config config/default.yaml
```

### vLLM Acceleration

For faster generation, enable vLLM in colocate or server mode:

```bash
# Colocate mode (vLLM shares GPU with training)
python scripts/train.py --config config/default.yaml \
    --use_vllm --vllm_mode colocate

# Server mode (separate vLLM server)
trl vllm-serve --model Qwen/Qwen2.5-1.5B-Instruct  # Terminal 1
python scripts/train.py --config config/default.yaml \
    --use_vllm --vllm_mode server                    # Terminal 2
```

### Monitoring Training

Key metrics to watch:
- `reward/mean`: Average reward across completions (should increase)
- `loss/policy_gradient`: Policy gradient loss
- `kl`: KL divergence from reference model (if `beta > 0`)
- `completion_length/mean`: Average completion length

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Adding Custom Reward Functions

1. Create a new file in `src/rewards/`
2. Implement the reward function following the signature convention
3. Register it in `src/rewards/registry.py`

---

## References

- [TRL Library - GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer)
- [DeepSeekMath: GRPO Paper](https://arxiv.org/abs/2402.03300)
- [DAPO Paper](https://arxiv.org/abs/2503.14476)
- [HuggingFace TRL Repository](https://github.com/huggingface/trl)
- [DeepSeek-R1 Technical Report](https://arxiv.org/abs/2501.12948)

---

## License

This project is licensed under the Apache License 2.0. See the [TRL repository](https://github.com/huggingface/trl) for the original implementation license.
