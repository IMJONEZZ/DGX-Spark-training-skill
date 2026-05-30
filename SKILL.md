---
name: dgx-spark-grpo-rlvr-training
description: "GRPO + RLVR training on NVIDIA DGX Spark with Unsloth — complete guide for setup, model selection, dataset prep, reward functions, and visualization."
version: 1.0.0
tags: [ml, training, grpo, rlvr, unsloth, dgx-spark, reinforcement-learning]
---

# DGX Spark GRPO/RLVR Training Guide

Complete reference for running RLVR (Reinforcement Learning with Verifiable Rewards) using GRPO on NVIDIA DGX Spark with Unsloth.

## Hardware: DGX Spark Specs
- **NVIDIA GB10 Grace Blackwell Superchip**
- 128GB unified LPDDR5X memory (CPU+GPU shared — NOT discrete VRAM)
- Up to 1 petaFLOP AI performance at FP4 precision, 31 TFLOPS FP32
- 256-bit memory bus, up to 273 GB/s bandwidth

Key: When user says "120GB VRAM", they mean the full 128GB unified memory minus system overhead.

## Setup Options

### CRITICAL: pixi.toml does NOT work on DGX Spark (ARM)
The pixi.toml approach fails because many PyPI packages (xformers, bitsandbytes, xgrammar) lack linux-aarch64 wheels. Use Docker instead.

### Option A: Official Unsloth DGX Spark Container (RECOMMENDED)

Do **NOT** use `nvcr.io/nvidia/pytorch:25.11-py3` directly. The official
Unsloth Spark image rebuilds Triton and xformers from source for
Blackwell sm_121, which is the difference between things working and
mysterious silent failures.

**Step 1:** Build the container (from Unsloth's canonical Dockerfile)
```bash
cd ~/Desktop/Unsloth_Demo
curl -fsSL https://raw.githubusercontent.com/unslothai/notebooks/main/Dockerfile_DGX_Spark \
  -o Dockerfile
docker build -t unsloth-spark -f Dockerfile .   # ~15-25 min
```

Key contents of that Dockerfile:
- Base: `nvcr.io/nvidia/pytorch:25.11-py3` (older than latest NGC tag — deliberate)
- Triton at commit `c5d671f91d90f40900027382f98b17a3e04045f6`, built with `pip install .`
- xformers v0.0.33, built with `TORCH_CUDA_ARCH_LIST="12.1"`
- `bitsandbytes==0.48.0`, `transformers==4.56.2`, `trl==0.22.2`, `unsloth`, `unsloth_zoo`

**Step 2:** Start the container with proper mounts
```bash
docker run -d --init --gpus all \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --network host --ipc=host \
  -v "$HOME/Desktop/Unsloth_Demo:/workspace/work" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -w /workspace/work \
  --name unsloth_spark \
  unsloth-spark sleep infinity
```

The `--init` flag uses `tini` as PID 1, which reaps zombies from `docker exec -d` orphans. Skip it and you'll accumulate `<defunct>` processes.

Mounting the HF cache to the host avoids redownloading multi-GB model weights every time the container is rebuilt.

**Step 3:** One required version bump for Qwen3.5/3.6

Qwen3.5/3.6 model architectures require `transformers>=5.2.0`. The official Spark Dockerfile pins 4.56.2 (older models work with that). Inside the container:
```bash
pip install --upgrade "transformers>=5.2.0" "trl>=0.22.2"
```

This is the single deviation from the blessed stack required to use any 3.5/3.6 family model. Triton and xformers (the Blackwell-critical source-builds) are untouched.

**Note:** The `unsloth/unsloth` Docker image does NOT have ARM support (only amd64). Always build from the official Unsloth Spark Dockerfile.

## GRPO/RLVR Core Concepts

**GRPO**: Group Relative Policy Optimization — DeepSeek's method.
- Removes value model from PPO (replaced with group statistics)
- Uses verifiable reward functions instead of trained reward model
- Requires at least 2 generations per prompt

**How it works:**
1. Sample G completions per prompt
2. Score each with a reward function
3. Z-score normalize: A_i = (r_i - mean(r)) / std(r)
4. Optimize policy to maximize advantage via KL penalty

**RLVR**: Reinforcement Learning with Verifiable Rewards — programmatically checkable rewards.

## Model Selection for DGX Spark

Memory Estimation (QLoRA 4-bit): Memory ≈ Model params (billions) × 2 GB

| Model | VRAM (QLoRA) | Speed | Behavior Change |
|-------|--------------|-------|-----------------|
| Qwen3.6-27B (dense) | ~18GB inference + training overhead = ~28-35GB total | Medium | Excellent |
| Qwen3.6-35B-A3B (MoE, 3B active) | ~23GB inference + training overhead = ~30-40GB total | Fast (MoE) | Very good |
| gpt-oss-20b | ~14GB (QLoRA) | Medium | Excellent |

**User preference: Qwen3.6 variants over older models** — they are more relevant to the user's audience.
The 27B dense model is recommended for GRPO because all params are active per token, giving consistent behavior change during RL training.

## Real DGX Spark Environment

The DGX Spark (NVIDIA GB10) uses:
- Python 3.11+ (via Docker container)
- TRL >= 0.26.1
- Unsloth >= 2025.2.x (or 2026.5.x)
- vLLM >= 0.19.1
- CUDA 13.0/13.1 (driver 580.142)
- Architecture: linux-aarch64 (ARM)

**Docker container:** nvcr.io/nvidia/pytorch:25.11-py3 or 26.01-py3

The pixi.toml at ~/Desktop/Unsloth_Demo/pixi.toml is NOT usable on DGX Spark due to missing ARM wheels for xformers, bitsandbytes, and xgrammar.

**Important**: Terminal commands may be blocked by user if they involve running arbitrary Python code or have security concerns. Instead of executing scripts directly, create the files and explain how to run them.

## Dataset Selection

**GSM8K** (openai/gsm8k): 7,473 training examples, verifiable math answers.
Alternatives: `trl-lib/DeepMath-103K`, `trl-lib/math_shepherd`

## Reward Functions Pattern
```python
def correctness_reward(prompts, completions, answer):
    return [2.0 if extracted == a else 0.0 ...]

def format_reward(completions):
    pattern = r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>"
    return [0.5 if re.match(pattern, r) else 0.0 ...]
```

## Training Code Pattern (Unsloth + TRL)

### CRITICAL: Custom Chat Template (The Most Important Fix)
By default Qwen3.x decides when to start "thinking" — and on hard problems it burns the entire token budget on extended thinking before reaching the answer tag, producing zero reward signal.

Replace `tokenizer.chat_template` with one that, when `add_generation_prompt=True`, emits `<start_working_out>` as the last thing in the rendered prompt. The model's first generated token is already inside the reasoning block — it structurally cannot drift.

Important: transformers 5.x normalizes message content to a list of dicts. The template must handle both string and list forms (use defensive `to_text` macro).

### CRITICAL: Custom Tag Scheme
Use `<start_working_out>…<end_working_out><SOLUTION>…</SOLUTION>` rather than `<reasoning>…</reasoning><answer>…</answer>`. Avoids collision with Qwen3's native tokens.

### CRITICAL: SFT Warmup (50 steps) Before GRPO
Without it, GRPO has to discover *both* format and correctness simultaneously and the early reward signal is dominated by noise. With it, the model learns the tag structure in <5 min, then GRPO can focus on correctness.

The SFT dataset is GSM8K reformatted to put the original chain-of-thought between `<start_working_out>…<end_working_out>` and the final number between `<SOLUTION>…</SOLUTION>`.

### CRITICAL: fast_inference=False on GB10
Unsloth hard-codes a `if "NVIDIA GB10" in device_name: fast_inference = False` guard in `loader.py`. vLLM rollouts are not viable on Spark for the Qwen3.5 family. HF `generate` rollouts work at ~30 s/step for 9B at 4-bit.

### Reward Functions with *Negative* Penalties

| function | reward |
|---|---|
| `match_format_exactly` | +3.0 / 0 |
| `match_format_approximately` | ±0.5 per tag (total ±1.5) |
| `check_answer` | +5.0 exact / +3.5 stripped / +2.0 within 10% / -2.5 wrong / -4.5 unparseable |
| `check_numbers` | +3.5 numeric match / -1.5 mismatch / -2.5 missing |

The negative rewards (missing tags, wrong numbers, unparseable solutions) are what push the model *away* from bad outputs — not just toward good ones. Without them training drifts.

### GRPOConfig Hyperparameters (verbatim from Unsloth Qwen3-4B notebook)

```python
from trl import GRPOConfig

config = GRPOConfig(
    learning_rate=5e-6,
    weight_decay=0.001,          # NOT 0.1!
    lr_scheduler_type="linear",
    warmup_ratio=0.1,
    optim="adamw_8bit",
    bf16=True,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    num_generations=4,
    lora_alpha = lora_rank * 2,   # *=2 speeds up training per Unsloth notebook
    max_completion_length = max_seq_length - 512,
    max_steps=100,                # ~30-60 min for staging; ~300+ for full training
    report_to=["tensorboard"],
    save_steps=50,
)
```

Key: Do NOT use `max_prompt_length` — it was removed in TRL 1.x. Completions are bounded by `max_seq_length - max_completion_length`.

### Complete Working Script

See `~/Desktop/Unsloth_Demo/qwen3_6_minimal_grpo.py` for the full working script (SFT warmup + GRPO with custom template, tags, and negative-penalty rewards).

The pattern:
```python
# Unsloth imports - must be first
from unsloth import FastLanguageModel, PatchFastRL
PatchFastRL("GRPO", FastLanguageModel)

import os
os.environ["UNSLOTH_VLLM_STANDBY"] = "1"

max_seq_length = 4096
lora_rank = 32

# CRITICAL: fast_inference=False on GB10!
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3.5-9B",   # or unsloth/Qwen3.6-27B
    max_seq_length=max_seq_length,
    load_in_4bit=True,
    fast_inference=False,               # MUST be False on DGX Spark GB10!
)

# CRITICAL: Custom chat template with <start_working_out> pre-prepended
tokenizer.chat_template = """..."""  # See qwen3_6_minimal_grpo.py

model = FastLanguageModel.get_peft_model(
    model,
    r=lora_rank,
    lora_alpha=lora_rank * 2,          # *=2 speeds up training
)

config = GRPOConfig(
    learning_rate=5e-6,
    weight_decay=0.001,
    lr_scheduler_type="linear",
    warmup_ratio=0.1,
    optim="adamw_8bit",
    bf16=True,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    num_generations=4,
    max_completion_length=max_seq_length - 512,
    max_steps=100,
    report_to=["tensorboard"],
    save_steps=50,
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[match_format_exactly, match_format_approximately, check_answer, check_numbers],
    args=config,
    train_dataset=dataset,
)
trainer.train()
```

## Key Differences from Llama 3.1-8B Setup
- Model: `unsloth/Qwen3.5-9B` or `unsloth/Qwen3.6-27B` (not meta-llama)
- fast_inference=False (vLLM not viable for Qwen3.x on GB10)
- Custom chat template with `<start_working_out>` pre-prepended
- Custom tag scheme: `<start_working_out>…<end_working_out><SOLUTION>…</SOLUTION>`
- SFT warmup (50 steps) before GRPO
- Reward functions with negative penalties
- weight_decay=0.001 (not 0.1)
- lora_alpha = lora_rank * 2

## Unsloth Standby Feature (Critical)
- Set `UNSLOTH_VLLM_STANDBY=1` before any unsloth import
- Shares vLLM memory between inference/training modes
- 1.2-1.7x longer context, 10% faster training

## References

- Unsloth RL Guide: https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide
- Unsloth DGX Spark Blog: https://unsloth.ai/docs/blog/fine-tuning-llms-with-nvidia-dgx-spark-and-unsloth
- TRL GRPO Trainer: https://huggingface.co/docs/trl/en/grpo_trainer
- HuggingFace Cookbook (Advanced GRPO): https://huggingface.co/learn/cookbook/en/trl_grpo_reasoning_advanced_reward
- PyTorch Blog (Llama 3.1 on DGX Spark): https://pytorch.org/blog/unlock-reasoning-in-llama-3-1-8b-via-full-fine-tuning-on-nvidia-dgx-spark/
- NVIDIA Playbooks: https://github.com/NVIDIA/dgx-spark-playbooks

## References Directory

- `references/dgx-spark-official-playbook.md` — Official NVIDIA DGX Spark Unsloth playbook (step-by-step Docker setup, install commands, validation script)
- `references/pixi-dgx-spark-notes.md` — Why pixi.toml fails on ARM and how to fix it
- `templates/qwen3_6_grpo_training.py` — Qwen3.6-27B GRPO training template
- Qwen3.6 Models: https://huggingface.co/Qwen/Qwen3.6-27B, https://huggingface.co/Qwen/Qwen3.6-35B-A3B

## Pitfalls / Dead Ends (don't retry these)

1. **`fast_inference=True` on GB10.** Unsloth force-disables it. Patching the guard works but vLLM 0.11 lacks model implementations for `Qwen3_5ForConditionalGeneration`. Leave at False.
2. **Building vLLM from source for sm_121.** Compiles fine but Qwen3.5 architecture isn't registered with vLLM. gpt-oss-20b under vLLM hits a FusedMoE-LoRA bug with MXFP4 weights.
3. **Default Qwen3 chat template + huge completion budget.** Model spends all tokens on extended thinking, never emits `</answer>`, `clipped_ratio=1`, zero correctness reward forever.
4. **`/no_think` with a small budget but without the custom template.** Defeats the structural fix and shortens completions without teaching the model the desired tag structure.
5. **Binary reward without negative penalties.** Format learns but correctness drifts.
6. **`max_prompt_length` in GRPOConfig.** Removed in TRL 1.x — use `max_seq_length - max_completion_length`.
7. **`<reasoning>`/`<answer>` as the tag scheme.** Qwen3 native tokens collide; reward extraction is flakier than custom tags.
8. **eval_strategy="steps" without eval_dataset** WILL HANG — use "no".
9. **pixi.toml on DGX Spark (ARM)** — many PyPI packages lack linux-aarch64 wheels. Always use Docker containers.
10. **unsloth/unsloth Docker image has NO ARM support** — only amd64. Use the official Unsloth Spark Dockerfile instead.

## Session-Specific Details

- Existing GRPO setup exists at ~/Desktop/Unsloth_Demo/ with Llama 3.1-8B scripts
- pixi environment uses TRL 0.14.0 (older) but may need updating for Qwen3.6 support
- Scripts created: qwen3_6_(27b)_grpo.py, qwen3_6_minimal_grpo.py, qwen3_6_baseline_test.py, qwen3_6_visualize_training.py
