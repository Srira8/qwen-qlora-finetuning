# Qwen2.5-1.5B QLoRA Fine-Tuning on CodeAlpaca

Fine-tuning [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) using **QLoRA** (4-bit quantized base model + LoRA adapters) on a free Google Colab T4 GPU, trained on the [CodeAlpaca-20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k) instruction dataset.

This is a QLoRA follow-up to an earlier [LoRA fine-tuning project](https://github.com/Srira8/qwen-lora-finetuning) on the same base model and dataset, for comparison between the two approaches.

## Setup

- **Base model:** Qwen/Qwen2.5-1.5B
- **Method:** QLoRA — 4-bit NF4 quantization (bitsandbytes) + LoRA adapters (PEFT)
- **Dataset:** CodeAlpaca-20k, 3,000-example subset (seed=42)
- **Hardware:** Google Colab, free-tier T4 GPU
- **Epochs:** 3
- **Effective batch size:** 16 (batch size 4 × gradient accumulation 4)
- **LoRA config:** r=16, alpha=32, dropout=0.05, target modules = q_proj, k_proj, v_proj, o_proj
- **Optimizer:** paged_adamw_8bit

## Results

| Metric | Value |
|---|---|
| Trainable parameters | 4,358,144 / 1,548,072,448 (0.28%) |
| Training loss (step 10 → final) | 0.929 → 0.144 |
| Training time | ~67 minutes |
| Epochs | 3 |

> **Note on loss comparison:** this run's loss is computed without masking padding tokens out of the labels, so it isn't directly comparable to the LoRA run's reported loss (0.887 → 0.722). The absolute numbers differ due to methodology, not because QLoRA converges to a lower loss than LoRA.

## Example output

Prompt:
```
### Instruction:
Write a Python function to check if a number is prime.

### Response:
```

Generated:
```python
def is_prime(n):
    if n < 2:
        return False
    for i in range(2, n):
        if n % i == 0:
            return False
    return True
```

## Why QLoRA

QLoRA loads the frozen base model in 4-bit precision, then trains small LoRA adapter matrices on top — combining LoRA's parameter efficiency with a much smaller memory footprint from quantization. This makes it possible to fine-tune larger models on the same free-tier GPU, or run comfortably with room to spare on smaller models like this one.

## Repo contents

- `QLoRA.ipynb` — full training notebook
- `qwen-qlora-adapter/` — saved LoRA adapter weights (not the full base model)

## Related

- [qwen-lora-finetuning](https://github.com/Srira8/qwen-lora-finetuning) — the original LoRA version of this experiment
