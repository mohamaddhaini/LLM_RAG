# Hugging Face Accelerate Setup

`accelerate` is Hugging Face’s lightweight launcher that takes care of
distributed/multi-device details (GPU selection, mixed precision, etc.)
so your training script can stay mostly framework-agnostic. You run
`accelerate config` once to describe your hardware, then use
`accelerate launch …` to execute the script with the right runtime flags.

## Quick configuration (single GPU)

Run:

```bash
accelerate config
```

Suggested answers for a single-GPU workstation:

1. **Compute environment** → `This machine`
2. **Distributed type** → `No distributed training`
3. **Run on CPU only?** → `No`
4. **Torch dynamo optimizations?** → `No`
5. **DeepSpeed?** → `No`
6. **GPU IDs** → `0` (or press enter for all GPUs)
7. **NUMA efficiency** → `No`
8. **Mixed precision** → `fp16` (use `bf16` if your GPU supports it, or `no` to disable)

The tool will write a YAML file under
`~/.cache/huggingface/accelerate/default_config.yaml`. Once saved, launch
training with:

```bash
accelerate launch finetune_qlora.py \
  --base_model mistralai/Mistral-7B-Instruct-v0.3 \
  --train_file out/train.jsonl \
  --out_dir lora_bowlqa
```

If you ever need to change devices or precision, re-run `accelerate config`
to update the stored defaults.
