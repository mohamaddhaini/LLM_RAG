#!/usr/bin/env python3
"""
QLoRA fine-tuning template for a local instruct model on SFT data (train.jsonl).

Usage:
  accelerate launch finetune_qlora.py --base_model mistralai/Mistral-7B-Instruct-v0.3 --train_file train.jsonl --out_dir lora_bowlqa

This script trains a model to map soil metrics directly to conformité decisions;
no rules retrieval is involved.
"""

import argparse
import warnings

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)

def format_example(ex):
    sys = ex.get("system", "")
    inst = ex.get("instruction", "")
    inp = ex.get("input", "")
    out = ex.get("output", "")
    prompt = f"System: {sys}\nInstruction: {inst}\nMetrics:\n{inp}\nAssistant:"
    return {"prompt": prompt, "target": out}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="mistralai/Mistral-7B-Instruct-v0.3")
    ap.add_argument("--train_file", default="train.jsonl")
    ap.add_argument("--out_dir", default="lora_bowlqa")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bsz", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=1024)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    tok.pad_token = tok.eos_token

    ds = load_dataset("json", data_files=args.train_file, split="train")
    ds = ds.map(format_example)

    pad_id = tok.pad_token_id

    def tok_fn(batch):
        input_batch = []
        attn_batch = []
        label_batch = []
        for prompt, target in zip(batch["prompt"], batch["target"]):
            prompt_ids = tok(
                prompt,
                add_special_tokens=False,
                truncation=True,
                max_length=args.max_len,
            )["input_ids"]

            full_text = prompt + target + tok.eos_token
            full_enc = tok(
                full_text,
                add_special_tokens=False,
                truncation=True,
                max_length=args.max_len,
            )
            input_ids = full_enc["input_ids"]
            attention_mask = full_enc["attention_mask"]

            prompt_enc = tok(
                prompt,
                add_special_tokens=False,
                truncation=True,
                max_length=args.max_len,
            )
            prompt_len = min(len(prompt_enc["input_ids"]), len(input_ids))

            labels = input_ids.copy()
            for i in range(prompt_len):
                labels[i] = -100

            if len(input_ids) < args.max_len:
                pad_len = args.max_len - len(input_ids)
                input_ids = input_ids + [pad_id] * pad_len
                attention_mask = attention_mask + [0] * pad_len
                labels = labels + [-100] * pad_len
            else:
                input_ids = input_ids[:args.max_len]
                attention_mask = attention_mask[:args.max_len]
                labels = labels[:args.max_len]

            input_batch.append(input_ids)
            attn_batch.append(attention_mask)
            label_batch.append(labels)

        return {
            "input_ids": input_batch,
            "attention_mask": attn_batch,
            "labels": label_batch,
        }

    ds = ds.map(tok_fn, batched=True, remove_columns=ds.column_names)

    try:
        import bitsandbytes  # noqa: F401
        use_4bit = True
    except ModuleNotFoundError:
        use_4bit = False
        warnings.warn("bitsandbytes not available; falling back to float16 full precision.")

    quant_cfg = None
    if use_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model_kwargs = {
        "device_map": "auto",
    }
    if quant_cfg is not None:
        model_kwargs["quantization_config"] = quant_cfg
    else:
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        **model_kwargs,
    )

    if quant_cfg is not None:
        model = prepare_model_for_kbit_training(model)
    else:
        model.requires_grad_(False)

    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj"]
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def collate_fn(features):
        input_ids = torch.tensor([f["input_ids"] for f in features], dtype=torch.long)
        attention_mask = torch.tensor([f["attention_mask"] for f in features], dtype=torch.long)
        labels = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    args_tr = TrainingArguments(
        output_dir=args.out_dir,
        per_device_train_batch_size=args.bsz,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        fp16=True,
        logging_steps=10,
        save_steps=200,
        save_total_limit=2,
        gradient_checkpointing=True,
        report_to=[],
    )
    trainer = Trainer(model=model, args=args_tr, train_dataset=ds, data_collator=collate_fn)
    trainer.train()
    trainer.save_model(args.out_dir)
    tok.save_pretrained(args.out_dir)

if __name__ == "__main__":
    main()
