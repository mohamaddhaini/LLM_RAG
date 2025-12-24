#!/usr/bin/env python3
"""retrain_active.py
Utility to merge newly annotated samples into labels and kick off training (QLoRA) automatically.

Workflow:
 - Optionally append a JSONL of human annotations to the labels CSV (uses label_dataset.append_annotations())
 - Run generate_training_pairs.py to produce a training JSONL
 - Launch `accelerate launch finetune_qlora.py` with configurable args
"""
import argparse
import subprocess
import shlex
from pathlib import Path
from typing import Optional

from part1_text_llm import label_dataset


def run_cmd(cmd: str):
    print("Running:", cmd)
    res = subprocess.run(shlex.split(cmd), check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}")


def main():
    ap = argparse.ArgumentParser(description="Merge new labels and retrain with QLoRA")
    ap.add_argument("--metrics_json", required=True)
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--new_annotations", default=None, help="JSONL of new human annotations to append")
    ap.add_argument("--logs_dir", default="../logs", help="Directory to write logs (used by append)")
    ap.add_argument("--out_train_jsonl", default="out/train.jsonl")
    ap.add_argument("--finetune_args", default='--base_model mistralai/Mistral-7B-Instruct-v0.3 --out_dir lora_bowlqa --lr 2e-4 --epochs 3 --bsz 2 --max_len 1024',
                    help="Arguments forwarded to accelerate launch finetune_qlora.py (as a single string)")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    labels_csv = Path(args.labels_csv)

    if args.new_annotations:
        # append annotations and log
        label_dataset.append_annotations(Path(args.new_annotations), labels_csv, Path(args.logs_dir))
        print(f"Appended new annotations from {args.new_annotations} to {labels_csv}")

    # Generate training pairs
    gen_cmd = f"python generate_training_pairs.py --metrics_json {args.metrics_json} --labels_csv {labels_csv} --out_jsonl {args.out_train_jsonl}"
    if args.dry_run:
        print("DRY RUN:", gen_cmd)
    else:
        run_cmd(gen_cmd)

    # Launch finetuning with accelerate
    fin_cmd = f"accelerate launch finetune_qlora.py {args.finetune_args} --train_file {args.out_train_jsonl}"
    if args.dry_run:
        print("DRY RUN:", fin_cmd)
    else:
        run_cmd(fin_cmd)


if __name__ == "__main__":
    main()
