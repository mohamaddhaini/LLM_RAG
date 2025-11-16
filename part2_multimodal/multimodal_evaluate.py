#!/usr/bin/env python3
"""
multimodal_evaluate.py
----------------------
Evaluate a multimodal decider (e.g., llava_decider.py) on a JSONL manifest created by
`prepare_rgb_dataset.py`.

Each manifest line should look like:
{
  "sample_name": "...",
  "image_path": ".../image.png",
  "metrics": {...},            # optional
  "label": "conforme"          # optional but required for accuracy
}
"""

import argparse
import json
import shlex
import subprocess
from collections import Counter
from pathlib import Path
from typing import Iterable, Tuple


def iter_manifest(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def extract_verdict(payload: dict) -> Tuple[str, dict]:
    if "decision" in payload and isinstance(payload["decision"], dict):
        decision = payload["decision"]
    else:
        decision = payload
    verdict = decision.get("verdict")
    return verdict, decision


def main():
    ap = argparse.ArgumentParser(description="Evaluate multimodal decisions over a manifest.")
    ap.add_argument("--manifest", required=True, type=Path, help="JSONL produced by prepare_rgb_dataset.py")
    ap.add_argument(
        "--decider_cmd",
        default="python part2_multimodal/llava_decider.py --image {image} --metrics '{metrics_json}'",
        help="Command template. Placeholders: {image}, {metrics_json}, {sample_name}",
    )
    args = ap.parse_args()

    classes = ["conforme", "non_conforme"]
    y_true, y_pred = [], []
    failures = 0

    for record in iter_manifest(args.manifest):
        label = record.get("label")
        if not label:
            continue

        metrics_json = json.dumps(record.get("metrics") or {}, ensure_ascii=False)
        cmd = args.decider_cmd.format(
            image=shlex.quote(record["image_path"]),
            metrics_json=shlex.quote(metrics_json),
            sample_name=shlex.quote(record.get("sample_name", "")),
        )
        try:
            out = subprocess.check_output(cmd, shell=True, text=True)
            payload = json.loads(out)
            verdict, _ = extract_verdict(payload)
            if verdict not in classes:
                raise ValueError("verdict missing")
        except Exception:
            verdict = "non_conforme"
            failures += 1

        y_true.append(label)
        y_pred.append(verdict)

    cm = Counter(zip(y_true, y_pred))
    print("Confusion Matrix:")
    for actual in classes:
        row = [cm[(actual, pred)] for pred in classes]
        print(actual, row)

    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true) if y_true else 0.0
    print(f"Accuracy: {acc:.3f}")

    tp = cm[("non_conforme", "non_conforme")]
    fp = cm[("conforme", "non_conforme")]
    fn = cm[("non_conforme", "conforme")]
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    print(f"Non_conforme Precision: {prec:.3f}  Recall: {rec:.3f}")
    print(f"Formatting/command failures: {failures}")


if __name__ == "__main__":
    main()
