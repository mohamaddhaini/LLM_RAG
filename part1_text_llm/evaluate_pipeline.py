#!/usr/bin/env python3
#!/usr/bin/env python3
# Minimal evaluation for decision quality using metrics JSONs and gold labels.

import argparse
import csv
import json
import os
import shlex
import subprocess
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Tuple


def load_labels(path: Path) -> Dict[str, str]:
    labels: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels[row["filename"].strip()] = row["verdict"].strip()
    return labels


def extract_verdict(payload: Dict) -> Tuple[str, Dict]:
    if "decision" in payload and isinstance(payload["decision"], dict):
        decision = payload["decision"]
    else:
        decision = payload
    verdict = decision.get("verdict")
    return verdict, decision


def iter_metrics(metrics_dir: Path) -> Iterable[Tuple[str, str, str]]:
    for fn in sorted(os.listdir(metrics_dir)):
        if fn.endswith(".json"):
            yield fn, str(metrics_dir / fn), fn


def iter_dataset(metrics_json: Path) -> Iterable[Tuple[str, str, str]]:
    with metrics_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data.get("samples", [])
    for idx, sample in enumerate(samples):
        name = str(sample.get("sample_name", f"sample_{idx:04d}"))
        yield name, str(metrics_json), name


def main():
    ap = argparse.ArgumentParser(description="Evaluate decision quality over metrics JSONs.")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--metrics_dir", help="Directory with per-sample metrics JSONs.")
    group.add_argument("--metrics_json", help="Single dataset JSON with all samples.")
    ap.add_argument("--labels_csv", required=True, help="CSV with columns filename (or sample_name), verdict.")
    ap.add_argument(
        "--decider_cmd",
        default="python model_decider.py {json} --model mistralai/Mistral-7B-Instruct-v0.3 --sample-name {sample_name}",
        help="Command template. Use placeholders {json}, {sample_name}, {sample_index}.",
    )
    args = ap.parse_args()

    labels = load_labels(Path(args.labels_csv))

    if args.metrics_dir:
        iterator = iter_metrics(Path(args.metrics_dir))
    else:
        iterator = iter_dataset(Path(args.metrics_json))

    classes = ["conforme", "non_conforme"]
    y_true, y_pred = [], []
    format_failures = 0

    for idx, (key, json_path, label_key) in enumerate(iterator):
        true = labels.get(label_key)
        if true is None:
            continue

        cmd = args.decider_cmd.format(
            json=shlex.quote(json_path),
            sample_name=shlex.quote(key),
            sample_index=idx,
        )
        try:
            out = subprocess.check_output(cmd, shell=True, text=True)
            payload = json.loads(out)
            verdict, decision_block = extract_verdict(payload)
            if verdict not in classes:
                raise ValueError("Missing verdict")
        except Exception:
            verdict = "non_conforme"
            format_failures += 1

        y_true.append(true)
        y_pred.append(verdict)

    cm = Counter(zip(y_true, y_pred))
    print("Confusion Matrix:")
    for actual in classes:
        row = [cm[(actual, predicted)] for predicted in classes]
        print(actual, row)

    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true) if y_true else 0.0
    print(f"Accuracy: {acc:.3f}")

    tp = cm[("non_conforme", "non_conforme")]
    fp = cm[("conforme", "non_conforme")]
    fn = cm[("non_conforme", "conforme")]
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    print(f"Non_conforme Precision: {prec:.3f}  Recall: {rec:.3f}")

    failure_rate = format_failures / len(y_true) if y_true else 0.0
    print(f"JSON formatting failure rate: {failure_rate:.3f} ({format_failures}/{len(y_true)})")


if __name__ == "__main__":
    main()
