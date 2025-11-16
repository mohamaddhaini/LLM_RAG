#!/usr/bin/env python3
"""
Create SFT training pairs for QLoRA from metrics JSONs + label CSV.

This variant is rule/RAG free: the model learns a direct mapping from metrics to
verdict JSONs.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

SYSTEM = "You are a lab QA assistant. Decide conformité from metrics only. Output strict JSON."
INSTRUCTION = 'Given the metrics, return JSON: {"verdict":..., "reasons":[], "confidence":0..1}'


def parse_reasons_cell(cell: Optional[str]) -> Optional[List[str]]:
    if not cell:
        return None
    cell = cell.strip()
    if not cell:
        return None
    if cell.startswith("["):
        try:
            parsed = json.loads(cell)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            pass
    return [piece.strip() for piece in cell.split(";") if piece.strip()]


def synthesize_reasons(metrics: Dict[str, float],
                       coverage_thr: float,
                       rim_thr: float,
                       component_thr: int) -> List[str]:
    reasons: List[str] = []
    coverage = metrics.get("coverage_pct", 0.0)
    rim = metrics.get("rim_band_pct", 0.0)
    components = metrics.get("components_count", 0)
    largest = metrics.get("largest_component_pct", 0.0)
    edge_contact = metrics.get("edge_contact_ratio", 0.0)

    if coverage < coverage_thr:
        reasons.append("low coverage")
    if rim < rim_thr or edge_contact < rim_thr:
        reasons.append("insufficient rim contact")
    if components > component_thr:
        reasons.append("fragmented")
    if largest < 0.7:
        reasons.append("weak compactness")
    if not reasons:
        reasons.append("metrics within expected range")
    return reasons


def heuristic_confidence(metrics: Dict[str, float],
                         verdict: str,
                         coverage_thr: float,
                         rim_thr: float,
                         component_thr: int,
                         hi: float,
                         lo: float) -> float:
    coverage = metrics.get("coverage_pct", 0.0)
    rim = metrics.get("rim_band_pct", 0.0)
    components = metrics.get("components_count", 0)
    compact = metrics.get("largest_component_pct", 0.0)

    above = (coverage >= coverage_thr, rim >= rim_thr, edge >= rim_thr, components <= component_thr, compact >= 0.65)
    below = (coverage < coverage_thr, rim < rim_thr, edge < rim_thr, components > component_thr, compact < 0.6)

    if verdict == "conforme":
        return hi if sum(above) >= 4 else lo
    return hi if sum(below) >= 3 else lo


def load_labels(path: str) -> Dict[str, Dict[str, str]]:
    labels: Dict[str, Dict[str, str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = row["filename"].strip()
            labels[key] = row
    return labels


def load_dataset_metrics(path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "samples" not in data:
        raise ValueError("Dataset JSON must contain a top-level 'samples' list.")
    samples = data["samples"]
    if not isinstance(samples, list):
        raise ValueError("'samples' must be a list.")
    return samples, data.get("metadata", {})


def main():
    ap = argparse.ArgumentParser(description="Generate SFT records from metrics JSON.")
    metrics_group = ap.add_mutually_exclusive_group(required=True)
    metrics_group.add_argument("--metrics-dir", help="Folder with per-sample metrics JSONs.")
    metrics_group.add_argument("--metrics-json", help="Single dataset JSON containing all samples (as produced by metrics_extractor.py).")
    ap.add_argument("--labels_csv", help="CSV with columns filename/sample_name, verdict, optional reasons/confidence")
    ap.add_argument("--out_jsonl", default="train.jsonl")
    ap.add_argument("--coverage-thr", type=float, default=0.40)
    ap.add_argument("--rim-thr", type=float, default=0.02)
    ap.add_argument("--component-thr", type=int, default=3)
    ap.add_argument("--high-conf", type=float, default=0.9)
    ap.add_argument("--low-conf", type=float, default=0.6)
    args = ap.parse_args()

    labels = load_labels(args.labels_csv) if args.labels_csv else {}

    with open(args.out_jsonl, "w", encoding="utf-8") as out:
        sample_iterable: List[Tuple[str, Dict[str, Any]]] = []

        if args.metrics_json:
            samples, _ = load_dataset_metrics(Path(args.metrics_json))
            for idx, sample in enumerate(samples):
                name = str(sample.get("sample_name", f"sample_{idx:04d}.json"))
                metrics = sample.get("metrics")
                if not isinstance(metrics, dict):
                    continue
                sample_iterable.append((name, metrics))
        else:
            metrics_path = Path(args.metrics_dir)
            for path in sorted(metrics_path.glob("*.json")):
                with path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                metrics = data.get("metrics", data)
                if not isinstance(metrics, dict):
                    continue
                sample_iterable.append((path.name, metrics))

        for sample_key, metrics in sample_iterable:
            row = labels.get(sample_key)
            if row and "verdict" in row:
                verdict = row["verdict"].strip()
            else:
                coverage = metrics.get("coverage_pct", 0.0)
                rim = metrics.get("rim_band_pct", 0.0)
                components = metrics.get("components_count", 0)
                largest = metrics.get("largest_component_pct", 0.0)
                verdict = "conforme" if (
                    coverage >= args.coverage_thr and
                    (rim >= args.rim_thr or metrics.get("edge_contact_ratio", 0.0) >= args.rim_thr) and
                    components <= args.component_thr and
                    largest >= 0.65
                ) else "non_conforme"

            reasons = parse_reasons_cell(row.get("reasons")) if row else None
            if not reasons:
                reasons = synthesize_reasons(metrics, args.coverage_thr, args.rim_thr, args.component_thr)

            if row and row.get("confidence"):
                try:
                    confidence = float(row["confidence"])
                except ValueError:
                    confidence = heuristic_confidence(metrics, verdict, args.coverage_thr,
                                                      args.rim_thr, args.component_thr,
                                                      args.high_conf, args.low_conf)
            else:
                confidence = heuristic_confidence(metrics, verdict, args.coverage_thr,
                                                  args.rim_thr, args.component_thr,
                                                  args.high_conf, args.low_conf)

            target = {
                "verdict": verdict,
                "reasons": reasons,
                "confidence": round(confidence, 3),
            }

            rec = {
                "system": SYSTEM,
                "instruction": INSTRUCTION,
                "input": json.dumps(metrics, ensure_ascii=False),
                "output": json.dumps(target, ensure_ascii=False),
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
