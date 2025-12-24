#!/usr/bin/env python3
"""
label_dataset.py
----------------
Generate heuristic labels for a consolidated metrics JSON (output of
metrics_extractor.py) when no human labels are available.

For each sample, the script assigns:
  * verdict: conforme if coverage and rim contact exceed configurable thresholds,
             else non_conforme
  * reasons: short strings pointing to metric deficits (coverage, rim, fragmentation, compactness)
  * confidence: hi vs lo depending on how strongly the sample satisfies or violates the heuristics

The output CSV can be fed to generate_training_pairs.py once refined.
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional


DEFAULT_COVERAGE_THR = 0.40
DEFAULT_RIM_THR = 0.02
DEFAULT_COMPONENT_THR = 3


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "samples" not in data:
        raise ValueError("Input must be a dataset JSON with a top-level 'samples' list.")
    samples = data["samples"]
    if not isinstance(samples, list):
        raise ValueError("'samples' must be a list.")
    return samples


def synthesize_reasons(metrics: Dict[str, Any],
                       coverage_thr: float,
                       rim_thr: float,
                       component_thr: int) -> List[str]:
    reasons: List[str] = []
    coverage = metrics.get("coverage_pct", 0.0)
    rim = metrics.get("rim_band_pct", 0.0)
    edge_contact = metrics.get("edge_contact_ratio", 0.0)
    components = metrics.get("components_count", 0)
    largest = metrics.get("largest_component_pct", 0.0)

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


def heuristic_confidence(metrics: Dict[str, Any],
                         verdict: str,
                         coverage_thr: float,
                         rim_thr: float,
                         component_thr: int,
                         hi: float,
                         lo: float) -> float:
    coverage = metrics.get("coverage_pct", 0.0)
    rim = metrics.get("rim_band_pct", 0.0)
    edge_contact = metrics.get("edge_contact_ratio", 0.0)
    components = metrics.get("components_count", 0)
    largest = metrics.get("largest_component_pct", 0.0)

    above = (coverage >= coverage_thr, rim >= rim_thr, edge_contact >= rim_thr, components <= component_thr, largest >= 0.65)
    below = (coverage < coverage_thr, rim < rim_thr, edge_contact < rim_thr, components > component_thr, largest < 0.6)

    if verdict == "conforme":
        return hi if sum(above) >= 4 else lo
    return hi if sum(below) >= 3 else lo


def main():
    ap = argparse.ArgumentParser(description="Generate heuristic labels for dataset_metrics.json")
    ap.add_argument("metrics_json", help="Path to dataset_metrics.json")
    ap.add_argument("--out_csv", default="labels.csv", help="Output CSV file (filename,verdict,reasons,confidence)")
    ap.add_argument("--append_jsonl", default=None, help="Optional JSONL of human annotations to append (one JSON per line: {sample_name,verdict,reasons,confidence,annotator})")
    ap.add_argument("--logs-dir", default="../logs", help="Directory to write corrections logs")
    ap.add_argument("--coverage-thr", type=float, default=DEFAULT_COVERAGE_THR)
    ap.add_argument("--rim-thr", type=float, default=DEFAULT_RIM_THR)
    ap.add_argument("--component-thr", type=int, default=DEFAULT_COMPONENT_THR)
    ap.add_argument("--high-conf", type=float, default=0.9)
    ap.add_argument("--low-conf", type=float, default=0.6)
    args = ap.parse_args()

    samples = load_dataset(Path(args.metrics_json))

    # Ensure output dir exists
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # If append_jsonl is provided, convert/append those annotations to out_csv and log them.
    if args.append_jsonl:
        append_annotations(Path(args.append_jsonl), out_path, Path(args.logs_dir))
        print(f"Appended annotations from {args.append_jsonl} to {args.out_csv} and logged corrections to {args.logs_dir}")
        return

    # Otherwise generate heuristic labels for the entire metrics JSON
    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "verdict", "reasons", "confidence"])
        for idx, sample in enumerate(samples):
            name = str(sample.get("sample_name", f"sample_{idx:04d}.json"))
            metrics = sample.get("metrics", {})
            if not isinstance(metrics, dict):
                continue

            coverage = metrics.get("coverage_pct", 0.0)
            rim = metrics.get("rim_band_pct", 0.0)
            components = metrics.get("components_count", 0)
            largest = metrics.get("largest_component_pct", 0.0)

            conforms = (
                coverage >= args.coverage_thr and
                (rim >= args.rim_thr or sample.get("soil_stats", {}).get("soil_fraction", 0.0) >= args.coverage_thr + 0.05) and
                components <= args.component_thr and
                largest >= 0.65
            )
            verdict = "conforme" if conforms else "non_conforme"
            reasons = synthesize_reasons(metrics, args.coverage_thr, args.rim_thr, args.component_thr)
            confidence = heuristic_confidence(
                metrics,
                verdict,
                args.coverage_thr,
                args.rim_thr,
                args.component_thr,
                args.high_conf,
                args.low_conf,
            )

            writer.writerow([
                name,
                verdict,
                json.dumps(reasons, ensure_ascii=False),
                round(confidence, 3),
            ])

    print(f"Wrote {len(samples)} heuristic labels to {args.out_csv}")


def append_annotations(annotations_jsonl: Path, out_csv: Path, logs_dir: Path) -> None:
    """Append human annotations from a JSONL to the labels CSV and write audits to logs.

    Each line in the JSONL should be a JSON object with at least: sample_name, verdict.
    Optional fields: reasons (list or string), confidence (float), annotator (str).
    """
    logs_dir.mkdir(parents=True, exist_ok=True)
    corrections_jsonl = logs_dir / "corrections.jsonl"
    corrections_log = logs_dir / "corrections.log"

    # Read existing labels to avoid duplicate rows for same filename when appending
    existing = {}
    if out_csv.exists():
        with out_csv.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing[row.get("filename")] = row

    # Prepare to append
    with out_csv.open("a", encoding="utf-8", newline="") as f_csv, \
            corrections_jsonl.open("a", encoding="utf-8") as f_j, \
            corrections_log.open("a", encoding="utf-8") as f_l:
        writer = csv.writer(f_csv)
        for line in annotations_jsonl.open("r", encoding="utf-8"):
            try:
                ann = json.loads(line)
            except Exception:
                continue
            sample_name = ann.get("sample_name") or ann.get("filename")
            if not sample_name:
                continue
            verdict = ann.get("verdict", "non_conforme")
            reasons = ann.get("reasons", [])
            if isinstance(reasons, list):
                reasons_s = json.dumps(reasons, ensure_ascii=False)
            else:
                reasons_s = json.dumps([str(reasons)], ensure_ascii=False)
            confidence = ann.get("confidence", "")
            annotator = ann.get("annotator", "human")
            timestamp = ann.get("timestamp", int(time.time()))

            # Append CSV row unless sample already present with same verdict
            prev = existing.get(sample_name)
            if prev and prev.get("verdict") == verdict:
                # Skip identical
                continue

            writer.writerow([sample_name, verdict, reasons_s, confidence])
            existing[sample_name] = {"filename": sample_name, "verdict": verdict}

            # Log JSONL entry
            log_rec = {
                "sample_name": sample_name,
                "verdict": verdict,
                "reasons": ann.get("reasons", []),
                "confidence": confidence,
                "annotator": annotator,
                "timestamp": timestamp,
            }
            f_j.write(json.dumps(log_rec, ensure_ascii=False) + "\n")

            # Human-readable log
            f_l.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(timestamp))} \t {annotator} \t {sample_name} \t {verdict} \t {reasons_s}\n")



if __name__ == "__main__":
    main()
