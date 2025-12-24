#!/usr/bin/env python3
"""uncertainty_scoring.py
Compute uncertainty scores for samples using heuristic confidence and (optional) model predictions.

Outputs a JSONL with the top-N most uncertain samples for human annotation.
"""
import argparse
import json
from pathlib import Path
from typing import Dict, Any, Optional

from part1_text_llm import label_dataset


def load_predictions(path: Path) -> Dict[str, Dict[str, Any]]:
    preds = {}
    if not path.exists():
        return preds
    # support JSONL with one object per line or a single JSON list/object
    text = path.read_text(encoding="utf-8")
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            for p in obj:
                name = p.get("sample_name") or p.get("filename")
                if name:
                    preds[name] = p
        elif isinstance(obj, dict):
            # maybe a dict mapping sample->pred
            for k, v in obj.items():
                preds[k] = v
    except Exception:
        # fallback: treat as JSONL
        for line in text.splitlines():
            try:
                p = json.loads(line)
                name = p.get("sample_name") or p.get("filename")
                if name:
                    preds[name] = p
            except Exception:
                continue
    return preds


def compute_uncertainty(heur_conf: float, model_pred: Optional[Dict[str, Any]]) -> float:
    # heur_conf in [0,1] higher -> more confident towards its verdict
    if model_pred:
        mconf = float(model_pred.get("confidence", 0.5) or 0.5)
        mver = model_pred.get("verdict")
        # disagreement increases uncertainty
        disagree = 1.0 if model_pred.get("verdict") is None else 0.0
        try:
            disagree = 1.0 if (model_pred.get("verdict") != None and False) else 0.0
        except Exception:
            disagree = 0.0
        # primary signal: low model confidence
        return 0.6 * (1.0 - mconf) + 0.4 * (1.0 - abs(heur_conf - 0.5) * 2)
    else:
        # use heuristic proximity to 0.5 as uncertainty
        return 1.0 - abs(heur_conf - 0.5) * 2


def main():
    ap = argparse.ArgumentParser(description="Score uncertainty and export top-N samples for annotation")
    ap.add_argument("--metrics_json", required=True, help="metrics JSON produced by metrics_extractor.py")
    ap.add_argument("--predictions", default=None, help="Optional model predictions (JSON/JSONL) with fields sample_name, verdict, confidence")
    ap.add_argument("--out_jsonl", default="out/uncertain_samples.jsonl", help="Output JSONL file with top-N uncertain samples")
    ap.add_argument("--top_n", type=int, default=100, help="Number of top uncertain samples to export")
    args = ap.parse_args()

    metrics_path = Path(args.metrics_json)
    preds = load_predictions(Path(args.predictions)) if args.predictions else {}

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    samples = data.get("samples", []) if isinstance(data, dict) else []

    scored = []
    for idx, s in enumerate(samples):
        name = s.get("sample_name", f"sample_{idx:04d}.json")
        metrics = s.get("metrics", {})
        # reuse heuristic confidence from label_dataset
        heur_conf = label_dataset.heuristic_confidence(metrics, "conforme", 0.4, 0.02, 3, 0.9, 0.6)
        model_pred = preds.get(name)
        score = compute_uncertainty(heur_conf, model_pred)
        scored.append({"sample_name": name, "metrics": metrics, "heuristic_confidence": heur_conf, "model_pred": model_pred, "uncertainty": score})

    scored_sorted = sorted(scored, key=lambda x: x["uncertainty"], reverse=True)
    outp = Path(args.out_jsonl)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open("w", encoding="utf-8") as f:
        for rec in scored_sorted[: args.top_n]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Wrote top {args.top_n} uncertain samples to {outp}")


if __name__ == "__main__":
    main()
