#!/usr/bin/env python3
"""
prepare_rgb_dataset.py
----------------------
Sample the Azure hyperspectral dataset (same code path as Part 1), compute metrics for the selected
samples, render pseudo-RGB images, and emit:

1. A Part-2-specific `dataset_metrics.json` stored under `part2_multimodal/out/`.
2. A multimodal manifest (`dataset_multimodal.jsonl`) listing sample name, image path, metrics, and
   optional labels.

Example:
  python prepare_rgb_dataset.py \
      --sample-frac 0.02 \
      --metrics-out out/dataset_metrics.json \
      --images-dir out/images \
      --manifest dataset_multimodal.jsonl
"""

import argparse
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

PART2_DIR = Path(__file__).resolve().parent
REPO_ROOT = PART2_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env_config import data_source_settings  # noqa: E402
DEFAULT_OUT_DIR = PART2_DIR / "out"
DEFAULT_IMAGES_DIR = DEFAULT_OUT_DIR / "images"
DEFAULT_METRICS_PATH = DEFAULT_OUT_DIR / "dataset_metrics.json"
DEFAULT_MANIFEST = PART2_DIR / "dataset_multimodal.jsonl"


def import_metrics_module():
    """Import Part-1 metrics_extractor without modifying its source."""
    part1_dir = PART2_DIR.parent / "part1_text_llm"
    if str(part1_dir) not in sys.path:
        sys.path.insert(0, str(part1_dir))
    import metrics_extractor as mext  # type: ignore
    return mext


def safe_filename(sample_name: str, suffix: str = ".png") -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", sample_name)
    if not slug:
        slug = "sample"
    return f"{slug}{suffix}"


def cube_to_rgb_uint8(cube: np.ndarray) -> np.ndarray:
    """Convert HxWxBands cube to a pseudo-RGB uint8 image."""
    if cube.ndim != 3 or cube.shape[-1] < 3:
        raise ValueError("Expected cube with shape (H, W, Bands>=3).")
    num_bands = cube.shape[-1]
    idxs = np.linspace(0, num_bands - 1, 3).astype(int)
    stacked = np.nan_to_num(cube[..., idxs], nan=0.0, posinf=0.0, neginf=0.0)
    channels: List[np.ndarray] = []
    for ch in range(stacked.shape[-1]):
        plane = stacked[..., ch]
        plane = plane - plane.min()
        max_val = plane.max()
        if max_val > 0:
            plane = plane / max_val
        channels.append(plane)
    rgb = np.stack(channels, axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0)
    return (rgb * 255).astype(np.uint8)


def load_labels(path: Optional[Path]) -> Dict[str, str]:
    if not path:
        return {}
    import csv

    labels: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = row.get("filename") or row.get("sample_name")
            if key:
                labels[key.strip()] = row.get("verdict", "").strip()
    return labels


def main():
    ap = argparse.ArgumentParser(description="Create images + metrics subset for multimodal experiments.")
    ap.add_argument("--sample-frac", type=float, default=0.02,
                    help="Fraction of unique sample names to load from Azure.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--index-threshold", type=float, default=4.5)
    ap.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS_PATH)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    ap.add_argument("--labels-csv", type=Path,
                    help="Optional CSV (filename/sample_name, verdict, ...) to attach labels in manifest.")
    ap.add_argument("--image-format", type=str, default="png", choices=["png", "jpg", "jpeg"])
    args = ap.parse_args()

    if args.sample_frac <= 0 or args.sample_frac > 1:
        ap.error("--sample-frac must be between 0 (exclusive) and 1 (inclusive).")

    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    args.images_dir.mkdir(parents=True, exist_ok=True)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)

    mext = import_metrics_module()
    sample_names, cubes, bands_array, selected_names = mext.load_hyperspectral_cubes(
        sample_fraction=args.sample_frac,
        seed=args.seed,
    )
    if not cubes:
        raise RuntimeError("No cubes returned from load_hyperspectral_cubes; adjust --sample-frac.")
    if bands_array is None or len(bands_array) == 0:
        raise RuntimeError("No band information returned; cannot compute indices.")

    provenance = mext.build_provenance(args.index_threshold)
    labels = load_labels(args.labels_csv)

    summary_samples = []
    manifest_records = []
    errors = []

    paired_count = min(len(sample_names), len(cubes))
    for name, cube in zip(sample_names[:paired_count], cubes[:paired_count]):
        try:
            index_map = mext.compute_soil_index(cube, bands_array)
            soil_mask, soil_stats = mext.build_soil_mask(index_map, args.index_threshold)
            metrics_obj, extras = mext.compute_metrics_from_soil_mask(soil_mask)
            metrics_dict = asdict(metrics_obj)

            out_array = cube_to_rgb_uint8(cube)
            filename = safe_filename(name, suffix=f".{args.image_format.lower()}")
            image_path = args.images_dir / filename
            Image.fromarray(out_array).save(image_path)

            entry = {
                "sample_name": name,
                "metrics": metrics_dict,
                "soil_stats": soil_stats,
                "extras": extras,
                "provenance": provenance,
                "image_path": str(image_path),
            }
            summary_samples.append(entry)

            record = {
                "sample_name": name,
                "image_path": str(image_path),
                "metrics": metrics_dict,
                "provenance": provenance,
            }
            verdict = labels.get(name) or labels.get(filename)
            if verdict:
                record["label"] = verdict
            manifest_records.append(record)
        except Exception as exc:  # noqa: BLE001
            errors.append({"sample_name": name, "error": str(exc)})

    source_env = data_source_settings()

    metadata = {
        "sample_fraction": args.sample_frac,
        "seed": args.seed,
        "selected_samples": selected_names,
        "attempted_samples": paired_count,
        "processed_samples": len(summary_samples),
        "index_threshold": args.index_threshold,
        "index_range_nm": [mext.SOIL_INDEX_START_NM, mext.SOIL_INDEX_STOP_NM],
        "extractor_version": provenance["extractor_version"],
        "images_dir": str(args.images_dir),
        "source": {
            "subscription_id": source_env["SUBSCRIPTION_ID"],
            "resource_group": source_env["RESOURCE_GROUP"],
            "workspace_name": source_env["WORKSPACE_NAME"],
            "datastore_name": source_env["DATASTORE_NAME"],
            "dataset_path": source_env["DATASET_PATH"],
            "db_key": source_env["DB_KEY"],
        },
    }

    summary = {"metadata": metadata, "samples": summary_samples}
    if errors:
        summary["errors"] = errors

    with args.metrics_out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with args.manifest.open("w", encoding="utf-8") as f:
        for record in manifest_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved metrics JSON to {args.metrics_out} (samples={len(summary_samples)}).")
    print(f"Saved manifest to {args.manifest} and images to {args.images_dir}.")
    if errors:
        print(f"{len(errors)} samples reported errors; see metrics JSON for details.")


if __name__ == "__main__":
    main()
