#!/usr/bin/env python3
"""
metrics_extractor.py
--------------------
Extract QA metrics from a hyperspectral dataset of soil cores.

The script now operates directly on AzureML-hosted hyperspectral cubes. For each
selected sample it:
  * computes the soil absorption index between 1890–2000 nm by delegating to
    `pytellux.feature_extraction.extract_indices`;
  * thresholds the index (> 4.5) to obtain a soil mask (after optional smoothing);
  * removes tiny soil components to stabilise the signal;
  * derives QA metrics that remain meaningful for the dataset context:
        - coverage_pct: fraction of image area covered by soil;
        - rim_band_pct: soil fraction near the image border (proxy for “filled to top”);
        - largest_component_pct / components_count: compactness assessment;
        - solidity: convexity of the largest soil component;
        - edge_contact_ratio: main component contact with the border band.

Usage:
  python metrics_extractor.py --save-json out/dataset_metrics.json > /dev/null


Key options:
  --sample-frac       Fraction of unique sample names to process (default 0.2)
  --seed              RNG seed used for sampling (default 0)
  --index-threshold   Soil-index threshold (default 4.5)
  --save-json         Output JSON path (defaults to ./out/dataset_metrics_<ts>.json)

Dependencies (pip):
  numpy, scikit-image, azureml-core, pytellux (local module), pillow (via skimage)
"""

import argparse
import json
import math
import os
import random
import sys
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np
from skimage.measure import label, regionprops
from skimage.morphology import convex_hull_image

if TYPE_CHECKING:
    from azureml.core import Dataset  # pragma: no cover


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env_config import data_source_settings  # noqa: E402

# =====================
# DATA SOURCE SETTINGS
# =====================

_DATA_SOURCE = data_source_settings()
SUBSCRIPTION_ID = _DATA_SOURCE["SUBSCRIPTION_ID"]
RESOURCE_GROUP = _DATA_SOURCE["RESOURCE_GROUP"]
WORKSPACE_NAME = _DATA_SOURCE["WORKSPACE_NAME"]
DATASTORE_NAME = _DATA_SOURCE["DATASTORE_NAME"]
DATASET_PATH = _DATA_SOURCE["DATASET_PATH"]
DB_KEY = _DATA_SOURCE["DB_KEY"]

DEFAULT_SAMPLE_FRACTION = 0.01
DEFAULT_RANDOM_SEED = 0


# =====================
# OUTPUT CONFIGURATION
# =====================

OUT_DIR = SCRIPT_DIR / "out"


# =====================
# SOIL INDEX SETTINGS
# =====================

SOIL_INDEX_START_NM = 1890.0
SOIL_INDEX_STOP_NM = 2000.0
SOIL_INDEX_THRESHOLD = 4.5
SOIL_INDEX_SMOOTH = 0.7


# =====================
# METRIC PARAMETERS
# =====================

RIM_BAND_FRAC = 0.07  # 7% of the smallest half-dimension
MIN_SOIL_AREA = 200   # remove tiny noise components

@dataclass
class Metrics:
    coverage_pct: float
    rim_band_pct: float
    largest_component_pct: float
    components_count: int
    solidity: float
    edge_contact_ratio: float


def locate_user_root(target_name: str = "mohamad.dhaini") -> Path:
    """
    Walk up from the script directory to find the user root folder.
    """
    for parent in SCRIPT_DIR.parents:
        if parent.name == target_name:
            return parent
    if SCRIPT_DIR.name == target_name:
        return SCRIPT_DIR
    raise RuntimeError(f"Could not locate parent directory named '{target_name}'.")


def ensure_modules_on_path() -> Path:
    """
    Ensure the custom modules directory is available on sys.path so we can import pytellux modules.
    """
    user_root = locate_user_root()
    modules_dir = user_root / "modules"
    if modules_dir.is_dir() and str(modules_dir) not in sys.path:
        sys.path.insert(0, str(modules_dir))
    return modules_dir


@contextmanager
def mounted_dataset(dataset: "Dataset"):
    """
    Context manager to mount an AzureML dataset and ensure cleanup.
    """
    mount_context = dataset.mount()
    mount_context.start()
    try:
        yield mount_context.mount_point
    finally:
        mount_context.stop()


def choose_sample_names(all_names: Sequence[str], fraction: float, seed: int) -> List[str]:
    """
    Select a subset of unique sample names based on the desired fraction.
    """
    if not all_names:
        return []
    unique_names = sorted({str(name) for name in all_names})
    if fraction >= 1.0:
        return unique_names
    target_count = max(1, int(math.ceil(len(unique_names) * max(0.0, fraction))))
    rng = random.Random(seed)
    if target_count >= len(unique_names):
        return unique_names
    return sorted(rng.sample(unique_names, target_count))


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """
    Remove connected components strictly smaller than `min_area`.
    """
    if mask.dtype != np.bool_:
        mask = mask.astype(bool)
    labeled = label(mask, connectivity=2)
    cleaned = np.zeros_like(mask, dtype=bool)
    for region in regionprops(labeled):
        if region.area >= min_area:
            cleaned[labeled == region.label] = True
    return cleaned


def compute_soil_index(cube: np.ndarray, bands: Sequence[float]) -> np.ndarray:
    """
    Compute the absorption index between the configured wavelengths.
    """
    from pytellux.feature_extraction.feature_extraction import extract_indices

    index_map = extract_indices(
        cube,
        bands,
        start_wl=SOIL_INDEX_START_NM,
        stop_wl=SOIL_INDEX_STOP_NM,
        gauss_smooth=SOIL_INDEX_SMOOTH,
        trunc_0=True,
    )
    return index_map.astype(np.float32)


def build_soil_mask(index_map: np.ndarray, threshold: float) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Threshold the soil index and clean tiny components.
    """
    safe_index = np.nan_to_num(index_map, nan=0.0, posinf=0.0, neginf=0.0)
    soil_mask = safe_index > threshold
    soil_mask = remove_small_components(soil_mask, MIN_SOIL_AREA)

    stats = {
        "soil_pixels": int(soil_mask.sum()),
        "total_pixels": int(soil_mask.size),
        "soil_fraction": float(soil_mask.mean()),
        "index_mean": float(np.mean(safe_index)),
        "index_std": float(np.std(safe_index)),
    }
    return soil_mask, stats


def compute_rim_band(mask_shape: Tuple[int, int]) -> Tuple[np.ndarray, int]:
    """
    Build a rim band mask near the image border.
    """
    H, W = mask_shape
    yy, xx = np.indices((H, W))
    dist_to_border = np.minimum.reduce([yy, H - 1 - yy, xx, W - 1 - xx])
    max_radius = min(H, W) / 2.0
    rim_width = max(1, int(round(RIM_BAND_FRAC * max_radius)))
    rim_band = dist_to_border < rim_width
    return rim_band, rim_width


def compute_metrics_from_soil_mask(soil_mask: np.ndarray) -> Tuple[Metrics, Dict[str, int]]:
    """
    Derive QA metrics from the soil mask.
    """
    bowl_mask = np.ones_like(soil_mask, dtype=bool)
    total_pixels = int(bowl_mask.sum())
    soil_pixels = int(soil_mask.sum())

    if total_pixels == 0:
        empty = Metrics(0.0, 0.0, 0.0, 0, 0.0, 0.0)
        return empty, {"rim_width_px": 0}

    rim_band, rim_width = compute_rim_band(soil_mask.shape)
    rim_band = rim_band & bowl_mask
    rim_area = int(rim_band.sum())

    labeled = label(soil_mask, connectivity=2)
    regions = regionprops(labeled)
    components_count = len(regions)

    coverage_pct = float(soil_pixels) / float(total_pixels) if total_pixels else 0.0
    rim_band_pct = (
        float((soil_mask & rim_band).sum()) / float(rim_area) if rim_area > 0 else 0.0
    )

    if components_count == 0 or soil_pixels == 0:
        metrics = Metrics(
            coverage_pct=coverage_pct,
            rim_band_pct=rim_band_pct,
            largest_component_pct=0.0,
            components_count=0,
            solidity=0.0,
            edge_contact_ratio=0.0,
        )
        return metrics, {"rim_width_px": rim_width}

    main_region = max(regions, key=lambda r: r.area)
    main_mask = labeled == main_region.label
    largest_component_pct = float(main_region.area) / float(soil_pixels)

    hull = convex_hull_image(main_mask)
    hull_area = int(hull.sum())
    solidity = float(main_region.area) / float(hull_area) if hull_area > 0 else 0.0

    main_contact = (main_mask & rim_band).sum()
    edge_contact_ratio = float(main_contact) / float(rim_area) if rim_area > 0 else 0.0

    metrics = Metrics(
        coverage_pct=coverage_pct,
        rim_band_pct=rim_band_pct,
        largest_component_pct=largest_component_pct,
        components_count=components_count,
        solidity=solidity,
        edge_contact_ratio=edge_contact_ratio,
    )
    extras = {
        "rim_width_px": rim_width,
        "soil_pixels": soil_pixels,
        "total_pixels": total_pixels,
    }
    return metrics, extras


def resolve_output_path(requested_path: Optional[str], default_filename: str) -> Path:
    """
    Resolve the output path, ensuring files end up under the default out/ directory.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if requested_path:
        candidate = Path(requested_path)
        if not candidate.is_absolute():
            candidate = SCRIPT_DIR / candidate
    else:
        candidate = OUT_DIR / default_filename
    try:
        candidate.relative_to(OUT_DIR)
    except ValueError:
        candidate = OUT_DIR / candidate.name
    candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


def build_provenance(index_threshold: float) -> Dict[str, object]:
    """
    Build a provenance payload stored with every sample entry.
    """
    extractor_date = datetime.utcnow().strftime("%Y%m%d")
    return {
        "extractor_version": f"metrics_extractor@{extractor_date}",
        "index_range_nm": [SOIL_INDEX_START_NM, SOIL_INDEX_STOP_NM],
        "index_threshold": float(index_threshold),
    }


def load_hyperspectral_cubes(sample_fraction: float, seed: int) -> Tuple[List[str], List[np.ndarray], Optional[np.ndarray], List[str]]:
    """
    Mount the Azure dataset, load a subset of hyperspectral cubes, and return the associated sample names.
    """
    ensure_modules_on_path()

    from azureml.core import Datastore, Dataset, Workspace
    from pytellux.database.database_management import TDB
    from pytellux.database.names import Col, SAMPLE_TABLE

    workspace = Workspace(subscription_id=SUBSCRIPTION_ID,
                          resource_group=RESOURCE_GROUP,
                          workspace_name=WORKSPACE_NAME)
    datastore = Datastore.get(workspace, DATASTORE_NAME)
    dataset = Dataset.File.from_files(path=(datastore, DATASET_PATH))

    with mounted_dataset(dataset) as mount_point:
        tdb = TDB([mount_point])
        db_enum = tdb.DBName[DB_KEY]
        database = tdb.get_DB(db_enum)

        all_names_arr = database.get_vars([SAMPLE_TABLE.SAMPLE_NAME])
        all_names = np.asarray(all_names_arr).ravel().astype(str).tolist()
        selected_names = choose_sample_names(all_names, sample_fraction, seed)
        if not selected_names:
            return [], [], None, []

        samples, bands = database.get_all_samples(
            img_2d=True,
            dict_filter={Col.SAMPLE_NAME: selected_names},
            return_bands=True,
        )

        if isinstance(samples, np.ndarray):
            cubes = [np.asarray(samples[i], dtype=np.float32) for i in range(samples.shape[0])]
        else:
            cubes = [np.asarray(sample, dtype=np.float32) for sample in samples]

        filtered_names_arr = database.get_vars(
            [SAMPLE_TABLE.SAMPLE_NAME],
            dict_filter={Col.SAMPLE_NAME: selected_names},
        )
        sample_names = np.asarray(filtered_names_arr).ravel().astype(str).tolist()

        bands_array = np.asarray(bands, dtype=np.float32) if bands is not None else None

    return sample_names, cubes, bands_array, selected_names


def run_dataset_metrics(sample_fraction: float,
                        seed: int,
                        index_threshold: float) -> dict:
    """
    Load hyperspectral cubes, derive soil masks, and compute metrics for each sample.
    """
    sample_names, cubes, bands, selected_names = load_hyperspectral_cubes(sample_fraction, seed)
    if not cubes:
        return {
            "metadata": {
                "sample_fraction": sample_fraction,
                "seed": seed,
                "selected_samples": [],
                "index_threshold": index_threshold,
            },
            "samples": [],
            "errors": [{
                "sample_name": None,
                "error": "No samples were returned from the dataset selection."
            }],
        }

    if bands is None or bands.size == 0:
        raise RuntimeError("No wavelength information returned with the samples; cannot compute indices.")

    results = []
    errors = []
    provenance = build_provenance(index_threshold)

    if len(sample_names) != len(cubes):
        mismatch_msg = (
            f"Sample name count ({len(sample_names)}) does not match cube count ({len(cubes)}); "
            "processing their overlapping subset."
        )
        errors.append({"sample_name": None, "error": mismatch_msg})
    paired_count = min(len(sample_names), len(cubes))

    for name, cube in zip(sample_names[:paired_count], cubes[:paired_count]):
        try:
            index_map = compute_soil_index(cube, bands)
            soil_mask, soil_stats = build_soil_mask(index_map, index_threshold)
            metrics, extras = compute_metrics_from_soil_mask(soil_mask)

            entry = {
                "sample_name": name,
                "metrics": asdict(metrics),
                "soil_stats": soil_stats,
                "extras": extras,
                "provenance": provenance,
            }
            results.append(entry)
        except Exception as exc:
            errors.append({
                "sample_name": name,
                "error": str(exc),
            })

    metadata = {
        "sample_fraction": sample_fraction,
        "seed": seed,
        "selected_samples": selected_names,
        "attempted_samples": paired_count,
        "processed_samples": len(results),
        "index_threshold": index_threshold,
        "index_range_nm": [SOIL_INDEX_START_NM, SOIL_INDEX_STOP_NM],
        "extractor_version": provenance["extractor_version"],
        "source": {
            "subscription_id": SUBSCRIPTION_ID,
            "resource_group": RESOURCE_GROUP,
            "workspace_name": WORKSPACE_NAME,
            "datastore_name": DATASTORE_NAME,
            "dataset_path": DATASET_PATH,
            "db_key": DB_KEY,
        },
    }

    summary = {
        "metadata": metadata,
        "samples": results,
    }
    if errors:
        summary["errors"] = errors
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Extract soil QA metrics from the Azure hyperspectral dataset."
    )
    parser.add_argument("--save-json", type=str, default=None,
                        help="Path to save JSON output. Defaults to ./out/<auto>.json when not provided.")
    parser.add_argument("--sample-frac", type=float, default=DEFAULT_SAMPLE_FRACTION,
                        help="Fraction of unique sample names to process from the dataset.")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED,
                        help="Random seed for sampling dataset entries.")
    parser.add_argument("--index-threshold", type=float, default=SOIL_INDEX_THRESHOLD,
                        help="Threshold applied to the 1890-2000 nm soil absorption index.")
    parser.add_argument("--print-verdict", action="store_true", help=argparse.SUPPRESS)

    args = parser.parse_args()

    sample_fraction = args.sample_frac
    if sample_fraction <= 0 or sample_fraction > 1:
        parser.error("--sample-frac must be between 0 (exclusive) and 1 (inclusive).")
    if getattr(args, "print_verdict", False):
        parser.error("--print-verdict is no longer supported. Use model_decider.py for decisions.")

    summary = run_dataset_metrics(
        sample_fraction=sample_fraction,
        seed=args.seed,
        index_threshold=args.index_threshold,
    )

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    save_path = resolve_output_path(args.save_json, f"dataset_metrics_{timestamp}.json")

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
