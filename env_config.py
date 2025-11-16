"""Utilities for loading project-wide environment settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent
ENV_PATH = REPO_ROOT / ".env"
ENV_TEMPLATE_PATH = REPO_ROOT / ".env.template"


def _read_env_file(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    values: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            values[key.strip()] = val.strip().strip('"').strip("'")
    return values


_ENV_CACHE: Dict[str, str] | None = None


def load_project_env() -> Dict[str, str]:
    """Return a merged view of os.environ and the repo .env file."""

    global _ENV_CACHE
    if _ENV_CACHE is not None:
        return _ENV_CACHE
    merged: Dict[str, str] = dict(os.environ)
    merged.update(_read_env_file(ENV_PATH))
    _ENV_CACHE = merged
    return merged


def require_env_var(name: str) -> str:
    """Resolve an environment value and error if it is missing."""

    value = load_project_env().get(name)
    if value is None or value == "":
        raise RuntimeError(
            f"Environment variable {name} is required. Copy {ENV_TEMPLATE_PATH.name} to {ENV_PATH.name} "
            "and fill it in, or export the variable before running the script."
        )
    return value


DATA_SOURCE_KEYS: List[str] = [
    "SUBSCRIPTION_ID",
    "RESOURCE_GROUP",
    "WORKSPACE_NAME",
    "DATASTORE_NAME",
    "DATASET_PATH",
    "DB_KEY",
]


def data_source_settings() -> Dict[str, str]:
    """Return a dict with the dataset configuration keys defined in the template."""

    return {key: require_env_var(key) for key in DATA_SOURCE_KEYS}

