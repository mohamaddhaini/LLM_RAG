#!/usr/bin/env bash
# Refresh artifacts on container start: mount/download data, rebuild metrics + RAG index, prep multimodal assets.
# Requires Azure creds/paths from .env (SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME, DATASTORE_NAME, DATASET_PATH, DB_KEY).

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

export PYTHONUNBUFFERED=1

echo "[startup] refreshing metrics and indexes from Azure dataset..."

# Optional: user can override sample fraction/seed/index threshold via env
SAMPLE_FRAC=${SAMPLE_FRAC:-0.02}
SEED=${SEED:-0}
INDEX_THRESHOLD=${INDEX_THRESHOLD:-4.5}

cd "$REPO_ROOT"

python part1_text_llm/metrics_extractor.py \
  --sample-frac "$SAMPLE_FRAC" \
  --seed "$SEED" \
  --save-json part1_text_llm/out/dataset_metrics.json \
  --index-threshold "$INDEX_THRESHOLD"

python part1_text_llm/build_index.py \
  --rules sop_rules.jsonl \
  --out-dir part1_text_llm/rag_index

python part2_multimodal/prepare_rgb_dataset.py \
  --sample-frac "$SAMPLE_FRAC" \
  --seed "$SEED" \
  --index-threshold "$INDEX_THRESHOLD" \
  --metrics-out part2_multimodal/out/dataset_metrics.json \
  --images-dir part2_multimodal/out/images \
  --manifest part2_multimodal/dataset_multimodal.jsonl

echo "[startup] refresh complete. Metrics and indexes ready."

