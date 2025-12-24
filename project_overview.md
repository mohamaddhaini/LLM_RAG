# Project Overview

This project delivers an end-to-end decision pipeline for bowl-of-soil (or soil-core) quality
assessment. Vision code extracts interpretable **metrics** from hyperspectral data, then a
language model—either aided by RAG (retrieval-augmented generation) or fine-tuned for model-only
decisions—produces a structured QA verdict.

> **RAG (Retrieval-Augmented Generation)**  
> RAG combines an LLM with an external knowledge base. The system retrieves the most relevant
> documents/rules for the current query and feeds them to the model, grounding its answer in your
> proprietary content. This keeps prompts small while allowing the LLM to cite authoritative rules.

---

## 1. `metrics_extractor.py` · Metric Extraction

**Purpose**  
Transform hyperspectral cubes (or RGB snapshots) into numeric QA descriptors. This script samples
the Azure-mounted dataset, computes a soil absorption index (1890–2000 nm) using
`pytellux.feature_extraction.extract_indices`, thresholds the index, cleans the mask, and derives
metrics:

- `coverage_pct`: fraction of the bowl/core covered by soil.
- `rim_band_pct`: soil presence near the rim/border (proxy for “filled to top”).
- `largest_component_pct`, `components_count`: compactness vs fragmentation.
- `solidity`: convexity of the main soil component.
- `edge_contact_ratio`: whether the main component touches the rim band.

Each run can sample a fraction of unique samples (`--sample-frac`), use a fixed RNG seed, and adjust
the absorption threshold. Output JSONs include per-sample metadata plus a `provenance` block
(`extractor_version`, index range, threshold) for traceability.

**I/O**
- Inputs: Azure workspace credentials (for the cube dataset) or local cube paths, sampling configs.
- Outputs: either individual JSONs (`out/metrics/*.json`) or a consolidated `out/dataset_metrics.json`
  listing every sample’s metrics, soil stats, and provenance.

**Key principle**: this stage computes metrics only; it does not issue conformité decisions.

---

## 2. `sop_rules.jsonl` · Rules Knowledge Base (RAG Mode)

**Purpose**  
Store Standard Operating Procedure (SOP) snippets for retrieval. Each line is a JSON object with an
identifier, a descriptive title, and unambiguous text describing a QA rule, e.g.:

```json
{"id": "R1", "title": "Coverage target", "content": "The bowl should be at least 75% filled with soil to be considered conforme."}
```

LLMs use these human-authored snippets to justify their verdict and cite rules transparently.

---

## 3. `build_index.py` · Embed and Index Rules

**Purpose**  
Convert rule sentences into vector embeddings with a sentence transformer
(`all-MiniLM-L6-v2` by default). Saves:

- `embeddings.npy`: matrix of rule vectors.
- `meta.json`: full rule metadata (id/title/content).
- `config.json`: embedding model info.

This index powers fast similarity search for RAG queries.

A sentence transformer converts sentences or paragraphs into dense vector embeddings that capture their semantic meaning.
These embeddings let you compare text similarity or search for related content using cosine distance.
They’re commonly used in RAG, clustering, semantic search, and duplicate detection.


---

## 4. `query_decider.py` · RAG-Based Decision

**Purpose**  
Given a metrics JSON, retrieve the top-k rule snippets and prompt a Mistral checkpoint. The prompt
contains:

1. System message reminding the model to issue strict JSON.
2. Retrieved rules with IDs and text.
3. The metrics JSON itself.

Under the hood, the helper `retrieve(...)` re-encodes the current metrics JSON with the same
SentenceTransformer model used for indexing. It normalizes both embeddings, computes cosine similarity
via a simple dot product (`embeddings @ query_vec`), and returns the top‑k SOP entries with their
similarity scores. These are the “context” chunks passed to the LLM so it can cite concrete rules.

The model outputs:
```json
{
  "verdict": "conforme" | "non_conforme",
  "reasons": ["short strings"],
  "cited_rules": ["R1", …],
  "confidence": 0..1
}
```

Run this script per sample (or batch with a wrapper). Supply `--lora_dir` to apply your LoRA-fine-tuned adapter.

---

## 5. `generate_training_pairs.py` · Build SFT Records

**Purpose**  
Create supervised fine-tuning (SFT) pairs to teach a model how to map metrics to decisions without
retrieval.

Inputs:
- Metrics JSONs (either per-sample files or a consolidated dataset file via `--metrics_json`).
- `labels.csv`: columns `filename`/`sample_name`, `verdict`, optional `reasons`, `confidence`.

Outputs: `train.jsonl` where each entry has:

```json
{
  "system": "You are a lab QA assistant...",
  "instruction": "Given the metrics, return JSON …",
  "input": "{\"coverage_pct\": …}",
  "output": "{\"verdict\": ..., \"reasons\": [...], \"confidence\": ...}"
}
```

The script synthesizes reasons/confidence if missing, using heuristic thresholds (coverage, rim,
fragmentation). It works with both directory-based metrics and consolidated dataset files.

---

## 6. `finetune_qlora.py` · QLoRA Fine-Tuning

**Purpose**  
Train lightweight LoRA adapters on top of a base Mistral checkpoint (default `Mistral-7B-Instruct-v0.3`) using QLoRA:

- Loads the base model in 4-bit when `bitsandbytes` is available; otherwise falls back to fp16.
- Prepares the model for k-bit training (`prepare_model_for_kbit_training`) and attaches LoRA modules (`get_peft_model`).
- Tokenizes prompt/target pairs with left-padding, masks the prompt portion with `-100` so only the target contributes to the loss,
  and pads everything to `max_len`.
- Uses Hugging Face’s `Trainer` with gradient checkpointing, configurable LR/epochs/batch size.

Outputs: LoRA adapter directory (`--out_dir`, e.g. `lora_bowlqa`) containing PEFT weights and tokenizer assets.

> **Tokenizer note:** `AutoTokenizer` automatically loads the optimized MistralFastTokenizer for
> `mistralai/Mistral-7B-Instruct-v0.3`. Both fine-tuning and inference (model-only or RAG) rely on
> that same tokenizer, ensuring prompts and completions stay aligned with the original
> SentencePiece vocabulary.

**Tip**: Run `accelerate config` once (see `accelerate_config.md`) and launch training with
`accelerate launch finetune_qlora.py …`.

---

## 7. `model_decider.py` · Model-Only Decision (No RAG)

**Purpose**  
Load the base + LoRA model and produce the decision JSON using metrics alone.

Flow:
1. Accept metrics either as individual JSONs or by selecting a sample via `--sample-name`/`--sample-index` from `dataset_metrics.json`.
2. Build a prompt matching the SFT format:
   ```
   System: …
   Instruction: …
   Metrics:
   {...}
   Assistant:
   ```
3. Generate with `model.generate`, decode only the completion, parse JSON.
4. Output payload with: `metrics_file`, optional `sample_name`, optional `provenance`, and the `decision`.

Handles tokenizer fallback (`use_fast=False`) and fp16 loading if `bitsandbytes` is unavailable.

---

## 8. `evaluate_pipeline.py` · Batch Evaluation

**Purpose**  
Run a decider (model-only or RAG) over an entire dataset and compare to ground-truth labels.

- Accepts either a directory of per-sample metrics or the consolidated dataset JSON (`--metrics_json`).
- Reads `labels_csv`, formats the decider command with placeholders (`{json}`, `{sample_name}`, `{sample_index}`).
- Collects outcomes, prints confusion matrix, accuracy, precision/recall for `non_conforme`, and formatting failure rate.

Example (model-only LOoRA):
```bash
python evaluate_pipeline.py \
  --metrics_json out/dataset_metrics.json \
  --labels_csv out/labels.csv \
  --decider_cmd "python model_decider.py {json} --sample-name {sample_name} --model mistralai/Mistral-7B-Instruct-v0.3 --lora_dir lora_bowlqa"
```

---

## Optional Branch — RAG vs Model-Only

| Stage | RAG Path | Model-Only Path |
|-------|----------|-----------------|
| Metrics | `metrics_extractor.py` | same |
| Knowledge | `sop_rules.jsonl`, `build_index.py` | _not used_ |
| Decision | `query_decider.py` (retrieves rules) | `model_decider.py` (metrics only) |
| Training | `generate_training_pairs.py` + `finetune_qlora.py` (optional, improves outputs) | same |
| Evaluation | `evaluate_pipeline.py` (different `--decider_cmd`) | same |

The `generate_training_pairs.py`, `finetune_qlora.py`, and `evaluate_pipeline.py` scripts are shared between the two modes—you simply change the decider command.

---

## Active Learning (Part 1)

This project includes a lightweight active-learning loop for the Part 1 (metrics → text LLM) flow. The goal is to surface the most uncertain samples, collect human annotations, and incorporate them into subsequent training rounds so the model improves where it is weakest.

Workflow summary:
- Score model uncertainty on the metrics dataset (`uncertainty_scoring.py`).
- Export the top‑N uncertain samples to a JSONL (`sample_name` + metrics + optional context).
- Annotate that JSONL with human labels (at minimum: `sample_name` and `verdict`; optionally `reasons`, `confidence`, `annotator`).
- Append annotations into the labels CSV and audit logs (`label_dataset.py --append_jsonl`), merge labels, regenerate SFT pairs (`generate_training_pairs.py`), and retrain the LoRA adapter (`retrain_active.py`).

Typical commands:

```bash
# 1) score uncertainty and export top uncertain samples
python part1_text_llm/uncertainty_scoring.py --metrics_json part1_text_llm/out/dataset_metrics.json --top_n 200 --out_jsonl part1_text_llm/out/uncertain_samples.jsonl

# 2) annotate the exported JSONL with your labeling tool / UI (one JSON per line)

# 3) append human annotations to labels and logs
python part1_text_llm/label_dataset.py part1_text_llm/out/dataset_metrics.json \
  --out_csv part1_text_llm/out/labels.csv \
  --append_jsonl part1_text_llm/out/annotated_uncertainty.jsonl \
  --logs-dir part1_text_llm/logs

# 4) retrain (merge labels, generate pairs, finetune). Use --dry_run to preview.
python part1_text_llm/retrain_active.py --metrics_json part1_text_llm/out/dataset_metrics.json --labels_csv part1_text_llm/out/labels.csv --new_annotations part1_text_llm/out/annotated_uncertainty.jsonl
```

Notes:
- Human corrections are recorded in `part1_text_llm/logs/corrections.jsonl` and `part1_text_llm/logs/corrections.log` for audit and reproducibility.
- Use `--dry_run` on `retrain_active.py` to preview the merge/retraining steps without executing expensive training.


---

## Minimal Run Orders

### RAG Mode
1. Extract metrics → `metrics_extractor.py`
2. Author SOP rules → `sop_rules.jsonl`
3. Build embeddings → `build_index.py`
4. Decide per sample → `query_decider.py`
5. (Optional) Build SFT data → `generate_training_pairs.py`
6. (Optional) Fine-tune LoRA → `finetune_qlora.py`
7. Evaluate → `evaluate_pipeline.py`

### Model-Only Mode
1. Extract metrics → `metrics_extractor.py`
2. Build SFT data → `generate_training_pairs.py`
3. Fine-tune LoRA → `finetune_qlora.py`
4. Decide → `model_decider.py`
5. Evaluate → `evaluate_pipeline.py`

---

## Part 2 — Multimodal Extension (Images + LLaVA)

Once you master the metrics-only flow, Part 2 lets you feed actual RGB renders (or RGB projections of
the hyperspectral cubes) to a vision-language model and compare results.

### `part2_multimodal/prepare_rgb_dataset.py`
- Reads `dataset_metrics.json`.
- Joins it with a CSV mapping `sample_name → image_path` (and optional label).
- Optionally copies images into a clean export directory for experiments.
- Writes `part2_multimodal/dataset_multimodal.jsonl`, where each line stores
  `{sample_name, image_path, metrics, provenance, label}`.

### `part2_multimodal/multimodal_decider.py`
- Loads a multimodal checkpoint (default `liuhaotian/llava-v1.6-mistral-7b`) via `AutoProcessor` +
  `AutoModelForVision2Seq`, and can switch to `adept/fuyu-8b` (or other Fuyu-family deciders) with
  `--model`.
- Builds a prompt similar to Part 1 but now paired with the RGB image.
- Generates a completion, extracts the JSON verdict, and prints a payload containing the raw text,
  decision, and provenance.
- Includes a compatibility shim so transformers>=4.37 keeps working even if your torch build lacks
  the modern `torch.utils._pytree.register_pytree_node` symbol (common when torch<=2.0.x). You can
  keep using older CUDA wheels, though upgrading torch/torchvision/torchaudio to >=2.1 remains the
  recommended fix.

### `part2_multimodal/multimodal_evaluate.py`
- Iterates the JSONL manifest.
- Invokes `multimodal_decider.py` (via a customizable `--decider_cmd`) per sample.
- Computes confusion matrix, accuracy, precision/recall, and reports any formatting failures.

This mirrors the learning arc from Part 1: **prepare → infer → evaluate**, but now with a multimodal
model so you can reason about the trade-offs between interpretable metrics vs direct perception.

---

## Part 3 — Serving on AKS (API + Kubernetes)

Once you trust the deciders, you can package them behind a small HTTP API and deploy to Azure Kubernetes
Service. The `part3_aks/` folder contains everything you need:

- `part3_aks/api_server.py`: a tiny FastAPI that shells out to the existing CLI deciders. It exposes
  `GET /health` and `POST /decide`, where placeholders in `DECIDER_CMD` (`{metrics_json}`,
  `{sample_name}`, `{image}`) are filled from the request body.
- `part3_aks/startup_refresh.sh`: optional startup hook that uses your `.env` (Azure settings) to
  mount/download data, regenerate Part‑1 metrics (`part1_text_llm/out/dataset_metrics.json`), rebuild
  the RAG index (`part1_text_llm/rag_index`), and recompute multimodal assets
  (`part2_multimodal/out/dataset_metrics.json`, images, manifest). Toggle with `RUN_REFRESH=true|false`.
- `part3_aks/Dockerfile`: builds an image for the API and, by default, runs the refresh hook before
  launching uvicorn.
- `part3_aks/k8s/`: example manifests (namespace, configmap with `DECIDER_CMD` and refresh knobs,
  ACR pull secret placeholder, deployment, service, optional HPA). Edit image names/resources and
  apply with `kubectl`.

Typical flow to serve fresh data:

1. Ensure `.env` holds Azure dataset credentials/paths (ignored by git; template at repo root).
2. Build/push the image to ACR; set `RUN_REFRESH=true` if you want the pod to regenerate metrics/index
   on startup.
3. Apply `part3_aks/k8s/*.yaml` (namespace → secret → configmap → deployment → service → optional HPA).
4. Send requests to `POST /decide` with the relevant file paths. Examples:
   - Model-only: `{ "metrics_json": "/app/part1_text_llm/out/dataset_metrics.json", "sample_name": "..." }`
   - RAG: same as above but `DECIDER_CMD` points to `query_decider.py --index-dir part1_text_llm/rag_index`.
   - Multimodal: include `image`: `{ "metrics_json": "/app/part2_multimodal/out/dataset_metrics.json", "sample_name": "...", "image": "/app/part2_multimodal/out/images/<file>.png" }`.

Use the refresh hook when new batches arrive, or disable it and manage artifacts externally (mounted
volumes/cronjobs). The API stays thin: Kubernetes runs the pod, and the CLI deciders do the heavy lifting.

---

## Glossary Highlights

- **Hyperspectral cube**: a 3D image where each pixel has spectral bands (wavelength samples) instead of RGB channels.
- **QLoRA**: Quantized LoRA. Combines 4-bit base model loading with LoRA adapters to reduce memory footprint while fine-tuning.
- **LoRA (Low-Rank Adaptation)**: Adds small trainable matrices to an existing model, leaving original weights frozen.
- **Sentence embedding**: Vector representation of a sentence capturing semantic meaning, used for similarity search.
- **Provenance**: Metadata describing how metrics were produced (extractor version, thresholds), vital for governance.

This document is meant for first-time users of the framework—follow the run orders above, and inspect individual scripts for advanced options and CLI flags. Reach for RAG when you want rule citations; use model-only for faster inference once your adapter is trained.

## 🧩 Troubleshooting Multimodal Experiments

### Fixing LLaVA / bitsandbytes Import Errors

**Problem** — `multimodal_decider.py` crashed while importing a checkpoint because `bitsandbytes` tried to
interpret terminal capability strings (e.g., `pf=\E[4i`, `F2=\E[24~`) as filesystem paths. These strings
originated from the `TERMCAP` environment variable (or other termcap-style env vars).

**Symptom** — Errors such as `OSError: [Errno 22] Invalid argument: 'pf=\E[4i'` when importing
`bitsandbytes` or loading LLaVA.

**Fix** — Unset the offending environment variables before launching your script:

```bash
unset TERMCAP
```

After removing those entries, `bitsandbytes` imports successfully and LLaVA checkpoints load cleanly.

### Fuyu + transformers Compatibility

Fuyu checkpoints ship custom modeling code that transformers>=4.37 expects to find. If your PyTorch
wheel is older (≤2.0.x), transformers may refuse to import because
`torch.utils._pytree.register_pytree_node` is missing. The repo now ships a shim inside
`multimodal_decider.py` so that `_register_pytree_node` is aliased automatically, keeping the workflow
moving even on legacy CUDA wheels. Still, the best experience comes from upgrading torch,
torchvision, and torchaudio to ≥2.1, which restores the official API and avoids warning spam.

### Clearing Cached Artifacts (Disk Full)

Hugging Face caches, Azure downloads, and rendered RGB images can consume significant disk space. To
identify the worst offenders:

```bash
du -sh ~/.cache/* | sort -h | tail
du -sh ~/.cache/huggingface/* | sort -h | tail
```

After reviewing the output, remove unneeded caches (double-check the path!):

```bash
rm -rf ~/.cache/huggingface/hub/*
rm -rf part2_multimodal/out/images/*
```

Always ensure artifacts are backed up before deleting shared datasets.
