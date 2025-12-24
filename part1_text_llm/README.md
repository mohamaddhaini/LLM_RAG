````markdown
# Part 1 — Metrics → Text LLM (Quickstart)

This folder contains the scripts and helpers to extract interpretable metrics from hyperspectral
data and use a text-only LLM (with optional RAG) to issue structured QA verdicts.

Core scripts
- `metrics_extractor.py` — sample cubes and compute per-sample metrics + provenance JSONs.
- `sop_rules.jsonl` (repo root) — author SOP rules used by RAG.
- `build_index.py` — embed SOP rules and save `rag_index` (embeddings, meta, config).
- `query_decider.py` — retrieve rules + call LLM to return JSON verdicts (RAG mode).
- `model_decider.py` — run base+LoRA model on metrics only (model-only mode).
- `generate_training_pairs.py` — build SFT `train.jsonl` from metrics + labels.
- `finetune_qlora.py` — QLoRA fine-tuning to produce a LoRA adapter.
- `evaluate_pipeline.py` — evaluate a decider across a dataset.
- `uncertainty_scoring.py` — score and export most uncertain samples for annotation.
- `label_dataset.py` — merge/append human labels and produce CSV for training.
- `retrain_active.py` — convenience glue to merge new annotations, regenerate pairs, and retrain (supports `--dry_run`).

Minimal quick-start (RAG)
```bash
cd part1_text_llm
python metrics_extractor.py --save-json out/dataset_metrics.json
python ../build_index.py --in_file ../sop_rules.jsonl --out_dir rag_index
python query_decider.py out/dataset_metrics.json --index-dir rag_index
```

Minimal quick-start (model-only)
```bash
cd part1_text_llm
python metrics_extractor.py --save-json out/dataset_metrics.json
python label_dataset.py out/dataset_metrics.json --out_csv out/labels.csv
python generate_training_pairs.py --metrics_json out/dataset_metrics.json --labels_csv out/labels.csv --out_jsonl out/train.jsonl
accelerate launch finetune_qlora.py --base_model mistralai/Mistral-7B-Instruct-v0.3 --train_file out/train.jsonl --out_dir lora_bowlqa
python model_decider.py out/dataset_metrics.json --sample-name "23-123380-03 1" --model mistralai/Mistral-7B-Instruct-v0.3 --lora_dir lora_bowlqa
```

Active Learning (short)
- Score uncertainty and export top uncertain samples:
  ```bash
  python uncertainty_scoring.py --metrics_json out/dataset_metrics.json --top_n 200 --out_jsonl out/uncertain_samples.jsonl
  ```
- Annotate the exported JSONL (one JSON per line) with `sample_name` + `verdict` (optional `reasons`, `confidence`).
- Append annotations to labels and logs:
  ```bash
  python label_dataset.py out/dataset_metrics.json --out_csv out/labels.csv --append_jsonl out/annotated_uncertainty.jsonl --logs-dir logs
  ```
- Retrain (merge + generate pairs + finetune):
  ```bash
  python retrain_active.py --metrics_json out/dataset_metrics.json --labels_csv out/labels.csv --new_annotations out/annotated_uncertainty.jsonl --dry_run
  ```

Notes
- Keep `logs/` for audit traces of human corrections (`corrections.jsonl`).
- Use `--dry_run` on `retrain_active.py` to preview actions before committing to training.

Dependencies
```
pip install -r ../requirements.txt
```

````
