# Part 2 — Multimodal (Image + Text) Experiments

This folder holds scripts that extend the project beyond metrics-only reasoning. Instead of feeding
structured metrics to a text LLM, we pass actual RGB renderings of the bowls/cores to a multimodal
checkpoint (e.g., **LLaVA‑1.6 Mistral‑7B**). The goal is to compare the explainable Part‑1 pipeline
against an end-to-end “see + reason” model.

## Files

| File | Purpose |
|------|---------|
| `prepare_rgb_dataset.py` | Reuses the Part‑1 Azure loader to sample hyperspectral cubes, recomputes metrics, saves pseudo-RGB renders, and emits a JSONL manifest plus a Part‑2 `dataset_metrics.json`. |
| `multimodal_decider.py` | Loads a vision-language model (default `liuhaotian/llava-v1.6-mistral-7b`, optionally `adept/fuyu-8b`), feeds the image + optional metrics context, and emits a JSON verdict. |
| `multimodal_evaluate.py` | Batch-evaluates the multimodal decider by iterating the JSONL manifest, invoking `multimodal_decider.py`, and computing classification metrics. |

These scripts mirror the structure of Part 1:

### Typical flow

1. **Prepare subset + renders**
   ```
   python part2_multimodal/prepare_rgb_dataset.py \
       --sample-frac 0.02 \
       --metrics-out part2_multimodal/out/dataset_metrics.json \
       --images-dir part2_multimodal/out/images \
       --manifest part2_multimodal/dataset_multimodal.jsonl
   ```
   This mounts the Azure dataset (same as Part 1), computes metrics for the sampled cubes, writes a
   Part‑2 metrics JSON, and saves RGB images + a manifest.

2. **Run the multimodal decider on a single sample**
   ```
   python part2_multimodal/multimodal_decider.py \
       --image part2_multimodal/out/images/23-123380-03_1.png \
       --metrics-json part2_multimodal/out/dataset_metrics.json \
       --sample-name "23-123380-03 1" \
       --model liuhaotian/llava-v1.6-mistral-7b
   ```

3. **Evaluate across the manifest**
   ```
   python part2_multimodal/multimodal_evaluate.py \
       --manifest part2_multimodal/dataset_multimodal.jsonl \
       --decider_cmd "python part2_multimodal/multimodal_decider.py --image {image} --metrics '{metrics_json}' --model liuhaotian/llava-v1.6-mistral-7b"
   ```

See the top-level `project_overview.md` for a detailed walkthrough and how Part 2 connects back to the metrics-based pipeline.
