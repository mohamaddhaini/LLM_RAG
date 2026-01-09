# Bowl QA — Learning LLM Pipelines (Text + Vision)

This repository is organized in two parts so you can progressively learn how to reason about bowl/core
quality inspections with large language models:

1. **Part 1 – Metrics → Text LLM**: Extract interpretable metrics from hyperspectral imagery and hand
   them to a text-only model (Mistral 7B) with or without RAG.
2. **Part 2 – Image + Metrics → Multimodal LLM**: Feed actual RGB renders to a vision-language model
   (LLaVA 1.6 Mistral 7B) to compare end-to-end perception against the explainable metrics pipeline.

See `project_overview.md` for a detailed walkthrough of every script and glossary terms.

---

## Part 1 — Metrics + (RAG or Model-Only) Text LLM

### Minimal run order (RAG)
1. `part1_text_llm/metrics_extractor.py` — compute `part1_text_llm/out/dataset_metrics*.json`.
2. `sop_rules.jsonl` — author/update rules.
3. `part1_text_llm/build_index.py` — embed rules (`--out-dir part1_text_llm/rag_index`).
4. `part1_text_llm/query_decider.py` — retrieve + LLM decision per sample.
5. *(Optional)* `part1_text_llm/generate_training_pairs.py` — build SFT data.
6. *(Optional)* `part1_text_llm/finetune_qlora.py` — train a LoRA adapter.
7. `part1_text_llm/evaluate_pipeline.py` — run eval with  
   `--decider_cmd "python query_decider.py {json} --sample-name {sample_name} --index-dir rag_index"`.

### Minimal run order (model-only)
1. `part1_text_llm/metrics_extractor.py` — compute metrics/provenance JSONs.
2. `part1_text_llm/label_dataset.py` — bootstrap heuristic labels (or supply your own CSV).
3. `part1_text_llm/generate_training_pairs.py` — build SFT records.
4. `part1_text_llm/finetune_qlora.py` — train a LoRA adapter for direct metrics → decision.
5. `part1_text_llm/model_decider.py` — run base/LORA model to obtain JSON verdicts.
6. `part1_text_llm/evaluate_pipeline.py` — evaluate with  
   `--decider_cmd "python model_decider.py {json} --sample-name {sample_name} --model ... --lora_dir ..."` .

### Quick-start commands (model-only)
```
cd part1_text_llm
python metrics_extractor.py --save-json out/dataset_metrics.json
python label_dataset.py out/dataset_metrics.json --out_csv out/labels.csv
python generate_training_pairs.py --metrics_json out/dataset_metrics.json --labels_csv out/labels.csv --out_jsonl out/train.jsonl
accelerate launch finetune_qlora.py --base_model mistralai/Mistral-7B-Instruct-v0.3 --train_file out/train.jsonl --out_dir lora_bowlqa --lr 2e-4 --epochs 3 --bsz 2 --max_len 1024
python model_decider.py out/dataset_metrics.json --sample-name "23-123380-03 1" --model mistralai/Mistral-7B-Instruct-v0.3 --lora_dir lora_bowlqa
python evaluate_pipeline.py --metrics_json out/dataset_metrics.json --labels_csv out/labels.csv \
  --decider_cmd "python model_decider.py {json} --sample-name {sample_name} --model mistralai/Mistral-7B-Instruct-v0.3 --lora_dir lora_bowlqa"
cd ..
```

### Active Learning (model-only)

This repo now includes a light active-learning loop for Part 1. Steps:

- Score uncertainty and export top-N uncertain samples:

```bash
python uncertainty_scoring.py --metrics_json out/dataset_metrics.json --top_n 200 --out_jsonl out/uncertain_samples.jsonl
```

- Annotate the exported JSONL (one JSON per line) using your labeling tool or a small UI. Each annotation line should include at least `sample_name` and `verdict` (optional: `reasons`, `confidence`, `annotator`).

- Append human annotations into the labels CSV and audit logs:

```bash
python label_dataset.py out/dataset_metrics.json --out_csv out/labels.csv --append_jsonl out/annotated_uncertainty.jsonl --logs-dir logs
```

- Merge and retrain automatically (generate training pairs + finetune):

```bash
python part1_text_llm/retrain_active.py --metrics_json part1_text_llm/out/dataset_metrics.json --labels_csv part1_text_llm/out/labels.csv --new_annotations part1_text_llm/out/annotated_uncertainty.jsonl
```

Use `--dry_run` on `retrain_active.py` to preview commands without executing training.

Logs of user corrections are written to `part1_text_llm/logs/corrections.jsonl` and `part1_text_llm/logs/corrections.log` for audit and reproducibility.


Dependencies (Part 1):
```
pip install numpy opencv-python scikit-image pillow azureml-core sentence-transformers transformers peft bitsandbytes accelerate datasets
```

---

## Part 2 — Multimodal Extension (Images + LLaVA)

New scripts live in `part2_multimodal/` and mirror the Part‑1 flow.

1. **Build dataset**  
   ```
   python prepare_rgb_dataset.py \
       --sample-frac 0.02 \
       --metrics-out out/dataset_metrics.json \
       --images-dir out/images \
       --manifest dataset_multimodal.jsonl
   ```
   This reuses the Part‑1 Azure loader to sample cubes, recompute metrics, and render RGB images into
   `part2_multimodal/out/images`. The manifest stores `{sample_name, image_path, metrics, provenance[,label]}`.

2. **Run multimodal decider**  
   ```
   python multimodal_decider.py \
       --image out/images/23-123380-03_1.png \
       --metrics-json out/dataset_metrics.json \
       --sample-name "23-123380-03 1" \
       --model liuhaotian/llava-v1.6-mistral-7b
   ```
   The script loads the RGB image, appends the optional metrics context to the prompt, and parses the JSON verdict. It now also supports `--model adept/fuyu-8b` (or other Fuyu checkpoints) by shimming missing `torch.utils._pytree.register_pytree_node` symbols whenever you run with older PyTorch builds. If you prefer pure LLaVA, keep the default model.

3. **Evaluate multimodal performance**  
   ```
   python multimodal_evaluate.py \
       --manifest dataset_multimodal.jsonl \
       --decider_cmd "python multimodal_decider.py --image {image} --metrics '{metrics_json}' --model liuhaotian/llava-v1.6-mistral-7b"
   ```

Dependencies (Part 2 additions):
```
pip install pillow transformers timm sentencepiece
```
LLaVA checkpoints also benefit from `accelerate` + `bitsandbytes` for memory efficiency.

> **Fuyu + transformers >=4.37 note**: Fuyu checkpoints require a transformers build that exposes the custom config/model classes. When transformers is newer than your PyTorch wheel (e.g., torch 2.0.x), it may refuse to import because `torch.utils._pytree.register_pytree_node` is missing. The script automatically aliases `_register_pytree_node` to the new name so you can keep working, but the long-term fix is to upgrade torch/torchvision/torchaudio to >=2.1.

> **Cache cleanup tip**: Hugging Face caches and temporary RGB renders can fill disks quickly. Use `du -sh ~/.cache/* | sort -h` (or `du -sh ~/.cache/huggingface/*`) to list the heaviest directories, then prune with commands such as `rm -rf ~/.cache/huggingface/hub/*` or `rm -rf part2_multimodal/out/images/*` once artifacts are backed up. Always double-check paths before deleting.

---

## Part 3 — AKS Deployment (Metrics → LLM → JSON Verdict)

This repo includes a minimal blueprint to containerize the deciders (Part 1/2) and run them on AKS via a tiny FastAPI wrapper.

What’s in part3_aks/
- part3_aks/api_server.py — FastAPI that shells out to existing CLI deciders.
- part3_aks/Dockerfile + startup_refresh.sh — build/runtime helpers.
- part3_aks/requirements-part3.txt — API deps.
- part3_aks/k8s/ — example manifests (namespace, secret, configmap, deployment, service, hpa).
- part3_aks/README.md — fuller instructions (see that file for details).
 - part3_aks/DECIDER_CMD — mounted config map template (per-request read) plus DECIDER_TIMEOUT_SECONDS env var for safety.

Quick build & push
```bash
# from repo root
export IMAGE_NAME=bowlqa-decider IMAGE_TAG=v0.1.1 ACR_NAME=stocksacr
docker build -t $ACR_NAME.azurecr.io/$IMAGE_NAME:$IMAGE_TAG -f part3_aks/Dockerfile .
docker push $ACR_NAME.azurecr.io/$IMAGE_NAME:$IMAGE_TAG
```

Apply manifests (example)
```bash
kubectl apply -f part3_aks/k8s/namespace.yaml
kubectl apply -f part3_aks/k8s/secret-example.yaml   # or create your own docker-registry secret
kubectl apply -f part3_aks/k8s/configmap.yaml
kubectl apply -f part3_aks/k8s/deployment.yaml
kubectl apply -f part3_aks/k8s/service.yaml
# optional
kubectl apply -f part3_aks/k8s/hpa.yaml
```

Runtime DECIDER_CMD updates (recommended)
- The deployment mounts a ConfigMap file at /etc/bowlqa/DECIDER_CMD and api_server reads that file per-request.
- To update the command without restarting pods, create/update the ConfigMap from a local file:
```bash
kubectl -n bowlqa create configmap bowlqa-decider-config \
  --from-file=DECIDER_CMD=./DECIDER_CMD \
  --dry-run=client -o yaml | kubectl apply -f -
```
- Verify the mounted file in a running pod:
```bash
POD=$(kubectl -n bowlqa get pods -l app=bowlqa-decider -o jsonpath='{.items[0].metadata.name}')
kubectl -n bowlqa exec "$POD" -- cat /etc/bowlqa/DECIDER_CMD
```
New /decide requests will use the updated command immediately (no pod restart required).

Additional tips
- GPU node pool setup: run `az aks nodepool add --cluster-name <cluster> --name gpupool --node-vm-size Standard_NC4as_T4_v3 --node-count 1 --aks-custom-headers EnableNvidiaDriver=True --labels gpu=true` and install the NVIDIA device plugin so `nvidia.com/gpu` resources are available. Taint/toleration or nodeSelector (`gpu=true`) should align with the deployment sample.
- Deployment resources: ensure `deployment.yaml` requests/limits `nvidia.com/gpu: "1"`, sets `nodeSelector: gpu: "true"`, and injects `DECIDER_TIMEOUT_SECONDS=1200` for longer-running decisions.
- Observability: `kubectl -n bowlqa describe pod <pod>` and `kubectl -n bowlqa logs -f deploy/bowlqa-decider` now surface `[decide] starting cmd...`/`finished rc=0`. Use `kubectl -n bowlqa exec <pod> -- python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"` to confirm the pod sees a GPU and that the CUDA-enabled torch wheel is working. Also monitor `kubectl -n bowlqa get events` and add Azure Monitor/Prometheus annotations if you need scraping/alerts.
- First-call latency: the HF shard download + bitsandbytes quantized load can take 30–120s, so require client timeouts (`curl --max-time 120`) or raise `DECIDER_TIMEOUT_SECONDS` when you need longer decisions.
- Verification: port-forward the pod or service and run the `/decide` curl from inside the cluster to reproduce the JSON verdict (see `part3_aks/README.md` for the `curl --max-time 120` sample). Keep an eye on readiness/liveness probe status while you exercise `/decide`.
- Security/safety: protect `/decide` with auth/rate limits, request size limits, and allowlists before exposing the service.

Notes
- If you had used an env var for DECIDER_CMD, updating the ConfigMap would require a pod restart; the mounted-file approach avoids that.
- See part3_aks/README.md for startup-refresh and env details.

---

## Helpful References
- `project_overview.md` — exhaustive explanation of every script, how they interconnect, and glossary entries (RAG, LoRA, QLoRA, etc.).
- `accelerate_config.md` — how to configure the Hugging Face Accelerate launcher for single-GPU use.
- `part2_multimodal/README.md` — quick notes specific to the multimodal experiments.

This structure lets you start with interpretable metrics + text LLMs, then graduate to multimodal perception without losing your previous work. Happy experimenting!
