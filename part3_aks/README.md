# Part 3 — AKS Deployment (Metrics → LLM → JSON Verdict)

This folder provides a minimal blueprint to containerize the existing deciders (Part 1/2) and
deploy them to Azure Kubernetes Service (AKS). The goal is to expose a small HTTP API that accepts
`metrics_json` + `sample_name` (and optionally an image) and returns the model’s JSON verdict.

## Components

- `api_server.py` — FastAPI wrapper that shells out to the existing CLI deciders.
- `Dockerfile` — Builds a runnable image that contains the whole repo and exposes the FastAPI app.
- `requirements-part3.txt` — Extra deps for the API layer only (FastAPI + Uvicorn).
- `k8s/` — Example manifests (namespace, secrets, deployment, service, HPA). Copy and adjust for
  your environment before applying.
- `startup_refresh.sh` — Optional startup hook that mounts/downloads Azure data (using your `.env`),
  regenerates metrics + RAG index + multimodal assets so the API always uses the latest dataset.

## Prerequisites

- AKS cluster + node pool sized for your model (GPU if running LLaVA/Fuyu; CPU can serve smaller
  text-only flows).
- Azure Container Registry (ACR) for hosting the image.
- `.env` (ignored by git) with your dataset/cluster secrets; `.env.template` at repo root lists the
  required keys.
- Kubectl context pointed at the target AKS cluster.

## Build and Push

```bash
# From repo root
export IMAGE_NAME=bowlqa-decider
export IMAGE_TAG=v0.1.0
export ACR_NAME=youracr

docker build -t $ACR_NAME.azurecr.io/$IMAGE_NAME:$IMAGE_TAG -f part3_aks/Dockerfile .
docker push $ACR_NAME.azurecr.io/$IMAGE_NAME:$IMAGE_TAG
```

The Dockerfile runs `startup_refresh.sh` by default (`RUN_REFRESH=true`). Set `RUN_REFRESH=false`
at deploy time (env var) to skip the data refresh if you pre-bake artifacts or mount them separately.

## Kubernetes Manifests

Edit the placeholders in `part3_aks/k8s/*.yaml`:

- `namespace.yaml` — choose a namespace (e.g., `bowlqa`).
- `secret-example.yaml` — replace `youracr` with your ACR name and base64-encode credentials; or
  use `az acr login` + `kubectl create secret docker-registry ...` directly.
- `configmap.yaml` — points to the default decider command. You can swap between Part‑1
  model-only, Part‑1 RAG, or Part‑2 multimodal by editing `DECIDER_CMD`.
- `deployment.yaml` — set `image`, resource requests/limits (GPU via `nvidia.com/gpu` if needed),
  and mount the .env via secret or config map.
- `service.yaml` — ClusterIP with port 8080 by default.
- `hpa.yaml` — optional autoscaling based on CPU utilization.

Apply in order:

```bash
kubectl apply -f part3_aks/k8s/namespace.yaml
kubectl apply -f part3_aks/k8s/secret-example.yaml   # or create your own docker-registry secret
kubectl apply -f part3_aks/k8s/configmap.yaml
kubectl apply -f part3_aks/k8s/deployment.yaml
kubectl apply -f part3_aks/k8s/service.yaml
# Optional
kubectl apply -f part3_aks/k8s/hpa.yaml
```

### Updating DECIDER_CMD at runtime (ConfigMap file mount — recommended)

You have applied the code + Deployment change to read DECIDER_CMD from a mounted file (env var `DECIDER_CMD_FILE` pointing at `/etc/bowlqa/DECIDER_CMD`). With this setup you can update the command without restarting pods.

2) Create / update the ConfigMap from your local file (populates the file inside the container):
```bash
# Create or update the ConfigMap from a local DECIDER_CMD file
kubectl -n bowlqa create configmap bowlqa-decider-config \
  --from-file=DECIDER_CMD=./DECIDER_CMD \
  --dry-run=client -o yaml | kubectl apply -f -
```

3) Verify the file inside the running pod and confirm new requests use the updated command:
```bash
# Get a pod name
POD=$(kubectl -n bowlqa get pods -l app=bowlqa-decider -o jsonpath='{.items[0].metadata.name}')

# Inspect the mounted DECIDER_CMD file
kubectl -n bowlqa exec "$POD" -- cat /etc/bowlqa/DECIDER_CMD

# The API reads DECIDER_CMD_FILE per-request, so after updating the ConfigMap
# new /decide requests will use the new command without restarting the pod.
```

Notes:
- If you had instead used an env var for DECIDER_CMD, updating the ConfigMap would require a pod restart/rollout to take effect. With the mounted-file approach above, no restart is needed for new requests.
- You can still override the command per-request if you enable the request-level `decider_cmd` field in the API payload.

## Selecting the Decider

The API shells out to the CLI deciders. Control the command with the `DECIDER_CMD` env var (set in
`configmap.yaml`). Use the placeholders below; they will be expanded by the API:

- `{metrics_json}` — path to metrics JSON.
- `{sample_name}` — sample name.
- `{image}` — image path (Part‑2 only).

Examples:

- Part‑1 model-only LoRA:  
  `python part1_text_llm/model_decider.py {metrics_json} --sample-name {sample_name} --model mistralai/Mistral-7B-Instruct-v0.3 --lora_dir lora_bowlqa`

- Part‑1 RAG:  
  `python part1_text_llm/query_decider.py {metrics_json} --sample-name {sample_name} --index-dir part1_text_llm/rag_index`

- Part‑2 multimodal:  
  `python part2_multimodal/multimodal_decider.py --image {image} --metrics-json {metrics_json} --sample-name {sample_name}`

## Secrets and Config

- Keep real values in `.env` (ignored by git); mount it as a secret or bake key/value pairs into a
  Kubernetes Secret and project them as env vars. The example `deployment.yaml` shows how to mount
  both a `.env` file (via secret) and inline env vars.
- If you rely on Azure identity to read data from Blob/Datastore, mount the needed credentials or
  use managed identity on the node pool.

## Observability

- Logs: `kubectl -n bowlqa logs -f deploy/bowlqa-decider`
- Live health: `GET /health` (simple 200) on the service.
- Metrics: add Prometheus scraping annotations or plug in Azure Monitor per your cluster setup.

## Next Steps

- Harden the API (auth, rate limits).
- Add model warm-start logic and caching for repeated requests.
- Split CPU vs GPU pools and deploy separate text-only vs multimodal deciders.
- Add CI/CD (e.g., GitHub Actions) to build/push image and roll out via `kubectl` or Helm.
