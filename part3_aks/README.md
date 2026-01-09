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
export IMAGE_TAG=v0.1.1
export ACR_NAME=stocksacr

docker build -t $ACR_NAME.azurecr.io/$IMAGE_NAME:$IMAGE_TAG -f part3_aks/Dockerfile .
#login to acr then push
docker push $ACR_NAME.azurecr.io/$IMAGE_NAME:$IMAGE_TAG
```
### Remove Unused Containers, Images, and Volumes, remove cached files, build docker restarts
docker system prune --volumes --all -f

### delete an image
az acr repository delete --name $ACR_NAME --resource-group stocks --image $IMAGE_NAME:$IMAGE_TAG --yes

The Dockerfile runs `startup_refresh.sh` by default (`RUN_REFRESH=true`). Set `RUN_REFRESH=false`
at deploy time (env var) to skip the data refresh if you pre-bake artifacts or mount them separately. The
v0.1.1 image now ships a CUDA-enabled PyTorch wheel (cu121) and installs `curl` so the container can
verify outbound access before it shells out to HuggingFace.

## Kubernetes Manifests

```bash
kubectl -n bowlqa create secret generic bowlqa-azure-sp \
  --from-literal=AZURE_CLIENT_ID="$AZURE_CLIENT_ID" \
  --from-literal=AZURE_CLIENT_SECRET="$AZURE_CLIENT_SECRET" \
  --from-literal=AZURE_TENANT_ID="$AZURE_TENANT_ID" \
  --dry-run=client -o yaml | kubectl apply -f -

```

Edit the placeholders in `part3_aks/k8s/*.yaml`:

- `namespace.yaml` — choose a namespace (e.g., `bowlqa`).
- `secret-example.yaml` — replace `youracr` with your ACR name and base64-encode credentials; or
  use `az acr login` + `kubectl create secret docker-registry ...` directly.
- `configmap.yaml` — points to the default decider command. You can swap between Part‑1
  model-only, Part‑1 RAG, or Part‑2 multimodal by editing `DECIDER_CMD`.
- `deployment.yaml` — set `image`, resource requests/limits (GPU via `nvidia.com/gpu` now required for the
  default RAG decider), node selector, and mount the .env via secret or config map.
  The example manifest now also sets `nodeSelector: gpu: "true"`, requests/limits one `nvidia.com/gpu`, and
  injects `DECIDER_TIMEOUT_SECONDS=1200` so the FastAPI layer can time out stuck subprocesses instead of
  hanging indefinitely on a blocked bitsandbytes load.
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

- Logs: `kubectl -n bowlqa logs -f deploy/bowlqa-decider` now shows `decide` lifecycle traces such as
  `[decide] starting cmd ...` and `[decide] finished rc=0`. On your first invocation the pod also logs the
  HuggingFace shard download/`bitsandbytes` load; subsequent calls reuse the cached shards and return
  quickly.
- Live health: `GET /health` (simple 200) on the service.
- Metrics: add Prometheus scraping annotations or plug in Azure Monitor per your cluster setup.
- GPU verification: `kubectl -n bowlqa exec <pod> -- python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"` should print `True` and the node’s device name (e.g. `Tesla T4`).
- `/decide` verification: `kubectl -n bowlqa exec <pod> --container=bowlqa-decider -- sh -lc 'python3 -c "import json,urllib.request; d=json.dumps({\"metrics_json\":\"/app/part1_text_llm/out/dataset_metrics.json\",\"sample_name\":\"23-123380-03 1\"}).encode(); req=urllib.request.Request(\"http://127.0.0.1:8080/decide\", data=d, headers={\"Content-Type\":\"application/json\"}); print(urllib.request.urlopen(req, timeout=600).read().decode())"'` returns the same JSON verdict we saw in the logs, proving the deployment works end-to-end.

- First-call latency: the initial model/shard download and bitsandbytes quantized load can take 30–120s; subsequent `/decide` calls are much faster thanks to cached shards.
- Expected response (abridged): `{"metrics_file":"/app/part1_text_llm/out/dataset_metrics.json","verdict":"conforme","reasons":["..."],"confidence":0.88}` — use this to quickly validate a successful call.
- Port-forward note: port-forwarding the Pod (`kubectl -n bowlqa port-forward pod/$POD 8080:8080`) targets the container directly for debugging; port-forwarding the Service (`kubectl -n bowlqa port-forward svc/bowlqa-decider 8080:80`) forwards the service port (ensure `service.yaml` maps 80 -> targetPort 8080).
- Security & client timeouts: protect `/decide` with auth/rate-limits and require callers to set a client timeout (e.g., `curl --max-time 120`) to avoid long blocking requests.

```bash
#get nodes status 
kubectl get nodes -o wide
kubectl describe node <node-name>

# port forward for debugging vs service access
#  - Pod: forwards directly to the container (useful for debugging a specific pod)
POD=$(kubectl -n bowlqa get pod -l app=bowlqa-decider -o jsonpath='{.items[0].metadata.name}')
# forward local:8080 -> pod:8080
kubectl -n bowlqa port-forward pod/$POD 8080:8080

# Example client call with a 120s client timeout to avoid long blocking requests
curl --max-time 120 -sS -X POST http://localhost:8080/decide \
  -H "Content-Type: application/json" \
  -d '{"metrics_json":"/app/part1_text_llm/out/dataset_metrics.json","sample_name":"23-123380-03 1"}'
```

## Restart Deployment
`kubectl -n bowlqa rollout status deployment/bowlqa-decider`

## Delete Deployments
`kubectl -n bowlqa delete deployment bowlqa-decider`

## Next Steps

- Harden the API (auth, rate limits).
- Add model warm-start logic and caching for repeated requests.
- Split CPU vs GPU pools and deploy separate text-only vs multimodal deciders.
- Add CI/CD (e.g., GitHub Actions) to build/push image and roll out via `kubectl` or Helm.
