# Simple container for serving the decider API on AKS.

FROM python:3.10-slim

WORKDIR /app

# System deps (git optional for HF downloads)
RUN apt-get update && apt-get install -y --no-install-recommends git curl && rm -rf /var/lib/apt/lists/*

# Copy repo
COPY . /app

# Install core + API deps
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir -r part3_aks/requirements-part3.txt

ENV PORT=8080
EXPOSE 8080

# Optional: refresh metrics/index/artifacts on startup; set RUN_REFRESH=false to skip.
ENV RUN_REFRESH=false

CMD ["/bin/sh", "-c", "if [ \"$RUN_REFRESH\" = \"true\" ]; then bash part3_aks/startup_refresh.sh; fi; uvicorn part3_aks.api_server:app --host 0.0.0.0 --port 8080"]
