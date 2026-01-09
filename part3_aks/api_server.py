"""Minimal FastAPI wrapper that shells out to the existing decider CLIs.

This keeps the serving layer thin: Kubernetes manages the pod, and the container runs a small
HTTP service that delegates to the same Python scripts you already use locally (Part 1/2).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


DEFAULT_DECIDER_CMD = "python part1_text_llm/model_decider.py {metrics_json} --sample-name {sample_name} --model mistralai/Mistral-7B-Instruct-v0.3"


def get_decider_cmd_env() -> str:
    # Prefer a mounted file (ConfigMap volume) for live updates; fallback to env var and default.
    file_path = os.getenv("DECIDER_CMD_FILE")
    if file_path:
        try:
            from pathlib import Path

            p = Path(file_path)
            if p.is_file():
                return p.read_text().strip()
        except Exception:
            pass
    return os.getenv("DECIDER_CMD", DEFAULT_DECIDER_CMD)


def get_decider_timeout_seconds() -> int:
    try:
        return int(os.getenv("DECIDER_TIMEOUT_SECONDS", "1200"))
    except Exception:
        return 1200


class DecideRequest(BaseModel):
    metrics_json: str = Field(..., description="Path to metrics JSON (local or mounted).")
    sample_name: Optional[str] = Field(None, description="Sample name when metrics_json has multiple samples.")
    image: Optional[str] = Field(None, description="Optional image path for multimodal deciders.")
    extra_args: Optional[str] = Field(None, description="Additional CLI args to append to the decider command.")


class DecideResponse(BaseModel):
    command: str
    returncode: int
    stdout: str
    stderr: str


app = FastAPI(title="Bowl QA Decider", version="0.1.0")


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


def build_command(payload: DecideRequest) -> str:
    cmd_template = get_decider_cmd_env()
    cmd = cmd_template.format(
        metrics_json=payload.metrics_json,
        sample_name=payload.sample_name or "",
        image=payload.image or "",
    )
    if payload.extra_args:
        cmd = f"{cmd} {payload.extra_args}"
    return cmd


@app.post("/decide", response_model=DecideResponse)
def decide(req: DecideRequest) -> DecideResponse:
    cmd = build_command(req)
    try:
        timeout_s = get_decider_timeout_seconds()
        print(f"[decide] starting cmd (timeout={timeout_s}s): {cmd}", flush=True)
        proc = subprocess.run(
            cmd,
            shell=True,
            check=False,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
    except Exception as exc:  # noqa: BLE001
        if isinstance(exc, subprocess.TimeoutExpired):
            raise HTTPException(
                status_code=504,
                detail={
                    "command": cmd,
                    "error": f"Decider timed out after {get_decider_timeout_seconds()}s",
                    "stdout": getattr(exc, "stdout", "") or "",
                    "stderr": getattr(exc, "stderr", "") or "",
                },
            ) from exc
        raise HTTPException(status_code=500, detail=f"Failed to run decider: {exc}") from exc

    if proc.returncode != 0:
        raise HTTPException(
            status_code=502,
            detail={
                "command": cmd,
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            },
        )

    print(f"[decide] finished rc={proc.returncode}", flush=True)
    return DecideResponse(command=cmd, returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8080")))

