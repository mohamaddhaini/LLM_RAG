#!/usr/bin/env python3
"""
llava_decider.py
----------------
Run a multimodal (image + text) model such as LLaVA-1.6 Mistral-7B on a bowl-of-soil image, optionally
providing the structured metrics as extra textual context, and parse the JSON verdict.

Example:

python llava_decider.py \
    --image out/images/23-123380-03_1.png \
    --metrics-json out/dataset_metrics.json \
    --sample-name "23-123380-03 1" \
    --model adept/fuyu-8b
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from PIL import Image

try:
    import torch.utils._pytree as _torch_pytree

    if hasattr(_torch_pytree, "_register_pytree_node") and not hasattr(_torch_pytree, "register_pytree_node"):
        def _register_wrapper(*args, **kwargs):
            kwargs.pop("serialized_type_name", None)
            kwargs.pop("serialized_context", None)
            return _torch_pytree._register_pytree_node(*args, **kwargs)

        _torch_pytree.register_pytree_node = _register_wrapper  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForVision2Seq,
    AutoProcessor,
)

try:
    from transformers import FuyuConfig, FuyuForCausalLM  # type: ignore

    AutoConfig.register("fuyu", FuyuConfig, exist_ok=True)
    AutoModelForCausalLM.register(FuyuConfig, FuyuForCausalLM, exist_ok=True)
    HAS_FUYU = True
except Exception:  # noqa: BLE001
    FuyuConfig = None  # type: ignore
    FuyuForCausalLM = None  # type: ignore
    HAS_FUYU = False

try:
    from llava.mm_utils import Kollava  # type: ignore  # noqa: F401
    from llava.model.language_model.llava_next import (  # type: ignore
        LlavaNextConfig,
        LlavaNextForConditionalGeneration,
        LlavaNextProcessor,
    )
    HAS_LLAVA_NEXT = True
except Exception:  # noqa: BLE001
    LlavaNextForConditionalGeneration = None
    LlavaNextProcessor = None
    HAS_LLAVA_NEXT = False

DEFAULT_METRICS_PATH = Path(__file__).resolve().parent / "out" / "dataset_metrics.json"

SYSTEM_TEMPLATE = (
    "You are a lab QA assistant. Look at the provided bowl/core image and decide conformité. "
    "Use any metrics context faithfully. Respond with STRICT JSON having the keys "
    "`verdict`, `reasons`, and `confidence` (0..1)."
)


def load_metrics(metrics_json: Optional[Path], sample_name: Optional[str], inline_metrics: Optional[str]) -> Optional[Dict[str, Any]]:
    if inline_metrics:
        return json.loads(inline_metrics)
    if not metrics_json:
        return None
    if not metrics_json.exists():
        raise FileNotFoundError(metrics_json)
    with metrics_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "samples" in data:
        if not sample_name:
            raise ValueError("Provide --sample-name when metrics JSON contains multiple samples.")
        for sample in data["samples"]:
            if str(sample.get("sample_name")) == sample_name:
                return sample.get("metrics")
        raise ValueError(f"Sample '{sample_name}' not found in {metrics_json}")
    return data.get("metrics", data)


def build_prompt(metrics: Optional[Dict[str, Any]]) -> str:
    if metrics:
        return SYSTEM_TEMPLATE + "\nMetrics:\n" + json.dumps(metrics, ensure_ascii=False) + "\nAnswer:"
    return SYSTEM_TEMPLATE + "\nAnswer:"


def extract_json(text: str) -> Optional[str]:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:idx + 1]
    return None


def main():
    ap = argparse.ArgumentParser(description="Run a multimodal LLaVA-style decider.")
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--model", default="liuhaotian/llava-v1.6-mistral-7b")
    ap.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_PATH,
                    help="Path to Part-2 dataset_metrics.json (optional if --metrics provided).")
    ap.add_argument("--sample-name", type=str, help="Sample name when loading from --metrics-json.")
    ap.add_argument("--metrics", type=str, help="Inline metrics JSON string (bypasses --metrics-json).")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Enable trust_remote_code for checkpoints that ship custom modeling code (e.g., Fuyu).",
    )
    args = ap.parse_args()

    if not args.image.exists():
        raise FileNotFoundError(args.image)
    metrics = load_metrics(
        args.metrics_json if args.metrics_json and args.metrics_json.exists() else None,
        args.sample_name,
        args.metrics,
    )
    prompt = build_prompt(metrics)

    model_name = args.model.lower()

    def infer_family(name: str) -> str:
        if "llava" in name:
            return "llava"
        if "fuyu" in name or name.startswith("adept/fuyu"):
            return "fuyu"
        return "vision2seq"

    family = infer_family(model_name)
    use_llava_next = HAS_LLAVA_NEXT and family == "llava"
    use_causal_lm = family == "fuyu"
    if use_causal_lm and not HAS_FUYU:
        raise RuntimeError(
            "This environment's transformers build does not expose Fuyu classes. Upgrade transformers>=4.37 or"
            " install a build that includes Fuyu support, or switch to a LLaVA checkpoint."
        )
    trust_remote_code = args.trust_remote_code or use_causal_lm

    processor = AutoProcessor.from_pretrained(
        args.model,
        trust_remote_code=trust_remote_code,
    )

    if use_llava_next:
        processor = LlavaNextProcessor.from_pretrained(args.model)
        model = LlavaNextForConditionalGeneration.from_pretrained(
            args.model,
            torch_dtype=torch.float16,
            device_map="auto",
        )
    elif use_causal_lm:
        config = AutoConfig.from_pretrained(
            args.model,
            trust_remote_code=trust_remote_code,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=trust_remote_code,
            config=config,
        )
    else:
        model = AutoModelForVision2Seq.from_pretrained(
            args.model,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=args.trust_remote_code,
        )
    model.eval()

    image = Image.open(args.image).convert("RGB")
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
        )
    generated = processor.batch_decode(output, skip_special_tokens=True)[0]

    blob = extract_json(generated)
    payload = {
        "image": str(args.image),
        "model": args.model,
        "prompt": prompt,
        "raw": generated.strip(),
    }
    if metrics:
        payload["metrics"] = metrics

    if blob:
        try:
            payload["decision"] = json.loads(blob)
        except Exception as exc:
            payload["error"] = f"json_parse_failed: {exc}"
    else:
        payload["error"] = "json_braces_not_found"

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
