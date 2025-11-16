#!/usr/bin/env python3
"""
model_decider.py
----------------
Lightweight helper that hands metrics JSON to a Mistral-class model (optionally
with a LoRA adapter) and parses its structured verdict.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:
    from peft import PeftModel  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    PeftModel = None


TEMPLATE = (
    "System: You are a lab QA assistant. Decide conformité for bowl-of-soil images using ONLY the provided metrics.\n"
    "Instruction: Respond with STRICT JSON containing keys verdict, reasons, confidence.\n"
    "Metrics:\n{metrics}\n"
    "Assistant:"
)


def load_metrics_payload(path: Path,
                         sample_name: Optional[str],
                         sample_index: Optional[int]) -> Tuple[Dict[str, Any], Optional[str], Optional[Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "metrics" in data and isinstance(data["metrics"], dict):
        return data["metrics"], data.get("sample_name"), data

    if isinstance(data, dict) and "samples" in data:
        samples: List[Dict[str, Any]] = data["samples"]
        if not samples:
            raise ValueError("Dataset JSON contains no samples.")

        selected = None
        if sample_name:
            for sample in samples:
                if str(sample.get("sample_name")) == sample_name:
                    selected = sample
                    break
            if selected is None:
                avail = [str(s.get("sample_name")) for s in samples[:10]]
                raise ValueError(f"Sample '{sample_name}' not found. First available names: {avail}")
        elif sample_index is not None:
            if sample_index < 0 or sample_index >= len(samples):
                raise IndexError(f"Sample index {sample_index} out of range (0..{len(samples)-1}).")
            selected = samples[sample_index]
        else:
            raise ValueError("Dataset JSON detected. Provide --sample-name or --sample-index.")

        metrics = selected.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError("Selected sample is missing 'metrics' dictionary.")
        return metrics, selected.get("sample_name"), selected

    if isinstance(data, dict):
        return data, data.get("sample_name"), data

    raise ValueError("Metrics JSON must contain a dictionary, a 'metrics' field, or a 'samples' list.")


def extract_json_from_text(text: str) -> Optional[str]:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for idx in range(start, len(text)):
        char = text[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:idx + 1]
    return None


def load_model(model_name: str, lora_dir: Optional[str]):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {"device_map": "auto"}
    use_4bit = False
    try:
        import bitsandbytes  # noqa: F401

        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["quantization_config"] = quant_cfg
        use_4bit = True
    except Exception:
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if lora_dir:
        if PeftModel is None:
            raise RuntimeError("peft is required to load LoRA adapters but is not installed.")
        model = PeftModel.from_pretrained(model, lora_dir)

    model.eval()
    return model, tokenizer


def generate_completion(model, tokenizer, prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        do_sample=temperature > 0,
    )
    if gen_kwargs["do_sample"]:
        gen_kwargs["temperature"] = max(temperature, 1e-6)
        gen_kwargs["top_p"] = top_p

    with torch.no_grad():
        output = model.generate(**inputs, **gen_kwargs)

    generated = output[0][inputs["input_ids"].shape[-1]:]
    completion = tokenizer.decode(generated, skip_special_tokens=True)
    return completion.strip()


def main():
    ap = argparse.ArgumentParser(description="Model-only conformité decision helper.")
    ap.add_argument("metrics_json", help="Path to the metrics JSON for a single sample.")
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3",
                    help="Base model checkpoint.")
    ap.add_argument("--lora_dir", default=None, help="Optional directory containing LoRA adapters.")
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--sample-name", default=None, help="When passing a dataset JSON, select a sample by name.")
    ap.add_argument("--sample-index", type=int, default=None, help="When passing a dataset JSON, select a sample by index.")
    args = ap.parse_args()

    metrics_path = Path(args.metrics_json)
    metrics, sample_name, sample_payload = load_metrics_payload(metrics_path, args.sample_name, args.sample_index)
    prompt = TEMPLATE.format(metrics=json.dumps(metrics, ensure_ascii=False))

    model, tokenizer = load_model(args.model, args.lora_dir)
    completion = generate_completion(
        model,
        tokenizer,
        prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    json_blob = extract_json_from_text(completion)

    payload: Dict[str, Any] = {
        "metrics_file": args.metrics_json,
    }
    if sample_name:
        payload["sample_name"] = sample_name
    if sample_payload and isinstance(sample_payload, dict):
        provenance = sample_payload.get("provenance")
        if provenance:
            payload["provenance"] = provenance

    if json_blob:
        try:
            decision = json.loads(json_blob)
            payload["decision"] = decision
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return
        except Exception:
            pass

    payload["error"] = "json_parse_failed"
    payload["raw"] = completion.strip()
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
