#!/usr/bin/env python3
"""
query_decider.py
----------------
RAG + LLM pipeline:
  * loads metrics JSON for a sample
  * retrieves SOP snippets from the embedded index
  * prompts a Mistral-class model (optionally LoRA-tuned) to emit a JSON verdict.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline

try:
    from peft import PeftModel  # type: ignore
except Exception:  # pragma: no cover
    PeftModel = None


SYSTEM_PROMPT = (
    "You are a lab QA assistant. Use the retrieved SOP snippets to justify your decision. "
    "Do not invent new rules. Respond with STRICT JSON and no extra text."
)

OUTPUT_SPEC = (
    '{"verdict": "conforme" | "non_conforme", '
    '"reasons": [short strings], '
    '"cited_rules": [rule ids], '
    '"confidence": 0..1}'
)


def load_metrics(metrics_path: Path,
                 sample_name: Optional[str],
                 sample_index: Optional[int]) -> Tuple[Dict[str, Any], Optional[str], Optional[Dict[str, Any]]]:
    with metrics_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "metrics" in data:
        name = data.get("sample_name")
        return data["metrics"], name, data
    if isinstance(data, dict) and "samples" in data:
        samples = data["samples"]
        if not isinstance(samples, list) or not samples:
            raise ValueError("Dataset JSON contains no samples.")
        selected = None
        if sample_name:
            for item in samples:
                if str(item.get("sample_name")) == sample_name:
                    selected = item
                    break
            if selected is None:
                available = [str(item.get("sample_name")) for item in samples]
                raise ValueError(f"Sample name '{sample_name}' not found. Available: {available[:10]}...")
        elif sample_index is not None:
            if sample_index < 0 or sample_index >= len(samples):
                raise IndexError(f"Sample index {sample_index} out of range (0..{len(samples)-1}).")
            selected = samples[sample_index]
        else:
            first_name = samples[0].get("sample_name")
            raise ValueError(
                "Dataset JSON detected; please pass --sample-name or --sample-index. "
                f"First sample name: {first_name}"
            )
        metrics = selected.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError("Selected sample is missing 'metrics' dictionary.")
        return metrics, selected.get("sample_name"), selected
    if isinstance(data, dict):
        return data, data.get("sample_name"), data
    raise ValueError("Metrics JSON must contain a dictionary, a 'metrics' field, or a 'samples' list.")


def load_index(index_dir: Path) -> Dict[str, Any]:
    embeddings_path = index_dir / "embeddings.npy"
    meta_path = index_dir / "meta.json"
    config_path = index_dir / "config.json"

    if not embeddings_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Index files not found in {index_dir}. Run build_index.py first.")

    embeddings = np.load(embeddings_path)
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    embed_model = "sentence-transformers/all-MiniLM-L6-v2"
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
            embed_model = cfg.get("embed_model", embed_model)

    return {"embeddings": embeddings, "meta": meta, "embed_model": embed_model}


def retrieve(rules_meta: Sequence[dict],
             embeddings: np.ndarray,
             embed_model_name: str,
             metrics: Dict[str, Any],
             top_k: int) -> List[dict]:
    model = SentenceTransformer(embed_model_name)
    query_text = json.dumps(metrics, ensure_ascii=False)
    query_vec = model.encode(
        [query_text],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]
    scores = embeddings @ query_vec
    idxs = np.argsort(scores)[-top_k:][::-1]
    retrieved = []
    for idx in idxs:
        rule = dict(rules_meta[idx])
        rule["score"] = float(scores[idx])
        retrieved.append(rule)
    return retrieved


def build_prompt(metrics: Dict[str, Any], rules: List[dict]) -> str:
    rules_formatted = []
    for rule in rules:
        rid = rule.get("id", "?")
        title = rule.get("title", "")
        content = rule.get("content", "")
        rules_formatted.append(f"{rid} ({title}): {content}")
    rules_text = "\n".join(rules_formatted) if rules_formatted else "No rules retrieved."

    prompt = (
        f"System: {SYSTEM_PROMPT}\n"
        f"Metrics:\n{json.dumps(metrics, ensure_ascii=False)}\n\n"
        f"Retrieved rules:\n{rules_text}\n\n"
        f"Output JSON exactly as:\n{OUTPUT_SPEC}"
    )
    return prompt


def build_generator(model_name: str, lora_dir: Optional[str]):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in this environment. "
            "This decider loads Mistral in 4-bit via bitsandbytes and requires an NVIDIA GPU. "
            "On AKS, ensure the pod requests 'nvidia.com/gpu: 1', the NVIDIA device plugin is installed, "
            "and the container uses a CUDA-enabled PyTorch build."
        )

    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.float16,
        quantization_config=quant_cfg,
    )
    if lora_dir:
        if PeftModel is None:
            raise RuntimeError("peft is required to load LoRA adapters but is not installed.")
        model = PeftModel.from_pretrained(model, lora_dir)

    return pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        pad_token_id=tokenizer.pad_token_id,
    )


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
    ap = argparse.ArgumentParser(description="RAG-based conformité decision helper.")
    ap.add_argument("metrics_json", help="Metrics JSON path.")
    ap.add_argument("--index-dir", default="rag_index", help="Directory produced by build_index.py")
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    ap.add_argument("--lora_dir", default=None)
    ap.add_argument("--k", type=int, default=3, help="Number of rules to retrieve")
    ap.add_argument("--sample-name", default=None, help="When passing a dataset JSON, select a sample by name.")
    ap.add_argument("--sample-index", type=int, default=None, help="When passing a dataset JSON, select a sample by index.")
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=0.9)
    args = ap.parse_args()

    metrics, sample_name, sample_payload = load_metrics(Path(args.metrics_json), args.sample_name, args.sample_index)
    index = load_index(Path(args.index_dir))
    retrieved_rules = retrieve(
        index["meta"],
        index["embeddings"],
        index["embed_model"],
        metrics,
        args.k,
    )

    prompt = build_prompt(metrics, retrieved_rules)
    generator = build_generator(args.model, args.lora_dir)
    outputs = generator(
        prompt,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.temperature > 0,
        temperature=max(args.temperature, 1e-6),
        top_p=args.top_p,
        eos_token_id=generator.tokenizer.eos_token_id,
    )
    generated_text = outputs[0]["generated_text"]
    completion = generated_text[len(prompt):] if generated_text.startswith(prompt) else generated_text
    blob = extract_json(completion)

    payload: Dict[str, Any] = {
        "metrics_file": args.metrics_json,
        "retrieved_rules": retrieved_rules,
    }
    if sample_name:
        payload["sample_name"] = sample_name
    if sample_payload and isinstance(sample_payload, dict):
        provenance = sample_payload.get("provenance")
        if provenance:
            payload["provenance"] = provenance

    if blob:
        try:
            decision = json.loads(blob)
            payload.update(decision)
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return
        except Exception:
            pass

    payload["error"] = "json_parse_failed"
    payload["raw"] = completion.strip()
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

