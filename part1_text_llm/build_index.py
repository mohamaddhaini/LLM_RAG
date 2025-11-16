#!/usr/bin/env python3
"""
build_index.py
--------------
Create a lightweight embedding index over SOP/rule snippets for the RAG-based
decision mode.

Usage:
  python build_index.py sop_rules.jsonl --out-dir rag_index
"""

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


def read_rules(path: Path) -> List[dict]:
    rules = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rules.append(json.loads(line))
    if not rules:
        raise ValueError(f"No rules found in {path}")
    return rules


def main():
    parser = argparse.ArgumentParser(description="Embed SOP rules for retrieval.")
    parser.add_argument("rules_jsonl", type=Path, help="Path to sop_rules.jsonl")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2",
                        help="SentenceTransformer model used for embeddings.")
    parser.add_argument("--out-dir", type=Path, default=Path("rag_index"),
                        help="Directory to store embeddings and metadata.")
    args = parser.parse_args()

    rules = read_rules(args.rules_jsonl)
    texts = [rule.get("content", "") for rule in rules]
    ids = [rule.get("id") or f"rule_{i}" for i, rule in enumerate(rules)]


    model = SentenceTransformer(args.model)
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "embeddings.npy", embeddings)
    with (args.out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(rules, f, ensure_ascii=False, indent=2)
    with (args.out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump({"embed_model": args.model, "rule_ids": ids}, f, indent=2)

    print(f"Wrote {len(rules)} rules to {args.out_dir}")


if __name__ == "__main__":
    main()
