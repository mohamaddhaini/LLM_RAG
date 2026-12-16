---
name: index-consistency-check
description: Check whether this project's saved RAG index is consistent with its SOP rules and retrieval configuration, without running models.
---

# Index consistency check

Use for requests to check a saved RAG index against its source rules and retrieval configuration. Follow the project's applicable AGENTS.md instructions; this skill does not replace RAG review orchestration.

1. Identify the requested rules file and index directory. Default to `sop_rules.jsonl` and `part1_text_llm/rag_index/` at the repository root. Inspect the current index builder and reader for their actual formats and defaults.
2. Read the JSONL rules, `meta.json` and `config.json`. Compare full rule records and order, and compare `rule_ids` with IDs produced by the builder, including its fallback for missing IDs. Flag duplicate, missing or empty IDs and content, malformed files, missing files and differences; distinguish absent evidence from an actual mismatch.
3. Load `embeddings.npy` with NumPy using `allow_pickle=False`. Check it is a nonempty two-dimensional numeric array, that row count matches metadata, and that values are finite. Check vector norms against the builder's normalization behavior; report dimension and anomalies. Never execute model code to infer an expected dimension.
4. Compare the configured embedding model with the reader's selection and fallback behavior. Report the actual configured name and any mismatch or missing configuration. A matching name or dimension alone cannot prove which model generated the saved vectors or that vectors match the current text.
5. Report checked paths, counts, dimensions, findings and limitations, with a useful next action. Do not claim semantic correctness or provenance without evidence. Default to read-only CPU checks; do not download or load models, rebuild the index, or change artifacts unless explicitly requested.
