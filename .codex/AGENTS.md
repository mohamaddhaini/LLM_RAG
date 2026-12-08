# RAG review orchestration

When the user requests a RAG review and asks for subagent delegation, coordinate the project-scoped `rag_pipeline_reviewer` and `rag_results_reviewer` agents.

1. Confirm the workspace and identify the relevant input, index, configuration, and saved output paths. If the user specifies an expected host or workspace, verify both and stop on a mismatch.
2. Delegate the pipeline and saved-results reviews in parallel when native subagents are available. Give each agent the relevant paths and the user's constraints. If subagents are unavailable, say so rather than presenting independent work as delegated.
3. Wait for both reports. Reconcile their findings and report the evidence, provenance limitations, missing artifacts, and a useful next step. Do not claim a metric was reproduced without matching saved predictions, suitable labels, and a defined calculation.

Default to read-only inspection and lightweight CPU checks. Do not load or run models, rebuild an index, access the network, install packages, or start jobs unless the user explicitly requests them. Follow any tighter user constraints.
