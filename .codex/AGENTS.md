# RAG review orchestration

When the user requests a RAG review, coordinate the project-scoped `rag_pipeline_reviewer` and `rag_results_reviewer` agents, subject to higher-priority instructions and tool availability.

1. Confirm the workspace and identify the relevant input, index, configuration, and saved output paths. If the user specifies an expected host or workspace, verify both and stop on a mismatch.
2. Invoke both configured agents by name in parallel when native subagents are available. Give each agent the relevant paths and the user's constraints; do not duplicate their instructions in launch prompts or override their configured model or reasoning without a user request. If delegation is unavailable or prohibited, say so rather than presenting independent work as delegated.
3. Wait for both reports and report whether each completed. Reconcile their findings and report the evidence, provenance limitations, missing artifacts, and a useful next step. Do not claim a metric was reproduced without matching saved predictions, suitable labels, and a defined calculation.

Default to read-only inspection and lightweight CPU checks. Do not load or run models, rebuild an index, access the network, install packages, or start jobs unless the user explicitly requests them. Follow any tighter user constraints.
