# SearchQA rerun with shared framework prompts

One new construction/optimization run per solver; n=1,400, question-only containment. No across-run standard deviation.

| Solver | Corrected P2S | Status |
|---|---:|---|
| Qwen3-8B | 0.611 | complete |
| GPT-5.5 | 0.859 | complete |

Protocol version: shared-text-setup-v2. Uses a shared answer contract, setup-consistency review, keyword search fallback, and generic direct editing. Historical main-table and seed-ablation scores remain separate.
Construction starts from the task request, without the former fixed SearchQA bank or seed. Source discovery may choose a different bank or use generation.

Protocol: `paper/searchqa_shared_prompts_protocol.md`. Live artifacts: `runs/searchqa-shared-prompts/`.

Budget status: below_ceiling; account spending ceiling: $1116.04.
