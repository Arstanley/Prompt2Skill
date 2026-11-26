# Frozen reviewer-pilot sources

One seed (0); all sources use their train split. Each retained pool has 850 reflection, 600 acceptance/development and 150 final-selection items.

| Task / pool | Source | Revision | Retained | Target-overlap exclusions | Other exclusions |
|---|---|---|---:|---:|---:|
| searchqa / proxy | openaccess-ai-collective/jeopardy | `4caf365b37b5fd77e78f2da47ba76a0e603049bf` | 1600 | 11 | 0 |
| searchqa / oracle | lucadiliello/searchqa | `c1a979068ba118d85467179b704031d113d689cc` | 1600 | 0 | 0 |
| squad / proxy | allenai/sciq | `2c94ad3e1aafab77146f384e23536f97a4849815` | 1600 | 0 | 319 |
| squad / oracle | rajpurkar/squad | `7b6d24c440a36b6815f21b70d25016731768db1f` | 1600 | 0 | 978 |

P2S/proxy and GEPA/proxy use the identical retained proxy pools; the few-shot baseline uses four frozen reflection examples from those pools. The P2S/training reference uses the oracle pool. Direct and one-shot construction receive no dataset examples. Counts cover the prefix inspected until 1,600 disjoint items were admitted, not every row in the archived raw download. Every admitted item has a source-row offset and content hash. All model-exposed requests are archived. Exclusion uses only target inputs, never target answers.

The full source training split is used for SearchQA because the project-local training subset contains only 400 items. Project-held-out questions are excluded even when present in the source repository's train split. Zero post-exclusion lexical flags do not rule out semantic variants, shared source domains, or pretraining exposure.
