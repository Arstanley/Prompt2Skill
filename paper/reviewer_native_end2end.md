# Native discovery-first executed P2S experiments

These are separate from the earlier benchmark-development adaptation pilots. Each native Data Agent starts from the task description with no examples or supplied training datasets; its discovered workspace is source/overlap-audited before the native modeling agent runs. The native modeling agent prepares/calibrates a TaskPackage, chooses a native optimizer policy, and selects a scored skill without benchmark test results. SQL/Python execution is an adapter; native operators and policies are unchanged.

| Benchmark | Full dev items | Direct (%) | End-to-end P2S (%) |
|---|---:|---:|---:|
| bird | 500 | 0.80 | 10.20 +/- 1.00 (3 independent runs) |
| dabench | 257 | 22.18 | 71.08 +/- 1.84 (3 independent runs) |

## Retrieved Proxy Data

This table lists successful recorded bulk retrievals/downloads, not search results or previews. Retrieved sources may subsequently be excluded; each workspace DATASET_NOTES.md and per-item metadata describe the actual derivations. Accepted item counts refer to the Data Agent output, before modeling filters.

| Run | Accepted items | Retrieved training sources (revision prefix) | Native rollouts |
|---|---:|---|---:|
| sql-r1 | 95 | b-mc2/sql-create-context @ 9d80a6a118b8 | 60 |
| sql-r2 | 69 | EuricoGVP/spider_sql_complete @ b5a1b94bd351; Rathan/wikisql @ a31d3736306e | 320 |
| sql-r3 | 63 | Rathan/wikisql @ a31d3736306e; SIH/palmer-penguins @ e13dbb8b1fee; agents-course/unit4-students-scores @ 093affdb5433; mstz/heart_failure @ 57c2e1a4b3bb; mstz/wine @ 2042c73ed074; scikit-learn/iris @ 0bda0ce801be | 120 |
| csv-r1 | 66 | SIH/palmer-penguins @ e13dbb8b1fee; scikit-learn/iris @ 0bda0ce801be | 84 |
| csv-r2 | 70 | BIT/titanic-dataset @ 21bafd5434af; SIH/palmer-penguins @ e13dbb8b1fee; jason1966/alexteboul_diabetes-health-indicators-dataset @ 4a3870447f36; khoaguin/pima-indians-diabetes-database @ 3515e6998654; mstz/heart_failure @ 57c2e1a4b3bb; scikit-learn/tips @ f2cb20374e20 | 72 |
| csv-r3 | 35 | BIT/titanic-dataset @ 21bafd5434af; SIH/palmer-penguins @ e13dbb8b1fee; khoaguin/pima-indians-diabetes-database @ 3515e6998654 | 96 |

Acquisition and modeling workers are kernel-denied access to benchmark data directories; real API credentials remain in a loopback gateway, not agent environments. Protected benchmark sources and evaluation splits are denied by retrieval tools. The host hygiene auditor checks benchmark input questions and file hashes for overlap but never supplies their content or labels to an agent. Exact checks do not exclude paraphrases or pretraining contamination.

Source events, retrieved identifiers/revisions, DATASET_NOTES, agent summaries, native graph configuration/validation records, operator transport, selected-node decisions, executed traces and actual model-token/cost records are retained. Native graph validation can be reused adaptively according to the chosen existing policy; this report does not relabel it as the fresh-batch screening protocol of the earlier paper loops.

Both methods use the same final execution harness. BIRD uses read-only SQLite and official execution-result set equivalence. DABench uses real isolated Python and its strict named-answer comparator, without an LLM reformatter; missing/invalid responses and explicit 16K context-limit rejections count as failures. Other API errors halt the stage rather than being scored. Context and output-token limits are identical for Direct and P2S. No untouched hidden-test leaderboard claim is made.

Direct here uses only the raw user task description, unlike the short handcrafted instructions in the earlier adaptation pilots. Both the evaluated item sets and Direct prompts differ, so those percentages are not a controlled comparison. Gains can include output-format compliance as well as reasoning or execution reliability; no causal rule ablation is claimed.
