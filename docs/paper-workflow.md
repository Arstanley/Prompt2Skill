# The paper workflow

[Prompt2Skill: *Unsupervised Skill Optimization From Natural Language Instructions*](https://arxiv.org/abs/2609.38593)
uses task setup, agentic practice-data acquisition, reflective skill edits,
paired acceptance, and a final frozen-set comparison. `p2s` runs the text
reference implementation in `prompt2skill/auto.py`; `p2s-auto` is an alias.

## Configuration

```bash
p2s runs/reading-qa \
  --prompt "Read a passage and answer its question with a short text span." \
  --solver-base-url http://127.0.0.1:8000/v1 \
  --solver-model Qwen/Qwen3-8B \
  --rounds 3 --cands 3
```

- `--solver-base-url`, `--solver-model`: endpoint and model being optimized.
- `P2S_SOLVER_API_KEY`: solver credential, supplied through the environment.
- `P2S_AGENT_MODEL`, `P2S_AGENT_BASE_URL`, `P2S_AGENT_API_KEY`: optional separate
  author/data-setup model. Without these, the solver performs both roles.
- `--reflector-base-url`, `--reflector-model`: explicit author overrides.
- `--seed-skill path/to/SKILL.md`: initialize from an existing skill. Its bytes
  are archived and checked on resume; the original remains a selection candidate.
- `--exclude-datasets id1,id2`, `--exclude-questions heldout.json`: exclude known
  held-out sources and questions supplied by an evaluation harness.
- `--rounds`, `--cands`: positive refinement limits (defaults: 5 and 5).

`.env.example` documents environment variables; it is not loaded automatically.
The default solver points to a separately running local server. A hosted
OpenAI-compatible endpoint uses the same interface. Local concurrency can be
set through `P2S_LOCAL_CONC`.

Resume an interrupted run with the same command and directory. Use a new
directory when changing the request, model, evaluator, or settings. The existing
Python state does not verify every configuration field on resume. Finalization
can be invoked again by the current CLI; do not extend refinement after viewing
selection scores or present repeated selection as an independent evaluation.

## Data roles and acceptance

The text implementation starts with 400 validated practice items and freezes
150 for final selection. Dataset search includes descriptive queries and keyword
fallback; sources are checked for schema, task fit, and seed-model answerability.
When retrieval cannot supply a usable source, bounded synthesis and target-side
consistency checks supply practice items.

Reflection uses failures to propose procedural edits. Acceptance compares each
candidate with the incumbent on the same fresh batch, excluding reflection and
selection items. For candidate-only wins `w` and incumbent-only wins `l`:

```text
z = (abs(w - l) - 1) / sqrt(w + l)   if w + l > 0, otherwise 0
acceptance eligibility: w > l and z >= 1
```

The eligible candidate with the largest net gain is accepted; ordering breaks
ties. The loop stops at its round limit or after three rounds without acceptance.
Final selection compares the prompt, seed, incumbent, and accepted checkpoints
on the frozen set. Ties prefer the prompt, then the seed.

The screening threshold is a per-candidate heuristic from the paper; it does
not provide a multiple-comparison-adjusted guarantee. Solver agreement is also
not proof that generated labels are correct.

## Outputs

| Artifact | Purpose |
| --- | --- |
| `final_skill/SKILL.md` | Selected instructions with basic skill metadata |
| `seed_skill/SKILL.md` | Initial task-derived skill |
| `state.json` | Task specification, data pools, candidates, and round history |
| `proposed-spec.json`, `setup-review-*.json` | Setup consistency review |
| `budget.jsonl` | Model usage ledger |

The Python export currently uses generic discovery metadata (`name: skill`).
Before installing it in an agent, choose a task-specific folder/name and trigger
description while preserving the evaluated instruction body. The native agent
skill's export helper provides task-specific metadata directly.

## Implementation scope

The released CLI supports exact short answers, numeric answers, and answer
containment. Its normalization is mainly suitable for English and numeric
answers. It is not a general semantic grader for essays or arbitrary code.
The native agent skill can arrange task-specific verifiers and tool-enabled
targets, but that extension has not been evaluated as a paper reproduction.

The paper covers QA, reading comprehension, mathematics, and spreadsheets. The
public generic text implementation does not by itself reproduce every domain
or historical experiment. Benchmark data and specialized experiment launchers
are not included. Some older results use earlier setup/protocol versions; see
[release notes](release-notes.md). Report the exact code version, target,
configuration, data provenance, and evaluator for new experiments.
