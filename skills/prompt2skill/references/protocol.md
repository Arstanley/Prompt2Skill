# Run artifacts and deterministic helpers

Use a dedicated directory, for example `runs/my-skill/`, outside the target's
rollout workspaces. Keep `task.json`, `items.json`, `splits.json`, versioned
candidate bodies, raw outputs, score files, gate reports, `selection.json`, and
the exported skill. A run record should identify the target model/configuration,
verifier version, candidate hashes, data sources, split seed, and execution limits.
Do not place secrets in these files.

## Items and splits

`items.json` is an array. Every item needs a unique string ID and nonempty input.
References, artifact paths, and provenance belong in additional fields used by
the task-specific evaluator:

```json
[
  {"id": "q001", "input": "Compute 7 + 5.", "reference": "12", "source": "synthetic; checked with Python"},
  {"id": "q002", "input": "Compute 9 - 4.", "reference": "5", "source": "synthetic; checked with Python"}
]
```

The two-item example documents the schema; it is too small for an optimization
run. Build enough unique validated items for all requested roles before splitting.
The helper rejects duplicate IDs, normalized duplicate inputs, and short pools.
It preserves punctuation in input keys, so `1+2` and `1-2` remain distinct.

Set `HELPER` to the absolute path of this skill's `scripts/protocol.py`.
A three-round run with 250 reflection items, 120 acceptance items per round,
and 150 frozen selection items requires at least **760** items:

```bash
python "$HELPER" split runs/my-skill/items.json \
  --reflection 250 --acceptance 120 --rounds 3 --selection 150 \
  --seed 0 --out runs/my-skill/splits.json
```

This native helper preallocates batches. The Python paper implementation starts
with 400 items and acquires fresh batches during refinement. Preallocation is a
practical host adaptation, not an exact reproduction of that acquisition schedule.
Report it. Smaller counts are allowed for a budgeted pilot; retain all three roles.
The command prints only the manifest path, not the selection IDs or references.

A local harness can read the full manifest to extract role-specific data. Feed
only reflection examples to the author. Feed only input/artifacts to fresh target
sessions. Do not print selection contents into the ongoing authoring conversation.
File partitioning enforces ID separation, not OS-level access control. Use isolated
workspaces and permissions to enforce the intended information boundary.

## Binary scores and paired acceptance

Store results as candidate-name → item-ID → boolean. These must come from saved
target outputs graded by the calibrated verifier; the helper does not call models
or grade responses. Score every candidate on the entire declared batch, matching
by ID rather than array position:

```json
{
  "seed": {"q001": false, "q002": true},
  "r0-c0": {"q002": true, "q001": true}
}
```

```bash
python "$HELPER" gate --split runs/my-skill/splits.json --round 0 \
  --incumbent seed --scores runs/my-skill/acceptance-0.json \
  --out runs/my-skill/gate-0.json
```

`--round` is zero-based. Results must contain exactly that round's IDs. The gate
computes wins `w`, losses `l`, and `z = (abs(w-l)-1)/sqrt(w+l)` (zero if there are
no disagreements). Qualification requires `w > l` and `z >= 1`. The first maximum
net-gain candidate wins; JSON insertion order is the frozen candidate order.

After a gate is recorded, mark its batch consumed in the run record. The helper
refuses to overwrite a report but cannot prevent an agent from inventing another
filename; do not treat that safeguard as a full experiment scheduler. Never reuse
an acceptance batch for a later round or tune edits against its results.

## Terminal selection

Freeze the eligible candidate list before reading selection results. Rejected
candidates are ineligible. Evaluate every eligible candidate on all selection
items and save results using the same binary-score schema.

```bash
python "$HELPER" select --split runs/my-skill/splits.json \
  --scores runs/my-skill/selection-scores.json \
  --order prompt seed r0-c0 \
  --out runs/my-skill/selection.json
```

The example assumes `r0-c0` was accepted; use the actual eligible list. Ties favor
the first name in `--order`. All scores must have exactly the frozen selection IDs.
The helper records that refinement is closed and refuses to overwrite an existing
report. The agent remains responsible for candidate eligibility, immutable skill
snapshots, and not continuing refinement after selection.

## Export

```bash
python "$HELPER" export runs/my-skill/candidates/winner.md \
  runs/my-skill/export/arithmetic-checker \
  --name arithmetic-checker \
  --description "Solve short arithmetic tasks and verify the final numeric answer."
```

Use the selected candidate's actual path. Supply its instruction body without
YAML frontmatter. Export adds valid metadata and refuses an existing destination.
Metadata describes when to discover the skill; it must not introduce new task
instructions that were absent from evaluation. If evaluation could not run,
label the report `unevaluated draft`, omit invented scores, and keep that status
visible in delivery. A failed or rejected revision can still yield a useful
baseline export; improvement is not guaranteed.
