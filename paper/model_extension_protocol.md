# Additional solver round

## September 22 scope reduction

After stopping the full campaign, the user authorized only one run per remaining
empty text-benchmark cell. `scripts/model_extension_single_text.py` freezes the
39-cell subset in `runs/model-extension-single-text/plan.json`, skips any cell
with a validated existing repetition, and executes replicate 1 for the empty
cells. This includes 12 independent P2S optimizations. No further SpreadsheetBench
evaluations or repetitions 2/3 are scheduled. Two workers share the original
result directory and serialize table updates; every new result records its
actual GPU and endpoint configuration. Existing measurements and their
replication counts are preserved. The descriptions below document the original
matrix and unchanged per-run scientific protocol.

Requested on 2026-09-18, after the current four-solver domain-baseline round.
The exact five checkpoints and immutable Hub revisions are frozen in
`configs/model_extension.json`: Llama 3.2 1B/3B Instruct and Gemma 4 E4B/12B/31B IT.
The 12B checkpoint is **Gemma 4**, not Gemma 3. The published
[12B configuration](https://huggingface.co/google/gemma-4-12B-it/blob/main/config.json)
uses `Gemma4UnifiedForConditionalGeneration`; the other two Gemmas use
`Gemma4ForConditionalGeneration`. Both are registered in the installed vLLM
0.26.0 environment (Transformers 5.14.1). No running environment is upgraded.

## Matrix and method

Five solvers × four benchmarks × four conditions × three repetitions = **240
test evaluations**. Conditions are Direct, the existing off-the-shelf domain
skills, the existing Qwen3-32B-authored domain skills, and P2S. Baseline skill
files are reused byte-for-byte, with no new authoring or test-informed edits.
The held-out data, scorers, output limits, spreadsheet split, temperature,
three repetitions, and 40-turn spreadsheet budget match the current round.
Local servers use BF16, a 32,768-token context, and disabled thinking, with no
quantization. Model-specific native chat templates are retained. Gemma servers
load the language model only. A synthetic message checks system/user template
compatibility before the first benchmark call.

P2S text cells run three separate optimization workspaces per solver and
benchmark, using GPT-5.5 as reflector and target-model rollouts for selection.
SearchQA uses six rounds/six candidates with diagnosis mode, SQuAD five/five,
and AIME four/five. SQuAD/AIME reuse only the original prompt-derived task spec
and discovered data banks, with fresh optimization state. Exclusions of the
test datasets and questions are preserved. These are 45 new text optimization
runs, in addition to the 240 test evaluations.

The spreadsheet P2S condition transfers the same data-informed draft used in
the existing Qwen spreadsheet rows (`work/loop-sb0/skills/fsel-draft`). Its three
runs are evaluations of that fixed artifact, **not three new optimization
runs**. This distinction follows the current main-table caption and is retained
in the queue configuration. No new spreadsheet data-generation budget is added.

## Execution and budget

`scripts/model_extension.py --watch` waits until all 96 current baseline cells
are validated and their recorded workers have exited. Exited jobs alone do not
release the next round. The Qwen spreadsheet context-capacity case is counted
as incorrect, consistently with Direct/P2S, once its archived trace is verified;
see the validation correction in `paper/domain_baseline_protocol.md`.

After the gate opens, the queue retires only the exact Qwen8B server recorded
at setup, verifies GPU 1 is free, and serves one new model at a time on port
8002. Other GPU processes are left untouched. Local snapshots already contain
complete Llama 1B/3B and Gemma E4B/12B weights at the pinned revisions. Direct
Hub access to Llama currently requires authentication; the queue uses the
existing local copies. Gemma 31B will be downloaded from the official public
repository at its frozen revision when its turn arrives.

Solver evaluations run locally. P2S reflector/data-agent calls use the already
authorized personal proxy key. The **existing $1,500 total budget is shared
with the current round**, not an extra allowance. A separate guard checks actual
key spend before a billed process starts and every five seconds while it runs;
it pauses that process group at $1,450 or on lookup failure. Credentials are
inherited in memory, never saved in the queue files. Paused children and their
server are retained and must be explicitly resumed or stopped before restarting
the queue. The polling guard is not an atomic provider-side spending limit.

The queue records progress and errors under `runs/model-extension/`, preserves
partial evaluations, and only admits complete validated results to its table.
It appends the new model rows to the generated main table as results arrive.
No new model has been GPU-tested while the prerequisite round is still running.

```bash
python scripts/model_extension.py          # prepare/check the saved matrix
python scripts/model_extension.py --watch  # requires the launch environment
```
