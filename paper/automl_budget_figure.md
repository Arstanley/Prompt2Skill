# NLP AutoML rollout-budget figure

**September 24 update:** the newly authorized experiment has now completed
all sixteen evaluations. Its measured two-method curves are in
`../figures/automl_budget/training_data_sweep.pdf`, with LaTeX in
`automl_budget_sweep.tex` and results in `automl_budget_results.md`.
The new x-axis is labeled training examples, including development data;
rollout counts and fine-tuning compute are logged separately. The remainder
of this document describes the earlier endpoint-only diagnostic.

Requested view: two panels (MCoNaLa-ja and Temporal), with P2S and modified
Prompt2Model performance curves against training budget.

The archive cannot supply those curves. It contains final test predictions
for three P2S runs and one modified Prompt2Model run per task. P2S ledgers
record total construction rollouts, but there are no per-budget test
evaluations. The baseline has training-loss logs and final predictions;
training loss is not the held-out ChrF++ metric. Historical runs have
different settings and must not be connected as a controlled budget sweep.

## Figure supported by the current measurements

`../figures/automl_budget/observed_endpoints.pdf` and `.png` show P2S final
run points at their recorded rollout usage. The modified Prompt2Model score
is a dashed horizontal reference, with no claim about its rollout budget.
The matching LaTeX snippet is `automl_budget_figure.tex`. This figure is kept
separate from the appendix table; it does not replace it automatically.

Reproduce with:

```bash
MPLCONFIGDIR=/tmp/autoskill-automl-mpl python scripts/plot_automl_budget.py
```

`../figures/automl_budget/data.json` includes source hashes and limitations;
`points.csv` includes the plotted endpoint measurements. The plotting script
checks archived prediction hashes against the September 23 audit and rejects
duplicate ledger references. No interpolation, smoothing, or inferred
intermediate performance is used.

## Measurements still needed for two actual curves

Choose a common budget definition before running the sweep. Solver rollout
counts alone are specific to P2S optimization and omit the baseline's
fine-tuning compute. Labeled adaptation-example count supports a data-budget
comparison; complete training compute accounting supports a compute-budget
comparison. These are different experiments and require explicit axis labels.

At predeclared budget levels, freeze both methods' selected artifacts using
development data and evaluate every artifact on the same held-out items.
Keep prompt/example access, backbone choices, and optimization settings fixed
across budget levels; report any differences between methods. Repeat the
same budget grid across seeds to estimate variability at each point. Do not
use target-test scores to choose budget levels, configurations, or artifacts.

No new training or inference was launched while preparing this figure.
The current shell's `nvidia-smi` could not communicate with the GPU driver;
a new sweep requires a verified compute endpoint in addition to the missing
measurements.
