# Overnight matched-backbone AutoML follow-up

Authorized September 24, 2026 (Pacific time): compare P2S with fine-tuning
the same 32B inference backbone, using 8B for both methods only if 32B is
too large. Three adaptation seeds are run on MCoNaLa-ja and Temporal.

Completed September 25 at 05:14 Pacific in 5 hours 11 minutes, using 32B
throughout. All twelve method/seed scores and both plain-Qwen controls
passed validation. Mean ChrF++ is 38.31/81.71 for Prompt2Model and
38.73/76.12 for P2S on MCoNaLa-ja/Temporal. The plain-Qwen controls score
37.99/69.51. All six selected fine-tuning checkpoints come from epochs
1--3, with no epoch-0 fallback. The final figure has been visually checked
and the appendix entry point now includes this matched-backbone result.

The 32B resource smoke passed on a single A100 80GB. It used 64.49 GiB
peak allocated memory with microbatches of two examples and projected
2.81 hours of training, excluding development and final evaluation. The
smoke updated throwaway adapters using the longest examples from the
Temporal reflection partition. It did not evaluate test examples. The
initial smoke receipt's `selection_data_only` flag refers to adaptation
data generally; the actual partition was reflection, as the source records.

## Frozen comparison

- Same `Qwen/Qwen3-32B` checkpoint revision
  `9216db5781bf21249d130ec9da846c4624c16137`, BF16, for both inference methods.
- P2S: reuse the three previously frozen skills per task, which were
  optimized with this exact 32B checkpoint and these exact data splits.
  Re-evaluate them with the common Transformers inference implementation.
- Prompt2Model: fixed-backbone supervised **LoRA** adaptation, not
  full-weight fine-tuning. Rank 16, alpha 32, dropout 0.05, all attention
  and MLP projections; 134,217,728 trainable parameters. AdamW at 1e-4,
  weight decay 0.01, three epochs, effective batch eight, linear decay
  with 3% warmup, gradient clipping at 1, and gradient checkpointing.
  Prompt tokens and padding are excluded from the loss; assistant output
  tags and EOS are supervised. Each seed starts from untouched base weights.
- Identical task descriptions, three demonstrations, and shared 1,000-item
  Qwen3-32B-generated pool per task. Reuse the original dataset retrieval
  outcome: retrieval and transformation ran, but retained zero examples.
  Model retrieval is disabled for this fixed-backbone variant.
- Same three development partitions: 500 reflection, 300 acceptance,
  200 selection examples. Fine-tuning uses reflection plus acceptance.
  Its best development ChrF++ selects among epochs 0, 1, 2, 3, with earlier
  epochs breaking ties. Epoch 0 permits the unchanged prompt baseline when
  adaptation hurts, analogous to P2S's prompt fallback. All trained epochs
  and selections are recorded regardless of their scores.
- Common non-thinking chat formatting and output extraction; greedy
  decoding, one beam, 512 output tokens, and an 8,192-token input guard.
  Training length guard is 2,048 tokens; no examples are silently truncated.
- Evaluate on the same 207 MCoNaLa-ja and 400 Temporal test items only
  after all twelve current adaptation artifacts are frozen. Also evaluate
  a plain-Qwen prompt-and-demonstrations control, displayed as baseline.
- Means and sample SD over the three adaptation seeds. The figure uses
  two panels, x-axis labels p2s, p2m, and baseline, no error bars and no
  footer. The baseline bar is the single plain-Qwen control score.
  Recompute every score from saved predictions, checking ordered IDs,
  references, hashes, and the adaptation-before-evaluation gate.

Earlier test results were seen before this follow-up was designed. The
new fine-tuning protocol and fallback rule are fixed before its results.
The three seeds share one discovery pool; inference backbone and data
access are controlled, while training compute and optimization algorithms
differ. This experiment does not establish equivalence to full-weight
fine-tuning or to the original retrieved-student Prompt2Model pipeline.

## Unattended execution

`scripts/automl_matched_overnight.py` owns the sequential smoke, training,
evaluation, validation, plotting and LaTeX phases. It uses GPU 0 and leaves
other experiments running. Each training/evaluation batch checks the
campaign's explicit authorization; the supervisor checks every ten seconds.
The campaign has a nine-hour wall-time ceiling and makes no paid API calls.
On success or failure it writes
`runs/automl-matched-backbone/MORNING_REPORT.md`. Partial results are never
reported as a completed comparison. A failure preserves its traceback and
logs rather than silently changing the experimental configuration.

The predeclared 8B fallback is allowed only for memory failure in the
resource smoke or a training estimate above six hours, never based on
accuracy. If used, both methods switch to the pinned Qwen3-8B checkpoint,
new P2S skills are optimized using the same shared discovery pool, and the
8B comparison is recorded separately. The 32B smoke passed these criteria.

This session has no callable scheduling tool for an automatic morning
chat notification. The server process generates the report independently
of another chat turn. Native scheduling support was checked using the
[OpenAI documentation](https://learn.chatgpt.com/docs/automations?surface=app);
no schedule was created and no outbound message is sent.

LoRA integration follows the
[PEFT quicktour](https://huggingface.co/docs/peft/main/quicktour) and
[Transformers PEFT documentation](https://huggingface.co/docs/transformers/peft).
The isolated additions are PEFT 0.21.0 and Accelerate 1.15.0; the shared
Torch 2.11.0 / Transformers 5.14.1 serving environment is unchanged.
Three targeted checks passed: response-only labels including Japanese and
EOS, LoRA-only weight updates with exact base restoration between seeds,
and a test-evaluation gate that rejects missing adaptation artifacts.

## Post-run efficiency accounting and manuscript discussion

The offline audit in
`runs/automl-matched-backbone/efficiency/audit.json` checks the original
uncached LM-call ledgers, reconstructs fine-tuning and development token
positions with the exact tokenizer and templates, and counts the added
inference prompt tokens. `efficiency/EFFICIENCY.md` explains the accounting
boundaries, implementation-specific timing, shared discovery cost, and the
incomplete resumed Temporal timing, which is excluded from timing means.
No new model run or statistical significance test was performed.

The appendix now defines temporal normalization and corpus ChrF++, discusses
the small MCoNaLa-ja gains and stronger Temporal fine-tuning result, and
separates adaptation time from inference cost. The additional metric citation
is in `paper/automl_metric_reference.bib`. The existing three-bar figure is
copied unchanged to `images/automl_autoskill.png` for the requested wrapfigure.
