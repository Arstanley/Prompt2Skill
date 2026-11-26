# Completed native-GEPA pilot: verification and interpretation

All 12 Qwen3-8B evaluations completed on September 25, 2026. There is one run
per condition. SearchQA uses 1,400 question-only test items and containment EM;
SQuAD uses 1,000 test items and EM/token F1. The full results are in
`paper/reviewer_seed_envelope_repair.md`.

The offline verification in
`runs/reviewer-seed-envelope-repair/verified_results.json` confirms complete,
ordered benchmark ID coverage, matching test-file hashes, response extraction,
every per-item EM/F1 value, and all aggregate scores for all 12 evaluations.
Both GEPA skills match the official optimizer's `best_candidate` exactly, with
zero external terminal-selection evaluations. GEPA used 6,878 solver evaluations
per task, within its 7,400 allocation.

Native GEPA scores 49.21% SearchQA EM and 83.20% SQuAD EM / 91.25% F1.
P2S on the identical proxy pool scores 48.71% and 81.00% / 90.23%, respectively.
The differences favor GEPA by 0.50 and 2.20 percentage points in EM. Four proxy
examples give the highest SearchQA EM (50.50%) and SQuAD F1 (92.35%) among the
six conditions. Format-only Direct reaches 48.71% and 80.90% / 90.54%.
This pilot does not support P2S optimizer superiority or a consistent advantage
over these simple controls. Single-run differences do not establish statistical
significance. These follow-up results use a different recipe from the historical
main table and must remain separately identified.

## One-shot formatting failure remains unresolved

Removing the outer author-response envelope did not make the generated
one-shot instruction reliably express the literal output contract. Its SQuAD
score is 0.10% EM / 60.80% F1. Only 1 of 1,000 raw responses contains a complete
`<answer>...</answer>` pair, and 834 extracted predictions begin with the literal
word `answer` followed by whitespace, `>`, or end of string. For example, the
first response is `answer\nDane`, where the accepted answer is `Dane`.
SearchQA also has only 308 of 1,400 responses with a complete tag pair.

These are observed format failures, not evidence of an inability to answer the
questions. The saved responses and scores are unchanged; no post-hoc extraction
repair is applied. The fair one-shot baseline remains unresolved. A follow-up
must freeze a shared literal format contract for all compared conditions and
disclose that the protocol was designed after these results were inspected.
