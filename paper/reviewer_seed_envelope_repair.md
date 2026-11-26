# Reviewer pilot with normalized seed envelopes

Qwen3-8B, one seed. This is a documented implementation correction, designed after the first pilot was inspected. The first pilot remains under runs/reviewer-comparisons/.

The outer author-response answer tags are removed from each archived initial skill. Both optimizers and the one-shot baseline use the identical preserved body. No task instructions or optimizer prompts are rewritten. All four data pools and solver settings are unchanged. Exact previously completed requests may be reused from the deterministic request cache.

Per the user's correction, GEPA returns the official optimizer's best candidate on its native development set. It receives 850 reflection and 750 development items, with no extra final selector or Direct fallback. P2S uses the same 1,600 items as 850 reflection, 600 fresh acceptance, and 150 final-selection items. Each method has a maximum total allocation of 7,400 solver evaluations; GEPA can use its allowance entirely within optimization. Actual counts are reported separately and need not be equal.

| Condition | SearchQA EM | SQuAD EM | SQuAD token F1 |
|---|---:|---:|---:|
| format_only_direct | 48.71 | 80.90 | 90.54 |
| gpt55_one_shot | 43.93 | 0.10 | 60.80 |
| proxy_fewshot_4 | 50.50 | 82.80 | 92.35 |
| p2s_proxy | 48.71 | 81.00 | 90.23 |
| gepa_proxy | 49.21 | 83.20 | 91.25 |
| p2s_benchmark_train | 48.36 | 82.70 | 91.34 |

Current state: {"phase": "complete", "at": 1790361604.5965111, "evaluations": 12}

The original account ceiling and deadline are preserved. No target labels are opened until all corrected skills are frozen. These runs replace the affected pilot for interpretation; they are not additional standard-deviation replicates. The source-family and single-seed limitations of the first pilot remain.
