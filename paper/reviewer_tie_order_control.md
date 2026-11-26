# Standalone P2S tie-order control

This follow-up replays the existing validation scores with the standalone driver's priority: Direct, seed, final incumbent, then earlier accepted checkpoints. All skill texts, data, solver settings, and native GEPA selections remain unchanged. It was designed after inspecting the pilot and candidate audit, and is reported separately regardless of outcome. This is a tie-order control, not a full rerun of the standalone driver or evidence of a new method.

| Method | SearchQA EM (%) | SQuAD EM (%) | SQuAD F1 (%) |
|---|---:|---:|---:|
| P2S/proxy, original pilot | 48.71 | 81.00 | 90.23 |
| P2S/proxy, standalone tie order | 48.71 | 82.50 | 91.11 |
| Native GEPA/proxy | 49.21 | 83.20 | 91.25 |
| P2S/benchmark train, standalone tie order | 48.36 | 82.70 | 91.34 |
