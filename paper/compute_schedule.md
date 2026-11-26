Reviewer pilot (September 25, 2026): Qwen3-8B uses GPU1, port 8036,
with a 32% vLLM memory reservation and concurrency 8. The server shares available
memory with an unrelated GPU1 workload; that workload and the GPU0 AutoML run
were not stopped. `runs/reviewer-comparisons/` owns this server and a bounded
12-hour supervisor. It runs the six-condition, two-task reviewer comparison,
then releases its own server. The exact protocol and conservative $100 shared
account-delta ceiling are recorded in that directory. No canceled repetitions
or spreadsheet runs are restarted. This entry supersedes older allocation
notes below only for the reviewer scope.

# GPU utilization and experiment scheduling

**September 24, 23:31 Pacific:** both SearchQA workers restarted under
`shared-text-setup-v2` after the user authorized repairing automatic setup.
The shared repair adds an empty-query keyword fallback and checks consistency
between the task specification, reference answers, and solver output format.
Failed setup attempts are archived; they produced no optimization or test
results. Their spend remains within the original $120 allowance and the
account ceiling is still $1,116.04. The live Qwen8B server was reused.

**September 24, 22:35 Pacific:** the user authorized one corrected SearchQA
run each for Qwen3-8B and GPT-5.5. The frozen campaign is
`runs/searchqa-shared-prompts/`, with progress in
`paper/searchqa_shared_prompts_table.md`. Qwen8B uses GPU1/port8022 with a 40%
memory reservation; GPT-5.5 runs through the proxy. The ongoing AutoML Qwen32B
server on GPU0 is unchanged, and its small-model evaluation can use the memory
left on GPU1. The campaign starts at $996.04 account spend and pauses both paid
workers at $1,116.04 ($120 additional), below the global $1,450 stop. No other
research scope was reopened. Temporary throughput profiling previously yielded
to the separately authorized full AutoML comparison and remains stopped.

**September 24 evening:** the accessible main-table subset completed (33/39;
the six Llama-3B cells still need checkpoint access), and the separately
authorized AutoML data-budget sweep completed all 16 evaluations. Both queues
then released their GPUs. The user requested continued GPU occupancy again.
`scripts/local_throughput_profile.py` now runs a bounded local systems profile
on both GPUs while the next research batch is clarified. It measures vLLM
throughput and latency across concurrency 4/16/32, input lengths 512/4096,
and output lengths 256/2048 using explicitly synthetic traffic. It makes no
proxy calls and writes no scientific scores. Its plan, measurements, process
receipts, and 30-second GPU samples are in `runs/local-throughput-profile/`.
Each worker has a six-hour limit and progresses through distinct settings;
there is no indefinite burn loop or repetition of canceled paper experiments.
The supervisor records `needs_next_work` when the bounded queue ends. A choice
of the next research batch or restored Llama access is still needed for a
research handoff beyond this profiling window.

Verified at approximately 19:08 Pacific: both servers were completing inference
requests, with GPU utilization at 91% and 84%; subsequent 30-second samples
remained above 80% on both devices. The allocator's six-hour average will lag
this recovery. Startup sampler failures are retained in the run directory;
the active cases use vLLM's fixed-length sampling setting (`range_ratio=0`).

**Limited resumption authorized September 22, 2026:** fill the 39 previously
empty main-table SearchQA, SQuAD, and AIME cells with one run each. The frozen
subset is `runs/model-extension-single-text/plan.json`. GPU0 runs Gemma E4B
then Gemma 12B; GPU1 runs Gemma 31B then Llama 3B. Each model keeps the original
optimization and evaluation budgets. Existing completed cells are skipped,
SpreadsheetBench and extra repetitions remain canceled, and the separate seed
and optional-examples ablations remain stopped. The existing $1,500 total proxy
budget and $1,450 pause threshold still apply. The global stop record permits
only this named campaign; the old queues and restart monitors remain disabled.
Llama 3B currently needs a restored checkpoint or approved Hub access.

September 24 recovery: 31/39 cells had completed when both AIME optimizers
were left stopped after a proxy budget-status lookup failure. The fresh spend
check reported $995.63, below the unchanged $1,450 ceiling. The single-text
supervisor now adopts only the exact recorded worker commands and matching
model servers, retaining the same optimization processes and checkpoints.
During a budget lookup outage it pauses paid work, keeps supervising it,
retries the lookup, and resumes only after spend is verified below the ceiling.
Gemma 12B and 31B resumed on GPU0/GPU1; measured utilization after resumption
was 88% and 76%. Llama 3B still returns an official-repository access error.
The other stopped campaigns remain stopped.

**Stopped by the user on September 22, 2026.** Experiment workers, model servers,
the GPU monitor, and its supervisor were stopped. `runs/EXPERIMENTS_STOPPED.json`
disables automatic restarts and new campaign subprocesses. Completed results and
partial checkpoints remain intact. The allocation notes below describe the
schedule before the stop; resumption requires a new user instruction.

The user reported a 20% GPU utilization requirement on 2026-09-19 after a
six-hour utilization warning (15.57%). Keep approved experiment work queued and
recover failed handoffs promptly. Loading weights alone does not establish GPU
utilization; check actual compute utilization.

Current allocation (recovered September 21, 2026 Pacific time):

- GPU0: the optional-examples ablation. Qwen3-8B on port 8004 compares
  0/1/4 examples on SearchQA and SQuAD,
  with six P2S optimizations and six direct few-shot evaluations, one run each.
- GPU1: the five-model extension, sequential local servers on port 8002.
  The runtime `runs/model-extension/schedule.json` prioritizes Gemma-4-31B,
  then E4B and 12B, before the unfinished Llama-3B work. This only reorders the
  frozen model list. Completed models are skipped using all completion receipts.
- Proxy: resume the GPT-5.5 text-only seed ablation from its saved state.
- The Qwen32B (8/8) and Qwen8B (6/6) seed ablations are complete. Their canceled
  repetitions remain canceled.

At recovery both GPUs were empty, every recorded worker and the queue monitor
were absent, and the previous local-SSD runtime/checkpoint cache was missing.
The surviving shared-storage Gemma-31B checkpoint permits immediate resumption;
the official Llama-3B checkpoint returned HTTP401 without access, so it remains
in the queue after the accessible Gemma models. Qwen8B was restored at its pinned
revision into `runs/optional-examples/model-cache`, which survives local-SSD loss.
The runtime was rebuilt with vLLM 0.26.0, torch 2.11.0, Transformers 5.14.1 and
Hugging Face Hub 1.26.0. Recovery package records are under
`runs/gpu-work/recovery-20260922/`. The incompatible optional FlashInfer cubin
0.6.13 package was removed; FlashInfer 0.6.14 uses its supported kernel cache.

The first baseline round completed all 96 cells before these two queues began.
The GPU1 queue initially exited when the old Qwen frontend took longer than
60 seconds to shut down. The handoff now waits for GPU memory to become
available, and permits the retired frontend to finish CPU cleanup after its GPU
engine has exited. Only the exact recorded old frontend receives a stop signal;
other GPU users and unrelated processes are not stopped.

`scripts/gpu_work_monitor.py --interval 30 --threshold 20` records actual GPU
utilization and queue state under `runs/gpu-work/`. It restarts a stopped
supervisor for an already authorized campaign only when its dependent processes
are gone. Restarts are limited to three per hour per queue; repeated failures or
orphaned children are marked as needing attention. Budget pauses and completed
campaigns are never automatically restarted. The sampled rolling mean is local
telemetry with explicit time coverage, not the allocator's historical metric.
The watcher writes local status/log files; it does not send external messages.
Transient GPU sampling or individual queue-read failures no longer terminate
the entire watcher. `scripts/gpu_work_supervisor.py` checks the recorded monitor
every 30 seconds, restarts an exited monitor, and retires only that exact monitor
if its heartbeat is stale for more than three minutes. It never signals experiment
workers. Monitor restarts are limited to six per hour. These processes require
the current compute environment to remain alive; they cannot survive removal of
the entire environment by themselves.

The watcher inherits the supplied proxy credential in memory so recovered
supervisors retain their existing budget guards. All campaigns still share the
$1,500 total personal-key budget and $1,450 pause threshold. GPU availability
does not authorize more proxy spend, altered evaluation settings, duplicate
trials, or new experiments beyond the approved matrix. No synthetic utilization
load is introduced by this watcher.

Before stopping a server or changing scheduling, inspect the queue process
records, current children, and `nvidia-smi`. Do not confuse a low-utilization
sample during a reflector/data-loading stage with an absent experiment.
