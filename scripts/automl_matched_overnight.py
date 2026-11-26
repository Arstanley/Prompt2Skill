"""Bounded unattended execution and automatic report for the matched AutoML run."""
from __future__ import annotations
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import automl_matched_backbone as exp
OUT = exp.CAMPAIGN
PYTHON = "/mnt/localssd/bni-venv-serve/bin/python"


def state(phase, **details):
    exp.write(OUT / "status.json", {"phase": phase, "at": time.time(), **details})


def run(command, log_name, phase, backbone, deadline):
    exp.enabled()
    with (OUT / log_name).open("ab") as log:
        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
        state(phase, backbone=backbone, child_pid=child.pid, log=log_name)
        exp.write(OUT / "active-child.json", {"pid": child.pid, "command": command, "at": time.time()})
        try:
            while child.poll() is None:
                exp.enabled()
                if time.time() > deadline:
                    raise TimeoutError("Overnight wall-time limit reached")
                time.sleep(10)
            return child.returncode
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()


def worker(command, backbone):
    return [PYTHON, "-u", "scripts/automl_matched_backbone.py", command, "--backbone", backbone]


def resource_failure(log_name):
    text = (OUT / log_name).read_text(errors="replace")[-20000:].lower()
    return any(term in text for term in ["out of memory", "cuda error: memory allocation", "cublas_status_alloc_failed"])


def optimize_8b(deadline):
    cfg, out = exp.setup("8b")
    command = [PYTHON, "-m", "vllm.entrypoints.openai.api_server", "--model", cfg["checkpoint"],
        "--served-model-name", cfg["solver"], "--host", "127.0.0.1", "--port", "8034",
        "--dtype", "bfloat16", "--max-model-len", "16384", "--max-num-seqs", "16",
        "--gpu-memory-utilization", "0.7", "--generation-config", "vllm"]
    with (OUT / "fallback-8b-server.log").open("ab") as log:
        server = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        exp.write(out / "server-process.json", {"pid": server.pid, "command": command})
        try:
            state("starting_8b_skill_server", backbone="8b", child_pid=server.pid)
            ready = False
            for _ in range(90):
                exp.enabled()
                if server.poll() is not None:
                    raise RuntimeError("8B fallback server exited")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8034/health", timeout=2) as response:
                        ready = response.status == 200
                except OSError:
                    pass
                if ready:
                    break
                time.sleep(10)
            if not ready:
                raise RuntimeError("8B fallback server did not become ready")
            code = ("from scripts import automl_matched_backbone as m; "
                    "cfg,out=m.setup('8b'); base=m.json.loads((m.SOURCE/'config.json').read_text()); "
                    "base.update(solver=cfg['solver'],solver_revision=cfg['solver_revision'],"
                    "solver_url='http://127.0.0.1:8034/v1',budgets=[1000]); "
                    "m.freeze(out/'p2s-optimization-config.json',base); m.shared.train(base,'p2s')")
            rc = run([PYTHON, "-u", "-c", code], "fallback-8b-p2s.log", "optimizing_8b_skills", "8b", deadline)
            if rc:
                raise RuntimeError(f"8B P2S optimization failed with exit code {rc}")
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


def publish(backbone):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["MPLCONFIGDIR"] = "/tmp/automl-matched-mpl"
    source = OUT / backbone
    figure = ROOT / "figures" / ("automl_matched_backbone_" + backbone)
    code = ("from scripts import plot_automl_matched_backbone as p; "
            f"p.main({backbone!r})")
    subprocess.run(["/usr/bin/python", "-c", code], cwd=ROOT, env=env, check=True)
    summary = json.loads((source / "summary.json").read_text())
    means = {(r["task"], r["method"]): r["mean"] for r in summary}
    model = exp.MODELS[backbone][0].split("/")[-1]
    tex = r"""% Generated from validated matched-backbone measurements. Requires graphicx.
\subsection{Application on NLP AutoML}
\label{sec:nlp_automl_matched}
We compare skill adaptation with a fixed-backbone variant of
Prompt2Model~\cite{viswanathan2023prompt2modelgeneratingdeployablemodels}
on MCoNaLa-ja and Temporal. Both methods use BACKBONE at inference,
starting from the same BF16 checkpoint. P2S keeps its weights frozen and
uses a learned skill; Prompt2Model performs supervised LoRA fine-tuning
(rank 16, scaling 32, three epochs). Both receive identical task
descriptions, three demonstrations, and a shared pool of 1,000 examples
per task generated by Qwen3-32B. Dataset retrieval was previously executed
but retained no examples; model retrieval is replaced by the fixed backbone.
We run three adaptation seeds with 800 adaptation and 200 development
examples per seed. Development ChrF++ selects the fine-tuning checkpoint
from epochs 0--3, where epoch 0 is the unadapted prompt baseline. P2S uses
the same development splits for skill selection. Both methods use greedy
decoding, disabled thinking, and a 512-token output cap.

We evaluate on 207 MCoNaLa-ja and 400 Temporal items. Mean corpus ChrF++
is MCONALA_P2S and TEMPORAL_P2S for P2S, versus MCONALA_P2M and
TEMPORAL_P2M for Prompt2Model. This comparison controls inference backbone
and data access, but does not match adaptation compute. The three seeds
share one discovery pool. This is an exploratory follow-up designed after
earlier benchmark results were seen; all adaptations were frozen before
the current evaluations. SKILL_PROVENANCE

\begin{figure}[t]
    \centering
    \includegraphics[width=\linewidth]{FIGURE_PATH}
    \caption{Matched-backbone NLP AutoML comparison using BACKBONE.
    The p2s and p2m bars show mean corpus ChrF++ across three adaptation
    seeds; baseline is plain Qwen with the task prompt and demonstrations.
    Prompt2Model is a fixed-backbone LoRA variant; P2S uses a frozen
    backbone with a learned skill. Both methods share task descriptions,
    demonstrations, adaptation data, and decoding settings.}
    \label{fig:nlp_automl_matched}
\end{figure}
"""
    replacements = {"BACKBONE": model, "FIGURE_PATH": str(figure.relative_to(ROOT) / "comparison.pdf"),
        "SKILL_PROVENANCE": "Previously frozen 32B skills are reused and freshly evaluated." if backbone == "32b" else "P2S skills are newly optimized with the 8B solver using the frozen shared discovery pool."}
    replacements.update({f"{task.upper()}_{method.upper()}": f"{value:.2f}" for (task, method), value in means.items()})
    for key, value in replacements.items():
        tex = tex.replace(key, value)
    (ROOT / "paper/automl_matched_backbone.tex").write_text(tex)
    exp.write(OUT / "publication.json", {"backbone": backbone, "figure": str(figure),
        "latex": str(ROOT / "paper/automl_matched_backbone.tex"), "at": time.time()})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".overnight.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = exp.configuration("32b")
        if not (OUT / "deadline.json").exists():
            exp.write(OUT / "deadline.json", {"started_at": time.time(),
                "deadline": time.time() + cfg["max_campaign_hours"] * 3600})
        deadline = json.loads((OUT / "deadline.json").read_text())["deadline"]
        try:
            backbone = "32b"
            preflight = OUT / "preflight/32b/smoke.json"
            if not preflight.exists():
                rc = run(worker("smoke", backbone), "smoke-32b.log", "smoke", backbone, deadline)
                if rc and not resource_failure("smoke-32b.log"):
                    raise RuntimeError(f"32B setup failed (exit {rc}); this is not a resource-based fallback")
            if preflight.exists():
                smoke = json.loads(preflight.read_text())
                reason = ("32B smoke projects more than six hours of training"
                          if smoke["projected_training_hours"] > cfg["max_training_estimate_hours"] else None)
            else:
                reason = "32B smoke exhausted available GPU memory"
            if reason:
                backbone = "8b"
                exp.write(OUT / "fallback.json", {"reason": reason, "at": time.time(),
                    "rule": cfg["backbone_fallback_rule"], "accuracy_was_not_used": True})
                rc = run(worker("smoke", backbone), "smoke-8b.log", "smoke", backbone, deadline)
                if rc:
                    raise RuntimeError(f"8B smoke failed with exit {rc}")
                optimize_8b(deadline)
            exp.freeze(OUT / "backbone-choice.json", {"backbone": backbone, "fallback_reason": reason})
            for stage in ["train", "evaluate", "report"]:
                rc = run(worker(stage, backbone), stage + "-" + backbone + ".log", stage, backbone, deadline)
                if rc:
                    raise RuntimeError(f"{stage} {backbone} exited {rc}; inspect its preserved log")
            publish(backbone)
            state("complete", backbone=backbone, report=str(OUT / "MORNING_REPORT.md"))
        except BaseException as exc:
            state("failed", error=str(exc))
            (OUT / "MORNING_REPORT.md").write_text(
                "# Matched-backbone AutoML: incomplete\n\n" + str(exc) + "\n\n"
                "No completed comparison should be inferred. Logs, partial checkpoints and status.json are preserved.\n")
            (OUT / "failure.txt").write_text(traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
