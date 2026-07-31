"""End-to-end data acquisition: prompt (+examples) -> audited pool directory."""
from __future__ import annotations

import json
from pathlib import Path

from .audit import audit_pool
from .qa_generator import generate_items, synth_passages, write_pool
from .retrieve import retrieve_passages
from .router import AcquisitionPlan, plan_acquisition


def build_pool(bridge, task_prompt: str, out_dir: Path, *,
               examples: list[dict] | None = None,
               n_items: int = 200, per_passage: int = 2, seed: int = 0,
               benchmark_texts: list[str] | None = None,
               force_strategy: str | None = None) -> dict:
    """Returns the pool manifest (also written to out_dir/pool_manifest.json).

    force_strategy overrides the router for the data-source ablation
    (None = system chooses).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = plan_acquisition(bridge, task_prompt, examples)
    # modality dispatch: artifact-edit tasks go to the script-built factory
    if plan.task_type == "artifact_edit":
        from .xlsx_generator import generate_xlsx_pool
        (out_dir / "acquisition_plan.json").write_text(
            json.dumps(plan.to_dict(), indent=1), encoding="utf-8")
        return generate_xlsx_pool(
            bridge, task_prompt, out_dir, n_items=min(n_items, 80), seed=seed,
            style_examples=[e.get("question", str(e)) for e in (examples or [])])
    if force_strategy:
        plan = AcquisitionPlan(strategy=force_strategy,
                               corpus=plan.corpus if force_strategy != "generate" else None,
                               mix_ratio_retrieve=1.0 if force_strategy == "retrieve" else 0.0,
                               topic_keywords=plan.topic_keywords,
                               reasoning=f"forced ablation: {force_strategy}")
    (out_dir / "acquisition_plan.json").write_text(
        json.dumps(plan.to_dict(), indent=1), encoding="utf-8")

    n_passages = max(1, (n_items * 2) // per_passage)  # 2x margin for audit drops
    n_ret = (n_passages if plan.strategy == "retrieve"
             else 0 if plan.strategy == "generate"
             else int(n_passages * plan.mix_ratio_retrieve))
    passages: list[str] = []
    if n_ret:
        passages += retrieve_passages(plan.topic_keywords, n_ret,
                                      seed=seed, bridge=bridge)
    if len(passages) < n_passages:
        passages += synth_passages(bridge, plan.topic_keywords,
                                   n_passages - len(passages), seed=seed)

    items = generate_items(
        bridge, passages, per_passage=per_passage, seed=seed,
        clue_style="clue" in task_prompt.lower(),   # interface spec drives style
        style_examples=examples)
    kept, report = audit_pool(items, benchmark_texts=benchmark_texts)
    manifest = write_pool(kept[:n_items], out_dir, seed=seed, meta={
        "plan": plan.to_dict(),
        "n_passages": len(passages), "n_retrieved_passages": n_ret,
        "audit": {"in": report.n_in, "kept": report.n_kept,
                  "ungrounded": report.dropped_ungrounded,
                  "duplicate": report.dropped_duplicate,
                  "benchmark_overlap": report.dropped_benchmark_overlap}})
    return manifest
