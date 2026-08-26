"""AutoML-Agent runner for the cross-table comparison.

Runs the official AutoML-Agent (DeepAuto-AI/automl-agent, ICML'25) with
GPT-5.5 via the team proxy on a staged dataset, asking it (Kaggle-style,
as in its own benchmark protocol) to also produce predictions.csv for the
provided unlabeled test file. Predictions are then scored by our task
metric scripts.

Run inside third_party/baselines/amla-venv, cwd = the automl-agent repo.
Usage: run_amla.py <task: ecommerce|entailment>
"""
from __future__ import annotations

import sys
from glob import glob

PROMPTS = {
    "ecommerce": (
        "We need a state-of-the-art model for text classification based on "
        "the Ecommerce Text dataset (train.csv with columns text,label). The "
        "model should accurately classify text into four categories: "
        "Electronics, Household, Books, and Clothing & Accessories. After "
        "training, use the model to predict the category for every row of "
        "test_unlabeled.csv and write the results to predictions.csv with "
        "columns id,pred."),
    "entailment": (
        "You are solving this machine learning task of classification: the "
        "dataset (train.csv with columns text1,text2,label) comprises "
        "labeled text pairs; given two texts, predict the textual "
        "entailment label (0, 1, or 2). Train the best model you can. After "
        "training, predict the label for every row of test_unlabeled.csv "
        "and write the results to predictions.csv with columns id,pred."),
}


def main() -> None:
    task = sys.argv[1]
    from agent_manager import AgentManager
    data_path = glob(f"agent_workspace/datasets/{task}/*")
    manager = AgentManager(llm="gpt-4", interactive=False,
                           data_path=data_path, n_revise=3)
    manager.initiate_chat(PROMPTS[task])


if __name__ == "__main__":
    main()
