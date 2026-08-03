"""Frontier-model seam for the data agent.

Architecture (user design, 2026-08-03): the DATA AGENT (and its spec/audit
calls) runs on a frontier model — data quality is bounded by the strongest
available author. The TRAINING side (rollouts, reflections) stays on the
TARGET model being optimized (e.g. local Qwen), so the resulting skill fits
that model's error distribution.

Everything is env-configured so framework code stays general:
  P2S_AGENT_MODEL          e.g. "claude-sonnet-4.5" or "gpt-5.1" — used by
                           BOTH the data agent and the training agent
                           (unset -> agents fall back to the local model;
                           P2S_DATA_AGENT_* accepted as legacy aliases)
  P2S_DATA_AGENT_BASE_URL  OpenAI-compatible endpoint; inferred when unset:
                           claude* -> https://api.anthropic.com/v1/
                           gpt*/o* -> https://api.openai.com/v1
  P2S_DATA_AGENT_API_KEY   credential, passed verbatim (proxies may need a
                           "Bearer " prefix baked in); falls back to
                           ANTHROPIC_API_KEY / OPENAI_API_KEY by endpoint

Both the Anthropic and OpenAI APIs speak the OpenAI chat-completions protocol,
so one code path (LLMBridge / smolagents OpenAIServerModel) serves all three
backends including local vLLM.
"""
from __future__ import annotations

import os

from ..llm_bridge import LLMBridge, LLMConfig


def frontier_config() -> LLMConfig | None:
    """LLMConfig for the configured frontier data-agent model, or None."""
    model = (os.environ.get("P2S_AGENT_MODEL")
             or os.environ.get("P2S_DATA_AGENT_MODEL", "")).strip()
    if not model:
        return None
    base = (os.environ.get("P2S_AGENT_BASE_URL")
            or os.environ.get("P2S_DATA_AGENT_BASE_URL", "")).strip()
    low = model.lower()
    if not base:
        if "claude" in low:
            base = "https://api.anthropic.com/v1/"
        elif low.startswith(("gpt", "o1", "o3", "o4")):
            base = "https://api.openai.com/v1"
        else:
            raise ValueError(
                f"P2S_DATA_AGENT_MODEL={model!r}: cannot infer endpoint — "
                "set P2S_DATA_AGENT_BASE_URL")
    key = (os.environ.get("P2S_AGENT_API_KEY")
           or os.environ.get("P2S_DATA_AGENT_API_KEY")
           or (os.environ.get("ANTHROPIC_API_KEY") if "anthropic" in base
               else os.environ.get("OPENAI_API_KEY")) or "")
    if not key:
        raise RuntimeError(
            f"P2S_DATA_AGENT_MODEL={model!r} set but no API key exported "
            "(P2S_DATA_AGENT_API_KEY / ANTHROPIC_API_KEY / OPENAI_API_KEY)")
    return LLMConfig(base_url=base, model=model, api_key=key,
                     vllm_extras=False, max_tokens=8192)


def data_bridge(local_bridge: LLMBridge) -> LLMBridge:
    """Bridge for data-agent LLM calls (spec derivation, audits).

    Frontier if configured, else the local bridge unchanged. Bills to the same
    ledger so budget accounting stays unified.
    """
    cfg = frontier_config()
    if cfg is None:
        return local_bridge
    return LLMBridge(cfg, local_bridge.ledger, tag="datagen-frontier")


def agent_model(default_base_url: str, default_model: str):
    """smolagents model object for the CodeAgent loop (frontier if configured)."""
    from smolagents import OpenAIServerModel
    cfg = frontier_config()
    if cfg is None:
        return OpenAIServerModel(model_id=default_model,
                                 api_base=default_base_url, api_key="dummy")
    return OpenAIServerModel(model_id=cfg.model, api_base=cfg.base_url,
                             api_key=cfg.api_key)
