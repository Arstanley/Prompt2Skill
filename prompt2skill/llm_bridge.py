"""Single place where every LLM consumer is pointed at the local vLLM endpoint.

Consumers and their seams:
- our own operators (draft, aggregate, lesson analyst)  -> LLMBridge.chat()
- GEPA StatelessReflectionLM                            -> LLMBridge.gepa_lm() callable
- Trace2Skill ParallelSkillEvolver                      -> LLMBridge.trace2skill_client()
- SkillOpt module-global chat_optimizer                 -> LLMBridge.configure_skillopt_env()

Every completion is billed to the BudgetLedger (tokens are the budget unit for
local serving; usd stays 0). SkillOpt manages its own client from env vars, so
its usage is billed by the skillopt operator from the usage dicts its stage
functions return, not here.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import threading
import uuid
from dataclasses import dataclass

from .budget import BudgetLedger

SAMPLING_ENV = "P2S_VLLM_SAMPLING_JSON"


def sampling_overrides(env=None) -> dict:
    """Explicit vLLM sampling parameters, independent of server defaults."""
    raw = (os.environ if env is None else env).get(SAMPLING_ENV, "")
    if not raw:
        return {}
    value = json.loads(raw)
    if not isinstance(value, dict) or not value or set(value) - {"top_k", "top_p"}:
        raise ValueError(f"{SAMPLING_ENV} accepts only top_k and top_p")
    top_k, top_p = value.get("top_k", -1), value.get("top_p", 1.0)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k == 0 or top_k < -1:
        raise ValueError("top_k must be -1 or a positive integer")
    if (isinstance(top_p, bool) or not isinstance(top_p, (int, float))
            or not math.isfinite(top_p) or not 0 < top_p <= 1):
        raise ValueError("top_p must be in (0, 1]")
    return value


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "Qwen/Qwen3-32B"
    api_key: str = "EMPTY"
    max_tokens: int = 8192
    temperature: float = 0.6
    timeout_s: int = 600
    # Qwen3 hybrid-thinking switch; False matches Trace2Skill's instruct presets.
    enable_thinking: bool = False
    # vLLM-only request params (chat_template_kwargs); frontier OpenAI-compatible
    # endpoints (api.openai.com, api.anthropic.com) reject unknown params.
    vllm_extras: bool = True


class LLMBridge:
    def __init__(self, cfg: LLMConfig, ledger: BudgetLedger, tag: str = "operator"):
        from openai import OpenAI
        self.cfg = cfg
        self.ledger = ledger
        self.tag = tag
        self._client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key,
                              timeout=cfg.timeout_s)
        self._counter = itertools.count()
        # A resumed process makes new billed calls. Reusing its predecessor's
        # references would make BudgetLedger silently discard those events.
        self._session_id = uuid.uuid4().hex
        self._lock = threading.Lock()
        self._sampling = sampling_overrides() if cfg.vllm_extras else {}

    def _next_ref(self, kind: str) -> str:
        with self._lock:
            return f"{kind}-{self.tag}-{self._session_id}-{next(self._counter):06d}"

    def chat(self, messages: list[dict], *, kind: str = "operator_llm",
             max_tokens: int | None = None, temperature: float | None = None,
             seed: int | None = None) -> tuple[str, dict]:
        extra: dict = {}
        if self.cfg.vllm_extras:
            extra["chat_template_kwargs"] = {"enable_thinking": self.cfg.enable_thinking}
            extra.update(self._sampling)
            if seed is not None:
                extra["seed"] = seed
        # transient-error retries: remote endpoints (proxies) rate-limit and
        # hiccup under concurrency; one 429/5xx must not kill a whole eval
        import time as _time

        import openai as _oai
        resp = None
        send_temp, use_completion_tokens = True, False
        for attempt in range(9):
            try:
                kwargs = dict(model=self.cfg.model, messages=messages,
                              extra_body=extra)
                tok = max_tokens or self.cfg.max_tokens
                if use_completion_tokens:
                    kwargs["extra_body"] = {**extra,
                                            "max_completion_tokens": tok}
                else:
                    kwargs["max_tokens"] = tok
                if send_temp:
                    kwargs["temperature"] = (self.cfg.temperature
                                             if temperature is None
                                             else temperature)
                resp = self._client.chat.completions.create(**kwargs)
                break
            except (_oai.RateLimitError, _oai.APIConnectionError,
                    _oai.APITimeoutError, _oai.InternalServerError) as e:
                if attempt == 8:
                    raise
                _time.sleep(min(90, 2 ** attempt * 2))
            except _oai.BadRequestError as e:
                # reasoning-family models reject sampling params; strip the
                # offending param and retry rather than failing every call
                msg = str(e)
                if "temperature" in msg and send_temp:
                    send_temp = False
                    continue
                if "max_tokens" in msg and not use_completion_tokens:
                    use_completion_tokens = True
                    continue
                raise
            except _oai.APIStatusError as e:
                if e.status_code < 500 or attempt == 8:
                    raise
                _time.sleep(min(90, 2 ** attempt * 2))
        usage = resp.usage
        u = {"prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
             "completion_tokens": getattr(usage, "completion_tokens", 0) or 0}
        self.ledger.record(kind, self._next_ref(kind), 0.0,
                           input_tokens=u["prompt_tokens"],
                           output_tokens=u["completion_tokens"])
        return resp.choices[0].message.content or "", u

    def chat_text(self, messages: list[dict], **kw) -> str:
        return self.chat(messages, **kw)[0]

    # ---------- GEPA ----------

    def gepa_lm(self):
        """LanguageModel protocol: __call__(prompt: str | list[dict]) -> str."""
        def lm(prompt):
            messages = ([{"role": "user", "content": prompt}]
                        if isinstance(prompt, str) else list(prompt))
            return self.chat_text(messages, kind="operator_llm")
        return lm

    # ---------- Trace2Skill (also used as the rollout agent's client) ----------

    def trace2skill_client(self, *, kind: str = "operator_llm",
                           seed: int | None = None,
                           temperature: float | None = None):
        """Their LLMClient ABC implemented over our billed chat().

        Also tracks cumulative usage so the rollout executor can attach exact
        token counts to each EvalRecord.
        """
        from src.react_agent.models import LLMClient  # requires t2s repo on sys.path

        bridge = self

        class BridgeClient(LLMClient):
            def __init__(self):
                self.model = bridge.cfg.model
                self.total_prompt_tokens = 0
                self.total_completion_tokens = 0
                self.n_calls = 0

            def chat(self, messages, settings=None):
                msgs = [{"role": m.role, "content": m.content} for m in messages]
                max_tok = getattr(settings, "max_tokens", None) if settings else None
                temp = getattr(settings, "temperature", None) if settings else None
                text, u = bridge.chat(msgs, kind=kind, max_tokens=max_tok,
                                      temperature=temperature if temp is None else temp,
                                      seed=seed)
                self.total_prompt_tokens += u["prompt_tokens"]
                self.total_completion_tokens += u["completion_tokens"]
                self.n_calls += 1
                return text

            async def chat_async(self, messages, settings=None):
                return self.chat(messages, settings)

        return BridgeClient()

    # ---------- SkillOpt (env-driven module globals) ----------

    def configure_skillopt_env(self) -> None:
        """Point skillopt's optimizer client at the local endpoint.

        skillopt/model/azure_openai.py snapshots env vars into module globals AT
        IMPORT TIME, so setting os.environ after import silently does nothing.
        Their configure_azure_openai() updates globals + env + resets cached
        clients — the supported runtime seam. Env vars are set too for anything
        imported later.
        """
        import os
        os.environ["AZURE_OPENAI_ENDPOINT"] = self.cfg.base_url
        os.environ["AZURE_OPENAI_API_KEY"] = self.cfg.api_key
        os.environ["AZURE_OPENAI_AUTH_MODE"] = "openai_compatible"
        os.environ["OPTIMIZER_DEPLOYMENT"] = self.cfg.model
        os.environ["TARGET_DEPLOYMENT"] = self.cfg.model
        from skillopt.model import configure_azure_openai
        from skillopt.model.azure_openai import set_optimizer_deployment, set_target_deployment
        configure_azure_openai(endpoint=self.cfg.base_url, api_key=self.cfg.api_key,
                               auth_mode="openai_compatible")
        set_optimizer_deployment(self.cfg.model)
        set_target_deployment(self.cfg.model)

    def bill_skillopt_usage(self, usage: dict, ref: str) -> None:
        """Bill a usage dict returned by skillopt's chat_* functions."""
        self.ledger.record("operator_llm", ref, 0.0,
                           input_tokens=int(usage.get("prompt_tokens", 0)),
                           output_tokens=int(usage.get("completion_tokens", 0)))
