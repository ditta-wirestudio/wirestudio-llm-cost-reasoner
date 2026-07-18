"""Provider registry: models, price tables, and uniform call interface.

Every provider exposes OpenAI-style chat completion via `call(model, messages,
**params)` returning a normalized dict. Anthropic is adapted to that shape.
Mock mode simulates realistic responses/latency/tokens with zero API keys.
"""
from __future__ import annotations

import hashlib
import logging
import random
import time
from dataclasses import dataclass

from settings import settings

log = logging.getLogger("providers")

_openai_client = None
_anthropic_client = None
_groq_client = None


# ---------------------------------------------------------------- model catalog
@dataclass(frozen=True)
class ModelInfo:
    name: str                # canonical model id sent to the provider
    provider: str            # openai | anthropic | groq
    tier: str                # cheap | mid | strong
    in_price: float          # $ per 1M input tokens
    out_price: float         # $ per 1M output tokens
    # rough p50 latency (used by mock mode and for the dashboard's estimates)
    typical_latency: float = 1.0


# Prices are editable here (and shown on the dashboard); update as providers
# change pricing. Ordering within a tier = preference order (fallback chain).
CATALOG: list[ModelInfo] = [
    # --- cheap tier: bulk of traffic should land here
    ModelInfo("llama-3.3-70b-versatile", "groq",      "cheap",  0.59,  0.79, 0.4),
    ModelInfo("gpt-4o-mini",             "openai",    "cheap",  0.15,  0.60, 0.9),
    ModelInfo("claude-haiku-4-5",        "anthropic", "cheap",  1.00,  5.00, 0.8),
    # --- mid tier
    ModelInfo("gpt-4o-mini",             "openai",    "mid",    0.15,  0.60, 0.9),
    ModelInfo("claude-haiku-4-5",        "anthropic", "mid",    1.00,  5.00, 0.8),
    ModelInfo("llama-3.3-70b-versatile", "groq",      "mid",    0.59,  0.79, 0.4),
    # --- strong tier: hard prompts only
    ModelInfo("claude-sonnet-5",         "anthropic", "strong", 3.00, 15.00, 1.6),
    ModelInfo("gpt-4o",                  "openai",    "strong", 2.50, 10.00, 1.8),
]

# baseline lookup for savings math (model the client would have used)
BASELINE_PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o":          (2.50, 10.00),
    "gpt-4o-mini":     (0.15, 0.60),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-opus-4-8": (15.00, 75.00),
}


def models_for_tier(tier: str) -> list[ModelInfo]:
    """Models in preference order, filtered to providers we have keys for
    (all providers are 'available' in mock mode)."""
    out = []
    for m in CATALOG:
        if m.tier != tier:
            continue
        if settings.mock_active or _has_key(m.provider):
            out.append(m)
    return out


def _has_key(provider: str) -> bool:
    return bool({"openai": settings.openai_api_key,
                 "anthropic": settings.anthropic_api_key,
                 "groq": settings.groq_api_key}[provider])


def cost_usd(m_in: float, m_out: float, tokens_in: int, tokens_out: int) -> float:
    return (tokens_in * m_in + tokens_out * m_out) / 1_000_000


# ---------------------------------------------------------------- clients
def _openai(base_url: str | None = None, api_key: str = ""):
    from openai import OpenAI
    return OpenAI(api_key=api_key, base_url=base_url, max_retries=0,
                  timeout=settings.request_timeout)


def _client_for(provider: str):
    global _openai_client, _anthropic_client, _groq_client
    if provider == "openai":
        if _openai_client is None:
            _openai_client = _openai(api_key=settings.openai_api_key)
        return _openai_client
    if provider == "groq":
        if _groq_client is None:
            _groq_client = _openai("https://api.groq.com/openai/v1",
                                   settings.groq_api_key)
        return _groq_client
    if provider == "anthropic":
        if _anthropic_client is None:
            import anthropic
            _anthropic_client = anthropic.Anthropic(
                api_key=settings.anthropic_api_key,
                timeout=settings.request_timeout, max_retries=0)
        return _anthropic_client
    raise ValueError(f"unknown provider {provider}")


# ---------------------------------------------------------------- uniform call
def call(model: ModelInfo, messages: list[dict], *,
         temperature: float = 1.0, max_tokens: int | None = None) -> dict:
    """Run one chat completion. Returns
    {content, tokens_in, tokens_out, latency, model, provider}."""
    if settings.mock_active:
        return _mock_call(model, messages, max_tokens)

    t0 = time.perf_counter()
    if model.provider == "anthropic":
        sys_prompt = "\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        resp = _client_for("anthropic").messages.create(
            model=model.name, system=sys_prompt or None, messages=turns,
            temperature=temperature, max_tokens=max_tokens or 1024)
        content = "".join(b.text for b in resp.content if b.type == "text")
        tin, tout = resp.usage.input_tokens, resp.usage.output_tokens
    else:
        resp = _client_for(model.provider).chat.completions.create(
            model=model.name, messages=messages,
            temperature=temperature, max_tokens=max_tokens)
        content = resp.choices[0].message.content or ""
        tin, tout = resp.usage.prompt_tokens, resp.usage.completion_tokens
    return {"content": content, "tokens_in": tin, "tokens_out": tout,
            "latency": time.perf_counter() - t0,
            "model": model.name, "provider": model.provider}


# ---------------------------------------------------------------- mock backend
_MOCK_SNIPPETS = [
    "Here's a **concise answer** based on your request.",
    "The key consideration is the *trade-off* between cost and capability:\n\n"
    "- Cheap models handle routine tasks well\n"
    "- Strong models are reserved for hard reasoning\n"
    "- Caching makes repeats free",
    "In practice, this pattern reduces spend without hurting quality. "
    "See the example:\n\n```python\nclient = OpenAI(base_url=\"http://localhost:8080/v1\")\n"
    "client.chat.completions.create(model=\"auto\", messages=[...])\n```",
    "> Routing easy prompts to smaller models is where the savings come from.\n\n"
    "1. Classify the prompt\n2. Pick the cheapest capable tier\n3. Fall back on failure",
]


def _mock_call(model: ModelInfo, messages: list[dict],
               max_tokens: int | None) -> dict:
    """Deterministic-ish simulated completion: realistic token counts and a
    latency draw around the model's typical latency. Lets the whole system —
    routing, fallback, cache, dashboard — run with zero API keys."""
    text = " ".join(m.get("content", "") for m in messages)
    tokens_in = max(len(text) // 4, 1)
    seed = int(hashlib.md5((model.name + text).encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    tokens_out = min(max_tokens or 400, rng.randint(60, 400))
    latency = model.typical_latency * rng.uniform(0.6, 1.5)
    time.sleep(min(latency, 0.05))          # keep demos snappy but non-zero
    body = "\n\n".join(rng.sample(_MOCK_SNIPPETS, 3))
    return {"content": f"*Simulated response from* `{model.name}`\n\n{body}",
            "tokens_in": tokens_in, "tokens_out": tokens_out,
            "latency": latency, "model": model.name, "provider": model.provider}
