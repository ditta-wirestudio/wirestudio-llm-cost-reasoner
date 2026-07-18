"""The router: classify prompt difficulty, pick the cheapest capable model,
fall back across providers on failure, and compute savings vs baseline.
"""
from __future__ import annotations

import logging
import re

import providers
from providers import BASELINE_PRICES, ModelInfo, cost_usd, models_for_tier
from settings import settings

log = logging.getLogger("router")

# ---------------------------------------------------------------- difficulty
# stems use \w* so "architect" also matches "architecture", "debug" matches
# "debugging", etc. — a bare trailing \b silently kills those matches
_HARD_SIGNALS = re.compile(
    r"\b(prove|deriv\w*|architect\w*|refactor\w*|debug\w*|optimi\w*|"
    r"trade-?offs?|step[- ]by[- ]step|chain of thought|legal|contract\w*|"
    r"medical|diagnos\w*|regex|sql|algorithm\w*|complexit\w*|concurren\w*|"
    r"distribut\w*|security|vulnerab\w*|deadlock\w*|implement\w*|design)\b",
    re.I)
_MID_SIGNALS = re.compile(
    r"\b(draft\w*|explain\w*|describe|write (?:a|an)|compare|pros and cons|"
    r"recommend\w*|product description|follow[- ]up|blog post outline)\b", re.I)
_EASY_SIGNALS = re.compile(
    r"\b(summari[sz]e|translate|rephrase|classify|extract|list|tl;?dr|"
    r"one[- ]sentence|shorten|title|tag|sentiment|yes or no)\b", re.I)
_CODE_BLOCK = re.compile(r"```|(?:\bdef |\bclass |\bfunction |=>|#include)")


def difficulty(messages: list[dict]) -> float:
    """Heuristic difficulty score in [0, 1].

    Cheap, deterministic, zero-latency — this runs on EVERY request, so it must
    not itself call an LLM. Signals: prompt length, code presence,
    hard/mid/easy keyword families, conversation depth.
    """
    text = " ".join(m.get("content", "") for m in messages)
    n = len(text)
    score = 0.0
    score += min(n / 6000, 0.35)                      # long context -> harder
    if _CODE_BLOCK.search(text):
        score += 0.25
    score += 0.13 * min(len(_HARD_SIGNALS.findall(text)), 4)
    score += 0.15 * min(len(_MID_SIGNALS.findall(text)), 2)
    score -= 0.15 * min(len(_EASY_SIGNALS.findall(text)), 2)
    score += min(max(len(messages) - 2, 0) * 0.03, 0.15)   # deep threads
    return max(0.0, min(1.0, score))


def pick_tier(score: float) -> str:
    if score >= settings.hard_threshold:
        return "strong"
    if score >= settings.medium_threshold:
        return "mid"
    return "cheap"


# ---------------------------------------------------------------- routing
class NoProviderAvailable(Exception):
    pass


def route(messages: list[dict], *, requested_model: str = "auto",
          temperature: float = 1.0, max_tokens: int | None = None) -> dict:
    """Pick a model, call it with cross-provider fallback, annotate the result
    with routing metadata + savings vs the configured baseline model."""
    score = difficulty(messages)

    explicit = (requested_model not in ("", "auto", None)
                and settings.respect_explicit_model)
    if explicit:
        candidates = [m for m in providers.CATALOG if m.name == requested_model]
        if not candidates:
            raise NoProviderAvailable(f"unknown model '{requested_model}'")
        tier = candidates[0].tier
    else:
        tier = pick_tier(score)
        candidates = models_for_tier(tier)
        if not candidates:
            # no key for that tier's providers — degrade to any available model
            candidates = [m for t in ("cheap", "mid", "strong")
                          for m in models_for_tier(t)]
    if not candidates:
        raise NoProviderAvailable(
            "no provider keys configured (set OPENAI_API_KEY / "
            "ANTHROPIC_API_KEY / GROQ_API_KEY, or MOCK_MODE=on)")

    # the model this tier SHOULD use if every provider key were configured —
    # lets the UI say "should use claude-sonnet-5 → using llama (no key)"
    tier_all = [m for m in providers.CATALOG if m.tier == tier]
    preferred = tier_all[0] if tier_all else None

    attempts, last_err = [], None
    for model in candidates[: settings.max_fallbacks + 1]:
        try:
            result = providers.call(model, messages,
                                    temperature=temperature,
                                    max_tokens=max_tokens)
            return _annotate(result, score, tier, attempts, explicit, preferred)
        except Exception as e:                              # noqa: BLE001
            last_err = e
            attempts.append({"model": model.name, "provider": model.provider,
                             "error": str(e)[:200]})
            log.warning("provider %s/%s failed (%s); falling back",
                        model.provider, model.name, e)
    raise NoProviderAvailable(
        f"all providers failed after {len(attempts)} attempts: {last_err}")


def _annotate(result: dict, score: float, tier: str, attempts: list[dict],
              explicit: bool, preferred: ModelInfo | None = None) -> dict:
    model = next(m for m in providers.CATALOG if m.name == result["model"])
    actual = cost_usd(model.in_price, model.out_price,
                      result["tokens_in"], result["tokens_out"])
    base_in, base_out = BASELINE_PRICES.get(
        settings.baseline_model, (model.in_price, model.out_price))
    baseline = cost_usd(base_in, base_out,
                        result["tokens_in"], result["tokens_out"])
    result.update({
        "difficulty": round(score, 3),
        "tier": tier,
        "explicit_model": explicit,
        "fallbacks": attempts,
        "cost_usd": round(actual, 6),
        "baseline_model": settings.baseline_model,
        "baseline_cost_usd": round(baseline, 6),
        "saved_usd": round(max(baseline - actual, 0.0), 6),
        "preferred_model": preferred.name if preferred else None,
        "preferred_provider": preferred.provider if preferred else None,
        "downgrade_reason": None,
    })
    if (preferred and not explicit and result["model"] != preferred.name):
        if any(a["model"] == preferred.name for a in attempts):
            result["downgrade_reason"] = (
                f"{preferred.provider} errored — fell back")
        elif not settings.mock_active and not providers._has_key(preferred.provider):
            result["downgrade_reason"] = (
                f"no {preferred.provider.upper()}_API_KEY configured")
        else:
            result["downgrade_reason"] = "provider unavailable — fell back"
    return result
