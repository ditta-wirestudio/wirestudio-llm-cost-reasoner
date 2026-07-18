"""Offline test suite — mock providers, no keys, no network.

    cd backend && python -m pytest tests/ -q
"""
import os

os.environ["MOCK_MODE"] = "on"
os.environ["STORE"] = "memory"
os.environ.pop("OPENAI_API_KEY", None)
os.environ.pop("ANTHROPIC_API_KEY", None)
os.environ.pop("GROQ_API_KEY", None)

import cache  # noqa: E402
import reqlog  # noqa: E402
import router as router_mod  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402


def setup_function(_):
    cache.clear()
    reqlog._mem.clear()


EASY = [{"role": "user", "content": "Summarize this in one sentence: we grew 14%."}]
HARD = [{"role": "user", "content":
         "Design a rate-limiting architecture for a distributed system, discuss "
         "trade-offs step by step, then implement the algorithm in Python. "
         "```python\ndef limiter(): ...\n```"}]


def test_difficulty_ordering():
    assert router_mod.difficulty(EASY) < router_mod.difficulty(HARD)


def test_easy_routes_cheap_and_hard_routes_strong():
    easy = router_mod.route(EASY)
    hard = router_mod.route(HARD)
    assert easy["tier"] == "cheap"
    assert hard["tier"] == "strong"


def test_savings_computed_vs_baseline():
    r = router_mod.route(EASY)
    assert r["baseline_cost_usd"] >= r["cost_usd"]
    assert r["saved_usd"] >= 0
    assert r["baseline_model"] == "gpt-4o"


def test_explicit_model_bypasses_routing():
    r = router_mod.route(EASY, requested_model="gpt-4o")
    assert r["model"] == "gpt-4o"


def test_openai_compatible_endpoint_shape():
    with TestClient(app) as c:
        resp = c.post("/v1/chat/completions", json={
            "model": "auto", "messages": [{"role": "user", "content": "hi there"}]})
        assert resp.status_code == 200, resp.text
        d = resp.json()
        assert d["object"] == "chat.completion"
        assert d["choices"][0]["message"]["role"] == "assistant"
        assert d["usage"]["total_tokens"] > 0
        assert "router" in d and d["router"]["saved_usd"] >= 0


def test_cache_hit_is_free_and_flagged():
    with TestClient(app) as c:
        body = {"model": "auto",
                "messages": [{"role": "user", "content": "cache me if you can"}]}
        first = c.post("/v1/chat/completions", json=body).json()
        second = c.post("/v1/chat/completions", json=body).json()
        assert first["router"]["cached"] is False
        assert second["router"]["cached"] is True
        assert second["router"]["cost_usd"] == 0.0
        assert second["choices"][0]["message"]["content"] == \
            first["choices"][0]["message"]["content"]


def test_stats_aggregate():
    with TestClient(app) as c:
        for msg in ("alpha", "beta", "alpha"):
            c.post("/v1/chat/completions", json={
                "model": "auto", "messages": [{"role": "user", "content": msg}]})
        s = c.get("/api/stats").json()
        assert s["requests"] == 3
        assert s["cache_hits"] == 1
        assert s["saved_usd"] > 0
        assert s["by_model"]


def test_client_key_auth():
    from settings import settings
    old = settings.api_keys
    object.__setattr__(settings, "api_keys", "sk-client-1")
    try:
        with TestClient(app) as c:
            body = {"model": "auto",
                    "messages": [{"role": "user", "content": "auth test"}]}
            assert c.post("/v1/chat/completions", json=body).status_code == 401
            ok = c.post("/v1/chat/completions", json=body,
                        headers={"Authorization": "Bearer sk-client-1"})
            assert ok.status_code == 200
    finally:
        object.__setattr__(settings, "api_keys", old)


def test_env_inline_comment_hardening():
    from settings import Settings
    s = Settings(openai_api_key="   # optional: my key lives elsewhere",
                 groq_api_key="gsk_real # note")
    assert s.openai_api_key == ""
    assert s.groq_api_key == "gsk_real"


def test_preferred_model_reported_no_downgrade_in_mock():
    """In mock mode every provider is 'available', so the strong tier's first
    choice is used and no downgrade reason is set."""
    r = router_mod.route(HARD)
    assert r["preferred_model"] == "claude-sonnet-5"
    assert r["model"] == "claude-sonnet-5"
    assert r["downgrade_reason"] is None


def test_downgrade_reason_when_preferred_key_missing():
    """With only a Groq key (mock off), the strong tier has no available
    models — the router degrades and explains WHY: the preferred provider's
    key is missing."""
    from settings import settings
    import providers
    old = (settings.mock_mode, settings.groq_api_key)
    object.__setattr__(settings, "mock_mode", "off")
    object.__setattr__(settings, "groq_api_key", "gsk_fake")
    try:
        assert providers.models_for_tier("strong") == []
        # candidates degrade to groq; simulate the annotation path directly
        fake = {"content": "x", "tokens_in": 10, "tokens_out": 10,
                "latency": 0.1, "model": "llama-3.3-70b-versatile",
                "provider": "groq"}
        preferred = [m for m in providers.CATALOG if m.tier == "strong"][0]
        out = router_mod._annotate(fake, 0.7, "strong", [], False, preferred)
        assert out["preferred_model"] == "claude-sonnet-5"
        assert "ANTHROPIC_API_KEY" in out["downgrade_reason"]
    finally:
        object.__setattr__(settings, "mock_mode", old[0])
        object.__setattr__(settings, "groq_api_key", old[1])


def test_unknown_model_rejected():
    with TestClient(app) as c:
        r = c.post("/v1/chat/completions", json={
            "model": "gpt-99-ultra",
            "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 502
