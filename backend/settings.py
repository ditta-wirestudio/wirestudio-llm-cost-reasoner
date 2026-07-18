"""Centralised, validated configuration (pydantic-settings).

All tunables live here, read once at startup from the environment / .env.
"""
from __future__ import annotations

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @field_validator("*", mode="before")
    @classmethod
    def _strip_inline_env_comments(cls, v):
        """Guard against .env inline comments leaking into values.

        Some parsers (notably docker compose) pass 'KEY=   # note' through as
        the literal value '# note', which then looks like a real API key.
        Follow dotenv semantics: '#' at the start of the value or preceded by
        whitespace begins a comment.
        """
        if not isinstance(v, str):
            return v
        s = v.strip()
        if s.startswith("#"):
            return ""
        for i in range(1, len(s)):
            if s[i] == "#" and s[i - 1] in " \t":
                return s[:i].strip()
        return s

    # --- provider keys ----------------------------------------------------
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    groq_api_key: str = ""

    # mock mode: no keys needed — providers simulate realistic responses,
    # latencies and token counts so the demo runs anywhere. auto = mock only
    # when NO provider key is set.
    mock_mode: str = "auto"                 # auto | on | off

    # --- routing ----------------------------------------------------------
    # the model the client THINKS it is using; savings are computed against it
    baseline_model: str = "gpt-4o"
    # difficulty thresholds (0..1 score from the classifier)
    hard_threshold: float = 0.50            # >= this -> strong tier
    medium_threshold: float = 0.15          # >= this -> mid tier, else cheap tier
    # per-request override: client can pass model="auto" (default) or a real
    # model name to bypass routing entirely
    respect_explicit_model: bool = True

    # --- resilience -------------------------------------------------------
    request_timeout: float = 60.0           # seconds per provider call
    max_fallbacks: int = 2                  # extra providers tried on failure

    # --- cache ------------------------------------------------------------
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600
    cache_max_entries: int = 10_000

    # --- storage (request log) --------------------------------------------
    store: str = "auto"                     # auto | postgres | memory
    database_url: str = "postgresql://router:router@localhost:5433/routerdemo"

    # --- api --------------------------------------------------------------
    api_keys: str = ""                      # comma-separated client keys; empty = open
    cors_origins: str = "*"
    max_body_bytes: int = 1_000_000

    @property
    def any_provider_key(self) -> bool:
        return bool(self.openai_api_key or self.anthropic_api_key or self.groq_api_key)

    @property
    def mock_active(self) -> bool:
        if self.mock_mode == "on":
            return True
        if self.mock_mode == "off":
            return False
        return not self.any_provider_key

    @property
    def client_key_list(self) -> list[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
