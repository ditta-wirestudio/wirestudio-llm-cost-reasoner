"""Request log: every routed call is recorded so the dashboard can show real
numbers — spend, savings, latency, routing decisions, cache performance.

Backends: Postgres (production) or in-memory ring buffer (demo), mirroring the
store selection pattern. Aggregation happens here too.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from threading import Lock

from settings import settings

log = logging.getLogger("reqlog")

_MEM_MAX = 5000
_mem: deque[dict] = deque(maxlen=_MEM_MAX)
_lock = Lock()

_backend: str | None = None


def use_memory() -> bool:
    global _backend
    if _backend is None:
        _backend = _resolve()
    return _backend == "memory"


def _resolve() -> str:
    if settings.store == "memory":
        return "memory"
    if settings.store == "postgres":
        return "postgres"
    if not settings.database_url:
        return "memory"
    try:
        import psycopg
        with psycopg.connect(settings.database_url, connect_timeout=2) as conn:
            conn.execute("SELECT 1")
        return "postgres"
    except Exception as e:                                   # noqa: BLE001
        log.warning("auto: Postgres unreachable (%s); using in-memory log", e)
        return "memory"


SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id            BIGSERIAL PRIMARY KEY,
    ts            DOUBLE PRECISION NOT NULL,
    model         TEXT NOT NULL,
    provider      TEXT NOT NULL,
    tier          TEXT NOT NULL,
    difficulty    REAL NOT NULL,
    tokens_in     INT NOT NULL,
    tokens_out    INT NOT NULL,
    latency       REAL NOT NULL,
    cost_usd      DOUBLE PRECISION NOT NULL,
    baseline_cost DOUBLE PRECISION NOT NULL,
    saved_usd     DOUBLE PRECISION NOT NULL,
    cached        BOOLEAN NOT NULL DEFAULT FALSE,
    fallbacks     INT NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts);
"""


def init() -> None:
    if use_memory():
        return
    from db import connection
    with connection() as conn, conn.cursor() as cur:
        cur.execute(SCHEMA)
        conn.commit()


def record(entry: dict) -> None:
    row = {
        "ts": time.time(),
        "model": entry["model"], "provider": entry["provider"],
        "tier": entry.get("tier", "-"),
        "difficulty": entry.get("difficulty", 0.0),
        "tokens_in": entry["tokens_in"], "tokens_out": entry["tokens_out"],
        "latency": round(entry["latency"], 4),
        "cost_usd": entry["cost_usd"],
        "baseline_cost": entry["baseline_cost_usd"],
        "saved_usd": entry["saved_usd"],
        "cached": entry.get("cached", False),
        "fallbacks": len(entry.get("fallbacks", [])),
    }
    if use_memory():
        with _lock:
            _mem.append(row)
        return
    from db import connection
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            """INSERT INTO requests (ts, model, provider, tier, difficulty,
                 tokens_in, tokens_out, latency, cost_usd, baseline_cost,
                 saved_usd, cached, fallbacks)
               VALUES (%(ts)s, %(model)s, %(provider)s, %(tier)s,
                 %(difficulty)s, %(tokens_in)s, %(tokens_out)s, %(latency)s,
                 %(cost_usd)s, %(baseline_cost)s, %(saved_usd)s, %(cached)s,
                 %(fallbacks)s)""", row)
        conn.commit()


def _rows() -> list[dict]:
    if use_memory():
        with _lock:
            return list(_mem)
    from db import connection
    with connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT * FROM requests ORDER BY ts DESC LIMIT 5000")
        return cur.fetchall()


def stats() -> dict:
    rows = _rows()
    if not rows:
        return {"requests": 0}
    n = len(rows)
    spent = sum(r["cost_usd"] for r in rows)
    base = sum(r["baseline_cost"] for r in rows)
    saved = sum(r["saved_usd"] for r in rows)
    by_model: dict[str, dict] = {}
    for r in rows:
        m = by_model.setdefault(r["model"], {
            "model": r["model"], "provider": r["provider"], "requests": 0,
            "cost_usd": 0.0, "latency_sum": 0.0, "cached": 0})
        m["requests"] += 1
        m["cost_usd"] += r["cost_usd"]
        m["latency_sum"] += r["latency"]
        m["cached"] += 1 if r["cached"] else 0
    for m in by_model.values():
        m["avg_latency"] = round(m["latency_sum"] / m["requests"], 3)
        m["cost_usd"] = round(m["cost_usd"], 4)
        del m["latency_sum"]
    tiers: dict[str, int] = {}
    for r in rows:
        tiers[r["tier"]] = tiers.get(r["tier"], 0) + 1
    recent = [{k: r[k] for k in ("ts", "model", "provider", "tier",
                                 "difficulty", "latency", "cost_usd",
                                 "saved_usd", "cached")} for r in rows[-25:]]
    recent.reverse()
    return {
        "requests": n,
        "spent_usd": round(spent, 4),
        "baseline_usd": round(base, 4),
        "saved_usd": round(saved, 4),
        "saved_pct": round(100 * saved / base, 1) if base else 0.0,
        "avg_latency": round(sum(r["latency"] for r in rows) / n, 3),
        "cache_hits": sum(1 for r in rows if r["cached"]),
        "by_model": sorted(by_model.values(),
                           key=lambda m: m["requests"], reverse=True),
        "by_tier": tiers,
        "recent": recent,
    }


def clear() -> None:
    if use_memory():
        with _lock:
            _mem.clear()
        return
    from db import connection
    with connection() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM requests")
        conn.commit()
