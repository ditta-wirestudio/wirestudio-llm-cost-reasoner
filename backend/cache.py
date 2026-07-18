"""Exact-match response cache: identical (messages, params) within TTL is a
free, zero-latency hit — the cheapest token is the one you never buy.

LRU with TTL, in-process. Deliberately simple: semantic caching is a roadmap
item; exact-match already captures retries, refreshes, and repeated workflows.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from threading import Lock

from settings import settings

_lock = Lock()
_store: OrderedDict[str, tuple[float, dict]] = OrderedDict()
hits = 0
misses = 0


def key_for(messages: list[dict], model: str, temperature: float,
            max_tokens: int | None) -> str:
    payload = json.dumps({"m": messages, "model": model, "t": temperature,
                          "mt": max_tokens}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def get(key: str) -> dict | None:
    global hits, misses
    if not settings.cache_enabled:
        return None
    with _lock:
        entry = _store.get(key)
        if entry is None:
            misses += 1
            return None
        ts, value = entry
        if time.time() - ts > settings.cache_ttl_seconds:
            del _store[key]
            misses += 1
            return None
        _store.move_to_end(key)
        hits += 1
        return dict(value)


def put(key: str, value: dict) -> None:
    if not settings.cache_enabled:
        return
    with _lock:
        _store[key] = (time.time(), dict(value))
        _store.move_to_end(key)
        while len(_store) > settings.cache_max_entries:
            _store.popitem(last=False)


def stats() -> dict:
    with _lock:
        total = hits + misses
        return {"entries": len(_store), "hits": hits, "misses": misses,
                "hit_rate": round(hits / total, 3) if total else 0.0}


def clear() -> None:
    global hits, misses
    with _lock:
        _store.clear()
        hits = misses = 0
