"""Generate realistic mixed traffic against the router so the dashboard has
numbers to show. Works in mock mode (no API keys) — perfect for the demo video.

    python demo_traffic.py [n_requests] [base_url]
"""
from __future__ import annotations

import random
import sys

import httpx

BASE = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8080"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40

EASY = [
    "Summarize this in one sentence: our Q3 revenue grew 14% on stronger enterprise demand.",
    "Translate to French: the meeting is moved to Thursday.",
    "Classify the sentiment: 'the onboarding was painless and support replied fast'.",
    "Extract the email addresses from: contact bob@acme.com or sara@beta.io for details.",
    "Give me a title for a blog post about saving money on LLM API bills.",
]
MEDIUM = [
    "Draft a polite follow-up email to a client who hasn't replied to our proposal in 10 days.",
    "Explain the difference between vector search and keyword search for a non-technical PM.",
    "Write a product description for a smart water bottle, 3 short paragraphs.",
    "List pros and cons of monorepos for a 6-person startup and recommend one.",
]
HARD = [
    "Design a rate-limiting architecture for a multi-tenant FastAPI service on Postgres; "
    "discuss trade-offs between token bucket and sliding window, then implement the chosen "
    "one in Python with tests.",
    "Debug this: our async SQLAlchemy sessions deadlock under load when two workers update "
    "the same row; propose a fix with SELECT FOR UPDATE and explain isolation levels step by step.",
    "Refactor a 900-line Django view into services; outline the architecture, then write the "
    "core service class with full error handling. ```python\ndef view(request): ...\n```",
]


def main() -> None:
    # deterministic mix (~55% easy / 30% medium / 15% hard) so every demo run
    # shows all three tiers on the dashboard
    pattern = [EASY, EASY, MEDIUM, EASY, HARD, EASY, MEDIUM, EASY, MEDIUM, EASY]
    sent = 0
    with httpx.Client(timeout=90) as client:
        for i in range(N):
            pool = pattern[i % len(pattern)]
            prompt = random.choice(pool)
            resp = client.post(f"{BASE}/v1/chat/completions", json={
                "model": "auto",
                "messages": [{"role": "user", "content": prompt}]})
            resp.raise_for_status()
            meta = resp.json()["router"]
            sent += 1
            print(f"[{i+1:>3}/{N}] {meta['tier']:<7} {meta['provider']:<10}"
                  f" {resp.json()['model']:<26} ${meta['cost_usd']:<10}"
                  f" saved ${meta['saved_usd']}{'  (cache)' if meta['cached'] else ''}")
    print(f"\nDone — {sent} requests. Open {BASE}/ for the savings dashboard.")


if __name__ == "__main__":
    main()
