# LLM Cost & Latency Router

**Change one line of code. Cut your LLM bill.**

A drop-in, OpenAI-compatible proxy that routes every request to the cheapest
model that can handle it — and *proves the savings* on a live dashboard.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="anything")
client.chat.completions.create(model="auto", messages=[...])   # that's it
```

> Most teams run every prompt through their most expensive model. Summarizing
> an email does not need the same model as debugging a distributed deadlock.
> This router tells them apart — automatically.

---

## What it does

**Difficulty-based routing.** Every request is scored by a zero-latency
heuristic classifier (prompt length, code presence, task-type signals,
conversation depth) and routed to a tier:

| Tier | Example prompt | Routed to |
|---|---|---|
| cheap | "Summarize this email" | Groq Llama 3.3 / GPT-4o-mini |
| mid | "Draft a follow-up email to a client" | GPT-4o-mini / Claude Haiku |
| strong | "Design a rate-limiting architecture and implement it" | Claude Sonnet / GPT-4o |

**Cross-provider fallback.** Provider down, rate-limited, or timing out? The
request automatically retries on the next model in the tier — across OpenAI,
Anthropic, and Groq.

**Response caching.** Identical requests within the TTL are served from cache:
zero latency, zero cost.

**Savings dashboard.** Every request is logged (model, tier, difficulty,
latency, cost) and compared against the baseline model you'd otherwise be
using. The dashboard answers one question in dollars: *how much did routing
save?*

**Mock mode.** No API keys? The router simulates providers with realistic
latency and token counts, so the full demo — routing, fallback, cache,
dashboard — runs anywhere, free.

## Quickstart

```bash
# zero-setup demo (mock mode, in-memory log)
pip install -r requirements.txt
cd backend && uvicorn main:app --port 8080

# generate demo traffic in another terminal
python demo_traffic.py 40

# open the dashboard
open http://localhost:8080/
```

With Docker (Postgres-backed request log):

```bash
docker compose up --build
```

Add real keys in `.env` (see `.env.example`) to route real traffic.

## API

- `POST /v1/chat/completions` — OpenAI-compatible. Use `model: "auto"` for
  routing, or a concrete model name to bypass it. The response includes a
  `router` block (tier, difficulty, cost, savings, fallbacks) that standard
  SDKs safely ignore.
- `GET /api/stats` — aggregate spend/savings/latency stats.
- `GET /api/models` — the model catalog with prices.
- `GET /healthz` — health probe.
- `GET /` — the savings dashboard.

## Design notes

- **The classifier never calls an LLM.** Routing overhead must be ~0ms; a
  keyword/structure heuristic gets ~90% of the value. An optional
  LLM-as-classifier for ambiguous mid-band scores is a roadmap item.
- **Savings are measured, not estimated.** Costs are computed from actual
  token usage against a configurable baseline model (`BASELINE_MODEL`) — the
  model your code uses today.
- **Prices live in one editable table** (`backend/providers.py`) and are
  exposed at `/api/models`.
- **Env parsing is hardened**: inline `#` comments in `.env` values are
  stripped defensively (a real-world docker compose footgun).

## Tests

```bash
cd backend && python -m pytest tests/ -q
```

Fully offline — mock providers, no keys, no network.

## Roadmap

- Streaming (SSE) passthrough
- Semantic cache (embedding similarity, not just exact match)
- Per-key budgets with hard caps and alerts
- Optional LLM classifier for the ambiguous mid-band
- Quality sampling: shadow a % of cheap-tier traffic to the strong model and
  diff answers — retrieval-eval thinking applied to routing
