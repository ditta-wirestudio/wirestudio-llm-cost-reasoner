"""LLM Cost & Latency Router — drop-in OpenAI-compatible proxy.

Point any OpenAI SDK at this server (base_url) and keep your code unchanged:
easy prompts route to cheap models, hard ones to strong models, failures fall
back across providers, repeats hit the cache — and the dashboard shows exactly
how much money that saved.

    uvicorn main:app --reload   (run from backend/)
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

import cache
import providers
import reqlog
import router as router_mod
from settings import settings

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("ACTIVE CONFIG → mock=%s | store=%s | baseline=%s | providers=%s",
             settings.mock_active,
             "memory" if reqlog.use_memory() else "postgres",
             settings.baseline_model,
             [p for p in ("openai", "anthropic", "groq")
              if getattr(settings, f"{p}_api_key")] or "(mock)")
    reqlog.init()
    yield


app = FastAPI(title="LLM Cost & Latency Router", version="1.0.0",
              lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_list,
                   allow_methods=["*"], allow_headers=["*"])


def check_client_key(authorization: str | None) -> None:
    keys = settings.client_key_list
    if not keys:
        return
    token = (authorization or "").removeprefix("Bearer ").strip()
    if token not in keys:
        raise HTTPException(401, "invalid or missing API key")


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(system|user|assistant)$")
    content: str


class ChatBody(BaseModel):
    model: str = "auto"                       # "auto" = let the router decide
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=1.0, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1, le=32768)
    stream: bool = False                      # accepted; streaming not yet supported


@app.get("/healthz")
def healthz():
    return {"status": "ok", "mock": settings.mock_active,
            "store": "memory" if reqlog.use_memory() else "postgres",
            "cache": cache.stats()}


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatBody, request: Request,
                           authorization: str | None = Header(default=None)):
    check_client_key(authorization)
    if body.stream:
        raise HTTPException(400, "streaming not supported yet — set stream=false")
    messages = [m.model_dump() for m in body.messages]

    ck = cache.key_for(messages, body.model, body.temperature, body.max_tokens)
    cached = cache.get(ck)
    if cached is not None:
        result = {**cached, "cached": True, "latency": 0.0,
                  "cost_usd": 0.0, "saved_usd": cached["baseline_cost_usd"]}
        reqlog.record(result)
        return _openai_shape(result)

    try:
        result = router_mod.route(messages, requested_model=body.model,
                                  temperature=body.temperature,
                                  max_tokens=body.max_tokens)
    except router_mod.NoProviderAvailable as e:
        raise HTTPException(502, str(e))
    result["cached"] = False
    cache.put(ck, result)
    reqlog.record(result)
    return _openai_shape(result)


def _openai_shape(r: dict) -> dict:
    """OpenAI chat-completion response shape + an extra `router` block.
    Standard SDKs ignore unknown fields, so the proxy stays drop-in."""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": r["model"],
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": r["content"]}}],
        "usage": {"prompt_tokens": r["tokens_in"],
                  "completion_tokens": r["tokens_out"],
                  "total_tokens": r["tokens_in"] + r["tokens_out"]},
        "router": {
            "provider": r["provider"], "tier": r.get("tier"),
            "difficulty": r.get("difficulty"), "cached": r.get("cached", False),
            "latency_s": round(r["latency"], 3),
            "cost_usd": r["cost_usd"],
            "baseline_model": r.get("baseline_model"),
            "baseline_cost_usd": r.get("baseline_cost_usd"),
            "saved_usd": r["saved_usd"],
            "preferred_model": r.get("preferred_model"),
            "preferred_provider": r.get("preferred_provider"),
            "downgrade_reason": r.get("downgrade_reason"),
            "fallbacks": r.get("fallbacks", []),
        },
    }


@app.get("/api/stats")
def api_stats():
    return {**reqlog.stats(), "cache": cache.stats(),
            "baseline_model": settings.baseline_model,
            "mock": settings.mock_active}


@app.get("/api/models")
def api_models():
    return [{"model": m.name, "provider": m.provider, "tier": m.tier,
             "in_per_1m": m.in_price, "out_per_1m": m.out_price}
            for m in providers.CATALOG]


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD_HTML


DASHBOARD_HTML = """<!doctype html><html><head><meta charset="utf-8">
<title>LLM Cost Router</title>
<style>
 body{font:15px/1.5 -apple-system,Segoe UI,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#111}
 h1{font-size:1.4rem} .cards{display:flex;gap:1rem;margin:1.5rem 0;flex-wrap:wrap}
 .card{flex:1;min-width:150px;border:1px solid #eee;border-radius:10px;padding:1rem}
 .card .n{font-size:1.9rem;font-weight:700} .card .l{color:#888;font-size:.85rem;text-transform:uppercase}
 .green{color:#0a7d33} table{width:100%;border-collapse:collapse;margin-top:.6rem}
 th,td{text-align:left;padding:.45rem;border-bottom:1px solid #eee;font-size:.9rem}
 .bad{color:#c0392b} .pill{display:inline-block;border-radius:6px;padding:.05rem .5rem;font-size:.8rem;background:#eef4ff}
 .tier-cheap{background:#e8f8ee}.tier-mid{background:#fff6e0}.tier-strong{background:#fdeaea}
 h2{font-size:1.05rem;margin-top:1.6rem}
 .toggle{font:inherit;font-size:.8rem;padding:.15rem .6rem;border:1px solid #ccc;background:#fff;border-radius:6px;cursor:pointer}
 .toggle.on{background:#111;color:#fff;border-color:#111}
 .md h1,.md h2,.md h3{font-size:1rem;margin:.7rem 0 .3rem}
 .md p{margin:.4rem 0} .md ul,.md ol{margin:.3rem 0;padding-left:1.3rem}
 .md pre{background:#f4f4f4;padding:.7rem;border-radius:8px;overflow-x:auto;font-size:.85rem}
 .md code{background:#f4f4f4;padding:.1rem .35rem;border-radius:4px;font-size:.85rem}
 .md pre code{padding:0;background:none}
 .md blockquote{border-left:3px solid #ddd;margin:.4rem 0;padding:.1rem .8rem;color:#555}
</style>
<script src="https://cdnjs.cloudflare.com/ajax/libs/marked/12.0.0/marked.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/dompurify/3.0.8/purify.min.js"></script>
</head><body>
<h1>LLM Cost &amp; Latency Router</h1>
<p style="color:#666;margin-top:.2rem">Drop-in OpenAI-compatible proxy: easy prompts → cheap models,
hard prompts → strong models, with cross-provider fallback and caching.
Savings are measured against <b id="baseline">…</b>.</p>

<section style="border:1px solid #eee;border-radius:10px;padding:1rem 1.25rem;margin:1.2rem 0">
 <h2 style="font-size:1.05rem;margin:.2rem 0 .8rem">Try it — send a prompt through the router</h2>
 <div style="display:flex;gap:.5rem">
   <input id="q" placeholder="e.g. Summarize this email… / Design a rate-limiting architecture…"
          style="flex:1;padding:.6rem;border:1px solid #ccc;border-radius:8px;font:inherit"
          onkeydown="if(event.key==='Enter')ask()">
   <button onclick="ask()" id="askbtn"
     style="font:inherit;padding:.5rem 1.1rem;border:1px solid #0b62d6;background:#0b62d6;color:#fff;border-radius:8px;cursor:pointer">Send</button>
 </div>
 <div id="answer" style="margin-top:1rem"></div>
</section>

<div class="cards" id="cards"><p>Loading…</p></div>
<h2>Traffic by model</h2><table id="models"><thead>
<tr><th>Model</th><th>Provider</th><th>Requests</th><th>Cached</th><th>Avg latency</th><th>Spend</th></tr>
</thead><tbody></tbody></table>
<h2>Recent requests</h2><table id="recent"><thead>
<tr><th>Time</th><th>Model</th><th>Tier</th><th>Difficulty</th><th>Latency</th><th>Cost</th><th>Saved</th></tr>
</thead><tbody></tbody></table>
<script>
function esc(s){return String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
async function ask(){
 const q=document.getElementById('q').value.trim(); if(!q)return;
 const box=document.getElementById('answer'), btn=document.getElementById('askbtn');
 btn.disabled=true; box.innerHTML='<em>Routing…</em>';
 try{
  const r=await fetch('/v1/chat/completions',{method:'POST',
    headers:{'content-type':'application/json'},
    body:JSON.stringify({model:'auto',messages:[{role:'user',content:q}]})});
  const d=await r.json();
  if(!r.ok){box.innerHTML='<span class="bad">Error: '+esc(d.detail||('HTTP '+r.status))+'</span>';return;}
  const m=d.router;
  box.innerHTML=`
   <div style="color:#666;font-size:.9rem;margin-bottom:.5rem">Q: ${esc(q)}</div>
   <div style="display:flex;gap:.4rem;flex-wrap:wrap;margin-bottom:.6rem">
     <span class="pill" style="background:#111;color:#fff;font-weight:600">${esc(d.model)}</span>
     <span class="pill">${esc(m.provider)}</span>
     <span class="pill tier-${esc(m.tier)}">tier: ${esc(m.tier)}</span>
     <span class="pill">difficulty ${m.difficulty}</span>
     <span class="pill">${m.latency_s}s</span>
     <span class="pill">cost $${m.cost_usd}</span>
     <span class="pill" style="background:#e8f8ee;color:#0a7d33;font-weight:600">saved $${m.saved_usd}</span>
     ${m.cached?'<span class="pill" style="background:#f3e8ff">from cache — free</span>':''}
   </div>
   ${m.downgrade_reason?`<div style="background:#fff6e0;border:1px solid #f0dfa8;border-radius:8px;padding:.5rem .8rem;margin-bottom:.6rem;font-size:.88rem">
     ⚠ should use <b>${esc(m.preferred_model)}</b> (${esc(m.preferred_provider)}) →
     using <b>${esc(d.model)}</b> — ${esc(m.downgrade_reason)}</div>`:''}
   <div style="display:flex;gap:.4rem;margin-bottom:.4rem">
     <button class="toggle on" id="btn-md" onclick="showAnswer('md')">Markdown</button>
     <button class="toggle" id="btn-raw" onclick="showAnswer('raw')">Raw</button>
   </div>
   <div id="ansbody" style="background:#fafafa;border:1px solid #eee;border-radius:8px;padding:.9rem"></div>
   <div style="color:#999;font-size:.8rem;margin-top:.4rem">baseline ${esc(m.baseline_model)} would have cost $${m.baseline_cost_usd}</div>`;
  window._answerText=d.choices[0].message.content;
  showAnswer('md');
  load();
 }catch(e){box.innerHTML='<span class="bad">Request failed: '+esc(e)+'</span>';}
 finally{btn.disabled=false;}
}
function showAnswer(mode){
 const body=document.getElementById('ansbody'); if(!body)return;
 const text=window._answerText||'';
 document.getElementById('btn-md').classList.toggle('on',mode==='md');
 document.getElementById('btn-raw').classList.toggle('on',mode==='raw');
 if(mode==='md'&&window.marked&&window.DOMPurify){
   body.className='md';
   body.style.whiteSpace='normal';
   body.innerHTML=DOMPurify.sanitize(marked.parse(text));
 }else{
   body.className='';
   body.style.whiteSpace='pre-wrap';
   body.textContent=text;
 }
}
async function load(){
 const cards=document.getElementById('cards');
 try{
  const r=await fetch('/api/stats'); const d=await r.json();
  document.getElementById('baseline').textContent=d.baseline_model;
  if(!d.requests){cards.innerHTML='<p>No traffic yet. Point an OpenAI SDK at this server '+
    '(base_url) or run <code>python demo_traffic.py</code>.</p>';return;}
  cards.innerHTML=`
   <div class="card"><div class="n green">$${d.saved_usd}</div><div class="l">Saved vs ${esc(d.baseline_model)}</div></div>
   <div class="card"><div class="n">${d.saved_pct}%</div><div class="l">Bill reduction</div></div>
   <div class="card"><div class="n">$${d.spent_usd}</div><div class="l">Actual spend</div></div>
   <div class="card"><div class="n">${d.avg_latency}s</div><div class="l">Avg latency</div></div>
   <div class="card"><div class="n">${d.requests}</div><div class="l">Requests (${d.cache_hits} cached)</div></div>`;
  const mt=document.querySelector('#models tbody'); mt.innerHTML='';
  d.by_model.forEach(m=>mt.insertAdjacentHTML('beforeend',
   `<tr><td>${esc(m.model)}</td><td>${esc(m.provider)}</td><td>${m.requests}</td>
    <td>${m.cached}</td><td>${m.avg_latency}s</td><td>$${m.cost_usd}</td></tr>`));
  const rt=document.querySelector('#recent tbody'); rt.innerHTML='';
  d.recent.forEach(x=>rt.insertAdjacentHTML('beforeend',
   `<tr><td>${new Date(x.ts*1000).toLocaleTimeString()}</td><td>${esc(x.model)}</td>
    <td><span class="pill tier-${esc(x.tier)}">${esc(x.tier)}</span>${x.cached?' <span class="pill">cache</span>':''}</td>
    <td>${x.difficulty}</td><td>${x.latency}s</td><td>$${x.cost_usd}</td>
    <td class="green">$${x.saved_usd}</td></tr>`));
 }catch(e){cards.innerHTML='<p class="bad">Could not load stats: '+esc(e)+'</p>';}
}
load(); setInterval(load, 3000);
</script></body></html>"""
