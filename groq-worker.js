// Gravitational Worker v3: Groq + Gemini + OpenRouter behind one endpoint. API keys live only in Worker secrets.
// Secrets (wrangler secret put NAME): GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY. Any subset works.
// Optional vars: ALLOWED_ORIGIN, GROQ_MODELS, GEMINI_MODEL, OPENROUTER_MODELS, GROQ_VISION_MODEL (comma lists, best first).
// TAVILY_API_KEY (secret) turns on POST /search; without it the page falls back to its own search.
// v3 changes: cooldowns are per model (a 429 on one Groq model no longer blocks the others), short default cooldown
// when the provider sends no retry-after, same-provider model fallback (e.g. 8b -> 70b), smaller prompts.
const ORIGIN = "https://austin2021737.github.io"; // your site's address, no trailing slash
const NAMES = ["groq", "gemini", "openrouter"];
const P = {
  groq: { url: "https://api.groq.com/openai/v1", key: "GROQ_API_KEY", ms: 15000, env: "GROQ_MODELS", def: ["openai/gpt-oss-20b", "openai/gpt-oss-120b"] },
  gemini: { url: "https://generativelanguage.googleapis.com/v1beta/openai", key: "GEMINI_API_KEY", ms: 45000, env: "GEMINI_MODEL", def: ["gemini-flash-latest"], vision: true },
  openrouter: { url: "https://openrouter.ai/api/v1", key: "OPENROUTER_API_KEY", ms: 45000, env: "OPENROUTER_MODELS", def: ["openrouter/free"], vision: true },
};
const LIGHT = /^(SIMPLE|CONVERSATIONAL)$/;
const REG = { t: 0, d: {} }, DOWN = {}, ST = {}; // live model registry, cooldowns (key "provider" or "provider|model"), stats (per Worker instance, reset on cold start)
for (const n of NAMES) ST[n] = { calls: 0, fails: 0, ms: 0, tokens: 0 };

const auth = (k) => ({ authorization: "Bearer " + k });
const canSee = (n, env) => P[n].vision || (n === "groq" && !!env.GROQ_VISION_MODEL);
const json = (o, status, cors, extra) => new Response(JSON.stringify(o), { status, headers: { ...cors, "content-type": "application/json", ...extra } });
const cool = (k, secs) => { DOWN[k] = Date.now() + secs * 1e3; };
const isDown = (k) => (DOWN[k] || 0) > Date.now();

// Dynamic model registry: refreshed from each provider's own model list (cached 6 hours).
async function registry(env, force) {
  if (!force && REG.t && Date.now() - REG.t < 216e5) return REG.d;
  const get = async (url, h) => { try { const r = await fetch(url, { headers: h, signal: AbortSignal.timeout(8000) }); const j = await r.json(); return j.data || j.models || null; } catch { return null; } };
  const d = {};
  if (env.GROQ_API_KEY) { const l = await get(P.groq.url + "/models", auth(env.GROQ_API_KEY)); if (l) d.groq = l.filter(m => m.active !== false && !/whisper|guard|tts|playai|orpheus|embed/i.test(m.id)).map(m => ({ id: m.id, ctx: m.context_window })); }
  if (env.GEMINI_API_KEY) { const l = await get(P.gemini.url + "/models", auth(env.GEMINI_API_KEY)); if (l) d.gemini = l.map(m => ({ id: String(m.id).replace(/^models\//, "") })).filter(m => /^gemini/.test(m.id)); }
  const l = await get(P.openrouter.url + "/models", env.OPENROUTER_API_KEY ? auth(env.OPENROUTER_API_KEY) : {});
  if (l) d.openrouter = l.map(m => ({ id: m.id, ctx: m.context_length, vision: ((m.architecture || {}).input_modalities || []).includes("image"), tools: (m.supported_parameters || []).includes("tools"), price: (+(m.pricing || {}).prompt || 0) + (+(m.pricing || {}).completion || 0) }));
  if (Object.keys(d).length) { REG.t = Date.now(); REG.d = d; }
  return REG.d;
}

// Models to try for a provider: configured preference list, kept only if the live registry still lists them.
function pick(n, env, img) {
  if (n === "groq" && img) return [env.GROQ_VISION_MODEL];
  const cfg = String(env[P[n].env] || "").split(",").map(s => s.trim()).filter(Boolean), prefs = cfg.length ? cfg : P[n].def, live = REG.d[n];
  if (!live) return prefs;
  let ok = prefs.filter(id => live.some(m => m.id === id && (!img || n !== "openrouter" || m.vision)));
  if (!ok.length && n === "groq" && live.length) ok = [live[0].id]; // preferred Groq models retired: use any live chat model
  return ok.length ? ok : prefs.slice(0, 1);
}

// Models of a provider that are not cooling down right now.
const avail = (n, env, img) => isDown(n) ? [] : pick(n, env, img).filter(id => id && !isDown(n + "|" + id));
// Seconds until a provider has at least one usable model again.
const eta = (n, env, img) => Math.max(0, Math.ceil((Math.max(DOWN[n] || 0, Math.min(...pick(n, env, img).map(id => DOWN[n + "|" + id] || 0))) - Date.now()) / 1e3));

function prep(body) {
  let m = (Array.isArray(body.messages) ? body.messages : []).filter(x => x && typeof x.content === "string" && x.content.trim() && ["system", "user", "assistant"].includes(x.role)).map((x, i, all) => ({ role: x.role, content: x.content.slice(0, x.role === "system" || i === all.length - 1 ? 60000 : 12000) })); // the newest message may carry an attached file
  m = [...m.filter(x => x.role === "system").slice(0, 2), ...m.filter(x => x.role !== "system").slice(-8)]; // keep the persona, trim old turns
  const img = typeof body.image === "string" && /^data:image\//.test(body.image) && body.image.length < 8e6 ? body.image : "";
  if (img) for (let i = m.length - 1; i >= 0; i--) if (m[i].role === "user") { m[i] = { role: "user", content: [{ type: "text", text: m[i].content }, { type: "image_url", image_url: { url: img } }] }; break; }
  return { m, img: !!img };
}

// Used only when the page does not choose a provider.
function auto(m, img) {
  const u = m.filter(x => x.role === "user").pop(), s = u ? (typeof u.content === "string" ? u.content : u.content[0].text) : "";
  return img || s.length > 600 || /```|\b(code|debug|script|function|regex|sql|analy[sz]e|compare|explain|plan|research|essay)\b/i.test(s) ? "gemini" : "groq";
}

// One upstream call. g = the model id(s) to send (several only for OpenRouter's own model fallback).
async function call(n, env, m, img, max, cls, g) {
  const p = P[n], t0 = Date.now(), s = ST[n], key = n + "|" + g[0];
  const body = { model: g[0], messages: m, stream: false };
  if (n === "groq") { body.max_tokens = max || 1000; if (/gpt-oss/.test(g[0])) { body.max_tokens = Math.max(body.max_tokens * 2, 1000); body.reasoning_effort = "low"; } } // reasoning tokens count toward the limit
  if (n === "gemini") { body.max_tokens = max ? Math.max(max * 2, 1000) : 4000; body.reasoning_effort = "low"; } // thinking tokens count toward the limit
  if (n === "openrouter") {
    body.max_tokens = max || 2000; body.usage = { include: true };
    if (g.length > 1) { delete body.model; body.models = g.slice(0, 3); } // model fallbacks
    body.provider = { sort: LIGHT.test(cls || "") ? "latency" : "price", allow_fallbacks: true };
  }
  s.calls++;
  let res, j, status = 0;
  try {
    res = await fetch(p.url + "/chat/completions", { method: "POST", headers: { ...auth(env[p.key]), "content-type": "application/json", ...(n === "openrouter" ? { "http-referer": ORIGIN, "x-title": "Gravitational" } : {}) }, body: JSON.stringify(body), signal: AbortSignal.timeout(p.ms) });
    status = res.status; j = await res.json();
  } catch { status = status || 504; }
  const text = j && j.choices && j.choices[0] && j.choices[0].message && j.choices[0].message.content;
  const ok = status >= 200 && status < 300 && typeof text === "string" && text.trim() !== "" && !/<\/?(?:tool_call|arg_key|arg_value)\b|tool_call>/i.test(text); // leaked tool-call text counts as a failure
  const ms = Date.now() - t0;
  if (ok) { s.ms += ms; s.tokens += (j.usage && j.usage.total_tokens) || 0; return { ok, j, ms, ids: g }; }
  s.fails++; const soft = status < 300; if (soft) status = 502;
  const em = (j && j.error && (j.error.message || j.error)) || (soft ? "empty or malformed reply" : ""); // keep the provider's reason so failures are diagnosable
  if (status === 429) cool(key, Math.min(Math.max(+(res && res.headers.get("retry-after")) || 15, 5), 120)); // short default: free-tier windows are per minute
  else if (soft) cool(key, 10);
  else if (status >= 500) cool(key, 20);
  else if (status === 404) cool(key, 300); // model retired or wrong id
  else if (status === 401 || status === 403) cool(n, 300); // bad key: whole provider
  else if (status === 402) cool(n, 600); // out of credits: stop retrying for ten minutes
  return { ok: false, status, msg: String(em || "").slice(0, 140) };
}

// Try a provider's usable models in order (e.g. llama 8b, then 70b) before giving up on the provider.
async function attempt(n, env, m, img, max, cls) {
  let ids = avail(n, env, img); if (!ids.length) ids = pick(n, env, img).filter(Boolean); // forced single-provider requests still try
  const groups = n === "openrouter" ? [ids] : ids.slice(0, 2).map(x => [x]);
  let r = { ok: false, status: 503, msg: "no model available" };
  for (const g of groups) { r = await call(n, env, m, img, max, cls, g); if (r.ok || isDown(n)) break; }
  return r;
}

// Web search through Tavily. The page sends {q} and expects {results:[{title,url,snippet}]}.
async function search(body, env, cors) {
  const q = typeof body.q === "string" ? body.q.trim().slice(0, 400) : "";
  if (!q) return json({ error: "No query" }, 400, cors);
  if (!env.TAVILY_API_KEY) return json({ error: "Search is not set up" }, 501, cors);
  try {
    const r = await fetch("https://api.tavily.com/search", { method: "POST", headers: { ...auth(env.TAVILY_API_KEY), "content-type": "application/json" }, body: JSON.stringify({ query: q, search_depth: "basic", max_results: 6 }), signal: AbortSignal.timeout(12000) });
    const j = await r.json();
    if (!r.ok || !Array.isArray(j.results) || !j.results.length) return json({ error: "Search failed (" + r.status + ")" }, 502, cors);
    return json({ results: j.results.map(x => ({ title: String(x.title || x.url), url: x.url, snippet: String(x.content || "").slice(0, 600) })) }, 200, cors);
  } catch { return json({ error: "Search timed out or failed" }, 502, cors); }
}

async function chat(body, env, ctx, cors) {
  const { m, img } = prep(body);
  if (!m.some(x => x.role === "user")) return json({ error: { message: "No user message" } }, 400, cors);
  if (!REG.t) ctx.waitUntil(registry(env));
  const max = Math.min(Math.max(+body.max || 0, 0), 8192), named = NAMES.includes(body.brain), want = named ? body.brain : auto(m, img);
  let chain = [want, ...["gemini", "groq", "openrouter"].filter(n => n !== want)].filter(n => env[P[n].key] && (!img || canSee(n, env)));
  const live = chain.filter(n => avail(n, env, img).length); // skip providers whose models are all cooling down
  if (body.only) chain = chain.filter(n => n === want);
  else if (live.length) chain = live;
  else if (chain.length) { const wait = Math.max(1, Math.min(...chain.map(n => eta(n, env, img)))); return json({ error: { message: "All providers are rate-limited; try again in about " + wait + "s" } }, 429, cors, { "retry-after": String(wait) }); }
  if (!chain.length) return json({ error: { message: "No configured provider can handle this request" } }, 503, cors);
  const fails = [], tries = body.only ? 1 : 3; // never retry endlessly
  for (const n of chain.slice(0, tries)) {
    const r = await attempt(n, env, m, img, max, body.cls);
    if (r.ok) return json(r.j, 200, cors, { "x-brain": n, "x-model": String(r.j.model || r.ids[0]).slice(0, 80), "x-latency": String(r.ms), "x-fallback": fails.length ? "1" : "0" });
    fails.push(n + " " + r.status + (r.msg ? " (" + r.msg + ")" : ""));
  }
  return json({ error: { message: "All providers failed: " + fails.join("; ") } }, 502, cors);
}

export default {
  async fetch(req, env, ctx) {
    const origin = env.ALLOWED_ORIGIN || ORIGIN, url = new URL(req.url);
    const cors = {
      "access-control-allow-origin": origin,
      "access-control-allow-methods": "GET, POST, OPTIONS",
      "access-control-allow-headers": "content-type",
      "access-control-expose-headers": "x-brain, x-model, x-latency, x-fallback",
    };
    if (req.method === "OPTIONS") return new Response(null, { headers: cors });
    if (req.headers.get("origin") !== origin) return json({ error: "Forbidden" }, 403, cors);

    if (req.method === "POST" && url.pathname === "/") {
      let body; try { body = await req.json(); } catch { return json({ error: "Bad request" }, 400, cors); }
      return chat(body, env, ctx, cors);
    }
    if (req.method === "POST" && url.pathname === "/search") {
      let body; try { body = await req.json(); } catch { return json({ error: "Bad request" }, 400, cors); }
      return search(body || {}, env, cors);
    }
    if (req.method === "GET" && url.pathname === "/models") {
      const d = await registry(env, url.searchParams.has("refresh")), or = d.openrouter || [];
      return json({ updated: REG.t, groq: (d.groq || []).map(m => m.id), gemini: (d.gemini || []).map(m => m.id).slice(0, 60),
        openrouter: { count: or.length, vision: or.filter(m => m.vision).length, tools: or.filter(m => m.tools).length },
        chosen: Object.fromEntries(NAMES.map(n => [n, pick(n, env, false)])) }, 200, cors);
    }
    if (req.method === "GET" && url.pathname === "/stats") {
      const now = Date.now();
      return json({ stats: ST, cooldownSeconds: Object.fromEntries(Object.keys(DOWN).map(k => [k, Math.ceil((DOWN[k] - now) / 1e3)]).filter(([, v]) => v > 0)), configured: Object.fromEntries(NAMES.map(n => [n, !!env[P[n].key]])) }, 200, cors);
    }
    // MERGE POINT: paste your existing /speak, /image and /3d/* handlers here, before this 404.
    return json({ error: "Route not installed on this Worker" }, 404, cors);
  },
};
