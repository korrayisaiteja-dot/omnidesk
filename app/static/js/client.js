/**
 * Chat client: talks to POST /chat and renders replies.
 * All picker rendering is delegated to the separate pickers module.
 */
import { renderWidget, lockAll } from "/static/pickers/pickers.js";

const NAMES = { shop: ["NovaMart", "N"], bank: ["Kaveri Bank", "K"], clinic: ["CareWell Clinic", "C"] };
const sessions = {}, logs = {}, turnsByBiz = {};
let biz = "shop";
let busy = false;
const $ = (s) => document.querySelector(s);
const log = $("#log");

// ------------------------------------------------------------------ api --
export const api = {
  async chat(payload) {
    const res = await fetch("/chat", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sid(biz), business: biz, ...payload }),
    });
    if (!res.ok) throw new Error(`chat failed: ${res.status}`);
    return res.json();
  },
  status: () => fetch("/status").then((r) => r.json()),
  tickets: () => fetch("/api/handoff").then((r) => r.json()),
};

function sid(b) {
  return (sessions[b] ||= (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2)).slice(0, 24));
}

// ------------------------------------------------------------ rendering --
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function md(s) {
  return esc(s)
    .replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
    .replace(/^&gt; ?(.*)$/gm, "<blockquote>$1</blockquote>")
    .replace(/\[(\d)\]/g, "<sup>[$1]</sup>");
}

const scroll = () => (log.scrollTop = log.scrollHeight);

function addUser(text) {
  const d = document.createElement("div");
  d.className = "msg user";
  d.textContent = text;
  log.appendChild(d);
  scroll();
}

function addBot(r) {
  const d = document.createElement("div");
  d.className = "msg bot";
  d.innerHTML = `<div class="bubble">${md(r.text)}</div>`;
  const meta = [];
  if (r.provider) meta.push(`✨ ${r.provider.split(":")[0]}`);
  if (r.sources?.length) meta.push(`📄 ${r.sources.length} source${r.sources.length > 1 ? "s" : ""}`);
  if (r.api_calls?.length) meta.push(`🔌 ${r.api_calls.length} API call${r.api_calls.length > 1 ? "s" : ""}`);
  if (r.handoff) meta.push(`👤 ticket ${r.handoff.id}`);
  if (meta.length) d.insertAdjacentHTML("beforeend", `<div class="meta">${meta.map((m) => `<span class="chip-meta">${esc(m)}</span>`).join("")}</div>`);
  for (const w of r.widgets || []) {
    d.appendChild(renderWidget(w, ({ action, value, label }) => send({ action: { name: action, value, label } })));
  }
  log.appendChild(d);
  scroll();
}

function addTurn(q, r) {
  (turnsByBiz[biz] ||= []).unshift({ q, r });
  renderTurns();
  if (r.handoff) loadOwner();
}

function renderTurns() {
  const list = turnsByBiz[biz] || [];
  const el = $("#turns");
  if (!list.length) {
    el.innerHTML = `<p class="empty">Each reply shows its intent, the AI model used, the business APIs called and the help-centre sources.</p>`;
    return;
  }
  el.innerHTML = list.slice(0, 12).map(({ q, r }) => `
    <div class="turn"><div class="q" title="${esc(q)}">“${esc(q)}”</div>
      <div class="kv"><span>Intent</span><span><code>${esc(r.intent || "–")}</code></span>
      <span>Model</span><span>${r.provider ? esc(r.provider) : '<span class="empty">rules / none</span>'}</span>
      <span>APIs</span><span>${r.api_calls?.length ? r.api_calls.map((c) => `<code>${esc(c)}</code>`).join("<br>") : '<span class="empty">none</span>'}</span></div>
      ${(r.sources || []).map((s) => `<div class="src">[${s.n}] ${esc(s.source)}${s.section ? ` · ${esc(s.section)}` : ""}</div>`).join("")}
    </div>`).join("");
}

async function loadOwner() {
  try {
    const t = await api.tickets();
    $("#owner").innerHTML = t.length
      ? t.slice().reverse().map((x) => `<div class="turn"><div class="q">${esc(x.id)} · ${esc(x.business)}</div>
        <div class="kv"><span>Reason</span><span>${esc(x.reason)}</span><span>Status</span><span>${esc(x.status)}</span>
        <span>Last msg</span><span>${esc((x.transcript.filter((m) => m.role === "user").pop() || {}).text || "–")}</span></div></div>`).join("")
      : `<p class="empty">No tickets yet. Type “talk to a human” to create one.</p>`;
  } catch { /* ignore */ }
}

async function refreshStatus() {
  try {
    const s = await api.status();
    $("#providers").innerHTML = s.llm_providers.length
      ? s.llm_providers.map((p) => `<span class="pill"><span class="dot ${p.healthy ? "ok" : "bad"}"></span>${esc(p.provider.split(":")[0])}</span>`).join("")
      : `<span class="pill"><span class="dot off"></span>No AI key set: rules + excerpts</span>`;
    $("#retrieval").textContent = s.retrieval;
  } catch { /* ignore */ }
}

// -------------------------------------------------------------- actions --
async function send(payload) {
  if (busy) return;
  busy = true;
  const label = payload.message ?? payload.action?.label ?? payload.action?.value;
  if (label) addUser(label);
  const t = document.createElement("div");
  t.className = "typing";
  t.textContent = "typing…";
  log.appendChild(t);
  scroll();
  try {
    const r = await api.chat(payload);
    t.remove();
    addBot(r);
    if (label) addTurn(label, r);
  } catch {
    t.remove();
    addBot({ text: "Sorry, I can't reach the server right now. Please try again." });
  } finally {
    busy = false;
    logs[biz] = log.innerHTML;
    refreshStatus();
  }
}

function switchBiz(b) {
  logs[biz] = log.innerHTML;
  biz = b;
  document.body.dataset.biz = b;
  document.querySelectorAll("#biz button").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.b === b)));
  $("#bizsel").value = b;
  $("#bizname").textContent = `${NAMES[b][0]} support`;
  $("#avatar").textContent = NAMES[b][1];
  renderTurns();
  if (logs[b]) {
    log.innerHTML = logs[b];
    lockAll(log); // restored HTML has no click handlers, so old pickers become read-only
    scroll();
  } else {
    log.innerHTML = "";
    send({ message: "" });
  }
}

document.querySelectorAll("#biz button").forEach((b) => (b.onclick = () => b.dataset.b !== biz && switchBiz(b.dataset.b)));
$("#bizsel").onchange = (e) => e.target.value !== biz && switchBiz(e.target.value);
document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => {
  document.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  $("#turns").hidden = b.dataset.t !== "turns";
  $("#owner").hidden = b.dataset.t !== "owner";
  if (b.dataset.t === "owner") loadOwner();
}));
$("#f").onsubmit = (e) => {
  e.preventDefault();
  const v = $("#q").value.trim();
  if (!v) return;
  $("#q").value = "";
  send({ message: v });
};
$("#reset").onclick = () => {
  sessions[biz] = null; logs[biz] = null; turnsByBiz[biz] = [];
  renderTurns(); log.innerHTML = ""; send({ message: "" });
};

refreshStatus();
send({ message: "" });
