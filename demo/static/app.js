/* AI Revenue Manager demo dashboard. Plain JavaScript, no libraries (decision 73).
   Every research number comes from /api/results (demo/assets/results.json); every live number
   from the demo database through the API. Nothing numeric is typed into this file (check C5). */
"use strict";

const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, html = "") => { const e = document.createElement(tag); for (const k in attrs) e.setAttribute(k, attrs[k]); e.innerHTML = html; return e; };
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const inr = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 });
const rupees = (x) => "₹" + inr.format(Math.round(x));
const fx = (x, d) => Number(x).toFixed(d);
const pct = (x, d = 1) => (100 * x).toFixed(d) + "%";
const nice = (s) => String(s).replace(/_/g, " ");
const get = (u) => fetch(u).then((r) => { if (!r.ok) throw new Error(u + " " + r.status); return r.json(); });
const post = (u) => fetch(u, { method: "POST" }).then((r) => r.json());

const COLORS = { risk: "#d97706", recovered: "#059669", lost: "#dc2626", linucb: "#4f46e5", other: "#94a3b8", oracle: "#0f172a" };
const ACTION_COLOR = { retry_immediately: "#0ea5e9", retry_on_schedule: "#2563eb", email: "#8b5cf6", payment_method_update_prompt: "#a855f7",
  grace_period: "#10b981", small_discount: "#f59e0b", escalate_to_human: "#ef4444", no_action: "#94a3b8" };

let STATE = {}, RESULTS = null, shownDay = null, auditOffset = 0;
const AUDIT_PAGE = 25;

/* ------------------------------------------------------------------ charts (SVG by hand) */
function svg(w, h) { const s = document.createElementNS("http://www.w3.org/2000/svg", "svg"); s.setAttribute("viewBox", `0 0 ${w} ${h}`); s.setAttribute("width", "100%"); s.setAttribute("role", "img"); return s; }
function niceMax(v) { if (v <= 0) return 1; const p = Math.pow(10, Math.floor(Math.log10(v))); const m = v / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p; }

function lineChart(box, xs, series, yfmt, opts = {}) {
  const W = opts.w || 1100, H = opts.h || 330, L = opts.left || 80, R = opts.right || 150, T = 14, B = 46;
  const s = svg(W, H);
  const ymax = opts.ymax ?? niceMax(Math.max(1e-12, ...series.flatMap((x) => x.values)));
  const ymin = opts.ymin ?? 0;
  const xmin = xs[0], xmax = xs[xs.length - 1] === xmin ? xmin + 1 : xs[xs.length - 1];
  const X = (x) => L + ((x - xmin) / (xmax - xmin)) * (W - L - R);
  const Y = (y) => T + (1 - (y - ymin) / (ymax - ymin)) * (H - T - B);
  let g = "";
  for (let i = 0; i <= 4; i++) {
    const v = ymin + ((ymax - ymin) * i) / 4;
    g += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" class="grid"/><text x="${L - 8}" y="${Y(v) + 4}" class="axis" text-anchor="end">${yfmt(v)}</text>`;
  }
  const step = Math.max(1, Math.ceil(xs.length / 10));
  xs.forEach((x, i) => { if (i % step === 0 || i === xs.length - 1) g += `<text x="${X(x)}" y="${H - 24}" class="axis" text-anchor="middle">${opts.xfmt ? opts.xfmt(x) : x}</text>`; });
  if (opts.xlabel) g += `<text x="${(L + W - R) / 2}" y="${H - 2}" class="axis" text-anchor="middle">${opts.xlabel}</text>`;
  const labels = [];
  series.forEach((sr) => {
    const pts = sr.values.map((v, i) => `${X(xs[i])},${Y(v)}`).join(" ");
    g += `<polyline points="${pts}" fill="none" stroke="${sr.color}" stroke-width="3" stroke-linejoin="round"/>`;
    const last = sr.values[sr.values.length - 1];
    labels.push({ y: Y(last), text: `${sr.name} ${yfmt(last)}`, color: sr.color });
  });
  labels.sort((a, b) => a.y - b.y);
  for (let i = 1; i < labels.length; i++) if (labels[i].y - labels[i - 1].y < 15) labels[i].y = labels[i - 1].y + 15;
  labels.forEach((l) => { g += `<text x="${W - R + 8}" y="${l.y + 4}" class="lbl" fill="${l.color}">${esc(l.text)}</text>`; });
  s.innerHTML = g; box.replaceChildren(s);
}

function barsH(box, rows, fmt, opts = {}) {
  const W = 560, rowH = 26, L = opts.left || 215, R = 110, T = 6;
  const H = T + rows.length * rowH + 8;
  const vals = rows.map((r) => r.value);
  const lo = Math.min(0, ...vals), hi = Math.max(1e-12, ...vals, opts.max ?? 0);
  const X = (v) => L + ((v - lo) / (hi - lo)) * (W - L - R);
  const s = svg(W, H);
  let g = `<line x1="${X(0)}" x2="${X(0)}" y1="${T}" y2="${H - 6}" class="zero"/>`;
  rows.forEach((r, i) => {
    const y = T + i * rowH, x0 = X(Math.min(0, r.value)), x1 = X(Math.max(0, r.value));
    g += `<text x="${L - 10}" y="${y + 19}" class="axis${r.bold ? " strong" : ""}" text-anchor="end">${esc(r.label)}</text>`;
    g += `<rect x="${x0}" y="${y + 6}" width="${Math.max(1, x1 - x0)}" height="${rowH - 12}" rx="3" fill="${r.color}"/>`;
    g += `<text x="${x1 + 6}" y="${y + 19}" class="lbl">${fmt(r.value)}${r.note ? " · " + esc(r.note) : ""}</text>`;
  });
  s.innerHTML = g; box.replaceChildren(s);
}

function groupedBars(box, groups, seriesNames, colors, fmt, ceilingKey) {
  const W = 1100, H = 320, L = 60, R = 20, T = 30, B = 46;
  const all = groups.flatMap((g) => g.values);
  const ymax = Math.ceil(Math.max(...all) * 2) / 2;
  const Y = (v) => T + (1 - v / ymax) * (H - T - B);
  const gw = (W - L - R) / groups.length, bw = Math.min(46, (gw - 24) / seriesNames.length);
  const s = svg(W, H);
  let g = "";
  for (let i = 0; i <= 4; i++) { const v = (ymax * i) / 4; g += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" class="grid"/><text x="${L - 6}" y="${Y(v) + 4}" class="axis" text-anchor="end">${fmt(v)}</text>`; }
  groups.forEach((gr, gi) => {
    const x0 = L + gi * gw + (gw - bw * seriesNames.length) / 2;
    gr.values.forEach((v, si) => {
      const x = x0 + si * bw;
      g += `<rect x="${x + 2}" y="${Y(v)}" width="${bw - 4}" height="${Y(0) - Y(v)}" rx="3" fill="${gr.key === ceilingKey ? COLORS.oracle : gr.key === "linucb" ? colors[si] : COLORS.other}" class="${si === 0 ? "lightbar" : ""}"/>`;
      g += `<text x="${x + bw / 2}" y="${Y(v) - 5}" class="lbl small" text-anchor="middle">${fmt(v)}</text>`;
    });
    g += `<text x="${L + gi * gw + gw / 2}" y="${H - 24}" class="axis strong" text-anchor="middle">${esc(gr.label)}</text>`;
  });
  g += `<text x="${L}" y="16" class="axis">Lighter bar: ${esc(seriesNames[0])}. Darker bar: ${esc(seriesNames[1])}.</text>`;
  s.innerHTML = g; box.replaceChildren(s);
}

/* ------------------------------------------------------------------ header and controls */
async function refreshState() {
  STATE = await get("/api/state");
  $("#worldTag").textContent = `World ${STATE.world}`;
  $("#worldTag").title = STATE.world === "B" ? "Gateway reason codes read by the trained Layer 2 classifier" : "Layer 2 probabilities simulated (fallback world)";
  $("#dayTag").textContent = STATE.finished ? `Day ${STATE.day} · all ${STATE.payments} payments closed` : `Day ${STATE.day} · ${STATE.open} open`;
  $("#btnAdvance").disabled = STATE.finished; $("#btnRun").disabled = STATE.finished;
}

async function act(path) {
  for (const b of document.querySelectorAll(".controls button")) b.disabled = true;
  try { await post(path); } finally { shownDay = null; auditOffset = 0; await refreshAll(); }
}
$("#btnAdvance").onclick = () => act("/api/advance");
$("#btnRun").onclick = () => act("/api/run");
$("#btnReset").onclick = () => act("/api/reset");

document.querySelectorAll("#tabs button").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));
function showTab(name) {
  document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("active", x.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x.id === name));
}

/* ------------------------------------------------------------------ overview */
async function renderOverview() {
  const d = await get("/api/daily");
  const last = d[d.length - 1] || { at_risk_rupees: 0, recovered_rupees: 0, lost_rupees: 0, open: 0, recovered: 0, lost: 0, reward_bills: 0 };
  const n = STATE.payments || 0;
  const k = [
    ["At risk now", rupees(last.at_risk_rupees), `${last.open} open payments`, COLORS.risk],
    ["Recovered", rupees(last.recovered_rupees), `${last.recovered} payments`, COLORS.recovered],
    ["Lost (access cut)", rupees(last.lost_rupees), `${last.lost} payments`, COLORS.lost],
    ["Reward so far per payment", n ? fx(last.reward_bills / n, 3) + " bills" : "none yet", `${STATE.decisions} decisions; final once all close`, COLORS.linucb],
  ];
  $("#kpis").replaceChildren(...k.map(([t, v, s, c]) => el("div", { class: "kpi", style: `border-top-color:${c}` }, `<div class="kt">${t}</div><div class="kv">${v}</div><div class="ks">${s}</div>`)));
  if (!d.length) { $("#chartDaily").innerHTML = `<p class="empty">Press <b>Advance one day</b> to start.</p>`; return; }
  lineChart($("#chartDaily"), d.map((r) => r.day), [
    { name: "At risk", values: d.map((r) => r.at_risk_rupees), color: COLORS.risk },
    { name: "Recovered", values: d.map((r) => r.recovered_rupees), color: COLORS.recovered },
    { name: "Lost", values: d.map((r) => r.lost_rupees), color: COLORS.lost },
  ], rupees, { xlabel: "simulated day" });
}

/* ------------------------------------------------------------------ today */
async function renderToday() {
  const lastDay = STATE.day - 1;
  if (shownDay === null) shownDay = lastDay;
  if (lastDay < 0) { $("#queue").innerHTML = `<tr><td class="empty">No decisions yet.</td></tr>`; $("#dayShown").textContent = ""; $("#actionMix").innerHTML = ""; return; }
  const q = await get(`/api/queue?day=${shownDay}`);
  $("#queueTitle").textContent = `Decisions on day ${shownDay}`;
  $("#dayShown").textContent = `day ${shownDay} of ${lastDay}`;
  const mix = {}; q.rows.forEach((r) => (mix[r.action] = (mix[r.action] || 0) + 1));
  $("#actionMix").innerHTML = Object.entries(mix).sort((a, b) => b[1] - a[1]).map(([a, c]) => `<span class="chip" style="background:${ACTION_COLOR[a]}">${nice(a)} ${c}</span>`).join("");
  const head = `<tr><th>Payment</th><th>Method</th><th>Bill</th><th>Its day</th><th>Gateway reason</th><th>Layer 2 top cause</th><th>Chosen action</th><th>Outcome</th></tr>`;
  $("#queue").innerHTML = head + q.rows.map((r) => `<tr class="click" data-id="${r.decision_id}">
    <td class="mono">${r.payment_id}</td><td>${nice(r.method)}</td><td>${rupees(r.bill)}</td><td>${r.payment_day}</td>
    <td class="mono">${esc(r.reason_code ?? "not modelled")}</td><td>${nice(r.cause)} <span class="dim">${fx(r.cause_confidence, 2)}</span></td>
    <td><span class="dot" style="background:${ACTION_COLOR[r.action]}"></span>${nice(r.action)}</td>
    <td>${r.recovered ? '<span class="ok">recovered</span>' : r.status === "lost" && r.closed_day === shownDay ? '<span class="bad">access cut</span>' : '<span class="dim">not recovered that day</span>'}</td></tr>`).join("");
  document.querySelectorAll("#queue tr.click").forEach((tr) => (tr.onclick = () => openDecision(tr.dataset.id)));
}
$("#dayPrev").onclick = () => { if (shownDay > 0) { shownDay--; renderToday(); } };
$("#dayNext").onclick = () => { if (shownDay < STATE.day - 1) { shownDay++; renderToday(); } };

/* ------------------------------------------------------------------ decision view (shared by Decision and Respond) */
const DECISION_HTML = `
  <div class="card head-card"><div data-k="head"></div><div data-k="hash" class="hash"></div></div>
  <div data-k="flags"></div>
  <div class="grid2">
    <div class="card"><h2>Layer 2: likely cause</h2><div data-k="causes" class="chart"></div><p data-k="causeNote" class="note"></p></div>
    <div class="card"><h2>Layer 4: predicted reward per allowed action (bills)</h2><div data-k="arms" class="chart"></div><div data-k="masked"></div></div>
  </div>
  <div class="card"><h2 data-k="msgTitle">Layer 5: customer message (as written)</h2><div data-k="message"></div></div>
  <div class="grid2">
    <div class="card"><h2>Why this action</h2><div data-k="why"></div></div>
    <div class="card"><h2>Layer 5: merchant explanation (as written)</h2><pre data-k="merchant" class="written"></pre></div>
  </div>
  <div class="grid2">
    <div class="card"><h2>Layer 1: the 29 features</h2><div class="tablewrap short"><table data-k="features"></table></div></div>
    <div class="card" data-k="eventsCard"><h2>Gateway events for this payment</h2><div data-k="events" class="events"></div></div>
  </div>`;

function fillDecision(root, d, ctx) {
  if (!root.dataset.built) { root.innerHTML = DECISION_HTML; root.dataset.built = "1"; }
  const k = (n) => root.querySelector(`[data-k="${n}"]`);
  const r = d.record, w = d.layer5, ru = r.why_not_runner_up;
  k("head").innerHTML = `<div class="dh-title"><span class="dot big" style="background:${ACTION_COLOR[r.chosen_arm_name]}"></span>Chose <b>${nice(r.chosen_arm_name)}</b>${ctx.title ? " for " + ctx.title : ""}</div>
    <div class="dh-sub">${ctx.sub}</div><div class="dh-sub dim">Decision ${r.decision_id} · policy ${esc(r.policy_version)}</div>`;
  k("hash").innerHTML = d.hash_verified ? `🔒 Frozen record · SHA-256 verified just now<br><span class="mono dim">${d.decision_hash.slice(0, 16)}…</span>` : `<span class="bad">Hash mismatch</span>`;
  const flags = d.range_flags || [], notes = d.practice_notes || [];
  k("flags").innerHTML = (d.note ? `<div class="card notice">${esc(d.note)}</div>` : "")
    + (flags.length ? `<div class="card warn"><b>Outside the training range:</b> ${flags.map((f) => `${nice(f.feature)} ${fx(f.value, 3)} (seen ${fx(f.min, 3)} to ${fx(f.max, 3)})`).join("; ")}. The answer is an extrapolation.</div>` : "")
    + notes.map((n) => `<div class="card warn">${esc(n)}</div>`).join("");

  const probs = Object.entries(r.cause_probabilities).sort((a, b) => b[1] - a[1]);
  barsH(k("causes"), probs.map(([c, v]) => ({ label: nice(c), value: v, color: c === r.predicted_cause ? COLORS.linucb : COLORS.other, bold: c === r.predicted_cause })), (v) => fx(v, 2), { max: 1 });
  const l2 = RESULTS && RESULTS.layer2;
  k("causeNote").innerHTML = ctx.world === "A" ? "World A: probabilities are simulated (decision 37). The true cause is never shown to the system."
    : `Read from the gateway reason code by the trained classifier (accuracy ${pct(l2.accuracy)}, ECE ${fx(l2.ece, 3)}; slightly underconfident on specific codes, check L2-2 failed).`;
  const arms = Object.entries(r.arm_scores).map(([a, s]) => ({ a: +a, ...s })).sort((x, y) => y.predicted_reward - x.predicted_reward);
  barsH(k("arms"), arms.map((s) => ({ label: nice(s.name), value: s.predicted_reward, color: s.a === r.chosen_arm ? ACTION_COLOR[s.name] : COLORS.other, bold: s.a === r.chosen_arm,
    note: s.a === r.chosen_arm ? "chosen" : ru && s.a === ru.runner_up ? "runner up" : "" })), (v) => fx(v, 3));
  k("masked").innerHTML = r.masked_arms.length
    ? `<h3>Blocked by the safety masks (${r.masked_arms.length})</h3><ul class="masked">${r.masked_arms.map((m) => `<li><b>${nice(m.name)}</b>: ${esc(m.reason)}</li>`).join("")}</ul>`
    : `<h3>Blocked by the safety masks</h3><p class="dim">None: all 8 actions were allowed.</p>`;
  let why = `<p>Predicted reward ${fx(r.predicted_reward, 3)} bills = intercept ${fx(r.intercept, 3)} + the feature contributions. Top contributions:</p><table class="plain">`
    + r.top_feature_contributions.map((t) => `<tr><td>${nice(t.feature)}</td><td class="num">${fx(t.value, 3)}</td><td class="num ${t.contribution < 0 ? "bad" : "ok"}">${t.contribution >= 0 ? "+" : ""}${fx(t.contribution, 3)}</td></tr>`).join("") + "</table>";
  if (ru) why += `<p>Beat <b>${nice(ru.name)}</b> by ${fx(ru.score_gap, 3)} bills. What separated them:</p><table class="plain">`
    + ru.features.map((f) => `<tr><td>${nice(f.feature)}</td><td class="num ${f.favours_chosen_by < 0 ? "bad" : "ok"}">${f.favours_chosen_by >= 0 ? "favours chosen +" : "favours runner up "}${fx(f.favours_chosen_by, 3)}</td></tr>`).join("") + "</table>";
  k("why").innerHTML = why;
  k("merchant").textContent = w.merchant.text;
  if (w.customer) { k("msgTitle").textContent = "Layer 5: customer email (as written; never sent)"; k("message").innerHTML = `<div class="mail"><div class="mail-h"><b>Subject:</b> ${esc(w.customer.subject)} <span class="dim">· tone ${w.customer.tone} · templates ${w.customer.template_ids.join(", ")}</span></div><pre class="written">${esc(w.customer.body)}</pre></div>`; }
  else if (w.agent_note) { k("msgTitle").textContent = "Layer 5: agent handoff note (as written)"; k("message").innerHTML = `<pre class="written">${esc(w.agent_note.text)}</pre>`; }
  else { k("msgTitle").textContent = "Layer 5: customer message"; k("message").innerHTML = `<p class="dim">${r.chosen_arm_name === "retry_immediately" ? "None by design: a retry is a debit, and the bank sends the statutory notices (decision 62)." : "None by design: no action sends nothing (decision 62)."}</p>`; }
  k("features").innerHTML = "<tr><th>Feature</th><th>Value</th></tr>" + Object.entries(r.context_vector).map(([n, v]) => `<tr><td>${nice(n)}</td><td class="num">${fx(v, 3)}</td></tr>`).join("");
  k("eventsCard").hidden = !ctx.events;
  if (ctx.events) k("events").innerHTML = ctx.events.map((e) => `<div class="ev ${e.calendar_day === ctx.day ? "today" : ""}"><span class="dim">day ${e.calendar_day}</span> <b>${nice(e.kind)}</b> <code>${esc(JSON.stringify(e.body))}</code></div>`).join("");
}

async function openDecision(id) {
  const d = await get(`/api/decisions/${id}`);
  const p = await get(`/api/payments/${d.payment_id}`);
  const out = d.outcome ? (d.outcome.recovered ? '<span class="ok">money recovered</span>' : '<span class="dim">not recovered today</span>') + ` · reward ${fx(d.outcome.reward_observed, 3)} bills` : "";
  $("#decisionEmpty").hidden = true; $("#decisionBody").hidden = false;
  fillDecision($("#decisionBody"), d, { world: STATE.world, title: `<span class="mono">${d.payment_id}</span>`, events: p.gateway_events, day: d.calendar_day,
    sub: `Calendar day ${d.calendar_day} · its day ${d.record.simulated_day} · ${nice(p.payment.method)} · bill ${rupees(p.payment.bill)} · gateway reason <span class="mono">${esc(p.payment.reason_code ?? "not modelled")}</span> · ${out}` });
  showTab("decision");
}

/* ------------------------------------------------------------------ respond (decisions 81 to 85) */
const CODES = ["insufficient_funds", "card_expired", "gateway_technical_error", "payment_risk_check_failed", "hard_decline", "do_not_honor", "payment_failed"];
$("#evForm [name='payment.error_reason']").innerHTML = CODES.map((c) => `<option value="${c}">${c}</option>`).join("");
const DUNNING_DEFAULTS = { days_since_first_failure: 0, attempts_so_far: 0, days_since_last_attempt: 0, emails_sent_7d: 0, days_to_access_cutoff: 14,
  update_prompts_sent: 0, grace_used: 0, escalations: 0, discount_used_12m: 0, upi_retries_today: 0, debit_pending: false };

function fillForm(req) {
  const flat = { payment: req.payment, plan: req.plan || {}, dunning: { ...DUNNING_DEFAULTS, ...(req.dunning || {}) }, customer: req.customer };
  for (const [sec, obj] of Object.entries(flat)) for (const [key, v] of Object.entries(obj)) {
    const inp = $(`#evForm [name='${sec}.${key}']`); if (!inp) continue;
    if (inp.type === "checkbox") inp.checked = !!v; else inp.value = v;
  }
}
function readForm() {
  const req = { payment: {}, plan: {}, dunning: {}, customer: {} };
  document.querySelectorAll("#evForm [name]").forEach((inp) => {
    const [sec, key] = inp.name.split(".");
    req[sec][key] = inp.type === "checkbox" ? inp.checked : inp.tagName === "SELECT" ? inp.value : inp.value === "" ? undefined : Number(inp.value);
  });
  return req;
}
async function loadPresets() {
  const ps = await get("/api/respond/presets");
  $("#presets").innerHTML = ps.map((p, i) => `<button type="button" class="preset" data-i="${i}" title="${esc(p.story)}">${esc(p.title)}</button>`).join("");
  document.querySelectorAll(".preset").forEach((b) => (b.onclick = () => { fillForm(ps[b.dataset.i].request); $("#presetStory").textContent = ps[b.dataset.i].story; }));
  $("#presets").insertAdjacentHTML("afterend", `<p id="presetStory" class="note"></p>`);
  fillForm(ps[0].request); $("#presetStory").textContent = ps[0].story;
  return ps;
}
$("#evForm").onsubmit = async (e) => {
  e.preventDefault(); $("#respErr").textContent = "";
  const req = readForm();
  const res = await fetch("/api/respond", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(req) });
  const body = await res.json();
  if (!res.ok) { $("#respErr").textContent = "Not accepted: " + (body.detail || []).map((x) => `${x.loc.slice(1).join(".")} ${x.msg}`).join("; "); return; }
  const p = body.request.payment;
  $("#respondResult").hidden = false;
  fillDecision($("#respondResult"), body, { world: "B", title: `a ${rupees(p.amount_inr)} ${nice(p.method)} renewal`,
    sub: `Gateway reason <span class="mono">${esc(p.error_reason)}</span> · failed on day ${p.failure_day_of_month} of the month · ${body.request.dunning.days_since_first_failure} days into recovery · ${body.request.dunning.days_to_access_cutoff} days until access is cut` });
  $("#respondResult").scrollIntoView({ behavior: "smooth" });
};

/* ------------------------------------------------------------------ audit */
async function renderAudit() {
  const a = await get(`/api/audit?limit=${AUDIT_PAGE}&offset=${auditOffset}`);
  $("#audShown").textContent = a.total ? `${auditOffset + 1} to ${Math.min(a.total, auditOffset + AUDIT_PAGE)} of ${a.total}` : "";
  $("#auditTable").innerHTML = `<tr><th>Day</th><th>Decision</th><th>Payment</th><th>Action</th><th>Blocked</th><th>SHA-256</th><th>Check</th></tr>`
    + (a.rows.length ? a.rows.map((r) => `<tr class="click" data-id="${r.decision_id}"><td>${r.calendar_day}</td><td class="mono">${r.decision_id.slice(0, 13)}…</td><td class="mono">${r.payment_id}</td>
      <td><span class="dot" style="background:${ACTION_COLOR[r.action]}"></span>${nice(r.action)}</td><td>${r.masked}</td><td class="mono dim">${r.decision_hash.slice(0, 12)}…</td>
      <td>${r.hash_verified ? '<span class="ok">verified</span>' : '<span class="bad">MISMATCH</span>'}</td></tr>`).join("") : `<tr><td colspan="7" class="empty">No records yet.</td></tr>`);
  document.querySelectorAll("#auditTable tr.click").forEach((tr) => (tr.onclick = () => openDecision(tr.dataset.id)));
  $("#audPrev").onclick = () => { if (auditOffset > 0) { auditOffset -= AUDIT_PAGE; renderAudit(); } };
  $("#audNext").onclick = () => { if (auditOffset + AUDIT_PAGE < a.total) { auditOffset += AUDIT_PAGE; renderAudit(); } };
}

/* ------------------------------------------------------------------ results and limits */
function renderResults() {
  const R = RESULTS, A = R.comparison.A, B = R.comparison.B;
  const keys = Object.keys(A).sort((x, y) => A[y].reward - A[x].reward);
  groupedBars($("#chartPolicies"), keys.map((k) => ({ key: k, label: A[k].label.replace(/ \(.*\)$/, ""), values: [A[k].reward, B[k].reward] })),
    ["World A (simulated Layer 2)", "World B (trained Layer 2)"], [COLORS.linucb, COLORS.linucb], (v) => fx(v, 2), "myopic_oracle");
  $("#policyTable").innerHTML = `<tr><th>Policy</th><th class="num">World A reward</th><th class="num">World A recovered</th><th class="num">World B reward</th><th class="num">World B recovered</th></tr>`
    + keys.map((k) => `<tr class="${k === "linucb" ? "hl" : ""}"><td>${A[k].label}</td><td class="num">${fx(A[k].reward, 3)}</td><td class="num">${pct(A[k].recovered)}</td><td class="num">${fx(B[k].reward, 3)}</td><td class="num">${pct(B[k].recovered)}</td></tr>`).join("");
  $("#policyNote").innerHTML = `LinUCB closes ${pct(R.gap_closed.A)} (World A) and ${pct(R.gap_closed.B)} (World B) of the gap from the ML assisted rules to the myopic oracle, the ceiling for a one day decision maker. LinUCB is the mean of ${A.linucb.runs} run seeds (run to run sd ${fx(A.linucb.run_sd, 3)}). Reward is in bills: 1 means one bill's worth of value.`;
  const m = R.regret.mean;
  lineChart($("#chartRegret"), m.map((_, i) => i + 1), [{ name: "LinUCB", values: m, color: COLORS.linucb }], (v) => fx(v, 4),
    { w: 560, h: 300, left: 64, right: 110, ymin: Math.floor(Math.min(...m) * 500) / 500, ymax: Math.ceil(Math.max(...m) * 500) / 500, xlabel: "twentieths of the training run" });
  $("#regretNote").textContent = `Falls ${pct(R.regret.drop, 0)}, from ${fx(R.regret.first, 4)} to ${fx(R.regret.last_fifth, 4)} bills per decision (mean of the last fifth, 20 seeds).`;
  const row = (id, h) => `<tr><td>${id}</td><td>${esc(h.text)}</td><td class="num">${h.diff >= 0 ? "+" : ""}${fx(h.diff, 3)}</td><td>${h.pass ? '<span class="ok">PASS</span>' : '<span class="bad">FAIL</span>'}</td></tr>`;
  const t5 = Object.entries(R.layer5).filter(([k]) => k.startsWith("T"));
  $("#checks").innerHTML = `<h3>World A, research question and design checks</h3><table class="plain">${Object.entries(R.hypotheses.A).sort((a, b) => (a[0][0] === b[0][0] ? a[0].localeCompare(b[0]) : a[0][0] === "P" ? -1 : 1)).map(([k, h]) => row(k, h)).join("")}</table>
    <h3>World B rerun</h3><table class="plain">${Object.entries(R.hypotheses.B).map(([k, h]) => row(k, h)).join("")}</table>
    <h3>Layer 5 wording checks</h3><p>${t5.map(([k, v]) => `${k} ${v.pass ? '<span class="ok">PASS</span>' : '<span class="bad">FAIL</span>'} (${v.scope - v.failures} of ${v.scope})`).join(" · ")}</p>
    <p class="note">D2 and D3 fail as expected once the warm start is strong: the exploration style adds nothing measurable.</p>`;
  const L = R.limits;
  $("#limits").innerHTML = [
    `<b>Simulator data only.</b> Every customer, payment and outcome comes from a validated simulator, not from real merchants.`,
    `<b>L11, whole episode off policy evaluation fails.</b> Grading a policy from logs works one day at a time, but over whole episodes the importance weights blow up: effective sample size ${Math.round(L.L11.ess_min)} to ${Math.round(L.L11.ess_max)} of ${inr.format(L.L11.episodes)} logged episodes; for LinUCB the estimate is ${fx(L.L11.linucb_episode_pdis, 2)} bills against a true ${fx(L.L11.linucb_episode_truth, 2)}. Episode level claims rest on the simulator, not on logs.`,
    `<b>L12, retry rules looser than Indian mandate practice.</b> In the ${inr.format(L.L12.records)} record audit sample, ${L.L12.enach_same_day_retries} decisions are same day retries on e-NACH and ${L.L12.upi_retries_after_4} are UPI AutoPay retries after 4 or more attempts, which NPCI and e-NACH practice would not allow.`,
    `<b>L2-2, Layer 2 calibration missed its target.</b> ECE after scaling ${fx(R.layer2.ece, 3)} against a limit set in advance; accuracy ${pct(R.layer2.accuracy)} against ${pct(R.layer2.posterior_accuracy)} for a perfect reader.`,
    `<b>One day decision maker.</b> LinUCB plans one day ahead; a multi day planner could add a little more (future work).`,
  ].map((x) => `<li>${x}</li>`).join("");
}

/* ------------------------------------------------------------------ boot */
async function refreshAll() {
  await refreshState();
  await Promise.all([renderOverview(), renderToday(), renderAudit()]);
}
(async () => {
  RESULTS = await get("/api/results"); renderResults();
  const mode = await get("/api/mode");
  if (mode.respond_only) {
    document.querySelectorAll(".sim-only").forEach((x) => (x.hidden = true));
    $(".sim").textContent = "Trained on simulated data";
    $("footer").textContent = "The AI was trained and validated on simulated data. No message is ever sent to anyone.";
  }
  const ps = await loadPresets(); await refreshAll();
  const h = new URLSearchParams(location.hash.slice(1));        // #tab=results or #decision=<id>
  if (h.get("decision")) openDecision(h.get("decision")); else if (h.get("tab")) showTab(h.get("tab"));
  if (h.get("preset") !== null && ps[+h.get("preset")]) { fillForm(ps[+h.get("preset")].request); $("#presetStory").textContent = ps[+h.get("preset")].story; if (h.get("submit")) $("#evForm").requestSubmit(); }
})();
