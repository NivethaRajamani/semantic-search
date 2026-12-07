"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];

/** Build DOM nodes safely (text is never parsed as HTML). */
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === false || v == null) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid);
  return el;
}

const METHODS = {
  word2vec: { cls: "w2v", name: "Word2Vec", how: "Averages word vectors learned from the articles." },
  fasttext: { cls: "ft", name: "FastText", how: "Word2Vec plus character pieces, so unseen words still get a vector." },
  tfidf: { cls: "tfidf", name: "TF-IDF", how: "Keyword baseline. Scores only the words you share with an article." },
};
const EXAMPLES = [
  "I forgot my password and cannot access my account",
  "stop receiving promotional messages",
  "I am unable to recover my authentications",
  "can't login to my acount",
];

const state = { method: "compare", collections: [], ready: false };

async function api(path, { method = "GET", body, form } = {}) {
  const init = { method, headers: {} };
  if (body) { init.headers["Content-Type"] = "application/json"; init.body = JSON.stringify(body); }
  if (form) init.body = form;
  let res;
  try { res = await fetch(path, init); } catch { throw new Error("Cannot reach the server. Is it still running?"); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = data.detail;
    const msg = Array.isArray(d) ? d.map((x) => x.msg).join("; ") : d || `Request failed (${res.status})`;
    throw new Error(msg);
  }
  return data;
}

/* ---------------------------------------------------------------- tabs */
function showTab(name) {
  for (const b of $$(".tabs [role=tab]")) {
    const on = b.id === `t-${name}`;
    b.setAttribute("aria-selected", on);
    b.tabIndex = on ? 0 : -1;
  }
  for (const p of $$("main > section")) p.hidden = p.id !== `p-${name}`;
  if (name === "coll") loadCollections();
}
$$(".tabs [role=tab]").forEach((b, i, all) => {
  b.addEventListener("click", () => showTab(b.id.slice(2)));
  b.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const next = all[(i + (e.key === "ArrowRight" ? 1 : all.length - 1)) % all.length];
    next.focus(); showTab(next.id.slice(2));
  });
});

/* ---------------------------------------------------------------- helpers */
const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** Underline words the result shares with the query. */
function highlight(text, terms) {
  const frag = document.createDocumentFragment();
  if (!terms.length) { frag.append(text); return frag; }
  const re = new RegExp(`\\b(${terms.map(escapeRe).join("|")})\\b`, "gi");
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) frag.append(text.slice(last, m.index));
    frag.append(h("mark", null, m[0]));
    last = re.lastIndex;
  }
  frag.append(text.slice(last));
  return frag;
}
const snippet = (t, n = 230) => (t.length > n ? t.slice(0, n).replace(/\s+\S*$/, "") + "…" : t);
const fmt = (n) => (n == null ? "-" : n.toFixed(2));

function showNotice(el, text, kind) {
  el.textContent = text;
  el.className = `notice ${kind || ""}`;
  el.hidden = !text;
}

/* ---------------------------------------------------------------- results */
function resultRow(r, key, { compact = false, others = [] } = {}) {
  const meaning = r.matched_terms.length === 0;
  const m = METHODS[key];
  return h("li", { class: `row ${compact ? "compact" : ""}` },
    h("div", { class: "rank", "aria-label": `Rank ${r.rank}` }, String(r.rank)),
    h("div", null,
      h("p", { class: "title" }, highlight(r.title, r.matched_terms)),
      h("div", { class: "meta" },
        h("span", { class: "pill" }, r.category),
        meaning ? h("span", { class: "pill meaning" }, "found by meaning, no shared words") : null,
        others.length
          ? h("span", { class: "dots", title: `Also returned by ${others.map((o) => METHODS[o].name).join(", ")}` },
              others.map((o) => h("i", { class: METHODS[o].cls })),
              h("span", { class: "sr" }, `Also returned by ${others.map((o) => METHODS[o].name).join(", ")}`))
          : null),
      h("p", { class: "snip" }, highlight(snippet(r.content), r.matched_terms)),
      h("details", null,
        h("summary", null, "Read full article"),
        h("p", null, highlight(r.content, r.matched_terms)),
        r.keywords ? h("p", { class: "kw" }, `Keywords: ${r.keywords}`) : null)),
    h("div", { class: "score", title: "Cosine similarity" },
      fmt(r.score), h("div", { class: "bar" }, h("i", { style: `width:${Math.max(2, Math.min(100, r.score * 100))}%` }))));
}

function column(key, res, { single = false, overlap = {}, compact = false } = {}) {
  const m = METHODS[key];
  const body = res.results.length
    ? h("ol", { class: "rows" }, res.results.map((r) =>
        resultRow(r, key, { compact, others: Object.keys(METHODS).filter((o) => o !== key && (overlap[o] || new Set()).has(r.document_id)) })))
    : h("p", { class: "empty" }, res.message || "No results.");
  return h("section", { class: `col ${m.cls} ${single ? "single" : ""}`, "aria-label": m.name },
    h("h3", null, m.name, h("small", null, `${res.elapsed_ms} ms`)),
    h("p", { class: "how" }, m.how),
    body);
}

function showUnderstood(tokens) {
  const box = $("#understood");
  box.replaceChildren();
  if (!tokens.length) { box.hidden = true; return; }
  box.append("Your question after cleaning: ", ...tokens.map((t) => h("span", { class: "tok" }, t)));
  box.hidden = false;
}

function renderSingle(d) {
  const key = d.result.method;
  showUnderstood(d.result.query_tokens);
  $("#results").replaceChildren(h("div", { class: "cols" }, column(key, d.result, { single: true })));
}

function renderCompare(d) {
  showUnderstood(d.query_tokens);
  const overlap = Object.fromEntries(Object.entries(d.methods).map(([k, v]) => [k, new Set(v.results.map((r) => r.document_id))]));
  $("#results").replaceChildren(
    h("p", { class: "legend" }, "Dots beside a result show which other methods also returned that article."),
    h("div", { class: "cols" }, Object.keys(METHODS).map((k) => column(k, d.methods[k], { overlap, compact: true }))));
}

async function runSearch(ev) {
  ev?.preventDefault();
  const query = $("#q").value.trim();
  if (!query) return;
  const btn = $("#search-form button");
  btn.disabled = true;
  showNotice($("#notice"), "");
  const common = { query, top_k: +$("#topk").value, collection_id: $("#coll").value || "default" };
  try {
    if (state.method === "compare") renderCompare(await api("/api/compare", { method: "POST", body: common }));
    else {
      const d = await api("/api/search", { method: "POST", body: { ...common, method: state.method } });
      renderSingle(d);
      if (d.result.message) showNotice($("#notice"), d.result.message);
    }
  } catch (e) {
    $("#results").replaceChildren();
    showNotice($("#notice"), e.message, "err");
  } finally { btn.disabled = false; }
}

/* controls */
$("#search-form").addEventListener("submit", runSearch);
$("#topk").addEventListener("input", (e) => ($("#topk-out").textContent = e.target.value));
$("#topk").addEventListener("change", () => $("#q").value.trim() && runSearch());
$("#coll").addEventListener("change", () => $("#q").value.trim() && runSearch());
for (const b of $$("#method button")) {
  b.addEventListener("click", () => {
    state.method = b.dataset.m;
    $$("#method button").forEach((x) => x.setAttribute("aria-checked", x === b));
    if ($("#q").value.trim()) runSearch();
  });
}
$("#examples").append(...EXAMPLES.map((t) => h("button", { type: "button", onclick: () => { $("#q").value = t; runSearch(); } }, t)));

/* ---------------------------------------------------------------- unseen words */
$("#words-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const out = $("#words-out");
  out.replaceChildren(h("p", { class: "loading" }, "Checking words…"));
  try {
    const d = await api("/api/words", { method: "POST", body: { text: $("#w").value } });
    if (!d.tokens.length) { out.replaceChildren(h("p", { class: "hint" }, "No usable words after cleaning. Try a longer phrase.")); return; }
    const tag = (known, txt, builtCls) => h("span", { class: `tag ${known ? "known" : builtCls}` }, txt);
    out.replaceChildren(h("div", { class: "tablewrap" }, h("table", null,
      h("thead", null, h("tr", null, ["Word", "Word2Vec", "FastText", "Closest words (FastText)"].map((t) => h("th", null, t)))),
      h("tbody", null, d.tokens.map((t) => h("tr", null,
        h("td", null, h("b", null, t.token)),
        h("td", null, tag(t.word2vec_known, t.word2vec_known ? "in vocabulary" : "unseen, no vector", "unseen")),
        h("td", null, tag(t.fasttext_known, t.fasttext_known ? "in vocabulary" : "unseen, built from character pieces", "built")),
        h("td", null, t.neighbours.map((n) => n.word).join(", ") || "-")))))));
  } catch (e) { out.replaceChildren(h("div", { class: "notice err" }, e.message)); }
});

/* ---------------------------------------------------------------- evaluation */
function evalTable(title, rows, ks) {
  const keys = ["precision", "hit_rate"];
  const best = {};
  const cols = [...ks.map((k) => ["Precision@" + k, (r) => r.precision[k], true]), ["Hit@1", (r) => r.hit_rate["1"], true], ["MRR", (r) => r.mrr, true], ["No result", (r) => r.no_result_rate, false]];
  cols.forEach(([name, get, hi]) => {
    const vals = Object.values(rows).map(get);
    best[name] = new Set(vals).size === 1 ? null : hi ? Math.max(...vals) : Math.min(...vals);
  });
  return h("div", { class: "tablewrap" }, h("table", null,
    h("caption", null, title),
    h("thead", null, h("tr", null, h("th", null, "Method"), cols.map(([n]) => h("th", { class: "n" }, n)))),
    h("tbody", null, Object.entries(rows).map(([k, r]) => h("tr", null,
      h("td", null, h("b", { style: `color:var(--${METHODS[k].cls})` }, METHODS[k].name)),
      cols.map(([n, get]) => h("td", { class: `n ${get(r) === best[n] ? "best" : ""}` }, get(r).toFixed(3))))))));
}

$("#eval-run").addEventListener("click", async () => {
  const btn = $("#eval-run"), out = $("#eval-out");
  btn.disabled = true;
  out.replaceChildren(h("p", { class: "loading" }, "Running evaluation…"));
  try {
    const d = await api("/api/evaluation", { method: "POST", body: { sample_size: +$("#eval-n").value } });
    const ex = d.example_noisy_query;
    out.replaceChildren(
      evalTable(`Clean queries (${d.n_queries} held-out titles, ${d.collection_size.toLocaleString()} articles searched)`, d.conditions.clean, d.ks),
      evalTable("Queries with typos", d.conditions.typos, d.ks),
      h("p", { class: "hint" }, `Example of a noisy query: "${ex.clean}" became "${ex.noisy}". Bold marks the best score in each column. Relevance is judged by category, so it is a proxy: two articles in one category can still be about different things.`));
  } catch (e) { out.replaceChildren(h("div", { class: "notice err" }, e.message)); }
  finally { btn.disabled = false; }
});

/* ---------------------------------------------------------------- collections */
async function loadCollections() {
  try {
    state.collections = await api("/api/collections");
  } catch (e) { return; }
  const sel = $("#coll"), prev = sel.value;
  sel.replaceChildren(...state.collections.map((c) => h("option", { value: c.id }, `${c.name} (${c.size.toLocaleString()})`)));
  if (state.collections.some((c) => c.id === prev)) sel.value = prev;
  $("#coll-list").replaceChildren(h("div", { class: "clist" }, state.collections.map((c) => h("div", { class: "citem" },
    h("div", null, h("b", null, c.name), h("br"), h("span", null, `${c.size.toLocaleString()} articles, ${c.categories} categories${c.builtin ? ", built in" : ""}`)),
    c.builtin ? null : h("button", { class: "link", type: "button", onclick: async () => { await api(`/api/collections/${c.id}`, { method: "DELETE" }); loadCollections(); } }, "Remove")))));
}

$("#upload-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const msg = $("#upload-msg"), btn = $("#upload-btn");
  const file = $("#file").files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  form.append("name", $("#cname").value);
  btn.disabled = true; btn.textContent = "Indexing…";
  showNotice(msg, "");
  try {
    const c = await api("/api/collections/upload", { method: "POST", form });
    const cols = Object.entries(c.detected_columns).map(([k, v]) => `${k} ← ${v}`).join(", ");
    showNotice(msg, `Indexed ${c.size.toLocaleString()} articles. Columns used: ${cols}.`, "ok");
    $("#upload-form").reset();
    await loadCollections();
    $("#coll").value = c.id;
  } catch (e) { showNotice(msg, e.message, "err"); }
  finally { btn.disabled = false; btn.textContent = "Upload and index"; }
});

/* ---------------------------------------------------------------- start */
(async function init() {
  try {
    const hl = await api("/api/health");
    state.ready = hl.ready;
    if (!hl.ready) {
      const b = $("#banner");
      b.textContent = hl.message;
      b.hidden = false;
      return;
    }
    $("#status").textContent = `${hl.documents_indexed.toLocaleString()} articles indexed`;
    $("#topk").max = Math.min(20, hl.limits.max_top_k);
    await loadCollections();
  } catch (e) {
    const b = $("#banner");
    b.textContent = e.message;
    b.hidden = false;
  }
})();
