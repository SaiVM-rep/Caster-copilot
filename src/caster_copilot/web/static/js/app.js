/* Caster Copilot web client. Talks to POST /api/ask (model -> backup model -> sources). */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const form = $("#search-form");
  const input = $("#query");
  const submitBtn = $("#submit");
  const results = $("#results");
  const recentBox = $("#recent");
  const recentList = $("#recent-list");
  const statusEl = $("#status");

  const RECENT_KEY = "caster-copilot.recent";
  const RECENT_MAX = 6;
  const REQUEST_TIMEOUT_MS = 120000;
  const LOADING_LINES = [
    "Matching You with the Hype…",
    "Pulling the stat sheet…",
    "Cross-checking Liquipedia…",
    "Almost there — stay frosty.",
  ];

  const ROUTES = {
    stats: { label: "Stats", icon: '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>' },
    text: { label: "Knowledge", icon: '<path d="M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2z"/><path d="M4 19V5"/>' },
    patch: { label: "Patch notes", icon: '<path d="M14 3v4a1 1 0 0 0 1 1h4"/><path d="M17 21H7a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h7l5 5v11a2 2 0 0 1-2 2z"/>' },
    mixed: { label: "Mixed", icon: '<path d="M16 3h5v5M4 20 21 3M21 16v5h-5M15 15l6 6M4 4l5 5"/>' },
  };
  const ICONS = {
    check: '<path d="M20 6 9 17l-5-5"/>',
    alert: '<path d="M12 9v4M12 17h.01"/><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>',
    bolt: '<path d="M13 2 3 14h9l-1 8 10-12h-9z"/>',
    quote: '<path d="M7 7h4v4c0 3-2 5-4 6M15 7h4v4c0 3-2 5-4 6"/>',
    copy: '<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1"/>',
    retry: '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><path d="M21 3v5h-5"/>',
    clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    ext: '<path d="M14 4h6v6M20 4 10 14M19 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5"/>',
    info: '<circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01"/>',
  };
  const svg = (name, raw) => `<svg viewBox="0 0 24 24" aria-hidden="true">${raw || ICONS[name]}</svg>`;

  const escapeHtml = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

  let inFlight = null;
  let loadingTimer = null;
  let lastQuery = "";

  /* ---------------- Engine status ---------------- */
  async function checkHealth() {
    const label = $(".status__label", statusEl);
    try {
      const r = await fetch("/health", { cache: "no-store" });
      const ok = r.ok && (await r.json()).status === "ok";
      statusEl.dataset.state = ok ? "online" : "offline";
      label.textContent = ok ? "Engine online" : "Engine offline";
    } catch {
      statusEl.dataset.state = "offline";
      label.textContent = "Engine offline";
    }
  }

  /* ---------------- Recent questions ---------------- */
  const loadRecent = () => {
    try { return JSON.parse(localStorage.getItem(RECENT_KEY)) || []; } catch { return []; }
  };
  function saveRecent(q) {
    const list = [q, ...loadRecent().filter((x) => x.toLowerCase() !== q.toLowerCase())].slice(0, RECENT_MAX);
    try { localStorage.setItem(RECENT_KEY, JSON.stringify(list)); } catch { /* private mode */ }
    renderRecent();
  }
  function renderRecent() {
    const list = loadRecent();
    recentBox.hidden = list.length === 0;
    recentList.innerHTML = list
      .map((q) => `<button class="chip" type="button" data-q="${escapeHtml(q)}">${escapeHtml(q)}</button>`)
      .join("");
  }

  /* ---------------- Formatting helpers ---------------- */
  function engineBadge(answeredBy) {
    if (answeredBy === "sources") {
      return `<span class="badge badge--warn" title="AI summary unavailable — sources quoted directly">${svg("quote")}Direct from sources</span>`;
    }
    if (!answeredBy || answeredBy === "none") return "";
    const pretty = answeredBy
      .replace(/^models\//, "").replace(/^gemini-/, "Gemini ").replace(/-latest$/, "")
      .replace(/-/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()).replace(/\bLite\b/, "Lite");
    const isBackup = /lite/i.test(answeredBy);
    return `<span class="badge badge--primary" title="${escapeHtml(answeredBy)}">${svg("bolt")}${escapeHtml(pretty)}${isBackup ? " · backup" : ""}</span>`;
  }

  function routeBadge(route) {
    const r = ROUTES[route] || { label: route, icon: ICONS.info };
    return `<span class="badge">${svg(null, r.icon)}${escapeHtml(r.label)}</span>`;
  }

  function sourceKind(c) {
    const s = String(c.source || "").toLowerCase();
    if (s.startsWith("opendota")) return { kind: "stats", label: "OpenDota stats" };
    if (s.startsWith("liquipedia")) return { kind: "text", label: "Liquipedia" };
    return { kind: "text", label: c.source || "Source" };
  }

  const humanize = (s) => String(s || "").replace(/_/g, " ").replace(/\s*\(Dota 2\)$/i, "").trim();

  function sourceTitle(c) {
    const { kind } = sourceKind(c);
    if (kind === "stats") return "Match & hero statistics";
    const entity = humanize(c.entity);
    const section = humanize(c.section);
    if (entity && section && section.toLowerCase() !== entity.toLowerCase()) return `${entity} — ${section}`;
    return entity || section || "Editorial page";
  }

  function clip(text, n) {
    const t = String(text || "").replace(/\s+/g, " ").trim();
    return t.length > n ? t.slice(0, n).replace(/\s\S*$/, "") + "…" : t;
  }

  function formatAsOf(v) {
    if (!v) return "";
    const d = new Date(typeof v === "number" ? (v < 1e12 ? v * 1000 : v) : v);
    return isNaN(d) ? String(v) : d.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
  }

  /** Escape answer text, then render the small Markdown subset Gemini uses
   *  ("- " / "* " / "1. " bullets, **bold**) and turn [n] into citation buttons. */
  function renderAnswerHtml(answer, citationIds) {
    const inline = (s) =>
      escapeHtml(s)
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/\[(\d+)\]/g, (m, n) =>
          citationIds.has(Number(n))
            ? `<button class="cite" type="button" data-cite="${n}" aria-label="Show source ${n}">${n}</button>`
            : m
        );
    const lines = String(answer || "").split(/\n+/).map((l) => l.trim()).filter(Boolean);
    const out = [];
    let list = null; // "ul" | "ol"
    for (const line of lines) {
      const bullet = line.match(/^[-*•]\s+(.*)$/);
      const numbered = line.match(/^\d+[.)]\s+(.*)$/);
      const kind = bullet ? "ul" : numbered ? "ol" : null;
      if (kind !== list) {
        if (list) out.push(`</${list}>`);
        if (kind) out.push(`<${kind}>`);
        list = kind;
      }
      out.push(kind ? `<li>${inline((bullet || numbered)[1])}</li>` : `<p>${inline(line)}</p>`);
    }
    if (list) out.push(`</${list}>`);
    return out.join("");
  }

  /* ---------------- Rendering ---------------- */
  function renderLoading(query) {
    const tpl = $("#tpl-loading").content.cloneNode(true);
    results.replaceChildren(tpl);
    results.hidden = false;
    results.setAttribute("aria-busy", "true");
    const copy = $("#loading-copy");
    let i = 0;
    clearInterval(loadingTimer);
    loadingTimer = setInterval(() => {
      i = (i + 1) % LOADING_LINES.length;
      if (copy) copy.textContent = LOADING_LINES[i];
    }, 2200);
    document.title = `${clip(query, 40)} · Caster Copilot`;
  }

  function renderResult(query, data) {
    const citations = Array.isArray(data.citations) ? data.citations : [];
    const ids = new Set(citations.map((c) => Number(c.id)));
    const refused = !data.grounded;
    const viaSources = data.answered_by === "sources";
    const state = refused ? "refused" : viaSources ? "sources" : "ok";

    const grounded = refused
      ? `<span class="badge badge--muted">${svg("info")}Not grounded</span>`
      : `<span class="badge badge--ok">${svg("check")}Grounded · ${citations.length} source${citations.length === 1 ? "" : "s"}</span>`;
    const time = Number.isFinite(data.elapsed_ms)
      ? `<span class="badge badge--time">${svg("clock")}${(data.elapsed_ms / 1000).toFixed(1)}s</span>` : "";

    let body;
    if (refused) {
      body = `
        <div class="refusal">
          <p class="refusal__title">Couldn't ground that one.</p>
          <p>We only answer when the data backs it up — better silence than a wrong stat on air.</p>
          <ul>
            <li>Name a hero, team or player we track (e.g. Invoker, Team Falcons, Yatoro).</li>
            <li>For numbers, use stat words: <em>win rate</em>, <em>last 10</em>, <em>GPM</em>.</li>
            <li>For history and rosters: <em>who is</em>, <em>known for</em>, <em>plays for</em>.</li>
          </ul>
        </div>`;
    } else {
      body = `<div class="answer__body">${renderAnswerHtml(data.answer, ids)}</div>`;
    }

    const notice = viaSources
      ? `<div class="notice notice--warn">${svg("alert")}<div><strong>AI summary is busy right now.</strong> Showing the source passages directly — every line below is quoted, not generated.</div></div>`
      : "";

    const sources = citations.length
      ? citations.map((c) => {
          const k = sourceKind(c);
          const asOf = formatAsOf(c.as_of);
          const link = c.url
            ? `<a href="${escapeHtml(c.url)}" target="_blank" rel="noopener">Open on Liquipedia ${svg("ext").replace("<svg", '<svg style="width:12px;height:12px;vertical-align:-1px;fill:none;stroke:currentColor;stroke-width:2.4"')}</a>` : "";
          return `
            <article class="card source" id="source-${escapeHtml(c.id)}" data-source="${escapeHtml(c.id)}">
              <div class="source__head">
                <span class="source__num">${escapeHtml(c.id)}</span>
                <span class="source__kind source__kind--${k.kind}">${escapeHtml(k.label)}</span>
              </div>
              <h3 class="source__title">${escapeHtml(sourceTitle(c))}</h3>
              <p class="source__snippet">${escapeHtml(clip(c.text, 240))}</p>
              <div class="source__meta">
                ${asOf ? `<span>As of ${escapeHtml(asOf)}</span>` : ""}
                ${c.patch_version ? `<span>Patch ${escapeHtml(c.patch_version)}</span>` : ""}
                ${link}
              </div>
            </article>`;
        }).join("")
      : `<div class="card sources__empty">No sources matched this question.</div>`;

    results.innerHTML = `
      <div class="answer-layout">
        <article class="card answer ${viaSources ? "answer--sources" : ""}" data-state="${state}">
          <h2 class="answer__query">${escapeHtml(query)}</h2>
          <div class="badges">${routeBadge(data.route)}${grounded}${engineBadge(data.answered_by)}${time}</div>
          ${notice}
          ${body}
          <div class="answer__actions">
            ${refused ? "" : `<button class="btn btn--ghost" type="button" data-action="copy">${svg("copy")}Copy with sources</button>`}
            <button class="btn btn--ghost" type="button" data-action="retry">${svg("retry")}Ask again</button>
          </div>
        </article>
        <aside class="sources" aria-label="Sources">
          <div class="sources__head">
            <h2 class="sources__title">Sources</h2>
            <span class="sources__count">${citations.length}</span>
          </div>
          ${sources}
        </aside>
      </div>`;
    results._data = { query, data };
  }

  function renderError(query, message) {
    results.innerHTML = `
      <div class="answer-layout" style="grid-template-columns:1fr">
        <article class="card answer" data-state="error">
          <h2 class="answer__query">${escapeHtml(query)}</h2>
          <div class="notice notice--error">${svg("alert")}<div><strong>Something went wrong.</strong> ${escapeHtml(message)}</div></div>
          <div class="answer__actions">
            <button class="btn btn--ghost" type="button" data-action="retry">${svg("retry")}Try again</button>
          </div>
        </article>
      </div>`;
  }

  /* ---------------- Ask ---------------- */
  async function ask(raw) {
    const query = String(raw || "").trim();
    if (!query) { input.focus(); return; }
    if (inFlight) inFlight.abort();

    lastQuery = query;
    input.value = query;
    document.body.classList.add("has-results");
    submitBtn.disabled = true;
    submitBtn.classList.add("is-loading");
    renderLoading(query);
    saveRecent(query);
    const url = new URL(location.href);
    url.searchParams.set("q", query);
    history.replaceState(null, "", url);

    const controller = new AbortController();
    inFlight = controller;
    const timeout = setTimeout(() => controller.abort("timeout"), REQUEST_TIMEOUT_MS);

    try {
      const r = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
        signal: controller.signal,
      });
      if (!r.ok) {
        let detail = `Server responded ${r.status}.`;
        try { const j = await r.json(); if (j.detail) detail = typeof j.detail === "string" ? j.detail : detail; } catch { /* non-JSON */ }
        throw new Error(detail);
      }
      const data = await r.json();
      if (inFlight !== controller) return; // superseded by a newer question
      renderResult(query, data);
    } catch (err) {
      if (inFlight !== controller) return;
      const msg = controller.signal.aborted
        ? "The request took too long. Please try again."
        : err instanceof TypeError ? "Couldn't reach the server — is uvicorn running?" : err.message;
      renderError(query, msg);
      checkHealth();
    } finally {
      clearTimeout(timeout);
      if (inFlight === controller) {
        inFlight = null;
        clearInterval(loadingTimer);
        submitBtn.disabled = false;
        submitBtn.classList.remove("is-loading");
        results.setAttribute("aria-busy", "false");
        results.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    }
  }

  /* ---------------- Interactions ---------------- */
  function focusSource(id) {
    results.querySelectorAll(".cite.is-active, .source.is-active").forEach((el) => el.classList.remove("is-active"));
    const card = $(`#source-${CSS.escape(String(id))}`, results);
    results.querySelectorAll(`.cite[data-cite="${CSS.escape(String(id))}"]`).forEach((el) => el.classList.add("is-active"));
    if (!card) return;
    card.classList.add("is-active");
    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function toast(msg) {
    let el = $(".toast");
    if (!el) {
      el = document.createElement("div");
      el.className = "toast";
      el.setAttribute("role", "status");
      document.body.append(el);
    }
    el.textContent = msg;
    el.classList.add("is-visible");
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.remove("is-visible"), 1800);
  }

  async function copyAnswer() {
    const { query, data } = results._data || {};
    if (!data) return;
    const lines = [`Q: ${query}`, "", data.answer, "", "Sources:"];
    (data.citations || []).forEach((c) => lines.push(`[${c.id}] ${sourceKind(c).label} — ${sourceTitle(c)}${c.url ? ` (${c.url})` : ""}`));
    try {
      await navigator.clipboard.writeText(lines.join("\n"));
      toast("Copied answer with sources");
    } catch {
      toast("Copy failed — select the text manually");
    }
  }

  form.addEventListener("submit", (e) => { e.preventDefault(); ask(input.value); });

  document.addEventListener("click", (e) => {
    const chip = e.target.closest(".chip[data-q]");
    if (chip) { ask(chip.dataset.q); return; }
    const cite = e.target.closest(".cite[data-cite]");
    if (cite) { focusSource(cite.dataset.cite); return; }
    const source = e.target.closest(".source[data-source]");
    if (source && !e.target.closest("a")) { focusSource(source.dataset.source); return; }
    const action = e.target.closest("[data-action]");
    if (action?.dataset.action === "copy") copyAnswer();
    if (action?.dataset.action === "retry") ask(lastQuery);
  });

  $("#clear-recent").addEventListener("click", () => {
    try { localStorage.removeItem(RECENT_KEY); } catch { /* ignore */ }
    renderRecent();
  });

  document.addEventListener("keydown", (e) => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName) || document.activeElement?.isContentEditable;
    if (e.key === "/" && !typing && !e.metaKey && !e.ctrlKey && !e.altKey) {
      e.preventDefault();
      input.focus();
      input.select();
    } else if (e.key === "Escape" && document.activeElement === input) {
      input.blur();
    }
  });

  /* ---------------- Boot ---------------- */
  renderRecent();
  checkHealth();
  setInterval(checkHealth, 30000);
  const initial = new URL(location.href).searchParams.get("q");
  if (initial) ask(initial);
  else input.focus({ preventScroll: true });
})();
