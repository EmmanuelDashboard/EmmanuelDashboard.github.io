"use strict";
/* Shared "Ask" tab for both dashboards (season simulation and live monitor).
   1) An instant answer is computed from the data by the page (no AI, under a second).
   2) If a free Google Gemini key is saved on this device, Gemini rewords that answer in natural
      language, using only the facts the page gives it (2-second limit; otherwise the instant answer
      stays). The key is stored only in this browser and sent only to Google.
   3) Optional: the AI agents running on the research laptop answer instead, over the AG-UI protocol
      (Agent-User Interaction): Grower Advisor agent -> RAG + MCP tools -> Climate Monitor agent (A2A).
      Each step is shown as it happens. The Gemini key, if any, goes only to that laptop and from there to Google.
   Expected element ids: key, remember, ai-status, check, forget, check-msg, examples, chat,
   ask-form, question, clear, and for the agents: use-agents, agents-url, agents-check, agents-msg. */
window.GreenhouseAI = (() => {
  const SKIP = ["image", "tts", "audio", "live", "embedding", "robotics", "computer", "native", "learnlm", "gemma"];
  const $ = (id) => document.getElementById(id);
  let models = null;

  const system = (dataNote) => "You answer greenhouse growers in one or two short sentences (at most 40 words). " +
    "Use only the facts given in the message; keep every number and unit exactly as given; never add numbers. " +
    "Use plain words, no jargon. If the facts do not answer the question, say briefly what the data shows instead. " +
    "Say 'indoor' and 'outdoor' (not inside/outside). Answer in the language of the question. " + dataNote;

  function rankModels(names) {
    return names.map((n) => n.split("/").pop()).filter((n) => n.startsWith("gemini") && !SKIP.some((s) => n.includes(s)))
      .map((n) => {
        const v = parseFloat((n.match(/gemini-(\d+(?:\.\d+)?)/) || [0, 0])[1]);
        const tier = n.includes("flash") && !n.includes("lite") ? 0 : n.includes("flash") ? 1 : 2;
        return { n, key: [tier, /preview|exp/.test(n) ? 1 : 0, -v, n.length] };
      })
      .sort((a, b) => { for (let i = 0; i < 4; i++) if (a.key[i] !== b.key[i]) return a.key[i] - b.key[i]; return 0; })
      .map((x) => x.n);
  }

  async function gemini(path, body, key, ms) {
    const ctl = new AbortController(), timer = setTimeout(() => ctl.abort(), ms);
    try {
      const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/${path}`, {
        method: body ? "POST" : "GET", headers: { "Content-Type": "application/json", "x-goog-api-key": key },
        body: body ? JSON.stringify(body) : undefined, signal: ctl.signal });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) { const e = new Error((data.error && data.error.message) || r.statusText); e.code = r.status; throw e; }
      return data;
    } finally { clearTimeout(timer); }
  }

  async function loadModels(key) {
    const d = await gemini("models?pageSize=200", null, key, 10000);
    models = rankModels((d.models || []).filter((m) => !m.supportedGenerationMethods ||
      m.supportedGenerationMethods.includes("generateContent")).map((m) => m.name));
    return models;
  }

  async function askFast(context, q, history, key, dataNote, budgetMs = 2000) {
    const t0 = performance.now();
    if (!models) await loadModels(key);
    const lite = models.filter((n) => n.includes("flash-lite")).slice(0, 1);
    const flash = models.filter((n) => n.includes("flash") && !n.includes("lite")).slice(0, 2);
    const cands = [...lite, ...flash].length ? [...lite, ...flash] : models.slice(0, 3);
    const hist = history.slice(-4).map((m) => ({ role: m.role === "user" ? "user" : "model", parts: [{ text: m.text }] }));
    const contents = [...hist, { role: "user", parts: [{ text: `${context}\n\nGrower's question: ${q}` }] }];
    let last;
    for (const name of cands) {
      for (const thinking of [true, false]) {
        const left = budgetMs - (performance.now() - t0);
        if (left < 400) throw last || new Error("too slow");
        const body = { system_instruction: { parts: [{ text: system(dataNote) }] }, contents,
          generationConfig: { maxOutputTokens: 200, ...(thinking ? { thinkingConfig: { thinkingLevel: "MINIMAL" } } : {}) } };
        try {
          const d = await gemini(`models/${name}:generateContent`, body, key, left);
          const text = ((d.candidates || [])[0]?.content?.parts || []).map((p) => p.text || "").join("").trim();
          if (text) return { text, model: name };
          break;
        } catch (e) {
          last = e;
          if (thinking && e.code === 400 && /think/i.test(e.message)) continue;
          break;
        }
      }
    }
    throw last || new Error("no answer");
  }

  function storedKey() {
    try { return localStorage.getItem("ghKey") || sessionStorage.getItem("ghKey") || ""; } catch { return ""; }
  }

  /* ---------- AI agents on the research laptop (AG-UI event stream) ---------- */
  const AGENTS = "ghAgents";
  const agentsUrl = () => (($("agents-url") && $("agents-url").value.trim()) || "http://127.0.0.1:8765").replace(/\/+$/, "");

  async function agentsHealth(ms = 4000) {
    const ctl = new AbortController(), timer = setTimeout(() => ctl.abort(), ms);
    try {
      const r = await fetch(`${agentsUrl()}/health`, { signal: ctl.signal });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return await r.json();
    } finally { clearTimeout(timer); }
  }

  /* Runs one AG-UI request; calls on(event) for every event; resolves with {text, state}. */
  async function runAgents(messages, key, on) {
    const body = { threadId: "dashboard", runId: `run-${Date.now()}`, state: {}, tools: [], context: [],
      forwardedProps: key ? { gemini_key: key } : {}, messages };
    const r = await fetch(`${agentsUrl()}/agui`, { method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" }, body: JSON.stringify(body) });
    if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "", text = "", state = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const data = buf.slice(0, i).split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5)).join("");
        buf = buf.slice(i + 2);
        if (!data.trim()) continue;
        const ev = JSON.parse(data);
        if (ev.type === "RUN_ERROR") throw new Error(ev.message || "agent error");
        if (ev.type === "TEXT_MESSAGE_CONTENT") text += ev.delta;
        if (ev.type === "STATE_SNAPSHOT") state = ev.snapshot;
        on(ev, text);
      }
    }
    if (!text) throw new Error("no answer");
    return { text, state };
  }

  /* answer(q) -> instant answer text; context(q) -> facts for the AI; dataNote -> one sentence about the data */
  function setup({ answer, context, dataNote }) {
    const chat = [];
    const key = storedKey();
    if (key) { $("key").value = key; try { $("remember").checked = !!localStorage.getItem("ghKey"); } catch { /* blocked */ } }
    const save = () => {
      const k = $("key").value.trim();
      try {
        localStorage.removeItem("ghKey"); sessionStorage.removeItem("ghKey");
        if (k) ($("remember").checked ? localStorage : sessionStorage).setItem("ghKey", k);
      } catch { /* storage blocked: the key lives only in the box */ }
      models = null;
      $("ai-status").textContent = k ? "· key entered" : "· not connected";
    };
    $("key").addEventListener("change", save); $("remember").addEventListener("change", save);
    $("ai-status").textContent = key ? "· key entered" : "· not connected";
    $("check").addEventListener("click", async () => {
      save(); const k = $("key").value.trim();
      if (!k) { $("check-msg").textContent = "Paste a key first."; return; }
      $("check-msg").textContent = "Checking…";
      try {
        const m = await loadModels(k);
        $("check-msg").textContent = m.length ? `Connected to Gemini. It will use ${m.filter((n) => n.includes("flash"))[0] || m[0]}.` : "The key works, but no text model is available.";
      } catch (e) {
        $("check-msg").textContent = /API key not valid|API_KEY_INVALID|permission/i.test(e.message) ? "The key was not accepted. Copy it again from AI Studio." : `Could not connect: ${e.message}`;
      }
    });
    $("forget").addEventListener("click", () => { $("key").value = ""; save(); $("check-msg").textContent = "Key removed from this device."; });

    // AI agents on the laptop: switched on automatically when they answer (unless the grower switched them off).
    let agentsOn = false, agentCount = 0;
    const hasAgentsUi = !!$("use-agents");
    const showStatus = () => {
      const k = $("key").value.trim();
      $("ai-status").textContent = agentsOn ? `· AI agent team on${agentCount ? ` (${agentCount} agents)` : ""}`
        : (k ? "· key entered" : "· not connected");
      const banner = $("agents-banner");
      if (banner) banner.hidden = !agentsOn;
    };
    if (hasAgentsUi) {
      let saved = null;
      try {
        saved = JSON.parse(localStorage.getItem(AGENTS) || "null");
        if (saved && saved.url) $("agents-url").value = saved.url;
        if (saved && saved.manual) { agentsOn = !!saved.on; $("use-agents").checked = agentsOn; }
      } catch { /* storage blocked */ }
      const saveAgents = () => {
        agentsOn = $("use-agents").checked;
        try { localStorage.setItem(AGENTS, JSON.stringify({ on: agentsOn, url: agentsUrl(), manual: true })); } catch { /* blocked */ }
        showStatus();
      };
      // Phones and tablets cannot reach the laptop's agents: never trigger the browser's local-network pop-up there.
      const mobile = (navigator.userAgentData && navigator.userAgentData.mobile) || /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent);
      if (!mobile && !(saved && saved.manual && !saved.on)) {        // auto: use the team whenever it is reachable
        agentsHealth(2500).then((h) => {
          agentsOn = true; agentCount = (h.agents || []).length; $("use-agents").checked = true;
          $("agents-msg").textContent = `Connected automatically: ${agentCount} agents on this laptop. Untick to use the quick answers instead.`;
          showStatus();
        }).catch(() => { /* agents not running or not reachable (e.g. on a phone): keep the quick answers */ });
      }
      $("use-agents").addEventListener("change", saveAgents);
      $("agents-url").addEventListener("change", saveAgents);
      $("agents-check").addEventListener("click", async () => {
        $("agents-msg").textContent = "Checking…";
        try {
          const h = await agentsHealth();
          $("agents-msg").textContent = `Connected: ${(h.agents || []).length} agents on the laptop ` +
            `(${(h.agents || []).join(", ")}) · ${(h.protocols || []).join(" · ")} · data: ${h.data_mode}.`;
        } catch {
          $("agents-msg").textContent = "Not reachable. 1) On the laptop, open the Engine folder and double-click \"Start AI agents\". " +
            "2) Your browser must allow this site to reach this computer: click the lock icon left of the web address → " +
            "Permissions for this site → Local network access → Allow, then refresh the page.";
        }
      });
      showStatus();
      $("key").addEventListener("change", showStatus);
    }

    // Every part of an agent answer is labelled with the agent that wrote it.
    const shortName = (n) => String(n || "").replace(/ agent\b/i, "").replace(/\s*\(RAG\)/, " (RAG)");
    const AGENT_ICON = { climate: "🌡", controller: "⚙", crop: "🌱", energy: "⚡", knowledge: "📚", coach: "🧭" };
    const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };

    function renderTeamAnswer(div, text, st, steps) {
      div.innerHTML = "";
      const rv = st.review || {}, parts = st.contributions || [];
      div.appendChild(el("div", "who lead", `★ Emmanuel agent asked: ${parts.map((p) => shortName(p.agent)).join(", ") || "the agents"}`));
      if (st.combined_by_ai) {
        const box = el("div", "part"); box.append(el("div", "agent-name lead", "★ Emmanuel agent · combined answer"), el("div", "", text));
        div.appendChild(box);
        const each = el("details", "each"); each.appendChild(el("summary", "", "What each agent said"));
        parts.forEach((p) => { const b = el("div", "part small"); b.append(el("div", `agent-name a-${p.key}`, `${AGENT_ICON[p.key] || "•"} ${p.agent}`), el("div", "", p.brief)); each.appendChild(b); });
        div.appendChild(each);
      } else {
        parts.forEach((p) => {
          const b = el("div", "part"); b.append(el("div", `agent-name a-${p.key}`, `${AGENT_ICON[p.key] || "•"} ${p.agent}`), el("div", "", p.brief));
          div.appendChild(b);
        });
      }
      if (rv.numbers_total !== undefined) {
        div.appendChild(el("div", `who review ${rv.approved ? "ok" : "warn"}`,
          `🛡 Major agent: ${rv.approved ? "✓ checked" : "⚠ not approved"} — ${rv.numbers_checked}/${rv.numbers_total} numbers match the data` +
          (st.note ? `. ${st.note}` : "")));
      }
      const how = el("details", "how"); how.appendChild(el("summary", "", "How this answer was made"));
      how.appendChild(steps);
      const src = [...new Set(st.sources || [])].slice(0, 4).join("; ");
      how.appendChild(el("span", "foot", [st.combined_by_ai ? `wording: ${st.model}` : "wording: the agents' own answers (no AI key)",
        `data: ${st.data_mode || "?"}`, src && `sources: ${src}`, "protocols: AG-UI → A2A → MCP"].filter(Boolean).join(" · ")));
      div.appendChild(how);
    }

    async function askAgents(q, k) {
      const div = document.createElement("div"); div.className = "msg bot team";
      const ans = document.createElement("span"); ans.textContent = "…";
      const steps = document.createElement("div"); steps.className = "steps";
      const foot = document.createElement("span"); foot.className = "foot"; foot.textContent = "★ Emmanuel agent is choosing the agents…";
      div.append(ans, steps, foot); $("chat").appendChild(div); div.scrollIntoView({ block: "nearest" });
      const open = {}, tools = new Set();
      const chip = (id, text, cls = "") => {
        const s = document.createElement("span"); s.className = `step ${cls}`.trim(); s.textContent = text;
        steps.appendChild(s); open[id] = s; return s;
      };
      const messages = chat.slice(-6).map((m, i) => ({ id: `h${i}`, role: m.role === "user" ? "user" : "assistant", content: m.text }))
        .concat([{ id: `q${Date.now()}`, role: "user", content: q }]);
      try {
        const r = await runAgents(messages, k, (ev, text) => {
          if (ev.type === "SUBAGENT_STARTED") chip(ev.subagentRunId, /^Major/.test(ev.name) ? "Major · review" : `A2A · ${shortName(ev.name)}`, "agent");
          if (ev.type === "SUBAGENT_FINISHED" && open[ev.subagentRunId]) open[ev.subagentRunId].classList.add("done");
          if (ev.type === "TOOL_CALL_START" && !tools.has(ev.toolCallName)) { tools.add(ev.toolCallName); chip(ev.toolCallId, `MCP · ${ev.toolCallName}`); }
          if (ev.type === "TOOL_CALL_END" && open[ev.toolCallId]) open[ev.toolCallId].classList.add("done");
          if (ev.type === "STEP_FINISHED" && /choose agents/.test(ev.stepName)) foot.textContent = "The chosen agents are answering…";
          if (ev.type === "SUBAGENT_STARTED" && /^Major/.test(ev.name)) foot.textContent = "🛡 Major agent is checking the answer…";
          if (ev.type === "TEXT_MESSAGE_CONTENT") ans.textContent = text;
        });
        const st = r.state || {};
        if (st.contributions) renderTeamAnswer(div, r.text, st, steps);
        else foot.textContent = "Answer from the AI agents";
        chat.push({ role: "user", text: q }, { role: "bot", text: r.text });
        return true;
      } catch (e) {
        div.remove();
        return false;
      }
    }

    function bubble(role, text, foot) {
      const div = document.createElement("div"); div.className = `msg ${role === "user" ? "user" : "bot"}`;
      div.textContent = text;
      if (foot) { const s = document.createElement("span"); s.className = "foot"; s.textContent = foot; div.appendChild(s); }
      $("chat").appendChild(div); div.scrollIntoView({ block: "nearest" }); return div;
    }

    async function ask(q) {
      bubble("user", q); $("clear").hidden = false;
      const quick = answer(q), k = $("key").value.trim() || storedKey();
      if (agentsOn && await askAgents(q, k)) return;
      const agentsNote = agentsOn ? "The AI agents on the laptop were not reachable, so: " : "";
      if (!k) {
        bubble("bot", quick, agentsNote + "Instant answer from the data. Add a free Gemini key in Connect AI for answers in natural words.");
        chat.push({ role: "user", text: q }, { role: "bot", text: quick }); return;
      }
      const b = bubble("bot", quick, "⏳ Improving the wording with AI…");
      try {
        const r = await askFast(context(q), q, chat, k, dataNote, 2000);
        b.textContent = r.text;
        const s = document.createElement("span"); s.className = "foot"; s.textContent = `AI: Gemini · ${r.model}`; b.appendChild(s);
        chat.push({ role: "user", text: q }, { role: "bot", text: r.text });
      } catch {
        b.querySelector(".foot").textContent = "Instant answer from the data (the AI did not reply within 2 seconds).";
        chat.push({ role: "user", text: q }, { role: "bot", text: quick });
      }
    }

    $("ask-form").addEventListener("submit", (ev) => { ev.preventDefault(); const q = $("question").value.trim(); if (q) { $("question").value = ""; ask(q); } });
    $("clear").addEventListener("click", () => { chat.length = 0; $("chat").innerHTML = ""; $("clear").hidden = true; });

    function setExamples(list) {
      $("examples").innerHTML = "";
      list.forEach((q) => {
        const b = document.createElement("button"); b.className = "btn example"; b.type = "button"; b.textContent = q;
        b.onclick = () => ask(q); $("examples").appendChild(b);
      });
    }
    return { ask, setExamples };
  }

  return { setup };
})();
