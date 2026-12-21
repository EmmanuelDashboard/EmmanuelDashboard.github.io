"use strict";
/* Shared "Ask" tab for both dashboards (digital-twin season and live monitor).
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

  const system = (dataNote) => "You are the AI-CEA assistant for controlled environment agriculture (greenhouses, " +
    "vertical farms, plant factories). Answer in one to three short sentences (at most 60 words), confident, friendly " +
    "and clear. For questions about this CEA facility, use only the numbers in the message and keep every number and " +
    "unit exactly as given; never invent facility data. For general CEA questions the message does not cover, answer " +
    "briefly from expert knowledge and begin with 'In general,'; for predictions months or years ahead give ranges or " +
    "scenarios, never certainties. Never mention 'facts', 'context' or 'the information provided'. For complex research " +
    "questions, suggest consulting Emmanuel, the researcher who developed AI-CEA. Questions may come from speech " +
    "recognition: read a misheard word in the CEA context (for example 'performers' is probably 'farmers'). " +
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

  /* Questions about the platform itself (answered without the agents, e.g. on a phone). Same facts as the Help
     agent's data/guides/about_ai_cea.md. */
  const ABOUT = [
    [/\b(who|whom)\b.*\b(develop|made|make|built|build|creat|design)|\bdeveloper\b|\bauthor\b/i,
      "AI-CEA was developed by Emmanuel, a researcher working on artificial intelligence for controlled environment " +
      "agriculture in Canada. For detailed or research questions, please consult Emmanuel."],
    [/\b(cell ?phone|phone|mobile|smartphone|tablet|android|iphone)\b/i,
      "Yes. The Season dashboard and the Live page work in any phone or tablet browser, with no app to install. Voice " +
      "works in Chrome (Android) and Safari (iPhone). After the password is entered, the AI agent team answers on phones, " +
      "tablets and computers from the AI-CEA cloud server, with no laptop needed."],
    [/\b(demo|demonstration|presentation|professional researchers?)\b/i,
      "Yes, as a research prototype and demonstrator: economic MPC climate control, explainable AI answers, a " +
      "multi-agent system (A2A, MCP, AG-UI), RAG, voice and a reinforcement-learning baseline. Its limits should be " +
      "stated: readings from a digital twin, placeholder prices, early-stage RL, not yet validated in a commercial CEA facility. For " +
      "collaborations, please consult Emmanuel."],
    [/\bpassword\b/i, "Season dashboard: use \"Change password\" (on the research laptop). Live page: sign in and use " +
      "\"Change password\" next to \"Sign out\"."],
    [/\b(voice|microphone)\b/i, "Tap the microphone in the Ask tab and speak; the answer is read aloud. Tick \"Read " +
      "answers aloud\" to hear answers to typed questions too."],
    [/\b(real data|data real|real sensors?)\b/i, "For now the readings come from a digital twin of a lettuce growing facility (a crop and climate model with real " +
      "Ontario weather), replayed in real time; a sensor box is planned."],
  ];
  const aboutAnswer = (q) => { const m = ABOUT.find(([re]) => re.test(q)); return m ? m[1] : null; };

  function storedKey() {
    try { return localStorage.getItem("ghKey") || sessionStorage.getItem("ghKey") || ""; } catch { return ""; }
  }
  // The key shared by the research laptop is kept only while the tab is open (no automatic access on the device);
  // erase copies that older versions kept on the device.
  try {
    const s = localStorage.getItem("ghKeyShared");
    if (s) { if (localStorage.getItem("ghKey") === s) localStorage.removeItem("ghKey"); localStorage.removeItem("ghKeyShared"); }
  } catch { /* storage blocked */ }

  /* ---------- AI key shared by the research laptop (it travels inside the password-protected season data) ---------- */
  async function openBundle(bytes, pw) {
    if (String.fromCharCode(...bytes.subarray(0, 4)) !== "GHE1") throw new Error("unknown data file");
    const rounds = new DataView(bytes.buffer, bytes.byteOffset).getUint32(4);
    const salt = bytes.slice(8, 24), iv = bytes.slice(24, 36), ct = bytes.slice(36);
    const base = await crypto.subtle.importKey("raw", new TextEncoder().encode(pw), "PBKDF2", false, ["deriveKey"]);
    const key = await crypto.subtle.deriveKey({ name: "PBKDF2", hash: "SHA-256", salt, iterations: rounds },
      base, { name: "AES-GCM", length: 256 }, false, ["decrypt"]);
    const plain = await crypto.subtle.decrypt({ name: "AES-GCM", iv }, key, ct);
    return JSON.parse(await new Response(new Blob([plain]).stream().pipeThrough(new DecompressionStream("gzip"))).text());
  }

  /* Uses the shared key unless this device has its own key; removes it again when the laptop stops sharing.
     Returns the shared key ("" when none is shared or this device uses its own key). */
  function applyShared(ai, keep) {
    const k = (ai && ai.gemini_key) || "";
    // Proof of access for the cloud agent team, kept for this tab even when the device words answers with its own key.
    try { if (k) sessionStorage.setItem("ghAccess", k); else sessionStorage.removeItem("ghAccess"); } catch { /* blocked */ }
    try {
      const own = localStorage.getItem("ghKey") || sessionStorage.getItem("ghKey") || "";
      const prev = localStorage.getItem("ghKeyShared") || sessionStorage.getItem("ghKeyShared") || "";
      if (own && own !== prev) return "";
      for (const s of [localStorage, sessionStorage]) { s.removeItem("ghKey"); s.removeItem("ghKeyShared"); }
      if (k) { const s = keep ? localStorage : sessionStorage; s.setItem("ghKey", k); s.setItem("ghKeyShared", k); }
    } catch { /* storage blocked: the caller puts the key in the box */ }
    return k;
  }

  /* Live page: the season password is not typed there, so use the one this browser kept when the Season dashboard
     was opened. Resolves to the shared key, "" (none), or null (no saved password / could not read the data). */
  async function sharedFromSeason(url) {
    let pw = "", keep = false;
    try { keep = !!localStorage.getItem("ghPw"); pw = sessionStorage.getItem("ghPw") || localStorage.getItem("ghPw") || ""; } catch { /* blocked */ }
    if (!pw || !(window.crypto && crypto.subtle && window.DecompressionStream)) return null;
    try {
      const r = await fetch(url, { cache: "no-cache" });
      if (!r.ok) return null;
      return applyShared((await openBundle(new Uint8Array(await r.arrayBuffer()), pw)).ai, keep);
    } catch { return null; }
  }
  const SHARED_MSG = "AI is on: the research laptop shared a Gemini key with this dashboard, so there is nothing to paste.";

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
  async function runAgents(messages, key, on, token = "") {
    // Proof that this device may use the team: the shared key (Season dashboard) or the Live sign-in (viewers list).
    const props = {};
    if (key) props.gemini_key = key;                   // words the answer (the device's own key or the shared one)
    if (token) props.live_token = token;
    try { const a = sessionStorage.getItem("ghAccess"); if (a) props.access_key = a; } catch { /* blocked */ }
    const body = { threadId: "dashboard", runId: `run-${Date.now()}`, state: {}, tools: [], context: [],
      forwardedProps: props, messages };
    const r = await fetch(`${agentsUrl()}/agui`, { method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" }, body: JSON.stringify(body) });
    if (!r.ok || !r.body) {
      let why = `HTTP ${r.status}`;
      try { const j = await r.json(); if (j && j.error) why = j.error; } catch { /* not JSON */ }
      throw new Error(why);
    }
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
  function setup({ answer, context, dataNote, sharedFrom, linkFile, authToken }) {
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
    let agentsOn = false, agentCount = 0, waking = null, connect = () => {}, lastAgentError = "";
    const hasAgentsUi = !!$("use-agents");
    const showStatus = () => {
      const k = $("key").value.trim();
      $("ai-status").textContent = agentsOn ? `· AI agent team on${agentCount ? ` (${agentCount} agents)` : ""}`
        : (k ? "· key entered" : "· not connected");
      const banner = $("agents-banner");
      if (banner) banner.hidden = !agentsOn;
    };
    const keyReady = !sharedFrom ? Promise.resolve() :    // Live page: pick up the key the research laptop shared
      sharedFromSeason(sharedFrom).then((k) => {
        if (k === null) {
          if (!$("key").value.trim()) $("check-msg").textContent = "The AI agent team works here after you sign in. For Gemini " +
            "wording as well, open the Season dashboard in this tab first and enter its password.";
          return;
        }
        $("key").value = storedKey() || k; models = null;
        if (k && $("key").value === k && !agentsOn) {
          $("ai-status").textContent = "· AI on (shared key)"; $("check-msg").textContent = SHARED_MSG;
        } else showStatus();
      });
    if (hasAgentsUi) {
      let saved = null;
      try {
        saved = JSON.parse(localStorage.getItem(AGENTS) || "null");
        // Choices saved before the cloud team existed (v < 2, e.g. "untick on the phone") no longer apply.
        if (saved && saved.v !== 2) { saved = null; localStorage.removeItem(AGENTS); }
        if (saved && saved.url) $("agents-url").value = saved.url;
        if (saved && saved.manual) { agentsOn = !!saved.on; $("use-agents").checked = agentsOn; }
      } catch { /* storage blocked */ }
      const saveAgents = () => {
        agentsOn = $("use-agents").checked;
        try { localStorage.setItem(AGENTS, JSON.stringify({ on: agentsOn, url: agentsUrl(), manual: true, v: 2 })); } catch { /* blocked */ }
        showStatus();
      };
      // Phones and tablets go straight to the secure link (no local-network pop-up there).
      const mobile = (navigator.userAgentData && navigator.userAgentData.mobile) || /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent);
      /* Phones, tablets and other computers: the research laptop publishes a secure link (agents.json). The team
         answers only devices that unlocked the dashboard (they forward the shared AI key). */
      const viaLink = async () => {
        await keyReady;
        if (agentsOn || !linkFile || !($("key").value.trim() || storedKey() || (authToken && authToken()))) return;
        try {
          const d = await (await fetch(linkFile, { cache: "no-cache" })).json();
          if (!/^https:\/\/[a-z0-9-]+\.(trycloudflare\.com|onrender\.com)$/.test((d && d.url) || "")) return;
          const cloud = /onrender\.com$/.test(d.url);
          $("agents-url").value = d.url;
          // The free cloud server sleeps when unused: the first visit wakes it (up to about a minute).
          if (cloud) $("agents-msg").textContent = "Waking up the AI agent team in the cloud (up to one minute)…";
          if (waking) return;                                        // already connecting
          waking = agentsHealth(cloud ? 90000 : 8000);
          const h = await waking.finally(() => { waking = null; });
          agentsOn = true; agentCount = (h.agents || []).length; $("use-agents").checked = true;
          $("agents-msg").textContent = cloud ? `Connected: ${agentCount} agents on the AI-CEA cloud server.`
            : `Connected through the secure link: ${agentCount} agents on the research laptop.`;
          showStatus();
        } catch { if (!agentsOn) $("agents-url").value = (saved && saved.url) || "http://127.0.0.1:8765"; }
      };
      if (!(saved && saved.manual && !saved.on)) {                  // auto: use the team whenever it is reachable
        connect = viaLink;                                           // Live page: again after signing in
        if (mobile) viaLink();
        else agentsHealth(2500).then((h) => {
          agentsOn = true; agentCount = (h.agents || []).length; $("use-agents").checked = true;
          $("agents-msg").textContent = `Connected automatically: ${agentCount} agents on this laptop. Untick to use the quick answers instead.`;
          showStatus();
        }).catch(viaLink);                                           // not this laptop: try the secure link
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
    const AGENT_ICON = { climate: "🌡", controller: "⚙", crop: "🌱", energy: "⚡", outlook: "📈", knowledge: "📚",
      cea: "🎓", coach: "🧭", help: "❓" };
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
          const label = `${AGENT_ICON[p.key] || "•"} ${p.agent}` + (p.general ? " · general answer (not from your CEA data)" : "");
          const b = el("div", "part"); b.append(el("div", `agent-name a-${p.key}`, label), el("div", "", p.brief));
          div.appendChild(b);
        });
      }
      if (rv.numbers_total !== undefined) {
        div.appendChild(el("div", `who review ${rv.approved ? "ok" : "warn"}`,
          `🛡 Major agent: ${rv.approved ? "✓ checked" : "⚠ not approved"} — ` +
          (rv.general ? "general answer, checked for safety" : rv.numbers_total === 0 ? "no numbers to verify, checked for safety"
            : `${rv.numbers_checked}/${rv.numbers_total} numbers match the data`) +
          (st.note ? `. ${st.note}` : "")));
      }
      const how = el("details", "how"); how.appendChild(el("summary", "", "How this answer was made"));
      how.appendChild(steps);
      const src = [...new Set(st.sources || [])].slice(0, 4).join("; ");
      how.appendChild(el("span", "foot", [st.combined_by_ai ? `wording: ${st.model}` : "wording: the agents' own answers (no AI key)",
        `data: ${st.data_mode || "?"}`, src && `sources: ${src}`, "protocols: AG-UI → A2A → MCP"].filter(Boolean).join(" · ")));
      div.appendChild(how);
    }

    async function askAgents(q, k, spoken = false) {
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
        }, authToken ? authToken() : "");
        const st = r.state || {};
        if (st.contributions) renderTeamAnswer(div, r.text, st, steps);
        else foot.textContent = "Answer from the AI agents";
        chat.push({ role: "user", text: q }, { role: "bot", text: r.text });
        say(spokenTeamAnswer(r.text, st), spoken);
        return true;
      } catch (e) {
        div.remove();
        lastAgentError = (e && e.message) || "no answer";
        return false;
      }
    }

    /* ---------- voice: speak a question (speech recognition) and hear the answer (speech synthesis) ---------- */
    const lang = /^(en|fr)/i.test(navigator.language || "") ? navigator.language : "en-US";
    const speakBox = $("speak");
    if (speakBox) {
      try { speakBox.checked = localStorage.getItem("ghSpeak") === "1"; } catch { /* storage blocked */ }
      speakBox.addEventListener("change", () => {
        try { localStorage.setItem("ghSpeak", speakBox.checked ? "1" : "0"); } catch { /* blocked */ }
        if (!speakBox.checked && window.speechSynthesis) speechSynthesis.cancel();
      });
    }
    // read units and symbols as words
    const forSpeech = (t) => String(t || "")
      .replace(/kWh\/m²/g, " kilowatt hours per square metre").replace(/mg\/m²\/s/g, " milligrams per square metre per second")
      .replace(/kg\/m²/g, " kilograms per square metre").replace(/g\/m²/g, " grams per square metre")
      .replace(/W\/m²/g, " watts per square metre").replace(/CAD\/m²/g, " Canadian dollars per square metre")
      .replace(/mm\/s/g, " millimetres per second").replace(/°C/g, " degrees").replace(/%/g, " percent")
      .replace(/\bppm\b/g, "parts per million").replace(/CO2|CO₂/g, "C O 2").replace(/\bMPC\b/g, "M P C")
      .replace(/(\d)–(\d)/g, "$1 to $2").replace(/[★🛡⚙🌡🌱⚡📚🧭✓]/g, "").replace(/\s+/g, " ").trim();
    function say(text, spoken = false) {
      if (!window.speechSynthesis || !(spoken || (speakBox && speakBox.checked))) return;
      speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(forSpeech(text));
      u.lang = lang; u.rate = 1.0;
      speechSynthesis.speak(u);
    }
    function spokenTeamAnswer(text, st) {
      const parts = st.contributions || [], rv = st.review || {};
      const body = st.combined_by_ai ? `Emmanuel agent says: ${text}`
        : parts.map((p) => `${p.agent} says: ${p.brief}`).join(" ");
      const check = rv.numbers_total === undefined ? "" : rv.general ? " This is a general answer, not from your CEA data."
        : ` Major agent: ${rv.approved ? "checked" : "not approved"}, ${rv.numbers_checked} of ${rv.numbers_total} numbers match the data.`;
      return `Emmanuel agent asked ${parts.map((p) => p.agent).join(" and ") || "the agents"}. ${body}${check}`;
    }

    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SR && $("mic")) {
      $("mic").hidden = false;
      if ($("voice-note")) $("voice-note").hidden = false;
      let rec = null;
      const typed = $("question").placeholder;
      $("mic").addEventListener("click", () => {
        if (rec) { rec.stop(); return; }                 // second tap: stop listening
        if (window.speechSynthesis) speechSynthesis.cancel();
        rec = new SR(); rec.lang = lang; rec.interimResults = true; rec.continuous = false; rec.maxAlternatives = 1;
        let heard = "";
        $("mic").classList.add("listening"); $("question").value = ""; $("question").placeholder = "Listening… speak now";
        rec.onresult = (e) => {
          let interim = "";
          for (let i = e.resultIndex; i < e.results.length; i++) {
            if (e.results[i].isFinal) heard += e.results[i][0].transcript; else interim += e.results[i][0].transcript;
          }
          $("question").value = (heard + interim).trim();
        };
        rec.onerror = (e) => {
          $("question").placeholder = e.error === "not-allowed" || e.error === "service-not-allowed"
            ? "Microphone blocked: allow the microphone for this site" : "I did not catch that: tap 🎤 and try again";
        };
        rec.onend = () => {
          $("mic").classList.remove("listening"); rec = null;
          const q = (heard || $("question").value).trim();
          if (q) { $("question").value = ""; $("question").placeholder = typed; ask(q, { spoken: true }); }
          else if ($("question").placeholder.startsWith("Listening")) $("question").placeholder = typed;
        };
        try { rec.start(); } catch { $("mic").classList.remove("listening"); rec = null; $("question").placeholder = typed; }
      });
    }

    function bubble(role, text, foot) {
      const div = document.createElement("div"); div.className = `msg ${role === "user" ? "user" : "bot"}`;
      div.textContent = text;
      if (foot) { const s = document.createElement("span"); s.className = "foot"; s.textContent = foot; div.appendChild(s); }
      $("chat").appendChild(div); div.scrollIntoView({ block: "nearest" }); return div;
    }

    async function ask(q, opts = {}) {
      const spoken = !!opts.spoken;                    // a spoken question gets a spoken answer
      const ub = bubble("user", (spoken ? "🎤 " : "") + q); $("clear").hidden = false;
      const quick = answer(q), k = $("key").value.trim() || storedKey();
      if (!agentsOn && waking) {                       // the cloud team is waking up: wait for it, do not skip it
        const w = bubble("bot", "⏳ Waking up the AI agent team in the cloud (up to one minute)…");
        try { await waking; } catch { /* not reachable: quick answer below */ }
        await new Promise((r) => setTimeout(r, 0));    // let the connection finish
        w.remove();
      }
      if (agentsOn && await askAgents(q, k, spoken)) return;
      const agentsNote = agentsOn ? `The AI agent team could not answer (${lastAgentError}), so: ` : "";
      const about = aboutAnswer(q);
      if (about) {                                     // a question about the platform itself
        bubble("bot", about, agentsNote + "About AI-CEA");
        chat.push({ role: "user", text: q }, { role: "bot", text: about }); say(about, spoken); return;
      }
      if (!k) {
        bubble("bot", quick, agentsNote + "Instant answer from the data. Add a free Gemini key in Connect AI for answers in natural words.");
        chat.push({ role: "user", text: q }, { role: "bot", text: quick }); say(quick, spoken); return;
      }
      const b = bubble("bot", quick, "⏳ Improving the wording with AI…");
      try {
        const r = await askFast(context(q), q, chat, k, dataNote, 2000);
        b.textContent = r.text;
        const s = document.createElement("span"); s.className = "foot"; s.textContent = `AI: Gemini · ${r.model}`; b.appendChild(s);
        chat.push({ role: "user", text: q }, { role: "bot", text: r.text }); say(r.text, spoken);
      } catch {
        b.querySelector(".foot").textContent = "Instant answer from the data (the AI did not reply within 2 seconds).";
        chat.push({ role: "user", text: q }, { role: "bot", text: quick }); say(quick, spoken);
      }
      return ub;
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
    return { ask, setExamples, connect: () => connect() };
  }

  return { setup, applyShared, SHARED_MSG };
})();
