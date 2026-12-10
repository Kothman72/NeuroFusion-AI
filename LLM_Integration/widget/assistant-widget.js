/* NeuroFusion Care Assistant - floating chat widget.
 * Self-contained: include with <script src=".../widget.js"></script>. Styles are inlined by service.py.
 * Optional: window.NeuroFusionAssistant.setContext({ page, results: [{ module, label, score, flagged }] }).
 */
(() => {
  "use strict";
  if (window.NeuroFusionAssistant) return;

  const CSS = "__NF_CSS__";
  const STORE = "nf-assistant-v1";
  const MAX_SENT = 12;
  const currentScript = document.currentScript;
  const API = (
    (currentScript && currentScript.dataset.api) ||
    (currentScript && currentScript.src ? currentScript.src.replace(/\/widget\.js(\?.*)?$/, "") : "/assistant")
  ).replace(/\/$/, "");
  // The same service is reachable directly and, when the portal runs, through its /assistant proxy.
  const BASES = [API, /\/assistant$/.test(API) ? "http://127.0.0.1:8600" : "/assistant"];
  let baseIndex = 0;
  let lastBase = API;

  const ICONS = {
    chat: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 11.5a8.4 8.4 0 0 1-8.9 8.4 8.8 8.8 0 0 1-3.6-.8L3 21l1.9-5.2a8.2 8.2 0 0 1-1.4-4.6A8.5 8.5 0 0 1 12 3a8.4 8.4 0 0 1 9 8.5Z"/><path d="M12 8v6M9 11h6"/></svg>',
    close: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg>',
    fresh: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>',
    send: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7"/></svg>',
    stop: '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>',
  };

  const WELCOME =
    "Hello! I'm the **NeuroFusion Care Assistant**. I can explain epilepsy, stroke, Alzheimer's disease and brain tumors, " +
    "help you understand a screening result, and tell you what to do next.\n\n" +
    "I give general information only, never a diagnosis.";
  const DEFAULT_CHIPS = [
    "What are the warning signs of a stroke?",
    "What should I do if someone has a seizure?",
    "Which doctor should I see?",
  ];
  const RESULT_CHIPS = ["Explain my latest result", "What should I do next?"];
  const ERROR_TEXT =
    "I couldn't reach the assistant right now. Please try again in a moment. If it is urgent, contact a qualified doctor or your local emergency services.";
  const BUSY_TEXT = "Too many messages in a short time. Please wait a moment and try again.";

  // ---- state ------------------------------------------------------------------------------------------------------
  const saved = (() => {
    try {
      return JSON.parse(sessionStorage.getItem(STORE)) || {};
    } catch {
      return {};
    }
  })();
  const state = {
    messages: Array.isArray(saved.messages) ? saved.messages.filter((m) => m && typeof m.content === "string") : [],
    open: Boolean(saved.open),
    seen: saved.seen || "",
    busy: false,
    controller: null,
    context: window.__nfAssistantContext || { page: "", results: [] },
  };
  const persist = () => {
    try {
      sessionStorage.setItem(
        STORE,
        JSON.stringify({ messages: state.messages.slice(-40), open: state.open, seen: state.seen }),
      );
    } catch {
      /* storage unavailable (private mode): the chat simply will not survive a reload */
    }
  };

  // ---- safe, minimal Markdown (bold, italic, lists, paragraphs) -------------------------------------------------------
  const escapeHtml = (s) =>
    s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const inline = (s) =>
    escapeHtml(s)
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");
  function renderMarkdown(md) {
    const out = [];
    let list = null;
    const close = () => {
      if (list) out.push(`</${list}>`);
      list = null;
    };
    for (const raw of md.split("\n")) {
      const line = raw.trimEnd();
      let m;
      if ((m = line.match(/^\s*[-*•]\s+(.*)$/))) {
        if (list !== "ul") {
          close();
          out.push("<ul>");
          list = "ul";
        }
        out.push(`<li>${inline(m[1])}</li>`);
      } else if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
        if (list !== "ol") {
          close();
          out.push("<ol>");
          list = "ol";
        }
        out.push(`<li>${inline(m[1])}</li>`);
      } else if (!line.trim()) {
        close();
      } else {
        close();
        const heading = line.match(/^#{1,4}\s+(.*)$/);
        out.push(`<p>${heading ? `<strong>${inline(heading[1])}</strong>` : inline(line)}</p>`);
      }
    }
    close();
    return out.join("");
  }

  // ---- DOM ------------------------------------------------------------------------------------------------------------
  const host = document.createElement("div");
  host.id = "nf-assistant-host";
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = `
    <style>${CSS}</style>
    <div class="nf">
      <section class="panel" id="panel" role="dialog" aria-label="NeuroFusion Care Assistant" hidden>
        <header class="head">
          <span class="avatar">${ICONS.chat}</span>
          <div class="titles"><strong>Care Assistant</strong><span>General information, not a diagnosis</span></div>
          <button class="icon-btn" id="fresh" type="button" title="New chat" aria-label="Start a new chat">${ICONS.fresh}</button>
          <button class="icon-btn" id="close" type="button" title="Close" aria-label="Close the assistant">${ICONS.close}</button>
        </header>
        <div class="log" id="log" role="log" aria-live="polite" aria-label="Conversation" tabindex="0"></div>
        <div class="chips" id="chips"></div>
        <form class="composer" id="form">
          <textarea id="input" rows="1" maxlength="1000" placeholder="Ask about a condition, symptom or result" aria-label="Your message"></textarea>
          <button class="send" id="send" type="submit" aria-label="Send message">${ICONS.send}</button>
        </form>
        <p class="foot">General information only. Not a medical diagnosis. In an emergency, call your local emergency number.</p>
      </section>
      <button class="fab" id="fab" type="button" aria-expanded="false" aria-controls="panel" aria-label="Open the care assistant">
        ${ICONS.chat}<span class="badge" id="badge" hidden></span>
      </button>
    </div>`;
  const $ = (id) => root.getElementById(id);
  const nf = root.querySelector(".nf");
  const [panel, log, chips, form, input, send, fab, badge] = ["panel", "log", "chips", "form", "input", "send", "fab", "badge"].map($);

  // ---- theme ------------------------------------------------------------------------------------------------------------
  function isDark() {
    const html = document.documentElement;
    if (html.dataset.theme) return html.dataset.theme === "dark";
    const surface = document.querySelector(".stApp") || document.body;
    const rgba = getComputedStyle(surface).backgroundColor.match(/[\d.]+/g);
    if (rgba && (rgba.length < 4 || Number(rgba[3]) > 0)) {
      const [r, g, b] = rgba.map(Number);
      return 0.299 * r + 0.587 * g + 0.114 * b < 128;
    }
    return matchMedia("(prefers-color-scheme: dark)").matches;
  }
  const applyTheme = () => (nf.dataset.theme = isDark() ? "dark" : "light");
  new MutationObserver(applyTheme).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class", "style"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", applyTheme);

  // ---- rendering --------------------------------------------------------------------------------------------------------
  function bubble(role, markdown) {
    const node = document.createElement("div");
    node.className = `msg ${role === "user" ? "user" : "bot"}`;
    if (role === "user") node.textContent = markdown;
    else node.innerHTML = renderMarkdown(markdown);
    log.append(node);
    return node;
  }
  const scrollDown = () => (log.scrollTop = log.scrollHeight);

  function renderChat() {
    log.replaceChildren();
    bubble("assistant", WELCOME);
    for (const m of state.messages) bubble(m.role, m.content);
    renderChips();
    scrollDown();
  }

  const hasResults = () => Boolean(state.context.results && state.context.results.length);
  function renderChips() {
    chips.replaceChildren();
    if (state.messages.length) return;
    const labels = [...(hasResults() ? RESULT_CHIPS : []), ...DEFAULT_CHIPS];
    labels.forEach((label, i) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip" + (hasResults() && i < RESULT_CHIPS.length ? " result" : "");
      chip.textContent = label;
      chip.addEventListener("click", () => ask(label));
      chips.append(chip);
    });
  }

  // ---- chat -------------------------------------------------------------------------------------------------------------
  function setBusy(busy) {
    state.busy = busy;
    send.innerHTML = busy ? ICONS.stop : ICONS.send;
    send.setAttribute("aria-label", busy ? "Stop answering" : "Send message");
    send.disabled = false;
  }

  function requestContext() {
    return { page: state.context.page || document.title || "", results: state.context.results || [] };
  }

  async function ask(text) {
    text = text.trim();
    if (!text || state.busy) return;
    state.messages.push({ role: "user", content: text });
    persist();
    chips.replaceChildren();
    bubble("user", text);

    const reply = document.createElement("div");
    reply.className = "msg bot streaming";
    reply.innerHTML = '<span class="typing" aria-label="The assistant is typing"><i></i><i></i><i></i></span>';
    log.append(reply);
    scrollDown();

    setBusy(true);
    state.controller = new AbortController();
    let answer = "";
    try {
      const send = () => {
        lastBase = BASES[baseIndex];
        return fetch(`${lastBase}/chat`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ messages: state.messages.slice(-MAX_SENT), context: requestContext() }),
          signal: state.controller.signal,
        });
      };
      // The service may be restarting or one route to it may be unreachable: retry for about ten seconds,
      // alternating between the direct and the portal route until one answers.
      for (let attempt = 0; ; attempt++) {
        try {
          const response = await send();
          if (!response.ok || !response.body) {
            const error = new Error(`HTTP ${response.status}`);
            error.status = response.status;
            error.retryable = [404, 502, 503, 504].includes(response.status);
            throw error;
          }
          const reader = response.body.getReader();
          const decoder = new TextDecoder();
          for (;;) {
            const { value, done } = await reader.read();
            if (done) break;
            answer += decoder.decode(value, { stream: true });
            reply.innerHTML = renderMarkdown(answer);
            scrollDown();
          }
          answer += decoder.decode();
          reply.innerHTML = renderMarkdown(answer);
          break;
        } catch (error) {
          const retryable = error.status === undefined || error.retryable;
          if (error.name === "AbortError" || answer || !retryable || attempt >= 5) throw error;
          baseIndex = (baseIndex + 1) % BASES.length;
          await new Promise((resolve) => setTimeout(resolve, 2000));
        }
      }
    } catch (error) {
      if (error.name !== "AbortError") {
        console.warn("NeuroFusion assistant request failed:", error.status || error.name, error.message);
        reply.classList.add("error");
        const code = error.status ? `HTTP ${error.status}` : "no connection";
        reply.textContent = error.status === 429 ? BUSY_TEXT : `${ERROR_TEXT} (${code} – ${lastBase})`;
        reply.classList.remove("streaming");
        state.messages.pop();
        persist();
        setBusy(false);
        return;
      }
    }
    reply.classList.remove("streaming");
    if (answer.trim()) state.messages.push({ role: "assistant", content: answer });
    else reply.remove();
    persist();
    setBusy(false);
    scrollDown();
  }

  function newChat() {
    if (state.controller) state.controller.abort();
    state.messages = [];
    persist();
    renderChat();
    input.focus();
  }

  // ---- open / close -------------------------------------------------------------------------------------------------------
  function setOpen(open, focus = true) {
    state.open = open;
    panel.hidden = !open;
    fab.setAttribute("aria-expanded", String(open));
    fab.setAttribute("aria-label", open ? "Close the care assistant" : "Open the care assistant");
    if (open) {
      applyTheme();
      badge.hidden = true;
      state.seen = signature();
      scrollDown();
      if (focus) input.focus();
    }
    persist();
  }

  const signature = () => JSON.stringify((state.context.results || []).map((r) => [r.module, r.label]));

  // ---- events ---------------------------------------------------------------------------------------------------------------
  fab.addEventListener("click", () => {
    setOpen(!state.open);
    if (!state.open) fab.focus();
  });
  $("close").addEventListener("click", () => {
    setOpen(false);
    fab.focus();
  });
  $("fresh").addEventListener("click", newChat);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (state.busy) {
      state.controller.abort();
      return;
    }
    const text = input.value;
    input.value = "";
    input.style.height = "auto";
    ask(text);
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 110)}px`;
  });
  root.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && state.open) {
      setOpen(false);
      fab.focus();
    }
  });

  // ---- public API -----------------------------------------------------------------------------------------------------------
  window.NeuroFusionAssistant = {
    setContext(context) {
      state.context = context && typeof context === "object" ? context : { page: "", results: [] };
      renderChips();
      // Point out new results on the button while the panel is closed.
      if (!state.open && hasResults() && signature() !== state.seen) badge.hidden = false;
    },
    open: () => setOpen(true),
    close: () => setOpen(false),
  };

  const mount = () => {
    document.body.append(host);
    applyTheme();
    renderChat();
    setOpen(state.open, false);
    if (!state.open && hasResults() && signature() !== state.seen) badge.hidden = false;
  };
  if (document.body) mount();
  else document.addEventListener("DOMContentLoaded", mount, { once: true });
})();
