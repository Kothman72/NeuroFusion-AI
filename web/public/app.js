"use strict";

const ICONS = {
  clinical: "M19 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V5a2 2 0 0 0-2-2zm-1 10h-4v4h-4v-4H6v-4h4V5h4v4h4z",
  mri: "M12 3a9 9 0 0 0-9 9 9 9 0 0 0 9 9 9 9 0 0 0 9-9 9 9 0 0 0-9-9zm0 3a6 6 0 0 1 6 6 6 6 0 0 1-6 6 6 6 0 0 1-6-6 6 6 0 0 1 6-6zm0 3a3 3 0 1 0 0 6 3 3 0 0 0 0-6z",
  ct: "M4 4h16a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2zm8 3a5 5 0 1 0 0 10 5 5 0 0 0 0-10zm0 2.5a2.5 2.5 0 1 1 0 5 2.5 2.5 0 0 1 0-5z",
};
const KIND_LABEL = { clinical: "Clinical data", mri: "MRI scan", ct: "CT scan" };

const state = { modules: [], filter: "all", query: "" };
const $ = (selector) => document.querySelector(selector);

function el(tag, options = {}, children = []) {
  const node = document.createElement(tag);
  const { className, text, attrs } = options;
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  for (const [name, value] of Object.entries(attrs || {})) node.setAttribute(name, value);
  for (const child of children) node.append(child);
  return node;
}

function icon(kind) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", "24");
  svg.setAttribute("height", "24");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("fill", "currentColor");
  path.setAttribute("d", ICONS[kind] || ICONS.clinical);
  svg.append(path);
  return svg;
}

function card(module) {
  const familyClass = module.family === "Machine learning" ? "ml" : "dl";
  const classList = el("ul", {}, module.classes.map((name) => el("li", { text: name.replaceAll("_", " ") })));
  return el("article", { className: "card" }, [
    el("div", { className: "card-head" }, [
      el("span", { className: "card-icon" }, [icon(module.kind)]),
      el("div", {}, [el("h3", { text: module.title }), el("p", { className: "disease", text: module.disease })]),
    ]),
    el("div", { className: "badges" }, [
      el("span", { className: `badge ${familyClass}`, text: module.family }),
      el("span", { className: "badge", text: KIND_LABEL[module.kind] }),
      el("span", {
        className: `badge ${module.ready ? "ok" : "bad"}`,
        text: module.ready ? `Ready · ${module.sizeMb} MB` : "Model missing",
      }),
    ]),
    el("p", { className: "summary", text: module.summary }),
    el("dl", { className: "facts" }, [
      el("dt", { text: "Input" }), el("dd", { text: module.inputs }),
      el("dt", { text: "Model" }), el("dd", { text: module.model }),
    ]),
    el("details", { className: "classes" }, [
      el("summary", { text: `${module.classes.length} possible results` }),
      classList,
    ]),
    el("a", { className: "btn btn-primary", text: `Open ${module.title}`, attrs: { href: `/app/${module.path}` } }),
  ]);
}

function render() {
  const query = state.query.trim().toLowerCase();
  const visible = state.modules.filter((module) => {
    const matchesFilter = state.filter === "all" || module.kind === state.filter;
    const haystack = [module.title, module.disease, module.modality, module.model, module.summary, ...module.classes]
      .join(" ").toLowerCase();
    return matchesFilter && (!query || haystack.includes(query));
  });
  const container = $("#cards");
  container.replaceChildren(...(visible.length
    ? visible.map(card)
    : [el("p", { className: "empty", text: "No model matches. Try another data type or search term." })]));
  container.setAttribute("aria-busy", "false");
  $("#results-count").textContent = `${visible.length} of ${state.modules.length} models shown`;
}

function countUp(node, target) {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches || target === 0) {
    node.textContent = target;
    return;
  }
  const start = performance.now();
  const tick = (now) => {
    const progress = Math.min((now - start) / 700, 1);
    node.textContent = Math.round(target * progress);
    if (progress < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

async function loadModules() {
  try {
    const response = await fetch("/api/modules");
    if (!response.ok) throw new Error(response.statusText);
    const { summary, modules } = await response.json();
    state.modules = modules;
    document.querySelectorAll("[data-stat]").forEach((node) => countUp(node, summary[node.dataset.stat]));
    render();
  } catch {
    $("#cards").replaceChildren(el("p", { className: "empty", text: "The model list could not be loaded. Reload the page to try again." }));
    $("#cards").setAttribute("aria-busy", "false");
  }
}

async function pollStatus() {
  const pill = $("#app-status");
  const text = $("#app-status-text");
  try {
    const response = await fetch("/api/health", { cache: "no-store" });
    const online = response.ok;
    pill.dataset.state = online ? "online" : "starting";
    text.textContent = online ? "Application online" : "Application starting…";
  } catch {
    pill.dataset.state = "starting";
    text.textContent = "Gateway unreachable";
  }
}

function setupTheme() {
  const root = document.documentElement;
  $("#theme-toggle").addEventListener("click", () => {
    const current = root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = current === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    localStorage.setItem("nf-theme", next);
  });
}

function setupFilters() {
  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      state.filter = chip.dataset.filter;
      document.querySelectorAll(".chip").forEach((other) => other.setAttribute("aria-pressed", String(other === chip)));
      render();
    });
  });
  $("#search").addEventListener("input", (event) => {
    state.query = event.target.value;
    render();
  });
}

setupTheme();
setupFilters();
loadModules();
pollStatus();
setInterval(pollStatus, 10000);
