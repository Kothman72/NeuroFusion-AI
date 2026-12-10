"use strict";

// Shared by every portal page: DOM helpers, theme, mobile menu and application status.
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

async function pollStatus() {
  const pill = $("#app-status");
  const text = $("#app-status-text");
  if (!pill) return;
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

function setupMenu() {
  const button = $("#menu-toggle");
  const nav = $("#main-nav");
  const close = () => {
    button.setAttribute("aria-expanded", "false");
    nav.classList.remove("open");
  };
  button.addEventListener("click", () => {
    const open = button.getAttribute("aria-expanded") !== "true";
    button.setAttribute("aria-expanded", String(open));
    nav.classList.toggle("open", open);
  });
  nav.addEventListener("click", (event) => event.target.closest("a") && close());
  document.addEventListener("keydown", (event) => event.key === "Escape" && close());
}

function setupBackToTop() {
  const button = $("#back-to-top");
  if (!button) return;
  addEventListener("scroll", () => button.classList.toggle("show", scrollY > 600), { passive: true });
  button.addEventListener("click", () => scrollTo({ top: 0 }));
}

setupTheme();
setupMenu();
setupBackToTop();
pollStatus();
setInterval(pollStatus, 10000);
