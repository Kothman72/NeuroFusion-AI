"use strict";

const { spawn } = require("node:child_process");
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");

const express = require("express");
const { createProxyMiddleware } = require("http-proxy-middleware");

const { modulesWithStatus, summarize, loadGuidance } = require("./lib");

const ROOT = path.resolve(__dirname, "..");
const PORT = Number(process.env.PORT || 3000);
const STREAMLIT_PORT = Number(process.env.STREAMLIT_PORT || 8501);
const BASE = "/app";
const STREAMLIT_URL = `http://127.0.0.1:${STREAMLIT_PORT}`;
const ASSISTANT_PORT = Number(process.env.NF_ASSISTANT_PORT || 8600);
const ASSISTANT_URL = `http://127.0.0.1:${ASSISTANT_PORT}`;
const VENV_PYTHON = path.join(ROOT, ".venv", "Scripts", "python.exe");

let streamlit = null;
let assistant = null;
let stopping = false;

function startAssistant() {
  if (process.env.NF_SPAWN_ASSISTANT === "0") return;
  const python = fs.existsSync(VENV_PYTHON) ? VENV_PYTHON : "python";
  const folder = path.join(ROOT, "LLM_Integration");
  const startedAt = Date.now();
  const child = spawn(python, [path.join(folder, "service.py")], {
    cwd: folder,
    stdio: ["ignore", "inherit", "inherit"],
    env: { ...process.env, NF_ASSISTANT_PORT: String(ASSISTANT_PORT) },
  });
  assistant = child;
  child.on("exit", (code) => {
    console.error(`Care assistant service stopped (exit code ${code}).`);
    if (assistant === child) assistant = null;
    // Restart after a crash, but not in a tight loop (e.g. when the port is already taken).
    if (!stopping && Date.now() - startedAt > 10000) setTimeout(startAssistant, 2000);
  });
}

function startStreamlit() {
  if (process.env.NF_SPAWN_STREAMLIT === "0") return;
  const python = fs.existsSync(VENV_PYTHON) ? VENV_PYTHON : "python";
  streamlit = spawn(
    python,
    [
      "-m", "streamlit", "run", "app.py",
      "--server.headless=true",
      "--server.address=127.0.0.1",
      `--server.port=${STREAMLIT_PORT}`,
      `--server.baseUrlPath=${BASE.slice(1)}`,
      "--browser.gatherUsageStats=false",
    ],
    {
      cwd: ROOT,
      stdio: ["ignore", "inherit", "inherit"],
      env: { ...process.env, NF_PORTAL: "1", TF_CPP_MIN_LOG_LEVEL: "2" },
    },
  );
  streamlit.on("exit", (code) => {
    console.error(`Streamlit stopped (exit code ${code}).`);
    streamlit = null;
  });
}

function checkStreamlit() {
  return new Promise((resolve) => {
    const request = http.get(`${STREAMLIT_URL}${BASE}/_stcore/health`, { timeout: 1500 }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    request.on("error", () => resolve(false));
    request.on("timeout", () => {
      request.destroy();
      resolve(false);
    });
  });
}

const app = express();
app.disable("x-powered-by");
app.use((req, res, next) => {
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("Referrer-Policy", "same-origin");
  next();
});

app.get("/api/modules", (req, res) => {
  const modules = modulesWithStatus();
  res.json({ summary: summarize(modules), modules });
});

app.get("/api/guidance", (req, res) => {
  res.json(loadGuidance());
});

app.get("/api/health", async (req, res) => {
  const online = await checkStreamlit();
  res.status(online ? 200 : 503).json({ gateway: "ok", app: online ? "ok" : "starting" });
});

// Everything under /app is the Streamlit application, including its WebSocket.
const proxy = createProxyMiddleware({
  target: STREAMLIT_URL,
  changeOrigin: true,
  ws: true,
  pathFilter: (pathname) => pathname === BASE || pathname.startsWith(`${BASE}/`),
  on: {
    error: (err, req, res) => {
      if (res && typeof res.writeHead === "function" && !res.headersSent) {
        res.writeHead(503, { "Content-Type": "text/plain; charset=utf-8" });
        res.end("NeuroFusion AI is still starting. Please reload in a few seconds.");
      }
    },
  },
});
app.use(proxy);

// The floating care assistant: /assistant/chat (streamed) and /assistant/widget.js.
const assistantProxy = createProxyMiddleware({
  target: ASSISTANT_URL,
  changeOrigin: true,
  xfwd: true,
  pathFilter: (pathname) => pathname === "/assistant" || pathname.startsWith("/assistant/"),
  pathRewrite: { "^/assistant": "" },
  on: {
    error: (err, req, res) => {
      if (res && typeof res.writeHead === "function" && !res.headersSent) {
        res.writeHead(503, { "Content-Type": "application/json; charset=utf-8" });
        res.end(JSON.stringify({ error: "The assistant is starting. Please try again in a few seconds." }));
      }
    },
  },
});
app.use(assistantProxy);
app.use(express.static(path.join(__dirname, "public"), { extensions: ["html"], maxAge: 0 }));
app.use((req, res) => res.status(404).sendFile(path.join(__dirname, "public", "404.html")));

const server = http.createServer(app);
server.on("upgrade", proxy.upgrade);

function shutdown() {
  stopping = true;
  if (streamlit) streamlit.kill();
  if (assistant) assistant.kill();
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 1500).unref();
}
process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
process.on("exit", () => {
  stopping = true;
  if (streamlit) streamlit.kill();
  if (assistant) assistant.kill();
});

if (require.main === module) {
  server.listen(PORT, "127.0.0.1", () => {
    console.log(`NeuroFusion AI portal:  http://localhost:${PORT}`);
    console.log(`Streamlit application:  http://localhost:${PORT}${BASE}/`);
    startAssistant();
    startStreamlit();
  });
}

module.exports = { app, server };
