"use strict";

const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.resolve(__dirname, "..");
const MANIFEST = path.join(__dirname, "data", "modules.json");

function loadModules() {
  const { modules } = JSON.parse(fs.readFileSync(MANIFEST, "utf8"));
  return modules;
}

function fileSizeMb(relativePath) {
  try {
    return fs.statSync(path.join(ROOT, relativePath)).size / 1048576;
  } catch {
    return null;
  }
}

/** Adds live model-file status to every module of the manifest. */
function modulesWithStatus() {
  return loadModules().map((module) => {
    const sizes = module.modelFiles.map(fileSizeMb);
    const ready = sizes.every((size) => size !== null);
    return {
      ...module,
      ready,
      sizeMb: ready ? Number(sizes.reduce((a, b) => a + b, 0).toFixed(1)) : null,
    };
  });
}

function summarize(modules) {
  const ready = modules.filter((m) => m.ready).length;
  return {
    total: modules.length,
    ready,
    machineLearning: modules.filter((m) => m.family === "Machine learning").length,
    deepLearning: modules.filter((m) => m.family === "Deep learning").length,
  };
}

module.exports = { modulesWithStatus, summarize, loadModules };
