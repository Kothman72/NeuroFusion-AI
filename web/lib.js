"use strict";

const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.resolve(__dirname, "..");
const MANIFEST = path.join(__dirname, "data", "modules.json");
const GUIDANCE = path.join(__dirname, "data", "guidance.json");

function loadModules() {
  const { modules } = JSON.parse(fs.readFileSync(MANIFEST, "utf8"));
  return modules;
}

/** General health guidance per condition; each module key must belong to a known module. */
function loadGuidance() {
  const guidance = JSON.parse(fs.readFileSync(GUIDANCE, "utf8"));
  const known = new Set(loadModules().map((module) => module.key));
  for (const condition of guidance.conditions) {
    for (const key of condition.modules) {
      if (!known.has(key)) throw new Error(`guidance "${condition.key}" refers to unknown module "${key}"`);
    }
  }
  return guidance;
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

module.exports = { modulesWithStatus, summarize, loadModules, loadGuidance };
