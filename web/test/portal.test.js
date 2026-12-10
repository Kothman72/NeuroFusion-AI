"use strict";

const assert = require("node:assert/strict");
const { after, before, test } = require("node:test");

const { server } = require("../server");
const { loadGuidance, loadModules } = require("../lib");

let base;

before(async () => {
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  base = `http://127.0.0.1:${server.address().port}`;
});

after(() => new Promise((resolve) => server.close(resolve)));

test("every module has guidance and every guidance entry points at a real module", () => {
  const guidance = loadGuidance();
  const covered = new Set(guidance.conditions.flatMap((condition) => condition.modules));
  for (const module of loadModules()) assert.ok(covered.has(module.key), `no guidance for ${module.key}`);
});

test("guidance never omits the safety content", () => {
  const guidance = loadGuidance();
  assert.match(guidance.disclaimer, /not a medical device/i);
  assert.match(guidance.uncertainNote, /qualified healthcare professional/i);
  assert.ok(guidance.emergency.length > 0);
  for (const condition of guidance.conditions) {
    for (const field of ["symptoms", "treatments", "recommendations", "urgent"]) {
      assert.ok(condition[field].length > 0, `${condition.key} has no ${field}`);
    }
    assert.ok(condition.resultNote, `${condition.key} has no result note`);
  }
});

test("GET /api/guidance returns the guidance", async () => {
  const response = await fetch(`${base}/api/guidance`);
  assert.equal(response.status, 200);
  const body = await response.json();
  assert.equal(body.conditions.length, loadGuidance().conditions.length);
});

test("portal pages are served", async () => {
  for (const page of ["/", "/guide.html", "/common.js", "/guide.js", "/app.js"]) {
    const response = await fetch(`${base}${page}`);
    assert.equal(response.status, 200, page);
  }
  assert.equal((await fetch(`${base}/missing`)).status, 404);
});

test("every portal page loads the floating assistant widget", async () => {
  for (const page of ["/", "/guide.html", "/missing"]) {
    const html = await (await fetch(`${base}${page}`)).text();
    assert.match(html, /<script src="\/assistant\/widget\.js" defer><\/script>/, page);
  }
});
