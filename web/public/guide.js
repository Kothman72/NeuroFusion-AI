"use strict";

const LISTS = [
  ["Common symptoms", "symptoms"],
  ["Treatment approaches (general)", "treatments"],
  ["Recommendations", "recommendations"],
  ["Seek urgent care for", "urgent"],
];

function listBlock(title, items, tone) {
  return el("section", { className: `list-card${tone ? ` ${tone}` : ""}` }, [
    el("h4", { text: title }),
    el("ul", {}, items.map((item) => el("li", { text: item }))),
  ]);
}

function conditionSection(condition, modules) {
  const related = modules.filter((module) => condition.modules.includes(module.key));
  return el("section", { className: "condition", attrs: { id: condition.key, "aria-labelledby": `${condition.key}-title` } }, [
    el("h2", { text: condition.title, attrs: { id: `${condition.key}-title` } }),
    el("p", { className: "modality", text: `Data used by the models: ${condition.modality}` }),
    el("p", { text: condition.overview }),
    el("div", { className: "list-grid" }, LISTS.map(([title, field]) =>
      listBlock(title, condition[field], field === "urgent" ? "urgent" : ""))),
    el("p", { className: "result-note" }, [el("strong", { text: "About the model result: " }), condition.resultNote]),
    el("div", { className: "card-actions" }, related.map((module) =>
      el("a", { className: "btn btn-ghost", text: `Open ${module.title}`, attrs: { href: `/app/${module.path}` } }))),
  ]);
}

async function loadGuide() {
  const container = $("#conditions");
  try {
    const [guidanceResponse, modulesResponse] = await Promise.all([fetch("/api/guidance"), fetch("/api/modules")]);
    if (!guidanceResponse.ok) throw new Error(guidanceResponse.statusText);
    const guidance = await guidanceResponse.json();
    const { modules } = modulesResponse.ok ? await modulesResponse.json() : { modules: [] };

    $("#disclaimer-text").textContent = guidance.disclaimer;
    $("#uncertain-note").textContent = guidance.uncertainNote;
    $("#next-steps").replaceChildren(...guidance.nextSteps.map((step) => el("li", { text: step })));
    $("#emergency-list").replaceChildren(...guidance.emergency.map((item) => el("li", { text: item })));

    container.replaceChildren(...guidance.conditions.map((condition) => conditionSection(condition, modules)));
    const toc = $("#toc");
    toc.replaceChildren(
      ...guidance.conditions.map((condition) =>
        el("li", {}, [el("a", { text: condition.title, attrs: { href: `#${condition.key}` } })])),
      el("li", {}, [el("a", { text: "Emergency signs", attrs: { href: "#emergency" } })]),
    );
    container.setAttribute("aria-busy", "false");
    if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
  } catch {
    container.replaceChildren(el("p", { className: "empty", text: "The guide could not be loaded. Reload the page, and if you have symptoms, contact a doctor." }));
    container.setAttribute("aria-busy", "false");
  }
}

$("#print").addEventListener("click", () => print());
loadGuide();
