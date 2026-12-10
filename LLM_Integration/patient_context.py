"""Screening context sent by the website widget (the user's latest results and current page).

Everything coming from the browser is untrusted, so it is validated here before it can reach the prompt:
modules come from a fixed list, labels must look like class names, and numbers are clamped.
"""

import re
from dataclasses import dataclass

# module key -> (name shown to the model, disease topic used for retrieval)
MODULES = {
    "epilepsy": ("Epilepsy pattern check (clinical data)", "epilepsy"),
    "stroke_clinical": ("Stroke risk check (clinical data)", "stroke"),
    "stroke_ct": ("Brain CT stroke check", "stroke"),
    "alzheimer": ("Alzheimer's MRI check", "alzheimer"),
    "brain_tumor": ("Brain tumor MRI check", "tumor"),
}

MAX_RESULTS = len(MODULES)
_LABEL = re.compile(r"[A-Za-z0-9 _\-/().,+']{1,60}")
_PAGE = re.compile(r"[\w \-–|:·&/().,']{1,80}")


@dataclass(frozen=True)
class Result:
    module: str
    label: str
    score: float | None
    flagged: bool

    @property
    def topic(self) -> str:
        return MODULES[self.module][1]

    def describe(self) -> str:
        score = f", score {self.score * 100:.0f} %" if self.score is not None else ""
        status = "flagged for follow-up" if self.flagged else "not flagged"
        return f'- {MODULES[self.module][0]}: result "{self.label}"{score}, {status}'


@dataclass(frozen=True)
class PatientContext:
    page: str
    results: tuple[Result, ...]

    @property
    def diseases(self) -> tuple[str, ...]:
        """Disease topics of the results, flagged ones first."""
        ordered = sorted(self.results, key=lambda r: not r.flagged)
        return tuple(dict.fromkeys(r.topic for r in ordered))

    def to_prompt(self) -> str:
        lines = [
            "<patient_context>",
            "The patient is using the NeuroFusion website"
            + (f" (current page: {self.page})." if self.page else "."),
        ]
        if self.results:
            lines += [
                "Results they have just obtained from the screening tools. They are shown on the patient's screen and are "
                "only possible patterns, never diagnoses:",
                *(r.describe() for r in self.results),
                "Use this only to make your answer specific to the patient. When they ask about \"my result\", explain "
                "it with the reference passages and the answer structure of rule A5. Treat a score below about 60 % as "
                "uncertain (rule A6). Never discuss how a score is produced or how reliable the tools are (rule A3).",
            ]
        else:
            lines.append(
                "No screening result is available. Do not assume or invent one; if they ask about their result, invite "
                "them to run the relevant check on the website, or answer in general terms."
            )
        lines.append("</patient_context>")
        return "\n".join(lines)


def parse(raw: object) -> PatientContext | None:
    """Validate the `context` object of a chat request; return None when there is nothing usable."""
    if not isinstance(raw, dict):
        return None
    page = raw.get("page")
    page = page.strip() if isinstance(page, str) and _PAGE.fullmatch(page.strip()) else ""

    results = []
    items = raw.get("results")
    for item in items[:MAX_RESULTS] if isinstance(items, list) else []:
        if not isinstance(item, dict) or item.get("module") not in MODULES:
            continue
        label = item.get("label")
        if not isinstance(label, str) or not _LABEL.fullmatch(label):
            continue
        score = item.get("score")
        score = min(max(float(score), 0.0), 1.0) if isinstance(score, (int, float)) and not isinstance(score, bool) else None
        results.append(Result(item["module"], label, score, item.get("flagged") is True))

    if not page and not results:
        return None
    return PatientContext(page, tuple(results))
