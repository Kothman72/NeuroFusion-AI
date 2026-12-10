"""Retrieval over knowledge/model-guideline.md.

The guideline is split into self-contained chunks (one per disease section, FAQ entry, ...).
Part A (agent rules) is returned whole for the system prompt; Part B (internal model notes)
is never indexed, so it can never be retrieved for a patient.
"""

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

GUIDELINE_FILE = Path(__file__).parent / "knowledge" / "model-guideline.md"

# Parts whose content may be retrieved for patients. A (rules) is injected whole, B and H are excluded.
RETRIEVABLE_PARTS = {"C", "D", "E", "F", "G"}

DISEASE_PATTERNS = {
    "epilepsy": r"epilep|seizure|convuls|blackout|\bfits?\b|\beeg\b|\baura\b|صرع|نوبة|تشنج|epilepsie|anfall|krampf",
    "stroke": (
        r"stroke|\btia\b|mini[- ]stroke|hemorrhag|haemorrhag|ischemi|ischaemi|brain bleed|"
        r"bleeding (in|on) (the |my )?brain|face droop|slurred|سكتة|جلطة|نزيف|schlaganfall|hirnblutung"
    ),
    "alzheimer": r"alzheimer|dementia|memory|forget|cognitive|زهايمر|خرف|ذاكرة|demenz|gedächtnis",
    "tumor": (
        r"tumou?r|glioma|astrocytoma|ependymoma|meningioma|schwannoma|neurocytoma|"
        r"oligodendroglioma|hemangiopericytoma|brain cancer|\bcancer\b|ورم|سرطان|gehirntumor"
    ),
}

# Intent regex -> word expected in the heading of the most useful section.
INTENT_PATTERNS = {
    "symptoms": r"symptom|\bsigns?\b|what does it feel|أعراض|علامات|symptome|anzeichen",
    "detection": r"diagnos|detect|\btests?\b|scan|\bmri\b|\bct\b|\beeg\b|screen|how do (they|doctors) (know|find)|تشخيص|فحص|untersuchung",
    "treatment": r"treat|cure|therapy|medic|drug|surger|operat|manage|علاج|دواء|behandl|therapie",
    "prevention": r"prevent|avoid|(reduce|lower)( my| the)? risk|protect|وقاية|vorbeug",
    "guidance by result": r"result|flag|positive|negative|classif|report says|نتيجة|ergebnis",
    "warnings": r"emergency|warning|urgent|danger|first aid|when (should|to) (i )?(call|see|go)|طوارئ|خطر|notfall",
    "description": r"what is|what are|explain|\btypes?\b|\babout\b|ما هو|ما هي|was ist",
    "risk factors": r"risk factor|\bcauses?\b|\bwhy\b|عوامل|أسباب|ursache",
}

DISEASE_BOOST = 0.3
INTENT_BOOST = 0.5
MIN_SCORE = 0.12
TOP_K = 4


@dataclass(frozen=True)
class Chunk:
    title: str
    topic: str
    text: str


@dataclass(frozen=True)
class Retrieval:
    chunks: tuple[Chunk, ...]
    diseases: tuple[str, ...]


class KnowledgeBase:
    def __init__(self, markdown: str):
        self.rules, self.chunks = _parse(markdown)
        corpus = [f"{c.title} {c.title} {c.text}" for c in self.chunks]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self._matrix = self._vectorizer.fit_transform(corpus)

    def retrieve(
        self,
        query: str,
        previous_user_messages: list[str] | None = None,
        top_k: int = TOP_K,
        hint_diseases: tuple[str, ...] = (),
    ) -> Retrieval:
        previous = previous_user_messages or []
        # Disease named in the question, else in the recent conversation, else the one behind the patient's result.
        diseases = (
            detect_diseases(query)
            or next((d for msg in reversed(previous[-3:]) if (d := detect_diseases(msg))), ())
            or hint_diseases
        )
        intents = detect_intents(query)

        text = query if len(query.split()) > 6 or not previous else f"{previous[-1]} {query}"
        similarity = linear_kernel(self._vectorizer.transform([text]), self._matrix).ravel()

        scored = []
        for index, chunk in enumerate(self.chunks):
            score = float(similarity[index])
            if chunk.topic in diseases:
                score += DISEASE_BOOST
                heading = chunk.title.lower()
                if any(intent in heading for intent in intents):
                    score += INTENT_BOOST
                elif not intents and any(word in heading for word in ("description", "symptoms", "warnings")):
                    score += 0.1
            scored.append((score, index))

        scored.sort(reverse=True)
        picked = [self.chunks[i] for score, i in scored[:top_k] if score >= MIN_SCORE]
        return Retrieval(tuple(picked), tuple(diseases))


def detect_diseases(text: str) -> tuple[str, ...]:
    return tuple(name for name, pattern in DISEASE_PATTERNS.items() if re.search(pattern, text, re.IGNORECASE))


def detect_intents(text: str) -> tuple[str, ...]:
    return tuple(name for name, pattern in INTENT_PATTERNS.items() if re.search(pattern, text, re.IGNORECASE))


def _topic_key(heading: str) -> str:
    lowered = heading.lower()
    for key in ("epilepsy", "stroke", "alzheimer", "tumor"):
        if key in lowered:
            return key
    return "general"


def _parse(markdown: str) -> tuple[str, list[Chunk]]:
    pieces = re.split(r"(?m)^# PART ([A-H]) [^\n]*\n", markdown)
    # re.split yields [preamble, letter, body, letter, body, ...]
    rules = ""
    chunks: list[Chunk] = []
    for letter, body in zip(pieces[1::2], pieces[2::2]):
        body = re.sub(r"\n---\s*$", "", body.strip())
        if letter == "A":
            rules = body
        elif letter == "C":
            for disease_block in re.split(r"(?m)^## ", body)[1:]:
                heading, _, rest = disease_block.partition("\n")
                topic = _topic_key(heading)
                for section in re.split(r"(?m)^### ", rest)[1:]:
                    title = section.partition("\n")[0].strip()
                    chunks.append(Chunk(title=title, topic=topic, text=section.strip()))
        elif letter == "F":
            for entry in re.split(r"(?m)^\*\*Q:", body)[1:]:
                question = entry.partition("**")[0].strip()
                chunks.append(Chunk(title=f"FAQ: {question}", topic="general", text=f"**Q:{entry.strip()}"))
        elif letter in RETRIEVABLE_PARTS:
            title = {"D": "General symptom routing", "E": "Emergency warning signs", "G": "Disclaimer"}[letter]
            chunks.append(Chunk(title=title, topic="general", text=body))
    return rules, chunks


@lru_cache(maxsize=2)
def _load(path: str, mtime_ns: int) -> KnowledgeBase:
    return KnowledgeBase(Path(path).read_text(encoding="utf-8"))


def get_knowledge(path: Path = GUIDELINE_FILE) -> KnowledgeBase:
    # Keyed by modification time so edits to the guideline are picked up without a restart.
    return _load(str(path), path.stat().st_mtime_ns)
