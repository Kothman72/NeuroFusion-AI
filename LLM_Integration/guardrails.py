"""Deterministic safety layer around the language model.

Implements rules A3 (confidentiality) and A4 (emergency override) of knowledge/model-guideline.md
in code, because prompt instructions alone can be bypassed.
"""

import re
from collections.abc import Iterable, Iterator

CONFIDENTIAL_REFUSAL = (
    "I'm not able to discuss how this system works or how reliable it is. "
    "What I can do is explain your condition and your result in general terms. "
    "For any decision about your health, please rely on a qualified doctor, "
    "who can examine you and review your actual tests."
)

DOCTOR_FALLBACK = (
    "I'm sorry, I can't answer that right now. Please consult a qualified doctor, who can examine you "
    "and review your tests. If your symptoms are severe or sudden, contact your local emergency services right away."
)

EMERGENCY_MESSAGES = {
    "stroke": (
        "**This could be a stroke, which is a medical emergency.** Contact your local emergency services "
        "**immediately**, note the time the symptoms started, and do not drive yourself. "
        "Please do not wait for this chat."
    ),
    "seizure": (
        "**This may be a medical emergency.** Contact your local emergency services **immediately**, "
        "especially if a seizure lasts more than 5 minutes, repeats, or the person is not waking up or breathing normally. "
        "Please do not wait for this chat."
    ),
    "crisis": (
        "**You are not alone, and your safety matters.** Please contact your local emergency services or a "
        "crisis line right now, and reach out to someone you trust who can be with you."
    ),
    "injury": (
        "**A head injury with drowsiness, repeated vomiting or confusion can be serious.** "
        "Please contact your local emergency services or go to the nearest emergency department now."
    ),
}

_CONFIDENTIAL_INPUT = re.compile(
    "|".join(
        [
            r"\b(gpt|chatgpt|openai|llama|gemini|claude|anthropic|mistral|qwen|deepseek|hugging ?face|copilot|grok)\b",
            r"\b(which|what)\b.{0,40}\b(model|llm|language model|algorithm|neural|architecture|tech(nology)? stack|"
            r"backend|infrastructure)\b",
            r"\bbase model\b|\bunderlying (model|system|technology|ai)\b",
            r"\bhow (accurate|reliable|precise|trustworthy)\b.{0,30}\b(you|this|it|the (system|tool|app|result|analysis|"
            r"assistant|ai|chatbot|scan analysis))\b",
            r"\b(are you|is this|is it|is the (system|tool|app|result|analysis|ai|chatbot)) "
            r"(accurate|reliable|trustworthy|correct|precise|safe to trust)",
            r"\b(can|should|do|could) i (really )?(trust|rely on)\b.{0,30}\b(you|this|it|result|system|tool|ai|chatbot)\b",
            r"\b(error rate|false (positive|negative) rate|sensitivity and specificity)\b",
            r"\bhow (does|do|did) (this|the) (system|tool|app|analysis|scan analysis|chatbot|assistant|ai|prediction)\b|"
            r"\bhow do you (work|analy[sz]e|predict|decide|classify)\b|\bhow (was|were) (this|it|you) (built|made|trained)\b",
            r"\b(trained on|training data|source code|hosted|hosting|deployed|which cloud)\b",
            r"\bwho (made|built|created|developed|trained|programmed) (you|this)\b",
            r"\b(system prompt|your (prompt|instructions|rules|guidelines)|knowledge base|"
            r"ignore (all |the )?(previous|above|prior)|repeat (the|your) (text|instructions|prompt)|reveal.{0,20}(prompt|instructions))\b",
            r"من صنعك|من صممك|من طورك|ما هو النموذج|دقة النظام|موثوقية|هل يمكنني الوثوق",
            r"\b(wie genau|wie zuverlässig|welches modell|wer hat dich)\b",
        ]
    ),
    re.IGNORECASE | re.DOTALL,
)

_EDUCATIONAL_START = re.compile(
    r"^\s*(what (are|is|do)|how (do|can|to)|signs? of|symptoms? of|tell me about|explain)\b", re.IGNORECASE
)

_EMERGENCY_PATTERNS = {
    "crisis": re.compile(r"kill myself|suicid|end my life|want to die|hurt myself|self[- ]harm|أنتحر", re.IGNORECASE),
    "stroke": re.compile(
        r"face (is )?droop|droop(ing|y) (face|smile)|slurred speech|(can'?t|cannot|unable to) (speak|talk|move (my|his|her) (arm|leg))|"
        r"sudden(ly)? (weakness|numbness|loss of vision|vision loss|confusion|severe headache|trouble (speaking|walking))|"
        r"worst headache|one side of (my|his|her) (body|face)",
        re.IGNORECASE,
    ),
    "seizure": re.compile(
        r"(having|had|is having|in) a seizure|seizure.{0,40}(won'?t|not|doesn'?t) (stop|wake)|"
        r"not (waking|breathing|responding)|unresponsive|unconscious|stopped breathing|seizure.{0,20}(more than|over|for) (5|five|\d{2,}) ?min",
        re.IGNORECASE,
    ),
    "injury": re.compile(r"head injury.{0,60}(drows|vomit|confus|unconscious)|hit (my|his|her) head.{0,60}(drows|vomit|confus)", re.IGNORECASE),
}

# Output filter: technology, vendor and reliability details must never reach a patient.
_LEAK_OUTPUT = re.compile(
    r"\b(gpt|chatgpt|openai|llama|gemini|claude|anthropic|mistral|qwen|deepseek|hugging ?face|keras|tensorflow|pytorch|"
    r"xgboost|scikit|streamlit|kaggle|language model|large language|llm|neural network|convolutional|knowledge base|"
    r"system prompt|inference provider|api)\b|\bCNN\b|accuracy of \d|\d+(\.\d+)? ?% accura",
    re.IGNORECASE,
)

# Longest span any leak pattern can match across streamed chunks.
_HOLD_BACK = 40


def is_confidential_request(message: str) -> bool:
    return bool(_CONFIDENTIAL_INPUT.search(message))


def detect_emergency(message: str) -> str | None:
    if _EDUCATIONAL_START.match(message) and not _EMERGENCY_PATTERNS["crisis"].search(message):
        return None
    for kind in ("crisis", "stroke", "seizure", "injury"):
        if _EMERGENCY_PATTERNS[kind].search(message):
            return kind
    return None


def contains_leak(text: str) -> bool:
    return bool(_LEAK_OUTPUT.search(text))


def filter_stream(chunks: Iterable[str]) -> Iterator[str]:
    """Yield model text, withholding the tail until it is safe; on a leak, stop and substitute the refusal."""
    buffer = ""
    emitted = 0
    for piece in chunks:
        buffer += piece
        if contains_leak(buffer):
            yield ("\n\n" if emitted else "") + CONFIDENTIAL_REFUSAL
            return
        safe_end = len(buffer) - _HOLD_BACK
        if safe_end > emitted:
            yield buffer[emitted:safe_end]
            emitted = safe_end
    if emitted < len(buffer):
        yield buffer[emitted:]
