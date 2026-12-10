"""Care assistant built into Streamlit itself.

The floating widget needs a second server that the browser can reach. Hosts that expose only the Streamlit
server (Streamlit Community Cloud) cannot offer that, so there the assistant runs inside the Streamlit session:
a floating button in the lower right opens a side drawer with the same guideline-grounded chat.
"""

import logging
import os
import sys
import time
from functools import lru_cache

import streamlit as st
from dotenv import load_dotenv

from neurofusion.assistant_widget import CONTEXT_KEY
from neurofusion.paths import ROOT

LLM_DIR = ROOT / "LLM_Integration"
CHAT_KEY = "nf_native_chat"
STAMPS_KEY = "nf_native_chat_times"

TEMPERATURE = 0.3
MAX_TOKENS = 2048
MAX_SENT = 12
MAX_CHARS = 2000
RATE_LIMIT = 20  # messages per session and minute; protects the shared API quota
RATE_WINDOW = 60.0

WELCOME = (
    "Hello! I'm the **NeuroFusion Care Assistant**. I can explain epilepsy, stroke, Alzheimer's disease and brain "
    "tumors, help you understand a screening result, and tell you what to do next.\n\n"
    "I give general information only, never a diagnosis."
)
DEFAULT_CHIPS = [
    "What are the warning signs of a stroke?",
    "What should I do if someone has a seizure?",
    "Which doctor should I see?",
]
RESULT_CHIPS = ["Explain my latest result", "What should I do next?"]
BUSY_TEXT = "Too many messages in a short time. Please wait a moment and try again."
FOOTER = "General information only. Not a medical diagnosis. In an emergency, call your local emergency number."

# The same rule as the widget stylesheet: one round button fixed to the lower right of every page.
_FAB_CSS = """
<style>
.st-key-nf_assistant_fab { position: fixed; right: 1.5rem; bottom: 1.5rem; z-index: 999990; width: auto; }
.st-key-nf_assistant_fab button {
  width: 3.5rem; height: 3.5rem; min-height: 3.5rem; border-radius: 50%; padding: 0;
  box-shadow: 0 6px 18px rgba(15, 23, 42, 0.28);
}
</style>
"""

log = logging.getLogger("care_assistant.native")


@st.cache_resource
def _backend():
    """Import the assistant pipeline once; it lives in LLM_Integration and imports its siblings by plain name."""
    if str(LLM_DIR) not in sys.path:
        sys.path.append(str(LLM_DIR))
    import assistant
    import guardrails
    from patient_context import parse

    return assistant, guardrails, parse


@lru_cache(maxsize=1)
def _client(token: str):
    from huggingface_hub import InferenceClient

    return InferenceClient(api_key=token)


def _token() -> str | None:
    load_dotenv(LLM_DIR / ".env", override=True)
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:  # Streamlit Community Cloud keeps it in the app's secrets
        return st.secrets.get("HF_TOKEN")
    except Exception:
        return None


def _rate_limited() -> bool:
    now = time.monotonic()
    stamps = [t for t in st.session_state.get(STAMPS_KEY, []) if now - t < RATE_WINDOW]
    limited = len(stamps) >= RATE_LIMIT
    if not limited:
        stamps.append(now)
    st.session_state[STAMPS_KEY] = stamps
    return limited


def _history(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    return [{"role": m["role"], "content": m["content"][:MAX_CHARS]} for m in messages[-MAX_SENT:]]


def _reply(messages: list[dict[str, str]], page: str):
    """Yield the answer for the last message; any failure ends in the neutral doctor-referral text."""
    assistant, guardrails, parse = _backend()
    if _rate_limited():
        yield BUSY_TEXT
        return
    emitted = False
    try:
        token = _token()
        if not token:
            raise RuntimeError("HF_TOKEN is not set")
        context = parse({"page": page, "results": list(st.session_state.get(CONTEXT_KEY, {}).values())})
        for piece in assistant.respond(_client(token), _history(messages), TEMPERATURE, MAX_TOKENS, context):
            emitted = True
            yield piece
    except Exception:
        # Details stay in the server log; the patient only sees the neutral doctor-referral message.
        log.exception("assistant request failed")
        yield ("\n\n" if emitted else "") + guardrails.DOCTOR_FALLBACK


@st.dialog("Care Assistant", position="right", width="medium")
def _chat(page: str) -> None:
    messages: list[dict[str, str]] = st.session_state.setdefault(CHAT_KEY, [])
    has_results = bool(st.session_state.get(CONTEXT_KEY))

    top = st.container(height=420, border=False)
    with top:
        with st.chat_message("assistant"):
            st.markdown(WELCOME)
        for message in messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    prompt = None
    chips = st.empty()
    if not messages:
        with chips.container(horizontal=True):
            for i, label in enumerate((RESULT_CHIPS if has_results else []) + DEFAULT_CHIPS):
                if st.button(label, key=f"nf_native_chip_{i}"):
                    prompt = label
    typed = st.chat_input("Ask about a condition, symptom or result", key="nf_native_input")
    prompt = typed or prompt

    if prompt:
        chips.empty()
        messages.append({"role": "user", "content": prompt})
        with top:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                answer = st.write_stream(_reply(messages, page))
        messages.append({"role": "assistant", "content": answer})

    left, right = st.columns([3, 1], vertical_alignment="center")
    left.caption(FOOTER)
    if messages and right.button("New chat", icon=":material/edit_square:", key="nf_native_new"):
        st.session_state[CHAT_KEY] = []
        st.rerun(scope="fragment")


def mount(page_title: str = "") -> None:
    """Show the floating assistant button. Call it after the page has rendered, like the widget version."""
    st.html(_FAB_CSS)
    with st.container(key="nf_assistant_fab"):
        opened = st.button(
            "", icon=":material/chat:", key="nf_assistant_open", help="Open the care assistant", type="primary"
        )
    if opened:
        _chat(page_title)
