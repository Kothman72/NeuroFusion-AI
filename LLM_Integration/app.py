import logging
import os
import subprocess
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

import assistant
from guardrails import DOCTOR_FALLBACK

SUGGESTIONS = {
    ":red[:material/emergency:] Stroke warning signs": "What are the warning signs of a stroke?",
    ":blue[:material/psychology:] What does my MRI result mean?": "My Alzheimer's MRI analysis shows a possible pattern. What does that mean and what should I do next?",
    ":green[:material/bolt:] Seizure first aid": "What should I do if someone is having a seizure?",
    ":violet[:material/stethoscope:] Which doctor to see?": "I have been having frequent headaches and memory problems. Which doctor should I see?",
}
DISCLAIMER = (
    "This assistant gives general information only. It is not a medical diagnosis and does not replace a doctor. "
    "In an emergency, call your local emergency number."
)

BASE_DIR = Path(__file__).parent
ASSETS = BASE_DIR / "assets"
CSS_FILE = ASSETS / "chat.min.css"

load_dotenv(BASE_DIR / ".env", override=True)
log = logging.getLogger("care_assistant")

st.set_page_config(page_title="NeuroFusion Care Assistant", page_icon=":material/health_and_safety:")


def load_styles() -> None:
    # The CSS bundle is produced by build_styles.js (Node.js); build it on first run.
    if not CSS_FILE.exists():
        try:
            subprocess.run(["node", str(BASE_DIR / "build_styles.js")], check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError):
            return
    st.html(CSS_FILE)


@st.cache_resource
def get_client(api_key: str) -> InferenceClient:
    return InferenceClient(api_key=api_key)


def clear_chat() -> None:
    st.session_state.messages = []


load_styles()

token = os.environ.get("HF_TOKEN")
if not token:
    st.error("The assistant is not available right now. Please try again later or consult a qualified doctor.")
    log.error("HF_TOKEN is not set")
    st.stop()

history: list[dict[str, str]] = st.session_state.setdefault("messages", [])

with st.container(horizontal=True, key="toolbar"):
    with st.popover("Settings", icon=":material/tune:"):
        temperature = st.slider("Creativity", 0.0, 1.0, 0.3, 0.1, key="temperature", help="Lower is more consistent.")
        max_tokens = st.slider("Max answer length", 512, 4096, 2048, 256, key="max_tokens")
    st.button("New chat", icon=":material/edit_square:", on_click=clear_chat, key="new_chat")

prompt = st.chat_input("Ask about a condition, a symptom or your result", submit_mode="disable")

if not history:
    start_screen = st.empty()
    with start_screen.container():
        st.html((ASSETS / "hero.html").read_text(encoding="utf-8"))
        with st.container(key="suggestions"):
            picked = st.pills(
                "Try asking",
                list(SUGGESTIONS),
                label_visibility="collapsed",
                wrap=True,
                key="suggestion_pick",
            )
    if picked:
        prompt = SUGGESTIONS[picked]
    if prompt:
        start_screen.empty()

for msg in history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt:
    history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(
                assistant.respond(get_client(token), history, temperature, max_tokens), cursor=":primary[▍]"
            )
        except Exception:
            # Details stay in the server log; patients only see a neutral message.
            log.exception("assistant request failed")
            history.pop()
            st.error(DOCTOR_FALLBACK)
        else:
            history.append({"role": "assistant", "content": reply})

st.caption(DISCLAIMER)
