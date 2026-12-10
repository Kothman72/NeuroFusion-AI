"""Floating care assistant for the Streamlit application.

`mount()` injects the widget script into every page and hands it the user's latest screening results, so the
assistant can explain them. `remember()` records a result for that purpose. Where only Streamlit is reachable
(Streamlit Community Cloud) `mount()` shows the built-in version from `assistant_native` instead.
"""

import atexit
import json
import os
import subprocess
import sys
import time
import urllib.request

import streamlit as st

from neurofusion.paths import ROOT
from neurofusion.results import Prediction

SERVICE = ROOT / "LLM_Integration" / "service.py"
PORT = int(os.environ.get("NF_ASSISTANT_PORT", "8600"))
CONTEXT_KEY = "nf_assistant_results"


def remember(prediction: Prediction) -> None:
    """Record a result so the assistant can talk about it (latest result per module)."""
    st.session_state.setdefault(CONTEXT_KEY, {})[prediction.module] = {
        "module": prediction.module,
        "label": prediction.label,
        "score": round(prediction.score, 4),
        "flagged": prediction.flagged,
    }


def _healthy() -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=0.6) as response:
            return response.status == 200
    except OSError:
        return False


@st.cache_resource
def _ensure_service() -> None:
    """Start the chat service when the app runs on its own (the Node portal starts it otherwise)."""
    if _healthy() or not SERVICE.is_file():
        return
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    process = subprocess.Popen(
        [sys.executable, str(SERVICE)],
        cwd=SERVICE.parent,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )
    atexit.register(process.terminate)
    for _ in range(40):  # the page asks for widget.js right away, so wait until the service is listening
        if process.poll() is not None or _healthy():
            break
        time.sleep(0.25)


def native_mode() -> bool:
    """True when the assistant must run inside Streamlit because no second server is reachable.

    That is the case on Streamlit Community Cloud (the app lives under /mount/). NF_ASSISTANT_MODE=native or
    =widget overrides the detection.
    """
    mode = os.environ.get("NF_ASSISTANT_MODE", "").lower()
    if mode in ("native", "widget"):
        return mode == "native"
    return os.environ.get("NF_PORTAL") != "1" and ROOT.as_posix().startswith("/mount/")


def mount(page_title: str = "") -> None:
    """Add the assistant to the current page. Call it after the page has rendered so fresh results are included."""
    if native_mode():
        from neurofusion import assistant_native

        assistant_native.mount(page_title)
        return
    portal = os.environ.get("NF_PORTAL") == "1"
    if not portal:
        _ensure_service()
    config = {
        "src": "/assistant/widget.js" if portal else f"http://127.0.0.1:{PORT}/widget.js",
        # Used when Streamlit is opened directly instead of through the portal, where /assistant does not exist.
        "fallback": f"http://127.0.0.1:{PORT}/widget.js" if portal else "",
        "context": {"page": page_title, "results": list(st.session_state.get(CONTEXT_KEY, {}).values())},
    }
    # "</" must not appear inside the inline script.
    payload = json.dumps(config).replace("</", "<\\/")
    st.html(
        f"""<script>
(function () {{
  var cfg = {payload};
  window.__nfAssistantContext = cfg.context;
  if (window.NeuroFusionAssistant) {{ window.NeuroFusionAssistant.setContext(cfg.context); return; }}
  if (document.getElementById("nf-assistant-script")) return;
  function load(src, next) {{
    var s = document.createElement("script");
    s.id = "nf-assistant-script";
    s.src = src;
    s.async = true;
    s.onerror = function () {{
      s.remove();  // lets the next rerun try again
      if (next) load(next, "");
    }};
    document.head.appendChild(s);
  }}
  load(cfg.src, cfg.fallback);
}})();
</script>""",
        unsafe_allow_javascript=True,
    )
