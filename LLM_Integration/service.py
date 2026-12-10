"""HTTP service behind the floating care-assistant widget shown on every NeuroFusion page.

Run:  python LLM_Integration/service.py     (listens on 127.0.0.1:8600, override with NF_ASSISTANT_PORT)

    POST /chat       {"messages": [{"role", "content"}], "context": {...}}  ->  streamed plain-text reply
    GET  /widget.js  the self-contained widget (script + styles)
    GET  /health
"""

import json
import logging
import os
import time
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

import assistant
import guardrails
from patient_context import parse as parse_context

BASE_DIR = Path(__file__).parent
WIDGET_DIR = BASE_DIR / "widget"

HOST = "127.0.0.1"
PORT = int(os.environ.get("NF_ASSISTANT_PORT", "8600"))
TEMPERATURE = 0.3
MAX_TOKENS = 2048

MAX_MESSAGES = 20
MAX_CHARS = 2000
RATE_LIMIT = 20  # chat requests per client and minute; protects the shared API quota
RATE_WINDOW = 60.0

log = logging.getLogger("care_assistant.service")
_requests: dict[str, deque[float]] = defaultdict(deque)


@lru_cache(maxsize=1)
def _client(token: str) -> InferenceClient:
    return InferenceClient(api_key=token)


def _rate_limited(key: str) -> bool:
    now = time.monotonic()
    window = _requests[key]
    while window and now - window[0] > RATE_WINDOW:
        window.popleft()
    if len(window) >= RATE_LIMIT:
        return True
    window.append(now)
    return False


def _clean_history(raw: object) -> list[dict[str, str]] | None:
    if not isinstance(raw, list):
        return None
    history = []
    for item in raw[-MAX_MESSAGES:]:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            return None
        content = item.get("content")
        if not isinstance(content, str):
            return None
        history.append({"role": item["role"], "content": content.strip()[:MAX_CHARS]})
    if not history or history[-1]["role"] != "user" or not history[-1]["content"]:
        return None
    return history


def _stream(history, context):
    emitted = False
    try:
        load_dotenv(BASE_DIR / ".env", override=True)
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN is not set")
        for piece in assistant.respond(_client(token), history, TEMPERATURE, MAX_TOKENS, context):
            emitted = True
            yield piece
    except Exception:
        # Details stay in the server log; the patient only sees the neutral doctor-referral message.
        log.exception("assistant request failed")
        yield ("\n\n" if emitted else "") + guardrails.DOCTOR_FALLBACK


async def chat(request: Request) -> Response:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if _rate_limited(forwarded or (request.client.host if request.client else "unknown")):
        return JSONResponse({"error": "Too many requests. Please wait a moment."}, status_code=429)
    try:
        payload = await request.json()
    except ValueError:
        payload = None
    history = _clean_history(payload.get("messages") if isinstance(payload, dict) else None)
    log.info("chat request origin=%s valid=%s", request.headers.get("origin") or request.headers.get("referer") or "-", history is not None)
    if history is None:
        return JSONResponse({"error": "Invalid request."}, status_code=400)
    context = parse_context(payload.get("context"))
    return StreamingResponse(
        _stream(history, context),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


async def widget(request: Request) -> Response:
    # Styles are inlined so the widget is one file that any page can include with a script tag.
    script = (WIDGET_DIR / "assistant-widget.js").read_text(encoding="utf-8")
    css = (WIDGET_DIR / "assistant-widget.css").read_text(encoding="utf-8")
    body = script.replace('"__NF_CSS__"', json.dumps(css))
    return Response(body, media_type="text/javascript; charset=utf-8", headers={"Cache-Control": "no-cache"})


async def health(request: Request) -> Response:
    return JSONResponse({"status": "ok"})


app = Starlette(
    routes=[Route("/chat", chat, methods=["POST"]), Route("/widget.js", widget), Route("/health", health)],
    middleware=[
        # Needed only when a page on another local port (standalone Streamlit) embeds the widget.
        Middleware(
            CORSMiddleware,
            allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )
    ],
)

if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
