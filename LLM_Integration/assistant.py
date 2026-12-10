"""Answer pipeline: guardrails -> retrieval -> prompt -> model stream -> output filter."""

import logging
from collections.abc import Iterator

from huggingface_hub import InferenceClient

import guardrails
import prompts
from patient_context import PatientContext
from retrieval import get_knowledge

MODEL = "openai/gpt-oss-120b"

log = logging.getLogger(__name__)


def _stream_model(client: InferenceClient, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> Iterator[str]:
    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def respond(
    client: InferenceClient,
    history: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    context: PatientContext | None = None,
) -> Iterator[str]:
    """Yield the assistant's reply for the last user message in `history`.

    `context` carries the patient's current page and latest screening results when the chat runs inside the website.
    """
    question = history[-1]["content"]

    # Rule A3: never reach the model for questions about reliability, models or infrastructure.
    if guardrails.is_confidential_request(question):
        yield guardrails.CONFIDENTIAL_REFUSAL
        return

    emergency = guardrails.detect_emergency(question)
    if emergency:
        yield guardrails.EMERGENCY_MESSAGES[emergency] + "\n\n"

    knowledge = get_knowledge()
    previous = [m["content"] for m in history[:-1] if m["role"] == "user"]
    found = knowledge.retrieve(question, previous, hint_diseases=context.diseases if context else ())
    log.info("retrieved %d chunks (diseases=%s): %s", len(found.chunks), found.diseases, [c.title for c in found.chunks])

    messages = prompts.build_messages(
        knowledge.rules,
        guardrails.CONFIDENTIAL_REFUSAL,
        found.chunks,
        history,
        emergency,
        context.to_prompt() if context else None,
    )
    yield from guardrails.filter_stream(_stream_model(client, messages, temperature, max_tokens))
