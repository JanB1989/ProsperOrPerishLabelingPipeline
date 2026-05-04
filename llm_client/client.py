"""Minimal OpenAI-compatible chat-completions client (stdlib HTTP)."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .config import LabelingModelConfig


class LlmHttpError(RuntimeError):
    """Non-success HTTP status or unreadable response from the LLM endpoint."""

    def __init__(self, message: str, *, status: int | None = None, body: str | None = None):
        super().__init__(message)
        self.status = status
        self.body = body


@dataclass(frozen=True)
class LlmChatResult:
    content: str
    response_time_s: float
    reasoning: str | None
    raw_response: str
    request_payload_extras: dict[str, Any]


def _parse_reasoning_from_message_obj(msg: dict[str, Any]) -> str | None:
    for k in ("reasoning", "reasoning_content", "reasoningContent"):
        v = msg.get(k) if isinstance(msg, dict) else None
        if v is not None and str(v).strip():
            return str(v)
    return None


def _strip_block_tags(
    text: str, tag: str
) -> tuple[str, str | None]:  # (new_content, extracted_or_none)
    # Optional XML-style or common vendor tags, e.g. <think> ... for local models
    open_ = f"<{tag}>"
    close_ = f"</{tag}>"
    if open_ in text and close_ in text:
        before, rest = text.split(open_, 1)
        body, after = rest.split(close_, 1)
        return before.strip() + "\n" + after.strip(), body.strip()
    return text, None


def _extract_reasoning_from_text(content: str) -> tuple[str, str | None]:
    t, a = _strip_block_tags(content, "think")
    c2, b = _strip_block_tags(t, "redacted_thinking")
    if a is not None and b is not None and a + b:
        return c2, a + "\n\n" + b
    if a is not None:
        return c2, a
    if b is not None:
        return c2, b
    m = re.search(
        r"<reasoning\w*>(.*?)</reasoning\w*>",
        content,
        re.DOTALL | re.IGNORECASE,
    )
    if m:
        inner = m.group(1).strip()
        return re.sub(
            r"<reasoning\w*>.*?</reasoning\w*>",
            "",
            content,
            count=1,
            flags=re.DOTALL | re.IGNORECASE,
        ).strip(), inner
    return content, None


def _chat_completions_url(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def complete_chat(
    config: LabelingModelConfig,
    messages: list[dict[str, str]],
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
    timeout_s: float = 120.0,
) -> str:
    """
    POST chat completions; return the assistant message ``content`` string.

    ``messages`` items should look like ``{"role": "user", "content": "..."}``.
    """
    return complete_chat_with_metadata(
        config,
        messages,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout_s=timeout_s,
    ).content


def _chat_payload(
    config: LabelingModelConfig,
    messages: list[dict[str, str]],
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Return (body, request_extras) for logging; chat_template_kwargs is common
    for Qwen-style *thinking* models on LM Studio / vLLM.
    """
    payload: dict[str, Any] = {
        "model": config.model_name,
        "messages": messages,
        "temperature": float(config.temperature if temperature is None else temperature),
        "max_tokens": int(config.max_tokens if max_tokens is None else max_tokens),
    }
    extras: dict[str, Any] = {}
    if config.thinking_mode:
        payload["chat_template_kwargs"] = {"enable_thinking": True}
        extras["chat_template_kwargs"] = {"enable_thinking": True}
    return payload, extras


def complete_chat_with_metadata(
    config: LabelingModelConfig,
    messages: list[dict[str, str]],
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
    timeout_s: float = 120.0,
) -> LlmChatResult:
    """
    Like :func:`complete_chat` but returns timing, optional reasoning, and the raw
    response body. If the server embeds *thinking* in ``message.content`` (tags),
    that block is removed from ``content`` and merged into ``reasoning`` when
    no dedicated reasoning field is present.
    """
    url = _chat_completions_url(config.model_url)
    payload, extra_log = _chat_payload(
        config, messages, max_tokens=max_tokens, temperature=temperature
    )
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.api_key}",
        },
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            status = getattr(resp, "status", 200)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace") if e.fp else ""
        raise LlmHttpError(
            f"LLM HTTP {e.code}: {e.reason}",
            status=e.code,
            body=body,
        ) from e
    except urllib.error.URLError as e:
        raise LlmHttpError(f"LLM request failed: {e.reason!r}") from e
    response_time_s = time.perf_counter() - t0

    if status >= 400:
        raise LlmHttpError(f"LLM HTTP {status}", status=status, body=raw)

    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as e:
        raise LlmHttpError("LLM response is not JSON", body=raw) from e

    choices = decoded.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LlmHttpError("LLM response missing choices", body=raw)
    c0 = choices[0] if isinstance(choices[0], dict) else None
    msg = c0.get("message") if isinstance(c0, dict) else None
    content: str | None = None
    if isinstance(msg, dict):
        content = msg.get("content")
        if content is None:
            content = msg.get("text")
    if content is None and isinstance(c0, dict):
        content = c0.get("text")
    if content is None:
        content = ""
    s = str(content)
    rsn = _parse_reasoning_from_message_obj(msg) if isinstance(msg, dict) else None
    if rsn is None:
        s, from_tags = _extract_reasoning_from_text(s)
        rsn = from_tags
    return LlmChatResult(
        content=s,
        response_time_s=response_time_s,
        reasoning=rsn,
        raw_response=raw,
        request_payload_extras=extra_log,
    )
