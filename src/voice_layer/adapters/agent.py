"""OpenAI-compatible and in-process Agent adapters."""
from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from .http import (
    DEFAULT_TIMEOUT_S,
    MAX_HTTP_BODY_BYTES,
    MAX_TEXT_CHARS,
    HttpTransport,
    ProtocolError,
    UrllibTransport,
    auth_headers,
    check_cancel,
    parse_json_object,
    perform_request,
    validate_endpoint,
    validate_text,
    validate_timeout,
)


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    """Explicit endpoint/model config; API keys are referenced by env name only."""

    base_url: str | None = None
    model: str = ""
    path: str = "/chat/completions"
    timeout_s: float = DEFAULT_TIMEOUT_S
    allow_remote: bool = False
    api_key_env: str | None = None
    max_response_bytes: int = 1 * 1024 * 1024
    max_text_chars: int = MAX_TEXT_CHARS
    endpoint: str | None = None

    def __post_init__(self) -> None:
        if self.endpoint is not None:
            if self.base_url is not None:
                raise ValueError("configure endpoint or base_url, not both")
            object.__setattr__(self, "base_url", self.endpoint)
            object.__setattr__(self, "path", "")
        if not self.base_url or not self.model:
            raise ValueError("base_url and model are required")
        if self.path and any(c in self.path for c in "?#"):
            raise ValueError("agent path must not contain query or fragment")
        validate_endpoint(self.url, allow_remote=self.allow_remote)
        validate_timeout(self.timeout_s)
        if not 1 <= self.max_response_bytes <= MAX_HTTP_BODY_BYTES:
            raise ValueError("invalid agent response body limit")
        if not 1 <= self.max_text_chars <= MAX_TEXT_CHARS:
            raise ValueError("invalid agent text limit")

    @property
    def url(self) -> str:
        assert self.base_url is not None
        if not self.path:
            return self.base_url
        return self.base_url.rstrip("/") + "/" + self.path.lstrip("/")


class OpenAICompatibleAgent:
    def __init__(self, config: OpenAICompatibleConfig, *, transport: HttpTransport | None = None) -> None:
        self.config = config
        self.transport = transport or UrllibTransport()

    def complete(self, text: str, *, history: Sequence, cancel) -> str:
        check_cancel(cancel)
        text = validate_text(text, name="input", max_chars=self.config.max_text_chars)
        messages = []
        for message in history:
            role = getattr(message, "role", None)
            content = getattr(message, "content", None)
            if role not in {"user", "assistant"} or not isinstance(content, str):
                raise ProtocolError("history contains an invalid message")
            messages.append({"role": role, "content": validate_text(content, name="history message", max_chars=self.config.max_text_chars)})
        messages.append({"role": "user", "content": text})
        payload = json.dumps({"model": self.config.model, "messages": messages}, separators=(",", ":")).encode()
        headers = {"Content-Type": "application/json", **auth_headers(self.config.api_key_env)}
        response = perform_request(
            self.transport,
            "POST",
            self.config.url,
            headers=headers,
            body=payload,
            timeout_s=self.config.timeout_s,
            max_body_bytes=self.config.max_response_bytes,
        )
        value = parse_json_object(response)
        choices = value.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProtocolError("agent response has no choices")
        first = choices[0]
        if not isinstance(first, dict) or not isinstance(first.get("message"), dict):
            raise ProtocolError("agent response message is invalid")
        message = first["message"]
        if "tool_calls" in message or "function_call" in message or not isinstance(message.get("content"), str):
            raise ProtocolError("tool/function output is not accepted")
        result = validate_text(message["content"], name="reply", max_chars=self.config.max_text_chars)
        check_cancel(cancel)
        return result


class CallbackAgent:
    """Synchronous in-process callback with bounded plain-text output."""

    def __init__(self, callback: Callable[[str, Sequence], str], *, max_text_chars: int = MAX_TEXT_CHARS) -> None:
        if not callable(callback):
            raise TypeError("callback must be callable")
        if not 1 <= max_text_chars <= MAX_TEXT_CHARS:
            raise ValueError("invalid callback text limit")
        self.callback = callback
        self.max_text_chars = max_text_chars

    def _invoke(self, text: str, history: Sequence):
        try:
            signature = inspect.signature(self.callback)
        except (TypeError, ValueError):
            return self.callback(text, history)
        parameters = list(signature.parameters.values())
        if any(parameter.kind is parameter.VAR_POSITIONAL for parameter in parameters):
            return self.callback(text, history)
        positional = [
            parameter
            for parameter in parameters
            if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(positional) >= 2:
            return self.callback(text, history)
        if any(parameter.name == "history" and parameter.kind is parameter.KEYWORD_ONLY for parameter in parameters):
            return self.callback(text, history=history)
        return self.callback(text)

    def complete(self, text: str, *, history: Sequence, cancel) -> str:
        check_cancel(cancel)
        text = validate_text(text, name="input", max_chars=self.max_text_chars)
        result = self._invoke(text, history)
        if not isinstance(result, str):
            raise ProtocolError("callback must return plain text")
        result = validate_text(result, name="reply", max_chars=self.max_text_chars)
        check_cancel(cancel)
        return result
