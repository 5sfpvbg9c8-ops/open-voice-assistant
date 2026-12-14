"""Bounded, no-redirect HTTP primitives shared by voice adapters."""
from __future__ import annotations

import ipaddress
import io
import json
import os
import re
import urllib.error
import urllib.request
import uuid
import wave
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence
from urllib.parse import urlsplit

MAX_TIMEOUT_S = 30.0
DEFAULT_TIMEOUT_S = 10.0
MAX_HTTP_BODY_BYTES = 8 * 1024 * 1024
MAX_TEXT_CHARS = 4000


class AdapterError(RuntimeError):
    """Base error for fail-closed adapter failures."""


class UrlPolicyError(AdapterError, ValueError):
    pass


class RedirectRejected(AdapterError):
    pass


class HttpStatusError(AdapterError):
    pass


class BodyLimitError(AdapterError):
    pass


class ProtocolError(AdapterError):
    pass


class AuthConfigurationError(AdapterError):
    pass


class RequestTimeoutError(AdapterError):
    pass


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes
    url: str


class HttpTransport(Protocol):
    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        body: bytes,
        timeout_s: float,
    ) -> HttpResponse: ...


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RedirectRejected("redirects are disabled")


class UrllibTransport:
    """Standard-library transport that never follows redirects."""

    def __init__(self) -> None:
        self._opener = urllib.request.build_opener(
            _NoRedirectHandler(),
            urllib.request.ProxyHandler({}),
        )

    def request(self, method, url, *, headers, body, timeout_s):
        request = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
        try:
            with self._opener.open(request, timeout=timeout_s) as response:
                final_url = response.geturl()
                if final_url != url:
                    raise RedirectRejected("redirects are disabled")
                payload = response.read(MAX_HTTP_BODY_BYTES + 1)
                if len(payload) > MAX_HTTP_BODY_BYTES:
                    raise BodyLimitError("response body exceeds configured limit")
                response_headers = {str(k).lower(): str(v) for k, v in response.headers.items()}
                return HttpResponse(response.status, response_headers, payload, url)
        except RedirectRejected:
            raise
        except urllib.error.HTTPError as exc:
            if 300 <= exc.code < 400:
                raise RedirectRejected("redirects are disabled") from None
            raise HttpStatusError(f"HTTP status {exc.code}") from None
        except TimeoutError as exc:
            raise RequestTimeoutError("HTTP request timed out") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise RequestTimeoutError("HTTP request timed out") from None
            raise AdapterError("HTTP request failed") from None


def validate_timeout(timeout_s: float) -> float:
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
        raise ValueError("timeout must be numeric")
    if timeout_s <= 0 or timeout_s > MAX_TIMEOUT_S:
        raise ValueError("timeout must be in (0, 30]")
    return float(timeout_s)


def validate_endpoint(endpoint: str, *, allow_remote: bool = False) -> str:
    if not isinstance(endpoint, str) or not endpoint or endpoint != endpoint.strip():
        raise UrlPolicyError("endpoint must be an absolute URL")
    if any(ord(char) < 32 or ord(char) == 127 for char in endpoint):
        raise UrlPolicyError("endpoint contains control characters")
    try:
        parts = urlsplit(endpoint)
        hostname = parts.hostname
        port = parts.port
    except ValueError:
        raise UrlPolicyError("malformed endpoint") from None
    if parts.scheme not in {"http", "https"} or not hostname or parts.username or parts.password:
        raise UrlPolicyError("endpoint must use http(s) without credentials")
    if port is not None and not 1 <= port <= 65535:
        raise UrlPolicyError("endpoint port is invalid")
    host = hostname.rstrip(".").lower()
    is_loopback = host == "localhost"
    try:
        is_loopback = is_loopback or ipaddress.ip_address(host).is_loopback
    except ValueError:
        pass
    if not is_loopback:
        if not allow_remote or parts.scheme != "https":
            raise UrlPolicyError("remote endpoints require allow_remote=True and https")
    if parts.fragment:
        raise UrlPolicyError("endpoint fragments are not allowed")
    return endpoint


def auth_headers(api_key_env: str | None) -> dict[str, str]:
    if not api_key_env:
        return {}
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", api_key_env):
        raise AuthConfigurationError("api key environment name is invalid")
    value = os.environ.get(api_key_env)
    if not value:
        raise AuthConfigurationError("configured API key environment variable is missing")
    return {"Authorization": f"Bearer {value}"}


def perform_request(transport: HttpTransport, method: str, endpoint: str, *, headers, body, timeout_s, max_body_bytes):
    response = transport.request(method, endpoint, headers=headers, body=body, timeout_s=timeout_s)
    if not isinstance(response, HttpResponse):
        raise ProtocolError("transport returned an invalid response")
    if response.url and response.url != endpoint:
        raise RedirectRejected("redirects are disabled")
    if len(response.body) > max_body_bytes:
        raise BodyLimitError("response body exceeds configured limit")
    if not 200 <= response.status < 300:
        if 300 <= response.status < 400:
            raise RedirectRejected("redirects are disabled")
        raise HttpStatusError(f"HTTP status {response.status}")
    return response


def parse_json_object(response: HttpResponse) -> dict[str, Any]:
    try:
        value = json.loads(response.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ProtocolError("response is not valid JSON") from None
    if not isinstance(value, dict):
        raise ProtocolError("response JSON must be an object")
    return value


def check_cancel(cancel) -> None:
    if cancel is None:
        return
    checker = getattr(cancel, "raise_if_cancelled", None)
    if callable(checker):
        checker()
    elif callable(getattr(cancel, "cancelled", None)) and cancel.cancelled():
        raise AdapterError("cancelled")


def validate_text(text: str, *, name: str = "text", max_chars: int = MAX_TEXT_CHARS) -> str:
    if not isinstance(text, str) or not text or len(text) > max_chars:
        raise ValueError(f"{name} must be non-empty text within the configured bound")
    return text


def build_multipart(
    *,
    fields: Mapping[str, str],
    file_field: str,
    filename: str,
    content: bytes,
    content_type: str = "audio/wav",
    boundary: str | None = None,
) -> tuple[bytes, str]:
    if not file_field or not filename or any(c in file_field + filename for c in "\r\n"):
        raise ValueError("invalid multipart field or filename")
    boundary = boundary or "----voice-layer-" + uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9'()+_,\-./:=?]{1,70}", boundary):
        raise ValueError("invalid multipart boundary")
    chunks: list[bytes] = []
    for name, value in fields.items():
        if any(c in name + value for c in "\r\n"):
            raise ValueError("invalid multipart field")
        chunks += [
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
            value.encode("utf-8"),
            b"\r\n",
        ]
    chunks += [
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'.encode(),
        f"Content-Type: {content_type}\r\n\r\n".encode(),
        content,
        b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def canonical_format():
    from voice_layer.api import CANONICAL_AUDIO_FORMAT

    return CANONICAL_AUDIO_FORMAT


def pcm_to_wav(pcm: bytes, audio_format, *, max_bytes: int = MAX_HTTP_BODY_BYTES) -> bytes:
    if not isinstance(pcm, (bytes, bytearray)) or len(pcm) > max_bytes:
        raise BodyLimitError("audio input exceeds configured limit")
    if audio_format != canonical_format():
        raise ProtocolError("audio input must use canonical PCM format")
    if len(pcm) % (audio_format.channels * audio_format.sample_width):
        raise ProtocolError("audio input has a partial PCM frame")
    result = io.BytesIO()
    with wave.open(result, "wb") as writer:
        writer.setnchannels(audio_format.channels)
        writer.setsampwidth(audio_format.sample_width)
        writer.setframerate(audio_format.sample_rate)
        writer.writeframes(bytes(pcm))
    return result.getvalue()


@dataclass(frozen=True)
class HttpSTTConfig:
    endpoint: str
    audio_field: str = "audio_file"
    filename: str = "audio.wav"
    timeout_s: float = DEFAULT_TIMEOUT_S
    allow_remote: bool = False
    api_key_env: str | None = None
    max_response_bytes: int = 1 * 1024 * 1024
    max_audio_bytes: int = 8 * 1024 * 1024
    max_text_chars: int = MAX_TEXT_CHARS
    fields: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        validate_endpoint(self.endpoint, allow_remote=self.allow_remote)
        validate_timeout(self.timeout_s)
        if not 1 <= self.max_response_bytes <= MAX_HTTP_BODY_BYTES:
            raise ValueError("invalid STT response body limit")
        if not 1 <= self.max_audio_bytes <= MAX_HTTP_BODY_BYTES:
            raise ValueError("invalid STT audio body limit")
        if not 1 <= self.max_text_chars <= MAX_TEXT_CHARS:
            raise ValueError("invalid STT text limit")


class HttpSTT:
    def __init__(self, config: HttpSTTConfig, *, transport: HttpTransport | None = None) -> None:
        self.config = config
        self.transport = transport or UrllibTransport()

    def transcribe(self, audio: bytes, *, format, cancel, timeout_s: float) -> str:
        check_cancel(cancel)
        timeout_s = min(validate_timeout(timeout_s), self.config.timeout_s)
        wav = pcm_to_wav(audio, format, max_bytes=self.config.max_audio_bytes)
        fields = dict(self.config.fields)
        body, multipart_type = build_multipart(
            fields=fields,
            file_field=self.config.audio_field,
            filename=self.config.filename,
            content=wav,
        )
        headers = {"Content-Type": multipart_type, **auth_headers(self.config.api_key_env)}
        response = perform_request(
            self.transport,
            "POST",
            self.config.endpoint,
            headers=headers,
            body=body,
            timeout_s=timeout_s,
            max_body_bytes=self.config.max_response_bytes,
        )
        value = parse_json_object(response)
        if set(value) - {"text"} or not isinstance(value.get("text"), str):
            raise ProtocolError("STT response protocol is invalid")
        return validate_text(value["text"], name="transcript", max_chars=self.config.max_text_chars)
