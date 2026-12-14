from __future__ import annotations

import io
import json
import subprocess
import wave
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import urlsplit

import pytest

from voice_layer.api import AudioFormat, CANONICAL_AUDIO_FORMAT, CancelToken
from voice_layer.adapters.agent import (
    CallbackAgent,
    OpenAICompatibleAgent,
    OpenAICompatibleConfig,
)
from voice_layer.adapters.http import (
    HttpResponse,
    ProtocolError,
    RequestTimeoutError,
    UrlPolicyError,
    build_multipart,
    validate_endpoint,
)
from voice_layer.adapters.tts import (
    HttpTTS,
    HttpTTSConfig,
    LocalCommandTTS,
    LocalCommandTTSConfig,
    wav_to_canonical,
)
from voice_layer.adapters.http import HttpSTT, HttpSTTConfig


@dataclass
class FakeTransport:
    response: HttpResponse
    last: dict | None = None

    def request(self, method, url, *, headers, body, timeout_s):
        self.last = {
            "method": method,
            "url": url,
            "headers": dict(headers),
            "body": body,
            "timeout_s": timeout_s,
        }
        return self.response


def response_json(value, status=200, headers=None):
    return HttpResponse(
        status=status,
        headers=headers or {"content-type": "application/json"},
        body=json.dumps(value).encode(),
        url="",
    )


def wav_bytes(*, rate=8000, channels=2, sampwidth=2, frames=None):
    frames = frames or [(1000, -1000), (2000, -2000), (3000, -3000)]
    raw = io.BytesIO()
    with wave.open(raw, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(sampwidth)
        writer.setframerate(rate)
        if sampwidth == 2:
            payload = b"".join(int(v).to_bytes(2, "little", signed=True) for pair in frames for v in pair)
        else:
            payload = bytes(frames)
        writer.writeframes(payload)
    return raw.getvalue()


def espeak_pipe_wav_bytes():
    raw = io.BytesIO()
    with wave.open(raw, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(22050)
        writer.writeframes(b"\x00\x01" * 100)
    data = bytearray(raw.getvalue())
    data[4:8] = (0x7FFFF024).to_bytes(4, "little")
    data[40:44] = (0x7FFFF000).to_bytes(4, "little")
    return bytes(data)


def test_local_espeak_stdout_sentinel_lengths_are_repaired_only_for_local_command():
    sentinel = espeak_pipe_wav_bytes()
    tts = LocalCommandTTS(
        LocalCommandTTSConfig(command="espeak-ng"),
        command_runner=lambda argv, **kwargs: sentinel,
    )
    segment = tts.synthesize("The capital of France is Paris.", cancel=CancelToken())
    assert segment.format == CANONICAL_AUDIO_FORMAT
    assert segment.pcm

    with pytest.raises(ProtocolError):
        wav_to_canonical(sentinel)


def test_urllib_transport_disables_environment_proxies():
    from urllib.request import ProxyHandler
    from voice_layer.adapters.http import UrllibTransport

    transport = UrllibTransport()
    proxy_handlers = [handler for handler in transport._opener.handlers if isinstance(handler, ProxyHandler)]
    assert not proxy_handlers


def test_url_policy_allows_loopback_and_requires_https_remote():
    assert validate_endpoint("http://127.0.0.1:1234/v1")
    with pytest.raises(UrlPolicyError):
        validate_endpoint("https://example.invalid/v1")
    assert validate_endpoint("https://example.invalid/v1", allow_remote=True)
    with pytest.raises(UrlPolicyError):
        validate_endpoint("http://example.invalid/v1", allow_remote=True)


def test_url_policy_rejects_credentials_and_control_characters():
    with pytest.raises(UrlPolicyError):
        validate_endpoint("http://user:pass@127.0.0.1:9/stt")
    with pytest.raises(UrlPolicyError):
        validate_endpoint("http://127.0.0.1:9/stt\nX-Injected: yes")


def test_multipart_stt_has_boundary_and_canonical_wav():
    transport = FakeTransport(response_json({"text": "hello"}))
    adapter = HttpSTT(
        HttpSTTConfig(endpoint="http://127.0.0.1:9/transcribe", audio_field="audio"),
        transport=transport,
    )
    result = adapter.transcribe(b"\x00\x00" * 4, format=CANONICAL_AUDIO_FORMAT, cancel=CancelToken(), timeout_s=2)
    assert result == "hello"
    request = transport.last
    assert request is not None
    content_type = request["headers"]["Content-Type"]
    boundary = content_type.split("boundary=", 1)[1]
    assert boundary.encode() in request["body"]
    assert b'name="audio"' in request["body"]
    assert b"RIFF" in request["body"]


def test_env_key_is_read_at_request_time_without_error_leak(monkeypatch):
    monkeypatch.setenv("TEST_ADAPTER_KEY", "synthetic-secret")
    transport = FakeTransport(response_json({"text": "ok"}))
    adapter = HttpSTT(
        HttpSTTConfig(endpoint="http://127.0.0.1:9/stt", api_key_env="TEST_ADAPTER_KEY"),
        transport=transport,
    )
    adapter.transcribe(b"\x00\x00", format=CANONICAL_AUDIO_FORMAT, cancel=CancelToken(), timeout_s=1)
    assert transport.last["headers"]["Authorization"] == "Bearer synthetic-secret"
    assert "synthetic-secret" not in repr(adapter)


def test_openai_agent_sends_bounded_messages_and_rejects_tools(monkeypatch):
    transport = FakeTransport(response_json({"choices": [{"message": {"content": "reply"}}]}))
    agent = OpenAICompatibleAgent(
        OpenAICompatibleConfig(endpoint="http://127.0.0.1:9/chat/completions", model="fake-model"),
        transport=transport,
    )
    assert agent.complete("question", history=[], cancel=CancelToken()) == "reply"
    payload = json.loads(transport.last["body"])
    assert payload == {"model": "fake-model", "messages": [{"role": "user", "content": "question"}]}

    transport.response = response_json({"choices": [{"message": {"tool_calls": []}}]})
    with pytest.raises(Exception, match="tool|protocol"):
        agent.complete("question", history=[], cancel=CancelToken())


def test_callback_agent_is_in_process_and_bounded():
    agent = CallbackAgent(lambda text, history: "echo:" + text)
    assert agent.complete("hi", history=[], cancel=CancelToken()) == "echo:hi"
    one_arg_agent = CallbackAgent(lambda text: "one:" + text)
    assert one_arg_agent.complete("hi", history=[], cancel=CancelToken()) == "one:hi"
    with pytest.raises(ValueError):
        CallbackAgent(lambda text, history: "x" * 5001).complete("hi", history=[], cancel=CancelToken())


def test_wav_conversion_stereo_noncanonical_to_canonical():
    segment = wav_to_canonical(wav_bytes(rate=8000, channels=2))
    assert segment.format == CANONICAL_AUDIO_FORMAT
    assert len(segment.pcm) > 0
    assert segment.duration_s == pytest.approx(len(segment.pcm) / 32000)


def test_http_tts_requires_wav_and_converts_response():
    transport = FakeTransport(response=HttpResponse(200, {"content-type": "audio/wav"}, wav_bytes(), "http://127.0.0.1:9/v1/audio/speech"))
    tts = HttpTTS(
        HttpTTSConfig(endpoint="http://127.0.0.1:9/v1/audio/speech", model="fake", voice="neutral"),
        transport=transport,
    )
    segment = tts.synthesize("say this", cancel=CancelToken())
    payload = json.loads(transport.last["body"])
    assert payload["input"] == "say this"
    assert payload["model"] == "fake"
    assert payload["voice"] == "neutral"
    assert payload["response_format"] == "wav"
    assert segment.format == CANONICAL_AUDIO_FORMAT


def test_http_tts_body_cap_and_redirect_are_rejected():
    too_large = HttpResponse(200, {}, b"x" * 17, "http://127.0.0.1:9/speech")
    tts = HttpTTS(
        HttpTTSConfig(endpoint="http://127.0.0.1:9/speech", model="m", voice="v", max_response_bytes=16),
        transport=FakeTransport(too_large),
    )
    with pytest.raises(Exception, match="body"):
        tts.synthesize("x", cancel=CancelToken())

    redirect = HttpResponse(302, {"location": "http://127.0.0.1/elsewhere"}, b"", "http://127.0.0.1:9/speech")
    tts = HttpTTS(
        HttpTTSConfig(endpoint="http://127.0.0.1:9/speech", model="m", voice="v"),
        transport=FakeTransport(redirect),
    )
    with pytest.raises(Exception, match="status|redirect"):
        tts.synthesize("x", cancel=CancelToken())


@pytest.mark.parametrize(
    "config_kwargs",
    [
        {"stdout_args": ("--help",)},
        {"stdout_args": ()},
        {"extra_args": ("-w", "private.wav")},
        {"extra_args": ("-wprivate.wav",)},
        {"extra_args": ("-o", "private.aiff")},
        {"extra_args": ("--output=private.aiff",)},
        {"extra_args": ("--device=default",)},
        {"extra_args": ("--playback",)},
        {"command": "say", "extra_args": ("-o", "private.aiff")},
    ],
)
def test_local_tts_rejects_non_stdout_or_side_effect_options(config_kwargs):
    with pytest.raises(ValueError):
        LocalCommandTTSConfig(**config_kwargs)


@pytest.mark.parametrize(
    "config_kwargs",
    [
        {"command": "say"},
        {"command": "arbitrary-binary"},
        {"command": "./espeak"},
        {"command": "/usr/bin/espeak"},
        {"extra_args": ("--unknown-option",)},
        {"extra_args": ("-v",)},
        {"extra_args": ("-v", "fr")},
        {"extra_args": ("-v", "en-US")},
        {"extra_args": ("-v=en",)},
        {"extra_args": ("--voice", "en")},
    ],
)
def test_local_tts_config_rejects_untrusted_commands_and_unknown_options(config_kwargs):
    with pytest.raises(ValueError):
        LocalCommandTTSConfig(**config_kwargs)


def test_local_tts_config_allows_only_validated_voice_options():
    assert LocalCommandTTSConfig(command="espeak", extra_args=("-v", "en"))
    assert LocalCommandTTSConfig(command="espeak-ng", extra_args=("-v", "cmn"))


def test_local_tts_runner_rejects_untrusted_commands_and_unknown_options(monkeypatch):
    called = False

    def fake_popen(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("Popen must not receive untrusted local TTS argv")

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    from voice_layer.adapters.tts import _default_command_runner

    for argv in (
        ["arbitrary-binary", "--stdout", "--", "hello"],
        ["/usr/bin/espeak", "--stdout", "--", "hello"],
        ["espeak", "--stdout", "--unknown-option", "--", "hello"],
        ["espeak", "-v", "fr", "--stdout", "--", "hello"],
    ):
        with pytest.raises(ValueError):
            _default_command_runner(argv, text="hello", timeout_s=2, max_output_bytes=100000)
    assert not called


def test_local_tts_text_cannot_become_an_option(monkeypatch):
    calls = {}

    def runner(argv, *, text, timeout_s, max_output_bytes):
        calls.update(argv=tuple(argv), text=text)
        return wav_bytes(rate=8000, channels=2)

    text = "--unknown-option -v fr --stdout"
    tts = LocalCommandTTS(
        LocalCommandTTSConfig(command="espeak", extra_args=("-v", "en")),
        command_runner=runner,
    )
    tts.synthesize(text, cancel=CancelToken())
    assert calls["argv"][-2:] == ("--", text)
    assert calls["argv"][1:-2] == ("-v", "en", "--stdout")


def test_local_tts_requests_stdout_only_and_never_device(monkeypatch):
    calls = {}

    def runner(argv, *, text, timeout_s, max_output_bytes):
        calls.update(argv=tuple(argv), text=text, timeout_s=timeout_s, max_output_bytes=max_output_bytes)
        return wav_bytes(rate=8000, channels=2)

    tts = LocalCommandTTS(
        LocalCommandTTSConfig(command="espeak", timeout_s=3), command_runner=runner
    )
    segment = tts.synthesize("buffer me", cancel=CancelToken())
    assert segment.format == CANONICAL_AUDIO_FORMAT
    assert "--stdout" in calls["argv"]
    assert not any(flag in calls["argv"] for flag in ("--device", "-d", "--play", "-o"))
    assert calls["text"] == "buffer me"


def test_default_command_runner_uses_bounded_popen_and_shell_false(monkeypatch):
    observed = {}

    class FakeProcess:
        def __init__(self):
            self.stdout = io.BytesIO(wav_bytes())

        def wait(self, timeout=None):
            observed["wait_timeout"] = timeout
            return 0

        def kill(self):
            observed["killed"] = True

    def fake_popen(argv, **kwargs):
        observed.update(argv=argv, kwargs=kwargs)
        process = FakeProcess()
        original_read = process.stdout.read

        def bounded_read(size=-1):
            observed.setdefault("read_sizes", []).append(size)
            return original_read(size)

        process.stdout.read = bounded_read
        return process

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    from voice_layer.adapters.tts import _default_command_runner

    output = _default_command_runner(["espeak", "--stdout", "--", "hi"], text="hi", timeout_s=2, max_output_bytes=100000)
    assert output
    assert observed["kwargs"]["shell"] is False
    assert observed["kwargs"]["stdout"] is subprocess.PIPE
    assert observed["kwargs"]["stdin"] is subprocess.DEVNULL
    assert max(observed["read_sizes"]) <= 100001


def test_default_command_runner_rejects_non_stdout_argv(monkeypatch):
    called = False

    def fake_popen(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("Popen must not receive file-output argv")

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    from voice_layer.adapters.tts import _default_command_runner

    with pytest.raises(ValueError):
        _default_command_runner(
            ["espeak", "-w", "private.wav", "--", "hello"],
            text="hello",
            timeout_s=2,
            max_output_bytes=100000,
        )
    assert not called


def test_stt_timeout_and_text_bounds_are_explicit():
    with pytest.raises(ValueError):
        HttpSTTConfig(endpoint="http://127.0.0.1:1/stt", timeout_s=31)
    transport = FakeTransport(response_json({"text": "x" * 20}))
    adapter = HttpSTT(
        HttpSTTConfig(endpoint="http://127.0.0.1:1/stt", max_text_chars=10), transport=transport
    )
    with pytest.raises(Exception, match="text"):
        adapter.transcribe(b"\x00\x00", format=CANONICAL_AUDIO_FORMAT, cancel=CancelToken(), timeout_s=1)


def test_stt_request_budget_clamps_follow_up_timeout_and_propagates_timeout():
    class BoundaryTransport:
        def __init__(self):
            self.calls = []
            self.fail = False

        def request(self, method, url, *, headers, body, timeout_s):
            self.calls.append({"method": method, "url": url, "timeout_s": timeout_s})
            if self.fail:
                raise RequestTimeoutError("synthetic timeout")
            return response_json({"text": "boundary success"})

    transport = BoundaryTransport()
    adapter = HttpSTT(
        HttpSTTConfig(endpoint="http://127.0.0.1:1/stt", timeout_s=5.0),
        transport=transport,
    )

    assert adapter.transcribe(
        b"\x00\x00", format=CANONICAL_AUDIO_FORMAT, cancel=CancelToken(), timeout_s=5.0
    ) == "boundary success"
    transport.fail = True
    with pytest.raises(RequestTimeoutError, match="timeout"):
        adapter.transcribe(
            b"\x00\x00", format=CANONICAL_AUDIO_FORMAT, cancel=CancelToken(), timeout_s=8.0
        )
    with pytest.raises(ValueError, match="timeout"):
        adapter.transcribe(
            b"\x00\x00", format=CANONICAL_AUDIO_FORMAT, cancel=CancelToken(), timeout_s=0.0
        )

    assert [call["timeout_s"] for call in transport.calls] == [5.0, 5.0]


def test_loopback_http_stt_agent_tts_roundtrip():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            if self.path == "/stt":
                payload = {"text": "loopback transcript"}
                content_type = "application/json"
            elif self.path == "/chat/completions":
                payload = {"choices": [{"message": {"content": "loopback reply"}}]}
                content_type = "application/json"
            elif self.path == "/v1/audio/speech":
                request = json.loads(body)
                assert request["response_format"] == "wav"
                payload = wav_bytes(rate=8000, channels=2)
                content_type = "audio/wav"
            else:
                self.send_response(404)
                self.end_headers()
                return
            encoded = json.dumps(payload).encode() if isinstance(payload, dict) else payload
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *_args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        stt = HttpSTT(HttpSTTConfig(endpoint=base + "/stt"))
        agent = OpenAICompatibleAgent(OpenAICompatibleConfig(endpoint=base + "/chat/completions", model="m"))
        tts = HttpTTS(HttpTTSConfig(endpoint=base + "/v1/audio/speech", model="m", voice="v"))
        token = CancelToken()
        assert stt.transcribe(b"\x00\x00", format=CANONICAL_AUDIO_FORMAT, cancel=token, timeout_s=2) == "loopback transcript"
        assert agent.complete("loopback transcript", history=[], cancel=token) == "loopback reply"
        assert tts.synthesize("loopback reply", cancel=token).format == CANONICAL_AUDIO_FORMAT
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
