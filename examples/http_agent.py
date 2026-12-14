"""Credential-free loopback HTTP STT -> agent -> TTS example.

Install from a built wheel first:
    python -m pip install --no-index dist/voice_layer-0.1.0-py3-none-any.whl
"""
from __future__ import annotations

import io
import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
import wave

from voice_layer.adapters.agent import OpenAICompatibleAgent, OpenAICompatibleConfig
from voice_layer.adapters.http import HttpSTT, HttpSTTConfig
from voice_layer.adapters.tts import HttpTTS, HttpTTSConfig
from voice_layer.api import AudioSegment, CANONICAL_AUDIO_FORMAT
from voice_layer.core import ConversationCore


def wav_bytes():
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(8000)
        writer.writeframes(b"\xe8\x03\x18\xfc" * 8)
    return output.getvalue()


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        if self.path == "/stt":
            payload, content_type = {"text": "synthetic loopback question"}, "application/json"
        elif self.path == "/chat/completions":
            payload, content_type = {"choices": [{"message": {"content": "synthetic loopback reply"}}]}, "application/json"
        elif self.path == "/v1/audio/speech":
            assert json.loads(body)["response_format"] == "wav"
            payload, content_type = wav_bytes(), "audio/wav"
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


class NoPlayback:
    def start(self, chunks, *, format, cancel):
        assert format == CANONICAL_AUDIO_FORMAT
        return type("Finished", (), {"done": lambda self: True, "wait": lambda self, timeout_s=None: True, "stop": lambda self: None})()


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
thread = Thread(target=server.serve_forever, daemon=True)
thread.start()
try:
    base = f"http://127.0.0.1:{server.server_port}"
    core = ConversationCore(
        agent=OpenAICompatibleAgent(OpenAICompatibleConfig(endpoint=base + "/chat/completions", model="synthetic")),
        tts=HttpTTS(HttpTTSConfig(endpoint=base + "/v1/audio/speech", model="synthetic", voice="neutral")),
        stt=HttpSTT(HttpSTTConfig(endpoint=base + "/stt")),
        playback=NoPlayback(),
    )
    segment = AudioSegment(b"\x00\x01" * 160, CANONICAL_AUDIO_FORMAT, 0.01)
    print(json.dumps({"result": asdict(core.process_audio(segment)), "external_urls": 0}, sort_keys=True))
finally:
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)
