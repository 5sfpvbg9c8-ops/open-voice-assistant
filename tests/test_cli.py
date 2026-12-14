from __future__ import annotations

import io
import json
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from voice_layer.adapters.agent import OpenAICompatibleAgent, OpenAICompatibleConfig
from voice_layer.api import AudioSegment, CANONICAL_AUDIO_FORMAT
from voice_layer.core import ConversationCore
from voice_layer.cli import main


def _read_json(capsys):
    return json.loads(capsys.readouterr().out)


def test_cli_selftest_is_offline_loopback(capsys):
    assert main(["selftest"]) == 0
    payload = _read_json(capsys)
    assert payload["ok"]
    assert payload["external_urls"] == 0
    assert payload["loopback_requests"] == ["/stt", "/chat/completions", "/v1/audio/speech"]


def test_cli_text_and_mock_mic_emit_machine_readable_results(capsys):
    assert main(["run", "--text", "synthetic", "--offline", "--no-playback"]) == 0
    assert _read_json(capsys)["result"]["accepted"]
    assert main(["run", "--mic", "--no-playback"]) == 0
    assert _read_json(capsys)["input"] == "mock-mic"


def test_cli_audio_file_is_decoded_to_canonical(tmp_path, capsys):
    raw = io.BytesIO()
    with wave.open(raw, "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(8000)
        writer.writeframes(b"\xe8\x03\x18\xfc" * 8)
    path = tmp_path / "synthetic.wav"
    path.write_bytes(raw.getvalue())
    assert main(["run", "--audio", str(path), "--offline", "--no-playback"]) == 0
    payload = _read_json(capsys)
    assert payload["audio_format"] == {"sample_rate": 16000, "channels": 1, "sample_width": 2}
    assert payload["result"]["accepted"]


def test_cli_doctor_does_not_need_network_or_credentials(capsys):
    assert main(["doctor", "--json"]) == 0
    payload = _read_json(capsys)
    assert payload["network"] == "not used"
    assert payload["credentials"] == "not read"


def test_loopback_agent_messages_send_current_text_once_on_repeated_turns():
    messages = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length))
            messages.append(request["messages"])
            response = json.dumps({"choices": [{"message": {"content": "loopback reply"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *_args):
            return

    class TTS:
        def synthesize(self, text, *, cancel):
            return AudioSegment(b"\x00\x01", CANONICAL_AUDIO_FORMAT, 1 / 32000)

    class Playback:
        def start(self, chunks, *, format, cancel):
            return type("Finished", (), {"done": lambda self: True, "wait": lambda self, timeout_s=None: True, "stop": lambda self: None})()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/chat/completions"
        core = ConversationCore(
            agent=OpenAICompatibleAgent(OpenAICompatibleConfig(endpoint=endpoint, model="synthetic")),
            tts=TTS(),
            playback=Playback(),
        )
        assert core.process_text("same").accepted
        assert core.process_text("same").accepted
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert messages == [
        [{"role": "user", "content": "same"}],
        [
            {"role": "user", "content": "same"},
            {"role": "assistant", "content": "loopback reply"},
            {"role": "user", "content": "same"},
        ],
    ]
