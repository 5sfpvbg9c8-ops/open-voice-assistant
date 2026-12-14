"""Offline-first command line boundary for the portable voice layer."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import shutil
from pathlib import Path
import struct
import sys
from threading import Thread
import wave

from .adapters.agent import CallbackAgent, OpenAICompatibleAgent, OpenAICompatibleConfig
from .adapters.http import HttpSTT, HttpSTTConfig
from .adapters.tts import HttpTTS, HttpTTSConfig, wav_to_canonical
from .api import AudioSegment, CANONICAL_AUDIO_FORMAT, CancelToken
from .core import ConversationCore

MAX_FILE_BYTES = 8 * 1024 * 1024


class _DoneHandle:
    def done(self) -> bool:
        return True

    def wait(self, timeout_s=None) -> bool:
        return True

    def stop(self) -> None:
        return None


class _NoPlayback:
    def start(self, chunks, *, format, cancel):
        if format != CANONICAL_AUDIO_FORMAT:
            raise ValueError("offline playback requires canonical audio")
        for chunk in chunks:
            if not isinstance(chunk, bytes):
                raise ValueError("playback chunk must be bytes")
        return _DoneHandle()


class _OfflineSTT:
    def __init__(self, text: str = "Synthetic audio question") -> None:
        self.text = text

    def transcribe(self, audio, *, format, cancel, timeout_s):
        cancel.raise_if_cancelled()
        if format != CANONICAL_AUDIO_FORMAT or not audio:
            raise ValueError("offline STT expects canonical non-empty PCM")
        return self.text


class _OfflineTTS:
    def synthesize(self, text: str, *, cancel):
        cancel.raise_if_cancelled()
        size = max(2, min(3200, len(text.encode("utf-8")) * 4))
        size -= size % 2
        return AudioSegment(b"\x00\x01" * (size // 2), CANONICAL_AUDIO_FORMAT, size / 32000)


def _offline_core(*, stt=None, agent=None, tts=None) -> ConversationCore:
    callback = agent or CallbackAgent(lambda text, history: "Offline reply: " + text)
    return ConversationCore(
        agent=callback,
        tts=tts or _OfflineTTS(),
        playback=_NoPlayback(),
        stt=stt,
    )


def _read_bounded(path_text: str) -> bytes:
    path = Path(path_text)
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError("audio file exceeds 8 MiB")
        with path.open("rb") as stream:
            data = stream.read(MAX_FILE_BYTES + 1)
    except OSError as exc:
        raise ValueError("audio file cannot be read") from exc
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("audio file exceeds 8 MiB")
    return data


def _synthetic_audio() -> AudioSegment:
    pcm = b"\x00\x01" * 160
    return AudioSegment(pcm, CANONICAL_AUDIO_FORMAT, len(pcm) / 32000)


def _result_payload(result, *, input_kind: str, segment: AudioSegment | None = None) -> dict:
    payload = {"ok": bool(result.accepted), "input": input_kind, "result": asdict(result)}
    if segment is not None:
        payload["audio_format"] = asdict(segment.format)
        payload["audio_bytes"] = len(segment.pcm)
    return payload


def _run_command(args: argparse.Namespace) -> int:
    if not args.no_playback:
        raise ValueError("offline run requires --no-playback")
    if args.audio and args.text is not None or args.audio and args.mic or args.text is not None and args.mic:
        raise ValueError("choose exactly one of --text, --audio, or --mic")
    if args.text is None and args.audio is None and not args.mic:
        raise ValueError("one of --text, --audio, or --mic is required")
    if args.audio is not None or args.text is not None:
        if not args.offline:
            raise ValueError("text and audio paths require --offline")
    if args.text is not None:
        core = _offline_core()
        payload = _result_payload(core.process_text(args.text), input_kind="text")
    elif args.audio is not None:
        segment = wav_to_canonical(_read_bounded(args.audio), max_bytes=MAX_FILE_BYTES)
        core = _offline_core(stt=_OfflineSTT())
        payload = _result_payload(core.process_audio(segment), input_kind="audio", segment=segment)
    else:
        segment = _synthetic_audio()
        core = _offline_core(stt=_OfflineSTT("Mock microphone question"))
        payload = _result_payload(core.process_audio(segment), input_kind="mock-mic", segment=segment)
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True))
    return 0 if payload["ok"] else 1


def _loopback_wav() -> bytes:
    raw = io.BytesIO()
    with wave.open(raw, "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(8000)
        writer.writeframes(b"\xe8\x03\x18\xfc" * 8)
    return raw.getvalue()


def _run_selftest() -> int:
    requests: list[str] = []
    wav = _loopback_wav()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            requests.append(self.path)
            if self.path == "/stt":
                response = json.dumps({"text": "loopback synthetic question"}).encode()
                content_type = "application/json"
            elif self.path == "/chat/completions":
                response = json.dumps({"choices": [{"message": {"content": "loopback synthetic reply"}}]}).encode()
                content_type = "application/json"
            elif self.path == "/v1/audio/speech":
                request = json.loads(body)
                if request.get("response_format") != "wav":
                    self.send_response(400)
                    self.end_headers()
                    return
                response = wav
                content_type = "audio/wav"
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *_args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        stt = HttpSTT(HttpSTTConfig(endpoint=base + "/stt"))
        agent = OpenAICompatibleAgent(OpenAICompatibleConfig(endpoint=base + "/chat/completions", model="synthetic"))
        tts = HttpTTS(HttpTTSConfig(endpoint=base + "/v1/audio/speech", model="synthetic", voice="neutral"))
        core = ConversationCore(agent=agent, tts=tts, playback=_NoPlayback(), stt=stt)
        result = core.process_audio(_synthetic_audio())
        callback = CallbackAgent(lambda text, history: "callback:" + text)
        callback_result = callback.complete("synthetic", history=[], cancel=CancelToken())
        if not result.accepted or callback_result != "callback:synthetic":
            raise RuntimeError("offline selftest assertion failed")
        payload = {
            "ok": True,
            "loopback_requests": requests,
            "external_urls": 0,
            "canonical_format": asdict(CANONICAL_AUDIO_FORMAT),
            "result": asdict(result),
            "callback": callback_result,
        }
        print(json.dumps(payload, ensure_ascii=True, sort_keys=True))
        return 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _run_doctor() -> int:
    payload = {
        "ok": True,
        "python": {"major": sys.version_info.major, "minor": sys.version_info.minor},
        "optional_audio": bool(importlib.util.find_spec("sounddevice")),
        "commands": {name: bool(shutil.which(name)) for name in ("espeak", "espeak-ng")},
        "network": "not used",
        "credentials": "not read",
    }
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voice-layer")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("selftest", help="run deterministic offline checks")
    doctor = subparsers.add_parser("doctor", help="report local capabilities without network")
    doctor.add_argument("--json", action="store_true", help="emit JSON")
    run = subparsers.add_parser("run", help="run a text, file, or mock-microphone turn")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--audio")
    source.add_argument("--mic", action="store_true")
    run.add_argument("--offline", action="store_true")
    run.add_argument("--no-playback", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "selftest":
            return _run_selftest()
        if args.command == "doctor":
            return _run_doctor()
        return _run_command(args)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=True, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
