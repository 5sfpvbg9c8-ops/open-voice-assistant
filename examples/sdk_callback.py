"""Injectable SDK example with offline and local-service modes.

Build/install first:
    uv build --wheel --offline
    python -m pip install --no-index dist/voice_layer-0.1.0-py3-none-any.whl

Offline synthetic file example (the explicit file input is ``file``):
    python examples/sdk_callback.py --offline --input file \
        --audio-file synthetic.wav --no-playback

To connect to local services, pass loopback URLs and a model. The STT URL
must return {"text": ...}; the agent URL is OpenAI-compatible. Local TTS
runs the configured command with --stdout and keeps playback disabled:
    python examples/sdk_callback.py --input file --audio-file synthetic.wav \
        --stt-url http://127.0.0.1:8000/stt \
        --agent-url http://127.0.0.1:8001/v1/chat/completions \
        --model local-model --tts-command espeak-ng --no-playback
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import wave
import io

from voice_layer.adapters.agent import CallbackAgent, OpenAICompatibleAgent, OpenAICompatibleConfig
from voice_layer.adapters.http import HttpSTT, HttpSTTConfig
from voice_layer.adapters.tts import LocalCommandTTS, LocalCommandTTSConfig, wav_to_canonical
from voice_layer.api import AudioSegment, CANONICAL_AUDIO_FORMAT, CancelToken
from voice_layer.core import ConversationCore


class FinishedPlayback:
    def done(self):
        return True

    def wait(self, timeout_s=None):
        return True

    def stop(self):
        return None


class NoPlayback:
    def start(self, chunks, *, format, cancel):
        if format != CANONICAL_AUDIO_FORMAT:
            raise ValueError("expected canonical audio")
        return FinishedPlayback()


class MemoryTTS:
    def synthesize(self, text, *, cancel):
        cancel.raise_if_cancelled()
        pcm = b"\x00\x01" * 80
        return AudioSegment(pcm, CANONICAL_AUDIO_FORMAT, len(pcm) / 32000)


class OfflineSTT:
    def transcribe(self, audio, *, format, cancel, timeout_s):
        cancel.raise_if_cancelled()
        if format != CANONICAL_AUDIO_FORMAT or not audio:
            raise ValueError("offline STT expects canonical audio")
        return "synthetic file question"


def synthetic_wav() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(8000)
        writer.writeframes(b"\xe8\x03\x18\xfc" * 8)
    return output.getvalue()


def read_audio(path: str) -> AudioSegment:
    data = Path(path).read_bytes()
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("audio file exceeds 8 MiB")
    return wav_to_canonical(data)


def build_core(args: argparse.Namespace) -> ConversationCore:
    if args.offline:
        return ConversationCore(
            agent=CallbackAgent(lambda text, history: "Callback reply: " + text),
            tts=MemoryTTS(),
            playback=NoPlayback(),
            stt=OfflineSTT(),
        )
    if not args.stt_url or not args.agent_url:
        raise SystemExit("local mode requires --stt-url and --agent-url")
    return ConversationCore(
        agent=OpenAICompatibleAgent(OpenAICompatibleConfig(endpoint=args.agent_url, model=args.model)),
        tts=LocalCommandTTS(LocalCommandTTSConfig(command=args.tts_command)),
        playback=NoPlayback(),
        stt=HttpSTT(HttpSTTConfig(endpoint=args.stt_url)),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="use synthetic callback/STT/TTS")
    parser.add_argument("--input", choices=("text", "file"), default="text")
    parser.add_argument("--text", default="synthetic callback question")
    parser.add_argument("--audio-file")
    parser.add_argument("--stt-url", help="explicit local STT URL")
    parser.add_argument("--agent-url", help="explicit local OpenAI-compatible agent URL")
    parser.add_argument("--model", default="local-model")
    parser.add_argument("--tts-command", default="espeak-ng", help="local stdout TTS command")
    parser.add_argument("--no-playback", action="store_true", required=True)
    args = parser.parse_args(argv)

    core = build_core(args)
    if args.input == "file":
        if not args.audio_file:
            parser.error("--input file requires --audio-file")
        segment = read_audio(args.audio_file)
        result = core.process_audio(segment)
        input_name = "file"
    else:
        result = core.process_text(args.text)
        input_name = "text"
    print(json.dumps({"input": input_name, "result": asdict(result), "audio": asdict(CANONICAL_AUDIO_FORMAT)}, sort_keys=True))
    return 0 if result.accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
