"""Bounded local stdout and HTTP WAV Text-to-Speech adapters."""
from __future__ import annotations

import io
import json
import os
import queue
import struct
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from typing import Callable, Sequence

from .http import (
    DEFAULT_TIMEOUT_S,
    MAX_HTTP_BODY_BYTES,
    MAX_TEXT_CHARS,
    HttpTransport,
    ProtocolError,
    UrllibTransport,
    auth_headers,
    check_cancel,
    perform_request,
    validate_endpoint,
    validate_text,
    validate_timeout,
)


class TTSProcessError(RuntimeError):
    pass


def _audio_segment(pcm: bytes):
    from voice_layer.api import AudioSegment, CANONICAL_AUDIO_FORMAT

    return AudioSegment(
        pcm=bytes(pcm),
        format=CANONICAL_AUDIO_FORMAT,
        duration_s=len(pcm) / (CANONICAL_AUDIO_FORMAT.sample_rate * CANONICAL_AUDIO_FORMAT.channels * CANONICAL_AUDIO_FORMAT.sample_width),
    )


def _decode_sample(raw: bytes, offset: int, width: int) -> int:
    if width == 1:
        return (raw[offset] - 128) * 256
    value = int.from_bytes(raw[offset : offset + width], "little", signed=False)
    bits = width * 8
    if value & (1 << (bits - 1)):
        value -= 1 << bits
    if width == 2:
        return value
    if width == 3:
        return value // 256
    return value // 65536


def wav_to_canonical(data: bytes, *, max_bytes: int = MAX_HTTP_BODY_BYTES):
    """Decode bounded uncompressed PCM WAV and deterministically nearest-resample."""
    if not isinstance(data, (bytes, bytearray)) or len(data) > max_bytes:
        raise ValueError("WAV body exceeds configured limit")
    try:
        stream = io.BytesIO(bytes(data))
        with wave.open(stream, "rb") as reader:
            if reader.getcomptype() != "NONE":
                raise ProtocolError("compressed WAV is not accepted")
            channels = reader.getnchannels()
            width = reader.getsampwidth()
            rate = reader.getframerate()
            frames = reader.getnframes()
            if channels < 1 or channels > 2 or width not in {1, 2, 3, 4} or not 8000 <= rate <= 48000:
                raise ProtocolError("WAV format is outside configured bounds")
            frame_bytes = channels * width
            raw = reader.readframes(frames)
    except (wave.Error, EOFError):
        raise ProtocolError("invalid RIFF/WAVE PCM") from None
    if len(raw) != frames * channels * width:
        raise ProtocolError("truncated WAV frames")
    if not raw:
        raise ProtocolError("WAV contains no audio")
    target_frames = max(1, (frames * 16000 + rate - 1) // rate)
    output = bytearray()
    for target_index in range(target_frames):
        source_index = min(frames - 1, (target_index * rate) // 16000)
        offset = source_index * frame_bytes
        samples = [_decode_sample(raw, offset + channel * width, width) for channel in range(channels)]
        mixed = max(-32768, min(32767, sum(samples) // channels))
        output.extend(int(mixed).to_bytes(2, "little", signed=True))
    if len(output) > max_bytes:
        raise ValueError("canonical audio exceeds configured limit")
    return _audio_segment(bytes(output))


_ESPEAK_RIFF_SIZE_SENTINEL = 0x7FFFF024
_ESPEAK_DATA_SIZE_SENTINEL = 0x7FFFF000
_ALLOWED_LOCAL_TTS_COMMANDS = frozenset({"espeak", "espeak-ng"})
_ALLOWED_LOCAL_TTS_VOICES = frozenset({"en", "cmn"})


def _repair_espeak_stdout_wav(data: bytes, *, command: str, stdout_args: Sequence[str]) -> bytes:
    """Repair only espeak pipe placeholders, leaving generic WAV strict."""
    if os.path.basename(command).lower() not in {"espeak", "espeak-ng"} or "--stdout" not in stdout_args:
        return data
    if not isinstance(data, (bytes, bytearray)):
        return data
    raw = bytes(data)
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return raw
    if struct.unpack_from("<I", raw, 4)[0] != _ESPEAK_RIFF_SIZE_SENTINEL:
        return raw
    if struct.unpack_from("<I", raw, 40)[0] != _ESPEAK_DATA_SIZE_SENTINEL:
        return raw
    if raw[12:16] != b"fmt " or struct.unpack_from("<I", raw, 16)[0] != 16 or raw[36:40] != b"data":
        return raw
    audio_format, channels, _rate, _byte_rate, block_align, bits = struct.unpack_from("<HHIIHH", raw, 20)
    if audio_format != 1 or channels not in {1, 2} or bits not in {8, 16, 24, 32}:
        return raw
    expected_block_align = channels * (bits // 8)
    if block_align != expected_block_align or len(raw) <= 44 or (len(raw) - 44) % block_align:
        return raw
    repaired = bytearray(raw)
    struct.pack_into("<I", repaired, 4, len(raw) - 8)
    struct.pack_into("<I", repaired, 40, len(raw) - 44)
    return bytes(repaired)


@dataclass(frozen=True)
class HttpTTSConfig:
    endpoint: str
    model: str
    voice: str
    timeout_s: float = DEFAULT_TIMEOUT_S
    allow_remote: bool = False
    api_key_env: str | None = None
    max_response_bytes: int = MAX_HTTP_BODY_BYTES
    max_text_chars: int = MAX_TEXT_CHARS

    def __post_init__(self) -> None:
        validate_endpoint(self.endpoint, allow_remote=self.allow_remote)
        validate_timeout(self.timeout_s)
        if not self.model or not self.voice:
            raise ValueError("model and voice are required")
        if not 1 <= self.max_response_bytes <= MAX_HTTP_BODY_BYTES:
            raise ValueError("invalid TTS response body limit")
        if not 1 <= self.max_text_chars <= MAX_TEXT_CHARS:
            raise ValueError("invalid TTS text limit")


class HttpTTS:
    def __init__(self, config: HttpTTSConfig, *, transport: HttpTransport | None = None) -> None:
        self.config = config
        self.transport = transport or UrllibTransport()

    def synthesize(self, text: str, *, cancel):
        check_cancel(cancel)
        text = validate_text(text, name="input", max_chars=self.config.max_text_chars)
        payload = json.dumps(
            {
                "input": text,
                "model": self.config.model,
                "voice": self.config.voice,
                "response_format": "wav",
            },
            separators=(",", ":"),
        ).encode()
        response = perform_request(
            self.transport,
            "POST",
            self.config.endpoint,
            headers={"Content-Type": "application/json", **auth_headers(self.config.api_key_env)},
            body=payload,
            timeout_s=self.config.timeout_s,
            max_body_bytes=self.config.max_response_bytes,
        )
        check_cancel(cancel)
        return wav_to_canonical(response.body, max_bytes=self.config.max_response_bytes)


def _validate_local_tts_command(command: str) -> None:
    if command not in _ALLOWED_LOCAL_TTS_COMMANDS:
        raise ValueError("local TTS command is not allowlisted")


def _validate_local_tts_options(options: Sequence[str]) -> None:
    """Allow only stdout and explicitly validated voice options."""
    if not options or options.count("--stdout") != 1:
        raise ValueError("local TTS argv must contain exactly one --stdout")
    if any(not isinstance(option, str) or not option or "\x00" in option for option in options):
        raise ValueError("local TTS arguments must be non-empty strings")
    if "--" in options:
        raise ValueError("argument terminator must be appended by the adapter")
    index = 0
    while index < len(options):
        option = options[index]
        if option == "--stdout":
            index += 1
            continue
        if option == "-v":
            if index + 1 >= len(options) or options[index + 1] not in _ALLOWED_LOCAL_TTS_VOICES:
                raise ValueError("local TTS voice is not allowlisted")
            index += 2
            continue
        raise ValueError("local TTS option is not allowlisted")


@dataclass(frozen=True)
class LocalCommandTTSConfig:
    command: str = "espeak"
    stdout_args: tuple[str, ...] = ("--stdout",)
    extra_args: tuple[str, ...] = ()
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_output_bytes: int = MAX_HTTP_BODY_BYTES
    max_text_chars: int = MAX_TEXT_CHARS

    def __post_init__(self) -> None:
        if not isinstance(self.command, str) or not self.command or "\x00" in self.command:
            raise ValueError("command is invalid")
        _validate_local_tts_command(self.command)
        validate_timeout(self.timeout_s)
        if not 1 <= self.max_output_bytes <= MAX_HTTP_BODY_BYTES:
            raise ValueError("invalid local TTS output limit")
        if not 1 <= self.max_text_chars <= MAX_TEXT_CHARS:
            raise ValueError("invalid local TTS text limit")
        if not isinstance(self.stdout_args, tuple) or not isinstance(self.extra_args, tuple):
            raise ValueError("local TTS arguments must be tuples")
        options = self.stdout_args + self.extra_args
        if any(not isinstance(option, str) or not option or "\x00" in option for option in options):
            raise ValueError("local TTS arguments must be non-empty strings")
        if "--stdout" not in self.stdout_args:
            raise ValueError("stdout_args must explicitly request --stdout")
        _validate_local_tts_options(options)


def _default_command_runner(argv: Sequence[str], *, text: str, timeout_s: float, max_output_bytes: int) -> bytes:
    del text
    if not isinstance(argv, Sequence) or not argv or not isinstance(argv[0], str) or not argv[0] or "\x00" in argv[0]:
        raise ValueError("local TTS command is invalid")
    _validate_local_tts_command(argv[0])
    try:
        terminator = list(argv).index("--")
    except ValueError:
        raise ValueError("local TTS argv must terminate options before text") from None
    if terminator != len(argv) - 2:
        raise ValueError("local TTS argv must contain one text argument after --")
    _validate_local_tts_options(argv[1:terminator])
    process = subprocess.Popen(
        list(argv),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        shell=False,
    )
    if process.stdout is None:
        process.kill()
        process.wait()
        raise TTSProcessError("local TTS command did not provide stdout")

    chunks: list[bytes] = []
    events: queue.Queue[tuple[str, object | None]] = queue.Queue()

    def read_bounded() -> None:
        remaining = max_output_bytes + 1
        try:
            while remaining:
                chunk = process.stdout.read(min(65536, remaining))
                if not chunk:
                    break
                chunks.append(bytes(chunk))
                remaining -= len(chunk)
                if remaining <= 0:
                    break
            events.put(("done", None))
        except BaseException as exc:
            events.put(("error", exc))

    reader = threading.Thread(target=read_bounded, name="voice-layer-tts-reader", daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout_s
    finished_read = False
    try:
        while not finished_read:
            remaining_time = deadline - time.monotonic()
            if remaining_time <= 0:
                process.kill()
                process.wait()
                raise TTSProcessError("local TTS command timed out")
            try:
                event, value = events.get(timeout=min(0.05, remaining_time))
            except queue.Empty:
                continue
            if event == "error":
                raise TTSProcessError("local TTS stdout read failed") from value
            finished_read = True
        if sum(map(len, chunks)) > max_output_bytes:
            process.kill()
            process.wait()
            raise ValueError("local TTS output exceeds configured limit")
        remaining_time = max(0.0, deadline - time.monotonic())
        try:
            return_code = process.wait(timeout=remaining_time)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise TTSProcessError("local TTS command timed out") from None
    finally:
        reader.join(timeout=1.0)
    if return_code != 0:
        raise TTSProcessError("local TTS command failed")
    return b"".join(chunks)


class LocalCommandTTS:
    def __init__(
        self,
        config: LocalCommandTTSConfig,
        *,
        command_runner: Callable[..., bytes] | None = None,
    ) -> None:
        self.config = config
        self.command_runner = command_runner or _default_command_runner

    def synthesize(self, text: str, *, cancel):
        check_cancel(cancel)
        text = validate_text(text, name="input", max_chars=self.config.max_text_chars)
        argv = [self.config.command, *self.config.extra_args, *self.config.stdout_args, "--", text]
        try:
            output = self.command_runner(
                argv,
                text=text,
                timeout_s=self.config.timeout_s,
                max_output_bytes=self.config.max_output_bytes,
            )
        except TypeError as exc:
            raise TTSProcessError("local TTS runner has an invalid interface") from exc
        if not isinstance(output, (bytes, bytearray)):
            raise ProtocolError("local TTS runner must return in-memory bytes")
        if len(output) > self.config.max_output_bytes:
            raise ValueError("local TTS output exceeds configured limit")
        check_cancel(cancel)
        output = _repair_espeak_stdout_wav(
            bytes(output),
            command=self.config.command,
            stdout_args=self.config.stdout_args,
        )
        return wav_to_canonical(output, max_bytes=self.config.max_output_bytes)
