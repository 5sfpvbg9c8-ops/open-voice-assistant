"""Frozen, dependency-free public value objects and injectable ports.

The module contains no filesystem, network, subprocess, or device access. Audio
crossing a port is bounded signed little-endian PCM and text is bounded plain
text; adapters are responsible for producing these values.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from typing import Callable, Iterable, Literal, Protocol, Sequence


MAX_TEXT_CHARS = 4000
MAX_PCM_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class AudioFormat:
    sample_rate: int = 16000
    channels: int = 1
    sample_width: int = 2

    def __post_init__(self) -> None:
        if not all(isinstance(value, int) and not isinstance(value, bool) for value in (
            self.sample_rate,
            self.channels,
            self.sample_width,
        )):
            raise TypeError("audio format fields must be integers")
        if self.sample_rate <= 0 or self.channels <= 0 or self.sample_width <= 0:
            raise ValueError("audio format fields must be positive")

    @property
    def frame_width(self) -> int:
        return self.channels * self.sample_width


CANONICAL_AUDIO_FORMAT = AudioFormat(sample_rate=16000, channels=1, sample_width=2)


@dataclass(frozen=True)
class AudioSegment:
    pcm: bytes
    format: AudioFormat
    duration_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.pcm, bytes):
            raise TypeError("pcm must be bytes")
        if len(self.pcm) > MAX_PCM_BYTES:
            raise ValueError("pcm exceeds maximum size")
        if not isinstance(self.format, AudioFormat):
            raise TypeError("format must be AudioFormat")
        if len(self.pcm) % self.format.frame_width:
            raise ValueError("pcm must contain whole audio frames")
        if not isinstance(self.duration_s, (float, int)) or isinstance(self.duration_s, bool):
            raise TypeError("duration_s must be numeric")
        if not math.isfinite(float(self.duration_s)) or self.duration_s < 0:
            raise ValueError("duration_s must be finite and non-negative")


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    content: str

    def __post_init__(self) -> None:
        if self.role not in ("user", "assistant"):
            raise ValueError("role must be user or assistant")
        if not isinstance(self.content, str):
            raise TypeError("message content must be text")
        if not self.content.strip():
            raise ValueError("message content must not be empty")
        if len(self.content) > MAX_TEXT_CHARS:
            raise ValueError("message content exceeds maximum size")


@dataclass(frozen=True)
class TurnResult:
    accepted: bool
    state: Literal["idle", "listening", "thinking", "speaking", "follow_up", "cancelled"]
    transcript: str | None = None
    reply: str | None = None
    reason: str | None = None


class CancelledError(RuntimeError):
    """Raised by a port when its injected cancellation token is cancelled."""


class CancelToken:
    """Thread-safe, idempotent cancellation with one-shot stoppers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._stoppers: list[Callable[[], None]] = []

    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def raise_if_cancelled(self) -> None:
        if self.cancelled():
            raise CancelledError("cancelled")

    def register_stopper(self, fn: Callable[[], None]) -> None:
        if not callable(fn):
            raise TypeError("stopper must be callable")
        call_now = False
        with self._lock:
            if self._cancelled:
                call_now = True
            else:
                self._stoppers.append(fn)
        if call_now:
            self._call_stopper(fn)

    def cancel(self) -> None:
        with self._lock:
            if self._cancelled:
                return
            self._cancelled = True
            stoppers = tuple(self._stoppers)
            self._stoppers.clear()
        for stopper in stoppers:
            self._call_stopper(stopper)

    @staticmethod
    def _call_stopper(stopper: Callable[[], None]) -> None:
        # Cancellation remains fail-closed if an injected cleanup callback
        # raises; each callback is still attempted at most once.
        try:
            stopper()
        except Exception:
            return


class PlaybackHandle(Protocol):
    def done(self) -> bool: ...

    def wait(self, timeout_s: float | None = None) -> bool: ...

    def stop(self) -> None: ...


class Playback(Protocol):
    def start(
        self,
        chunks: Iterable[bytes],
        *,
        format: AudioFormat,
        cancel: CancelToken,
    ) -> PlaybackHandle: ...


class Agent(Protocol):
    def complete(
        self,
        text: str,
        *,
        history: Sequence[Message],
        cancel: CancelToken,
    ) -> str: ...


class SpeechToText(Protocol):
    def transcribe(
        self,
        audio: bytes,
        *,
        format: AudioFormat,
        cancel: CancelToken,
        timeout_s: float,
    ) -> str: ...


class TextToSpeech(Protocol):
    def synthesize(self, text: str, *, cancel: CancelToken) -> AudioSegment: ...
