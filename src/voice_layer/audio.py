"""Bounded canonical PCM audio ports and optional sounddevice wrappers.

The module is deliberately usable without ``sounddevice``.  Hardware is only
looked up when an adapter is constructed/started, and all tests can inject a
backend.  Audio is ephemeral: no recording or playback data is persisted.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import importlib
import math
import queue
import struct
import threading
from typing import Any, Callable, Deque, Iterable, Iterator, Protocol, Sequence

try:  # WP1 supplies the shared value objects when assembled.
    from .api import (  # type: ignore
        AudioFormat,
        AudioSegment,
        CANONICAL_AUDIO_FORMAT,
        CancelToken,
    )
except ImportError:  # Keep this module independently testable before assembly.
    @dataclass(frozen=True)
    class AudioFormat:
        sample_rate: int = 16000
        channels: int = 1
        sample_width: int = 2

    CANONICAL_AUDIO_FORMAT = AudioFormat()

    @dataclass(frozen=True)
    class AudioSegment:
        pcm: bytes
        format: AudioFormat
        duration_s: float

    class CancelToken:
        """Small fallback with idempotent, at-most-once stoppers."""

        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._cancelled = False
            self._stoppers: list[Callable[[], None]] = []

        def cancelled(self) -> bool:
            with self._lock:
                return self._cancelled

        def raise_if_cancelled(self) -> None:
            if self.cancelled():
                raise RuntimeError("operation cancelled")

        def register_stopper(self, fn: Callable[[], None]) -> None:
            with self._lock:
                if not self._cancelled:
                    self._stoppers.append(fn)
                    return
            try:
                fn()
            except Exception:
                pass

        def cancel(self) -> None:
            with self._lock:
                if self._cancelled:
                    return
                self._cancelled = True
                stoppers = self._stoppers
                self._stoppers = []
            for fn in stoppers:
                try:
                    fn()
                except Exception:
                    pass


_MAX_PCM_BYTES = 8 * 1024 * 1024
_DEFAULT_QUEUE_FRAMES = 8


class AudioSource(Protocol):
    def frames(self, *, cancel: CancelToken) -> Iterator[bytes]: ...


class PlaybackHandle(Protocol):
    def done(self) -> bool: ...
    def wait(self, timeout_s: float | None = None) -> bool: ...
    def stop(self) -> None: ...


class AudioSink(Protocol):
    def start(
        self,
        chunks: Iterable[bytes],
        *,
        format: AudioFormat,
        cancel: CancelToken,
    ) -> PlaybackHandle: ...


class SoundDeviceUnavailableError(RuntimeError):
    """Raised when the optional backend or a requested device is unavailable."""


class PcmVad:
    """Bounded RMS VAD for canonical signed little-endian PCM16 frames.

    Input frames are exactly one 20 ms canonical frame by default.  At most
    ``preroll_frames`` are retained before speech; an emitted segment is reset
    immediately and cannot exceed ``max_duration_s``.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        start_frames: int = 5,
        end_silence_frames: int = 12,
        preroll_frames: int = 8,
        min_duration_s: float = 0.30,
        max_duration_s: float = 2.5,
        rms_threshold: float = 250.0,
    ) -> None:
        if sample_rate != CANONICAL_AUDIO_FORMAT.sample_rate:
            raise ValueError("PcmVad requires canonical 16000 Hz audio")
        if frame_ms <= 0 or sample_rate * frame_ms % 1000:
            raise ValueError("frame_ms must form a whole number of samples")
        if start_frames <= 0 or end_silence_frames <= 0 or preroll_frames < 0:
            raise ValueError("VAD frame limits must be positive")
        if min_duration_s <= 0 or max_duration_s < min_duration_s:
            raise ValueError("invalid VAD duration bounds")
        if rms_threshold < 0:
            raise ValueError("rms_threshold cannot be negative")

        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = sample_rate * frame_ms // 1000
        self.frame_bytes = self.frame_samples * CANONICAL_AUDIO_FORMAT.sample_width
        self.start_frames = start_frames
        self.end_silence_frames = end_silence_frames
        self.preroll_frames = preroll_frames
        self.min_duration_s = min_duration_s
        self.max_duration_s = max_duration_s
        self.rms_threshold = rms_threshold
        self._min_frames = max(1, math.ceil(min_duration_s / (frame_ms / 1000)))
        self._max_frames = max(1, math.floor(max_duration_s / (frame_ms / 1000)))
        if self._max_frames < self._min_frames:
            raise ValueError("max_duration_s is shorter than min_duration_s")
        if self._max_frames < self.preroll_frames:
            raise ValueError("max_duration_s is shorter than configured pre-roll")
        self._preroll: Deque[bytes] = deque(maxlen=preroll_frames or 1)
        self.reset()

    def reset(self) -> None:
        self._preroll.clear()
        self._candidate_frames = 0
        self._active = False
        self._silence_frames = 0
        self._segment: list[bytes] = []

    def _validate_frame(self, frame: bytes) -> bytes:
        if not isinstance(frame, (bytes, bytearray, memoryview)):
            raise ValueError("PCM frame must be bytes-like")
        raw = bytes(frame)
        if len(raw) > _MAX_PCM_BYTES or len(raw) != self.frame_bytes:
            raise ValueError("PCM frame must be one whole canonical frame")
        return raw

    def _is_speech(self, frame: bytes) -> bool:
        samples = struct.unpack("<" + "h" * self.frame_samples, frame)
        rms = math.sqrt(sum(sample * sample for sample in samples) / len(samples))
        return rms >= self.rms_threshold

    def _emit(self) -> AudioSegment:
        pcm = b"".join(self._segment)
        segment = AudioSegment(
            pcm=pcm,
            format=CANONICAL_AUDIO_FORMAT,
            duration_s=len(self._segment) * self.frame_ms / 1000.0,
        )
        self.reset()
        return segment

    def feed(self, frame: bytes) -> AudioSegment | None:
        raw = self._validate_frame(frame)
        voiced = self._is_speech(raw)

        if not self._active:
            if self.preroll_frames:
                self._preroll.append(raw)
            if voiced:
                self._candidate_frames += 1
            else:
                self._candidate_frames = 0
            if self._candidate_frames >= self.start_frames:
                self._active = True
                self._segment = list(self._preroll) if self.preroll_frames else [raw]
                self._silence_frames = 0
                if len(self._segment) >= self._max_frames:
                    return self._emit()
            return None

        self._segment.append(raw)
        if voiced:
            self._silence_frames = 0
        else:
            self._silence_frames += 1

        if len(self._segment) >= self._max_frames:
            return self._emit()
        if self._silence_frames >= self.end_silence_frames and len(self._segment) >= self._min_frames:
            return self._emit()
        return None


def _load_sounddevice() -> Any:
    try:
        return importlib.import_module("sounddevice")
    except ImportError as exc:
        raise SoundDeviceUnavailableError(
            "sounddevice is not installed; inject a backend for offline tests"
        ) from exc


def _kind_channels(device: dict[str, Any], kind: str | None) -> int:
    if kind == "input":
        return int(device.get("max_input_channels", 0) or 0)
    if kind == "output":
        return int(device.get("max_output_channels", 0) or 0)
    return max(
        int(device.get("max_input_channels", 0) or 0),
        int(device.get("max_output_channels", 0) or 0),
    )


def _query_backend(backend: Any, query: Callable[..., Any] | None) -> list[dict[str, Any]]:
    result = query() if query is not None else backend.query_devices()
    if isinstance(result, dict):
        return [dict(result)]
    return [dict(item) for item in result]


def list_devices(
    *,
    backend: Any | None = None,
    device_query: Callable[..., Any] | None = None,
    kind: str | None = None,
) -> list[dict[str, Any]]:
    """List injected devices; no backend import occurs until this function runs."""
    if kind not in (None, "input", "output"):
        raise ValueError("kind must be input, output, or None")
    backend = _load_sounddevice() if backend is None and device_query is None else backend
    if backend is None and device_query is not None:
        backend = object()
    devices = _query_backend(backend, device_query)
    return [device for device in devices if _kind_channels(device, kind) > 0]


def select_device(
    identifier: int | str | None,
    *,
    backend: Any | None = None,
    device_query: Callable[..., Any] | None = None,
    kind: str | None = None,
) -> int:
    """Resolve an injected device by index, exact name, or first compatible device."""
    devices = list_devices(backend=backend, device_query=device_query, kind=kind)
    if identifier is None:
        if not devices:
            raise SoundDeviceUnavailableError(f"no {kind or 'audio'} device is available")
        target = devices[0]
    elif isinstance(identifier, int):
        if identifier < 0 or identifier >= len(devices):
            raise SoundDeviceUnavailableError(f"device {identifier!r} is unavailable")
        target = devices[identifier]
    else:
        matches = [device for device in devices if device.get("name") == identifier]
        if not matches:
            raise SoundDeviceUnavailableError(f"device {identifier!r} is unavailable")
        target = matches[0]
    # Preserve the backend's original index when the query returns indexed data.
    for index, device in enumerate(_query_backend(backend or _load_sounddevice(), device_query)):
        if device == target:
            return index
    raise SoundDeviceUnavailableError("selected device cannot be addressed by backend")


def _as_pcm_bytes(value: Any) -> bytes:
    if isinstance(value, bytes):
        raw = value
    elif isinstance(value, (bytearray, memoryview)):
        raw = bytes(value)
    elif hasattr(value, "tobytes"):
        raw = value.tobytes()
    else:
        raise ValueError("backend callback did not provide bytes-like PCM")
    if not raw or len(raw) > _MAX_PCM_BYTES or len(raw) % CANONICAL_AUDIO_FORMAT.sample_width:
        raise ValueError("backend callback provided malformed PCM")
    return raw


class _StreamCloser:
    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._lock = threading.Lock()
        self._closed = False

    def stop(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            abort = getattr(self._stream, "abort", None)
            if abort is not None:
                abort()
        finally:
            close = getattr(self._stream, "close", None)
            if close is not None:
                close()


class SoundDeviceSource:
    """Optional input wrapper using a bounded callback queue."""

    def __init__(
        self,
        *,
        backend: Any | None = None,
        device: int | str | None = None,
        device_query: Callable[..., Any] | None = None,
        queue_frames: int = _DEFAULT_QUEUE_FRAMES,
    ) -> None:
        if queue_frames <= 0:
            raise ValueError("queue_frames must be positive")
        self.backend = backend
        self.device = device
        self.device_query = device_query
        self.queue_frames = queue_frames
        self.frame_samples = 320
        self.frame_bytes = self.frame_samples * CANONICAL_AUDIO_FORMAT.sample_width

    def frames(self, *, cancel: CancelToken) -> Iterator[bytes]:
        if cancel.cancelled():
            return
        backend = self.backend or _load_sounddevice()
        device = select_device(
            self.device,
            backend=backend,
            device_query=self.device_query,
            kind="input",
        )
        chunks: queue.Queue[bytes] = queue.Queue(maxsize=self.queue_frames)
        stop_requested = threading.Event()
        errors: list[Exception] = []


        def callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            del frames, time_info, status
            if stop_requested.is_set():
                return
            try:
                raw = _as_pcm_bytes(indata)
                if len(raw) != self.frame_bytes:
                    raise ValueError("input callback must provide one canonical frame")
                chunks.put_nowait(raw)
            except Exception as exc:
                errors.append(exc)
                stop_requested.set()

        stream = backend.InputStream(
            samplerate=CANONICAL_AUDIO_FORMAT.sample_rate,
            channels=CANONICAL_AUDIO_FORMAT.channels,
            dtype="int16",
            blocksize=self.frame_samples,
            device=device,
            callback=callback,
        )
        closer = _StreamCloser(stream)
        try:
            if cancel.cancelled():
                return
            stream.start()
            cancel.register_stopper(lambda: (stop_requested.set(), closer.stop()))
            while True:
                if errors:
                    raise ValueError("input callback rejected PCM") from errors[0]
                if cancel.cancelled() or (stop_requested.is_set() and chunks.empty()):
                    return
                try:
                    yield chunks.get(timeout=0.05)
                except queue.Empty:
                    if stop_requested.is_set():
                        return
        finally:
            stop_requested.set()
            closer.stop()


class _PlaybackHandle:
    def __init__(self) -> None:
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._stopped = False
        self._stop_fn: Callable[[], None] = lambda: None

    def set_stop_fn(self, fn: Callable[[], None]) -> None:
        with self._lock:
            self._stop_fn = fn
            stopped = self._stopped
        if stopped:
            fn()

    def finish(self) -> None:
        self._done.set()

    def done(self) -> bool:
        return self._done.is_set()

    def wait(self, timeout_s: float | None = None) -> bool:
        return self._done.wait(timeout_s)

    def stop(self) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            fn = self._stop_fn
        fn()
        self._done.set()


class SoundDeviceSink:
    """Optional callback output wrapper; playback never reopens a source."""

    def __init__(
        self,
        *,
        backend: Any | None = None,
        device: int | str | None = None,
        device_query: Callable[..., Any] | None = None,
        auto_listening: bool = False,
    ) -> None:
        self.backend = backend
        self.device = device
        self.device_query = device_query
        self.auto_listening = bool(auto_listening)

    def start(
        self,
        chunks: Iterable[bytes],
        *,
        format: AudioFormat,
        cancel: CancelToken,
    ) -> PlaybackHandle:
        if format != CANONICAL_AUDIO_FORMAT:
            raise ValueError("SoundDeviceSink accepts canonical PCM format only")
        handle = _PlaybackHandle()
        if cancel.cancelled():
            handle.finish()
            return handle

        backend = self.backend or _load_sounddevice()
        device = select_device(
            self.device,
            backend=backend,
            device_query=self.device_query,
            kind="output",
        )
        iterator = iter(chunks)
        stop_requested = threading.Event()
        exhausted = threading.Event()
        errors: list[Exception] = []
        closer_holder: dict[str, _StreamCloser] = {}
        pending = bytearray()

        def output_bytes(outdata: Any) -> memoryview:
            try:
                view = memoryview(outdata).cast("B")
            except (TypeError, ValueError) as exc:
                raise ValueError("output callback buffer is not writable PCM") from exc
            if view.readonly:
                raise ValueError("output callback buffer is read-only")
            return view

        def callback(outdata: Any, frames: int, time_info: Any, status: Any) -> None:
            del time_info, status
            try:
                out = output_bytes(outdata)
                out[:] = b"\x00" * len(out)
                if stop_requested.is_set():
                    return
                while len(pending) < len(out) and not exhausted.is_set():
                    try:
                        chunk = next(iterator)
                    except StopIteration:
                        exhausted.set()
                        break
                    raw = _as_pcm_bytes(chunk)
                    if len(pending) + len(raw) > _MAX_PCM_BYTES:
                        raise ValueError("output callback pending PCM exceeds bound")
                    pending.extend(raw)
                count = min(len(out), len(pending))
                if count:
                    out[:count] = pending[:count]
                    del pending[:count]
                if exhausted.is_set() and not pending:
                    exhausted.set()
            except Exception as exc:
                errors.append(exc)
                stop_requested.set()
                exhausted.set()

        def stop_stream() -> None:
            stop_requested.set()
            closer = closer_holder.get("closer")
            if closer is not None:
                closer.stop()

        def run() -> None:
            stream: Any | None = None
            try:
                if stop_requested.is_set() or cancel.cancelled():
                    return
                stream = backend.OutputStream(
                    samplerate=CANONICAL_AUDIO_FORMAT.sample_rate,
                    channels=CANONICAL_AUDIO_FORMAT.channels,
                    dtype="int16",
                    device=device,
                    callback=callback,
                )
                closer_holder["closer"] = _StreamCloser(stream)
                if stop_requested.is_set() or cancel.cancelled():
                    return
                handle.set_stop_fn(stop_stream)
                cancel.register_stopper(handle.stop)
                stream.start()
                while not stop_requested.is_set() and not exhausted.wait(0.05):
                    pass
                if errors:
                    # The stream is stopped and the handle remains safe to wait on.
                    return
            finally:
                stop_stream()
                handle.finish()

        # Cover the race where a caller stops immediately after start() and
        # before the worker has created its stream.
        handle.set_stop_fn(stop_requested.set)
        thread = threading.Thread(target=run, name="voice-layer-output", daemon=True)
        thread.start()
        return handle


__all__ = [
    "AudioFormat",
    "AudioSegment",
    "AudioSink",
    "AudioSource",
    "CANONICAL_AUDIO_FORMAT",
    "CancelToken",
    "PcmVad",
    "PlaybackHandle",
    "SoundDeviceSink",
    "SoundDeviceSource",
    "SoundDeviceUnavailableError",
    "list_devices",
    "select_device",
]
