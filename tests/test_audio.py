from __future__ import annotations

import struct
import time

import pytest

from voice_layer.audio import (
    AudioFormat,
    AudioSegment,
    CANONICAL_AUDIO_FORMAT,
    CancelToken,
    PcmVad,
    SoundDeviceSink,
    SoundDeviceSource,
    SoundDeviceUnavailableError,
    list_devices,
    select_device,
)


FRAME_SAMPLES = 320
FRAME_BYTES = FRAME_SAMPLES * 2


def pcm_frame(value: int, count: int = FRAME_SAMPLES) -> bytes:
    return struct.pack("<" + "h" * count, *([value] * count))


class FakeInputStream:
    instances: list["FakeInputStream"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.started = False
        self.aborted = 0
        self.closed = 0
        self.callback = kwargs["callback"]
        type(self).instances.append(self)

    def start(self):
        self.started = True
        self.callback(pcm_frame(700), FRAME_SAMPLES, None, None)

    def abort(self):
        self.aborted += 1

    def close(self):
        self.closed += 1


class FakeOutputStream:
    instances: list["FakeOutputStream"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.started = False
        self.aborted = 0
        self.closed = 0
        self.callback = kwargs["callback"]
        self.outs: list[bytearray] = []
        type(self).instances.append(self)

    def start(self):
        self.started = True
        first = bytearray(FRAME_BYTES)
        second = bytearray(FRAME_BYTES)
        self.outs.extend((first, second))
        self.callback(first, FRAME_SAMPLES, None, None)
        self.callback(second, FRAME_SAMPLES, None, None)

    def abort(self):
        self.aborted += 1

    def close(self):
        self.closed += 1


class FakeBackend:
    InputStream = FakeInputStream
    OutputStream = FakeOutputStream

    def __init__(self):
        self.devices = [
            {"name": "synthetic-input", "max_input_channels": 1, "max_output_channels": 0},
            {"name": "synthetic-output", "max_input_channels": 0, "max_output_channels": 1},
        ]

    def query_devices(self, *args, **kwargs):
        return list(self.devices)


def test_canonical_audio_value_objects_are_stable():
    assert CANONICAL_AUDIO_FORMAT == AudioFormat(16000, 1, 2)
    segment = AudioSegment(pcm=pcm_frame(0), format=CANONICAL_AUDIO_FORMAT, duration_s=0.01)
    assert segment.format == CANONICAL_AUDIO_FORMAT


def test_vad_keeps_bounded_preroll_and_emits_after_end_silence():
    vad = PcmVad()
    silence = pcm_frame(0)
    speech = pcm_frame(1200)

    for _ in range(20):
        assert vad.feed(silence) is None
    for _ in range(4):
        assert vad.feed(speech) is None
    assert vad.feed(speech) is None

    segment = None
    for _ in range(11):
        assert vad.feed(silence) is None
    segment = vad.feed(silence)

    assert segment is not None
    assert segment.format == CANONICAL_AUDIO_FORMAT
    assert len(segment.pcm) // FRAME_BYTES == 20
    assert segment.duration_s == pytest.approx(0.4)
    assert segment.pcm[:FRAME_BYTES] == silence
    assert segment.pcm[3 * FRAME_BYTES : 8 * FRAME_BYTES] == speech * 5


def test_vad_max_duration_is_hard_bound_and_resets():
    vad = PcmVad()
    speech = pcm_frame(1200)
    emitted = None
    for _ in range(125):
        emitted = vad.feed(speech)
        if emitted is not None:
            break

    assert emitted is not None
    assert len(emitted.pcm) // FRAME_BYTES == 125
    assert emitted.duration_s == pytest.approx(2.5)
    assert vad.feed(speech) is None

    vad.reset()
    for _ in range(4):
        assert vad.feed(speech) is None
    assert vad.feed(speech) is None


def test_vad_rejects_malformed_and_oversized_pcm():
    vad = PcmVad()
    with pytest.raises(ValueError):
        vad.feed(b"\x00")
    with pytest.raises(ValueError):
        vad.feed(b"\x00" * (FRAME_BYTES + 2))
    with pytest.raises(ValueError):
        vad.feed("not pcm")  # type: ignore[arg-type]


def test_device_listing_and_selection_use_only_injected_backend():
    backend = FakeBackend()
    assert list_devices(backend=backend, kind="input") == [backend.devices[0]]
    assert select_device("synthetic-output", backend=backend, kind="output") == 1
    with pytest.raises(SoundDeviceUnavailableError, match="unavailable"):
        select_device("missing", backend=backend, kind="input")


def test_source_uses_mock_input_callback_and_cancel_closes_stream():
    FakeInputStream.instances.clear()
    backend = FakeBackend()
    source = SoundDeviceSource(backend=backend, device="synthetic-input")
    cancel = CancelToken()

    frames = source.frames(cancel=cancel)
    assert next(frames) == pcm_frame(700)
    cancel.cancel()
    with pytest.raises(StopIteration):
        next(frames)

    stream = FakeInputStream.instances[0]
    assert stream.kwargs["device"] == 0
    assert stream.kwargs["samplerate"] == 16000
    assert stream.kwargs["channels"] == 1
    assert stream.kwargs["dtype"] == "int16"
    assert stream.aborted == 1
    assert stream.closed == 1


def test_sink_callback_is_mock_only_and_stop_is_idempotent_nonblocking():
    FakeOutputStream.instances.clear()
    backend = FakeBackend()
    sink = SoundDeviceSink(backend=backend, device="synthetic-output")
    cancel = CancelToken()
    handle = sink.start([pcm_frame(900)], format=CANONICAL_AUDIO_FORMAT, cancel=cancel)
    assert handle.wait(1.0)

    stream = FakeOutputStream.instances[0]
    assert bytes(stream.outs[0]) == pcm_frame(900)
    assert stream.kwargs["device"] == 1
    assert sink.auto_listening is False

    start = time.monotonic()
    handle.stop()
    handle.stop()
    assert time.monotonic() - start < 0.2
    assert stream.aborted == 1
    assert stream.closed == 1


def test_cancelled_sink_never_starts_output_or_auto_listening():
    FakeOutputStream.instances.clear()
    backend = FakeBackend()
    sink = SoundDeviceSink(backend=backend)
    cancel = CancelToken()
    cancel.cancel()

    handle = sink.start([pcm_frame(900)], format=CANONICAL_AUDIO_FORMAT, cancel=cancel)
    assert handle.done()
    assert FakeOutputStream.instances == []
    assert sink.auto_listening is False


def test_cancel_token_invokes_each_stopper_once_without_waiting():
    token = CancelToken()
    calls: list[str] = []
    token.register_stopper(lambda: calls.append("stop"))
    token.cancel()
    token.cancel()
    assert calls == ["stop"]


def test_base_import_path_does_not_require_sounddevice():
    import voice_layer.audio as audio

    assert audio.SoundDeviceSource is not None
    with pytest.raises(SoundDeviceUnavailableError, match="not installed"):
        list_devices()
