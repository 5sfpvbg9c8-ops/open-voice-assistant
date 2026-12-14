"""Test-only API shim until WP1 supplies voice_layer.api."""
from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path

_SRC = Path(__file__).parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

try:
    _api_spec = importlib.util.find_spec("voice_layer.api")
except ModuleNotFoundError:
    _api_spec = None

if _api_spec is None:
    package = sys.modules.get("voice_layer")
    if package is None:
        package = types.ModuleType("voice_layer")
        package.__path__ = [str(Path(__file__).parents[1] / "voice_layer")]
        sys.modules["voice_layer"] = package
    api = types.ModuleType("voice_layer.api")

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

    @dataclass(frozen=True)
    class Message:
        role: str
        content: str

    class CancelToken:
        def __init__(self) -> None:
            self._cancelled = False

        def cancelled(self) -> bool:
            return self._cancelled

        def raise_if_cancelled(self) -> None:
            if self._cancelled:
                raise RuntimeError("cancelled")

        def cancel(self) -> None:
            self._cancelled = True

    api.AudioFormat = AudioFormat
    api.CANONICAL_AUDIO_FORMAT = CANONICAL_AUDIO_FORMAT
    api.AudioSegment = AudioSegment
    api.Message = Message
    api.CancelToken = CancelToken
    sys.modules["voice_layer.api"] = api
