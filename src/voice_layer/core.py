"""Injectable conversation policy with bounded, process-local state."""
from __future__ import annotations

from dataclasses import dataclass
import re
import time
import unicodedata
from typing import Callable

from .api import (
    CANONICAL_AUDIO_FORMAT,
    MAX_PCM_BYTES,
    MAX_TEXT_CHARS,
    Agent,
    AudioSegment,
    CancelToken,
    CancelledError,
    Message,
    Playback,
    SpeechToText,
    TextToSpeech,
    TurnResult,
)


_DEFAULT_STT_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class ConversationConfig:
    wake_phrase: str | None = None
    follow_up_timeout_s: float = 8.0
    stop_phrases: tuple[str, ...] = ("stop", "cancel")
    max_history_turns: int = 8
    max_history_chars: int = 4000
    max_input_chars: int = 2000
    max_reply_chars: int = 400

    def __post_init__(self) -> None:
        if self.wake_phrase is not None:
            if not isinstance(self.wake_phrase, str) or not self.wake_phrase.strip():
                raise ValueError("wake_phrase must be non-empty text or None")
        if self.follow_up_timeout_s <= 0:
            raise ValueError("follow_up_timeout_s must be positive")
        for name in (
            "max_history_turns",
            "max_history_chars",
            "max_input_chars",
            "max_reply_chars",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.stop_phrases, tuple):
            raise TypeError("stop_phrases must be a tuple")
        if any(not isinstance(value, str) or not value.strip() for value in self.stop_phrases):
            raise ValueError("stop_phrases must contain non-empty text")


class ConversationCore:
    """Synchronous conversation state machine with no external side effects.

    The core never opens files, sockets, subprocesses, or audio devices. All
    model, speech, and playback work is supplied through injected ports.
    History is process-local and bounded by both message count and characters.
    """

    def __init__(
        self,
        *,
        agent: Agent,
        tts: TextToSpeech,
        playback: Playback,
        stt: SpeechToText | None = None,
        config: ConversationConfig = ConversationConfig(),
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._agent = agent
        self._tts = tts
        self._playback = playback
        self._stt = stt
        self._config = config
        self._clock = clock or time.monotonic
        self._history: list[Message] = []
        self._token: CancelToken | None = None
        self._playback_handle = None
        self._follow_up_deadline: float | None = None
        self._state = "listening" if self._has_wake else "idle"

    @property
    def _has_wake(self) -> bool:
        return self._wake_phrase is not None

    @property
    def _wake_phrase(self) -> str | None:
        if self._config.wake_phrase is None:
            return None
        return self._normalize(self._config.wake_phrase)

    @property
    def _stop_phrases(self) -> frozenset[str]:
        return frozenset(self._normalize_control(value) for value in self._config.stop_phrases)

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.strip().casefold().split())

    @classmethod
    def _normalize_control(cls, text: str) -> str:
        normalized = cls._normalize(text)
        while normalized and unicodedata.category(normalized[-1]).startswith(("P", "S")):
            normalized = normalized[:-1].rstrip()
        return normalized

    def state(self) -> str:
        self._refresh_playback()
        return self._state

    def history(self) -> tuple[Message, ...]:
        return tuple(self._history)

    def process_text(self, text: str) -> TurnResult:
        return self._process_text(text, token=None)

    def process_audio(self, segment: AudioSegment) -> TurnResult:
        if self._stt is None:
            return self._reject("stt-unavailable")
        if not isinstance(segment, AudioSegment):
            return self._reject("invalid-audio")
        if segment.format != CANONICAL_AUDIO_FORMAT:
            return self._reject("noncanonical-format")
        if not segment.pcm:
            return self._reject("empty-audio")
        if len(segment.pcm) > MAX_PCM_BYTES:
            return self._reject("audio-too-large")
        self._refresh_playback()
        if self._state in {"thinking", "speaking"}:
            return self._reject("busy")
        was_follow_up = self._state == "follow_up"
        token = CancelToken()
        self._token = token
        self._state = "thinking"
        try:
            transcript = self._stt.transcribe(
                segment.pcm,
                format=segment.format,
                cancel=token,
                timeout_s=self._stt_timeout_s(),
            )
            if not isinstance(transcript, str):
                return self._cancelled_result("invalid-transcript")
            if len(transcript.strip()) > self._config.max_input_chars:
                return self._cancelled_result("input-too-large")
            self._state = "follow_up" if was_follow_up else ("listening" if self._has_wake else "idle")
            return self._process_text(transcript, token=token)
        except CancelledError:
            return self._cancelled_result("cancelled")
        except Exception:
            return self._cancelled_result("stt-failed")

    def _stt_timeout_s(self) -> float:
        """Return an STT request budget independent of the follow-up window."""
        adapter_config = getattr(self._stt, "config", None)
        configured = getattr(adapter_config, "timeout_s", None)
        if configured is None:
            configured = getattr(self._stt, "timeout_s", None)
        if isinstance(configured, (int, float)) and not isinstance(configured, bool) and configured > 0:
            return float(configured)
        return _DEFAULT_STT_TIMEOUT_S

    def interrupt(self, reason: str = "cancelled") -> bool:
        self._refresh_playback()
        active = self._state in {"thinking", "speaking", "follow_up"}
        if not active:
            return False
        token = self._token
        if token is not None:
            token.cancel()
        handle = self._playback_handle
        if handle is not None and not handle.done():
            try:
                handle.stop()
            except Exception:
                pass
        self._token = None
        self._playback_handle = None
        self._follow_up_deadline = None
        self._state = "cancelled"
        return True

    def reset(self) -> None:
        token = self._token
        if token is not None:
            token.cancel()
        handle = self._playback_handle
        if handle is not None and not handle.done():
            try:
                handle.stop()
            except Exception:
                pass
        self._history.clear()
        self._token = None
        self._playback_handle = None
        self._follow_up_deadline = None
        self._state = "listening" if self._has_wake else "idle"

    def _process_text(self, text: str, *, token: CancelToken | None) -> TurnResult:
        if not isinstance(text, str):
            return self._reject("non-text-input")
        stripped = text.strip()
        if not stripped:
            return self._reject("empty-input")
        if len(stripped) > self._config.max_input_chars:
            return self._reject("input-too-large")
        normalized = self._normalize_control(stripped)

        self._refresh_playback()
        if normalized in self._stop_phrases:
            interrupted = self.interrupt("stop-phrase")
            if interrupted:
                return TurnResult(True, "cancelled", transcript=stripped, reason="stop-phrase")
            self._state = "cancelled"
            self._follow_up_deadline = None
            return TurnResult(True, "cancelled", transcript=stripped, reason="stop-phrase")

        if self._state in {"thinking", "speaking"}:
            return self._reject("busy")

        if self._state == "follow_up":
            if self._follow_up_deadline is not None and self._clock() <= self._follow_up_deadline:
                accepted_text = stripped
            else:
                # Expiry returns to the normal idle/listening policy. The
                # same input may still be a fresh wake-prefixed utterance.
                self._leave_follow_up()
                accepted_text = None
        else:
            accepted_text = None

        if accepted_text is None and self._has_wake:
            accepted_text = self._wake_remainder(stripped)
            if accepted_text is None:
                return self._reject("wake-required")
            if not accepted_text:
                self._state = "follow_up"
                self._follow_up_deadline = self._clock() + self._config.follow_up_timeout_s
                return TurnResult(True, "follow_up", transcript=stripped)
        elif accepted_text is None:
            accepted_text = stripped

        active_token = token or CancelToken()
        self._token = active_token
        self._state = "thinking"
        user_message = Message("user", accepted_text)
        prior_history = tuple(self._history)
        self._history.append(user_message)
        self._trim_history()
        try:
            reply = self._agent.complete(
                accepted_text,
                history=prior_history,
                cancel=active_token,
            )
            if not isinstance(reply, str) or not reply.strip():
                return self._cancelled_result("invalid-reply", transcript=stripped)
            if len(reply) > self._config.max_reply_chars:
                return self._cancelled_result("reply-too-large", transcript=stripped)
            reply = reply.strip()
            self._history.append(Message("assistant", reply))
            self._trim_history()
            active_token.raise_if_cancelled()
            segment = self._tts.synthesize(reply, cancel=active_token)
            if not isinstance(segment, AudioSegment):
                return self._cancelled_result("invalid-audio", transcript=stripped, reply=reply)
            if segment.format != CANONICAL_AUDIO_FORMAT:
                return self._cancelled_result("noncanonical-format", transcript=stripped, reply=reply)
            
            if not segment.pcm:
                return self._cancelled_result("empty-audio", transcript=stripped, reply=reply)
            if len(segment.pcm) > MAX_PCM_BYTES:
                return self._cancelled_result("audio-too-large", transcript=stripped, reply=reply)
            handle = self._playback.start(
                (segment.pcm,),
                format=CANONICAL_AUDIO_FORMAT,
                cancel=active_token,
            )
            if handle is None or not all(hasattr(handle, name) for name in ("done", "wait", "stop")):
                return self._cancelled_result("invalid-playback", transcript=stripped, reply=reply)
            self._playback_handle = handle
            active_token.register_stopper(handle.stop)
            if handle.done():
                self._finish_playback()
            else:
                self._state = "speaking"
            return TurnResult(True, self._state, transcript=stripped, reply=reply)
        except CancelledError:
            return self._cancelled_result("cancelled", transcript=stripped)
        except Exception:
            return self._cancelled_result("processing-failed", transcript=stripped)

    def _wake_remainder(self, text: str) -> str | None:
        phrase = self._wake_phrase
        if phrase is None:
            return text.strip()
        phrase_words = phrase.split()
        pattern = r"^" + r"\s+".join(re.escape(word) for word in phrase_words)
        match = re.match(pattern, text.strip(), flags=re.IGNORECASE)
        if match is None:
            return None
        remainder = text.strip()[match.end() :]
        if not remainder:
            return ""
        if remainder[0].isalnum() or remainder[0] == "_":
            return None
        # A delimiter after the exact wake prefix is not part of the user
        # utterance; preserve punctuation and case in the remaining text.
        remainder = re.sub(r"^[\s\W_]+", "", remainder, count=1)
        return remainder.strip()

    def _refresh_playback(self) -> None:
        if self._state != "speaking" or self._playback_handle is None:
            return
        try:
            finished = self._playback_handle.done()
        except Exception:
            finished = True
        if finished:
            self._finish_playback()

    def _finish_playback(self) -> None:
        self._playback_handle = None
        self._token = None
        if self._has_wake:
            self._state = "follow_up"
            self._follow_up_deadline = self._clock() + self._config.follow_up_timeout_s
        else:
            self._state = "idle"
            self._follow_up_deadline = None

    def _leave_follow_up(self) -> None:
        self._follow_up_deadline = None
        self._state = "listening" if self._has_wake else "idle"

    def _trim_history(self) -> None:
        def turn_count() -> int:
            return sum(message.role == "user" for message in self._history)

        while turn_count() > self._config.max_history_turns and self._history:
            self._history.pop(0)
            if self._history and self._history[0].role == "assistant":
                self._history.pop(0)
        while sum(len(message.content) for message in self._history) > self._config.max_history_chars:
            if not self._history:
                return
            self._history.pop(0)

    def _cancelled_result(self, reason: str, *, transcript=None, reply=None) -> TurnResult:
        self._token = None
        self._playback_handle = None
        self._follow_up_deadline = None
        self._state = "cancelled"
        return TurnResult(False, "cancelled", transcript=transcript, reply=reply, reason=reason)

    def _reject(self, reason: str) -> TurnResult:
        self._refresh_playback()
        return TurnResult(False, self._state, reason=reason)
