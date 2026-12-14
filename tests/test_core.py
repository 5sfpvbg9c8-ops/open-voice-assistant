from __future__ import annotations

import threading

import pytest

from voice_layer.api import (
    CANONICAL_AUDIO_FORMAT,
    AudioSegment,
    CancelledError,
    CancelToken,
    Message,
)
from voice_layer.core import ConversationConfig, ConversationCore
from voice_layer.adapters.http import (
    HttpResponse,
    HttpSTT,
    HttpSTTConfig,
    RequestTimeoutError,
)


class FakeClock:
    def __init__(self, now: float = 0.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeAgent:
    def __init__(self, reply: str = "reply"):
        self.reply = reply
        self.calls: list[tuple[str, tuple[Message, ...], CancelToken]] = []

    def complete(self, text, *, history, cancel):
        self.calls.append((text, tuple(history), cancel))
        cancel.raise_if_cancelled()
        return self.reply


class FakeTTS:
    def __init__(self, pcm: bytes = b"pcm"):
        self.pcm = pcm if len(pcm) % 2 == 0 else pcm + b"\x00"
        self.calls: list[tuple[str, CancelToken]] = []

    def synthesize(self, text, *, cancel):
        self.calls.append((text, cancel))
        cancel.raise_if_cancelled()
        return AudioSegment(self.pcm, CANONICAL_AUDIO_FORMAT, 0.1)


class FakeHandle:
    def __init__(self, finished: bool = True):
        self.finished = finished
        self.stop_calls = 0
        self.stop_event = threading.Event()

    def done(self):
        return self.finished

    def wait(self, timeout_s=None):
        return self.finished

    def stop(self):
        self.stop_calls += 1
        self.finished = True
        self.stop_event.set()


class FakePlayback:
    def __init__(self, finished: bool = True):
        self.finished = finished
        self.starts: list[tuple[tuple[bytes, ...], object, CancelToken]] = []
        self.handles: list[FakeHandle] = []

    def start(self, chunks, *, format, cancel):
        handle = FakeHandle(self.finished)
        self.starts.append((tuple(chunks), format, cancel))
        self.handles.append(handle)
        return handle


class FakeSTT:
    def __init__(self, text: str = "transcribed"):
        self.text = text
        self.calls = []

    def transcribe(self, audio, *, format, cancel, timeout_s):
        self.calls.append((audio, format, cancel, timeout_s))
        cancel.raise_if_cancelled()
        return self.text


class RecordingHttpTransport:
    def __init__(self, text: str = "follow-up transcript", *, fail: bool = False):
        self.text = text
        self.fail = fail
        self.calls: list[dict] = []

    def request(self, method, url, *, headers, body, timeout_s):
        self.calls.append({
            "method": method,
            "url": url,
            "headers": dict(headers),
            "body": body,
            "timeout_s": timeout_s,
        })
        if self.fail:
            raise RequestTimeoutError("synthetic timeout")
        return HttpResponse(
            status=200,
            headers={"content-type": "application/json"},
            body=(f'{{"text": "{self.text}"}}').encode(),
            url="",
        )


def make_core(*, config=None, clock=None, playback=None, agent=None, tts=None, stt=None):
    return ConversationCore(
        agent=agent or FakeAgent(),
        tts=tts or FakeTTS(),
        playback=playback or FakePlayback(),
        stt=stt,
        config=config or ConversationConfig(),
        clock=clock,
    )


def test_cancel_token_is_idempotent_and_registered_stoppers_run_once():
    token = CancelToken()
    calls = []
    token.register_stopper(lambda: calls.append("stop"))
    assert token.cancel() is None
    assert token.cancel() is None
    token.register_stopper(lambda: calls.append("late"))
    assert token.cancelled()
    assert calls == ["stop", "late"]
    with pytest.raises(CancelledError):
        token.raise_if_cancelled()


def test_agent_receives_prior_history_only_and_repeated_text_is_not_deduped():
    agent = FakeAgent("answer")
    core = make_core(agent=agent)
    assert core.process_text("same").accepted
    assert core.process_text("same").accepted
    assert agent.calls[0][1] == ()
    assert agent.calls[1][1] == (
        Message("user", "same"),
        Message("assistant", "answer"),
    )
    assert [call[0] for call in agent.calls] == ["same", "same"]


def test_no_wake_processes_text_and_records_bounded_turn():
    agent = FakeAgent("answer")
    core = make_core(agent=agent)
    result = core.process_text(" hello ")
    assert result.accepted
    assert result.state == "follow_up" or result.state == "idle"
    assert result.transcript == "hello"
    assert result.reply == "answer"
    assert agent.calls[0][0] == "hello"
    assert core.history() == (Message("user", "hello"), Message("assistant", "answer"))


def test_wake_phrase_requires_exact_prefix_and_allows_remainder():
    agent = FakeAgent("ok")
    config = ConversationConfig(wake_phrase="Hey Assistant")
    core = make_core(config=config, agent=agent)
    rejected = core.process_text("assistant please")
    assert not rejected.accepted
    assert not agent.calls
    accepted = core.process_text("  HEY   assistant, please  ")
    assert accepted.accepted
    assert agent.calls[0][0] == "please"
    assert not make_core(config=config, agent=FakeAgent()).process_text("assistantship please").accepted
    assert not make_core(config=config, agent=FakeAgent()).process_text("say hey assistant please").accepted


def test_wake_phrase_accepts_punctuation_boundary_and_preserves_remainder():
    agent = FakeAgent("ok")
    config = ConversationConfig(wake_phrase="Assistant")
    core = make_core(config=config, agent=agent)
    result = core.process_text("Assistant, what time is it?")
    assert result.accepted
    assert agent.calls[0][0] == "what time is it?"
    assert not make_core(config=config, agent=FakeAgent()).process_text("assistantship now").accepted
    assert not make_core(config=config, agent=FakeAgent()).process_text("please assistant now").accepted


def test_stop_phrase_ignores_sentence_final_punctuation():
    playback = FakePlayback(finished=False)
    agent = FakeAgent()
    core = make_core(playback=playback, agent=agent)
    assert core.process_text("hello").state == "speaking"
    result = core.process_text("Stop.")
    assert result.accepted
    assert result.reason == "stop-phrase"
    assert playback.handles[0].stop_calls == 1
    assert len(agent.calls) == 1


def test_wake_phrase_alone_opens_follow_up_without_agent_call():
    agent = FakeAgent()
    core = make_core(config=ConversationConfig(wake_phrase="hey"), agent=agent)
    result = core.process_text("HEY")
    assert result.accepted
    assert result.state == "follow_up"
    assert result.reply is None
    assert not agent.calls


def test_follow_up_is_accepted_at_deadline_and_expires_after_it():
    clock = FakeClock()
    agent = FakeAgent("ok")
    core = make_core(
        config=ConversationConfig(wake_phrase="hey", follow_up_timeout_s=8.0),
        clock=clock,
        agent=agent,
    )
    assert core.process_text("hey first").accepted
    clock.advance(8.0)
    at_deadline = core.process_text("second")
    assert at_deadline.accepted
    assert agent.calls[-1][0] == "second"
    clock.advance(8.001)
    expired = core.process_text("third")
    assert not expired.accepted
    assert expired.state == "listening"
    assert len(agent.calls) == 2
    assert core.process_text("hey third").accepted


def test_stop_phrase_never_calls_agent_clears_follow_up_and_stops_playback():
    playback = FakePlayback(finished=False)
    agent = FakeAgent()
    core = make_core(
        config=ConversationConfig(wake_phrase="hey"),
        playback=playback,
        agent=agent,
    )
    assert core.process_text("hey speak").state == "speaking"
    result = core.process_text(" STOP ")
    assert result.accepted
    assert result.state == "cancelled"
    assert playback.handles[0].stop_calls == 1
    assert len(agent.calls) == 1
    repeated = core.process_text("cancel")
    assert repeated.accepted
    assert playback.handles[0].stop_calls == 1
    assert len(agent.calls) == 1


def test_interrupt_is_fast_idempotent_and_does_not_restart_playback():
    playback = FakePlayback(finished=False)
    core = make_core(playback=playback)
    assert core.process_text("hello").state == "speaking"
    assert core.interrupt("user") is True
    assert core.interrupt("user-again") is False
    assert playback.handles[0].stop_calls == 1
    assert len(playback.starts) == 1
    assert core.state() == "cancelled"


def test_reset_cancels_active_playback_and_clears_history_and_state():
    playback = FakePlayback(finished=False)
    core = make_core(playback=playback)
    core.process_text("hello")
    core.reset()
    assert core.history() == ()
    assert core.state() == "idle"
    assert playback.handles[0].stop_calls == 1
    assert core.interrupt() is False


def test_history_is_capped_by_turns_and_characters():
    config = ConversationConfig(max_history_turns=2, max_history_chars=10)
    agent = FakeAgent("1234")
    core = make_core(config=config, agent=agent)
    for text in ("a", "b", "c"):
        assert core.process_text(text).accepted
    history = core.history()
    assert sum(message.role == "user" for message in history) <= 2
    assert len(history) <= 4
    assert sum(len(message.content) for message in history) <= 10
    assert history[-1] == Message("assistant", "1234")


def test_assistant_history_is_not_added_for_invalid_reply():
    core = make_core(agent=FakeAgent(""))
    result = core.process_text("hello")
    assert not result.accepted
    assert all(message.role != "assistant" for message in core.history())


def test_input_and_reply_limits_are_inclusive_and_reject_overflow():
    config = ConversationConfig(max_input_chars=3, max_reply_chars=3)
    core = make_core(config=config, agent=FakeAgent("123"))
    assert core.process_text("abc").accepted
    over_input = core.process_text("abcd")
    assert not over_input.accepted
    core = make_core(config=config, agent=FakeAgent("1234"))
    over_reply = core.process_text("abc")
    assert not over_reply.accepted
    assert all(message.role != "assistant" for message in core.history())


def test_process_audio_uses_stt_and_canonical_format():
    stt = FakeSTT("voice text")
    core = make_core(stt=stt)
    segment = AudioSegment(b"pc", CANONICAL_AUDIO_FORMAT, 0.1)
    result = core.process_audio(segment)
    assert result.accepted
    assert stt.calls[0][0] == b"pc"
    assert stt.calls[0][1] == CANONICAL_AUDIO_FORMAT
    assert core.history()[0] == Message("user", "voice text")


@pytest.mark.parametrize(
    "follow_up_timeout_s, stt_timeout_s",
    [(8.0, 5.0), (15.0, 10.0), (1.0, 10.0), (8.0, 10.0), (45.0, 10.0)],
)
def test_follow_up_window_does_not_replace_http_stt_request_budget(
    follow_up_timeout_s, stt_timeout_s
):
    transport = RecordingHttpTransport()
    stt = HttpSTT(
        HttpSTTConfig(endpoint="http://127.0.0.1:9/stt", timeout_s=stt_timeout_s),
        transport=transport,
    )
    core = make_core(
        config=ConversationConfig(wake_phrase="hey", follow_up_timeout_s=follow_up_timeout_s),
        stt=stt,
    )

    assert core.process_text("hey").state == "follow_up"
    result = core.process_audio(AudioSegment(b"pc", CANONICAL_AUDIO_FORMAT, 0.1))

    assert result.accepted
    assert result.transcript == "follow-up transcript"
    assert len(transport.calls) == 1
    assert transport.calls[0]["timeout_s"] == stt_timeout_s


@pytest.mark.parametrize(
    "follow_up_timeout_s, stt_timeout_s",
    [(8.0, 5.0), (15.0, 10.0), (1.0, 10.0), (8.0, 10.0), (45.0, 10.0)],
)
def test_stt_timeout_uses_independent_budget_and_never_creates_reply(
    follow_up_timeout_s, stt_timeout_s
):
    transport = RecordingHttpTransport(fail=True)
    agent = FakeAgent("must not be used")
    stt = HttpSTT(
        HttpSTTConfig(endpoint="http://127.0.0.1:9/stt", timeout_s=stt_timeout_s),
        transport=transport,
    )
    core = make_core(
        config=ConversationConfig(wake_phrase="hey", follow_up_timeout_s=follow_up_timeout_s),
        stt=stt,
        agent=agent,
    )

    assert core.process_text("hey").state == "follow_up"
    result = core.process_audio(AudioSegment(b"pc", CANONICAL_AUDIO_FORMAT, 0.1))

    assert not result.accepted
    assert result.reply is None
    assert result.reason == "stt-failed"
    assert len(transport.calls) == 1
    assert transport.calls[0]["timeout_s"] == stt_timeout_s
    assert agent.calls == []


def test_direct_http_stt_keeps_shorter_call_timeout():
    transport = RecordingHttpTransport()
    stt = HttpSTT(
        HttpSTTConfig(endpoint="http://127.0.0.1:9/stt", timeout_s=5.0),
        transport=transport,
    )

    assert stt.transcribe(
        b"pc", format=CANONICAL_AUDIO_FORMAT, cancel=CancelToken(), timeout_s=2.0
    ) == "follow-up transcript"
    assert len(transport.calls) == 1
    assert transport.calls[0]["timeout_s"] == 2.0


def test_direct_http_stt_cancellation_prevents_request():
    transport = RecordingHttpTransport()
    stt = HttpSTT(
        HttpSTTConfig(endpoint="http://127.0.0.1:9/stt", timeout_s=5.0),
        transport=transport,
    )
    token = CancelToken()
    token.cancel()

    with pytest.raises(CancelledError):
        stt.transcribe(
            b"pc", format=CANONICAL_AUDIO_FORMAT, cancel=token, timeout_s=2.0
        )
    assert transport.calls == []


def test_audio_follow_up_bypasses_wake_within_deadline():
    clock = FakeClock()
    stt = FakeSTT("follow up")
    agent = FakeAgent("ok")
    core = make_core(
        config=ConversationConfig(wake_phrase="hey"),
        clock=clock,
        playback=FakePlayback(finished=True),
        agent=agent,
        stt=stt,
    )
    assert core.process_text("hey first").accepted
    assert core.process_audio(AudioSegment(b"pc", CANONICAL_AUDIO_FORMAT, 0.1)).accepted
    assert agent.calls[-1][0] == "follow up"


def test_process_audio_rejects_without_stt_or_noncanonical_audio():
    core = make_core()
    assert not core.process_audio(AudioSegment(b"pc", CANONICAL_AUDIO_FORMAT, 0.1)).accepted
    noncanonical = AudioSegment(b"pc", CANONICAL_AUDIO_FORMAT.__class__(8000, 1, 2), 0.1)
    core = make_core(stt=FakeSTT())
    result = core.process_audio(noncanonical)
    assert not result.accepted
    assert "format" in (result.reason or "")


def test_empty_audio_is_rejected_without_starting_playback():
    class EmptyTTS(FakeTTS):
        def synthesize(self, text, *, cancel):
            return AudioSegment(b"", CANONICAL_AUDIO_FORMAT, 0.0)

    playback = FakePlayback()
    core = make_core(tts=EmptyTTS(), playback=playback)
    result = core.process_text("hello")
    assert not result.accepted
    assert result.reason == "empty-audio"
    assert playback.starts == []


def test_noncanonical_tts_output_is_rejected_closed():
    class BadTTS(FakeTTS):
        def synthesize(self, text, *, cancel):
            return AudioSegment(b"pc", CANONICAL_AUDIO_FORMAT.__class__(8000, 1, 2), 0.1)

    core = make_core(tts=BadTTS())
    result = core.process_text("hello")
    assert not result.accepted
    assert core.history()[-1] == Message("assistant", "reply")


def test_blocking_fake_playback_has_fast_stopper_and_no_auto_listen():
    playback = FakePlayback(finished=False)
    core = make_core(playback=playback)
    assert core.process_text("hello").state == "speaking"
    assert core.interrupt() is True
    assert playback.handles[0].stop_event.is_set()
    assert core.state() == "cancelled"
    assert len(playback.starts) == 1


def test_api_import_and_core_have_no_external_io_modules():
    import voice_layer.api as api
    import voice_layer.core as core_module

    assert hasattr(api, "CancelToken")
    assert hasattr(core_module, "ConversationCore")
    assert "socket" not in api.__dict__
    assert "urllib" not in core_module.__dict__
    assert "subprocess" not in core_module.__dict__
