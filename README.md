# open-voice-assistant

**English** · [简体中文](README.zh-CN.md) · [Español](README.es.md) · [Français](README.fr.md) · [Русский](README.ru.md) · [العربية](README.ar.md)

Add speech to an existing agent with `voice-layer`. Connect Python callbacks or OpenAI-compatible endpoints. No Hermes installation is required.

## Install

Use Python 3.10 or newer. From the source directory (Windows: activate with `.venv\Scripts\activate`):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --no-deps .
voice-layer doctor --json
voice-layer selftest
```

Wheel installation: `python -m pip install --no-index voice_layer-0.1.0-py3-none-any.whl`. The base package has no external dependencies. Build with `uv build --wheel --offline`. For optional device wrappers install `python -m pip install ".[audio]"` from source. PortAudio and microphone permission may also be required.

## Try it without devices or credentials

```sh
voice-layer run --text "What is the capital of France?" --offline --no-playback
voice-layer run --mic --no-playback
python examples/sdk_callback.py --offline --input text --no-playback
python examples/http_agent.py
```

The CLI uses a **simulated microphone** and synthetic replies, not live models or devices. The last example tests all three HTTP adapters on loopback. Examples ship in the source archive.

For file decoding, run `voice-layer run --audio question.wav --offline --no-playback` with your own uncompressed PCM WAV (8 MiB maximum, mono/stereo, 8–48 kHz, 8/16/24/32 bits). The offline transcript is simulated. Output is mono signed little-endian PCM16 at 16 kHz.

## Run a real local turn

Start [mlx-asr-server](https://github.com/5sfpvbg9c8-ops/mlx-asr-server) on an Apple Silicon Mac, run Ollama with `gemma3:12b` available, and install `espeak-ng`. Alternatively, substitute compatible endpoints and your own model. Save the following as `talk.py` next to a short English `question.wav`, then run `python talk.py`. It prints the transcript, reply and synthesized byte count without playing audio.

```python
from pathlib import Path
from voice_layer.adapters.agent import OpenAICompatibleAgent, OpenAICompatibleConfig
from voice_layer.adapters.http import HttpSTT, HttpSTTConfig
from voice_layer.adapters.tts import LocalCommandTTS, LocalCommandTTSConfig, wav_to_canonical
from voice_layer.core import ConversationCore, ConversationConfig

class InMemory:
    def start(self, chunks, *, format, cancel):
        self.pcm = b"".join(chunks)
        return self
    def done(self): return True
    def wait(self, timeout_s=None): return True
    def stop(self): pass

sink = InMemory()
core = ConversationCore(
    stt=HttpSTT(HttpSTTConfig(
        endpoint="http://127.0.0.1:11437/v1/audio/transcriptions",
        audio_field="file", timeout_s=30)),
    agent=OpenAICompatibleAgent(OpenAICompatibleConfig(
        endpoint="http://127.0.0.1:11434/v1/chat/completions",
        model="gemma3:12b", timeout_s=30)),
    tts=LocalCommandTTS(LocalCommandTTSConfig(
        command="espeak-ng", extra_args=("-v", "en"))),
    playback=sink,
    config=ConversationConfig(follow_up_timeout_s=8),
)
with Path("question.wav").open("rb") as source:
    audio = wav_to_canonical(source.read(8 * 1024 * 1024 + 1))
turn = core.process_audio(audio)
if not turn.accepted:
    raise RuntimeError(turn.reason)
print(turn.transcript, turn.reply, len(sink.pcm))
```

A cold local model can exceed the default 10-second HTTP timeout. The example gives each HTTP adapter 30 seconds, independently of the follow-up window. Local command synthesis accepts only `espeak` or `espeak-ng` on your trusted `PATH`. For Mandarin, use `extra_args=("-v", "cmn")`. Other voices can use `HttpTTS` with a compatible `/v1/audio/speech` WAV endpoint.

## Use your own code

Replace the chat adapter with a `CallbackAgent` from `voice_layer.adapters.agent`. Its callback receives the current text and previous messages and must return plain text. For example, `CallbackAgent(lambda text, history: my_agent.answer(text))` delegates replies to your application. Use one core per conversation. The default history is in memory, limited to 8 turns and 4000 characters. Call `core.reset()` to clear it or `core.interrupt()` to cancel an active turn. Cancellation cannot undo an action already taken by your agent.

To require a wake phrase, set `ConversationConfig(wake_phrase="assistant", stop_phrases=("stop", "cancel"))`. The phrase check happens **after** transcription, not on the microphone. During the follow-up window you can omit the wake phrase. Speech recognition may receive audio even when no wake phrase is present.

For live audio, connect `SoundDeviceSource`, `PcmVad` and `SoundDeviceSink` from `voice_layer.audio` in your own application. You control device selection, recording consent and when to resume listening. With 20 ms frames, `PcmVad(end_silence_frames=20, max_duration_s=15)` allows 400 ms pauses instead of the default 240 ms and raises the segment limit from 2.5 to 15 seconds. Tune it for the speaker. Longer silence thresholds can delay a reply.

## Connect an existing agent

Start with a low-privilege agent and a harmless question. Voice requests may trigger real tools. Wake phrases are not authentication.

| Gateway | Chat endpoint on the same machine | Model ID |
|---|---|---|
| [Hermes Agent](https://hermes-agent.nousresearch.com/docs/user-guide/features/api-server) | `http://127.0.0.1:8642/v1/chat/completions` | `hermes-agent` |
| [OpenClaw](https://docs.openclaw.ai/gateway/openai-http-api) | `http://127.0.0.1:18789/v1/chat/completions` | `openclaw/default` |

These are protocol examples based on the gateway documentation, not native plugins. In Hermes, enable the API server with `API_SERVER_ENABLED=true` and configure `API_SERVER_KEY`. In OpenClaw, enable `gateway.http.endpoints.chatCompletions.enabled` and check the gateway authentication mode. Keep bearer credentials in environment variables, never in a shared configuration file. Neither gateway is required for a Python callback.

Set `endpoint` to the full chat URL and `api_key_env` to the name of the variable holding the bearer credential. The adapter passes message history rather than attaching to an existing desktop session. It expects a plain text reply, not a tool-call payload.

## Privacy and verification

No model weights, audio samples or personal settings are bundled. Non-loopback HTTP destinations require HTTPS and `allow_remote=True`. Only enable them if you intend to share the corresponding audio or text. Check the logging and retention policies of every service you connect.

The offline suite uses synthetic input, mock devices and loopback HTTP. Separate local checks used synthesized English and Mandarin questions, MLX, Ollama and eSpeak NG without playback. Physical microphones, speakers, remote gateways and paid services were not tested. Run `python -m pytest -q` from the source directory with pytest installed.

## License

[MIT](LICENSE). Connected services and models have their own terms.
