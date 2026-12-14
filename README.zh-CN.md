# open-voice-assistant

[English](README.md) · **简体中文** · [Español](README.es.md) · [Français](README.fr.md) · [Русский](README.ru.md) · [العربية](README.ar.md)

使用 `voice-layer` 为现有智能体添加语音功能。可接入 Python 回调或兼容 OpenAI 的端点。无需安装 Hermes。

## 安装

使用 Python 3.10 或更高版本。在源码目录下执行以下操作（Windows 下使用 `.venv\Scripts\activate` 激活环境）：

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --no-deps .
voice-layer doctor --json
voice-layer selftest
```

安装 Wheel 包：`python -m pip install --no-index voice_layer-0.1.0-py3-none-any.whl`。基础包无外部依赖。使用 `uv build --wheel --offline` 构建。如需可选的设备封装模块，请从源码安装 `python -m pip install ".[audio]"`。可能还需要 PortAudio 和麦克风访问权限。

## 无需设备或凭据即可试用

```sh
voice-layer run --text "What is the capital of France?" --offline --no-playback
voice-layer run --mic --no-playback
python examples/sdk_callback.py --offline --input text --no-playback
python examples/http_agent.py
```

CLI 使用**模拟麦克风**和合成回复，不调用真实模型或设备。最后一个示例通过回环地址测试全部三个 HTTP 适配器。源码压缩包中包含这些示例。

要解码文件，请运行 `voice-layer run --audio question.wav --offline --no-playback`，并使用你自己的未压缩 PCM WAV 文件（最大 8 MiB，单声道或立体声，8–48 kHz，8/16/24/32 位）。离线转写结果为模拟数据。输出为 16 kHz 单声道有符号小端序 PCM16。

## 在本地运行一轮真实对话

在搭载 Apple Silicon 的 Mac 上启动 [mlx-asr-server](https://github.com/5sfpvbg9c8-ops/mlx-asr-server)，运行 Ollama 并确保 `gemma3:12b` 可用，然后安装 `espeak-ng`。也可以改用兼容的端点和自己的模型。将以下内容保存为 `talk.py`，与一段简短的英语音频 `question.wav` 放在同一目录下，然后运行 `python talk.py`。程序会打印转写文本、回复和合成音频的字节数，不会播放音频。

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

本地模型冷启动时可能超过默认的 10 秒 HTTP 超时时限。示例为每个 HTTP 适配器分别设置了 30 秒的超时时限，与连续对话窗口相互独立。通过本地命令进行语音合成时，仅接受 `espeak` 或 `espeak-ng`，且这两个命令必须位于你信任的 `PATH` 中。普通话请使用 `extra_args=("-v", "cmn")`。其他音色可使用 `HttpTTS` 搭配兼容的 `/v1/audio/speech` WAV 端点。

## 使用自己的代码

将聊天适配器替换为 `CallbackAgent`，它来自 `voice_layer.adapters.agent`。其回调接收当前文本和历史消息，且必须返回纯文本。例如，`CallbackAgent(lambda text, history: my_agent.answer(text))` 将回复交由你的应用生成。每个会话使用一个独立的核心实例。历史记录默认保存在内存中，最多保留 8 轮对话，总计不超过 4000 个字符。调用 `core.reset()` 可清空历史记录，调用 `core.interrupt()` 可取消当前轮对话。取消操作无法撤销智能体已执行的动作。

如需强制使用唤醒词，请设置 `ConversationConfig(wake_phrase="assistant", stop_phrases=("stop", "cancel"))`。唤醒词检查在转写**之后**进行，不在麦克风端进行。在连续对话窗口内可省略唤醒词。即使音频中没有唤醒词，语音识别服务也可能收到音频。

如需处理实时音频，请在自己的应用中接入 `SoundDeviceSource`、`PcmVad` 和 `SoundDeviceSink`，它们均来自 `voice_layer.audio`。由你选择设备、征得录音同意并决定何时恢复监听。帧长为 20 ms 时，`PcmVad(end_silence_frames=20, max_duration_s=15)` 将允许的停顿时长从默认的 240 ms 延长至 400 ms，并将音频片段的时长上限从 2.5 秒提高到 15 秒。请根据说话人的习惯调整参数。静音阈值越长，回复可能越迟。

## 接入现有智能体

请先使用低权限智能体，提出一个无害的问题。语音请求可能触发真实的工具调用。唤醒词不能用于身份验证。

| 网关 | 本机聊天端点 | 模型 ID |
|---|---|---|
| [Hermes Agent](https://hermes-agent.nousresearch.com/docs/user-guide/features/api-server) | `http://127.0.0.1:8642/v1/chat/completions` | `hermes-agent` |
| [OpenClaw](https://docs.openclaw.ai/gateway/openai-http-api) | `http://127.0.0.1:18789/v1/chat/completions` | `openclaw/default` |

这些是基于网关文档的协议示例，并非原生插件。在 Hermes 中，使用 `API_SERVER_ENABLED=true` 启用 API 服务器并配置 `API_SERVER_KEY`。在 OpenClaw 中，启用 `gateway.http.endpoints.chatCompletions.enabled` 并检查网关的身份验证模式。将 Bearer 凭据保存在环境变量中，切勿写入共享配置文件。使用 Python 回调时无需上述任何网关。

将 `endpoint` 设为完整的聊天 URL，将 `api_key_env` 设为存储 Bearer 凭据的变量名。适配器会传递历史消息，不会接入现有的桌面会话。它要求返回纯文本回复，不接受工具调用载荷。

## 隐私与验证

项目未附带任何模型权重、音频样本或个人设置。访问非回环地址的 HTTP 端点必须使用 HTTPS 和 `allow_remote=True`。仅在你确实打算共享相应音频或文本时才启用这些端点。请检查所接入的每项服务的日志记录和数据保留政策。

离线测试套件使用合成输入、模拟设备和回环 HTTP 连接。另行开展的本地检查使用了通过语音合成生成的英语和普通话问题，以及 MLX、Ollama 和 eSpeak NG，未播放音频。未测试实体麦克风、扬声器、远程网关和付费服务。安装 pytest 后，在源码目录下运行 `python -m pytest -q`。

## 许可证

[MIT](LICENSE)。所接入的服务和模型各有其适用条款。
