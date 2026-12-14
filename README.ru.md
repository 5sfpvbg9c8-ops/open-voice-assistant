# open-voice-assistant

[English](README.md) · [简体中文](README.zh-CN.md) · [Español](README.es.md) · [Français](README.fr.md) · **Русский** · [العربية](README.ar.md)

Добавьте голосовые функции в существующий агент с помощью `voice-layer`. Подключите функции обратного вызова Python или совместимые с OpenAI конечные точки. Устанавливать Hermes не требуется.

## Установка

Используйте Python 3.10 или новее. В каталоге исходного кода выполните следующие действия (в Windows для активации используйте `.venv\Scripts\activate`):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --no-deps .
voice-layer doctor --json
voice-layer selftest
```

Установка из wheel-пакета: `python -m pip install --no-index voice_layer-0.1.0-py3-none-any.whl`. У базового пакета нет внешних зависимостей. Для сборки используйте `uv build --wheel --offline`. Если нужны дополнительные обёртки для устройств, установите `python -m pip install ".[audio]"` из исходного кода. Также могут потребоваться PortAudio и разрешение на доступ к микрофону.

## Пробный запуск без устройств и учётных данных

```sh
voice-layer run --text "What is the capital of France?" --offline --no-playback
voice-layer run --mic --no-playback
python examples/sdk_callback.py --offline --input text --no-playback
python examples/http_agent.py
```

CLI использует **имитацию микрофона** и синтетические ответы без подключения реальных моделей и устройств. Последний пример проверяет все три HTTP-адаптера через петлевой интерфейс. Примеры входят в архив исходного кода.

Для декодирования файла запустите `voice-layer run --audio question.wav --offline --no-playback` со своим несжатым файлом PCM WAV (не более 8 МиБ, моно/стерео, 8–48 кГц, 8/16/24/32 бита). В автономном режиме результат распознавания имитируется. На выходе получается монофонический PCM16 со знаком, порядком байтов от младшего к старшему и частотой дискретизации 16 кГц.

## Один цикл диалога с реальными локальными моделями

Запустите [mlx-asr-server](https://github.com/5sfpvbg9c8-ops/mlx-asr-server) на Mac с Apple Silicon, запустите Ollama с доступной моделью `gemma3:12b` и установите `espeak-ng`. Можно также использовать другие совместимые конечные точки и собственную модель. Сохраните следующий код в файле `talk.py` рядом с файлом `question.wav` с короткой записью речи на английском языке, затем запустите `python talk.py`. Программа выведет распознанный текст, ответ и количество байтов синтезированного аудио без воспроизведения звука.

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

При холодном запуске локальной модели время ожидания HTTP-ответа может превысить стандартные 10 секунд. В примере каждому HTTP-адаптеру отводится 30 секунд независимо от длительности окна продолжения диалога. Для синтеза речи с помощью локальной команды допускаются только `espeak` или `espeak-ng` из доверенного `PATH`. Для речи на путунхуа используйте `extra_args=("-v", "cmn")`. Для других голосов можно использовать `HttpTTS` с совместимой конечной точкой `/v1/audio/speech`, возвращающей аудио в формате WAV.

## Использование собственного кода

Замените адаптер чата на `CallbackAgent` из `voice_layer.adapters.agent`. Его функция обратного вызова получает текущий текст и предыдущие сообщения и должна возвращать обычный текст. Например, `CallbackAgent(lambda text, history: my_agent.answer(text))` поручает формирование ответов вашему приложению. Используйте отдельный экземпляр ядра для каждого диалога. По умолчанию история хранится в памяти и ограничена 8 циклами диалога и 4000 символами. Вызовите `core.reset()`, чтобы очистить историю, или `core.interrupt()`, чтобы отменить текущий цикл. Отмена цикла не отменяет уже выполненных агентом действий.

Чтобы сделать фразу активации обязательной, задайте `ConversationConfig(wake_phrase="assistant", stop_phrases=("stop", "cancel"))`. Проверка фразы выполняется **после** распознавания речи, а не на уровне микрофона. Пока открыто окно продолжения диалога, фразу активации можно опускать. Аудио может поступать в систему распознавания речи даже при отсутствии фразы активации.

Для работы со звуком в реальном времени подключите в своём приложении `SoundDeviceSource`, `PcmVad` и `SoundDeviceSink` из `voice_layer.audio`. Вы выбираете устройства, отвечаете за получение согласия на запись и определяете, когда возобновить прослушивание. При длительности кадра 20 мс настройка `PcmVad(end_silence_frames=20, max_duration_s=15)` допускает паузы в 400 мс вместо стандартных 240 мс и увеличивает предельную длительность сегмента с 2.5 до 15 секунд. Подберите параметры с учётом особенностей речи говорящего. Увеличение порога длительности тишины может задержать ответ.

## Подключение существующего агента

Начните с агента с ограниченными правами и задайте безобидный вопрос. Голосовые запросы могут привести к вызову реальных инструментов. Фразы активации не служат средством аутентификации.

| Шлюз | Конечная точка чата на том же компьютере | ID модели |
|---|---|---|
| [Hermes Agent](https://hermes-agent.nousresearch.com/docs/user-guide/features/api-server) | `http://127.0.0.1:8642/v1/chat/completions` | `hermes-agent` |
| [OpenClaw](https://docs.openclaw.ai/gateway/openai-http-api) | `http://127.0.0.1:18789/v1/chat/completions` | `openclaw/default` |

Это примеры взаимодействия по протоколу на основе документации шлюзов, а не встроенные плагины. В Hermes включите API-сервер с помощью `API_SERVER_ENABLED=true` и настройте `API_SERVER_KEY`. В OpenClaw включите `gateway.http.endpoints.chatCompletions.enabled` и проверьте режим аутентификации шлюза. Храните Bearer-токены в переменных окружения и никогда не помещайте их в общий файл конфигурации. Для функции обратного вызова Python не нужен ни один из этих шлюзов.

В `endpoint` укажите полный URL чата, а в `api_key_env` — имя переменной, содержащей Bearer-токен. Адаптер передаёт историю сообщений и не подключается к существующему сеансу настольного приложения. В ответ он ожидает обычный текст, а не данные для вызова инструмента.

## Конфиденциальность и проверка

В комплект не входят веса моделей, образцы аудио и личные настройки. Для HTTP-адресов за пределами петлевого интерфейса требуются HTTPS и `allow_remote=True`. Разрешайте обращения к таким адресам, только если намерены передавать соответствующие аудиоданные или текст. Изучите правила ведения журналов и хранения данных каждого подключаемого сервиса.

В автономном наборе тестов используются синтетические входные данные, имитации устройств и HTTP через петлевой интерфейс. В отдельных локальных проверках без воспроизведения звука использовались синтезированные вопросы на английском языке и путунхуа, MLX, Ollama и eSpeak NG. Физические микрофоны, динамики, удалённые шлюзы и платные сервисы не тестировались. Установите pytest и запустите `python -m pytest -q` из каталога исходного кода.

## Лицензия

[MIT](LICENSE). Для подключаемых сервисов и моделей действуют собственные условия использования.
