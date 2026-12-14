# open-voice-assistant

[English](README.md) · [简体中文](README.zh-CN.md) · **Español** · [Français](README.fr.md) · [Русский](README.ru.md) · [العربية](README.ar.md)

Añade funciones de voz a un agente existente con `voice-layer`. Conecta funciones de devolución de llamada de Python o endpoints compatibles con OpenAI. No es necesario instalar Hermes.

## Instalación

Usa Python 3.10 o una versión posterior. Desde el directorio del código fuente (en Windows, activa el entorno con `.venv\Scripts\activate`):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --no-deps .
voice-layer doctor --json
voice-layer selftest
```

Instalación con un paquete wheel: `python -m pip install --no-index voice_layer-0.1.0-py3-none-any.whl`. El paquete base no tiene dependencias externas. Genera el paquete con `uv build --wheel --offline`. Para usar las interfaces opcionales de dispositivos, instala `python -m pip install ".[audio]"` desde el código fuente. También podrían ser necesarios PortAudio y el permiso de acceso al micrófono.

## Prueba sin dispositivos ni credenciales

```sh
voice-layer run --text "What is the capital of France?" --offline --no-playback
voice-layer run --mic --no-playback
python examples/sdk_callback.py --offline --input text --no-playback
python examples/http_agent.py
```

La CLI usa un **micrófono simulado** y respuestas sintéticas, sin modelos ni dispositivos reales. El último ejemplo prueba los tres adaptadores HTTP mediante la interfaz de bucle local. Los ejemplos se incluyen en el archivo de código fuente.

Para decodificar archivos, ejecuta `voice-layer run --audio question.wav --offline --no-playback` con tu propio archivo WAV PCM sin comprimir (máximo 8 MiB, mono/estéreo, 8–48 kHz, 8/16/24/32 bits). La transcripción sin conexión es simulada. La salida es PCM16 mono con signo en formato little-endian a 16 kHz.

## Ejecuta un turno real en local

Inicia [mlx-asr-server](https://github.com/5sfpvbg9c8-ops/mlx-asr-server) en un Mac con Apple Silicon, ejecuta Ollama con `gemma3:12b` disponible e instala `espeak-ng`. También puedes usar endpoints compatibles y tu propio modelo. Guarda el siguiente código como `talk.py` junto a un archivo `question.wav` breve en inglés y ejecuta `python talk.py`. Se mostrarán la transcripción, la respuesta y el número de bytes sintetizados sin reproducir audio.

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

Un modelo local que arranca en frío puede superar el tiempo de espera HTTP predeterminado de 10 segundos. El ejemplo concede 30 segundos a cada adaptador HTTP, independientemente del intervalo para continuar la conversación. La síntesis mediante comandos locales solo admite `espeak` o `espeak-ng` en tu `PATH` de confianza. Para el mandarín, usa `extra_args=("-v", "cmn")`. Para otras voces, puedes usar `HttpTTS` con un endpoint WAV compatible con `/v1/audio/speech`.

## Usa tu propio código

Sustituye el adaptador de chat por un `CallbackAgent` de `voice_layer.adapters.agent`. Su función de devolución de llamada recibe el texto actual y los mensajes anteriores y debe devolver texto sin formato. Por ejemplo, `CallbackAgent(lambda text, history: my_agent.answer(text))` delega las respuestas en tu aplicación. Usa un núcleo por conversación. De forma predeterminada, el historial se guarda en memoria y se limita a 8 turnos y 4000 caracteres. Llama a `core.reset()` para borrarlo o a `core.interrupt()` para cancelar un turno activo. La cancelación no puede deshacer una acción que tu agente ya haya realizado.

Para exigir una frase de activación, configura `ConversationConfig(wake_phrase="assistant", stop_phrases=("stop", "cancel"))`. La frase se comprueba **después** de la transcripción, no en el micrófono. Durante el intervalo para continuar la conversación, puedes omitir la frase de activación. El sistema de reconocimiento de voz puede recibir audio incluso cuando no se pronuncia ninguna frase de activación.

Para usar audio en directo, conecta `SoundDeviceSource`, `PcmVad` y `SoundDeviceSink` de `voice_layer.audio` en tu propia aplicación. Tú controlas la selección de dispositivos, el consentimiento para grabar y cuándo reanudar la escucha. Con tramas de 20 ms, `PcmVad(end_silence_frames=20, max_duration_s=15)` permite pausas de 400 ms en lugar de los 240 ms predeterminados y aumenta el límite de duración de cada segmento de 2.5 a 15 segundos. Ajusta la configuración según el hablante. Los umbrales de silencio más largos pueden retrasar la respuesta.

## Conecta un agente existente

Empieza con un agente con pocos privilegios y una pregunta inocua. Las solicitudes de voz pueden activar herramientas reales. Las frases de activación no sirven como método de autenticación.

| Puerta de enlace | Endpoint de chat en el mismo equipo | ID del modelo |
|---|---|---|
| [Hermes Agent](https://hermes-agent.nousresearch.com/docs/user-guide/features/api-server) | `http://127.0.0.1:8642/v1/chat/completions` | `hermes-agent` |
| [OpenClaw](https://docs.openclaw.ai/gateway/openai-http-api) | `http://127.0.0.1:18789/v1/chat/completions` | `openclaw/default` |

Estos son ejemplos de uso del protocolo basados en la documentación de las puertas de enlace, no complementos nativos. En Hermes, habilita el servidor de la API con `API_SERVER_ENABLED=true` y configura `API_SERVER_KEY`. En OpenClaw, habilita `gateway.http.endpoints.chatCompletions.enabled` y comprueba el modo de autenticación de la puerta de enlace. Guarda las credenciales de tipo bearer en variables de entorno, nunca en un archivo de configuración compartido. Las funciones de devolución de llamada de Python no requieren ninguna de las dos puertas de enlace.

Asigna a `endpoint` la URL completa del chat y a `api_key_env` el nombre de la variable que contiene la credencial de tipo bearer. El adaptador envía el historial de mensajes en lugar de conectarse a una sesión de escritorio existente. Espera una respuesta en texto sin formato, no una estructura de datos para invocar una herramienta.

## Privacidad y verificación

No se incluyen pesos de modelos, muestras de audio ni ajustes personales. Los destinos HTTP fuera de la interfaz de bucle local requieren HTTPS y `allow_remote=True`. Habilítalos solo si tienes intención de compartir el audio o el texto correspondiente. Revisa las políticas de registro y conservación de datos de cada servicio que conectes.

El conjunto de pruebas sin conexión usa datos de entrada sintéticos, dispositivos simulados y HTTP mediante la interfaz de bucle local. En otras pruebas locales se usaron preguntas sintetizadas en inglés y mandarín, MLX, Ollama y eSpeak NG sin reproducir audio. No se probaron micrófonos ni altavoces físicos, puertas de enlace remotas ni servicios de pago. Ejecuta `python -m pytest -q` desde el directorio del código fuente con pytest instalado.

## Licencia

[MIT](LICENSE). Los servicios y modelos conectados tienen sus propias condiciones de uso.
