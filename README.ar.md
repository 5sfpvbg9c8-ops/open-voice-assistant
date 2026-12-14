# open-voice-assistant

[English](README.md) · [简体中文](README.zh-CN.md) · [Español](README.es.md) · [Français](README.fr.md) · [Русский](README.ru.md) · **العربية**

أضف إمكانات صوتية إلى وكيل قائم باستخدام `voice-layer`. اربط دوال رد النداء في Python أو نقاط نهاية متوافقة مع OpenAI. لا يلزم تثبيت Hermes.

## التثبيت

استخدم Python 3.10 أو إصدارًا أحدث. من مجلد المصدر (على Windows، فعّل البيئة باستخدام `.venv\Scripts\activate`):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --no-deps .
voice-layer doctor --json
voice-layer selftest
```

التثبيت من حزمة Wheel: `python -m pip install --no-index voice_layer-0.1.0-py3-none-any.whl`. لا تتطلب الحزمة الأساسية أي تبعيات خارجية. ابنِ الحزمة باستخدام `uv build --wheel --offline`. لتثبيت أغلفة الأجهزة الاختيارية، ثبّت `python -m pip install ".[audio]"` من المصدر. قد تحتاج أيضًا إلى PortAudio وإذن استخدام الميكروفون.

## جرّبه دون أجهزة أو بيانات اعتماد

```sh
voice-layer run --text "What is the capital of France?" --offline --no-playback
voice-layer run --mic --no-playback
python examples/sdk_callback.py --offline --input text --no-playback
python examples/http_agent.py
```

تستخدم CLI **ميكروفونًا محاكى** وردودًا اصطناعية، ولا تستخدم نماذج أو أجهزة فعلية. يختبر المثال الأخير محوّلات HTTP الثلاثة عبر واجهة الاسترجاع المحلية. الأمثلة مضمّنة في أرشيف المصدر.

لفك ترميز ملف، شغّل `voice-layer run --audio question.wav --offline --no-playback` باستخدام ملف PCM WAV غير مضغوط من اختيارك (بحد أقصى 8 MiB، أحادي القناة أو ثنائي القناة، 8–48 kHz، 8/16/24/32 بت). النص المفرّغ في وضع عدم الاتصال محاكى. الخرج بصيغة PCM16 أحادية القناة، بقيم ذات إشارة وبترتيب يبدأ بالبايت الأقل أهمية، بمعدل 16 kHz.

## نفّذ جولة حوار فعلية محليًا

شغّل [mlx-asr-server](https://github.com/5sfpvbg9c8-ops/mlx-asr-server) على جهاز Mac بمعالج Apple Silicon، وشغّل Ollama مع إتاحة `gemma3:12b`، وثبّت `espeak-ng`. يمكنك بدلًا من ذلك استخدام نقاط نهاية متوافقة ونموذجك الخاص. احفظ ما يلي باسم `talk.py` بجوار ملف `question.wav` قصير باللغة الإنجليزية، ثم شغّل `python talk.py`. يطبع البرنامج النص المفرّغ والرد وعدد بايتات الصوت المُركّب دون تشغيل الصوت.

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

قد يتجاوز النموذج المحلي عند بدء تشغيله من حالة باردة مهلة HTTP الافتراضية البالغة 10 ثوانٍ. يمنح المثال كل محوّل HTTP مهلة 30 ثانية مستقلة عن فترة متابعة الحوار. لا يقبل تركيب الكلام عبر الأوامر المحلية إلا `espeak` أو `espeak-ng` ضمن `PATH` الموثوق به لديك. للصينية المندرينية، استخدم `extra_args=("-v", "cmn")`. وللأصوات الأخرى، يمكنك استخدام `HttpTTS` مع نقطة نهاية WAV متوافقة مع `/v1/audio/speech`.

## استخدم شيفرتك الخاصة

استبدل محوّل الدردشة بـ `CallbackAgent` من `voice_layer.adapters.agent`. تتلقى دالة رد النداء الخاصة به النص الحالي والرسائل السابقة، ويجب أن تُرجع نصًا عاديًا. على سبيل المثال، يُسند `CallbackAgent(lambda text, history: my_agent.answer(text))` مهمة الرد إلى تطبيقك. استخدم نواة واحدة لكل محادثة. يُحفظ سجل المحادثة افتراضيًا في الذاكرة بحد أقصى 8 جولات و4000 حرف. استدعِ `core.reset()` لمسح السجل أو `core.interrupt()` لإلغاء جولة جارية. لا يمكن للإلغاء التراجع عن إجراء سبق أن نفّذه وكيلك.

لاشتراط عبارة تنبيه، اضبط `ConversationConfig(wake_phrase="assistant", stop_phrases=("stop", "cancel"))`. يجري التحقق من العبارة **بعد** تحويل الكلام إلى نص، وليس عند الميكروفون. يمكنك الاستغناء عن عبارة التنبيه خلال فترة متابعة الحوار. قد يتلقى نظام التعرّف على الكلام الصوت حتى في غياب عبارة التنبيه.

للصوت المباشر، اربط `SoundDeviceSource` و`PcmVad` و`SoundDeviceSink` من `voice_layer.audio` في تطبيقك الخاص. أنت تتحكم في اختيار الأجهزة والحصول على الموافقة على التسجيل وموعد استئناف الاستماع. عند استخدام إطارات مدتها 20 مللي ثانية، يسمح `PcmVad(end_silence_frames=20, max_duration_s=15)` بفترات صمت تبلغ 400 مللي ثانية بدلًا من المدة الافتراضية البالغة 240 مللي ثانية، ويرفع الحد الأقصى لمدة المقطع من 2.5 إلى 15 ثانية. اضبطه بما يناسب المتحدث. قد يؤدي رفع عتبة مدة الصمت إلى تأخير الرد.

## اربط وكيلًا قائمًا

ابدأ بوكيل محدود الصلاحيات وسؤال لا يترتب عليه ضرر. قد تؤدي الطلبات الصوتية إلى تشغيل أدوات فعلية. عبارات التنبيه ليست وسيلة للمصادقة.

| البوابة | نقطة نهاية الدردشة على الجهاز نفسه | معرّف النموذج |
|---|---|---|
| [Hermes Agent](https://hermes-agent.nousresearch.com/docs/user-guide/features/api-server) | `http://127.0.0.1:8642/v1/chat/completions` | `hermes-agent` |
| [OpenClaw](https://docs.openclaw.ai/gateway/openai-http-api) | `http://127.0.0.1:18789/v1/chat/completions` | `openclaw/default` |

هذه أمثلة على استخدام البروتوكول تستند إلى وثائق البوابتين، وليست إضافات أصلية. في Hermes، فعّل خادم API باستخدام `API_SERVER_ENABLED=true` واضبط `API_SERVER_KEY`. في OpenClaw، فعّل `gateway.http.endpoints.chatCompletions.enabled` وتحقّق من وضع المصادقة في البوابة. احتفظ ببيانات اعتماد Bearer في متغيرات البيئة، ولا تضعها أبدًا في ملف إعدادات مشترك. لا تحتاج دالة رد النداء في Python إلى أيّ من البوابتين.

اضبط `endpoint` على عنوان URL الكامل للدردشة و`api_key_env` على اسم المتغير الذي يحتوي على بيانات اعتماد Bearer. يمرّر المحوّل سجل الرسائل بدلًا من الاتصال بجلسة قائمة على سطح المكتب. ويتوقع ردًا بنص عادي، لا حمولة بيانات لاستدعاء أداة.

## الخصوصية والتحقق

لا تتضمن الحزمة أي أوزان للنماذج أو عينات صوتية أو إعدادات شخصية. تتطلب وجهات HTTP خارج واجهة الاسترجاع المحلية استخدام HTTPS و`allow_remote=True`. لا تفعّل هذه الوجهات إلا إذا كنت تنوي مشاركة الصوت أو النص المعنيّ. راجع سياسات تسجيل البيانات والاحتفاظ بها لدى كل خدمة تربطها.

تستخدم مجموعة الاختبارات التي تعمل دون اتصال مدخلات اصطناعية وأجهزة وهمية واتصالات HTTP عبر واجهة الاسترجاع المحلية. استُخدمت في اختبارات محلية منفصلة أسئلة بصوت مُركّب بالإنجليزية والصينية المندرينية، إلى جانب MLX وOllama وeSpeak NG، دون تشغيل الصوت. لم تُختبر الميكروفونات ومكبّرات الصوت الفعلية ولا البوابات البعيدة ولا الخدمات المدفوعة. شغّل `python -m pytest -q` من مجلد المصدر بعد تثبيت pytest.

## الترخيص

[MIT](LICENSE). للخدمات والنماذج المتصلة شروطها الخاصة.
