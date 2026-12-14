# open-voice-assistant

[English](README.md) · [简体中文](README.zh-CN.md) · [Español](README.es.md) · **Français** · [Русский](README.ru.md) · [العربية](README.ar.md)

Ajoutez des fonctions vocales à un agent existant avec `voice-layer`. Connectez des fonctions de rappel Python ou des points de terminaison compatibles avec OpenAI. Il n’est pas nécessaire d’installer Hermes.

## Installation

Utilisez Python 3.10 ou une version ultérieure. Depuis le répertoire des sources (sous Windows, activez l’environnement avec `.venv\Scripts\activate`) :

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --no-deps .
voice-layer doctor --json
voice-layer selftest
```

Installation à partir d’un fichier wheel : `python -m pip install --no-index voice_layer-0.1.0-py3-none-any.whl`. Le paquet de base n’a aucune dépendance externe. Construisez-le avec `uv build --wheel --offline`. Pour les interfaces facultatives d’accès aux périphériques, installez `python -m pip install ".[audio]"` à partir des sources. PortAudio et une autorisation d’accès au microphone peuvent également être nécessaires.

## Essai sans périphériques ni identifiants

```sh
voice-layer run --text "What is the capital of France?" --offline --no-playback
voice-layer run --mic --no-playback
python examples/sdk_callback.py --offline --input text --no-playback
python examples/http_agent.py
```

La CLI utilise un **microphone simulé** et des réponses synthétiques, sans faire appel à des modèles ni à des périphériques réels. Le dernier exemple teste les trois adaptateurs HTTP sur l’interface de bouclage. Les exemples sont inclus dans l’archive des sources.

Pour décoder un fichier, exécutez `voice-layer run --audio question.wav --offline --no-playback` avec votre propre fichier WAV PCM non compressé (8 MiB maximum, mono/stéréo, 8–48 kHz, 8/16/24/32 bits). La transcription hors ligne est simulée. La sortie est au format PCM16 signé, mono, à 16 kHz, avec l’octet de poids faible en premier.

## Effectuer un échange réel en local

Démarrez [mlx-asr-server](https://github.com/5sfpvbg9c8-ops/mlx-asr-server) sur un Mac équipé d’une puce Apple Silicon, lancez Ollama en vous assurant que `gemma3:12b` est disponible et installez `espeak-ng`. Vous pouvez aussi utiliser d’autres points de terminaison compatibles et votre propre modèle. Enregistrez le code suivant sous le nom `talk.py` dans le même répertoire que le fichier `question.wav` contenant un court enregistrement en anglais, puis exécutez `python talk.py`. Le programme affiche la transcription, la réponse et le nombre d’octets de son synthétisé sans lire l’audio.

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

Au démarrage à froid, un modèle local peut dépasser le délai d’attente HTTP par défaut de 10 secondes. L’exemple accorde 30 secondes à chaque adaptateur HTTP, indépendamment du délai de poursuite de la conversation. La synthèse vocale par commande locale n’accepte que `espeak` ou `espeak-ng` dans votre `PATH` de confiance. Pour le mandarin, utilisez `extra_args=("-v", "cmn")`. Pour les autres voix, vous pouvez utiliser `HttpTTS` avec un point de terminaison `/v1/audio/speech` compatible prenant en charge le format WAV.

## Utiliser votre propre code

Remplacez l’adaptateur de dialogue par une instance de `CallbackAgent` issue de `voice_layer.adapters.agent`. Sa fonction de rappel reçoit le texte actuel et les messages précédents et doit renvoyer du texte brut. Par exemple, `CallbackAgent(lambda text, history: my_agent.answer(text))` délègue la génération des réponses à votre application. Utilisez un cœur par conversation. Par défaut, l’historique est conservé en mémoire et limité à 8 échanges et 4000 caractères. Appelez `core.reset()` pour l’effacer ou `core.interrupt()` pour annuler un échange en cours. L’annulation ne peut pas revenir sur une action déjà effectuée par votre agent.

Pour exiger une phrase d’activation, définissez `ConversationConfig(wake_phrase="assistant", stop_phrases=("stop", "cancel"))`. La phrase est vérifiée **après** la transcription, et non au niveau du microphone. Pendant le délai de poursuite de la conversation, vous pouvez omettre la phrase d’activation. Le système de reconnaissance vocale peut recevoir le son même en l’absence de phrase d’activation.

Pour traiter le son en direct, intégrez `SoundDeviceSource`, `PcmVad` et `SoundDeviceSink` de `voice_layer.audio` à votre application. Vous gérez le choix des périphériques, le consentement à l’enregistrement et le moment où l’écoute reprend. Avec des trames de 20 ms, `PcmVad(end_silence_frames=20, max_duration_s=15)` autorise des pauses de 400 ms au lieu des 240 ms par défaut et porte la durée maximale d’un segment de 2.5 à 15 secondes. Adaptez ce réglage à la personne qui parle. Des seuils de silence plus longs peuvent retarder la réponse.

## Connecter un agent existant

Commencez avec un agent disposant de privilèges restreints et posez une question anodine. Les requêtes vocales peuvent déclencher l’exécution d’outils réels. Les phrases d’activation ne constituent pas un moyen d’authentification.

| Passerelle | Point de terminaison de dialogue sur la même machine | ID du modèle |
|---|---|---|
| [Hermes Agent](https://hermes-agent.nousresearch.com/docs/user-guide/features/api-server) | `http://127.0.0.1:8642/v1/chat/completions` | `hermes-agent` |
| [OpenClaw](https://docs.openclaw.ai/gateway/openai-http-api) | `http://127.0.0.1:18789/v1/chat/completions` | `openclaw/default` |

Il s’agit d’exemples d’utilisation des protocoles fondés sur la documentation des passerelles, et non de plugins natifs. Dans Hermes, activez le serveur API avec `API_SERVER_ENABLED=true` et configurez `API_SERVER_KEY`. Dans OpenClaw, activez `gateway.http.endpoints.chatCompletions.enabled` et vérifiez le mode d’authentification de la passerelle. Conservez les jetons d’accès Bearer dans des variables d’environnement, jamais dans un fichier de configuration partagé. Aucune des deux passerelles n’est nécessaire pour une fonction de rappel Python.

Définissez `endpoint` sur l’URL complète du point de terminaison de dialogue et `api_key_env` sur le nom de la variable contenant le jeton d’accès Bearer. L’adaptateur transmet l’historique des messages sans se rattacher à une session de bureau existante. Il attend une réponse en texte brut, et non des données d’appel d’outil.

## Confidentialité et vérification

Aucun poids de modèle, échantillon audio ou paramètre personnel n’est fourni. Les destinations HTTP hors de l’interface de bouclage exigent HTTPS et `allow_remote=True`. Ne les activez que si vous souhaitez partager le son ou le texte correspondant. Vérifiez les politiques de journalisation et de conservation des données de chaque service que vous connectez.

La suite de tests hors ligne utilise des entrées synthétiques, des périphériques simulés et des échanges HTTP sur l’interface de bouclage. Des vérifications locales distinctes ont été effectuées avec des questions synthétisées en anglais et en mandarin, MLX, Ollama et eSpeak NG, sans lecture audio. Les microphones et haut-parleurs physiques, les passerelles distantes et les services payants n’ont pas été testés. Exécutez `python -m pytest -q` depuis le répertoire des sources avec pytest installé.

## Licence

[MIT](LICENSE). Les services et modèles connectés ont leurs propres conditions d’utilisation.
