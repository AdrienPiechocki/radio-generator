"""Client d'un serveur de synthèse vocale personnalisé (HTTP), optionnel.

Actif seulement si la variable d'environnement VOIX_URL est définie (ex. http://IP_DU_PC:8123) ;
sinon les générateurs utilisent edge-tts. Aucune voix ni aucun modèle ne sont fournis avec ce dépôt.
Le serveur répond à POST /tts {"text"} par {"wav_b64", "phrases": [{"texte", "debut", "fin"}]}.
"""
import base64
import io
import json
import os
import re
import urllib.error
import urllib.request
import wave

TIMEOUT = 1800  # secondes, pour un bloc de texte
CUE_MAX_CHARS = 90  # longueur maximale d'un sous-titre


def enabled() -> bool:
    return bool(os.getenv("VOIX_URL", "").strip())


def synthesize(text: str) -> tuple[bytes, list[dict]]:
    """Un WAV et les phrases horodatées. Échoue franchement si le serveur est injoignable."""
    url = os.environ["VOIX_URL"].strip().rstrip("/")
    request = urllib.request.Request(
        f"{url}/tts", data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            data = json.load(response)
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise RuntimeError(f"Serveur de voix injoignable ({url}) : {error}") from error
    return base64.b64decode(data["wav_b64"]), data["phrases"]


class WavWriter:
    """Écrit un vrai WAV en mettant bout à bout les réponses du serveur."""

    def __init__(self, path: str):
        self._path = path
        self._wav: wave.Wave_write | None = None
        self._frames = 0
        self._rate = 24000

    @property
    def seconds(self) -> float:
        return self._frames / self._rate

    def add(self, wav_bytes: bytes) -> float:
        """Ajoute un WAV ; renvoie l'instant (en secondes) où il commence."""
        start = self.seconds
        with wave.open(io.BytesIO(wav_bytes)) as source:
            if self._wav is None:
                self._rate = source.getframerate()
                self._wav = wave.open(self._path, "wb")
                self._wav.setnchannels(source.getnchannels())
                self._wav.setsampwidth(source.getsampwidth())
                self._wav.setframerate(self._rate)
            self._wav.writeframes(source.readframes(source.getnframes()))
            self._frames += source.getnframes()
        return start

    def silence(self, seconds: float) -> None:
        if self._wav is not None:
            count = int(seconds * self._rate)
            self._wav.writeframes(bytes(count * self._wav.getsampwidth() * self._wav.getnchannels()))
            self._frames += count

    def close(self) -> None:
        if self._wav is not None:
            self._wav.close()


def _wrap(text: str) -> list[str]:
    """Coupe un morceau trop long entre deux mots, en parts égales."""
    if len(text) <= CUE_MAX_CHARS:
        return [text]
    count = -(-len(text) // CUE_MAX_CHARS)
    words, lines, current = text.split(), [], ""
    for word in words:
        if current and len(current) + len(word) + 1 > len(text) / count + 8:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    return lines + [current]


def cues(phrases: list[dict], offset: float) -> list[tuple[float, float, str]]:
    """Sous-titres : chaque phrase est coupée aux virgules en morceaux courts, répartis au prorata des lettres."""
    result = []
    for phrase in phrases:
        pieces, current = [], ""
        for part in re.split(r"(?<=[,;:])\s+", phrase["texte"].strip()):
            if current and len(current) + len(part) + 1 > CUE_MAX_CHARS:
                pieces.append(current)
                current = part
            else:
                current = f"{current} {part}".strip()
        pieces.append(current)
        pieces = [chunk for piece in pieces for chunk in _wrap(piece)]
        total = sum(len(p) for p in pieces) or 1
        start = offset + phrase["debut"]
        span = phrase["fin"] - phrase["debut"]
        for piece in pieces:
            end = start + span * len(piece) / total
            result.append((start, end, piece))
            start = end
    return result


def _time(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3_600_000:02}:{ms // 60_000 % 60:02}:{ms // 1000 % 60:02}.{ms % 1000:03}"


def write_vtt(path: str, all_cues: list[tuple[float, float, str]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for index, (start, end, text) in enumerate(all_cues, 1):
            f.write(f"{index}\n{_time(start)} --> {_time(end)}\n{text}\n\n")
