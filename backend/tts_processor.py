from __future__ import annotations

import base64
import json

import httpx

from config import LUXIA_API_KEY


LANGUAGE_CODES = {
    "English": "en-US",
    "Korean": "ko-KR",
    "Spanish": "es-ES",
    "French": "fr-FR",
    "German": "de-DE",
    "Japanese": "ja-JP",
    "Chinese": "cmn-CN",
    "Hindi": "hi-IN",
    "Bengali": "bn-IN",
    "Arabic": "ar-XA",
}


class TTSProcessor:
    def __init__(self):
        self.is_available = bool(LUXIA_API_KEY)
        self.provider_name = "luxia_google_tts" if self.is_available else "unavailable"

    def synthesize(self, text: str, language: str) -> dict[str, str]:
        if not text.strip():
            raise ValueError("No text provided for speech synthesis.")
        if not self.is_available:
            raise RuntimeError("LUXIA_API_KEY is not configured for API-based speech.")

        lang_code = LANGUAGE_CODES.get(language, "en-US")
        try:
            response = httpx.post(
                "https://bridge.luxiacloud.com/tts/google-cloud/audio/speech",
                headers={
                    "apikey": LUXIA_API_KEY,
                    "Content-Type": "application/json",
                },
                json={
                    "input": {"text": text},
                    "voice": {
                        "languageCode": lang_code,
                        "ssmlGender": "FEMALE",
                    },
                    "audioConfig": {
                        "audioEncoding": "MP3",
                    },
                },
                timeout=90.0,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400:
                raise RuntimeError(
                    f"Luxia Google TTS rejected the request for {language} ({lang_code}). "
                    "This usually means that language code or voice settings need adjustment for this language."
                ) from exc
            raise
        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            raise RuntimeError("Luxia Google TTS returned a non-JSON response.") from exc

        audio_content = payload.get("audioContent")
        if not audio_content:
            raise RuntimeError("Luxia Google TTS did not return audioContent.")

        try:
            audio_bytes = base64.b64decode(audio_content)
        except Exception as exc:
            raise RuntimeError("Luxia Google TTS returned invalid audioContent.") from exc

        return {
            "audio_base64": base64.b64encode(audio_bytes).decode("utf-8"),
            "mime_type": "audio/mpeg",
            "provider": self.provider_name,
            "voice": "FEMALE",
            "language": lang_code,
        }
