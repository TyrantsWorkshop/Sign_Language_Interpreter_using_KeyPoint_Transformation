"""
Convert sign word sequences into natural sentences with an optional
NVIDIA NIM LLM step and a deterministic fallback when the API is unavailable.
"""

from __future__ import annotations

from typing import Iterable

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, LLM_MODEL, LLM_MAX_TOKENS

SYSTEM_PROMPT = """You are an expert ASL (American Sign Language) interpreter and translator.

You receive sequences of ASL gloss tokens from a sign language recognition system.
ASL grammar rules:
- Topics come first: "STORE I GO BUY" = "I'm going to the store to buy something"
- Function words (a, the, is, am) are dropped
- Time markers at the start: "YESTERDAY I GO STORE"
- Negation: "I NOT LIKE" = "I don't like it"
- Uncertain words marked [?]: treat as best guesses

Your task:
1. Convert the ASL token sequence into a natural, grammatically correct sentence
2. If a target language is specified, translate the sentence into that language
3. Output ONLY the final sentence/translation — no explanation, no alternatives
"""


def _dedupe_pairs(words: Iterable[str], confidences: Iterable[float] | None = None) -> list[tuple[str, float | None]]:
    cleaned: list[tuple[str, float | None]] = []
    previous = None
    confidence_list = list(confidences) if confidences is not None else []

    for index, raw_word in enumerate(words):
        word = str(raw_word).strip()
        if not word:
            continue
        if word == previous:
            continue
        confidence = confidence_list[index] if index < len(confidence_list) else None
        cleaned.append((word, confidence))
        previous = word
    return cleaned


def _fallback_sentence(words: list[str], language: str) -> str:
    if not words:
        return "No signs detected to process."

    joined = " ".join(words).replace(" i ", " I ")
    joined = joined[0].upper() + joined[1:] if joined else ""

    if language.lower() != "english":
        return f"{joined}. (Translation unavailable: configure NVIDIA_API_KEY for {language} output.)"

    return joined if joined.endswith((".", "!", "?")) else f"{joined}."


class LLMProcessor:
    def __init__(self):
        self.history: list[dict[str, str]] = []
        self.max_history = 6
        self.is_available = bool(NVIDIA_API_KEY)
        self.provider_name = "nvidia_nim" if self.is_available else "fallback"
        self.client = None

        if self.is_available:
            self.client = OpenAI(
                base_url=NVIDIA_BASE_URL,
                api_key=NVIDIA_API_KEY,
            )

    def words_to_sentence(
        self,
        words: list[str],
        language: str = "English",
        confidences: list[float] | None = None,
    ) -> str:
        normalized_pairs = _dedupe_pairs(words, confidences)
        normalized_words = [word for word, _ in normalized_pairs]
        if not normalized_words:
            return "No signs detected to process."

        if confidences:
            annotated = [
                f"[?{word}]" if conf is not None and conf < 0.75 else word
                for word, conf in normalized_pairs
            ]
        else:
            annotated = normalized_words

        if not self.client:
            return _fallback_sentence(normalized_words, language)

        user_message = f"{' '.join(annotated)} | Target: {language}"
        self.history.append({"role": "user", "content": user_message})

        try:
            response = self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    *self.history,
                ],
                max_tokens=LLM_MAX_TOKENS,
                temperature=0.3,
                top_p=0.9,
            )
            reply = (response.choices[0].message.content or "").strip()
            if not reply:
                reply = _fallback_sentence(normalized_words, language)
        except Exception as exc:
            self.provider_name = "fallback"
            reply = _fallback_sentence(normalized_words, language)
            reply = f"{reply} (LLM unavailable: {exc.__class__.__name__})"

        self.history.append({"role": "assistant", "content": reply})
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history :]

        return reply

    def reset_context(self):
        self.history = []
