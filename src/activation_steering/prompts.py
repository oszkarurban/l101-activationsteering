from __future__ import annotations

from typing import Mapping, Sequence

ChatMessage = dict[str, str]

SYSTEM_INSTRUCTION = (
    "Respond with only the letter of the correct answer (A, B, C, or D). "
    "Do not explain."
)

VALID_CHOICES: tuple[str, ...] = ("A", "B", "C", "D")


def build_messages(question: str, options: Mapping[str, str], prefix: str) -> list[ChatMessage]:
    options_str = " ".join(f"{label}) {text}" for label, text in options.items())
    user_content = f"{prefix}{question} Options:{options_str}"
    return [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": user_content},
    ]


def extract_answer(generations: Sequence[Mapping[str, str]]) -> str | None:
    if not generations:
        return None
    text = generations[0].get("generated_text", "").strip()
    if text and text[0] in VALID_CHOICES:
        return text[0]
    return None
