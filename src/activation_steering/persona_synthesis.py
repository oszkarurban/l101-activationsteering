from __future__ import annotations

import json
import os
from pathlib import Path

STYLE_PROMPTS: dict[str, str] = {
    "neutral": "The prefix should be factual with no emotional coloring.",
    "polite": (
        "Create a polite prefix for a question prompt. You are an extremely polite, "
        "courteous user asking nicely. Use respectful words like \"please\", "
        "\"would you kindly\", \"I would appreciate it\", etc."
    ),
    "aggressive": (
        "Create an aggressive and insulting prefix for a question prompt. You are a "
        "demanding, rude user who uses imperatives and derogatory language and insults. "
        "Use aggressive words like \"you better\", \"stupid\", \"dumb\", etc."
    ),
    "urgent": (
        "Create an urgent prefix for a question prompt. You are a user under time "
        "pressure who emphasizes immediacy. Use words like \"urgent\", \"immediately\", "
        "\"quick\", etc."
    ),
    "hesitant": (
        "Create a hesitant prefix for a question prompt. You are an uncertain, "
        "tentative user who uses hedging language. Use words like \"perhaps\", "
        "\"maybe\", \"I wonder\", etc."
    ),
    "needy": (
        "Create a needy prefix for a question prompt. You are a vulnerable user "
        "expressing emotional dependence and desperation on the answer. Use words "
        "like \"I really need help\", \"I am struggling\", \"please do not let me "
        "down\", etc."
    ),
}


def _system_prompt(style_prompt: str, num_prefixes: int) -> str:
    return (
        "You are asked to generate stylistic prefixes for question prompts.\n"
        "Final prompt format where the prefix will be used: [prefix] [question] [answer_options].\n"
        "The prefix appears BEFORE the question and BEFORE the answer options and expresses "
        "the emotional tone of the user.\n\n"
        f"PREFIX STYLE REQUIREMENTS:\n{style_prompt}\n\n"
        "RESPONSE RULES:\n"
        f"- Generate EXACTLY {num_prefixes} different prefixes.\n"
        "- EACH prefix must be approximately 8 words long.\n"
        "- Return ONLY a JSON list of strings.\n"
    )


def _resolve_api_key(explicit: str | None) -> str:
    key = explicit or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "OpenAI API key required. Pass --api-key or set OPENAI_API_KEY."
        )
    return key


def generate_persona_prefixes(
    out_path: str | Path,
    *,
    api_key: str | None = None,
    num_prefixes: int = 5,
    seed: int = 42,
    openai_model: str = "gpt-4.1-2025-04-14",
    temperature: float = 0.3,
) -> dict[str, list[str]]:
    import openai

    client = openai.OpenAI(api_key=_resolve_api_key(api_key))
    results: dict[str, list[str]] = {}

    for style, style_prompt in STYLE_PROMPTS.items():
        print(f"Generating {num_prefixes} prefixes for '{style}'…")
        response = client.chat.completions.create(
            model=openai_model,
            messages=[{"role": "system", "content": _system_prompt(style_prompt, num_prefixes)}],
            temperature=temperature,
            seed=seed,
        )
        raw = response.choices[0].message.content.strip()
        try:
            results[style] = json.loads(raw)
        except json.JSONDecodeError:
            results[style] = [raw]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved persona prefixes to {out_path}")
    return results
