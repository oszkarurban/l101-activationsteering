from __future__ import annotations

from pathlib import Path

import yaml

NEUTRAL_KEY = "neutral"


def load_personas(path: str | Path) -> dict[str, list[str]]:
    raw = yaml.safe_load(Path(path).read_text())
    if NEUTRAL_KEY not in raw:
        raise ValueError(f"Persona file must define a '{NEUTRAL_KEY}' register at {path}")
    return {key: list(prompts) for key, prompts in raw.items()}
