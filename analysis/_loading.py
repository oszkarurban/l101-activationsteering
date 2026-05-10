from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator


def iter_result_files(results_dir: str | Path, pattern: str = "*_layer_*.json") -> Iterator[Path]:
    return Path(results_dir).glob(pattern)


def load_result(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
