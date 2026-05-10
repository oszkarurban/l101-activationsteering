from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from activation_steering.config import ExperimentConfig


def save_results(
    results: dict[str, Any],
    config: ExperimentConfig,
    layer_idx: int,
    output_dir: str | Path,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_name = Path(config.csv_path).stem
    filename = f"{config.model_name}_layer_{layer_idx}_{dataset_name}_{timestamp}.json"
    filepath = output_dir / filename

    payload = {
        "timestamp": datetime.now().isoformat(),
        "config": {**config.to_dict(), "layer_idx": layer_idx},
        "results": results,
    }
    filepath.write_text(json.dumps(payload, indent=2))
    print(f"Results saved to: {filepath}")
    return filepath


def output_dir_for(model_name: str, csv_path: str | Path, root: str | Path = "results") -> Path:
    dataset_name = Path(csv_path).stem
    return Path(root) / dataset_name / model_name
