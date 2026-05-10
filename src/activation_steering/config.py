from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


class MetricsLevel(str, Enum):
    BASIC = "basic"
    ENTROPY = "entropy"
    CALIBRATION = "calibration"


@dataclass
class ExperimentConfig:
    model_name: str
    csv_path: Path
    layers: list[int]
    alpha_values: list[float]
    steering_split: float = 0.4
    batch_size: int = 32
    seed: int = 42
    num_workers: int = 4
    use_small_dataset: bool = False
    small_dataset_size: int = 10
    metrics: MetricsLevel = MetricsLevel.BASIC

    def __post_init__(self) -> None:
        self.csv_path = Path(self.csv_path)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["csv_path"] = str(self.csv_path)
        d["metrics"] = self.metrics.value
        return d


@dataclass
class DatasetConfig:
    csv_path: Path
    layers: list[int]
    alpha_values: list[float]
    steering_split: float
    batch_size: int


@dataclass
class TransferConfig:
    source_layers: list[int]
    steering_split: float
    targets: list[str]
    alpha_values: list[float]
    batch_size: int


def load_dataset_configs(path: str | Path) -> tuple[dict[str, DatasetConfig], TransferConfig]:
    raw = yaml.safe_load(Path(path).read_text())
    defaults = raw.get("defaults", {})
    datasets: dict[str, DatasetConfig] = {}
    for key, cfg in raw["datasets"].items():
        merged = {**defaults, **cfg}
        datasets[key] = DatasetConfig(
            csv_path=Path(merged["csv_path"]),
            layers=list(merged["layers"]),
            alpha_values=list(merged["alpha_values"]),
            steering_split=float(merged["steering_split"]),
            batch_size=int(merged["batch_size"]),
        )

    transfer_raw = {**defaults, **raw.get("transfer", {})}
    transfer = TransferConfig(
        source_layers=list(transfer_raw["source_layers"]),
        steering_split=float(transfer_raw["steering_split"]),
        targets=list(transfer_raw["targets"]),
        alpha_values=list(transfer_raw["alpha_values"]),
        batch_size=int(transfer_raw["batch_size"]),
    )
    return datasets, transfer
