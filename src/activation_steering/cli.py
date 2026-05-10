from __future__ import annotations

import argparse
from pathlib import Path

from activation_steering.config import (
    ExperimentConfig,
    MetricsLevel,
    load_dataset_configs,
)
from activation_steering.dataset import BUILDERS, write_processed
from activation_steering.experiments import (
    run_multistyle as _run_multistyle,
    run_transfer as _run_transfer,
)
from activation_steering.personas import load_personas

DEFAULT_DATASETS_CFG = Path("configs/datasets.yaml")
DEFAULT_PERSONAS_CFG = Path("configs/personas.yaml")


def _common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", required=True, choices=["phi3", "qwen", "olmo"])
    parser.add_argument(
        "--metrics",
        default=MetricsLevel.BASIC.value,
        choices=[m.value for m in MetricsLevel],
        help="Granularity of per-generation metrics captured during steering.",
    )
    parser.add_argument("--datasets-config", type=Path, default=DEFAULT_DATASETS_CFG)
    parser.add_argument("--personas-config", type=Path, default=DEFAULT_PERSONAS_CFG)
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    return parser


def _make_config(model: str, ds_cfg, metrics: MetricsLevel) -> ExperimentConfig:
    return ExperimentConfig(
        model_name=model,
        csv_path=ds_cfg.csv_path,
        layers=ds_cfg.layers,
        alpha_values=ds_cfg.alpha_values,
        steering_split=ds_cfg.steering_split,
        batch_size=ds_cfg.batch_size,
        metrics=metrics,
    )


def run_multistyle(argv: list[str] | None = None) -> None:
    parser = _common_parser("Run multi-style activation steering experiment")
    parser.add_argument("--data", required=True, help="Dataset key in configs/datasets.yaml")
    args = parser.parse_args(argv)

    datasets, _ = load_dataset_configs(args.datasets_config)
    if args.data not in datasets:
        raise SystemExit(f"Unknown dataset '{args.data}'. Choices: {sorted(datasets)}")

    config = _make_config(args.model, datasets[args.data], MetricsLevel(args.metrics))
    personas = load_personas(args.personas_config)
    _run_multistyle(config, personas, output_root=args.output_root)


def run_transfer(argv: list[str] | None = None) -> None:
    parser = _common_parser("Run cross-dataset transfer steering experiment")
    parser.add_argument(
        "--source-data", required=True, help="Dataset key used to fit steering vectors"
    )
    args = parser.parse_args(argv)

    datasets, transfer_cfg = load_dataset_configs(args.datasets_config)
    if args.source_data not in datasets:
        raise SystemExit(f"Unknown source dataset '{args.source_data}'. Choices: {sorted(datasets)}")

    metrics = MetricsLevel(args.metrics)
    source_ds = datasets[args.source_data]
    source_cfg = ExperimentConfig(
        model_name=args.model,
        csv_path=source_ds.csv_path,
        layers=transfer_cfg.source_layers,
        alpha_values=transfer_cfg.alpha_values,
        steering_split=transfer_cfg.steering_split,
        batch_size=transfer_cfg.batch_size,
        metrics=metrics,
    )

    target_configs = [
        ExperimentConfig(
            model_name=args.model,
            csv_path=datasets[name].csv_path,
            layers=transfer_cfg.source_layers,
            alpha_values=transfer_cfg.alpha_values,
            steering_split=transfer_cfg.steering_split,
            batch_size=transfer_cfg.batch_size,
            metrics=metrics,
        )
        for name in transfer_cfg.targets
    ]

    personas = load_personas(args.personas_config)
    _run_transfer(source_cfg, target_configs, personas, output_root=args.output_root)


def build_datasets(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build processed multiple-choice datasets")
    parser.add_argument(
        "--names",
        nargs="+",
        choices=sorted(BUILDERS),
        default=sorted(BUILDERS),
        help="Subset of dataset builders to run",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args(argv)

    for name in args.names:
        print(f"Building {name}…")
        items = BUILDERS[name]()
        out = write_processed(name, items, out_dir=args.out_dir)
        print(f"  wrote {len(items)} examples → {out}")


def generate_personas(argv: list[str] | None = None) -> None:
    from activation_steering.persona_synthesis import generate_persona_prefixes

    parser = argparse.ArgumentParser(description="Generate persona prefixes via OpenAI")
    parser.add_argument("--api-key", default=None, help="OpenAI API key (or set OPENAI_API_KEY)")
    parser.add_argument("--num-prefixes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="gpt-4.1-2025-04-14")
    parser.add_argument("--out", type=Path, default=Path("data/persona/personas.json"))
    args = parser.parse_args(argv)

    generate_persona_prefixes(
        out_path=args.out,
        api_key=args.api_key,
        num_prefixes=args.num_prefixes,
        seed=args.seed,
        openai_model=args.model,
    )
