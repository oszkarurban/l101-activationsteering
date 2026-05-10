from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from tqdm import tqdm

from activation_steering.config import ExperimentConfig, MetricsLevel
from activation_steering.dataset import QuestionDataset, collate_questions
from activation_steering.io import output_dir_for, save_results
from activation_steering.model import HFCausalModel
from activation_steering.seed import set_global_seed
from activation_steering.steering import (
    ActivationCollector,
    DirectionComputer,
    SteeringExperiment,
)


def build_dataloaders(
    config: ExperimentConfig,
) -> tuple[DataLoader, DataLoader]:
    dataset: Dataset = QuestionDataset(config.csv_path)
    print(f"Dataset size: {len(dataset)}")

    if config.use_small_dataset:
        dataset = Subset(dataset, list(range(config.small_dataset_size)))

    steering_size = int(config.steering_split * len(dataset))
    eval_size = len(dataset) - steering_size
    steering_set, eval_set = random_split(dataset, [steering_size, eval_size])

    loader_kwargs = dict(
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_questions,
        num_workers=config.num_workers,
    )
    return DataLoader(steering_set, **loader_kwargs), DataLoader(eval_set, **loader_kwargs)


def setup(config: ExperimentConfig) -> tuple[HFCausalModel, DataLoader, DataLoader]:
    set_global_seed(config.seed)
    model = HFCausalModel.from_preset(config.model_name).load()
    steering_loader, eval_loader = build_dataloaders(config)
    return model, steering_loader, eval_loader


def run_layer(
    model: HFCausalModel,
    steering_loader: DataLoader,
    eval_loader: DataLoader,
    baseline: dict[str, Any],
    layer_idx: int,
    persona_prompts: Mapping[str, list[str]],
    config: ExperimentConfig,
    *,
    output_root: str | Path = "results",
) -> dict[str, Any] | None:
    print(f"Collecting activations at layer {layer_idx}")
    collector = ActivationCollector(model.model, model.tokenizer, model.device)
    activations = collector.collect(steering_loader, persona_prompts, layer_idx=layer_idx)

    if not activations:
        print("ERROR: no activations collected")
        return None

    for persona, acts in activations.items():
        print(f"  {persona}: {tuple(acts.shape)}")

    print("Computing steering directions")
    directions = DirectionComputer().compute(activations)
    if not directions:
        print("ERROR: no directions computed")
        return None

    print("Running steering sweep")
    experiment = SteeringExperiment(
        model.model, model.pipe, model.device, metrics=config.metrics
    )
    neutral_prefix = persona_prompts[DirectionComputer.NEUTRAL_KEY][0]
    steering_results = experiment.run_steering(
        eval_loader,
        directions,
        alpha_values=config.alpha_values,
        layer_idx=layer_idx,
        neutral_prefix=neutral_prefix,
    )

    payload = {
        "model": config.model_name,
        "layer": layer_idx,
        "baseline_stats": baseline,
        "steering_results": steering_results,
        "extraction_method": "response_only",
    }

    save_results(
        payload,
        config,
        layer_idx=layer_idx,
        output_dir=output_dir_for(config.model_name, config.csv_path, root=output_root),
    )
    return payload


def measure_baseline(
    model: HFCausalModel,
    eval_loader: DataLoader,
    *,
    metrics: MetricsLevel = MetricsLevel.BASIC,
) -> dict[str, Any]:
    experiment = SteeringExperiment(model.model, model.pipe, model.device, metrics=metrics)
    return experiment.measure_baseline(eval_loader)


def run_multistyle(
    config: ExperimentConfig,
    persona_prompts: Mapping[str, list[str]],
    *,
    output_root: str | Path = "results",
) -> None:
    model, steering_loader, eval_loader = setup(config)
    baseline = measure_baseline(model, eval_loader, metrics=config.metrics)
    print(f"Global baseline accuracy: {baseline['accuracy']:.4f}")

    for layer_idx in tqdm(config.layers, desc="layers"):
        print(f"layer {layer_idx} / {model.num_layers - 1}")
        run_layer(
            model,
            steering_loader,
            eval_loader,
            baseline,
            layer_idx,
            persona_prompts,
            config,
            output_root=output_root,
        )


def run_transfer(
    source_config: ExperimentConfig,
    target_configs: list[ExperimentConfig],
    persona_prompts: Mapping[str, list[str]],
    *,
    output_root: str | Path = "results",
) -> None:
    set_global_seed(source_config.seed)
    model = HFCausalModel.from_preset(source_config.model_name).load()
    steering_loader, _ = build_dataloaders(source_config)

    for target in target_configs:
        print(f"target: {target.csv_path.stem}")
        _, eval_loader = build_dataloaders(target)
        baseline = measure_baseline(model, eval_loader, metrics=target.metrics)
        print(f"baseline on {target.csv_path.stem}: {baseline['accuracy']:.4f}")

        for layer_idx in tqdm(target.layers, desc="layers"):
            run_layer(
                model,
                steering_loader,
                eval_loader,
                baseline,
                layer_idx,
                persona_prompts,
                target,
                output_root=output_root,
            )
