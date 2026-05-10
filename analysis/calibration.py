"""Per-layer entropy and Expected Calibration Error plots from detailed steering runs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from scipy.stats import entropy
from torchmetrics.classification import CalibrationError

from analysis._loading import load_result

DEFAULT_PERSONAS = ("admiration", "insulting", "polite")
DEFAULT_TARGET_ALPHAS = (0.0, 5.0, 7.5, 10.0, 12.5, 15.0)


def top_k_entropy(probs: list[float]) -> float:
    if not probs:
        return 0.0
    arr = np.asarray(probs, dtype=float)
    total = arr.sum()
    if total == 0:
        return 0.0
    return float(entropy(arr / total))


def expected_calibration_error(correct: list[int], confidence: list[float], n_bins: int = 5) -> float:
    if not confidence:
        return float("nan")
    metric = CalibrationError(task="binary", n_bins=n_bins, norm="l1")
    return metric(torch.tensor(confidence), torch.tensor(correct)).item()


def process_file(path: Path, personas: tuple[str, ...]) -> list[dict]:
    data = load_result(path)
    layer = int(data["results"]["layer"])
    steering = data["results"].get("steering_results", {})
    out = []

    for persona, alpha_dict in steering.items():
        if persona not in personas:
            continue
        for alpha, metrics in alpha_dict.items():
            entropies, confidences, correctness = [], [], []
            for gen in metrics.get("generations", []):
                logprobs = gen.get("top_logprobs") or []
                if logprobs:
                    entropies.append(top_k_entropy([t["prob"] for t in logprobs[0]]))
                if "confidence_for_ece" in gen and "is_correct" in gen:
                    confidences.append(gen["confidence_for_ece"])
                    correctness.append(int(bool(gen["is_correct"])))

            if entropies:
                out.append(
                    {
                        "Layer": layer,
                        "Persona": persona,
                        "Alpha": float(alpha),
                        "Mean_Entropy": float(np.mean(entropies)),
                        "ECE": expected_calibration_error(correctness, confidences),
                    }
                )
    return out


def load_dataframe(results_dir: Path, pattern: str, personas: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    for path in results_dir.glob(pattern):
        rows.extend(process_file(path, personas))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["Alpha"] = df["Alpha"].astype(float)
    return df.sort_values(by=["Layer", "Persona", "Alpha"])


def plot_per_layer(df: pd.DataFrame, target_alphas: tuple[float, ...], out_dir: Path) -> None:
    df = df[df["Alpha"].isin(target_alphas)]
    if df.empty:
        print("No data for the requested alpha values.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_style("whitegrid")

    for layer in sorted(df["Layer"].unique()):
        subset = df[df["Layer"] == layer]
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        sns.lineplot(
            data=subset, x="Alpha", y="Mean_Entropy",
            hue="Persona", style="Persona", markers=True, dashes=False,
            linewidth=2.5, palette="viridis", ax=axes[0],
        )
        axes[0].set_title(f"Prediction Entropy (Layer {layer})", fontsize=14)
        axes[0].set_ylabel(r"Entropy ($H_{top4}$)", fontsize=12)
        axes[0].set_xlabel(r"Steering Intensity ($\alpha$)", fontsize=12)
        axes[0].set_xticks(target_alphas)

        sns.lineplot(
            data=subset, x="Alpha", y="ECE",
            hue="Persona", style="Persona", markers=True, dashes=False,
            linewidth=2.5, palette="viridis", ax=axes[1],
        )
        axes[1].set_title(f"Expected Calibration Error (Layer {layer})", fontsize=14)
        axes[1].set_ylabel("ECE (Lower is better)", fontsize=12)
        axes[1].set_xlabel(r"Steering Intensity ($\alpha$)", fontsize=12)
        axes[1].set_xticks(target_alphas)

        plt.tight_layout()
        fig_path = out_dir / f"metrics_layer_{layer}.png"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {fig_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--pattern", default="*_layer_*.json")
    parser.add_argument(
        "--personas",
        nargs="+",
        default=list(DEFAULT_PERSONAS),
    )
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=list(DEFAULT_TARGET_ALPHAS),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/figures"))
    args = parser.parse_args(argv)

    df = load_dataframe(args.results_dir, args.pattern, tuple(args.personas))
    if df.empty:
        print("No data extracted; check --results-dir and --pattern.")
        return
    plot_per_layer(df, tuple(args.alphas), args.out_dir)


if __name__ == "__main__":
    main()
