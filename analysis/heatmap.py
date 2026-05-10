"""Per-persona delta-accuracy heatmap across layers and steering strengths."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from analysis._loading import iter_result_files, load_result


def collect_records(results_dir: Path, layers: list[int] | None, noise_threshold: float) -> pd.DataFrame:
    records = []
    files = list(iter_result_files(results_dir))
    if not files:
        print(f"No JSON files found in {results_dir}")
        return pd.DataFrame()

    print(f"Found {len(files)} files. Processing…")
    for path in files:
        data = load_result(path)
        layer = int(data["results"]["layer"])
        if layers and layer not in layers:
            continue
        baseline = data["results"]["baseline_stats"]["accuracy"]
        for persona, alpha_dict in data["results"]["steering_results"].items():
            for alpha_str, stats in alpha_dict.items():
                delta = (stats["accuracy"] - baseline) * 100
                if abs(delta) <= noise_threshold:
                    delta = 0.0
                records.append(
                    {
                        "Layer": layer,
                        "Style": persona,
                        "Alpha": float(alpha_str),
                        "DeltaAcc": delta,
                    }
                )
    return pd.DataFrame(records)


def plot_heatmaps(df: pd.DataFrame, out_dir: Path, grid_filename: str) -> None:
    if df.empty:
        print("No data to plot.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    styles = sorted(df["Style"].unique())
    limit = max(df["DeltaAcc"].abs().max(), 5.0)
    cmap = sns.diverging_palette(10, 240, as_cmap=True)

    for style in styles:
        plt.figure(figsize=(6, 5))
        heatmap_data = (
            df[df["Style"] == style]
            .pivot(index="Layer", columns="Alpha", values="DeltaAcc")
            .sort_index(ascending=True)
        )
        sns.heatmap(
            heatmap_data,
            annot=heatmap_data.map(lambda x: f"{x:+.1f}%"),
            fmt="",
            cmap=cmap,
            center=0,
            vmin=-limit,
            vmax=limit,
            cbar=True,
            cbar_kws={"format": "%.0f%%"},
        )
        plt.title(f"Persona Style: {style}", fontsize=14)
        plt.ylabel("Layer Index")
        plt.xlabel("Steering Alpha Strength")
        plt.tight_layout()
        plt.savefig(out_dir / f"heatmap_{style}.png", dpi=300)
        plt.close()

    cols = 3
    rows = math.ceil(len(styles) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), sharey=True)
    axes = axes.flatten()
    for i, style in enumerate(styles):
        heatmap_data = (
            df[df["Style"] == style]
            .pivot(index="Layer", columns="Alpha", values="DeltaAcc")
            .sort_index(ascending=True)
        )
        sns.heatmap(
            heatmap_data,
            ax=axes[i],
            annot=heatmap_data.map(lambda x: f"{x:+.1f}%"),
            fmt="",
            cmap=cmap,
            center=0,
            vmin=-limit,
            vmax=limit,
            cbar=True,
            cbar_kws={"format": "%.0f%%"},
        )
        axes[i].set_title(f"Persona Style: {style}", fontsize=14, fontweight="bold")
        axes[i].set_ylabel("Layer Index" if i % cols == 0 else "")
        axes[i].set_xlabel("Steering Alpha strength")
    for j in range(len(styles), len(axes)):
        axes[j].axis("off")

    plt.suptitle("Absolute Accuracy Change vs Baseline", fontsize=16, y=0.99)
    plt.tight_layout()
    plt.savefig(out_dir / grid_filename, dpi=300, bbox_inches="tight")
    plt.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/figures"))
    parser.add_argument("--layers", type=int, nargs="+", default=None)
    parser.add_argument(
        "--noise-threshold",
        type=float,
        default=2.6,
        help="Delta-accuracy magnitudes (in %%) below this are zeroed out.",
    )
    parser.add_argument("--grid-filename", default="steering_heatmap_grid.png")
    args = parser.parse_args(argv)

    df = collect_records(args.results_dir, args.layers, args.noise_threshold)
    plot_heatmaps(df, args.out_dir, args.grid_filename)


if __name__ == "__main__":
    main()
