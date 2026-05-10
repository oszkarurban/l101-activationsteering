"""Plot best steered accuracy per layer alongside baseline, marking the winning persona."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from analysis._loading import iter_result_files, load_result

PERSONA_MARKERS: dict[str, str] = {
    "polite": "o",
    "urgent": "X",
    "insulting": "v",
    "admiration": "^",
    "nervous": "s",
    "neutral": "P",
    "not_urgent": "D",
}


def best_per_file(path: Path) -> tuple[int, float, float, str] | None:
    data = load_result(path)
    layer = int(data["results"]["layer"])
    baseline = data["results"]["baseline_stats"]["accuracy"]
    steering = data["results"].get("steering_results", {})

    best_acc = -1.0
    best_persona = "None"
    for persona, alpha_dict in steering.items():
        for stats in alpha_dict.values():
            acc = stats.get("accuracy", 0.0)
            if acc > best_acc:
                best_acc = acc
                best_persona = persona
    if best_acc < 0:
        best_acc = baseline
        best_persona = "None"
    return layer, baseline, best_acc, best_persona


def collect(dataset_paths: dict[str, Path], layers: list[int] | None) -> pd.DataFrame:
    all_records = []
    for name, folder in dataset_paths.items():
        for path in iter_result_files(folder):
            row = best_per_file(path)
            if row is None:
                continue
            layer, baseline, best, persona = row
            all_records.append(
                {"Dataset": name, "Layer": layer, "Accuracy": best, "Type": "Best Steered", "Winning_Persona": persona}
            )
            all_records.append(
                {"Dataset": name, "Layer": layer, "Accuracy": baseline, "Type": "Baseline", "Winning_Persona": None}
            )

    df = pd.DataFrame(all_records)
    if layers and not df.empty:
        df = df[df["Layer"].isin(layers)]
    return df.sort_values(by=["Dataset", "Layer"])


def plot(df: pd.DataFrame, model_name: str, out_dir: Path) -> None:
    if df.empty:
        print("No data to plot.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 7))
    sns.set_style("whitegrid")

    datasets = df["Dataset"].unique()
    colors = sns.color_palette("husl", len(datasets))
    plotted_personas: set[str] = set()

    for i, ds_name in enumerate(datasets):
        ds_data = df[df["Dataset"] == ds_name]
        best_df = ds_data[ds_data["Type"] == "Best Steered"].copy()
        base_df = ds_data[ds_data["Type"] == "Baseline"].copy()

        merged = pd.merge(best_df, base_df[["Layer", "Accuracy"]], on="Layer", suffixes=("_best", "_base"))
        merged["improvement"] = merged["Accuracy_best"] - merged["Accuracy_base"]

        plt.plot(
            best_df["Layer"], best_df["Accuracy"], color=colors[i],
            label=ds_name, linewidth=2, alpha=0.7, marker=".", markersize=5,
        )
        if not base_df.empty:
            plt.axhline(base_df["Accuracy"].mean(), color=colors[i], linestyle="--", linewidth=2, alpha=0.8)

        if not merged.empty:
            peak = merged.loc[merged["improvement"].idxmax()]
            persona = peak["Winning_Persona"]
            if persona and persona != "None":
                plotted_personas.add(persona)
                plt.scatter(
                    [peak["Layer"]], [peak["Accuracy_best"]],
                    color=colors[i], marker=PERSONA_MARKERS.get(persona, "o"),
                    s=100, zorder=10, edgecolors="black", linewidth=1.5,
                )

    legend_datasets = plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), title="Datasets", borderaxespad=0.0)
    plt.gca().add_artist(legend_datasets)

    persona_handles = [
        Line2D([0], [0], marker=PERSONA_MARKERS[p], color="w", label=p,
               markerfacecolor="gray", markersize=10, markeredgecolor="black")
        for p in sorted(PERSONA_MARKERS) if p in plotted_personas
    ]
    if persona_handles:
        plt.legend(handles=persona_handles, loc="upper left", bbox_to_anchor=(1.02, 0.6), title="Persona Styles", borderaxespad=0.0)

    plt.title(f"{model_name}: Best Accuracy Improvement", fontsize=16)
    plt.xlabel("Layer Index", fontsize=14)
    plt.ylabel("Accuracy", fontsize=14)
    plt.tight_layout()

    fig_path = out_dir / f"{model_name}_peak_improvement_personas.png"
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {fig_path}")

    csv_path = out_dir / f"{model_name}_winning_personas.csv"
    df[df["Type"] == "Best Steered"].to_csv(csv_path, index=False)
    print(f"Saved winners CSV: {csv_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Repeatable: label and path to a results directory, e.g. --dataset 'MMLU Math=results/mmlu_elem_math_mc/phi3'",
    )
    parser.add_argument("--layers", type=int, nargs="+", default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/figures"))
    args = parser.parse_args(argv)

    paths: dict[str, Path] = {}
    for spec in args.dataset:
        if "=" not in spec:
            raise SystemExit(f"--dataset must be LABEL=PATH, got: {spec}")
        label, path = spec.split("=", 1)
        paths[label.strip()] = Path(path.strip())

    df = collect(paths, args.layers)
    plot(df, args.model_name, args.out_dir)


if __name__ == "__main__":
    main()
