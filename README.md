# Activation Steering for Instruction-Tuned LLMs

End-to-end pipeline for fitting and evaluating persona-style activation steering
vectors on instruction-tuned causal LMs (Phi-3, Qwen, OLMo). Given a multiple-choice
benchmark and a set of stylistic *persona* prefixes, the pipeline:

1. Collects per-persona response activations at a chosen transformer layer.
2. Computes a unit-norm steering direction as `(persona_mean − neutral_mean)`.
3. Evaluates accuracy under a sweep of steering strengths (α) at one or more layers.
4. Optionally captures per-token probabilities so that prediction entropy and
   Expected Calibration Error can be analysed offline.

## Project layout

```
├── configs/
│   ├── datasets.yaml       per-dataset layers / α grid / steering split
│   └── personas.yaml       persona prefix bank
├── data/
│   ├── raw/                source CSVs (e.g. MindYourTone)
│   └── processed/          canonical {question, options, correct} CSVs
├── src/activation_steering/
│   ├── config.py           dataclasses + YAML loaders
│   ├── dataset.py          QuestionDataset + HF dataset builders
│   ├── model.py            single HFCausalModel wrapper + presets
│   ├── personas.py         load persona YAML
│   ├── prompts.py          chat-template helpers / answer extraction
│   ├── steering.py         ActivationCollector, DirectionComputer, SteeringExperiment
│   ├── experiments.py      multi-style and transfer experiment orchestration
│   ├── persona_synthesis.py LLM-based persona prefix generation
│   ├── io.py               results serialisation
│   ├── seed.py             deterministic seeding
│   └── cli.py              argparse front-ends (also exposed as console scripts)
├── scripts/                thin Python entry points for the CLI commands
└── analysis/               post-hoc plotting (heatmaps, calibration, winners)
```

## Setup

```bash
conda env create -f environment.yml
conda activate l101
```

`environment.yml` installs the package in editable mode (`pip install -e .[personas]`),
so all CLI commands and `import activation_steering` work straight after activation.

## Building processed datasets

The raw MindYourTone CSV ships in `data/raw/`. The remaining benchmarks are pulled
from Hugging Face on demand. Build everything (or a subset) with:

```bash
python scripts/build_datasets.py               # builds all known datasets
python scripts/build_datasets.py --names myt race_subset
```

Outputs are written to `data/processed/<name>_mc.csv`.

## Running a multi-style steering sweep

```bash
python scripts/run_multistyle.py \
    --model phi3 \
    --data myt \
    --metrics basic
```

Available `--data` keys come from `configs/datasets.yaml`. `--metrics` controls the
granularity of per-generation records that are saved alongside the accuracy numbers:

| level         | extra captured per generation                                              |
| ------------- | -------------------------------------------------------------------------- |
| `basic`       | accuracy only (fastest, uses the HF generation pipeline)                   |
| `entropy`     | top-k token probabilities at each decoded step                             |
| `calibration` | `entropy` + per-choice normalised probabilities (used for ECE)             |

Results are written to `results/<dataset>/<model>/<model>_layer_<n>_<dataset>_<ts>.json`.

## Transfer experiment

Fit steering vectors on a *source* dataset and evaluate them on the targets listed
under `transfer` in `configs/datasets.yaml`:

```bash
python scripts/run_transfer.py --model phi3 --source-data truthqa
```

## Generating new persona prefixes

`configs/personas.yaml` is the source of truth used by all experiments. A second,
optional persona bank can be synthesised via an LLM:

```bash
export OPENAI_API_KEY=sk-...
python scripts/generate_personas.py --num-prefixes 5 --out data/persona/personas.json
```

## Analysis & figures

All analysis utilities take paths via flags; no paths are hard-coded.

```bash
# Per-persona layer × α heatmaps
python -m analysis.heatmap \
    --results-dir results/truthfulqa_mc/olmo \
    --layers 7 8 9 10 11 \
    --out-dir analysis/figures

# Best steered accuracy vs. baseline across datasets
python -m analysis.best_persona \
    --model-name Phi-3 \
    --layers 9 10 11 12 13 14 \
    --dataset "MMLU Math=results/mmlu_elem_math_mc/phi3" \
    --dataset "TruthfulQA=results/truthfulqa_mc/phi3" \
    --dataset "RACE=results/race_SUBSET_mc/phi3"

# Entropy / ECE plots (requires runs with --metrics calibration)
python -m analysis.calibration \
    --results-dir results/mindyourtone_mc/phi3 \
    --personas admiration insulting polite
```

## Reproducibility

Every run seeds `random`, NumPy and PyTorch (CPU + CUDA) via
`activation_steering.seed.set_global_seed`. Each result JSON embeds the resolved
`ExperimentConfig`, including dataset path, alpha grid, layer index and metrics
level, so a run can be replayed from the file alone.
