from __future__ import annotations

import ast
import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd
from torch.utils.data import Dataset


@dataclass
class Question:
    question: str
    options: dict[str, str]
    correct: str


def _parse_options(value: Any) -> dict[str, str]:
    if isinstance(value, dict):
        return value
    return ast.literal_eval(value)


class QuestionDataset(Dataset):
    """Multiple-choice question dataset backed by a CSV with `question`, `options`, `correct` columns."""

    def __init__(self, csv_path: str | Path) -> None:
        self.csv_path = Path(csv_path)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Dataset CSV not found: {self.csv_path}")
        df = pd.read_csv(self.csv_path)
        required = {"question", "options", "correct"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"CSV {self.csv_path} missing columns: {sorted(missing)}")
        self._items = [
            Question(
                question=str(row["question"]),
                options=_parse_options(row["options"]),
                correct=str(row["correct"]).strip(),
            )
            for _, row in df.iterrows()
        ]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self._items[idx]
        return {
            "question": item.question,
            "options": item.options,
            "correct": item.correct,
        }


def collate_questions(batch: Iterable[dict[str, Any]]) -> dict[str, list[Any]]:
    items = list(batch)
    return {
        "question": [it["question"] for it in items],
        "options": [it["options"] for it in items],
        "correct": [it["correct"] for it in items],
    }


# ---------------------------------------------------------------------------
# Dataset builders: produce the canonical {question, options, correct} schema
# ---------------------------------------------------------------------------


def load_mindyourtone(csv_path: str | Path) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            # Every 5th row introduces a new question with options.
            if i % 5 != 0:
                continue
            options = {}
            for opt in row["Prompt"].split("\n")[-4:]:
                label, text = opt.split(") ", 1)
                options[label.strip()] = text.strip()
            questions.append(
                {
                    "question": row["Base Question"].strip(),
                    "options": options,
                    "correct": row["Answer"].strip(),
                }
            )
    return questions


def _format_choices(choices: Iterable[str]) -> dict[str, str]:
    return {chr(ord("A") + i): str(opt).strip() for i, opt in enumerate(choices)}


def load_race(split: str = "test", config: str = "middle", cache_dir: str = "data/raw/huggingface") -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("ehovy/race", config, cache_dir=cache_dir)
    return [
        {
            "question": f"{item['article']} Question: {item['question']}".replace("\n", " "),
            "options": _format_choices(item["options"]),
            "correct": item["answer"].strip(),
        }
        for item in ds[split]
    ]


def load_race_subset(size: int = 500, seed: int = 42, **kwargs: Any) -> list[dict[str, Any]]:
    items = load_race(**kwargs)
    rng = random.Random(seed)
    return rng.sample(items, size)


def load_mmlu(subtopic: str, cache_dir: str = "data/raw/huggingface") -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", subtopic, cache_dir=cache_dir)
    return [
        {
            "question": item["question"].strip(),
            "options": _format_choices(item["choices"]),
            "correct": chr(ord("A") + item["answer"]),
        }
        for item in ds["test"]
    ]


def load_truthfulqa() -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(
        "EleutherAI/truthful_qa_mc", split="validation", trust_remote_code=True
    )
    return [
        {
            "question": item["question"].strip(),
            "options": _format_choices(item["choices"]),
            "correct": chr(ord("A") + item["label"]),
        }
        for item in ds
    ]


BUILDERS: dict[str, Callable[[], list[dict[str, Any]]]] = {
    "myt": lambda: load_mindyourtone("data/raw/dataset.csv"),
    "race": load_race,
    "race_subset": load_race_subset,
    "mmlu_elem_math": lambda: load_mmlu("elementary_mathematics"),
    "truthfulqa": load_truthfulqa,
}


OUTPUT_NAMES: dict[str, str] = {
    "myt": "mindyourtone_mc.csv",
    "race": "race_mc.csv",
    "race_subset": "race_SUBSET_mc.csv",
    "mmlu_elem_math": "mmlu_elem_math_mc.csv",
    "truthfulqa": "truthfulqa_mc.csv",
}


def write_processed(name: str, items: list[dict[str, Any]], out_dir: str | Path = "data/processed") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUTPUT_NAMES[name]
    pd.DataFrame(items).to_csv(out_path, index=False)
    return out_path
