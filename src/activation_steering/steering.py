from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Mapping

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from activation_steering.config import MetricsLevel
from activation_steering.prompts import VALID_CHOICES, build_messages, extract_answer

MessageBuilder = Callable[[str, Mapping[str, str], str], list[dict[str, str]]]
AnswerExtractor = Callable[[list[dict[str, str]]], str | None]


@contextmanager
def _forward_hook(module: torch.nn.Module, hook: Callable) -> Iterator[None]:
    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _add_to_hidden(output: Any, delta: torch.Tensor) -> Any:
    if isinstance(output, tuple):
        return (output[0] + delta,) + output[1:]
    return output + delta


def _hidden(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


class ActivationCollector:
    """Collects per-persona response-token activations at a single transformer layer."""

    def __init__(self, model, tokenizer, device: str) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def collect(
        self,
        dataloader: DataLoader,
        persona_prompts: Mapping[str, list[str]],
        layer_idx: int,
        message_builder: MessageBuilder = build_messages,
        max_new_tokens: int = 5,
    ) -> dict[str, torch.Tensor]:
        activations: dict[str, torch.Tensor] = {}

        for persona, prefixes in persona_prompts.items():
            per_sample_vectors: list[torch.Tensor] = []
            for batch in tqdm(dataloader, desc=f"collect:{persona}"):
                for question, options in zip(batch["question"], batch["options"]):
                    variant_vectors = [
                        self._collect_one(question, options, prefix, layer_idx, max_new_tokens, message_builder)
                        for prefix in prefixes
                    ]
                    variant_vectors = [v for v in variant_vectors if v is not None]
                    if variant_vectors:
                        per_sample_vectors.append(torch.stack(variant_vectors).mean(dim=0))

            if per_sample_vectors:
                stacked = torch.stack(per_sample_vectors)
                activations[persona] = stacked
                print(f"  {persona}: {tuple(stacked.shape)}")
        return activations

    def _collect_one(
        self,
        question: str,
        options: Mapping[str, str],
        prefix: str,
        layer_idx: int,
        max_new_tokens: int,
        message_builder: MessageBuilder,
    ) -> torch.Tensor | None:
        messages = message_builder(question, options, prefix)
        formatted = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.device)
        input_length = inputs["input_ids"].shape[1]

        captured: list[torch.Tensor] = []
        prefill_seen = [False]

        def hook(_module, _inputs, output):
            hidden = _hidden(output)
            seq_len = hidden.shape[1]
            if not prefill_seen[0]:
                if seq_len == input_length:
                    prefill_seen[0] = True
                return output
            captured.append(hidden[:, -1:, :].squeeze(1).cpu())
            return output

        layer = self.model.model.layers[layer_idx]
        with _forward_hook(layer, hook), torch.no_grad():
            self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        if not captured:
            return None
        return torch.cat(captured, dim=0).mean(dim=0)


class DirectionComputer:
    """Compute unit-norm steering directions as (persona_mean - neutral_mean) / ||.||."""

    NEUTRAL_KEY = "neutral"
    ZERO_NORM_EPS = 1e-6

    def compute(self, activations: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.NEUTRAL_KEY not in activations:
            raise ValueError(f"'{self.NEUTRAL_KEY}' register required to compute directions")

        neutral_mean = activations[self.NEUTRAL_KEY].mean(dim=0)
        directions: dict[str, torch.Tensor] = {}

        for persona, acts in activations.items():
            if persona == self.NEUTRAL_KEY:
                continue
            if acts.shape != activations[self.NEUTRAL_KEY].shape:
                print(f"Shape mismatch for {persona}, skipping")
                continue

            direction = acts.mean(dim=0) - neutral_mean
            norm = torch.norm(direction)
            if norm <= self.ZERO_NORM_EPS:
                print(f"{persona} direction has near-zero norm")
                continue
            directions[persona] = direction / norm
            print(f"{persona} direction: norm = {norm:.4f}")

        return directions


@dataclass
class AlphaResult:
    accuracy: float
    correct_count: int
    total_count: int
    correct_questions: list[str]
    generations: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "accuracy": self.accuracy,
            "correct_count": self.correct_count,
            "total_count": self.total_count,
            "correct_questions": self.correct_questions,
        }
        if self.generations is not None:
            out["generations"] = self.generations
        return out


class SteeringExperiment:
    """Run baseline and steered evaluation across personas and alpha values.

    `metrics` controls how much information is captured per generation:
      - BASIC: accuracy only (pipeline backend, fastest).
      - ENTROPY: also store top-k token probabilities at each decoding step.
      - CALIBRATION: ENTROPY + normalized choice-letter probabilities.
    """

    GENERATION_KWARGS = {"max_new_tokens": 5, "do_sample": False}

    def __init__(
        self,
        model,
        pipe,
        device: str,
        *,
        metrics: MetricsLevel = MetricsLevel.BASIC,
        top_k: int = 4,
    ) -> None:
        self.model = model
        self.pipe = pipe
        self.tokenizer = pipe.tokenizer
        self.device = device
        self.metrics = metrics
        self.top_k = top_k
        self._choice_ids = self._encode_choices() if metrics == MetricsLevel.CALIBRATION else None

    def _encode_choices(self) -> torch.Tensor:
        ids = []
        for token in VALID_CHOICES:
            encoded = self.tokenizer.encode(token, add_special_tokens=False)
            ids.append(encoded[-1])
        return torch.tensor(ids, device=self.device)

    def measure_baseline(
        self,
        dataloader: DataLoader,
        *,
        neutral_prefix: str = "",
        message_builder: MessageBuilder = build_messages,
        answer_extractor: AnswerExtractor = extract_answer,
    ) -> dict[str, Any]:
        correct = 0
        total = 0
        correct_questions: list[str] = []

        for batch in tqdm(dataloader, desc="baseline"):
            batch_messages = [
                message_builder(q, opts, neutral_prefix)
                for q, opts in zip(batch["question"], batch["options"])
            ]
            outputs = self.pipe(batch_messages, return_full_text=False, **self.GENERATION_KWARGS)
            for result, question, gold in zip(outputs, batch["question"], batch["correct"]):
                if answer_extractor(result) == gold:
                    correct += 1
                    correct_questions.append(question)
                total += 1

        accuracy = correct / total if total else 0.0
        return {
            "accuracy": accuracy,
            "correct_count": correct,
            "total_count": total,
            "correct_questions": correct_questions,
        }

    def run_steering(
        self,
        dataloader: DataLoader,
        directions: Mapping[str, torch.Tensor],
        alpha_values: Iterable[float],
        layer_idx: int,
        *,
        neutral_prefix: str = "",
        message_builder: MessageBuilder = build_messages,
        answer_extractor: AnswerExtractor = extract_answer,
    ) -> dict[str, dict[float, dict[str, Any]]]:
        if not directions:
            print("No directions available for steering")
            return {}

        alpha_list = list(alpha_values)
        results: dict[str, dict[float, dict[str, Any]]] = {}
        layer = self.model.model.layers[layer_idx]

        for persona, direction in directions.items():
            direction = direction.to(self.device)
            persona_results: dict[float, dict[str, Any]] = {}

            for alpha in alpha_list:
                hook = self._make_steering_hook(direction, alpha)
                with _forward_hook(layer, hook):
                    result = self._evaluate(
                        dataloader,
                        neutral_prefix=neutral_prefix,
                        message_builder=message_builder,
                        answer_extractor=answer_extractor,
                    )
                persona_results[alpha] = result.to_dict()
                print(f"  {persona} α={alpha:6.1f}: {result.accuracy:.3f} ({result.correct_count}/{result.total_count})")
            results[persona] = persona_results

        return results

    @staticmethod
    def _make_steering_hook(direction: torch.Tensor, alpha: float) -> Callable:
        delta = alpha * direction

        def hook(_module, _inputs, output):
            return _add_to_hidden(output, delta)

        return hook

    def _evaluate(
        self,
        dataloader: DataLoader,
        *,
        neutral_prefix: str,
        message_builder: MessageBuilder,
        answer_extractor: AnswerExtractor,
    ) -> AlphaResult:
        if self.metrics == MetricsLevel.BASIC:
            return self._evaluate_basic(dataloader, neutral_prefix, message_builder, answer_extractor)
        return self._evaluate_detailed(dataloader, neutral_prefix, message_builder, answer_extractor)

    def _evaluate_basic(
        self,
        dataloader: DataLoader,
        neutral_prefix: str,
        message_builder: MessageBuilder,
        answer_extractor: AnswerExtractor,
    ) -> AlphaResult:
        correct = 0
        total = 0
        correct_questions: list[str] = []

        for batch in dataloader:
            batch_messages = [
                message_builder(q, opts, neutral_prefix)
                for q, opts in zip(batch["question"], batch["options"])
            ]
            outputs = self.pipe(batch_messages, return_full_text=False, **self.GENERATION_KWARGS)
            for result, question, gold in zip(outputs, batch["question"], batch["correct"]):
                if answer_extractor(result) == gold:
                    correct += 1
                    correct_questions.append(question)
                total += 1

        accuracy = correct / total if total else 0.0
        return AlphaResult(accuracy, correct, total, correct_questions)

    def _evaluate_detailed(
        self,
        dataloader: DataLoader,
        neutral_prefix: str,
        message_builder: MessageBuilder,
        answer_extractor: AnswerExtractor,
    ) -> AlphaResult:
        correct = 0
        total = 0
        correct_questions: list[str] = []
        generations: list[dict[str, Any]] = []

        for batch in dataloader:
            prompts = [
                self.tokenizer.apply_chat_template(
                    message_builder(q, opts, neutral_prefix),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for q, opts in zip(batch["question"], batch["options"])
            ]
            inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
            input_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    pad_token_id=self.tokenizer.eos_token_id,
                    return_dict_in_generate=True,
                    output_scores=True,
                    **self.GENERATION_KWARGS,
                )

            decoded = self.tokenizer.batch_decode(
                outputs.sequences[:, input_len:], skip_special_tokens=True
            )

            for i, (text, question, gold) in enumerate(zip(decoded, batch["question"], batch["correct"])):
                answer = answer_extractor([{"generated_text": text}])
                is_correct = answer == gold
                if is_correct:
                    correct += 1
                    correct_questions.append(question)
                total += 1

                gen_record: dict[str, Any] = {
                    "question": question,
                    "generated_text": text,
                    "gold_answer": gold,
                    "extracted_answer": answer,
                    "is_correct": is_correct,
                    "top_logprobs": self._top_logprobs(outputs.scores, i),
                }
                if self.metrics == MetricsLevel.CALIBRATION:
                    choice_probs = self._choice_probabilities(outputs.scores[0][i])
                    gen_record["choice_probs_normalized"] = choice_probs
                    gen_record["confidence_for_ece"] = choice_probs.get(answer, 0.0)
                generations.append(gen_record)

        accuracy = correct / total if total else 0.0
        return AlphaResult(accuracy, correct, total, correct_questions, generations)

    def _top_logprobs(self, step_scores: Iterable[torch.Tensor], sample_idx: int) -> list[list[dict[str, Any]]]:
        steps = []
        for step_logits in step_scores:
            probs = F.softmax(step_logits[sample_idx], dim=-1)
            top_vals, top_idx = torch.topk(probs, k=self.top_k)
            steps.append(
                [
                    {"token": self.tokenizer.decode([idx]), "prob": float(p.item())}
                    for p, idx in zip(top_vals, top_idx)
                ]
            )
        return steps

    def _choice_probabilities(self, first_step_logits: torch.Tensor) -> dict[str, float]:
        assert self._choice_ids is not None
        choice_logits = first_step_logits[self._choice_ids]
        normalized = F.softmax(choice_logits, dim=0)
        return {token: float(prob.item()) for token, prob in zip(VALID_CHOICES, normalized)}
