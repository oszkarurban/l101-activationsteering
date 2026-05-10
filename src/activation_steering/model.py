from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    pipeline,
)


@dataclass(frozen=True)
class ModelPreset:
    hf_id: str
    trust_remote_code: bool = False
    extra_kwargs: dict[str, Any] = field(default_factory=dict)


MODEL_PRESETS: dict[str, ModelPreset] = {
    "phi3": ModelPreset(hf_id="microsoft/Phi-3-mini-4k-instruct"),
    "qwen": ModelPreset(hf_id="Qwen/Qwen3-4B-Instruct-2507"),
    "olmo": ModelPreset(hf_id="allenai/OLMo-2-0425-1B-Instruct", trust_remote_code=True),
}


class HFCausalModel:
    """Lazy-loading wrapper around a HF causal LM, its tokenizer, and a generation pipeline."""

    def __init__(
        self,
        preset_or_id: str,
        *,
        dtype: torch.dtype = torch.float16,
        device_map: str = "auto",
    ) -> None:
        if preset_or_id in MODEL_PRESETS:
            preset = MODEL_PRESETS[preset_or_id]
        else:
            preset = ModelPreset(hf_id=preset_or_id)

        self._preset = preset
        self._dtype = dtype
        self._device_map = device_map
        self._model: PreTrainedModel | None = None
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._pipe = None

    @classmethod
    def from_preset(cls, name: str) -> "HFCausalModel":
        return cls(name)

    @property
    def hf_id(self) -> str:
        return self._preset.hf_id

    @property
    def device(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def model(self) -> PreTrainedModel:
        self._require_loaded()
        return self._model  # type: ignore[return-value]

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        self._require_loaded()
        return self._tokenizer  # type: ignore[return-value]

    @property
    def pipe(self):
        self._require_loaded()
        return self._pipe

    @property
    def num_layers(self) -> int:
        return self.model.config.num_hidden_layers

    def load(self) -> "HFCausalModel":
        if self._model is not None:
            return self

        self._model = AutoModelForCausalLM.from_pretrained(
            self._preset.hf_id,
            device_map=self._device_map,
            trust_remote_code=self._preset.trust_remote_code,
            dtype=self._dtype,
            **self._preset.extra_kwargs,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._preset.hf_id,
            trust_remote_code=self._preset.trust_remote_code,
        )

        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
            self._model.config.pad_token_id = self._tokenizer.eos_token_id

        self._pipe = pipeline(
            "text-generation",
            model=self._model,
            tokenizer=self._tokenizer,
            device_map=self._device_map,
        )
        return self

    def _require_loaded(self) -> None:
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
