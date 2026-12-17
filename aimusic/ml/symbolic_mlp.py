"""Portable factorized symbolic transition network and deterministic CPU adapter."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import numpy as np

from aimusic.scoring.priors import (
    STRUCTURAL_STREAM_NAMES,
    StructuralEventTokens,
    TokenizedPriorQuery,
)

MODEL_FAMILY = "symbolic_mlp"
MODEL_VERSION = "1"
ARTIFACT_VERSION = 2
MAX_CONTEXT = 8
MAX_BATCH = 256


@dataclass(frozen=True)
class InferenceConfig:
    device: str = "cpu"
    dtype: str = "float32"
    batch_size: int = 32
    cache_size: int = 512
    on_unavailable: str = "error"

    def __post_init__(self) -> None:
        if self.device != "cpu":
            raise ValueError("The symbolic MLP supports device='cpu'.")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("Inference dtype must be float32 or float64.")
        for name, lower, upper in (("batch_size", 1, MAX_BATCH), ("cache_size", 0, 4096)):
            value = getattr(self, name)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer in [{lower}, {upper}].")
        if self.on_unavailable not in {"error", "neutral"}:
            raise ValueError("on_unavailable must be error or neutral.")


def stream_offsets(sizes: Sequence[int]) -> np.ndarray:
    return np.cumsum((0, *sizes[:-1]))


class SymbolicMLP:
    """One tanh hidden layer with one normalized output head per stream.

    History embeddings are position-specific. An extra input row represents BOS
    at each position. Target events are read only when gathering log probabilities.
    """

    supports_partial_targets = True

    def __init__(
        self,
        weights: dict[str, np.ndarray],
        sizes: tuple[int, ...],
        context_length: int,
        max_batch_size: int,
        config: InferenceConfig,
        *,
        genres: tuple[str, ...] = (),
    ) -> None:
        self.sizes = sizes
        self.context_length = context_length
        self.genres = tuple(genres)
        self._genre_indexes = {name: i for i, name in enumerate(self.genres)}
        self.max_batch_size = min(config.batch_size, max_batch_size)
        self._offsets = stream_offsets(sizes)
        self._stream_indexes = {name: i for i, name in enumerate(STRUCTURAL_STREAM_NAMES)}
        self._cuts = np.cumsum(sizes)[:-1]
        self._input_width = sum(sizes) + 1
        self._genre_offset = context_length * self._input_width
        extra_genre_rows = (len(self.genres) + 1) if self.genres else 0
        hidden = weights["input_bias"].size
        shapes = {
            "input_weights": (self._genre_offset + extra_genre_rows, hidden),
            "input_bias": (hidden,),
            "output_weights": (hidden, sum(sizes)),
            "output_bias": (sum(sizes),),
        }
        if not 1 <= hidden <= 128:
            raise ValueError("Checkpoint hidden width must be between 1 and 128.")
        self._weights = {}
        for name, shape in shapes.items():
            values = weights[name]
            if values.shape != shape or values.dtype.kind != "f" or not np.isfinite(values).all():
                raise ValueError(f"Invalid checkpoint array {name!r}; expected finite floats of shape {shape}.")
            if np.max(np.abs(values)) > 1e4:
                raise ValueError(f"Checkpoint array {name!r} exceeds the supported weight range.")
            converted = values.astype(config.dtype, copy=True)
            converted.setflags(write=False)
            self._weights[name] = converted
        distribution_bytes = sum(sizes) * np.dtype(config.dtype).itemsize
        self.cache_size = min(config.cache_size, 16_000_000 // distribution_bytes)
        self._distribution = lru_cache(maxsize=self.cache_size)(self._compute_distribution)

    def training_parameters(self) -> dict[str, np.ndarray]:
        """Copy verified parameters so the trainer can update them independently."""
        return {name: values.astype(np.float64, copy=True) for name, values in self._weights.items()}

    def _validate_event(self, event: StructuralEventTokens) -> tuple[int, ...]:
        ids = event.as_tuple()
        for stream, index, size in zip(STRUCTURAL_STREAM_NAMES, ids, self.sizes):
            if not 0 <= index < size:
                raise ValueError(f"Token {index} is outside the model's {stream} vocabulary of size {size}.")
        return ids

    def _history(self, query: TokenizedPriorQuery) -> tuple[tuple[int, ...], ...]:
        history = tuple(
            self._validate_event(query.history_tokens.event_at(i))
            for i in range(len(query.history_tokens))
        )
        current = self._validate_event(query.prev_event)
        if not history and not query.bos_padding and self.context_length == 1:
            return (current,)
        if len(history) + query.bos_padding != self.context_length or not history or history[-1] != current:
            raise ValueError(
                f"symbolic_mlp expects a source-ending history of length {self.context_length}, including BOS."
            )
        return ((),) * query.bos_padding + history

    def _genre_index(self, query: TokenizedPriorQuery) -> int | None:
        if not self.genres:
            return None
        genre_value: str | None = None
        for key, value in query.metadata:
            if key == "genre":
                genre_value = value
                break
        if genre_value is None:
            return len(self.genres)  # explicit <unconditioned> embedding
        index = self._genre_indexes.get(genre_value)
        if index is None:
            raise ValueError(
                f"Unsupported prior genre {genre_value!r}; expected one of {self.genres}."
            )
        return index

    def _compute_distribution(
        self,
        history: tuple[tuple[int, ...], ...],
        genre_idx: int | None = None,
    ) -> np.ndarray:
        rows = [
            pos * self._input_width + int(offset) + index
            for pos, event in enumerate(history)
            for offset, index in zip(self._offsets, event)
        ]
        rows.extend(pos * self._input_width + self._input_width - 1 for pos, event in enumerate(history) if not event)
        if genre_idx is not None:
            rows.append(self._genre_offset + genre_idx)
        parameters = self._weights
        hidden = np.tanh(parameters["input_weights"][rows].sum(axis=0) + parameters["input_bias"])
        logits = hidden @ parameters["output_weights"] + parameters["output_bias"]
        for stream_logits in np.split(logits, self._cuts):
            stream_logits -= np.max(stream_logits)
            stream_logits -= np.log(np.exp(stream_logits).sum())
        return logits

    def score_transition(self, query: TokenizedPriorQuery) -> float:
        values = self._distribution(self._history(query), self._genre_index(query))
        target = query.next_event.as_tuple()
        score = 0.0
        for stream in query.target_streams:
            index = self._stream_indexes[stream]
            token = target[index]
            if not 0 <= token < self.sizes[index]:
                raise ValueError(f"Target token {token} is outside the model's {stream} vocabulary.")
            score += float(values[self._offsets[index] + token])
        return score

    def score_transition_batch(self, queries: Sequence[TokenizedPriorQuery]) -> tuple[float, ...]:
        if len(queries) > self.max_batch_size:
            raise ValueError(f"symbolic_mlp batch exceeds its configured limit of {self.max_batch_size}.")
        # Shared context distributions are cached; gathering in order keeps scalar and batch arithmetic identical.
        return tuple(self.score_transition(query) for query in queries)
