"""Add-one smoothed, factorized bigram prior for offline comparisons."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aimusic.core.core_types import BeatState
from aimusic.scoring.priors import STRUCTURAL_STREAM_NAMES, PriorContext, PriorQuery, StructuralEventTokens


@dataclass(frozen=True)
class NGramPrior:
    """Predict each stream from its previous token on the same vocabulary as the MLP."""

    tables: dict[str, np.ndarray]
    supports_partial_targets = True

    @classmethod
    def fit(cls, pairs: np.ndarray, sizes: dict[str, int]) -> NGramPrior:
        if pairs.ndim != 3 or pairs.shape[1:] != (2, len(STRUCTURAL_STREAM_NAMES)) or not len(pairs):
            raise ValueError("Bigram training requires nonempty structural token pairs.")
        tables = {}
        for column, stream in enumerate(STRUCTURAL_STREAM_NAMES):
            size = sizes[stream]
            source, target = pairs[:, :, column].T
            if np.any(pairs[:, :, column] < 0) or np.any(pairs[:, :, column] >= size):
                raise ValueError(f"Bigram token outside the {stream} vocabulary.")
            counts = np.bincount(source.astype(np.int64) * size + target, minlength=size**2).reshape(size, size)
            counts += 1
            tables[stream] = np.log(counts / counts.sum(axis=1, keepdims=True))
            tables[stream].setflags(write=False)
        return cls(tables)

    def logp_query(self, query: PriorQuery) -> float:
        source = StructuralEventTokens.from_state(query.prev_state).as_tuple()
        target = StructuralEventTokens.from_state(query.next_state).as_tuple()
        return sum(float(self.tables[name][a, b]) for name, a, b in zip(STRUCTURAL_STREAM_NAMES, source, target)
                   if name in query.target_streams)

    def logp_next(
        self, prev_state: BeatState, next_state: BeatState, t: int, context: PriorContext | None = None,
    ) -> float:
        return self.logp_query(PriorQuery(prev_state, next_state, t, context))
