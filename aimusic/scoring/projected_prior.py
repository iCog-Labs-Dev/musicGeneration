"""Use a factorized 12-EDO count prior in a retuned pitch space."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from aimusic.core.core_types import BeatState
from aimusic.core.vocab import Vocabularies
from aimusic.scoring.priors import Prior, PriorContext, PriorQuery, prior_logps


class ProjectedCountPrior:
    """Look up the nearest trained pitch classes; leave planning and playback in the run EDO."""

    def __init__(self, prior: Prior, run: Vocabularies, trained: Vocabularies) -> None:
        self.prior = prior
        source_edo = len(run.keys)
        target_edo = len(trained.keys)
        trained_chords = {(chord.root_pc, chord.quality): chord.id for chord in trained.chords}

        def trained_root(root: int) -> int:
            return round(root * target_edo / source_edo) % target_edo

        self.keys = {token.id: trained.keys.token_for_id(trained_root(token.root_pc)).id
                     for token in run.keys}
        self.chords = {token.id: trained_chords[trained_root(token.root_pc), token.quality]
                       for token in run.chords}
        self.meters = {token.id: trained.meters.token_for_label(token.label).id for token in run.meters}
        self.grooves = {token.id: trained.grooves.token_for_label(token.label).id for token in run.grooves}
        self.heads = {token.id: trained.heads.token_for_label(token.label).id for token in run.heads}
        self.roles = {token.id: trained.roles.token_for_label(token.label).id for token in run.roles}
        self.boundaries = {token.id: trained.boundaries.token_for_label(token.label).id for token in run.boundaries}

    def _project(self, state: BeatState) -> BeatState:
        return replace(
            state, meter_id=self.meters[state.meter_id], key_id=self.keys[state.key_id],
            chord_id=self.chords[state.chord_id], groove_id=self.grooves[state.groove_id],
            head_id=self.heads[state.head_id], role_id=self.roles[state.role_id],
            boundary_lvl=self.boundaries[state.boundary_lvl],
        )

    @property
    def supports_partial_targets(self) -> bool:
        return bool(getattr(self.prior, "supports_partial_targets", False))

    def _project_context(self, context: PriorContext | None) -> PriorContext | None:
        if context is None:
            return None
        return replace(
            context,
            history=tuple(self._project(state) for state in context.history),
            future_hints=tuple(self._project(state) for state in context.future_hints),
            history_tokens=None,
            future_hint_tokens=None,
        )

    def _project_query(self, query: PriorQuery) -> PriorQuery:
        return PriorQuery(
            self._project(query.prev_state),
            self._project(query.next_state),
            query.time_index,
            self._project_context(query.context),
            target_streams=query.target_streams,
        )

    def logp_next(self, prev_state: BeatState, next_state: BeatState, t: int,
                  context: PriorContext | None = None) -> float:
        return self.prior.logp_next(
            self._project(prev_state),
            self._project(next_state),
            t,
            self._project_context(context),
        )

    def logp_query(self, query: PriorQuery) -> float:
        projected = self._project_query(query)
        fn = getattr(self.prior, "logp_query", None)
        if callable(fn):
            return float(fn(projected))
        return self.prior.logp_next(
            projected.prev_state, projected.next_state, projected.time_index, projected.context,
        )

    def logp_next_batch(self, queries: Sequence[PriorQuery]) -> tuple[float, ...]:
        projected = tuple(self._project_query(q) for q in queries)
        return prior_logps(self.prior, projected)
