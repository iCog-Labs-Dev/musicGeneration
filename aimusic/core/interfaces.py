"""Public protocol seams for replaceable musical system components."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence, Tuple, runtime_checkable

from aimusic.core.config import DecodeConfig, EDOConfig, StyleConfig
from aimusic.core.core_types import BeatState, NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import Vocabularies


@runtime_checkable
class TonalMetric(Protocol):
    def distance(self, left_root: int, right_root: int, edo: int) -> float: ...


@runtime_checkable
class CandidateGenerator(Protocol):
    def propose(
        self,
        state: BeatState,
        time_index: int,
        *,
        style_config: StyleConfig,
        vocabularies: Vocabularies,
        rng: RNGKey,
    ) -> Tuple[Tuple[BeatState, ...], RNGKey]: ...


@runtime_checkable
class TrackDecoder(Protocol):
    def decode(
        self,
        path: Sequence[BeatState],
        *,
        config: DecodeConfig,
        vocabularies: Vocabularies,
        edo: int,
        rng: RNGKey,
    ) -> Tuple[Tuple[NoteEvent, ...], RNGKey]: ...


@runtime_checkable
class ScoreDecoder(Protocol):
    def decode(
        self,
        path: Sequence[BeatState],
        *,
        config: DecodeConfig,
        vocabularies: Vocabularies,
        edo: int,
        rng: RNGKey,
    ) -> Tuple[Score, RNGKey]: ...


@runtime_checkable
class ScoreRenderer(Protocol):
    def render(
        self,
        score: Score,
        output_path: str,
        *,
        options: Mapping[str, object],
    ) -> None: ...


@dataclass(frozen=True)
class RuleBasedTonalMetric:
    """Default EDO-generic tonal metric implementation."""

    def distance(self, left_root: int, right_root: int, edo: int) -> float:
        from aimusic.theory.tonal import tonal_distance

        return float(tonal_distance(left_root, right_root, edo))


@dataclass(frozen=True)
class AlgorithmicCandidateGenerator:
    """Functional adapter over the default bounded candidate generator."""

    d_max: int = 8

    def propose(
        self,
        state: BeatState,
        time_index: int,
        *,
        style_config: StyleConfig,
        vocabularies: Vocabularies,
        rng: RNGKey,
    ) -> Tuple[Tuple[BeatState, ...], RNGKey]:
        import numpy as np

        from aimusic.planning.candidates import get_valid_next_states

        seed = rng.generator().randrange(0, 2**63)
        result = get_valid_next_states(
            state,
            time_index,
            np.random.default_rng(seed),
            self.d_max,
            style_config=style_config,
            vocabularies=vocabularies,
        )
        return result.states, rng.next_key()


@dataclass(frozen=True)
class AlgorithmicScoreDecoder:
    """Protocol-compatible adapter for the algorithmic decoder (threads the RNG key)."""

    def decode(
        self,
        path: Sequence[BeatState],
        *,
        config: DecodeConfig,
        vocabularies: Vocabularies,
        edo: int,
        rng: RNGKey,
    ) -> Tuple[Score, RNGKey]:
        from aimusic.decode import decode_path

        return decode_path(
            path,
            decode_config=config,
            vocabularies=vocabularies,
            edo=edo,
            rng=rng,
        )


@dataclass(frozen=True)
class AlgorithmicTrackDecoder:
    """``TrackDecoder`` adapter for one algorithmic track generator (SDS 11.2).

    ``track`` is one of "drums", "bass", "comping", "lead".  Any other
    ``TrackDecoder`` (e.g. a neural note-level model) can replace it per track.
    """

    track: str

    def __post_init__(self) -> None:
        if self.track not in ("drums", "bass", "comping", "lead"):
            raise ValueError("track must be one of: drums, bass, comping, lead.")

    def decode(
        self,
        path: Sequence[BeatState],
        *,
        config: DecodeConfig,
        vocabularies: Vocabularies,
        edo: int,
        rng: RNGKey,
    ) -> Tuple[Tuple[NoteEvent, ...], RNGKey]:
        from aimusic.decode import DecodeWindow, gen_bass, gen_comping, gen_drums, gen_lead

        generator = {"drums": gen_drums, "bass": gen_bass, "comping": gen_comping, "lead": gen_lead}[self.track]
        states = tuple(path)
        return generator(
            states,
            DecodeWindow(0, len(states)),
            rng,
            decode_config=config,
            vocabularies=vocabularies,
            edo=edo,
        )


@dataclass(frozen=True)
class MidiScoreRenderer:
    """Default renderer adapter that keeps MIDI concerns outside planning."""

    edo_config: EDOConfig

    def render(
        self,
        score: Score,
        output_path: str,
        *,
        options: Mapping[str, object],
    ) -> None:
        from aimusic.render.midi_render import render_midi
        from aimusic.theory.edo import EDO

        track_instruments = options.get("track_instruments")
        render_midi(
            score,
            EDO(self.edo_config),
            output_path,
            track_instruments=track_instruments,  # type: ignore[arg-type]
        )
