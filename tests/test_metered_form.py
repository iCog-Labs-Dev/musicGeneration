import unittest

from aimusic.core.config import StyleConfig
from aimusic.core.core_types import BeatState
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import build_default_vocabularies
from aimusic.planning.metered_form import FormBar, solve_metered_form
from aimusic.scoring.priors import NullPrior, PriorContext


class ChordPreference:
    def __init__(self, chord_id: int) -> None:
        self.chord_id = chord_id

    def logp_next(self, prev_state: BeatState, next_state: BeatState, t: int,
                  context: PriorContext | None = None) -> float:
        return 0.0 if next_state.chord_id == self.chord_id else -20.0


class TestMeteredForm(unittest.TestCase):
    def test_prior_changes_optional_harmony_but_not_locked_bars_or_meter(self) -> None:
        vocab = build_default_vocabularies(StyleConfig(allowed_meters=("7/8", "4/4", "5/4")), edo=12)
        tonic, dominant = (0, "maj"), (7, "7")
        options = ((5, "maj"), (6, "maj"))
        bars = (FormBar("7/8", (tonic,), True), FormBar("7/8", options),
                FormBar("4/4", (dominant,), True), FormBar("5/4", (tonic,), True))
        chord_id = {(chord.root_pc, chord.quality): chord.id for chord in vocab.chords}

        neutral, solution = solve_metered_form(bars, tonic=0, vocabularies=vocab,
                                               prior=NullPrior(), key=RNGKey(42), sample=False)
        # GTTM gives the two legal transitions different weights on the same groove and head.
        edges = solution.problem.graph.edges_by_time[6]
        source, target = neutral[6:8]
        matched = {e.target.chord_id: e.log_weight for e in edges if e.source == source
                   and e.target.groove_id == target.groove_id and e.target.head_id == target.head_id}
        self.assertEqual(set(matched), {chord_id[option] for option in options})
        self.assertNotEqual(matched[chord_id[options[0]]], matched[chord_id[options[1]]])

        for option in options:
            path, solved = solve_metered_form(bars, tonic=0, vocabularies=vocab,
                                              prior=ChordPreference(chord_id[option]), key=RNGKey(42), sample=False)
            self.assertTrue(solved.trace.converged)
            self.assertEqual([s.beat_in_bar for s in path[:-1]], list(range(7)) * 2 + list(range(4)) + list(range(5)))
            self.assertEqual([s.meter_id for s in path], [s.meter_id for s in neutral])
            self.assertEqual([s.chord_id for s in path], [chord_id[tonic]] * 7 + [chord_id[option]] * 7
                             + [chord_id[dominant]] * 4 + [chord_id[tonic]] * 6)
