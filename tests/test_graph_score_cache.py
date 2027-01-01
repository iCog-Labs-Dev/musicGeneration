"""The cached scoring path must reproduce the uncached one bit for bit."""

import unittest

from aimusic.core.core_types import BeatState
from aimusic.core.vocab import DEFAULT_VOCABULARIES
from aimusic.planning.candidates import get_valid_next_states
from aimusic.core.rng import RNGKey
from aimusic.planning.sections import EdgeSectionView, PlanningSection
from aimusic.scoring.gttm_features import TransitionWindow
from aimusic.scoring.priors import (
    NullPrior,
    PriorContext,
    PriorQuery,
    calculate_transition_log_weights,
)


def _queries(context=None):
    source = BeatState(
        meter_id=0, beat_in_bar=3, boundary_lvl=0, key_id=0,
        chord_id=0, role_id=0, head_id=0, groove_id=0,
    )
    result, _ = get_valid_next_states(source, 3, RNGKey(7), 8, proposal_budget=64)
    # Several clock values, because phrase_periodicity depends on the time index.
    return tuple(
        PriorQuery(source, state, time_index, context)
        for time_index in (3, 7, 15, 63)
        for state in result.states
    )


class TestGraphScoreCache(unittest.TestCase):
    def assert_cached_matches(self, queries, windows=None):
        kwargs = dict(
            prior=NullPrior(), windows=windows,
            vocabularies=DEFAULT_VOCABULARIES, edo=12,
        )
        expected = calculate_transition_log_weights(queries, **kwargs)
        cache: dict = {}
        for _ in range(2):  # cold, then warm
            actual = calculate_transition_log_weights(queries, gttm_cache=cache, **kwargs)
            self.assertEqual(actual, expected)

    def test_without_window(self):
        queries = _queries()
        self.assertTrue(queries)
        self.assert_cached_matches(queries)

    def test_with_explicit_bar_index(self):
        queries = _queries()
        for bar in (0, 4, 5, 16):
            self.assert_cached_matches(queries, (TransitionWindow(bar_index=bar),) * len(queries))

    def test_with_section_terms(self):
        view = EdgeSectionView(
            section=PlanningSection(name="verse", start_time=0, end_time=64, boundary_level=1),
            section_index=0, offset_in_section=4, is_section_start=False,
            target_tension=0.7, arrival_time=4,
        )
        source = _queries()[0].prev_state
        context = PriorContext(history=(source,), section_view=view)
        self.assert_cached_matches(_queries(context))


if __name__ == "__main__":
    unittest.main()
