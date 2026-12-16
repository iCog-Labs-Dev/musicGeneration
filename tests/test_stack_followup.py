import json
import unittest
from dataclasses import replace

from aimusic.core.config import (
    DecodeConfig, NeuralPriorConfig, PlanConfig, PlanMethod, PriorWeights,
    SectioningStrategy, StyleConfig,
)
from aimusic.core.core_types import BeatState
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import build_default_vocabularies
from aimusic.decoding.natural import build_decode_context
from aimusic.planning import plans
from aimusic.planning.candidates import NeighborCache, get_valid_next_states
from aimusic.scoring.gttm_features import TransitionWindow, weighted_feature_breakdown
from aimusic.scoring.priors import NeuralPrior, NeuralPriorSession, PriorQuery


ROOT = BeatState(0, 0, 0, 0, 0, 0, 1, 0)


class BatchModel:
    def __init__(self):
        self.sizes = []

    def score_transition(self, query):
        return -0.5

    def score_transition_batch(self, queries):
        self.sizes.append(len(queries))
        return (-0.5,) * len(queries)


class StackTests(unittest.TestCase):
    def test_head_motion_and_reset(self):
        for edo in (12, 19):
            vocabs = build_default_vocabularies(edo=edo)
            states = [replace(ROOT, head_id=h, beat_in_bar=i % 4)
                      for i, h in enumerate((1, 1, 6, 3, 0, 1))]
            ctx = build_decode_context(states, vocabs, DecodeConfig(), edo)
            self.assertEqual([b.head_motion for b in ctx.beats],
                             ["none", "repeat", "step", "leap", "none", "none"])

    def test_grid_and_harmony_are_opt_in(self):
        target = replace(ROOT, boundary_lvl=2, chord_id=1)
        weights = PriorWeights(phrase_periodicity=1, harmonic_rhythm=1)
        off = weighted_feature_breakdown(ROOT, target, 11, weights=weights)
        on = weighted_feature_breakdown(ROOT, target, 11, weights=weights, window=TransitionWindow(bar_index=4))
        weak = weighted_feature_breakdown(ROOT, replace(target, beat_in_bar=1, boundary_lvl=0), 0, weights=weights)
        self.assertLess(off["phrase_periodicity"], 0)
        self.assertGreater(on["phrase_periodicity"], 0)
        self.assertGreater(on["harmonic_rhythm"], weak["harmonic_rhythm"])
        for name in ("phrase_periodicity", "harmonic_rhythm"):
            self.assertEqual(weighted_feature_breakdown(ROOT, target, 11)[name], 0)

    def test_cache_does_not_change_candidates_or_next_key(self):
        vocab = build_default_vocabularies()
        cache = NeighborCache(vocab, maxsize=8)
        for seed in (4, 4, 9):
            args = (ROOT, 0, RNGKey(seed), 4)
            self.assertEqual(get_valid_next_states(*args, vocabularies=vocab, neighbor_cache=cache),
                             get_valid_next_states(*args, vocabularies=vocab))
        self.assertGreater(cache.head_ids.cache_info().hits, 0)
        self.assertLessEqual(cache.head_ids.cache_info().currsize, 8)

    def test_chunking_and_failure_policy(self):
        queries = [PriorQuery(ROOT, ROOT, i) for i in range(5)]
        model = BatchModel()
        prior = NeuralPrior(NeuralPriorConfig(batch_size=2), model=model)
        session = NeuralPriorSession(prior)
        self.assertEqual(session.score_batch(queries), (-0.5,) * 5)
        self.assertEqual(model.sizes, [2, 2, 1])
        self.assertEqual(session.finalize().batch_count, 3)
        with self.assertRaises(RuntimeError):
            session.score(ROOT, ROOT, 0)

        class Broken(BatchModel):
            def score_transition_batch(self, queries):
                return ()

        broken = NeuralPrior(model=Broken())
        with self.assertRaises(ValueError):
            NeuralPriorSession(broken).score_batch(queries)
        fallback = NeuralPriorSession(broken, allow_fallback=True)
        self.assertEqual(fallback.score_batch(queries), NeuralPrior().logp_next_batch(queries))
        self.assertEqual(fallback.finalize().fallback_count, 5)

    def test_all_comparison_modes_and_failure_isolation(self):
        style = StyleConfig(allowed_meters=("4/4",), groove_families=("straight",))
        a = plans.MethodARunConfig(total_beats=4, style_config=style, seed=11)
        b = plans.MethodBRunConfig(total_beats=4, style_config=style, seed=11,
                                   plan_config=PlanConfig(method=PlanMethod.METHOD_B, loop_midpoint=2))
        sections = replace(a, total_beats=8, plan_config=PlanConfig(
            sectioning_strategy=SectioningStrategy.SECTION_WISE, section_names=("intro", "theme"),
        ))
        spec = plans.ComparisonRunSpec
        invalid = spec("invalid", a, vocabularies=build_default_vocabularies(edo=19))
        report = plans.run_comparison([spec("global", a, NeuralPrior()), invalid,
                                       spec("loop", b), spec("sections", sections)])
        rows = report.to_dict()["arms"]
        json.dumps(rows, allow_nan=False)
        self.assertEqual([r["succeeded"] for r in rows], [True, False, True, True], rows)
        self.assertEqual([len(r["diagnostics"]["solves"]) for r in rows if r["succeeded"]], [1, 2, 2])
        diag = report.arms[0].result.graph.diagnostics
        self.assertGreater(diag.prior_stats.total_queries, 0)
        self.assertGreater(diag.neighbor_cache_hits, 0)
        with self.assertRaises(ValueError):
            plans.run_comparison([invalid], raise_on_arm_error=True)
