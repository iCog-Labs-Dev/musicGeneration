import json
import unittest
from dataclasses import replace

from aimusic.core.config import (
    DecodeConfig, NeuralPriorConfig, PlanConfig, PlanMethod, PriorFactorization, PriorWeights,
    SectioningStrategy, StyleConfig,
)
from aimusic.core.core_types import BeatState
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import build_default_vocabularies
from aimusic.decoding.natural import _place_head, build_decode_context
from aimusic.planning import plans
from aimusic.planning.candidates import NeighborCache, apply_meter_constraints, get_valid_next_states
from aimusic.scoring.gttm_features import TransitionWindow, weighted_feature_breakdown
from aimusic.scoring.priors import NeuralPrior, NeuralPriorSession, PriorQuery, load_neural_prior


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
        self.assertEqual(len(report.failed_arms), 1)
        self.assertEqual(report.arms[2].diagnostics.total_sections, 2)
        self.assertEqual(report.arms[3].diagnostics.sections[1].start_time, 4)
        self.assertIn("leg1", report.format_summary())
        diag = report.arms[0].result.graph.diagnostics
        self.assertGreater(diag.prior_stats.total_queries, 0)
        self.assertGreater(diag.neighbor_cache_hits, 0)
        with self.assertRaises(ValueError):
            plans.run_comparison([invalid], raise_on_arm_error=True)

    def test_edo_gap_and_planner_motion(self):
        self.assertEqual(_place_head(4, "leap", 57, 61, (30, 90), 19, 16), 61)
        w = PriorWeights(head_motion=1)
        leap = weighted_feature_breakdown(ROOT, replace(ROOT, head_id=3), 0, weights=w)
        step = weighted_feature_breakdown(ROOT, replace(ROOT, head_id=6), 0, weights=w)
        self.assertLess(leap["head_motion"], 0)
        self.assertGreater(step["head_motion"], 0)

    def test_strict_grid_and_meter_changes(self):
        style = StyleConfig(strict_phrase_grid=True, allowed_meters=("4/4", "5/4"))
        vocab = build_default_vocabularies()
        target = replace(ROOT, meter_id=vocab.meters.token_for_label("5/4").id, boundary_lvl=2)
        last = replace(ROOT, beat_in_bar=3)
        self.assertTrue(apply_meter_constraints(last, target, style, vocab)[0])
        self.assertFalse(apply_meter_constraints(ROOT, target, style, vocab)[0])
        self.assertFalse(apply_meter_constraints(last, replace(target, boundary_lvl=0), style, vocab)[0])
        cfg = plans.MethodARunConfig(total_beats=8, seed=11, style_config=replace(style, allowed_meters=("4/4",)))
        result, _ = plans.run_method_a(cfg, key=RNGKey(11))
        self.assertTrue(result.graph.layers[4].states)
        self.assertTrue(all(s.boundary_lvl < 2 for s in result.graph.layers[4].states))

    def test_mixed_model_only_falls_back_for_failed_stream(self):
        class Streams:
            def score_transition(self, query):
                if query.factorization_mode is PriorFactorization.WHOLE_STATE:
                    return -2.0
                if dict(query.metadata)["stream"] == "key":
                    raise RuntimeError("key stream unavailable")
                return -1.0

        cfg = NeuralPriorConfig(factorization_mode=PriorFactorization.MIXED)
        manifest = replace(NeuralPrior(cfg).manifest, token_streams=("key", "chord"))
        prior = load_neural_prior(cfg, model=Streams(), manifest_override=manifest)
        with self.assertRaises(RuntimeError):
            NeuralPriorSession(prior, per_stream=True).score(ROOT, ROOT, 0)
        session = NeuralPriorSession(prior, per_stream=True, allow_fallback=True)
        key = NeuralPrior(cfg, replace(manifest, token_streams=("key",)))
        fallback = key._score_placeholder(PriorQuery(ROOT, ROOT, 0).tokenize())
        self.assertAlmostEqual(session.score(ROOT, ROOT, 0), -2 + 0.25 * (fallback - 1))
        self.assertEqual(session.finalize().fallback_count, 1)

    def test_local_meter_ids_and_odd_meter_accents(self):
        for signature, accent in [("5/4", 3), ("7/4", 4)]:
            vocab = build_default_vocabularies(StyleConfig(allowed_meters=(signature,)))
            beat = replace(ROOT, beat_in_bar=accent)
            scores = weighted_feature_breakdown(ROOT, beat, 0, vocabularies=vocab)
            self.assertEqual(scores["beat_position_validity"], 0)
            self.assertGreater(scores["strong_beat_bias"], 0)
