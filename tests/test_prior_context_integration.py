"""Acceptance coverage for the planner's prior contract."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from aimusic.core.config import NeuralPriorConfig, SBConfig
from aimusic.core.core_types import BeatState, Layer, musical_state
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import DEFAULT_VOCABULARIES, build_default_vocabularies
from aimusic.planning.candidates import CandidateGenerationResult
from aimusic.planning.graph import build_sparse_graph
from aimusic.scoring.priors import (
    NeuralPrior,
    NeuralPriorManifest,
    PriorContext,
    PriorQuery,
    SectionSpan,
    calculate_transition_score_breakdowns,
    prior_logps,
)
from tests import test_graph


class HistoryPrior:
    def __init__(self):
        self.queries = []

    def logp_next(self, prev_state, next_state, t, context=None):
        query = PriorQuery(prev_state, next_state, t, context)
        self.queries.append(query)
        if type(prev_state) is not BeatState or type(next_state) is not BeatState:
            raise AssertionError("prior events must be plain musical states")
        if len(context.history) == 2:
            return -float(context.history[0].chord_id)
        return 0.0


class BatchedHistoryPrior(HistoryPrior):
    def logp_next_batch(self, queries):
        return tuple(
            self.logp_next(item.prev_state, item.next_state, item.time_index, item.context)
            for item in queries
        )


class RecordingModel:
    supports_partial_targets = True

    def __init__(self):
        self.queries = []

    def score_transition(self, query):
        self.queries.append(query)
        return 0.0


class TestPriorContextIntegration(unittest.TestCase):
    def setUp(self):
        self.fixture = test_graph.TestSparseGraphBuilder()
        self.fixture.setUp()
        self.start = Layer(10, self.fixture.start_layer.states)
        self.end = Layer(13, self.fixture.end_layer.states)
        self.config = SBConfig(horizon_t=3, k_max=8, d_max=2, memory_order=2)
        self.sections = (SectionSpan("intro", 9, 11), SectionSpan("verse", 11, 13))

    def _build(self, prior, *, config=None, end=None, vocabularies=DEFAULT_VOCABULARIES, edo=12):
        cfg = self.config if config is None else config
        return build_sparse_graph(
            self.start, self.end if end is None else end, 3,
            sb_config=cfg, style_config=self.fixture.style,
            prior=prior, key=RNGKey(seed=42), d_max=cfg.d_max,
            sections=self.sections, vocabularies=vocabularies, edo=edo,
        )[0]

    def test_real_proposals_and_edges_share_absolute_time_and_section_context(self):
        model = RecordingModel()
        terminal = self.end.states[0]
        alternate = replace(terminal, chord_id=self.start.states[0].chord_id)

        for end in (self.end, Layer(13, (terminal, alternate))):
            with self.subTest(terminal_count=len(end)):
                model.queries.clear()
                config = replace(self.config, prior_guided_proposals=True)
                self._build(NeuralPrior(model=model), config=config, end=end)
                guidance = [q for q in model.queries if q.target_streams == ("chord",)]
                scoring = [q for q in model.queries if q.target_streams != ("chord",)]
                self.assertEqual({q.time_index for q in guidance}, {10, 11})
                self.assertEqual({q.time_index for q in scoring}, {10, 11, 12})
                self.assertTrue(all(q.bos_padding == 1 for q in guidance if q.time_index == 10))
                hint_count = 1 if len(end) == 1 else 0
                for query in model.queries:
                    meta = dict(query.metadata)
                    self.assertEqual(meta["graph_time"], str(query.time_index))
                    self.assertEqual(query.section_name, "intro" if query.time_index == 10 else "verse")
                    expected_offset = 1 if query.time_index == 10 else query.time_index - 11
                    self.assertEqual(meta["section_beat_offset"], str(expected_offset))
                    self.assertEqual(len(query.future_hint_tokens), hint_count)
                    if hint_count:
                        self.assertEqual(query.future_hint_tokens.chord_ids, (terminal.chord_id,))

                def source_context(q):
                    return q.time_index, q.prev_event, q.history_tokens, q.metadata, q.section_name

                guided_contexts = {source_context(q) for q in guidance}
                scored_contexts = {source_context(q) for q in scoring if q.time_index < 12}
                self.assertTrue(scored_contexts <= guided_contexts)

    def test_history_distinguishes_same_local_transition_and_preserves_batch_parity(self):
        arrivals = (
            test_graph.state(beat=2, chord="Amin", role="prep"),
            test_graph.state(beat=2, chord="Fmaj", role="prep"),
        )
        shared = test_graph.state(beat=3, chord="Cmaj", role="prep")

        def propose(source, t, *, key, **kwargs):
            states = arrivals if t == 10 else (shared,)
            return CandidateGenerationResult(
                t, source, states, proposed_count=len(states), unique_count=len(states),
            ), key

        scalar = HistoryPrior()
        batched = BatchedHistoryPrior()
        with patch("aimusic.planning.candidates.MetricBoundCandidates.__call__", side_effect=propose):
            order_two = self._build(scalar)
            self.assertEqual(order_two, self._build(batched))
            order_one = self._build(HistoryPrior(), config=replace(self.config, memory_order=1))
        self.assertEqual(scalar.queries, batched.queries)
        edges = order_two.edge_diagnostics_by_time[-1]
        self.assertEqual(len(edges), 2)
        self.assertEqual({musical_state(edge.source) for edge in edges}, {shared})
        self.assertEqual({edge.target for edge in edges}, set(self.end.states))
        self.assertEqual({edge.data_logp for edge in edges}, {-float(s.chord_id) for s in arrivals})
        self.assertEqual(len(order_one.edge_diagnostics_by_time[-1]), 1)

    def test_preflight_rejects_invalid_models_before_proposal_or_scoring(self):
        chords = DEFAULT_VOCABULARIES.chords
        tokens = tuple(replace(token, label=f"trained:{token.label}") for token in chords)
        mismatched = replace(DEFAULT_VOCABULARIES, chords=replace(chords, tokens=tokens))
        specs = (
            (NeuralPriorManifest(memory_order=3), None, 12, DEFAULT_VOCABULARIES, "memory_order"),
            (NeuralPriorManifest(expected_edo=12), None, 19,
             build_default_vocabularies(edo=19), "12-EDO"),
            (NeuralPriorManifest(), mismatched, 12, DEFAULT_VOCABULARIES, "chord token"),
        )
        for manifest, expected, edo, vocabularies, message in specs:
            with self.subTest(message=message):
                model = RecordingModel()
                prior = NeuralPrior(manifest=manifest, model=model, expected_vocabularies=expected)
                with patch("aimusic.planning.candidates.MetricBoundCandidates.__call__") as propose:
                    with self.assertRaisesRegex(ValueError, message):
                        self._build(prior, edo=edo, vocabularies=vocabularies)
                    propose.assert_not_called()
                self.assertEqual(model.queries, [])

    def test_repeated_data_queries_reuse_scores_without_merging_histories(self):
        source = self.start.states[0]
        target = test_graph.state(beat=2, role="prep")
        first = PriorQuery(source, target, 10, PriorContext(history=(target, source)))
        second = PriorQuery(source, target, 10, PriorContext(history=(source, source)))
        prior = HistoryPrior()
        results = calculate_transition_score_breakdowns((first, second, first), prior=prior)
        self.assertEqual(prior.queries, [first, second])
        self.assertEqual(results[0], results[2])
        self.assertNotEqual(results[0].data_logp, results[1].data_logp)

    def test_partial_target_scalar_fallback_and_invalid_batch_output(self):
        source, target = self.start.states[0], self.end.states[0]
        query = PriorQuery(source, target, 10, target_streams=("chord",))
        model = RecordingModel()
        prior = NeuralPrior(
            model=model, config=NeuralPriorConfig(supports_batch_scoring=False),
        )
        self.assertEqual(prior_logps(prior, (query,)), (0.0,))
        self.assertEqual(model.queries[0].target_streams, ("chord",))

        with self.assertRaisesRegex(ValueError, "one score per query"):
            with patch.object(BatchedHistoryPrior, "logp_next_batch", return_value=()):
                prior_logps(BatchedHistoryPrior(), (query,))
        with self.assertRaisesRegex(ValueError, "finite"):
            with patch.object(BatchedHistoryPrior, "logp_next_batch", return_value=(float("nan"),)):
                prior_logps(BatchedHistoryPrior(), (query,))
