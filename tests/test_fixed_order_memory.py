"""Regression tests for opt-in fixed-order augmented graph semantics."""
from collections import defaultdict
from dataclasses import replace
import unittest
from unittest.mock import patch

from aimusic.core.config import SBConfig
from aimusic.core.core_types import (
    AugmentedBeatState, BeatState, EndpointDistribution, Layer, ScoreSection, augment_state, musical_state,
)
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import DEFAULT_VOCABULARIES
from aimusic.planning.candidates import CandidateGenerationResult
from aimusic.planning.graph import build_sparse_graph
from aimusic.planning.performance import AugmentedPlayingState, PlayingState, performance_form, without_history
from aimusic.planning.plans import MethodARunConfig, run_method_a
from aimusic.planning.sb import build_sb_problem, solve_sb
from aimusic.scoring.priors import NullPrior, build_prior_context
from tests import test_graph


class FixedOrderMemoryTests(unittest.TestCase):
    def test_window_shift_and_merging(self):
        a, b, c, d = (BeatState(0, 0, 0, 0, i, 0, 0, 0) for i in range(4))
        self.assertEqual(augment_state((a, b)).advance(c, 2).history, (b, c))
        self.assertEqual(augment_state((d, b)).advance(c, 2),
                         augment_state((a, b)).advance(c, 2))
        self.assertNotEqual(augment_state((a, b)), augment_state((d, b)))
        self.assertEqual(musical_state(augment_state((a, b))), b)

    def test_performance_preserves_history_in_graph_and_selected_motif_in_path(self):
        form = performance_form("progressive-rock", (ScoreSection("Riff", 4, 4, 1),), .8)
        cfg = MethodARunConfig(total_beats=4, seed=7, use_sampling=True,
                               sb_config=SBConfig(horizon_t=4, k_max=16, d_max=8, memory_order=2))
        result, _ = run_method_a(cfg, key=RNGKey(7), performance=form)
        for t in range(1, 4):
            selected = result.path[t]
            self.assertIsInstance(selected, PlayingState)
            candidates = result.graph.layers[t].states
            self.assertTrue(all(isinstance(s, AugmentedPlayingState) for s in candidates))
            self.assertTrue(any(without_history(s) == selected and s.history[-2] == musical_state(result.path[t-1])
                                for s in candidates))
            self.assertEqual(result.sampled_path.path[t], selected)

    def test_context_contains_history(self):
        a, b = (BeatState(0, 0, 0, 0, i, 0, 0, 0) for i in range(2))
        ctx = build_prior_context(b, time_index=4, end_time=9, history=(a, b))
        self.assertEqual(ctx.history, (a, b))
        self.assertIn(('history_semantics', 'fixed_order_augmented'), ctx.metadata)

    def test_graph_and_terminal_projection(self):
        fixture = test_graph.TestSparseGraphBuilder()
        fixture.setUp()
        cfg = SBConfig(horizon_t=3, k_max=6, d_max=2, memory_order=2)
        def make_graph():
            return build_sparse_graph(
                fixture.start_layer, fixture.end_layer, 3,
                sb_config=cfg, style_config=fixture.style,
                vocabularies=DEFAULT_VOCABULARIES, prior=fixture.prior,
                weights=fixture.weights, key=RNGKey(seed=42), d_max=2,
            )
        graph, key = make_graph()
        self.assertEqual((graph, key), make_graph())
        self.assertEqual(graph.layers[-1], fixture.end_layer)
        self.assertTrue(all(type(s) is BeatState for s in graph.layers[-1].states))
        self.assertTrue(all(type(s) is BeatState for s in graph.layers[0].states))
        self.assertEqual({musical_state(s) for s in graph.layers[-1].states},
                         {fixture.end_state})
        for group in graph.edges_by_time:
            for edge in group:
                if type(edge.target) is not BeatState:
                    previous = (edge.source.history if hasattr(edge.source, "history")
                                else (edge.source,))
                    self.assertEqual(edge.target.history,
                                     (*previous, musical_state(edge.target))[-2:])
        problem = build_sb_problem(
            graph, EndpointDistribution(fixture.start_layer, (1.0,)),
            EndpointDistribution(fixture.end_layer, (1.0,)), sb_config=cfg,
        )
        solution = solve_sb(problem)
        self.assertTrue(solution.trace.converged)
        self.assertAlmostEqual(sum(solution.marginals.node_marginals_by_layer[-1]), 1.0)
        self.assertAlmostEqual(sum(solution.marginals.node_marginals_by_layer[0]), 1.0)

    def test_builder_rejects_augmented_boundaries(self):
        fixture = test_graph.TestSparseGraphBuilder()
        fixture.setUp()
        for name, start, end in (
            ("start_layer", Layer(0, (augment_state((fixture.start_state,)),)), fixture.end_layer),
            ("end_layer", fixture.start_layer, Layer(3, (augment_state((fixture.end_state,)),))),
        ):
            with self.subTest(boundary=name), self.assertRaisesRegex(ValueError, name):
                build_sparse_graph(start, end, 3, key=RNGKey(seed=42), d_max=2)

    def test_plan_diagnostics_report_resolved_memory_order(self):
        config = MethodARunConfig(
            total_beats=2, sb_config=SBConfig(horizon_t=2, memory_order=3),
        )
        plan, _ = run_method_a(config, key=RNGKey(seed=11))
        self.assertEqual(plan.diagnostics.memory_order, 3)


class FixedOrderPruningTests(unittest.TestCase):
    def setUp(self):
        fixture = test_graph.TestSparseGraphBuilder()
        fixture.setUp()
        self.start, self.end = fixture.start_layer, fixture.end_layer
        self.style = fixture.style
        root = test_graph.state(beat=2, role="prep")
        self.first_targets = (root, test_graph.state(beat=2, role="prep", head="upper_approach"))
        self.preferred = test_graph.state(beat=3, role="prep")
        self.other = test_graph.state(beat=3, role="prep", head="upper_approach")
        proposals = patch(
            "aimusic.planning.candidates.MetricBoundCandidates.__call__", side_effect=self._propose,
        )
        proposals.start()
        self.addCleanup(proposals.stop)

    def _propose(self, source, time_index, *, key, **kwargs):
        states = self.first_targets if time_index == 0 else (self.preferred, self.other)
        return CandidateGenerationResult(
            time_index, source, states, proposed_count=len(states), unique_count=len(states),
        ), key

    def _build(self, config):
        return build_sparse_graph(
            self.start, self.end, 3, sb_config=config, style_config=self.style,
            prior=NullPrior(), key=RNGKey(seed=42), d_max=config.d_max,
        )[0]

    def test_quota_preserves_coverage_at_fixed_width(self):
        config = SBConfig(horizon_t=3, k_max=2, d_max=2, memory_order=2)

        def pruning_score(node, *args, **kwargs):
            return float(musical_state(node) == self.preferred)

        with patch("aimusic.planning.graph._pruning_score", side_effect=pruning_score):
            unrestricted = self._build(config)
            limited = self._build(replace(config, max_histories_per_state=1))
            quota_only = self._build(replace(config, k_max=4, max_histories_per_state=1))

        self.assertEqual(tuple(map(musical_state, unrestricted.layers[2])), (self.preferred,) * 2)
        for graph in (limited, quota_only):
            self.assertEqual(set(map(musical_state, graph.layers[2])), {self.preferred, self.other})
            reasons = {item.reason for item in graph.diagnostics.layer_diagnostics[1].pruned_states}
            self.assertIn("history_quota_prune", reasons)
            self.assertEqual({edge.target for edge in graph.edges_by_time[1]}, set(graph.layers[2]))
        retained_preferred = next(node for node in limited.layers[2] if musical_state(node) == self.preferred)
        self.assertIsInstance(retained_preferred, AugmentedBeatState)
        self.assertEqual(retained_preferred, min(unrestricted.layers[2], key=BeatState.sort_key))

    def test_history_blind_bridge_marginals_are_invariant_under_augmentation(self):
        config = SBConfig(horizon_t=3, k_max=8, d_max=2)
        projected_marginals = []
        for order in (1, 2, 3):
            resolved = replace(config, memory_order=order)
            graph = self._build(resolved)
            self.assertEqual(len(graph.layers[2]), 2 if order == 1 else 4)
            self.assertTrue(all(not layer.pruned_states for layer in graph.diagnostics.layer_diagnostics))
            solution = solve_sb(build_sb_problem(
                graph, EndpointDistribution(self.start, (1.0,)),
                EndpointDistribution(self.end, (1.0,)), sb_config=resolved,
            ))
            self.assertTrue(solution.trace.converged)
            edge_marginals = []
            for edges, masses in zip(graph.edges_by_time, solution.marginals.edge_marginals_by_time):
                projected = defaultdict(float)
                for edge, mass in zip(edges, masses):
                    projected[musical_state(edge.source), musical_state(edge.target)] += mass
                edge_marginals.append(projected)
            projected_marginals.append(edge_marginals)

        for augmented in projected_marginals[1:]:
            for expected, actual in zip(projected_marginals[0], augmented):
                self.assertEqual(expected.keys(), actual.keys())
                for transition, mass in expected.items():
                    self.assertAlmostEqual(mass, actual[transition])

    def test_quota_does_not_change_first_order_graph(self):
        config = SBConfig(horizon_t=3, k_max=2, d_max=2)
        self.assertEqual(self._build(config), self._build(replace(config, max_histories_per_state=1)))
