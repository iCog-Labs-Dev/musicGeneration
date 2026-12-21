import unittest
from unittest.mock import patch
from aimusic.core.rng import RNGKey

from aimusic.planning.candidates import CandidateGenerationResult, is_legal_transition
from aimusic.core.config import PriorWeights, SBConfig, SectionStyleWeights, StyleConfig
from aimusic.core.core_types import BeatState, Layer
from aimusic.planning.graph import build_sparse_graph
from aimusic.planning import graph as graph_module
from aimusic.planning.sections import PlanningSection, SectionTimeline
from aimusic.scoring.priors import NeuralPrior
from aimusic.core.vocab import DEFAULT_VOCABULARIES


VOCABS = DEFAULT_VOCABULARIES


def state(
    *,
    meter: str = "4/4",
    beat: int = 0,
    boundary: str = "none",
    key: str = "C",
    chord: str = "Cmaj",
    role: str = "hold",
    head: str = "root",
    groove: str = "straight_8ths",
) -> BeatState:
    return BeatState(
        meter_id=VOCABS.meters.token_for_label(meter).id,
        beat_in_bar=beat,
        boundary_lvl=VOCABS.boundaries.token_for_label(boundary).id,
        key_id=VOCABS.keys.token_for_label(key).id,
        chord_id=VOCABS.chords.token_for_label(chord).id,
        role_id=VOCABS.roles.token_for_label(role).id,
        head_id=VOCABS.heads.token_for_label(head).id,
        groove_id=VOCABS.grooves.token_for_label(groove).id,
    )


class TestSparseGraphBuilder(unittest.TestCase):
    def test_groove_energy_reweights_edges_without_changing_graph_support(self):
        timeline = SectionTimeline(
            (PlanningSection("Build", 0, 3, 2, target_groove_energy_arc=(0.4, 1.0)),),
            total_beats=3,
        )
        weight = 100

        def build(energy_weight):
            graph, _ = build_sparse_graph(
                self.start_layer, self.end_layer, 3, sb_config=self.sb_config,
                style_config=self.style, vocabularies=VOCABS, key=RNGKey(42),
                d_max=self.sb_config.d_max, timeline=timeline,
                weights=PriorWeights(lambda_groove_energy=energy_weight),
            )
            return graph

        off, on = build(0), build(weight)
        self.assertEqual(on.layers, off.layers)
        self.assertNotEqual(on.edges_by_time[0], off.edges_by_time[0])
        for time, (on_layer, off_layer) in enumerate(zip(
            on.edge_diagnostics_by_time, off.edge_diagnostics_by_time, strict=True
        )):
            off_by_edge = {(edge.source, edge.target): edge for edge in off_layer}
            self.assertEqual({(edge.source, edge.target) for edge in on_layer}, set(off_by_edge))
            for edge in on_layer:
                baseline = off_by_edge[edge.source, edge.target]
                self.assertEqual(baseline.groove_energy_contribution, 0)
                self.assertEqual(edge.target_tension_contribution, baseline.target_tension_contribution)
                if time == 2:
                    self.assertIsNone(edge.target_groove_energy)
                    self.assertEqual(edge.final_log_weight, baseline.final_log_weight)
                    continue
                expected_target = (0.7, 1.0)[time]
                self.assertAlmostEqual(edge.target_groove_energy, expected_target)
                self.assertEqual(edge.realized_groove_energy, baseline.realized_groove_energy)
                self.assertAlmostEqual(
                    edge.final_log_weight, baseline.final_log_weight
                    - weight * (edge.realized_groove_energy - expected_target)**2,
                )

    def test_endpoint_heuristic_is_computed_once_per_candidate_per_layer(self):
        with patch.object(graph_module, "_pruning_score", wraps=graph_module._pruning_score) as heuristic:
            build_sparse_graph(self.start_layer, self.end_layer, 3, sb_config=self.sb_config,
                               style_config=self.style, vocabularies=VOCABS, key=RNGKey(42),
                               d_max=self.sb_config.d_max)
        keys = [(call.args[0], call.args[2]) for call in heuristic.call_args_list]
        self.assertGreater(len(keys), 0)
        self.assertEqual(len(keys), len(set(keys)))

    def setUp(self):
        self.style = StyleConfig(
            allowed_meters=("4/4", "5/4", "7/4"),
            groove_families=("straight", "syncopated", "swing"),
        )
        self.sb_config = SBConfig(horizon_t=3, k_max=3, d_max=2)
        self.weights = PriorWeights(lambda_data=0.75, lambda_gttm=1.0)
        self.prior = NeuralPrior()
        self.start_state = state(
            beat=1,
            key="C",
            chord="G7",
            role="prep",
            head="upper_approach",
            groove="straight_8ths",
        )
        self.end_state = state(
            beat=0,
            boundary="phrase",
            key="C",
            chord="Cmaj",
            role="cad",
            head="root",
            groove="straight_8ths",
        )
        self.start_layer = Layer(time_index=0, states=(self.start_state,))
        self.end_layer = Layer(time_index=3, states=(self.end_state,))

    def test_build_sparse_graph_bounds_layers_and_outdegrees(self):
        graph, _ = build_sparse_graph(
            self.start_layer,
            self.end_layer,
            3,
            sb_config=self.sb_config,
            style_config=self.style,
            vocabularies=VOCABS,
            prior=self.prior,
            weights=self.weights,
            key=RNGKey(seed=42),
            d_max=self.sb_config.d_max
        )

        self.assertEqual(len(graph.layers), 4)
        self.assertEqual(graph.layers[0], self.start_layer)
        self.assertLessEqual(max(len(layer) for layer in graph.layers), self.sb_config.k_max)
        self.assertEqual(graph.layers[-1].time_index, self.end_layer.time_index)
        self.assertIn(self.end_state, graph.layers[-1].states)

        for edge_group in graph.edges_by_time:
            by_source = {}
            for edge in edge_group:
                by_source.setdefault(edge.source, 0)
                by_source[edge.source] += 1
                legal, reason = is_legal_transition(
                    edge.source,
                    edge.target,
                    style_config=self.style,
                    vocabularies=VOCABS,
                )
                self.assertTrue(legal, msg=reason)
                self.assertIsInstance(edge.log_weight, float)
            self.assertTrue(all(count <= self.sb_config.d_max for count in by_source.values()))

        replay, replay_key = build_sparse_graph(
            self.start_layer, self.end_layer, 3, sb_config=self.sb_config,
            style_config=self.style, vocabularies=VOCABS, prior=self.prior,
            weights=self.weights, key=RNGKey(seed=42), d_max=self.sb_config.d_max,
        )
        self.assertEqual(replay, graph)
        self.assertEqual(replay_key, _)

    def test_graph_diagnostics_report_rejections_and_pruning(self):
        graph, _ = build_sparse_graph(
            self.start_layer,
            self.end_layer,
            3,
            sb_config=self.sb_config,
            style_config=self.style,
            vocabularies=VOCABS,
            prior=self.prior,
            weights=self.weights,
            key=RNGKey(seed=42),
            d_max=self.sb_config.d_max
        )

        self.assertGreater(graph.diagnostics.total_rejections, 0)
        self.assertEqual(graph.diagnostics.layer_sizes[0], 1)
        self.assertTrue(
            any(item.outdegree_pruned_count > 0 for item in graph.diagnostics.layer_diagnostics)
            or any(item.pruned_candidate_count > 0 for item in graph.diagnostics.layer_diagnostics)
        )
        self.assertTrue(
            any(
                pruned.reason in {"k_max_prune", "unreachable_endpoint"}
                for item in graph.diagnostics.layer_diagnostics
                for pruned in item.pruned_states
            )
            or any(item.outdegree_pruned_count > 0 for item in graph.diagnostics.layer_diagnostics)
        )

    def test_soft_boundary_preferences_reachability_regression(self):
        """Keep boundary preferences soft during pruning to avoid discarding reaching candidates."""
        cand_match = BeatState(0, 0, 2, 0, 0, 0, 0, 0)
        cand_nonmatch = BeatState(0, 0, 0, 0, 0, 0, 0, 0)
        end_state = BeatState(0, 1, 0, 0, 0, 0, 0, 0)

        start_layer = Layer(time_index=0, states=(self.start_state,))
        end_layer = Layer(time_index=2, states=(end_state,))

        sec1 = PlanningSection("s1", 0, 1, 0)
        sec2 = PlanningSection("s2", 1, 2, 2)
        timeline = SectionTimeline((sec1, sec2), total_beats=2)

        def mock_get_valid(prev_state, t, *args, **kwargs):
            return CandidateGenerationResult(
                time_index=t,
                source_state=prev_state,
                states=(cand_match, cand_nonmatch),
                rejections=(),
                proposed_count=2,
                unique_count=2,
            ), RNGKey(1)

        def mock_is_legal(prev, target, *args, **kwargs):
            if prev == cand_match:
                return False, "illegal"
            return True, None

        with patch("aimusic.planning.candidates.get_valid_next_states", side_effect=mock_get_valid):
            with patch("aimusic.planning.graph.is_legal_transition", side_effect=mock_is_legal):
                sb_off = SBConfig(horizon_t=2, d_max=2, k_max=2, section_guided_proposals=False)
                g_off, _ = build_sparse_graph(
                    start_layer, end_layer, 2,
                    sb_config=sb_off,
                    timeline=timeline,
                    section_guided_proposals=False,
                    key=RNGKey(42),
                    d_max=2,
                )
                self.assertEqual(g_off.diagnostics.layer_sizes, (1, 2, 1))

                sb_on = SBConfig(horizon_t=2, d_max=2, k_max=2, section_guided_proposals=True)
                g_on, _ = build_sparse_graph(
                    start_layer, end_layer, 2,
                    sb_config=sb_on,
                    timeline=timeline,
                    section_guided_proposals=True,
                    key=RNGKey(42),
                    d_max=2,
                )
                self.assertEqual(g_on.diagnostics.layer_sizes, (1, 2, 1))

    def test_configured_style_weights_applied_before_pruning(self):
        """Configured style weights are applied before pruning independently of proposal steering."""
        straight_grooves = [g for g in VOCABS.grooves if g.family == "straight"]
        swing_grooves = [g for g in VOCABS.grooves if g.family == "swing"]

        start_state = BeatState(0, 0, 0, 0, 0, 0, 0, straight_grooves[0].id)
        cand_straight = BeatState(0, 1, 0, 0, 0, 0, 0, straight_grooves[0].id)
        cand_swing = BeatState(0, 1, 0, 0, 0, 0, 0, swing_grooves[0].id)
        end_state = BeatState(0, 2, 1, 0, 0, 0, 0, straight_grooves[0].id)

        start_layer = Layer(time_index=0, states=(start_state,))
        end_layer = Layer(time_index=2, states=(end_state,))

        sec = PlanningSection("s1", 0, 2, 0, groove_family="swing")
        timeline = SectionTimeline((sec,), total_beats=2)
        style = StyleConfig(allowed_meters=("4/4",), groove_families=("straight", "swing"))

        def mock_get_valid(prev_state, t, *args, **kwargs):
            return CandidateGenerationResult(
                time_index=t,
                source_state=prev_state,
                states=(cand_straight, cand_swing),
                rejections=(),
                proposed_count=2,
                unique_count=2,
            ), RNGKey(1)

        def run_with_gw(gw: float) -> BeatState:
            weights = PriorWeights(
                lambda_data=1.0,
                lambda_gttm=0.0,
                lambda_target_tension=0.0,
                lambda_section_style=1.0,
                style_weights=SectionStyleWeights(groove_family=gw),
            )
            sb = SBConfig(horizon_t=2, d_max=1, k_max=2, section_guided_proposals=False)
            with patch("aimusic.planning.candidates.get_valid_next_states", side_effect=mock_get_valid):
                g, _ = build_sparse_graph(
                    start_layer, end_layer, 2,
                    sb_config=sb,
                    style_config=style,
                    weights=weights,
                    timeline=timeline,
                    section_guided_proposals=False,
                    key=RNGKey(42),
                    d_max=1,
                )
            return g.edges_by_time[0][0].target

        surviving_w0 = run_with_gw(0.0)
        self.assertEqual(surviving_w0, cand_straight)

        surviving_w10 = run_with_gw(10.0)
        self.assertEqual(surviving_w10, cand_swing)


class TestGroovePlanning(unittest.TestCase):
    def test_family_before_subdivision_without_losing_the_best_or_changing_the_pool(self):
        ranked = [state(beat=i) for i in range(4)]
        ranked.extend([state(groove="straight_16ths"), state(groove="syncopated_8ths")])
        result = graph_module._reserve_grooves(ranked, 4, VOCABS)
        self.assertEqual(result[:4], [ranked[0], ranked[1], ranked[5], ranked[4]])
        self.assertCountEqual(result, ranked)
        self.assertEqual(graph_module._reserve_grooves(ranked, 1, VOCABS), ranked)
        self.assertEqual(graph_module._reserve_grooves(ranked, 2, VOCABS)[:2], [ranked[0], ranked[5]])
        self.assertEqual(graph_module._reserve_grooves(ranked, 4, VOCABS, 3)[:3], ranked[:3])

    def test_phrase_uses_arrival_bar_for_mixed_meter_and_downbeats_only(self):
        from aimusic.scoring.gttm_features import TransitionWindow, groove_continuity_feature
        change = state(groove="syncopated_8ths", boundary="local")
        phrase = TransitionWindow(bar_index=4, phrase_grooves=True)
        self.assertEqual(groove_continuity_feature(state(), change, 6, phrase), 1.0)
        self.assertEqual(groove_continuity_feature(state(), state(), 6, phrase), 0.0)
        self.assertEqual(groove_continuity_feature(state(), state(beat=1), 6, phrase), 1.0)
        inner = TransitionWindow(bar_index=3, phrase_grooves=True)
        self.assertEqual(groove_continuity_feature(state(), change, 15, inner), -0.5)
        self.assertEqual(groove_continuity_feature(state(), change, 15, TransitionWindow()), -0.5)
        self.assertEqual(groove_continuity_feature(state(), change, 15, TransitionWindow(phrase_grooves=True)), 1.0)

    def test_both_passes_keep_limits_and_phrase_scores(self):
        config = SBConfig(horizon_t=20, d_max=4, k_max=8, diverse_grooves=True, phrase_grooves=True)
        graph, _ = build_sparse_graph(
            Layer(0, (state(),)), Layer(20, (state(),)), 20, sb_config=config,
            style_config=StyleConfig(allowed_meters=("4/4",)), key=RNGKey(73), d_max=4,
        )
        self.assertTrue(all(len(layer.states) <= 8 for layer in graph.layers))
        for edges in graph.edges_by_time:
            for source in {e.source for e in edges}:
                self.assertLessEqual(sum(e.source == source for e in edges), 4)
        self.assertGreater(len({s.groove_id for s in graph.layers[1].states}), 1)
        self.assertTrue(graph.edge_diagnostics_by_time[15])
        for diag in graph.edge_diagnostics_by_time[15]:
            self.assertEqual(diag.raw_feature_contributions['groove_continuity'],
                             float(diag.source.groove_id != diag.target.groove_id))


if __name__ == "__main__":
    unittest.main()
