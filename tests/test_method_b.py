import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import mido
import numpy as np

from aimusic.app.cli import main
from aimusic.core.config import PlanConfig, PlanMethod, StyleConfig
from aimusic.core.rng import RNGKey
from aimusic.planning import plans


def config(mid=2, **kwargs):
    return plans.MethodBRunConfig(
        total_beats=4, style_config=StyleConfig(allowed_meters=("4/4",), groove_families=("straight",)),
        plan_config=PlanConfig(method=PlanMethod.METHOD_B, loop_midpoint=mid), **kwargs,
    )


class MethodBTests(unittest.TestCase):
    def test_marginals_and_replay(self):
        for sample, edo in [(False, 12), (True, 19)]:
            cfg = config(use_sampling=sample, edo=edo)
            result, key = plans.run_method_b(cfg, key=RNGKey(11))
            replay, _ = plans.run_method_b(cfg, key=RNGKey(11))
            self.assertEqual(key, RNGKey(11).next_key())
            self.assertEqual(result.path, replay.path)
            left, right = result.section_results
            self.assertEqual(result.path, left.path + right.path[1:])
            self.assertEqual(result.path[2], right.path[0])
            self.assertEqual(len(result.path), 5)
            self.assertTrue(np.isfinite(result.path_score))
            for a, b in [(left.end_mass, right.start_mass), (left.start_mass, right.end_mass)]:
                self.assertGreater(len(a.effective.layer.states), 1)
                self.assertEqual(a.effective.layer.states, b.effective.layer.states)
                self.assertEqual(a.effective.probabilities, b.effective.probabilities)
                for side in (a, b):
                    np.testing.assert_allclose(side.realized_probabilities, a.effective.probabilities,
                                               atol=cfg.endpoint_marginal_tolerance, rtol=0)

    def test_singleton(self):
        result, _ = plans.run_method_b(config(endpoint_mode=plans.EndpointMode.SINGLETON), key=RNGKey(11))
        self.assertEqual(result.path[0], result.path[-1])
        for leg in result.section_results:
            self.assertEqual(len(leg.start_mass.effective.layer), 1)
            self.assertEqual(len(leg.end_mass.effective.layer), 1)

    def test_invalid_midpoint(self):
        for mid in (0, 4, 5):
            with self.assertRaises(ValueError):
                config(mid)

    def test_unreachable_midpoint(self):
        build = plans.build_sparse_graph

        def disconnect(*args, **kwargs):
            graph, key = build(*args, **kwargs)
            if kwargs["section_context"].section_name == "leg1":
                missing = graph.layers[-1].states[-1]
                edges = tuple(e for e in graph.edges_by_time[-1] if e.target != missing)
                graph = replace(graph, edges_by_time=graph.edges_by_time[:-1] + (edges,),
                                edge_diagnostics_by_time=())
            return graph, key

        with patch.object(plans, "build_sparse_graph", side_effect=disconnect):
            with self.assertRaises(plans.SectionPlanningError) as error:
                plans.run_method_b(config(), key=RNGKey(11))
        self.assertIsInstance(error.exception.__cause__, plans.EndpointReachabilityError)

    def test_cli_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("sys.argv", ["aimusic", "generate", "--method", "b", "--beats", "4",
                                    "--loop-midpoint", "2", "--seed", "11", "--meter", "4/4",
                                    "--phrase-periodicity", "1", "--harmonic-rhythm", "0.5",
                                    "--decoder-style", "natural", "--out", tmp]):
                main()
            root = Path(tmp)
            manifest = json.loads(next(root.glob("*_manifest.json")).read_text())
            self.assertEqual(manifest["config"]["run_config"]["plan_config"]["method"], "method_b")
            weights = manifest["config"]["run_config"]["prior_weights"]
            self.assertEqual(weights["phrase_periodicity"], 1.0)
            self.assertEqual(weights["harmonic_rhythm"], 0.5)
            self.assertEqual(len(manifest["sb_stats"]["sections"]), 2)
            self.assertTrue(manifest["sb_stats"]["converged"])
            self.assertAlmostEqual(manifest["sb_stats"]["path_score"],
                                   sum(leg["path_score"] for leg in manifest["sb_stats"]["sections"]))
            self.assertTrue(next(root.glob("run_*")).is_dir())
            self.assertTrue(json.loads(next(root.glob("*_score.json")).read_text())["note_events"])
            midi = mido.MidiFile(str(next(root.glob("*.mid"))))
            self.assertTrue(any(msg.type == "note_on" and msg.velocity for msg in midi))
