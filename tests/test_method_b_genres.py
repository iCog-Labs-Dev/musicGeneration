"""Genre forms use a global musical timeline through both Method B solves."""
from unittest import TestCase

from aimusic.core.config import PlanConfig, PlanMethod, SBConfig, StyleConfig
from aimusic.core.core_types import ScoreSection
from aimusic.core.rng import RNGKey
from aimusic.planning.performance import performance_form
from aimusic.planning.plans import EndpointMode, MethodBRunConfig, PlanningSection, run_method_b


class TestGenreLoop(TestCase):
    def test_prog_return_to_seven(self):
        segments = (ScoreSection("Riff", 7, 8, 1), ScoreSection("Bridge", 5, 4, 2),
                    ScoreSection("Chorus", 4, 4, 1))
        performance = performance_form("progressive-rock", segments, 0.8)
        form = (("7/8", 7), ("5/4", 10), ("4/4", 4))
        chords = ((4, "min"),)*7 + ((7, "maj"),)*10 + ((2, "maj"),)*4
        for mid, mode in [(12, EndpointMode.DISTRIBUTION), (7, EndpointMode.SINGLETON)]:
            config = MethodBRunConfig(
                total_beats=21, use_sampling=mid == 12, endpoint_mode=mode,
                plan_config=PlanConfig(method=PlanMethod.METHOD_B, loop_midpoint=mid),
                style_config=StyleConfig(allowed_meters=("7/8", "5/4", "4/4"),
                                         groove_families=("straight", "syncopated")),
                sb_config=SBConfig(horizon_t=21, k_max=16, proposal_budget=48))
            plan, _ = run_method_b(config, key=RNGKey(73), meter_form=form,
                                   harmony_form=chords, performance=performance)
            self.assertEqual(len(plan.path), 22)
            left, right = plan.section_results
            self.assertEqual(left.path[-1], right.path[0])
            self.assertEqual(left.end_mass.effective.layer.states, right.start_mass.effective.layer.states)
            self.assertEqual(left.start_mass.effective.probabilities, right.end_mass.effective.probabilities)
            if mode == EndpointMode.SINGLETON:
                self.assertEqual(plan.path[0], plan.path[-1])
            self.assertEqual(plan.diagnostics.section_tags, ("Riff", "Bridge", "Chorus"))
            vocab = plan.vocabularies
            self.assertEqual([vocab.meters.token_for_id(s.meter_id).label for s in plan.path],
                             ["7/8"]*7 + ["5/4"]*10 + ["4/4"]*4 + ["7/8"])
            self.assertEqual([vocab.chords.token_for_id(s.chord_id).root_pc for s in plan.path],
                             [4]*7 + [7]*10 + [2]*4 + [4])

    def test_fusion_chart_through_midpoint(self):
        for width in (4, 5):
            meter = f"{width}/4"
            total = width * 4
            config = MethodBRunConfig(
                total_beats=total,
                plan_config=PlanConfig(method=PlanMethod.METHOD_B, loop_midpoint=width * 2),
                style_config=StyleConfig(allowed_meters=(meter,), groove_families=("straight", "syncopated")),
                sb_config=SBConfig(horizon_t=total, k_max=16, proposal_budget=48))
            targets = (
                PlanningSection("Flow", 0, width * 3, 3, (0.1, 0.9)),
                PlanningSection("Close", width * 3, total, 3, (0.9, 0.2)),
            )
            performance = performance_form(
                "fusion-prog", (ScoreSection("Flow", width, 4, 4),), 0.65,
                ensemble_groove=True, targets=targets)
            plan, _ = run_method_b(
                config, key=RNGKey(73), performance=performance, section_targets=targets,
                harmony_form=((2, "min"),) * (2 * width) + ((7, "7"),) * (2 * width),
            )
            self.assertEqual(plan.endpoints.sections, targets)
            self.assertEqual(plan.path[0].chord_id, plan.path[-1].chord_id)
            self.assertNotEqual(plan.path[-2].chord_id, plan.path[-1].chord_id)
            diagnostics = plan.diagnostics.transition_diagnostics
            self.assertFalse(diagnostics[2 * width - 1].is_section_start)
            self.assertTrue(any(row.performance_contribution for row in diagnostics[2 * width:]))
            self.assertTrue(diagnostics[3 * width - 1].is_section_start)
            self.assertGreater(diagnostics[2 * width].target_tension, diagnostics[2 * width - 2].target_tension)
            self.assertEqual(diagnostics[-1].section_name, "Close")
            self.assertFalse(plan.diagnostics.endpoint_request_modified)

    def test_reject_invalid_genre_form(self):
        config = MethodBRunConfig(
            total_beats=8, plan_config=PlanConfig(method=PlanMethod.METHOD_B, loop_midpoint=3))
        with self.assertRaisesRegex(ValueError, "downbeat"):
            run_method_b(config, key=RNGKey(3), meter_form=(("4/4", 8),))
        with self.assertRaisesRegex(ValueError, "whole bars"):
            run_method_b(config, key=RNGKey(3), meter_form=(("4/4", 3),))
