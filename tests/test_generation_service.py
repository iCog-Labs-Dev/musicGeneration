"""The shared generation service and the web UI controls that feed it."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

from aimusic.app.cli import handle_generate
from aimusic.app.generation import GenerateRequest, GenerationError, ResolvedRequest, generate


BASE_INPUTS = (11, 8, 12, "4/4", "straight", 120, False, 0.75, 0.6, 0.55, 0.45, 2, "MPE", 34, 5, 88, ["drums"])


class TestGenerateRequest(unittest.TestCase):
    def test_from_namespace_keeps_known_options_and_defaults_the_rest(self) -> None:
        args = argparse.Namespace(seed=7, sections=["a", "b"], drum_track=["drums"], func=print, command="generate")
        request = GenerateRequest.from_namespace(args)
        self.assertEqual((request.seed, request.sections, request.drum_track), (7, ("a", "b"), ("drums",)))

    def test_resolve_fills_derived_values_and_keeps_every_option(self) -> None:
        request = GenerateRequest(seed=7, arrangement="fusion-prog", fusion_drums=True)
        run = request.resolve(beats=16, tempo_bpm=118.0, drum_humanize=0.85, rough_mix_profile=None)
        self.assertIsInstance(run, ResolvedRequest)
        self.assertEqual((run.beats, run.tempo_bpm, run.drum_humanize), (16, 118.0, 0.85))
        self.assertEqual((run.seed, run.arrangement, run.fusion_drums), (7, "fusion-prog", True))
        self.assertIsNone(request.beats)  # the caller's request is left as it was
        self.assertEqual(request.edo, 12)
        self.assertIsNone(request.beats)

    def test_invalid_requests_raise_with_the_cli_exit_code(self) -> None:
        with self.assertRaises(GenerationError) as error:
            generate(GenerateRequest(drum_humanize=2.0))
        self.assertEqual(error.exception.exit_code, 2)
        with self.assertRaisesRegex(GenerationError, "one melody option") as error:
            generate(GenerateRequest(melodic_rules=True, fusion_finale=True))
        self.assertIsInstance(error.exception, ValueError)

    def test_cli_reports_service_errors_as_exit_codes(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as exit_:
            handle_generate(argparse.Namespace(drum_humanize=2.0))
        self.assertEqual(exit_.exception.code, 2)
        self.assertIn("Error: --drum-humanize must be between 0 and 1.", stderr.getvalue())

    def test_generate_returns_written_artifacts_without_printing(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                result = generate(GenerateRequest(seed=3, beats=4, out=folder))
            self.assertEqual(stdout.getvalue(), "")
            for path in (result.score_path, result.midi_path, result.manifest_path):
                self.assertTrue(path.is_file(), path)
            self.assertTrue(result.package_root.is_dir())
        self.assertIsNone(result.rough_mix_profile)


class TestUiControls(unittest.TestCase):
    def test_every_advanced_control_reaches_the_request(self) -> None:
        import ui

        values: dict[str, Any] = {
            "method": "b", "loop_midpoint": 3, "sections": "", "sections_file": None,
            "max_horizon_per_solve": 4, "strict_phrase_grid": True, "section_guided_proposals": True,
            "decoder_style": "natural", "no_humanize": True, "swing_ratio": 0.6, "subbeats_per_beat": 2,
            "drum_humanize": 0.3, "base_tuning": 2, "rough_mix": "off", "prior": False, "prior_bundle": "auto",
            "prior_genre": "jazz_fusion", "prior_on_unavailable": "neutral", "prior_dtype": "float64",
            "prior_batch_size": 16, "prior_cache_size": 0,
            "head_motion": 0.1, "phrase_periodicity": 0.2, "harmonic_rhythm": 0.3,
            "lambda_target_tension": 0.4, "lambda_groove_energy": 0.5, "lambda_section_style": 0.6,
            "sigma_tension": 0.7, "arrangement": "fusion-prog", "harmony_mode": "autonomous",
            "harmony": "auto", "lead_mode": "fusion-finale", "ensemble_groove": True, "bridge_comping": True,
            "fill_mode": "autonomous", "groove_mode": "autonomous", "joint_rhythm": "on",
            "bridge_performance": "off", "fusion_lead_note_target": 0, "fusion_lead_form": None,
            "fusion_comping_response": True, "fusion_bass_kick": "locked", "fusion_pocket_ms": -4,
            "fusion_groove_detail": True, "fusion_drums": True, "prog_rhythm": "auto",
            "prog_motif_lead": True, "prog_tension_phrasing": "on",
        }
        self.assertEqual(values.keys(), ui.ADVANCED_INPUTS.keys())
        params = ui._normalize_inputs(*BASE_INPUTS, False, **values)
        request = ui._build_request(params)
        expected = {
            "method": "b", "loop_midpoint": 3, "sections": None, "sections_file": None,
            "max_horizon_per_solve": 4, "strict_phrase_grid": True, "section_guided_proposals": True,
            "decoder_style": "natural", "no_humanize": True, "swing_ratio": 0.6, "subbeats_per_beat": 2,
            "drum_humanize": 0.3, "base_tuning": 2, "rough_mix": False, "prior": False, "prior_bundle": None,
            "prior_genre": "jazz_fusion", "prior_on_unavailable": "neutral", "prior_dtype": "float64",
            "prior_batch_size": 16, "prior_cache_size": 0,
            "head_motion": 0.1, "phrase_periodicity": 0.2, "harmonic_rhythm": 0.3,
            "lambda_target_tension": 0.4, "lambda_groove_energy": 0.5, "lambda_section_style": 0.6,
            "sigma_tension": 0.7, "arrangement": "fusion-prog", "harmony_mode": "autonomous", "harmony": None,
            "fusion_finale": True, "ensemble_groove": True, "bridge_comping": True, "fill_mode": "autonomous",
            "groove_mode": "autonomous", "joint_rhythm": True, "bridge_performance": False,
            "fusion_lead_note_target": None, "fusion_lead_form": None, "fusion_comping_response": True,
            "fusion_bass_kick": "locked", "fusion_pocket_ms": -4.0, "fusion_groove_detail": True,
            "fusion_drums": True, "prog_rhythm": None, "prog_motif_lead": True, "prog_tension_phrasing": True,
            "track_program": (("bass", 34), ("comping", 5), ("lead", 88)), "drum_track": ("drums",),
            "out": str(ui.OUTPUT_DIR),
        }
        self.assertEqual({name: getattr(request, name) for name in expected}, expected)

    def test_blank_fields_defer_to_the_arrangement(self) -> None:
        import ui

        # Blank beats, tempo and bass program; a guitar program on top of the three defaults.
        request = ui._build_request(ui._normalize_inputs(
            11, None, 12, "4/4", "straight", None, False, 0.75, 0.6, 0.55, 0.45, 2, "MPE",
            None, 5, 88, ["drums"], False, 29,
        ))
        self.assertIsNone(request.beats)
        self.assertIsNone(request.tempo_bpm)
        self.assertEqual(request.track_program, (("comping", 5), ("lead", 88), ("guitar", 29)))

    def test_form_opens_on_cli_generate_defaults(self) -> None:
        import ui

        main_form = (
            ui.seed, ui.beats, ui.edo, ui.meter, ui.groove_family, ui.tempo_bpm, ui.sample_path,
            ui.drum_density, ui.bass_density, ui.comping_density, ui.lead_density, ui.pitch_bend_range,
            ui.rendering_method, ui.bass_program, ui.comping_program, ui.lead_program, ui.drum_track,
            ui.section_wise, ui.guitar_program,
        )
        advanced = {name: control.value for name, control in ui.advanced.items()}
        request = ui._build_request(ui._normalize_inputs(*(control.value for control in main_form), **advanced))
        # Two spellings of the same run: `drums` is a drum track in the CLI too, and a slider
        # cannot be blank, so drum-humanize shows 0.0, which the CLI resolves for this arrangement.
        cli = replace(GenerateRequest(), drum_track=("drums",), drum_humanize=0.0, out=str(ui.OUTPUT_DIR))
        self.assertEqual(request, cli)

    def test_unknown_or_invalid_controls_are_rejected(self) -> None:
        import ui

        with self.assertRaisesRegex(TypeError, "unknown generation inputs: humanize"):
            ui._normalize_inputs(*BASE_INPUTS, True, humanize=True)
        with self.assertRaisesRegex(ValueError, "lead-mode must be one of"):
            ui._normalize_inputs(*BASE_INPUTS, True, lead_mode="solo")
        with self.assertRaisesRegex(ValueError, "Turn off section-wise planning"):
            ui._build_request(ui._normalize_inputs(*BASE_INPUTS, True, method="b"))
        # Every numeric field shares one parse, so non-finite values never reach the planner.
        with self.assertRaisesRegex(ValueError, "tempo bpm must be finite"):
            ui._normalize_inputs(11, 8, 12, "4/4", "straight", "nan", False, 0.75, 0.6, 0.55, 0.45, 2,
                                 "MPE", 34, 5, 88, ["drums"])
        with self.assertRaisesRegex(ValueError, "swing-ratio must be finite"):
            ui._normalize_inputs(*BASE_INPUTS, swing_ratio="inf")

    def test_new_meter_and_packaged_genre_prior_generate(self) -> None:
        import ui
        from aimusic.ml.inference import PACKAGED_BUNDLES

        self.assertLessEqual(set(ui.PRIOR_BUNDLES), set(PACKAGED_BUNDLES))
        self.assertIn("7/8", ui.METER_CHOICES)
        params = ui._normalize_inputs(11, 4, 12, "7/8", *BASE_INPUTS[4:], prior_bundle="corpus_12edo_o2_genre",
                                      prior_genre="jazz_fusion")
        with tempfile.TemporaryDirectory() as folder, patch.object(ui, "OUTPUT_DIR", Path(folder)):
            result = ui._generate_artifacts(params)
            config = json.loads(result.manifest_path.read_text(encoding="utf-8"))["config"]
            summary = ui._score_summary(result.score_path, result.manifest_path)
        self.assertEqual((config["meter"], config["prior_genre"]), ("7/8", "jazz_fusion"))
        self.assertIn("- Prior: trained", summary)

    def test_custom_section_names_drive_section_wise_planning(self) -> None:
        import ui

        params = ui._normalize_inputs(*BASE_INPUTS, True, sections="verse, chorus")
        with tempfile.TemporaryDirectory() as folder, patch.object(ui, "OUTPUT_DIR", Path(folder)):
            artifacts = ui._generate_artifacts(params)
            plan = json.loads(artifacts.manifest_path.read_text(encoding="utf-8"))["config"]["run_config"]
        self.assertEqual(plan["plan_config"]["section_names"], ["verse", "chorus"])
        self.assertEqual(plan["plan_config"]["sectioning_strategy"], "section_wise")

    def test_arrangement_change_resets_to_cli_defaults_and_shows_its_options(self) -> None:
        import ui

        beats, tempo, section_wise, *programs, humanize, performance, fusion, prog = (
            ui._arrangement_defaults("fusion-prog")
        )
        self.assertEqual([beats["value"], tempo["value"], section_wise["value"]], ["", "", False])
        self.assertEqual([p["value"] for p in programs], ["", "", "", ""])
        self.assertEqual([p["visible"] for p in programs], [True, True, True, False])
        self.assertEqual(humanize["value"], ui.FUSION_DRUM_HUMANIZE)
        self.assertEqual([performance["visible"], fusion["visible"], prog["visible"]], [True, True, False])
        *_, guitar, humanize, performance, fusion, prog = ui._arrangement_defaults("progressive-rock")
        self.assertEqual([guitar["visible"], humanize["value"], prog["visible"]], [True, 0.0, True])
        defaults = ui._arrangement_defaults("default")
        self.assertEqual(defaults[0]["value"], "")
        self.assertEqual([update["visible"] for update in defaults[-3:]], [False, False, False])


if __name__ == "__main__":
    unittest.main()
