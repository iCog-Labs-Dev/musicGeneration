"""The shared generation service and the web UI controls that feed it."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aimusic.app.cli import handle_generate
from aimusic.app.generation import GenerateRequest, GenerationError, generate


BASE_INPUTS = (11, 8, 12, "4/4", "straight", 120, False, 0.75, 0.6, 0.55, 0.45, 2, "MPE", 34, 5, 88, ["drums"])


class TestGenerateRequest(unittest.TestCase):
    def test_from_namespace_keeps_known_options_and_defaults_the_rest(self) -> None:
        args = argparse.Namespace(seed=7, sections=["a", "b"], drum_track=["drums"], func=print, command="generate")
        request = GenerateRequest.from_namespace(args)
        self.assertEqual((request.seed, request.sections, request.drum_track), (7, ("a", "b"), ("drums",)))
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

        values = {
            "method": "b", "loop_midpoint": 3, "sections": "", "sections_file": None,
            "max_horizon_per_solve": 4, "strict_phrase_grid": True, "section_guided_proposals": True,
            "decoder_style": "natural", "no_humanize": True, "swing_ratio": 0.6, "subbeats_per_beat": 2,
            "drum_humanize": 0.3, "base_tuning": 2, "rough_mix": "off", "prior": False, "prior_bundle": "",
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

        inputs = list(BASE_INPUTS)
        inputs[1] = inputs[5] = inputs[13] = None  # beats, tempo, bass program
        request = ui._build_request(ui._normalize_inputs(*inputs, False))
        self.assertIsNone(request.beats)
        self.assertIsNone(request.tempo_bpm)
        self.assertEqual(request.track_program, (("comping", 5), ("lead", 88)))

    def test_unknown_or_invalid_controls_are_rejected(self) -> None:
        import ui

        with self.assertRaisesRegex(TypeError, "unknown generation inputs: humanize"):
            ui._normalize_inputs(*BASE_INPUTS, True, humanize=True)
        with self.assertRaisesRegex(ValueError, "lead-mode must be one of"):
            ui._normalize_inputs(*BASE_INPUTS, True, lead_mode="solo")
        with self.assertRaisesRegex(ValueError, "Turn off section-wise planning"):
            ui._build_request(ui._normalize_inputs(*BASE_INPUTS, True, method="b"))

    def test_custom_section_names_drive_section_wise_planning(self) -> None:
        import ui

        params = ui._normalize_inputs(*BASE_INPUTS, True, sections="verse, chorus")
        with tempfile.TemporaryDirectory() as folder, patch.object(ui, "OUTPUT_DIR", Path(folder)):
            artifacts = ui._generate_artifacts(params)
            plan = json.loads(artifacts.manifest_path.read_text(encoding="utf-8"))["config"]["run_config"]
        self.assertEqual(plan["plan_config"]["section_names"], ["verse", "chorus"])
        self.assertEqual(plan["plan_config"]["sectioning_strategy"], "section_wise")

    def test_arrangement_change_blanks_preset_fields_and_shows_its_options(self) -> None:
        import ui

        beats, tempo, section_wise, *programs, humanize, performance, fusion, prog = (
            ui._arrangement_defaults("fusion-prog")
        )
        self.assertEqual([beats["value"], tempo["value"], section_wise["value"]], [None, None, False])
        self.assertEqual([p["value"] for p in programs], [None, None, None])
        self.assertEqual(humanize["value"], ui.FUSION_DRUM_HUMANIZE)
        self.assertEqual([performance["visible"], fusion["visible"], prog["visible"]], [True, True, False])
        defaults = ui._arrangement_defaults("default")
        self.assertEqual(defaults[0]["value"], ui.DEFAULT_BEATS)
        self.assertEqual([update["visible"] for update in defaults[-3:]], [False, False, False])


if __name__ == "__main__":
    unittest.main()
