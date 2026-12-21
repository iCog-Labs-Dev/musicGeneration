"""End-to-end checks independent of installed genre profiles."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import mido

from aimusic.app.cli import main
from aimusic.core.core_types import ScoreSection
from aimusic.planning.genre_timing import genre_midpoint
from aimusic.progressive_rock import PROG_FORMS, SECTIONS


class TestGenreCLI(TestCase):
    def generate(self, genre, *flags):
        with TemporaryDirectory() as folder:
            argv = ["aimusic", "generate", "--method", "b", "--seed", "73", "--arrangement", genre,
                    "--ensemble-groove", "--groove-mode", "autonomous", "--fill-mode", "autonomous",
                    "--no-rough-mix", "--out", folder, *flags]
            with patch.object(sys, "argv", argv), patch("aimusic.app.cli._genre_settings", return_value=None), \
                    patch("aimusic.app.cli.run_method_a", side_effect=AssertionError("Method A called")):
                main()
            root = Path(folder)
            doc = json.loads(next(root.glob("*_manifest.json")).read_text())
            config, stats = doc["config"], doc["sb_stats"]
            run = config["run_config"]
            self.assertTrue(run["sb_config"]["diverse_grooves"])
            self.assertTrue(run["sb_config"]["phrase_grooves"])
            self.assertEqual(run["plan_config"]["method"], "method_b")
            self.assertEqual([s["name"] for s in stats["sections"]], ["leg1", "leg2"])
            self.assertTrue(all(s["converged"] for s in stats["sections"]))
            self.assertEqual(stats["joins"][0]["time_index"], config["loop_midpoint"]["pulse"])
            self.assertTrue(config["joint_rhythm"]["groove_plan"])
            self.assertTrue(config["performance"]["phrases"])
            self.assertTrue(all(s["pattern"] for s in config["bridge_comping"]["spans"]))
            self.assertEqual(config["performance"]["exact_pulses"], run["total_beats"])
            self.assertTrue(config["joint_rhythm"]["fill_plan"])
            self.assertTrue(config["bridge_comping"]["spans"])
            self.assertEqual(config["performance"]["total_pulses"], run["total_beats"])
            midi = mido.MidiFile(next(root.glob("*.mid")))
            self.assertTrue({"bass", "lead", "comping", "drums"} <= {track.name for track in midi.tracks})
            states = next(root.glob("run_*/beatstates.jsonl")).read_text().splitlines()
            self.assertEqual(len(states), run["total_beats"] + 1)
            if run["endpoint_mode"] == "singleton":
                self.assertEqual(json.loads(states[0]), json.loads(states[-1]))
            return config

    def test_fusion_autonomous_five(self):
        cfg = self.generate("fusion-prog", "--sample-path", "--fusion-finale", "--meter", "5/4",
                            "--fusion-groove-detail", "--beats", "40", "--harmony-mode", "autonomous")
        self.assertEqual(cfg["run_config"]["endpoint_mode"], "distribution")
        self.assertEqual(cfg["loop_midpoint"]["pulse"], 20)
        self.assertTrue(cfg["harmonic_plan"]["phrases"])
        self.assertTrue(cfg["fusion_flow"])
        self.assertEqual(cfg["drum_humanize"]["amount"], .85)

    def test_fusion_fixed_four(self):
        cfg = self.generate("fusion-prog", "--harmony", "major-ii-v-i", "--beats", "16",
                            "--endpoint-mode", "singleton", "--loop-midpoint", "4")
        self.assertEqual(cfg["run_config"]["endpoint_mode"], "singleton")
        self.assertFalse(cfg["run_config"]["use_sampling"])
        self.assertEqual(cfg["loop_midpoint"]["bar"], 2)

    def test_prog_riff(self):
        form = tuple(replace(s, bars=2 if s.name == "Riff reprise" else 1) for s in SECTIONS)
        length = sum(s.bars * s.bar_ticks(480) for s in form) // 480
        with patch.dict(PROG_FORMS, {length: form}):
            cfg = self.generate("progressive-rock", "--beats", str(length), "--prog-rhythm", "responsive",
                                "--prog-motif-lead", "--harmony", "prog-e-minor", "--drum-humanize", ".6")
        self.assertEqual(cfg["loop_midpoint"]["pulse"], genre_midpoint(form, None))
        self.assertEqual(cfg["drum_humanize"]["amount"], .6)
        self.assertEqual(cfg["path_pulses"], sum(s.bars * s.numerator for s in form))

    def test_cut_validation(self):
        form = (ScoreSection("A", 5, 4, 5),)
        self.assertEqual(genre_midpoint(form, None), 10)
        for cut in (0, 4, 17, 25):
            with self.assertRaisesRegex(ValueError, "native pulses"):
                genre_midpoint(form, cut)
