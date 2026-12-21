from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from aimusic.rhythm import cli
from aimusic.rhythm.bundle import load_rhythm_bundle
from aimusic.rhythm.evaluate import LegacyScorer, evaluate_heldout, render_markdown
from aimusic.rhythm.genre import genre_config
from aimusic.rhythm.synthetic import write_corpus
from aimusic.rhythm.train import train_genre_prior

try:
    import jax  # noqa: F401
    HAS_JAX = True
except ImportError:  # pragma: no cover
    HAS_JAX = False


class TestEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        manifest = write_corpus(cls.root / "c", "fusion_jazz", 21)
        cls.summary, cls.model, _, cls.by_split = train_genre_prior(cls.root / "c", manifest, cls.root / "b")
        cls.config = genre_config("fusion_jazz")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_new_prior_only_report_is_split_by_meter_and_task(self):
        result = evaluate_heldout(self.model, self.config, self.root / "c", self.by_split["test"])
        self.assertFalse(result["current_prior_evaluated"])
        self.assertIn("4/4", result["by_meter"])
        pairs = result["by_meter"]["4/4"]["minimal_pairs"]
        self.assertEqual(set(pairs), {"accent", "groove", "alignment"})
        for row in pairs.values():
            self.assertGreater(row["pairs"], 0)
            self.assertIsNone(row["current_accuracy"])
        self.assertGreater(pairs["alignment"]["new_accuracy"], 0.5)
        self.assertIn("groove", result["by_meter"]["4/4"]["nll_per_bar"])

    @unittest.skipUnless(HAS_JAX, "needs the optional JAX extra")
    def test_current_prior_cannot_tell_same_count_alignments_apart(self):
        legacy = LegacyScorer(self.root / "c", self.by_split["train"], self.config)
        result = evaluate_heldout(self.model, self.config, self.root / "c", self.by_split["test"], legacy)
        row = result["by_meter"]["4/4"]["minimal_pairs"]["alignment"]
        self.assertTrue(result["current_prior_evaluated"])
        self.assertGreater(row["new_accuracy"], row["current_accuracy"])
        self.assertGreater(row["current_tie_rate"], row["new_tie_rate"])
        text = render_markdown({"test": result})
        self.assertIn("| 4/4 | alignment |", text)

    def test_cli_trains_evaluates_and_records_metrics(self):
        out = self.root / "cli_bundle"
        report = self.root / "report.md"
        code = cli.main(["train", "--midi-dir", str(self.root / "c"),
                         "--manifest", str(self.root / "c" / "manifest.json"),
                         "--output", str(out), "--no-legacy", "--report", str(report)])
        self.assertEqual(code, 0)
        bundle = load_rhythm_bundle(out)  # checksums were refreshed after metrics were attached
        self.assertEqual(set(bundle.metrics["results"]), {"validation", "test"})
        self.assertIn("minimal_pairs", json.dumps(bundle.metrics))
        self.assertTrue(report.read_text().startswith("# Rhythm prior"))
        again = cli.main(["evaluate", "--midi-dir", str(self.root / "c"),
                          "--manifest", str(self.root / "c" / "manifest.json"),
                          "--bundle", str(out), "--no-legacy"])
        self.assertEqual(again, 0)

    def test_evaluate_refuses_a_manifest_that_changes_the_split(self):
        out = self.root / "drift_bundle"
        cli.main(["train", "--midi-dir", str(self.root / "c"),
                  "--manifest", str(self.root / "c" / "manifest.json"),
                  "--output", str(out), "--skip-evaluation"])
        manifest = json.loads((self.root / "c" / "manifest.json").read_text())
        manifest["files"][0]["song_id"] = "renamed_song"
        changed = self.root / "changed.json"
        changed.write_text(json.dumps(manifest))
        self.assertEqual(cli.main(["evaluate", "--midi-dir", str(self.root / "c"),
                                   "--manifest", str(changed), "--bundle", str(out), "--no-legacy"]), 2)


if __name__ == "__main__":
    unittest.main()
