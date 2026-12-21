"""The learned rhythm prior reaches the bridges without breaking authored constraints."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from statistics import mean

from aimusic.core.rng import RNGKey
from aimusic.planning.joint_rhythm import _backbeats, _bars, joint_rhythm
from aimusic.rhythm.hook import RhythmHook
from aimusic.rhythm.synthetic import write_corpus
from aimusic.rhythm.train import train_genre_prior
from tests.test_joint_rhythm import setup_band

SEEDS = (11, 12, 13, 14, 15, 16)
GENRE_BANDS = {"fusion_jazz": "fusion-prog", "progressive_rock": "progressive-rock"}


class TestRhythmIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.bundles = {}
        for genre in GENRE_BANDS:
            manifest = write_corpus(root / genre, genre, 18)
            cls.bundles[genre] = train_genre_prior(root / genre, manifest, root / f"{genre}_prior")[0].bundle_dir

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def hook(self, genre, weight=1.0):
        return RhythmHook.from_bundle(self.bundles[genre], weight=weight)

    def run_band(self, genre, seed, hook=None, **kwargs):
        score, path, vocab, form = setup_band(GENRE_BANDS[genre])
        result, report = joint_rhythm(score, path, vocab, form, (), RNGKey(seed), rhythm_prior=hook, **kwargs)
        return score, path, vocab, form, result, report

    def test_both_bundles_load_and_report_what_they_scored(self):
        for genre in GENRE_BANDS:
            *_, report = self.run_band(genre, 3, self.hook(genre))
            self.assertEqual(report["rhythm_prior"]["genre"], genre)
            scored = [row["rhythm"] for row in report["bars"] if "rhythm" in row]
            self.assertGreater(len(scored), 0)
            self.assertTrue(all(row["logp"] < 0 for row in scored))
            self.assertIn("accent", scored[0]["factors"])

    def test_zero_weight_changes_nothing(self):
        for genre in GENRE_BANDS:
            *_, plain_result, plain = self.run_band(genre, 21)
            *_, result, report = self.run_band(genre, 21, self.hook(genre, weight=0.0))
            self.assertEqual(result, plain_result)
            strip = lambda rows: [{k: v for k, v in r.items() if k != "rhythm"} for r in rows]
            self.assertEqual(strip(report["bars"]), strip(plain["bars"]))

    def test_the_learned_weight_changes_the_plan_and_raises_prior_probability(self):
        for genre in GENRE_BANDS:
            hook = self.hook(genre, weight=6.0)
            changed, with_prior, without = False, [], []
            for seed in SEEDS:
                *_, plain = self.run_band(genre, seed)
                *_, steered = self.run_band(genre, seed, hook)
                changed |= ([(r["bass"], r["kit"]) for r in plain["bars"]]
                            != [(r["bass"], r["kit"]) for r in steered["bars"]])
                # Score the plain plan under the same prior for a like-for-like total.
                with_prior.append(sum(r["rhythm"]["logp"] for r in steered["bars"] if "rhythm" in r))
                *_, rescored = self.run_band(genre, seed, self.hook(genre, weight=0.0))
                without.append(sum(r["rhythm"]["logp"] for r in rescored["bars"] if "rhythm" in r))
            self.assertTrue(changed, genre)
            self.assertGreater(mean(with_prior), mean(without), genre)

    def test_authored_meter_chart_and_anchors_are_preserved(self):
        for genre in GENRE_BANDS:
            score, path, vocab, form, result, report = self.run_band(genre, 5, self.hook(genre, weight=6.0))
            plain_bars = list(_bars(score, path, vocab, form, ()))
            self.assertEqual(len(report["bars"]), len(plain_bars))
            others = [n for n in result.note_events if n.track not in ("bass", "drums")]
            self.assertEqual(others, [n for n in score.note_events if n.track not in ("bass", "drums")])
            kicks = [n for n in result.note_events if n.track == "drums" and n.h == 36]
            for bar in plain_bars:
                attacks = {(n.ton - bar.tick) // 120 for n in kicks if bar.tick <= n.ton < bar.tick + bar.width * 120}
                self.assertTrue(bar.tonic_tag or set(bar.anchors) <= attacks, (genre, bar.pulse))
            self.assertEqual([b.meter for b in plain_bars],
                             [f"{s.numerator}/{s.denominator}" for s in score.sections
                              for _ in range(s.bars)])

    def test_autonomous_groove_phrases_use_the_prior_without_leaving_the_vocabulary(self):
        for genre in GENRE_BANDS:
            *_, report = self.run_band(genre, 8, self.hook(genre, weight=3.0), groove_mode="autonomous")
            names = {p["pattern"] for p in report["groove_plan"]["phrases"]}
            allowed = {"half-time", "deep pocket", "broken funk", "sixteenth funk",
                       "half-time pedal", "riff pulse", "displaced accents", "driving sixteenths", "landing"}
            self.assertTrue(names <= allowed, names)

    def test_snare_helper_matches_the_renderer(self):
        score, path, vocab, form, result, report = self.run_band("progressive_rock", 9)
        snares = [n for n in result.note_events if n.track == "drums" and n.h in (37, 38) and n.v > .4]
        for bar, row in zip(_bars(score, path, vocab, form, ()), report["bars"]):
            if row["kit"] in ("fill", "land"):
                continue
            seen = {(n.ton - bar.tick) // 120 for n in snares if bar.tick <= n.ton < bar.tick + bar.width * 120}
            self.assertEqual(seen, set(_backbeats(bar)), (bar.pulse, bar.meter))

    def test_a_prior_for_the_other_genre_is_refused(self):
        with self.assertRaises(ValueError):
            self.hook("fusion_jazz").require_genre("progressive-rock")
        self.hook("fusion_jazz").require_genre("fusion-prog")


if __name__ == "__main__":
    unittest.main()
