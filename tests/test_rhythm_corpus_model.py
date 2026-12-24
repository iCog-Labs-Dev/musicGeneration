from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from aimusic.rhythm.bundle import BundleError, load_rhythm_bundle
from aimusic.rhythm.corpus import (
    CorpusError, assign_splits, check_manifest_against_disk, fingerprint, load_manifest,
    near_duplicates, scan_midi_files, verify_split, write_manifest_template,
)
from aimusic.rhythm.genre import (
    CoverageError, FUSION_JAZZ, PROGRESSIVE_ROCK, coverage_report, validate_coverage,
)
from aimusic.rhythm.model import PrevBar
from aimusic.rhythm.synthetic import write_corpus
from aimusic.rhythm.train import train_genre_prior


class TestSplit(unittest.TestCase):
    def test_split_is_deterministic_and_covers_every_song(self):
        songs = [f"s{i}" for i in range(20)]
        a, b = assign_splits(songs, seed=3), assign_splits(reversed(songs), seed=3)
        self.assertEqual(a, b)
        self.assertEqual(set(a.values()), {"train", "validation", "test"})
        self.assertNotEqual(a, assign_splits(songs, seed=4))

    def test_too_few_songs_is_an_error(self):
        with self.assertRaises(CorpusError):
            assign_splits(["a", "b"])

    def test_alternate_versions_share_a_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = load_manifest(write_corpus(root, "fusion_jazz", 12))
            splits = assign_splits((e.song_id for e in manifest.entries))
            verify_split(manifest.entries, splits)
            versions = [e for e in manifest.entries if e.version_id == "live"]
            self.assertTrue(versions)
            for entry in versions:
                twin = next(e for e in manifest.entries
                            if e.song_id == entry.song_id and e.version_id == "studio")
                self.assertEqual(splits[entry.song_id], splits[twin.song_id])

    def test_a_song_in_two_splits_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = load_manifest(write_corpus(Path(tmp), "fusion_jazz", 4))
            splits = assign_splits((e.song_id for e in manifest.entries))
            del splits[manifest.entries[0].song_id]
            with self.assertRaises(CorpusError):
                verify_split(manifest.entries, splits)


class TestManifest(unittest.TestCase):
    def test_unmapped_and_missing_files_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = load_manifest(write_corpus(root, "fusion_jazz", 3))
            (root / manifest.entries[0].path).rename(root / "stray.mid")
            with self.assertRaises(CorpusError) as ctx:
                check_manifest_against_disk(root, manifest)
            self.assertIn("unmapped file: stray.mid", str(ctx.exception))
            self.assertIn("missing file", str(ctx.exception))

    def test_template_entries_must_be_confirmed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_corpus(root, "fusion_jazz", 3)
            (root / "manifest.json").unlink()
            out = root / "template.json"
            count = write_manifest_template(root, "fusion_jazz", out)
            self.assertEqual(count, len(scan_midi_files(root)))
            rows = json.loads(out.read_text())["files"]
            self.assertTrue(all(row["confirmed"] is False for row in rows))
            self.assertTrue(any(r["song_id"] == "fusion_jazz_song_00" for r in rows))
            with self.assertRaises(CorpusError):
                load_manifest(out)

    def test_undeclared_alternate_versions_are_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = load_manifest(write_corpus(root, "fusion_jazz", 4, alternate_every=0))
            # Re-register the first song's file under a second, different song id.
            first = manifest.entries[0]
            copy = root / "copy_of_first.mid"
            copy.write_bytes((root / first.path).read_bytes())
            from aimusic.rhythm.annotate import annotate_rhythm
            from aimusic.rhythm.midi_events import parse_midi_events
            prints = {first.path: fingerprint(annotate_rhythm(parse_midi_events(root / first.path))),
                      "copy": fingerprint(annotate_rhythm(parse_midi_events(copy)))}
            hits = near_duplicates(prints, {first.path: "a", "copy": "b"}, {"a": "train", "b": "test"},
                                   min_grams=1)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0][2], 1.0)


class TestTrainingAndBundle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def train(self, genre, songs=14):
        corpus = self.root / genre
        manifest = write_corpus(corpus, genre, songs)
        return train_genre_prior(corpus, manifest, self.root / f"{genre}_prior")

    def test_both_genres_train_and_bundles_round_trip(self):
        for genre in ("fusion_jazz", "progressive_rock"):
            summary, model, _, _ = self.train(genre)
            bundle = load_rhythm_bundle(summary.bundle_dir)
            self.assertEqual(bundle.genre, genre)
            self.assertEqual(bundle.model.counts_to_json(), model.counts_to_json())
            self.assertGreater(summary.train_examples, 50)
            self.assertEqual(set(bundle.split_manifest["files"]), {"train", "validation", "test"})
            self.assertIn("bars", bundle.training_spec)
            cover = bundle.coverage["bars_per_meter"]
            wanted = FUSION_JAZZ if genre == "fusion_jazz" else PROGRESSIVE_ROCK
            self.assertTrue(set(wanted.allowed_meters) <= set(cover))
        self.assertIn("7/8", bundle.spec["groove_labels"])

    def test_training_is_reproducible(self):
        a = self.train("fusion_jazz")[0].bundle_dir
        shutil_target = self.root / "again"
        corpus = self.root / "fusion_jazz"
        train_genre_prior(corpus, corpus / "manifest.json", shutil_target)
        for name in ("counts.json.gz", "split_manifest.json", "spec.json"):
            self.assertEqual((a / "rhythm" / name).read_bytes(),
                             (shutil_target / "rhythm" / name).read_bytes())

    def test_a_tampered_bundle_is_rejected(self):
        summary = self.train("fusion_jazz")[0]
        path = summary.bundle_dir / "rhythm" / "spec.json"
        path.write_text(path.read_text() + " ")
        with self.assertRaises(BundleError):
            load_rhythm_bundle(summary.bundle_dir)

    def test_thin_coverage_is_refused(self):
        # A fusion corpus has no 7/8 and no meter-change coverage for prog rock.
        from aimusic.rhythm.annotate import annotate_rhythm
        from aimusic.rhythm.midi_events import parse_midi_events
        corpus = self.root / "thin"
        manifest = load_manifest(write_corpus(corpus, "fusion_jazz", 4, alternate_every=0))
        files = [annotate_rhythm(parse_midi_events(corpus / e.path)) for e in manifest.entries]
        with self.assertRaises(CoverageError) as ctx:
            validate_coverage(coverage_report(files, PROGRESSIVE_ROCK), PROGRESSIVE_ROCK)
        self.assertIn("7/8", str(ctx.exception))


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        manifest = write_corpus(root / "c", "fusion_jazz", 16)
        cls.summary, cls.model, cls.annotated, cls.by_split = train_genre_prior(
            root / "c", manifest, root / "b")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def bars(self, split):
        return [b for e in self.by_split[split] for b in self.annotated[e.path]
                if b.complete and not b.features.silent]

    def test_scores_are_proper_log_probabilities_and_finite_when_unseen(self):
        bar = self.bars("test")[0]
        score = self.model.score(bar.features, None)
        self.assertTrue(math.isfinite(score.total))
        self.assertLess(score.total, 0)
        # Unseen meter backs off to uniform rather than minus infinity.
        import dataclasses
        odd = dataclasses.replace(bar.features, meter="7/8", grouping=(2, 2, 3), head_levels=(0, 0, 0))
        self.assertTrue(math.isfinite(self.model.score(odd, None).total))

    def test_context_beats_no_context_on_held_out_bars(self):
        full = flat = 0.0
        previous = None
        for bar in self.bars("test"):
            prev = PrevBar.from_features(previous) if previous else None
            full += self.model.score(bar.features, prev).total
            flat += self.model.score(bar.features, prev, context_levels=0).total
            previous = bar.features
        self.assertGreater(full, flat)

    def test_meter_changes_what_is_likely(self):
        in_four = [b for b in self.bars("train") if b.meter == "4/4"][0].features
        import dataclasses
        as_five = dataclasses.replace(in_four, meter="5/4", grouping=(3, 2), head_levels=in_four.head_levels[:2])
        a = self.model.score(in_four, None).by_factor()["groove"]
        b = self.model.score(as_five, None).by_factor()["groove"]
        self.assertNotAlmostEqual(a, b)

    def test_previous_groove_matters(self):
        bar = [b for b in self.bars("train") if b.meter == "4/4"][5].features
        grooves = {b.features.groove for b in self.bars("train") if b.meter == "4/4"}
        scores = {g: self.model.score(bar, PrevBar(bar.meter, bar.head_levels, 0, g)).total
                  for g in grooves}
        self.assertGreater(len(set(round(v, 6) for v in scores.values())), 1)

    def test_groove_marginal_is_a_distribution(self):
        labels = self.model.spec["groove_labels"]["4/4"]
        total = sum(math.exp(self.model.groove_logp("4/4", "deep pocket", g)) for g in labels)
        self.assertAlmostEqual(total, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
