from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from aimusic.core.vocab import build_default_vocabularies
from aimusic.core.config import StyleConfig
from aimusic.ml.annotate import annotate_beat_grid
from aimusic.ml.midi_ingest import parse_midi_beats
from aimusic.planning import groove_form
from aimusic.rhythm.annotate import annotate_rhythm
from aimusic.rhythm.features import (
    BarRhythm, compute_features, groove_distance, group_heads,
)
from aimusic.rhythm.midi_events import parse_midi_events
from tests.rhythm_fixtures import KICK, SNARE, CLOSED_HAT, Hit, Part, drums, pitched, write_ensemble


def features(meter, grouping=None, velocities=None, **role_slots):
    return compute_features(BarRhythm.from_slots(meter, role_slots, grouping=grouping,
                                                 velocities=velocities))


def annotate_file(parts, meters=((4, 4, 1),), **kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        path = write_ensemble(Path(tmp) / "f.mid", parts, meters)
        grid = parse_midi_events(path)
        old = annotate_beat_grid(parse_midi_beats(path), build_default_vocabularies(
            StyleConfig(allowed_meters=tuple(f"{n}/{d}" for n, d, _ in meters))))
        return annotate_rhythm(grid, **kwargs), old


class TestGroupings(unittest.TestCase):
    def test_default_group_heads_match_the_arranger(self):
        self.assertEqual(group_heads((2, 2), 4), (0, 8))
        self.assertEqual(group_heads((3, 2), 4), (0, 12))
        self.assertEqual(group_heads((2, 2, 3), 2), (0, 4, 8))

    def test_bad_grouping_is_rejected(self):
        with self.assertRaises(ValueError):
            BarRhythm.from_slots("5/4", {}, grouping=(2, 2))


class TestSameOnsetCountDifferentRhythm(unittest.TestCase):
    """The acceptance fixtures: the old annotator cannot tell these apart."""

    def keys(self):
        return pitched("Keys", 0, 0, 60, [(0, 0), (0, 4), (0, 8), (0, 12)])

    def test_strong_beats_versus_offbeats(self):
        strong, old_strong = annotate_file([
            self.keys(), drums("K", KICK, [(0, 0), (0, 8)]), drums("S", SNARE, [(0, 4), (0, 12)])])
        off, old_off = annotate_file([
            self.keys(), drums("K", KICK, [(0, 2), (0, 10)]), drums("S", SNARE, [(0, 6), (0, 14)])])
        self.assertEqual([s.groove_id for s in old_strong], [s.groove_id for s in old_off])
        a, b = strong[0].features, off[0].features
        self.assertEqual(sum(n for r, n in a.onset_counts if r in ("kick", "snare")),
                         sum(n for r, n in b.onset_counts if r in ("kick", "snare")))
        self.assertNotEqual(a.head_levels, b.head_levels)
        self.assertEqual(a.head_levels[0], 2)
        self.assertNotEqual(a.accent_slots, b.accent_slots)

    def test_bass_locked_to_kick_versus_opposed(self):
        locked, old_locked = annotate_file([
            drums("K", KICK, [(0, 0), (0, 6), (0, 8)]),
            pitched("Bass", 1, 33, 40, [(0, 0), (0, 6), (0, 8)])])
        opposed, old_opposed = annotate_file([
            drums("K", KICK, [(0, 0), (0, 6), (0, 8)]),
            pitched("Bass", 1, 33, 40, [(0, 2), (0, 10), (0, 12)])])
        a, b = locked[0].features, opposed[0].features
        self.assertEqual(dict(a.onset_counts)["kick"], dict(b.onset_counts)["kick"])
        self.assertEqual(dict(a.onset_counts)["bass"], dict(b.onset_counts)["bass"])
        self.assertEqual((a.lock_bin, a.shared_bin), (4, 3))
        self.assertEqual((b.lock_bin, b.shared_bin), (1, 0))  # disjoint, not missing
        self.assertEqual([s.groove_id for s in old_locked], [s.groove_id for s in old_opposed])

    def test_velocity_alone_moves_the_accent(self):
        base = dict(kick=[0, 8], snare=[4, 12])
        loud_one = features("4/4", velocities={"kick": {0: 110, 8: 80}}, **base)
        loud_three = features("4/4", velocities={"kick": {0: 80, 8: 110}}, **base)
        self.assertEqual(loud_one.accent_slots, (0,))
        self.assertEqual(loud_three.accent_slots, (8,))


class TestWrittenGroupingVersusPerformedAccent(unittest.TestCase):
    def test_seven_eight_variants_are_distinguished(self):
        written = (2, 2, 3)
        a = features("7/8", written, kick=[0, 4, 8], bass=[0, 4, 8])
        b = features("7/8", written, kick=[0, 6, 10], bass=[0, 6, 10])
        self.assertEqual((a.performed_grouping, a.grouping_match), ((2, 2, 3), 1))
        self.assertEqual((b.performed_grouping, b.grouping_match), ((3, 2, 2), 2))

    def test_the_written_grouping_can_be_set_per_bar(self):
        accents = dict(kick=[0, 6, 10], bass=[0, 6, 10])
        as_written = features("7/8", (3, 2, 2), **accents)
        self.assertEqual(as_written.grouping_match, 1)
        self.assertEqual(as_written.grouping, (3, 2, 2))

    def test_five_four_three_plus_two_versus_two_plus_three(self):
        a = features("5/4", None, kick=[0, 12], bass=[0, 12])
        b = features("5/4", None, kick=[0, 8], bass=[0, 8])
        self.assertEqual((a.grouping, a.performed_grouping, a.grouping_match), ((3, 2), (3, 2), 1))
        self.assertEqual((b.performed_grouping, b.grouping_match), ((2, 3), 2))

    def test_every_beat_accented_gives_no_grouping(self):
        f = features("4/4", None, kick=[0, 4, 8, 12], bass=[0, 4, 8, 12])
        self.assertIsNone(f.performed_grouping)
        self.assertEqual(f.grouping_match, 0)

    def test_displaced_accents_are_counted(self):
        f = features("4/4", None, kick=[0, 3, 10], bass=[0, 3, 10])
        self.assertEqual(f.displaced_bin, 2)


class TestInteractions(unittest.TestCase):
    def test_anticipation_before_the_bar_line(self):
        early = features("4/4", None, comping=[0, 14], bass=[0, 15])
        none = features("4/4", None, comping=[0, 8], bass=[0, 8])
        self.assertGreaterEqual(early.anticipation_bin, 1)
        self.assertEqual(none.anticipation_bin, 0)

    def test_offbeat_comping(self):
        offbeat = features("4/4", None, comping=[2, 6, 10, 14])
        onbeat = features("4/4", None, comping=[0, 4, 8, 12])
        self.assertEqual((offbeat.offbeat_comping_bin, onbeat.offbeat_comping_bin), (3, 1))

    def test_riff_gap_response(self):
        answered = features("4/4", None, guitar=[0, 3, 6], bass=[0, 10], kick=[0])
        silent_gap = features("4/4", None, guitar=[0, 3, 6], bass=[0, 6], kick=[0])
        no_riff = features("4/4", None, bass=[0, 10], kick=[0])
        self.assertEqual((answered.gap_response, silent_gap.gap_response, no_riff.gap_response),
                         (2, 1, 0))
        self.assertTrue(answered.riff_present)
        self.assertEqual(no_riff.riff_lock_bin, 0)
        self.assertEqual(silent_gap.riff_lock_bin, 3)

    def test_pocket_reads_timing_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_ensemble(Path(tmp) / "p.mid", [
                Part("Snare", 9, None, (Hit(0, 4, 90, SNARE, offset=20), Hit(0, 12, 90, SNARE, offset=20))),
                Part("Kick", 9, None, (Hit(0, 0, 90, KICK),))])
            (bar,) = annotate_rhythm(parse_midi_events(path))
        self.assertEqual(bar.features.pocket_bin, 2)

    def test_silent_bar_stays_in_the_timeline(self):
        rows, _ = annotate_file([drums("K", KICK, [(0, 0), (2, 0)])], meters=((4, 4, 3),))
        self.assertEqual([r.features.silent for r in rows], [False, True, False])
        self.assertEqual(rows[1].features.groove, "silent")


class TestGrooveClassification(unittest.TestCase):
    def test_distance_matches_the_arranger(self):
        for prog in (False, True):
            for width in ((14, 16, 20) if prog else (16, 20)):
                vocab = groove_form.vocabulary(width, prog)
                for a in vocab:
                    for b in vocab:
                        self.assertAlmostEqual(groove_distance(a, b), groove_form.distance(a, b))

    def test_a_deep_pocket_bar_is_recognised(self):
        patterns = {p.name: p for p in groove_form.vocabulary(16, False)}
        rhythm = BarRhythm.from_slots("4/4", {
            "kick": [0, 8, 14], "bass": [0, 6, 8], "snare": [4, 12],
            "hats": list(range(0, 16, 2))})
        self.assertEqual(compute_features(rhythm, patterns).groove, "deep pocket")

    def test_a_bar_far_from_every_pattern_is_other(self):
        patterns = {p.name: p for p in groove_form.vocabulary(16, False)}
        rhythm = BarRhythm.from_slots("4/4", {"snare": [1, 2, 3], "hats": [1, 5, 9]})
        self.assertEqual(compute_features(rhythm, patterns).groove, "other")

    def test_end_to_end_prog_bar_in_seven_eight(self):
        patterns_for = lambda meter, width: {p.name: p for p in groove_form.vocabulary(width, True)}
        rows, _ = annotate_file([
            drums("K", KICK, [(0, 0), (0, 4), (0, 8), (0, 12)]),
            drums("S", SNARE, [(0, 4), (0, 10)]),
            Part("Hats", 9, None, tuple(Hit(0, s, 60, CLOSED_HAT) for s in range(0, 14, 2))),
            pitched("Guitar", 2, 29, 40, [(0, 0), (0, 4), (0, 8)])],
            meters=((7, 8, 1),), patterns_for=patterns_for)
        f = rows[0].features
        self.assertEqual((f.meter, f.grouping), ("7/8", (2, 2, 3)))
        self.assertIn(f.groove, {p.name for p in groove_form.vocabulary(14, True)} | {"other"})
        self.assertTrue(f.riff_present)


if __name__ == "__main__":
    unittest.main()
