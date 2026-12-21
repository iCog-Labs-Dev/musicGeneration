from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from aimusic.rhythm.midi_events import parse_midi_events
from aimusic.rhythm.roles import RoleConfig, TrackProfile, resolve_track_role
from tests.rhythm_fixtures import (
    CLOSED_HAT, KICK, RIDE, SNARE, Hit, Part, drums, pitched, write_ensemble,
)


def _parse(parts, meters=((4, 4, 2),), config=None):
    with tempfile.TemporaryDirectory() as tmp:
        path = write_ensemble(Path(tmp) / "f.mid", parts, meters)
        return parse_midi_events(path, config)


class TestRoleResolver(unittest.TestCase):
    def profile(self, name="", channel=0, program=None, median=60.0, poly=1.0):
        return TrackProfile(0, channel, name, program, median, poly)

    def test_name_beats_program(self):
        role, source = resolve_track_role(self.profile("Electric Bass", program=0))
        self.assertEqual((role, source), ("bass", "name"))

    def test_kick_name_is_not_taken_for_bass(self):
        self.assertEqual(resolve_track_role(self.profile("Bass Drum"))[0], "kick")

    def test_channel_ten_is_a_drum_kit(self):
        self.assertEqual(resolve_track_role(self.profile("Track 1", channel=9))[0], "drum_kit")

    def test_program_family_and_genre_policy(self):
        self.assertEqual(resolve_track_role(self.profile(program=33))[0], "bass")
        self.assertEqual(resolve_track_role(self.profile(program=29))[0], "guitar")
        fusion = RoleConfig.for_genre("fusion_jazz")
        self.assertEqual(resolve_track_role(self.profile(program=29), fusion)[0], "comping")

    def test_pitch_fallback_only_without_program_and_unknown_is_possible(self):
        self.assertEqual(resolve_track_role(self.profile(median=40.0)), ("bass", "pitch"))
        self.assertEqual(resolve_track_role(self.profile(median=55.0)), ("unknown", "pitch"))
        self.assertEqual(resolve_track_role(self.profile(median=55.0, poly=3.0))[0], "comping")

    def test_override_wins(self):
        config = RoleConfig(track_overrides=((0, "lead"),))
        self.assertEqual(resolve_track_role(self.profile("Bass"), config), ("lead", "override"))

    def test_bad_override_role_is_rejected(self):
        with self.assertRaises(ValueError):
            RoleConfig(name_overrides=(("x", "banjo"),))


class TestEventIngestion(unittest.TestCase):
    def test_roles_slots_velocity_and_offsets_survive(self):
        grid = _parse([
            drums("Drums", KICK, [(0, 0, 100), (0, 8, 80)]),
            drums("Drums2", SNARE, [(0, 4, 95)]),
            Part("Hats", 9, None, (Hit(0, 2, 40, CLOSED_HAT, offset=-12),)),
            pitched("Bass", 1, 33, 40, [(0, 0), (0, 6)]),
            pitched("Rhodes", 2, 4, 64, [(0, 3, 70)]),
        ])
        events = {(e.role, e.slot): e for e in grid.events()}
        self.assertEqual(events[("kick", 0)].velocity, 100)
        self.assertEqual(events[("kick", 8)].velocity, 80)
        self.assertEqual(events[("snare", 4)].pulse, 1)
        self.assertEqual(events[("hats", 2)].timing_offset_ticks, -12)
        self.assertEqual(events[("hats", 2)].subpulse, 2)
        self.assertIn(("bass", 6), events)
        self.assertEqual(events[("comping", 3)].subpulse, 3)

    def test_ride_and_other_drum_voices_get_their_own_roles(self):
        grid = _parse([
            Part("Kit", 9, None, (Hit(0, 0, 90, RIDE), Hit(0, 4, 90, 41), Hit(0, 8, 90, 49))),
        ])
        self.assertEqual({e.role for e in grid.events()}, {"ride", "tom", "cymbal"})

    def test_bar_widths_follow_the_native_pulse_grid(self):
        grid = _parse([drums("Kick", KICK, [(0, 0), (2, 0), (4, 0)])],
                      meters=((4, 4, 2), (7, 8, 2), (5, 4, 1)))
        widths = [(bar.meter, bar.width_slots, bar.stride) for bar in grid.bars]
        self.assertEqual(widths, [("4/4", 16, 4)] * 2 + [("7/8", 14, 2)] * 2 + [("5/4", 20, 4)])
        self.assertEqual([bar.bar_index for bar in grid.bars], list(range(5)))
        self.assertEqual([len(bar.events) for bar in grid.bars], [1, 0, 1, 0, 1])

    def test_early_downbeat_is_assigned_to_the_next_bar_with_negative_offset(self):
        grid = _parse([Part("Kick", 9, None, (Hit(1, 0, 90, KICK, offset=-30),))])
        (event,) = grid.events()
        self.assertEqual((event.bar_index, event.slot, event.timing_offset_ticks), (1, 0, -30))

    def test_unknown_track_is_kept_but_not_treated_as_harmony(self):
        grid = _parse([pitched("Track 7", 3, None, 55, [(0, 0), (0, 4)])])
        self.assertEqual({e.role for e in grid.events()}, {"unknown"})
        self.assertEqual(len(grid.unknown_tracks()), 1)

    def test_missing_file_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            parse_midi_events("does-not-exist.mid")


if __name__ == "__main__":
    unittest.main()
