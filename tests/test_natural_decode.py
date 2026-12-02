import os
import tempfile
import unittest

import mido

from aimusic.core.config import DecodeConfig, EDOConfig
from aimusic.core.core_types import BeatState, DrumVoice
from aimusic.core.interfaces import AlgorithmicScoreDecoder, AlgorithmicTrackDecoder, TrackDecoder
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import DEFAULT_VOCABULARIES, build_default_vocabularies
from aimusic.decode import (
    DEFAULT_TICKS_PER_BEAT,
    DecodeWindow,
    beat_tension,
    build_groove_grids,
    decode_path,
    decode_path_to_score,
    gen_bass,
    gen_drums,
    groove_grid,
)
from aimusic.planning.candidates import propose_chord_ids
from aimusic.render import render_midi
from aimusic.scoring.gttm_features import harmonic_rhythm_feature
from aimusic.scoring.priors import NullPrior
from aimusic.theory.edo import EDO, register_to_steps
from aimusic.theory.tonal import chord_core_and_tensions


VOCABS = DEFAULT_VOCABULARIES
TPB = DEFAULT_TICKS_PER_BEAT
NO_SHIFT = dict(humanize=False, tension_microtiming=0.0)


def state(
    *,
    meter: str = "4/4",
    beat: int = 0,
    boundary: str = "none",
    key: str = "C",
    chord: str = "Cmaj",
    role: str = "hold",
    head: str = "root",
    groove: str = "straight_16ths",
    vocabs=VOCABS,
) -> BeatState:
    return BeatState(
        meter_id=vocabs.meters.token_for_label(meter).id,
        beat_in_bar=beat,
        boundary_lvl=vocabs.boundaries.token_for_label(boundary).id,
        key_id=vocabs.keys.token_for_label(key).id,
        chord_id=vocabs.chords.token_for_label(chord).id,
        role_id=vocabs.roles.token_for_label(role).id,
        head_id=vocabs.heads.token_for_label(head).id,
        groove_id=vocabs.grooves.token_for_label(groove).id,
    )


def progression(groove: str = "straight_16ths", bars: int = 4) -> tuple:
    """A ii-V-I-vi style progression, two chords per 4/4 bar."""
    chords = ("Dmin", "G7", "Cmaj", "Amin")
    heads = ("root", "third", "fifth", "third")
    path = []
    for bar in range(bars):
        for beat in range(4):
            chord = chords[(bar * 2 + beat // 2) % len(chords)]
            boundary = "phrase" if beat == 0 and bar % 2 == 0 else "none"
            path.append(state(beat=beat, chord=chord, head=heads[beat], boundary=boundary, groove=groove))
    return tuple(path)


def by_track(score, track):
    return [event for event in score.note_events if event.track == track]


def pitch_set(chord_label: str, edo: int = 12) -> set:
    chord = VOCABS.chords.token_for_label(chord_label)
    core, tensions = chord_core_and_tensions(chord.root_pc, chord.quality, edo)
    return set(core) | set(tensions)


class TestSpecStructures(unittest.TestCase):
    def test_groove_grid_has_mask_accents_and_head_slot(self):
        sixteenths = groove_grid(VOCABS.grooves.token_for_label("straight_16ths"))
        eighths = groove_grid(VOCABS.grooves.token_for_label("straight_8ths"))
        swing = groove_grid(VOCABS.grooves.token_for_label("swing_8ths"), swing_ratio=0.66)

        self.assertEqual(sixteenths.subdivisions, 4)
        self.assertEqual(eighths.subdivisions, 2)
        self.assertEqual(len(sixteenths.onset_mask), 4)
        self.assertEqual(len(sixteenths.accents), 4)
        self.assertEqual(sixteenths.head_slot(), 0)
        self.assertAlmostEqual(swing.positions[-1], 0.66)

    def test_build_groove_grids_follows_groove_tokens(self):
        path = (state(groove="straight_8ths"), state(beat=1, groove="straight_16ths"))
        grids = build_groove_grids(path, vocabularies=VOCABS, include_terminal_state=True)
        self.assertEqual([grid.subdivisions for grid in grids], [2, 4])

    def test_tension_rises_with_harmonic_distance_and_cadence_role(self):
        tonic_hold = beat_tension(None, state(chord="Cmaj", role="hold"), VOCABS, 12)
        tonic_cad = beat_tension(None, state(chord="Cmaj", role="cad"), VOCABS, 12)
        remote = beat_tension(state(chord="Cmaj"), state(chord="F#maj", role="hold"), VOCABS, 12)

        self.assertLess(tonic_hold, tonic_cad)
        self.assertLess(tonic_hold, remote)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in (tonic_hold, tonic_cad, remote)))

    def test_chord_token_defines_core_and_tensions(self):
        core, tensions = chord_core_and_tensions(0, "7", 12)
        self.assertEqual(core, (0, 4, 7, 10))
        self.assertEqual(set(tensions), {2, 9})
        self.assertTrue(set(core).isdisjoint(tensions))

    def test_register_conversion_is_shared_and_edo_native(self):
        self.assertEqual(register_to_steps((28, 52), 12), (28, 52))
        self.assertEqual(register_to_steps((24, 48), 19), (38, 76))


class TestNaturalDecoder(unittest.TestCase):
    def test_decode_path_threads_the_rng_key(self):
        path = progression()
        score, next_key = decode_path(path, vocabularies=VOCABS, include_terminal_state=True, rng=RNGKey(5))
        again, again_key = decode_path(path, vocabularies=VOCABS, include_terminal_state=True, rng=RNGKey(5))
        other, _ = decode_path(path, vocabularies=VOCABS, include_terminal_state=True, rng=RNGKey(6))

        self.assertEqual(score.note_events, again.note_events)
        self.assertEqual(next_key, again_key)
        self.assertNotEqual(next_key, RNGKey(5))
        self.assertNotEqual(score.note_events, other.note_events)

    def test_track_generators_are_pure_and_respect_windows(self):
        path = progression()
        cfg = DecodeConfig(**NO_SHIFT)
        full, key_out = gen_bass(path, DecodeWindow(0, len(path)), RNGKey(3), decode_config=cfg, vocabularies=VOCABS)
        part, _ = gen_bass(path, DecodeWindow(4, 8), RNGKey(3), decode_config=cfg, vocabularies=VOCABS)

        self.assertNotEqual(key_out, RNGKey(3))
        self.assertTrue(part)
        self.assertTrue(all(4 * TPB <= event.ton < 8 * TPB for event in part))
        self.assertEqual(part, tuple(e for e in full if 4 * TPB <= e.ton < 8 * TPB))

    def test_interface_adapters_thread_keys(self):
        path = progression()
        score, key = AlgorithmicScoreDecoder().decode(
            path, config=DecodeConfig(), vocabularies=VOCABS, edo=12, rng=RNGKey(1)
        )
        track_decoder = AlgorithmicTrackDecoder("lead")
        events, track_key = track_decoder.decode(
            path, config=DecodeConfig(), vocabularies=VOCABS, edo=12, rng=RNGKey(1)
        )

        self.assertIsInstance(track_decoder, TrackDecoder)
        self.assertTrue(score.note_events)
        self.assertTrue(events)
        self.assertNotEqual(key, RNGKey(1))
        self.assertNotEqual(track_key, RNGKey(1))

    def test_rhythm_is_not_confined_to_beat_onsets(self):
        score = decode_path_to_score(
            progression(),
            decode_config=DecodeConfig(lead_density=0.9, **NO_SHIFT),
            vocabularies=VOCABS,
            include_terminal_state=True,
        )
        self.assertGreater(len({event.ton % TPB for event in by_track(score, "lead")}), 1)
        self.assertGreater(len({event.ton % TPB for event in by_track(score, "drums")}), 2)

    def test_dynamics_vary_within_and_between_tracks(self):
        score = decode_path_to_score(progression(bars=8), vocabularies=VOCABS, include_terminal_state=True)
        drum_velocities = {round(event.v, 3) for event in by_track(score, "drums")}

        self.assertGreater(len(drum_velocities), 10)
        self.assertLess(min(drum_velocities), 0.3)  # ghost notes
        self.assertGreater(max(drum_velocities), 0.6)  # accents

    def test_bass_plays_root_at_each_chord_change(self):
        path = progression()
        score = decode_path_to_score(
            path, decode_config=DecodeConfig(**NO_SHIFT), vocabularies=VOCABS, include_terminal_state=True
        )
        bass_on_beats = {event.ton: event.h for event in by_track(score, "bass") if event.ton % TPB == 0}
        for idx, beat_state in enumerate(path):
            if idx == 0 or beat_state.chord_id != path[idx - 1].chord_id:
                chord = VOCABS.chords.token_for_id(beat_state.chord_id)
                self.assertEqual(bass_on_beats[idx * TPB] % 12, chord.root_pc)

    def test_comping_uses_only_the_chord_tokens_pitch_classes(self):
        path = progression(bars=8)
        score = decode_path_to_score(
            path, decode_config=DecodeConfig(**NO_SHIFT), vocabularies=VOCABS, include_terminal_state=True
        )
        labels = [VOCABS.chords.token_for_id(s.chord_id).label for s in path]
        used_tension = False
        for event in by_track(score, "comping"):
            idx = event.ton // TPB
            allowed = pitch_set(labels[idx])
            if idx + 1 < len(labels):
                allowed |= pitch_set(labels[idx + 1])  # anticipation of the next chord
            self.assertIn(event.h % 12, allowed)
            chord = VOCABS.chords.token_for_label(labels[idx])
            core, _ = chord_core_and_tensions(chord.root_pc, chord.quality, 12)
            used_tension = used_tension or event.h % 12 not in core
        self.assertTrue(used_tension)

    def test_comping_covers_the_guide_tone(self):
        path = tuple(state(beat=b, chord="Cmaj") for b in range(4))
        score = decode_path_to_score(
            path, decode_config=DecodeConfig(**NO_SHIFT), vocabularies=VOCABS, include_terminal_state=True
        )
        comping_pcs = {event.h % 12 for event in by_track(score, "comping")}
        self.assertIn(4, comping_pcs)
        self.assertLessEqual(comping_pcs, pitch_set("Cmaj"))

    def test_core_only_when_extensions_disabled_and_no_bass(self):
        path = tuple(state(beat=b, chord="Cmaj") for b in range(4))
        score = decode_path_to_score(
            path,
            decode_config=DecodeConfig(harmonic_extensions=False, bass_density=0.0, **NO_SHIFT),
            vocabularies=VOCABS,
            include_terminal_state=True,
        )
        comping_pcs = {event.h % 12 for event in by_track(score, "comping")}
        self.assertTrue(comping_pcs)
        self.assertLessEqual(comping_pcs, {0, 4, 7})

    def test_swing_offbeats_follow_the_swung_grid(self):
        score = decode_path_to_score(
            progression(groove="swing_8ths"),
            decode_config=DecodeConfig(swing_ratio=0.64, **NO_SHIFT),
            vocabularies=VOCABS,
            include_terminal_state=True,
        )
        phases = {event.ton % TPB for event in score.note_events}
        self.assertIn(round(0.64 * TPB), phases)
        self.assertNotIn(TPB // 2, phases)

    def test_tension_shifts_microtiming(self):
        relaxed = (state(chord="Cmaj", role="hold"),) * 4
        tense = (state(chord="F#maj", role="cad"),) * 4
        cfg = DecodeConfig(humanize=False, tension_microtiming=0.05, lead_density=0.0, drum_density=0.0,
                           comping_density=0.0)
        relaxed_bass = by_track(decode_path_to_score(relaxed, decode_config=cfg, vocabularies=VOCABS), "bass")
        tense_bass = by_track(decode_path_to_score(tense, decode_config=cfg, vocabularies=VOCABS), "bass")
        self.assertGreater(relaxed_bass[0].ton, 0)  # relaxed: behind the beat
        self.assertEqual(tense_bass[0].ton, 0)  # tense: ahead of the beat (clamped at 0 on beat one)

    def test_section_boundary_gets_drum_fill_and_crash(self):
        path = tuple(state(beat=b % 4, boundary="section" if b == 4 else "none") for b in range(8))
        score = decode_path_to_score(
            path, decode_config=DecodeConfig(**NO_SHIFT), vocabularies=VOCABS, include_terminal_state=True
        )
        drums = by_track(score, "drums")
        tom_voices = {DrumVoice.HIGH_TOM, DrumVoice.MID_TOM, DrumVoice.LOW_TOM, DrumVoice.FLOOR_TOM}
        toms = [event for event in drums if event.h in tom_voices]
        crashes = [event for event in drums if event.h == DrumVoice.CRASH]

        self.assertTrue(toms)
        self.assertTrue(all(2 * TPB <= event.ton < 4 * TPB for event in toms))
        self.assertIn(4 * TPB, {event.ton for event in crashes})

    def _flooded(self, bars: int = 32, groove: str = "straight_16ths"):
        """Section token on every downbeat, as the bridge tends to emit."""
        return tuple(
            state(beat=b % 4, boundary="section" if b % 4 == 0 else "none", groove=groove)
            for b in range(bars * 4)
        )

    def _drums(self, path, **kwargs):
        cfg = DecodeConfig(**NO_SHIFT)
        score = decode_path_to_score(path, decode_config=cfg, vocabularies=VOCABS, include_terminal_state=True,
                                     **kwargs)
        return by_track(score, "drums")

    def test_crash_signals_form_not_every_bar(self):
        drums = self._drums(self._flooded(32))
        crash_bars = sorted({event.ton // (4 * TPB) for event in drums if event.h == DrumVoice.CRASH})
        self.assertIn(0, crash_bars)  # start
        self.assertIn(31, crash_bars)  # ending
        self.assertLessEqual(len(crash_bars), 5)
        self.assertTrue(all(b2 - b1 >= 8 for b1, b2 in zip(crash_bars, crash_bars[1:-1])))

    def test_open_hat_is_an_occasional_lift(self):
        drums = self._drums(self._flooded(32))
        open_bars = {event.ton // (4 * TPB) for event in drums if event.h == DrumVoice.OPEN_HAT}
        hat_bars = {event.ton // (4 * TPB) for event in drums if event.h == DrumVoice.CLOSED_HAT}
        self.assertLessEqual(len(open_bars), 8)  # at most once per 4-bar phrase
        self.assertGreaterEqual(len(hat_bars), 30)  # the closed hat keeps time throughout

    def test_fills_are_not_in_every_bar(self):
        drums = self._drums(self._flooded(32))
        tom_voices = {DrumVoice.HIGH_TOM, DrumVoice.MID_TOM, DrumVoice.LOW_TOM, DrumVoice.FLOOR_TOM}
        fill_bars = {event.ton // (4 * TPB) for event in drums if event.h in tom_voices}
        self.assertLessEqual(len(fill_bars), 10)

    def test_explicit_section_starts_get_crash_and_lead_in_fill(self):
        path = tuple(state(beat=b % 4) for b in range(64))
        drums = self._drums(path, section_starts=(0, 32))
        crashes = {event.ton for event in drums if event.h == DrumVoice.CRASH}
        tom_voices = {DrumVoice.HIGH_TOM, DrumVoice.MID_TOM, DrumVoice.LOW_TOM, DrumVoice.FLOOR_TOM}
        toms = [event.ton for event in drums if event.h in tom_voices]

        self.assertTrue({0, 32 * TPB, 60 * TPB} <= crashes)
        self.assertTrue(any(30 * TPB <= ton < 32 * TPB for ton in toms))

    def test_ending_is_a_button(self):
        drums = self._drums(self._flooded(8))
        last_bar = 7 * 4 * TPB
        final = [event for event in drums if event.ton >= last_bar]
        self.assertEqual({event.h for event in final}, {DrumVoice.CRASH, DrumVoice.KICK})
        self.assertTrue(all(event.ton == last_bar for event in final))

    def test_drums_emit_abstract_voices(self):
        events, _ = gen_drums(
            progression(), DecodeWindow(0, 16), RNGKey(0), decode_config=DecodeConfig(), vocabularies=VOCABS
        )
        self.assertTrue(events)
        self.assertTrue(all(event.h in set(int(v) for v in DrumVoice) for event in events))

    def test_humanization_shifts_timing_but_keeps_chords_together(self):
        path = progression()
        plain = decode_path_to_score(
            path, decode_config=DecodeConfig(humanize=False), vocabularies=VOCABS, include_terminal_state=True
        )
        human = decode_path_to_score(path, vocabularies=VOCABS, include_terminal_state=True)

        self.assertNotEqual({e.ton for e in plain.note_events}, {e.ton for e in human.note_events})
        self.assertEqual(
            sorted(e.h for e in plain.note_events if e.track == "lead"),
            sorted(e.h for e in human.note_events if e.track == "lead"),
        )
        onsets = sorted(e.ton for e in by_track(human, "comping"))
        clusters = []
        for ton in onsets:
            if clusters and ton - clusters[-1][-1] < TPB // 8:
                clusters[-1].append(ton)
            else:
                clusters.append([ton])
        max_spread_ms = max(c[-1] - c[0] for c in clusters) / TPB * 500.0
        self.assertLess(max_spread_ms, 30.0)

    def test_registers_scale_to_19_edo(self):
        vocabs = build_default_vocabularies(edo=19)
        path = tuple(
            state(beat=b % 4, chord=f"pc_{(b // 2) * 11 % 19}maj", key="pc_0", vocabs=vocabs)
            for b in range(8)
        )
        score = decode_path_to_score(
            path, decode_config=DecodeConfig(humanize=False), vocabularies=vocabs, edo=19,
            include_terminal_state=True,
        )
        bass = by_track(score, "bass")
        low, high = register_to_steps((28, 52), 19)

        self.assertTrue(bass)
        self.assertTrue(all(low <= event.h <= high for event in bass))

    def test_basic_style_remains_available(self):
        score = decode_path_to_score(
            progression(),
            decode_config=DecodeConfig(decoder_style="basic"),
            vocabularies=VOCABS,
            include_terminal_state=True,
        )
        self.assertTrue(all(event.ton % (TPB // 4) == 0 for event in score.note_events))


class TestHarmonicRhythm(unittest.TestCase):
    def test_feature_prefers_downbeat_changes(self):
        prev = state(beat=0, chord="Cmaj")
        change_downbeat = harmonic_rhythm_feature(state(beat=3, chord="Cmaj"), state(beat=0, chord="Fmaj"), 0)
        change_weak = harmonic_rhythm_feature(prev, state(beat=1, chord="Fmaj"), 0)
        hold_weak = harmonic_rhythm_feature(prev, state(beat=1, chord="Cmaj"), 0)

        self.assertGreater(change_downbeat, change_weak)
        self.assertGreater(hold_weak, change_weak)

    def test_weak_beats_gate_chord_candidates(self):
        prev = state(beat=0, chord="Cmaj", groove="straight_8ths")
        meter_id = VOCABS.meters.token_for_label("4/4").id
        hold_id = VOCABS.roles.token_for_label("hold").id
        change_id = VOCABS.roles.token_for_label("change").id
        common = dict(
            prev_state=prev, key_id=prev.key_id, next_meter_id=meter_id, next_boundary_lvl=0,
            groove_id=prev.groove_id, prior=NullPrior(), context=None, vocabularies=VOCABS,
        )
        weak_hold = propose_chord_ids(next_beat_in_bar=1, next_role_id=hold_id, **common)
        weak_change = propose_chord_ids(next_beat_in_bar=1, next_role_id=change_id, **common)
        strong_hold = propose_chord_ids(next_beat_in_bar=2, next_role_id=hold_id, **common)

        self.assertEqual(weak_hold, (prev.chord_id,))
        self.assertGreater(len(weak_change), 1)
        self.assertGreater(len(strong_hold), 1)


class TestDecodeConfigValidation(unittest.TestCase):
    def test_new_fields_are_validated(self):
        with self.assertRaises(ValueError):
            DecodeConfig(decoder_style="fancy")
        with self.assertRaises(ValueError):
            DecodeConfig(swing_ratio=0.9)
        with self.assertRaises(ValueError):
            DecodeConfig(velocity_jitter=0.8)
        with self.assertRaises(ValueError):
            DecodeConfig(tension_microtiming=0.5)
        with self.assertRaises(ValueError):
            DecodeConfig(voicing_cost_weights=(1.0, 1.0))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DecodeConfig(humanize="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DecodeConfig(min_phrase_bars=8, max_phrase_bars=4)
        with self.assertRaises(ValueError):
            DecodeConfig(mid_section_crash_prob=1.5)


class TestRendering(unittest.TestCase):
    def _render(self, score, edo):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.mid")
            render_midi(score, EDO(EDOConfig(n=edo, base_tuning=0)), out)
            return mido.MidiFile(out)

    def test_tracks_get_volume_pan_and_reverb(self):
        score = decode_path_to_score(progression(), vocabularies=VOCABS, include_terminal_state=True)
        midi = self._render(score, 12)
        controls = {
            (track.name, msg.control) for track in midi.tracks for msg in track if msg.type == "control_change"
        }
        for name in ("bass", "comping", "lead", "drums"):
            for control in (7, 10, 91):
                self.assertIn((name, control), controls)

    def test_drum_voices_render_to_gm_keys_in_19_edo(self):
        vocabs = build_default_vocabularies(edo=19)
        path = tuple(state(beat=b % 4, chord="pc_0maj", key="pc_0", vocabs=vocabs) for b in range(8))
        score = decode_path_to_score(path, vocabularies=vocabs, edo=19, include_terminal_state=True)
        midi = self._render(score, 19)
        drum_keys = {
            msg.note for track in midi.tracks if track.name == "drums"
            for msg in track if msg.type == "note_on" and msg.velocity > 0
        }
        self.assertTrue(drum_keys)
        self.assertLessEqual(drum_keys, {36, 37, 38, 42, 43, 44, 45, 46, 47, 49, 50, 51, 53})



class TestOddMeterEndpoints(unittest.TestCase):
    def test_method_a_reaches_endpoints_that_fall_on_weak_beats(self):
        from aimusic.core.config import StyleConfig
        from aimusic.planning.plans import MethodARunConfig, run_method_a

        for meter, beats in (("5/4", 22), ("5/4", 23), ("7/4", 22), ("7/4", 25), ("3/4", 20)):
            with self.subTest(meter=meter):
                config = MethodARunConfig(
                    total_beats=beats,
                    seed=1,
                    use_sampling=True,
                    style_config=StyleConfig(allowed_meters=(meter,), groove_families=("straight",)),
                )
                result = run_method_a(config)
                self.assertEqual(len(result.path), beats + 1)


class TestReturnedKeys(unittest.TestCase):
    def test_track_keys_do_not_replay_sibling_tracks(self):
        from aimusic.decode import DecodeWindow, gen_comping

        path = tuple(state(beat=b % 4) for b in range(8))
        comping_key, bass_key = RNGKey(3).split(2)
        _, returned = gen_comping(
            path, DecodeWindow(0, len(path)), comping_key,
            decode_config=DecodeConfig(humanize=False), vocabularies=VOCABS,
        )
        self.assertNotEqual(returned, bass_key)
        self.assertNotEqual(returned, comping_key)

    def test_decode_path_key_differs_from_humanize_return(self):
        from aimusic.decoding.humanize import humanize_events

        path = tuple(state(beat=b % 4) for b in range(8))
        score, returned = decode_path(path, vocabularies=VOCABS, include_terminal_state=True, rng=RNGKey(5))
        _, humanize_key = humanize_events(
            score.note_events, decode_config=DecodeConfig(), ticks_per_beat=score.ticks_per_beat,
            tempo_bpm=score.tempo_bpm, rng=RNGKey(5).split(5)[4],
        )
        self.assertNotEqual(returned, humanize_key)


class TestHeadTokenDeltaKappaRho(unittest.TestCase):
    """Head token pi = (delta, kappa, rho) (spec notes 7.1 / 8.3)."""

    def test_vocab_keeps_old_ids_and_adds_motions(self):
        heads = VOCABS.heads
        for old_id, label in enumerate(
            ("rest", "root", "third", "fifth", "seventh", "extension", "upper_approach", "lower_approach")
        ):
            token = heads.token_for_id(old_id)
            self.assertEqual((token.label, token.tone), (label, label))
            self.assertEqual(token.motion, "none" if label == "rest" else "step")
        leap = heads.token_for_label("third:leap")
        self.assertEqual((leap.tone, leap.motion), ("third", "leap"))
        self.assertEqual(heads.token_for_label("root:repeat").motion, "repeat")

    def test_delta_is_measured_from_the_region_tonic(self):
        from aimusic.theory.tonal import head_delta, head_pitch_class

        # Third of A minor in C major: pc 0 (C); delta from tonic C = 0.
        self.assertEqual(head_delta("third", 9, "min", 0, 12), 0)
        # Fifth of G7 in C: D = 2 above the tonic; in 19-EDO the same degree is 3 steps.
        self.assertEqual(head_delta("fifth", 7, "7", 0, 12), 2)
        self.assertEqual(head_pitch_class("fifth", 7, "7", 0, 12), 2)
        self.assertEqual(head_delta("fifth", 11, "7", 0, 19), 3)
        self.assertEqual(head_delta("fifth", 0, "dim", 0, 12), 6)

    def test_feasible_motions(self):
        from aimusic.theory.tonal import feasible_head_motions

        self.assertEqual(feasible_head_motions(0, 0, 12), frozenset({"repeat", "leap"}))
        self.assertEqual(feasible_head_motions(0, 2, 12), frozenset({"step", "leap"}))
        self.assertEqual(feasible_head_motions(0, 7, 12), frozenset({"leap"}))

    def test_proposals_only_offer_realisable_motions(self):
        prev = state(beat=0, chord="Cmaj", head="root")
        chord_id = VOCABS.chords.token_for_label("Cmaj").id
        meter_id = VOCABS.meters.token_for_label("4/4").id
        hold = VOCABS.roles.token_for_label("hold").id
        from aimusic.planning.candidates import propose_head_ids

        strong = {VOCABS.heads.token_for_id(i).label for i in propose_head_ids(
            chord_id, meter_id, 2, 0, hold, VOCABS, prev_state=prev)}
        self.assertIn("root:repeat", strong)
        self.assertNotIn("root", strong)  # C -> C cannot be a step
        self.assertNotIn("fifth", strong)  # C -> G cannot be a step
        self.assertIn("fifth:leap", strong)
        weak = {VOCABS.heads.token_for_id(i).label for i in propose_head_ids(
            chord_id, meter_id, 1, 0, hold, VOCABS, prev_state=prev)}
        self.assertIn("root:repeat", weak)
        self.assertFalse(any(label.endswith(":leap") for label in weak))

    def test_motion_feature_penalises_unrealisable_motion(self):
        from aimusic.scoring.gttm_features import head_motion_feature

        prev = state(beat=0, head="root")
        good = head_motion_feature(prev, state(beat=1, head="root:repeat"), 0, vocabularies=VOCABS, edo=12)
        bad = head_motion_feature(prev, state(beat=1, head="root"), 0, vocabularies=VOCABS, edo=12)
        self.assertGreater(good, bad)
        self.assertLess(bad, 0.0)

    def test_natural_decoder_places_heads_by_motion(self):
        from aimusic.decoding.natural import _place_head

        register = (60, 84)
        # From E4 (64) to pitch class G: a step is impossible, a leap is 3 up or 9 down.
        leap = _place_head(7, "leap", 64, 66.0, register, 12, 7)
        self.assertEqual(leap, 67)
        repeat = _place_head(4, "repeat", 64, 70.0, register, 12, 7)
        self.assertEqual(repeat, 64)
        step = _place_head(2, "step", 64, 70.0, register, 12, 7)
        self.assertEqual(step, 62)


if __name__ == "__main__":
    unittest.main()
