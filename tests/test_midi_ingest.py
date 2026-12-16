from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import mido

from aimusic.core.config import StyleConfig
from aimusic.core.vocab import build_default_vocabularies
from aimusic.ml.annotate import annotate_beat_grid
from aimusic.ml.dataset import corpus_file_examples
from aimusic.ml.midi_ingest import parse_midi_beats
from aimusic.scoring.gttm_features import strong_beat_alignment


def write_simple_c_g_progression(path: Path) -> None:
    """Write a two-beat MIDI with C major then G major harmony."""
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))

    # Beat 0: C major (C4 E4 G4)
    track.append(mido.Message("note_on", note=60, velocity=80, time=0, channel=0))
    track.append(mido.Message("note_on", note=64, velocity=80, time=0, channel=0))
    track.append(mido.Message("note_on", note=67, velocity=80, time=0, channel=0))

    # Beat 1: G major (G3 B3 D4) after one quarter note
    track.append(mido.Message("note_off", note=60, velocity=80, time=480, channel=0))
    track.append(mido.Message("note_off", note=64, velocity=80, time=0, channel=0))
    track.append(mido.Message("note_off", note=67, velocity=80, time=0, channel=0))
    track.append(mido.Message("note_on", note=55, velocity=80, time=0, channel=0))
    track.append(mido.Message("note_on", note=59, velocity=80, time=0, channel=0))
    track.append(mido.Message("note_on", note=62, velocity=80, time=0, channel=0))
    track.append(mido.MetaMessage("end_of_track", time=480))
    mid.save(str(path))


class TestMidiIngest(unittest.TestCase):
    def test_odd_meter_uses_seven_eighth_pulses_and_resets_at_meter_changes(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "mixed.mid"
            midi = mido.MidiFile(ticks_per_beat=480)
            track = midi.add_track()
            track.append(mido.Message("note_on", note=60, velocity=80))
            track.append(mido.Message("note_off", note=60, time=1920))
            track.append(mido.MetaMessage("time_signature", numerator=7, denominator=8))
            track.append(mido.Message("note_on", note=64, velocity=80))
            track.append(mido.Message("note_off", note=64, time=3360))
            track.append(mido.MetaMessage("time_signature", numerator=5, denominator=4))
            track.append(mido.Message("note_on", note=67, velocity=80))
            midi.save(path)
            grid = parse_midi_beats(path)

        odd = tuple(beat for beat in grid.beats if beat.meter_signature == "7/8")
        self.assertEqual([beat.beat_in_bar for beat in odd], list(range(7)) * 2)
        self.assertEqual([beat.bar_index for beat in odd], [1] * 7 + [2] * 7)
        self.assertTrue(all(beat.harmonic_pitches == (64,) for beat in odd))
        self.assertEqual((grid.beats[-1].meter_signature, grid.beats[-1].beat_in_bar,
                          grid.beats[-1].bar_index), ("5/4", 0, 3))
        vocab = build_default_vocabularies(StyleConfig(allowed_meters=("7/8",)))
        self.assertEqual(vocab.meters.token_for_label("7/8").strong_beats, (0, 2, 4))
        annotated = annotate_beat_grid(grid, vocab)
        self.assertEqual({state.beat_in_bar for state in annotated if state.boundary_lvl}, {0, 2, 4})
        self.assertEqual([state.beat_in_bar for state in annotated[:7]
                          if strong_beat_alignment(state, vocab.meters.id_map) > 0], [0, 2, 4])

    def test_odd_meter_examples_do_not_learn_across_a_silent_pulse(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            midi = mido.MidiFile(ticks_per_beat=480)
            track = midi.add_track()
            track.append(mido.MetaMessage("time_signature", numerator=7, denominator=8))
            track.append(mido.Message("note_on", note=60, velocity=80))
            track.append(mido.Message("note_off", note=60, time=240))
            track.append(mido.Message("note_on", note=64, velocity=80, time=240))
            track.append(mido.Message("note_off", note=64, time=240))
            path = Path(tmp_dir) / "silent-pulse.mid"
            midi.save(path)
            vocab = build_default_vocabularies(StyleConfig(allowed_meters=("7/8",)))
            self.assertEqual(corpus_file_examples(path, vocab), (2, ()))

    def test_parse_midi_beats_extracts_two_beats(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            midi_path = Path(tmp_dir) / "simple.mid"
            write_simple_c_g_progression(midi_path)
            grid = parse_midi_beats(midi_path)

        self.assertEqual(grid.ticks_per_beat, 480)
        self.assertGreaterEqual(len(grid.beats), 2)
        self.assertEqual(grid.beats[0].meter_signature, "4/4")
        self.assertIn(60, grid.beats[0].harmonic_pitches)

    def test_six_eight_carries_sustained_harmony_and_four_four_splits_silent_gaps(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            # 6/8 sustained harmony
            midi_68 = mido.MidiFile(ticks_per_beat=480)
            tr = midi_68.add_track()
            tr.append(mido.MetaMessage("time_signature", numerator=6, denominator=8, time=0))
            tr.append(mido.Message("note_on", note=60, velocity=80, time=0, channel=0))
            tr.append(mido.Message("note_off", note=60, velocity=0, time=1440, channel=0))
            p68 = Path(tmp_dir) / "six_eight.mid"
            midi_68.save(str(p68))
            grid = parse_midi_beats(p68)
            self.assertEqual(len(grid.beats), 6)
            self.assertTrue(all(b.harmonic_pitches == (60,) for b in grid.beats))

            # 4/4 silent gap at beat 1 must NOT stitch beat 0 -> beat 2
            midi_gap = mido.MidiFile(ticks_per_beat=480)
            tr2 = midi_gap.add_track()
            tr2.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
            tr2.append(mido.Message("note_on", note=60, velocity=80, time=0, channel=0))
            tr2.append(mido.Message("note_off", note=60, velocity=0, time=480, channel=0))
            tr2.append(mido.Message("note_on", note=67, velocity=80, time=480, channel=0))
            tr2.append(mido.Message("note_off", note=67, velocity=0, time=480, channel=0))
            pgap = Path(tmp_dir) / "four_four_gap.mid"
            midi_gap.save(str(pgap))
            vocab = build_default_vocabularies(StyleConfig(allowed_meters=("4/4",)))
            count, examples = corpus_file_examples(pgap, vocab, history_len=2)
            self.assertEqual(count, 2)
            self.assertEqual(examples, ())

    def test_19edo_mpe_and_mts_preserve_distinct_pitch_classes_on_same_midi_key(self):
        from aimusic.core.config import EDOConfig, MicrotonalRendering
        from aimusic.render.midi_render import _mts_tuning_sysex
        from aimusic.theory.edo import EDO

        vocabs_19 = build_default_vocabularies(StyleConfig(allowed_meters=("4/4",)), edo=19)
        edo_mpe = EDO(EDOConfig(n=19, base_tuning=60.0, pitch_bend_range=48,
                                microtonal_rendering_method=MicrotonalRendering.MPE))
        # Steps 1 and 2 in 19-EDO both map to nearest MIDI key 61 with opposite bends!
        k1, b1 = edo_mpe.to_midi(1)
        k2, b2 = edo_mpe.to_midi(2)
        self.assertEqual(k1, 61)
        self.assertEqual(k2, 61)
        self.assertNotEqual(b1, b2)

        with tempfile.TemporaryDirectory() as tmp_dir:
            # MPE test with RPN 0,0 = +/-48 semitones
            mid = mido.MidiFile(ticks_per_beat=480)
            tr = mid.add_track()
            tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
            # RPN 0,0 pitch bend sensitivity = 48 semitones on channel 1
            tr.append(mido.Message("control_change", channel=1, control=101, value=0, time=0))
            tr.append(mido.Message("control_change", channel=1, control=100, value=0, time=0))
            tr.append(mido.Message("control_change", channel=1, control=6, value=48, time=0))
            tr.append(mido.Message("control_change", channel=1, control=38, value=0, time=0))
            # Beat 0: 19-EDO step 1 (plus major triad tones 1+6=7, 1+11=12)
            for idx, step in enumerate((1, 7, 12)):
                ch = idx + 1
                tr.append(mido.Message("control_change", channel=ch, control=101, value=0, time=0))
                tr.append(mido.Message("control_change", channel=ch, control=100, value=0, time=0))
                tr.append(mido.Message("control_change", channel=ch, control=6, value=48, time=0))
                tr.append(mido.Message("control_change", channel=ch, control=38, value=0, time=0))
                note, bend = edo_mpe.to_midi(step)
                tr.append(mido.Message("pitchwheel", channel=ch, pitch=bend, time=0))
                tr.append(mido.Message("note_on", channel=ch, note=note, velocity=80, time=0))
            # Beat 1: 19-EDO step 2 (plus major triad tones 2+6=8, 2+11=13)
            for idx, step in enumerate((1, 7, 12)):
                note, _ = edo_mpe.to_midi(step)
                tr.append(mido.Message("note_off", channel=idx + 1, note=note, velocity=0, time=480 if idx == 0 else 0))
            for idx, step in enumerate((2, 8, 13)):
                ch = idx + 1
                note, bend = edo_mpe.to_midi(step)
                tr.append(mido.Message("pitchwheel", channel=ch, pitch=bend, time=0))
                tr.append(mido.Message("note_on", channel=ch, note=note, velocity=80, time=0))
            p_mpe = Path(tmp_dir) / "mpe_19.mid"
            mid.save(str(p_mpe))
            grid_mpe = parse_midi_beats(p_mpe)
            states_mpe = annotate_beat_grid(grid_mpe, vocabs_19, edo=19)
            self.assertEqual(len(states_mpe), 2)
            self.assertEqual(vocabs_19.chords.token_for_id(states_mpe[0].chord_id).root_pc, 1)
            self.assertEqual(vocabs_19.chords.token_for_id(states_mpe[1].chord_id).root_pc, 2)

            # MTS Bulk Tuning Dump SysEx test (base_tuning=60 -> step 0 is MIDI 60, NOT 60%19=3)
            edo_mts = EDO(EDOConfig(n=19, base_tuning=60.0, microtonal_rendering_method=MicrotonalRendering.MTS))
            mid_mts = mido.MidiFile(ticks_per_beat=480)
            tr_m = mid_mts.add_track()
            tr_m.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
            tr_m.append(_mts_tuning_sysex(edo_mts))
            for step in (0, 6, 11):
                note, _ = edo_mts.to_midi(step)
                tr_m.append(mido.Message("note_on", channel=0, note=note, velocity=80, time=0))
            p_mts = Path(tmp_dir) / "mts_19.mid"
            mid_mts.save(str(p_mts))
            grid_mts = parse_midi_beats(p_mts)
            states_mts = annotate_beat_grid(grid_mts, vocabs_19, edo=19)
            self.assertEqual(len(states_mts), 1)
            self.assertEqual(vocabs_19.chords.token_for_id(states_mts[0].chord_id).root_pc, 0)

    def test_zero_length_note_does_not_stick_in_denominator_ge_8_beats(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            mid = mido.MidiFile(ticks_per_beat=480)
            tr = mid.add_track()
            tr.append(mido.MetaMessage("time_signature", numerator=6, denominator=8, time=0))
            tr.append(mido.Message("note_on", channel=0, note=60, velocity=100, time=0))
            tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=0))
            tr.append(mido.Message("note_on", channel=0, note=64, velocity=100, time=480))
            tr.append(mido.Message("note_off", channel=0, note=64, velocity=0, time=240))
            path = Path(tmp_dir) / "zero_len.mid"
            mid.save(str(path))
            grid = parse_midi_beats(path)
            self.assertEqual(grid.beats[0].harmonic_pitches, (60,))
            self.assertEqual(grid.beats[1].harmonic_pitches, ())
            self.assertEqual(grid.beats[2].harmonic_pitches, (64,))

    def test_nrpn_deselects_rpn_and_trailing_time_signature_and_mts_checksum(self):
        from aimusic.core.config import EDOConfig, MicrotonalRendering
        from aimusic.ml.midi_ingest import _parse_mts_bulk_tuning_dump
        from aimusic.render.midi_render import _mts_tuning_sysex
        from aimusic.theory.edo import EDO

        raw = list(
            _mts_tuning_sysex(
                EDO(EDOConfig(n=19, base_tuning=60.0, microtonal_rendering_method=MicrotonalRendering.MTS))
            ).data
        )
        self.assertIsNotNone(_parse_mts_bulk_tuning_dump(tuple(raw)))
        raw[-1] ^= 0x55
        self.assertIsNone(_parse_mts_bulk_tuning_dump(tuple(raw)))

        with tempfile.TemporaryDirectory() as tmp_dir:
            mid = mido.MidiFile(ticks_per_beat=480)
            tr = mid.add_track()
            tr.append(mido.Message("control_change", channel=0, control=101, value=0, time=0))
            tr.append(mido.Message("control_change", channel=0, control=100, value=0, time=0))
            tr.append(mido.Message("control_change", channel=0, control=6, value=12, time=0))
            tr.append(mido.Message("control_change", channel=0, control=99, value=1, time=0))
            tr.append(mido.Message("control_change", channel=0, control=98, value=2, time=0))
            tr.append(mido.Message("control_change", channel=0, control=6, value=64, time=0))
            tr.append(mido.Message("pitchwheel", channel=0, pitch=8191, time=0))
            tr.append(mido.Message("note_on", channel=0, note=60, velocity=100, time=0))
            tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480))
            p_nrpn = Path(tmp_dir) / "nrpn.mid"
            mid.save(str(p_nrpn))
            grid = parse_midi_beats(p_nrpn)
            self.assertAlmostEqual(grid.beats[0].harmonic_midi_pitches[0], 72.0, places=3)

            mid2 = mido.MidiFile(ticks_per_beat=480)
            tr2 = mid2.add_track()
            tr2.append(mido.MetaMessage("time_signature", numerator=6, denominator=8, time=0))
            tr2.append(mido.Message("note_on", channel=0, note=60, velocity=100, time=0))
            tr2.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=720))
            tr2.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=240))
            p_ts = Path(tmp_dir) / "trailing_ts.mid"
            mid2.save(str(p_ts))
            grid2 = parse_midi_beats(p_ts)
            self.assertEqual(len(grid2.beats), 3)
            self.assertTrue(all(b.harmonic_pitches == (60,) for b in grid2.beats))


if __name__ == "__main__":
    unittest.main()
