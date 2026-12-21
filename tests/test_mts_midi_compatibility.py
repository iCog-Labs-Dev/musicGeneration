"""Full MIDI byte goldens captured before extracting the private MTS encoder."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aimusic.core.component_types import SymbolicNote
from aimusic.core.config import EDOConfig, MicrotonalRendering
from aimusic.core.core_types import NoteEvent, Score
from aimusic.render import midi_render
from aimusic.theory.edo import EDO
from aimusic.theory.mts import encode_mts_bulk_dump

FIXTURE = Path(__file__).parent / 'fixtures' / 'mts' / 'legacy-midi.json'


def render_case(n, base, kind, path):
    edo = EDO(EDOConfig(n=n, base_tuning=base, microtonal_rendering_method=MicrotonalRendering.MTS))
    if kind == 'single':
        notes = [SymbolicNote(pitch_height=h, start_time=float(i), end_time=float(i + 1))
                 for i, h in enumerate((-5, 0, 1, 7, 12))]
        midi_render.render_midi(notes, edo, str(path))
    else:
        score = Score(note_events=(NoteEvent(0, 480, 0, .8, track='lead'),
                                   NoteEvent(480, 960, 1, .7, track='lead'),
                                   NoteEvent(0, 960, -5, .9, track='bass'),
                                   NoteEvent(0, 120, 36, 1.0, track='drums')))
        midi_render.render_midi(score, edo, str(path))
    return path.read_bytes()


class TestMTSMidiCompatibility(unittest.TestCase):
    def test_all_legacy_midi_bytes_are_unchanged(self):
        cases = json.loads(FIXTURE.read_text())['cases']
        self.assertEqual(len(cases), 8)
        with tempfile.TemporaryDirectory() as tmp:
            for case in cases:
                with self.subTest(n=case['n'], base=case['base'], kind=case['kind']):
                    actual = render_case(case['n'], case['base'], case['kind'], Path(tmp) / 'out.mid')
                    self.assertEqual(actual, bytes.fromhex(case['hex']))

    def test_renderer_delegates_to_shared_encoder(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(midi_render, 'encode_mts_bulk_dump', wraps=encode_mts_bulk_dump) as encode:
            render_case(19, 60, 'single', Path(tmp) / 'out.mid')
            encode.assert_called_once()
