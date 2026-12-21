"""Pure Scala interchange: values, bounded syntax and canonical bytes."""
from dataclasses import FrozenInstanceError
import subprocess
import sys
import unittest

from aimusic.theory.scala import ScalaScale, edo_scale


class TestScalaValues(unittest.TestCase):
    def test_equal_frozen_edo_generic_values(self):
        for n in (1, 12, 19, 31):
            scale = edo_scale(n)
            self.assertEqual(scale, ScalaScale(f'{n}-EDO', tuple(1200.0 * i / n for i in range(1, n + 1))))
            self.assertEqual(scale.pitch_count, n)
            self.assertEqual(scale.period_cents, 1200.0)
            self.assertEqual(hash(scale), hash(edo_scale(n)))
            with self.assertRaises(FrozenInstanceError):
                setattr(scale, 'description', 'changed')
        self.assertEqual(ScalaScale('non-octave', (700.0, 1901.0)).period_cents, 1901.0)

    def test_interval_and_description_invariants(self):
        invalid = ((), (0.0,), (-1.0,), (float('nan'),), (float('inf'),),
                   (100.0, 99.0), (100.0, 100.0), (192001.0,), (1e-8,), (True,), (1200.0,) * 257)
        for intervals in invalid:
            with self.subTest(intervals=intervals), self.assertRaises(ValueError):
                ScalaScale('invalid', intervals)
        for description in ('', ' ', 'a\nb', 'a\x00b', '!comment', 'x' * 1025):
            with self.subTest(description=description), self.assertRaises(ValueError):
                ScalaScale(description, (1200.0,))
        for n in (0, -1, 257, True, 12.5):
            with self.subTest(n=n), self.assertRaises(ValueError):
                edo_scale(n)

    def test_intervals_are_deeply_immutable(self):
        values = [100.0, 1200.0]
        scale = ScalaScale('test', values)
        values[0] = 200.0
        self.assertEqual(scale.intervals_cents, (100.0, 1200.0))

    def test_import_does_not_load_optional_dependencies(self):
        code = ('import sys; import aimusic.theory.scala; '
                'assert not any(n.split(".")[0] in {"torch", "librosa", "mido", "numpy", '
                '"soundfile", "pretty_midi"} or n.startswith("aimusic.audio") for n in sys.modules)')
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
