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
                   (100.0, 99.0), (100.0, 100.0), (192001.0,), (1e-8,), (True,), (1200.0,) * 257, (10**1000,))
        for intervals in invalid:
            with self.subTest(intervals=intervals), self.assertRaises(ValueError):
                ScalaScale('invalid', intervals)
        for description in ('', ' ', 'a\nb', 'a\x00b', '!comment', 'x' * 1025, '\ufeffscale'):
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


class TestScalaParser(unittest.TestCase):
    def test_comments_ratios_cents_and_utf8(self):
        from aimusic.theory.scala import parse_scala
        text = '! source\r\n Échelle \r\n3 ! count\r\n100.0\r\n3/2 ! fifth\r\n2\r\n'
        result = parse_scala(text.encode('utf-8'))
        self.assertEqual(result.description, 'Échelle')
        self.assertEqual(result.intervals_cents[0], 100.0)
        self.assertAlmostEqual(result.intervals_cents[1], 701.9550008653874)
        self.assertEqual(result.period_cents, 1200.0)
        self.assertEqual(result, parse_scala(text))

    def test_malformed_and_unsupported_have_no_result(self):
        from aimusic.theory.scala import parse_scala
        cases = (b'\xff', '\ud800', '\ufefftest\n1\n2', '', '! comments only',
                 'test\n0\n', 'test\n257\n', 'test\n-1\n', 'test\n1.0\n2',
                 'test\n2\n2', 'test\n1\n2\n3', 'test\n1\nnan', 'test\n1\ninf',
                 'test\n1\n1e3', 'test\n1\n1e3.0', 'test\n1\n+100.0',
                 'test\n1\n-100.0', 'test\n1\n0.0', 'test\n1\n1/0', 'test\n1\n1/1',
                 'test\n1\n1/2', 'test\n1\n3 / 2', 'test\n1\n2 annotation',
                 'test\n1\n192001.0', 'test\n1\n0.00000001', 'test\n1\n1000000000001/1',
                 'test\n2\n200.0\n100.0', 'test\n2\n100.0\n100.0',
                 'test\n1\n' + '9' * 65, 'x' * 1025 + '\n1\n2',
                 '!\n' * 1025, '!' + 'x' * 65536)
        for text in cases:
            with self.subTest(text=repr(text)[:80]), self.assertRaises(ValueError):
                parse_scala(text)


class TestScalaWriter(unittest.TestCase):
    def test_canonical_fixtures_round_trip(self):
        from pathlib import Path
        from aimusic.theory.scala import parse_scala, write_scala
        for n in (12, 19):
            with self.subTest(n=n):
                fixture = Path(__file__).parent / 'fixtures' / 'scala' / f'{n}edo.scl'
                expected = fixture.read_bytes()
                scale = edo_scale(n)
                self.assertEqual(write_scala(scale).encode('utf-8'), expected)
                self.assertEqual(parse_scala(expected), scale)
                self.assertEqual(parse_scala(write_scala(parse_scala(expected))), scale)
                self.assertEqual(write_scala(parse_scala(expected)), write_scala(scale))

    def test_arbitrary_cents_round_trip_without_scientific_notation(self):
        from aimusic.theory.scala import parse_scala, write_scala
        for scale in (ScalaScale('tiny', (0.000001234567890123, 1200.0)),
                      parse_scala('ratio\n2\n3/2\n2'), edo_scale(31)):
            text = write_scala(scale)
            self.assertEqual(parse_scala(text), scale)
            self.assertEqual(write_scala(parse_scala(text)), text)
            self.assertTrue(text.endswith('\n'))
            self.assertNotIn('\r', text)
            self.assertTrue(all('.' in line for line in text.splitlines()[3:]))


class TestScalaDocumentation(unittest.TestCase):
    def test_documented_scala_examples_parse(self):
        from pathlib import Path
        import re
        from aimusic.theory.scala import parse_scala, write_scala
        doc = (Path(__file__).parents[1] / 'docs' / 'microtonal-interchange.md').read_text(encoding='utf-8')
        examples = re.findall(r'```scl\n(.*?)```', doc, re.DOTALL)
        self.assertTrue(examples)
        for example in examples:
            scale = parse_scala(example)
            self.assertEqual(parse_scala(write_scala(scale)), scale)
        self.assertIn('not renderer certification', doc)
