"""Pure MTS bulk dump values and exact seven-bit wire validation."""
from dataclasses import FrozenInstanceError, replace
import unittest

from aimusic.theory.mts import (
    MTSBulkDump, MTSFrequency, decode_mts_bulk_dump, edo_mts_bulk_dump,
    encode_mts_bulk_dump, validate_mts_bulk_dump,
)


class TestMTS(unittest.TestCase):
    def test_round_trip_fields_envelope_checksum_and_frequency(self):
        dump = replace(edo_mts_bulk_dump(19, 60), device_id=3, program=42, name='19-EDO MTS')
        data = encode_mts_bulk_dump(dump)
        self.assertEqual(len(data), 406)
        self.assertEqual(data[:5], bytes((0x7e, 3, 8, 1, 42)))
        self.assertEqual(data[5:21], b'19-EDO MTS' + b'\0' * 6)
        self.assertTrue(all(value < 128 for value in data))
        checksum = 0
        for value in data:
            checksum ^= value
        self.assertEqual(checksum, 0)
        self.assertEqual(decode_mts_bulk_dump(data), dump)
        self.assertIsNone(validate_mts_bulk_dump(data))
        self.assertEqual(encode_mts_bulk_dump(decode_mts_bulk_dump(data)), data)
        for key, entry in enumerate(dump.entries):
            self.assertIsNotNone(entry)
            if entry is not None:
                self.assertLessEqual(abs(entry.midi_pitch - (60 + (key - 60) * 12 / 19)) * 100, .004)
                self.assertAlmostEqual(entry.frequency_hz, 440 * 2 ** ((entry.midi_pitch - 69) / 12))

    def test_immutable_values_and_quantization_boundaries(self):
        dump = edo_mts_bulk_dump(12, 60)
        with self.assertRaises(FrozenInstanceError):
            setattr(dump, 'program', 2)
        with self.assertRaises(FrozenInstanceError):
            setattr(dump.entries[60], 'semitone', 1)
        self.assertEqual(MTSFrequency.from_midi_pitch(69).frequency_hz, 440)
        self.assertEqual(MTSFrequency.from_midi_pitch(60.999999), MTSFrequency(61, 0))
        self.assertEqual(MTSFrequency.from_midi_pitch(127 + 16383 / 16384), MTSFrequency(127, 16382))
        self.assertIsNone(MTSFrequency.from_midi_pitch(127.999999))
        sparse = edo_mts_bulk_dump(5, 60)
        self.assertIsNone(sparse.entries[0])
        self.assertEqual(decode_mts_bulk_dump(encode_mts_bulk_dump(sparse)), sparse)
        mutable = list(dump.entries)
        copied = MTSBulkDump(127, 0, '', mutable)
        mutable[0] = None
        self.assertEqual(copied.entries, dump.entries)

    def test_basic_field_validation(self):
        dump = edo_mts_bulk_dump(12, 60)
        for field, value in (('device_id', -1), ('device_id', 128), ('program', True),
                             ('name', 'é'), ('name', 'x' * 17), ('name', 'a\0b'),
                             ('entries', dump.entries[:-1])):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                replace(dump, **{field: value})
        for semitone, fraction in ((128, 0), (-1, 0), (0, -1), (0, 16384), (127, 16383), (True, 0)):
            with self.subTest(word=(semitone, fraction)), self.assertRaises(ValueError):
                MTSFrequency(semitone, fraction)
        for index, value in ((0, 127), (2, 9), (3, 2), (4, 128), (21, 128), (405, 1)):
            data = bytearray(encode_mts_bulk_dump(dump))
            data[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                decode_mts_bulk_dump(data)

    def test_finite_anchor_outside_midi_range_preserves_legacy_mapping(self):
        identity = edo_mts_bulk_dump(12, 0)
        self.assertEqual(edo_mts_bulk_dump(12, -1).entries, identity.entries)
        self.assertEqual(edo_mts_bulk_dump(12, 128).entries, identity.entries)
        half = edo_mts_bulk_dump(12, 128.5)
        self.assertIsNone(half.entries[0])
        self.assertEqual(half.entries[1], MTSFrequency(0, 8192))
        self.assertEqual(len(encode_mts_bulk_dump(half)), 406)


class TestMTSCorruption(unittest.TestCase):
    def test_truncation_framing_and_every_single_byte_corruption(self):
        data = encode_mts_bulk_dump(edo_mts_bulk_dump(19, 60))
        for size in range(len(data)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                decode_mts_bulk_dump(data[:size])
        for framed in (b'\xf0' + data + b'\xf7', data + b'\0'):
            with self.assertRaises(ValueError):
                validate_mts_bulk_dump(framed)
        for index in range(len(data)):
            corrupt = bytearray(data)
            corrupt[index] ^= 1
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, 'envelope|checksum'):
                decode_mts_bulk_dump(corrupt)

    def test_non_seven_bit_values_cannot_be_trusted(self):
        good = list(encode_mts_bulk_dump(edo_mts_bulk_dump(12, 60)))
        for index in (0, 1, 4, 5, 21, 22, 23, 405):
            for value in (-1, 128, 255, True, 1.0, float('nan'), float('inf')):
                corrupt = good.copy()
                corrupt[index] = value
                with self.subTest(index=index, value=value), self.assertRaisesRegex(ValueError, '7-bit'):
                    decode_mts_bulk_dump(corrupt)

    def test_invalid_names_even_with_repaired_checksum(self):
        good = bytearray(encode_mts_bulk_dump(edo_mts_bulk_dump(19, 60)))
        for name in (b'a\0b'.ljust(16, b'\0'), b'\x01' + b' ' * 15, b'\x7f' + b' ' * 15):
            corrupt = good.copy()
            corrupt[5:21] = name
            corrupt[-1] = 0
            for value in corrupt[:-1]:
                corrupt[-1] ^= value
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'name'):
                decode_mts_bulk_dump(corrupt)

    def test_nonfinite_out_of_range_and_overflow_sized_pitches_fail_closed(self):
        for pitch in (-1, 128, float('nan'), float('inf'), -float('inf'), True, 10**1000):
            with self.subTest(pitch=str(pitch)[:30]), self.assertRaises(ValueError):
                MTSFrequency.from_midi_pitch(pitch)
        for base in (float('nan'), float('inf'), -float('inf'), True, 10**1000):
            with self.subTest(base=str(base)[:30]), self.assertRaises(ValueError):
                edo_mts_bulk_dump(19, base)
        for n in (-1, 0, True, 19.0):
            with self.subTest(n=n), self.assertRaises(ValueError):
                edo_mts_bulk_dump(n, 60)

    def test_sentinel_remains_no_change_not_a_frequency(self):
        dump = MTSBulkDump(0, 127, ' ' * 16, (None,) * 128)
        decoded = decode_mts_bulk_dump(encode_mts_bulk_dump(dump))
        self.assertEqual(decoded, dump)
        self.assertTrue(all(entry is None for entry in decoded.entries))

    def test_mts_imports_are_core_only(self):
        import subprocess
        import sys
        code = ('import sys; import aimusic.theory.mts; '
                'assert not any(n.split(".")[0] in {"torch", "librosa", "mido", "numpy", '
                '"soundfile", "pretty_midi"} or n.startswith("aimusic.audio") for n in sys.modules)')
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class TestMTSFeatureDocumentation(unittest.TestCase):
    def test_interchange_docs_keep_native_capability_unsupported(self):
        from pathlib import Path
        docs = Path(__file__).parents[1] / 'docs'
        interchange = (docs / 'microtonal-interchange.md').read_text(encoding='utf-8')
        capabilities = (docs / 'audio-renderer-cache.md').read_text(encoding='utf-8')
        self.assertIn('decode_mts_bulk_dump', interchange)
        self.assertIn('406', interchange)
        self.assertIn('no-change', interchange)
        self.assertIn('| MTS bulk tuning | Supported symbolic interchange | Unsupported |', capabilities)
        self.assertIn('MTS native rendering remains unsupported', (docs / 'audio-pipeline.md').read_text(encoding='utf-8'))
