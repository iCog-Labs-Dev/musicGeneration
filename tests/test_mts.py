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
