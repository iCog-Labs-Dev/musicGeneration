"""Adversarial returned-WAV validation without network, files, or DSP libraries."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import struct
import unittest

from aimusic.audio.restyle_model import (
    PROVIDER_ATTEMPT_SCHEMA, PROVIDER_REQUEST_SCHEMA, PricingEstimate,
    ProviderAttempt, ProviderRequest, ProviderResponse,
)
from aimusic.audio.restyle_source import encode_float32_wav, read_native_wav
from aimusic.audio.restyle_wave import (
    encode_pcm16_wav, read_pcm16_wav, validate_response_wav, validate_returned_wav,
)


def wav(values, channels=1, rate=8000):
    return encode_pcm16_wav(struct.pack("<" + "h" * len(values), *values),
                           sample_rate=rate, channels=channels)


def riff_chunk(kind, data):
    return kind + struct.pack("<I", len(data)) + data + b"\0" * (len(data) % 2)


def riff(chunks):
    body = b"WAVE" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


class TestReturnedWave(unittest.TestCase):
    def setUp(self):
        self.payload = wav([0, -32768, 32767, 1, -1, 200, -300, 400])
        self.kwargs = dict(sample_rate=8000, channels=1, expected_frames=8,
                           tolerance_frames=0, max_size=4096)

    def test_complete_pcm16_metadata_and_exact_digests(self):
        evidence, pcm = read_pcm16_wav(self.payload, **self.kwargs)
        self.assertEqual(pcm, self.payload[44:])
        self.assertEqual((evidence.frames, evidence.peak, evidence.sample_width), (8, 32768, 2))
        self.assertEqual(evidence.sha256, hashlib.sha256(self.payload).hexdigest())
        self.assertEqual(evidence.pcm_sha256, hashlib.sha256(pcm).hexdigest())
        self.assertEqual(evidence.to_dict()["size"], len(self.payload))

    def test_tolerance_allows_tail_only_never_missing_frames(self):
        options = dict(self.kwargs, tolerance_frames=2)
        self.assertEqual(validate_returned_wav(wav([12] * 10), **options).frames, 10)
        for count in (6, 7, 11):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "duration"):
                validate_returned_wav(wav([12] * count), **options)

    def test_parameter_bounds_fail_before_decode(self):
        for changes in ({"sample_rate": True}, {"sample_rate": 0}, {"channels": True},
                        {"channels": 3}, {"expected_frames": 0}, {"expected_frames": 1.0},
                        {"tolerance_frames": -1}, {"tolerance_frames": 8001},
                        {"tolerance_frames": float("nan")}, {"max_size": 43},
                        {"max_size": 512 * 1024**2 + 1}, {"require_activity": 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_returned_wav(self.payload, **dict(self.kwargs, **changes))

    def test_malformed_riff_corruption_matrix(self):
        fmt = self.payload[20:36]
        data = self.payload[44:]
        cases = (
            b"not audio",
            self.payload[:-1], self.payload + b"trailing bytes",
            b"RIFX" + self.payload[4:],
            riff([riff_chunk(b"fmt ", fmt), riff_chunk(b"fmt ", fmt), riff_chunk(b"data", data)]),
            riff([riff_chunk(b"fmt ", fmt), riff_chunk(b"data", data), riff_chunk(b"data", data)]),
            riff([riff_chunk(b"data", data), riff_chunk(b"fmt ", fmt)]),
            riff([riff_chunk(b"fmt ", fmt)]),
            riff([riff_chunk(b"fmt ", fmt), riff_chunk(b"data", data[:-1])]),
            riff([riff_chunk(b"fmt ", fmt), b"data" + struct.pack("<I", 2**32 - 1)]),
            riff([riff_chunk(b"fmt ", fmt), riff_chunk(b"data", data), b"bad"]),
            riff([riff_chunk(b"fmt ", fmt), riff_chunk(b"data", data)] +
                 [riff_chunk(b"JUNK", b"") for _ in range(127)]),
        )
        for payload in cases:
            with self.subTest(payload=payload[:24]), self.assertRaises(ValueError):
                validate_returned_wav(payload, **self.kwargs)

    def test_contradictory_alignment_byte_rate_and_format_are_rejected(self):
        for offset, replacement in ((20, struct.pack("<H", 3)),
                                    (28, struct.pack("<I", 1)),
                                    (32, struct.pack("<H", 4)),
                                    (34, struct.pack("<H", 8))):
            changed = self.payload[:offset] + replacement + self.payload[offset + len(replacement):]
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                validate_returned_wav(changed, **self.kwargs)

    def test_nan_inf_and_other_float_samples_never_enter_pcm16_contract(self):
        fmt = struct.pack("<HHIIHH", 3, 1, 8000, 32000, 4, 32)
        for value in (float("nan"), float("inf"), -float("inf"), 0.1):
            payload = riff([riff_chunk(b"fmt ", fmt),
                            riff_chunk(b"data", struct.pack("<8f", *([value] * 8)))])
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "PCM16"):
                validate_returned_wav(payload, **self.kwargs)

    def test_channels_rate_size_and_activity_are_bound(self):
        for payload, message in ((wav([1] * 16, channels=2), "channels"),
                                 (wav([1] * 8, rate=16000), "sample rate"),
                                 (wav([0] * 8), "silent")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                validate_returned_wav(payload, **self.kwargs)
        with self.assertRaisesRegex(ValueError, "size"):
            validate_returned_wav(self.payload, **dict(self.kwargs, max_size=44))
        evidence = validate_returned_wav(wav([0] * 8), **self.kwargs, require_activity=False)
        self.assertEqual(evidence.peak, 0)
        # Opposite stereo channels must not cancel during activity validation.
        stereo = wav([100, -100] * 8, channels=2)
        self.assertEqual(validate_returned_wav(stereo, **dict(self.kwargs, channels=2)).peak, 100)

    def test_metadata_is_allowed_but_covered_by_container_digest(self):
        payload = riff([riff_chunk(b"fmt ", self.payload[20:36]),
                        riff_chunk(b"JUNK", b"abc"), riff_chunk(b"data", self.payload[44:]),
                        riff_chunk(b"LIST", b"fixture")])
        evidence, pcm = read_pcm16_wav(payload, **self.kwargs)
        self.assertEqual(pcm, self.payload[44:])
        self.assertNotEqual(evidence.sha256, hashlib.sha256(self.payload).hexdigest())

    def request(self):
        return ProviderRequest(
            PROVIDER_REQUEST_SCHEMA, "stable_audio_a2a", "stable-audio-2.5",
            "stable-audio-2-a2a/2026-12-21", "mock", "clear lead", "a" * 64, "b" * 64,
            hashlib.sha256(self.payload).hexdigest(), len(self.payload), 1, .5,
            .001, 8000, 1, 8, 4096, "wav", PricingEstimate("fixture-v1", 1, .04))

    def test_response_binds_request_attempt_size_and_digest(self):
        request = self.request()
        attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, request.sha256, 1, None)
        response = ProviderResponse(request.sha256, attempt.sha256, "audio/wav",
                                    len(self.payload), hashlib.sha256(self.payload).hexdigest(), 0)
        bound = validate_response_wav(self.payload, request, response, tolerance_frames=0)
        self.assertEqual(bound.request_sha256, request.sha256)
        self.assertEqual(bound.attempt_sha256, attempt.sha256)
        self.assertEqual(bound.to_dict()["tolerance_frames"], 0)
        for changed in (replace(response, request_sha256="f" * 64),
                        replace(response, size=len(self.payload) + 1),
                        replace(response, sha256="e" * 64)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                validate_response_wav(self.payload, request, changed, tolerance_frames=0)

    def test_encoder_rejects_incomplete_or_mutable_frames(self):
        for pcm in (b"", b"x", bytearray(b"xx")):
            with self.subTest(pcm=pcm), self.assertRaises(ValueError):
                encode_pcm16_wav(pcm, sample_rate=8000, channels=1)


class TestNativeWave(unittest.TestCase):
    def setUp(self):
        self.kwargs = dict(sample_rate=8000, channels=2, expected_frames=4, max_size=4096)
        self.samples = struct.pack("<8f", -0.0, 0.0, 2**-149, -2**-149, .1, -.1, 1.0, -1.0)
        self.payload = encode_float32_wav(self.samples, sample_rate=8000, channels=2)

    def test_finite_float_source_retains_exact_sample_bytes(self):
        evidence, samples = read_native_wav(self.payload, **self.kwargs)
        self.assertEqual(samples, self.samples)
        self.assertEqual((evidence.frames, evidence.sample_width, evidence.peak), (4, 4, 1.0))
        self.assertEqual(evidence.pcm_sha256, hashlib.sha256(self.samples).hexdigest())
        with self.assertRaisesRegex(ValueError, "PCM16"):
            validate_returned_wav(self.payload, **self.kwargs, tolerance_frames=0)

    def test_native_float_nonfinite_and_out_of_range_fail(self):
        for value in (float("nan"), float("inf"), -float("inf"), 1.01, -1.01):
            payload = encode_float32_wav(struct.pack("<8f", value, *([0.0] * 7)),
                                         sample_rate=8000, channels=2)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite.*normalized"):
                read_native_wav(payload, **self.kwargs)

    def test_native_float_bounds_and_corruption_fail(self):
        for changes in ({"channels": 1}, {"sample_rate": 16000}, {"expected_frames": 3},
                        {"max_size": 44}, {"require_activity": 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                read_native_wav(self.payload, **dict(self.kwargs, **changes))
        for payload in (self.payload[:-1], self.payload + b"extra"):
            with self.assertRaises(ValueError):
                read_native_wav(payload, **self.kwargs)
        silence = encode_float32_wav(struct.pack("<8f", *([-0.0] * 8)), sample_rate=8000, channels=2)
        self.assertEqual(read_native_wav(silence, **self.kwargs)[0].peak, 0)
        with self.assertRaisesRegex(ValueError, "silent"):
            read_native_wav(silence, **self.kwargs, require_activity=True)


if __name__ == "__main__":
    unittest.main()
