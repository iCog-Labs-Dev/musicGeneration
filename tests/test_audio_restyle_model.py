"""Provider-neutral immutable restyle records."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
import math
import unittest

from aimusic.audio.restyle_model import (
    ERROR_KINDS, PROVIDER_ATTEMPT_SCHEMA, PROVIDER_REQUEST_SCHEMA,
    PROVIDER_RESULT_SCHEMA, PricingEstimate, ProviderAttempt, ProviderError,
    ProviderRequest, ProviderResponse, ProviderResult,
)


A = "a" * 64
B = "b" * 64
C = "c" * 64


class TestProviderRecords(unittest.TestCase):
    def request(self, **changes):
        values = dict(schema=PROVIDER_REQUEST_SCHEMA, endpoint="stable_audio_a2a",
                      model="stable-audio-2.5", contract_version="stable-audio-2-a2a/2026-12-21",
                      mode="mock", prompt="clear lead stem", prompt_sha256=A,
                      chunk_sha256=B, source_sha256=C,
                      source_size=1024, seed=7, strength=.65, duration_seconds=8.0,
                      sample_rate=8000, channels=1, expected_frames=64000,
                      max_response_size=200000,
                      output_format="wav", price=PricingEstimate("fixture-v1", 1.0, .04))
        values.update(changes)
        return ProviderRequest(**values)

    def successful_result(self):
        request = self.request()
        attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, request.sha256, 1, None)
        response = ProviderResponse(request.sha256, attempt.sha256, "audio/wav", 44,
                                    A, 12.5)
        return request, ProviderResult(PROVIDER_RESULT_SCHEMA, request.sha256,
                                       attempt, response, None)

    def test_request_and_result_are_canonical_frozen_and_bound(self):
        request, result = self.successful_result()
        rebuilt = ProviderRequest.from_dict(json.loads(request.canonical_bytes()))
        self.assertEqual(request, rebuilt)
        self.assertEqual(request.sha256, rebuilt.sha256)
        self.assertEqual(json.loads(result.canonical_bytes())["response"]["sha256"], A)
        with self.assertRaises(FrozenInstanceError):
            request.seed = 9  # type: ignore[misc]
        changed = self.request(seed=8)
        self.assertNotEqual(changed.sha256, request.sha256)

    def test_all_error_classes_have_canonical_retry_behavior(self):
        request = self.request()
        attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, request.sha256, 1, None)
        for kind in ERROR_KINDS:
            error = ProviderError(request.sha256, attempt.sha256, kind,
                                  kind in ("rate_limit", "server", "transport"),
                                  None if kind == "transport" else 500, "bounded failure")
            result = ProviderResult(PROVIDER_RESULT_SCHEMA, request.sha256,
                                    attempt, None, error)
            self.assertEqual(result.error, error)
            with self.assertRaises(ValueError):
                ProviderError(request.sha256, attempt.sha256, kind,
                              not error.retryable, error.status_code, "failure")

    def test_secrets_cannot_enter_records(self):
        request, result = self.successful_result()
        serialized = request.canonical_bytes() + result.canonical_bytes()
        lowered = serialized.lower()
        for forbidden in (b"authorization", b"bearer", b"credential", b"api_key", b"secret"):
            self.assertNotIn(forbidden, lowered)
        self.assertNotIn("credential", ProviderRequest.__dataclass_fields__)

    def test_nonfinite_unbounded_and_malformed_values_fail(self):
        cases = ({"strength": math.nan}, {"duration_seconds": 191},
                 {"source_size": 0}, {"seed": -1}, {"mode": "automatic"},
                 {"output_format": "mp3"}, {"source_sha256": "bad"},
                 {"sample_rate": 2}, {"channels": 8}, {"expected_frames": 8})
        for changes in cases:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.request(**changes)
        request, result = self.successful_result()
        with self.assertRaises(ValueError):
            ProviderResult(PROVIDER_RESULT_SCHEMA, request.sha256, result.attempt,
                           result.response, ProviderError(request.sha256,
                           result.attempt.sha256, "server", True, 500, "failed"))
        bad = json.loads(request.canonical_bytes())
        bad["unknown"] = 1
        with self.assertRaises(ValueError):
            ProviderRequest.from_dict(bad)


if __name__ == "__main__":
    unittest.main()
