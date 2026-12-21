"""Offline HTTP contract tests for the guarded Stable Audio adapter."""
from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import unittest

import httpx

from aimusic.audio.endpoint_admission import EndpointAdmissionDecision
from aimusic.audio.restyle.stable_audio import STABILITY_A2A_URL, StableAudioEndpoint
from aimusic.audio.restyle_model import (
    PROVIDER_ATTEMPT_SCHEMA, PROVIDER_REQUEST_SCHEMA, PricingEstimate,
    ProviderAttempt, ProviderRequest,
)
from aimusic.audio.restyle_transport import (
    MockAudioFixture, make_mock_transport, synthetic_wav,
)
from aimusic.audio.restyle_retry import RetryPolicy, invoke_with_retries


class Budget:
    def __init__(self, maximum=100):
        self.calls = 0
        self.usd = 0.0
        self.maximum = maximum

    def record(self, *, calls=1, usd=0.0):
        if self.calls + calls > self.maximum:
            raise RuntimeError("budget exceeded")
        self.calls += calls
        self.usd += usd


class TestStableAudioProvider(unittest.TestCase):
    def setUp(self):
        self.source = synthetic_wav()
        self.decision = EndpointAdmissionDecision(True, "admitted_12_edo", "direct_12")

    def request(self, **changes):
        values = dict(
            schema=PROVIDER_REQUEST_SCHEMA, endpoint="stable_audio_a2a",
            model="stable-audio-2.5", contract_version="stable-audio-2-a2a/2026-12-21",
            mode="mock", prompt="clear lead stem in seven eight",
            prompt_sha256="a" * 64, chunk_sha256="b" * 64,
            source_sha256=hashlib.sha256(self.source).hexdigest(),
            source_size=len(self.source), seed=7, strength=.65,
            duration_seconds=.05, sample_rate=8000, channels=1,
            expected_frames=400, max_response_size=4096, output_format="wav",
            price=PricingEstimate("fixture-v1", 1, .04))
        values.update(changes)
        return ProviderRequest(**values)

    def invoke(self, endpoint, request=None, *, credential=None, allow_paid=False):
        request = request or self.request()
        attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, request.sha256, 1, None)
        budget = Budget()
        result, payload = endpoint.invoke(
            request, attempt, self.source, decision=self.decision, budget=budget,
            credential=credential, allow_paid=allow_paid)
        return result, payload, budget

    def test_explicit_mock_transport_is_deterministic_and_bound(self):
        endpoint = StableAudioEndpoint(transport=make_mock_transport(), clock=iter((1, 1.01)).__next__)
        first, payload, budget = self.invoke(endpoint)
        self.assertIsNotNone(first.response)
        self.assertIsNone(first.error)
        self.assertEqual(payload, synthetic_wav())
        self.assertEqual((budget.calls, budget.usd), (1, .04))
        endpoint = StableAudioEndpoint(transport=make_mock_transport(), clock=iter((2, 2.01)).__next__)
        second, second_payload, _ = self.invoke(endpoint)
        self.assertEqual(second_payload, payload)
        self.assertEqual(second.response.sha256, first.response.sha256)  # type: ignore[union-attr]

    def test_mock_mode_never_falls_back_to_credentials_or_network(self):
        request = self.request()
        endpoint = StableAudioEndpoint()
        attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, request.sha256, 1, None)
        budget = Budget()
        with self.assertRaisesRegex(RuntimeError, "offline transport"):
            endpoint.invoke(request, attempt, self.source, decision=self.decision,
                            budget=budget, credential=None, allow_paid=False)
        self.assertEqual(budget.calls, 0)
        endpoint = StableAudioEndpoint(transport=make_mock_transport())
        with self.assertRaisesRegex(ValueError, "forbid"):
            endpoint.invoke(request, attempt, self.source, decision=self.decision,
                            budget=budget, credential="sk-should-not-be-used", allow_paid=False)
        self.assertEqual(budget.calls, 0)

    def test_source_and_attempt_binding_precede_budget(self):
        request = self.request()
        endpoint = StableAudioEndpoint(transport=make_mock_transport())
        budget = Budget()
        wrong = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, "f" * 64, 1, None)
        with self.assertRaisesRegex(ValueError, "attempt"):
            endpoint.invoke(request, wrong, self.source, decision=self.decision,
                            budget=budget, credential=None, allow_paid=False)
        attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, request.sha256, 1, None)
        with self.assertRaisesRegex(ValueError, "source WAV"):
            endpoint.invoke(request, attempt, self.source + b"x", decision=self.decision,
                            budget=budget, credential=None, allow_paid=False)
        self.assertEqual(budget.calls, 0)

    def test_mock_response_corruption_matrix_fails(self):
        cases = (
            (MockAudioFixture(payload_override=b"not a wav"), {}, "size outside"),
            (MockAudioFixture(amplitude=0), {}, "silent"),
            (MockAudioFixture(), {"max_response_size": 60}, "byte bound"),
            (MockAudioFixture(frames=100), {}, "duration"),
            (MockAudioFixture(channels=2), {}, "channels"),
            (MockAudioFixture(sample_rate=16000), {}, "sample rate"),
            (MockAudioFixture(content_type="text/plain"), {}, "direct WAV"),
        )
        for fixture, changes, message in cases:
            result, payload, _ = self.invoke(
                StableAudioEndpoint(transport=make_mock_transport(fixture)),
                self.request(**changes))
            with self.subTest(message=message):
                self.assertIsNone(payload)
                self.assertEqual(result.error.kind, "invalid_response")  # type: ignore[union-attr]
                self.assertFalse(result.error.retryable)  # type: ignore[union-attr]

    def test_live_multipart_contract_and_authorization(self):
        observed = {}

        response_wav = synthetic_wav(MockAudioFixture(frames=48000))

        def handler(request):
            request.read()
            observed.update(url=str(request.url), method=request.method,
                            authorization=request.headers.get("authorization"),
                            accept=request.headers.get("accept"), body=request.content,
                            content_type=request.headers.get("content-type"))
            return httpx.Response(200, content=response_wav,
                                  headers={"content-type": "audio/wav"}, request=request)

        request = replace(self.request(), mode="live", duration_seconds=6.0,
                          expected_frames=48000, max_response_size=100000)
        result, payload, budget = self.invoke(
            StableAudioEndpoint(transport=httpx.MockTransport(handler),
                                clock=iter((1, 1.005)).__next__),
            request, credential="test-key", allow_paid=True)
        self.assertIsNotNone(result.response)
        self.assertIsNotNone(payload)
        self.assertEqual(observed["url"], STABILITY_A2A_URL)
        self.assertEqual(observed["method"], "POST")
        self.assertEqual(observed["authorization"], "Bearer test-key")
        self.assertEqual(observed["accept"], "audio/*")
        self.assertIn("multipart/form-data", observed["content_type"])
        for value in (b'name="prompt"', b'name="audio"', b'name="model"',
                      b'name="duration"', b'name="seed"', b'name="strength"',
                      b'name="output_format"', b"stable-audio-2.5", b"source.wav"):
            self.assertIn(value, observed["body"])
        self.assertEqual(budget.calls, 1)

    def test_documented_statuses_are_classified_without_success(self):
        cases = ((400, b"invalid", "invalid_request", False),
                 (400, b"content filter moderation", "moderation", False),
                 (401, b"auth", "authentication", False),
                 (402, b"credits", "insufficient_credits", False),
                 (413, b"large", "payload_too_large", False),
                 (422, b"unprocessable", "unprocessable_input", False),
                 (429, b"rate", "rate_limit", True),
                 (500, b"server", "server", True))
        for status, body, kind, retryable in cases:
            fixture = MockAudioFixture(status_code=status, payload_override=body,
                                       content_type="application/json")
            result, payload, _ = self.invoke(
                StableAudioEndpoint(transport=make_mock_transport(fixture)))
            with self.subTest(status=status, body=body):
                self.assertIsNone(payload)
                self.assertIsNone(result.response)
                self.assertEqual(result.error.kind, kind)  # type: ignore[union-attr]
                self.assertEqual(result.error.retryable, retryable)  # type: ignore[union-attr]

    def test_live_prerequisites_fail_before_budget_and_http(self):
        called = []
        transport = httpx.MockTransport(lambda request: called.append(request))
        endpoint = StableAudioEndpoint(transport=transport)
        request = replace(self.request(), mode="live", duration_seconds=6.0,
                          expected_frames=48000)
        attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, request.sha256, 1, None)
        for credential, allow in ((None, True), ("test", False)):
            budget = Budget()
            with self.subTest(credential=credential, allow=allow), self.assertRaises(PermissionError):
                endpoint.invoke(request, attempt, self.source, decision=self.decision,
                                budget=budget, credential=credential, allow_paid=allow)
            self.assertEqual(budget.calls, 0)
        self.assertEqual(called, [])

    def test_replay_requires_offline_transport_and_never_falls_through(self):
        request = replace(self.request(), mode="replay", duration_seconds=6.0,
                          expected_frames=48000)
        attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, request.sha256, 1, None)
        budget = Budget()
        with self.assertRaisesRegex(RuntimeError, "offline transport"):
            StableAudioEndpoint().invoke(
                request, attempt, self.source, decision=self.decision, budget=budget,
                credential=None, allow_paid=False)
        self.assertEqual(budget.calls, 0)

        with self.assertRaisesRegex(RuntimeError, "cassette context"):
            self.invoke(StableAudioEndpoint(transport=httpx.MockTransport(
                lambda req: (_ for _ in ()).throw(AssertionError("network")))), request)

    def test_retry_scheduler_links_attempts_and_retries_only_transient_errors(self):
        calls = []

        def handler(request):
            calls.append(request)
            if len(calls) < 3:
                return httpx.Response(500, content=b"temporary",
                                      headers={"content-type": "application/json"},
                                      request=request)
            return httpx.Response(200, content=synthetic_wav(),
                                  headers={"content-type": "audio/wav"}, request=request)

        request = self.request()
        outcome = invoke_with_retries(
            StableAudioEndpoint(transport=httpx.MockTransport(handler)), request,
            self.source, decision=self.decision, budget=Budget(), credential=None,
            allow_paid=False, policy=RetryPolicy(max_attempts=3))
        self.assertEqual(len(outcome.results), 3)
        self.assertIsNotNone(outcome.payload)
        attempts = [result.attempt for result in outcome.results]
        self.assertEqual([attempt.number for attempt in attempts], [1, 2, 3])
        self.assertIsNone(attempts[0].retry_of_sha256)
        self.assertEqual(attempts[1].retry_of_sha256, attempts[0].sha256)
        self.assertEqual(attempts[2].retry_of_sha256, attempts[1].sha256)
        self.assertEqual(len({attempt.sha256 for attempt in attempts}), 3)

        permanent = invoke_with_retries(
            StableAudioEndpoint(transport=make_mock_transport(MockAudioFixture(
                status_code=401, payload_override=b"auth"))), request, self.source,
            decision=self.decision, budget=Budget(), credential=None,
            allow_paid=False, policy=RetryPolicy(max_attempts=3))
        self.assertEqual(len(permanent.results), 1)
        self.assertEqual(permanent.results[0].error.kind, "authentication")  # type: ignore[union-attr]

    def test_retry_scheduler_stops_at_policy_and_budget_bounds(self):
        request = self.request()
        endpoint = StableAudioEndpoint(transport=make_mock_transport(MockAudioFixture(
            status_code=429, payload_override=b"rate")))
        outcome = invoke_with_retries(
            endpoint, request, self.source, decision=self.decision, budget=Budget(),
            credential=None, allow_paid=False, policy=RetryPolicy(max_attempts=2))
        self.assertEqual(len(outcome.results), 2)
        self.assertIsNone(outcome.payload)
        with self.assertRaisesRegex(RuntimeError, "budget"):
            invoke_with_retries(
                endpoint, request, self.source, decision=self.decision,
                budget=Budget(maximum=1), credential=None, allow_paid=False,
                policy=RetryPolicy(max_attempts=2))
        with self.assertRaises(ValueError):
            RetryPolicy(max_attempts=2, retryable_kinds=("authentication",))

    def test_retry_scheduler_applies_exact_configured_delays(self):
        request = self.request()
        endpoint = StableAudioEndpoint(transport=make_mock_transport(MockAudioFixture(
            status_code=500, payload_override=b"server")))
        observed = []
        outcome = invoke_with_retries(
            endpoint, request, self.source, decision=self.decision, budget=Budget(),
            credential=None, allow_paid=False,
            policy=RetryPolicy(max_attempts=3, delays_sec=(.25, .5)),
            wait=observed.append)
        self.assertEqual(len(outcome.results), 3)
        self.assertEqual(observed, [.25, .5])

    def test_provider_documentation_contains_no_key_or_generated_media(self):
        text = (Path(__file__).parents[1] / "docs/audio-restyle.md").read_text(
            encoding="utf-8")
        lowered = text.lower()
        self.assertNotIn("sk-", lowered)
        self.assertNotIn("api key =", lowered)
        self.assertIn("stable-audio-2-a2a/2026-12-21", text)
        self.assertIn("does **not** establish", text)


if __name__ == "__main__":
    unittest.main()
