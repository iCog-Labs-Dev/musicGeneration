"""Secret-safe VCR.py replay and recording custody."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import logging
from pathlib import Path
import tempfile
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch

import httpx
import yaml

from aimusic.audio.endpoint_admission import EndpointAdmissionDecision
from aimusic.audio.restyle.stable_audio import StableAudioEndpoint
from aimusic.audio.restyle_cassette import (
    cassette_context, scan_sensitive_paths, shared_vcr, validate_cassette,
)
from aimusic.audio.restyle_model import (
    PROVIDER_ATTEMPT_SCHEMA, PROVIDER_REQUEST_SCHEMA, PricingEstimate,
    ProviderAttempt, ProviderRequest,
)
from aimusic.audio.restyle_transport import MockAudioFixture, synthetic_wav


class Budget:
    def __init__(self):
        self.calls = 0

    def record(self, *, calls=1, usd=0.0):
        self.calls += calls


class TestRestyleCassette(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = synthetic_wav()
        self.decision = EndpointAdmissionDecision(True, "admitted_12_edo", "direct_12")

    def request(self, mode):
        frames = 400 if mode == "mock" else 48000
        duration = .05 if mode == "mock" else 6.0
        return ProviderRequest(
            PROVIDER_REQUEST_SCHEMA, "stable_audio_a2a", "stable-audio-2.5",
            "stable-audio-2-a2a/2026-12-21", mode, "clear lead stem", "a" * 64,
            "b" * 64, hashlib.sha256(self.source).hexdigest(), len(self.source),
            7, .65, duration, 8000, 1, frames, 200000, "wav",
            PricingEstimate("fixture-v1", 1, .04))

    def invoke(self, endpoint, request, *, credential=None, allow_paid=False):
        attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, request.sha256, 1, None)
        return endpoint.invoke(request, attempt, self.source, decision=self.decision,
                               budget=Budget(), credential=credential,
                               allow_paid=allow_paid)

    def record_synthetic(self, cassette):
        returned = synthetic_wav(MockAudioFixture(frames=48000))

        def handler(request):
            return httpx.Response(200, content=returned,
                                  headers={"content-type": "audio/wav"}, request=request)

        live = self.request("live")
        with cassette_context(cassette, record=True, authorize_recording=True,
                              repository_root=Path(__file__).parents[1]):
            result, payload = self.invoke(
                StableAudioEndpoint(transport=httpx.MockTransport(handler)), live,
                credential="synthetic-test-credential", allow_paid=True)
        self.assertIsNotNone(result.response)
        self.assertEqual(payload, returned)

    def test_shared_replay_is_semantic_offline_and_secret_free(self):
        cassette = self.root / "external/e2e.yaml"
        self.record_synthetic(cassette)
        validate_cassette(cassette)
        raw = cassette.read_bytes().lower()
        for forbidden in (b"authorization", b"bearer", b"synthetic-test-credential"):
            self.assertNotIn(forbidden, raw)

        network = []

        def forbidden_network(request):
            network.append(request)
            raise AssertionError("network fallback")

        replay = replace(self.request("replay"))
        with cassette_context(cassette):
            result, payload = self.invoke(
                StableAudioEndpoint(transport=httpx.MockTransport(forbidden_network)), replay)
        self.assertIsNotNone(result.response)
        self.assertEqual(payload, synthetic_wav(MockAudioFixture(frames=48000)))
        self.assertEqual(network, [])

    def test_unmatched_replay_fails_without_transport_fallback(self):
        cassette = self.root / "external/e2e.yaml"
        self.record_synthetic(cassette)
        changed = replace(self.request("replay"), seed=8)
        network = []
        transport = httpx.MockTransport(lambda request: network.append(request))
        with cassette_context(cassette), self.assertRaises(Exception) as raised:
            self.invoke(StableAudioEndpoint(transport=transport), changed)
        self.assertIn("record mode", str(raised.exception).lower())
        self.assertEqual(network, [])

    def test_recording_requires_authorization_and_external_destination(self):
        repository = Path(__file__).parents[1]
        internal = repository / "tests/forbidden-live-cassette.yaml"
        with self.assertRaises(PermissionError):
            with cassette_context(self.root / "never.yaml", record=True,
                                  repository_root=repository):
                pass
        with self.assertRaisesRegex(ValueError, "external"):
            with cassette_context(internal, record=True, authorize_recording=True,
                                  repository_root=repository):
                pass
        self.assertFalse(internal.exists())
        self.assertEqual(shared_vcr().record_mode, "none")
        repository = Path(__file__).parents[1]
        for relative in ("config/audio.default.yaml", "config/audio.m3.yaml",
                         "aimusic/audio/resources/audio.default.yaml",
                         "aimusic/audio/resources/m3.yaml"):
            profile = (repository / relative).read_text(encoding="utf-8").lower()
            self.assertNotIn("record_cassette", profile)
            self.assertNotIn("record_mode", profile)

    def test_rejected_recording_never_persists_reflected_secret(self):
        cassette = self.root / "external/rejected.yaml"

        def handler(request):
            return httpx.Response(401, content=b'{"token":"reflected-secret-value"}',
                                  headers={"content-type": "application/json"},
                                  request=request)

        live = self.request("live")
        # Capture root DEBUG output: response rejection must also prevent the
        # dependency's earlier raw-body log from reaching any handler.
        with self.assertLogs(level="DEBUG") as captured:
            logging.getLogger("aimusic.audio").debug("capture sentinel")
            with self.assertRaisesRegex(ValueError, "sensitive"):
                with cassette_context(cassette, record=True, authorize_recording=True,
                                      repository_root=Path(__file__).parents[1]):
                    self.invoke(StableAudioEndpoint(transport=httpx.MockTransport(handler)),
                                live, credential="runtime-value", allow_paid=True)
        self.assertFalse(any(record.name.startswith("vcr") for record in captured.records))
        log = self.root / "rejection.log"
        log.write_text("\n".join(captured.output))
        self.assertEqual(scan_sensitive_paths((log,)), ())
        self.assertNotIn("reflected-secret-value", log.read_text())
        self.assertNotIn("runtime-value", log.read_text())
        self.assertFalse(cassette.exists())
        self.assertEqual(list(cassette.parent.glob(".restyle-cassette-*")), [])

    def test_shared_recorder_keeps_debug_bodies_out_of_logs(self):
        # Direct fixture callers receive the same log boundary as cassette_context.
        from vcr.request import Request
        from aimusic.audio.restyle_cassette import _VCR_LOGGERS

        class NeverFormat:
            def __str__(self):
                raise AssertionError("raw payload formatted")

        recorder = shared_vcr(record_mode="once")
        request = Request("POST",
                          "https://api.stability.ai/v2beta/audio/stable-audio-2/audio-to-audio",
                          b"--fixture\r\nsource\r\n--fixture--\r\n", {"accept": "audio/*"})
        for name in _VCR_LOGGERS:
            with self.subTest(logger=name), self.assertLogs(name, level="DEBUG") as captured:
                logger = logging.getLogger(name)
                logger.debug("before cassette")
                with recorder.use_cassette(self.root / "direct.yaml") as cassette:
                    logger.debug("%s", NeverFormat())
                    logger.error("%s", NeverFormat(), stack_info=True)
                    with self.assertRaisesRegex(ValueError, "sensitive"):
                        cassette.append(request, {"headers": {},
                                                  "body": {"string": b"token=synthetic-value"}})
                logger.debug("after cassette")
            self.assertEqual([record.getMessage() for record in captured.records],
                             ["before cassette", "after cassette"])

    def test_log_boundary_is_nested_exception_safe_and_context_local(self):
        logger = logging.getLogger("vcr.cassette")
        recorder = shared_vcr(record_mode="once")
        with self.assertLogs("vcr.cassette", level="DEBUG") as captured:
            with recorder.use_cassette(self.root / "outer.yaml"):
                with ThreadPoolExecutor(max_workers=1) as executor:
                    executor.submit(logger.debug, "unrelated thread").result()
                with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                    with recorder.use_cassette(self.root / "inner.yaml"):
                        logger.debug("hidden inner")
                        raise RuntimeError("fixture failure")
                logger.debug("hidden outer")
                with self.assertLogs("aimusic.audio", level="DEBUG") as application:
                    logging.getLogger("aimusic.audio").debug("application still visible")
            logger.debug("restored outside")
        self.assertEqual([record.getMessage() for record in captured.records],
                         ["unrelated thread", "restored outside"])
        self.assertEqual(len(application.records), 1)

    def test_validator_rejects_corruptions_before_replay(self):
        cassette = self.root / "external/e2e.yaml"
        self.record_synthetic(cassette)
        original = yaml.safe_load(cassette.read_bytes())
        corruptions = []
        secret_header = yaml.safe_load(cassette.read_bytes())
        secret_header["interactions"][0]["request"]["headers"]["authorization"] = ["Bearer hidden"]
        corruptions.append(secret_header)
        host = yaml.safe_load(cassette.read_bytes())
        host["interactions"][0]["request"]["uri"] = "https://evil.invalid/upload"
        corruptions.append(host)
        interaction = yaml.safe_load(cassette.read_bytes())
        interaction["interactions"][0]["extra"] = True
        corruptions.append(interaction)
        body = yaml.safe_load(cassette.read_bytes())
        body["interactions"][0]["response"]["body"] = {"string": "api_key=hidden"}
        corruptions.append(body)
        for index, document in enumerate(corruptions):
            path = self.root / f"bad-{index}.yaml"
            path.write_text(yaml.safe_dump(document), encoding="utf-8")
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate_cassette(path)
        oversized = self.root / "oversized.yaml"
        oversized.write_bytes(cassette.read_bytes())
        with patch("aimusic.audio.restyle_cassette.MAX_CASSETTE_BYTES", 1):
            with self.assertRaisesRegex(ValueError, "byte bound"):
                validate_cassette(oversized)
        self.assertEqual(original["version"], 1)

    def test_secret_scan_covers_evidence_trees_without_echoing_values(self):
        clean = self.root / "clean"
        dirty = self.root / "dirty"
        for directory in (clean, dirty):
            for name in ("cassettes", "fixtures", "diagnostics", "cache", "receipts", "logs"):
                (directory / name).mkdir(parents=True, exist_ok=True)
                (directory / name / "record.txt").write_text("bounded synthetic evidence")
        (dirty / "logs/record.txt").write_text("Authorization: Bearer hidden-value")
        (dirty / "cache/request.json").write_text('{"api_key":"hidden-value"}')
        self.assertEqual(scan_sensitive_paths((clean,)), ())
        findings = scan_sensitive_paths((dirty,))
        self.assertEqual(len(findings), 2)
        self.assertNotIn("hidden-value", "\n".join(findings))

    def test_documented_cassette_procedure_names_enforced_controls(self):
        text = (Path(__file__).parents[1] / "docs/audio-restyle.md").read_text(
            encoding="utf-8")
        for required in ("validate_cassette(cassette)",
                         "with cassette_context(cassette):",
                         "authorize_recording=True", "outside the repository",
                         "test_shared_replay_is_semantic_offline_and_secret_free",
                         "test_recording_requires_authorization_and_external_destination",
                         "49 MB", "100 MB", "128 MB", "64 interactions"):
            self.assertIn(required, text)


if __name__ == "__main__":
    unittest.main()
