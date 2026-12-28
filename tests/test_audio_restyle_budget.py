"""Persistent budget durability, exact totals, tamper and concurrency probes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.endpoint_admission import EndpointAdmissionDecision
from aimusic.audio.restyle.stable_audio import StableAudioEndpoint
from aimusic.audio.restyle_budget import BudgetExhausted, PersistentBudgetLedger
from aimusic.audio.restyle_budget_model import BudgetLimits, BudgetSnapshot, NoChargeEvidence
from aimusic.audio.restyle_model import (
    PROVIDER_ATTEMPT_SCHEMA, PROVIDER_REQUEST_SCHEMA, PricingEstimate, ProviderAttempt, ProviderRequest,
)
from aimusic.audio.restyle_config import PROVIDER_CONTRACT
from aimusic.audio.restyle_retry import RetryPolicy, invoke_with_retries
from aimusic.audio.restyle_transport import MockAudioFixture, make_mock_transport, synthetic_wav


SOURCE = synthetic_wav()


def request(seed: int = 1, usd: float = .04) -> ProviderRequest:
    return ProviderRequest(PROVIDER_REQUEST_SCHEMA, "stable_audio_a2a", "stable-audio-2.5", PROVIDER_CONTRACT,
                           "mock", "clear lead", "a" * 64, "b" * 64,
                           hashlib.sha256(SOURCE).hexdigest(), len(SOURCE), seed, .5, .05,
                           8000, 1, 400, 4096, "wav", PricingEstimate("fixture-v1", 1, usd))


def attempt(req: ProviderRequest) -> ProviderAttempt:
    return ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, req.sha256, 1, None)


def reserve_worker(args: tuple[str, int]) -> bool:
    path, seed = args
    ledger = PersistentBudgetLedger(path, ledger_sha256="c" * 64, limits=BudgetLimits.from_usd(3, .12))
    req = request(seed)
    try:
        ledger.reserve(req, attempt(req))
        return True
    except BudgetExhausted:
        return False


class TestPersistentRestyleBudget(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.limits = BudgetLimits.from_usd(3, .12)
        self.ledger = PersistentBudgetLedger.create(self.root / "private", ledger_sha256="c" * 64,
                                                     limits=self.limits)

    def reopen(self):
        return PersistentBudgetLedger(self.ledger.path, ledger_sha256="c" * 64, limits=self.limits)

    def snapshot_files(self):
        return {path.relative_to(self.root).as_posix(): path.read_bytes()
                for path in self.root.rglob("*") if path.is_file()}

    def test_canonical_round_trip_frozen_records_and_documented_totals(self):
        for seed in (1, 2):
            req = request(seed)
            self.ledger.reserve(req, attempt(req))
        snapshot = self.reopen().snapshot()
        self.assertEqual(BudgetSnapshot.from_dict(json.loads(snapshot.canonical_bytes())), snapshot)
        self.assertEqual((snapshot.calls_used, snapshot.charged_micro_usd,
                          snapshot.calls_remaining, snapshot.micro_usd_remaining), (2, 80000, 1, 40000))
        evidence = NoChargeEvidence(attempt(request()).sha256, "d" * 64, "e" * 64)
        self.ledger.verify_no_charge(evidence, verifier=lambda proof: proof == evidence)
        updated = self.reopen().snapshot()
        self.assertEqual((updated.calls_used, updated.charged_micro_usd,
                          updated.calls_remaining, updated.micro_usd_remaining), (2, 40000, 1, 80000))
        with self.assertRaises(FrozenInstanceError):
            snapshot.limits = self.limits
        with self.assertRaises(FrozenInstanceError):
            snapshot.reservations[0].status = "failed"
        bad = snapshot.to_dict()
        bad["calls_used"] = 0
        with self.assertRaises(ValueError):
            BudgetSnapshot.from_dict(bad)
        docs = (Path(__file__).parents[1] / "docs/audio-restyle-admission-budget.md").read_text()
        self.assertIn("2 | 80000 | 1 | 40000", docs)
        self.assertIn("2 | 40000 | 1 | 80000", docs)

    def test_private_create_only_limits_and_header_identity(self):
        with self.assertRaises(FileExistsError):
            PersistentBudgetLedger.create(self.ledger.path, ledger_sha256="c" * 64, limits=self.limits)
        self.assertEqual(self.ledger.path.stat().st_mode & 0o777, 0o700)
        self.assertEqual((self.ledger.path / "00000.json").stat().st_mode & 0o777, 0o600)
        for identity, limits in (("d" * 64, self.limits), ("c" * 64, BudgetLimits.from_usd(4, .12))):
            with self.assertRaises(ValueError):
                PersistentBudgetLedger(self.ledger.path, ledger_sha256=identity, limits=limits).snapshot()

    def test_valid_uncertain_reservation_survives_recovery_and_cannot_repeat(self):
        req = request()
        self.ledger.reserve(req, attempt(req))
        recovered = self.reopen()
        self.assertEqual(recovered.snapshot().reservations[0].status, "reserved")
        self.assertEqual(recovered.snapshot().charged_micro_usd, 40000)
        with self.assertRaisesRegex(ValueError, "already reserved"):
            recovered.reserve(req, attempt(req))

    def test_callback_is_entered_only_after_fsync_and_complete_reservation(self):
        req = request()
        timeline = []
        real_fsync = os.fsync

        def fsync(fd):
            timeline.append("fsync")
            real_fsync(fd)

        class Probe(StableAudioEndpoint):
            def _invoke_http(inner, *args, **kwargs):
                snapshot = self.reopen().snapshot()
                self.assertEqual((snapshot.calls_used, snapshot.charged_micro_usd), (1, 40000))
                self.assertIn("fsync", timeline)
                timeline.append("provider")
                return super()._invoke_http(*args, **kwargs)

        with patch("aimusic.audio.restyle_budget.os.fsync", side_effect=fsync):
            result, _ = Probe(transport=make_mock_transport()).invoke(
                req, attempt(req), SOURCE, decision=EndpointAdmissionDecision(True, "admitted_12_edo", "direct_12"),
                budget=self.ledger, credential=None, allow_paid=False)
        self.assertIsNotNone(result.response)
        row = self.reopen().snapshot().reservations[0]
        self.assertEqual(row.status, "succeeded")
        self.assertEqual(row.result_sha256, result.sha256)

    def test_ambiguous_exception_and_retryable_failure_retain_full_cost(self):
        req = request()
        endpoint = StableAudioEndpoint(transport=make_mock_transport())
        with patch.object(endpoint, "_invoke_http", side_effect=OSError("ambiguous crash")):
            with self.assertRaises(OSError):
                endpoint.invoke(req, attempt(req), SOURCE,
                                decision=EndpointAdmissionDecision(True, "admitted_12_edo", "direct_12"),
                                budget=self.ledger, credential=None, allow_paid=False)
        self.assertEqual(self.reopen().snapshot().charged_micro_usd, 40000)
        req = request(2)
        outcome = invoke_with_retries(
            StableAudioEndpoint(transport=make_mock_transport(MockAudioFixture(status_code=500, payload_override=b"failure"))),
            req, SOURCE, decision=EndpointAdmissionDecision(True, "admitted_12_edo", "direct_12"),
            budget=self.ledger, credential=None, allow_paid=False, policy=RetryPolicy(2))
        self.assertEqual(len(outcome.results), 2)
        state = self.reopen().snapshot()
        self.assertEqual([row.status for row in state.reservations], ["reserved", "failed", "failed"])
        self.assertEqual((state.calls_remaining, state.micro_usd_remaining), (0, 0))
        before = self.snapshot_files()
        with self.assertRaises(BudgetExhausted):
            self.ledger.reserve(request(3), attempt(request(3)))
        self.assertEqual(before, self.snapshot_files())

    def test_no_charge_requires_verification_matching_attempt_and_unique_evidence(self):
        req = request()
        self.ledger.reserve(req, attempt(req))
        evidence = NoChargeEvidence(attempt(req).sha256, "d" * 64, "e" * 64)
        before = self.snapshot_files()
        for verifier in (lambda proof: False, lambda proof: "verified"):
            with self.assertRaisesRegex(ValueError, "independently verified"):
                self.ledger.verify_no_charge(evidence, verifier=verifier)
        self.assertEqual(before, self.snapshot_files())
        with self.assertRaises(ValueError):
            self.ledger.verify_no_charge(replace(evidence, attempt_sha256="f" * 64), verifier=lambda proof: True)
        self.ledger.verify_no_charge(evidence, verifier=lambda proof: True)
        with self.assertRaises(ValueError):
            self.ledger.verify_no_charge(evidence, verifier=lambda proof: True)
        self.assertEqual(self.ledger.snapshot().calls_used, 1)

    def test_tamper_corruption_and_partial_write_fail_without_repair(self):
        self.ledger.reserve(request(), attempt(request()))
        event = self.ledger.path / "00001.json"
        original = event.read_bytes()
        changed = json.loads(original)
        changed["reservation"]["price"]["usd"] = 0
        for payload in (b"", original[:-2], b"{}\n", json.dumps(changed).encode(), original + b" "):
            event.write_bytes(payload)
            before = self.snapshot_files()
            with self.assertRaises((ValueError, TypeError)):
                self.reopen().reserve(request(2), attempt(request(2)))
            self.assertEqual(before, self.snapshot_files())
        event.write_bytes(original)
        extra = self.ledger.path / "00003.json"
        extra.write_bytes(original)
        extra.chmod(0o600)
        with self.assertRaises(ValueError):
            self.reopen().snapshot()
        extra.unlink()
        event.unlink()
        with self.assertRaisesRegex(ValueError, "truncated"):
            self.ledger.snapshot()

    def test_symlink_hardlink_public_permissions_and_replaced_directory_fail(self):
        self.ledger.reserve(request(), attempt(request()))
        event = self.ledger.path / "00001.json"
        original = event.read_bytes()
        event.chmod(0o644)
        with self.assertRaises(ValueError):
            self.reopen().snapshot()
        event.chmod(0o600)
        outside = self.root / "outside"
        os.link(event, outside)
        with self.assertRaises(ValueError):
            self.reopen().snapshot()
        outside.unlink()
        event.unlink()
        outside.write_bytes(original)
        outside.chmod(0o600)
        event.symlink_to(outside)
        with self.assertRaises(OSError):
            self.reopen().snapshot()
        moved = self.root / "moved"
        self.ledger.path.rename(moved)
        PersistentBudgetLedger.create(self.ledger.path, ledger_sha256="c" * 64, limits=self.limits)
        with self.assertRaisesRegex(ValueError, "replaced"):
            self.ledger.snapshot()

    def test_simulated_partial_crash_blocks_recovery_without_freeing_capacity(self):
        with patch("aimusic.audio.restyle_budget.os.fsync", side_effect=OSError("power loss")):
            with self.assertRaises(OSError):
                self.ledger.reserve(request(), attempt(request()))
        # A complete durable-looking event is retained conservatively even if fsync failed.
        self.assertEqual(self.reopen().snapshot().charged_micro_usd, 40000)
        event = self.ledger.path / "00001.json"
        event.write_bytes(event.read_bytes()[:20])
        with self.assertRaises(ValueError):
            self.reopen().snapshot()

    def test_thread_and_process_reservations_never_overrun(self):
        with ThreadPoolExecutor(max_workers=8) as executor:
            admitted = list(executor.map(reserve_worker, [(str(self.ledger.path), seed) for seed in range(16)]))
        self.assertEqual(sum(admitted), 3)
        self.assertEqual(self.reopen().snapshot().charged_micro_usd, 120000)
        path = self.root / "processes"
        PersistentBudgetLedger.create(path, ledger_sha256="c" * 64, limits=self.limits)
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as executor:
            admitted = list(executor.map(reserve_worker, [(str(path), seed) for seed in range(12)]))
        self.assertEqual(sum(admitted), 3)
        state = PersistentBudgetLedger(path, ledger_sha256="c" * 64, limits=self.limits).snapshot()
        self.assertEqual((state.calls_used, state.charged_micro_usd), (3, 120000))

    def test_concurrent_duplicate_attempt_has_one_reservation(self):
        def reserve_same(_):
            ledger = self.reopen()
            try:
                ledger.reserve(request(), attempt(request()))
                return True
            except ValueError:
                return False

        with ThreadPoolExecutor(max_workers=8) as executor:
            outcomes = list(executor.map(reserve_same, range(8)))
        self.assertEqual(sum(outcomes), 1)
        self.assertEqual((self.ledger.snapshot().calls_used, self.ledger.snapshot().charged_micro_usd), (1, 40000))

    def test_success_cannot_be_refunded_and_bound_guard_cannot_underreserve(self):
        req = request()
        bound = self.ledger.for_attempt(req, attempt(req))
        for calls, usd in ((0, .04), (1, .03), (True, .04)):
            with self.assertRaises(ValueError):
                bound.record(calls=calls, usd=usd)
        self.assertEqual(self.ledger.snapshot().calls_used, 0)
        StableAudioEndpoint(transport=make_mock_transport()).invoke(
            req, attempt(req), SOURCE, decision=EndpointAdmissionDecision(True, "admitted_12_edo", "direct_12"),
            budget=self.ledger, credential=None, allow_paid=False)
        evidence = NoChargeEvidence(attempt(req).sha256, "d" * 64, "e" * 64)
        before = self.snapshot_files()
        with self.assertRaisesRegex(ValueError, "successful"):
            self.ledger.verify_no_charge(evidence, verifier=lambda proof: True)
        self.assertEqual(self.snapshot_files(), before)

    def test_call_and_usd_limits_and_fractional_micro_rounding(self):
        for calls, usd, price in ((0, 1, .01), (3, .03, .04), (3, .000001, .0000011)):
            path = self.root / f"limit-{calls}-{usd}"
            ledger = PersistentBudgetLedger.create(path, ledger_sha256="c" * 64,
                                                     limits=BudgetLimits.from_usd(calls, usd))
            req = request(usd=price)
            before = self.snapshot_files()
            with self.assertRaises(BudgetExhausted):
                ledger.reserve(req, attempt(req))
            self.assertEqual(before, self.snapshot_files())
        for value in (float("nan"), float("inf"), -1, True):
            with self.assertRaises(ValueError):
                BudgetLimits.from_usd(3, value)
