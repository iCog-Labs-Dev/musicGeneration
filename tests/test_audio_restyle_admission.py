"""Every source role/chunk is admitted before reservation or endpoint effects."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import mido

from aimusic.audio.chunking import BarBoundary, plan_chunks
from aimusic.audio.endpoint_admission import EndpointAdmissionPolicy
from aimusic.audio.midi_events import MidiEvents
from aimusic.audio.restyle.stable_audio import StableAudioEndpoint
from aimusic.audio.restyle_admission import (
    SourceMaterialEvidence, evaluate_restyle_admission, source_chunk_identity, source_material_from_midi,
)
from aimusic.audio.restyle_budget import PersistentBudgetLedger
from aimusic.audio.restyle_budget_model import BudgetLimits
from aimusic.audio.restyle_reconstruction import source_chunk_wav
from aimusic.audio.restyle_retry import RetryPolicy, invoke_source_with_retries
from aimusic.audio.restyle_transport import MockAudioFixture, make_mock_transport, synthetic_wav
from aimusic.audio.scoring.tuning_check import ToneWindow, TuningCheckConfig, TuningReport, TuningWindowResult
from tests.test_audio_restyle_budget import request


class TestSourceRestyleAdmission(unittest.TestCase):
    def setUp(self):
        self.full_source = synthetic_wav(MockAudioFixture(frames=800, frequency_hz=223))
        self.source = SourceMaterialEvidence("lead", hashlib.sha256(self.full_source).hexdigest(), 8000, 800, "direct_12")
        self.plan = plan_chunks((BarBoundary(0, 0, 1), BarBoundary(1, 400, 2), BarBoundary(2, 800, 1)),
                                sample_rate=8000, total_frames=800, max_chunk_frames=400,
                                overlap_bars=0, seam_on_boundary_lvl=1)
        self.chunk_wavs = tuple(source_chunk_wav(self.full_source, self.plan, index, channels=1)
                                for index in range(len(self.plan.chunks)))
        self.windows = (ToneWindow("first", 100, 350, 440), ToneWindow("second", 450, 750, 450))
        self.report = TuningReport(tuple(TuningWindowResult(w, w.expected_hz, 1) for w in self.windows),
                                   8000, TuningCheckConfig())
        self.micro = replace(self.source, tuning_requirement="channel_pitch",
                             frequency_evidence="controlled_monophonic_audio", required_windows=self.windows,
                             tuning_report=self.report, tuning_source_sha256=self.source.source_sha256)

    def req(self, source=None, plan=None, index=0):
        source = source or self.source
        plan = plan or self.plan
        payload = self.chunk_wavs[index]
        return replace(request(), chunk_sha256=source_chunk_identity(source, plan, index),
                       source_sha256=hashlib.sha256(payload).hexdigest(), source_size=len(payload))

    def evaluate(self, source=None, plan=None, index=0, enabled=True):
        source = source or self.source
        plan = plan or self.plan
        return evaluate_restyle_admission(EndpointAdmissionPolicy(enabled), source, plan, index,
                                          self.req(source, plan, index))

    def test_direct_and_controlled_admission_for_every_role_chunk_with_frozen_canonical_evidence(self):
        for role in ("drums", "bass", "comp", "lead", "pad", "fx"):
            for source in (replace(self.source, role=role), replace(self.micro, role=role)):
                for index in range(len(self.plan.chunks)):
                    with self.subTest(role=role, route=source.tuning_requirement, chunk=index):
                        decision = self.evaluate(source, index=index)
                        self.assertTrue(decision.admitted)
                        self.assertEqual(decision.request_sha256, self.req(source, index=index).sha256)
                        self.assertEqual(decision.source_evidence_sha256, source.sha256)
        restored = SourceMaterialEvidence.from_dict(json.loads(self.micro.canonical_bytes()))
        self.assertEqual(restored, self.micro)
        with self.assertRaises(FrozenInstanceError):
            restored.role = "bass"
        self.assertNotEqual(self.req(self.micro, index=0).sha256, self.req(self.micro, index=1).sha256)

    def denied_sources(self):
        report = self.report
        incomplete = replace(report, windows=report.windows[:-1])
        shifted = replace(report, windows=(replace(report.windows[0], window=replace(self.windows[0], start_sample=101)),
                                            report.windows[1]))
        failed = replace(report, windows=(replace(report.windows[0], measured_hz=460), report.windows[1]))
        low_confidence = replace(report, windows=(replace(report.windows[0], confidence=.1), report.windows[1]))
        return (
            replace(self.source, tuning_requirement="mts"),
            replace(self.source, tuning_requirement="mpe"),
            replace(self.source, tuning_requirement="sysex"),
            replace(self.source, tuning_requirement="channel_pitch", frequency_evidence="event_only"),
            replace(self.source, tuning_requirement="channel_pitch"),
            replace(self.micro, tuning_report=None, tuning_source_sha256=None),
            replace(self.micro, tuning_report=incomplete), replace(self.micro, tuning_report=shifted),
            replace(self.micro, tuning_report=failed), replace(self.micro, tuning_report=low_confidence),
            replace(self.micro, tuning_report=replace(report, controlled=False)),
            replace(self.micro, tuning_source_sha256="f" * 64),
            replace(self.micro, tuning_config=TuningCheckConfig(max_tone_cents=1)),
        )

    def test_denial_matrix_and_no_silent_floor_relaxation(self):
        for source in self.denied_sources():
            with self.subTest(source=source):
                self.assertFalse(self.evaluate(source).admitted)
        self.assertFalse(self.evaluate(self.micro, enabled=False).admitted)
        missing_chunk = replace(self.micro, required_windows=self.windows[:1],
                                tuning_report=replace(self.report, windows=self.report.windows[:1]))
        self.assertFalse(self.evaluate(missing_chunk, index=1).admitted)

    def test_midi_events_override_direct_labels(self):
        # Parse the established MidiEvents entry, not provider/user tuning labels.
        midi = mido.MidiFile(ticks_per_beat=480)
        track = mido.MidiTrack()
        midi.tracks.append(track)
        track.extend([mido.Message("pitchwheel", pitch=100, time=0),
                      mido.Message("note_on", note=60, velocity=80, time=0),
                      mido.Message("note_off", note=60, time=480)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.mid"
            midi.save(path)
            events = MidiEvents.load(path)
        evidence = source_material_from_midi(events, {"method": "direct_12", "edo": 12},
                                             role="lead", source_sha256=self.source.source_sha256,
                                             sample_rate=8000, total_frames=800)
        self.assertEqual(evidence.tuning_requirement, "channel_pitch")
        self.assertFalse(self.evaluate(evidence).admitted)

    def test_request_binding_rejects_cross_role_chunk_source_or_floor_substitution(self):
        req = self.req(self.micro)
        for source, index in ((replace(self.micro, role="bass"), 0), (self.micro, 1),
                              (replace(self.micro, source_sha256="e" * 64), 0)):
            with self.assertRaisesRegex(ValueError, "exact source chunk"):
                evaluate_restyle_admission(EndpointAdmissionPolicy(True), source, self.plan, index, req)
        with self.assertRaisesRegex(ValueError, "exact source chunk"):
            evaluate_restyle_admission(EndpointAdmissionPolicy(True), self.micro, self.plan, 0,
                                       replace(req, expected_frames=399, duration_seconds=399 / 8000))

    def test_denied_failed_plan_and_exhausted_budget_leave_all_effect_spies_and_files_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ledger = PersistentBudgetLedger.create(root / "ledger", ledger_sha256="c" * 64,
                                                     limits=BudgetLimits.from_usd(0, 0))
            effects = {name: Mock(name=name) for name in ("provider", "cache_lookup", "cache_write", "staging", "publication")}

            class Probe(StableAudioEndpoint):
                def _invoke_http(inner, *args, **kwargs):
                    for name, effect in effects.items():
                        effect()
                        (root / name).write_bytes(b"unexpected")
                    return super()._invoke_http(*args, **kwargs)

            endpoint = Probe(transport=make_mock_transport())

            def snapshot():
                return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}

            before = snapshot()
            with patch.object(ledger, "reserve", wraps=ledger.reserve) as reservation:
                for source in self.denied_sources():
                    with self.subTest(source=source), self.assertRaises(RuntimeError):
                        invoke_source_with_retries(endpoint, self.req(source), self.chunk_wavs[0],
                                                   source=source, plan=self.plan, chunk_index=0,
                                                   admission_policy=EndpointAdmissionPolicy(True), budget=ledger, full_source_wav=self.full_source,
                                                   credential=None, allow_paid=False, policy=RetryPolicy(2))
                reservation.assert_not_called()
                broken = replace(self.plan, chunks=(replace(self.plan.chunks[0], start_bar=1, end_bar=2),
                                                     self.plan.chunks[1]))
                with self.assertRaises(ValueError):
                    invoke_source_with_retries(endpoint, self.req(), self.chunk_wavs[0], source=self.source,
                                               plan=broken, chunk_index=0,
                                               admission_policy=EndpointAdmissionPolicy(True), budget=ledger, full_source_wav=self.full_source,
                                               credential=None, allow_paid=False, policy=RetryPolicy())
                reservation.assert_not_called()
                with self.assertRaisesRegex(RuntimeError, "exhausted"):
                    invoke_source_with_retries(endpoint, self.req(), self.chunk_wavs[0], source=self.source,
                                               plan=self.plan, chunk_index=0,
                                               admission_policy=EndpointAdmissionPolicy(True), budget=ledger, full_source_wav=self.full_source,
                                               credential=None, allow_paid=False, policy=RetryPolicy())
                reservation.assert_called_once()
            for effect in effects.values():
                effect.assert_not_called()
            self.assertEqual(snapshot(), before)

    def test_exact_captured_chunks_reach_provider_for_direct_and_controlled_material(self):
        for source in (self.source, self.micro):
            for index, payload in enumerate(self.chunk_wavs):
                with self.subTest(kind=source.tuning_requirement, index=index):
                    endpoint = StableAudioEndpoint(transport=make_mock_transport())
                    budget = Mock()
                    with patch.object(endpoint, "_invoke_http", wraps=endpoint._invoke_http) as provider:
                        outcome = invoke_source_with_retries(
                            endpoint, self.req(source, index=index), payload, source=source,
                            full_source_wav=self.full_source, plan=self.plan, chunk_index=index,
                            admission_policy=EndpointAdmissionPolicy(True), budget=budget,
                            credential=None, allow_paid=False, policy=RetryPolicy())
                    self.assertIsNotNone(outcome.payload)
                    self.assertEqual(provider.call_args.args[2], payload)
                    budget.record.assert_called_once()

    def test_unbound_or_invalid_chunk_bytes_fail_before_admission_or_any_effect(self):
        different = synthetic_wav(MockAudioFixture(frequency_hz=880))
        cases = {
            "substituted_audio": different,
            "wrong_chunk": self.chunk_wavs[1],
            "malformed_wav": b"not a WAV",
            "truncated_wav": self.chunk_wavs[0][:-2],
            "sample_rate": synthetic_wav(MockAudioFixture(sample_rate=16000)),
            "channels": synthetic_wav(MockAudioFixture(channels=2)),
            "short_duration": synthetic_wav(MockAudioFixture(frames=399)),
            "long_duration": synthetic_wav(MockAudioFixture(frames=401)),
            "sample_width": self.chunk_wavs[0][:34] + b"\x08\x00" + self.chunk_wavs[0][36:],
        }
        self.assertNotEqual(self.chunk_wavs[0], self.chunk_wavs[1])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ledger = PersistentBudgetLedger.create(root / "ledger", ledger_sha256="c" * 64,
                                                    limits=BudgetLimits.from_usd(10, 1))
            effects = {name: Mock(name=name) for name in
                       ("provider", "cache_lookup", "cache_write", "staging", "publication")}

            class Probe(StableAudioEndpoint):
                def _invoke_http(inner, *args, **kwargs):
                    for name, effect in effects.items():
                        effect()
                        (root / name).write_bytes(b"unexpected")
                    return super()._invoke_http(*args, **kwargs)

            endpoint = Probe(transport=make_mock_transport())
            before = {p.relative_to(root): p.read_bytes() if p.is_file() else None for p in root.rglob("*")}
            with patch.object(ledger, "reserve", wraps=ledger.reserve) as reserve, patch.object(
                    ledger, "_locked", side_effect=AssertionError("ledger opened")) as opened, patch(
                    "aimusic.audio.restyle_retry.evaluate_restyle_admission") as admission, patch.object(
                    endpoint, "invoke", wraps=endpoint.invoke) as entry:
                for source in (self.source, self.micro):
                    for name, payload in cases.items():
                        # Even an internally consistent request cannot authorize substituted bytes.
                        req = replace(self.req(source), source_sha256=hashlib.sha256(payload).hexdigest(),
                                      source_size=len(payload))
                        with self.subTest(kind=source.tuning_requirement, case=name), self.assertRaises(ValueError):
                            invoke_source_with_retries(
                                endpoint, req, payload, source=source, full_source_wav=self.full_source,
                                plan=self.plan, chunk_index=0, admission_policy=EndpointAdmissionPolicy(True),
                                budget=ledger, credential=None, allow_paid=False, policy=RetryPolicy(2))
                    with self.subTest(kind=source.tuning_requirement, case="substituted_capture"), self.assertRaisesRegex(
                            ValueError, "source capture contradicts"):
                        invoke_source_with_retries(
                            endpoint, self.req(source), self.chunk_wavs[0], source=source,
                            full_source_wav=synthetic_wav(MockAudioFixture(frames=800)), plan=self.plan,
                            chunk_index=0, admission_policy=EndpointAdmissionPolicy(True), budget=ledger,
                            credential=None, allow_paid=False, policy=RetryPolicy(2))
                admission.assert_not_called()
                entry.assert_not_called()
                reserve.assert_not_called()
                opened.assert_not_called()
            for effect in effects.values():
                effect.assert_not_called()
            self.assertEqual({p.relative_to(root): p.read_bytes() if p.is_file() else None for p in root.rglob("*")}, before)

    def test_denial_never_opens_an_uncreated_private_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ledger = PersistentBudgetLedger(root / "not-created", ledger_sha256="c" * 64,
                                             limits=BudgetLimits.from_usd(1, .04))
            source = replace(self.source, tuning_requirement="mts")
            with patch.object(ledger, "_locked", side_effect=AssertionError("ledger opened")) as opened:
                with self.assertRaisesRegex(RuntimeError, "mts_renderer_uncertified"):
                    invoke_source_with_retries(StableAudioEndpoint(transport=make_mock_transport()),
                                               self.req(source), self.chunk_wavs[0], source=source, plan=self.plan,
                                               chunk_index=0, admission_policy=EndpointAdmissionPolicy(True),
                                               budget=ledger, full_source_wav=self.full_source, credential=None, allow_paid=False, policy=RetryPolicy())
                opened.assert_not_called()
            self.assertEqual(list(root.iterdir()), [])

    def test_order_is_admission_then_durable_reservation_then_callback(self):
        trace = []
        with tempfile.TemporaryDirectory() as tmp:
            ledger = PersistentBudgetLedger.create(Path(tmp).resolve() / "ledger", ledger_sha256="c" * 64,
                                                     limits=BudgetLimits.from_usd(1, .04))
            original = ledger.reserve

            def reserve(*args):
                trace.append("reservation")
                original(*args)

            def evaluate(*args):
                trace.append("admission")
                return evaluate_restyle_admission(*args)

            class Probe(StableAudioEndpoint):
                def _invoke_http(inner, *args, **kwargs):
                    self.assertEqual(ledger.snapshot().calls_used, 1)
                    trace.append("callback")
                    return super()._invoke_http(*args, **kwargs)

            with patch.object(ledger, "reserve", side_effect=reserve), patch(
                    "aimusic.audio.restyle_retry.evaluate_restyle_admission", side_effect=evaluate):
                outcome = invoke_source_with_retries(Probe(transport=make_mock_transport()), self.req(), self.chunk_wavs[0],
                                                     source=self.source, plan=self.plan, chunk_index=0,
                                                     admission_policy=EndpointAdmissionPolicy(), budget=ledger, full_source_wav=self.full_source,
                                                     credential=None, allow_paid=False, policy=RetryPolicy())
            self.assertIsNotNone(outcome.payload)
        self.assertEqual(trace, ["admission", "reservation", "callback"])
