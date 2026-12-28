"""Fail-closed policy before optional MIDI-to-audio endpoint effects."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from aimusic.audio.demo_sources import build_source
from aimusic.audio.orchestrator import BudgetGuard
from aimusic.audio.scoring.tuning_check import (
    ToneWindow,
    TuningCheckConfig,
    TuningReport,
    TuningWindowResult,
)


def controlled_report(*, flattened: bool = False, partial: bool = False,
                      confidence: float = 1.0) -> TuningReport:
    """Use the canonical reference-19 intent; never infer targets from output."""
    _, intent = build_source("reference-19")
    windows = tuple(ToneWindow(**row) for row in intent["windows"])
    if partial:
        windows = windows[:-1]
    rows = []
    for window in windows:
        assert window.expected_hz is not None
        measured = window.expected_hz
        if flattened:
            measured = 440 * 2 ** (round(12 * __import__("math").log2(measured / 440)) / 12)
        rows.append(TuningWindowResult(window, measured, confidence))
    return TuningReport(tuple(rows), intent["sample_rate"], TuningCheckConfig(), controlled=True)


def material_for(report: TuningReport):
    from aimusic.audio.endpoint_admission import EndpointMaterial

    return EndpointMaterial(
        "controlled_microtonal",
        tuple(row.window for row in report.windows),
        report.sample_rate,
    )


class TestEndpointAdmissionPolicy(unittest.TestCase):
    def imports(self):
        from aimusic.audio.endpoint_admission import (
            EndpointAdmissionPolicy,
            EndpointMaterial,
            evaluate_endpoint_admission,
        )
        return EndpointAdmissionPolicy, EndpointMaterial, evaluate_endpoint_admission

    def test_policy_inputs_and_decisions_are_frozen_with_stable_reason_codes(self) -> None:
        Policy, Material, evaluate = self.imports()
        policy = Policy(allow_microtonal_diffusion=False)
        material = Material("direct_12")
        decision = evaluate(policy, material)
        self.assertTrue(decision.admitted)
        self.assertEqual(decision.reason, "admitted_12_edo")
        for value, field in ((policy, "allow_microtonal_diffusion"), (material, "kind"),
                             (decision, "admitted")):
            with self.subTest(value=value), self.assertRaises(FrozenInstanceError):
                setattr(value, field, None)

    def test_unmeasured_and_uncertified_material_is_denied_exhaustively(self) -> None:
        Policy, Material, evaluate = self.imports()
        expected = {
            "mts": "mts_renderer_uncertified",
            "mpe": "mpe_frequency_unmeasured",
            "event_only": "event_only_frequency_unmeasured",
            "unmeasured": "tuning_evidence_unmeasured",
        }
        for kind, reason in expected.items():
            with self.subTest(kind=kind):
                decision = evaluate(Policy(True), Material(kind))
                self.assertFalse(decision.admitted)
                self.assertEqual(decision.reason, reason)

    def test_material_contract_rejects_unknown_or_contradictory_inputs(self) -> None:
        _, Material, _ = self.imports()
        tone = ToneWindow("tone", 0, 100, 440)
        cases = (
            ("unknown", (), None),
            ("direct_12", (tone,), None),
            ("controlled_microtonal", (), 48000),
            ("controlled_microtonal", (tone,), None),
            ("controlled_microtonal", (tone, tone), 48000),
        )
        for kind, windows, sample_rate in cases:
            with self.subTest(kind=kind, windows=windows), self.assertRaises(ValueError):
                Material(kind, required_windows=windows, sample_rate=sample_rate)

    def test_microtonal_diffusion_defaults_to_denied_but_not_for_12_edo(self) -> None:
        Policy, Material, evaluate = self.imports()
        for value in (None, False):
            with self.subTest(value=value):
                policy = Policy.from_config({"edo": {}} if value is None else {
                    "edo": {"allow_microtonal_diffusion": value},
                })
                report = controlled_report()
                decision = evaluate(policy, material_for(report), report)
                self.assertFalse(decision.admitted)
                self.assertEqual(decision.reason, "microtonal_diffusion_disabled")
                self.assertTrue(evaluate(policy, Material("direct_12")).admitted)

    def test_policy_rejects_non_boolean_effective_configuration(self) -> None:
        Policy, _, _ = self.imports()
        values: tuple[object, ...] = (0, 1, "true", [], {})
        for value in values:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "boolean"):
                Policy.from_config({"edo": {"allow_microtonal_diffusion": value}})

    def test_complete_passing_reference_19_evidence_is_admitted(self) -> None:
        Policy, Material, evaluate = self.imports()
        report = controlled_report()
        decision = evaluate(Policy(True), material_for(report), report)
        self.assertTrue(decision.admitted)
        self.assertEqual(decision.reason, "admitted_controlled_microtonal")
        self.assertEqual(decision.evidence_kind, "controlled_monophonic_audio")

    def test_missing_partial_low_confidence_out_of_range_and_failed_evidence_deny(self) -> None:
        Policy, Material, evaluate = self.imports()
        passing = controlled_report()
        outside = TuningReport((TuningWindowResult(
            ToneWindow("outside", 0, 8000, 3600), 3600, 1.0,
        ),), 8000, TuningCheckConfig(max_hz=3500), controlled=True)
        cases = (
            (material_for(passing), None, "tuning_evidence_missing"),
            (material_for(passing), controlled_report(partial=True), "tuning_evidence_incomplete"),
            (material_for(passing), controlled_report(confidence=0.5), "tuning_evidence_failed"),
            (material_for(outside), outside, "tuning_evidence_failed"),
            (material_for(passing), controlled_report(flattened=True), "tuning_evidence_failed"),
        )
        for material, report, reason in cases:
            with self.subTest(reason=reason):
                decision = evaluate(Policy(True), material, report)
                self.assertFalse(decision.admitted)
                self.assertEqual(decision.reason, reason)

    def test_rewritten_target_intent_cannot_pass_by_reusing_names(self) -> None:
        Policy, _, evaluate = self.imports()
        original = controlled_report()
        rewritten_rows = []
        for row in original.windows:
            expected = row.window.expected_hz
            assert expected is not None
            flattened = 440 * 2 ** (round(12 * __import__("math").log2(expected / 440)) / 12)
            rewritten = ToneWindow(
                row.window.name, row.window.start_sample, row.window.stop_sample, flattened,
            )
            rewritten_rows.append(TuningWindowResult(rewritten, flattened, 1.0))
        rewritten_report = TuningReport(
            tuple(rewritten_rows), original.sample_rate, original.config, controlled=True,
        )
        decision = evaluate(Policy(True), material_for(original), rewritten_report)
        self.assertFalse(decision.admitted)
        self.assertEqual(decision.reason, "tuning_evidence_incomplete")

    def test_nonfinite_forged_evidence_fails_closed(self) -> None:
        Policy, Material, evaluate = self.imports()
        good = controlled_report()
        row = object.__new__(TuningWindowResult)
        object.__setattr__(row, "window", good.windows[0].window)
        object.__setattr__(row, "measured_hz", float("nan"))
        object.__setattr__(row, "confidence", 1.0)
        object.__setattr__(row, "exclusion", None)
        report = object.__new__(TuningReport)
        object.__setattr__(report, "windows", (row,))
        object.__setattr__(report, "sample_rate", good.sample_rate)
        object.__setattr__(report, "config", good.config)
        object.__setattr__(report, "controlled", True)
        decision = evaluate(
            Policy(True), Material(
                "controlled_microtonal", (row.window,), good.sample_rate,
            ), report,
        )
        self.assertFalse(decision.admitted)
        self.assertEqual(decision.reason, "tuning_evidence_failed")

    def test_uncontrolled_report_cannot_satisfy_controlled_admission(self) -> None:
        Policy, Material, evaluate = self.imports()
        good = controlled_report()
        uncontrolled = TuningReport(good.windows, good.sample_rate, good.config, controlled=False)
        decision = evaluate(Policy(True), material_for(good), uncontrolled)
        self.assertFalse(decision.admitted)
        self.assertEqual(decision.reason, "tuning_evidence_unmeasured")

    def test_multitrack_19_event_evidence_remains_unmeasured(self) -> None:
        Policy, Material, evaluate = self.imports()
        _, intent = build_source("multitrack-19")
        self.assertEqual(intent["audio_pitch_accuracy"], "unmeasured")
        decision = evaluate(Policy(True), Material("event_only"))
        self.assertFalse(decision.admitted)
        self.assertEqual(decision.reason, "event_only_frequency_unmeasured")


class TestGuardedEndpointInvocation(unittest.TestCase):
    def test_denial_precedes_every_effect_and_budget_mutation(self) -> None:
        from aimusic.audio.endpoint_admission import (
            EndpointAdmissionPolicy,
            EndpointMaterial,
            evaluate_endpoint_admission,
            invoke_guarded_endpoint,
        )

        calls: list[str] = []
        budget = BudgetGuard(max_endpoint_calls=1, max_usd_estimate=1)
        denied = evaluate_endpoint_admission(
            EndpointAdmissionPolicy(False), EndpointMaterial(
                "controlled_microtonal", (ToneWindow("tone", 0, 100, 440),), 48000,
            ), None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def endpoint() -> str:
                calls.append("endpoint")
                (root / "cache").mkdir()
                (root / "staging").mkdir()
                (root / "published").write_text("unexpected")
                return "result"

            with self.assertRaisesRegex(RuntimeError, "microtonal_diffusion_disabled"):
                invoke_guarded_endpoint(denied, budget=budget, endpoint=endpoint, calls=1, usd=0.5)
            self.assertEqual(calls, [])
            self.assertEqual((budget.calls_used, budget.usd_used), (0, 0.0))
            self.assertEqual(list(root.iterdir()), [])

    def test_admission_records_budget_before_local_callback(self) -> None:
        from aimusic.audio.endpoint_admission import (
            EndpointAdmissionPolicy,
            EndpointMaterial,
            evaluate_endpoint_admission,
            invoke_guarded_endpoint,
        )

        budget = BudgetGuard(max_endpoint_calls=1, max_usd_estimate=1)
        decision = evaluate_endpoint_admission(EndpointAdmissionPolicy(False), EndpointMaterial("direct_12"))
        seen = []

        def endpoint() -> str:
            seen.append((budget.calls_used, budget.usd_used))
            return "local-result"

        self.assertEqual(invoke_guarded_endpoint(
            decision, budget=budget, endpoint=endpoint, calls=1, usd=0.25,
        ), "local-result")
        self.assertEqual(seen, [(1, 0.25)])


if __name__ == "__main__":
    unittest.main()
