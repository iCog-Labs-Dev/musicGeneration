from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import math
from pathlib import Path
import re
import unittest
from typing import Any

from aimusic.audio.scoring.fidelity_model import (
    AggregateResult,
    ArtifactResult,
    FidelityReport,
    InputRef,
    MetricResult,
    ScoringRequest,
    canonical_bytes,
    load_report,
    STATES,
)
from aimusic.audio.scoring.profile import FidelityProfile, load_fidelity_profile


SHA = "1" * 64


def metric(name: str, state: str = "passed", value: float | None = 1.0) -> MetricResult:
    return MetricResult(
        name=name,
        state=state,
        domain="monophonic" if name != "rhythm" else "onsets",
        required=True,
        value=value,
        floor=0.85 if name == "rhythm" else 0.7,
        higher_is_better=True,
        observations={"tp": 2, "fp": 0, "fn": 0},
        reason=None,
    )


class TestFidelityContracts(unittest.TestCase):
    def request(self) -> ScoringRequest:
        return ScoringRequest(
            reference=InputRef("reference.mid", SHA, 42, "midi"),
            candidates=(InputRef("lead.wav", "2" * 64, 84, "audio", role="lead"),),
            render_manifest=InputRef("render.json", "3" * 64, 21, "render_manifest"),
            profile=FidelityProfile.defaults(),
            output_names=("score.targets.json", "score.report.json"),
        )

    def report(self) -> FidelityReport:
        request = self.request()
        artifact = ArtifactResult("lead.wav", "lead", "monophonic", (
            metric("rhythm"), metric("notes"),
            MetricResult("tuning", "not_applicable", "uncontrolled", False, None,
                         15.0, False, {}, "no controlled tuning intent")))
        return FidelityReport(
            request_sha256=request.sha256,
            inputs=(request.reference, *request.candidates, request.render_manifest),
            profile=request.profile,
            targets_sha256="4" * 64,
            artifacts=(artifact,),
            aggregate=AggregateResult("passed", None, ("rhythm", "notes")),
            scorer={"name": "fidelity-v1", "version": 1},
            runtime={"numpy": "test", "python": "test"},
            limitations=("reference_fidelity_only",),
        )

    def test_required_unmeasured_is_only_valid_in_failed_diagnostics(self) -> None:
        report = self.report()
        missing = replace(report.artifacts[0].metrics[1], state="unmeasured", value=None,
                          observations={}, reason="unsupported polyphony")
        artifact = replace(report.artifacts[0], metrics=(metric("rhythm"), missing,
                                                       report.artifacts[0].metrics[2]))
        diagnostic = replace(report, artifacts=(artifact,),
                             aggregate=AggregateResult("failed", None, ("rhythm", "notes")))
        self.assertEqual(load_report(canonical_bytes(diagnostic.to_dict())), diagnostic)
        with self.assertRaises(ValueError):
            replace(diagnostic, aggregate=report.aggregate)
        with self.assertRaises(ValueError):
            replace(missing, state="not_applicable")

    def test_fidelity_v1_forbids_scalar_ranking(self) -> None:
        with self.assertRaisesRegex(ValueError, "ranking"):
            replace(self.report(), aggregate=AggregateResult("passed", 0.9, ("rhythm", "notes")))

    def test_report_identity_and_profile_relationships_fail_closed(self) -> None:
        report = self.report()
        change: dict[str, Any]
        for change in (
            {"inputs": report.inputs + (report.inputs[0],)},
            {"inputs": report.inputs[:-1]},
            {"inputs": (report.inputs[0], report.inputs[-1])},
            {"artifacts": report.artifacts * 2},
            {"artifacts": (replace(report.artifacts[0], path="other.wav"),)},
            {"artifacts": (replace(report.artifacts[0], role="bass"),)},
            {"profile": replace(report.profile, enabled=False)},
            {"profile": replace(report.profile, name="unknown")},
            {"scorer": {}}, {"runtime": {}},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(report, **change)
        for change in (
            {"floor": 0.1}, {"higher_is_better": False, "value": 0.0},
            {"required": False}, {"value": 1.1},
            {"observations": {"tp": 2, "fp": 1, "fn": 0}},
            {"observations": {"tp": True, "fp": 0, "fn": 0}},
            {"observations": {"tp": -1, "fp": 0, "fn": 0}},
            {"observations": {"tp": 2.0, "fp": 0, "fn": 0}},
            {"observations": {"tp": 2, "fp": 0}},
            {"observations": {"tp": 2, "fp": 0, "fn": 0, "precision": 0.5}},
            {"observations": {"tp": 2, "fp": 0, "fn": 0, "recall": 0.5}},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                row = replace(report.artifacts[0].metrics[0], **change)
                replace(report, artifacts=(replace(report.artifacts[0], metrics=(
                    row, *report.artifacts[0].metrics[1:])),))
        with self.assertRaises(ValueError):
            replace(report, artifacts=(replace(report.artifacts[0], metrics=(metric("rhythm"),)),))

    def test_full_request_and_target_bindings_are_verified(self) -> None:
        from tests.test_audio_scoring_tuning import targets as derived_targets
        reference = derived_targets()
        request = replace(self.request(), reference=reference.renderer_input)
        targets = reference.canonical_bytes()
        report = replace(self.report(), request_sha256=request.sha256,
                         inputs=(request.reference, *request.candidates, request.render_manifest),
                         targets_sha256=hashlib.sha256(targets).hexdigest())
        report.validate_bindings(request, targets)
        for changed in (
            replace(request, output_names=("different.targets.json", "score.report.json")),
            replace(request, candidates=(replace(request.candidates[0], size=85),)),
            replace(request, profile=replace(request.profile, weights={"rhythm": 1.0})),
        ):
            with self.subTest(request=changed), self.assertRaises(ValueError):
                report.validate_bindings(changed, targets)
        with self.assertRaises(ValueError):
            report.validate_bindings(request, targets + b" ")
        wrong_target = canonical_bytes({"schema": "aimusic.audio-fidelity-targets/1",
                                       "renderer_input": replace(request.reference, size=43).to_dict()})
        forged = replace(report, targets_sha256=hashlib.sha256(wrong_target).hexdigest())
        with self.assertRaises(ValueError):
            forged.validate_bindings(request, wrong_target)
        # Matching the request hash alone does not bind the report's input records.
        changed_inputs = tuple(replace(row, size=85) if row.kind == "audio" else row
                               for row in report.inputs)
        with self.assertRaises(ValueError):
            replace(report, inputs=changed_inputs).validate_bindings(request, targets)

    def test_request_input_kinds_are_not_interchangeable(self) -> None:
        request = self.request()
        for change in (
            {"reference": replace(request.reference, kind="audio")},
            {"render_manifest": replace(request.render_manifest, kind="midi")},
            {"candidates": (replace(request.candidates[0], kind="midi"),)},
            {"profile": replace(request.profile, enabled=False)},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(request, **change)

    def test_duplicate_json_keys_do_not_hide_contradictions(self) -> None:
        payload = canonical_bytes(self.report().to_dict())
        payload = payload.replace(b'"ranking":null', b'"ranking":0.9,"ranking":null')
        with self.assertRaises(ValueError):
            load_report(payload)

    def test_records_are_frozen_and_canonical(self) -> None:
        report = self.report()
        with self.assertRaises(FrozenInstanceError):
            report.targets_sha256 = SHA  # type: ignore[misc]
        self.assertEqual(canonical_bytes(report.to_dict()), canonical_bytes(report.to_dict()))
        self.assertNotIn(b"NaN", canonical_bytes(report.to_dict()))
        self.assertEqual(load_report(canonical_bytes(report.to_dict())), report)

    def test_nested_report_evidence_is_deeply_frozen(self) -> None:
        nested = {"counts": {"bins": [1, 2]}}
        row = MetricResult("rhythm", "passed", "onsets", True, 1.0, 0.85,
                           True, nested, None)
        nested["counts"]["bins"].append(3)
        with self.assertRaises((AttributeError, TypeError)):
            row.observations["counts"]["bins"].append(4)
        self.assertEqual(row.to_dict()["observations"], {"counts": {"bins": [1, 2]}})
        invalid_values: tuple[Any, ...] = (None, 1, [])
        for invalid in invalid_values:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                MetricResult("rhythm", "passed", "onsets", True, 1.0, 0.85,
                             True, invalid, None)

    def test_input_and_request_identity_validation(self) -> None:
        with self.assertRaises(ValueError):
            InputRef("../escape.wav", SHA, 1, "audio")
        with self.assertRaises(ValueError):
            InputRef("x.wav", "bad", 1, "audio")
        with self.assertRaises(ValueError):
            InputRef("x.wav", SHA, -1, "audio")
        request = self.request()
        self.assertEqual(len(request.sha256), 64)
        with self.assertRaises(ValueError):
            ScoringRequest(request.reference, request.candidates, request.render_manifest,
                           request.profile, ("score.report.json", "score.report.json"))

    def test_metric_states_and_finite_values_are_fail_closed(self) -> None:
        for state in ("passed", "failed", "unmeasured", "not_applicable"):
            value = (1.0 if state == "passed" else 0.0) if state in ("passed", "failed") else None
            MetricResult("rhythm", state, "onsets", state == "passed", value, 0.85, True, {},
                         None if value is not None else "unsupported")
        with self.assertRaises(ValueError):
            MetricResult("rhythm", "unknown", "onsets", True, 1.0, 0.85, True, {}, None)
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                MetricResult("rhythm", "passed", "onsets", True, value, 0.85, True, {}, None)
        with self.assertRaises(ValueError):
            MetricResult("rhythm", "passed", "onsets", True, None, 0.85, True, {}, None)
        with self.assertRaises(ValueError):
            MetricResult("rhythm", "unmeasured", "onsets", True, None, 0.85, True, {}, None)
        with self.assertRaises(ValueError):
            MetricResult("rhythm", "passed", "onsets", True, 0.2, 0.85, True, {}, None)
        with self.assertRaises(ValueError):
            MetricResult("tuning", "passed", "controlled", True, 20.0, 15.0, False, {}, None)
        with self.assertRaises(ValueError):
            MetricResult("rhythm", "failed", "onsets", True, 0.9, 0.85, True, {}, None)
        with self.assertRaises(ValueError):
            MetricResult("rhythm", "passed", "onsets", True, 0.9, None, True, {}, None)

    def test_contradictory_aggregate_is_rejected(self) -> None:
        report = self.report()
        failed_rhythm = replace(metric("rhythm", "failed", 0.2),
                                observations={"tp": 1, "fp": 4, "fn": 4})
        failed = replace(report.artifacts[0], metrics=(
            failed_rhythm, *report.artifacts[0].metrics[1:]))
        diagnostic = replace(report, artifacts=(failed,),
                             aggregate=AggregateResult("failed", None, ("rhythm", "notes")))
        self.assertEqual(load_report(canonical_bytes(diagnostic.to_dict())), diagnostic)
        with self.assertRaises(ValueError):
            FidelityReport(report.request_sha256, report.inputs, report.profile,
                           report.targets_sha256, (failed,), report.aggregate,
                           report.scorer, report.runtime, report.limitations)
        incomplete = AggregateResult("passed", None, ("rhythm",))
        with self.assertRaises(ValueError):
            FidelityReport(report.request_sha256, report.inputs, report.profile,
                           report.targets_sha256, report.artifacts, incomplete,
                           report.scorer, report.runtime, report.limitations)

    def test_json_loader_rejects_unknown_or_nonfinite_data(self) -> None:
        payload = self.report().to_dict()
        payload["unexpected"] = True
        with self.assertRaises(ValueError):
            load_report(json.dumps(payload).encode())
        raw = canonical_bytes(self.report().to_dict()).replace(b'0.85', b'NaN')
        with self.assertRaises(ValueError):
            load_report(raw)

    def test_report_profile_is_strict_evidence(self) -> None:
        for mutate in (
            lambda profile: profile.clear(),
            lambda profile: profile.update(extra=True),
            lambda profile: profile["floors"].update(extra=1.0),
            lambda profile: profile.update(enabled="false"),
            lambda profile: profile.update(enabled=False, unknown=123),
            lambda profile: profile.update(enabled=0),
            lambda profile: profile.update(max_polyphony=1.9),
        ):
            payload = self.report().to_dict()
            mutate(payload["profile"])
            with self.subTest(profile=payload["profile"]), self.assertRaises(ValueError):
                load_report(canonical_bytes(payload))
        payload = self.report().to_dict()
        payload["limitations"] = [{"mutable": []}]
        with self.assertRaises(ValueError):
            load_report(canonical_bytes(payload))
        payload["limitations"] = "not-a-list"
        with self.assertRaises(ValueError):
            load_report(canonical_bytes(payload))


class TestFidelityProfile(unittest.TestCase):
    def test_defaults_define_only_supported_metrics(self) -> None:
        profile = FidelityProfile.defaults()
        self.assertEqual(profile.name, "fidelity-v1")
        self.assertEqual(set(profile.weights), {"rhythm", "notes", "tuning"})
        self.assertEqual(profile.floors["rhythm_f"], 0.85)
        self.assertEqual(profile.floors["notes_f1"], 0.70)
        self.assertEqual(profile.floors["tuning_cents_p95"], 15.0)
        self.assertEqual(profile.domain_for("drums")["notes"], "not_applicable")
        self.assertEqual(profile.domain_for("lead", polyphony=1)["notes"], "required")
        self.assertEqual(profile.domain_for("comping", polyphony=2)["notes"], "unmeasured")

    def test_enabled_profile_rejects_unsupported_weights_and_bad_ranges(self) -> None:
        base = FidelityProfile.defaults().to_dict()
        for name in ("clap", "fad", "unknown"):
            payload = dict(base)
            payload["weights"] = {**base["weights"], name: 0.1}
            with self.subTest(name=name), self.assertRaises(ValueError):
                load_fidelity_profile(payload, enabled=True)
        for key, value in (("max_polyphony", True), ("max_polyphony", 1.9),
                           ("max_polyphony", "1"), ("enabled", "true")):
            payload = dict(base)
            payload[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                load_fidelity_profile(payload, enabled=True)
        payload = dict(base)
        payload["unexpected"] = True
        with self.assertRaises(ValueError):
            load_fidelity_profile(payload, enabled=True)
        payload = dict(base)
        payload["tolerances"] = {**base["tolerances"], "unexpected": 1.0}
        with self.assertRaises(ValueError):
            load_fidelity_profile(payload, enabled=True)
        for key, value in (("rhythm_f", 1.1), ("notes_f1", -0.1),
                           ("tuning_cents_p95", 0.0), ("onset_tolerance_sec", 0.0)):
            payload = dict(base)
            section = "floors" if key in base["floors"] else "tolerances"
            payload[section] = {**base[section], key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                load_fidelity_profile(payload, enabled=True)

    def test_disabled_legacy_profile_is_accepted_without_claiming_support(self) -> None:
        profile = load_fidelity_profile({"weights": {"clap": 0.15, "fad": 0.20}}, enabled=False)
        self.assertEqual(profile.name, "disabled-legacy")


class TestFidelityDocumentation(unittest.TestCase):
    def test_docs_distinguish_accepted_dsp_from_broader_quality_claims(self) -> None:
        root = Path(__file__).parents[1] / "docs"
        expected = {
            "audio-fidelity-scoring.md": ("deterministic rhythm/monophonic-note scorers",
                                           "not broadly certified production quality"),
            "audio-config-skeleton.md": ("rhythm/monophonic-note\nDSP",
                                          "not FluidSynth, polyphonic, aesthetic, or production"),
            "audio-stages.md": ("M2A `fidelity-v1` contracts", "CLAP/FAD"),
        }
        for name, fragments in expected.items():
            with self.subTest(document=name):
                text = (root / name).read_text(encoding="utf-8")
                for fragment in fragments:
                    self.assertIn(fragment, text)

    def test_documented_metric_state_vocabulary_matches_validator(self) -> None:
        text = (Path(__file__).parents[1] / "docs" / "audio-fidelity-scoring.md").read_text(
            encoding="utf-8")
        match = re.search(r"complete metric-state vocabulary is: ([^.]+)\.", text)
        assert match is not None
        documented = set(re.findall(r"`([^`]+)`", match.group(1)))
        self.assertEqual(documented, set(STATES))


if __name__ == "__main__":
    unittest.main()
