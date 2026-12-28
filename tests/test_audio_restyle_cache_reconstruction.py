"""Independent cache custody golden cases, including declared native conversion."""
from __future__ import annotations

from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from aimusic.audio.restyle_cache import endpoint_entry
from aimusic.audio.restyle_cache_reconstruction import validate_reconstruction, wave_evidence
from aimusic.audio.restyle_model import PROVIDER_ATTEMPT_SCHEMA, PROVIDER_RESULT_SCHEMA, ProviderAttempt, ProviderResult, canonical_bytes
from aimusic.audio.restyle_reconstruction import reconstruct_chunks, source_chunk_wav
from tests.test_audio_restyle_reconstruction import (
    make_plan, native_float_source, reconstruction_fixture, returned_chunk,
)


def endpoints_for(source, plan, returned, tolerance):
    result = []
    for item in returned:
        attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, item.request.sha256, 1, None)
        provider_result = ProviderResult(PROVIDER_RESULT_SCHEMA, item.request.sha256, attempt, item.response, None)
        entry = endpoint_entry(item.request, provider_result,
                               source_chunk_wav(source, plan, item.index, channels=2), item.payload,
                               adapter_sha256="a" * 64, runtime_sha256="b" * 64,
                               mode_evidence_sha256="c" * 64, tolerance_frames=tolerance)
        result.append(dict(entry.payloads))
    return result


class IndependentReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.source, self.plan, self.returned = reconstruction_fixture()
        self.result = reconstruct_chunks(self.source, self.plan, self.returned, channels=2, tolerance_frames=2)
        self.endpoints = endpoints_for(self.source, self.plan, self.returned, 2)

    def validate(self, *, record=None, output=None, plan=None, endpoints=None):
        return validate_reconstruction(plan or self.plan.canonical_bytes(), record or self.result.record.canonical_bytes(),
                                       self.source, output or self.result.payload, endpoints or self.endpoints)

    def test_multichunk_trim_join_golden_crosscheck_without_producer(self):
        with patch("aimusic.audio.restyle_reconstruction.reconstruct_chunks", side_effect=AssertionError("producer")), \
                patch("aimusic.audio.restyle_reconstruction._crossfade", side_effect=AssertionError("producer")), \
                patch("aimusic.audio.chunking.plan_chunks", side_effect=AssertionError("producer")):
            self.assertEqual(self.validate(), self.plan.to_dict())
        self.assertEqual([join.kind for join in self.result.record.joins], ["equal_power", "equal_power"])
        self.assertTrue(all(chunk.trims for chunk in self.result.record.chunks))

    def test_every_trim_join_coverage_and_clipping_operation_is_checked(self):
        mutations = (
            lambda d: d["chunks"][0]["trims"].clear(),
            lambda d: d["chunks"][0]["trims"][0].update(reason="padding"),
            lambda d: d["chunks"][1].update(core_start_frame=15),
            lambda d: d["chunks"][1].update(source_pcm_sha256="0" * 64),
            lambda d: d["chunks"][1].update(input_frames=1000),
            lambda d: d["chunks"][1].update(attempt_sha256="0" * 64),
            lambda d: d["chunks"][1].update(transformed=False),
            lambda d: d["chunks"].pop(),
            lambda d: d["joins"][0].update(start_frame=17),
            lambda d: d["joins"][0].update(end_frame=31),
            lambda d: d["joins"][0].update(clipped_samples=1),
            lambda d: d["joins"][0].update(kind="hard_boundary"),
            lambda d: d["joins"].reverse(),
            lambda d: d.update(tolerance_frames=3),
        )
        for mutation in mutations:
            raw = json.loads(self.result.record.canonical_bytes())
            mutation(raw)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.validate(record=canonical_bytes(raw))

    def test_output_substitution_rebound_to_new_digest_still_fails_exact_join(self):
        altered = self.result.payload[:-2] + b"\x33\x00"
        raw = json.loads(self.result.record.canonical_bytes())
        raw["output"], _ = wave_evidence(altered, {"sample_rate": 8000, "channels": 2,
                                                 "expected_frames": 96, "max_response_size": 4096})
        with self.assertRaisesRegex(ValueError, "final output"):
            self.validate(record=canonical_bytes(raw), output=altered)

    def test_drifted_join_producer_cannot_certify_its_own_corrupted_record(self):
        with patch("aimusic.audio.restyle_reconstruction._crossfade", side_effect=lambda a, b, c: (a, 0)):
            drifted = reconstruct_chunks(self.source, self.plan, self.returned, channels=2, tolerance_frames=2)
        with self.assertRaises(ValueError):
            self.validate(record=drifted.record.canonical_bytes(), output=drifted.payload)

    def test_endpoint_reordering_and_structural_plan_substitution_fail(self):
        with self.assertRaises(ValueError):
            self.validate(endpoints=self.endpoints[::-1])
        for mutation in (lambda d: d["boundaries"][1].update(frame=17),
                         lambda d: d["chunks"][1].update(core_start_frame=17),
                         lambda d: d["chunks"].reverse(),
                         lambda d: d["boundaries"][1].update(boundary_lvl=1)):
            raw = self.plan.to_dict()
            mutation(raw)
            with self.assertRaises(ValueError):
                self.validate(plan=canonical_bytes(raw))

    def test_saturation_counts_and_single_container_retention(self):
        items = tuple(returned_chunk(self.source, self.plan, i,
                      [32767, -32768] * (c.source_end_frame - c.source_start_frame))
                      for i, c in enumerate(self.plan.chunks))
        result = reconstruct_chunks(self.source, self.plan, items, channels=2)
        validate_reconstruction(self.plan.canonical_bytes(), result.record.canonical_bytes(), self.source,
                                result.payload, endpoints_for(self.source, self.plan, items, 0))
        self.assertEqual([row.clipped_samples for row in result.record.joins], [28, 28])
        plan = make_plan(single=True)
        item = returned_chunk(self.source, plan, 0, [300, -700] * 96)
        result = reconstruct_chunks(self.source, plan, [item], channels=2)
        validate_reconstruction(plan.canonical_bytes(), result.record.canonical_bytes(), self.source,
                                result.payload, endpoints_for(self.source, plan, [item], 0))
        self.assertEqual(result.payload, item.payload)

    def test_native_float_source_conversion_is_explicit_exact_and_independent(self):
        source, _ = native_float_source()
        plan = make_plan(single=True)
        item = returned_chunk(source, plan, 0, [300, -700] * 96)
        result = reconstruct_chunks(source, plan, [item], channels=2)
        endpoints = endpoints_for(source, plan, [item], 0)
        with patch("aimusic.audio.restyle_source.float32_to_pcm16", side_effect=AssertionError("producer")):
            validate_reconstruction(plan.canonical_bytes(), result.record.canonical_bytes(), source, result.payload, endpoints)
        self.assertEqual(result.record.source.sample_width, 4)
        for mutation in (lambda d: d.pop("source_conversions"),
                         lambda d: d["source_conversions"][0].update(policy="undeclared"),
                         lambda d: d["source_conversions"][0].update(request_pcm_sha256="0" * 64),
                         lambda d: d["source_conversions"][0].update(clipped_samples=1)):
            raw = result.record.to_dict()
            mutation(raw)
            with self.assertRaises(ValueError):
                validate_reconstruction(plan.canonical_bytes(), canonical_bytes(raw), source, result.payload, endpoints)
        # No silent downmix or resampling can be hidden by the native container.
        with self.assertRaises(ValueError):
            validate_reconstruction(plan.canonical_bytes(), replace(result.record, channel_policy="downmix").canonical_bytes(),
                                    source, result.payload, endpoints)


if __name__ == "__main__":
    unittest.main()
