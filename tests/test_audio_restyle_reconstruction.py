"""Exact-frame reconstruction, byte bypass, golden joins, and custody corruption."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

from aimusic.audio.chunking import BarBoundary, plan_chunks
from aimusic.audio.restyle_model import (
    PROVIDER_ATTEMPT_SCHEMA, PROVIDER_REQUEST_SCHEMA, PricingEstimate,
    ProviderAttempt, ProviderRequest, ProviderResponse,
)
from aimusic.audio.restyle_reconstruction import (
    ReturnedChunk, _crossfade, chunk_identity, prepare_source_chunk, reconstruct_chunks, source_chunk_wav,
    verify_reconstruction,
)
from aimusic.audio.restyle_source import FLOAT_TO_PCM16, PCM16_TO_FLOAT, read_native_wav
from aimusic.audio.restyle_wave import encode_pcm16_wav, read_pcm16_wav
from tests.test_audio_restyle_wave import riff, riff_chunk


FIXTURE = Path(__file__).parent / "fixtures/audio_restyle/reconstruction.json"


def make_wav(samples, channels=2):
    pcm = struct.pack("<" + "h" * len(samples), *samples)
    return encode_pcm16_wav(pcm, sample_rate=8000, channels=channels)


def make_plan(single=False):
    levels = (0, 3, 1, 2, 3, 1, 0)
    return plan_chunks(tuple(BarBoundary(i, i * 16, level) for i, level in enumerate(levels)),
                       sample_rate=8000, total_frames=96,
                       max_chunk_frames=96 if single else 48,
                       overlap_bars=1, seam_on_boundary_lvl=2)


def returned_chunk(source, plan, index, samples, channels=2):
    chunk_source = source_chunk_wav(source, plan, index, channels=channels)
    chunk = plan.chunks[index]
    frames = chunk.source_end_frame - chunk.source_start_frame
    request = ProviderRequest(
        PROVIDER_REQUEST_SCHEMA, "stable_audio_a2a", "stable-audio-2.5",
        "stable-audio-2-a2a/2026-12-21", "mock", "clear lead", "a" * 64,
        chunk_identity(plan, index), hashlib.sha256(chunk_source).hexdigest(),
        len(chunk_source), 7, .65, frames / 8000, 8000, channels, frames, 4096,
        "wav", PricingEstimate("fixture-v1", 1, .04))
    payload = make_wav(samples, channels)
    attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, request.sha256, 1, None)
    response = ProviderResponse(request.sha256, attempt.sha256, "audio/wav", len(payload),
                                hashlib.sha256(payload).hexdigest(), 0)
    return ReturnedChunk(index, request, response, payload)


def reconstruction_fixture():
    source = make_wav([value for frame in range(96) for value in (frame * 17 - 700, 1300 - frame * 19)])
    plan = make_plan()
    values = (1000, 2000, -1000)
    returned = tuple(returned_chunk(
        source, plan, index,
        [value for _ in range(chunk.source_end_frame - chunk.source_start_frame + 2)
         for value in (values[index], -values[index])])
        for index, chunk in enumerate(plan.chunks))
    return source, plan, returned


def pcm(payload, frames=96, channels=2):
    return read_pcm16_wav(payload, sample_rate=8000, channels=channels,
                         expected_frames=frames, tolerance_frames=0, max_size=4096,
                         require_activity=False)[1]


def native_float_source():
    import soundfile as sf

    # Same FLOAT subtype emitted by the native renderers, including ancillary chunks.
    values = [value for frame in range(96) for value in
              (-0.0 if frame == 0 else frame / 333, -2**-149 if frame == 0 else -frame / 777)]
    stream = BytesIO()
    sf.write(stream, [values[i:i + 2] for i in range(0, len(values), 2)],
             8000, subtype="FLOAT", format="WAV")
    return stream.getvalue(), struct.pack("<192f", *values)


def native_samples(payload):
    return read_native_wav(payload, sample_rate=8000, channels=2,
                           expected_frames=96, max_size=4096)[1]


class TestReconstruction(unittest.TestCase):
    def test_golden_multichunk_seams_horizon_and_determinism(self):
        source, plan, returned = reconstruction_fixture()
        first = reconstruct_chunks(source, plan, returned, channels=2, tolerance_frames=2)
        second = reconstruct_chunks(source, plan, returned, channels=2, tolerance_frames=2)
        self.assertEqual(first, second)
        self.assertEqual(first.record.output.frames, 96)
        self.assertEqual([(j.start_frame, j.end_frame, j.kind) for j in first.record.joins],
                         [(16, 32, "equal_power"), (48, 64, "equal_power")])
        values = struct.unpack("<192h", pcm(first.payload))
        self.assertEqual(values[:32], (1000, -1000) * 16)
        self.assertEqual(values[64:96], (2000, -2000) * 16)
        self.assertEqual(values[128:], (-1000, 1000) * 32)
        # Fixed independent golden vectors for both sixteen-frame seam intervals.
        self.assertEqual(values[32:64:2],
                         (1000, 1204, 1394, 1569, 1727, 1866, 1985, 2081,
                          2155, 2206, 2232, 2234, 2211, 2164, 2094, 2000))
        self.assertEqual(values[96:128:2],
                         (2000, 1885, 1748, 1593, 1420, 1232, 1030, 817,
                          595, 367, 134, -100, -333, -562, -785, -1000))
        self.assertEqual(values[1::2], tuple(-value for value in values[::2]))

    def test_fixture_manifest_exact_bytes_and_frame_accounting(self):
        source, plan, returned = reconstruction_fixture()
        result = reconstruct_chunks(source, plan, returned, channels=2, tolerance_frames=2)
        self.assertEqual(FIXTURE.read_bytes(), result.record.canonical_bytes())
        record = verify_reconstruction(source, plan, returned, channels=2,
                                       payload=result.payload, manifest=json.loads(FIXTURE.read_bytes()),
                                       tolerance_frames=2)
        self.assertEqual(record.sha256, result.record.sha256)
        core_coverage = []
        for chunk in record.chunks:
            core_coverage.extend(range(chunk.core_start_frame, chunk.core_end_frame))
            covered = list(range(chunk.used_start_frame, chunk.used_end_frame))
            for trim in chunk.trims:
                covered.extend(range(trim.start_frame, trim.end_frame))
            self.assertEqual(sorted(covered), list(range(chunk.input_frames)))
            self.assertEqual(len(covered), len(set(covered)))
            self.assertTrue(any(t.reason == "provider_tail" for t in chunk.trims))
        self.assertEqual(core_coverage, list(range(record.source.frames)))
        output_coverage = []
        for index, chunk in enumerate(record.chunks):
            start = record.joins[index - 1].end_frame if index else 0
            end = record.joins[index].start_frame if index < len(record.joins) else 96
            output_coverage.extend(range(start, end))
        for join in record.joins:
            output_coverage.extend(range(join.start_frame, join.end_frame))
        self.assertEqual(sorted(output_coverage), list(range(record.output.frames)))
        self.assertEqual(len(output_coverage), len(set(output_coverage)))

    def test_bypass_all_chunks_preserves_sample_bytes_without_crossfade(self):
        source, plan, _ = reconstruction_fixture()
        with patch("aimusic.audio.restyle_reconstruction._crossfade") as join:
            result = reconstruct_chunks(source, plan, [None] * len(plan.chunks), channels=2)
        join.assert_not_called()
        self.assertEqual(pcm(result.payload), pcm(source))
        self.assertTrue(all(j.kind == "hard_boundary" for j in result.record.joins))
        self.assertTrue(all(not c.transformed for c in result.record.chunks))
        self.assertTrue(any(c.trims for c in result.record.chunks))

    def test_mixed_bypass_owns_exact_core_bytes_including_edges(self):
        source, plan, returned = reconstruction_fixture()
        for bypass in range(len(plan.chunks)):
            items = list(returned)
            items[bypass] = None
            result = reconstruct_chunks(source, plan, items, channels=2, tolerance_frames=2)
            chunk = plan.chunks[bypass]
            start, end = chunk.core_start_frame * 4, chunk.core_end_frame * 4
            self.assertEqual(pcm(result.payload)[start:end], pcm(source)[start:end])
            for join in result.record.joins:
                if bypass in (join.left_index, join.right_index):
                    self.assertEqual(join.kind, "hard_boundary")
                    self.assertEqual(join.start_frame, join.end_frame)

    def test_single_bypass_preserves_entire_container_byte_for_byte(self):
        source, _, _ = reconstruction_fixture()
        decorated = riff([riff_chunk(b"fmt ", source[20:36]), riff_chunk(b"JUNK", b"odd"),
                          riff_chunk(b"data", source[44:]), riff_chunk(b"LIST", b"fixture")])
        result = reconstruct_chunks(decorated, make_plan(single=True), [None], channels=2)
        self.assertEqual(result.payload, decorated)
        self.assertEqual(result.record.joins, ())
        self.assertEqual(result.record.chunks[0].trims, ())

    def test_single_transformed_exact_payload_has_no_seam_or_rewrite(self):
        source, _, _ = reconstruction_fixture()
        plan = make_plan(single=True)
        item = returned_chunk(source, plan, 0, [300, -700] * 96)
        decorated = riff([riff_chunk(b"fmt ", item.payload[20:36]), riff_chunk(b"JUNK", b"odd"),
                          riff_chunk(b"data", item.payload[44:])])
        item = replace(item, payload=decorated,
                       response=replace(item.response, size=len(decorated),
                                        sha256=hashlib.sha256(decorated).hexdigest()))
        result = reconstruct_chunks(source, plan, [item], channels=2)
        self.assertEqual(result.payload, decorated)
        self.assertEqual(result.record.joins, ())
        self.assertEqual(result.record.chunks[0].trims, ())

    def test_trim_is_tail_only_and_preserves_golden_interleaved_pcm(self):
        source, _, _ = reconstruction_fixture()
        plan = make_plan(single=True)
        samples = [value for frame in range(99) for value in (frame - 49, 1000 - frame)]
        item = returned_chunk(source, plan, 0, samples)
        result = reconstruct_chunks(source, plan, [item], channels=2, tolerance_frames=3)
        self.assertEqual(pcm(result.payload), struct.pack("<192h", *samples[:192]))
        self.assertEqual([(t.start_frame, t.end_frame, t.reason)
                          for t in result.record.chunks[0].trims], [(96, 99, "provider_tail")])
        with self.assertRaisesRegex(ValueError, "duration"):
            reconstruct_chunks(source, plan, [item], channels=2, tolerance_frames=2)

    def test_mono_trim_and_no_overlap_join(self):
        plan = replace(make_plan(), overlap_bars=0)
        plan = plan_chunks(plan.boundaries, sample_rate=8000, total_frames=96,
                           max_chunk_frames=48, overlap_bars=0, seam_on_boundary_lvl=2)
        source = make_wav(list(range(1, 97)), channels=1)
        items = tuple(returned_chunk(source, plan, i,
                      [100 + i] * (c.source_end_frame - c.source_start_frame), channels=1)
                      for i, c in enumerate(plan.chunks))
        result = reconstruct_chunks(source, plan, items, channels=1)
        expected = b"".join(struct.pack("<h", 100 + i) * (c.core_end_frame - c.core_start_frame)
                            for i, c in enumerate(plan.chunks))
        self.assertEqual(pcm(result.payload, channels=1), expected)
        self.assertTrue(all(j.kind == "hard_boundary" for j in result.record.joins))

    def test_seam_single_frame_and_saturation_are_declared(self):
        mixed, clipped = _crossfade(struct.pack("<hh", 1000, -1000),
                                    struct.pack("<hh", 2000, -2000), 2)
        self.assertEqual(struct.unpack("<hh", mixed), (2121, -2121))
        self.assertEqual(clipped, 0)
        source, plan, _ = reconstruction_fixture()
        items = tuple(returned_chunk(source, plan, i,
                      [32767, -32768] * (c.source_end_frame - c.source_start_frame))
                      for i, c in enumerate(plan.chunks))
        result = reconstruct_chunks(source, plan, items, channels=2)
        self.assertEqual([j.clipped_samples for j in result.record.joins], [28, 28])
        self.assertEqual(struct.unpack("<192h", pcm(result.payload)), (32767, -32768) * 96)

    def test_corrupt_returned_inventory_and_requests_fail(self):
        source, plan, returned = reconstruction_fixture()
        first = returned[0]
        bad_first = (
            replace(first, index=1),
            replace(first, request=replace(first.request, chunk_sha256="f" * 64)),
            replace(first, request=replace(first.request, source_sha256="f" * 64)),
            replace(first, request=replace(first.request, channels=1)),
            replace(first, response=replace(first.response, sha256="f" * 64)),
            replace(first, response=replace(first.response, request_sha256="f" * 64)),
            replace(first, payload=first.payload[:-1]),
        )
        for item in bad_first:
            with self.subTest(item=item.index), self.assertRaises(ValueError):
                reconstruct_chunks(source, plan, (item,) + returned[1:], channels=2,
                                   tolerance_frames=2)
        for items in (returned[:-1], returned[::-1], returned + (first,)):
            with self.subTest(count=len(items)), self.assertRaises(ValueError):
                reconstruct_chunks(source, plan, items, channels=2, tolerance_frames=2)

    def test_plan_source_and_channel_conversion_corruption_fail(self):
        source, plan, returned = reconstruction_fixture()
        for changes in ({"channel_policy": "downmix"}, {"channel_policy": "resample"},
                        {"channels": 1}, {"tolerance_frames": -1},
                        {"max_size": len(source) + sum(len(i.payload) for i in returned) - 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                reconstruct_chunks(source, plan, returned,
                                   **dict(dict(channels=2, tolerance_frames=2), **changes))
        bad_chunk = replace(plan.chunks[0], source_start_frame=0, source_end_frame=31)
        corrupted = replace(plan, chunks=(bad_chunk,) + plan.chunks[1:])
        with self.assertRaisesRegex(ValueError, "canonical"):
            reconstruct_chunks(source, corrupted, returned, channels=2, tolerance_frames=2)
        changed_source = source[:-2] + b"\0\0"
        with self.assertRaisesRegex(ValueError, "source chunk"):
            reconstruct_chunks(changed_source, plan, returned, channels=2, tolerance_frames=2)

    def test_mutated_manifest_or_payload_is_not_custody_evidence(self):
        source, plan, returned = reconstruction_fixture()
        result = reconstruct_chunks(source, plan, returned, channels=2, tolerance_frames=2)
        for key, value in (("plan_sha256", "f" * 64), ("tolerance_frames", 1),
                           ("channel_policy", "downmix"), ("joins", []), ("extra", True)):
            changed = json.loads(result.record.canonical_bytes())
            changed[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "custody"):
                verify_reconstruction(source, plan, returned, channels=2,
                                      payload=result.payload, manifest=changed, tolerance_frames=2)
        with self.assertRaisesRegex(ValueError, "custody"):
            verify_reconstruction(source, plan, returned, channels=2,
                                  payload=result.payload[:-1], manifest=result.record.to_dict(),
                                  tolerance_frames=2)
        with self.assertRaises(FrozenInstanceError):
            result.record.tolerance_frames = 9  # type: ignore[misc]

    def test_activity_in_discarded_tail_does_not_admit_a_silent_chunk(self):
        source, plan, returned = reconstruction_fixture()
        count = plan.chunks[0].source_end_frame - plan.chunks[0].source_start_frame
        item = returned_chunk(source, plan, 0, [0, 0] * count + [1000, -1000])
        with self.assertRaisesRegex(ValueError, "trimmed.*silent"):
            reconstruct_chunks(source, plan, (item,) + returned[1:], channels=2,
                               tolerance_frames=2)

    def test_activity_in_discarded_context_does_not_admit_silent_retained_chunk(self):
        source, plan, _ = reconstruction_fixture()
        # First chunk has unused right context; last chunk has unused left context.
        for index in (0, 2):
            chunk = plan.chunks[index]
            for tail in (0, 1):
                samples = [value for frame in range(chunk.source_start_frame, chunk.source_end_frame)
                           for value in ((0, 0) if chunk.core_start_frame <= frame < chunk.core_end_frame
                                         else (1000, -1000))]
                samples += [1000, -1000] * tail
                items = [None] * len(plan.chunks)
                items[index] = returned_chunk(source, plan, index, samples)
                with self.subTest(index=index, tail=tail), self.assertRaisesRegex(ValueError, "retained.*silent"):
                    reconstruct_chunks(source, plan, items, channels=2, tolerance_frames=tail)

    def test_native_float_request_conversion_is_explicit_and_recorded(self):
        source, original = native_float_source()
        plan = make_plan()
        for index, chunk in enumerate(plan.chunks):
            prepared = prepare_source_chunk(source, plan, index, channels=2)
            count = chunk.source_end_frame - chunk.source_start_frame
            source_bytes = original[chunk.source_start_frame * 8:chunk.source_end_frame * 8]
            values = struct.unpack("<" + "f" * (count * 2), source_bytes)
            expected = struct.pack("<" + "h" * (count * 2),
                                   *(min(32767, max(-32768, round(value * 32768))) for value in values))
            self.assertEqual(pcm(prepared.payload, frames=count), expected)
            self.assertEqual(source_chunk_wav(source, plan, index, channels=2), prepared.payload)
            self.assertEqual(prepared.conversion.policy, FLOAT_TO_PCM16)
            self.assertEqual(prepared.conversion.source_pcm_sha256, hashlib.sha256(source_bytes).hexdigest())
            self.assertEqual(prepared.conversion.request_pcm_sha256, hashlib.sha256(expected).hexdigest())
            self.assertEqual(prepared.conversion.request_wav_sha256, hashlib.sha256(prepared.payload).hexdigest())
        items = tuple(returned_chunk(source, plan, i,
                      [1000, -1000] * (c.source_end_frame - c.source_start_frame))
                      for i, c in enumerate(plan.chunks))
        result = reconstruct_chunks(source, plan, items, channels=2)
        self.assertEqual(result.record.source.sample_width, 4)
        self.assertEqual(result.record.output.sample_width, 2)
        self.assertEqual(result.record.source_conversions,
                         tuple(prepare_source_chunk(source, plan, i, channels=2).conversion
                               for i in range(len(plan.chunks))))
        self.assertEqual(len(result.record.to_dict()["source_conversions"]), len(plan.chunks))
        changed = result.record.to_dict()
        changed["source_conversions"][0]["policy"] = "unrecorded_conversion"
        with self.assertRaisesRegex(ValueError, "custody"):
            verify_reconstruction(source, plan, items, channels=2,
                                  payload=result.payload, manifest=changed)
        verify_reconstruction(source, plan, items, channels=2,
                              payload=result.payload, manifest=result.record.to_dict())

    def test_native_float_conversion_quantization_edges(self):
        from aimusic.audio.restyle_source import encode_float32_wav

        plan = make_plan(single=True)
        values = [-1.0, 1.0, .5 / 32768, 1.5 / 32768, -.5 / 32768, -1.5 / 32768]
        values += [0.0] * (192 - len(values))
        source = encode_float32_wav(struct.pack("<192f", *values), sample_rate=8000, channels=2)
        prepared = prepare_source_chunk(source, plan, 0, channels=2)
        self.assertEqual(struct.unpack("<192h", pcm(prepared.payload))[:6], (-32768, 32767, 0, 2, 0, -2))
        self.assertEqual(prepared.conversion.clipped_samples, 1)

    def test_native_float_all_bypass_preserves_original_sample_bytes(self):
        source, original = native_float_source()
        for single in (True, False):
            plan = make_plan(single=single)
            with patch("aimusic.audio.restyle_reconstruction.float32_to_pcm16") as convert:
                result = reconstruct_chunks(source, plan, [None] * len(plan.chunks), channels=2)
            convert.assert_not_called()
            self.assertEqual(native_samples(result.payload), original)
            self.assertEqual(result.record.source_conversions, ())
            self.assertIsNone(result.record.output_conversion)
            self.assertEqual(result.record.output.sample_width, 4)
            if single:
                self.assertEqual(result.payload, source)

    def test_native_float_mixed_bypass_preserves_bytes_and_promotes_only_responses(self):
        source, original = native_float_source()
        plan = make_plan()
        items = tuple(returned_chunk(source, plan, i,
                      [1000, -1000] * (c.source_end_frame - c.source_start_frame))
                      for i, c in enumerate(plan.chunks))
        for bypass in range(len(plan.chunks)):
            returned = list(items)
            returned[bypass] = None
            result = reconstruct_chunks(source, plan, returned, channels=2)
            chunk = plan.chunks[bypass]
            start, end = chunk.core_start_frame * 8, chunk.core_end_frame * 8
            output = native_samples(result.payload)
            self.assertEqual(output[start:end], original[start:end])
            wire_source = source_chunk_wav(source, make_plan(single=True), 0, channels=2)
            reference = reconstruct_chunks(wire_source, plan, returned, channels=2)
            reference_samples = struct.unpack("<192h", pcm(reference.payload))
            promoted = struct.pack("<192f", *(value / 32768 for value in reference_samples))
            self.assertEqual(output[:start], promoted[:start])
            self.assertEqual(output[end:], promoted[end:])
            self.assertEqual(result.record.output.sample_width, 4)
            self.assertEqual(result.record.output_conversion, PCM16_TO_FLOAT)
            self.assertEqual(len(result.record.source_conversions), len(plan.chunks) - 1)
            for index, custody in enumerate(result.record.chunks):
                interval = original[custody.source_start_frame * 8:custody.source_end_frame * 8]
                self.assertEqual(custody.source_pcm_sha256, hashlib.sha256(interval).hexdigest())
            verify_reconstruction(source, plan, returned, channels=2,
                                  payload=result.payload, manifest=result.record.to_dict())

    def test_native_float_single_transformed_keeps_pcm16_response_container(self):
        source, _ = native_float_source()
        plan = make_plan(single=True)
        item = returned_chunk(source, plan, 0, [300, -700] * 96)
        result = reconstruct_chunks(source, plan, [item], channels=2)
        self.assertEqual(result.payload, item.payload)
        self.assertEqual(result.record.joins, ())
        self.assertEqual(len(result.record.source_conversions), 1)

    def test_documented_fixture_and_commands_name_the_actual_boundary(self):
        text = (Path(__file__).parents[1] / "docs/audio-restyle-reconstruction.md").read_text()
        for required in ("reconstruction.json", "96-frame", "[16, 32)", "[48, 64)",
                         "sample bytes", "test_audio_restyle_wave",
                         "test_audio_restyle_reconstruction", "Short responses always fail"):
            self.assertIn(required, text)

    def test_source_extraction_binds_frames_and_full_container(self):
        source, plan, _ = reconstruction_fixture()
        for index, chunk in enumerate(plan.chunks):
            payload = source_chunk_wav(source, plan, index, channels=2)
            count = chunk.source_end_frame - chunk.source_start_frame
            self.assertEqual(pcm(payload, frames=count),
                             pcm(source)[chunk.source_start_frame * 4:chunk.source_end_frame * 4])
        self.assertEqual(source_chunk_wav(source, make_plan(single=True), 0, channels=2), source)
        with self.assertRaises(ValueError):
            source_chunk_wav(source, plan, True, channels=2)


if __name__ == "__main__":
    unittest.main()
