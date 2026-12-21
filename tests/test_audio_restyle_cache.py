"""Offline M3 cache custody, complete restoration and independent drift controls."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.prompts import PromptFacts, PromptVariant, project_prompt
from aimusic.audio.restyle_config import PROVIDER_CONTRACT
from aimusic.audio.restyle_cache import (
    MANIFEST, RestyleCacheIdentity, SelectionCachePolicy, candidate_entry,
    endpoint_entry, failed_entry, prompt_entry, restore_entry, selection_entry, store_entry,
)
from aimusic.audio.restyle_cache_validation import validate_cache_entry, validate_request
from aimusic.audio.restyle_model import (
    PROVIDER_ATTEMPT_SCHEMA, PROVIDER_REQUEST_SCHEMA, PROVIDER_RESULT_SCHEMA,
    PricingEstimate, ProviderAttempt, ProviderError, ProviderRequest,
    ProviderResponse, ProviderResult, canonical_bytes,
)
from aimusic.audio.restyle_wave import encode_pcm16_wav


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def example_prompt():
    facts = PromptFacts("1" * 64, "2" * 64, "lead-0", "lead", 120, "7/8", None, None, .3, "direct_12")
    return prompt_entry(project_prompt(facts, variant=PromptVariant(0, "clear articulation")),
                        implementation_sha256="a" * 64, runtime_sha256="b" * 64)


def provider(source: bytes | None = None, *, mode="mock", seed=7):
    source = source or encode_pcm16_wav(b"\x10\x00" * 400, sample_rate=8000, channels=1)
    frames = (len(source) - 44) // 2
    # Test fixtures are canonical PCM16, with no optional chunks.
    request = ProviderRequest(PROVIDER_REQUEST_SCHEMA, "stable_audio_a2a", "stable-audio-2.5", PROVIDER_CONTRACT, mode,
                              "lead in seven eight", "1" * 64, "2" * 64, sha(source), len(source), seed, .5,
                              frames / 8000, 8000, 1, frames, 1_000_000, "wav", PricingEstimate("fixture/1", 1, .04))
    attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, request.sha256, 1, None)
    response = ProviderResponse(request.sha256, attempt.sha256, "audio/wav", len(source), sha(source), 1)
    result = ProviderResult(PROVIDER_RESULT_SCHEMA, request.sha256, attempt, response, None)
    return request, result, source


def endpoint(source: bytes | None = None, *, mode="mock", seed=7):
    request, result, audio = provider(source, mode=mode, seed=seed)
    return endpoint_entry(request, result, audio, audio, adapter_sha256="a" * 64,
                          runtime_sha256="b" * 64, mode_evidence_sha256="c" * 64)


def resign(entry, name, payload, binding=None):
    files = dict(entry.payloads)
    files[name] = payload
    manifest = entry.envelope.to_dict()
    manifest["outputs"][name] = {"size": len(payload), "sha256": sha(payload)}
    if binding:
        manifest["identity"]["bindings"][binding] = sha(payload)
    manifest["key"] = sha(canonical_bytes(manifest["identity"]))
    return canonical_bytes(manifest), files, manifest["key"]


class RestyleCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve() / "cache"

    def test_frozen_canonical_records_and_documented_manifest(self):
        entry = example_prompt()
        with self.assertRaises(FrozenInstanceError):
            entry.payloads = ()
        raw = entry.envelope.identity.to_dict()
        self.assertEqual(RestyleCacheIdentity.from_dict(raw), entry.envelope.identity)
        fixture = Path("tests/fixtures/audio_restyle/cache_manifest.example.json")
        self.assertEqual(fixture.read_bytes(), entry.envelope.canonical_bytes())
        doc = Path("docs/audio-restyle-cache.md").read_text()
        self.assertIn(entry.envelope.identity.namespace, doc)
        self.assertIn(entry.envelope.to_dict()["schema"], doc)
        self.assertIn("prompt.json", doc)

    def test_documented_python_example_executes_offline(self):
        import re
        document = Path("docs/audio-restyle-cache.md").read_text()
        examples = re.findall(r"```python\n(.*?)```", document, flags=re.DOTALL)
        self.assertEqual(len(examples), 1)
        subprocess.run([sys.executable, "-c", examples[0]], check=True)

    def test_missing_cache_is_no_effect_and_store_is_create_only(self):
        entry = example_prompt()
        self.assertIsNone(restore_entry(self.root, entry.envelope.identity))
        self.assertFalse(self.root.exists())
        path = store_entry(self.root, entry)
        before = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in path.iterdir()}
        self.assertEqual(store_entry(self.root, entry), path)
        self.assertEqual(before, {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in path.iterdir()})
        self.assertEqual(restore_entry(self.root, entry.envelope.identity), entry)
        self.assertEqual(set(before), {"prompt.json", MANIFEST})

    def test_mode_keys_and_success_failure_namespaces_are_disjoint(self):
        entries = [endpoint(mode=mode) for mode in ("mock", "replay", "live")]
        self.assertEqual(len({entry.key for entry in entries}), 3)
        self.assertEqual(len({entry.envelope.identity.namespace for entry in entries}), 3)
        for entry in entries:
            store_entry(self.root, entry)
            self.assertEqual(restore_entry(self.root, entry.envelope.identity), entry)
        request, result, audio = provider()
        error = ProviderError(request.sha256, result.attempt.sha256, "server", True, 500,
                              "Authorization: Bearer secret-private-key")
        failure = ProviderResult(result.schema, request.sha256, result.attempt, None, error)
        diagnostic = failed_entry(request, failure, adapter_sha256="a" * 64, runtime_sha256="b" * 64,
                                  mode_evidence_sha256="c" * 64)
        self.assertEqual(set(dict(diagnostic.payloads)), {"request.json", "result.json"})
        self.assertNotIn(b"secret-private-key", b"".join(data for _, data in diagnostic.payloads))
        self.assertNotEqual(diagnostic.envelope.identity.namespace, entries[0].envelope.identity.namespace)
        store_entry(self.root, diagnostic)
        with self.assertRaises(ValueError):
            endpoint_entry(request, failure, audio, audio, adapter_sha256="a" * 64,
                           runtime_sha256="b" * 64, mode_evidence_sha256="c" * 64)
        with self.assertRaises(ValueError):
            failed_entry(request, result, adapter_sha256="a" * 64,
                         runtime_sha256="b" * 64, mode_evidence_sha256="c" * 64)

    def test_independent_failed_taxonomy_covers_every_production_kind(self):
        from aimusic.audio.restyle_model import ERROR_KINDS
        from aimusic.audio.restyle_cache_validation import ERROR_KINDS as VERIFIED_KINDS
        self.assertEqual(set(ERROR_KINDS), set(VERIFIED_KINDS))
        self.assertIn("invalid_response", VERIFIED_KINDS)
        request, result, _ = provider()
        for kind in ERROR_KINDS:
            with self.subTest(kind=kind):
                error = ProviderError(request.sha256, result.attempt.sha256, kind,
                                      kind in ("rate_limit", "server", "transport"), None, "discard private provider body")
                failure = replace(result, response=None, error=error)
                entry = failed_entry(request, failure, adapter_sha256="a" * 64, runtime_sha256="b" * 64,
                                     mode_evidence_sha256="c" * 64)
                store_entry(self.root, entry)
                self.assertEqual(restore_entry(self.root, entry.envelope.identity), entry)
                self.assertNotIn(b"private provider body", dict(entry.payloads)["result.json"])
                raw = json.loads(dict(entry.payloads)["result.json"])
                raw["error"]["retryable"] = not raw["error"]["retryable"]
                manifest, files, key = resign(entry, "result.json", canonical_bytes(raw), "result_sha256")
                with self.assertRaises(ValueError):
                    validate_cache_entry(manifest, files, expected_key=key)

    def test_each_endpoint_binding_changes_key_without_credentials(self):
        request, result, audio = provider()
        base = endpoint()
        for field in ("adapter_sha256", "runtime_sha256", "mode_evidence_sha256"):
            kwargs = dict(adapter_sha256="a" * 64, runtime_sha256="b" * 64, mode_evidence_sha256="c" * 64)
            kwargs[field] = "d" * 64
            changed = endpoint_entry(request, result, audio, audio, **kwargs)
            self.assertNotEqual(base.key, changed.key)
        self.assertNotEqual(base.key, endpoint(seed=9).key)
        changed_response = replace(result.response, elapsed_ms=2)
        changed = replace(result, response=changed_response)
        self.assertNotEqual(base.key, endpoint_entry(request, changed, audio, audio, adapter_sha256="a" * 64,
                                                    runtime_sha256="b" * 64, mode_evidence_sha256="c" * 64).key)
        raw = base.envelope.identity.canonical_bytes()
        self.assertNotIn(b"credential", raw)
        self.assertNotIn(b"selection", raw)

    def test_full_endpoint_request_and_response_identity_invalidation(self):
        request, result, audio = provider()
        original = endpoint()
        changes = ({"prompt": "changed phrasing"}, {"prompt_sha256": "3" * 64}, {"chunk_sha256": "3" * 64},
                   {"strength": .7}, {"seed": 8}, {"price": PricingEstimate("fixture/2", 2, .08)},
                   {"max_response_size": 2_000_000})
        for change in changes:
            altered = replace(request, **change)
            attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, altered.sha256, 1, None)
            response = ProviderResponse(altered.sha256, attempt.sha256, "audio/wav", len(audio), sha(audio), 1)
            outcome = ProviderResult(PROVIDER_RESULT_SCHEMA, altered.sha256, attempt, response, None)
            entry = endpoint_entry(altered, outcome, audio, audio, adapter_sha256="a" * 64,
                                   runtime_sha256="b" * 64, mode_evidence_sha256="c" * 64)
            with self.subTest(change=change):
                self.assertNotEqual(entry.key, original.key)
        changed_audio = audio[:-2] + b"\x13\x00"
        changed = replace(result, response=replace(result.response, sha256=sha(changed_audio)))
        entry = endpoint_entry(request, changed, audio, changed_audio, adapter_sha256="a" * 64,
                               runtime_sha256="b" * 64, mode_evidence_sha256="c" * 64)
        self.assertNotEqual(entry.key, original.key)
        self.assertNotEqual(endpoint(changed_audio).key, original.key)
        relaxed = endpoint_entry(request, result, audio, audio, adapter_sha256="a" * 64,
                                 runtime_sha256="b" * 64, mode_evidence_sha256="c" * 64, tolerance_frames=1)
        self.assertNotEqual(relaxed.key, original.key)
        for field in ("endpoint", "model", "contract_version"):
            raw = request.to_dict()
            raw[field] = "unsupported-future-contract"
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_request(canonical_bytes(raw))

    def test_complete_restore_corruption_matrix_never_repairs(self):
        entry = endpoint(mode="live")
        for kind in ("truncated_audio", "truncated_json", "extra", "duplicate_json", "noncanonical", "substitution",
                     "size", "identity", "symlink_file", "directory_file", "symlink_manifest"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                path = store_entry(root, entry)
                if kind == "truncated_audio":
                    (path / "response.wav").write_bytes(dict(entry.payloads)["response.wav"][:-1])
                elif kind == "truncated_json":
                    (path / "result.json").write_bytes(b'{"schema":')
                elif kind == "extra":
                    (path / "unlisted.json").write_bytes(b"{}")
                elif kind == "duplicate_json":
                    data = (path / MANIFEST).read_bytes().replace(b'"complete":true', b'"complete":true,"complete":true')
                    (path / MANIFEST).write_bytes(data)
                elif kind == "noncanonical":
                    with (path / MANIFEST).open("ab") as stream:
                        stream.write(b" ")
                elif kind == "substitution":
                    (path / "request.json").write_bytes(dict(endpoint(seed=9).payloads)["request.json"])
                elif kind in ("size", "identity"):
                    raw = json.loads((path / MANIFEST).read_bytes())
                    if kind == "size":
                        raw["outputs"]["response.wav"]["size"] += 1
                    else:
                        raw["identity"]["mode"] = "mock"
                    (path / MANIFEST).write_bytes(canonical_bytes(raw))
                else:
                    name = MANIFEST if kind == "symlink_manifest" else "response.wav"
                    original = (path / name).read_bytes()
                    (path / name).unlink()
                    if kind == "directory_file":
                        (path / name).mkdir()
                    else:
                        target = root / "outside"
                        target.write_bytes(original)
                        (path / name).symlink_to(target)
                before = sorted(p.name for p in path.iterdir())
                for operation in (lambda: restore_entry(root, entry.envelope.identity), lambda: store_entry(root, entry)):
                    with self.assertRaises((ValueError, OSError)):
                        operation()
                self.assertEqual(before, sorted(p.name for p in path.iterdir()))

    def test_entry_namespace_and_parent_symlinks_are_rejected(self):
        entry = example_prompt()
        path = store_entry(self.root, entry)
        for level in (path, path.parent, self.root):
            moved = level.with_name(level.name + "-real")
            level.rename(moved)
            level.symlink_to(moved, target_is_directory=True)
            try:
                with self.assertRaises(ValueError):
                    restore_entry(self.root, entry.envelope.identity)
                with self.assertRaises(ValueError):
                    store_entry(self.root, entry)
            finally:
                level.unlink()
                moved.rename(level)

    def test_immutable_restore_bytes_and_mutation_detection(self):
        entry = endpoint()
        path = store_entry(self.root, entry)
        restored = restore_entry(self.root, entry.envelope.identity)
        (path / "response.wav").write_bytes(b"changed")
        self.assertEqual(restored, entry)
        # Accepted evidence retains bytes, never a pathname to recapture.
        restored.verify()
        from aimusic.audio import restyle_cache
        (path / "response.wav").write_bytes(dict(entry.payloads)["response.wav"])
        capture = restyle_cache._capture
        calls = 0

        def racing(file, limit):
            nonlocal calls
            result = capture(file, limit)
            calls += 1
            if calls == 1:
                (path / "request.json").write_bytes(b"mutation")
            return result

        with patch.object(restyle_cache, "_capture", racing), self.assertRaises(ValueError):
            restore_entry(self.root, entry.envelope.identity)

    def test_late_extra_rolls_back_only_owned_cache_files(self):
        from aimusic.audio import restyle_cache
        entry = endpoint()
        capture = restyle_cache._capture
        destination = self.root / entry.envelope.identity.namespace / entry.key

        def inject(file, limit):
            result = capture(file, limit)
            if file.parent == destination:
                (destination / "unrelated.txt").write_text("preserve")
            return result

        with patch.object(restyle_cache, "_capture", inject), self.assertRaises(ValueError):
            store_entry(self.root, entry)
        self.assertEqual({item.name for item in destination.iterdir()}, {"unrelated.txt"})
        self.assertEqual((destination / "unrelated.txt").read_text(), "preserve")

    def test_independent_prompt_and_wave_verifier_catches_producer_drift(self):
        entry = example_prompt()
        raw = json.loads(dict(entry.payloads)["prompt.json"])
        raw["positive"] = "invented by drifted producer"
        manifest, files, key = resign(entry, "prompt.json", canonical_bytes(raw), "prompt_sha256")
        with self.assertRaisesRegex(ValueError, "projection"):
            validate_cache_entry(manifest, files, expected_key=key)
        request, result, source = provider()
        malformed = source[:-2]
        altered = replace(result, response=replace(result.response, size=len(malformed), sha256=sha(malformed)))
        with patch("aimusic.audio.restyle_cache.validate_response_wav"), self.assertRaises(ValueError):
            endpoint_entry(request, altered, source, malformed, adapter_sha256="a" * 64,
                           runtime_sha256="b" * 64, mode_evidence_sha256="c" * 64)

    def test_request_schema_bounds_and_secret_fields_fail_independently(self):
        request, _, _ = provider()
        for name, value in (("seed", True), ("strength", float("inf")), ("mode", "fallback"),
                            ("credential", "private"), ("prompt", "Bearer private"), ("source_size", 2**40)):
            raw = request.to_dict()
            raw[name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_request(canonical_bytes(raw))

    def test_serialized_verifier_import_has_no_producer_or_dsp_imports(self):
        script = """import sys
import aimusic.audio.restyle_cache_validation
assert 'aimusic.audio.restyle_cache' not in sys.modules
assert 'aimusic.audio.restyle_model' not in sys.modules
assert 'aimusic.audio.prompts' not in sys.modules
assert 'aimusic.audio.restyle_wave' not in sys.modules
assert 'aimusic.audio.scoring.graph' not in sys.modules
assert 'numpy' not in sys.modules
assert 'httpx' not in sys.modules
"""
        subprocess.run([sys.executable, "-c", script], check=True)


class CandidateCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aimusic.audio.restyle_scoring import assess_candidate
        from tests.test_audio_restyle_scoring import candidate_fixture
        cls.graphs = {controlled: candidate_fixture(controlled=controlled) for controlled in (False, True)}
        cls.reports = {}
        for controlled, graph in cls.graphs.items():
            audio = dict(graph.source.inputs)[graph.source_path]
            result = assess_candidate(graph, audio)
            assert result.admitted and result.private_report is not None
            cls.reports[controlled] = result.private_report
        cls.runtime = sha(canonical_bytes(json.loads(cls.reports[True])["runtime"]))

    def candidate(self, seed=7, *, controlled=True, mode="mock", multi=False, native=False, role="lead"):
        from aimusic.audio.chunking import BarBoundary, plan_chunks
        from aimusic.audio.endpoint_admission import EndpointAdmissionPolicy
        from aimusic.audio.restyle_admission import evaluate_restyle_admission
        from aimusic.audio.restyle_reconstruction import ReturnedChunk, reconstruct_chunks, source_chunk_wav
        from aimusic.audio.restyle_scoring import CandidateGraph, chunk_identity, source_material_evidence, assess_candidate
        base = self.graphs[controlled]
        source = base.source
        if role != "lead":
            from tests.test_audio_restyle_scoring import fixture
            from aimusic.audio.restyle_scoring import score_source
            request, targets, inputs, intents = fixture(controlled=controlled, role=role)
            source = score_source(request, targets, inputs=inputs, source_tracks={"dry.wav": 0}, tuning_intents=intents)
        audio = dict(source.inputs)[base.source_path]
        if native:
            from aimusic.audio.restyle_scoring import score_source
            from aimusic.audio.restyle_source import encode_float32_wav, pcm16_to_float32
            from aimusic.audio.restyle_wave import read_pcm16_wav
            _, pcm = read_pcm16_wav(audio, sample_rate=8000, channels=1, expected_frames=16000,
                                    tolerance_frames=0, max_size=1024 * 1024)
            audio = encode_float32_wav(pcm16_to_float32(pcm), sample_rate=8000, channels=1)
            inputs = dict(source.inputs)
            inputs[base.source_path] = audio
            updated = replace(source.request.candidates[0], sha256=sha(audio), size=len(audio))
            source = score_source(replace(source.request, candidates=(updated,)), source.targets,
                                  inputs=inputs, source_tracks=dict(source.source_tracks),
                                  tuning_intents=dict(source.tuning_intents))
        material = source_material_evidence(source, base.source_path)
        plan = base.plan
        if multi:
            plan = plan_chunks((BarBoundary(0, 0, 0), BarBoundary(1, 8000, 1), BarBoundary(2, 16000, 1)),
                               sample_rate=8000, total_frames=16000, max_chunk_frames=8000,
                               overlap_bars=0, seam_on_boundary_lvl=1)
        prompts, requests, decisions, endpoints, returned = [], [], [], [], []
        for index, chunk in enumerate(plan.chunks):
            identity = chunk_identity(source, base.source_path, plan, index)
            prompt = project_prompt(replace(base.prompts[0].facts, chunk_id=identity, source_sha256=material.source_sha256, role=role),
                                    variant=base.prompts[0].variant)
            data = source_chunk_wav(audio, plan, index, channels=1)
            count = chunk.source_end_frame - chunk.source_start_frame
            request = replace(base.requests[0], seed=seed, mode=mode, chunk_sha256=identity,
                              prompt=prompt.positive, prompt_sha256=prompt.sha256,
                              source_sha256=sha(data), source_size=len(data), expected_frames=count,
                              duration_seconds=count / 8000, price=PricingEstimate("test", 1, .04))
            attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, request.sha256, 1, None)
            response = ProviderResponse(request.sha256, attempt.sha256, "audio/wav", len(data), sha(data), 1)
            result = ProviderResult(PROVIDER_RESULT_SCHEMA, request.sha256, attempt, response, None)
            endpoints.append(endpoint_entry(request, result, data, data, adapter_sha256="a" * 64,
                                            runtime_sha256="b" * 64, mode_evidence_sha256="c" * 64))
            returned.append(ReturnedChunk(index, request, response, data))
            prompts.append(prompt)
            requests.append(request)
            decisions.append(evaluate_restyle_admission(EndpointAdmissionPolicy(controlled), material, plan, index, request))
        graph = CandidateGraph(source, base.source_path, base.material, plan, tuple(prompts), tuple(requests), tuple(decisions))
        reconstruction = reconstruct_chunks(audio, plan, returned, channels=1, source_evidence=material)
        report = self.reports[controlled]
        if reconstruction.payload != audio or role != "lead":
            result = assess_candidate(graph, reconstruction.payload)
            assert result.admitted and result.private_report is not None
            report = result.private_report
        return candidate_entry(reconstruction.payload, source.targets.canonical_bytes(), report,
                               source.report_bytes, endpoints=endpoints, graph=graph, reconstruction=reconstruction.record,
                               implementation_sha256="e" * 64, runtime_sha256=self.runtime)

    def test_candidate_selection_round_trip_and_selection_only_invalidation(self):
        first, second = self.candidate(), self.candidate(9)
        kwargs = dict(candidates=(first, second), reserved_usd={first.key: .04, second.key: .04}, required_roles=("lead",),
                      implementation_sha256="f" * 64, runtime_sha256="b" * 64)
        selected = selection_entry(**kwargs)
        reordered = selection_entry(**kwargs, policy=SelectionCachePolicy(
            ("rhythm_f", "notes_f1", "tuning_cents_p95"), ("higher", "higher", "lower")))
        self.assertNotEqual(selected.key, reordered.key)
        self.assertEqual(selected.dependencies, reordered.dependencies)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            for entry in (*first.dependencies, first, second, selected, reordered):
                store_entry(root, entry)
            with patch("aimusic.audio.scoring.graph.produce_report", side_effect=AssertionError("no DSP rerun")):
                restored = restore_entry(root, selected.envelope.identity, dependencies=(first, second))
                self.assertEqual(restored, selected)
                self.assertEqual(restore_entry(root, reordered.envelope.identity, dependencies=(first, second)), reordered)
            with self.assertRaises(ValueError):
                restore_entry(root, selected.envelope.identity)
        self.assertNotEqual(first.key, second.key)
        self.assertNotEqual(first.dependencies[0].key, second.dependencies[0].key)

    def test_candidate_audio_targets_reports_and_downstream_substitution_fail(self):
        entry = self.candidate()
        for name, binding in (("candidate.wav", "audio_sha256"), ("score.targets.json", "targets_sha256"),
                              ("score.report.json", "report_sha256"), ("source.report.json", "source_report_sha256")):
            files = dict(entry.payloads)
            if name.endswith(".json"):
                raw = json.loads(files[name])
                if "report" in name:
                    raw["aggregate"]["state"] = "failed"
                else:
                    raw["notes"][0]["onset_sec"] += .01
                data = canonical_bytes(raw)
            else:
                data = files[name][:-1]
            manifest, payloads, key = resign(entry, name, data, binding)
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_cache_entry(manifest, payloads, expected_key=key,
                                     dependencies=tuple(item.serialized() for item in entry.dependencies))
        raw = entry.envelope.to_dict()
        raw["identity"]["bindings"]["runtime_sha256"] = "0" * 64
        raw["key"] = sha(canonical_bytes(raw["identity"]))
        with self.assertRaises(ValueError):
            validate_cache_entry(canonical_bytes(raw), dict(entry.payloads), expected_key=raw["key"],
                                 dependencies=tuple(item.serialized() for item in entry.dependencies))

    def test_selection_drift_cost_and_unsupported_policy_fail(self):
        first, second = self.candidate(), self.candidate(9)
        kwargs = dict(candidates=(first, second), reserved_usd={first.key: .04, second.key: .04}, required_roles=("lead",),
                      implementation_sha256="f" * 64, runtime_sha256="b" * 64)
        selected = selection_entry(**kwargs)
        raw = json.loads(dict(selected.payloads)["selection.json"])
        raw["selected"][0]["candidate_sha256"] = max(first.key, second.key)
        manifest, files, key = resign(selected, "selection.json", canonical_bytes(raw), "selection_sha256")
        with self.assertRaisesRegex(ValueError, "winner"):
            validate_cache_entry(manifest, files, expected_key=key,
                                 dependencies=tuple(item.serialized() for item in selected.dependencies))
        kwargs["reserved_usd"] = {first.key: .001, second.key: .04}
        with self.assertRaisesRegex(ValueError, "cost"):
            selection_entry(**kwargs)
        with self.assertRaises(ValueError):
            SelectionCachePolicy(("notes_f1", "clap", "tuning_cents_p95"), ("higher", "higher", "lower"))

    def selected(self, candidates):
        return selection_entry(candidates, reserved_usd={entry.key: .04 * len(entry.dependencies) for entry in candidates},
                               required_roles=tuple(sorted({json.loads(dict(entry.payloads)["candidate.metrics.json"])["role"]
                                                            for entry in candidates})),
                               implementation_sha256="f" * 64, runtime_sha256="b" * 64)

    def assert_invalid(self, entry, name, raw, binding):
        manifest, files, key = resign(entry, name, canonical_bytes(raw), binding)
        with self.assertRaises(ValueError):
            validate_cache_entry(manifest, files, expected_key=key,
                                 dependencies=tuple(item.serialized() for item in entry.dependencies))

    def test_direct_and_controlled_vectors_use_public_assessment_projection(self):
        from aimusic.audio import restyle_scoring
        for controlled, names in ((False, ["notes_f1", "rhythm_f"]),
                                  (True, ["notes_f1", "rhythm_f", "tuning_cents_p95"])):
            with self.subTest(controlled=controlled), patch.object(
                    restyle_scoring, "selection_evidence", wraps=restyle_scoring.selection_evidence) as converter:
                entry = self.candidate(controlled=controlled)
                converter.assert_called_once()
                selected = self.selected((entry,))
                row = json.loads(dict(selected.payloads)["candidates.json"])["candidates"][0]
                self.assertEqual([metric["name"] for metric in row["metrics"]], names)
                metrics = json.loads(dict(entry.payloads)["candidate.metrics.json"])
                if controlled:
                    metrics["metrics"].pop()
                else:
                    metrics["metrics"].append({"name": "tuning_cents_p95", "direction": "lower", "value": 0., "status": "pass"})
                self.assert_invalid(entry, "candidate.metrics.json", metrics, "metrics_sha256")
        # Same role may not mix incomparable tuning domains or source gates.
        with self.assertRaises(ValueError):
            self.selected((self.candidate(controlled=False), self.candidate(controlled=True)))

    def test_selection_uses_each_roles_supported_required_subset(self):
        drums = self.candidate(controlled=False, role="drums")
        bass = self.candidate(controlled=False, role="bass")
        lead = self.candidate(controlled=True)
        selected = self.selected((lead, drums, bass))
        rows = json.loads(dict(selected.payloads)["candidates.json"])["candidates"]
        self.assertEqual({row["role"]: [m["name"] for m in row["metrics"]] for row in rows},
                         {"drums": ["rhythm_f"], "bass": ["notes_f1", "rhythm_f"],
                          "lead": ["notes_f1", "rhythm_f", "tuning_cents_p95"]})
        reordered = selection_entry((lead, drums, bass), reserved_usd={item.key: .04 for item in (lead, drums, bass)},
                                    required_roles=("bass", "drums", "lead"), implementation_sha256="f" * 64,
                                    runtime_sha256="b" * 64, policy=SelectionCachePolicy(
                                        ("tuning_cents_p95", "rhythm_f", "notes_f1"), ("lower", "higher", "higher")))
        self.assertNotEqual(selected.key, reordered.key)
        self.assertEqual(selected.dependencies, reordered.dependencies)

    def test_all_five_stage_envelopes_exact_inventories_and_bounds(self):
        from aimusic.audio.restyle_cache import CacheFile, RestyleCacheEnvelope
        from aimusic.audio.restyle_cache_validation import INVENTORIES, MAX_AUDIO
        candidate = self.candidate()
        request, result, _ = provider()
        error = ProviderError(request.sha256, result.attempt.sha256, "invalid_response", False, None, "invalid")
        failure = failed_entry(request, replace(result, response=None, error=error), adapter_sha256="a" * 64,
                               runtime_sha256="b" * 64, mode_evidence_sha256="c" * 64)
        entries = (example_prompt(), candidate.dependencies[0], failure, candidate, self.selected((candidate,)))
        self.assertEqual(len({entry.envelope.to_dict()["schema"] for entry in entries}), 5)
        self.assertEqual(len({entry.envelope.identity.namespace for entry in entries}), 5)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            for entry in entries:
                stage = entry.envelope.identity.stage
                path = store_entry(root, entry)
                self.assertEqual({file.name for file in path.iterdir()}, set(INVENTORIES[stage]) | {MANIFEST})
                self.assertEqual(restore_entry(root, entry.envelope.identity, dependencies=entry.dependencies), entry)
                with self.assertRaises(ValueError):
                    RestyleCacheEnvelope(entry.envelope.identity, entry.envelope.outputs[:-1])
                for missing in INVENTORIES[stage]:
                    files = dict(entry.payloads)
                    del files[missing]
                    with self.subTest(stage=stage, missing=missing), self.assertRaises(ValueError):
                        validate_cache_entry(entry.envelope.canonical_bytes(), files, expected_key=entry.key,
                                             dependencies=tuple(item.serialized() for item in entry.dependencies))
        with self.assertRaises(ValueError):
            CacheFile("candidate.wav", MAX_AUDIO + 1, "0" * 64)

    def test_native_source_cache_binds_original_bytes_and_explicit_conversion(self):
        entry = self.candidate(controlled=False, native=True)
        self.selected((entry,)).verify()
        record = json.loads(dict(entry.payloads)["reconstruction.json"])
        self.assertEqual(record["source"]["sample_width"], 4)
        self.assertEqual(record["output"]["sample_width"], 2)
        self.assertEqual(len(record["source_conversions"]), 1)
        baseline = self.candidate(controlled=False)
        self.assertNotEqual(entry.key, baseline.key)
        self.assertNotEqual(dict(entry.payloads)["source.gate.json"], dict(baseline.payloads)["source.gate.json"])
        raw = json.loads(dict(entry.payloads)["source.gate.json"])
        raw["inputs"][0]["sha256"] = "0" * 64
        self.assert_invalid(entry, "source.gate.json", raw, "source_gate_sha256")
        payload = dict(entry.payloads)["source.wav"]
        manifest, files, key = resign(entry, "source.wav", payload[:-4] + b"\x00\x00\x80\x3f", "source_sha256")
        with self.assertRaises(ValueError):
            validate_cache_entry(manifest, files, expected_key=key,
                                 dependencies=tuple(item.serialized() for item in entry.dependencies))

    def test_candidate_and_selection_modes_cannot_mix_or_collide(self):
        candidates = [self.candidate(mode=mode) for mode in ("mock", "replay", "live")]
        self.assertEqual(len({entry.key for entry in candidates}), 3)
        selected = [self.selected((entry,)) for entry in candidates]
        self.assertEqual(len({entry.envelope.identity.namespace for entry in selected}), 3)
        with self.assertRaises(ValueError):
            self.selected(candidates)
        original, unrelated = candidates[0], candidates[1].dependencies[0]
        manifest, files, key = resign(original, "endpoints.json", canonical_bytes({"keys": [unrelated.key]}), "endpoints_sha256")
        with self.assertRaises(ValueError):
            validate_cache_entry(manifest, files, expected_key=key, dependencies=(unrelated.serialized(),))

    def test_unrelated_same_mode_endpoint_substitution_is_not_candidate_evidence(self):
        original = self.candidate()
        # A valid request/result over identical audio with another seed is still unrelated.
        unrelated = self.candidate(99).dependencies[0]
        manifest, files, key = resign(original, "endpoints.json", canonical_bytes({"keys": [unrelated.key]}), "endpoints_sha256")
        with self.assertRaises(ValueError):
            validate_cache_entry(manifest, files, expected_key=key, dependencies=(unrelated.serialized(),))
        # Unrelated source audio of the same format/horizon is also insufficient.
        audio = dict(original.payloads)["candidate.wav"]
        unrelated = endpoint(audio[:-2] + b"\x13\x00")
        manifest, files, key = resign(original, "endpoints.json", canonical_bytes({"keys": [unrelated.key]}), "endpoints_sha256")
        with self.assertRaises(ValueError):
            validate_cache_entry(manifest, files, expected_key=key, dependencies=(unrelated.serialized(),))

    def test_ordered_multichunk_dependency_inventory_and_operations(self):
        entry = self.candidate(multi=True)
        self.assertEqual(len(entry.dependencies), 2)
        entry.verify()
        payloads = dict(entry.payloads)
        mutations = {
            "candidate.graph.json": ("graph_sha256", lambda d: d["chunks"].reverse()),
            "endpoints.json": ("endpoints_sha256", lambda d: d["keys"].reverse()),
            "reconstruction.json": ("reconstruction_sha256", lambda d: d["chunks"].reverse()),
            "chunk.plan.json": ("plan_sha256", lambda d: d["chunks"][1].update(core_start_frame=8001)),
            "prompts.json": ("prompts_sha256", lambda d: d["prompts"].reverse()),
        }
        for name, (binding, change) in mutations.items():
            raw = json.loads(payloads[name])
            change(raw)
            with self.subTest(name=name):
                self.assert_invalid(entry, name, raw, binding)
        raw = json.loads(payloads["reconstruction.json"])
        raw["joins"][0]["kind"] = "equal_power"
        self.assert_invalid(entry, "reconstruction.json", raw, "reconstruction_sha256")
        for dependencies in (entry.dependencies[:-1], entry.dependencies + entry.dependencies[:1]):
            with self.assertRaises(ValueError):
                validate_cache_entry(entry.envelope.canonical_bytes(), payloads, expected_key=entry.key,
                                     dependencies=tuple(item.serialized() for item in dependencies))

    def test_graph_source_admission_and_reconstruction_one_field_drift(self):
        entry = self.candidate()
        cases = (
            ("candidate.graph.json", "graph_sha256", lambda d: d.update(source_gate_sha256="0" * 64)),
            ("candidate.graph.json", "graph_sha256", lambda d: d["source"].update(sha256="0" * 64)),
            ("candidate.graph.json", "graph_sha256", lambda d: d["chunks"][0]["decision"].update(admitted=False)),
            ("source.gate.json", "source_gate_sha256", lambda d: d.update(request_sha256="0" * 64)),
            ("source.material.json", "source_material_sha256", lambda d: d.update(source_sha256="0" * 64)),
            ("reconstruction.json", "reconstruction_sha256", lambda d: d.update(plan_sha256="0" * 64)),
            ("reconstruction.json", "reconstruction_sha256", lambda d: d["source"].update(sha256="0" * 64)),
            ("reconstruction.json", "reconstruction_sha256", lambda d: d["output"].update(sha256="0" * 64)),
            ("reconstruction.json", "reconstruction_sha256", lambda d: d["chunks"][0].update(response_sha256="0" * 64)),
            ("reconstruction.json", "reconstruction_sha256", lambda d: d["chunks"][0].update(used_end_frame=15999)),
            ("reconstruction.json", "reconstruction_sha256", lambda d: d.update(channel_policy="downmix")),
            ("candidate.admission.json", "admission_sha256", lambda d: d.update(graph_sha256="0" * 64)),
        )
        for name, binding, mutation in cases:
            with self.subTest(name=name, mutation=mutation):
                raw = json.loads(dict(entry.payloads)[name])
                mutation(raw)
                self.assert_invalid(entry, name, raw, binding)

    def test_every_candidate_and_selection_file_fails_closed_when_truncated(self):
        candidate = self.candidate()
        for entry in (candidate, self.selected((candidate,))):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp).resolve()
                path = store_entry(root, entry)
                for name, payload in entry.payloads:
                    with self.subTest(stage=entry.envelope.identity.stage, name=name):
                        (path / name).write_bytes(payload[:-1])
                        with self.assertRaises(ValueError):
                            restore_entry(root, entry.envelope.identity, dependencies=entry.dependencies)
                        self.assertEqual((path / name).read_bytes(), payload[:-1])
                        (path / name).write_bytes(payload)
                for name in ("extra", "malformed", "symlink"):
                    target = path / MANIFEST
                    original = target.read_bytes()
                    if name == "extra":
                        (path / "unexpected").write_bytes(b"private")
                    elif name == "malformed":
                        target.write_bytes(b'{"broken":NaN}\n')
                    else:
                        outside = root / "outside"
                        outside.write_bytes(original)
                        target.unlink()
                        target.symlink_to(outside)
                    with self.assertRaises((ValueError, OSError)):
                        restore_entry(root, entry.envelope.identity, dependencies=entry.dependencies)
                    if name == "extra":
                        (path / "unexpected").unlink()
                    else:
                        target.unlink()
                        target.write_bytes(original)

    def test_selection_cache_restore_never_reenters_producers(self):
        entry = self.candidate(controlled=False)
        selected = self.selected((entry,))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            store_entry(root, selected)
            with patch("aimusic.audio.restyle_scoring.assess_candidate", side_effect=AssertionError("scorer producer")), \
                    patch("aimusic.audio.restyle_scoring.selection_evidence", side_effect=AssertionError("metric producer")), \
                    patch("aimusic.audio.restyle_reconstruction.reconstruct_chunks", side_effect=AssertionError("join producer")):
                self.assertEqual(restore_entry(root, selected.envelope.identity, dependencies=(entry,)), selected)

    def test_native_render_identity_excludes_restyle_policy_and_provider(self):
        from aimusic.audio.render_manifest import render_config_projection as render_config
        base = {"render": {"backend": "simple", "sample_rate": 8000}}
        native = render_config(base)
        self.assertEqual(native, render_config({**base, "restyle": {"provider": "changed", "selection": "changed"}}))


if __name__ == "__main__":
    unittest.main()
