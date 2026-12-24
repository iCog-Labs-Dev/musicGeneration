"""Private M3 source/candidate gates; offline real M2A and corruption controls."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from aimusic.audio.chunking import BarBoundary, plan_chunks
from aimusic.audio.endpoint_admission import EndpointAdmissionPolicy
from aimusic.audio.prompts import PromptFacts, PromptVariant, project_prompt
from aimusic.audio.restyle_admission import classify_source_material, evaluate_restyle_admission
from aimusic.audio.restyle_config import (
    METRIC_DIRECTIONS, METRIC_ORDER, PROVIDER_CONTRACT, SELECTION_POLICY, SelectionConfig,
)
from aimusic.audio.restyle_model import PROVIDER_REQUEST_SCHEMA, PricingEstimate, ProviderRequest
from aimusic.audio.restyle_reconstruction import source_chunk_wav
from aimusic.audio.restyle_scoring import (
    CandidateAssessment, CandidateGraph, SourceScore, assess_candidate, chunk_identity,
    continue_after_source_score, score_source, source_material_evidence, candidate_summary, selection_evidence,
    validate_private_record,
)
from aimusic.audio.restyle_selection import CandidateEvidence, select_candidates
from aimusic.audio.scoring import graph, serialized
from aimusic.audio.scoring.fidelity_model import ScoringRequest, canonical_bytes
from aimusic.audio.scoring.profile import FidelityProfile
from aimusic.audio.scoring.targets import ReferenceTargets, derive_targets
from aimusic.audio.scoring.tuning import ControlledTuningIntent
from tests.test_audio_scoring_graph import ref
from tests.test_audio_scoring_rhythm import wav
from tests.test_audio_scoring_tuning import HZ, RATE, intent, signal, targets


def fixture(*, controlled: bool = False, role: str = 'lead', silence: bool = False,
            duration: float = 2.0) -> tuple[ScoringRequest, ReferenceTargets, dict[str, bytes], dict[str, ControlledTuningIntent]]:
    target = targets(percussion=role == 'drums')
    if role != 'lead':
        target = derive_targets(target.original.midi, roles={0: role})
    hz = HZ if controlled else target.notes[0].expected_hz or 440
    samples = signal(target, hz)[:round(duration * RATE)]
    if silence:
        samples = np.zeros(len(samples))
    audio = wav(samples, subtype='PCM_16')
    request = ScoringRequest(target.renderer_input, (ref('dry.wav', audio, 'audio', role),),
                             ref('render.json', b'{}', 'render_manifest'), FidelityProfile.defaults(),
                             ('score.targets.json', 'score.report.json'))
    inputs = {target.renderer_input.path: target.original.midi.payload, 'dry.wav': audio, 'render.json': b'{}'}
    intents = {'dry.wav': intent(target, hz)} if controlled else {}
    if intents:
        intended = intents['dry.wav']
        inputs[intended.source.path] = canonical_bytes({'intended_hz': intended.frequencies})
    return request, target, inputs, intents


def source_fixture(*, controlled: bool = False, role: str = 'lead') -> SourceScore:
    request, target, inputs, intents = fixture(controlled=controlled, role=role)
    return score_source(request, target, inputs=inputs, source_tracks={'dry.wav': 0}, tuning_intents=intents)


def candidate_fixture(*, controlled: bool = False, role: str = 'lead') -> CandidateGraph:
    source = source_fixture(controlled=controlled, role=role)
    original = source.request.candidates[0]
    plan = plan_chunks((BarBoundary(0, 0, 0), BarBoundary(1, 2 * RATE, 1)),
                       sample_rate=RATE, total_frames=2 * RATE, max_chunk_frames=2 * RATE,
                       overlap_bars=0, seam_on_boundary_lvl=0)
    identity = chunk_identity(source, original.path, plan, 0)
    material = source_material_evidence(source, original.path)
    facts = PromptFacts(original.sha256, 'a' * 64, identity, role, 120, '4/4',
                        None, None, None, 'controlled_microtonal' if controlled else 'direct_12')
    prompt = project_prompt(facts, variant=PromptVariant(0, 'preserve source phrasing'))
    request = ProviderRequest(PROVIDER_REQUEST_SCHEMA, 'stable_audio_a2a', 'stable-audio-2.5', PROVIDER_CONTRACT, 'mock',
                              prompt.positive, prompt.sha256, identity, original.sha256, original.size,
                              1, .2, 2.0, RATE, 1, 2 * RATE, 1024 * 1024, 'wav', PricingEstimate('test', 1, .01))
    decision = evaluate_restyle_admission(EndpointAdmissionPolicy(controlled), material, plan, 0, request)
    return CandidateGraph(source, original.path, classify_source_material(material), plan, (prompt,), (request,), (decision,))


class SourceGateTests(unittest.TestCase):
    def test_source_gate_is_private_complete_and_independently_checked(self):
        with patch.object(serialized, 'validate_score_report', wraps=serialized.validate_score_report) as verifier:
            with TemporaryDirectory() as directory:
                before = tuple(Path(directory).iterdir())
                source = source_fixture()
                self.assertEqual(tuple(Path(directory).iterdir()), before)
        self.assertGreater(verifier.call_count, 0)
        callback = Mock(return_value='scheduled')
        self.assertEqual(continue_after_source_score(source, callback), 'scheduled')
        callback.assert_called_once_with(source)
        self.assertEqual(source.sha256, hashlib.sha256(source.canonical_bytes()).hexdigest())
        restored = SourceScore(source.request, source.targets, source.report_bytes, source.inputs, source.source_tracks)
        self.assertEqual(source.canonical_bytes(), restored.canonical_bytes())
        self.assertNotIn(dict(source.inputs)['dry.wav'], source.canonical_bytes())
        with self.assertRaises(FrozenInstanceError):
            source.report_bytes = b'bad'  # type: ignore[misc]

    def test_failed_unsupported_incomplete_no_activity_never_schedule_effects(self):
        for options in ({'silence': True}, {'role': 'comping'}, {'duration': 1.6}):
            with self.subTest(options=options), TemporaryDirectory() as directory:
                spies = [Mock() for _ in range(6)]  # schedule, endpoint, budget, cache, stage, publish
                request, target, inputs, intents = fixture(**options)
                def effects(source):
                    for spy in spies:
                        spy()
                with self.assertRaises(ValueError):
                    source = score_source(request, target, inputs=inputs, source_tracks={'dry.wav': 0},
                                          tuning_intents=intents)
                    continue_after_source_score(source, effects)
                self.assertFalse(tuple(Path(directory).iterdir()))
                for spy in spies:
                    spy.assert_not_called()

    def test_source_report_corruption_stale_bytes_and_intent_are_rejected(self):
        source = source_fixture(controlled=True)
        for mutate in (
            lambda d: d['artifacts'][0]['metrics'].pop(),
            lambda d: d.update(artifacts=[]),
            lambda d: d['graph']['analyses']['dry.wav']['coverage'].update(state='failed'),
            lambda d: d['runtime'].update(python='wrong'),
            lambda d: d['scorer'].update(source_sha256='0' * 64),
        ):
            raw = source.validate().to_dict()
            mutate(raw)
            with self.assertRaises(ValueError):
                replace(source, report_bytes=canonical_bytes(raw))
        changed = dict(source.inputs)
        changed['dry.wav'] += b'changed'
        with self.assertRaises(ValueError):
            replace(source, inputs=tuple(changed.items()))
        with self.assertRaises(ValueError):
            replace(source, tuning_intents=())
        with self.assertRaises(ValueError):
            replace(source, source_tracks=(('dry.wav', 1),))


class CandidateGateTests(unittest.TestCase):
    def test_complete_candidate_passes_without_a_scalar_or_claim_expansion(self):
        candidate = candidate_fixture()
        payload = dict(candidate.source.inputs)['dry.wav']
        first = assess_candidate(candidate, payload)
        self.assertTrue(first.admitted)
        self.assertEqual(first.to_dict()['claim'], 'bounded_fidelity_admission_only')
        self.assertEqual(tuple(name for name, _, _ in first.metrics), ('notes', 'rhythm'))
        self.assertIsNotNone(first.private_report)
        with patch.object(graph, 'produce_report', side_effect=AssertionError('DSP rerun')):
            restored = assess_candidate(candidate, payload, report_bytes=first.private_report)
        self.assertEqual(first.canonical_bytes(), restored.canonical_bytes())
        self.assertEqual({name for name, _ in first.success_payloads()},
                         {'candidate.wav', 'candidate.report.json', 'candidate.admission.json'})
        text = first.canonical_bytes().decode()
        self.assertNotIn('ranking', first.to_dict())
        self.assertNotIn('perceptual best', text)
        self.assertIn('clap_fad_mastering_recognizability_unmeasured', text)
        self.assertIn('reference_fidelity_not_aesthetic_or_production_quality', text)

    def test_validated_selection_conversion_projects_only_actual_required_metrics(self):
        config = SelectionConfig(SELECTION_POLICY, METRIC_ORDER, METRIC_DIRECTIONS)
        evidence = []
        for role, controlled, names in (
            ('lead', False, ('notes_f1', 'rhythm_f')),
            ('bass', False, ('notes_f1', 'rhythm_f')),
            ('drums', False, ('rhythm_f',)),
            ('lead', True, METRIC_ORDER),
            ('bass', True, METRIC_ORDER),
        ):
            with self.subTest(role=role, controlled=controlled):
                candidate = candidate_fixture(controlled=controlled, role=role)
                passed = assess_candidate(candidate, dict(candidate.source.inputs)['dry.wav'])
                self.assertTrue(passed.admitted)
                with patch.object(graph, 'produce_report', side_effect=AssertionError('DSP rerun')):
                    with patch.object(serialized, 'validate_score_report', wraps=serialized.validate_score_report) as verifier:
                        projected = selection_evidence(passed, reserved_usd=.2, config=config)
                self.assertGreater(verifier.call_count, 0)
                self.assertEqual(projected.candidate_sha256, passed.sha256)
                self.assertEqual(projected.role, role)
                self.assertEqual(projected.reserved_usd, .2)
                self.assertEqual(tuple(metric.name for metric in projected.metrics), names)
                self.assertEqual(tuple(metric.direction for metric in projected.metrics),
                                 tuple(METRIC_DIRECTIONS[METRIC_ORDER.index(name)] for name in names))
                self.assertEqual(tuple(metric.value for metric in projected.metrics),
                                 tuple(value for _, value, _ in passed.metrics))
                self.assertEqual(CandidateEvidence.from_dict(projected.to_dict()), projected)
                if role == 'drums' or (role == 'bass' and not controlled) or (role == 'lead' and controlled):
                    evidence.append(projected)
        selected = select_candidates(evidence, required_roles=('bass', 'drums', 'lead'), config=config)
        self.assertEqual(tuple(row.role for row in selected.selected), ('bass', 'drums', 'lead'))

    def test_selection_conversion_rejects_failed_invalid_and_tampered_assessments(self):
        config = SelectionConfig(SELECTION_POLICY, METRIC_ORDER, METRIC_DIRECTIONS)
        candidate = candidate_fixture(controlled=True)
        passed = assess_candidate(candidate, dict(candidate.source.inputs)['dry.wav'])
        for audio in (b'bad', wav(np.zeros(2 * RATE), subtype='PCM_16')):
            failed = assess_candidate(candidate, audio)
            with self.assertRaises(ValueError):
                selection_evidence(failed, reserved_usd=.2, config=config)
        for field, value in (
            ('private_report', b'{}'), ('private_audio', b'bad'), ('candidate_graph', None),
            ('report_sha256', '0' * 64), ('graph_sha256', '0' * 64),
            ('metrics', passed.metrics[:-1]), ('metrics', passed.metrics[::-1]),
            ('metrics', (*passed.metrics, passed.metrics[-1])),
            ('metrics', (('notes', True, True), *passed.metrics[1:])),
            ('metrics', (('notes', 1.0, 1), *passed.metrics[1:])),
            ('metrics', (('notes', float('nan'), True), *passed.metrics[1:])),
            ('metrics', (('notes', 1.0, False), *passed.metrics[1:])),
            ('metrics', (('notes',),)), ('metrics', None),
        ):
            with self.subTest(field=field, value=value):
                altered = replace(passed)
                object.__setattr__(altered, field, value)
                with self.assertRaises(ValueError):
                    selection_evidence(altered, reserved_usd=.2, config=config)
        for cost in (True, -1, float('nan')):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                selection_evidence(passed, reserved_usd=cost, config=config)
        object.__setattr__(config, 'directions', ('higher', 'higher', 'higher'))
        with self.assertRaises(ValueError):
            selection_evidence(passed, reserved_usd=.2, config=config)

    def test_identity_dependencies_are_downstream_not_native_render_or_selection(self):
        candidate = candidate_fixture()
        changed_request = replace(candidate.requests[0], seed=2)
        material = source_material_evidence(candidate.source, candidate.source_path)
        decision = evaluate_restyle_admission(EndpointAdmissionPolicy(), material, candidate.plan, 0, changed_request)
        changed = replace(candidate, requests=(changed_request,), decisions=(decision,))
        self.assertNotEqual(candidate.sha256, changed.sha256)
        self.assertEqual(candidate.source.sha256, changed.source.sha256)
        self.assertEqual(candidate.source.targets.sha256, changed.source.targets.sha256)
        self.assertEqual(candidate.plan.sha256, changed.plan.sha256)
        self.assertEqual(candidate.prompts, changed.prompts)
        self.assertNotIn('selection', candidate.to_dict())
        self.assertEqual(set(candidate.to_dict()) & {'targets_sha256', 'source_report_sha256',
                         'scorer_sha256', 'runtime_sha256', 'profile_sha256'},
                         {'targets_sha256', 'source_report_sha256', 'scorer_sha256', 'runtime_sha256', 'profile_sha256'})
        self.assertEqual(candidate.canonical_bytes(), replace(candidate).canonical_bytes())
        with self.assertRaises(ValueError):
            replace(candidate, requests=(changed_request,))  # Decision must bind the new request.
        wrong = replace(candidate.requests[0], source_sha256='0' * 64)
        wrong_decision = evaluate_restyle_admission(EndpointAdmissionPolicy(), material, candidate.plan, 0, wrong)
        with self.assertRaisesRegex(ValueError, 'dry bytes'):
            replace(candidate, requests=(wrong,), decisions=(wrong_decision,))

    def test_multichunk_graph_requires_complete_order_and_scores_only_full_stem(self):
        original = candidate_fixture()
        plan = plan_chunks((BarBoundary(0, 0, 0), BarBoundary(1, RATE, 1), BarBoundary(2, 2 * RATE, 1)),
                           sample_rate=RATE, total_frames=2 * RATE, max_chunk_frames=RATE,
                           overlap_bars=0, seam_on_boundary_lvl=1)
        source = original.source
        material = source_material_evidence(source, original.source_path)
        audio = dict(source.inputs)[original.source_path]
        prompts, requests, decisions = [], [], []
        for index in range(2):
            identity = chunk_identity(source, original.source_path, plan, index)
            prompt = project_prompt(replace(original.prompts[0].facts, chunk_id=identity),
                                    variant=original.prompts[0].variant)
            chunk = source_chunk_wav(audio, plan, index, channels=1)
            request = replace(original.requests[0], chunk_sha256=identity, prompt_sha256=prompt.sha256,
                              prompt=prompt.positive, source_sha256=hashlib.sha256(chunk).hexdigest(),
                              source_size=len(chunk), duration_seconds=1, expected_frames=RATE)
            prompts.append(prompt)
            requests.append(request)
            decisions.append(evaluate_restyle_admission(EndpointAdmissionPolicy(), material, plan, index, request))
        candidate = CandidateGraph(source, original.source_path, original.material, plan,
                                   tuple(prompts), tuple(requests), tuple(decisions))
        self.assertNotEqual(candidate.sha256, original.sha256)
        self.assertEqual(candidate.source.sha256, original.source.sha256)
        self.assertTrue(assess_candidate(candidate, audio).admitted)
        with self.assertRaises(ValueError):
            replace(candidate, requests=candidate.requests[:1])
        with self.assertRaises(ValueError):
            replace(candidate, requests=candidate.requests[::-1], decisions=candidate.decisions[::-1])
        self.assertFalse(assess_candidate(candidate, source_chunk_wav(audio, plan, 0, channels=1)).admitted)

    def test_any_nonpassing_or_malformed_metric_blocks_admission(self):
        candidate = candidate_fixture()
        audio = dict(candidate.source.inputs)['dry.wav']
        passed = assess_candidate(candidate, audio)
        assert passed.private_report is not None
        for mutate in (
            lambda d: d['artifacts'][0]['metrics'][0].update(state='failed'),
            lambda d: d['artifacts'][0]['metrics'][0].update(state='unmeasured', value=None, reason='unmeasured'),
            lambda d: d['artifacts'][0]['metrics'][0].update(state='not_applicable', value=None, reason='unsupported'),
            lambda d: d['artifacts'][0]['metrics'][0].update(domain='unsupported'),
            lambda d: d['artifacts'][0]['metrics'][0].update(required=False),
            lambda d: d['artifacts'][0]['metrics'].pop(),
            lambda d: d['graph']['analyses']['candidate.wav']['coverage'].update(state='failed'),
            lambda d: d['aggregate'].update(ranking=1),
            lambda d: d['profile']['floors'].update(rhythm_f=0),
            lambda d: d['runtime'].update(numpy='unknown'),
        ):
            import json
            raw = json.loads(passed.private_report)
            mutate(raw)
            result = assess_candidate(candidate, audio, report_bytes=canonical_bytes(raw))
            self.assertFalse(result.admitted)
            self.assertEqual(result.metrics, ())
            with self.assertRaises(ValueError):
                result.success_payloads()

    def test_private_failure_retention_is_bounded_sanitized_and_has_no_success_inventory(self):
        candidate = candidate_fixture()
        silent = wav(np.zeros(2 * RATE), subtype='PCM_16')
        with TemporaryDirectory() as directory:
            failed = assess_candidate(candidate, silent, retain_failed_audio_bytes=len(silent))
            self.assertFalse(failed.admitted)
            self.assertEqual(failed.state, 'failed')
            self.assertEqual(failed.private_audio, silent)
            self.assertEqual(failed.metrics, ())
            self.assertFalse(tuple(Path(directory).iterdir()))
            with self.assertRaises(ValueError):
                failed.success_payloads()
        self.assertNotIn(silent, failed.canonical_bytes())
        self.assertNotIn('RIFF', repr(failed))
        dropped = assess_candidate(candidate, silent, retain_failed_audio_bytes=len(silent) - 1)
        self.assertIsNone(dropped.private_audio)
        invalid = assess_candidate(candidate, b'Authorization: Bearer private-secret')
        self.assertEqual(invalid.diagnostic, 'invalid_candidate_evidence')
        self.assertNotIn(b'private-secret', invalid.canonical_bytes())
        self.assertIsNone(invalid.private_report)
        self.assertIsNone(invalid.private_audio)
        with self.assertRaises(ValueError):
            assess_candidate(candidate, silent, retain_failed_audio_bytes=65 * 1024**2)
        with self.assertRaises(ValueError):
            replace(failed, state='passed', diagnostic='required_fidelity_passed')
        with self.assertRaises(ValueError):
            CandidateAssessment(candidate.sha256, 'a' * 64, 1, None, 'failed', 'Bearer secret', ())

    def test_canonical_receipts_and_cli_summary_keep_bounded_claims(self):
        candidate = candidate_fixture()
        result = assess_candidate(candidate, dict(candidate.source.inputs)['dry.wav'])
        for record in (candidate.source, candidate, result):
            validate_private_record(record.canonical_bytes(), record)
            for altered in (record.canonical_bytes() + b' ', b'{}',
                            record.canonical_bytes().replace(b'"claim":', b'"scalar":1,"claim":')):
                with self.assertRaises(ValueError):
                    validate_private_record(altered, record)
        summary = candidate_summary(result)
        self.assertEqual(summary, 'Candidate passed. Bounded fidelity admission only; aesthetics, recognizability, '
                                  'mastering, CLAP/FAD and production quality remain unmeasured.')
        doc = (Path(__file__).resolve().parents[1] / 'docs/audio-restyle-scoring.md').read_text()
        self.assertIn('bounded fidelity admission only', doc)
        self.assertIn('M2B perceptual ranking remains separate', doc)

    def test_only_complete_reconstruction_horizon_is_scored(self):
        candidate = candidate_fixture()
        audio = wav(signal(candidate.source.targets)[:int(1.6 * RATE)], subtype='PCM_16')
        with patch.object(graph, 'produce_report', side_effect=AssertionError('partial DSP')):
            result = assess_candidate(candidate, audio)
        self.assertEqual(result.state, 'invalid')

    def test_independent_verifier_disagreement_cannot_be_admitted(self):
        candidate = candidate_fixture()
        audio = dict(candidate.source.inputs)['dry.wav']
        passed = assess_candidate(candidate, audio)
        original = serialized.validate_score_report
        def verifier(payload, *args, **kwargs):
            if b'candidate.wav' in payload:
                raise ValueError('secret provider response must never be retained')
            return original(payload, *args, **kwargs)
        with patch.object(serialized, 'validate_score_report', side_effect=verifier):
            result = assess_candidate(candidate, audio, report_bytes=passed.private_report)
        self.assertFalse(result.admitted)
        self.assertNotIn(b'secret provider', result.canonical_bytes())

    def test_controlled_targets_floor_windows_are_exact_and_flattening_fails(self):
        candidate = candidate_fixture(controlled=True)
        audio = dict(candidate.source.inputs)['dry.wav']
        passed = assess_candidate(candidate, audio)
        self.assertTrue(passed.admitted)
        assert passed.private_report is not None
        import json
        dry = json.loads(candidate.source.report_bytes)['artifacts'][0]['metrics'][2]
        returned = json.loads(passed.private_report)['artifacts'][0]['metrics'][2]
        self.assertEqual(dry['floor'], returned['floor'])
        for key in ('config', 'sample_rate'):
            self.assertEqual(dry['observations']['report'][key], returned['observations']['report'][key])
        self.assertEqual([w['window'] for w in dry['observations']['report']['windows']],
                         [w['window'] for w in returned['observations']['report']['windows']])
        flattened = wav(signal(candidate.source.targets, 440 * 2 ** (1 / 12)), subtype='PCM_16')
        failed = assess_candidate(candidate, flattened)
        self.assertEqual(failed.state, 'failed')
        for change in (
            lambda d: d['windows'][0]['window'].update(start_sample=401),
            lambda d: d['windows'][0]['window'].update(name='relabeled'),
            lambda d: d['windows'][0]['window'].update(expected_hz=440),
            lambda d: d['windows'].pop(),
            lambda d: d.update(coverage=.5),
            lambda d: d['config'].update(max_p95_cents=16),
        ):
            raw = json.loads(passed.private_report)
            change(raw['artifacts'][0]['metrics'][2]['observations']['report'])
            result = assess_candidate(candidate, audio, report_bytes=canonical_bytes(raw))
            self.assertFalse(result.admitted)
        raw = json.loads(passed.private_report)
        raw['artifacts'][0]['metrics'][2]['observations']['report'] = None
        self.assertFalse(assess_candidate(candidate, audio, report_bytes=canonical_bytes(raw)).admitted)
        with self.assertRaises(ValueError):
            replace(candidate, material=replace(candidate.material,
                    required_windows=(replace(candidate.material.required_windows[0], name='relabeled'),
                                      candidate.material.required_windows[1])))


if __name__ == '__main__':
    unittest.main()
