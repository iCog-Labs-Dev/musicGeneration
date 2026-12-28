"""Canonical budget-limited scheduler fixtures; real private scoring, no network."""
from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from aimusic.audio.chunking import BarBoundary, plan_chunks
from aimusic.audio.endpoint_admission import EndpointAdmissionPolicy
from aimusic.audio.prompts import project_prompt
from aimusic.audio.restyle.stable_audio import StableAudioEndpoint
from aimusic.audio.restyle_admission import evaluate_restyle_admission
from aimusic.audio.restyle_budget import PersistentBudgetLedger
from aimusic.audio.restyle_budget_model import BudgetLimits
from aimusic.audio.restyle_config import (
    METRIC_DIRECTIONS, METRIC_ORDER, SELECTION_POLICY, SearchConfig, SelectionConfig,
)
from aimusic.audio.restyle_model import PROVIDER_RESULT_SCHEMA, ProviderError, ProviderResponse, ProviderResult
from aimusic.audio.restyle_reconstruction import source_chunk_wav
from aimusic.audio.restyle_retry import RetryPolicy
from aimusic.audio.restyle_scheduler import schedule_candidates
from aimusic.audio.restyle_scoring import (
    CandidateGraph, assess_candidate, chunk_identity, score_source, source_material_evidence,
)
from aimusic.audio.restyle_selection import enumerate_search
from aimusic.audio.restyle_transport import make_mock_transport
from aimusic.audio.restyle_wave import encode_pcm16_wav, read_pcm16_wav
from tests.test_audio_restyle_scoring import candidate_fixture, fixture
from tests.test_audio_scoring_rhythm import wav
from tests.test_audio_scoring_tuning import RATE, signal


SELECTION = SelectionConfig(SELECTION_POLICY, METRIC_ORDER, METRIC_DIRECTIONS)
POLICY = EndpointAdmissionPolicy(True)


def candidates(*, seeds=(1, 2, 3), role='lead', chunks=1, controlled=True):
    base = candidate_fixture(controlled=controlled)
    source = base.source
    if role != 'lead':
        request, target, inputs, intents = fixture(role=role, controlled=controlled)
        source = score_source(request, target, inputs=inputs, source_tracks={'dry.wav': 0}, tuning_intents=intents)
    material = source_material_evidence(source, base.source_path)
    plan = plan_chunks(tuple(BarBoundary(i, i * 2 * RATE // chunks, 1) for i in range(chunks + 1)),
                       sample_rate=RATE, total_frames=2 * RATE, max_chunk_frames=2 * RATE // chunks,
                       overlap_bars=0, seam_on_boundary_lvl=1)
    graphs = []
    for seed in seeds:
        prompts, requests, decisions = [], [], []
        for index in range(chunks):
            identity = chunk_identity(source, base.source_path, plan, index)
            prompt = project_prompt(replace(base.prompts[0].facts, source_sha256=source.request.candidates[0].sha256,
                                            role=role, chunk_id=identity), variant=base.prompts[0].variant)
            payload = source_chunk_wav(dict(source.inputs)[base.source_path], plan, index, channels=1)
            request = replace(base.requests[0], seed=seed, prompt=prompt.positive, prompt_sha256=prompt.sha256,
                              chunk_sha256=identity, source_sha256=hashlib.sha256(payload).hexdigest(),
                              source_size=len(payload), duration_seconds=2 / chunks, expected_frames=2 * RATE // chunks)
            prompts.append(prompt)
            requests.append(request)
            decisions.append(evaluate_restyle_admission(POLICY, material, plan, index, request))
        graphs.append(CandidateGraph(source, base.source_path, base.material, plan,
                                     tuple(prompts), tuple(requests), tuple(decisions)))
    return tuple(graphs)


def search_for(graphs, seeds):
    required = {}
    for graph in graphs:
        required.setdefault(graph.source_ref.role, tuple(request.chunk_sha256 for request in graph.requests))
    return enumerate_search(required, SearchConfig((.2,), (0,), seeds, 32))


def assess(graph, chunks):
    # Fixture-only nonoverlapping reconstruction; production reconstruction is
    # deliberately outside this scheduler task and enters through this callback.
    if len(chunks) == 1:
        audio = chunks[0].payload
    else:
        pcm = b''.join(read_pcm16_wav(chunk.payload, sample_rate=RATE, channels=1,
                                     expected_frames=chunk.request.expected_frames, tolerance_frames=0,
                                     max_size=chunk.request.max_response_size)[1] for chunk in chunks)
        audio = encode_pcm16_wav(pcm, sample_rate=RATE, channels=1)
    return assess_candidate(graph, audio)


class EchoEndpoint(StableAudioEndpoint):
    def __init__(self, ledger, *, failures=0, audio=None):
        super().__init__(transport=make_mock_transport())
        self.ledger = ledger
        self.failures = failures
        self.audio = audio
        self.calls = []

    def _invoke_http(self, request, attempt, source_wav, *, credential):
        # Reopen rather than trusting in-memory counters: guard committed first.
        reopened = PersistentBudgetLedger(self.ledger.path, ledger_sha256=self.ledger.ledger_sha256,
                                           limits=self.ledger.limits)
        row = next(row for row in reopened.snapshot().reservations if row.attempt_sha256 == attempt.sha256)
        assert row.status == 'reserved'
        self.calls.append((request.sha256, attempt.number))
        if len(self.calls) <= self.failures:
            error = ProviderError(request.sha256, attempt.sha256, 'server', True, 500, 'HTTP 500: server')
            return ProviderResult(PROVIDER_RESULT_SCHEMA, request.sha256, attempt, None, error), None
        audio = source_wav if self.audio is None else self.audio
        response = ProviderResponse(request.sha256, attempt.sha256, 'audio/wav', len(audio),
                                    hashlib.sha256(audio).hexdigest(), 0)
        return ProviderResult(PROVIDER_RESULT_SCHEMA, request.sha256, attempt, response, None), audio


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def ledger(self, name='ledger', calls=2, usd=.02):
        return PersistentBudgetLedger.create(self.root / name, ledger_sha256='a' * 64,
                                               limits=BudgetLimits.from_usd(calls, usd))

    def run_schedule(self, graphs, ledger, *, endpoint=None, seeds=(1, 2, 3), **options):
        return schedule_candidates(search_for(graphs, seeds), graphs,
                                   required_roles=tuple(sorted({graph.source_ref.role for graph in graphs})),
                                   endpoint=endpoint or EchoEndpoint(ledger), ledger=ledger,
                                   admission_policy=options.pop('admission_policy', POLICY),
                                   selection_config=SELECTION, assess=options.pop('assess', assess), **options)

    def test_call_or_price_exhaustion_keeps_same_deterministic_admitted_best(self):
        graphs = candidates()
        records = []
        for name, calls, usd in (('calls', 2, 1), ('price', 8, .02)):
            with self.subTest(name=name):
                ledger = self.ledger(name, calls, usd)
                endpoint = EchoEndpoint(ledger)
                result = self.run_schedule(tuple(reversed(graphs)), ledger, endpoint=endpoint)
                self.assertEqual(result.completion_reason, 'budget_limited')
                self.assertEqual(result.stop_reason, 'budget_limited')
                self.assertEqual(len(endpoint.calls), 2)
                self.assertEqual(endpoint.calls, [(graph.requests[0].sha256, 1) for graph in graphs[:2]])
                self.assertEqual((result.budget.calls_used, result.budget.charged_micro_usd), (2, 20000))
                self.assertEqual([row.status for row in result.budget.reservations], ['succeeded', 'succeeded'])
                self.assertEqual(result.missing_roles, ())
                self.assertEqual(len(result.admitted), 2)
                self.assertEqual(len(result.winners), 1)
                self.assertIsNotNone(result.selection)
                expected = min(item.candidate_sha256 for item in result.admitted)
                self.assertEqual(result.selection.selected[0].candidate_sha256, expected)
                self.assertEqual(result.winners[0].sha256, expected)
                self.assertNotIn(b'RIFF', result.canonical_bytes())
                records.append(result.selection.canonical_bytes())
        self.assertEqual(*records)
        repeat = self.run_schedule(graphs, self.ledger('repeat', 2, 1))
        self.assertEqual(records[0], repeat.selection.canonical_bytes())

    def test_zero_capacity_is_bounded_no_candidate_without_any_provider_or_score(self):
        graphs = candidates()
        for name, calls, usd in (('no-calls', 0, 1), ('no-price', 10, .009)):
            ledger = self.ledger(name, calls, usd)
            endpoint = EchoEndpoint(ledger)
            scorer = Mock(side_effect=AssertionError('must not score'))
            before = {path.name: path.read_bytes() for path in ledger.path.iterdir()}
            result = self.run_schedule(graphs, ledger, endpoint=endpoint, assess=scorer)
            self.assertEqual((result.completion_reason, result.stop_reason), ('no_candidate', 'budget_limited'))
            self.assertIsNone(result.selection)
            self.assertEqual(result.winners, ())
            self.assertEqual(result.missing_roles, ('lead',))
            self.assertEqual(len(result.visited_points), 1)
            self.assertEqual(endpoint.calls, [])
            scorer.assert_not_called()
            self.assertEqual(before, {path.name: path.read_bytes() for path in ledger.path.iterdir()})
            self.assertEqual(result.budget.calls_used, 0)

    def test_partial_roles_never_return_a_successful_selection(self):
        graphs = candidates(seeds=(1,), role='bass') + candidates(seeds=(1,))
        ledger = self.ledger(calls=1, usd=1)
        result = self.run_schedule(graphs, ledger, seeds=(1,))
        self.assertEqual(result.completion_reason, 'no_candidate')
        self.assertEqual(result.missing_roles, ('lead',))
        self.assertEqual(len(result.admitted), 1)
        self.assertIsNone(result.selection)
        self.assertEqual(result.winners, ())

    def test_all_failed_search_and_budget_limited_failures_are_not_candidates(self):
        graphs = candidates()
        flattened = wav(signal(graphs[0].source.targets, 440 * 2 ** (1 / 12)), subtype='PCM_16')
        for calls, stop in ((2, 'budget_limited'), (3, 'search_complete')):
            ledger = self.ledger(str(calls), calls, 1)
            endpoint = EchoEndpoint(ledger, audio=flattened)
            result = self.run_schedule(graphs, ledger, endpoint=endpoint)
            self.assertEqual((result.completion_reason, result.stop_reason), ('no_candidate', stop))
            self.assertIsNone(result.selection)
            self.assertEqual(result.admitted, ())
            self.assertEqual(result.budget.calls_used, calls)
            self.assertLessEqual(len(result.diagnostics), len(graphs) + 1)
            self.assertNotIn(b'RIFF', result.canonical_bytes())

    def test_every_retry_rechecks_source_and_reserves_before_provider(self):
        graphs = candidates(seeds=(1,))
        ledger = self.ledger(calls=2, usd=.02)
        endpoint = EchoEndpoint(ledger, failures=1)
        with patch('aimusic.audio.restyle_scheduler.evaluate_restyle_admission',
                   wraps=evaluate_restyle_admission) as admission:
            result = self.run_schedule(graphs, ledger, endpoint=endpoint, seeds=(1,), retry_policy=RetryPolicy(2))
        self.assertEqual(admission.call_count, 2)
        self.assertEqual([number for _, number in endpoint.calls], [1, 2])
        self.assertEqual(result.completion_reason, 'search_complete')
        self.assertEqual(result.admitted[0].reserved_usd, .02)
        self.assertEqual([row.status for row in result.budget.reservations], ['failed', 'succeeded'])
        self.assertEqual(result.budget.reservations[1].result_sha256 is not None, True)

    def test_exhaustion_during_retry_retains_charge_without_partial_candidate(self):
        graphs = candidates(seeds=(1,))
        ledger = self.ledger(calls=1, usd=1)
        endpoint = EchoEndpoint(ledger, failures=1)
        scorer = Mock(side_effect=AssertionError('incomplete candidate'))
        result = self.run_schedule(graphs, ledger, endpoint=endpoint, seeds=(1,), assess=scorer,
                                   retry_policy=RetryPolicy(3))
        self.assertEqual(result.completion_reason, 'no_candidate')
        self.assertEqual(result.stop_reason, 'budget_limited')
        self.assertEqual(len(endpoint.calls), 1)
        self.assertEqual(result.budget.charged_micro_usd, 10000)
        self.assertEqual(result.budget.reservations[0].status, 'failed')
        scorer.assert_not_called()

    def test_retry_exhaustion_keeps_an_earlier_winner_and_all_conservative_charges(self):
        graphs = candidates(seeds=(1, 2))
        ledger = self.ledger(calls=2, usd=1)
        endpoint = EchoEndpoint(ledger)
        original = endpoint._invoke_http

        def fail_second(request, attempt, source_wav, *, credential):
            endpoint.failures = 2 if request.seed == 2 else 0
            return original(request, attempt, source_wav, credential=credential)

        with patch.object(endpoint, '_invoke_http', side_effect=fail_second):
            result = self.run_schedule(graphs, ledger, endpoint=endpoint, seeds=(1, 2),
                                       retry_policy=RetryPolicy(3))
        self.assertEqual(result.completion_reason, 'budget_limited')
        self.assertEqual(len(result.admitted), 1)
        self.assertEqual(len(result.winners), 1)
        self.assertEqual(result.winners[0].graph_sha256, graphs[0].sha256)
        self.assertEqual([row.status for row in result.budget.reservations], ['succeeded', 'failed'])
        self.assertEqual(result.budget.charged_micro_usd, 20000)
        self.assertEqual(len(endpoint.calls), 2)

    def test_policy_denial_has_zero_budget_and_no_endpoint_or_score(self):
        graphs = candidates()
        ledger = self.ledger()
        endpoint = EchoEndpoint(ledger)
        scorer = Mock(side_effect=AssertionError('denied source'))
        before = ledger.snapshot().canonical_bytes()
        result = self.run_schedule(graphs, ledger, endpoint=endpoint, assess=scorer,
                                   admission_policy=EndpointAdmissionPolicy(False))
        self.assertEqual(result.completion_reason, 'no_candidate')
        self.assertEqual(endpoint.calls, [])
        self.assertEqual(before, result.budget.canonical_bytes())
        scorer.assert_not_called()

    def test_multichunk_points_follow_enumeration_and_only_complete_graphs_score(self):
        graphs = candidates(seeds=(1, 2), chunks=2)
        for calls, expected in ((2, 'no_candidate'), (3, 'budget_limited'), (4, 'search_complete')):
            ledger = self.ledger(str(calls), calls, 1)
            endpoint = EchoEndpoint(ledger)
            scorer = Mock(wraps=assess)
            result = self.run_schedule(graphs, ledger, endpoint=endpoint, seeds=(1, 2), assess=scorer)
            self.assertEqual(result.completion_reason, expected)
            ordered = [graphs[0].requests[0], graphs[1].requests[0], graphs[0].requests[1], graphs[1].requests[1]]
            self.assertEqual(endpoint.calls, [(request.sha256, 1) for request in ordered[:calls]])
            self.assertEqual(scorer.call_count, max(0, calls - 2))

    def test_invalid_inventory_fails_before_any_effect(self):
        graphs = candidates()
        ledger = self.ledger()
        before = ledger.snapshot().canonical_bytes()
        endpoint = EchoEndpoint(ledger)
        for altered in (graphs[:1], graphs + graphs[:1]):
            with self.assertRaises(ValueError):
                schedule_candidates(search_for(graphs, (1, 2, 3)), altered, required_roles=('lead',), endpoint=endpoint,
                                    ledger=ledger, admission_policy=POLICY, selection_config=SELECTION, assess=assess)
        self.assertEqual(endpoint.calls, [])
        self.assertEqual(before, ledger.snapshot().canonical_bytes())

    def test_direct12_missing_measured_tuning_is_not_filled_in(self):
        graphs = candidates(seeds=(1,), controlled=False)
        result = self.run_schedule(graphs, self.ledger(), seeds=(1,))
        self.assertEqual(result.completion_reason, 'no_candidate')
        self.assertEqual(result.admitted, ())
        self.assertEqual(result.diagnostics[-1][1], 'candidate_not_selectable')


if __name__ == '__main__':
    unittest.main()
