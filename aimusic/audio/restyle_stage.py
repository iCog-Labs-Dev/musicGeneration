"""Native private M3 execution. Only the orchestrator may publish these files."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Callable

from aimusic.audio import restyle_index
from aimusic.audio.endpoint_admission import EndpointAdmissionPolicy
from aimusic.audio.restyle_budget import BudgetExhausted, PersistentBudgetLedger
from aimusic.audio.restyle_budget_model import BudgetLimits, micro_usd
from aimusic.audio.restyle_cache import candidate_entry, endpoint_entry, failed_entry, prompt_entry, selection_entry
from aimusic.audio.restyle_cache_validation import canonical, digest, document
from aimusic.audio.restyle_config import RestyleConfig, parse_restyle_config
from aimusic.audio.restyle_model import ProviderAttempt, ProviderError, ProviderResponse, ProviderResult
from aimusic.audio.restyle_planning import plan_candidates
from aimusic.audio.restyle_reconstruction import ReturnedChunk, reconstruct_chunks, source_chunk_wav
from aimusic.audio.restyle_retry import RetryPolicy, invoke_source_with_retries
from aimusic.audio.restyle_scoring import SourceScore, assess_candidate, source_material_evidence
from aimusic.audio.scoring.stage import _write_bound

RECORD_NAME = 'restyle.json'
RECORD_SCHEMA = 'aimusic.audio.restyle-run/1'


def preflight(config: dict[str, Any]) -> RestyleConfig:
    """No I/O effects; authorization errors precede native cache/input capture."""
    effective = parse_restyle_config(config)
    runtime = config.get('restyle_runtime', {})
    if effective.mode == 'live' and (runtime.get('allow_paid') is not True or not os.environ.get('STABILITY_API_KEY', '').strip()):
        raise PermissionError('live restyle requires STABILITY_API_KEY and per-command paid authorization')
    if effective.mode != 'live' and runtime.get('allow_paid'):
        raise ValueError('offline restyle forbids paid authorization')
    cassette = runtime.get('cassette_path')
    if (effective.mode == 'replay') != bool(cassette):
        raise ValueError('only replay requires an explicit cassette')
    if cassette:
        from aimusic.audio.restyle_cassette import validate_cassette
        validate_cassette(Path(cassette))
    diagnostic = runtime.get('diagnostic_dir')
    if diagnostic:
        path = Path(diagnostic).expanduser().absolute()
        repository = Path(__file__).resolve().parents[2]
        output = Path(config.get('paths', {}).get('output_dir', 'outputs/audio')).absolute()
        if path.is_relative_to(repository) or path.is_relative_to(output):
            raise ValueError('diagnostic destination must be external to checkout and publication')
    return effective


def _implementation() -> str:
    root = Path(__file__).parent
    names = ('restyle_stage.py', 'restyle_planning.py', 'restyle_scoring.py', 'restyle_reconstruction.py',
             'restyle_source.py', 'restyle_admission.py', 'chunking.py', 'prompts.py',
             'restyle_index.py', 'restyle_cache.py', 'restyle_cache_validation.py', 'restyle/stable_audio.py',
             'restyle_transport.py', 'restyle_model.py', 'restyle_wave.py', 'restyle_retry.py')
    return digest(canonical({name: digest((root / name).read_bytes()) for name in names}))


def _result(raw: dict[str, Any]) -> ProviderResult:
    return ProviderResult(raw['schema'], raw['request_sha256'], ProviderAttempt(**raw['attempt']),
                          None if raw['response'] is None else ProviderResponse(**raw['response']),
                          None if raw['error'] is None else ProviderError(**raw['error']))


@dataclass(frozen=True)
class _RetainingEndpoint:
    """Persist each completed attempt even if the *next* reservation is denied.

    The wrapped adapter still owns guarded admission/reservation. This observer
    retains only its bounded sanitized result, never the response body.
    """

    endpoint: Any
    retain: Callable[[ProviderResult], None]

    def invoke(self, *args: Any, **kwargs: Any) -> tuple[ProviderResult, bytes | None]:
        result, payload = self.endpoint.invoke(*args, **kwargs)
        self.retain(result)
        return result, payload


@dataclass(frozen=True)
class RestyleStage:
    records: bytes
    files: tuple[str, ...]


def run_restyle(runner: Any, source: SourceScore, out: Path, structure: dict[str, Any]) -> RestyleStage:
    """Render/source scoring already passed, but no public success exists yet."""
    source.validate()  # Task 7.1: no M3 lookup, journal or provider effects before this gate.
    config = preflight(runner.config)
    graphs = plan_candidates(source, structure, config)
    # Treat the planner result as untrusted at this effect boundary. Validate the
    # complete work inventory, not only the first request, before mkdir/lookup.
    from aimusic.audio.restyle_admission import evaluate_restyle_admission, validate_source_chunk_wav
    policy = EndpointAdmissionPolicy(config.allow_microtonal_diffusion)
    for graph in graphs:
        graph.validate()
        material = source_material_evidence(source, graph.source_path)
        full_source = dict(source.inputs)[graph.source_path]
        for index, (request, supplied) in enumerate(zip(graph.requests, graph.decisions)):
            supplied.require_admitted()
            submitted = source_chunk_wav(full_source, graph.plan, index, channels=request.channels)
            validate_source_chunk_wav(material, graph.plan, index, request, submitted, full_source_wav=full_source)
            decision = evaluate_restyle_admission(policy, material, graph.plan, index, request)
            decision.require_admitted()
            if decision != supplied:
                raise ValueError('planned admission differs from exact source-bound admission')
    if not graphs:
        raise ValueError('M3 requires a nonempty admitted graph inventory')
    if (config.budget.max_endpoint_calls < 1
            or micro_usd(config.budget.max_usd_estimate, ceiling=False) < micro_usd(graphs[0].requests[0].price.usd)):
        raise BudgetExhausted('restyle budget exhausted before ledger/cache effects')
    runtime = runner.config.get('restyle_runtime', {})
    implementation = _implementation()
    scorer_runtime = source.to_dict()['runtime_sha256']
    mode_evidence = digest(b'mock-identity-transform-v1')
    if config.mode == 'replay':
        mode_evidence = digest(Path(runtime['cassette_path']).read_bytes())
    elif config.mode == 'live':
        mode_evidence = digest(config.provider.contract_version.encode())
    ledger_id = digest(canonical({'config': config.sha256, 'source': source.sha256,
                                 'implementation': implementation, 'mode_evidence': mode_evidence}))
    ledger_parent = Path(runtime.get('diagnostic_dir') or runner.cache_dir) / 'restyle-ledgers-v1'
    from aimusic.audio.restyle_cache import _safe_directory
    _safe_directory(ledger_parent).mkdir(parents=True, exist_ok=True, mode=0o700)
    path = ledger_parent / ledger_id
    limits = BudgetLimits.from_usd(config.budget.max_endpoint_calls, config.budget.max_usd_estimate)
    ledger = (PersistentBudgetLedger(path, ledger_sha256=ledger_id, limits=limits) if path.exists() else
              PersistentBudgetLedger.create(path, ledger_sha256=ledger_id, limits=limits))
    state = ledger.snapshot()
    if state.calls_remaining < 1 or state.micro_usd_remaining < micro_usd(graphs[0].requests[0].price.usd):
        raise BudgetExhausted('restyle budget exhausted before endpoint cache effects')

    def endpoint_binding_for(request: Any) -> dict[str, Any]:
        return {'stage': 'endpoint', 'request': request.sha256, 'implementation': implementation,
                'runtime': scorer_runtime, 'mode_evidence': mode_evidence}

    # Check the entire existing pointer inventory before invoking a missing entry.
    # Re-read on use rather than retaining all potentially large response WAVs.
    for graph in graphs:
        for request in graph.requests:
            restored = restyle_index.lookup(runner.cache_dir, 'endpoint', endpoint_binding_for(request))
            if restored is not None:
                bindings = dict(restored.envelope.identity.bindings)
                if (dict(restored.payloads)['request.json'] != request.canonical_bytes()
                        or bindings['implementation_sha256'] != implementation
                        or bindings['runtime_sha256'] != scorer_runtime
                        or bindings['mode_evidence_sha256'] != mode_evidence):
                    raise ValueError('endpoint pointer target differs from admitted lookup')
    observations: list[dict[str, Any]] = []
    attempts: dict[str, Any] = {}
    candidates: list[dict[str, Any]] = []
    entries = []
    costs = {}
    payloads: dict[str, bytes] = {}
    cache_evidence: dict[str, Any] = {}
    completion = 'search_complete'

    def cached(stage: str, bindings: dict[str, Any], produce: Any, dependencies: Any = ()) -> Any:
        before = dict(bindings)
        entry = restyle_index.lookup(runner.cache_dir, stage, before, dependencies=dependencies)
        hit = entry is not None
        if entry is None:
            entry = produce()
            if stage != 'endpoint':
                restyle_index.store(runner.cache_dir, before, entry)
        counts = runner.cache_hits if hit else runner.cache_misses
        counts['prompts' if stage == 'prompt' else 'restyle'] = counts.get('prompts' if stage == 'prompt' else 'restyle', 0) + 1
        cache_evidence[entry.key] = {
            'manifest': entry.envelope.to_dict(),
            'documents': {name: document(data) for name, data in entry.payloads if name.endswith('.json')},
        }
        observations.append({'stage': stage, 'key': entry.key, 'hit': hit,
                             'lookup_sha256': digest(canonical(before)), 'bindings': before})
        return entry

    for graph in graphs:
        returned, endpoints = [], []
        endpoint_bindings = []
        failed = False
        for index, (prompt, request, decision) in enumerate(zip(graph.prompts, graph.requests, graph.decisions)):
            audio = source_chunk_wav(dict(source.inputs)[graph.source_path], graph.plan, index, channels=request.channels)
            validate_source_chunk_wav(source_material_evidence(source, graph.source_path), graph.plan, index, request,
                                      audio, full_source_wav=dict(source.inputs)[graph.source_path])
            decision.require_admitted()
            state = ledger.snapshot()
            # Exhaustion is checked before endpoint cache lookup, not after HTTP.
            if state.calls_remaining < 1 or state.micro_usd_remaining < micro_usd(request.price.usd):
                completion, failed = 'budget_limited', True
                break
            cached('prompt', {'stage': 'prompt', 'prompt': prompt.sha256, 'implementation': implementation},
                   lambda: prompt_entry(prompt, implementation_sha256=implementation, runtime_sha256=scorer_runtime))
            audio = source_chunk_wav(dict(source.inputs)[graph.source_path], graph.plan, index, channels=request.channels)
            endpoint_binding = endpoint_binding_for(request)

            def invoke() -> Any:
                from aimusic.audio.restyle.stable_audio import StableAudioEndpoint
                from aimusic.audio.restyle_transport import MockAudioFixture, make_mock_transport
                transport = None
                if config.mode == 'mock':
                    transport = make_mock_transport(MockAudioFixture(payload_override=audio))
                elif config.mode == 'replay':
                    from aimusic.audio.restyle_transport import make_replay_transport
                    transport = make_replay_transport()
                endpoint = StableAudioEndpoint(transport=transport, timeout_seconds=config.provider.timeout_sec,
                                               **({'clock': lambda: 0.0} if config.mode != 'live' else {}))
                def retain(result: ProviderResult) -> None:
                    restyle_index.store_result(runner.cache_dir, result.canonical_bytes())
                    attempts[result.attempt.sha256] = result.to_dict()
                    if result.error is not None:
                        entry = failed_entry(request, result, adapter_sha256=implementation,
                                             runtime_sha256=scorer_runtime, mode_evidence_sha256=mode_evidence)
                        restyle_index.store(runner.cache_dir, {**endpoint_binding, 'stage': 'failed',
                                                             'number': result.attempt.number}, entry)
                outcome = invoke_source_with_retries(_RetainingEndpoint(endpoint, retain), request, audio,
                                              source=source_material_evidence(source, graph.source_path),
                                              plan=graph.plan, chunk_index=index,
                                              full_source_wav=dict(source.inputs)[graph.source_path],
                                              admission_policy=EndpointAdmissionPolicy(config.allow_microtonal_diffusion), budget=ledger,
                                              credential=os.environ.get('STABILITY_API_KEY') if config.mode == 'live' else None,
                                              allow_paid=config.mode == 'live' and runtime.get('allow_paid') is True,
                                              policy=RetryPolicy(config.retry.max_attempts, config.retry.retryable_errors,
                                                                 config.retry.delays_sec))
                if outcome.payload is None:
                    raise _CandidateFailed()
                return endpoint_entry(request, outcome.results[-1], audio, outcome.payload,
                                      adapter_sha256=implementation, runtime_sha256=scorer_runtime,
                                      mode_evidence_sha256=mode_evidence,
                                      tolerance_frames=round(config.chunk.duration_tolerance_sec * request.sample_rate))
            try:
                endpoint_cache = cached('endpoint', endpoint_binding, invoke)
            except BudgetExhausted:
                completion, failed = 'budget_limited', True
                break
            except _CandidateFailed:
                failed = True
                break
            endpoint_data = dict(endpoint_cache.payloads)
            result = _result(document(endpoint_data['result.json']))
            attempts[result.attempt.sha256] = result.to_dict()
            for number in range(1, result.attempt.number):
                previous = restyle_index.lookup(runner.cache_dir, 'failed',
                                                {**endpoint_binding, 'stage': 'failed', 'number': number})
                if previous is None:
                    raise ValueError('cached retry history is incomplete')
                sanitized = document(dict(previous.payloads)['result.json'])
                attempt_id = digest(canonical(sanitized['attempt']))
                reservation = next(r for r in ledger.snapshot().reservations if r.attempt_sha256 == attempt_id)
                if reservation.result_sha256 is None:
                    raise ValueError('cached retry has no completed reservation')
                prior = document(restyle_index.load_result(runner.cache_dir, reservation.result_sha256))
                if prior['error']['kind'] != sanitized['error']['kind']:
                    raise ValueError('cached retry diagnostic differs from completed attempt')
                attempts[attempt_id] = prior
            assert result.response is not None
            endpoints.append(endpoint_cache)
            endpoint_bindings.append(endpoint_binding)
            returned.append(ReturnedChunk(index, request, result.response, endpoint_data['response.wav']))
        if failed:
            candidates.append({'graph': graph.to_dict(), 'state': 'incomplete', 'candidate_key': None})
            if completion == 'budget_limited':
                break
            continue
        reconstruction = reconstruct_chunks(dict(source.inputs)[graph.source_path], graph.plan, returned,
                                             channels=graph.requests[0].channels,
                                             tolerance_frames=round(config.chunk.duration_tolerance_sec * graph.plan.sample_rate),
                                             source_evidence=source_material_evidence(source, graph.source_path))
        candidate_binding = {'stage': 'candidate', 'graph': graph.sha256, 'reconstruction': reconstruction.record.sha256,
                             'endpoints': [e.key for e in endpoints], 'implementation': implementation, 'runtime': scorer_runtime}

        def score() -> Any:
            assessment = assess_candidate(graph, reconstruction.payload)
            if not assessment.admitted:
                restyle_index.store_assessment(runner.cache_dir, assessment.canonical_bytes())
                raise _CandidateFailed(assessment.to_dict())
            assert assessment.private_report is not None
            admitted_entry = candidate_entry(reconstruction.payload, source.targets.canonical_bytes(), assessment.private_report,
                                   source.report_bytes, endpoints=endpoints, graph=graph, reconstruction=reconstruction.record,
                                   implementation_sha256=implementation, runtime_sha256=scorer_runtime)
            # Endpoint bodies become success-cache evidence only after complete
            # reconstructed candidate admission and independent entry validation.
            for binding, endpoint_cache in zip(endpoint_bindings, endpoints):
                restyle_index.store(runner.cache_dir, binding, endpoint_cache)
            return admitted_entry
        try:
            entry = cached('candidate', candidate_binding, score, endpoints)
        except _CandidateFailed as failure:
            candidates.append({'graph': graph.to_dict(), 'state': 'failed', 'candidate_key': None,
                               'assessment': failure.assessment})
            continue
        evidence = dict(entry.payloads)
        assessment = assess_candidate(graph, evidence['candidate.wav'], report_bytes=evidence['score.report.json'])
        if not assessment.admitted:
            raise ValueError('restored candidate failed exact source admission')
        entries.append(entry)
        costs[entry.key] = sum(micro_usd(r.request.price.usd) * _result(document(dict(e.payloads)['result.json'])).attempt.number
                              for r, e in zip(returned, endpoints)) / 1_000_000
        name = 'candidate-' + entry.key + '.report.json'
        payloads[name] = evidence['score.report.json']
        candidates.append({'graph': graph.to_dict(), 'state': 'passed', 'candidate_key': entry.key,
                           'assessment': assessment.to_dict(), 'report': name,
                           'reconstruction': reconstruction.record.to_dict(), 'endpoint_keys': [e.key for e in endpoints]})
    roles = sorted({g.source_ref.role or 'unknown' for g in graphs})
    selected = cached('selection', {'stage': 'selection', 'candidates': sorted(costs), 'costs': costs,
                                   'roles': roles, 'policy': config.to_dict()['selection'], 'completion': completion},
                      lambda: selection_entry(entries, reserved_usd=costs, required_roles=roles,
                                              implementation_sha256=implementation, runtime_sha256=scorer_runtime,
                                              completion_reason=completion), entries)
    selection = document(dict(selected.payloads)['selection.json'])
    for row in selection['selected']:
        entry = next(e for e in entries if e.key == row['candidate_sha256'])
        payloads[row['role'] + '.wav'] = dict(entry.payloads)['candidate.wav']
    # Preserve the scorer's exact original inputs as flat, explicitly mapped files.
    inputs = {}
    for index, (name, data) in enumerate(source.inputs):
        target = f'source-{index:03d}.bin'
        payloads[target] = data
        inputs[name] = target
    record = {'schema': RECORD_SCHEMA, 'claim': 'bounded_fidelity_admission_only', 'config': config.to_dict(),
              'source_gate': source.to_dict(), 'source_inputs': inputs, 'structure': structure,
              'graphs': [{'graph': g.to_dict(), 'plan': g.plan.to_dict(),
                          'prompts': [p.to_dict() for p in g.prompts], 'requests': [r.to_dict() for r in g.requests],
                          'source_evidence': source_material_evidence(source, g.source_path).to_dict()}
                         for g in graphs],
              'attempts': [attempts[key] for key in sorted(attempts)], 'candidates': candidates,
              'selection': selection, 'selection_inventory': document(dict(selected.payloads)['candidates.json']),
              'budget': ledger.snapshot().to_dict(), 'cache': observations, 'cache_evidence': cache_evidence, 'mode_evidence_sha256': mode_evidence,
              'implementation_sha256': implementation}
    records = canonical(record)
    if len(records) > 16 * 1024**2 or sum(map(len, payloads.values())) > 512 * 1024**2:
        raise ValueError('restyle evidence exceeds run bounds')
    private = out / 'restyle'
    private.mkdir()
    for name, data in sorted(payloads.items()):
        _write_bound(private / name, data)
    _write_bound(out / RECORD_NAME, records)
    return RestyleStage(records, tuple(sorted(payloads)))


class _CandidateFailed(Exception):
    """Categorical private failure; no arbitrary provider text escapes."""

    def __init__(self, assessment: dict[str, Any] | None = None) -> None:
        super().__init__('candidate did not pass required fidelity')
        self.assessment = assessment
