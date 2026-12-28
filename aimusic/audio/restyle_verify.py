"""Read-only M3 evidence verifier. No provider access or scorer DSP execution.

Hashes establish exact custody, not provider authenticity or musical aesthetics.
The M2A serialized verifier recomputes admission from recorded measurements.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from aimusic.audio.inputs import plan_inputs, read_bounded
from aimusic.audio.restyle_cache_validation import (
    canonical, digest, document, fields, integer, sha, validate_prompt, validate_request, validate_result,
)

RECEIPT_SCHEMA = 'aimusic.audio-run/2'
MAX_TOTAL = 768 * 1024**2


def capture(path: Path, limit: int) -> bytes:
    chunks: list[bytes] = []
    observed = read_bounded(plan_inputs(path, limit=limit)[0], write=chunks.append)
    data = b''.join(chunks)
    if observed != (digest(data), len(data)):
        raise ValueError('run capture changed')
    return data


def validate_inventory(receipt: dict[str, Any]) -> dict[str, Any]:
    """Validate all names and aggregate bounds before opening any declared path."""
    inventory = receipt['inventory']
    if not isinstance(inventory, dict) or not 1 <= len(inventory) <= 4096:
        raise ValueError('run output inventory outside bound')
    total = 0
    for name, ref in inventory.items():
        if not isinstance(name, str) or len(name) > 256 or '\x00' in name:
            raise ValueError('unsafe run inventory path')
        parts = Path(name).parts
        if (not parts or len(parts) > 2 or Path(name).is_absolute() or Path(name).as_posix() != name
                or any(p in ('.', '..') or p.startswith('.') for p in parts)
                or (len(parts) == 2 and parts[0] not in ('stems', 'restyle')) or '\\' in name):
            raise ValueError('unsafe run inventory path')
        fields(ref, ('sha256', 'size'))
        sha(ref['sha256'])
        total += integer(ref['size'], 1, 16 * 1024**2 if name.endswith('.json') else 512 * 1024**2)
    if total > MAX_TOTAL:
        raise ValueError('run exceeds aggregate byte bound')
    return inventory


def _passed(report: Any) -> None:
    if report.aggregate.state != 'passed' or report.aggregate.ranking is not None:
        raise ValueError('run requires a complete passing fidelity report')
    for artifact in report.artifacts:
        metrics = [m for m in artifact.metrics if m.required]
        if not metrics or any(m.state != 'passed' or m.value is None for m in metrics):
            raise ValueError('run required metrics are incomplete')


def verify_payloads(receipt_bytes: bytes, payloads: Mapping[str, bytes]) -> dict[str, Any]:
    from aimusic.audio.chunking import ChunkPlan, boundaries_from_structure, plan_chunks
    from aimusic.audio.endpoint_admission import EndpointAdmissionPolicy
    from aimusic.audio.restyle_admission import SourceMaterialEvidence, evaluate_restyle_admission
    from aimusic.audio.restyle_budget_model import BudgetLimits, BudgetSnapshot, micro_usd
    from aimusic.audio.restyle_config import RestyleConfig
    from aimusic.audio.restyle_model import ProviderRequest
    from aimusic.audio.restyle_selection import CandidateEvidence, select_candidates
    from aimusic.audio.scoring.serialized import validate_score_report

    receipt = fields(document(receipt_bytes), ('schema', 'claim', 'mode', 'completion_reason', 'config_sha256',
                                                'restyle_sha256', 'inventory', 'cache_hits', 'cache_misses'))
    if (receipt['schema'] != RECEIPT_SCHEMA or receipt['claim'] != 'bounded_fidelity_admission_only'
            or receipt['mode'] not in ('mock', 'replay', 'live')
            or receipt['completion_reason'] not in ('search_complete', 'budget_limited')):
        raise ValueError('unsupported M3 run receipt')
    inventory = validate_inventory(receipt)
    if set(inventory) != set(payloads):
        raise ValueError('run output inventory differs')
    for name, ref in inventory.items():
        if ref != {'sha256': digest(payloads[name]), 'size': len(payloads[name])}:
            raise ValueError('run artifact digest/size changed')
    record = fields(document(payloads['restyle.json']), ('schema', 'claim', 'config', 'source_gate', 'source_inputs',
                                                       'structure', 'graphs', 'attempts', 'candidates', 'selection',
                                                       'selection_inventory', 'budget', 'cache', 'cache_evidence', 'mode_evidence_sha256',
                                                       'implementation_sha256'))
    if (record['schema'] != 'aimusic.audio.restyle-run/1' or record['claim'] != receipt['claim']
            or digest(payloads['restyle.json']) != receipt['restyle_sha256']):
        raise ValueError('run restyle record changed')
    config = RestyleConfig.from_dict(record['config'])
    if config.sha256 != receipt['config_sha256'] or config.mode != receipt['mode']:
        raise ValueError('run effective configuration changed')
    source_inputs = record['source_inputs']
    if (not isinstance(source_inputs, dict) or not source_inputs
            or source_inputs != {name: f'source-{index:03d}.bin' for index, name in enumerate(sorted(source_inputs))}):
        raise ValueError('source input mapping is not a canonical closed inventory')
    expected_restyle = {'restyle/' + target for target in source_inputs.values()}
    expected_restyle.update('restyle/' + r['role'] + '.wav' for r in record['selection']['selected'])
    expected_restyle.update('restyle/' + r['report'] for r in record['candidates'] if r['state'] == 'passed')
    if {name for name in payloads if name.startswith('restyle/')} != expected_restyle:
        raise ValueError('restyle inventory contains omitted or unadmitted artifacts')
    inputs = {name: payloads['restyle/' + target] for name, target in source_inputs.items()}
    for name, data in inputs.items():
        if name in payloads and payloads[name] != data:
            raise ValueError('published dry evidence differs from scored source capture')
    gate = record['source_gate']
    source = validate_score_report(payloads['score.report.json'], payloads['score.targets.json'], inputs=inputs)
    _passed(source)
    if config.scoring is None or source.request is None or source.profile.to_dict() != config.scoring.to_dict():
        raise ValueError('source profile does not bind effective configuration')
    expected_gate = {'schema': 'aimusic.audio.restyle-source-gate/1', 'claim': receipt['claim'],
                     'request_sha256': source.request.sha256, 'targets_sha256': digest(payloads['score.targets.json']),
                     'report_sha256': digest(payloads['score.report.json']), 'profile_sha256': digest(canonical(source.profile.to_dict())),
                     'scorer_sha256': digest(canonical(source.to_dict()['scorer'])),
                     'runtime_sha256': digest(canonical(source.to_dict()['runtime'])),
                     'inputs': [{'path': name, 'sha256': digest(data), 'size': len(data)} for name, data in sorted(inputs.items())],
                     'source_tracks': {a.path: source.graph['analyses'][a.path]['source_track_index'] for a in source.artifacts},
                     'tuning_intents': {a.path: next(m for m in a.metrics if m.name == 'tuning').to_dict()['observations']['intent']
                                        for a in source.artifacts
                                        if next(m for m in a.metrics if m.name == 'tuning').to_dict()['observations']['intent'] is not None}}
    if gate != expected_gate:
        raise ValueError('source gate receipt contradicts independently verified report')
    source_refs = {r.path: r for r in source.request.candidates}
    graph_map, request_map, graph_rows = {}, {}, {}
    if not 1 <= len(record['graphs']) <= 4096:
        raise ValueError('run graph inventory outside bound')
    structure_inputs = [data for name, data in inputs.items() if name.endswith('/structure.json')]
    if len(structure_inputs) != 1:
        raise ValueError('M3 requires exact original RenderPackage structure')
    import json
    if record['structure'] != json.loads(structure_inputs[0]):
        raise ValueError('run structure differs from original source document')
    for row in record['graphs']:
        fields(row, ('graph', 'plan', 'prompts', 'requests', 'source_evidence'))
        graph = fields(row['graph'], ('schema', 'claim', 'source_gate_sha256', 'source', 'targets_sha256',
                                      'source_report_sha256', 'profile_sha256', 'scorer_sha256',
                                      'runtime_sha256', 'material', 'plan_sha256', 'chunks'))
        if graph['schema'] != 'aimusic.audio.restyle-candidate-graph/1' or graph['claim'] != receipt['claim']:
            raise ValueError('invalid candidate graph schema/claim')
        plan = ChunkPlan.from_dict(row['plan'])
        material = SourceMaterialEvidence.from_dict(row['source_evidence'])
        boundaries = boundaries_from_structure(record['structure']['bar_table'], record['structure']['sections'],
                                               sample_rate=plan.sample_rate, total_frames=plan.total_frames)
        if plan != plan_chunks(boundaries, sample_rate=plan.sample_rate, total_frames=plan.total_frames,
                               max_chunk_frames=round(config.chunk.max_duration_sec * plan.sample_rate),
                               overlap_bars=config.chunk.overlap_bars, seam_on_boundary_lvl=config.chunk.seam_on_boundary_lvl,
                               max_chunks=config.chunk.max_chunks):
            raise ValueError('chunk plan differs from original structure/effective configuration')
        from aimusic.audio.restyle_run_source import validate_run_source
        validate_run_source(row, source, payloads['score.targets.json'], inputs, record['structure'])
        original = source_refs[graph['source']['path']]
        artifact = next(a for a in source.artifacts if a.path == original.path)
        analysis = source.graph['analyses'][original.path]
        if (graph['source'] != original.to_dict() or material.source_sha256 != original.sha256
                or material.role != original.role or material.sample_rate != analysis['pcm']['sample_rate']
                or material.total_frames != analysis['pcm']['frames'] or graph['plan_sha256'] != plan.sha256
                or graph['source_gate_sha256'] != digest(canonical(gate))):
            raise ValueError('candidate graph/source provenance differs')
        for name, value in (('targets_sha256', gate['targets_sha256']), ('source_report_sha256', gate['report_sha256']),
                            ('profile_sha256', gate['profile_sha256']), ('scorer_sha256', gate['scorer_sha256']),
                            ('runtime_sha256', gate['runtime_sha256'])):
            if graph[name] != value:
                raise ValueError('candidate graph changed admitted scoring identity')
        tuning = next(m for m in artifact.metrics if m.name == 'tuning')
        measured = tuning.to_dict()['observations']['report']
        if (None if material.tuning_report is None else material.tuning_report.to_dict()) != measured:
            raise ValueError('candidate material changed measured source tuning')
        from aimusic.audio.restyle_admission import classify_source_material
        if graph['material'] != asdict(classify_source_material(material)):
            # Canonical serialization erases tuples; compare normalized JSON.
            if canonical(graph['material']) != canonical(asdict(classify_source_material(material))):
                raise ValueError('candidate changed material classification')
        if not len(row['requests']) == len(row['prompts']) == len(graph['chunks']) == len(plan.chunks):
            raise ValueError('candidate chunk graph is incomplete')
        for index, (raw, prompt, chunk) in enumerate(zip(row['requests'], row['prompts'], graph['chunks'])):
            validate_request(canonical(raw))
            validate_prompt(canonical(prompt))
            request = ProviderRequest.from_dict(raw)
            if (request.model != config.provider.model or request.contract_version != config.provider.contract_version
                    or request.endpoint != config.endpoints[0] or request.seed not in config.search.seeds
                    or request.strength not in config.search.strength_grid
                    or prompt['variant']['index'] not in config.search.prompt_variants
                    or request.price.usd != config.provider.estimated_usd_per_call
                    or request.price.credits != config.provider.estimated_credits_per_call
                    or request.price.version != config.provider.price_estimate_version
                    or request.max_response_size != config.provider.max_response_bytes):
                raise ValueError('planned request differs from effective provider/search settings')
            decision = evaluate_restyle_admission(EndpointAdmissionPolicy(config.allow_microtonal_diffusion),
                                                  material, plan, index, request)
            decision.require_admitted()
            if (canonical(chunk['decision']) != canonical(asdict(decision)) or chunk['request_sha256'] != request.sha256
                    or request.prompt_sha256 != digest(canonical(prompt)) or chunk['prompt_sha256'] != request.prompt_sha256
                    or chunk['chunk_sha256'] != request.chunk_sha256 or prompt['facts']['chunk_id'] != request.chunk_sha256
                    or prompt['facts']['source_sha256'] != original.sha256 or prompt['facts']['role'] != original.role
                    or prompt['facts']['tuning_class'] != graph['material']['kind']
                    or prompt['facts']['analysis_sha256'] != digest(canonical(record['structure']))
                    or request.mode != config.mode or request.prompt != prompt['positive']):
                raise ValueError('candidate admission/prompt/request chain changed')
            request_map[request.sha256] = raw
        identity = digest(canonical(graph))
        if identity in graph_map:
            raise ValueError('duplicate candidate graph')
        graph_map[identity] = graph
        graph_rows[identity] = row
    from itertools import product
    stems = sorted(source_refs.values(), key=lambda r: (r.role or '', r.path))
    if len({r.role for r in stems}) != len(stems):
        raise ValueError('M3 source roles are ambiguous')
    expected_work = [(ref.path, variant, strength, seed) for ref in stems
                     for variant, strength, seed in product(config.search.prompt_variants,
                                                           config.search.strength_grid, config.search.seeds)]
    actual_work = []
    for row in record['graphs']:
        points = {(p['variant']['index'], r['strength'], r['seed']) for p, r in zip(row['prompts'], row['requests'])}
        if len(points) != 1:
            raise ValueError('candidate chunks disagree on search point')
        actual_work.append((row['graph']['source']['path'], *next(iter(points))))
    if actual_work != expected_work or sum(len(row['requests']) for row in record['graphs']) > config.search.max_candidates:
        raise ValueError('planned inventory differs from complete original-role search')
    budget = BudgetSnapshot.from_dict(record['budget'])
    expected_ledger = digest(canonical({'config': config.sha256, 'source': digest(canonical(gate)),
                                        'implementation': record['implementation_sha256'],
                                        'mode_evidence': record['mode_evidence_sha256']}))
    if budget.ledger_sha256 != expected_ledger:
        raise ValueError('budget ledger differs from exact run identity')
    if budget.limits != BudgetLimits.from_usd(config.budget.max_endpoint_calls, config.budget.max_usd_estimate):
        raise ValueError('run budget limits differ from effective configuration')
    results = {}
    for result in record['attempts']:
        raw_request = request_map[result['request_sha256']]
        validate_result(canonical(result), canonical(raw_request), failed=result['error'] is not None)
        identity = digest(canonical(result['attempt']))
        if identity in results:
            raise ValueError('duplicate run attempt')
        if result['attempt']['number'] > config.retry.max_attempts:
            raise ValueError('attempt exceeds configured retry limit')
        results[identity] = result
    for result in results.values():
        attempt = result['attempt']
        if attempt['number'] > 1:
            previous = results.get(attempt['retry_of_sha256'])
            if (previous is None or previous['request_sha256'] != result['request_sha256']
                    or previous['attempt']['number'] != attempt['number'] - 1
                    or previous['error'] is None or previous['error']['kind'] not in config.retry.retryable_errors):
                raise ValueError('retry has no compatible failed predecessor')
    for reservation in budget.reservations:
        # Reserved ambiguous attempts remain charged and cannot become a success.
        if reservation.no_charge is not None:
            raise ValueError('M3 run receipts do not admit unverified refunds')
        if reservation.price.to_dict() != request_map[reservation.request_sha256]['price']:
            raise ValueError('reservation changed declared price')
        if reservation.status == 'reserved':
            if reservation.attempt_sha256 in results:
                raise ValueError('uncompleted reservation cannot authorize a result')
            continue
        result = results.get(reservation.attempt_sha256)
        if (result is None or reservation.request_sha256 != result['request_sha256']
                or digest(canonical(result)) != reservation.result_sha256
                or reservation.status != ('succeeded' if result['response'] is not None else 'failed')):
            raise ValueError('budget completion differs from retained attempt')
        if reservation.price.to_dict() != request_map[reservation.request_sha256]['price']:
            raise ValueError('budget estimate differs from bound request')
    if set(results) - {r.attempt_sha256 for r in budget.reservations}:
        raise ValueError('provider attempt lacks a prior durable reservation')
    identities = [digest(canonical(row['graph'])) for row in record['candidates']]
    if identities != list(graph_map)[:len(identities)]:
        raise ValueError('candidate outcomes must follow the planned prefix exactly')
    if receipt['completion_reason'] == 'search_complete' and len(identities) != len(graph_map):
        raise ValueError('complete search omitted planned candidates')
    if receipt['completion_reason'] == 'budget_limited':
        if not identities or record['candidates'][-1]['state'] != 'incomplete':
            raise ValueError('budget-limited search lacks its stopping candidate')
        if budget.calls_remaining >= 1 and budget.micro_usd_remaining >= micro_usd(config.provider.estimated_usd_per_call):
            raise ValueError('budget-limited receipt still has capacity')
    passed = {}
    for row in record['candidates']:
        identity = digest(canonical(row['graph']))
        if graph_map.get(identity) != row['graph']:
            raise ValueError('candidate is absent from planned graph')
        if row['state'] not in ('passed', 'failed', 'incomplete'):
            raise ValueError('unknown candidate outcome')
        if row['state'] != 'passed':
            fields(row, ('graph', 'state', 'candidate_key', 'assessment') if row['state'] == 'failed'
                   else ('graph', 'state', 'candidate_key'))
            if row['state'] == 'failed':
                failure = fields(row['assessment'], ('schema', 'claim', 'graph_sha256', 'audio_sha256', 'audio_size',
                                                      'report_sha256', 'state', 'diagnostic', 'metrics', 'limitations'))
                if (failure['schema'] != 'aimusic.audio.restyle-assessment/1' or failure['claim'] != receipt['claim']
                        or failure['graph_sha256'] != identity or failure['metrics'] != []
                        or failure['limitations'] != list(source.limitations)
                        or failure['diagnostic'] != {'failed': 'required_fidelity_failed',
                                                     'invalid': 'invalid_candidate_evidence'}.get(failure['state'])):
                    raise ValueError('invalid sanitized failed assessment')
                sha(failure['audio_sha256'])
                integer(failure['audio_size'], 1, 512 * 1024**2)
                if failure['report_sha256'] is not None:
                    sha(failure['report_sha256'])
            if row['candidate_key'] is not None:
                raise ValueError('failed candidate cannot bind a success key')
            continue
        fields(row, ('graph', 'state', 'candidate_key', 'assessment', 'report', 'reconstruction', 'endpoint_keys'))
        sha(row['candidate_key'])
        if row['candidate_key'] in passed:
            raise ValueError('duplicate admitted candidate identity')
        report_bytes = payloads['restyle/' + row['report']]
        report = validate_score_report(report_bytes, payloads['score.targets.json'])
        _passed(report)
        if row['report'] != 'candidate-' + row['candidate_key'] + '.report.json':
            raise ValueError('candidate report path differs from admitted identity')
        assessment = fields(row['assessment'], ('schema', 'claim', 'graph_sha256', 'audio_sha256', 'audio_size',
                                                'report_sha256', 'state', 'diagnostic', 'metrics', 'limitations'))
        if (assessment['schema'] != 'aimusic.audio.restyle-assessment/1' or assessment['claim'] != receipt['claim']
                or assessment['diagnostic'] != 'required_fidelity_passed'
                or assessment['limitations'] != list(source.limitations)):
            raise ValueError('invalid admitted assessment schema/claim/limitations')
        if report.profile != source.profile or len(report.artifacts) != 1 or report.request is None:
            raise ValueError('candidate changed original profile or inventory')
        ref = report.request.candidates[0]
        graph = row['graph']
        source_path = graph['source']['path']
        if (report.artifacts[0].role != graph['source']['role']
                or report.graph['analyses'][ref.path]['source_track_index'] != gate['source_tracks'][source_path]):
            raise ValueError('candidate changed source track/role')
        before = next(m for a in source.artifacts if a.path == source_path for m in a.metrics if m.name == 'tuning')
        after = next(m for m in report.artifacts[0].metrics if m.name == 'tuning')
        if before.to_dict()['observations']['intent'] != after.to_dict()['observations']['intent'] or before.floor != after.floor:
            raise ValueError('post-restyle tuning changed original intent/floor')
        metrics = [{'name': m.name, 'value': m.value, 'higher_is_better': m.higher_is_better}
                   for m in sorted(report.artifacts[0].metrics, key=lambda m: m.name) if m.required]
        if (assessment['graph_sha256'] != identity or assessment['report_sha256'] != digest(report_bytes)
                or assessment['audio_sha256'] != ref.sha256 or assessment['audio_size'] != ref.size
                or assessment['state'] != 'passed' or assessment['metrics'] != metrics):
            raise ValueError('candidate assessment contradicts serialized report')
        reconstruction = row['reconstruction']
        if (reconstruction['plan_sha256'] != graph['plan_sha256'] or reconstruction['output']['sha256'] != ref.sha256
                or reconstruction['output']['frames'] != graph_rows[identity]['plan']['total_frames']):
            raise ValueError('reconstruction custody differs from candidate')
        planned_chunks = graph_rows[identity]['plan']['chunks']
        if len(reconstruction['chunks']) != len(planned_chunks):
            raise ValueError('reconstruction chunk inventory changed')
        if reconstruction['tolerance_frames'] != round(config.chunk.duration_tolerance_sec * graph_rows[identity]['plan']['sample_rate']):
            raise ValueError('reconstruction tolerance changed')
        for planned, chunk, binding in zip(planned_chunks, reconstruction['chunks'], graph['chunks']):
            if any(chunk[k] != planned[k] for k in ('index', 'source_start_frame', 'source_end_frame', 'core_start_frame', 'core_end_frame')):
                raise ValueError('reconstruction chunk differs from plan')
            result = results.get(chunk['attempt_sha256'])
            if (chunk['request_sha256'] != binding['request_sha256'] or result is None or result['response'] is None
                    or result['request_sha256'] != chunk['request_sha256']
                    or chunk['response_sha256'] != result['response']['sha256']):
                raise ValueError('reconstruction does not bind a successful attempt')
        passed[row['candidate_key']] = (row, report)
    selected_inventory = record['selection_inventory']
    rows = [CandidateEvidence.from_dict(row) for row in selected_inventory['candidates']]
    if set(passed) != {row.candidate_sha256 for row in rows}:
        raise ValueError('selection omits admitted candidates')
    names = {'notes': 'notes_f1', 'rhythm': 'rhythm_f', 'tuning': 'tuning_cents_p95'}
    for row in rows:
        candidate, report = passed[row.candidate_sha256]
        if row.role != candidate['graph']['source']['role'] or row.role != report.artifacts[0].role:
            raise ValueError('selection evidence changed admitted candidate role')
        values = {names[m.name]: m.value for m in report.artifacts[0].metrics if m.required}
        if values != {m.name: m.value for m in row.metrics}:
            raise ValueError('selection fabricates or drops required metrics')
        cost = sum(micro_usd(request_map[c['request_sha256']]['price']['usd']) * results[c['attempt_sha256']]['attempt']['number']
                   for c in candidate['reconstruction']['chunks']) / 1_000_000
        if row.reserved_usd != cost:
            raise ValueError('selection cost differs from reserved attempts')
    selection = select_candidates(rows, required_roles=selected_inventory['required_roles'], config=config.selection,
                                  completion_reason=receipt['completion_reason']).to_dict()
    if selection != record['selection']:
        raise ValueError('selection differs from independently recomputed required metric vector')
    required_roles = sorted({g['source']['role'] for g in graph_map.values()})
    if required_roles != selected_inventory['required_roles']:
        raise ValueError('partial-role success is forbidden')
    for row in selection['selected']:
        selected_request = passed[row['candidate_sha256']][1].request
        assert selected_request is not None
        ref = selected_request.candidates[0]
        if row['role'] != ref.role:
            raise ValueError('selected role differs from admitted report role')
        data = payloads['restyle/' + row['role'] + '.wav']
        candidate = passed[row['candidate_sha256']][0]
        verified = validate_score_report(payloads['restyle/' + candidate['report']], payloads['score.targets.json'],
                                         inputs={**inputs, ref.path: data})
        _passed(verified)
        if (digest(data), len(data)) != (ref.sha256, ref.size):
            raise ValueError('selected stem changed after candidate admission')
    counts: dict[bool, dict[str, int]] = {True: {}, False: {}}
    if not 1 <= len(record['cache']) <= 20000:
        raise ValueError('cache observation inventory outside bound')
    for row in record['cache']:
        fields(row, ('stage', 'key', 'hit', 'lookup_sha256', 'bindings'))
        if row['stage'] not in ('prompt', 'endpoint', 'candidate', 'selection') or type(row['hit']) is not bool:
            raise ValueError('invalid cache observation')
        sha(row['key'])
        sha(row['lookup_sha256'])
        stage = 'prompts' if row['stage'] == 'prompt' else 'restyle'
        counts[row['hit']][stage] = counts[row['hit']].get(stage, 0) + 1
    for hit, name in ((True, 'cache_hits'), (False, 'cache_misses')):
        for stage, number in receipt[name].items():
            if stage not in ('analysis', 'expressivization', 'render', 'scoring', 'prompts', 'restyle'):
                raise ValueError('unknown run cache stage')
            integer(number, 0, 20000)
        if {s: n for s, n in receipt[name].items() if s in ('prompts', 'restyle')} != counts[hit]:
            raise ValueError('cache totals contradict observations')
    from aimusic.audio.restyle_run_cache import verify_cache_records
    verify_cache_records(record, payloads)
    return receipt


def verify_run(root: Path | str) -> dict[str, Any]:
    root = Path(root)
    receipt = capture(root / 'audio.run.json', 1024 * 1024)
    parsed = document(receipt)
    inventory = validate_inventory(parsed)
    payloads = {name: capture(root / name, ref['size']) for name, ref in inventory.items()}
    actual: set[str] = set()
    for path in root.iterdir():
        if path.is_symlink():
            raise ValueError('run inventory forbids symlinks')
        if path.is_dir():
            if path.name not in ('stems', 'restyle'):
                raise ValueError('unexpected run directory')
            actual.update(path.name + '/' + p.name for p in path.iterdir())
        else:
            actual.add(path.name)
    if actual != set(payloads) | {'audio.run.json'}:
        raise ValueError('run has undeclared artifacts')
    return verify_payloads(receipt, payloads)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = verify_run(args.output)
    print('M3 custody and bounded fidelity evidence verified (' + result['mode'] + '). No aesthetic claim.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
