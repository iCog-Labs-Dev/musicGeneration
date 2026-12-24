"""Serialized public cache receipts; no cache paths, provider or DSP access.

Public records retain canonical documents and audio digests, not provider bodies.
This verifies their cross-bindings, not the authenticity of a provider response.
"""
from __future__ import annotations

from typing import Any, Mapping

from aimusic.audio.restyle_cache_validation import (
    CANDIDATE_BINDINGS, INVENTORIES, canonical, digest, fields, integer, sha,
)


def verify_cache_records(record: dict[str, Any], payloads: Mapping[str, bytes]) -> None:
    evidence = record['cache_evidence']
    if not isinstance(evidence, dict) or not 1 <= len(evidence) <= 20000:
        raise ValueError('public cache evidence count outside bound')
    observed = {row['key'] for row in record['cache']}
    if set(evidence) != observed:
        raise ValueError('cache evidence differs from observations')
    for key, row in evidence.items():
        fields(row, ('manifest', 'documents'))
        manifest, documents = row['manifest'], row['documents']
        fields(manifest, ('schema', 'namespace', 'key', 'identity', 'complete', 'outputs'))
        identity = fields(manifest['identity'], ('schema', 'stage', 'mode', 'bindings'))
        stage, mode, bindings = identity['stage'], identity['mode'], identity['bindings']
        if (stage not in INVENTORIES or identity['schema'] != 'aimusic.audio.restyle-cache-identity/1'
                or mode != (None if stage == 'prompt' else record['config']['mode'])
                or manifest['schema'] != f'aimusic.audio.restyle-{stage}-cache/1'
                or manifest['namespace'] != f'restyle-{stage}' + (f'-{mode}' if mode else '') + '-v1'
                or manifest['key'] != key or digest(canonical(identity)) != key or manifest['complete'] is not True):
            raise ValueError('cache manifest identity contradiction')
        if (set(manifest['outputs']) != set(INVENTORIES[stage])
                or set(documents) != {name for name in INVENTORIES[stage] if name.endswith('.json')}):
            raise ValueError('public cache inventory contradiction')
        for ref in manifest['outputs'].values():
            fields(ref, ('sha256', 'size'))
            sha(ref['sha256'])
            integer(ref['size'], 1, 512 * 1024**2)
        for name, value in documents.items():
            payload = canonical(value)
            if manifest['outputs'][name] != {'sha256': digest(payload), 'size': len(payload)}:
                raise ValueError('cache canonical document changed')
        for value in bindings.values():
            sha(value)
        if (bindings['implementation_sha256'] != record['implementation_sha256']
                or bindings['runtime_sha256'] != record['source_gate']['runtime_sha256']):
            raise ValueError('cache implementation/runtime identity differs')
        binding_names = {
            'prompt': {'prompt_sha256': 'prompt.json'},
            'endpoint': {'request_sha256': 'request.json', 'result_sha256': 'result.json',
                         'wave_policy_sha256': 'wave.policy.json'},
            'candidate': CANDIDATE_BINDINGS,
            'selection': {'selection_sha256': 'selection.json', 'policy_sha256': 'policy.json',
                          'candidates_sha256': 'candidates.json'},
        }[stage]
        expected = {name: manifest['outputs'][path]['sha256'] for name, path in binding_names.items()}
        expected.update(implementation_sha256=record['implementation_sha256'],
                        runtime_sha256=record['source_gate']['runtime_sha256'])
        if stage == 'endpoint':
            expected['mode_evidence_sha256'] = record['mode_evidence_sha256']
            request, result = documents['request.json'], documents['result.json']
            if (manifest['outputs']['source.wav'] != {'sha256': request['source_sha256'], 'size': request['source_size']}
                    or result['response'] is None
                    or manifest['outputs']['response.wav'] != {'sha256': result['response']['sha256'],
                                                               'size': result['response']['size']}):
                raise ValueError('cache endpoint audio custody changed')
        if bindings != expected:
            raise ValueError('cache bindings contradict canonical evidence')
    for row in record['cache']:
        if (digest(canonical(row['bindings'])) != row['lookup_sha256']
                or row['bindings']['stage'] != row['stage']
                or evidence[row['key']]['manifest']['identity']['stage'] != row['stage']):
            raise ValueError('cache lookup observation changed')
    for observation in record['cache']:
        docs = evidence[observation['key']]['documents']
        common = {'implementation': record['implementation_sha256'], 'runtime': record['source_gate']['runtime_sha256']}
        stage = observation['stage']
        if stage == 'prompt':
            expected_lookup = {'stage': stage, 'prompt': digest(canonical(docs['prompt.json'])),
                               'implementation': record['implementation_sha256']}
        elif stage == 'endpoint':
            expected_lookup = {'stage': stage, 'request': digest(canonical(docs['request.json'])),
                               **common, 'mode_evidence': record['mode_evidence_sha256']}
        elif stage == 'candidate':
            expected_lookup = {'stage': stage, 'graph': digest(canonical(docs['candidate.graph.json'])),
                               'reconstruction': digest(canonical(docs['reconstruction.json'])),
                               'endpoints': docs['endpoints.json']['keys'], **common}
        else:
            costs = {c['candidate_sha256']: c['reserved_usd'] for c in docs['candidates.json']['candidates']}
            expected_lookup = {'stage': stage, 'candidates': sorted(costs), 'costs': costs,
                               'roles': docs['candidates.json']['required_roles'],
                               'policy': record['config']['selection'],
                               'completion': record['selection']['completion_reason']}
        if observation['bindings'] != expected_lookup:
            raise ValueError('cache observation is not semantically bound to its evidence')
    results = {digest(canonical(r)): r for r in record['attempts']}
    planned = {digest(canonical(r['graph'])): r for r in record['graphs']}
    prompts = {digest(canonical(p)): p for r in planned.values() for p in r['prompts']}
    requests = {digest(canonical(q)): q for r in planned.values() for q in r['requests']}
    for item in evidence.values():
        stage = item['manifest']['identity']['stage']
        docs = item['documents']
        if stage == 'prompt' and prompts.get(digest(canonical(docs['prompt.json']))) != docs['prompt.json']:
            raise ValueError('cache prompt is not in planned source graph')
        if stage == 'endpoint':
            if (requests.get(digest(canonical(docs['request.json']))) != docs['request.json']
                    or results.get(digest(canonical(docs['result.json']))) != docs['result.json']):
                raise ValueError('cache endpoint is not in admitted request/attempt graph')
    for candidate in record['candidates']:
        if candidate['state'] != 'passed':
            continue
        cache = evidence[candidate['candidate_key']]
        docs = cache['documents']
        graph = candidate['graph']
        work = planned[digest(canonical(graph))]
        expected_documents = {'source.material.json': work['source_evidence'], 'chunk.plan.json': work['plan'],
                              'prompts.json': {'prompts': work['prompts']}}
        if any(docs[name] != value for name, value in expected_documents.items()):
            raise ValueError('candidate cache differs from retained source/plan/prompt evidence')
        for cached_name, published_name in (('score.targets.json', 'score.targets.json'),
                                            ('source.report.json', 'score.report.json'),
                                            ('score.report.json', 'restyle/' + candidate['report'])):
            if canonical(docs[cached_name]) != payloads[published_name]:
                raise ValueError('candidate cache report differs from verified public report')
        if cache['manifest']['outputs']['source.wav'] != {k: graph['source'][k] for k in ('sha256', 'size')}:
            raise ValueError('candidate cache source audio custody differs')
        admitted = candidate['assessment']
        if cache['manifest']['outputs']['candidate.wav'] != {'sha256': admitted['audio_sha256'], 'size': admitted['audio_size']}:
            raise ValueError('candidate cache audio differs from scored candidate')
        if (docs['candidate.graph.json'] != graph or docs['source.gate.json'] != record['source_gate']
                or docs['candidate.admission.json'] != candidate['assessment']
                or docs['reconstruction.json'] != candidate['reconstruction']
                or docs['endpoints.json'] != {'keys': candidate['endpoint_keys']}):
            raise ValueError('candidate cache differs from admitted public evidence')
        for chunk, endpoint_key in zip(graph['chunks'], candidate['endpoint_keys']):
            endpoint = evidence[endpoint_key]
            request = endpoint['documents']['request.json']
            result = endpoint['documents']['result.json']
            if (digest(canonical(request)) != chunk['request_sha256']
                    or results.get(digest(canonical(result))) != result):
                raise ValueError('candidate cache endpoint differs from admitted attempt')
        if len(candidate['endpoint_keys']) != len(graph['chunks']):
            raise ValueError('candidate endpoint dependency count differs')
    selections = [row['documents'] for row in evidence.values()
                  if row['manifest']['identity']['stage'] == 'selection']
    if len(selections) != 1 or selections[0]['selection.json'] != record['selection'] or selections[0]['candidates.json'] != record['selection_inventory']:
        raise ValueError('selection cache differs from independently verified selection')
