"""Pure native M3 graph construction from privately admitted source evidence."""
from __future__ import annotations

from itertools import product
from typing import Any

from aimusic.audio.chunking import boundaries_from_structure, plan_chunks
from aimusic.audio.endpoint_admission import EndpointAdmissionPolicy
from aimusic.audio.prompts import PromptFacts, PromptTemplate, PromptVariant, project_prompt
from aimusic.audio.restyle_admission import classify_source_material, evaluate_restyle_admission, source_chunk_identity
from aimusic.audio.restyle_config import RestyleConfig
from aimusic.audio.restyle_model import PROVIDER_REQUEST_SCHEMA, PricingEstimate, ProviderRequest, canonical_bytes
from aimusic.audio.restyle_reconstruction import source_chunk_wav
from aimusic.audio.restyle_scoring import CandidateGraph, SourceScore, source_material_evidence
from aimusic.audio.restyle_selection import enumerate_search
from aimusic.audio.restyle_cache_validation import digest

VARIANTS = ('preserve source phrasing', 'clear articulation', 'restrained texture', 'warm texture',
            'dry intimate texture', 'soft articulation', 'bright texture', 'rounded texture')


def plan_candidates(source: SourceScore, structure: dict[str, Any], config: RestyleConfig) -> tuple[CandidateGraph, ...]:
    """Validate *all* plans/requests/admissions before any endpoint or ledger effect.

    M3 requires one supported source stem per role. Same-role multi-stem
    aggregation and ambiguous tempo/meter changes within a chunk fail closed.
    The terminal structural frame must equal the renderer horizon (no guessed tail).
    """
    report = source.validate()
    stems = sorted((r for r in source.request.candidates if dict(source.source_tracks)[r.path] is not None),
                   key=lambda r: (r.role or '', r.path))
    if not stems or len({r.role for r in stems}) != len(stems):
        raise ValueError('M3 requires one independently admitted stem per required role')
    required = {}
    plans = {}
    for ref in stems:
        pcm = report.graph['analyses'][ref.path]['pcm']
        boundaries = boundaries_from_structure(structure['bar_table'], structure['sections'],
                                               sample_rate=pcm['sample_rate'], total_frames=pcm['frames'])
        plan = plan_chunks(boundaries, sample_rate=pcm['sample_rate'], total_frames=pcm['frames'],
                           max_chunk_frames=round(config.chunk.max_duration_sec * pcm['sample_rate']),
                           overlap_bars=config.chunk.overlap_bars,
                           seam_on_boundary_lvl=config.chunk.seam_on_boundary_lvl,
                           max_chunks=config.chunk.max_chunks)
        source_material = source_material_evidence(source, ref.path)
        plans[ref.path] = plan
        required[ref.role or 'unknown'] = [source_chunk_identity(source_material, plan, c.index) for c in plan.chunks]
    enumerate_search(required, config.search)  # Enforce the full role/chunk product, not just one role.
    graphs = []
    for ref in stems:
        plan = plans[ref.path]
        evidence = source_material_evidence(source, ref.path)
        material = classify_source_material(evidence)
        pcm = report.graph['analyses'][ref.path]['pcm']
        for variant, strength, seed in product(config.search.prompt_variants, config.search.strength_grid, config.search.seeds):
            prompts, requests, decisions = [], [], []
            for chunk in plan.chunks:
                identity = source_chunk_identity(evidence, plan, chunk.index)
                start = chunk.source_start_frame / plan.sample_rate
                end = chunk.source_end_frame / plan.sample_rate
                tempos = [row for row in structure['tempo_map'] if row[0] <= start]
                if not tempos or any(start < row[0] < end for row in structure['tempo_map']):
                    raise ValueError('prompt chunk requires one verified tempo')
                meters = [row for row in structure['meter'] if row[0] <= chunk.start_bar]
                if not meters or any(chunk.start_bar < row[0] < chunk.end_bar for row in structure['meter']):
                    raise ValueError('prompt chunk requires one verified meter')
                sections = [row for row in structure['sections'] if row['bars'][0] <= chunk.start_bar
                            and chunk.end_bar <= row['bars'][1]]
                section = sections[0] if len(sections) == 1 else {}
                keys = [row for row in structure.get('key', []) if row[0] <= chunk.start_bar]
                key = str(keys[-1][1]) if keys else None
                facts = PromptFacts(ref.sha256, digest(canonical_bytes(structure)), identity, ref.role or 'unknown',
                                    tempos[-1][1], meters[-1][1], key, section.get('label'),
                                    section.get('tension'), material.kind)
                prompt = project_prompt(facts, variant=PromptVariant(variant, VARIANTS[variant]),
                                        template=PromptTemplate(config.prompts.template_version,
                                                                'no ' + config.prompts.odd_meter_negative))
                if len(prompt.positive) > config.prompts.max_positive_chars or len(prompt.negative) > config.prompts.max_negative_chars:
                    raise ValueError('projected prompt exceeds effective text bounds')
                payload = source_chunk_wav(dict(source.inputs)[ref.path], plan, chunk.index, channels=pcm['channels'])
                frames = chunk.source_end_frame - chunk.source_start_frame
                if len(payload) > config.provider.max_request_bytes:
                    raise ValueError('source chunk exceeds effective provider byte bound')
                if config.mode != 'mock' and frames / plan.sample_rate < config.provider.min_duration_sec:
                    raise ValueError('source chunk is below provider duration minimum')
                assert config.mode is not None
                request = ProviderRequest(PROVIDER_REQUEST_SCHEMA, config.endpoints[0], config.provider.model,
                                          config.provider.contract_version, config.mode, prompt.positive, prompt.sha256,
                                          identity, digest(payload), len(payload), seed, strength, frames / plan.sample_rate,
                                          plan.sample_rate, pcm['channels'], frames, config.provider.max_response_bytes, 'wav',
                                          PricingEstimate(config.provider.price_estimate_version,
                                                          config.provider.estimated_credits_per_call,
                                                          config.provider.estimated_usd_per_call))
                decision = evaluate_restyle_admission(EndpointAdmissionPolicy(config.allow_microtonal_diffusion),
                                                      evidence, plan, chunk.index, request)
                decision.require_admitted()
                prompts.append(prompt)
                requests.append(request)
                decisions.append(decision)
            graphs.append(CandidateGraph(source, ref.path, material, plan, tuple(prompts), tuple(requests), tuple(decisions)))
    return tuple(graphs)
