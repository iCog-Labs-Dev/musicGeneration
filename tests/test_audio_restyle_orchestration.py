"""Offline native M3 acceptance; no paid network and no aesthetic claims."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.config import load_audio_config
from aimusic.audio.from_score import from_score
from aimusic.audio.orchestrator import Orchestrator
from aimusic.audio.restyle_verify import verify_run
from aimusic.core.core_types import BeatState, NoteEvent, Score, ScoreSection
from aimusic.core.diagnostics import RunManifest
from aimusic.core.render_package import write_render_package
from aimusic.core.config import EDOConfig
from aimusic.render import render_midi
from aimusic.theory.edo import EDO


def fixture(root: Path):
    score = Score(note_events=tuple(NoteEvent(ton=beat * 480, toff=beat * 480 + (480 if beat == 15 else 360),
                                             h=69 if role == 'lead' else 57, v=.7, track=role)
                                    for role in ('bass', 'lead') for beat in range(16)),
                  ticks_per_beat=480, tempo_bpm=120, sections=(ScoreSection('A', 4, 4, 4),))
    states = tuple(BeatState(0, beat % 4, 2 if beat % 4 == 0 else 0, 0, 0, 0, 0, 0)
                   for beat in range(16))
    midi = root / 'fixture.mid'
    render_midi(score, EDO(EDOConfig(n=12, base_tuning=0)), str(midi))
    import mido
    direct = mido.MidiFile(str(midi))
    for track in direct.tracks:
        if any(m.type == 'pitchwheel' and m.pitch for m in track):
            raise AssertionError('fixture unexpectedly needs pitch bends')
        kept, delay = [], 0
        for message in track:
            delay += message.time
            if message.type not in ('pitchwheel', 'control_change'):
                kept.append(message.copy(time=delay))
                delay = 0
        track[:] = kept
    direct.save(str(midi))
    package = write_render_package(root, score=score, midi_path=midi,
                                   manifest=RunManifest(seed=11, config_dump={'edo': 12}),
                                   path=states, edo=12, run_id='m3-fixture')
    cfg = load_audio_config('m3', restyle_mode='mock').to_dict()
    cfg['stages']['expressivization'] = False
    cfg['render'].update(sample_rate=8000, release_tail_sec=0.0, duration_sec=8.0)
    cfg['restyle']['chunk'].update(max_duration_sec=6.0, overlap_bars=0, seam_on_boundary_lvl=0)
    cfg['search']['max_candidates'] = 8
    cfg['paths']['cache_dir'] = str(root / 'cache')
    cfg['paths']['output_dir'] = str(root / 'output')
    return from_score(package.root), cfg


class RestyleFixture:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.context, self.config = fixture(self.root)
        self.output = self.root / 'output'

    def run_audio(self, name='output'):
        config = deepcopy(self.config)
        config['paths']['output_dir'] = str(self.root / name)
        with patch.dict(os.environ, {'STABILITY_API_KEY': ''}), \
             patch('socket.create_connection', side_effect=AssertionError('network')), \
             patch('socket.socket.connect', side_effect=AssertionError('network')):
            return Orchestrator(config, self.root / 'cache').run(self.context, output_dir=self.root / name)

class RestyleOrchestrationTests(RestyleFixture, unittest.TestCase):
    def test_native_mock_complete_graph_and_warm_no_provider_or_dsp(self):
        cold = self.run_audio()
        receipt = verify_run(cold)
        self.assertEqual(receipt['mode'], 'mock')
        record = json.loads((cold / 'restyle.json').read_bytes())
        self.assertEqual({r['role'] for r in record['selection']['selected']}, {'bass', 'lead'})
        self.assertEqual(record['budget']['calls_used'], 4)
        self.assertTrue(all(len(row['plan']['chunks']) == 2 for row in record['graphs']))
        for row in record['selection_inventory']['candidates']:
            self.assertEqual([m['name'] for m in row['metrics']], ['notes_f1', 'rhythm_f'])
        with patch('aimusic.audio.restyle.stable_audio.StableAudioEndpoint.invoke', side_effect=AssertionError('provider')), \
             patch('aimusic.audio.scoring.graph.produce_report', side_effect=AssertionError('DSP')):
            warm = self.run_audio('warm')
        verify_run(warm)
        for name in ('bass.wav', 'lead.wav'):
            self.assertEqual((cold / 'restyle' / name).read_bytes(), (warm / 'restyle' / name).read_bytes())


class RestyleIntegrationDenialTests(RestyleFixture, unittest.TestCase):

    def assert_no_success(self):
        self.assertFalse((self.output / 'audio.run.json').exists())
        self.assertFalse((self.output / 'restyle.json').exists())
        self.assertEqual(list(self.output.rglob('*.wav')), [])

    def test_source_gate_precedes_all_m3_effects(self):
        with patch('aimusic.audio.scoring.stage.run_scoring', side_effect=ValueError('source gate failed')), \
             patch('aimusic.audio.restyle_index.lookup') as lookup, \
             patch('aimusic.audio.restyle_budget.PersistentBudgetLedger.create') as ledger, \
             patch('aimusic.audio.restyle.stable_audio.StableAudioEndpoint.invoke') as invoke:
            with self.assertRaisesRegex(ValueError, 'source gate'):
                self.run_audio()
        lookup.assert_not_called()
        ledger.assert_not_called()
        invoke.assert_not_called()
        self.assert_no_success()

    def test_zero_budget_and_partial_roles_never_publish(self):
        for budget in (0, 2):
            with self.subTest(budget=budget):
                self.config['budget']['max_endpoint_calls'] = budget
                with self.assertRaises((ValueError, RuntimeError)):
                    self.run_audio('budget-' + str(budget))
                self.assertFalse((self.root / ('budget-' + str(budget)) / 'audio.run.json').exists())

    def test_budget_limited_complete_roles(self):
        self.config['search'].update(seeds=[11, 12], max_candidates=8)
        self.config['budget']['max_endpoint_calls'] = 6
        receipt = verify_run(self.run_audio())
        self.assertEqual(receipt['completion_reason'], 'budget_limited')
        record = json.loads((self.output / 'restyle.json').read_bytes())
        self.assertEqual(record['budget']['calls_used'], 6)
        self.assertEqual(len(record['selection']['selected']), 2)

    def test_destination_conflict_precedes_provider(self):
        self.output.mkdir()
        (self.output / 'keep.txt').write_text('unrelated')
        with patch('aimusic.audio.restyle.stable_audio.StableAudioEndpoint.invoke') as invoke:
            with self.assertRaises(FileExistsError):
                self.run_audio()
        invoke.assert_not_called()
        self.assertEqual((self.output / 'keep.txt').read_text(), 'unrelated')
        self.assert_no_success()

    def test_final_scan_failure_rolls_back_only_owned_files(self):
        from aimusic.audio.restyle_receipt import RestyleRunEvidence
        original = RestyleRunEvidence.verify_published

        def fail(evidence, participants):
            original(evidence, participants)
            (self.output / 'competitor.txt').write_text('do not delete')
            raise ValueError('injected final-scan failure')

        with patch.object(RestyleRunEvidence, 'verify_published', fail):
            with self.assertRaisesRegex(ValueError, 'final-scan'):
                self.run_audio()
        self.assert_no_success()
        self.assertEqual((self.output / 'competitor.txt').read_text(), 'do not delete')

    def test_selected_stem_mutation_is_detected_and_rolled_back(self):
        from aimusic.audio.restyle_receipt import RestyleRunEvidence
        original = RestyleRunEvidence.verify_published

        def mutate(evidence, participants):
            selected = self.output / 'restyle' / 'lead.wav'
            data = bytearray(selected.read_bytes())
            data[-1] ^= 1
            selected.write_bytes(data)
            original(evidence, participants)

        with patch.object(RestyleRunEvidence, 'verify_published', mutate):
            with self.assertRaises(ValueError):
                self.run_audio()
        self.assert_no_success()

    def test_bad_cache_has_no_provider_repair(self):
        self.run_audio()
        record = json.loads((self.output / 'restyle.json').read_bytes())
        endpoints = [row for row in record['cache'] if row['stage'] == 'endpoint']
        # An earlier miss must not invoke anything before a later corrupt hit.
        (self.root / 'cache' / 'restyle-index-v1' / (endpoints[0]['lookup_sha256'] + '.json')).unlink()
        endpoint = self.root / 'cache' / 'restyle-endpoint-mock-v1' / endpoints[-1]['key'] / 'response.wav'
        endpoint.write_bytes(endpoint.read_bytes()[:-1])
        with patch('aimusic.audio.restyle.stable_audio.StableAudioEndpoint.invoke') as invoke:
            with self.assertRaises(ValueError):
                self.run_audio('bad-cache')
        invoke.assert_not_called()
        self.assertFalse((self.root / 'bad-cache' / 'audio.run.json').exists())

    def test_serialized_corruption_matrix_even_with_resealed_inventory(self):
        from aimusic.audio.restyle_cache_validation import canonical, digest
        from aimusic.audio.restyle_verify import verify_payloads
        self.run_audio()
        receipt = json.loads((self.output / 'audio.run.json').read_bytes())
        payloads = {name: (self.output / name).read_bytes() for name in receipt['inventory']}
        changes = [
            lambda r: r['source_gate'].__setitem__('report_sha256', '0' * 64),
            lambda r: r['graphs'][0]['requests'][0].__setitem__('seed', 99),
            lambda r: r['graphs'][0]['plan'].__setitem__('overlap_bars', 1),
            lambda r: r['candidates'][0]['reconstruction']['chunks'][0].__setitem__('core_end_frame', 1),
            lambda r: r['selection']['selected'][0].__setitem__('candidate_sha256', '0' * 64),
            lambda r: r['selection_inventory']['candidates'][0].__setitem__('reserved_usd', 0),
            lambda r: r['budget'].__setitem__('calls_used', 0),
            lambda r: r['budget'].__setitem__('ledger_sha256', '0' * 64),
            lambda r: r['budget']['reservations'][0].__setitem__('request_sha256', next(a['request_sha256'] for a in r['attempts']
                                                                   if a['request_sha256'] != r['budget']['reservations'][0]['request_sha256'])),
            lambda r: r['candidates'][0]['assessment'].__setitem__('claim', 'aesthetic_quality'),
            lambda r: r['cache'][0].__setitem__('hit', True),
            lambda r: r['cache'][0].__setitem__('lookup_sha256', '0' * 64),
            lambda r: r['cache_evidence'][r['cache'][0]['key']]['manifest'].__setitem__('complete', False),
        ]
        for index, change in enumerate(changes):
            with self.subTest(index=index):
                record = json.loads(payloads['restyle.json'])
                change(record)
                bad = {**payloads, 'restyle.json': canonical(record)}
                resealed = deepcopy(receipt)
                resealed['inventory']['restyle.json'] = {'sha256': digest(bad['restyle.json']), 'size': len(bad['restyle.json'])}
                resealed['restyle_sha256'] = digest(bad['restyle.json'])
                with self.assertRaises(ValueError):
                    verify_payloads(canonical(resealed), bad)

    def test_inventory_traversal_is_rejected_before_external_capture(self):
        from aimusic.audio.restyle_cache_validation import canonical
        self.output.mkdir()
        (self.output / 'audio.run.json').write_bytes(canonical({'inventory': {'../secret': {'sha256': '0' * 64, 'size': 1}}}))
        with self.assertRaisesRegex(ValueError, 'unsafe'):
            verify_run(self.output)

    def test_synthetic_cassette_replay_and_unmatched_request_fail_closed(self):
        from aimusic.audio.restyle_cassette import shared_vcr, validate_cassette
        self.config['restyle']['chunk']['max_duration_sec'] = 190.0
        cassette = self.root / 'synthetic.yaml'
        # Only the existing in-process mock transport is recorded, never live mode.
        with shared_vcr(record_mode='once').use_cassette(str(cassette)):
            self.run_audio()
        validate_cassette(cassette)
        self.config['restyle']['mode'] = 'replay'
        self.config['restyle_runtime'] = {'cassette_path': str(cassette)}
        receipt = verify_run(self.run_audio('replay'))
        self.assertEqual(receipt['mode'], 'replay')
        self.config['search']['seeds'] = [12]
        with self.assertRaises(Exception) as raised:
            self.run_audio('unmatched')
        self.assertIn('record mode', str(raised.exception).lower())
        self.assertFalse((self.root / 'unmatched' / 'audio.run.json').exists())

    def test_pre_effect_denial_matrix_has_zero_m3_filesystem_effects(self):
        from copy import copy
        from types import SimpleNamespace
        from aimusic.audio.restyle_planning import plan_candidates
        from aimusic.audio.restyle_stage import run_restyle
        captured = {}

        def capture(source, structure, config):
            captured.update(source=source, structure=structure, graphs=plan_candidates(source, structure, config))
            raise ValueError('stop after private planning')

        with patch('aimusic.audio.restyle_stage.plan_candidates', capture):
            with self.assertRaisesRegex(ValueError, 'stop after'):
                self.run_audio('capture')
        source, structure, graphs = captured['source'], captured['structure'], captured['graphs']
        bad_decision = copy(graphs[0].decisions[0])
        object.__setattr__(bad_decision, 'admitted', False)
        denied = copy(graphs[0])
        object.__setattr__(denied, 'decisions', (bad_decision, *graphs[0].decisions[1:]))
        invalid_plan = copy(graphs[0].plan)
        object.__setattr__(invalid_plan, 'total_frames', invalid_plan.total_frames + 1)
        invalid_graph = copy(graphs[0])
        object.__setattr__(invalid_graph, 'plan', invalid_plan)
        failed_source = copy(source)
        object.__setattr__(failed_source, 'report_bytes', b'{}\n')
        bad_request = copy(graphs[0].requests[0])
        object.__setattr__(bad_request, 'source_sha256', '0' * 64)
        substituted = copy(graphs[0])
        object.__setattr__(substituted, 'requests', (bad_request, *graphs[0].requests[1:]))
        cases = [('denied', source, (denied, *graphs[1:]), 8),
                 ('source', failed_source, graphs, 8),
                 ('plan', source, (invalid_graph, *graphs[1:]), 8),
                 ('chunk', source, (substituted, *graphs[1:]), 8),
                 ('exhausted', source, graphs, 0)]
        for name, supplied, work, budget in cases:
            with self.subTest(name=name):
                private = self.root / name
                private.mkdir()
                config = deepcopy(self.config)
                config['budget']['max_endpoint_calls'] = budget
                runner = SimpleNamespace(config=config, cache_dir=private, cache_hits={}, cache_misses={})
                before = tuple(private.rglob('*'))
                with patch('aimusic.audio.restyle_stage.plan_candidates', return_value=work), \
                     patch('aimusic.audio.restyle_budget.PersistentBudgetLedger.create') as ledger, \
                     patch('aimusic.audio.restyle_index.lookup') as lookup, \
                     patch('aimusic.audio.restyle_index.store') as store, \
                     patch('aimusic.audio.restyle.stable_audio.StableAudioEndpoint.invoke') as endpoint, \
                     patch('aimusic.audio.restyle_stage._write_bound') as staging:
                    with self.assertRaises((ValueError, RuntimeError)):
                        run_restyle(runner, supplied, private, structure)
                for spy in (ledger, lookup, store, endpoint, staging):
                    spy.assert_not_called()
                self.assertEqual(tuple(private.rglob('*')), before)

    def test_plan_rejection_does_not_create_publication_roots(self):
        with patch('aimusic.audio.restyle_stage.plan_candidates', side_effect=ValueError('invalid structural plan')), \
             patch('aimusic.audio.orchestrator.pin_output') as publication, \
             patch('aimusic.audio.restyle_budget.PersistentBudgetLedger.create') as ledger:
            with self.assertRaisesRegex(ValueError, 'structural plan'):
                self.run_audio()
        publication.assert_not_called()
        ledger.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_failed_candidate_keeps_no_endpoint_success_body(self):
        from aimusic.audio.restyle_transport import MockAudioFixture, make_mock_transport
        import io
        import wave

        def wrong_pitch(fixture):
            with wave.open(io.BytesIO(fixture.payload_override), 'rb') as source:
                frames, rate = source.getnframes(), source.getframerate()
            return make_mock_transport(MockAudioFixture(frames=frames, sample_rate=rate, frequency_hz=1760.0))

        with patch('aimusic.audio.restyle_transport.make_mock_transport', wrong_pitch):
            with self.assertRaisesRegex(ValueError, 'candidate'):
                self.run_audio()
        self.assertFalse(self.output.exists())
        self.assertEqual(list((self.root / 'cache').glob('restyle-endpoint-*/*/response.wav')), [])
        diagnostics = list((self.root / 'cache' / 'restyle-assessments-v1').glob('*.json'))
        self.assertEqual(len(diagnostics), 2)
        for path in diagnostics:
            self.assertLess(path.stat().st_size, 65536)
            self.assertIn(json.loads(path.read_bytes())['state'], ('failed', 'invalid'))

    def test_participant_failure_rolls_back_root_and_stems(self):
        from contextlib import contextmanager
        from aimusic.audio.publication import PinnedOutput
        original = PinnedOutput.publication

        @contextmanager
        def fail(output, *args, **kwargs):
            if output.path == self.output / 'restyle':
                raise ValueError('restyle participant failure')
            with original(output, *args, **kwargs) as owners:
                yield owners

        with patch.object(PinnedOutput, 'publication', fail):
            with self.assertRaisesRegex(ValueError, 'participant failure'):
                self.run_audio()
        self.assert_no_success()

    def test_coherent_rebinding_attacks(self):
        from aimusic.audio.restyle_cache_validation import canonical, digest
        from aimusic.audio.restyle_config import RestyleConfig
        from aimusic.audio.restyle_selection import CandidateEvidence, select_candidates
        from aimusic.audio.restyle_verify import verify_payloads
        self.run_audio()
        receipt = json.loads((self.output / 'audio.run.json').read_bytes())
        original = {name: (self.output / name).read_bytes() for name in receipt['inventory']}

        def verify(record, changed=None):
            payloads = {**original, **(changed or {}), 'restyle.json': canonical(record)}
            resealed = deepcopy(receipt)
            resealed['inventory'] = {name: {'sha256': digest(data), 'size': len(data)} for name, data in payloads.items()}
            resealed['restyle_sha256'] = digest(payloads['restyle.json'])
            return verify_payloads(canonical(resealed), payloads)

        record = json.loads(original['restyle.json'])
        inventory = record['selection_inventory']
        for row in inventory['candidates']:
            row['role'] = {'lead': 'bass', 'bass': 'lead'}[row['role']]
        config = RestyleConfig.from_dict(record['config'])
        record['selection'] = select_candidates([CandidateEvidence.from_dict(r) for r in inventory['candidates']],
                                               required_roles=inventory['required_roles'], config=config.selection).to_dict()
        swapped = {'restyle/bass.wav': original['restyle/lead.wav'], 'restyle/lead.wav': original['restyle/bass.wav']}
        with self.assertRaisesRegex(ValueError, 'changed admitted candidate role'):
            verify(record, swapped)

        record = json.loads(original['restyle.json'])
        graph_row = record['graphs'][0]
        old = digest(canonical(graph_row['requests'][0]))
        graph_row['requests'][0]['source_sha256'] = '0' * 64
        new = digest(canonical(graph_row['requests'][0]))
        # Rebind the request and its decision/graph references, not merely a stale hash.
        graph_row['graph']['chunks'][0]['request_sha256'] = new
        graph_row['graph']['chunks'][0]['decision']['request_sha256'] = new
        for entry in record['cache_evidence'].values():
            request = entry['documents'].get('request.json')
            if request and digest(canonical(request)) == old:
                request['source_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'exact original source chunk'):
            verify(record)

        record = json.loads(original['restyle.json'])
        with self.assertRaisesRegex(ValueError, 'unadmitted artifacts'):
            verify(record, {'restyle/failed.wav': original['restyle/lead.wav']})

        record = json.loads(original['restyle.json'])
        reconstruction = record['candidates'][0]['reconstruction']['chunks'][0]
        other = record['candidates'][1]['reconstruction']['chunks'][0]
        for name in ('request_sha256', 'attempt_sha256', 'response_sha256'):
            reconstruction[name] = other[name]
        with self.assertRaisesRegex(ValueError, 'successful attempt'):
            verify(record)

        record = json.loads(original['restyle.json'])
        observation = record['cache'][0]
        observation['bindings']['prompt'] = '0' * 64
        observation['lookup_sha256'] = digest(canonical(observation['bindings']))
        with self.assertRaisesRegex(ValueError, 'semantically bound'):
            verify(record)


    def test_failed_search_point_retains_diagnostic_not_success_cache(self):
        from aimusic.audio.restyle_transport import MockAudioFixture, make_mock_transport
        import io
        import wave
        self.config['restyle']['chunk']['max_duration_sec'] = 190.0
        self.config['search']['seeds'] = [11, 12]
        calls = []

        def response(fixture):
            calls.append(True)
            if len(calls) == 1:
                with wave.open(io.BytesIO(fixture.payload_override), 'rb') as source:
                    frames, rate = source.getnframes(), source.getframerate()
                return make_mock_transport(MockAudioFixture(frames=frames, sample_rate=rate, frequency_hz=1760.0))
            return make_mock_transport(fixture)

        with patch('aimusic.audio.restyle_transport.make_mock_transport', response):
            receipt = verify_run(self.run_audio())
        self.assertEqual(receipt['completion_reason'], 'search_complete')
        record = json.loads((self.output / 'restyle.json').read_bytes())
        self.assertEqual([r['state'] for r in record['candidates']], ['failed', 'passed', 'passed', 'passed'])
        failure = record['candidates'][0]['assessment']
        self.assertEqual(failure['diagnostic'], 'required_fidelity_failed')
        self.assertEqual(len(list((self.root / 'cache').glob('restyle-endpoint-*/*/response.wav'))), 3)
        self.assertEqual(len(list((self.root / 'cache' / 'restyle-assessments-v1').glob('*.json'))), 1)

    def test_native_stage_order_trace(self):
        from contextlib import ExitStack
        from importlib import import_module
        events = []
        names = [('render', 'aimusic.audio.orchestrator', 'Orchestrator._run_stages'),
                 ('source', 'aimusic.audio.scoring.stage', 'run_scoring'),
                 ('plan', 'aimusic.audio.restyle_stage', 'plan_candidates'),
                 ('guard', 'aimusic.audio.restyle_stage', 'invoke_source_with_retries'),
                 ('reserve', 'aimusic.audio.restyle_budget', 'PersistentBudgetLedger.reserve'),
                 ('reconstruct', 'aimusic.audio.restyle_stage', 'reconstruct_chunks'),
                 ('candidate', 'aimusic.audio.restyle_stage', 'assess_candidate'),
                 ('select', 'aimusic.audio.restyle_stage', 'selection_entry'),
                 ('publish', 'aimusic.audio.orchestrator', 'pin_output')]

        def trace(label, original):
            def call(*args, **kwargs):
                events.append(label)
                return original(*args, **kwargs)
            return call

        with ExitStack() as stack:
            for label, module, path in names:
                owner = import_module(module)
                parts = path.split('.')
                for part in parts[:-1]:
                    owner = getattr(owner, part)
                stack.enter_context(patch.object(owner, parts[-1], trace(label, getattr(owner, parts[-1]))))
            self.run_audio()
        self.assertEqual(events[:3], ['render', 'source', 'plan'])
        self.assertEqual(events.count('guard'), 4)
        self.assertEqual(events.count('reserve'), 4)
        self.assertEqual(events.count('reconstruct'), 2)
        self.assertLess(events.index('reconstruct'), events.index('candidate'))
        self.assertLess(max(i for i, e in enumerate(events) if e == 'candidate'), events.index('select'))
        self.assertLess(events.index('select'), events.index('publish'))
        self.assertEqual(events[-3:], ['publish', 'publish', 'publish'])

    def test_orchestrator_denial_preserves_public_filesystem_snapshot(self):
        from aimusic.audio.endpoint_admission import EndpointAdmissionDecision
        public = self.root / 'public'
        public.mkdir()
        (public / 'keep.txt').write_bytes(b'unrelated')
        before = {p.relative_to(public).as_posix(): p.read_bytes() for p in public.rglob('*')}
        cases = [('source', 'aimusic.audio.scoring.stage.run_scoring', ValueError('bad source')),
                 ('plan', 'aimusic.audio.restyle_stage.plan_candidates', ValueError('bad plan')),
                 ('admission', 'aimusic.audio.restyle_planning.evaluate_restyle_admission', None),
                 ('budget', None, None)]
        for name, target, error in cases:
            with self.subTest(name=name):
                from contextlib import ExitStack
                self.config['budget']['max_endpoint_calls'] = 0 if name == 'budget' else 8
                with ExitStack() as stack:
                    if target:
                        stack.enter_context(patch(target, side_effect=error,
                                                  return_value=EndpointAdmissionDecision(False, 'disabled_by_policy', 'unmeasured')))
                    spies = [stack.enter_context(patch(t)) for t in (
                        'aimusic.audio.orchestrator.pin_output',
                        'aimusic.audio.restyle_budget.PersistentBudgetLedger.create',
                        'aimusic.audio.restyle_index.lookup', 'aimusic.audio.restyle_index.store',
                        'aimusic.audio.restyle.stable_audio.StableAudioEndpoint.invoke')]
                    with self.assertRaises((ValueError, RuntimeError)):
                        self.run_audio('public/output')
                for spy in spies:
                    spy.assert_not_called()
                after = {p.relative_to(public).as_posix(): p.read_bytes() for p in public.rglob('*')}
                self.assertEqual(after, before)

    def test_retry_exhaustion_retains_completed_failure_and_best_so_far(self):
        from aimusic.audio.restyle_transport import MockAudioFixture, make_mock_transport
        self.config['restyle']['chunk']['max_duration_sec'] = 190.0
        self.config['restyle']['retry'].update(max_attempts=2, delays_sec=[0.0])
        self.config['search']['seeds'] = [11, 12]
        self.config['budget']['max_endpoint_calls'] = 4
        calls = []

        def transient_last(fixture):
            calls.append(True)
            return make_mock_transport(MockAudioFixture(status_code=503) if len(calls) == 4 else fixture)

        with patch('aimusic.audio.restyle_transport.make_mock_transport', transient_last):
            receipt = verify_run(self.run_audio())
        record = json.loads((self.output / 'restyle.json').read_bytes())
        self.assertEqual(receipt['completion_reason'], 'budget_limited')
        self.assertEqual(record['budget']['calls_used'], 4)
        self.assertEqual(len(record['attempts']), 4)
        self.assertEqual(len([r for r in record['attempts'] if r['error'] is not None]), 1)
        self.assertEqual(len(record['selection']['selected']), 2)
        self.assertEqual(len(list((self.root / 'cache').glob('restyle-endpoint-*/*/response.wav'))), 3)

    def test_retry_success_restores_exact_history_without_provider(self):
        import httpx
        self.config['restyle']['chunk']['max_duration_sec'] = 190.0
        self.config['restyle']['retry'].update(max_attempts=2, delays_sec=[0.0])

        def retry_transport(fixture):
            calls = []

            def handler(request):
                calls.append(True)
                if len(calls) == 1:
                    return httpx.Response(503, json={'message': 'synthetic failure'}, request=request)
                return httpx.Response(200, content=fixture.payload_override,
                                      headers={'content-type': 'audio/wav'}, request=request)
            return httpx.MockTransport(handler)

        with patch('aimusic.audio.restyle_transport.make_mock_transport', retry_transport):
            self.run_audio()
        with patch('aimusic.audio.restyle.stable_audio.StableAudioEndpoint.invoke', side_effect=AssertionError('provider')):
            verify_run(self.run_audio('warm-retry'))
        record = json.loads((self.root / 'warm-retry' / 'restyle.json').read_bytes())
        self.assertEqual(record['budget']['calls_used'], 4)
        self.assertEqual(sorted(r['attempt']['number'] for r in record['attempts']), [1, 1, 2, 2])
