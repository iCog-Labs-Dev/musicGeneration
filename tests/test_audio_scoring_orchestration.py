"""Synthetic native scoring integration: no synthesis-library certification."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.orchestrator import Orchestrator
from aimusic.audio.run_receipt import AudioRunReceipt
from tests.test_audio_stems import _make_two_pianos_one_bass_midi


class ScoringOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.source = _make_two_pianos_one_bass_midi(self.root / 'source.mid')
        self.config = {'stages': {'analysis': True, 'expressivization': True, 'render': True,
                                  'scoring': True},
                       'render': {'backend': 'simple', 'sample_rate': 8000},
                       'groove': {'spec': {}},
                       'scoring': {'weights': {'rhythm': 1, 'notes': 0, 'tuning': 0},
                                   'floors': {'rhythm_f': 0, 'notes_f1': 0}}}
        self.count = 0

    def run_audio(self, config=None):
        self.count += 1
        runner = Orchestrator(config or self.config, self.root / 'cache')
        out = runner.run(self.source, output_dir=self.root / f'out{self.count}')
        return runner, out

    def test_cold_warm_receipt_and_disabled_render_bytes(self):
        disabled = deepcopy(self.config)
        disabled['stages']['scoring'] = False
        _, baseline = self.run_audio(disabled)
        cold_runner, cold = self.run_audio()
        warm_runner, warm = self.run_audio()
        self.assertEqual(cold_runner.cache_hits, {'analysis': 1, 'expressivization': 1, 'render': 1})
        self.assertEqual(warm_runner.cache_hits['scoring'], 1)
        for name in ('score.targets.json', 'score.report.json', 'render.json'):
            self.assertEqual((cold / name).read_bytes(), (warm / name).read_bytes())
        for path in (baseline / 'stems').iterdir():
            self.assertEqual(path.read_bytes(), (warm / 'stems' / path.name).read_bytes())
        receipt = AudioRunReceipt.from_bytes((warm / 'audio.run.json').read_bytes())
        receipt.verify_references(warm)
        self.assertEqual(receipt.statuses['scoring'], 'passed')
        self.assertEqual(receipt.cache_hits['scoring'], 1)
        self.assertFalse((baseline / 'audio.run.json').exists())
        self.assertEqual({p.name for p in cold.iterdir()}, {p.name for p in baseline.iterdir()} |
                         {'score.targets.json', 'score.report.json', 'audio.run.json'})

    def test_profile_change_invalidates_only_scoring(self):
        _, first = self.run_audio()
        config = deepcopy(self.config)
        config['scoring']['tolerances'] = {'onset_tolerance_sec': .06}
        runner, second = self.run_audio(config)
        self.assertEqual(runner.cache_hits, {'analysis': 1, 'expressivization': 1, 'render': 1})
        self.assertEqual(runner.cache_misses, {'scoring': 1})
        self.assertEqual((first / 'render.json').read_bytes(), (second / 'render.json').read_bytes())
        receipt = AudioRunReceipt.from_bytes((second / 'audio.run.json').read_bytes())
        self.assertEqual(receipt.scoring_config['tolerances']['onset_tolerance_sec'], .06)

    def test_corrupt_warm_cache_fails_without_repair_or_publication(self):
        self.run_audio()
        cache = next((self.root / 'cache/scoring').iterdir())
        report = cache / 'score.report.json'
        report.write_bytes(report.read_bytes() + b' ')
        with self.assertRaises(ValueError):
            self.run_audio()
        self.assertFalse((self.root / 'out2/render.json').exists())
        self.assertFalse((self.root / 'out2/audio.run.json').exists())

    def test_below_floor_and_unmeasured_abort_whole_run(self):
        config = deepcopy(self.config)
        config['scoring'] = {}  # unsupported piano/mix evidence is not admitted
        with self.assertRaises(ValueError):
            self.run_audio(config)
        self.assertEqual(list((self.root / 'out1').rglob('*.json')), [])

    def test_enabled_scoring_requires_render_before_any_cache(self):
        config = deepcopy(self.config)
        config['stages']['render'] = False
        with self.assertRaises(ValueError):
            self.run_audio(config)
        self.assertEqual(list((self.root / 'cache').iterdir()), [])

    def test_collision_preserves_unrelated_files(self):
        out = self.root / 'out1'
        out.mkdir()
        (out / 'score.report.json').write_bytes(b'owned')
        (out / 'other.txt').write_bytes(b'unrelated')
        with self.assertRaises(FileExistsError):
            self.run_audio()
        self.assertEqual(sorted(p.name for p in out.iterdir()), ['other.txt', 'score.report.json'])

    def test_warm_verification_never_reruns_dsp(self):
        self.run_audio()
        with patch('aimusic.audio.scoring.graph.produce_report', side_effect=AssertionError('DSP')):
            self.run_audio()

    def test_exact_manifest_track_bindings(self):
        _, out = self.run_audio()
        index = json.loads((out / 'stems/role_index.json').read_bytes())
        report = json.loads((out / 'score.report.json').read_bytes())
        actual = report['graph']['analyses']
        for row in index['stems']:
            self.assertEqual(actual['stems/' + row['wav']]['source_track_index'], row['source_track_index'])
        self.assertIsNone(actual['stems/' + index['generated']['rough_mix']]['source_track_index'])

    def test_stage_order_and_final_publication_are_explicit(self):
        from aimusic.audio.spine import run_spine
        from aimusic.audio.scoring.graph import produce_report
        from aimusic.audio.publication_posix import PosixWorkspace
        events = []
        real_publish = PosixWorkspace.publish

        def spine(*args, **kwargs):
            events.append('render-start')
            result = run_spine(*args, **kwargs)
            events.append('render-complete')
            return result

        def score(*args, **kwargs):
            events.append('scoring')
            self.assertEqual(events[-2], 'render-complete')
            self.assertFalse((self.root / 'out1/render.json').exists())
            return produce_report(*args, **kwargs)

        def publish(work, private, name, **kwargs):
            if work.root.path == self.root / 'out1':
                events.append('public:' + name)
                self.assertIn('scoring', events)
            return real_publish(work, private, name, **kwargs)

        with patch('aimusic.audio.spine.run_spine', side_effect=spine), \
                patch('aimusic.audio.scoring.graph.produce_report', side_effect=score), \
                patch.object(PosixWorkspace, 'publish', publish):
            self.run_audio()
        self.assertIn('public:audio.run.json', events)

    def test_candidate_and_diff_mutation_after_cache_restore_abort(self):
        from aimusic.audio.cache import restored_entry
        from contextlib import contextmanager
        for name in ('stems/rough_mix.wav', 'source.expressive.mid.diff.json'):
            with self.subTest(name=name):
                self.run_audio()

                @contextmanager
                def changed(source, key, names, **kwargs):
                    with restored_entry(source, key, names, **kwargs) as staging:
                        yield staging
                        target = Path(kwargs['scratch_parent']) / name
                        target.write_bytes(target.read_bytes() + b' ')

                with patch('aimusic.audio.scoring.stage.restored_entry', changed), self.assertRaises(ValueError):
                    self.run_audio()
                out = self.root / f'out{self.count}'
                self.assertFalse((out / 'render.json').exists())
                self.assertFalse((out / 'audio.run.json').exists())

    def test_resigned_report_tamper_is_rejected_semantically(self):
        from aimusic.audio.cache import canonical, output_digests
        self.run_audio()
        cache = next((self.root / 'cache/scoring').iterdir())
        report = json.loads((cache / 'score.report.json').read_bytes())
        report['graph']['analyses']['stems/rough_mix.wav']['coverage']['required_activity_end_sec'] = 0
        (cache / 'score.report.json').write_text(canonical(report))
        manifest = json.loads((cache / 'cache_manifest.json').read_bytes())
        manifest['outputs'] = output_digests(cache, ['score.targets.json', 'score.report.json'])
        (cache / 'cache_manifest.json').write_text(canonical(manifest))
        with self.assertRaises(ValueError):
            self.run_audio()
        self.assertFalse((self.root / 'out2/audio.run.json').exists())

    def test_failure_during_publication_rolls_back_both_roots(self):
        from aimusic.audio.publication_posix import PosixWorkspace
        real_publish = PosixWorkspace.publish
        out = self.root / 'out1'
        out.mkdir()
        (out / 'sentinel').write_bytes(b'unchanged')

        def publish(work, private, name, **kwargs):
            if work.root.path == out / 'stems' and name == 'rough_mix.wav':
                raise OSError('injected publication failure')
            return real_publish(work, private, name, **kwargs)

        with patch.object(PosixWorkspace, 'publish', publish), self.assertRaisesRegex(OSError, 'injected'):
            self.run_audio()
        self.assertEqual([p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()], ['sentinel'])

    def test_final_public_candidate_mutation_rolls_back_success_receipt(self):
        from aimusic.audio.scoring.stage import ScoringEvidence
        real_verify = ScoringEvidence.verify_published
        out = self.root / 'out1'
        done = False

        def verify(evidence, root, owners, stems, stem_owners):
            nonlocal done
            if root.path == out and not done:
                done = True
                candidate = out / 'stems/rough_mix.wav'
                candidate.write_bytes(candidate.read_bytes() + b' ')
            return real_verify(evidence, root, owners, stems, stem_owners)

        with patch.object(ScoringEvidence, 'verify_published', verify), self.assertRaises(ValueError):
            self.run_audio()
        self.assertTrue(done)
        self.assertEqual([p for p in out.rglob('*') if p.is_file()], [])

    def test_scorer_code_change_reuses_upstream_and_misses_scoring(self):
        from aimusic.audio.scoring import graph
        self.run_audio()
        identity = graph.scorer_identity()
        identity['version'] = 2
        with patch.object(graph, 'scorer_identity', return_value=identity):
            runner, _ = self.run_audio()
        self.assertEqual(runner.cache_hits, {'analysis': 1, 'expressivization': 1, 'render': 1})
        self.assertEqual(runner.cache_misses, {'scoring': 1})

    def test_original_tuning_intent_is_score_derived_not_renderer_frequency(self):
        from aimusic.audio.scoring.native_inputs import original_intents
        from aimusic.audio.scoring.targets import OriginalReference, derive_targets
        from tests.test_audio_fidelity_targets import TestFidelityTargets
        package = TestFidelityTargets().package(self.root, edo=19)
        original = OriginalReference.from_package_snapshot(package.root)
        targets = derive_targets(original.midi, original=original)
        index = targets.tracks[0].source_track_index
        intent = original_intents(targets, {'stem.wav': index})['stem.wav']
        self.assertAlmostEqual(intent.frequencies[0][1], 440 * 2 ** ((60 * 12 / 19 - 69) / 12))
        self.assertEqual(intent.source.kind, 'score')
        self.assertNotEqual(intent.frequencies[0][1], targets.notes[0].expected_hz)

    def test_package_and_untransformed_renderer_identity(self):
        from aimusic.audio.from_score import from_score
        from tests.test_audio_fidelity_targets import TestFidelityTargets
        package = TestFidelityTargets().package(self.root)
        config = deepcopy(self.config)
        config['stages']['expressivization'] = False
        runner = Orchestrator(config, self.root / 'cache')
        out = runner.run(from_score(package.root), output_dir=self.root / 'package-out')
        targets = json.loads((out / 'score.targets.json').read_bytes())
        self.assertEqual(targets['original']['kind'], 'render_package')
        self.assertEqual(targets['original']['package_hash'], package.content_hash)
        self.assertEqual(targets['transformations'], [])
        self.assertEqual(targets['renderer_input']['sha256'], targets['original']['midi']['sha256'])
        receipt = AudioRunReceipt.from_bytes((out / 'audio.run.json').read_bytes())
        self.assertEqual(receipt.statuses['expressivization'], 'disabled')
        self.assertEqual(receipt.scoring_config['name'], 'fidelity-v1')

    def test_receipt_counters_are_per_invocation_when_runner_is_reused(self):
        runner = Orchestrator(self.config, self.root / 'cache')
        runner.run(self.source, output_dir=self.root / 'reuse1')
        out = runner.run(self.source, output_dir=self.root / 'reuse2')
        receipt = AudioRunReceipt.from_bytes((out / 'audio.run.json').read_bytes())
        self.assertEqual(dict(receipt.cache_misses), {})
        self.assertEqual(dict(receipt.cache_hits), {'analysis': 1, 'expressivization': 1, 'render': 1, 'scoring': 1})

    def test_late_receipt_collision_preserves_competitor_and_unrelated(self):
        from aimusic.audio.publication_posix import PosixWorkspace
        real_publish = PosixWorkspace.publish
        out = self.root / 'out1'
        out.mkdir()
        (out / 'sentinel').write_bytes(b'unchanged')

        def publish(work, private, name, **kwargs):
            if work.root.path == out and name == 'audio.run.json':
                (out / name).write_bytes(b'other writer')
            return real_publish(work, private, name, **kwargs)

        with patch.object(PosixWorkspace, 'publish', publish), self.assertRaises(FileExistsError):
            self.run_audio()
        files = {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob('*') if p.is_file()}
        self.assertEqual(files, {'sentinel': b'unchanged', 'audio.run.json': b'other writer'})

    def test_same_role_wav_swap_cannot_break_exact_source_binding(self):
        from aimusic.audio.render.stems import render_role_stems

        def swapped(*args, **kwargs):
            result = render_role_stems(*args, **kwargs)
            directory = Path(kwargs['output_dir'])
            index = json.loads((directory / 'role_index.json').read_bytes())
            first, second = index['stems'][:2]
            first['wav'], second['wav'] = second['wav'], first['wav']
            (directory / 'role_index.json').write_text(json.dumps(index))
            return result

        with patch('aimusic.audio.render.stems.render_role_stems', side_effect=swapped), self.assertRaisesRegex(ValueError, 'receipt'):
            self.run_audio()
        self.assertFalse((self.root / 'out1/audio.run.json').exists())

    def test_racing_scoring_cache_winner_is_semantically_checked(self):
        from aimusic.audio.cache import canonical, output_digests
        import shutil
        real_rename = Path.rename
        injected = False

        def race(source, destination):
            nonlocal injected
            destination = Path(destination)
            if source.parent == self.root / 'cache/scoring' and source.name.startswith('.pending-'):
                injected = True
                shutil.copytree(source, destination)
                report = json.loads((destination / 'score.report.json').read_bytes())
                report['aggregate']['state'] = 'failed'
                (destination / 'score.report.json').write_text(canonical(report))
                manifest = json.loads((destination / 'cache_manifest.json').read_bytes())
                manifest['outputs'] = output_digests(destination, ['score.targets.json', 'score.report.json'])
                (destination / 'cache_manifest.json').write_text(canonical(manifest))
                raise FileExistsError('competing winner')
            return real_rename(source, destination)

        with patch.object(Path, 'rename', race), self.assertRaises(ValueError):
            self.run_audio()
        self.assertTrue(injected)
        self.assertFalse((self.root / 'out1/render.json').exists())

    def test_identical_public_decoy_is_not_transaction_ownership(self):
        from aimusic.audio.scoring import publication_evidence
        original = publication_evidence.verify_owned
        out = self.root / 'out1'
        injected = False

        def substituted(root, name, identity, digest, size):
            nonlocal injected
            if root.path == out / 'stems' and name == 'rough_mix.wav' and not injected:
                injected = True
                path = root.path / name
                owned = self.root / 'retained-owned.wav'
                path.rename(owned)
                path.write_bytes(owned.read_bytes())
                try:
                    return original(root, name, identity, digest, size)
                finally:
                    path.unlink()
                    owned.rename(path)
            return original(root, name, identity, digest, size)

        with patch.object(publication_evidence, 'verify_owned', substituted), self.assertRaisesRegex(ValueError, 'ownership'):
            self.run_audio()
        self.assertTrue(injected)
        self.assertEqual([p for p in out.rglob('*') if p.is_file()], [])

    def test_late_root_precommit_failure_rolls_back_stems_too(self):
        from aimusic.audio.publication_posix import PosixWorkspace
        from aimusic.audio.publication_windows import WindowsWorkspace
        out = self.root / 'out1'
        out.mkdir()
        (out / 'sentinel').write_bytes(b'keep')
        (out / 'stems').mkdir()
        (out / 'stems/sentinel').write_bytes(b'keep stem')
        def wrap(real):
            def discard(work):
                real(work)
                if work.root.path == out:
                    raise OSError('late root precommit')
            return discard
        with patch.object(PosixWorkspace, 'discard_staged', wrap(PosixWorkspace.discard_staged)), \
                patch.object(WindowsWorkspace, 'discard_staged', wrap(WindowsWorkspace.discard_staged)), \
                self.assertRaisesRegex(OSError, 'late root precommit'):
            self.run_audio()
        self.assertEqual({p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob('*') if p.is_file()},
                         {'sentinel': b'keep', 'stems/sentinel': b'keep stem'})

    def test_unnamed_raw_and_imported_midi_cold_warm(self):
        import mido
        from aimusic.audio.from_midi import from_midi
        midi = mido.MidiFile(self.source)
        for track in midi.tracks:
            track[:] = [message for message in track if message.type != 'track_name']
        midi.save(self.source)
        self.config['stages']['expressivization'] = False
        for imported in (False, True):
            source = from_midi(self.source) if imported else self.source
            for warm in (False, True):
                runner = Orchestrator(self.config, self.root / f'cache-{imported}')
                out = runner.run(source, output_dir=self.root / f'unnamed-{imported}-{warm}')
                self.assertTrue((out / 'audio.run.json').is_file())
                if warm:
                    self.assertEqual(runner.cache_hits['scoring'], 1)

    def test_read_restore_race_cannot_score_different_rough_mix(self):
        import hashlib
        from aimusic.audio.scoring import stage
        from aimusic.audio.scoring import graph
        original_read = Path.read_bytes
        original_produce = graph.produce_report
        armed = False
        injected = False
        real_retain = stage._retain
        def retain(path):
            nonlocal armed
            item = real_retain(path)
            if path.name == 'rough_mix.wav':
                armed = True
            return item
        def read(path):
            nonlocal injected
            data = original_read(path)
            if armed and path.name == 'rough_mix.wav':
                injected = True
                # Return changed bytes while the named file is already restored.
                return data[:-2] + bytes([data[-2] ^ 1, data[-1]])
            return data
        def produce(request, targets, candidates, **kwargs):
            for candidate in request.candidates:
                if candidate.path == 'stems/rough_mix.wav':
                    self.assertEqual(candidate.sha256, hashlib.sha256(candidates[candidate.path]).hexdigest())
            return original_produce(request, targets, candidates, **kwargs)
        with patch.object(stage, '_retain', retain), patch.object(Path, 'read_bytes', read), \
                patch.object(graph, 'produce_report', produce):
            try:
                _, out = self.run_audio()
            except ValueError:
                self.assertFalse((self.root / 'out1/audio.run.json').exists())
                return
        report = json.loads((out / 'score.report.json').read_bytes())
        wav = original_read(out / 'stems/rough_mix.wav')
        candidate = next(i for i in report['inputs'] if i['path'] == 'stems/rough_mix.wav')
        self.assertEqual(candidate['sha256'], hashlib.sha256(wav).hexdigest(), f'race injected: {injected}')

    def test_every_scoring_capture_compares_actual_payload_to_retained_digest(self):
        import hashlib
        from aimusic.audio.scoring import stage
        from aimusic.audio.from_score import from_score
        from tests.test_audio_fidelity_targets import TestFidelityTargets
        package = TestFidelityTargets().package(self.root)
        source = from_score(package.root)
        real_read = stage.read_bounded
        # Includes candidates, renderer/original MIDI, independent documents,
        # transformation evidence and every class of admission metadata.
        names = ('rough_mix.wav', 'score.mid', 'score.expressive.mid',
                 'score.json', 'structure.json', 'tuning.json', 'manifest.json',
                 'score.reconciliation.json', 'score.expressive.mid.diff.json',
                 'role_index.json', 'cache_manifest.json', 'render.json')
        for index, name in enumerate(names):
            injected = False
            def changed(file, *, write=None):
                nonlocal injected
                if write is not None and file.source.name == name:
                    chunks = []
                    digest, size = real_read(file, write=chunks.append)
                    data = b''.join(chunks)
                    changed_bytes = data[:-1] + bytes([data[-1] ^ 1])
                    # Simulate bytes changed only during capture then restored.
                    # Even a claimed original digest cannot authorize different
                    # callback bytes. No parser/report/cache may consume them.
                    write(changed_bytes)
                    injected = True
                    self.assertNotEqual(hashlib.sha256(changed_bytes).hexdigest(), digest)
                    return digest, size
                return real_read(file, write=write)
            with self.subTest(name=name), patch.object(stage, 'read_bounded', changed), \
                    self.assertRaisesRegex(ValueError, 'captured bytes'):
                Orchestrator(self.config, self.root / 'capture-cache').run(source, output_dir=self.root / f'capture-{index}')
            self.assertTrue(injected, name)
            self.assertFalse((self.root / f'capture-{index}/audio.run.json').exists())

    def test_bounded_read_change_restore_race_aborts_before_scoring_cache(self):
        from aimusic.audio.scoring import stage
        from aimusic.audio.inputs import plan_inputs
        original_read = stage.read_bounded
        injected = False
        def changed(file, *, write=None):
            nonlocal injected
            if write is not None and file.source.name == 'rough_mix.wav':
                injected = True
                data = file.source.read_bytes()
                file.source.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                try:
                    # Read a valid descriptor of temporarily changed bytes;
                    # restore before the caller can recheck the pathname.
                    return original_read(plan_inputs(file.source)[0], write=write)
                finally:
                    file.source.write_bytes(data)
            return original_read(file, write=write)
        with patch.object(stage, 'read_bounded', changed), self.assertRaisesRegex(ValueError, 'captured bytes'):
            self.run_audio()
        self.assertTrue(injected)
        self.assertFalse((self.root / 'cache/scoring').exists())
        self.assertFalse((self.root / 'out1/audio.run.json').exists())

    def test_conflicting_track_names_remain_rejected(self):
        import mido
        midi = mido.MidiFile(self.source)
        midi.tracks[1].insert(0, mido.MetaMessage('track_name', name='conflicting'))
        midi.save(self.source)
        self.config['stages']['expressivization'] = False
        with self.assertRaises(ValueError):
            self.run_audio()
        self.assertFalse((self.root / 'out1/audio.run.json').exists())

    def test_late_root_commit_journal_failure_rolls_back_both_roots(self):
        from aimusic.audio.publication_posix import PosixWorkspace
        from aimusic.audio.publication_windows import WindowsWorkspace
        out = self.root / 'out1'
        def wrap(real):
            def journal(work, data):
                if work.root.path == out and json.loads(data)['phase'] == 'committed':
                    raise OSError('late root commit journal')
                return real(work, data)
            return journal
        with patch.object(PosixWorkspace, 'journal', wrap(PosixWorkspace.journal)), \
                patch.object(WindowsWorkspace, 'journal', wrap(WindowsWorkspace.journal)), \
                self.assertRaisesRegex(OSError, 'late root commit journal'):
            self.run_audio()
        self.assertEqual([p for p in out.rglob('*') if p.is_file()], [])

    def test_late_root_identity_check_failure_rolls_back_stems(self):
        from aimusic.audio.publication_posix import PosixBackend, PosixWorkspace
        from aimusic.audio.publication_windows import WindowsBackend, WindowsWorkspace
        out = self.root / 'out1'
        late = False
        def wrap_discard(real):
            def discard(work):
                nonlocal late
                real(work)
                if work.root.path == out:
                    late = True
            return discard
        def wrap_info(real):
            def info(root, name):
                nonlocal late
                if late and root.path == out:
                    late = False
                    raise ValueError('late root identity check')
                return real(root, name)
            return info
        with patch.object(PosixWorkspace, 'discard_staged', wrap_discard(PosixWorkspace.discard_staged)), \
                patch.object(WindowsWorkspace, 'discard_staged', wrap_discard(WindowsWorkspace.discard_staged)), \
                patch.object(PosixBackend, 'info', wrap_info(PosixBackend.info)), \
                patch.object(WindowsBackend, 'info', wrap_info(WindowsBackend.info)), \
                self.assertRaisesRegex(ValueError, 'late root identity check'):
            self.run_audio()
        self.assertEqual([p for p in out.rglob('*') if p.is_file()], [])

    def test_postcommit_stem_cleanup_failure_does_not_split_group(self):
        from aimusic.audio.publication_posix import PosixWorkspace
        from aimusic.audio.publication_windows import WindowsWorkspace
        out = self.root / 'out1'
        def wrap(real):
            def cleanup(work, **kwargs):
                if work.root.path == out / 'stems':
                    raise OSError('injected postcommit cleanup')
                return real(work, **kwargs)
            return cleanup
        with patch.object(PosixWorkspace, 'cleanup', wrap(PosixWorkspace.cleanup)), \
                patch.object(WindowsWorkspace, 'cleanup', wrap(WindowsWorkspace.cleanup)), \
                self.assertRaisesRegex(OSError, 'cleanup failed'):
            self.run_audio()
        # Both participants committed before cleanup, so neither may be rolled
        # back in isolation. Recovery residue is intentionally retained.
        self.assertTrue((out / 'stems/rough_mix.wav').is_file())
        self.assertTrue((out / 'score.report.json').is_file())
        AudioRunReceipt.from_bytes((out / 'audio.run.json').read_bytes()).verify_references(out)

    def test_warm_noncanonical_resigned_report_cannot_validate_transient_canonical_bytes(self):
        import inspect
        from aimusic.audio.scoring import stage
        from aimusic.audio.cache import canonical, output_digests
        self.run_audio()
        cache = next((self.root / 'cache/scoring').iterdir())
        report = cache / 'score.report.json'
        canonical_report = report.read_bytes()
        report.write_bytes(b'\n' + canonical_report)
        envelope = json.loads((cache / 'cache_manifest.json').read_bytes())
        envelope['outputs'] = output_digests(cache, list(stage.NAMES))
        (cache / 'cache_manifest.json').write_text(canonical(envelope))
        real_payload = stage._payload
        substitutions = []
        def payload(item):
            # Reproduce the old validate(path) recapture: only its read sees a
            # canonical replacement; cache capture and publication see the
            # envelope-resigned noncanonical bytes again.
            if item.path.name == 'score.report.json' and any(frame.function == 'validate' for frame in inspect.stack()):
                saved = item.path.read_bytes()
                item.path.write_bytes(canonical_report)
                try:
                    substitutions.append(item.path)
                    return real_payload(stage._retain(item.path))
                finally:
                    item.path.write_bytes(saved)
            return real_payload(item)
        with patch.object(stage, '_payload', payload), self.assertRaises(ValueError):
            self.run_audio()
        self.assertFalse((self.root / 'out2/audio.run.json').exists())
        self.assertFalse((self.root / 'out2/score.report.json').exists())

    def test_public_emitted_midi_same_inode_mutation_rolls_back_everything(self):
        from aimusic.audio.scoring.stage import ScoringEvidence
        from aimusic.audio.from_midi import from_midi
        original_verify = ScoringEvidence.verify_published
        for imported, expressive, name in ((False, True, 'source.expressive.mid'),
                                           (True, True, 'source.mid'), (True, False, 'source.mid')):
            with self.subTest(imported=imported, expressive=expressive):
                out = self.root / f'midi-mutation-{imported}-{expressive}'
                out.mkdir()
                (out / 'sentinel').write_bytes(b'keep')
                (out / 'stems').mkdir()
                (out / 'stems/sentinel').write_bytes(b'keep stem')
                def verify(evidence, root, owners, stems, stem_owners):
                    candidate = root.path / name
                    before = candidate.stat().st_ino
                    data = candidate.read_bytes()
                    candidate.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                    self.assertEqual(candidate.stat().st_ino, before)
                    return original_verify(evidence, root, owners, stems, stem_owners)
                config = deepcopy(self.config)
                config['stages']['expressivization'] = expressive
                source = from_midi(self.source) if imported else self.source
                with patch.object(ScoringEvidence, 'verify_published', verify), self.assertRaises(ValueError):
                    Orchestrator(config, self.root / 'cache').run(source, output_dir=out)
                self.assertEqual({p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob('*') if p.is_file()},
                                 {'sentinel': b'keep', 'stems/sentinel': b'keep stem'})

    def test_restore_validates_captured_noncanonical_bytes_not_restored_path(self):
        from aimusic.audio.scoring import stage, graph
        from aimusic.audio.cache import canonical, output_digests
        self.run_audio()
        real_capture = stage._cache_payloads
        real_validate = graph.validate_score_report
        injected = False
        checked = False
        def capture(directory, key):
            nonlocal injected
            if directory.name.startswith('.restore-'):
                saved = {name: (directory / name).read_bytes() for name in (*stage.NAMES, 'cache_manifest.json')}
                (directory / 'score.report.json').write_bytes(b'\n' + saved['score.report.json'])
                envelope = json.loads(saved['cache_manifest.json'])
                envelope['outputs'] = output_digests(directory, list(stage.NAMES))
                (directory / 'cache_manifest.json').write_text(canonical(envelope))
                try:
                    captured = real_capture(directory, key)
                    injected = True
                    return captured
                finally:
                    for name, data in saved.items():
                        (directory / name).write_bytes(data)
            return real_capture(directory, key)
        def validate(report, targets, **kwargs):
            nonlocal checked
            if injected:
                self.assertTrue(report.startswith(b'\n'))
                checked = True
            return real_validate(report, targets, **kwargs)
        with patch.object(stage, '_cache_payloads', capture), patch.object(graph, 'validate_score_report', validate), \
                self.assertRaises(ValueError):
            self.run_audio()
        self.assertTrue(injected)
        self.assertTrue(checked)
        self.assertFalse((self.root / 'out2/audio.run.json').exists())
        self.assertFalse((self.root / 'out2/score.report.json').exists())

    def test_public_targets_report_receipt_same_inode_mutations_roll_back(self):
        from aimusic.audio.scoring.stage import ScoringEvidence
        original_verify = ScoringEvidence.verify_published
        for name in ('score.targets.json', 'score.report.json', 'audio.run.json'):
            with self.subTest(name=name):
                out = self.root / ('changed-' + name)
                out.mkdir()
                (out / 'sentinel').write_bytes(b'keep')
                def verify(evidence, root, owners, stems, stem_owners):
                    path = root.path / name
                    data = path.read_bytes()
                    inode = path.stat().st_ino
                    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                    self.assertEqual(path.stat().st_ino, inode)
                    return original_verify(evidence, root, owners, stems, stem_owners)
                with patch.object(ScoringEvidence, 'verify_published', verify), self.assertRaises(ValueError):
                    Orchestrator(self.config, self.root / 'cache').run(self.source, output_dir=out)
                self.assertEqual({p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob('*') if p.is_file()},
                                 {'sentinel': b'keep'})

    def test_output_write_cannot_adopt_noncanonical_replacement(self):
        from aimusic.audio.scoring import stage
        real_retain = stage._retain
        for name in ('score.targets.json', 'score.report.json', 'audio.run.json'):
            with self.subTest(name=name):
                injected = False
                def retain(path):
                    nonlocal injected
                    if path.name == name and path.parent.name.startswith('.audio-run-') and not injected:
                        injected = True
                        path.write_bytes(path.read_bytes() + b'\n')
                    return real_retain(path)
                with patch.object(stage, '_retain', retain), self.assertRaisesRegex(ValueError, 'validated bytes'):
                    self.run_audio()
                self.assertTrue(injected)
                self.assertFalse((self.root / f'out{self.count}/audio.run.json').exists())

    def test_late_root_disposal_mutation_requires_group_wide_byte_recheck(self):
        from aimusic.audio.publication_posix import PosixWorkspace
        from aimusic.audio.publication_windows import WindowsWorkspace
        for name in ('stems/rough_mix.wav', 'score.report.json', 'source.expressive.mid'):
            with self.subTest(name=name):
                out = self.root / ('late-' + name.replace('/', '-'))
                out.mkdir()
                (out / 'sentinel').write_bytes(b'keep')
                def wrap(real):
                    def discard(work):
                        real(work)
                        if work.root.path == out:
                            target = out / name
                            original = target.read_bytes()
                            inode = target.stat().st_ino
                            target.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
                            self.assertEqual(target.stat().st_ino, inode)
                    return discard
                with patch.object(PosixWorkspace, 'discard_staged', wrap(PosixWorkspace.discard_staged)), \
                        patch.object(WindowsWorkspace, 'discard_staged', wrap(WindowsWorkspace.discard_staged)), \
                        self.assertRaises(ValueError):
                    Orchestrator(self.config, self.root / 'cache').run(self.source, output_dir=out)
                self.assertEqual({p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob('*') if p.is_file()},
                                 {'sentinel': b'keep'})

    def test_postpublication_keyboardinterrupt_reconciles_all_group_outputs(self):
        from aimusic.audio.publication_posix import PosixWorkspace
        from aimusic.audio.publication_windows import WindowsWorkspace
        for name in ('audio.run.json', 'score.report.json', 'rough_mix.wav'):
            with self.subTest(name=name):
                out = self.root / ('interrupt-' + name)
                out.mkdir()
                (out / 'sentinel').write_bytes(b'keep')
                (out / 'stems').mkdir()
                (out / 'stems/sentinel').write_bytes(b'keep stem')
                def wrap(real):
                    def publish(work, private, target, **kwargs):
                        real(work, private, target, **kwargs)
                        if work.root.path in (out, out / 'stems') and target == name:
                            raise KeyboardInterrupt('after publish before journal')
                    return publish
                with patch.object(PosixWorkspace, 'publish', wrap(PosixWorkspace.publish)), \
                        patch.object(WindowsWorkspace, 'publish', wrap(WindowsWorkspace.publish)), \
                        self.assertRaises(KeyboardInterrupt):
                    Orchestrator(self.config, self.root / 'cache').run(self.source, output_dir=out)
                self.assertEqual({p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob('*') if p.is_file()},
                                 {'sentinel': b'keep', 'stems/sentinel': b'keep stem'})
