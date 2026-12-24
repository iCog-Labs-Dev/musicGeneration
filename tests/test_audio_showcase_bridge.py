"""Installed-pin-only optional m2a capture; no downloads or native substitution."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import hashlib
import importlib
from importlib import metadata
import io
import json
import os
import stat
import struct
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from aimusic.audio.showcase_archive import assemble_archive, verify_archive
from aimusic.audio.showcase_model import BridgeRecord, ShowcaseFile, canonical_bytes
from tests.test_audio_showcase_archive import payloads, rehashed_decoy_archive
from tests.test_audio_showcase_model import invocation, wav_bytes
from tests import test_audio_showcase_tuning as tuning_tests


URL = 'https://github.com/arsenylosev/midi2audio_generative.git'
COMMIT = '46b3dfe' + 'a' * 33


class TestShowcaseBridge(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module('aimusic.audio.showcase_bridge')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.inputs = tuning_tests.TestShowcaseTuningMatrix().inputs(self.root)
        self.origin = self.root / 'installed/m2a/orchestrator.py'
        self.origin.parent.mkdir(parents=True)
        self.origin.write_text('# synthetic installed distribution identity\n')
        (self.origin.parent / '__init__.py').write_text('# owned parent')
        self.dist = Mock(version='0.1.0')
        self.dist.files = [Path('m2a/__init__.py'), Path('m2a/orchestrator.py')]
        self.dist.locate_file.side_effect = lambda name: self.root / 'installed' / name
        self.direct_url = {'url': URL, 'vcs_info': {'vcs': 'git', 'commit_id': COMMIT,
                                                  'requested_revision': '46b3dfe'}}
        self.dist.read_text.side_effect = lambda name: json.dumps(self.direct_url)
        self.orchestrator = Mock()
        self.orchestrator.return_value.run.side_effect = self.success
        for patcher in (
            patch('importlib.metadata.distribution', return_value=self.dist),
            patch.object(sys, 'path', [str(self.origin.parent.parent), *sys.path]),
            patch.dict(sys.modules, {'m2a': SimpleNamespace(
                __file__=str(self.origin.parent / '__init__.py'), __path__=[str(self.origin.parent)]),
                'm2a.orchestrator': SimpleNamespace(
                    __file__=str(self.origin), Orchestrator=self.orchestrator)}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def success(self, midi, *, output_dir):
        self.assertEqual(Path(midi).read_bytes(), (self.inputs.package_root / 'score.mid').read_bytes())
        (output_dir / 'stems').mkdir()
        (output_dir / 'stems/rough_mix.wav').write_bytes(wav_bytes())
        return output_dir

    def pinned_shape_success(self, midi, *, output_dir):
        import numpy as np
        import soundfile as sf

        self.assertEqual(Path(midi).read_bytes(), (self.inputs.package_root / 'score.mid').read_bytes())
        (output_dir / 'stems').mkdir()
        payload = io.BytesIO()
        sf.write(payload, np.zeros((80, 1), dtype=np.float32), 8000,
                 format='WAV', subtype='FLOAT')
        (output_dir / 'stems/rough_mix.wav').write_bytes(payload.getvalue())
        (output_dir / 'render.json').write_bytes(canonical_bytes({
            'application_backend': {'effective_backend': 'm2a'},
            'output_path': str(output_dir.resolve()),
        }))
        return output_dir

    def capture(self, **kwargs):
        return self.module.capture_bridge(self.inputs, **kwargs)

    @unittest.skipIf(os.name == 'nt', 'POSIX default temporary-root alias')
    def test_bridge_capture_with_symlinked_default_scratch_keeps_read_safety(self):
        alias = self.root / 'var-temp'
        alias.symlink_to(self.root, target_is_directory=True)
        with patch.object(tempfile, 'tempdir', str(alias)):
            result = self.capture()
        self.assertEqual(result.record.status, 'demonstrated')
        self.inputs.verify()

    def test_absent_distribution_is_canonical_actionable_unavailable(self):
        with patch('importlib.metadata.distribution', side_effect=metadata.PackageNotFoundError), patch(
                'importlib.util.find_spec', side_effect=AssertionError('must not import absent bridge')):
            result = self.capture()
        self.assertEqual(result.record.status, 'unavailable')
        self.assertEqual(result.record.reason, 'not_installed')
        self.assertEqual(result.record.expected_pin, '46b3dfe')
        self.assertIn('audio-bridge', result.record.install_hint)
        self.assertEqual(result.files, ())
        self.assertEqual(BridgeRecord.from_bytes(result.record.to_bytes()), result.record)
        self.orchestrator.assert_not_called()

    def test_wrong_pin_url_editable_or_shadowed_module_are_unavailable(self):
        for mutation in ('pin', 'url', 'editable', 'no-vcs', 'missing', 'shadowed', 'unowned-parent'):
            original = json.loads(json.dumps(self.direct_url))
            if mutation == 'pin':
                self.direct_url['vcs_info']['commit_id'] = 'f' * 40
            elif mutation == 'url':
                self.direct_url['url'] = 'https://other.invalid/m2a.git'
            elif mutation == 'editable':
                self.direct_url['dir_info'] = {'editable': True}
            elif mutation == 'no-vcs':
                self.direct_url.pop('vcs_info')
            elif mutation == 'missing':
                self.dist.read_text.side_effect = lambda name: None
            files = self.dist.files
            if mutation == 'unowned-parent':
                self.dist.files = [Path('m2a/orchestrator.py')]
            module = SimpleNamespace(__file__=str(self.root / 'shadow.py'))
            with self.subTest(mutation=mutation), patch.dict(
                    sys.modules, {'m2a.orchestrator': module} if mutation == 'shadowed' else {}):
                result = self.capture()
                self.assertEqual(result.record.status, 'unavailable')
                self.assertEqual(result.record.reason, 'identity_mismatch')
                self.assertFalse(result.files)
            self.dist.files = files
            self.direct_url = original
            self.dist.read_text.side_effect = lambda name: json.dumps(self.direct_url)
        self.orchestrator.assert_not_called()

    def test_supported_success_binds_distribution_package_invocation_and_output_hashes(self):
        with patch.dict(os.environ, {'AIMUSIC_AUDIO_BACKEND': 'native'}), patch(
                'aimusic.audio.orchestrator.Orchestrator.run', side_effect=AssertionError('native substitution')):
            result = self.capture()
        self.assertEqual(result.record.status, 'demonstrated')
        files = dict(result.files)
        self.assertIn('bridge/provenance.json', files)
        provenance = json.loads(files['bridge/provenance.json'])
        self.assertEqual(files['bridge/provenance.json'], canonical_bytes(provenance))
        self.assertEqual(provenance['backend'], 'm2a')
        self.assertEqual(provenance['distribution']['commit_id'], COMMIT)
        self.assertEqual(provenance['distribution']['code_sha256'],
                         hashlib.sha256(self.origin.read_bytes()).hexdigest())
        self.assertEqual(provenance['source']['midi_sha256'],
                         hashlib.sha256((self.inputs.package_root / 'score.mid').read_bytes()).hexdigest())
        self.assertIn('PACKAGE', provenance['invocation']['variables'])
        self.assertEqual(provenance['tuning_route'], 'direct_12')
        self.assertTrue(provenance['runtime']['dependencies'])
        self.assertFalse(provenance['config']['stages']['restyle'])
        for ref in result.record.outputs:
            self.assertEqual(ref.sha256, hashlib.sha256(files[ref.path]).hexdigest())
            self.assertEqual(ref.size, len(files[ref.path]))
        self.assertIn('bridge/stems/rough_mix.wav', files)
        for data in files.values():
            self.assertNotIn(str(self.root).encode(), data)
        self.inputs.verify()
        self.assertFalse(self.inputs.archive.exists())

    def test_supported_pin_private_sidecar_and_float_peak_wav_are_preserved(self):
        self.orchestrator.return_value.run.side_effect = self.pinned_shape_success
        result = self.capture(output_name='bridge-pinned-shape')
        files = dict(result.files)
        wav = files['bridge/stems/rough_mix.wav']
        self.assertIn(b'PEAK', wav)
        self.assertNotIn('bridge/render.json', files)
        self.assertEqual(result.record.status, 'demonstrated')

    def test_archive_rejects_rehashed_bridge_provenance_drift(self):
        result = self.capture()
        graph, files = payloads()
        source = next(s for s in graph.sources if s.kind == 'render_package')
        document = json.loads(dict(result.files)['bridge/provenance.json'])
        midi = (self.inputs.package_root / 'score.mid').read_bytes()
        identity = {**source.identity, 'package_sha256': document['source']['package_sha256'],
                    'midi_sha256': hashlib.sha256(midi).hexdigest()}
        ref = ShowcaseFile(source.files[0].path, identity['midi_sha256'], len(midi))
        files[ref.path] = midi
        imported = next(s for s in graph.sources if s.id == 'imported-12')
        imported_identity = {**imported.identity, 'midi_sha256': identity['midi_sha256']}
        imported_ref = ShowcaseFile(imported.files[0].path, identity['midi_sha256'], len(midi))
        files[imported_ref.path] = midi
        renders = tuple(replace(render, invocation=invocation(self.inputs.asset, identity['package_sha256']),
                                backend={**render.backend, 'renderers': [
                                    {**row, 'soundfont_sha256': self.inputs.asset.soundfont_sha256
                                     if row['effective_backend'] == 'fluidsynth' else None}
                                    for row in render.backend['renderers']]}) for render in graph.renders)
        graph = replace(
            graph, asset=self.inputs.asset, renders=renders,
            sources=tuple(
                replace(s, identity=identity, files=(ref,)) if s == source else
                replace(s, identity=imported_identity, files=(imported_ref,)) if s == imported else s
                for s in graph.sources
            ), bridge=result.record,
        )
        files.update(dict(result.files))
        sealed = assemble_archive(showcase=graph, files=files, expected_showcase_sha256=graph.sha256)
        decoy = rehashed_decoy_archive(sealed.data)
        with self.subTest(mutation='decoy-package'), self.assertRaisesRegex(ValueError, 'package'):
            verify_archive(decoy, expected_sha256=hashlib.sha256(decoy).hexdigest())
        for mutation in ('backend', 'pin', 'source', 'inventory', 'unknown',
                         'SOUNDFONT', 'SOUNDFONT_LICENSE', 'WORK_ROOT', 'ARCHIVE'):
            changed = json.loads(canonical_bytes(document))
            if mutation == 'backend':
                changed['backend'] = 'native'
            elif mutation == 'pin':
                changed['distribution']['commit_id'] = 'f' * 40
            elif mutation == 'source':
                changed['source']['package_sha256'] = 'f' * 64
            elif mutation == 'inventory':
                changed['inventory'][0]['sha256'] = 'f' * 64
            elif mutation in ('SOUNDFONT', 'SOUNDFONT_LICENSE', 'WORK_ROOT', 'ARCHIVE'):
                changed['invocation']['variables'][mutation] = 'f' * 64
            else:
                changed['arbitrary'] = 'payload'
            data = canonical_bytes(changed)
            path = 'bridge/provenance.json'
            new_ref = ShowcaseFile(path, hashlib.sha256(data).hexdigest(), len(data))
            bridge = replace(result.record, outputs=tuple(new_ref if ref.path == path else ref
                                                          for ref in result.record.outputs))
            changed_graph = replace(graph, bridge=bridge)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                assemble_archive(showcase=changed_graph, files={**files, path: data},
                                 expected_showcase_sha256=changed_graph.sha256)

    def test_supported_runtime_failure_is_not_relabelled_unavailable(self):
        self.orchestrator.return_value.run.side_effect = RuntimeError('supported runtime failed')
        with self.assertRaisesRegex(RuntimeError, 'supported runtime failed'):
            self.capture()
        self.assertFalse(self.inputs.archive.exists())

    def test_unsafe_outputs_and_native_metadata_are_rejected(self):
        for mutation in ('symlink', 'hardlink', 'cache', 'reviewer', 'soundfont',
                         'native', 'bad-wav'):
            def unsafe(midi, *, output_dir):
                self.success(midi, output_dir=output_dir)
                if mutation == 'symlink':
                    (output_dir / 'leak.mid').symlink_to(self.inputs.package_root / 'score.mid')
                elif mutation == 'hardlink':
                    os.link(self.inputs.package_root / 'score.mid', output_dir / 'leak.mid')
                elif mutation in ('cache', 'reviewer', 'soundfont'):
                    (output_dir / {'cache': 'cache.json', 'reviewer': 'reviewer.json',
                                   'soundfont': 'asset.sf2'}[mutation]).write_bytes(b'{}')
                elif mutation == 'bad-wav':
                    (output_dir / 'stems/rough_mix.wav').write_bytes(b'not a wave')
                else:
                    doc = {'credential': {'api_key': 'private'},
                           'absolute': {'output_path': '/Users/private/output'},
                           'native': {'application_backend': {'effective_backend': 'native'}}}[mutation]
                    (output_dir / 'render.json').write_bytes(canonical_bytes(doc))
                return output_dir
            self.orchestrator.return_value.run.side_effect = unsafe
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.capture(output_name=f'bridge-{mutation}')
            self.assertFalse(self.inputs.archive.exists())

    def test_named_midi_metadata_is_checked_before_bridge_export(self):
        import mido

        for kind in ('track_name', 'instrument_name'):
            def contaminated(midi, *, output_dir):
                self.success(midi, output_dir=output_dir)
                source = mido.MidiFile(midi)
                source.tracks[0].append(mido.MetaMessage(kind, name='alice@example.test'))
                source.save(output_dir / 'extra.mid')
                return output_dir

            self.orchestrator.return_value.run.side_effect = contaminated
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, 'metadata'):
                self.capture(output_name='bridge-' + kind)
            self.assertFalse(self.inputs.archive.exists())

    def test_appended_private_track_is_rejected_before_bridge_export(self):
        def contaminated(midi, *, output_dir):
            self.success(midi, output_dir=output_dir)
            private = b'\x00\xff\x01\x07private\x00\xff\x2f\x00'
            (output_dir / 'extra.mid').write_bytes(
                Path(midi).read_bytes() + b'MTrk' + struct.pack('>I', len(private)) + private)
            return output_dir

        self.orchestrator.return_value.run.side_effect = contaminated
        with self.assertRaisesRegex(ValueError, 'SMF'):
            self.capture()
        self.assertFalse(self.inputs.archive.exists())

    def test_case_colliding_inventory_is_rejected_before_reads(self):
        # macOS may collapse case aliases: simulate both directory entries rather
        # than overwrite the same inode and wrongly expect a collision on disk.
        output = self.root / 'case-sensitive-inventory'
        output.mkdir()
        (output / 'mix.wav').write_bytes(wav_bytes())
        original = os.scandir

        @contextmanager
        def duplicated(path):
            with original(path) as stream:
                entries = list(stream)
                alias = SimpleNamespace(path=str(output / 'MIX.wav'), stat=entries[0].stat)
                yield iter([*entries, alias])

        with patch('os.scandir', side_effect=duplicated), self.assertRaisesRegex(ValueError, 'casefold'):
            self.module._inventory(output, self.module.BridgeLimits())

    def test_special_file_inventory_is_rejected_before_reads(self):
        # Fake only the OS directory entry, so the special-file guard is tested
        # on Windows too without depending on a POSIX mkfifo syscall.
        @contextmanager
        def special(path):
            info = SimpleNamespace(st_mode=stat.S_IFIFO, st_size=0, st_nlink=1)
            entry = SimpleNamespace(path=str(Path(path) / 'pipe.mid'),
                                    stat=lambda **kwargs: info)
            yield iter([entry])

        with patch('os.scandir', side_effect=special), self.assertRaisesRegex(ValueError, 'nonregular'):
            self.module._inventory(self.root, self.module.BridgeLimits())

    def test_count_byte_frame_and_empty_output_bounds_fail_closed(self):
        for budget in ({'max_files': 2}, {'max_member_bytes': 10}, {'max_total_bytes': 20},
                       {'max_wav_frames': 2}):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                self.capture(output_name='bounded-' + next(iter(budget)),
                             limits=self.module.BridgeLimits(**budget))
        self.orchestrator.return_value.run.side_effect = lambda midi, *, output_dir: output_dir
        with self.assertRaisesRegex(ValueError, 'audio|WAV'):
            self.capture(output_name='empty')

    def test_renderpackage_only_and_pin_tied_to_project_extra(self):
        import tomllib
        project = tomllib.loads((Path(__file__).parents[1] / 'pyproject.toml').read_text())
        dependencies = project['project']['optional-dependencies']['audio-bridge']
        self.assertIn('midi2audio-generative @ git+' + URL + '@' + self.module.EXPECTED_PIN,
                      dependencies)
        bad = SimpleNamespace(package_root=self.inputs.package_root / 'score.mid')
        with self.assertRaises((TypeError, ValueError)):
            self.module.capture_bridge(bad)
        self.orchestrator.assert_not_called()

    def test_probe_import_is_dependency_free(self):
        subprocess.run([sys.executable, '-c', '''
import sys
import aimusic.audio.showcase_bridge
assert not any(n in sys.modules for n in ('numpy', 'soundfile', 'm2a', 'aimusic.audio.orchestrator'))
'''], check=True)


class TestBridgeProbeSideEffects(unittest.TestCase):
    def test_probe_never_executes_shadow_or_owned_parent(self):
        from aimusic.audio.showcase_bridge import probe_bridge

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            marker = root / 'executed'
            for location in ('installed', 'shadow'):
                package = root / location / 'm2a'
                package.mkdir(parents=True)
                (package / '__init__.py').write_text(
                    f'from pathlib import Path; Path({str(marker)!r}).write_text("executed")')
                (package / 'orchestrator.py').write_text('# distribution module')
            dist = Mock(version='0.1.0')
            dist.files = [Path('m2a/__init__.py'), Path('m2a/orchestrator.py')]
            dist.locate_file.side_effect = lambda name: root / 'installed' / name
            dist.read_text.return_value = json.dumps({
                'url': URL, 'vcs_info': {'vcs': 'git', 'commit_id': COMMIT,
                                       'requested_revision': '46b3dfe'}})
            for location in ('shadow', 'installed'):
                with self.subTest(location=location), patch.dict(sys.modules), patch.object(
                        sys, 'path', [str(root / location), *sys.path]), patch(
                        'importlib.metadata.distribution', return_value=dist):
                    sys.modules.pop('m2a', None)
                    sys.modules.pop('m2a.orchestrator', None)
                    marker.unlink(missing_ok=True)
                    result = probe_bridge()
                    self.assertEqual(result.reason, 'identity_mismatch' if location == 'shadow' else 'supported')
                    self.assertFalse(marker.exists(), 'bridge probe executed parent package code')
                    self.assertNotIn('m2a', sys.modules)
                    self.assertNotIn('m2a.orchestrator', sys.modules)


class TestInstalledShowcaseBridge(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('AIMUSIC_TEST_INSTALLED_M2A') == '1',
                         'opt-in installed pinned m2a integration')
    def test_installed_bridge_capture(self):
        module = importlib.import_module('aimusic.audio.showcase_bridge')
        with tempfile.TemporaryDirectory() as tmp:
            inputs = tuning_tests.TestShowcaseTuningMatrix().inputs(Path(tmp).resolve())
            result = module.capture_bridge(inputs)
            self.assertEqual(result.record.status, 'demonstrated', result.record.reason)
            self.assertTrue(any(ref.path.endswith('.wav') for ref in result.record.outputs))
