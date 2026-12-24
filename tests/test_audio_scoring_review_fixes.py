"""Reviewer regressions: retained destinations and score/verify admission parity."""
from __future__ import annotations

from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.scoring.fidelity_model import canonical_bytes
from tests import test_audio_scoring_cli as fixtures
from tests.test_audio_scoring_rhythm import wav
from tests.test_audio_scoring_tuning import signal


class ScoringReviewFixTests(unittest.TestCase):
    def assert_empty(self, root: Path) -> None:
        for directory in (root / 'result', root / 'retained'):
            if directory.is_dir():
                self.assertFalse((directory / 'score.targets.json').exists())
                self.assertFalse((directory / 'score.report.json').exists())

    def test_output_leaf_symlink_is_rejected_without_following_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            args = fixtures.DirectScoringTests().fixture(root)
            retained = root / 'retained'
            retained.mkdir()
            (retained / 'unrelated').write_text('keep')
            try:
                (root / 'result').symlink_to(retained, target_is_directory=True)
            except OSError:
                self.skipTest('directory symlinks unavailable')
            code, _, _ = fixtures.DirectScoringTests().call(args)
            self.assertEqual(code, 1)
            self.assert_empty(root)
            self.assertEqual((retained / 'unrelated').read_text(), 'keep')

    def test_output_root_swap_during_dsp_never_publishes(self):
        from aimusic.audio.scoring.graph import produce_report
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            args = fixtures.DirectScoringTests().fixture(root)
            output = root / 'result'
            output.mkdir()
            (output / 'unrelated').write_text('old root')
            def swap(*values, **options):
                result = produce_report(*values, **options)
                # On Windows retained native handles may prevent rename; that
                # refusal must also abort scoring without publication.
                output.rename(root / 'retained')
                output.mkdir()
                (output / 'unrelated').write_text('new root')
                return result
            with patch('aimusic.audio.scoring.graph.produce_report', side_effect=swap):
                code, _, _ = fixtures.DirectScoringTests().call(args)
            self.assertEqual(code, 1)
            self.assert_empty(root)
            if (root / 'retained').exists():
                self.assertEqual((root / 'retained/unrelated').read_text(), 'old root')
                self.assertEqual((root / 'result/unrelated').read_text(), 'new root')
            else:
                self.assertEqual((root / 'result/unrelated').read_text(), 'old root')

    def test_malformed_and_declared_unknown_manifests_publish_nothing(self):
        for manifest in (b'not JSON', b'[]', b'null', b'{"x":1,"x":2}', b'{"x":NaN}',
                         canonical_bytes({'schema': 'made-up-render/1'}),
                         canonical_bytes({'expressive_midi_sha256': '0' * 64})):
            with self.subTest(manifest=manifest), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                args = fixtures.DirectScoringTests().fixture(root)
                (root / 'render.json').write_bytes(manifest)
                code, _, _ = fixtures.DirectScoringTests().call(args)
                self.assertEqual(code, 1)
                self.assert_empty(root)

    def test_contradictory_wave_byte_rate_publishes_nothing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            args = fixtures.DirectScoringTests().fixture(root)
            path = root / 'lead space.wav'
            data = bytearray(path.read_bytes())
            offset = data.index(b'fmt ') + 8
            struct.pack_into('<I', data, offset + 8, 1)
            path.write_bytes(data)
            code, _, _ = fixtures.DirectScoringTests().call(args)
            self.assertEqual(code, 1)
            self.assert_empty(root)

    def test_supported_encodings_score_then_verify(self):
        target, _, _ = fixtures.graph_fixtures.ScoreGraphTests().fixture()
        for encoding in ('PCM_U8', 'PCM_16', 'PCM_24', 'PCM_32', 'FLOAT', 'DOUBLE', 'WAVEX'):
            with self.subTest(encoding=encoding), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                args = fixtures.DirectScoringTests().fixture(root)
                data = wav(signal(target), subtype='PCM_16' if encoding == 'WAVEX' else encoding)
                if encoding == 'WAVEX':
                    position = data.index(b'fmt ')
                    size = struct.unpack_from('<I', data, position + 4)[0]
                    fmt = data[position + 8:position + 24]
                    code = struct.unpack_from('<H', fmt)[0]
                    bits = struct.unpack_from('<H', fmt, 14)[0]
                    extended = (struct.pack('<H', 0xfffe) + fmt[2:] + struct.pack('<HHI', 22, bits, 4)
                                + struct.pack('<I', code) + bytes.fromhex('00001000800000aa00389b71'))
                    data = data[:position] + b'fmt ' + struct.pack('<I', 40) + extended + data[position + 8 + size + size % 2:]
                    data = data[:4] + struct.pack('<I', len(data) - 8) + data[8:]
                (root / 'lead space.wav').write_bytes(data)
                score_code, _, error = fixtures.DirectScoringTests().call(args)
                self.assertIn(score_code, (0, 3), error)
                arguments = ['verify', '--targets', str(root / 'result/score.targets.json'),
                             '--report', str(root / 'result/score.report.json')]
                for name, file in [('reference.mid', 'reference.mid'), ('render.json', 'render.json'),
                                   ('candidates/000.wav', 'lead space.wav')]:
                    arguments += ['--input-name', name, '--input', str(root / file)]
                code, _, error = fixtures.DirectScoringTests().call(arguments)
                self.assertEqual(code, score_code, error)

    def test_reparse_leaf_is_rejected_before_backend_acquisition(self):
        from types import SimpleNamespace
        import stat
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            args = fixtures.DirectScoringTests().fixture(root)
            output = root / 'result'
            real = Path.lstat
            def inspected(path, *values, **options):
                if path == output:
                    return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0x400)
                return real(path, *values, **options)
            with patch.object(Path, 'lstat', inspected), patch(
                    'aimusic.audio.publication.pin_output', side_effect=AssertionError('must reject before pin')):
                code, _, _ = fixtures.DirectScoringTests().call(args)
            self.assertEqual(code, 1)
            self.assert_empty(root)

    def test_native_manifest_reference_and_role_bindings(self):
        from copy import deepcopy
        import json
        from aimusic.audio.orchestrator import Orchestrator
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            args = fixtures.DirectScoringTests().fixture(root)
            config = {'stages': {'analysis': True, 'expressivization': False, 'render': True, 'scoring': False},
                      'render': {'backend': 'simple', 'sample_rate': 8000, 'allow_simple_fallback': True},
                      'groove': {'spec': {}}}
            native = Orchestrator(config, root / 'cache').run(root / 'reference.mid', output_dir=root / 'native')
            document = json.loads((native / 'render.json').read_bytes())
            role = document['renderers'][0]['role']
            args[args.index('--role') + 1] = role
            for index, mutation in enumerate((None, 'renderer-midi', 'original-midi', 'role', 'renderer-invalid',
                                              'sample-rate', 'duplicate-track', 'numeric-overflow')):
                changed = deepcopy(document)
                if mutation == 'renderer-midi':
                    changed['expressive_midi_sha256'] = '0' * 64
                    changed['source']['midi_sha256'] = '0' * 64
                    changed['transformation']['original_midi_sha256'] = '0' * 64
                    changed['transformation']['renderer_midi_sha256'] = '0' * 64
                elif mutation == 'original-midi':
                    changed['source']['midi_sha256'] = '0' * 64
                elif mutation == 'role':
                    changed['renderers'][0]['role'] = 'bass' if role != 'bass' else 'lead'
                elif mutation == 'sample-rate':
                    changed['effective_config']['render']['sample_rate'] = 16000
                elif mutation == 'duplicate-track':
                    changed['renderers'].append(deepcopy(changed['renderers'][0]))
                elif mutation == 'numeric-overflow':
                    changed['duration_sec'] = 10**400
                elif mutation == 'renderer-invalid':
                    changed['renderers'][0]['name'] = None
                (root / 'render.json').write_bytes(canonical_bytes(changed))
                args[-1] = str(root / f'result-{index}')
                code, output, error = fixtures.DirectScoringTests().call(args)
                if mutation is None:
                    self.assertIn(code, (0, 3), error)
                    verify = ['verify', '--targets', str(root / f'result-{index}/score.targets.json'),
                              '--report', str(root / f'result-{index}/score.report.json')]
                    for name, file in [('reference.mid', 'reference.mid'), ('render.json', 'render.json'),
                                       ('candidates/000.wav', 'lead space.wav')]:
                        verify += ['--input-name', name, '--input', str(root / file)]
                    self.assertEqual(fixtures.DirectScoringTests().call(verify)[0], code)
                else:
                    self.assertEqual(code, 1, error)
                    self.assertEqual(output.encode(), canonical_bytes(json.loads(output)))
                    self.assertEqual(json.loads(output)['state'], 'error')
                    self.assertEqual(list((root / f'result-{index}').iterdir()), [])

    def test_contradictory_wave_alignment_and_duplicate_format_publish_nothing(self):
        for defect in ('alignment', 'duplicate-format', 'container-length'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                args = fixtures.DirectScoringTests().fixture(root)
                path = root / 'lead space.wav'
                data = bytearray(path.read_bytes())
                fmt = data.index(b'fmt ')
                if defect == 'alignment':
                    struct.pack_into('<H', data, fmt + 8 + 12, 1)
                elif defect == 'duplicate-format':
                    size = struct.unpack_from('<I', data, fmt + 4)[0]
                    data += data[fmt:fmt + 8 + size + size % 2]
                    struct.pack_into('<I', data, 4, len(data) - 8)
                else:
                    struct.pack_into('<I', data, 4, len(data) - 7)
                path.write_bytes(data)
                code, _, _ = fixtures.DirectScoringTests().call(args)
                self.assertEqual(code, 1)
                self.assert_empty(root)

    def test_root_retarget_immediately_before_publication_preserves_both_roots(self):
        from aimusic.audio.scoring.snapshots import publish_scoring_outputs
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            args = fixtures.DirectScoringTests().fixture(root)
            output = root / 'result'
            output.mkdir()
            (output / 'unrelated').write_text('original')
            replacement = root / 'replacement'
            replacement.mkdir()
            (replacement / 'unrelated').write_text('replacement')

            def retarget(*values, **options):
                output.rename(root / 'retained')
                output.symlink_to(replacement, target_is_directory=True)
                return publish_scoring_outputs(*values, **options)

            with patch('aimusic.audio.scoring.snapshots.publish_scoring_outputs', side_effect=retarget):
                code, _, _ = fixtures.DirectScoringTests().call(args)
            self.assertEqual(code, 1)
            self.assert_empty(root)
            self.assertEqual((replacement / 'unrelated').read_text(), 'replacement')
            self.assertEqual(set(p.name for p in replacement.iterdir()), {'unrelated'})
            original = root / 'retained' if (root / 'retained').exists() else output
            self.assertEqual((original / 'unrelated').read_text(), 'original')
            self.assertEqual(set(p.name for p in original.iterdir()), {'unrelated'})

    def test_valid_noncanonical_anonymous_json_is_bound_without_normalization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            args = fixtures.DirectScoringTests().fixture(root)
            manifest = b'{ "annotation": "explicit imported evidence" }\n'
            (root / 'render.json').write_bytes(manifest)
            code, _, error = fixtures.DirectScoringTests().call(args)
            self.assertIn(code, (0, 3), error)
            self.assertEqual((root / 'render.json').read_bytes(), manifest)
