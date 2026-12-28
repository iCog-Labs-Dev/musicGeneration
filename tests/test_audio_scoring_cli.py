"""Real direct scoring fixtures; command streams and offline verification."""
from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.scoring.fidelity_model import canonical_bytes
from tests import test_audio_scoring_graph as graph_fixtures
from tests.test_audio_scoring_rhythm import wav
from tests.test_audio_scoring_tuning import signal


class DirectScoringTests(unittest.TestCase):
    def fixture(self, root: Path, *, silence: bool = False) -> list[str]:
        target, request, _ = graph_fixtures.ScoreGraphTests().fixture()
        (root / 'reference.mid').write_bytes(target.original.midi.payload)
        samples = signal(target)
        if silence:
            samples[:] = 0
        (root / 'lead space.wav').write_bytes(wav(samples))
        (root / 'render.json').write_bytes(b'{}')
        (root / 'profile.json').write_bytes(canonical_bytes(request.profile.to_dict()))
        return ['score', '--reference', str(root / 'reference.mid'),
                '--candidate', str(root / 'lead space.wav'), '--role', 'lead', '--source-track', '0',
                '--render-manifest', str(root / 'render.json'), '--profile', str(root / 'profile.json'),
                '--out', str(root / 'result')]

    def call(self, args: list[str]):
        cli = importlib.import_module('aimusic.audio.scoring.cli')
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = cli.main(args)
        return code, output.getvalue(), errors.getvalue()

    def test_score_verify_canonical_streams_and_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(strict=True)
            args = self.fixture(root)
            code, out, err = self.call(args)
            self.assertEqual(code, 0, err)
            result = json.loads(out)
            self.assertEqual(out.encode(), canonical_bytes(result))
            self.assertNotIn('cache', out)
            self.assertEqual(result['state'], 'passed')
            destination = root / 'result'
            self.assertEqual({p.name for p in destination.iterdir()}, {'score.targets.json', 'score.report.json'})
            verify = ['verify', '--targets', str(destination / 'score.targets.json'),
                      '--report', str(destination / 'score.report.json')]
            for name, path in [('reference.mid', 'reference.mid'), ('render.json', 'render.json'),
                               ('candidates/000.wav', 'lead space.wav')]:
                verify += ['--input-name', name, '--input', str(root / path)]
            code, out, err = self.call(verify)
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)['state'], 'passed')
            retained = {p.name: p.read_bytes() for p in destination.iterdir()}
            (destination / 'unrelated.txt').write_text('keep')
            code, out, err = self.call(args)
            self.assertEqual(code, 1)
            self.assertTrue(err)
            self.assertEqual(json.loads(out)['state'], 'error')
            self.assertEqual(retained, {p.name: p.read_bytes() for p in destination.iterdir() if p.name in retained})
            self.assertEqual((destination / 'unrelated.txt').read_text(), 'keep')
            (root / 'lead space.wav').write_bytes(b'tampered')
            code, _, err = self.call(verify)
            self.assertEqual(code, 1)
            self.assertTrue(err)

    def test_below_floor_and_invalid_are_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(strict=True)
            args = self.fixture(root, silence=True)
            code, out, err = self.call(args)
            self.assertEqual(code, 3, err)
            self.assertEqual(json.loads(out)['state'], 'failed')
            self.assertTrue((root / 'result/score.report.json').is_file())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(strict=True)
            args = self.fixture(root)
            (root / 'lead space.wav').write_bytes(b'invalid')
            code, _, err = self.call(args)
            self.assertEqual(code, 1)
            self.assertTrue(err)
            self.assertFalse((root / 'result/score.report.json').exists())
            self.assertFalse((root / 'result/score.targets.json').exists())

    def test_parser_rejects_unknown_abbreviated_and_missing_inputs(self):
        cli = importlib.import_module('aimusic.audio.scoring.cli')
        for args in (['score'], ['verify'], ['score', '--ref', 'x'], ['verify', '--rep', 'x'],
                     ['--unknown'], ['score', '--unknown']):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    cli.main(args)
                self.assertEqual(caught.exception.code, 2)

    def test_scorer_python_fd_and_child_stdout_go_to_stderr(self):
        from aimusic.audio.scoring.graph import produce_report
        def noisy(*args, **kwargs):
            print('python diagnostic')
            os.write(1, b'fd diagnostic\n')
            subprocess.run([sys.executable, '-c', "print('child diagnostic')"], check=True)
            return produce_report(*args, **kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp).resolve(strict=True))
            with patch('aimusic.audio.scoring.graph.produce_report', side_effect=noisy), patch(
                    'socket.socket', side_effect=AssertionError('network')):
                code, out, err = self.call(args)
            self.assertEqual(code, 0, err)
            self.assertEqual(out.encode(), canonical_bytes(json.loads(out)))
            for text in ('python diagnostic', 'fd diagnostic', 'child diagnostic'):
                self.assertIn(text, err)

    def test_lightweight_verify_and_top_level_help_in_fresh_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            args = self.fixture(root)
            self.assertEqual(self.call(args)[0], 0)
            script = r'''
import importlib.abc
import json
import sys
from pathlib import Path
class Deny(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        forbidden = {'numpy', 'soundfile', 'yaml', 'pydantic', 'pretty_midi'}
        dsp = {'graph', 'notes', 'rhythm', 'pcm', 'targets', 'target_validation', 'tuning', 'tuning_check'}
        if fullname.split('.')[0] in forbidden or (fullname.startswith('aimusic.audio.scoring.') and fullname.rsplit('.', 1)[-1] in dsp):
            raise AssertionError('forbidden import: ' + fullname)
sys.meta_path.insert(0, Deny())
from aimusic.app import cli
assert not any(n.startswith('aimusic.audio') for n in sys.modules)
for command in ('score-audio', 'verify-audio-score'):
    sys.argv = ['aimusic', command, '--help']
    try:
        cli.main()
    except SystemExit as exc:
        assert exc.code == 0
assert not any(n.startswith('aimusic.audio') for n in sys.modules)
root = Path(sys.argv[-1]) if False else Path(ROOT)
sys.argv = ['aimusic', 'verify-audio-score', '--targets', str(root/'result/score.targets.json'),
            '--report', str(root/'result/score.report.json')]
for name, file in [('reference.mid', 'reference.mid'), ('render.json', 'render.json'), ('candidates/000.wav', 'lead space.wav')]:
    sys.argv += ['--input-name', name, '--input', str(root/file)]
try:
    cli.main()
except SystemExit as exc:
    assert exc.code == 0
'''.replace('ROOT', repr(str(root)))
            result = subprocess.run([sys.executable, '-c', script], text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_lightweight_validator_rejects_graph_tampering(self):
        from copy import deepcopy
        from aimusic.audio.scoring.serialized import validate_score_report
        target, request, report = graph_fixtures.ScoreGraphTests().fixture()
        for mutate in (
            lambda d: d['aggregate'].update(state='failed'),
            lambda d: d['graph']['analyses']['stem.wav']['coverage'].update(required_activity_end_sec=0),
            lambda d: d['graph']['roles']['lead'].update(state='failed'),
            lambda d: d['artifacts'][0]['metrics'][0]['observations'].update(candidate_count=999),
            lambda d: d['artifacts'][0]['metrics'][1]['observations']['extraction']['candidates'][0].update(hz=40),
            lambda d: d['scorer'].update(source_sha256='0'*64),
        ):
            data = deepcopy(report.to_dict())
            mutate(data)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                validate_score_report(canonical_bytes(data), target.canonical_bytes())
        self.assertEqual(validate_score_report(report.canonical_bytes(), target.canonical_bytes()).sha256, report.sha256)

    def test_independent_validator_runs_complete_graph_corruption_suite(self):
        from aimusic.audio.scoring.serialized import validate_score_report
        from tests import test_audio_scoring_graph_bounds as bound_fixtures
        suites = unittest.TestSuite([
            unittest.defaultTestLoader.loadTestsFromTestCase(graph_fixtures.ScoreGraphTests),
            unittest.defaultTestLoader.loadTestsFromTestCase(bound_fixtures.GraphSampleBoundsTests),
        ])
        with patch.object(graph_fixtures, 'validate_score_report', validate_score_report), patch.object(
                bound_fixtures, 'validate_score_report', validate_score_report):
            result = unittest.TestResult()
            suites.run(result)
        self.assertEqual(result.errors + result.failures, [])
        self.assertGreaterEqual(result.testsRun, 20)

    def test_single_destination_collision_and_input_mutation_publish_neither(self):
        from aimusic.audio.scoring.graph import produce_report
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            args = self.fixture(root)
            output = root / 'result'
            output.mkdir()
            (output / 'score.report.json').write_text('existing report')
            code, _, _ = self.call(args)
            self.assertEqual(code, 1)
            self.assertFalse((output / 'score.targets.json').exists())
            self.assertEqual((output / 'score.report.json').read_text(), 'existing report')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            args = self.fixture(root)
            def changing(*values, **options):
                report = produce_report(*values, **options)
                (root / 'lead space.wav').write_bytes(b'changed while scoring')
                return report
            with patch('aimusic.audio.scoring.graph.produce_report', side_effect=changing):
                code, _, _ = self.call(args)
            self.assertEqual(code, 1)
            self.assertEqual(list((root / 'result').iterdir()), [])

    def test_paired_paths_do_not_pack_roles_or_split_windows_drive_colons(self):
        from aimusic.audio.scoring import cli
        paths = [r'C:\music files\lead:part.wav', '/music/lead;part.wav']
        for path in paths:
            with patch.object(cli, 'score', return_value={'state': 'passed'}) as operation:
                code, _, _ = self.call(['score', '--reference', 'reference.mid', '--render-manifest', 'render.json',
                                       '--profile', 'profile.json', '--out', 'out', '--candidate', path,
                                       '--role', 'lead', '--source-track', '0'])
                self.assertEqual(code, 0)
                self.assertEqual(str(operation.call_args.args[0].candidate[0]), path)

    def test_top_level_parser_rejects_unknown_and_abbreviated_options(self):
        from aimusic.app import cli
        for command in ('score-audio', 'verify-audio-score'):
            for option in ('--unknown', '--ref', '--rep'):
                with patch.object(sys, 'argv', ['aimusic', command, option, 'file']), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as caught:
                        cli.main()
                    self.assertEqual(caught.exception.code, 2)

    def test_serialized_semantics_track_current_producer_validator(self):
        """Fail loudly if a producer hardening is not ported to the pure verifier."""
        import ast
        root = Path(__file__).resolve().parents[1] / 'aimusic/audio/scoring'
        producer = ast.parse((root / 'graph.py').read_text())
        verifier = ast.parse((root / 'serialized.py').read_text())
        producer_functions = {n.name: n for n in producer.body if isinstance(n, ast.FunctionDef)}
        verifier_functions = {n.name: n for n in verifier.body if isinstance(n, ast.FunctionDef)}
        names = ('activity_coverage', '_selected', '_required', '_tuning_metric', '_stem_binding',
                 '_mix_evidence', '_roles', '_assemble', '_analysis', '_validate_note_extraction',
                 '_verify_notes', '_verify_tuning', '_validate_report')
        for name in names:
            with self.subTest(function=name):
                self.assertEqual(ast.dump(producer_functions[name]), ast.dump(verifier_functions[name]))

    def test_pure_tuning_statistics_reproduce_declared_float64_records(self):
        import numpy as np
        from aimusic.audio.scoring._verify_tuning_check import _pairwise_sum, _percentile95
        rng = np.random.default_rng(11)
        for count in (1, 7, 8, 20, 127, 128, 129, 511, 1000, 8193, 10000):
            values = rng.random(count) * 20
            self.assertEqual(_pairwise_sum(values.tolist()) / count, float(np.mean(values)))
            self.assertEqual(_percentile95(values.tolist()), float(np.percentile(values, 95, method='linear')))

    def test_failed_diagnostic_verifies_as_failed_without_republication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            self.assertEqual(self.call(self.fixture(root, silence=True))[0], 3)
            output = root / 'result'
            retained = {p.name: p.read_bytes() for p in output.iterdir()}
            arguments = ['verify', '--targets', str(output / 'score.targets.json'),
                         '--report', str(output / 'score.report.json')]
            for name, file in [('reference.mid', 'reference.mid'), ('render.json', 'render.json'),
                               ('candidates/000.wav', 'lead space.wav')]:
                arguments += ['--input-name', name, '--input', str(root / file)]
            code, stdout, stderr = self.call(arguments)
            self.assertEqual(code, 3, stderr)
            self.assertEqual(json.loads(stdout)['state'], 'failed')
            self.assertEqual(retained, {p.name: p.read_bytes() for p in output.iterdir()})
