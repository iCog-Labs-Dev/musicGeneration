"""Lazy installed command boundaries and canonical success-only stdout."""
from contextlib import redirect_stderr, redirect_stdout
import importlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.showcase_archive import assemble_archive
from aimusic.audio.showcase_model import canonical_bytes
from tests.test_audio_showcase_archive import payloads

PACKAGE_ROOT = Path(str(importlib.import_module('aimusic').__file__)).resolve().parent.parent


class TestShowcaseCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        graph, files = payloads()
        self.sealed = assemble_archive(showcase=graph, files=files, expected_showcase_sha256=graph.sha256)
        self.archive = self.root / 'synthetic.zip'
        self.archive.write_bytes(self.sealed.data)

    def cli(self, module, *args):
        return subprocess.run([sys.executable, '-m', module, *map(str, args)],
                              capture_output=True, timeout=30)

    def test_direct_and_top_level_verification_return_only_canonical_json(self):
        args = ['--archive', self.archive, '--expected-sha256', self.sealed.sha256]
        for module, command in (('aimusic.audio.showcase', 'verify'),
                                ('aimusic.app.cli', 'verify-audio-showcase')):
            result = self.cli(module, command, *args)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(result.stderr, b'')
            self.assertEqual(result.stdout, canonical_bytes({
                'schema': 'aimusic.showcase-result/1', 'operation': 'verify',
                'archive': str(self.archive), 'archive_sha256': self.sealed.sha256}))
            failed = self.cli(module, command, '--archive', self.archive, '--expected-sha256', '0' * 64)
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(failed.stdout, b'')
            self.assertNotIn(b'Traceback', failed.stderr)

    def test_missing_arguments_and_unknown_abbreviated_options_never_emit_success(self):
        for module, command in (('aimusic.audio.showcase', 'generate'),
                                ('aimusic.audio.showcase', 'verify'),
                                ('aimusic.app.cli', 'generate-audio-showcase')):
            for tail in ((), ('--unexpected',), ('--pack', str(self.root))):
                result = self.cli(module, command, *tail)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b'')

    def test_help_and_actual_verification_are_stdlib_only_without_renderer_imports(self):
        program = '''
import importlib.abc
import runpy
import sys
sys.path.insert(0, sys.argv[1])
class Deny(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.split('.')[0] in {'numpy', 'mido', 'yaml', 'soundfile', 'pretty_midi',
                                      'fluidsynth', 'torch', 'socket', 'http', 'urllib', 'ctypes'}
                or fullname.startswith(('aimusic.audio.render', 'aimusic.audio.orchestrator',
                                        'aimusic.audio.showcase_matrix', 'aimusic.audio.showcase_bridge',
                                        'aimusic.audio.generation_output'))):
            raise AssertionError('unexpected verification dependency: ' + fullname)
sys.meta_path.insert(0, Deny())
sys.argv = ['showcase', *sys.argv[2:]]
runpy.run_module('aimusic.audio.showcase', run_name='__main__')
'''
        for args in (['--help'], ['generate', '--help'], ['verify', '--help'],
                     ['verify', '--archive', str(self.archive), '--expected-sha256', self.sealed.sha256]):
            result = subprocess.run([sys.executable, '-I', '-S', '-c', program,
                                     str(PACKAGE_ROOT), *args],
                                    capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertTrue(result.stdout)

    def test_core_help_does_not_import_audio_or_optional_extras(self):
        program = '''
import importlib.abc
import runpy
import sys
class Deny(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('aimusic.audio') or fullname.split('.')[0] in {
                'yaml', 'soundfile', 'pretty_midi', 'fluidsynth', 'pydantic', 'torch'}:
            raise AssertionError('unexpected core dependency: ' + fullname)
sys.meta_path.insert(0, Deny())
sys.argv = ['aimusic', *sys.argv[1:]]
runpy.run_module('aimusic.app.cli', run_name='__main__')
'''
        for args in (['--help'], ['generate-audio-showcase', '--help'], ['verify-audio-showcase', '--help']):
            result = subprocess.run([sys.executable, '-c', program, *args], capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertIn(b'generate-audio-showcase' if args == ['--help'] else b'usage:', result.stdout)

    def test_generation_success_and_failure_redirect_backend_noise_away_from_stdout(self):
        module = importlib.import_module('aimusic.audio.showcase')
        args = ['generate', '--package', str(self.root / 'package'), '--soundfont', str(self.root / 'asset.sf2'),
                '--soundfont-license', str(self.root / 'LICENSE.txt'), '--asset-name', 'Asset',
                '--asset-approval-reference', 'approval', '--work-root', str(self.root / 'new-work'),
                '--out', str(self.root / 'new.zip')]
        def generated(**kwargs):
            print('backend diagnostic, not a success record')
            return module.BuildResult(kwargs['out'], self.sealed.sha256)
        for failure in (False, True):
            stdout, stderr = io.StringIO(), io.StringIO()
            effect = RuntimeError('failed renderer') if failure else generated
            with patch.object(module, 'build_showcase', side_effect=effect), redirect_stdout(stdout), redirect_stderr(stderr):
                code = module.main(args)
            self.assertEqual(code, 1 if failure else 0)
            if failure:
                self.assertEqual(stdout.getvalue(), '')
                self.assertIn('failed renderer', stderr.getvalue())
            else:
                self.assertEqual(stdout.getvalue().encode(), canonical_bytes({
                    'schema': 'aimusic.showcase-result/1', 'operation': 'generate',
                    'archive': str(self.root / 'new.zip'), 'archive_sha256': self.sealed.sha256}))
                self.assertIn('backend diagnostic', stderr.getvalue())

    def test_top_level_generation_is_lazy_dispatch_to_direct_entry_point(self):
        from aimusic.app import cli
        module = importlib.import_module('aimusic.audio.showcase')
        args = ['generate-audio-showcase', '--package', '/caller/package', '--soundfont', '/caller/asset.sf2',
                '--soundfont-license', '/caller/LICENSE.txt', '--asset-name', 'Asset',
                '--asset-approval-reference', 'approval', '--work-root', '/caller/new-work', '--out', '/caller/new.zip']
        with patch.object(module, 'main', return_value=0) as direct, patch.object(sys, 'argv', ['aimusic', *args]):
            with self.assertRaises(SystemExit) as exited:
                cli.main()
        self.assertEqual(exited.exception.code, 0)
        self.assertEqual(direct.call_args.args[0], ['generate', *args[1:]])


    def test_fd_and_child_diagnostics_stay_on_stderr_on_success_and_failure(self):
        program = r"""
import importlib
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
module = importlib.import_module('aimusic.audio.showcase')
fail = sys.argv[1] == 'fail'
def generate(**kwargs):
    print('python diagnostic')
    os.write(1, b'fd diagnostic\n')
    if os.name == 'posix':
        import ctypes
        ctypes.CDLL(None).printf(b'buffered native diagnostic\n')
    subprocess.run([sys.executable, '-c', 'print("child diagnostic")'], check=True)
    if fail:
        raise RuntimeError('renderer failed after diagnostics')
    return module.BuildResult(Path('/caller/out.zip'), 'a' * 64)
args = ['generate', '--package', '/caller/package', '--soundfont', '/caller/asset.sf2',
        '--soundfont-license', '/caller/LICENSE.txt', '--asset-name', 'Asset',
        '--asset-approval-reference', 'approval', '--work-root', '/caller/work', '--out', '/caller/out.zip']
with patch.object(module, 'build_showcase', side_effect=generate):
    code = module.main(args)
    # stdout must be restored even after failure.
    sys.stdout.flush()
    os.write(1, b'after generation\n')
    raise SystemExit(code)
"""
        for failure in (False, True):
            with self.subTest(failure=failure):
                result = subprocess.run([sys.executable, '-c', program, 'fail' if failure else 'ok'],
                                        capture_output=True, timeout=30)
                self.assertEqual(result.returncode, int(failure), result.stderr.decode())
                expected = b'' if failure else canonical_bytes({
                    'schema': 'aimusic.showcase-result/1', 'operation': 'generate',
                    'archive': str(Path('/caller/out.zip')), 'archive_sha256': 'a' * 64})
                self.assertEqual(result.stdout, expected + b'after generation\n')
                if sys.platform != 'win32':
                    self.assertIn(b'buffered native diagnostic', result.stderr)
                for diagnostic in (b'python diagnostic', b'fd diagnostic', b'child diagnostic'):
                    self.assertIn(diagnostic, result.stderr)


    def test_windows_child_handle_tracks_current_fd_not_closed_previous_handle(self):
        import ctypes
        from aimusic.audio.generation_output import _sync_windows_stdout
        with patch.object(ctypes, 'WinDLL', create=True) as dll, patch('importlib.import_module') as crt:
            crt.return_value.get_osfhandle.side_effect = [201, 301]
            _sync_windows_stdout()
            _sync_windows_stdout()  # After restoring fd 1, its native handle changes.
            self.assertEqual([call.args for call in dll.return_value.SetStdHandle.call_args_list],
                             [(2**32 - 11, 201), (2**32 - 11, 301)])
