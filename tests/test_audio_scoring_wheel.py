"""Offline noneditable wheel: stdlib/mido verification and optional real scoring."""
from __future__ import annotations

from importlib import metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from tests import test_audio_scoring_cli as fixtures


class ScoringWheelTests(unittest.TestCase):
    def test_installed_help_verify_and_optional_offline_score(self):
        checkout = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, installed, wheels = (root / name for name in ('source', 'installed', 'wheels'))
            source.mkdir()
            shutil.copytree(checkout / 'aimusic', source / 'aimusic', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            for name in ('pyproject.toml', 'readme.md'):
                shutil.copyfile(checkout / name, source / name)
            args = fixtures.DirectScoringTests().fixture(root)
            code, stdout, stderr = fixtures.DirectScoringTests().call(args)
            self.assertEqual(code, 0, stdout + stderr)
            env = {k: v for k, v in os.environ.items() if k not in {'PYTHONPATH', 'PYTHONHOME'}}

            def run(*arguments: str):
                process = subprocess.run([sys.executable, *arguments], cwd=root, env=env,
                                         text=True, capture_output=True, timeout=120)
                self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
                return process

            run('-I', '-m', 'pip', 'wheel', '--no-deps', '--no-build-isolation', '--no-index',
                '--wheel-dir', str(wheels), str(source))
            wheel, = wheels.glob('aimusic-*.whl')
            run('-I', '-m', 'pip', 'install', '--no-deps', '--no-index', '--target', str(installed), str(wheel))
            shutil.rmtree(source)
            for dependency in ('mido', 'packaging'):
                self.copy_distribution(dependency, installed)
            script = r'''
import contextlib
import importlib.abc
import io
import json
from pathlib import Path
import sys
sys.path.insert(0, INSTALLED)
assert all(not Path(p).resolve().is_relative_to(Path(CHECKOUT)) for p in sys.path)
from aimusic.app import cli
assert Path(cli.__file__).is_relative_to(Path(INSTALLED))
assert not any(n.startswith('aimusic.audio') for n in sys.modules)
class Deny(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'soundfile', 'yaml', 'pydantic', 'pretty_midi'}:
            raise AssertionError('forbidden dependency: ' + fullname)
        if fullname.startswith('aimusic.audio.scoring.') and fullname.rsplit('.', 1)[-1] in {
                'graph', 'targets', 'notes', 'rhythm', 'tuning', 'tuning_check', 'pcm'}:
            raise AssertionError('forbidden DSP module: ' + fullname)
deny = Deny()
sys.meta_path.insert(0, deny)
for arguments in (['--help'], ['score-audio', '--help'], ['verify-audio-score', '--help']):
    sys.argv = ['aimusic', *arguments]
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            cli.main()
        except SystemExit as exc:
            assert exc.code == 0
assert not any(n.startswith('aimusic.audio') for n in sys.modules)
sys.argv = ['aimusic', 'verify-audio-score', '--targets', 'result/score.targets.json', '--report', 'result/score.report.json']
for name, file in [('reference.mid', 'reference.mid'), ('render.json', 'render.json'), ('candidates/000.wav', 'lead space.wav')]:
    sys.argv += ['--input-name', name, '--input', file]
try:
    cli.main()
except SystemExit as exc:
    assert exc.code == 0
sys.meta_path.remove(deny)
from aimusic.audio.scoring import cli as direct
output = io.StringIO()
with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
    assert direct.main(SCORE_ARGS) == 1
assert json.loads(output.getvalue())['state'] == 'error'
assert not Path('without-extra/score.report.json').exists()
'''.replace('INSTALLED', repr(str(installed))).replace('CHECKOUT', repr(str(checkout))).replace(
                'SCORE_ARGS', repr(args[:-1] + [str(root / 'without-extra')]))
            run('-I', '-S', '-c', script)
            # Only explicit locally installed distribution files, no .pth/editable
            # imports, package downloads, credentials, SoundFonts or rendering.
            for dependency in ('numpy', 'PyYAML', 'soundfile', 'cffi', 'pycparser', 'typing_extensions'):
                self.copy_distribution(dependency, installed)
            score_script = r'''
import contextlib
import io
import json
from pathlib import Path
import socket
import sys
from unittest.mock import patch
sys.path.insert(0, INSTALLED)
from aimusic.audio.scoring import cli
with patch('socket.socket', side_effect=AssertionError('network')):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        assert cli.main(ARGS) == 0
    assert json.loads(output.getvalue())['state'] == 'passed'
assert not any(n in sys.modules for n in ('aimusic.audio.orchestrator', 'aimusic.audio.render.simple_r',
                                         'aimusic.audio.render.fluidsynth_r'))
'''.replace('INSTALLED', repr(str(installed))).replace('ARGS', repr(args[:-1] + [str(root / 'with-extra')]))
            run('-I', '-S', '-c', score_script)

    @staticmethod
    def copy_distribution(name: str, destination: Path) -> None:
        distribution = metadata.distribution(name)
        for item in distribution.files or ():
            relative = Path(str(item))
            if relative.is_absolute() or '..' in relative.parts or relative.suffix in ('.pth', '.pyc'):
                continue
            original = Path(str(distribution.locate_file(item)))
            if original.is_file():
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, target)
