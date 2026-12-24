"""Executable POSIX and PowerShell documentation using deterministic fixtures."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

from tests import test_audio_scoring_cli as fixtures


class ScoringDocumentationTests(unittest.TestCase):
    def commands(self, language: str) -> str:
        root = Path(__file__).resolve().parents[1]
        text = (root / 'docs/audio-scoring-cli.md').read_text()
        block, = re.findall(r'```' + language + r'\n(.*?)```', text, re.S)
        return block

    def run_block(self, language: str, *, native: bool = False) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            fixtures.DirectScoringTests().fixture(root)
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
            block = self.commands(language)
            if language == 'sh':
                block = block.replace('python ', shlex.quote(sys.executable) + ' ')
                result = subprocess.run(['sh', '-eu', '-c', block], cwd=root, env=env,
                                        capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(len(result.stdout.splitlines()), 2)
            elif native:
                block = block.replace('python ', '& "' + sys.executable + '" ')
                result = subprocess.run(['pwsh', '-NoProfile', '-NonInteractive', '-Command', block],
                                        cwd=root, env=env, capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(len(result.stdout.splitlines()), 2)
            else:
                # This documented subset has only double-quoted literals, no
                # expansions/operators; execute exactly the resulting argv.
                for line in block.replace('`\n', '').strip().splitlines():
                    arguments = shlex.split(line)
                    self.assertEqual(arguments[0], 'python')
                    result = subprocess.run([sys.executable, *arguments[1:]], cwd=root, env=env,
                                            capture_output=True, text=True, timeout=120)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(json.loads(result.stdout)['state'], 'passed')

    def test_posix_commands(self):
        self.run_block('sh')

    def test_powershell_argument_vectors(self):
        self.run_block('powershell')

    @unittest.skipUnless(shutil.which('pwsh'), 'native PowerShell is not installed')
    def test_native_powershell_commands(self):
        self.run_block('powershell', native=True)
