"""Asset-free TiMidity scratch containment and cleanup regressions."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np

from aimusic.audio.render import headless_r
from aimusic.audio.render.registry import RenderRequest


class TestHeadlessScratch(unittest.TestCase):
    def test_timidity_scratch_is_private_and_cleaned_on_success_or_failure(self) -> None:
        for failure in (None, 'subprocess', 'audio_read', 'sample_rate'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve(strict=True)
                parent = root / 'private-output'
                parent.mkdir()
                sentinel = parent / 'keep.txt'
                sentinel.write_bytes(b'untouched')
                palette = root / 'palette.json'
                palette.write_text(json.dumps({'lead': {'timidity': True}}))
                executable = root / 'fake-timidity'
                executable.write_bytes(b'never executed')
                midi = root / 'source.mid'
                midi.write_bytes(b'never parsed: subprocess is mocked')
                request = RenderRequest(midi, parent / 'lead.wav', {}, 'direct_12', 8000, .01, 0, None, {})
                with patch.object(headless_r.shutil, 'which', return_value=str(executable)):
                    backend = headless_r.build_backend({'headless_palette': str(palette)}, 'lead')
                waves: list[Path] = []

                def run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                    self.assertEqual(kwargs, {'check': True, 'capture_output': True, 'text': True})
                    self.assertEqual(args[0], str(executable))
                    self.assertEqual(args[-1], str(midi))
                    wave = Path(args[args.index('-o') + 1])
                    waves.append(wave)
                    self.assertEqual(wave.name, 'stem.wav')
                    self.assertEqual(wave.parent.parent, request.output_path.parent)
                    self.assertTrue(wave.parent.name.startswith('.timidity-'))
                    self.assertTrue(wave.parent.is_dir())
                    wave.write_bytes(b'synthetic temporary audio')
                    if failure == 'subprocess':
                        raise subprocess.CalledProcessError(1, args)
                    return subprocess.CompletedProcess(args, 0, '', '')

                def read(wave: Path, **kwargs: Any) -> tuple[Any, int]:
                    self.assertEqual(wave, waves[0])
                    self.assertTrue(wave.is_file())
                    self.assertEqual(kwargs, {'frames': 80, 'dtype': 'float32', 'always_2d': True})
                    if failure == 'audio_read':
                        raise RuntimeError('synthetic read failure')
                    return np.full((80, 2), .1, dtype=np.float32), 16000 if failure == 'sample_rate' else 8000

                with (
                    patch.object(headless_r.tempfile, 'TemporaryDirectory', wraps=tempfile.TemporaryDirectory) as scratch,
                    patch.object(Path, 'resolve', autospec=True, side_effect=Path.resolve) as resolve,
                    patch.object(headless_r.subprocess, 'run', side_effect=run) as process,
                    patch.object(headless_r.sf, 'read', side_effect=read) as load,
                ):
                    if failure is None:
                        self.assertEqual(backend.render(request), request.output_path)
                        self.assertTrue(request.output_path.is_file())
                    else:
                        expected = {'subprocess': subprocess.CalledProcessError,
                                    'audio_read': RuntimeError, 'sample_rate': ValueError}[failure]
                        with self.assertRaises(expected):
                            backend.render(request)
                        self.assertFalse(request.output_path.exists())
                    scratch.assert_called_once_with(prefix='.timidity-', dir=request.output_path.parent)
                    process.assert_called_once()
                    resolve.assert_any_call(waves[0].parent, strict=True)
                    if failure == 'subprocess':
                        load.assert_not_called()
                    else:
                        load.assert_called_once()
                self.assertFalse(waves[0].parent.exists())
                self.assertEqual(sentinel.read_bytes(), b'untouched')
                expected_names = {'keep.txt', 'lead.wav'} if failure is None else {'keep.txt'}
                self.assertEqual({path.name for path in parent.iterdir()}, expected_names)


if __name__ == '__main__':
    unittest.main()
