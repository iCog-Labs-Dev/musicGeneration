"""Offline wheel smoke test: installed resources, no editable/checkout imports."""

from __future__ import annotations

import os
import inspect
from importlib import metadata
from packaging.requirements import Requirement
from email import message_from_bytes
from zipfile import ZipFile
import shutil
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import yaml

from aimusic.audio.showcase_archive import assemble_archive
from aimusic.audio.showcase_model import DEPENDENCIES
from tests.audio_subprocess import run_audio_test_command
from tests.test_audio_showcase_archive import payloads
from tests.test_audio_review_matrix import synthetic_renderer

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestAudioWheel(unittest.TestCase):
    def test_installed_profiles_outside_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source, wheels, installed = (root / name for name in ("source", "wheels", "installed"))
            source.mkdir()
            shutil.copytree(REPO_ROOT / "aimusic", source / "aimusic",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            for name in ("pyproject.toml", "readme.md"):
                shutil.copy2(REPO_ROOT / name, source / name)
            env = {key: value for key, value in os.environ.items()
                   if key not in {"PYTHONPATH", "PYTHONHOME"}}

            def run(*args: str) -> None:
                result = run_audio_test_command([sys.executable, "-X", "utf8", *args],
                                                cwd=root, env=env, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            run("-I", "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                "--no-index", "--wheel-dir", str(wheels), str(source))
            built = list(wheels.glob("aimusic-*.whl"))
            self.assertEqual(len(built), 1)
            with ZipFile(built[0]) as wheel:
                meta = message_from_bytes(wheel.read('aimusic-0.1.0.dist-info/METADATA'))
            requirements = meta.get_all('Requires-Dist', [])
            self.assertEqual([r for r in requirements if ';' not in r], ['numpy', 'mido'])
            self.assertIn('pyfluidsynth==1.3.4; extra == "audio-render"', requirements)
            self.assertIn('aimusic[audio]; extra == "audio-render"', requirements)
            run("-I", "-m", "pip", "install", "--no-deps", "--no-index",
                "--target", str(installed), str(built[0]))
            # Supply only the already-installed YAML dependency, offline. Do not
            # expose the host site-packages (which may contain editable aimusic).
            shutil.copytree(Path(yaml.__file__).parent, installed / "yaml")
            # Copy named dependency distribution files, not host site-packages or
            # editable .pth files. This also works when uv's .venv is in checkout.
            dependencies = root / "dependencies"
            pending, copied = list(DEPENDENCIES), set()
            while pending:
                name = pending.pop()
                if name in copied:
                    continue
                copied.add(name)
                distribution = metadata.distribution(name)
                for requirement in distribution.requires or ():
                    dependency = Requirement(requirement)
                    if dependency.marker is None or dependency.marker.evaluate({'extra': ''}):
                        pending.append(dependency.name)
                for item in distribution.files or ():
                    relative = Path(str(item))
                    if relative.is_absolute() or '..' in relative.parts or relative.suffix in ('.pth', '.pyc'):
                        continue
                    original = Path(str(distribution.locate_file(item)))
                    if original.is_file():
                        target = dependencies / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(original, target)
            shutil.rmtree(source)
            run("-I", "-S", "-c", textwrap.dedent("""\
                import os
                import sys
                from pathlib import Path
                installed, checkout = map(Path, sys.argv[1:])
                sys.path.insert(0, str(installed))
                assert 'PYTHONPATH' not in os.environ
                assert not Path.cwd().is_relative_to(checkout)
                assert all(not Path(p).resolve().is_relative_to(checkout) for p in sys.path)
                import aimusic
                from aimusic.audio.config import load_audio_config
                assert Path(aimusic.__file__).is_relative_to(installed)
                for profile, backend, fallback in (
                    (None, 'simple', True), ('preview', 'simple', True),
                    ('listening', 'fluidsynth', False), ('m3', 'simple', True),
                ):
                    config = load_audio_config(profile)
                    raw = config.to_dict()
                    assert config.source_path is None
                    assert raw['render']['backend'] == backend
                    assert raw['render']['allow_simple_fallback'] is fallback
                    assert not raw['stages']['prompts']
                    assert config.restyle.mode is None
                    assert not raw['stages']['restyle']
                    assert not raw['groove']['models']['midi_gpt']
                    assert raw['render']['routing']['comping']['default'] == backend
                for mode in ('mock', 'replay', 'live'):
                    config = load_audio_config('m3', restyle_mode=mode)
                    assert config.restyle.mode == mode
                    assert config.stages.prompts and config.stages.restyle and config.stages.scoring
                assert not any(name in sys.modules for name in (
                    'fluidsynth', 'pretty_midi', 'soundfile', 'torch', 'httpx', 'vcr',
                ))
                # The report module works with stdlib only, from the installed
                # wheel under -I -S (no audio/native dependencies or checkout).
                import base64
                from html.parser import HTMLParser
                import runpy
                import wave
                names = ('fixture-12', 'generated-12', 'reference-19', 'multitrack-19')
                expected = []
                for i, name in enumerate(names):
                    path = Path('four-workflows', name, 'cold', 'stems', 'rough_mix.wav')
                    path.parent.mkdir(parents=True)
                    with wave.open(str(path), 'wb') as stream:
                        stream.setparams((1, 2, 8000, 0, 'NONE', 'none'))
                        stream.writeframes(bytes([i, 0]) * 80)
                    expected.append(path.read_bytes())
                sys.argv = ['listening_review', '--evidence-root', '.', '--out', 'review.html']
                runpy.run_module('aimusic.audio.listening_review', run_name='__main__')
                class Players(HTMLParser):
                    sources = []
                    def handle_starttag(self, tag, attrs):
                        if tag == 'audio':
                            self.sources.append(dict(attrs)['src'])
                players = Players()
                players.feed(Path('review.html').read_text())
                assert len(players.sources) == 4
                assert [base64.b64decode(s.split(',', 1)[1], validate=True)
                        for s in players.sources] == expected
                print('installed wheel profiles and self-contained listening review OK')
                """), str(installed), str(REPO_ROOT))
            # Exercise the installed module command and real preview CLI with
            # copied audio dependencies, still without checkout/editable aimusic.
            run("-I", "-S", "-c", textwrap.dedent("""\
                import os
                import runpy
                import sys
                from pathlib import Path
                installed, checkout = map(Path, sys.argv[1:3])
                sys.path.insert(0, str(installed))
                assert 'PYTHONPATH' not in os.environ
                assert not Path.cwd().is_relative_to(checkout)
                assert all(not Path(p).resolve().is_relative_to(checkout) for p in sys.path)
                import aimusic
                assert Path(aimusic.__file__).resolve().is_relative_to(installed)
                sys.path.insert(0, str(Path('dependencies').resolve()))
                os.environ['AIMUSIC_AUDIO_BACKEND'] = 'native'
                os.environ.pop('AIMUSIC_SOUNDFONT', None)
                for name in ('fixture-12', 'reference-19', 'multitrack-19'):
                    sys.argv = ['demo_sources', name, '--out', name]
                    runpy.run_module('aimusic.audio.demo_sources', run_name='__main__')
                    assert Path(name, 'source.mid').is_file()
                    assert Path(name, 'expected.json').is_file()
                sys.argv = ['aimusic', 'render-midi', 'fixture-12/source.mid',
                            '--profile', 'preview', '--out', 'preview', '--no-validate-only']
                try:
                    runpy.run_module('aimusic.app.cli', run_name='__main__')
                except SystemExit as exc:
                    assert exc.code == 0
                import soundfile
                pcm, rate = soundfile.read('preview/stems/rough_mix.wav')
                assert rate == 48000 and len(pcm) == 780000
                print('installed demo generator and preview OK')
                """), str(installed), str(REPO_ROOT))

            # Stdlib-only installed showcase help/verification, with no checkout,
            # editable imports, renderer, or synthesis assets.
            graph, files = payloads()
            sealed = assemble_archive(showcase=graph, files=files, expected_showcase_sha256=graph.sha256)
            (root / "synthetic-showcase.zip").write_bytes(sealed.data)
            run("-I", "-S", "-c", textwrap.dedent("""\
                import contextlib
                import importlib.abc
                import io
                import sys
                from pathlib import Path
                installed, checkout = map(Path, sys.argv[1:3])
                digest = sys.argv[3]
                sys.path.insert(0, str(installed))
                assert not Path.cwd().is_relative_to(checkout)
                class Deny(importlib.abc.MetaPathFinder):
                    def find_spec(self, fullname, path=None, target=None):
                        if fullname.split('.')[0] in {'numpy', 'mido', 'yaml', 'soundfile', 'fluidsynth', 'm2a'}:
                            raise AssertionError('unexpected optional dependency: ' + fullname)
                sys.meta_path.insert(0, Deny())
                from aimusic.audio import showcase
                from aimusic.audio.showcase_model import canonical_bytes
                assert Path(showcase.__file__).is_relative_to(installed)
                for args in (['--help'], ['generate', '--help'], ['verify', '--help']):
                    output = io.StringIO()
                    with contextlib.redirect_stdout(output):
                        try:
                            showcase.main(args)
                        except SystemExit as exc:
                            assert exc.code == 0
                        else:
                            raise AssertionError('help must exit')
                    assert 'usage:' in output.getvalue()
                output = io.StringIO()
                archive = Path('synthetic-showcase.zip').resolve()
                with contextlib.redirect_stdout(output):
                    assert showcase.main(['verify', '--archive', str(archive), '--expected-sha256', digest]) == 0
                assert output.getvalue().encode() == canonical_bytes({
                    'schema': 'aimusic.showcase-result/1', 'operation': 'verify',
                    'archive': str(archive), 'archive_sha256': digest})
                print('installed stdlib-only showcase help and verification OK')
                """), str(installed), str(REPO_ROOT), sealed.sha256)
            # Pass only the synthetic renderer function text, never import tests or
            # checkout code in the installed process. All generation/admission and
            # publication are real; only FluidSynth and optional bridge probing are
            # boundary doubles, not real SoundFont evidence.
            run("-I", "-S", "-c", textwrap.dedent("""\
                import contextlib
                import io
                import json
                import os
                import sys
                from pathlib import Path
                from unittest.mock import patch
                installed, checkout = map(Path, sys.argv[1:3])
                synthetic_source = sys.argv[3]
                sys.path.insert(0, str(installed))
                assert not Path.cwd().is_relative_to(checkout)
                assert all(not Path(p).resolve().is_relative_to(checkout) for p in sys.path)
                import aimusic
                assert Path(aimusic.__file__).is_relative_to(installed)
                sys.path.insert(0, str(Path('dependencies').resolve()))
                from aimusic.app import cli
                # Installed top-level help is lazy: it needs core, not audio extras.
                for command in ('generate-audio-showcase', 'verify-audio-showcase'):
                    sys.argv = ['aimusic', command, '--help']
                    with contextlib.redirect_stdout(io.StringIO()):
                        try:
                            cli.main()
                        except SystemExit as exc:
                            assert exc.code == 0
                sys.argv = ['aimusic', 'generate', '--seed', '11', '--beats', '4', '--out', str(Path('package').resolve())]
                with contextlib.redirect_stdout(io.StringIO()):
                    cli.main()
                packages = list(Path('package').glob('run_*'))
                assert len(packages) == 1
                import numpy as np
                import soundfile as sf
                from aimusic.audio.midi_events import MidiEvents
                from aimusic.audio.render import registry
                from aimusic.audio.render.registry import RendererBackend, RendererCapabilities
                from aimusic.audio.render.tuning import channel_pitch_evidence
                from aimusic.audio.render.util import render_frames
                from aimusic.audio.showcase_bridge import BridgeProbe
                from aimusic.audio import showcase
                from aimusic.audio.showcase_model import canonical_bytes
                exec(synthetic_source)
                backend = RendererBackend('fluidsynth', 'synthetic-test-only',
                    RendererCapabilities(('direct_12', 'channel_pitch')), 'a' * 64,
                    (('libfluidsynth', 'synthetic-test-only'),), synthetic_renderer)
                asset, license_file = Path('synthetic.sf2').resolve(), Path('LICENSE.txt').resolve()
                asset.write_bytes(b'not a real SoundFont')
                license_file.write_text('synthetic approval')
                archive, work = Path('generated-showcase.zip').resolve(), Path('showcase-work').resolve()
                args = ['generate', '--package', str(packages[0].resolve()), '--soundfont', str(asset),
                        '--soundfont-license', str(license_file), '--asset-name', 'Synthetic',
                        '--asset-approval-reference', 'test-approval', '--work-root', str(work), '--out', str(archive)]
                output = io.StringIO()
                with patch.dict(registry._BACKENDS, {'fluidsynth': lambda asset: backend}), patch(
                        'aimusic.audio.showcase_bridge.probe_bridge', return_value=BridgeProbe(None, 'not_installed')):
                    with contextlib.redirect_stdout(output):
                        assert showcase.main(args) == 0
                result = json.loads(output.getvalue())
                assert output.getvalue().encode() == canonical_bytes(result)
                verified = showcase.verify_archive(archive, expected_sha256=result['archive_sha256'])
                assert verified.showcase.code_revision.startswith('audio-sha256:')
                assert verified.showcase.bridge.status == 'unavailable'
                assert len(verified.showcase.conditions) == 10
                print('installed synthetic showcase generation and publication OK')
                """), str(installed), str(REPO_ROOT), inspect.getsource(synthetic_renderer))
