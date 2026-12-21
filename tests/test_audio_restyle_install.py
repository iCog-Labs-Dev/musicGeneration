"""Isolated wheel dependency lanes; no provider, bridge, native asset or network."""
from __future__ import annotations

from importlib import metadata, util
from email import message_from_bytes
import os
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from zipfile import ZipFile

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]


def copy_dependencies(names: list[str], destination: Path) -> None:
    """Supply explicit installed distributions, not site-packages or editable hooks."""
    pending = [(name, "") for name in names]
    copied: set[str] = set()
    while pending:
        name, extra = pending.pop()
        if name in copied:
            continue
        copied.add(name)
        dist = metadata.distribution(name)
        for text in dist.requires or ():
            requirement = Requirement(text)
            if requirement.marker is None or requirement.marker.evaluate({"extra": extra}):
                pending.append((requirement.name, ""))
        for item in dist.files or ():
            relative = Path(str(item))
            if relative.is_absolute() or ".." in relative.parts or relative.suffix in (".pth", ".pyc"):
                continue
            original = Path(str(dist.locate_file(item)))
            if original.is_file():
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, target)


class TestRestyleInstall(unittest.TestCase):
    def test_clean_core_audio_and_optional_restyle_wheel_imports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / "source"
            source.mkdir()
            shutil.copytree(ROOT / "aimusic", source / "aimusic",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            for name in ("pyproject.toml", "readme.md"):
                shutil.copyfile(ROOT / name, source / name)
            env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}

            def run(*args: str) -> None:
                result = subprocess.run([sys.executable, *args], cwd=root, env=env,
                                        text=True, capture_output=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            run("-I", "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--no-index",
                "--wheel-dir", str(root / "wheels"), str(source))
            wheel, = (root / "wheels").glob("aimusic-*.whl")
            with ZipFile(wheel) as archive:
                meta = message_from_bytes(archive.read("aimusic-0.1.0.dist-info/METADATA"))
            requirements = [Requirement(text) for text in meta.get_all("Requires-Dist", [])]
            core = {r.name for r in requirements if r.marker is None}
            self.assertEqual(core, {"numpy", "mido"})
            for name, specifier in (("httpx", ">=0.29.0,<0.30"), ("vcrpy", ">=8.2.0,<8.3")):
                req, = (r for r in requirements if r.name == name)
                self.assertEqual(req.specifier, Requirement(name + specifier).specifier)
                assert req.marker is not None
                self.assertFalse(req.marker.evaluate({"extra": "audio"}))
                self.assertTrue(req.marker.evaluate({"extra": "audio-restyle"}))
            shutil.rmtree(source)
            from tests.test_audio_restyle_orchestration import fixture
            fixture_root = root / 'fixture-data'
            fixture_root.mkdir()
            context, config = fixture(fixture_root)
            config['restyle']['chunk']['max_duration_sec'] = 190.0
            import yaml
            profile = fixture_root / 'profile.yaml'
            profile.write_text(yaml.safe_dump(config))
            env.pop('STABILITY_API_KEY', None)
            env['AIMUSIC_AUDIO_BACKEND'] = 'native'
            for extra in ("", "audio", "audio-restyle"):
                with self.subTest(extra=extra):
                    if extra == "audio-restyle" and (util.find_spec("httpx") is None or util.find_spec("vcr") is None):
                        self.skipTest("optional import lane requires .[audio-restyle]")
                    installed = root / (extra or "core")
                    run("-I", "-m", "pip", "install", "--no-deps", "--no-index", "--target", str(installed), str(wheel))
                    wanted = {extra, "audio"} if extra == "audio-restyle" else {extra}
                    names = [r.name for r in requirements if r.name != "aimusic" and (
                        r.marker is None or any(r.marker.evaluate({"extra": e}) for e in wanted))]
                    copy_dependencies(names, installed)
                    run("-I", "-S", "-c", textwrap.dedent('''\
                        import importlib.util
                        import sys
                        from pathlib import Path
                        installed, checkout = map(Path, sys.argv[1:3])
                        extra = sys.argv[3]
                        examples = sys.argv[4]
                        sys.path.insert(0, str(installed))
                        assert all(not Path(p).resolve().is_relative_to(checkout) for p in sys.path)
                        import aimusic
                        import aimusic.core
                        from aimusic.app import cli
                        assert Path(aimusic.__file__).is_relative_to(installed)
                        import contextlib
                        import io
                        sys.argv = ['aimusic', 'render-audio', '--help']
                        with contextlib.redirect_stdout(io.StringIO()):
                            try:
                                cli.main()
                            except SystemExit as exc:
                                assert exc.code == 0
                        assert 'aimusic.audio' not in sys.modules
                        assert not {'httpx', 'vcr', 'yaml', 'soundfile', 'm2a'} & sys.modules.keys()
                        if extra:
                            import json
                            from aimusic.audio.config import load_audio_config
                            config = load_audio_config('m3')
                            assert not config.stages.prompts and not config.stages.restyle
                            assert 'httpx' not in sys.modules and 'vcr' not in sys.modules
                            for index, example in enumerate(json.loads(examples)):
                                path = Path('example-' + str(index) + '.yaml')
                                path.write_text(example)
                                configured = load_audio_config(path)
                                assert configured.restyle.mode == (None, 'mock', 'replay')[index]
                                assert configured.stages.restyle == (index > 0)
                                assert configured.stages.prompts == (index > 0)
                                assert configured.restyle.search.max_candidates == 1
                        if extra == 'audio-restyle':
                            import httpx
                            import vcr
                            assert Path(httpx.__file__).is_relative_to(installed)
                            assert Path(vcr.__file__).is_relative_to(installed)
                        else:
                            assert importlib.util.find_spec('httpx') is None
                            assert importlib.util.find_spec('vcr') is None
                        assert importlib.util.find_spec('m2a') is None
                        assert importlib.util.find_spec('torch') is None
                        '''), str(installed), str(ROOT), extra, json.dumps(re.findall(
                            r"```yaml\n(.*?)```", (ROOT / "docs/audio-restyle-config.md").read_text(), re.DOTALL)))

                    if extra == 'audio-restyle':
                        run('-I', '-S', '-c', textwrap.dedent("""\
                            import sys
                            from pathlib import Path
                            from unittest.mock import patch
                            installed, package, profile, workspace = map(Path, sys.argv[1:])
                            sys.path.insert(0, str(installed))
                            import aimusic
                            assert Path(aimusic.__file__).is_relative_to(installed)
                            from aimusic.app import cli
                            from aimusic.audio.restyle_cassette import shared_vcr, validate_cassette
                            from aimusic.audio.restyle_verify import verify_run
                            cassette = workspace / 'wheel-synthetic.yaml'
                            def invoke(mode):
                                out = workspace / ('wheel-' + mode)
                                sys.argv = ['aimusic', 'render-audio', str(package), '--no-validate-only',
                                            '--profile', str(profile), '--restyle-mode', mode, '--out', str(out)]
                                if mode == 'replay':
                                    sys.argv += ['--restyle-cassette', str(cassette)]
                                assert cli.main() == 0
                                with patch('aimusic.audio.scoring.graph.produce_report', side_effect=AssertionError('DSP')):
                                    assert verify_run(out)['mode'] == mode
                            with patch('socket.socket.connect', side_effect=AssertionError('network')):
                                with shared_vcr(record_mode='once').use_cassette(str(cassette)):
                                    invoke('mock')
                                validate_cassette(cassette)
                                invoke('replay')
                            assert 'm2a' not in sys.modules and 'torch' not in sys.modules
                            """), str(installed), str(context.package.root), str(profile), str(root))
