"""M3 CLI controls remain explicit, lazy, and paid-off by default."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
import inspect
import unittest
from unittest.mock import Mock, patch


class TestRestyleCLI(unittest.TestCase):
    def test_help_exposes_controls_without_importing_audio_or_clients(self):
        code = """
import contextlib, io, sys
from aimusic.app.cli import main
sys.argv = ['aimusic', 'render-audio', '--help']
with contextlib.redirect_stdout(io.StringIO()) as output:
    try: main()
    except SystemExit as exc: assert exc.code == 0
text = output.getvalue()
for option in ('--restyle-mode', '--restyle-cassette', '--restyle-diagnostics', '--allow-paid-restyle'):
    assert option in text
assert not any(name.startswith('aimusic.audio') for name in sys.modules)
assert 'httpx' not in sys.modules and 'vcr' not in sys.modules
"""
        result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                                text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_entry_rejects_contradictory_controls_before_loading_config(self):
        from aimusic.audio.entry import render_audio

        cases = (
            {"restyle_mode": "replay"},
            {"restyle_mode": "mock", "cassette_path": "x.yaml"},
            {"restyle_mode": "mock", "allow_paid_restyle": True},
            {"restyle_mode": "live", "allow_paid_restyle": False},
            {"restyle_mode": None, "allow_paid_restyle": True},
        )
        for options in cases:
            with self.subTest(options=options), \
                    patch("aimusic.audio.entry.load_audio_config") as load, \
                    self.assertRaises(ValueError):
                render_audio("missing", **options)
            load.assert_not_called()

    def test_explicit_mock_runtime_has_no_credential_field(self):
        from aimusic.audio.entry import render_audio

        self.assertNotIn("credential", inspect.signature(render_audio).parameters)
        config = Mock()
        config.stages = Mock()
        config.stages.analysis = True
        config.stages.expressivization = True
        config.stages.render = True
        config.stages.prompts = True
        config.stages.restyle = True
        config.stages.scoring = True
        config.stages.mixmaster = False
        config.render.backend = "simple"
        config.source_path = Path("m3")
        config.paths.output_dir = "unused"
        with tempfile.TemporaryDirectory() as tmp, \
                patch("aimusic.audio.entry.load_audio_config", return_value=config) as load, \
                patch("aimusic.audio.entry.from_score") as from_score, \
                patch("aimusic.audio.entry.validate_package") as validate, \
                patch("aimusic.audio.entry._format_validation_report", return_value="ok\n"):
            validate.return_value = Mock(run_id="run")
            self.assertEqual(render_audio(tmp, restyle_mode="mock", validate_only=True), 0)
        load.assert_called_once_with(None, restyle_mode="mock")
        from_score.assert_called_once()


if __name__ == "__main__":
    unittest.main()
