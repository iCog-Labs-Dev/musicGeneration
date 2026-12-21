"""Architecture guardrails for the audio-pipeline quarantine (PDF §2.4).

Three rules:

1. No module under ``aimusic/`` outside ``aimusic/audio/`` may import ``aimusic.audio``.
2. ``aimusic.audio`` may import only ``aimusic.core.*`` and ``aimusic.theory.*``
   from the symbolic half (never ``planning``, ``decode``, ``scoring``, ``ml``, …).
3. Importing ``aimusic.core`` must not pull heavy audio/ML binaries
   (``torch``, ``librosa``, ``madmom``, ``demucs``).
"""

from __future__ import annotations

import ast
import aimusic
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AIMUSIC = Path(aimusic.__file__).resolve().parent
ALLOWED_AUDIO_AIMUSIC_PREFIXES = ("aimusic.core", "aimusic.theory", "aimusic.audio")


def _iter_py_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _imported_modules(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def _calls_guarded_endpoint(tree: ast.AST) -> bool:
    """Recognize direct or module-qualified use; an unused import is insufficient."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "invoke_guarded_endpoint":
            return True
        if isinstance(node.func, ast.Attribute) and node.func.attr == "invoke_guarded_endpoint":
            return True
    return False


def _unguarded_endpoint_entries(tree: ast.Module) -> list[str]:
    """Return public adapter entries and import-time calls lacking the seam."""
    violations: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_") and not _calls_guarded_endpoint(node):
                violations.append(node.name)
        elif isinstance(node, ast.ClassDef):
            for member in node.body:
                if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                is_entry = not member.name.startswith("_") or member.name == "__call__"
                if is_entry and not _calls_guarded_endpoint(member):
                    violations.append(f"{node.name}.{member.name}")
        elif not isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                continue  # module docstring
            if any(isinstance(child, ast.Call) for child in ast.walk(node)):
                violations.append("<module>")
    return violations


class TestArchitectureGuardrails(unittest.TestCase):
    def test_package_sources_exist_so_scan_cannot_pass_vacuously(self) -> None:
        self.assertTrue((AIMUSIC / 'core').is_dir())
        self.assertTrue((AIMUSIC / 'audio').is_dir())
        self.assertGreater(len(_iter_py_files(AIMUSIC)), 20)

    def test_no_non_audio_module_imports_aimusic_audio(self) -> None:
        """Rule 1: symbolic packages must not import the audio quarantine."""
        violations: list[str] = []
        for path in _iter_py_files(AIMUSIC):
            try:
                path.relative_to(AIMUSIC / "audio")
                continue
            except ValueError:
                pass
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for name in _imported_modules(tree):
                if name == "aimusic.audio" or name.startswith("aimusic.audio."):
                    violations.append(f"{path.relative_to(AIMUSIC)} imports {name}")
        self.assertEqual(violations, [], msg="Rule 1 violated:\n" + "\n".join(violations))

    def test_audio_only_imports_core_and_theory_from_aimusic(self) -> None:
        """Rule 2: audio may only reach into core and theory."""
        audio_root = AIMUSIC / "audio"
        if not audio_root.is_dir():
            self.skipTest("aimusic.audio not present yet")
        violations: list[str] = []
        for path in _iter_py_files(audio_root):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for name in _imported_modules(tree):
                if not name.startswith("aimusic."):
                    continue
                if any(name == p or name.startswith(p + ".") for p in ALLOWED_AUDIO_AIMUSIC_PREFIXES):
                    continue
                violations.append(f"{path.relative_to(AIMUSIC)} imports {name}")
        self.assertEqual(violations, [], msg="Rule 2 violated:\n" + "\n".join(violations))

    def test_core_import_does_not_pull_heavy_audio_deps(self) -> None:
        """Rule 3: a fresh subprocess importing aimusic.core stays light."""
        code = (
            "import sys\n"
            "import aimusic.core\n"
            "forbidden = {'torch', 'librosa', 'madmom', 'demucs'}\n"
            "loaded = forbidden.intersection(sys.modules)\n"
            "assert not loaded, loaded\n"
            "print('ok')\n"
        )
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertIn("ok", proc.stdout)

    def test_optional_endpoint_adapters_use_the_guarded_seam(self) -> None:
        """Provider adapters cannot become a second, unguarded call path."""
        seam = AIMUSIC / "audio" / "endpoint_admission.py"
        self.assertTrue(seam.is_file(), "the fail-closed endpoint seam must exist")
        direct = ast.parse("from aimusic.audio import endpoint_admission\nprovider.call()")
        guarded = ast.parse("endpoint_admission.invoke_guarded_endpoint(decision, budget=b, endpoint=call)")
        self.assertFalse(_calls_guarded_endpoint(direct), "unused imports must not satisfy the guard")
        self.assertTrue(_calls_guarded_endpoint(guarded))
        mixed = ast.parse(
            "def guarded():\n"
            "    return invoke_guarded_endpoint(decision, budget=b, endpoint=call)\n"
            "def bypass():\n"
            "    return provider.call()\n"
        )
        self.assertEqual(_unguarded_endpoint_entries(mixed), ["bypass"])
        self.assertEqual(_unguarded_endpoint_entries(direct), ["<module>"])
        provider_root = AIMUSIC / "audio" / "restyle"
        for path in _iter_py_files(provider_root) if provider_root.is_dir() else ():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            self.assertEqual(
                _unguarded_endpoint_entries(tree), [],
                msg=f"{path.relative_to(AIMUSIC)} has unguarded endpoint entries",
            )


if __name__ == "__main__":
    unittest.main()
