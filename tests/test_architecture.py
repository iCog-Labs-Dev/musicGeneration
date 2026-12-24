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


def _is_guard_call(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    return ((isinstance(node.func, ast.Name) and node.func.id == "invoke_guarded_endpoint")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "invoke_guarded_endpoint"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "endpoint_admission"))


# Exact reviewed validation operations in StableAudioEndpoint.invoke. Unknown
# calls fail closed: a denylist of method names cannot catch helpers or aliases.
_PRE_GUARD_CALLS = frozenset({
    "request.__post_init__", "attempt.__post_init__", "len", "isinstance", "type",
    "hashlib.sha256", "hashlib.sha256(source_wav).hexdigest", "credential.strip",
    "replay_active", "budget.for_attempt", "ValueError", "PermissionError", "RuntimeError",
})
_PRE_GUARD_BINDINGS = frozenset(name.split(".")[0] for name in _PRE_GUARD_CALLS) | {
    "invoke_guarded_endpoint", "endpoint_admission", "source_wav",
}


def _pre_guard_nodes(node: ast.AST):
    """Visit eagerly evaluated nodes, including lambda defaults but not bodies."""
    yield node
    for child in ast.iter_child_nodes(node):
        if isinstance(node, ast.Lambda) and child is node.body:
            continue
        yield from _pre_guard_nodes(child)


def _safe_before_guard(node: ast.AST) -> bool:
    for child in _pre_guard_nodes(node):
        if isinstance(child, (ast.Return, ast.Yield, ast.YieldFrom, ast.Await,
                              ast.With, ast.AsyncWith, ast.Import, ast.ImportFrom,
                              ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return False
        if isinstance(child, ast.Call) and ast.unparse(child.func) not in _PRE_GUARD_CALLS:
            return False
        if isinstance(child, (ast.Name, ast.Attribute, ast.Subscript)) and isinstance(child.ctx, (ast.Store, ast.Del)):
            if not isinstance(child, ast.Name) or child.id in _PRE_GUARD_BINDINGS:
                return False
    return True


def _calls_guarded_endpoint(tree: ast.AST) -> bool:
    """Require one final guarded return and only reviewed pure validation before it.

    Deferred callback bodies may invoke the provider. Their defaults and every
    other guard argument execute eagerly, so those are checked as pre-guard code.
    This is a deliberately narrow adapter coding rule, not a Python sandbox.
    """
    if isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef)):
        body = tree.body
        if not body or not isinstance(body[-1], ast.Return) or not _is_guard_call(body[-1].value):
            return False
        # Entry defaults/decorators execute even before a caller reaches the guard.
        if (tree.decorator_list or not _safe_before_guard(tree.args)
                or (tree.returns is not None and not _safe_before_guard(tree.returns))):
            return False
        trusted_globals = _PRE_GUARD_BINDINGS - {"request", "attempt", "budget", "credential", "source_wav"}
        if any(arg.arg in trusted_globals for arg in ast.walk(tree.args) if isinstance(arg, ast.arg)):
            return False
        if not all(_safe_before_guard(statement) for statement in body[:-1]):
            return False
        call = body[-1].value
        assert isinstance(call, ast.Call)
        return all(_safe_before_guard(value) for value in (*call.args, *call.keywords))
    return any(_is_guard_call(node) for node in ast.walk(tree))


def _shadows_guard_validation(node: ast.AST) -> bool:
    """Do not let an effectful import/alias masquerade as reviewed validation."""
    approved = {
        ("hashlib", "hashlib"),
        ("aimusic.audio.restyle_offline.replay_active", "replay_active"),
        ("aimusic.audio.endpoint_admission.invoke_guarded_endpoint", "invoke_guarded_endpoint"),
        ("aimusic.audio.endpoint_admission", "endpoint_admission"),
    }
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        for alias in node.names:
            binding = alias.asname or (alias.name.split(".")[0] if isinstance(node, ast.Import) else alias.name)
            origin = alias.name if isinstance(node, ast.Import) else f"{node.module}.{alias.name}"
            if binding in _PRE_GUARD_BINDINGS and (origin, binding) not in approved:
                return True
    return any(isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del))
               and child.id in _PRE_GUARD_BINDINGS for child in ast.walk(node))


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
        elif _shadows_guard_validation(node):
            violations.append("<module>")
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

    def test_adapter_preguard_effect_bypass_fixtures(self) -> None:
        guarded = "    return invoke_guarded_endpoint(d, budget=b, endpoint=lambda: provider.call())\n"
        prefixes = (
            "    provider()\n",
            "    _invoke_http()\n",
            "    self._helper()\n",
            "    send = provider.call\n    send()\n",
            "    first = self._invoke_http\n    second = first\n    second()\n",
            "    helper = lambda: provider.call()\n    helper()\n",
            "    getattr(provider, 'call')()\n",
            "    open('output', 'w')\n",
            "    cache.lookup()\n",
            "    cache.write()\n",
            "    budget.reserve()\n",
            "    len = provider.call\n    len()\n",
            "    request.__post_init__ = provider.call\n    request.__post_init__()\n",
            "    invoke_guarded_endpoint = provider.call\n",
            "    with transport:\n        pass\n",
            "    def helper(value=provider.call()):\n        pass\n",
        )
        fixtures = ["def invoke():\n" + prefix + guarded for prefix in prefixes]
        fixtures.extend((
            "def invoke():\n    return invoke_guarded_endpoint(d, budget=b, endpoint=provider.call())\n",
            "def invoke():\n    return invoke_guarded_endpoint(provider(), budget=b, endpoint=p)\n",
            "def invoke():\n    return invoke_guarded_endpoint(d, budget=reserve(), endpoint=p)\n",
            "def invoke():\n    return invoke_guarded_endpoint(d, budget=b, endpoint=lambda x=provider(): x)\n",
            "def invoke(value=provider()):\n" + guarded,
            "def invoke() -> provider():\n" + guarded,
            "def invoke():\n    return provider.invoke_guarded_endpoint(d, budget=b, endpoint=p)\n",
            "from transport import post as send\ndef invoke():\n    send()\n" + guarded,
            "def invoke(len):\n    len()\n" + guarded,
            "@provider()\ndef invoke():\n" + guarded,
        ))
        for fixture in fixtures:
            with self.subTest(fixture=fixture):
                self.assertEqual(_unguarded_endpoint_entries(ast.parse(fixture)), ["invoke"])
                method = "class Adapter:\n" + "\n".join("    " + line for line in fixture.splitlines())
                self.assertEqual(_unguarded_endpoint_entries(ast.parse(method)), ["Adapter.invoke"])
        for binding in (
                "from transport import post as replay_active\n",
                "from transport import post as len\n",
                "from transport import guard as invoke_guarded_endpoint\n",
                "replay_active = provider.call\n"):
            fixture = binding + "def invoke():\n    replay_active()\n" + guarded
            with self.subTest(binding=binding):
                self.assertIn("<module>", _unguarded_endpoint_entries(ast.parse(fixture)))
        safe = (
            "def invoke():\n" + guarded,
            "def invoke(request, attempt, source_wav):\n"
            "    request.__post_init__()\n    attempt.__post_init__()\n"
            "    digest = hashlib.sha256(source_wav).hexdigest()\n" + guarded,
        )
        for fixture in safe:
            with self.subTest(safe=fixture):
                self.assertEqual(_unguarded_endpoint_entries(ast.parse(fixture)), [])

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
        fixtures = (
            "def invoke():\n    def unused():\n        return invoke_guarded_endpoint(d, budget=b, endpoint=p)\n    return provider.call()\n",
            "def invoke():\n    if False:\n        return invoke_guarded_endpoint(d, budget=b, endpoint=p)\n    return provider.call()\n",
            "def invoke():\n    if bypass:\n        return provider.call()\n    return invoke_guarded_endpoint(d, budget=b, endpoint=p)\n",
            "def invoke():\n    provider.call()\n    return invoke_guarded_endpoint(d, budget=b, endpoint=p)\n",
        )
        for fixture in fixtures:
            with self.subTest(fixture=fixture):
                self.assertEqual(_unguarded_endpoint_entries(ast.parse(fixture)), ["invoke"])
        provider_root = AIMUSIC / "audio" / "restyle"
        for path in _iter_py_files(provider_root) if provider_root.is_dir() else ():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            self.assertEqual(
                _unguarded_endpoint_entries(tree), [],
                msg=f"{path.relative_to(AIMUSIC)} has unguarded endpoint entries",
            )


if __name__ == "__main__":
    unittest.main()
