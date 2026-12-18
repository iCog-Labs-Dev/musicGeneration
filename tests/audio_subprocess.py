"""Bound build and runbook subprocesses used by the installed-wheel tests."""

import os
from pathlib import Path
import subprocess
import tempfile


def run_audio_test_command(
    args: list[str], *, cwd: Path, env: dict[str, str], timeout: int,
) -> subprocess.CompletedProcess[str]:
    if os.name != "nt":
        return subprocess.run(
            args, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", timeout=timeout,
        )

    # Windows wheel builds and PowerShell scripts can start multiple interpreters.
    # File-backed output avoids pipe reads waiting on handles inherited by children.
    timeout = max(timeout, 600)
    with (
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as stdout,
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as stderr,
    ):
        process = subprocess.Popen(args, cwd=cwd, env=env, stdout=stdout, stderr=stderr)
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            try:
                subprocess.run(
                    ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=10,
                )
            except (OSError, subprocess.TimeoutExpired) as cleanup_error:
                exc.add_note(f"Process tree cleanup failed: {cleanup_error}")
            if process.poll() is None:
                try:
                    process.kill()
                    process.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired) as cleanup_error:
                    exc.add_note(f"Parent process cleanup failed: {cleanup_error}")
            stdout.seek(0)
            stderr.seek(0)
            out_bytes = bytes(stdout.buffer.read())
            err_bytes = bytes(stderr.buffer.read())
            exc.output = out_bytes
            exc.stderr = err_bytes
            exc.add_note(f"stdout:\n{out_bytes.decode('utf-8', errors='replace')}\n"
                         f"stderr:\n{err_bytes.decode('utf-8', errors='replace')}")
            raise
        stdout.seek(0)
        stderr.seek(0)
        return subprocess.CompletedProcess(args, returncode, stdout.read(), stderr.read())
