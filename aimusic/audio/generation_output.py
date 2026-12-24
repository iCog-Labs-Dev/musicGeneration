"""Process-global CLI diagnostic routing; never used by verification or help."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout
import ctypes
import os
import sys


def _flush_native() -> None:
    # Native renderers may buffer stdio until process exit, after fd restoration.
    runtime = ctypes.CDLL('ucrtbase' if os.name == 'nt' else None)
    runtime.fflush.argtypes = [ctypes.c_void_p]
    runtime.fflush.restype = ctypes.c_int
    if runtime.fflush(None) != 0:
        raise OSError('cannot flush native generation diagnostics')


def _sync_windows_stdout() -> None:
    # Windows children inherit the Win32 standard handle, not just CRT fd 1.
    # Rebind after *each* dup2; its old native handle may already be closed.
    from importlib import import_module
    kernel = getattr(ctypes, 'WinDLL')('kernel32', use_last_error=True)
    kernel.SetStdHandle.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    kernel.SetStdHandle.restype = ctypes.c_int
    if not kernel.SetStdHandle(ctypes.c_uint32(-11).value, import_module('msvcrt').get_osfhandle(1)):
        raise OSError('cannot bind child stdout to the current descriptor')


@contextmanager
def generation_diagnostics() -> Iterator[None]:
    """Route Python, fd and inherited child stdout to stderr; restore on failure.

    This is a CLI-only, process-global boundary, not a thread-local library API.
    No buffering of diagnostic payloads in memory or temporary files is needed.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    _flush_native()
    inheritable = os.get_inheritable(1)
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        if os.name == 'nt':
            _sync_windows_stdout()
        with redirect_stdout(sys.stderr):
            try:
                yield
            finally:
                sys.stdout.flush()
                _flush_native()
    finally:
        try:
            os.dup2(saved, 1, inheritable=inheritable)
            if os.name == 'nt':
                _sync_windows_stdout()
        finally:
            os.close(saved)
