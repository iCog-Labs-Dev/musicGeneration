"""Process-local marker proving replay is inside the validated no-record context."""
from __future__ import annotations

from contextvars import ContextVar, Token


_REPLAY_ACTIVE: ContextVar[bool] = ContextVar("aimusic_restyle_replay", default=False)


def enter_replay() -> Token[bool]:
    return _REPLAY_ACTIVE.set(True)


def exit_replay(token: Token[bool]) -> None:
    _REPLAY_ACTIVE.reset(token)


def replay_active() -> bool:
    return _REPLAY_ACTIVE.get()


__all__ = ["enter_replay", "exit_replay", "replay_active"]
