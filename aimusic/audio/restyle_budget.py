"""Create-only private reservation journal, durable before any provider entry.

POSIX local filesystems only. Each event is exclusive-created and fsynced under
an advisory directory lock. A partial event blocks recovery; it is never ignored
or automatically repaired. Unfinished valid reservations retain their full cost.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import stat
import threading
from typing import Any, Callable, Iterator

from aimusic.audio.restyle_budget_model import (
    BUDGET_SCHEMA, BudgetLimits, BudgetReservation, BudgetSnapshot,
    NoChargeEvidence, digest, micro_usd, sha,
)
from aimusic.audio.restyle_model import ProviderAttempt, ProviderRequest, ProviderResult, canonical_bytes

_MAX_EVENT_BYTES = 16384
_MAX_EVENTS = 30001


class BudgetExhausted(RuntimeError):
    """The complete next attempt does not fit the local limits."""


def _open_directory(path: Path) -> int:
    if os.name != "posix":
        raise RuntimeError("private restyle ledger requires a supported POSIX local filesystem")
    # Walk each ancestor without following links; subsequent effects use dir_fd.
    fd = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in path.parts[1:]:
            new = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = new
        return fd
    except BaseException:
        os.close(fd)
        raise


def _private(info: os.stat_result, *, directory: bool = False) -> None:
    valid = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    if not valid or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("budget journal must be owner-private regular files/directories")
    if not directory and info.st_nlink != 1:
        raise ValueError("budget journal forbids hardlink aliases")


def _read(fd: int, name: str) -> bytes:
    leaf = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    try:
        before = os.fstat(leaf)
        _private(before)
        if before.st_size > _MAX_EVENT_BYTES:
            raise ValueError("budget event exceeds byte bound")
        data = os.read(leaf, _MAX_EVENT_BYTES + 1)
        after = os.fstat(leaf)
        named = os.stat(name, dir_fd=fd, follow_symlinks=False)
        fields = ("st_dev", "st_ino", "st_mode", "st_nlink", "st_size", "st_mtime_ns", "st_ctime_ns")
        if (any(getattr(before, key) != getattr(other, key) for key in fields for other in (after, named))
                or len(data) != before.st_size):
            raise ValueError("budget event mutated during read")
        return data
    finally:
        os.close(leaf)


def _append(fd: int, name: str, data: bytes) -> None:
    leaf = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
    try:
        remaining = memoryview(data)
        while remaining:
            written = os.write(leaf, remaining)
            if written <= 0:
                raise OSError("short budget journal write")
            remaining = remaining[written:]
        os.fsync(leaf)
    finally:
        os.close(leaf)
    os.fsync(fd)


class PersistentBudgetLedger:
    """Lazy handle; creation is explicit, and opening never replenishes a ledger."""

    def __init__(self, path: Path | str, *, ledger_sha256: str, limits: BudgetLimits) -> None:
        sha(ledger_sha256)
        limits.__post_init__()
        self.path = Path(os.path.abspath(path))
        self.ledger_sha256 = ledger_sha256
        self.limits = limits
        self._seen: tuple[bytes, ...] = ()
        self._identity: tuple[int, int] | None = None
        self._mutex = threading.RLock()

    @classmethod
    def create(cls, path: Path | str, *, ledger_sha256: str,
               limits: BudgetLimits) -> PersistentBudgetLedger:
        ledger = cls(path, ledger_sha256=ledger_sha256, limits=limits)
        parent = _open_directory(ledger.path.parent)
        try:
            os.mkdir(ledger.path.name, mode=0o700, dir_fd=parent)
            with ledger._locked() as fd:
                _append(fd, "00000.json", canonical_bytes(ledger._header()))
            os.fsync(parent)
        finally:
            os.close(parent)
        ledger.snapshot()
        return ledger

    def _header(self) -> dict[str, Any]:
        return {"schema": BUDGET_SCHEMA, "ledger_sha256": self.ledger_sha256,
                "limits": asdict(self.limits)}

    @contextmanager
    def _locked(self) -> Iterator[int]:
        import fcntl

        with self._mutex:
            fd = _open_directory(self.path)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                info = os.fstat(fd)
                _private(info, directory=True)
                identity = (info.st_dev, info.st_ino)
                if self._identity is not None and self._identity != identity:
                    raise ValueError("budget directory was replaced")
                self._identity = identity
                # Reject a renamed/replaced directory before and after the operation.
                self._verify_directory(identity)
                yield fd
                self._verify_directory(identity)
            finally:
                os.close(fd)

    def _verify_directory(self, identity: tuple[int, int]) -> None:
        current = _open_directory(self.path)
        try:
            info = os.fstat(current)
            if (info.st_dev, info.st_ino) != identity:
                raise ValueError("budget directory identity changed")
        finally:
            os.close(current)

    def _load(self, fd: int) -> tuple[BudgetSnapshot, str, int]:
        names = sorted(os.listdir(fd))
        if (not names or len(names) > _MAX_EVENTS
                or names != [f"{index:05d}.json" for index in range(len(names))]):
            raise ValueError("budget journal inventory is incomplete or unexpected")
        raw = tuple(_read(fd, name) for name in names)
        if raw[:len(self._seen)] != self._seen:
            raise ValueError("budget journal history changed or was truncated")
        header = json.loads(raw[0])
        if raw[0] != canonical_bytes(self._header()) or header != self._header():
            raise ValueError("budget journal limits or identity changed")
        previous = digest(header)
        state = BudgetSnapshot(self.ledger_sha256, self.limits)
        for index, encoded in enumerate(raw[1:], 1):
            event = json.loads(encoded)
            if (set(event) != {"sequence", "previous_sha256", "reservation", "sha256"}
                    or type(event["sequence"]) is not int or event["sequence"] != index
                    or event["previous_sha256"] != previous or encoded != canonical_bytes(event)):
                raise ValueError("invalid canonical budget event")
            body = {key: value for key, value in event.items() if key != "sha256"}
            if digest(body) != event["sha256"]:
                raise ValueError("budget event digest changed")
            reservation = BudgetReservation.from_dict(event["reservation"])
            state = self._transition(state, reservation)
            previous = event["sha256"]
        self._seen = raw
        return state, previous, len(names)

    @staticmethod
    def _transition(state: BudgetSnapshot, row: BudgetReservation) -> BudgetSnapshot:
        rows = list(state.reservations)
        prior = next((old for old in rows if old.attempt_sha256 == row.attempt_sha256), None)
        if prior is None:
            if row.status != "reserved" or row.no_charge is not None:
                raise ValueError("budget attempt must start with a reservation")
            rows.append(row)
        else:
            if prior.request_sha256 != row.request_sha256 or prior.price != row.price:
                raise ValueError("budget attempt identity changed")
            completion = (prior.status == "reserved" and row.status != "reserved"
                          and prior.no_charge is None and row.no_charge is None)
            refund = (prior.status == row.status and prior.result_sha256 == row.result_sha256
                      and prior.no_charge is None and row.no_charge is not None)
            if not (completion or refund):
                raise ValueError("invalid or duplicate budget transition")
            rows[rows.index(prior)] = row
        return BudgetSnapshot(state.ledger_sha256, state.limits, tuple(rows))

    def _write(self, fd: int, row: BudgetReservation, previous: str, sequence: int) -> None:
        if sequence >= _MAX_EVENTS:
            raise ValueError("budget journal event bound exceeded")
        body = {"sequence": sequence, "previous_sha256": previous, "reservation": row.to_dict()}
        _append(fd, f"{sequence:05d}.json", canonical_bytes({**body, "sha256": digest(body)}))
        self._load(fd)  # Verify committed bytes before releasing a provider callback.

    def snapshot(self) -> BudgetSnapshot:
        with self._locked() as fd:
            return self._load(fd)[0]

    def for_attempt(self, request: ProviderRequest, attempt: ProviderAttempt) -> AttemptBudget:
        request.__post_init__()
        attempt.__post_init__()
        if attempt.request_sha256 != request.sha256:
            raise ValueError("budget attempt does not bind request")
        return AttemptBudget(self, request, attempt)

    def reserve(self, request: ProviderRequest, attempt: ProviderAttempt) -> None:
        self.for_attempt(request, attempt)
        row = BudgetReservation(request.sha256, attempt.sha256, request.price)
        with self._locked() as fd:
            state, previous, sequence = self._load(fd)
            if any(old.attempt_sha256 == row.attempt_sha256 for old in state.reservations):
                raise ValueError("attempt already reserved; uncertain calls cannot be repeated")
            if state.calls_remaining < 1 or micro_usd(request.price.usd) > state.micro_usd_remaining:
                raise BudgetExhausted("restyle budget exhausted before provider entry")
            self._transition(state, row)
            self._write(fd, row, previous, sequence)

    def complete(self, result: ProviderResult) -> None:
        result.__post_init__()
        with self._locked() as fd:
            state, previous, sequence = self._load(fd)
            old = self._find(state, result.attempt.sha256)
            if old.request_sha256 != result.request_sha256:
                raise ValueError("budget result request changed")
            row = replace(old, status="succeeded" if result.response is not None else "failed",
                          result_sha256=result.sha256)
            self._transition(state, row)
            self._write(fd, row, previous, sequence)

    @staticmethod
    def _find(state: BudgetSnapshot, attempt_sha256: str) -> BudgetReservation:
        for row in state.reservations:
            if row.attempt_sha256 == attempt_sha256:
                return row
        raise ValueError("attempt has no durable reservation")

    def verify_no_charge(self, evidence: NoChargeEvidence, *,
                         verifier: Callable[[NoChargeEvidence], bool]) -> None:
        evidence.__post_init__()
        # A status code/transport error alone is never proof that a call was free.
        if verifier(evidence) is not True:
            raise ValueError("no-charge evidence was not independently verified")
        with self._locked() as fd:
            state, previous, sequence = self._load(fd)
            row = replace(self._find(state, evidence.attempt_sha256), no_charge=evidence)
            self._transition(state, row)
            self._write(fd, row, previous, sequence)


@dataclass(frozen=True)
class AttemptBudget:
    ledger: PersistentBudgetLedger
    request: ProviderRequest
    attempt: ProviderAttempt

    def record(self, *, calls: int = 1, usd: float = 0.0) -> None:
        if type(calls) is not int or calls != 1 or micro_usd(usd) != micro_usd(self.request.price.usd):
            raise ValueError("reservation must cover exactly one complete priced attempt")
        self.ledger.reserve(self.request, self.attempt)
