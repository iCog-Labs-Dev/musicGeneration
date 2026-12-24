"""Platform-neutral transaction phases, ownership, and recovery policy."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace as evolve
from collections.abc import Callable
import os
from pathlib import Path
import stat
from typing import ContextManager, Iterator, Protocol

from aimusic.audio.inputs import plan_inputs, read_bounded
from aimusic.audio.publication_records import FileIdentity, Journal, Ownership, Phase, canonical


@dataclass
class _PublicationGroup:
    finalizers: list[Callable[[], None]] = field(default_factory=list)
    committed: bool = False
    validators: list[Callable[[], None]] = field(default_factory=list)

    def verify(self) -> None:
        for validate in self.validators:
            validate()


_GROUP: ContextVar[_PublicationGroup | None] = ContextVar('audio_publication_group', default=None)


@contextmanager
def publication_group() -> Iterator[ExitStack]:
    """Keep every create-only participant rollback-capable through all precommits.

    No multi-directory crash atomicity is implied. Cleanup happens only after the
    shared commit decision; a cleanup failure retains committed recovery residue.
    Cache publishers never enter this narrowly scoped run-publication group.
    """
    if _GROUP.get() is not None:
        raise ValueError('nested publication groups are unsupported')
    group = _PublicationGroup()
    token = _GROUP.set(group)
    try:
        with ExitStack() as stack:
            yield stack
            for finalize in reversed(group.finalizers):
                finalize()
                group.verify()
            group.verify()
            group.committed = True
    finally:
        _GROUP.reset(token)


def publication_check(validate: Callable[[], None]) -> None:
    """Retain caller evidence for every subsequent group precommit check."""
    group = _GROUP.get()
    if group is None:
        raise ValueError('publication evidence requires an active group')
    validate()
    group.validators.append(validate)


class TransactionWorkspace(Protocol):
    """Private, same-filesystem storage operated through a pinned backend."""
    @property
    def recovery_path(self) -> Path: ...
    def prepare(self, originals: tuple[Ownership, ...], staged: tuple[str, ...]) -> None: ...
    def journal(self, data: bytes) -> None: ...
    def stage(self, source: Path, name: str) -> FileIdentity: ...
    def backup(self, name: str, private: str, identity: FileIdentity) -> None: ...
    def publish(self, private: str, name: str, *, replace: bool) -> None: ...
    def remove_public(self, owner: Ownership) -> None: ...
    def restore(self, private: str, original: Ownership, published: FileIdentity | None) -> None: ...
    def discard_staged(self) -> None: ...
    def cleanup(self, *, keep_backups: bool = False) -> None: ...


class TransactionBackend(Protocol):
    @property
    def path(self) -> Path: ...
    def verify(self) -> None: ...
    def entries(self) -> list[str]: ...
    def info(self, name: str) -> os.stat_result | None: ...
    def workspace(self, name: str) -> ContextManager[TransactionWorkspace]: ...


def _check_casefold(root: TransactionBackend, name: str) -> None:
    if any(entry != name and entry.casefold() == name.casefold() for entry in root.entries()):
        raise FileExistsError(f'Casefold output alias already exists: {root.path / name}')


@contextmanager
def transaction(root: TransactionBackend, staging: Path, journal: Journal) -> Iterator[tuple[Ownership, ...]]:
    """Shared journal/rollback policy; POSIX owns only descriptor operations.

    Replacement intentionally retains the old groove no-follow rename semantics.
    Concurrent replacement writers are outside the local-output threat model;
    create-only publication uses an atomic no-replace link instead.
    """
    group = _GROUP.get()
    if group is not None and journal.replace:
        raise ValueError('publication groups require create-only participants')
    with root.workspace(journal.invocation) as work:
        originals = {o.name: o for o in journal.originals}
        private = {name: f'.stems-{index}' for index, name in enumerate(journal.names)}
        backups = {name: f'backup-{index}' for index, name in enumerate(journal.names) if name in originals}
        attempted: list[Ownership] = []
        digests: dict[str, tuple[str, int]] = {}
        try:
            # Windows must reserve empty leaves and verify its directory pin
            # before any payload or journal content can enter the output tree.
            work.prepare(journal.originals, tuple(private.values()))
            if group is not None:
                group.verify()
            work.journal(canonical(journal))
            for name in journal.names:
                source = staging / name
                digests[name] = read_bounded(plan_inputs(source, limit=source.lstat().st_size)[0])
                identity = work.stage(source, private[name])
                if group is not None:
                    group.verify()
                journal = evolve(journal, staged=(*journal.staged, Ownership(name, identity)))
                work.journal(canonical(journal))
            root.verify()
            for name in journal.names:
                _check_casefold(root, name)
            # Preserve all prior copies before touching the first public name.
            for name, backup in backups.items():
                work.backup(name, backup, originals[name].identity)
                journal = evolve(journal, backups=(*journal.backups, Ownership(backup, originals[name].identity)))
                work.journal(canonical(journal))
            journal = evolve(journal, phase=Phase.PREPARED)
            work.journal(canonical(journal))
            for owner in journal.staged:
                root.verify()
                _check_casefold(root, owner.name)
                journal = evolve(journal, phase=Phase.PUBLISHING)
                work.journal(canonical(journal))
                attempted.append(owner)  # Authority survives a post-syscall interruption.
                work.publish(private[owner.name], owner.name, replace=journal.replace)
                journal = evolve(journal, published=(*journal.published, owner))
                work.journal(canonical(journal))
                root.verify()
                _check_casefold(root, owner.name)
            journal = evolve(journal, phase=Phase.PUBLISHED)
            work.journal(canonical(journal))
            def validate_bytes() -> None:
                from aimusic.audio.publication_bytes import verify_owned_backend
                for owner in journal.published:
                    digest, size = digests[owner.name]
                    verify_owned_backend(root, owner.name, owner.identity, digest, size)

            if group is not None:
                group.validators.append(validate_bytes)
                group.verify()

            def finalize() -> None:
                nonlocal journal
                work.discard_staged()
                if group is not None:
                    group.verify()
                else:
                    validate_bytes()
                root.verify()
                for owner in journal.published:
                    _check_casefold(root, owner.name)
                    info = root.info(owner.name)
                    if info is None or FileIdentity.from_stat(info) != owner.identity or not stat.S_ISREG(info.st_mode):
                        raise ValueError(f'Published output identity changed: {owner.name}')
                journal = evolve(journal, phase=Phase.COMMITTED)
                work.journal(canonical(journal))
                if group is not None:
                    group.verify()
                else:
                    validate_bytes()
            if group is not None:
                group.finalizers.append(finalize)
            yield journal.published  # Group retains all workspaces through precommit.
            if group is None:
                finalize()
            elif not group.committed:
                raise ValueError('publication participant exited before group decision')
        except BaseException:
            if group is not None and group.committed:
                raise  # Another participant failed post-commit cleanup; never split the group.
            rollback_errors = []
            journal = evolve(journal, phase=Phase.ROLLING_BACK)
            try:
                work.journal(canonical(journal))
            except (OSError, ValueError) as exc:
                rollback_errors.append(exc)
            published = {o.name: o.identity for o in attempted}
            for owner in reversed(attempted):
                if owner.name not in originals:
                    try:
                        work.remove_public(owner)
                    except (OSError, ValueError) as exc:
                        rollback_errors.append(exc)
            for name, backup in reversed(tuple(backups.items())):
                # A failed backup operation has not transferred ownership.
                if not any(o.name == backup for o in journal.backups):
                    continue
                try:
                    work.restore(backup, originals[name], published.get(name))
                except (OSError, ValueError) as exc:
                    rollback_errors.append(exc)
            if not rollback_errors:
                try:
                    work.cleanup()
                except (OSError, ValueError) as exc:
                    rollback_errors.append(exc)
            if rollback_errors:
                journal = evolve(journal, phase=Phase.RECOVERY)
                try:
                    work.journal(canonical(journal))
                    work.cleanup(keep_backups=True)
                except (OSError, ValueError):
                    pass  # Keep every remaining identity and never destroy recovery.
                raise OSError(f'Publication rollback failed; recovery files retained in '
                              f'{work.recovery_path}') from rollback_errors[0]
            raise
        # Commit is explicit. Cleanup failure leaves a committed journal/residue,
        # not permission to roll back after some old copies have been discarded.
        try:
            work.cleanup()
        except (OSError, ValueError) as exc:
            raise OSError(f'Publication cleanup failed; recovery files retained in '
                          f'{work.recovery_path}') from exc
