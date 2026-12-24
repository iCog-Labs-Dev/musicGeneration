"""Exact-byte run inventory and transaction-owned final verification for M3."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from aimusic.audio.inputs import SnapshotFile, plan_inputs, read_bounded
from aimusic.audio.publication import PinnedOutput
from aimusic.audio.publication_records import Ownership
from aimusic.audio.restyle_cache_validation import canonical, digest, document
from aimusic.audio.restyle_verify import RECEIPT_SCHEMA, capture, verify_payloads
from aimusic.audio.scoring.publication_evidence import verify_owned
from aimusic.audio.scoring.stage import _retain, _write_bound


@dataclass(frozen=True)
class RestyleRunEvidence:
    payloads: tuple[tuple[str, bytes], ...]
    files: tuple[tuple[str, SnapshotFile], ...]
    receipt: bytes
    verify_inputs: Callable[[], None]

    def verify(self, root: Path) -> None:
        self.verify_inputs()
        for name, retained in self.files:
            retained.verify()
            if read_bounded(plan_inputs(root / name, limit=retained.size)[0]) != (retained.sha256, retained.size):
                raise ValueError('M3 retained publication bytes changed')
        if capture(root / 'audio.run.json', len(self.receipt)) != self.receipt:
            raise ValueError('M3 current-run receipt changed')
        verify_payloads(self.receipt, dict(self.payloads))

    def verify_published(self, participants: tuple[tuple[str, PinnedOutput, tuple[Ownership, ...]], ...]) -> None:
        self.verify_inputs()
        retained = dict(self.files)
        seen = set()
        for prefix, root, owners in participants:
            root.verify()
            visible = {name for name in root.backend.entries()
                       if not any(name == active or name.startswith(active + '.') for active in root._active)}
            expected = {owner.name for owner in owners} | ({'stems', 'restyle'} if not prefix else set())
            if visible != expected:
                raise ValueError('M3 publication inventory changed at final scan')
            for owner in owners:
                name = prefix + owner.name
                seen.add(name)
                if name == 'audio.run.json':
                    data = self.receipt
                    verify_owned(root, owner.name, owner.identity, digest(data), len(data))
                else:
                    snapshot = retained[name]
                    snapshot.verify()
                    assert snapshot.sha256 is not None
                    verify_owned(root, owner.name, owner.identity, snapshot.sha256, snapshot.size)
        if seen != set(retained) | {'audio.run.json'}:
            raise ValueError('M3 publication participant inventory is incomplete')
        verify_payloads(self.receipt, dict(self.payloads))


def prepare_receipt(runner: Any, root: Path, names: list[str], stem_names: list[str], restyle_names: list[str], *,
                    verify_inputs: Callable[[], None]) -> RestyleRunEvidence:
    inventory = [*(n for n in names if n != 'audio.run.json'), *('stems/' + n for n in stem_names),
                 *('restyle/' + n for n in restyle_names)]
    payloads = tuple((name, capture(root / name, 512 * 1024**2)) for name in sorted(inventory))
    files = tuple((name, _retain(root / name)) for name in sorted(inventory))
    record = document(dict(payloads)['restyle.json'])
    receipt = canonical({'schema': RECEIPT_SCHEMA, 'claim': 'bounded_fidelity_admission_only',
                         'mode': record['config']['mode'], 'completion_reason': record['selection']['completion_reason'],
                         'config_sha256': digest(canonical(record['config'])),
                         'restyle_sha256': digest(dict(payloads)['restyle.json']),
                         'inventory': {name: {'sha256': digest(data), 'size': len(data)} for name, data in payloads},
                         'cache_hits': runner.cache_hits, 'cache_misses': runner.cache_misses})
    if len(receipt) > 1024 * 1024:
        raise ValueError('M3 receipt exceeds byte bound')
    verify_payloads(receipt, dict(payloads))
    _write_bound(root / 'audio.run.json', receipt)
    result = RestyleRunEvidence(payloads, files, receipt, verify_inputs)
    result.verify(root)
    return result
