"""Bounded current-run observations, independent of reusable render evidence.

This API does not execute scoring or confer admission. The orchestrator can
stage ``to_bytes()`` in its existing run-wide publication transaction once its
post-render gate exists. Disabled runs retain their existing artifact inventory.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aimusic.audio.review_bundle import FileRef, Record

RECEIPT_NAME = 'audio.run.json'
RECEIPT_SCHEMA = 'aimusic.audio-run/1'
MAX_RECEIPT_BYTES = 64 * 1024
STAGES = ('analysis', 'expressivization', 'render', 'prompts', 'restyle', 'scoring', 'mixmaster')


@dataclass(frozen=True)
class AudioRunReceipt(Record):
    stages: Mapping[str, bool]
    scoring_config: Mapping[str, Any]
    statuses: Mapping[str, str]
    cache_hits: Mapping[str, int]
    cache_misses: Mapping[str, int]
    render: FileRef | None
    score_references: tuple[FileRef, ...] = ()
    schema: str = field(default=RECEIPT_SCHEMA, kw_only=True)

    def __post_init__(self) -> None:
        # Bound traversal before Record recursively freezes caller-owned config.
        pending = [(self.scoring_config, 0)]
        count = 0
        while pending:
            value, depth = pending.pop()
            count += 1
            if count > 1024 or depth > 12:
                raise ValueError('scoring configuration exceeds receipt bounds')
            if isinstance(value, Mapping):
                if len(value) > 128:
                    raise ValueError('scoring configuration exceeds receipt bounds')
                for key, child in value.items():
                    if type(key) is not str or len(key) > 256:
                        raise ValueError('invalid scoring configuration key')
                    pending.append((child, depth + 1))
            elif isinstance(value, (tuple, list)):
                if len(value) > 128:
                    raise ValueError('scoring configuration exceeds receipt bounds')
                pending.extend((child, depth + 1) for child in value)
            elif isinstance(value, str) and len(value) > 4096:
                raise ValueError('scoring configuration text exceeds receipt bounds')
        super().__post_init__()

    def validate(self) -> None:
        if self.schema != RECEIPT_SCHEMA:
            raise ValueError('unknown audio run receipt schema')
        if set(self.stages) != set(STAGES) or set(self.statuses) != set(STAGES):
            raise ValueError('receipt must describe every current stage')
        for stage in STAGES:
            enabled, status = self.stages[stage], self.statuses[stage]
            if type(enabled) is not bool or status not in ('disabled', 'pending', 'skipped', 'passed', 'failed'):
                raise ValueError('invalid receipt stage status')
            if (status == 'disabled') != (not enabled):
                raise ValueError('stage status contradicts current configuration')
        for counts in (self.cache_hits, self.cache_misses):
            if not set(counts) <= set(STAGES):
                raise ValueError('unknown cache stage')
            for stage, count in counts.items():
                if type(count) is not int or not 0 <= count <= 1000000 or not self.stages[stage]:
                    raise ValueError('invalid cache observation')
        if self.render is not None:
            if self.render.path != 'render.json' or self.render.size > 1024 * 1024 or not self.stages['render']:
                raise ValueError('invalid render manifest reference')
        if self.statuses['render'] == 'passed' and self.render is None:
            raise ValueError('passed rendering needs its manifest reference')
        names = {ref.path for ref in self.score_references}
        if (len(names) != len(self.score_references) or not names <= {'score.targets.json', 'score.report.json'}
                or any(ref.size > 16 * 1024 * 1024 for ref in self.score_references)):
            raise ValueError('invalid score references')
        if self.score_references and (not self.stages['scoring'] or self.render is None):
            raise ValueError('score references require enabled scoring and render identity')
        if self.statuses['scoring'] == 'passed' and (
                names != {'score.targets.json', 'score.report.json'} or self.statuses['render'] != 'passed'):
            raise ValueError('passed scoring needs complete report references and successful rendering')
        if 'enabled' in self.scoring_config and self.scoring_config['enabled'] is not self.stages['scoring']:
            raise ValueError('scoring configuration enablement contradicts receipt stage')
        if len(self.to_bytes()) > MAX_RECEIPT_BYTES:
            raise ValueError('audio run receipt exceeds byte bound')

    @classmethod
    def from_bytes(cls, data: bytes, *, expected_sha256: str | None = None) -> AudioRunReceipt:
        if len(data) > MAX_RECEIPT_BYTES:
            raise ValueError('audio run receipt exceeds byte bound')
        try:
            return super().from_bytes(data, expected_sha256=expected_sha256)
        except RecursionError as exc:
            raise ValueError('audio run receipt nesting exceeds bound') from exc

    def verify_references(self, root: Path) -> None:
        for ref in ((self.render,) if self.render is not None else ()) + self.score_references:
            ref.read_verified(root)


def build_run_receipt(config: dict[str, Any], *, statuses: Mapping[str, str],
                      cache_hits: Mapping[str, int], cache_misses: Mapping[str, int],
                      render: FileRef | None, score_references: tuple[FileRef, ...] = ()) -> AudioRunReceipt:
    """Bind the current effective settings, never settings from restored render.json."""
    stages = {stage: config.get('stages', {}).get(stage, stage in STAGES[:3]) for stage in STAGES}
    if not set(statuses) <= set(STAGES):
        raise ValueError('unknown receipt stage status')
    current = {stage: statuses.get(stage, 'pending' if enabled else 'disabled') for stage, enabled in stages.items()}
    return AudioRunReceipt(stages, config.get('scoring', {}), current,
                           cache_hits, cache_misses, render, score_references)


def publish_run_receipt(root: Path, receipt: AudioRunReceipt) -> None:
    """Optional standalone create-only writer; integrated runs should stage bytes."""
    from aimusic.audio.byte_publication import publish_bytes
    receipt.__post_init__()
    receipt.verify_references(root)
    publish_bytes(Path(root) / RECEIPT_NAME, receipt.to_bytes(), before_commit=lambda: receipt.verify_references(root))
