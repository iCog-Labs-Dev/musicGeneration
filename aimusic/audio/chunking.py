"""Pure structural chunk planning in exact source frames."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from collections.abc import Callable
from typing import Any, Mapping, Sequence, TypeVar


CHUNK_PLAN_SCHEMA = "aimusic.audio.restyle-chunk-plan/1"
_T = TypeVar("_T")


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")


def _integer(name: str, value: Any, *, minimum: int = 0,
             maximum: int = 2**63 - 1) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} outside bounded integer range")
    return value


@dataclass(frozen=True)
class BarBoundary:
    bar: int
    frame: int
    boundary_lvl: int

    def __post_init__(self) -> None:
        _integer("bar", self.bar, maximum=1_000_000)
        _integer("frame", self.frame)
        _integer("boundary_lvl", self.boundary_lvl, maximum=32)

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class RestyleChunk:
    index: int
    core_start_frame: int
    core_end_frame: int
    source_start_frame: int
    source_end_frame: int
    start_bar: int
    end_bar: int
    seam_boundary_lvl: int | None

    def __post_init__(self) -> None:
        _integer("chunk index", self.index, maximum=100_000)
        values = (self.core_start_frame, self.core_end_frame,
                  self.source_start_frame, self.source_end_frame)
        for value in values:
            _integer("chunk frame", value)
        if not (self.source_start_frame <= self.core_start_frame
                < self.core_end_frame <= self.source_end_frame):
            raise ValueError("invalid chunk frame intervals")
        _integer("start_bar", self.start_bar, maximum=1_000_000)
        _integer("end_bar", self.end_bar, minimum=1, maximum=1_000_001)
        if self.start_bar >= self.end_bar:
            raise ValueError("chunk bars must be ordered")
        if self.seam_boundary_lvl is not None:
            _integer("seam_boundary_lvl", self.seam_boundary_lvl, maximum=32)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChunkPlan:
    schema: str
    sample_rate: int
    total_frames: int
    max_chunk_frames: int
    overlap_bars: int
    seam_on_boundary_lvl: int
    boundaries: tuple[BarBoundary, ...]
    chunks: tuple[RestyleChunk, ...]

    def __post_init__(self) -> None:
        if self.schema != CHUNK_PLAN_SCHEMA:
            raise ValueError("unsupported chunk-plan schema")
        _integer("sample_rate", self.sample_rate, minimum=1, maximum=768_000)
        _integer("total_frames", self.total_frames, minimum=1)
        _integer("max_chunk_frames", self.max_chunk_frames, minimum=1)
        _integer("overlap_bars", self.overlap_bars, maximum=64)
        _integer("seam_on_boundary_lvl", self.seam_on_boundary_lvl, maximum=32)
        object.__setattr__(self, "boundaries", tuple(self.boundaries))
        object.__setattr__(self, "chunks", tuple(self.chunks))
        if len(self.boundaries) < 2 or not self.chunks:
            raise ValueError("chunk plan requires boundaries and chunks")
        if self.boundaries[0].frame != 0 or self.boundaries[-1].frame != self.total_frames:
            raise ValueError("boundaries must cover the exact source horizon")
        if any((right.bar <= left.bar or right.frame <= left.frame)
               for left, right in zip(self.boundaries, self.boundaries[1:])):
            raise ValueError("boundaries must be strictly increasing")
        if tuple(chunk.index for chunk in self.chunks) != tuple(range(len(self.chunks))):
            raise ValueError("chunk indices must be canonical")
        if self.chunks[0].core_start_frame != 0 or self.chunks[-1].core_end_frame != self.total_frames:
            raise ValueError("chunk cores must cover the exact horizon")
        if any(left.core_end_frame != right.core_start_frame
               for left, right in zip(self.chunks, self.chunks[1:])):
            raise ValueError("chunk cores must be contiguous")
        if any(chunk.source_end_frame - chunk.source_start_frame > self.max_chunk_frames
               for chunk in self.chunks):
            raise ValueError("chunk request exceeds provider frame bound")

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "sample_rate": self.sample_rate,
                "total_frames": self.total_frames, "max_chunk_frames": self.max_chunk_frames,
                "overlap_bars": self.overlap_bars,
                "seam_on_boundary_lvl": self.seam_on_boundary_lvl,
                "boundaries": [value.to_dict() for value in self.boundaries],
                "chunks": [value.to_dict() for value in self.chunks]}

    def canonical_bytes(self) -> bytes:
        return _canonical(self.to_dict())

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChunkPlan":
        fields = ("schema", "sample_rate", "total_frames", "max_chunk_frames",
                  "overlap_bars", "seam_on_boundary_lvl", "boundaries", "chunks")
        if set(data) != set(fields):
            raise ValueError("invalid chunk-plan fields")
        boundaries = tuple(BarBoundary(**row) for row in data["boundaries"])
        chunks = tuple(RestyleChunk(**row) for row in data["chunks"])
        result = cls(data["schema"], data["sample_rate"], data["total_frames"],
                     data["max_chunk_frames"], data["overlap_bars"],
                     data["seam_on_boundary_lvl"], boundaries, chunks)
        expected = plan_chunks(
            boundaries, sample_rate=result.sample_rate, total_frames=result.total_frames,
            max_chunk_frames=result.max_chunk_frames, overlap_bars=result.overlap_bars,
            seam_on_boundary_lvl=result.seam_on_boundary_lvl,
            max_chunks=len(result.chunks))
        if expected.chunks != result.chunks:
            raise ValueError("serialized chunks contradict the structural plan")
        return result


def boundaries_from_structure(bar_table: Sequence[Sequence[Any]],
                              sections: Sequence[Mapping[str, Any]], *,
                              sample_rate: int, total_frames: int) -> tuple[BarBoundary, ...]:
    """Bind reconciled bar seconds and section boundary levels to exact frames."""
    _integer("sample_rate", sample_rate, minimum=1, maximum=768_000)
    _integer("total_frames", total_frames, minimum=1)
    if len(bar_table) < 2:
        raise ValueError("bar timing is missing")
    levels: dict[int, int] = {0: 0}
    for section in sections:
        if not isinstance(section, Mapping) or set(section) - {
                "label", "bars", "energy", "tension", "boundary_lvl"}:
            raise ValueError("invalid section record")
        bars = section.get("bars")
        level = section.get("boundary_lvl")
        if (not isinstance(bars, Sequence) or isinstance(bars, (str, bytes))
                or len(bars) != 2 or type(bars[0]) is not int or type(bars[1]) is not int
                or bars[0] < 0 or bars[1] <= bars[0]):
            raise ValueError("invalid section bar range")
        level_int = _integer("section boundary level", level, maximum=32)
        if bars[0] in levels and levels[bars[0]] != level_int and bars[0] != 0:
            raise ValueError("conflicting section boundary levels")
        levels[bars[0]] = max(levels.get(bars[0], 0), level_int)
    result: list[BarBoundary] = []
    for expected_bar, row in enumerate(bar_table):
        if (not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != 2
                or isinstance(row[0], bool) or not isinstance(row[0], (int, float))
                or int(row[0]) != expected_bar or isinstance(row[1], bool)
                or not isinstance(row[1], (int, float))):
            raise ValueError("invalid canonical bar timing")
        seconds = float(row[1])
        if seconds < 0 or seconds != seconds or seconds in (float("inf"), float("-inf")):
            raise ValueError("bar timing must be finite and nonnegative")
        frame = round(seconds * sample_rate)
        result.append(BarBoundary(expected_bar, frame, levels.get(expected_bar, 0)))
    if result[0].frame != 0:
        raise ValueError("first bar must start at frame zero")
    if abs(result[-1].frame - total_frames) > 1:
        raise ValueError("bar timing contradicts the stem horizon")
    result[-1] = BarBoundary(result[-1].bar, total_frames, result[-1].boundary_lvl)
    if any(right.frame <= left.frame for left, right in zip(result, result[1:])):
        raise ValueError("bar timing must be strictly increasing")
    return tuple(result)


def plan_chunks(boundaries: Sequence[BarBoundary], *, sample_rate: int,
                total_frames: int, max_chunk_frames: int, overlap_bars: int,
                seam_on_boundary_lvl: int, max_chunks: int = 256) -> ChunkPlan:
    """Create a complete deterministic plan using the strongest eligible seams."""
    boundaries = tuple(boundaries)
    _integer("max_chunks", max_chunks, minimum=1, maximum=100_000)
    # Validate the source structure before planning any endpoint work.
    if (len(boundaries) < 2 or boundaries[0].frame != 0
            or boundaries[-1].frame != total_frames
            or any(right.bar <= left.bar or right.frame <= left.frame
                   for left, right in zip(boundaries, boundaries[1:]))):
        raise ValueError("invalid structural boundaries")
    _integer("overlap_bars", overlap_bars, maximum=64)
    _integer("seam_on_boundary_lvl", seam_on_boundary_lvl, maximum=32)
    by_frame = {item.frame: index for index, item in enumerate(boundaries)}
    core_starts = [0]
    cursor_index = 0
    final_index = len(boundaries) - 1
    while boundaries[cursor_index].frame + max_chunk_frames < total_frames:
        candidates: list[tuple[int, int, int]] = []
        for index in range(cursor_index + 1, final_index):
            boundary = boundaries[index]
            if boundary.frame - boundaries[cursor_index].frame > max_chunk_frames:
                break
            if boundary.boundary_lvl >= seam_on_boundary_lvl:
                candidates.append((boundary.boundary_lvl, boundary.frame, index))
        if not candidates:
            raise ValueError("no eligible structural seam within provider duration")
        # Strongest structural evidence first, then the longest deterministic range.
        _level, frame, next_index = max(candidates)
        if frame <= core_starts[-1]:
            raise ValueError("chunk planning made no progress")
        core_starts.append(frame)
        cursor_index = next_index
        if len(core_starts) > max_chunks:
            raise ValueError("chunk count exceeds configured bound")
    core_starts.append(total_frames)
    chunks: list[RestyleChunk] = []
    for index, (core_start, core_end) in enumerate(zip(core_starts, core_starts[1:])):
        start_index = by_frame[core_start]
        end_index = by_frame[core_end]
        source_start_index = max(0, start_index - overlap_bars if index else start_index)
        source_end_index = min(final_index, end_index + overlap_bars
                               if index < len(core_starts) - 2 else end_index)
        source_start = boundaries[source_start_index].frame
        source_end = boundaries[source_end_index].frame
        if source_end - source_start > max_chunk_frames:
            # Preserve the structural seam and reduce overlap symmetrically by bars.
            while source_end - source_start > max_chunk_frames and source_end_index > end_index:
                source_end_index -= 1
                source_end = boundaries[source_end_index].frame
            while source_end - source_start > max_chunk_frames and source_start_index < start_index:
                source_start_index += 1
                source_start = boundaries[source_start_index].frame
        if source_end - source_start > max_chunk_frames:
            raise ValueError("core chunk exceeds provider duration")
        seam_level = None if index == 0 else boundaries[start_index].boundary_lvl
        chunks.append(RestyleChunk(index, core_start, core_end, source_start, source_end,
                                   boundaries[start_index].bar, boundaries[end_index].bar,
                                   seam_level))
    return ChunkPlan(CHUNK_PLAN_SCHEMA, sample_rate, total_frames, max_chunk_frames,
                     overlap_bars, seam_on_boundary_lvl, boundaries, tuple(chunks))


def continue_after_chunk_validation(
        boundaries: Sequence[BarBoundary], *, sample_rate: int, total_frames: int,
        max_chunk_frames: int, overlap_bars: int, seam_on_boundary_lvl: int,
        continuation: Callable[[ChunkPlan], _T], max_chunks: int = 256) -> _T:
    """Cross the effect boundary only after a complete structural plan exists.

    The continuation owns endpoint admission and every later effect. Keeping one
    explicit callback boundary makes malformed structure observably unable to
    reach admission, budget, provider/cache, staging, or publication code.
    """
    plan = plan_chunks(boundaries, sample_rate=sample_rate,
                       total_frames=total_frames,
                       max_chunk_frames=max_chunk_frames,
                       overlap_bars=overlap_bars,
                       seam_on_boundary_lvl=seam_on_boundary_lvl,
                       max_chunks=max_chunks)
    return continuation(plan)


__all__ = ["BarBoundary", "CHUNK_PLAN_SCHEMA", "ChunkPlan", "RestyleChunk",
           "boundaries_from_structure", "continue_after_chunk_validation",
           "plan_chunks"]
