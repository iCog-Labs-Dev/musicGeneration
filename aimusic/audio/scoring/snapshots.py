"""Bounded multi-input snapshots and create-only scoring publication."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from aimusic.audio.inputs import InputSnapshot, MAX_INPUT_BYTES, plan_inputs
from aimusic.audio.publication import PinnedOutput, pin_output, validate_names
from aimusic.audio.scoring.pcm import PCMLimits, inspect_pcm


MAX_SCORING_INPUTS = 66
MAX_SCORING_BYTES = 512 * 1024**2
MAX_AUDIO_DURATION_SECONDS = 30 * 60.0


@dataclass(frozen=True)
class ScoringInput:
    path: Path
    kind: str

    def __post_init__(self) -> None:
        if self.kind not in {"midi", "audio", "render_manifest", "source_manifest"}:
            raise ValueError(f"unsupported scoring input kind: {self.kind}")
        object.__setattr__(self, "path", Path(self.path))


@dataclass(frozen=True)
class ScoringSnapshot:
    inputs: tuple[ScoringInput, ...]
    snapshots: tuple[InputSnapshot, ...]

    @classmethod
    def capture(
        cls,
        inputs: tuple[ScoringInput, ...],
        directory: Path,
        *,
        output: Path,
        output_names: tuple[str, ...] = ("score.targets.json", "score.report.json"),
        per_input_limit: int = MAX_INPUT_BYTES,
        total_limit: int = MAX_SCORING_BYTES,
        max_duration_seconds: float = MAX_AUDIO_DURATION_SECONDS,
    ) -> "ScoringSnapshot":
        inputs = tuple(inputs)
        if not inputs or len(inputs) > MAX_SCORING_INPUTS:
            raise ValueError("scoring input count outside bounded range")
        if type(total_limit) is not int or total_limit < 0:
            raise ValueError("invalid aggregate scoring byte budget")
        if not isinstance(max_duration_seconds, (int, float)) or isinstance(max_duration_seconds, bool) or max_duration_seconds <= 0:
            raise ValueError("invalid audio duration budget")
        names = validate_names(output_names)
        output = Path(output).resolve(strict=True)
        source_paths: set[Path] = set()
        source_ids: set[tuple[int, int]] = set()
        plans = []
        total = 0
        for item in inputs:
            plan = plan_inputs(item.path, limit=per_input_limit)
            file = plan[0]
            if file.stamp is None:
                raise ValueError("required scoring input is missing")
            resolved = file.source.resolve(strict=True)
            identity = (file.stamp.device, file.stamp.inode)
            if resolved in source_paths or identity in source_ids:
                raise ValueError("scoring inputs alias one another")
            if any(resolved == (output / name).resolve() for name in names):
                raise ValueError("scoring input aliases generated output")
            source_paths.add(resolved)
            source_ids.add(identity)
            total += file.stamp.size
            if total > total_limit:
                raise ValueError("aggregate scoring byte budget exceeded")
            plans.append(plan)
        with pin_output(output) as root:
            root.check_new_files(list(names))
        directory.mkdir()
        captured = []
        for index, (item, plan) in enumerate(zip(inputs, plans)):
            snapshot = InputSnapshot.capture(
                item.path, directory / f"input-{index:03d}", limit=per_input_limit,
                expected=plan,
            )
            if item.kind == "audio":
                _verify_wave_duration(snapshot.files[0].path, float(max_duration_seconds))
            captured.append(snapshot)
        result = cls(inputs, tuple(captured))
        result.verify()
        return result

    @property
    def source_paths(self) -> tuple[Path, ...]:
        return tuple(file.source for snapshot in self.snapshots for file in snapshot.files)

    def verify(self) -> None:
        if len(self.inputs) != len(self.snapshots):
            raise ValueError("scoring snapshot input relationship is inconsistent")
        for snapshot in self.snapshots:
            snapshot.verify()


def _verify_wave_duration(path: Path, maximum: float) -> None:
    metadata = inspect_pcm(path, limits=PCMLimits(max_duration_sec=maximum))
    if metadata.duration_sec > maximum:
        raise ValueError("candidate audio duration outside bounded range")


def publish_scoring_outputs(
    snapshot: ScoringSnapshot,
    staging: Path,
    output: Path | PinnedOutput,
    names: tuple[str, ...] = ("score.targets.json", "score.report.json"),
) -> None:
    """Publish only after source bytes survive a final retained-identity check."""
    plan = validate_names(names)
    snapshot.verify()
    with (nullcontext(output) if isinstance(output, PinnedOutput) else pin_output(output)) as root:
        with root.publication(staging, list(plan), replace=False,
                              sources=snapshot.source_paths):
            snapshot.verify()
