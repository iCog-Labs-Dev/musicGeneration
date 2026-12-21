"""Train one genre's rhythm prior from a MIDI corpus and write its bundle."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from aimusic.rhythm.annotate import RhythmBar, annotate_rhythm
from aimusic.rhythm.bundle import save_rhythm_bundle
from aimusic.rhythm.corpus import (
    CorpusEntry, CorpusError, assign_splits, check_manifest_against_disk, file_sha256,
    fingerprint, load_manifest, near_duplicates, split_entries, verify_split,
)
from aimusic.rhythm.genre import (
    FEATURE_VERSION, GenrePriorConfig, arranger_patterns, coverage_report, genre_config,
    validate_coverage,
)
from aimusic.rhythm.midi_events import parse_midi_events
from aimusic.rhythm.model import RhythmPriorModel, groove_labels_for, train_rhythm_prior

Annotated = Dict[str, Tuple[RhythmBar, ...]]


@dataclass(frozen=True)
class TrainSummary:
    bundle_dir: Path
    genre: str
    files: Dict[str, int]
    songs: Dict[str, int]
    train_examples: int
    near_duplicates: Tuple[Tuple[str, str, float], ...]


def annotate_entries(root: Path, entries: Sequence[CorpusEntry], config: GenrePriorConfig) -> Annotated:
    patterns_for = arranger_patterns(config)
    result: Annotated = {}
    failures: List[str] = []
    for entry in entries:
        try:
            grid = parse_midi_events(root / entry.path, config.role_config())
            result[entry.path] = annotate_rhythm(
                grid, groupings=entry.grouping_map(), grouping_by_bar=entry.bar_grouping_map(),
                patterns_for=patterns_for, max_pattern_distance=config.max_pattern_distance)
        except Exception as exc:  # report every bad file at once
            failures.append(f"{entry.path}: {exc}")
    if failures:
        raise CorpusError("Could not parse these files:\n  " + "\n  ".join(failures[:20]))
    return result


def model_spec(config: GenrePriorConfig) -> Dict[str, Any]:
    return {
        "genre": config.genre, "allowed_meters": list(config.allowed_meters),
        "groove_labels": groove_labels_for(arranger_patterns(config), config.allowed_meters),
        "max_pattern_distance": config.max_pattern_distance,
        "backoff": "witten-bell-interpolated",
    }


def train_genre_prior(
    midi_dir: str | Path, manifest_path: str | Path, output_dir: str | Path, *,
    genre: Optional[str] = None, split_seed: Optional[int] = None,
) -> Tuple[TrainSummary, RhythmPriorModel, Annotated, Dict[str, Tuple[CorpusEntry, ...]]]:
    root = Path(midi_dir)
    manifest = load_manifest(manifest_path)
    name = genre or manifest.genre
    if manifest.genre and manifest.genre != name:
        raise CorpusError(f"Manifest is for {manifest.genre!r}, not {name!r}.")
    config = genre_config(name)
    if split_seed is not None:
        config = GenrePriorConfig(**{**asdict(config), "split_seed": split_seed})
    check_manifest_against_disk(root, manifest)

    splits = assign_splits((e.song_id for e in manifest.entries), config.split_fractions,
                           config.split_seed)
    verify_split(manifest.entries, splits)
    by_split = split_entries(manifest.entries, splits)
    annotated = annotate_entries(root, manifest.entries, config)

    prints = {path: fingerprint(bars) for path, bars in annotated.items()}
    song_of = {e.path: e.song_id for e in manifest.entries}
    duplicates = tuple(near_duplicates(prints, song_of, splits))

    train_files = [annotated[e.path] for e in by_split["train"]]
    report = coverage_report(train_files, config)
    validate_coverage(report, config)

    spec = model_spec(config)
    model = train_rhythm_prior(train_files, spec)

    split_manifest = {
        "seed": config.split_seed, "fractions": list(config.split_fractions), "songs": splits,
        "files": {split: [{"path": e.path, "song_id": e.song_id, "version_id": e.version_id,
                           "excerpt_id": e.excerpt_id, "sha256": file_sha256(root / e.path)}
                          for e in entries] for split, entries in by_split.items()},
    }
    training_spec = {
        "genre": config.genre, "config": asdict(config), "feature_version": FEATURE_VERSION,
        "smoothing": "witten-bell interpolated backoff to a uniform base",
        "bars": {split: sum(1 for e in entries for b in annotated[e.path] if b.complete)
                 for split, entries in by_split.items()},
        "files": {split: len(entries) for split, entries in by_split.items()},
        "train_examples": model.example_count(),
        "near_duplicates_across_splits": [list(item) for item in duplicates],
    }
    out = save_rhythm_bundle(output_dir, model, training_spec=training_spec,
                             split_manifest=split_manifest, coverage=report)
    summary = TrainSummary(
        out, config.genre, {k: len(v) for k, v in by_split.items()},
        {k: len({e.song_id for e in v}) for k, v in by_split.items()},
        model.example_count(), duplicates)
    return summary, model, annotated, by_split


def heldout_files(annotated: Mapping[str, Sequence[RhythmBar]],
                  entries: Sequence[CorpusEntry]) -> List[Sequence[RhythmBar]]:
    return [annotated[e.path] for e in entries]
