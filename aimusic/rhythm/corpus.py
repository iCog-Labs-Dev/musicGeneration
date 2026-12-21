"""Corpus manifest, song-level train/validation/test split and leakage checks.

Alternate versions and excerpts of one song share a ``song_id`` and therefore
always land in the same split. The split is a pure function of the song ids,
the seed and the fractions, so it can be reproduced and audited.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from aimusic.rhythm.annotate import RhythmBar

SPLITS: Tuple[str, str, str] = ("train", "validation", "test")
MANIFEST_VERSION = 1
_MIDI_SUFFIXES = (".mid", ".midi")
_VERSION_SUFFIX = re.compile(
    r"[ _-]+(v\d+|live|alt\d*|take\d+|excerpt\d*|remaster\w*|demo|edit|intro|solo)$", re.IGNORECASE)


class CorpusError(ValueError):
    """The corpus manifest or split is unusable."""


@dataclass(frozen=True)
class CorpusEntry:
    path: str
    song_id: str
    version_id: str = ""
    excerpt_id: str = ""
    groupings: Tuple[Tuple[str, Tuple[int, ...]], ...] = ()
    grouping_by_bar: Tuple[Tuple[int, Tuple[int, ...]], ...] = ()

    def grouping_map(self) -> Dict[str, Tuple[int, ...]]:
        return dict(self.groupings)

    def bar_grouping_map(self) -> Dict[int, Tuple[int, ...]]:
        return dict(self.grouping_by_bar)


@dataclass(frozen=True)
class CorpusManifest:
    genre: str
    entries: Tuple[CorpusEntry, ...]


def _entry_from_json(raw: Mapping[str, object]) -> CorpusEntry:
    if not raw.get("confirmed", True):
        raise CorpusError(f"{raw.get('path')}: entry is not confirmed; review song_id and set "
                          "\"confirmed\": true.")
    path, song = raw.get("path"), raw.get("song_id")
    if not isinstance(path, str) or not isinstance(song, str) or not song.strip():
        raise CorpusError(f"Entry needs a path and a non-empty song_id: {raw!r}")
    groupings = raw.get("groupings") or {}
    by_bar = raw.get("grouping_by_bar") or {}
    assert isinstance(groupings, dict) and isinstance(by_bar, dict)
    return CorpusEntry(
        path=path, song_id=song.strip(), version_id=str(raw.get("version_id") or ""),
        excerpt_id=str(raw.get("excerpt_id") or ""),
        groupings=tuple(sorted((str(k), tuple(int(x) for x in v)) for k, v in groupings.items())),
        grouping_by_bar=tuple(sorted((int(k), tuple(int(x) for x in v)) for k, v in by_bar.items())))


def load_manifest(path: str | Path) -> CorpusManifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("manifest_version") != MANIFEST_VERSION:
        raise CorpusError(f"Unsupported manifest_version: {data.get('manifest_version')!r}")
    entries = tuple(_entry_from_json(item) for item in data.get("files", ()))
    paths = [entry.path for entry in entries]
    if len(set(paths)) != len(paths):
        raise CorpusError("Manifest lists a file more than once.")
    return CorpusManifest(str(data.get("genre", "")), entries)


def scan_midi_files(root: str | Path) -> Tuple[str, ...]:
    base = Path(root)
    return tuple(sorted(
        str(p.relative_to(base)).replace("\\", "/")
        for p in base.rglob("*") if p.suffix.lower() in _MIDI_SUFFIXES and p.is_file()))


def check_manifest_against_disk(root: str | Path, manifest: CorpusManifest) -> None:
    """Fail closed: every MIDI file needs an entry, and every entry needs a file."""
    on_disk = set(scan_midi_files(root))
    listed = {entry.path for entry in manifest.entries}
    unmapped, missing = sorted(on_disk - listed), sorted(listed - on_disk)
    if unmapped or missing:
        lines = [f"unmapped file: {p}" for p in unmapped[:20]] + [f"missing file: {p}" for p in missing[:20]]
        raise CorpusError("Manifest and corpus directory disagree:\n  " + "\n  ".join(lines))


def write_manifest_template(root: str | Path, genre: str, out: str | Path) -> int:
    """Write a manifest with guessed song ids. Entries stay unconfirmed until reviewed."""
    files = scan_midi_files(root)
    rows = []
    for rel in files:
        stem = Path(rel).stem
        guess = _VERSION_SUFFIX.sub("", stem).strip().lower()
        rows.append({"path": rel, "song_id": guess, "version_id": "", "excerpt_id": "",
                     "confirmed": False})
    Path(out).write_text(json.dumps(
        {"manifest_version": MANIFEST_VERSION, "genre": genre, "files": rows}, indent=2),
        encoding="utf-8")
    return len(rows)


def assign_splits(
    song_ids: Iterable[str], fractions: Tuple[float, float, float] = (0.7, 0.15, 0.15), seed: int = 0,
) -> Dict[str, str]:
    """Deterministic song-level split. Needs at least three songs so that each
    split is non-empty."""
    songs = sorted(set(song_ids))
    if len(songs) < 3:
        raise CorpusError(f"Need at least 3 distinct songs to split, found {len(songs)}.")
    if abs(sum(fractions) - 1.0) > 1e-9 or any(f < 0 for f in fractions):
        raise CorpusError("Split fractions must be non-negative and sum to 1.")
    ranked = sorted(songs, key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).hexdigest())
    n = len(ranked)
    n_val = max(1, round(n * fractions[1]))
    n_test = max(1, round(n * fractions[2]))
    if n - n_val - n_test < 1:
        n_val, n_test = 1, 1
    out: Dict[str, str] = {}
    for position, song in enumerate(ranked):
        out[song] = ("test" if position < n_test else "validation" if position < n_test + n_val
                     else "train")
    return out


def split_entries(
    entries: Sequence[CorpusEntry], splits: Mapping[str, str],
) -> Dict[str, Tuple[CorpusEntry, ...]]:
    grouped: Dict[str, List[CorpusEntry]] = {name: [] for name in SPLITS}
    for entry in entries:
        grouped[splits[entry.song_id]].append(entry)
    return {name: tuple(items) for name, items in grouped.items()}


def verify_split(entries: Sequence[CorpusEntry], splits: Mapping[str, str]) -> None:
    """No song may appear in two splits, and no file may lack a split."""
    seen: Dict[str, str] = {}
    for entry in entries:
        name = splits.get(entry.song_id)
        if name not in SPLITS:
            raise CorpusError(f"{entry.path}: song {entry.song_id!r} has no split.")
        if seen.setdefault(entry.song_id, name) != name:
            raise CorpusError(f"Song {entry.song_id!r} appears in two splits.")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(bars: Sequence[RhythmBar], n: int = 4) -> frozenset:
    """Hashes of n-bar rhythm windows, to catch alternate versions that the
    manifest did not declare."""
    keys = [(b.meter, b.features.groove, b.features.head_levels, b.features.accent_slots,
             b.features.lock_bin) for b in bars if b.complete and not b.features.silent]
    grams = set()
    for i in range(len(keys) - n + 1):
        digest = hashlib.blake2b(repr(keys[i:i + n]).encode(), digest_size=8).digest()
        grams.add(int.from_bytes(digest, "big"))
    return frozenset(grams)


def near_duplicates(
    prints: Mapping[str, frozenset], song_of: Mapping[str, str], split_of: Mapping[str, str],
    threshold: float = 0.8, min_grams: int = 6,
) -> List[Tuple[str, str, float]]:
    """File pairs from different splits whose rhythm windows mostly coincide."""
    names = sorted(name for name, grams in prints.items() if len(grams) >= min_grams)
    found = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if split_of[song_of[a]] == split_of[song_of[b]]:
                continue
            union = len(prints[a] | prints[b])
            similarity = len(prints[a] & prints[b]) / union if union else 0.0
            if similarity >= threshold:
                found.append((a, b, round(similarity, 3)))
    return found
