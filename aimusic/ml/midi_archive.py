"""Deterministic song-level split for the prog rock / jazz fusion MIDI archive."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from mido.midifiles.meta import KeySignatureError

from aimusic.core.vocab import Vocabularies
from aimusic.ml.annotate import annotated_beats
from aimusic.ml.midi_ingest import parse_midi_beats
from aimusic.scoring.priors import StructuralEventTokens

SPLIT_VERSION = "song_title_sha256_mod5_v1"


def song_partition(filename: str) -> str:
    title = Path(filename).stem.split(" - ")[-1].casefold()
    title = re.sub(r"(?:[._]\d+)+$", "", title)
    title = re.sub(r"\s*\([^()]+\)$", "", title)
    key = "".join(c for c in title if c.isalnum())
    if not key:
        raise ValueError(f"Missing song title in {filename!r}.")
    bucket = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % 5
    return "heldout" if bucket == 0 else "train"


@dataclass(frozen=True)
class MidiCorpus:
    training: np.ndarray
    heldout: np.ndarray
    heldout_times: np.ndarray
    files: list[dict]
    archive_sha256: str


def transition_windows(tokens: np.ndarray, indices: np.ndarray, memory_order: int) -> tuple[np.ndarray, np.ndarray]:
    """Build oldest-first histories within one song. An all-minus-one event denotes BOS."""
    if memory_order not in (1, 2):
        raise ValueError("MIDI training supports memory_order 1 or 2.")
    source = np.flatnonzero(np.diff(indices) == 1)
    current = tokens[source]
    target = tokens[source + 1]
    if memory_order == 1:
        return np.stack((current, target), axis=1), indices[source]
    older = np.full_like(current, -1)
    complete = (source > 0) & (indices[source] - indices[np.maximum(0, source - 1)] == 1)
    older[complete] = tokens[source[complete] - 1]
    return np.stack((older, current, target), axis=1), indices[source]


def load_archive(path: Path, vocabs: Vocabularies, *, memory_order: int = 1) -> MidiCorpus:
    """Pair adjacent annotated states within each MIDI and keep both splits auditable."""
    splits: dict[str, list[np.ndarray]] = {"train": [], "heldout": []}
    times: list[np.ndarray] = []
    files = []
    content_splits: dict[str, str] = {}
    with path.open("rb") as source:
        archive_hash = hashlib.file_digest(source, "sha256").hexdigest()
        with ZipFile(source) as archive:
            for entry in sorted(archive.infolist(), key=lambda e: e.filename):
                if Path(entry.filename).suffix.lower() not in {".mid", ".midi"}:
                    continue
                if entry.file_size > 16_000_000:
                    raise ValueError(f"MIDI member exceeds 16 MB: {entry.filename}")
                payload = archive.read(entry)
                digest = hashlib.sha256(payload).hexdigest()
                split = song_partition(entry.filename)
                if content_splits.setdefault(digest, split) != split:
                    raise ValueError(f"Identical MIDI content in both splits: {entry.filename}")
                record = {"file": Path(entry.filename).name, "sha256": digest, "split": split, "transitions": 0}
                files.append(record)
                try:
                    grid = parse_midi_beats(BytesIO(payload))
                except (EOFError, OSError, ValueError, KeySignatureError) as exc:
                    record["excluded"] = f"{type(exc).__name__}: {exc}"
                    continue
                indexed = list(annotated_beats(grid, vocabs))
                if len(indexed) >= 2:
                    indices = np.array([t for t, _ in indexed])
                    tokens = np.array([StructuralEventTokens.from_state(s).as_tuple() for _, s in indexed], dtype=np.int32)
                    pairs, source_times = transition_windows(tokens, indices, memory_order)
                    if len(pairs):
                        splits[split].append(pairs)
                        if split == "heldout":
                            times.append(source_times)
                        record["transitions"] = len(pairs)
                        continue
                record["excluded"] = "No adjacent annotated beats in supported meters."
    if not all(splits.values()):
        raise ValueError("Archive needs annotated transitions in both song partitions.")
    return MidiCorpus(np.concatenate(splits["train"]), np.concatenate(splits["heldout"]), np.concatenate(times), files, archive_hash)
