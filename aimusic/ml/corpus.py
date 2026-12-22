"""Corpus auditing, quality filtering, spot-checking, and reproducible splits."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET
import zipfile

from aimusic.core.config import StyleConfig
from aimusic.core.vocab import Vocabularies, build_default_vocabularies
from aimusic.ml.annotate import annotate_beat_grid_indexed
from aimusic.ml.dataset import corpus_file_examples
from aimusic.ml.midi_ingest import parse_midi_beats

CORPUS_ALLOWED_METERS: tuple[str, ...] = (
    "4/4", "5/4", "7/4", "3/4", "2/4", "6/4", "7/8", "6/8", "12/8",
)
CORPUS_STYLE_CONFIG = StyleConfig(
    allowed_meters=CORPUS_ALLOWED_METERS,
    groove_families=("straight", "syncopated"),
)
CORPUS_GENRES: tuple[str, ...] = ("jazz_fusion", "progressive_rock")


@dataclass(frozen=True)
class CorpusFileRecord:
    """Audit record for one MIDI file in a corpus."""

    filename: str
    genre: str
    composition_key: str
    sha256: str
    parse_ok: bool
    parse_error: str
    meters: tuple[str, ...]
    annotated_beats: int
    transitions: int
    xlsx_issue: str = ""
    xlsx_overall_rating: float | None = None


def infer_genre_from_filename(filename: str) -> str | None:
    """Infer corpus genre label from the supplied dataset's filename prefix."""
    name = Path(filename).name.lower()
    if name.startswith("jazz_"):
        return "jazz_fusion"
    if name.startswith("prog_"):
        return "progressive_rock"
    return None


def canonical_composition_key(filename: str) -> str:
    """Group alternate arrangements (e.g. '.1.mid', '_1.mid', punctuation variants) under one key."""
    name = Path(filename).name
    name = re.sub(r"^(jazz|prog)_", "", name, flags=re.IGNORECASE)
    name = re.sub(r"\.midi?$", "", name, flags=re.IGNORECASE)
    while True:
        stripped = re.sub(r"(?:\.\d+|_\d+)$", "", name)
        if stripped == name:
            break
        name = stripped
    name = re.sub(r"[()\[\]\"'.,!?]", " ", name)
    return re.sub(r"\s+", " ", name).strip().lower()


def parse_evaluation_xlsx(xlsx_path: str | Path) -> dict[str, dict[str, Any]]:
    """Read filename -> {genre, overall_rating, issue} from evaluation_completed.xlsx using stdlib."""
    path = Path(xlsx_path)
    if not path.is_file():
        return {}
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as xz:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in xz.namelist():
            ss_root = ET.fromstring(xz.read("xl/sharedStrings.xml"))
            shared = ["".join(si.itertext()) for si in ss_root]
        sheet_root = ET.fromstring(xz.read("xl/worksheets/sheet1.xml"))
        rows: list[dict[str, str]] = []
        for row in sheet_root.findall(".//s:sheetData/s:row", ns):
            vals: dict[str, str] = {}
            for cell in row.findall("s:c", ns):
                col = "".join(ch for ch in cell.attrib["r"] if ch.isalpha())
                v = cell.find("s:v", ns)
                if v is not None and v.text is not None:
                    vals[col] = shared[int(v.text)] if cell.attrib.get("t") == "s" else v.text
            rows.append(vals)
    result: dict[str, dict[str, Any]] = {}
    for row_vals in rows[1:]:
        filename = row_vals.get("A", "").strip()
        if not filename:
            continue
        raw_overall = row_vals.get("G", "").strip()
        rating: float | None = None
        if raw_overall:
            try:
                rating = float(raw_overall)
            except ValueError:
                rating = None
        result[filename] = {
            "genre": row_vals.get("B", "").strip(),
            "overall_rating": rating,
            "issue": row_vals.get("I", "").strip(),
        }
    return result


def audit_corpus(
    midi_dir: str | Path,
    *,
    evaluation_xlsx: str | Path | None = None,
    style_config: StyleConfig = CORPUS_STYLE_CONFIG,
    edo: int = 12,
) -> tuple[CorpusFileRecord, ...]:
    """Parse, hash, and audit every MIDI file in a corpus directory."""
    root = Path(midi_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"MIDI directory not found: {root}")
    vocabularies = build_default_vocabularies(style_config, edo=edo)
    xlsx_meta = parse_evaluation_xlsx(evaluation_xlsx) if evaluation_xlsx is not None else {}
    files = sorted(root.glob("*.mid")) + sorted(root.glob("*.midi"))
    records: list[CorpusFileRecord] = []
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        meta = xlsx_meta.get(path.name, {})
        genre = meta.get("genre") or infer_genre_from_filename(path.name) or "unknown"
        comp_key = canonical_composition_key(path.name)
        try:
            grid = parse_midi_beats(path)
            meters = tuple(sorted({b.meter_signature for b in grid.beats}))
            annotated_count, examples = corpus_file_examples(path, vocabularies, edo=edo)
            records.append(CorpusFileRecord(
                filename=path.name,
                genre=genre,
                composition_key=comp_key,
                sha256=digest,
                parse_ok=True,
                parse_error="",
                meters=meters,
                annotated_beats=annotated_count,
                transitions=len(examples),
                xlsx_issue=str(meta.get("issue", "")),
                xlsx_overall_rating=meta.get("overall_rating"),
            ))
        except Exception as exc:
            records.append(CorpusFileRecord(
                filename=path.name,
                genre=genre,
                composition_key=comp_key,
                sha256=digest,
                parse_ok=False,
                parse_error=str(exc),
                meters=(),
                annotated_beats=0,
                transitions=0,
                xlsx_issue=str(meta.get("issue", "")),
                xlsx_overall_rating=meta.get("overall_rating"),
            ))
    return tuple(records)


def spot_check_file(
    midi_path: str | Path,
    vocabularies: Vocabularies,
    *,
    edo: int = 12,
    max_beats: int = 12,
) -> dict[str, Any]:
    """Return human-readable inferred chord, key, and meter labels for spot-checking."""
    path = Path(midi_path)
    grid = parse_midi_beats(path)
    indexed = annotate_beat_grid_indexed(grid, vocabularies, edo=edo)
    sample = [
        {
            "pulse": pulse,
            "meter": vocabularies.meters.token_for_id(state.meter_id).label,
            "beat_in_bar": state.beat_in_bar,
            "key": vocabularies.keys.token_for_id(state.key_id).label,
            "chord": vocabularies.chords.token_for_id(state.chord_id).label,
            "role": vocabularies.roles.token_for_id(state.role_id).label,
        }
        for pulse, state in indexed[:max_beats]
    ]
    return {
        "filename": path.name,
        "tempo_bpm": round(grid.tempo_bpm, 2),
        "total_pulses": len(grid.beats),
        "annotated_pulses": len(indexed),
        "meters_seen": sorted({b.meter_signature for b in grid.beats}),
        "first_beats": sample,
    }


def build_reproducible_splits(
    records: Sequence[CorpusFileRecord],
    *,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.75, 0.125, 0.125),
    reserved_filenames: Sequence[str] = (),
    min_transitions: int = 1,
) -> dict[str, Any]:
    """Build deterministic, genre-stratified, composition-grouped train/val/heldout splits.

    Excludes unparseable files, xlsx-flagged broken/mismatched files, low-yield files, and
    duplicate content hashes across splits. Reserved listening-suite files are routed to
    heldout and never appear in train or val.
    """
    if len(ratios) != 3 or any(r <= 0 for r in ratios):
        raise ValueError("ratios must be three positive floats (train, val, heldout).")
    reserved = set(reserved_filenames)
    excluded: list[dict[str, str]] = []
    eligible: list[CorpusFileRecord] = []

    for rec in sorted(records, key=lambda r: r.filename):
        if not rec.parse_ok:
            excluded.append({"filename": rec.filename, "reason": f"parse_error: {rec.parse_error}"})
            continue
        if rec.xlsx_issue:
            excluded.append({"filename": rec.filename, "reason": f"xlsx_issue: {rec.xlsx_issue}"})
            continue
        if rec.transitions < min_transitions:
            excluded.append({"filename": rec.filename, "reason": f"transitions<{min_transitions}"})
            continue
        eligible.append(rec)

    # Deduplicate identical content hashes (prefer reserved filenames first, then sorted order)
    # to prevent cross-split leakage or dropping a reserved listening-suite file.
    seen_hashes: dict[str, str] = {}
    deduped: list[CorpusFileRecord] = []
    for rec in sorted(eligible, key=lambda r: (r.filename not in reserved, r.filename)):
        if rec.sha256 in seen_hashes:
            excluded.append({
                "filename": rec.filename,
                "reason": f"duplicate_sha256_of:{seen_hashes[rec.sha256]}",
            })
            continue
        seen_hashes[rec.sha256] = rec.filename
        deduped.append(rec)
    deduped.sort(key=lambda r: r.filename)

    # Group by (genre, composition_key) so alternate arrangements stay together.
    groups_by_genre: dict[str, dict[str, list[CorpusFileRecord]]] = defaultdict(lambda: defaultdict(list))
    for rec in deduped:
        groups_by_genre[rec.genre][rec.composition_key].append(rec)

    splits: dict[str, list[str]] = {"train": [], "val": [], "heldout": []}
    rng = random.Random(seed)
    total_ratio = sum(ratios)
    val_frac = ratios[1] / total_ratio
    heldout_frac = ratios[2] / total_ratio

    for genre in sorted(groups_by_genre):
        comp_groups = groups_by_genre[genre]
        reserved_keys = sorted(
            key for key, items in comp_groups.items()
            if any(item.filename in reserved for item in items)
        )
        free_keys = sorted(key for key in comp_groups if key not in set(reserved_keys))
        rng.shuffle(free_keys)

        n_total = len(reserved_keys) + len(free_keys)
        n_heldout_target = max(1, round(n_total * heldout_frac))
        n_val_target = max(1, round(n_total * val_frac))

        heldout_keys = list(reserved_keys)
        extra_heldout = max(0, n_heldout_target - len(heldout_keys))
        heldout_keys.extend(free_keys[:extra_heldout])
        remaining = free_keys[extra_heldout:]
        val_keys = remaining[:n_val_target]
        train_keys = remaining[n_val_target:]

        for split_name, keys in (("train", train_keys), ("val", val_keys), ("heldout", heldout_keys)):
            for key in keys:
                splits[split_name].extend(item.filename for item in comp_groups[key])

    for split_name in splits:
        splits[split_name].sort()

    file_metadata = {
        rec.filename: {
            "genre": rec.genre,
            "composition_key": rec.composition_key,
            "sha256": rec.sha256,
            "transitions": rec.transitions,
            "meters": list(rec.meters),
        }
        for rec in deduped
    }
    return {
        "schema_version": 1,
        "seed": seed,
        "ratios": list(ratios),
        "reserved_filenames": sorted(reserved),
        "counts": {name: len(items) for name, items in splits.items()},
        "excluded_count": len(excluded),
        "excluded": excluded,
        "splits": splits,
        "files": file_metadata,
    }


def save_split_manifest(path: str | Path, manifest: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def verify_source_midi(path: Path, expected_sha256: str | None) -> str:
    """Verify an original MIDI before consuming its audited split assignment."""
    if not expected_sha256:
        raise ValueError(f"Split manifest missing expected sha256 for {path.name!r}.")
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"Source MIDI hash mismatch for {path.name!r}: expected {expected_sha256}, got {actual}.")
    return actual


def load_split_manifest(path: str | Path) -> dict[str, Any]:
    return dict(json.loads(Path(path).read_text(encoding="utf-8")))


def audit_summary(records: Sequence[CorpusFileRecord]) -> dict[str, Any]:
    """Compact summary statistics for a corpus audit."""
    return {
        "total_files": len(records),
        "parsed_ok": sum(1 for r in records if r.parse_ok),
        "parse_failed": sum(1 for r in records if not r.parse_ok),
        "xlsx_flagged": sum(1 for r in records if r.xlsx_issue),
        "total_transitions": sum(r.transitions for r in records if r.parse_ok and not r.xlsx_issue),
        "records": [asdict(r) for r in records],
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Audit MIDI corpus and write reproducible splits.")
    parser.add_argument("--midi-dir", type=Path, required=True)
    parser.add_argument("--xlsx", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--edo", type=int, default=12)
    parser.add_argument("--reserve", action="append", default=[])
    args = parser.parse_args()

    records = audit_corpus(args.midi_dir, evaluation_xlsx=args.xlsx, style_config=CORPUS_STYLE_CONFIG, edo=args.edo)
    manifest = build_reproducible_splits(records, seed=args.seed, reserved_filenames=args.reserve)
    save_split_manifest(args.output, manifest)
    print(f"Audited {len(records)} files -> {args.output}")
    print(f"Counts: {manifest['counts']} | Excluded: {manifest['excluded_count']}")
    for ex in manifest["excluded"]:
        print(f"  EXCL: {ex['filename']} -> {ex['reason']}")
    for split_name in ("train", "val", "heldout"):
        items = manifest["splits"][split_name]
        tx = sum(manifest["files"][f]["transitions"] for f in items)
        j = sum(1 for f in items if manifest["files"][f]["genre"] == "jazz_fusion")
        p = sum(1 for f in items if manifest["files"][f]["genre"] == "progressive_rock")
        print(f"  {split_name}: {len(items)} files (jazz={j}, prog={p}), {tx} transitions")


if __name__ == "__main__":
    main()
