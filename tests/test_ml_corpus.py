"""TDD tests for corpus auditing, composition-grouped splitting, and spot-checking."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from aimusic.ml.corpus import (
    CorpusFileRecord,
    build_reproducible_splits,
    canonical_composition_key,
    infer_genre_from_filename,
    load_split_manifest,
    save_split_manifest,
    verify_source_midi,
)


def _record(
    filename: str,
    *,
    genre: str | None = None,
    sha256: str | None = None,
    parse_ok: bool = True,
    transitions: int = 20,
    issue: str = "",
) -> CorpusFileRecord:
    resolved_genre = genre or infer_genre_from_filename(filename) or "unknown"
    return CorpusFileRecord(
        filename=filename,
        genre=resolved_genre,
        composition_key=canonical_composition_key(filename),
        sha256=sha256 or f"hash_{filename}",
        parse_ok=parse_ok,
        parse_error="",
        meters=("4/4",),
        annotated_beats=transitions + 1 if transitions else 0,
        transitions=transitions,
        xlsx_issue=issue,
        xlsx_overall_rating=4.0 if not issue else None,
    )


class TestCorpusSplits(unittest.TestCase):
    def test_split_source_hash_rejects_substituted_file(self):
        import hashlib

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "song.mid"
            path.write_bytes(b"original")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(verify_source_midi(path, digest), digest)
            path.write_bytes(b"replacement")
            with self.assertRaisesRegex(ValueError, "Source MIDI hash mismatch"):
                verify_source_midi(path, digest)

    def test_canonical_composition_key_groups_alternate_arrangements(self):
        self.assertEqual(
            canonical_composition_key("jazz_Chick Corea - Spain.mid"),
            canonical_composition_key("jazz_Chick Corea - Spain.2.mid"),
        )
        self.assertEqual(
            canonical_composition_key("prog_The Beatles - Yesterday.mid"),
            canonical_composition_key("prog_The Beatles - Yesterday.8.mid"),
        )
        self.assertEqual(infer_genre_from_filename("jazz_Foo.mid"), "jazz_fusion")
        self.assertEqual(infer_genre_from_filename("prog_Bar.mid"), "progressive_rock")
        self.assertIsNone(infer_genre_from_filename("other_Baz.mid"))

    def test_splits_keep_alternates_together_exclude_issues_and_prevent_hash_leakage(self):
        records = [
            _record("jazz_Chick Corea - Spain.mid"),
            _record("jazz_Chick Corea - Spain.2.mid"),
            _record("jazz_Broken.mid", issue="broken file"),
            _record("jazz_Mismatch.mid", issue="does not match the reference"),
            _record("prog_Corrupt.mid", parse_ok=False, transitions=0),
            _record("prog_Zero.mid", transitions=0),
            _record("jazz_DupA.mid", sha256="same_bytes"),
            _record("jazz_DupB.mid", sha256="same_bytes"),
            _record("prog_ReservedSuite.mid"),
        ]
        for i in range(16):
            records.append(_record(f"jazz_Song{i:02d}.mid"))
            records.append(_record(f"prog_Song{i:02d}.mid"))

        manifest = build_reproducible_splits(
            records,
            seed=42,
            ratios=(0.7, 0.15, 0.15),
            reserved_filenames=("prog_ReservedSuite.mid",),
        )
        manifest_repeat = build_reproducible_splits(
            records,
            seed=42,
            ratios=(0.7, 0.15, 0.15),
            reserved_filenames=("prog_ReservedSuite.mid",),
        )
        self.assertEqual(manifest, manifest_repeat)

        # Excluded files are never in train/val/heldout
        all_assigned = set(manifest["splits"]["train"]) | set(manifest["splits"]["val"]) | set(manifest["splits"]["heldout"])
        for bad in ("jazz_Broken.mid", "jazz_Mismatch.mid", "prog_Corrupt.mid", "prog_Zero.mid"):
            self.assertNotIn(bad, all_assigned)

        # Reserved listening suite file is guaranteed in heldout, never train/val
        self.assertIn("prog_ReservedSuite.mid", manifest["splits"]["heldout"])
        self.assertNotIn("prog_ReservedSuite.mid", manifest["splits"]["train"])
        self.assertNotIn("prog_ReservedSuite.mid", manifest["splits"]["val"])

        # Alternate arrangements land in the exact same split
        spain_splits = {
            split_name
            for split_name, items in manifest["splits"].items()
            if "jazz_Chick Corea - Spain.mid" in items or "jazz_Chick Corea - Spain.2.mid" in items
        }
        self.assertEqual(len(spain_splits), 1)

        # Identical content hashes never leak across splits
        dup_splits = {
            split_name
            for split_name, items in manifest["splits"].items()
            if "jazz_DupA.mid" in items or "jazz_DupB.mid" in items
        }
        self.assertLessEqual(len(dup_splits), 1)

        # Both genres present in train, val, and heldout
        for split_name in ("train", "val", "heldout"):
            genres_present = {infer_genre_from_filename(f) for f in manifest["splits"][split_name]}
            self.assertEqual(genres_present, {"jazz_fusion", "progressive_rock"})

        # Round-trip JSON persistence
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "splits.json"
            save_split_manifest(path, manifest)
            self.assertEqual(load_split_manifest(path), manifest)

    def test_canonical_key_normalizes_underscores_and_punctuation_and_preserves_reserved_hash(self):
        self.assertEqual(
            canonical_composition_key("jazz_George Michael - Faith.mid"),
            canonical_composition_key("jazz_George Michael - Faith_1.mid"),
        )
        self.assertEqual(
            canonical_composition_key("jazz_Louis Armstrong - (What a) Wonderful World.1.mid"),
            canonical_composition_key("jazz_Louis Armstrong - What A Wonderful World.mid"),
        )

        # Reserved file sorting after an identical SHA-256 copy must still land in heldout (never train)
        recs = [
            CorpusFileRecord("jazz_A_copy.mid", "jazz_fusion", "a_copy", "deadbeef", True, "", ("4/4",), 10, 9),
            CorpusFileRecord("jazz_Z_reserved.mid", "jazz_fusion", "z_reserved", "deadbeef", True, "", ("4/4",), 10, 9),
            CorpusFileRecord("jazz_B.mid", "jazz_fusion", "b", "1111", True, "", ("4/4",), 10, 9),
            CorpusFileRecord("jazz_C.mid", "jazz_fusion", "c", "2222", True, "", ("4/4",), 10, 9),
            CorpusFileRecord("jazz_D.mid", "jazz_fusion", "d", "3333", True, "", ("4/4",), 10, 9),
        ]
        m = build_reproducible_splits(recs, seed=42, reserved_filenames=["jazz_Z_reserved.mid"])
        self.assertIn("jazz_Z_reserved.mid", m["splits"]["heldout"])
        self.assertNotIn("jazz_A_copy.mid", m["splits"]["train"])
        self.assertNotIn("jazz_A_copy.mid", m["splits"]["val"])


if __name__ == "__main__":
    unittest.main()
