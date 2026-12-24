from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from aimusic.audio.scoring.snapshots import (
    MAX_SCORING_INPUTS,
    ScoringInput,
    ScoringSnapshot,
    publish_scoring_outputs,
)
from aimusic.audio.render.util import write_float_wav


def write_wave(path: Path, seconds: float, rate: int = 8000) -> None:
    frames = round(seconds * rate)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(b"\0\0" * frames)


class TestScoringSnapshots(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.output = self.root / "output"
        self.output.mkdir()
        self.midi = self.root / "reference.mid"
        self.midi.write_bytes(b"MThd reference")
        self.wav = self.root / "lead.wav"
        write_wave(self.wav, 0.1)

    def inputs(self) -> tuple[ScoringInput, ...]:
        return (ScoringInput(self.midi, "midi"), ScoringInput(self.wav, "audio"))

    def test_capture_is_bounded_and_reverified(self) -> None:
        snapshot = ScoringSnapshot.capture(self.inputs(), self.root / "snapshot",
                                           output=self.output)
        snapshot.verify()
        self.wav.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed since snapshot"):
            snapshot.verify()

    def test_capture_accepts_native_renderer_float_wav(self) -> None:
        native = self.root / "native.wav"
        write_float_wav(native, np.zeros(800, dtype=np.float32), 8000)
        snapshot = ScoringSnapshot.capture((ScoringInput(self.midi, "midi"),
                                            ScoringInput(native, "audio")),
                                           self.root / "native-snapshot", output=self.output)
        snapshot.verify()

    def test_aliases_and_unsafe_files_are_rejected(self) -> None:
        alias = self.root / "alias.mid"
        try:
            os.link(self.midi, alias)
        except OSError:
            alias = self.midi
        with self.assertRaisesRegex(ValueError, "alias"):
            ScoringSnapshot.capture((ScoringInput(self.midi, "midi"),
                                     ScoringInput(alias, "midi")),
                                    self.root / "alias-snapshot", output=self.output)
        unsafe = self.root / "unsafe.wav"
        unsafe.mkdir()
        with self.assertRaises(ValueError):
            ScoringSnapshot.capture((ScoringInput(unsafe, "audio"),),
                                    self.root / "link-snapshot", output=self.output)

    def test_count_total_bytes_and_duration_are_bounded(self) -> None:
        repeated = tuple(ScoringInput(self.midi, "midi") for _ in range(MAX_SCORING_INPUTS + 1))
        with self.assertRaisesRegex(ValueError, "count"):
            ScoringSnapshot.capture(repeated, self.root / "count-snapshot", output=self.output)
        with self.assertRaisesRegex(ValueError, "aggregate"):
            ScoringSnapshot.capture(self.inputs(), self.root / "bytes-snapshot",
                                    output=self.output, total_limit=1)
        with self.assertRaisesRegex(ValueError, "duration"):
            ScoringSnapshot.capture(self.inputs(), self.root / "duration-snapshot",
                                    output=self.output, max_duration_seconds=0.01)

    def test_output_alias_collision_and_failed_reverification_publish_nothing(self) -> None:
        colliding = self.output / "score.report.json"
        colliding.write_bytes(b"input")
        with self.assertRaisesRegex(ValueError, "aliases generated output"):
            ScoringSnapshot.capture((ScoringInput(colliding, "source_manifest"),),
                                    self.root / "collision-snapshot", output=self.output)
        colliding.unlink()
        snapshot = ScoringSnapshot.capture(self.inputs(), self.root / "publish-snapshot",
                                           output=self.output)
        staging = self.root / "staging"
        staging.mkdir()
        (staging / "score.targets.json").write_bytes(b"targets")
        (staging / "score.report.json").write_bytes(b"report")
        self.midi.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            publish_scoring_outputs(snapshot, staging, self.output)
        self.assertEqual(list(self.output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
