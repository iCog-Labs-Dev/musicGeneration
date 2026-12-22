"""Reproducible 19-EDO MIDI corpus retuning with MTS Bulk Tuning Dump SysEx."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Sequence

import mido

from aimusic.core.config import EDOConfig, MicrotonalRendering
from aimusic.ml.corpus import load_split_manifest, verify_source_midi
from aimusic.render.midi_render import _mts_tuning_sysex
from aimusic.theory.edo import EDO

# Standard meantone 12-EDO -> 19-EDO pitch-class map (C=0, Db=1, D=3, Eb=5, E=6, F=8, Gb=9, G=11, Ab=13, A=14, Bb=16, B=17).
_MEANTONE_12_TO_19: tuple[int, ...] = (0, 1, 3, 5, 6, 8, 9, 11, 13, 14, 16, 17)
# Sharp-inflected meantone map so split enharmonics (C#=2, D#=4, F#=10, G#=12, A#=15) also appear.
_SHARP_12_TO_19: tuple[int, ...] = (0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17)


def _map_note_12_to_19_step(midi_note: int, *, sharp_enharmonics: bool = False, step_offset: int = 0) -> int:
    table = _SHARP_12_TO_19 if sharp_enharmonics else _MEANTONE_12_TO_19
    rel = midi_note - 60
    octave, pc12 = divmod(rel, 12)
    step = octave * 19 + table[pc12] + step_offset
    # Keep within valid MTS MIDI key range (60 + step in [0, 127], i.e. step in [-60, 67]).
    while step < -57:
        step += 19
    while step > 65:
        step -= 19
    return step


def retune_midi_to_19edo(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    sharp_enharmonics: bool = False,
    step_offset: int = 0,
) -> Path:
    """Convert a 12-EDO SMF into a genuine MTS-tuned 19-EDO SMF preserving drums and meters."""
    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    midi_in = mido.MidiFile(str(src))
    edo_19 = EDO(EDOConfig(n=19, base_tuning=60.0, microtonal_rendering_method=MicrotonalRendering.MTS))
    mts_msg = _mts_tuning_sysex(edo_19)

    midi_out = mido.MidiFile(type=midi_in.type, ticks_per_beat=midi_in.ticks_per_beat)
    sysex_inserted = False
    for track in midi_in.tracks:
        out_track = mido.MidiTrack()
        if not sysex_inserted:
            out_track.append(mts_msg.copy(time=0))
            sysex_inserted = True
        for msg in track:
            if msg.type in {"note_on", "note_off"} and msg.channel != 9:
                step = _map_note_12_to_19_step(
                    msg.note, sharp_enharmonics=sharp_enharmonics, step_offset=step_offset,
                )
                key_19, _ = edo_19.to_midi(step)
                out_track.append(msg.copy(note=key_19))
            elif msg.type == "pitchwheel" and getattr(msg, "channel", 0) != 9:
                # Clear 12-EDO pitch bends so MTS 19-EDO tuning is exact.
                out_track.append(msg.copy(pitch=0))
            else:
                out_track.append(msg.copy())
        midi_out.tracks.append(out_track)

    midi_out.save(str(dst))
    return dst


def prepare_19edo_corpus(
    midi_dir: str | Path,
    split_manifest: str | Path,
    output_dir: str | Path,
    *,
    splits: Sequence[str] = ("train", "val", "heldout"),
) -> dict[str, int]:
    """Deterministically retune all split files into 19-EDO MTS MIDIs covering all 19 pitch classes."""
    src_root = Path(midi_dir)
    dst_root = Path(output_dir)
    dst_root.mkdir(parents=True, exist_ok=True)
    manifest = load_split_manifest(split_manifest)
    files_meta = manifest.get("files", {})
    counts: dict[str, int] = {}
    for split_name in splits:
        n = 0
        for filename in manifest["splits"][split_name]:
            verify_source_midi(src_root / filename, files_meta.get(filename, {}).get("sha256"))
            comp_key = files_meta.get(filename, {}).get("composition_key", filename)
            h = int(hashlib.sha256(comp_key.encode("utf-8")).hexdigest()[:8], 16)
            sharp = bool(h & 1)
            # Deterministic 19-EDO step offset per composition so all 19 pitch classes are exercised.
            step_offset = (h >> 1) % 19
            retune_midi_to_19edo(
                src_root / filename,
                dst_root / filename,
                sharp_enharmonics=sharp,
                step_offset=step_offset,
            )
            n += 1
        counts[split_name] = n
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--midi-dir", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    counts = prepare_19edo_corpus(args.midi_dir, args.split_manifest, args.output_dir)
    print(f"Prepared 19-EDO MTS corpus in {args.output_dir}: {counts}")


if __name__ == "__main__":
    main()
