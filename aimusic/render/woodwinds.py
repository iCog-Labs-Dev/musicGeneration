"""Export an editable 12-EDO MIDI companion without altering the structural MIDI."""
from pathlib import Path

import mido

from aimusic.core.woodwinds import TRIO


def export_trio(source: Path, destination: Path) -> bool:
    midi = mido.MidiFile(source)
    lead = next((t for t in midi.tracks if t.name == "lead"), None)
    if lead is None:
        return False
    playing = {e.channel for e in lead if e.type == "note_on" and e.velocity}
    if len(playing) != 1:
        return False
    midi.tracks.remove(lead)
    used = {e.channel for t in midi.tracks for e in t if hasattr(e, "channel")}
    channels = sorted(set(range(16)) - used - {9})
    if len(channels) < len(TRIO):
        return False
    for wind, channel in zip(TRIO, channels):
        track = midi.add_track(wind.name)
        for event in lead:
            if event.type == "track_name":
                continue
            if event.is_meta:
                track.append(event.copy())
                continue
            msg = event.copy(channel=channel)
            if msg.type == "program_change":
                msg.program = wind.program
            elif msg.type == "control_change" and msg.control == 10:
                msg.value = wind.pan
            elif msg.type == "control_change" and msg.control == 7:
                msg.value = round(msg.value * .65 * wind.level)
            elif msg.type in ("note_on", "note_off", "polytouch"):
                if not 0 <= msg.note + wind.transpose <= 127:
                    return False
                msg.note += wind.transpose
            track.append(msg)
    destination.parent.mkdir(parents=True, exist_ok=True)
    midi.save(destination)
    return True
