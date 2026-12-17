"""Prepare percussion retriggers for one-shot audio rendering."""
from collections import defaultdict, deque
from pathlib import Path

import mido


def prepare_drum_retriggers(source: Path, destination: Path) -> int:
    """Close repeated MIDI drum keys at the next attack; leave the source alone."""
    midi = mido.MidiFile(source)
    adjusted = 0
    for track in midi.tracks:
        pending: defaultdict[int, deque[bool]] = defaultdict(deque)
        tick = previous = 0
        events = []
        for message in track:
            tick += message.time
            if message.type in ("note_on", "note_off") and message.channel == 9:
                queue = pending[message.note]
                if message.type == "note_on" and message.velocity:
                    if queue and queue[-1]:
                        events.append(mido.Message(
                            "note_off", channel=9, note=message.note, velocity=0, time=tick - previous,
                        ))
                        previous = tick
                        queue[-1] = False
                        adjusted += 1
                    queue.append(True)
                elif queue and not queue.popleft():
                    continue
            events.append(message.copy(time=tick - previous))
            previous = tick
        track[:] = events
    if adjusted:
        midi.save(destination)
    return adjusted
