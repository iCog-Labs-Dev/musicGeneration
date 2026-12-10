"""Verify the saved A/B controls and identify differing note tracks."""
import json
import sys
from collections import Counter
from pathlib import Path

import mido


def track_notes(track):
    result = []
    tick = 0
    for msg in track:
        tick += msg.time
        if msg.type in ('note_on', 'note_off', 'pitchwheel'):
            result.append((tick, str(msg.copy(time=0))))
    return tuple(result)


off = json.loads(Path('runs.json').read_text())
on = {row['run']:row for row in json.loads(Path('prior-on/runs.json').read_text())}
one_per_chart = '--one-per-chart' in sys.argv
assert len(off) == len(on) == (28 if one_per_chart else 56)
charts = {g:{r['chart'] for r in off if r['genre']==g} for g in ('Jazz fusion','Progressive rock')}
assert len(charts['Jazz fusion']) == len(charts['Progressive rock']) == 14
assert not charts['Jazz fusion'] & charts['Progressive rock']
if one_per_chart:
    for genre in charts:
        rows = [row for row in off if row['genre'] == genre]
        assert Counter(row['edo'] for row in rows) == {12:7,19:7}
        assert Counter(row['mode'] for row in rows) == dict.fromkeys(
            ('3/4','4/4','5/4','6/4','7/4','7/8','Mixed'),2)
    fusion_progressions = {tuple(row['chart_text'].split()) for row in off if row['genre'] == 'Jazz fusion'}
    rock_progressions = {tuple(row['chart_text'].split()) for row in off if row['genre'] == 'Progressive rock'}
    assert fusion_progressions.isdisjoint(rock_progressions)
minimum = 180 if one_per_chart else 120
pairs = {}
for left in off:
    right = on[left['run']]
    for field in ('genre','edo','chart','seed','bpm','bars','form','meters','mode','chart_text'):
        assert left[field] == right[field], (left['run'], field)
    left_midi, right_midi = Path(left['midi']), Path(right['midi'])
    a,b = mido.MidiFile(left_midi),mido.MidiFile(right_midi)
    assert abs(a.length - b.length) < 1e-6 and min(a.length, b.length) >= minimum, left['run']
    assert a.tracks[0] == b.tracks[0], left['run']
    assert min(left['audio_seconds'], right['audio_seconds']) >= minimum
    if left['genre'] == 'Jazz fusion':
        for midi in (a,b):
            kit = next(track for track in midi.tracks if track.name == 'drums')
            hits = [msg for msg in kit if msg.type == 'note_on' and msg.velocity]
            assert {37,38,42,46,49,50,51,53}.issubset({msg.note for msg in hits}), left['run']
            snare = [msg.velocity for msg in hits if msg.note == 38]
            assert min(snare) < 55 and max(snare) >= 100, (left['run'],min(snare),max(snare))
    assert Path(f'audio/{left["run"]}.mp3').stat().st_size and Path(right['audio']).stat().st_size
    tracks_a = {track.name:track_notes(track) for track in a.tracks[1:]}
    tracks_b = {track.name:track_notes(track) for track in b.tracks[1:]}
    assert tracks_a.keys() == tracks_b.keys()
    changed = [name for name in tracks_a if tracks_a[name] != tracks_b[name]]
    result = 'Identical' if left_midi.read_bytes() == right_midi.read_bytes() else 'Different'
    pairs[left['run']] = dict(audio_seconds=right['audio_seconds'], iterations=right['iterations'],
                              result=result, changed_tracks=changed)
Path('prior-on/pairs.json').write_text(json.dumps(pairs,indent=2)+'\n')
print('Verified',len(pairs),'pairs;',sum(item['result']=='Different' for item in pairs.values()),'different MIDI files.')
