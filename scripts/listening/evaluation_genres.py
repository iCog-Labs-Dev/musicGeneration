"""Genre-specific harmony and a meter-aware extension of the fusion drum pass."""
from dataclasses import replace

from aimusic.core.core_types import NoteEvent
from aimusic.harmony import HarmonyChord, ROOTS, _parse_chord


PROG_CHARTS = {
    'minor-power-riff': 'E5 E5 G5 A5 E5 C5 D5 E5',
    'dorian-riff': 'Dm G Dm G Dm C G Dm',
    'phrygian-riff': 'Em F Em F C F B5 Em',
    'tonic-pedal': 'E5/E5 Em/Esus4 E5/Esus2 E5/Em',
    'descending-minor': 'Am G F Em Am C F E7',
    'chromatic-mediants': 'E G C E E G Ab E',
    'borrowed-minor': 'C F Fm C Am Ab Fm G',
    'sus-riff-resolution': 'Dsus2 D Dsus4 D Asus4 A G D',
    'ascending-power-riff': 'C5 D5 Eb5 F5 G5 F5 Eb5 C5',
    'major-lydian': 'F G F G Am G F F',
    'modal-shift': 'Em D C B7 Eb Db Ab Bb',
    'diminished-bridge': 'Em Gdim7 Am B7 Em C#dim7 D B7',
    'chromatic-descent': 'E5 Eb5 D5 Db5 C5 B5 E5 E5',
    'riff-chorus-reprise': 'E5 E5 G5 A5 C D Em Em Cmaj7 D Em B7 E5 G5 A5 E5',
}


def chord_for(label):
    root, quality = ROOTS[label[0]], label[1:]
    if quality.startswith(('b', '#')):
        root += -1 if quality[0] == 'b' else 1
        quality = quality[1:]
    extra = {'': (0, 4, 7), '5': (0, 7, 12), 'sus2': (0, 2, 7), 'sus4': (0, 5, 7)}
    if quality in extra:
        return HarmonyChord(label, root % 12, 'maj', extra[quality])
    return _parse_chord(label)


def prog_harmony(chart, widths):
    bars = [tuple(map(chord_for, symbol.split('/'))) for symbol in PROG_CHARTS[chart].split()]
    return tuple(bar[pulse*len(bar)//width] for i,width in enumerate(widths)
                 for bar in [bars[i%len(bars)]] for pulse in range(width))


def fusion_drum_form(score, bars, chords, path, vocab, key, edo):
    """Apply the fusion drum contour on native sixteenth-note slots."""
    notes = [n for n in score.note_events if n.track != 'drums']
    bass = {n.ton:n.h for n in notes if n.track == 'bass'}
    rng = key.derive('fusion-prog.drum-contour').generator()
    step = score.ticks_per_beat // 4
    start = offset = 0
    for bar,(meter,_,_) in enumerate(bars):
        num,den = map(int,meter.split('/'))
        width = num*16//den
        end = start+width*step
        section, phrase_bar = divmod(bar % 32,8)
        solo = section == 2
        phrase_end = bar % 4 == 3
        level = (0,8,18,4)[section] + phrase_bar//2
        hands = {}

        def strike(slot,pitch,velocity,length=1):
            tick = start+slot*step
            v = min(120,max(25,velocity+rng.randint(-3,3)))
            notes.append(NoteEvent(tick,min(end,tick+length*step),pitch,v/127,track='drums'))

        kicks = {slot for slot in range(width) if start+slot*step in bass}
        last = width-1
        if last in kicks and end in bass and (bass[end]-bass[start+last*step])%edo == round(edo/12):
            kicks.remove(last)
        for slot in sorted(kicks):
            strike(slot,36,(92 if slot%4==0 else 80)+level)
        backbeats = {width//3,width*3//4}
        backbeat = 37 if section == 0 or section == 3 and phrase_bar < 4 else 38
        for slot in backbeats:
            hands[slot] = (backbeat,(80 if backbeat==37 else 90)+level,1)
        sync = any(vocab.grooves.token_for_id(s.groove_id).family=='syncopated' for s in path[offset:offset+num])
        if sync or phrase_bar%2:
            ghost = next((slot for slot in (width*2//3-1,width//2-1) if slot not in kicks|hands.keys()),None)
            if ghost is not None:
                hands[ghost] = (38,33+level//3,1)
        fill = phrase_end and section in (1,2)
        if fill:
            for i,n in enumerate((50,47,45)):
                slot = width-3+i
                if slot not in kicks:
                    hands[slot] = (n,69+level+3*i,1)
        next_pulse = offset+num
        cadence = next_pulse < len(chords) and chords[next_pulse-1].quality=='7' and chords[next_pulse].quality=='maj'
        if cadence and (phrase_end or solo and phrase_bar%2):
            hands[width-2] = (38,96+level,1)
            strike(width-2,49,88+level,2)
        if section in (2,3) and phrase_bar==0:
            hands[0] = (49,96+level,3)
        cymbals = set(range(0,width,2))
        if section in (1,2) and (phrase_bar%2 or solo):
            cymbals.update(range(3 if solo else 5,width,4 if solo else 6))
        for slot in sorted(cymbals):
            if (fill and slot>=width-3) or (slot in hands and slot not in backbeats):
                continue
            n = (53 if slot%8 in (0,6) else 51) if solo else 42
            if section in (1,2) and slot==width-2 and phrase_bar%2:
                n = 46
            strike(slot,n,(59 if slot%4==0 else 49 if slot%2==0 else 42)+level,1)
        for slot,(n,v,length) in sorted(hands.items()):
            strike(slot,n,v,length)
        start=end
        offset=next_pulse
    return replace(score,note_events=tuple(sorted(notes,key=lambda n:(n.ton,n.track,n.h))))
