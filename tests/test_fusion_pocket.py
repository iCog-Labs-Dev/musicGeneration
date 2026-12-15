from aimusic.core.core_types import NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.fusion_prog import Chord, _apply_bass_kick_pocket


def test_fusion_pocket_aligns_locked_hits_and_leaves_space_for_counterpoint():
    bass = tuple(NoteEvent(tick, tick + 90, 36, .8, track="bass") for tick in (0, 360, 960, 1320))
    kicks = tuple(NoteEvent(tick, tick + 45, 36, .8, track="drums") for tick in (0, 360, 960))
    other = (
        NoteEvent(480, 580, 38, .7, track="drums"),
        NoteEvent(484, 600, 60, .6, track="comping"),
        NoteEvent(720, 900, 72, .8, track="lead"),
    )
    score = Score(tuple(sorted((*bass, *kicks, *other), key=lambda n: n.ton)), 480, 100.0)
    settings = dict(pocket_ms=12, bass_register=(28, 52), edo=12, key=RNGKey(42))
    chords = (Chord(0, (60, 63, 67, 70)),) * 4

    def generate(mode):
        return _apply_bass_kick_pocket(score, chords, ("Cm7",) * 4, mode=mode, **settings)

    locked, counterpoint = generate("locked"), generate("counterpoint")
    for result in (locked, counterpoint):
        assert tuple(n for n in result.note_events
                     if n.track != "bass" and (n.track != "drums" or n.h != 36)) == other
    locked_bass = {n.ton for n in locked.note_events if n.track == "bass"}
    locked_kicks = {n.ton for n in locked.note_events if n.track == "drums" and n.h == 36}
    assert locked_bass == locked_kicks == {n.ton + 10 for n in bass}
    counter_bass = [n for n in counterpoint.note_events if n.track == "bass"]
    counter_kicks = {n.ton for n in counterpoint.note_events if n.track == "drums" and n.h == 36}
    answers = [n for n in counter_bass if n.ton not in locked_bass]
    assert counter_kicks < locked_kicks
    assert len(answers) == 2
    assert {n.h % 12 for n in answers} <= {3, 7, 10}
    assert not {n.ton for n in answers} & counter_kicks
    assert all(left.toff <= right.ton for left, right in zip(counter_bass, counter_bass[1:]))


def test_counterpoint_keeps_muted_kick_muted_and_ahead_offset_in_range():
    score = Score((NoteEvent(0, 100, 36, .8, track="bass"),), 480, 100.0)
    result = _apply_bass_kick_pocket(
        score, (Chord(0, (60, 63, 67)),) * 4, ("Cm7",) * 4,
        mode="counterpoint", pocket_ms=-12, bass_register=(28, 52), edo=12, key=RNGKey(42),
    )
    assert all(n.track == "bass" and 0 <= n.ton < n.toff <= 1920 for n in result.note_events)
    assert result.note_events[0].ton == 0
