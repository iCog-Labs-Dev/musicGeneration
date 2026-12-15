from aimusic.core.core_types import NoteEvent, Score
from aimusic.planning.fusion_comping import apply_fusion_comping_response


def test_comping_response_thins_a_phrase_and_answers_with_the_new_chord():
    cm7 = (48, 51, 55, 58)
    dm7 = (50, 53, 57, 60)
    notes = [
        NoteEvent(tick, tick + 115, pitch, 0.8, track="comping")
        for tick in (4, 124, 244, 364, 484, 604, 724, 844)
        for pitch in (cm7 if tick < 480 else dm7)
    ]
    notes.extend((
        NoteEvent(0, 195, 72, 0.8, track="lead"),
        NoteEvent(220, 430, 75, 0.8, track="lead"),
        NoteEvent(1100, 1500, 74, 0.8, track="lead"),
        NoteEvent(0, 480, 36, 0.8, track="bass"),
        NoteEvent(32, 120, 36, 0.8, track="drums"),
    ))
    score = Score(tuple(sorted(notes, key=lambda n: (n.ton, n.track, n.h))), 480, 100.0)
    result = apply_fusion_comping_response(score, ("Cm7", "Dm7", "Dm7", "Dm7"))
    assert [n for n in result.note_events if n.track != "comping"] == [
        n for n in score.note_events if n.track != "comping"
    ]
    comp = [n for n in result.note_events if n.track == "comping"]
    under_lead = [n for n in comp if n.ton < 430]
    assert {(n.ton, n.h) for n in under_lead} == {(4, 48), (4, 58)}
    assert all(n.v < 0.8 and n.toff - n.ton <= 120 for n in under_lead)
    answer = [n for n in comp if n.ton == 604]
    assert {n.h for n in answer} == set(dm7)
    assert all(n.toff <= 724 for n in answer)


def test_comping_response_leaves_instrumental_music_intact():
    score = Score((NoteEvent(4, 240, 60, 0.8, track="comping"),), 480, 100.0)
    assert apply_fusion_comping_response(score, ("Cm7",) * 4) == score
